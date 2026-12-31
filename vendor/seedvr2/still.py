# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SeedVR2 3B for one still picture (see README.md beside this file for what was changed).

SeedVR2 restores video. For a single frame its causal 3D convolutions are 2D ones whose kernels
are summed over time, and its transformer's windows are flat, so this is the same network with
the video taken out. The transformer sees the whole picture at once and works a window at a time,
in place; only the autoencoder is tiled, and its tiles are blended.

Order: enlarge plainly, encode, one step of the transformer, decode, match the colours.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

SCALE = 0.9152
"""The autoencoder's scaling factor."""
MULTIPLE = 16
"""The autoencoder makes a picture 8 times smaller, and the transformer reads 2 by 2 of that."""
BLOCKS, OWN_TEXT = 32, 10
"""The transformer's blocks, and how many of the first have weights of their own for the text."""
WIDTH, HEAD = 2560, 128
WINDOWS = 3
STEP = 1000.0
MLP_TOKENS = 8192
WINDOW_TOKENS = 8192
"""The most tokens worked on at once, which is what keeps a large picture's memory small."""
TILE, OVERLAP = 1024, 128
"""The autoencoder's tiles, in pixels of the made picture."""


# ---------------------------------------------------------------------- the weights --


def unpack_q5_k(data, shape, dtype):
    """A GGUF Q5_K tensor's bytes as numbers: blocks of 256, each eight runs of 32 with a six-bit
    scale and a six-bit minimum, five bits a number."""
    blocks = data.reshape(-1, 176)
    scale = blocks[:, 0:2].contiguous().view(torch.float16).to(dtype)
    least = blocks[:, 2:4].contiguous().view(torch.float16).to(dtype)
    low, mid, high = blocks[:, 4:8], blocks[:, 8:12], blocks[:, 12:16]
    scales = torch.cat([low & 0x3F, (high & 0x0F) | ((low >> 2) & 0x30)], 1).to(dtype) * scale
    leasts = torch.cat([mid & 0x3F, (high >> 4) | ((mid >> 2) & 0x30)], 1).to(dtype) * least
    tops, lows = blocks[:, 16:48], blocks[:, 48:176].reshape(-1, 4, 1, 32)
    lows = torch.cat([lows & 0x0F, lows >> 4], 2).reshape(-1, 8, 32)
    bits = torch.arange(8, dtype=torch.uint8, device=data.device).reshape(1, 8, 1)
    tops = (tops.reshape(-1, 1, 32) >> bits) & 1
    return ((lows | (tops << 4)).to(dtype) * scales[:, :, None] - leasts[:, :, None]).reshape(shape)


def read_transformer(path, device) -> dict:
    """The GGUF's tensors on ``device``, the packed ones still packed: ``(packed, tensor, shape)``."""
    import gguf

    kinds = gguf.GGMLQuantizationType
    found = {}
    for tensor in gguf.GGUFReader(path).tensors:
        shape = tuple(int(size) for size in reversed(tensor.shape))
        packed = tensor.tensor_type == kinds.Q5_K
        if not packed and tensor.tensor_type not in (kinds.F16, kinds.F32):
            raise ValueError("the transformer's weights are of a kind this does not read")
        held = torch.from_numpy(tensor.data.copy()).to(device)
        found[tensor.name] = (packed, held if packed else held.reshape(shape), shape)
    return found


def read_autoencoder(path, device, dtype) -> dict:
    """The autoencoder's tensors for one frame: a 3D kernel is summed over time, since every moment
    it looks at holds the same picture."""
    from safetensors import safe_open

    found = {}
    with safe_open(path, "pt") as held:
        for name in held.keys():
            tensor = held.get_tensor(name)
            if ".upscale_conv." in name:
                # Its channels are down, across, time and depth. Of time only the first moment is
                # kept, and the rest is put in the order ``pixel_shuffle`` spreads.
                depth = held.get_slice(name.replace(".bias", ".weight")).get_shape()[1]
                tensor = tensor.reshape(2, 2, -1, depth, *tensor.shape[1:])[:, :, 0]
                tensor = tensor.movedim(2, 0).reshape(4 * depth, *tensor.shape[3:])
            if tensor.ndim == 5:
                tensor = tensor.float().sum(2)
            # The last step makes the pixels: at half precision they would be stepped.
            kept = torch.float32 if name.startswith("decoder.conv_out.") else dtype
            found[name] = tensor.to(device=device, dtype=kept)
    return found


# ------------------------------------------------------------------ the autoencoder --


class Autoencoder:
    def __init__(self, path, device, dtype):
        self.held, self.dtype = read_autoencoder(path, device, dtype), dtype

    def _conv(self, name, x, pad=1, stride=1):
        return F.conv2d(x, self.held[name + ".weight"], self.held[name + ".bias"], stride, pad)

    def _norm(self, name, x):
        return F.group_norm(x, 32, self.held[name + ".weight"], self.held[name + ".bias"], 1e-6)

    def _block(self, name, x):
        made = self._conv(name + ".conv1", F.silu(self._norm(name + ".norm1", x), inplace=True))
        made = self._conv(name + ".conv2", F.silu(self._norm(name + ".norm2", made), inplace=True))
        if name + ".conv_shortcut.weight" in self.held:
            x = self._conv(name + ".conv_shortcut", x, pad=0)
        return made.add_(x)

    def _look(self, name, x):
        """The one attention, over everything in the tile."""
        size = x.shape
        flat = self._norm(name + ".group_norm", x).flatten(2).transpose(1, 2)

        def of(part):
            return F.linear(flat, self.held[f"{name}.{part}.weight"], self.held[f"{name}.{part}.bias"])[:, None]

        seen = F.scaled_dot_product_attention(of("to_q"), of("to_k"), of("to_v"))[:, 0]
        seen = F.linear(seen, self.held[name + ".to_out.0.weight"], self.held[name + ".to_out.0.bias"])
        return seen.transpose(1, 2).reshape(size).add_(x)

    def _middle(self, name, x):
        return self._block(name + ".resnets.1", self._look(name + ".attentions.0", self._block(name + ".resnets.0", x)))

    def encode_tile(self, x):
        x = self._conv("encoder.conv_in", x.to(self.dtype))
        for at in range(4):
            for each in range(2):
                x = self._block(f"encoder.down_blocks.{at}.resnets.{each}", x)
            if at < 3:
                x = self._conv(f"encoder.down_blocks.{at}.downsamplers.0.conv", F.pad(x, (0, 1, 0, 1)), 0, 2)
        x = self._middle("encoder.mid_block", x)
        x = self._conv("encoder.conv_out", F.silu(self._norm("encoder.conv_norm_out", x)))
        return x[:, :16].float()  # the middle of what it could be; the other half is how sure it is

    def decode_tile(self, z):
        x = self._middle("decoder.mid_block", self._conv("decoder.conv_in", z.to(self.dtype)))
        for at in range(4):
            for each in range(3):
                x = self._block(f"decoder.up_blocks.{at}.resnets.{each}", x)
            if at < 3:
                name = f"decoder.up_blocks.{at}.upsamplers.0"
                x = self._conv(name + ".conv", F.pixel_shuffle(self._conv(name + ".upscale_conv", x, 0), 2))
        x = F.silu(self._norm("decoder.conv_norm_out", x), inplace=True)
        return self._conv("decoder.conv_out", x.float())


def starts(size: int, tile: int, overlap: int) -> list:
    """Where the tiles of one side begin: all of one size, spread evenly, so none is a sliver."""
    if size <= tile:
        return [0]
    count = math.ceil((size - overlap) / (tile - overlap))
    return [round((size - tile) * at / (count - 1)) for at in range(count)]


def _fade(size: int, before: int, after: int, device):
    """How much a tile counts along one side: rising over ``before``, falling over ``after``."""
    made = torch.ones(size, device=device)
    for width, end in ((before, False), (after, True)):
        if width > 0:
            ramp = 0.5 - 0.5 * torch.cos((torch.arange(width, device=device) + 0.5) / width * math.pi)
            if end:
                made[size - width:] = ramp.flip(0)
            else:
                made[:width] = ramp
    return made


def blended(work, given, tile: int, overlap: int, up: int, down: int, depth: int, told):
    """``work`` over ``given`` (1, C, H, W) a tile at a time, where the tiles overlap one fading into
    the next. What it makes is ``up`` / ``down`` times the size of what it is given."""
    height, width = given.shape[2:]
    downs, acrosses = starts(height, tile, overlap), starts(width, tile, overlap)
    if len(downs) == len(acrosses) == 1:
        made = work(given)
        told()
        return made
    out = torch.zeros((1, depth, height * up // down, width * up // down), device=given.device)
    total = torch.zeros((1, 1, *out.shape[2:]), device=given.device)

    def shared(places, at, size):
        end = places[at] + size
        return (places[at - 1] + size - places[at] if at else 0,
                end - places[at + 1] if at + 1 < len(places) else 0)

    for row, top in enumerate(downs):
        high = min(tile, height)
        fade_down = _fade(high * up // down, *(each * up // down for each in shared(downs, row, high)), given.device)
        for column, left in enumerate(acrosses):
            wide = min(tile, width)
            fade_across = _fade(wide * up // down, *(each * up // down for each in shared(acrosses, column, wide)),
                                given.device)
            weight = fade_down[:, None] * fade_across[None]
            y, x = top * up // down, left * up // down
            place = (..., slice(y, y + weight.shape[0]), slice(x, x + weight.shape[1]))
            out[place] += work(given[:, :, top:top + high, left:left + wide]) * weight
            total[place] += weight
            told()
    return out.div_(total)


# ------------------------------------------------------------------ the transformer --


def windows(height: int, width: int, shifted: bool) -> list:
    """The transformer's windows, as (top, bottom, left, right) in tokens: about nine to a picture of
    1280 by 720 and more to a larger one, every other block moved by half a window."""
    scale = math.sqrt((45 * 80) / (height * width))
    high = math.ceil(round(height * scale) / WINDOWS)
    wide = math.ceil(round(width * scale) / WINDOWS)

    def cut(size, window):
        shift = 0.5 if shifted and window < size else 0
        count = math.ceil((size - shift) / window) + (1 if shift else 0) if shifted else math.ceil(size / window)
        edges = [(max(int((at - shift) * window), 0), min(int((at - shift + 1) * window), size)) for at in range(count)]
        return [(first, last) for first, last in edges if last > first]

    return [(top, bottom, left, right) for left, right in cut(width, wide) for top, bottom in cut(height, high)]


def _angles(positions):
    """The rotary position of each token, from its place along each of three axes."""
    device = positions.device
    rates = 1.0 / 10000 ** (torch.arange(0, 42, 2, device=device).float() / 42)
    angles = positions.float()[:, :, None] * rates
    angles = angles[..., None].expand(*angles.shape, 2).flatten(1)
    return angles.cos(), angles.sin()


def _turned(x, angles):
    """``x`` (..., tokens, HEAD) turned by its tokens' positions; the last two numbers stay."""
    cos, sin = angles
    size = cos.shape[-1]
    turn = x[..., :size]
    other = torch.stack((-turn[..., 1::2], turn[..., 0::2]), -1).flatten(-2)
    return torch.cat((turn * cos + other * sin, x[..., size:]), -1)


def _rms(x, weight=None):
    made = x / torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
    return made if weight is None else made * weight


class Transformer:
    def __init__(self, path, device, dtype):
        self.held, self.device, self.dtype = read_transformer(path, device), device, dtype

    def _weight(self, name, dtype):
        packed, tensor, shape = self.held[name]
        return unpack_q5_k(tensor, shape, torch.float16 if tensor.is_cuda else torch.float32).to(dtype) \
            if packed else tensor.to(dtype)

    def _linear(self, name, dtype=None):
        """The layer ``name``, unpacked for as long as what this returns is held."""
        dtype = dtype or self.dtype
        weight = self._weight(name + ".weight", dtype)
        bias = self._weight(name + ".bias", dtype) if name + ".bias" in self.held else None
        return lambda x: F.linear(x.to(dtype), weight, bias)

    def _number(self, name):
        return self._weight(name, torch.float32)

    def _moment(self):
        """What the one step's time tells every block: a shift, a scale and a gate for its attention
        and for its MLP."""
        rates = torch.exp(-math.log(10000) * torch.arange(128, device=self.device).float() / 128)
        x = torch.cat([torch.sin(STEP * rates), torch.cos(STEP * rates)])[None]
        for at, name in enumerate(("proj_in", "proj_hid", "proj_out")):
            x = self._linear("emb_in." + name, torch.float32)(F.silu(x) if at else x)
        return x.reshape(WIDTH, 2, 3)

    def _attend(self, at, x, text, moment, places, spots, last):
        which = ("vid", "txt") if at < OWN_TEXT else ("all", "all")
        shift, scale, gate = moment[:, 0].unbind(-1)
        name = f"blocks.{at}."

        def told(kind, part, base):
            return base + self._number(f"{name}ada.{kind}.attn_{part}")

        def read(kind, layer, given, timed=True):
            """The query, key and value of some tokens."""
            made = _rms(given)
            if timed:
                made = made * told(kind, "scale", scale) + told(kind, "shift", shift)
            made = layer(made).unflatten(-1, (3, WIDTH // HEAD, HEAD)).movedim(-3, 0)
            query, key, value = made.transpose(-2, -3).unbind(0)
            return (_rms(query, self._number(f"{name}attn.norm_q.{kind}.weight")),
                    _rms(key, self._number(f"{name}attn.norm_k.{kind}.weight")), value)

        layers = {kind: self._linear(f"{name}attn.proj_qkv.{kind}") for kind in dict.fromkeys(which)}
        words = text.shape[0]
        # The last block's text is not told the time: nothing is made of it after.
        query, key, words_value = read(which[1], layers[which[1]], text, timed=not last)
        query, key = _turned(query, spots["text"]), _turned(key, spots["text"])
        out = {kind: self._linear(f"{name}attn.proj_out.{kind}") for kind in dict.fromkeys(which)}
        gates = [told(kind, "gate", gate) for kind in which]
        pooled, count = 0.0, 0
        for shape, index in places:
            for some in index.split(max(1, WINDOW_TOKENS // index.shape[1])):
                q, k, v = read(which[0], layers[which[0]], x[some])
                q, k = _turned(q, spots[shape]), _turned(k, spots[shape])
                each = len(some)
                seen = F.scaled_dot_product_attention(
                    *(torch.cat((mine, theirs.expand(each, *theirs.shape)), 2).to(self.dtype)
                      for mine, theirs in ((q, query), (k, key), (v, words_value))))
                seen = seen.transpose(1, 2).flatten(2)
                # Its tokens are in no other window of this block, so they are changed where they lie.
                x[some] += out[which[0]](seen[:, :-words]).float() * gates[0]
                pooled = pooled + seen[:, -words:].float().sum(0)
                count += each
        # The text is in every window; what each made of it is averaged.
        return text if last else text + out[which[1]](pooled / count).float() * gates[1]

    def _think(self, at, kind, x, moment):
        name = f"blocks.{at}."
        shift, scale, gate = (each + self._number(f"{name}ada.{kind}.mlp_{part}") for part, each in
                              zip(("shift", "scale", "gate"), moment[:, 1].unbind(-1)))
        gated, plain, back = (self._linear(f"{name}mlp.{kind}.{part}") for part in ("proj_in_gate", "proj_in", "proj_out"))
        for some in x.split(MLP_TOKENS):
            given = (_rms(some) * scale + shift).to(self.dtype)
            some += back(F.silu(gated(given)).mul_(plain(given))).float() * gate

    def __call__(self, noise, latent, words, told):
        """What the picture's latent (16, H, W) becomes in one step from ``noise`` (H, W, 16)."""
        device = self.device
        high, wide = latent.shape[1] // 2, latent.shape[2] // 2
        given = torch.cat([noise, latent.movedim(0, -1), torch.ones(*noise.shape[:2], 1, device=device)], -1)
        x = given.reshape(high, 2, wide, 2, 33).transpose(1, 2).reshape(high * wide, 132)
        x = self._linear("vid_in.proj")(x).float()
        text = self._linear("txt_in")(words).float()
        moment = self._moment()
        count = len(text)
        spots = {"text": _angles(torch.arange(count, device=device)[:, None].expand(count, 3))}
        numbered = torch.arange(high * wide, device=device).reshape(high, wide)
        plans = []
        for shifted in (False, True):
            alike: dict = {}
            for top, bottom, left, right in windows(high, wide, shifted):
                alike.setdefault((bottom - top, right - left), []).append(numbered[top:bottom, left:right].reshape(-1))
            plans.append([(shape, torch.stack(found)) for shape, found in alike.items()])
            for tall, broad in alike:
                down, across = torch.meshgrid(torch.arange(tall, device=device), torch.arange(broad, device=device),
                                              indexing="ij")
                spots[(tall, broad)] = _angles(torch.stack(
                    (torch.full((tall * broad,), count, device=device), down.reshape(-1), across.reshape(-1)), 1))
        for at in range(BLOCKS):
            last = at == BLOCKS - 1
            text = self._attend(at, x, text, moment, plans[at % 2], spots, last)
            self._think(at, "vid" if at < OWN_TEXT else "all", x, moment)
            if not last:
                self._think(at, "txt" if at < OWN_TEXT else "all", text, moment)
            told()
        shift, scale = (moment[:, 0, part] + self._number("vid_out_ada.out_" + name)
                        for part, name in enumerate(("shift", "scale")))
        x = _rms(x, self._number("vid_out_norm.weight")) * scale + shift
        flow = self._linear("vid_out.proj", torch.float32)(x)
        flow = flow.reshape(high, wide, 2, 2, 16).transpose(1, 2).reshape(high * 2, wide * 2, 16)
        return (noise - flow).movedim(-1, 0)


# ---------------------------------------------------------------------- the colours --

_TO_XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
_FROM_XYZ = ((3.2404542, -1.5371385, -0.4985314), (-0.9692660, 1.8760108, 0.0415560),
             (0.0556434, -0.2040259, 1.0572252))
_WHITE = (0.95047, 1.0, 1.08883)


def _levels(x):
    """``x`` (3, H, W) as what is broad in it: five blurs, each twice as wide as the one before."""
    line = torch.tensor([0.25, 0.5, 0.25], device=x.device)
    kernel = (line[:, None] * line[None]).expand(3, 1, 3, 3)
    most = max(1, min(x.shape[-2:]) // 8)
    for at in range(5):
        wide = min(2 ** at, most)
        x = F.conv2d(F.pad(x[None], (wide,) * 4, mode="replicate"), kernel, dilation=wide, groups=3)[0]
    return x


def _to_lab(x):
    x = torch.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    x = torch.einsum("ij,jhw->ihw", torch.tensor(_TO_XYZ, device=x.device), x)
    x /= torch.tensor(_WHITE, device=x.device)[:, None, None]
    edge = 6 / 29
    x = torch.where(x > edge ** 3, x.clamp_min(0) ** (1 / 3), (x * (29 / 3) ** 3 + 16) / 116)
    return torch.stack((x[1] * 116 - 16, (x[0] - x[1]) * 500, (x[1] - x[2]) * 200))


def _from_lab(x):
    y = (x[0] + 16) / 116
    x = torch.stack((x[1] / 500 + y, y, y - x[2] / 200))
    x = torch.where(x > 6 / 29, x ** 3, (x * 116 - 16) / (29 / 3) ** 3)
    x *= torch.tensor(_WHITE, device=x.device)[:, None, None]
    x = torch.einsum("ij,jhw->ihw", torch.tensor(_FROM_XYZ, device=x.device), x)
    return torch.where(x > 0.0031308, x.clamp_min(0) ** (1 / 2.4) * 1.055 - 0.055, x * 12.92).clamp_(0, 1)


def _ranked(made, given):
    """``made`` with ``given``'s own values, dealt out in ``made``'s order."""
    order = made.flatten().argsort()
    out = torch.empty_like(order, dtype=made.dtype)
    out[order] = given.flatten().sort().values
    return out.reshape(made.shape)


def coloured(made, given):
    """``made`` with ``given``'s colours (both (3, H, W), -1 to 1): what is broad is ``given``'s, and
    in Lab the two colours are matched whole and the lightness a fifth."""
    made = made.sub(_levels(made)).add_(_levels(given)).clamp_(-1, 1)
    made, given = _to_lab(made.add_(1).mul_(0.5)), _to_lab(given.add(1).mul_(0.5).clamp_(0, 1))
    for at, share in ((0, 0.2), (1, 1.0), (2, 1.0)):
        made[at].lerp_(_ranked(made[at], given[at]), share)
    del given
    return _from_lab(made)


# ------------------------------------------------------------------------ the picture --


def steps(width: int, height: int) -> int:
    """How often ``told`` is called for a picture made ``width`` by ``height``."""
    sides = [math.ceil(size / MULTIPLE) * MULTIPLE for size in (width, height)]
    return 2 * math.prod(len(starts(size, TILE, OVERLAP)) for size in sides) + BLOCKS + 1


class Still:
    """The network on one device, for as many pictures as it is given."""

    def __init__(self, transformer: str, autoencoder: str, words: str, device="cuda:0", dtype=torch.bfloat16):
        self.device = torch.device(device)
        self.words = torch.load(words, map_location=self.device, weights_only=True).float()
        self.autoencoder = Autoencoder(autoencoder, self.device, dtype)
        self.transformer = Transformer(transformer, self.device, dtype)

    @torch.inference_mode()
    def __call__(self, rgb, width: int, height: int, told=lambda: None, seed: int = 42):
        """``rgb`` (H, W, 3 bytes, a tensor) made ``width`` by ``height``, the same way for one seed."""
        given = rgb.to(self.device).movedim(-1, 0)[None].float().div_(255)
        given = F.interpolate(given, (height, width), mode="bicubic", antialias=True, align_corners=False)
        given = given.clamp_(0, 1).mul_(2).sub_(1)
        padded = F.pad(given, (0, -width % MULTIPLE, 0, -height % MULTIPLE), mode="replicate")
        latent = blended(self.autoencoder.encode_tile, padded, TILE, OVERLAP, 1, 8, 16, told)[0] * SCALE
        del padded
        noise = torch.randn((*latent.shape[1:], 16), generator=torch.Generator().manual_seed(seed)).to(self.device)
        latent = self.transformer(noise, latent, self.words, told) / SCALE
        del noise
        made = blended(self.autoencoder.decode_tile, latent[None], TILE // 8, OVERLAP // 8, 8, 1, 3, told)
        made = coloured(made[0, :, :height, :width], given[0])
        if not bool(torch.isfinite(made).all()):
            raise ArithmeticError("the answer is not a picture")
        made = made.mul_(255).round_().byte().movedim(0, -1).cpu()
        told()
        return made
