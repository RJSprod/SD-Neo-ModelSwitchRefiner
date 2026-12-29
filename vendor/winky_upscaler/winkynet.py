"""WinkyNet: the network behind WinkyUpscaler 2.

Two scales:
  - detail branch, thin, full resolution: edges, text, fine texture
  - trunk, wide, half resolution: context for faces, blur and JPEG (1/4 of the cost per channel)
Design rules, all measured on a GTX 1660 Ti:
  - only 3x3, 1x1 and depthwise 7x7 convs: fast on DirectML FP32 and on ncnn/Vulkan FP16
  - no global statistics (SE, InstanceNorm...): images are processed in tiles, they would leave seams
  - sigmoid gate (bounded 0..1), safe in FP16. Two separate convs and NOT a Split: DirectML graph fusion gets
    Split -> Sigmoid -> Mul -> Conv wrong (up to 24/255 of error, even in FP32)
  - bilinear base as a fixed 3x3 conv in the ONNX files: FP16 Resize on ncnn drifts above 1024 px
  - RepConv3: several branches in training, a single 3x3 after fuse()
  - ReLU and NOT SiLU: with small signals SiLU and the gate are almost linear and the network stays a linear filter
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv3(nn.Module):
    """Training: 3x3 + (expanded 1x1 -> 3x3) + 1x1. After fuse(): one equivalent 3x3 conv."""

    def __init__(self, ci: int, co: int, expand: float = 1.5) -> None:
        super().__init__()
        m = int(co * expand)
        self.c3 = nn.Conv2d(ci, co, 3, padding=1)
        self.a1, self.a3 = nn.Conv2d(ci, m, 1, bias=False), nn.Conv2d(m, co, 3, padding=1, bias=False)
        self.c1 = nn.Conv2d(ci, co, 1, bias=False)
        self.fused: nn.Conv2d | None = None

    def forward(self, x):
        if self.fused is not None:
            return self.fused(x)
        with torch.autocast(x.device.type, enabled=False):  # the branches are linear: sum the weights (in FP32) and run one conv, same gradients at about half the cost
            w = self.weight()
        return F.conv2d(x, w, self.c3.bias, padding=1)

    def weight(self):
        a = self.a3.weight  # (o, m, 3, 3) x (m, i, 1, 1) -> (o, i, 3, 3)
        return self.c3.weight + (a.permute(0, 2, 3, 1).reshape(-1, a.shape[1]) @ self.a1.weight.flatten(1)).view(a.shape[0], 3, 3, -1).permute(0, 3, 1, 2) + F.pad(self.c1.weight, [1] * 4)

    @torch.no_grad()
    def fuse(self) -> None:
        w = self.weight()
        f = nn.Conv2d(w.shape[1], w.shape[0], 3, padding=1).to(w)
        f.weight.copy_(w); f.bias.copy_(self.c3.bias)
        self.fused = f
        del self.c3, self.a1, self.a3, self.c1


class Block(nn.Module):
    """Context (depthwise 7x7 + gate), then local structure (3x3), each with its own residual."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.value, self.gate, self.down = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.local = RepConv3(c, c)
        self.act = nn.ReLU()
        self.mix = nn.Conv2d(c, c, 1)
        for last in (self.down, self.mix):  # small but non-zero residuals: starting from zero the network never leaves the linear regime
            last.weight.data.mul_(.3); nn.init.zeros_(last.bias)

    def forward(self, x):
        d = self.dw(x)
        x = x + self.down(self.value(d) * torch.sigmoid(self.gate(d)))
        return x + self.mix(self.act(self.local(x)))


class Detail(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.a, self.b, self.act = RepConv3(c, c), RepConv3(c, c), nn.ReLU()

    def forward(self, x):
        return x + self.b(self.act(self.a(x)))


def bilinear_kernel(scale: int) -> torch.Tensor:
    """Weights of a 3x3 conv that, followed by PixelShuffle, equals bilinear upscaling (replicated border)."""
    d = torch.eye(9).view(9, 1, 3, 3)
    y = F.interpolate(d, scale_factor=float(scale), mode="bilinear", align_corners=False)[..., scale:2 * scale, scale:2 * scale]
    k, w = y.reshape(9, scale * scale).T.reshape(scale * scale, 3, 3), torch.zeros(3 * scale * scale, 3, 3, 3)
    for c in range(3):
        w[c * scale * scale:(c + 1) * scale * scale, c] = k
    return w


class WinkyNet(nn.Module):
    def __init__(self, dim: int = 128, blocks: int = 16, detail: int = 48, pre: int = 1, post: int = 2, scale: int = 4, fine: tuple = ()) -> None:
        super().__init__()
        self.scale, self.gain = scale, 4.0  # centred and amplified input: signals of magnitude around 1
        self.head = nn.Conv2d(3, detail, 3, padding=1)
        self.pre = nn.Sequential(*[Detail(detail) for _ in range(pre)])
        self.to_half = nn.Conv2d(detail, dim, 2, stride=2)  # like PixelUnshuffle + 1x1: no pixel is thrown away
        self.trunk = nn.Sequential(*[Block(dim) for _ in range(blocks)])
        self.to_full = nn.Sequential(nn.Conv2d(dim, detail * 4, 1), nn.PixelShuffle(2))
        self.post = nn.Sequential(*[Detail(detail) for _ in range(post)])
        self.shuffle = nn.PixelShuffle(scale)
        if fine:  # two x2 steps and a last full-size conv: every pixel sees its neighbours, not just its place in the 4x4 block
            a, b = fine; self.tail = nn.Conv2d(b, 3, 3, padding=1); up = nn.Conv2d(detail, a * 4, 3, padding=1), nn.Conv2d(a, b * 4, 3, padding=1)
            for c in up: w = c.weight.data; w.copy_(w[::4].repeat_interleave(4, 0)); nn.init.zeros_(c.bias)  # the 4 pixels of each block start equal (ICNR): no grid at the start
            self.up = nn.Sequential(up[0], nn.PixelShuffle(2), nn.ReLU(), up[1], nn.PixelShuffle(2), nn.ReLU())
        else: self.up = None; self.tail = nn.Conv2d(detail, 3 * scale * scale, 3, padding=1)
        self.register_buffer("base", bilinear_kernel(scale), persistent=False)
        nn.init.normal_(self.tail.weight, std=1e-3); nn.init.zeros_(self.tail.bias)  # at step 0 the output is bilinear

    def forward(self, x):
        h, w = x.shape[-2:]
        odd = not torch.onnx.is_in_onnx_export() and (h % 2 or w % 2)
        if odd:  # in the ONNX files both sides must be even: pad before calling them
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        z = x - .45
        f = self.pre(self.head(z * self.gain if self.gain != 1 else z))
        t = self.to_half(f)
        f = f + self.to_full(self.trunk(t) + t)
        r = self.post(f)
        r = self.shuffle(self.tail(r)) if self.up is None else self.tail(self.up(r))
        if torch.onnx.is_in_onnx_export():  # ONNX: base as a fixed 3x3 conv
            y = r + self.shuffle(F.conv2d(F.pad(x, [1] * 4, mode="replicate"), self.base.to(x)))
        else:  # PyTorch: same base, always in FP32, otherwise autocast rounds it to BF16 (about 1 level)
            y = r.float() + F.interpolate(x.float(), scale_factor=float(self.scale), mode="bilinear", align_corners=False)
        return y[..., :h * self.scale, :w * self.scale] if odd else y

    def fuse(self):
        for m in list(self.modules()):
            if isinstance(m, RepConv3) and m.fused is None:
                m.fuse()
        if getattr(self, "gain", 1.0) != 1:  # the gain moves into the weights: only one subtraction is left at inference
            self.head.weight.data.mul_(self.gain); self.gain = 1.0
        return self
