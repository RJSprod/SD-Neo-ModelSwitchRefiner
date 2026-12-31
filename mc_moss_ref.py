"""MOSS Ref Fast: a character reference for MOSS-Image, from ImageStitch's picture.

Asked for on 2026-12-22, of dawn66668888's ComfyUI-MOSS-Ref-Fast: "i want to still
imagestitch to provide the reference, but i want this new set of options in its own
accordion on the text to image tab. also, this should save a new macro type for moss, so
not image or edit, but ref." docs/31-moss-ref-fast.md is the record.

**Why it is not a LoRA.** Its file (``moss-asym-dual/1``) holds two sets of low-rank
weights for one MOSS-Image: ``ref``, on every linear of a block, used only while the
reference picture is read; and ``tgt``, on the attention alone, used only on the tokens of
the picture being made -- never on the prompt's. Beside them are a ``role`` added to the
time embedding while the reference is read, and ``r_kbias``, a bias on part of the
reference's keys. Merged into the model as a LoRA, both sets would act on everything at
once; and Forge's LoRA loader knows none of its key names, so it does nothing there.

**What a generation does.** The reference goes through the model once, at time zero, with
``ref`` on (:meth:`Session._read`), and each block's keys and values are kept. Every step
then runs as usual with each block's attention also looking at those keys and values and
``tgt`` on the picture's tokens (:func:`_run_block`). The reference's place among the
rotary positions follows the prompt's length and the picture's height (:class:`_Shift`),
so a batch of prompts, or a hires pass, needs no second reading.

**How it is put in.** Nothing of Forge's is patched. Forge Neo's MOSS-Image asks
``transformer_options["patches_replace"]["dit"][("single_block", i)]`` for each block, and
its sampler calls ``model_options["model_function_wrapper"]`` round each model call: the
script puts a wrapper on a clone of the generation's UNet (:meth:`Session.attach`), which
hands each block's replacement over for that call alone. The clone goes with the
generation, so nothing carries over to the next, or to another checkpoint.

The code is this repository's own, written from the file's format and MOSS-Image's
structure: neither the node's repository nor its page on Hugging Face carries a licence,
so nothing of it is copied here and its weights are the user's to download.
``tests/live/moss_ref_model_live.py`` runs it on Forge's own MOSS-Image, against what the
node made of the same numbers.

ImageStitch keeps the picture. Forge would also read it itself, for its own edit mode, so
while this is on ImageStitch is switched off for that generation (:func:`take_picture`)
and what it encoded before is forgotten.

Nothing here logs a path or a picture's name.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import struct
import threading
import time
from collections import OrderedDict

import mc_moss_ref_pictures
import mc_moss_ref_upscale

logger = logging.getLogger("model_chain")

FORMAT = "moss-asym-dual/1"
META_KEY = "moss_ref_adapter"
FOLDER = "moss_ref"
"""The adapters' own folder, in Forge's models folder. One in the LoRA folder is found
too, where the node's own instructions put it."""

READ_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
DRAW_TARGETS = ("q", "k", "v", "o")
DEFAULT_GAP = 4.0
MAX_HEADER = 64 * 1024 * 1024

TOKEN = 16
"""Pixels a side to one of MOSS-Image's tokens."""

ACCORDION_ID = "mc-moss-ref"
SWITCH_ID = ACCORDION_ID + "-checkbox"
"""Forge's InputAccordion gives its switch the accordion's id and this ending."""
ADAPTER_ID = "mc-moss-ref-adapter"

INFOTEXT = {"adapter": "MOSS Ref adapter", "strength": "MOSS Ref strength",
            "size": "MOSS Ref size", "end": "MOSS Ref end", "negative": "MOSS Ref negative",
            "sharpen": "MOSS Ref sharpen"}

STRENGTH, SIZE, END = 1.0, 1.0, 1.0
"""What the author made their newest adapter's samples with, every one; the node itself still
starts the size at 0.5, which the first adapter's were made with (docs/31 §9)."""

ACTIVE = "_mc_moss_ref"
"""Set on a generation this is on for: its :class:`Session`."""
STITCH = "_mc_moss_ref_stitch"
"""What ImageStitch's controls held before :func:`take_picture` switched it off, for a
Stage 2 that passes its pictures through (``mc_references.stitch_arguments``)."""


class Refused(RuntimeError):
    """Why MOSS Ref Fast cannot run, in a sentence for the screen."""


NO_ADAPTER = ("MOSS Ref Fast has no adapter yet. Download it once under Settings, Model Chain: "
              "MOSS Ref Fast.")
NO_PICTURE = ("MOSS Ref Fast is on and ImageStitch has no picture for it. Turn ImageStitch on and "
              "add the reference picture, or turn MOSS Ref Fast off.")
TOO_OLD = ("This Forge's MOSS-Image is not one MOSS Ref Fast can work with. Update Forge Neo, or "
           "turn MOSS Ref Fast off.")


# ------------------------------------------------------------------- the files --


def _header(path: str) -> dict:
    """A safetensors file's header, or {} for a file that has none."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(8)
            if len(head) != 8:
                return {}
            (size,) = struct.unpack("<Q", head)
            if not 0 < size <= MAX_HEADER:
                return {}
            found = json.loads(handle.read(size))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def describe(path: str) -> dict | None:
    """What a file says of itself when it is an adapter of :data:`FORMAT`, else None:
    ``{layers, rank, alpha, h_gap}``. Reads its header alone."""
    header = _header(path)
    meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
    try:
        said = json.loads(meta.get(META_KEY) or "{}")
    except ValueError:
        said = {}
    if not isinstance(said, dict) or said.get("format") != FORMAT:
        return None
    if "ref.layers.0.q.A" not in header or "tgt.layers.0.q.A" not in header:
        return None
    try:
        rank = int(said.get("rank") or header["ref.layers.0.q.A"]["shape"][0])
        return {"layers": int(said.get("layers") or 42), "rank": rank,
                "alpha": float(said.get("alpha") or rank),
                "h_gap": float(DEFAULT_GAP if said.get("h_gap") is None else said["h_gap"])}
    except (TypeError, ValueError, KeyError, IndexError):
        return None


def folders() -> list:
    """Where adapters are looked for: their own folder, then Forge's LoRA folder."""
    found = []
    try:
        found.append((str(own_folder()), False))
    except Exception:
        logger.debug("Model Chain: Forge's models folder could not be read", exc_info=True)
    try:
        from mc_lora_common import lora_directories

        found.extend((str(folder), True) for folder in lora_directories())
    except Exception:
        logger.debug("Model Chain: Forge's LoRA folder could not be read", exc_info=True)
    return found


def own_folder() -> str:
    """The adapters' own folder in Forge's models folder, where Settings downloads one."""
    from modules import paths

    return os.path.join(str(paths.models_path), FOLDER)


def adapters() -> dict:
    """``{file name: path}`` of every adapter found, newest name first. In the LoRA folder
    only a file whose name says MOSS and ref is opened, so a large library costs nothing."""
    found = {}
    for folder, shared_with_loras in folders():
        try:
            walked = list(os.walk(folder, followlinks=True))
        except OSError:
            continue
        for root, _, names in walked:
            for name in names:
                low = name.lower()
                if not low.endswith(".safetensors") or name in found:
                    continue
                if shared_with_loras and not ("moss" in low and "ref" in low):
                    continue
                path = os.path.join(root, name)
                if describe(path) is not None:
                    found[name] = path
    return dict(sorted(found.items(), reverse=True))


def _adapter_path(name) -> str:
    wanted = str(name or "").strip()
    found = adapters()
    if not found:
        raise Refused(NO_ADAPTER)
    if not wanted:
        # Nothing chosen, as on a page drawn before the download: the newest there is.
        return next(iter(found.values()))
    path = found.get(wanted)
    if path is None:
        raise Refused("MOSS Ref Fast's adapter is not in models/moss_ref or the LoRA folder any "
                      "more. Choose another under Adapter in MOSS Ref Fast.")
    return path


def adapter_refusal(name) -> str:
    """Why a run with the adapter ``name`` cannot begin, or ``""``."""
    try:
        _adapter_path(name)
    except Refused as said:
        return str(said)
    return ""


class Adapter:
    """One adapter's weights, in system RAM."""

    def __init__(self, path: str):
        from safetensors import safe_open

        said = describe(path)
        if said is None:
            raise Refused("That file is not a MOSS Ref Fast v2 adapter.")
        self.layers = said["layers"]
        self.scale = said["alpha"] / max(1, said["rank"])
        self.h_gap = said["h_gap"]
        self.read, self.draw = [], []
        try:
            with safe_open(path, framework="pt") as held:
                for layer in range(self.layers):
                    self.read.append({target: (held.get_tensor(f"ref.layers.{layer}.{target}.A"),
                                               held.get_tensor(f"ref.layers.{layer}.{target}.B"))
                                      for target in READ_TARGETS})
                    self.draw.append({target: (held.get_tensor(f"tgt.layers.{layer}.{target}.A"),
                                               held.get_tensor(f"tgt.layers.{layer}.{target}.B"))
                                      for target in DRAW_TARGETS})
                keys = set(held.keys())
                self.role = held.get_tensor("role").float() if "role" in keys else None
                self.key_bias = held.get_tensor("r_kbias").float() if "r_kbias" in keys else None
        except Refused:
            raise
        except Exception as error:
            logger.warning("Model Chain: a MOSS Ref Fast adapter could not be read (%s)",
                           type(error).__name__)
            raise Refused("MOSS Ref Fast's adapter could not be read: the file is incomplete. "
                          "Download it again.")

    @property
    def nbytes(self) -> int:
        return sum(each.numel() * each.element_size() for side in (self.read, self.draw)
                   for layer in side for pair in layer.values() for each in pair)


_lock = threading.Lock()
_held: dict = {"key": None, "adapter": None}
_latents: OrderedDict = OrderedDict()
MAX_LATENTS = 4
_session = None


def load(name) -> Adapter:
    """The adapter ``name``, read once and kept until another is used or this is off."""
    path = _adapter_path(name)
    stat = os.stat(path)
    key = (path, stat.st_mtime_ns, stat.st_size)
    with _lock:
        if _held["key"] == key:
            return _held["adapter"]
        _held.update(key=None, adapter=None)
        adapter = Adapter(path)
        _held.update(key=key, adapter=adapter)
    logger.info("Model Chain: MOSS Ref Fast read its adapter (%d layers, %.0f MB)", adapter.layers,
                adapter.nbytes / 2 ** 20)
    return adapter


def forget() -> None:
    """Let go of everything held: the adapter, the pictures' latents and any session."""
    end()
    with _lock:
        _held.update(key=None, adapter=None)
        _latents.clear()


# ----------------------------------------------------------------- the picture --


def reference_size(width: int, height: int, megapixels: float) -> tuple:
    """The size a reference is read at: its own shape at ``megapixels``, each side whole
    tokens. A smaller one is enlarged to it: a 400 x 400 snapshot is 625 tokens beside the
    3,072 of a 768 x 1024 picture, too few to hold its person against the adapter's own idea
    of one (docs/31 §10). The author's node leaves a small one small."""
    wanted = int(round(float(megapixels) * 1024 * 1024))
    scale = math.sqrt(wanted / max(1, width * height))
    return (max(TOKEN, int(width * scale + 1e-6) // TOKEN * TOKEN),
            max(TOKEN, int(height * scale + 1e-6) // TOKEN * TOKEN))


UNSHARPENED = ("The reference picture was not sharpened. SeedVR2, which does it, can be downloaded under "
               "Settings, Model Chain: MOSS Ref Fast.")


def fitted(picture, megapixels: float, sharpen: bool = False, tick=None, say=None) -> tuple:
    """``picture`` at :func:`reference_size`, and whether it was sharpened: scaled to cover it and cut at the middle,
    anything see-through on white. With ``sharpen`` every picture, whatever its size, is made
    sharp at the size it is read at (:mod:`mc_moss_ref_upscale`): "I want it to always run a pass
    on the input image and size down if it has to". One larger than that is brought down first."""
    from PIL import Image

    picture = mc_moss_ref_upscale.on_white(picture)
    width, height = picture.size
    across, down = reference_size(width, height, megapixels)
    scale = max(across / width, down / height)
    wide, tall = max(across, math.ceil(width * scale)), max(down, math.ceil(height * scale))
    sharpened = False
    if sharpen:
        if scale < 1.0:
            picture = picture.resize((wide, tall), Image.LANCZOS)
        made = mc_moss_ref_upscale.sharpened(picture, (wide, tall), tick, say)
        sharpened, picture = made is not None, picture if made is None else made
    if picture.size != (wide, tall):
        picture = picture.resize((wide, tall), Image.LANCZOS)
    left, top = (wide - across) // 2, (tall - down) // 2
    return picture.crop((left, top, left + across, top + down)), sharpened


SHARPENING = "Sharpening the reference picture"


@contextlib.contextmanager
def _progress():
    """The sharpening on Forge's own progress bar, which has nothing to show before the first
    sampling step (2026-12-29: "make sure winky progress is captured in progress bar"): the
    bar filled a step at a time under :data:`SHARPENING` and what it waits for, then given back as
    Forge begins a generation, its clock started again so the time left is the pictures' own.
    Interrupt and Skip end the sharpening, and the wait for a card, and the picture is resized
    plainly. Gives what :func:`mc_moss_ref_upscale.sharpened` calls: ``tick`` and ``say``."""
    try:
        from modules import shared

        state = shared.state
        held = {name: getattr(state, name) for name in ("job_count", "sampling_steps", "sampling_step",
                                                        "textinfo")}
    except Exception:
        yield None, None
        return
    began, words = False, SHARPENING

    def say(doing: str) -> None:
        nonlocal words
        words = f"{SHARPENING}: {doing[:1].lower()}{doing[1:]}"

    def tick(done: int, steps: int) -> bool:
        nonlocal began
        began = True
        state.job_count, state.sampling_steps, state.sampling_step = 1, steps, done
        state.textinfo = words
        return bool(getattr(state, "interrupted", False) or getattr(state, "skipped", False)
                    or getattr(state, "stopping_generation", False))

    try:
        yield tick, say
    finally:
        if began:
            for name, value in held.items():
                setattr(state, name, value)
            state.time_start = time.time()


def prepared(picture, source: str, megapixels: float, sharpen: bool) -> tuple:
    """``picture`` :func:`fitted`, and the name it is kept under (:mod:`mc_moss_ref_pictures`):
    read back when this very result was made before. ``source`` is its pixels' digest."""
    wanted = reference_size(*picture.size, megapixels)

    def named(sharp: bool) -> str:
        return mc_moss_ref_pictures.name_of(source, picture.size, wanted, mc_moss_ref_upscale.MADE_BY if sharp else "")

    name = named(sharpen)
    made = mc_moss_ref_pictures.read(name, wanted)
    if made is not None:
        logger.info("Model Chain: MOSS Ref Fast had this reference ready from before, at %dx%d", *wanted)
        mc_moss_ref_pictures.keep(name, made)
        return made, name
    with _progress() as (tick, say):
        made, sharpened = fitted(picture, megapixels, sharpen, tick, say)
    name = named(sharpened)
    mc_moss_ref_pictures.keep(name, made, again=True)
    return made, name


def take_picture(p):
    """ImageStitch's first picture for ``p``, and how many it holds, with ImageStitch
    switched off for this generation so Forge does not also read it for its own edit mode.
    ``(None, 0)`` when ImageStitch is off or empty; nothing is changed then."""
    import mc_references

    script = mc_references.find_stitch_script(p)
    held = mc_references.stitch_arguments(p)
    if script is None or not held or not held[0]:
        return None, 0
    pictures = mc_references.extract_images(held[1])
    if not pictures:
        return None, 0
    setattr(p, STITCH, held)
    args = list(p.script_args)
    args[script.args_from] = False
    p.script_args = tuple(args) if isinstance(p.script_args, tuple) else args
    # Forge orders the scripts: ImageStitch may have run already for this generation, and
    # what it encoded for an earlier one stays on the engine until it is told otherwise.
    engine = getattr(p, "sd_model", None)
    encoded = bool(getattr(engine, "ref_latents", None))
    if encoded or getattr(type(script), "cached_parameters", None) is not None:
        try:
            p.clear_prompt_cache()
            engine.clear_references()
            type(script).cached_parameters = None
        except Exception:
            logger.warning("Model Chain: Forge's own reference could not be cleared for MOSS Ref "
                           "Fast", exc_info=True)
    return pictures[0], len(pictures)


def _latent(engine, picture, megapixels: float, sharpen: bool = False):
    """``picture`` as MOSS-Image's own latent, in system RAM; the last few are kept, so a
    second generation from one picture needs no VAE. The picture it was made from is kept on
    disk (:func:`prepared`)."""
    import numpy as np
    import torch

    given = np.asarray(picture.convert("RGBA"), dtype=np.uint8)
    sharpen = bool(sharpen and mc_moss_ref_upscale.ready())
    source = hashlib.sha256(given.tobytes()).hexdigest()
    key = (source, picture.size, reference_size(*picture.size, megapixels), sharpen, _vae_key())
    with _lock:
        held = _latents.get(key)
        if held is not None:
            _latents.move_to_end(key)
    if held is not None:
        latent, made, name = held
        mc_moss_ref_pictures.keep(name, made)
        return latent
    made, name = prepared(picture, source, megapixels, sharpen)
    pixels = np.asarray(made, dtype=np.uint8)
    tensor = torch.from_numpy(pixels.astype(np.float32) / 255.0).unsqueeze(0)
    vae = engine.forge_objects.vae
    with torch.inference_mode():
        latent = vae.first_stage_model.process_in(vae.encode(tensor))
    if latent.ndim == 5 and latent.shape[2] == 1:
        latent = latent.squeeze(2)
    latent = latent.detach().float().cpu().clone()
    with _lock:
        _latents[key] = (latent, made, name)
        while len(_latents) > MAX_LATENTS:
            _latents.popitem(last=False)
    return latent


def _vae_key() -> str:
    try:
        from modules import sd_models

        return str(sd_models.model_data.forge_loading_parameters)
    except Exception:
        return ""


# ------------------------------------------------------------------- the model --


def _moss():
    """Forge's MOSS-Image module, or :class:`Refused` for one built another way."""
    try:
        from backend.nn import moss_image as moss

        attention = inspect.signature(moss.attention).parameters
        if not {"ref_kv", "kv_out", "transformer_options"} <= set(attention):
            raise Refused(TOO_OLD)
        for name in ("modulate", "residual", "situ", "linear_input_act", "fp16_fix",
                     "timestep_embedding", "MOSSImage"):
            getattr(moss, name)
    except Refused:
        raise
    except Exception:
        raise Refused(TOO_OLD)
    return moss


def is_moss(model) -> bool:
    """Whether ``model`` (Forge's engine) holds Forge Neo's MOSS-Image."""
    try:
        inner = model.forge_objects.unet.model.diffusion_model
    except AttributeError:
        return False
    return type(inner).__name__ == "MOSSImage" and hasattr(inner, "layers") and hasattr(inner, "rope")


def _on(layers: list, device, dtype) -> list:
    return [{target: (down.to(device=device, dtype=dtype), up.to(device=device, dtype=dtype))
             for target, (down, up) in layer.items()} for layer in layers]


def _delta(pair, x, scale: float):
    import torch.nn.functional as F

    down, up = pair
    return F.linear(F.linear(x, down), up) * scale


def _attend_inputs(block, y, side: dict, scale: float, tokens: slice):
    """A block's queries, keys and values from ``y``, with ``side``'s own added on
    ``tokens``. A checkpoint may hold the three as one linear or as three."""
    if getattr(block, "fused_qkv", False):
        three = block.proj["qkv"](y).chunk(3, dim=-1)
    else:
        three = tuple(block.proj[name](y) for name in ("q", "k", "v"))
    given = y[:, tokens]
    for name, held in zip(("q", "k", "v"), three):
        held[:, tokens] += _delta(side[name], given, scale).to(held.dtype)
    return three


def _read_block(moss, block, side: dict, scale: float, x, mod, pe, keep):
    """One block while the reference is read: every linear with its own low-rank part."""
    whole = slice(None)
    y = moss.modulate(x, block.norm1, mod, 0, None)
    q, k, v = _attend_inputs(block, y, side, scale, whole)
    seen = moss.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, {}, None, keep)
    x = moss.residual(x, block.proj["o"](seen) + _delta(side["o"], seen, scale), mod, 2, None)
    y = moss.modulate(x, block.norm2, mod, 3, None)
    wide = block.proj["ffn_up_gate"](y) + _delta(side["ffn_up_gate"], y, scale)
    # Forge folds the activation into the last linear on a quantised checkpoint, so the
    # low-rank part's own input is made here.
    added = _delta(side["ffn_down"], moss.situ(*wide.chunk(2, dim=-1)), scale)
    y = moss.linear_input_act(block.proj["ffn_down"], wide, "situ") + added
    return moss.fp16_fix(moss.residual(x, y, mod, 5, None))


def _run_block(moss, block, side: dict, scale: float, x, mod, pe, options, ref, kept, tokens: slice):
    """One block of a step that looks at the reference: ``kept`` beside its own keys and
    values, ``side`` on the picture's tokens, the rest as Forge has it."""
    y = moss.modulate(x, block.norm1, mod, 0, ref)
    q, k, v = _attend_inputs(block, y, side, scale, tokens)
    seen = moss.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, options, kept)
    out = block.proj["o"](seen)
    out[:, tokens] += _delta(side["o"], seen[:, tokens], scale).to(out.dtype)
    x = moss.residual(x, out, mod, 2, ref)
    y = block.proj["ffn_up_gate"](moss.modulate(x, block.norm2, mod, 3, ref))
    return moss.fp16_fix(moss.residual(
        x, moss.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5, ref))


class _Shift:
    """The reference's keys moved to their place for one call.

    MOSS-Image's rotary positions run over four axes -- reference, frame, height, width --
    and turning a key further along an axis is a plain rotation of that axis's pairs, a
    pair being entries ``j`` and ``j + half`` of a head. The keys are kept as read, at
    frame 0 and centred; the adapter was trained with them at the picture's own frame (the
    prompt's length) and just under it (``h_gap`` tokens clear of its lower edge). Turned
    for each call from the ones kept, so nothing adds up over the steps."""

    def __init__(self, model, device, frame: float, down: float):
        import torch

        axes = [int(size) // 2 for size in model.pe_embedder.axes_dim]
        self.half = sum(axes)
        theta = float(model.pe_embedder.theta)
        self.bias = slice(0, axes[0])
        self.turns = []
        for axis, by in ((1, frame), (2, down)):
            start = sum(axes[:axis])
            rate = theta ** (-torch.arange(axes[axis], dtype=torch.float64) / axes[axis])
            angle = rate * float(by)
            self.turns.append((slice(start, start + axes[axis]),
                               torch.cos(angle).to(device=device, dtype=torch.float32),
                               torch.sin(angle).to(device=device, dtype=torch.float32)))

    def keys(self, kept, heads: int, bias):
        """``kept`` (1, tokens, width) turned, with ``bias`` (heads, both halves) added."""
        found = kept.unflatten(-1, (heads, 2 * self.half)).clone()
        first, second = found[..., : self.half], found[..., self.half:]
        for pairs, cos, sin in self.turns:
            a, b = first[..., pairs].float(), second[..., pairs].float()
            # Both worked out before either is written: in float32 ``a`` is a view of it.
            turned, across = a * cos - b * sin, a * sin + b * cos
            first[..., pairs] = turned.to(found.dtype)
            second[..., pairs] = across.to(found.dtype)
        if bias is not None:
            wide = self.bias.stop
            first[..., self.bias] += bias[:, :wide].to(found.dtype)
            second[..., self.bias] += bias[:, wide:].to(found.dtype)
        return found.flatten(-2)


class Session:
    """One generation's reference. Everything it puts on the card goes with :meth:`close`."""

    def __init__(self, adapter: Adapter | None = None, latent=None, strength: float = STRENGTH,
                 end: float = END, negative: bool = False, refusal: str = ""):
        self.adapter = adapter
        self.latent = latent
        self.strength = float(strength)
        self.end = min(1.0, max(0.0, float(end)))
        self.negative = bool(negative)
        self.refusal = refusal
        self._kept = None
        self._draw = None
        self._bias = None
        self._model = None
        self._on = None

    def close(self) -> None:
        self._kept = self._draw = self._bias = self._model = self._on = None

    def wanted_bytes(self, model, dtype_size: int) -> int:
        """What this puts on the card beside the model: the reference's keys and values and
        the adapter. 0 once they are there."""
        if self._kept is not None:
            return 0
        tokens = int(self.latent.shape[-1]) * int(self.latent.shape[-2])
        width = int(model.layers[0].norm1.weight.shape[-1])
        return (len(model.layers) * 2 * tokens * width * int(dtype_size)
                + self.adapter.nbytes)

    def attach(self, unet):
        """A clone of ``unet`` whose model calls look at the reference."""
        found = unet.clone()
        inner = found.model.diffusion_model
        if not self.refusal and hasattr(found, "add_extra_preserved_memory_during_sampling"):
            size = getattr(getattr(found.model, "computation_dtype", None), "itemsize", 2)
            found.add_extra_preserved_memory_during_sampling(self.wanted_bytes(inner, size))
        before = (found.model_options or {}).get("model_function_wrapper")
        until = 0.0
        if self.end < 1.0:
            until = float(found.model.predictor.percent_to_sigma(self.end)) - 1e-5

        def wrapper(apply_model, call):
            if self.refusal:
                # Here and not in a hook: Forge reports a script's error and makes the
                # picture anyway, without the reference and without a word on the page.
                raise Refused(self.refusal)
            call = self._call(inner, call, until)
            try:
                if before is not None:
                    return before(apply_model, call)
                return apply_model(call["input"], call["timestep"], **call["c"])
            except Exception:
                self.close()
                raise

        found.set_model_unet_function_wrapper(wrapper)
        return found

    def _call(self, model, call: dict, until: float) -> dict:
        """``call`` with each block's replacement in it, or as it was for one that does not
        look at the reference: the negative prompt's, or a step past the end."""
        marks = list(call.get("cond_or_uncond") or [0])
        reads = [self.negative or mark == 0 for mark in marks]
        sigma = float(call["timestep"].flatten()[0])
        if sigma < until or not any(reads):
            return call
        moss = _moss()
        x, c = call["input"], dict(call["c"])
        options = dict(c.get("transformer_options") or {})
        self._ready(moss, model, x.device)
        height, width = int(x.shape[-2]), int(x.shape[-1])
        shift = _Shift(model, x.device, float(c["c_crossattn"].shape[1]),
                       0.5 * (height + int(self.latent.shape[-2])) + self.adapter.h_gap)
        rows = None
        if not all(reads):
            each = x.shape[0] // len(marks)
            rows = [at * each + row for at, read in enumerate(reads) if read for row in range(each)]
        tokens = slice(0, height * width)
        replaced = dict(options.get("patches_replace") or {})
        blocks = dict(replaced.get("dit") or {})
        for index, block in enumerate(model.layers):
            # One already replaced is another's -- Skip Layer Guidance's -- and stays so.
            blocks.setdefault(("single_block", index),
                              self._replacement(moss, block, index, shift, tokens, rows))
        replaced["dit"] = blocks
        options["patches_replace"] = replaced
        c["transformer_options"] = options
        return {**call, "c": c}

    def _replacement(self, moss, block, index: int, shift, tokens: slice, rows):
        def looked(x, mod, pe, options, ref):
            kept = self._kept[:, index]
            bias = None if self._bias is None else self._bias[index] * self.strength
            keys = shift.keys(kept[:, 0], block.num_heads, bias)
            import torch

            beside = torch.stack((keys, kept[:, 1]), dim=1).expand(x.shape[0], -1, -1, -1)
            return _run_block(moss, block, self._draw[index], self.adapter.scale * self.strength,
                              x, mod, pe, options, ref, beside, tokens)

        def replacement(args, extra):
            x, mod, pe = args["img"], args["mod"], args["pe"]
            options, ref = args["transformer_options"], args["ref"]
            if rows is None:
                return {"img": looked(x, mod, pe, options, ref)}
            # Positive and negative in one call: only the positive's rows look, each row
            # being a picture of its own.
            import torch

            here = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
            here[rows] = True

            def some(chosen):
                return [each[chosen] if each.shape[0] == x.shape[0] else each for each in mod]

            out = torch.empty_like(x)
            out[~here] = block(x[~here], some(~here), pe, options, ref, None)
            out[here] = looked(x[here], some(here), pe, options, ref)
            return {"img": out}

        return replacement

    def _ready(self, moss, model, device) -> None:
        dtype = getattr(model, "computation_dtype", None)
        if dtype is None:
            import torch

            dtype = torch.float32
        if self._kept is not None and self._model is model and self._on == (device, dtype):
            return
        if len(model.layers) != self.adapter.layers:
            raise Refused(f"MOSS Ref Fast's adapter is for a MOSS-Image of {self.adapter.layers} "
                          f"layers, and the loaded one has {len(model.layers)}.")
        self.close()
        self._kept = self._read(moss, model, device, dtype)
        self._draw = _on(self.adapter.draw, device, dtype)
        self._bias = None if self.adapter.key_bias is None else self.adapter.key_bias.to(device)
        self._model, self._on = model, (device, dtype)

    def _read(self, moss, model, device, dtype):
        """The reference through the model once, at time zero: ``(1, layers, 2, tokens,
        width)``, each block's keys and values."""
    
        import torch

        began = time.perf_counter()
        with torch.no_grad():
            latent = self.latent.to(device=device, dtype=dtype)
            x = model.video_embedder(latent.flatten(2).transpose(1, 2))
            pe = model.rope(0, 0, 0, device, [tuple(latent.shape[-2:])])
            when = moss.timestep_embedding(torch.zeros(1, device=device), 256).to(dtype)
            when = model.time_embedding(when)
            if self.adapter.role is not None:
                when = when + self.adapter.role.to(device=device, dtype=when.dtype)
            mod = model.shared_block_modulation(when).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
            kept = x.new_empty((x.shape[0], len(model.layers), 2) + tuple(x.shape[1:]))
            for index, block in enumerate(model.layers):
                side = _on([self.adapter.read[index]], device, dtype)[0]
                x = _read_block(moss, block, side, self.adapter.scale, x, mod, pe, kept[:, index])
        logger.info("Model Chain: MOSS Ref Fast read the reference, %dx%d tokens, in %.1f s (%.0f MB "
                    "on the card for this generation)", latent.shape[-1], latent.shape[-2],
                    time.perf_counter() - began, kept.numel() * kept.element_size() / 2 ** 20)
        return kept


# ------------------------------------------------------------- one generation --


def begin(p, enabled, adapter, strength, size, end_at, negative, sharpen=True) -> Session | None:
    """The script's ``process``: this generation's session, or None when it is off or the
    loaded model is not MOSS-Image. What stops it is kept as the session's refusal, which
    the first model call raises, so the page and a macro's card say it."""
    end()
    if not enabled:
        with _lock:
            _held.update(key=None, adapter=None)
            _latents.clear()
        return None
    if not is_moss(getattr(p, "sd_model", None)):
        logger.info("Model Chain: MOSS Ref Fast is on and the loaded model is not MOSS-Image, so "
                    "it does nothing for this generation")
        return None
    global _session
    try:
        _moss()
        held = load(adapter)
        picture, count = take_picture(p)
        if picture is None:
            raise Refused(NO_PICTURE)
        session = Session(held, _latent(p.sd_model, picture, size, sharpen), strength, end_at, negative)
        if sharpen and not mc_moss_ref_upscale.ready():
            _comment(p, UNSHARPENED)
        if count > 1:
            logger.info("Model Chain: MOSS Ref Fast reads one picture; the first of ImageStitch's "
                        "%d was used", count)
            _comment(p, f"MOSS Ref Fast reads one picture: the first of ImageStitch's {count} was used.")
        p.extra_generation_params.update({
            INFOTEXT["adapter"]: os.path.basename(_adapter_path(adapter)), INFOTEXT["strength"]: float(strength),
            INFOTEXT["size"]: float(size), INFOTEXT["end"]: float(end_at),
            INFOTEXT["negative"]: bool(negative), INFOTEXT["sharpen"]: bool(sharpen)})
    except Refused as said:
        logger.warning("Model Chain: MOSS Ref Fast stopped this generation: %s", said)
        session = Session(refusal=str(said))
    except Exception as error:
        logger.warning("Model Chain: MOSS Ref Fast could not start (%s)", type(error).__name__,
                       exc_info=True)
        session = Session(refusal="MOSS Ref Fast could not read the reference picture "
                                  f"({type(error).__name__}). model_chain.log has the details.")
    setattr(p, ACTIVE, session)
    _session = session
    return session


def _comment(p, words: str) -> None:
    try:
        p.comment(words)
    except Exception:
        logger.debug("Model Chain: a comment could not be put on the result", exc_info=True)


def before_sampling(p) -> bool:
    """The script's ``process_before_every_sampling``: the first pass and Hires fix's, each
    on the UNet Forge made for it."""
    session = getattr(p, ACTIVE, None)
    if session is None or not is_moss(p.sd_model):
        return False
    p.sd_model.forge_objects.unet = session.attach(p.sd_model.forge_objects.unet)
    return True


def end(p=None) -> None:
    """The generation is over: what its session put on the card goes."""
    global _session
    for session in (getattr(p, ACTIVE, None), _session):
        if session is not None:
            session.close()
    _session = None
