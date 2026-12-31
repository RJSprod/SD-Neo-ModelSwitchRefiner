"""A picture made larger and sharp with SeedVR2, for MOSS Ref Fast and Conversation+.

A MOSS Ref Fast reference is made sharp before it is read (asked for on 2026-12-29: "I want it to
always run a pass on the input image and size down if it has to"; a soft reference makes a soft
picture, docs/31 §11): :func:`sharpened`, at the very size it is read at. Conversation+'s
``@upscale`` makes a picture four times as large (:mod:`mc_plus_upscale`): :func:`enlarged`.

Which card, and in what order, is :mod:`mc_seedvr2_queue`'s. WinkyUpscaler 2 did this until
2026-12-30 (docs/31 §15).

The network is ``vendor/seedvr2`` (Apache-2.0); its two files of weights are downloaded by
:mod:`mc_moss_ref_setup` into ``models/seedvr2``. Without them, or if it fails, a reference is resized
plainly. Nothing here logs a path or a picture's name.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass

logger = logging.getLogger("model_chain")

FOLDER = "seedvr2"
NAME = "SeedVR2 3B"


@dataclass(frozen=True)
class Weights:
    file: str
    source: str
    size: int
    sha256: str


TRANSFORMER = Weights(
    "seedvr2_ema_3b-Q5_K_M.gguf", "https://huggingface.co/cmeka/SeedVR2-GGUF/resolve/de058a1261f2fc4bb41f39e9ddf313877e4ebf0d",
    2_411_661_664, "1d09f8894d1cc6c8545b8b5d29e337f2acf42cb14a0660539aea52acb0d22b28")
AUTOENCODER = Weights(
    "ema_vae_fp16.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/09ced71023636e9bc8cdf9cdecfb2625d1e691e8",
    501_324_814, "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1")
WEIGHTS = (TRANSFORMER, AUTOENCODER)

MADE_BY = TRANSFORMER.sha256 + " at the size it is read at, from a megapixel at most"
"""What a sharpened reference is kept under (:mod:`mc_moss_ref_pictures`)."""

TIMES = 4
MOST = 1024 * 1024
"""The most pixels SeedVR2 is ever given: 1 megapixel."""
LEAST = 0.4
"""The least of a soft reference's own size it is made at, before a plain resize to it."""


def folder() -> str:
    from modules import paths

    return os.path.join(str(paths.models_path), FOLDER)


def path(weights: Weights) -> str:
    return os.path.join(folder(), weights.file)


def here(weights: Weights) -> bool:
    try:
        return os.path.getsize(path(weights)) == weights.size
    except Exception:
        return False


def ready() -> bool:
    """Whether both files of its weights are here, whole."""
    return all(here(each) for each in WEIGHTS)


def on_white(picture):
    """``picture`` as RGB, anything see-through on white."""
    from PIL import Image

    if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
        held = picture.convert("RGBA")
        picture = Image.alpha_composite(Image.new("RGBA", held.size, (255, 255, 255, 255)), held)
    return picture.convert("RGB")


def capped(picture):
    """``picture``, brought down to :data:`MOST` pixels when it has more."""
    from PIL import Image

    width, height = picture.size
    if width * height <= MOST:
        return picture
    scale = math.sqrt(MOST / (width * height))
    # Down, never up: rounding may not take it over.
    return picture.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)


def enlarged(picture, size=None, tick=None, *, first=False, say=None):
    """``picture`` (RGB), :func:`capped`, as a sharp one of ``size``, four times as large when none
    is said. It waits
    for a graphics card as long as that takes (:func:`mc_seedvr2_queue.run`), and raises when it
    cannot be made, and ``mc_seedvr2_runtime.Stopped`` when ``tick`` says to stop. ``first``: a
    generation is waiting for it. ``say(words)`` is told what it is doing."""
    import mc_seedvr2_queue

    picture = capped(picture)
    return mc_seedvr2_queue.run(picture, size or tuple(side * TIMES for side in picture.size), tick, first=first,
                                say=say)


def sharpened(picture, size, tick=None, say=None):
    """A reference (RGB) :func:`enlarged` to ``size``, or None when it cannot be, or ``tick`` stopped
    it. One too soft for ``size`` is made sharp smaller and resized (:mod:`mc_upscale_blur`)."""
    if not ready():
        return None
    from mc_seedvr2_runtime import Failed, Stopped

    try:
        from PIL import Image

        import mc_upscale_blur

        made = enlarged(picture, mc_upscale_blur.made_at(picture, size, LEAST), tick, first=True, say=say)
        return made if made.size == tuple(size) else made.resize(size, Image.LANCZOS)
    except Stopped:
        logger.info("Model Chain: MOSS Ref Fast's sharpening was stopped; the reference is resized plainly")
    except Exception as error:
        logger.warning("Model Chain: MOSS Ref Fast could not sharpen the reference (%s); it is resized plainly",
                       error if isinstance(error, Failed) else type(error).__name__)
    return None
