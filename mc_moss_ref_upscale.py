"""A MOSS Ref Fast reference made sharp before it is read.

Asked for on 2026-12-29, of zyromay's WinkyUpscaler 2: "Can we implement this so that input
images get scaled up and then resized after?", and "I want it to always run a pass on the
input image and size down if it has to". A soft reference makes a soft picture (docs/31 §11).
Its Detailed model makes the reference four times as large and sharp, and it is resized to the
Reference size from there (:func:`mc_moss_ref.fitted`).

It runs on the processor, once a picture: the reference's latent is kept, and the card is the
image model's and the language model's to share.

Conversation+'s ``@upscale`` runs it too (:mod:`mc_plus_upscale`).

The network is ``vendor/winky_upscaler`` (Apache-2.0); the weights are downloaded beside the
adapter by :mod:`mc_moss_ref_setup`. Without them, or if it fails, the picture is resized
plainly. Nothing here logs a path or a picture's name.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

SOURCE = "https://github.com/zyromay/WinkyUpscaler-2"
REVISION = "8bde208a7184d18a4b571cb0e17b61f518d57535"
FILE = "WinkyUpscaler2-Detailed_x4.safetensors"
SIZE = 40_866_972
SHA256 = "fca51d75519d6b6650bdc26cc549805d29e6c6a1a63ad9909a53a052c814b231"
NETWORK = {"dim": 192, "blocks": 20, "detail": 64, "fine": (32, 16)}
"""The Detailed model's shape, as its author's ``upscale.py`` builds it."""

TIMES = 4
TILE, AROUND = 384, 32

CODE = Path(__file__).resolve().parent / "vendor" / "winky_upscaler" / "winkynet.py"


def path() -> str:
    import mc_moss_ref

    return os.path.join(mc_moss_ref.own_folder(), FILE)


def ready() -> bool:
    """Whether its weights are here, whole."""
    try:
        return os.path.getsize(path()) == SIZE
    except Exception:
        return False


def _network():
    from safetensors.torch import load_file

    spec = importlib.util.spec_from_file_location("mc_winkynet", CODE)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    net = code.WinkyNet(**NETWORK).fuse()
    net.load_state_dict(load_file(path()), strict=True)
    return net.eval()


class Stopped(Exception):
    """``tick`` asked it to stop."""


def on_white(picture):
    """``picture`` as RGB, anything see-through on white."""
    from PIL import Image

    if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
        held = picture.convert("RGBA")
        picture = Image.alpha_composite(Image.new("RGBA", held.size, (255, 255, 255, 255)), held)
    return picture.convert("RGB")


def _run(net, picture, tick=None):
    """``picture`` (RGB) four times as large, a tile at a time, each with some of its
    neighbours round it that are cut away again. ``tick(done, tiles)`` is called before the
    first and after each; True from it stops (:class:`Stopped`)."""
    import numpy as np
    import torch
    from PIL import Image

    held = np.asarray(picture, dtype=np.uint8)
    height, width = held.shape[:2]
    out = np.empty((height * TIMES, width * TIMES, 3), np.uint8)
    tiles, done = math.ceil(height / TILE) * math.ceil(width / TILE), 0

    def told():
        if tick is not None and tick(done, tiles):
            raise Stopped()

    told()
    with torch.inference_mode():
        for top in range(0, height, TILE):
            for left in range(0, width, TILE):
                bottom, right = min(top + TILE, height), min(left + TILE, width)
                above, before = max(top - AROUND, 0), max(left - AROUND, 0)
                part = held[above:min(bottom + AROUND, height), before:min(right + AROUND, width)]
                given = torch.from_numpy(part.copy()).permute(2, 0, 1)[None].float() / 255.0
                made = net(given)[0].clamp(0, 1)
                y, x = (top - above) * TIMES, (left - before) * TIMES
                made = made[:, y:y + (bottom - top) * TIMES, x:x + (right - left) * TIMES]
                out[top * TIMES:bottom * TIMES, left * TIMES:right * TIMES] = (
                    (made * 255).round().byte().permute(1, 2, 0).numpy())
                done += 1
                told()
    return Image.fromarray(out)


def enlarged(picture, tick=None):
    """``picture`` (RGB) four times as large and sharp; raises when it cannot be, and
    :class:`Stopped` when ``tick`` says to."""
    began = time.perf_counter()
    made = _run(_network(), picture, tick)
    logger.info("Model Chain: WinkyUpscaler 2 made a picture of %dx%d into %dx%d in %.1f s on the "
                "processor", *picture.size, *made.size, time.perf_counter() - began)
    return made


def sharpened(picture, tick=None):
    """A reference (RGB) :func:`enlarged`, or as it came when it cannot be, or ``tick`` stopped it."""
    if not ready():
        return picture
    try:
        return enlarged(picture, tick)
    except Stopped:
        logger.info("Model Chain: MOSS Ref Fast's sharpening was stopped; the reference is resized "
                    "plainly")
        return picture
    except Exception as error:
        logger.warning("Model Chain: MOSS Ref Fast could not sharpen the reference (%s); it is "
                       "resized plainly", type(error).__name__)
        return picture
