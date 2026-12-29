"""A MOSS Ref Fast reference made sharp before it is read.

Asked for on 2026-12-29, of zyromay's WinkyUpscaler 2: "Can we implement this so that input
images get scaled up and then resized after?", and "I want it to always run a pass on the
input image and size down if it has to". A soft reference makes a soft picture (docs/31 §11).
Its Detailed model makes the reference four times as large and sharp, and it is resized to the
Reference size from there (:func:`mc_moss_ref.fitted`).

Where it runs, and in what order with everything else it is asked for, is
:mod:`mc_winky_queue`'s: a graphics card with nothing to do, else the processor.

A picture too soft for the model to mend as it is, is brought down first (:mod:`mc_winky_blur`).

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
from pathlib import Path

logger = logging.getLogger("model_chain")

SOURCE = "https://github.com/zyromay/WinkyUpscaler-2"
REVISION = "8bde208a7184d18a4b571cb0e17b61f518d57535"
FILE = "WinkyUpscaler2-Detailed_x4.safetensors"
SIZE = 40_866_972
SHA256 = "fca51d75519d6b6650bdc26cc549805d29e6c6a1a63ad9909a53a052c814b231"
MADE_BY = SHA256 + " after mc_winky_blur"
"""What a sharpened reference is kept under (:mod:`mc_moss_ref_pictures`): one kept before soft ones
were brought down is made again."""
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


def network(weights: str = ""):
    """The Detailed model in system RAM, its weights from ``weights``, or from where they are kept."""
    from safetensors.torch import load_file

    spec = importlib.util.spec_from_file_location("mc_winkynet", CODE)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    net = code.WinkyNet(**NETWORK).fuse()
    net.load_state_dict(load_file(weights or path()), strict=True)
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


def on_processor():
    """A maker for :func:`tiled` that runs the network in this process, on the processor."""
    net = network()
    import torch

    def make(part):
        with torch.inference_mode():
            given = torch.from_numpy(part.copy()).permute(2, 0, 1)[None].float() / 255.0
            return (net(given)[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()

    return make


def tiled(make, picture, tick=None):
    """``picture`` (RGB) four times as large, a tile at a time, each with some of its
    neighbours round it that are cut away again. ``make`` takes a tile's pixels, height by
    width by 3, and answers with them four times as large. ``tick(done, tiles)`` is called
    before the first and after each; True from it stops (:class:`Stopped`)."""
    import numpy as np
    from PIL import Image

    held = np.asarray(picture, dtype=np.uint8)
    height, width = held.shape[:2]
    out = np.empty((height * TIMES, width * TIMES, 3), np.uint8)
    tiles, done = count(picture.size), 0

    def told():
        if tick is not None and tick(done, tiles):
            raise Stopped()

    told()
    for top in range(0, height, TILE):
        for left in range(0, width, TILE):
            bottom, right = min(top + TILE, height), min(left + TILE, width)
            above, before = max(top - AROUND, 0), max(left - AROUND, 0)
            made = make(held[above:min(bottom + AROUND, height), before:min(right + AROUND, width)])
            y, x = (top - above) * TIMES, (left - before) * TIMES
            out[top * TIMES:bottom * TIMES, left * TIMES:right * TIMES] = (
                made[y:y + (bottom - top) * TIMES, x:x + (right - left) * TIMES])
            done += 1
            told()
    return Image.fromarray(out)


def count(size) -> int:
    """How many tiles a picture of ``size`` takes."""
    return math.ceil(size[1] / TILE) * math.ceil(size[0] / TILE)


def enlarged(picture, tick=None, *, first=False, on=None):
    """``picture`` (RGB) four times as large and sharp, on the device and in the order
    :mod:`mc_winky_queue` says; raises when it cannot be, and :class:`Stopped` when ``tick``
    says to. ``first``: a generation is waiting for it. ``on(name)`` is told where it runs."""
    import mc_winky_queue

    return mc_winky_queue.run(picture, tick, first=first, on=on)


def sharpened(picture, tick=None):
    """A reference (RGB) :func:`enlarged`, or as it came when it cannot be, or ``tick`` stopped it."""
    if not ready():
        return picture
    try:
        import mc_winky_blur

        return enlarged(mc_winky_blur.mendable(picture), tick, first=True)
    except Stopped:
        logger.info("Model Chain: MOSS Ref Fast's sharpening was stopped; the reference is resized "
                    "plainly")
        return picture
    except Exception as error:
        logger.warning("Model Chain: MOSS Ref Fast could not sharpen the reference (%s); it is "
                       "resized plainly", type(error).__name__)
        return picture
