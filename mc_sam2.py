"""SAM 2.1 large: the outline of what a box holds, for ``@mask`` (:mod:`mc_plus_mask`).

Where it runs is SeedVR2's rules (:mod:`mc_seedvr2_queue`, "Follow the same rules"): on an NVIDIA card,
the one chosen in Settings or one with less memory, waiting while they work and making room where there
is none, in SeedVR2's own line and its process. *Processor*, where it is chosen there, runs it inside
Forge instead (:func:`_here`): it waits for nothing, takes seven to eleven seconds a picture on four
cores and about 3 GB of memory while it works. Nothing falls to that by itself.

The network is ``vendor/sam2/still.py``. Its weights are downloaded once under Settings, Model Chain:
MOSS Ref Fast (:mod:`mc_moss_ref_setup`) into ``models/sam2``.

Nothing here logs a path.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

FOLDER = "sam2"
FILE = "sam2.1_hiera_large.safetensors"
SOURCE = ("https://huggingface.co/facebook/sam2.1-hiera-large/resolve/"
          "665f8e2ad61cf5f53d65644ff27c8ee525124610/model.safetensors")
SIZE = 897_897_416
SHA256 = "dc407dce21301fd94abb395c5099b4f2c455fdc8a8f261ac3d0ea6d4cd197230"

UNSURE = 0.2
"""How sure the network is that a pixel is in, or out, before it is wholly so."""

_one = threading.Lock()
"""One outline at a time: a second would double the memory and halve the speed."""


def folder() -> str:
    from modules import paths

    return os.path.join(str(paths.models_path), FOLDER)


def ready() -> bool:
    """Whether its weights are here, whole."""
    try:
        return os.path.getsize(os.path.join(folder(), FILE)) == SIZE
    except Exception:
        return False


def _network():
    where = Path(__file__).resolve().parent / "vendor" / "sam2" / "still.py"
    found = importlib.util.spec_from_file_location("mc_vendor_sam2_still", where)
    module = importlib.util.module_from_spec(found)
    found.loader.exec_module(module)
    return module


def _weights(needed) -> dict:
    import torch
    from safetensors import safe_open

    with safe_open(os.path.join(folder(), FILE), framework="pt", device="cpu") as held:
        return {name: held.get_tensor(name).to(torch.float32) for name in held.keys() if needed(name)}


def _here(picture, boxes, tick):
    """:func:`mc_seedvr2_runtime.outline`'s answer, worked out on the processor."""
    import torch

    from mc_seedvr2_runtime import Stopped

    def step(done, steps):
        if tick(done, steps):
            raise Stopped()

    with _one:
        network = _network()
        return network.outlines(
            _weights(network.needed), torch.from_numpy(picture),
            torch.tensor([[float(side) for side in box] for box in boxes]), step).amax(dim=0).numpy()


def _on_a_card(picture, boxes, tick, say):
    import mc_seedvr2_queue as queue
    import mc_seedvr2_runtime as runtime

    def made(place):
        runtime.start(place.uuid, os.path.join(folder(), FILE), network=runtime.OUTLINER)
        if tick(0, 1):
            raise runtime.Stopped()
        return runtime.outline(picture, boxes, tick)

    def told(_made, seconds, place):
        logger.info("Model Chain: SAM2 outlined %d box(es) on the %s in %.1f seconds", len(boxes), place.name, seconds)

    return queue.take(queue.OUTLINE, made, told, tick, say=say)


def outlined(picture, boxes, tick=None, say=None):
    """What ``boxes`` (pixels: left, top, right, bottom) hold in ``picture`` (RGB), as one mask
    (``L``) of its size, white inside, its edge smooth. ``tick(done, steps)`` is asked all the while, and
    True from it stops (``mc_seedvr2_runtime.Stopped``); ``say(words)`` is told what it is doing."""
    import numpy
    from PIL import Image

    import mc_seedvr2_queue as queue

    pixels = numpy.array(picture.convert("RGB"))
    tick, say = tick or (lambda done, steps: False), say or (lambda words: None)
    if queue.chosen(queue.OUTLINE) == queue.PROCESSOR:
        began = time.monotonic()
        say("Tracing its outline on the processor")
        found = _here(pixels, boxes, tick)
        logger.info("Model Chain: SAM2 outlined %d box(es) on the processor in %.1f seconds", len(boxes),
                    time.monotonic() - began)
    else:
        found = _on_a_card(pixels, boxes, tick, say)
    # A smooth edge and nothing past it: the network is faintly unsure far from any edge too,
    # and what a mask does not hold is to stay as it was, to the pixel.
    whole = numpy.asarray(Image.fromarray(numpy.array(found, dtype=numpy.float32)).resize(picture.size, Image.BILINEAR))
    sure = 1 / (1 + numpy.exp(-numpy.clip(whole, -60, 60)))
    made = numpy.clip((sure - UNSURE) / (1 - 2 * UNSURE), 0, 1) * 255
    return Image.fromarray(made.round().astype(numpy.uint8))


__all__ = ["FILE", "FOLDER", "SHA256", "SIZE", "SOURCE", "folder", "outlined", "ready"]
