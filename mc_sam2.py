"""SAM 2.1 large: the outline of what a box holds, for ``@mask`` (:mod:`mc_plus_mask`).

It runs on the processor, inside Forge, so it takes no graphics card and waits for none: seven to
nine seconds a picture on four cores, whatever the picture's size, and about 3 GB of memory while it
works, given back after. The network is ``vendor/sam2/still.py``. Its weights are downloaded once
under Settings, Model Chain: MOSS Ref Fast (:mod:`mc_moss_ref_setup`) into ``models/sam2``.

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


def outlined(picture, boxes, tick=None):
    """What ``boxes`` (pixels: left, top, right, bottom) hold in ``picture`` (RGB), as one mask
    (``L``) of its size, white inside, its edge smooth. ``tick(done, steps)`` may raise to stop."""
    import numpy
    import torch
    from PIL import Image

    began = time.monotonic()
    with _one:
        network = _network()
        found = network.outlines(
            _weights(network.needed), torch.from_numpy(numpy.array(picture.convert("RGB"))),
            torch.tensor([[float(side) for side in box] for box in boxes]), tick or (lambda done, steps: None))
        # A smooth edge and nothing past it: the network is faintly unsure far from any edge too,
        # and what a mask does not hold is to stay as it was, to the pixel.
        whole = torch.nn.functional.interpolate(found.amax(dim=0)[None, None], (picture.height, picture.width),
                                                mode="bilinear")[0, 0]
        sure = ((whole.sigmoid() - UNSURE) / (1 - 2 * UNSURE)).clamp(0, 1)
        made = (sure * 255).round().to(torch.uint8).numpy()
    logger.info("Model Chain: SAM2 outlined %d box(es) on the processor in %.1f seconds", len(boxes),
                time.monotonic() - began)
    return Image.fromarray(made)


__all__ = ["FILE", "FOLDER", "SHA256", "SIZE", "SOURCE", "folder", "outlined", "ready"]
