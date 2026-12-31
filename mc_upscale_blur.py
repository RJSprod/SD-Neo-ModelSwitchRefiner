"""How soft a picture is, and the size it is no longer too soft at for SeedVR2.

Asked for on 2026-12-29, of upscales that came out "really weak". The network is given the picture
already at the size it is to be and takes away about five pixels of blur there; a wider one it
leaves half as it is. Measured on 2026-12-30: a photo blurred by 5 pixels came out sharp and one
blurred by 10 did not, and the second made at 0.4 of the size did (docs/31 §15). So a picture too
soft for the size asked is made at a smaller one.

:func:`softness` reads the width of the picture's own edges: an edge as wide as the blur it is given
again loses much of its slope, a wide one little. A picture is as soft as its sharper edges, or a
portrait in front of a blurred background would be brought down with its face. A wide blur under
grain is read on the picture made smaller, where the grain has gone.

NumPy and Pillow alone, as every Python here has them. Nothing here logs.
"""

from __future__ import annotations

import math

MENDED = 5.6
"""The softest a picture may be at the size it is made at, in pixels there."""
WANTED = 3.6
"""What a softer one is made at: four times a picture's own size, 0.9 pixels of blur in it."""

AGAIN = 1.0
STRONGEST, FEWEST = 10, 30
SHARPER, SHARPEST = 25, 10
ALIKE = 0.6
"""Blurred all over, a picture's sharpest edges are at least this share of its sharper ones."""
STILL = 1.2
"""How soft a smaller copy must read to be believed: a sharp one says nothing of the picture."""
SLIGHT = 4.0
SMALLEST = 96


def _blurred(plane, width: float):
    import numpy as np

    reach = int(3 * width + 0.5)
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2).astype(np.float32)
    kernel /= kernel.sum()
    for axis in (0, 1):
        length = plane.shape[axis]
        room = [(0, 0), (0, 0)]
        room[axis] = (reach, reach)
        held = np.pad(plane, room, mode="edge")
        plane = sum(share * (held[at:at + length] if axis == 0 else held[:, at:at + length])
                    for at, share in enumerate(kernel))
    return plane


def _edges(plane) -> tuple:
    """The width of the sharper and of the sharpest of ``plane``'s strong edges, as the spread of the
    blur that would make them; ``(0, 0)`` where there are too few to say."""
    import numpy as np

    plane = _blurred(plane, 0.5)
    down, across = np.gradient(plane)
    slope = np.hypot(across, down)
    after = np.hypot(*np.gradient(_blurred(plane, AGAIN)))
    here = slope[1:-1, 1:-1]
    tops = np.where(abs(across[1:-1, 1:-1]) >= abs(down[1:-1, 1:-1]),
                    (here >= slope[1:-1, :-2]) & (here >= slope[1:-1, 2:]),
                    (here >= slope[:-2, 1:-1]) & (here >= slope[2:, 1:-1]))
    slopes = here[tops]
    if not slopes.size:
        return 0.0, 0.0
    strong = slopes >= max(float(np.percentile(slopes, 100 - STRONGEST)), SLIGHT)
    if strong.sum() < FEWEST:
        return 0.0, 0.0
    lost = np.maximum(slopes[strong] / np.maximum(after[1:-1, 1:-1][tops][strong], 1e-6), 1.0001)
    widths = np.percentile(AGAIN / np.sqrt(lost * lost - 1.0), (SHARPER, SHARPEST))
    # What was smoothed away before the edges were looked for is no part of the picture's.
    return tuple(math.sqrt(max(float(width) ** 2 - 0.25, 0.0)) for width in widths)


def softness(picture) -> float:
    """How far ``picture`` is blurred, as the spread in pixels of a Gaussian; 0 where it cannot be said."""
    import numpy as np
    from PIL import Image

    held, times, found = picture.convert("L"), 1, [0.0, 0.0]
    while min(held.size) >= SMALLEST or times == 1:
        read = _edges(np.asarray(held, dtype=np.float32)) if min(held.size) >= 8 else (0.0, 0.0)
        for which, width in enumerate(read):
            if times == 1 or width >= STILL:
                found[which] = width * times
        if times > 1 and max(read) < STILL:
            break
        held, times = held.resize((max(1, held.width // 2), max(1, held.height // 2)), Image.BOX), times * 2
    sharper, sharpest = found
    return sharper if sharpest >= ALIKE * sharper else sharpest


def made_at(picture, size, least: float) -> tuple:
    """``size`` (width, height), or a smaller one of its shape where ``picture`` is too soft for
    it: never under ``least`` times ``picture``'s own."""
    scale = max(size[0] / picture.width, size[1] / picture.height)
    soft = softness(picture)
    if soft * scale <= MENDED or scale <= least:
        return tuple(size)
    share = max(least, WANTED / soft) / scale
    # Rounded up, so at one times it is never short of what was given.
    return tuple(max(1, math.ceil(side * share)) for side in size) if share < 1 else tuple(size)
