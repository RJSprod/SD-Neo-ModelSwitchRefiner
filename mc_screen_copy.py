"""A picture as full screen first shows it: the same picture, a fraction of the bytes.

A picture Forge makes is a PNG of several megabytes, and full screen waited for all of it
over a remote connection (2026-12-29: "I'm able to full screen image very fast, but opening
takes way too long"). :func:`copy_of` answers a JPEG of it at its own size, near enough to
the original that the two cannot be told apart at the size a screen shows them; the original
itself is asked for once the reader zooms in, and for every download and save.

Nothing is written to disk. The copies used last are kept in memory, a bounded amount.
"""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from pathlib import Path

SIDE = 2560
"""The longest side of a copy. A larger picture is made this; none is made larger."""

QUALITY = 92
WORTH_IT_BYTES = 300 * 1024
"""A file under this comes as fast as its copy would."""

KEPT_BYTES = 64 * 1024 * 1024
KINDS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

_kept: "OrderedDict[tuple, bytes]" = OrderedDict()
_lock = threading.Lock()


def _made(path: Path, size: int) -> bytes | None:
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        if getattr(image, "is_animated", False):
            return None
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
            if image.convert("RGBA").getchannel("A").getextrema()[0] < 255:
                return None                    # a JPEG would fill what shows through
        profile = image.info.get("icc_profile")
        shown = ImageOps.exif_transpose(image).convert("RGB")
    shown.thumbnail((SIDE, SIDE))
    out = io.BytesIO()
    shown.save(out, "JPEG", quality=QUALITY, subsampling=0, **({"icc_profile": profile} if profile else {}))
    made = out.getvalue()
    return made if len(made) < size * 0.8 else None


def copy_of(path) -> bytes | None:
    """The JPEG of the picture at ``path``, or None when the file itself is what to send:
    one that is small already, moves, has something see-through, or cannot be read."""
    path = Path(path)
    if path.suffix.lower() not in KINDS:
        return None
    try:
        stat = path.stat()
        if stat.st_size < WORTH_IT_BYTES:
            return None
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        with _lock:
            if key in _kept:
                _kept.move_to_end(key)
                return _kept[key] or None
        made = _made(path, stat.st_size)
    except Exception:                          # an unreadable picture is sent as it is
        return None
    with _lock:
        _kept[key] = made or b""
        while len(_kept) > 1 and (len(_kept) > 512 or sum(map(len, _kept.values())) > KEPT_BYTES):
            _kept.popitem(last=False)
    return made


def forget() -> None:
    with _lock:
        _kept.clear()
