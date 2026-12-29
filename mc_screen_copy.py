"""A picture as the page shows it: the same picture, a fraction of the bytes.

A picture Forge makes, and one you attach, is a PNG of several megabytes. Full screen waited
for all of it over a remote connection (2026-12-29: "opening takes way too long"), and a
thread that was opened asked for every picture you had attached to it whole, for bubbles a
few hundred pixels tall: twenty of them filled the browser's connections, and the picture
tapped waited six seconds behind them on a 20 Mbit line. :func:`copy_of` answers a WebP of
it: at its own size for full screen, where the two cannot be told apart at the size a screen
shows them, or ``small``, for a message's bubble. The original itself is asked for once the
reader zooms in, and for every download and save.

Nothing is written to disk. The copies used last are kept in memory, a bounded amount.
"""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from pathlib import Path

SIDE = 2560
"""The longest side of full screen's copy. A larger picture is made this; none is made larger."""

SMALL_SIDE = 768
"""A bubble's: 14 lines of text tall, on a screen of two or three pixels to one."""

QUALITY, SMALL_QUALITY = 88, 80
WORTH_IT_BYTES, SMALL_WORTH_IT_BYTES = 300 * 1024, 60 * 1024
"""A file under this comes as fast as its copy would."""

KEPT_BYTES = 64 * 1024 * 1024
KINDS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

AS_IT_IS = {"Cache-Control": "private, max-age=3600", "Content-Encoding": "identity"}
"""The headers a picture or a video is sent with. Forge's page compresses every answer
(GZipMiddleware), on the server's one loop and at its slowest setting: nothing gained on a
picture, everything else kept waiting, and the length taken off, without which the page can
say no percentage. An answer that names its encoding is let through as it is."""

_kept: "OrderedDict[tuple, bytes]" = OrderedDict()
_lock = threading.Lock()


def _made(path: Path, size: int, small: bool) -> bytes | None:
    from PIL import Image, ImageOps, features

    with Image.open(path) as image:
        if getattr(image, "is_animated", False):
            return None
        clear = (image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info) \
            and image.convert("RGBA").getchannel("A").getextrema()[0] < 255
        webp = features.check("webp")
        if clear and not webp:
            return None                        # a JPEG would fill what shows through
        profile = image.info.get("icc_profile")
        shown = ImageOps.exif_transpose(image).convert("RGBA" if clear else "RGB")
    side = SMALL_SIDE if small else SIDE
    quality = SMALL_QUALITY if small else QUALITY
    shown.thumbnail((side, side))
    out = io.BytesIO()
    extra = {"icc_profile": profile} if profile else {}
    if webp:
        shown.save(out, "WEBP", quality=quality, method=1, **extra)
    else:
        shown.save(out, "JPEG", quality=quality, **extra)
    made = out.getvalue()
    return made if len(made) < size * 0.8 else None


def copy_of(path, small: bool = False) -> bytes | None:
    """The copy of the picture at ``path``, or None when the file itself is what to send:
    one that is small already, moves, or cannot be read."""
    path = Path(path)
    if path.suffix.lower() not in KINDS:
        return None
    try:
        stat = path.stat()
        if stat.st_size < (SMALL_WORTH_IT_BYTES if small else WORTH_IT_BYTES):
            return None
        key = (str(path), stat.st_mtime_ns, stat.st_size, bool(small))
        with _lock:
            if key in _kept:
                _kept.move_to_end(key)
                return _kept[key] or None
        made = _made(path, stat.st_size, small)
    except Exception:                          # an unreadable picture is sent as it is
        return None
    with _lock:
        _kept[key] = made or b""
        while len(_kept) > 1 and (len(_kept) > 512 or sum(map(len, _kept.values())) > KEPT_BYTES):
            _kept.popitem(last=False)
    return made


def media_of(copy: bytes) -> str:
    """What kind of picture a copy is."""
    return "image/webp" if copy[:4] == b"RIFF" else "image/jpeg"


def forget() -> None:
    with _lock:
        _kept.clear()
