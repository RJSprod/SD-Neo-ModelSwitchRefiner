"""A picture as the page shows it: the same picture, a fraction of the bytes.

A picture Forge makes, and one you attach, is a PNG of several megabytes. Full screen waited
for all of it over a remote connection (2026-12-29: "opening takes way too long"), and a
thread that was opened asked for every picture you had attached to it whole, for bubbles a
few hundred pixels tall: twenty of them filled the browser's connections, and the picture
tapped waited six seconds behind them on a 20 Mbit line. :func:`copy_of` answers a WebP of
it: at its own size for full screen, where the two cannot be told apart at the size a screen
shows them, or ``small``, for a message's bubble. The original itself is asked for once the
reader zooms in, and for every download and save.

A copy made as the reader waited for it was the wait itself (2026-12-29, the same evening:
"it all took about 5 seconds each to open"): 0.3 seconds with nothing else going on, two to
five while anything else in Forge's process ran, because Pillow reads a PNG in a hundred
pieces and waits for Python's one lock before each. So a copy is made once, by OpenCV where
Forge has it, which holds that lock for none of the work; it is kept beside the picture
(:func:`kept_beside`), for a picture of this extension's own alone, and goes with it
(:func:`drop`); and it is made ahead, as the picture is (:func:`ahead`). The copies used last
are in memory as well, a bounded amount.
"""

from __future__ import annotations

import contextlib
import io
import threading
import time
from collections import OrderedDict, deque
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

MADE_HEADER = "X-Model-Chain-Made"
"""How long the copy took to make as it was asked for, in milliseconds; 0 for one that was
ready. The page's line for an opening that took long says it (``slow`` in
:mod:`mc_assistant_journal`)."""

SUFFIXES = {False: ".view.webp", True: ".bubble.webp"}
"""What a copy kept beside its picture is named: full screen's, and a message's."""

_ahead: "deque[Path]" = deque()
_ahead_wake = threading.Condition()
_ahead_state = {"on": False, "thread": None}

_kept: "OrderedDict[tuple, bytes]" = OrderedDict()
_lock = threading.Lock()


def _made_quickly(path: Path, side: int, quality: int) -> bytes | None:
    """The copy made by OpenCV, whose reading, resizing and writing each let the rest of
    Python run; None where Forge has none, or it cannot."""
    try:
        import cv2
        import numpy

        # Its bytes rather than its path, which OpenCV reads wrong on Windows beyond ASCII.
        picture = cv2.imdecode(numpy.frombuffer(path.read_bytes(), numpy.uint8), cv2.IMREAD_COLOR)
        if picture is None:
            return None
        tall, wide = picture.shape[:2]
        share = side / max(tall, wide)
        if share < 1:
            picture = cv2.resize(picture, (max(1, round(wide * share)), max(1, round(tall * share))),
                                 interpolation=cv2.INTER_AREA)
        good, written = cv2.imencode(".webp", picture, [cv2.IMWRITE_WEBP_QUALITY, quality])
        return written.tobytes() if good else None
    except Exception:
        return None


def _made(path: Path, size: int, small: bool) -> bytes | None:
    from PIL import Image, ImageOps, features

    with Image.open(path) as image:
        if getattr(image, "is_animated", False):
            return None
        # Read off its head alone: `getexif` of a PNG reads the whole picture first.
        plain = image.mode in ("RGB", "L") and not any(
            image.info.get(key) for key in ("transparency", "icc_profile", "exif", "Raw profile type exif"))
    side = SMALL_SIDE if small else SIDE
    quality = SMALL_QUALITY if small else QUALITY
    if plain:
        made = _made_quickly(path, side, quality)
        if made:
            return made if len(made) < size * 0.8 else None
    with Image.open(path) as image:
        clear = (image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info) \
            and image.convert("RGBA").getchannel("A").getextrema()[0] < 255
        webp = features.check("webp")
        if clear and not webp:
            return None                        # a JPEG would fill what shows through
        profile = image.info.get("icc_profile")
        shown = ImageOps.exif_transpose(image).convert("RGBA" if clear else "RGB")
    shown.thumbnail((side, side))
    out = io.BytesIO()
    extra = {"icc_profile": profile} if profile else {}
    if webp:
        shown.save(out, "WEBP", quality=quality, method=1, **extra)
    else:
        shown.save(out, "JPEG", quality=quality, **extra)
    made = out.getvalue()
    return made if len(made) < size * 0.8 else None


def kept_beside(path, small: bool = False) -> Path | None:
    """Where ``path``'s copy is kept: beside it, in this extension's own data alone -- a
    picture of WanGP's or of the user's folders gets nothing written beside it."""
    path = Path(path)
    try:
        import mc_llm_paths

        if mc_llm_paths.data_root().resolve() not in path.resolve().parents:
            return None
    except Exception:
        return None
    return path.with_name(path.name + SUFFIXES[bool(small)])


def _read_beside(beside: Path | None, stat) -> bytes | None:
    """The copy kept there, ``b""`` for a picture found to be sent as it is; None for none,
    or one older than its picture."""
    try:
        if beside is not None and beside.stat().st_mtime_ns >= stat.st_mtime_ns:
            return beside.read_bytes()
    except OSError:
        pass
    return None


def _write_beside(path: Path, beside: Path | None, made: bytes) -> None:
    if beside is None:
        return
    partial = beside.with_name(f"{beside.name}.{threading.get_ident()}.part")
    try:
        partial.write_bytes(made)
        partial.replace(beside)
        if not path.is_file():                 # deleted as its copy was made
            beside.unlink(missing_ok=True)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def copy_in(path, small: bool = False) -> tuple[bytes | None, int]:
    """:func:`copy_of`, and how many milliseconds it took to make, 0 for one that was ready."""
    path = Path(path)
    if path.suffix.lower() not in KINDS:
        return None, 0
    took = 0
    try:
        stat = path.stat()
        if stat.st_size < (SMALL_WORTH_IT_BYTES if small else WORTH_IT_BYTES):
            return None, 0
        key = (str(path), stat.st_mtime_ns, stat.st_size, bool(small))
        with _lock:
            if key in _kept:
                _kept.move_to_end(key)
                return _kept[key] or None, 0
        beside = kept_beside(path, small)
        made = _read_beside(beside, stat)
        if made is None:
            began = time.monotonic()
            made = _made(path, stat.st_size, small) or b""
            took = max(1, round((time.monotonic() - began) * 1000))
            _write_beside(path, beside, made)
    except Exception:                          # an unreadable picture is sent as it is
        return None, 0
    with _lock:
        _kept[key] = made
        while len(_kept) > 1 and (len(_kept) > 512 or sum(map(len, _kept.values())) > KEPT_BYTES):
            _kept.popitem(last=False)
    return made or None, took


def copy_of(path, small: bool = False) -> bytes | None:
    """The copy of the picture at ``path``, or None when the file itself is what to send:
    one that is small already, moves, or cannot be read."""
    return copy_in(path, small)[0]


def headers_for(took: int = 0) -> dict:
    """:data:`AS_IT_IS`, with how long the copy took to make."""
    return {**AS_IT_IS, MADE_HEADER: str(int(took))}


def drop(path) -> None:
    """The copies kept beside ``path``, gone as it is."""
    path = Path(path)
    for suffix in SUFFIXES.values():
        with contextlib.suppress(OSError):
            path.with_name(path.name + suffix).unlink(missing_ok=True)


def start() -> None:
    """Copies are made ahead from now on: once the pages that ask for them are served."""
    _ahead_state["on"] = True


def ahead(path) -> None:
    """Make full screen's copy of ``path``, a picture just made or attached, in the
    background, one at a time, before anybody opens it."""
    if not _ahead_state["on"] or kept_beside(path) is None:
        return
    with _ahead_wake:
        _ahead.append(Path(path))
        thread = _ahead_state["thread"]
        if thread is None or not thread.is_alive():
            thread = threading.Thread(target=_make_ahead, name="mc-screen-copies", daemon=True)
            _ahead_state["thread"] = thread
            thread.start()
        _ahead_wake.notify()


def _make_ahead() -> None:
    while True:
        with _ahead_wake:
            while not _ahead:
                _ahead_wake.wait()
            path = _ahead.popleft()
        copy_in(path)


def media_of(copy: bytes) -> str:
    """What kind of picture a copy is."""
    return "image/webp" if copy[:4] == b"RIFF" else "image/jpeg"


def forget() -> None:
    with _lock:
        _kept.clear()
