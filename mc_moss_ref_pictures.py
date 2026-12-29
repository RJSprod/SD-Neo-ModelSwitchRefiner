"""The references MOSS Ref Fast has made ready, kept on disk.

Asked for on 2026-12-29: "I want to have any images that have been resized stored so that
they can be recalled later, so that they don't have to get resized the same way again ... if
it's to give me the exact same result, we should just have that stored in our extensions
folders". One file a result, in ``moss_ref_pictures`` beside this module, named by what makes
it that result (:func:`name_of`). The one last used is the newest file: it is what the
accordion's **Last image** shows, after a restart too.

They are the user's own pictures: ignored by git, theirs to delete at any time, and nothing
here logs a path or a name. A folder that cannot be written costs the keeping, never the
generation.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger("model_chain")

FOLDER = Path(__file__).resolve().parent / "moss_ref_pictures"
NAME = re.compile(r"[0-9a-f]{32}-(?:sharp|plain)")


def name_of(source: str, size: tuple, wanted: tuple, sharpened: str = "") -> str:
    """The result's name: the picture given (its pixels' digest and its size), the size it is
    made, and what sharpened it (the sharpener's own digest, ``""`` for nothing)."""
    said = repr((source, tuple(size), tuple(wanted), sharpened)).encode("utf-8")
    return hashlib.sha256(said).hexdigest()[:32] + ("-sharp" if sharpened else "-plain")


def path_of(name: str) -> Path | None:
    """Its file, or None for what is no name of one or is not here."""
    path = Path(FOLDER) / f"{name}.png"
    return path if NAME.fullmatch(name or "") and path.is_file() else None


def read(name: str, wanted: tuple):
    """The picture kept as ``name``, or None: not here, or not whole."""
    from PIL import Image

    path = path_of(name)
    if path is None:
        return None
    try:
        with Image.open(path) as held:
            found = held.convert("RGB")
    except Exception as error:
        logger.warning("Model Chain: a kept reference of MOSS Ref Fast could not be read (%s); it "
                       "is made again", type(error).__name__)
        return None
    return found if found.size == tuple(wanted) else None


def keep(name: str, picture, again: bool = False) -> None:
    """``picture`` kept as ``name``, and the last one used from now on. ``again`` writes it
    over a file that could not be read."""
    try:
        path = path_of(name)
        if path is not None and not again:
            os.utime(path)
            return
        folder = Path(FOLDER)
        folder.mkdir(parents=True, exist_ok=True)
        part = folder / f"{name}.part"
        picture.save(part, format="PNG")
        os.replace(part, folder / f"{name}.png")
    except Exception as error:
        logger.warning("Model Chain: MOSS Ref Fast could not keep the reference it made ready (%s)",
                       type(error).__name__)


def last() -> dict | None:
    """The one last used: ``{name, width, height, sharpened}``."""
    from PIL import Image

    try:
        found = [each for each in Path(FOLDER).glob("*.png") if NAME.fullmatch(each.stem)]
        newest = max(found, key=lambda each: each.stat().st_mtime_ns, default=None)
        if newest is None:
            return None
        with Image.open(newest) as held:
            width, height = held.size
    except Exception as error:
        logger.debug("Model Chain: MOSS Ref Fast's last picture could not be read (%s)",
                     type(error).__name__)
        return None
    return {"name": newest.stem, "width": width, "height": height,
            "sharpened": newest.stem.endswith("-sharp")}
