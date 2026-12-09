"""What a character saw: the video description library.

Asked on 2026-12-09: "if we have a video and the model is able to describe that
video where normally it would store it as tokens in memory, can we make a separate
file that contains that description? ... a file library of descriptions for each
video so that I could eventually go back to it. That way we don't need to reprocess
each video when I attach it again ... some way to manage that description and delete
it ... so that when I attach it again, it does a regeneration if there is a missing
description." And then: "it should be on the lens of the character when it's
creating a description" -- a character made dim describes a video dimly.

So a description belongs to **a part of a video and a character**:

* the part of the video is :func:`mc_llm_video.identity` -- the source's bytes'
  fingerprint, where the part starts and how many frames it has -- so the same file
  uploaded again, found in WanGP's folder or attached in another thread is the same
  video, and a different part of it is another;
* the character is the one whose conversation the video was shown in: the
  description is asked in that conversation, under its system prompt, right after
  the reply (``mc_llm_conversation_ops._describe``), so it is that character's
  account. Another character shown the same video watches it and writes its own.

The library is a folder in LLM Studio's data folder, ``video-descriptions``: one
plain text file a description, which is what the model is given in the video's
place, readable outside Forge; a copy of the clip's contact sheet beside it; and an
index of who wrote what, when, with which model and of which part. A description
can be edited (marked so) or deleted; deleted, the next time the video is attached
the model watches it again and writes a new one (:mod:`mc_llm_media`).

Nothing here logs a description's words, a video's name or a path: a line says a
description was kept, changed or deleted, and how many words it has.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

DIRNAME = "video-descriptions"
INDEX_NAME = "index.json"
VERSION = 1
TEXT_SUFFIX = ".txt"
THUMB_SUFFIX = ".jpg"

MAX_CHARS = 12_000
"""The longest description kept: a minute's timeline is a few hundred words."""

PREVIEW_CHARS = 180
"""How much of a description the library's list shows before it is opened."""

_lock = threading.RLock()
_held: dict = {"stamp": None, "data": None}
_revision = 0


class DescriptionError(ValueError):
    """A change the library cannot make, in words for the page."""


def root() -> Path:
    """The library's folder. Creates nothing."""
    import mc_llm_paths

    return mc_llm_paths.data_root() / DIRNAME


def entry_id(video: str, character: str) -> str:
    """The id of ``character``'s description of ``video`` (:func:`mc_llm_video.identity`)."""
    raw = f"{str(video or '')}\n{str(character or '').strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def revision() -> int:
    """A number that changes whenever a description is kept, changed or deleted:
    what a remembered context reading depends on."""
    return _revision


def _blank() -> dict:
    return {"version": VERSION, "entries": {}}


def _index_path() -> Path:
    return root() / INDEX_NAME


def _read() -> dict:
    """The index, read again only when its file changed. Never raises."""
    where = _index_path()
    try:
        stat = where.stat()
        # The folder too: LLM Studio's data folder can be another one by the next read.
        stamp = (str(where), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return _blank()
    if _held["stamp"] == stamp and _held["data"] is not None:
        return _held["data"]
    try:
        found = json.loads(where.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Model Chain: the video description library's index could not be "
                       "read; it is treated as empty")
        found = _blank()
    if not isinstance(found, dict) or not isinstance(found.get("entries"), dict):
        found = _blank()
    entries = {key: value for key, value in found["entries"].items()
               if isinstance(key, str) and isinstance(value, dict)}
    data = {"version": VERSION, "entries": entries}
    _held["stamp"], _held["data"] = stamp, data
    return data


def _write(data: dict) -> None:
    global _revision
    where = _index_path()
    where.parent.mkdir(parents=True, exist_ok=True)
    partial = where.with_name(where.name + ".part")
    partial.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    partial.replace(where)
    _held["stamp"], _held["data"] = None, None
    _revision += 1


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def _stem(entry: dict) -> str:
    """The file name a description is kept under: whose, of what, and its id, so the
    folder reads sensibly in a file browser."""
    from prompt_master.chat.characters import safe_stem

    character = safe_stem(str(entry.get("character") or "character"))[:40]
    name = safe_stem(Path(str(entry.get("name") or "video")).stem or "video")[:60]
    return f"{character} - {name} - {str(entry.get('id') or '')[:8]}"


def clean(text: str) -> str:
    """A description as kept: its ends trimmed, its lines' trailing space taken off,
    at most :data:`MAX_CHARS`."""
    lines = [line.rstrip() for line in str(text or "").replace("\r\n", "\n").split("\n")]
    found = "\n".join(lines).strip()
    return found[:MAX_CHARS].rstrip()


def _words(text: str) -> int:
    return len(str(text or "").split())


def _public(entry: dict, text: str | None = None) -> dict:
    """An entry as a page is given it: no file name, no path."""
    shown = {key: entry.get(key) for key in ("id", "character", "name", "start", "end",
                                             "seconds", "source_seconds", "frames", "written",
                                             "changed", "model", "edited", "words")}
    shown["span"] = _span(entry)
    if text is not None:
        shown["text"] = text
    return shown


def _span(entry: dict) -> str:
    try:
        import mc_llm_video

        return mc_llm_video.span_words({"start": entry.get("start"), "end": entry.get("end"),
                                        "source_seconds": entry.get("source_seconds")})
    except Exception:
        return ""


def _text_path(entry: dict) -> Path | None:
    name = str(entry.get("file") or "")
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    return root() / (name + TEXT_SUFFIX)


def _thumb_path(entry: dict) -> Path | None:
    name = str(entry.get("file") or "")
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    return root() / (name + THUMB_SUFFIX)


def _text_of(entry: dict) -> str | None:
    """A description's words as kept -- the file is the user's to change, so they are
    trimmed and bounded as a save would -- or ``None`` when there are none to read."""
    where = _text_path(entry)
    if where is None:
        return None
    try:
        found = clean(where.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None
    return found or None


def find(video: str, character: str) -> dict | None:
    """``character``'s description of ``video``, with its ``text``, or ``None``.

    A description whose text file was taken out of the folder by hand is no
    description: the video is watched again next time."""
    if not video:
        return None
    return get(entry_id(video, character))


def get(identifier: str) -> dict | None:
    """One description by its id, with its ``text``; ``None`` when there is none."""
    with _lock:
        entry = _read()["entries"].get(str(identifier or ""))
        if entry is None:
            return None
        text = _text_of(entry)
        if text is None:
            return None
        return _public(entry, text)


def save(video: str, character: str, text: str, *, name: str = "", meta: dict | None = None,
         model: str = "", sheet: Path | None = None) -> dict:
    """Keep ``character``'s description of ``video``, over any it had. Returns the
    entry. ``meta`` is the clip's numbers (:meth:`mc_llm_video.Clip.meta`); ``sheet``
    its contact sheet, copied beside the text as its picture in the library."""
    if not video:
        raise DescriptionError("That is not a video the library can keep.")
    kept = clean(text)
    if not kept:
        raise DescriptionError("The description is empty.")
    meta = meta or {}
    now = time.time()
    with _lock:
        data = _read()
        identifier = entry_id(video, character)
        old = data["entries"].get(identifier)
        entry = {"id": identifier, "video": str(video), "character": str(character or ""),
                 "name": str(name or "")[:120],
                 "start": _number(meta.get("start")), "end": _number(meta.get("end")),
                 "seconds": _number(meta.get("seconds")),
                 "source_seconds": _number(meta.get("source_seconds")),
                 "frames": int(_number(meta.get("frames"))),
                 "written": now, "changed": now, "model": str(model or "")[:120],
                 "edited": False, "words": _words(kept)}
        entry["file"] = _stem(entry)
        if old is not None and old.get("file") and old.get("file") != entry["file"]:
            _remove_files(old)
        where = _text_path(entry)
        _write_text(where, kept + "\n")
        if sheet is not None:
            try:
                shutil.copyfile(sheet, _thumb_path(entry))
            except OSError:
                logger.debug("Model Chain: a video description's picture could not be kept",
                             exc_info=True)
        data["entries"][identifier] = entry
        _write(data)
    logger.info("Model Chain: a video description was %s (%d words)",
                "written again" if old is not None else "kept", entry["words"])
    return _public(entry, kept)


def edit(identifier: str, text: str) -> dict:
    """Change a description's words by hand. Returns the entry; raises
    :class:`DescriptionError` for one that is not there or words that are empty."""
    kept = clean(text)
    if not kept:
        raise DescriptionError("A description cannot be empty. Delete it instead.")
    with _lock:
        data = _read()
        entry = data["entries"].get(str(identifier or ""))
        if entry is None or _text_of(entry) is None:
            raise DescriptionError("That description is not in the library any more.")
        entry = dict(entry)
        entry["edited"] = True
        entry["changed"] = time.time()
        entry["words"] = _words(kept)
        _write_text(_text_path(entry), kept + "\n")
        data["entries"][entry["id"]] = entry
        _write(data)
    logger.info("Model Chain: a video description was edited (%d words)", entry["words"])
    return _public(entry, kept)


def delete(identifier: str) -> bool:
    """Delete a description: the next time its video is attached, it is watched again."""
    with _lock:
        data = _read()
        entry = data["entries"].pop(str(identifier or ""), None)
        if entry is None:
            return False
        _remove_files(entry)
        _write(data)
    logger.info("Model Chain: a video description was deleted")
    return True


def _remove_files(entry: dict) -> None:
    for where in (_text_path(entry), _thumb_path(entry)):
        if where is None:
            continue
        try:
            where.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            logger.debug("Model Chain: a video description's file could not be removed",
                         exc_info=True)


def listing(character: str | None = None) -> list:
    """Every description, newest first, each with the start of its words
    (``preview``) and whether it has a picture -- of one character's alone when
    ``character`` is given."""
    with _lock:
        entries = list(_read()["entries"].values())
    shown = []
    for entry in entries:
        if character is not None and entry.get("character") != character:
            continue
        text = _text_of(entry)
        if text is None:
            continue
        found = _public(entry)
        flat = " ".join(text.split())
        found["preview"] = flat[:PREVIEW_CHARS] + ("…" if len(flat) > PREVIEW_CHARS else "")
        thumb = _thumb_path(entry)
        found["thumb"] = bool(thumb is not None and thumb.is_file())
        shown.append(found)
    shown.sort(key=lambda found: -float(found.get("changed") or found.get("written") or 0))
    return shown


def thumb(identifier: str) -> Path | None:
    """A description's picture -- its clip's contact sheet -- or ``None``."""
    with _lock:
        entry = _read()["entries"].get(str(identifier or ""))
    if entry is None:
        return None
    where = _thumb_path(entry)
    return where if where is not None and where.is_file() else None


def _number(value) -> float:
    try:
        found = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(found, 3) if found == found and found not in (float("inf"), float("-inf")) \
        else 0.0


def reset() -> None:
    """Forget what was read. For the tests."""
    global _revision
    with _lock:
        _held["stamp"], _held["data"] = None, None
        _revision += 1


__all__ = ["DescriptionError", "MAX_CHARS", "clean", "delete", "edit", "entry_id", "find",
           "get", "listing", "revision", "root", "save", "thumb"]
