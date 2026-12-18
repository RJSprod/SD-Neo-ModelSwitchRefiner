"""The spatial sidecar: what pose and depth found in a picture, kept beside its notes.

docs/30-spatial.md §5. A picture's notes belong to a picture **and a character**
(:mod:`mc_llm_picture_notes`); pose and depth are facts about the picture, so they are
computed once and kept here, one folder a picture:

``<LLM data>/spatial/<sha256 of the picture's record>/``

* ``spatial.json`` -- the candidates and versions (``p1``, ``d1``, ``m1``, ``m1.e1``,
  ``s1``, ``v1`` ...), the active ids, provenance and what each was made from;
* ``depth-<id>.npz`` -- a depth candidate's raw array, float32, compressed, written once
  when the depth model ran and only ever read after (§5: it never changes, so it is kept
  on the drive beside the notes, as the user agreed);
* ``map-<id>.json`` -- a whole-image vector depth map at full detail (§6).

Nothing is deleted silently: when the active pose changes, every 3D skeleton and version
made from the old one is marked ``outdated`` and kept. RAM holds at most
:data:`RAM_ARRAYS` depth arrays, least recently used first out.

Nothing here logs a picture's record, its name or a path: a line says what kind of thing
was kept and its id.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger("model_chain")

DIRNAME = "spatial"
INDEX = "spatial.json"
VERSION = 1
RAM_ARRAYS = 8
"""Depth arrays held in RAM at once (§5)."""

POSE, DEPTH, MAP, SKELETON, VIEW = "p", "d", "m", "s", "v"
KINDS = (POSE, DEPTH, MAP, SKELETON, VIEW)
OUTDATED = "outdated"

_ID = re.compile(r"^(?:[pdmsv]\d{1,5})(?:\.e\d{1,5})?$")

_lock = threading.RLock()
_arrays: "OrderedDict[tuple, object]" = OrderedDict()


class StoreError(ValueError):
    """Something the sidecar cannot do, in words for the page or the model."""


def root() -> Path:
    """Every picture's sidecar folder is in here. Creates nothing."""
    import mc_llm_paths

    return mc_llm_paths.data_root() / DIRNAME


def key_of(record: str) -> str:
    """The folder name of ``record``'s sidecar."""
    return hashlib.sha256(str(record or "").encode("utf-8")).hexdigest()


def folder(record: str) -> Path:
    return root() / key_of(record)


def valid_id(identifier) -> bool:
    return bool(_ID.match(str(identifier or "")))


def _blank(record: str) -> dict:
    return {"version": VERSION, "record": str(record), "created": time.time(),
            "updated": time.time(), "next": {kind: 1 for kind in KINDS}, "items": {},
            "active": {"pose": "", "depth": "", "map": "", "view": ""}, "no_person": False,
            "settings": {}}


def _index_path(record: str) -> Path:
    return folder(record) / INDEX


def load(record: str) -> dict:
    """``record``'s sidecar index, blank when there is none. Never raises."""
    if not record:
        return _blank("")
    path = _index_path(record)
    with _lock:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return _blank(record)
    if not isinstance(data, dict) or data.get("record") != str(record):
        return _blank(record)
    blank = _blank(record)
    for name, value in blank.items():
        if name not in data or not isinstance(data[name], type(value)):
            data[name] = value
    for kind in KINDS:
        data["next"].setdefault(kind, 1)
    for name in ("pose", "depth", "map"):
        data["active"].setdefault(name, "")
    return data


def exists(record: str) -> bool:
    return bool(record) and _index_path(record).is_file()


def _save(index: dict) -> None:
    target = _index_path(index["record"])
    target.parent.mkdir(parents=True, exist_ok=True)
    index["updated"] = time.time()
    partial = target.with_name(target.name + ".part")
    partial.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.replace(target)


def _new_id(index: dict, kind: str, parent: str = "") -> str:
    if kind == MAP and parent:
        base = parent.split(".")[0]
        count = 1
        while f"{base}.e{count}" in index["items"]:
            count += 1
        return f"{base}.e{count}"
    number = int(index["next"].get(kind, 1))
    index["next"][kind] = number + 1
    return f"{kind}{number}"


def add(record: str, kind: str, data: dict, *, provenance: dict | None = None,
        made_from: dict | None = None, parent: str = "", active: bool = False) -> str:
    """Keep ``data`` as a new item of ``kind`` (:data:`KINDS`) and answer its id.
    ``made_from``: the ids it was made from (``{"pose": "p1", "depth": "d1"}``), which is
    how an item becomes outdated. ``parent``: the map an edited map is a version of."""
    if kind not in KINDS:
        raise StoreError("There is no such kind of spatial result.")
    if not record:
        raise StoreError("There is no picture to keep it for.")
    with _lock:
        index = load(record)
        identifier = _new_id(index, kind, parent)
        index["items"][identifier] = {
            "id": identifier, "kind": kind, "at": time.time(), "data": data,
            "provenance": dict(provenance or {}), "made_from": dict(made_from or {}),
            "parent": str(parent or ""), "state": ""}
        if active:
            _activate(index, identifier)
        _save(index)
    logger.info("Model Chain: spatial — %s kept", identifier)
    return identifier


def next_id(record: str, kind: str, parent: str = "") -> str:
    """The id :func:`add` will give the next item of ``kind`` (an edited map's needs it
    before it is kept)."""
    with _lock:
        return _new_id(json.loads(json.dumps(load(record))), kind, parent)


def item(record: str, identifier: str) -> dict | None:
    if not valid_id(identifier):
        return None
    return load(record)["items"].get(str(identifier))


def items(record: str, kind: str = "") -> list:
    """Every item, oldest first, of ``kind`` when named."""
    found = [entry for entry in load(record)["items"].values()
             if not kind or entry.get("kind") == kind]
    return sorted(found, key=lambda entry: float(entry.get("at") or 0))


def active(record: str, name: str) -> str:
    """The active ``pose``, ``depth``, ``map`` or ``view`` id, or ``""``."""
    return str(load(record)["active"].get(name) or "")


def active_item(record: str, name: str) -> dict | None:
    identifier = active(record, name)
    return item(record, identifier) if identifier else None


def _activate(index: dict, identifier: str) -> list:
    """Make ``identifier`` active; answer the ids marked outdated by it."""
    entry = index["items"].get(identifier)
    if entry is None:
        raise StoreError(f"{identifier} is not kept for this picture.")
    kind = entry["kind"]
    name = {POSE: "pose", DEPTH: "depth", MAP: "map", VIEW: "view"}.get(kind)
    if name is None:
        return []
    before = index["active"].get(name) or ""
    index["active"][name] = identifier
    if kind == DEPTH:
        # A map made from another depth no longer is the picture's active map.
        current = index["items"].get(index["active"].get("map") or "")
        if current and current["made_from"].get("depth") != identifier:
            index["active"]["map"] = ""
    outdated = []
    if before and before != identifier:
        for other in index["items"].values():
            if other["kind"] in (SKELETON, VIEW) and other["made_from"].get(name) == before:
                if other.get("state") != OUTDATED:
                    other["state"] = OUTDATED
                    outdated.append(other["id"])
    return outdated


def make_active(record: str, identifier: str) -> list:
    """Make a pose, depth or map the picture's active one. Answers the skeletons and
    versions now outdated (kept, never deleted)."""
    with _lock:
        index = load(record)
        outdated = _activate(index, str(identifier))
        _save(index)
    logger.info("Model Chain: spatial — %s made active (%d outdated)", identifier,
                len(outdated))
    return outdated


def set_flag(record: str, **values) -> None:
    """``no_person`` and ``settings`` (the last retry's settings, §7)."""
    with _lock:
        index = load(record)
        for name in ("no_person", "settings"):
            if name in values:
                index[name] = values[name]
        _save(index)


def flag(record: str, name: str, default=None):
    return load(record).get(name, default)


# ------------------------------------------------------------- the arrays --

def save_depth(record: str, identifier: str, array) -> None:
    """Keep a depth candidate's raw array, once (§5: it is never changed)."""
    import numpy

    if not valid_id(identifier) or not identifier.startswith(DEPTH):
        raise StoreError("That is not a depth id.")
    target = folder(record) / f"depth-{identifier}.npz"
    if target.exists():
        raise StoreError(f"The depth of {identifier} is already kept and is never changed.")
    target.parent.mkdir(parents=True, exist_ok=True)
    values = numpy.asarray(array, dtype=numpy.float32)
    buffer = io.BytesIO()
    numpy.savez_compressed(buffer, depth=values)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(buffer.getvalue())
    partial.replace(target)
    with _lock:
        _arrays[(key_of(record), identifier)] = values
        _arrays.move_to_end((key_of(record), identifier))
        while len(_arrays) > RAM_ARRAYS:
            _arrays.popitem(last=False)


def load_depth(record: str, identifier: str):
    """A depth candidate's raw array, from RAM or the drive, or ``None``."""
    import numpy

    if not valid_id(identifier):
        return None
    slot = (key_of(record), str(identifier))
    with _lock:
        if slot in _arrays:
            _arrays.move_to_end(slot)
            return _arrays[slot]
    path = folder(record) / f"depth-{identifier}.npz"
    try:
        with numpy.load(path) as found:
            values = numpy.asarray(found["depth"], dtype=numpy.float32)
    except (OSError, KeyError, ValueError):
        return None
    with _lock:
        _arrays[slot] = values
        while len(_arrays) > RAM_ARRAYS:
            _arrays.popitem(last=False)
    return values


def save_map(record: str, identifier: str, data: dict) -> None:
    target = folder(record) / f"map-{identifier}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    partial.replace(target)


def load_map(record: str, identifier: str) -> dict | None:
    if not valid_id(identifier):
        return None
    try:
        data = json.loads((folder(record) / f"map-{identifier}.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def file_of(record: str, name: str) -> Path | None:
    """A file of ``record``'s sidecar by its name, for the inspector's export."""
    if not re.match(r"^[a-z0-9.\-]+\.(svg|json)$", str(name or "")):
        return None
    path = folder(record) / name
    return path if path.is_file() else None


def write_file(record: str, name: str, text: str) -> Path:
    if not re.match(r"^[a-z0-9.\-]+\.(svg|json)$", str(name or "")):
        raise StoreError("That is not a name the sidecar keeps.")
    path = folder(record) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def delete(record: str) -> bool:
    """Delete a picture's spatial data, arrays included. Whether there was any."""
    target = folder(record)
    with _lock:
        for slot in [slot for slot in _arrays if slot[0] == key_of(record)]:
            _arrays.pop(slot, None)
        if not target.is_dir():
            return False
        shutil.rmtree(target, ignore_errors=True)
    logger.info("Model Chain: spatial — a picture's spatial data was deleted")
    return True


def reset() -> None:
    """Forget the arrays held in RAM. For the tests."""
    with _lock:
        _arrays.clear()


__all__ = ["DEPTH", "KINDS", "MAP", "OUTDATED", "POSE", "RAM_ARRAYS", "SKELETON",
           "StoreError", "VIEW", "active", "active_item", "add", "delete", "exists",
           "file_of", "flag", "folder", "item", "items", "key_of", "load", "load_depth",
           "load_map", "make_active", "reset", "root", "save_depth", "save_map",
           "set_flag", "valid_id", "write_file"]
