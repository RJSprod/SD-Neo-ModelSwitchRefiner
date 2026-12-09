"""Conversation+'s macros: snapshots of a generation, kept, listed and edited.

Asked for (2026-12-09): a Conversation+ mode in LLM Studio, on the same local model,
in which the model can make pictures in Forge and videos in WanGP "by calling macros
I make" -- a macro made by a **Snapshot** from the Forge Assistant's ⋯ menu on
Txt2Img, Img2Img or WanGP, of the families MOSS-Image, Krea 2, MiniMax H3, LTX 2.3
and LTX 2.5, each with a guide to how its model is prompted, most of its settings
hidden and only its size, its LoRAs and its prompt (written by the model, or fixed)
to edit; a snapshot of Txt2Img with ImageStitch on is an edit, told apart from one of
Img2Img. docs/28-conversation-plus.md is the whole of it.

A macro is a record in ``plus-macros.json`` beside the threads:

``name``      what the conversation calls it, ``@name``: lower-case letters, digits,
              dots, dashes and underscores (``krea.portrait``).
``label``     a few words of what it makes, for the model's list and the menus.
``kind``      one of :data:`KINDS`: a new image, an image edit, a new video, a first
              frame to video -- the four kinds of request the model is told about.
``family``    one of :data:`FAMILIES`, from the snapshot.
``target``    where it runs: Txt2Img, Img2Img, or WanGP.
``stitch``    a Txt2Img edit, through ImageStitch, rather than Img2Img's.
``guide``     how its model is prompted: given to the model only when the macro is
              used, never kept in the system prompt (its cache).
``prompt``    ``{"mode": "model" | "fixed", "text": ...}``: the model writes the prompt,
              or the macro always runs the text it was given -- which skips the model.
``size``      ``{"width", "height", "mode": "fixed" | "picture"}``: a size, or for an
              edit the picture's own shape at the snapshot's area.
``loras``     ``[{"name", "weight"}]``: Forge's extra networks or WanGP's LoRAs.
``settings``  everything else, as the snapshot took it: Forge's Generate inputs, or
              Mini Paint's WanGP snapshot. Never shown, never logged.

Nothing here logs a prompt, a guide or a path: names of macros are the user's choices
from a list and are named, as presets are.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import secrets
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "plus-macros.json"
SCHEMA = 1

IMAGE = "image"
EDIT = "edit"
VIDEO = "video"
FRAME_VIDEO = "frame_video"
KINDS = (IMAGE, EDIT, VIDEO, FRAME_VIDEO)
KIND_LABELS = {
    IMAGE: "New image",
    EDIT: "Image edit",
    VIDEO: "New video",
    FRAME_VIDEO: "First frame to video",
}
"""The four kinds of request the model is told about, in its words."""
NEEDS_PICTURE = (EDIT, FRAME_VIDEO)
MAKES_VIDEO = (VIDEO, FRAME_VIDEO)

TXT2IMG = "txt2img"
IMG2IMG = "img2img"
WANGP = "wangp"
TARGETS = (TXT2IMG, IMG2IMG, WANGP)
TARGET_LABELS = {TXT2IMG: "Txt2Img", IMG2IMG: "Img2Img", WANGP: "WanGP"}

MOSS = "moss"
KREA2 = "krea2"
MINIMAX_H3 = "minimax_h3"
LTX23 = "ltx23"
LTX25 = "ltx25"
FAMILIES = {
    MOSS: "MOSS-Image",
    KREA2: "Krea 2",
    MINIMAX_H3: "MiniMax H3",
    LTX23: "LTX 2.3",
    LTX25: "LTX 2.5",
}
FORGE_FAMILIES = (MOSS, KREA2)
WANGP_FAMILIES = (MINIMAX_H3, LTX23, LTX25)

MODEL_WRITES = "model"
FIXED = "fixed"
PROMPT_MODES = (MODEL_WRITES, FIXED)

SIZE_FIXED = "fixed"
SIZE_PICTURE = "picture"
SIZE_MODES = (SIZE_FIXED, SIZE_PICTURE)

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
RESERVED = ("image", "video", "output", "step")
"""First parts a name may not have: they are how the conversation names its pictures."""
MAX_LABEL = 120
MAX_GUIDE = 6000
MAX_FIXED = 6000
MAX_LORAS = 12
MAX_LORA_NAME = 200
MAX_MACROS = 100
MIN_SIDE = 64
MAX_SIDE = 4096

_GUIDE_TAIL = {
    IMAGE: "Write one prompt for one picture.",
    EDIT: ("This macro changes a picture you are given. Say the change first -- what to "
           "add, take away or alter -- then what must stay as it is. Do not describe the "
           "whole picture again."),
    VIDEO: "Write one prompt for one video, on one line.",
    FRAME_VIDEO: ("This macro starts the video from a picture you are given, its first "
                  "frame. Describe what happens from that frame on: the motion, the camera "
                  "and the sound. Do not describe the picture itself again. One line."),
}

DEFAULT_GUIDES = {
    KREA2: (
        "Krea 2 reads plain, descriptive English, not lists of tags. Write two to four "
        "sentences: the subject and what it is doing, the setting, the light, the camera "
        "and lens or medium, and the look. Concrete words beat praise: say 'soft north "
        "light through a dusty window' rather than 'beautiful lighting'. No negative "
        "prompt, no weights, no brackets."
    ),
    MOSS: (
        "MOSS-Image follows careful, literal descriptions. Describe the main subject "
        "first, then its place in the frame, the background, the light and the style, in "
        "full sentences. Text that must appear in the picture goes in double quotes. Keep "
        "it under about 120 words."
    ),
    MINIMAX_H3: (
        "MiniMax H3 makes a video with its sound. Describe one continuous shot in the "
        "present tense: who or what is seen, what happens in order, how the camera moves, "
        "and what is heard -- speech in double quotes with who says it, then the "
        "surrounding sound and any music. Keep it to one paragraph of under about 150 "
        "words, on one line."
    ),
    LTX23: (
        "LTX writes one flowing paragraph, in the present tense, in the order things "
        "happen: start with the main action, then specific movements and gestures, how "
        "people and things look, the background, the camera's angle and movement, the "
        "light and colour, and any change or sudden event. Plain sentences, no lists. "
        "Under about 200 words, on ONE line: WanGP reads every line as a prompt of its own."
    ),
}
DEFAULT_GUIDES[LTX25] = DEFAULT_GUIDES[LTX23]

_lock = threading.RLock()


class Refused(ValueError):
    """A macro that cannot be saved or changed, in a sentence for the screen."""


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def default_guide(family: str, kind: str) -> str:
    """The guide a macro of ``family`` and ``kind`` starts with."""
    body = DEFAULT_GUIDES.get(family, "Write a clear, specific prompt.")
    tail = _GUIDE_TAIL.get(kind, "")
    return (body + "\n\n" + tail).strip()


def kinds_for(target: str, stitch: bool = False) -> tuple:
    """The kinds a macro of ``target`` may be. Txt2Img makes new pictures, or edits
    them through ImageStitch; Img2Img edits; WanGP makes videos, from a first frame
    or from words alone."""
    if target == TXT2IMG:
        return (EDIT,) if stitch else (IMAGE,)
    if target == IMG2IMG:
        return (EDIT,)
    if target == WANGP:
        return (VIDEO, FRAME_VIDEO)
    return ()


# --------------------------------------------------------------------- storage --


def _read() -> dict:
    where = path()
    if not where.is_file():
        return {"schema": SCHEMA, "macros": []}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: Conversation+'s macros could not be read; none are "
                       "offered until the file is readable or saved again")
        return {"schema": SCHEMA, "macros": [], "unreadable": True}
    found = []
    for raw in data.get("macros") or []:
        record = _normalized(raw)
        if record is not None:
            found.append(record)
    return {"schema": SCHEMA, "macros": found}


def _write(data: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"schema": SCHEMA, "macros": data["macros"]})


def _clean_line(text, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit]


def _clean_size(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    try:
        width, height = int(raw.get("width")), int(raw.get("height"))
    except (TypeError, ValueError):
        return None
    if not (MIN_SIDE <= width <= MAX_SIDE and MIN_SIDE <= height <= MAX_SIDE):
        return None
    mode = raw.get("mode") if raw.get("mode") in SIZE_MODES else SIZE_FIXED
    return {"width": width, "height": height, "mode": mode}


def _clean_loras(raw) -> list:
    kept = []
    for item in list(raw or [])[:MAX_LORAS]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or len(name) > MAX_LORA_NAME or "\n" in name or ">" in name or "<" in name:
            continue
        try:
            weight = round(float(item.get("weight", 1.0)), 3)
        except (TypeError, ValueError):
            continue
        if not -10.0 <= weight <= 10.0:
            continue
        kept.append({"name": name, "weight": weight})
    return kept


def _normalized(raw) -> dict | None:
    """One stored macro, or None for a record that is not one."""
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "")
    target = raw.get("target")
    family = raw.get("family")
    kind = raw.get("kind")
    if not NAME_RE.match(name) or target not in TARGETS or family not in FAMILIES:
        return None
    if kind not in kinds_for(target, bool(raw.get("stitch"))):
        return None
    prompt = raw.get("prompt") if isinstance(raw.get("prompt"), dict) else {}
    mode = prompt.get("mode") if prompt.get("mode") in PROMPT_MODES else MODEL_WRITES
    text = str(prompt.get("text") or "")[:MAX_FIXED]
    if mode == FIXED and not text.strip():
        mode = MODEL_WRITES
    settings = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
    identifier = str(raw.get("id") or "")
    if not re.match(r"^m[0-9a-f]{12}$", identifier):
        identifier = "m" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return {
        "id": identifier,
        "name": name,
        "label": _clean_line(raw.get("label"), MAX_LABEL),
        "kind": kind,
        "family": family,
        "target": target,
        "stitch": bool(raw.get("stitch")) and target == TXT2IMG,
        "guide": str(raw.get("guide") or "")[:MAX_GUIDE],
        "prompt": {"mode": mode, "text": text},
        "size": _clean_size(raw.get("size")),
        "loras": _clean_loras(raw.get("loras")),
        "settings": settings,
        "created": float(raw.get("created") or 0.0),
        "updated": float(raw.get("updated") or 0.0),
    }


# ----------------------------------------------------------------------- reading --


def public(record: dict) -> dict:
    """A macro as a page may see it: everything but its hidden settings."""
    shown = {key: copy.deepcopy(value) for key, value in record.items() if key != "settings"}
    shown["kind_label"] = KIND_LABELS.get(record["kind"], "")
    shown["family_label"] = FAMILIES.get(record["family"], "")
    shown["target_label"] = TARGET_LABELS.get(record["target"], "")
    shown["needs_picture"] = record["kind"] in NEEDS_PICTURE
    shown["makes_video"] = record["kind"] in MAKES_VIDEO
    shown["kinds"] = list(kinds_for(record["target"], record["stitch"]))
    # What Default guide puts back, for each kind it may be changed to.
    shown["default_guides"] = {kind: default_guide(record["family"], kind) for kind in shown["kinds"]}
    return shown


def catalog() -> list:
    """Every macro, by name."""
    with _lock:
        return sorted(_read()["macros"], key=lambda record: record["name"])


def get(name_or_id: str) -> dict | None:
    """One macro by its name (with or without the ``@``) or its id."""
    wanted = str(name_or_id or "").strip().lstrip("@").lower()
    if not wanted:
        return None
    for record in catalog():
        if record["name"] == wanted or record["id"] == wanted:
            return record
    return None


def fingerprint() -> str:
    """What the model's list of macros is drawn from: changes only when a macro's
    name, kind, label or prompt mode does, so its system prompt -- and its cache --
    stays the same while only a guide or a size is edited."""
    shown = [(record["name"], record["kind"], record["label"], record["prompt"]["mode"],
              record["family"]) for record in catalog()]
    return hashlib.sha256(json.dumps(shown).encode("utf-8")).hexdigest()[:16]


def suggest_name(family: str, kind: str) -> str:
    """A free name for a new macro of ``family`` and ``kind``."""
    base = {MOSS: "moss", KREA2: "krea", MINIMAX_H3: "minimax", LTX23: "ltx23",
            LTX25: "ltx25"}.get(family, "macro")
    base += "." + {IMAGE: "image", EDIT: "edit", VIDEO: "video", FRAME_VIDEO: "animate"}.get(kind, "make")
    taken = {record["name"] for record in catalog()}
    if base not in taken:
        return base
    for number in range(2, 1000):
        candidate = f"{base}{number}"
        if candidate not in taken:
            return candidate
    return base + "." + secrets.token_hex(2)


# ----------------------------------------------------------------------- writing --


def _check_name(name: str, macros: list, own_id: str = "") -> str:
    cleaned = str(name or "").strip().lstrip("@").lower()
    if not NAME_RE.match(cleaned):
        raise Refused("A macro's name is lower-case letters, digits, dots, dashes and "
                      "underscores, up to 48, starting with a letter or a digit.")
    if cleaned.split(".", 1)[0] in RESERVED:
        raise Refused(f"@{cleaned.split('.', 1)[0]} names the conversation's pictures and "
                      "videos; choose another name.")
    if any(record["name"] == cleaned and record["id"] != own_id for record in macros):
        raise Refused(f"There is already a macro called @{cleaned}.")
    return cleaned


def _edited(record: dict, changes: dict) -> dict:
    """``record`` with the editable fields of ``changes`` put in, checked."""
    changed = copy.deepcopy(record)
    if "label" in changes:
        changed["label"] = _clean_line(changes.get("label"), MAX_LABEL)
    if "guide" in changes:
        changed["guide"] = str(changes.get("guide") or "")[:MAX_GUIDE]
    if "kind" in changes:
        kind = changes.get("kind")
        if kind not in kinds_for(changed["target"], changed["stitch"]):
            raise Refused("This macro cannot make that kind of thing.")
        changed["kind"] = kind
    if "prompt" in changes:
        prompt = changes.get("prompt") if isinstance(changes.get("prompt"), dict) else {}
        mode = prompt.get("mode", changed["prompt"]["mode"])
        if mode not in PROMPT_MODES:
            raise Refused("A macro's prompt is written by the model, or fixed.")
        text = str(prompt.get("text", changed["prompt"]["text"]) or "")
        if len(text) > MAX_FIXED:
            raise Refused(f"A fixed prompt is at most {MAX_FIXED:,} characters.")
        if mode == FIXED and not text.strip():
            raise Refused("A fixed prompt needs its words.")
        changed["prompt"] = {"mode": mode, "text": text}
    if "size" in changes:
        if changes.get("size") is None:
            changed["size"] = None
        else:
            size = _clean_size(changes.get("size"))
            if size is None:
                raise Refused(f"A size is two whole numbers from {MIN_SIDE} to {MAX_SIDE}.")
            if size["mode"] == SIZE_PICTURE and changed["kind"] not in NEEDS_PICTURE:
                raise Refused("Only a macro given a picture can take its shape from it.")
            changed["size"] = size
    if "loras" in changes:
        raw = changes.get("loras")
        if not isinstance(raw, list):
            raise Refused("LoRAs are a list.")
        kept = _clean_loras(raw)
        if len(kept) != len(raw[:MAX_LORAS]) or len(raw) > MAX_LORAS:
            raise Refused(f"Each LoRA needs a name and a weight from -10 to 10, at most {MAX_LORAS}.")
        changed["loras"] = kept
    return changed


def create(*, target: str, family: str, kind: str, name: str, settings: dict, label: str = "",
           guide: str | None = None, prompt: dict | None = None, size: dict | None = None,
           loras: list | None = None, stitch: bool = False) -> dict:
    """Save a new macro from a snapshot. Raises :class:`Refused` with a sentence."""
    if target not in TARGETS:
        raise Refused("A macro is made on Txt2Img, Img2Img or WanGP.")
    if family not in FAMILIES:
        raise Refused("Macros are made for MOSS-Image, Krea 2, MiniMax H3, LTX 2.3 or LTX 2.5.")
    if family in FORGE_FAMILIES and target == WANGP or family in WANGP_FAMILIES and target != WANGP:
        raise Refused("That model does not run there.")
    stitch = bool(stitch) and target == TXT2IMG
    if kind not in kinds_for(target, stitch):
        raise Refused("A snapshot of that tab cannot make that kind of thing.")
    if not isinstance(settings, dict) or not settings:
        raise Refused("The snapshot holds no settings. Take it again.")
    now = time.time()
    with _lock:
        data = _read()
        if data.get("unreadable"):
            raise Refused("The macros file could not be read, so nothing was saved over it.")
        if len(data["macros"]) >= MAX_MACROS:
            raise Refused(f"There are {MAX_MACROS} macros already. Delete one first.")
        record = {
            "id": "m" + secrets.token_hex(6),
            "name": "",
            "label": "",
            "kind": kind,
            "family": family,
            "target": target,
            "stitch": stitch,
            "guide": default_guide(family, kind),
            "prompt": {"mode": MODEL_WRITES, "text": ""},
            "size": None,
            "loras": [],
            "settings": settings,
            "created": now,
            "updated": now,
        }
        record["name"] = _check_name(name, data["macros"])
        changes = {"label": label}
        if guide is not None:
            changes["guide"] = guide
        if prompt is not None:
            changes["prompt"] = prompt
        if size is not None:
            changes["size"] = size
        if loras is not None:
            changes["loras"] = loras
        record = _edited(record, changes)
        data["macros"].append(record)
        _write(data)
    logger.info("Model Chain: Conversation+ macro @%s saved (%s, %s)", record["name"],
                FAMILIES[family], KIND_LABELS[kind].lower())
    return record


def update(macro_id: str, changes: dict) -> dict:
    """Change a macro's editable fields: its name, label, guide, kind (where it may
    be another), prompt, size and LoRAs. Its settings are the snapshot's."""
    if not isinstance(changes, dict):
        raise Refused("Nothing to change.")
    with _lock:
        data = _read()
        if data.get("unreadable"):
            raise Refused("The macros file could not be read, so nothing was saved over it.")
        for at, record in enumerate(data["macros"]):
            if record["id"] != macro_id:
                continue
            changed = _edited(record, changes)
            if "name" in changes:
                changed["name"] = _check_name(changes.get("name"), data["macros"], record["id"])
            changed["updated"] = time.time()
            data["macros"][at] = changed
            _write(data)
            return changed
    raise Refused("That macro is gone.")


def delete(macro_id: str) -> bool:
    """Forget a macro. Jobs made with it keep what they made."""
    with _lock:
        data = _read()
        if data.get("unreadable"):
            raise Refused("The macros file could not be read, so nothing was changed.")
        kept = [record for record in data["macros"] if record["id"] != macro_id]
        if len(kept) == len(data["macros"]):
            return False
        gone = [record["name"] for record in data["macros"] if record["id"] == macro_id]
        data["macros"] = kept
        _write(data)
    logger.info("Model Chain: Conversation+ macro @%s deleted", gone[0] if gone else "?")
    return True
