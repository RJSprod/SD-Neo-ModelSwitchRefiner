"""Conversation+'s macros: snapshots of a generation, kept, listed and edited.

Asked for (2026-12-09): a Conversation+ mode in LLM Studio, on the same local model,
in which the model can make pictures in Forge and videos in WanGP "by calling macros
I make" -- a macro made by a **Snapshot** from the Forge Assistant's ⋯ menu on
Txt2Img, Img2Img or WanGP, of the families MOSS-Image, Krea 2, SDXL, Flux.2 Klein 9B,
Qwen-Image 2.1,
MiniMax H3, LTX 2.3 and LTX 2.5, each with a guide to how its model is prompted, most of its settings
hidden and only its size, its LoRAs and its prompt (written by the model, or fixed)
to edit; a snapshot of Txt2Img with ImageStitch on is an edit, told apart from one of
Img2Img. docs/28-conversation-plus.md is the whole of it.

A macro is a record in ``plus-macros.json`` beside the threads:

``name``      what the conversation calls it, ``@name``: lower-case letters, digits,
              dots, dashes and underscores (``krea.portrait``).
``label``     a few words of what it makes, for the model's list and the menus.
``kind``      one of :data:`KINDS`: a new image, an image edit, a new image from a
              character reference (MOSS Ref Fast), a new video, a first frame to video --
              the kinds of request the model is told about.
``family``    one of :data:`FAMILIES`, from the snapshot.
``target``    where it runs: Txt2Img, Img2Img, or WanGP.
``stitch``    a Txt2Img edit, through ImageStitch, rather than Img2Img's.
``guide``     how its model is prompted: given to the model only when the macro is
              used, never kept in the system prompt (its cache).
``prompt``    ``{"mode": "model" | "fixed", "text": ...}``: the model writes the prompt,
              or the macro always runs the text it was given -- which skips the model.
``size``      ``{"width", "height", "mode": "fixed" | "picture"}``: a size, or for an
              edit the picture's own shape at the snapshot's area.
``loras``     ``[{"name", "weight"}]``: Forge's extra networks or WanGP's LoRAs. A WanGP
              LoRA also keeps its ``multiplier``, WanGP's own token for it: one strength,
              a strength per guidance phase (``1;0.5``), per step (``1,0.8,0.6``) or per
              step in each phase (``1,0.8;0.7,0.5``), as the user's WanGP plugin writes
              them (:func:`clean_multiplier`). ``weight`` is its first number.
``settings``  everything else, as the snapshot took it: Forge's Generate inputs and the
              Settings page's infotext settings, or Mini Paint's WanGP snapshot -- the
              settings WanGP records for its model, the dict it writes into a video.
              Never shown, never logged.
``sheet``     those settings as PNG Info or WanGP's Load Settings would name them, one
              row a setting (``{key, name, value, type, ...}``): what the macro shows,
              and the names the model may change them by.
``editable``  the keys of the rows the model may change in a call, when the user asks
              (``<macro name="NAME" steps="40">``): ticked on the macro by the user, and
              none until they are. Asked for on 2026-12-09: "Our macro should indicate
              what fields can be edited, if so the user ask the LLM to do so." The first
              build ticked a few on every new macro (:data:`FIRST_TICKS`), and a MOSS
              macro's call ran at 20 steps where its snapshot said 12: "it should not be
              changing these values. Only the prompt or the LoRa ... I didn't enable that
              yet." So a macro runs at its own settings: the model writes its prompt and
              gives it a picture, the LoRAs are the macro's own (set in its editor), and
              nothing else changes until a setting is ticked.
``literals``  a Forge macro's own ``{"positive", "negative"}``: put in front of the prompt
              and after it, exactly as written, whatever the model writes -- what Txt2Img's
              two Literal Prompt boxes are, kept on the macro (2026-12-10: "this will allow
              me to force in lora triggers or wild cards without being over written"). A
              snapshot starts them from the boxes and moves a ``__wildcard__`` standing on
              its own in the prompt to the Negative Literal (``mc_plus_forge.take_wildcards``).
              None for a macro made before them, and for WanGP's: :func:`literals_of` says
              what its runs put round the prompt.

Nothing here logs a prompt, a guide or a path: names of macros are the user's choices
from a list and are named, as presets are.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
import secrets
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "plus-macros.json"
SCHEMA = 3
"""The macros file's form. 2 since 2026-12-09: no setting is ticked for the model unless the
user ticks it. A file of 1 is read with :data:`FIRST_TICKS` cleared from it, once."""

IMAGE = "image"
EDIT = "edit"
VIDEO = "video"
FRAME_VIDEO = "frame_video"
REF = "ref"
"""A new picture of the character in a reference picture, made with MOSS Ref Fast
(:mod:`mc_moss_ref`): MOSS-Image's, on Txt2Img, its picture going in through ImageStitch
(2026-12-22: "this should save a new macro type for moss, so not image or edit, but ref")."""
REF_VIDEO = "ref_video"
"""A new video of who or what one reference picture shows, made with MiniMax H3's Ref2VA
model in WanGP; a first and a last frame may go with it, when you ask for them
(2026-12-23: "minimax h3 input image as reference (not first or last image)")."""
KINDS = (IMAGE, EDIT, REF, VIDEO, FRAME_VIDEO, REF_VIDEO)
KIND_LABELS = {
    IMAGE: "New image",
    EDIT: "Image edit",
    REF: "MOSS Ref",
    VIDEO: "New video",
    FRAME_VIDEO: "First frame to video",
    REF_VIDEO: "Reference to video",
}
"""The kinds of request, as the page names them."""
KIND_WORDS = {IMAGE: "new image", EDIT: "image edit",
              REF: "new image of the character in a reference picture", VIDEO: "new video",
              FRAME_VIDEO: "first frame to video",
              REF_VIDEO: "new video of who or what a reference picture shows"}
"""What each kind of macro makes, as its note says it (``mc_plus.macro_note``)."""
STITCH_LABEL = "Reference to image"
"""What a Txt2Img edit through ImageStitch is called on screen: its picture goes in as
the edit model's reference (2026-12-10: "Krea and Moss reference to image via image
stitch input"). The model is told it is an image edit, as before."""
NEEDS_PICTURE = (EDIT, FRAME_VIDEO, REF_VIDEO)
"""The kinds whose size may be taken from their picture."""
WORKS_FROM_PICTURES = (EDIT, REF, REF_VIDEO)
"""The kinds a call hands pictures to as ``picture``."""
MAKES_VIDEO = (VIDEO, FRAME_VIDEO, REF_VIDEO)

TXT2IMG = "txt2img"
IMG2IMG = "img2img"
WANGP = "wangp"
TARGETS = (TXT2IMG, IMG2IMG, WANGP)
TARGET_LABELS = {TXT2IMG: "Txt2Img", IMG2IMG: "Img2Img", WANGP: "WanGP"}

MOSS = "moss"
KREA2 = "krea2"
SDXL = "sdxl"
KLEIN = "klein"
QWEN21 = "qwen21"
MINIMAX_H3 = "minimax_h3"
REFERENCE_MODEL = "ref2va"
"""Mini Paint NEO's word for MiniMax H3's Ref2VA (a snapshot's ``target``): the one WanGP
model whose pictures may be references. FL2VA has the same family and takes frames alone."""
LTX23 = "ltx23"
LTX25 = "ltx25"
FAMILIES = {
    MOSS: "MOSS-Image",
    KREA2: "Krea 2",
    SDXL: "SDXL",
    KLEIN: "Flux.2 Klein 9B",
    QWEN21: "Qwen-Image 2.1",
    MINIMAX_H3: "MiniMax H3",
    LTX23: "LTX 2.3",
    LTX25: "LTX 2.5",
}
FORGE_FAMILIES = (MOSS, KREA2, SDXL, KLEIN, QWEN21)

PICTURE_LIMITS = {KREA2: 3, MOSS: 4, SDXL: 1, KLEIN: 4, QWEN21: 10}
"""The most pictures an edit of each Forge family is handed, first to last: Forge Neo reads
the Img2Img picture and then ImageStitch's, in that order, as one list of references, and
Krea 2 (with the Edit V2 LoRAs) is used with up to three, MOSS-Image with up to four
(2026-12-14: "lets support up to 3 images for krea image edit v2 ... moss edit supports
four images"), Flux.2 Klein 9B with up to four (Black Forest Labs' own limit for Klein), Qwen-Image 2.1
with up to ten (the Qwen team's own limit). SDXL
reads no references: its edit is the Img2Img picture alone. A message
carrying more hands the first ones, in order; fewer, or none, is Forge's to handle ("edit
models allows input images but should not require it, let forge handle")."""
WANGP_FAMILIES = (MINIMAX_H3, LTX23, LTX25)

MODEL_WRITES = "model"
FIXED = "fixed"
PROMPT_MODES = (MODEL_WRITES, FIXED)

SIZE_FIXED = "fixed"
SIZE_PICTURE = "picture"
SIZE_MODES = (SIZE_FIXED, SIZE_PICTURE)

ROW_TYPES = ("int", "float", "bool", "text", "choice", "size", "fixed")
"""A sheet row's kind: what a change to it is read as; ``fixed`` rows never change."""
KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
MAX_ROWS = 260
FIRST_TICKS = {
    "forge": ("size", "steps", "cfg_scale", "distilled_cfg_scale", "sampler", "schedule_type",
              "seed", "denoising_strength", "negative_prompt"),
    "wangp": ("size", "seed", "num_inference_steps", "guidance_scale", "video_length",
              "negative_prompt"),
}
"""What the first build ticked for the model to change on every new macro, where its sheet
had them: Forge's tabs, and WanGP. Never the user's choice, and no longer anyone's: a macro
whose ticks in a file of schema 1 are still exactly these is read with none (:func:`_read`)."""
DEFAULT_TICKS = ("size", "seed")
"""What every macro lets the model change until the user unticks it: its size, one of the
sizes its generator allows, and its seed (2026-12-12: "lets unlock the ability to set
resolution ... let the model choose to fix the seed"). Every other setting needs the
user's tick (2026-12-09: "I didn't enable that yet"). A file of schema 2 or before is read
with both ticked on every macro that has them, once (:func:`_tick_size_and_seed`)."""
SEED_ROW_TOP = 4294967294
MAX_SAVED = 40
WANGP_LEFT_OUT = ("prompt", "activated_loras", "loras_multipliers", "model_type", "base_model_type",
                  "model_filename", "type", "settings_version", "state", "mode", "lset_name",
                  "lset_filter", "lset_picks", "client_id", "resolution")
"""WanGP's keys a sheet leaves out: the prompt and the LoRAs are the macro's own fields, the
size is one row, and the rest say what the settings are, not how they generate -- the three
``lset`` keys are WanGP's own form, its lists of LoRA presets, which WanGP takes off before
it queues a task (and since WanGP 21.10 refuses ``lset_picks`` in one)."""
WANGP_NAMES = {"num_inference_steps": "steps", "video_length": "frames", "guidance_scale": "guidance",
               "flow_shift": "shift", "negative_prompt": "negative prompt"}
"""A word for the model beside some of WanGP's keys."""

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
RESERVED = ("image", "video", "output", "step", "media", "wildcard", "object", "deepvision",
            "token", "lora", "bbox", "upscale", "inspect", "edit", "mask", "concatenate")
"""First parts a name may not have, being the conversation's own words: ``@image.N``,
``@video.N``, ``@output.last``, ``@step.K``, ``@media``, the list of the thread's
pictures and videos (:mod:`mc_llm_media`), ``@wildcard.NAME``, a line of the user's
wildcard file (:func:`mc_plus.wildcard_refs`), and ``@lora.compare``
(:mod:`mc_plus_compare`). A macro called ``lora.`` something before 2026-12-22 still runs by
its name: only a new one may not take it. ``@bbox`` (:mod:`mc_plus_boxes`) is one too."""
MAX_LABEL = 120
MAX_GUIDE = 6000
MAX_FIXED = 24000
"""A fixed prompt, in characters: a call's own (``mc_plus.MAX_PROMPT``) since 2026-12-12,
6,000 until then ("creating very long prompts")."""
LITERAL_SIDES = ("positive", "negative")
MAX_LITERAL = 2000
MAX_LORA_NAME = 200
MAX_MULTIPLIER = 1000
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
MULTIPLIER_RE = re.compile(rf"^{_NUMBER}(?:[,;:]{_NUMBER})*$")
"""WanGP's multiplier token for one LoRA: numbers joined by ``,`` (a step each) and
``;`` (a guidance phase each), or with ``:`` branches, which are kept as written."""
MAX_MACROS = 100
MIN_SIDE = 64
MAX_SIDE = 4096

_lock = threading.RLock()
_rewrite_failed = False
"""Set when a file of schema 1 could not be written again (:func:`_untick`): it is read in
its new form from then on, and the write is not tried at every read of this run."""


class Refused(ValueError):
    """A macro that cannot be saved or changed, in a sentence for the screen."""


class Taken(Refused):
    """A name another macro of yours has: the page asks whether to replace that one, and
    saves again with ``replace`` (docs/28 §109)."""


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def needs_picture(record: dict) -> bool:
    """Whether a macro cannot run without a picture: a video from a first frame. A Forge
    edit takes the pictures it is given and runs without one (2026-12-14)."""
    return (record or {}).get("kind") == FRAME_VIDEO


def takes_pictures(record: dict) -> bool:
    """Whether a macro is handed the pictures a call names: an edit, a MOSS Ref, a reference
    to video, or a macro of an object's settings made through ImageStitch."""
    record = record or {}
    return record.get("kind") in WORKS_FROM_PICTURES or bool(record.get("optional_picture"))


def picture_limit(record: dict) -> int:
    """How many pictures a run of ``record`` is handed at most (:data:`PICTURE_LIMITS`): one
    for any other macro that takes a picture."""
    record = record or {}
    if record.get("target") == "concatenate":
        import mc_plus_concatenate

        return mc_plus_concatenate.MOST
    if record.get("target") == WANGP or record.get("kind") == REF:
        return 1
    return PICTURE_LIMITS.get(record.get("family"), 1)


def note_words(record: dict) -> dict:
    """What a macro's editor builds its note from as you change it, as
    ``mc_plus.macro_note`` does: its model's name, the words of each kind and how many
    pictures an edit of it reads."""
    record = record or {}
    return {"family": FAMILIES.get(record.get("family"), str(record.get("family") or "")),
            "kinds": dict(KIND_WORDS), "limit": picture_limit(record)}


def default_guide(family: str, kind: str, stitch: bool = False) -> str:
    """The system's guide for a macro of ``family``, ``kind`` and ``stitch``
    (:func:`mc_plus_guides.system_guide`): never changed, whatever your defaults say."""
    import mc_plus_guides

    return mc_plus_guides.system_guide(family, kind, stitch)


def starting_guide(family: str, kind: str, stitch: bool = False) -> str:
    """The guide a new macro takes once, when it is made: your default for its model and
    variant, else the system's (:mod:`mc_plus_guides`). It is the macro's own from then on:
    a default changed later reaches no macro made before (2026-12-15: "Once the macro is
    built, dont change that")."""
    import mc_plus_guides

    return mc_plus_guides.starting_guide(family, kind, stitch)


def kind_label(kind: str, stitch: bool = False) -> str:
    """A kind as the screen names it: an edit through ImageStitch is a reference to image."""
    if kind == EDIT and stitch:
        return STITCH_LABEL
    return KIND_LABELS.get(kind, "")


def reads_reference(target: str, settings) -> bool:
    """Whether a WanGP macro's or snapshot's ``settings`` are of the model that takes a
    reference picture (:data:`REFERENCE_MODEL`)."""
    return (target == WANGP and isinstance(settings, dict)
            and str(settings.get("target") or "") == REFERENCE_MODEL)


def kinds_for(target: str, stitch: bool = False, ref: bool = False,
              reference: bool = False) -> tuple:
    """The kinds a macro of ``target`` may be. Txt2Img makes new pictures, or edits
    them through ImageStitch, or with MOSS Ref Fast on (``ref``) keeps the character of
    ImageStitch's picture; Img2Img edits; WanGP makes videos, from a first frame
    or from words alone, and with its Ref2VA model (``reference``,
    :func:`reads_reference`) from a reference picture first of all."""
    if target == TXT2IMG and ref:
        return (REF,)
    if target == TXT2IMG:
        return (EDIT,) if stitch else (IMAGE,)
    if target == IMG2IMG:
        return (EDIT,)
    if target == WANGP:
        return (REF_VIDEO, VIDEO, FRAME_VIDEO) if reference else (VIDEO, FRAME_VIDEO)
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
    schema = data.get("schema")
    if schema == 1:
        _untick(found)
    if schema in (1, 2):
        _tick_size_and_seed(found)
    return {"schema": SCHEMA, "macros": found}


def _untick(found: list) -> None:
    """A file of schema 1 read for the first time: each macro whose ticks are still the
    ones the first build gave it (:data:`FIRST_TICKS`) left with none, and the file
    written again as it now reads, so this happens once and a tick made later stays."""
    global _rewrite_failed
    cleared = 0
    for record in found:
        first = FIRST_TICKS["wangp" if record["target"] == WANGP else "forge"]
        if record["editable"] and record["editable"] == _clean_editable(first, record["sheet"]):
            record["editable"] = []
            cleared += 1
    if _rewrite_failed:
        return
    with _lock:
        try:
            _write({"macros": found})
        except Exception:
            _rewrite_failed = True
            logger.warning("Model Chain: Conversation+'s macros could not be written again in "
                           "their new form; they are read that way until they are saved")
            return
    if cleared:
        logger.info("Model Chain: Conversation+: the settings ticked for the model by default "
                    "were cleared from %d macro%s; a macro runs at its own settings until you "
                    "tick one", cleared, "" if cleared == 1 else "s")


def _tick_size_and_seed(found: list) -> None:
    """A file of schema 2 or before read for the first time: size and seed ticked on every
    macro whose sheet has them (:data:`DEFAULT_TICKS`), and the file written again as it
    now reads, so this happens once and a tick taken off later stays off."""
    global _rewrite_failed
    ticked = 0
    for record in found:
        before = list(record["editable"])
        record["editable"] = _clean_editable(list(before) + list(DEFAULT_TICKS), record["sheet"])
        if record["editable"] != before:
            ticked += 1
    if _rewrite_failed:
        return
    with _lock:
        try:
            _write({"macros": found})
        except Exception:
            _rewrite_failed = True
            logger.warning("Model Chain: Conversation+'s macros could not be written again in "
                           "their new form; they are read that way until they are saved")
            return
    if ticked:
        logger.info("Model Chain: Conversation+: size and seed are ticked for the model on %d "
                    "macro%s now; untick either on a macro to keep it as the macro has it",
                    ticked, "" if ticked == 1 else "s")


def default_ticks(sheet: list) -> list:
    """What a new macro lets the model change: :data:`DEFAULT_TICKS`, where its sheet has them."""
    return _clean_editable(list(DEFAULT_TICKS), _clean_sheet(sheet))


def _write(data: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"schema": SCHEMA, "macros": data["macros"]})
    _changed()


def _changed() -> None:
    """Every Conversation+ thread lists the macros in its system prompt: the thread last
    sent a request is read again in the background once the changes settle, if its list
    is not the one its cache was read with (mc_llm_conversation_ops.system_changed).
    It only sets a timer, so it is safe under :data:`_lock`."""
    try:
        import mc_llm_conversation_ops as ops

        ops.system_changed(None, ops.MACROS_CHANGED)
    except Exception:
        logger.debug("Model Chain: could not follow a change of the macros", exc_info=True)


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


def clean_multiplier(value) -> str | None:
    """One LoRA's strength as WanGP reads it, kept as written -- ``0.8``, a strength
    per guidance phase (``1;0.5``), per step (``1,0.8,0.6``), per step in each phase
    (``1,0.8;0.7,0.5``), or with ``:`` branches -- or None for anything else. Every
    number in it is from -10 to 10. Asked for on 2026-12-10: "the macro are not
    supporting phases that have different values for each step. I need that. I
    currently have it supported for my wan2gp plugin"."""
    text = str(value if value is not None else "").strip()
    if not text or len(text) > MAX_MULTIPLIER or not MULTIPLIER_RE.match(text):
        return None
    numbers = [float(part) for part in re.split(r"[,;:]", text)]
    if any(not math.isfinite(number) or not -10.0 <= number <= 10.0 for number in numbers):
        return None
    return text


def scheduled(token) -> bool:
    """Whether a multiplier token is more than one strength: per phase, step or branch."""
    return any(mark in str(token or "") for mark in ",;:")


def _first_number(token: str) -> float:
    return round(float(re.split(r"[,;:]", token)[0]), 3)


def same_multiplier(one, other) -> bool:
    """Whether two tokens say the same strengths: the same marks between the same
    numbers, so ``1.0`` and ``1`` are one strength and ``1;0.5`` is not ``1,0.5``."""
    first, second = clean_multiplier(one), clean_multiplier(other)
    if first is None or second is None:
        return False
    marks = lambda text: re.sub(r"[^,;:]", "", text)  # noqa: E731
    if marks(first) != marks(second):
        return False
    return all(math.isclose(float(a), float(b), abs_tol=1e-9)
               for a, b in zip(re.split(r"[,;:]", first), re.split(r"[,;:]", second)))


def _clean_loras(raw, schedules: bool = False) -> list:
    """The LoRAs a macro keeps. With ``schedules`` (a WanGP macro) a LoRA may carry its
    ``multiplier`` token (:func:`clean_multiplier`), its ``weight`` then the token's first
    number; one whose token cannot be read is left out, as one whose weight cannot be.
    Forge's LoRAs take one weight: Forge has no strength per step."""
    kept = []
    for item in list(raw or []):
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name or len(name) > MAX_LORA_NAME or "\n" in name or ">" in name or "<" in name:
            continue
        given = item.get("multiplier") if schedules else None
        multiplier = None
        if given is not None and str(given).strip():
            multiplier = clean_multiplier(given)
            if multiplier is None:
                continue
            weight = _first_number(multiplier)
        else:
            try:
                weight = round(float(item.get("weight", 1.0)), 3)
            except (TypeError, ValueError):
                continue
        if not -10.0 <= weight <= 10.0:
            continue
        entry = {"name": name, "weight": weight}
        if multiplier is not None:
            entry["multiplier"] = multiplier
        kept.append(entry)
    return kept


def wangp_loras(settings) -> list:
    """The LoRAs a WanGP snapshot's settings activate, ``[{"name", "multiplier"}]``,
    each token as WanGP reads it: comment lines (``#``) skipped, a ``|`` read as the
    space WanGP makes of it, a LoRA with no token at 1 -- the way the user's WanGP
    plugin reads the same string (its ``multiplier_codec``)."""
    settings = settings if isinstance(settings, dict) else {}
    names = settings.get("activated_loras")
    names = [str(item) for item in names if isinstance(item, str) and item] \
        if isinstance(names, (list, tuple)) else []
    lines = [line.strip() for line in str(settings.get("loras_multipliers") or "").replace("\r", "").split("\n")]
    tokens = " ".join(line for line in lines if line and not line.startswith("#")).replace("|", " ").split()
    return [{"name": name[:MAX_LORA_NAME], "multiplier": tokens[index] if index < len(tokens) else "1"}
            for index, name in enumerate(names)]


def _snapshot_settings(record: dict) -> dict:
    """The settings WanGP recorded for a WanGP macro's model when it was taken."""
    settings = record.get("settings") if isinstance(record.get("settings"), dict) else {}
    snapshot = settings.get("snapshot") if isinstance(settings.get("snapshot"), dict) else {}
    held = snapshot.get("settings")
    return held if isinstance(held, dict) else {}


LTX_STEPS = (8, 3)
"""The steps the two passes of LTX 2.3 and 2.5 Distilled run whatever the form's counter
says: the first, and the refinement after the upscale (Wan2GP's ltx2 pipelines)."""
H3_PHASE_2_STEPS = 3
LTX_MATCH = (6, 7, 8)
"""The first pass's steps whose noise levels the refinement runs again, one each."""


def lora_run(record: dict) -> dict | None:
    """What a WanGP macro's LoRA strengths are spread over, for its editor (docs/28 §109):
    ``phases`` it runs, ``steps`` of each, ``capacity`` -- the ``;`` parts WanGP takes, which
    for MiniMax H3 is two in either mode -- and ``match``, the steps of phase 1 that phase 2
    goes on from, empty where phase 2 goes on from its end. The user's WanGP plugin reads the
    same (its ``ui_payloads.phase_step_counts``). None for a Forge macro."""
    if record.get("target") != WANGP:
        return None
    settings = dict(_snapshot_settings(record))
    for row in record.get("sheet") or []:
        if row.get("key") in (record.get("saved") or {}):
            settings[row.get("name")] = record["saved"][row["key"]]

    def whole(value) -> int:
        try:
            return max(0, int(float(value)))
        except (TypeError, ValueError, OverflowError):
            return 0

    # Two Phases, "2~" (Two Phases with Tiling) and no word of it are two.
    phases = 1 if whole(settings.get("guidance_phases", 2)) == 1 else 2
    if record.get("family") in (LTX23, LTX25):
        steps, capacity, match = LTX_STEPS, phases, LTX_MATCH
    else:
        steps = (whole(settings.get("num_inference_steps")),
                 whole(settings.get("num_inference_steps2")) or H3_PHASE_2_STEPS)
        capacity, match = 2, ()
    return {"phases": phases, "capacity": capacity, "steps": list(steps[:phases]), "match": list(match)}


def _adopt_schedules(loras: list, settings: dict) -> list:
    """A WanGP macro saved before its LoRAs kept their tokens kept each one's first
    number alone, rounded, and ran with that flat strength. Where a LoRA's weight is
    still the first number of its snapshot's token, the token is its own again -- a
    schedule, or one strength with more places than a weight keeps; a weight changed
    since is the user's and stays."""
    tokens = {item["name"]: item["multiplier"] for item in wangp_loras(settings)}
    for entry in loras:
        token = tokens.get(entry["name"])
        if "multiplier" in entry or not token:
            continue
        if clean_multiplier(token) is not None and _first_number(token) == entry["weight"]:
            entry["multiplier"] = token
    return loras


def wangp_loras_to_send(record: dict) -> list | None:
    """What a WanGP macro's run hands Mini Paint NEO as its LoRAs: None while they are
    the snapshot's own -- the same names in the same order at the same strengths -- so
    WanGP runs the settings it recorded untouched, its ``loras_multipliers`` byte for
    byte; else every LoRA with its token. Until 2026-12-10 every run handed them over as
    flat weights, which turned a schedule into its first strength."""
    own = wangp_loras(_snapshot_settings(record))
    mine = record.get("loras") or []
    tokens = [entry.get("multiplier") or f"{entry['weight']:g}" for entry in mine]
    if len(own) == len(mine) and all(
            entry["name"] == held["name"] and same_multiplier(token, held["multiplier"])
            for entry, token, held in zip(mine, tokens, own)):
        return None
    return [{"name": entry["name"], "weight": entry["weight"], "multiplier": token}
            for entry, token in zip(mine, tokens)]


def _clean_literals(raw) -> dict | None:
    """A stored macro's own literals, or None for one that has none of its own."""
    if not isinstance(raw, dict):
        return None
    return {side: str(raw.get(side) or "").strip()[:MAX_LITERAL] for side in LITERAL_SIDES}


def literals_of(record: dict) -> dict | None:
    """What a run of ``record`` puts round its prompt, ``{"positive", "negative"}``: its own
    literals, or for a Forge macro made before it had any, what Txt2Img's Literal boxes held
    in its snapshot -- which its runs have handed the boxes all along (none on Img2Img,
    which has no such boxes). None for WanGP's."""
    if record.get("target") not in (TXT2IMG, IMG2IMG):
        return None
    own = _clean_literals(record.get("literals"))
    if own is not None:
        return own
    import mc_plus_forge

    return mc_plus_forge.literals_held((record.get("settings") or {}).get("frozen") or {})


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(float(value)) else None


def _clean_row(raw) -> dict | None:
    """One row of a macro's sheet, or None for one that is not."""
    if not isinstance(raw, dict):
        return None
    key = str(raw.get("key") or "")
    kind = raw.get("type")
    value = raw.get("value")
    if not KEY_RE.match(key) or kind not in ROW_TYPES:
        return None
    if isinstance(value, str):
        value = value[:2000]
    elif not isinstance(value, (bool, int, float)) or (not isinstance(value, bool) and _number(value) is None):
        return None
    row = {"key": key, "name": _clean_line(raw.get("name"), 80) or key, "value": value, "type": kind}
    for field in ("min", "max", "step"):
        number = _number(raw.get(field))
        if number is not None:
            row[field] = number
    if kind == "choice":
        choices = [item[:120] for item in list(raw.get("choices") or [])[:200] if isinstance(item, str) and item]
        if choices:
            row["choices"] = choices
        else:
            row["type"] = "text"
    at = raw.get("at")
    if isinstance(at, int) and not isinstance(at, bool) and 0 <= at < 100000:
        row["at"] = at
    if raw.get("option"):
        row["option"] = True
        default = raw.get("default")
        row["default"] = default if isinstance(default, (bool, int, float, str)) else None
    if raw.get("hint"):
        row["hint"] = _clean_line(raw.get("hint"), 60)
    # A setting a run hands Forge by its key, having no infotext name: an edit model's
    # reference setting (mc_plus_forge.reference_rows).
    setting = str(raw.get("setting") or "")
    if setting and KEY_RE.match(setting):
        row["setting"] = setting
    return row


def _clean_sheet(raw) -> list:
    rows, seen = [], set()
    for item in list(raw or [])[:MAX_ROWS] if isinstance(raw, list) else []:
        row = _clean_row(item)
        if row is not None and row["key"] not in seen:
            seen.add(row["key"])
            rows.append(row)
    return rows


def allowed_keys(record: dict) -> set:
    """The settings a call may change on ``record``: those ticked, its size only while one of
    its recommended sizes is ticked too -- with every size unticked, a call's size is the
    macro's, as with Size unticked. A WanGP macro whose sizes WanGP has not said keeps a
    call's size, so its card can say why it ran at its own (``mc_plus_size.UNKNOWN``)."""
    import mc_plus_size

    allowed = set(record.get("editable") or [])
    if "size" in allowed and not mc_plus_size.offered(record) and not (
            mc_plus_size.is_wangp(record) and mc_plus_size.resolutions_of(record) is None):
        allowed.discard("size")
    return allowed


def _clean_editable(raw, sheet: list) -> list:
    """The keys of ``sheet`` the model may change: rows that can change, in the sheet's order."""
    wanted = {str(item) for item in raw or [] if isinstance(item, str)} if isinstance(raw, (list, tuple)) else set()
    return [row["key"] for row in sheet if row["key"] in wanted and row["type"] != "fixed"]


def wangp_sheet(settings) -> list:
    """WanGP's settings for a macro as its Load Settings names them: a row a setting of
    plain value, by WanGP's own key (the dict WanGP writes into a video), the size as one
    row; the prompt, the LoRAs and what only says which model they are left out."""
    settings = settings if isinstance(settings, dict) else {}
    rows = []
    found = re.match(r"^\s*(\d{2,5})\s*[xX]\s*(\d{2,5})\s*$", str(settings.get("resolution") or ""))
    if found:
        rows.append({"key": "size", "name": "resolution", "value": f"{int(found.group(1))}x{int(found.group(2))}",
                     "type": "size"})
    for name, value in settings.items():
        if not isinstance(name, str) or name in WANGP_LEFT_OUT or value is None:
            continue
        key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
        if not KEY_RE.match(key) or key in ("name", "prompt", "picture", "first", "last", "size"):
            continue
        if isinstance(value, bool):
            kind = "bool"
        elif isinstance(value, int):
            kind = "int"
        elif isinstance(value, float):
            kind = "float"
        elif isinstance(value, str) and len(value) <= 2000 and "\n" not in value:
            kind = "text"
        else:
            continue
        row = {"key": key, "name": name[:80], "value": value, "type": kind}
        if name in WANGP_NAMES:
            row["hint"] = WANGP_NAMES[name]
        rows.append(row)
        if len(rows) >= MAX_ROWS:
            break
    return _clean_sheet(rows)


def _shown(value) -> str:
    return '"' + " ".join(str(value).split())[:40] + '"'


def read_value(row: dict, value):
    """``value``, as a call wrote it, read as ``row``'s kind of value; :class:`Refused`
    with a sentence for one that is not."""
    kind, key = row["type"], row["key"]
    if key == "seed" and kind in ("int", "float", "text"):
        return read_seed(value)
    if kind == "bool":
        if isinstance(value, bool):
            return value
        word = str(value).strip().lower()
        if word in ("true", "on", "yes", "1"):
            return True
        if word in ("false", "off", "no", "0"):
            return False
        raise Refused(f"{key} is on or off, not {_shown(value)}.")
    if kind in ("int", "float"):
        try:
            number = float(str(value).strip()) if not isinstance(value, (int, float)) else float(value)
        except (TypeError, ValueError):
            raise Refused(f"{key} is a number, not {_shown(value)}.")
        if not math.isfinite(number) or isinstance(value, bool):
            raise Refused(f"{key} is a number, not {_shown(value)}.")
        if kind == "int":
            if not number.is_integer():
                raise Refused(f"{key} is a whole number, not {_shown(value)}.")
            number = int(number)
        low, high = row.get("min"), row.get("max")
        if low is not None and number < low or high is not None and number > high:
            span = f"{low:g} to {high:g}" if low is not None and high is not None else (
                f"at least {low:g}" if low is not None else f"at most {high:g}")
            raise Refused(f"{key} {_shown(value)} is not {span}.")
        return number
    if kind == "choice":
        word = str(value).strip().lower()
        for choice in row.get("choices") or []:
            if choice.lower() == word:
                return choice
        raise Refused(f"{key} {_shown(value)} is not one of its choices.")
    if kind == "size":
        import mc_plus_size

        # The shape after the numbers, as the model was shown the sizes, is passed over.
        found = mc_plus_size.SIZE.match(str(value))
        if not found:
            raise Refused(f"size is two numbers, as 1024x768, not {_shown(value)}.")
        width, height = int(found.group(1)), int(found.group(2))
        if not (MIN_SIDE <= width <= MAX_SIDE and MIN_SIDE <= height <= MAX_SIDE):
            raise Refused(f"size {width}x{height} is not {MIN_SIDE} to {MAX_SIDE} a side.")
        return f"{width}x{height}"
    if kind == "text":
        return str(value)[:2000]
    raise Refused(f"{key} is the macro's own and does not change.")


def read_seed(value):
    """A call's ``seed``: a whole number from -1 (a new one) up, or the words ``same``
    (this macro's last seed in the conversation), ``new``, and ``@image.N`` or ``@video.N``
    (the seed that picture or video was made with), which the run works out
    (``mc_plus_jobs._seed_for``)."""
    word = " ".join(str(value).split()).lower()
    if word in ("same", "new", "random"):
        return word if word != "random" else "new"
    if re.match(r"^@(?:image|video)\.\d{1,6}$", word):
        return word
    try:
        number = float(word)
    except ValueError:
        raise Refused(f'seed is a number, "same", "new", @image.N or @video.N, not {_shown(value)}.')
    if not math.isfinite(number) or not number.is_integer() or not -1 <= number <= SEED_ROW_TOP:
        raise Refused(f"seed {_shown(value)} is not a whole number from -1 to {SEED_ROW_TOP}.")
    return int(number)


def changes(record: dict, raw) -> tuple:
    """The settings a call changes, read against ``record``'s sheet: ``(kept, notes)``.

    A setting the macro does not let the model change, and a value that is not one of
    the setting's, are left as the macro has them, each with a sentence for its card; a
    word that names no setting of the macro's is no setting the call can mean, and is
    passed over (a model writes ``type="image"`` as readily as ``steps="40"``)."""
    rows = {row["key"]: row for row in record.get("sheet") or []}
    allowed = allowed_keys(record)
    kept, notes = {}, []
    if not isinstance(raw, dict):
        return kept, notes
    for given, value in list(raw.items())[:24]:
        key = str(given or "").strip().lower().replace("-", "_")
        row = rows.get(key)
        if row is None:
            continue
        if key not in allowed:  # a fixed row never is (:func:`_clean_editable`)
            notes.append(f"@{record['name']} does not let the model change {key}: it ran as the macro has it.")
            continue
        try:
            kept[key] = read_value(row, value)
        except Refused as said:
            notes.append(f"{said} It ran as the macro has it.")
    return kept, notes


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
    if kind not in kinds_for(target, bool(raw.get("stitch")), kind == REF,
                             reads_reference(target, raw.get("settings"))):
        return None
    if kind == REF and family != MOSS:
        return None
    prompt = raw.get("prompt") if isinstance(raw.get("prompt"), dict) else {}
    mode = prompt.get("mode") if prompt.get("mode") in PROMPT_MODES else MODEL_WRITES
    text = str(prompt.get("text") or "")[:MAX_FIXED]
    if mode == FIXED and not text.strip():
        mode = MODEL_WRITES
    settings = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
    sheet = _clean_sheet(raw.get("sheet"))
    identifier = str(raw.get("id") or "")
    if not re.match(r"^m[0-9a-f]{12}$", identifier):
        identifier = "m" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    kept = {"mode": mode, "text": text}
    # The prompt a picture or a video was made with, for a macro ``.new`` saved of one
    # (mc_plus_new): a call with no prompt makes another as it was made.
    own = str(prompt.get("own") or "").strip()[:MAX_FIXED]
    if own:
        kept["own"] = own
    found = {
        "id": identifier,
        "name": name,
        "label": _clean_line(raw.get("label"), MAX_LABEL),
        "kind": kind,
        "family": family,
        "target": target,
        "stitch": bool(raw.get("stitch")) and target == TXT2IMG,
        "guide": str(raw.get("guide") or "")[:MAX_GUIDE],
        "prompt": kept,
        "size": _clean_size(raw.get("size")),
        "loras": _adopt_schedules(_clean_loras(raw.get("loras"), schedules=True),
                                  _snapshot_settings({"settings": settings}))
        if target == WANGP else _clean_loras(raw.get("loras")),
        "settings": settings,
        "sheet": sheet,
        "editable": _clean_editable(raw.get("editable"), sheet),
        "literals": _clean_literals(raw.get("literals")) if target != WANGP else None,
        # The recommended sizes the user unticked, and WanGP's own list of the sizes its
        # model takes (Mini Paint NEO's bridge 1.24.0): mc_plus_size.
        "sizes_off": _clean_sizes_off(raw.get("sizes_off")),
        "resolutions": _clean_resolutions(raw.get("resolutions")) if target == WANGP else None,
        # What @NAME.update saved of a run's settings: the macro's own now.
        "saved": _clean_saved(raw.get("saved"), sheet),
        "created": float(raw.get("created") or 0.0),
        "updated": float(raw.get("updated") or 0.0),
    }
    # A Txt2Img macro ``.new`` saved of a picture's settings may be given a picture, which
    # ImageStitch takes as a reference, as the picture's own macro could (mc_plus_jobs).
    if raw.get("optional_picture") and target == TXT2IMG:
        found["optional_picture"] = True
    return found


def _clean_sizes_off(raw) -> list:
    import mc_plus_size

    return mc_plus_size.clean_sizes_off(raw)


MAX_PRESETS = 80


def _clean_resolutions(raw) -> dict | None:
    """WanGP's list of the sizes a model takes, as Mini Paint NEO's bridge 1.24.0 says it
    (``{block, locked, max_width, max_height, min_pixels, budget, presets}``), kept as it
    was said; None for none."""
    import mc_plus_size

    if not isinstance(raw, dict):
        return None
    presets = []
    for width, height, label, recommended in mc_plus_size.presets_of(raw)[:MAX_PRESETS]:
        if not (MIN_SIDE <= width <= 8192 and MIN_SIDE <= height <= 8192):
            continue
        presets.append({"value": mc_plus_size.text(width, height), "label": _clean_line(label, 40),
                        "recommended": recommended})
    if not presets:
        return None

    def whole(value, default=None):
        return int(value) if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else default

    return {"block": whole(raw.get("block"), 16) or 16, "locked": raw.get("locked") is True,
            "max_width": whole(raw.get("max_width")), "max_height": whole(raw.get("max_height")),
            "min_pixels": whole(raw.get("min_pixels"), 0), "budget": whole(raw.get("budget"), 0),
            "presets": presets}


def _clean_saved(raw, sheet: list) -> dict:
    """What ``@NAME.update`` saved of a run's settings: a value for each of ``sheet``'s
    rows that can change, read as its kind; the size is the macro's own ``size``."""
    if not isinstance(raw, dict):
        return {}
    rows = {row["key"]: row for row in sheet}
    kept = {}
    for key, value in list(raw.items())[:MAX_SAVED]:
        row = rows.get(str(key))
        if row is None or row["type"] in ("fixed", "size"):
            continue
        try:
            kept[row["key"]] = read_value(row, value)
        except Refused:
            continue
    if isinstance(kept.get("seed"), str):
        # Saved as the number it ran with, never as a word.
        kept.pop("seed")
    return kept


def seed_of(record: dict) -> int | None:
    """The seed a macro fixes, or None for a new one each run: the one ``@NAME.update``
    saved (-1 there: a new one), else a WanGP macro's own, its snapshot's (as WanGP ran
    them before Conversation+ chose seeds). A Forge macro's snapshot holds Forge's Seed box
    too, which no run has used: Forge's macros have drawn a new seed each run since the
    first build. A macro of an object's settings (``@object.info``) draws a new one each
    run, a video's as a picture's -- the user's word: "My goal is not to recreate the exact
    image or video, but to get something like it if i want" -- the model told the seed it
    was made with only by a message that asks about it (``mc_plus.settings_lines``), and
    ``seed="@image.N"`` of it fixing that seed."""
    saved = (record.get("saved") or {}).get("seed")
    if isinstance(saved, int) and not isinstance(saved, bool):
        return saved if saved >= 0 else None
    if record.get("target") != WANGP or record.get("temporary"):
        return None
    for row in record.get("sheet") or []:
        if row.get("key") == "seed":
            value = row.get("value")
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                return value
    return None


# ----------------------------------------------------------------------- reading --


def made_with(record: dict) -> str:
    """The prompt the macro's snapshot was taken with (2026-12-13: "i would like the prompt
    that that macro was created with to be in the macro. The LLM should be able to see it when
    i ask it to look at it or edit, but otherwise, it should not"): what WanGP's form or the
    tab's Prompt box held, read from the snapshot the macro keeps, so a macro saved before
    has it too, and a snapshot taken again is the new one's. Nothing a run writes changes it:
    ``@NAME.update`` saves beside the snapshot. Without its LoRA tags on Forge, which the macro
    keeps apart; ``""`` for none, or for a snapshot that cannot be read. Never raises."""
    prompt = record.get("prompt") if isinstance(record.get("prompt"), dict) else {}
    own = prompt.get("own")
    if isinstance(own, str) and own.strip():
        # A macro of a picture's or a video's own settings, or one saved from it (.new):
        # the prompt that picture was made with.
        return own.strip()[:MAX_FIXED]
    settings = record.get("settings") if isinstance(record.get("settings"), dict) else {}
    try:
        if record.get("target") == WANGP:
            snapshot = settings.get("snapshot") if isinstance(settings.get("snapshot"), dict) else {}
            held = snapshot.get("settings") if isinstance(snapshot.get("settings"), dict) else {}
            text = held.get("prompt")
            return text.strip()[:MAX_FIXED] if isinstance(text, str) else ""
        import mc_plus_forge

        return mc_plus_forge.prompt_held(settings.get("frozen"),
                                         str(settings.get("tab") or record.get("target") or ""))[:MAX_FIXED]
    except Exception:
        logger.debug("Model Chain: could not read the prompt a macro was made with", exc_info=True)
        return ""


def public(record: dict) -> dict:
    """A macro as a page may see it: everything but its hidden settings, and the prompt it
    was made with, which its editor shows (:func:`made_with`)."""
    shown = {key: copy.deepcopy(value) for key, value in record.items() if key != "settings"}
    shown["made_with"] = made_with(record)
    shown["kind_label"] = kind_label(record["kind"], bool(record.get("stitch")))
    # Set up with ImageStitch: said beside its kind, with the model's own reference
    # setting it keeps (mc_plus_forge.reference_rows), in every list of macros.
    shown["via"] = "ImageStitch" if record.get("stitch") else ""
    shown["reference"] = reference_of(record)
    shown["family_label"] = FAMILIES.get(record["family"], "")
    shown["target_label"] = TARGET_LABELS.get(record["target"], "")
    shown["needs_picture"] = needs_picture(record)
    shown["picture_limit"] = picture_limit(record) if takes_pictures(record) else 0
    shown["makes_video"] = record["kind"] in MAKES_VIDEO
    shown["kinds"] = list(kinds_for(record["target"], record["stitch"], record["kind"] == REF,
                                    reads_reference(record["target"], record.get("settings"))))
    # Its note, as the model's list of macros has it, and what its editor builds the note
    # from as you change it (mc_plus.macro_note).
    import mc_plus

    shown["note"] = mc_plus.macro_note(record)
    shown["note_words"] = note_words(record)
    # What its runs put round the prompt: its own literals, or an older macro's boxes.
    shown["literals"] = literals_of(record)
    # What Use system default and Use my default put in its box, for each kind it may be
    # changed to; nothing of them is written into the macro unless asked.
    import mc_plus_guides

    held = mc_plus_guides.defaults_for(record["family"], shown["kinds"], bool(record.get("stitch")))
    shown["default_guides"] = held["system"]
    shown["your_guides"] = held["yours"]
    # Its sizes: what its generator allows, and the recommended ones the model picks from
    # (mc_plus_size), each with its tick.
    import mc_plus_size

    shown["size_table"] = mc_plus_size.table(record)
    shown["allowed_sizes"] = mc_plus_size.allowed_words(record)
    shown["size_limits"] = mc_plus_size.limits(record) if record["target"] != WANGP else None
    # What a WanGP macro's LoRA strengths are spread over, for their editor.
    shown["lora_run"] = lora_run(record)
    # The sheet as it runs: a value @NAME.update saved shown in its row, marked.
    saved = record.get("saved") or {}
    for row in shown.get("sheet") or []:
        if row.get("key") in saved:
            row["value"] = saved[row["key"]]
            row["saved"] = True
    return shown


def reference_of(record: dict) -> str:
    """The edit model's reference setting an edit macro keeps, as the screen says it:
    MOSS-Image's Reference Method by its value ("Reference: Moss-Image-Edit"), Krea 2's
    Enable Reference as on or off. Forge reads ImageStitch's picture, and on Img2Img makes
    its input the edit's reference rather than a picture to denoise ("enable Edit ; disable
    img2img", the Settings page says), only by it. ``""`` for none kept, and for a new
    image's macro, whose run reads no picture (its sheet lists the setting all the same)."""
    if not record.get("stitch") and record.get("target") != IMG2IMG:
        return ""
    for row in record.get("sheet") or []:
        setting = str(row.get("setting") or "") if isinstance(row, dict) else ""
        if not setting.endswith("_do_reference"):
            continue
        value = row.get("value")
        if isinstance(value, bool):
            return "Reference on" if value else "Reference off"
        return "Reference: " + str(value)[:40]
    return ""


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
    if wanted in ("upscale", "edit", "mask", "concatenate"):
        # Conversation+'s own tool, called as a macro is and in no list (mc_plus_tools).
        import mc_plus_tools

        return mc_plus_tools.record(wanted)
    if wanted.startswith("o"):
        # A thread's macro of an object, by its id: what a job keeps (mc_plus_objects).
        try:
            import mc_plus_objects

            return mc_plus_objects.temporary_by_id(wanted)
        except Exception:
            return None
    return None


def temporary(*, target: str, family: str, kind: str, name: str, settings: dict,
              label: str = "", size: dict | None = None, loras: list | None = None,
              sheet: list | None = None, literals: dict | None = None,
              optional_picture: bool = False, source: str = "", stitch: bool = False,
              resolutions: dict | None = None, own_prompt: str = "") -> dict:
    """A macro for one thread alone, made of a picture's or a video's own settings by
    ``@object.info`` (:mod:`mc_plus_objects`): checked as a saved one is, never in the
    user's list of macros, the model writing its prompt, its size and its seed the only
    settings it may change, as on every macro (:data:`DEFAULT_TICKS`).
    ``optional_picture``: a Txt2Img one may be given a picture, which ImageStitch takes as
    a reference; ``source``: the object's name, for what is said of it; ``own_prompt``:
    the prompt the picture or video was made with, which a call with no prompt runs
    (``mc_plus_jobs.create``), kept as the prompt's ``own``."""
    if target not in TARGETS or family not in FAMILIES:
        raise Refused("That picture's or video's settings are of no macro this extension makes.")
    if kind not in kinds_for(target, stitch, kind == REF, reads_reference(target, settings)):
        raise Refused("A snapshot of that tab cannot make that kind of thing.")
    if not isinstance(settings, dict) or not settings:
        raise Refused("The settings hold nothing to run.")
    now = time.time()
    record = {
        "id": "o" + secrets.token_hex(6),
        "name": str(name)[:120],
        "label": "",
        "kind": kind,
        "family": family,
        "target": target,
        "stitch": bool(stitch) and target == TXT2IMG,
        "guide": starting_guide(family, kind, stitch),
        "prompt": {"mode": MODEL_WRITES, "text": ""},
        "size": None,
        "loras": [],
        "settings": settings,
        "sheet": _clean_sheet(sheet),
        "editable": default_ticks(sheet or []),
        "literals": None,
        "sizes_off": [],
        "resolutions": _clean_resolutions(resolutions) if target == WANGP else None,
        "saved": {},
        "created": now,
        "updated": now,
        "temporary": True,
        "optional_picture": bool(optional_picture) and target == TXT2IMG,
        "source": str(source)[:400],
    }
    own = str(own_prompt or "").strip()[:MAX_FIXED]
    if own:
        record["prompt"]["own"] = own
    changes = {"label": label}
    if _clean_size(size) is not None:
        changes["size"] = size
    if loras is not None:
        changes["loras"] = list(loras)
    if literals is not None:
        changes["literals"] = literals
    return _edited(record, {key: value for key, value in changes.items() if value is not None})


def fingerprint() -> str:
    """What the model's list of macros is drawn from: changes only when a macro's
    name, kind, label, prompt mode or the settings the model may change do, so its
    system prompt -- and its cache -- stays the same while only a guide or a size is
    edited."""
    shown = [(record["name"], record["kind"], record["label"], record["prompt"]["mode"],
              record["family"], record["editable"]) for record in catalog()]
    return hashlib.sha256(json.dumps(shown).encode("utf-8")).hexdigest()[:16]


def suggest_name(family: str, kind: str) -> str:
    """A free name for a new macro of ``family`` and ``kind``."""
    base = {MOSS: "moss", KREA2: "krea", SDXL: "sdxl", KLEIN: "klein", QWEN21: "qwen", MINIMAX_H3: "minimax",
            LTX23: "ltx23", LTX25: "ltx25"}.get(family, "macro")
    base += "." + {IMAGE: "image", EDIT: "edit", REF: "ref", VIDEO: "video", FRAME_VIDEO: "animate",
                   REF_VIDEO: "ref"}.get(kind, "make")
    taken = {record["name"] for record in catalog()}
    if base not in taken:
        return base
    for number in range(2, 1000):
        candidate = f"{base}{number}"
        if candidate not in taken:
            return candidate
    return base + "." + secrets.token_hex(2)


# ----------------------------------------------------------------------- writing --


def _check_name(name: str, macros: list, own_id: str = "", replace: bool = False) -> str:
    """``name`` as a macro's, or :class:`Refused`; :class:`Taken` for one another macro has,
    unless that one is to be replaced."""
    cleaned = str(name or "").strip().lstrip("@").lower()
    if not NAME_RE.match(cleaned):
        raise Refused("A macro's name is lower-case letters, digits, dots, dashes and "
                      "underscores, up to 48, starting with a letter or a digit.")
    if cleaned.split(".", 1)[0] in RESERVED:
        raise Refused(f"@{cleaned.split('.', 1)[0]} names the conversation's pictures and "
                      "videos; choose another name.")
    if not replace and _named(cleaned, macros, own_id) is not None:
        raise Taken(f"There is already a macro called @{cleaned}.")
    return cleaned


def _named(name: str, macros: list, own_id: str = "") -> dict | None:
    """The macro of ``macros`` called ``name`` that is not ``own_id``'s, or None."""
    for record in macros:
        if record["name"] == name and record["id"] != own_id:
            return record
    return None


def _same_kind_of_run(one: dict, other: dict) -> bool:
    return one.get("target") == other.get("target") and one.get("family") == other.get("family")


def _put(data: dict, record: dict, old: dict | None) -> None:
    """``record`` among the macros, in the place of ``old`` when it replaces one. Of the
    same model on the same tab it is that macro from then on, its id and all: the cards of
    its runs, a thread's fixed seed and the LoRAs chosen for it there stay its own, as they
    do through an edit. Of another, it is a new macro, and the old one is gone."""
    if old is None:
        data["macros"].append(record)
        return
    if _same_kind_of_run(record, old):
        record["id"], record["created"] = old["id"], old["created"]
    data["macros"] = [record if one["id"] == old["id"] else one for one in data["macros"]]


def _edited(record: dict, changes: dict) -> dict:
    """``record`` with the editable fields of ``changes`` put in, checked."""
    changed = copy.deepcopy(record)
    if "label" in changes:
        changed["label"] = _clean_line(changes.get("label"), MAX_LABEL)
    if "guide" in changes:
        changed["guide"] = str(changes.get("guide") or "")[:MAX_GUIDE]
    if "kind" in changes:
        kind = changes.get("kind")
        if kind not in kinds_for(changed["target"], changed["stitch"], changed["kind"] == REF,
                                 reads_reference(changed["target"], changed.get("settings"))):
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
        own = changed["prompt"].get("own")
        changed["prompt"] = {"mode": mode, "text": text}
        if own:
            # A picture's own prompt is no field of the editor's: an edit keeps it.
            changed["prompt"]["own"] = own
    if "resolutions" in changes and changed["target"] == WANGP:
        changed["resolutions"] = _clean_resolutions(changes.get("resolutions"))
    if "size" in changes:
        if changes.get("size") is None:
            changed["size"] = None
        else:
            size = _clean_size(changes.get("size"))
            if size is None:
                raise Refused(f"A size is two whole numbers from {MIN_SIDE} to {MAX_SIDE}.")
            if size["mode"] == SIZE_PICTURE and changed["kind"] not in NEEDS_PICTURE:
                raise Refused("Only a macro given a picture can take its shape from it.")
            # A size it has already is kept: one saved before its generator's sizes were
            # asked, or under another Resolution Step, still runs as it did.
            if size != record.get("size"):
                _allowed_size(changed, size)
            changed["size"] = size
    if "sizes_off" in changes:
        if not isinstance(changes.get("sizes_off"), list):
            raise Refused("The sizes the model may not choose are a list.")
        changed["sizes_off"] = _clean_sizes_off(changes.get("sizes_off"))
    if "saved" in changes:
        if not isinstance(changes.get("saved"), dict):
            raise Refused("A macro's saved settings are a setting and its value each.")
        changed["saved"] = _clean_saved(changes.get("saved"), changed["sheet"])
    if "editable" in changes:
        raw = changes.get("editable")
        if not isinstance(raw, list):
            raise Refused("The settings the model may change are a list.")
        changed["editable"] = _clean_editable(raw, changed["sheet"])
    if "loras" in changes:
        raw = changes.get("loras")
        if not isinstance(raw, list):
            raise Refused("LoRAs are a list.")
        schedules = changed["target"] == WANGP
        kept = _clean_loras(raw, schedules=schedules)
        # As many LoRAs as the user sets (2026-12-18: "macro should support whatever i
        # set. No limit!"): 12 until then.
        if len(kept) != len(raw):
            raise Refused("Each LoRA needs a name and a strength from -10 to 10 -- one number, "
                          "or a schedule: 1;0.5 a strength per phase, 1,0.8,0.6 per step."
                          if schedules else "Each LoRA needs a name and a strength from -10 to 10.")
        # A weight with no token -- an older page's, a snapshot from before tokens -- is
        # its snapshot's schedule where it is that schedule's first number, as a read
        # takes it (_normalized), so what is saved is what is read back.
        changed["loras"] = _adopt_schedules(kept, _snapshot_settings(changed)) \
            if schedules else kept
    if "literals" in changes:
        changed["literals"] = _edited_literals(changed, changes.get("literals"))
    return changed


def _allowed_size(record: dict, size: dict) -> None:
    """Refuses a fixed size the macro's generator would not take (2026-12-12: "the allowed
    settings are only those i could have set myself in forge neo, and same with video"):
    with the nearest it would. A size taken from its picture is an area, put on the grid
    each run; a WanGP macro whose sizes WanGP has not said, or the size its own snapshot
    ran at, is taken as it is."""
    import mc_plus_size

    if size["mode"] == SIZE_PICTURE:
        return
    own = None
    for row in record.get("sheet") or []:
        if row.get("key") == "size":
            own = mc_plus_size.parse(row.get("value"))
    if own == (size["width"], size["height"]):
        return
    try:
        width, height, _ = mc_plus_size.fit(record, size["width"], size["height"])
    except mc_plus_size.Unknown:
        return
    if (width, height) != (size["width"], size["height"]):
        where = "WanGP offers for this model" if record["target"] == WANGP else "Forge's sliders take"
        raise Refused(f"{size['width']}x{size['height']} is not a size {where}: the nearest is "
                      f"{width}x{height}.")


def _edited_literals(record: dict, raw) -> dict | None:
    """A macro's literals as changed by ``raw``: a side not given keeps what the macro puts
    round its prompt now. Forge's alone: a WanGP macro's prompt goes to WanGP as it is."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise Refused("A macro's literals are a Positive Literal and a Negative Literal.")
    now = literals_of(record)
    if now is None:
        if any(str(raw.get(side) or "").strip() for side in LITERAL_SIDES):
            raise Refused("Literals are for Forge's macros: WanGP is given its prompt as it is.")
        return None
    kept = {}
    for side in LITERAL_SIDES:
        text = raw.get(side, now[side])
        if text is not None and not isinstance(text, str):
            raise Refused("A literal is words.")
        text = str(text or "").strip()
        if len(text) > MAX_LITERAL:
            raise Refused(f"A literal is at most {MAX_LITERAL:,} characters.")
        kept[side] = text
    return kept


def create(*, target: str, family: str, kind: str, name: str, settings: dict, label: str = "",
           guide: str | None = None, prompt: dict | None = None, size: dict | None = None,
           loras: list | None = None, stitch: bool = False, sheet: list | None = None,
           editable: list | None = None, literals: dict | None = None,
           resolutions: dict | None = None, sizes_off: list | None = None,
           replace: bool = False) -> dict:
    """Save a new macro from a snapshot. Raises :class:`Refused` with a sentence, and
    :class:`Taken` where another macro has its name -- which ``replace`` puts it in the place
    of (:func:`_put`), keeping that one's About where none is given, and its how-to-prompt
    where none is and both make the same kind of thing with the same model.
    ``editable`` None lets the model change its size and its seed alone
    (:data:`DEFAULT_TICKS`): a new macro runs at its own settings otherwise, until the user
    ticks one. ``literals``: a Forge macro's own Positive and Negative Literal; None leaves
    its runs to what Txt2Img's Literal boxes held in the snapshot. ``resolutions``: WanGP's
    list of the sizes a WanGP macro's model takes (Mini Paint NEO's bridge 1.24.0)."""
    if target not in TARGETS:
        raise Refused("A macro is made on Txt2Img, Img2Img or WanGP.")
    if family not in FAMILIES:
        raise Refused("Macros are made for MOSS-Image, Krea 2, SDXL, Flux.2 Klein 9B, Qwen-Image 2.1, "
                      "MiniMax H3, LTX 2.3 or LTX 2.5.")
    if family in FORGE_FAMILIES and target == WANGP or family in WANGP_FAMILIES and target != WANGP:
        raise Refused("That model does not run there.")
    stitch = bool(stitch) and target == TXT2IMG
    if (kind not in kinds_for(target, stitch, kind == REF, reads_reference(target, settings))
            or kind == REF and family != MOSS):
        raise Refused("A snapshot of that tab cannot make that kind of thing.")
    if not isinstance(settings, dict) or not settings:
        raise Refused("The snapshot holds no settings. Take it again.")
    now = time.time()
    with _lock:
        data = _read()
        if data.get("unreadable"):
            raise Refused("The macros file could not be read, so nothing was saved over it.")
        name = _check_name(name, data["macros"], replace=replace)
        old = _named(name, data["macros"])
        if old is None and len(data["macros"]) >= MAX_MACROS:
            raise Refused(f"There are {MAX_MACROS} macros already. Delete one first.")
        if old is not None:
            label = label or old["label"]
            if guide is None and _same_kind_of_run(old, {"target": target, "family": family}) \
                    and old["kind"] == kind and bool(old["stitch"]) == stitch:
                guide = old["guide"]
        record = {
            "id": "m" + secrets.token_hex(6),
            "name": name,
            "label": "",
            "kind": kind,
            "family": family,
            "target": target,
            "stitch": stitch,
            "guide": starting_guide(family, kind, stitch),
            "prompt": {"mode": MODEL_WRITES, "text": ""},
            "size": None,
            "loras": [],
            "settings": settings,
            "sheet": _clean_sheet(sheet),
            "editable": [],
            "literals": None,
            "sizes_off": [],
            "resolutions": _clean_resolutions(resolutions) if target == WANGP else None,
            "saved": {},
            "created": now,
            "updated": now,
        }
        record["editable"] = (default_ticks(record["sheet"]) if editable is None
                              else _clean_editable(editable, record["sheet"]))
        changes = {"label": label}
        if guide is not None:
            changes["guide"] = guide
        if prompt is not None:
            changes["prompt"] = prompt
        if size is not None:
            changes["size"] = size
        if loras is not None:
            changes["loras"] = loras
        if literals is not None:
            changes["literals"] = literals
        if sizes_off is not None:
            changes["sizes_off"] = sizes_off
        record = _edited(record, changes)
        _put(data, record, old)
        _write(data)
    logger.info("Model Chain: Conversation+ macro @%s %s (%s, %s)", record["name"],
                "replaced" if old else "saved", FAMILIES[family], KIND_LABELS[kind].lower())
    return record


COPIED = ("label", "kind", "family", "target", "stitch", "guide", "prompt", "size", "loras",
          "settings", "sheet", "editable", "literals", "sizes_off", "resolutions", "saved",
          "optional_picture")
"""What a macro saved as a new one (:func:`copy_as`) takes of the one it is saved from."""


def copy_as(record: dict, name: str = "", changes: dict | None = None, replace: bool = False) -> dict:
    """A new macro of yours, made of ``record`` -- a macro of yours, or a thread's macro of a
    picture's or a video's settings -- under ``name`` (chosen as Snapshot as macro chooses
    one when it is empty), with ``changes`` put in as an edit puts them: what ``.new`` saves
    (:mod:`mc_plus_new`). Everything else is the one it is saved from, a picture's own prompt
    included, which is left as it was. Raises :class:`Refused` with a sentence, and
    :class:`Taken` where another macro has the name, which ``replace`` puts it in the place
    of (:func:`_put`)."""
    if (not isinstance(record, dict) or record.get("target") not in TARGETS
            or record.get("family") not in FAMILIES):
        raise Refused("That macro cannot be saved as a new one.")
    with _lock:
        data = _read()
        if data.get("unreadable"):
            raise Refused("The macros file could not be read, so nothing was saved over it.")
        name = _check_name(name or suggest_name(record["family"], record["kind"]), data["macros"],
                           replace=replace)
        old = _named(name, data["macros"])
        if old is None and len(data["macros"]) >= MAX_MACROS:
            raise Refused(f"There are {MAX_MACROS} macros already. Delete one first.")
        now = time.time()
        fresh = {field: copy.deepcopy(record.get(field)) for field in COPIED}
        fresh["id"] = "m" + secrets.token_hex(6)
        fresh["name"] = name
        fresh["created"] = now
        fresh["updated"] = now
        fresh["label"] = _clean_line(fresh.get("label"), MAX_LABEL)
        if not isinstance(fresh.get("prompt"), dict):
            fresh["prompt"] = {"mode": MODEL_WRITES, "text": ""}
        fresh["saved"] = fresh.get("saved") if isinstance(fresh.get("saved"), dict) else {}
        fresh["sizes_off"] = fresh.get("sizes_off") if isinstance(fresh.get("sizes_off"), list) else []
        fresh = _edited(fresh, dict(changes or {}))
        stored = _normalized(fresh)
        if stored is None:
            raise Refused("That macro cannot be saved as a new one.")
        _put(data, stored, old)
        _write(data)
    logger.info("Model Chain: Conversation+ macro @%s %s (%s, %s)", stored["name"],
                "replaced" if old else "saved", FAMILIES[stored["family"]], KIND_LABELS[stored["kind"]].lower())
    return stored


def update(macro_id: str, changes: dict, replace: bool = False) -> dict:
    """Change a macro's editable fields: its name, label, guide, kind (where it may
    be another), prompt, size, LoRAs, a Forge macro's literals and the settings the model
    may change. Its settings are the snapshot's: :func:`retake` takes them again. Another
    macro's name is :class:`Taken`; with ``replace`` that one is deleted and this one has
    its name."""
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
                changed["name"] = _check_name(changes.get("name"), data["macros"], record["id"], replace)
            changed["updated"] = time.time()
            data["macros"][at] = changed
            old = _named(changed["name"], data["macros"], record["id"])
            if old is not None:
                data["macros"] = [one for one in data["macros"] if one["id"] != old["id"]]
            _write(data)
            if old is not None:
                logger.info("Model Chain: Conversation+ macro @%s replaced by another renamed to it",
                            old["name"])
            return changed
    raise Refused("That macro is gone.")


def retake(macro_id: str, *, target: str, family: str, settings: dict, sheet: list,
           stitch: bool = False, resolutions: dict | None = None, ref: bool = False) -> dict:
    """Put a new snapshot's settings in a macro, keeping everything else of it: its name,
    guide, prompt, size, LoRAs, literals, the sizes unticked, and the settings the model may
    change that the new sheet still has. What ``@NAME.update`` saved of a run's settings
    goes: the tab's settings now are the macro's. A WanGP macro takes WanGP's list of its
    model's sizes again (``resolutions``). The snapshot must be of the macro's tab and
    model family."""
    if not isinstance(settings, dict) or not settings:
        raise Refused("The snapshot holds no settings. Take it again.")
    with _lock:
        data = _read()
        if data.get("unreadable"):
            raise Refused("The macros file could not be read, so nothing was saved over it.")
        for at, record in enumerate(data["macros"]):
            if record["id"] != macro_id:
                continue
            if target != record["target"]:
                raise Refused(f"@{record['name']} runs on {TARGET_LABELS[record['target']]}; take its "
                              f"snapshot there.")
            if family != record["family"]:
                raise Refused(f"@{record['name']} is a {FAMILIES[record['family']]} macro, and the "
                              f"snapshot is of {FAMILIES.get(family, 'another model')}. Load "
                              f"{FAMILIES[record['family']]} and take it again.")
            stitch = bool(stitch) and target == TXT2IMG
            if (record["kind"] == REF) != bool(ref):
                raise Refused(f"@{record['name']} makes {KIND_LABELS[record['kind']]}, and with MOSS Ref "
                              f"Fast {'on' if ref else 'off'} the tab makes something else. Turn it "
                              f"{'off' if ref else 'on'}, or save the snapshot as a new macro.")
            if record["kind"] == REF_VIDEO and not reads_reference(target, settings):
                raise Refused(f"@{record['name']} works from a reference picture, which only MiniMax H3's "
                              "Ref2VA model takes. Load Ref2VA in WanGP and take it again, or save "
                              "the snapshot as a new macro.")
            if record["kind"] not in kinds_for(target, stitch, ref, reads_reference(target, settings)):
                raise Refused(f"@{record['name']} makes {KIND_LABELS[record['kind']].lower()}, and with "
                              f"ImageStitch {'on' if stitch else 'off'} the tab makes something else. "
                              "Set ImageStitch as the macro had it, or save the snapshot as a new macro.")
            changed = copy.deepcopy(record)
            changed["settings"] = settings
            changed["sheet"] = _clean_sheet(sheet)
            changed["editable"] = _clean_editable(record["editable"], changed["sheet"])
            changed["saved"] = {}
            if target == WANGP:
                changed["resolutions"] = _clean_resolutions(resolutions)
            changed["updated"] = time.time()
            data["macros"][at] = changed
            _write(data)
            logger.info("Model Chain: Conversation+ macro @%s's snapshot taken again", changed["name"])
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
