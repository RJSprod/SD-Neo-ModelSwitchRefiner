"""Conversation+'s how-to-prompt defaults: the system's, and the user's own over them.

Asked for (2026-12-15): "there should be a system default "how to prompt" for each macro
variant. Krea 2 edit should be different than Krea 2 text to image ... on top of that, i
should be able to set a default that overrides that. It is separate, and if i dont like
the default override, i should be able to set it to the system default ... i just the
ability for new macro to inherit my customized one ... should still be able to make a
custom "how to prompt" specifically for a macro that is not seen or inheritted by other
macro." And: "After a macro is created, its content should only be explicitly updated ...
regardless how i update the "how to prompt" they inherited at creation"; a reference to
image and an image edit are separate.

Three layers, nearest first. A macro's own guide is a copy it took when it was made and
keeps until it is edited; nothing here ever writes it. Your default, one per model and
variant, kept in ``plus-guide-defaults.json`` beside the macros, is what a new macro of
that model and variant starts with. The system default (:data:`SYSTEM_GUIDES`) is what it
starts with when you have none, and is never changed or removed. docs/28 §69 is the
record.

A variant is a kind, with an edit made through Txt2Img's ImageStitch -- a reference to
image -- its own (:func:`variant`).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "plus-guide-defaults.json"
SCHEMA = 1
MAX_GUIDE = 6000
"""As long as a macro's own guide may be (``mc_plus_macros.MAX_GUIDE``)."""

IMAGE = "image"
EDIT = "edit"
REFERENCE = "reference"
VIDEO = "video"
FRAME_VIDEO = "frame_video"
REF = "ref"
"""MOSS Ref Fast's (``mc_plus_macros.REF``): the character comes from the picture."""
REF_VIDEO = "ref_video"
VARIANTS = (IMAGE, EDIT, REFERENCE, REF, VIDEO, FRAME_VIDEO, REF_VIDEO)

_PICTURES_IN_ORDER = ("Given several pictures, call them picture 1, picture 2 and so on, "
                      "in the order they were given.")

SYSTEM_GUIDES = {
    # ----------------------------------------------------------------- Krea 2 --
    ("krea2", IMAGE): (
        "Krea 2 reads plain, descriptive English, not lists of tags. Write two to four "
        "sentences: the subject and what it is doing, the setting, the light, the camera "
        "and lens or medium, and the look. Concrete words beat praise: say 'soft north "
        "light through a dusty window' rather than 'beautiful lighting'. No negative "
        "prompt, no weights, no brackets. Write one prompt for one picture."
    ),
    ("krea2", EDIT): (
        "This macro changes a picture you are given, with Krea 2. Say the change first, "
        "in one or two plain sentences: what to add, take away or alter, and where. Then "
        "say what must stay as it is -- the person, the pose, the framing, the light. Do "
        "not describe the whole picture again. No weights, no brackets. " + _PICTURES_IN_ORDER
    ),
    ("krea2", REFERENCE): (
        "This macro makes a new picture from the pictures you are given, with Krea 2. Say "
        "what to take from each -- the face in picture 1, the jacket in picture 2 -- by its "
        "place in the order they were given. Then describe the new picture in two to four "
        "plain sentences: the subject and what it is doing, the setting, the light and the "
        "camera. No weights, no brackets."
    ),
    # ------------------------------------------------------------- MOSS-Image --
    # MOSS-Image (2026-12-17: "It just needs to be very precise. Remember, it's a machine
    # that's reading this"). Written from OpenMOSS's USERGUIDE: English, literal
    # description, text to render in double quotes. A burnt picture is not the prompt's
    # length -- the guide's own long prompts run at CFG 3 -- but its steps and CFG, and
    # the intensity words a model adds when nobody tells it not to, which is what these
    # texts forbid.
    ("moss", IMAGE): (
        "MOSS-Image, new picture. English. Literal, concrete sentences; no tag lists, "
        "weights, brackets or negative words. Order: subject and action; place in the "
        "frame; background; light; camera or medium; style. No quality or intensity words: "
        "masterpiece, best quality, 8k, ultra, hyper, vivid, vibrant, saturated, HDR, "
        "dramatic, glowing, intense. Text to show in the picture: in double quotes, a line "
        "break between its lines. 60 to 150 words. One prompt, one picture."
    ),
    ("moss", EDIT): (
        "MOSS-Image, changes a picture it is given. English. First sentence: the change -- "
        "what to add, remove or replace, and where in the frame. Second sentence: what "
        "must not change. Do not describe the picture again. No weights, brackets, or "
        "quality and intensity words. Text to show: in double quotes. Under 60 words. "
        + _PICTURES_IN_ORDER
    ),
    ("moss", REFERENCE): (
        "MOSS-Image, new picture from the pictures it is given. English. First: what to "
        "take from each, named picture 1, picture 2 in the order given. Then the new "
        "picture in literal sentences: subject and action; place in the frame; background; "
        "light; camera or medium; style. No weights, brackets, or quality and intensity "
        "words. Text to show: in double quotes. 60 to 150 words."
    ),
    ("moss", REF): (
        # Tags, as the adapter's author writes them: sentences lost the outfit on the real
        # model, and "change her pose, keep the rest" made the reference again (docs/31 §8).
        "MOSS-Image, new picture of the person in the reference picture. English. One line of "
        "short comma-separated tags, no sentences, in this order: solo; framing (full body, "
        "cowboy shot, upper body or portrait); pose and action, and anything held; expression "
        "and gaze; place; light. Describe the finished picture as if new: for \"make her "
        "stand\", write \"standing\". Never write change, edit, keep, same or reference. Do not "
        "describe the face, hair, body or clothes, except what the user wants different. Face "
        "visible unless asked otherwise. No weights, brackets or quality words. 20 to 40 "
        "words. Example: solo, full body, sitting on a skateboard, leaning forward, playful "
        "grin, looking at viewer, sunlit skatepark, bright daylight"
    ),
    # ------------------------------------------------------------------- SDXL --
    ("sdxl", IMAGE): (
        "SDXL reads short, comma-separated phrases best: the subject first, then what it is "
        "doing, the setting, the light, the medium or camera, and the style. Put the most "
        "important words first. Under about 60 words; a (word:1.2) weight is allowed but "
        "rarely needed. Write one prompt for one picture."
    ),
    ("sdxl", EDIT): (
        "This macro repaints a picture you are given with SDXL, keeping its layout. "
        "Describe the picture as it should look afterwards, in short comma-separated "
        "phrases: the subject, the change, the setting, the light and the style, the "
        "change's words first. Under about 60 words."
    ),
    # --------------------------------------------------------- Flux.2 Klein 9B --
    ("klein", IMAGE): (
        "Flux.2 Klein reads plain, descriptive English in full sentences, not lists of "
        "tags. Put the subject and what it is doing first, then the setting, the light, "
        "the camera or medium and the style; the first words weigh most. Text that must "
        "appear in the picture goes in double quotes. No negative prompt, no weights, no "
        "brackets. Under about 100 words. Write one prompt for one picture."
    ),
    ("klein", EDIT): (
        "This macro changes a picture you are given, with Flux.2 Klein. Say the change "
        "first, in a full sentence: what to add, take away or alter, and where. Then say "
        "what stays -- the face, the pose, the framing, the light. Do not describe the "
        "whole picture again. No weights, no brackets. " + _PICTURES_IN_ORDER
    ),
    ("klein", REFERENCE): (
        "This macro makes a new picture from up to four pictures you are given, with "
        "Flux.2 Klein. Say what to take from each, by its place in the order they were "
        "given -- the person in picture 1, the room in picture 2. Then describe the new "
        "picture in full sentences, the subject first, then the setting, the light and "
        "the style. No weights, no brackets. Under about 100 words."
    ),
    # --------------------------------------------------------- Qwen-Image 2.1 --
    ("qwen21", IMAGE): (
        "Qwen-Image 2.1 follows long, detailed descriptions in plain English. Describe the "
        "main subject and what it is doing first, then the setting, the light, the camera "
        "or medium and the style, in full sentences. It renders text well: text that must "
        "appear goes in double quotes, with where it is and how it looks. No weights, no "
        "brackets. Under about 150 words. Write one prompt for one picture."
    ),
    ("qwen21", EDIT): (
        "This macro changes a picture you are given, with Qwen-Image 2.1. Give the change "
        "as an instruction, first and plainly: what to add, take away, replace or restyle, "
        "and where. A new angle or a new pose is said the same way -- 'show the same man "
        "from the side', 'make her sit on the step'. Then say what must stay the same. Do "
        "not describe the whole picture again. No weights, no brackets. " + _PICTURES_IN_ORDER
    ),
    ("qwen21", REFERENCE): (
        "This macro makes a new picture from up to ten pictures you are given, with "
        "Qwen-Image 2.1. Say what to take from each, by its place in the order they were "
        "given -- the face in picture 1, the style of picture 2. Then describe the new "
        "picture in full sentences, the subject first, then the setting, the light and the "
        "style. Text that must appear goes in double quotes. No weights, no brackets."
    ),
    # ------------------------------------------------------------- MiniMax H3 --
    ("minimax_h3", VIDEO): (
        "MiniMax H3 makes a video with its sound. Describe one continuous shot in the "
        "present tense: who or what is seen, what happens in order, how the camera moves, "
        "and what is heard -- speech in double quotes with who says it, then the "
        "surrounding sound and any music. Keep it to one paragraph of under about 150 "
        "words, on one line."
    ),
    ("minimax_h3", FRAME_VIDEO): (
        "This macro starts a MiniMax H3 video from a picture you are given, its first "
        "frame. Do not describe the picture again: say what happens from that frame on, "
        "in the present tense and in order -- the motion, how the camera moves, and what "
        "is heard, speech in double quotes with who says it, then the surrounding sound. "
        "One paragraph of under about 120 words, on one line."
    ),
    ("minimax_h3", REF_VIDEO): (
        # Ref2VA's own labels: a subject taken from a picture, never the picture as a frame.
        "This macro makes a MiniMax H3 video with its sound from one reference picture: the "
        "picture shows who or what is in the video, and is not a frame of it. First say what "
        "to take from it, with its label: \"<Subject 1> is the woman from <Picture 1>, "
        "keeping her face, hair and red coat.\" Then describe one continuous shot in the "
        "present tense, calling her <Subject 1>: where she is now, what happens in order, how "
        "the camera moves, and what is heard -- speech in double quotes with who says it, then "
        "the surrounding sound and any music. The place, the pose and the framing are new "
        "unless the user wants the picture's. One paragraph of under about 180 words, on one "
        "line."
    ),
    # ---------------------------------------------------------------- LTX 2.x --
    ("ltx23", VIDEO): (
        "LTX writes one flowing paragraph, in the present tense, in the order things "
        "happen: start with the main action, then specific movements and gestures, how "
        "people and things look, the background, the camera's angle and movement, the "
        "light and colour, and any change or sudden event. Plain sentences, no lists. "
        "Under about 200 words, on ONE line: WanGP reads every line as a prompt of its own."
    ),
    ("ltx23", FRAME_VIDEO): (
        "This macro starts an LTX video from a picture you are given, its first frame. "
        "Do not describe what the picture already shows: write one flowing paragraph, in "
        "the present tense, of what happens from that frame on -- the main action first, "
        "then movements and gestures, the camera's movement and any change in the light. "
        "Plain sentences, no lists. Under about 150 words, on ONE line: WanGP reads every "
        "line as a prompt of its own."
    ),
}
# LTX 2.5 is prompted as 2.3 is (2026-10-04: "keep the same enhancer system prompt from 2.3").
SYSTEM_GUIDES[("ltx25", VIDEO)] = SYSTEM_GUIDES[("ltx23", VIDEO)]
SYSTEM_GUIDES[("ltx25", FRAME_VIDEO)] = SYSTEM_GUIDES[("ltx23", FRAME_VIDEO)]

FALLBACK = "Write a clear, specific prompt."

_lock = threading.RLock()


def variant(kind: str, stitch: bool = False) -> str:
    """The variant a macro's defaults are kept under: its kind, with an edit made through
    ImageStitch a reference to image."""
    if kind == EDIT and stitch:
        return REFERENCE
    return kind if kind in VARIANTS else ""


def system_guide(family: str, kind: str, stitch: bool = False) -> str:
    """The system's guide for a macro of ``family``, ``kind`` and ``stitch``: never changed
    or removed. A variant it has no text for reads as the kind's edit, else the fallback."""
    found = SYSTEM_GUIDES.get((family, variant(kind, stitch)))
    if found is None and variant(kind, stitch) == REFERENCE:
        found = SYSTEM_GUIDES.get((family, EDIT))
    return found or FALLBACK


def _key(family: str, kind: str, stitch: bool = False) -> str:
    return f"{family}:{variant(kind, stitch)}"


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def _read() -> dict:
    where = path()
    if not where.is_file():
        return {}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: your how-to-prompt defaults could not be read; new "
                       "macros start with the system's until the file is readable or saved again")
        return {}
    found = {}
    for key, text in (data.get("guides") or {}).items():
        if isinstance(key, str) and isinstance(text, str) and text.strip():
            found[key] = text[:MAX_GUIDE]
    return found


def _write(guides: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"schema": SCHEMA, "guides": guides})


def your_guide(family: str, kind: str, stitch: bool = False) -> str | None:
    """Your default for a macro of ``family``, ``kind`` and ``stitch``, or None."""
    with _lock:
        return _read().get(_key(family, kind, stitch))


def starting_guide(family: str, kind: str, stitch: bool = False) -> str:
    """The guide a new macro takes, once: your default, else the system's."""
    return your_guide(family, kind, stitch) or system_guide(family, kind, stitch)


def set_your_guide(family: str, kind: str, stitch: bool, text) -> str | None:
    """Make ``text`` your default for that model and variant; an empty text, or None,
    takes yours away so new macros start with the system's again. Answers what is kept.
    No macro made before is changed."""
    if not variant(kind, stitch):
        raise ValueError("That kind of macro has no how-to-prompt default.")
    key = _key(family, kind, stitch)
    text = str(text or "").strip()[:MAX_GUIDE] if text is not None else ""
    with _lock:
        guides = _read()
        if text:
            guides[key] = text
        else:
            guides.pop(key, None)
        _write(guides)
    logger.info("Model Chain: Conversation+'s how-to-prompt default for %s %s %s",
                family, variant(kind, stitch), "set" if text else "put back to the system's")
    return text or None


def defaults_for(family: str, kinds, stitch: bool = False) -> dict:
    """What a macro form shows for each kind ``kinds`` holds: ``{"system": {kind: text},
    "yours": {kind: text or None}, "start": {kind: text}}``."""
    with _lock:
        held = _read()
    system, yours, start = {}, {}, {}
    for kind in kinds:
        system[kind] = system_guide(family, kind, stitch)
        yours[kind] = held.get(_key(family, kind, stitch))
        start[kind] = yours[kind] or system[kind]
    return {"system": system, "yours": yours, "start": start}


__all__ = ["FALLBACK", "FILE_NAME", "MAX_GUIDE", "SYSTEM_GUIDES", "VARIANTS", "defaults_for",
           "path", "set_your_guide", "starting_guide", "system_guide", "variant", "your_guide"]
