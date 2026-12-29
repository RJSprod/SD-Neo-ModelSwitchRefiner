"""``@inspect``: everything noted of a picture or a video, shown to you in the reply.

Asked for on 2026-12-29: "a note inspector. So I can pass along an image, and if it has
notes, then maybe I can use the syntax as a tool, and that will show me the full notes of
that image. @inspect or @inspect.image2 for example"; and "I would like to see things like
the actual depth map and the actual pose frames and the actual B boxes, not just code ...
So that can all go within the reply that I'm asking for".

* **Written** ``@inspect.image.2`` (or ``@inspect.image2``, ``@inspect.2``) or
  ``@inspect.video.1``, several in one message if you like; ``@inspect`` alone is what the
  message carries or names, else the conversation's newest picture (:func:`targets`). It is
  read from the message's own words each time it is drawn: nothing is stored.
* **The reply** is a sentence with the inspector under it
  (``javascript/forge_assistant_inspect.js``). With nothing but names in the message the
  sentence is written here and no model is asked (:func:`canned`); otherwise the character
  answers with the notes before it (:func:`block`). No macro runs in it.
* **Shown** (:func:`detail`): the first note whole, every finding whole; a pose drawn over
  the picture, the depth as a picture and its map, the 3D skeleton, and each layout's boxes
  over the picture -- those a picture of a macro's was made from among them.

Nothing here logs a note, a picture's name or its number.
"""

from __future__ import annotations

import hashlib
import logging
import re

logger = logging.getLogger("model_chain")

WORD = "inspect"
AT = re.compile(r"(?<![\w@./-])@inspect(?:\.(?:(image|video)\.?)?(\d{1,5}))?(?![\w-]|\.\w)", re.IGNORECASE)
"""``@inspect``, and the picture or video after it."""

MOST = 4
"""The most pictures and videos one message opens."""

NOTHING_HERE = "@inspect shows a picture's notes, and this conversation has no picture yet."
NOT_THERE = "There is no {word} in this conversation."
TOO_MANY = "@inspect opens up to {most} pictures at a time: this message names {count}."


def names_in(text) -> bool:
    """Whether ``text`` asks to see notes."""
    return "@inspect" in str(text or "").lower() and AT.search(str(text)) is not None


def bare(text) -> bool:
    """Whether a message is nothing but names, so its reply needs no model."""
    return not re.sub(r"[\s.,;:!?()]+", "", re.sub(r"@[^\s]+", " ", str(text or "")))


# --------------------------------------------------------- which are looked at --


def written(text) -> list:
    """The ``(kind, number)`` each ``@inspect`` of ``text`` names, each once, in order."""
    found = []
    for match in AT.finditer(str(text or "")):
        if match.group(2):
            one = ((match.group(1) or "image").lower(), int(match.group(2)))
            if one not in found:
                found.append(one)
    return found


def _carried(key, message) -> list:
    """The pictures and the video a message carries, by their numbers."""
    import mc_llm_media

    found = []
    for record in mc_llm_media.records_in(message):
        video = mc_llm_media.record_is_video(record)
        try:
            number = int(mc_llm_media.number_of(key, record, video) or 0)
        except Exception:
            continue
        one = (mc_llm_media.VIDEO if video else mc_llm_media.IMAGE, number)
        if number and one not in found:
            found.append(one)
    return found


def _newest(key, history) -> list:
    """The newest picture of ``history``: the last a reply made, or a message of yours
    brought."""
    import mc_llm_media
    import mc_llm_picture_notes as notes

    for message in reversed(list(history or ())):
        if getattr(message, "role", "") == "user":
            found = _carried(key, message)
        else:
            found = [(mc_llm_media.IMAGE, int(word.split(".", 1)[1]))
                     for word, _records in notes._made_by(key, message)]
        if found:
            return found[-1:]
    return []


def targets(key, history, index: int) -> list:
    """What the message at ``index`` of ``history`` opens: ``[(kind, number)]``."""
    message = history[index]
    text = getattr(message, "text", "") or ""
    found = written(text)
    # A plain @inspect beside one that names a picture is that one.
    if not found:
        found = _carried(key, message) or _newest(key, history[:index])
    return found[:MOST]


def refusal(key, text, history=(), carries: bool = False) -> str:
    """Why a message with ``@inspect`` in it cannot go, or ``""``. ``carries``: it brings a
    picture of its own."""
    import mc_llm_media

    named = written(text)
    if len(named) > MOST:
        return TOO_MANY.format(most=MOST, count=len(named))
    for kind, number in named:
        if not mc_llm_media.records_of(key, kind, number):
            return NOT_THERE.format(word=f"@{kind}.{number}")
    if not named and not carries and not mc_llm_media.REFERENCE.search(str(text or "")) \
            and not _newest(key, history):
        return NOTHING_HERE
    return ""


# ------------------------------------------------------- what the model reads --


def _words(found) -> str:
    names = [f"@{kind}.{number}" for kind, number in found]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _entries(key, number: int, character: str) -> list:
    import mc_llm_media
    import mc_llm_picture_notes as notes

    found = []
    for record in dict.fromkeys(mc_llm_media.records_of(key, mc_llm_media.IMAGE, number)):
        entry = notes.find(record, character)
        if entry is not None:
            found.append(entry)
    return found


def _noted(key, kind: str, number: int) -> bool:
    import mc_llm_media

    if kind == mc_llm_media.VIDEO:
        return "[What you saw of" in mc_llm_media.video_note(key, f"@video.{number}", key.character)
    return bool(_entries(key, number, key.character))


def canned(key, found: list) -> str:
    """The reply to a message that is nothing but names."""
    if not found:
        return "There is no picture here to look at yet."
    without = [one for one in found if not _noted(key, *one)]
    if len(without) == len(found):
        return f"I have kept no notes of {_words(found)} yet. This is what there is."
    said = f"Here is everything I noted of {_words([one for one in found if one not in without])}."
    return said + (f" Of {_words(without)} I have kept no notes yet." if without else "")


def block(key, found: list, history) -> str:
    """What goes with a message that opens the inspector, for its reply alone."""
    import mc_llm_picture_notes as notes

    lines = ["[Notes shown to the user]"]
    if found:
        lines.append(f"Under your reply the page shows the user everything you noted of {_words(found)}: "
                     "the notes whole, and any pose, depth and boxes drawn over the picture. The notes "
                     "themselves:")
        lines += [notes.looked_up(key, history, f"@{kind}.{number}", key.character) for kind, number in found]
    else:
        lines.append("There is no picture in this conversation to show notes of.")
    lines.append("Reply in a few short sentences, as yourself, to what they wrote. Do not repeat the "
                 "notes, and never call a macro in this reply.")
    return "\n".join(lines)


def words_alone(text) -> str:
    """A reply over the inspector as it is saved: any macro call the model wrote taken out."""
    import mc_plus_boxes

    return mc_plus_boxes.words_alone(text) if str(text or "").strip() else "Here are its notes."


# ------------------------------------------------------------- what is shown --


def _same(key, index: int, found) -> str:
    """The id of what a message opens: its place and the very pictures, so that a branch
    which holds the message shows the same inspector, and one whose number is another
    picture's never does."""
    import mc_llm_media

    records = [record for kind, number in found for record in sorted(mc_llm_media.records_of(key, kind, number))]
    return f"{index}-" + hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()[:16]


def with_inspects(views: list, key, conversation) -> None:
    """Each message of yours that asked for notes, with what it opens beside its view
    (``inspect``: ``{id, of: [[kind, number]]}``), for the page to draw in the reply after
    it and ask for (:func:`detail`). Never raises."""
    messages = list(getattr(conversation, "messages", None) or ())
    for index, (shown, message) in enumerate(zip(views, messages)):
        if getattr(message, "role", "") != "user" or not names_in(getattr(message, "text", "")):
            continue
        try:
            found = targets(key, messages, index)
        except Exception:
            logger.debug("Model Chain: what a message inspects could not be read", exc_info=True)
            continue
        if found:
            shown["inspect"] = {"id": _same(key, index, found), "of": [[kind, number] for kind, number in found]}


def _layout_view(layout: dict) -> dict:
    """A layout as the page draws it: each box with what it is, whole people before their
    parts."""
    import mc_plus_layout

    items = []
    for item in mc_plus_layout.drawn(list(layout.get("items") or ())):
        shown = {"box": list(item.get("box") or ()), "label": str(item.get("label") or ""),
                 "caption": str(item.get("caption") or ""), "text": str(item.get("text") or "")}
        if item.get("person"):
            shown["person"] = item["person"]
        if item.get("part"):
            shown["part"] = str(item["part"])
        if len(shown["box"]) == 4:
            items.append(shown)
    return {"caption": str(layout.get("caption") or ""), "background": str(layout.get("background") or ""),
            "items": items}


def _layout_in(text) -> dict | None:
    """The layout a finding of ``.layout``'s holds after its lead, or None."""
    import mc_plus_layout

    words = str(text or "")
    if "{" not in words:
        return None
    found = mc_plus_layout.made(words[words.index("{"):])
    return _layout_view(found) if found else None


def _spatial(identifier: str) -> dict | None:
    """What is kept of the poses, the depth and the skeletons of a note's picture, the active
    ones alone, or None."""
    try:
        import mc_spatial_api

        status, found = mc_spatial_api.inspected(identifier)
        kept = found.get("spatial") if status == 200 and found.get("kept") else None
        if not kept:
            return None
        active = kept.get("active") or {}

        def one(name, wanted):
            return next((item for item in kept.get(name) or () if item["id"] == active.get(wanted)), None)

        pose, depth, area = one("poses", "pose"), one("depths", "depth"), one("maps", "map")
        skeletons = kept.get("skeletons") or []
        skeleton = next((item for item in skeletons if item.get("active")), skeletons[-1] if skeletons else None)
        shown = {"bones": kept.get("bones") or [], "points": kept.get("points") or [],
                 "no_person": bool(kept.get("no_person"))}
        if pose:
            shown["pose"] = {"id": pose["id"], "people": pose["people"], "words": pose["words"]}
        if depth:
            shown["depth"] = {"id": depth["id"],
                              "url": mc_spatial_api.DEPTH_ROUTE.format(entry=identifier, item=depth["id"])}
        if area:
            shown["map"] = {"id": area["id"], "regions": area["regions"],
                            "url": mc_spatial_api.SVG_ROUTE.format(entry=identifier, item=area["id"])}
        if skeleton:
            shown["skeleton"] = {name: skeleton[name] for name in
                                 ("id", "joints", "inferred", "words", "camera")}
        return shown
    except Exception:
        logger.debug("Model Chain: a picture's spatial data could not be read for its notes", exc_info=True)
        return None


def _made(key, kind: str, number: int) -> dict | None:
    """What a macro made it from: ``{macro, prompt[, layout]}``."""
    import mc_llm_media
    import mc_plus_boxes

    found = mc_llm_media.made_by(key, kind, number)
    if not found:
        return None
    shown = {"macro": found["macro"], "prompt": found["prompt"]}
    if kind == mc_llm_media.IMAGE:
        for record in mc_llm_media.records_of(key, kind, number):
            job = mc_plus_boxes._job_of(record)
            layout = mc_plus_boxes._layout_of(job) if job else None
            if layout:
                shown["layout"] = _layout_view(layout)
                break
    return shown


def _address(key, kind: str, number: int) -> str:
    """Where the page fetches the picture, or a video's first frame."""
    import mc_llm_media
    import mc_plus_boxes

    for record in mc_llm_media.records_of(key, kind, number):
        address = mc_plus_boxes._picture_url(record)
        if address:
            return address if kind == mc_llm_media.IMAGE else address + (
                "?small=1" if record.startswith("plus:") else "?first=1")
    return ""


def _finding(finding: dict) -> dict:
    """A finding as it is shown: its layout to draw where it is one."""
    import mc_llm_picture_notes as notes

    shown = {"at": finding.get("at"), "tool": str(finding.get("tool") or ""), "text": str(finding.get("text") or "")}
    mark = finding.get("spatial")
    if isinstance(mark, dict):
        shown["replaced"] = bool(mark.get("superseded"))
    if shown["tool"] == notes.LAYOUT_TOOL:
        shown["layout"] = _layout_in(shown["text"])
    return shown


def detail(key, kind: str, number: int) -> dict:
    """One picture or video for the inspector: ``{word, kind, number, url, made, notes}``,
    each note ``{id, text, edited, updated, findings, spatial}``; a video's ``saw``, what was
    written down about it. ``ValueError``, in words, for one that is not here."""
    import mc_llm_media

    number = int(number)
    word = f"@{kind}.{number}"
    if not mc_llm_media.records_of(key, kind, number):
        raise ValueError(NOT_THERE.format(word=word))
    shown = {"word": word, "kind": kind, "number": number, "url": _address(key, kind, number),
             "made": _made(key, kind, number), "notes": []}
    if kind == mc_llm_media.VIDEO:
        said = mc_llm_media.video_note(key, word, key.character)
        shown["saw"] = said.split(":\n", 1)[1].rstrip("]") if said.startswith("[What you saw") and ":\n" in said \
            else ""
        return shown
    for entry in _entries(key, number, key.character):
        shown["notes"].append({
            "id": entry["id"], "text": entry.get("note") or "", "edited": bool(entry.get("edited")),
            "updated": entry.get("updated"),
            "findings": [_finding(finding) for finding in entry.get("findings") or ()],
            "spatial": _spatial(entry["id"])})
    return shown


__all__ = ["AT", "MOST", "WORD", "bare", "block", "canned", "detail", "names_in", "refusal", "targets",
           "with_inspects", "words_alone", "written"]
