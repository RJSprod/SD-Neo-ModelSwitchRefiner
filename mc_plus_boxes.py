"""``@bbox``: the boxes a picture was made from, drawn over it in a reply, moved by hand and
run again; and a box drawn there from a few words of yours.

Asked for on 2026-12-28: "I want a new tool. Just like compare, but I should be able to
provide the mode and image and run @bbox and if that image was made with a box prompt, I can
visualize and directly move around the box ! It would them have an apply and generate
button"; "easy to move and option to lock or group in the editor (I don't think it needs to
impact the prompt if I group, I think they just share in editor view)"; "I can drop a box
prompt and the LLM has to come up with a box description that matches the detail and style of
others and them create the new composite prompt when want to generate"; and "I would like to
have to provide an input prompt for every new bbox I draw that the model will then create its
own replacement in an attempt to match style of others".

* **Written** ``@bbox`` and a picture: ``@image.7``, one attached to the message, or a
  picture's settings (``@object.info.cat.png``, ``@image.7.info``). With a macro beside it
  (``@krea.photo``) that macro runs the boxes, whatever made the picture; with no picture,
  the newest one here that has boxes (:func:`plan`).
* **The reply** is a sentence and the editor under it (``forge_assistant_boxes.js``). With
  nothing but names in the message the sentence is written here and no model is asked
  (:func:`canned`); otherwise the character answers in words (:func:`block`).
* **An edit** is the layout as it stands in the editor (:func:`read`): each box with an id,
  whether it is locked and its group, which are the editor's alone and never reach a prompt.
  A box you drew holds your words until the model has written its description.
* **Written by the model** (:func:`compose`): each new box's description, as long and in the
  style of the others -- a new person's parts with it where the others have theirs -- when
  you say what goes in it (:func:`start_writing`), and, for a run, the whole picture's
  description, where what is in the picture changed (:func:`whole_needed`). A description of
  the whole you changed yourself runs as you wrote it.
* **Apply** keeps the boxes for your next message, which goes with them
  (:func:`applied_block`) until a picture is made after it. **Apply & generate** makes the
  picture with them at the seed it was made at, in the same reply (:func:`run`).

Nothing here logs a box's words, a macro's or a picture's name, or a prompt.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import threading
import time

import mc_plus_layout as layouts

logger = logging.getLogger("model_chain")

WORD = "bbox"
"""What a message writes after ``@``."""

AT = re.compile(r"(?<![\w@./-])@bbox(?![\w-]|\.\w)", re.IGNORECASE)
SHOWN_AS = "[Boxes]"
"""``@bbox`` as every prompt says it (:func:`mc_plus_loras.as_sent`)."""

ITEM_ID = re.compile(r"[a-z0-9]{1,16}")
MAX_WORDS = 600
"""The most of your own words a new box takes."""
KEPT_EDITS = 20
"""The most edits a thread keeps: the newest."""
WRITE_TOKENS = 4096
PART_CAPTION_WORDS = 12

NO_PICTURE = ("@bbox opens a picture's boxes: name one after it, such as @bbox @image.7, or attach "
              "it. No picture here was made from boxes yet.")
NO_BOXES = ("{word} was not made from boxes, so there are none to move. Turn BBox on and ask for a "
            "picture: it is made from boxes then.")
TOO_MANY = "@bbox opens one picture at a time: this message names {count}."
TWO_MACROS = "@bbox runs one macro: this message names {count}."
A_VIDEO = "{word} is a video: @bbox opens pictures."
NO_SETTINGS = "{word} holds no settings it was made with, so its boxes cannot be read."
NOT_FOR = ("@{name} reads no boxes: the macros that do are those of Krea 2 that make or edit a "
           "picture, and those of MOSS-Image that make a new one.")
WITH_OTHERS = "Send @lora.compare and @forge.lora in a message of their own, without @bbox."
ELSEWHERE = ("A picture of another conversation cannot be opened here: open it there, or attach the "
             "file itself.")
NEEDS_WORDS = "A new box needs a prompt: say what goes in it, or remove it."
UNWRITTEN = "A new box's description is not written yet: write it first."
NO_BOXES_LEFT = "There are no boxes left: keep one, or draw one."
GONE = "The message that opened those boxes is gone."
MACRO_GONE = "The macro that runs these boxes is gone: send @bbox again and name another."
UNREADABLE = "Those boxes could not be read."
NEEDS_REFERENCE = "@{name} needs its reference picture, and this one was made without it here."
RAN_AGAIN = "The same seed, with the boxes you moved."
NOT_WRITTEN = "The model could not write it: {why}"


class BoxesRefused(ValueError):
    """Boxes that cannot be opened, kept or run: the page's sentence."""


def names_in(text) -> bool:
    """Whether ``text`` asks for a picture's boxes."""
    return "@bbox" in str(text or "").lower() and AT.search(str(text)) is not None


def labelled(text) -> str:
    """``text`` as every prompt of the thread says it."""
    return AT.sub(SHOWN_AS, str(text or ""))


def bare(text) -> bool:
    """Whether a message is nothing but names, so its reply needs no model."""
    return not re.sub(r"[\s.,;:!?()]+", "", re.sub(r"@[^\s]+", " ", str(text or "")))


# ------------------------------------------------------------- the picture --


def _whole(value) -> int:
    return int(value) if isinstance(value, (int, float)) and value > 0 else 0


def _runs(record) -> dict:
    """``record``, a macro that can run boxes; refused otherwise."""
    if not layouts.takes_layout(record):
        raise BoxesRefused(NOT_FOR.format(name=(record or {}).get("name") or "that macro"))
    return record


def _job_of(record) -> dict | None:
    import mc_plus_jobs

    match = mc_plus_jobs.OUTPUT_RECORD.match(str(record or ""))
    return mc_plus_jobs.get(match.group(1)) if match else None


def _layout_of(job: dict) -> dict | None:
    size = job.get("size") if isinstance(job.get("size"), dict) else {}
    return layouts.made(job.get("prompt"), _whole(size.get("width")), _whole(size.get("height")))


def _measured(record: str) -> tuple:
    """A kept picture's own width and height, or zeros. Never raises."""
    try:
        from PIL import Image

        import mc_llm_media
        import mc_plus_jobs

        path = mc_plus_jobs.output_file(record) if mc_plus_jobs.OUTPUT_RECORD.match(record or "") \
            else mc_llm_media._located(record)
        if path is None:
            return 0, 0
        with Image.open(path) as picture:
            return picture.size
    except Exception:
        logger.debug("Model Chain: a picture's size could not be read", exc_info=True)
        return 0, 0


def _by_settings(record: dict, word: str, infotext: str, picture: str = "", token: str = "",
                 item=None) -> dict:
    """A picture by the settings it carries: its own macro, and the layout its prompt is."""
    import mc_plus_jobs

    width, height = mc_plus_jobs.size_in(infotext) or (0, 0)
    found = None
    for prompt in (mc_plus_jobs.prompt_in(infotext), (record.get("prompt") or {}).get("own")):
        found = found or layouts.made(prompt, width, height)
    if found is None:
        raise BoxesRefused(NO_BOXES.format(word=word))
    return {"word": word, "record": picture, "job": "", "macro": record, "layout": found,
            "width": width, "height": height, "token": token, "item": item}


def _of_item(key, item, word: str, picture: str = "") -> dict:
    import mc_plus_objects

    try:
        record = item.macro or mc_plus_objects.info_macro(key, item)[0]
        read = mc_plus_objects._forge_infotext(item)
    except mc_plus_objects.ObjectRefused as said:
        raise BoxesRefused(str(said))
    if read is None:
        raise BoxesRefused(NO_SETTINGS.format(word=word))
    return _by_settings(record, word, read[0], picture or item.record, token=item.token, item=item)


def _numbered(key, number: int, attached) -> dict:
    """``@image.N`` of the thread: a macro's run, else the settings it carries."""
    import mc_llm_media
    import mc_plus_macros
    import mc_plus_objects

    word = f"@image.{number}"
    records = mc_llm_media.records_of(key, mc_llm_media.IMAGE, number)
    for record in records:
        job = _job_of(record)
        if job is None:
            continue
        found = _layout_of(job)
        if found is None:
            raise BoxesRefused(NO_BOXES.format(word=word))
        size = job.get("size") if isinstance(job.get("size"), dict) else {}
        macro = mc_plus_macros.get(job.get("macro_id"))
        if macro is not None:
            return {"word": word, "record": record, "job": job["id"], "macro": macro, "layout": found,
                    "width": _whole(size.get("width")), "height": _whole(size.get("height"))}
    try:
        item = mc_plus_objects.media_item(key, mc_llm_media.IMAGE, number, attached)
    except mc_plus_objects.ObjectRefused as said:
        raise BoxesRefused(str(said))
    return _of_item(key, item, word, records[0] if records else "")


def _upload(key, one) -> dict:
    """A picture attached to the message, by the settings it carries."""
    import mc_plus_attached
    import mc_plus_objects

    word = f'"{one.name}"'
    if one.settings != mc_plus_attached.FORGE:
        raise BoxesRefused(NO_SETTINGS.format(word=word))
    try:
        record, token = mc_plus_objects.macro_of(key, one.name, attach=True, attached=[one])
    except mc_plus_objects.ObjectRefused as said:
        raise BoxesRefused(str(said))
    return _by_settings(mc_plus_objects.keep_macro(key, record), word, one.text, token=token)


def _newest(key, macro=None) -> dict | None:
    """The newest picture here made from boxes -- by ``macro`` where it is one that made any
    -- or None."""
    made = [one for one in _pictures(key, ())]
    mine = [one for one in made if macro is not None and one["macro_id"] == macro["id"]]
    return (mine or made or [None])[-1]


def plan(key, text, *, history=(), uploads=(), held=(), planned=None, own=()) -> dict | None:
    """What a message's ``@bbox`` opens, read at Send, as :attr:`Message.boxes` keeps it once
    the message keeps its pictures (:func:`finish`), or None for a message that asks for
    none. The arguments are :func:`mc_plus_compare.plan`'s. Raises :class:`BoxesRefused`."""
    if not names_in(text):
        return None
    import mc_llm_media
    import mc_plus
    import mc_plus_attached
    import mc_plus_compare
    import mc_plus_loras
    import mc_plus_objects

    text = str(text)
    if mc_plus_compare.names_in(text) or mc_plus_loras.names_in(text):
        raise BoxesRefused(WITH_OTHERS)
    attached = mc_plus_attached.candidates(uploads, history)
    pictures, taken = {}, []
    for item in planned.items if planned is not None else ():
        at = text.lower().find(str(item.written or "").lower())
        if not item.info or at < 0:
            continue
        taken.append((at, at + len(item.written)))
        if item.kind == mc_plus_objects.VIDEO:
            raise BoxesRefused(A_VIDEO.format(word=item.written))
        pictures.setdefault(item.token or item.written.lower().replace(".info", ""),
                            lambda item=item: _of_item(key, item, item.written))

    def free(at):
        return not any(start <= at < end for start, end in taken)

    for match in mc_llm_media.REFERENCE.finditer(text):
        if not free(match.start()):
            continue
        taken.append(match.span())
        if match.group(1).lower() == mc_llm_media.VIDEO:
            raise BoxesRefused(A_VIDEO.format(word=match.group(0)))
        number = int(match.group(2))
        pictures.setdefault(f"@image.{number}", lambda number=number: _numbered(key, number, attached))
    macros = {}
    for match in mc_plus.MENTION.finditer(text):
        name = match.group(1).lower().rstrip(".")
        if name == WORD or not free(match.start()) or name.split(".", 1)[0] in mc_plus.RESERVED:
            continue
        record = mc_plus.resolve(name)
        if record is not None:
            macros[record["id"]] = record
    for upload in uploads or ():
        if getattr(upload, "video", None) is not None:
            raise BoxesRefused(A_VIDEO.format(word="What you attached"))
        for one in mc_plus_attached.candidates([upload]):
            pictures.setdefault(one.token, lambda one=one: _upload(key, one))
    for reference in held or ():
        if str(reference.get("kind") or "image") != "image":
            raise BoxesRefused(A_VIDEO.format(word="What you attached"))
        if reference.get("thread"):
            raise BoxesRefused(ELSEWHERE)
        number = int(reference.get("number") or 0)
        pictures.setdefault(f"@image.{number}", lambda number=number: _numbered(key, number, attached))
    if not pictures:
        # An edited message's own picture, where its new words name none.
        for number in list(own or ())[:1]:
            pictures[f"@image.{number}"] = lambda number=number: _numbered(key, number, attached)
    if len(macros) > 1:
        raise BoxesRefused(TWO_MACROS.format(count=len(macros)))
    if len(pictures) > 1:
        raise BoxesRefused(TOO_MANY.format(count=len(pictures)))
    named = next(iter(macros.values()), None)
    if named is not None:
        _runs(named)
    if pictures:
        found = next(iter(pictures.values()))()
    else:
        newest = _newest(key, named)
        if newest is None:
            raise BoxesRefused(NO_PICTURE)
        found = _numbered(key, newest["number"], attached)
    macro = _runs(named or found["macro"])
    if not found["width"] or not found["height"]:
        found["width"], found["height"] = _measured(found["record"])
    logger.info("Model Chain: Conversation+ opens the %d boxes a picture was made from",
                len(found["layout"]["items"]))
    return {"id": "x" + secrets.token_hex(6), "word": found["word"], "record": found["record"],
            "job": found["job"], "macro": macro["name"], "macro_id": macro["id"],
            "family": macro["family"], "width": found["width"], "height": found["height"],
            "layout": found["layout"], "token": found.get("token") or "", "item": found.get("item")}


def finish(opened: dict | None, kept: dict, number_of=None) -> None:
    """The picture given the record its message keeps it under, and its number as its word,
    as :func:`mc_plus_compare.finish` gives a compared one's."""
    if not opened:
        return
    token, item = opened.pop("token", ""), opened.pop("item", None)
    record = kept.get(token) if token else ""
    if not record and item is not None:
        record = item.record
    if not record:
        return
    opened["record"] = record
    number = number_of(record) if token and number_of is not None else 0
    if number:
        opened["word"] = f"@image.{number}"


# ------------------------------------------------------- what the model reads --


def _many(count: int) -> str:
    return "1 box" if count == 1 else f"{count} boxes"


def canned(opened: dict) -> str:
    """The reply to a message that is nothing but names."""
    return (f"Here are the {_many(len(opened['layout']['items']))} {opened['word']} was made from. "
            "Move them, or draw a new one and say what goes in it.")


def block(opened: dict) -> str:
    """What goes with a message that opens a picture's boxes, for its reply alone."""
    return "\n".join((
        "[Boxes]",
        f"Under your reply the page shows the user the {_many(len(opened['layout']['items']))} "
        f"{opened['word']} was made from, drawn over the picture, to change by hand: they move and "
        "resize a box, change its words, remove it, or draw a new one and say what goes in it, "
        "which you are then asked to describe. This is the layout now, boxes in left, top, right, "
        "bottom from 0 to 1000:",
        json.dumps(opened["layout"], ensure_ascii=False),
        "Reply in two or three short sentences, as yourself, to what they wrote. Write no layout "
        "and no list, and never call a macro in this reply: nothing runs until the user presses "
        "it."))


def words_alone(text) -> str:
    """A reply over an editor as it is saved: any macro call the model wrote taken out."""
    import mc_plus

    text = str(text or "")
    for call in reversed(mc_plus.calls(text)):
        start, end = call["span"]
        text = text[:start] + text[end:]
    text = re.sub(r"\n{3,}", "\n\n", mc_plus.TOOL_CALL.sub("", text)).strip()
    return text or "Here are its boxes."


def applied_block(key, history) -> str:
    """The boxes last applied in the thread, for the message being answered
    (:func:`mc_plus.decide`); ``""`` once a picture was asked for after them, or when their
    message or macro is gone. Never raises."""
    try:
        import mc_plus
        import mc_plus_jobs
        import mc_plus_macros

        kept = [(one.get("at") or 0.0, name, one) for name, one in mc_plus.box_edits(key).items()
                if one.get("applied")]
        if not kept:
            return ""
        at, name, one = max(kept, key=lambda each: each[0])
        opened = _found(history, name)[1]
        macro = mc_plus_macros.get((opened or {}).get("macro_id"))
        if opened is None or macro is None:
            return ""
        if any(float(job.get("created") or 0.0) > at for job in mc_plus_jobs.for_thread(key)):
            return ""
        return "\n".join((
            "[Boxes the user set]",
            f"The user moved the boxes of {opened['word']} by hand and applied them. Where this "
            f"message asks for that picture again, or for a change to it, call @{macro['name']} with "
            "this layout as its prompt: every box where it is, and only what they ask for changed.",
            json.dumps(layout_of(one["edit"]), ensure_ascii=False)))
    except Exception:
        logger.debug("Model Chain: a thread's applied boxes could not be read", exc_info=True)
        return ""


# --------------------------------------------------------------- an edit --


def edit_of(layout: dict) -> dict:
    """A layout as the editor first has it: an id each, every person's boxes one group, so a
    person moves with their parts."""
    items = []
    for index, item in enumerate(layout.get("items") or (), start=1):
        person = item.get("person") or 0
        items.append({"id": f"b{index}", "label": item["label"], "caption": item["caption"],
                      "text": item.get("text") or "", "person": person, "part": item.get("part") or "",
                      "box": list(item["box"]), "locked": False,
                      "group": f"p{person}" if person else "", "new": False, "words": ""})
    alone = {item["group"] for item in items
             if sum(1 for other in items if other["group"] == item["group"]) < 2}
    for item in items:
        if item["group"] in alone:
            item["group"] = ""
    return {"caption": layout.get("caption") or "", "background": layout.get("background") or "",
            "items": items}


def read(raw, *, written: bool = False) -> dict:
    """An edit a page sent, checked: every box an area, words, and an id of its own; a box
    you drew your prompt for it. ``written``: refused while one of those has no description
    yet."""
    if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
        raise BoxesRefused(UNREADABLE)
    items, seen = [], set()
    for entry in raw["items"]:
        box = layouts._box(entry.get("box")) if isinstance(entry, dict) else None
        name = str(entry.get("id") or "") if isinstance(entry, dict) else ""
        if box is None or not ITEM_ID.fullmatch(name) or name in seen:
            raise BoxesRefused(UNREADABLE)
        seen.add(name)
        label = entry.get("label") if entry.get("label") in layouts.LABELS else "object"
        new = entry.get("new") is True
        words = " ".join(str(entry.get("words") or "").split())[:MAX_WORDS]
        caption = layouts._words(entry.get("caption"))
        text = layouts._words(entry.get("text")) if label == "text" else ""
        if new and not words:
            raise BoxesRefused(NEEDS_WORDS)
        if new and not caption and written:
            raise BoxesRefused(UNWRITTEN)
        if not new and not caption:
            raise BoxesRefused("A box has no description: write one, or remove it.")
        if label == "text" and not text:
            raise BoxesRefused("A text box needs the words it shows.")
        person = layouts._person(entry.get("person")) if label == "character" else 0
        group = str(entry.get("group") or "")
        items.append({"id": name, "label": label, "caption": caption, "text": text, "person": person,
                      "part": layouts._part(entry.get("part")) if person else "", "box": box,
                      "locked": entry.get("locked") is True,
                      "group": group if ITEM_ID.fullmatch(group) else "", "new": new, "words": words})
    if not items:
        raise BoxesRefused(NO_BOXES_LEFT)
    if len(items) > layouts.MAX_ITEMS:
        raise BoxesRefused(f"A picture takes at most {layouts.MAX_ITEMS} boxes: remove "
                           f"{len(items) - layouts.MAX_ITEMS}.")
    return {"caption": layouts._words(raw.get("caption")), "background": layouts._words(raw.get("background")),
            "items": items}


def layout_of(edit: dict) -> dict:
    """An edit as the layout a prompt holds: nothing of the editor's own."""
    items = []
    for item in edit["items"]:
        kept = {"label": item["label"], "caption": item["caption"] or item["words"], "box": item["box"]}
        if item["label"] == "text":
            kept["text"] = item["text"]
        if item["person"]:
            kept["person"] = item["person"]
        if item["part"]:
            kept["part"] = item["part"]
        items.append(kept)
    return {"caption": edit["caption"], "background": edit["background"], "items": items}


def unwritten(edit: dict) -> list:
    """The boxes you drew that the model has not described yet."""
    return [item for item in edit["items"] if item["new"] and not item["caption"]]


PLACES = re.compile(r"\b(left|right|top|bottom|upper|lower|cent(?:er|re)|middle|beside|behind|above|below|"
                    r"next to|in front|foreground|background|corner|edge)\b", re.IGNORECASE)
FAR = 120
"""How far a box's middle has to go, of 1000, before words that say where it is may be wrong."""


def whole_needed(base: dict, edit: dict) -> bool:
    """Whether the whole picture's description is to be written again for a run: a box was
    added, removed or given other words, or one went far while the description says where
    things are -- and you did not change that description yourself."""
    if edit["caption"] != base["caption"]:
        return False
    before = {item["id"]: item for item in base["items"]}
    now = {item["id"]: item for item in edit["items"]}
    if set(before) != set(now):
        return True
    if any((before[name]["caption"], before[name]["text"], before[name]["label"])
           != (now[name]["caption"], now[name]["text"], now[name]["label"]) for name in now):
        return True

    def went(name):
        one, other = before[name]["box"], now[name]["box"]
        return max(abs(one[0] + one[2] - other[0] - other[2]), abs(one[1] + one[3] - other[1] - other[3])) / 2

    return PLACES.search(edit["caption"]) is not None and any(went(name) >= FAR for name in now)


# --------------------------------------------------------- the model's part --


def _usual(edit: dict) -> int:
    """How many words the boxes' own descriptions usually have, a person's parts apart."""
    counts = sorted(len(item["caption"].split()) for item in edit["items"]
                    if item["caption"] and not item["part"] and not item["new"])
    return min(max(counts[len(counts) // 2], 8), 90) if counts else 20


def _with_parts(edit: dict, item: dict) -> bool:
    """Whether a new person is given their parts' boxes: where the others here have theirs,
    or there are no others, and the layout has room for them."""
    if item["label"] != "character" or item["part"]:
        return False
    if len(edit["items"]) + len(layouts.PARTS) > layouts.MAX_ITEMS:
        return False
    others = [each for each in edit["items"] if each["person"] and each["person"] != item["person"]]
    return not others or any(each["part"] for each in others)


def question(edit: dict, new: list, whole: bool, base: dict | None = None, rule: str = "") -> str:
    """What the model is asked for: a description of each of ``new``, and with ``whole`` the
    whole picture's description as it is now."""
    drawn = {item["id"] for item in new}
    now = layout_of({**edit, "items": [item for item in edit["items"] if item["id"] not in drawn]})
    lines = ["[Boxes] The user is changing the layout of a picture by hand. This is the layout as it "
             "is now, boxes in left, top, right, bottom from 0 to 1000:",
             json.dumps(now, ensure_ascii=False)]
    if new:
        lines.append("They drew " + ("a new box" if len(new) == 1 else f"{len(new)} new boxes")
                     + " and said in a few words of their own what goes in each:")
        for at, item in enumerate(new, start=1):
            said = f"{at}. {item['label']}, box {json.dumps(item['box'])}: {item['words']}"
            if item["label"] == "text":
                said += f' (it shows the words "{item["text"]}")'
            lines.append(said)
        lines.append(
            f"Write each new box's caption in place of their words: everything they asked for kept, "
            f"and the detail they left out added, about {_usual(edit)} words, so it reads as if it "
            "had been written with the other boxes -- the same style, medium, light, palette and "
            "level of detail, and right for its place and size and what is round it. Say what is in "
            "the box alone, never where the box is.")
        if any(_with_parts(edit, item) for item in new):
            lines.append(
                "For a new person give parts too: each of " + layouts.PARTS_WORDS + " that is in "
                "the picture, with a box round that part alone, inside the person's own box, and a "
                f"caption of about {PART_CAPTION_WORDS} words saying how it looks and what it does. "
                "Left and right are the person's own.")
        if rule:
            lines.append(rule)
    if whole:
        gone = []
        if base is not None:
            left = {item["id"] for item in edit["items"]}
            gone = [item["caption"] for item in base["items"] if item["id"] not in left and not item["part"]]
        if gone:
            lines.append("They took these out of the picture: " + "; ".join(gone))
        lines.append(
            "Then write caption, the description of the whole picture, again so that it is true of "
            "the boxes as they are now" + (", the new ones among them" if new else "")
            + ": what was added said, what was taken out gone, nothing said to be where it no longer "
            "is, and every other word -- the style, the light, the camera -- kept as it was.")
    lines.append("Answer in JSON alone.")
    return "\n".join(lines)


def answer_format(edit: dict, new: list, whole: bool) -> dict:
    """llama-server's ``response_format`` for :func:`question`'s answer."""
    part = {"type": "object", "required": ["part", "caption", "box"], "additionalProperties": False,
            "properties": {"part": {"type": "string", "enum": list(layouts.PARTS)},
                           "caption": {"type": "string"},
                           "box": {"type": "array", "minItems": 4, "maxItems": 4,
                                   "items": {"type": "integer", "minimum": 0, "maximum": layouts.SCALE}}}}
    box = {"type": "object", "required": ["caption"], "additionalProperties": False,
           "properties": {"caption": {"type": "string"}}}
    if any(_with_parts(edit, item) for item in new):
        box["properties"]["parts"] = {"type": "array", "maxItems": len(layouts.PARTS), "items": part}
    fields, needed = {}, []
    if new:
        fields["boxes"] = {"type": "array", "minItems": len(new), "maxItems": len(new), "items": box}
        needed.append("boxes")
    if whole:
        fields["caption"] = {"type": "string"}
        needed.append("caption")
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "conversation_plus_boxes",
        "schema": {"type": "object", "required": needed, "additionalProperties": False,
                   "properties": fields}}}}


def _within(box, whole) -> list | None:
    """A part's box held inside its person's, or None where nothing of it is."""
    found = layouts._box(box)
    if found is None:
        return None
    return layouts._box([max(found[0], whole[0]), max(found[1], whole[1]),
                         min(found[2], whole[2]), min(found[3], whole[3])]) \
        if found[0] < whole[2] and found[2] > whole[0] and found[1] < whole[3] and found[3] > whole[1] else None


def answered(text, edit: dict, new: list, whole: bool) -> dict | None:
    """``edit`` with what the model answered put into it -- a new person's parts beside
    them, in their group -- or None for an answer that leaves something unwritten."""
    raw = layouts._json_object(text)
    if not isinstance(raw, dict):
        return None
    said = raw.get("boxes") if isinstance(raw.get("boxes"), list) else []
    captions = {}
    for item, one in zip(new, said):
        words = layouts._words(one.get("caption")) if isinstance(one, dict) else ""
        if words:
            captions[item["id"]] = (words, one.get("parts") if isinstance(one.get("parts"), list) else [])
    caption = layouts._words(raw.get("caption"))
    if len(captions) < len(new) or (whole and not caption):
        return None
    items = []
    for item in edit["items"]:
        if item["id"] not in captions:
            items.append(item)
            continue
        words, parts = captions[item["id"]]
        person = dict(item, caption=words)
        items.append(person)
        if not _with_parts(edit, item):
            continue
        taken = set()
        for one in parts:
            part = layouts._part(one.get("part")) if isinstance(one, dict) else ""
            box = _within(one.get("box"), item["box"]) if part else None
            how = layouts._words(one.get("caption")) if part else ""
            if not part or part in taken or box is None or not how:
                continue
            taken.add(part)
            person["group"] = person["group"] or f"g{item['id']}"[:16]
            items.append({"id": f"{item['id'][:13]}p{len(taken)}", "label": "character", "caption": how,
                          "text": "", "person": item["person"], "part": part, "box": box,
                          "locked": False, "group": person["group"], "new": False, "words": ""})
    return {**edit, "caption": caption if whole else edit["caption"], "items": items[:layouts.MAX_ITEMS]}


def compose(key, macro: dict, edit: dict, token, *, base: dict | None = None, whole: bool = False) -> dict:
    """``edit`` with every new box described by the model, and with ``whole`` the whole
    picture's description written again: asked of the thread as it stands, as the refine
    pass is, so only the question is read. Raises :class:`BoxesRefused` with why not."""
    import mc_llm_conversation_ops as ops
    import mc_plus_jobs as jobs

    edit = _people_numbered(edit)
    new = unwritten(edit)
    if not new and not whole:
        return edit
    asked = question(edit, new, whole, base, layouts.rule_for(macro))
    fields = answer_format(edit, new, whole)
    why = ""
    # Asked again without the schema where a server refuses it, or answers something else.
    for held in (True, False):
        def build():
            request = ops.plus_request(key, asked, WRITE_TOKENS)
            if request is not None and held:
                request.fields = dict(fields)
            return request

        try:
            text, why, full = jobs._refined(build, macro, token)
        except jobs.Refused as said:
            raise BoxesRefused(str(said))
        found = answered(text, edit, new, whole) if text else None
        if found is not None:
            logger.info("Model Chain: Conversation+ wrote %s", " and ".join(part for part in (
                f"{_many(len(new))} you drew" if new else "",
                "the whole picture's description" if whole else "") if part))
            return found
        if token.is_set() or full:
            break
        why = why or "its answer could not be read"
    raise BoxesRefused(NOT_WRITTEN.format(why=(why or "it was stopped").rstrip(".") + "."))


def _people_numbered(edit: dict) -> dict:
    """``edit`` with each new person without a number given the next one."""
    most = max([item["person"] for item in edit["items"]] or [0])
    items = []
    for item in edit["items"]:
        if item["label"] == "character" and not item["person"] and item["new"]:
            most += 1
            item = dict(item, person=most)
        items.append(item)
    return {**edit, "items": items}


# ------------------------------------------------- a description, as it is asked --

_writes: dict = {}
_writes_lock = threading.Lock()
WRITES_KEPT = 24


def start_writing(key, macro: dict, raw) -> str:
    """Start describing the boxes you drew in the background; the token a page asks after it
    with (:func:`written`)."""
    import mc_llm_sessions as sessions

    edit = read(raw)
    if not unwritten(edit):
        raise BoxesRefused("Every box has its description.")
    name = secrets.token_hex(8)
    held = {"state": "writing", "items": None, "said": "", "cancel": sessions.Cancellation(),
            "at": time.time()}
    with _writes_lock:
        for old in sorted(_writes, key=lambda each: _writes[each]["at"])[:-WRITES_KEPT]:
            if _writes[old]["state"] != "writing":
                _writes.pop(old)
        _writes[name] = held

    def work():
        try:
            found = compose(key, macro, edit, held["cancel"])
            held.update(state="done", items=found["items"])
        except BoxesRefused as said:
            held.update(state="failed", said=str(said))
        except Exception:
            logger.warning("Model Chain: a new box could not be described", exc_info=True)
            held.update(state="failed", said="It could not be written; the log says why.")

    threading.Thread(target=work, name="mc-plus-box", daemon=True).start()
    return name


def written(name) -> dict:
    """``{state, items, said}`` of a description being written: ``writing``, ``done`` with
    every box as it is now, ``failed`` with why, or ``gone``."""
    with _writes_lock:
        held = _writes.get(str(name or ""))
    if held is None:
        return {"state": "failed", "items": None, "said": "Forge was restarted while it was written."}
    return {name: held[name] for name in ("state", "items", "said")}


def stop_writing(name) -> None:
    with _writes_lock:
        held = _writes.get(str(name or ""))
    if held is not None:
        held["cancel"].cancel()


# ------------------------------------------------------------- applied, and run --


def _found(history, boxes_id) -> tuple:
    """``(index, opened)`` of the message that opened those boxes, or ``(-1, None)``."""
    wanted = str(boxes_id or "")
    for index, message in enumerate(history or ()):
        opened = getattr(message, "boxes", None)
        if wanted and isinstance(opened, dict) and opened.get("id") == wanted:
            return index, opened
    return -1, None


def opened_in(history, boxes_id) -> tuple:
    """``(index, opened, macro)`` of a message's boxes and what runs them. Raises
    :class:`BoxesRefused` where either is gone."""
    import mc_plus_macros

    index, opened = _found(history, boxes_id)
    if opened is None:
        raise BoxesRefused(GONE)
    macro = mc_plus_macros.get(opened["macro_id"])
    if macro is None:
        raise BoxesRefused(MACRO_GONE)
    return index, opened, _runs(macro)


def apply(key, history, boxes_id, raw) -> str:
    """Keep the boxes for your next message. Answers the status line's sentence."""
    import mc_plus

    _index, opened, macro = opened_in(history, boxes_id)
    edit = read(raw, written=True)
    mc_plus.keep_box_edit(key, opened["id"], edit=edit, applied=True, at=time.time())
    logger.info("Model Chain: Conversation+ keeps %s for its next message", _many(len(edit["items"])))
    return f"Applied: ask for a change and @{macro['name']} works from these boxes."


def reset(key, history, boxes_id) -> str:
    """The boxes as the picture was made from them again."""
    import mc_plus

    _index, opened = _found(history, boxes_id)
    if opened is None:
        raise BoxesRefused(GONE)
    mc_plus.keep_box_edit(key, opened["id"], edit=None, applied=False, ran=None)
    return "The boxes are where they were."


def _seed_of(job: dict, record: str):
    """The seed one picture of ``job`` was made at: its own in a batch."""
    import mc_plus_jobs

    at = int(mc_plus_jobs.OUTPUT_RECORD.match(record).group(2))
    outputs = job.get("outputs") or []
    own = outputs[at - 1].get("seed") if at <= len(outputs) else None
    return job.get("seed") if own is None else own


def _source(opened: dict, macro: dict, edit: dict) -> dict:
    """What a run is made of besides its layout: the pictures, the changed settings, the
    wildcards and the seed of the run that made the picture."""
    import mc_plus_jobs
    import mc_plus_macros

    job = mc_plus_jobs.get(opened["job"]) if opened["job"] else None
    source = {"prompt": json.dumps(layout_of(edit), ensure_ascii=False), "inputs": {}, "changes": {},
              "seed": None, "wildcards": None, "given": "", "bbox": True, "bbox_moved": True,
              "note": RAN_AGAIN}
    if job is not None:
        source.update(seed=_seed_of(job, opened["record"]), wildcards=job.get("wildcards"),
                      inputs=mc_plus_jobs.named_inputs(job), given=str(job.get("given") or ""))
        if job.get("macro_id") == macro["id"]:
            source["changes"] = dict(job.get("changes") or {})
    else:
        source["seed"] = mc_plus_jobs._seed_of_macro(macro)
    if opened["width"] and opened["height"] and not source["changes"].get("size") \
            and (job is None or job.get("macro_id") != macro["id"]) and not macro.get("temporary"):
        # Another macro than the one that made it: at the picture's own shape, or the boxes
        # would stand on a picture of another.
        source["changes"]["size"] = f"{opened['width']}x{opened['height']}"
    if macro["kind"] == mc_plus_macros.REF and not (source["inputs"] or source["given"]):
        raise BoxesRefused(NEEDS_REFERENCE.format(name=macro["name"]))
    return source


def run(key, conversation, boxes_id, raw) -> dict:
    """The picture made with the boxes as they stand, at its own seed, in the reply that
    shows them: on the card of the run there is already, one more. What the model has to
    write first -- a new box, the whole picture's description -- it writes ahead of the
    picture (:func:`write_prompt`), the card saying so."""
    import mc_plus
    import mc_plus_jobs as jobs

    index, opened, macro = opened_in(conversation.messages, boxes_id)
    edit = _people_numbered(read(raw))
    base = edit_of(opened["layout"])
    kept = mc_plus.box_edits(key).get(opened["id"]) or {}
    # The description a run wrote is not one you changed: the boxes it was written for are
    # what the next change is measured against.
    ran = kept.get("ran") if isinstance(kept.get("ran"), dict) else None
    since = ran if ran is not None else base
    source = _source(opened, macro, edit)
    if unwritten(edit) or whole_needed(since, edit):
        source["boxes"] = {"id": opened["id"], "edit": edit, "base": since, "whole": whole_needed(since, edit)}
    # Kept before the run, whose words may be written at once (write_prompt).
    mc_plus.keep_box_edit(key, opened["id"], edit=edit, applied=False, at=time.time(),
                          ran=ran if source.get("boxes") else edit)
    try:
        here = jobs.run_in_reply(conversation, index + 1, macro["id"])
        job = (jobs.again(here, thread=key.thread_id, keep_seed=True, source=source) if here
               else jobs.add_run(key, macro, index + 1, source))
    except jobs.Refused as said:
        mc_plus.keep_box_edit(key, opened["id"], applied=bool(kept.get("applied")), ran=ran)
        raise BoxesRefused(str(said))
    mc_plus.keep_box_edit(key, opened["id"], jobs=[job["id"]] + list(kept.get("jobs") or [])[:11])
    logger.info("Model Chain: Conversation+ makes a picture from %s set by hand%s",
                _many(len(edit["items"])), ", once their words are written" if source.get("boxes") else "")
    return job


def write_prompt(job: dict, macro: dict, token) -> str:
    """The layout a run is waiting for (:func:`mc_plus_jobs._refine`): its new boxes and the
    whole picture's description written, and kept for the editor to show."""
    import mc_plus
    import mc_plus_jobs

    held = job["boxes"]
    key = mc_plus_jobs._key(job)
    edit = compose(key, macro, held["edit"], token, base=held["base"], whole=held["whole"])
    kept = mc_plus.box_edits(key).get(held["id"])
    if kept is not None and kept.get("edit") == held["edit"]:
        # Not where you changed the boxes again meanwhile.
        mc_plus.keep_box_edit(key, held["id"], edit=edit, ran=edit)
    return json.dumps(layout_of(edit), ensure_ascii=False)


# ----------------------------------------------------------- what a page shows --


def _picture_url(record: str) -> str:
    import mc_plus_jobs

    match = mc_plus_jobs.OUTPUT_RECORD.match(str(record or ""))
    if match:
        return mc_plus_jobs.output_url(match.group(1), int(match.group(2)))
    if not record:
        return ""
    try:
        import mc_llm_attachments

        return mc_llm_attachments.serving_url(record)
    except Exception:
        return ""


def view(key, opened: dict) -> dict:
    """A picture's boxes as its reply draws them: the picture, and the newest made here from
    them; what runs them; the boxes as they were and as they were last kept (``edit``, its
    ``rev``); ``applied`` while they wait for your next message."""
    import mc_plus
    import mc_plus_jobs
    import mc_plus_macros

    kept = mc_plus.box_edits(key).get(opened["id"]) or {}
    pictures = [{"name": opened["word"], "url": _picture_url(opened["record"])}]
    for job_id in kept.get("jobs") or []:
        outputs = (mc_plus_jobs.get(job_id) or {}).get("outputs") or []
        if outputs:
            pictures.append({"name": "Newest", "url": mc_plus_jobs.output_url(job_id, 1)})
            break
    macro = mc_plus_macros.get(opened["macro_id"])
    return {"id": opened["id"], "word": opened["word"], "width": opened["width"], "height": opened["height"],
            "macro": ("" if macro is None else f"{opened['word']}'s settings" if macro.get("temporary")
                      else "@" + macro["name"]),
            "label": mc_plus_macros.FAMILIES.get(opened["family"], ""), "most": layouts.MAX_ITEMS,
            "pictures": [one for one in pictures if one["url"]], "base": edit_of(opened["layout"]),
            "edit": kept.get("edit"), "rev": int(kept.get("rev") or 0), "applied": bool(kept.get("applied"))}


def view_of(key, history, boxes_id) -> dict | None:
    """:func:`view` of a message's boxes, or None. Never raises."""
    try:
        opened = _found(history, boxes_id)[1]
        return view(key, opened) if opened is not None else None
    except Exception:
        logger.debug("Model Chain: a picture's boxes could not be read", exc_info=True)
        return None


def with_boxes(views: list, key, conversation) -> None:
    """Each message of yours that opened a picture's boxes, with them beside its view
    (``boxes``), for the page to draw in the reply after it. Never raises."""
    messages = list(getattr(conversation, "messages", None) or ())
    for shown, message in zip(views, messages):
        opened = getattr(message, "boxes", None)
        if isinstance(opened, dict):
            found = view_of(key, messages, opened["id"])
            if found is not None:
                shown["boxes"] = found


def _pictures(key, history) -> list:
    """The conversation's pictures made from boxes, oldest first: ``{number, name, detail,
    url, macro_id}``."""
    import mc_plus
    import mc_plus_attached
    import mc_plus_jobs

    found = {}
    for job in mc_plus_jobs.for_thread(key):
        layout = _layout_of(job) if any(output.get("kind") == "image" and output.get("number")
                                        for output in job.get("outputs") or []) else None
        if layout is None:
            continue
        for output in job["outputs"]:
            number = int(output.get("number") or 0)
            if number and output.get("kind") == "image":
                found[number] = {"number": number, "name": f"image.{number}", "macro_id": job["macro_id"],
                                 "detail": f"{_many(len(layout['items']))}, by @{job['macro']}",
                                 "url": output["url"] + "?small=1"}
    numbers = mc_plus.state(key)["pictures"]
    for one in mc_plus_attached.candidates((), history):
        number = numbers.get(one.record)
        if not number or number in found or one.settings != mc_plus_attached.FORGE:
            continue
        info = mc_plus_attached.text_of(one.file) or ""
        layout = layouts.made(mc_plus_jobs.prompt_in(info), *(mc_plus_jobs.size_in(info) or (0, 0)))
        if layout is not None:
            found[number] = {"number": number, "name": f"image.{number}", "macro_id": "",
                             "detail": f"{_many(len(layout['items']))}, yours",
                             "url": _picture_url(one.record)}
    return [found[number] for number in sorted(found)]


LIST_MOST = 40


def offered(key, text, history=(), uploads=(), held=()) -> dict:
    """What can go after ``@bbox`` in a message being written: ``{picture, macro, items}``,
    the conversation's pictures made from boxes while it has none, and the macros that take
    boxes while it names none."""
    import mc_plus
    import mc_plus_macros

    names = {word.lower().rstrip(".") for word in re.findall(r"@([a-z0-9][a-z0-9._-]*)", str(text or ""), re.I)}
    picture = bool(uploads) or bool(held) or any(re.fullmatch(r"image\.\d+", name) for name in names)
    macros = [record for record in mc_plus_macros.catalog() if layouts.takes_layout(record)]
    named = any(mc_plus.resolve(name) is not None for name in names - {WORD}
                if name.split(".", 1)[0] not in mc_plus.RESERVED)
    items = []
    if not named:
        items += [{"name": record["name"], "kind": "macro", "url": "",
                   "detail": f"Run them with it, {mc_plus_macros.FAMILIES.get(record['family'], '')}"}
                  for record in macros]
    if not picture:
        items += [{"name": one["name"], "kind": "picture", "url": one["url"], "detail": one["detail"]}
                  for one in _pictures(key, history)[-LIST_MOST:]]
    return {"picture": picture, "macro": named, "items": items}


__all__ = ["AT", "BoxesRefused", "WORD", "answer_format", "answered", "applied_block", "apply", "bare", "block",
           "canned", "compose", "edit_of", "finish", "labelled", "layout_of", "names_in", "offered",
           "opened_in", "plan", "question", "read", "reset", "run", "start_writing", "stop_writing", "unwritten",
           "view", "view_of", "whole_needed", "with_boxes", "words_alone", "write_prompt", "written"]
