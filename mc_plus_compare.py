"""``@lora.compare``: two macros' LoRAs side by side in a reply, to choose which one runs
with; and the LoRAs a macro runs with in a conversation, seen and changed.

Asked for on 2026-12-22: "I want you to create a new tool for like LoRa compare. When I
use this macro, it should make the LLM reply with a brand new subcomponent ... I need to
attach two different macros that have the exact same base model. Maybe I do it by having 2
different images, or I call the macro out exactly ... for example, Moss image, ref, or
edit. They all share the same base model ... I should see a component that comes back in
the sub component of the reply that lets me choose which to keep and apply to my current
run. So I might want to keep all the LoRa of the first macro and 2 of the LoRa from a image
that contains a macro"; and "a way in which we need to bring over the Laura viewer from the
text to image page. so I can directly edit or add LoRA while still in the conversation+
mode". Built as the mock the user was shown and approved, with its three choices:

* **Written** ``@lora.compare`` and two of: a macro of yours (``@moss.photo``), a picture of
  the conversation (``@image.7``), one attached to the message, or a picture's settings
  (``@object.info.cat.png``, ``@object.info.attach.cat.png``, ``@image.7.info``). A picture a
  macro made is that run -- the LoRAs it ran with, and the macro that made it; any other says
  its LoRAs in its own settings (:func:`plan`). The two have to be of one base model.
* **The reply** is the character's words about the two (:func:`block`), which never call a
  macro, with the compare under them: every LoRA of either, its strength on each side.
* **Chosen** -- a LoRA kept at a side's strength or one of your own, one added -- and
  **applied** to one of the two macros (:func:`apply`): every run of it in the conversation
  uses exactly those until its own are put back (:func:`put_back`;
  :func:`mc_plus.choose_loras`), a message that names it again included. Saved into the
  macro, or as a new one, only when asked.
* **Apply & run** makes its picture again with them, the prompt and the seed as they were,
  in the same reply (:func:`run`).

Forge's macros alone: a WanGP macro's LoRAs can have a strength for each step or phase.

Nothing here logs a LoRA's, a macro's or a picture's name of the user's, or a prompt.
"""

from __future__ import annotations

import logging
import re
import secrets

logger = logging.getLogger("model_chain")

WORD = "lora.compare"
"""What a message writes after ``@``."""

AT = re.compile(r"(?<![\w@./-])@lora\.compare(?![\w-]|\.\w)", re.IGNORECASE)

MACRO = "macro"
PICTURE = "picture"
SIDES = ("a", "b")
SHOWN_AS = "[LoRA compare]"
"""``@lora.compare`` as every prompt says it (:func:`mc_plus_loras.as_sent`)."""

LIST_MOST = 40
"""How many pictures the page's list offers, the newest."""

NEEDS_TWO = ("@lora.compare compares two: name two macros or pictures after it, such as "
             "@lora.compare @moss.photo @image.7, or attach the pictures.")
TOO_MANY = "@lora.compare compares two at a time: this message names {count}."
WANGP_SIDE = ("{word} makes its videos in WanGP, whose LoRAs can have a strength for each step: "
              "@lora.compare is for Forge's macros.")
A_VIDEO = "{word} is a video: @lora.compare compares macros and pictures."
NO_SETTINGS = "{word} holds no settings it was made with, so its LoRAs cannot be read."
WITH_LORAS = ("Send @forge.lora in a message of its own: @lora.compare lets you add a LoRA in the "
              "reply.")
WRITTEN = "Here are both, side by side: choose what to keep."
"""A reply that was nothing but a call, which a compare never makes."""


class CompareRefused(ValueError):
    """A compare, or a choice of LoRAs, that cannot be had: the page's sentence. ``code``
    is ``taken`` for a new macro's name another has, which saving again replaces."""

    code = ""


def names_in(text) -> bool:
    """Whether ``text`` asks for a compare."""
    return "@lora.compare" in str(text or "").lower() and AT.search(str(text)) is not None


def without(text) -> str:
    return re.sub(r"[ \t]{2,}", " ", AT.sub("", str(text or ""))).strip()


def labelled(text) -> str:
    """``text`` as every prompt of the thread says it."""
    return AT.sub(SHOWN_AS, str(text or ""))


# ------------------------------------------------------------- the two sides --


def _forge(record) -> bool:
    import mc_plus

    return isinstance(record, dict) and record.get("target") in mc_plus.FORGE_TARGETS


def _label(record) -> str:
    import mc_plus_macros

    return mc_plus_macros.FAMILIES.get(record.get("family") or "", "another model")


def _kind(record) -> str:
    import mc_plus_macros

    return mc_plus_macros.kind_label(record["kind"], bool(record.get("stitch")))


def _macro_side(key, record: dict, word: str, history, networks=None) -> dict:
    """A macro as it runs in the thread now: its own LoRAs, or those chosen for it there."""
    import mc_plus_loras

    if not _forge(record):
        raise CompareRefused(WANGP_SIDE.format(word=word))
    return {"kind": MACRO, "word": word, "macro": record["name"], "macro_id": record["id"],
            "what": _kind(record), "record": "", "job": "", "family": record["family"],
            "label": _label(record),
            "loras": mc_plus_loras.running(key, record, history, networks)}


def _made_side(key, word: str, record: str) -> dict | None:
    """A picture a Forge macro made, as that run: the LoRAs it ran with and the macro that
    made it. None for any other picture, and for one whose macro is gone."""
    import mc_plus_jobs
    import mc_plus_macros

    match = mc_plus_jobs.OUTPUT_RECORD.match(str(record or ""))
    job = mc_plus_jobs.get(match.group(1)) if match else None
    if not job or not isinstance(job.get("ran_loras"), list):
        return None
    macro = mc_plus_macros.get(job.get("macro_id"))
    if not _forge(macro):
        return None
    return {"kind": PICTURE, "word": word, "macro": macro["name"], "macro_id": macro["id"],
            "what": f"By @{macro['name']}", "record": record, "job": job["id"],
            "family": macro["family"], "label": _label(macro),
            "loras": [{"name": str(one["name"]), "weight": float(one["weight"])}
                      for one in job["ran_loras"] if isinstance(one, dict) and one.get("name")]}


def _settings_side(record: dict, word: str, picture: str = "", token: str = "", item=None) -> dict:
    """A picture's own settings, as the macro they make (:mod:`mc_plus_objects`), which the
    thread keeps, so it can be run here. ``token``: the upload it came as; ``item``: the
    object it is, whose picture the message keeps (:func:`finish`)."""
    if not _forge(record):
        raise CompareRefused(WANGP_SIDE.format(word=word))
    return {"kind": PICTURE, "word": word, "macro": record["name"], "macro_id": record["id"],
            "what": "Its own settings", "record": picture, "job": "", "family": record["family"],
            "label": _label(record), "token": token, "item": item,
            "loras": [{"name": one["name"], "weight": float(one["weight"])}
                      for one in record.get("loras") or [] if one.get("name")]}


def _picture_side(key, number: int, attached) -> dict:
    """``@image.N`` of the thread: a macro's run, else the settings it carries."""
    import mc_llm_media
    import mc_plus_objects

    word = f"@image.{number}"
    records = mc_llm_media.records_of(key, mc_llm_media.IMAGE, number)
    for record in records:
        made = _made_side(key, word, record)
        if made is not None:
            return made
    try:
        item = mc_plus_objects.media_item(key, mc_llm_media.IMAGE, number, attached)
        record, _about = mc_plus_objects.info_macro(key, item)
    except mc_plus_objects.ObjectRefused as said:
        raise CompareRefused(str(said))
    return _settings_side(record, word, records[0] if records else "")


def _upload_side(key, one) -> dict:
    """A picture attached to the message, by the settings it carries, its macro kept for the
    thread."""
    import mc_plus_attached
    import mc_plus_objects

    word = f'"{one.name}"'
    if one.settings not in mc_plus_attached.SETTINGS:
        raise CompareRefused(NO_SETTINGS.format(word=word))
    try:
        record, token = mc_plus_objects.macro_of(key, one.name, attach=True, attached=[one])
    except mc_plus_objects.ObjectRefused as said:
        raise CompareRefused(str(said))
    return _settings_side(mc_plus_objects.keep_macro(key, record), word, token=token)


def _named(key, text: str, history, attached, planned, networks=None) -> list:
    """What ``text`` names to compare, in the order written: ``(what it is, make)`` each,
    ``make()`` its side."""
    import mc_llm_media
    import mc_plus
    import mc_plus_objects

    found, taken = [], []
    for item in planned.items if planned is not None else ():
        # @object.info, @object.info.attach and @image.N.info: Send has read them.
        at = text.lower().find(str(item.written or "").lower())
        if not item.macro or at < 0:
            continue
        taken.append((at, at + len(item.written)))
        if item.kind == mc_plus_objects.VIDEO:
            raise CompareRefused(A_VIDEO.format(word=item.written))
        found.append((at, item.token or item.written.lower().replace(".info", ""), lambda item=item: (
            _settings_side(item.macro, item.written, item.record, item=item))))

    def free(at):
        return not any(start <= at < end for start, end in taken)

    for match in mc_llm_media.REFERENCE.finditer(text):
        if not free(match.start()):
            continue
        taken.append(match.span())
        if match.group(1).lower() == mc_llm_media.VIDEO:
            raise CompareRefused(A_VIDEO.format(word=match.group(0)))
        number = int(match.group(2))
        found.append((match.start(), f"@image.{number}",
                      lambda number=number: _picture_side(key, number, attached)))
    for match in mc_plus.MENTION.finditer(text):
        name = match.group(1).lower().rstrip(".")
        if name == WORD or not free(match.start()) or name.split(".", 1)[0] in mc_plus.RESERVED:
            continue
        record = mc_plus.resolve(name)
        if record is not None:
            found.append((match.start(), "@" + record["name"], lambda record=record: _macro_side(
                key, record, "@" + record["name"], history, networks)))
    return [(what, make) for _at, what, make in sorted(found, key=lambda one: one[0])]


def plan(key, text, *, history=(), uploads=(), held=(), planned=None, own=(), networks=None) -> dict | None:
    """What a message's ``@lora.compare`` compares, read at Send, as
    :attr:`Message.compare` keeps it -- once the message keeps its pictures
    (:func:`finish`) -- or None for a message that asks for none. ``uploads``: its uploads,
    as staged; ``held``: the pictures of the conversation attached to it, ``{kind,
    number}``; ``planned``: its objects (:func:`mc_plus_objects.plan`); ``own``: for a
    message edited, the numbers of the pictures it has already, for a side its words leave
    out. Raises :class:`CompareRefused` with the page's sentence."""
    if not names_in(text):
        return None
    import mc_plus_attached
    import mc_plus_loras

    if mc_plus_loras.names_in(text):
        raise CompareRefused(WITH_LORAS)
    attached = mc_plus_attached.candidates(uploads, history)
    makers, asked = [], set()

    def add(what, make):
        # Named twice, or named and attached: one of the two.
        if what not in asked:
            asked.add(what)
            makers.append((what, make))

    for what, make in _named(key, str(text), history, attached, planned, networks):
        add(what, make)
    for upload in uploads or ():
        one = mc_plus_attached.candidates([upload])
        if getattr(upload, "video", None) is not None:
            raise CompareRefused(A_VIDEO.format(word="What you attached"))
        if one:
            add(one[0].token, lambda one=one[0]: _upload_side(key, one))
    for reference in held or ():
        if str(reference.get("kind") or "image") != "image":
            raise CompareRefused(A_VIDEO.format(word="What you attached"))
        if reference.get("thread"):
            raise CompareRefused("A picture of another conversation cannot be compared here: open "
                                 "it there, or attach the file itself.")
        number = int(reference.get("number") or 0)
        add(f"@image.{number}", lambda number=number: _picture_side(key, number, attached))
    if len(makers) < 2:
        # An edited message's own pictures, where its new words do not name both.
        for number in own or ():
            add(f"@image.{number}", lambda number=number: _picture_side(key, number, attached))
    if len(makers) < 2:
        raise CompareRefused(NEEDS_TWO)
    if len(makers) > 2:
        raise CompareRefused(TOO_MANY.format(count=len(makers)))
    one, other = (make() for _what, make in makers)
    if one["family"] != other["family"]:
        raise CompareRefused(f"{other['word']} is {other['label']} and {one['word']} is "
                             f"{one['label']}. Compare two of the same model.")
    made = {"id": "c" + secrets.token_hex(6), "family": one["family"],
            "a": one, "b": other, "rows": rows_of(one["loras"], other["loras"], networks)}
    logger.info("Model Chain: Conversation+ compares the LoRAs of two %s macros or pictures: %d "
                "and %d", one["label"], len(one["loras"]), len(other["loras"]))
    return made


def finish(compared: dict | None, kept: dict, number_of=None) -> None:
    """The sides that are pictures the message brings given the record it keeps each under
    (``kept``: an upload's token to its record; an object's is on its item), and an
    upload's number as its word."""
    for letter in SIDES if compared else ():
        side = compared[letter]
        token, item = side.pop("token", ""), side.pop("item", None)
        if item is not None:
            side["record"] = item.record or side["record"]
            continue
        record = kept.get(token) if token else ""
        if record:
            side["record"] = record
            number = number_of(record) if number_of is not None else 0
            if number:
                side["word"] = f"@image.{number}"


# ------------------------------------------------------------------ the rows --


def rows_of(one, other, networks=None) -> list:
    """Every LoRA of either side, once: ``{name, file, a, b, words}`` -- those in both,
    then the first's, then the second's, each as its side has them."""
    import mc_plus_loras

    networks = networks if networks is not None else mc_plus_loras._networks()
    rows, places = [], {}
    for letter, entries in (("a", one), ("b", other)):
        for entry in entries or ():
            identity = mc_plus_loras._identity(entry, networks)
            at = places.get(identity)
            if at is None:
                name, file, words = _facts(entry, networks)
                places[identity] = len(rows)
                rows.append({"name": name, "file": file, "a": None, "b": None, "words": words})
                at = places[identity]
            rows[at][letter] = round(float(entry["weight"]), 3)
    order = {(True, True): 0, (True, False): 1, (False, True): 2}
    return sorted(rows, key=lambda row: order[(row["a"] is not None, row["b"] is not None)])


def _facts(entry, networks) -> tuple:
    """``(name, file, trigger words)`` of a LoRA: the name its tag has, its file's, and what
    its card and LoRA Details' library say to write for it."""
    import mc_plus_loras

    found = mc_plus_loras.resolve(entry.get("file") or entry.get("name"), networks) \
        or mc_plus_loras.resolve(entry.get("name"), networks)
    if found is None:
        return str(entry["name"]), str(entry.get("file") or entry["name"]), []
    stem, lora = found
    return str(entry["name"]), mc_plus_loras.file_name(lora), trigger_words(stem, lora)


def trigger_words(stem: str, lora) -> list:
    """A LoRA's trigger words, as the Lora Viewer shows them. Never raises."""
    import mc_plus_loras

    try:
        import mc_lora_details
        import mc_lora_viewer

        card = mc_plus_loras.card(lora)
        item = {"name": stem, "filename": str(getattr(lora, "filename", "") or ""),
                "user_metadata": card, "metadata": getattr(lora, "metadata", None) or {}}
        details = mc_lora_details.gather(None, stem, item=item, hash_files=False)
        details = dict(details, activation=str(card.get("activation text") or ""))
        return [str(word)[:80] for word in mc_lora_viewer.triggers_of(details)][:6]
    except Exception:
        logger.debug("Model Chain: a LoRA's trigger words could not be read", exc_info=True)
        return []


# ------------------------------------------------------- what the model reads --


def _said(row: dict) -> str:
    import os

    name = os.path.splitext(row["file"])[0]
    strengths = " and ".join(f"{letter.upper()} at {row[letter]:g}" for letter in SIDES
                             if row[letter] is not None)
    words = f" -- {', '.join(row['words'][:4])}" if row["words"] else ""
    return f"- {name}: {strengths}{words}"


def _side_said(letter: str, side: dict) -> str:
    who = side["word"]
    if side["kind"] == PICTURE:
        who += f", made by @{side['macro']}" if side["job"] else ", by the settings it carries"
    return f"{letter.upper()} is {who}"


def block(compared: dict) -> str:
    """What goes with a message that asks for a compare, for its reply alone: the two
    sides' LoRAs, and that the reply is words -- the page puts the choosing under it."""
    import mc_plus_macros

    rows = compared.get("rows") or []
    lines = [
        "[LoRA compare]",
        f"{_side_said('a', compared['a'])}; {_side_said('b', compared['b'])}. Both are "
        f"{mc_plus_macros.FAMILIES.get(compared['family'], 'of one model')}. Under your reply "
        "the page shows the user both sides' LoRAs, and they choose there which to keep and at "
        "what strength.",
    ]
    for title, wanted in (("In both:", (True, True)), ("Only in A:", (True, False)),
                          ("Only in B:", (False, True))):
        mine = [row for row in rows if (row["a"] is not None, row["b"] is not None) == wanted]
        if mine:
            lines.append(title)
            lines += [_said(row) for row in mine]
    if not rows:
        lines.append("Neither has a LoRA.")
    lines.append("Reply in two or three short sentences, as yourself: what the two share, what "
                 "each one's own LoRAs add, and which you would keep for what the user wants. "
                 "Write no list and no table, never call a macro in this reply, and write no "
                 "LoRA tag: nothing runs until the user presses it.")
    return "\n".join(lines)


def words_alone(text) -> str:
    """A compare's reply as it is saved: any macro call the model wrote anyway taken out."""
    import mc_plus

    text = str(text or "")
    for call in reversed(mc_plus.calls(text)):
        start, end = call["span"]
        text = text[:start] + text[end:]
    text = re.sub(r"\n{3,}", "\n\n", mc_plus.TOOL_CALL.sub("", text)).strip()
    return text or WRITTEN


# ------------------------------------------------------------- what is chosen --


def _record(key, macro) -> dict:
    """The Forge macro ``macro`` names, by id or name: one of yours, or the thread's of a
    picture's settings."""
    import mc_plus_macros
    import mc_plus_objects

    wanted = str(macro or "").strip().lstrip("@")
    record = (mc_plus_macros.get(wanted) or mc_plus_objects.temporary(key, wanted)) if wanted else None
    if record is None:
        raise CompareRefused("That macro is gone.")
    if not _forge(record):
        raise CompareRefused(WANGP_SIDE.format(word="@" + record["name"]))
    return record


def read(raw, record: dict, known=(), networks=None) -> list:
    """The LoRAs a page chose, as they are kept: ``{name, file, weight, from}`` each, once
    each. ``known``: the LoRAs that may go whatever they are for -- the macro's and the
    compare's own; any other is refused as Send refuses it, one its model cannot load or
    Forge does not have. ``from``: ``a``, ``b`` or ``""`` for one added."""
    import mc_plus_loras

    if not isinstance(raw, list):
        raise CompareRefused("Those LoRAs could not be read.")
    networks = networks if networks is not None else mc_plus_loras._networks()
    allowed = {mc_plus_loras._identity(entry, networks) for entry in known or ()}
    chosen, seen = [], set()
    for entry in raw:
        name = str((entry or {}).get("name") or (entry or {}).get("file") or "").strip() \
            if isinstance(entry, dict) else ""
        if not name:
            raise CompareRefused("Those LoRAs could not be read.")
        try:
            weight = round(float(entry.get("weight")), 3)
        except (TypeError, ValueError):
            weight = float("nan")
        shown = mc_plus_loras._quoted_name(str(entry.get("file") or name)[:120])
        if not mc_plus_loras.MIN_WEIGHT <= weight <= mc_plus_loras.MAX_WEIGHT:
            raise CompareRefused(f"{shown}: a LoRA's strength is from {mc_plus_loras.MIN_WEIGHT:g} "
                                 f"to {mc_plus_loras.MAX_WEIGHT:g}.")
        found = mc_plus_loras.resolve(entry.get("file") or name, networks) \
            or mc_plus_loras.resolve(name, networks)
        if found is None:
            raise CompareRefused(f"Forge has no LoRA named {shown}: leave it out, or put its file "
                                 "back.")
        stem, lora = found
        kept = {"name": mc_plus_loras.tag_name(lora, stem), "file": mc_plus_loras.file_name(lora),
                "weight": weight, "from": entry.get("from") if entry.get("from") in SIDES else ""}
        identity = mc_plus_loras._identity(kept, networks)
        if identity in seen:
            continue
        if identity not in allowed:
            why = mc_plus_loras.misfit(lora, record.get("family") or "", stem, deep=True)
            if why:
                raise CompareRefused(mc_plus_loras._refused_for(kept["file"], why, record))
        seen.add(identity)
        chosen.append(kept)
    return chosen


def _plain(entries) -> list:
    return [{"name": one["name"], "file": one["file"], "weight": one["weight"]} for one in entries]


def _count(entries) -> str:
    return "no LoRAs" if not entries else f"{len(entries)} LoRA{'' if len(entries) == 1 else 's'}"


def _found(history, compare_id) -> tuple:
    """``(index, compared)`` of the message that asked for a compare, or ``(-1, None)``."""
    wanted = str(compare_id or "")
    for index, message in enumerate(history or ()):
        compared = getattr(message, "compare", None)
        if wanted and isinstance(compared, dict) and compared.get("id") == wanted:
            return index, compared
    return -1, None


def _known(key, record, compared, history, networks=None) -> list:
    import mc_plus_loras

    known = list(record.get("loras") or []) + mc_plus_loras.running(key, record, history, networks)
    for row in (compared or {}).get("rows") or ():
        known.append({"name": row["name"], "file": row["file"], "weight": 0.0})
    return known


def apply(key, macro, raw, history, *, compare: str = "", networks=None) -> dict:
    """``raw`` as what ``macro`` runs with in the thread from now on
    (:func:`mc_plus.choose_loras`). ``compare``: the compare they were chosen on, whose
    reply shows them. Answers ``{record, loras, said}``."""
    import mc_plus
    import mc_plus_loras

    record = _record(key, macro)
    index, compared = _found(history, compare)
    if compare and compared is None:
        raise CompareRefused("The message that asked for that compare is gone.")
    chosen = read(raw, record, _known(key, record, compared, history, networks), networks)
    mc_plus.choose_loras(key, record["id"], _plain(chosen), mc_plus_loras.spent_marker(history))
    if compared is not None:
        mc_plus.keep_lora_choice(key, compared["id"], {"picks": chosen, "macro_id": record["id"]})
    logger.info("Model Chain: Conversation+ macro @%s runs with %d LoRA(s) chosen for it in its "
                "conversation", mc_plus.logged(record["name"]), len(chosen))
    return {"record": record, "loras": chosen, "index": index, "compared": compared,
            "said": f"@{record['name']} uses {_count(chosen)} in this conversation now."}


def put_back(key, macro, history, *, compare: str = "") -> dict:
    """``macro`` running its own LoRAs in the thread again; the compare its choice was made
    on, open to choose again."""
    import mc_plus
    import mc_plus_loras

    record = _record(key, macro)
    mc_plus.clear_loras(key, record["id"], mc_plus_loras.spent_marker(history))
    if compare:
        mc_plus.keep_lora_choice(key, compare, None)
    logger.info("Model Chain: Conversation+ macro @%s runs with its own LoRAs again",
                mc_plus.logged(record["name"]))
    own = record.get("loras") or []
    return {"record": record, "loras": own,
            "said": f"@{record['name']} uses its own {_count(own)} again."
            if own else f"@{record['name']} has no LoRAs of its own, and uses none again."}


def save(key, macro, raw, history, *, compare: str = "", networks=None) -> dict:
    """``raw`` saved into ``macro`` as its own LoRAs, for every conversation."""
    import mc_plus
    import mc_plus_loras
    import mc_plus_macros

    record = _record(key, macro)
    if record.get("temporary"):
        raise CompareRefused(f"@{record['name']} is a picture's settings, for this conversation "
                             "alone: save them as a new macro.")
    _index, compared = _found(history, compare)
    chosen = read(raw, record, _known(key, record, compared, history, networks), networks)
    try:
        saved = mc_plus_macros.update(record["id"], {"loras": [
            {"name": one["name"], "weight": one["weight"]} for one in chosen]})
    except mc_plus_macros.Refused as said:
        raise CompareRefused(str(said))
    mc_plus.clear_loras(key, record["id"], mc_plus_loras.spent_marker(history))
    if compared is not None:
        mc_plus.keep_lora_choice(key, compared["id"], {"picks": chosen, "macro_id": record["id"]})
    logger.info("Model Chain: Conversation+ saved %d chosen LoRA(s) into @%s", len(chosen),
                mc_plus.logged(record["name"]))
    return {"record": saved, "loras": chosen,
            "said": f"@{saved['name']} keeps {_count(chosen)} now, in every conversation."}


def save_new(key, macro, raw, history, *, name: str = "", compare: str = "", networks=None,
             replace: bool = False) -> dict:
    """``macro`` with ``raw`` as its LoRAs saved as a new macro, under ``name`` or one
    chosen as Snapshot as macro chooses one; the one it is made of left as it is.
    ``replace``: in the place of the macro that has the name."""
    import mc_plus
    import mc_plus_macros

    record = _record(key, macro)
    _index, compared = _found(history, compare)
    chosen = read(raw, record, _known(key, record, compared, history, networks), networks)
    try:
        made = mc_plus_macros.copy_as(record, str(name or "").strip().lstrip("@").lower(), {
            "loras": [{"name": one["name"], "weight": one["weight"]} for one in chosen]}, replace=replace)
    except mc_plus_macros.Taken as said:
        refused = CompareRefused(f"{said} Save it again to replace that one.")
        refused.code = "taken"
        raise refused
    except mc_plus_macros.Refused as said:
        raise CompareRefused(str(said))
    logger.info("Model Chain: Conversation+ saved @%s, a new macro with %d chosen LoRA(s)",
                mc_plus.logged(made["name"]), len(chosen))
    return {"record": made, "loras": chosen,
            "said": f"Saved @{made['name']}, a new macro with {_count(chosen)}."}


# ------------------------------------------------------------------- the run --


def source_of(key, record: dict, compared=None, shown=None) -> dict | None:
    """What Apply & run runs again on ``record``: a compared picture it made, else its
    newest run in the thread, else the other picture's prompt, else its own. ``{prompt,
    inputs, changes, seed, wildcards, given, bbox}``; None when there is no prompt, or no
    reference picture for a MOSS Ref macro. ``shown``: as
    :func:`mc_plus_jobs.newest_run` takes it."""
    import mc_plus_jobs
    import mc_plus_layout
    import mc_plus_macros

    sides = [compared[letter] for letter in SIDES] if compared else []
    jobs = [mc_plus_jobs.get(side["job"]) for side in sides if side["job"]]
    jobs = [job for job in jobs if job and str(job.get("prompt") or "").strip()]
    mine = [job for job in jobs if job.get("macro_id") == record["id"]]
    newest = mine[0] if mine else mc_plus_jobs.newest_run(key, record["id"], shown)
    job = newest or (jobs[0] if jobs else None)
    found = {"prompt": "", "inputs": {}, "changes": {}, "seed": None, "wildcards": None,
             "given": "", "bbox": False}
    if job is not None:
        found.update(prompt=str(job.get("prompt") or "").strip(), seed=job.get("seed"),
                     inputs=mc_plus_jobs.named_inputs(job), given=str(job.get("given") or ""),
                     wildcards=job.get("wildcards"))
        if newest is not None:
            found["changes"] = dict(job.get("changes") or {})
    fixed = record["prompt"]["mode"] == mc_plus_macros.FIXED
    if not found["prompt"] and not fixed:
        found["prompt"] = _settings_prompt(key, record, sides)
    if not found["prompt"] and not fixed:
        return None
    layout = mc_plus_layout.read(found["prompt"])
    if layout is not None:
        if mc_plus_layout.takes_layout(record):
            found["bbox"] = True
        else:
            found["prompt"] = mc_plus_layout.described(layout)
    if record["kind"] == mc_plus_macros.REF and not (found["inputs"] or found["given"]):
        # Without its reference it would make a stranger.
        return None
    return found


def _settings_prompt(key, record: dict, sides) -> str:
    """The prompt a picture's settings hold, for a macro that has not run here: its own,
    the other picture's, or the one the macro was made with."""
    import mc_plus_macros
    import mc_plus_objects

    own = str((record.get("prompt") or {}).get("own") or "").strip()
    if own:
        return own
    for side in sides:
        if side["kind"] == PICTURE and not side["job"]:
            other = mc_plus_objects.temporary(key, side["macro_id"])
            prompt = str(((other or {}).get("prompt") or {}).get("own") or "").strip()
            if prompt:
                return prompt
    return mc_plus_macros.made_with(record)


NOT_RUN_HERE = ("Applied, and not run: @{name} has nothing here to run again yet. Ask for a picture "
                "with it.")


def run(key, record: dict, conversation, *, index: int = -1, compared=None, job: str = "") -> dict:
    """``record`` run with the LoRAs just chosen for it, the prompt and the seed as they
    were: on the card of ``job``, whose button was pressed; in the reply of a compare, at
    ``index`` after its message -- once more, where it has a run of this macro already;
    else on the newest run's card. Raises :class:`CompareRefused`."""
    import mc_plus_jobs

    try:
        if job:
            return mc_plus_jobs.again(job, thread=key.thread_id, keep_seed=True)
        if compared is not None and index >= 0:
            source = source_of(key, record, compared)
            if source is None:
                raise CompareRefused(NOT_RUN_HERE.format(name=record["name"]))
            here = mc_plus_jobs.run_in_reply(conversation, index + 1, record["id"])
            if here:
                return mc_plus_jobs.again(here, thread=key.thread_id, keep_seed=True)
            return mc_plus_jobs.add_run(key, record, index + 1, source)
        newest = mc_plus_jobs.newest_run(key, record["id"])
        if newest is None:
            raise CompareRefused(NOT_RUN_HERE.format(name=record["name"]))
        return mc_plus_jobs.again(newest["id"], thread=key.thread_id, keep_seed=True)
    except mc_plus_jobs.Refused as said:
        raise CompareRefused(f"Applied, and not run: {said}")


# ----------------------------------------------------------- what a page shows --


def _picture_url(record: str) -> str:
    """The small copy of a compared picture, by its record."""
    import mc_plus_jobs

    match = mc_plus_jobs.OUTPUT_RECORD.match(str(record or ""))
    if match:
        return mc_plus_jobs.output_url(match.group(1), int(match.group(2))) + "?small=1"
    if not record:
        return ""
    try:
        import mc_llm_attachments

        return mc_llm_attachments.serving_url(record, whole=False)
    except Exception:
        return ""


def _newest_picture(key, macro_id: str, jobs=None) -> str:
    """The small copy of the first picture of a macro's newest run in the thread, or ``""``."""
    import mc_plus_jobs

    job = mc_plus_jobs.newest_run(key, macro_id, jobs)
    made = [index for index, output in enumerate((job or {}).get("outputs") or [], start=1)
            if output.get("kind") == "image"]
    return mc_plus_jobs.output_url(job["id"], made[0]) + "?small=1" if made else ""


def lora_url(file: str) -> str:
    from urllib.parse import quote

    import mc_plus_api

    return f"{mc_plus_api.LORA_PICTURE_ROUTE}?name={quote(str(file or ''), safe='')}"


def _same(one, other, networks) -> bool:
    """Whether two lists are the same LoRAs at the same strengths, whatever their order."""
    import mc_plus_loras

    # Each file by every name it goes by, read once: a page asks this with every look.
    names = {}
    for stem, lora in mc_plus_loras._entries(networks):
        file = mc_plus_loras.file_name(lora).lower()
        for name in (str(getattr(lora, "alias", "") or ""), str(stem), file):
            names[name.lower()] = file

    def read_all(entries):
        found = {}
        for entry in entries or ():
            wanted = [str(entry.get(name) or "").lower() for name in ("file", "name")]
            file = next((names[name] for name in wanted if name in names), wanted[0] or wanted[1])
            found[file] = round(float(entry["weight"]), 3)
        return found

    return read_all(one) == read_all(other)


def view(key, compared: dict, history, jobs=None) -> dict:
    """A compare as its reply draws it: the sides, the rows with their pictures, the macros
    the choice can go to -- each with whether it can be run -- and what was chosen on it:
    ``chosen`` ``{picks, macro_id, state}``, ``state`` ``now`` while the macro runs with
    exactly those and ``before`` once it runs with others; None before anything was.
    ``jobs``: the ids of the jobs the thread's replies show, where the caller has them."""
    import mc_plus
    import mc_plus_loras
    import mc_plus_macros
    import mc_plus_objects

    networks = mc_plus_loras._networks()
    shown = {"id": compared["id"], "family": compared["family"],
             "label": mc_plus_macros.FAMILIES.get(compared["family"], ""), "targets": [], "chosen": None,
             "rows": [dict(row, url=lora_url(row["file"])) for row in compared["rows"]]}
    for letter in SIDES:
        side = compared[letter]
        shown[letter] = {"kind": side["kind"], "word": side["word"], "macro": side["macro"],
                         "macro_id": side["macro_id"], "what": side["what"],
                         # A macro is shown by the newest picture it made here.
                         "url": _picture_url(side["record"]) if side["kind"] == PICTURE
                         else _newest_picture(key, side["macro_id"], jobs)}
        if any(target["macro_id"] == side["macro_id"] for target in shown["targets"]):
            continue
        record = mc_plus_macros.get(side["macro_id"]) or mc_plus_objects.temporary(key, side["macro_id"])
        if not _forge(record):
            continue
        temporary = bool(record.get("temporary"))
        shown["targets"].append({
            "macro_id": record["id"], "macro": record["name"], "side": letter, "temporary": temporary,
            # A picture's settings are said by the picture: its macro's name is a file's.
            "word": f"{side['word']}'s settings" if temporary else "@" + record["name"],
            "runs": source_of(key, record, compared, jobs) is not None})
    choice = mc_plus.lora_choice(key, compared["id"])
    if isinstance(choice.get("picks"), list):
        record = mc_plus_macros.get(choice.get("macro_id")) \
            or mc_plus_objects.temporary(key, choice.get("macro_id"))
        now = _forge(record) and _same(choice["picks"], mc_plus_loras.running(key, record, history, networks),
                                       networks)
        shown["chosen"] = {"macro_id": str(choice.get("macro_id") or ""),
                           "picks": [dict(one, url=lora_url(one.get("file") or one.get("name")))
                                     for one in choice["picks"] if isinstance(one, dict)],
                           "state": "now" if now else "before"}
    return shown


def view_of(key, history, compare_id) -> dict | None:
    """The compare ``compare_id`` of a thread as its reply draws it now (:func:`view`), or
    None. Never raises."""
    try:
        _index, compared = _found(history, compare_id)
        return view(key, compared, history) if compared is not None else None
    except Exception:
        logger.debug("Model Chain: a LoRA compare could not be read", exc_info=True)
        return None


def with_compares(views: list, key, conversation) -> None:
    """Each message of yours that asked for a compare, with it beside its view
    (``lora_compare``), for the page to draw in the reply after it. Never raises."""
    import mc_plus

    messages = list(getattr(conversation, "messages", None) or ())
    jobs = None
    for shown, message in zip(views, messages):
        compared = getattr(message, "compare", None)
        if not isinstance(compared, dict):
            continue
        try:
            if jobs is None:
                jobs = {item for ids in mc_plus.reply_jobs(conversation).values() for item in ids}
            shown["lora_compare"] = view(key, compared, messages, jobs)
        except Exception:
            logger.debug("Model Chain: a LoRA compare could not be read", exc_info=True)


def current(key, history) -> dict | None:
    """The macro the room's LoRAs button opens, and how many LoRAs it runs with now:
    ``{macro, macro_id, count, chosen}`` -- the thread's pin when it is a Forge macro, else
    the Forge macro it ran last -- or None. Never raises."""
    try:
        import mc_plus
        import mc_plus_loras
        import mc_plus_macros

        pinned = mc_plus_macros.get(mc_plus.state(key).get("pin") or "")
        record = pinned if _forge(pinned) else mc_plus_loras.last_forge(key, history)
        if record is None:
            return None
        return {"macro": record["name"], "macro_id": record["id"],
                "count": len(mc_plus_loras.running(key, record, history)),
                "chosen": mc_plus_loras.chosen_for(key, record["id"]) is not None}
    except Exception:
        logger.debug("Model Chain: a thread's current macro could not be read", exc_info=True)
        return None


def viewer(key, macro, history, networks=None) -> dict:
    """The Lora Viewer of a macro in the conversation: ``{macro, macro_id, label, temporary,
    chosen, runs, loras, own}`` -- each LoRA ``{name, file, weight, from, words, url}``,
    ``from`` ``macro`` for one of its own and ``added`` for one it was given here."""
    import mc_plus_jobs
    import mc_plus_loras

    record = _record(key, macro)
    networks = networks if networks is not None else mc_plus_loras._networks()
    own = list(record.get("loras") or [])
    mine = {mc_plus_loras._identity(entry, networks) for entry in own}

    def shown(entry):
        name, file, words = _facts(entry, networks)
        return {"name": name, "file": file, "weight": round(float(entry["weight"]), 3), "words": words,
                "url": lora_url(file),
                "from": "macro" if mc_plus_loras._identity(entry, networks) in mine else "added"}

    return {"macro": record["name"], "macro_id": record["id"], "family": record["family"],
            "label": _label(record), "temporary": bool(record.get("temporary")),
            "chosen": mc_plus_loras.chosen_for(key, record["id"]) is not None,
            "runs": mc_plus_jobs.newest_run(key, record["id"]) is not None,
            "loras": [shown(entry) for entry in mc_plus_loras.running(key, record, history, networks)],
            "own": [shown(entry) for entry in own]}


def fits(family: str, networks=None) -> list:
    """The LoRAs a macro of ``family`` can load (:func:`mc_plus_loras.misfit`), for the Lora
    Viewer's add box: ``{name, tag, file, url}`` each, ``tag`` the name a prompt's tag has,
    by name."""
    import mc_plus_loras

    networks = networks if networks is not None else mc_plus_loras._networks()
    found = []
    for stem, entry in mc_plus_loras._entries(networks):
        file = mc_plus_loras.file_name(entry)
        if file and not mc_plus_loras.misfit(entry, family, str(stem)):
            found.append({"name": str(stem), "tag": mc_plus_loras.tag_name(entry, stem), "file": file,
                          "url": lora_url(file)})
    return sorted(found, key=lambda one: one["name"].casefold())[:mc_plus_loras.LIST_MAX]


# --------------------------------------------------- the page's list of what to name --


def offered(key, text, history=(), uploads=(), held=()) -> dict:
    """What can go beside what a message being written names already, for the page's list
    after ``@lora.compare``: ``{with, label, full, items}``. ``items``: your Forge macros,
    then the conversation's pictures that say their LoRAs, oldest first -- of the model of
    the one named already, ``with`` its word, when there is one -- each ``{name, kind, detail,
    family, url}``. ``full`` once two are named."""
    import mc_plus
    import mc_plus_attached
    import mc_plus_loras
    import mc_plus_macros

    text = str(text or "")
    attached = mc_plus_attached.candidates(uploads, history)
    family, first, count = "", "", len(uploads or ()) + len(held or ())
    pictures = _pictures(key, history)
    for match in re.finditer(r"@([a-z0-9][a-z0-9._-]*)", text, re.IGNORECASE):
        name = match.group(1).lower().rstrip(".")
        if name == WORD:
            continue
        one = next((each for each in pictures if each["name"] == name), None)
        record = None if one or name.split(".", 1)[0] in mc_plus.RESERVED else mc_plus.resolve(name)
        if one is None and not _forge(record):
            continue
        count += 1
        if not first:
            first, family = "@" + name, one["family"] if one else record["family"]
    if not first:
        for reference in held or ():
            one = next((each for each in pictures if each["name"] == f"image.{reference.get('number')}"),
                       None)
            if one:
                first, family = "@" + one["name"], one["family"]
                break
    named = {word.lower().rstrip(".") for word in re.findall(r"@([a-z0-9][a-z0-9._-]*)", text, re.I)}
    items = []
    for record in mc_plus_macros.catalog():
        if not _forge(record) or (family and record["family"] != family) or record["name"] in named:
            continue
        loras = mc_plus_loras.running(key, record, history)
        items.append({"name": record["name"], "kind": MACRO, "family": record["family"], "url": "",
                      "detail": ", ".join(part for part in (
                          "" if family else _label(record), _kind(record), _count(loras)) if part)})
    items += [one for one in pictures if (not family or one["family"] == family) and one["name"] not in named]
    return {"with": first, "label": mc_plus_macros.FAMILIES.get(family, ""), "full": count >= 2,
            "items": items, "attached": len(attached)}


def _pictures(key, history) -> list:
    """The conversation's pictures whose LoRAs can be read, oldest first: what Forge macros
    made, and pictures of yours that carry Forge's settings."""
    import mc_plus
    import mc_plus_attached
    import mc_plus_jobs
    import mc_plus_macros
    import mc_plus_objects

    found = {}
    for job in mc_plus_jobs.for_thread(key):
        record = mc_plus_macros.get(job.get("macro_id"))
        if not isinstance(job.get("ran_loras"), list) or not _forge(record):
            continue
        for output in job.get("outputs") or []:
            number = int(output.get("number") or 0)
            if number and output.get("kind") == "image":
                found[number] = {"name": f"image.{number}", "kind": PICTURE, "family": record["family"],
                                 "detail": f"By @{record['name']}, {_count(job['ran_loras'])}",
                                 "url": output["url"] + "?small=1"}
    numbers = mc_plus.state(key)["pictures"]
    for one in mc_plus_attached.candidates((), history):
        number = numbers.get(one.record)
        if not number or number in found or one.settings != mc_plus_attached.FORGE:
            continue
        peeked = mc_plus_objects._peeked("", one.name, mc_plus_objects.IMAGE,
                                         infotext=mc_plus_attached.text_of(one.file) or "")
        if not peeked or not peeked.get("family"):
            continue
        found[number] = {"name": f"image.{number}", "kind": PICTURE, "family": peeked["family"],
                         "detail": "Yours, by its settings", "url": _picture_url(one.record)}
    return [found[number] for number in sorted(found)][-LIST_MOST:]


__all__ = ["AT", "CompareRefused", "WORD", "apply", "block", "current", "finish", "fits", "labelled", "names_in",
           "offered", "plan", "put_back", "read", "rows_of", "run", "save", "save_new", "source_of",
           "view", "view_of", "viewer", "with_compares", "without", "words_alone"]
