"""``.new``: what a macro runs now in a Conversation+ thread, saved as a new macro of
yours (2026-12-12: "I also need a way to create a macro from an attached image. I think we
have a good notation, so please suggest a way to expand it for a create brand new"; then
"what if I want to take a macro from an uploaded attached image and add a lora all in the
same prompt? Or I load a macro from an image, and in another prompt, I add a LoRa, and I
want to save ... the current setup that's running as a brand new macro").

Written after a macro's name, with the new macro's name after it or none:

- ``@object.info.attach.cat.png.new`` and ``@object.info.attach.cat.png.new.krea.cats``: a
  picture or a video attached in the thread, by its name (:mod:`mc_plus_attached`), this
  message's own upload included;
- ``@object.info.cat.png.new``: a picture or a video of the objects folder
  (:mod:`mc_plus_objects`);
- ``@krea.photo.new.krea.photo2``: a macro of yours.

What is saved is what the macro runs now in the thread, by ``@NAME.update``'s rule
(:func:`mc_plus_loras.current_setup`): what its last run here used -- the size the call asked
for, its LoRAs, the settings the call changed and a seed it fixed -- with the LoRAs the
thread has added to it put in; the macro as it is, with those LoRAs, when it has not run
here. A picture's or a video's own prompt goes with it, so a call with no prompt makes
another as it was made. A name is chosen as Snapshot as macro chooses one when none is
given. The macro it is saved from is left as it was.

A message of ``.new``, ``@NAME.update`` and ``@forge.lora`` alone saves and sends nothing
(:func:`save_message`, the page's save of such a message): its LoRAs go into every macro
it saves. Everything is read and checked before anything is saved, so a refusal saves
nothing. Among other words it is refused at Send (:func:`refusal`), as ``.update`` is.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger("model_chain")

WORD = "new"
ATTACHED = "attached"
OBJECT = "object"
MACRO = "macro"
OK = "ok"
UNKNOWN = "unknown"

# A new macro's name, as a macro's name is (mc_plus_macros.NAME_RE) and ending in no dot,
# so a full stop that ends a sentence is never part of it.
_NAME = r"[a-z0-9](?:[a-z0-9._-]{0,46}[a-z0-9_-])?"
# Where a name can end: a space, a stop or a mark after it, or a full stop that ends a
# sentence -- as every other name in a message (mc_plus_attached._BOUNDARY).
_ENDS = r"(?=$|[\s,;:!?)\]}'\"`*]|\.(?![\w-]))"
TAIL = re.compile(r"\.new(?:\.(" + _NAME + r"))?" + _ENDS, re.IGNORECASE)
_WHOLE_TAIL = re.compile(r"\.new(?:\.(" + _NAME + r"))?", re.IGNORECASE)
# A macro of yours, written with its ".new": every character a macro's name takes.
_MACRO_AT = re.compile(r"(?<![\w@./-])@([a-z0-9][a-z0-9._-]*)", re.IGNORECASE)
# A LoRA's name begins so (mc_plus_loras): never a macro's, whatever a macro is called. A
# name of a picture's, a file's or a list's begins with a word of the conversation's,
# which no macro's name does (mc_plus.RESERVED).
_NOT_MACROS = ("forge.lora.",)
_BETWEEN = re.compile(r"[\s,;.]+")

ALONE = ("{written} saves a new macro and sends nothing to the model: send it alone in its "
         "message -- with @forge.lora, if the new macro is to have a LoRA.")
NOTHING = "Nothing in it names a macro to save."


class NewRefused(ValueError):
    """A ``.new`` that cannot be saved, with the status line's sentence. ``code``
    ``unknown_macro`` for a message that saves nothing at all, which the page then sends
    as words."""

    def __init__(self, message: str = "", code: str = "invalid_input"):
        super().__init__(message)
        self.code = code


@dataclass
class New:
    """One ``.new`` in a message: where it stands, as written, the macro, picture or file
    it saves from, and the name the new macro takes (``""`` for one chosen)."""

    start: int
    end: int
    written: str
    source: str
    form: str
    name: str = ""
    status: str = OK
    record: dict | None = field(default=None, repr=False)


# ------------------------------------------------------------- reading names --


def tail_at(text: str, at: int):
    """``(end, name)`` when ``text`` goes on at ``at`` with ``.new`` -- and the new macro's
    name after it, or ``""`` -- ending where a name can end; None otherwise."""
    match = TAIL.match(str(text or ""), at)
    if not match:
        return None
    return match.end(), (match.group(1) or "").lower()


def split_tail(word: str):
    """``(before, name)`` for a word that ends in ``.new`` and perhaps a name after it --
    the last such ``.new``, so what stands before it is the longest it can be; None for
    one that does not."""
    word = str(word or "")
    lower = word.lower()
    at = lower.rfind(".new")
    while at > 0:
        match = _WHOLE_TAIL.fullmatch(word, at)
        if match:
            return word[:at], (match.group(1) or "").lower()
        at = lower.rfind(".new", 0, at)
    return None


def names_in(text) -> bool:
    """Whether ``text`` may hold a ``.new`` at all (cheap)."""
    text = str(text or "")
    return "@" in text and ".new" in text.lower()


def _macro_ref(match, catalog) -> New | None:
    """A macro of yours ``@NAME.new`` names, or None: the longest name before a ``.new``
    that means one (:func:`mc_plus.resolve`: its own name, or the one macro it begins --
    ``@moss.new`` for ``moss.image``)."""
    import mc_plus

    token = match.group(1)
    while token.endswith("."):
        token = token[:-1]
    if not token or token.lower().startswith(_NOT_MACROS):
        return None
    splits = []
    lower = token.lower()
    at = lower.find(".new")
    while at > 0:
        whole = _WHOLE_TAIL.fullmatch(token, at)
        if whole:
            splits.append((token[:at], (whole.group(1) or "").lower()))
        at = lower.find(".new", at + 1)
    for source, name in sorted(splits, key=lambda split: len(split[0]), reverse=True):
        record = mc_plus.resolve(source, catalog)
        if record is not None:
            start = match.start()
            end = match.start(1) + len(token)
            return New(start, end, match.string[start:end], record["name"], MACRO, name, OK,
                       record)
    return None


def references(text, *, attached_names=(), object_names=None, catalog=None) -> list:
    """Every ``.new`` in ``text``, in order (:class:`New`): of an attachment of the thread's
    by its name (``unknown`` for a name none has), of a file of the objects folder
    (``unknown`` for one it does not hold), of a macro of yours. ``object_names``: the
    folder's listing, read when needed; ``catalog``: the macros, read when needed."""
    text = str(text or "")
    if not names_in(text):
        return []
    found, taken = [], []
    import mc_plus_attached
    import mc_plus_objects

    if mc_plus_attached.names_in(text):
        for ref in mc_plus_attached.references(text, attached_names):
            if getattr(ref, "new", False):
                found.append(New(ref.start, ref.end, ref.written, ref.name, ATTACHED,
                                 ref.new_name, OK if ref.status == mc_plus_attached.OK else UNKNOWN))
                taken.append((ref.start, ref.end))
    if mc_plus_objects.names_in(text):
        for ref in mc_plus_objects.references(text, object_names):
            if getattr(ref, "new", False):
                found.append(New(ref.start, ref.end, ref.written, ref.name, OBJECT,
                                 ref.new_name, OK if ref.status == mc_plus_objects.OK else UNKNOWN))
                taken.append((ref.start, ref.end))
    for match in _MACRO_AT.finditer(text):
        if any(start <= match.start() < end for start, end in taken):
            continue
        if catalog is None:
            import mc_plus_macros

            catalog = mc_plus_macros.catalog()
        ref = _macro_ref(match, catalog)
        if ref is not None:
            found.append(ref)
    return sorted(found, key=lambda ref: ref.start)


def refusal(text, *, catalog=None) -> str:
    """Why a message with a ``.new`` in it cannot be sent, or ``""``: it saves a macro and
    sends nothing, so the page saves it alone (:func:`save_message`)."""
    try:
        refs = references(text, object_names=[], catalog=catalog)
    except Exception:
        logger.debug("Model Chain: could not read a message's .new", exc_info=True)
        return ""
    return ALONE.format(written=refs[0].written) if refs else ""


# ----------------------------------------------------------------- saving --


def _spans_of_saves(text: str, news: list, update_names: list) -> list:
    """Where every ``.new``, ``@NAME.update`` of ``update_names`` and ``@forge.lora`` in
    ``text`` stands."""
    import mc_plus_loras

    spans = [(ref.start, ref.end) for ref in news]
    wanted = {name.lower() for name in update_names}
    for match in mc_plus_loras.UPDATE.finditer(text):
        if match.group(1).lower() in wanted:
            spans.append((match.start(), match.end()))
    if mc_plus_loras.names_in(text):
        spans.extend((ref.start, ref.end) for ref in mc_plus_loras.references(text))
    return spans


def alone(text: str, news: list, update_names: list) -> bool:
    """Whether ``text`` is its saves and its LoRAs and nothing else, the marks between
    them aside."""
    text = str(text or "")
    kept = []
    last = 0
    for start, end in sorted(_spans_of_saves(text, news, update_names)):
        if start < last:
            continue
        kept.append(text[last:start])
        last = end
    kept.append(text[last:])
    return not _BETWEEN.sub("", "".join(kept))


def _source(key, ref: New, attached) -> tuple:
    """``(record, token)``: the macro ``ref`` saves from -- the thread's macro of that
    picture or file when it has one, else one made of its settings now -- and the token of
    this message's upload it read, ``""`` for none. Raises :class:`NewRefused`."""
    import mc_plus_objects

    if ref.form == MACRO:
        return ref.record, ""
    # A name none of the thread's pictures has may still be the thread's own macro of one,
    # by the name its cards give it (object.info.attach.my-cat.png): macro_of asks first.
    try:
        return mc_plus_objects.macro_of(key, ref.source, attach=ref.form == ATTACHED,
                                        attached=attached)
    except mc_plus_objects.ObjectRefused as said:
        raise NewRefused(str(said))


def _of(record: dict, ref: New) -> str:
    """What a new macro is said to be made of: a picture's or a file's name, or a macro."""
    if ref.form == MACRO:
        return "@" + record["name"]
    return ref.source


def save_message(key, text, history, *, uploads=(), last_run=None, networks=None,
                 catalog=None, replace: bool = False) -> dict:
    """A message of ``.new``, ``@NAME.update`` and ``@forge.lora`` alone, saved: each
    ``.new`` a new macro of what its macro runs now in ``key``'s thread, each ``.update``
    its macro's last run, the message's LoRAs put into every macro it saves. Answers
    ``{saved, said, used}`` -- the names saved, the status line's sentence and the tokens
    of this message's uploads it read. Raises :class:`NewRefused` with the sentence: code
    ``unknown_macro`` for a message that saves nothing, which the page sends as words, and
    ``taken`` for a name a macro of yours has -- which ``replace``, the same message sent
    again, puts the new one in the place of.
    Everything is read and checked first: a refusal saves nothing."""
    import mc_plus
    import mc_plus_attached
    import mc_plus_loras
    import mc_plus_macros as macros

    text = str(text or "")
    history = list(history or ())
    attached = mc_plus_attached.candidates(uploads, history) \
        if mc_plus_attached.names_in(text) else []
    news = references(text, attached_names=[one.name for one in attached], catalog=catalog)
    updates = [name for name in mc_plus_loras.update_names(text) if mc_plus_loras.saves(name)]
    if not news and not updates:
        raise NewRefused(NOTHING, mc_plus_loras.UNKNOWN_MACRO)
    if not alone(text, news, updates):
        first = news[0].written if news else f"@{updates[0]}.update"
        raise NewRefused(ALONE.format(written=first) if news else
                         f"{first} saves the macro's last run into it and sends nothing to "
                         "the model: send it alone in its message.")
    # What each .new saves from, read now.
    sources, used = [], []
    for ref in news:
        record, token = _source(key, ref, attached)
        sources.append((ref, record))
        if token and token not in used:
            used.append(token)
    targets = [record for _ref, record in sources]
    updated = []
    for name in updates:
        # A name of yours means a macro of yours: one that means none is a macro of a file's
        # settings (mc_plus_loras.saves), the thread's alone.
        record = mc_plus.resolve(name)
        if record is None:
            raise NewRefused(f"@{name} is a macro of a file's settings, for this conversation "
                             f"alone: it cannot be saved into. @{name}.new saves it as a new macro.")
        updated.append(record)
    # The LoRAs the message adds: to every macro it saves, refused as Send refuses them.
    loras = None
    if mc_plus_loras.names_in(text):
        try:
            loras = mc_plus_loras.plan(key, text, named_records=targets + updated,
                                       networks=networks)
        except mc_plus_loras.LoraRefused as said:
            raise NewRefused(str(said))
    loras = loras or []

    def extra_for(record):
        return [{"name": entry["name"], "weight": entry["weight"]} for entry in loras
                if entry.get("macro_id") == record["id"]]

    # Every name the new macros take, and their room, checked before anything is saved.
    every = macros.catalog()
    taken = {record["name"] for record in every}
    replaced = {ref.name for ref, _record in sources if ref.name in taken} if replace else set()
    here = {record["name"] for record in updated}
    if len(every) + len(news) - len(replaced) > macros.MAX_MACROS:
        raise NewRefused(f"There are {len(every)} macros, and you can keep {macros.MAX_MACROS}: "
                         "delete one first.")
    for ref, _record in sources:
        # A name as it was read is a macro's (_NAME); these are the names it may not be.
        if not ref.name:
            continue
        if ref.name.split(".", 1)[0] in macros.RESERVED:
            raise NewRefused(f"@{ref.name.split('.', 1)[0]} names the conversation's pictures and "
                             "videos; choose another name.")
        if ref.name in here:
            raise NewRefused(f"This message saves @{ref.name} twice: give the new one another name.")
        if ref.name in taken and ref.name not in replaced:
            raise NewRefused(f"There is already a macro called @{ref.name}: send this again to "
                             "replace it, or give the new one another name.", "taken")
        here.add(ref.name)
    setups = []
    for ref, record in sources:
        try:
            setup = mc_plus_loras.current_setup(key, record, history, last_run=last_run,
                                                networks=networks, extra=extra_for(record))
        except mc_plus_loras.LoraRefused as said:
            raise NewRefused(str(said))
        setups.append((ref, record, setup))
    update_plans = []
    for record in updated:
        try:
            update_plans.append(mc_plus_loras.update_plan(key, record, history, last_run=last_run,
                                                          networks=networks,
                                                          extra=extra_for(record)))
        except mc_plus_loras.LoraRefused as said:
            raise NewRefused(str(said))
    # Saved: the macros updated, then the new ones.
    said, saved = [], []
    for plan in update_plans:
        try:
            found = mc_plus_loras.write_update(key, plan, history)
        except mc_plus_loras.LoraRefused as refused:
            raise NewRefused(" ".join(said + [str(refused)]))
        said.append(found["said"])
        saved.append(found["name"])
    for ref, record, setup in setups:
        try:
            made = macros.copy_as(record, ref.name, setup["changes"], replace=ref.name in replaced)
        except macros.Refused as refused:
            raise NewRefused(" ".join(said + [str(refused)]))
        saved.append(made["name"])
        parts = list(setup["said"])
        kept = made.get("loras") or []
        if setup["loras"] is not None:
            parts.append(f"{len(kept)} LoRA{'' if len(kept) == 1 else 's'}" if kept else "no LoRAs")
        joined = parts[0] if len(parts) == 1 else (", ".join(parts[:-1]) + " and " + parts[-1]
                                                    if parts else "")
        sentence = (f"Replaced @{made['name']} with {_of(record, ref)}" if ref.name in replaced
                    else f"Saved @{made['name']}, a new macro of {_of(record, ref)}")
        if joined:
            sentence += f": {joined}"
            if setup["loras"] is not None and kept:
                sentence += f" ({mc_plus_loras.words(kept)})"
        said.append(sentence + ".")
        logger.info("Model Chain: Conversation+ saved @%s, a new macro of @%s (%s)", made["name"],
                    mc_plus.logged(record["name"]),
                    ", ".join(part for part, present in (
                        ("its last run", setup["ran"]),
                        (f"{len(kept)} LoRA(s)", setup["loras"] is not None)) if present)
                    or "as it is")
    return {"saved": saved, "said": " ".join(said), "used": used}
