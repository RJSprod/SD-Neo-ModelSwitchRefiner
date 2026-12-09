"""Conversation+: a conversation whose model can make pictures and videos with your macros.

Asked for (2026-12-09), with LLM Studio's existing modes left as they are: the same local
model, in threads of their own, calling the user's macros (:mod:`mc_plus_macros`) to make
pictures in Forge and videos in WanGP and bringing them back into the conversation, five
ways at once (docs/28-conversation-plus.md):

A  name the macro (``@krea.portrait a woman by a window``) and it runs -- its guide goes
   with your message, so the model writes the prompt its model wants, once;
B  Ask first: the model proposes, a card waits for Run;
C  plain words: the model picks from your macros, and chains them ("make a picture, then
   animate it"); once it has picked, it is given the macro's guide and writes the final
   prompt ("the refine pass");
D  a macro with a fixed prompt, named, runs at once and the model is not asked at all;
E  pin a macro to the thread and every message iterates with it.

THE SYSTEM PROMPT CARRIES A LIST, NEVER A GUIDE. A Conversation+ thread's system prompt
ends with :func:`plus_note` -- the four kinds of request (a new image, an image edit, a new
video, a first frame to video), the macros for each by name and a few words, how a call is
written, and what to do when nothing fits: say so and suggest a Snapshot, never invent a
macro, ask for a picture that is missing. It is drawn from the list alone, so editing a
guide or a size moves nothing in it, and llama-server keeps the conversation cached from
one message to the next. Each guide travels only when its macro is used: appended to your
message for that request (A, E), or in the refine pass right after the model picks one
(B, C). Neither is saved in the thread.

THE PROTOCOL IS TEXT. A call is ``<macro name="NAME" picture="@image.3">the prompt</macro>``,
or ``<macro name="NAME"/>`` for a fixed prompt, in the reply as the model wrote it, so the
model reads its own earlier calls back and keeps to the form. Pictures are numbered in the
order they enter the thread (``[@image.N]`` before your message's text, as the model sees
it; ``@output.last``; ``@step.K`` within one reply's chain). When a job ends, its reply is
written once more -- its call's prompt as run, and a line saying what it made -- which the
model reads from then on. Results wait while a reply is being written into the thread.

Nothing here logs a prompt or a message.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import re
import threading
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "plus-threads.json"
JOBS_KEY = "plus_jobs"
"""Where a reply's jobs are kept in its conversation's ``extra``: by the digest of the
reply's text, as its thinking is (``mc_llm_thinking``)."""

RESERVED = ("image", "video", "output", "step")
MENTION = re.compile(r"(?<![\w@.])@([a-z0-9][a-z0-9._-]{0,47})(?![\w-])", re.IGNORECASE)
CALL = re.compile(r"<macro\b(?P<attrs>[^<>]*?)(?:/>|>(?P<body>.*?)</macro\s*>)",
                  re.IGNORECASE | re.DOTALL)
ATTR = re.compile(r"([a-z]+)\s*=\s*\"([^\"]*)\"", re.IGNORECASE)
REFERENCE = re.compile(r"^@(?:(image)\.(\d{1,4})|(output)\.last|(step)\.(\d{1,2}))$", re.IGNORECASE)
PICTURE_LABEL = "[@image.{n}]"
INPUTS = ("picture", "first", "last")
MAX_CALLS = 4

_lock = threading.RLock()


# --------------------------------------------------------------- thread state --


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def thread_key(character, thread_id) -> str:
    return f"{str(character or '').strip()}/{str(thread_id or '').strip()}"


def _read() -> dict:
    where = path()
    if not where.is_file():
        return {"threads": {}}
    try:
        from prompt_master.core.config import read_json

        data = read_json(where)
    except Exception:
        logger.warning("Model Chain: Conversation+'s thread list could not be read")
        return {"threads": {}}
    threads = data.get("threads") if isinstance(data.get("threads"), dict) else {}
    return {"threads": {str(name): value for name, value in threads.items() if isinstance(value, dict)}}


def _write(data: dict) -> None:
    from prompt_master.core.config import atomic_write_json

    atomic_write_json(path(), {"threads": data["threads"]})


def _blank() -> dict:
    return {"on": False, "ask_first": False, "pin": "", "pictures": {}, "next": 1, "videos": {},
            "next_video": 1}


def state(key) -> dict:
    """``{on, ask_first, pin}`` for a thread, and its pictures' numbers."""
    with _lock:
        found = _read()["threads"].get(thread_key(key.character, key.thread_id))
    shown = _blank()
    if found:
        shown.update({"on": bool(found.get("on")), "ask_first": bool(found.get("ask_first")),
                      "pin": str(found.get("pin") or "")[:48],
                      "pictures": dict(found.get("pictures") or {}),
                      "next": int(found.get("next") or 1),
                      "videos": dict(found.get("videos") or {}),
                      "next_video": int(found.get("next_video") or 1)})
    return shown


def threads_of(character) -> list:
    """The ids of ``character``'s Conversation+ threads."""
    prefix = str(character or "").strip() + "/"
    with _lock:
        found = _read()["threads"]
    return [name[len(prefix):] for name, value in found.items()
            if name.startswith(prefix) and value.get("on")]


def is_plus(key) -> bool:
    try:
        return bool(key is not None and key.valid and state(key)["on"])
    except Exception:
        logger.debug("Model Chain: could not read whether a thread is Conversation+", exc_info=True)
        return False


def set_state(key, *, on=None, ask_first=None, pin=None) -> dict:
    """Change a thread's Conversation+ switches. No revision: a thread file is not
    written, so a reply streaming meanwhile still saves (the emotions' rule)."""
    import mc_plus_macros

    if pin is not None and pin and mc_plus_macros.get(pin) is None:
        raise ValueError("There is no macro called @" + str(pin).lstrip("@") + ".")
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        if on is not None:
            found["on"] = bool(on)
        if ask_first is not None:
            found["ask_first"] = bool(ask_first)
        if pin is not None:
            found["pin"] = str(pin or "").lstrip("@").lower()[:48]
        data["threads"][name] = found
        _write(data)
    return state(key)


def forget(key) -> None:
    """A thread deleted: its switches and numbers go with it."""
    with _lock:
        data = _read()
        if data["threads"].pop(thread_key(key.character, key.thread_id), None) is not None:
            _write(data)


def carry(source, target) -> None:
    """A branch keeps its thread's Conversation+ switches and numbers."""
    with _lock:
        data = _read()
        found = data["threads"].get(thread_key(source.character, source.thread_id))
        if found:
            data["threads"][thread_key(target.character, target.thread_id)] = copy.deepcopy(found)
            _write(data)


# ----------------------------------------------------------- picture numbers --


def _number(key, field: str, counter: str, records) -> dict:
    records = [str(record) for record in records if record]
    with _lock:
        data = _read()
        name = thread_key(key.character, key.thread_id)
        found = data["threads"].get(name) or _blank()
        numbers = dict(found.get(field) or {})
        following = int(found.get(counter) or 1)
        changed = False
        for record in records:
            if record not in numbers:
                numbers[record] = following
                following += 1
                changed = True
        if changed:
            found[field], found[counter] = numbers, following
            data["threads"][name] = found
            _write(data)
        return {record: numbers[record] for record in records}


def number_pictures(key, records) -> dict:
    """``{record: N}`` for every picture ``records`` names, numbering the new ones in
    the order given. Numbers are kept: a picture keeps its number for the thread's life."""
    return _number(key, "pictures", "next", records)


def number_videos(key, records) -> dict:
    """``{record: N}`` for the videos a thread's jobs made, as :func:`number_pictures`."""
    return _number(key, "videos", "next_video", records)


def picture_record(key, number: int) -> str:
    """The record of picture ``@image.number`` in a thread, or ``""``."""
    for record, found in state(key)["pictures"].items():
        if found == number:
            return record
    return ""


def labelled(key, history) -> list:
    """``history`` as the model reads it in a Conversation+ thread: each of your
    messages that holds a picture begins with its number, ``[@image.N]``. Copies: the
    thread's own messages are never changed."""
    if not is_plus(key):
        return list(history)
    pictured = [message.image_path for message in history
                if getattr(message, "role", "") == "user" and getattr(message, "image_path", "")]
    numbers = number_pictures(key, pictured) if pictured else {}
    shown = []
    for message in history:
        record = getattr(message, "image_path", "") if getattr(message, "role", "") == "user" else ""
        if record and record in numbers:
            copied = copy.copy(message)
            copied.versions = list(message.versions)
            label = PICTURE_LABEL.format(n=numbers[record])
            copied.text = (label + " " + str(message.text or "")).strip()
            shown.append(copied)
        else:
            shown.append(message)
    return shown


# ------------------------------------------------------------- what is said --


def mentions(text) -> list:
    """The macros a message names, in order, each once: names that are macros."""
    import mc_plus_macros

    found = []
    for match in MENTION.finditer(str(text or "")):
        name = match.group(1).lower().rstrip(".")
        if name.split(".", 1)[0] in RESERVED:
            continue
        record = mc_plus_macros.get(name)
        if record is not None and record["name"] not in found:
            found.append(record["name"])
    return found


def calls(text) -> list:
    """The calls a reply makes: ``[{name, prompt, inputs, fixed}]``, at most four."""
    found = []
    for match in CALL.finditer(str(text or "")):
        attrs = {key.lower(): value.strip() for key, value in ATTR.findall(match.group("attrs") or "")}
        name = attrs.get("name", "").lstrip("@").lower()
        if not name:
            continue
        inputs = {slot: attrs[slot] for slot in INPUTS if REFERENCE.match(attrs.get(slot, ""))}
        body = match.group("body")
        found.append({"name": name[:48], "prompt": (body or "").strip()[:6000], "inputs": inputs,
                      "fixed": body is None, "span": match.span()})
        if len(found) >= MAX_CALLS:
            break
    return found


def kind_line(kind: str, records: list) -> str:
    import mc_plus_macros

    label = mc_plus_macros.KIND_LABELS[kind].lower()
    if kind in mc_plus_macros.NEEDS_PICTURE:
        label += " (needs a picture)"
    if not records:
        return f"- {label}: none"
    shown = []
    for record in records:
        words = mc_plus_macros.FAMILIES[record["family"]]
        if record["label"]:
            words += ": " + record["label"]
        if record["prompt"]["mode"] == mc_plus_macros.FIXED:
            words += "; fixed prompt"
        shown.append(f"@{record['name']} ({words})")
    return f"- {label}: " + ", ".join(shown)


def plus_note(key) -> str:
    """What a Conversation+ thread's system prompt ends with, or ``""`` for any other.

    Drawn from the list of macros alone -- names, kinds, labels, fixed or not -- and
    never a guide: see the module docstring."""
    if not is_plus(key):
        return ""
    import mc_plus_macros

    catalog = mc_plus_macros.catalog()
    lines = [
        "[Pictures and videos]",
        "In this conversation you can make pictures and videos with the user's macros. "
        "A macro runs when your reply calls it:",
        '<macro name="NAME">the prompt for its model</macro>',
        'A macro marked fixed prompt runs its own prompt: call it as <macro name="NAME"/>.',
        "When the user names a macro, how to prompt it comes with their message; when you "
        "choose one yourself, write a plain description and you will be asked for the "
        "final prompt with its guide.",
        "Pictures in this conversation are marked [@image.N]; @output.last is the newest "
        "picture a macro made. A macro that changes a picture takes it as "
        'picture="@image.N"; a video starts from first="@image.N" (and may end at '
        'last="@image.N"). Several calls in one reply run in order, and a later call can '
        'use an earlier one\'s picture as picture="@step.1".',
        "The four kinds of request, and the macros for each:",
    ]
    for kind in mc_plus_macros.KINDS:
        lines.append(kind_line(kind, [record for record in catalog if record["kind"] == kind]))
    lines.append(
        "When no macro fits what is asked, say so in a sentence and suggest making one: "
        "Snapshot as macro, in the Forge Assistant's menu on Txt2Img, Img2Img or WanGP. "
        "Never invent a macro or call one that is not listed. When a macro needs a picture "
        "and none was given or named, ask for one instead of calling it. Otherwise reply "
        "as you always do.")
    return "\n".join(lines)


def guide_block(record: dict) -> str:
    """A macro's guide, as it goes with your message for one request."""
    import mc_plus_macros

    kind = mc_plus_macros.KIND_LABELS[record["kind"]].lower()
    family = mc_plus_macros.FAMILIES[record["family"]]
    return (f"[How to prompt @{record['name']} ({family}, {kind})]\n"
            f"{record['guide'].strip()}\n"
            f'Call it as <macro name="{record["name"]}">the prompt</macro>.')


def refine_instruction(record: dict, draft: str) -> str:
    """The refine pass's question: the macro's guide, and the prompt drafted without it."""
    return (guide_block(record).rsplit("\n", 1)[0]
            + "\n\nYour first draft of its prompt was:\n" + str(draft or "").strip()
            + "\n\nWrite the final prompt for @" + record["name"] + ", following that guide. "
            "Reply with the prompt alone: no call, no quotes, nothing before or after it.")


def decide(key, history, target_kind: str) -> dict:
    """What a Conversation+ thread does with the message ``history`` ends on.

    ``named``: the macros it names, or the pinned one; ``guides``: their guides, for the
    request; ``canned``: the reply when every macro named has a fixed prompt (D, no
    model); ``refine`` and ``propose``: what a call in the reply does (B, C).
    """
    import mc_plus_macros

    found = {"plus": False, "named": [], "guides": "", "canned": None, "refine": False,
             "propose": False}
    if not is_plus(key):
        return found
    settings = state(key)
    found["plus"] = True
    last = history[-1] if history else None
    if last is None or getattr(last, "role", "") != "user":
        found["refine"] = True
        found["propose"] = settings["ask_first"]
        return found
    named = mentions(last.text)
    if not named and settings["pin"] and mc_plus_macros.get(settings["pin"]) is not None:
        named = [settings["pin"]]
    records = [mc_plus_macros.get(name) for name in named]
    records = [record for record in records if record is not None]
    found["named"] = [record["name"] for record in records]
    if not records:
        found["refine"] = True
        found["propose"] = settings["ask_first"]
        return found
    if all(record["prompt"]["mode"] == mc_plus_macros.FIXED for record in records):
        picture = ""
        if getattr(last, "image_path", ""):
            picture = "@image.%d" % number_pictures(key, [last.image_path])[last.image_path]
        lines = []
        for record in records:
            slot = "first" if record["kind"] == mc_plus_macros.FRAME_VIDEO else "picture"
            given = f' {slot}="{picture}"' if picture and record["kind"] in mc_plus_macros.NEEDS_PICTURE else ""
            lines.append(f'<macro name="{record["name"]}"{given}/>')
        found["canned"] = "\n".join(lines)
        return found
    found["guides"] = "\n\n".join(guide_block(record) for record in records
                                  if record["prompt"]["mode"] != mc_plus_macros.FIXED)
    return found


def with_guides(wire: list, guides: str) -> list:
    """``wire`` with ``guides`` after the text of its last message of yours."""
    if not guides:
        return wire
    for at in range(len(wire) - 1, -1, -1):
        message = wire[at]
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            wire[at] = dict(message, content=(content + "\n\n" + guides).strip())
        elif isinstance(content, list):
            parts = list(content)
            for index in range(len(parts) - 1, -1, -1):
                part = parts[index]
                if isinstance(part, dict) and part.get("type") == "text":
                    parts[index] = dict(part, text=(str(part.get("text") or "") + "\n\n" + guides).strip())
                    break
            else:
                parts.append({"type": "text", "text": guides})
            wire[at] = dict(message, content=parts)
        return wire
    return wire


# --------------------------------------------------------- a reply's jobs --


def digest(text) -> str:
    return hashlib.sha1(str(text or "").strip().encode("utf-8")).hexdigest()[:16]


def kept_jobs(conversation) -> dict:
    extra = getattr(conversation, "extra", None)
    found = extra.get(JOBS_KEY) if isinstance(extra, dict) else None
    return {key: [str(item) for item in value if isinstance(item, str)]
            for key, value in found.items() if isinstance(key, str) and isinstance(value, list)} \
        if isinstance(found, dict) else {}


def keep_jobs(conversation, text, job_ids, replace: str = "") -> None:
    """Keep ``job_ids`` with the reply ``text``, in the write that saves it; ``replace``
    is the reply's text before this write, whose jobs move with it. Drops what no
    reply has any more."""
    extra = getattr(conversation, "extra", None)
    if not isinstance(extra, dict):
        return
    found = kept_jobs(conversation)
    ids = list(found.pop(digest(replace), [])) if replace else []
    ids += [item for item in found.get(digest(text), []) if item not in ids]
    # New ones after those the reply has: a card drawn for Again comes last.
    ids += [str(item) for item in job_ids or [] if str(item) not in ids]
    if ids:
        found[digest(text)] = ids
    live = set()
    for message in getattr(conversation, "messages", None) or ():
        if getattr(message, "role", "") == "assistant":
            for version in getattr(message, "versions", None) or ():
                live.add(digest(version))
    found = {key: value for key, value in found.items() if key in live and value}
    if found:
        extra[JOBS_KEY] = found
    else:
        extra.pop(JOBS_KEY, None)


def with_jobs(views: list, conversation) -> None:
    """Each reply's jobs beside it (``plus_jobs``), for the page's cards. Never fails."""
    try:
        found = kept_jobs(conversation)
        if not found:
            return
        for view in views:
            if view.get("role") == "assistant":
                ids = found.get(digest(view.get("text")))
                if ids:
                    view["plus_jobs"] = list(ids)
    except Exception:
        logger.debug("Model Chain: could not read a conversation's jobs", exc_info=True)


# ------------------------------------------------------ your pictures, whole --

ORIGINALS_DIRNAME = "plus-originals"
"""Where a Conversation+ thread keeps each picture you send at the size you sent it.

A conversation keeps its pictures as the model is shown them -- JPEG, 640 pixels on
the long side (``prompt_master.imaging.preprocess``) -- which is no picture to edit.
A Conversation+ thread keeps the whole picture beside it, as PNG, named by its record,
so a macro that edits ``@image.N`` is handed what you sent."""


def originals_root() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / ORIGINALS_DIRNAME


def _original_path(record: str) -> Path:
    return originals_root() / (hashlib.sha256(str(record).encode("utf-8")).hexdigest()[:32] + ".png")


def keep_original(record: str, picture) -> None:
    """Keep ``picture`` whole beside the conversation's copy ``record``. Never fails
    the message: a picture kept only as the model sees it is still the picture."""
    if not record or picture is None:
        return
    try:
        destination = _original_path(record)
        if destination.is_file():
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        image = picture
        if getattr(image, "mode", "RGB") not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in getattr(image, "mode", "") else "RGB")
        image.save(partial, "PNG")
        partial.replace(destination)
    except Exception:
        logger.warning("Model Chain: a Conversation+ picture could not be kept at its own "
                       "size; macros are given the conversation's copy of it")


def picture_file(record: str):
    """The file a picture of the thread is read from for a macro: the whole picture
    kept beside it, else the conversation's copy, else None."""
    if not record:
        return None
    whole = _original_path(record)
    if whole.is_file():
        return whole
    import mc_llm_attachments

    return mc_llm_attachments.locate(record)


# ------------------------------------------------------- results in the reply --

RESULT = re.compile(r"\[(?:@image\.\d+|@video\.\d+|@[a-z0-9][a-z0-9._-]*)\b[^\]\n]{0,400}\]")


def result_line(job: dict) -> str:
    """What the reply says a job did, on a line of its own after its call: what the
    model reads back from then on."""
    name = "@" + str(job.get("macro") or "macro")
    state_ = job.get("state")
    if state_ == "done":
        made = []
        for output in job.get("outputs") or []:
            noun = "video" if output.get("kind") == "video" else "image"
            made.append(f"@{noun}.{int(output.get('number') or 0)}")
        if made:
            return f"[{', '.join(made)} made by {name}]"
        return f"[{name} made nothing]"
    said = " ".join(str(job.get("error") or job.get("status") or "").split())[:300].rstrip(".")
    said = said.replace("[", "(").replace("]", ")")
    if state_ == "failed":
        return f"[{name} did not run: {said}]" if said else f"[{name} did not run]"
    if state_ == "cancelled":
        return f"[{name} was cancelled]"
    if state_ == "dismissed":
        return f"[{name} was not run]"
    if state_ == "not_started":
        return f"[{name} was not started: {said}]" if said else f"[{name} was not started]"
    return ""


def _safe_prompt(prompt: str) -> str:
    return str(prompt or "").replace("<", "‹").replace(">", "›").strip()


def with_result(text: str, step: int, line: str, prompt: str = "") -> str:
    """``text`` with call ``step`` (1-based) given ``prompt`` as its words, when one
    was written for it, and ``line`` after it, after any result lines it has already.
    ``text`` unchanged when the reply has no such call."""
    found = calls(text)
    if not 1 <= int(step) <= len(found):
        return text
    call = found[int(step) - 1]
    start, end = call["span"]
    piece = text[start:end]
    if prompt and not call["fixed"]:
        match = CALL.match(piece)
        attrs = match.group("attrs") if match else ' name="%s"' % call["name"]
        piece = f"<macro{attrs.rstrip()}>{_safe_prompt(prompt)}</macro>"
    rest = text[end:]
    taken = 0
    while True:
        gap = re.match(r"[ \t]*\n?[ \t]*", rest[taken:])
        following = RESULT.match(rest, taken + (gap.end() if gap else 0))
        if not following:
            break
        taken = following.end()
    kept, after = rest[:taken], rest[taken:]
    if not line:
        return text[:start] + piece + rest
    joined = (kept.rstrip() + "\n" if kept.strip() else "\n") + line
    if after and not after.startswith("\n"):
        joined += "\n"
    return text[:start] + piece + joined + after


# --------------------------------------------------------- what is spoken --


class _Unspoken:
    """A reply's text as it is read aloud: its calls left out, as they arrive."""

    def __init__(self):
        self.held = ""
        self.inside = False

    def feed(self, text: str) -> str:
        self.held += str(text or "")
        said = []
        while self.held:
            if self.inside:
                close = re.search(r"</macro\s*>|/>", self.held, re.IGNORECASE)
                if close is None:
                    # Keep only what could still be the end of the call.
                    self.held = self.held[-12:]
                    return "".join(said)
                self.held = self.held[close.end():]
                self.inside = False
                continue
            at = self.held.lower().find("<macro")
            if at < 0:
                cut = self.held.rfind("<")
                if cut >= 0 and "<macro".startswith(self.held[cut:].lower()[:6]) \
                        and len(self.held) - cut < 6:
                    said.append(self.held[:cut])
                    self.held = self.held[cut:]
                    return "".join(said)
                said.append(self.held)
                self.held = ""
                break
            said.append(self.held[:at])
            self.held = self.held[at:]
            opened = re.match(r"<macro\b[^<>]*?(/>|>)", self.held, re.IGNORECASE)
            if opened is None:
                if len(self.held) > 2000:
                    said.append(self.held)
                    self.held = ""
                return "".join(said)
            self.held = self.held[opened.end():]
            self.inside = opened.group(1) == ">"
        return "".join(said)


def unspoken(text: str) -> str:
    """``text`` with its calls and result lines taken out: what is read aloud."""
    return RESULT.sub("", CALL.sub("", str(text or "")))


class QuietCalls:
    """A reply's speech turn that does not read its calls aloud. Everything else is
    the turn's own (its id, its cancel)."""

    def __init__(self, turn):
        self._turn = turn
        self._filter = _Unspoken()

    def add_text(self, delta: str) -> None:
        said = self._filter.feed(delta)
        if said:
            self._turn.add_text(said)

    def complete(self, whole: str = None) -> None:
        self._turn.complete(None if whole is None else unspoken(whole))

    def __getattr__(self, name):
        return getattr(self._turn, name)
