"""A conversation's pictures and videos, by number: ``@image.N`` and ``@video.N``.

Asked on 2026-12-09: "I need a new tool, something like @media where I can see a
list of media, that way I can choose to insert media from the current conversation
as apart of current reply ... Video takes up more space, I never want it to be apart
of that list of everything or even last... Once a video is generated, the only way
for the model to see it should be with the @media tool." Then: "I don't plan to have
any macro by the title of image. So I really wanted to reserve that for this use
case", "some sort of operation that I could do in line that says reanalyze this",
and "Yes, submit PRs for all of these and merge them all".

**Numbers.** Every thread numbers its pictures ``@image.N`` and its videos
``@video.N`` in the order they enter it -- yours, and in a Conversation+ thread what
its macros make -- and a number is kept for the thread's life (:mod:`mc_plus`'s
thread state, which a branch carries and a delete forgets). The page lists them on
``@media`` (both), ``@image`` and ``@video`` (:func:`listing`); picking one puts its
name in the message.

**A name attaches.** A message that carries no picture of its own and names
``@image.N`` or ``@video.N`` is sent with that picture or video (:func:`resolve`),
as if it had been attached again: the first one named, since a message shows the
model one picture or one video. A video a macro made is cut when it is first named
(its first twenty seconds, or the whole of a shorter one) and kept with the thread's
pictures, under the same number.

**A video is seen once.** A video is no part of the thread's *last picture or every
picture*: the model is shown it with the message it goes with, and that message's
reply -- regenerated, continued or sent again -- and after that the message carries
what the character wrote down about it (:mod:`mc_llm_video_descriptions`), or a line
saying a video was there when nothing was written. How the video went is chosen as
the message is sent and kept with it (``Message.shown_as``): looked at, because
nobody had described it; looked at again, because ``@video.N.again`` asked; or its
description in its place. :func:`as_sent` makes every prompt a thread builds say the
same, which is what keeps llama-server's cache of it.

Nothing here logs a message's words, a file's name or a description.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

LOOK = "look"
AGAIN = "again"
DESCRIPTION = "description"
SHOWN_AS = (LOOK, AGAIN, DESCRIPTION)

IMAGE = "image"
VIDEO = "video"

REFERENCE = re.compile(r"(?<![\w@./-])@(image|video)\.(\d{1,4})(\.again)?(?!\w)(?!\.info(?![\w-]))",
                       re.IGNORECASE)
"""A picture or video of the conversation named in a message: ``@image.3``,
``@video.2``, ``@video.2.again``. Not inside a word or an address, and not
``@image.3.info`` (:data:`INFO_REFERENCE`), which sends its settings and not itself."""

INFO = "info"
INFO_REFERENCE = re.compile(r"(?<![\w@./-])@(image|video)\.(\d{1,4})\.info(?![\w-])", re.IGNORECASE)
"""``@image.3.info`` and ``@video.2.info``: the settings a picture or video of the
conversation was made with, as words and a macro of them, the picture or video itself not
sent (2026-12-14: "i want the LLM to read a videos prompt and settings ... i dont want it
to analyze the video frames, just its content"; "Do we have a @image.N.info as well, so
the image is not reread? I'd like that for consistency"). Read by
:mod:`mc_plus_objects`."""

LABEL = re.compile(r"^(?:\[@(?:image|video)\.\d{1,4}\](?: \[@image\.\d{1,4}\])*"
                   r"|\[picture \d{1,2}: @image\.\d{1,4}\](?: \[picture \d{1,2}: @image\.\d{1,4}\])*)")
"""The numbers a Conversation+ thread puts before a message's pictures (:mod:`mc_plus`):
one, or one a picture of several -- ``[picture 1: @image.12] [picture 2: @image.15]``."""

LIST_WORDS = ("media", IMAGE, VIDEO)
"""What opens the page's list: ``@media`` for both, ``@image`` and ``@video``."""

MOST_LISTED = 60


class MediaRefused(ValueError):
    """A name that cannot be attached, in a sentence for the page."""


# ------------------------------------------------------------------ names --


def references(text) -> list:
    """Every picture and video ``text`` names, in order: ``{kind, number, again, word}``."""
    found = []
    for match in REFERENCE.finditer(str(text or "")):
        kind = match.group(1).lower()
        found.append({"kind": kind, "number": int(match.group(2)),
                      "again": kind == VIDEO and bool(match.group(3)),
                      "word": match.group(0)})
    return found


def info_references(text) -> list:
    """Every ``@image.N.info`` and ``@video.N.info`` in ``text``, in order:
    ``{kind, number, word, start, end}``."""
    found = []
    for match in INFO_REFERENCE.finditer(str(text or "")):
        found.append({"kind": match.group(1).lower(), "number": int(match.group(2)),
                      "word": match.group(0), "start": match.start(), "end": match.end()})
    return found


def names_info(text) -> bool:
    """Whether ``text`` names a picture's or a video's settings (cheap)."""
    text = str(text or "")
    return ".info" in text.lower() and INFO_REFERENCE.search(text) is not None


def named(text) -> dict | None:
    """The first picture or video ``text`` names -- what a message with no picture of
    its own is sent with -- or ``None``."""
    found = references(text)
    return found[0] if found else None


# ---------------------------------------------------------------- numbers --


def _state(key) -> dict:
    import mc_plus

    return mc_plus.state(key)


def number_of(key, record: str, video: bool) -> int:
    """The thread's number for ``record``, given one now if it has none."""
    import mc_plus

    numbering = mc_plus.number_videos if video else mc_plus.number_pictures
    return numbering(key, [record])[record]


def records_of(key, kind: str, number: int) -> list:
    """The records that carry ``@kind.number`` in a thread, oldest first."""
    state = _state(key)
    numbers = state.get("videos" if kind == VIDEO else "pictures") or {}
    return [record for record, found in numbers.items() if found == number]


def copies(key, record: str) -> list:
    """``record`` and every other record carrying its ``@image.N`` in a thread -- a
    picture a macro made and the copy kept as a message named it -- oldest first;
    ``[record]`` when it has no number. Numbers nothing, so a thread that numbers no
    pictures is left as it is."""
    record = str(record or "")
    try:
        numbers = _state(key).get("pictures") or {}
    except Exception:
        return [record]
    number = numbers.get(record)
    if number is None:
        return [record]
    return [each for each, found in numbers.items() if found == number] or [record]


def keep_upload(picture, key, conversation=None) -> str:
    """Keep a picture uploaded into ``key``'s conversation: the record its message carries
    (:func:`mc_llm_attachments.store_upload`). What the conversation holds already is what
    ``conversation``'s messages carry and what any thread of its family has numbered -- a
    picture a macro made there among them, uploaded from the file it was saved to."""
    import mc_llm_attachments

    held = set()
    scope = str(key.thread_id)
    for message in getattr(conversation, "messages", None) or ():
        held.update(records_in(message))
    try:
        import mc_plus

        for thread in mc_plus.family(key):
            held.update(_state(type(key)(character=key.character, thread_id=thread)).get("pictures") or {})
        scope = mc_plus.roots(key.character).get(key.thread_id) or scope
    except Exception:
        logger.debug("Model Chain: could not read which pictures a conversation holds",
                     exc_info=True)
    return mc_llm_attachments.store_upload(picture, key.character, held, scope)


def records_by_number(key, kind: str) -> dict:
    """``{N: [records]}`` for every ``@kind.N`` of a thread, each list oldest first: one
    reading of the thread's numbers for many lookups (:func:`records_of`'s)."""
    found = {}
    numbers = _state(key).get("videos" if kind == VIDEO else "pictures") or {}
    for record, number in numbers.items():
        found.setdefault(number, []).append(record)
    return found


def number_history(key, messages) -> None:
    """Number every picture and video of yours in a thread, in the order they came:
    what a thread written before this numbering gets the first time it is listed."""
    import mc_plus

    pictures, videos = [], []
    for message in messages or ():
        for record in _records(message):
            (videos if _meta(record) is not None else pictures).append(record)
    if pictures:
        mc_plus.number_pictures(key, pictures)
    if videos:
        mc_plus.number_videos(key, videos)


def _record(message) -> str:
    if getattr(message, "role", "") != "user":
        return ""
    return str(getattr(message, "image_path", "") or "")


def _records(message) -> list:
    """Every picture a message of yours keeps, first to last (``Message.more_images``
    after the first), or none."""
    first = _record(message)
    if not first:
        return []
    more = getattr(message, "more_images", None) or ()
    return [first] + [str(entry.get("path") or "") for entry in more
                      if isinstance(entry, dict) and entry.get("path")]


def records_in(message) -> list:
    """Every picture or video a message of yours carries, first to last."""
    return _records(message)


GIVEN = "given_media"
"""What a copy as sent that no longer carries its message's pictures or video keeps of
them (:func:`records_given`)."""


def records_given(message) -> list:
    """Every picture or video a message of yours came with, first to last -- also on a
    copy as sent that carries it no longer (an earlier video as a line, an earlier
    picture as its number): what its words and the notes in play are read by."""
    found = _records(message)
    if found or getattr(message, "role", "") != "user":
        return found
    return [str(record) for record in getattr(message, GIVEN, None) or () if record]


def keep_given(made, message) -> None:
    """Keep on ``made``, a copy of ``message`` about to lose its pictures, what they were."""
    given = records_given(message)
    if given:
        setattr(made, GIVEN, given)


def record_is_video(record: str) -> bool:
    """Whether a picture a message carries (:func:`records_in`) is a video's sheet."""
    return _meta(record) is not None


def _meta(record: str) -> dict | None:
    if not record:
        return None
    try:
        import mc_llm_video

        return mc_llm_video.meta_of(record)
    except Exception:
        logger.debug("Model Chain: could not read whether a picture is a video's", exc_info=True)
        return None


def video_meta(message) -> dict | None:
    """What a message of yours says about the video it carries, or ``None``."""
    return _meta(_record(message))


def is_video(message) -> bool:
    return video_meta(message) is not None


# --------------------------------------------------------- what is shown --


def ends_on_reply(history) -> bool:
    """Whether ``history`` ends on a reply: the exchange your last message began is
    over, so the next prompt built from it -- a new message's -- has that message's
    video as what was written down about it (``as_sent(spent=True)``)."""
    history = list(history or ())
    return bool(history) and getattr(history[-1], "role", "") == "assistant"


def last_user(history) -> int | None:
    """The index of the last message of yours in ``history``, or ``None``."""
    for index in range(len(history) - 1, -1, -1):
        if getattr(history[index], "role", "") == "user":
            return index
    return None


def carried(history) -> int | None:
    """The message whose video a request built from ``history`` carries: your last
    message, when it has a video and was not sent with its description. ``None``."""
    index = last_user(history)
    if index is None:
        return None
    message = history[index]
    if video_meta(message) is None:
        return None
    if getattr(message, "shown_as", "") == DESCRIPTION:
        return None
    return index


def description_for(character: str, message) -> dict | None:
    """``character``'s description of the video ``message`` carries, or ``None``."""
    meta = video_meta(message)
    if meta is None:
        return None
    try:
        import mc_llm_video
        import mc_llm_video_descriptions as library

        return library.find(mc_llm_video.identity(_record(message), meta), character)
    except Exception:
        logger.debug("Model Chain: could not read the video description library", exc_info=True)
        return None


def _span(meta: dict) -> str:
    import mc_llm_video

    return mc_llm_video.span_words(meta)


def _length(meta: dict) -> str:
    try:
        seconds = float(meta.get("seconds") or 0.0)
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds <= 0:
        return ""
    return f"{seconds:.0f} s" if seconds >= 10 else f"{seconds:.1f} s".replace(".0 s", " s")


def _where(meta: dict) -> str:
    parts = [part for part in (_length(meta), _span(meta)) if part]
    return f" ({', '.join(parts)})" if parts else ""


def header(meta: dict) -> str:
    """What goes before a video the model is shown: where it is in its video, and,
    for a clip stamped with its times, where to read them (:func:`mc_llm_video.stamp`)."""
    clock = (" Each frame shows its time in the video in its top-left corner."
             if meta.get("clock") else "")
    return f"[A video{_where(meta)}.{clock}]"


def remembered(meta: dict, text: str, again: bool = False) -> str:
    """A video's place in a later message: what the character wrote down about it.
    ``again``: a video attached again that the character had watched before, sent
    as its description."""
    words = str(text or "").strip()
    if again:
        return f"[A video you watched before{_where(meta)}. What you saw then:\n{words}]"
    return f"[A video was shown here{_where(meta)}. What you saw:\n{words}]"


def forgotten(meta: dict) -> str:
    """A video's place when nothing was written down about it."""
    return f"[A video was shown here{_where(meta)}. You kept no description of it.]"


def reference(word: str) -> str:
    """An earlier video in a Conversation+ thread: one line in its place, whatever was
    written down about it (as ``mc_llm_picture_notes.reference_line`` is a picture's)."""
    return f"[{word} was shown here]" if word else "[A video was shown here]"


def video_note(key, word: str, character: str) -> str:
    """What ``character`` wrote down about ``word`` (``@video.N``) of ``key``'s thread,
    whole, for while it is in play or looked up; a line saying nothing was, or ``""`` for
    a video the thread does not have."""
    match = re.fullmatch(r"@video\.(\d{1,5})", str(word or "").strip(), re.IGNORECASE)
    if not match:
        return ""
    word = f"@video.{int(match.group(1))}"
    for record in records_of(key, VIDEO, int(match.group(1))):
        meta = _meta(record)
        if meta is None:
            continue
        try:
            import mc_llm_video
            import mc_llm_video_descriptions as library

            found = library.find(mc_llm_video.identity(record, meta), character)
        except Exception:
            logger.debug("Model Chain: could not read the video description library",
                         exc_info=True)
            found = None
        text = str((found or {}).get("text") or "").strip()
        if text:
            return f"[What you saw of {word}{_where(meta)}:\n{text}]"
        return f"[You kept no description of {word}{_where(meta)}.]"
    return ""


def _is_plus(key) -> bool:
    try:
        import mc_plus

        return mc_plus.is_plus(key)
    except Exception:
        return False


# ------------------------------------------------------ what a macro made --

OUTPUT_RECORD = re.compile(r"^plus:(j[0-9a-f]{16}):(\d{1,3})$")
"""What a macro made, as a thread numbers it (:data:`mc_plus_jobs.OUTPUT_PREFIX`)."""


def made_by(key, kind: str, number: int) -> dict | None:
    """What made ``@kind.number`` of ``key``'s thread when a macro did: ``{word, macro,
    prompt}`` -- the prompt the model wrote for it as it ran, never the macro's literals,
    which are the macro's and not the model's (2026-12-10: "when an image is attached,
    so should be its prompt llm used to create it (not the literals)"). ``None`` for a
    picture of yours, or one whose job is no longer kept."""
    try:
        import mc_plus_jobs
    except Exception:
        return None
    for record in records_of(key, kind, int(number)):
        match = OUTPUT_RECORD.match(str(record or ""))
        if not match:
            continue
        job = mc_plus_jobs.get(match.group(1))
        prompt = str((job or {}).get("prompt") or "").strip()
        if not prompt:
            continue
        return {"word": f"@{kind}.{int(number)}", "macro": str(job.get("macro") or ""),
                "prompt": prompt}
    return None


def made_line(made) -> str:
    """The line a message's picture or video brings with it when a macro made it, in
    every prompt the thread builds (:func:`as_sent`) -- in a Conversation+ thread with
    your last message, and with a later one while it is in play (2026-12-19); ``""`` for
    anything else."""
    if not isinstance(made, dict):
        return ""
    prompt = str(made.get("prompt") or "").strip()
    if not prompt:
        return ""
    word = str(made.get("word") or "").strip() or "This picture"
    macro = str(made.get("macro") or "").strip()
    by = f" by @{macro}" if macro else " by a macro"
    return f"[{word} was made{by} from this prompt: {prompt}]"


def made_lines(message) -> list:
    """The line each of a message's pictures brings when a macro made it, first to
    last (:func:`made_line`): the message's own, then its later pictures'."""
    lines = [made_line(getattr(message, "made_from", None))]
    for entry in getattr(message, "more_images", None) or ():
        if isinstance(entry, dict):
            lines.append(made_line(entry.get("made_from")))
    return [line for line in lines if line]


def _joined(*lines) -> str:
    return "\n".join(line for line in lines if line)


PARTS = "prompt_parts"
"""What a copy as sent keeps of the lines put into its words, for the token bar."""

VIDEO_WORD = re.compile(r"\[@video\.(\d{1,4})\]")


def noted(made, original, parts) -> None:
    """Keep on ``made``, a copy as sent, each line put into its words and the picture or
    video it is about: ``{kind, word, text}``, ``kind`` one of ``note``, ``finding`` and
    ``video`` -- what Conversation+'s token bar counts apart from the words
    (:mod:`mc_llm_prompt_parts`). The original's own come first, in a list of its own."""
    kept = list(getattr(original, PARTS, None) or ())
    kept.extend({"kind": kind, "word": str(word or ""), "text": text}
                for kind, word, text in parts if text)
    setattr(made, PARTS, kept)


def _made_parts(message) -> list:
    """``(word, line)`` for each of a message's pictures a macro made (:func:`made_line`)."""
    found = [((getattr(message, "made_from", None) or {}).get("word", "")
              if isinstance(getattr(message, "made_from", None), dict) else "",
              made_line(getattr(message, "made_from", None)))]
    for entry in getattr(message, "more_images", None) or ():
        if isinstance(entry, dict):
            made = entry.get("made_from")
            found.append((made.get("word", "") if isinstance(made, dict) else "", made_line(made)))
    return [(word, line) for word, line in found if line]


def made_kept(history) -> dict:
    """``{word: line}`` for each picture or video a macro made that a message of yours in
    ``history`` carried, from what the message kept (``Message.made_from``): the prompt
    still there when its job is no longer kept (:func:`made_by`)."""
    found = {}
    for message in history or ():
        if getattr(message, "role", "") != "user":
            continue
        for word, line in _made_parts(message):
            if word and word not in found:
                found[word] = line
    return found


def _video_word(message) -> str:
    """The number a Conversation+ thread gave a message's video, as ``@video.N``, or ``""``."""
    found = VIDEO_WORD.search(str(getattr(message, "text", "") or ""))
    return f"@video.{found.group(1)}" if found else ""


def _with_words(message, prefix: str, keep_media: bool):
    """A copy of ``message`` with ``prefix`` before its words -- after the number a
    Conversation+ thread puts first -- and, unless ``keep_media``, no picture."""
    made = copy.copy(message)
    made.versions = list(getattr(message, "versions", None) or [""])
    text = str(getattr(message, "text", "") or "")
    label = LABEL.match(text)
    if label:
        rest = text[label.end():].lstrip()
        words = f"{label.group(0)} {prefix}" + (f"\n{rest}" if rest else "")
    else:
        words = prefix + (f"\n{text}" if text.strip() else "")
    made.text = words
    if not keep_media:
        keep_given(made, message)
        made.image_path = ""
        made.image = ""
        made.image_name = ""
    # Already as sent: a history passed through :func:`as_sent` twice -- a reading
    # that plans its window from one -- is changed once.
    made.media_shown = True
    return made


def as_sent(key, history, spent: bool = False) -> list:
    """``history`` as every prompt of the thread sends it: the video your last message
    carries, with a line saying where it is in its video; every other video as what
    the character wrote down about it, or a line saying one was there; and a picture
    or video a macro made, with the prompt it was made from (:func:`made_line`).
    Copies: the thread's own messages are never changed. In a Conversation+ thread
    (2026-12-19) every other video is its number alone (:func:`reference`) and only your
    last message keeps a made prompt: the rest go with a message while in play.

    ``spent`` treats the last message's video as a later message's: the prompt the
    thread's next message will begin with, read ahead after a description is written
    (``mc_llm_conversation_ops._describe``).
    """
    history = list(history or ())
    if not history:
        return history
    character = str(getattr(key, "character", "") or "")
    going = None if spent else carried(history)
    # In a Conversation+ thread (2026-12-19: "I don't want every note from the conversation
    # to be in the cache. I want the reference to the note") only the message being
    # answered keeps the prompt its pictures were made from, and an earlier video is its
    # number alone: what was written down about it goes with a message while it is in
    # play (``mc_llm_picture_notes._with_in_play``), or when the model looks it up.
    plus = _is_plus(key)
    answered = None if spent else last_user(history)
    shown = []
    for index, message in enumerate(history):
        if getattr(message, "media_shown", False):
            shown.append(message)
            continue
        lines = (_made_parts(message) if _record(message) and not (plus and index != answered)
                 else [])
        made = _joined(*(line for _, line in lines))
        # Each line kept with what it is about, for the token bar (noted).
        about = [("note", word, line) for word, line in lines]
        meta = video_meta(message)
        if meta is None:
            if made:
                copied = _with_words(message, made, keep_media=True)
                noted(copied, message, about)
                shown.append(copied)
            else:
                shown.append(message)
            continue
        if index == going:
            copied = _with_words(message, _joined(made, header(meta)), keep_media=True)
            noted(copied, message, about + [("video", _video_word(message), header(meta))])
            shown.append(copied)
            continue
        if plus and index != answered:
            words = reference(_video_word(message))
        else:
            found = description_for(character, message)
            words = (remembered(meta, found["text"],
                                again=getattr(message, "shown_as", "") == DESCRIPTION)
                     if found else forgotten(meta))
        copied = _with_words(message, _joined(made, words), keep_media=False)
        noted(copied, message, about + [("video", _video_word(message), words)])
        shown.append(copied)
    return shown


def decide(character: str, meta: dict | None, record: str = "", again: bool = False) -> str:
    """How a video about to be sent reaches the model (``Message.shown_as``): looked at
    again when asked (``.again``, the trimmer's Watch it again), its description when
    ``character`` has one, else looked at. ``""`` for no video."""
    if meta is None:
        return ""
    if again:
        return AGAIN
    return DESCRIPTION if described(character, meta, record) is not None else LOOK


def described(character: str, meta: dict | None, record: str = "") -> dict | None:
    """``character``'s description of the clip ``meta`` (kept as ``record``, or not kept
    yet), or ``None``."""
    if meta is None:
        return None
    try:
        import mc_llm_video
        import mc_llm_video_descriptions as library

        return library.find(mc_llm_video.identity(record, meta), character)
    except Exception:
        logger.debug("Model Chain: could not read the video description library", exc_info=True)
        return None


def character_of(thread_id: str) -> str:
    """The character a thread belongs to, found by its id among the chats' folders;
    ``""`` when no folder has it. For a page that knows the thread and not its
    character (LLM Studio's trimmer)."""
    from prompt_master.chat.characters import safe_stem

    import json

    wanted = safe_stem(str(thread_id or ""))
    if not wanted:
        return ""
    try:
        import mc_llm_conversation_service as service

        root = Path(service.chats().directory)
        for found in root.glob(f"*/{wanted}.json"):
            try:
                data = json.loads(found.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and str(data.get("id") or "") == str(thread_id):
                return str(data.get("character") or "")
    except Exception:
        logger.debug("Model Chain: could not find a thread's character", exc_info=True)
    return ""


def described_for(character: str, record: str) -> dict | None:
    """``character``'s description of the video kept as ``record``, or ``None``."""
    meta = _meta(record)
    if meta is None:
        return None
    try:
        import mc_llm_video
        import mc_llm_video_descriptions as library

        return library.find(mc_llm_video.identity(record, meta), character)
    except Exception:
        return None


# -------------------------------------------------------- a name attached --


@dataclass
class Found:
    """What a message naming a picture or video is sent with."""

    kind: str
    number: int
    word: str
    again: bool = False
    record: str = ""
    """A record already kept with the character's pictures, put on the message."""
    picture: object = None
    """The bytes of a picture a macro made, kept with the character's pictures as the
    message is saved."""
    clip: object = None
    """A clip cut from a video a macro made, kept as the message is saved."""
    alias: str = ""
    """The record the number was first given to (a macro's output), which the kept
    picture or clip shares its number with."""
    meta: dict | None = field(default=None)
    source: object = None
    """The thread it is from when that is another thread of the character's (a hold in
    the Gallery): its number is that thread's, and it is numbered in this one as the
    message is kept, its macro's output given the same number there."""
    source_number: int = 0

    @property
    def video(self) -> bool:
        return self.kind == VIDEO


def resolve(key, character: str, reference: dict) -> Found:
    """What ``reference`` (:func:`named`) attaches in ``key``'s thread. Raises
    :class:`MediaRefused` for a number the thread has not given, or one whose file
    is gone. A video a macro made is cut here, off any lock."""
    import mc_plus_jobs

    kind, number = reference["kind"], int(reference["number"])
    word = f"@{kind}.{number}"
    records = records_of(key, kind, number)
    if not records:
        _number_thread(key)
        records = records_of(key, kind, number)
    if not records:
        raise MediaRefused(f"There is no {word} in this conversation. Type @{kind} to "
                           "choose one.")
    found = Found(kind=kind, number=number, word=word, again=bool(reference.get("again")))
    prefix = mc_plus_jobs.OUTPUT_PREFIX
    if kind == IMAGE:
        for record in records:
            if record.startswith(prefix):
                where = mc_plus_jobs.output_file(record)
                if where is not None:
                    found.picture, found.alias = where.read_bytes(), record
                    return found
            elif _meta(record) is None and _located(record):
                found.record = record
                return found
        raise MediaRefused(f"{word} is no longer on disk.")
    for record in records:
        if not record.startswith(prefix) and _meta(record) is not None:
            found.record, found.meta = record, _meta(record)
            return found
    for record in records:
        if record.startswith(prefix):
            clip = _cut_output(record)
            if clip is not None:
                found.clip, found.alias, found.meta = clip, record, clip.meta()
                return found
    raise MediaRefused(f"{word} is no longer on disk.")


def _located(record: str) -> bool:
    import mc_llm_attachments

    return mc_llm_attachments.locate(record) is not None


def _number_thread(key) -> None:
    try:
        import mc_llm_conversation_service as service
        import mc_llm_conversation_store as store_module

        conversation, _ = store_module.read(service.chats(), key)
        number_history(key, conversation.messages)
    except Exception:
        logger.debug("Model Chain: could not number a thread's pictures", exc_info=True)


def _cut_output(record: str):
    """The first twenty seconds -- or all -- of a video a macro made, cut as a clip."""
    import mc_llm_video
    import mc_plus_jobs

    match = OUTPUT_RECORD.match(record)
    if not match:
        return None
    served = mc_plus_jobs.served(match.group(1), int(match.group(2)))
    if served is None:
        return None
    try:
        source = mc_llm_video.adopt_file(served[0], "media")
    except mc_llm_video.VideoError as error:
        raise MediaRefused(str(error))
    try:
        return mc_llm_video.cut(source, 0.0, mc_llm_video.DEFAULT_SECONDS, _factor())
    except mc_llm_video.VideoError as error:
        raise MediaRefused(str(error))
    finally:
        mc_llm_video.discard_source(source.token)


def _factor() -> int:
    import mc_llm_video

    try:
        import mc_llm_runtime

        return mc_llm_video.factor_of(mc_llm_runtime.config().mmproj)
    except Exception:
        return mc_llm_video.FACTOR


def keep(found: Found, key, character: str) -> str:
    """Keep what ``found`` attaches with ``character``'s pictures, under its number.
    Returns the record the message carries. Called as the message is saved."""
    import mc_llm_attachments
    import mc_llm_video
    import mc_plus

    record = found.record
    if found.picture is not None:
        record = mc_llm_attachments.store(found.picture, character)
    elif found.clip is not None:
        record = mc_llm_video.keep(found.clip, character)
    if found.source is not None and found.alias and record:
        # From another thread: numbered here, and the output it was kept from shares
        # the number, so it is one picture or video wherever it is listed.
        numbered = (mc_plus.number_videos if found.video else mc_plus.number_pictures)(key, [record])
        if numbered.get(record):
            mc_plus.alias(key, VIDEO if found.video else IMAGE, found.alias, numbered[record])
        return record
    if (found.picture is not None or found.clip is not None) and found.number:
        # Number 0 is a picture or video new to the thread (an object, mc_plus_objects),
        # numbered as the message is kept, never an alias.
        mc_plus.alias(key, VIDEO if found.video else IMAGE, record, found.number)
    return record


def let_go(found: Found | None) -> None:
    """The clip a name was cut into, removed from the staging folder once kept or
    once the message was refused."""
    if found is not None and found.clip is not None:
        try:
            import mc_llm_video

            mc_llm_video.forget_clip(found.clip)
        except Exception:
            logger.debug("Model Chain: could not remove a cut clip", exc_info=True)


# ------------------------------------------------------------- the list --


def listing(key, most: int | None = MOST_LISTED, identities: bool = False, urls: dict | None = None) -> list:
    """The thread's pictures and videos as the page lists them, newest first:
    ``{name, kind, number, label, thumb, seconds, span, tokens, described, cut, url,
    tile, playable}``, at most ``most``.

    ``url`` is what a full view shows, ``tile`` a small copy for a gallery's tile (a
    video's first frame), and ``playable`` whether ``url`` is a video a browser plays:
    one a macro made. A clip of yours is kept for the model as frames two a second,
    which no browser plays, and shows as its first frame.

    ``thumb`` is a route the page asks with the conversation's key: a picture of
    yours (``mc_llm_attachments.serving_url``), a picture a macro made (its card's
    route), and for a video its first frame -- a clip's off its AVI (``?first=1``),
    a video a macro made off its file (its card's route, ``?small=1``), 2026-12-10:
    "can we get first frames as the thumb on @video so i can see what?". A video a
    macro made that has not been shown yet has no cost yet: it is cut when it is
    first sent."""
    import mc_llm_attachments
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus
    import mc_plus_jobs

    # Each kept file looked for once, however many branches carry it.
    urls = {} if urls is None else urls

    def served_at(record, whole=True):
        if (record, whole) not in urls:
            urls[(record, whole)] = mc_llm_attachments.serving_url(record) if whole else \
                mc_llm_attachments.serving_url(record, whole=False)
        return urls[(record, whole)]

    conversation, _ = store_module.read(service.chats(), key)
    messages = list(conversation.messages)
    number_history(key, messages)
    state = mc_plus.state(key)
    pictures, videos = state.get("pictures") or {}, state.get("videos") or {}
    character = conversation.character
    items: dict = {}

    def put(kind, number, order, **shown):
        name = f"{kind}.{number}"
        held = items.get(name)
        if held is None:
            held = {"name": name, "kind": kind, "number": number, "label": "", "thumb": "",
                    "seconds": 0.0, "span": "", "tokens": 0, "described": None, "cut": False,
                    "url": "", "tile": "", "playable": False, "order": order}
            items[name] = held
        held["order"] = max(held["order"], order)
        for field_name, value in shown.items():
            if value and not held.get(field_name):
                held[field_name] = value

    for index, message in enumerate(messages):
        for record in _records(message):
            meta = _meta(record)
            if meta is not None:
                number = videos.get(record)
                if not number:
                    continue
                found = described_for(character, record)
                served = served_at(record)
                first = served + "?first=1" if served else ""
                put(VIDEO, number, index, label="Your video", thumb=first, url=first, tile=first,
                    seconds=meta.get("seconds"),
                    span=_span(meta), tokens=int(meta.get("tokens") or 0), cut=True,
                    described=_described_view(found))
            else:
                number = pictures.get(record)
                if not number:
                    continue
                # Shown as attached; a list's or a gallery's tile the record, at most
                # 640 pixels, so a grid of them is not a grid of originals to fetch.
                served = served_at(record)
                small = served_at(record, False)
                put(IMAGE, number, index, label="Your picture", thumb=small, url=served,
                    tile=small)
    replies = _replies_of(conversation)
    jobs = mc_plus_jobs.for_thread(key, conversation)
    # Where Go to message takes you, for the Gallery (:func:`_places`).
    places = _places(conversation, jobs) if identities else {}
    for job in jobs:
        order = replies.get(str(job.get("id") or ""), len(messages))
        place = places.get(str(job.get("id") or ""))
        for position, output in enumerate(job.get("outputs") or [], start=1):
            number = int(output.get("number") or 0)
            if not number:
                continue
            kind = IMAGE if output.get("kind") == "image" else VIDEO
            url = str(output.get("url") or "")
            # A video's thumbnail is its first frame: its card's small copy.
            small = url + ("&" if "?" in url else "?") + "small=1" if url else ""
            put(kind, number, order, thumb=url if kind == IMAGE else small)
            # What a macro made says so, though a message of yours sent it again; and
            # it is shown from what the macro made -- a video as itself, never the
            # frames a message of yours carried it to the model as.
            made = items[f"{kind}.{number}"]
            if identities:
                made.setdefault("same", f"{mc_plus_jobs.OUTPUT_PREFIX}{job.get('id')}:{position}")
            made["label"] = "Made by " + ("@" + str(job["macro"]) if job.get("macro") else "a macro")
            if place is not None:
                made["index"], made["version"] = place
            if url:
                made.update(url=url, tile=small, playable=kind == VIDEO)
    shown = sorted(items.values(), key=lambda item: (-item["order"], -item["number"]))
    if identities:
        # What each one is on disk, whichever thread lists it: what a macro made by its
        # output, a picture or video of yours by its kept file -- one file, however many
        # threads (a branch's copies) list it (:func:`gallery`).
        recorded = {IMAGE: {}, VIDEO: {}}
        for kind, numbers in ((IMAGE, pictures), (VIDEO, videos)):
            for record, number in numbers.items():
                recorded[kind].setdefault(int(number or 0), []).append(str(record))
        prefix = mc_plus_jobs.OUTPUT_PREFIX
        for item in shown:
            if not item.get("same"):
                records = sorted(recorded[item["kind"]].get(item["number"]) or [])
                made = [record for record in records if record.startswith(prefix)]
                item["same"] = (made or records or [f"{key.thread_id}/{item['name']}"])[0]
            item.setdefault("index", item["order"])
            item.setdefault("version", 0)
    for item in shown:
        item.pop("order", None)
        if not item["label"]:
            item["label"] = "Your video" if item["kind"] == VIDEO else "Your picture"
    return shown[:most]


def gallery(character) -> list:
    """Every picture and video of ``character``'s Conversation+ threads, a group a
    conversation (2026-12-11: "a media gallery view for all the media grouped by its
    thread"), the newest first: :func:`gallery_of` for each of :func:`gallery_families`.
    A conversation with none is left out, and a picture of yours sent in two is in the older."""
    families = _gallery_threads(character)
    groups = [group for group in (gallery_of(character, family, families=families) for family in families)
              if group is not None]
    seen: set = set()
    for group in sorted(groups, key=lambda group: min(item["thread"] for item in group["items"])):
        group["items"] = [item for item in group["items"]
                          if not item.get("same") or not (item["same"] in seen or seen.add(item["same"]))]
        for item in group["items"]:
            item.pop("same", None)
    return [group for group in groups if group["items"]]


def _gallery_threads(character) -> dict:
    """``{family's first thread: [its threads as the room lists them]}``, the family that
    changed last first."""
    import mc_llm_conversation_service as service
    import mc_plus

    character = str(character or "").strip()
    mine = set(mc_plus.threads_of(character))
    families: dict = {}
    for thread in service.threads(character):
        thread_id = str(thread.get("thread_id") or "")
        if thread_id in mine:
            families.setdefault(str(thread.get("family") or thread_id), []).append(thread)
    return dict(sorted(families.items(), reverse=True,
                       key=lambda found: max(thread.get("updated") or 0 for thread in found[1])))


def gallery_opened(character, thread) -> tuple:
    """What the Gallery opens with: the conversation ``thread`` is in, whole
    (:func:`gallery_of`), and the others by their first threads, the one that changed last
    first, for the page to ask for one at a time (2026-12-30: all of them in one answer took
    longer than a request may)."""
    families = _gallery_threads(character)
    here = gallery_of(character, thread, whole=True, families=families)
    rest = [family for family, threads in families.items()
            if str(thread) not in {str(one["thread_id"]) for one in threads}]
    return here, rest


def gallery_of(character, thread, whole: bool = False, families: dict | None = None) -> dict | None:
    """The pictures and videos of the conversation ``thread`` is in, every branch of it, or
    ``None`` when it has none: ``{thread_id, title, updated, items}``, under the branch that
    changed last. The items are :func:`listing`'s in the order they came, oldest first, each
    with the ``thread`` it came in and the ``index`` and ``version`` of its message there (Go
    to message): every branch's (2026-12-29: "need to contain every image created in that
    thread, regardless if it was internally branched"), and each file once -- a branch
    copies the messages and replies before it, so what they carry is listed by the thread it
    first came in, the oldest, a thread's id being the time it was made (2026-12-14: "When I
    look into Gallery, I see the same media over and over").

    What a macro made in another conversation, which this one was sent or copied, is in that
    one, unless it is gone; ``whole``: here too, for the conversation on screen. An item of
    yours says which file it is (``same``), so that one sent in two conversations is shown
    once. For the Gallery's filters each says whether it is ``yours`` or else what it was made
    with (:func:`mc_plus_made_with.about`). A thread that cannot be read is left out. ``families``: :func:`_gallery_threads`',
    for a caller that has them."""
    import mc_llm_conversation_store as store_module
    import mc_plus_jobs
    import mc_plus_made_with

    character, thread = str(character or "").strip(), str(thread or "")
    members, elsewhere = [], set()
    for found in (_gallery_threads(character) if families is None else families).values():
        names = [str(one["thread_id"]) for one in found]
        if thread in names:
            members = found
        else:
            elsewhere.update(names)
    seen: set = set()
    items: list = []
    urls: dict = {}
    for thread_id in sorted(str(one["thread_id"]) for one in members):
        try:
            listed = listing(store_module.Key(character=character, thread_id=thread_id),
                             most=None, identities=True, urls=urls)
        except Exception:
            logger.debug("Model Chain: a thread's pictures could not be listed for the gallery",
                         exc_info=True)
            continue
        for item in reversed(listed):
            same = item.pop("same", "")
            if same in seen:
                continue
            seen.add(same)
            home = mc_plus_jobs.maker_of(same)
            if home is None:
                # Never the file's own name: only whether two are one.
                item.update(same=hashlib.sha256(same.encode("utf-8")).hexdigest()[:16], yours=True)
            elif not whole and home in elsewhere:
                continue
            else:
                item.update(mc_plus_made_with.about(same), yours=False)
            items.append({**item, "thread": thread_id})
    if not items:
        return None
    newest = max(members, key=lambda one: one.get("updated") or 0)
    return {"thread_id": str(newest["thread_id"]), "title": str(newest.get("title") or ""),
            "updated": newest.get("updated") or 0, "items": items}


def _places(conversation, jobs) -> dict:
    """``{job id: (index, version)}``: the message of ``conversation`` each of ``jobs``
    came in, and which version of that reply made it. One no reply of it keeps -- of a
    reply that was stopped, or deleted since -- is with the message its reply was to be
    (``at``), or else with the job before it (2026-12-29)."""
    import mc_plus

    found: dict = {}
    messages = list(getattr(conversation, "messages", None) or ())
    kept = mc_plus.reply_jobs(conversation)
    for index, message in enumerate(messages):
        if getattr(message, "role", "") != "assistant":
            continue
        for version, text in enumerate(getattr(message, "versions", None) or ()):
            for job_id in kept.get(mc_plus.digest(text)) or ():
                found.setdefault(job_id, (index, version))
    last, before = max(len(messages) - 1, 0), None
    for job in sorted(jobs, key=lambda job: (float(job.get("created") or 0.0), int(job.get("step") or 0))):
        job_id = str(job.get("id") or "")
        if job_id in found:
            before = found[job_id][0]
            continue
        at = job.get("at")
        if not isinstance(at, int) or isinstance(at, bool):
            at = before if before is not None else last
        at = min(max(at, 0), last)
        if at and job.get("at") == at and getattr(messages[at], "role", "") == "user":
            # Its reply was never written, and what is there now is your next message: the
            # one it answered is before it.
            at -= 1
        found[job_id] = (at, 0)
    return found


def strip(key) -> list:
    """Every picture and video of ``key``'s family of Conversation+ threads, a group a
    message of yours (2026-12-17: "make the gallery for the whole thread available, make
    it compact, make it hidden when not needed, and make it able to show media in full
    screen like the current gallery, and make it possible to go straight from gallery to
    the message it appeared in"; "The gallery in the strip should include it all").

    ``[{index, text, items}]``, each message of yours with what came of it -- the pictures
    it carried, and what every version of every reply to it made, in each thread of the
    family. An item is ``{thread, number, kind, url, tile, playable, label, index,
    version}``: the thread and message it appeared in, and the reply's version that made
    it, which is where Go to message takes you: here, where this thread has it, else the
    thread it was made in (2026-12-29: "jump me straight to the thread it was created in
    even if sub branched"). A message the family shares is one group, and each file is
    listed once, however many there are: also what a stopped reply had made.

    In the order of the conversation on screen, what other branches made at a message
    before what is shown here at it, so that the last picture of the last reply on screen
    is the last of all (2026-12-29: "the last image in a reply is not in the gallery strip
    as the last image"). Never raises."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_plus
    import mc_plus_jobs

    try:
        threads = mc_plus.family(key)
    except Exception:
        threads = [key.thread_id]
    groups: dict = {}
    yours: set = set()
    made: dict = {}
    for thread_id in threads:
        thread = store_module.Key(character=key.character, thread_id=thread_id)
        try:
            conversation, _ = store_module.read(service.chats(), thread)
            messages = list(conversation.messages)
            state = mc_plus.state(thread)
            jobs = mc_plus_jobs.for_thread(thread, conversation)
            places = _places(conversation, jobs)
        except Exception:
            logger.debug("Model Chain: a thread's pictures could not be read for the strip",
                         exc_info=True)
            continue
        pictures, videos = state.get("pictures") or {}, state.get("videos") or {}
        here = thread_id == key.thread_id
        asked_at: list = []
        group = None
        for index, message in enumerate(messages):
            if getattr(message, "role", "") == "user" or group is None:
                said = str(getattr(message, "text", "")) if getattr(message, "role", "") == "user" else ""
                group = groups.setdefault((index, mc_plus.digest(said)), {
                    "index": index, "text": said[:120], "thread": thread_id, "items": []})
            asked_at.append(group)
            for record in _records(message) if getattr(message, "role", "") == "user" else ():
                clip = _meta(record) is not None
                number = (videos if clip else pictures).get(record)
                if record in yours or not number:
                    continue
                yours.add(record)
                served = mc_llm_attachments_url(record)
                url = (served + "?first=1" if served else "") if clip else served
                group["items"].append({
                    "thread": thread_id, "number": int(number), "kind": VIDEO if clip else IMAGE,
                    "url": url, "tile": url if clip else mc_llm_attachments_url(record, whole=False),
                    "playable": False, "label": "Your video" if clip else "Your picture",
                    "index": index, "version": 0})
        if not asked_at:
            continue
        for job in jobs:
            job_id = str(job.get("id") or "")
            index, version = places[job_id]
            shown = here and version == int(getattr(messages[index], "active", 0) or 0)
            for place, output in enumerate(job.get("outputs") or [], start=1):
                number = int(output.get("number") or 0)
                url = str(output.get("url") or "")
                same = (job_id, place)
                # This thread's first, then the family's from the oldest: one a branch
                # copied is where it was made.
                if not number or not url or same in made:
                    continue
                kind = IMAGE if output.get("kind") == "image" else VIDEO
                small = url + ("&" if "?" in url else "?") + "small=1"
                order = (shown, float(job.get("created") or 0.0), int(job.get("run") or 0),
                         int(job.get("step") or 0), place)
                made[same] = (order, asked_at[index], {
                    "thread": thread_id, "number": number, "kind": kind, "url": url,
                    "tile": small if kind == VIDEO else url, "playable": kind == VIDEO,
                    "label": "Made by " + ("@" + str(job["macro"]) if job.get("macro") else "a macro"),
                    "index": index, "version": version})
    for _, group, item in sorted(made.values(), key=lambda entry: entry[0]):
        group["items"].append(item)
    listed = [group for group in groups.values() if group["items"]]
    last = max((group["index"] for group in listed if group["thread"] == key.thread_id), default=0)
    listed.sort(key=lambda group: (min(group["index"], last), group["thread"] == key.thread_id,
                                   group["index"]))
    return listed


def pending(key) -> int:
    """How many pictures and videos ``key``'s family of threads is still making: the strip
    is asked again while there are any, since one that ends in another branch is no news
    to the thread on screen. Never raises."""
    import mc_plus
    import mc_plus_jobs

    try:
        return mc_plus_jobs.making(key.character, mc_plus.family(key))
    except Exception:
        logger.debug("Model Chain: could not read what a thread is making", exc_info=True)
        return 0


def mc_llm_attachments_url(record: str, whole: bool = True) -> str:
    """A picture of yours as the page asks for it (``mc_llm_attachments.serving_url``)."""
    try:
        import mc_llm_attachments

        return mc_llm_attachments.serving_url(record) if whole else \
            mc_llm_attachments.serving_url(record, whole=False)
    except Exception:
        return ""


def _replies_of(conversation) -> dict:
    """``{job id: index of the reply that keeps it}``: where in the thread what a macro
    made came in, for the list's order."""
    try:
        import mc_plus

        kept = mc_plus.reply_jobs(conversation)
    except Exception:
        return {}
    if not kept:
        return {}
    import mc_plus

    found = {}
    for index, message in enumerate(getattr(conversation, "messages", None) or ()):
        if getattr(message, "role", "") != "assistant":
            continue
        for version in getattr(message, "versions", None) or ():
            for job_id in kept.get(mc_plus.digest(version)) or ():
                found.setdefault(job_id, index)
    return found


def _described_view(found: dict | None) -> dict | None:
    if not found:
        return None
    return {"id": found.get("id"), "character": found.get("character"),
            "written": found.get("written"), "edited": bool(found.get("edited")),
            "words": found.get("words")}


__all__ = ["AGAIN", "DESCRIPTION", "LOOK", "MediaRefused", "Found", "as_sent", "carried",
           "character_of", "copies", "decide", "described", "described_for", "description_for",
           "ends_on_reply", "forgotten", "header", "is_video", "keep", "last_user", "let_go",
           "listing", "made_lines",
           "named", "number_history", "number_of", "records_of", "references", "remembered",
           "resolve", "video_meta"]
