"""What a character saw in a picture: notes that grow.

Asked on 2026-12-15, with *Only with its message* made each thread's default way of
showing pictures: "I want the model to read all images i have attached to it
explicitly. Not just the last. So i should be able to attach 3 images, and the reply
to my message should "see" all three, but further messages should not. They can only
see the notes! Those notes need to be living, just incase i ask to @deepvision, the
notes for an image should grow in detail as the LLM finds out more."

So a note belongs to **a picture and a character**, as a video's description does
(:mod:`mc_llm_video_descriptions`):

* the picture is its record -- ``<character>/<hash>.jpg`` for one you attached, or a
  macro's output (``plus:j...:N``). A picture uploaded again into the same conversation, or
  a branch of it, is the same record; uploaded into another one it is a record of that
  one's own, with no notes yet (``mc_llm_attachments.store_upload``, 2026-12-29);
* the character is the one whose conversation the picture was shown in: the note is
  asked under that conversation's system prompt, right after the reply that saw it
  (``mc_llm_conversation_ops._note_pictures``), so it is that character's account.

A note is its first words and its **findings**: what ``@deepvision`` found later
(:mod:`mc_llm_deep_vision`), each dated, with the reply that found it, never written
over -- a rewrite can drop a fact or make one up, and you can always edit the note.
Prompts read them where they were learned: the first words where the picture was
shown (``mc_llm_media.as_sent``), each finding before the reply that found it
(:func:`findings_for_reply`), so a finding changes nothing earlier in a prompt and
llama-server's cache of a conversation holds. The library shows them together.

The library is a folder in LLM Studio's data folder, ``picture-notes``: one JSON file
a note. Nothing here logs a note's words, a picture's name or a path: a line says a
note was kept, grew, changed or was deleted, and how many words it has.

**Spatial findings** (docs/30-spatial.md §4, §6.6): Enhanced deep vision's pose and depth
map are findings too, of the tools ``pose`` and ``depth``, with a larger allowance
(:data:`MAX_SPATIAL_FINDING`) and a ``spatial`` mark -- the sidecar's id, and the one line
an older one is shortened to. Only the current one of a picture is carried in full in a
thread: a newer one shortens the older ones of its kind that thread carries
(:func:`add_finding`'s ``thread``). One chosen in the library's Spatial view has no reply
yet: it is *pending* until the next reply saved in a thread that shows the picture
(:func:`stamp_pending`). While the switch is off they stay kept and are left out of
prompts (:func:`as_sent`).

**Notes in play** (2026-12-19, Conversation+ threads): "notes before that need to be
pulled in by reference". There an earlier picture is one line, ``[@image.7 was shown
here]`` (:func:`reference_line`), and a picture's note and the findings this thread made
of it go into a prompt only while the picture is *in play* (:func:`in_play`): it is in
the message being answered (attached, or named, which attaches it), or in the last
exchange -- the message the last reply answered, and what that reply made. They go with
the message being answered, at the prompt's end, so only its tail changes from one prompt
to the next. Any other picture's notes the model asks for in its reply, with
``<notes of="@image.7"/>`` (:data:`LOOKUP`, :func:`looked_up`): the reply pauses there,
the notes are put after the tag on its wire, and it goes on
(``mc_llm_conversation_ops._with_lookups``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

DIRNAME = "picture-notes"
SUFFIX = ".json"
VERSION = 1

NOTE_TOKENS_MOST = 5_000
"""The most a note, or any one finding of it, may hold, in tokens (2026-12-19: "Let's move
the token limit for notes to 5,000"): its first note, a deep look's finding, a layout, a
pose or a whole depth map alike."""

CHARS_PER_TOKEN = 3.5
"""Characters to a token, as the depth map's sizes count them (``mc_spatial_depth``)."""

MAX_NOTE = int(NOTE_TOKENS_MOST * CHARS_PER_TOKEN)
"""The longest first note kept, in characters: :data:`NOTE_TOKENS_MOST` tokens."""

MAX_FINDING = MAX_NOTE
"""The longest finding kept: the same 5,000 tokens. A layout is made to fit it whole
rather than cut (``mc_plus_layout.fitted_words``)."""

MAX_SPATIAL_FINDING = MAX_NOTE
"""The longest spatial finding kept -- a pose, or a whole depth map at the detail asked
for (docs/30 §6.6): since 2026-12-19 the same as every other finding's."""

SPATIAL_TOOLS = ("pose", "depth")
"""The tools of the spatial findings (``mc_spatial_tools.FINDING_TOOLS``)."""

MAX_FINDINGS = 60
"""The most findings one note keeps: the oldest go first."""

PROMPT_CHARS = 1_600
"""How much of a note goes in a prompt in its picture's place: its first words, cut to
this when longer. Its findings go where they were learned."""

PREVIEW_CHARS = 180

_lock = threading.RLock()
_revision = 0
_cache: dict = {"stamp": None, "entries": None}


class NoteError(ValueError):
    """A change the library cannot make, in words for the page."""


def root() -> Path:
    """The library's folder. Creates nothing."""
    import mc_llm_paths

    return mc_llm_paths.data_root() / DIRNAME


def entry_id(picture: str, character: str) -> str:
    """The id of ``character``'s note of ``picture``."""
    raw = f"{str(picture or '')}\n{str(character or '').strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def revision() -> int:
    """Moves with every change: what a reading that holds notes in it keys on."""
    return _revision


def clean(text: str, most: int = MAX_NOTE) -> str:
    """``text`` as kept: trimmed, at most ``most`` characters."""
    return str(text or "").strip()[:most].strip()


def _words(text: str) -> int:
    return len(str(text or "").split())


def _path(identifier: str) -> Path:
    return root() / f"{identifier}{SUFFIX}"


def _valid_id(identifier: str) -> bool:
    text = str(identifier or "")
    return len(text) == 24 and all(char in "0123456789abcdef" for char in text)


def _read(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("picture"), str):
        return None
    data["findings"] = [finding for finding in data.get("findings") or ()
                        if isinstance(finding, dict) and isinstance(finding.get("text"), str)]
    data["note"] = str(data.get("note") or "")
    return data


def _write(entry: dict) -> None:
    global _revision
    folder = root()
    folder.mkdir(parents=True, exist_ok=True)
    target = _path(entry["id"])
    partial = target.with_name(target.name + ".part")
    partial.write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.replace(target)
    _revision += 1
    _cache["stamp"] = None


def _entries() -> list:
    """Every note, read once until the folder changes."""
    folder = root()
    try:
        stamp = (folder.stat().st_mtime_ns, _revision)
    except OSError:
        return []
    with _lock:
        if _cache["stamp"] == stamp and _cache["entries"] is not None:
            return list(_cache["entries"])
        found = []
        for path in sorted(folder.glob(f"*{SUFFIX}")):
            entry = _read(path)
            if entry is not None:
                found.append(entry)
        _cache.update(stamp=stamp, entries=found)
        return list(found)


def find(picture: str, character: str) -> dict | None:
    """``character``'s note of ``picture``, or ``None``."""
    if not picture:
        return None
    with _lock:
        return _read(_path(entry_id(picture, character)))


def get(identifier: str) -> dict | None:
    if not _valid_id(identifier):
        return None
    with _lock:
        return _read(_path(identifier))


def _blank(picture: str, character: str, name: str) -> dict:
    now = time.time()
    return {"version": VERSION, "id": entry_id(picture, character), "picture": str(picture),
            "character": str(character or "").strip(), "name": str(name or "")[:200],
            "created": now, "updated": now, "model": "", "note": "", "edited": False,
            "findings": []}


def save_note(picture: str, character: str, text: str, *, name: str = "",
              model: str = "") -> dict:
    """Keep ``text`` as ``character``'s first note of ``picture``, over an earlier one.
    Its findings stay. Raises :class:`NoteError` for nothing to keep."""
    words = clean(text)
    if not words:
        raise NoteError("There is nothing to keep.")
    with _lock:
        entry = find(picture, character) or _blank(picture, character, name)
        entry.update(note=words, edited=False, updated=time.time(),
                     model=str(model or "")[:120])
        if name and not entry.get("name"):
            entry["name"] = str(name)[:200]
        _write(entry)
    logger.info("Model Chain: a picture note was kept (%d words)", _words(words))
    return public(entry)


def finding_limit(tool: str) -> int:
    """The longest finding of ``tool`` kept."""
    return MAX_SPATIAL_FINDING if str(tool or "") in SPATIAL_TOOLS else MAX_FINDING


LAYOUT_TOOL = "layout"
"""``.layout``'s tool (``mc_llm_deep_vision.LAYOUT``): its finding is JSON after a lead."""


def finding_text(text: str, tool: str) -> str:
    """``text`` as a finding of ``tool`` keeps it: at most :func:`finding_limit`. A layout
    longer than that is made to fit whole, its descriptions shortened
    (``mc_plus_layout.fitted_words``), never cut in the middle of its JSON (2026-12-19)."""
    most = finding_limit(tool)
    words = str(text or "").strip()
    if str(tool or "") == LAYOUT_TOOL and len(words) > most and "{" in words:
        lead, body = words[:words.index("{")], words[words.index("{"):]
        try:
            layout = json.loads(body)
        except ValueError:
            layout = None
        if isinstance(layout, dict) and len(lead) < most:
            import mc_plus_layout

            fitted = mc_plus_layout.fitted_words(layout, most - len(lead))
            words = lead + fitted if fitted else ""
    return clean(words, most)


def _spatial_mark(spatial) -> dict | None:
    """A spatial finding's mark as kept: ``{id, short}``, ``view`` when it is a version
    put in use (``mc_spatial_tools``'s ``use``)."""
    if not isinstance(spatial, dict) or not str(spatial.get("id") or "").strip():
        return None
    mark = {"id": str(spatial["id"]).strip()[:24],
            "short": clean(str(spatial.get("short") or ""), 400)}
    if spatial.get("view"):
        mark["view"] = True
    return mark


def _kind_of(finding: dict) -> tuple | None:
    """What a spatial finding supersedes: the older ones of the same tool, a version put
    in use apart from the picture's own pose."""
    mark = finding.get("spatial")
    if not isinstance(mark, dict) or finding.get("tool") not in SPATIAL_TOOLS:
        return None
    return finding.get("tool"), bool(mark.get("view"))


def _supersede(entry: dict, newer: dict, thread) -> int:
    """Shorten the spatial findings of ``newer``'s kind that ``thread`` -- its replies'
    digests -- carries to their one line, saying what replaced them (docs/30 §6.6): a
    thread carries one map and one pose of a picture in full. How many were shortened."""
    kind = _kind_of(newer)
    if kind is None or thread is None:
        return 0
    thread = set(thread)
    by = newer["spatial"]["id"]
    findings = list(entry.get("findings") or ())
    # Only what came before it: a finding never shortens a newer one.
    before = next((place for place, finding in enumerate(findings) if finding is newer),
                  len(findings))
    count = 0
    for finding in findings[:before]:
        if _kind_of(finding) != kind:
            continue
        mark = finding["spatial"]
        if mark.get("superseded"):
            continue
        if finding.get("pending"):
            # Chosen in the library and not yet in any thread: older than this one, so
            # it never reaches one now.
            finding.pop("pending", None)
        elif finding.get("reply") not in thread:
            continue
        short = str(mark.get("short") or "").strip().rstrip(".") or "An earlier finding"
        said = "written again later" if mark.get("id") == by else f"superseded by {by}"
        finding["text"] = f"{short}; {said}."
        mark["superseded"] = by
        count += 1
    return count


def add_finding(picture: str, character: str, text: str, *, word: str = "", tool: str = "",
                reply: str = "", name: str = "", spatial: dict | None = None,
                pending: bool = False, thread=None) -> dict | None:
    """Add what ``@deepvision`` found to ``character``'s note of ``picture``: ``word``
    (``@image.3``), the ``tool`` it was found with and the ``reply`` -- its digest --
    that found it. Never raises; ``None`` when nothing was kept.

    ``spatial``: a pose or depth finding's mark, ``{id, short[, view]}``; with
    ``thread``, the digests of the replies of the thread it is found in, the older ones
    of its kind there are shortened (:func:`_supersede`). ``pending``: one with no reply
    yet, stamped by :func:`stamp_pending`."""
    words = finding_text(text, tool)
    if not words or not picture:
        return None
    mark = _spatial_mark(spatial) if str(tool or "") in SPATIAL_TOOLS else None
    shortened = 0
    try:
        with _lock:
            entry = find(picture, character) or _blank(picture, character, name)
            finding = {"at": time.time(), "word": str(word or "")[:40],
                       "tool": str(tool or "")[:40],
                       "reply": "" if pending else str(reply or "")[:40], "text": words}
            if mark is not None:
                finding["spatial"] = mark
                if pending:
                    finding["pending"] = True
                else:
                    shortened = _supersede(entry, finding,
                                           None if thread is None
                                           else set(thread) | {finding["reply"]})
            entry["findings"].append(finding)
            entry["findings"] = entry["findings"][-MAX_FINDINGS:]
            entry["updated"] = time.time()
            _write(entry)
    except OSError:
        logger.warning("Model Chain: a picture note could not grow")
        return None
    logger.info("Model Chain: a picture note grew (%d words found%s)", _words(words),
                f", {shortened} older shortened" if shortened else "")
    return public(entry)


def has_spatial(picture: str, character: str, tool: str, identifier: str,
                thread=None) -> bool:
    """Whether ``character``'s note of ``picture`` carries the spatial finding
    ``identifier`` of ``tool`` in full: pending, or found in ``thread`` (its replies'
    digests; any thread when ``None``)."""
    entry = find(picture, character)
    if entry is None or not identifier:
        return False
    for finding in entry.get("findings") or ():
        mark = finding.get("spatial")
        if finding.get("tool") != tool or not isinstance(mark, dict):
            continue
        if mark.get("id") != identifier or mark.get("superseded"):
            continue
        if finding.get("pending") or thread is None or finding.get("reply") in set(thread):
            return True
    return False


def stamp_pending(character: str, digest: str, pictures, thread=()) -> int:
    """Give every pending spatial finding of ``character``'s notes of ``pictures`` the
    reply ``digest``: the next reply saved in a thread that shows the picture, so a
    choice made in the library reaches that thread with your next message and nothing
    earlier in its prompt moves (docs/30 §4). ``thread``: that thread's replies'
    digests, whose older findings of the same kind are shortened. How many were
    stamped. Never raises."""
    if not digest:
        return 0
    stamped = 0
    seen = set(thread or ()) | {digest}
    for picture in dict.fromkeys(str(record) for record in pictures or () if record):
        try:
            with _lock:
                entry = find(picture, character)
                if entry is None:
                    continue
                waiting = [finding for finding in entry["findings"] if finding.get("pending")]
                if not waiting:
                    continue
                now = time.time()
                for finding in waiting:
                    finding.pop("pending", None)
                    finding["reply"] = str(digest)[:40]
                    finding["at"] = now
                    stamped += 1
                for finding in waiting:
                    if not finding["spatial"].get("superseded"):
                        _supersede(entry, finding, seen)
                entry["updated"] = time.time()
                _write(entry)
        except OSError:
            logger.warning("Model Chain: a picture note's pending finding could not be kept")
    if stamped:
        logger.info("Model Chain: %d pending spatial finding(s) reached a reply", stamped)
    return stamped


def edit(identifier: str, text: str) -> dict:
    """Write ``text`` over a note's first words, marked edited. Its findings stay."""
    words = clean(text)
    if not words:
        raise NoteError("A note needs some words. Delete it instead.")
    with _lock:
        entry = get(identifier)
        if entry is None:
            raise NoteError("That note is no longer kept.")
        entry.update(note=words, edited=True, updated=time.time())
        _write(entry)
    logger.info("Model Chain: a picture note was changed (%d words)", _words(words))
    return public(entry)


def delete_finding(identifier: str, index: int) -> dict:
    """Take one finding out of a note."""
    with _lock:
        entry = get(identifier)
        if entry is None:
            raise NoteError("That note is no longer kept.")
        findings = entry["findings"]
        if not 0 <= int(index) < len(findings):
            raise NoteError("That finding is no longer there.")
        findings.pop(int(index))
        entry["updated"] = time.time()
        _write(entry)
    logger.info("Model Chain: a finding was taken out of a picture note")
    return public(entry)


def delete(identifier: str) -> bool:
    """Delete a note and its findings. Whether there was one."""
    global _revision
    if not _valid_id(identifier):
        return False
    with _lock:
        path = _path(identifier)
        if not path.is_file():
            return False
        try:
            path.unlink()
        except OSError:
            raise NoteError("That note could not be deleted.")
        _revision += 1
        _cache["stamp"] = None
    logger.info("Model Chain: a picture note was deleted")
    return True


def combined(entry: dict | None) -> str:
    """A note as the library shows it: its first words, then each finding, dated."""
    if not entry:
        return ""
    parts = [str(entry.get("note") or "").strip()]
    for finding in entry.get("findings") or ():
        when = time.strftime("%Y-%m-%d", time.localtime(float(finding.get("at") or 0)))
        parts.append(f"Found {when}: {finding.get('text', '').strip()}")
    return "\n\n".join(part for part in parts if part)


def prompt_note(entry: dict | None) -> str:
    """A note's first words as a prompt carries them in its picture's place."""
    words = str((entry or {}).get("note") or "").strip()
    if len(words) > PROMPT_CHARS:
        words = words[:PROMPT_CHARS].rsplit(" ", 1)[0] + " …"
    return words


def findings_for_reply(character: str, digest: str) -> list:
    """What a reply -- its text's digest (``mc_plus.digest``) -- found with
    ``@deepvision``: ``{word, tool, text}`` each, in the order found."""
    if not digest:
        return []
    found = []
    for entry in _entries():
        if str(entry.get("character") or "") != str(character or "").strip():
            continue
        for finding in entry.get("findings") or ():
            if finding.get("reply") == digest and not finding.get("pending"):
                found.append((float(finding.get("at") or 0.0),
                              {"word": str(finding.get("word") or ""),
                               "tool": str(finding.get("tool") or ""),
                               "text": str(finding.get("text") or "")}))
    return [item for _, item in sorted(found, key=lambda pair: pair[0])]


def public(entry: dict) -> dict:
    """A note as the page shows it: never its picture's record."""
    note = str(entry.get("note") or "")
    return {"id": entry.get("id"), "character": entry.get("character", ""),
            "name": entry.get("name", ""), "created": entry.get("created"),
            "updated": entry.get("updated"), "edited": bool(entry.get("edited")),
            "note": note, "words": _words(note),
            "preview": note[:PREVIEW_CHARS] + ("…" if len(note) > PREVIEW_CHARS else ""),
            "findings": [_public_finding(finding) for finding in entry.get("findings") or ()],
            "text": combined(entry),
            # A picture of the user's own can be posed and mapped; one Conversation+
            # made has no spatial data of its own (docs/30 §11).
            "own_picture": not str(entry.get("picture") or "").startswith("plus:")}


def _public_finding(finding: dict) -> dict:
    shown = {"at": finding.get("at"), "word": finding.get("word", ""),
             "tool": finding.get("tool", ""), "text": finding.get("text", "")}
    mark = finding.get("spatial")
    if isinstance(mark, dict):
        shown["spatial"] = {"id": mark.get("id", ""), "view": bool(mark.get("view")),
                            "superseded": str(mark.get("superseded") or "")}
        shown["pending"] = bool(finding.get("pending"))
    return shown


def listing(character: str | None = None) -> list:
    """Every note, newest first; ``character``'s alone when named."""
    entries = [entry for entry in _entries()
               if character is None or entry.get("character") == str(character).strip()]
    entries.sort(key=lambda entry: -float(entry.get("updated") or 0))
    return [public(entry) for entry in entries]


def picture_of(identifier: str) -> str:
    """The record a note is of, for the page's small copy. ``""`` when none."""
    entry = get(identifier)
    return str(entry.get("picture") or "") if entry else ""


def reset() -> None:
    """Forget what was read. For the tests."""
    global _revision
    with _lock:
        _cache.update(stamp=None, entries=None)
        _revision += 1




# ------------------------------------------------------------- as sent --

def _copy_with(message, text: str, keep_pictures: bool):
    """A copy of ``message`` with ``text``, and without its pictures unless kept."""
    import copy

    import mc_llm_media

    made = copy.copy(message)
    made.versions = list(getattr(message, "versions", None) or [""])
    made.text = text
    if not keep_pictures:
        mc_llm_media.keep_given(made, message)
        made.image_path = ""
        made.image = ""
        made.image_name = ""
        if hasattr(made, "more_images"):
            made.more_images = []
    made.notes_shown = True
    return made


def note_line(word: str, entry: dict | None) -> str:
    """A picture's place in a later message: its note, or a line saying one was there."""
    said = f"{word} was shown here" if word else "A picture was shown here"
    words = prompt_note(entry)
    if not words:
        return f"[{said}. You kept no note of it.]"
    return f"[{said}. What you noted:\n{words}]"


def finding_line(finding: dict) -> str:
    """What ``@deepvision`` found, where it was found."""
    word = str(finding.get("word") or "").strip() or "the picture"
    return f"[Looking closer at {word}, you found:\n{str(finding.get('text') or '').strip()}]"


# ------------------------------------------------------------- in play --

def reference_line(word: str) -> str:
    """An earlier picture in a Conversation+ thread: one line in its place, whatever was
    noted of it (2026-12-19: "notes before that need to be pulled in by reference")."""
    return f"[{word} was shown here]" if word else "[A picture was shown here]"


def full_note_line(word: str, entry: dict | None) -> str:
    """A picture's whole note while it is in play (:func:`in_play`), or ``""``."""
    words = clean(str((entry or {}).get("note") or ""))
    if not words:
        return ""
    return f"[What you noted of {word or 'this picture'}:\n{words}]"


def _replies_of(history) -> set:
    """The digests of every version of every reply in ``history`` (``mc_plus.digest``):
    the replies of the thread a finding has to come from to be carried in it."""
    import mc_plus

    found = set()
    for message in history or ():
        if getattr(message, "role", "") != "assistant":
            continue
        versions = list(getattr(message, "versions", None) or ())
        for text in versions or [getattr(message, "text", "") or ""]:
            found.add(mc_plus.digest(text or ""))
    found.discard("")
    return found


def thread_findings(entry: dict | None, replies: set, spatial_on=None) -> list:
    """What ``@deepvision`` found in a picture in this thread -- its ``replies``
    (:func:`_replies_of`) -- in the order found: never one still pending, a spatial one
    a newer one replaced, nor a spatial one while the switch is off (``spatial_on``, a
    function asked once)."""
    asked = {}

    def on() -> bool:
        if "on" not in asked:
            asked["on"] = bool(spatial_on()) if callable(spatial_on) else _spatial_on()
        return asked["on"]

    found = []
    for finding in (entry or {}).get("findings") or ():
        if finding.get("pending") or str(finding.get("reply") or "") not in replies:
            continue
        if finding.get("tool") in SPATIAL_TOOLS:
            mark = finding.get("spatial")
            if isinstance(mark, dict) and mark.get("superseded"):
                continue
            if not on():
                continue
        found.append(finding)
    return sorted(found, key=lambda finding: float(finding.get("at") or 0.0))


MAX_IN_PLAY = 16
"""The most pictures whose notes go with one message: the message's own always, then your
last attachments, then those its words name, then the last exchange's. Any other is a
lookup away (:data:`LOOKUP`)."""

MAX_MADE_READ = 48
"""The most numbers of a reply's result lines read for the pictures it made: a batch of a
hundred has its newest read."""

MADE_NUMBERS = re.compile(r"@image\.(\d{1,5})(?:\s+to\s+@image\.(\d{1,5}))?")


def _made_numbers(text: str) -> list:
    """The numbers of the pictures a reply's result lines say it made, in order, each
    once (``mc_plus.result_line``; a range of three or more as one)."""
    import mc_plus

    numbers = []
    for line in mc_plus.RESULT.finditer(str(text or "")):
        said = line.group(0)
        if " made by @" not in said:
            continue
        made = said.split(" made by @", 1)[0]
        for match in MADE_NUMBERS.finditer(made):
            first = int(match.group(1))
            last = int(match.group(2) or first)
            if last < first or last - first > 10_000:
                last = first
            numbers.extend(range(max(first, last - MAX_MADE_READ + 1), last + 1))
    return list(dict.fromkeys(numbers))[-MAX_MADE_READ:]


def _pictures_of(key, message) -> list:
    """``[(word, records)]`` for each picture of a message of yours, first to last."""
    import mc_llm_media

    found = []
    for record in mc_llm_media.records_given(message):
        if mc_llm_media.record_is_video(record):
            continue
        try:
            number = mc_llm_media.number_of(key, record, False)
        except Exception:
            continue
        others = [each for each in mc_llm_media.records_of(key, mc_llm_media.IMAGE, number)
                  if each != record]
        found.append((f"@image.{number}", [record] + others))
    return found


def _made_by(key, message) -> list:
    """``[(word, records)]`` for each picture a reply says it made."""
    import mc_llm_media

    numbers = _made_numbers(getattr(message, "text", "") or "")
    if not numbers:
        return []
    by_number = mc_llm_media.records_by_number(key, mc_llm_media.IMAGE)
    return [(f"@image.{number}", by_number[number]) for number in numbers
            if by_number.get(number)]


def in_play(key, history, going, referred=None) -> list:
    """``[(word, records)]``: the pictures whose notes go with the message at ``going``
    (2026-12-19: "I want the LLM last reply and its image notes to be in cache, but no
    earlier"; then "the last attachments that I gave are always there in full"): your last
    attachments when the message carries none (:func:`last_given`), the last exchange's --
    those of the message the last reply answered, then those the reply made -- then those
    the message's words name (:mod:`mc_plus_refer`: *my last image*, *2 messages ago*, and
    when it names none what it may work from), then the message's own, each once; at most
    :data:`MAX_IN_PLAY`, the message's own always among them, then your last attachments,
    and those its words name before the last exchange's. ``referred``: what the message's
    words name, when it has been read already (:func:`_referred`)."""
    return [(word, records) for word, records, _ in _playing(key, history, going, referred)]


def _referred(key, history, going) -> dict:
    """What the message at ``going`` names in words (:func:`mc_plus_refer.read`), or
    nothing. Never raises."""
    try:
        import mc_plus_refer

        return mc_plus_refer.read(key, history, going)
    except Exception:
        logger.debug("Model Chain: could not read which pictures a message names in words",
                     exc_info=True)
        return {}


def last_given(history, going) -> int | None:
    """The message of your last attachments: the newest message of yours, up to and
    including the one at ``going``, that carried a picture or a video -- or ``None``
    (2026-12-19: "the last attachments that I gave are always there in full. But messages
    before that should just be the reference to its note")."""
    import mc_llm_media

    history = list(history or ())
    if going is None or not 0 <= going < len(history):
        return None
    for index in range(going, -1, -1):
        if getattr(history[index], "role", "") == "user" and mc_llm_media.records_given(history[index]):
            return index
    return None


def _playing(key, history, going, referred=None) -> list:
    """``[(word, records, source)]`` for :func:`in_play`: ``source`` is ``"own"``,
    ``"last"`` (your last attachments, when the message carries none: :func:`last_given`),
    ``"named"`` (by the message's words), ``"asked"`` (the message the last reply
    answered) or ``"made"`` (by the last reply). The message's own always, then your last
    attachments, then what its words name, then the last exchange's, as room allows."""
    import mc_llm_media

    history = list(history or ())
    if going is None or not 0 <= going < len(history):
        return []
    own = [(word, records, "own") for word, records in _pictures_of(key, history[going])]
    given = last_given(history, going)
    last = []
    if given is not None and given != going:
        last = [(word, records, "last") for word, records in _pictures_of(key, history[given])
                if word not in {each for each, _, _ in own}]
    reply = next((index for index in range(going - 1, -1, -1)
                  if getattr(history[index], "role", "") == "assistant"), None)
    before = []
    if reply is not None:
        asked = next((index for index in range(reply - 1, -1, -1)
                      if getattr(history[index], "role", "") == "user"), None)
        if asked is not None:
            before += [(word, records, "asked") for word, records in _pictures_of(key, history[asked])]
        before += [(word, records, "made") for word, records in _made_by(key, history[reply])]
    if referred is None:
        referred = _referred(key, history, going)
    room = max(MAX_IN_PLAY - len(own), 0)
    last = last[:room]
    taken = {word for word, _, _ in own + last}
    named = []
    try:
        import mc_plus_refer

        wanted = mc_plus_refer.in_play(referred or {})
    except Exception:
        wanted = []
    if wanted:
        # A picture of the last exchange keeps its source: the last reply's call, with its
        # prompt, is in the prompt already.
        sources = {word: source for word, _, source in before}
        by_number = mc_llm_media.records_by_number(key, mc_llm_media.IMAGE)
        for word in wanted:
            try:
                number = int(word.split(".", 1)[1])
            except (IndexError, ValueError):
                continue
            if word in taken or not by_number.get(number):
                continue
            taken.add(word)
            named.append((word, by_number[number], sources.get(word, "named")))
    earlier = []
    for word, records, source in before:
        if word not in taken:
            taken.add(word)
            earlier.append((word, records, source))
    room -= len(last)
    named = named[:room]
    room -= len(named)
    return last + (earlier[-room:] if room else []) + named + own


def entry_of(records, character: str) -> dict | None:
    """``character``'s note of a picture kept under ``records``: the same picture kept
    under another record (a macro's output attached later) is one picture, and every
    copy's note is read as one (2026-12-19, :func:`merged`). ``None`` when none has one."""
    found = []
    for record in dict.fromkeys(str(record or "") for record in records or ()):
        entry = find(record, character)
        if entry is not None:
            found.append(entry)
    if len(found) < 2:
        return found[0] if found else None
    return merged(found)


def merged(entries: list) -> dict:
    """Several copies' notes of one picture read as one: the note an edited copy's (the
    last edited), else the first written's; the findings every copy's, in the order they
    were found. Before 2026-12-19 the first record's note alone was read, so a picture a
    macro made and you named later carried the made one's note and none of the findings
    kept under the copy you named."""
    written = [entry for entry in entries if str(entry.get("note") or "").strip()]
    edited = [entry for entry in written if entry.get("edited")]
    if edited:
        base = max(edited, key=lambda entry: float(entry.get("updated") or 0))
    elif written:
        base = min(written, key=lambda entry: float(entry.get("created") or 0))
    else:
        base = entries[0]
    findings = [finding for entry in entries for finding in entry.get("findings") or ()
                if isinstance(finding, dict)]
    findings.sort(key=lambda finding: float(finding.get("at") or 0))
    return {**base, "findings": findings}


def lines_for(word: str, entry: dict | None, replies: set, spatial_on=None) -> list:
    """``[(kind, line)]``: a picture's whole note and what this thread found in it."""
    lines = []
    note = full_note_line(word, entry)
    if note:
        lines.append(("note", note))
    for finding in thread_findings(entry, replies, spatial_on):
        lines.append(("finding", finding_line({**finding, "word": word or finding.get("word")})))
    return lines


LOOKUP = re.compile(r"<notes[ \t]{1,3}of[ \t]{0,3}=[ \t]{0,3}[\"'‘’“”]?[ \t]{0,3}(@(?:image|video)\.(\d{1,5}))"
                    r"[ \t]{0,3}[\"'‘’“”]?[ \t]{0,3}/?[ \t]{0,3}>", re.IGNORECASE)
"""A reply's lookup of a picture's notes, ``<notes of="@image.7"/>``, or of what was
written down about a video, ``<notes of="@video.2"/>`` (2026-12-19). On one line, and
short: what is held back while it may still become one (:data:`LOOKUP_STARTED`) always
covers it, so the text a page is given only ever grows."""

LOOKUP_CLOSE = re.compile(r"</notes[ \t]{0,3}>", re.IGNORECASE)
"""A closing tag a model may write after its lookup, shown to no one."""

_SPACED_LOOKUP = re.compile(r"(?<=\s)(?:" + LOOKUP.pattern + r")(?:[ \t]{0,3}"
                            + LOOKUP_CLOSE.pattern + r")?[ \t]?", re.IGNORECASE)
"""A lookup after a space, with one space after it: taken out, it leaves one."""

LOOKUP_STARTED = re.compile(r"</?(?:n(?:o(?:t(?:e(?:s(?:[ \t][^<>\n]{0,60})?[ \t]{0,3})?)?)?)?)?$",
                            re.IGNORECASE)
"""The start of what may still become a lookup, at the end of a reply being written: held
back from the page until it is one or is not."""


def looked_up(key, history, word: str, character: str) -> str:
    """What a reply's lookup of ``word`` (``@image.7``) puts after its tag: the picture's
    whole note and what this thread found in it, or a line saying there is none; for a
    video (``@video.2``) what was written down about it."""
    import mc_llm_media

    video = re.fullmatch(r"@video\.(\d{1,5})", str(word or "").strip(), re.IGNORECASE)
    if video:
        word = f"@video.{int(video.group(1))}"
        try:
            found = mc_llm_media.video_note(key, word, character)
        except Exception:
            found = ""
        return found or f"[There is no {word} in this conversation.]"
    match = re.fullmatch(r"@image\.(\d{1,5})", str(word or "").strip(), re.IGNORECASE)
    if not match:
        return f"[{word} is not a picture of this conversation.]"
    number = int(match.group(1))
    try:
        records = mc_llm_media.records_of(key, mc_llm_media.IMAGE, number)
    except Exception:
        records = []
    word = f"@image.{number}"
    if not records:
        return f"[There is no {word} in this conversation.]"
    lines = [line for _, line in lines_for(word, entry_of(records, character),
                                           _replies_of(history))]
    if not lines:
        return f"[You kept no note of {word}.]"
    return "\n".join(lines)


def without_lookups(text: str) -> str:
    """``text`` with every lookup taken out: what a reply shows and keeps."""
    text = _SPACED_LOOKUP.sub("", str(text or ""))
    return LOOKUP_CLOSE.sub("", LOOKUP.sub("", text))


def shown_so_far(text: str) -> str:
    """A reply being written as the page is shown it: without its lookups, and without
    the start of one it may be writing (:data:`LOOKUP_STARTED`)."""
    text = without_lookups(text)
    started = LOOKUP_STARTED.search(text)
    return text[:started.start()] if started else text


def _joined_words(text: str, lines: list) -> str:
    """``lines`` after a message's words -- after the number a Conversation+ thread
    puts first, as the media lines go."""
    import mc_llm_media

    extra = "\n".join(line for line in lines if line)
    if not extra:
        return text
    label = mc_llm_media.LABEL.match(text)
    if label:
        rest = text[label.end():].lstrip()
        return f"{label.group(0)} {extra}" + (f"\n{rest}" if rest else "")
    return extra + (f"\n{text}" if text.strip() else "")


def as_sent(key, history, spent: bool = False, once: bool = True) -> list:
    """``history`` as a thread's prompts send its pictures: under *Only with its
    message* (``once``) every picture of yours but those of the message being answered
    -- the last of yours, unless ``spent`` (the prompt the next message will begin) --
    as its note (:func:`note_line`); in every thread, what ``@deepvision`` found in the
    message that asked for it (:func:`findings_for_reply`). Copies; never raises on a
    picture it cannot read.

    In a Conversation+ thread (2026-12-19) an earlier picture is one line instead
    (:func:`reference_line`), nothing is put where it was found, and the message being
    answered carries the notes and findings of the pictures in play (:func:`in_play`),
    what was written down about the videos in play and the prompt a macro made each from
    (:func:`_with_in_play`). It shows a picture only with its message whatever ``once``
    says (2026-12-19), so no earlier picture goes again. So the prompt the next message
    begins with -- the cache -- holds a number for each picture and video, and no note."""
    import mc_llm_media

    history = list(history or ())
    if not history:
        return history
    character = str(getattr(key, "character", "") or "")
    going = None if spent else mc_llm_media.last_user(history)
    shown = list(history)
    plus = _is_plus(key)
    # A Conversation+ thread shows a picture only with its message, whatever its choice
    # (mc_llm_conversation_ops._picture_mode).
    once = once or plus
    if once:
        for index, message in enumerate(history):
            if index == going or getattr(message, "role", "") != "user":
                continue
            if getattr(message, "notes_shown", False):
                continue
            records = [record for record in mc_llm_media.records_in(message)
                       if not mc_llm_media.record_is_video(record)]
            if not records:
                continue
            lines = []
            about = []
            for record in records:
                try:
                    word = f"@image.{mc_llm_media.number_of(key, record, False)}"
                except Exception:
                    word = ""
                lines.append(reference_line(word) if plus
                             else note_line(word, find(record, character)))
                about.append(("note", word, lines[-1]))
            shown[index] = _copy_with(message, _joined_words(str(message.text or ""), lines),
                                      keep_pictures=False)
            mc_llm_media.noted(shown[index], message, about)
    if plus:
        return _with_in_play(key, shown, history, going, character)
    try:
        import mc_plus
    except Exception:
        return shown
    spatial_on = None
    for index, message in enumerate(shown):
        if getattr(message, "role", "") != "assistant" or index == 0:
            continue
        found = findings_for_reply(character, mc_plus.digest(getattr(message, "text", "")))
        if any(finding["tool"] in SPATIAL_TOOLS for finding in found):
            if spatial_on is None:
                spatial_on = _spatial_on()
            if not spatial_on:
                # Off is off (docs/30 §9.1): kept, and left out of every prompt.
                found = [finding for finding in found if finding["tool"] not in SPATIAL_TOOLS]
        if not found:
            continue
        before = index - 1
        while before >= 0 and getattr(shown[before], "role", "") != "user":
            before -= 1
        if before < 0 or getattr(shown[before], "findings_shown", False):
            continue
        asked = shown[before]
        made = _copy_with(asked, str(asked.text or "") + "\n" + "\n".join(
            finding_line(finding) for finding in found), keep_pictures=True)
        mc_llm_media.noted(made, asked, [("finding", finding["word"], finding_line(finding))
                                         for finding in found])
        made.findings_shown = True
        shown[before] = made
    return shown


def _is_plus(key) -> bool:
    try:
        import mc_plus

        return mc_plus.is_plus(key)
    except Exception:
        return False


def _with_in_play(key, shown: list, history: list, going, character: str) -> list:
    """``shown`` with the message at ``going`` carrying, after its number and before its
    words, what its words name (:func:`mc_plus_refer.lines`) and the notes and findings
    of the pictures in play (:func:`in_play`, read off ``history``, whose earlier messages
    still hold their pictures, or say what they held: ``mc_llm_media.records_given``),
    what was written down about the videos in play (:func:`_videos_in_play`), and for each
    but the message's own and the last reply's results the prompt a macro made it from
    (:func:`mc_llm_media.made_line`, or what the message that carried it kept): the end of
    the prompt, so the prompt before it stays as the last one had it. The pictures themselves are
    never sent again: their notes are (2026-12-19: "We should not be attaching back the
    raw images ... the prompt should be in the notes for media the model generated")."""
    import mc_llm_media

    if going is None or not 0 <= going < len(shown):
        return shown
    message = shown[going]
    if getattr(message, "in_play_shown", False):
        return shown
    referred = _referred(key, history, going)
    try:
        pictures = _playing(key, history, going, referred)
    except Exception:
        logger.debug("Model Chain: could not read which pictures are in play", exc_info=True)
        pictures = []
    replies = _replies_of(history)
    asked = {}

    def spatial_on() -> bool:
        if "on" not in asked:
            asked["on"] = _spatial_on()
        return asked["on"]

    try:
        kept = mc_llm_media.made_kept(history)
    except Exception:
        kept = {}
    lines, about = [], []
    try:
        import mc_plus_refer

        for line in mc_plus_refer.lines(referred or {}):
            lines.append(line)
            about.append(("note", "", line))
    except Exception:
        logger.debug("Model Chain: could not say which pictures a message names", exc_info=True)
    for word, records, source in pictures:
        # The prompt a macro made it from: the message's own carries it in its place, and
        # the last reply's call is in the prompt already.
        if source not in ("own", "made"):
            line = _made_line(key, word) or kept.get(word, "")
            if line:
                lines.append(line)
                about.append(("note", word, line))
        for kind, line in lines_for(word, entry_of(records, character), replies, spatial_on):
            lines.append(line)
            about.append((kind, word, line))
    for word in _videos_in_play(key, history, going, referred):
        for line in (_made_line(key, word) or kept.get(word, ""),
                     _video_line(key, word, character)):
            if line:
                lines.append(line)
                about.append(("video", word, line))
    if not lines:
        return shown
    made = _copy_with(message, _joined_words(str(message.text or ""), lines),
                      keep_pictures=True)
    made.notes_shown = getattr(message, "notes_shown", False)
    made.in_play_shown = True
    mc_llm_media.noted(made, message, about)
    shown = list(shown)
    shown[going] = made
    return shown


def _videos_in_play(key, history: list, going: int, referred) -> list:
    """The videos whose descriptions go with the message at ``going`` in a Conversation+
    thread, each once: those its words name, your last attachments' when they were a
    video, and the one the message the last reply answered carried. The message's own is
    sent as itself (``mc_llm_media.carried``), never here."""
    import mc_llm_media

    words = [word for word in (referred or {}).get("media") or () if word.startswith("@video.")]
    indexes = []
    given = last_given(history, going)
    if given is not None and given != going:
        indexes.append(given)
    reply = next((index for index in range(going - 1, -1, -1)
                  if getattr(history[index], "role", "") == "assistant"), None)
    if reply is not None:
        asked = next((index for index in range(reply - 1, -1, -1)
                      if getattr(history[index], "role", "") == "user"), None)
        if asked is not None:
            indexes.append(asked)
    for index in indexes:
        for record in mc_llm_media.records_given(history[index]):
            if not mc_llm_media.record_is_video(record):
                continue
            try:
                word = f"@video.{mc_llm_media.number_of(key, record, True)}"
            except Exception:
                continue
            if word not in words:
                words.append(word)
    own = set()
    for record in mc_llm_media.records_given(history[going]):
        if mc_llm_media.record_is_video(record):
            try:
                own.add(f"@video.{mc_llm_media.number_of(key, record, True)}")
            except Exception:
                pass
    return [word for word in words if word not in own]


def _video_line(key, word: str, character: str) -> str:
    """What ``character`` wrote down about ``word`` (``@video.N``), whole
    (:func:`mc_llm_media.video_note`), or ``""``."""
    import mc_llm_media

    try:
        return mc_llm_media.video_note(key, word, character)
    except Exception:
        logger.debug("Model Chain: could not read what was written down about a video",
                     exc_info=True)
        return ""


def _made_line(key, word: str) -> str:
    """The prompt a macro made ``word`` from (:func:`mc_llm_media.made_line`), or ``""``."""
    import mc_llm_media

    try:
        kind, number = word.lstrip("@").split(".", 1)
        return mc_llm_media.made_line(mc_llm_media.made_by(key, kind, int(number)))
    except Exception:
        return ""


def _spatial_on() -> bool:
    try:
        import mc_spatial_tools

        return mc_spatial_tools.enabled()
    except Exception:
        return False


# ---------------------------------------------------------- the first note --

NOTE_TOKENS = NOTE_TOKENS_MOST
"""What the character may write when asked for its first notes, in tokens: the same
5,000 a note may hold (2026-12-19; 2,048 before)."""
NOTE_WORDS = 160
"""About how long a first note is asked to be."""


def note_question(count: int) -> str:
    """What the character is asked after a reply that saw ``count`` pictures: a note of
    each, in its own words, for when it can no longer see them."""
    which = ("the picture you were just shown" if count == 1
             else f"each of the {count} pictures you were just shown, in the order they came")
    return (f"Write down what you saw in {which}, in your own words, as a note for later: "
            "from the next message on you will not see it again, only your note. Say what "
            "it shows, who and what is in it and where, the colours, the light, the style, "
            "and any words written in it. Put first what matters most to this "
            f"conversation. About {NOTE_WORDS} words each. Answer with JSON alone: "
            '{"notes": ["…"]}, one note for each picture.')


def note_schema(count: int) -> dict:
    """llama-server's ``response_format`` for :func:`note_question`'s answer."""
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "picture_notes", "schema": {
            "type": "object", "additionalProperties": False, "required": ["notes"],
            "properties": {"notes": {"type": "array", "minItems": count, "maxItems": count,
                                     "items": {"type": "string", "minLength": 1}}}}}}}


def read_notes(text: str, count: int) -> list:
    """The notes in an answer to :func:`note_question`: ``count`` strings, ``""`` for one
    it did not write. Read as a server that ignored the schema may answer too: the first
    object with ``notes``, else, for one picture, the whole answer."""
    import re

    text = str(text or "")
    for opening in re.finditer(r"\{", text):
        try:
            found, _ = json.JSONDecoder().raw_decode(text, opening.start())
        except ValueError:
            continue
        if isinstance(found, dict) and isinstance(found.get("notes"), list):
            notes = [clean(item) if isinstance(item, str) else "" for item in found["notes"]]
            return (notes + [""] * count)[:count]
    if count == 1 and text.strip() and "{" not in text:
        return [clean(text)]
    return [""] * count


__all__ = ["CHARS_PER_TOKEN", "DIRNAME", "MAX_FINDING", "MAX_FINDINGS", "MAX_NOTE",
           "MAX_SPATIAL_FINDING", "NOTE_TOKENS", "NOTE_TOKENS_MOST", "NoteError",
           "PROMPT_CHARS", "SPATIAL_TOOLS", "add_finding", "as_sent", "clean", "combined",
           "delete", "delete_finding", "edit", "entry_id", "entry_of", "find", "finding_limit",
           "finding_text",
           "finding_line", "findings_for_reply", "get", "has_spatial", "listing",
           "note_line", "note_question", "note_schema", "picture_of", "prompt_note",
           "public", "read_notes", "revision", "root", "save_note", "stamp_pending"]
