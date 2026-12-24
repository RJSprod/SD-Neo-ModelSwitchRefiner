"""Notes of the pictures a Conversation+ reply's macros made (docs/28 §83).

2026-12-19, at the user's word ("yes build it behind the switch, default off"), after
the in-play notes of the same day (docs/28 §82): a note is written only of a picture
the model saw, attached or named, so what a macro made had none, and the next message
carried nothing of it but its number. With **Note what macros make** on, in
Conversation+'s ⚙ Settings, the character looks at what a reply's macros made once the
last of the reply's results is in, and writes a note of each picture as it does of
yours: what is in it, and where it differs from what its prompt asked for. The next
message carries those notes, since the pictures of the last reply are in play
(:func:`mc_llm_picture_notes.in_play`), and a later one looks them up.

What is looked at: the newest run of each of the reply's calls -- an earlier run of
Again or Reroll is not -- their pictures taken in turn across the calls, at most
:data:`MAX_PICTURES`; a picture with a note already is not asked again, and a video
never (2026-12-15: a made video is seen only with ``@video.N``). It is asked as the
thread's own next prompt with one more message of pictures, so llama-server reads only
them; the question is never part of the thread. It gives way: a reply that begins, in
any thread, stops it (:func:`give_way`), and a picture it did not get to keeps no note.
Off, nothing here runs, and a thread is as it was before.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time

logger = logging.getLogger("model_chain")

SWITCH = "plus_note_made"
"""The preference that says whether the pass runs, for every Conversation+ thread."""

MAX_PICTURES = 8
"""The most pictures looked at after one reply: the newest run of each call, one of
each in turn."""

LIMIT_SECONDS = 180.0
"""How long the pass may take, its wait for the card included."""

WATCH_SECONDS = 0.2

TOKENS_EACH = 400
"""Reply tokens a picture: a note of about 160 words and its share of the JSON."""

_lock = threading.Lock()
_running: dict = {}


# ---------------------------------------------------------------- the switch --

def enabled() -> bool:
    """Whether the pass runs. Off by default, and when the preference cannot be read."""
    try:
        import mc_llm_state

        return bool(mc_llm_state.preferences().get(SWITCH))
    except Exception:
        logger.debug("Model Chain: the Note what macros make switch could not be read",
                     exc_info=True)
        return False


def set_enabled(on: bool) -> bool:
    """Turn it on or off. Off stops a pass under way."""
    import mc_llm_state

    mc_llm_state.remember(**{SWITCH: bool(on)})
    if not on:
        _stop_all(gave_way=False)
    logger.info("Model Chain: Conversation+ — Note what macros make is %s",
                "on" if on else "off")
    return bool(on)


# ------------------------------------------------------------- which pictures --

def newest_runs(key, calls) -> list:
    """For each of ``calls`` (a reply's, :func:`mc_plus.reply_jobs`), in order, the
    pictures the newest finished run of it in ``key``'s thread made: ``[[(record,
    number)]]`` (:func:`mc_plus_jobs.newest_pictures`)."""
    import mc_plus_jobs

    return mc_plus_jobs.newest_pictures(key, calls)


def in_turn(runs, most: int = MAX_PICTURES) -> list:
    """``runs``' pictures taken one of each in turn -- the first of every run, then the
    second -- up to ``most``, then in the thread's order (their numbers)."""
    runs = [list(run) for run in runs or () if run]
    taken = []
    depth = 0
    while len(taken) < most and any(depth < len(run) for run in runs):
        for run in runs:
            if depth < len(run):
                taken.append(run[depth])
                if len(taken) >= most:
                    break
        depth += 1
    return sorted(taken, key=lambda item: item[1])


def to_note(key) -> list:
    """``[(record, number)]``: the pictures the thread's last reply made that are to be
    noted -- the newest run of each of its calls, a picture with a note and one whose
    file is gone left out, at most :data:`MAX_PICTURES`. Empty when the thread does not
    end on a reply."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store_module
    import mc_llm_media
    import mc_llm_picture_notes as notes
    import mc_plus
    import mc_plus_jobs

    conversation, _ = store_module.read(service.chats(), key)
    messages = list(getattr(conversation, "messages", None) or ())
    if not messages or getattr(messages[-1], "role", "") != "assistant":
        return []
    reply = messages[-1]
    calls = mc_plus.reply_jobs(conversation).get(mc_plus.digest(getattr(reply, "text", "") or ""))
    if not calls:
        return []
    by_number = mc_llm_media.records_by_number(key, mc_llm_media.IMAGE)
    character = str(getattr(key, "character", "") or "")
    runs = []
    for run in newest_runs(key, calls):
        kept = []
        for record, number in run:
            entry = notes.entry_of(by_number.get(number) or [record], character)
            if entry is not None and str(entry.get("note") or "").strip():
                continue
            if mc_plus_jobs.output_file(record) is None:
                continue
            kept.append((record, number))
        runs.append(kept)
    return in_turn(runs)


# --------------------------------------------------------------- the question --

def question(words) -> str:
    """What the character is asked of the pictures ``words`` (``@image.12``) name, in
    the order they are sent."""
    import mc_llm_picture_notes as notes

    words = [str(word) for word in words or ()]
    count = len(words)
    which = (f"This is {words[0]}, the picture" if count == 1
             else f"These are {', '.join(words[:-1])} and {words[-1]}, in that order: the "
                  f"{count} pictures")
    each = "it" if count == 1 else "each"
    return (f"{which} your macros made for your last reply. Write down what you see in "
            f"{each}, in your own words, as a note for later: from the next message on you "
            "will not see it again, only your note. Say what it shows, who and what is in "
            "it and where, the colours, the light, the style, and any words written in it, "
            "and then where it differs from what its prompt asked for. Put first what "
            f"matters most to this conversation. About {notes.NOTE_WORDS} words each. "
            'Answer with JSON alone: {"notes": ["…"]}, one note for each picture, in the '
            "order they came.")


def picture_url(record: str) -> str:
    """A made picture as a request carries it, at Setup's picture detail; ``""`` when
    it cannot be read."""
    import mc_llm_vision
    import mc_plus_jobs
    from prompt_master.imaging.preprocess import as_data_url

    found = mc_plus_jobs.output_file(record)
    if found is None:
        return ""
    try:
        return as_data_url(mc_llm_vision.for_model(found.read_bytes(),
                                                   mc_llm_vision.picture_detail()))
    except Exception:
        logger.warning("Model Chain: a picture a macro made could not be read",
                       exc_info=True)
        return ""


def request_for(key, urls, words, schema: bool = True):
    """The thread as it stands and one more message, the pictures and the question:
    asked as the refine pass is (:func:`mc_llm_conversation_ops.plus_request`), so
    llama-server reads only the message; ``None`` for an empty thread."""
    import mc_llm_conversation_ops as ops
    import mc_llm_picture_notes as notes
    import mc_llm_thinking

    parts = [{"type": "image_url", "image_url": {"url": url}} for url in urls]
    parts.append({"type": "text", "text": question(words)})
    tokens = max(notes.NOTE_TOKENS, TOKENS_EACH * len(urls))
    request = ops.plus_request(key, parts, tokens)
    if request is None:
        return None
    thinking = mc_llm_thinking.silent(request.thinking)
    return dataclasses.replace(request, temperature=ops.NOTE_TEMPERATURE,
                               top_p=ops.DESCRIBE_TOP_P, thinking=thinking,
                               max_tokens=ops._reply_budget(tokens, thinking,
                                                            ops._context_of(key)),
                               fields=notes.note_schema(len(urls)) if schema else {})


# -------------------------------------------------------------------- the pass --

class _Pass:
    def __init__(self, key, then):
        import mc_llm_sessions as sessions

        self.key = key
        self.then = then
        self.again = False
        self.gave_way = False
        self.stop = sessions.Cancellation()


def start(key, then=None) -> bool:
    """After the last of a thread's results is written (:mod:`mc_plus_jobs`): note what
    its last reply made, in the background, then call ``then`` -- the read-ahead. False,
    having done nothing, while the switch is off: the caller reads ahead at once. A
    thread's results that come while its pass runs are looked at by the same pass."""
    if not enabled() or key is None:
        return False
    ident = (str(getattr(key, "character", "") or ""), str(getattr(key, "thread_id", "") or ""))
    with _lock:
        running = _running.get(ident)
        if running is not None and not running.stop.is_set():
            running.again = True
            if then is not None:
                running.then = then
            return True
        made = _Pass(key, then)
        _running[ident] = made
    threading.Thread(target=_run, args=(ident, made), name="mc-plus-made-notes",
                     daemon=True).start()
    return True


def give_way() -> None:
    """A reply begins: every pass stops, and what it had not noted keeps no note."""
    _stop_all(gave_way=True)


def _stop_all(gave_way: bool) -> None:
    with _lock:
        for running in _running.values():
            if gave_way:
                running.gave_way = True
            running.stop.cancel()


def running(key) -> bool:
    """Whether a pass is under way in ``key``'s thread."""
    ident = (str(getattr(key, "character", "") or ""), str(getattr(key, "thread_id", "") or ""))
    with _lock:
        return ident in _running


def _run(ident, made: _Pass) -> None:
    then = None
    try:
        while True:
            try:
                note(made.key, made.stop)
            except Exception:
                logger.warning("Model Chain: Conversation+ — what the macros made could not "
                               "be noted", exc_info=True)
            with _lock:
                if made.again and not made.stop.is_set():
                    made.again = False
                    continue
                if _running.get(ident) is made:
                    _running.pop(ident, None)
                then = None if made.gave_way else made.then
                break
    finally:
        with _lock:
            if _running.get(ident) is made:
                _running.pop(ident, None)
    if then is not None:
        try:
            then()
        except Exception:
            logger.debug("Model Chain: could not read a thread ahead after its notes",
                         exc_info=True)


def note(key, stop) -> int:
    """Note the pictures :func:`to_note` names, and keep each note: how many were kept.
    Nothing while a reply is being written in the thread; ``stop`` ends it."""
    import mc_llm_conversation_ops as ops
    import mc_llm_picture_notes as notes

    if stop.is_set() or ops.for_conversation(key) is not None:
        return 0
    chosen = to_note(key)
    if not chosen or stop.is_set():
        return 0
    sent = []
    for record, number in chosen:
        url = picture_url(record)
        if url:
            sent.append((record, number, url))
    if not sent:
        return 0
    urls = [url for _, _, url in sent]
    words = [f"@image.{number}" for _, number, _ in sent]
    logger.info("Model Chain: Conversation+ — the character is asked to note %d picture(s) "
                "the macros made", len(sent))
    started = time.monotonic()
    deadline = started + LIMIT_SECONDS
    request = request_for(key, urls, words)
    if request is None:
        return 0
    answer, failure, why = _ask(request, stop, deadline)
    if failure == "failed" and time.monotonic() < deadline and not stop.is_set():
        request = request_for(key, urls, words, schema=False)
        if request is None:
            return 0
        answer, failure, why = _ask(request, stop, deadline)
    if failure:
        if failure == "stopped":
            logger.info("Model Chain: Conversation+ — noting what the macros made gave way "
                        "after %.1f s", time.monotonic() - started)
        else:
            logger.warning("Model Chain: Conversation+ — the pictures the macros made could "
                           "not be noted (%s)",
                           "it took too long" if failure == "slow" else _short(why))
        return 0
    label = ops._model_label()
    character = str(getattr(key, "character", "") or "")
    kept = 0
    for (record, _number, _url), words_of in zip(sent, notes.read_notes(answer, len(sent))):
        if not words_of:
            continue
        try:
            notes.save_note(record, character, words_of, model=label)
            kept += 1
        except Exception:
            logger.warning("Model Chain: a picture note could not be kept", exc_info=True)
    if kept < len(sent):
        logger.warning("Model Chain: Conversation+ — %d of %d picture(s) the macros made got "
                       "no note", len(sent) - kept, len(sent))
    logger.info("Model Chain: Conversation+ — %d note(s) of what the macros made written in "
                "%.1f s", kept, time.monotonic() - started)
    return kept


def _ask(request, stop, deadline: float) -> tuple:
    """``(answer, failure, why)``, as :func:`mc_llm_conversation_ops._ask_check`:
    ``"stopped"`` when ``stop`` was set, ``"slow"`` past ``deadline``, ``"failed"``
    with the server's words. The stream is always drained: the card is let go only at
    its end."""
    import mc_llm_sessions as sessions

    token = sessions.Cancellation()
    done = threading.Event()

    def watch():
        while not done.wait(WATCH_SECONDS):
            if stop.is_set() or time.monotonic() >= deadline:
                token.cancel()
                return

    threading.Thread(target=watch, name="mc-plus-made-notes-watch", daemon=True).start()
    answer, failure, why = "", "", ""
    try:
        for event in sessions.conversation(request, token):
            if event.kind == sessions.DONE:
                answer = event.text or ""
            elif event.kind == sessions.FAILED:
                failure, why = "failed", event.text or ""
            elif event.kind == sessions.CANCELLED:
                failure = "stopped" if stop.is_set() else "slow"
    except Exception as exc:
        failure, why = "failed", str(exc)
    finally:
        done.set()
    return answer, failure, why


def _short(text) -> str:
    text = " ".join(str(text or "").split())
    return text[:160] + ("…" if len(text) > 160 else "")


def reset() -> None:
    """Forget every pass. For the tests."""
    _stop_all(gave_way=False)
    with _lock:
        _running.clear()


__all__ = ["LIMIT_SECONDS", "MAX_PICTURES", "SWITCH", "enabled", "give_way", "in_turn",
           "newest_runs", "note", "picture_url", "question", "request_for", "running",
           "set_enabled", "start", "to_note"]
