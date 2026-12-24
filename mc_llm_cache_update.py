"""The cache update: the conversation read again in the background, so the next
message reads only what is new.

llama-server's prompt cache is the conversation *as it was last read*, and a
prompt is resumed at the longest common prefix. Two things make the next prompt
part from that cache, and for each this sends the conversation as the next
prompt will have it, on a thread nobody waits for, with one token asked for and
thrown away; llama-server reads it from where it parts from its cache and keeps
it.

* **A thread's emotion changed** (:mod:`mc_llm_emotions`): the emotion ends the
  thread's system prompt, which is the front of every prompt, so the next
  message would read the whole conversation again before its first word -- on
  the Intel GPU, at 25 to 90 tokens a second, a long thread is minutes. The
  change sets this going at once (``mc_llm_conversation_ops.rewarm``), while
  you are still typing.
* **A reply started from your words** (:mod:`mc_llm_start_with`): the reply was
  written after the words as a prefill, and is saved with them; read again, so
  whatever was read differently where the model's words joined yours is
  made good.

The request is built when the update's turn has come (``build``), so a reply
being written meanwhile is in it, and the emotion is the one the thread has by
then.

**It follows the language model's own rules, whatever the model.** It waits
for its turn exactly as a reply does -- the same acquisition
(``mc_llm_sessions._Gpu``): for an image generation on its card, a Voice Box
render, another language-model job -- under the name *the cache update*, and
it gives up when a message in the same conversation takes its place
(below) or when no server is running, in which case there is no cache to
update and the next message reads the conversation as it would anyway. It
never starts or restarts a server (``warm_client``).

**The thread you are on goes first** (2026-12-21: a message waited 3.5 minutes
behind two other threads read whole after a restart). A message sent in any
conversation, and a Conversation+ thread opened, stop every *other* conversation's
update -- waiting or reading, the reading's request ended where it is -- but a
re-roll's giving back (:func:`give_way`); and while a reply of another conversation
is under way an update does not take the card (:func:`_after_replies`).

**Two forms, the same reading.** Where the chat template renders a reply that a
request ends on (which llama-server continues) the same way as a past reply --
asked of llama-server itself, ``/apply-template`` with the request's own
template fields (:func:`continues`) -- the request ends on the reply, and its
slot is saved, so a restart resumes exactly (Gemma 4 with its thought marker
kept, :mod:`mc_llm_template`, is such a template). Everywhere else -- Gemma 4's
own template, which drops the empty thought marker from past replies, or any
other that writes the newest reply differently -- the reply is sent finished,
followed by a placeholder message of yours: every template renders a past
reply the same way in both, and llama-server sets a resume point at the start
of the last message of yours for a model that cannot roll its cache back
freely (a sliding window without the full cache, a hybrid), so the next message
resumes exactly where its own words begin. That slot is not saved: it holds the
placeholder. A conversation that ends on a message of yours is sent as it is,
and its slot is not saved either.

**How far it has read** is asked of llama-server (``return_progress``,
:mod:`mc_llm_reading`) and kept on the update as it comes: a message waiting
for it says it -- *Waiting for the cache update… 45% of 26,113 tokens, about 20 s
left* -- and so do both pages' quiet line, with a bar that fills (2026-12-08:
"I would like to have seen some sort of progress dialogue for that waiting").

**A message in the same conversation** waits for an update that is reading,
and says so at once: *Waiting for the cache update…* (:func:`wait`). One sent
while the update is still waiting for its turn takes its place instead -- it
reads the same conversation as part of its own prompt, so nothing is waited for
twice. **Another change** while one is waiting replaces it, and one while it is
reading has it read once more when it is done (:func:`schedule`). The pages are
told an update is pending and when it ends (``cache_update`` on the conversation
feed and the snapshot), and draw a quiet *Updating cache…* meanwhile.
"""

from __future__ import annotations

import logging
import threading
import time

import mc_llm_thinking

logger = logging.getLogger("model_chain")

LABEL = "the cache update"
"""The language model's lock is held under this name, so anything that waits
for it is told *Waiting for the cache update…*."""

WAITING = "Waiting for the cache update…"

WAIT_LIMIT = 180.0
"""Seconds a reply waits for its conversation's update while hearing nothing of
it before going ahead anyway: a reading that reports how far it has got
(:mod:`mc_llm_reading`) is waited for however long it takes -- a conversation
read again whole is minutes on a slow card -- and this is for one that hung, or
a server too old to report."""

POLL = 0.1

TELL_EVERY = 0.5
"""Seconds between two reports of the reading to the pages, and to a message
waiting for it: llama-server reports once a batch, which on a fast card is many
times a second."""

LINE = "Updating cache…"

RESTORE = "Bringing the conversation back after the re-roll…"
"""The line of the update a re-rolled prompt leaves behind (:mod:`mc_plus_jobs`): the
re-roll read the conversation only up to the call it wrote again, so llama-server's
cache no longer holds the rest, and it is read again at once, saying so (2026-12-10:
"I'm okay with this reload. I just want it to be very explicitly shown within the
progress dialog")."""

RESTORE_WAITING = "Waiting for the conversation to come back after the re-roll…"
"""What a reply waiting for that update says."""
"""The pages' quiet line while the update reads, before how far it has got."""

BACK = "The pictures are done: bringing the language model back…"
"""The line of the reading that starts the language model again after it left its card for
pictures (:mod:`mc_card_queue`)."""

RENDER_TIMEOUT = 15.0

PROBE = "."
"""The placeholder message of yours after the reply, in the form that sends the
reply finished, and in the rendering the continued one is compared with. What
it says does not matter; that it follows does."""


class _Update:
    """One conversation's update: whether it has ended, whether it has begun
    reading, the stop a message or a newer update that takes its place presses,
    whether a newer update took it (and so says when the pages are done), and
    the build of a change that came while it read."""

    def __init__(self):
        import mc_llm_sessions as sessions

        self.done = threading.Event()
        self.reading = False
        self.cancel = sessions.Cancellation()
        self.replaced = False
        self.again = None
        self.key = None
        self.name = ""
        self.start = False
        # A re-roll's: the conversation's slot given back from the RAM disk first
        # (mc_llm_reroll_backup), read again only when that cannot be done. Waited
        # for by a message, never stopped by one: giving it back is seconds, and a
        # message that went ahead would read what it gives back.
        self.restore = False
        self.holds = False
        # What the pages say while it reads: LINE, or RESTORE after a re-roll --
        # and what they say while it reads ``again``, the build that came meanwhile.
        self.lead = LINE
        self.again_lead = LINE
        # How far llama-server has read the conversation (mc_llm_reading), the
        # count of its reports, and when the pages were last told.
        self.progress = None
        self.reports = 0
        self.told = 0.0
        # A Conversation+ thread's: the request its next message will be sent as, up to
        # its words, read after the conversation on the same turn (mc_llm_next_turn).
        self.ahead = None
        # Why another conversation stopped it (:func:`give_way`), for its console line;
        # and whether it has said once that it waits for another conversation's reply.
        self.stopped = ""
        self.said_behind = False


_guard = threading.Lock()
_pending: dict[str, _Update] = {}

SENT = "a message was sent in another conversation"
"""Why an update stopped when a reply of another conversation was asked for."""

OPENED = "another conversation was opened"
"""Why it stopped when another Conversation+ thread came on screen."""

BEHIND = ("a cache update waits for a reply in another conversation before it takes "
          "the card")


def give_way(conversation: str, why: str = SENT) -> list:
    """Every other conversation's update stops, for ``conversation``'s reply or because
    it is the thread on screen now (2026-12-21: "if I send a new message, i really need
    all the cache loading for none relevant content to be halted ... It looks like its
    loading cache for a thread im not even on"). One waiting for its turn is dropped; one
    reading has its request ended, which llama-server stops at its next report; one reading
    ahead the next message's start the same. A re-roll's giving back (``holds``) is left
    to finish: it is seconds, and it keeps what the re-roll held. What the stopped ones
    read so far stays in their slot, so reading them again later goes on from there.

    The answer: ``[(key, was_reading)]`` for each stopped. Never raises."""
    name = str(conversation or "")
    stopped = []
    try:
        with _guard:
            for other, update in _pending.items():
                if other == name or update.done.is_set() or update.cancel.is_set():
                    continue
                if update.holds:
                    continue
                update.stopped = why
                update.cancel.cancel()
                stopped.append((update.key, bool(update.reading)))
    except Exception:
        logger.debug("Model Chain: could not stop the other conversations' cache updates",
                     exc_info=True)
    return stopped


def drop(conversation: str, why: str = SENT) -> bool:
    """``conversation``'s own update stops, as :func:`give_way` stops the others': one
    scheduled for a thread opened just as a message was sent in another
    (``mc_llm_conversation_ops._open_ready``). A re-roll's giving back is left to finish.
    Whether one stopped. Never raises."""
    name = str(conversation or "")
    try:
        with _guard:
            update = _pending.get(name)
            if update is None or update.done.is_set() or update.cancel.is_set() or update.holds:
                return False
            update.stopped = why
            update.cancel.cancel()
            return True
    except Exception:
        logger.debug("Model Chain: could not stop a conversation's cache update", exc_info=True)
        return False


def _replying_besides(name: str) -> bool:
    """Whether a reply of a conversation other than ``name`` is asked for and not yet
    over (``mc_llm_conversation_ops.replying``): an update of another conversation then
    waits, so it never takes the card from under a message. Never raises."""
    try:
        import mc_llm_conversation_ops as ops

        return bool(ops.replying(besides=name))
    except Exception:
        logger.debug("Model Chain: could not ask whether a reply is under way", exc_info=True)
        return False


def _after_replies(update: _Update) -> bool:
    """Wait while a reply of another conversation is under way (:func:`_replying_besides`):
    True to go on, False when it was stopped meanwhile. A re-roll's giving back is not
    held: a reply of its own conversation may be waiting for it."""
    if getattr(update, "holds", False):
        return True
    while _replying_besides(update.name):
        if not update.said_behind:
            update.said_behind = True
            logger.info("Model Chain: %s", BEHIND)
        if update.cancel.event.wait(POLL):
            return False
    return not update.cancel.is_set()


def pending(conversation: str) -> bool:
    """Whether this conversation is waiting to be, or being, read again right now. One
    stopped (:func:`give_way`) is not: it is on its way out."""
    with _guard:
        update = _pending.get(str(conversation or ""))
    return update is not None and not update.done.is_set() and not update.cancel.is_set()


def progress(conversation: str) -> dict | None:
    """How far this conversation's update has read it (:func:`mc_llm_reading.reading`),
    or None before llama-server has said or when there is no update."""
    with _guard:
        update = _pending.get(str(conversation or ""))
        found = update.progress if update is not None and not update.done.is_set() else None
    return dict(found) if found else None


def lead(conversation: str) -> str:
    """What this conversation's update says it is doing -- :data:`LINE`, or
    :data:`RESTORE` for the one a re-roll left -- or ``""`` when there is none."""
    with _guard:
        update = _pending.get(str(conversation or ""))
        return update.lead if update is not None and not update.done.is_set() else ""


def line(found: dict | None, said: str = "") -> str:
    """The pages' quiet line: *Updating cache…* (or ``said``), and how far once it is
    known."""
    import mc_llm_reading

    return mc_llm_reading.said(said or LINE, found)


def wait(conversation: str, cancel):
    """Generator: let a reply in this conversation go ahead, or wait for it.

    An update still waiting for its turn is stopped -- the reply reads the
    same conversation in its own prompt -- and the reply goes ahead at once, saying
    nothing. An update that is reading is waited for, and the reply says so in
    a status event at once and again as the update reports how far it has read
    -- with how far, and the share for a page's bar in the event's ``data``.
    Returns True when the reply may go ahead, False when it was stopped
    meanwhile; after :data:`WAIT_LIMIT` with nothing heard it goes ahead.
    """
    with _guard:
        update = _pending.get(str(conversation or ""))
        if update is None or update.done.is_set():
            return True
        if not update.reading and not update.holds:
            update.cancel.cancel()
            return True
    import mc_llm_sessions as sessions

    text, data, heard = _told(update)
    yield sessions.Event(sessions.STATUS, text, data=data)
    shown = heard
    quiet_since = said = time.monotonic()
    while not update.done.wait(POLL):
        if cancel is not None and cancel.is_set():
            return False
        now = time.monotonic()
        with _guard:
            reports = update.reports
        if reports != heard:
            heard, quiet_since = reports, now
        if now - quiet_since > WAIT_LIMIT:
            logger.info("Model Chain: a reply heard nothing from the cache update for %.0f s "
                        "and went ahead without it", WAIT_LIMIT)
            return True
        # How far the update has read, twice a second at most: the wait is
        # for that reading, and a bar that fills says how long it has left.
        if heard != shown and now - said >= TELL_EVERY:
            text, data, shown = _told(update)
            said = now
            yield sessions.Event(sessions.STATUS, text, data=data)
    return True


def _told(update: _Update):
    """What a reply waiting for ``update`` says -- *Waiting for the cache
    update…*, and how far it has read once that is known -- the share a page
    draws its bar from, or None, and the count of reports both were read from,
    taken together so that a report arriving after them is told next time."""
    import mc_llm_reading

    with _guard:
        found, reports = update.progress, update.reports
    shown = mc_llm_reading.view(found)
    import mc_llm_next_turn

    waiting = (RESTORE_WAITING if update.lead == RESTORE
               else AHEAD_WAITING if update.lead == mc_llm_next_turn.LINE
               else FIRST_WAITING if update.lead == mc_llm_next_turn.FIRST_LINE else WAITING)
    return mc_llm_reading.said(waiting, found), ({"progress": shown} if shown else None), reports


AHEAD_WAITING = "Finishing the read-ahead of the notes this message carries…"
"""What a reply says while it waits for the read-ahead of its own start
(:mod:`mc_llm_next_turn`): the notes it reads are the ones it would have read itself."""

FIRST_WAITING = "Finishing the read-ahead of how this conversation begins…"
"""And a new thread's first message, waiting for the read-ahead of its system prompt."""


REGROW = "Taking the whole card back from WanGP: reading the conversation into it…"
"""The pages' line while a server started for the whole card reads the conversation,
once WanGP has nothing left to do (mc_wangp's Full)."""


def schedule(key, build, said: str = "", start: bool = False, restore: bool = False,
             ahead=None) -> bool:
    """Read this conversation again, on a thread of its own.

    ``said``: what the pages say while it reads, :data:`LINE` unless given --
    :data:`RESTORE` after a re-roll.

    ``restore``: after a re-roll, give the conversation's slot back from what the
    re-roll held in RAM (:mod:`mc_llm_reroll_backup`), and read it again with
    ``build`` only when that cannot be done. A message waits for it rather than
    taking its place; another re-roll's while it waits is the same giving back, and
    anything else while it waits comes after it.

    ``build`` makes the request -- the conversation as the next prompt will have
    it, or ``None`` for nothing to read -- once the update's turn has come.
    ``ahead``: in a Conversation+ thread, makes the request its next message will be
    sent as, up to its words (``mc_llm_conversation_ops._ahead_request``), read after the
    conversation on the same turn of the card (:mod:`mc_llm_next_turn`).

    Registered before this returns, so a reply asked for a moment later finds
    it. One already waiting for its turn is replaced by this one; one already
    reading reads once more with ``build`` when it is done, and then this
    answers False.
    """
    import mc_llm_conversation_service as service

    name = service.conversation_name(key)
    update = _Update()
    update.key = key
    update.name = name
    update.lead = said or LINE
    update.restore = update.holds = bool(restore)
    # Started for the whole card (mc_wangp's Full): the one update that may start a
    # server rather than keep the cache of one that runs.
    update.start = bool(start)
    update.ahead = ahead
    with _guard:
        running = _pending.get(name)
        if running is not None and not running.done.is_set() and running.cancel.is_set():
            # Stopped and on its way out (give_way): this one takes its place, and the
            # pages hear when this one is done, not that one.
            running.replaced = True
        elif running is not None and not running.done.is_set():
            if running.holds and not running.reading and restore:
                # The giving back that is waiting already gives back the same.
                return False
            if running.reading or running.holds:
                # Read once more when this reading is done, saying then what that
                # reading is for; this one goes on saying what it is.
                running.again = build
                running.again_lead = said or LINE
                if ahead is not None:
                    running.ahead = ahead
                return False
            running.cancel.cancel()
            running.replaced = True
        _pending[name] = update
    # The pages say what it is for from its start, before llama-server says how far
    # (a re-roll's: *Bringing the conversation back after the re-roll…*).
    if said and said != LINE:
        service.publish(service.CACHE_UPDATE, key, updating=True, line=said)
    else:
        service.publish(service.CACHE_UPDATE, key, updating=True)
    worker = threading.Thread(target=_run, args=(key, name, build, update),
                              name="model-chain-cache-update", daemon=True)
    worker.start()
    return True


def _run(key, name: str, build, update: _Update) -> None:
    import mc_llm_conversation_service as service

    try:
        while True:
            said = _update(build, update)
            if said:
                logger.info("Model Chain: %s", said)
            with _guard:
                build, update.again = update.again, None
                if build is None or update.cancel.is_set():
                    break
                update.reading = False
                update.holds = False
                # The next reading starts from nothing, not from the last's end,
                # and says what it is for.
                update.progress = None
                update.lead, update.again_lead = update.again_lead, LINE
                lead = update.lead
            service.publish(service.CACHE_UPDATE, key, updating=True, line=lead)
    except Exception:
        logger.debug("Model Chain: the cache update failed", exc_info=True)
    finally:
        with _guard:
            if _pending.get(name) is update:
                del _pending[name]
            replaced = update.replaced
        update.done.set()
        # The update that took its place says when the pages are done -- and whether the
        # next message's start is read ahead (mc_llm_next_turn), for their Ready.
        if not replaced:
            import mc_llm_next_turn

            if mc_llm_next_turn.ready(name):
                service.publish(service.CACHE_UPDATE, key, updating=False, ready=True)
            else:
                service.publish(service.CACHE_UPDATE, key, updating=False)


def _warm_client(needs_vision: bool, needs_video: bool = False):
    """A client for the server that is running, or None: never a start.

    ``needs_video``: a server that cannot read the thread's video now -- started
    before ffmpeg was installed -- is no cache this can keep, and is asked only
    when the request carries one, so a runtime from before the word is asked
    exactly as it always was."""
    import mc_llm_sessions as sessions

    runtime = sessions._runtime_for("").runtime
    warm = getattr(runtime, "warm_client", None)
    if not callable(warm):
        return None
    if needs_video:
        return warm(True, needs_video=True)
    return warm(needs_vision)


def _started(request):
    """A client for a server placed now -- started when none runs -- for the update that
    takes the whole card back (mc_wangp's Full), or None."""
    import mc_llm_sessions as sessions

    try:
        if getattr(request, "needs_video", False):
            return sessions._client(True, needs_video=True)
        return sessions._client(bool(getattr(request, "needs_vision", False)))
    except Exception:
        logger.debug("Model Chain: could not start the language model for the whole card",
                     exc_info=True)
        return None


def _warm(request):
    if getattr(request, "needs_video", False):
        return _warm_client(True, True)
    return _warm_client(request.needs_vision)


def warm() -> bool:
    """Whether a server is running whose cache an update could keep."""
    try:
        return _warm_client(False) is not None
    except Exception:
        logger.debug("Model Chain: could not ask whether the language model is running",
                     exc_info=True)
        return False


def _drive(steps) -> bool:
    """Run a generator that yields status events to its end; its answer."""
    while True:
        try:
            next(steps)
        except StopIteration as finished:
            return bool(finished.value)


def _heard(update: _Update):
    """What a reading's reports go to: kept on the update, and told to the pages
    twice a second at most, and at its end."""
    import mc_llm_reading

    def heard(report) -> None:
        found = mc_llm_reading.reading(report)
        if found is None:
            return
        now = time.monotonic()
        with _guard:
            update.progress = found
            update.reports += 1
            tell = mc_llm_reading.done(found) or now - update.told >= TELL_EVERY
            if tell:
                update.told = now
        if tell and update.key is not None:
            try:
                import mc_llm_conversation_service as service

                service.publish(service.CACHE_UPDATE, update.key, updating=True,
                                progress=mc_llm_reading.view(found),
                                line=line(found, update.lead))
            except Exception:
                logger.debug("Model Chain: could not tell the pages how far the cache update "
                             "has read", exc_info=True)
    return heard


def _update(build, update: _Update) -> str:
    """Build the request and read it into llama-server's cache when the language
    model's turn comes, or say why not. The console line is the answer; nothing
    raises for a reason it expects."""
    import mc_llm_reading
    import mc_llm_sessions as sessions

    starting = bool(getattr(update, "start", False))
    if not starting and _warm_client(False) is None:
        return ""
    # A reply of another conversation goes first, however this got in line
    # (2026-12-21: a message waited 3.5 minutes behind other threads' reads).
    if not _after_replies(update):
        return ""
    gpu = sessions._Gpu(LABEL, update.cancel)
    try:
        # A reply's own wait: the image job on this card, a speech guest's
        # turn, the lock. Stopped by a message that takes its place, and by a
        # message or an opening in another conversation (give_way).
        if not _drive(gpu.acquire()):
            return ""
        if getattr(update, "restore", False):
            update.restore = False
            with _guard:
                update.reading = True
            began = time.monotonic()
            if _given_back(update):
                return (f"the conversation's cache was given back from the RAM disk after the re-roll "
                        f"in {time.monotonic() - began:.1f}s; nothing was read again")
            # Not given back: what follows is a reading like any other, and another
            # conversation's message may stop it.
            with _guard:
                update.holds = False
        request = build()
        if request is None:
            # Nothing to read again -- a new thread -- but its first message's start,
            # the system prompt, may be read ahead (mc_llm_next_turn).
            return _ahead_alone(update)
        # Asked again with the card held: the server may have been stopped or
        # replaced while this waited, and then there is no cache to update.
        client = _started(request) if starting else _warm(request)
        if client is None:
            return ""
        with _guard:
            if update.cancel.is_set():
                return ""
            update.reading = True
        began = time.monotonic()
        on_reply = bool(request.messages) and request.messages[-1].get("role") == "assistant"
        # The thread's thinking, asked about only for a thread that thinks, so
        # every other render is asked as it always was.
        thought = dict(getattr(request, "thinking", None) or {})
        continued = on_reply and (continues(client, request.messages, thought) if thought
                                  else continues(client, request.messages))
        messages = list(request.messages)
        kept = {}
        if not continued:
            if on_reply:
                messages.append({"role": "user", "content": PROBE})
            kept = {"save": False}
        if not getattr(request, "saved", True):
            # Learn's conversation is never written to disk (mc_plus_learn).
            kept["save"] = False
        # The thread's thinking fields, asked only of a thread that thinks: its
        # effort is on the prompt's first line, so the conversation is read
        # under the front its next reply has (mc_llm_thinking).
        thinking = dict(getattr(request, "thinking", None) or {})
        if thinking:
            kept["fields"] = thinking
        # How far it has read, asked of a client that can be (mc_llm_reading).
        heard = _heard(update)
        saving = getattr(client, "stream_conversation", None)
        if request.conversation and callable(saving):
            if sessions._takes(saving, "on_progress"):
                kept["on_progress"] = heard
            # Its stop given to the request, so a message in another conversation ends
            # the reading where it is (give_way), not when it is done.
            saving(request.conversation, messages, 1, request.seed, _discard,
                   update.cancel.event, temperature=request.temperature,
                   top_p=request.top_p, **kept)
        else:
            sent = {"fields": thinking} if thinking else {}
            if sessions._takes(client.stream_chat, "on_progress"):
                sent["on_progress"] = heard
            client.stream_chat(messages, 1, request.seed, _discard, update.cancel.event,
                               temperature=request.temperature, top_p=request.top_p, **sent)
        with _guard:
            found = update.progress
            stopped = update.stopped if update.cancel.is_set() else ""
        if stopped:
            return _stopped_line(stopped, found, time.monotonic() - began)
        how_much = ""
        if found and mc_llm_reading.read(found):
            how_much = f" ({mc_llm_reading.read(found):,} tokens"
            speed = mc_llm_reading.rate(found)
            how_much += f", {speed:,.0f} a second)" if speed else ")"
        said = (f"the cache update read the conversation again in "
                f"{time.monotonic() - began:.1f}s" + how_much
                + ("" if continued or not on_reply else ", the last reply as a past one")
                + "; the next message reads only what is new")
        ahead = _read_ahead(update, client, request)
        if ahead:
            logger.info("Model Chain: %s", said)
            return ahead
        return said
    finally:
        gpu.release()


def _stopped_line(why: str, found: dict | None, seconds: float) -> str:
    """The console line of a reading another conversation stopped: why, and how far it
    had read -- counts and seconds alone."""
    import mc_llm_reading

    how_far = ""
    if found:
        how_far = (f" after {mc_llm_reading.read(found):,} of "
                   f"{mc_llm_reading.to_read(found):,} tokens")
    return (f"the cache update stopped reading a conversation, because {why},"
            f"{how_far} in {seconds:.1f}s")


def _ahead_alone(update: _Update) -> str:
    """With the card held, a thread with nothing to read again -- a new one -- has its
    first message's start read ahead alone, its system prompt: the console line, or
    ``""``."""
    if getattr(update, "ahead", None) is None or not update.name:
        return ""
    client = _warm_client(False)
    if client is None:
        return ""
    with _guard:
        if update.cancel.is_set():
            return ""
        update.reading = True
    return _read_ahead(update, client, None)


def _read_ahead(update: _Update, client, request) -> str:
    """With the card still held, the next message's start read too, for a Conversation+
    thread whose next message carries notes, or a new thread's first message
    (:mod:`mc_llm_next_turn`): its console line, or ``""``. ``request`` None for a thread
    with nothing read before it."""
    build = getattr(update, "ahead", None)
    conversation = getattr(request, "conversation", "") if request is not None else update.name
    if build is None or update.cancel.is_set() or not conversation:
        return ""
    try:
        found = build()
    except Exception:
        logger.debug("Model Chain: could not build the next message's start", exc_info=True)
        return ""
    if not found:
        return ""
    import mc_llm_next_turn

    said = mc_llm_next_turn.FIRST_LINE if found.get("first") else mc_llm_next_turn.LINE
    with _guard:
        update.progress = None
        update.lead = said
    if update.key is not None:
        try:
            import mc_llm_conversation_service as service

            service.publish(service.CACHE_UPDATE, update.key, updating=True, line=said)
        except Exception:
            logger.debug("Model Chain: could not tell the pages about the read-ahead",
                         exc_info=True)
    return mc_llm_next_turn.read(client, found, conversation, update.cancel.event,
                                 on_progress=_heard(update))


def _given_back(update: _Update) -> bool:
    """Whether the conversation's slot was given back from a re-roll's backup."""
    try:
        import mc_llm_reroll_backup

        client = _warm_client(False)
        server = getattr(client, "saved_caches", None) if client is not None else None
        return bool(server is not None and mc_llm_reroll_backup.put_back(server, update.name))
    except Exception:
        logger.debug("Model Chain: could not give a conversation's cache back after a re-roll",
                     exc_info=True)
        return False


def _discard(_text) -> None:
    pass


def continues(client, messages, thinking: dict | None = None) -> bool:
    """Whether the request ending on a reply renders as the start of the request
    that follows it -- the reply as a past turn, then a message of yours.

    Asked of llama-server itself, with the request's own template fields, so the
    answer is about the rendering the requests will get. No answer is a no: the
    reply is then sent finished, which every template renders alike.
    """
    if not messages or messages[-1].get("role") != "assistant":
        return False
    own = (thinking,) if thinking else ()
    continued = _render(client, messages, *own)
    followed = _render(client, list(messages) + [{"role": "user", "content": PROBE}], *own)
    return bool(continued) and bool(followed) and followed.startswith(continued) \
        and len(followed) > len(continued)


def _render(client, messages, thinking: dict | None = None) -> str:
    import httpx

    body = {"messages": messages, **mc_llm_thinking.fields_of(client, thinking)}
    try:
        with httpx.Client(timeout=httpx.Timeout(RENDER_TIMEOUT, connect=5),
                          headers={"Authorization": f"Bearer {client.api_key}"}) as http:
            response = http.post(f"{client.base_url}/apply-template", json=body)
            response.raise_for_status()
            found = response.json()
    except Exception:
        logger.debug("Model Chain: llama-server could not render a request for the cache "
                     "update", exc_info=True)
        return ""
    prompt = found.get("prompt") if isinstance(found, dict) else None
    return prompt if isinstance(prompt, str) else ""


def reset() -> None:
    """Forget every update in flight. For the tests."""
    with _guard:
        for update in _pending.values():
            update.cancel.cancel()
            update.done.set()
        _pending.clear()


__all__ = ["AHEAD_WAITING", "BEHIND", "FIRST_WAITING", "LABEL", "LINE", "OPENED", "PROBE", "RESTORE",
           "RESTORE_WAITING", "SENT", "TELL_EVERY", "WAITING", "WAIT_LIMIT",
           "continues", "give_way", "lead", "line", "pending", "progress", "reset", "schedule",
           "wait", "warm"]
