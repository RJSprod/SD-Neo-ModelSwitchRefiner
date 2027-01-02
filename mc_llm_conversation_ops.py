"""A reply is a thing the server owns, not a thing a browser is holding open.

At HEAD the reply existed only inside a Gradio generator. Stop was wired as
``cancels=``, which *closes* that generator — ``GeneratorExit``, a
``BaseException``, straight past every ``except Exception`` in it — so the only
reason a stopped reply survived at all was a ``finally`` block written after a
bug report that said replies were disappearing. A browser refresh went through
the same hole. So did a dropped queue entry. So did a second window.

Here the reply runs on a service thread that owns its own cancellation and its
own checkpoints, and both views *subscribe*. The Gradio generator becomes a
follower that writes nothing: closing it — by refreshing, by ``cancels=``, by
navigating away — loses a subscription and nothing else. This is not a new
pattern in this repository; :mod:`mc_llm_jobs` has run MiniMax's requests this
way since it was written.

Three guarantees, and where each lives
--------------------------------------
*The reply is saved exactly once, into the conversation it was asked for.* The
completion transaction compares against the revision the operation was accepted
at. If the conversation moved — an edit from another window, a delete, a
branch — the reply is **not** written. It goes to the recovery store and the
person is offered it. A reply saved into a conversation that is no longer the
one it answers is worse than a reply that needs a click.

*Stop means stopped.* One cancellation token per operation, set by whoever asks,
honoured by ``mc_llm_sessions`` between tokens exactly as it always was. Once
Stop is accepted for a running operation, no automatic speech may begin — that
race had two winners before and the audio was one of them.

*Two replies cannot consume each other's completion.* The process-global
one-shot slot that ``take_completed_reply()`` popped is gone. A completion
record belongs to an operation id and is *read*, never consumed, so two threads
finishing at once cannot take each other's answer and a duplicate terminal
callback -- which a host is entitled to deliver -- gets the same answer twice
rather than somebody else's once.

What did not move
-----------------
The prompt builder, the sampler, the trimmer, the model loader, the resource
arbitration and every speech engine. This module calls
``mc_llm_sessions.conversation(request, cancel)`` with a request built by
``prompt_master.chat.prompt.build`` — the same two calls the panel made, in the
same order, with the same arguments. It is not a scheduler and does not decide
who gets the card; ``mc_llm_sessions._Gpu`` still does.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import mc_llm_conversation_store as store_module
from mc_llm_conversation_store import Key, Receipt

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

# -- phases ----------------------------------------------------------------- #

ACCEPTED = "accepted"
WAITING = "waiting"
PREPARING = "preparing"
GENERATING = "generating"
SAVING = "saving"
COMPLETED = "completed"
STOPPING = "stopping"
STOPPED = "stopped"
FAILED = "failed"
SAVE_FAILED = "save_failed"
INTERRUPTED = "interrupted"

TERMINAL = (COMPLETED, STOPPED, FAILED, SAVE_FAILED, INTERRUPTED)

THINKING_TEXT = "Thinking…"
"""The status while a reply that thinks has not started its answer."""

PHASE_TEXT = {
    ACCEPTED: "Starting…",
    WAITING: "Waiting for its turn…",
    PREPARING: "Preparing model…",
    GENERATING: "Writing…",
    SAVING: "Saving…",
    COMPLETED: "Reply complete.",
    STOPPING: "Stopping…",
    STOPPED: "Stopped.",
    FAILED: "That did not work.",
    SAVE_FAILED: "Response not saved.",
    INTERRUPTED: "Reply interrupted by server restart.",
}
"""One line per phase, said the same way in both views.

Never "Ready" while an operation is waiting on a resource, which is what the
tab used to show between the queue accepting a run and llama-server answering
-- and that gap is measured in tens of seconds on a cold model.
"""

FAILED_SAYS = "The reply failed: "
"""How a failed reply's status begins when it knows why (:func:`failed_status`)."""

FAILED_WORDS = 320
"""The most of a failure's reason a status carries, in characters.

Enough for llama.cpp's projection sentence (about 150) and a refused context's
(about 250) whole; a traceback's worth is cut with an ellipsis, and the log has
the rest."""


def failed_status(error: str) -> str:
    """What a failed reply's status says: that it failed, and why.

    "That did not work." was all any view said, and the reason went to the log
    alone -- so a reply sent from the Forge Assistant's panel or the studio that
    failed looked like nothing happening at all (2026-12-08: "I submitted a
    prompt and nothing happened"). The reason is the failure's own words, on one
    line, ended as a sentence; with none, the phase's line as it was.
    """
    reason = " ".join(str(error or "").split())
    if not reason:
        return PHASE_TEXT[FAILED]
    if len(reason) > FAILED_WORDS:
        reason = reason[:FAILED_WORDS - 1].rstrip(" ,;:") + "\u2026"
    if not reason.endswith((".", "!", "?", "\u2026")):
        reason += "."
    return FAILED_SAYS + reason[0].upper() + reason[1:]

# -- how a target is written back ------------------------------------------- #

APPEND = "append"
"""The reply is a new message at the end. ``send``, and both branching paths."""

VERSION = "version"
"""The reply is a new version of a message that is already there. Final regenerate."""

IN_PLACE = "in_place"
"""The reply extends the selected version of a message. ``continue``."""

CHECKPOINT_INTERVAL = 1.0
"""How often a running reply's text is written down. At most once a second.

A checkpoint is not a conversation write -- it never touches the chat file and
never moves the revision. It is what a restart can show you of a reply that was
in flight, and the bound on what it costs to lose is therefore one second of
tokens.
"""

MAX_RECOVERY = 20
MAX_RECOVERY_BYTES = 32 * 1024 * 1024
"""How much unsaved generated text is kept for explicit recovery.

Reserved *before* work is accepted rather than checked afterwards: a store that
discovers it is full at the moment a reply needs preserving is a store that
loses the reply it exists to keep.
"""

RECOVERY_TTL = 86400.0
"""How long an unresolved result is kept without being asked about. One day.

Restart loses them anyway (7.6), and the copy says so rather than implying a
durability this tier does not have.
"""


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass
class Completion:
    """What one finished operation produced. Read by both views; consumed by none.

    Replaces the process-global one-shot slot (``_completed`` /
    ``take_completed_reply``) that two pages could pop from each other. Bound to
    an operation id, so concurrent replies in two threads cannot take each
    other's -- which is the defect, not a hypothetical.
    """

    operation_id: str
    character: str = ""
    thread_id: str = ""
    final_text: str = ""
    speech_turn_id: str = ""
    status: str = COMPLETED
    auto_speech_owner_page: str = ""
    at: float = field(default_factory=time.time)

    def describe(self) -> dict:
        return {"operation_id": self.operation_id, "status": self.status,
                "conversation": {"character": self.character, "thread_id": self.thread_id},
                "speech_turn_id": self.speech_turn_id,
                "auto_speech_owner_page": self.auto_speech_owner_page,
                "final_text": self.final_text, "at": self.at}


@dataclass
class Unresolved:
    """A finished reply that could not be written where it belonged.

    Held so that the person decides what happens to it. Never auto-branched,
    never auto-resent, never spoken: a result that lost its race is a result
    somebody has to look at, and doing anything with it silently is how the
    conversation they were actually having gets a paragraph they did not ask
    for.
    """

    operation_id: str
    character: str
    thread_id: str
    accepted_revision: object
    text: str
    target_index: int
    target_kind: str
    reason: str = "result_conflict"
    at: float = field(default_factory=time.time)

    @property
    def size(self) -> int:
        return len(self.text.encode("utf-8"))

    def describe(self) -> dict:
        return {"operation_id": self.operation_id,
                "conversation": {"character": self.character, "thread_id": self.thread_id},
                "accepted_revision": self.accepted_revision, "text": self.text,
                "target_index": self.target_index, "reason": self.reason, "at": self.at}


@dataclass
class Operation:
    """One reply being produced, from acceptance to terminal.

    Everything a subscriber needs is on this object, and nothing a subscriber
    needs is anywhere else -- which is what makes a follower able to write
    nothing at all.
    """

    operation_id: str
    key: Key
    action: str
    target_index: int
    target_kind: str = APPEND
    target_version: int = 0
    accepted_revision: object = None
    opening: str = ""
    fresh_opening: bool = False
    """Whether ``opening`` was written for this reply -- Start reply with
    (:mod:`mc_llm_start_with`) -- rather than a reply already written that a
    continuation extends: shown, spoken and saved as the reply's beginning, and
    carried on from exactly as the model wrote, with no space put in."""
    page_id: str = ""
    voice_wanted: bool = False
    scope: str = ""
    """The access scope the command came in under: a count's next reply is begun under it."""
    count_left: int | None = None
    """Conversation+'s Count: how many more replies to your message are written after
    this one, each from the conversation as it stood at your message (None: not a count's)."""
    phase: str = ACCEPTED
    status_text: str = PHASE_TEXT[ACCEPTED]
    text: str = ""
    reasoning: str = ""
    """What a reply that thinks has thought so far (mc_llm_thinking): kept with
    the reply when it is saved, never in its text or its speech."""
    progress: dict | None = None
    """How far the prompt this reply waits on has been read -- the cache update's
    or its own (:func:`mc_llm_reading.view`) -- while the status says so, for a
    page to draw a bar that fills; None the moment the status moves on."""
    error: str = ""
    seq: int = 0
    started: float = field(default_factory=time.time)
    finished: float = 0.0
    accepted_fingerprint: str = ""
    """The exact bytes of the conversation when this operation was accepted.

    Carried as well as the revision because the two catch different things. The
    revision catches another window's write, which is the common case and the
    one the whole design is for. The fingerprint catches a file that changed
    without going through this code at all -- an editor, a sync client, a second
    process -- which leaves the counter exactly where it was and the
    conversation something else entirely.
    """

    request: object = None
    cancel: object = None
    turn: object = None
    speech_turn_id: str = ""
    stop_requested: bool = False
    result_revision: int = 0
    recovery: str = ""
    deep_vision: object = None
    """What ``@deepvision`` found before the reply (:class:`mc_llm_deep_vision.Record`),
    kept in the pictures' notes once the reply is saved, or None."""
    finish: str = ""
    """Why the reply ended, as llama-server said (``"stop"``, ``"length"``), or ``""``:
    a Conversation+ call its length limit cut off is never run (:func:`_plus_calls`)."""
    filled: int = 0
    """The model's context, in tokens, when the reply ended because the conversation had
    filled it rather than at its own Reply length (``mc_llm_sessions.filled_of``), or 0."""
    early: object = None
    """The Conversation+ calls started as the reply was written (:class:`_EarlyCalls`),
    or None."""

    def describe(self) -> dict:
        return {"operation_id": self.operation_id, "phase": self.phase,
                "status": self.status_text,
                "conversation": {"character": self.key.character,
                                 "thread_id": self.key.thread_id},
                "target_index": self.target_index, "target_kind": self.target_kind,
                "target_version": self.target_version,
                "generated_text": self.text, "provisional": self.phase not in TERMINAL,
                "generated_thinking": self.reasoning,
                "progress": self.progress,
                "operation_seq": self.seq, "accepted_revision": self.accepted_revision,
                "speech_turn_id": self.speech_turn_id,
                "recovery_status": self.recovery or None,
                "result_revision": self.result_revision or None,
                "error": self.error or None,
                "stop_requested": self.stop_requested,
                # How long this has been going, from acceptance: what a panel
                # can put beside "Replying…" so that three minutes of prompt
                # reading looks like three minutes and not like a hang.
                "elapsed": round(max(time.time() - self.started, 0.0), 1)}


# --------------------------------------------------------------------------- #
# The register
# --------------------------------------------------------------------------- #

_guard = threading.Condition()
_operations: dict[str, Operation] = {}
_completions: dict[str, Completion] = {}
_unresolved: dict[str, Unresolved] = {}


def get(operation_id: str) -> Operation | None:
    with _guard:
        return _operations.get(str(operation_id or ""))


def completion(operation_id: str) -> Completion | None:
    """One finished operation's result. Read, never consumed."""
    with _guard:
        return _completions.get(str(operation_id or ""))


def for_conversation(key: Key) -> Operation | None:
    with _guard:
        for operation in _operations.values():
            if operation.key == key and operation.phase not in TERMINAL:
                return operation
        return None


def running() -> list:
    with _guard:
        return [operation.describe() for operation in _operations.values()
                if operation.phase not in TERMINAL]


def replying(besides: str = "") -> bool:
    """Whether a reply is asked for and not yet over in a conversation other than
    ``besides`` (a conversation's name, ``mc_llm_conversation_service.conversation_name``):
    what a cache update of another conversation waits for before it takes the card
    (:mod:`mc_llm_cache_update`), so a message never waits behind a background read."""
    import mc_llm_conversation_service as service

    with _guard:
        keys = [operation.key for operation in _operations.values()
                if operation.phase not in TERMINAL and not getattr(operation, "held", False)]
    return any(service.conversation_name(key) != str(besides or "") for key in keys)


def at_work() -> bool:
    """Whether the language model has conversation work under way or about to be asked for:
    a reply not yet over, a Count between two of its replies, or what follows a reply
    shown. What Conversation+'s pictures wait for on a card the two share
    (:mod:`mc_card_queue`), so every swap of the card is worth making."""
    if replying():
        return True
    with _guard:
        if _counting[0] > 0:
            return True
    with _ready_guard:
        return any(not found.done.is_set() for found in _ready.values())


def bring_back(key: Key) -> bool:
    """Start the language model again for ``key``'s thread and read it in, in the
    background, after it left its card for the pictures that are done now
    (:mod:`mc_card_queue`). A picture queued meanwhile goes first, and a message sent
    meanwhile starts the model itself. Never raises."""
    try:
        import mc_llm_cache_update

        ahead = {"ahead": lambda: _ahead_request(key)} if _plus_key(key) and not _learn(key) \
            else {}
        return mc_llm_cache_update.schedule(key, lambda: _thread_request(key),
                                            said=mc_llm_cache_update.BACK, start=True, **ahead)
    except Exception:
        logger.debug("Model Chain: could not bring the language model back", exc_info=True)
        return False


def last_failure(key: Key, revision) -> dict | None:
    """The thread's newest reply, when it failed and the thread is as it left it.

    What every view reads with the thread (the snapshot's ``failure``), so a
    reply that failed is said and its message offered again wherever the
    thread is next shown -- after a reload, in the other view, or in the panel
    that heard the end only as the reply no longer running. "As it left it" is
    ``revision``, the conversation's token now, against the one the failure
    left: the reply's own write when it saved what it had written, else the one
    it was accepted at. An edit, a delete or another reply since is a thread
    the failure no longer describes.
    """
    with _guard:
        latest = None
        for operation in _operations.values():
            if operation.key == key:
                latest = operation
        if latest is None or latest.phase != FAILED:
            return None
        left = latest.result_revision or latest.accepted_revision
        if revision is None or isinstance(revision, bool) or left != revision:
            return None
        return {"operation_id": latest.operation_id, "action": latest.action,
                "status": latest.status_text, "error": latest.error or None,
                "target_index": latest.target_index, "at": latest.finished or None}


def recoverable(key: Key | None = None) -> list:
    with _guard:
        return [item for item in _unresolved.values()
                if key is None or (item.character == key.character
                                   and item.thread_id == key.thread_id)]


def drain(timeout: float = 30.0) -> bool:
    """Wait for every running reply to reach a terminal phase. ``True`` if all did.

    Used by shutdown, so a reload does not abandon a reply that is one token
    from being saved, and by tests, which have to be able to ask "and then what
    happened" about work that is deliberately no longer on the caller's thread.

    It waits; it does not cancel. A caller that wants the replies stopped calls
    :func:`stop` first and then this.
    """
    deadline = time.monotonic() + max(0.0, float(timeout))
    with _guard:
        while _counting[0] > 0 or any(operation.phase not in TERMINAL
                                      for operation in _operations.values()):
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            _guard.wait(timeout=min(left, 0.2))
    # And what follows a reply shown -- its notes, its video, the read-ahead's scheduling
    # (_follow_up) -- so "and then what happened" includes them.
    while True:
        with _ready_guard:
            if not _ready:
                return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def reset() -> None:
    """Drop everything this process knows about replies. Tests, and UI reload."""
    with _guard:
        _operations.clear()
        _completions.clear()
        _unresolved.clear()
        _guard.notify_all()
    with _ready_guard:
        for ready in _ready.values():
            ready.done.set()
        _ready.clear()
    global _on_screen
    with _opened_guard:
        _opened_at.clear()
        _opened_now.clear()
        _on_screen = None


def _publish(operation: Operation, kind: str, force: bool = False, **payload) -> None:
    import mc_llm_conversation_service as service

    service.publish(kind, operation.key, operation_id=operation.operation_id,
                    operation_seq=operation.seq, force=force, **payload)


def _advance(operation: Operation, phase: str, status: str = "", error: str = "",
             progress: dict | None = None) -> None:
    """Move one operation to a phase and tell everybody. Under the lock.

    The sequence number moves with the phase, which is what lets a subscriber
    discard an event that arrived out of order without having to reason about
    what the phase means. ``progress`` goes with ``status`` and with nothing
    else: any other move clears it, so a bar never outlives its sentence.
    """
    import mc_llm_conversation_service as service

    with _guard:
        if operation.phase in TERMINAL and phase not in TERMINAL:
            return
        operation.phase = phase
        if error:
            operation.error = error
        # A failure says why, in every view that shows the status (failed_status).
        operation.status_text = status or (failed_status(operation.error) if phase == FAILED
                                           else PHASE_TEXT.get(phase, phase))
        operation.progress = progress if isinstance(progress, dict) else None
        operation.seq += 1
        if phase in TERMINAL:
            operation.finished = time.time()
        _guard.notify_all()
    _publish(operation,
             service.OPERATION_TERMINAL if phase in TERMINAL else service.OPERATION_PHASE,
             force=True, phase=operation.phase, status=operation.status_text,
             text=operation.text, error=operation.error or None,
             revision=operation.result_revision or None, progress=operation.progress)


# --------------------------------------------------------------------------- #
# Subscribing
# --------------------------------------------------------------------------- #


def listen(operation_id: str, idle: float = 0.2, timeout: float | None = None):
    """Yield this operation's state every time it changes, until it ends.

    What the tab's Gradio generator follows. It writes nothing, saves nothing
    and cancels nothing; its ``finally`` closes a subscription and that is all,
    so a refresh mid-reply costs the view and not the reply.

    The first yield is the current state rather than the next change: a
    follower attached after the operation started must not wait for a token to
    find out what is happening.
    """
    started = time.monotonic()
    seen = -1
    while True:
        with _guard:
            operation = _operations.get(str(operation_id or ""))
            if operation is None:
                return
            if operation.seq == seen and operation.phase not in TERMINAL:
                if timeout is not None and time.monotonic() - started >= timeout:
                    return
                _guard.wait(timeout=idle)
                operation = _operations.get(str(operation_id or ""))
                if operation is None:
                    return
            found = operation.describe()
            seen = operation.seq
            done = operation.phase in TERMINAL
        yield found
        if done:
            return


# --------------------------------------------------------------------------- #
# Acceptance
# --------------------------------------------------------------------------- #


def _ram_disk_refusal(service) -> None:
    """Refuse while conversation caches are on, the RAM disk does not answer and that has
    not been acknowledged (mc_ram_disk_check, docs/07 §88). Every view locks Send itself;
    this holds for a view whose page had not heard yet, and for LLM Studio's own Send."""
    try:
        import mc_ram_disk_check

        refusal = mc_ram_disk_check.refusal()
        reading = mc_ram_disk_check.summary() if refusal else {}
    except Exception:
        logger.debug("Model Chain: could not read the RAM disk check", exc_info=True)
        return
    if refusal:
        raise service.Refused(service.RAM_DISK_OFF, refusal, ram_disk=reading)


def begin(envelope, scope: str) -> dict:
    """Accept one generating command, then start it. Returns before inference.

    The order is the promise. Everything that can refuse -- a stale revision, a
    busy thread, an attachment that is not ready, a model with no projector --
    refuses here, with the conversation locked, before a single token is asked
    for. Once this returns ``accepted`` the reply is the server's problem and no
    browser can lose it.
    """
    import mc_llm_conversation_service as service

    store = service.chats()
    key = envelope.conversation
    action = envelope.action

    if for_conversation(key) is not None:
        owner = for_conversation(key)
        raise service.Refused(service.THREAD_BUSY,
                              "Reply in progress. Stop it before changing this conversation.",
                              operation_id=owner.operation_id if owner else "")
    if _compacting(key):
        raise service.Refused(service.THREAD_BUSY,
                              "This conversation is being compacted. Send when it is done, "
                              "or cancel it.")
    if not _reserve_recovery():
        raise service.Refused(service.SERVICE_UNAVAILABLE,
                              "There are unsaved replies waiting for a decision. "
                              "Save or discard one before starting another.")
    _ram_disk_refusal(service)

    plan = _plan(store, envelope)
    operation = Operation(operation_id=envelope.operation_id, key=plan["key"],
                          action=action, target_index=plan["target_index"],
                          target_kind=plan["target_kind"],
                          target_version=plan["target_version"],
                          accepted_revision=plan["accepted_revision"],
                          accepted_fingerprint=_fingerprint(store, plan["key"]),
                          opening=plan["opening"],
                          fresh_opening=bool(plan.get("start_with")),
                          page_id=envelope.page_id,
                          voice_wanted=bool(envelope.payload.get("voice", True)),
                          request=plan["request"])
    operation.scope = scope
    operation.count_left = _count_left(envelope, plan)
    _made_notes_give_way()

    import mc_llm_sessions as sessions

    operation.cancel = sessions.Cancellation()
    # The speech turn is created here, before the executor starts, because the
    # browser has to have its id in the very first frame it is sent: that is
    # what lets it open the audio stream while the model is still thinking. A
    # turn created on the executor thread would be a turn the first few frames
    # do not know about, and a frame carrying an empty id reads as Voice
    # silently switched off.
    #
    # Failure-tolerant throughout: a turn that cannot be created is a reply
    # that streams exactly as it always did. Voice never takes Conversation
    # down with it.
    if operation.voice_wanted:
        import mc_voice_ui

        try:
            # A start of yours is the reply's own first words, spoken with it.
            operation.turn = mc_voice_ui.begin_speech(
                character=plan["character"], persona=plan["persona"],
                opening="" if operation.fresh_opening else plan["opening"])
        except Exception:
            logger.debug("Model Chain: could not begin speech for this reply", exc_info=True)
    if operation.turn is not None and (plan.get("plus") or {}).get("plus"):
        # A Conversation+ reply's calls are not read aloud (mc_plus.QuietCalls).
        import mc_plus

        operation.turn = mc_plus.QuietCalls(operation.turn)
    operation.speech_turn_id = getattr(operation.turn, "id", "") or ""
    store_module.claim(store, operation.key, operation.operation_id,
                       {"action": action, "page_id": envelope.page_id})
    with _guard:
        _operations[operation.operation_id] = operation
    seeded = COUNT_SEEDED in (envelope.payload or {})
    if not seeded:
        # A thread opened elsewhere and still being got ready -- its model loading -- is
        # read no further (_stop_openings): before the others give way, so one scheduled
        # in between is stopped by either.
        _stop_openings(operation.key)
    # Every other conversation's background reading stops, so this reply takes the card
    # at once (2026-12-21: a message waited 3.5 minutes behind two others'); one asked for
    # from now on waits for it (replying), so nothing gets in front of it.
    _others_give_way(operation.key, SENT_WORDS)
    if not seeded:
        # Your message: the thread it is in is the one on screen, and every other
        # Conversation+ thread's work waits until you open it again (hold_others).
        resume(operation.key)
        hold_others(operation.key)
    _publish(operation, service.OPERATION_ACCEPTED, force=True, phase=ACCEPTED,
             status=operation.status_text, revision=plan["result_revision"] or None,
             target_index=operation.target_index, target_kind=operation.target_kind)
    if plan.get("start_with"):
        _spend_start(store, envelope.conversation, plan["start_with"])

    # A question in Learn's conversation keeps the model's start of its own for it until
    # its answer ends (mc_plus_learn: Learn closed meanwhile stops it then).
    _learn_asking(operation.key)
    thread = threading.Thread(target=_run, args=(operation, plan),
                              name=f"mc-conversation-{operation.operation_id[:8]}",
                              daemon=True)
    thread.start()

    return {"ok": True, "operation_id": operation.operation_id,
            "persisted": bool(plan["persisted"]), "duplicate": False, "phase": ACCEPTED,
            "server_epoch": service.SERVER_EPOCH,
            "accepted_revision": plan["accepted_revision"],
            "resulting_conversation": {"character": operation.key.character,
                                       "thread_id": operation.key.thread_id},
            "revision": plan["result_revision"],
            "target": {"index": operation.target_index, "kind": operation.target_kind,
                       "version": operation.target_version},
            # The reply's speech turn, or "" when it is not to be spoken: what
            # the page that asked opens the audio stream with. The tab is handed
            # it in its follower's first frame; the Forge Assistant's panel
            # reads it here (2026-11-09: until then nothing handed it to the
            # panel, so every reply sent from it was synthesised for thirty
            # seconds for nobody and dropped -- mc_voice_turn.CLIENT_WAIT).
            "speech_turn_id": operation.speech_turn_id}


SENT_WORDS = "a message was sent"
OPENED_WORDS = "Conversation+ — a thread was opened"


def _others_give_way(key: Key, said: str) -> None:
    """Every other conversation's cache update stops (``mc_llm_cache_update.give_way``):
    for a reply of ``key``'s (``said`` :data:`SENT_WORDS`) or because ``key``'s thread is
    the one on screen now (:data:`OPENED_WORDS`). A thread whose reading stopped may be
    got ready again at once when it is opened again. Counts alone in the log. Never
    raises."""
    try:
        import mc_llm_cache_update
        import mc_llm_conversation_service as service

        why = mc_llm_cache_update.SENT if said == SENT_WORDS else mc_llm_cache_update.OPENED
        stopped = mc_llm_cache_update.give_way(service.conversation_name(key), why)
    except Exception:
        logger.debug("Model Chain: could not stop the other conversations' cache updates",
                     exc_info=True)
        return
    if not stopped:
        return
    with _opened_guard:
        for other, _ in stopped:
            if other is not None:
                _opened_at.pop(_ready_id(other), None)
    reading = sum(1 for _, was in stopped if was)
    waiting = len(stopped) - reading
    parts = []
    if reading:
        parts.append(f"{reading} other conversation's reading stopped" if reading == 1
                     else f"{reading} other conversations' readings stopped")
    if waiting:
        parts.append(f"{waiting} waiting dropped")
    logger.info("Model Chain: %s: the cache updates of other conversations gave way -- %s",
                said, ", ".join(parts))


def _made_notes_give_way() -> None:
    """A reply is accepted: a note of what a reply's macros made being written stops,
    so the card is this reply's at once (mc_plus_made_notes). Never raises."""
    try:
        import mc_plus_made_notes

        mc_plus_made_notes.give_way()
    except Exception:
        logger.debug("Model Chain: could not stop the notes of what macros made",
                     exc_info=True)


# -- the thread on screen goes first ------------------------------------------ #

HELD_TEXT = "Paused: a message in another conversation goes first. It goes on when you open this one."
"""A held reply's status line (:func:`hold_others`)."""
PAUSED_FOR_OTHER = "a message in another conversation goes first, and it goes on when its own is opened"

_held: set = set()
"""The Conversation+ threads whose work waits (:func:`_ready_id`), until each is opened."""
_held_counts: dict = {}
"""A held thread's Count: the reply whose next one is begun when it is opened."""


def hold_others(key: Key) -> int:
    """Your message in ``key``'s thread goes first (2026-12-21, the user's: "if i switch
    conversations ... when I return, any work that was in progress and abandoned should
    continue"): every other Conversation+ thread's reply being written stops where it is,
    its words kept, and waits; their pictures not yet started wait in their lane, their
    Count's next reply and their prompts' passes too (:func:`mc_plus_jobs.hold_except`).
    The picture being drawn finishes. Each goes on when its thread is opened again
    (:func:`resume`). Only a message does this: looking at a thread holds nothing.
    How many replies were held. Never raises."""
    held = 0
    try:
        with _guard:
            others = [operation for operation in _operations.values()
                      if operation.key != key and operation.phase not in TERMINAL
                      and _plus_key(operation.key) and not getattr(operation, "held", False)]
            for operation in others:
                operation.held = True
                _held.add(_ready_id(operation.key))
            _guard.notify_all()
        for operation in others:
            link = getattr(operation, "link", None)
            if link is not None:
                link.token.pause(PAUSED_FOR_OTHER)
            held += 1
        import mc_plus_jobs

        threads = mc_plus_jobs.hold_except(key)
        with _guard:
            _held.update(threads)
        if held or threads:
            logger.info("Model Chain: Conversation+: a message goes first -- %d reply(ies) and "
                        "the work of %d other thread(s) wait until each is opened", held,
                        len(threads))
    except Exception:
        logger.warning("Model Chain: other conversations' work could not be held", exc_info=True)
    return held


def resume(key: Key) -> bool:
    """``key``'s thread is on screen: its held reply goes on from its words, its pictures
    are taken again, first, and its Count's next reply is begun. Whether anything was
    held. Never raises."""
    ident = _ready_id(key)
    try:
        import mc_plus_jobs

        mc_plus_jobs.on_screen(key)
        released = mc_plus_jobs.release(key)
        with _guard:
            was = ident in _held
            _held.discard(ident)
            woken = [operation for operation in _operations.values()
                     if operation.key == key and getattr(operation, "held", False)]
            for operation in woken:
                operation.held = False
            count = _held_counts.pop(ident, None)
            _guard.notify_all()
        if count is not None:
            threading.Thread(target=_next_of_count, args=(count,),
                             name="mc-conversation-count", daemon=True).start()
        if was or woken or released or count is not None:
            logger.info("Model Chain: Conversation+: a thread was opened -- %d reply(ies) go "
                        "on%s", len(woken), ", its Count goes on" if count is not None else "")
        return bool(was or woken or released or count is not None)
    except Exception:
        logger.warning("Model Chain: a thread's held work could not go on", exc_info=True)
        return False


def is_held(key: Key) -> bool:
    with _guard:
        return _ready_id(key) in _held


def _wait_while_held(operation: Operation) -> bool:
    """Hold a reply until its thread is opened (:func:`resume`) or it is stopped:
    whether it goes on. Its lane is not held for a call it was opening, which starts
    again as it is written again (:meth:`_EarlyCalls.drop_awaiting`)."""
    early = getattr(operation, "early", None)
    if early is not None:
        early.drop_awaiting("the reply waits for another conversation's message")
    _advance(operation, WAITING, status=HELD_TEXT)
    logger.info("Model Chain: Conversation+: a reply waits, its words kept, while another "
                "conversation's message goes first")
    began = time.monotonic()
    with _guard:
        while getattr(operation, "held", False) and not operation.cancel.is_set():
            _guard.wait(timeout=0.5)
    if operation.cancel.is_set():
        return False
    logger.info("Model Chain: Conversation+: a held reply goes on after %.1f s",
                time.monotonic() - began)
    _advance(operation, PREPARING, status=GOES_ON_TEXT)
    return True


GOES_ON_TEXT = "Going on from where it stopped…"


def _compacting(key: Key) -> bool:
    """Whether this thread is being compacted right now (:mod:`mc_llm_compact`)."""
    try:
        import mc_llm_compact

        return mc_llm_compact.running(key)
    except Exception:
        logger.debug("Model Chain: could not ask about a compaction", exc_info=True)
        return False


# -- how full the window is -------------------------------------------------- #

_readings: dict = {}
_readings_lock = threading.Lock()
READINGS_KEPT = 32
VIEW_WAIT = 0.15
"""How long a page's snapshot waits for the model's own count of a thread it has not
counted yet, in seconds: past it the page is shown an estimate, and the count goes on for
its next look (2026-12-29: "switching between sub threads ... is very slow")."""
_being_counted: set = set()
"""The readings being counted now, so that two looks at a thread count it once."""


def context_reading(key: Key, wait: float | None = None) -> dict | None:
    """How full this thread's context is, for the meter beside the status line.

    ``used`` is the prompt the thread's next message is added to -- its system
    prompt with any summary and emotion, and the messages its window sends --
    in the model's own tokens when a server is running (``exact``), estimated
    from the thread's own measured ratio when none is. ``limit`` is the context;
    ``room`` is where the window has to move by itself, the context less what
    is kept for a reply (``reserve``). Remembered until the thread, its window
    or what it is counted against changes, so a page asking again costs
    nothing. ``wait``: how long to wait for a count that is not made yet, in seconds
    (:data:`VIEW_WAIT` for a snapshot); past it this answers the estimate and the count
    is finished in the background. 0 starts none -- a thread read ahead of a look at it.
    None waits for it. ``None`` is answered for no thread.
    """
    import mc_llm_conversation_service as service
    import mc_llm_window

    if not key.valid:
        return None
    conversation, raw = store_module.read(service.chats(), key)
    history = list(conversation.messages)
    window = mc_llm_window.for_thread(key.character, key.thread_id)
    emotion, steer = _emotion_of(key), _emotion_mode()
    # The reply length the thread's next reply has: its own, else its model's
    # defaults (mc_llm_generation.thread_in_force), as _capture reads it.
    state = _thread_state(key)
    tokens = _reply_tokens(state.values if state is not None else _generation_of(key))
    every = _every_picture(key)
    import mc_llm_tokens

    # Never waits for the model's start: a page asks this to be drawn (for_view).
    counter = mc_llm_tokens.for_view(window.ratio)
    memo = (key.character, key.thread_id, str(store_module.token_of(conversation, raw)),
            repr(window.to_dict()), emotion, steer, _injection_note(key), tokens, every,
            _context_of(key), counter.server, counter.exact, _thinking_memo(key),
            _descriptions_revision())
    with _readings_lock:
        found = _readings.get(memo)
    if found is None:
        def count():
            made = _reading(key, history, window, counter, tokens, every, emotion, steer)
            with _readings_lock:
                _readings[memo] = made
                while len(_readings) > READINGS_KEPT:
                    _readings.pop(next(iter(_readings)))
            return made

        if wait is None or not counter.exact:
            found = count()
        else:
            _count_behind(memo, count, wait)
            with _readings_lock:
                found = _readings.get(memo)
            if found is None:
                found = _reading(key, history, window, mc_llm_tokens.for_client(None, window.ratio),
                                 tokens, every, emotion, steer)
    reading = dict(found)
    reading["compacting"] = _compaction_progress(key)
    reading["updating"] = bool(_cache_pending(key))
    reading["pictures"] = _pictures_view(history, window, every, key)
    return reading


def _count_behind(memo, count, wait: float) -> None:
    """``count()`` on a thread of its own, waited for ``wait`` seconds; not started again
    while it is under way, nor at all for a ``wait`` of 0."""
    if wait <= 0:
        return
    with _readings_lock:
        if memo in _being_counted:
            return
        _being_counted.add(memo)

    def run():
        try:
            count()
        except Exception:
            logger.debug("Model Chain: a thread's context could not be counted", exc_info=True)
        finally:
            with _readings_lock:
                _being_counted.discard(memo)

    counting = threading.Thread(target=run, name="mc-context-count", daemon=True)
    counting.start()
    counting.join(wait)


def _pictures_view(history, window, every: bool, key: Key | None = None) -> dict:
    """Which of the thread's pictures its next request carries, as a page shows
    them: ``in_view``, the messages whose pictures go with your next message
    (the composer's chip) -- none under *Only with its message*, where no earlier
    picture goes again; ``choice``, ``message``, ``last`` or ``every``, and whether
    the thread ``chosen`` it or follows Setup's ``default``; ``out_of_view``, how
    many pictures before ``sight`` were put out of view; ``plus``, a Conversation+
    thread, whose choice is always ``message`` (:func:`_picture_mode`) and cannot
    be changed."""
    import mc_llm_window

    sight = min(max(int(window.sight or 0), 0), len(history))
    plus = key is not None and _plus_key(key)
    choice = mc_llm_window.ONCE if plus else mc_llm_window.mode(window)
    return {"choice": choice,
            "chosen": plus or window.pictures in mc_llm_window.PICTURE_CHOICES,
            "default": mc_llm_window.default_mode(),
            "in_view": ([] if choice == mc_llm_window.ONCE
                        else mc_llm_window.in_view(history, window, every)),
            "out_of_view": sum(1 for message in history[:sight]
                               if mc_llm_window.pictured(message) and not _is_video(message)),
            "sight": sight,
            "plus": plus}


def _thinking_memo(key: Key) -> str:
    """What of the thread's thinking a context reading depends on."""
    try:
        state = _thread_state(key)
        fields, _ = _thinking_for(state)
        return repr(sorted((name, repr(value)) for name, value in fields.items()))
    except Exception:
        return ""


def _reading(key: Key, history, window, counter, tokens, every, emotion, steer) -> dict:
    from prompt_master.chat.prompt import build

    import mc_llm_window

    character = _character(key.character)
    persona = _persona()
    # Each video as the thread's next prompt will send it: what the character wrote
    # down about it -- but for the one your last message carries while it has no
    # reply yet, which Send again would send with it (mc_llm_media).
    history = _as_sent(key, history, spent=_ends_on_reply(history))
    # Counted as the thread's next reply would be sent: its thinking's line at
    # the prompt's front, and its earlier thinking while it keeps it.
    thinking, reasoning = _thinking_for(_thread_state(key), key)
    plan, extra, counter = _windowed(key, history, character, persona, reply_limit=tokens,
                                     every=every, emotion=emotion, steer=steer,
                                     persist=False, counter=counter, reasoning=reasoning)
    sent = history[plan.front:]
    wire = build(character, persona, sent, context_size=plan.context, reply_tokens=tokens,
                 every_picture=every, system_extra=extra, trim=False)
    counter.thinking = thinking
    used, exact = counter.prompt(_with_thinking(wire, reasoning))
    # The builder sends a picture only once its bytes are read off disk, which
    # a reading never does: the stills the window carries are charged here --
    # a video's at what its clip costs (mc_llm_video), while it is read as one.
    carried = [index for index in mc_llm_window.stills(history, every, window.sight)
               if index >= plan.front]
    import mc_llm_vision

    # A still at the detail Setup chooses (mc_llm_vision.still_tokens).
    used += sum(_picture_tokens(history[index], mc_llm_vision.still_tokens())
                for index in carried)
    summary = None
    if window.summary:
        summary = {"tokens": window.summary_tokens, "covers": window.upto,
                   "text": window.summary}
    return {"used": int(used), "limit": plan.context, "room": plan.room,
            "reserve": plan.reserve, "exact": bool(exact), "front": plan.front,
            "sent": len(sent), "messages": len(history),
            "first": mc_llm_window.floor(window), "summary": summary}


def _picture_tokens(message, still: int) -> int:
    """What a carried picture costs a prompt: a still's price, or its clip's."""
    try:
        import mc_llm_video

        found = mc_llm_video.message_tokens(message)
    except Exception:
        found = None
    return still if found is None else found


_parts_readings: dict = {}


def prompt_parts(key: Key) -> dict | None:
    """What the thread's next prompt is made of, for Conversation+'s token bar
    (:mod:`mc_llm_prompt_parts`): the prompt :func:`context_reading` counts, split into
    the instructions, the words, and each picture, note, finding and video. ``None`` for
    no thread. Remembered as a reading is, so asking again costs nothing."""
    import mc_llm_conversation_service as service
    import mc_llm_prompt_parts as parts
    import mc_llm_tokens
    import mc_llm_vision
    import mc_llm_window

    reading = context_reading(key)
    if not reading:
        return None
    conversation, raw = store_module.read(service.chats(), key)
    memo = (key.character, key.thread_id, str(store_module.token_of(conversation, raw)),
            int(reading["used"]), int(reading["front"]), bool(reading["exact"]),
            int(reading["limit"]), mc_llm_vision.still_tokens())
    with _readings_lock:
        found = _parts_readings.get(memo)
    if found is None:
        history = list(conversation.messages)
        window = mc_llm_window.for_thread(key.character, key.thread_id)
        every = _every_picture(key)
        counter = mc_llm_tokens.for_view(window.ratio)
        # As the reading builds it: the same copies, so the same lines in them.
        history = _as_sent(key, history, spent=_ends_on_reply(history))
        front = int(reading["front"])
        carried = {index for index in mc_llm_window.stills(history, every, window.sight)
                   if index >= front}
        still = mc_llm_vision.still_tokens()

        def media(message, index):
            return parts.carried_parts(key, message, index, still,
                                       lambda shown: _picture_tokens(shown, still))

        found = parts.summary(parts.breakdown(history[front:], front, carried, counter, media),
                              int(reading["used"]))
        with _readings_lock:
            _parts_readings[memo] = found
            while len(_parts_readings) > READINGS_KEPT:
                _parts_readings.pop(next(iter(_parts_readings)))
    answer = dict(found)
    answer.update({"used": int(reading["used"]), "limit": int(reading["limit"]),
                   "exact": bool(reading["exact"]), "sent": int(reading["sent"]),
                   "messages": int(reading["messages"]),
                   "pictures": _picture_mode(key)})
    return answer


def _compaction_progress(key: Key):
    try:
        import mc_llm_compact

        return mc_llm_compact.progress(key)
    except Exception:
        logger.debug("Model Chain: could not read a compaction's progress", exc_info=True)
        return None


def _cache_pending(key: Key) -> bool:
    try:
        import mc_llm_cache_update
        import mc_llm_conversation_service as service

        return mc_llm_cache_update.pending(service.conversation_name(key))
    except Exception:
        return False


def _fingerprint(store, key: Key) -> str:
    """The conversation's exact bytes, right now. Empty if it cannot be read.

    One extra read, once per operation, off every hot path: it happens between
    accepting the command and starting the model, where the next thing that
    will happen is a model load measured in seconds.
    """
    from prompt_master.chat.history import fingerprint

    try:
        _, raw = store_module.read(store, key)
        return fingerprint(raw)
    except Exception:
        logger.debug("Model Chain: could not fingerprint a conversation", exc_info=True)
        return ""


def _plan(store, envelope) -> dict:
    """The acceptance transaction, and the immutable snapshot of what to ask.

    "Immutable" is the load-bearing word (7.3). Everything the request is built
    from -- the messages up to the target, the character, the persona, the
    sampling, the prefix -- is captured here, under the lock, and the model is
    asked from that capture. A conversation edited while a reply streams
    therefore produces the reply that was asked for, not one built from a
    history that changed underneath it.
    """
    import mc_llm_conversation_service as service

    action = envelope.action
    if action == service.SEND:
        return _plan_send(store, envelope)
    if action == service.REGENERATE:
        return _plan_regenerate(store, envelope)
    if action == service.CONTINUE:
        return _plan_continue(store, envelope)
    if action == service.RESEND_FROM_USER:
        return _plan_resend(store, envelope)
    raise service.Refused(service.INVALID_INPUT, f"{action} does not produce a reply.")


def _plan_send(store, envelope) -> dict:
    from prompt_master.chat.history import USER

    import mc_llm_conversation_service as service

    text = (envelope.payload.get("text") or "").strip()
    tokens = _tokens_of(envelope.payload)
    uploads = _staged_uploads(tokens)
    held = _held_media(envelope.payload.get("media"))
    if not text and not uploads and not held:
        raise service.Refused(service.INVALID_INPUT, "Write a message first.")
    key = envelope.conversation
    # Learn's conversation (mc_plus_learn): words alone, every @ name a word asked
    # about, and only a question the model's context holds with the guide.
    learn = _learn(key)
    if learn:
        import mc_plus_learn

        if uploads or held:
            raise service.Refused(service.INVALID_INPUT, mc_plus_learn.WORDS_ONLY)
        said = _learn_refusal(key, text)
        if said:
            raise service.Refused(service.INVALID_INPUT, said)
    # A wildcard a Conversation+ message names has to have lines to draw from
    # (2026-12-11: "@wildcard.kangles tells the LLM a wildcard is in play").
    said = (_wildcard_refusal(envelope, key, text) or _update_refusal(envelope, key, text)
            or _new_refusal(envelope, key, text) or _upscale_refusal(envelope, key, text))
    if said:
        raise service.Refused(service.INVALID_INPUT, said)
    # The thread as it is, for what this message's names reach in it: its attachments
    # (@object.info.attach) and the Forge macro it ran last (@forge.lora).
    before = _thread_history(store, key, text)
    said = (_chain_refusal(envelope, key, text, bool(uploads or held))
            or _inspect_refusal(envelope, key, text, before, bool(uploads or held)))
    if said:
        raise service.Refused(service.INVALID_INPUT, said)
    # The files of the objects folder it names (2026-12-11, mc_plus_objects), and the
    # pictures and videos attached in the thread whose settings it asks for: read now,
    # for this message's reply alone, and refused here in a sentence when one cannot go.
    planned = _objects_planned(envelope, key, text, attached=_attached(uploads, before, text))
    # The Forge LoRAs it adds to the thread's macros (2026-12-11, mc_plus_loras).
    try:
        loras = _loras_planned(envelope, key, text, before, planned)
    except BaseException:
        _objects_released(planned)
        raise
    # The two macros or pictures whose LoRAs its @lora.compare asks for (2026-12-22,
    # mc_plus_compare): read now, and refused here when they cannot be compared.
    try:
        # The picture whose boxes its @bbox opens (2026-12-28, mc_plus_boxes), read the same
        # way, and first: it is the one that says the two go in messages of their own.
        opened = _boxes_planned(envelope, key, text, before, uploads=uploads, held=held,
                                planned=planned)
        compared = _compare_planned(envelope, key, text, before, uploads=uploads, held=held,
                                    planned=planned)
    except BaseException:
        _objects_released(planned)
        raise
    # Pictures of yours uploaded for it, then the thread's own attached by a long press
    # or a right click on each (the page's `media`), then those its words name:
    # @image.N, @video.N, @video.N.again (mc_llm_media), then its objects' own. Up to
    # MAX_PICTURES of them, and a video alone (2026-12-10: several pictures in one message).
    found_all = []
    try:
        for reference in held:
            found_all.append(_resolved_media(key, reference, "attached to it"))
        # @image.N and @video.N are Conversation+'s (2026-12-15): elsewhere they are words.
        # Those a compare names are its sides: a model that sees no pictures is told their
        # LoRAs all the same, and one that sees them is shown them as in any message.
        if not learn and _plus_thread(envelope, key) and not ((compared or opened) and not _sees()):
            found_all.extend(_named_all(key, text, bool(uploads) or bool(found_all), found_all))
        if planned is not None:
            import mc_plus_objects

            found_all.extend(mc_plus_objects.found_of(planned))
        _one_video_alone(uploads, found_all)
        if len(uploads) + len(found_all) > MAX_PICTURES:
            raise service.Refused(service.INVALID_INPUT,
                                  f"A message carries at most {MAX_PICTURES} pictures.")
    except BaseException:
        for found in found_all:
            _let_go(found)
        _objects_released(planned)
        raise
    staged = uploads[0] if uploads else None
    found = found_all[0] if found_all and not uploads else None
    # A picture or video a macro made brings the prompt it was made from with it.
    made_all = [_made_by(key, each) for each in found_all]
    video = getattr(staged, "video", None) if staged is not None else None
    meta = video.meta() if video is not None else (found.meta if found is not None else None)
    # How a video goes, chosen now and kept with the message: looked at, or the
    # character's description of it in its place (mc_llm_media.decide).
    shown_as = _decided(key.character, meta, found.record if found is not None else "",
                        again=bool(getattr(staged, "look", False)) if staged is not None
                        else bool(found is not None and found.again))
    if meta is not None:
        # A video goes as a video or as its frames (mc_llm_video.way): only a
        # model shown no pictures at all is refused one, here, in its sentence.
        # Its description is words, which any model reads.
        said = "" if shown_as == "description" else _video_refusal()
        if said:
            for each in found_all:
                _let_go(each)
            raise service.Refused(service.VISION_UNAVAILABLE, said)
    elif (uploads or found_all) and not _sees():
        for each in found_all:
            _let_go(each)
        raise service.Refused(service.VISION_UNAVAILABLE,
                              "The model running has no vision projector, so the attached "
                              "image cannot be sent to it. Choose one in Setup, or remove "
                              "the image.")

    captured: dict = {}
    receipt = Receipt(operation_id=envelope.operation_id, action=envelope.action,
                      issued_at=envelope.issued_at, payload_digest=envelope.digest())
    # Before the message is kept: a thread it makes Conversation+ keeps its
    # picture whole for its macros (_plus_original).
    _plus_adopt(envelope, key, (), text=text)
    # The lines its wildcards draw, kept with it: every prompt the thread builds reads
    # the same one where each name stands (mc_plus.drawn_history).
    drawn = _wildcards_drawn(key, text)

    def change(conversation):
        import mc_llm_attachments

        # (record, name, made) for each picture, first to last.
        pictures = []
        # The settings an upload carried as it arrived, kept by the record it is kept
        # under (@object.info.attach, mc_plus_attached).
        infos = []
        kept_as = {}
        if video is not None:
            import mc_llm_video

            kept = mc_llm_video.keep(video, conversation.character)
            pictures.append((kept, staged.name, None))
            _kept_settings(infos, planned, staged, kept, "video")
        else:
            import mc_llm_media

            for upload in uploads:
                kept = mc_llm_media.keep_upload(upload.image, key, conversation)
                _plus_original(key, kept, upload.image)
                pictures.append((kept, upload.name, None))
                kept_as[getattr(upload, "token", "")] = kept
                _kept_settings(infos, planned, upload, kept, "image")
        if video is None and found_all:
            import mc_llm_media

            for each, made in zip(found_all, made_all):
                kept = mc_llm_media.keep(each, key, conversation.character)
                item = getattr(each, "object_item", None)
                if item is not None:
                    # An object's picture: kept whole for the thread's macros too.
                    item.record = kept
                    if item.picture is not None:
                        _plus_original(key, kept, _opened(item.picture))
                pictures.append((kept, each.word, made))
        pictures = [picture for picture in pictures if picture[0]]
        for record, _name, _made in pictures:
            _number_media(key, record, meta is not None)
        if compared is not None:
            import mc_llm_media
            import mc_plus_compare

            mc_plus_compare.finish(compared, kept_as,
                                   lambda record: mc_llm_media.number_of(key, record, False))
        if opened is not None:
            import mc_llm_media
            import mc_plus_boxes

            mc_plus_boxes.finish(opened, kept_as,
                                 lambda record: mc_llm_media.number_of(key, record, False))
        first = pictures[0] if pictures else ("", "", None)
        conversation.append(USER, text, image_name=first[1], image_path=first[0],
                            shown_as=shown_as, made_from=first[2] if first[0] else None,
                            more_images=[{"path": record, "name": name, "made_from": made}
                                         for record, name, made in pictures[1:]],
                            drawn=drawn,
                            objects=planned.entries() if planned is not None else None,
                            loras=loras, infos=infos, compare=compared, boxes=opened)
        captured["target_index"] = len(conversation.messages)
        captured["history"] = list(conversation.messages)
        captured["prefix"] = conversation.response_prefix
        return True

    try:
        committed = store_module.transaction(store, key, envelope.expected_revision, change,
                                             receipt=receipt)
    finally:
        for each in found_all:
            _let_go(each)
    if tokens:
        import mc_llm_attachment_staging as staging

        for token in tokens:
            staging.consume(token)
    if len(uploads) + len(found_all) > 1:
        logger.info("Model Chain: LLM conversation — a message is sent with %d pictures",
                    len(uploads) + len(found_all))
    service.publish(service.CONVERSATION_CHANGED, key, revision=committed.revision)
    if not learn:
        _history_used(key, text)
    return _capture(envelope, key, captured["target_index"], APPEND, 0, committed.revision,
                    captured["history"], captured["prefix"], persisted=True,
                    result_revision=committed.revision)


def _plus_thread(envelope, key: Key) -> bool:
    """Whether a message goes in a Conversation+ thread, or one it makes so: where its @
    names are tools (2026-12-15: "That @ symbol to open up a tool is intended to only be
    used in the conversation+ mode"). Never raises."""
    try:
        import mc_plus

        return mc_plus.becomes_plus(key, "", asked=(envelope.payload or {}).get("plus") is True)
    except Exception:
        logger.debug("Model Chain: could not read whether a thread is Conversation+",
                     exc_info=True)
        return False


def _history_used(key: Key, text) -> None:
    """What a Conversation+ message used, for the @ list (:mod:`mc_plus_history`); a
    thread that is not one keeps nothing. Never raises."""
    try:
        import mc_plus
        import mc_plus_history

        if mc_plus.is_plus(key):
            mc_plus_history.record(key, text)
    except Exception:
        logger.debug("Model Chain: a message's @ names could not be kept", exc_info=True)


MAX_PICTURES = 8
"""The most pictures one message carries (``prompt_master.chat.history.MAX_PICTURES``)."""


def _learn_refusal(key: Key, text: str) -> str:
    """Why a question in Learn's conversation cannot be asked, or ``""``. The character's
    prompt with the guide and the macros (:func:`mc_plus_learn.note`), the question and
    room for the answer are weighed, and Learn's own context worked out from them
    (:func:`mc_plus_learn.context_for`) and kept for the question's request: the model
    runs at it on a start of its own, whatever its own context (2026-12-12: "I want the
    token limit adjusted so that I can actually do the learn chat. but not adjusted for
    the normal chat"). Refused only where the model reads fewer tokens than that at all.
    The window keeps the rest of the conversation to what fits, as every thread's does."""
    try:
        import mc_plus_learn

        # Only on the fastest card, before anything is weighed or loaded.
        said = mc_plus_learn.device_refusal()
        if said:
            return said
    except Exception:
        logger.debug("Model Chain: could not read which card Learn may run on", exc_info=True)
    try:
        import mc_plus_learn

        fixed, needed, native, exact = _learn_needed(key, text)
        context = mc_plus_learn.context_for(needed, native)
        if context:
            mc_plus_learn.remember(key, context)
        logger.info("Model Chain: Conversation+ — a Learn question: the guide and the macros "
                    "take %s tokens%s, %s with the question and its answer's room; Learn runs "
                    "the model at %s of its own (its own context: %s)", f"{fixed:,}",
                    "" if exact else " (estimated)", f"{needed:,}",
                    f"{context:,}" if context else "none", f"{_context_size():,}")
        return mc_plus_learn.refusal_for_fit(needed, native)
    except Exception:
        logger.debug("Model Chain: could not weigh Learn's guide against the context",
                     exc_info=True)
        return ""


def _learn_needed(key: Key, text: str) -> tuple:
    """``(fixed, needed, native, exact)`` for a question ``text`` in Learn's conversation:
    the character's prompt with the guide and the macros in tokens, that with the
    question and room for its answer, the model's own length (0 unknown), and whether the
    count is the running server's own."""
    from prompt_master.chat.prompt import system_message

    import mc_llm_tokens
    import mc_llm_window

    character = _character(key.character)
    persona = _persona()
    kept = mc_llm_window.for_thread(key.character, key.thread_id)
    counter = mc_llm_tokens.for_server(kept.ratio)
    extra = _window_extra(kept, _emotion_note(_emotion_of(key), character, persona,
                                              _emotion_mode()),
                          _injection_note(key), _plus_note(key))
    state = _thread_state(key)
    chosen = state.values if state is not None else _generation_of(key)
    fixed = counter.message(system_message(character, persona, extra))
    needed = fixed + counter.message(text) + _reply_tokens(chosen)
    return fixed, needed, _native_context(), bool(counter.exact)


def _native_context() -> int:
    """The most tokens the model reads at all -- its header's length -- or 0 unknown."""
    try:
        import mc_llm_model_settings
        import mc_llm_runtime

        model = mc_llm_runtime.config().model
        return int(mc_llm_model_settings.native_context(model) or 0) if model is not None else 0
    except Exception:
        logger.debug("Model Chain: could not read the model's own length", exc_info=True)
        return 0


def _learn_context(key: Key) -> int:
    """Learn's own context for ``key``'s questions: as its last Send worked it out
    (:func:`_learn_refusal`), else worked out now for an empty question -- the meter's
    after a restart -- and kept. 0 where it cannot be."""
    try:
        import mc_plus_learn

        found = mc_plus_learn.context_of(key)
        if found:
            return found
        _, needed, native, _ = _learn_needed(key, "")
        found = mc_plus_learn.context_for(needed, native)
        if found:
            mc_plus_learn.remember(key, found)
        return found
    except Exception:
        logger.debug("Model Chain: could not work out Learn's own context", exc_info=True)
        return 0


def _tokens_of(payload) -> list:
    """The staged uploads a send carries, in order, each once: ``attachment_token`` and
    then ``attachment_tokens``."""
    found = []
    for token in [payload.get("attachment_token") or ""] + list(
            payload.get("attachment_tokens") or ()):
        if token and token not in found:
            found.append(token)
    return found


def _staged_uploads(tokens) -> list:
    """The uploads ``tokens`` name, ready to be kept, in order: refused in the page's words
    when one has gone or is still being prepared."""
    import mc_llm_conversation_service as service

    uploads = []
    if tokens:
        import mc_llm_attachment_staging as staging

        for token in tokens:
            staged = staging.resolve(token)
            if staged is None:
                raise service.Refused(service.ATTACHMENT_EXPIRED, "Attach this image again.")
            if not staged.ready:
                raise service.Refused(service.ATTACHMENT_NOT_READY,
                                      "That picture is still being prepared.")
            uploads.append(staged)
    return uploads


def _held_media(value) -> list:
    """The page's ``media`` -- one of the thread's own, or several, each attached by a
    hold on it -- as :func:`_attached_media` gives each, in order, each once."""
    found = []
    for each in value if isinstance(value, list) else [value]:
        reference = _attached_media(each)
        if reference is None:
            continue
        if any(reference["kind"] == kept["kind"] and reference["number"] == kept["number"]
               for kept in found):
            continue
        found.append(reference)
    return found


def _named_all(key: Key, text: str, has_own: bool, attached: list) -> list:
    """What a message's words attach (:func:`mc_llm_media.references`), after what it
    carries already (``attached``): every picture it names, in order, each once; or --
    for a message with nothing of its own whose first name is a video's -- that video,
    alone, as it always was. A video named after anything else is words alone.
    Refused in the page's words for a name the thread has not given."""
    try:
        import mc_llm_media
    except Exception:
        logger.debug("Model Chain: the conversation's media could not be read", exc_info=True)
        return []
    named = mc_llm_media.references(text)
    if not named:
        return []
    if not has_own and named[0]["kind"] == "video":
        return [_resolved_media(key, named[0], "which it names")]
    taken = {(each.kind, each.number) for each in attached}
    found = []
    try:
        for reference in named:
            if reference["kind"] != "image" or ("image", reference["number"]) in taken:
                continue
            taken.add(("image", reference["number"]))
            found.append(_resolved_media(key, reference, "which it names"))
    except BaseException:
        for each in found:
            _let_go(each)
        raise
    return found


def _thread_history(store, key: Key, text: str) -> list:
    """The thread's messages before this one, for a message that names something in
    them: ``@object.info.attach``, ``@forge.lora``, ``@lora.compare``, ``@bbox``, ``@inspect``, ``@image.N.info`` or
    ``@video.N.info``. ``[]`` for any other, and for a
    thread that cannot be read: what it names is then refused as not there."""
    lowered = str(text or "").lower()
    import mc_plus_loras

    if "@object.info.attach" not in lowered and not mc_plus_loras.names_in(text) \
            and "@lora.compare" not in lowered and "@bbox" not in lowered \
            and "@inspect" not in lowered and not _names_info(text):
        return []
    try:
        conversation, _raw = store_module.read(store, key)
        return list(conversation.messages)
    except Exception:
        logger.debug("Model Chain: could not read a thread for what a message names in it",
                     exc_info=True)
        return []


def _attached(uploads, history, text) -> list:
    """What ``@object.info.attach`` can name (:func:`mc_plus_attached.candidates`): this
    message's uploads, then the thread's. Never raises."""
    if "@object.info.attach" not in str(text or "").lower() and not _names_info(text):
        return []
    try:
        import mc_plus_attached

        return mc_plus_attached.candidates(uploads, history)
    except Exception:
        logger.debug("Model Chain: could not list a thread's attachments", exc_info=True)
        return []


def _names_info(text) -> bool:
    """Whether ``text`` names a picture's or a video's settings: ``@image.N.info``, which
    reads what a picture of yours carried from the thread (:mod:`mc_llm_media`)."""
    try:
        import mc_llm_media

        return mc_llm_media.names_info(text)
    except Exception:
        return False


def _kept_settings(infos: list, planned, upload, record: str, kind: str) -> None:
    """The settings ``upload`` carried, kept with the message by ``record``; and the
    record of the picture each of its ``@object.info.attach`` items names. Never fails
    the message: an attachment whose settings are not kept is still attached."""
    for item in (planned.items if planned is not None else ()):
        if item.attach == "here" and item.token and item.token == getattr(upload, "token", ""):
            item.record = record
    settings = getattr(upload, "info", "") or ""
    if not settings or not record:
        return
    try:
        import mc_plus_attached

        name = mc_plus_attached.keep(settings, getattr(upload, "info_text", "") or "")
        infos.append({"record": record, "name": getattr(upload, "name", "") or "", "kind": kind,
                      "settings": settings, "file": name})
    except Exception:
        logger.warning("Model Chain: the settings an attachment carried could not be kept",
                       exc_info=True)


def _update_refusal(envelope, key: Key, text) -> str:
    """Why a message with ``@NAME.update`` in it cannot go, or ``""``: it saves a macro and
    sends nothing, so the page does it alone (:func:`mc_plus_loras.only_updates`)."""
    try:
        import mc_plus_loras

        # Only a name that is a macro's: "@weather.update" is words to the model.
        names = [name for name in mc_plus_loras.update_names(text) if mc_plus_loras.saves(name)]
        if not names:
            return ""
        import mc_plus

        if not mc_plus.becomes_plus(key, text, asked=(envelope.payload or {}).get("plus") is True):
            return ""
    except Exception:
        logger.debug("Model Chain: could not ask whether a message saves a macro", exc_info=True)
        return ""
    return (f"@{names[0]}.update saves the macro's last run into it and sends nothing to the "
            "model: send it alone in its message.")


def _new_refusal(envelope, key: Key, text) -> str:
    """Why a message with a ``.new`` in it cannot go, or ``""``: it saves a new macro and
    sends nothing, so the page saves it alone (:func:`mc_plus_new.save_message`)."""
    try:
        import mc_plus_new

        if not mc_plus_new.names_in(text):
            return ""
        import mc_plus

        if not mc_plus.becomes_plus(key, text, asked=(envelope.payload or {}).get("plus") is True):
            return ""
        return mc_plus_new.refusal(text)
    except Exception:
        logger.debug("Model Chain: could not ask whether a message saves a new macro",
                     exc_info=True)
        return ""


def _upscale_refusal(envelope, key: Key, text) -> str:
    """Why a message with an ``@upscale`` in it cannot go, or ``""``
    (:func:`mc_plus_upscale.refusal`)."""
    try:
        import mc_plus
        import mc_plus_upscale

        if not mc_plus_upscale.names_in(text) or not mc_plus.becomes_plus(
                key, text, asked=(envelope.payload or {}).get("plus") is True):
            return ""
        return mc_plus_upscale.refusal(key, text)
    except Exception:
        logger.debug("Model Chain: could not ask whether a message can upscale", exc_info=True)
        return ""


def _chain_refusal(envelope, key: Key, text, carries: bool) -> str:
    """Why a message with an ``@edit`` or a ``@mask`` in it cannot go, or ``""``
    (:func:`mc_plus_chain.refusal`)."""
    try:
        import mc_plus
        import mc_plus_chain

        if not mc_plus_chain.names_in(text) or not mc_plus.becomes_plus(
                key, text, asked=(envelope.payload or {}).get("plus") is True):
            return ""
        return mc_plus_chain.refusal(key, text, carries)
    except Exception:
        logger.debug("Model Chain: could not ask whether a message can edit or mask", exc_info=True)
        return ""


def _inspect_refusal(envelope, key: Key, text, history, carries: bool) -> str:
    """Why a message with an ``@inspect`` in it cannot go, or ``""``
    (:func:`mc_plus_inspect.refusal`). ``carries``: it brings a picture of its own."""
    try:
        import mc_plus
        import mc_plus_inspect

        if not mc_plus_inspect.names_in(text) or not mc_plus.becomes_plus(
                key, text, asked=(envelope.payload or {}).get("plus") is True):
            return ""
        return mc_plus_inspect.refusal(key, text, history, carries)
    except Exception:
        logger.debug("Model Chain: could not ask whether a message can show notes", exc_info=True)
        return ""


def _loras_planned(envelope, key: Key, text: str, history, planned) -> list | None:
    """What a Conversation+ message's ``@forge.lora`` add (:func:`mc_plus_loras.plan`),
    read now, or None. Refused in the page's words, the message kept in its box."""
    import mc_llm_conversation_service as service

    try:
        import mc_plus
        import mc_plus_loras

        if not mc_plus_loras.names_in(text):
            return None
        if not mc_plus.becomes_plus(key, text, asked=(envelope.payload or {}).get("plus") is True):
            return None
    except Exception:
        logger.debug("Model Chain: could not ask whether a message adds LoRAs", exc_info=True)
        return None
    try:
        import mc_plus_macros

        bare = mc_plus_loras.without(text)
        records = [mc_plus_macros.get(name) for name in mc_plus.mentions(bare)]
        records = [record for record in records if record is not None]
        for item in (planned.items if planned is not None else ()):
            if item.macro and item.macro.get("name") not in {each["name"] for each in records}:
                records.append(item.macro)
        settings = mc_plus.state(key)
        pinned = mc_plus_macros.get(settings["pin"]) if settings.get("pin") else None
        return mc_plus_loras.plan(key, text, named_records=records, pinned=pinned,
                                  last_forge=mc_plus_loras.last_forge(key, history),
                                  history=history)
    except mc_plus_loras.LoraRefused as refusal:
        logger.info("Model Chain: LLM conversation — a message was refused for a LoRA it adds")
        raise service.Refused(service.INVALID_INPUT, str(refusal))
    except service.Refused:
        raise
    except Exception:
        logger.warning("Model Chain: a message's LoRAs could not be read", exc_info=True)
        raise service.Refused(service.INVALID_INPUT,
                              "The LoRAs this message adds could not be read; the log says why.")


def _compare_planned(envelope, key: Key, text: str, history, *, uploads=(), held=(), planned=None,
                     own=()) -> dict | None:
    """What a Conversation+ message's ``@lora.compare`` compares
    (:func:`mc_plus_compare.plan`), read now, or None. Refused in the page's words, the
    message kept in its box."""
    import mc_llm_conversation_service as service

    try:
        import mc_plus
        import mc_plus_compare

        if not mc_plus_compare.names_in(text):
            return None
        if not mc_plus.becomes_plus(key, text, asked=(envelope.payload or {}).get("plus") is True):
            return None
    except Exception:
        logger.debug("Model Chain: could not ask whether a message compares LoRAs", exc_info=True)
        return None
    try:
        return mc_plus_compare.plan(key, text, history=history, uploads=uploads, held=held,
                                    planned=planned, own=own)
    except mc_plus_compare.CompareRefused as refusal:
        logger.info("Model Chain: LLM conversation — a message was refused for the LoRAs it compares")
        raise service.Refused(service.INVALID_INPUT, str(refusal))
    except Exception:
        logger.warning("Model Chain: the LoRAs a message compares could not be read", exc_info=True)
        raise service.Refused(service.INVALID_INPUT,
                              "The LoRAs this message compares could not be read; the log says why.")


def _boxes_planned(envelope, key: Key, text: str, history, *, uploads=(), held=(), planned=None,
                   own=()) -> dict | None:
    """The boxes a Conversation+ message's ``@bbox`` opens (:func:`mc_plus_boxes.plan`), read
    now, or None. Refused in the page's words, the message kept in its box."""
    import mc_llm_conversation_service as service
    import mc_plus
    import mc_plus_boxes

    if not mc_plus_boxes.names_in(text) or not mc_plus.becomes_plus(
            key, text, asked=(envelope.payload or {}).get("plus") is True):
        return None
    try:
        return mc_plus_boxes.plan(key, text, history=history, uploads=uploads, held=held,
                                  planned=planned, own=own)
    except mc_plus_boxes.BoxesRefused as refusal:
        logger.info("Model Chain: LLM conversation — a message was refused for the boxes it opens")
        raise service.Refused(service.INVALID_INPUT, str(refusal))
    except Exception:
        logger.warning("Model Chain: the boxes a message opens could not be read", exc_info=True)
        raise service.Refused(service.INVALID_INPUT,
                              "The boxes this message opens could not be read; the log says why.")


def _numbers_of(key: Key, message) -> list:
    """The numbers of the pictures a message of yours carries, first to last."""
    try:
        import mc_plus

        numbers = mc_plus.state(key)["pictures"]
        return [numbers[record] for record in getattr(message, "records", ()) if record in numbers]
    except Exception:
        return []


def _objects_planned(envelope, key: Key, text: str, attached=None):
    """What a Conversation+ message's objects are (:func:`mc_plus_objects.plan`), read
    now, or None. Refused in the page's words, the message kept in its box. Only in a
    thread that is Conversation+ or that this message makes one: anywhere else a
    message is sent as it was typed."""
    import mc_llm_conversation_service as service

    try:
        import mc_plus
        import mc_plus_objects

        if not mc_plus_objects.names_in(text):
            return None
        if not mc_plus.becomes_plus(key, text, asked=(envelope.payload or {}).get("plus") is True):
            return None
    except Exception:
        logger.debug("Model Chain: could not ask whether a message names objects", exc_info=True)
        return None
    try:
        import mc_llm_tokens

        kept = None
        try:
            import mc_llm_window

            kept = mc_llm_window.for_thread(key.character, key.thread_id)
        except Exception:
            kept = None
        counter = mc_llm_tokens.for_server(getattr(kept, "ratio", 0.0) or 0.0)
        planned = mc_plus_objects.plan(key, text, sees=_sees(), context=_context_of(key),
                                       counter=counter, attached=attached)
    except mc_plus_objects.ObjectRefused as refusal:
        logger.info("Model Chain: LLM conversation — a message was refused for an object it names")
        raise service.Refused(service.INVALID_INPUT, str(refusal))
    except service.Refused:
        raise
    except Exception:
        logger.warning("Model Chain: a message's objects could not be read", exc_info=True)
        raise service.Refused(service.INVALID_INPUT,
                              "The objects this message names could not be read; the log says why.")
    if planned is not None:
        for item in planned.items:
            mc_plus_objects.keep_text(item)
    return planned


def _objects_released(planned) -> None:
    try:
        import mc_plus_objects

        mc_plus_objects.release(planned)
    except Exception:
        logger.debug("Model Chain: could not let go of a message's objects", exc_info=True)


def _opened(raw: bytes):
    """A picture's bytes opened, for a thread's macros to be given it whole."""
    try:
        import io

        from PIL import Image

        picture = Image.open(io.BytesIO(raw))
        picture.load()
        return picture
    except Exception:
        return None


def _one_video_alone(uploads, found_all) -> None:
    """A video goes alone in its message: refused beside anything else."""
    import mc_llm_conversation_service as service

    items = len(uploads) + len(found_all)
    videos = sum(1 for upload in uploads if getattr(upload, "video", None) is not None) \
        + sum(1 for each in found_all if getattr(each, "video", False))
    if videos and items > 1:
        raise service.Refused(service.INVALID_INPUT,
                              "A video goes alone in its message: send the pictures in "
                              "another one.")


def _attached_media(value) -> dict | None:
    """The page's ``media`` -- ``{kind, number}`` of a picture or video of the thread's,
    attached by a long press or a right click on it, as the service checked it
    (``mc_llm_conversation_service._media``) -- as :func:`mc_llm_media.resolve` takes
    it, or ``None`` when there is none."""
    if not isinstance(value, dict):
        return None
    kind, number = value["kind"], value["number"]
    found = {"kind": kind, "number": number, "again": bool(value.get("again")),
             "word": f"@{kind}.{number}"}
    if value.get("thread"):
        found["thread"] = str(value["thread"])
    return found


def _resolved_media(key: Key, reference: dict, how: str):
    """What ``reference`` attaches in ``key``'s thread (:func:`mc_llm_media.resolve`),
    refused in the page's words for a number the thread has not given."""
    import mc_llm_conversation_service as service
    import mc_llm_media

    source = key
    other = str(reference.get("thread") or "")
    if other and other != key.thread_id:
        # One of another thread's, held in the Gallery: read there, numbered here.
        source = Key(character=key.character, thread_id=other)
    try:
        found = mc_llm_media.resolve(source, key.character, reference)
    except mc_llm_media.MediaRefused as refusal:
        said = str(refusal)
        if source is not key:
            said = said.replace("in this conversation", "in that thread")
        raise service.Refused(service.INVALID_INPUT, said)
    if source is not key:
        found.source, found.source_number = source, found.number
        found.number = 0
        found.word = ("A video" if found.kind == "video" else "A picture") + " from another thread"
        logger.info("Model Chain: LLM conversation — a message is sent with @%s.%d of another "
                    "thread, %s", found.kind, found.source_number, how)
        return found
    logger.info("Model Chain: LLM conversation — a message is sent with @%s.%d, %s",
                found.kind, found.number, how)
    return found


def _made_by(key: Key, found) -> dict | None:
    """What made ``found`` when a macro did (:func:`mc_llm_media.made_by`): kept with the
    message it goes with. Never raises."""
    if found is not None and getattr(found, "source", None) is not None:
        key, number = found.source, found.source_number
    else:
        number = getattr(found, "number", 0)
    if found is None or not number:
        return None
    try:
        import mc_llm_media

        made = mc_llm_media.made_by(key, found.kind, number)
    except Exception:
        logger.debug("Model Chain: could not read what made a picture", exc_info=True)
        return None
    if made is not None:
        import mc_plus

        logger.info("Model Chain: LLM conversation — @%s.%d goes with the prompt @%s made it "
                    "from", found.kind, found.number, mc_plus.logged(made.get("macro") or "macro"))
    return made


def _decided(character: str, meta, record: str, again: bool) -> str:
    try:
        import mc_llm_media

        return mc_llm_media.decide(character, meta, record, again)
    except Exception:
        logger.debug("Model Chain: could not decide how a video is shown", exc_info=True)
        return "look" if meta is not None else ""


def _number_media(key: Key, record: str, video: bool) -> None:
    """Give a picture or video just kept with a message its number in the thread."""
    try:
        import mc_llm_media

        mc_llm_media.number_of(key, record, video)
    except Exception:
        logger.debug("Model Chain: could not number a picture", exc_info=True)


def _let_go(found) -> None:
    if found is None:
        return
    try:
        import mc_llm_media

        mc_llm_media.let_go(found)
    except Exception:
        logger.debug("Model Chain: could not let go of a cut clip", exc_info=True)


def _plus_adopt(envelope, key: Key, history, text=None) -> None:
    """A message naming one of your macros, or sent from Conversation+'s room, makes
    its thread Conversation+ (:func:`mc_plus.adopt`): the message a reply answers,
    which a continuation's history -- ending on the reply it carries on -- has none of."""
    if text is None:
        last = history[-1] if history else None
        text = last.text if last is not None and getattr(last, "role", "") == "user" else ""
    try:
        import mc_plus

        mc_plus.adopt(key, text, asked=(envelope.payload or {}).get("plus") is True)
    except Exception:
        logger.debug("Model Chain: could not ask whether a message makes a Conversation+ "
                     "thread", exc_info=True)


def _wildcard_refusal(envelope, key: Key, text) -> str:
    """Why a message naming a wildcard with no lines cannot go, or ``""``
    (:func:`mc_plus.wildcard_refusal`). Never raises."""
    try:
        import mc_plus

        return mc_plus.wildcard_refusal(key, text,
                                        asked=(envelope.payload or {}).get("plus") is True)
    except Exception:
        logger.debug("Model Chain: could not ask whether a message's wildcards have lines",
                     exc_info=True)
        return ""


def _wildcards_drawn(key: Key, text) -> list:
    """The lines a Conversation+ message's wildcards draw as it is sent, or ``[]``
    (:func:`mc_plus.drawn_for`). Never raises."""
    try:
        import mc_plus

        return mc_plus.drawn_for(text) if mc_plus.is_plus(key) else []
    except Exception:
        logger.warning("Model Chain: a message's wildcards could not be drawn as it was sent",
                       exc_info=True)
        return []


def _plus_original(key: Key, record: str, picture) -> None:
    """A Conversation+ thread keeps the picture you sent whole, for its macros."""
    try:
        import mc_plus

        if mc_plus.is_plus(key):
            mc_plus.keep_original(record, picture)
            mc_plus.number_pictures(key, [record])
    except Exception:
        logger.debug("Model Chain: could not keep a Conversation+ picture whole", exc_info=True)


def _plan_regenerate(store, envelope) -> dict:
    """Final reply: a version. Earlier reply: a branch. Existing semantics, guarded."""
    from prompt_master.chat.history import ASSISTANT

    import mc_llm_conversation_service as service

    conversation, raw = store_module.read(store, envelope.conversation)
    current = store_module.token_of(conversation, raw)
    if not store_module.matches(envelope.expected_revision, current):
        raise service.Refused(service.STALE_REVISION,
                              "This conversation changed in another window. Your draft is "
                              "safe.", current_revision=current)
    index = _last_reply(conversation, envelope.target_index)
    if not 0 <= index < len(conversation.messages):
        raise service.Refused(service.INVALID_INPUT, "There is no reply to regenerate.")
    if conversation.messages[index].role != ASSISTANT:
        raise service.Refused(service.INVALID_INPUT,
                              "Regenerate applies to a reply. For one of your own "
                              "messages, use Send again from here.")

    if index < len(conversation.messages) - 1:
        # Branch at the message *before* this reply, so the branch ends on the
        # turn the reply was answering. An opening reply has no turn before it,
        # and branch(-1) is the empty copy that says so.
        made, revision = _branched(store, envelope, index - 1)
        history = list(made.messages)
        return _capture(envelope, _key_of(made), len(made.messages), APPEND, 0, revision,
                        history, made.response_prefix, persisted=True,
                        result_revision=revision)

    message = conversation.messages[index]
    history = list(conversation.messages[:index])
    return _capture(envelope, envelope.conversation, index, VERSION, len(message.versions),
                    current, history, conversation.response_prefix, persisted=False,
                    result_revision=int(conversation.revision or 0))


def _plan_continue(store, envelope) -> dict:
    """Final reply: carry on in place. Earlier reply: carry on in a branch (S8).

    The second half is one of the two authorised behaviour changes. Continuing
    an earlier reply used to mutate a message that had descendants: the replies
    under it went on answering a paragraph that no longer said what they were
    answering, and nothing recorded that it had changed.
    """
    from prompt_master.chat.history import ASSISTANT
    from prompt_master.chat.prompt import continue_instruction

    import mc_llm_conversation_service as service

    conversation, raw = store_module.read(store, envelope.conversation)
    current = store_module.token_of(conversation, raw)
    if not store_module.matches(envelope.expected_revision, current):
        raise service.Refused(service.STALE_REVISION,
                              "This conversation changed in another window. Your draft is "
                              "safe.", current_revision=current)
    index = _last_reply(conversation, envelope.target_index)
    if not 0 <= index < len(conversation.messages):
        raise service.Refused(service.INVALID_INPUT, "There is no reply to continue.")
    message = conversation.messages[index]
    if message.role != ASSISTANT or not message.text.strip():
        raise service.Refused(service.INVALID_INPUT, "There is nothing to carry on from.")

    instruction = continue_instruction(_character(conversation.character))
    if index < len(conversation.messages) - 1:
        made, revision = _branched(store, envelope, index)
        target = len(made.messages) - 1
        carried = made.messages[target]
        return _capture(envelope, _key_of(made), target, IN_PLACE, carried.active, revision,
                        list(made.messages[:target + 1]), made.response_prefix,
                        persisted=True, opening=carried.text, instruction=instruction,
                        result_revision=revision)

    return _capture(envelope, envelope.conversation, index, IN_PLACE, message.active,
                    current, list(conversation.messages[:index + 1]),
                    conversation.response_prefix, persisted=False, opening=message.text,
                    instruction=instruction, result_revision=int(conversation.revision or 0))


def _plan_resend(store, envelope) -> dict:
    """Send again from here — as a branch, never as a truncation (S8).

    The defect this replaces is live data loss at HEAD: ``truncate_after(index)``
    then ``save()`` permanently deleted every message after the selected one.
    It is the same defect ``_regenerate`` was fixed for and the fix was never
    applied here. The original thread is now untouched and the new attempt
    happens in a copy.

    Except for the last message. A message of yours with nothing after it --
    the state a deleted, stopped or failed reply leaves -- has no replies for a
    branch to protect, and copying the whole thread to answer it was a second
    thread nobody asked for, holding the conversation somebody was in the
    middle of. So it is answered in place, the way Send answers: nothing is
    written at acceptance, and the reply is appended under the same revision
    guard every completion has. This is what the flyout's SEND AGAIN is, and
    the tab's "Send again from here" on a last message does the same.

    With ``text`` in the payload it is an edit of that message, and always a
    branch, the last message's too (Conversation+'s Edit, 2026-12-11: "If I edit
    my message, then I should see a pop-up or something that instructs me that
    this could cause a branch. And if I agree, then a branch is created and I
    arrive at that new branch. The old thread stays as is"): the branch holds
    everything before the message, the message with these words and its own
    pictures, and the reply written to it. Conversation+ shows the two as one
    conversation with ‹ › beside the message (:mod:`mc_plus_tree`, 2026-12-25: "I don't
    want the conversation that took place after to disapear").
    """
    from prompt_master.chat.history import USER

    import mc_llm_conversation_service as service

    conversation, raw = store_module.read(store, envelope.conversation)
    current = store_module.token_of(conversation, raw)
    if not store_module.matches(envelope.expected_revision, current):
        raise service.Refused(service.STALE_REVISION,
                              "This conversation changed in another window. Your draft is "
                              "safe.", current_revision=current)
    index = envelope.target_index
    if index is None or not 0 <= index < len(conversation.messages):
        raise service.Refused(service.STALE_REVISION, "That message is not there any more.")
    if conversation.messages[index].role != USER:
        raise service.Refused(service.INVALID_INPUT,
                              "Send again from here applies to one of your own messages. "
                              "For a reply, use Regenerate.")
    edited = envelope.payload.get("text") if "text" in envelope.payload else None
    if edited is not None:
        edited = str(edited).strip()
        edit = _edit_planned(envelope, conversation, index, edited)
        try:
            made, revision = _branched(store, envelope, index, edit=edit)
        finally:
            edit.let_go()
        edit.number(_key_of(made))
        edit.consume()
        _history_used(_key_of(made), edited)
        return _capture(envelope, _key_of(made), len(made.messages), APPEND, 0, revision,
                        list(made.messages), made.response_prefix, persisted=True,
                        result_revision=revision)

    if index == len(conversation.messages) - 1:
        return _capture(envelope, envelope.conversation, len(conversation.messages),
                        APPEND, 0, current, list(conversation.messages),
                        conversation.response_prefix, persisted=False,
                        result_revision=int(conversation.revision or 0))

    made, revision = _branched(store, envelope, index)
    return _capture(envelope, _key_of(made), len(made.messages), APPEND, 0, revision,
                    list(made.messages), made.response_prefix, persisted=True,
                    result_revision=revision)


class _Edit:
    """An edited message of yours as it is sent again: its new words, and everything their
    @ names bring, read as a message sent anew reads them (:func:`_edit_planned`)."""

    def __init__(self, key: Key, text: str):
        self.key = key
        self.text = text
        self.loras = None
        self.compared = None
        self.opened = None
        """The boxes its @bbox opens (:mod:`mc_plus_boxes`), or None."""
        self.planned = None
        """Its objects (:class:`mc_plus_objects.Planned`), or None."""
        self.kept = []
        """The pictures it had and keeps: ``{path, name, made_from}``, first to last."""
        self.inline = True
        """Whether a picture an old chat holds inside itself stays."""
        self.uploads = []
        """Pictures uploaded for it in the editor (``mc_llm_attachment_staging``), after
        those it keeps."""
        self.found = []
        """What its new words attach (:class:`mc_llm_media.Found`), after those."""
        self.made = []
        self.shown_as = ""
        self.added = []
        """``(record, is a video)`` for each of ``found``, once kept (:meth:`fill`)."""

    def fill(self, message) -> None:
        """``message`` given the new words as its one version and what they bring, in the
        write that saves it."""
        import mc_llm_media
        from prompt_master.chat.history import (boxes_of, compare_of, infos_of, loras_of, made_from_of,
                                                more_images_of, objects_of)

        import mc_llm_conversation_service as service

        pictures = list(self.kept)
        infos, kept_as = [], {}
        for upload in self.uploads:
            record = mc_llm_media.keep_upload(upload.image, self.key)
            if not record:
                continue
            kept_as[getattr(upload, "token", "")] = record
            _kept_settings(infos, self.planned, upload, record, "image")
            pictures.append({"path": record, "name": upload.name, "made_from": None})
            self.added.append((record, False))
        for each, made in zip(self.found, self.made):
            record = mc_llm_media.keep(each, self.key, self.key.character)
            item = getattr(each, "object_item", None)
            if item is not None:
                item.record = record
            if not record:
                continue
            pictures.append({"path": record, "name": each.word, "made_from": made})
            self.added.append((record, bool(each.video)))
        if self.compared is not None:
            import mc_plus_compare

            mc_plus_compare.finish(self.compared, kept_as)
        if self.opened is not None:
            import mc_plus_boxes

            mc_plus_boxes.finish(self.opened, kept_as)
        message.versions = [self.text]
        message.active = 0
        message.drawn = list(service._drawn_for(self.text) or [])
        message.loras = loras_of(self.loras)
        message.compare = compare_of(self.compared)
        message.boxes = boxes_of(self.opened)
        message.objects = objects_of(self.planned.entries() if self.planned is not None else None)
        if message.image and not message.image_path:
            if self.inline:
                # A picture an old chat holds inside itself: its message's one picture.
                return
            message.image = ""
        first = pictures[0] if pictures else {}
        message.image_path = first.get("path") or ""
        message.image_name = first.get("name") or ""
        message.made_from = made_from_of(first.get("made_from"))
        message.more_images = more_images_of(pictures[1:]) if pictures else []
        message.shown_as = self.shown_as
        held = set(message.records)
        message.infos = infos_of([entry for entry in list(message.infos) + infos
                                  if entry.get("record") in held])

    def number(self, key: Key) -> None:
        """What was added numbered in the thread the message is in now, before its reply's
        prompt is built."""
        for record, video in self.added:
            _number_media(key, record, video)

    def consume(self) -> None:
        """What was uploaded for it is the message's now."""
        import mc_llm_attachment_staging as staging

        for upload in self.uploads:
            staging.consume(getattr(upload, "token", ""))

    def let_go(self) -> None:
        for each in self.found:
            _let_go(each)
        _objects_released(self.planned)


def _edit_planned(envelope, conversation, index: int, text: str) -> _Edit:
    """What an edited message of yours is sent with (2026-12-25: "add the ability for me to
    call tools inside of the edit of a previous message"): every @ name of its new words
    read as Send reads a new message's -- a wildcard, a LoRA, a compare, a file of the
    objects folder, a picture or video of the thread -- and refused in Send's sentences,
    nothing written, the words kept in the editor.

    Its own pictures stay, but for those taken off in the editor (``keep_pictures``, the
    places of those it keeps; 2026-12-26: "I want to see them all, and be able to delete, or
    add more"), and pictures uploaded there go after them. One that was on it only because
    its old words named it, or an object's, goes when the new words do not name it."""
    from types import SimpleNamespace

    import mc_llm_conversation_service as service
    import mc_llm_media

    key = envelope.conversation
    message = conversation.messages[index]
    before = list(conversation.messages[:index])
    said = (_wildcard_refusal(envelope, key, text) or _update_refusal(envelope, key, text)
            or _new_refusal(envelope, key, text) or _upscale_refusal(envelope, key, text))
    if said:
        raise service.Refused(service.INVALID_INPUT, said)
    edit = _Edit(key, text)
    edit.shown_as = message.shown_as
    edit.uploads = _staged_uploads(_tokens_of(envelope.payload))
    said = (_chain_refusal(envelope, key, text, bool(edit.uploads or message.image_path))
            or _inspect_refusal(envelope, key, text, before, bool(edit.uploads or message.image_path)))
    if said:
        raise service.Refused(service.INVALID_INPUT, said)
    if any(getattr(upload, "video", None) is not None for upload in edit.uploads):
        raise service.Refused(service.INVALID_INPUT,
                              "A video goes alone in its message: send it in a new one.")
    plus = _plus_thread(envelope, key)
    own = _own_pictures(key, message, text) if plus else [
        SimpleNamespace(kind="image", number=0, record=record, video=None)
        for record in message.records]
    places = envelope.payload.get("keep_pictures")
    if places is not None:
        records = message.records
        chosen = {records[place] for place in places if place < len(records)}
        own = [each for each in own if each.record in chosen]
        edit.inline = 0 in places
    inline = bool(message.image and not message.image_path and edit.inline)
    held = {each.record for each in own}
    entries = [{"path": message.image_path, "name": message.image_name,
                "made_from": message.made_from}] + list(message.more_images)
    edit.kept = [entry for entry in entries if entry["path"] and entry["path"] in held]
    if not edit.kept:
        edit.shown_as = ""
    try:
        edit.planned = _objects_planned(envelope, key, text,
                                        attached=_attached(edit.uploads, before + [message], text))
        edit.loras = _loras_planned(envelope, key, text, before, edit.planned)
        edit.opened = _boxes_planned(envelope, key, text, before + [message], uploads=edit.uploads,
                                     planned=edit.planned,
                                     own=[each.number for each in own if each.number])
        edit.compared = _compare_planned(envelope, key, text, before + [message],
                                         uploads=edit.uploads, planned=edit.planned,
                                         own=[each.number for each in own if each.number])
        has_own = bool(own) or bool(edit.uploads) or inline
        if plus and not ((edit.compared or edit.opened) and not _sees()):
            edit.found.extend(_named_all(key, text, has_own, own))
        if edit.planned is not None:
            import mc_plus_objects

            edit.found.extend(mc_plus_objects.found_of(edit.planned))
        if (edit.found or edit.uploads) and inline:
            raise service.Refused(service.INVALID_INPUT,
                                  "This message's picture is kept inside an older conversation, "
                                  "which holds one a message: send the others in a new message.")
        if not text and not edit.kept and not edit.uploads and not edit.found and not inline:
            raise service.Refused(service.INVALID_INPUT, "Your message needs words or a picture.")
        _one_video_alone(own + edit.uploads, edit.found)
        if len(own) + len(edit.uploads) + len(edit.found) > MAX_PICTURES:
            raise service.Refused(service.INVALID_INPUT,
                                  f"A message carries at most {MAX_PICTURES} pictures.")
        edit.made = [_made_by(key, each) for each in edit.found]
        clip = edit.found[0] if edit.found and edit.found[0].meta is not None else None
        if clip is not None:
            edit.shown_as = _decided(key.character, clip.meta, clip.record, again=bool(clip.again))
            refusal = "" if edit.shown_as == "description" else _video_refusal()
            if refusal:
                raise service.Refused(service.VISION_UNAVAILABLE, refusal)
        elif edit.found and not _sees():
            raise service.Refused(service.VISION_UNAVAILABLE,
                                  "The model running has no vision projector, so the pictures "
                                  "these words name cannot be sent to it. Choose one in Setup, "
                                  "or take their names out.")
        elif edit.uploads and not _sees():
            raise service.Refused(service.VISION_UNAVAILABLE,
                                  "The model running has no vision projector, so the pictures "
                                  "you added cannot be sent to it. Choose one in Setup, or take "
                                  "them off.")
        elif own and own[0].video is not None and any(
                each["again"] and each["number"] == own[0].number
                for each in mc_llm_media.references(text)):
            # The video it has, asked to be watched again by its new words.
            edit.shown_as = _decided(key.character, own[0].video, own[0].record, again=True)
    except BaseException:
        edit.let_go()
        raise
    return edit


def _own_pictures(key: Key, message, text: str) -> list:
    """The pictures, or the video, a message keeps as its words become ``text``: ``{kind,
    number, record, video}`` each, ``video`` its clip's numbers or None."""
    from types import SimpleNamespace

    import mc_llm_media
    import mc_llm_video
    import mc_plus

    state = mc_plus.state(key)
    names = {message.image_path: message.image_name}
    names.update((entry["path"], entry.get("name") or "") for entry in message.more_images)
    objects = {entry.get("record") for entry in message.objects
               if entry.get("record") and not entry.get("attach")}
    said = {(each["kind"], each["number"]) for each in mc_llm_media.references(message.text)}
    says = {(each["kind"], each["number"]) for each in mc_llm_media.references(text)}
    found = []
    for record in message.records:
        clip = mc_llm_video.meta_of(record)
        kind = "video" if clip is not None else "image"
        number = (state.get("videos" if clip is not None else "pictures") or {}).get(record) or 0
        if record in objects:
            # An object's comes again with its name, read from its folder as it is now.
            continue
        named = str(names.get(record) or "").startswith("@") and (kind, number) in said
        if named and (kind, number) not in says:
            continue
        found.append(SimpleNamespace(kind=kind, number=number, record=record, video=clip))
    return found


def _branched(store, envelope, index: int, edit: _Edit | None = None):
    import mc_llm_conversation_service as service

    committed = service._branch_from(store, envelope.conversation,
                                     envelope.expected_revision, index,
                                     envelope.operation_id, envelope.issued_at,
                                     envelope.digest(),
                                     edit=edit.fill if edit is not None else None)
    made = committed.conversation
    service.publish(service.THREAD_CREATED, _key_of(made), revision=committed.revision,
                    branched_from=envelope.conversation.thread_id)
    return made, committed.revision


def _key_of(conversation) -> Key:
    return Key(character=conversation.character, thread_id=conversation.identifier)


def _capture(envelope, key: Key, target_index: int, target_kind: str, target_version: int,
             accepted_revision, history, prefix: str, persisted: bool,
             opening: str = "", instruction=None, result_revision: int = 0) -> dict:
    """Freeze everything the request is built from, and build it. Once.

    Built here rather than on the executor thread so that a refusal the builder
    can raise -- a character that will not load, a vision requirement with no
    projector -- is a refusal the caller sees, not a reply that fails a second
    later with nobody watching.
    """
    from prompt_master.chat.characters import DEFAULT_TEMPERATURE, DEFAULT_TOP_P
    from prompt_master.chat.prompt import build, needs_vision
    from prompt_master.core.models import RANDOM_SEED, draw_seed

    import mc_llm_conversation_service as service
    import mc_llm_sessions as sessions

    character = _character(key.character)
    persona = _persona()
    settings = envelope.payload.get("settings") or {}
    # The thread's own generation settings (mc_llm_generation), under what a
    # request names for itself: kept with the thread, so every view's reply in
    # it -- the tab's, the panel's -- is made from them. What it did not choose
    # is the package's default, never the four in the character's file
    # (2026-11-09: "It should be default until I override for a thread").
    # In force since 2026-12-05: its own, else the user's defaults for the model
    # it runs on, at its thinking, else the model's recommended values.
    state = _thread_state(key)
    chosen = state.values if state is not None else _generation_of(key)
    # The thread's thinking (Qwen4 only), and the reasoning its past replies are
    # sent back with while it keeps earlier thinking (mc_llm_thinking).
    thinking, reasoning = _thinking_for(state, key, envelope.conversation)

    tokens = _reply_tokens(chosen, settings)
    # A new seed each reply unless the thread chose one. A request's -1 says
    # nothing and leaves the thread's choice in force, as it always did.
    resolved = _whole(chosen.get("seed"), RANDOM_SEED)
    if resolved == RANDOM_SEED:
        resolved = draw_seed()
    asked = _whole(settings.get("seed"), RANDOM_SEED)

    every = _every_picture(key)
    context_size = _context_of(key)
    # The thread's emotion steers one of two ways (mc_llm_emotions): at the end
    # of its system prompt, for every request in it -- Continue too -- so the
    # front of the prompt, and llama-server's cache of it, stays the same from
    # one message to the next; or as the start of a new reply, Oobabooga's way.
    emotion = _emotion_of(key)
    steer = _emotion_mode()
    # A message naming one of your macros, or sent from Conversation+'s room, makes
    # its thread Conversation+ before its system prompt is built (mc_plus.adopt).
    _plus_adopt(envelope, key, history)
    # Read again now that the thread may be Conversation+: there no earlier
    # picture goes again, whatever its choice (_picture_mode).
    every = _every_picture(key)
    # The window the thread keeps (mc_llm_window), counted in the model's own
    # tokens: it starts where it started last time, so the prompt begins the
    # way the cached one did, and moves only when it no longer fits.
    #
    # Conversation+ (mc_plus): the guides of the macros your message names go
    # with it for this request alone; a message naming only fixed-prompt macros
    # is answered without the model. Read before the window, which makes room for them.
    plus = _plus_plan(key, history, target_kind)
    window, extra, _ = _windowed(key, list(history), character, persona, reply_limit=tokens,
                                 every=every, emotion=emotion, steer=steer,
                                 instruction=instruction, reasoning=reasoning,
                                 carried=(plus["guides"],))
    wire = build(character, persona, _sent(history, window, every, key),
                 context_size=context_size, reply_tokens=tokens, instruction=instruction,
                 every_picture=every, system_extra=extra, trim=False)
    wire = _with_thinking(_video_wire(wire), reasoning)
    _note_pictures(history, window, every, wire)
    if plus["guides"]:
        import mc_plus

        wire = mc_plus.with_guides(wire, plus["guides"])
    # Read from the thread the command names: a Regenerate that lands in a
    # branch spends the start written where it was pressed.
    start = _start_for(envelope.conversation, target_kind, wire)
    fresh = _fresh_reply(target_kind, wire)
    line = _emotion_opening(emotion) if steer == _PREFILL and fresh else ""
    prefill = line + start
    if prefill:
        # The start of the character's turn: llama-server carries on from it
        # and sends it back at the front of the reply, where it is taken off
        # (mc_llm_sessions). The emotion's line and the empty line after it are
        # never in the reply; a start of yours is put back as its first words
        # (``opening``).
        wire.append({"role": "assistant", "content": prefill})
    request = sessions.ChatRequest(
        messages=wire,
        conversation=service.conversation_name(key),
        # Learn's conversation is never written to disk (mc_plus_learn), and runs the
        # model on a start of its own at its own context.
        saved=not _learn(key),
        context=_learn_context(key) if _learn(key) else 0,
        prefilled=bool(prefill),
        start_with=start,
        needs_vision=needs_vision(wire),
        needs_video=_carries_video(wire),
        temperature=_fraction(settings.get("temperature"), chosen.get("temperature"),
                              DEFAULT_TEMPERATURE),
        top_p=_fraction(settings.get("top_p"), chosen.get("top_p"), DEFAULT_TOP_P),
        max_tokens=_reply_budget(tokens, thinking, context_size),
        answer=tokens, answer_room=int(getattr(window, "reserve", 0) or 0),
        seed=asked if asked != RANDOM_SEED else resolved,
        sampling=_sampling_of(chosen, settings, state),
        thinking=thinking,
        # The thread's injected words, as the odds of its tokens
        # (mc_llm_injection): never part of the prompt.
        injection=_injection_odds(key),
    )
    if (request.needs_vision or request.needs_video) and not _sees():
        raise service.Refused(service.VISION_UNAVAILABLE,
                              "The model running has no vision projector, so the attached "
                              "image cannot be sent to it.")
    return {"key": key, "target_index": target_index, "target_kind": target_kind,
            "target_version": target_version, "accepted_revision": accepted_revision,
            "opening": opening or start, "start_with": start, "prefilled": bool(prefill),
            "request": request, "character": character,
            "persona": persona, "persisted": persisted, "prefix": prefix,
            "result_revision": result_revision,
            # What the cache update after a reply started from your words
            # rebuilds the conversation from: the same history, window,
            # pictures and system prompt.
            "emotion": emotion, "emotion_mode": steer, "history": list(history), "every_picture": every,
            "context_size": context_size, "reply_tokens": tokens,
            "thinking": thinking, "reasoning": reasoning, "plus": plus,
            # What a message that waited in line for the last reply's notes is built
            # again from, with them (:func:`_rebuild`).
            "instruction": instruction}


def _plus_plan(key: Key, history, target_kind: str) -> dict:
    """What a Conversation+ thread does with this request (:func:`mc_plus.decide`);
    for any other thread, nothing."""
    try:
        import mc_plus

        found = mc_plus.decide(key, list(history), target_kind)
    except Exception:
        logger.warning("Model Chain: Conversation+ could not read this message's macros; it "
                       "is answered as an ordinary message", exc_info=True)
        found = {"plus": False}
    found.setdefault("guides", "")
    found.setdefault("canned", None)
    found.setdefault("named", [])
    if target_kind == IN_PLACE:
        # A continuation carries on a reply already written: nothing is answered
        # without the model.
        found["canned"] = None
    return found


def plus_request(key: Key, instruction, max_tokens: int, *, upto: str = "", prefill=None,
                 draws=None, calling=(), before: bool = False):
    """The thread as it stands, and one more message of yours: what Conversation+'s
    refine pass asks (:mod:`mc_plus_jobs`) -- the final prompt for a macro the model
    chose, written with its guide. ``None`` for a thread with nothing in it.

    Built as the thread's own next prompt is, under the same window and system
    prompt, so llama-server reads only the question. Asked as a prefilled request
    is, which is what keeps its slot from being saved over the conversation's: the
    question is never part of the thread.

    A re-rolled prompt (2026-12-10: "I want for the exact same message to generate a
    brand new prompt ... with the same information that would have been used to
    generate the prompt in the first place, and then just a different seed") asks it
    of the thread as it was then: ``upto`` is the digest of the reply the call was
    made in (:func:`mc_plus.digest`), and the thread ends with that reply, the version
    of it that made the call showing -- or, with ``prefill``, before it, the reply's
    own words up to the call's prompt being the start of the answer, so the model
    writes the call's prompt again where it first wrote it. ``None`` when that reply
    is gone. Every one is asked with a seed of its own. ``draws``: the lines the
    message's wildcards are read with instead of those it drew (:func:`_sent`), which
    a re-rolled prompt draws again. ``instruction`` may be a message's parts, pictures
    and words, instead of words alone: the notes of what a reply's macros made
    (:mod:`mc_plus_made_notes`).

    ``before``: the thread ends before the reply ``upto`` names, at the message it
    answered: for a refine pass whose reply filled the context by itself.

    With ``prefill`` the request carries the guides the reply was written with
    (2026-12-20): those of the macros the message named, after it, and each chosen
    macro's before its first call in the reply's words (:func:`mc_plus.guided_prefill`;
    ``calling``: the macros of the calls written again)."""
    from prompt_master.chat.characters import DEFAULT_TEMPERATURE, DEFAULT_TOP_P
    from prompt_master.chat.prompt import build, needs_vision
    from prompt_master.core.models import draw_seed

    import mc_llm_conversation_service as service
    import mc_llm_sessions as sessions

    conversation, _ = store_module.read(service.chats(), key)
    if not conversation.messages:
        return None
    character = _character(key.character)
    persona = _persona()
    every = _every_picture(key)
    history = list(conversation.messages)
    if upto:
        history = _cut_at(history, upto)
        if not history:
            return None
        if prefill is not None or before:
            history = history[:-1]
            if not history:
                return None
    state = _thread_state(key)
    chosen = state.values if state is not None else _generation_of(key)
    tokens = _reply_tokens(chosen)
    thinking, reasoning = _thinking_for(state, key)
    # The question, or the reply's words up to the call and the guides they were
    # written with: read before the window, which makes room for them.
    guides = ""
    if prefill is not None:
        guides, prefill = _reply_guides(key, history, prefill, calling)
        carried = (guides, str(prefill))
    elif isinstance(instruction, (list, tuple)):
        carried = [str(part.get("text") or "") for part in instruction if isinstance(part, dict)]
    else:
        carried = (str(instruction or ""),)
    window, extra, _ = _windowed(key, history, character, persona, reply_limit=tokens,
                                 every=every, emotion=_emotion_of(key),
                                 steer=_emotion_mode(), reasoning=reasoning, persist=False,
                                 carried=carried)
    wire = _video_wire(build(character, persona, _sent(history, window, every, key, draws=draws),
                             context_size=_context_of(key), reply_tokens=tokens,
                             every_picture=every, system_extra=extra, trim=False))
    wire = _with_thinking(wire, reasoning)
    if prefill is not None:
        # The model's own words up to the call: it writes on from there, as it did,
        # without thinking first -- it is in the middle of its answer. With the guides
        # it wrote them with: the message's, and each chosen macro's.
        if guides:
            import mc_plus

            wire = mc_plus.with_guides(wire, guides)
        wire.append({"role": "assistant", "content": str(prefill)})
        thinking = {}
    elif isinstance(instruction, (list, tuple)):
        # Parts of a message -- pictures and words (mc_plus_made_notes).
        wire.append({"role": "user", "content": [dict(part) for part in instruction]})
    else:
        wire.append({"role": "user", "content": str(instruction or "")})
    return sessions.ChatRequest(
        messages=wire, needs_vision=needs_vision(wire), needs_video=_carries_video(wire),
        max_tokens=_reply_budget(int(max_tokens), thinking, _context_of(key)),
        answer=int(max_tokens),
        seed=draw_seed(),
        temperature=_fraction(chosen.get("temperature"), DEFAULT_TEMPERATURE),
        top_p=_fraction(chosen.get("top_p"), DEFAULT_TOP_P),
        sampling=_sampling_of(chosen, {}, state), thinking=thinking,
        conversation=service.conversation_name(key), prefilled=True)


def _reply_guides(key: Key, history, prefill, calling=()) -> tuple:
    """``(guides, prefill)`` for a re-roll that goes on from a reply's words: the guides of
    the macros its message named after the message, as its request had them
    (:func:`mc_plus.decide`), and each macro it chose's guide in its words
    (:func:`mc_plus.guided_prefill`). None, and the words as they were, when nothing can
    be read. Never raises."""
    guides = ""
    try:
        import mc_plus

        plus = mc_plus.decide(key, list(history), "")
        if not plus.get("plus"):
            return "", prefill
        guides = plus.get("guides") or ""
        prefill = mc_plus.guided_prefill(key, prefill, named=_guided(plus),
                                         history=list(history), bbox=bool(plus.get("bbox")),
                                         calling=calling)
    except Exception:
        logger.debug("Model Chain: a re-roll's guides could not be read", exc_info=True)
    return guides, prefill


def _guided(plus: dict) -> list:
    """The macros whose reference went with the message a reply answers
    (:func:`mc_plus.decide`): those it names, and those in use (:func:`mc_plus.in_use`)."""
    return list(plus.get("named") or ()) + list(plus.get("guided") or ())


def _cut_at(history, digest: str) -> list:
    """``history`` up to and with the reply that has a version of ``digest``
    (:func:`mc_plus.digest`), that version showing on a copy of it -- the thread as it
    was when the reply was written -- or ``[]`` when no reply has it."""
    import copy

    import mc_plus

    for index, message in enumerate(history):
        if getattr(message, "role", "") != "assistant":
            continue
        for at, version in enumerate(getattr(message, "versions", None) or ()):
            if mc_plus.digest(version) == digest:
                kept = copy.deepcopy(message)
                kept.show(at)
                return list(history[:index]) + [kept]
    return []


def _note_pictures(history, window, every: bool, wire) -> None:
    """One line in the log for a reply in a thread with pictures: how many of
    them went with it, under which choice, and where each of the others is --
    out of view (the pop-up's Stop showing), before the window's front, or not
    found in the attachments folder when the request was built.

    Counts only: never a picture's name, a file or a message's words. Without
    it, a reply saying it sees one picture could not be told from a reply that
    was sent one (2026-12-07: "the model says it only sees the last image
    still"). A thread with no picture adds no line.
    """
    import mc_llm_media
    import mc_llm_window

    history = list(history)
    pictured = [index for index, message in enumerate(history)
                if mc_llm_window.pictured(message) and not mc_llm_media.is_video(message)]
    videos = [index for index, message in enumerate(history) if mc_llm_media.is_video(message)]
    if not pictured and not videos:
        return
    front = max(int(getattr(window, "front", 0) or 0), 0)
    sight = max(int(getattr(window, "sight", 0) or 0), 0)
    # Pictures, not messages: a message of several goes with every one of them.
    each = {index: 1 + len(getattr(history[index], "more_images", None) or ())
            for index in pictured}
    meant = [index for index in mc_llm_window.stills(history, every, sight)
             if index >= front and index in pictured]
    meant_count = sum(each[index] for index in meant)
    # A video's frames sent as pictures (mc_llm_video.frame_parts) are the video's,
    # not pictures of the thread's.
    framed = _frames_in(wire)
    sent = sum(1 for message in wire if isinstance(message.get("content"), list)
               for part in message["content"]
               if isinstance(part, dict) and part.get("type") == "image_url") - framed
    shown = sum(1 for message in wire if isinstance(message.get("content"), list)
                for part in message["content"]
                if isinstance(part, dict) and part.get("type") == "input_video")
    going = mc_llm_media.carried(history)
    hidden = sum(each[index] for index in pictured if index < sight)
    behind = sum(each[index] for index in pictured if sight <= index < front)
    # A video goes with its own message alone: a sheet sent in its place (a model
    # shown no pictures is sent none) is a picture in the wire, not one of the
    # thread's.
    sheets = 1 if going is not None and going >= front and not shown and not framed else 0
    carries = ("as its clip" if shown else f"as {framed} of its frames" if framed
               else "as its sheet")
    where = [f"{hidden} out of view" if hidden else "",
             f"{behind} before the window's front" if behind else "",
             f"{meant_count - (sent - sheets)} not found in the attachments folder"
             if sent - sheets < meant_count else "",
             f"the video your message carries {carries}"
             if going is not None and going >= front else "",
             f"{len(videos) - (1 if going is not None else 0)} earlier video"
             f"{'' if len(videos) - (1 if going is not None else 0) == 1 else 's'} as "
             "what was written down about them"
             if len(videos) - (1 if going is not None else 0) > 0 else ""]
    total = sum(each.values())
    logger.info("Model Chain: LLM conversation reply — %d of the thread's %d picture%s sent "
                "(%s)%s", sent - sheets, total, "" if total == 1 else "s",
                "every one" if every else "the last one",
                "".join(f"; {part}" for part in where if part))


def _window_extra(window, emotion_note: str, injection_note: str = "",
                  plus_note: str = "") -> str:
    """What the thread adds to its character's system prompt: its summary, the
    macros it may call when it is a Conversation+ thread (:mod:`mc_plus`), its
    injected words when it tells the model them (:mod:`mc_llm_injection`), then
    its emotion -- the emotion last, being the one said about now. Every prompt
    the thread builds ends the same way, so its front is the same from one
    message to the next."""
    import mc_llm_window

    parts = [mc_llm_window.summary_block(window), plus_note, injection_note, emotion_note]
    return "\n\n".join(part for part in parts if part)


def _learn(key) -> bool:
    """Whether ``key`` is a character's Learn conversation (:mod:`mc_plus_learn`)."""
    try:
        import mc_plus_learn

        return mc_plus_learn.is_learn(key)
    except Exception:
        return False


def _plus_note(key: Key) -> str:
    """The list of macros a Conversation+ thread's system prompt ends with, or ``""``;
    for Learn's conversation, what it is for, the detailed guide and the user's macros
    (:func:`mc_plus_learn.note`)."""
    if _learn(key):
        try:
            import mc_plus_learn

            return mc_plus_learn.note(key)
        except Exception:
            logger.warning("Model Chain: Conversation+ — Learn's guide could not be put in its "
                           "conversation", exc_info=True)
            return ""
    try:
        import mc_plus

        note = mc_plus.plus_note(key)
    except Exception:
        logger.debug("Model Chain: could not read whether this is a Conversation+ thread",
                     exc_info=True)
        return ""
    with _settle_lock:
        # Kept for every thread, the empty note too: a thread turned on or off is read
        # again as one whose BBox changed is.
        _notes_read[_ident(key)] = _digest(note)
        if note:
            _latest_plus["key"] = key
    return note


SETTLE_SECONDS = 4.0
"""How long after the last change of the macros, or of a thread's Conversation+ switch,
its conversation is read again: a few changes in a row -- a macro saved, two deleted --
are one reading, not one each."""
MACROS_CHANGED = "the macros changed"
_settle_lock = threading.Lock()
_notes_read: dict = {}
"""Each Conversation+ thread's note -- its rules and its list of macros, a note each --
as its last request was built with it in this process: what llama-server's cache of it
begins with. BBox is not in it (2026-12-22): its rules go with the message."""
_latest_plus = {"key": None}
_settling: dict = {}


def _ident(key: Key) -> tuple:
    return (key.character, key.thread_id)


def _digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def system_changed(key: Key | None = None, why: str = "") -> bool:
    """A Conversation+ thread's system prompt may have changed: its Conversation+ switch
    (``key``) or the user's macros, which every Conversation+ thread lists, a note each
    (no ``key``: the one last sent a request). Since 2026-12-22 a change of a macro's
    guide, settings or sizes leaves its note as it was, and BBox is no part of it, so
    neither reads anything again. Once nothing has changed for :data:`SETTLE_SECONDS`, the
    thread is read again in the background (:func:`rewarm`) if its note is not the one
    its cache was read with, so the next message reads only itself (2026-12-18, from
    the user's logs: a macro saved and two deleted cost the next reply 28.8 s reading
    25,676 tokens from nothing, and BBox turned on 41.2 s reading 36,237; "Fix
    rereads"). A thread no request was built for in this process has no cache to keep,
    and with no server running there is none either. Never raises; True when a reading
    is set to follow."""
    try:
        with _settle_lock:
            key = key if key is not None else _latest_plus["key"]
            if key is None or _ident(key) not in _notes_read:
                return False
        import mc_llm_cache_update

        if not mc_llm_cache_update.warm():
            return False
        with _settle_lock:
            waiting = _settling.pop(_ident(key), None)
            if waiting is not None:
                waiting.cancel()
            timer = threading.Timer(SETTLE_SECONDS, _settled, args=(key, why))
            timer.daemon = True
            _settling[_ident(key)] = timer
        timer.start()
        return True
    except Exception:
        logger.debug("Model Chain: could not follow a change of a thread's system prompt",
                     exc_info=True)
        return False


def _settled(key: Key, why: str) -> None:
    """The changes have settled: read the thread again if its note is new."""
    try:
        with _settle_lock:
            if _settling.get(_ident(key)) is threading.current_thread():
                _settling.pop(_ident(key), None)
            read = _notes_read.get(_ident(key))
        import mc_plus

        now = mc_plus.plus_note(key)
        if read is None or _digest(now) == read:
            return
        if rewarm(key):
            logger.info("Model Chain: Conversation+ — %s, so a thread's system prompt "
                        "changed; it is read again in the background so the next message "
                        "reads only itself", why or "its note changed")
    except Exception:
        logger.debug("Model Chain: could not read a thread again after its system prompt "
                     "changed", exc_info=True)


def forget_notes() -> None:
    """Forget every note read and every reading waiting to follow (a test, a reload)."""
    with _settle_lock:
        for timer in _settling.values():
            timer.cancel()
        _settling.clear()
        _notes_read.clear()
        _latest_plus["key"] = None


def _injection_note(key: Key) -> str:
    """The note of injected words this thread's system prompt carries, or ``""``."""
    try:
        import mc_llm_injection

        return mc_llm_injection.note_for(key.character, key.thread_id)
    except Exception:
        logger.debug("Model Chain: could not read this thread's injected words", exc_info=True)
        return ""


def _injection_odds(key: Key) -> tuple:
    """The injected words this thread's replies weigh the odds with, or ``()``."""
    try:
        import mc_llm_injection

        return mc_llm_injection.odds_for(key.character, key.thread_id)
    except Exception:
        logger.debug("Model Chain: could not read this thread's injected words", exc_info=True)
        return ()


def _windowed(key: Key, history, character, persona, *, reply_limit: int, every: bool,
              emotion: str, steer: str, instruction=None, persist: bool = True,
              ahead: bool = False, counter=None, reasoning: dict | None = None,
              spent: bool | None = None, carried=()):
    """``(plan, system_extra, counter)``: where this thread's window starts for
    ``history``, and the summary and emotion its system prompt ends with.

    The window is kept (:mod:`mc_llm_window`) and moved only when it no longer
    fits, counted in the model's own tokens when a server is running
    (:mod:`mc_llm_tokens`); a move is kept unless ``persist`` is off. ``ahead``
    keeps room for the next message of yours -- the check after a reply.
    ``spent``: your last message's video counted as what was written down about it
    (:func:`_sent`); by default so when looking ahead after a reply. ``carried``: the
    texts that go with the message being answered for this request alone, besides its own
    words -- a Conversation+ message's guides -- or, ``ahead``, those the next is expected
    to bring (:func:`_next_carries`).
    """
    from prompt_master.chat.prompt import system_message

    import mc_llm_tokens
    import mc_llm_window

    kept = mc_llm_window.for_thread(key.character, key.thread_id)
    counter = counter or mc_llm_tokens.for_server(kept.ratio)
    # Looking ahead after a reply, the next message is sent with what was written
    # down about the video the reply watched (mc_llm_media).
    if spent is None:
        spent = bool(ahead) and _ends_on_reply(history)
    history = _as_sent(key, history, spent=spent)
    extra = _window_extra(kept, _emotion_note(emotion, character, persona, steer),
                          _injection_note(key), _plus_note(key))
    fixed = counter.message(system_message(character, persona, extra))
    if instruction:
        fixed += counter.message(instruction)
    planner = mc_llm_window.lookahead if ahead else mc_llm_window.plan
    # A thread that keeps earlier thinking sends each reply's reasoning with it,
    # so the window makes room for it (mc_llm_thinking).
    found = planner(_counted(history, reasoning), kept, counter, fixed, _context_of(key),
                    reply_limit, every,
                    carried=sum(counter.text(text) for text in carried or () if text))
    if found.moved and persist:
        mc_llm_window.set_front(key.character, key.thread_id, found.front)
        logger.info("Model Chain: this conversation's window now starts at message %d of %d "
                    "(%s tokens of %s, %s kept for the reply)%s", found.front + 1,
                    len(history), f"{found.total:,}", f"{found.context:,}",
                    f"{found.reserve:,}", "" if found.exact else ", estimated")
    if counter.exact:
        mc_llm_window.remember_ratio(key.character, key.thread_id,
                                     _measured_ratio(history[found.front:], counter))
    return found, extra, counter


def _measured_ratio(messages, counter) -> float:
    """Tokens a character over ``messages``, from counts already taken."""
    chars = sum(len(message.text or "") for message in messages)
    if chars < 200:
        return 0.0
    return sum(counter.text(message.text) for message in messages) / chars


def _fresh_reply(target_kind: str, wire) -> bool:
    """Whether this request makes a new reply after a message of yours: the only
    kind that may start from a line on the wire. Send, Regenerate and Send again
    make one; Continue carries on a reply already written (Oobabooga's rule too);
    and llama-server refuses two assistant messages at the end of a request,
    which a thread whose last message of yours was deleted would otherwise send."""
    if target_kind not in (APPEND, VERSION):
        return False
    return bool(wire) and isinstance(wire[-1], dict) and wire[-1].get("role") == "user"


def _start_for(key: Key, target_kind: str, wire) -> str:
    """The words this reply starts with (Start reply with), or ``""``.

    Only a fresh reply (:func:`_fresh_reply`). Read, not spent: a command
    refused after this is no reply, and the start stays for the next one
    (:func:`_spend_start`).
    """
    if not _fresh_reply(target_kind, wire):
        return ""
    try:
        import mc_llm_start_with

        return mc_llm_start_with.for_thread(key.character, key.thread_id)
    except Exception:
        logger.debug("Model Chain: could not read this thread's reply start", exc_info=True)
        return ""


def _spend_start(store, key: Key, start: str) -> None:
    """The reply that starts from ``start`` is under way: the thread has none now.
    The pages are told, so the button empties in both views."""
    import mc_llm_conversation_service as service
    import mc_llm_start_with

    if not mc_llm_start_with.spend(key.character, key.thread_id, start):
        return
    try:
        service.publish(service.CONVERSATION_CHANGED, key,
                        revision=store_module.token(store, key), kind_detail="start_with")
    except Exception:
        logger.debug("Model Chain: could not say a reply start was spent", exc_info=True)


def _emotion_opening(emotion: str) -> str:
    """The emotion as the start of a new reply: its line, then an empty line, so
    what follows -- the reply, or a start of yours -- begins on a line of its own
    (``mc_llm_emotions.opening``)."""
    import mc_llm_emotions

    return mc_llm_emotions.opening(emotion)


def _thread_state(key: Key):
    """The thread's generation settings in force (mc_llm_generation.InForce):
    its own, else the user's defaults for the model, else the model's
    recommended values. ``None`` when they cannot be read."""
    try:
        import mc_llm_generation

        return mc_llm_generation.thread_in_force(key.character, key.thread_id)
    except Exception:
        logger.debug("Model Chain: could not read this thread's generation settings",
                     exc_info=True)
        return None


def _thinking_for(state, *keys: Key) -> tuple[dict, dict]:
    """``(fields, reasoning)``: the thread's thinking fields for every request
    that stands for one of its replies (mc_llm_thinking) -- ``{}`` when it does
    not think -- and, while it thinks and keeps earlier thinking, the reasoning
    its past replies are sent back with, read from the conversations ``keys``
    name (a branch's and the thread it came from). Never raises."""
    try:
        import mc_llm_conversation_service as service
        import mc_llm_generation
        import mc_llm_thinking

        fields = mc_llm_generation.thinking_fields(state)
        if not fields or not state.values.get(mc_llm_generation.KEEP_KEY, True):
            return fields, {}
        found: dict = {}
        for key in keys:
            if key is None:
                continue
            try:
                conversation, _ = store_module.read(service.chats(), key)
            except Exception:
                continue
            for digest, reasoning in mc_llm_thinking.kept(conversation).items():
                found.setdefault(digest, reasoning)
        return fields, found
    except Exception:
        logger.debug("Model Chain: could not read this thread's thinking", exc_info=True)
        return {}, {}


def _with_thinking(wire, reasoning: dict):
    """``wire`` with its past replies' reasoning beside them, when there is any."""
    if not reasoning:
        return wire
    import mc_llm_thinking

    return mc_llm_thinking.with_reasoning(wire, reasoning)


def _reply_budget(tokens: int, fields: dict, context_size: int) -> int:
    """A request's ``max_tokens``: the reply's length, and for a reply that
    thinks its thinking's length before it -- llama-server counts the thinking
    in the same budget -- never more than the context."""
    budget = int(tokens or 0)
    if fields:
        budget += int(fields.get("reasoning_budget_tokens") or 0)
    if context_size and context_size > 0:
        budget = min(budget, int(context_size))
    return max(budget, 1)


class _Counted:
    """A past reply counted with the reasoning it is sent back with: what the
    window has to make room for while the thread keeps earlier thinking."""

    __slots__ = ("_message", "text")

    def __init__(self, message, text: str):
        self._message = message
        self.text = text

    def __getattr__(self, name):
        return getattr(self._message, name)


def _counted(history, reasoning: dict):
    """``history`` as the window counts it: a reply with kept reasoning counts
    its reasoning too."""
    if not reasoning:
        return history
    import mc_llm_thinking

    found = []
    for message in history:
        kept = reasoning.get(mc_llm_thinking.digest(message.text)) \
            if getattr(message, "role", "") == "assistant" else ""
        found.append(_Counted(message, f"{kept}\n{message.text}") if kept else message)
    return found


def _reply_tokens(chosen: dict, settings=None) -> int:
    """The reply's budget -- and so the prompt's window: what a request names,
    else what the thread chose, else the default where nothing names a length
    (mc_llm_generation.REPLY_DEFAULT, 8,192 since 2026-12-12). One answer for the
    reply and for the conversation read again after a change of emotion, so
    both trim the history to the same window."""
    import mc_llm_generation

    return _whole((settings or {}).get("reply_tokens"), chosen.get("reply_tokens"),
                  mc_llm_generation.REPLY_DEFAULT)


def _generation_of(key: Key) -> dict:
    """What the thread chose of its generation settings; ``{}`` when it cannot be read."""
    try:
        import mc_llm_generation

        return mc_llm_generation.for_thread(key.character, key.thread_id)
    except Exception:
        logger.debug("Model Chain: could not read this thread's generation settings",
                     exc_info=True)
        return {}


def _sampling_of(chosen: dict, settings: dict, state=None) -> dict:
    """The sampler fields beyond the four this request carries: what the thread
    chose, under what the request names for itself. With the thread's settings
    in force (``state``), every value llama-server would not use by itself --
    the thread's own, the user's defaults for the model, its card's
    recommendation (mc_llm_generation.server_defaults); anything else is left
    to llama-server and the model's profile, as it always was."""
    try:
        import mc_llm_generation

        against = None
        if state is not None:
            against = mc_llm_generation.server_defaults(model=state.model)
        found = mc_llm_generation.request_fields(chosen, against)
        found.update(mc_llm_generation.request_fields(settings))
        return found
    except Exception:
        logger.debug("Model Chain: could not read a request's sampler fields", exc_info=True)
        return {}


def _emotion_of(key: Key) -> str:
    """The thread's emotion, ``""`` for Off -- and Off when it cannot be read."""
    try:
        import mc_llm_emotions

        return mc_llm_emotions.for_thread(key.character, key.thread_id)
    except Exception:
        logger.debug("Model Chain: could not read this thread's emotion", exc_info=True)
        return ""


_SYSTEM, _PREFILL = "system", "prefill"
"""``mc_llm_emotions.SYSTEM`` and ``PREFILL``, spelt here for the hot path."""


def _emotion_mode() -> str:
    """How every thread's emotion steers now; the system prompt when it cannot be read."""
    try:
        import mc_llm_emotions

        return mc_llm_emotions.mode()
    except Exception:
        logger.debug("Model Chain: could not read how emotions steer", exc_info=True)
        return _SYSTEM


def _emotion_note(emotion: str, character, persona, steer: str = _SYSTEM) -> str:
    """What the system prompt ends with for ``emotion``: ``""`` for none, and for
    an emotion that steers as the start of the reply instead."""
    if not emotion or steer != _SYSTEM:
        return ""
    import mc_llm_emotions

    return mc_llm_emotions.system_note(emotion, character.name, persona.display)


def rewarm(key: Key, said: str = "", restore: bool = False) -> bool:
    """Read the thread's conversation again in the background, under the system
    prompt it has now: after its emotion or the way emotions steer changed, the
    front of every later prompt did, and the next message would otherwise read
    the whole conversation before its first word (mc_llm_cache_update). Only on
    a server that is running -- with none there is no cache to keep. ``said``:
    the pages' line while it reads (the update after a re-rolled prompt says so).
    ``restore``: after a re-roll, the conversation's slot is given back from what the
    re-roll held in RAM, and read again only when that cannot be done
    (:mod:`mc_llm_reroll_backup`). Never raises."""
    try:
        import mc_llm_cache_update

        if not mc_llm_cache_update.warm():
            return False
        # A Conversation+ thread's next message is read ahead up to its words -- the
        # notes in play it will carry -- once the conversation is (2026-12-19).
        ahead = {"ahead": lambda: _ahead_request(key)} if _plus_key(key) and not _learn(key) \
            else {}
        if restore:
            return mc_llm_cache_update.schedule(key, lambda: _thread_request(key), said=said,
                                                restore=True, **ahead)
        return mc_llm_cache_update.schedule(key, lambda: _thread_request(key), said=said,
                                            **ahead)
    except Exception:
        logger.debug("Model Chain: could not start the cache update", exc_info=True)
        return False


def _descriptions_revision() -> int:
    """What a context reading depends on of the video description library."""
    try:
        import mc_llm_video_descriptions

        return mc_llm_video_descriptions.revision()
    except Exception:
        return 0


def _thread_request(key: Key):
    """The thread as it stands, as its next prompt will begin: what the cache
    update after a change of emotion reads. ``None`` for a thread with nothing in
    it yet. Built when the update's turn comes, so a reply that was being
    written meanwhile is in it. A thread that ends on a reply begins its next
    prompt with your next message, so the video the reply watched is what the
    character wrote down about it (:func:`_describe`, :mod:`mc_llm_media`)."""
    from prompt_master.chat.characters import DEFAULT_TEMPERATURE, DEFAULT_TOP_P
    from prompt_master.chat.prompt import build, needs_vision

    import mc_llm_conversation_service as service
    import mc_llm_sessions as sessions

    conversation, _ = store_module.read(service.chats(), key)
    if not conversation.messages:
        return None
    character = _character(key.character)
    persona = _persona()
    every = _every_picture(key)
    history = list(conversation.messages)
    spent = _ends_on_reply(history)
    state = _thread_state(key)
    tokens = _reply_tokens(state.values if state is not None else _generation_of(key))
    # Its thinking as its next reply will carry it: a change of it is a new
    # front, as a change of emotion is (mc_llm_thinking).
    thinking, reasoning = _thinking_for(state, key)
    # The thread's window as the next prompt will have it (mc_llm_window): after
    # a move made for your next message, a trim, a summary or a change of emotion.
    window, extra, _ = _windowed(key, history, character, persona, reply_limit=tokens,
                                 every=every, emotion=_emotion_of(key),
                                 steer=_emotion_mode(), reasoning=reasoning, spent=spent)
    wire = _video_wire(build(character, persona, _sent(history, window, every, key, spent),
                             context_size=_context_of(key), reply_tokens=tokens,
                             every_picture=every, system_extra=extra, trim=False))
    return sessions.ChatRequest(
        messages=_with_thinking(wire, reasoning), needs_vision=needs_vision(wire),
        needs_video=_carries_video(wire),
        max_tokens=1, seed=0, temperature=DEFAULT_TEMPERATURE, top_p=DEFAULT_TOP_P,
        conversation=service.conversation_name(key), thinking=thinking,
        saved=not _learn(key))


NEXT_MARK = "MCNEXTMESSAGE7Q"
"""The words of the message :func:`_ahead_request` builds: where the next message's own
words will begin, found in the rendered prompt and cut off there. Nothing a person types."""


def _ahead_request(key: Key) -> dict | None:
    """The thread as its next message will be sent, up to that message's words -- every
    line in play it carries before them, the notes of your last attachments and of the
    last exchange -- for the read ahead of the next turn (:mod:`mc_llm_next_turn`):
    ``{"messages", "thinking", "mark"}``, the words being :data:`NEXT_MARK`; or None for a
    thread that does not end on a reply, whose next message would carry pictures, or
    that is not Conversation+'s. Built as :func:`_thread_request` builds, with a message
    of yours more, and nothing kept."""
    from prompt_master.chat.history import USER, Message
    from prompt_master.chat.prompt import build, needs_vision

    import mc_llm_conversation_service as service

    if not _plus_key(key) or _learn(key):
        return None
    conversation, _ = store_module.read(service.chats(), key)
    history = list(conversation.messages)
    # A new thread's first message begins with the system prompt -- the macros, the
    # notes on how to call them -- which is read ahead whole (2026-12-21: a first
    # message read 11,109 tokens of it after it was sent).
    first = not history
    if history and not _ends_on_reply(history):
        return None
    history.append(Message(role=USER, versions=[NEXT_MARK]))
    character = _character(key.character)
    persona = _persona()
    every = _every_picture(key)
    state = _thread_state(key)
    tokens = _reply_tokens(state.values if state is not None else _generation_of(key))
    thinking, reasoning = _thinking_for(state, key)
    window, extra, _ = _windowed(key, history, character, persona, reply_limit=tokens,
                                 every=every, emotion=_emotion_of(key),
                                 steer=_emotion_mode(), reasoning=reasoning, persist=False)
    wire = _video_wire(build(character, persona, _sent(history, window, every, key),
                             context_size=_context_of(key), reply_tokens=tokens,
                             every_picture=every, system_extra=extra, trim=False))
    if needs_vision(wire) or _carries_video(wire):
        return None
    if not first and not _carries_before(wire, NEXT_MARK):
        return None
    found = {"messages": _with_thinking(wire, reasoning), "thinking": thinking,
             "mark": NEXT_MARK}
    if first:
        found["first"] = True
    return found


def _carries_before(wire, mark: str) -> bool:
    """Whether the last message of ``wire`` carries anything before ``mark`` -- the notes
    in play: without them the cache update has read all there is to read ahead."""
    if not wire:
        return False
    content = wire[-1].get("content") if isinstance(wire[-1], dict) else None
    if isinstance(content, list):
        content = "".join(str(part.get("text") or "") for part in content
                          if isinstance(part, dict))
    text = str(content or "")
    return mark in text and bool(text[:text.index(mark)].strip())


def _run(operation: Operation, plan: dict) -> None:
    """:func:`_execute`, and then, for a question in Learn's conversation, its answer's
    end told to :mod:`mc_plus_learn` however it ended."""
    try:
        _execute(operation, plan)
    finally:
        _learn_answered(operation.key)


def _learn_asking(key: Key) -> None:
    """A question asked in ``key``: :func:`mc_plus_learn.asking`, which counts only
    Learn's."""
    try:
        import mc_plus_learn

        mc_plus_learn.asking(key)
    except Exception:
        logger.debug("Model Chain: could not tell Learn a question was asked", exc_info=True)


def _learn_answered(key: Key) -> None:
    """The answer to a question in ``key`` ended: :func:`mc_plus_learn.answered`, which
    counts only Learn's."""
    try:
        import mc_plus_learn

        mc_plus_learn.answered(key)
    except Exception:
        logger.warning("Model Chain: Conversation+ — could not tell Learn its answer ended",
                       exc_info=True)


def _execute(operation: Operation, plan: dict) -> None:
    """The reply, on a thread of its own. Never raises into anything.

    Everything below is the panel's old ``_stream`` loop with the yields taken
    out and the saving moved to the end. The event stream, the cancellation
    token, the speech turn and the cleaning are the same calls in the same
    order; what changed is who is holding them.
    """
    import mc_llm_conversation_service as service
    import mc_llm_sessions as sessions

    opening = operation.opening
    streamed = opening
    join_space = bool(opening) and not operation.fresh_opening and not opening[-1].isspace()
    last_checkpoint = 0.0
    failure = ""
    try:
        import mc_llm_next_turn

        # A message has begun: the thread's Ready no longer holds (mc_llm_next_turn).
        mc_llm_next_turn.taken(service.conversation_name(operation.key))
    except Exception:
        logger.debug("Model Chain: could not note that a message began", exc_info=True)

    turn = operation.turn

    if turn is not None and operation.fresh_opening:
        try:
            turn.add_text(opening)
        except Exception:
            logger.debug("Model Chain: could not queue speech", exc_info=True)

    canned = (plan.get("plus") or {}).get("canned")
    if canned:
        # Conversation+'s D: every macro the message names has a fixed prompt, so
        # the reply is its calls and the model is not asked.
        streamed = canned
        with _guard:
            operation.text = streamed
            operation.seq += 1
            _guard.notify_all()
        _publish(operation, service.REPLY_PATCH, text=streamed,
                 target_index=operation.target_index, phase=operation.phase)
        if turn is not None:
            try:
                turn.add_text(streamed)
            except Exception:
                logger.debug("Model Chain: could not queue speech", exc_info=True)
        _finish(operation, plan, streamed, COMPLETED)
        return

    _advance(operation, WAITING)
    # The last reply's notes are still being written: this message waits in line for
    # them, saying so, and its prompt is built again with them (:func:`_wait_ready`).
    if not _wait_ready(operation, plan):
        _finish(operation, plan, streamed, STOPPED)
        return
    _deep_vision(operation, plan)
    opening_text, opening_join = streamed, join_space
    try:
        for event in _reply_events(operation, plan):
            if event.kind == sessions.RESTART:
                # WanGP took the card in the middle of the reply: the language model
                # moved to Shared and writes the reply again from its start, the same
                # request with the same seed. What came before is no part of it.
                streamed, join_space = opening_text, opening_join
                with _guard:
                    operation.text = streamed
                    operation.reasoning = ""
                    operation.seq += 1
                    _guard.notify_all()
                _publish(operation, service.REPLY_PATCH, text=streamed,
                         target_index=operation.target_index, phase=operation.phase)
                _advance(operation, PREPARING, status=event.text)
                continue
            if event.kind == sessions.CHUNK:
                if operation.phase != GENERATING:
                    _advance(operation, GENERATING)
                if join_space and event.text and not event.text[0].isspace():
                    streamed += " "
                join_space = False
                streamed += event.text
                if turn is not None:
                    # Non-blocking, always: the most this does is run a
                    # segmenter over a few hundred characters and put the
                    # result on a queue. It must never call an engine here.
                    try:
                        turn.add_text(event.text)
                    except Exception:
                        logger.debug("Model Chain: could not queue speech", exc_info=True)
                with _guard:
                    operation.text = streamed
                    operation.seq += 1
                    _guard.notify_all()
                _publish(operation, service.REPLY_PATCH, text=streamed,
                         target_index=operation.target_index, phase=operation.phase)
                now = time.monotonic()
                if now - last_checkpoint >= CHECKPOINT_INTERVAL:
                    last_checkpoint = now
                    checkpoint(operation, streamed)
            elif event.kind == sessions.THINKING:
                # The reasoning before the answer: kept, shown folded, never
                # spoken or part of the reply's text (mc_llm_thinking).
                first_thought = not operation.reasoning
                with _guard:
                    operation.reasoning += event.text
                    operation.seq += 1
                    _guard.notify_all()
                if first_thought and operation.phase != GENERATING:
                    _advance(operation, PREPARING if operation.phase in (WAITING, ACCEPTED)
                             else operation.phase, status=THINKING_TEXT)
            elif event.kind == sessions.STATUS:
                # A reading's report carries how far it has got (mc_llm_reading).
                found = event.data.get("progress") if isinstance(event.data, dict) else None
                _advance(operation, PREPARING if operation.phase in (WAITING, ACCEPTED)
                         else operation.phase, status=event.text, progress=found)
            elif event.kind in (sessions.DONE, sessions.CANCELLED):
                if event.kind == sessions.DONE:
                    operation.finish = sessions.finish_of(event)
                    operation.filled = sessions.filled_of(event)
                whole = event.text if event.kind == sessions.DONE and not opening else streamed
                streamed = whole or streamed
                _finish(operation, plan, streamed,
                        STOPPED if event.kind == sessions.CANCELLED else COMPLETED)
                return
            elif event.kind == sessions.FAILED:
                failure = event.text
                _finish(operation, plan, streamed, FAILED, error=failure)
                return
    except Exception as exc:
        logger.warning("Model Chain: a reply failed", exc_info=True)
        _finish(operation, plan, streamed, FAILED, error=str(exc))
        return

    # The event stream ended without a terminal event, which is the other way a
    # reply finishes whole: everything that arrived, arrived.
    _finish(operation, plan, streamed, COMPLETED)


MAX_LOOKUPS = 4
"""The most lookups of a picture's notes one reply makes (:func:`_with_lookups`); a tag
after that is taken out of the reply and answered by nothing."""

LOOKING_UP_TEXT = "Reading its notes of {word}…"
"""The status while a reply's lookup of a picture's notes is put on its wire."""

CHOSEN_GUIDE_TEXT = "Reading how to prompt the macro it chose…"
"""The status while a chosen macro's guide is put on a reply's wire (:func:`_with_lookups`)."""


def _reply_events(operation: Operation, plan: dict):
    """The reply's events: ``mc_llm_sessions.conversation``'s, and in a Conversation+
    thread with its lookups of pictures' notes answered (:func:`_with_lookups`)."""
    import mc_llm_sessions as sessions

    request = operation.request
    if not (plan.get("plus") or {}).get("plus") or getattr(request, "context", 0):
        yield from sessions.conversation(request, operation.cancel)
        return
    yield from _with_lookups(operation, plan)


PAUSED_FOR_GUIDE = "the guide of the macro it chose goes on its wire, and it goes on"
PAUSED_FOR_NOTES = "the notes it looked up go on its wire, and it goes on"
"""What the console says of a part of a reply stopped at a chosen macro's call or a lookup
(``mc_llm_sessions.Cancellation.pause``): it was paused, not cancelled."""


class _Linked:
    """A stop of a reply's own, which the user's Stop also sets: what ends one part of a
    reply at a lookup without stopping the reply."""

    def __init__(self, parent):
        import mc_llm_sessions as sessions

        self.token = sessions.Cancellation()
        self._over = threading.Event()
        self._parent = parent
        threading.Thread(target=self._follow, name="model-chain-llm-lookup-stop",
                         daemon=True).start()

    def _follow(self) -> None:
        while not self._over.is_set():
            if self._parent.event.wait(0.2):
                # The user's Stop: a cancel, whatever this part was stopped for.
                self.token.paused = ""
                self.token.cancel()
                return

    def close(self) -> None:
        self._over.set()


def _continued(base, text: str, written: int):
    """``base``, the reply's request, ending on the reply so far -- ``text``, its
    lookups and the notes after each -- for the model to go on from, without thinking
    first: it is in the middle of its answer."""
    import dataclasses

    from prompt_master.core.models import draw_seed

    wire = [dict(message) for message in base.messages]
    head = ""
    if base.prefilled and wire and wire[-1].get("role") == "assistant":
        head = str(wire.pop().get("content") or "")
    wire.append({"role": "assistant", "content": head + text})
    return dataclasses.replace(base, messages=wire, prefilled=True, start_with="",
                               thinking={}, answer=0, seed=draw_seed(),
                               max_tokens=max(512, int(base.max_tokens) - written // 3))


class _EarlyCalls:
    """The calls of a Conversation+ reply started as the reply is written.

    2026-12-20, from the user's last reply of four pictures: each waited for the whole
    reply, then for a pass of the model before it, 20 s between pictures ("Build it").
    Each call the reply finishes -- closed, in order -- is made into its job at once and
    the Forge lane takes it while the model writes the next (:func:`mc_plus_jobs.start_early`),
    but only where the two do not share a card: the language model on another card than
    Forge's, on the Intel GPU or the processor (:func:`mc_llm_sessions.apart_from_images`).
    A call that cannot start so -- a WanGP macro, one waiting for Run under Ask first, one
    whose prompt is still to be written -- is passed over, made when the reply is saved,
    and the ones after it start all the same (2027-01-02: "the first image does not start
    until all ten image prompts are done being written": one layout that did not read held
    every call after it). One that takes an earlier call's picture ends it for the reply
    (:func:`mc_plus_jobs.not_early`), and the log says why. With
    ``@deepvision.layout`` before the reply, a tool call in it, or an opening that holds a
    call, nothing starts early. Any other deep look has said all it says by then (until
    2026-12-24 it held every picture back: 6 minutes 34 s on the user's 3090).

    The saved reply keeps the started jobs whose calls it reads the same, by their ids
    (:meth:`adopt`); any other is stopped (:meth:`drop`), as is every one of a reply that
    is not saved."""

    def __init__(self, operation: Operation, plan: dict):
        self.operation = operation
        self.plan = plan
        self.on = None
        """Decided at the reply's first finished call (:meth:`_allowed`)."""
        self.started = []
        """``(job_id, signature)`` of each call read, in the reply's order; the id is ``""``
        for one passed over."""
        self.halted = False
        self.context = None
        self.extra = None
        self.each = ()
        self.length = 0
        self.read = ""
        """The reply up to its last finished call when it was last read."""
        self.refused = None
        """The opening of the last call not started at its opening (:meth:`_opened`)."""
        self.wary = False
        """A call's words did not run as written: the next are read before anything of theirs
        is set up, so no lane is held for one that would be passed over too."""
        operation.early = self

    def _allowed(self) -> bool:
        import mc_llm_sessions as sessions

        plus = self.plan.get("plus") or {}
        if not plus.get("plus") or plus.get("compare"):
            return False
        if _looks_for_a_layout(self.operation):
            return self._waits("deep vision writes their layout")
        if "<macro" in str(getattr(self.operation, "opening", "") or "").lower():
            return self._waits("it goes on from a call already written")
        if not sessions.apart_from_images():
            return self._waits("the language model works on the card that draws them")
        return True

    def _waits(self, why: str) -> bool:
        """Say once why the rest of the reply's pictures start only when it is saved."""
        logger.info("Model Chain: Conversation+: the reply's pictures start once it is written: "
                    "%s", why)
        return False

    def saw(self, text) -> None:
        """Start each call ``text`` -- the reply so far, without its lookups -- has
        finished since the last time, while each can start. Never raises."""
        try:
            self._saw(str(text or ""))
        except Exception:
            self.halted = True
            logger.warning("Model Chain: a call could not be started as its reply was written",
                           exc_info=True)

    def _saw(self, text: str) -> None:
        import mc_plus

        if self.halted or self.on is False:
            return
        fresh = text[max(self.length - 1, 0):]
        self.length = len(text)
        # A call opens and ends in ">": a chunk without one opened or finished none.
        if ">" not in fresh:
            return
        found = mc_plus.calls(text)
        finished = 0
        for call in found:
            if call["form"] == "open":
                break
            finished += 1
        opened = found[finished] if finished < len(found) else None
        if not finished and opened is None:
            return
        if self.on is None:
            self.on = self._allowed()
            if not self.on:
                return
            self.extra = _object_macros(self.operation.key)
            self.each = _one_each(self.plan.get("plus") or {})
        if "<tool_call" in text.lower():
            # Written as a call where it stands when the reply is saved (mc_plus.settle):
            # the calls after it would no longer be where they were read.
            self.halted = True
            self._waits("it wrote a call as a tool call")
            return
        if finished:
            upto = text[:found[finished - 1]["span"][1]]
            if upto != self.read:
                self.read = upto
                # Each read as the saved reply will read it: written as asked, its settings
                # kept or refused by its macro, a call of several pictures one call each
                # where the message asks it (_one_each).
                _, settled, _ = mc_plus.settle(upto, extra=self.extra, each=self.each)
                for index, call in enumerate(settled):
                    signature = _call_signature(call)
                    if index < len(self.started):
                        job_id, had = self.started[index]
                        if had == signature:
                            continue
                        if job_id and had[1] is None and _opening(had) == _opening(signature) \
                                and self._fill(index, job_id, call, signature):
                            continue
                        # Written again otherwise (the reply was written again from a point),
                        # or its words would not run as written.
                        self.drop(index, "the reply wrote its call again otherwise")
                    if not self._start(index, call, signature):
                        why, holds = self._not_early(index, call)
                        if holds:
                            self.halted = True
                            self._waits(why)
                            return
                        self.started.append(("", signature))
                        self.wary = True
                        logger.info("Model Chain: Conversation+: call %d of the reply starts once "
                                    "it is written: %s", index + 1, why)
        if opened is not None:
            self._opened(text, opened)

    def _opened(self, text: str, call: dict) -> None:
        """A call whose opening is written and whose words are not: started now, held by
        its lane for its words (2026-12-21, the user's #2), where it would run as written
        once they are there -- read as the saved reply will read it, its opening and a
        stand-in for the words."""
        import mc_plus

        if self.wary:
            return
        tag = mc_plus.TAG.match(text, call["span"][0])
        if tag is None or tag.group("closing"):
            return
        probe = text[:tag.end()] + OPENING_STAND_IN + "</macro>"
        _, settled, _ = mc_plus.settle(probe, extra=self.extra, each=self.each)
        index = len(settled) - 1
        if index < 0 or str(settled[-1].get("prompt") or "").strip() != OPENING_STAND_IN:
            return
        signature = _call_signature(settled[-1])
        waiting = (signature[0], None) + signature[2:]
        if index < len(self.started):
            if self.started[index][1] == waiting:
                return
            self.drop(index, "the reply wrote its call again otherwise")
        if index != len(self.started) or waiting == self.refused:
            return
        if not self._start(index, settled[-1], waiting, awaiting=True):
            # Started when it is written, if it runs as written then.
            self.refused = waiting

    def _start(self, index: int, call: dict, signature: tuple, awaiting: bool = False) -> bool:
        import mc_plus_jobs

        job_id = mc_plus_jobs.new_id()
        ids = self._ids(index) + [job_id]
        if not mc_plus_jobs.start_early(self.operation.key, call, job_id, index + 1, ids,
                                        awaiting=awaiting, reply=self.operation.operation_id,
                                        at=self.operation.target_index,
                                        **self._context()):
            return False
        self.started.append((job_id, signature))
        return True

    def _ids(self, at: int) -> list:
        """The ids of the calls started before the ``at``-th."""
        return [started for started, _ in self.started[:at] if started]

    def _not_early(self, index: int, call: dict) -> tuple:
        """Why a call was not started, and whether the ones after it wait with it."""
        import mc_plus_jobs

        job_id = mc_plus_jobs.new_id()
        return mc_plus_jobs.not_early(self.operation.key, call, job_id, index + 1,
                                      self._ids(index) + [job_id], **self._context())

    def _fill(self, index: int, job_id: str, call: dict, signature: tuple) -> bool:
        import mc_plus_jobs

        ids = self._ids(index + 1)
        if not mc_plus_jobs.fill_early(job_id, self.operation.key, call, index + 1, ids,
                                       **self._context()):
            return False
        self.started[index] = (job_id, signature)
        return True

    def _context(self) -> dict:
        if self.context is None:
            self.context = _jobs_context(self.operation, self.plan)
        return {name: value for name, value in self.context.items() if name != "runs"}

    def awaiting(self) -> list:
        """The ids of the calls started at their opening whose words are not written."""
        return [job_id for job_id, signature in self.started if signature[1] is None]

    def drop_awaiting(self, why: str) -> None:
        """Stop the call started at its opening whose words are not written, if any: the
        reply stops being written for now, and its lane is not to be held. Never raises."""
        for index, (job_id, signature) in enumerate(self.started):
            if signature[1] is None:
                self.drop(index, why)
                self.read = ""
                return

    def adopt(self, calls: list, ids: list) -> list:
        """``ids``, the saved reply's calls' ids, with each started call's own where the
        reply reads that call the same, in order; the others started are stopped."""
        ids = list(ids)
        kept = 0
        at = len(self.started)
        for index, (job_id, signature) in enumerate(self.started):
            if not job_id:
                continue
            if index >= len(calls) or _call_signature(calls[index]) != signature:
                at = index
                break
            ids[index] = job_id
            kept += 1
        self.drop(at, "the saved reply reads its calls otherwise")
        if kept:
            logger.info("Model Chain: Conversation+: %d of the reply's %d call(s) were started "
                        "as it was written", kept, len(calls))
        return ids

    def drop(self, at: int = 0, why: str = "the reply was not saved") -> None:
        """Stop the calls started from the ``at``-th on. Never raises."""
        dropped = [job_id for job_id, _ in self.started[at:] if job_id]
        del self.started[at:]
        if not dropped:
            return
        try:
            import mc_plus_jobs

            mc_plus_jobs.drop_early(dropped, why)
        except Exception:
            logger.debug("Model Chain: calls started early could not be stopped", exc_info=True)


OPENING_STAND_IN = "\u2026"
"""The words a call whose opening alone is written is read with (:meth:`_EarlyCalls._opened`)."""


def _opening(signature: tuple) -> tuple:
    """A call's signature without its words: what its opening says."""
    return (signature[0],) + tuple(signature[2:])


def _call_signature(call: dict) -> tuple:
    """What a reply's call runs, as :func:`mc_plus.settle` keeps it: the same for a call
    started as the reply was written and the call the saved reply reads, or another."""
    def pairs(values):
        return tuple(sorted((str(name), str(value)) for name, value in (values or {}).items()))

    return (str(call.get("name") or ""), str(call.get("prompt") or "").strip(),
            pairs(call.get("inputs")), bool(call.get("fixed")), pairs(call.get("settings")),
            pairs(call.get("refused")))


def _drop_early(operation: Operation, why: str) -> None:
    early = getattr(operation, "early", None)
    if early is not None:
        early.drop(0, why)


def _with_lookups(operation: Operation, plan: dict):
    """A Conversation+ reply's events, with each ``<notes of="@image.N"/>`` it writes
    answered (2026-12-19: "notes before that need to be pulled in by reference"): the
    reply is stopped at the tag, the picture's notes are put after it on its wire
    (:func:`mc_llm_picture_notes.looked_up`), and the model goes on from there, at most
    :data:`MAX_LOOKUPS` times. The page is given the reply without its lookups, the start
    of one held back until it is one or is not (:func:`mc_llm_picture_notes.shown_so_far`),
    so what the reply shows, speaks and keeps never has them; the notes are on the wire
    alone. Every other event goes on as it came.

    A call of a macro the reply chose, whose guide no message brought, is stopped the same
    way the moment its name is written (2026-12-20: "If the model chooses the macro, i want
    it to use the how to prompt from that macro as well"): its guide goes on the wire just
    before the call (:func:`mc_plus.chosen_guide`), and the model finishes the call from
    there, once a macro, at most :data:`mc_plus.CHOSEN_GUIDES_MOST` macros. The page is
    given a call's start once its name is known (:func:`mc_plus.opening_held`).

    Each call the reply finishes is offered to :class:`_EarlyCalls` as it is written, which
    starts its picture before the reply ends where it may."""
    import mc_llm_picture_notes as notes
    import mc_llm_sessions as sessions
    import mc_plus

    base = operation.request
    history = list(plan.get("history") or [])
    character = operation.key.character
    plus = plan.get("plus") or {}
    guided = {str(name).lower() for name in _guided(plus)}
    """Macros whose guide is on the wire: those the message brought -- named, or in use --
    and those given."""
    bbox = bool(plus.get("bbox"))
    early = _EarlyCalls(operation, plan)
    request = base
    done_raw = ""
    """What the model wrote before this part, its lookups included."""
    done_wire = ""
    """The same with the notes each lookup put after it, and the guide put before each
    chosen call: the next part's prefill."""
    shown = ""
    looked = 0
    given = 0
    went_on = 0
    """Parts begun again from the reply's words after it was held (hold_others)."""
    resumed = False

    def page_text(text):
        return mc_plus.opening_held(mc_plus.guides_held(notes.shown_so_far(text)))

    def next_opening(part, after):
        """The first call opened in ``part`` from ``after`` on whose macro has no guide
        on the wire yet, with its guide: ``(match, guide, name)``, or None. A name that
        is no macro, or one with a fixed prompt, is not asked about again."""
        if given >= mc_plus.CHOSEN_GUIDES_MOST or plus.get("compare"):
            return None
        for match in mc_plus.OPENING.finditer(part, after):
            name = mc_plus.opening_name(match).lstrip("@").lower()
            if not name or name in guided or mc_plus.in_guide(part, match.start()):
                continue
            try:
                guide = mc_plus.chosen_guide(operation.key, name, history, bbox=bbox)
            except Exception:
                logger.debug("Model Chain: a chosen macro's guide could not be read",
                             exc_info=True)
                guide = ""
            if guide:
                return match, guide, name
            guided.add(name)
        return None

    while True:
        if getattr(operation, "held", False):
            # Another conversation's message goes first (hold_others): this reply
            # waits, off the card, until its thread is opened.
            if not _wait_while_held(operation):
                return
        link = _Linked(operation.cancel)
        operation.link = link
        part = ""
        scanned = 0
        found = None
        opened = None
        ended = None
        held = False
        # Read to its end, never left: the stream holds the card until it ends
        # (``mc_llm_sessions._Gpu``), and the next part asks for it.
        stream = sessions.conversation(request, link.token)
        try:
            for event in stream:
                if not held and getattr(operation, "held", False):
                    held = True
                    link.token.pause(PAUSED_FOR_OTHER)
                stopped = found is not None or opened is not None or held
                if ended is not None or event.kind == sessions.THINKING and stopped:
                    continue
                if event.kind == sessions.RESTART:
                    # The part is written again from its start, and the page's text from
                    # the reply's opening (_execute): what came before it is given again.
                    # A call started early that is written otherwise this time is stopped
                    # as the new one is read (_EarlyCalls.saw), or when the reply is saved.
                    part, found, opened, scanned = "", None, None, 0
                    yield event
                    shown = page_text(done_raw)
                    if shown:
                        yield sessions.Event(sessions.CHUNK, shown)
                    continue
                if event.kind == sessions.CHUNK:
                    if stopped:
                        continue
                    if resumed:
                        # The part after a lookup or a guide: its status was theirs.
                        resumed = False
                        _advance(operation, GENERATING)
                    part += event.text
                    match = notes.LOOKUP.search(part) if looked < MAX_LOOKUPS else None
                    chosen = next_opening(part, scanned)
                    # Up to where a call's name could still be cut short: the rest is
                    # read again with the next chunk.
                    scanned = max(scanned, len(mc_plus.opening_held(part)))
                    if chosen is not None and (match is None or chosen[0].start() < match.start()):
                        # What came after the call's name was written without its guide.
                        opened = chosen
                        part = part[:chosen[0].end()]
                        link.token.pause(PAUSED_FOR_GUIDE)
                    elif match is not None:
                        # What came after the tag was written without its notes.
                        part = part[:match.end()]
                        found = match.group(1)
                        link.token.pause(PAUSED_FOR_NOTES)
                    now = page_text(done_raw + part)
                    if now.startswith(shown) and len(now) > len(shown):
                        yield sessions.Event(sessions.CHUNK, now[len(shown):])
                        shown = now
                    early.saw(mc_plus.without_guides(notes.without_lookups(done_raw + part)))
                    continue
                if event.kind in (sessions.DONE, sessions.CANCELLED, sessions.FAILED):
                    ended = event
                    continue
                if not stopped:
                    yield event
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
            link.close()
            operation.link = None
        going_on = not operation.cancel.is_set() and (ended is None or ended.kind != sessions.FAILED)
        if held and found is None and opened is None and going_on:
            # Stopped for another conversation's message: it goes on from its words when
            # its thread is opened again (the top of the loop waits for that).
            if part or done_raw:
                done_raw += part
                done_wire += part
                request = _continued(base, done_wire, len(done_raw))
                resumed = True
                went_on += 1
            continue
        if opened is not None and going_on:
            given += 1
            match, guide, name = opened
            guided.add(name)
            _advance(operation, GENERATING, status=CHOSEN_GUIDE_TEXT)
            logger.info("Model Chain: LLM conversation — the reply chose @%s; its guide went "
                        "on its wire before the call (%d this reply)",
                        mc_plus.logged(mc_plus.opening_name(match)), given)
            before, call = part[:match.start()], part[match.start():]
            done_raw += part
            done_wire += before + ("\n" if before and not before.endswith("\n") else "") \
                + guide + "\n\n" + call
            request = _continued(base, done_wire, len(done_raw))
            resumed = True
            continue
        if found is not None and going_on:
            looked += 1
            _advance(operation, GENERATING, status=LOOKING_UP_TEXT.format(word=found))
            try:
                answer = notes.looked_up(operation.key, history, found, character)
            except Exception:
                logger.warning("Model Chain: a reply's lookup of a picture's notes could not "
                               "be read", exc_info=True)
                answer = f"[Your notes of {found} could not be read.]"
            logger.info("Model Chain: LLM conversation — the reply looked up a picture's "
                        "notes (%d of at most %d)", looked, MAX_LOOKUPS)
            done_raw += part
            done_wire += part + "\n" + answer + "\n"
            request = _continued(base, done_wire, len(done_raw))
            resumed = True
            continue
        whole = mc_plus.without_guides(notes.without_lookups(done_raw + part))
        if whole.startswith(shown) and len(whole) > len(shown):
            yield sessions.Event(sessions.CHUNK, whole[len(shown):])
            shown = whole
        if ended is None:
            return
        if ended.kind == sessions.DONE:
            # After a lookup, a guide or a hold the reply is the parts the page was given, not
            # the last part's own text (_execute reads ``streamed`` for an empty one).
            text = ("" if looked or given or went_on
                    else mc_plus.without_guides(notes.without_lookups(ended.text)))
            yield sessions.Event(sessions.DONE, text, data=ended.data)
            return
        yield ended
        return


_counting = [0]
"""Replies of a count between their end and the next one's start (under ``_guard``)."""

COUNT_SEEDED = "count_left"
"""The payload key a count's next reply carries: how many more after it."""


def _count_left(envelope, plan: dict) -> int | None:
    """How many replies to your message are still to come after this one: Conversation+'s
    Count (2026-12-17: "tell the LLM how many times to auto retry its response. So if i
    tell it to make ten images with batch count 2, then i should get two replies, each
    with ten images"). A count's own reply carries it in its payload; a message you send,
    or send again, starts one at the thread's Count; anything else is no count's."""
    import mc_llm_conversation_service as service

    carried = (envelope.payload or {}).get(COUNT_SEEDED)
    if isinstance(carried, int) and not isinstance(carried, bool):
        return max(carried, 0)
    if envelope.action not in (service.SEND, service.RESEND_FROM_USER):
        return None
    if not (plan.get("plus") or {}).get("plus") or (plan.get("plus") or {}).get("compare"):
        return None
    try:
        import mc_plus

        count = int(mc_plus.state(plan["key"]).get("batch_count") or 1)
    except Exception:
        return None
    return count - 1 if count > 1 else None


COUNT_TRIES = 8
COUNT_RETRY_SECONDS = 0.5
"""How often, and how far apart, a count's next reply is begun again when the conversation
changed under it or was busy: a picture an earlier reply made writes its result line into
the conversation as soon as a reply is no longer being written, which is the moment the
next reply starts (2026-12-17: "even when I have replies set to a high number, I only see
up to 2 replies")."""


def _next_of_count(operation: Operation) -> bool:
    """Begin the count's next reply: your message answered again, as a new version of
    the reply beside this one, from the conversation as it stood at your message -- it
    never reads the replies before it -- with a seed of its own. Begun again, on the
    conversation as it is then, when it changed under it or was busy for a moment
    (:data:`COUNT_TRIES`). Never raises."""
    left = operation.count_left
    if not left:
        return False
    with _guard:
        if _ready_id(operation.key) in _held:
            # Its thread waits for another's message: begun when it is opened (resume).
            _held_counts[_ready_id(operation.key)] = operation
            logger.info("Model Chain: Conversation+'s Count waits until its thread is opened")
            return True
    import uuid

    import mc_llm_conversation_service as service

    refusal = ""
    for attempt in range(COUNT_TRIES):
        if attempt:
            time.sleep(COUNT_RETRY_SECONDS)
        try:
            conversation, raw = store_module.read(service.chats(), operation.key)
            envelope = service.Envelope(
                action=service.REGENERATE, operation_id=uuid.uuid4().hex,
                conversation=operation.key,
                expected_revision=store_module.token_of(conversation, raw), target_index=None,
                payload={COUNT_SEEDED: left - 1, "voice": False}, page_id=operation.page_id)
        except Exception:
            logger.debug("Model Chain: could not read the thread for a count's next reply",
                         exc_info=True)
            return False
        try:
            begin(envelope, operation.scope)
        except service.Refused as exc:
            refusal = getattr(exc, "message", None) or str(exc) or type(exc).__name__
            if getattr(exc, "code", "") in (service.STALE_REVISION, service.THREAD_BUSY):
                continue
            break
        except Exception as exc:
            refusal = getattr(exc, "message", None) or type(exc).__name__
            break
        logger.info("Model Chain: Conversation+'s Count: your message is answered again (%d more "
                    "after this one)%s", left - 1,
                    f", begun on try {attempt + 1}" if attempt else "")
        return True
    logger.info("Model Chain: a count's next reply was not begun: %s", refusal)
    return False


_latest = {"key": None}
"""The conversation a reply was last written in: what is read again into a server that
takes the whole card back from WanGP (:func:`regrow`)."""


def regrow() -> bool:
    """Read the last conversation into a server started for the whole card, now that
    WanGP has nothing left to do (mc_wangp, 2026-12-17: "for return to full, i want it
    immediate"). Never raises."""
    key = _latest.get("key")
    if key is None:
        return False
    try:
        import mc_llm_cache_update

        return mc_llm_cache_update.schedule(key, lambda: _thread_request(key),
                                            said=mc_llm_cache_update.REGROW, start=True)
    except Exception:
        logger.debug("Model Chain: could not read the conversation again", exc_info=True)
        return False


def _finish(operation: Operation, plan: dict, streamed: str, outcome: str,
            error: str = "") -> None:
    """Clean the reply, write it where it belongs, and tell everybody. Once."""
    from prompt_master.chat.prompt import clean_reply

    import mc_llm_conversation_service as service

    _latest["key"] = operation.key

    character, persona = plan["character"], plan["persona"]
    turn = operation.turn
    if operation.stop_requested and outcome == COMPLETED:
        # Stop reached the token after the model had already finished. The text
        # is real and is kept; what does not happen is the automatic speech,
        # because Stop was accepted for a nonterminal operation (7.7).
        outcome = STOPPED
    try:
        whole = clean_reply(streamed or "", character, persona)
    except Exception:
        logger.debug("Model Chain: could not clean a reply", exc_info=True)
        whole = streamed or ""
    operation.text = whole

    if outcome == COMPLETED and turn is not None:
        try:
            turn.complete(_spoken_tail(whole, "" if operation.fresh_opening
                                       else operation.opening))
        except Exception:
            logger.debug("Model Chain: could not finish the speech turn", exc_info=True)
    elif turn is not None:
        try:
            turn.cancel("stopped" if outcome == STOPPED else "failed")
        except Exception:
            logger.debug("Model Chain: could not cancel the speech turn", exc_info=True)

    if not whole.strip():
        # Nothing was generated. Nothing is written: the provisional reply was
        # never in the file, so "remove the provisional assistant and restore
        # the prior selected version" is simply the absence of a write.
        _drop_early(operation, "the reply was not saved")
        _release(operation)
        _advance(operation, outcome, error=error)
        _remember(operation, whole, outcome)
        return

    _advance(operation, SAVING)
    # A Conversation+ reply is saved with its calls as asked, and a call for a
    # macro your message named that it did not call (mc_plus.settle) -- or, when
    # the choice was the model's and it called nothing, the call it gives when
    # asked whether your message wanted something made (_plus_check).
    whole = _plus_calls(operation, plan, whole, outcome)
    operation.text = whole
    try:
        revision = _commit(operation, plan, whole)
    except store_module.StaleRevision as refusal:
        _drop_early(operation, "the reply was not saved")
        _keep(operation, whole, "result_conflict")
        _release(operation)
        operation.recovery = "result_conflict"
        _advance(operation, outcome, error="Your reply is ready, but the conversation "
                                           "changed.")
        _publish(operation, service.RESULT_CONFLICT, force=True, text=whole,
                 current_revision=getattr(refusal, "current", None))
        _remember(operation, whole, outcome)
        return
    except store_module.StoreRefusal as refusal:
        _drop_early(operation, "the reply was not saved")
        _keep(operation, whole, "save_failed")
        _release(operation)
        operation.recovery = "save_failed"
        _advance(operation, SAVE_FAILED, error=str(refusal))
        _remember(operation, whole, outcome)
        return

    operation.result_revision = revision
    # What @deepvision found is in the pictures' notes before any job of this reply
    # starts its refine pass, which reads them (docs/30-spatial.md §9).
    found = bool(getattr(operation, "deep_vision", None)) and _keep_findings(
        operation, whole, plan)
    _stamp_pending(operation, plan, whole)
    _plus_jobs(operation, plan)
    # What follows the reply -- the character writing down what it saw in the video
    # it watched and noting the pictures it saw, which is what it has of them from the
    # next message on -- runs once the reply is shown (2026-12-19: "It should always be
    # ready for me to hit the button"): registered here, before the end is announced,
    # so a page reading the conversation on it finds it going and a message sent at
    # once waits in line for it (:func:`_wait_ready`).
    ready = _getting_ready(operation, plan) if outcome == COMPLETED else None
    if ready is None:
        # Before the end is announced, so that a page reading the conversation on
        # it already finds the update running and keeps listening for its end.
        _update_cache_after(operation, plan, whole)
        if found:
            _read_ahead(operation.key)
        elif outcome == COMPLETED:
            _plus_read_ahead(operation, plan)
    _release(operation)
    counting = outcome == COMPLETED and bool(operation.count_left)
    if counting:
        # Counted before the reply ends, so nothing waiting for replies to end sees a
        # gap between this one and the next of its count.
        with _guard:
            _counting[0] += 1
    try:
        _advance(operation, outcome, error=error)
        _remember(operation, whole, outcome)
        service.publish(service.CONVERSATION_CHANGED, operation.key, revision=revision)
        _forget_checkpoint(operation)
        if ready is not None:
            threading.Thread(target=_follow_up, args=(operation, plan, whole, found, ready),
                             name=f"mc-conversation-ready-{operation.operation_id[:8]}",
                             daemon=True).start()
            ready.started = True
        if counting:
            _next_of_count(operation)
    finally:
        if ready is not None and not ready.started:
            # Nothing will follow: no message may wait in line for it.
            _ready_done(ready)
        if counting:
            with _guard:
                _counting[0] -= 1
                _guard.notify_all()


def _deep_vision(operation: Operation, plan: dict) -> None:
    """``@deepvision``: before the reply, the model looks closer at a picture
    (:mod:`mc_llm_deep_vision`), and the reply is written on the wire with its looks.
    The looks are never saved -- the reply's slot is not -- and what was found is kept
    with the reply (:func:`_keep_findings`), what they showed once it is shown
    (:func:`_write_look_findings`). Never fails the reply."""
    request = getattr(operation, "request", None)
    if request is None or getattr(request, "context", 0):
        return
    try:
        import dataclasses

        import mc_llm_deep_vision as deep
        import mc_llm_media
        import mc_llm_sessions as sessions
        import mc_llm_thinking
        from prompt_master.core.models import draw_seed

        # @deepvision is Conversation+'s (2026-12-15): elsewhere it is a word.
        if not (plan.get("plus") or {}).get("plus"):
            return
        history = list(plan.get("history") or [])
        index = mc_llm_media.last_user(history)
        if index is None:
            return
        message = history[index]
        wanted = deep.asked(getattr(message, "text", ""))
        if wanted is None:
            return
        choices = deep.candidates(operation.key, history[:index], message)
        if not choices:
            logger.info("Model Chain: deep vision — there is no picture to look at")
            return
        # Enhanced deep vision (docs/30-spatial.md): a session while its switch is on;
        # off, .pose, .depth, .spatial or .rotate typed anyway is a plain @deepvision
        # whose status says the switch is off.
        spatial = _spatial_session(operation, history, choices,
                                   str(getattr(message, "text", "") or ""))
        off = ""
        needs = (*deep.SPATIAL_RECIPES, deep.ROTATE)
        if spatial is None and (wanted["tool"] in needs or wanted.get("rotate")):
            import mc_spatial_tools

            off = mc_spatial_tools.OFF_STATUS
            wanted = {"tool": "" if wanted["tool"] in needs else wanted["tool"]}
        wire = [dict(item) for item in request.messages]
        tail = []
        if wire and wire[-1].get("role") == "assistant":
            tail = [wire.pop()]
        deadline = time.monotonic() + DEEP_LIMIT_SECONDS
        # The reply's own effort, not thought about: with thinking off its questions had
        # another first line, and a thread that thinks was read whole for them and whole
        # again for its reply (2026-12-24).
        thinking = mc_llm_thinking.silent(getattr(request, "thinking", None))

        def ask(messages, fields):
            fields, tokens = _deep_fields(fields)
            asking = sessions.ChatRequest(
                messages=messages, needs_vision=True, needs_video=request.needs_video,
                max_tokens=tokens, seed=draw_seed(),
                temperature=CHECK_TEMPERATURE, top_p=CHECK_TOP_P,
                conversation=request.conversation, prefilled=True, thinking=thinking,
                fields=fields)
            answer, failure, _why = _ask_check(operation, asking, deadline)
            return answer, failure

        def status(words):
            _advance(operation, WAITING, status=f"{off} — {words}" if off else words)

        named_macro = _layout_macro(operation, plan) if wanted["tool"] == deep.LAYOUT else ""
        more = {} if spatial is None else {"spatial": spatial,
                                           "rotate": bool(wanted.get("rotate"))}
        if spatial is not None:
            # The model loaded while pose and depth are read, not after (2026-12-18).
            threading.Thread(target=sessions.preload, args=(True, bool(request.needs_video)),
                             name="model-chain-llm-preload", daemon=True).start()
        messages, record = deep.rounds(wire, choices, wanted["tool"], ask, status=status,
                                       left=deep.budget(), stopped=lambda: _stopping(operation)
                                       or time.monotonic() >= deadline,
                                       macro=named_macro,
                                       macros=() if named_macro or wanted["tool"] != deep.LAYOUT
                                       else _layout_macros(operation, plan),
                                       rules=_layout_rules(operation)
                                       if wanted["tool"] == deep.LAYOUT else None, **more)
        operation.deep_vision = record
        if record.looks or wanted["tool"] == deep.LAYOUT or record.spatial:
            operation.request = dataclasses.replace(request, messages=messages + tail,
                                                    needs_vision=True, saved=False)
        status(deep.STATUS[deep.ANSWER])
    except Exception:
        logger.warning("Model Chain: deep vision could not look closer; the reply is written "
                       "without it", exc_info=True)


def _spatial_session(operation: Operation, history, choices, text: str = ""):
    """Enhanced deep vision's session for this message's pictures
    (:class:`mc_spatial_tools.Session`), or ``None`` while its switch is off. Never
    raises."""
    try:
        import mc_spatial_tools

        if not mc_spatial_tools.enabled():
            return None
        return mc_spatial_tools.Session(choices, operation.key.character,
                                        replies=_thread_replies(history), message=text)
    except Exception:
        logger.warning("Model Chain: Enhanced deep vision could not start for this message",
                       exc_info=True)
        return None


def _thread_replies(history) -> set:
    """The digests of a thread's replies (``mc_plus.digest``), where its findings are
    placed."""
    import mc_plus

    return {mc_plus.digest(getattr(message, "text", "") or "") for message in history or ()
            if getattr(message, "role", "") == "assistant"}


def _stamp_pending(operation: Operation, plan: dict, whole: str) -> int:
    """A spatial finding chosen in the library's Spatial view reaches the next reply
    saved in a Conversation+ thread that shows its picture (docs/30-spatial.md §4),
    while Enhanced deep vision is on. Never raises."""
    if not (plan.get("plus") or {}).get("plus"):
        return 0
    try:
        import mc_spatial_tools

        if not mc_spatial_tools.enabled():
            return 0
        import mc_llm_media
        import mc_llm_picture_notes as notes
        import mc_plus

        history = list(plan.get("history") or [])
        pictures = [record for message in history if getattr(message, "role", "") == "user"
                    for record in mc_llm_media.records_in(message)
                    if not mc_llm_media.record_is_video(record)]
        if not pictures:
            return 0
        return notes.stamp_pending(operation.key.character, mc_plus.digest(whole), pictures,
                                   thread=_thread_replies(history))
    except Exception:
        logger.warning("Model Chain: a pending spatial finding could not reach the reply",
                       exc_info=True)
        return 0


def _deep_fields(fields) -> tuple:
    """A deep look's request fields and its reply's length: ``max_tokens`` among them is
    the length (a layout's is longer than a look's plan), never a field sent as it is."""
    import mc_llm_deep_vision as deep

    fields = dict(fields or {})
    return fields, int(fields.pop("max_tokens", 0) or deep.PLAN_TOKENS)


def _layout_macro(operation: Operation, plan: dict) -> str:
    """The macro ``@deepvision.layout``'s layout is written for: the first your message
    names, else the thread's pin, that the thread's BBox writes layouts for; ``""`` when
    there is none (the layout is then a reply of its own, no call)."""
    plus = plan.get("plus") or {}
    if not plus.get("plus") or not plus.get("bbox"):
        return ""
    try:
        import mc_plus
        import mc_plus_layout

        every = _catalog_with_objects(operation.key)
        for name in list(plus.get("mentioned") or ()) + [plus.get("pinned") or ""]:
            record = mc_plus.resolve(name, every) if name else None
            if record is not None and mc_plus_layout.takes_layout(record):
                return record["name"]
    except Exception:
        logger.debug("Model Chain: deep vision — the macro its layout is for could not be "
                     "read", exc_info=True)
    return ""


def _layout_macros(operation: Operation, plan: dict) -> list:
    """The macros of yours ``@deepvision.layout``'s layout can be made into, where your
    message named none (2026-12-15: "When I use layout, I'm often intending to make an
    image right away"): ``[(name, label)]``, in a Conversation+ thread whose BBox is on;
    none in any other (BBox off, the layout is kept in the note and nothing is made of
    it: "Only when it's turned on should it use that format")."""
    plus = plan.get("plus") or {}
    if not plus.get("plus") or not plus.get("bbox"):
        return []
    try:
        import mc_plus_layout

        return [(record["name"], str(record.get("label") or ""))
                for record in _catalog_with_objects(operation.key)
                if mc_plus_layout.takes_layout(record)]
    except Exception:
        logger.debug("Model Chain: deep vision — the macros a layout can be made into could "
                     "not be read", exc_info=True)
        return []


def _layout_rules(operation: Operation) -> dict:
    """What the layouts of some macros do otherwise than every layout, by name: a MOSS
    Ref's captions never say how its person looks (:func:`mc_plus_layout.rule_for`)."""
    try:
        import mc_plus_layout

        return {record["name"]: rule for record in _catalog_with_objects(operation.key)
                if (rule := mc_plus_layout.rule_for(record))}
    except Exception:
        logger.debug("Model Chain: deep vision — the macros' own layout rules could not be "
                     "read", exc_info=True)
        return {}


def _catalog_with_objects(key) -> list:
    """Every macro of yours and the thread's macros of objects."""
    import mc_plus_macros

    return mc_plus_macros.catalog() + [record for record in _object_macros(key) or ()
                                       if isinstance(record, dict)]


def _reply_layout(operation: Operation, plan: dict, whole: str = "") -> str:
    """What a macro your message named, or the model chose for it, runs when the reply
    did not call it, in a message that asked ``@deepvision.layout``: the layout deep
    vision wrote and kept in the picture's note (never the reply's words, which describe
    it), one line of JSON, in a thread whose BBox is on; ``""`` in any other message
    (your words are then the draft, as before). With BBox off the layout is kept in the
    note alone (2026-12-15: "The toggle in the UI for Bbox is just to tell the model to
    create an image using Bbox or to not create an image using Bbox")."""
    record = getattr(operation, "deep_vision", None)
    try:
        import mc_llm_deep_vision as deep
    except Exception:
        return ""
    if record is None or getattr(record, "recipe", "") != deep.LAYOUT:
        return ""
    layout = getattr(record, "layout", None)
    if not isinstance(layout, dict) or not layout.get("items"):
        return ""
    if (plan.get("plus") or {}).get("bbox"):
        return deep.layout_words(layout)
    return ""


def _looks_for_a_layout(operation: Operation) -> bool:
    """Whether the message asked ``@deepvision.layout``: what the saved reply runs can then
    be the layout rather than its words (:func:`_reply_layout`)."""
    record = getattr(operation, "deep_vision", None)
    if record is None:
        return False
    import mc_llm_deep_vision as deep

    return getattr(record, "recipe", "") == deep.LAYOUT


def _layout_chosen(operation: Operation, plan: dict) -> str:
    """The macro the model chose to make ``@deepvision.layout``'s layout into, from your
    message, where it named none (:func:`mc_llm_deep_vision.choice_question`); ``""``."""
    record = getattr(operation, "deep_vision", None)
    if record is None or not (plan.get("plus") or {}).get("bbox"):
        return ""
    if not isinstance(getattr(record, "layout", None), dict):
        return ""
    return str(getattr(record, "macro", "") or "")


DEEP_LIMIT_SECONDS = 240.0
"""The most a message's deep look may take before its reply is written anyway."""


NOTING_TEXT = "Noting the pictures…"
"""The status while the character writes down what it saw in the pictures the reply
saw, under *Only with its message* (:func:`_write_picture_notes`)."""

NOTE_LIMIT_SECONDS = 120.0
NOTE_TEMPERATURE = 0.4


def _pictures_to_note(operation: Operation, plan: dict) -> list:
    """The pictures of the message a reply answered that its character has no note of
    under any of their copies (:func:`mc_llm_media.copies`), in a thread whose pictures
    go only with their message: ``[(record, name)]``."""
    import mc_llm_media
    import mc_llm_picture_notes as notes
    import mc_llm_window

    request = getattr(operation, "request", None)
    if request is None or not getattr(request, "needs_vision", False):
        return []
    key = operation.key
    if _picture_mode(key) != mc_llm_window.ONCE:
        return []
    history = list(plan.get("history") or [])
    index = mc_llm_media.last_user(history)
    if index is None:
        return []
    message = history[index]
    names = [str(getattr(message, "image_name", "") or "")] + [
        str(entry.get("name") or "") for entry in getattr(message, "more_images", None) or ()
        if isinstance(entry, dict) and entry.get("path")]
    found = []
    for position, record in enumerate(mc_llm_media.records_in(message)):
        if mc_llm_media.record_is_video(record):
            continue
        # Any copy of the picture with a note is a note of it (2026-12-19): a picture a
        # macro made and was noted, named later, is not noted again. A note with no
        # words -- only a deep look's findings, kept before this runs -- is no note.
        kept = notes.entry_of(mc_llm_media.copies(key, record), key.character)
        if kept is not None and str(kept.get("note") or "").strip():
            continue
        found.append((record, names[position] if position < len(names) else ""))
    return found


def _saying(operation: Operation):
    """What a pass after the reply says its step with while the reply is still going:
    the reply's own status."""
    return lambda text: _advance(operation, SAVING, status=text)


def _write_picture_notes(operation: Operation, plan: dict, whole: str, say=None) -> bool:
    """Ask the character, after a reply that saw pictures it has no note of, to write a
    note of each, and keep them (:mod:`mc_llm_picture_notes`): whether any was kept.

    The question goes after the reply on the wire it was written from, prefilled, so
    llama-server reads only the question -- the pictures are already in its cache --
    and the answer is held to one note a picture by a JSON schema. Never fails the
    reply, and Stop ends it."""
    try:
        import mc_llm_picture_notes as notes

        wanted = _pictures_to_note(operation, plan)
    except Exception:
        logger.warning("Model Chain: could not tell whether a picture needs a note",
                       exc_info=True)
        return False
    if not wanted:
        return False
    logger.info("Model Chain: LLM conversation — the character is asked to note %d "
                "picture(s)", len(wanted))
    (say or _saying(operation))(_noting(operation.key, [record for record, _ in wanted]))
    started = time.monotonic()
    deadline = started + NOTE_LIMIT_SECONDS
    answer, failure, why = _ask_check(operation, _note_request(operation, whole, len(wanted)),
                                      deadline)
    if failure == "failed" and time.monotonic() < deadline:
        answer, failure, why = _ask_check(
            operation, _note_request(operation, whole, len(wanted), schema=False), deadline)
    if failure:
        if failure != "stopped":
            logger.warning("Model Chain: LLM conversation — the pictures could not be noted "
                           "(%s); from the next message on the model knows only that they "
                           "were there",
                           "it took too long" if failure == "slow" else _short(why))
        return False
    kept = 0
    for (record, name), words in zip(wanted, notes.read_notes(answer, len(wanted))):
        if not words:
            continue
        try:
            notes.save_note(record, operation.key.character, words, name=name,
                            model=_model_label())
            kept += 1
        except Exception:
            logger.warning("Model Chain: a picture note could not be kept", exc_info=True)
    if kept < len(wanted):
        logger.warning("Model Chain: LLM conversation — %d of %d picture(s) got no note",
                       len(wanted) - kept, len(wanted))
    logger.info("Model Chain: LLM conversation — %d picture note(s) written in %.1f s",
                kept, time.monotonic() - started)
    return kept > 0


def _noting(key: Key, records) -> str:
    """What the status says while pictures are noted: which, by number, when they have
    numbers (*Noting @image.7 and @image.8 for later…*), else :data:`NOTING_TEXT`. Only a
    Conversation+ thread numbers its pictures."""
    if not _plus_key(key):
        return NOTING_TEXT
    try:
        import mc_llm_media

        words = []
        for record in records:
            number = mc_llm_media.number_of(key, record, False)
            if number:
                words.append(f"@image.{int(number)}")
    except Exception:
        words = []
    if not words or len(words) != len(list(records)):
        return NOTING_TEXT
    said = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]
    return NOTING_NUMBERED.format(said=said)


NOTING_NUMBERED = "Noting {said} for later…"


def _note_request(operation: Operation, whole: str, count: int, schema: bool = True):
    """The note question after the reply, on the reply's own wire (as the video's)."""
    import mc_llm_picture_notes as notes

    return _after_reply(operation, whole, notes.note_question(count), notes.NOTE_TOKENS,
                        notes.note_schema(count) if schema else {})


def _after_reply(operation: Operation, whole: str, question: str, tokens: int, fields: dict):
    """A question about what the reply saw, after it and on its own wire, so that
    llama-server reads only the question. Never thought about first: the pictures the
    reply asked for wait for it (2026-12-24)."""
    import mc_llm_sessions as sessions
    import mc_llm_thinking
    from prompt_master.core.models import draw_seed

    request = operation.request
    wire = [dict(message) for message in request.messages]
    if wire and wire[-1].get("role") == "assistant":
        wire.pop()
    wire.append({"role": "assistant", "content": str(whole or "")})
    wire.append({"role": "user", "content": question})
    thinking = mc_llm_thinking.silent(getattr(request, "thinking", None))
    return sessions.ChatRequest(
        messages=wire, needs_vision=request.needs_vision, needs_video=request.needs_video,
        max_tokens=_reply_budget(tokens, thinking, _context_size()),
        seed=draw_seed(), temperature=NOTE_TEMPERATURE, top_p=DESCRIBE_TOP_P,
        conversation=request.conversation, prefilled=True, thinking=thinking,
        fields=fields, purpose="notes")


def _looks_to_note(operation: Operation) -> list:
    """The looks of this reply that showed a picture whose note can grow, each
    ``(record, word, tool)`` with its place among all that were shown."""
    record = getattr(operation, "deep_vision", None)
    return [(at, *shown) for at, shown in enumerate(getattr(record, "shown", None) or ())
            if not str(shown[0]).startswith("plus:")]


def _write_look_findings(operation: Operation, whole: str, say=None) -> bool:
    """Ask the character, once its reply is shown, what each closer look showed it, and
    keep each in its picture's note under that reply: whether any was kept. Never fails
    the reply, and Stop ends it."""
    import mc_llm_deep_vision as deep
    import mc_llm_picture_notes as notes
    import mc_plus

    wanted = _looks_to_note(operation)
    if not wanted:
        return False
    count = len(operation.deep_vision.shown)
    (say or _saying(operation))(_noting(operation.key, list(dict.fromkeys(
        picture for _at, picture, _word, _tool in wanted))))
    started = time.monotonic()
    deadline = started + NOTE_LIMIT_SECONDS
    question = deep.saw_question(count)
    answer, failure, why = _ask_check(operation, _after_reply(
        operation, whole, question, deep.SAW_TOKENS, deep.saw_format(count)), deadline)
    if failure == "failed" and time.monotonic() < deadline:
        answer, failure, why = _ask_check(operation, _after_reply(
            operation, whole, question, deep.SAW_TOKENS, {}), deadline)
    if failure:
        if failure != "stopped":
            logger.warning("Model Chain: deep vision — what the looks showed could not be "
                           "written down (%s)",
                           "it took too long" if failure == "slow" else _short(why))
        return False
    said = deep.read_saw(answer, count)
    kept = 0
    for at, picture, word, tool in wanted:
        if said[at] and notes.add_finding(picture, operation.key.character, said[at], word=word,
                                          tool=tool, reply=mc_plus.digest(whole)) is not None:
            kept += 1
    logger.info("Model Chain: deep vision — %d of %d look(s) written down in %.1f s", kept,
                len(wanted), time.monotonic() - started)
    return kept > 0


def _keep_findings(operation: Operation, whole: str, plan: dict | None = None) -> bool:
    """Keep what ``@deepvision`` found for this reply in its pictures' notes, under the
    reply's digest, so every later prompt has it where it was found."""
    try:
        import mc_llm_deep_vision
        import mc_plus

        thread = _thread_replies((plan or {}).get("history") or [])
        return mc_llm_deep_vision.keep(operation.deep_vision, operation.key.character,
                                       mc_plus.digest(whole), thread=thread) > 0
    except Exception:
        logger.warning("Model Chain: what deep vision found could not be kept",
                       exc_info=True)
        return False


DESCRIBING_TEXT = "Describing the video…"
"""The status while the character writes down what it saw in the video the reply
watched (:func:`_describe`)."""

DESCRIBE_LIMIT_SECONDS = 180.0
DESCRIBE_TOKENS = 2048
"""What the character may write of a video it watched: 2,048 tokens since 2026-12-12
(900 until then), with "I have the VRAM" -- a timeline of a long clip needs the room."""
DESCRIBE_TEMPERATURE = 0.5
DESCRIBE_TOP_P = 0.9


def describe_instruction(meta: dict) -> str:
    """What the character is asked after a reply that watched a video: what it saw,
    in its own words, as a timeline in the video's own times. Asked inside the
    conversation, under its system prompt, so the description is the character's
    (2026-12-09: "it should be on the lens of the character")."""
    import mc_llm_video

    span = mc_llm_video.span_words(meta)
    where = f" It was {span} of the video." if span else ""
    try:
        start = float(meta.get("start") or 0.0)
    except (TypeError, ValueError):
        start = 0.0
    if meta.get("clock"):
        times = ("The time printed in the top-left corner of each frame is its time in the "
                 "video: use those times.")
    elif start > 0.25:
        times = (f"The times you were given count from where the clip starts, which is "
                 f"{mc_llm_video._clock(start)} in the video: add that to them.")
    else:
        times = "Use the times you were given."
    return ("Write down what you saw in the video you were just shown, as you saw it and "
            f"in your own words.{where} {times} Write it as a timeline: a line for each "
            "moment that matters, starting with its time -- such as 0:21 -- and then what "
            "happens. Say who and what is there, where it is, what moves and how, what the "
            "camera does, the colours, and any words on screen. You saw two frames a second "
            "and heard nothing. This is all you will keep of the video, so put in what you "
            "would want to remember. Write only the timeline.")


def _video_to_describe(operation: Operation, plan: dict):
    """``(message, meta, video, again)`` for a reply whose request carried a video with
    nothing of this character's written about it -- or one asked to be looked at again
    (``.again``) -- else None."""
    request = getattr(operation, "request", None)
    if request is None or not getattr(request, "needs_video", False):
        return None
    import mc_llm_media
    import mc_llm_video

    history = list(plan.get("history") or [])
    index = mc_llm_media.last_user(history)
    message = history[index] if index is not None else None
    meta = mc_llm_media.video_meta(message) if message is not None else None
    if meta is None:
        return None
    character = operation.key.character
    record = message.image_path
    again = getattr(message, "shown_as", "") == mc_llm_media.AGAIN
    if not again and mc_llm_media.described(character, meta, record) is not None:
        return None
    return message, meta, mc_llm_video.identity(record, meta), again


def _describe(operation: Operation, plan: dict, whole: str, say=None) -> bool:
    """Ask the character, after a reply that watched a video, to write down what it
    saw, and keep it in the video description library: whether one was kept.

    Only for a reply whose request carried the clip, to a message whose video has no
    description of this character's -- or asks to look again (``.again``, which
    writes over the old one). The question goes after the reply on the wire the reply
    was written from, as Conversation+'s check does, so llama-server reads only the
    question: the video is already in its cache. Never fails the reply, and Stop
    ends it."""
    request = getattr(operation, "request", None)
    if request is None or not getattr(request, "needs_video", False):
        return False
    try:
        import mc_llm_video_descriptions as library

        found = _video_to_describe(operation, plan)
        if found is None:
            return False
        message, meta, video, again = found
        character = operation.key.character
        record = message.image_path
    except Exception:
        logger.warning("Model Chain: could not tell whether a video needs describing",
                       exc_info=True)
        return False
    logger.info("Model Chain: LLM conversation — the character is asked to write down what "
                "it saw in the video%s", " again" if again else "")
    (say or _saying(operation))(DESCRIBING_TEXT)
    started = time.monotonic()
    answer, failure, why = _ask_check(operation, _describe_request(operation, whole, meta),
                                      started + DESCRIBE_LIMIT_SECONDS)
    if failure:
        if failure == "stopped":
            logger.info("Model Chain: LLM conversation — describing the video was stopped; "
                        "nothing was kept")
        else:
            logger.warning("Model Chain: LLM conversation — what was seen in a video could not "
                           "be written down (%s); the next time it is attached it is watched "
                           "again", "it took too long" if failure == "slow" else _short(why))
        return False
    try:
        import mc_llm_attachments

        library.save(video, character, answer, name=getattr(message, "image_name", "") or "",
                     meta=meta, model=_model_label(), sheet=mc_llm_attachments.locate(record))
    except library.DescriptionError:
        logger.warning("Model Chain: LLM conversation — the model wrote nothing down about "
                       "the video; the next time it is attached it is watched again")
        return False
    except Exception:
        logger.warning("Model Chain: a video description could not be kept", exc_info=True)
        return False
    logger.info("Model Chain: LLM conversation — what was seen in the video was written down "
                "in %.1f s", time.monotonic() - started)
    return True


def _describe_request(operation: Operation, whole: str, meta: dict):
    """The question after a reply that watched a video: the wire the reply was written
    from, the reply, and the question -- prefilled, so its slot is not saved over the
    conversation's.

    The reply's own effort: Qwen4's template writes it into the first line of every
    prompt (:mod:`mc_llm_thinking`), so a question asked with thinking off after a reply
    that thought would be read from its first token -- the video with it -- where with
    the reply's own effort llama-server reads only the reply and the question. The
    thinking itself is ended as it starts (:func:`mc_llm_thinking.silent`)."""
    import mc_llm_sessions as sessions
    import mc_llm_thinking
    from prompt_master.core.models import draw_seed

    request = operation.request
    wire = [dict(message) for message in request.messages]
    if wire and wire[-1].get("role") == "assistant":
        # A reply begun on the wire (Start reply with, an emotion's line): the
        # reply itself, whole, takes its place.
        wire.pop()
    wire.append({"role": "assistant", "content": str(whole or "")})
    wire.append({"role": "user", "content": describe_instruction(meta)})
    thinking = mc_llm_thinking.silent(getattr(request, "thinking", None))
    return sessions.ChatRequest(
        messages=wire, needs_vision=request.needs_vision, needs_video=request.needs_video,
        # Never Learn's: Learn takes words alone, so no reply there watches a video.
        max_tokens=_reply_budget(DESCRIBE_TOKENS, thinking, _context_size()),
        seed=draw_seed(), temperature=DESCRIBE_TEMPERATURE, top_p=DESCRIBE_TOP_P,
        conversation=request.conversation, prefilled=True, thinking=thinking,
        purpose="video")


def _model_label() -> str:
    try:
        import mc_llm_setup_panel

        return mc_llm_setup_panel.model_label()
    except Exception:
        return ""


def _read_ahead(key: Key) -> None:
    """Once a video is described, read the conversation again in the background as the
    next message will begin it -- with the description in the video's place -- so the
    next message is not kept waiting for that read (mc_llm_cache_update)."""
    try:
        import mc_llm_cache_update

        if mc_llm_cache_update.warm():
            mc_llm_cache_update.schedule(key, lambda: _thread_request(key))
    except Exception:
        logger.debug("Model Chain: could not read ahead after a video was described",
                     exc_info=True)


# --------------------------------------------------------------------------- #
# Getting ready: what follows a reply, once it is shown
# --------------------------------------------------------------------------- #
#
# 2026-12-19, the user: "a lot of stuff happens as soon as I hit the button ... I would
# like to have that state never there. It should always be ready for me to hit the
# button ... I would be okay with that going into some sort of queue". A reply is shown
# and given back as soon as its words are saved; what the character writes down after it
# -- what it saw in a video, its notes of the pictures -- follows on a thread of its own,
# saying so on the pages' quiet line, and the conversation is read ahead after it. A
# message sent meanwhile is taken at once and waits in line, saying what for, and its
# prompt is built again with what was written.

QUEUED_TEXT = "In line: {doing} Your message goes next."
"""A reply's status while it waits for the last reply's notes (:func:`_wait_ready`)."""

READY_LIMIT_SECONDS = NOTE_LIMIT_SECONDS + DESCRIBE_LIMIT_SECONDS + 60.0
"""The most a message waits in line before it goes ahead anyway: what follows a reply is
bounded by its own limits, and this is for one that hung."""

READY_POLL_SECONDS = 0.2


class _Ready:
    """What follows one reply (:func:`_follow_up`): whether it is over, what it is doing
    now, whether it wrote anything a prompt is built from, and how many messages wait
    for it."""

    def __init__(self, key: Key):
        self.key = key
        self.done = threading.Event()
        self.line = ""
        self.changed = False
        self.started = False
        self.began = time.monotonic()
        self.waiting = 0

    def say(self, text: str) -> None:
        """What the pages' quiet line says while it lasts: what it is doing now."""
        import mc_llm_conversation_service as service

        self.line = str(text or "")
        try:
            service.publish(service.CACHE_UPDATE, self.key, updating=True, line=self.line)
        except Exception:
            logger.debug("Model Chain: could not tell the pages what follows a reply",
                         exc_info=True)


_ready_guard = threading.Lock()
_ready: dict = {}


def _ready_id(key: Key) -> tuple:
    return (str(getattr(key, "character", "") or ""), str(getattr(key, "thread_id", "") or ""))


def _ready_of(key: Key):
    with _ready_guard:
        found = _ready.get(_ready_id(key))
    return found if found is not None and not found.done.is_set() else None


def getting_ready(key: Key) -> bool:
    """Whether what follows the last reply in ``key``'s thread is still being done."""
    return _ready_of(key) is not None


def ready_line(key: Key) -> str:
    """What it is doing now, for the pages' quiet line, or ``""``."""
    found = _ready_of(key)
    return found.line if found is not None else ""


def _follows(operation: Operation, plan: dict) -> bool:
    """Whether anything is to be written down after this reply: a video it watched with
    nothing written of it, pictures it saw with no note, or closer looks. Never
    raises."""
    try:
        if _video_to_describe(operation, plan) is not None:
            return True
        return bool(_pictures_to_note(operation, plan) or _looks_to_note(operation))
    except Exception:
        logger.debug("Model Chain: could not tell whether anything follows a reply",
                     exc_info=True)
        return False


def _getting_ready(operation: Operation, plan: dict):
    """A :class:`_Ready` registered for this reply's thread when something follows it,
    or None."""
    if not _follows(operation, plan):
        return None
    ready = _Ready(operation.key)
    with _ready_guard:
        _ready[_ready_id(operation.key)] = ready
    ready.say(NOTING_TEXT if _pictures_to_note(operation, plan) or _looks_to_note(operation)
              else DESCRIBING_TEXT)
    return ready


def _follow_up(operation: Operation, plan: dict, whole: str, found: bool,
               ready: _Ready) -> None:
    """Write down what the reply saw, then read the conversation ahead. On its own
    thread, after the reply is shown; never raises."""
    began = time.monotonic()
    written = []
    try:
        if _describe(operation, plan, whole, say=ready.say):
            written.append("video")
            ready.changed = True
        if _write_picture_notes(operation, plan, whole, say=ready.say):
            written.append("notes")
            ready.changed = True
        if _write_look_findings(operation, whole, say=ready.say):
            written.append("looks")
            ready.changed = True
        _update_cache_after(operation, plan, whole)
        if found or ready.changed:
            _read_ahead(operation.key)
        else:
            _plus_read_ahead(operation, plan)
    except Exception as exc:
        # The error's kind alone: its words could carry a reply's or a note's.
        logger.warning("Model Chain: what follows a reply stumbled: %s", type(exc).__name__)
        logger.debug("Model Chain: what follows a reply stumbled", exc_info=True)
    finally:
        logger.info("Model Chain: LLM conversation — after the reply was shown, %s in %.1f s "
                    "(%d message(s) waited in line for it)",
                    " and ".join(written) + " written" if written else "nothing was written",
                    time.monotonic() - began, ready.waiting)
        _ready_done(ready)


def _ready_done(ready: _Ready) -> None:
    import mc_llm_conversation_service as service

    with _ready_guard:
        if _ready.get(_ready_id(ready.key)) is ready:
            del _ready[_ready_id(ready.key)]
    ready.done.set()
    try:
        import mc_llm_cache_update

        if not mc_llm_cache_update.pending(service.conversation_name(ready.key)):
            service.publish(service.CACHE_UPDATE, ready.key, updating=False)
    except Exception:
        logger.debug("Model Chain: could not tell the pages what follows a reply is done",
                     exc_info=True)


def _queued(line: str) -> str:
    doing = str(line or "").strip() or "Finishing the last reply's notes…"
    return QUEUED_TEXT.format(doing=doing)


def _wait_ready(operation: Operation, plan: dict) -> bool:
    """Wait in line for what follows the last reply in this thread, saying what for:
    False when Stop was pressed meanwhile. A prompt built before the notes were written
    is built again with them (:func:`_rebuild`)."""
    ready = _ready_of(operation.key)
    if ready is None:
        return True
    began = time.monotonic()
    with _ready_guard:
        ready.waiting += 1
    said = None
    while not ready.done.wait(READY_POLL_SECONDS):
        if _stopping(operation):
            return False
        if time.monotonic() - began > READY_LIMIT_SECONDS:
            logger.info("Model Chain: LLM conversation — a message waited %.0f s in line for "
                        "the last reply's notes and went ahead without them",
                        READY_LIMIT_SECONDS)
            return True
        if ready.line != said:
            said = ready.line
            _advance(operation, WAITING, status=_queued(said))
    rebuilt = ready.changed and _rebuild(operation, plan)
    logger.info("Model Chain: LLM conversation — a message waited %.1f s in line for the last "
                "reply's notes%s", time.monotonic() - began,
                "; its prompt was built again with them" if rebuilt else "")
    _advance(operation, WAITING)
    return True


def _rebuild(operation: Operation, plan: dict) -> bool:
    """Build this reply's request again from what its plan captured, with the notes
    written since: the same history, settings, guides and start. Whether it was."""
    import dataclasses

    from prompt_master.chat.prompt import build, needs_vision

    request = getattr(operation, "request", None)
    if request is None or not plan.get("history"):
        return False
    try:
        key = plan["key"]
        history = list(plan["history"])
        every = bool(plan.get("every_picture"))
        tokens = plan.get("reply_tokens") or _reply_tokens({})
        reasoning = plan.get("reasoning")
        instruction = plan.get("instruction")
        window, extra, _ = _windowed(key, history, plan["character"], plan["persona"],
                                     reply_limit=tokens, every=every,
                                     emotion=plan.get("emotion") or "",
                                     steer=plan.get("emotion_mode") or _SYSTEM,
                                     instruction=instruction, reasoning=reasoning)
        wire = build(plan["character"], plan["persona"], _sent(history, window, every, key),
                     context_size=plan.get("context_size") or _context_of(key),
                     reply_tokens=tokens, instruction=instruction, every_picture=every,
                     system_extra=extra, trim=False)
        wire = _with_thinking(_video_wire(wire), reasoning)
        guides = (plan.get("plus") or {}).get("guides")
        if guides:
            import mc_plus

            wire = mc_plus.with_guides(wire, guides)
        old = list(getattr(request, "messages", None) or ())
        if getattr(request, "prefilled", False) and old and old[-1].get("role") == "assistant":
            wire.append(dict(old[-1]))
        operation.request = dataclasses.replace(request, messages=wire,
                                                needs_vision=needs_vision(wire),
                                                needs_video=_carries_video(wire))
        return True
    except Exception as exc:
        logger.warning("Model Chain: a message that waited for the last reply's notes could "
                       "not be built again (%s); it goes as it was built",
                       type(exc).__name__)
        logger.debug("Model Chain: the waiting message's rebuild failed", exc_info=True)
        return False


def _plus_read_ahead(operation: Operation, plan: dict) -> None:
    """A Conversation+ reply that made nothing: read the conversation ahead now, as the
    next message will begin it -- the message it answered without its notes, the reply
    -- so the next message reads only itself (2026-12-19). A reply whose calls run is
    read ahead once their results are in (``mc_plus_jobs._after_results``); a Count's
    replies wait for the last of them. Never raises."""
    try:
        if operation.count_left or not ((plan.get("plus") or {}).get("plus")) \
                or _learn(operation.key):
            return
        import mc_llm_cache_update
        import mc_llm_conversation_service as service

        if mc_llm_cache_update.pending(service.conversation_name(operation.key)):
            return
        try:
            import mc_plus_jobs

            if mc_plus_jobs._results_to_come(operation.key):
                return
        except Exception:
            pass
        if rewarm(operation.key, said=AHEAD_TEXT):
            logger.info("Model Chain: LLM conversation — the reply made nothing; the "
                        "conversation is read ahead so the next message reads only itself")
    except Exception:
        logger.debug("Model Chain: could not read a conversation ahead after its reply",
                     exc_info=True)


AHEAD_TEXT = "Reading ahead, so your next message starts at once…"
"""The pages' quiet line while a conversation is read ahead after a reply."""

OPENING_TEXT = "Getting this conversation ready…"
"""The pages' quiet line while a Conversation+ thread just opened is read ahead."""

LOADING_TEXT = "Getting this conversation ready: loading the model…"
"""And while the model it needs is loaded for it."""

OPEN_AGAIN_SECONDS = 20.0
"""A thread opened again within this long is not read ahead again."""

_opened_at: dict = {}
_opened_guard = threading.Lock()
_opened_now: dict = {}
"""The threads being got ready as they were opened (:func:`_open_ready`), by
:func:`_ready_id`: the stop a message sent in another one sets (:func:`_stop_openings`)."""
_on_screen = None
"""The thread last opened (:func:`_ready_id`): the one a model's load is finished for."""


def get_ready(key: Key) -> dict:
    """A Conversation+ thread was opened (2026-12-19: "always be ready for me to hit the
    button"): load the model if it is not up and read the thread ahead, in the
    background, as its next message will begin -- a new thread its system prompt. It is
    the thread on screen now (2026-12-21: "It looks like its loading cache for a thread im
    not even on"): every other conversation's reading stops first (:func:`_others_give_way`).
    Nothing more while a reply is being written, while what follows one is being done or
    the thread is read already, or within :data:`OPEN_AGAIN_SECONDS` of the last time.
    ``{"started": bool, "why": str}``."""
    import mc_llm_cache_update
    import mc_llm_conversation_service as service

    global _on_screen
    if not _plus_key(key) or _learn(key):
        return {"started": False, "why": "not a Conversation+ thread"}
    ident = _ready_id(key)
    with _opened_guard:
        _on_screen = ident
    _others_give_way(key, OPENED_WORDS)
    # What waited for it while another thread's message went first goes on (hold_others).
    resume(key)
    if for_conversation(key) is not None or getting_ready(key) \
            or mc_llm_cache_update.pending(service.conversation_name(key)):
        return {"started": False, "why": "busy"}
    now = time.monotonic()
    with _opened_guard:
        last = _opened_at.get(ident)
        if last is not None and now - last < OPEN_AGAIN_SECONDS:
            return {"started": False, "why": "recent"}
        _opened_at[ident] = now
    threading.Thread(target=_open_ready, args=(key,), name="mc-conversation-open",
                     daemon=True).start()
    return {"started": True, "why": ""}


def _still_on_screen(key: Key) -> bool:
    """Whether ``key``'s thread is still the one last opened."""
    with _opened_guard:
        return _on_screen == _ready_id(key)


def _open_ready(key: Key) -> None:
    import mc_llm_cache_update
    import mc_llm_conversation_service as service

    import mc_llm_sessions as sessions

    began = time.monotonic()
    loaded = False
    ident = _ready_id(key)
    # A message sent in another conversation stops this (_stop_openings).
    stop = sessions.Cancellation()
    with _opened_guard:
        _opened_now[ident] = stop
    try:
        if not mc_llm_cache_update.warm():
            if stop.is_set():
                _stood_down(key, stop, began, loaded)
                return
            service.publish(service.CACHE_UPDATE, key, updating=True, line=LOADING_TEXT)
            loaded = sessions.preload(needs_vision=_sees(), waiting=stop,
                                      why=sessions.PRELOAD_FOR_OPENING)
            if not loaded and stop.is_set():
                _stood_down(key, stop, began, loaded)
                return
            if not loaded:
                service.publish(service.CACHE_UPDATE, key, updating=False)
                logger.info("Model Chain: Conversation+ — a thread was opened; the model could "
                            "not be loaded ahead, so the first message loads it")
                return
        if for_conversation(key) is not None or getting_ready(key):
            return
        if stop.is_set():
            _stood_down(key, stop, began, loaded)
            return
        if not _still_on_screen(key):
            # Another thread was opened while the model loaded: that one is read.
            service.publish(service.CACHE_UPDATE, key, updating=False)
            with _opened_guard:
                _opened_at.pop(_ready_id(key), None)
            logger.info("Model Chain: Conversation+ — a thread was opened: %s; another "
                        "was opened since, so this one is not read",
                        f"the model was loaded in {time.monotonic() - began:.1f} s"
                        if loaded else "the model was up")
            return
        scheduled = rewarm(key, said=OPENING_TEXT)
        if scheduled and stop.is_set():
            # The message came as it was scheduled, after its own sending stopped the
            # others' readings (_others_give_way): it is stopped here.
            mc_llm_cache_update.drop(service.conversation_name(key), mc_llm_cache_update.SENT)
            _stood_down(key, stop, began, loaded)
            return
        if not scheduled and not mc_llm_cache_update.pending(service.conversation_name(key)):
            service.publish(service.CACHE_UPDATE, key, updating=False)
        logger.info("Model Chain: Conversation+ — a thread was opened: %s%s",
                    f"the model was loaded in {time.monotonic() - began:.1f} s, "
                    if loaded else "the model was up, ",
                    "it is read ahead now" if scheduled else "nothing to read ahead")
    except Exception:
        logger.debug("Model Chain: could not get an opened conversation ready", exc_info=True)
    finally:
        with _opened_guard:
            if _opened_now.get(ident) is stop:
                _opened_now.pop(ident, None)


def _stop_openings(key: Key) -> int:
    """Your message in ``key``'s thread: every other Conversation+ thread being got ready
    as it was opened (:func:`_open_ready`) stops (2026-12-21: "Load get interrupted if I
    send a prompt from a different thread than what's loading"). One still waiting for
    the card's turn starts nothing -- the message's reply starts the model -- one whose
    model is starting lets the start finish, since the message needs it too, and none is
    read ahead after it. Its line is put away. How many stopped. Never raises."""
    ident = _ready_id(key)
    try:
        with _opened_guard:
            stopped = [(other, stop) for other, stop in _opened_now.items()
                       if other != ident and not stop.is_set()]
            for other, stop in stopped:
                stop.cancel()
                _opened_at.pop(other, None)
        if not stopped:
            return 0
        import mc_llm_conversation_service as service

        for other, _ in stopped:
            service.publish(service.CACHE_UPDATE, Key(character=other[0], thread_id=other[1]),
                            updating=False)
        logger.info("Model Chain: %s: %d other conversation(s) being got ready as opened "
                    "stopped -- a model's start under way goes on for the message",
                    SENT_WORDS, len(stopped))
        return len(stopped)
    except Exception:
        logger.debug("Model Chain: could not stop the other conversations being got ready",
                     exc_info=True)
        return 0


def _stood_down(key: Key, stop, began: float, loaded: bool) -> None:
    """An opened thread being got ready that a message in another conversation stopped
    (:func:`_stop_openings`): its line put away, unless it was opened again since, and it
    may be got ready again as soon as it is."""
    import mc_llm_conversation_service as service

    ident = _ready_id(key)
    with _opened_guard:
        newer = _opened_now.get(ident) not in (None, stop)
        if not newer:
            _opened_at.pop(ident, None)
    if not newer:
        service.publish(service.CACHE_UPDATE, key, updating=False)
    logger.info("Model Chain: Conversation+ — a thread was opened: %s; a message was sent in "
                "another conversation, so this one is not read",
                f"the model was loaded in {time.monotonic() - began:.1f} s"
                if loaded else "nothing was started for it")


CHECKING_TEXT = "Checking whether to make something…"
"""The status while Conversation+ asks the model whether the message a reply answered
wanted something made, the reply having called no macro (:func:`_plus_check`)."""

CHECK_LIMIT_SECONDS = 90.0
"""The most the check may take, both its tries together: the reply is saved after it."""

CHECK_TEMPERATURE = 0.2
CHECK_TOP_P = 0.9
CHECK_WATCH_SECONDS = 0.25

NONE_FITS = ("Nothing was made: none of your macros makes what was asked. Snapshot as "
             "macro, in the Forge Assistant's ⋯ menu on Txt2Img, Img2Img or WanGP, makes "
             "one.")


def _plus_calls(operation: Operation, plan: dict, whole: str, outcome: str = COMPLETED) -> str:
    """The text a Conversation+ reply is saved as, its calls, the ids its jobs will have,
    and why it made nothing when something was asked of it: kept with the reply in the
    write that saves it, made into jobs once it is saved. Every Conversation+ reply says
    in the log what it called, or that it called nothing, and why when that is known
    (2026-12-09: a reply that called nothing left no line at all). A reply that calls
    nothing when the choice was the model's is followed by the check
    (:func:`_plus_check`). Any other reply is saved as it was written."""
    plan["plus_calls"], plan["plus_ids"], plan["plus_said"] = [], [], ""
    plan["plus_runs"] = {}
    plus = plan.get("plus") or {}
    if not plus.get("plus"):
        return whole
    if plus.get("boxes"):
        # A reply to @bbox is words, the editor under them (mc_plus_boxes).
        import mc_plus_boxes

        return mc_plus_boxes.words_alone(whole)
    if plus.get("inspect"):
        # A reply to @inspect is words, the notes under them (mc_plus_inspect).
        import mc_plus_inspect

        return mc_plus_inspect.words_alone(whole)
    if plus.get("compare"):
        # A reply to @lora.compare is words, the choosing under them (mc_plus_compare):
        # nothing runs until you press it.
        import mc_plus_compare

        return mc_plus_compare.words_alone(whole)
    try:
        import mc_plus
        import mc_plus_jobs

        said = []
        plain = mc_plus.unwrapped(whole)
        if plain != whole:
            logger.info("Model Chain: Conversation+: the reply was written inside JSON, its "
                        "quotes escaped; it was read out of it")
            whole = plain
        # A reply its length limit ended mid-call: that call was cut off, and is never run.
        cut = operation.finish == sessions_length()
        settled, found, notes = mc_plus.settle(whole, mentioned=plus.get("mentioned") or (),
                                               pinned=plus.get("pinned") or "",
                                               words=plus.get("words") or "",
                                               picture=plus.get("picture") or "",
                                               said=said, extra=_object_macros(operation.key),
                                               cut=cut,
                                               drafted=_reply_layout(operation, plan, whole),
                                               chosen=_layout_chosen(operation, plan),
                                               each=_one_each(plus),
                                               frames=bool(plus.get("frames", True)),
                                               shaped=bool(plus.get("shaped", True)))
        for note in notes:
            logger.info("Model Chain: Conversation+: %s", note)
        if plus.get("chained"):
            # The server wrote the calls from your message (mc_plus_chain): a macro's words
            # among them are yours, its draft.
            for call in found:
                call["yours"] = True
        for call in found:
            if call.get("cut") and operation.filled:
                call["filled"] = operation.filled
        if not found:
            logger.info("Model Chain: Conversation+ reply called no macro")
            if operation.filled:
                # The model is not asked whether something was to be made: the question
                # goes after the reply, and there is no room left for it.
                logger.info("Model Chain: Conversation+: the conversation filled the context "
                            "(%s tokens) before the reply ended; the check is not asked",
                            f"{operation.filled:,}")
                said.append(mc_plus_jobs.FILLED_REPLY.format(tokens=f"{operation.filled:,}"))
            elif plus.get("check") and outcome == COMPLETED:
                settled, found, checked = _plus_check(operation, plan, settled)
                if checked:
                    said.append(checked)
        plan["plus_calls"] = found
        plan["plus_ids"] = [mc_plus_jobs.new_id() for _ in found]
        early = getattr(operation, "early", None)
        if early is not None:
            # Calls started as the reply was written keep their jobs (_EarlyCalls).
            plan["plus_ids"] = early.adopt(found, plan["plus_ids"])
        # The bar's Count, a run each with the prompt re-rolled after the first: kept with
        # the reply as its calls' own ids are (2026-12-11: "Count re-rolls the prompt").
        plan["plus_runs"] = mc_plus_jobs.count_runs(operation.key, found, plan["plus_ids"])
        plan["plus_said"] = " ".join(said)
        return settled
    except Exception:
        logger.warning("Model Chain: a Conversation+ reply's calls could not be read",
                       exc_info=True)
        _drop_early(operation, "the reply's calls could not be read")
        plan["plus_calls"], plan["plus_ids"], plan["plus_runs"] = [], [], {}
        return whole


def _one_each(plus: dict) -> tuple:
    """What a reply's calls are written as one call a picture for (:func:`mc_plus_refer.each_of`),
    or nothing."""
    try:
        import mc_plus_refer

        return mc_plus_refer.each_of(plus.get("refer") or {})
    except Exception:
        logger.debug("Model Chain: could not read which pictures go one call each", exc_info=True)
        return ()


def sessions_length() -> str:
    """llama-server's word for a reply its limit ended (mc_llm_sessions.LENGTH_FINISH)."""
    import mc_llm_sessions

    return mc_llm_sessions.LENGTH_FINISH


def _plus_check(operation: Operation, plan: dict, text: str) -> tuple:
    """``(text, calls, said)`` once the model, asked whether the message its reply
    answered wanted something made (:func:`mc_plus.check_question`), has answered:
    the reply with the call it chose added at its end, as a reply's own call is
    written; or the reply as it was, with the sentence the page shows when something
    was asked and nothing could be made.

    Added on 2026-12-09, after the user's second run: asked in plain words for a
    picture, the model said twice that it was making one and wrote no call, and
    nothing was made and nothing said why. The question goes after the reply on the
    wire the reply was written from, so llama-server reads only the question; its
    answer is held to :func:`mc_plus.check_schema`, and asked once more without the
    schema if the server refuses it. Never fails the reply, and Stop ends it."""
    import mc_plus
    import mc_plus_macros

    if getattr(operation, "request", None) is None:
        return text, [], ""
    catalog = mc_plus_macros.catalog()
    logger.info("Model Chain: Conversation+: the model is asked whether your message asked "
                "for something to be made")
    _advance(operation, SAVING, status=CHECKING_TEXT)
    deadline = time.monotonic() + CHECK_LIMIT_SECONDS
    answer, failure, why = _ask_check(operation, _check_request(operation, text, catalog),
                                      deadline)
    if failure == "failed" and time.monotonic() < deadline:
        logger.info("Model Chain: Conversation+: the check was refused with its schema (%s); "
                    "it is asked again without one", _short(why))
        answer, failure, why = _ask_check(
            operation, _check_request(operation, text, catalog, schema=False), deadline)
    if failure == "stopped":
        logger.info("Model Chain: Conversation+: the check was stopped; nothing was made")
        return text, [], ""
    if failure:
        reason = ("it took too long" if failure == "slow" else _short(why)
                  if failure == "full" else "the model failed")
        logger.warning("Model Chain: Conversation+ could not ask the model whether your "
                       "message asked for something to be made (%s); nothing was made",
                       reason if failure == "slow" else _short(why))
        return text, [], ("Nothing was made: the reply called no macro, and asking the "
                          f"model whether it should have did not work ({reason}).")
    decision = mc_plus.read_check(answer, catalog)
    if decision["make"] is None:
        logger.warning("Model Chain: Conversation+: the model's answer to whether your "
                       "message asked for something to be made could not be read; nothing "
                       "was made")
        return text, [], ("Nothing was made: the reply called no macro, and the model's "
                          "answer to whether it should have could not be read.")
    if not decision["make"]:
        logger.info("Model Chain: Conversation+: asked again, the model said your message "
                    "asks for nothing to be made")
        return text, [], ""
    record = decision["macro"]
    if record is None:
        logger.info("Model Chain: Conversation+: asked again, the model said none of your "
                    "macros makes what your message asks for")
        return text, [], NONE_FITS
    fixed = record["prompt"]["mode"] == mc_plus_macros.FIXED
    inputs = {}
    refs = mc_plus.picture_refs(decision["picture"])
    if refs and mc_plus_macros.needs_picture(record):
        inputs["first"] = refs[0]
    elif refs and mc_plus_macros.takes_pictures(record):
        inputs["picture"] = " ".join(refs)
    elif record["kind"] == mc_plus_macros.REF_VIDEO and decision["picture"] == mc_plus.NO_PICTURE:
        inputs["picture"] = mc_plus.NO_PICTURE
    if record["kind"] == mc_plus_macros.REF_VIDEO and (plan.get("plus") or {}).get("frames", True):
        inputs.update(decision["frames"])
    prompt = decision["prompt"] or (plan.get("plus") or {}).get("words") or ""
    text = text.rstrip() + "\n\n" + mc_plus.written(record["name"], prompt, inputs, fixed)
    found = mc_plus.calls(text)
    for call in reversed(found):
        if call["name"] == record["name"]:
            call["checked"] = True
            break
    logger.info("Model Chain: Conversation+: asked again, the model chose @%s; its call "
                "was added to the reply", mc_plus.logged(record["name"]))
    return text, found, ""


def _stopping(operation: Operation) -> bool:
    """Whether Stop has been pressed for ``operation``."""
    cancel = getattr(operation, "cancel", None)
    return bool(operation.stop_requested or (cancel is not None and cancel.is_set()))


def _short(text) -> str:
    """A failure's words for one log line."""
    return " ".join(str(text or "").split())[:200] or "no reason given"


def _check_request(operation: Operation, text: str, catalog, schema: bool = True):
    """The check's request: the wire the reply was written from, the reply, and the
    question -- prefilled, so its slot is not saved over the conversation's, and asked
    with the reply's own effort and no thinking, so that llama-server reads only what
    follows the prompt (:func:`mc_llm_thinking.silent`)."""
    import mc_plus
    import mc_llm_sessions as sessions
    import mc_llm_thinking
    from prompt_master.core.models import draw_seed

    request = operation.request
    wire = [dict(message) for message in request.messages]
    if wire and wire[-1].get("role") == "assistant":
        # A reply begun on the wire (Start reply with, an emotion's line): the
        # reply itself, whole, takes its place.
        wire.pop()
    wire.append({"role": "assistant", "content": str(text or "")})
    wire.append({"role": "user", "content": mc_plus.check_question(catalog)})
    return sessions.ChatRequest(
        messages=wire, needs_vision=request.needs_vision, needs_video=request.needs_video,
        max_tokens=mc_plus.CHECK_TOKENS, seed=draw_seed(), temperature=CHECK_TEMPERATURE,
        top_p=CHECK_TOP_P, conversation=request.conversation, prefilled=True,
        thinking=mc_llm_thinking.silent(getattr(request, "thinking", None)),
        fields=mc_plus.check_format(catalog) if schema else {}, purpose="check")


def _ask_check(operation: Operation, request, deadline: float) -> tuple:
    """``(answer, failure, why)``: the check's answer, or why there is none --
    ``"stopped"`` (Stop was pressed), ``"slow"`` (the deadline passed), ``"full"`` (it is
    longer than the model's context, so it is not asked again) or ``"failed"`` (the
    server's words in ``why``)."""
    import mc_llm_sessions as sessions

    token = sessions.Cancellation()
    done = threading.Event()

    def watch():
        while not done.wait(CHECK_WATCH_SECONDS):
            if _stopping(operation) or time.monotonic() >= deadline:
                token.cancel()
                return

    threading.Thread(target=watch, name="mc-plus-check", daemon=True).start()
    answer, failure, why = "", "", ""
    try:
        for event in sessions.conversation(request, token):
            if event.kind == sessions.DONE:
                answer = event.text or ""
            elif event.kind == sessions.FAILED:
                failure, why = ("full" if sessions.overfull(event) else "failed",
                                event.text or "")
            elif event.kind == sessions.CANCELLED:
                failure = "stopped" if _stopping(operation) else "slow"
    except Exception as exc:
        failure, why = "failed", str(exc)
    finally:
        done.set()
    return answer, failure, why


def _object_macros(key: Key) -> list:
    """The thread's macros of objects (``@object.info``) and Conversation+'s own tools
    (:mod:`mc_plus_tools`), callable by name though no list has them. Never raises."""
    import mc_plus_tools

    tools = mc_plus_tools.records()
    try:
        import mc_plus_objects

        return mc_plus_objects.temporaries(key) + tools
    except Exception:
        logger.debug("Model Chain: could not read a thread's macros of objects", exc_info=True)
        return tools


def _your_pictures(key: Key, history) -> list:
    """``@image.N`` for each picture the message a reply answers carried -- its first
    and every later one (``Message.more_images``), videos left out -- first to last, then
    each its words name (*my last image*, :func:`mc_plus_refer.read`); empty when it
    carried and named none. Never raises."""
    try:
        import mc_plus

        history = list(history or [])
        for at in range(len(history) - 1, -1, -1):
            message = history[at]
            if getattr(message, "role", "") != "user":
                continue
            records = [str(getattr(message, "image_path", "") or "")]
            records += [str(entry.get("path") or "")
                        for entry in getattr(message, "more_images", None) or ()
                        if isinstance(entry, dict)]
            records = [record for record in records
                       if record and not mc_plus._is_video_record(record)]
            own = []
            if records:
                numbers = mc_plus.number_pictures(key, records)
                own = ["@image.%d" % numbers[record] for record in records if record in numbers]
            return own + [word for word in _words_name(key, history, at) if word not in own]
        return []
    except Exception:
        logger.debug("Model Chain: could not read the pictures a message carried", exc_info=True)
        return []


def _words_name(key: Key, history, at: int) -> list:
    """The pictures message ``at``'s words name (:func:`mc_plus_refer.read`), or none."""
    try:
        import mc_plus_refer

        return list(mc_plus_refer.read(key, history, at, default=False).get("pictures") or [])
    except Exception:
        logger.debug("Model Chain: could not read the pictures a message names", exc_info=True)
        return []


def _plus_jobs(operation: Operation, plan: dict) -> None:
    """Make the jobs of a saved Conversation+ reply. Never fails the reply."""
    if not plan.get("plus_ids"):
        return
    try:
        import mc_plus_jobs

        mc_plus_jobs.create(operation.key, plan["plus_calls"], plan["plus_ids"],
                            runs=plan.get("plus_runs") or {}, **_jobs_context(operation, plan))
    except Exception:
        logger.warning("Model Chain: a Conversation+ reply's jobs could not be made",
                       exc_info=True)
        # Those started as it was written are no saved reply's now.
        _drop_early(operation, "the reply's jobs could not be made")


def _jobs_context(operation: Operation, plan: dict) -> dict:
    """What every job of a Conversation+ reply is made with (:func:`mc_plus_jobs.create`,
    :func:`mc_plus_jobs.start_early`), from the reply's plan."""
    import mc_plus

    plus = plan.get("plus") or {}
    given = ""
    for message in reversed(list(plan.get("history") or [])):
        if getattr(message, "role", "") == "user" and getattr(message, "image_path", ""):
            record = message.image_path
            # A video is not a picture a macro can be given (mc_llm_media).
            if not mc_plus._is_video_record(record):
                given = "@image.%d" % mc_plus.number_pictures(operation.key, [record])[record]
            break
    return {"named": plus.get("named") or (),
            "ask_first": mc_plus.state(operation.key)["ask_first"], "given": given,
            "pictures": _your_pictures(operation.key, plan.get("history")),
            "offered": (plus.get("refer") or {}).get("default"),
            "wildcards": plus.get("wildcards") or [], "bbox": bool(plus.get("bbox")),
            "loras": _thread_loras(operation.key, plan.get("history"))}


def _thread_loras(key: Key, history) -> dict:
    """What the thread's ``@forge.lora`` add to each macro now (:func:`mc_plus_loras.layer`),
    or ``{}``. Never raises: a reply's jobs run with their macros' own LoRAs then."""
    try:
        import mc_plus_loras

        return mc_plus_loras.layer(key, history)
    except Exception:
        logger.warning("Model Chain: the LoRAs a thread adds to its macros could not be read; "
                       "its jobs run with their macros' own", exc_info=True)
        return {}


def _update_cache_after(operation: Operation, plan: dict, whole: str) -> None:
    """After a reply: make the next message cheap, while this one is read aloud.

    **Your next message would not fit.** The thread's window moves now, before
    you have written it (:func:`mc_llm_window.lookahead`), and the conversation
    is read again under it in the background (:mod:`mc_llm_cache_update`): the
    read that used to come between your message and its first word -- 33
    seconds on the Intel Arc for a 3,300-token window, on about every second
    message of a long thread (2026-11-09). A message sent while it reads waits
    for what is left of it, never longer than before.

    **A reply started from a line on the wire.** Read again as it was saved. An
    emotion that steers as the start of the reply (mc_llm_emotions.PREFILL)
    leaves llama-server's cache holding its line before the reply, which the
    next prompt does not have: without this the next message would read the
    whole reply again before its first word. Words of yours
    (:mod:`mc_llm_start_with`) are in the saved reply, so the cache already
    agrees up to them; it is read again all the same, which costs a token where
    they agree and makes good whatever was read differently where the model's
    words joined yours. An emotion in the system prompt needs nothing: the
    prompt is the same for the next message.
    """
    try:
        # A count's replies are each written from the conversation as it stood at
        # your message: the window waits until the last of them, or each would read
        # the whole conversation again (2026-12-17).
        if not operation.count_left and _look_ahead(operation.key, plan):
            return
    except Exception:
        logger.debug("Model Chain: could not look ahead at this conversation's window",
                     exc_info=True)
    if not plan.get("prefilled"):
        return
    try:
        import mc_llm_cache_update

        reasoning = operation.reasoning
        mc_llm_cache_update.schedule(operation.key,
                                     lambda: _cache_request(plan, whole, reasoning))
    except Exception:
        logger.debug("Model Chain: could not start the cache update", exc_info=True)


def _look_ahead(key: Key, plan: dict) -> bool:
    """Whether the window had to move for your next message, and the thread is
    being read again under it. Only with a server running: with none there is no
    cache to keep, and the next message's own window decides."""
    import mc_llm_cache_update
    import mc_llm_conversation_service as service

    if not mc_llm_cache_update.warm():
        return False
    conversation, _ = store_module.read(service.chats(), key)
    history = list(conversation.messages)
    if not history:
        return False
    state = _thread_state(key)
    _, reasoning = _thinking_for(state, key)
    window, _, _ = _windowed(key, history, plan["character"], plan["persona"],
                             reply_limit=plan.get("reply_tokens") or _reply_tokens(
                                 state.values if state is not None else _generation_of(key)),
                             every=bool(plan.get("every_picture")),
                             emotion=_emotion_of(key), steer=_emotion_mode(), ahead=True,
                             reasoning=reasoning, carried=_next_carries(key, history, plan))
    if not window.moved:
        return False
    mc_llm_cache_update.schedule(key, lambda: _thread_request(key))
    return True


def _next_carries(key: Key, history, plan: dict) -> tuple:
    """What the next message of a Conversation+ thread is expected to bring with it besides
    its words: the notes of what is in play, and the guides of the macros in use or those
    the message just answered had, whichever are longer -- the same macro is most likely
    asked for again. Nothing for any other thread. Never raises."""
    from prompt_master.chat.history import USER, Message

    if not _plus_key(key) or _learn(key):
        return ()
    try:
        import mc_plus

        waiting = list(history) + [Message(role=USER, versions=[NEXT_MARK])]
        notes = str(_as_sent(key, waiting)[-1].text or "").replace(NEXT_MARK, "").strip()
        had = str((plan.get("plus") or {}).get("guides") or "")
        return notes, max(had, mc_plus.next_guides(key, waiting), key=len)
    except Exception:
        logger.debug("Model Chain: could not read what the next message will carry",
                     exc_info=True)
        return ()


def _cache_request(plan: dict, whole: str, thought: str = ""):
    """The conversation as it now stands, ending on the reply: the request the
    cache update makes. Built on its thread, because pictures are read off disk."""
    from prompt_master.chat.history import ASSISTANT, Message
    from prompt_master.chat.prompt import build, needs_vision

    import mc_llm_conversation_service as service
    import mc_llm_sessions as sessions

    every = bool(plan.get("every_picture"))
    history = list(plan.get("history") or []) + [Message(role=ASSISTANT, versions=[whole])]
    character, persona = plan["character"], plan["persona"]
    tokens = plan.get("reply_tokens") or _reply_tokens({})
    thinking = dict(plan.get("thinking") or {})
    reasoning = dict(plan.get("reasoning") or {})
    if thinking and reasoning is not None and thought:
        import mc_llm_thinking

        reasoning[mc_llm_thinking.digest(whole)] = thought
    window, extra, _ = _windowed(plan["key"], history, character, persona, reply_limit=tokens,
                                 every=every, emotion=plan.get("emotion") or "",
                                 steer=plan.get("emotion_mode") or _SYSTEM, persist=False,
                                 reasoning=reasoning if thinking else None)
    wire = _video_wire(build(character, persona, _sent(history, window, every, plan["key"]),
                             context_size=plan.get("context_size") or _context_of(plan["key"]),
                             reply_tokens=tokens, every_picture=every, system_extra=extra,
                             trim=False))
    asked = plan["request"]
    return sessions.ChatRequest(messages=_with_thinking(wire, reasoning if thinking else {}),
                                needs_vision=needs_vision(wire),
                                needs_video=_carries_video(wire),
                                temperature=asked.temperature, top_p=asked.top_p,
                                max_tokens=1, seed=asked.seed,
                                conversation=service.conversation_name(plan["key"]),
                                thinking=thinking, saved=not _learn(plan["key"]))


def reply_receipt(operation_id: str) -> str:
    """The receipt id one operation's *reply* is written under.

    Suffixed rather than shared, because an operation can write twice: the
    acceptance (a user turn, or a branch) and the completion. Both go into the
    same file's receipt list and a shared id would make the second look like a
    retry of the first.
    """
    return f"{operation_id}#reply"


def _keep_reasoning(conversation, whole: str, reasoning: str) -> None:
    """Keep a reply's reasoning with it, in the write that saves it. Never
    fails the write: a reply without its thinking is still the reply."""
    try:
        import mc_llm_thinking

        mc_llm_thinking.keep(conversation, whole, reasoning)
    except Exception:
        logger.debug("Model Chain: could not keep a reply's thinking", exc_info=True)


def _commit(operation: Operation, plan: dict, whole: str) -> int:
    """Write the reply into the conversation it was accepted against. Guarded.

    ``expected`` is the revision at *acceptance*, not the revision now. That is
    the completion guard: if anything landed in between, this raises and the
    reply goes to recovery rather than over the top of whatever arrived.
    """
    import mc_llm_conversation_service as service

    store = service.chats()
    # A distinct receipt id for the *reply*, because an operation writes twice
    # and both writes land in a file that remembers operation ids. A branching
    # regenerate creates the branch under the command's own id; if the reply
    # were committed under that id too, the transaction would find the branch's
    # receipt, answer "already applied" and write nothing -- a reply silently
    # lost to its own operation's earlier step.
    receipt = Receipt(operation_id=reply_receipt(operation.operation_id),
                      action=operation.action, payload_digest="")

    def change(conversation):
        from prompt_master.chat.history import ASSISTANT

        index, kind = operation.target_index, operation.target_kind
        if kind == APPEND:
            if index != len(conversation.messages):
                raise store_module.StaleRevision(int(conversation.revision or 0))
            conversation.append(ASSISTANT, whole)
        elif kind == VERSION:
            if not 0 <= index < len(conversation.messages):
                raise store_module.StaleRevision(int(conversation.revision or 0))
            message = conversation.messages[index]
            if message.role != ASSISTANT or len(message.versions) != operation.target_version:
                raise store_module.StaleRevision(int(conversation.revision or 0))
            message.add_version(whole)
        else:
            if not 0 <= index < len(conversation.messages):
                raise store_module.StaleRevision(int(conversation.revision or 0))
            message = conversation.messages[index]
            if message.role != ASSISTANT \
                    or not 0 <= operation.target_version < len(message.versions):
                raise store_module.StaleRevision(int(conversation.revision or 0))
            message.active = operation.target_version
            message.text = whole
        _keep_reasoning(conversation, whole, operation.reasoning)
        if plan.get("plus_ids"):
            import mc_plus

            mc_plus.keep_jobs(conversation, whole, list(plan["plus_ids"]) + [
                run for runs in (plan.get("plus_runs") or {}).values() for run in runs])
        if plan.get("plus_said"):
            import mc_plus

            mc_plus.keep_note(conversation, whole, plan["plus_said"])
        conversation.retitle()
        return True

    def unchanged(conversation, raw, current):
        from prompt_master.chat.history import fingerprint

        if operation.accepted_fingerprint and fingerprint(raw) != operation.accepted_fingerprint:
            # Same revision, different bytes: something wrote this file without
            # going through the service. The reply is not written over it.
            raise store_module.StaleRevision(current)

    committed = store_module.transaction(store, operation.key, operation.accepted_revision,
                                         change, receipt=receipt, allow_busy=True,
                                         guard=unchanged)
    return committed.revision


def _remember(operation: Operation, whole: str, outcome: str) -> None:
    """Record what this operation produced, for whoever wants to speak it.

    Read by both views and consumed by neither (7.8). ``auto_speech_owner_page``
    is the page that asked, so exactly one window starts playing automatically
    and the others show "Playing in another window" with a Stop that works.
    """
    with _guard:
        _completions[operation.operation_id] = Completion(
            operation_id=operation.operation_id, character=operation.key.character,
            thread_id=operation.key.thread_id, final_text=whole,
            speech_turn_id=operation.speech_turn_id, status=outcome,
            auto_speech_owner_page=operation.page_id if outcome == COMPLETED
            and not operation.stop_requested else "")
        for key in [key for key, found in _completions.items()
                    if time.time() - found.at > RECOVERY_TTL]:
            _completions.pop(key, None)


def _release(operation: Operation) -> None:
    import mc_llm_conversation_service as service

    try:
        store_module.release(service.chats(), operation.key, operation.operation_id)
    except Exception:
        logger.debug("Model Chain: could not release the conversation claim", exc_info=True)


# --------------------------------------------------------------------------- #
# Stop
# --------------------------------------------------------------------------- #


def stop(operation_id: str) -> bool:
    """Cancel one operation. Harmless when repeated, or when it has finished.

    Sets the operation's own :class:`mc_llm_sessions.Cancellation`, which is
    exactly what the Stop button set before -- the difference is that the token
    now belongs to the operation rather than to a Gradio generator, so closing
    the generator does not cancel anything and Stop does not depend on one
    being open.
    """
    import mc_llm_conversation_service as service

    with _guard:
        operation = _operations.get(str(operation_id or ""))
        if operation is None:
            return False
        already = operation.phase in TERMINAL
        operation.stop_requested = True
    if already:
        _quiet(operation)
        return True
    try:
        operation.cancel.cancel()
    except Exception:
        logger.debug("Model Chain: could not cancel a reply", exc_info=True)
    _quiet(operation)
    _advance(operation, STOPPING)
    service.publish(service.SPEECH_STATE, operation.key,
                    operation_id=operation.operation_id, playing=False, reason="stopped")
    return True


def _quiet(operation: Operation) -> None:
    """Stop this operation's audio, wherever it had got to."""
    turn = operation.turn
    if turn is None:
        return
    try:
        if getattr(turn, "busy", False):
            turn.cancel("stopped")
    except Exception:
        logger.debug("Model Chain: could not stop this reply's audio", exc_info=True)


def stop_for(key: Key) -> bool:
    operation = for_conversation(key)
    return stop(operation.operation_id) if operation is not None else False


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #


def _ops_folder() -> Path | None:
    try:
        import mc_llm_paths

        folder = Path(mc_llm_paths.app_paths().chats) / ".v2" / "ops"
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    except Exception:
        logger.debug("Model Chain: could not open the operations folder", exc_info=True)
        return None


def checkpoint(operation: Operation, text: str) -> bool:
    """Write down what a running reply holds. Never a conversation write.

    A checkpoint does not touch the chat file and does not move the revision,
    which is what makes it safe to take while another window is reading. What
    it buys is that a restart can show the person the reply that was in flight
    rather than nothing at all -- bounded by the interval, so at most one
    second of tokens is ever lost.
    """
    folder = _ops_folder()
    if folder is None:
        return False
    try:
        from prompt_master.core.config import atomic_write_json

        atomic_write_json(folder / f"{operation.operation_id}.json",
                          {"operation_id": operation.operation_id,
                           "character": operation.key.character,
                           "thread_id": operation.key.thread_id,
                           "action": operation.action,
                           "target_index": operation.target_index,
                           "target_kind": operation.target_kind,
                           "target_version": operation.target_version,
                           "accepted_revision": operation.accepted_revision,
                           "opening": operation.opening,
                           "text": text, "at": time.time()})
        return True
    except Exception:
        logger.debug("Model Chain: could not write a reply checkpoint", exc_info=True)
        return False


def _forget_checkpoint(operation: Operation) -> None:
    folder = _ops_folder()
    if folder is None:
        return
    try:
        (folder / f"{operation.operation_id}.json").unlink(missing_ok=True)
    except OSError:
        logger.debug("Model Chain: could not remove a reply checkpoint", exc_info=True)


def interrupted() -> list:
    """Checkpoints left by a process that did not finish. Never auto-resumed.

    Read at startup and offered; nothing here regenerates, resends or speaks
    anything. A reply the machine was in the middle of when it was restarted is
    a reply the person decides about.
    """
    folder = _ops_folder()
    if folder is None:
        return []
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            data["phase"] = INTERRUPTED
            data["status"] = PHASE_TEXT[INTERRUPTED]
            found.append(data)
    return found


def clear_interrupted(operation_id: str) -> None:
    folder = _ops_folder()
    if folder is None:
        return
    try:
        (folder / f"{str(operation_id or '')}.json").unlink(missing_ok=True)
    except OSError:
        logger.debug("Model Chain: could not clear an interrupted reply", exc_info=True)


# --------------------------------------------------------------------------- #
# Recovery
# --------------------------------------------------------------------------- #


def _reserve_recovery() -> bool:
    """Whether there is room to preserve a result before work is accepted."""
    with _guard:
        if len(_unresolved) >= MAX_RECOVERY:
            return False
        return sum(item.size for item in _unresolved.values()) < MAX_RECOVERY_BYTES


def _keep(operation: Operation, text: str, reason: str) -> None:
    with _guard:
        _unresolved[operation.operation_id] = Unresolved(
            operation_id=operation.operation_id, character=operation.key.character,
            thread_id=operation.key.thread_id,
            accepted_revision=operation.accepted_revision, text=text,
            target_index=operation.target_index, target_kind=operation.target_kind,
            reason=reason)


def resolve(operation_id: str, decision: str) -> dict:
    """What the person chose for an unsaved result: discard, or a new branch.

    "Save as new branch" builds from the *captured* context and the result,
    never from the conversation as it is now -- the conversation is exactly
    what changed, and branching from it would put the reply under messages it
    was not answering.
    """
    import mc_llm_conversation_service as service

    with _guard:
        item = _unresolved.get(str(operation_id or ""))
    if item is None:
        raise service.Refused(service.NOT_FOUND, "There is no unsaved reply by that name.")
    if decision == "discard":
        with _guard:
            _unresolved.pop(item.operation_id, None)
        return {"ok": True, "discarded": True}
    if decision != "branch":
        raise service.Refused(service.INVALID_INPUT, "Choose save or discard.")

    from prompt_master.chat.history import ASSISTANT

    store = service.chats()
    key = Key(character=item.character, thread_id=item.thread_id)
    source, _ = store_module.read(store, key)
    index = min(max(item.target_index - 1, -1), len(source.messages) - 1)
    identifier = store.new(key.character).identifier
    made = Key(character=key.character, thread_id=identifier)

    def build():
        branched = source.branch(index, identifier)
        branched.append(ASSISTANT, item.text)
        return branched

    committed = store_module.create(store, made, build)
    with _guard:
        _unresolved.pop(item.operation_id, None)
    service.publish(service.THREAD_CREATED, made, revision=committed.revision)
    return {"ok": True, "resulting_conversation": {"character": made.character,
                                                   "thread_id": made.thread_id},
            "revision": committed.revision}


# --------------------------------------------------------------------------- #
# Helpers carried over from the panel, unchanged in behaviour
# --------------------------------------------------------------------------- #


def _character(who: str):
    from prompt_master.chat.characters import Character, CharacterStore

    import mc_llm_paths

    try:
        return CharacterStore.from_paths(mc_llm_paths.app_paths()).load(who) if who \
            else Character(name="")
    except Exception:
        logger.debug("Model Chain: could not load the character %s", who, exc_info=True)
        return Character(name=who or "")


def _persona():
    from prompt_master.chat.characters import load_persona

    import mc_llm_paths

    try:
        return load_persona(mc_llm_paths.app_paths())
    except Exception:
        from prompt_master.chat.characters import Persona

        logger.debug("Model Chain: could not read the persona", exc_info=True)
        return Persona()


def _video_refusal() -> str:
    """Why a video cannot be sent to the model as it is set up, or ``""``."""
    try:
        import mc_llm_video

        return mc_llm_video.refusal()
    except Exception:
        logger.debug("Model Chain: could not ask whether the model reads video", exc_info=True)
        return "Whether the model running reads video could not be found out."


def _video_wire(wire):
    """The request with each clip in the part llama-server reads video from
    (:func:`mc_llm_video.as_video_parts`): every prompt a thread builds goes
    through here, so its replies, its cache updates and its look-ahead send
    the same."""
    try:
        import mc_llm_video

        return mc_llm_video.as_video_parts(wire)
    except Exception:
        logger.debug("Model Chain: could not put a clip in its part", exc_info=True)
        return wire


def _carries_video(wire) -> bool:
    try:
        import mc_llm_video

        return mc_llm_video.carries_video(wire)
    except Exception:
        return False


def _frames_in(wire) -> int:
    try:
        import mc_llm_video

        return mc_llm_video.frames_in(wire)
    except Exception:
        return 0


def _sees() -> bool:
    try:
        import mc_llm_runtime

        return bool(mc_llm_runtime.config().sees)
    except Exception:
        logger.debug("Model Chain: could not read the vision configuration", exc_info=True)
        return True


def _context_of(key: Key | None) -> int:
    """The context a request of ``key``'s runs at: Learn's own for Learn's conversation
    (:func:`_learn_context`, a start of its own), the model's own (:func:`_context_size`)
    for every other thread."""
    if key is not None and _learn(key):
        asked = _learn_context(key)
        if asked:
            import mc_llm_runtime

            try:
                return int(mc_llm_runtime.runtime.context_for(asked))
            except Exception:
                logger.debug("Model Chain: could not ask what Learn's start runs at",
                             exc_info=True)
                return asked
    return _context_size()


def _context_size() -> int:
    """The model's own context: what every thread but Learn's runs at."""
    import mc_llm_chat_panel

    return mc_llm_chat_panel._context_size()


def _with_pictures(messages, every_picture: bool = False, sight: int = 0):
    import mc_llm_chat_panel

    return mc_llm_chat_panel._with_pictures(messages, every_picture, sight)


def _sent(history, window, every: bool, key: Key | None = None, spent: bool = False,
          draws=None):
    """What a request sends of ``history``: the messages from the window's start
    (``window`` is :class:`mc_llm_window.Plan`), the pictures in view read back
    off disk and those out of view left out. In a Conversation+ thread each of
    your messages with a picture begins with the picture's number (:mod:`mc_plus`).
    A video goes with your last message alone; every other is what the character
    wrote down about it (:func:`_as_sent`) -- and so is that one when ``spent``,
    for the prompt your next message will begin with. ``draws``: the lines your last
    message's wildcards are read with instead of its own -- a re-rolled prompt's."""
    history = list(history)
    if key is not None:
        try:
            import mc_plus

            history = mc_plus.labelled(key, history)
        except Exception:
            logger.debug("Model Chain: could not number a Conversation+ thread's pictures",
                         exc_info=True)
        history = _as_sent(key, history, spent=spent, draws=draws)
    return _with_pictures(history[window.front:], every,
                          max(int(getattr(window, "sight", 0) or 0) - window.front, 0))


def _as_sent(key: Key, history, spent: bool = False, draws=None):
    """``history`` with each video as the thread's prompts send it
    (:func:`mc_llm_media.as_sent`), and in a Conversation+ thread each wildcard your
    messages name as the line it drew (:func:`mc_plus.drawn_history`; ``draws`` for
    your last message's instead, a re-rolled prompt's), each reply's result lines
    without a run's size and seed (:func:`mc_plus.without_specs`): every prompt the thread builds
    goes through here -- its replies, its window, its cache updates, its meter -- so
    they all begin the same, and llama-server's cache of one serves the next. Never
    raises."""
    try:
        import mc_plus

        history = mc_plus.drawn_history(key, history, last=draws)
    except Exception:
        logger.debug("Model Chain: could not put a message's wildcard lines in their place",
                     exc_info=True)
        history = list(history)
    try:
        # A reply's result lines without the size and seed a run was made at, which
        # replies saved before 2026-12-12 said: "If I don't ever ask about the seed, the
        # model should never put it into the history of my conversation".
        history = mc_plus.without_specs(key, history)
    except Exception:
        logger.debug("Model Chain: could not read a reply's result lines without their seeds",
                     exc_info=True)
    try:
        import mc_plus_loras

        # Each @forge.lora said as what it did (2026-12-11).
        history = mc_plus_loras.as_sent(key, history)
    except Exception:
        logger.debug("Model Chain: could not put a message's LoRAs in their place",
                     exc_info=True)
    try:
        import mc_plus_objects

        # Your last message's objects read, every earlier one's a line (2026-12-11).
        history = mc_plus_objects.as_sent(key, history, spent=spent)
    except Exception:
        logger.debug("Model Chain: could not put a message's objects in their place",
                     exc_info=True)
    try:
        import mc_llm_media

        history = mc_llm_media.as_sent(key, history, spent=spent)
    except Exception:
        logger.debug("Model Chain: could not put a video's description in its place",
                     exc_info=True)
        history = list(history)
    try:
        import mc_llm_picture_notes
        import mc_llm_window

        # Under *Only with its message* (2026-12-15) each earlier picture as its note,
        # and in every thread what @deepvision found, where it was found.
        once = _picture_mode(key) == mc_llm_window.ONCE
        return mc_llm_picture_notes.as_sent(key, history, spent=spent, once=once)
    except Exception:
        logger.debug("Model Chain: could not put a picture's note in its place",
                     exc_info=True)
        return list(history)


def _ends_on_reply(history) -> bool:
    """Whether ``history`` ends on a reply (:func:`mc_llm_media.ends_on_reply`)."""
    history = list(history or ())
    return bool(history) and getattr(history[-1], "role", "") == "assistant"


def _is_video(message) -> bool:
    try:
        import mc_llm_media

        return mc_llm_media.is_video(message)
    except Exception:
        return False


def _every_picture(key=None) -> bool:
    """Whether the thread's requests carry every picture or the newest: its own
    choice, else Setup's *Show the model every picture* -- read at the moment of
    the reply (mc_llm_window.sees_every). Never in a Conversation+ thread
    (:func:`_picture_mode`)."""
    import mc_llm_window

    if key is not None and getattr(key, "valid", True):
        try:
            return _picture_mode(key) == mc_llm_window.EVERY
        except Exception:
            logger.debug("Model Chain: could not read which pictures a thread shows",
                         exc_info=True)
    import mc_llm_vision

    return mc_llm_vision.every_picture()


def _picture_mode(key: Key, window=None) -> str:
    """How the thread's requests carry its pictures (mc_llm_window.PICTURE_CHOICES):
    its own choice, else Setup's default -- and in a Conversation+ thread always
    *Only with its message*, whatever either says (2026-12-19: "I need to override the
    everything or last setting"). There an earlier picture or video is its number, and
    what the model needs of one -- your last attachments, what the last reply answered
    and made, what your words name, a lookup -- comes as notes in play
    (mc_llm_picture_notes.as_sent); a raw picture sent again would only fill the cache.
    ``window``: the thread's, when the caller holds it."""
    import mc_llm_window

    if _plus_key(key):
        return mc_llm_window.ONCE
    if window is None:
        window = mc_llm_window.for_thread(key.character, key.thread_id)
    return mc_llm_window.mode(window)


def _plus_key(key) -> bool:
    """Whether ``key`` names a Conversation+ thread (mc_plus.is_plus); never raises."""
    try:
        import mc_plus

        return mc_plus.is_plus(key)
    except Exception:
        return False


def _spoken_tail(whole: str, opening: str) -> str:
    import mc_llm_chat_panel

    return mc_llm_chat_panel._spoken_tail(whole, opening)


def _last_reply(conversation, index) -> int:
    from prompt_master.chat.history import ASSISTANT

    try:
        index = int(index)
    except (TypeError, ValueError):
        index = -1
    if index >= 0:
        return index
    return conversation.last_index(ASSISTANT)


def _whole(value, *fallbacks) -> int:
    for candidate in (value,) + fallbacks:
        try:
            return int(float(candidate))
        except (TypeError, ValueError):
            continue
    return 0


def _fraction(value, *fallbacks) -> float:
    for candidate in (value,) + fallbacks:
        try:
            return float(candidate)
        except (TypeError, ValueError):
            continue
    return 0.0
