"""Conversation+'s jobs: the calls a reply makes, run in Forge and WanGP, and what they made.

A reply of a Conversation+ thread (:mod:`mc_plus`) that calls macros has one job a call,
made when the reply is saved and kept with it (``plus_jobs`` in the conversation's
``extra``, by the digest of the reply's text). A job is:

``proposed``     the model chose the macro itself and the thread asks first (B): a card
                 waits for Run, where its prompt can be changed, or Dismiss;
``queued``       waiting for its lane, or for an earlier call of the same reply;
``writing``      the refine pass (C): the model, given the macro's guide now, writes the
                 final prompt from its draft -- the guide never stays in the thread;
``running``      in Forge (Txt2Img, Img2Img) or in WanGP, through Mini Paint NEO;
``done``, ``failed``, ``cancelled``, ``dismissed``, ``not_started`` -- over. A job whose
input was another call's picture that was never made is ``not_started``.

**Two lanes.** Forge's jobs run one at a time, as Generate does (its own queue lock is
taken for each), and so do WanGP's; a picture is never held up behind a four-minute
video. The calls of one reply run in the order they were written: a later call waits
until every earlier one is over, so "make a picture, then animate it" animates the
picture that was made.

**What a job made** is written into its reply once it is over: its call's prompt as it
ran, and a line after the call saying what came of it -- ``[@image.7 made by
@krea.portrait]`` -- which is what the model reads back from then on. The write waits
while a reply is being written into the thread, and is made once (a receipt per job).
A picture a job made is kept whole in ``plus-outputs`` and numbered in its thread like a
picture of yours, ``@image.N``; a video is numbered ``@video.N`` and stays where WanGP
put it, read back through Mini Paint NEO for its card (``output_files``), which answers
only files in WanGP's outputs.

Nothing here logs a prompt, a path or a picture: lines name macros, which are the
user's choices from a list, states and counts.
"""

from __future__ import annotations

import atexit
import copy
import logging
import math
import os
import re
import secrets
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

FILE_NAME = "plus-jobs.json"
OUTPUTS_DIRNAME = "plus-outputs"
MAX_KEPT = 2000
"""Job records kept in memory and in the one file every change writes whole. An older one
has a file of its own, read when a thread shows it (:mod:`mc_plus_old_jobs`)."""
REBUILD_WAIT_SECONDS = 20.0
"""How long after the start the records lost before 2026-12-24 are made again."""

PROPOSED = "proposed"
QUEUED = "queued"
WRITING = "writing"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
DISMISSED = "dismissed"
NOT_STARTED = "not_started"
STATES = (PROPOSED, QUEUED, WRITING, RUNNING, DONE, FAILED, CANCELLED, DISMISSED, NOT_STARTED)
OVER = (DONE, FAILED, CANCELLED, DISMISSED, NOT_STARTED)
ACTIVE = (QUEUED, WRITING, RUNNING)
STATE_TEXT = {
    PROPOSED: "Waiting for Run",
    QUEUED: "Queued",
    WRITING: "Writing its prompt…",
    RUNNING: "Running…",
    DONE: "Done",
    FAILED: "Failed",
    CANCELLED: "Cancelled",
    DISMISSED: "Not run",
    NOT_STARTED: "Not started",
}

FORGE = "forge"
WANGP = "wangp"
UPSCALE = "upscale"
"""``@upscale``'s own lane (:mod:`mc_plus_upscale`): it waits for a graphics card by itself
(:mod:`mc_seedvr2_queue`), whichever comes free, so it stands in neither queue."""
QUICK = "quick"
"""The lane of ``@edit`` (:mod:`mc_plus_edit`), and of ``@concatenate`` (:mod:`mc_plus_concatenate`)
where it upscales nothing: they need no graphics card, so nothing on one holds them. ``@mask`` stands with the upscales, whose line for a card it waits in (:mod:`mc_sam2`), and here
where Settings has it on the processor."""
CONCATENATE = "concatenate"
WORDED_TARGETS = ("edit", "mask", CONCATENATE)
TOOL_TARGETS = (UPSCALE,) + WORDED_TARGETS
LANES = (FORGE, WANGP, UPSCALE, QUICK)

WROTE_REPLY = "reply"
WROTE_REFINE = "refine"
WROTE_FIXED = "fixed"
"""Where a job's prompt was first written: in its reply's own call, by the refine pass
with the macro's guide, or not at all (a fixed prompt). A job from before this was
kept is read by :func:`wrote`."""

CUT_CALL = ("The reply reached its length limit before this call was finished, so it was not "
            "run. Raise Reply length in ⚙ Settings, then Retry the reply.")
"""A call the reply's limit cut off (``mc_plus.settle``'s ``cut``): never run, its card
says why."""
CUT_PROMPT = ("The model reached its length limit ({tokens} tokens) while writing this "
              "prompt, so it was not run.")
"""A card's prompt the refine pass or a re-roll was writing when its limit ended it."""

FILLED_CALL = ("The conversation filled the model's context ({tokens} tokens) before this call "
               "was finished, so it was not run. Raise the context in LLM Studio → Setup, then "
               "Retry the reply.")
"""A call cut off because the conversation filled the context, whatever Reply length says
(2026-12-24: the card said to raise Reply length, which changed nothing: the prompt was
16,102 tokens of 16,384)."""
FILLED_REPLY = ("The conversation filled the model's context ({tokens} tokens) before the reply "
                "was finished. Raise the context in LLM Studio → Setup, then Retry the reply.")
"""Why a reply the context cut off made nothing, where its cards would be."""
FILLED_PROMPT = ("The conversation filled the model's context ({tokens} tokens) while the model "
                 "was writing this prompt, so it was not run. Raise the context in LLM Studio → "
                 "Setup.")
"""A card's prompt cut off the same way."""


NOT_YOUR_WORDS = ("Its prompt could not be written, so it was not run: {why}. Again tries "
                  "it once more.")
"""A call the reply did not make, when the refine pass cannot write its prompt: your
message is never a prompt itself (2026-12-24: "give me ten images of ..." ran as one, and
made a picture of ten pictures)."""


def _cut_prompt(filled: int) -> str:
    """Why a card's prompt was cut off: the context, ``filled`` tokens, or its limit."""
    return (FILLED_PROMPT.format(tokens=f"{filled:,}") if filled
            else CUT_PROMPT.format(tokens=f"{REFINE_TOKENS:,}"))

REROLL_READING = "Re-rolling its prompt: setting the conversation aside, reading it up to this call…"
REROLL_WRITING = "Re-rolling its prompt: writing it again…"
REROLL_WAITING = "Waiting to re-roll its prompt…"
FIXED_ONCE = "Its macro always runs the prompt it was given, so Reroll ran it once."
"""A rerolled run's line while its prompt waits to be written (:func:`_roll`): behind the
reply being written, or behind the passes before it."""
ROLL_POLL_SECONDS = 0.5
"""How often a roller looks again whether its conversation is free to be read."""
"""What a re-rolled job's card says while its prompt is written again: the
conversation's cache is set aside for the thread as it was at the call, which
llama-server reads -- how far, once it says -- and then the prompt is written with a
new seed. The conversation is brought back after it, on the status line
(:data:`mc_llm_cache_update.RESTORE`)."""

WANGP_POLL_SECONDS = 2.0
WANGP_LIMIT_SECONDS = 4 * 3600.0
"""How long a WanGP job is followed before it is called failed."""
REFINE_LIMIT_SECONDS = 300.0
"""How long the refine pass may take before the draft is run as it was."""
REFINE_TOKENS = 4096
"""The most a card's prompt may take when the model writes it again -- the refine pass,
Re-roll prompt, Count's runs: 4,096 tokens since 2026-12-12 (700 until then, which cut
a twelve-box layout short; the user: "my bbox promot abruptly stopped"). A prompt the
limit cuts off is never run (:data:`CUT_PROMPT`)."""
RESULT_RETRY_SECONDS = 2.0
RESULT_LIMIT_SECONDS = 3600.0
"""How long a result waits for its thread to be free before it is given up."""
FORGE_ALIGN = 16
WANGP_ALIGN = 32
"""The grid a WanGP macro taken before Mini Paint NEO's bridge 1.24.0 shapes a size by,
having no list of WanGP's: its picture's shape for a video from a frame. A Forge macro's
grid is its sliders' (mc_plus_size.limits)."""
SEED_TOP = {FORGE: 4294967294, WANGP: 999999999}
"""The largest seed each lane takes: Forge's own draw (``random.randrange(4294967294)``)
and WanGP's Seed slider's top."""
DRAWN_SEED_TOP = 999999999
"""The seeds Conversation+ draws itself, nine digits or fewer, which both lanes take."""
NEW_SEED = ("new", "random", "-1")
"""What a call writes for a new seed: one fixed on the macro is not used this run."""
RAN_KEYS = ("ran_loras", "ran", "seed", "seed_fixed", "seed_asked", "seed_here", "seed_kept",
            "rebuilt")
"""What a job records as it runs, which a copy of it -- Again, a count's run -- makes afresh;
and the seed a run of Apply & run keeps (:func:`with_loras`), which is that run's alone."""
CHOSEN_LORAS = "The same prompt and seed, with the LoRAs you chose."
"""What the card of a run made by Apply & run says (:mod:`mc_plus_compare`)."""
SEED_IN_INFO = re.compile(r"(?:^|[\s,])Seed:\s*(\d{1,10})(?=,|\s|$)", re.MULTILINE)
SIZE_IN_INFO = re.compile(r"(?:^|[\s,])Size:\s*(\d{1,5})\s*x\s*(\d{1,5})(?=,|\s|$)",
                          re.MULTILINE)
MAX_PROMPT = 24000
"""A job's prompt, in characters: :data:`mc_plus.MAX_PROMPT`'s."""
OUTPUT_PREFIX = "plus:"
OUTPUT_RECORD = re.compile(r"^plus:(j[0-9a-f]{16}):(\d{1,3})$")
"""What a job made, by the job and its place among what it made: up to a hundred
pictures, a Forge macro's batch at its largest (``mc_plus.MAX_BATCH`` squared)."""
VIDEO_SUFFIXES = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".gif")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")

_lock = threading.RLock()
_lanes = threading.Condition(_lock)
_writes = threading.Condition(_lock)
_jobs: dict = {}
_loaded = {"done": False}
_old: dict = {}
"""Older jobs read back from their own files (:func:`_known`)."""
OLD_IN_MEMORY = 6000
_lost: set = set()
"""Jobs looked for that nothing is left of: not looked for again (:func:`_recall`)."""
_threads: dict = {}
_cancels: dict = {}
_rollers: dict = {}
"""The threads writing rerolled runs' prompts ahead of their lane (:func:`_roll`), by the
reply and the moment their runs were made (:func:`_root`)."""
_ahead: dict = {}
"""The threads writing a reply's refine passes ahead of their lane (:func:`_write_ahead`),
by reply (:func:`_root`)."""
_held: set = set()
"""The threads -- ``(character, thread id)`` -- whose work waits while a message in
another goes first, each until it is opened (:func:`hold_except`, :func:`release`)."""
_screen = {"thread": None}
"""The thread on screen: its queued jobs are taken before any other's (:func:`on_screen`)."""
HELD_STATUS = "Waiting: a message in another conversation goes first"
BEHIND_THE_LLM = "Waiting for the language model to finish on this card"
_behind_the_llm = {"now": False}
"""Whether the picture lane waits for the language model's turn (:mod:`mc_card_queue`)."""


class Refused(ValueError):
    """A job that cannot be run or changed, in a sentence for the screen."""


class _Cancelled(Exception):
    pass


# ------------------------------------------------------------------- storage --


def path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / FILE_NAME


def outputs_root() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / OUTPUTS_DIRNAME


def new_id() -> str:
    return "j" + secrets.token_hex(8)


def _load() -> None:
    """Read the jobs once. A job that was queued, writing or running when Forge
    stopped is over: Forge's run and WanGP's child went with it."""
    with _lock:
        if _loaded["done"]:
            return
        _loaded["done"] = True
        where = path()
        found = []
        if where.is_file():
            try:
                from prompt_master.core.config import read_json

                found = list(read_json(where).get("jobs") or [])
            except Exception:
                logger.warning("Model Chain: Conversation+'s jobs could not be read; earlier "
                               "jobs are not shown")
                found = []
        cut = 0
        for raw in found:
            if not isinstance(raw, dict) or not re.match(r"^j[0-9a-f]{16}$", str(raw.get("id") or "")):
                continue
            job = dict(raw)
            if job.get("state") not in STATES:
                continue
            if job["state"] in ACTIVE:
                job["state"] = FAILED
                job["error"] = "Forge was restarted before it finished."
                job["finished"] = time.time()
                cut += 1
            _jobs[job["id"]] = job
        if cut:
            logger.info("Model Chain: %d Conversation+ job%s cut short by a restart", cut,
                        "" if cut == 1 else "s")
            _save_locked()


def reset() -> None:
    """Forget the jobs held in memory, to be read from the file again (the tests')."""
    flush()
    with _lock:
        _jobs.clear()
        _old.clear()
        _lost.clear()
        _cancels.clear()
        _loaded["done"] = False


_store = {"asked": 0, "done": 0, "where": None, "thread": None}
"""The jobs file's writes (:func:`_save_locked`): how many were asked for and how many
the newest write covers, the file the next goes to, and the thread that writes them."""
_stored = threading.Condition(_lock)
STORE_SETTLE_SECONDS = 0.05
"""How long the writer lets changes gather before it writes them, as one write."""
FLUSH_SECONDS = 10.0
"""The longest :func:`flush` waits."""


def _save_locked() -> None:
    """Have the jobs written, soon, by the store's own thread (under the lock).

    2026-12-21 (the user's logs: 1.2 to 1.7 s between one picture done and the next one
    running, and the same from a call written to its picture running): every change of a
    job wrote the whole file -- thousands of jobs, with an fsync -- on the thread that
    made it, five times between a lane taking a job and handing it to Forge. A lane, a
    reply and a request change the jobs in memory and go on; the writer writes the newest
    of them once, gathered over :data:`STORE_SETTLE_SECONDS`."""
    try:
        where = path()
    except Exception:
        logger.warning("Model Chain: Conversation+'s jobs could not be saved")
        return
    if _store["where"] is not None and _store["where"] != where and _store["asked"] > _store["done"]:
        # Another file (a test's folder) while a write to the last is still to be made.
        _write_store_locked()
    _store["where"] = where
    _store["asked"] += 1
    thread = _store["thread"]
    if thread is None or not thread.is_alive():
        thread = threading.Thread(target=_store_writer, name="mc-plus-jobs-store", daemon=True)
        _store["thread"] = thread
        thread.start()
    _stored.notify_all()


def _write_store_locked() -> None:
    """Write the jobs as they are now (under the lock)."""
    import json

    asked = _store["asked"]
    ordered = sorted(_jobs.values(), key=lambda job: (job.get("created") or 0.0, job.get("step") or 0))
    try:
        _write_text(_store["where"], json.dumps({"jobs": ordered}, ensure_ascii=False,
                                                separators=(",", ":")))
    except Exception:
        logger.warning("Model Chain: Conversation+'s jobs could not be saved")
    _store["done"] = asked
    _stored.notify_all()


def _store_writer() -> None:
    import json

    while True:
        with _lock:
            while _store["asked"] <= _store["done"]:
                _stored.wait(timeout=30.0)
        time.sleep(STORE_SETTLE_SECONDS)
        try:
            _put_by()
        except Exception:
            logger.warning("Model Chain: Conversation+'s older jobs could not be put by",
                           exc_info=True)
        with _lock:
            asked = _store["asked"]
            where = _store["where"]
            ordered = sorted(_jobs.values(),
                             key=lambda job: (job.get("created") or 0.0, job.get("step") or 0))
            # Read into text under the lock, so no job changes as it is read; written
            # to the disk outside it.
            try:
                text = json.dumps({"jobs": ordered}, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                logger.warning("Model Chain: Conversation+'s jobs could not be saved")
                _store["done"] = asked
                _stored.notify_all()
                continue
        try:
            _write_text(where, text)
        except Exception:
            logger.warning("Model Chain: Conversation+'s jobs could not be saved")
        with _lock:
            _store["done"] = max(_store["done"], asked)
            _stored.notify_all()


def _put_by() -> None:
    """The jobs past the newest :data:`MAX_KEPT` moved to files of their own
    (:mod:`mc_plus_old_jobs`), each out of memory only once its file is there."""
    import mc_plus_old_jobs

    with _lock:
        over = len(_jobs) - MAX_KEPT
        if over <= 0:
            return
        spare = sorted((job for job in _jobs.values() if job["state"] in OVER and job.get("written")),
                       key=lambda job: (job.get("created") or 0.0, job.get("step") or 0))
        spare = [copy.deepcopy(job) for job in spare[:over]]
    for job in spare:
        if not mc_plus_old_jobs.keep(job):
            return
        with _lock:
            now = _jobs.pop(job["id"], None)
            if now is not None:
                _remember_old(now)
        if now is None:
            # Its thread was deleted as its file was written.
            mc_plus_old_jobs.drop(job["id"])
        elif now != job:
            mc_plus_old_jobs.keep(now)


def _remember_old(job: dict) -> None:
    """``job`` kept in memory as read from its file (under the lock)."""
    _old.pop(job["id"], None)
    _old[job["id"]] = job
    while len(_old) > OLD_IN_MEMORY:
        _old.pop(next(iter(_old)))


def _known(job_id) -> dict | None:
    """The job ``job_id``, one of the newest or an older one read from its own file; None
    when it has no record."""
    import mc_plus_old_jobs

    job_id = str(job_id or "")
    with _lock:
        found = _jobs.get(job_id) or _old.get(job_id)
    if found is not None or not job_id:
        return found
    job = mc_plus_old_jobs.read(job_id)
    if job is None or job.get("state") not in OVER:
        return None
    with _lock:
        if job_id in _jobs:
            return _jobs[job_id]
        _remember_old(job)
        return job


def _older(key) -> list:
    """The older jobs of ``key``'s own thread that made something, by its numbers."""
    import mc_plus
    import mc_plus_old_jobs

    ids = mc_plus_old_jobs.job_ids(mc_plus.made_in(key, {}))
    with _lock:
        ids = [job_id for job_id in ids if job_id not in _jobs]
    found = [_known(job_id) for job_id in ids]
    return [job for job in found if job is not None
            and _thread_of(job) == (key.character, key.thread_id)]


def _recall(key, conversation, ids) -> list:
    """The jobs among ``ids`` that ``key``'s thread shows and that are not among the newest:
    those kept in files of their own, and those dropped before they were
    (until 2026-12-24), made again and kept (:func:`mc_plus_old_jobs.rebuild`)."""
    import mc_plus_macros as macros
    import mc_plus_old_jobs

    with _lock:
        ids = [job_id for job_id in dict.fromkeys(ids) if job_id not in _jobs]
    found = {job_id: _known(job_id) for job_id in ids}
    missing = [job_id for job_id, job in found.items() if job is None and job_id not in _lost]
    if missing:
        def find(owner, name):
            return macros.get(name) or _object_macro(owner, name)

        try:
            made = mc_plus_old_jobs.rebuild(key, conversation, missing, _known, find)
        except Exception:
            # Not looked for again until the next start: it would fail again.
            logger.warning("Model Chain: a thread's older Conversation+ jobs could not be made "
                           "again", exc_info=True)
            made = []
        for job in made:
            with _lock:
                fresh = job["id"] not in _jobs and job["id"] not in _old
                if fresh:
                    _remember_old(job)
            if fresh:
                mc_plus_old_jobs.keep(job)
            # Made meanwhile by another reading of the thread: that one is it.
            found[job["id"]] = _known(job["id"])
        with _lock:
            _lost.update(job_id for job_id in missing if found.get(job_id) is None)
        if made:
            logger.info("Model Chain: Conversation+ made %d older job record%s again from what is "
                        "left of them", len(made), "" if len(made) == 1 else "s")
    return [job for job in found.values() if job is not None]


def _recall_all() -> None:
    """Every Conversation+ thread's lost records made again, once, the oldest thread first
    (2026-12-24: "can we initialize it?"), so the Gallery and an old thread open at once."""
    from mc_llm_conversation_store import Key

    import mc_plus

    with mc_plus._lock:
        threads = [name for name, value in mc_plus._read()["threads"].items() if value.get("on")]
    for name in sorted(threads):
        character, _, thread_id = name.rpartition("/")
        try:
            for_thread(Key(character=character, thread_id=thread_id))
        except Exception:
            logger.debug("Model Chain: a thread's older jobs could not be read", exc_info=True)
        time.sleep(0.01)


def _rebuilder() -> None:
    time.sleep(REBUILD_WAIT_SECONDS)
    try:
        _recall_all()
    except Exception:
        logger.warning("Model Chain: Conversation+'s older jobs could not be read", exc_info=True)


def _write_text(where: Path, text: str) -> None:
    """``text`` written whole into ``where``, or ``where`` left as it was."""
    import tempfile

    where.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{where.name}.", suffix=".tmp", dir=where.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, where)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


@atexit.register
def _flush_at_exit() -> None:
    try:
        flush(2.0)
    except Exception:
        pass


def flush(timeout: float = FLUSH_SECONDS) -> bool:
    """Wait until every change asked to be written so far is in the file: whether it is."""
    deadline = time.monotonic() + max(timeout, 0.0)
    with _lock:
        wanted = _store["asked"]
        while _store["done"] < wanted:
            thread = _store["thread"]
            if thread is None or not thread.is_alive():
                _write_store_locked()
                break
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            _stored.wait(timeout=min(left, 0.5))
        return True


def _save() -> None:
    with _lock:
        _save_locked()


def _key(job: dict):
    from mc_llm_conversation_store import Key

    return Key(job.get("character") or "", job.get("thread_id") or "")


# ------------------------------------------------------------------- reading --


OUTPUT_ROUTE = "/model-chain/conversation/v2/plus/output"
"""Where a job's card asks for what it made, with the conversation's key (mc_plus_api)."""


def output_url(job_id: str, index: int) -> str:
    return f"{OUTPUT_ROUTE}/{job_id}/{int(index)}"


def _logged(name) -> str:
    """A macro's name as a log line carries it (:func:`mc_plus.logged`)."""
    import mc_plus

    return mc_plus.logged(name)


def describe(job: dict) -> dict:
    """A job as a page may see it: no file, no path, no WanGP job id."""
    shown = {key: copy.deepcopy(value) for key, value in job.items()
             if key not in ("wangp_job", "character", "thread_id", "boxes")}
    shown["state_text"] = STATE_TEXT.get(job.get("state"), "")
    shown["over"] = job.get("state") in OVER
    shown["lane"] = _lane_of(job)
    shown["call"] = call_of(job)
    started = float(job.get("started") or 0.0)
    ended = float(job.get("finished") or 0.0)
    shown["elapsed"] = round(max((ended or time.time()) - started, 0.0), 1) if started else 0.0
    outputs = []
    for index, output in enumerate(job.get("outputs") or [], start=1):
        made = {key: value for key, value in output.items() if key != "file"}
        made["url"] = output_url(job["id"], index)
        outputs.append(made)
    shown["outputs"] = outputs
    if isinstance(job.get("mask"), dict):
        # Its picture is asked for as output 0: a mask is none of the conversation's pictures.
        shown["mask"] = {**job["mask"], "url": output_url(job["id"], 0)}
    if job.get("state") != RUNNING or _lane_of(job) != FORGE:
        shown["task"] = ""
    if job.get("state") == QUEUED and _thread_of(job) in _held:
        shown["status"] = HELD_STATUS
        shown["held"] = True
    elif job.get("state") == QUEUED and _behind_the_llm["now"] and not shown.get("status") \
            and _lane_of(job) == FORGE:
        shown["status"] = BEHIND_THE_LLM
    return shown


def call_of(job: dict) -> str:
    """The call ``job`` ran: the id of the job its reply made for it. Again copies the job
    it runs once more, its place among the reply's calls and that reply's ids with it, so
    every run of one call answers the same id, the first run's (2026-12-10: "I want to be
    able to swipe left and right so I can see that content of the again and again"). A
    job whose record says nothing of its call is a call of its own."""
    siblings = job.get("siblings")
    try:
        step = int(job.get("step") or 0)
    except (TypeError, ValueError):
        step = 0
    if isinstance(siblings, list) and 1 <= step <= len(siblings):
        found = str(siblings[step - 1] or "")
        if re.match(r"^j[0-9a-f]{16}$", found):
            return found
    return str(job.get("id") or "")


def newest_pictures(key, calls) -> list:
    """For each of ``calls`` (call ids, :func:`call_of`), in order, the pictures the
    newest finished run of it in ``key``'s thread made: ``[[(record, number)]]``, each
    run's in the order made, its videos left out; ``[]`` for a call with no such run
    (:mod:`mc_plus_made_notes`)."""
    _load()
    wanted = [str(call or "") for call in calls or ()]
    places = set(wanted)
    newest = {}
    with _lock:
        for job in _jobs.values():
            if (job.get("character") or "", job.get("thread_id") or "") \
                    != (key.character, key.thread_id):
                continue
            if job.get("state") != DONE:
                continue
            call = call_of(job)
            if call not in places:
                continue
            made = []
            for index, output in enumerate(job.get("outputs") or [], start=1):
                if not isinstance(output, dict) or output.get("kind", "image") != "image":
                    continue
                try:
                    number = int(output.get("number"))
                except (TypeError, ValueError):
                    continue
                made.append((f"{OUTPUT_PREFIX}{job['id']}:{index}", number))
            if not made:
                continue
            stamp = (float(job.get("finished") or 0.0), float(job.get("created") or 0.0))
            if call not in newest or stamp > newest[call][0]:
                newest[call] = (stamp, made)
    return [list(newest[call][1]) if call in newest else [] for call in wanted]


def get(job_id: str) -> dict | None:
    _load()
    job = _known(job_id)
    with _lock:
        return describe(job) if job is not None else None


def for_ids(ids) -> list:
    """The jobs named, in the order named; one that is gone is ``{id, state: "gone"}``."""
    _load()
    shown = []
    found = [(job_id, _known(job_id)) for job_id in list(ids or [])[:64]]
    with _lock:
        for job_id, job in found:
            shown.append(describe(job) if job is not None else {"id": str(job_id), "state": "gone",
                                                                 "over": True, "outputs": []})
    return shown


def maker_of(record) -> str | None:
    """The thread whose job made the output ``record`` names, ``""`` when that is not known;
    ``None`` for a record no job made."""
    record = str(record or "")
    if not record.startswith(OUTPUT_PREFIX):
        return None
    job = _known(record[len(OUTPUT_PREFIX):].split(":", 1)[0])
    return str((job or {}).get("thread_id") or "")


def for_thread(key, conversation=None, show=None, since: int | None = None) -> list:
    """Every job of a thread, oldest first: its own, and those of the replies it copied
    from the thread it was branched from, whose cards it shows (:func:`mc_plus.reply_jobs`).
    Older ones are read from their own files, and those lost made again (:func:`_recall`).
    ``conversation``: the thread's, for a caller that has just read it. ``show``: what each is
    answered as, :func:`describe` when not said. ``since`` (:func:`changes_since`): only
    those that are not over, or have changed after it -- a page that has the rest asks every
    two seconds while one runs, and a long thread's were all sent each time."""
    import mc_plus
    import mc_plus_old_jobs

    show = show or describe
    _load()
    conversation = _conversation_of(key) if conversation is None else conversation
    shown = _shown_by(conversation)
    old = _recall(key, conversation,
                  list(shown) + mc_plus_old_jobs.job_ids(mc_plus.made_in(key, {})))
    with _lock:
        found = [job for job in list(_jobs.values()) + [job for job in old if job["id"] not in _jobs]
                 if (job.get("character") == key.character and job.get("thread_id") == key.thread_id)
                 or job.get("id") in shown]
        if since is not None:
            found = [job for job in found if job.get("state") not in OVER or _changed_after(job, since)]
        return [show(job) for job in sorted(found, key=lambda job: (job.get("created") or 0.0, job.get("step") or 0))]


def masks(key) -> dict:
    """``{number: {"id", "of", "width", "height"}}`` for each mask a thread shows (``@mask.N``,
    :mod:`mc_plus_mask`), the replies it copied from another among them."""
    def mask(job):
        one = job.get("mask")
        return {**one, "id": job["id"]} if job.get("state") == DONE and isinstance(one, dict) else {}

    return {int(one["number"]): one for one in for_thread(key, show=mask) if one.get("number")}


def making(character, threads) -> int:
    """How many jobs of ``threads`` are on their way to a picture or a video: not one that
    waits for Run, nor one held until its thread is opened again."""
    _load()
    wanted = {(str(character), str(thread)) for thread in threads}
    with _lock:
        return sum(1 for job in _jobs.values() if job.get("state") in (QUEUED, WRITING, RUNNING)
                   and _thread_of(job) in wanted and _thread_of(job) not in _held)


def _conversation_of(key):
    """``key``'s conversation as it is on disk, or None. Never raises."""
    try:
        import mc_llm_conversation_service as service
        import mc_llm_conversation_store as store_module

        return store_module.read(service.chats(), key)[0]
    except Exception:
        logger.debug("Model Chain: could not read which jobs a thread shows", exc_info=True)
        return None


def _shown_by(conversation) -> dict:
    """The ids of every job a reply of ``conversation`` shows, in order. Never raises."""
    if conversation is None:
        return {}
    import mc_plus

    return dict.fromkeys(item for ids in mc_plus.reply_jobs(conversation).values() for item in ids)


def _shown_in(key) -> set:
    """The ids of every job a reply of ``key``'s conversation shows. Never raises."""
    return set(_shown_by(_conversation_of(key)))


SAMPLES = 2
"""How many pictures a thread's row in the thread list shows of it."""


def samples(replies, most: int = SAMPLES, made_here=None) -> list:
    """A few of the pictures and videos ``replies`` made -- each a reply's job ids, the
    newest reply first -- for a thread's row (2026-12-23: "the last 2 messages, first
    image on each of the replies"): the first of each of the newest replies that made
    any, then, where fewer did than ``most``, the next ones of those same replies.
    ``[{kind, number, url}]``, ``url`` the small copy; a picture whose file is gone is
    passed over. Read from the jobs in memory, so it is never behind them.

    The pictures of a job with no record are found by name (2026-12-24: "my very old
    threads don't have an image"). Where the replies shown have
    nothing left, ``made_here()`` -- the records of all the thread ever numbered, newest
    first -- says what else was made in it."""
    _load()
    most = max(int(most), 0)
    made = []
    seen = set()
    for ids in replies or ():
        if len(made) >= most:
            break
        # Two replies of the same words keep the same jobs: shown once.
        fresh = [job_id for job_id in ids if job_id not in seen]
        seen.update(fresh)
        kept = {job_id: _known(job_id) for job_id in fresh}
        with _lock:
            known = {job_id: [dict(output) if isinstance(output, dict) else None
                              for output in job.get("outputs") or []]
                     for job_id, job in kept.items() if job is not None}
        outputs = [(job_id, index, output) for job_id in fresh
                   for index, output in (enumerate(known[job_id], start=1) if job_id in known
                                         else _left_of(job_id, most))
                   if output is not None]
        shown = []
        for job_id, index, output in outputs:
            if len(shown) >= most:
                break
            kind = "image" if output.get("kind", "image") == "image" else "video"
            if kind == "image" and output_file(f"{OUTPUT_PREFIX}{job_id}:{index}") is None:
                continue
            shown.append({"kind": kind, "number": int(output.get("number") or 0),
                          "url": output_url(job_id, index) + "?small=1"})
        if shown:
            made.append(shown)
    if not made and made_here is not None:
        for record in made_here():
            match = OUTPUT_RECORD.match(str(record or ""))
            if len(made) >= most:
                break
            if match is None:
                continue
            job_id, index = match.group(1), int(match.group(2))
            found = _left(job_id, index)
            if found is not None:
                made.append([{"kind": found[0], "number": 0,
                              "url": output_url(job_id, index) + "?small=1"}])
    return ([shown[0] for shown in made] + [item for shown in made for item in shown[1:]])[:most]


def _left(job_id: str, index: int):
    """``(kind, path)`` of what is on disk of a job's output, whether or not the job has a
    record: its picture, or the first frame kept of its video; None for neither."""
    record = f"{OUTPUT_PREFIX}{job_id}:{int(index)}"
    found = output_file(record)
    if found is not None:
        return "image", found
    if OUTPUT_RECORD.match(record):
        first = outputs_root() / first_name(job_id, index)
        if first.is_file():
            return "video", first
    return None


def _left_of(job_id: str, most: int) -> list:
    """The first ``most`` outputs on disk of a job that has no record: ``[(n, output)]``."""
    found = [(index, _left(job_id, index)) for index in range(1, max(int(most), 0) + 1)]
    return [(index, {"kind": left[0]}) for index, left in found if left is not None]


def busy(key=None) -> bool:
    """Whether a job (of ``key``'s thread) is queued, writing or running."""
    _load()
    with _lock:
        return any(job["state"] in ACTIVE and (key is None or (
            job.get("character") == key.character and job.get("thread_id") == key.thread_id))
            for job in _jobs.values())


def _lane_of(job: dict) -> str:
    target = job.get("target")
    if target == "mask":
        import mc_seedvr2_queue as cards

        return QUICK if cards.chosen(cards.OUTLINE) == cards.PROCESSOR else UPSCALE
    if target == "edit":
        return QUICK
    if target == CONCATENATE:
        import mc_plus_concatenate

        return UPSCALE if mc_plus_concatenate.upscales(job.get("prompt") or job.get("draft")) else QUICK
    return target if target in (WANGP, UPSCALE) else FORGE


def videos_waiting() -> int:
    """Conversation+'s videos not yet handed to WanGP: queued, or writing their prompt.
    Counted as WanGP's work by mc_wangp, so the language model stays in Shared between
    one video and the next instead of taking the whole card for a moment."""
    try:
        _load()
    except Exception:
        return 0
    with _lock:
        return sum(1 for job in _jobs.values()
                   if _lane_of(job) == WANGP and job["state"] in (QUEUED, WRITING))


# ------------------------------------------------------------------ creation --


def rerolls_its_count(record) -> bool:
    """Whether a macro's Batch count is runs of their own, each after the first with its
    prompt re-rolled (2026-12-11: "Count re-rolls the prompt"): a Forge macro whose prompt
    the model writes, and a WanGP macro's the same way since 2026-12-14 ("batch count
    greater than one should work as defined and re roll with new prompt for that request
    in queue, as many as the count"). A fixed prompt has nothing to re-roll: a Forge
    macro's runs the count as Forge's own Batch count, a WanGP macro's runs once
    (:func:`mc_plus.batch_note` says so on its card)."""
    import mc_plus_macros as macros

    return bool(record) and (record.get("prompt") or {}).get("mode") != macros.FIXED


def count_runs(key, calls: list, ids: list) -> dict:
    """The runs each call of a reply makes after its first, ``{id: [run ids]}``: the
    thread's Reroll less one, each with its prompt written again from the reply's cache
    point, where the reply wrote it, and a seed of its own (2026-12-17: "I would like to
    bring back the original reroll in addition to our retry ... I expect to get a certain
    number back of images that have been re-rolled was seeded and reprompted by LLM").
    Beside the Count, which is replies to your message (mc_llm_conversation_ops._count_left):
    Count 3 and Reroll 2 is three replies, each card two runs. A fixed prompt has nothing
    to re-roll, and runs once. The ids are kept with the reply in the write that saves it;
    :func:`create` makes the runs."""
    import mc_plus
    import mc_plus_macros as macros

    reroll = _thread_reroll(key)
    if reroll <= 1:
        return {}
    found = {}
    for call, job_id in zip(calls, ids):
        if call.get("cut"):
            continue
        record = (macros.get(call.get("name")) or mc_plus.resolve(call.get("name"))
                  or _object_macro(key, call.get("name")))
        if record is None or not rerolls_its_count(record):
            continue
        found[job_id] = [new_id() for _ in range(reroll - 1)]
    return found


def _thread_reroll(key) -> int:
    """The thread's Reroll on the bar, 1 to 10; 1 when it cannot be read."""
    import mc_plus

    try:
        return max(1, min(int(mc_plus.state(key)["reroll"] or 1), mc_plus.MAX_BATCH))
    except Exception:
        logger.debug("Model Chain: could not read a thread's Reroll", exc_info=True)
        return 1


def _count_run(job: dict, run: int, job_id: str) -> dict:
    """Run ``run`` of ``job``'s count (:func:`count_runs`): its call once more, at its
    batch -- one of its size, as its first is given -- its prompt re-rolled when its turn
    comes. Queued, or waiting for Run where its call is; a call that could not run makes
    a run that cannot either."""
    fresh = copy.deepcopy(job)
    for recorded in RAN_KEYS + _EARLY_MARKS:
        fresh.pop(recorded, None)
    fresh.update({"id": job_id, "status": "", "error": "", "note": "", "started": 0.0,
                  "finished": 0.0, "task": "", "wangp_job": "", "outputs": [], "size": None,
                  "written": False, "seq": 1, "progress": None, "prompt": "", "refine": True,
                  "wrote": wrote(job),
                  "reroll": {"how": wrote(job), "of": job["id"]}, "count_of": job["id"],
                  "run": run,
                  # Its prompt is written ahead of its lane, pass by pass (:func:`_roll`).
                  "pass_wait": True})
    if job["state"] in OVER and job["state"] != DONE:
        # A call that could not run: neither can its count.
        fresh.update(error=job.get("error") or "", finished=job.get("finished") or 0.0)
    elif job["state"] != PROPOSED:
        # A call started as its reply was written (:func:`start_early`) is being written,
        # run or done by the time its runs are made: they wait their turn all the same.
        # Copied as it was, a run was born running and no lane or roller took it
        # (2026-12-22: "now re roll does not produce images, just waiting").
        fresh["state"] = QUEUED
    return fresh


def _in_count(job: dict, state_in) -> list:
    """The runs of ``job``'s count after it (:func:`count_runs`) that are in one of
    ``state_in``, under the lock."""
    head = job.get("count_of") or job["id"]
    run = int(job.get("run") or 1)
    return [other for other in _jobs.values()
            if other.get("count_of") == head and int(other.get("run") or 1) > run
            and other["state"] in state_in]


def create(key, calls: list, ids: list, *, named=(), ask_first: bool = False,
           given: str = "", runs=None, wildcards=None, bbox: bool = False,
           loras=None, pictures=(), offered=None) -> list:
    """Jobs for the calls a saved reply makes; ``ids`` are the ones kept with it, and
    ``runs`` (:func:`count_runs`) the runs of a call's count after its first.

    ``named``: the macros the message named or the thread pins -- run at once, their
    prompts final (A, D, E); any other the model chose itself, so its prompt is written
    again with its guide (C), and waits for Run when the thread asks first (B).
    ``given``: the picture a video from a frame that names none is given -- the newest
    of yours when the reply was written; an edit is given no such picture. A call marked ``added`` is one the reply did
    not make for a macro your message named (:func:`mc_plus.settle`): your words are
    its draft, written into its prompt with its guide, and its card says so.
    ``wildcards``: the lines your message's ``@wildcard.NAME`` names drew
    (:func:`mc_plus.message_wildcards`), which a call's ``.before`` and ``.after`` put
    round its prompt (:func:`_placed`); ``bbox``: the thread's BBox when the reply was
    written, which has a macro that takes a layout run one (:mod:`mc_plus_layout`).
    ``loras``: what the thread's ``@forge.lora`` add to each macro when the reply was
    written (:func:`mc_plus_loras.layer`), ``{macro_id: [{name, file, weight}]}``: a
    Forge job keeps its macro's, which every run of it uses over the macro's own.
    ``pictures``: the pictures the message the reply answers carried, ``@image.N`` each,
    first to last: an edit is given one of these, whatever else its call names
    (:func:`_only_your_pictures`) -- and since 2026-12-19 those its words name (*my last
    image*, :mod:`mc_plus_refer`) after them.
    ``offered``: when the message carried and named nothing, what the model was offered
    to work from (:func:`mc_plus_refer.read`'s ``default``, ``{results, base}``): an edit
    whose call names no picture is given ``base`` -- what the last request worked from --
    and its card says which of the two it worked from (:func:`_from_offered`)."""
    _load()
    context = _context(named, ask_first, given, wildcards, bbox, loras, pictures, offered)
    # A reply that edits or masks passes its pictures from call to call: each call's are its own.
    context["passed_on"] = any(call.get("name") in WORDED_TARGETS for call in calls)
    with _lock:
        reused = [_jobs[job_id] for job_id in ids if job_id in _jobs]
    # Calls started as the reply was written (:func:`start_early`) are its first jobs: the
    # rest are made with them, as one reply's, at the time the first of them was made, so
    # its lanes run them in order and its passes after them (``_next``'s ``created``).
    now = min([float(job.get("created") or 0.0) for job in reused] or [time.time()])
    made = []
    kept = set()
    for step, (call, job_id) in enumerate(zip(calls, ids), start=1):
        with _lock:
            job = _jobs.get(job_id)
            if job is not None:
                job.update(step=step, steps=len(ids), siblings=list(ids), created=now)
                _touch(job)
                kept.add(job_id)
        if job is None:
            job = _job_for_call(key, call, job_id, step, ids, context, now)
        made.append(job)
        # Its count's runs, kept with the reply already: each in the state it is in.
        extra = list((runs or {}).get(job_id) or [])
        if extra:
            if job["state"] in (QUEUED, PROPOSED):
                job["batch"] = {"size": batch_of(job)["size"], "count": 1}
            made.extend(_count_run(job, run, run_id) for run, run_id in enumerate(extra, start=2))
    with _lock:
        for job in made:
            _jobs[job["id"]] = job
        _save_locked()
    for job in made:
        if job.get("count_of"):
            continue
        runs_of = 1 + sum(1 for other in made if other.get("count_of") == job["id"])
        if job["id"] in kept:
            if runs_of > 1:
                logger.info("Model Chain: Conversation+: a call started as its reply was written "
                            "has %d runs, each after the first with its prompt re-rolled", runs_of)
            continue
        logger.info("Model Chain: Conversation+ reply called @%s (%s%s)", _logged(job["macro"]),
                    STATE_TEXT[job["state"]].lower(),
                    f", {runs_of} runs, each after the first with its prompt re-rolled" if runs_of > 1 else "")
        _say_failure(job)
    _write_ahead_of(made)
    _wake()
    return [describe(job) for job in made]


def _context(named=(), ask_first: bool = False, given: str = "", wildcards=None,
             bbox: bool = False, loras=None, pictures=(), offered=None) -> dict:
    """What every job of one reply is made with (:func:`create`, :func:`start_early`)."""
    import mc_plus

    wildcards = [dict(entry) for entry in (wildcards or []) if isinstance(entry, dict)]
    return {"named": {str(name).lower() for name in named or ()},
            "ask_first": bool(ask_first), "given": given,
            "wildcards": wildcards[:mc_plus.MAX_WILDCARDS], "bbox": bool(bbox),
            "loras": loras or {},
            "pictures": [str(ref) for ref in pictures or () if str(ref or "").strip()],
            "offered": offered}


def _job_for_call(key, call: dict, job_id: str, step: int, ids: list, context: dict,
                  now: float) -> dict:
    """The job one call of a reply is: as :func:`create` describes."""
    import mc_plus
    import mc_plus_macros as macros
    import mc_plus_tools

    named = context["named"]
    ask_first = context["ask_first"]
    given = context["given"]
    wildcards = context["wildcards"]
    bbox = context["bbox"]
    loras = context["loras"]
    pictures = context["pictures"]
    offered = context["offered"]
    record = (macros.get(call["name"]) or mc_plus.resolve(call["name"])
              or _object_macro(key, call["name"]))
    chosen = (record["name"] if record else call["name"]) not in named
    job = {
        "id": job_id,
        "character": key.character,
        "thread_id": key.thread_id,
        "step": step,
        "steps": len(ids),
        "siblings": list(ids),
        "macro": record["name"] if record else call["name"],
        "macro_id": record["id"] if record else "",
        "label": record["label"] if record else "",
        "target": record["target"] if record else "",
        "kind": record["kind"] if record else "",
        "family": record["family"] if record else "",
        # Whether the pictures its call names stand whatever your message carried
        # (_only_your_pictures).
        "passed_on": bool(context.get("passed_on")),
        "draft": str(call.get("prompt") or "")[:MAX_PROMPT],
        "prompt": "",
        "inputs": dict(call.get("inputs") or {}),
        "given": given,
        "refine": False,
        # Whether its draft is your message rather than a prompt the model wrote.
        "yours": bool(call.get("added") or call.get("yours")) and not call.get("drafted"),
        "fixed": False,
        "chosen": chosen,
        "state": QUEUED,
        "status": "",
        "error": "",
        "created": now,
        "started": 0.0,
        "finished": 0.0,
        "task": "",
        "wangp_job": "",
        "outputs": [],
        "size": None,
        # Whether a size its call gives is only how many pixels to spend, the shape being
        # its reference's (mc_plus.shape_asked).
        "size_area": bool(call.get("size_area")),
        "changes": {},
        # What a Forge run puts round its prompt (mc_plus_macros.literals_of), shown on
        # its card; read again from its macro when it runs.
        "literals": macros.literals_of(record) if record else None,
        # How many pictures it makes: the thread's Batch size and count as they are
        # when it is made, Again or Run is pressed (mc_plus.batch_for); None for WanGP.
        "batch": mc_plus.batch_for(key, record) if record else None,
        # The lines its message's wildcards drew, and whether the thread's BBox was
        # on: a re-roll draws them again (_reroll); a run places them (_placed).
        "wildcards": copy.deepcopy(wildcards),
        "bbox": bool(bbox),
        # The LoRAs the thread's @forge.lora add to its macro (mc_plus_loras): kept as
        # they are when the reply was written, so its Again and its count's runs use
        # them too; None for WanGP's.
        "thread_loras": (copy.deepcopy((loras or {}).get(record["id"]) or [])
                         if record and record.get("target") in mc_plus.FORGE_TARGETS
                         else None),
        # The LoRAs chosen for its macro in the thread, in place of its own, or None where it
        # runs its own (mc_plus_compare).
        "thread_set": _chosen_loras(key, record),
        "layout": False,
        "note": "",
        "written": False,
        "seq": 1,
    }
    if record is None:
        job["state"] = FAILED
        job["error"] = f"There is no macro called @{call['name']}."
        job["finished"] = now
    elif call.get("cut"):
        # Its prompt -- a layout, likely -- ends where the reply's limit ended it.
        job["state"] = NOT_STARTED
        filled = int(call.get("filled") or 0)
        job["error"] = FILLED_CALL.format(tokens=f"{filled:,}") if filled else CUT_CALL
        job["finished"] = now
    else:
        own = str((record.get("prompt") or {}).get("own") or "").strip()
        if record["prompt"]["mode"] == macros.FIXED:
            # A quick tool's words are its steps, or what to look for: as its call has them.
            job["prompt"] = (mc_plus_tools.words_of(record["target"], job["draft"]) if mc_plus_tools.is_one(record)
                             else record["prompt"]["text"])
            job["fixed"] = True
        elif own and not job["draft"].strip() and not call.get("added"):
            # A macro of a picture's or a video's own settings, called with no prompt:
            # another from its own prompt, as it was made (2026-12-12: "Let's say I just
            # want to recreate the image ... none of the other data should be seen by
            # the model. It should just be passed on to the temporary macro").
            job["prompt"] = own
        else:
            # A call that carries the prompt the reply wrote runs it as written, the
            # model's choice or yours: one reply's calls run back to back, with no pass
            # of the model before each (2026-12-14: "the LLM create all the prompts and
            # I expect the queue of 3 to run back to back with no delay because the
            # prompt exist"). The refine pass is for a call with no words of its own,
            # one the reply did not make (your words its draft), and one the check
            # chose, whose prompt came from a one-line answer -- and a call that
            # should be a layout (the thread's BBox on, a macro that takes one) but is
            # words anyway: since 2026-12-20 a reply writes the layout itself, whoever
            # chose the macro (its guide comes with the message or the moment the call
            # opens), so this is the exception. Each is written ahead of its lane,
            # while the calls before it run (:func:`_write_ahead`).
            job["refine"] = ((bool(call.get("added") or call.get("yours")) and not call.get("drafted"))
                             or bool(call.get("checked"))
                             or not job["draft"].strip()
                             or _layout_to_write(job, record))
        # Where its prompt is written: the refine pass, or the reply's own call --
        # where a re-roll writes it again (:func:`again`).
        job["wrote"] = WROTE_FIXED if job["fixed"] else (WROTE_REFINE if job["refine"] else WROTE_REPLY)
        if call.get("added") and call.get("drafted"):
            job["note"] = ("The reply did not call it, so it ran from the layout deep "
                           "vision wrote." if layout_for(job, record) else
                           "The reply did not call it, so it ran from the layout deep "
                           "vision wrote, as words.")
        elif call.get("added"):
            job["note"] = ("The reply did not call it, so it ran from your message"
                           + ("." if job["fixed"] else ": your words were its draft."))
        elif call.get("checked"):
            # mc_plus.check_question: the reply called nothing, and the model,
            # asked whether your message wanted something made, chose this one.
            job["note"] = "The reply called no macro, so the model was asked again and chose it."
        # The settings the call changes: only those the macro lets the model change,
        # read as their kind of value; the rest run as the macro has them, said why --
        # those mc_plus.settle left out of the reply (``refused``) as well.
        job["changes"], said = macros.changes(record, {**(call.get("refused") or {}),
                                                       **(call.get("settings") or {})})
        if said:
            job["note"] = " ".join(part for part in [job["note"]] + said[:3] if part)
        # A WanGP macro makes one video a run: the bar's Batch size above 1 ran as 1,
        # said here rather than refused (mc_plus.batch_note).
        batch_said = mc_plus.batch_note(key, record)
        if batch_said:
            job["note"] = " ".join(part for part in (job["note"], batch_said) if part)
        if job["fixed"] and _thread_reroll(key) > 1 and record["target"] not in TOOL_TARGETS:
            job["note"] = " ".join(part for part in (job["note"], FIXED_ONCE) if part)
        _only_your_pictures(job, record, pictures)
        _from_offered(job, record, offered)
        if ask_first and chosen:
            # The model chose it: under Ask first nothing it chose runs until you
            # press Run, a fixed prompt included.
            job["state"] = PROPOSED
    return job


def _chosen_loras(key, record) -> list | None:
    """The LoRAs chosen for a Forge macro in the thread (:func:`mc_plus_loras.chosen_for`)."""
    import mc_plus
    import mc_plus_loras

    if not record or record.get("target") not in mc_plus.FORGE_TARGETS:
        return None
    return mc_plus_loras.chosen_for(key, record["id"])


def _loras_now(job: dict, key, record) -> None:
    """``job``, about to run what an earlier one ran -- Again, a Re-roll, one that waited for
    Run -- given the LoRAs its macro runs with in the thread now, where some were chosen for
    it there, or were when it was made and its own have been put back since. Else it keeps
    what its reply was written with."""
    import mc_plus_loras

    chosen = _chosen_loras(key, record)
    if chosen is None and not isinstance(job.get("thread_set"), list):
        return
    history = []
    try:
        import mc_llm_conversation_service as service
        import mc_llm_conversation_store as store_module

        conversation, _ = store_module.read(service.chats(), key)
        history = list(conversation.messages)
    except Exception:
        logger.debug("Model Chain: a thread could not be read for the LoRAs it adds",
                     exc_info=True)
    job["thread_set"] = chosen
    job["thread_loras"] = copy.deepcopy(mc_plus_loras.layer(key, history).get(record["id"]) or [])


EARLY = "early"
"""A job's mark: it was started as its reply was written (:func:`start_early`)."""
FOR_REPLY = "for_reply"
"""An early job's reply: the id of the operation writing it (2026-12-21: "ensure that only
the images that I want to be created get put into the placeholder card"). A reply still
being written fills its gallery with its own early jobs alone, never another reply's --
an earlier version's, a stopped one's -- that the thread happens to hold."""
DROPPED = "dropped"
"""An early job's mark: its reply did not keep it (:func:`drop_early`). What it made, if
anything, is no reply's, and no reply's gallery shows it."""
_EARLY_MARKS = (EARLY, FOR_REPLY, DROPPED)
"""What a copy of a job -- Again, a run of its count -- never carries: it is no early
call of any reply's."""
AWAITING = "awaiting"
"""A job's mark: started when its call opened, its words still being written (2026-12-21,
the user's #2: "start setting up a picture as soon as its call opens"). Its lane takes it
and gets everything ready that does not need the words, then waits for them
(:func:`_await_words`); :func:`fill_early` gives them when the call closes."""
AWAIT_SECONDS = 600.0
WAITING_FOR_WORDS = "Its prompt is being written…"
"""The longest a lane holds a job for its words: past it the job ends, not started."""


def start_early(key, call: dict, job_id: str, step: int, ids: list, awaiting: bool = False,
                reply: str = "", at: int | None = None, **context) -> bool:
    """Start one call of a reply that is still being written (2026-12-20: images start as
    each call is written, so the picture card is drawing while the model writes the next
    call): the job :func:`create` would make for it, made now, when it runs as written --
    queued, its prompt final, no pass of the model before it. ``ids``: the ids of the
    reply's calls started so far, this one last; ``reply``, the id of the operation writing
    the reply (:data:`FOR_REPLY`), and ``at`` the reply's place in the thread, where its
    picture is found should the reply never be saved. Whether it was started; one that would not run as
    written is left for :func:`create`. Never raises."""
    import mc_plus

    try:
        _load()
        job = _job_for_call(key, call, job_id, step, list(ids), _context(**context), time.time())
        if awaiting:
            # Read from its opening alone: whether its words run as written is read
            # when they are there (fill_early).
            if job["state"] != QUEUED or job.get("fixed"):
                return False
            job.update(refine=False, prompt="", draft="", note="")
            job[AWAITING] = True
        elif job["state"] != QUEUED or job.get("refine") or job.get("fixed") and not job.get("prompt"):
            return False
        # Forge's alone: WanGP shares the language model's card, and a run of it can stop
        # the server under the reply (docs/07 §80).
        if job.get("target") not in mc_plus.FORGE_TARGETS:
            return False
        # A picture of an earlier call's, or the newest a macro made, is read when the call
        # runs: one made before the reply ends could be another's.
        if _takes_a_made_picture(job):
            return False
        job[EARLY] = True
        job[FOR_REPLY] = str(reply or "")
        if isinstance(at, int):
            job["at"] = at
        with _lock:
            _jobs[job_id] = job
            _save_locked()
        if awaiting:
            logger.info("Model Chain: Conversation+ reply opened a call of @%s: its picture is "
                        "got ready while its words are written", _logged(job["macro"]))
        else:
            logger.info("Model Chain: Conversation+ reply called @%s (started as the reply was "
                        "still being written)", _logged(job["macro"]))
        _wake()
        return True
    except Exception:
        logger.warning("Model Chain: a call could not be started as its reply was written",
                       exc_info=True)
        return False


def _takes_a_made_picture(job: dict) -> bool:
    refs = " ".join(str(value) for value in (job.get("inputs") or {}).values()).lower()
    return "@step" in refs or "@output" in refs


def not_early(key, call: dict, job_id: str, step: int, ids: list, **context) -> tuple:
    """``(why, holds)`` of a call :func:`start_early` did not start: why, for the log, and
    whether the calls after it wait with it -- one that takes a picture another call makes,
    or one of Conversation+'s own tools, which works on the newest: a picture started before
    it would be that one. Any other is passed over."""
    import mc_plus

    job = _job_for_call(key, call, job_id, step, list(ids), _context(**context), time.time())
    if _takes_a_made_picture(job):
        return "it takes a picture another call makes", True
    if job.get("target") == WANGP:
        return "a video is made once the reply is written", False
    if job.get("target") and job["target"] not in mc_plus.FORGE_TARGETS:
        return "it works on a picture another call may make", True
    if job["state"] == PROPOSED:
        return "it waits for Run", False
    if job["state"] != QUEUED:
        return "it cannot run", False
    if job.get("refine"):
        return ("its prompt is not the layout BBox asks for, so it is written again"
                if job.get("draft") else "it has no prompt of its own"), False
    return "it could not be set up", False


_WORDS_FIELDS = ("draft", "prompt", "refine", "wrote", "note")
"""What a job takes from its call's words (:func:`_job_for_call`): the rest it took from
its call's opening, which the words do not change."""


def fill_early(job_id: str, key, call: dict, step: int, ids: list, **context) -> bool:
    """Give a job started when its call opened (:data:`AWAITING`) its words, the call now
    closed: whether it runs them. One whose words would not run as written -- a pass of
    the model before them, a picture another call makes -- is left to the caller to stop.
    Never raises."""
    try:
        with _lock:
            job = _jobs.get(str(job_id or ""))
            if job is None or not job.get(AWAITING) or job["state"] in OVER:
                return False
        fresh = _job_for_call(key, call, job_id, step, list(ids), _context(**context), time.time())
        if fresh["state"] != QUEUED or fresh.get("refine") or fresh.get("fixed"):
            return False
        if _takes_a_made_picture(fresh) or fresh.get("macro_id") != job.get("macro_id"):
            return False
        with _lock:
            if not job.get(AWAITING) or job["state"] in OVER:
                return False
            for name in _WORDS_FIELDS:
                if name in fresh:
                    job[name] = fresh[name]
            job["siblings"] = list(ids)
            job["steps"] = len(ids)
            job.pop(AWAITING, None)
            _touch(job)
            _save_locked()
            _lanes.notify_all()
        return True
    except Exception:
        logger.warning("Model Chain: a call's words could not be given to its picture",
                       exc_info=True)
        return False


def _await_words(job: dict, stop) -> None:
    """Hold the lane until ``job``'s words are there (:func:`fill_early`): raises
    :class:`_Cancelled` when it is stopped, its reply having stopped or written it again
    (:func:`drop_early`), and :class:`Refused` past :data:`AWAIT_SECONDS`."""
    ready = time.monotonic()
    with _lock:
        if not job.get(AWAITING):
            return
        _touch(job)
    deadline = ready + AWAIT_SECONDS
    with _lock:
        while job.get(AWAITING):
            if stop is not None and stop.is_set() or job["state"] in OVER:
                raise _Cancelled()
            left = deadline - time.monotonic()
            if left <= 0:
                job.pop(AWAITING, None)
                raise Refused("Its words never came.")
            _lanes.wait(timeout=min(left, 0.25))
    logger.info("Model Chain: Conversation+ macro @%s was ready %.1f s before its words were "
                "written", _logged(job.get("macro")), time.monotonic() - ready)


AHEAD = "ahead"
"""A job's mark: its refine pass is written ahead of its lane (:func:`_write_ahead`)."""


def _write_ahead_of(made: list) -> None:
    """Start writing ahead of their lane the prompts of a reply's calls that need the
    refine pass (2026-12-20: in the user's last reply of four, each such pass ran in the
    lane right before its picture, 20 s between pictures, while the card stood idle):
    one thread for the reply writes them in the order of its calls while the lane draws
    the calls before them (:func:`_write_ahead`), started with the lanes
    (:func:`_ensure_threads`). A call waiting for Run under Ask first is written by its
    lane once Run is pressed, as before. Never raises."""
    try:
        wanted = [job for job in made
                  if job.get("refine") and not job.get("reroll") and not job.get("pass_wait")
                  and job.get("state") == QUEUED]
        if not wanted:
            return
        with _lock:
            for job in wanted:
                job[AHEAD] = True
            _save_locked()
    except Exception:
        logger.warning("Model Chain: a reply's prompts could not be written ahead of their "
                       "lane; each is written when its turn comes", exc_info=True)


def _ensure_ahead_locked(job: dict) -> None:
    """A thread writing ``job``'s reply's refine passes, started where none is (under the
    lock)."""
    root = _root(job)
    thread = _ahead.get(root)
    if thread is not None and thread.is_alive():
        return
    thread = threading.Thread(target=_write_ahead, args=(root,), name="mc-plus-ahead", daemon=True)
    _ahead[root] = thread
    thread.start()


def _write_ahead(root: tuple) -> None:
    """Write, one at a time in the reply's order, the refine passes of ``root``'s calls
    marked :data:`AHEAD` that are still waiting. A call its lane took first is written
    there; a call cancelled while it is written stops. What it writes is the lane's own
    pass (:func:`_refine`), so its card says the same. Never raises."""
    import mc_llm_sessions as sessions
    import mc_plus_macros as macros

    job = None
    written = 0
    try:
        while True:
            # Its thread waits for another's message: so does its prompt (hold_except).
            _wait_unheld(type("Key", (), {"character": root[0], "thread_id": root[1]})())
            with _lock:
                waiting = sorted((other for other in _jobs.values()
                                  if other.get(AHEAD) and other.get("refine")
                                  and other["state"] == QUEUED and _root(other) == root),
                                 key=lambda other: int(other.get("step") or 0))
                if not waiting:
                    return
                job = waiting[0]
                held = {"job": sessions.Cancellation(), "model": sessions.Cancellation()}
                _cancels[job["id"]] = held
                job["state"] = WRITING
                job["status"] = "Writing its prompt…"
                _touch(job)
                _save_locked()
            record = macros.get(job.get("macro_id")) or macros.get(job.get("macro"))
            try:
                if record is None:
                    raise Refused(f"The macro @{job['macro']} is gone.")
                prompt, note = _refine(job, record, held["model"])
            except Refused as said:
                _end(job, FAILED, error=str(said))
                job = None
                continue
            except Exception as exc:
                logger.warning("Model Chain: a call's prompt could not be written ahead of "
                               "its lane", exc_info=True)
                said = f"{type(exc).__name__}: {exc}"
                _explained(said)
                _end(job, FAILED, error=said)
                job = None
                continue
            finally:
                with _lock:
                    for job_id, tokens in list(_cancels.items()):
                        if tokens is held:
                            _cancels.pop(job_id, None)
            with _lock:
                if held["job"].is_set() or job["state"] in OVER:
                    if job["state"] not in OVER:
                        _end_locked(job, CANCELLED)
                    job = None
                    continue
            said = f"Its draft ran as written: {note}." if note else ""
            _set(job, QUEUED, prompt=prompt, refine=False, status="",
                 note=_joined_note(job, said))
            written += 1
            job = None
            _wake()
    except Exception:
        logger.warning("Model Chain: Conversation+'s prompts written ahead stumbled", exc_info=True)
    finally:
        with _lock:
            if job is not None and job["state"] == WRITING:
                # Left half done: its lane writes it.
                job["state"] = QUEUED
                job["status"] = ""
                job.pop(AHEAD, None)
                _touch(job)
                _save_locked()
            if _ahead.get(root) is threading.current_thread():
                _ahead.pop(root, None)
            _lanes.notify_all()
        if written:
            logger.info("Model Chain: Conversation+ wrote %d call prompt(s) of a reply ahead "
                        "of their lane", written)


def drop_early(job_ids, why: str) -> None:
    """Stop calls started as their reply was written that the saved reply does not keep:
    it was not saved, or it reads otherwise. Their pictures, if any, are no reply's. Never
    raises."""
    for job_id in job_ids or ():
        try:
            cancel(job_id)
        except Refused:
            continue
        except Exception:
            logger.debug("Model Chain: an early call could not be stopped", exc_info=True)
        with _lock:
            job = _jobs.get(job_id)
            if job is not None:
                job["written"] = True
                job[DROPPED] = True
                _touch(job)
                _save_locked()
    if job_ids:
        logger.info("Model Chain: Conversation+: %d call(s) started as the reply was written "
                    "were stopped: %s", len(job_ids), why)


# ------------------------------------------------------------- what a page does --


def _object_macro(key, name) -> dict | None:
    """The thread's macro of an object a call names (``@object.info``), or None."""
    try:
        import mc_plus_objects

        return mc_plus_objects.temporary(key, name)
    except Exception:
        logger.debug("Model Chain: a thread's macros of objects could not be read", exc_info=True)
        return None


def _own(job_id: str) -> dict:
    _load()
    job = _known(job_id)
    if job is None:
        raise Refused("That job is gone.")
    return job


def run(job_id: str, prompt: str | None = None) -> dict:
    """Run a proposed job (B), with its prompt as changed on its card when it was, at
    the thread's Batch size and Reroll as they are when Run is pressed: Run starts every
    run of its Reroll, not the first alone (2026-12-17: Ask first decides whether a card
    runs, not how much of it). The Reroll of a macro that re-rolls (:func:`count_runs`) is
    that many runs of the call, one batch of the size each: those the reply made for it,
    one more kept with the reply for each it lacks, and those past the Reroll not run."""
    import mc_plus
    import mc_plus_macros as macros

    with _lock:
        job = _own(job_id)
        if job["state"] != PROPOSED:
            raise Refused("That job is not waiting for Run.")
        waiting = sorted(_in_count(job, (PROPOSED,)), key=lambda other: int(other.get("run") or 1))
    record = macros.get(job.get("macro_id")) or macros.get(job.get("macro"))
    if record is not None:
        for one in [job] + waiting:
            _loras_now(one, _key(job), record)
    batch = mc_plus.batch_for(_key(job), record) if record else job.get("batch")
    more, past = [], []
    if isinstance(batch, dict) and rerolls_its_count(record):
        wanted = 1 if job.get("count_of") else _thread_reroll(_key(job))
        batch = {"size": batch.get("size", 1), "count": 1}
        if not job.get("count_of"):
            past = waiting[max(wanted - 1, 0):]
            waiting = waiting[:max(wanted - 1, 0)]
            if wanted - 1 > len(waiting):
                head = dict(job, batch=batch)
                more = [_count_run(head, run, new_id()) for run in range(len(waiting) + 2, wanted + 1)]
                if not _keep_with_reply(job, [one["id"] for one in more]):
                    # The conversation is being written: what the count lacks runs as
                    # Forge's own Batch count, on the first run's prompt.
                    batch = {"size": batch["size"], "count": wanted - len(waiting)}
                    more = []
    with _lock:
        job = _own(job_id)
        if job["state"] != PROPOSED:
            raise Refused("That job is not waiting for Run.")
        for other in past:
            if other["state"] == PROPOSED:
                _end_locked(other, DISMISSED)
        for other in waiting + more:
            other["batch"] = {"size": batch_of({"batch": batch})["size"], "count": 1}
            other["state"] = QUEUED
            _touch(other)
            _jobs[other["id"]] = other
        job["batch"] = batch
        if prompt is not None and not job.get("fixed"):
            text = str(prompt).strip()[:MAX_PROMPT]
            if text:
                job["prompt"] = text
                job["refine"] = False
        job["state"] = QUEUED
        job["status"] = ""
        _touch(job)
        _save_locked()
    logger.info("Model Chain: Conversation+ job for @%s run", _logged(job["macro"]))
    _wake()
    return describe(job)


def _keep_with_reply(job: dict, ids: list) -> bool:
    """``ids`` kept with the reply that keeps ``job``, in a write of their own; False when
    the conversation is being written, or could not be changed."""
    import mc_llm_conversation_service as service
    from mc_llm_conversation_store import Receipt, StoreRefusal, ThreadBusy, transaction

    import mc_plus

    key = _key(job)

    def change(conversation):
        found = _locate(conversation, job["id"])
        if found is None:
            raise Refused("The reply that made it is gone.")
        mc_plus.keep_jobs(conversation, found[2], ids)
        return True

    try:
        committed = transaction(service.chats(), key, _unchecked(), change,
                                receipt=Receipt(operation_id=f"plus-{ids[0]}-count", action="plus_count"))
    except (ThreadBusy, StoreRefusal, Refused):
        logger.info("Model Chain: Conversation+ job for @%s: the rest of its count runs on one "
                    "prompt, its conversation being written", _logged(job.get("macro")))
        return False
    service.publish(service.CONVERSATION_CHANGED, key, revision=committed.revision)
    return True


def dismiss(job_id: str) -> dict:
    """Do not run a proposed job; its reply says so."""
    with _lock:
        job = _own(job_id)
        if job["state"] != PROPOSED:
            raise Refused("That job is not waiting for Run.")
        for other in _in_count(job, (PROPOSED,)):
            _end_locked(other, DISMISSED)
        _end_locked(job, DISMISSED)
    _wake()
    return describe(job)


def cancel(job_id: str) -> dict:
    """Stop a job: one waiting is not run, one writing its prompt or running is stopped
    where it is -- Forge's run interrupted, WanGP's job taken out of WanGP's queue, or
    stopped if WanGP is making it: Mini Paint NEO asks WanGP to stop that one task, and
    never another of WanGP's queue, which is the user's too."""
    import mc_plus_forge as forge

    with _lock:
        job = _own(job_id)
        if job["state"] in OVER:
            return describe(job)
        # The rest of its count does not run either.
        for other in _in_count(job, (PROPOSED, QUEUED)):
            _end_locked(other, CANCELLED)
        if job["state"] in (PROPOSED, QUEUED):
            _end_locked(job, CANCELLED)
            held = _cancels.get(job["id"])
            if held is not None:
                # Its prompt was being re-rolled ahead of its lane: that stops too.
                for token in held.values():
                    token.cancel()
            _wake()
            return describe(job)
        held = _cancels.get(job["id"])
        task = job.get("task") or ""
        job["status"] = "Stopping…"
        _touch(job)
    if held is not None:
        for token in held.values():
            token.cancel()
    if task and _lane_of(job) == FORGE:
        forge.interrupt(task)
    _wake()
    return describe(job)


LANE_WORDS = {FORGE: "image", WANGP: "video"}


def stop_lane(lane: str) -> dict:
    """Stop a queue: every Conversation+ job of ``lane`` -- Forge's pictures or WanGP's
    videos -- waiting for its turn, writing its prompt or running, from every thread,
    each ended as Cancelled (2026-12-12: "if there's a bunch of image or video requests
    sitting in the pipeline, it's going to stop me from doing something that I might
    want to do immediately. So I can see the queue breaker being right on the media
    being generated"). Those waiting go first, under one lock, so none starts as the
    running one stops; then the running one is stopped where it is, as its card's
    Cancel does -- Forge's run interrupted, WanGP's aborted (only ever ours). One
    waiting for Run under Ask first is no part of the queue and is left as it is.
    ``{ok, lane, stopped}``."""
    if lane not in LANE_WORDS:
        raise Refused("A queue is images or videos.")
    # An upscale, an edit and a mask are pictures' too: they stop with them.
    stopping = (lane, UPSCALE, QUICK) if lane == FORGE else (lane,)
    _load()
    with _lock:
        waiting = [job for job in _jobs.values()
                   if _lane_of(job) in stopping and job["state"] == QUEUED]
        for job in waiting:
            _end_locked(job, CANCELLED)
        busy = [job["id"] for job in _jobs.values()
                if _lane_of(job) in stopping and job["state"] in (WRITING, RUNNING)]
    for job_id in busy:
        cancel(job_id)
    stopped = len(waiting) + len(busy)
    logger.info("Model Chain: Conversation+ — the %s queue was stopped: %s job(s)",
                LANE_WORDS[lane], stopped)
    _wake()
    return {"ok": True, "lane": lane, "stopped": stopped}


def _allowed(record: dict, changes) -> dict:
    """``changes`` less what ``record`` does not let the model change now: a job runs, and
    its card says, only that. A change kept on a job from before -- Again on a job run
    while a setting was ticked, a tick taken off while a job waited -- runs as the macro
    has it (2026-12-09: "it should not be changing these values")."""
    import mc_plus_macros as macros

    allowed = macros.allowed_keys(record)
    return {key: value for key, value in (changes or {}).items() if key in allowed}


def wrote(job: dict) -> str:
    """Where ``job``'s prompt was first written (:data:`WROTE_REPLY`, :data:`WROTE_REFINE`
    or :data:`WROTE_FIXED`); a job kept from before it was recorded is read by how its
    prompt would have been written."""
    if job.get("fixed"):
        return WROTE_FIXED
    if job.get("wrote") in (WROTE_REPLY, WROTE_REFINE):
        return job["wrote"]
    return WROTE_REFINE if job.get("chosen") or not str(job.get("draft") or "").strip() else WROTE_REPLY


def again(job_id: str, reroll: bool = False, thread: str = "", keep_seed: bool = False,
          source: dict | None = None) -> dict:
    """Run a job's call once more: a new job on the same reply, with the prompt the
    last one ran (or its draft, written again, when it never got one).

    Again is one run, the bar's Batch size of pictures, the same prompt and a new seed
    (2026-12-17: "Again, should use my batch size from the settings bar").

    ``reroll``: the card's Reroll, as many runs as the bar's Reroll says, each with its
    prompt written again (2026-12-17: "if I hit reroll on any one of those, then I would
    get four more images, because the reroll button adheres to the value"; and before
    it, 2026-12-10: "the cache up to the point of creating the prompt ... and then just a
    different seed"): where it was first written -- the reply's own call, continued from
    the reply's words before it, or the refine pass -- from the thread as it was then
    (:func:`_reroll`), ahead of its lane (:func:`_roll`). A fixed prompt has nothing to
    re-roll.

    ``thread``: the thread whose card was pressed -- a branch shows the cards of the
    replies it copied, and their runs again are the branch's. An edit is given the
    picture the message its reply answers carried, whatever its call named, as its first
    run was (:func:`_only_your_pictures`; 2026-12-14: "when I retry a previously run
    generation ... the retry is not using my input image").

    ``keep_seed``: at the seed the last one ran at, for a run whose LoRAs you chose
    (:mod:`mc_plus_compare`), so what is different is the LoRAs.

    ``source``: another prompt for it, as :func:`add_run` takes one -- the boxes you moved
    (:mod:`mc_plus_boxes`)."""
    import mc_llm_conversation_service as service
    from mc_llm_conversation_store import Receipt, StoreRefusal, ThreadBusy, transaction

    import mc_plus
    import mc_plus_macros as macros

    with _lock:
        old = _own(job_id)
        if old["state"] not in OVER:
            raise Refused("That job has not finished.")
        if reroll and wrote(old) == WROTE_FIXED:
            raise Refused(f"@{old['macro']} always runs the prompt it was given: there is no "
                          "prompt to re-roll.")
        fresh = copy.deepcopy(old)
    record = macros.get(old.get("macro_id")) or macros.get(old.get("macro"))
    if record is not None:
        fresh["changes"] = _allowed(record, fresh.get("changes"))
        # As many pictures as the thread's bar says now (2026-12-10: "i want to be able
        # to get lots more results to choose from quickly").
        fresh["batch"] = mc_plus.batch_for(_key(old), record)
    fresh.pop("count_of", None)
    fresh.pop("run", None)
    # What it runs with is written when it runs: the old run's LoRAs, seed and size are
    # the old run's.
    for recorded in RAN_KEYS + _EARLY_MARKS:
        fresh.pop(recorded, None)
    # Again is another take: a new seed, whatever the call or the macro fixed. Re-roll
    # prompt keeps the seed the call asked for, so its new prompt is seen on it.
    fresh["seed_new"] = not reroll and not keep_seed
    if keep_seed and _is_seed(old.get("seed")):
        fresh["seed_kept"] = old["seed"]
    fresh.update({"id": new_id(), "state": QUEUED, "status": "", "error": "",
                  "note": " ".join(part for part in ((source or {}).get("note")
                                                     or (CHOSEN_LORAS if keep_seed else ""),
                                                     old.get("worked_from") or "",
                                                     mc_plus.batch_note(_key(old), record) if record else "")
                                   if part),
                  "created": time.time(), "started": 0.0, "finished": 0.0, "task": "",
                  "wangp_job": "", "outputs": [], "size": None, "written": False, "seq": 1,
                  "progress": None, "reroll": None, "wrote": wrote(old)})
    if source is not None:
        _given_prompt(fresh, source)
    if reroll:
        fresh.update({"prompt": "", "refine": True, "reroll": {"how": wrote(old), "of": old["id"]},
                      "pass_wait": True})
        # Written anew, so in the shape the thread's BBox asks for now.
        fresh["bbox"] = bool(mc_plus.state(_key(old))["bbox"])
    # A job that ran has its prompt and no refine left; one that never got a prompt
    # keeps its own: written again when the model chose it.
    key = _key(old)
    if str(thread or "").strip() and str(thread).strip() != key.thread_id:
        from mc_llm_conversation_store import Key

        key = Key(character=key.character, thread_id=str(thread).strip())
        fresh["thread_id"] = key.thread_id
    if record is not None:
        _loras_now(fresh, key, record)
    # The card's Reroll: the bar's Reroll of the thread pressed in, that many runs on the
    # card, every one with its prompt re-rolled. Again is one run, a new seed.
    made = [fresh]
    count = _thread_reroll(key) if record is not None and reroll else 1
    if count > 1 and rerolls_its_count(record):
        fresh["batch"] = {"size": batch_of(fresh)["size"], "count": 1}
        made.extend(_count_run(fresh, run, new_id()) for run in range(2, count + 1))

    def change(conversation):
        found = _locate(conversation, old["id"])
        if found is None:
            raise Refused("The reply that made it is gone.")
        reply, _, text = found
        if record is not None:
            yours = _pictures_before(key, conversation, reply)
            for one in made:
                _only_your_pictures(one, record, yours)
        mc_plus.adopt_jobs(conversation)
        mc_plus.keep_jobs(conversation, text, [one["id"] for one in made])
        return True

    try:
        committed = transaction(service.chats(), key, _unchecked(), change,
                                receipt=Receipt(operation_id=f"plus-{fresh['id']}-again",
                                                action="plus_again"))
    except ThreadBusy:
        raise Refused("A reply is being written in this conversation. Press again when it is done.")
    except StoreRefusal as refusal:
        raise Refused(str(refusal) or "The conversation could not be changed.")
    with _lock:
        for one in made:
            _jobs[one["id"]] = one
        _save_locked()
    service.publish(service.CONVERSATION_CHANGED, key, revision=committed.revision)
    logger.info("Model Chain: Conversation+ job for @%s %s%s", _logged(fresh["macro"]),
                "run again with its prompt re-rolled" if reroll else "run again",
                f", {len(made)} runs, each with its prompt re-rolled" if len(made) > 1 else "")
    _wake()
    return describe(fresh)


def newest_run(key, macro_id: str, shown=None) -> dict | None:
    """The newest run of a macro ``key``'s thread shows that has ended with a prompt it ran
    -- one that failed among them, which a change of its LoRAs may be for -- as it is kept,
    or None (:mod:`mc_plus_compare`). ``shown``: the ids of the jobs its replies show, read
    from the thread when not given."""
    _load()
    shown = _shown_in(key) if shown is None else set(shown)

    def of(jobs):
        return [job for job in jobs
                if job.get("macro_id") == macro_id and job["state"] in (DONE, FAILED, CANCELLED)
                and (str(job.get("prompt") or "").strip() or job.get("fixed"))
                and not job.get(DROPPED)
                and ((job.get("character") == key.character and job.get("thread_id") == key.thread_id)
                     or job["id"] in shown)]

    with _lock:
        mine = of(_jobs.values())
    if not mine:
        # Older than every job in memory: read only where none of those is one.
        older = [_known(job_id) for job_id in shown] + _older(key)
        mine = of({job["id"]: job for job in older if job is not None}.values())
    if not mine:
        return None
    with _lock:
        return copy.deepcopy(max(mine, key=lambda job: (float(job.get("started") or 0.0),
                                                        float(job.get("created") or 0.0))))


def run_in_reply(conversation, index: int, macro_id: str) -> str:
    """The id of the newest run of a macro that the reply at ``index`` shows, or ``""``."""
    import mc_plus

    messages = list(getattr(conversation, "messages", None) or ())
    if not 0 <= index < len(messages):
        return ""
    ids = mc_plus.reply_jobs(conversation).get(mc_plus.digest(messages[index].text)) or []
    found = [_known(item) for item in ids]
    mine = [job for job in found if job is not None and job.get("macro_id") == macro_id
            and job["state"] in OVER]
    return max(mine, key=lambda job: float(job.get("created") or 0.0))["id"] if mine else ""


def named_inputs(job: dict) -> dict:
    """``job``'s pictures as another reply can name them: ``@image.N`` each, a word that
    is its own reply's or its own moment's (``@step.1``, ``@output.last``) read as the
    picture it was."""
    import mc_plus

    def number_of(output_job):
        return next((int(item["number"]) for item in (output_job or {}).get("outputs") or []
                     if item.get("kind") == "image" and item.get("number")), 0)

    found = {}
    for slot, raw in (job.get("inputs") or {}).items():
        if raw == mc_plus.NO_PICTURE or slot == "mask" and not str(raw).lower().startswith("@step."):
            found[slot] = raw
            continue
        if slot == "mask":
            siblings, at = job.get("siblings") or [], int(str(raw).rsplit(".", 1)[1])
            maker = _known(siblings[at - 1]) if 1 <= at <= len(siblings) else None
            if isinstance((maker or {}).get("mask"), dict):
                found[slot] = f"@mask.{maker['mask']['number']}"
            continue
        words = []
        for ref in mc_plus.picture_refs(raw):
            match = mc_plus.REFERENCE.match(ref)
            if match.group(1):
                words.append(ref)
                continue
            with _lock:
                if match.group(4):
                    siblings = job.get("siblings") or []
                    at = int(match.group(5))
                    number = number_of(_known(siblings[at - 1])) if 1 <= at <= len(siblings) else 0
                else:
                    before = [other for other in _jobs.values()
                              if other.get("character") == job.get("character")
                              and other.get("thread_id") == job.get("thread_id")
                              and other["state"] == DONE and other["id"] != job.get("id")
                              and float(other.get("finished") or 0.0) <= float(job.get("started") or 0.0)
                              and number_of(other)]
                    number = number_of(max(before, key=lambda other: float(other.get("finished") or 0.0))) \
                        if before else 0
            if number:
                words.append(f"@image.{number}")
        if words:
            found[slot] = " ".join(words)
    return found


def _given_prompt(job: dict, source: dict) -> None:
    """``job`` given ``source``'s prompt, in place: as it is, or -- ``source["boxes"]`` --
    once the model has written what is missing of it (:func:`mc_plus_boxes.write_prompt`)."""
    written_first = source.get("boxes")
    job.pop("boxes", None)
    job.update(prompt="" if written_first else str(source.get("prompt") or "")[:MAX_PROMPT],
               refine=bool(written_first), wrote=WROTE_REPLY, fixed=False,
               bbox=bool(source.get("bbox")))
    if written_first:
        job["boxes"] = copy.deepcopy(written_first)
    if _is_seed(source.get("seed")):
        job["seed_kept"] = int(source["seed"])


def add_run(key, record: dict, index: int, source: dict) -> dict:
    """A run of ``record`` put in the reply at ``index``, which made none of it yet: its call
    written at the reply's end, as the model would have written it, and run
    (:mod:`mc_plus_compare`'s Apply & run). ``source``: what to run -- ``prompt``,
    ``inputs``, ``changes``, ``seed``, and the ``wildcards``, ``given`` and ``bbox`` it was
    first run with; ``note``, what its card says; ``boxes`` (:func:`_given_prompt`). Raises :class:`Refused`."""
    import mc_llm_conversation_service as service
    import mc_llm_thinking
    from mc_llm_conversation_store import Receipt, StoreRefusal, ThreadBusy, transaction
    from prompt_master.chat.history import ASSISTANT

    import mc_plus
    import mc_plus_macros as macros

    _load()
    prompt = str(source.get("prompt") or "").strip()[:MAX_PROMPT]
    # Boxes moved by hand run in place of a fixed prompt too.
    fixed = record["prompt"]["mode"] == macros.FIXED and not source.get("bbox_moved")
    changes = {name: value for name, value in _allowed(record, source.get("changes")).items()
               if name != "seed"}
    inputs = dict(source.get("inputs") or {}) if macros.takes_pictures(record) else {}
    job_id = new_id()
    made = {}

    def change(conversation):
        messages = conversation.messages
        if not 0 <= index < len(messages) or messages[index].role != ASSISTANT:
            raise Refused("The reply it belongs to is gone.")
        message = messages[index]
        text = message.text
        mc_plus.adopt_jobs(conversation)
        kept = mc_plus.reply_jobs(conversation).get(mc_plus.digest(text)) or []
        changed = text.rstrip() + "\n\n" + mc_plus.written(
            record["name"], "" if fixed else prompt, inputs, fixed, changes)
        call = mc_plus.calls(changed)[-1]
        step = len(mc_plus.calls(changed))
        # Its place among the reply's calls, and each other call's first run in its own.
        ids = [""] * step
        with _lock:
            for item in kept:
                other = _known(item)
                at = int((other or {}).get("step") or 0)
                if other is not None and 1 <= at < step and call_of(other) == item:
                    ids[at - 1] = item
        ids[-1] = job_id
        context = _context(named=(record["name"],), given=source.get("given") or "",
                           wildcards=source.get("wildcards"), bbox=bool(source.get("bbox")))
        job = _job_for_call(key, call, job_id, step, ids, context, time.time())
        if job["state"] == QUEUED and not fixed:
            _given_prompt(job, dict(source, prompt=prompt))
        elif _is_seed(source.get("seed")):
            job["seed_kept"] = int(source["seed"])
        job["note"] = " ".join(part for part in (source.get("note") or CHOSEN_LORAS,
                                                 job.get("note") or "") if part)
        reasoning = mc_llm_thinking.reasoning_for(conversation, text)
        message.versions[message.active] = changed
        mc_plus.keep_jobs(conversation, changed, [job_id], replace=text)
        if reasoning:
            mc_llm_thinking.keep(conversation, changed, reasoning)
        made["job"] = job
        return True

    try:
        committed = transaction(service.chats(), key, _unchecked(), change,
                                receipt=Receipt(operation_id=f"plus-{job_id}-chosen",
                                                action="plus_chosen"))
    except ThreadBusy:
        raise Refused("A reply is being written in this conversation. Press again when it is done.")
    except StoreRefusal as refusal:
        raise Refused(str(refusal) or "The conversation could not be changed.")
    job = made["job"]
    with _lock:
        _jobs[job_id] = job
        _save_locked()
    service.publish(service.CONVERSATION_CHANGED, key, revision=committed.revision)
    logger.info("Model Chain: Conversation+ job for @%s run with %s", _logged(record["name"]),
                "the boxes you moved" if source.get("bbox_moved") else "the LoRAs chosen for it")
    _say_failure(job)
    _wake()
    return describe(job)


def _drop_mask(job_id: str) -> None:
    for name in (mask_name(job_id), mask_view_name(job_id), small_name(mask_view_name(job_id))):
        try:
            (outputs_root() / name).unlink(missing_ok=True)
        except OSError:
            pass


def forget(key, shown=None, made=()) -> None:
    """A thread deleted: its jobs stop and go, and what they made with them. ``shown``: the
    jobs its replies showed, by reply; ``made``: the records it had numbered. Its older jobs
    are found by both."""
    import mc_plus_old_jobs

    _load()
    ids = [str(item) for value in (shown or {}).values() if isinstance(value, list) for item in value]
    older = [_known(job_id) for job_id in dict.fromkeys(ids + mc_plus_old_jobs.job_ids(made))]
    with _lock:
        gone = [job for job in list(_jobs.values())
                + [job for job in older if job is not None and job["id"] not in _jobs]
                if job.get("character") == key.character and job.get("thread_id") == key.thread_id]
    # What another thread still shows -- a branch's copies of this thread's replies --
    # stays, and is that thread's now (2026-12-14: "it should be recallable by any
    # thread that needs that content").
    try:
        import mc_plus

        kept = mc_plus.keepers(key.character, key.thread_id, shown) if gone else {}
    except Exception:
        logger.debug("Model Chain: could not read which threads show a thread's jobs", exc_info=True)
        kept = {}
    moved = [job for job in gone if job.get("id") in kept]
    if moved:
        with _lock:
            for job in moved:
                job["thread_id"] = kept[job["id"]]
                _touch(job)
            put_by = [copy.deepcopy(job) for job in moved if job["id"] not in _jobs]
            _save_locked()
        for job in put_by:
            mc_plus_old_jobs.keep(job)
        logger.info("Model Chain: Conversation+ kept %d job(s) of a deleted thread that another "
                    "thread still shows", len(moved))
    gone = [job for job in gone if job.get("id") not in kept]
    for job in gone:
        if job["state"] not in OVER:
            try:
                cancel(job["id"])
            except Refused:
                pass
    with _lock:
        for job in gone:
            job["written"] = True
            _jobs.pop(job["id"], None)
            _old.pop(job["id"], None)
            # Deleted, not lost: never made again.
            _lost.add(job["id"])
            mc_plus_old_jobs.drop(job["id"])
            if isinstance(job.get("mask"), dict):
                _drop_mask(job["id"])
            for index, output in enumerate(job.get("outputs") or [], start=1):
                try:
                    if output.get("file"):
                        (outputs_root() / output["file"]).unlink(missing_ok=True)
                        (outputs_root() / small_name(output["file"])).unlink(missing_ok=True)
                        import mc_screen_copy

                        mc_screen_copy.drop(outputs_root() / output["file"])
                    # A video's first frame, kept for the @video list.
                    (outputs_root() / first_name(job["id"], index)).unlink(missing_ok=True)
                except OSError:
                    pass
        if gone:
            _save_locked()


# ------------------------------------------------------------------- the lanes --


def start() -> None:
    """Start the lanes and the writer, and write what earlier jobs left unwritten; and,
    once, make again the records that were lost (:func:`_recall_all`)."""
    _load()
    _ensure_threads()
    with _lock:
        if "rebuild" in _threads:
            return
        _threads["rebuild"] = threading.Thread(target=_rebuilder, name="mc-plus-jobs-rebuild",
                                               daemon=True)
        _threads["rebuild"].start()


def _wake() -> None:
    _ensure_threads()
    with _lock:
        _lanes.notify_all()
        _writes.notify_all()


def _thread_of(job: dict) -> tuple:
    return (str(job.get("character") or ""), str(job.get("thread_id") or ""))


def _ident(key) -> tuple:
    return (str(getattr(key, "character", "") or ""), str(getattr(key, "thread_id", "") or ""))


def on_screen(key) -> None:
    """``key``'s thread is the one on screen: its queued jobs go first in every lane
    (2026-12-21: "The picture queue always serves the thread on screen first")."""
    with _lock:
        _screen["thread"] = _ident(key)
        _lanes.notify_all()


def hold_except(key) -> set:
    """A message in ``key``'s thread goes first: every other thread with work still to do
    -- a picture not started, a prompt pass to write, a Count to go on -- waits until it is
    opened (:func:`release`). A job running goes on to its end. The threads held."""
    mine = _ident(key)
    with _lock:
        _load()
        threads = {_thread_of(job) for job in _jobs.values()
                   if job["state"] not in OVER and _thread_of(job) != mine}
        _held.update(threads)
        _screen["thread"] = mine
        _lanes.notify_all()
    return threads


def release(key) -> bool:
    """``key``'s thread is opened: its work goes on. Whether it was held."""
    ident = _ident(key)
    with _lock:
        was = ident in _held
        _held.discard(ident)
        _lanes.notify_all()
    if was:
        _wake()
    return was


def held(key) -> bool:
    with _lock:
        return _ident(key) in _held


def _wait_unheld(key, stop=None) -> bool:
    """Wait while ``key``'s thread is held: whether it is let go (False when ``stop``)."""
    ident = _ident(key)
    with _lock:
        while ident in _held:
            if stop is not None and stop.is_set():
                return False
            _lanes.wait(timeout=0.5)
    return True


def _ensure_threads() -> None:
    with _lock:
        for name, target, args in ((FORGE, _lane, (FORGE,)), (WANGP, _lane, (WANGP,)),
                                   (UPSCALE, _lane, (UPSCALE,)), (QUICK, _lane, (QUICK,)),
                                   ("writer", _writer, ())):
            thread = _threads.get(name)
            if thread is not None and thread.is_alive():
                continue
            thread = threading.Thread(target=target, args=args, name=f"mc-plus-{name}",
                                      daemon=True)
            _threads[name] = thread
            thread.start()
        # Rerolled runs' prompts are written ahead of their lane, while it runs the passes
        # before them (2026-12-17: the user took the recommendation).
        for job in list(_jobs.values()):
            if job.get("pass_wait") and job["state"] == QUEUED:
                _ensure_roller_locked(job)
            elif job.get(AHEAD) and job.get("refine") and job["state"] == QUEUED:
                # A reply's refine passes are written ahead of their lane too (2026-12-20).
                _ensure_ahead_locked(job)


def _waits_for_the_llm(lane: str) -> bool:
    """Whether this lane's next picture waits for the language model, which has the card
    they share and work left on it (:mod:`mc_card_queue`). Asked with nothing locked, and
    only with something queued."""
    if lane != FORGE:
        return False
    with _lock:
        queued = any(job["state"] == QUEUED and _lane_of(job) == FORGE for job in _jobs.values())
    import mc_card_queue

    waits = queued and mc_card_queue.image_waits()
    _behind_the_llm["now"] = waits
    return waits


def _prompt_needed(job: dict) -> bool:
    return bool(job.get("pass_wait") or job.get("refine") or job.get(AWAITING))


def prompts_to_write() -> bool:
    """Whether a prompt of a queued call is still the language model's to write, or being
    written: on a shared card every prompt is written before the pictures start."""
    with _lock:
        return any(job["state"] == WRITING
                   or (job["state"] == QUEUED and _prompt_needed(job)
                       and _thread_of(job) not in _held)
                   for job in _jobs.values())


def pictures_running() -> int:
    with _lock:
        return sum(1 for job in _jobs.values()
                   if job["state"] == RUNNING and _lane_of(job) == FORGE)


def pictures_ready() -> int:
    """The pictures the lane can make without another word from the language model: the one
    running, and each queued one whose prompt is written and whose earlier calls are over
    or are such pictures too."""
    with _lock:
        ready = set()
        for job in sorted((job for job in _jobs.values() if _lane_of(job) == FORGE),
                          key=lambda one: (one["created"], int(one.get("run") or 1),
                                           int(one.get("step") or 0))):
            if job["state"] == RUNNING:
                ready.add(job["id"])
            elif (job["state"] == QUEUED and not _prompt_needed(job)
                    and _thread_of(job) not in _held):
                earlier = [_jobs.get(one)
                           for one in job["siblings"][:max(int(job["step"]) - 1, 0)]]
                if all(one is None or one["state"] in OVER or one["id"] in ready
                       for one in earlier):
                    ready.add(job["id"])
        return len(ready)


def _write_first_locked(queued: list) -> None:
    """On a card shared with the language model, the prompts the lane would have written
    one before each picture are all written ahead of it (:func:`_write_ahead`)."""
    for job in queued:
        if job.get("refine") and not (job.get("reroll") or job.get("pass_wait")
                                      or job.get(AWAITING)):
            job[AHEAD] = True
            _ensure_ahead_locked(job)


def _lane(lane: str) -> None:
    import mc_card_queue

    with mc_card_queue.lane_thread():
        _lane_loop(lane)


def _lane_loop(lane: str) -> None:
    import mc_card_queue

    while True:
        try:
            if _waits_for_the_llm(lane):
                time.sleep(mc_card_queue.POLL_SECONDS)
                continue
            job = _next(lane)
        except Exception:
            logger.warning("Model Chain: Conversation+'s %s lane could not choose a job", lane,
                           exc_info=True)
            job = None
        if job is None:
            with _lock:
                _lanes.wait(timeout=1.0)
            continue
        try:
            _work(job)
        except Exception as exc:
            logger.warning("Model Chain: a Conversation+ job for @%s failed",
                           _logged(job.get("macro")), exc_info=True)
            said = f"{type(exc).__name__}: {exc}"
            _explained(said)
            with _lock:
                if job["state"] not in OVER:
                    _end_locked(job, FAILED, error=said)
        finally:
            with _lock:
                _cancels.pop(job["id"], None)


def _next(lane: str) -> dict | None:
    """The next job this lane may take, marked as taken: the oldest queued whose
    earlier calls are all over, pass by pass -- a reply's calls run once each, then each
    again with its first reroll, and so on (2026-12-17: "it creates 3 images, then
    rerolls, then creates 3 more"). A rerolled run whose prompt its roller is writing
    is passed over (:func:`_roll`); one with no roller is taken, and the lane writes its
    pass itself (:func:`_work`). A job whose input was never made ends here."""
    import mc_llm_sessions as sessions

    import mc_card_queue

    shared = lane == FORGE and mc_card_queue.shares()
    with _lock:
        _load()
        # The thread on screen first; a thread whose work waits for another's message
        # not at all (hold_except).
        screen = _screen["thread"]
        queued = sorted((job for job in _jobs.values()
                         if job["state"] == QUEUED and _lane_of(job) == lane
                         and _thread_of(job) not in _held),
                        # Of one reply's calls, those started as it was written first: one
                        # passed over then still has its prompt to be written.
                        key=lambda job: (_thread_of(job) != screen, job["created"],
                                         int(job.get("run") or 1), not job.get(EARLY), job["step"]))
        if shared:
            _write_first_locked(queued)
        for job in queued:
            if shared and job.get(AHEAD) and job.get("refine"):
                writer = _ahead.get(_root(job))
                if writer is not None and writer.is_alive():
                    continue
            if job.get("pass_wait"):
                roller = _rollers.get(_root(job))
                if roller is not None and roller.is_alive():
                    continue
            earlier = [_jobs.get(sibling) for sibling in job["siblings"][:max(job["step"] - 1, 0)]]
            # One started as its reply was written takes no other call's picture.
            if not job.get(EARLY) and any(sibling is not None and sibling["state"] not in OVER
                                          for sibling in earlier):
                continue
            blocked = _blocked_by(job)
            if blocked:
                _end_locked(job, NOT_STARTED, error=blocked)
                continue
            job["state"] = WRITING if job["refine"] else RUNNING
            job["status"] = ""
            job["started"] = time.time()
            _touch(job)
            _cancels[job["id"]] = {"job": sessions.Cancellation(), "model": sessions.Cancellation()}
            _save_locked()
            return job
    return None


def _pictures_before(key, conversation, reply) -> list:
    """``@image.N`` for each picture the message ``reply`` answers carried, first to
    last (:func:`mc_llm_conversation_ops._your_pictures`); empty when it carried none.
    Never raises."""
    try:
        import mc_llm_conversation_ops as ops

        messages = list(getattr(conversation, "messages", None) or ())
        at = next(index for index, message in enumerate(messages) if message is reply)
        if at and (getattr(messages[at - 1], "compare", None) or getattr(messages[at - 1], "boxes", None)):
            # Pictures it named to compare the LoRAs of, or to open the boxes of, not to edit.
            return []
        return ops._your_pictures(key, messages[:at])
    except Exception:
        logger.debug("Model Chain: could not read the pictures a reply's message carried",
                     exc_info=True)
        return []


def _only_your_pictures(job: dict, record: dict, pictures: list) -> None:
    """An edit's pictures are those your message carried, in the order you attached them:
    a call that names another -- the newest picture a macro made, an earlier call's, or an
    ``@image.N`` your message did not carry -- or none is given every picture your message
    carried instead, so every edit of one reply edits the pictures you gave it, however
    many it makes (2026-12-14: "only the image i provided in the prompt should be input
    image for all 3 generations"; "when i attach an image to a message, i need the LLM to
    know about them in the order they were attached"). A call that names only pictures of
    yours keeps its own order: "use the second as the base". A message with no picture
    changes nothing: a call then edits what it names, as before."""
    import mc_plus
    import mc_plus_macros as macros

    if not pictures or job.get("state") == FAILED:
        return
    if not macros.takes_pictures(record):
        return
    if record["kind"] == macros.REF_VIDEO:
        _your_reference(job, pictures)
        return
    if job.get("target") in TOOL_TARGETS and (job.get("inputs") or {}).get("picture"):
        # Any picture of the conversation may be upscaled, edited or masked, one this reply
        # makes included.
        return
    inputs = job.get("inputs") or {}
    raw = str(inputs.get("picture") or inputs.get("first") or "").strip()
    named = mc_plus.picture_refs(raw)
    if named and job.get("passed_on") or inputs.get("mask"):
        # What an edit or a mask of the same reply made, or the picture a mask is of.
        return
    yours = {picture.lower() for picture in pictures}
    if named and all(ref.lower() in yours for ref in named):
        return
    if not named and record.get("optional_picture"):
        # A macro of an object's settings called with no picture makes one of words.
        return
    inputs = {slot: ref for slot, ref in inputs.items() if slot not in ("picture", "first")}
    inputs["picture"] = " ".join(pictures)
    job["inputs"] = inputs
    if named:
        logger.info("Model Chain: Conversation+ job for @%s edits %s, the pictures your message "
                    "carried, where its call named %s", _logged(job["macro"]), inputs["picture"],
                    " ".join(named))


def _your_reference(job: dict, pictures: list) -> None:
    """The pictures of a reference to video in a reply to a message that carried or named
    ``pictures``: a first and a last frame stay as its call names them -- you asked for
    those -- and its reference is one of yours. A call whose ``picture`` names another, or
    that names none, is given the first of yours that is not already a frame: a picture
    you gave no place is the reference (2026-12-23). Named several, those that are its
    frames are no reference. With every picture of yours a frame it has no reference, nor
    with ``picture="none"``, which is kept."""
    import mc_plus

    inputs = dict(job.get("inputs") or {})
    if inputs.get("picture") == mc_plus.NO_PICTURE:
        return
    frames = {str(inputs[slot]).lower() for slot in ("first", "last") if inputs.get(slot)}
    named = mc_plus.picture_refs(inputs.get("picture") or "")
    yours = {picture.lower() for picture in pictures}
    kept = [ref for ref in named if ref.lower() in yours]
    if len(kept) > 1:
        kept = [ref for ref in kept if ref.lower() not in frames] or kept[:1]
    if not kept:
        kept = [ref for ref in pictures if ref.lower() not in frames][:1]
    inputs.pop("picture", None)
    if kept:
        inputs["picture"] = " ".join(kept)
    job["inputs"] = inputs
    if named and not any(ref.lower() in yours for ref in named):
        logger.info("Model Chain: Conversation+ job for @%s works from %s of your message as its "
                    "reference, where its call named %s", _logged(job["macro"]),
                    inputs.get("picture") or "no picture", " ".join(named))


def _from_offered(job: dict, record: dict, offered) -> None:
    """An edit of a reply to a message that carried and named nothing: given what the last
    request worked from when its call names none, and its card saying what it worked from
    -- the last result, or the pictures worked from again (2026-12-19: "If I'm satisfied,
    that means all the media in the last row ... if I'm not satisfied, it means all the
    media that I had attached to the last message that I provided with attachments")."""
    import mc_plus
    import mc_plus_macros as macros

    if not isinstance(offered, dict) or job.get("state") == FAILED:
        return
    if not macros.takes_pictures(record) or job.get("target") in TOOL_TARGETS:
        return
    results = [str(word) for word in offered.get("results") or ()]
    base = [str(word) for word in offered.get("base") or ()]
    inputs = dict(job.get("inputs") or {})
    if record["kind"] == macros.REF_VIDEO and inputs.get("picture") == mc_plus.NO_PICTURE:
        return
    named = mc_plus.picture_refs(inputs.get("picture") or inputs.get("first") or "")
    if not named:
        if not base or record.get("optional_picture"):
            return
        frame = record["kind"] == macros.REF_VIDEO
        inputs = {slot: ref for slot, ref in inputs.items()
                  if slot != "picture" and (frame or slot != "first")}
        inputs["picture"] = " ".join(base)
        job["inputs"] = inputs
        named = list(base)
        said = f"Its call named no picture, so it worked again from {' '.join(base)}."
    else:
        lower = [ref.lower() for ref in named]
        if results and all(ref in [word.lower() for word in results] for ref in lower):
            said = f"It worked from your last result: {' '.join(named)}."
        elif base and all(ref in [word.lower() for word in base] for ref in lower):
            said = f"It worked again from {' '.join(named)}."
        else:
            return
    job["worked_from"] = said
    job["note"] = " ".join(part for part in (job.get("note") or "", said) if part)


def _blocked_by(job: dict) -> str:
    """Why an input of ``job`` from an earlier call cannot be had, or ``""``."""
    import mc_plus

    refs = [(slot, ref) for slot, value in (job.get("inputs") or {}).items()
            for ref in (mc_plus.picture_refs(value) or [str(value)])]
    for slot, ref in refs:
        match = mc_plus.REFERENCE.match(str(ref))
        if match and match.group(4):
            number = int(match.group(5))
            siblings = job.get("siblings") or []
            sibling = _known(siblings[number - 1]) if 1 <= number <= len(siblings) else None
            if sibling is None or number >= job["step"]:
                return f"{ref} names no earlier call of this reply."
            if slot == "mask":
                if sibling["state"] != DONE or not isinstance(sibling.get("mask"), dict):
                    return f"step {number} did not make its mask."
            elif sibling["state"] != DONE or not any(item.get("kind") == "image"
                                                       for item in sibling.get("outputs") or []):
                return f"step {number} did not make its picture."
    return ""


_changes = {"from": secrets.token_hex(4), "count": 0, "jobs": {}, "began": time.time()}
"""Which jobs changed since this process started, in order: ``jobs`` the count at each one's
last change, ``from`` this process, whose counts mean nothing to another."""


def _touch(job: dict) -> None:
    """A job changed: what a page compares two readings of it by."""
    job["seq"] = int(job.get("seq") or 0) + 1
    with _lock:
        _changes["count"] += 1
        _changes["jobs"][job.get("id")] = _changes["count"]


def changes_at() -> str:
    """Where the changes stand now, for a page to ask :func:`for_thread` from next time."""
    with _lock:
        return f"{_changes['from']}.{_changes['count']}"


def _changed_after(job: dict, since: int) -> bool:
    """Whether ``job`` changed after the count ``since``. One with no change counted is as it
    was read from its file, or was made over (refused as it was made): told each time."""
    count = _changes["jobs"].get(job.get("id"))
    return count > since if count is not None else float(job.get("created") or 0.0) >= _changes["began"]


def changes_since(said) -> int | None:
    """The count :func:`changes_at` said, or None for one of another process or none."""
    came_from, _, count = str(said or "").partition(".")
    return int(count) if came_from == _changes["from"] and count.isdigit() else None


def _live(job: dict, **changes) -> None:
    """What a job says while it works -- its line and its progress, which change twice
    a second -- changed for the pages without writing the file each time: a job taken
    up again after a restart starts its saying afresh. Its ``seq`` is left as it is, so
    a page paints the change into the card it has (``paintLive``) rather than making
    the card again."""
    with _lock:
        job.update(changes)


def _set(job: dict, state: str = "", **changes) -> None:
    with _lock:
        if state:
            job["state"] = state
        job.update(changes)
        _touch(job)
        _save_locked()


ERROR_CHARS = 400
"""The most of a failure's words a job keeps, and its card shows."""


def _end_locked(job: dict, state: str, error: str = "") -> None:
    _touch(job)
    job["state"] = state
    job["error"] = str(error or "")[:ERROR_CHARS]
    job["status"] = ""
    job["progress"] = None
    job["finished"] = time.time()
    job["task"] = ""
    _save_locked()
    _writes.notify_all()
    _lanes.notify_all()
    logger.info("Model Chain: Conversation+ job for @%s %s", _logged(job.get("macro")),
                STATE_TEXT.get(state, state).lower())
    _say_failure(job)


SAID_STATES = (FAILED, NOT_STARTED)
"""The states whose words a card shows in amber, under the job's name."""


def _say_failure(job: dict) -> None:
    """The words of a job that failed or never started, in the log: its card shows them in
    amber, and every red or amber line the page shows has a line in the log (the standing
    rule; 2026-12-12, a card said "TypeError: 'float' object cannot be interpreted as an
    integer" and the log only that the job failed). Once a window and words only
    (``mc_log_shown``: what is quoted left out), an object macro's name without its file
    (:func:`mc_plus.logged_words`), and nothing for a failure already written with its
    cause (:func:`_explained`). Never raises."""
    if job.get("state") not in SAID_STATES or not job.get("error"):
        return
    try:
        import mc_log_shown
        import mc_plus

        mc_log_shown.shown(mc_plus.logged_words(job["error"]), "warn",
                           where=f"Conversation+'s card for @{_logged(job.get('macro'))}")
    except Exception:
        pass


def _explained(said: str) -> None:
    """Say that a failure's words, as its card will show them, are in the log already with
    their cause, so :func:`_say_failure` writes no second line."""
    try:
        import mc_log_shown
        import mc_plus

        mc_log_shown.explained(mc_plus.logged_words(str(said or "")[:ERROR_CHARS]))
    except Exception:
        pass


def _end(job: dict, state: str, error: str = "") -> None:
    with _lock:
        _end_locked(job, state, error)


def _work(job: dict) -> None:
    import mc_plus_macros as macros

    held = _cancels.get(job["id"]) or {}
    stop = held.get("job")
    record = macros.get(job.get("macro_id")) or macros.get(job.get("macro"))
    if record is None:
        _end(job, FAILED, error=f"The macro @{job['macro']} is gone.")
        return
    # A tick taken off while the job waited: what it no longer allows runs as the macro has it.
    changes = job.get("changes") or {}
    if _allowed(record, changes) != changes:
        _set(job, changes=_allowed(record, changes))
    changes = job.get("changes") or {}
    try:
        if job.get("pass_wait"):
            # No roller wrote it ahead: the lane writes its pass, the others of it too.
            with _lock:
                unit = [other for other in _pending(_root(job))
                        if int(other.get("run") or 1) == int(job.get("run") or 1)]
            written = _write_unit(sorted(unit + [job], key=lambda one: int(one.get("step") or 0)),
                                  taken=job)
            if stop is not None and stop.is_set():
                raise _Cancelled()
            if written:
                _set(job, prompt=written, refine=False, pass_wait=False, progress=None,
                     note=_joined_note(job, "Its prompt was re-rolled: written again with a new seed."))
            else:
                _set(job, pass_wait=False)
        pictures = _inputs(job, record)
        if job.get(AWAITING):
            # Its call is still being written: what needs no words is ready, its size
            # shown on its card at once; the lane holds it for its words.
            _set(job, size=_size_for(record, pictures, changes, job.get("size_area")), status=WAITING_FOR_WORDS)
            _await_words(job, stop)
            _set(job, status="")
        if record["target"] == UPSCALE:
            outputs = _run_upscale(job, pictures, stop)
            with _lock:
                job["outputs"] = outputs
                _end_locked(job, DONE)
            return
        if record["target"] in WORDED_TARGETS:
            run = {"edit": _run_edit, "mask": _run_mask, CONCATENATE: _run_concatenate}[record["target"]]
            outputs, made = run(job, pictures, stop, held)
            with _lock:
                job["outputs"] = outputs
                if made:
                    job["mask"] = made
                _end_locked(job, DONE)
            return
        prompt = job.get("prompt") or ""
        if job.get("refine") and job.get("reroll"):
            prompt = _reroll(job, record, held.get("model"), stop)
            if stop is not None and stop.is_set():
                raise _Cancelled()
            _set(job, prompt=prompt, refine=False, progress=None,
                 note="Its prompt was re-rolled: written again with a new seed.")
        elif job.get("refine"):
            _set(job, WRITING, status="Writing its prompt…")
            prompt, note = _refine(job, record, held.get("model"))
            if stop is not None and stop.is_set():
                raise _Cancelled()
            said = f"Its draft ran as written: {note}." if note else ""
            _set(job, prompt=prompt, refine=False,
                 note=" ".join(part for part in (job.get("note") or "", said) if part))
        elif not prompt:
            prompt = job.get("draft") or ""
        if record["prompt"]["mode"] != macros.FIXED and not prompt.strip():
            raise Refused("No prompt was written for it.")
        size = _size_for(record, pictures, changes, job.get("size_area"))
        seed = _seed_for(job, record)
        # What it runs with of the macro's settings: those @NAME.update saved into it, under
        # the ones the call changed. The size and the seed are worked out apart, above.
        run_changes = {key: value for key, value in {**(record.get("saved") or {}), **changes}.items()
                       if key not in ("size", "seed")}
        said = [part for part in (job.get("note") or "", (size or {}).get("note") or "", seed["note"]) if part]
        _set(job, RUNNING, prompt=prompt, size=size, literals=macros.literals_of(record),
             seed=seed["value"], seed_fixed=seed["fixed"], seed_asked=seed["asked"],
             seed_here=seed["here"], note=" ".join(said),
             ran={**_size_ran(size, changes), "seed": seed["value"],
                  "seed_fixed": seed["fixed"], "seed_asked": seed["asked"], "seed_here": seed["here"],
                  "changes": {key: value for key, value in changes.items() if key not in ("size", "seed")}})
        if stop is not None and stop.is_set():
            raise _Cancelled()
        if record["target"] == macros.WANGP:
            outputs = _run_wangp(job, record, prompt, pictures, size, stop, seed["value"], run_changes)
        else:
            outputs = _run_forge(job, record, prompt, pictures, size, stop, seed["value"], run_changes)
    except _Cancelled:
        _end(job, CANCELLED)
        return
    except Refused as said:
        _end(job, FAILED, error=str(said))
        return
    with _lock:
        job["outputs"] = outputs
        _end_locked(job, DONE)


# ------------------------------------------------------------------- the inputs --


def _inputs(job: dict, record: dict) -> dict:
    """The pictures a job is given, loaded: ``picture`` for an edit -- the first of
    ``pictures``, every one it is handed in order, at most as many as its model reads
    (:func:`mc_plus_macros.picture_limit`), the rest left out and said on its card --
    and ``first`` (and ``last``) for a video from a frame. An edit given no picture runs
    without one: Forge decides what that makes (2026-12-14: "edit models allows input
    images but should not require it, let forge handle")."""
    import mc_plus
    import mc_plus_macros as macros

    kind = record["kind"]
    refs = dict(job.get("inputs") or {})
    if refs.get("mask"):
        return _masked_inputs(job, record, refs)
    if kind == macros.REF_VIDEO:
        return _reference_and_frames(job, record, refs)
    if macros.takes_pictures(record):
        # Only what its call names, or your message carried (_only_your_pictures): an
        # edit that names none is not handed an older picture of yours.
        named = mc_plus.picture_refs(refs.get("picture") or refs.get("first") or "")
        if not named and kind == macros.REF:
            # Without its reference it would make a stranger: the newest picture of yours,
            # as a video from a first frame takes it.
            if not job.get("given"):
                raise Refused(f"@{record['name']} needs a reference picture, and none was given or "
                              "named.")
            named = [job["given"]]
        if not named:
            return {}
        limit = macros.picture_limit(record)
        kept, left = named[:limit], named[limit:]
        if left:
            noun = "picture" if limit == 1 else "pictures"
            verb = "was" if len(left) == 1 else "were"
            said = (f"It reads {limit} {noun}, so {' '.join(kept)} went to it and "
                    f"{' '.join(left)} {verb} left out.")
            if said not in str(job.get("note") or ""):
                _set(job, note=" ".join(part for part in (job.get("note") or "", said) if part))
            logger.info("Model Chain: Conversation+ job for @%s was handed %d pictures and its "
                        "model reads %d: the first %d went to it", _logged(job["macro"]),
                        len(named), limit, limit)
        loaded = [_picture(job, ref) for ref in kept]
        return {"picture": loaded[0], "pictures": loaded}
    wanted = {macros.FRAME_VIDEO: ("first", "last")}.get(kind, ())
    if kind == macros.FRAME_VIDEO and "first" not in refs and refs.get("picture"):
        refs["first"] = (mc_plus.picture_refs(refs["picture"]) or [refs["picture"]])[0]
    needed = wanted[0] if wanted else ""
    if needed and needed not in refs and job.get("given"):
        refs[needed] = job["given"]
    if needed and needed not in refs:
        raise Refused(f"@{record['name']} needs a picture, and none was given or named.")
    loaded = {}
    for slot in wanted:
        if refs.get(slot):
            loaded[slot] = _picture(job, refs[slot])
    return loaded


def _masked_inputs(job: dict, record: dict, refs: dict) -> dict:
    """A call's pictures with the mask it keeps to (:mod:`mc_plus_mask`), loaded, as ``mask``: at the
    size of its first picture, which is the one the mask is of when it names none."""
    import mc_plus
    import mc_plus_macros as macros
    import mc_plus_mask

    if record["target"] not in ("edit", "mask") and not (
            record["kind"] == macros.EDIT and record["target"] in mc_plus.FORGE_TARGETS):
        raise Refused(mc_plus_mask.ONLY_EDITS.format(name=record["name"]))
    found, of = _mask(job, refs["mask"])
    named = mc_plus.picture_refs(refs.get("picture") or refs.get("first") or "") or [of]
    if not (refs.get("picture") or refs.get("first")):
        _set(job, inputs={**refs, "picture": of})
    loaded = [_picture(job, ref) for ref in named[:macros.picture_limit(record)]]
    try:
        return {"picture": loaded[0], "pictures": loaded, "mask": mc_plus_mask.fitted(found, loaded[0])}
    except mc_plus_mask.MaskRefused as said:
        raise Refused(str(said))


def _mask(job: dict, ref: str) -> tuple:
    """``(mask, "@image.N")``: the mask ``ref`` names, ``@mask.N`` or ``@step.K``, and the picture it
    is of."""
    import mc_plus_mask

    match = mc_plus_mask.REFERENCE.match(str(ref or ""))
    if match:
        one = masks(_key(job)).get(int(match[1]))
        if one is None:
            raise Refused(mc_plus_mask.NOT_HERE.format(number=int(match[1])))
    else:
        siblings = job.get("siblings") or []
        step = re.match(r"^@step\.(\d{1,2})$", str(ref or ""), re.IGNORECASE)
        number = int(step[1]) if step else 0
        sibling = _known(siblings[number - 1]) if 1 <= number <= len(siblings) else None
        if sibling is None or not isinstance(sibling.get("mask"), dict):
            raise Refused(f"step {number} did not make its mask." if step else f"{ref} is not a mask.")
        one = {**sibling["mask"], "id": sibling["id"]}
    try:
        from PIL import Image

        with Image.open(outputs_root() / mask_name(one["id"])) as opened:
            return opened.convert("L"), str(one.get("of") or "")
    except Exception:
        raise Refused(mc_plus_mask.GONE.format(number=one.get("number") or "?"))


def mask_name(job_id: str) -> str:
    """A mask itself, beside what jobs make; :func:`mask_view_name` is what its card shows."""
    return f"{job_id}-mask.png"


def mask_view_name(job_id: str) -> str:
    return f"{job_id}-maskview.png"


def _reference_and_frames(job: dict, record: dict, refs: dict) -> dict:
    """The pictures of a reference to video, loaded: ``picture`` its one reference, and
    ``first`` and ``last`` when its call names them. Given none at all it takes the newest
    picture of yours as its reference; named several references it takes the first, and
    its card says so. With a frame and no reference it runs from the frame, and with
    ``picture="none"`` from its frames alone, or from its prompt."""
    import mc_plus

    named = mc_plus.picture_refs(refs.get("picture") or "")
    frames = {slot: refs[slot] for slot in ("first", "last") if refs.get(slot)}
    if not named and not frames and refs.get("picture") != mc_plus.NO_PICTURE:
        if not job.get("given"):
            raise Refused(f"@{record['name']} works from a reference picture, and none was given "
                          "or named. Say \"prompt only\" to make it without one.")
        named = [job["given"]]
    if len(named) > 1:
        said = (f"It takes one reference picture, so {named[0]} went to it and "
                f"{' '.join(named[1:])} {'was' if len(named) == 2 else 'were'} left out.")
        if said not in str(job.get("note") or ""):
            _set(job, note=" ".join(part for part in (job.get("note") or "", said) if part))
    loaded = {slot: _picture(job, ref) for slot, ref in frames.items()}
    if named:
        loaded["picture"] = _picture(job, named[0])
    return loaded


def _picture(job: dict, ref: str):
    """The picture ``ref`` names in ``job``'s thread, loaded."""
    import mc_plus

    match = mc_plus.REFERENCE.match(str(ref or ""))
    if not match:
        raise Refused(f"{ref} is not a picture of this conversation.")
    found = None
    if match.group(1):
        number = int(match.group(2))
        record = mc_plus.picture_record(_key(job), number)
        if not record:
            raise Refused(f"There is no @image.{number} in this conversation.")
        found = output_file(record) if record.startswith(OUTPUT_PREFIX) else mc_plus.picture_file(record)
    elif match.group(3):
        found = _newest_output(job)
        if found is None:
            raise Refused("No macro has made a picture in this conversation yet.")
    else:
        number = int(match.group(5))
        siblings = job.get("siblings") or []
        sibling = _known(siblings[number - 1]) if 1 <= number <= len(siblings) else None
        images = [index for index, item in enumerate((sibling or {}).get("outputs") or [], start=1)
                  if item.get("kind") == "image"]
        if sibling is None or not images:
            raise Refused(f"step {number} did not make its picture.")
        found = output_file(f"{OUTPUT_PREFIX}{sibling['id']}:{images[0]}")
    if found is None:
        raise Refused(f"{ref} is no longer on disk.")
    try:
        from PIL import Image

        with Image.open(found) as opened:
            opened.load()
            picture = opened.convert("RGBA" if "A" in opened.getbands() else "RGB")
    except Exception:
        raise Refused(f"{ref} could not be read.")
    return picture


def _newest_output(job: dict):
    with _lock:
        mine = [other for other in _jobs.values()
                if other.get("character") == job.get("character")
                and other.get("thread_id") == job.get("thread_id")
                and other["state"] == DONE and other["id"] != job["id"]]
    mine = mine or [other for other in _older(_key(job))
                    if other["state"] == DONE and other["id"] != job["id"]]
    for other in sorted(mine, key=lambda item: item.get("finished") or 0.0, reverse=True):
        for index, item in enumerate(other.get("outputs") or [], start=1):
            if item.get("kind") == "image":
                found = output_file(f"{OUTPUT_PREFIX}{other['id']}:{index}")
                if found is not None:
                    return found
    return None


def output_file(record: str):
    """The picture a job made, by its record ``plus:<job>:<n>``, or None."""
    match = OUTPUT_RECORD.match(str(record or ""))
    if not match:
        return None
    found = outputs_root() / f"{match.group(1)}-{int(match.group(2))}.png"
    return found if found.is_file() else None


def _takes_reference_size(record: dict, pictures: dict, changes=None, area=False) -> bool:
    """Whether a run's video takes its size from its reference picture, as WanGP's own
    choice does ("First Reference Image ... defines Output Dimensions"; 2026-12-26: "i want
    our reference macro to use first reference image as output dimensions").

    Not beside a frame, or a video the snapshot continues: that one's shape comes first in
    WanGP, and the reference would be stretched to it. Not at a size set by hand for the
    macro, nor at one the call gives for a shape you asked for; ``area`` says it gives one
    you asked no shape for."""
    import mc_plus
    import mc_plus_size

    if pictures.get("picture") is None or pictures.get("first") is not None or pictures.get("last") is not None:
        return False
    if not mc_plus.follows_reference(record):
        return False
    held = ((record.get("settings") or {}).get("snapshot") or {})
    held = held.get("settings") if isinstance(held, dict) else None
    if any(letter in str((held or {}).get("image_prompt_type") or "") for letter in "VL"):
        return False
    return bool(area) or mc_plus_size.parse((changes or {}).get("size")) is None


def _by_reference(record: dict, source, changes=None) -> dict:
    """The size of a run that takes its reference's (:func:`_takes_reference_size`):
    ``width`` and ``height`` what WanGP makes of it, ``budget`` what it is handed as the
    pixels to spend -- the call's size, else the macro's, else the snapshot's."""
    import mc_plus_size

    wanted = mc_plus_size.parse((changes or {}).get("size"))
    note = ""
    budget = None
    if wanted is not None:
        try:
            budget = mc_plus_size.fit(record, *wanted)[:2]
        except mc_plus_size.Unknown as said:
            wanted, note = None, str(said)
    held = record.get("size")
    if budget is None and held:
        budget = (int(held["width"]), int(held["height"]))
    if budget is None:
        budget = _snapshot_size(record)
    if budget is None:
        return {"follows": True, "note": note}
    width, height = mc_plus_size.in_shape_of(record, *budget, *source.size)
    return {"width": width, "height": height, "shape": mc_plus_size.shape_of(
                width, height, mc_plus_size.block_of(record.get("resolutions"))),
            "asked": "", "note": note, "follows": True,
            "budget": {"width": int(budget[0]), "height": int(budget[1])},
            "budget_asked": wanted is not None}


def _size_ran(size, changes=None) -> dict:
    """What a run records of its size for ``@NAME.update``: ``size``, ``size_asked`` --
    whether its call gave it -- and ``size_mode``, ``picture`` for a size that was only
    the pixels to spend on its reference's shape."""
    import mc_plus_macros as macros

    if not isinstance(size, dict) or not size.get("width"):
        return {"size": None, "size_asked": False}
    if size.get("follows"):
        return {"size": dict(size["budget"]), "size_asked": bool(size.get("budget_asked")),
                "size_mode": macros.SIZE_PICTURE}
    return {"size": {"width": size["width"], "height": size["height"]},
            "size_asked": bool(size.get("asked"))}


def _size_for(record: dict, pictures: dict, changes=None, area=False) -> dict | None:
    """The size a run makes, ``{width, height, shape, asked, note}``.

    The one the call asked for, else the macro's own -- for one sized by its picture, the
    picture's shape at the macro's area -- else its snapshot's; each the size its
    generator allows for it (:func:`mc_plus_size.fit`; 2026-12-12: "the resolution needs
    to be based on what the generator deems acceptable"). ``asked``: the call's size, as it
    wrote it; ``note``: why the run is not at it. ``shape``: the shape its table names it
    by. None where the size cannot be read: the snapshot's own runs. A reference to video
    takes its reference's shape (:func:`_by_reference`), ``area`` as
    :func:`_takes_reference_size` reads it."""
    import mc_plus_macros as macros
    import mc_plus_size

    def made(width, height, asked="", note=""):
        return {"width": int(width), "height": int(height),
                "shape": mc_plus_size.named(record, width, height), "asked": asked, "note": note}

    if _takes_reference_size(record, pictures, changes, area):
        return _by_reference(record, pictures["picture"], changes)
    wanted = mc_plus_size.parse((changes or {}).get("size"))
    note = ""
    if wanted is not None:
        try:
            width, height, note = mc_plus_size.fit(record, *wanted)
            return made(width, height, mc_plus_size.text(*wanted), note)
        except mc_plus_size.Unknown as said:
            # A WanGP macro taken before WanGP said its sizes: it runs at its own.
            note = str(said)
    size = record.get("size")
    if not size:
        own = _snapshot_size(record)
        return made(own[0], own[1], note=note) if own else ({"note": note} if note else None)
    width, height = int(size["width"]), int(size["height"])
    # A video starts on its first frame, whose shape comes before its reference's.
    source = pictures.get("first") or pictures.get("picture") or pictures.get("last")
    if size.get("mode") == macros.SIZE_PICTURE and source is not None:
        area = float(width * height)
        aspect = source.size[0] / float(max(source.size[1], 1))
        target = (math.sqrt(area * aspect), math.sqrt(area / aspect))
        try:
            width, height, _ = mc_plus_size.fit(record, int(round(target[0])), int(round(target[1])))
        except mc_plus_size.Unknown:
            width = min(max(int(round(target[0] / WANGP_ALIGN)) * WANGP_ALIGN, macros.MIN_SIDE), macros.MAX_SIDE)
            height = min(max(int(round(target[1] / WANGP_ALIGN)) * WANGP_ALIGN, macros.MIN_SIDE), macros.MAX_SIDE)
    return made(width, height, note=note)


def _sides(size) -> dict | None:
    """``{width, height}`` of a run's size, as Generate and WanGP are handed it; None for
    none -- the snapshot's own, or a WanGP macro whose sizes are not known. For a run that
    takes its reference's shape, the pixels WanGP may spend on it."""
    if isinstance(size, dict) and isinstance(size.get("budget"), dict):
        size = size["budget"]
    if not isinstance(size, dict) or not size.get("width") or not size.get("height"):
        return None
    return {"width": int(size["width"]), "height": int(size["height"])}


def _snapshot_size(record: dict) -> tuple | None:
    """``(width, height)`` a macro's snapshot runs at, where it says: Forge's Width and
    Height among Generate's values, WanGP's ``resolution``."""
    import mc_plus_macros as macros
    import mc_plus_size

    settings = record.get("settings") or {}
    if record.get("target") == macros.WANGP:
        snapshot = settings.get("snapshot") if isinstance(settings.get("snapshot"), dict) else {}
        return mc_plus_size.parse((snapshot.get("settings") or {}).get("resolution")
                                  if isinstance(snapshot.get("settings"), dict) else None)
    try:
        import mc_plus_forge as forge

        found = forge.run_size(record["target"], settings.get("frozen") or {})
    except Exception:
        found = None
    return (int(found["width"]), int(found["height"])) if found else None


# ---------------------------------------------------------------------- seeds --


def _is_seed(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _draw_seed() -> int:
    return secrets.randbelow(DRAWN_SEED_TOP + 1)


def _seed_for(job: dict, record: dict) -> dict:
    """The seed a run of ``job`` uses, ``{value, fixed, asked, here, note}``: chosen here
    and recorded, so every picture and video says its seed (2026-12-12: "let the model
    choose to fix the seed").

    A new one each run, unless a seed is fixed. The call's ``seed`` fixes one for every
    later run of its macro in the thread (2026-12-12: "lets give llm the ability to fix or
    set a seed instead if random"): a number, ``same`` (the seed this macro's last run in
    the thread used, or a new one kept from now on where it has not run), or ``@image.N``
    or ``@video.N`` (the seed that picture or video was made with); ``new`` goes back to a
    new one each run. A call
    with no seed takes the one its thread fixed (``here``), else the seed ``@NAME.update``
    saved into the macro, else, for WanGP, the seed its snapshot holds, as every run of
    one always used. Again draws a new one whatever was fixed: another take. ``asked``:
    the call's word for it; ``note``: why a seed asked for could not be had."""
    import mc_plus_macros as macros

    key = _key(job)
    if _is_seed(job.get("seed_kept")):
        return {"value": int(job["seed_kept"]), "fixed": False, "asked": "", "here": False, "note": ""}
    asked = "" if job.get("seed_new") else (job.get("changes") or {}).get("seed")
    if asked not in (None, ""):
        word = str(asked).strip().lower()
        value, note = _resolve_seed(job, asked)
        if word in NEW_SEED:
            _fix(key, job, -1)
        elif value is None and word == "same":
            # Nothing of this macro has run here to be the same as: this run's seed is the
            # one kept from now on.
            value = _draw_seed()
        if value is not None:
            _fix(key, job, value)
            return {"value": value, "fixed": True, "asked": str(asked), "here": False, "note": note}
        return {"value": _draw_seed(), "fixed": False, "asked": str(asked), "here": False, "note": note}
    if not job.get("seed_new"):
        import mc_plus

        # The thread's, where its Seed is ticked: a number, or -1 for a new one each run.
        here = mc_plus._fixed_here(key, record)
        if here is not None:
            if here >= 0:
                return {"value": here, "fixed": True, "asked": "", "here": True, "note": ""}
            return {"value": _draw_seed(), "fixed": False, "asked": "", "here": True, "note": ""}
        held = macros.seed_of(record)
        if held is not None:
            return {"value": held, "fixed": True, "asked": "", "here": False, "note": ""}
    return {"value": _draw_seed(), "fixed": False, "asked": "", "here": False, "note": ""}


def _fix(key, job: dict, seed: int) -> None:
    """Keep ``seed`` for every later run of ``job``'s macro in its thread (-1: a new one
    each run). A thread that cannot keep it still runs this one at it."""
    import mc_plus

    try:
        mc_plus.fix_seed(key, job.get("macro_id"), seed)
    except Exception:
        logger.warning("Model Chain: Conversation+ could not keep the seed a call fixed for @%s",
                       _logged(job.get("macro")), exc_info=True)


def _resolve_seed(job: dict, asked) -> tuple:
    """``(seed, note)`` a call's ``seed`` names: None for a new one, with why when it
    asked for one that could not be had."""
    word = str(asked).strip().lower()
    if word in NEW_SEED:
        return None, ""
    if word == "same":
        found = _last_seed(job)
        if found is None:
            return None, (f'seed="same": @{job.get("macro")} has not run in this conversation yet, so '
                          "a new seed was drawn and fixed.")
        return found, ""
    named = re.match(r"^@(image|video)\.(\d{1,6})$", word)
    if named:
        found = media_seed(_key(job), named.group(1), int(named.group(2)))
        if found is None:
            return None, (f"@{named.group(1)}.{int(named.group(2))} does not say the seed it was "
                          "made with, so a new seed was drawn.")
        return found, ""
    try:
        number = int(word)
    except ValueError:
        number = -2
    if 0 <= number <= SEED_TOP.get(_lane_of(job), DRAWN_SEED_TOP):
        return number, ""
    return None, f"seed {word[:20]} is not one it takes, so a new seed was drawn."


def _last_seed(job: dict) -> int | None:
    """The seed the newest run of ``job``'s macro in its thread used, before it: a branch's
    among the replies it copied too."""
    shown = _shown_in(_key(job))
    with _lock:
        mine = [other for other in _jobs.values()
                if ((other.get("character") == job.get("character")
                     and other.get("thread_id") == job.get("thread_id")) or other["id"] in shown)
                and other.get("macro_id") == job.get("macro_id") and other["id"] != job["id"]
                and isinstance(other.get("seed"), int) and not isinstance(other.get("seed"), bool)]
    mine = mine or [other for other in _older(_key(job))
                    if other.get("macro_id") == job.get("macro_id") and other["id"] != job["id"]
                    and _is_seed(other.get("seed"))]
    if not mine:
        return None
    newest = max(mine, key=lambda other: (float(other.get("started") or 0.0), float(other.get("created") or 0.0)))
    return int(newest["seed"])


def picture_seed(key, number: int) -> int | None:
    """The seed ``@image.number`` of ``key``'s thread was made with (:func:`media_seed`)."""
    return media_seed(key, "image", number)


def media_seed(key, kind: str, number: int) -> int | None:
    """The seed ``@kind.number`` of ``key``'s thread was made with: where a macro made it
    here, its run's; for one of yours, the one the settings it carried say
    (:func:`own_seed`). None for one that carries none, or whose job is no longer kept."""
    try:
        import mc_llm_media
    except Exception:
        return None
    records = list(mc_llm_media.records_of(key, "video" if kind == "video" else "image", int(number)))
    for found in records:
        match = OUTPUT_RECORD.match(str(found or ""))
        if not match:
            continue
        job = _known(match.group(1))
        with _lock:
            outputs = list((job or {}).get("outputs") or [])
        index = int(match.group(2))
        seed = outputs[index - 1].get("seed") if 1 <= index <= len(outputs) else None
        if isinstance(seed, int) and not isinstance(seed, bool):
            return seed
    return own_seed(key, [record for record in records if not OUTPUT_RECORD.match(str(record or ""))])


def _size_said(size) -> dict | None:
    """``{width, height, shape}`` of a size a job ran at, or None."""
    if not isinstance(size, dict):
        return None
    try:
        width, height = int(size.get("width") or 0), int(size.get("height") or 0)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return {"width": width, "height": height, "shape": str(size.get("shape") or "")}


def media_size(key, kind: str, number: int) -> dict | None:
    """The size ``@kind.number`` of ``key``'s thread was made at, ``{width, height,
    shape}``: where a macro made it here, its run's; for one of yours, the one the settings
    it carried say (:func:`own_size`) -- never its kept copy's, which is made smaller
    (2026-12-12: "the ability to read content from a particular image"). None for one that
    carries none, or whose job is no longer kept. Never raises."""
    try:
        import mc_llm_media
        import mc_plus_size

        records = list(mc_llm_media.records_of(key, "video" if kind == "video" else "image",
                                               int(number)))
        for found in records:
            match = OUTPUT_RECORD.match(str(found or ""))
            if not match:
                continue
            size = _size_said((_known(match.group(1)) or {}).get("size"))
            if size is not None:
                return size
        own = own_size(key, [record for record in records if not OUTPUT_RECORD.match(str(record or ""))])
        if own is not None:
            return {"width": int(own[0]), "height": int(own[1]),
                    "shape": mc_plus_size.shape_of(own[0], own[1])}
    except Exception:
        logger.debug("Model Chain: the size a picture was made at could not be read", exc_info=True)
    return None


def newest_made(key) -> dict | None:
    """The newest run of ``key``'s thread that made something, by when it ended, as the
    room's Last line takes it: ``{macro, size, outputs: [{kind, number, seed}]}`` --
    ``size`` ``{width, height, shape}`` or None -- or None. A branch's runs are those of
    the replies it copied too."""
    _load()
    shown = _shown_in(key)
    with _lock:
        found = [job for job in _jobs.values()
                 if ((job.get("character") == key.character and job.get("thread_id") == key.thread_id)
                     or job["id"] in shown)
                 and job.get("outputs")]
        found = found or [job for job in _older(key) if job.get("outputs")]
        if not found:
            return None
        job = max(found, key=lambda each: (float(each.get("finished") or 0.0), each["created"]))
        outputs = []
        for output in job.get("outputs") or []:
            if not isinstance(output, dict):
                continue
            seed = output.get("seed")
            outputs.append({"kind": "video" if output.get("kind") == "video" else "image",
                            "number": int(output.get("number") or 0),
                            "seed": seed if isinstance(seed, int) and not isinstance(seed, bool)
                            and seed >= 0 else None})
        return {"macro": str(job.get("macro") or ""), "size": _size_said(job.get("size")),
                "outputs": outputs}


def _yours(key, records, kept, of_macro, what: str):
    """What a picture of yours says (2026-12-12: "the current seed of a info of an image i
    attached"): ``kept(settings, file)`` of the settings it carried, kept with the message
    it came on, else ``of_macro(record)`` of the macro an ``@object.info`` of it made. None
    when it says nothing, or the thread cannot be read. Never raises."""
    wanted = {str(record) for record in records or () if record}
    if not wanted:
        return None
    try:
        import mc_llm_conversation_service as service
        import mc_llm_conversation_store as store
        import mc_plus_objects

        conversation, _ = store.read(service.chats(), key)
        for message in reversed(list(conversation.messages)):
            for entry in getattr(message, "infos", None) or ():
                if isinstance(entry, dict) and entry.get("record") in wanted:
                    found = kept(entry.get("settings"), entry.get("file"))
                    if found is not None:
                        return found
            for entry in getattr(message, "objects", None) or ():
                if not (isinstance(entry, dict) and entry.get("record") in wanted and entry.get("macro")):
                    continue
                found = of_macro(mc_plus_objects.temporary(key, entry["macro"]) or {})
                if found is not None:
                    return found
    except Exception:
        logger.debug("Model Chain: the %s a picture of the user's carries could not be read",
                     what, exc_info=True)
    return None


def _seed_of_macro(record: dict) -> int | None:
    for row in record.get("sheet") or []:
        value = row.get("value") if row.get("key") == "seed" else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def own_seed(key, records) -> int | None:
    """The seed a picture of yours says it was made with: the settings it carried
    (:func:`mc_plus_attached.seed_of_kept`), else those of the macro an ``@object.info``
    of it made (:func:`_yours`). None when it carries none."""
    import mc_plus_attached

    return _yours(key, records, mc_plus_attached.seed_of_kept, _seed_of_macro, "seed")


def _size_of_macro(record: dict) -> tuple | None:
    import mc_plus_size

    size = record.get("size")
    if isinstance(size, dict) and size.get("width") and size.get("height"):
        return int(size["width"]), int(size["height"])
    for row in record.get("sheet") or []:
        if row.get("key") == "size":
            return mc_plus_size.parse(row.get("value"))
    return None


def own_size(key, records) -> tuple | None:
    """``(width, height)`` a picture of yours says it was made at: the settings it carried
    (:func:`mc_plus_attached.size_of_kept`), else the macro an ``@object.info`` of it made
    (:func:`_yours`). None when it carries none."""
    import mc_plus_attached

    return _yours(key, records, mc_plus_attached.size_of_kept, _size_of_macro, "size")


def prompt_in(info) -> str:
    """The prompt a picture's own Forge infotext says it was made from, as Forge's reading
    splits it: the lines before ``Negative prompt:`` and before the line of parameters.
    ``""`` for none."""
    lines = str(info or "").strip().split("\n")
    if lines and "Steps:" in lines[-1]:
        lines = lines[:-1]
    kept = []
    for line in lines:
        if line.startswith("Negative prompt:"):
            break
        kept.append(line)
    return "\n".join(kept).strip()


def _prompt_of_macro(record: dict) -> str | None:
    import mc_plus_macros

    return mc_plus_macros.made_with(record) or None


def own_prompt(key, records) -> str | None:
    """The prompt a picture of yours says it was made from: the settings it carried
    (:func:`mc_plus_attached.prompt_of_kept`), else the macro an ``@object.info`` of it made
    (:func:`_yours`). None when it carries none."""
    import mc_plus_attached

    return _yours(key, records, mc_plus_attached.prompt_of_kept, _prompt_of_macro, "prompt")


def media_prompt(key, kind: str, number: int) -> str | None:
    """The prompt ``@kind.number`` of ``key``'s thread was made from (2026-12-17: "how
    many tokens is the prompt for this image"): where a macro made it here, the one the
    model wrote for it (:func:`mc_llm_media.made_by`); for one of yours, the one the
    settings it carried say (:func:`own_prompt`). None for one that carries none, or whose
    job is no longer kept. Never raises."""
    try:
        import mc_llm_media

        made = mc_llm_media.made_by(key, "video" if kind == "video" else "image", int(number))
        if made and made.get("prompt"):
            return str(made["prompt"])
        return own_prompt(key, mc_llm_media.records_of(key, "video" if kind == "video" else "image",
                                                       int(number)))
    except Exception:
        logger.debug("Model Chain: the prompt a picture was made from could not be read",
                     exc_info=True)
        return None


def seed_in(info) -> int | None:
    """The seed a picture's own infotext says it was made with, or None."""
    found = SEED_IN_INFO.findall(str(info or ""))
    return int(found[-1]) if found else None


def size_in(info) -> tuple | None:
    """``(width, height)`` a picture's own infotext says it was made at, or None."""
    found = SIZE_IN_INFO.findall(str(info or ""))
    return (int(found[-1][0]), int(found[-1][1])) if found else None


# ----------------------------------------------------------- the refine pass --


def clean_prompt(text: str, one_line: bool) -> str:
    """What the model wrote as a prompt, without what it put round it."""
    import mc_plus

    written = str(text or "").strip()
    found = mc_plus.calls(written)
    if found and found[0]["prompt"]:
        written = found[0]["prompt"]
    else:
        # A call with nothing in it -- a re-roll the model closed at once -- or markup
        # left about: the words without it, never the markup as a prompt.
        written = mc_plus.CLOSE.sub("", mc_plus.TAG.sub("", written)).strip()
    written = re.sub(r"^(?:final\s+)?prompt\s*:\s*", "", written, flags=re.IGNORECASE).strip()
    for left, right in (("```", "```"), ('"', '"'), ("“", "”"), ("'", "'")):
        if len(written) > len(left) + len(right) and written.startswith(left) and written.endswith(right):
            written = written[len(left):len(written) - len(right)].strip()
    if one_line:
        written = " ".join(written.split())
    return written[:MAX_PROMPT]


def _refine(job: dict, record: dict, token):
    """``(prompt, note)``: the final prompt the model writes from its draft with the
    macro's guide, or the draft and why it ran as written."""
    if job.get("boxes"):
        # A picture's boxes changed by hand, a new one among them (mc_plus_boxes).
        import mc_plus_boxes

        try:
            prompt = mc_plus_boxes.write_prompt(job, record, token or _model_token())
        except mc_plus_boxes.BoxesRefused as said:
            raise Refused(str(said))
        job.pop("boxes", None)
        return prompt, ""
    import mc_plus
    import mc_llm_conversation_ops as ops
    import mc_llm_sessions as sessions

    draft = job.get("draft") or ""
    token = token or sessions.Cancellation()
    question = mc_plus.refine_instruction(record, draft, layout=layout_for(job, record))
    final, note, full = _refined(lambda: ops.plus_request(_key(job), question, REFINE_TOKENS),
                                 record, token)
    if full:
        # The reply itself may be what does not fit: asked as the thread was before it.
        reply = _reply_of(job)
        if reply:
            logger.info("Model Chain: Conversation+ job for @%s: its reply fills the context; "
                        "its prompt is written from the conversation before it",
                        _logged(job.get("macro")))
            final, note, _ = _refined(lambda: ops.plus_request(
                _key(job), question, REFINE_TOKENS, upto=mc_plus.digest(reply), before=True),
                record, token)
    if final:
        return final, ""
    if job.get("yours"):
        raise Refused(NOT_YOUR_WORDS.format(why=note.rstrip(".")))
    return draft, note


def _model_token():
    import mc_llm_sessions as sessions

    return sessions.Cancellation()


def _reply_of(job: dict) -> str:
    """The words of the reply that keeps ``job``, or ``""``. Never raises."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store

    try:
        conversation, _ = store.read(service.chats(), _key(job))
        found = _locate(conversation, job["id"])
    except Exception:
        logger.debug("Model Chain: a job's reply could not be read", exc_info=True)
        return ""
    return found[2] if found else ""


def _refined(build, record: dict, token) -> tuple:
    """``(prompt, why, full)`` of one refine pass, asked with ``build()``'s request: the
    prompt, or ``""`` and why there is none -- ``full`` when the request was longer than
    the model's context."""
    import mc_llm_sessions as sessions
    import mc_plus_macros as macros

    try:
        request = build()
    except Exception as exc:
        logger.debug("Model Chain: Conversation+'s refine pass could not be built", exc_info=True)
        return "", str(exc) or "the conversation could not be read", False
    if request is None:
        return "", "the conversation could not be read", False
    timer = threading.Timer(REFINE_LIMIT_SECONDS, token.cancel)
    timer.daemon = True
    timer.start()
    written, failure, cut, filled, full = "", "", False, 0, False
    try:
        for event in sessions.conversation(request, token):
            if event.kind == sessions.DONE:
                written = event.text or ""
                cut = sessions.finish_of(event) == sessions.LENGTH_FINISH
                filled = sessions.filled_of(event)
            elif event.kind == sessions.FAILED:
                failure = event.text or "the model failed"
                full = sessions.overfull(event)
            elif event.kind == sessions.CANCELLED:
                failure = "the model took too long"
    finally:
        timer.cancel()
    if cut:
        raise Refused(_cut_prompt(filled))
    final = clean_prompt(written, record["kind"] in macros.MAKES_VIDEO)
    return final, "" if final else failure or "the model wrote nothing", full


def progress_of(raw, elapsed=None) -> dict | None:
    """A job's progress as its card draws it -- ``{fraction, step, steps, text,
    elapsed, left}`` -- from what a lane says: Mini Paint NEO's ``status()`` of a
    WanGP job (bridge 1.22.0), or how far llama-server has read for a re-rolled
    prompt. None for nothing to draw. ``left`` is worked out from the time so far
    once a twentieth is done, unless ``raw`` says one, None included."""
    if not isinstance(raw, dict):
        return None

    def whole(value):
        if isinstance(value, bool):
            return None
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if 0 <= number <= 1_000_000 else None

    def amount(value):
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    step, steps = whole(raw.get("step")), whole(raw.get("steps"))
    if steps is not None and (steps <= 0 or step is None or step > steps):
        step = steps = None
    fraction = amount(raw.get("fraction"))
    if fraction is None and steps:
        fraction = step / steps
    if fraction is not None:
        fraction = min(max(fraction, 0.0), 1.0)
    text = " ".join(str(raw.get("text") or "").split())[:160]
    took = amount(raw.get("elapsed") if elapsed is None else elapsed)
    took = took if took is not None and took >= 0 else None
    left = amount(raw.get("left"))
    if "left" not in raw and took is not None and fraction is not None and 0.05 <= fraction < 1.0:
        left = took * (1.0 - fraction) / fraction
    left = round(left, 1) if left is not None and left >= 0 else None
    if fraction is None and not text and took is None:
        return None
    return {"fraction": None if fraction is None else round(fraction, 4), "step": step, "steps": steps,
            "text": text, "elapsed": None if took is None else round(took, 1), "left": left}


def _reroll(job: dict, record: dict, token, stop=None) -> str:
    """The call's prompt written again (:func:`again`'s ``reroll``), returned; Refused
    when it cannot be.

    The thread is read as it was when the prompt was first written -- up to its reply's
    words before the call, written on from there (a prompt the reply wrote), or up to
    the reply with the refine pass's question (one the refine pass wrote) -- with a
    seed of its own (:func:`mc_llm_conversation_ops.plus_request`). llama-server's
    cache holds the conversation as it stands; this reading sets it aside, and the
    card says so, and how far it has read. After it the conversation is read again in
    the background, saying so on the status line (:data:`mc_llm_cache_update.RESTORE`),
    so a message sent next waits for that reading, said, rather than for a silent one."""
    import mc_llm_cache_update
    import mc_llm_conversation_ops as ops
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store
    import mc_llm_sessions as sessions
    import mc_plus
    import mc_plus_macros as macros

    key = _key(job)
    _set(job, WRITING, status=REROLL_READING, progress=None)
    try:
        conversation, _ = store.read(service.chats(), key)
    except Exception:
        logger.debug("Model Chain: a re-rolled prompt's conversation could not be read", exc_info=True)
        raise Refused("Its prompt could not be re-rolled: the conversation could not be read.")
    found = _locate(conversation, job["id"])
    if found is None:
        raise Refused("Its prompt could not be re-rolled: the reply that made it is gone.")
    text = found[2]
    prefill = None
    if (job.get("reroll") or {}).get("how") == WROTE_REPLY:
        # A reply whose call is not written as asked, with its prompt between its tags,
        # has its prompt written again by the refine pass instead.
        prefill = mc_plus.before_call(text, job.get("step") or 0)
    # A re-roll draws your message's wildcards again (2026-12-11: "a re-roll should mean
    # new wildcard"): the model reads the new lines where their names stand, and a
    # .before or .after puts the new line round the prompt.
    drawn = list(job.get("wildcards") or [])
    draft = job.get("draft") or ""
    if drawn:
        import random

        fresh = mc_plus.redrawn(drawn, random.SystemRandom().randrange(2 ** 32))
        draft = mc_plus.redraft(draft, drawn, fresh)
        _set(job, wildcards=fresh)
        drawn = fresh
    try:
        if prefill is not None:
            request = ops.plus_request(key, None, REFINE_TOKENS, upto=mc_plus.digest(text), prefill=prefill,
                                       draws=drawn or None, calling=[job.get("macro") or ""])
        else:
            request = ops.plus_request(key, mc_plus.refine_instruction(record, draft,
                                                                       layout=layout_for(job, record)),
                                       REFINE_TOKENS, upto=mc_plus.digest(text), draws=drawn or None)
    except Exception:
        logger.debug("Model Chain: a re-rolled prompt's request could not be built", exc_info=True)
        raise Refused("Its prompt could not be re-rolled: the conversation could not be read.")
    if request is None:
        raise Refused("Its prompt could not be re-rolled: the reply that made it is gone.")
    # Sent to the conversation's own slot once its state is held in RAM, so it is given
    # back after rather than read again (mc_llm_reroll_backup; 2026-12-17: "I'm okay
    # with reroll pushing a save of the cache to my system RAM").
    request = _set_aside(request)
    token = token or sessions.Cancellation()
    timer = threading.Timer(REFINE_LIMIT_SECONDS, token.cancel)
    timer.daemon = True
    timer.start()
    written, failure, closed, pieces, cut, filled = "", "", False, [], False, 0
    logger.info("Model Chain: Conversation+ job for @%s: its prompt is re-rolled from %s", _logged(job.get("macro")),
                "its reply's call" if prefill is not None else "the refine pass")
    try:
        for event in sessions.conversation(request, token):
            if event.kind == sessions.STATUS:
                said = str(event.text or "")
                if said.startswith(sessions.READING):
                    said = REROLL_READING + said[len(sessions.READING):]
                shown = ((event.data or {}).get("progress") or {}) if isinstance(event.data, dict) else {}
                _live(job, status=said[:240],
                      progress=progress_of({"fraction": shown.get("share"), "left": shown.get("left")}))
            elif event.kind == sessions.RESTART:
                # WanGP took the card while it was written: written again from nothing.
                pieces, closed = [], False
                _live(job, status=str(event.text or "")[:240], progress=None)
            elif event.kind == sessions.CHUNK:
                if not pieces:
                    _live(job, status=REROLL_WRITING, progress=None)
                pieces.append(str(event.text or ""))
                # Written on from the reply's words: the call's prompt ends where the
                # call closes, and nothing after it is wanted.
                if prefill is not None and not closed and mc_plus.CLOSE.search("".join(pieces)):
                    closed = True
                    token.cancel()
            elif event.kind == sessions.DONE:
                written = event.text or ""
                cut = not closed and sessions.finish_of(event) == sessions.LENGTH_FINISH
                filled = sessions.filled_of(event)
            elif event.kind == sessions.FAILED:
                failure = event.text or "the model failed"
            elif event.kind == sessions.CANCELLED:
                written = event.text or "".join(pieces)
                if not closed:
                    failure = "the model took too long"
    finally:
        timer.cancel()
        # The cache was set aside for the call's moment: given back from the RAM disk, or read
        # again where it could not be held.
        ops.rewarm(key, said=mc_llm_cache_update.RESTORE, restore=True)
    if stop is not None and stop.is_set():
        raise _Cancelled()
    if failure and not closed:
        raise Refused(f"Its prompt could not be re-rolled: {failure}.")
    if cut:
        raise Refused(_cut_prompt(filled))
    one_line = record["kind"] in macros.MAKES_VIDEO
    if prefill is not None:
        opening = mc_plus.TAG.match(prefill, prefill.rfind("<"))
        written = (opening.group(0) if opening else "") + written
    final = clean_prompt(written, one_line)
    if not final:
        raise Refused("Its prompt could not be re-rolled: the model wrote nothing.")
    return final


def _set_aside(request):
    """``request`` marked as a re-roll that sets its conversation's cache aside."""
    import dataclasses

    try:
        return dataclasses.replace(request, aside=True)
    except TypeError:
        return request


# ------------------------------------------------------------- the rollers --


def _root(job: dict) -> tuple:
    """What a rerolled run's roller is for: its reply and when its runs were made -- a
    reply's own runs, or those one press of a card's Reroll made."""
    return (str(job.get("character") or ""), str(job.get("thread_id") or ""),
            float(job.get("created") or 0.0), tuple(job.get("siblings") or ()))


def _ensure_roller_locked(job: dict) -> None:
    """A roller for ``job``'s runs, started where none is (under the lock)."""
    root = _root(job)
    thread = _rollers.get(root)
    if thread is not None and thread.is_alive():
        return
    thread = threading.Thread(target=_roll, args=(root,), name="mc-plus-roller", daemon=True)
    _rollers[root] = thread
    thread.start()


def _pending(root: tuple) -> list:
    """The runs of ``root`` waiting for their prompts, under the lock."""
    return [job for job in _jobs.values()
            if job.get("pass_wait") and job["state"] == QUEUED and _root(job) == root]


def _conversation_busy(key) -> bool:
    """Whether a reply is being written in ``key``'s conversation, or the Count is between
    two of its replies: a reroll reads the conversation from its reply's cache point, so
    it waits for the replies first (2026-12-17: "those roles should start after the
    reply")."""
    try:
        import mc_llm_conversation_ops as ops

        if held(key):
            # Its thread waits for another's message (hold_except).
            return True
        if ops.for_conversation(key) is not None:
            return True
        # What follows the reply -- its notes -- reads from the same cache point, and
        # went before the rerolls when it was part of the reply (2026-12-19).
        if ops.getting_ready(key):
            return True
        return bool(getattr(ops, "_counting", [0])[0])
    except Exception:
        return False


def _roll(root: tuple) -> None:
    """Write the prompts of ``root``'s rerolled runs, pass by pass, ahead of their lane.

    A pass is every run with the same reroll of the reply's calls. Those whose prompts
    the reply wrote are written in one go: the model goes on from the reply's words
    before the first of them, as it first did, and writes every call's prompt again,
    stopped after the last; the cache is put back to the reply's cache point after it
    (2026-12-17: "The 4 rows should mean that we have to interact with refreshing cache
    3 times, after the first takes place"). A run whose prompt the refine pass wrote, or
    one the pass did not give a prompt, is written on its own (:func:`_reroll`). The
    reply's text is never changed. Never raises."""
    try:
        while True:
            with _lock:
                pending = _pending(root)
                if not pending:
                    return
                run = min(int(job.get("run") or 1) for job in pending)
                unit = sorted((job for job in pending if int(job.get("run") or 1) == run),
                              key=lambda job: int(job.get("step") or 0))
                for job in unit:
                    if job.get("status") != REROLL_WAITING:
                        job["status"] = REROLL_WAITING
                        _touch(job)
            key = _key(unit[0])
            if _conversation_busy(key):
                time.sleep(ROLL_POLL_SECONDS)
                continue
            _write_unit(unit)
            _wake()
    except Exception:
        logger.warning("Model Chain: Conversation+'s rerolls stumbled", exc_info=True)
    finally:
        with _lock:
            if _rollers.get(root) is threading.current_thread():
                _rollers.pop(root, None)
            # A run left waiting is written by the next roller its lane starts.
            _lanes.notify_all()


def _write_unit(unit: list, taken: dict | None = None) -> str:
    """One pass of a reply's rerolled runs written (:func:`_roll`). ``taken``: a run of it
    its lane has taken (:func:`_work`), whose prompt is answered rather than set, or
    ``""`` for it to be written on its own there."""
    import mc_plus_macros as macros

    together = [job for job in unit if (job.get("reroll") or {}).get("how") == WROTE_REPLY]
    # One call alone is written as Re-roll prompt writes it: a pass is for several.
    written = _reroll_pass(together) if len(together) > 1 else {}
    for job in unit:
        if taken is not None and job is taken:
            continue
        with _lock:
            if job["state"] != QUEUED:
                continue
        prompt = written.get(job["id"])
        if prompt:
            _set(job, prompt=prompt, refine=False, pass_wait=False, progress=None, status="",
                 note=_joined_note(job, "Its prompt was re-rolled: written again with a new seed."))
            continue
        record = macros.get(job.get("macro_id")) or macros.get(job.get("macro"))
        if record is None:
            _end(job, FAILED, error=f"The macro @{job['macro']} is gone.")
            continue
        _reroll_one(job, record)
    return written.get(taken["id"], "") if taken is not None else ""


def _joined_note(job: dict, said: str) -> str:
    return " ".join(part for part in (job.get("note") or "", said) if part)


def _reroll_one(job: dict, record: dict) -> None:
    """One rerolled run's prompt written on its own (:func:`_reroll`), ahead of its lane."""
    import mc_llm_sessions as sessions

    held = {"job": sessions.Cancellation(), "model": sessions.Cancellation()}
    with _lock:
        if job["state"] != QUEUED:
            return
        _cancels[job["id"]] = held
    try:
        prompt = _reroll(job, record, held["model"], held["job"])
    except _Cancelled:
        _end(job, CANCELLED)
        return
    except Refused as said:
        _end(job, FAILED, error=str(said))
        return
    except Exception as exc:
        logger.warning("Model Chain: a rerolled run's prompt could not be written", exc_info=True)
        said = f"{type(exc).__name__}: {exc}"
        _explained(said)
        _end(job, FAILED, error=said)
        return
    finally:
        with _lock:
            if _cancels.get(job["id"]) is held:
                _cancels.pop(job["id"], None)
    with _lock:
        if held["job"].is_set() or job["state"] in OVER:
            if job["state"] not in OVER:
                _end_locked(job, CANCELLED)
            return
    _set(job, QUEUED, prompt=prompt, refine=False, pass_wait=False, progress=None, status="",
         note=_joined_note(job, "Its prompt was re-rolled: written again with a new seed."))


PASS_TOKENS_EACH = REFINE_TOKENS
PASS_TOKENS_MOST = 16384
"""The most tokens one pass may write: a pass of several calls writes each of them."""


def _reroll_pass(jobs: list) -> dict:
    """``{job_id: prompt}``: one pass of a reply's rerolled runs whose prompts the reply
    wrote, written in one go from the reply's cache point (:func:`_roll`). A run the
    model did not write a prompt for here is left out, and written on its own. Never
    raises."""
    import mc_llm_cache_update
    import mc_llm_conversation_ops as ops
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as store
    import mc_llm_sessions as sessions
    import mc_plus
    import mc_plus_macros as macros

    jobs = sorted(jobs, key=lambda job: int(job.get("step") or 0))
    first = jobs[0]
    key = _key(first)
    for job in jobs:
        _live(job, status=REROLL_READING, progress=None)
    try:
        conversation, _ = store.read(service.chats(), key)
    except Exception:
        logger.debug("Model Chain: a pass of rerolls could not read its conversation", exc_info=True)
        return {}
    found = _locate(conversation, first["id"])
    if found is None:
        return {}
    text = found[2]
    calls = mc_plus.calls(text)
    low = int(first.get("step") or 0)
    high = int(jobs[-1].get("step") or 0)
    prefill = mc_plus.before_call(text, low)
    if prefill is None or not 1 <= low <= high <= len(calls):
        return {}
    # The calls the model writes again in this pass, the ones between included, and the
    # closes that end them: a call with no prompt closes itself.
    wanted = sum(1 for call in calls[low - 1:high] if not call["fixed"])
    drawn = list(first.get("wildcards") or [])
    if drawn:
        import random

        fresh = mc_plus.redrawn(drawn, random.SystemRandom().randrange(2 ** 32))
        for job in jobs:
            _set(job, wildcards=copy.deepcopy(fresh))
        drawn = fresh
    tokens = min(PASS_TOKENS_EACH * max(len(jobs), 1), PASS_TOKENS_MOST)
    try:
        request = ops.plus_request(key, None, tokens, upto=mc_plus.digest(text), prefill=prefill,
                                   draws=drawn or None,
                                   calling=[call["name"] for call in calls[low - 1:high]])
    except Exception:
        logger.debug("Model Chain: a pass of rerolls could not build its request", exc_info=True)
        return {}
    if request is None:
        return {}
    request = _set_aside(request)
    token = sessions.Cancellation()
    timer = threading.Timer(REFINE_LIMIT_SECONDS * min(len(jobs), 3), token.cancel)
    timer.daemon = True
    timer.start()
    pieces, closed, left = [], False, False
    logger.info("Model Chain: Conversation+ re-rolls the prompts of %d call(s) of a reply in "
                "one pass", len(jobs))
    try:
        for event in sessions.conversation(request, token):
            with _lock:
                if all(job["state"] in OVER for job in jobs):
                    left = True
            if left:
                token.cancel()
            if event.kind == sessions.STATUS:
                said = str(event.text or "")
                if said.startswith(sessions.READING):
                    said = REROLL_READING + said[len(sessions.READING):]
                shown = ((event.data or {}).get("progress") or {}) if isinstance(event.data, dict) else {}
                for job in jobs:
                    _live(job, status=said[:240],
                          progress=progress_of({"fraction": shown.get("share"), "left": shown.get("left")}))
            elif event.kind == sessions.RESTART:
                pieces, closed = [], False
                for job in jobs:
                    _live(job, status=str(event.text or "")[:240], progress=None)
            elif event.kind == sessions.CHUNK:
                if not pieces:
                    for job in jobs:
                        _live(job, status=REROLL_WRITING, progress=None)
                pieces.append(str(event.text or ""))
                if not closed and len(mc_plus.CLOSE.findall(mc_plus.without_guides("".join(pieces)))) >= wanted:
                    closed = True
                    token.cancel()
            elif event.kind in (sessions.DONE, sessions.CANCELLED, sessions.FAILED):
                if event.kind != sessions.FAILED and not pieces and event.text:
                    pieces.append(str(event.text))
    except Exception:
        logger.debug("Model Chain: a pass of rerolls stumbled", exc_info=True)
    finally:
        timer.cancel()
        # Back to the reply's cache point, for the next pass and the next message.
        ops.rewarm(key, said=mc_llm_cache_update.RESTORE, restore=True)
    if left:
        return {}
    opening = mc_plus.TAG.match(prefill, prefill.rfind("<"))
    whole = (opening.group(0) if opening else "") + "".join(pieces)
    # A guide the model wrote between the calls is not theirs: its example call least of all.
    again = mc_plus.calls(mc_plus.without_guides(whole))
    answered = {}
    for job in jobs:
        index = int(job.get("step") or 0) - low
        if not 0 <= index < len(again):
            continue
        call = again[index]
        if call["fixed"] or call["form"] == "open" and index == len(again) - 1 and not closed:
            continue
        record = macros.get(job.get("macro_id")) or macros.get(job.get("macro"))
        one_line = bool(record) and record.get("kind") in macros.MAKES_VIDEO
        prompt = clean_prompt(call["prompt"], one_line)
        if prompt:
            answered[job["id"]] = prompt
    logger.info("Model Chain: Conversation+'s pass of rerolls wrote %d of %d prompt(s)",
                len(answered), len(jobs))
    return answered


# ------------------------------------------------------ wildcards and layouts --


def _layout_to_write(job: dict, record: dict) -> bool:
    """Whether ``job`` should run a layout and its draft is not one yet."""
    import mc_plus_layout

    return layout_for(job, record) and mc_plus_layout.read(job.get("draft") or "") is None


def layout_for(job: dict, record: dict) -> bool:
    """Whether ``job``'s prompt is written as a layout: its thread's BBox was on and
    its macro takes one (:func:`mc_plus_layout.takes_layout`)."""
    import mc_plus_layout

    return bool(job.get("bbox")) and mc_plus_layout.takes_layout(record)


def _placed(job: dict) -> tuple:
    """``(before, after)``: the lines the job's ``.before`` and ``.after`` wildcards drew
    for its roll, in the order they were named."""
    entries = [entry for entry in job.get("wildcards") or [] if isinstance(entry, dict)]
    lines = lambda place: [str(entry.get("line") or "").strip() for entry in entries
                           if entry.get("place") == place and str(entry.get("line") or "").strip()]
    return lines("before"), lines("after")


def _tokens(job: dict) -> tuple:
    """``(before, after)``: a ``__NAME__`` for each of the job's ``.before`` and ``.after``
    wildcards, which Forge draws for every picture as it draws one typed in the prompt."""
    entries = [entry for entry in job.get("wildcards") or [] if isinstance(entry, dict)]
    tokens = lambda place: [f"__{entry['name']}__" for entry in entries
                            if entry.get("place") == place and str(entry.get("name") or "").strip()]
    return tokens("before"), tokens("after")


def _joined(before, prompt: str, after) -> str:
    """``prompt`` with ``before`` in front of it and ``after`` after it, joined as a
    prompt's words are, by commas."""
    parts = [str(part or "").strip() for part in list(before or ()) + [prompt] + list(after or ())]
    return ", ".join(part.rstrip(" ,") for part in parts if part.strip(" ,"))


def _engine_draws() -> bool:
    """Whether Forge draws a ``__NAME__`` in a prompt itself: this extension's wildcard
    engine is on (Settings -> Model Chain: Wildcards)."""
    try:
        from modules import shared

        return bool(getattr(shared.opts, "model_chain_wildcards", True))
    except Exception:
        return False


def _for_forge(job: dict, record: dict, prompt: str, size) -> tuple:
    """``(words, layout, note)``: what a Forge run of ``job`` is handed for ``prompt``.

    BBox on, for a macro that takes a layout (2026-12-11: "We have BBOX for krea 2
    already, and need to recreate the moss bbox"): the model's layout made Krea 2's
    Spatial Layout or MOSS-Image's (:func:`mc_plus_layout.prompt_for`), the roll's
    ``.before`` and ``.after`` lines and the macro's literals in its description, word
    for word. A prompt that is no layout runs as words, said on the card. BBox on, any
    other macro: the roll's lines round the words, one for every picture ("when BBOX is
    on, its just one wildcard selection"). BBox off: a ``__NAME__`` round the words for
    each, which Forge draws for every picture ("batch size 3, create 3 images, with 3
    different wildcard selections") -- the roll's lines when the engine is off."""
    import mc_plus_forge as forge
    import mc_plus_layout

    before, after = _placed(job)
    if layout_for(job, record):
        draft = mc_plus_layout.read(prompt)
        if draft is not None:
            settings = record.get("settings") or {}
            run = size or forge.run_size(record["target"], settings.get("frozen") or {}) \
                or {"width": 1024, "height": 1024}
            return (mc_plus_layout.prompt_for(record.get("family") or "", draft, int(run["width"]),
                                              int(run["height"]), before=before, after=after,
                                              literals=job.get("literals")), True, "")
        return _joined(before, prompt, after), False, "Its prompt was not a layout, so it ran as words."
    if job.get("bbox") or not _engine_draws():
        return _joined(before, prompt, after), False, ""
    tokens_before, tokens_after = _tokens(job)
    return _joined(tokens_before, prompt, tokens_after), False, ""


# -------------------------------------------------------------------- Forge --


def _run_forge(job: dict, record: dict, prompt: str, pictures: dict, size, stop, seed=None,
               changes=None) -> list:
    """``changes``: the macro's settings the run changes (the call's, over what
    ``@NAME.update`` saved), the size and the seed apart: ``size``, put on Generate's
    Width and Height, and ``seed``, its Seed (a new one Forge draws when None)."""
    import mc_plus_forge as forge

    changes = dict(changes if changes is not None else job.get("changes") or {})
    changes.pop("seed", None)

    if record.get("temporary"):
        # A macro of an object's settings whose checkpoint, VAE/TE or LoRA has gone since
        # (2026-12-11: "If a macro from an object tries to recall a LoRa or a model
        # checkpoint that doesn't exist, I should get an error").
        import mc_plus_objects

        said = mc_plus_objects.run_refusal(record)
        if said:
            raise Refused(said)
    tab = record["target"]
    if not forge.wired(tab):
        raise Refused(f"Generate on {tab.capitalize()} was not found when LLM Studio was "
                      "built, so a macro cannot run there. Restart Forge.")
    settings = record.get("settings") or {}
    batch = batch_of(job)
    ref = record.get("kind") == "ref"
    loras = _loras_for(job, record)
    size = _sides(size)
    words, layout, note = _for_forge(job, record, prompt, size)
    # Whether this run is a layout, on every run: an Again of one copies the last's.
    _set(job, layout=layout, **({"note": " ".join(part for part in (job.get("note") or "", note) if part)}
                                if note else {}))
    if layout:
        logger.info("Model Chain: Conversation+ macro @%s runs a layout", _logged(record.get("name")))
    try:
        # A layout carries the macro's literals in its description (mc_plus_layout.described):
        # the Literal boxes are left empty, or they would stand outside its JSON.
        args = forge.prepared(tab, settings.get("frozen") or {}, prompt=words, size=size,
                              loras=loras, picture=pictures.get("picture"),
                              references=(pictures.get("pictures") or [])[1:],
                              checkpoint=str(settings.get("checkpoint") or ""),
                              modules=settings.get("modules"), options=settings.get("options"),
                              changes=changes, sheet=record.get("sheet"), seed=seed,
                              literals={"positive": "", "negative": ""} if layout else job.get("literals"),
                              batch=batch, layout=layout, family=str(record.get("family") or ""))
        shape = forge.shape_words(tab, args)
        if shape:
            logger.info("Model Chain: Conversation+ macro @%s runs at %s", _logged(record.get("name")),
                        shape)
    except forge.Stale as said:
        logger.info("Model Chain: Conversation+ macro @%s's snapshot does not hold Generate's own "
                    "settings; it is to be taken again", _logged(record.get("name")))
        raise Refused(f"@{record.get('name')}: {said}")
    except Exception as exc:
        logger.warning("Model Chain: a Conversation+ macro's settings could not be laid out "
                       "for Generate", exc_info=True)
        said = (f"Its settings could not be laid out for Generate ({type(exc).__name__}). "
                "Take its snapshot again: Macros…, Edit, Retake snapshot.")
        _explained(said)
        raise Refused(said)
    if ref:
        # MOSS Ref Fast's adapter, gone since the snapshot or not downloaded here: said
        # before Forge loads anything (mc_moss_ref).
        import mc_moss_ref

        said = mc_moss_ref.adapter_refusal(forge.ref_adapter(tab, args))
        if said:
            raise Refused(said)
    literals = job.get("literals") or {}
    sides = [where for side, where in (("positive", "in front of"), ("negative", "after"))
             if str(literals.get(side) or "").strip()]
    if sides and not layout:
        logger.info("Model Chain: Conversation+ macro @%s puts its literals %s its prompt",
                    _logged(record.get("name")), " and ".join(sides))
    references = settings.get("references")
    if record.get("stitch") and forge.REFERENCE_OPTIONS.get(record.get("family")) not in (references or {}):
        # A macro whose snapshot does not hold the model's reference setting -- taken
        # before snapshots kept it, or on a Forge without it -- runs under the Settings
        # page's: refused when that would leave its picture unread.
        now = forge.references_now(record.get("family") or "")
        if forge.reference_off(record.get("family") or "", now):
            raise Refused(f"On the Settings page, {forge.REFERENCE_NAMES.get(record.get('family'), 'the model')} "
                          "leaves ImageStitch's picture unread. Set it, then Macros…, Edit, Retake "
                          "snapshot, so the macro keeps it.")
    task = forge.task_id()
    wanted = batch["size"] * batch["count"]
    if wanted > 1:
        logger.info("Model Chain: Conversation+ macro @%s makes %d x %d pictures",
                    _logged(record.get("name")), batch["size"], batch["count"])
    _set(job, task=task, status="Running in Forge…")
    handed = forge.run_settings(references, changes, record.get("sheet"), settings.get("frozen"))
    if layout:
        # A "#" or "//" in a description would cut the layout's one line short.
        handed[forge.COMMENTS_OPTION] = False
    try:
        images = forge.run(tab, args, task, stop, settings=handed, wanted=wanted)
    except Exception as exc:
        if stop is not None and stop.is_set():
            raise _Cancelled()
        said = str(exc) or "Forge did not finish the picture."
        _say_forge_failed(record, said, exc)
        raise Refused(said)
    if stop is not None and stop.is_set():
        raise _Cancelled()
    if pictures.get("mask") is not None:
        images = _put_back(job, pictures, images)
    if len(images) > 1:
        _set(job, status=f"Keeping {len(images)} pictures…")
    return _keep_outputs(job, images, seed=seed)


def _put_back(job: dict, pictures: dict, images: list) -> list:
    """What an edit macro made, kept inside its mask alone (:func:`mc_plus_mask.put_back`)."""
    import mc_plus_mask

    kept = []
    for image in images:
        made, note = mc_plus_mask.put_back(pictures["picture"], image, pictures["mask"])
        kept.append(made)
        note = note or "Only what the mask holds was changed."
        if note not in str(job.get("note") or ""):
            _set(job, note=_joined_note(job, note))
    return kept


def _tool_picture(job: dict, pictures: dict):
    """The picture a tool works on: the one its call names, or the newest when it names none."""
    import mc_plus_edit
    import mc_plus_upscale

    if pictures.get("picture") is not None:
        return pictures["picture"]
    ref = mc_plus_upscale.newest(_key(job))
    if not ref:
        raise Refused(mc_plus_edit.NO_PICTURE)
    _set(job, inputs={**(job.get("inputs") or {}), "picture": ref},
         note=_joined_note(job, f"No picture was named, so the newest was used: {ref}."))
    return _picture(job, ref)


def _stoppable(job: dict, stop, words: str):
    """What a quick tool tells how far it is: its card's bar moves, and a Cancel ends it."""
    began = time.time()

    def tick(done: int, steps: int) -> None:
        if stop is not None and stop.is_set():
            raise _Cancelled()
        _live(job, progress=progress_of({"fraction": done / max(steps, 1), "text": words}, time.time() - began))

    return tick


def _in_line(job: dict, stop, words: str) -> tuple:
    """``(tick, say)`` for what waits for a card (:mod:`mc_seedvr2_queue`): its card's bar says what
    it was told last and how far that is, and a Cancel ends it."""
    where = {"words": words, "began": time.time()}

    def say(words: str) -> None:
        where.update(words=words, began=time.time())

    def tick(done: int, steps: int) -> bool:
        _live(job, progress=progress_of({"fraction": done / max(steps, 1), "text": where["words"]},
                                        time.time() - where["began"]))
        return stop is not None and stop.is_set()

    return tick, say


def _looked_for(job: dict, picture, thing: str, held: dict) -> list:
    """Where ``thing`` is in ``picture`` (:func:`mc_plus_mask.boxes_of`), its card saying so."""
    import mc_plus_mask

    _set(job, RUNNING, status="Finding it in the picture…")
    try:
        found = mc_plus_mask.boxes_of(_key(job), picture, thing, held.get("model") or _model_token())
    except mc_plus_mask.MaskRefused as said:
        stop = held.get("job")
        if stop is not None and stop.is_set():
            raise _Cancelled()
        raise Refused(str(said))
    return found


def _run_edit(job: dict, pictures: dict, stop, held: dict) -> tuple:
    """``@edit``: the steps its call has, done to its picture (:mod:`mc_plus_edit`)."""
    import mc_plus_edit
    import mc_plus_mask

    picture = _tool_picture(job, pictures)
    _set(job, RUNNING, status="Editing…")
    try:
        steps = mc_plus_edit.steps(job.get("prompt") or job.get("draft"))
        made = mc_plus_edit.edited(
            picture, steps, pictures.get("mask"),
            lambda seen, thing: mc_plus_mask.around(_looked_for(job, seen, thing, held)),
            _stoppable(job, stop, "Editing"))
    except mc_plus_edit.EditRefused as said:
        raise Refused(str(said))
    _live(job, progress=None, status="Keeping the picture…")
    return _keep_outputs(job, [made]), None


def _run_concatenate(job: dict, pictures: dict, stop, held: dict) -> tuple:
    """``@concatenate``: its pictures as one (:mod:`mc_plus_concatenate`), those that have to grow made
    larger by SeedVR2 where its call says upscale."""
    import mc_moss_ref_upscale
    import mc_plus_concatenate
    import mc_plus_edit
    import mc_plus_upscale
    from mc_seedvr2_runtime import Failed, Stopped

    given = pictures.get("pictures") or []
    if len(given) < 2:
        raise Refused(mc_plus_concatenate.TOO_FEW)
    _set(job, RUNNING, status="Joining the pictures…")

    def note(words: str) -> None:
        if words not in str(job.get("note") or ""):
            _set(job, note=_joined_note(job, words))

    def enlarge(picture, size, place: int):
        if not mc_moss_ref_upscale.ready():
            raise Refused(mc_plus_upscale.NOT_READY)
        tick, say = _in_line(job, stop, "Waiting to upscale")
        _set(job, RUNNING, status=f"Upscaling picture {place + 1} of {len(given)}…")
        return mc_plus_upscale.upscaled(picture, tick, say, lambda words: note(f"Picture {place + 1}: {words}"), size)

    try:
        made = mc_plus_concatenate.joined(
            given, mc_plus_concatenate.options(job.get("prompt") or job.get("draft")), enlarge,
            _stoppable(job, stop, "Joining"))
    except mc_plus_edit.EditRefused as said:
        raise Refused(str(said))
    except (Refused, _Cancelled):
        raise
    except Stopped:
        raise _Cancelled()
    except Exception as error:
        logger.warning("Model Chain: a Conversation+ concatenation failed (%s)", type(error).__name__, exc_info=True)
        why = f". {error}" if isinstance(error, Failed) else f" ({type(error).__name__})."
        said = f"The pictures could not be joined{why} model_chain.log has the details."
        _explained(said)
        raise Refused(said)
    _live(job, progress=None, status="Keeping the picture…")
    return _keep_outputs(job, [made]), None


def _run_mask(job: dict, pictures: dict, stop, held: dict) -> tuple:
    """``@mask``: what its call looks for, outlined (:mod:`mc_plus_mask`), or a mask of the thread
    worked on; with ``cutout``, a picture of the thing alone too."""
    import mc_plus_mask
    import mc_sam2
    from mc_seedvr2_runtime import Failed, Stopped

    picture = _tool_picture(job, pictures)
    tick, say = _in_line(job, stop, "Tracing its outline")
    try:
        looked, done = mc_plus_mask.options(job.get("prompt") or job.get("draft"))
        mask = pictures.get("mask")
        if mask is None or looked:
            if not mc_sam2.ready():
                raise Refused(mc_plus_mask.NOT_READY)
            thing, other = mc_plus_mask.sought(looked)
            boxes = _looked_for(job, picture, thing, held)
            _set(job, RUNNING, status="Tracing its outline…")
            mask = mc_plus_mask.traced(_on_white(picture), boxes, lambda part, held, told: mc_sam2.outlined(
                part, held, told, say), tick)
            if mc_plus_mask.share(mask) < mc_plus_mask.EMPTY:
                raise Refused(mc_plus_mask.NOTHING)
            if other:
                done = [{"do": "invert"}] + done
        mask = mc_plus_mask.worked(mask, done)
    except mc_plus_mask.MaskRefused as said:
        raise Refused(str(said))
    except (Refused, _Cancelled):
        raise
    except Stopped:
        raise _Cancelled()
    except Exception as error:
        logger.warning("Model Chain: a Conversation+ mask failed (%s)", type(error).__name__, exc_info=True)
        why = f". {error}" if isinstance(error, Failed) else f" ({type(error).__name__})."
        said = f"It could not be outlined{why} model_chain.log has the details."
        _explained(said)
        raise Refused(said)
    if mc_plus_mask.share(mask) < mc_plus_mask.EMPTY:
        raise Refused(mc_plus_mask.NOTHING)
    _live(job, progress=None, status="Keeping the mask…")
    root = outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    for name, image in ((mask_name(job["id"]), mask), (mask_view_name(job["id"]), mc_plus_mask.shown(picture, mask))):
        image.save(root / (name + ".part"), "PNG")
        (root / (name + ".part")).replace(root / name)
    cut = next((one for one in reversed(done) if one["do"] == "cutout"), None)
    outputs = []
    if cut:
        made = mc_plus_mask.cut_out(picture, mask, cut["colour"])
        outputs = _keep_outputs(job, [made if cut.get("fit") is None else mc_plus_mask.fit(made, mask, cut["fit"])])
    return outputs, {"number": max(masks(_key(job)), default=0) + 1, "of": _numbered(job),
                     "width": mask.width, "height": mask.height}


def _on_white(picture):
    import mc_moss_ref_upscale

    return mc_moss_ref_upscale.on_white(picture)


def _numbered(job: dict) -> str:
    """The picture a job works on as ``@image.N``, whatever its call names it by."""
    return str(named_inputs(job).get("picture") or "").split(" ")[0]


def _run_upscale(job: dict, pictures: dict, stop) -> list:
    """``@upscale``: the picture its call names, or the newest when it names none, made four
    times as large, or the size its call says (:mod:`mc_plus_upscale`), kept as any other a macro
    makes."""
    import mc_moss_ref_upscale
    import mc_plus_upscale
    from mc_seedvr2_runtime import Failed, Stopped

    if not mc_moss_ref_upscale.ready():
        raise Refused(mc_plus_upscale.NOT_READY)
    picture = pictures.get("picture")
    if picture is None:
        ref = mc_plus_upscale.newest(_key(job))
        if not ref:
            raise Refused(mc_plus_upscale.NO_PICTURE)
        picture = _picture(job, ref)
        _set(job, inputs={"picture": ref}, note=f"No picture was named, so the newest was used: {ref}.")
    _set(job, RUNNING, status="Upscaling…")
    tick, say = _in_line(job, stop, "Waiting to upscale")

    def blurred(words: str) -> None:
        _set(job, note=" ".join(filter(None, (job.get("note"), words))))

    wanted, said = mc_plus_upscale.asked_size(picture, job.get("prompt"))
    if said:
        blurred(said)
    try:
        made = mc_plus_upscale.upscaled(picture, tick, say, blurred, wanted)
    except Stopped:
        raise _Cancelled()
    except Exception as error:
        logger.warning("Model Chain: a Conversation+ upscale failed (%s)", type(error).__name__,
                       exc_info=True)
        why = f". {error}" if isinstance(error, Failed) else f" ({type(error).__name__})."
        said = f"The picture could not be upscaled{why} model_chain.log has the details."
        _explained(said)
        raise Refused(said)
    _live(job, progress=None, status="Keeping the picture…")
    return _keep_outputs(job, [made])


def _say_forge_failed(record: dict, said: str, error: BaseException) -> None:
    """A run Forge did not finish, in the log with its words -- what its card shows -- and
    where its traceback is: Forge's own main thread prints it to Forge's console and
    hands back its words alone (:class:`mc_plus_forge.Failed`); anything else raised on
    the way to Forge is this extension's, and its traceback goes with the line."""
    try:
        import mc_log_shown
        import mc_plus
        import mc_plus_forge as forge

        theirs = isinstance(error, forge.Failed)
        logger.warning("Model Chain: Conversation+ macro @%s: Forge's Generate failed: %s%s",
                       _logged(record.get("name")),
                       mc_log_shown.plain(mc_plus.logged_words(said)),
                       " -- Forge's console has its traceback" if theirs else "",
                       exc_info=None if theirs else mc_log_shown.trace(error))
        _explained(said)
    except Exception:
        logger.debug("Model Chain: a Forge run's failure could not be logged", exc_info=True)


def _loras_for(job: dict, record: dict) -> list:
    """The LoRAs a Forge run uses: its macro's, or those chosen for it in the thread
    (``thread_set``), with the thread's ``@forge.lora`` put in
    (:func:`mc_plus_loras.merged`) -- kept with the job as it runs (``ran_loras``), which
    ``@NAME.update`` saves into the macro."""
    chosen = job.get("thread_set")
    own = list(chosen) if isinstance(chosen, list) else list(record.get("loras") or [])
    added = job.get("thread_loras") or []
    if added:
        import mc_plus_loras

        loras = mc_plus_loras.merged(own, added)
        logger.info("Model Chain: Conversation+ macro @%s runs with %d LoRA(s) from the "
                    "conversation", _logged(record.get("name")), len(added))
    else:
        loras = [{"name": item["name"], "weight": float(item["weight"])} for item in own
                 if isinstance(item, dict) and item.get("name")]
    _set(job, ran_loras=loras)
    return loras


def last_run(key, macro_id: str) -> dict | None:
    """What the newest run of ``macro_id`` in ``key``'s thread ran with, which
    ``@NAME.update`` saves into the macro: ``{size, size_asked, seed, seed_fixed,
    seed_asked, seed_here, changes, loras, at}`` -- ``at`` when it started, ``loras`` None for
    a WanGP run, whose LoRAs are its macro's own -- or None for a macro that has not run
    there. A branch's runs are those of the replies it copied too."""
    _load()
    shown = _shown_in(key)
    with _lock:
        mine = [job for job in _jobs.values()
                if ((job.get("character") == key.character and job.get("thread_id") == key.thread_id)
                    or job["id"] in shown)
                and job.get("macro_id") == macro_id
                and (isinstance(job.get("ran"), dict) or isinstance(job.get("ran_loras"), list))]
    mine = mine or [job for job in _older(key) if job.get("macro_id") == macro_id
                    and (isinstance(job.get("ran"), dict) or isinstance(job.get("ran_loras"), list))]
    if not mine:
        return None
    newest = max(mine, key=lambda job: (float(job.get("started") or 0.0),
                                        float(job.get("created") or 0.0)))
    found = copy.deepcopy(newest.get("ran")) if isinstance(newest.get("ran"), dict) else {}
    found["loras"] = copy.deepcopy(newest["ran_loras"]) if isinstance(newest.get("ran_loras"), list) else None
    found["at"] = float(newest.get("started") or newest.get("created") or 0.0)
    return found


def batch_of(job: dict) -> dict:
    """``{size, count}`` a Forge job makes: what it recorded, each 1 to
    :data:`mc_plus.MAX_BATCH`; one picture for a job made before the thread had a batch."""
    import mc_plus

    found = job.get("batch") if isinstance(job.get("batch"), dict) else {}
    return {"size": mc_plus._batch_value(found.get("size", 1)),
            "count": mc_plus._batch_value(found.get("count", 1))}


def _keep_output(job: dict, index: int, image, seed=None) -> dict:
    """One picture a job made, kept as its ``index``-th (a picture among WanGP's files):
    WanGP's run has one seed, and every file of it says that one."""
    return _keep_outputs(job, [image], start=index, seed=seed)[0]


def _keep_outputs(job: dict, images: list, start: int = 1, seed=None) -> list:
    """Every picture a run made, kept as ``<job>-<n>.png`` and numbered in the thread in
    the order Forge made them, in one go: a batch's pictures are ``@image.N`` in a row.
    Each says its seed: the one its own infotext says, else ``seed`` and one more for each
    picture after the first, as Forge counts a batch's."""
    import mc_plus

    import mc_screen_copy

    root = outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    kept = []
    for index, image in enumerate(images, start=start):
        name = f"{job['id']}-{index}.png"
        partial = root / (name + ".part")
        info = None
        try:
            from PIL import PngImagePlugin

            said = (getattr(image, "info", None) or {}).get("parameters")
            if said:
                info = PngImagePlugin.PngInfo()
                info.add_text("parameters", str(said))
        except Exception:
            info = None
        image.save(partial, "PNG", pnginfo=info) if info is not None else image.save(partial, "PNG")
        partial.replace(root / name)
        mc_screen_copy.ahead(root / name)
        own = seed_in((getattr(image, "info", None) or {}).get("parameters"))
        if own is None and isinstance(seed, int):
            own = seed + index - start
        kept.append((f"{OUTPUT_PREFIX}{job['id']}:{index}", name, image, own))
    numbers = mc_plus.number_pictures(_key(job), [record for record, _, _, _ in kept])
    return [{"kind": "image", "number": numbers[record], "width": int(image.size[0]),
             "height": int(image.size[1]), "file": name, "seed": own}
            for record, name, image, own in kept]


# -------------------------------------------------------------------- WanGP --


def _run_wangp(job: dict, record: dict, prompt: str, pictures: dict, size, stop, seed=None,
               changes=None) -> list:
    """As :func:`_run_forge`: ``changes`` the settings the run changes, by WanGP's keys;
    ``size`` its ``resolution``, ``seed`` its ``seed``."""
    import mc_plus
    import mc_plus_macros as macros
    import mc_plus_video_progress
    import mc_wangp

    mini = mc_wangp.macros_module()
    if mini is None:
        raise Refused("Mini Paint NEO's WanGP is not here, or is older than Conversation+ "
                      "needs. Update Mini Paint NEO and start WanGP.")
    settings = record.get("settings") or {}
    images = {}
    if pictures.get("first") is not None:
        images["start"] = pictures["first"]
    if pictures.get("last") is not None:
        images["end"] = pictures["last"]
    if pictures.get("picture") is not None:
        images["references"] = [pictures["picture"]]
    before, after = _placed(job)
    # Every capital AND and OR in lower case before WanGP reads it (mc_prompt_capitals).
    import mc_prompt_capitals

    words, lowered = mc_prompt_capitals.lowered_count(_joined(before, prompt, after))
    if lowered:
        logger.info("Model Chain: Conversation+: %d capital AND or OR in a run's prompt were written "
                    "in lower case before WanGP read it", lowered)
    snapshot = changed_snapshot(settings.get("snapshot"), record,
                                changes if changes is not None else job.get("changes"), seed=seed)
    if record["kind"] == macros.REF_VIDEO:
        snapshot = with_picture_places(snapshot, images, sized=bool((size or {}).get("follows")))
    answer = mini.submit({"snapshot": snapshot,
                          "target": settings.get("target"), "model": settings.get("model")},
                         words, images=images or None,
                         size=_sides(size),
                         # None while they are the snapshot's own: WanGP then runs its
                         # recorded multipliers, a schedule per phase or step included.
                         loras=macros.wangp_loras_to_send(record))
    if not isinstance(answer, dict) or not answer.get("ok"):
        said = (answer or {}).get("message") if isinstance(answer, dict) else ""
        raise Refused(said or "WanGP did not take the job.")
    wangp_job = str(answer.get("job_id") or "")
    _set(job, wangp_job=wangp_job, status="In WanGP's queue")
    deadline = time.monotonic() + WANGP_LIMIT_SECONDS
    # WanGP counts each phase of a video on its own: here, how far the whole of it is.
    video = mc_plus_video_progress.Video()
    while True:
        if stop is not None and stop.is_set():
            said = mini.cancel(wangp_job)
            if isinstance(said, dict) and not said.get("ok"):
                logger.info("Model Chain: WanGP could not be told to stop a Conversation+ job "
                            "for @%s (%s)", _logged(job.get("macro")),
                            str(said.get("code") or "no code")[:40])
            raise _Cancelled()
        found = mini.status(wangp_job) or {}
        phase = found.get("phase")
        if phase == "done":
            break
        if phase == "failed":
            error = found.get("error") or {}
            raise Refused(str(error.get("message") or "WanGP did not make the video."))
        if phase == "cancelled":
            raise _Cancelled()
        if not found.get("found"):
            raise Refused("WanGP's queue no longer has the job.")
        stage = " ".join(str(found.get("stage") or "").split())[:160]
        status = stage or ("WanGP is making it…" if phase == "running" else "In WanGP's queue")
        # How far WanGP has got, while it makes it (Mini Paint NEO's bridge 1.22.0):
        # its steps, the phase it is in and the time it has taken, drawn as Forge's is.
        progress = progress_of(video.read(found.get("progress"))) if phase == "running" else None
        if status != job.get("status"):
            _set(job, status=status, progress=progress)
        else:
            _live(job, progress=progress)
        if time.monotonic() > deadline:
            raise Refused("WanGP had not finished after four hours.")
        if stop is not None:
            stop.event.wait(WANGP_POLL_SECONDS)
        else:
            time.sleep(WANGP_POLL_SECONDS)
    files = list(mini.output_files(wangp_job) or [])[:4]
    if not files:
        raise Refused("WanGP finished without a file.")
    outputs = []
    for index, file in enumerate(files, start=1):
        record_name = f"{OUTPUT_PREFIX}{job['id']}:{index}"
        suffix = Path(str(file)).suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            try:
                from PIL import Image

                with Image.open(file) as opened:
                    opened.load()
                    outputs.append(_keep_output(job, index, opened.convert("RGB"), seed=seed))
                continue
            except Exception:
                logger.debug("Model Chain: a picture WanGP made could not be kept", exc_info=True)
        number = mc_plus.number_videos(_key(job), [record_name])[record_name]
        # Its card shows this, not the video: kept now, so it is there as the card is drawn.
        _first_frame(job["id"], index, Path(str(file)))
        if (size or {}).get("follows"):
            # WanGP worked the size out from the reference: said as the file has it.
            size = _measured(record, size, Path(str(file)))
            _set(job, size=size)
        outputs.append({"kind": "video", "number": number,
                        "width": int((size or {}).get("width") or 0),
                        "height": int((size or {}).get("height") or 0),
                        "type": suffix.lstrip(".") or "mp4", "seed": seed})
    return outputs


def _measured(record: dict, size: dict, path: Path) -> dict:
    """``size`` with the width and height ``path``, the video made, really has; as it was
    worked out where the file cannot be read."""
    import mc_plus_size

    try:
        import mc_llm_video

        found = mc_llm_video.probe(path)
        width, height = int(found["width"]), int(found["height"])
    except Exception as error:
        logger.debug("Model Chain: a WanGP video's size could not be read (%s)", type(error).__name__)
        return size
    return {**size, "width": width, "height": height, "shape": mc_plus_size.shape_of(
        width, height, mc_plus_size.block_of(record.get("resolutions")))}


def with_picture_places(snapshot, images: dict, sized: bool = False) -> dict | None:
    """``snapshot`` with WanGP's two settings that say what a run's pictures are for
    written for ``images`` alone; the macro's own untouched.

    ``image_prompt_type``: ``S`` a first frame, ``E`` a last one. ``video_prompt_type``:
    ``I`` a reference image; its ``K`` beside it takes the video's shape from the picture,
    the run's size being the pixels to spend -- ``sized``, where the run says so
    (:func:`_takes_reference_size`) -- and ``F`` puts it in the video as a frame. Mini Paint's bridge
    turns on what a job's pictures need and leaves what is on already, which is not
    enough here: for a last frame alone it turns on ``S`` as well, and WanGP then refuses
    the job ("You must provide a Start Image"); for a reference it turns on ``KI``, and
    leaves an ``F`` the snapshot had."""
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("settings"), dict):
        return snapshot
    changed = {**snapshot, "settings": dict(snapshot["settings"])}
    settings = changed["settings"]

    def letters(key, out, put):
        kept = "".join(letter for letter in str(settings.get(key) or "") if letter not in out)
        settings[key] = kept + put

    first, last = bool(images.get("start")), bool(images.get("end"))
    # A first frame takes the place of a video the snapshot continued (V, L), and so does a
    # run of the prompt alone: WanGP's Text Only, which is no letter at all.
    letters("image_prompt_type", "SETVL" if first or not images else "SET", ("S" if first else "") + ("E" if last else ""))
    letters("video_prompt_type", "KFI", ("KI" if sized else "I") if images.get("references") else "")
    return changed


def changed_snapshot(snapshot, record: dict, changes, seed=None) -> dict | None:
    """Mini Paint's snapshot with a call's changes put into WanGP's settings, by the
    keys WanGP gave them (a row's ``name``); the macro's own snapshot untouched. The
    size goes in as the run's size, and ``seed`` -- the run's, chosen by
    :func:`_seed_for` -- as WanGP's ``seed``; WanGP's own check of the job judges the
    rest. A snapshot holding no settings goes as it is, for Mini Paint to refuse in its
    words: the changes alone are no job."""
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("settings"), dict):
        return snapshot
    rows = {row["key"]: row for row in record.get("sheet") or []}
    wanted = {key: value for key, value in (changes or {}).items()
              if key in rows and key not in ("size", "seed") and rows[key].get("type") != "fixed"}
    if not wanted and seed is None:
        return snapshot
    changed = copy.deepcopy(snapshot)
    for key, value in wanted.items():
        changed["settings"][rows[key]["name"]] = value
    if seed is not None:
        changed["settings"][(rows.get("seed") or {}).get("name") or "seed"] = int(seed)
    return changed


SMALL_SIDE = 384
"""The longest side of the copy a card's tile shows of a picture a job made: a batch's
hundred pictures are a hundred of these on the page, never a hundred whole PNGs over a
remote connection (2026-11-04, Mini Paint NEO: "I need this to be fast. On a remote
connection to my host"). The whole picture is asked for full screen and for a save."""


def small_name(file_name: str) -> str:
    return str(file_name).rsplit(".", 1)[0] + ".small.jpg"


def first_name(job_id: str, index: int) -> str:
    """The name a video's first frame is kept under in :func:`outputs_root`."""
    return f"{job_id}.{int(index)}.first.jpg"


def small(job_id: str, index: int):
    """``(path, "image/jpeg")`` of a small copy of the picture a job made -- made the
    first time it is asked for, kept beside it and gone with it -- or None. A video's is
    its first frame (:func:`_first_frame`), what its card and the @video list show for it,
    or None when that cannot be read: never the video itself (2026-12-24). A picture that
    cannot be read, and an animated GIF, are answered whole by :func:`served`. Where the
    job has no record any more, or WanGP no longer has the video, what is left on disk of
    it is answered (:func:`_left`)."""
    found = served(job_id, index)
    if found is None:
        left = _left(job_id, index)
        if left is None:
            return None
        if left[0] == "video":
            return left[1], "image/jpeg"
        found = (left[1], "image/png")
    if found is not None and found[1] != "image/png":
        first = _first_frame(job_id, index, found[0])
        return first if first is not None or found[1] != "image/gif" else found
    if found is None or found[1] != "image/png":
        return found
    path = found[0]
    copy_path = path.with_name(small_name(path.name))
    try:
        if copy_path.is_file() and copy_path.stat().st_mtime >= path.stat().st_mtime:
            return copy_path, "image/jpeg"
        from PIL import Image

        with Image.open(path) as image:
            image.load()
            shown = image.convert("RGB")
        shown.thumbnail((SMALL_SIDE, SMALL_SIDE))
        partial = copy_path.with_name(copy_path.name + ".part")
        shown.save(partial, "JPEG", quality=82)
        partial.replace(copy_path)
        return copy_path, "image/jpeg"
    except Exception:
        logger.debug("Model Chain: a Conversation+ picture's small copy could not be made", exc_info=True)
        return found


def _first_frame(job_id: str, index: int, path: Path):
    """``(path, "image/jpeg")`` of a small copy of a video's first frame, kept in
    Conversation+'s own folder -- never beside WanGP's file -- and made again when the
    video is newer; None when it cannot be read."""
    copy_path = outputs_root() / first_name(job_id, index)
    try:
        if copy_path.is_file() and copy_path.stat().st_mtime >= path.stat().st_mtime:
            return copy_path, "image/jpeg"
        import mc_llm_video

        shown = mc_llm_video.first_picture(path)
        if shown is None:
            return None
        shown.thumbnail((SMALL_SIDE, SMALL_SIDE))
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        # A name of its own: two pages may ask for it at once.
        partial = copy_path.with_name(f"{copy_path.name}.{secrets.token_hex(4)}.part")
        try:
            shown.save(partial, "JPEG", quality=82)
            partial.replace(copy_path)
        finally:
            partial.unlink(missing_ok=True)
        return copy_path, "image/jpeg"
    except Exception:
        logger.debug("Model Chain: a Conversation+ video's first frame could not be kept",
                     exc_info=True)
        return None


def served(job_id: str, index: int):
    """``(path, media type)`` of what a job made, for its card, or None. A video is read
    back from Mini Paint NEO, which answers only files in WanGP's outputs."""
    _load()
    job = _known(job_id)
    with _lock:
        if job is not None and int(index) == 0 and isinstance(job.get("mask"), dict):
            output = {"kind": "mask"}
        elif job is None or not 1 <= int(index) <= len(job.get("outputs") or []):
            return None
        else:
            output = dict(job["outputs"][int(index) - 1])
        wangp_job = job.get("wangp_job") or ""
    if output.get("kind") == "mask":
        found = outputs_root() / mask_view_name(job_id)
        return (found, "image/png") if found.is_file() else None
    if output.get("kind") == "image":
        found = output_file(f"{OUTPUT_PREFIX}{job_id}:{int(index)}")
        return (found, "image/png") if found is not None else None
    import mc_wangp

    mini = mc_wangp.macros_module()
    if mini is None or not wangp_job:
        return None
    files = list(mini.output_files(wangp_job) or [])
    if not 1 <= int(index) <= len(files):
        return None
    found = Path(str(files[int(index) - 1]))
    if not found.is_file():
        return None
    kind = {".webm": "video/webm", ".mkv": "video/x-matroska", ".mov": "video/quicktime",
            ".gif": "image/gif", ".avi": "video/x-msvideo"}.get(found.suffix.lower(), "video/mp4")
    return found, kind


SAVE_TO = ("folder", "forge")
"""Where a card's picture is saved, as the gallery's two save zones save one (the Gallery
Quadrant): ``folder``, its top-left zone set to a folder on this machine; ``forge``, its
top-right zone, Forge's own Save. The top-left zone set to the browser's downloads is the
page's alone: it downloads what the card already shows."""


def _forge_opts():
    try:
        from modules import shared

        return shared.opts
    except Exception:
        return None


def _forge_save_folder(opts) -> Path:
    """The folder Forge's Save button writes into (Settings -> Paths for saving), resolved
    as Forge resolves it: absolute as given, else beside the WebUI's data."""
    import mc_gallery_quadrant as quadrant

    named = str(getattr(opts, "outdir_save", "") or "").strip() if opts is not None else ""
    if not named:
        raise Refused("Forge's Save has no folder: Settings → Paths for saving names it.")
    where = Path(os.path.expanduser(named))
    if not where.is_absolute():
        where = quadrant.data_directory() / where
    return where


def save_output(job_id: str, index, to: str) -> dict:
    """What a job made, copied where the gallery's save zones put a picture (2026-12-10:
    "save buttons that match the gallery buttons that I have now for the 2 save buttons"):
    ``folder`` into the Gallery Quadrant's folder, ``forge`` into Forge's Save folder. A
    picture goes under its macro's name; a video, which only the folder takes, under
    WanGP's. ``{ok, name}``; raises :class:`Refused` with a sentence. Nothing logged names
    the file or the folder."""
    import mc_gallery_quadrant as quadrant

    if to not in SAVE_TO:
        raise Refused("Saved where?")
    try:
        index = int(index)
    except (TypeError, ValueError):
        raise Refused("That is no longer here.")
    found = served(str(job_id or ""), index)
    if found is None:
        raise Refused("That is no longer here.")
    path, media = found
    picture = media == "image/png"
    with _lock:
        job = _known(job_id) or {}
        macro = re.sub(r"[^a-z0-9._-]", "", str(job.get("macro") or "").lower()).strip("._-")[:48] or "macro"
    opts = _forge_opts()
    if to == "folder":
        if opts is None or quadrant.destination_of(opts) != quadrant.DESTINATION_FOLDER:
            raise Refused("The gallery's top-left zone saves to the browser's downloads (Settings → "
                          "Model Chain: Gallery Quadrant). Reload the page if you changed it.")
        try:
            folder = quadrant.resolve_folder(getattr(opts, quadrant.OPT_FOLDER, ""))
        except quadrant.SaveRefused as refusal:
            raise Refused(refusal.reason)
        where = "the Gallery Quadrant's folder"
    else:
        if not picture:
            raise Refused("Forge's Save keeps pictures. Save a video with ⬇.")
        folder = _forge_save_folder(opts)
        where = "Forge's Save folder"
    name = f"{macro}-{job_id}-{index}.png" if picture else Path(path).name
    try:
        written = quadrant.save_copy(Path(path), folder, name=name)
    except quadrant.SaveRefused as refusal:
        raise Refused(refusal.reason)
    logger.info("Model Chain: a Conversation+ %s saved into %s", "picture" if picture else "video",
                where)
    return {"ok": True, "name": written.name}


# ------------------------------------------------------- writing the result --


def _unchecked():
    from mc_llm_conversation_store import UNCHECKED

    return UNCHECKED


def _locate(conversation, job_id: str):
    """``(message, version, text)`` of the reply that keeps ``job_id``, or None."""
    import mc_plus

    found = mc_plus.reply_jobs(conversation)
    wanted = [key for key, ids in found.items() if job_id in ids]
    if not wanted:
        return None
    for message in getattr(conversation, "messages", None) or ():
        if getattr(message, "role", "") != "assistant":
            continue
        for at, version in enumerate(getattr(message, "versions", None) or ()):
            if mc_plus.digest(version) in wanted:
                return message, at, version
    return None


def _shown_prompt(job: dict) -> str:
    """The words a call is given in its reply when it ran: the prompt written for it
    (the refine pass, or a change on its card) where that is not what the model
    first wrote. A fixed prompt is never written into the reply."""
    prompt = str(job.get("prompt") or "").strip()
    if job.get("fixed") or not prompt or prompt == str(job.get("draft") or "").strip():
        return ""
    return prompt


def _write_result(job: dict) -> str:
    """Write what ``job`` did into its reply: ``written``, ``busy`` (try again) or
    ``gone`` (no reply keeps it any more)."""
    import mc_llm_conversation_service as service
    import mc_llm_thinking
    from mc_llm_conversation_store import Receipt, StoreRefusal, ThreadBusy, transaction

    import mc_plus

    line = mc_plus.result_line(job)
    key = _key(job)
    answer = {"outcome": "gone"}

    def change(conversation):
        found = _locate(conversation, job["id"])
        if found is None:
            return False
        message, at, text = found
        changed = mc_plus.with_result(text, int(job.get("step") or 1), line, _shown_prompt(job))
        if changed == text:
            return False
        reasoning = mc_llm_thinking.reasoning_for(conversation, text)
        message.versions[at] = changed
        mc_plus.keep_jobs(conversation, changed, [], replace=text)
        if reasoning:
            mc_llm_thinking.keep(conversation, changed, reasoning)
        answer["outcome"] = "written"
        return True

    try:
        committed = transaction(service.chats(), key, _unchecked(), change,
                                receipt=Receipt(operation_id=f"plus-{job['id']}-result",
                                                action="plus_result"))
    except ThreadBusy:
        return "busy"
    except StoreRefusal:
        logger.info("Model Chain: what a Conversation+ job for @%s did could not be written "
                    "into its reply", _logged(job.get("macro")))
        return "gone"
    except Exception:
        logger.warning("Model Chain: what a Conversation+ job did could not be written into "
                       "its reply", exc_info=True)
        return "gone"
    if committed.written:
        service.publish(service.CONVERSATION_CHANGED, key, revision=committed.revision)
    return answer["outcome"]


def write_pending() -> bool:
    """Write every result that is waiting, in the order the jobs ended. True when one
    has to wait for its thread to be free (a reply being written into it), which is
    tried again in a moment; a result is given up after an hour of that."""
    with _lock:
        pending = [job for job in _jobs.values() if job["state"] in OVER and not job.get("written")]
    waited = False
    written = {}
    for job in sorted(pending, key=lambda item: (item.get("finished") or 0.0, item.get("step") or 0)):
        try:
            outcome = _write_result(job)
        except Exception:
            logger.warning("Model Chain: Conversation+'s writer stumbled", exc_info=True)
            outcome = "gone"
        with _lock:
            if outcome == "busy" and time.time() - float(job.get("finished") or 0.0) \
                    < RESULT_LIMIT_SECONDS:
                waited = True
                continue
            job["written"] = True
            _save_locked()
        if outcome == "written":
            key = _key(job)
            written[(key.character, key.thread_id)] = key
    for key in written.values():
        if not _results_to_come(key):
            _after_results(key)
    return waited


def _after_results(key) -> None:
    """The last of a thread's results is in: with Settings' *Note what macros make* on,
    the character notes what its last reply made first, in the background
    (:mod:`mc_plus_made_notes`), and the thread is read ahead after it; off, it is read
    ahead at once, as before."""
    try:
        import mc_plus_made_notes

        if mc_plus_made_notes.start(key, then=lambda: _read_ahead(key)):
            return
    except Exception:
        logger.debug("Model Chain: could not start noting what a reply's macros made",
                     exc_info=True)
    _read_ahead(key)


def _results_to_come(key) -> bool:
    """Whether a job of ``key``'s thread will still write into it on its own: one queued,
    writing its prompt or running, or one ended whose result is not in yet. A job
    waiting for Run under Ask first is the user's to start, and does not count."""
    with _lock:
        for job in _jobs.values():
            if (job.get("character") or "", job.get("thread_id") or "") \
                    != (key.character, key.thread_id):
                continue
            if job["state"] in ACTIVE or (job["state"] in OVER and not job.get("written")):
                return True
    return False


def _read_ahead(key) -> None:
    """Read the thread again in the background once the last result is written into
    its reply (2026-12-18, from the user's logs: "there is still delay / latency on the
    chat thread"). Each result line changes a reply llama-server has already read, and
    a model that goes back only to a checkpoint -- Qwen4 -- then reads the whole reply
    again at the next message, about 2,400 tokens and 5 s on the user's 5090. Read
    here, the next message reads only itself. One reading for a reply's results, never
    one a result; a re-roll's giving back that is waiting is not replaced
    (mc_llm_cache_update.schedule)."""
    try:
        import mc_card_queue
        import mc_llm_conversation_ops as ops

        if mc_card_queue.was_put_aside():
            if pictures_ready() <= 0 and ops.bring_back(key):
                logger.info("Model Chain: the pictures are done; the language model is started "
                            "again and reads the conversation, so the next message starts at "
                            "once")
        elif ops.rewarm(key):
            logger.info("Model Chain: a Conversation+ reply's results are written; its "
                        "conversation is read again so the next message reads only itself")
    except Exception:
        logger.debug("Model Chain: could not read a thread again after its results",
                     exc_info=True)


def _writer() -> None:
    while True:
        waited = write_pending()
        with _lock:
            _writes.wait(timeout=RESULT_RETRY_SECONDS if waited else 30.0)
