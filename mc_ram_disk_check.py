"""Is the RAM disk answering? A small write and read in its folder, and what that means
for the conversation views (docs/07 §88).

2026-12-18, from the user: a very large error when the RAM disk is off but believed on,
to be acknowledged before going on; whether the extension can talk to AIM. Then, of the
proposal: "Yes, lets build this."

While **Conversation caches** are on (``mc_llm_slot_cache.OPT_SAVE``), the folder they are
kept in is asked, at most a few seconds at a time:

- whether its drive is there and is not the system drive (``mc_llm_slot_cache.folder_refusal``,
  already bounded), then
- a write of a few kilobytes into the folder, read back and removed (:func:`_try_folder`),
  on a thread of its own, :data:`WRITE_SECONDS` at most.

It is asked when Forge has started, when a model is started with the folder, when a
conversation view opens or asks again, and whenever a cache save does not finish
(:func:`check_later`). The reading (:func:`reading`) is ``off`` while caches are off --
nothing is said then --, ``ok``, or ``failed`` with the reason in plain words: *R: is not
there*, *it stopped answering*, *Windows has only 1.1 GB of memory free*.

A failure locks Send in every conversation view until it is acknowledged
(:func:`acknowledge`); the acknowledgement lasts until Forge restarts, or until the RAM
disk answers again and then fails again (:attr:`_State.episode`). :func:`refusal` is the
sentence a request is refused with while it is not acknowledged.

AIM (the AIM Toolkit's RAM disk) is only watched, never driven: whether its RAM disk
program ``RamDyn.exe`` is running, how much memory Windows has free, and where its
settings program ``RamDiskUI.exe`` is, so a button can open it (:func:`open_settings`).
Nothing here makes, starts or stops a RAM disk, and nothing here needs an administrator.

No log line here carries a path or a drive letter (``mc_log_privacy.NoPaths``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

OFF = "off"
OK = "ok"
FAILED = "failed"
UNKNOWN = "unknown"

WRITE_SECONDS = 5.0
"""Seconds the folder has to take the check's file, give it back and let it go."""

CHECK_BYTES = 4096
CHECK_PREFIX = ".model-chain-check-"
"""The check's file: directly in the folder, named for this process, removed at once.
Its name ends in neither ``.slot`` nor ``.reroll``, so the emptying never counts it."""

LOW_MEMORY_BYTES = 2 * 1024 ** 3
"""Below this much free memory, a failure says how much Windows has: a RAM disk that
grows as it is written cannot grow without it."""

FRESH_SECONDS = 3.0
"""A reading this young answers a view's check without asking the drive again."""

PROGRAM = "RamDyn.exe"
SETTINGS_PROGRAM = "RamDiskUI.exe"
PLACES = ("AIM Toolkit", "ImDisk")
"""Folders under Program Files the settings program may be in, besides the running
RAM disk program's own."""


class _State:
    def __init__(self):
        self.guard = threading.Lock()
        self.reading: dict = {"state": UNKNOWN, "reason": "", "drive": "", "checked": 0.0,
                              "why": "", "memory_free": None, "aim": {}}
        self.episode = 0
        """Counts the times the RAM disk went from answering (or never asked) to failing."""
        self.acknowledged = 0
        self.checking: threading.Event | None = None
        self.later = False


_state = _State()


# --------------------------------------------------------------------------- #
# The check
# --------------------------------------------------------------------------- #


def check(why: str = "") -> dict:
    """Ask the folder now and answer the reading (:func:`reading`). A check already
    being made is waited for instead of asking twice."""
    with _state.guard:
        running = _state.checking
        if running is None:
            running = _state.checking = threading.Event()
            mine = True
        else:
            mine = False
    if not mine:
        running.wait(WRITE_SECONDS + 30.0)
        return reading()
    try:
        found = _ask(why)
        _take(found)
    finally:
        with _state.guard:
            _state.checking = None
        running.set()
    return reading()


def check_if_old(why: str = "") -> dict:
    """:func:`check`, unless the last reading is younger than :data:`FRESH_SECONDS`."""
    with _state.guard:
        young = time.monotonic() - float(_state.reading.get("checked") or 0.0) < FRESH_SECONDS
        known = _state.reading.get("state") != UNKNOWN
    if young and known:
        return reading()
    return check(why)


def check_later(why: str = "") -> None:
    """:func:`check` on a thread of its own, once however often it is asked while one is
    waiting or being made: for a start, a model loading and a save that did not finish."""
    with _state.guard:
        if _state.later:
            return
        _state.later = True

    def run():
        try:
            check(why)
        except Exception:
            logger.debug("Model Chain: the RAM disk check did not finish", exc_info=True)
        finally:
            with _state.guard:
                _state.later = False

    threading.Thread(target=run, name="model-chain-ram-disk-check-later", daemon=True).start()


def _ask(why: str) -> dict:
    import mc_llm_slot_cache as cache

    found = {"state": OFF, "reason": "", "drive": "", "checked": time.monotonic(), "why": why,
             "memory_free": _memory_free(), "aim": aim_status()}
    if not cache.enabled() or cache.budget_bytes() <= 0:
        return found
    raw = cache.folder_setting()
    path = Path(raw) if raw else None
    found["drive"] = _drive_name(path)
    refused = cache.folder_refusal(raw)
    if refused is not None:
        found.update(state=FAILED, reason=_plain(refused, found["drive"], found["memory_free"]),
                     cause=_cause(refused))
        return found
    problem = _try_folder(path)
    if problem:
        found.update(state=FAILED, reason=_with_memory(problem, found["memory_free"]),
                     cause="write")
        return found
    found["state"] = OK
    return found


def _try_folder(folder: Path) -> str:
    """A small write into ``folder``, read back and removed; "" when that worked, else
    why not, in words with no path in them."""
    import mc_llm_slot_cache as cache

    def work():
        folder.mkdir(parents=True, exist_ok=True)
        name = folder / f"{CHECK_PREFIX}{os.getpid()}"
        data = os.urandom(CHECK_BYTES)
        try:
            with open(name, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            with open(name, "rb") as handle:
                back = handle.read()
        finally:
            try:
                name.unlink()
            except OSError:
                pass
        return back == data

    try:
        same = cache._within(WRITE_SECONDS, work)
    except cache.DriveStalled:
        return "it stopped answering: a small write did not finish in 5 seconds"
    except OSError as exc:
        if getattr(exc, "errno", None) == 28:  # ENOSPC
            return "it is full: a small write found no room"
        return "it refused a small write"
    if not same:
        return "a small write did not read back the same"
    return ""


def _drive_name(path: Path | None) -> str:
    """The drive as the dialog names it: ``R:`` on Windows, the folder elsewhere."""
    if path is None:
        return ""
    if os.name == "nt":
        return path.drive or str(path.anchor).rstrip("\\/")
    return str(path)


def _cause(refused: str) -> str:
    import mc_llm_slot_cache as cache

    if refused == cache.NOT_THERE:
        return "missing"
    if refused == cache.STALLED:
        return "stalled"
    if refused.startswith("No RAM disk folder"):
        return "unset"
    return "refused"


def _plain(refused: str, drive: str, memory_free) -> str:
    """The cache module's refusal said for the dialog: the drive by its name."""
    import mc_llm_slot_cache as cache

    named = drive or "The RAM disk"
    if refused == cache.NOT_THERE:
        return _with_memory(f"{named} is not there", memory_free)
    if refused == cache.STALLED:
        return _with_memory(f"{named} stopped answering", memory_free)
    if refused.startswith("No RAM disk folder"):
        return "no RAM disk folder is chosen in LLM Studio → Setup"
    return refused.rstrip(".")


def _with_memory(reason: str, memory_free) -> str:
    if memory_free is not None and 0 < memory_free < LOW_MEMORY_BYTES:
        return f"{reason}. Windows has only {memory_free / 1024 ** 3:.1f} GB of memory free"
    return reason


def _take(found: dict) -> None:
    """Keep ``found`` as the reading, counting a new episode when the RAM disk goes from
    answering (or not yet asked) to failing, and logging a change of state."""
    with _state.guard:
        before = _state.reading.get("state")
        if found["state"] == FAILED and before != FAILED:
            _state.episode += 1
        _state.reading = found
    if before != found["state"]:
        if found["state"] == FAILED:
            logger.warning("Model Chain: the RAM disk check failed (%s); conversation caches are "
                           "not being kept", found.get("cause", "write"))
        elif found["state"] == OK and before == FAILED:
            logger.info("Model Chain: the RAM disk answers again; conversation caches are kept")


# --------------------------------------------------------------------------- #
# What the views read
# --------------------------------------------------------------------------- #


def reading() -> dict:
    """The last reading, for the views: ``state``, ``reason``, ``drive``, ``episode``,
    ``acknowledged`` (this episode), ``blocks`` (Send is locked), ``memory_free``,
    ``aim`` and ``seconds`` since it was taken."""
    with _state.guard:
        found = dict(_state.reading)
        episode, acknowledged = _state.episode, _state.acknowledged
    failed = found.get("state") == FAILED
    found["episode"] = episode
    found["acknowledged"] = bool(failed and acknowledged == episode)
    found["blocks"] = bool(failed and acknowledged != episode)
    checked = float(found.pop("checked", 0.0) or 0.0)
    found["seconds"] = round(time.monotonic() - checked, 1) if checked else None
    found.pop("why", None)
    return found


def summary() -> dict:
    """The few keys a conversation view carries with every view of it."""
    found = reading()
    return {key: found.get(key) for key in ("state", "reason", "drive", "episode",
                                            "acknowledged", "blocks")}


def acknowledge(episode=None) -> dict:
    """The user's *I understand, continue without caches* for the episode on their screen
    (the current one when none is named); an older episode's is ignored."""
    with _state.guard:
        current = _state.episode
        try:
            asked = current if episode is None else int(episode)
        except (TypeError, ValueError):
            asked = -1
        if asked == current and _state.reading.get("state") == FAILED:
            _state.acknowledged = current
            done = True
        else:
            done = False
    if done:
        logger.info("Model Chain: going on without conversation caches, as acknowledged")
    return reading()


def blocking() -> bool:
    return bool(reading()["blocks"])


REFUSAL = ("Your RAM disk is off, so conversation caches are not being kept. Open the "
           "RAM disk notice and choose “I understand, continue without caches”, or "
           "“Check again” once it is back.")


def refusal() -> str | None:
    """The sentence a conversation request is refused with while a failure is not yet
    acknowledged; None otherwise."""
    return REFUSAL if blocking() else None


# --------------------------------------------------------------------------- #
# AIM, watched
# --------------------------------------------------------------------------- #


def _memory_free():
    try:
        import mc_broker

        free = int(mc_broker.free_ram_bytes())
    except Exception:
        return None
    return free if free > 0 else None


def aim_status() -> dict:
    """``{windows, running, settings}``: whether AIM's RAM disk program is running (None
    when that cannot be read) and whether its settings program was found. Never asks for
    anything an administrator would have to give."""
    windows = os.name == "nt"
    if not windows:
        return {"windows": False, "running": None, "settings": False}
    running, folder = _program_running()
    return {"windows": True, "running": running, "settings": _settings_program(folder) is not None}


def _program_running():
    """``(running, its folder)``; ``(None, None)`` when the process list cannot be read."""
    try:
        import psutil
    except ImportError:
        return None, None
    wanted = PROGRAM.casefold()
    try:
        for process in psutil.process_iter(["name"]):
            name = str(process.info.get("name") or "").casefold()
            if name != wanted:
                continue
            try:
                return True, Path(process.exe()).parent
            except Exception:
                return True, None
    except Exception:
        return None, None
    return False, None


def _settings_program(folder: Path | None = None) -> Path | None:
    places = []
    if folder is not None:
        places.append(Path(folder))
    for root in (os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles"),
                 os.environ.get("ProgramFiles(x86)")):
        if root:
            places.extend(Path(root) / name for name in PLACES)
    for place in places:
        found = place / SETTINGS_PROGRAM
        try:
            if found.is_file():
                return found
        except OSError:
            continue
    return None


def open_settings() -> tuple[bool, str]:
    """Open AIM's RAM disk settings program on this computer; ``(opened, words)``. Windows
    asks for an administrator's leave itself, as it does when it is opened by hand."""
    if os.name != "nt":
        return False, "AIM's RAM disk settings are a Windows program."
    _, folder = _program_running()
    found = _settings_program(folder)
    if found is None:
        return False, "AIM's RAM disk settings program was not found on this computer."
    try:
        os.startfile(str(found))  # noqa: S606 -- the user's press, a program found above
    except OSError:
        return False, "Windows did not open AIM's RAM disk settings."
    return True, "AIM's RAM disk settings are opening on the computer Forge runs on."


def forget() -> None:
    """For tests: as at Forge's start."""
    global _state
    _state = _State()
