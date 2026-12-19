"""Saved prompt caches: a conversation's llama.cpp slot, kept on a RAM disk across restarts.

llama-server keeps what it has read of a prompt -- the key/value cache -- in the
slot that read it, and a reply that continues the conversation reads only what
is new since the last one. That cache lives in the process. A WebUI restart,
Unload, a change of model or device, the projector arriving: each ends the
process, and the next reply reads the whole conversation again from its first
token. From one user's logs, five days on an Intel Arc: eighteen WebUI
restarts, and every first reply after one read four to six thousand tokens at
50 to 90 a second -- a minute or more before its first word, on top of the
model load. On an RTX 5090 the same read took one to two seconds, which is why
the cost only ever showed on the slower device.

llama-server can write a slot's cache to a file and read it back
(``--slot-save-path``, ``POST /slots/{id}?action=save|restore``). The build
this was written against (b10621) saves a slot with pictures in it too -- the
image chunks are serialized beside the tokens -- so a projector loaded from the
start does not rule it out, as it did on older builds. This module uses that:

* **After every completed conversation reply** the slot that answered is saved
  to a file named for the conversation and for the server that wrote it. The
  reply asks llama-server which slot answered (``verbose`` with
  ``response_fields: ["id_slot"]``, so the extra field is that number and
  nothing else), which keeps the file the right slot's with six warm caches
  shared by several roles.
* **Before the first reply of a conversation on a freshly started server** a
  saved file for that conversation and that server is read into a slot nobody
  has used yet, and the reply is sent to that slot. The prompt resumes where
  the file ends, as it would have in the process that wrote it.

What a file is valid for -- its *identity* -- is the llama-server build, the
model file, the projector, whether the sliding-window cache is kept whole, and
the cache types. Anything else that differs either does not matter to a saved
cache or makes llama-server refuse the restore, which costs nothing but the
attempt: the reply reads its prompt in full, as it would have without this,
and the file it saves afterwards is the new server's.

**A model with a sliding window is resumed only where it can be exactly.**
Checked against a real llama-server at b10621, not only read from its source.
When llama.cpp writes a slot, the sliding-window blocks keep only the positions
inside the window -- ``llama_kv_cache::state_write`` skips every cell the
window has passed, and it does so with ``--swa-full`` as well, because the
full-size window cache is still built with the model's window. A restored slot
of such a model holds exactly one window of positions, and:

* **with the window cache** llama.cpp never resumes it. Its check that enough
  of the window is left is inclusive by one, a restored slot has exactly one
  window and no more, and the checkpoint it would fall back on is not part of a
  slot file. Every restore was read in full. So nothing is saved there.
* **with the full cache** it resumes wherever the new prompt parts from the
  saved one within the last window. Where that is the end of the saved state,
  nothing is missing and the resume is exact. Anywhere earlier, the tokens it
  reads again see part of their window missing.

So for a model with a window, on the full cache, a file is read back only after
the new prompt has been shown to *extend* the saved one token for token: the
file's own token list against llama-server's rendering (``/apply-template``)
and tokenizing (``/tokenize``) of the new request, which is how the server
itself will see it. A request that does not extend it -- a regenerated reply,
an edit, a picture in the prompt -- is read in full, as it would have been
without this. Gemma 4 needs :mod:`mc_llm_template` for any of its prompts to
extend the last one, so its cache is saved only when that fix is on the line.

A model without a window -- pure attention, or a hybrid whose recurrent state
llama.cpp either resumes exactly or re-reads -- is saved and restored with no
check, and resumes exactly where a reply in a running server would have.

**Kept on a RAM disk, or nowhere.** Since 2026-12-17, at the user's word ("I
don't want this to touch my SSD ... There should be a toggle to decide whether or
not I want to save that cache inside of my RAM folder or not at all"), slot files
are written only into a folder on a RAM disk the user chose (:data:`OPT_FOLDER`,
:func:`directory`), and only while the switch is on (:data:`OPT_SAVE`, off by
default). llama-server hands a slot over only as a file in the folder it was
started with, so with no RAM disk folder it is started with none and writes no
slot file anywhere: the saved caches and a re-roll's backup
(:mod:`mc_llm_reroll_backup`) both stand down. A folder on the drive Windows runs
from, or on a drive Windows reports as an SSD, a hard drive, a USB drive or a
file-backed virtual disk, is refused (:func:`folder_refusal`), and a RAM disk that
is not there when a server starts leaves that server saving nothing -- never
falling back to a drive. Every start removes the slot files earlier builds kept
on the SSD (:func:`sweep`). A file is the conversation's whole cache: tens of
megabytes for a short conversation, about 15 GB for Qwen4 at a million tokens. A
save is weighed before it is made -- llama-server's own count of the slot's
tokens times the model's cache per token (:func:`expected_bytes`) -- and made only
when it leaves the RAM disk :data:`FREE_LEFT_BYTES` (:meth:`Server.save`), within
the space the user gave them (:data:`OPT_BUDGET_GB`), which a re-roll's backups
count against too.

Nothing here is content. The files hold what llama-server wrote; the names are
hashes; the console lines give token counts, sizes and times, never text, and
never the conversation's name, and never a folder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
import threading
import time
from pathlib import Path

logger = logging.getLogger("model_chain")

SLOT_SAVE_FLAG = "--slot-save-path"
"""llama-server's directory for slot files. It must exist when the server starts:
the build refuses to start on a path that is not a directory."""

DIRNAME = "prompt_caches"
"""Under the LLM data root: where builds before 2026-12-17 kept saved caches until
a default models folder had been chosen. Only swept now (:func:`sweep`)."""

MODELS_DIRNAME = ".prompt-caches"
"""Inside a models folder: where builds before 2026-12-17 kept saved caches once a
default had been chosen. Only swept now (:func:`sweep`)."""

SUFFIX = ".slot"

KEPT = "kept"
STIRRED = "stirred"
ASIDE = "aside"
"""What a conversation's request leaves in its slot (:meth:`Server.note`)."""

OPT_SAVE = "model_chain_llm_ram_disk_caches"
"""Whether conversations' caches are kept on the RAM disk (:data:`OPT_FOLDER`).
Off, the default, no slot file is written anywhere."""

OPT_FOLDER = "model_chain_llm_ram_disk_folder"
"""The folder on a RAM disk the caches are kept in, such as ``R:\\llm-slots``."""

RETIRED_SAVE = "model_chain_llm_saved_caches"
"""The switch before 2026-12-17, which saved to the models folder's drive. Not read."""

OPT_BUDGET_GB = "model_chain_llm_saved_caches_gb"
"""How much of the RAM disk the caches may take, oldest removed first."""

DEFAULT_BUDGET_GB = 4.0
"""Room for a working set. A saved cache is the conversation's key/value cache,
so its size is the model's cache per token times the conversation's length:
from tens of megabytes for a hybrid model, whose few attention blocks are all
that keep one, to several hundred for a long conversation with a model that
attends in every block."""

FREE_LEFT_BYTES = 2 * 1024 ** 3
"""What a save leaves free on its drive, at the least.

A save that would leave less is not made (:meth:`Server.save`): the drive is
somebody's, and a cache is the one thing on it that can always be made again --
the conversation is read in full once more at its next start."""

CHECKPOINTS_AT_MOST = 32
CHECKPOINT_SPACING = 8_192
"""llama.cpp b13007's ``--ctx-checkpoints`` and ``--checkpoint-min-step``
defaults, which this extension does not change for a model that keeps a
recurrent state: a slot file carries up to that many copies of the state after
the cache, one at most every that many tokens."""

TOKEN_OVERHEAD_BYTES = 16
"""What one token costs a slot file besides its cache: its id in the header,
and its cell's position and sequence in front of the cache's rows
(``llama_kv_cache::state_write_meta``)."""

SLOTS_TIMEOUT = 10.0
RESTORE_TIMEOUT = 120.0
SAVE_TIMEOUT = 120.0
"""Seconds. A save or restore is a file of a few hundred megabytes read or
written by llama-server, and every request has a deadline."""

SAVE_SETTLE_SECONDS = 1.5
"""Seconds a reply's save waits before it is made (:meth:`Server.save_later`).

2026-12-18, from the user's logs: a save is llama-server writing the slot -- 3.5 GB
for Qwen4 at 86,000 tokens, about 5 s on a RAM disk -- and nothing else is served
while it writes. A Conversation+ reply that saw pictures is followed at once by the
question that notes them, which waited behind that save, and then by a cache update
that saves again. A save that a later request of the same slot overtakes inside this
time is not made: that request has changed the slot, and what made it saves the slot
as it is then -- a reply its own, a question beside the conversation the cache update
after it. A server stopping first makes the saves still waiting
(:meth:`Server.save_waiting`)."""

SEQUENCE_MAGIC = 0x67677371
"""``ggsq``: llama.cpp's sequence state file (``LLAMA_STATE_SEQ_MAGIC``)."""

SEQUENCE_VERSION = 4
"""``LLAMA_STATE_SEQ_VERSION`` at b13007, the release this extension pins."""

SEQUENCE_VERSIONS = (2, SEQUENCE_VERSION)
"""Every sequence-file version :func:`saved_tokens` reads.

The header -- magic, version, token count, tokens -- is the same at b10621's
version 2 and b12971's version 4; what changed is after the tokens, where a
version-4 file appends the server's context checkpoints and its draft state.
Only the header is read here, so both are read alike. Refusing version 4 would
have failed closed: every windowed model's saved cache skipped and the
conversation read again in full, which is what Gemma 4 would have done after
the update. A version-2 file never reaches a b13007 server anyway -- the saved
cache's identity carries the runtime's own stamp -- but one is still read
correctly where an adopted older build wrote it."""

PACKED_VERSION = 1
"""``SERVER_TOKENS_STATE_VERSION``: how the server packs its tokens. 1 at both releases."""

NULL_TOKEN = -1
"""``LLAMA_TOKEN_NULL``: the packed layout's first word, and a picture's place."""

SLOT_FIELDS = ("verbose", "response_fields")
"""What a reply adds to its request so that its answer names its slot."""

_GB = 1024 ** 3
_MB = 1024 ** 2


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def enabled() -> bool:
    import mc_broker

    value = mc_broker.option(OPT_SAVE, False)
    if isinstance(value, str):
        return value.strip().casefold() in ("true", "1", "on", "yes")
    return bool(value)


def budget_bytes() -> int:
    import mc_broker

    raw = mc_broker.option(OPT_BUDGET_GB, DEFAULT_BUDGET_GB)
    try:
        gigabytes = float(raw)
    except (TypeError, ValueError):
        gigabytes = DEFAULT_BUDGET_GB
    return int(max(gigabytes, 0.0) * _GB)


def folder_setting() -> str:
    import mc_broker

    return str(mc_broker.option(OPT_FOLDER, "") or "").strip()


def active() -> bool:
    """Whether saving and restoring happen now: the switch on, room given, and a
    RAM disk folder that is there and is not on a drive."""
    return enabled() and budget_bytes() > 0 and directory() is not None


def directory() -> Path | None:
    """The RAM disk folder caches are kept in, or None when none is to be written."""
    if not enabled():
        return None
    raw = folder_setting()
    if folder_refusal(raw) is not None:
        return None
    return Path(raw)


def why_not() -> str | None:
    """Why nothing is kept now, in a sentence with no path in it; None when caches
    are kept. For the Setup's line and the log."""
    if not enabled():
        return "Conversation caches are off: nothing is kept, on any drive."
    if budget_bytes() <= 0:
        return "Conversation caches are on with no space given, so nothing is kept."
    return folder_refusal(folder_setting())


# --------------------------------------------------------------------------- #
# The RAM disk folder
# --------------------------------------------------------------------------- #

PHYSICAL_MEDIA = ("SSD", "HDD", "SCM")
"""``MSFT_PhysicalDisk.MediaType`` names of a real drive."""

PHYSICAL_BUSES = ("ATA", "ATAPI", "SATA", "NVMe", "SAS", "USB", "SD", "MMC", "RAID",
                  "iSCSI", "Fibre Channel", "1394", "SSA", "Spaces", "File Backed Virtual")
"""``MSFT_Disk.BusType`` names of a drive or of something kept on one: a disk on
these is not a RAM disk. A RAM disk's driver reports a virtual or SCSI bus, or no
disk at all."""

_kinds: dict = {}
_kinds_guard = threading.Lock()

NOT_THERE = ("The RAM disk is not there, so nothing is kept. Start the RAM disk, "
             "then load the model again.")

STALLED = ("The RAM disk did not answer, so nothing is kept for now. It is asked again "
           "the next time the model loads.")
""":func:`folder_refusal` when the drive did not say in :data:`DRIVE_CHECK_SECONDS`
whether it is there and what it is."""

DRIVE_CHECK_SECONDS = 10.0
"""Seconds the RAM disk has to say it is there and what it is, and to list its
folder (:func:`drive_answer`, :func:`usage`).

2026-12-18, from the user ("after i installed extension and rebooted, forge wont
start!"): the console stopped while the page was being made, where the Setup
asks the RAM disk about itself. A RAM disk whose driver is still coming up after
a restart can hold a question to it for as long as it likes, and a Windows
process held in a disk driver cannot be ended until the driver lets go. So the
question is asked on a thread of its own and its caller waits this long at
most: no cache is kept that time, and Forge goes on starting."""

POWERSHELL_SECONDS = 15.0
"""Seconds Windows has to say what a drive is (:func:`_powershell`)."""

_asking: dict = {}
"""The question to each folder's drive still being asked (:class:`_Asking`)."""


def folder_refusal(raw) -> str | None:
    """Why ``raw`` is no folder for caches, in a sentence with no path in it; None
    when it is one.

    It has to be a whole path on a drive that is there, and not on a drive this
    machine says is a real one. Windows can report a drive as an SSD or a hard
    drive; it cannot always say a drive is RAM, so a drive it says nothing about
    is taken at the user's word.
    """
    text = str(raw or "").strip()
    if not text:
        return "No RAM disk folder is chosen, so nothing is kept."
    path = Path(text)
    if not path.is_absolute():
        return "The RAM disk folder must be a whole path, such as R:\\llm-slots."
    if path.drive.startswith("\\\\") or text.startswith("\\\\"):
        return "A network folder is not a RAM disk, so nothing is kept."
    try:
        there, kind = drive_answer(path)
    except DriveStalled:
        return STALLED
    if not there:
        return NOT_THERE
    if kind == "system":
        return ("That folder is on the drive Windows runs from, which is not a RAM disk, "
                "so nothing is kept.")
    if kind in ("ssd", "hdd", "disk"):
        named = {"ssd": "an SSD", "hdd": "a hard drive"}.get(kind, "a drive")
        return (f"This machine reports that folder's drive as {named}, not a RAM disk, "
                "so nothing is kept.")
    return None


class _Asking:
    """One question to a folder's drive -- is it there, and what is it -- on a
    thread of its own, to be answered by :attr:`deadline`."""

    def __init__(self, path: Path, deadline: float):
        self.deadline = deadline
        self.found: dict = {}
        self.thread = threading.Thread(target=self._ask, args=(path,), daemon=True,
                                       name="model-chain-ram-disk-check")

    def _ask(self, path: Path) -> None:
        try:
            there = _drive_there(path)
            self.found["answer"] = (there, drive_kind(path) if there else None)
        except BaseException as exc:  # handed to the caller, who raises it
            self.found["error"] = exc


def drive_answer(path: Path, seconds: float | None = None) -> tuple[bool, str | None]:
    """``(there, kind)`` for ``path``'s drive: whether it is there
    (:func:`_drive_there`) and, if it is, what it is (:func:`drive_kind`).

    Asked on a thread of its own. A drive that has not answered in ``seconds``
    (:data:`DRIVE_CHECK_SECONDS`) raises :class:`DriveStalled`; its question is
    left to finish, and until it has, a question about the same folder raises
    at once rather than asking again, so a drive that holds every question
    holds one thread and nobody's start. A question already being asked inside
    its own time is waited for, to the end of that time.
    """
    limit = DRIVE_CHECK_SECONDS if seconds is None else max(float(seconds), 0.0)
    key = str(path).casefold() if os.name == "nt" else str(path)
    with _kinds_guard:
        asking = _asking.get(key)
        if asking is None or not asking.thread.is_alive():
            asking = _Asking(path, time.monotonic() + limit)
            _asking[key] = asking
            asking.thread.start()
    asking.thread.join(max(asking.deadline - time.monotonic(), 0.0))
    if asking.thread.is_alive():
        raise DriveStalled("the RAM disk did not answer in time")
    with _kinds_guard:
        if _asking.get(key) is asking:
            del _asking[key]
    if "error" in asking.found:
        raise asking.found["error"]
    return asking.found["answer"]


def _within(seconds: float, work, *args, **kwargs):
    """``work(*args, **kwargs)`` on a thread of its own; its answer, or what it
    raised. :class:`DriveStalled` when it has not finished in ``seconds``, and it
    is left to finish on its own."""
    found: dict = {}

    def run():
        try:
            found["answer"] = work(*args, **kwargs)
        except BaseException as exc:  # handed to the caller, who raises it
            found["error"] = exc

    worker = threading.Thread(target=run, name="model-chain-ram-disk", daemon=True)
    worker.start()
    worker.join(max(float(seconds), 0.0))
    if worker.is_alive():
        raise DriveStalled(f"the RAM disk did not answer in {seconds:g} s")
    if "error" in found:
        raise found["error"]
    return found.get("answer")


def _drive_there(path: Path) -> bool:
    """Whether ``path``'s drive is there: a RAM disk not yet made is not."""
    try:
        return Path(path.anchor).exists()
    except OSError:
        return False


def drive_kind(path: Path) -> str | None:
    """What ``path``'s drive is: ``"ram"``, ``"system"``, ``"ssd"``, ``"hdd"``,
    ``"disk"``, or None when this machine does not say. Asked once a drive."""
    key = (os.name, (path.drive or path.anchor).casefold() if os.name == "nt"
           else str(_mount_of(path)))
    with _kinds_guard:
        if key in _kinds:
            return _kinds[key]
    kind = _windows_kind(path) if os.name == "nt" else _posix_kind(path)
    with _kinds_guard:
        _kinds[key] = kind
    return kind


def forget_kinds() -> None:
    """Ask every drive again: a RAM disk made or removed since."""
    with _kinds_guard:
        _kinds.clear()


def _windows_kind(path: Path) -> str | None:
    drive = path.drive
    system = os.environ.get("SystemDrive", "C:")
    if drive and drive.casefold() == system.casefold():
        return "system"
    letter = drive[:1]
    if not letter.isalpha():
        return None
    script = (f"$p = Get-Partition -DriveLetter {letter} -ErrorAction SilentlyContinue; "
              "if ($p) { $d = $p | Get-Disk; "
              "$m = (Get-PhysicalDisk | Where-Object DeviceId -eq $d.Number).MediaType; "
              "\"$m|$($d.BusType)\" }")
    answer = _powershell(script)
    if not answer:
        return None
    media, _, bus = answer.strip().partition("|")
    media, bus = media.strip(), bus.strip()
    if media in PHYSICAL_MEDIA:
        kind = "hdd" if media == "HDD" else "ssd"
    elif bus in PHYSICAL_BUSES:
        kind = "disk"
    else:
        kind = "ram"
    logger.info("Model Chain: the conversation caches' drive reports media %s on bus %s; "
                "taken as %s", media or "none", bus or "none",
                "a RAM disk" if kind == "ram" else "a real drive")
    return kind


def _powershell(script: str) -> str:
    """What PowerShell writes for ``script``; "" when it cannot be asked.

    Given no input (``stdin`` is nothing), so it never waits on Forge's console.
    One that has not answered in :data:`POWERSHELL_SECONDS` is ended with every
    process it started (:func:`_end_tree`) and raises :class:`DriveStalled`, so
    the drive is not taken as one nothing is known of: it is asked again the
    next time. Its output is never waited for after that -- a process held in a
    disk driver keeps its pipe open after it is told to end, which is what
    ``subprocess.run`` would wait for.
    """
    import subprocess

    try:
        child = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        logger.debug("Model Chain: could not ask Windows what a drive is", exc_info=True)
        return ""
    try:
        out, _err = child.communicate(timeout=POWERSHELL_SECONDS)
    except subprocess.TimeoutExpired:
        _end_tree(child)
        logger.info("Model Chain: Windows did not say what the conversation caches' drive "
                    "is in %g s; it is asked again the next time the model loads",
                    POWERSHELL_SECONDS)
        raise DriveStalled("Windows did not say what the drive is") from None
    except Exception:
        _end_tree(child)
        logger.debug("Model Chain: could not ask Windows what a drive is", exc_info=True)
        return ""
    return out or ""


def _end_tree(child) -> None:
    """End ``child`` and every process it started; never waits on its output."""
    import subprocess

    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(child.pid)],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            logger.debug("Model Chain: taskkill could not end PowerShell", exc_info=True)
    try:
        child.kill()
    except Exception:
        pass


RAM_FILESYSTEMS = ("tmpfs", "ramfs")


def _mounts() -> list[tuple[str, str]]:
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 3:
            found.append((parts[1].replace("\\040", " "), parts[2]))
    return found


def _mount_of(path: Path) -> str:
    best = ""
    for point, _kind in _mounts():
        if (str(path) == point or str(path).startswith(point.rstrip("/") + "/")) \
                and len(point) > len(best):
            best = point
    return best


def _posix_kind(path: Path) -> str | None:
    mounts = _mounts()
    if not mounts:
        return None
    point = _mount_of(path)
    filesystem = next((kind for found, kind in mounts if found == point), "")
    return "ram" if filesystem in RAM_FILESYSTEMS else "disk"


def ssd_places() -> list[Path]:
    """Every folder builds before 2026-12-17 may have kept slot files in: the LLM
    data folder's, and every models folder's own."""
    places = [_data_directory()]
    try:
        import mc_llm_library

        places += [Path(found.path) / MODELS_DIRNAME for found in mc_llm_library.folders()]
    except Exception:
        logger.debug("Model Chain: could not list the models folders", exc_info=True)
    seen, unique = set(), []
    for place in places:
        key = str(place).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(place)
    return unique


def _data_directory() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / DIRNAME


def sweep(current: Path | None = None) -> int:
    """Remove the slot files kept in the old folders; how many were.

    Run at every start, saving or not: a cache in one of those folders is on a
    drive the user asked never to have one, and no server reads it again.
    ``current`` is left alone if it is one of them. Only :data:`SUFFIX` and
    re-roll files in this extension's own cache folders are ever touched.
    """
    import mc_llm_reroll_backup

    removed, freed = 0, 0
    for place in ssd_places():
        try:
            if current is not None and place.resolve() == Path(current).resolve():
                continue
        except OSError:
            pass
        try:
            found = ([path for suffix in (SUFFIX, mc_llm_reroll_backup.SUFFIX)
                      for path in place.glob(f"*{suffix}")] if place.is_dir() else [])
        except OSError:
            continue
        for path in found:
            try:
                size = path.stat().st_size
                path.unlink()
            except OSError:
                logger.debug("Model Chain: could not remove a saved prompt cache", exc_info=True)
                continue
            removed += 1
            freed += size
    if removed:
        logger.info("Model Chain: removed %d conversation cache file%s, %.1f GB, from the "
                    "drive earlier builds kept them on; caches are kept only on a RAM disk "
                    "now", removed, "" if removed == 1 else "s", freed / _GB)
    return removed


# --------------------------------------------------------------------------- #
# Starting a server that can save
# --------------------------------------------------------------------------- #


def windowed(model) -> bool | None:
    """Whether ``model`` has a sliding window; None when its header cannot be read."""
    import mc_gguf

    described = mc_gguf.describe(model) if model is not None else None
    if described is None:
        return None
    return described.sliding_window > 0 or any(described.swa_blocks)


def resumable(model, full_cache: bool = False, template_fixed: bool = False) -> bool:
    """Whether a saved slot of ``model`` can ever be resumed exactly on this start.

    Always for a model without a sliding window. For one with a window, only on
    the full cache, and -- for a template whose history does not extend its
    last prompt without :mod:`mc_llm_template` -- only with that fix on the
    line. A header that cannot be read is the side that saves nothing.
    """
    has_window = windowed(model)
    if has_window is None:
        return False
    if not has_window:
        return True
    if not full_cache:
        return False
    import mc_llm_template

    return template_fixed or not mc_llm_template.needs_it(model)


def launch_flags(configuration, full_cache: bool = False,
                 template_fixed: bool = False) -> list[str]:
    """``--slot-save-path <folder>`` when caches are kept on the RAM disk, the
    model can be resumed and the build has the flag.

    ``full_cache`` and ``template_fixed`` are what the rest of this start's
    command line says: whether ``--swa-full`` and ``--chat-template-file`` are on
    it. Every start first removes the slot files earlier builds kept on a drive
    (:func:`sweep`), saving or not. The folder (:func:`directory`) is made here,
    before the start, because llama-server refuses a path that is not a
    directory as a bad argument and would not start at all. A folder that cannot
    be made, or a RAM disk that is not there, leaves the flag off: the server
    starts with no folder and writes no slot file anywhere.
    """
    sweep(None)
    if enabled():
        _recheck("model")
    if not active():
        reason = why_not()
        if reason and enabled():
            _say_once(reason)
        return []
    if not resumable(getattr(configuration, "model", None), full_cache, template_fixed):
        return []
    import mc_llm_runtime

    if not mc_llm_runtime.runtime_supports(SLOT_SAVE_FLAG, configuration):
        return []
    folder = directory()
    if folder is None:
        return []
    try:
        _within(DRIVE_CHECK_SECONDS, folder.mkdir, parents=True, exist_ok=True)
    except DriveStalled:
        _say_once(STALLED)
        return []
    except OSError:
        _say_once("The RAM disk folder could not be made, so nothing is kept.")
        return []
    _guard(folder)
    return [SLOT_SAVE_FLAG, str(folder)]


def _suffixes() -> tuple[str, ...]:
    """The names of this extension's files on the RAM disk: saved caches and re-roll
    backups."""
    import mc_llm_reroll_backup

    return (SUFFIX, mc_llm_reroll_backup.SUFFIX)


def _guard(folder: Path) -> None:
    """``folder`` emptied once Forge has ended, however it ends (mc_ram_disk_guard)."""
    try:
        import mc_ram_disk_guard

        mc_ram_disk_guard.watch(folder, _suffixes())
    except Exception:
        logger.debug("Model Chain: the RAM disk's guard could not be asked for", exc_info=True)


def empty_ram_disk(when: str = "") -> tuple[int, int]:
    """Remove every conversation cache and re-roll backup this extension keeps in the
    RAM disk folder; ``(files, bytes)``.

    2026-12-18, from the user: "empty our memory from RAM disk when [Forge is]
    restarted or killed ... I don't want it to be held if we have to do a restart
    for any reason." Run at every start, before anything is loaded, and when the
    page is reloaded, after the language model has stopped; the files of a Forge
    that was killed go when it ends (:mod:`mc_ram_disk_guard`) or, failing that,
    here at the next start. Whether caches are on or off: a folder chosen once is
    emptied for as long as it is chosen. A folder on a drive this machine says is
    real is never touched -- nothing of ours was ever written there -- nor one
    whose RAM disk is not there or does not answer. Only files directly in the
    folder whose names end in :func:`_suffixes` are removed. Never raises.
    """
    raw = folder_setting()
    if not raw:
        return 0, 0
    try:
        if folder_refusal(raw) is not None:
            return 0, 0
        removed, freed = _within(DRIVE_CHECK_SECONDS, _remove_ours, Path(raw))
    except DriveStalled:
        logger.info("Model Chain: the RAM disk did not answer, so its conversation caches "
                    "are removed the next time instead")
        return 0, 0
    except Exception:
        logger.debug("Model Chain: the RAM disk could not be emptied", exc_info=True)
        return 0, 0
    if removed:
        logger.info("Model Chain: emptied the RAM disk of %d conversation cache file%s "
                    "(%.1f GB)%s", removed, "" if removed == 1 else "s", freed / _GB,
                    f" {when}" if when else "")
    return removed, freed


def _remove_ours(folder: Path) -> tuple[int, int]:
    removed, freed = 0, 0
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return 0, 0
    suffixes = _suffixes()
    for entry in entries:
        if not entry.name.endswith(suffixes):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            size = entry.stat(follow_symlinks=False).st_size
            os.unlink(entry.path)
        except OSError:
            logger.debug("Model Chain: could not remove a conversation cache from the RAM "
                         "disk", exc_info=True)
            continue
        removed += 1
        freed += size
    return removed, freed


_said: set = set()


def _recheck(why: str) -> None:
    """Ask the RAM disk again in the background (mc_ram_disk_check, docs/07 §88): a model
    is starting with the folder, or a save did not finish."""
    try:
        import mc_ram_disk_check

        mc_ram_disk_check.check_later(why)
    except Exception:
        logger.debug("Model Chain: could not ask the RAM disk again", exc_info=True)


def _say_once(reason: str) -> None:
    """A reason caches are not kept, in the log once a session."""
    if reason in _said:
        return
    _said.add(reason)
    logger.info("Model Chain: %s", reason)


def identity(runtime, model, projector, full_cache: bool, cache_types: str = "",
             template=None, steering=None) -> str:
    """Which server a saved cache belongs to, as twelve hex digits.

    Each file part is a path, size and modification time, so a replaced build,
    a re-downloaded model, a different projector or a different chat template
    is a different identity and its files are simply never offered to the new
    one. ``template`` is the ``--chat-template-file`` the start was given, if
    any: the template decides every token of every prompt. ``steering`` is the
    control vector it was given, if any (:mod:`mc_llm_control_vector`): the
    vector is in every number the cache holds, so a cache saved with one is no
    cache for a server with another or none. Left out of the identity when
    there is none, so a server started as before keeps the caches it had.
    """
    parts = [_stamp(runtime), _stamp(model), _stamp(projector),
             "full" if full_cache else "window", str(cache_types or "default"),
             _stamp(template or None)]
    if steering:
        parts.append("steering:" + _stamp(steering))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]


def _stamp(path) -> str:
    if path is None:
        return "-"
    try:
        found = Path(path)
        stat = found.stat()
        return f"{str(found).casefold()}|{stat.st_size}|{int(stat.st_mtime)}"
    except OSError:
        return f"{str(path).casefold()}|?"


def started(process, flags, identity_: str, model=None, per_token: float = 0.0,
            fixed: int = 0) -> "Server | None":
    """What saving knows about a server that has just started, or None.

    None unless the start carried :data:`SLOT_SAVE_FLAG`. Read off the flags the
    start was actually given rather than off the setting, because the setting
    can change while the server runs and only what the process was told
    decides what it can do. A model with a sliding window gets a server that
    checks a file before reading it back (see the module docstring).
    ``per_token`` and ``fixed`` are what one token of this start's cache and its
    recurrent state weigh (:func:`expected_bytes`), which is how a save is
    known to fit before it is made.
    """
    flags = [str(flag) for flag in flags or ()]
    if SLOT_SAVE_FLAG not in flags:
        return None
    position = flags.index(SLOT_SAVE_FLAG)
    if position + 1 >= len(flags):
        return None
    port = getattr(process, "port", None)
    key = getattr(process, "api_key", None)
    if not port or not key:
        return None
    folder = Path(flags[position + 1])
    try:
        # A re-roll's hand-over file a stopped process left (mc_llm_reroll_backup).
        import mc_llm_reroll_backup

        mc_llm_reroll_backup.sweep(folder)
    except Exception:
        logger.debug("Model Chain: could not sweep a re-roll's hand-over files", exc_info=True)
    return Server(f"http://127.0.0.1:{port}", str(key), folder, identity_,
                  check=bool(windowed(model)) if model is not None else False,
                  per_token=per_token, fixed=fixed)


def expected_bytes(tokens: int, per_token: float, fixed: int = 0) -> int:
    """What a slot file of ``tokens`` tokens is expected to weigh.

    The cache's rows for every token (``per_token``, the model's key/value cache
    of one token at this start's cache types), :data:`TOKEN_OVERHEAD_BYTES` for
    each, the recurrent state once (``fixed``, for a hybrid model) and once more
    for every context checkpoint llama.cpp may have appended after it. On the
    generous side where it guesses, because the two ways to be wrong are not
    alike: a save skipped that would have fitted costs one conversation read
    in full at its next start; a save that fills a drive costs whatever else
    was going to be written there.
    """
    tokens = max(int(tokens or 0), 0)
    checkpoints = (min(CHECKPOINTS_AT_MOST, tokens // CHECKPOINT_SPACING + 1)
                   if fixed > 0 else 0)
    return int(tokens * (max(float(per_token or 0.0), 0.0) + TOKEN_OVERHEAD_BYTES)
               + max(int(fixed or 0), 0) * (1 + checkpoints) + _MB)


DRIVE_TIMEOUT = 5.0
"""Seconds a drive has to say how much room it has (:func:`free_bytes`).

2026-12-18, from the user's logs: llama-server stopped answering in the middle of a
save to the RAM disk, and the re-roll's backup, which asks the drive for its room
next, never said another word -- most likely waiting on the drive. A question to
the drive that takes longer than this is a drive not answering, and nothing is
written to it."""


class DriveStalled(OSError):
    """A drive did not say how much room it has in :data:`DRIVE_TIMEOUT`."""


def free_bytes(folder: Path, timeout: float | None = None) -> int | None:
    """Free space on ``folder``'s drive, or None when it cannot be read.

    Asked on a thread of its own: a drive that does not answer in ``timeout``
    (:data:`DRIVE_TIMEOUT`) raises :class:`DriveStalled` rather than holding its
    caller, which is a reply waiting for its turn on the card."""
    import shutil

    found: dict = {}

    def ask():
        try:
            found["free"] = int(shutil.disk_usage(str(folder)).free)
        except (OSError, ValueError):
            found["free"] = None

    asker = threading.Thread(target=ask, name="model-chain-drive-room", daemon=True)
    asker.start()
    limit = DRIVE_TIMEOUT if timeout is None else max(float(timeout), 0.0)
    asker.join(limit)
    if asker.is_alive():
        raise DriveStalled(f"the drive did not answer in {limit:g} s")
    return found.get("free")


def _conversation_id(conversation) -> str:
    return hashlib.sha256(str(conversation).encode("utf-8")).hexdigest()[:24]


# --------------------------------------------------------------------------- #
# One running server
# --------------------------------------------------------------------------- #


class NotAnswering(RuntimeError):
    """llama-server did not answer a question about its slots in time: its work loop
    is busy past :data:`SLOTS_TIMEOUT` or has stopped. Nothing is written to it."""


class Refused(RuntimeError):
    """llama-server answered a slot action with an error."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status

    @property
    def permanent(self) -> bool:
        """A request this server will refuse however often it is asked."""
        return 400 <= self.status < 500


class Server:
    """What saving knows about one running llama-server, for as long as it runs."""

    def __init__(self, base_url: str, api_key: str, folder: Path, identity_: str,
                 check: bool = False, per_token: float = 0.0, fixed: int = 0):
        self.base_url = base_url
        self.api_key = api_key
        self.folder = Path(folder)
        self.identity = identity_
        self.check = check
        """Whether a file is read back only into a prompt that extends it exactly:
        a model with a sliding window, whose saved slot holds one window."""
        self.per_token = float(per_token or 0.0)
        self.fixed = int(fixed or 0)
        """What a token of this server's cache and its recurrent state weigh in a
        slot file (:func:`expected_bytes`). 0 when the start could not say, and
        then a save is checked against :data:`FREE_LEFT_BYTES` alone."""
        self._lock = threading.Lock()
        self._seen: set[str] = set()
        """Conversations this process has answered or been offered a file for.
        A conversation is restored at most once per process: after its first
        reply its cache is in a slot, and after a save the file says the same."""
        self._restored: set[int] = set()
        """Slots a file was read into, so that two conversations are never read
        into the same one."""
        self._saving = threading.Lock()
        # Which conversation each slot holds, as far as this process has sent it
        # (:meth:`note`): what a re-roll's backup is made from (mc_llm_reroll_backup).
        self._turn = 0
        self._kept: dict[str, tuple[int, int]] = {}
        self._touched: dict[int, int] = {}
        self._waiting: dict[str, tuple] = {}
        """Saves after a reply not made yet (:meth:`save_later`): a conversation's
        ``(slot, turn, conversation)``."""
        self._saved: dict[str, tuple[int, int]] = {}
        """A conversation's ``(slot, turn)`` its file holds, as this process last saved
        it: a re-roll's backup is that file when it is still the slot as it stands
        (:meth:`saved_file`), and nothing is written twice."""

    # -- whose each slot is ------------------------------------------------ #

    def note(self, conversation, slot, how: str = KEPT) -> None:
        """A request of ``conversation``'s has just used ``slot``.

        ``how``: :data:`KEPT` -- a reply or a cache update, which leaves the slot
        holding the conversation as it stands; :data:`STIRRED` -- a request beside
        it (a question with a prefilled answer: the refine pass, the check), which
        changes the slot and leaves nothing the next message can use more of;
        :data:`ASIDE` -- a re-roll sent to the conversation's slot while its state
        is held in RAM (mc_llm_reroll_backup). Each counts as a turn of the slot,
        so a backup is known to be stale once anything else has been there. A
        request stopped before llama-server said which slot it used is taken to
        have used the conversation's own."""
        key = _conversation_id(conversation)
        if not isinstance(slot, int) or isinstance(slot, bool) or slot < 0:
            if how != KEPT:
                with self._lock:
                    self._kept.pop(key, None)
            return
        with self._lock:
            self._turn += 1
            self._touched[slot] = self._turn
            if how == KEPT and key:
                self._kept[key] = (slot, self._turn)

    def clean_slot(self, conversation):
        """``(slot, turn)``: the slot holding ``conversation`` as it stands, untouched
        since -- or None when this process has not seen it there, or something has
        been in that slot since."""
        with self._lock:
            found = self._kept.get(_conversation_id(conversation))
            if found is None:
                return None
            slot, turn = found
            return found if self._touched.get(slot) == turn else None

    def kept_turn(self, conversation) -> int | None:
        """The turn of ``conversation``'s last request that left it as it stands."""
        with self._lock:
            found = self._kept.get(_conversation_id(conversation))
            return found[1] if found is not None else None

    def restored_to(self, conversation, slot: int, turn: int) -> None:
        """``slot`` holds ``conversation`` again as it stood at ``turn``: a backup
        given back after a re-roll."""
        with self._lock:
            self._touched[int(slot)] = int(turn)
            self._kept[_conversation_id(conversation)] = (int(slot), int(turn))

    def file_name(self, conversation) -> str:
        return f"{_conversation_id(conversation)}-{self.identity}{SUFFIX}"

    # -- restore ---------------------------------------------------------- #

    def saved(self, conversation) -> bool:
        """Whether :meth:`restore` would read a saved cache of ``conversation`` back: one
        this process has not answered yet, with a file."""
        with self._lock:
            if _conversation_id(conversation) in self._seen:
                return False
        return (self.folder / self.file_name(conversation)).is_file()

    def restore(self, conversation, body: dict | None = None) -> int | None:
        """Read this conversation's saved cache into an unused slot, and name it.

        None when there is nothing to do or it could not be done: the
        conversation has been answered by this process already, there is no
        file for it, every slot has been used, llama-server refused the file,
        or -- on a server that checks -- the request ``body`` does not extend
        the saved prompt token for token. A refusal of the file itself removes
        it, so a start that cannot use it does not pay for trying again; the
        reply's own save replaces it.
        """
        key = _conversation_id(conversation)
        with self._lock:
            if key in self._seen:
                return None
            self._seen.add(key)
        name = self.file_name(conversation)
        path = self.folder / name
        if not path.is_file():
            return None
        if self.check and not self._extends(path, body):
            return None
        try:
            slot = self._unused_slot()
        except Exception as exc:
            logger.info("Model Chain: could not ask llama-server for a free slot to restore "
                        "this conversation's saved prompt cache into (%s); the prompt is read "
                        "in full", _reason(exc))
            return None
        if slot is None:
            logger.info("Model Chain: every llama-server slot has been used since it started, "
                        "so this conversation's saved prompt cache was not restored; the "
                        "prompt is read in full")
            return None
        began = time.monotonic()
        try:
            answer = self._post(f"/slots/{slot}?action=restore", {"filename": name},
                                RESTORE_TIMEOUT)
        except Refused as refused:
            logger.info("Model Chain: llama-server would not restore this conversation's "
                        "saved prompt cache (%s); the prompt is read in full", refused)
            if refused.permanent:
                _remove_file(path)
            return None
        except Exception as exc:
            logger.info("Model Chain: could not restore this conversation's saved prompt "
                        "cache (%s); the prompt is read in full", _reason(exc))
            return None
        with self._lock:
            self._restored.add(slot)
        # The slot holds the conversation as it was saved, which is as it stands.
        self.note(conversation, slot, KEPT)
        _touch(path)
        tokens = _number(answer, "n_restored")
        read = _number(answer, "n_read")
        logger.info("Model Chain: restored this conversation's saved prompt cache — %s tokens, "
                    "%.0f MB in %.1fs; the reply reads only what is new since it was saved",
                    f"{tokens:,}", read / _MB, time.monotonic() - began)
        return slot

    def _extends(self, path: Path, body: dict | None) -> bool:
        """Whether ``body``'s prompt starts with every token of the saved one.

        The saved tokens are the file's own; the new ones are llama-server's
        rendering of the request and its tokenizing of that, with the special
        tokens added as a chat request adds them. A picture on either side is a
        no: its tokens are not text, and a restore that might not be exact is
        not made.
        """
        saved = saved_tokens(path)
        if not saved:
            logger.info("Model Chain: this conversation's saved prompt cache could not be "
                        "checked against the new prompt, so it was not read back; the prompt "
                        "is read in full")
            return False
        if not isinstance(body, dict) or _has_pictures(body):
            return False
        try:
            rendered = self._post("/apply-template", body, SLOTS_TIMEOUT)
            prompt = rendered.get("prompt") if isinstance(rendered, dict) else None
            if not isinstance(prompt, str):
                return False
            answer = self._post("/tokenize", {"content": prompt, "add_special": True,
                                              "parse_special": True}, SLOTS_TIMEOUT)
            tokens = answer.get("tokens") if isinstance(answer, dict) else None
        except Exception as exc:
            logger.info("Model Chain: could not check this conversation's saved prompt cache "
                        "against the new prompt (%s); the prompt is read in full", _reason(exc))
            return False
        if not isinstance(tokens, list):
            return False
        if len(tokens) > len(saved) and tokens[:len(saved)] == saved:
            return True
        shared = _common(tokens, saved)
        logger.info("Model Chain: this prompt parts from the saved one at token %s of %s, "
                    "before its end, so the saved prompt cache was not read back — with "
                    "a sliding window a resume there would not be exact; the prompt is "
                    "read in full", f"{shared:,}", f"{len(saved):,}")
        return False

    def _unused_slot(self) -> int | None:
        """A slot that is idle and has never run a task, and was not restored into.

        ``id_task`` appears in a slot's entry once it has run one. A slot that
        has is holding somebody's cache -- another role's, or this
        conversation's own -- and reading a file over it would trade one cached
        prompt for another.
        """
        answer = self._get("/slots", SLOTS_TIMEOUT)
        entries = answer if isinstance(answer, list) else []
        with self._lock:
            taken = set(self._restored)
        for entry in sorted((item for item in entries if isinstance(item, dict)),
                            key=lambda item: item.get("id", 0)):
            slot = entry.get("id")
            if not isinstance(slot, int) or slot in taken:
                continue
            if entry.get("is_processing") or "id_task" in entry:
                continue
            return slot
        return None

    # -- save ------------------------------------------------------------- #

    def save_later(self, conversation, slot: int) -> None:
        """Save ``slot`` for ``conversation`` on a thread of its own, once it has
        settled.

        After the reply rather than inside it: the words have all arrived, and
        a save is llama-server writing a file, which nothing on screen should
        wait for. It waits :data:`SAVE_SETTLE_SECONDS` first, and is not made when
        a request has used the slot since -- whatever used it saves it as it is
        then -- or when a later save of the conversation is waiting.
        """
        key = _conversation_id(conversation)
        with self._lock:
            self._seen.add(key)
            turn = self._touched.get(slot)
            self._waiting[key] = (slot, turn, conversation)
        worker = threading.Thread(target=self._save_when_settled,
                                  args=(conversation, key, slot, turn),
                                  name="model-chain-save-prompt-cache", daemon=True)
        worker.start()

    def _save_when_settled(self, conversation, key: str, slot: int, turn) -> None:
        time.sleep(max(float(SAVE_SETTLE_SECONDS), 0.0))
        if self._take_waiting(key, slot, turn):
            self._save_quietly(conversation, slot)

    def _take_waiting(self, key: str, slot: int, turn) -> bool:
        """Whether the save waiting for ``key`` at ``(slot, turn)`` is to be made now:
        taken off the waiting saves when it is still that one, and made only when
        nothing has used the slot since."""
        with self._lock:
            waiting = self._waiting.get(key)
            if waiting is None or waiting[:2] != (slot, turn):
                return False
            del self._waiting[key]
            if self._touched.get(slot) != turn:
                logger.debug("Model Chain: a reply's prompt cache was not saved: its slot "
                             "was used again first, and what used it saves it")
                return False
            return True

    def take_waiting(self, conversation, slot: int, turn: int) -> bool:
        """The save waiting for ``conversation`` at ``(slot, turn)`` taken off the waiting
        saves, True when there was one: the caller makes it at once
        (:mod:`mc_llm_reroll_backup`, which keeps the file as its backup)."""
        key = _conversation_id(conversation)
        with self._lock:
            waiting = self._waiting.get(key)
            if waiting is None or waiting[:2] != (slot, turn):
                return False
            del self._waiting[key]
            return True

    def saved_file(self, conversation, slot: int, turn: int) -> Path | None:
        """This conversation's saved file when it holds ``slot`` as it stood at ``turn``
        -- saved by this process at that turn and still on the drive -- or None."""
        key = _conversation_id(conversation)
        with self._lock:
            if self._saved.get(key) != (int(slot), int(turn)):
                return None
        path = self.folder / self.file_name(conversation)
        return path if path.is_file() else None

    def drop_waiting(self) -> int:
        """Forget every save still waiting to settle, and say how many: the server
        stopped answering and is being ended (:meth:`mc_llm_runtime.Runtime.end_stuck`),
        so nothing is sent to it -- nor to whatever starts next on its port."""
        with self._lock:
            dropped = len(self._waiting)
            self._waiting.clear()
        return dropped

    def save_waiting(self) -> int:
        """Make every save still waiting to settle, now: the server is about to
        stop, and a save not made is a conversation read again in full at its next
        message. Never raises; how many were made."""
        with self._lock:
            waiting = list(self._waiting.items())
        made = 0
        for key, (slot, turn, conversation) in waiting:
            if self._take_waiting(key, slot, turn):
                try:
                    made += bool(self.save(conversation, slot))
                except Exception:
                    logger.debug("Model Chain: saving a prompt cache failed", exc_info=True)
        return made

    def _save_quietly(self, conversation, slot: int) -> None:
        try:
            self.save(conversation, slot)
        except Exception:
            logger.debug("Model Chain: saving a prompt cache failed", exc_info=True)

    def save(self, conversation, slot: int) -> bool:
        """Write ``slot`` to this conversation's file, if its drive has the room.

        The write is made only when it leaves :data:`FREE_LEFT_BYTES` free on
        that drive, counting as room this conversation's previous file
        (llama-server truncates the file it writes into) and the caches the
        budget would remove once it is written -- which are then removed before
        it, not after, so a drive never holds one conversation's million-token
        cache and the next one's at once. A save that does not fit removes
        nothing.
        """
        name = self.file_name(conversation)
        key = _conversation_id(conversation)
        with self._saving:
            if not active():
                if enabled():
                    _recheck("save")
                return False
            try:
                expected = self._expected(slot, strict=True)
            except NotAnswering:
                logger.info("Model Chain: this conversation's prompt cache was not saved: "
                            "llama-server did not answer in %.0f s, so nothing was asked of "
                            "it", SLOTS_TIMEOUT)
                return False
            with self._lock:
                turn = self._touched.get(slot)
            budget = budget_bytes()
            reserved = _held_by_rerolls()
            doomed = (beyond_budget(self.folder, keep=name, budget=budget, incoming=expected,
                                    reserved=reserved)
                      if expected else [])
            if not self._room_for(name, expected, freed=sum(size for _path, size in doomed)):
                _recheck("save")
                return False
            _remove(doomed, budget)
            began = time.monotonic()
            try:
                answer = self._post(f"/slots/{slot}?action=save", {"filename": name},
                                    SAVE_TIMEOUT)
            except Exception as exc:
                logger.info("Model Chain: could not save this conversation's prompt cache "
                            "(%s)", _reason(exc))
                _recheck("save")
                return False
            tokens = _number(answer, "n_saved")
            written = _number(answer, "n_written")
            with self._lock:
                if turn is not None and self._touched.get(slot) == turn:
                    self._saved[key] = (int(slot), int(turn))
                else:
                    self._saved.pop(key, None)
            logger.info("Model Chain: saved this conversation's prompt cache — %s tokens, "
                        "%.0f MB in %.1fs", f"{tokens:,}", written / _MB,
                        time.monotonic() - began)
            prune(self.folder, keep=name, reserved=_held_by_rerolls())
            return True

    def _expected(self, slot: int, strict: bool = False) -> int:
        """What saving ``slot`` is expected to write, or 0 when it cannot be told.

        Its token count is llama-server's own (``n_prompt_tokens`` in ``/slots``,
        b13007); a build that does not say is taken at the slot's whole context,
        the most it can hold. ``strict``: a server that does not answer in
        :data:`SLOTS_TIMEOUT` raises :class:`NotAnswering` -- a save sent to it would
        only wait two minutes more on a work loop that is not turning (2026-12-18).
        """
        try:
            answer = self._get("/slots", SLOTS_TIMEOUT)
        except Exception as exc:
            if strict and _timed_out(exc):
                raise NotAnswering(_reason(exc)) from exc
            logger.debug("Model Chain: could not ask llama-server how long a slot is",
                         exc_info=True)
            return 0
        for entry in answer if isinstance(answer, list) else []:
            if not isinstance(entry, dict) or entry.get("id") != slot:
                continue
            tokens = entry.get("n_prompt_tokens", entry.get("n_ctx"))
            if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
                return expected_bytes(tokens, self.per_token, self.fixed)
        return 0

    def _room_for(self, name: str, expected: int, freed: int = 0) -> bool:
        """Whether writing ``expected`` bytes as ``name`` leaves the drive its room,
        once ``freed`` bytes of other caches are gone."""
        try:
            free = free_bytes(self.folder)
        except DriveStalled:
            logger.info("Model Chain: this conversation's prompt cache was not saved: the "
                        "drive it is kept on did not say how much room it has in %.0f s",
                        DRIVE_TIMEOUT)
            return False
        if free is None:
            return True
        try:
            replaced = (self.folder / name).stat().st_size
        except OSError:
            replaced = 0
        if free + replaced + int(freed) - int(expected) >= FREE_LEFT_BYTES:
            return True
        logger.info("Model Chain: this conversation's prompt cache was not saved: it takes "
                    "about %.1f GB and the drive it is kept on has %.1f GB free, and a save "
                    "leaves %.0f GB there. Its next start reads the conversation in full",
                    expected / _GB, free / _GB, FREE_LEFT_BYTES / _GB)
        return False

    # -- the wire --------------------------------------------------------- #

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"}

    def _get(self, path: str, timeout: float):
        import httpx

        with httpx.Client(timeout=httpx.Timeout(timeout, connect=5),
                          headers=self._headers()) as client:
            response = client.get(f"{self.base_url}{path}")
            return _answer(response)

    def _post(self, path: str, body: dict, timeout: float):
        import httpx

        with httpx.Client(timeout=httpx.Timeout(timeout, connect=5),
                          headers=self._headers()) as client:
            response = client.post(f"{self.base_url}{path}", json=body)
            return _answer(response)


def saved_tokens(path: Path) -> list[int] | None:
    """The token list a slot file was saved with, or None.

    llama.cpp's sequence file: ``ggsq``, version 2 or 4 (:data:`SEQUENCE_VERSIONS`),
    a token count and that many 32-bit tokens, then the state. The server packs
    its own structure into those tokens -- a null marker, its version (1), the
    text tokens, the positions of any pictures and the pictures themselves --
    and a file with pictures in it is None here, as is any layout this does not
    recognise.
    """
    try:
        with open(path, "rb") as handle:
            head = handle.read(12)
            if len(head) != 12:
                return None
            magic, version, count = struct.unpack("<III", head)
            if magic != SEQUENCE_MAGIC or version not in SEQUENCE_VERSIONS or count == 0:
                return None
            raw = handle.read(4 * count)
    except OSError:
        return None
    if len(raw) != 4 * count:
        return None
    packed = list(struct.unpack(f"<{count}i", raw))
    if packed[0] != NULL_TOKEN:
        return packed
    if count < 4 or packed[1] != PACKED_VERSION:
        return None
    length = packed[2]
    if length < 0 or 3 + length >= count:
        return None
    tokens = packed[3:3 + length]
    pictures = packed[3 + length]
    if pictures != 0 or NULL_TOKEN in tokens:
        return None
    return tokens


def _has_pictures(body: dict) -> bool:
    for message in body.get("messages") or ():
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, (list, tuple)) and any(
                isinstance(part, dict) and part.get("type") != "text" for part in content):
            return True
    return False


def _common(first: list, second: list) -> int:
    count = 0
    for one, other in zip(first, second):
        if one != other:
            break
        count += 1
    return count


def _answer(response):
    """The JSON of a slot action's answer, or :class:`Refused` with its message."""
    status = int(getattr(response, "status_code", 0) or 0)
    try:
        body = response.json()
    except Exception:
        body = None
    if status >= 400 or status == 0:
        message = ""
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                message = str(error.get("message") or "")
            elif isinstance(error, str):
                message = error
        raise Refused(message or f"HTTP {status}", status)
    return body


def _number(answer, key: str) -> int:
    try:
        return max(int((answer or {}).get(key) or 0), 0)
    except (TypeError, ValueError, AttributeError):
        return 0


def _reason(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or type(exc).__name__


def _timed_out(exc: BaseException) -> bool:
    """Whether ``exc`` is a request that got no answer in its time (httpx's timeouts,
    or the standard library's), rather than one refused or failed."""
    if isinstance(exc, TimeoutError):
        return True
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & {"TimeoutException", "ReadTimeout", "WriteTimeout", "PoolTimeout",
                         "ConnectTimeout", "timeout"})


def _touch(path: Path) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


def _remove_file(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        logger.debug("Model Chain: could not remove a saved prompt cache", exc_info=True)


# --------------------------------------------------------------------------- #
# The folder
# --------------------------------------------------------------------------- #


def _held_by_rerolls() -> int:
    """What re-rolls' backups take of the same space (:mod:`mc_llm_reroll_backup`)."""
    try:
        import mc_llm_reroll_backup

        return int(mc_llm_reroll_backup.held_bytes())
    except Exception:
        return 0


def prune(folder: Path, keep: str = "", budget: int | None = None,
          incoming: int = 0, reserved: int = 0) -> int:
    """Remove the least recently used saved caches beyond the disk budget.

    ``keep`` is the file just written, and it stays whatever it weighs: the
    budget is for the ones that came before it. Everything else is kept newest
    first while the total stays within the budget. A restore counts as a use
    (it touches the file), so the conversations in use are the ones kept.
    ``incoming`` is for a prune *before* ``keep`` is written: what it is
    expected to weigh, so that the ones that will not fit beside it are gone
    before the write needs their room. ``reserved`` is what re-rolls' backups
    take of the same space, which the saved caches make room for.
    """
    budget = budget_bytes() if budget is None else int(budget)
    return _remove(beyond_budget(folder, keep, budget, incoming, reserved), budget)


def beyond_budget(folder: Path, keep: str = "", budget: int | None = None,
                  incoming: int = 0, reserved: int = 0) -> list[tuple[Path, int]]:
    """``(path, size)`` of every saved cache :func:`prune` would remove."""
    budget = budget_bytes() if budget is None else int(budget)
    budget = max(budget - max(int(reserved or 0), 0), 0)
    incoming = max(int(incoming or 0), 0)
    found = []
    try:
        candidates = list(Path(folder).glob(f"*{SUFFIX}"))
    except OSError:
        return []
    for path in candidates:
        try:
            stat = path.stat()
        except OSError:
            continue
        size = max(stat.st_size, incoming) if path.name == keep else stat.st_size
        found.append((path.name == keep, stat.st_mtime, size, path))
    if keep and incoming and not any(kept for kept, *_rest in found):
        found.append((True, float("inf"), incoming, None))
    found.sort(key=lambda item: (item[0], item[1]), reverse=True)
    total, doomed = 0, []
    for index, (_kept, _mtime, size, path) in enumerate(found):
        if index == 0 or total + size <= budget:
            total += size
            continue
        doomed.append((path, size))
    return doomed


def _remove(doomed: list[tuple[Path, int]], budget: int) -> int:
    removed = 0
    for path, _size in doomed:
        try:
            path.unlink()
            removed += 1
        except OSError:
            logger.debug("Model Chain: could not remove a saved prompt cache", exc_info=True)
    if removed:
        logger.info("Model Chain: removed %d saved prompt cache%s, the least recently used, "
                    "to stay within %.1f GB", removed, "" if removed == 1 else "s",
                    budget / _GB)
    return removed


def usage() -> tuple[int, int]:
    """``(files, bytes)`` of saved caches on disk, for a status line."""
    folder = directory()
    if folder is None:
        return 0, 0
    try:
        return _within(DRIVE_CHECK_SECONDS, _count, folder)
    except DriveStalled:
        logger.debug("Model Chain: the RAM disk did not list its conversation caches in time")
        return 0, 0


def _count(folder: Path) -> tuple[int, int]:
    count, size = 0, 0
    try:
        for path in folder.glob(f"*{SUFFIX}"):
            try:
                size += path.stat().st_size
                count += 1
            except OSError:
                continue
    except OSError:
        pass
    return count, size


# --------------------------------------------------------------------------- #
# The client that saves
# --------------------------------------------------------------------------- #


def slot_fields(pinned: int | None) -> dict:
    """What a conversation reply adds to its request body, and nothing else.

    ``verbose`` makes llama-server put its own view of the request beside the
    OpenAI-shaped answer, and ``response_fields`` cuts that view down to the
    slot number -- without it the view carries the whole prompt back.
    ``id_slot`` is sent only for the reply that follows a restore, to the slot
    the file was read into.
    """
    fields = {"verbose": True, "response_fields": ["id_slot"]}
    if pinned is not None:
        fields["id_slot"] = int(pinned)
    return fields


def watching(lines, found: dict):
    """``lines``, unchanged, noting the slot any of them names into ``found``."""
    for line in lines:
        if "__verbose" in line:
            text = line.strip()
            if text.startswith("data:"):
                try:
                    payload = json.loads(text[5:].strip())
                except ValueError:
                    payload = None
                verbose = payload.get("__verbose") if isinstance(payload, dict) else None
                slot = verbose.get("id_slot") if isinstance(verbose, dict) else None
                if isinstance(slot, int) and not isinstance(slot, bool) and slot >= 0:
                    found["slot"] = slot
        yield line


_client_class = None
_client_class_lock = threading.Lock()


def client(base_url: str, api_key: str, sampling, server: Server, request_fields=None):
    """A :class:`LlamaClient` that can also save and restore a conversation.

    Defined on first use rather than at import, because nothing in this
    extension imports the vendored package before the language model is
    actually wanted (a failure in the LLM half must not reach a WebUI that
    never opens it).
    """
    global _client_class
    with _client_class_lock:
        if _client_class is None:
            _client_class = _define_client()
    return _client_class(base_url, api_key, sampling, server, request_fields)


def _define_client():
    import httpx
    from prompt_master.inference.llama_client import (LlamaClient, assistant_parts,
                                                      finishing, request_bias,
                                                      request_sampling)
    from prompt_master.inference.local_only import check_messages
    from prompt_master.inference.sse import assistant_chunks

    class SavingClient(LlamaClient):
        """The vendored client, plus one method a conversation reply calls.

        ``stream_chat`` is inherited untouched and is what every other caller
        still uses. :meth:`stream_conversation` builds the same request body --
        :func:`request_body` is checked against the vendored one by a test, so
        the two cannot drift apart unnoticed -- with :func:`slot_fields` added.
        """

        def __init__(self, base_url, api_key, sampling, server: Server, request_fields=None):
            super().__init__(base_url, api_key, sampling, request_fields)
            self.saved_caches = server

        def request_body(self, messages, max_tokens, seed, temperature, top_p,
                         sampling=None, logit_bias=None, fields=None) -> dict:
            payload = {"model": "prompt-master", "messages": messages,
                       "temperature": temperature, "top_p": top_p,
                       "max_tokens": max_tokens, "seed": seed, "stream": True,
                       "reasoning_effort": "none",
                       "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
            # What this model says about thinking, and the echo of a
            # continued reply's opening, as the vendored client lays them.
            payload.update(self.request_fields)
            payload.update(self.sampling)
            # The thread's own choices after the profile's, as the vendored
            # client puts them (mc_llm_generation).
            payload.update(request_sampling(sampling))
            # The thread's injected words (mc_llm_injection), as the vendored
            # client puts them.
            payload.update(request_bias(logit_bias))
            # The thread's own thinking fields (mc_llm_thinking), last, as the
            # vendored client lays them.
            payload.update(fields or {})
            return payload

        def stream_conversation(self, conversation, messages, max_tokens, seed, on_text,
                                cancel=None, temperature=0.85, top_p=0.95,
                                save: bool = True, sampling=None, logit_bias=None,
                                fields=None, on_reasoning=None, on_progress=None,
                                on_finish=None, cache: str = KEPT) -> str:
            """``save`` false: restore as usual, but keep no file of this reply's
            slot -- a reply started from the thread's emotion, whose cache holds a
            line no later prompt has (:mod:`mc_llm_cache_update` saves after it).
            ``sampling``: the thread's own sampler fields (:mod:`mc_llm_generation`);
            ``logit_bias``: its injected words (:mod:`mc_llm_injection`);
            ``fields``: its thinking (:mod:`mc_llm_thinking`), whose reasoning
            goes to ``on_reasoning`` and never into the answer;
            ``on_progress``: told how far the prompt has been read
            (:mod:`mc_llm_reading`), the request asking for it then;
            ``on_finish``: told why the reply ended (``finish_reason``), as the
            vendored client tells it.
            ``cache``: what the request leaves in its slot (:meth:`Server.note`) --
            :data:`ASIDE` for a re-roll, which is sent to the slot that holds the
            conversation once its state is held in RAM (mc_llm_reroll_backup)."""
            server = self.saved_caches
            if not conversation or server is None or not active():
                extra = {"sampling": sampling} if sampling else {}
                if logit_bias:
                    extra["logit_bias"] = logit_bias
                if fields:
                    extra["fields"] = fields
                if on_reasoning is not None:
                    extra["on_reasoning"] = on_reasoning
                if on_progress is not None:
                    extra["on_progress"] = on_progress
                if on_finish is not None:
                    extra["on_finish"] = on_finish
                return self.stream_chat(messages, max_tokens, seed, on_text, cancel,
                                        temperature=temperature, top_p=top_p, **extra)
            check_messages(messages)
            payload = self.request_body(messages, max_tokens, seed, temperature, top_p,
                                        sampling, logit_bias, fields)
            # Said while it is read back, which can be most of a minute for a long one.
            if on_progress is not None and server.saved(conversation):
                on_progress({"restoring": True})
            pinned = server.restore(conversation, dict(payload))
            if cache == ASIDE:
                # The conversation's own slot, its state held in RAM first, so it can
                # be given back after the re-roll rather than read again.
                import mc_llm_reroll_backup

                held = mc_llm_reroll_backup.keep(server, conversation)
                if held is not None:
                    pinned = held
            payload.update(slot_fields(pinned))
            if on_progress is not None:
                import mc_llm_reading

                payload.update(mc_llm_reading.FIELDS)
            found: dict = {}
            pieces = []
            finished = False
            try:
                text = self._streamed_to(payload, found, pieces, on_text, cancel,
                                         on_reasoning, on_progress, on_finish)
                finished = text is None
            finally:
                # Whatever came of it, the slot it used was used: a reply cut short
                # holds part of a reply, which nothing after it can use whole.
                how = cache if finished or cache != KEPT else STIRRED
                server.note(conversation, found.get("slot", pinned), how)
            if not finished:
                return text
            slot = found.get("slot", pinned)
            if slot is not None and save:
                server.save_later(conversation, slot)
            return "".join(pieces)

        def _streamed_to(self, payload, found, pieces, on_text, cancel, on_reasoning,
                         on_progress, on_finish):
            """Stream ``payload``'s reply into ``pieces``: None when it ran to its end,
            the words so far when it was stopped."""
            with httpx.Client(timeout=httpx.Timeout(600, connect=10),
                              headers={"Authorization": f"Bearer {self.api_key}"}) as http:
                with http.stream("POST", f"{self.base_url}/v1/chat/completions",
                                 json=payload) as response:
                    response.raise_for_status()
                    lines = watching(response.iter_lines(), found)
                    if on_finish is not None:
                        lines = finishing(lines, on_finish)
                    parts = (assistant_parts(lines, progress=on_progress is not None)
                             if on_reasoning is not None or on_progress is not None
                             else (("content", chunk) for chunk in assistant_chunks(lines)))
                    for part, chunk in parts:
                        if cancel and cancel.is_set():
                            return "".join(pieces)
                        if part == "progress":
                            on_progress(chunk)
                            continue
                        if part == "reasoning":
                            if on_reasoning is not None:
                                on_reasoning(chunk)
                            continue
                        pieces.append(chunk)
                        on_text(chunk)
            if cancel is not None and cancel.is_set():
                return "".join(pieces)
            return None

    return SavingClient


__all__ = ["ASIDE", "DEFAULT_BUDGET_GB", "FREE_LEFT_BYTES", "KEPT", "STIRRED", "MODELS_DIRNAME", "OPT_BUDGET_GB",
           "OPT_SAVE", "SLOT_SAVE_FLAG", "DRIVE_TIMEOUT", "DriveStalled", "NotAnswering",
           "Refused", "Server", "active", "beyond_budget",
           "OPT_FOLDER", "RETIRED_SAVE", "budget_bytes", "client", "directory", "drive_kind",
           "enabled", "expected_bytes", "folder_refusal", "folder_setting", "forget_kinds",
           "ssd_places", "why_not",
           "free_bytes", "identity", "launch_flags", "prune", "resumable", "saved_tokens",
           "slot_fields", "started", "sweep", "usage", "watching", "windowed"]
