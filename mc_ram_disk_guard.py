"""The RAM disk emptied of this extension's conversation caches when Forge ends,
however it ends.

2026-12-18, from the user: "Can we ensure that we empty our memory from RAM disk when
[Forge is] restarted or killed? I don't want it to be held if we have to do a restart
for any reason." A conversation cache on the RAM disk is memory: kept after Forge has
gone, it is memory nobody will read, held until the computer restarts.

A process that is killed runs nothing of its own on the way out, so the emptying is
done by another: a small Python process, started the first time a llama-server is
given a RAM disk folder (:func:`watch`), that waits for Forge's process to end -- an
exit, Ctrl+C, a closed window or a kill -- and then removes this extension's files
from that folder and ends itself. It is the only thing it does. It removes only files
directly in that folder whose names end in the suffixes it was given (the saved caches'
``.slot`` and the re-roll backups' ``.reroll``), and only those last written before
Forge ended, so a file a later start has written is never touched. It reads and writes
nothing else and logs nothing.

It runs with ``-I``, so nothing but Python's own library is imported: this file is
the whole of it, and it imports nothing of the extension's.

Windows: it waits on Forge's process handle; it is started with no console window, in
a process group of its own and, where Windows allows, outside any job Forge is in, so
that whatever ends Forge does not end it too. Linux: it is started in a session of
its own and looks once a second whether Forge is still its parent.

A guard that could not start, or was ended with Forge, leaves the files to the next
start, which empties the folder before anything is loaded
(``mc_llm_slot_cache.empty_ram_disk``).
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import threading
import time

logger = logging.getLogger("model_chain")

LATER_SECONDS = 10.0
"""A file last written this long after Forge ended is a later start's, and stays."""

EMPTY_SECONDS = 30.0
"""How long the guard keeps trying to remove a file something still holds open (a
llama-server that Windows is ending with Forge)."""

SYNCHRONIZE = 0x00100000
INFINITE = 0xFFFFFFFF
ERROR_INVALID_PARAMETER = 87
"""``OpenProcess``'s answer for a process id that names no process: it has ended."""

CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
CREATE_BREAKAWAY_FROM_JOB = 0x01000000

_guards: dict = {}
_lock = threading.Lock()
_said = False


# --------------------------------------------------------------------------- #
# In Forge
# --------------------------------------------------------------------------- #


def watch(folder, suffixes) -> bool:
    """Have ``folder`` emptied of files ending in ``suffixes`` once this process has
    ended. One guard a folder, started once; answers whether one is watching. Never
    raises: a guard that cannot start leaves the folder to the next start."""
    global _said
    suffixes = tuple(str(suffix) for suffix in suffixes if str(suffix))
    if not suffixes:
        return False
    key = os.path.normcase(os.path.abspath(str(folder)))
    with _lock:
        found = _guards.get(key)
        if found is not None and found.poll() is None:
            return True
        try:
            child = _spawn(str(folder), suffixes)
        except Exception:
            logger.debug("Model Chain: the RAM disk's guard could not be started; the next "
                         "start empties it instead", exc_info=True)
            return False
        _guards[key] = child
        first, _said = not _said, True
    if first:
        logger.info("Model Chain: the RAM disk is emptied of the conversation caches when "
                    "Forge ends, however it ends")
    return True


def guarding() -> int:
    """How many guards are watching now."""
    with _lock:
        return sum(1 for child in _guards.values() if child.poll() is None)


def _command(folder: str, suffixes) -> list[str]:
    command = [sys.executable, "-I", "-S", os.path.abspath(__file__),
               "--parent", str(os.getpid()), "--folder", folder]
    for suffix in suffixes:
        command += ["--suffix", suffix]
    return command


def _options(windows: bool, breakaway: bool = True) -> dict:
    """How the guard is started: on its own, so that nothing that ends Forge ends it."""
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
               "stderr": subprocess.DEVNULL, "close_fds": True}
    if windows:
        flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        if breakaway:
            flags |= CREATE_BREAKAWAY_FROM_JOB
        options["creationflags"] = flags
    else:
        options["start_new_session"] = True
    return options


def _spawn(folder: str, suffixes):
    command = _command(folder, suffixes)
    if os.name != "nt":
        return subprocess.Popen(command, **_options(False))
    try:
        return subprocess.Popen(command, **_options(True))
    except OSError:
        # A job Forge was started in that does not allow leaving it: the guard
        # then ends with Forge, and the next start empties the folder instead.
        return subprocess.Popen(command, **_options(True, breakaway=False))


# --------------------------------------------------------------------------- #
# The guard itself
# --------------------------------------------------------------------------- #


def _kernel():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    return kernel, ctypes.get_last_error


def wait_for(parent: int, windows: bool | None = None, poll: float = 1.0) -> float | None:
    """Wait until ``parent`` has ended; the time it was seen to, or None when it cannot
    be watched (then nothing is removed: the folder is left to the next start)."""
    if windows is None:
        windows = os.name == "nt"
    if windows:
        kernel, last_error = _kernel()
        handle = kernel.OpenProcess(SYNCHRONIZE, False, int(parent))
        if not handle:
            return time.time() if last_error() == ERROR_INVALID_PARAMETER else None
        kernel.WaitForSingleObject(handle, INFINITE)
        return time.time()
    while os.getppid() == int(parent):
        time.sleep(poll)
    return time.time()


def empty(folder: str, suffixes, ended: float, seconds: float = EMPTY_SECONDS,
          pause: float = 0.5) -> int:
    """Remove the files directly in ``folder`` whose names end in ``suffixes`` and
    that were last written before ``ended`` (and :data:`LATER_SECONDS`); how many.
    A file something still holds open is tried again for ``seconds``."""
    suffixes = tuple(suffixes)
    removed = 0
    deadline = time.monotonic() + max(float(seconds), 0.0)
    while True:
        held = 0
        try:
            entries = list(os.scandir(folder))
        except OSError:
            return removed
        for entry in entries:
            if not entry.name.endswith(suffixes):
                continue
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                if entry.stat(follow_symlinks=False).st_mtime > ended + LATER_SECONDS:
                    continue
                os.unlink(entry.path)
                removed += 1
            except FileNotFoundError:
                continue
            except OSError:
                held += 1
        if not held or time.monotonic() >= deadline:
            return removed
        time.sleep(pause)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Empty the RAM disk folder of the conversation caches once Forge has ended.")
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--suffix", action="append", default=[])
    found = parser.parse_args(argv)
    if not found.suffix:
        return 2
    ended = wait_for(found.parent)
    if ended is None:
        return 0
    empty(found.folder, found.suffix, ended)
    return 0


if __name__ == "__main__":
    sys.exit(main())
