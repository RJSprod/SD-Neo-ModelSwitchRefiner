"""A re-roll's backup: the conversation's cache kept on the RAM disk while a re-roll
uses its slot, and put back after it.

2026-12-17: "I'm starting to think that reroll takes too long. especially when I
have image data in the cache that's being re-rolled ... like a backup cache, such
that whenever there is a re-roll, that it can return back to the original cache
really quickly without having to rebuild it"; and, of how: "I'm okay with reroll
pushing a save of the cache to my system RAM, and it should not compete with any
other of my cached LLM RAM. It's a whole new container per se."

**Why a re-roll was slow.** A re-rolled prompt (``mc_plus_jobs._reroll``) is the
thread as it was up to the call -- the same front as the conversation, so
llama-server writes it into the conversation's own slot, keeps the front and
drops everything after the call. Afterwards the conversation was read again in the
background from that point (``mc_llm_cache_update.RESTORE``): every message after
the call, every picture in them encoded again, and on a model that can only go
back to a checkpoint (Qwen4, a hybrid) more than that. llama-server's own prompt
cache in RAM (``--cache-ram``, :mod:`mc_llm_prompt_ram`) never helps: it keeps a
slot's state only when a request would lose most of it, and a re-roll shares the
front.

**What this does instead.** Before the re-roll, the slot that holds the
conversation as it stands is saved -- llama-server's own slot save, the one a
saved prompt cache is made with (:mod:`mc_llm_slot_cache`) -- as a file on the RAM
disk; the re-roll is sent to that slot; after it, llama-server restores the slot
from that file, which is a copy, not a reading: seconds where reading the
conversation again was most of a minute. The file is named apart from the saved
prompt caches (``.reroll``) and removed when the backup goes.

**Only on the RAM disk.** 2026-12-17: "I don't want this to touch my SSD." The
first build kept the bytes in this process and wrote a file for the moment of
each hand-over into whatever folder the saved caches used, which was the SSD.
llama-server takes and gives a slot only as a file in the folder it was started
with, and since then it is started with one only when that folder is on a RAM
disk (:func:`mc_llm_slot_cache.directory`). So the file stays there, beside the
saved caches, and counts against the same space the user gave them
(:data:`mc_llm_slot_cache.OPT_BUDGET_GB`): the conversation used least recently
goes first when a new one needs the room, and a backup always leaves the RAM disk
:data:`mc_llm_slot_cache.FREE_LEFT_BYTES`. With no RAM disk folder there is no
backup, and a re-roll is what it was before.

**One backup for many re-rolls.** A backup stays good for as long as nothing of
the conversation has been read or written since it was saved -- the server
counts every request that touches a slot (``Server.note``) -- so a Count of three
re-rolls, or Re-roll prompt pressed again, saves once and puts back after each.
A message, a reply or a cache update in between makes it stale, and the next
re-roll saves afresh.

**One write at a time, and never the same bytes twice.** 2026-12-18, from the user's
logs: a re-roll pass that had waited for the cache update started the moment it ended,
and its backup and the cache update's own save -- the same two gigabytes of the same
slot -- were asked of llama-server within a fraction of a second. The server never
answered again, and the re-roll held the card until it was stopped by hand. So a save
the conversation's last request left waiting is made at once and its file is the
backup (:meth:`mc_llm_slot_cache.Server.take_waiting`, ``saved_file``); a save already
being made is waited for and used the same way; a backup that has to be written is
written under the same lock as every save; and a server that does not answer the
question of how long the slot is, or a drive that does not say how much room it has,
gets nothing written to it -- the re-roll goes on without a backup and the
conversation is read again after it, as before.

**Nothing is ever wrong because of it.** llama-server keeps a slot's tokens with
its state, and resumes a prompt only as far as its tokens match; a backup that
does not hold what the next prompt has is a slower start, never a wrong word.
Anything that cannot be done -- no RAM disk folder on this server, a model whose
sliding window has no full cache, no room, a refusal -- is said once in the log,
and the re-roll and the conversation's coming back are what they were before:
the conversation read again.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger("model_chain")

SUFFIX = ".reroll"
"""The file a backup is kept as: not a saved prompt cache's ``.slot``, so the saved
caches' prune never removes it."""

SAVE_TIMEOUT = 120.0
RESTORE_TIMEOUT = 120.0

_GB = 1024 ** 3
_MB = 1024 ** 2


class _Backup:
    """One conversation's slot, kept: whose server, which slot, the turn of the
    conversation's own request it holds (``Server.note``), and its file."""

    __slots__ = ("server", "slot", "turn", "path", "size", "tokens", "made", "owned")

    def __init__(self, server, slot: int, turn: int, path: Path, size: int, tokens: int,
                 owned: bool = True):
        self.server = server
        self.slot = int(slot)
        self.turn = int(turn)
        self.path = Path(path)
        self.size = int(size)
        self.tokens = int(tokens)
        self.made = time.monotonic()
        self.owned = bool(owned)
        """False when the file is the conversation's saved cache, which the saves own:
        it is never removed here and does not count as a backup's room."""


_guard = threading.Lock()
_held: "OrderedDict[str, _Backup]" = OrderedDict()
_said: set = set()


def _conversation_id(conversation) -> str:
    import mc_llm_slot_cache

    return mc_llm_slot_cache._conversation_id(conversation)


def held_bytes() -> int:
    """What the backups' own files take of the RAM disk; a saved cache used as one is
    the saves' and counted there."""
    with _guard:
        return sum(backup.size for backup in _held.values() if backup.owned)


def held() -> dict:
    """How many conversations are held and what they weigh, for a status line."""
    with _guard:
        return {"conversations": len(_held),
                "bytes": sum(b.size for b in _held.values() if b.owned)}


def _current(server, conversation) -> "_Backup | None":
    """The backup of ``conversation`` on ``server`` that is still good, or None; one
    that is not is let go, its file with it."""
    name = _conversation_id(conversation)
    with _guard:
        backup = _held.get(name)
        if backup is None:
            return None
        if (backup.server is not server or server.kept_turn(conversation) != backup.turn
                or not backup.path.is_file()):
            del _held[name]
            stale = backup
        else:
            _held.move_to_end(name)
            return backup
    _let_go_of_file(stale)
    return None


def keep(server, conversation) -> int | None:
    """Before a re-roll: the slot that holds ``conversation`` as it stands, saved to
    the RAM disk, so :func:`put_back` can give it back after. None when there is
    nothing to keep or it could not be kept -- and then the re-roll goes where
    llama-server sends it, and the conversation is read again after it, as before.
    A backup still good is used again, saving nothing."""
    if server is None or not conversation:
        return None
    backup = _current(server, conversation)
    if backup is not None:
        return backup.slot
    found = server.clean_slot(conversation)
    if found is None:
        return None
    slot, turn = found
    # The save the conversation's last request left settling holds the very state the
    # backup would: made now, and its file is the backup.
    take = getattr(server, "take_waiting", None)
    if callable(take) and take(conversation, slot, turn):
        try:
            server.save(conversation, slot)
        except Exception:
            logger.debug("Model Chain: a waiting save could not be made before a re-roll",
                         exc_info=True)
    saving = getattr(server, "_saving", None)
    with (saving if saving is not None else _NoLock()):
        # Whatever was being saved has been, and nothing is written beside this.
        if server.clean_slot(conversation) != found:
            return None
        reused = _saved_file(server, conversation, slot, turn)
        if reused is not None:
            return _held_as(server, conversation, slot, turn, reused)
        return _written(server, conversation, slot, turn)


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _saved_file(server, conversation, slot: int, turn: int) -> Path | None:
    finder = getattr(server, "saved_file", None)
    if not callable(finder):
        return None
    try:
        return finder(conversation, slot, turn)
    except Exception:
        return None


def _held_as(server, conversation, slot: int, turn: int, path: Path) -> int:
    """The conversation's saved cache, which holds the slot as it stands, kept as its
    backup: nothing more is written."""
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    with _guard:
        _held[_conversation_id(conversation)] = _Backup(server, slot, turn, path, size, 0,
                                                        owned=False)
    logger.info("Model Chain: kept this conversation's cache through the re-roll — its saved "
                "cache on the RAM disk holds it as it stands, so nothing more was written")
    return slot


def _written(server, conversation, slot: int, turn: int) -> int | None:
    """The slot written to a backup file of its own, under the saves' lock."""
    import mc_llm_slot_cache

    budget = mc_llm_slot_cache.budget_bytes()
    try:
        expected = server._expected(slot, strict=True)
    except TypeError:  # a server from before ``strict``
        expected = server._expected(slot)
    except mc_llm_slot_cache.NotAnswering:
        logger.info("Model Chain: llama-server did not answer in %.0f s, so nothing was kept "
                    "through the re-roll; the conversation is read again after it",
                    mc_llm_slot_cache.SLOTS_TIMEOUT)
        return None
    if expected and expected > budget:
        logger.info("Model Chain: this conversation's cache (about %.1f GB) is more than the "
                    "RAM disk space given to conversation caches (%.1f GB), so it is read "
                    "again after the re-roll", expected / _GB, budget / _GB)
        return None
    _make_room(expected, budget)
    if not _disk_room(server, expected):
        return None
    name = _file_name(server, conversation)
    path = Path(server.folder) / name
    began = time.monotonic()
    try:
        answer = server._post(f"/slots/{slot}?action=save", {"filename": name}, SAVE_TIMEOUT)
        size = path.stat().st_size
    except Exception as exc:
        _remove(path)
        logger.info("Model Chain: could not keep this conversation's cache through the "
                    "re-roll (%s); it is read again after it", mc_llm_slot_cache._reason(exc))
        return None
    tokens = mc_llm_slot_cache._number(answer, "n_saved")
    with _guard:
        _held[_conversation_id(conversation)] = _Backup(server, slot, turn, path, size, tokens)
    logger.info("Model Chain: kept this conversation's cache on the RAM disk through the "
                "re-roll — %s tokens, %.0f MB in %.1fs (re-roll backups take %.1f GB)",
                f"{tokens:,}", size / _MB, time.monotonic() - began, held_bytes() / _GB)
    return slot


def put_back(server, conversation) -> bool:
    """After a re-roll: the conversation's cache given back to its slot from the
    backup's file, True; False when there is none still good, or llama-server would
    not take it -- and then the conversation is read again instead."""
    if server is None or not conversation:
        return False
    backup = _current(server, conversation)
    if backup is None:
        return False
    import mc_llm_slot_cache

    began = time.monotonic()
    saving = getattr(server, "_saving", None)
    try:
        with (saving if saving is not None else _NoLock()):
            answer = server._post(f"/slots/{backup.slot}?action=restore",
                                  {"filename": backup.path.name}, RESTORE_TIMEOUT)
    except Exception as exc:
        logger.info("Model Chain: could not give this conversation's cache back after the "
                    "re-roll (%s); it is read again instead", mc_llm_slot_cache._reason(exc))
        forget(conversation)
        return False
    server.restored_to(conversation, backup.slot, backup.turn)
    tokens = mc_llm_slot_cache._number(answer, "n_restored")
    logger.info("Model Chain: gave this conversation's cache back from the RAM disk after "
                "the re-roll — %s tokens in %.1fs; the next message reads only what is new",
                f"{tokens or backup.tokens:,}", time.monotonic() - began)
    return True


def forget(conversation=None) -> None:
    """Let one conversation's backup go, or every one, their files with them."""
    with _guard:
        if conversation is None:
            gone = list(_held.values())
            _held.clear()
        else:
            found = _held.pop(_conversation_id(conversation), None)
            gone = [found] if found is not None else []
    for backup in gone:
        _let_go_of_file(backup)


def let_go(server) -> None:
    """Let every backup of ``server`` go: it has stopped, and a slot of a stopped
    server can be given back to nobody."""
    with _guard:
        names = [name for name, backup in _held.items() if backup.server is server]
        gone = [_held.pop(name) for name in names]
    for backup in gone:
        _let_go_of_file(backup)


def reset() -> None:
    """For the tests."""
    forget()
    with _guard:
        _said.clear()


def _make_room(needed: int, budget: int) -> None:
    """Let the conversations used least recently go until ``needed`` more fits the
    space given to the caches."""
    gone = []
    with _guard:
        while _held and (sum(b.size for b in _held.values() if b.owned) + int(needed or 0)
                         > budget):
            gone.append(_held.popitem(last=False)[1])
    for backup in gone:
        _let_go_of_file(backup)


def _disk_room(server, expected: int) -> bool:
    """Whether llama-server can write the slot and leave the RAM disk its room (the
    saved caches' rule)."""
    import mc_llm_slot_cache

    try:
        free = mc_llm_slot_cache.free_bytes(Path(server.folder))
    except mc_llm_slot_cache.DriveStalled:
        logger.info("Model Chain: the RAM disk did not say how much room it has in %.0f s, "
                    "so nothing was kept through the re-roll; the conversation is read "
                    "again after it", mc_llm_slot_cache.DRIVE_TIMEOUT)
        return False
    if free is None or free - int(expected or 0) >= mc_llm_slot_cache.FREE_LEFT_BYTES:
        return True
    logger.info("Model Chain: the RAM disk has %.1f GB free, too little to keep this "
                "conversation's cache through the re-roll; it is read again after it",
                free / _GB)
    return False


def _file_name(server, conversation) -> str:
    return f"{_conversation_id(conversation)}-{server.identity}{SUFFIX}"


def _let_go_of_file(backup: _Backup) -> None:
    """A backup's own file removed; a saved cache used as one is left to the saves."""
    if backup.owned:
        _remove(backup.path)


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        logger.debug("Model Chain: could not remove a re-roll's hand-over file", exc_info=True)


def sweep(folder) -> int:
    """Remove hand-over files a stopped process left in ``folder``; how many."""
    removed = 0
    try:
        found = list(Path(folder).glob(f"*{SUFFIX}"))
    except OSError:
        return 0
    for path in found:
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


__all__ = ["SUFFIX", "forget", "held", "held_bytes", "keep",
           "let_go", "put_back", "reset", "sweep"]
