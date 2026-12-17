"""A re-roll's backup: the conversation's cache kept in system RAM while a re-roll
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
saved prompt cache is made with (:mod:`mc_llm_slot_cache`) -- and the bytes are
kept here, in this process's memory; the re-roll is sent to that slot; after it,
the bytes are handed back and llama-server restores the slot from them, which is
a copy, not a reading: seconds where reading the conversation again was most of a
minute. llama-server takes and gives a slot only as a file in the folder it was
started with, so the file is written there for the moment of each hand-over and
removed at once; it is named apart from the saved prompt caches (``.reroll``), so
their budget and their sweeps never count it.

**Its own room.** What is held here is counted against nothing else: not the
saved prompt caches on disk, not llama-server's ``--cache-ram``. It has a cap of
its own -- :data:`SHARE` of the machine's RAM -- and never takes RAM below
:data:`RAM_LEFT` free; the conversation used least recently goes first when a new
one needs the room.

**One backup for many re-rolls.** A backup stays good for as long as nothing of
the conversation has been read or written since it was saved -- the server
counts every request that touches a slot (``Server.note``) -- so a Count of three
re-rolls, or Re-roll prompt pressed again, saves once and puts back after each.
A message, a reply or a cache update in between makes it stale, and the next
re-roll saves afresh.

**Nothing is ever wrong because of it.** llama-server keeps a slot's tokens with
its state, and resumes a prompt only as far as its tokens match; a backup that
does not hold what the next prompt has is a slower start, never a wrong word.
Anything that cannot be done -- no saved caches on this server (the setting off,
or a model whose sliding window has no full cache), no room, a refusal -- is said
once in the log, and the re-roll and the conversation's coming back are what
they were before: the conversation read again.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

logger = logging.getLogger("model_chain")

SUFFIX = ".reroll"
"""The file a slot is handed over as: not a saved prompt cache's ``.slot``, so the
saved caches' budget, prune and sweep never touch it."""

SHARE = 1 / 6
"""The most of the machine's RAM the backups hold together -- beside, and not out
of, llama-server's own ``--cache-ram`` (also a sixth at most)."""

RAM_LEFT = 4 * 1024 ** 3
"""What a backup always leaves free in RAM: a backup is a speed-up, and never worth
the image model or WanGP finding RAM short."""

SAVE_TIMEOUT = 120.0
RESTORE_TIMEOUT = 120.0

_GB = 1024 ** 3
_MB = 1024 ** 2


class _Backup:
    """One conversation's slot, held: whose server, which slot, the turn of the
    conversation's own request it holds (``Server.note``), and the bytes."""

    __slots__ = ("server", "slot", "turn", "data", "tokens", "made")

    def __init__(self, server, slot: int, turn: int, data: bytes, tokens: int):
        self.server = server
        self.slot = int(slot)
        self.turn = int(turn)
        self.data = data
        self.tokens = int(tokens)
        self.made = time.monotonic()


_guard = threading.Lock()
_held: "OrderedDict[str, _Backup]" = OrderedDict()
_said: set = set()


def _conversation_id(conversation) -> str:
    import mc_llm_slot_cache

    return mc_llm_slot_cache._conversation_id(conversation)


def total_ram() -> int:
    try:
        import mc_memory

        return int(mc_memory.total_ram_bytes())
    except Exception:
        return 0


def free_ram() -> int:
    try:
        import mc_memory

        return int(mc_memory.free_ram_bytes())
    except Exception:
        return 0


def cap_bytes() -> int:
    """What the backups may hold together: :data:`SHARE` of the machine's RAM, or
    nothing when the machine does not say how much it has."""
    return int(total_ram() * SHARE)


def held_bytes() -> int:
    with _guard:
        return sum(len(backup.data) for backup in _held.values())


def held() -> dict:
    """How many conversations are held and what they weigh, for a status line."""
    with _guard:
        return {"conversations": len(_held), "bytes": sum(len(b.data) for b in _held.values())}


def _say_once(reason: str, text: str, *args) -> None:
    with _guard:
        if reason in _said:
            return
        _said.add(reason)
    logger.info("Model Chain: " + text, *args)


def _current(server, conversation) -> "_Backup | None":
    """The backup of ``conversation`` on ``server`` that is still good, or None; one
    that is not is let go."""
    name = _conversation_id(conversation)
    with _guard:
        backup = _held.get(name)
        if backup is None:
            return None
        if backup.server is not server or server.kept_turn(conversation) != backup.turn:
            del _held[name]
            return None
        _held.move_to_end(name)
        return backup


def keep(server, conversation) -> int | None:
    """Before a re-roll: the slot that holds ``conversation`` as it stands, its
    state held here, so :func:`put_back` can give it back after. None when there is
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
    cap = cap_bytes()
    if cap <= 0:
        _say_once("no-ram", "the machine did not say how much RAM it has, so a re-roll "
                  "keeps no backup of its conversation's cache; the conversation is read "
                  "again after it")
        return None
    expected = server._expected(slot)
    if expected and expected > cap:
        logger.info("Model Chain: this conversation's cache (about %.1f GB) is more than the "
                    "re-roll backups may hold (%.1f GB, a sixth of RAM), so it is read again "
                    "after the re-roll", expected / _GB, cap / _GB)
        return None
    _make_room(expected, cap)
    if expected and free_ram() - expected < RAM_LEFT:
        logger.info("Model Chain: keeping this conversation's cache through the re-roll would "
                    "leave less than %.0f GB of RAM free, so it is read again after the "
                    "re-roll instead", RAM_LEFT / _GB)
        return None
    if not _disk_room(server, expected):
        return None
    name = _file_name(server, conversation)
    path = Path(server.folder) / name
    began = time.monotonic()
    try:
        answer = server._post(f"/slots/{slot}?action=save", {"filename": name}, SAVE_TIMEOUT)
        data = path.read_bytes()
    except Exception as exc:
        import mc_llm_slot_cache

        logger.info("Model Chain: could not keep this conversation's cache through the "
                    "re-roll (%s); it is read again after it", mc_llm_slot_cache._reason(exc))
        return None
    finally:
        _remove(path)
    if len(data) > cap:
        return None
    _make_room(len(data), cap)
    import mc_llm_slot_cache

    tokens = mc_llm_slot_cache._number(answer, "n_saved")
    with _guard:
        _held[_conversation_id(conversation)] = _Backup(server, slot, turn, data, tokens)
    logger.info("Model Chain: kept this conversation's cache in RAM through the re-roll — "
                "%s tokens, %.0f MB in %.1fs (re-roll backups hold %.1f GB of %.1f GB)",
                f"{tokens:,}", len(data) / _MB, time.monotonic() - began,
                held_bytes() / _GB, cap / _GB)
    return slot


def put_back(server, conversation) -> bool:
    """After a re-roll: the conversation's cache given back to its slot from the
    backup, True; False when there is none still good, or llama-server would not
    take it -- and then the conversation is read again instead."""
    if server is None or not conversation:
        return False
    backup = _current(server, conversation)
    if backup is None:
        return False
    name = _file_name(server, conversation)
    path = Path(server.folder) / name
    began = time.monotonic()
    try:
        path.write_bytes(backup.data)
        answer = server._post(f"/slots/{backup.slot}?action=restore", {"filename": name},
                              RESTORE_TIMEOUT)
    except Exception as exc:
        import mc_llm_slot_cache

        logger.info("Model Chain: could not give this conversation's cache back after the "
                    "re-roll (%s); it is read again instead", mc_llm_slot_cache._reason(exc))
        forget(conversation)
        return False
    finally:
        _remove(path)
    server.restored_to(conversation, backup.slot, backup.turn)
    import mc_llm_slot_cache

    tokens = mc_llm_slot_cache._number(answer, "n_restored")
    logger.info("Model Chain: gave this conversation's cache back from RAM after the "
                "re-roll — %s tokens in %.1fs; the next message reads only what is new",
                f"{tokens or backup.tokens:,}", time.monotonic() - began)
    return True


def forget(conversation=None) -> None:
    """Let one conversation's backup go, or every one."""
    with _guard:
        if conversation is None:
            _held.clear()
            return
        _held.pop(_conversation_id(conversation), None)


def let_go(server) -> None:
    """Let every backup of ``server`` go: it has stopped, and a slot of a stopped
    server can be given back to nobody."""
    with _guard:
        for name in [name for name, backup in _held.items() if backup.server is server]:
            del _held[name]


def reset() -> None:
    """For the tests."""
    with _guard:
        _held.clear()
        _said.clear()


def _make_room(needed: int, cap: int) -> None:
    """Let the conversations used least recently go until ``needed`` more fits the cap."""
    with _guard:
        while _held and sum(len(b.data) for b in _held.values()) + int(needed or 0) > cap:
            _held.popitem(last=False)


def _disk_room(server, expected: int) -> bool:
    """Whether llama-server can write the slot for the moment of the hand-over and
    leave the drive its room (the saved caches' rule)."""
    import mc_llm_slot_cache

    free = mc_llm_slot_cache.free_bytes(Path(server.folder))
    if free is None or free - int(expected or 0) >= mc_llm_slot_cache.FREE_LEFT_BYTES:
        return True
    logger.info("Model Chain: the drive the saved prompt caches are kept on has %.1f GB free, "
                "too little to hand this conversation's cache over for the re-roll; it is "
                "read again after it", free / _GB)
    return False


def _file_name(server, conversation) -> str:
    return f"{_conversation_id(conversation)}-{server.identity}{SUFFIX}"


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


__all__ = ["RAM_LEFT", "SHARE", "SUFFIX", "cap_bytes", "forget", "held", "held_bytes", "keep",
           "let_go", "put_back", "reset", "sweep"]
