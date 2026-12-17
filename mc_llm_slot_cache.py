"""Saved prompt caches: a conversation's llama.cpp slot, kept on disk across restarts.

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

**Where they are kept, and only when they fit.** A file is the conversation's
whole cache: tens of megabytes for a short conversation, about 15 GB for Qwen4
at a million tokens. Once a default models folder has been chosen they are kept
in a folder of their own inside it (:func:`directory`), on the drive chosen for
big files, and a start sweeps the ones kept anywhere else (:func:`sweep`). A save
is weighed before it is made -- llama-server's own count of the slot's tokens
times the model's cache per token (:func:`expected_bytes`) -- and made only when
it leaves its drive :data:`FREE_LEFT_BYTES` (:meth:`Server.save`).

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
"""Under the LLM data root, beside ``logs`` and ``data``: where saved caches are
kept until a default models folder has been chosen."""

MODELS_DIRNAME = ".prompt-caches"
"""Inside the default models folder, beside its ``.downloads``: where saved caches
are kept once a default has been chosen (:func:`directory`)."""

SUFFIX = ".slot"

KEPT = "kept"
STIRRED = "stirred"
ASIDE = "aside"
"""What a conversation's request leaves in its slot (:meth:`Server.note`)."""

OPT_SAVE = "model_chain_llm_saved_caches"
"""Whether conversations' prompt caches are saved to disk and restored."""

OPT_BUDGET_GB = "model_chain_llm_saved_caches_gb"
"""How much disk the saved caches may take, oldest removed first."""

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

    value = mc_broker.option(OPT_SAVE, True)
    if isinstance(value, str):
        return value.strip().casefold() not in ("false", "0", "off", "no")
    return bool(value)


def budget_bytes() -> int:
    import mc_broker

    raw = mc_broker.option(OPT_BUDGET_GB, DEFAULT_BUDGET_GB)
    try:
        gigabytes = float(raw)
    except (TypeError, ValueError):
        gigabytes = DEFAULT_BUDGET_GB
    return int(max(gigabytes, 0.0) * _GB)


def active() -> bool:
    """Whether saving and restoring happen now: the setting on and disk to spend."""
    return enabled() and budget_bytes() > 0


def directory() -> Path:
    """Where saved caches are written: in the default models folder, once there is one.

    A saved cache is the conversation's whole key/value cache, written after
    every reply -- tens of megabytes for a short conversation, about 15 GB for
    Qwen4 at a million tokens -- so it goes where the models go, on the drive
    the user chose for big files: :data:`MODELS_DIRNAME` inside the default
    models folder (:mod:`mc_llm_library`). Until a default has been chosen, or
    while it is missing, the LLM data folder's :data:`DIRNAME`, as before.
    """
    chosen = _default_models_folder()
    if chosen is not None:
        return chosen / MODELS_DIRNAME
    return _data_directory()


def _data_directory() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / DIRNAME


def _default_models_folder() -> Path | None:
    """The default models folder when one has been chosen and is there, else None."""
    try:
        import mc_llm_library

        chosen = mc_llm_library.default_folder()
    except Exception:
        logger.debug("Model Chain: could not read the default models folder", exc_info=True)
        return None
    path = getattr(chosen, "path", None) if chosen is not None else None
    if path is None:
        return None
    try:
        return Path(path) if Path(path).is_dir() else None
    except OSError:
        return None


def elsewhere(current: Path) -> list[Path]:
    """Every other folder this extension may have kept saved caches in.

    The LLM data folder's, and every models folder's own -- a default chosen
    later, or changed, leaves the caches written before it where they were.
    """
    places = [_data_directory()]
    try:
        import mc_llm_library

        places += [Path(found.path) / MODELS_DIRNAME for found in mc_llm_library.folders()]
    except Exception:
        logger.debug("Model Chain: could not list the models folders", exc_info=True)
    seen, others = set(), []
    for place in places:
        try:
            same = place.resolve() == Path(current).resolve()
        except OSError:
            same = place == Path(current)
        key = str(place).casefold()
        if same or key in seen:
            continue
        seen.add(key)
        others.append(place)
    return others


def sweep(current: Path) -> int:
    """Remove the saved caches kept anywhere but ``current``; how many were.

    Run at a start that saves into ``current``. A cache in another folder is
    one no server will read again -- a server reads files from the one folder
    it was started with -- so it is only taking room, and the first place it
    was taking it from was the drive the user asked to have it moved off.
    Only :data:`SUFFIX` files in this extension's own cache folders are ever
    touched.
    """
    removed, freed = 0, 0
    for place in elsewhere(current):
        try:
            found = list(place.glob(f"*{SUFFIX}")) if place.is_dir() else []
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
        logger.info("Model Chain: removed %d saved prompt cache%s, %.1f GB, from a folder "
                    "they are no longer kept in; each of those conversations is read in "
                    "full once more", removed, "" if removed == 1 else "s", freed / _GB)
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
    """``--slot-save-path <folder>`` when saving is on, the model can be resumed
    and the build has the flag.

    ``full_cache`` and ``template_fixed`` are what the rest of this start's
    command line says: whether ``--swa-full`` and ``--chat-template-file`` are on
    it. The folder (:func:`directory`) is made here, before the start, because
    llama-server refuses a path that is not a directory as a bad argument and
    would not start at all. A folder that cannot be made leaves the flag off:
    the server starts as it always did, and nothing is saved. Caches kept in any
    other folder are removed here (:func:`sweep`).
    """
    if not active() or not resumable(getattr(configuration, "model", None), full_cache,
                                     template_fixed):
        return []
    import mc_llm_runtime

    if not mc_llm_runtime.runtime_supports(SLOT_SAVE_FLAG, configuration):
        return []
    folder = directory()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.debug("Model Chain: could not make the folder for saved prompt caches",
                     exc_info=True)
        return []
    sweep(folder)
    return [SLOT_SAVE_FLAG, str(folder)]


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


def free_bytes(folder: Path) -> int | None:
    """Free space on ``folder``'s drive, or None when it cannot be read."""
    import shutil

    try:
        return int(shutil.disk_usage(str(folder)).free)
    except (OSError, ValueError):
        return None


def _conversation_id(conversation) -> str:
    return hashlib.sha256(str(conversation).encode("utf-8")).hexdigest()[:24]


# --------------------------------------------------------------------------- #
# One running server
# --------------------------------------------------------------------------- #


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
        """Save ``slot`` for ``conversation`` on a thread of its own.

        After the reply rather than inside it: the words have all arrived, and
        a save is llama-server writing a file, which nothing on screen should
        wait for. A reply that follows at once queues behind the save in
        llama-server, for the fraction of a second the write takes.
        """
        key = _conversation_id(conversation)
        with self._lock:
            self._seen.add(key)
        worker = threading.Thread(target=self._save_quietly, args=(conversation, slot),
                                  name="model-chain-save-prompt-cache", daemon=True)
        worker.start()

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
        with self._saving:
            if not active():
                return False
            expected = self._expected(slot)
            budget = budget_bytes()
            doomed = (beyond_budget(self.folder, keep=name, budget=budget, incoming=expected)
                      if expected else [])
            if not self._room_for(name, expected, freed=sum(size for _path, size in doomed)):
                return False
            _remove(doomed, budget)
            began = time.monotonic()
            try:
                answer = self._post(f"/slots/{slot}?action=save", {"filename": name},
                                    SAVE_TIMEOUT)
            except Exception as exc:
                logger.info("Model Chain: could not save this conversation's prompt cache "
                            "(%s)", _reason(exc))
                return False
            tokens = _number(answer, "n_saved")
            written = _number(answer, "n_written")
            logger.info("Model Chain: saved this conversation's prompt cache — %s tokens, "
                        "%.0f MB in %.1fs", f"{tokens:,}", written / _MB,
                        time.monotonic() - began)
            prune(self.folder, keep=name)
            return True

    def _expected(self, slot: int) -> int:
        """What saving ``slot`` is expected to write, or 0 when it cannot be told.

        Its token count is llama-server's own (``n_prompt_tokens`` in ``/slots``,
        b13007); a build that does not say is taken at the slot's whole context,
        the most it can hold.
        """
        try:
            answer = self._get("/slots", SLOTS_TIMEOUT)
        except Exception:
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
        free = free_bytes(self.folder)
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


def prune(folder: Path, keep: str = "", budget: int | None = None,
          incoming: int = 0) -> int:
    """Remove the least recently used saved caches beyond the disk budget.

    ``keep`` is the file just written, and it stays whatever it weighs: the
    budget is for the ones that came before it. Everything else is kept newest
    first while the total stays within the budget. A restore counts as a use
    (it touches the file), so the conversations in use are the ones kept.
    ``incoming`` is for a prune *before* ``keep`` is written: what it is
    expected to weigh, so that the ones that will not fit beside it are gone
    before the write needs their room.
    """
    budget = budget_bytes() if budget is None else int(budget)
    return _remove(beyond_budget(folder, keep, budget, incoming), budget)


def beyond_budget(folder: Path, keep: str = "", budget: int | None = None,
                  incoming: int = 0) -> list[tuple[Path, int]]:
    """``(path, size)`` of every saved cache :func:`prune` would remove."""
    budget = budget_bytes() if budget is None else int(budget)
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
    count, size = 0, 0
    try:
        for path in directory().glob(f"*{SUFFIX}"):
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
           "OPT_SAVE", "SLOT_SAVE_FLAG", "Refused", "Server", "active", "beyond_budget",
           "budget_bytes", "client", "directory", "elsewhere", "enabled", "expected_bytes",
           "free_bytes", "identity", "launch_flags", "prune", "resumable", "saved_tokens",
           "slot_fields", "started", "sweep", "usage", "watching", "windowed"]
