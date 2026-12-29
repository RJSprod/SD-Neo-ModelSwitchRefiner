"""WanGP on the other card: what the language model yields to it, and how it knows.

The machine this was written for has two cards. Forge and its image model are
on one; WanGP -- a video generator, started and owned by the Mini Paint NEO
extension in this same process -- is on the other; and the language model can
be configured onto either. Every rule in :mod:`mc_broker` is about the first
card: the image model keeps its VRAM and the LLM takes what is spare. Nothing
knew the second card had an owner. From a user's log, llama-server was placed
on WanGP's card in the room a generation had not yet taken, put twenty-one of
sixty-five layers there and the rest in system RAM, and then ran the processor
flat out for seven minutes -- on the card WanGP was rendering with and the
cores WanGP was feeding it from.

The rule this module adds is the user's, stated once:

    WanGP's VRAM is priority one and is never taken from it. The language
    model may use what WanGP is not using, is stopped when WanGP grows into
    the room kept for it, and is never a reason WanGP runs short. A card WanGP
    is not running on is the language model's to claim in full, and a language
    model on some other card costs WanGP nothing.

Three mechanisms carry it, and they are deliberately small:

**A ceiling on WanGP's card.** While WanGP is running there, a placement on
that card may spend at most the card less WanGP's footprint less a reserve.
The footprint is the larger of what WanGP holds *now* and the most it has been
seen holding this session -- a video model is loaded and unloaded around every
generation, so the idle reading is the one number that must not be sized
against -- and the reserve is room left free above that for the next
allocation. Everything else about placement is unchanged: the same ladder
shrinks the context, moves the experts and drops blocks against the smaller
figure, and lands in system RAM when nothing is spare.

**A watch that stops the server when it is squeezed.** Nothing in WanGP asks
this extension for memory; it allocates, and either gets it or fails. So while
a llama-server of ours holds VRAM on WanGP's card, a thread reads that card
every couple of seconds and stops the server the moment WanGP has eaten into
the reserve, the moment WanGP's known peak leaves no room for what the server
holds, or the moment WanGP starts generating on a card whose needs have not
been measured yet. Stopping is the only surrender a process has, and it is
the right one here: the weights stay warm in the page cache, and the next
request places again against what WanGP now leaves.

**Fewer processor threads while WanGP is up.** A placement with weights in
system RAM runs its matrix multiplies on the processor, and llama.cpp takes
every core for them by default. WanGP needs the processor too -- to encode a
prompt, to move tensors, to decode a frame -- and a server that has every core
starves it whichever card either is on. So a start that leaves anything on the
processor is capped at half the physical cores while WanGP is running, and says
so.

**A long required context steps aside instead.** A context set in LLM
Studio's Setup as required and at least 131,072 tokens long -- Qwen4's million
-- can neither shrink nor go to system RAM block by block (a million tokens
read by the processor is hours), so beside the most WanGP has ever held it
would never fit at all. The user's rule for it (2026-12-06): it steps off the
card while WanGP generates, a message sent meanwhile waits, and it comes back
-- from its saved prompt cache -- when WanGP is idle. So its ceiling is the card
less what WanGP holds *now* less the reserve, except while WanGP is known to be
generating, when it is the ordinary one; the watch stops it as soon as WanGP
grows into the reserve or starts generating with more than that ceiling taken;
and a start that does not fit while WanGP holds more than it does at rest
waits for WanGP rather than being refused (:func:`steps_aside`,
:func:`room_at_rest`, and ``Runtime._wait_out_wangp``).

How it knows
------------
Mini Paint NEO owns the WanGP child and answers for it in-process:
``minipaint_neo.wangp.presence.report()``, one plain dict with the card's UUID,
whether the child is up and -- when its bridge has said -- whether it is
generating. That package is looked up by name and only if it has already been
imported by the host; nothing here adds a path, imports an extension that is
not loaded, or holds a reference across calls. A Mini Paint too old to have the
report is read through its runtime snapshot instead, without the generating
flag; no Mini Paint at all, or the setting turned off, is the whole of this
module answering "not applicable" and every placement behaving exactly as it
did before.

A WanGP started by hand, outside Mini Paint, is not seen by any of this. Its
VRAM still counts -- it is not free, so the ladder places around it as it
always has -- but nothing here knows it has priority.

Two namespaces, again
---------------------
Mini Paint records WanGP's card as a UUID, this extension records the LLM's
card as a UUID beside an nvidia-smi index, and Forge numbers cards a third way.
The comparison is by UUID whenever both sides have one and by physical index
otherwise, through the same topology :mod:`mc_memory` keeps for the image
card; a card that cannot be matched either way is *not* WanGP's, because the
cost of that mistake is the old behaviour on one card, and the cost of the
opposite is a language model shrunk for a WanGP it never shared a card with.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass

import mc_broker
import mc_llm_context

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

_GB = 1024**3

OPT_MODE = "model_chain_wangp_mode"
OPT_RESERVE_GB = "model_chain_wangp_reserve_gb"
OPT_THREADS = "model_chain_wangp_threads"

MODE_SHARE = "share"
MODE_OFF = "off"

MODES = (
    (MODE_SHARE, "On WanGP's terms — on the card WanGP is running on, the LLM keeps to what "
                 "WanGP has never needed and stops when WanGP grows into the reserve; "
                 "while WanGP is up, a placement that touches the processor runs on fewer "
                 "threads"),
    (MODE_OFF, "Off — WanGP is not considered; the LLM places against free VRAM as before"),
)
"""Whether WanGP is given priority on its card. See the module docstring."""

DEFAULT_RESERVE_GB = 4.0
"""VRAM kept free on WanGP's card above the most WanGP has been seen holding.

Room for the next allocation rather than for the model: a generation grows in
steps -- weights, then activations, then a decoder -- and the watch below
reads the card every couple of seconds, so what the reserve buys is the time
between WanGP starting to grow and the server being gone. Four gigabytes is a
few seconds of a fast load and more than any single step of an idle-to-busy
transition observed while this was written.
"""

PRESENCE_TTL = 1.0
"""How long one reading of Mini Paint's report is reused.

The negotiation ladder asks the same question many times in one decision, and
a report that changed inside a second describes a WanGP that is starting or
stopping -- which the watch below sees on its next tick anyway.
"""

WATCH_SECONDS = 2.0
"""How often the watch reads WanGP's card while a server of ours is on it."""

PACKAGE = "minipaint_neo"
PRESENCE_MODULE = "minipaint_neo.wangp.presence"
TURNS_MODULE = "minipaint_neo.wangp.turns"
"""Mini Paint's card lease, from bridge 1.12.0 on. See :func:`lease_request`."""
RUNTIME_MODULE = "minipaint_neo.wangp.runtime"
CONFIG_MODULE = "minipaint_neo.wangp.config"
CONTROL_MODULE = "minipaint_neo.wangp.control"
STUDIO_MODULE = "minipaint_neo.wangp.studio"
"""Mini Paint NEO's answer to which file WanGP's gallery video is (bridge 1.21.0):
``video_file(src)``, read by name as the presence report is."""
MACROS_MODULE = "minipaint_neo.wangp.macros"
#: Mini Paint NEO's word of WanGP's runs before they take the card (its bridge 1.25.0),
#: read by name as the presence report is, and only at this version.
STARTS_MODULE = "minipaint_neo.wangp.starts"
STARTS_VERSION = 1
#: WanGP's peaks, a model at a time, kept across Forge's starts.
PEAKS_FILE = "wangp-peaks.json"
"""Mini Paint NEO's side of Conversation+'s WanGP macros: ``snapshot``, ``submit``,
``status``, ``output_files`` and ``cancel``, read by name (``VERSION`` 1)."""
MACROS_VERSION = 1

THREADS_FLAG = "--threads"
THREADS_BATCH_FLAG = "--threads-batch"

KEPT = "kept"
RELEASED = "released"
STOP = "stop"
"""What one tick of the watch did. See :meth:`Watch.tick`."""


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def mode() -> str:
    return mc_broker.resolve(mc_broker.option(OPT_MODE, MODE_SHARE), MODES, MODE_SHARE)


def enabled() -> bool:
    return mode() == MODE_SHARE


def reserve_bytes() -> int:
    """What stays free on WanGP's card above its peak, from the setting."""
    try:
        gigabytes = float(mc_broker.option(OPT_RESERVE_GB, DEFAULT_RESERVE_GB))
    except (TypeError, ValueError):
        gigabytes = DEFAULT_RESERVE_GB
    return int(max(gigabytes, 0.0) * _GB)


def thread_count() -> int:
    """Processor threads a start may use while WanGP is up: the setting, or half the cores."""
    try:
        wanted = int(float(mc_broker.option(OPT_THREADS, 0) or 0))
    except (TypeError, ValueError):
        wanted = 0
    if wanted > 0:
        return wanted
    return max(_physical_cores() // 2, 1)


def _physical_cores() -> int:
    """Physical cores, which is what llama.cpp sizes its own default from."""
    try:
        import psutil

        found = psutil.cpu_count(logical=False)
        if found:
            return int(found)
    except Exception:
        logger.debug("Model Chain: could not count the physical cores", exc_info=True)
    logical = os.cpu_count() or 2
    return max(int(logical) // 2, 1)


# --------------------------------------------------------------------------- #
# Presence: what Mini Paint says about WanGP
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Presence:
    """WanGP as Mini Paint reports it, translated into this extension's terms.

    ``card`` is the *physical* index of the card the UUID names, or None when
    the topology cannot place it -- in which case the UUID alone still settles
    a comparison against a configuration that recorded one.
    """

    available: bool = False
    """Mini Paint NEO's WanGP integration is loaded in this process."""
    configured: bool = False
    running: bool = False
    generating: bool | None = None
    """True or False when WanGP's bridge has said; None when nothing has."""
    uuid: str = ""
    card: int | None = None
    state: str = ""
    instance: str = ""
    source: str = ""

    @property
    def where(self) -> str:
        return f"GPU {self.card}" if self.card is not None else "its card"


_seams: dict = {"source": None}
"""Test seam: a callable standing in for Mini Paint's ``presence.report()``."""

_module: dict = {"looked": False, "report": None}
"""The report function, resolved once per session. See :func:`_report`."""

_cache: list = [0.0, None]
_cache_lock = threading.Lock()


def use_source(source) -> None:
    """Answer presence questions from ``source()`` instead of Mini Paint. For tests.

    ``None`` puts the real lookup back. Whatever it returns is read exactly as
    ``report()`` would be, so a test can hand over the dict a real Mini Paint
    would, or ``None`` for a Mini Paint that is not there.
    """
    _seams["source"] = source
    forget_presence()


def forget_presence() -> None:
    """Drop the cached reading, so the next question is asked afresh."""
    with _cache_lock:
        _cache[0], _cache[1] = 0.0, None
    _module["looked"], _module["report"] = False, None


def _report() -> dict | None:
    """Mini Paint's report, or None when there is no Mini Paint to ask.

    By name and only once the host has imported the package: an extension that
    is not loaded is not looked for on disk, and one that is loaded is reached
    through the module system exactly as its own code reaches it. A Mini Paint
    without ``presence`` -- one older than this change -- is read through the
    runtime snapshot it has always had, with no generating flag.
    """
    source = _seams["source"]
    if source is not None:
        return source()
    if PACKAGE not in sys.modules:
        return None
    if not _module["looked"]:
        _module["looked"] = True
        try:
            _module["report"] = importlib.import_module(PRESENCE_MODULE).report
        except Exception:
            logger.debug("Model Chain: Mini Paint has no WanGP presence report; reading its "
                         "runtime instead", exc_info=True)
            _module["report"] = _fallback_report
    try:
        return _module["report"]()
    except Exception:
        logger.debug("Model Chain: could not read WanGP's presence", exc_info=True)
        return None


def _fallback_report() -> dict | None:
    """What an older Mini Paint can still be asked, in the report's own shape."""
    runtime = importlib.import_module(RUNTIME_MODULE)
    snapshot = dict(runtime.snapshot() or {})
    uuid, configured = "", False
    try:
        saved = importlib.import_module(CONFIG_MODULE).load()
        if saved is not None:
            configured = bool(getattr(saved, "initialized", False))
            uuid = str((getattr(saved, "gpu", None) or {}).get("uuid") or "")
    except Exception:
        logger.debug("Model Chain: could not read Mini Paint's WanGP setup", exc_info=True)
    generating = None
    try:
        hello = importlib.import_module(CONTROL_MODULE).last_hello()
        if hello is not None and isinstance(hello.get("generation_running"), bool):
            generating = bool(hello["generation_running"])
    except Exception:
        generating = None
    return {
        "version": 0, "available": True, "configured": configured, "gpu_uuid": uuid,
        "state": str(snapshot.get("state") or ""), "running": bool(snapshot.get("running")),
        "instance_id": str(snapshot.get("instance_id") or ""), "generating": generating,
        "source": "runtime",
    }


def _tristate(value) -> bool | None:
    return value if isinstance(value, bool) else None


def card_index(uuid: str) -> int | None:
    """The physical index of the card ``uuid`` names, or None when it cannot be placed."""
    try:
        import mc_memory

        key = mc_memory._uuid_key(uuid)
        if not key:
            return None
        found = mc_memory._cards()["by_uuid"].get(key)
    except Exception:
        logger.debug("Model Chain: could not place WanGP's card in the topology", exc_info=True)
        return None
    return int(found) if found is not None else None


def _read_presence() -> Presence:
    raw = _report()
    if not isinstance(raw, dict):
        return Presence()
    uuid = str(raw.get("gpu_uuid") or "")
    return Presence(
        available=True,
        configured=bool(raw.get("configured")),
        running=bool(raw.get("running")),
        generating=_tristate(raw.get("generating")),
        uuid=uuid,
        card=card_index(uuid),
        state=str(raw.get("state") or ""),
        instance=str(raw.get("instance_id") or ""),
        source=str(raw.get("source") or "presence"),
    )


def presence(fresh: bool = False) -> Presence:
    """WanGP as Mini Paint reports it right now. Never raises.

    Cached for :data:`PRESENCE_TTL`; ``fresh`` asks again regardless, which is
    what the watch does, because the watch is the one caller for whom a
    second-old answer is the wrong one.
    """
    now = time.monotonic()
    with _cache_lock:
        when, found = _cache
        if not fresh and found is not None and now - when < PRESENCE_TTL:
            return found
    try:
        found = _read_presence()
    except Exception:
        logger.debug("Model Chain: could not read WanGP's presence", exc_info=True)
        found = Presence()
    with _cache_lock:
        _cache[0], _cache[1] = now, found
    return found


def is_wangps_card(card, configuration=None, found: Presence | None = None) -> bool:
    """Whether ``card`` -- the LLM's, physical index -- is the card WanGP is running on.

    UUIDs first, from ``configuration.gpu_uuid`` and Mini Paint's record, then
    physical indices, which are the same namespace on both sides: the LLM's
    is nvidia-smi's from setup, WanGP's is translated from its UUID through the
    topology. Unanswerable is *no* -- see the module docstring for which way
    that caution points and why.
    """
    if not enabled():
        return False
    found = found if found is not None else presence()
    if not found.running:
        return False
    try:
        import mc_memory

        mine = mc_memory._uuid_key(getattr(configuration, "gpu_uuid", "") or "")
        theirs = mc_memory._uuid_key(found.uuid)
    except Exception:
        mine, theirs = "", ""
    if mine and theirs:
        return mine == theirs
    if found.card is None or card is None:
        return False
    try:
        return int(card) == int(found.card)
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- #
# The lease: asking Mini Paint for WanGP's card
# --------------------------------------------------------------------------- #
#
# Everything above only *watches* WanGP. A speech guest cannot work that way:
# an eighteen-gigabyte render that starts on a card WanGP is about to generate
# on, or that WanGP starts generating under, is one of the two running out of
# memory. So a VibeVoice turn (mc_turns) asks Mini Paint for the card, Mini Paint
# lets the job WanGP is running finish, stops handing it the next one, has its
# bridge hold WanGP between tasks, and says so. docs/23-voice-box.md section 6
# is the contract; Mini Paint's docs/wangp/CONTRACTS.md is its other half.
#
# The functions below are the only place this extension calls it, by name and
# only once the host has imported Mini Paint, exactly like presence. Each
# answers the lease record as Mini Paint returned it, or None when there is no
# Mini Paint to ask, or one too old to lease -- which every caller reads as
# "there is no WanGP here anybody could hold".

LEASE_KEYS = ("version", "lease", "owner", "phase", "reason", "card_uuid", "wanted",
              "bridge_hold", "expires_in_s", "wangp")
"""The lease record's keys, as the contract fixes them. A record missing one is
read as no answer rather than half-trusted."""

_lease_seam: dict = {"module": None}
"""Test seam: an object standing in for ``minipaint_neo.wangp.turns``."""


def use_lease(module) -> None:
    """Answer lease calls from ``module`` instead of Mini Paint. ``None`` restores it."""
    _lease_seam["module"] = module


def _turns():
    seam = _lease_seam["module"]
    if seam is not None:
        return seam
    if PACKAGE not in sys.modules or not enabled():
        return None
    try:
        return importlib.import_module(TURNS_MODULE)
    except Exception:
        logger.debug("Model Chain: Mini Paint offers no card lease (bridge 1.12.0 needed)",
                     exc_info=True)
        return None


_studio_seam: dict = {"module": None}
"""Test seam: an object standing in for ``minipaint_neo.wangp.studio``."""


def use_studio(module) -> None:
    """Answer the studio's questions from ``module`` instead of Mini Paint. ``None``
    restores it."""
    _studio_seam["module"] = module


def studio_video_file(src: str):
    """The file in WanGP's outputs folder its gallery plays at ``src``, or ``None``.

    Mini Paint NEO's to answer (``minipaint_neo.wangp.studio.video_file``, bridge
    1.21.0): the address only names a video, and only one in WanGP's outputs is
    ever the answer, so no page can have a file read by naming its path. A Mini
    Paint without the module -- older than 1.21.0 -- answers nothing.
    """
    module = _studio_seam["module"]
    if module is None:
        if PACKAGE not in sys.modules:
            return None
        try:
            module = importlib.import_module(STUDIO_MODULE)
        except Exception:
            logger.debug("Model Chain: Mini Paint has no studio module (bridge 1.21.0 needed)",
                         exc_info=True)
            return None
    resolve = getattr(module, "video_file", None)
    if not callable(resolve):
        return None
    try:
        return resolve(str(src or ""))
    except Exception:
        logger.debug("Model Chain: Mini Paint could not find WanGP's video", exc_info=True)
        return None


_macros_seam: dict = {"module": None}
"""Test seam: an object standing in for ``minipaint_neo.wangp.macros``."""


def use_macros(module) -> None:
    """Answer Conversation+'s WanGP calls from ``module`` instead of Mini Paint. ``None``
    restores it."""
    _macros_seam["module"] = module


def macros_module():
    """Mini Paint NEO's macros module (``snapshot``, ``submit``, ``status``,
    ``output_files``, ``cancel``), or ``None``: Mini Paint not loaded, older than its
    Conversation+ half, or answering in a shape this does not read."""
    module = _macros_seam["module"]
    if module is None:
        if PACKAGE not in sys.modules:
            return None
        try:
            module = importlib.import_module(MACROS_MODULE)
        except Exception:
            logger.debug("Model Chain: Mini Paint has no macros module (Conversation+ needs it)",
                         exc_info=True)
            return None
    if getattr(module, "VERSION", None) != MACROS_VERSION:
        return None
    for name in ("snapshot", "submit", "status", "output_files", "cancel"):
        if not callable(getattr(module, name, None)):
            return None
    return module


def _lease_call(name: str, *args, **kwargs) -> dict | None:
    module = _turns()
    call = getattr(module, name, None) if module is not None else None
    if not callable(call):
        return None
    try:
        found = call(*args, **kwargs)
    except Exception:
        logger.warning("Model Chain: Mini Paint's card lease failed on %s", name, exc_info=True)
        return None
    if not isinstance(found, dict) or any(key not in found for key in LEASE_KEYS):
        logger.debug("Model Chain: Mini Paint's %s answered outside the contract", name)
        return None
    return found


def lease_request(owner: str, *, purpose: str = "", need_bytes: int = 0) -> dict | None:
    """Ask Mini Paint for WanGP's card. Returns at once; poll :func:`lease_state`."""
    return _lease_call("request", owner, purpose=purpose, need_bytes=int(need_bytes))


def lease_state(lease: str) -> dict | None:
    """The lease as it stands, which also renews it. Unrenewed, it expires in 20 s."""
    return _lease_call("state", lease)


def lease_flush(lease: str, level: str) -> dict | None:
    """Ask for WanGP's VRAM: ``soft`` keeps its weights in RAM, ``hard`` discards them."""
    return _lease_call("flush", lease, level)


def lease_release(lease: str, *, reason: str = "") -> dict | None:
    """Give WanGP's card back: Mini Paint resumes WanGP and submits again."""
    return _lease_call("release", lease, reason=reason)


# --------------------------------------------------------------------------- #
# Full and Shared: the language model's two placements on WanGP's card
# --------------------------------------------------------------------------- #
#
# The user's word (2026-12-17): "as soon as wan2gp needs vram that's not
# available, LLM should jump into shared mode, so wan2gp only generates with
# vram", and "for return to full, i want it immediate when there is no queue
# pending in wan2gp. So no current generation and no queue should mean LLM gets
# full vram access."
#
# Full: WanGP has nothing to do, and the language model is sized to WanGP as it
# is now (``Observation.cap_now``). Shared: WanGP has work, and the language
# model is sized to the most WanGP has needed for the model it is running --
# kept a model at a time, across Forge's starts (:data:`PEAKS_FILE`) -- so that
# WanGP's growth from step to step within one video is never a reason to move.
#
# The switch to Shared is made when Mini Paint's bridge says a run is about to
# take the card (``minipaint_neo.wangp.starts``), before WanGP loads anything:
# the server is stopped at once, a reply being written included, and the reply
# is written again, the same request with the same seed, once the server is back
# in Shared (mc_llm_sessions). The switch back to Full is made the moment WanGP
# has nothing left -- no run, nothing in its queue, nothing of Forge's still
# being prepared for it, and none of Conversation+'s videos waiting -- at the
# end of a reply being written, and the conversation is read again into the
# bigger server at once (``ops.regrow``).

_starts: dict = {"module": None, "unsubscribe": None, "model": "", "aside_at": 0.0, "learning": ""}
_shared_cards: set = set()
"""Cards a server of ours was placed on while WanGP had work: Shared, and grown back
to Full the moment WanGP has none."""

_model_peaks: dict = {}
_model_peaks_read = [False]


def use_starts(module) -> None:
    """Test seam: the module standing in for Mini Paint's starts. None reads it again."""
    unsubscribe = _starts.get("unsubscribe")
    _starts.update({"module": module, "unsubscribe": None, "model": "", "aside_at": 0.0,
                    "learning": ""})
    _shared_cards.clear()
    if callable(unsubscribe):
        try:
            unsubscribe()
        except Exception:
            pass


def _starts_module():
    module = _starts.get("module")
    if module is None:
        try:
            module = importlib.import_module(STARTS_MODULE)
        except Exception:
            return None
    if (getattr(module, "STARTS_VERSION", None) != STARTS_VERSION
            or not callable(getattr(module, "subscribe", None))
            or not callable(getattr(module, "pending", None))):
        return None
    return module


def listen() -> bool:
    """Hear WanGP's runs before they take the card. Once; never raises."""
    if _starts.get("unsubscribe") is not None:
        return True
    if not enabled():
        return False
    module = _starts_module()
    if module is None:
        return False
    try:
        _starts["unsubscribe"] = module.subscribe(_heard_from_wangp)
        return True
    except Exception:
        logger.debug("Model Chain: could not listen for WanGP's runs", exc_info=True)
        return False


def _plus_videos_waiting() -> int:
    try:
        import mc_plus_jobs

        return int(mc_plus_jobs.videos_waiting())
    except Exception:
        return 0


def busy() -> bool | None:
    """Whether WanGP has work: a run, anything in its queue, a job of Forge's being
    prepared for it, or one of Conversation+'s videos waiting. None when nobody can
    say (an older Mini Paint, a WanGP not heard yet)."""
    if _plus_videos_waiting() > 0:
        return True
    module = _starts_module()
    if module is None:
        return None
    try:
        found = module.pending()
    except Exception:
        return None
    if not isinstance(found, dict):
        return None
    if found.get("busy") is True:
        return True
    if found.get("busy") is False and found.get("known") is True:
        return False
    return None


def _peaks_path():
    import mc_llm_paths

    return mc_llm_paths.data_root() / PEAKS_FILE


def _read_model_peaks() -> None:
    if _model_peaks_read[0]:
        return
    _model_peaks_read[0] = True
    try:
        import json

        found = json.loads(_peaks_path().read_text(encoding="utf-8"))
        if isinstance(found, dict):
            for key, value in found.items():
                if isinstance(key, str) and isinstance(value, int) and value > 0:
                    _model_peaks[key] = value
    except Exception:
        pass


def _model_key(uuid: str, model: str) -> str:
    return f"{_key(uuid)}|{model}"


def model_peak(uuid: str, model: str) -> int:
    """The most WanGP has been seen holding on this card for ``model``, or 0."""
    if not model:
        return 0
    with _state_lock:
        _read_model_peaks()
        return int(_model_peaks.get(_model_key(uuid, model), 0))


def _note_model_peak(uuid: str, model: str, others: int) -> None:
    if not model or others <= 0:
        return
    key = _model_key(uuid, model)
    with _state_lock:
        _read_model_peaks()
        if others <= int(_model_peaks.get(key, 0)):
            return
        _model_peaks[key] = int(others)
        kept = dict(_model_peaks)
    try:
        import json

        path = _peaks_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(kept, indent=1, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
    except Exception:
        logger.debug("Model Chain: could not keep WanGP's peaks", exc_info=True)


def shared_cap(seen: "Observation", found: "Presence") -> int:
    """What ours may hold while WanGP has work: the card, less the most WanGP has needed
    for the model it runs (else the most it has needed this session), less the reserve."""
    model = str(_starts.get("model") or "")
    if model and model == _starts.get("learning"):
        # A model WanGP had never been watched running here when this run began: nothing
        # says what it needs, so it has the whole card for this run, and the peak it
        # reaches is kept for every run of it after.
        return 0
    peak = model_peak(found.uuid, model) or seen.peak
    return max(seen.total - max(peak, seen.others) - reserve_bytes(), 0)


def stepped_aside_since(moment: float) -> bool:
    """Whether a server of ours was stopped for a WanGP run at or after ``moment``
    (``time.monotonic()``): a reply that began before it lost its server for WanGP, and
    is written again once (mc_llm_sessions)."""
    return float(_starts.get("aside_at") or 0.0) >= float(moment)


def _heard_from_wangp(event: dict) -> None:
    """Mini Paint's word of a run about to take the card, or of WanGP busy or idle."""
    kind = str((event or {}).get("kind") or "")
    if kind == "start":
        model = str(event.get("model") or "")[:120]
        _starts["model"] = model
        found = presence()
        if model and not model_peak(found.uuid, model) and _starts.get("learning") != model:
            _starts["learning"] = model
        _make_room_for_a_run()
    elif kind == "idle":
        # A run watched from its start to its end: its model's peak is on record now.
        _starts["learning"] = ""
        _grow_back()


def _make_room_for_a_run() -> None:
    """Stop every server of ours on WanGP's card that holds more than Shared leaves --
    at once, a reply being written included. The run waits for this, for seconds."""
    found = presence(fresh=True)
    for card, settings in _our_cards():
        if not is_wangps_card(card, settings, found):
            continue
        seen = observe(card, found)
        if seen is None:
            continue
        cap = shared_cap(seen, found)
        if seen.ours <= cap:
            _shared_cards.add(card)
            continue
        _starts["aside_at"] = time.monotonic()
        model = str(_starts.get("model") or "")
        _release(seen, (f"WanGP is about to start a run{f' of {model}' if model else ''} on GPU "
                        f"{seen.card}, so the language model moves to its shared size "
                        f"({cap / _GB:.1f} GB) before WanGP needs the card"))


def _grow_back() -> None:
    """WanGP has nothing left to do: a server of ours placed while it had work is stopped,
    unless a reply is being written (the watch asks again after it), and the conversation
    is read again into a server sized for the whole card."""
    if busy() is not False or not _shared_cards:
        return
    found = presence(fresh=True)
    for card, settings in _our_cards():
        if card not in _shared_cards or not is_wangps_card(card, settings, found):
            continue
        if _answering_on(card, settings):
            continue
        _shared_cards.discard(card)
        seen = observe(card, found)
        if seen is None or seen.cap_now <= seen.ours + reserve_bytes():
            continue
        if _release(seen, "WanGP has nothing left to do, so the language model takes the "
                          "whole card again") > 0:
            try:
                import mc_llm_conversation_ops as ops

                ops.regrow()
            except Exception:
                logger.debug("Model Chain: could not read the conversation again", exc_info=True)



# --------------------------------------------------------------------------- #
# The ceiling: what WanGP leaves on its card
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Observation:
    """One reading of WanGP's card, in the terms the ceiling is decided in."""

    card: int
    free: int
    total: int
    ours: int
    """What llama-servers of ours hold on the card, from the register."""
    others: int
    """What everything else holds: WanGP, the driver, the desktop."""
    peak: int
    """The most ``others`` has been this session while WanGP was running."""
    cap: int
    """What ours may hold in total: the card, less the peak, less the reserve."""
    floor: int = 0
    """The least ``others`` has been this session: WanGP at rest, as far as seen."""
    rested: int = -1
    """The least ``others`` had been *before* this reading, or -1 when this is the
    first: what tells WanGP grown into the reserve from the reserve filled by
    something of ours (:func:`_ours_filled_it`), which a floor that includes
    this very reading cannot."""
    grown: int = 0
    """How much of ``ours`` the register does not know of: what the card holds above
    WanGP at rest while WanGP rests, by no more than :data:`GROWTH_TOLERANCE`, counted
    as ours by :func:`observe`. ``ours - grown`` is what the server was placed to hold."""

    @property
    def cap_now(self) -> int:
        """What ours may hold against WanGP as it is now: the card, less what it
        holds, less the reserve. A server that steps aside is sized to this."""
        return max(self.total - self.others - reserve_bytes(), 0)


_peaks: dict = {}
"""Per WanGP card (by UUID key), the most it has been seen holding."""

_floors: dict = {}
"""Per WanGP card (by UUID key), the least it has been seen holding.

What WanGP is likely to give back once it is idle: a start that steps aside
(:func:`steps_aside`) waits for WanGP only when the card at this floor would
hold it, and is refused at once when not even that would."""

_learned: set = set()
"""Cards whose WanGP has been watched through a generation, or has squeezed us.

Until a card is here its peak is a reading of an idle WanGP, and a generation
starting there is met by giving the whole card back rather than by trusting a
number that has never been tested. See :func:`_squeeze`.
"""

_said: dict = {}
"""The last ceiling reported per card, so the console hears a change and not a loop."""

_overfill_said: set = set()
"""``(card, kind)`` for every overfill of ours already said in the log, so it is said once."""

_state_lock = threading.Lock()


def forget() -> None:
    """Drop the learned peaks and the cached presence. For tests and a settings reset."""
    with _state_lock:
        _peaks.clear()
        _floors.clear()
        _learned.clear()
        _said.clear()
        _overfill_said.clear()
        _model_peaks.clear()
        _model_peaks_read[0] = False
    _starts.update({"model": "", "aside_at": 0.0, "learning": ""})
    _shared_cards.clear()
    forget_presence()


def _key(uuid: str) -> str:
    try:
        import mc_memory

        return mc_memory._uuid_key(uuid) or "?"
    except Exception:
        return "?"


def _note_peak(uuid: str, others: int) -> int:
    key = _key(uuid)
    with _state_lock:
        peak = max(int(_peaks.get(key, 0)), int(others))
        _peaks[key] = peak
        return peak


def _note_floor(uuid: str, others: int) -> int:
    key = _key(uuid)
    with _state_lock:
        known = _floors.get(key)
        floor = int(others) if known is None else min(int(known), int(others))
        _floors[key] = floor
        return floor


def _learn(uuid: str) -> None:
    with _state_lock:
        _learned.add(_key(uuid))


def learned(uuid: str) -> bool:
    with _state_lock:
        return _key(uuid) in _learned


def _reading(card: int) -> tuple[int, int]:
    """``(free, total)`` on physical card ``card`` as the driver reports, or zeros."""
    try:
        free = int(mc_broker.device_free_vram_bytes(card))
    except Exception:
        free = 0
    try:
        import mc_memory

        total = int(mc_memory.physical_total_vram_bytes(card))
    except Exception:
        total = 0
    return max(free, 0), max(total, 0)


def observe(card, found: Presence | None = None) -> Observation | None:
    """Read WanGP's card and file its peak. None when the card cannot be read.

    ``ours`` is what the register and the LLM reclaimer say is ours on this
    card, so a server of ours already there is not mistaken for WanGP growing
    -- and, the other way round, a server that is mid-start and undeclared
    would be; which is why the watch reads only after a start has declared.
    """
    if card is None:
        return None
    found = found if found is not None else presence()
    try:
        index = int(card)
    except (TypeError, ValueError):
        return None
    free, total = _reading(index)
    if total <= 0:
        return None
    ours = max(int(mc_broker.held_bytes(mc_broker.FAMILY_LLM, card=index)), 0)
    # A speech guest is not WanGP either. It is on this card only by a lease
    # Mini Paint granted while WanGP was held (mc_turns), and counting its
    # eighteen gigabytes as WanGP's would file them as WanGP's *peak*: the
    # language model's ceiling here would then stay that much lower for the rest
    # of the session, long after the guest had gone.
    guests = max(int(mc_broker.held_bytes(mc_broker.FAMILY_VOICE, card=index)), 0)
    # Nor is a server of ours placed off the card: what it still holds here (its CUDA
    # context and the buffers llama.cpp keeps for the card) is nothing a release gives
    # back, so it is not in ``ours``, and it is not WanGP's. Filed as WanGP's, it made the
    # user's idle WanGP 3.2 GB for the rest of the session (2026-12-12; WanGP held 1.0).
    away = _off_card(index)
    others = max(total - free - ours - guests - away, 0)
    with _state_lock:
        rested = _floors.get(_key(found.uuid))
    grown = 0
    if (ours > 0 and rested is not None and found.generating is not True
            and int(rested) < others <= int(rested) + GROWTH_TOLERANCE):
        # Grown while WanGP rests, by no more than an idle WanGP moves: with a server of
        # ours on the card that is ours -- a buffer llama.cpp allocated after its start
        # was measured, the vision encoder's at a message's first picture -- as
        # :func:`_ours_filled_it` already reads it. Counted as ours, it is never filed as
        # WanGP's peak, which would hold the language model's ceiling down for the rest
        # of the session and stop the server again a tick later for a "remembered" WanGP
        # that never existed.
        grown = others - int(rested)
        ours += grown
        others = int(rested)
    peak = _note_peak(found.uuid, others)
    floor = _note_floor(found.uuid, others)
    if found.generating is True or _starts.get("model") and busy() is True:
        _note_model_peak(found.uuid, str(_starts.get("model") or ""), others)
    cap = max(total - max(peak, others) - reserve_bytes(), 0)
    return Observation(index, free, total, ours, others, peak, cap, floor,
                       -1 if rested is None else int(rested), grown)


def steps_aside(configuration) -> bool:
    """Whether a server of ``configuration`` steps off WanGP's card when WanGP
    needs it, rather than keeping to what WanGP has never needed.

    A long required context (:mod:`mc_llm_model_settings`): one that may not
    shrink and is long enough that it never goes to system RAM block by block.
    See the module docstring's last mechanism.
    """
    try:
        import mc_llm_model_settings as settings

        return (settings.required(configuration)
                and int(getattr(configuration, "context_size", 0) or 0)
                >= settings.SIDE_CACHE_FROM)
    except Exception:
        return False


def room_at_rest(card, configuration=None) -> int:
    """What ours could hold on ``card`` with WanGP at rest -- the card, less the
    least WanGP has been seen holding, less the reserve -- or -1 when WanGP is not
    running there (the setting off, no Mini Paint, another card)."""
    if card is None or not enabled():
        return -1
    found = presence()
    if not found.running or not is_wangps_card(card, configuration, found):
        return -1
    seen = observe(card, found)
    if seen is None:
        return -1
    return max(seen.total - seen.floor - reserve_bytes(), 0)


def cap_bytes(card, configuration=None) -> int:
    """What the LLM may hold on ``card`` while WanGP runs there, or -1 when it does not.

    -1 is "not applicable" -- the setting is off, Mini Paint is not here, WanGP
    is not running, or this is not its card -- and every caller treats it as
    "no ceiling from here", which is the behaviour every placement had before.
    """
    if card is None or not enabled():
        return -1
    found = presence()
    if not is_wangps_card(card, configuration, found):
        return -1
    seen = observe(card, found)
    if seen is None:
        return -1
    now_busy = busy()
    if now_busy is True:
        # Shared: sized to the most WanGP has needed for the model it runs, so its
        # growth from step to step is never a reason to move.
        _shared_cards.add(int(card))
        return shared_cap(seen, found)
    if now_busy is False and found.generating is not True:
        # Full: WanGP has nothing to do, and the language model is sized to WanGP as
        # it is now; Mini Paint says the moment a run is coming.
        _shared_cards.discard(int(card))
        return seen.cap_now
    if steps_aside(configuration) and found.generating is not True:
        # Sized to WanGP as it is now, and stopped by the watch the moment
        # WanGP grows into the reserve or starts generating: the long required
        # context's side of the bargain. While WanGP is known to generate, the
        # ordinary ceiling, which a million tokens does not fit under, is what
        # makes a start wait for WanGP instead.
        return seen.cap_now
    _say_ceiling(seen, found)
    return seen.cap


def _say_ceiling(seen: Observation, found: Presence) -> None:
    """One console line per change of ceiling, not one per rung of the ladder."""
    step = 256 * 1024 * 1024
    with _state_lock:
        last = _said.get(seen.card)
        if last is not None and abs(last - seen.cap) < step:
            return
        _said[seen.card] = seen.cap
    logger.info("Model Chain: WanGP is running on GPU %d%s — it holds %.1f GB there (peak "
                "%.1f GB this session) and %.1f GB stays free for it, so the LLM may hold "
                "up to %.1f GB of the card's %.1f GB",
                seen.card, " and generating" if found.generating else "",
                seen.others / _GB, seen.peak / _GB, reserve_bytes() / _GB, seen.cap / _GB,
                seen.total / _GB)


# --------------------------------------------------------------------------- #
# The watch: stopping the server when WanGP squeezes it
# --------------------------------------------------------------------------- #


def _squeeze(seen: Observation, found: Presence, began: bool, aside: bool = False,
             answering: bool = False) -> str:
    """Why the server on this card has to go now, or "" when it may stay.

    Two reasons, checked in the order they are urgent:

    1. The server holds more than the ceiling now allows. Two ways that
       happens, said in two ways because they are found in two ways: WanGP
       has grown into the reserve right now -- the room kept for its next
       allocation is being used for one, and the server is what is in the way
       -- or WanGP's *known* peak leaves less than the server holds, because
       the server was placed while WanGP was smaller, or not running, and the
       card has since been seen needing more. One comparison covers both: the
       ceiling is the card less the larger of the two footprints less the
       reserve, so a live squeeze and a remembered one are the same
       arithmetic.
    2. WanGP has just gone from idle to generating and this card's needs have
       never been measured. Its idle footprint is the only peak on record and
       is not a number to bet a generation on, so the whole card is given
       back; once a generation has been watched through, or has squeezed us
       once, the peak is trusted and a server that fits under it stays. A
       server placed while a generation was already running was sized
       against that generation and is not sent away by this rule.

    A server that steps aside (``aside``, :func:`steps_aside`) was sized to
    WanGP as it was, not to its peak, so the first rule reads differently for
    it: it goes when WanGP grows into the reserve now, or when WanGP is known
    to be generating and the server holds more than the ordinary ceiling
    leaves -- it steps off for the generation and comes back after.

    Where the room was filled by ours with WanGP at rest, :func:`_overfilled` says
    whether that stops the server now (``answering``: a reply is being written on the
    card).
    """
    if seen.ours <= 0:
        return ""
    reserve = reserve_bytes()
    if aside:
        if seen.free < reserve:
            if _ours_filled_it(seen):
                return _overfilled(seen, reserve, answering,
                                   found.generating is True)
            return (f"WanGP has grown into the {reserve / _GB:.1f} GB kept for it on GPU "
                    f"{seen.card} ({seen.free / _GB:.1f} GB free), so the language model "
                    f"steps off the card until WanGP is idle")
        if found.generating is True and seen.ours > seen.cap:
            return (f"WanGP is generating on GPU {seen.card}, and the language model's "
                    f"required context needs more of the card than WanGP leaves while it "
                    f"does, so it steps off the card until WanGP is idle")
        if began and not learned(found.uuid):
            return (f"WanGP has started generating on GPU {seen.card} and how much it needs "
                    f"there has not been measured yet, so the LLM gives it the whole card")
        return ""
    if seen.ours > seen.cap:
        if seen.free < reserve:
            if _ours_filled_it(seen):
                return _overfilled(seen, reserve, answering,
                                   found.generating is True)
            return (f"WanGP has grown into the {reserve / _GB:.1f} GB kept for it on GPU "
                    f"{seen.card} ({seen.free / _GB:.1f} GB free)")
        if seen.ours - seen.grown <= seen.cap:
            # Over the ceiling only by what the server took after it was placed, with
            # WanGP at rest and its whole reserve still free: nothing of WanGP's is short
            # of room, and WanGP's peak has not moved since the server was placed under
            # it. Filed as WanGP's, as it was before 2026-12-12, the same bytes raised
            # that peak and stopped the server here a tick later.
            return ""
        return (f"WanGP's peak on GPU {seen.card} ({seen.peak / _GB:.1f} GB) leaves the LLM "
                f"{seen.cap / _GB:.1f} GB there and it holds {seen.ours / _GB:.1f} GB")
    if began and not learned(found.uuid):
        return (f"WanGP has started generating on GPU {seen.card} and how much it needs "
                f"there has not been measured yet, so the LLM gives it the whole card")
    return ""


GROWTH_TOLERANCE = 512 * 1024 * 1024
"""How far above its least WanGP may sit and still not have grown.

An idle WanGP's footprint moves by a few hundred megabytes as its page and its
allocator come and go; a generation moves it by gigabytes."""


def _ours_filled_it(seen: Observation) -> bool:
    """Whether the room kept for WanGP is gone with WanGP no bigger than at rest.

    Then WanGP did not take it: what holds the card is ours, holding more than
    it was placed to. With no reading before this one there is no rest to
    compare with, and only a WanGP holding next to nothing is known not to have
    grown: one holding gigabytes is WanGP's, as it always was.

    From the user's 5090 (2026-12-06): a million-token start whose own buffers
    came to more than the card had free -- the driver put the rest in shared
    system memory, the card read 0.3 GB free, and the watch said
    "WanGP has grown into the 2.0 GB kept for it" about a WanGP that was idle
    -- and stopped the server mid-reply, for the next message to start the same
    placement again.
    """
    return seen.others <= max(seen.rested, 0) + GROWTH_TOLERANCE


OVERFILL_LEFT = 0.5
"""The share of WanGP's reserve an overfill of ours has to leave free for the server to
stay while WanGP rests.

The reserve is room for WanGP's next allocation, and the watch reads the card every
:data:`WATCH_SECONDS`: a WanGP that starts to grow is seen within a tick and the server
stops then, by the other rule (:func:`_squeeze`). Half of it still free is room for that
tick. On the user's 5090 (2026-12-12) a reply's first picture took 0.1 GB more than the
start had measured, left WanGP -- idle, with no model loaded -- 1.9 GB of its 2.0, and the
server was stopped in the middle of the reply and started again elsewhere: "If the model
does not change, and the LLM is running on my 5090, there should have been no reloading."
"""


def _overfilled(seen: Observation, reserve: int, answering: bool = False,
                generating: bool = False) -> str:
    """Why an overfill of ours stops the server now, or "" when it may stay.

    Only ever asked while WanGP is no bigger than at rest (:func:`_ours_filled_it`): the
    room is ours to give back. While WanGP is not known to be generating
    (``generating``), nothing of WanGP's is waiting for it, so the server stays while it
    leaves WanGP half its reserve (:data:`OVERFILL_LEFT`), and while a reply is being
    written (``answering``): stopping a server mid-reply loses the reply, and the next
    tick after it is soon enough for a WanGP that is not asking. While WanGP generates,
    the reserve is its working room and the server steps off as it always did; WanGP
    growing into the room is the other rule, and stops the server at once, reply or not.
    """
    if generating:
        return _overfill_reason(seen, reserve)
    if seen.free >= reserve * OVERFILL_LEFT:
        _say_overfill(seen, reserve, "kept")
        return ""
    if answering:
        _say_overfill(seen, reserve, "reply")
        return ""
    return _overfill_reason(seen, reserve)


def _overfill_reason(seen: Observation, reserve: int) -> str:
    return (f"the language model holds more of GPU {seen.card} than it was placed to, "
            f"leaving {seen.free / _GB:.1f} GB of the {reserve / _GB:.1f} GB kept for WanGP "
            f"(WanGP itself holds no more than at rest), so it steps off the card and the "
            f"next start is placed by what this one really took")


def _say_overfill(seen: Observation, reserve: int, kind: str) -> None:
    """Say once a card (and a kind) that an overfill of ours was left where it is."""
    with _state_lock:
        if (seen.card, kind) in _overfill_said:
            return
        _overfill_said.add((seen.card, kind))
    if kind == "reply":
        logger.info("Model Chain: the language model holds more of GPU %d than it was placed "
                    "to and leaves WanGP %.1f GB of the %.1f GB kept for it; WanGP is at rest "
                    "and a reply is being written, so the server is looked at again when the "
                    "reply ends", seen.card, seen.free / _GB, reserve / _GB)
        return
    logger.info("Model Chain: the language model holds more of GPU %d than it was placed to "
                "and leaves WanGP %.1f GB of the %.1f GB kept for it; WanGP is at rest, so the "
                "server stays where it is", seen.card, seen.free / _GB, reserve / _GB)


def _our_cards() -> list:
    """``(card, configuration)`` for every running server of ours holding VRAM on a card."""
    reclaimer = mc_broker._reclaimer(mc_broker.FAMILY_LLM)
    running = getattr(reclaimer, "running", None)
    if not callable(running):
        return []
    found = []
    try:
        servers = list(running())
    except Exception:
        logger.debug("Model Chain: could not list the running llama-servers", exc_info=True)
        return []
    for server in servers:
        try:
            settings = server.configuration()
            if not getattr(settings, "uses_cuda_compute", False):
                continue
            card = getattr(server, "_card", None)
            if card is None:
                card = int(getattr(settings, "gpu_index"))
            if int(server.resident_bytes(card=card) or 0) <= 0:
                continue
        except Exception:
            logger.debug("Model Chain: could not ask a llama-server which card it holds",
                         exc_info=True)
            continue
        found.append((int(card), settings))
    return found


def _off_card(card: int) -> int:
    """What the upscaler's process holds on ``card``, and what servers of ours placed off ``card`` still hold on it (their CUDA context and
    the buffers llama.cpp keeps there), from each server's ``off_card_bytes``."""
    try:
        servers = list(mc_broker._reclaimer(mc_broker.FAMILY_LLM).running())
    except Exception:
        servers = []
    held = 0
    for server in servers:
        try:
            held += int(server.off_card_bytes(card=card) or 0)
        except Exception:
            continue
    try:
        import mc_winky_runtime

        # Nor is the upscaler's process WanGP, for the half minute it stays after a picture.
        held += int(mc_winky_runtime.held_bytes(card))
    except Exception:
        pass
    return held


def _upscaling_on(card: int) -> bool:
    """Whether a picture is being upscaled on ``card`` this second: what it holds then is not
    measured yet, so the card is read on the next tick."""
    try:
        import mc_winky_queue

        return mc_winky_queue.on_card(card)
    except Exception:
        return False


def _answering_on(card: int, settings=None) -> bool:
    """Whether the language model is writing on ``card`` now: a turn of its holds the
    card's processor (a reply, its read of the conversation, a cache update). The domain is
    the server's own when its settings are known, so it compares by the card's UUID as the
    turn's does. False when it cannot be told, which is the watch as it was."""
    domain = None
    if settings is not None:
        try:
            import mc_llm_runtime

            domain = mc_llm_runtime.execution_domain(settings)
        except Exception:
            domain = None
    try:
        if domain is None:
            domain = mc_broker.cuda_execution(card)
        return any(found.family == mc_broker.FAMILY_LLM and found.domain.conflicts_with(domain)
                   for found in mc_broker.active_workloads())
    except Exception:
        logger.debug("Model Chain: could not tell whether a reply is being written",
                     exc_info=True)
        return False


def _release(seen: Observation, reason: str) -> int:
    """Stop every server of ours on the card, for WanGP. Returns bytes freed."""
    released = mc_broker._release(mc_broker.FAMILY_LLM, seen.ours, reason, sweep=True,
                                  card=seen.card)
    if released.freed > 0:
        mc_broker.note(mc_broker.FAMILY_LLM,
                       f"stopped llama-server on GPU {seen.card} for WanGP — {reason}; the "
                       f"weights stay warm in the system page cache, and the next request "
                       f"places again against what WanGP now leaves")
    else:
        logger.info("Model Chain: llama-server on GPU %d could not be stopped for WanGP — %s",
                    seen.card, reason)
    return int(released.freed)


class Watch:
    """Reads WanGP's card while a server of ours is on it, and stops that server when it must.

    One thread, started when a server is handed out and ending itself when
    nothing of ours holds VRAM on any card. :meth:`tick` is the whole of the
    decision and takes no thread, so a test drives it directly.
    """

    def __init__(self, sleep=time.sleep) -> None:
        self._sleep = sleep
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._last_generating: bool | None = None
        self.releases = 0
        self.ticks = 0

    @property
    def watching(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def arm(self) -> bool:
        """Start the watch if there is a WanGP to watch for. Returns whether one is up."""
        if not enabled():
            return False
        listen()
        if not presence().available:
            return False
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            self._thread = threading.Thread(target=self._run, name="mc-wangp-watch",
                                            daemon=True)
            self._thread.start()
        return True

    def _run(self) -> None:
        try:
            while True:
                try:
                    outcome = self.tick()
                except Exception:
                    logger.debug("Model Chain: the WanGP watch failed a tick", exc_info=True)
                    outcome = KEPT
                if outcome == STOP:
                    return
                self._sleep(WATCH_SECONDS)
        finally:
            with self._lock:
                self._thread = None

    def tick(self) -> str:
        """One reading of every card of ours that is WanGP's. See :func:`_squeeze`."""
        self.ticks += 1
        if not enabled():
            return STOP
        found = presence(fresh=True)
        if not found.available:
            return STOP
        ours = _our_cards()
        if not ours:
            # Nothing of ours holds a card, so there is nothing to protect
            # WanGP from. The next start arms the watch again.
            self._last_generating = None
            return STOP
        if not found.running:
            # WanGP is off. Its card is the LLM's to keep; the watch stays up
            # only so that WanGP starting is noticed on the next tick.
            self._last_generating = None
            return KEPT
        # Idle to generating, and only that: a card first seen with a
        # generation already on it was placed against that generation's
        # footprint, which is the measurement rule 3 is waiting for.
        began = found.generating is True and self._last_generating is False
        ended = found.generating is False and self._last_generating is True
        self._last_generating = found.generating
        if ended:
            # A generation was watched from start to finish, and its peak is
            # on record: from here on that number is trusted.
            _learn(found.uuid)
        outcome = KEPT
        # Full again once WanGP has nothing to do, if a reply held it back.
        _grow_back()
        for card, settings in ours:
            if not is_wangps_card(card, settings, found) or _upscaling_on(card):
                continue
            seen = observe(card, found)
            if seen is None:
                continue
            now_busy = busy()
            if now_busy is True and seen.ours > shared_cap(seen, found):
                # WanGP has work and the server holds more than Shared leaves (a run
                # Mini Paint could not announce): it goes now, reply or not.
                _starts["aside_at"] = time.monotonic()
                if _release(seen, f"WanGP has work on GPU {seen.card}, so the language model "
                                  f"moves to its shared size") > 0:
                    self.releases += 1
                    outcome = RELEASED
                continue
            reason = _squeeze(seen, found, began,
                              aside=steps_aside(settings) or now_busy is False,
                              answering=_answering_on(card, settings))
            if not reason:
                continue
            if _release(seen, reason) > 0:
                self.releases += 1
                _learn(found.uuid)
                outcome = RELEASED
        return outcome


_watch = Watch()


def watch() -> bool:
    """Arm the watch for a server that has just been handed out. Never raises."""
    try:
        return _watch.arm()
    except Exception:
        logger.debug("Model Chain: could not start the WanGP watch", exc_info=True)
        return False


# --------------------------------------------------------------------------- #
# Threads: leaving WanGP the processor
# --------------------------------------------------------------------------- #


def touches_the_processor(configuration, placement) -> bool:
    """Whether this placement runs any of the model's arithmetic on the processor.

    A full offload does not, whatever the card; everything else does -- a
    processor placement outright, a partial offload for the blocks it left
    behind, and an expert spill for the experts it moved, which are most of
    the weights. An Intel GPU placement is unified memory and is left alone.
    """
    if getattr(placement, "uma", False):
        return False
    if not getattr(placement, "on_gpu", True):
        return True
    if int(getattr(placement, "gpu_layers", mc_llm_context.ALL_LAYERS)) != mc_llm_context.ALL_LAYERS:
        return True
    return int(getattr(placement, "cpu_expert_layers",
                       mc_llm_context.NO_EXPERTS)) != mc_llm_context.NO_EXPERTS


def thread_flags(configuration, placement, supports=None) -> list[str]:
    """``--threads N --threads-batch N`` for a start that will share the processor with WanGP.

    Only while WanGP is running -- on any card, because the processor is the
    machine's -- only for a placement that touches the processor at all, and
    only in the spelling this build advertises. ``supports`` is asked per
    flag; by default it is :func:`mc_llm_runtime.runtime_supports` for the
    configured build.
    """
    if not enabled():
        return []
    found = presence()
    if not found.running:
        return []
    if not touches_the_processor(configuration, placement):
        return []
    count = thread_count()
    if count <= 0:
        return []
    if supports is None:
        import mc_llm_runtime

        def supports(flag, configuration=configuration):
            return mc_llm_runtime.runtime_supports(flag, configuration)

    flags: list[str] = []
    for flag in (THREADS_FLAG, THREADS_BATCH_FLAG):
        try:
            if supports(flag):
                flags += [flag, str(count)]
        except Exception:
            logger.debug("Model Chain: could not ask whether the build takes %s", flag,
                         exc_info=True)
    if flags:
        logger.info("Model Chain: WanGP is running, so this placement — which runs part of "
                    "the model on the processor — is held to %d threads to leave WanGP the "
                    "rest of the cores", count)
    return flags


# --------------------------------------------------------------------------- #
# Saying so
# --------------------------------------------------------------------------- #


def holds(card) -> bool:
    """Whether WanGP is the owner of VRAM on ``card`` that neither family accounts for."""
    if card is None or not enabled():
        return False
    found = presence()
    return is_wangps_card(card, None, found)


def stray_explanation(card) -> str:
    """The stray sentence for a card WanGP is running on, or "" for any other."""
    if not holds(card):
        return ""
    return ("of the card is held by WanGP, which has priority there: the LLM keeps to what "
            "WanGP leaves and is stopped when WanGP needs the room")


def _llm_has_business_on(card, found: Presence) -> bool:
    """Whether a server of ours holds VRAM on ``card``, or is configured to be placed there.

    The panel reads WanGP's card only then. The first driver reading of a card
    from this process costs a CUDA context on it -- hundreds of megabytes of
    the very card this module exists to leave alone -- and a placement on that
    card pays it anyway, so the panel adds nothing; a machine whose language
    model never goes near WanGP's card must not pay it for a status line.
    """
    if card is None:
        return False
    try:
        if mc_broker.held_bytes(mc_broker.FAMILY_LLM, card=int(card)) > 0:
            return True
    except Exception:
        logger.debug("Model Chain: could not ask what the LLM holds on WanGP's card", exc_info=True)
    try:
        import mc_llm_runtime

        configuration = mc_llm_runtime.config()
        return is_wangps_card(mc_llm_runtime.card_of(configuration), configuration, found)
    except Exception:
        logger.debug("Model Chain: could not read the LLM's configured card", exc_info=True)
        return False


def describe() -> str:
    """One sentence for the residency panel, or "" when there is nothing to say."""
    if not enabled():
        return "WanGP: not considered — the setting is off"
    found = presence()
    if not found.available:
        return ""
    if not found.configured:
        return "WanGP: not set up in Mini Paint NEO"
    if not found.running:
        return "WanGP: not running — its card is the LLM's to use in full"
    busy = (" and generating" if found.generating is True
            else " and idle" if found.generating is False else "")
    if not _llm_has_business_on(found.card, found):
        return (f"WanGP: running on {found.where}{busy} — the LLM is neither on its card nor "
                f"configured for it, so nothing here reads that card")
    seen = observe(found.card, found) if found.card is not None else None
    if seen is None:
        return f"WanGP: running on {found.where}{busy} — what it holds could not be read"
    return (f"WanGP: running on {found.where}{busy} — holds {seen.others / _GB:.1f} GB "
            f"(peak {seen.peak / _GB:.1f} GB this session); {reserve_bytes() / _GB:.1f} GB "
            f"stays free for it, so the LLM may hold up to {seen.cap / _GB:.1f} GB there"
            + (f", and holds {seen.ours / _GB:.1f} GB" if seen.ours > 0 else ""))
