"""The llama.cpp runtime, placed by the residency broker.

Section 6 says keep llama.cpp in its own process, and that is what the vendored
``prompt_master.inference`` package already does. This module is the layer
between that process and ModelSwitch's memory policy. Its whole job is to
answer one question before every load:

    given what is on the card right now, and what the user asked for, where
    does this model actually go?

and then to say out loud what it decided, because section 13 forbids quietly
reducing context or quality-critical settings without reporting the change.

Why a separate process is the right shape here
----------------------------------------------
It is an ownership boundary, not an implementation detail. llama.cpp allocates
CUDA memory that PyTorch does not know about and cannot move, so the only
reliable way to hand VRAM back to Forge is to end the process that holds it.
That is a crude mechanism, and it is also an *honest* one: when this module
tells the broker it freed 14 GB, the 14 GB is genuinely gone rather than
cached somewhere by an allocator.

The warm layer, for a model in another process
----------------------------------------------
Section 7.2 asks that the intent of a warm tier survive even where the
mechanism differs, and for llama.cpp it differs completely: there is no
"move these weights to system RAM" call to make. What there is instead is the
operating system's page cache. llama.cpp reads a GGUF through ``mmap``, so
after one load the file's pages are resident in system RAM, and stopping the
server does not evict them. A restart then reads from RAM at memory bandwidth
rather than from disk -- which is the warm tier, arrived at by a different
road. Nothing here has to do anything to get it except *not* do the one thing
that would lose it, which is to thrash the machine's RAM so hard the kernel
drops the pages. That is why :func:`release` prefers stopping the server to
reloading it somewhere else.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mc_broker
import mc_gguf
import mc_llm_accel
import mc_llm_control_vector
import mc_llm_context
import mc_llm_model_settings
import mc_llm_paths
import mc_llm_prompt_ram
import mc_llm_slot_cache
import mc_llm_state
import mc_llm_template
import mc_llm_thinking
import mc_llm_vision

if TYPE_CHECKING:
    from prompt_master.models.managed_profiles import ManagedProfile

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

_GB = 1024**3
_MB = 1024**2

OPT_RELEASE = "model_chain_llm_release"

RELEASE_STOP = "stop"
RELEASE_SYSTEM_RAM = "system_ram"

RELEASE_MODES = (
    (RELEASE_STOP, "Stop llama-server — releases all VRAM; weights stay warm in the page cache"),
    (RELEASE_SYSTEM_RAM, "Keep it running in system RAM — slower inference, no reload"),
)

RELEASE_LOCK_TIMEOUT = 30.0
"""Seconds :meth:`Runtime.release` waits for the runtime lock before giving up.

Long enough to outlast anything but a model load, short enough that a wedged
one delays a generation rather than joining it. See the note in ``release``.
"""

CLIENT_NOW_SECONDS = 0.25
"""Seconds :meth:`Runtime.client_now` waits for the runtime lock before answering None:
long enough for anything quick the lock is held for, far shorter than a model's start.
"""

CLIENT_NOW_MEMORY = 2.0
"""Seconds after :meth:`Runtime.client_now` found the lock held for which it does not wait
for it again: a start is most likely still under way, and one page drawn asks more than
once."""

HOST_RAM_READ_TIMEOUT = 1.0
"""Seconds :meth:`Runtime.host_ram_bytes` waits for the runtime lock before
answering zero.

Much shorter than :data:`RELEASE_LOCK_TIMEOUT`, because this is a *reading* and
not a reclaim. A release that gives up costs an eviction that did not happen; a
reading that gives up costs a log line one clause and a reclaim decision that
errs towards stopping nothing. Neither is worth an image generation standing
still for the length of a model load, and the reason it cannot simply block is
in the method itself.
"""

MINIMUM_CONTEXT = 2048
"""The floor placement negotiation will shrink context to.

Below this the LLM is not usefully a chat model any more -- a system prompt and
one image already spend a good part of it -- so a placement that would need to
go lower is reported as not fitting rather than silently made useless.
"""


class NotConfigured(RuntimeError):
    """No model has been chosen yet. The panel offers setup rather than an error."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Config:
    """What the installation is set up to run, from the state file and prefs."""

    runtime: Path | None
    model: Path | None
    mmproj: Path | None
    gpu_index: int
    device: str
    gpu_layers: str
    context_size: int
    context_mode: str
    context_buffer_gb: float
    kv_type_k: str
    kv_type_v: str
    quantization: str = ""
    device_name: str = ""
    gpu_uuid: str = ""
    """The card's UUID, recorded at setup beside ``gpu_index``.

    The identity that survives renumbering, and the reason this field exists:
    ``gpu_index`` is ``nvidia-smi``'s number for the card, Forge's device index
    is the CUDA runtime's, and the two namespaces are not the same. Comparing
    them as though they were is how a 5090's language model came to be judged
    against a 3090's image plan. See :func:`shares_the_image_card`.
    """
    expert_minimum: bool = False
    """Whether this card was chosen for Mixed Minimum rather than Aggressive.

    The two share ``mode`` deliberately -- see ``mc_llm_setup.minimum_device``
    -- so this is the only thing that tells them apart, and all it changes is
    where the placement ladder starts: Aggressive from every layer, Minimum
    from every expert already in system RAM.
    """

    gpu_name: str = ""
    """``nvidia-smi``'s name for the card, e.g. "NVIDIA GeForce RTX 5090".

    Beside :attr:`device_name` rather than replacing it, because they come from
    different places and only one of them is comparable. ``device_name`` is
    llama.cpp's own device string and carries a snapshot of that moment's free
    VRAM inside it; this is the driver's name for the hardware, in the same
    form ``torch.cuda.get_device_name`` returns -- which is what makes the two
    halves of the machine able to recognise the same card.
    """

    @property
    def card_name(self) -> str:
        """The card's model name for comparison, from whichever field has one."""
        name = self.gpu_name or self.device_name
        head, _, _ = str(name or "").partition(" (")
        return head.strip()
    mode: str = "gpu"
    source: str = "manual"
    """``"managed"`` when the model came from the catalogue, ``"manual"`` when
    the user pointed at a GGUF themselves. See :mod:`mc_llm_managed_models`."""
    managed_id: str = ""
    accelerator: str = "auto"
    memory_priority: str = "cooperative"
    """The two performance axes, resolved for this role. See :mod:`mc_llm_accel`.

    On the configuration rather than passed per call because they are settings
    like every other field here -- and because a change to either has to
    invalidate a warm server, which is a question :func:`_identity` answers by
    reading this object and nothing else.
    """
    compute_backend: str = ""
    """``cuda``, ``sycl`` or ``cpu`` as the state file recorded it, or ``""``.

    Empty for every state file written before Intel devices existed, and for
    a configuration built by hand. :attr:`backend` resolves it either way, so
    nothing reads this field directly.
    """
    profile: "ManagedProfile | None" = None
    """The hidden quality profile in force, or ``None`` on a manual install.

    Not a settings object: everything in it was decided when the catalogue
    entry was written, and it is here rather than in the preferences file
    because it belongs to *the model* rather than to the installation. A
    manual install has none, which is what leaves the Settings page in charge
    of context and cache types exactly as it was before the catalogue existed.
    """
    asked_context: int = 0
    """A context a request asked for that is not the model's own, or 0: Learn's
    conversation's (:mod:`mc_plus_learn`; 2026-12-12: "the token limit for that chat is
    different than the token limit for my normal conversation and the conversation+
    mode"). Set by :func:`sized` alone. Part of :func:`_identity`, so such a start is
    always one of its own -- never the model's own start, even at the same number of
    tokens -- and :meth:`Runtime.stop_asked` stops it when that conversation closes."""

    @property
    def profile_id(self) -> str:
        return getattr(self.profile, "profile_id", "") if self.profile is not None else ""

    def __post_init__(self) -> None:
        """The mode has the last word on where the weights go.

        Mixed mode *is* "no resident layers": the card is named on ``--device``
        and given the work llama.cpp can hand it, and the weights stay in
        system RAM. A state file that says ``mixed`` and also carries a layer
        count is not describing two settings to be reconciled -- it is
        describing one setting written twice, once wrongly, and the mode is the
        half the user chose in the menu. Settling it here, once, is what stops
        a mixed install from being started as a full offload by whichever
        reader did not think to look at the mode: the layer count every one of
        them reads is already the right one.
        """
        from prompt_master.core.models import CPU_MODE, MIXED_MODES, normalise_mode
        from prompt_master.inference.device_detection import NO_OFFLOAD

        named = normalise_mode(self.mode)
        if named:
            object.__setattr__(self, "mode", named)
        if named in (*MIXED_MODES, CPU_MODE) and str(self.gpu_layers) != NO_OFFLOAD:
            object.__setattr__(self, "gpu_layers", NO_OFFLOAD)

    @property
    def on_gpu(self) -> bool:
        """Whether model layers are *resident* in VRAM.

        Deliberately not "uses the card" -- see :attr:`uses_cuda_compute`. Both
        mixed modes answer False here and one of them ends up holding layers
        anyway, because what this decides is how the placement is *asked for*:
        a mixed placement asks for nothing and is then given what the ladder
        finds. Every residency figure the plan and the broker reason about is
        measured afterwards rather than read from here.
        """
        from prompt_master.inference.device_detection import CPU_DEVICE, NO_OFFLOAD

        return self.device.casefold() != CPU_DEVICE and str(self.gpu_layers) != NO_OFFLOAD

    @property
    def uses_cuda_compute(self) -> bool:
        """Whether a card is named at all, resident layers or not.

        The other half of what ``on_gpu`` used to be asked to mean. Mixed
        Conservative has no model layers in VRAM and is still a CUDA
        installation: the card is on ``--device``, it takes the operations
        llama.cpp can hand it, and it holds a context and compute buffers. A
        question about the *card* has to be asked here; a question about
        *residency* is ``on_gpu``.
        """
        import mc_llm_sycl

        return self.backend == mc_llm_sycl.BACKEND_CUDA

    @property
    def backend(self) -> str:
        """Which compute backend the device belongs to: ``cuda``, ``sycl`` or ``cpu``.

        The recorded field when there is one, and otherwise exactly what every
        reader used to work out for itself: ``none`` or CPU mode is the
        processor, a ``SYCL`` device token is SYCL, anything else is CUDA. An
        installation set up before the field existed answers the same way it
        always did; see :func:`mc_llm_sycl.resolve_backend`.
        """
        import mc_llm_sycl

        return mc_llm_sycl.resolve_backend(self.compute_backend, self.device, self.mode)

    @property
    def uses_sycl_compute(self) -> bool:
        """Whether the device is an Intel GPU reached through SYCL.

        The third answer to the question ``uses_cuda_compute`` used to answer
        with two. A SYCL placement executes on a GPU that is not a CUDA card,
        so every CUDA rule -- the image plan's budget, the card's free VRAM,
        the reclaim that stops a server to give VRAM back -- must not see it,
        and its memory is host RAM, so every host-RAM rule must.
        """
        import mc_llm_sycl

        return self.backend == mc_llm_sycl.BACKEND_SYCL

    @property
    def configured(self) -> bool:
        return self.model is not None and self.runtime is not None

    @property
    def sees(self) -> bool:
        return self.mmproj is not None


def config(role: str = "") -> Config:
    """Configuration for ``role``. Never raises -- an unconfigured install
    is a state the panel renders, not an exception it handles.

    ``role`` is ``mc_llm_roles.CREATIVE``, ``mc_llm_roles.SPATIAL``, or the
    empty string for the installation's own configuration -- which is what
    Prompt Studio, Conversation, MiniMax and LLM Studio's model loading pass,
    and what a role that has not been split resolves to anyway. See
    :mod:`mc_llm_roles` for why that is inheritance rather than a copy.

    Read in the usual three layers -- the state file, the preferences file, the
    Settings page -- and then, for a managed backbone only, a fourth that wins:
    the hidden profile that came with the catalogue entry. That precedence is
    the feature. Somebody who chose "Gemma 4 12B QAT Balanced" chose a context
    size, two cache types and a chat-template flag along with it, whether or
    not they know that; leaving the Settings page authoritative over those
    would mean a curated backbone ran at whatever the *previous* model happened
    to need, which is the failure this catalogue exists to prevent.

    It reaches exactly as far as the profile's own fields. The device, the
    offload, the residency policy and everything else about this machine are
    untouched -- a profile that pinned a GPU index would be a checked-in file
    making a claim about somebody else's hardware.
    """
    from prompt_master.core.config import read_json

    import mc_llm_roles
    import mc_llm_sycl

    paths = mc_llm_paths.app_paths()
    try:
        state = read_json(paths.state_file)
    except (OSError, ValueError):
        state = {}
    prefs = mc_llm_state.preferences()
    # Layered before anything is read out of either, so every line below is the
    # line it has always been and none of them has to know a role was asked for.
    if mc_llm_roles.named(role):
        overridden = (state, prefs)
        state = mc_llm_roles.layered(role, state, *overridden,
                                     keys=mc_llm_roles.STATE_FIELDS)
        prefs = mc_llm_roles.layered(role, prefs, *overridden,
                                     keys=mc_llm_roles.PREFS_FIELDS)
    source, managed_id, profile = _managed(state)

    def located(key):
        recorded = str(state.get(key) or "")
        if not recorded:
            return None
        try:
            return paths.locate(recorded)
        except ValueError:
            return None

    runtime = None
    recorded_runtime = str(state.get("runtime") or "")
    if recorded_runtime:
        try:
            runtime = paths.contained(recorded_runtime)
        except ValueError:
            runtime = None

    context_size = int(prefs.get("context_size") or state.get("context_size", 8192) or 8192)
    context_mode = str(prefs.get("context_mode", "auto"))
    kv_type_k = str(prefs.get("kv_type_k", "f16"))
    kv_type_v = str(prefs.get("kv_type_v", "f16"))
    kept = _model_settings(located("model"), profile, prefs)
    if kept is not None:
        # The model's own settings (Setup → Context, kept per model): its
        # required context or Automatic, and its cache type. They start as
        # what the installation ran the model with -- a catalogue profile's
        # context and cache types, the old Settings page's for a file of the
        # user's own -- so nothing changes until somebody sets them. See
        # :mod:`mc_llm_model_settings`.
        context_mode = kept.context_mode
        if kept.context is not None:
            context_size = int(kept.context)
        kv_type_k, kv_type_v = kept.cache_type_k, kept.cache_type_v
    elif profile is not None:
        # "fixed" and not "auto": automatic sizing spends whatever VRAM is free
        # on context, and a managed profile's context size is a decision about
        # the workload rather than a number to grow into. Negotiation can still
        # shrink it to make the model fit -- that is a report, not a setting.
        context_size, context_mode = int(profile.context), "fixed"
        kv_type_k, kv_type_v = str(profile.kv_type_k), str(profile.kv_type_v)

    performance = mc_llm_accel.settings(role)

    return Config(
        runtime=runtime,
        model=located("model"),
        mmproj=located("mmproj"),
        gpu_index=int(state.get("gpu_index", 0) or 0),
        device=str(state.get("gpu_device", "CUDA0")),
        gpu_layers=str(state.get("gpu_layers", "all")),
        context_size=context_size,
        context_mode=context_mode,
        context_buffer_gb=float(prefs.get("context_buffer_gb", 4.0) or 0.0),
        kv_type_k=kv_type_k,
        kv_type_v=kv_type_v,
        quantization=str(state.get("quantization", "")),
        device_name=str(state.get("gpu_device_name", state.get("gpu_name", ""))),
        gpu_uuid=str(state.get("gpu_uuid", "")),
        expert_minimum=bool(state.get("expert_minimum", False)),
        gpu_name=str(state.get("gpu_name", "")),
        mode=str(state.get("mode", "gpu")),
        compute_backend=mc_llm_sycl.backend_of_state(state),
        source=source,
        managed_id=managed_id,
        accelerator=performance.accelerator,
        memory_priority=performance.memory_priority,
        profile=profile,
    )


def _model_settings(model, profile, prefs):
    """:func:`mc_llm_model_settings.settings_for`, or None when it cannot answer."""
    if model is None:
        return None
    try:
        return mc_llm_model_settings.settings_for(model, profile=profile, prefs=prefs)
    except Exception:
        logger.debug("Model Chain: could not read this model's own settings", exc_info=True)
        return None


def required(configuration: "Config | None") -> bool:
    """Whether ``configuration``'s context is required: never shrunk to fit.
    See :func:`mc_llm_model_settings.required`."""
    return mc_llm_model_settings.required(configuration)


def sized(configuration: Config, context: int) -> Config:
    """``configuration`` for a request that asks for ``context`` tokens of its own --
    Learn's conversation (:mod:`mc_plus_learn`) -- rather than the model's own context:
    that many tokens, required (never shrunk to fit), with :attr:`Config.asked_context`
    set, so its start is one of its own. ``configuration`` itself for 0."""
    context = int(context or 0)
    if context <= 0:
        return configuration
    return _replaced(configuration, context_size=context, context_mode="fixed",
                     asked_context=context)


def _managed(state: dict) -> tuple:
    """``(source, id, profile)`` for ``state``, and manual defaults on any failure.

    Total, like everything else :func:`config` calls. A registry that will not
    load, a profile this build has never heard of, or a catalogue module that
    cannot be imported at all are every one of them a reason to run the
    recorded GGUF with the installation's own settings and say so in the log --
    never a reason for the panel to fail to draw.
    """
    try:
        import mc_llm_managed_models

        chosen = mc_llm_managed_models.selection(state)
        return chosen.source, chosen.identifier, mc_llm_managed_models.active_profile(chosen)
    except Exception:
        logger.debug("Model Chain: could not read the managed backbone selection",
                     exc_info=True)
        return "manual", "", None


def _release_mode() -> str:
    return mc_broker.resolve(mc_broker.option(OPT_RELEASE, RELEASE_STOP),
                             RELEASE_MODES, RELEASE_STOP)


# --------------------------------------------------------------------------- #
# Placement negotiation (sections 11 and 13)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Negotiation:
    """A placement, and every change made to reach it.

    ``notes`` is not decoration. Section 13: "The app must not quietly reduce
    context or quality-critical settings without reporting what it changed."
    Every branch below that lowers something appends a sentence here, and the
    UI prints them.
    """

    placement: mc_llm_context.Placement
    estimate: mc_llm_context.Estimate
    notes: tuple[str, ...] = ()
    fits: bool = True
    refusal: "ContextRefused | None" = None
    """Why a required context cannot start here, in the words the Setup shows.

    Set only by a negotiation that kept a required context and still found no
    room for it; the start raises it before the running server is stopped."""
    draft_given_up: bool = False
    """Whether the placement left the draft (MTP) context off to fit
    (:func:`_keep_the_context`), so the start leaves MTP's flags off too
    (:func:`_plan_for`). A placement with no draft because the model has no
    draft blocks has given nothing up."""

    @property
    def degraded(self) -> bool:
        return bool(self.notes)


class ContextRefused(RuntimeError):
    """A required context did not fit, and the start was not made.

    The message is the sentence the Setup, the Quick switch and a conversation's
    status line show. ``fits_at`` is the longest context that would fit right
    now, rounded down to 256 tokens, which the Setup offers as a one-time start
    (:func:`mc_llm_model_settings.start_once`); 0 when nothing would.
    """

    def __init__(self, message: str, *, kind: str, required: int, fits_at: int = 0,
                 where: str = "", needed_bytes: int = 0, free_bytes: int = 0):
        super().__init__(message)
        self.kind = kind
        self.required = int(required)
        self.fits_at = int(fits_at)
        self.where = where
        self.needed_bytes = int(needed_bytes)
        self.free_bytes = int(free_bytes)


def projector_bytes(configuration: Config, vision: bool) -> int:
    """What the vision projector will cost the card, or 0 when it is not loaded.

    Read off the file rather than guessed at, plus a quarter for the encoder's
    own working memory -- llama.cpp announces its own worst case for the same
    thing, and for a 26B model's f16 projector that came to 1.3 GB. A
    gigabyte and a third is not a rounding error on a card that is already
    within two of its limit: unaccounted for, it is a gigabyte and a third that
    llama.cpp has to find somewhere, and where it finds it is by leaving part
    of the model in system RAM.
    """
    if not vision or configuration.mmproj is None:
        return 0
    try:
        return int(Path(configuration.mmproj).stat().st_size * 1.25)
    except OSError:
        logger.debug("Model Chain: could not size the vision projector", exc_info=True)
        return 0


def negotiate(configuration: Config | None = None,
              gguf: mc_gguf.Gguf | None = None, *, reclaim: bool = True,
              already_ours: int = 0, extra_reserve: int = 0,
              vision: bool = False,
              expert_floor: int = mc_llm_context.NO_EXPERTS,
              context: int | None = None,
              draft: bool | None = None) -> Negotiation:
    """Decide where the LLM goes, given what is on the card right now.

    ``reclaim=False`` is what the estimator panel passes, and it now makes no
    difference to the answer, because no path through this function moves
    anything: a negotiation that cannot fit shrinks the language model rather
    than evicting a checkpoint. The parameter is kept because callers pass it
    and because "this preview will not touch the card" is worth being able to
    say at the call site -- and it is now true of every call, which is a
    stronger guarantee than the one it used to name.

    ``extra_reserve`` is headroom on top of the global safety margin, and the
    only thing that ever passes it is a start that has already failed: the card
    said it had room, the driver disagreed, and the arithmetic here has no way
    to know that except by being told. See :meth:`Runtime.client`.

    ``already_ours`` is VRAM a llama-server this module started is holding at
    this moment. It is *free* for the purposes of every decision below, because
    a re-placement stops that server before it starts the next one -- and a
    negotiation that leaves it out reads its own footprint as somebody else's
    and places the next server in the gap it left. That is not a rounding
    error: a model resident in 17 GB negotiated against the 5 GB left beside it
    demotes itself to two layers on the card and runs the rest from system RAM,
    on a card that was holding all of it a second earlier. See
    :func:`_free_vram`.

    The ladder, in order, and every rung of it is the LLM giving something up.
    Nothing here asks the image side for anything, in either residency mode or
    for any placement -- see :func:`mc_broker._victim_order`. The VRAM this
    function is spending is the VRAM the image family is not using, and when
    there is none of it the answer is system RAM, not an eviction:

    1. Ask for what the user configured. If it fits in what is already free,
       stop -- nothing moves, which is section 8's rule and the common case
       once the checkpoint and the model are both small enough.
    2. Shrink the context. A cache nobody has filled yet is the cheapest thing
       on the card to give up.
    3. For a mixture-of-experts model, move the experts of as few blocks as
       will cover the shortfall into system RAM. They are most of the weights
       and are consulted two at a time, so this buys back the most VRAM for the
       least speed -- and moving six blocks' worth costs a sixth of what moving
       every block's worth costs.
    4. When that reaches every block anyway, move every expert.
    5. Drop blocks, four at a time, until what is left fits.
    6. Land on zero, which is the whole model in system RAM. Slow, and still an
       answer rather than a failure -- and still faster than the alternative it
       replaced, which was evicting a checkpoint and paying to move it back.

    ``expert_floor`` is a lower bound on rung 3, carried in by a caller whose
    last real start ran out of memory at a smaller one. See
    :data:`EXPERT_RETRY_STEP`.

    ``context`` asks for that many tokens instead of the configured context,
    for a question about another length (the longest that would fit, which a
    refusal offers). A *required* context changes the ladder: it is never
    shrunk, and a placement that still does not fit carries
    :attr:`Negotiation.refusal` -- see :func:`_keep_the_context`.

    ``draft`` is whether the start will decode with the model's own draft
    heads (MTP), whose draft context costs the card memory of its own
    (:func:`mc_llm_context.draft_bytes`). A start passes what its plan says;
    left as None it is read from the configuration's accelerator choice, so a
    preview prices what a start would. A long required context may give the
    draft up (:attr:`Placement.draft <mc_llm_context.Placement.draft>` false on
    the answer), and the start then leaves the MTP flags off.

    A draft that is a model of its own (Muse Glimmer 1.5's) goes next after the
    warm caches, at any length: it is two gigabytes and a cache for a faster
    reply, on a dense model where one block in system RAM costs more speed than
    the draft gives. So a placement that does not fit with it is negotiated again
    without it, from the top. Under Automatic the context gives ground for it
    first (:func:`_shorter_beside_the_draft`).
    """
    configuration = configuration or config()
    if not configuration.configured:
        raise NotConfigured(
            "No local model is configured yet. Choose a GGUF in LLM Studio’s Setup mode."
        )

    described = gguf if gguf is not None else mc_gguf.describe(configuration.model)
    if not getattr(_view, "name", "") and image_yields(configuration):
        return _negotiate_a_turn(configuration, described, reclaim=reclaim,
                                 already_ours=already_ours, extra_reserve=extra_reserve,
                                 vision=vision, expert_floor=expert_floor, context=context,
                                 draft=draft)
    if getattr(_view, "name", "") != "beside pictures" and beside_image(configuration):
        return _negotiate_beside(configuration, described, reclaim=reclaim,
                                 already_ours=already_ours, extra_reserve=extra_reserve,
                                 vision=vision, expert_floor=expert_floor, context=context,
                                 draft=draft)
    wanted = _requested_placement(configuration, described, already_ours, context=context,
                                  draft=draft)
    notes: list[str] = []

    if wanted.uma:
        # Admitted against shared system memory, not against any card: the
        # ladder below spends VRAM the image side is not using, and an Intel
        # GPU has none to spend.
        return _negotiate_uma(configuration, described, wanted, vision=vision,
                              extra_reserve=extra_reserve, already_ours=already_ours)

    if not wanted.on_gpu:
        # System RAM or CPU execution: there is no VRAM decision to make, and
        # pretending to make one would report movements that never happened.
        return Negotiation(wanted, mc_llm_context.estimate(configuration.model, wanted, described),
                           (), True)

    reserve = (mc_broker.safety_margin_bytes() + max(int(extra_reserve), 0)
               + projector_bytes(configuration, vision))
    # A count the user typed is part of what was *asked for*, so it goes on the
    # placement before anything is measured -- which is what puts it on the
    # ladder, where the first rung can sell it back one cache at a time. Only
    # Automatic waits until after the fit, because Automatic is defined as
    # spending the leftovers and there are no leftovers until something fits.
    explicit = _wanted_slots()
    if explicit > 1 and not wanted.unified_extra:
        wanted = wanted.with_slots(_slots_for(configuration, wanted.with_slots(explicit)))
    estimate = mc_llm_context.estimate(configuration.model, wanted, described)

    if _fits(estimate, reserve, already_ours, card_of(configuration), configuration):
        # It fits as asked. Only now are extra caches considered, and only out
        # of what is left over -- so the answer to "how many caches" can never
        # be the reason the answer to "does it fit" changed. A shared pool is
        # its own answer to that question.
        if not wanted.unified_extra:
            wanted, estimate = _add_slots(configuration, wanted, described, reserve,
                                          already_ours)
        return Negotiation(wanted, estimate, (), True)

    placement = wanted
    if not placement.unified_extra:
        placement, estimate, given = _drop_slots(configuration, placement, described, reserve,
                                                 already_ours)
        if given:
            notes.append(given)
        if _fits(estimate, reserve, already_ours, card_of(configuration), configuration):
            return Negotiation(placement, estimate, tuple(notes), True)

    if wanted.draft and wanted.draft_model is not None:
        if not required(configuration):
            # Automatic: the context is what is left over, so it makes the room.
            shorter = _shorter_beside_the_draft(configuration, placement, described, reserve,
                                                already_ours)
            if shorter is not None:
                notes.append(f"context reduced from {placement.context:,} to "
                             f"{shorter[0].context:,} tokens to fit the free VRAM")
                return Negotiation(*shorter, tuple(notes), True)
        lighter = negotiate(configuration, described, reclaim=reclaim,
                            already_ours=already_ours, extra_reserve=extra_reserve,
                            vision=vision, expert_floor=expert_floor, context=context,
                            draft=False)
        return _replaced(
            lighter, draft_given_up=True,
            placement=lighter.placement.with_draft(False, wanted.draft_model),
            notes=(_draft_model_given_up(estimate.draft_bytes), *lighter.notes))

    if required(configuration):
        return _keep_the_context(configuration, placement, described, reserve, already_ours,
                                 expert_floor, notes)

    placement, estimate, shrunk = _shrink_context(configuration, placement, described, reserve,
                                                  already_ours)
    if shrunk:
        notes.append(shrunk)
    if _fits(estimate, reserve, already_ours, card_of(configuration), configuration):
        return Negotiation(placement, estimate, tuple(notes), True)

    placement, estimate, offloaded = _shrink_offload(configuration, placement, described, reserve,
                                                     already_ours, expert_floor)
    if offloaded:
        notes.append(offloaded)

    fits = _fits(estimate, reserve, already_ours, card_of(configuration), configuration)
    notes.extend(_unsatisfied(configuration, placement, described))
    return Negotiation(placement, estimate, tuple(notes), fits)


def _keep_the_context(configuration: Config, placement, gguf, reserve: int,
                      already_ours: int, expert_floor: int, notes: list) -> Negotiation:
    """The ladder for a required context, which never touches the context.

    Room comes from the weights instead. A long context (the writers' room is
    kept from :data:`SIDE_CACHE_FROM <mc_llm_model_settings.SIDE_CACHE_FROM>`
    tokens) moves experts and nothing else: whole blocks in system RAM would put
    their part of a cache that size there too, and a million tokens read by the
    processor is hours, not a slower reply -- so it stops at every expert in
    system RAM, then gives up the draft (MTP) context, then the writers' room,
    then refuses. A short one keeps today's order without its first rung:
    experts, then blocks, then system RAM, which always finds room on the card.

    The draft goes before the writers' room. MTP makes each reply faster by
    some fraction, and its draft context is as long as the conversation's --
    5.6 GB for Qwen4 at a million tokens; the writers' room keeps a million
    tokens from being read again every time a writer writes, which is minutes,
    and costs under a gigabyte.
    """
    card = card_of(configuration)
    long = _long_ladder(configuration, placement)
    tries: list[tuple] = [(placement, ())]
    if long and placement.draft:
        draft = mc_llm_context.draft_bytes(gguf, placement) if gguf is not None else 0
        tries.append((placement.with_draft(False), (_draft_given_up(draft),)))
    if placement.unified_extra:
        last, given = tries[-1]
        tries.append((last.with_unified_extra(0).with_slots(1),
                      (*given, "the writers' room beside the conversation was given up to "
                               "fit; their prompts now share its cache")))
    moved, estimate = placement, mc_llm_context.estimate(configuration.model, placement, gguf)
    for candidate, given in tries:
        if long:
            free = _spendable(already_ours, card, configuration=configuration)
            moved, estimate, said = _spill_experts(configuration, candidate, gguf, reserve,
                                                   free, expert_floor)
        else:
            moved, estimate, said = _shrink_offload(configuration, candidate, gguf, reserve,
                                                    already_ours, expert_floor)
        if _fits(estimate, reserve, already_ours, card, configuration):
            found = [*notes, *given]
            if said:
                found.append(said)
            found.extend(_unsatisfied(configuration, moved, gguf))
            return Negotiation(moved, estimate, tuple(found), True,
                               draft_given_up=placement.draft and not moved.draft)
    refusal = _card_refusal(configuration, moved, estimate, gguf, reserve, already_ours,
                            expert_floor)
    return Negotiation(moved, estimate, (*notes, str(refusal)), False, refusal=refusal,
                       draft_given_up=placement.draft and not moved.draft)


def _draft_given_up(draft_bytes: int) -> str:
    """The note for a long required context that left MTP off to fit."""
    cost = f" ({draft_bytes / _GB:.1f} GB at this length)" if draft_bytes > 0 else ""
    return ("MTP was left off for this start: its draft context" + cost
            + " did not fit beside the conversation, so replies decode one token at a time")


DRAFT_CONTEXT_FLOOR = 8192
"""The shortest Automatic context that keeps a separate draft model: the length
every managed backbone runs at unless its profile says otherwise. Below it the
context is worth more than the speed, and the draft goes."""


def _shorter_beside_the_draft(configuration: Config, placement, gguf, reserve: int,
                              already_ours: int):
    """``(placement, estimate)`` at the longest context that fits with the draft model
    on the card, or None when :data:`DRAFT_CONTEXT_FLOOR` does not.

    Searched rather than divided out as :func:`_shrink_context` does, because the
    draft's own cache is as long as the conversation's and shrinks with it."""
    step = mc_llm_context.CONTEXT_GRANULARITY
    card = card_of(configuration)

    def at(steps: int):
        shorter = placement.with_context(steps * step)
        estimate = mc_llm_context.estimate(configuration.model, shorter, gguf)
        fits = _fits(estimate, reserve, already_ours, card, configuration)
        return (shorter, estimate) if fits else None

    low, high = -(-DRAFT_CONTEXT_FLOOR // step), int(placement.context) // step
    best = at(low) if low < high else None
    while best is not None and high - low > 1:
        middle = (low + high) // 2
        found = at(middle)
        if found is None:
            high = middle
        else:
            low, best = middle, found
    return best


def _draft_model_given_up(draft_bytes: int) -> str:
    """The note for a start that left a separate draft model off to fit."""
    cost = f" ({draft_bytes / _GB:.1f} GB with its cache)" if draft_bytes > 0 else ""
    return ("The draft model was left off for this start: it" + cost
            + " did not fit beside the model, so replies decode one token at a time")


def _long_ladder(configuration: Config, placement) -> bool:
    """Whether a required context takes the long ladder (experts only).

    Decided by the context the model requires, not by the one this start asks
    for: a start once at a shorter length, and every trial length the refusal
    searches for the longest that fits, keep the placement the required context
    would have -- or "the longest that fits" would always be the length just
    under the threshold, with every block in system RAM.
    """
    wanted = max(int(getattr(configuration, "context_size", 0) or 0), int(placement.context))
    return wanted >= mc_llm_model_settings.SIDE_CACHE_FROM


def _where(configuration: Config) -> str:
    """The device, as a sentence names it: "the NVIDIA GeForce RTX 5090",
    "GPU 1", or "this device"."""
    name = str(getattr(configuration, "device_name", "") or "").strip()
    if name:
        return f"the {name}"
    card = card_of(configuration)
    return f"GPU {card}" if card is not None else "this device"


def _largest_context(fits, required_tokens: int) -> int:
    """The longest context below ``required_tokens`` that ``fits(context)`` accepts,
    in whole steps of 256 tokens; 0 when not even the smallest does."""
    step = mc_llm_context.CONTEXT_GRANULARITY
    low, high = MINIMUM_CONTEXT // step, (int(required_tokens) - 1) // step
    if high < low or not fits(low * step):
        return 0
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle * step):
            low = middle
        else:
            high = middle - 1
    return low * step


@dataclass(frozen=True)
class FullSpeed:
    """The longest context a card runs a model at with nothing given up.

    Full speed is the placement a start asks for before :func:`negotiate`'s
    ladder moves anything: every block and every expert on the card, the draft
    (MTP) context on where the start would decode with it, and the writers'
    room beside a long required context. ``context`` is the longest of the
    lengths the Setup offers the model (:func:`mc_llm_model_settings.choices_for`)
    that fits so; 0 when not even the shortest does. ``required`` is the length
    the model requires now, 0 for Automatic. ``target`` is the length the
    weights room is worked out for -- ``required``, else the longest offered --
    and ``weights_room`` what the file's weights may weigh for ``target`` to run
    at full speed: what a smaller file of the same model must come in under.
    ``rooms`` is the same for every offered length, longest first, as
    ``(tokens, bytes)``: the cache, working memory and draft are the length's
    and not the file's, so a smaller file of the model runs a length at full
    speed when its weights come under that length's room.
    """

    context: int = 0
    required: int = 0
    target: int = 0
    draft: bool = False
    draft_name: str = "MTP"
    """What that draft is called in a sentence (:attr:`Placement.draft_name
    <mc_llm_context.Placement.draft_name>`)."""
    weights_bytes: int = 0
    weights_room: int = 0
    rooms: tuple = ()

    def reach(self, weights: int) -> int:
        """The longest offered length that weights of ``weights`` bytes run at
        full speed beside, by :attr:`rooms`; 0 for none."""
        for tokens, room in self.rooms:
            if 0 < int(weights) <= int(room):
                return int(tokens)
        return 0

    @property
    def required_fits(self) -> bool:
        return bool(self.required) and self.context >= self.required

    @property
    def short(self) -> bool:
        """Whether the length asked for runs with experts moved or MTP off."""
        return self.context < self.target


def full_speed(configuration: Config | None = None, gguf: mc_gguf.Gguf | None = None, *,
               already_ours: int = 0, vision: bool = False,
               extra_reserve: int = 0, draft: bool | None = None) -> "FullSpeed | None":
    """The longest full-speed context for ``configuration`` on its card, or None.

    None where the question has no answer: a placement on no CUDA card (the
    processor, an Intel GPU's shared memory), or a file that cannot be read.
    Priced with the reserve, projector and room a start would count, moving
    nothing -- :func:`negotiate`'s numbers asked a different question.
    ``draft`` is whether the start decodes with MTP, read from the accelerator
    choice when None, as :func:`negotiate` reads it.
    """
    configuration = configuration or config()
    if not configuration.configured or not getattr(configuration, "uses_cuda_compute", False):
        return None
    described = gguf if gguf is not None else mc_gguf.describe(configuration.model)
    if described is None:
        return None
    asked = required(configuration)
    wanted = int(getattr(configuration, "context_size", 0) or 0) if asked else 0
    offered = sorted({int(tokens) for tokens in
                      mc_llm_model_settings.choices_for(configuration.model)
                      if int(tokens) >= MINIMUM_CONTEXT}, reverse=True)
    if wanted and wanted not in offered:
        offered = sorted({*offered, wanted}, reverse=True)
    if not offered:
        return None
    reserve = (mc_broker.safety_margin_bytes() + max(int(extra_reserve), 0)
               + projector_bytes(configuration, vision))
    spendable = _spendable(already_ours, card_of(configuration), configuration=configuration)

    def priced(tokens: int):
        fixed = _replaced(configuration, context_mode="fixed", context_size=int(tokens),
                          asked_context=0)
        placement = _requested_placement(fixed, described, already_ours, context=int(tokens),
                                         draft=draft)
        if placement.uma or not placement.on_gpu:
            return None
        placement = _replaced(placement, gpu_layers=mc_llm_context.ALL_LAYERS,
                              cpu_expert_layers=mc_llm_context.NO_EXPERTS)
        return placement, mc_llm_context.estimate(configuration.model, placement, described)

    found, drafted, weights, called = 0, False, 0, "MTP"
    rooms: list[tuple[int, int]] = []
    for tokens in offered:
        answer = priced(tokens)
        if answer is None:
            return None
        placement, estimate = answer
        if placement.draft:
            drafted, called = True, placement.draft_name
        weights = int(estimate.weights_bytes)
        others = int(estimate.total_bytes) - weights
        rooms.append((tokens, max(int(spendable) - int(reserve) - others, 0)))
        if not found and spendable >= estimate.total_bytes + reserve:
            found = tokens
    target = wanted or offered[0]
    room = dict(rooms).get(target, 0)
    return FullSpeed(context=found, required=wanted, target=target, draft=drafted,
                     draft_name=called,
                     weights_bytes=weights, weights_room=room, rooms=tuple(rooms))


def speed_given_up(negotiated: "Negotiation", total_blocks: int = 0) -> str:
    """What a negotiated start on a card gave up of full speed, in counts alone
    -- "the experts of 12 of 41 blocks in system RAM, MTP off" -- or "" when
    nothing was: every block and expert on the card and the draft kept."""
    placement = negotiated.placement
    if not getattr(placement, "on_gpu", False) or getattr(placement, "uma", False):
        return ""
    parts = []
    layers = int(getattr(placement, "gpu_layers", mc_llm_context.ALL_LAYERS))
    if layers != mc_llm_context.ALL_LAYERS:
        of = f" of {total_blocks}" if total_blocks else ""
        parts.append(f"{max(layers, 0)}{of} blocks on the card")
    experts = int(getattr(placement, "cpu_expert_layers", mc_llm_context.NO_EXPERTS))
    if experts == mc_llm_context.ALL_EXPERTS:
        parts.append("every expert in system RAM")
    elif experts > 0:
        of = f" of {total_blocks}" if total_blocks else ""
        parts.append(f"the experts of {experts}{of} blocks in system RAM")
    if getattr(negotiated, "draft_given_up", False):
        parts.append(f"{getattr(placement, 'draft_name', 'MTP')} off")
    return ", ".join(parts)


def _blocks_of(configuration: Config) -> int:
    try:
        described = mc_gguf.describe(configuration.model)
        return int(getattr(described, "block_count", 0) or 0) if described is not None else 0
    except Exception:
        return 0


def _full_speed_for_log(configuration: Config, negotiated: "Negotiation", already_ours: int,
                        vision: bool, extra_reserve: int) -> "FullSpeed | None":
    """:func:`full_speed` for a start whose placement gave something up; None for
    one at full speed, a context that is not required, or a question that fails."""
    if not required(configuration) or not speed_given_up(negotiated):
        return None
    try:
        wanted = bool(negotiated.placement.draft or negotiated.draft_given_up)
        return full_speed(configuration, already_ours=already_ours, vision=vision,
                          extra_reserve=extra_reserve, draft=wanted)
    except Exception:
        logger.debug("Model Chain: the full-speed length could not be priced", exc_info=True)
        return None


def _say_speed(prefix: str, configuration: Config, negotiated: "Negotiation",
               fastest: "FullSpeed | None") -> None:
    """One line after a start on a card that moved experts or left MTP off:
    what it gave up and the longest length that gives up nothing. Counts and
    gigabytes alone -- no model, file or path (the log's privacy rule)."""
    given = speed_given_up(negotiated, _blocks_of(configuration))
    if not given:
        return
    tokens = int(getattr(negotiated.placement, "context", 0) or 0)
    line = f"Model Chain: {prefix}not at full speed at {tokens:,} tokens -- {given}"
    if fastest is not None:
        if fastest.context:
            line += f"; full speed on this card runs up to {fastest.context:,} tokens"
        else:
            line += "; full speed fits at no length on this card with this file"
        if fastest.short and fastest.weights_bytes:
            line += (f"; at {fastest.target:,} the weights would have to come under "
                     f"{fastest.weights_room / _GB:.1f} GB (this file's are "
                     f"{fastest.weights_bytes / _GB:.1f} GB)")
    logger.info(line)


def _card_refusal(configuration: Config, placement, estimate, gguf, reserve: int,
                  already_ours: int, expert_floor: int) -> "ContextRefused":
    """The sentence for a required context the card has no room for."""
    card = card_of(configuration)
    free = max(_spendable(already_ours, card, configuration=configuration), 0)
    needed = int(estimate.total_bytes + reserve)
    tokens = int(placement.context)
    where = _where(configuration)

    long = _long_ladder(configuration, placement)

    def fits(context: int) -> bool:
        trial = placement.with_unified_extra(0).with_slots(1).with_context(context)
        if long:
            _moved, found, _said = _spill_experts(configuration, trial, gguf, reserve, free,
                                                  expert_floor)
        else:
            _moved, found, _said = _shrink_offload(configuration, trial, gguf, reserve,
                                                   already_ours, expert_floor)
        return _fits(found, reserve, already_ours, card, configuration)

    fits_at = _largest_context(fits, tokens)
    experts = (" even with every expert in system RAM"
               if getattr(gguf, "mixture_of_experts", False) else "")
    if not _wangp_gives_it_back(configuration, needed):
        # Nothing to wait for: the card would not hold it even with WanGP at
        # the least it has been seen holding (or WanGP is not on this card).
        text = (f"{tokens:,} tokens need at least {needed / _GB:.1f} GB on {where}"
                f"{experts}, and {free / _GB:.1f} GB is free there.")
        kind = "card"
    elif _wangp_generating_here(configuration):
        kept = _wangp_reserve_bytes()
        text = (f"WanGP is generating on {where}: {tokens:,} tokens need at least "
                f"{needed / _GB:.1f} GB there{experts}, and {free / _GB:.1f} GB is free while "
                f"it generates" + (f", {kept / _GB:.0f} GB of the card staying WanGP's"
                                    if kept > 0 else "") + ".")
        kind = "wangp"
    else:
        text = (f"WanGP is using {where}: {tokens:,} tokens need at least "
                f"{needed / _GB:.1f} GB there{experts}, and {free / _GB:.1f} GB is free until "
                f"WanGP gives back what it holds.")
        kind = "wangp"
    return ContextRefused(text, kind=kind, required=tokens, fits_at=fits_at, where=where,
                          needed_bytes=needed, free_bytes=free)


def _wangp_generating_here(configuration: Config) -> bool:
    try:
        import mc_wangp

        if not mc_wangp.enabled():
            return False
        found = mc_wangp.presence()
        card = card_of(configuration)
        return (bool(found.generating) and card is not None
                and mc_wangp.is_wangps_card(card, configuration, found))
    except Exception:
        return False


def _wangp_gives_it_back(configuration: Config, needed: int) -> bool:
    """Whether WanGP holds the room ``needed`` now and would leave it at rest.

    Only for a server that steps aside (:func:`mc_wangp.steps_aside`): WanGP
    runs on this card and the card at WanGP's smallest footprint this session
    has ``needed`` bytes to spare. A start refused for that waits for WanGP
    (:meth:`Runtime._wait_out_wangp`) rather than being refused outright; one
    that would not fit even then is refused at once, because no amount of
    waiting gives it a card WanGP never leaves.
    """
    try:
        import mc_wangp

        if not mc_wangp.steps_aside(configuration):
            return False
        card = card_of(configuration)
        room = mc_wangp.room_at_rest(card, configuration)
        return room >= 0 and int(needed) <= room
    except Exception:
        return False


def _wangp_reserve_bytes() -> int:
    try:
        import mc_wangp

        return int(mc_wangp.reserve_bytes())
    except Exception:
        return 0


def experts_in_ram_bytes(configuration: Config, placement, gguf=None) -> int:
    """The bytes of routed experts ``placement`` leaves in system RAM."""
    if configuration is None or configuration.model is None:
        return 0
    described = gguf if gguf is not None else mc_gguf.describe(configuration.model)
    if described is None or not getattr(described, "mixture_of_experts", False):
        return 0
    try:
        # The fraction of the whole file the split moves -- the experts' share
        # of it, prorated by the blocks whose experts went.
        moved = mc_llm_context.expert_fraction_moved(described, placement)
        return int(int(described.file_bytes) * moved)
    except Exception:
        return 0


def ram_refusal(configuration: Config, negotiated: Negotiation, *, held: int = 0,
                already_ours: int = 0, gguf=None) -> "ContextRefused | None":
    """A long required context whose experts in system RAM do not fit there.

    The card has room only because experts moved, and system RAM is where they
    went: a start that puts more there than is free above the reserve pages
    them from the disk on every token, and on the user's machine runs the whole
    WebUI out of memory. ``held`` is host RAM a running server of ours gives
    back before this one starts. None when it fits, or when this is not a long
    required context on a card.
    """
    placement = negotiated.placement
    if (not required(configuration) or getattr(placement, "uma", False)
            or not placement.on_gpu
            or placement.context < mc_llm_model_settings.SIDE_CACHE_FROM):
        return None
    described = gguf if gguf is not None else mc_gguf.describe(configuration.model)
    needed = experts_in_ram_bytes(configuration, placement, described)
    if needed <= 0:
        return None
    floor = mc_broker.ram_reserve_bytes()
    available = mc_broker.free_ram_bytes()
    if available <= 0:
        return None
    available += max(int(held), 0)
    if available >= needed + floor:
        return None
    where = _where(configuration)
    tokens = int(placement.context)

    def fits(context: int) -> bool:
        trial = negotiate(configuration, gguf=described, already_ours=already_ours,
                          context=context)
        return (trial.fits and experts_in_ram_bytes(configuration, trial.placement, described)
                + floor <= available)

    fits_at = _largest_context(fits, tokens)
    room = max(available - floor, 0)
    text = (f"{tokens:,} tokens on {where} put {needed / _GB:.1f} GB of experts in "
            f"system RAM, and {room / _GB:.1f} GB is free there above the "
            f"{floor / _GB:.1f} GB always kept free.")
    return ContextRefused(text, kind="ram", required=tokens, fits_at=fits_at, where=where,
                          needed_bytes=needed, free_bytes=room)


def _negotiate_uma(configuration: Config, gguf, wanted: mc_llm_context.Placement, *,
                   vision: bool = False, extra_reserve: int = 0,
                   already_ours: int = 0) -> Negotiation:
    """Where an Intel GPU placement goes: all of it on the device, if the RAM is safe.

    Design intent section 4.3. The budget is :func:`mc_llm_sycl.budget` --
    the smaller of what remains under the OS shared-GPU limit and what host
    RAM has above this extension's reserve -- and the whole estimate is
    charged against it: the weights, the cache and the compute buffers are all
    real allocations in unified memory, even though none of them is VRAM.

    Two rungs rather than the CUDA ladder's six, because the others do not
    apply. Moving layers or experts "off the device" here moves them from one
    part of system RAM to another and frees nothing (section 9.2), so what can
    give ground is the caches a user asked for and then the context, down to
    the floor. Below that the placement does not fit, and it says so in the
    sentence section 13 asks for rather than starting a server the machine
    would page against itself; :func:`_refuse_uma_shortfall` turns that into a
    refusal on the one path that would start something.

    A budget that cannot be read fits everything. Refusing to start a language
    model because ``psutil`` is missing would be a new refusal where there was
    never a problem; the note says the check could not be made.

    ``already_ours`` is host RAM a server of ours holds at this moment and
    gives back before the next start -- the running Intel server being
    replaced. It is added to what is safe, for the reason ``_free_vram`` adds
    a CUDA server's VRAM back: every path that acts on this number stops that
    server first.
    """
    import mc_llm_sycl

    found = mc_llm_sycl.budget(excluding=None)
    safe = found.safe + max(int(already_ours), 0)
    reserve = projector_bytes(configuration, vision) + max(int(extra_reserve), 0)
    explicit = _wanted_slots()
    if explicit > 1 and not wanted.unified_extra:
        wanted = wanted.with_slots(_slots_for(configuration, wanted.with_slots(explicit)))
    placement = wanted
    estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
    if not found.known:
        return Negotiation(placement, estimate,
                           ("system RAM could not be read, so the shared-memory budget "
                            "was not checked",), True)

    def fits(candidate: mc_llm_context.Estimate) -> bool:
        return candidate.total_bytes + reserve <= safe

    if fits(estimate):
        return Negotiation(placement, estimate, (), True)

    notes: list[str] = []
    if placement.unified_extra:
        placement = placement.with_unified_extra(0).with_slots(1)
        estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
        notes.append("the writers' room beside the conversation was given up to fit the "
                     "shared system memory that is safe to use")
        if fits(estimate):
            return Negotiation(placement, estimate, tuple(notes), True)
    if placement.slots > 1:
        was = placement.slots
        placement = placement.with_slots(1)
        estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
        notes.append(f"warm prompt caches reduced from {was} to 1 to fit the shared system "
                     f"memory that is safe to use")
        if fits(estimate):
            return Negotiation(placement, estimate, tuple(notes), True)

    if required(configuration):
        # Never the context: a required one is refused in a sentence with the
        # longest context that would fit, which the Setup offers once.
        tokens = int(placement.context)
        need = int(estimate.total_bytes + reserve)

        def fits_at_context(context: int) -> bool:
            trial = mc_llm_context.estimate(configuration.model,
                                            placement.with_context(context), gguf)
            return fits(trial)

        where = _where(configuration)
        text = (f"{tokens:,} tokens are required on {where}. "
                + mc_llm_sycl.shortfall_sentence(need, found))
        refusal = ContextRefused(text, kind="ram", required=tokens,
                                 fits_at=_largest_context(fits_at_context, tokens),
                                 where=where, needed_bytes=need, free_bytes=max(safe, 0))
        return Negotiation(placement, estimate, (*notes, text), False, refusal=refusal)

    per_token = estimate.kv_bytes_per_token
    if per_token > 0:
        fixed = estimate.weights_bytes + estimate.compute_bytes + estimate.state_bytes + reserve
        affordable = int(max(safe - fixed, 0) / per_token)
        affordable = (affordable // mc_llm_context.CONTEXT_GRANULARITY
                      * mc_llm_context.CONTEXT_GRANULARITY)
        if MINIMUM_CONTEXT <= affordable < placement.context:
            was = placement.context
            placement = placement.with_context(affordable)
            estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
            notes.append(f"context reduced from {was:,} to {affordable:,} tokens to fit the "
                         f"shared system memory that is safe to use")

    if fits(estimate):
        return Negotiation(placement, estimate, tuple(notes), True)
    notes.append(mc_llm_sycl.shortfall_sentence(estimate.total_bytes + reserve, found))
    return Negotiation(placement, estimate, tuple(notes), False)


def _refuse_uma_shortfall(configuration: Config, negotiated: Negotiation) -> None:
    """Refuse an Intel GPU start that shared system memory cannot safely hold.

    Design intent sections 8.4 and 13: a selected SYCL target never quietly
    becomes something else, and a request the budget refuses is reported in a
    sentence with both numbers in it. The CUDA ladder's last rung -- run from
    system RAM instead -- is not an alternative here, because system RAM is
    where this placement already was.
    """
    if not getattr(negotiated.placement, "uma", False) or negotiated.fits:
        return
    if negotiated.refusal is not None:
        raise negotiated.refusal
    said = next((note for note in reversed(negotiated.notes)
                 if note.startswith("The requested model")), "")
    raise RuntimeError(said or "The requested model and context do not fit the shared "
                               "system memory that is currently safe to use.")


PARALLEL_FLAG = "--parallel"


def _wanted_slots() -> int:
    """The slot count the user asked for, or 0 for Automatic."""
    chosen = mc_broker.resolve(mc_broker.option(OPT_LLM_SLOTS, SLOTS_AUTOMATIC),
                               SLOT_MODES, SLOTS_AUTOMATIC)
    if chosen == SLOTS_AUTOMATIC:
        return 0
    try:
        return max(min(int(chosen), SLOT_CEILING), 1)
    except (TypeError, ValueError):
        return 0


def _slots_that_fit(configuration: Config, placement: mc_llm_context.Placement,
                    gguf, reserve: int, already_ours: int = 0) -> int:
    """How many warm caches Automatic may take, which is only ever the spare.

    The rule that makes Automatic safe to leave on: **a slot is bought with
    VRAM that is left over after the placement already fits, and with nothing
    else.** It is worked out from the *un-degraded* placement -- the one the
    ladder has not touched -- so an extra cache can never be the reason a
    context shrank, an expert moved, or a layer left the card. If the model
    only just fits, the answer is one.

    That ordering is the whole trade. A cache costs one prompt re-read when it
    is missing; every other rung of the ladder costs speed on every token from
    then on. So caches are the last thing bought and, in :func:`negotiate`, the
    first thing sold.

    Capped by the number of modes that actually have a system prompt of their
    own, because a slot nothing routes to is a key/value cache doing nothing.
    """
    if not placement.on_gpu or placement.slots > 1:
        return 1
    estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
    per_slot = int(estimate.kv_bytes + estimate.state_bytes)
    if per_slot <= 0:
        return 1
    spare = (_spendable(already_ours, card_of(configuration), configuration=configuration)
             - estimate.total_bytes - reserve)
    if spare <= 0:
        return 1
    return max(min(1 + int(spare // per_slot), DISTINCT_PROMPTS, SLOT_CEILING), 1)


DISTINCT_PROMPTS = 6
"""Modes that open with a system prompt of their own.

Conversation, Prompt Studio, MiniMax, the Krea writer, the Spatial Composer,
and the prompt-cache prime. Automatic never asks for more caches than there are
prompts to put in them.
"""


def _add_slots(configuration: Config, placement: mc_llm_context.Placement, gguf,
               reserve: int, already_ours: int = 0):
    """Spend leftover VRAM on warm caches. Returns ``(placement, estimate)``.

    Automatic only. A count the user typed is already on the placement by the
    time this is reached -- :func:`negotiate` puts it there before the fit, so
    that the ladder can sell it back -- and honouring it again here would grow
    past what was asked for.

    No note either way. A note is what :attr:`Negotiation.degraded` is made of,
    and gaining a warm cache is not a degradation -- how many there are is said
    on the ready line, through :meth:`mc_llm_context.Placement.describe`, where
    every other fact about the placement is already reported.
    """
    if _wanted_slots():
        return placement, mc_llm_context.estimate(configuration.model, placement, gguf)
    slots = _slots_for(configuration, placement.with_slots(
        _slots_that_fit(configuration, placement, gguf, reserve, already_ours)))
    if slots <= 1:
        return placement, mc_llm_context.estimate(configuration.model, placement, gguf)
    grown = placement.with_slots(slots)
    estimate = mc_llm_context.estimate(configuration.model, grown, gguf)
    if not _fits(estimate, reserve, already_ours, card_of(configuration), configuration):
        # Only reachable if the arithmetic and the fit disagree at the margin.
        # The placement that was known to fit wins.
        return placement, mc_llm_context.estimate(configuration.model, placement, gguf)
    return grown, estimate


def _drop_slots(configuration: Config, placement: mc_llm_context.Placement, gguf,
                reserve: int, already_ours: int = 0):
    """Sell warm caches back until the placement fits, cheapest thing first.

    The first rung, because it is the cheapest thing on the ladder to give up.
    A cache that is not there costs one prompt re-read the next time that mode
    runs; a context that is not there costs conversation length, an expert in
    system RAM costs speed on every token that consults it, and a layer that is
    not on the card costs speed on every token full stop.
    """
    if placement.slots <= 1:
        return placement, mc_llm_context.estimate(configuration.model, placement, gguf), ""
    started = placement.slots
    while placement.slots > 1:
        smaller = placement.with_slots(placement.slots - 1)
        estimate = mc_llm_context.estimate(configuration.model, smaller, gguf)
        placement = smaller
        if _fits(estimate, reserve, already_ours, card_of(configuration), configuration):
            break
    estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
    return placement, estimate, (f"warm prompt caches reduced from {started} to "
                                 f"{placement.slots} to make the model fit; the modes that "
                                 f"share a cache will re-read each other's prompts")


def _unsatisfied(configuration: Config, placement, gguf) -> list[str]:
    """Say so when the mode the user chose could not be carried out.

    Section 21: "GPU-only placement does not fit: report the inability to
    satisfy the selected mode rather than silently converting it." The ladder
    below is the same ladder for every placement, and for the mixed modes its
    degradations *are* the mode -- Aggressive is defined as "take what fits".
    GPU / VRAM Only is not. It is a statement that the model belongs on the
    card, and a run that quietly put it in system RAM answered a question the
    user had already answered.

    A sentence rather than a refusal, because the fallback contract everywhere
    else in this module is to degrade and report, and a generation that stops
    dead because a card filled up is worse than a slow one that says why. What
    it must not do is stay quiet.
    """
    from prompt_master.core.models import GPU_MODE, normalise_mode

    if normalise_mode(configuration.mode) != GPU_MODE:
        return []
    if placement.gpu_layers == mc_llm_context.ALL_LAYERS:
        return []
    total = gguf.block_count if gguf is not None else 0
    where = ("none of it is on the card" if placement.gpu_layers == mc_llm_context.NO_LAYERS
             else f"only {placement.gpu_layers} of {total or '?'} layers are")
    return [f"GPU / VRAM Only was chosen and could not be satisfied — {where}. "
            f"{_who_filled_the_card(configuration)}Free VRAM on this card, pick a smaller "
            f"quantization, or choose Mixed Aggressive, which is this fallback as a "
            f"deliberate setting"]


def _who_filled_the_card(configuration: Config) -> str:
    """Name our own other servers when *they* are what left no room.

    "Free VRAM on this card" is advice for a card somebody else filled. It is
    unactionable, and slightly insulting, when what filled it is two more copies
    of the same model this extension started a minute ago -- which is what a
    user's log showed: a conversation holding twenty gigabytes while the two
    roles took turns in the eleven that were left, at four tokens a second.

    So the sentence says which, and names the setting that collapses them into
    one. It costs a registry walk on a path that has already read a GGUF header
    and started a process, and it is only ever reached when a placement has
    already been degraded.
    """
    card = card_of(configuration)
    if card is None:
        return ""
    try:
        held = 0
        servers = 0
        for found in registry.running(card=card):
            bytes_held = _held_by(found, card)
            if bytes_held <= 0:
                continue
            held += bytes_held
            servers += 1
        if servers <= 0 or held <= 0:
            return ""
    except Exception:
        logger.debug("Model Chain: could not ask what else of ours is on the card",
                     exc_info=True)
        return ""
    return (f"{held / _GB:.1f} GB of it is held by {servers} other llama-server"
            f"{'' if servers == 1 else 's'} this extension started — under "
            f"“When Creative and Spatial are configured identically”, "
            f"“{mc_broker.label_for(PROCESS_MODES, PROCESSES_SHARED)}” gives identically "
            f"configured roles one server and one copy of the weights. ")


def _builds_draft(configuration: Config, gguf: mc_gguf.Gguf | None) -> bool:
    """Whether a start of ``configuration`` would build a draft context.

    The accelerator choice (a question about files and records, never about
    the card) says MTP and the model has draft blocks to build it for, or it
    says there is a draft model."""
    if gguf is None:
        return False
    if _draft_model_of(configuration) is not None:
        return True
    if int(getattr(gguf, "nextn_blocks", 0) or 0) <= 0:
        return False
    try:
        return accelerator_choice(configuration).accelerator == mc_llm_accel.ACCEL_MTP
    except Exception:
        logger.debug("Model Chain: could not read the accelerator choice", exc_info=True)
        return False


def _draft_model_of(configuration: Config) -> Path | None:
    """The draft model a start of ``configuration`` would decode with, or None.

    None for a build that cannot run one, too: a preview that counted a draft no
    start could have would find every running server short of it."""
    try:
        found = accelerator_choice(configuration).draft_model
        return found if found is not None and _draft_flags(configuration, found) else None
    except Exception:
        logger.debug("Model Chain: could not read the accelerator choice", exc_info=True)
        return None


def _requested_placement(configuration: Config, gguf: mc_gguf.Gguf | None,
                         already_ours: int = 0, *,
                         context: int | None = None,
                         draft: bool | None = None) -> mc_llm_context.Placement:
    """The placement the user's settings ask for, before any negotiation.

    Mixed asks for the whole model on the card and lets the ladder below take
    it apart. That is a change: Mixed used to be recorded as zero layers and
    pinned there, so a machine with a 3090 in it ran every matrix multiply on
    the processor while the card sat idle -- which is what the mode's own
    description promised it would not do. What it now means is "use the room
    that is genuinely spare, and never ask for any that is not" -- which is
    what *every* placement means now: :func:`negotiate` shrinks the context,
    then moves the experts out, then drops blocks, and lands on zero -- exactly
    Mixed's old behaviour -- when nothing is free.
    """
    from prompt_master.inference.device_detection import NO_OFFLOAD

    layers = mc_llm_context.ALL_LAYERS
    recorded = str(configuration.gpu_layers).strip().casefold()
    if recorded == NO_OFFLOAD:
        layers = mc_llm_context.NO_LAYERS
    elif recorded not in ("all", "-1", ""):
        try:
            layers = int(recorded)
        except ValueError:
            layers = mc_llm_context.ALL_LAYERS

    on_gpu = configuration.on_gpu
    if is_mixed(configuration):
        layers, on_gpu = mc_llm_context.ALL_LAYERS, True
    # One placement for an Intel GPU: the whole model on the device, in the
    # system RAM the device shares with the processor. No mixed variants,
    # because the modes those names describe move weights between two pools
    # this hardware does not have (design intent section 9.1).
    uma = bool(getattr(configuration, "uses_sycl_compute", False))
    if uma:
        layers, on_gpu = mc_llm_context.ALL_LAYERS, True

    # A one-time smaller start, when somebody pressed "Start once at N tokens"
    # after a required context would not fit: this start only. See
    # :func:`mc_llm_model_settings.start_once`.
    once = int(context) if context else _once(configuration)
    placement = mc_llm_context.Placement(
        gpu_layers=layers,
        context=max(int(once or configuration.context_size), MINIMUM_CONTEXT),
        kv_type_k=configuration.kv_type_k,
        kv_type_v=configuration.kv_type_v,
        on_gpu=on_gpu,
        uma=uma,
    )

    if configuration.context_mode == "auto" and placement.on_gpu and not once:
        # Automatic sizing: spend what is free after weights and reserves on
        # context, rather than whatever number the state file happens to hold.
        weights = mc_llm_context.weights_bytes(gguf, placement) if gguf is not None else 0
        if uma:
            import mc_llm_sycl

            spendable = mc_llm_sycl.budget().safe
        else:
            spendable = _spendable(already_ours, card_of(configuration),
                                   configuration=configuration)
        budget = mc_llm_context.automatic_buffer_bytes(
            spendable,
            weights,
            mc_broker.safety_margin_bytes())
        sized = mc_llm_context.context_for_budget(configuration.model, placement, budget)
        if sized >= MINIMUM_CONTEXT:
            placement = placement.with_context(sized)

    placement = _capped(placement, gguf)
    if _wants_writers_room(configuration, placement):
        placement = placement.with_unified_extra(mc_llm_model_settings.SIDE_CACHE_TOKENS)
    builds = _builds_draft(configuration, gguf) if draft is None else bool(draft)
    if builds and gguf is not None:
        separate = _draft_model_of(configuration)
        if separate is not None:
            if placement.on_gpu:
                placement = placement.with_draft(True, separate)
        elif int(getattr(gguf, "nextn_blocks", 0) or 0) > 0:
            placement = placement.with_draft()
    return placement


UNIFIED_FLAG = "--kv-unified"
IDLE_SLOTS_FLAG = "--no-cache-idle-slots"


def _once(configuration: Config) -> int:
    if getattr(configuration, "asked_context", 0):
        # Learn's start asks for its own number, and leaves the model's one-time
        # start ("Start once at N tokens") to the model's own next start.
        return 0
    try:
        return mc_llm_model_settings.once(configuration.model) if configuration.model else 0
    except Exception:
        return 0


def _wants_writers_room(configuration: Config, placement: mc_llm_context.Placement) -> bool:
    """Whether this start keeps the writers' room beside a long required context.

    One pool of the conversation's context and :data:`SIDE_CACHE_TOKENS
    <mc_llm_model_settings.SIDE_CACHE_TOKENS>` more, shared by two slots, so a
    writer's prompt never evicts a long conversation's. Only for a required
    context of :data:`SIDE_CACHE_FROM <mc_llm_model_settings.SIDE_CACHE_FROM>`
    tokens or more, and only on a build that takes ``--kv-unified`` *and*
    ``--no-cache-idle-slots``: llama.cpp b13007 otherwise clears every idle
    slot of a shared pool when a new request starts (``cache_idle_slots``,
    on by default), which would throw the conversation out each time a writer
    wrote -- the opposite of what the pool is for.
    """
    if not required(configuration):
        return False
    if getattr(configuration, "asked_context", 0):
        # A start of its own serves its own conversation alone: a writer asks for
        # the model's own context, and so for the model's own start.
        return False
    if placement.context < mc_llm_model_settings.SIDE_CACHE_FROM:
        return False
    try:
        return (runtime_supports(UNIFIED_FLAG, configuration)
                and runtime_supports(IDLE_SLOTS_FLAG, configuration)
                and runtime_supports(PARALLEL_FLAG, configuration))
    except Exception:
        return False


def _context_argument(placement: mc_llm_context.Placement) -> int:
    """The per-slot context handed to the launcher, which multiplies it by the
    slot count for ``--ctx-size``: for a shared pool, half the pool, rounded up,
    so the product is the pool."""
    if placement.unified_extra > 0:
        slots = max(int(placement.slots), 1)
        return -(-int(placement.total_context) // slots)
    return int(placement.context)


def _mode_is(configuration: Config | None, wanted: str) -> bool:
    """Whether ``configuration`` is in ``wanted``, with a card to use."""
    from prompt_master.core.models import normalise_mode
    from prompt_master.inference.device_detection import CPU_DEVICE

    try:
        configuration = configuration or config()
    except Exception:
        return False
    return (normalise_mode(configuration.mode) == wanted
            and str(configuration.device).strip().casefold() != CPU_DEVICE)


def is_mixed(configuration: Config | None = None) -> bool:
    """Whether this installation is on Mixed **Aggressive** with a card to use.

    The mode that asks the ladder for everything and takes what it is given.
    Conservative is a card too and answers False here on purpose: it asks for
    nothing, so the lift to ``ALL_LAYERS`` in :func:`_requested_placement` --
    the whole of what this function gates -- must not happen for it.
    """
    from prompt_master.core.models import MIXED_AGGRESSIVE_MODE

    return _mode_is(configuration, MIXED_AGGRESSIVE_MODE)


def is_conservative(configuration: Config | None = None) -> bool:
    """Whether this installation keeps every model layer out of VRAM.

    Zero resident layers, by the user's choice rather than by a shortfall, and
    the card still named so llama.cpp can use it. Nothing negotiates this away:
    a placement ladder that promoted layers into VRAM because VRAM happened to
    be free would be answering a question the user has already answered.
    """
    from prompt_master.core.models import MIXED_CONSERVATIVE_MODE

    return _mode_is(configuration, MIXED_CONSERVATIVE_MODE)


def is_minimum(configuration: Config | None = None) -> bool:
    """Whether this placement keeps only what the card needs to compute.

    Mixed Minimum asks the opposite question from Aggressive. Aggressive asks
    how much of the model fits in what the image side has left; this asks how
    little is enough to keep real work on the card, and answers it with the
    experts in system RAM and nothing else moved.

    It is not a fourth mode as far as anything else is concerned, and that is
    the point rather than a shortcut: residency accounting, the broker's pool,
    eviction when an image generation wants the card, and the shortfall ladder
    all see Aggressive and behave exactly as they always have. A Minimum
    placement is displaced by an image model by the same path an Aggressive one
    is -- through blocks and into system RAM -- because there is nothing here
    for that path to treat differently.
    """
    found = configuration if configuration is not None else config()
    return bool(getattr(found, "expert_minimum", False)) and bool(
        getattr(found, "uses_cuda_compute", False))


def _starting_expert_floor(configuration: Config) -> int:
    """Where the placement ladder begins for this configuration.

    ``ALL_EXPERTS`` for Mixed Minimum, which is what makes it minimum: the
    ladder's second rung is where it starts rather than somewhere it descends
    to under pressure. ``NO_EXPERTS`` for everything else, unchanged.
    """
    if not is_minimum(configuration):
        return mc_llm_context.NO_EXPERTS
    return mc_llm_context.ALL_EXPERTS


def _capped(placement: mc_llm_context.Placement,
            gguf: mc_gguf.Gguf | None) -> mc_llm_context.Placement:
    """Never ask for more context than the model itself declares (section 12)."""
    if gguf is None or not gguf.context_length:
        return placement
    if placement.context <= gguf.context_length:
        return placement
    return placement.with_context(gguf.context_length)


def _free_vram(already_ours: int = 0, card: int | None = None) -> int:
    """Free VRAM, plus whatever a server of ours is holding while it is asked.

    The addition is the whole of it, and it is only ever correct because of
    what the caller does next: every path that acts on this number stops the
    running server before it starts another one, so those bytes are free by the
    time anything is placed in them. Nothing here may be used to decide that a
    *running* placement fits, which is a different question with a different
    answer -- see :meth:`Runtime.client`.

    The base figure is the *driver's*, not the host's. The host counts the
    blocks its allocator is holding cached as free, because for the host they
    are; llama.cpp is a different process and cannot have them. Sized against
    the host's number, a placement asks for VRAM that exists only inside this
    process -- and what comes back is ``cudaMalloc failed: out of memory`` on a
    card reporting twenty-two gigabytes free.

    ``already_ours`` is what the reading *counted* of that server
    (:meth:`Runtime.counted_bytes`), never what it holds: a reading that never
    saw the server take its memory -- the user's 3090, docs/07 section 63 --
    still has those bytes in it, and adding them again counts them twice.
    """
    return mc_broker.device_free_vram_bytes(card) + max(int(already_ours), 0)


def card_of(configuration: Config) -> int | None:
    """Which CUDA index ``configuration`` will place against, or None.

    None for a processor-only installation, where there is no card to ask
    about and every VRAM figure is beside the point.
    """
    if not configuration.uses_cuda_compute:
        return None
    try:
        return int(configuration.gpu_index)
    except (TypeError, ValueError):
        return None


def execution_domain(configuration: Config | None) -> mc_broker.ExecutionDomain:
    """Which processor ``configuration`` will materially execute on (section 4.1).

    Built from :attr:`Config.uses_cuda_compute`, never from :attr:`Config.on_gpu`,
    and the difference is the whole reason both properties exist. Mixed
    Conservative keeps every weight in system RAM and still names a card on
    ``--device``: it holds a CUDA context there, it issues CUDA work there, and
    an image generation on that same card is competing with it for the
    processor even though its VRAM residency is nil. Asking ``on_gpu`` would
    have called that runtime independent and let the two fight.

    Three answers, not two:

    ``CPU_EXECUTION``
        no CUDA device is named. Positive evidence of independence from every
        image generation, which is what lets a processor-resident conversation
        run while Forge samples (invariant I-1).
    ``cuda_execution(n)``
        a resolved physical card. Independent of an image job on any other.
    ``UNKNOWN_CUDA_EXECUTION``
        CUDA, card unresolvable. Conservative against every CUDA domain --
        false serialisation costs throughput, and being wrong the other way
        means two jobs on one card each sized as though alone (section 6.4).
    """
    if configuration is None:
        return mc_broker.UNKNOWN_CUDA_EXECUTION
    try:
        if getattr(configuration, "uses_sycl_compute", False):
            # A fourth answer: an Intel GPU, which shares a processor with
            # another request on the same Intel GPU and with nothing else.
            return mc_broker.sycl_execution(_ordinal_of(configuration),
                                            name=getattr(configuration, "card_name", ""))
        if not configuration.uses_cuda_compute:
            return mc_broker.CPU_EXECUTION
    except Exception:
        logger.debug("Model Chain: could not read the runtime's compute device",
                     exc_info=True)
        return mc_broker.UNKNOWN_CUDA_EXECUTION
    # ``getattr`` because this is also reached with stand-ins for a
    # configuration -- a role's settings object in a test, a partially built
    # one during setup. A stand-in that cannot name its card should fall back
    # to the index it does have, not to "unknown", which would put every such
    # caller behind the conservative wait.
    return mc_broker.cuda_execution(card_of(configuration),
                                    uuid=getattr(configuration, "gpu_uuid", ""),
                                    name=getattr(configuration, "card_name", ""))


def _ordinal_of(configuration) -> int | None:
    """The SYCL ordinal a configuration names, or None when it cannot be read."""
    try:
        return int(configuration.gpu_index)
    except (TypeError, ValueError, AttributeError):
        return None


def mapped_key(model: str | None) -> str:
    """One GGUF's identity for the page cache, spelled the way the OS sees it.

    Two servers that name the same file are two mappings of one set of physical
    pages, and the only thing that decides whether they *are* the same file is
    the operating system's own idea of the path. ``normcase`` is what carries
    that: on Windows it folds case and turns every ``/`` into ``\\``, so a role
    configured through the UI and one configured from a settings file agree;
    on POSIX it is the identity function and the comparison is exact already.

    Empty for a model that cannot be named, and empty never matches anything --
    a server that will not say which file it holds is counted on its own, which
    is the direction that over-states rather than under-states a claim.
    """
    if not model:
        return ""
    try:
        return os.path.normcase(os.path.abspath(str(model)))
    except Exception:
        return ""


def host_ram_demand(configuration: Config | None,
                    placement: mc_llm_context.Placement | None = None, *,
                    vision: bool = False) -> int:
    """Host RAM this placement materially needs, as an estimate (section 10.7).

    Coarse on purpose, and it says so in the log rather than pretending to
    measure physical residency. What it must get *right* is the shape:

    * a processor placement, or Mixed Conservative, needs the model in system
      RAM. That is a real, model-size-scale claim on the host pool and is
      counted in full;
    * an Intel GPU reached through SYCL needs its whole device footprint --
      weights, cache and compute buffers, and the vision projector when
      ``vision`` says one is loaded -- because its "device memory" is the same
      pool, and counting it anywhere else would be the double count design
      intent section 4.4 forbids. It is the estimate the placement was admitted
      against, not the file size: the file is read into those buffers once
      (:func:`no_mapping_flags`) and not kept, so the buffers are what the server
      holds and what stopping it gives back. Before a placement is decided the
      file size stands in, as it always did;
    * a partial offload needs the share that is not on the card. Counted in
      proportion to the layers left behind, which is coarse and is far closer
      than either extreme;
    * a full-GPU placement needs *load headroom*, not a permanent reservation.
      Its GGUF is read through mmap and the pages the OS keeps afterwards are
      the OS's to reclaim, so counting the file size as hard host residency
      would block image work that is perfectly safe -- section 10.7 and test
      T41 are both explicit about this, and it is why this returns zero there.

    Zero when the model cannot be sized. An unknown demand admits nothing and
    reclaims nothing, which is the only honest answer.
    """
    if configuration is None or configuration.model is None:
        return 0
    try:
        size = int(Path(configuration.model).stat().st_size)
    except (OSError, ValueError, TypeError):
        return 0
    if size <= 0:
        return 0

    if getattr(placement, "uma", False):
        return _device_footprint(configuration, placement, vision) or size
    if not configuration.uses_cuda_compute or is_conservative(configuration):
        return size

    if placement is None:
        # No placement decided yet on a CUDA configuration whose mode is not
        # Conservative: the weights are going to the card, so the load-headroom
        # case applies rather than a permanent host claim.
        return 0
    if not placement.on_gpu or placement.gpu_layers == mc_llm_context.NO_LAYERS:
        # Named a card and placed nothing on it. Every weight is in system RAM
        # and every byte of it is material host demand.
        return size
    if placement.gpu_layers == mc_llm_context.ALL_LAYERS:
        return 0
    try:
        described = mc_gguf.describe(configuration.model)
        total = int(getattr(described, "block_count", 0) or 0)
    except Exception:
        return 0
    placed = int(placement.gpu_layers)
    if total <= 0 or placed <= 0 or placed >= total:
        return 0
    return int(size * (total - placed) / total)


def _device_footprint(configuration: Config, placement: mc_llm_context.Placement,
                      vision: bool) -> int:
    """An Intel placement's buffers, as estimated: 0 when the model cannot be sized."""
    try:
        found = mc_llm_context.estimate(configuration.model, placement).total_bytes
    except Exception:
        logger.debug("Model Chain: could not estimate an Intel placement's memory",
                     exc_info=True)
        return 0
    if found <= 0:
        return 0
    return int(found) + projector_bytes(configuration, vision)


def shares_the_image_card(card: int | None, configuration: Config | None = None) -> bool:
    """Whether a placement on ``card`` is competing with the image model.

    The question the plan's protection is really about. Every figure in
    :mod:`mc_plan` is about the card Forge is generating on, and a role pinned
    to a different one neither takes from that budget nor is limited by it --
    which is the whole reason somebody puts a second card in the machine.

    ``configuration`` carries the card's UUID and name, and passing it is what
    makes the answer trustworthy. Without it this compares indices, and an
    index is only meaningful inside the namespace that issued it: ``gpu_index``
    is ``nvidia-smi``'s, Forge's is the CUDA runtime's, and on the machine that
    reported this both said "0" about different cards. Every caller that has a
    configuration passes it.

    Unanswerable questions are answered *yes*, and deliberately: treating an
    unknown card as the image card keeps the placement conservative, and the
    cost of being wrong that way is a smaller language model rather than an
    image generation that runs out of memory. What has changed is how rarely
    the question is unanswerable -- a UUID settles it outright, and two
    different card names settle it in the negative even when no index can be
    translated at all.
    """
    if card is None and configuration is None:
        return True
    try:
        mine = mc_broker.cuda_execution(
            card,
            uuid=getattr(configuration, "gpu_uuid", "") if configuration else "",
            name=getattr(configuration, "card_name", "") if configuration else "")
        image = mc_broker.image_execution_domain()
    except Exception:
        logger.debug("Model Chain: could not ask which card the image side is on",
                     exc_info=True)
        return True
    if mine.uuid and image.uuid:
        return mine.uuid == image.uuid
    if mine.name and image.name and mine.name != image.name:
        return False
    if not mine.known or not image.known:
        return True
    return mine.card == image.card


def image_card_reserve(configuration: Config, reserve: int) -> int:
    """How much of a caller's image reserve a placement can take room from.

    ``reserve`` is VRAM a caller keeps clear on the image card for the
    generation that follows it -- Creative Mode's, the Neutralizer's and the
    Composer's, all :func:`mc_creative_krea.image_reserve_bytes` -- and only a
    placement on that card can take any of it. The same rule as the plan's
    cap in :func:`_spendable`, which stopped capping a placement on another
    card long ago; the reserve went on being charged everywhere.

    What that cost, from a user's log: Creative Mode on the Intel GPU, the
    Krea checkpoint about to load onto a 3090 with 20.4 GB "protected for the
    image plan", and the writer's server charged that as *shared system
    memory* -- 11.1 GB of model and 20.4 GB of another card, refused with
    18.6 GB safe, so the roll fell back to the typed prompt. The image side is
    always a CUDA card (:func:`mc_broker.image_execution_domain`), so the
    processor and an Intel GPU never take from it; a CUDA placement does when
    it is on that card, or when nobody can tell -- the conservative answer
    :func:`shares_the_image_card` gives, which costs a smaller language model
    rather than an image generation that runs out of memory.
    """
    reserve = max(int(reserve or 0), 0)
    if reserve <= 0 or not configuration.uses_cuda_compute:
        return 0
    return reserve if shares_the_image_card(card_of(configuration), configuration) else 0


_view = threading.local()
"""Which card a negotiation on this thread is pricing: ``"turn"`` for the whole of it, with
the image model out of the way, ``"beside"`` for what the image model leaves; side by side,
``"beside pictures"``, less the bytes ``kept`` for longer steps (:func:`_negotiate_beside`)."""


class _seen_as:
    """Price every placement on this thread by one view of the image card (:data:`_view`)."""

    def __init__(self, view: str, kept: int = 0):
        self.view, self.kept = view, int(kept)

    def __enter__(self):
        self.was = getattr(_view, "name", ""), getattr(_view, "kept", 0)
        _view.name, _view.kept = self.view, self.kept
        return self

    def __exit__(self, *exc):
        _view.name, _view.kept = self.was
        return False


def image_yields(configuration: "Config | None") -> bool:
    """Whether a request placed now may have the image model's card for its turn
    (:mod:`mc_card_queue`): the two take turns there, and this is not a prompt the running
    generation is itself waiting for, which goes on fitting around that generation's plan."""
    if configuration is None or getattr(_view, "name", "") == "beside":
        return False
    try:
        import mc_card_queue

        return (not mc_broker.inside_host_job() and mc_card_queue.enabled()
                and mc_card_queue.on_image_card(configuration))
    except Exception:
        logger.debug("Model Chain: could not ask whether the image card is shared by turns",
                     exc_info=True)
        return False


def _image_held(card: int | None) -> int:
    """VRAM the image model gives back when it leaves ``card`` for the language model."""
    try:
        held = max(int(mc_broker.held_bytes(
            mc_broker.FAMILY_IMAGE, card=card if card is not None else mc_broker.ANY_CARD)), 0)
        if held <= 0:
            return 0
        import mc_memory

        return max(held, int(mc_memory.image_held_bytes()))
    except Exception:
        return 0


def beside_image(configuration: "Config | None") -> bool:
    """Whether this placement stays beside the image model on its card, both working at the
    same time (*Side by side*, :mod:`mc_card_queue`)."""
    if configuration is None:
        return False
    try:
        import mc_card_queue

        return mc_card_queue.side_by_side() and mc_card_queue.on_image_card(configuration)
    except Exception:
        logger.debug("Model Chain: could not ask whether the image card is worked on side by "
                     "side", exc_info=True)
        return False


def _beside_room(already_ours: int, card: int | None) -> int:
    """What the card has for the language model beside pictures, whether one is being made or
    not: all of it that is ours to share out, less what a picture needs
    (:func:`mc_card_queue.picture_room`). A ceiling the user typed holds here too."""
    import mc_card_queue
    import mc_plan

    room = _free_vram(already_ours, card) + _image_held(card) - mc_card_queue.picture_room()
    ceiling = mc_plan.custom_cap_bytes()
    return min(room, ceiling) if ceiling > 0 else room


BESIDE_CONTEXT = 32768
"""An Automatic context this long, beside the image model, is no reason to move it."""


def _as_good(beside: "Negotiation", turn: "Negotiation") -> bool:
    """Whether the placement beside the image model runs as fast as the one with the card to
    itself: every block, expert and draft where that one has them, and no short context."""
    if beside.refusal is not None:
        return False
    one, two = beside.placement, turn.placement
    return (one.on_gpu and one.gpu_layers == two.gpu_layers
            and one.cpu_expert_layers == two.cpu_expert_layers and one.draft == two.draft
            and one.context >= min(two.context, BESIDE_CONTEXT))


def _negotiate_a_turn(configuration: "Config", gguf, **asked) -> "Negotiation":
    """The placement for the language model's turn on the image card: beside the image model
    where that costs no speed, so nothing has to move, else with the card to itself."""
    with _seen_as("turn"):
        turn = negotiate(configuration, gguf, **asked)
    with _seen_as("beside"):
        beside = negotiate(configuration, gguf, **asked)
    return beside if _as_good(beside, turn) else turn


READ_STEPS = ((2048, int(0.8 * _GB)), (1024, int(0.27 * _GB)), (512, 0))
"""How many tokens of a prompt are read at a time beside the image model, the longest step
first, with what each takes on the card more than llama.cpp's own 512: another 133 MiB for
every 512 in each of two contexts, the model's and its draft's, on the user's 3090."""


def _negotiate_beside(configuration: "Config", gguf, **asked) -> "Negotiation":
    """The placement beside the image model, its prompts read in the longest steps there is
    room for.

    With its experts in system RAM llama.cpp still reads a prompt on the card, and copies
    them there for every step of it: 5.6 s a step of 512 tokens on the user's 3090
    (2026-12-24), 78 tokens a second against 2,500 with the whole model there, 134 s before
    the first word. The room comes from a block or two more of experts, never from the
    context, the draft or a layer: where it would, the next step down is tried."""
    with _seen_as("beside pictures"):
        plain = negotiate(configuration, gguf, **asked)
    blocks = int(getattr(gguf, "block_count", 0) or 0)
    if (plain.refusal is not None or not plain.placement.on_gpu or blocks <= 0
            or _spilled_experts(plain.placement, blocks) * 2 < blocks
            or not runtime_supports(UBATCH_FLAG, configuration)):
        return plain
    two = plain.placement
    for tokens, room in READ_STEPS:
        found = plain
        if room > 0:
            with _seen_as("beside pictures", room):
                found = negotiate(configuration, gguf, **asked)
        one = found.placement
        if (found.refusal is None and found.fits and one.on_gpu
                and one.gpu_layers == two.gpu_layers and one.context == two.context
                and one.draft == two.draft):
            return _replaced(found, placement=one.with_read_step(tokens))
    return plain


UBATCH_FLAG = "--ubatch-size"
OFFLOAD_BATCH_VARIABLE = "GGML_OP_OFFLOAD_MIN_BATCH"
OFFLOAD_BATCH = 256
"""A step shorter than this is worked out where the experts are, in system RAM, rather than
copying them to the card for it (b13608, ``ggml-cuda.cu``; 32 by default). On the user's 3090
180 tokens took 4.5 s with the copy and 48 took 3.3; the processor writes 53 a second."""


def reading_flags(placement) -> list[str]:
    """``--ubatch-size`` for a start whose placement says how long a step it reads in."""
    step = int(getattr(placement, "read_step", 0) or 0)
    return [UBATCH_FLAG, str(step)] if step > 0 else []


def with_short_steps_off_the_card(command, environ):
    """``environ`` with :data:`OFFLOAD_BATCH`, for a start with :func:`reading_flags`."""
    if not isinstance(environ, dict) or UBATCH_FLAG not in command:
        return environ
    found = dict(environ)
    found.setdefault(OFFLOAD_BATCH_VARIABLE, str(OFFLOAD_BATCH))
    return found


def _clear_the_image_card(configuration: "Config", negotiated: "Negotiation", vision: bool,
                          reserve: int, beside: bool = False) -> int:
    """Move the image model off the card when this placement needs the room it holds.

    ``beside``: working side by side, which it needs only when Forge holds more than one
    picture does -- a second checkpoint, or encoders kept from the last. The next picture
    loads what it needs again; one being made is never touched."""
    if negotiated.estimate is None or not negotiated.placement.on_gpu:
        return 0
    needed = (negotiated.estimate.total_bytes + projector_bytes(configuration, vision)
              + mc_broker.safety_margin_bytes() + max(int(reserve), 0))
    if beside:
        import mc_card_queue

        if mc_card_queue.picture_inside():
            return 0
        needed += mc_card_queue.SPARE - mc_broker.safety_margin_bytes()
    try:
        import mc_memory

        return mc_memory.image_gives_way(needed, "the language model's turn on its card")
    except Exception:
        logger.warning("Model Chain: the image model could not be moved for the language "
                       "model", exc_info=True)
        return 0


def _spendable(already_ours: int = 0, card: int | None = None, *,
               image_budget: bool = True, configuration: "Config | None" = None) -> int:
    """What this placement may actually spend, which is not the same as what is free.

    Free VRAM is a reading of one instant. A generation is not one instant: the
    Creative Writer runs on a card the checkpoint has not been loaded onto yet,
    so what is free when the language model is placed is very nearly the whole
    card -- and what is free three hundred milliseconds later, when Stage 1
    loads and Stage 2 follows it, is not.

    Sizing against the reading is how a user's log comes to contain 71 server
    starts in one session, the negotiated context stepping 7168 -> 8192 -> 7168
    as consecutive generations found the card in different states, and five
    consecutive generations whose every start attempt died with ``cudaMalloc
    failed: out of memory`` on a card that had reported 22.7 GB free moments
    earlier.

    So when a plan is in force, the reading is capped by what that plan leaves
    over -- :func:`mc_plan.persistent_llm_budget` -- and the same answer comes
    back whether the checkpoint happens to be resident at this instant or not.
    That stability is the point: a placement that does not change is a server
    that does not restart, and a server that does not restart keeps llama.cpp's
    prompt cache, which is the difference between a warm second call and
    thirteen seconds of prompt evaluation.

    A learned cap from a previous reserve miss applies on top, and only ever
    downwards (rule 16: no silent promotion back to a placement that failed).

    With no plan published -- LLM Studio writing a prompt with no generation
    behind it -- this is exactly :func:`_free_vram`, which is the behaviour
    every path had before plans existed.

    Where the language model and the image model take turns on the card
    (:func:`image_yields`) it is the whole card: what is free, what this server holds and
    what the image model holds, which leaves before the start. No plan caps it -- the
    picture has the card to itself in its own turn.

    Where they work side by side (:func:`beside_image`) it is what pictures leave, whatever
    is loaded at this instant. A picture's price holds the global margin already, so the one
    the negotiation takes off is given back here, but for :data:`mc_card_queue.SPARE`.
    """
    if beside_image(configuration):
        import mc_card_queue

        room = _beside_room(already_ours, card) + mc_broker.safety_margin_bytes()
        room -= int(getattr(_view, "kept", 0) or 0)
        return max(_wangp_ceiling(room - mc_card_queue.SPARE, card, configuration), 0)
    if image_yields(configuration):
        return max(_wangp_ceiling(_free_vram(already_ours, card) + _image_held(card), card,
                                  configuration), 0)
    free = _wangp_ceiling(_free_vram(already_ours, card), card, configuration)
    if not image_budget:
        # LLM priority, on the card the user gave it priority on. The plan's
        # budget is the *image* side's reservation, and overriding that
        # reservation on one card is the entire content of what was asked for
        # -- capping by it here would make the setting unable to do the one
        # thing it says it does. The learned cap below is not lifted with it:
        # that one records an allocation the driver actually refused, and no
        # amount of permission makes a refused allocation succeed.
        try:
            import mc_plan

            learned = (mc_plan.learned_cap_bytes()
                       if shares_the_image_card(card, configuration) else 0)
        except Exception:
            return free
        return max(min(free, learned) if learned > 0 else free, 0)
    try:
        import mc_plan

        # Only an *active plan* caps anything. With none published there is no
        # image workload to protect, and the budget arithmetic would then return
        # the whole card -- measured a second way, from a second source, and
        # therefore very slightly different from the reading above. Capping one
        # measurement of the card by another measurement of the same card is not
        # a policy, it is a rounding error with the power to move experts into
        # system RAM.
        # The plan protects one card. A placement on another one is outside
        # what it is protecting, so its budget is not this placement's ceiling
        # -- capping here is what made a role on an idle second card negotiate
        # itself down to the leftovers of the card it was never going to touch.
        here = shares_the_image_card(card, configuration)
        budget = (mc_plan.persistent_llm_budget(already_ours)
                  if mc_plan.current() is not None and here else -1)
        learned = mc_plan.learned_cap_bytes() if here else 0
    except Exception:
        logger.debug("Model Chain: could not read the active plan's budget", exc_info=True)
        return free

    # -1 is "there is nothing to divide up", not "there is no room".
    if budget >= 0:
        free = min(free, budget)
    if learned > 0:
        free = min(free, learned)
    return max(free, 0)


def _wangp_ceiling(free: int, card: int | None, configuration: "Config | None") -> int:
    """``free``, capped by what WanGP leaves on its card. See :mod:`mc_wangp`.

    Ahead of the plan's budget and the learned cap, and independent of both:
    those are about the image side's claim on *its* card, and this is WanGP's
    claim on the card it is rendering on. It applies under LLM priority too --
    that setting releases image residency for the language model, and WanGP's
    is not image residency and is not anybody's to release. Not applicable is
    -1, and -1 leaves the figure exactly as it was.
    """
    try:
        import mc_wangp

        cap = mc_wangp.cap_bytes(card, configuration)
    except Exception:
        logger.debug("Model Chain: could not ask what WanGP leaves on the card", exc_info=True)
        return free
    return min(free, cap) if cap >= 0 else free


def _fits(estimate: mc_llm_context.Estimate, reserve: int, already_ours: int = 0,
          card: int | None = None, configuration: "Config | None" = None) -> bool:
    return (_spendable(already_ours, card, configuration=configuration)
            >= estimate.total_bytes + reserve)


def _shrink_context(configuration: Config, placement, gguf, reserve: int,
                    already_ours: int = 0):
    """Lower the context until the cache fits what is free, or hit the floor."""
    free = _spendable(already_ours, card_of(configuration), configuration=configuration)
    estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
    per_token = estimate.kv_bytes_per_token
    if per_token <= 0:
        return placement, estimate, ""

    budget = free - reserve - estimate.weights_bytes - estimate.compute_bytes
    affordable = int(max(budget, 0) / per_token)
    affordable = affordable // mc_llm_context.CONTEXT_GRANULARITY * mc_llm_context.CONTEXT_GRANULARITY

    if affordable >= placement.context:
        return placement, estimate, ""
    if affordable < MINIMUM_CONTEXT:
        return placement, estimate, ""

    was = placement.context
    placement = placement.with_context(affordable)
    return (placement, mc_llm_context.estimate(configuration.model, placement, gguf),
            f"context reduced from {was:,} to {affordable:,} tokens to fit the free VRAM")


EXPERT_RETRY_STEP = 2
"""How many more blocks' experts move after a load that ran out of memory anyway.

The arithmetic in :func:`_minimum_expert_layers` is planning, and planning can
be wrong in one direction that matters: llama.cpp allocates its own buffers on
top of what this module predicts, and a driver refuses an allocation for reasons
-- fragmentation, another process, a Windows limit -- that no header can see. A
start that failed is evidence that the plan was short, so the next attempt moves
two more blocks' experts rather than re-deriving the same number.

Two rather than one because a retry is not free (a failed start costs the load
time twice over), and rather than "all of them" because that is the cliff this
whole ladder exists to avoid.
"""


def _shrink_offload(configuration: Config, placement, gguf, reserve: int,
                    already_ours: int = 0,
                    expert_floor: int = mc_llm_context.NO_EXPERTS):
    """Move the model off the card in the order that costs the least speed.

    Reached only when a full-precision placement will not fit even at the
    minimum context, and the order is the whole of it:

    1. the experts of as few blocks as will cover the shortfall
       (``--n-cpu-moe N``);
    2. every expert (``--cpu-moe``), once N has reached every block anyway;
    3. whole blocks, four at a time;
    4. system RAM.

    Every block left in system RAM costs speed and gives back both its weights
    and its share of the cache, so the last two converge quickly -- and if they
    converge all the way to zero the model runs from system RAM, which is slow
    but is still an answer rather than a failure.
    """
    if gguf is None or not gguf.usable or gguf.block_count <= 0:
        return placement, mc_llm_context.estimate(configuration.model, placement, gguf), ""

    total = gguf.block_count
    free = _spendable(already_ours, card_of(configuration), configuration=configuration)
    notes: list[str] = []

    _say_if_minimum_has_no_experts(configuration, gguf)
    placement, estimate, spilled = _spill_experts(configuration, placement, gguf, reserve,
                                                  free, expert_floor)
    if spilled:
        notes.append(spilled)
    if free >= estimate.total_bytes + reserve:
        return placement, estimate, "; ".join(notes)

    for layers in range(total - 4, -1, -4):
        candidate = placement.with_layers(max(layers, 0))
        estimate = mc_llm_context.estimate(configuration.model, candidate, gguf)
        if free >= estimate.total_bytes + reserve:
            note = (f"offload reduced to {max(layers, 0)} of {total} layers on the GPU; "
                    "the rest run from system RAM and will be slower")
            if layers <= 0:
                _supersede(notes)
                note = ("the whole model was placed in system RAM -- there is not enough free "
                        "VRAM for any of it alongside what is resident; generation will be slow")
            notes.append(note)
            return candidate, estimate, "; ".join(notes)

    candidate = placement.with_layers(mc_llm_context.NO_LAYERS)
    _supersede(notes)
    notes.append("the whole model was placed in system RAM; generation will be slow")
    return (candidate, mc_llm_context.estimate(configuration.model, candidate, gguf),
            "; ".join(notes))


def _supersede(notes: list[str]) -> None:
    """Drop the rungs that a landing in system RAM has just contradicted.

    Which is all of them. Every rung above the last describes a saving made by
    leaving *part* of the model behind, and the last rung leaves all of it
    behind: reporting both produced the sentence a user sent in, which said in
    one breath that "the experts stay in system RAM and the rest of the model is
    on the GPU" and that "the whole model was placed in system RAM". Both halves
    were written by this function, the second one is the true one, and somebody
    reading the first half would go looking for a partial offload that was never
    there -- as, in that report, they did.
    """
    notes.clear()


def _spill_experts(configuration: Config, placement, gguf, reserve: int, free: int,
                   floor: int = mc_llm_context.NO_EXPERTS):
    """As few blocks' experts in system RAM as will make the model fit.

    The first rung of the ladder, and the one that used to be all-or-nothing.
    For a mixture-of-experts model the first thing to move is the experts, not
    whole blocks: they are the great majority of the weights and are consulted a
    couple at a time, while attention is small and every token touches it.
    Dropping blocks gives up both; this gives up only the idle half.

    What is new is *how much* of the idle half. ``--cpu-moe`` moves all of it,
    which for a model two gigabytes over is thirty-four blocks of experts read
    from system RAM to save a shortfall six would have covered. So the count is
    computed, tried, and stepped up only if the arithmetic was optimistic --
    and it becomes ``--cpu-moe`` exactly when it reaches every block, because at
    that point the older flag says the same thing in a spelling every build
    understands.

    Returns ``(placement, estimate, note)`` whether or not the result fits: a
    placement that still does not fit has given the caller the largest saving
    this rung has, and the caller goes on to drop blocks from it.
    """
    estimate = mc_llm_context.estimate(configuration.model, placement, gguf)
    if not gguf.mixture_of_experts or placement.all_cpu_experts:
        return placement, estimate, ""

    progressive = runtime_supports(N_CPU_MOE_FLAG, configuration)
    everything = runtime_supports(CPU_MOE_FLAG, configuration)
    if not progressive and not everything:
        # An older build that has never heard of either flag. Passing one is not
        # a slower server, it is a server that exits at startup, so this rung is
        # skipped entirely and the blocks below it do the work.
        return placement, estimate, ""

    total = gguf.block_count
    wanted = max(int(floor), int(placement.cpu_expert_layers), mc_llm_context.NO_EXPERTS)

    # A floor of ``ALL_EXPERTS`` is a start that ran out of memory with every
    # expert already elsewhere. Recomputing a smaller N from arithmetic that has
    # just been shown to be optimistic would place the next server somewhere
    # worse than the one that failed.
    if progressive and floor != mc_llm_context.ALL_EXPERTS:
        needed = _minimum_expert_layers(configuration, placement, gguf,
                                        estimate, free - reserve)
        if needed == mc_llm_context.NO_EXPERTS and wanted == mc_llm_context.NO_EXPERTS:
            # There is no shortfall to close. Only a caller asking about a
            # placement that already fits gets here, and the honest answer is
            # the placement it asked about.
            return placement, estimate, ""
        wanted = max(wanted, needed)
        while 0 < wanted < total:
            candidate = placement.with_cpu_expert_layers(wanted)
            trial = mc_llm_context.estimate(configuration.model, candidate, gguf)
            if free >= trial.total_bytes + reserve:
                return candidate, trial, _expert_note(gguf, wanted, total)
            wanted += EXPERT_RETRY_STEP

    if everything:
        candidate = placement.with_cpu_experts()
    elif total > 0:
        # ``--n-cpu-moe`` alone, asked for every block: the same placement in
        # the only spelling this build has.
        candidate = placement.with_cpu_expert_layers(total)
    else:
        return placement, estimate, ""
    trial = mc_llm_context.estimate(configuration.model, candidate, gguf)
    return candidate, trial, _expert_note(gguf, mc_llm_context.ALL_EXPERTS, total)


_said_no_experts: set = set()
"""Models already reported as dense under Mixed Minimum, so it is said once."""


def _say_if_minimum_has_no_experts(configuration: Config, gguf) -> None:
    """Say plainly when Mixed Minimum has nothing to be minimum about.

    The mode divides a model into the experts, which are most of the weights and
    are read a few per token, and everything else, which is not. A dense model
    has no such division: there is no set of weights it can give up cheaply, so
    there is no small resident placement to ask for, and the ladder below simply
    behaves as Aggressive would.

    That is a fine outcome and a bad surprise. Somebody who chose this mode
    chose it for a reason, and a card quietly filling up is exactly what they
    were trying to avoid -- so it is said, once per model, rather than left to
    be inferred from a VRAM figure.
    """
    if not is_minimum(configuration) or gguf is None or not getattr(gguf, "usable", False):
        return
    try:
        if int(gguf.expert_count) > 0:
            return
    except (AttributeError, TypeError, ValueError):
        return
    name = str(configuration.model or "")
    if name in _said_no_experts:
        return
    _said_no_experts.add(name)
    logger.info("Model Chain: Mixed Minimum has nothing to move on this backbone — it is "
                "dense, not a mixture of experts, so there is no set of weights it can "
                "give up cheaply and the placement is the one Aggressive would have "
                "chosen. Pick a mixture-of-experts backbone to get the small resident "
                "placement this mode is for.")


def _expert_note(gguf: mc_gguf.Gguf, layers: int, total: int) -> str:
    """One clause saying which experts moved and why it is the cheap thing to do."""
    why = (f"{gguf.expert_count} experts a block, {gguf.expert_used_count} consulted per "
           "token, so this costs far less speed than moving blocks")
    if layers == mc_llm_context.ALL_EXPERTS or layers >= total > 0:
        return (f"the experts stay in system RAM and the rest of the model is on the GPU — {why}")
    return (f"the experts of {layers} of {total} layers stay in system RAM and everything "
            f"else is on the GPU — {why}")


def _minimum_expert_layers(configuration: Config, placement, gguf,
                           estimate: mc_llm_context.Estimate, budget: int) -> int:
    """The fewest blocks whose experts have to leave for ``placement`` to fit.

    Solved rather than searched. The saving is linear in the number of blocks
    moved -- that is what :func:`mc_llm_context.expert_fraction_moved` says --
    so the whole-model saving is measured once and the shortfall divided by the
    per-block share of it. One estimate, one division, and the caller verifies
    the answer against the real arithmetic anyway before it uses it.

    Measured from the estimator rather than computed from ``file_bytes`` here so
    that a partial block offload is accounted for: with half the blocks already
    off the card, moving a block's experts saves half as much, and a formula in
    this function would have to know that twice.
    """
    deficit = int(estimate.total_bytes) - int(budget)
    if deficit <= 0:
        return mc_llm_context.NO_EXPERTS

    total = gguf.block_count
    if total <= 0:
        return mc_llm_context.ALL_EXPERTS
    moved = max(int(placement.cpu_expert_layers), mc_llm_context.NO_EXPERTS)
    movable = total - moved
    if movable <= 0:
        return total
    whole = mc_llm_context.estimate(configuration.model,
                                    placement.with_cpu_expert_layers(total), gguf)
    saving = int(estimate.total_bytes) - int(whole.total_bytes)
    if saving <= 0:
        # No expert weights to speak of, or a header that will not say. Moving
        # them buys nothing, and claiming a number here would spend a restart
        # finding that out.
        return mc_llm_context.ALL_EXPERTS

    # ``saving`` is what the blocks that have *not* moved yet are worth, so it
    # is divided by those and the answer is an absolute count again. The two are
    # the same number on the common path, where nothing has moved yet, and this
    # is not the place to depend on that.
    return min(moved + int(math.ceil(deficit / (saving / movable))), total)


# --------------------------------------------------------------------------- #
# What llama.cpp says it did (section 13, read back rather than assumed)
# --------------------------------------------------------------------------- #
#
# Everything above this line is a *decision*: where the model should go, given
# what is on the card. Nothing above it is evidence that llama.cpp did what it
# was told. The two came apart in a way that cost a user an afternoon -- a
# placement reported as "all layers on the GPU" generating at a fifth of the
# speed a fully-resident model on that card generates at -- and the only place
# the truth was written down was llama-server's own log, which nobody reads
# because it is a file in a folder rather than a line in the console.
#
# So it is read. Two lines of somebody else's log format, parsed leniently,
# reported once per start, and never allowed to fail a load: the placement is
# what it is whether or not this can describe it.

_LAYERS = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU")
_WEIGHTS = re.compile(r"load_tensors:\s*(.+?)\s+(?:model\s+)?buffer size\s*=\s*([0-9.]+)\s*MiB")
_CACHE = re.compile(r"(\S+)\s+KV buffer size\s*=\s*([0-9.]+)\s*MiB")
_SCRATCH = re.compile(
    r"(?:sched_reserve|llama_context|llama_new_context_with_model|llama_init_from_model|"
    r"llama_output_reserve):\s*(\S+)\s+(compute|output) buffer size\s*=\s*([0-9.]+)\s*MiB")
"""The language model's compute and output buffers, by the functions that write them.

Named by function rather than matched on any ``compute buffer size`` line,
because the vision projector writes the same words from functions of its own
(``reserve_compute_meta`` in b10621) and its memory is charged apart from the
model's, by :func:`projector_bytes`. Older builds wrote the model's from
``llama_new_context_with_model``; b10621 writes them from ``sched_reserve`` and
the output buffer from ``llama_context``.
"""
_SLOTS_BUILT = re.compile(r"\bn_seq_max\s*=\s*(\d+)")
"""How many sequences -- warm prompt caches -- the context was built for."""
_STATE_BUFFERS = re.compile(
    r"(\S+)\s+(RS|rotation|h_nextn)\s+buffer size\s*=\s*([0-9.]+)\s*MiB")
"""The buffers b13007 reports beside the cache and the compute buffer.

A hybrid model's recurrent state (``llama_memory_recurrent: CUDA0 RS buffer
size``), the Hadamard rotation a quantized cache is written through
(``init_rotation``), and the draft context's copy of the target's hidden states
(``h_nextn_dev_alloc``). Small but real, and on the card: the 5090's million-
token start held 139.62 + 2.66 + 2.50 + 64.06 MiB of them."""
_NEW_CONTEXT = re.compile(r"llama_context:\s*constructing llama_context")
"""Where one llama_context's report ends and the next one's begins.

A start with a draft (MTP) builds two -- the conversation's and the draft's --
and each reserves a compute buffer of its own under the same name. The last
report *within* a context replaces the earlier ones (a reserve made again is
the same buffer); across contexts they add up. Kept per context, the 5090's
start read 5,324.24 + 2,989.50 MiB of compute; read as one, the draft's 2,989.50
had overwritten the conversation's."""
_PROJECTED = re.compile(
    r"projected to use\s+(\d+)\s*MiB of device memory vs\.\s*(\d+)\s*MiB of free device memory")
"""llama.cpp's own projection, a second into a start (b13007's ``common/fit.cpp``).

Measured, not estimated: the fit builds the contexts it is about to build --
the conversation's and a draft's -- without allocating them, and reads the
sizes back. It leaves out the vision projector and the draft's hidden-state
buffer, and with ``--n-gpu-layers`` given it changes nothing: it says, and the
start goes on. See :class:`_ProjectionGuard`."""
_PROJECTOR_WORST = re.compile(r"worst-case memory usage of mmproj is\s*([0-9.]+)\s*MiB")
"""What b13007 says the vision projector will take on the device, at the start."""

# The second format, and the reason there is a second one. A 2025 build logs
# none of the three above: it fits the model to the device itself, says so, and
# leaves the per-buffer accounting out of the server log entirely. What it does
# say is what the context ended up as, what it saw free on the card, why a load
# failed, and -- after every request -- how fast that request actually ran,
# which is the number the whole placement argument is really about.
_GRANTED = re.compile(r"n_ctx_seq\s*\((\d+)\)")
_DEVICE = re.compile(r"-\s*(CUDA\d+|GPU\d+)\s*:.*?\(\s*(\d+)\s*MiB,\s*(\d+)\s*MiB free\s*\)")
_DEVICE_AT_LOAD = re.compile(
    r"using device\s+([A-Za-z]+\d+)\s*\(.*?\)[^\n]*?-\s*(\d+)\s*MiB free")
"""The third spelling: what the loader itself saw free on each device it used.

A 2026 build writes ``using device CUDA0 (NVIDIA GeForce RTX 3090)
(0000:01:00.0) - 22700 MiB free`` as it opens the model, with no total beside
it. Read as a device line with the total unknown, because it answers the
question that matters -- what the card had when llama.cpp looked -- and a
reading from inside the process that did the allocating is the one this
extension cannot take for itself.
"""
_ALLOC_FAILED = re.compile(
    r"allocating\s+([0-9.]+)\s*MiB on device\s*(\d+):\s*(?:cudaMalloc|.*?)\s*failed:?\s*(.*)")
_LOAD_FAILED = re.compile(r"(?:error loading model|failed to load model|exiting due to)[^\n]*")
_UNKNOWN_ARCHITECTURE = re.compile(r"unknown model architecture:\s*'([^']+)'")
"""llama.cpp's line for a model newer than the build: Qwen4 (``qwen4exp``) on b10621."""
_NO_DEVICE = re.compile(
    r"invalid value for main_gpu:\s*(-?\d+)\s*\(available devices:\s*0\s*\)")
"""A start told to use a GPU by a process that can see none. See :func:`without_gpu_selection`."""
_DEVICE_GONE = re.compile(
    r'error while handling argument "--device":\s*invalid device:\s*(\S+)')
"""The card was named on the command line and llama.cpp could not find it.

The sibling of :data:`_NO_DEVICE`, and the more alarming one, because it fires
on installations where the same token worked seconds earlier. From one user's
log, 31 starts in a single session died here while 86 others enumerated
``CUDA0 : NVIDIA GeForce RTX 3090`` perfectly well.

It is an argument-parsing failure, so it happens before the model is opened and
leaves nothing else in the log to go on. What makes it a *memory* symptom
rather than a configuration one is where it appears: interleaved with
``cudaMalloc failed: out of memory`` on the same card, during the stretch of
the session where the image side was holding nearly all of it. A CUDA context
needs VRAM of its own before any device can be enumerated, and a process that
cannot create one registers no CUDA devices at all -- at which point the
perfectly correct ``--device CUDA0`` on the command line names a device that,
for this process, does not exist.

So it is treated as an out-of-memory failure: the start is retried with more
headroom, exactly as an allocation failure would be, rather than being reported
as a permanent misconfiguration the user is asked to go and fix.
"""
_SPEED = re.compile(
    r"(prompt eval|eval) time\s*=.*?\(\s*[0-9.]+ ms per token,\s*([0-9.]+) tokens per second\)")

SYSTEM_BUFFERS = ("cpu", "host")
"""Buffer names that mean system RAM rather than the card.

llama.cpp names a buffer for the backend that owns it -- ``CUDA0``, ``CPU``,
``CPU_Mapped``, ``CUDA_Host``. The first word is the part that says where the
memory is, except for ``CUDA_Host``, which is pinned *system* memory and is
matched here by its second word rather than its first.
"""

SYSTEM_SHARE_WARNING = 0.10
"""Share of the weights in system RAM that is worth a warning.

Not zero. A full offload still leaves a token-embedding buffer on the host for
many models, and a warning that fires on every load is a warning nobody reads.
A tenth of the model in system RAM is not that: it is the difference between a
reply that streams and one that crawls.
"""


@dataclass(frozen=True)
class Offload:
    """What llama.cpp reported about the load it just did."""

    layers: int = 0
    total_layers: int = 0
    weights: tuple[tuple[str, float], ...] = ()
    cache: tuple[tuple[str, float], ...] = ()
    granted_context: int = 0
    """The context llama.cpp settled on, which is not always the one asked for:
    a build with its own fitter adjusts it to what it thinks will fit."""
    device_free: tuple[tuple[str, int, int], ...] = ()
    """``(device, total MiB, free MiB)`` as llama.cpp saw it at start."""
    scratch: tuple[tuple[str, float], ...] = ()
    """The compute and output buffers, ``("SYCL0 compute", MiB)``, and the
    recurrent state, rotation and hidden-state buffers beside them: within one
    llama_context the last each buffer was reported at, because a reserve made
    again replaces the one before it, and summed over the contexts a start
    builds -- a draft's beside the conversation's (:data:`_NEW_CONTEXT`)."""
    granted_slots: int = 0
    """The sequences -- warm prompt caches -- llama.cpp built the context for."""
    projected: tuple[int, int] = ()
    """``(projected MiB, free MiB)``: what llama.cpp's fit said the start would
    take on the device and what the device had free when it looked."""
    projector_worst: float = 0.0
    """The vision projector's worst case on the device, in MiB, as b13007 says
    it at the start; 0 when no projector was loaded or the build does not say."""

    @property
    def known(self) -> bool:
        return bool(self.total_layers or self.weights or self.granted_context
                    or self.device_free)

    @staticmethod
    def _bytes(buffers, system: bool) -> int:
        return int(sum(size for name, size in buffers
                       if _is_system(name) is system) * _MB)

    @property
    def system_bytes(self) -> int:
        return self._bytes(self.weights, True)

    @property
    def device_bytes(self) -> int:
        return self._bytes(self.weights, False)

    @property
    def device_resident_bytes(self) -> int:
        """Weights and cache llama.cpp says it put on a card, together.

        The report's own answer to the question the free-VRAM difference is a
        proxy for. Smaller than the difference by the compute buffers and the
        context, which the report does not itemise, and never inflated by
        anything else on the machine moving in between two readings.
        """
        return self._bytes(self.weights, False) + self._bytes(self.cache, False)

    @property
    def footprint_bytes(self) -> int:
        """Every buffer llama.cpp says the language model holds, wherever it is.

        The weights on the device and on the host, the cache, and the compute
        and output buffers: for an Intel GPU, whose device memory is the
        system's, the whole of what the server took from system RAM, read from
        the process that allocated it. Not the vision projector's, which is
        charged apart (:func:`projector_bytes`).

        0 unless the report itemised both the weights and the cache. A report
        missing either describes part of a server, and recording a part as the
        whole would price the next start too low.
        """
        if not self.weights or not self.cache:
            return 0
        return int(sum(size for _name, size in self.weights + self.cache + self.scratch)
                   * _MB)

    @property
    def device_footprint_bytes(self) -> int:
        """Every buffer llama.cpp says the language model holds on a card.

        Weights, cache, compute and output buffers, recurrent state and the
        draft's hidden states, wherever they are not system RAM -- the card's
        half of :attr:`footprint_bytes`, and the vision projector's not among
        them. 0 unless the report itemised both the weights and the cache.

        On Windows this is the figure to believe after an overflow. The CUDA
        driver's system-memory fallback lets an allocation past the card
        succeed into shared system memory, so the card's free memory reads
        nearly nothing afterwards whatever was allocated: from the user's log
        (2026-12-06), 30.9 GB "taken" on a card llama.cpp had put 31.9 GB of
        buffers on, beside a 1.1 GB projector, with 30.3 GB free when it began.
        """
        if not self.weights or not self.cache:
            return 0
        return self._bytes(self.weights + self.cache + self.scratch, False)

    @property
    def free_at_start_bytes(self) -> int:
        """What the card had free when llama.cpp looked, from its own report;
        0 when it did not say."""
        if self.projected:
            return int(self.projected[1]) * _MB
        frees = [free for _device, _total, free in self.device_free if free > 0]
        return int(min(frees)) * _MB if frees else 0

    @property
    def overflow_bytes(self) -> int:
        """How far past the card's free memory llama.cpp's buffers went, or 0.

        The device footprint and the projector's worst case, against what the
        card had free when the start looked. Anything above zero did not fit on
        the card: on Windows the driver puts it in shared system memory (the
        sysmem fallback) and every read of it crosses PCIe.
        """
        free = self.free_at_start_bytes
        held = self.device_footprint_bytes
        if free <= 0 or held <= 0:
            return 0
        return max(int(held + self.projector_worst * _MB) - free, 0)

    @property
    def system_share(self) -> float:
        total = self.system_bytes + self.device_bytes
        return self.system_bytes / total if total else 0.0

    @property
    def spilled(self) -> bool:
        """Whether enough of the weights are in system RAM to explain a slow reply."""
        return self.system_share >= SYSTEM_SHARE_WARNING

    def describe(self) -> str:
        parts = []
        if self.total_layers:
            parts.append(f"{self.layers}/{self.total_layers} layers on the GPU")
        for name, size in self.weights + self.cache:
            parts.append(f"{name} {size * _MB / _GB:.1f} GB")
        if self.granted_context:
            parts.append(f"{self.granted_context:,} token context")
        for device, total, free in self.device_free:
            parts.append(f"{device} {free * _MB / _GB:.1f} GB free"
                         f"{f' of {total * _MB / _GB:.1f} GB' if total else ''} at start")
        return ", ".join(parts)


def _is_system(name: str) -> bool:
    return any(word in name.casefold() for word in SYSTEM_BUFFERS)


def read_offload(text: str) -> Offload:
    """Parse llama.cpp's load report out of ``text``.

    Lenient by construction: this is somebody else's log format, it has changed
    before, and every field is optional. What comes back from a version that
    writes it differently is an empty report, which reads as "could not tell"
    rather than as "nothing was offloaded" -- the distinction matters, because
    only one of those is worth warning somebody about.
    """
    found = _LAYERS.search(text)
    layers, total = (int(found.group(1)), int(found.group(2))) if found else (0, 0)
    weights = tuple((name.strip(), float(size)) for name, size in _WEIGHTS.findall(text))
    cache = tuple((f"{name.strip()} KV", float(size)) for name, size in _CACHE.findall(text))
    granted = _GRANTED.findall(text)
    devices = tuple((name, int(total_mib), int(free_mib))
                    for name, total_mib, free_mib in _DEVICE.findall(text))
    if not devices:
        devices = tuple((name.upper(), 0, int(free_mib))
                        for name, free_mib in _DEVICE_AT_LOAD.findall(text))
    scratch: dict[str, float] = {}
    for part in _NEW_CONTEXT.split(text):
        # One llama_context at a time: a reserve made again within a context
        # replaces its buffer, and a second context (a draft's) adds its own.
        within: dict[str, float] = {}
        for name, kind, size in _SCRATCH.findall(part):
            within[f"{name.strip()} {kind}"] = float(size)
        for name, kind, size in _STATE_BUFFERS.findall(part):
            within[f"{name.strip()} {kind}"] = within.get(f"{name.strip()} {kind}", 0.0) \
                + float(size)
        for key, size in within.items():
            scratch[key] = scratch.get(key, 0.0) + size
    slots = _SLOTS_BUILT.findall(text)
    found = _PROJECTED.search(text)
    worst = _PROJECTOR_WORST.search(text)
    return Offload(layers=layers, total_layers=total, weights=weights, cache=cache,
                   granted_context=int(granted[-1]) if granted else 0,
                   device_free=devices, scratch=tuple(scratch.items()),
                   granted_slots=int(slots[-1]) if slots else 0,
                   projected=(int(found.group(1)), int(found.group(2))) if found else (),
                   projector_worst=float(worst.group(1)) if worst else 0.0)


def _calibrate_shared_memory(configuration: Config, placement: mc_llm_context.Placement,
                             offload: Offload | None) -> int:
    """Price the next Intel start of this placement at what this one took.

    Returns the footprint llama.cpp reported, or 0 when its log itemised none.

    An Intel start is admitted against what system RAM can spare above the
    reserve (:func:`_negotiate_uma`), so the estimate it is admitted at is the
    whole margin between the machine and its floor. A card's start corrects its
    estimate from the VRAM the card lost (:func:`mc_llm_context.record_observation`);
    an Intel start never did, because nothing outside the process measures
    shared memory -- and the estimate's weakest term, the coarse compute
    allowance, stood in for every start. From a user's log, a Gemma 4 26B-A4B
    with six warm caches was admitted at 17.1 GB against 17.3 GB safe, and
    llama.cpp's own buffers came to 16.1 GB before its vision projector: the
    estimate had no place for the compute and output buffers or for the host's
    copy of the embeddings that a model with tied embeddings keeps beside the
    device's. System RAM after the load read 1.7 GB, under the 2.0 GB floor, and
    stayed near it for the rest of the session.

    llama.cpp itemises what it allocated (:attr:`Offload.footprint_bytes`), from
    inside the process that allocated it, and that is recorded as this
    placement's measurement -- filed under the caches and the context llama.cpp
    says it built, which are the ones the buffers belong to. The next start of
    the same model and placement is priced at it, so the warm caches a user
    asked for are given back to one, and then the context gives ground, when the
    full set would take the machine below its floor. The vision projector is
    not part of it: it is charged apart, by :func:`projector_bytes`.
    """
    measured = offload.footprint_bytes if offload is not None else 0
    if measured <= 0:
        return 0
    built = placement
    if offload.granted_slots > 0 and offload.granted_slots != built.slots:
        built = built.with_slots(offload.granted_slots)
    if offload.granted_context > 0 and offload.granted_context != built.context:
        built = built.with_context(offload.granted_context)
    try:
        mc_llm_context.record_observation(configuration.model, built, measured)
    except Exception:
        logger.debug("Model Chain: could not record what the Intel server took",
                     exc_info=True)
    return measured


@dataclass(frozen=True)
class Speculation:
    """How much of the draft was accepted, when llama.cpp said.

    The number that decides whether speculative decoding was worth having.
    Drafted tokens cost a forward pass through the draft heads whether or not
    they are kept; accepted ones are full forward passes that did not have to
    happen. A low acceptance rate is an accelerated run that is slower than an
    ordinary one, and it is invisible without this.

    Absent rather than zero when the log said nothing, which is a distinction
    the panel needs: "no drafted tokens were accepted" and "this build does not
    report acceptance" are not the same news.
    """

    drafted: int = 0
    accepted: int = 0
    known: bool = False

    @property
    def acceptance(self) -> float:
        """Accepted over drafted, or zero when nothing was drafted."""
        return self.accepted / self.drafted if self.drafted > 0 else 0.0

    def describe(self) -> str:
        if not self.known or self.drafted <= 0:
            return ""
        return (f"{self.accepted:,} of {self.drafted:,} drafted tokens accepted "
                f"({self.acceptance * 100:.0f}%)")


_SPECULATION = re.compile(
    r"n_draft(?:ed)?\s*[=:]\s*(\d+)[^\n]*?n_accept(?:ed)?\s*[=:]\s*(\d+)"
    r"|draft\s+acceptance[^\n]*?(\d+)\s*(?:accepted\s*)?/\s*(\d+)",
    re.IGNORECASE)
"""The shapes llama.cpp has printed speculative counters in.

b13007 and b13608 both write ``draft acceptance = 0.71000 (  213 accepted /   300
generated)``; the older ones had the two numbers with nothing between them.
None is load-bearing: a build that prints another shape reports
:attr:`Speculation.known` as False, the panel says
the runtime did not report acceptance, and nothing else changes. Parsing a log
is the only way to get this figure from another process, and a parser that
*failed loudly* when a log format moved would break generation for a statistic.
"""


def read_speculation(text: str) -> Speculation:
    """Drafted and accepted token counts from a slice of llama-server's log."""
    found = None
    for match in _SPECULATION.finditer(text or ""):
        found = match
    if found is None:
        return Speculation()
    if found.group(1) is not None:
        return Speculation(int(found.group(1)), int(found.group(2)), True)
    return Speculation(int(found.group(4)), int(found.group(3)), True)


@dataclass(frozen=True)
class Failure:
    """Why a start failed, and whether a smaller placement would help."""

    text: str = ""
    out_of_memory: bool = False
    bad_argument: str = ""
    """The option llama.cpp refused, when it died at argument parsing.

    A different kind of failure from every other one here, and the difference
    is who is at fault. Out of memory is a fact about the machine and the
    answer is to ask for less of it; an argument llama.cpp will not take is a
    fact about *this extension* -- a flag added on the strength of a help text
    that said less than it seemed to -- and the answer is to stop adding it.
    Nothing about the model is wrong, so nothing about the model should be
    given up over it."""
    bad_value: str = ""
    """The value it refused, where the message named one."""

    def __bool__(self) -> bool:
        return bool(self.text)


# --------------------------------------------------------------------------- #
# What this build of llama-server can be asked for
# --------------------------------------------------------------------------- #

CPU_MOE_FLAG = "--cpu-moe"
"""Keep every expert tensor in system RAM, everything else on the card."""

N_CPU_MOE_FLAG = "--n-cpu-moe"
"""Keep the expert tensors of the first N blocks in system RAM, and no more.

The finer-grained half of :data:`CPU_MOE_FLAG`, and the one worth reaching for
first. ``--cpu-moe`` is a cliff: a model two gigabytes too large for a card
moves *all* of its experts into system RAM and generates at the speed of the
slowest thing in the path, when the first six blocks' worth would have covered
the shortfall and left the other thirty-four on the GPU.

Newer than ``--cpu-moe`` in llama.cpp, so the two are asked about separately and
neither is assumed from the other -- see :func:`runtime_capabilities`. A build
that has one, the other, or neither is a build this module still places.
"""

FLASH_ATTENTION_FLAG = "--flash-attn"
"""Fused attention kernels. A CUDA thing: worth nothing with no layers offloaded."""

NO_MMAP_FLAG = "--no-mmap"
"""Read the weights into memory instead of mapping the file.

Added for two placements and no other.

The one that overrides some tensors to the processor while the rest stay on
the card. llama.cpp warns about that combination itself -- ``tensor overrides
to CPU are used with mmap enabled -- consider using --no-mmap for better
performance`` -- because an overridden tensor is reached through the page cache
on every token rather than out of a buffer of its own.

And the Intel GPU, whose "device memory" is system RAM. A mapped load copies
each tensor out of the mapping into a SYCL buffer, and llama.cpp cannot give
back the parts of a mapping it has finished with on Windows, so the whole file
stayed in the process beside the device's copy: the model was in system RAM
twice. From a user's log, a 12.5 GB Gemma 4 on the Arc took 34.4 GB of free RAM
at every start -- 19.4 GiB of device buffers and the 12.5 GiB file again. The
mapping bought nothing in return: every token reads the device's copy. Without
it the file is read once into the buffers it ends up in, and the server holds
what :func:`host_ram_demand` charges for it.

It is not added to a placement that is entirely in system RAM. That is
llama.cpp's ordinary processor path, mapping is its default there for good
reasons -- the mapping *is* the weights there, shared by every server that
names the file -- and the flag would trade a slower start for nothing.
"""

LOAD_MODE_FLAG = "--load-mode"
"""How llama.cpp reads the weights, and ``--no-mmap``'s replacement.

``--load-mode none`` is exactly what ``--no-mmap`` was: b10621's handler for
the old flag sets ``load_mode = LLAMA_LOAD_MODE_NONE``, and ``--load-mode`` has
existed beside it since before that release. b12971 removed ``--no-mmap``
outright, and because a flag is only ever passed when the build's help names
it, a b13007 start would have dropped it without a word and mapped the file
again -- the Intel GPU's model in RAM twice, as before :data:`NO_MMAP_FLAG` was
added. So the new spelling is asked for first and the old one only from a build
that has no other (:func:`no_mapping_flags`), and the two are never passed
together: b10621 warns about that and takes the last.

One thing it does not stop, and is not meant to: a tensor over 4 GiB that
llama.cpp reads lazily (``--lazy-mode auto``, the default) is mapped whatever
the load mode says. Qwen4's n-gram table is such a tensor -- read from disk as
it is used, which is the whole point of keeping it in a file of its own.
"""


def no_mapping_flags(configuration) -> list[str]:
    """The flags that read the weights into buffers instead of mapping the file.

    ``--load-mode none`` from a build that has it, ``--no-mmap`` from an older
    one that does not, and nothing from a build that has neither.
    """
    if runtime_supports(LOAD_MODE_FLAG, configuration):
        return [LOAD_MODE_FLAG, "none"]
    if runtime_supports(NO_MMAP_FLAG, configuration):
        return [NO_MMAP_FLAG]
    return []


NO_KV_OFFLOAD_FLAG = "--no-kv-offload"
"""Keep the key/value cache in system RAM rather than on the card.

Mixed Conservative's, and only its. The mode's promise is that nothing of this
model persists in VRAM, and a KV cache is the one thing that would grow there
all through a generation while the layer count sat honestly at zero -- an 8k
context of f16 cache on a 26B model is over a gigabyte of exactly the VRAM the
image plan was told it could have.
"""

OP_OFFLOAD_FLAG = "--op-offload"
"""Let the card execute host-tensor operations it supports.

The half of Mixed Conservative that makes it faster than the processor alone:
no weights move, but the multiplications can still happen on the card. Passed
only when the build advertises this exact spelling. Several builds enable it by
default and expose only ``--no-op-offload`` to turn it off, and on those
``runtime_supports`` answers False and nothing is passed -- which is the right
answer, because the behaviour is already what this mode wants.
"""

FULL_ATTENTION_WINDOW_FLAG = "--swa-full"
"""Keep the whole key/value cache, rather than a sliding window of it.

A sliding-window model -- Gemma is one, at ``n_swa = 1024`` -- keeps only a
window of the cache for most of its blocks, and llama.cpp can therefore only
*resume* a cached prompt at one of the context checkpoints it took on the way
past. That turns a nearly-free warm turn into a mostly-cold one. From a user's
log, on three consecutive Krea rolls that shared a 668-token instruction:

    slot get_availabl: selected slot by LCP similarity, sim_best = 0.630
    slot update_slots: restored context checkpoint (pos_max = 460, n_past = 460)
    slot update_slots: erased invalidated context checkpoint (n_swa = 1024)
    slot print_timing: prompt eval time = 21335 ms / 601 tokens

668 tokens matched; 460 were resumed; the other 208 were processed again
because the only checkpoint below the divergence was at 460. At the 28 tokens
a second that placement was managing, those 208 tokens are seven seconds of a
user watching a progress bar before the first character appears.

With the full cache there are no checkpoints to land on and no window to fall
out of: llama.cpp resumes at the exact length of the common prefix. What it
costs is the memory the window was saving -- which this extension has always
budgeted for anyway, because :func:`mc_llm_context.estimate` sizes the cache at
the full context for every block. So the reserve does not move; reality merely
stops being cheaper than the arithmetic that placed it.

*The full cache on every device, the Intel GPU included, by default.* For a
while the Intel GPU kept the window, because its memory is the system's: on the
26B-A4B backbone at 8,192 tokens with six warm caches the full cache is 5.6 GB
of it against 1.5 GB for the window (510 + 5,100 MiB of key/value buffers in
one user's log). Two things measured afterwards, on that user's Arc, put the
full cache back. The window makes llama.cpp take checkpoints, and a prompt is
read in separate batches to take them -- at the last user message and four and
516 tokens before the end -- so a turn that continues the thread was read in
3.6 batches on average, where the full cache reads it in one; on SYCL a
mixture-of-experts batch costs about 1.5 s before its first token
(``ggml_sycl_mul_mat_id`` waits on the host once per layer), so at those figures
the window cost about four seconds a turn. And a saved prompt cache
(:mod:`mc_llm_slot_cache`) can only be resumed exactly on the full cache. The
window stays a choice (:data:`OPT_FULL_WINDOW`), and when it is chosen
:data:`CHECKPOINT_SPACING_FLAG` is passed with it, so an edit far back in the
thread re-reads at most :data:`CHECKPOINT_SPACING` tokens more than the edit
itself rather than the whole thread.
"""

CHECKPOINT_SPACING_FLAG = "--checkpoint-min-step"
CHECKPOINT_SPACING = "2048"
"""How far apart llama.cpp keeps its context checkpoints when the window is kept.

A checkpoint is a copy of the sliding-window part of the cache -- about 160 MB
for the 26B-A4B backbone with a q8_0 cache, twice that at f16 -- taken at the
start of a user message when the last one is at least this many tokens behind,
kept up to thirty-two deep, and the only place a sliding-window model can
resume a cached prompt. llama.cpp's default spacing equals the context, so
only the tail of the last prompt is ever resumable and an edit anywhere
earlier re-reads the whole thread. At 2,048 tokens a thread that fills the
context holds four or five of them, a gigabyte or so of system RAM on a slot,
and an edit re-reads at most that far back.
"""

OPT_FULL_WINDOW = "model_chain_llm_full_window"

FULL_WINDOW_AUTO = "auto"
FULL_WINDOW_ALWAYS = "always"
FULL_WINDOW_NEVER = "never"

FULL_WINDOW_MODES = (
    (FULL_WINDOW_AUTO, "Automatic — the full cache on every device, which is what placement "
                       "has always charged for"),
    (FULL_WINDOW_ALWAYS, "Always the full cache — any cached prompt resumes exactly, for the "
                         "memory of the whole context on every block"),
    (FULL_WINDOW_NEVER, "Always the window — llama.cpp resumes from its checkpoints, for a "
                        "cache a quarter the size"),
)
"""Whether a sliding-window model runs with the full cache. See
:data:`FULL_ATTENTION_WINDOW_FLAG` for what each choice costs."""


def full_window_mode() -> str:
    return mc_broker.resolve(mc_broker.option(OPT_FULL_WINDOW, FULL_WINDOW_AUTO),
                             FULL_WINDOW_MODES, FULL_WINDOW_AUTO)


def full_window_wanted(configuration: Config | None, placement) -> bool:
    """Whether ``--swa-full`` is wanted: on every device unless the window was chosen.

    ``configuration`` and ``placement`` are no longer consulted -- the Intel GPU
    kept the window by default until the batches it costs were measured (see
    :data:`FULL_ATTENTION_WINDOW_FLAG`) -- and are kept so that a rule by device
    can come back without changing every caller.
    """
    return full_window_mode() != FULL_WINDOW_NEVER


def window_flags(configuration: Config, placement) -> list[str]:
    """The full cache, or the window with its checkpoints spaced -- each only
    when the build has the flag for it."""
    if runtime_supports(FULL_ATTENTION_WINDOW_FLAG, configuration) \
            and full_window_wanted(configuration, placement):
        return [FULL_ATTENTION_WINDOW_FLAG]
    if runtime_supports(CHECKPOINT_SPACING_FLAG, configuration):
        return [CHECKPOINT_SPACING_FLAG, CHECKPOINT_SPACING]
    return []

LOG_VERBOSITY_FLAG = "--log-verbosity"
LOAD_REPORT_VERBOSITY = "4"
"""Ask a newer llama.cpp to write the load report it hides by default.

Every figure this module reads back after a start -- how many layers reached
the card, how large each device buffer is, what the card had free when the
server looked -- comes from the library's *informational* log lines. A 2026
build demoted those: its ``common_get_verbosity`` maps the library's INFO
level to its own ``trace`` threshold (4), while the server starts at ``info``
(3). So ``load_tensors: offloaded 41/41 layers to GPU`` and ``CUDA0 model
buffer size = 15600.00 MiB`` are no longer written unless somebody asks, and
the console line "llama.cpp wrote no load report this run" became true of
every start on such a build.

From a user's log, on exactly such a build: the free-VRAM difference said a
16 GB model had taken 0.1 GB, the shortfall warning fired, and there was no
report anywhere to say which of the two was lying. The flag is passed only
when the build's own help text names the scale on which four means trace --
an older build spells the same flag with a different scale, and a number that
means "debug everything" there would fill the log with every request body.
"""

_TRACE_SCALE = re.compile(r"--log-verbosity[\s\S]{0,900}?\b4\s*:\s*trace", re.IGNORECASE)
"""The help text of a build whose load report sits at verbosity four."""

OPTIONAL_FLAGS = frozenset({
    CPU_MOE_FLAG, N_CPU_MOE_FLAG, FLASH_ATTENTION_FLAG, NO_MMAP_FLAG, LOAD_MODE_FLAG,
    NO_KV_OFFLOAD_FLAG, OP_OFFLOAD_FLAG, FULL_ATTENTION_WINDOW_FLAG,
    CHECKPOINT_SPACING_FLAG, LOG_VERBOSITY_FLAG, mc_llm_slot_cache.SLOT_SAVE_FLAG,
    mc_llm_template.TEMPLATE_FILE_FLAG, mc_llm_control_vector.FLAG,
    mc_llm_accel.SPEC_TYPE_FLAG, mc_llm_accel.SPEC_MAX_FLAG, mc_llm_accel.DRAFT_MODEL_FLAG,
    mc_llm_accel.DRAFT_LAYERS_FLAG, mc_llm_prompt_ram.FLAG,
})
"""Every flag this extension *chooses* to append, and none that it must.

The list matters because it decides who is blamed for a start that died at
argument parsing. A flag on this list being refused means the help text
promised more than the build delivers, the flag can simply be left off, and
nothing about the model is wrong. ``--device``, ``--model`` and the rest of the
vendored launcher's fixed line are deliberately absent: those are not optional,
a refusal of one is a real misconfiguration, and each already has a diagnosis
of its own that says far more than this branch could.
"""


_BAD_ARGUMENT = re.compile(
    r'error while handling argument "(--[a-z0-9-]+)"\s*:\s*([^\n]+)', re.IGNORECASE)
_BAD_VALUE = re.compile(r"unknown [a-z ]*type:\s*(\S+)", re.IGNORECASE)
"""llama.cpp's own words when it will not take an option, and the value it named.

Both are best-effort and neither is load-bearing: a message these do not match
is an ordinary start failure, reported as one. What they buy is the difference
between "this backbone would not start" -- which is what the user saw, and is
false -- and "this flag was wrong", which is actionable and true.
"""

_HELP_TIMEOUT = 20
_capabilities: dict[tuple, str] = {}
_capabilities_lock = threading.Lock()


def runtime_capabilities(configuration: Config | None = None) -> frozenset:
    """Every long option this llama-server build advertises, or an empty set.

    Asked of the binary rather than assumed from a version string, because
    there is no version string: the runtime is whatever build the user copied
    in, and the two flags this module wants to add were added to llama.cpp at
    different times and spelled differently before that. A flag that is passed
    to a build which does not know it is not a slower server, it is a server
    that exits at startup -- which is exactly the failure this extension spent a
    week on already.

    Cached per executable and modification time, so adopting a new build asks
    again and an ordinary start asks nothing.
    """
    text = _capability_text(configuration)
    if not text:
        return frozenset()
    return frozenset(re.findall(r"(--[a-z0-9][a-z0-9-]+)", text))


def _runtime_stamp(configuration: Config | None = None):
    """``(path, mtime)`` for the executable in force, or ``None``.

    The cache key everything in this section is filed under. Adopting a new
    build changes the modification time, so a replaced runtime asks again
    rather than inheriting what the previous one said.
    """
    try:
        configuration = configuration or config()
        executable = configuration.runtime
        if executable is None or not Path(executable).is_file():
            return None
        return (str(executable), Path(executable).stat().st_mtime)
    except Exception:
        return None


def _capability_text(configuration: Config | None = None) -> str:
    """``llama-server --help``, whole, cached per executable.

    The text rather than the parsed flag set, because two questions are asked
    of it now: which long options exist, and which *values* an enumerated
    option lists. Parsing it twice from one subprocess run is free; running the
    subprocess twice is twenty seconds on a cold start.
    """
    stamp = _runtime_stamp(configuration)
    if stamp is None:
        return ""
    with _capabilities_lock:
        found = _capabilities.get(stamp)
    if found is not None:
        return found

    found = _read_capabilities(stamp[0])
    with _capabilities_lock:
        _capabilities[stamp] = found
    return found


def _read_capabilities(executable) -> str:
    """``llama-server --help``, as one string. Empty when it cannot be asked."""
    try:
        finished = subprocess.run(
            [str(executable), "--help"], capture_output=True, text=True,
            timeout=_HELP_TIMEOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        logger.debug("Model Chain: could not ask llama-server what it supports",
                     exc_info=True)
        return ""
    text = f"{finished.stdout or ''}\n{finished.stderr or ''}"
    logger.debug("Model Chain: llama-server's help is %d characters", len(text))
    return text


def runtime_supports(flag: str, configuration: Config | None = None) -> bool:
    """Whether this build advertises ``flag``. False when it cannot be asked."""
    return flag in runtime_capabilities(configuration)


_rejected: dict[tuple, set] = {}
"""Enumerated values a build printed in its help and then refused at startup.

Session-scoped, keyed the way :data:`_capabilities` is. It exists because the
help text can be *wrong by omission*: an option's usage line lists the values
that build takes, and a build whose list this module misread -- or which takes
the value only in combination with something else -- rejects it at startup and
exits. Without this, every subsequent start would make the same doomed attempt
and pay the same three seconds for it.

Not persisted. Relearning it once per session costs one failed start, and a
file on disk claiming a runtime cannot do something would outlive the runtime
being replaced.
"""


def runtime_accepts(flag: str, value: str, configuration: Config | None = None) -> bool:
    """Whether this build takes ``value`` for ``flag``, as far as it will say.

    A second question, and the one whose absence cost a user their model
    switch. ``--spec-type`` has been in llama.cpp since the speculative
    framework landed, so :func:`runtime_supports` answers yes for it on every
    build in the wild; *which types* it accepts is an enumeration that has
    grown release by release, and a build handed one it does not have prints
    ``error while handling argument "--spec-type": unknown speculative type``
    and exits before it loads a single tensor.

    Matched as a whole word anywhere in the help output rather than by parsing
    the option's usage block, which is a deliberate looseness: llama.cpp has
    formatted that block three ways, and the values this is asked about --
    ``draft-mtp`` -- is distinctive enough that finding it anywhere in the text
    means the build knows it. A false negative costs an
    accelerator that would have worked and is reported; a false positive costs
    a failed start, which is why the negative cache below exists too.
    """
    if not runtime_supports(flag, configuration):
        return False
    stamp = _runtime_stamp(configuration)
    if stamp is not None and (flag, value) in _rejected.get(stamp, ()):
        return False
    text = _capability_text(configuration)
    if not text:
        return False
    return bool(re.search(rf"(?<![A-Za-z0-9_-]){re.escape(value)}(?![A-Za-z0-9_-])", text))


def runtime_refused(flag: str, value: str, configuration: Config | None = None) -> bool:
    """Whether this build has already refused ``value`` for ``flag`` at startup.

    The negative cache alone, and nothing about the help text. It is the right
    question for a flag whose argument is a *number*, where
    :func:`runtime_accepts` is the wrong one: that function decides by finding
    the value as a whole word in ``--help``, which is exactly right for an
    enumeration like ``--spec-type draft-mtp`` and nonsense for ``--parallel
    6`` -- llama.cpp's help has no reason to contain a bare "6", so every count
    reads as unsupported.

    That is not hypothetical. It shipped: a user's log said "this llama.cpp
    build refused --parallel 6 on an earlier start" while their llama-server
    log showed no such start had ever been attempted, and the feature was
    disabled by a sentence about something that never happened.
    """
    stamp = _runtime_stamp(configuration)
    return stamp is not None and (flag, str(value)) in _rejected.get(stamp, ())


def note_rejected_value(flag: str, value: str, configuration: Config | None = None) -> None:
    """Record that this build refused ``value`` for ``flag`` when it started.

    Called from the one place that can know it -- a start that died on an
    argument error -- so the next start does not repeat it.
    """
    stamp = _runtime_stamp(configuration)
    if stamp is None:
        return
    with _capabilities_lock:
        _rejected.setdefault(stamp, set()).add((flag, value))
    logger.warning("Model Chain: this llama-server does not accept %s %s, whatever its help "
                   "text lists; it will not be asked for it again this session", flag, value)


def rejected_values(configuration: Config | None = None) -> tuple:
    """What this build has refused, for a status line and for the tests."""
    stamp = _runtime_stamp(configuration)
    return tuple(sorted(_rejected.get(stamp, ()))) if stamp is not None else ()


def accelerator_flags(configuration: Config, placement) -> list[str]:
    """Extra command-line flags for this placement, gated on the build having them.

    ``--swa-full`` is the only one that is not about the card, and it is added
    for every placement including a processor-only one, because what it buys is
    prompt *reuse* rather than throughput -- see
    :data:`FULL_ATTENTION_WINDOW_FLAG`, and :func:`window_flags` for the one
    placement that keeps the window instead. It is also the only one that costs
    memory, and the estimator has always charged for it.

    ``--flash-attn`` is fused attention. It is a CUDA kernel, so it is added
    only when something is actually offloaded -- on a placement with no resident
    layers it would be a flag that changes nothing, and a flag that changes
    nothing is a flag somebody will later believe changed something.

    ``--n-cpu-moe N`` and ``--cpu-moe`` are how the placement above says
    "experts in system RAM", partly and entirely. They reach the command line
    here rather than through the vendored launcher's fixed argument list, which
    has no room for either. Only one of the two is ever passed, and a partial
    split on a build that has only the all-or-nothing flag is not silently
    promoted to it: the placement was chosen against an estimate of *N* layers,
    and moving every expert instead would be a different footprint and a
    different speed than the one negotiated. :func:`_shrink_offload` does not
    produce such a placement, and this is the second place that is true.

    There is no fourth. Sage attention is a quantised attention kernel for
    diffusion models in PyTorch and has no llama.cpp counterpart, and the
    remaining llama.cpp knobs -- thread counts, batch sizes -- are hardware
    guesses this module has no way to verify from here.
    """
    flags: list[str] = list(verbosity_flags(configuration))
    flags.extend(window_flags(configuration, placement))
    flags.extend(conservative_flags(configuration))
    if not getattr(placement, "on_gpu", False):
        return flags
    experts = expert_flags(configuration, placement)
    flags.extend(experts)
    flags.extend(reading_flags(placement))
    uma = bool(getattr(placement, "uma", False))
    if experts or uma:
        flags.extend(no_mapping_flags(configuration))
    if placement.gpu_layers == mc_llm_context.NO_LAYERS:
        return flags
    if runtime_supports(FLASH_ATTENTION_FLAG, configuration):
        takes_value = _flash_attention_takes_a_value(configuration)
        if uma:
            # Asked for, not insisted on. The SYCL backend supports the fused
            # kernel for some head shapes and not others, and ``on`` for a
            # shape it lacks is attention computed somewhere slow; ``auto``
            # lets llama.cpp decide per model, which is the capability probing
            # design intent section 12 asks for. A build that spells the flag
            # as a switch cannot be asked, and is not.
            if takes_value:
                flags.extend([FLASH_ATTENTION_FLAG, "auto"])
            return flags
        flags.append(FLASH_ATTENTION_FLAG)
        if takes_value:
            flags.append("on")
    return flags


# --------------------------------------------------------------------------- #
# Acceleration: what is available, then whether it fits
# --------------------------------------------------------------------------- #
#
# Two stages, and they are separated because they cost different things and are
# asked at different moments.
#
# The *choice* is a question about files and records -- does this backbone
# advertise an accelerator at all. Nothing in it reads free VRAM, so its answer
# does not change between two requests a second apart, and that stability is
# what lets it go into the warm server's identity: a warm turn compares it and
# reuses the server, exactly as it compares the model and the device.
#
# The *plan* is the fit, and it reads the card. Section 9 asks for it only on a
# path that is really going to start something, for the same reason
# ``Runtime.client`` stopped re-negotiating placements on warm turns: a number
# that is different every time it is read will restart a server every time it
# is read.


def accelerator_choice(configuration: Config,
                       needs_vision: bool = False) -> mc_llm_accel.Plan:
    """Which mechanism this configuration can use, before any VRAM is measured.

    A question about *files and records* -- does the catalogue entry advertise
    anything at all -- and nothing in it reads free VRAM, so its answer does not
    change between two requests a second apart. That stability is what lets it
    into the warm server's identity.

    ``needs_vision`` is accepted and unused. Multi-token heads are in the GGUF
    and are as available to an image request as to a text one; the parameter
    stays because the accelerator this module used to have was gated on it, and
    because a caller asking "what can this request use" should not have to know
    which of the two it is asking about.
    """
    requested = mc_llm_accel._named(configuration.accelerator, mc_llm_accel.ACCELERATORS,
                                    mc_llm_accel.ACCEL_AUTO)
    priority = mc_llm_accel._named(configuration.memory_priority, mc_llm_accel.PRIORITIES,
                                   mc_llm_accel.PRIORITY_COOPERATIVE)
    ordinary = mc_llm_accel.Plan(requested=requested, accelerator=mc_llm_accel.ACCEL_NONE,
                                 memory_priority=priority)
    if requested == mc_llm_accel.ACCEL_NONE:
        return ordinary

    advertised = _advertised_accelerators(configuration)
    multitoken = getattr(advertised, "mtp", None)
    if multitoken is not None and multitoken.embedded:
        return mc_llm_accel.Plan(requested=requested, accelerator=mc_llm_accel.ACCEL_MTP,
                                 memory_priority=priority)
    if getattr(advertised, "dflash", None) is not None:
        # Said under Automatic too: this backbone was downloaded with its draft
        # model, so a start without it is worth a sentence either way.
        label = _backbone_label(configuration)
        draft = _draft_file(configuration)
        if not configuration.uses_cuda_compute:
            return _replaced(ordinary, notes=(mc_llm_accel.draft_needs_a_card(label),))
        if draft is None:
            return _replaced(ordinary, notes=(mc_llm_accel.draft_missing(label),))
        if _draft_stamp(configuration, draft) in _drafts_refused:
            return _replaced(ordinary, notes=(mc_llm_accel.draft_refused(label),))
        return mc_llm_accel.Plan(requested=requested, accelerator=mc_llm_accel.ACCEL_DFLASH,
                                 memory_priority=priority, draft_model=draft)
    if requested == mc_llm_accel.ACCEL_MTP:
        # Not a refusal. Fast LLM is defined as "MTP when supported, otherwise
        # ordinary decoding" -- so a backbone without the heads decodes as it
        # always has, keeps the memory priority the preset also carries, and
        # says which of the two it got.
        return _replaced(ordinary,
                         notes=(mc_llm_accel.no_heads(_backbone_label(configuration)),))
    return ordinary


_drafts_refused: set = set()
"""Draft models a start failed with, by :func:`_draft_stamp`, for this session.

What :data:`_rejected` is for an option: the next start does not try the same
file on the same build again, and the warm server started without it is the
server the next request expects."""


def _draft_file(configuration: Config) -> Path | None:
    """The draft model beside a managed backbone's weights, when it is there."""
    if configuration.model is None:
        return None
    import mc_llm_managed_models

    found = Path(configuration.model).parent / mc_llm_managed_models.DRAFT_FILENAME
    return found if found.is_file() else None


def _draft_flags(configuration: Config, draft) -> tuple[str, ...]:
    """The flags that run ``draft`` on this build, or none when it cannot."""
    return mc_llm_accel.dflash_flags(
        getattr(_advertised_accelerators(configuration), "dflash", None), draft,
        supports=lambda flag: runtime_supports(flag, configuration),
        accepts=lambda value: runtime_accepts(mc_llm_accel.SPEC_TYPE_FLAG, value,
                                              configuration))


def _draft_stamp(configuration: Config, draft) -> tuple:
    try:
        written = Path(draft).stat().st_mtime_ns
    except OSError:
        written = 0
    return (str(draft), written, _runtime_stamp(configuration))


def _advertised_accelerators(configuration: Config):
    """What the catalogue says this backbone can be accelerated with, if anything.

    ``None`` for a manual GGUF, and that is not a gap to be filled by probing:
    an accelerator claim is a statement about a specific file, and this
    extension knows which file a *managed* backbone is because its hash is
    pinned. Somebody's own GGUF gets ordinary decoding, which is what it has
    always got.
    """
    if not configuration.managed_id:
        return None
    try:
        import mc_llm_managed_models

        return mc_llm_managed_models.entry(configuration.managed_id).accelerators
    except Exception:
        logger.debug("Model Chain: could not read %s's accelerators",
                     configuration.managed_id, exc_info=True)
        return None


def _backbone_label(configuration: Config) -> str:
    """What to call the model in a sentence a user reads."""
    if configuration.managed_id:
        try:
            import mc_llm_managed_models

            return mc_llm_managed_models.entry(configuration.managed_id).label
        except Exception:
            pass
    if configuration.model is not None:
        return Path(configuration.model).stem
    return "this backbone"


def _replaced(value, **changes):
    """``dataclasses.replace``, imported here rather than at module scope.

    Every ``prompt_master`` and stdlib-adjacent import in this file is done
    inside a function for the reason the module docstring gives; this one is
    called often enough from the accelerator paths to be worth naming.
    """
    from dataclasses import replace

    return replace(value, **changes)


def accelerator_plan(configuration: Config, gguf: mc_gguf.Gguf | None = None, *,
                     needs_vision: bool = False, already_ours: int = 0,
                     extra_reserve: int = 0, chosen: mc_llm_accel.Plan | None = None,
                     reclaim: bool = True) -> mc_llm_accel.Plan:
    """The complete accelerator decision for one start, flags included.

    Two stages rather than one because they cost different things.
    :func:`accelerator_choice` asks about files and is stable between requests,
    which is what puts it in the warm identity; this one asks the *binary* what
    it accepts, which costs a ``--help`` on a cold runtime and belongs on a path
    that is really going to start something.

    Everything after ``chosen`` is accepted and unused. They were the terms of
    a residency plan for an accelerator that needed a second model on the card;
    multi-token heads need nothing beyond the weights that are already there.
    The parameters stay because every caller passes them and because a fit
    question is a reasonable thing to ask an accelerator, even when this one's
    answer is always yes.
    """
    plan = chosen if chosen is not None else accelerator_choice(configuration, needs_vision)
    if plan.refused or plan.accelerator not in mc_llm_accel.DRAFTS:
        return plan
    if plan.accelerator == mc_llm_accel.ACCEL_DFLASH:
        flags = _draft_flags(configuration, plan.draft_model)
        if not flags:
            return _replaced(plan, accelerator=mc_llm_accel.ACCEL_NONE, draft_model=None,
                             notes=(*plan.notes, mc_llm_accel.no_draft_option(
                                 _backbone_label(configuration))))
        return _replaced(plan, flags=flags)

    multitoken = getattr(_advertised_accelerators(configuration), "mtp", None)
    flags = mc_llm_accel.mtp_flags(
        multitoken,
        supports=lambda flag: runtime_supports(flag, configuration),
        accepts=lambda value: runtime_accepts(mc_llm_accel.SPEC_TYPE_FLAG, value,
                                              configuration))
    if not flags:
        return _replaced(plan, accelerator=mc_llm_accel.ACCEL_NONE, flags=(),
                         notes=(*plan.notes,
                                mc_llm_accel.no_option(_backbone_label(configuration))))
    return _replaced(plan, flags=flags)


def _with_runtime(configuration: Config, runtime: Path | None) -> Config:
    """``configuration`` as it would be with ``runtime`` as its executable.

    Capabilities are cached per executable, so asking what a *different* binary
    advertises means asking about that one rather than about the one recorded
    in the state file. Nothing produces a plan with its own runtime today; the
    seam stays because a second runtime family is a thing this extension has
    had once and the alternative is a launch path that silently probes the
    wrong program the next time it has one.
    """
    if runtime is None or runtime == configuration.runtime:
        return configuration
    return _replaced(configuration, runtime=runtime)


def _decodes_with_a_draft(plan: mc_llm_accel.Plan) -> bool:
    """Whether ``plan`` starts the server with flags that build a draft context."""
    return plan.accelerator in mc_llm_accel.DRAFTS and bool(plan.flags)


def _plan_for(plan: mc_llm_accel.Plan, negotiated: "Negotiation") -> mc_llm_accel.Plan:
    """The plan to start ``negotiated``'s placement with: ``plan``, less MTP when
    the placement gave its draft context up to fit (:func:`_keep_the_context`).

    Read off the negotiation, never off the placement alone: a placement builds
    no draft for a model without draft blocks too, and MTP chosen for such a
    model is started with its flags as it always was, the build saying what it
    makes of them. The negotiation's note says why, so this adds none. What the
    warm server is compared against stays ``plan``'s identity: leaving the draft
    off was a placement decision, and a warm turn must not restart a server over
    it any more than over an expert split.

    A draft model is the simpler case: the placement has it or it does not (one
    in system RAM never does), and only a placement that has it loads the file."""
    if not _decodes_with_a_draft(plan):
        return plan
    if plan.accelerator == mc_llm_accel.ACCEL_DFLASH:
        given_up = not getattr(negotiated.placement, "draft", False)
    else:
        given_up = getattr(negotiated, "draft_given_up", False)
    if not given_up:
        return plan
    return _replaced(plan, accelerator=mc_llm_accel.ACCEL_NONE, flags=(), draft_model=None)


def _without_accelerator(plan: mc_llm_accel.Plan, because: str) -> mc_llm_accel.Plan:
    """``plan`` with the accelerator taken off and the reason kept.

    Ordinary decoding rather than the next mechanism down, deliberately: what
    has just been established is that this build rejects an option, and trying
    a second option built out of the same help text would be guessing twice
    with one piece of evidence. The next start re-plans from scratch against a
    capability record that now knows better.
    """
    return mc_llm_accel.Plan(
        requested=plan.requested, accelerator=mc_llm_accel.ACCEL_NONE,
        memory_priority=plan.memory_priority,
        notes=(*plan.notes,
               f"{mc_llm_accel.short_label(plan.accelerator)} was not used: {because}"))


def _make_room_for_the_llm(configuration: Config, already_ours: int = 0,
                           needs_vision: bool = False, extra_reserve: int = 0,
                           allowed: bool = True) -> int:
    """Ask the image side for this card's deficit, when LLM priority is set.

    Nothing at all under cooperative memory, which is the default and is what
    every version of this extension has done: the language model lives in the
    VRAM the image side is not using and shrinks itself when there is little.

    Nothing either when ``allowed`` is false, whatever the priority says. The
    priority is a *configuration*, and a role that inherits it inherits it;
    the Neutralize Prompt stage is defined never to displace the image
    checkpoint, and it may share a server with a writer that has been given
    exactly that authority. So the authority is declined per *request* rather
    than per role: the Neutralizer's request starts the same server the
    writer's would, from the same settings, and asks for nothing from the
    image side on the way. See :meth:`Runtime.client`.

    Under LLM priority it is the *whole* of what that setting does, so it is
    worth being plain about how narrow it is. It asks for the placement the
    user configured, on the card that placement is going to, for the shortfall
    and never for a sweep -- and :func:`mc_broker.release_for_llm` will not
    cross to another card, because releasing a card this model is not being
    placed on cannot free a byte of the one it is.

    Returns what was actually released, which is a measurement rather than an
    expectation: the negotiation that follows reads the card again, so a
    request that freed nothing simply places against what was already there.
    """
    if not allowed or configuration.memory_priority != mc_llm_accel.PRIORITY_LLM:
        return 0
    found = _placement_need(configuration, already_ours, needs_vision, extra_reserve)
    if found is None:
        return 0
    card, needed = found
    released = mc_broker.release_for_llm(
        needed, card=card, uuid=configuration.gpu_uuid, name=configuration.card_name,
        reason=f"{_backbone_label(configuration)}, which has been given "
               f"priority on this card")
    if released.freed:
        logger.info("Model Chain: released %.1f GB of image VRAM on GPU %d — this "
                    "configuration is set to LLM priority", released.freed / _GB, card)
    return int(released.freed)


def _make_room_from_a_warm_guest(configuration: Config, already_ours: int = 0,
                                 needs_vision: bool = False, extra_reserve: int = 0) -> int:
    """Evict a warm speech guest from this card when the language model needs its room.

    A VibeVoice left warm between requests (:mod:`mc_turns`, rule 6) is the
    lowest-ranking thing on any card, and the user's rule is that the LLM needing
    the card is one of the things that ends its stay. "Needing" is the arithmetic
    here, not the mere fact of a start: the placement the user configured is
    asked for through :func:`mc_broker.request_vram`, which does nothing at all
    when it fits beside the guest and otherwise frees the deficit from the one
    family an LLM may take from -- a warm guest, never a working one.

    Before the negotiation for the same reason :func:`_make_room_for_the_llm` is:
    :func:`negotiate` promises to move nothing, so room is made first and the
    negotiation places against what is then free. And only when a guest is on
    this card at all, so that every other start -- including every start that is
    going to shrink itself to fit, which is most of them on a busy card -- says
    nothing and costs nothing.
    """
    card = card_of(configuration)
    if card is None:
        return 0
    if mc_broker.held_bytes(mc_broker.FAMILY_VOICE, card=card) <= 0:
        return 0
    found = _placement_need(configuration, already_ours, needs_vision, extra_reserve)
    if found is None:
        return 0
    card, needed = found
    # A server of ours being replaced gives its own bytes back first.
    needed = max(needed - max(int(already_ours), 0), 0)
    released = mc_broker.request_vram(mc_broker.FAMILY_LLM, needed, card=card,
                                      reason=_backbone_label(configuration))
    return int(released.freed)


def _placement_need(configuration: Config, already_ours: int = 0, needs_vision: bool = False,
                    extra_reserve: int = 0) -> tuple[int, int] | None:
    """``(card, bytes)`` the configured placement needs on its card; None off the GPU.

    The one estimate both room-making steps ask for: the placement the user
    configured, its context as the estimator sizes it, the projector when the
    request needs vision, and whatever the caller is reserving on top. Two
    copies of this arithmetic drifted apart once; there is one now.
    """
    card = card_of(configuration)
    if card is None:
        return None
    described = mc_gguf.describe(configuration.model)
    placement = _requested_placement(configuration, described, already_ours)
    if not placement.on_gpu:
        return None
    wanted = mc_llm_context.estimate(configuration.model, placement, described)
    return card, (wanted.total_bytes + projector_bytes(configuration, needs_vision)
                  + max(int(extra_reserve), 0))


def _launch_flags(configuration: Config, placement: mc_llm_context.Placement,
                  plan: mc_llm_accel.Plan | None) -> list[str]:
    """Every extra flag one start needs: the placement's, then the accelerator's.

    Both sets are gated against the executable that is *actually* going to run,
    which is the configured one today -- capabilities are cached per binary, and
    a launch that ever grows a runtime of its own must ask that one rather than
    the one recorded in the state file.

    ``--flash-attn`` can be produced by both halves, and llama.cpp takes the
    last spelling it is given -- but a switch-style build passed the flag twice
    is a build passed an argument it will try to parse as a value. So the
    accelerator's flags are filtered against what the placement's already
    carry, rather than the two being concatenated and hoped about.
    """
    special = _with_runtime(configuration, plan.runtime if plan is not None else None)
    flags = (accelerator_flags(special, placement) + _wangp_thread_flags(special, placement)
             + _template_flags(special) + _control_vector_flags(special)
             + _pool_flags(placement) + _prompt_ram_flags(special, placement)
             + _video_flags(special))
    flags += _saved_cache_flags(special, flags)
    if plan is None or not plan.flags:
        return flags
    extra = list(plan.flags)
    if FLASH_ATTENTION_FLAG in flags:
        extra = _without_flash_attention(extra)
    return flags + extra


def _video_flags(configuration: Config) -> list[str]:
    """Where llama-server finds ffmpeg for a video, when the Setup installed it.

    See :mod:`mc_llm_ffmpeg`: ``--video-ffmpeg-dir`` on a build whose help
    lists it, naming the Setup's own folder; nothing for ffmpeg on the PATH,
    which llama-server finds by itself, and nothing while there is none.
    """
    try:
        import mc_llm_ffmpeg

        return list(mc_llm_ffmpeg.launch_flags(_capability_text(configuration)))
    except Exception:
        logger.debug("Model Chain: could not decide where llama-server finds ffmpeg",
                     exc_info=True)
        return []


def _video_dir_in(flags) -> str | None:
    """The folder a start's flags name with ``--video-ffmpeg-dir``, else None."""
    import mc_llm_ffmpeg

    given = [str(flag) for flag in flags or ()]
    for position, flag in enumerate(given[:-1]):
        if flag == mc_llm_ffmpeg.VIDEO_DIR_FLAG:
            return given[position + 1]
    return None


def _require_ffmpeg() -> None:
    """Refuse a video request in a sentence while llama-server could not read it.

    llama.cpp says nothing more useful than *Failed to load image or audio
    file* when its ffmpeg is missing, after the server has been asked to read
    the whole prompt; this says what is missing and where to get it, before.
    """
    import mc_llm_ffmpeg

    if not mc_llm_ffmpeg.find().ready:
        raise RuntimeError(mc_llm_ffmpeg.missing_sentence())


def _pool_flags(placement: mc_llm_context.Placement) -> list[str]:
    """``--kv-unified --no-cache-idle-slots`` for a shared pool, else nothing.

    The second is not optional: llama.cpp b13007 clears every idle slot of a
    unified cache whenever a new request starts, saving it to the RAM prompt
    cache first (``cache_idle_slots``, on by default), which would throw a long
    conversation out each time a writer wrote. :func:`_wants_writers_room`
    offers the pool only to a build that takes both.
    """
    if getattr(placement, "unified_extra", 0) > 0:
        return [UNIFIED_FLAG, IDLE_SLOTS_FLAG]
    return []


def _prompt_ram_flags(configuration: Config, placement: mc_llm_context.Placement) -> list[str]:
    """Room in system RAM for a long context's conversations. See :mod:`mc_llm_prompt_ram`."""
    try:
        return list(mc_llm_prompt_ram.flags(configuration, placement))
    except Exception:
        logger.debug("Model Chain: could not size llama-server's prompt cache", exc_info=True)
        return []


def _wangp_thread_flags(configuration: Config, placement: mc_llm_context.Placement) -> list[str]:
    """The processor-thread cap a start takes while WanGP is up. See :mod:`mc_wangp`."""
    try:
        import mc_wangp

        return list(mc_wangp.thread_flags(configuration, placement))
    except Exception:
        logger.debug("Model Chain: could not decide the thread cap for WanGP", exc_info=True)
        return []


def _template_flags(configuration: Config) -> list[str]:
    """Gemma 4's template with its thought marker kept. See :mod:`mc_llm_template`."""
    try:
        return list(mc_llm_template.launch_flags(configuration))
    except Exception:
        logger.debug("Model Chain: could not decide on the chat template", exc_info=True)
        return []


def _control_vector_flags(configuration: Config) -> list[str]:
    """The control vector chosen for this model, if any. See :mod:`mc_llm_control_vector`."""
    try:
        return list(mc_llm_control_vector.launch_flags(configuration))
    except Exception:
        logger.debug("Model Chain: could not decide on the control vector", exc_info=True)
        return []


def _control_vector_set_aside(failure) -> bool:
    """A start that failed for anything but memory, given a control vector: set the
    vector aside, once, and say to try again without it. See
    :func:`mc_llm_control_vector.set_aside_after_failure`."""
    if failure.out_of_memory:
        return False
    try:
        return bool(mc_llm_control_vector.set_aside_after_failure())
    except Exception:
        logger.debug("Model Chain: could not set the control vector aside", exc_info=True)
        return False


def _saved_cache_flags(configuration: Config, flags) -> list[str]:
    """Where a conversation's prompt cache is saved. See :mod:`mc_llm_slot_cache`.

    Given the flags already chosen for this start, because whether a
    sliding-window model's cache can be saved depends on two of them: the full
    cache (``--swa-full``) and the template that keeps its history stable.
    """
    try:
        given = [str(flag) for flag in flags or ()]
        return list(mc_llm_slot_cache.launch_flags(
            configuration, full_cache=FULL_ATTENTION_WINDOW_FLAG in given,
            template_fixed=mc_llm_template.TEMPLATE_FILE_FLAG in given))
    except Exception:
        logger.debug("Model Chain: could not decide where to save prompt caches",
                     exc_info=True)
        return []


def _watch_for_wangp() -> None:
    """Have the WanGP watch read this server's card while it holds VRAM there."""
    try:
        import mc_wangp

        mc_wangp.watch()
    except Exception:
        logger.debug("Model Chain: could not start the WanGP watch", exc_info=True)


def _without_flash_attention(flags: list[str]) -> list[str]:
    """``flags`` with ``--flash-attn`` and any value beside it removed."""
    kept, skip = [], False
    for position, flag in enumerate(flags):
        if skip:
            skip = False
            continue
        if flag == FLASH_ATTENTION_FLAG:
            following = flags[position + 1] if position + 1 < len(flags) else ""
            skip = following in ("on", "off", "auto")
            continue
        kept.append(flag)
    return kept


def verbosity_flags(configuration: Config) -> list[str]:
    """``--log-verbosity 4`` on a build that hides its load report below it.

    Empty everywhere else, and that includes a build that advertises the flag
    with the older scale: only the help text that says four is *trace* is
    evidence that four is the level the load report sits at. See
    :data:`LOG_VERBOSITY_FLAG`.
    """
    if _TRACE_SCALE.search(_capability_text(configuration)):
        return [LOG_VERBOSITY_FLAG, LOAD_REPORT_VERBOSITY]
    return []


def conservative_flags(configuration: Config) -> list[str]:
    """What Mixed Conservative asks for beyond zero layers, where the build has it.

    Empty for every other mode. Conservative is the only placement that names a
    card and wants nothing resident on it, so it is the only one with anything
    to say here: keep the cache off the card, and use the card for arithmetic.

    Both are gated on the build advertising them. Section 21's rule for this
    mode is that an unsupported optional flag is left off and the reduced
    capability reported -- never a reason to abandon the zero-layer promise,
    which is the part of the mode that does not depend on any flag at all.
    """
    if not is_conservative(configuration):
        return []
    flags = []
    if runtime_supports(NO_KV_OFFLOAD_FLAG, configuration):
        flags.append(NO_KV_OFFLOAD_FLAG)
    if runtime_supports(OP_OFFLOAD_FLAG, configuration):
        flags.append(OP_OFFLOAD_FLAG)
    return flags


def expert_flags(configuration: Config, placement) -> list[str]:
    """The expert-offload part of a command line, in the spelling this build has.

    Empty for a placement with every expert on the card, for a build that
    advertises neither flag, and for a dense model -- which never reaches a
    placement with experts moved, because :func:`_shrink_offload` reads the
    header before it makes one.

    Empty, too, for a placement with no layers on the card at all. "The experts
    are in system RAM" is not a thing that can be asked for once *everything* is
    in system RAM: the flag selects nothing that ``--n-gpu-layers 0`` has not
    already selected, and asking for it anyway puts llama.cpp on its tensor-
    override path, which costs a warning about mmap and the performance that
    warning is about. It also produced a console line that contradicted itself,
    announcing that the experts had been left behind and that the whole model
    had been -- see :func:`_shrink_offload`.
    """
    layers = int(getattr(placement, "cpu_expert_layers", mc_llm_context.NO_EXPERTS))
    if layers == mc_llm_context.NO_EXPERTS:
        return []
    resident = int(getattr(placement, "gpu_layers", mc_llm_context.ALL_LAYERS))
    if resident == mc_llm_context.NO_LAYERS:
        return []
    if layers == mc_llm_context.ALL_EXPERTS:
        return [CPU_MOE_FLAG] if runtime_supports(CPU_MOE_FLAG, configuration) else []
    if runtime_supports(N_CPU_MOE_FLAG, configuration):
        return [N_CPU_MOE_FLAG, str(layers)]
    return []


def _flash_attention_takes_a_value(configuration: Config | None = None) -> bool:
    """Whether this build spells it ``--flash-attn on`` rather than as a switch.

    llama.cpp changed it from a boolean switch to a three-state option
    (``on``/``off``/``auto``) and both spellings are in the wild. Passing the
    wrong one is a server that will not start, so the help text decides.
    """
    try:
        configuration = configuration or config()
        executable = configuration.runtime
        if executable is None:
            return False
        finished = subprocess.run(
            [str(executable), "--help"], capture_output=True, text=True,
            timeout=_HELP_TIMEOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        return False
    text = f"{finished.stdout or ''}\n{finished.stderr or ''}"
    match = re.search(r"--flash-attn[^\n]*", text)
    return bool(match and re.search(r"\bon\b.*\boff\b|\{on", match.group(0)))


# --------------------------------------------------------------------------- #
# What this machine measured, per backbone
# --------------------------------------------------------------------------- #

WRITE_RATE = "llm:write"
READ_RATE = "llm:read"
"""Measured tokens per second, in the progress store, keyed by backbone.

Not a proxy and not an estimate: llama.cpp reports both figures for every
request it serves, and this is where they are kept so that something other than
a log line can use them.

Keyed per backbone because that is the axis they differ most on, and the
difference is not the one the catalogue's sizes suggest. Measured on one
machine, in system RAM: a dense 12B wrote at 4.9 tokens a second and a 26B
mixture-of-experts wrote at 12.8, because generation from RAM is bandwidth-bound
and an MoE activates a fraction of its weights per token. The bigger file was two
and a half times faster, and nothing on screen said so.

Keyed per *placement* as well, because that is the axis they differ most on
after the backbone, and by more: the same 26B writes at forty tokens a second
resident on a card and at five from system RAM. One number covering both is a
number that is wrong for each of them, and the ladder now has rungs between
those two -- eight blocks' experts in system RAM is a real speed and not an
interpolation of the other two. So the store learns
``llm:write:<backbone>:ncmoe-8`` and never averages it into
``llm:write:<backbone>``.
"""


def speed_key(kind: str, identity: str = "", placement=None) -> str:
    """The store key for one rate, e.g. ``llm:write:gemma4-12b:ncmoe-8``.

    The identity is normalised here rather than at each caller, because the two
    that matter reach it by different routes -- the running configuration and a
    catalogue entry's id -- and a key written by one and read by the other has
    to be the same key.

    ``placement`` may be a :class:`mc_llm_context.Placement`, a token from
    :attr:`~mc_llm_context.Placement.speed_token`, or ``None`` for the placement
    running right now. Pass ``""`` for the backbone-wide key with no placement
    in it at all, which is what the fallback chain below ends on.
    """
    identity = _key_safe(identity) if identity else writer_identity()
    token = placement if isinstance(placement, str) else placement_token(placement)
    return ":".join(part for part in (kind, identity, _key_safe(token)) if part)


def placement_token(placement=None) -> str:
    """``placement``'s speed token, defaulting to the placement running now.

    Empty when nothing is running and nothing was passed, which is the honest
    answer: a rate recorded then is a rate about a placement nobody can name,
    and it goes under the backbone-wide key rather than under a guess.
    """
    if placement is None:
        try:
            placement = runtime.placement()
        except Exception:
            return ""
    if placement is None:
        return ""
    try:
        return str(placement.speed_token)
    except Exception:
        return ""


def measurement_token(placement=None, accelerator: str = "", card: int | None = None) -> str:
    """One key-safe word naming everything a decode rate actually depends on.

    Section 17: key learned speed by backbone, quantisation, physical GPU,
    placement and accelerator -- and never average an accelerated rate together
    with an ordinary one. The backbone and its quantisation are the identity half of
    the key; this is the other three.

    Both suffixes are omitted when they would say nothing, so every rate this
    machine has already measured keeps the key it was written under: ordinary
    decoding on an unknown card is ``gpu``, exactly as it always was, and only
    a run that really used an accelerator or really knows its card writes
    somewhere new.
    """
    token = placement if isinstance(placement, str) else placement_token(placement)
    if not token:
        return ""
    if accelerator and accelerator not in (mc_llm_accel.ACCEL_NONE, mc_llm_accel.ACCEL_AUTO):
        token = f"{token}-{accelerator}"
    if card is not None and int(card) >= 0:
        token = f"{token}-cuda{int(card)}"
    return token


PLACEMENT_WORDS = {
    "gpu": "all layers on the GPU",
    "uma": "on the Intel GPU, in shared system memory",
    "cpu": "in system RAM",
    "cpu-moe": "experts in system RAM",
}

ACCELERATOR_WORDS = {
    "mtp": "MTP",
    "dflash": "draft model",
}
"""How :func:`describe_placement_token` reads the suffix back out."""


def describe_placement_token(token: str) -> str:
    """One short clause for a placement token, for a line a person reads.

    ``ncmoe-8`` is "8 expert layers in RAM", which is the sentence the design
    intent asks the catalogue to be able to print beside a measured rate. A
    token this does not recognise is returned as it is rather than dropped: an
    unfamiliar word beside a number is a smaller failure than a number whose
    placement is not stated at all.
    """
    token = str(token or "").strip()
    if not token:
        return ""
    token, card = _split_suffix(token, ("cuda",))
    token, accelerator = _split_suffix(token, ACCELERATOR_WORDS)
    head, _, layers = token.partition("-l")
    said = PLACEMENT_WORDS.get(head)
    if said is None and head.startswith("ncmoe-"):
        count = head[len("ncmoe-"):]
        said = f"{count} expert layer{'' if count == '1' else 's'} in RAM"
    if said is None:
        said = head
    if layers:
        said = f"{said}, {layers} layers on the GPU"
    if accelerator:
        said = f"{said}, {ACCELERATOR_WORDS.get(accelerator, accelerator)}"
    if card:
        said = f"{said}, GPU {card[len('cuda'):]}"
    return said


def _split_suffix(token: str, known) -> tuple[str, str]:
    """``token`` with a trailing ``-<suffix>`` removed, and that suffix.

    ``known`` is either the exact suffixes to recognise or a prefix tuple for
    ones carrying a number. Anything unrecognised is left on the token and
    printed as it is -- an unfamiliar word beside a rate is a smaller failure
    than a rate whose placement is not stated at all.
    """
    head, separator, tail = token.rpartition("-")
    if not separator:
        return token, ""
    if isinstance(known, tuple):
        if any(tail.startswith(prefix) and tail[len(prefix):].isdigit() for prefix in known):
            return head, tail
        return token, ""
    return (head, tail) if tail in known else (token, "")


def _key_safe(name) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(name or "")).strip("-").casefold()[:64]


def speed_keys(kind: str, identity: str = "", placement=None) -> tuple[str, ...]:
    """That key, then the broader ones, for :func:`mc_progress.rate_for`.

    Most specific first, which is the convention the store was built around: a
    machine that has measured this backbone *at this placement* answers about
    that; one that has measured the backbone somewhere else answers about the
    backbone; one that has measured neither falls back to whatever it has
    learned in general rather than to a built-in guess.

    Reading through the backbone-wide key is not the same as writing to it.
    Nothing writes there any more -- see :data:`WRITE_RATE` -- so what it can
    still hold is a measurement recorded before placements were keyed, which is
    a stale approximation and a better first guess than none.
    """
    keys = (speed_key(kind, identity, placement), speed_key(kind, identity, ""), kind)
    ordered: list[str] = []
    for key in keys:
        if key not in ordered:
            ordered.append(key)
    return tuple(ordered)


def writer_identity(configuration: Config | None = None) -> str:
    """A short, stable name for the configured backbone, for keying rates by.

    The catalogue id when there is one, because that is what a user chose and
    what the catalogue can look a rate up by; the file's stem otherwise. Both
    are reduced to characters a settings key can hold.
    """
    try:
        configuration = configuration or config()
    except Exception:
        return ""
    name = str(getattr(configuration, "managed_id", "") or "")
    if not name:
        model = getattr(configuration, "model", None)
        name = model.stem if model is not None else ""
    return _key_safe(name)


def remember_speed(prompt: float, reply: float, identity: str = "", placement=None) -> None:
    """Fold one request's measured rates into the store. Never fatal.

    Written to the placement-specific key alone. Recording it in the
    backbone-wide key as well would put the average of a resident placement and
    a system-RAM one somewhere a caller can read it, and the whole reason this
    is keyed by placement is that such an average describes neither.
    """
    try:
        import mc_progress

        identity = identity or writer_identity()
        token = placement if isinstance(placement, str) else placement_token(placement)
        if reply > 0:
            mc_progress.learn(speed_key(WRITE_RATE, identity, token), float(reply))
        if prompt > 0:
            mc_progress.learn(speed_key(READ_RATE, identity, token), float(prompt))
    except Exception:
        logger.debug("Model Chain: could not record llama.cpp's measured speed",
                     exc_info=True)


def measured_speed(identity: str = "", placement=None) -> tuple[float, float]:
    """``(prompt, reply)`` tokens per second for one backbone at one placement.

    ``placement`` defaults to the one running now, and zeros come back when
    nothing has been measured there. For "whatever this machine knows about this
    backbone", which is the catalogue's question rather than the status line's,
    see :func:`best_measured`.
    """
    try:
        import mc_progress

        identity = identity or writer_identity()
        if not identity:
            return 0.0, 0.0
        token = placement if isinstance(placement, str) else placement_token(placement)
        return (float(mc_progress.measured(speed_key(READ_RATE, identity, token), 0.0)),
                float(mc_progress.measured(speed_key(WRITE_RATE, identity, token), 0.0)))
    except Exception:
        return 0.0, 0.0


def best_measured(identity: str = "") -> tuple[float, float, str]:
    """``(prompt, reply, placement token)``: the best this backbone has done here.

    The catalogue's question. It is asked about backbones that are not loaded
    and mostly never have been at the placement they would get next, so keying
    the answer to the running placement would blank the line for every entry but
    one. What it reports instead is the placement running now when that is this
    backbone, and otherwise the fastest placement on record -- with the token, so
    the line can say *where* rather than implying the number is unconditional.
    """
    identity = _key_safe(identity) if identity else writer_identity()
    if not identity:
        return 0.0, 0.0, ""
    try:
        import mc_progress

        store = mc_progress.rates()
    except Exception:
        return 0.0, 0.0, ""

    prefix = f"{WRITE_RATE}:{identity}:"
    running = placement_token() if writer_identity() == identity else ""
    found, rate = "", 0.0
    for key, value in store.items():
        if not key.startswith(prefix) or not value:
            continue
        token = key[len(prefix):]
        if token == running:
            found, rate = token, float(value)
            break
        if float(value) > rate:
            found, rate = token, float(value)
    if rate <= 0:
        # Nothing keyed by placement. A measurement recorded before placements
        # were keyed still answers the question, and says nothing about where.
        rate = float(store.get(f"{WRITE_RATE}:{identity}") or 0.0)
        if rate <= 0:
            return 0.0, 0.0, ""
        return float(store.get(f"{READ_RATE}:{identity}") or 0.0), rate, ""
    return float(store.get(f"{READ_RATE}:{identity}:{found}") or 0.0), rate, found


# --------------------------------------------------------------------------- #
# One impossible flag pair, taken back out of the vendored command
# --------------------------------------------------------------------------- #

CPU_DEVICE_TOKEN = "none"
"""llama.cpp's own word for "offload to nothing"; ``device_detection.CPU_DEVICE``.

Restated here rather than imported at module scope for the reason every other
``prompt_master`` import in this file is done inside a function: this module is
imported while the WebUI is still building its UI, and the vendored tree is not
required to be importable for that to work.
"""


def without_gpu_selection(command):
    """``command``, minus the single-GPU selection, when there is no GPU to select.

    The vendored launcher writes the same line every time, and two halves of it
    contradict each other in CPU placement::

        --device none --split-mode none --main-gpu 0

    ``--device none`` says "no devices"; ``--split-mode none --main-gpu 0`` says
    "use device number 0". llama.cpp used to ignore the second half when the
    first had emptied the device list. Builds since validate it, and what a user
    gets is every start of the language model dying at load::

        llama_prepare_model_devices: invalid value for main_gpu: 0 (available devices: 0)
        llama_model_load_from_file_impl: failed to load model
        srv  llama_server: exiting due to model loading error

    -- which is not a degraded LLM, it is no LLM: LLM Studio cannot answer and
    Creative Mode falls back to the prompt as typed, on every generation, for as
    long as the installation stays on CPU placement.

    So the selection comes off when the device is ``none``, which is the only
    case it can be wrong in. A GPU or Mixed placement names a card and keeps the
    line it has always had.

    ``prompt_master/`` is a byte-identical vendored tree whose own
    ``VENDORED_FROM.txt`` says "do not hand-edit these files -- changes belong in
    the mc_llm_* modules that sit on top of them". This is that change, and
    :class:`_Launcher` is how it reaches the command without one being edited.
    """
    argv = [str(part) for part in command or ()]
    try:
        device = argv[argv.index("--device") + 1].strip().casefold()
    except (ValueError, IndexError):
        return list(argv)

    # Two different contradictions, and only the second one costs a probe.
    #
    # ``none`` is the settled case above: the placement says CPU and the
    # vendored line still selects device 0.
    #
    # A *named* card is the case this second branch is for. The state file can
    # name one that this build cannot enumerate -- a CUDA token recorded while
    # a CPU-only runtime was on disk, a CUDA_VISIBLE_DEVICES in the
    # environment, a card that has gone -- and llama.cpp does not degrade for
    # it. It refuses the argument outright::
    #
    #     error while handling argument "--device": invalid device: CUDA0
    #
    # which happens before the model is opened, so every start dies, on every
    # model and every engine, and the retry loop's extra headroom cannot help
    # because nothing was ever short of memory. Dropping the selection here
    # turns that into the CPU start the machine can actually do, and leaves
    # :data:`_DEVICE_GONE` to mean what its docstring says it means -- a card
    # that *can* be enumerated and could not be this time.
    global _dropped_the_card

    _dropped_the_card = False
    selecting = ""
    if device != CPU_DEVICE_TOKEN:
        if not _NAMED_DEVICE.match(device):
            return list(argv)
        if _runtime_enumerates_a_device(argv[0] if argv else "") is not False:
            return list(argv)
        selecting = "--device"
        _dropped_the_card = True

    kept, dropped, skip = [], [], False
    for position, part in enumerate(argv):
        if skip:
            skip = False
            dropped.append(part)
            continue
        if part in ("--split-mode", "--main-gpu") or (selecting and part == selecting):
            skip = position + 1 < len(argv)
            dropped.append(part)
            continue
        kept.append(part)

    if dropped and selecting:
        logger.warning("Model Chain: this llama-server build enumerates no offload device, "
                       "so %s was left off its command line and the model is starting on "
                       "the processor — llama.cpp refuses to select a device it does not "
                       "have. Install the runtime build for this card, or choose the "
                       "processor in LLM Studio, to stop this happening on every start.",
                       " ".join(dropped))
    elif dropped:
        logger.info("Model Chain: this llama-server is starting with no GPU visible, so "
                    "%s was left off its command line — llama.cpp refuses to select a "
                    "device it does not have", " ".join(dropped))
    return kept


_NAMED_DEVICE = re.compile(r"^(?:cuda|gpu|rocm|hip|sycl|vulkan|metal)\d+$")
"""A command that names one card, in llama.cpp's own device spelling."""

_dropped_the_card = False
"""Whether the last start had its card selection taken off the command line.

Module state of the smallest kind, for the reason :data:`_pending_flags` is:
it is written where the command is corrected and read a few lines later by the
start that issued it, both inside the runtime's own lock.

It exists because the readiness line reports the placement that was *planned*.
When the selection has been dropped that line reads "all layers on the GPU ...
0.0 GB VRAM" -- two halves of one sentence contradicting each other, with the
true half the one nobody reads. ``_report_offload`` would normally catch it,
and cannot here: a build with no backend writes no load report to disagree
with.
"""


def _runtime_enumerates_a_device(executable) -> "bool | None":
    """Whether this build can see any offload device. See :mod:`mc_llm_setup`.

    One implementation, in the module that owns the question of which
    llama-server is installed and what device it was recorded against, so that
    the launcher and the recorder cannot disagree about the same build. Wrapped
    rather than imported at module scope because this module is imported to
    describe a machine long before anything starts a server on it.

    ``None`` means the question could not be answered and the caller must leave
    the command exactly as it found it.
    """
    try:
        import mc_llm_setup
    except Exception:
        logger.debug("Model Chain: could not import the device probe", exc_info=True)
        return None
    return mc_llm_setup.enumerates_a_device(executable)


_pending_flags: list[str] = []
"""Flags to append to the very next llama-server command. See :class:`_Launcher`.

Module state, and deliberately the smallest kind: it is written and read inside
the runtime's own lock, microseconds apart, by the one method that starts a
server. The alternative is a vendored launcher that takes arbitrary extra
arguments, and it does not -- ``LlamaProcess.start`` has a fixed keyword list,
which is the whole reason the command is corrected at the boundary instead.
"""


_pending_visibility: list[str] = []
"""The UUID of the card the very next llama-server start belongs to.

Module state of the same smallest kind as :data:`_pending_flags`, armed and
consumed inside the runtime's own lock, microseconds apart, by the one method
that starts a server.
"""

_UUID = re.compile(r"^GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$", re.I)
"""nvidia-smi's own spelling of a card's identity, and what CUDA accepts."""


def _arm_visibility(uuid: str) -> None:
    """Name the card the next start is for, by the one identifier both agree on."""
    del _pending_visibility[:]
    text = str(uuid or "").strip()
    if _UUID.match(text):
        _pending_visibility.append(text)


_pending_backend: list[str] = []
"""Which backend the very next llama-server start belongs to. See :func:`_arm_backend`."""


def _arm_backend(backend: str) -> None:
    """Say which backend the next start is for, so the launcher can isolate it."""
    del _pending_backend[:]
    text = str(backend or "").strip().casefold()
    if text:
        _pending_backend.append(text)


def with_backend_isolation(command, environ):
    """``environ`` with no NVIDIA card visible behind an Intel GPU selection.

    The vendored launcher writes ``CUDA_VISIBLE_DEVICES=<gpu_index>`` for every
    device that is not ``none``. For a SYCL start that index is a SYCL ordinal
    being written where an NVIDIA slot is read: it selects nothing for a build
    with no CUDA backend, and design intent section 8.2 says it must never
    become the SYCL identity either. So it is emptied, exactly as a processor
    placement empties it, and ``--device SYCL0`` on the command line stays the
    whole of the selection. Consumed by the start that armed it, like the pin
    and the flags, so it can never follow a later start onto a CUDA card.
    """
    import mc_llm_sycl

    wanted = list(_pending_backend)
    del _pending_backend[:]
    if not wanted or wanted[0] != mc_llm_sycl.BACKEND_SYCL or not isinstance(environ, dict):
        return environ
    argv = [str(part) for part in command or ()]
    if "--model" not in argv or "--ctx-size" not in argv:
        return environ
    found = mc_llm_sycl.launch_environment(environ)
    logger.info("Model Chain: llama-server is starting on the Intel GPU through SYCL — "
                "CUDA_VISIBLE_DEVICES is emptied so no NVIDIA card is picked up behind it, "
                "and --device on the command line is the whole of the selection")
    if FULL_ATTENTION_WINDOW_FLAG not in argv:
        logger.info("Model Chain: the sliding-window cache is kept on the Intel GPU, as chosen "
                    "in Settings → Model Chain → Key/value cache on a sliding-window model: "
                    "llama.cpp reads each turn in separate batches to take its checkpoints, a "
                    "saved prompt cache cannot be resumed, and an edit far back in the thread "
                    "re-reads from the nearest checkpoint, at most %s tokens before it",
                    f"{int(CHECKPOINT_SPACING):,}" if CHECKPOINT_SPACING_FLAG in argv
                    else "the whole thread back, on a build without --checkpoint-min-step")
    return found


def with_pinned_card(command, environ):
    """``environ``, with ``CUDA_VISIBLE_DEVICES`` naming a card rather than a slot.

    The vendored launcher writes::

        env["CUDA_VISIBLE_DEVICES"] = "" if device == "none" else str(gpu_index)

    The shape of that is right -- pin the process to one card and llama.cpp's
    ``CUDA0`` is unambiguously that card -- and the value is in the wrong
    namespace. ``gpu_index`` is what *nvidia-smi* calls the card, and
    ``CUDA_VISIBLE_DEVICES`` is read by the CUDA runtime in *its* order, which
    is ``CUDA_DEVICE_ORDER`` and defaults to fastest-first. This extension
    never sets that variable, so on any machine whose two enumerations disagree
    the number means a different card at each end.

    They do disagree on real hardware, and :func:`mc_memory.image_device_index`
    was written for exactly this: from a user's log, the language model was
    configured for physical card 0 named "NVIDIA GeForce RTX 5090" while the
    image side's device 0 had 24 GB, which is a 3090. Both were "card 0" and
    they were not the same card. The image side is translated through the UUID
    already; this is the same translation on the language side, which was still
    handing a bus-order number to a fastest-first reader.

    Getting it wrong is quiet, which is what makes it worth a function. The
    server starts, offloads, and answers -- on the other card -- while every
    VRAM decision this module makes is measured against the one it thinks it
    is on.

    A UUID is what both namespaces agree on: ``nvidia-smi`` reports it,
    ``GpuInfo`` carries it, the state file has recorded it beside the index all
    along, and CUDA accepts it in place of an ordinal. So the pin becomes the
    card's name for itself, and no ordering can misread it.

    Left alone when there is nothing to say: a CPU placement (whose value is
    the empty string and must stay it), a start whose card selection
    :func:`without_gpu_selection` has just dropped, a state file too old to
    carry a UUID, and anything that is not a llama-server start.
    """
    wanted = list(_pending_visibility)
    del _pending_visibility[:]
    argv = [str(part) for part in command or ()]
    if not wanted or not isinstance(environ, dict):
        return environ
    if "--model" not in argv or "--ctx-size" not in argv:
        return environ
    try:
        device = argv[argv.index("--device") + 1].strip().casefold()
    except (ValueError, IndexError):
        # No selection left on the line at all -- the card was dropped, and
        # this start is on the processor whatever the state file wanted.
        return environ
    if device == CPU_DEVICE_TOKEN:
        return environ
    current = str(environ.get("CUDA_VISIBLE_DEVICES", ""))
    if not current:
        return environ
    found = dict(environ)
    found["CUDA_VISIBLE_DEVICES"] = wanted[0]
    logger.info("Model Chain: llama-server is pinned to %s rather than to slot %s — "
                "nvidia-smi numbers cards by bus order and CUDA by CUDA_DEVICE_ORDER, "
                "so the slot is not the same card at both ends", wanted[0], current)
    return found


def _arm_flags(flags) -> None:
    del _pending_flags[:]
    _pending_flags.extend(str(flag) for flag in flags or ())


def with_extra_flags(command) -> list[str]:
    """``command`` plus whatever the start that is happening now armed.

    Appended at the end, where llama.cpp takes its options in any order, and
    consumed exactly once: a flag left armed would attach itself to the next
    server started for any reason, which on this path is a server started for a
    different placement.
    """
    argv = [str(part) for part in command or ()]
    if not _pending_flags:
        return argv
    extra, wanted = list(_pending_flags), False
    del _pending_flags[:]
    # Only a llama-server command gets them. Anything else spawned while a start
    # is in flight -- a device probe, a help query -- passes through untouched.
    wanted = "--model" in argv and "--ctx-size" in argv
    if not wanted:
        return argv
    logger.info("Model Chain: llama-server is starting with %s", " ".join(extra))
    return argv + extra


_job_handle = None
"""The Windows job object every llama-server this extension starts is put in.

Held for the life of the process on purpose: what makes it work is the handle
being *closed*, which happens when this process ends however it ends -- exit,
Ctrl+C, or a kill nothing in here can run a handler for. See
:func:`_die_with_us`.
"""


def _die_with_us(process) -> None:
    """Ask the operating system to end ``process`` when this one ends.

    The third exit, and the one no handler can cover: a hard kill runs nothing
    inside the process being killed, so a llama-server holding twenty gigabytes
    outlives the WebUI and there is nobody left to stop it. What answers it has
    to be arranged *before* the kill and enforced by the kernel.

    On Windows that is a job object with ``KILL_ON_JOB_CLOSE``. Every server
    goes into one job; the last handle to it closes when this process dies, and
    the kernel ends everything in it. This is also why the vendored launcher's
    ``CREATE_NEW_PROCESS_GROUP`` is not the answer -- that flag is *why* Ctrl+C
    never reached the child in the first place.

    On Linux it is ``PR_SET_PDEATHSIG``, which cannot be set from here because
    it has to run in the child between fork and exec; the ordinary exits are
    covered by :func:`stop_on_exit` there and a ``kill -9`` of the parent is
    not, which is stated rather than pretended about.

    Best-effort throughout. Every failure is logged at debug and the server
    starts anyway: a language model that runs and might outlive its parent is
    better than one that does not run.
    """
    global _job_handle

    if os.name != "nt":
        return
    handle = getattr(process, "_handle", None)
    if handle is None:
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if _job_handle is None:
            job = kernel.CreateJobObjectW(None, None)
            if not job:
                raise ctypes.WinError(ctypes.get_last_error())

            class _Limits(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                            ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD),
                            ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t),
                            ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                            ("PriorityClass", wintypes.DWORD),
                            ("SchedulingClass", wintypes.DWORD)]

            class _Extended(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", _Limits),
                            ("IoInfo", ctypes.c_byte * 48),
                            ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]

            information = _Extended()
            information.BasicLimitInformation.LimitFlags = JOB_KILL_ON_CLOSE
            if not kernel.SetInformationJobObject(
                    job, JOB_EXTENDED_LIMIT_INFORMATION, ctypes.byref(information),
                    ctypes.sizeof(information)):
                raise ctypes.WinError(ctypes.get_last_error())
            _job_handle = job
            logger.info("Model Chain: llama-server processes will be ended by Windows if "
                        "this process is killed")
        if not kernel.AssignProcessToJobObject(_job_handle, int(handle)):
            raise ctypes.WinError(ctypes.get_last_error())
    except Exception:
        logger.debug("Model Chain: could not tie llama-server's lifetime to this process; "
                     "a hard kill of the WebUI may leave it running", exc_info=True)


JOB_KILL_ON_CLOSE = 0x00002000
"""``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``."""

JOB_EXTENDED_LIMIT_INFORMATION = 9
"""``JobObjectExtendedLimitInformation``."""


class _Launcher:
    """The vendored launcher's ``subprocess``, with one command rewritten.

    It forwards every attribute untouched and intercepts exactly one call, on
    exactly one command shape, on its way to the operating system. Installed in
    place of the module-level ``subprocess`` name inside one vendored file, which
    leaves that file byte-identical to its upstream and ``diff -r`` clean.

    A subclass overriding ``start()`` was the obvious alternative and is worse:
    the command is assembled inside that method, so overriding it means copying
    the whole assembly into this repository, where it would silently stop
    matching the next version of the vendored tree.
    """

    def __getattr__(self, name):
        return getattr(subprocess, name)

    @staticmethod
    def Popen(command, *args, **kwargs):  # noqa: N802 - subprocess's own spelling
        corrected = with_extra_flags(without_gpu_selection(command))
        # Called on every start, including one that passes no environment of
        # its own, because the pin is consumed by the call: left armed it would
        # follow the next server onto a card it does not belong to.
        environ = with_backend_isolation(corrected, with_pinned_card(corrected,
                                                                    kwargs.get("env")))
        if "env" in kwargs:
            kwargs = dict(kwargs)
            kwargs["env"] = with_short_steps_off_the_card(corrected, environ)
        started = subprocess.Popen(corrected, *args, **kwargs)
        # Every server, however it was started -- including the smoke tests and
        # anything a future path spawns through the vendored launcher. This is
        # the one place they all pass through, which is exactly why the command
        # rewrite lives here too.
        _die_with_us(started)
        return started


def _repair_launcher() -> None:
    """Put :class:`_Launcher` in front of the vendored launcher's ``subprocess``.

    Idempotent, and done at the moment a process is about to be started rather
    than at import: nothing here should run on an installation that never starts
    a language model.
    """
    try:
        from prompt_master.inference import llama_process
    except Exception:
        logger.debug("Model Chain: the vendored launcher could not be imported",
                     exc_info=True)
        return
    if not isinstance(getattr(llama_process, "subprocess", None), _Launcher):
        llama_process.subprocess = _Launcher()
    # The first thing that is really about to start a server is the right
    # moment to arrange for it to be stopped again.
    stop_on_exit()


def read_failure(text: str) -> Failure:
    """Why a start failed, in llama.cpp's own words.

    "llama-server exited before becoming ready" is true of every failed start
    and useful for none of them. The server always says why, in the log, one
    line before it goes -- and the sentence it uses is the difference between
    "buy a bigger card", "close the other thing using this one", and "ask for
    less of it", which is the one this module can act on by itself.
    """
    alloc = _ALLOC_FAILED.search(text)
    if alloc:
        asked = float(alloc.group(1)) * _MB
        why = (alloc.group(3) or "").strip().rstrip(".") or "the allocation was refused"
        seen = ""
        devices = _DEVICE.findall(text)
        if devices:
            _name, _total, free_mib = devices[0]
            seen = f", with {int(free_mib) * _MB / _GB:.1f} GB reported free"
        return Failure(
            f"llama-server could not fit on the card: it asked the driver for "
            f"{asked / _GB:.1f} GB in one piece and was refused ({why}){seen}",
            out_of_memory=True)
    gone = _DEVICE_GONE.search(text)
    if gone:
        return Failure(
            f"llama-server could not find {gone.group(1)} when it started, though the "
            "card is configured and has worked before. That normally means no CUDA "
            "context could be created — another process was holding the card when this "
            "one started, leaving too little for a CUDA context. If it persists, check "
            "that the runtime build has its CUDA backend beside it and that "
            "CUDA_VISIBLE_DEVICES is not set in the environment.",
            out_of_memory=True)
    no_device = _NO_DEVICE.search(text)
    if no_device:
        # Said in full because the log's own sentence -- "invalid value for
        # main_gpu: 0 (available devices: 0)" -- names the symptom and none of
        # the cause, and the two causes have completely different remedies.
        return Failure(
            "llama-server started with no GPU visible and was still told to use GPU "
            f"{no_device.group(1)}. If this installation is on CPU placement, update "
            "the extension: the flag pair is removed there now. Otherwise the card is "
            "not reaching llama.cpp — CUDA_VISIBLE_DEVICES set in the environment, or a "
            "runtime build without the CUDA backend beside it.")
    unknown = _UNKNOWN_ARCHITECTURE.search(text)
    if unknown:
        import mc_llm_runtime_components

        return Failure(
            f"This llama.cpp build cannot load {unknown.group(1)} models — the model is newer "
            f"than the build. The extension's pinned build, "
            f"{mc_llm_runtime_components.LLAMA_RELEASE}, can: update it under LLM Studio → "
            f"Setup → Advanced → Files, or point that at a newer build of your own.")
    failure = _LOAD_FAILED.search(text)
    if failure:
        return Failure(failure.group(0).strip())
    # Last, and narrowly. "error while handling argument" is llama.cpp's line
    # for every option it will not take, including ``--device``, which is a
    # symptom of a card that could not be enumerated and is diagnosed above in
    # far more useful terms. What is left for this branch is the case that
    # diagnosis cannot cover: an *optional* flag this extension chose to add,
    # which the model knows nothing about and should not be blamed for.
    argument = _BAD_ARGUMENT.search(text)
    if argument and argument.group(1) in OPTIONAL_FLAGS:
        flag, complaint = argument.group(1), argument.group(2).strip().rstrip(".")
        value = _BAD_VALUE.search(complaint)
        return Failure(
            f"llama-server would not take {flag}: {complaint}. That is an optional flag this "
            f"extension adds, not anything about the model itself",
            bad_argument=flag, bad_value=value.group(1) if value else "")
    return Failure()


def _text_since(log_path, offset: int, tail: int = 0) -> str:
    """The log this start wrote, or "" when it cannot be read.

    ``tail`` reads only the last that many bytes of it, never crossing back
    over ``offset`` into an earlier run's. A load report is at the beginning of
    a start and a request's timings are at the end of one, and a server that
    has been answering for an hour has a great deal in between.
    """
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
            start = max(int(offset), 0)
            if tail > 0:
                handle.seek(0, 2)
                start = max(start, handle.tell() - int(tail))
            handle.seek(start)
            return handle.read(_LOG_READ_LIMIT)
    except OSError:
        logger.debug("Model Chain: could not read llama-server's log", exc_info=True)
        return ""


_TIMING_TAIL = 64 * 1024
"""How far back to look for the last request's timings."""
_PROMPT_CACHE_TAIL = 1024 * 1024
"""How far back to look for what the prompt cache last said it holds: once a request,
as it starts, with a reply's trace lines after it."""


def read_speed(text: str) -> tuple[float, float]:
    """The last request's ``(prompt, reply)`` tokens per second, or ``(0, 0)``.

    The one measurement that settles the argument this module spends its time
    having. A placement is a plan; this is the speed that plan produced, from
    the process that produced it, and on a card that has quietly stopped
    holding what it was given the two disagree by a factor of forty.
    """
    prompt = reply = 0.0
    for kind, rate in _SPEED.findall(text):
        if kind == "prompt eval":
            prompt = float(rate)
        else:
            reply = float(rate)
    return prompt, reply


def _offload_since(log_path, offset: int) -> Offload:
    """Read back what the server just wrote to ``log_path`` about itself.

    ``offset`` is where the file ended before this start, because the log is
    appended to across runs and the report wanted is this run's.
    """
    return read_offload(_text_since(log_path, offset))


_LOG_READ_LIMIT = 4 * 1024 * 1024
"""How much of one start's log to read. The load report is in the first lines
of it; the rest is request logging, and on a long-lived server there is a lot
of that."""

OFFLOAD_WAIT_SECONDS = 5.0
"""How long to wait for llama.cpp's load report to reach the file.

The server answers ``/health`` from the moment the model is loaded, and what it
wrote while loading is on the other side of somebody else's output buffer --
which on Windows is a block buffer rather than a line one when the output is a
file. Reading once, immediately, therefore found nothing at all on the platform
that most needed the answer. Waiting is safe because it is only ever reached
after a start, which already took long enough that five seconds is noise, and
it stops the moment there is something to read.
"""

OFFLOAD_POLL_SECONDS = 0.25


def _await_offload(log_path, offset: int) -> Offload:
    """:func:`_offload_since`, given a few seconds to appear."""
    deadline = time.monotonic() + OFFLOAD_WAIT_SECONDS
    while True:
        found = _offload_since(log_path, offset)
        if found.known or time.monotonic() >= deadline:
            return found
        time.sleep(OFFLOAD_POLL_SECONDS)


# --------------------------------------------------------------------------- #
# The runtime itself
# --------------------------------------------------------------------------- #

RESIDENCY_KEY = "llm:llama.cpp"

LAYER_UPGRADE_FRACTION = 0.25
"""How much more of the model has to reach the card before a restart is worth it.

The same quarter, and the same reasoning, as :data:`CONTEXT_UPGRADE_FRACTION` --
which had it and the layer comparison beside it did not, so *any* gain at all
was acted on.

What that cost, from a user's console with the clock on it: a second generation
of an identical request stopped a server holding no layers and started one
holding two of thirty, which took 9.9 seconds. llama.cpp's own timings either
side of it were 61.5 tokens a second on prompts before and 62.1 after, 12.71 a
second generating before and 12.46 after -- inside the noise, and slightly
worse on the half that matters. The restart also emptied the prompt cache, so
the writer's 523-token prompt was read from scratch for the second time in a
minute at a further 8.4 seconds. Eighteen of the fifty-three seconds that
"warm" generation spent on the language model went on undoing its own warmth.

A floor as well as a fraction, because a quarter of a small model is a rounding
error: on an eight-block model two blocks really are a quarter, and two blocks
are not worth ten seconds of anybody's time.
"""

MINIMUM_LAYER_GAIN = 4
"""Blocks a restart must move regardless of how few the model has in total."""

MINIMUM_EXPERT_GAIN = 2
"""Blocks whose experts a restart must bring back to the card. One is what a few hundred
megabytes of drift in the card's free reading comes to, and the restart is fifteen seconds
and the conversation read again."""

CONTEXT_UPGRADE_FRACTION = 0.25
"""How much more context has to be available before a running server is replaced.

A restart is not free -- it re-reads the weights, and it throws away llama.cpp's
prompt cache, so the next reply pays for the whole conversation to be processed
again from the first token. A few hundred tokens of extra window is not worth
that; a quarter more of it is. The asymmetry is deliberate: this is only ever
consulted about placing *more* on the card, never less.
"""


PRIME_LABEL = "priming the prompt cache"

_priming: threading.Thread | None = None


def _writer_is_in_use() -> bool:
    """Whether anything is going to ask for the Krea writer's instruction.

    The prime warms one specific prompt -- Creative Mode's standing instruction,
    which the Composer shares the prefix of. With both switched off there is no
    roll to make cheaper, and the work is pure loss on the card the image model
    wants.

    Read from the stored preferences rather than from a generation's arguments,
    because this is asked from a server start and a start has no generation
    behind it. The checkbox writes through to those preferences every time it
    moves, so the answer is the same one the next roll would give.

    Unanswerable is answered *yes*: priming when it was not needed costs a few
    seconds of background work that stands down for anything else, and not
    priming when it was needed costs the first roll its whole prefix.
    """
    try:
        import mc_creative_krea
        import mc_spatial

        return bool(mc_creative_krea.settings().get("enabled")
                    or mc_spatial.settings().get("enabled"))
    except Exception:
        logger.debug("Model Chain: could not tell whether the writer is in use",
                     exc_info=True)
        return True


def _stands_down_for_the_image_job(configuration: Config | None) -> bool:
    """Whether background priming should give way to a running image job.

    Section 6.6's rule, which is the execution rule and not a new one: a prime
    on GPU 1 while Forge samples on GPU 0 competes for nothing and may proceed
    if the workload lock is free; a prime on GPU 0 stands down as it always
    has; a processor prime is independent of GPU activity altogether.
    """
    try:
        if not mc_broker.host_busy():
            return False
        return execution_domain(configuration).conflicts_with(
            mc_broker.image_execution_domain())
    except Exception:
        logger.debug("Model Chain: could not compare the priming device with the image job",
                     exc_info=True)
        return True


def _prime_prompt_cache(client) -> None:
    """Prefill the writer's standing instruction, on a thread nobody is waiting on.

    llama.cpp caches a prompt and resumes the next one at their common prefix,
    so the *second* Krea roll on a given server is much cheaper than the first:
    only the creative brief has changed, and the instruction above it is
    already in the cache. The first roll pays for the whole thing. From a
    user's log, on a processor-only placement at 30 tokens a second:

        task 5   | prompt eval time = 35337 ms / 1065 tokens   <- first roll
        task 199 | prompt eval time = 21335 ms /  601 tokens   <- second
        task 405 | prompt eval time = 20258 ms /  596 tokens   <- third

    Thirty-five seconds against twenty. The difference is the instruction, and
    there is no reason for a person watching a progress bar to be the one who
    pays for it: it is the same 460-odd tokens every time, it is known before
    anybody presses anything, and llama-server is started at WebUI boot with
    nothing else to do.

    So it is prefilled then, with a one-token completion whose answer is thrown
    away. What makes this safe to fire from a start that happened *inside* a
    run -- a re-placement mid-roll -- is the workload lock: this asks for it as
    background work and does not wait, so a start that some job is holding the
    GPU for finds it taken and does nothing at all. The roll it would have
    queued in front of is exactly the roll it was meant to help.

    Only when a roll can actually happen, though. That paragraph above says
    "llama-server is started at WebUI boot with nothing else to do", and it is
    not true any more: nothing starts one speculatively, so every start is a
    start somebody asked for and the server always has something else to do.
    Priming the *writer's* instruction after a conversation reply, on an
    installation with Creative Mode and the Composer both switched off, is
    twelve seconds of the image card's compute spent on a prompt that will
    never be sent -- from a user's log, twelve seconds of it running alongside
    the generation it was supposed to be helping.
    """
    global _priming

    if not _writer_is_in_use():
        return
    if _priming is not None and _priming.is_alive():
        return
    thread = threading.Thread(target=_prime, args=(client, config()), name="mc-llm-prime",
                              daemon=True)
    _priming = thread
    thread.start()


def _prime(client, configuration: Config | None = None) -> None:
    try:
        from prompt_master.krea import enhancer

        if _stands_down_for_the_image_job(configuration):
            return
        with mc_broker.workload(mc_broker.FAMILY_LLM, PRIME_LABEL, timeout=0,
                                background=True, required=False,
                                domain=execution_domain(configuration)) as held:
            if not held:
                return
            started = time.monotonic()
            client.stream_chat(
                [{"role": "system", "content": enhancer.system_prompt(False)},
                 {"role": "user", "content": ""}],
                PRIME_TOKENS, PRIME_SEED, lambda _chunk: None,
            )
            logger.info("Model Chain: the writer's instruction is in llama.cpp's prompt "
                        "cache (%.1fs) — the first Krea roll now costs only what the "
                        "creative brief adds", time.monotonic() - started)
    except Exception:
        # Never a failure. Nothing depends on this having run; the only thing
        # that changes when it does not is that somebody waits for the tokens
        # this would have paid for.
        logger.debug("Model Chain: could not prime the prompt cache", exc_info=True)


PRIME_TOKENS = 1
"""Enough to make llama-server prefill and keep the prompt; no more."""

PRIME_SEED = 1


SYCL_SLOW_START_SECONDS = 90.0
"""How long an Intel GPU start has to take before the log explains itself again.

Above this it is a kernel compile rather than a model load, and the number is
worth printing because the *next* start is the measurement that matters: one
that is quick means the graphics driver kept the compiled kernels, and one that
is this slow again means it is not keeping them and every start will pay. That
is a question this extension cannot answer from inside a single start, so it
prints the figure and says what to compare it with.
"""


def _report_start_time(configuration: Config, waited: float, said_for: str = "") -> None:
    """Say how long a slow Intel GPU start took, and what its successor proves.

    Silent for every other device and for a quick start, so nothing about a
    CUDA or processor start changes.
    """
    try:
        if not configuration.uses_sycl_compute or waited < SYCL_SLOW_START_SECONDS:
            return
    except Exception:
        return
    logger.info(
        "Model Chain: %sthat Intel GPU start took %.0f seconds, and most of a first one is "
        "llama.cpp compiling kernels rather than reading the model. The next start is the "
        "one that tells you which: quick means the graphics driver kept them, and this slow "
        "again means it is not keeping them and every start will cost the same.",
        said_for, waited)


def _warn_about_an_idle_card(configuration: Config, layers: str) -> None:
    """Say once, per start, when a card is present and holding nothing it wanted to.

    Mixed Aggressive and GPU / VRAM Only both ask for layers, and llama.cpp with
    none offloaded runs every matrix multiply on the processor -- so a machine
    with a 3090 in it can spend twenty seconds a press at four tokens a second
    while the card sits idle, with nothing on screen or in the log saying that
    was the arrangement. This is that line.

    Mixed Conservative is not that arrangement and is excluded. Zero layers is
    what the user asked that mode for, so there is no shortfall to report; and
    the card is not idle either -- it takes the operations ``--op-offload``
    hands it, which in a user's log was the difference between 50 tokens a
    second on the processor and 82 with the card named. Warning about a setting
    working correctly is how somebody comes to change it back.
    """
    from prompt_master.core.models import CPU_MODE, MIXED_CONSERVATIVE_MODE, normalise_mode
    from prompt_master.inference.device_detection import CPU_DEVICE, NO_OFFLOAD

    if str(layers) != NO_OFFLOAD:
        return
    if str(configuration.device).casefold() == CPU_DEVICE:
        return
    if normalise_mode(configuration.mode) in (MIXED_CONSERVATIVE_MODE, CPU_MODE):
        return
    logger.info("Model Chain: %s will do no work in this placement — nothing was free "
                "to offload into, so the processor writes the whole prompt. Free VRAM "
                "before pressing Generate, choose GPU placement in LLM Studio → Setup, "
                "or pick a backbone that is faster in system RAM (a mixture-of-experts "
                "one is several times faster there than a dense one of the same size).",
                configuration.device_name or configuration.device)


def _bring_up_to_date(configuration: Config, said_for: str = "") -> None:
    """Replace an older llama.cpp build of ours before a server starts from it.

    The user's choice when b13007 was pinned (2026-12-06): every family moves
    to the new release together, and each device gets its build the first time
    it needs it. A directory this extension downloaded that still holds an
    older release is therefore updated here, at the first start from it, in
    place -- the path every state file records does not change.

    Never while another server of ours is running from that directory: the
    swap would fail on Windows with the files held open, and stopping a server
    somebody else is waiting on to save a minute is not this start's call. That
    server's build is updated at the next start nobody else is holding. A
    failed update -- no network, a full disk -- leaves the older build in
    place and this start goes ahead on it, said in the log; a model only the
    new build can load is then refused by llama.cpp's own sentence, which
    :func:`read_failure` turns into one that names the fix.
    """
    import mc_llm_runtime_components
    import mc_llm_setup

    executable = configuration.runtime
    if executable is None:
        return
    try:
        held = mc_llm_setup.outdated(executable)
    except Exception:
        logger.debug("Model Chain: could not ask which llama.cpp release is installed",
                     exc_info=True)
        return
    if not held:
        return
    directory = Path(executable).parent
    if _directory_running(directory):
        logger.info("Model Chain: %sllama.cpp %s stays for this start — another server of "
                    "this extension is running from it, and it is updated to %s at the next "
                    "start nobody else is holding", said_for, held,
                    mc_llm_runtime_components.LLAMA_RELEASE)
        return
    try:
        mc_llm_setup.update(executable, None)
    except Exception as exc:
        logger.warning("Model Chain: %sllama.cpp could not be updated from %s to %s, so this "
                       "start uses the build already installed: %s", said_for, held,
                       mc_llm_runtime_components.LLAMA_RELEASE, exc)


def _directory_running(directory: Path) -> bool:
    """Whether a server of ours is running from the build in ``directory``."""
    try:
        wanted = Path(directory).resolve()
    except OSError:
        return True
    for found in registry.all():
        if not _is_running(found):
            continue
        try:
            runtime = found.configuration().runtime
        except Exception:
            return True
        if runtime is None:
            continue
        try:
            if Path(runtime).resolve().parent == wanted:
                return True
        except OSError:
            return True
    return False


def _layers_argument(placement: mc_llm_context.Placement,
                     gguf: mc_gguf.Gguf | None) -> str:
    """``--n-gpu-layers``, as a number whenever one can be worked out.

    llama.cpp's own argument is an integer, and every invocation of it in the
    wild passes one -- "all" is this project's word, understood here and
    nowhere else with any guarantee. A build that does not parse it does not
    quietly offload fewer layers, it refuses to start, so this is not the cause
    of a slow reply; it is one unknown removed from the list of things a slow
    reply could be. A count above the model's own is clamped by llama.cpp, so
    the fallback when the header could not be read is deliberately far too big
    rather than a guess that might be too small.
    """
    from prompt_master.inference.device_detection import NO_OFFLOAD

    if placement.gpu_layers == mc_llm_context.NO_LAYERS:
        return NO_OFFLOAD
    if placement.gpu_layers != mc_llm_context.ALL_LAYERS:
        return str(placement.gpu_layers)
    blocks = gguf.block_count if gguf is not None else 0
    # +1 for the output layer, which llama.cpp counts separately from the
    # repeating blocks and which is the one whose absence costs the most.
    return str(blocks + 1) if blocks > 0 else str(EVERY_LAYER)


EVERY_LAYER = 999
"""What to ask for when the model's own layer count could not be read."""


def _slots_for(configuration: Config, placement: mc_llm_context.Placement) -> int:
    """The slot count this start may actually ask for.

    Asked in two places on purpose -- once by :func:`_add_slots`, so the
    estimate is of the placement that will really run, and once by the launch
    itself as the last word before the command line is built. A footprint
    priced for three caches and a server started with one would be two
    descriptions of one placement, which is the mistake
    :func:`_profile_arguments` already refuses to make about cache types.
    """
    slots = max(int(getattr(placement, "slots", 1)), 1)
    if slots <= 1:
        return 1
    if not runtime_supports(PARALLEL_FLAG, configuration):
        logger.info("Model Chain: this llama.cpp build does not advertise %s, so it keeps "
                    "one prompt cache; the modes that use different system prompts will "
                    "re-read each other's", PARALLEL_FLAG)
        return 1
    # Refused *at startup*, which is the only evidence worth having about a
    # numeric argument -- and deliberately not `runtime_accepts`, whose
    # help-text search answers an enumeration's question and would call every
    # slot count unsupported. See :func:`runtime_refused`.
    while slots > 1 and runtime_refused(PARALLEL_FLAG, str(slots), configuration):
        # Halved rather than abandoned. A build that would not take six caches
        # may take three, and the two extra attempts this can cost are argument
        # parsing rather than model loads. Keeping the accelerator is the
        # user's stated choice when neither can be had: it is a setting they
        # picked and it pays back on every token, where a cache is worth one
        # prompt re-read.
        slots //= 2
    if slots <= 1:
        logger.info("Model Chain: this llama.cpp build refused %s at every count it was "
                    "offered, so it keeps one prompt cache and its accelerator",
                    PARALLEL_FLAG)
        return 1
    return slots


_SLOT_REPORT = re.compile(r"n_slots\s*=\s*(\d+).*?n_ctx_slot\s*=\s*(\d+)", re.S)


def _check_slots(log_path, offset: int, placement: mc_llm_context.Placement) -> None:
    """Read back what llama.cpp actually built, and say so when it differs.

    ``--ctx-size`` is a *total* that llama.cpp divides among its slots, and the
    one way to get this wrong is silent: a per-slot number passed as the total
    gives every slot a fraction of the context asked for and truncates prompts
    to it without an error. llama.cpp prints what it decided --
    ``n_slots = 3, n_ctx_slot = 8192`` -- so the arithmetic is checked against
    the server rather than trusted.

    Never raises and never fails a start. A log line that could not be read is
    a diagnostic that did not happen, not a placement that is wrong.
    """
    try:
        found = _SLOT_REPORT.search(_text_since(log_path, offset))
        if found is None:
            return
        slots, per_slot = int(found.group(1)), int(found.group(2))
    except Exception:
        logger.debug("Model Chain: could not read the slot report", exc_info=True)
        return
    if slots == placement.slots and per_slot >= placement.context:
        return
    logger.warning(
        "Model Chain: llama.cpp built %d slot(s) of %s tokens where this placement asked "
        "for %d of %s. Prompts longer than %s tokens will be truncated — the context on "
        "the command line is a total divided among the slots, and this start's arithmetic "
        "did not survive it.",
        slots, f"{per_slot:,}", placement.slots, f"{placement.context:,}", f"{per_slot:,}")


def _profile_arguments(configuration: Config,
                       placement: mc_llm_context.Placement) -> dict:
    """The llama-server flags a managed profile adds, and none at all without one.

    Two things arrive here that a running server cannot be told about later:
    the key/value cache types, and whether to use the chat template baked into
    the GGUF. Both are start-time arguments, which is why a profile change
    restarts the server (see :func:`_identity`).

    The cache types come off the *placement* rather than off the profile
    directly, so that whatever negotiation settled on is what llama.cpp is
    actually told -- the estimate and the command line cannot then describe two
    different caches.

    The cache types go to every start since the Setup keeps one per model
    (Advanced → Cache type): what the estimate priced is what llama.cpp is
    told. A file of the user's own defaults to f16, which is what llama.cpp
    ran it with when nothing was passed -- the old Settings page's cache types
    only ever fed the estimate -- so its server is the one it always was
    until somebody chooses otherwise. ``jinja`` is a profile's alone.
    """
    found = {"cache_type_k": placement.kv_type_k, "cache_type_v": placement.kv_type_v}
    if configuration.profile is not None:
        found["jinja"] = bool(configuration.profile.jinja)
    return found


def _save_waiting(server, process) -> None:
    """The saves after a reply still settling, made before the server stops
    (:meth:`mc_llm_slot_cache.Server.save_waiting`): only for a process still
    running. Never raises."""
    if server is None or process is None:
        return
    try:
        if process.poll() is not None:
            return
        server.save_waiting()
    except Exception:
        logger.debug("Model Chain: could not make a waiting save before a stop",
                     exc_info=True)


def _let_go_of_backups(server) -> None:
    """What re-rolls held in RAM of a server that is stopping, let go
    (:mod:`mc_llm_reroll_backup`): no other server can take it back. Never raises."""
    if server is None:
        return
    try:
        import mc_llm_reroll_backup

        mc_llm_reroll_backup.let_go(server)
    except Exception:
        logger.debug("Model Chain: could not let go of a stopped server's re-roll backups",
                     exc_info=True)


def _saved_caches_for(process, flags, executable, configuration: Config,
                      placement: mc_llm_context.Placement, projector):
    """What :mod:`mc_llm_slot_cache` needs to know about a server that just started.

    None when the start did not carry ``--slot-save-path``. The identity is
    taken from what this process was actually given -- the executable, the
    model, the projector, whether ``--swa-full`` was on the line and the cache
    types it was given -- because those decide whether a file
    another process wrote can be read back into this one.
    """
    try:
        given = [str(flag) for flag in flags or ()]
        profile = _profile_arguments(configuration, placement)
        cache_types = (f"{profile.get('cache_type_k', '')}/{profile.get('cache_type_v', '')}"
                       if profile.get("cache_type_k") else "")
        template = (given[given.index(mc_llm_template.TEMPLATE_FILE_FLAG) + 1]
                    if mc_llm_template.TEMPLATE_FILE_FLAG in given[:-1] else "")
        steering = (given[given.index(mc_llm_control_vector.FLAG) + 1]
                    if mc_llm_control_vector.FLAG in given[:-1] else "")
        made = mc_llm_slot_cache.identity(
            executable, configuration.model, projector,
            full_cache=FULL_ATTENTION_WINDOW_FLAG in given, cache_types=cache_types,
            template=template, steering=steering)
        per_token, fixed = _saved_cache_weights(configuration, placement)
        return mc_llm_slot_cache.started(process, flags, made, model=configuration.model,
                                         per_token=per_token, fixed=fixed)
    except Exception:
        logger.debug("Model Chain: could not set up saved prompt caches for this start",
                     exc_info=True)
        return None


def _saved_cache_weights(configuration: Config,
                         placement: mc_llm_context.Placement) -> tuple[float, int]:
    """What one token of this start's cache, and its recurrent state, weigh in a slot file.

    The whole model's, wherever its blocks run: a slot file holds every block's
    cache, the ones in system RAM as much as the ones on the card, so the
    placement is read as if every block were offloaded. ``(0.0, 0)`` when the
    header cannot be read, and a save is then checked against the drive's
    reserve alone (:meth:`mc_llm_slot_cache.Server.save`).
    """
    try:
        import dataclasses

        described = mc_gguf.describe(Path(configuration.model))
        if described is None:
            return 0.0, 0
        whole = dataclasses.replace(placement, on_gpu=True,
                                    gpu_layers=mc_llm_context.ALL_LAYERS)
        return (float(mc_llm_context.kv_bytes_per_token(described, whole)),
                int(mc_llm_context.recurrent_bytes(described, whole)))
    except Exception:
        logger.debug("Model Chain: could not weigh this start's saved prompt cache",
                     exc_info=True)
        return 0.0, 0


def _room_clause(configuration: Config, before: int) -> str:
    """What the start line says about the memory this placement is going into.

    Three pools, three sentences. A CUDA placement names the card's free VRAM,
    as it always has; an Intel GPU names the shared system memory that is
    safe to use, with the numbers it was worked out from; a processor
    placement names free system RAM, which is the figure that actually
    decides how it loads. The old line printed the image card's free VRAM for
    all three, which for the second and third was a number about a card the
    model was not going to.
    """
    try:
        if configuration.uses_sycl_compute:
            import mc_llm_sycl

            return mc_llm_sycl.budget().describe()
        if not configuration.uses_cuda_compute:
            free = int(mc_broker.free_ram_bytes() or 0)
            return (f"{free / _GB:.1f} GB of system RAM free" if free > 0
                    else "system RAM free: could not be read")
    except Exception:
        logger.debug("Model Chain: could not describe the room this start has", exc_info=True)
    return f"{before / _GB:.1f} GB free"


def _device_label(configuration: Config) -> str:
    """The card's name, without the numbers recorded beside it during setup.

    ``gpu_device_name`` is stored once, when the device was detected, and it
    carries a snapshot of that moment's free VRAM inside it: "NVIDIA GeForce
    RTX 3090 (24575 MiB, 23304 MiB free)". Printed months later beside a
    placement decision that was made from a live reading, it is not merely
    stale -- it is the number a person debugging a placement will believe,
    sitting in the same sentence as the placement it appears to explain. So the
    name is kept and the parenthetical is dropped, and the line that used to
    carry it now says what was actually free when the decision was made.
    """
    name = configuration.device_name or configuration.device
    head, _, _ = name.partition(" (")
    return head.strip() or configuration.device


def _identity(configuration: Config, projector=None) -> tuple:
    """Everything the user chose, as opposed to everything the card decided.

    The split this returns is the point. A server has to be restarted when the
    *settings* behind it change -- a different model, another device, a context
    the user typed -- and must not be restarted merely because the arithmetic
    that reads free VRAM came back with a slightly different answer than it did
    a minute ago. Only the first list is here; the second is the negotiated
    placement, and :func:`_worth_restarting` decides how much of a difference
    there has to be in that before a running server is given up.
    """
    return (str(configuration.runtime), str(configuration.model), str(projector),
            int(configuration.gpu_index), str(configuration.device),
            str(configuration.gpu_layers), int(configuration.context_size),
            str(configuration.context_mode), str(configuration.kv_type_k),
            str(configuration.kv_type_v),
            # The mode, because two of them are otherwise indistinguishable
            # here. Mixed Aggressive and Mixed Conservative name the same card
            # and both record zero layers -- the difference is what happens
            # next, and it is a different command line and a different amount
            # of the card. Without this, switching between them reuses the
            # server that is already up, and two roles configured one each way
            # would share one process against the user's explicit choice.
            str(configuration.mode),
            # The profile is a *choice* even though nobody typed it: switching
            # backbones changes the template flag and the samplers, and two of
            # those are command-line arguments a running server cannot be told
            # about. Without this, a switch between two models that happened to
            # want the same context and cache types would have reused the
            # server that was already up -- still holding the previous weights.
            str(configuration.profile_id),
            # The two performance axes, because both are start-time facts. A
            # server started with ``--spec-type`` cannot be given it later,
            # and one started with it cannot be told to stop. A change to the
            # *setting* restarts the server here; what is actually running is
            # compared beside it -- see :meth:`Runtime.client` and
            # :attr:`mc_llm_accel.Plan.identity` -- because ``auto`` resolves
            # against the catalogue and the binary rather than against this.
            str(configuration.accelerator), str(configuration.memory_priority),
            # A context a request asked for of its own (Learn's, :func:`sized`): its
            # start is never the model's own start, and the model's own never its.
            int(getattr(configuration, "asked_context", 0) or 0))


def _offloaded_layers(placement: mc_llm_context.Placement, total: int) -> int:
    """``placement``'s layer count as a number two placements can be compared by."""
    if not placement.on_gpu:
        return 0
    if placement.gpu_layers == mc_llm_context.ALL_LAYERS:
        return total if total > 0 else 1 << 30
    return max(int(placement.gpu_layers), 0)


def _spilled_experts(placement: mc_llm_context.Placement, total: int) -> int:
    """``placement``'s expert split as a number two placements can be compared by."""
    layers = int(placement.cpu_expert_layers)
    if layers == mc_llm_context.ALL_EXPERTS:
        return total if total > 0 else 1 << 30
    return max(layers, 0)


def _worthwhile_layer_gain(total_layers: int) -> int:
    """The fewest extra blocks on the card that justify stopping a working server.

    A quarter of the model, never fewer than :data:`MINIMUM_LAYER_GAIN`. With no
    block count to go on the floor is the whole answer, which is the
    conservative direction: an unknown model is not a reason to restart for one
    block.
    """
    if total_layers <= 0:
        return MINIMUM_LAYER_GAIN
    return max(int(total_layers * LAYER_UPGRADE_FRACTION), MINIMUM_LAYER_GAIN)


def _moved_to_system_ram(placement: mc_llm_context.Placement) -> mc_llm_context.Placement:
    """``placement`` as :meth:`Runtime._restart_in_system_ram` moves it: every layer in
    system RAM, nothing of it resident on the card.

    The context, the cache types, the caches and the draft are kept: it is the same
    server, started again where the image side is not. The card stays named on
    ``--device`` -- the configuration's, unchanged -- so llama.cpp can still hand it the
    operations it hands a card holding no layers, as Mixed Conservative's placement
    does; and like that placement it is counted as holding no VRAM (``on_gpu`` false),
    which is what a reclaim (:meth:`Runtime.release`), the register (:meth:`Runtime._touch`)
    and every "free, plus ours" read it as.
    """
    from dataclasses import replace

    return replace(placement, gpu_layers=mc_llm_context.NO_LAYERS, on_gpu=False,
                   cpu_expert_layers=mc_llm_context.NO_EXPERTS)


def _worth_restarting(current: mc_llm_context.Placement, wanted: mc_llm_context.Placement,
                      total_layers: int = 0) -> bool:
    """Whether ``wanted`` is enough of an improvement to stop a server for.

    Only ever an improvement. A running llama-server holds the VRAM it was
    given, and moving it somewhere smaller frees nothing anybody asked for --
    the image side has its own way of asking, which is :meth:`Runtime.release`.
    So a placement that would be *worse* than the one already running is not a
    reason to restart, and answering that question the other way round is
    exactly how a card with room on it ends up running two layers of a model in
    VRAM and twenty-eight in system RAM.
    """
    if wanted.on_gpu != current.on_gpu:
        if not wanted.on_gpu:
            return False
        # Back onto the card from system RAM, where a server is only when the image
        # side took the card from it (:meth:`Runtime._restart_in_system_ram`). Only for a
        # real share of the model there, and never for less context than it is holding:
        # a preview that lands on no layers, or shrinks the context to fit, would stop a
        # server that is answering for one that is no better -- or that forgets the
        # front of the conversation.
        return (_offloaded_layers(wanted, total_layers) >= _worthwhile_layer_gain(total_layers)
                and int(wanted.context) >= int(current.context))

    here = _offloaded_layers(current, total_layers)
    there = _offloaded_layers(wanted, total_layers)
    if there != here:
        return there - here >= _worthwhile_layer_gain(total_layers)

    # Same blocks on the card, fewer of their experts in system RAM: the same
    # placement with more of the weights resident, which is the improvement this
    # ladder's finer steps exist to be able to offer back.
    spilled_here = _spilled_experts(current, total_layers)
    spilled_there = _spilled_experts(wanted, total_layers)
    if spilled_there != spilled_here:
        return spilled_here - spilled_there >= MINIMUM_EXPERT_GAIN
    if (wanted.draft and wanted.draft_model is not None and not current.draft
            and int(wanted.context) >= int(current.context)):
        # The draft model a fuller card had no room for, at no cost in context.
        return True
    return wanted.context >= current.context * (1.0 + CONTEXT_UPGRADE_FRACTION)


@dataclass
class Report:
    """What the last load did, for the status line and the residency panel."""

    placement: mc_llm_context.Placement | None = None
    estimate: mc_llm_context.Estimate | None = None
    notes: tuple[str, ...] = ()
    observed_bytes: int = 0
    started_at: float = 0.0
    model: str = ""
    fits: bool = True
    offload: Offload = field(default_factory=Offload)
    """What llama.cpp said it did, as opposed to what it was asked to do."""
    plan: mc_llm_accel.Plan = field(default_factory=mc_llm_accel.Plan)
    """Which accelerator actually ran, and what it was measured to need.

    Section 14 asks the status line to name the mechanism rather than the
    preset, and section 9 says the same thing about ``auto``: "status must name
    the mechanism actually used". This is that, kept beside the placement it
    was decided with so the two cannot be reported out of step."""
    speculation: "Speculation" = field(default_factory=lambda: Speculation())
    """Drafted and accepted token counts, where llama.cpp reported them."""
    seen_bytes: int = -1
    """What the card's free reading saw this server take, where that is less than
    :attr:`observed_bytes`; -1 where the two are the same.

    They part where llama.cpp's load report stood in for a reading that had not
    moved (:func:`_reconciled_residency`). On the user's Windows 3090 the reading
    never moved at all -- "moved by 0.0 GB ... llama.cpp reports 18.5 GB", on
    every start, and still 22.7 GB free thirteen minutes later -- so the bytes
    this server holds were still counted as free by every later reading, and
    adding them back as well counted them twice: 22.7 + 18.5 GB on a 24 GB card.
    See :meth:`Runtime._counted`."""
    asked_context: int = 0
    """The context a request of its own asked this start for (Learn's,
    :attr:`Config.asked_context`), or 0 for the model's own start: what
    :meth:`Runtime.context_for` tells a request it runs at."""


SYSTEM_RAM_MARGIN = 1.15
"""How much free system RAM a load wants, as a multiple of what it will read.

llama.cpp reads a GGUF through ``mmap``, so the file's pages go through system
RAM whether the weights end up on the card or not, and anything left on the
processor stays there. Fifteen per cent over the top of it covers the runtime,
the projector and the page cache having something else to do -- and below that
the operating system starts paging the model against itself, which is how a
load that normally takes twenty seconds takes four minutes and a reply that
should stream arrives a word at a time.
"""


def _warn_about_system_ram(configuration: Config, placement: mc_llm_context.Placement) -> None:
    """Say so when there is not enough system RAM to read the model comfortably.

    A warning and not a refusal. It is the machine's memory, the user may know
    exactly what else is using it, and llama.cpp will make an honest attempt
    either way. What is not acceptable is for it to be slow for a reason
    nothing on screen mentions -- this is the single most common cause of a
    load that appears to hang, and the one thing this extension cannot do
    anything about from inside the WebUI's own process.
    """
    try:
        import mc_memory

        free = int(mc_memory.free_ram_bytes())
        needed = int(Path(configuration.model).stat().st_size)
    except (OSError, ValueError, AttributeError):
        return
    if free <= 0 or needed <= 0 or free >= needed * SYSTEM_RAM_MARGIN:
        return
    logger.warning(
        "Model Chain: only %.1f GB of system RAM is free and the model is %.1f GB. llama.cpp "
        "reads it through the page cache whatever ends up on the card, so expect a slow load "
        "and slow replies until something else on this machine gives that memory back%s",
        free / _GB, needed / _GB,
        "" if placement.gpu_layers == mc_llm_context.ALL_LAYERS
        else " — and this placement already leaves part of the model there, which is worse")


class _StartFailed(RuntimeError):
    """A start that did not come up, with llama.cpp's own reason attached.

    ``deficit`` is how many bytes short the card was, when something measured
    it -- llama.cpp's own projection, stopped by :class:`_ProjectionGuard` --
    and the next attempt leaves at least that much more room."""

    def __init__(self, message: str, out_of_memory: bool = False,
                 bad_argument: str = "", bad_value: str = "", deficit: int = 0):
        super().__init__(message)
        self.out_of_memory = out_of_memory
        self.bad_argument = bad_argument
        self.bad_value = bad_value
        self.deficit = max(int(deficit), 0)


PROJECTION_WAIT_SECONDS = 60.0
"""How long :class:`_ProjectionGuard` looks for llama.cpp's projection.

It is written about a second into a start, before the weights load; a build
that never writes it (``--fit off``, or one older than the fit) has started
loading long before a minute is up, and the guard has nothing to say about it."""

PROJECTION_POLL_SECONDS = 0.2

GUARD_HEADROOM = 256 * _MB
"""Room a start must leave on the card beyond llama.cpp's projection.

The projection is what llama.cpp will allocate for the model; the card also
needs a little for what it allocates as it runs (cuBLAS's workspace, the
memory pool's growth), which no projection names."""


class _ProjectionGuard:
    """Stop a start that llama.cpp itself says will not fit, before the weights load.

    llama.cpp b13007 measures the contexts it is about to build a second into
    every start and says so: ``projected to use 32650 MiB of device memory vs.
    30991 MiB of free device memory``, from the user's 5090 (2026-12-06), every
    one of four million-token starts. With ``--n-gpu-layers`` given -- this
    extension always gives it -- it changes nothing and goes on, and on Windows
    the CUDA driver lets the overflow land in shared system memory: the server
    comes up, the card reads nothing free, and every token reads the spilled
    part over PCIe. Then the WanGP watch saw a full card and stopped the server
    in the middle of a reply.

    So the projection is read as it is written, beside the two things it leaves
    out -- the vision projector (b13007's own worst case for it, or this
    module's) and the draft's hidden states -- and held against the card's free
    memory less what is kept on it for others (WanGP's room, an image plan's).
    A start past that is stopped there, about a second and a half in, and
    fails as out of memory with the deficit: :meth:`Runtime.client` tries again
    with that much more room, which is the ladder's next rung.

    It only reads and stops. A build that writes no projection is left alone.
    """

    def __init__(self, process, log_path, offset: int, kept: int, extra: int,
                 projector: int):
        self._process = process
        self._log_path = log_path
        self._offset = int(offset)
        self._kept = max(int(kept), 0)
        self._extra = max(int(extra), 0)
        self._projector = max(int(projector), 0)
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self.tripped = ""
        self.deficit = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._watch, name="llama-projection",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def verdict(self, text: str) -> tuple[str, int] | None:
        """``(sentence, deficit)`` for a projection that does not fit, ``("", 0)``
        for one that does, and ``None`` while ``text`` holds no projection yet."""
        found = _PROJECTED.search(text)
        if found is None:
            return None
        projected, free = int(found.group(1)) * _MB, int(found.group(2)) * _MB
        worst = _PROJECTOR_WORST.search(text)
        projector = int(float(worst.group(1)) * _MB) if worst else self._projector
        needed = projected + projector + self._extra + GUARD_HEADROOM
        allowed = free - self._kept
        if needed <= allowed:
            return "", 0
        deficit = needed - allowed
        kept = (f", less {self._kept / _GB:.1f} GB kept on it for others"
                if self._kept >= _GB // 10 else "")
        sentence = (f"llama.cpp projected {projected / _GB:.1f} GB on the card, "
                    f"{(projector + self._extra) / _GB:.1f} GB more beside it, against "
                    f"{free / _GB:.1f} GB free{kept}: {deficit / _GB:.1f} GB short, so the "
                    f"start was stopped before the weights loaded")
        return sentence, deficit

    def _watch(self) -> None:
        deadline = time.monotonic() + PROJECTION_WAIT_SECONDS
        while not self._done.is_set() and time.monotonic() < deadline:
            found = self.verdict(_text_since(self._log_path, self._offset))
            if found is not None:
                sentence, deficit = found
                if sentence:
                    self.tripped, self.deficit = sentence, deficit
                    _end_process(self._process)
                return
            self._done.wait(PROJECTION_POLL_SECONDS)


def _kept_for_others(configuration: Config, free_before: int) -> int | None:
    """What of the card's free memory a start may not take, or None.

    WanGP's room and an image plan's share: the card's free memory less what
    :func:`_spendable` allows. Read before the server exists, because its own
    CUDA context comes off the card's free memory the moment it does, and
    llama.cpp's projection is compared with a free figure that has already
    lost it -- read after, the context would be taken off twice. None where
    there is nothing to read: no card, or a reading of nothing free.
    """
    if not configuration.uses_cuda_compute or free_before <= 0:
        return None
    try:
        spendable = _spendable(0, card_of(configuration), configuration=configuration)
    except Exception:
        logger.debug("Model Chain: could not read what the card keeps for others",
                     exc_info=True)
        return None
    return max(int(free_before) - int(spendable), 0)


def _guard_the_projection(configuration: Config, placement, projector, process, log_path,
                          offset: int, kept: int | None, gguf) -> "_ProjectionGuard | None":
    """A :class:`_ProjectionGuard` watching this start, or None where there is
    nothing to guard: a placement off the card, or a card that cannot be read
    (``kept`` None, from :func:`_kept_for_others`)."""
    if (kept is None or not configuration.uses_cuda_compute
            or not getattr(placement, "on_gpu", False) or getattr(placement, "uma", False)
            or placement.gpu_layers == mc_llm_context.NO_LAYERS):
        return None
    try:
        extra = mc_llm_context.draft_hidden_bytes(gguf, placement) if gguf is not None else 0
        guard = _ProjectionGuard(process, log_path, offset, kept, extra,
                                 projector_bytes(configuration, projector is not None))
        guard.start()
        return guard
    except Exception:
        logger.debug("Model Chain: could not watch llama.cpp's projection", exc_info=True)
        return None


def _end_process(process) -> None:
    """End ``process``'s llama-server from another thread, leaving the rest to it.

    The child is terminated, not the wrapper stopped: the thread waiting for it
    to become ready sees it exit and raises as for any failed start, and stops
    the wrapper itself -- which closes the log file it owns."""
    child = getattr(process, "process", None)
    try:
        if child is not None and child.poll() is None:
            child.terminate()
            return
    except Exception:
        logger.debug("Model Chain: could not end a start llama.cpp projected short",
                     exc_info=True)
    try:
        process.stop()
    except Exception:
        logger.debug("Model Chain: could not stop a start llama.cpp projected short",
                     exc_info=True)


STUCK_EXIT_SECONDS = 10.0
"""How long a llama-server that stopped answering is given to exit once ended
(:meth:`Runtime.end_stuck`) before it is killed."""

START_ATTEMPTS = 3
"""How many placements to try before giving up on a start.

Only a placement that ran out of VRAM is retried, and each attempt asks for
meaningfully less than the last, so three is enough to walk a large model down
onto a card that will not take it whole -- and small enough that a start which
is failing for some other reason still fails quickly.
"""

WANGP_POLL_SECONDS = 2.0
"""How often a start waiting for WanGP looks again."""

WANGP_WAIT_SECONDS = 45 * 60.0
"""The longest a start waits for WanGP before it is refused instead."""

WANGP_SETTLE_SECONDS = 10.0
"""How long the room must stay once WanGP has given it back, before a start that
waited for it goes on. WanGP loads and unloads its model around every
generation, so the card can look free for a moment between two tasks of its
queue -- and a million-token start that began in that moment would meet the
next task loading on top of it."""


def _cancelled(cancel) -> bool:
    """Whether ``cancel`` -- an Event, a callable, or None -- says stop."""
    if cancel is None:
        return False
    try:
        if hasattr(cancel, "is_set"):
            return bool(cancel.is_set())
        if callable(cancel):
            return bool(cancel())
    except Exception:
        return False
    return False

RESIDENCY_SETTLE_ATTEMPTS = 4
RESIDENCY_SETTLE_SECONDS = 0.25
"""How long to keep asking the driver what a new server took.

A second at the outside, and only on the path where the first answer was
implausible -- an on-GPU placement that appears to be holding nothing, or a
sliver of what was sent to it. A start already costs several seconds; a fifth
of one to stop printing "0.0 GB VRAM" about a model holding fourteen is cheap.
"""

RESIDENCY_PLAUSIBLE_FRACTION = 0.25
"""How little of the weights the driver may report before the reading is doubted.

The zero case was already retried, and it turned out not to be the only shape
the same failure takes. From a user's log: an "all layers on the GPU" start of
a 15.6 GB model measured 0.1 GB -- the CUDA context and nothing else -- and
was believed at once, because a tenth of a gigabyte is not zero. Forty seconds
later the next start read the same card as still having 22.7 GB free and
placed a second server against it. Below a quarter of the weights this
placement sends to the card, the reading is treated exactly as a zero is:
asked again, briefly, before it is written down. A card that genuinely took a
quarter reads the same after the wait, and is then believed and warned about.
"""


def _expected_weights(gguf, placement: mc_llm_context.Placement) -> int:
    """The weights this placement sends to the card, as the estimator counts them.

    Zero when the header could not be read, which switches the plausibility
    check off rather than inventing a figure to doubt readings against.
    """
    if gguf is None or not getattr(gguf, "usable", False):
        return 0
    try:
        return max(int(mc_llm_context.weights_bytes(gguf, placement)), 0)
    except Exception:
        logger.debug("Model Chain: could not size the weights this placement sends to the "
                     "card", exc_info=True)
        return 0


def _implausible(observed: int, expected: int) -> bool:
    """Whether a free-VRAM difference is too small to be the placement it measures."""
    if observed <= 0:
        return True
    return expected > 0 and observed < expected * RESIDENCY_PLAUSIBLE_FRACTION


def _reconciled_residency(observed: int, expected: int, offload: "Offload",
                          placement: mc_llm_context.Placement) -> int:
    """The residency to record: the driver's difference, unless llama.cpp knows better.

    The difference of two free-VRAM readings is the only measurement this
    extension can take from outside another process, and it has been wrong in
    both directions. The load report is the process's own account of what it
    put on the card. When the two disagree by the margin that means the driver
    has not caught up -- the difference is a sliver of the weights and the
    report names gigabytes of device buffers -- the report is used, and the
    line says so. A plausible difference is kept: it includes the context and
    compute buffers the report does not itemise, and it is what every earlier
    figure in this module was.
    """
    if not getattr(placement, "on_gpu", False) or placement.gpu_layers == mc_llm_context.NO_LAYERS:
        return observed
    if getattr(placement, "uma", False):
        # The report names buffers on the device, and on an Intel GPU those
        # buffers are system RAM. Reading them as VRAM here is how a SYCL
        # server would come to be declared resident on a card it is not on.
        return observed
    if not _implausible(observed, expected):
        return observed
    try:
        reported = int(offload.device_resident_bytes) if offload.known else 0
    except Exception:
        return observed
    if reported <= 0 or _implausible(reported, expected):
        return observed
    logger.info("Model Chain: the card's free VRAM moved by %.1f GB after llama-server started, "
                "but llama.cpp reports %.1f GB of weights and cache on it — the driver's figure "
                "has not caught up, and the report is what is recorded",
                max(observed, 0) / _GB, reported / _GB)
    return reported


PLANNED_FRACTION = 0.9
"""How much of the weights the placement planned for the card it must have taken."""


def _took_what_was_planned(offload: "Offload", negotiated: "Negotiation") -> bool:
    """Whether llama.cpp put on the card the weights the placement planned there.

    Weights in system RAM are a spill only when they were meant for the card. A
    placement that moved experts out keeps them there by design, and a model
    whose own design keeps a large table on the host -- Qwen4's per-layer
    n-gram embedding, 14.6 GB of host-mapped weights from the user's 5090 --
    shows a large system share with every planned weight on the card. The
    warning was "82% of the weights are in system RAM" about such a start.
    """
    estimate = getattr(negotiated, "estimate", None)
    planned = int(getattr(estimate, "weights_bytes", 0) or 0)
    if planned <= 0:
        return False
    return offload.device_bytes >= planned * PLANNED_FRACTION


def _calibration_reading(observed: int, offload: "Offload | None", projector: int) -> int:
    """What a CUDA start's measurement is filed at in the calibration.

    The card's lost free memory, as it always was, less the vision projector:
    the projector is priced apart (:func:`projector_bytes`), and left in the
    measurement it was priced twice on every later start of the placement.

    Unless llama.cpp's own account says more. On Windows the CUDA driver's
    system-memory fallback lets llama.cpp allocate past the card, and the card
    then reads nearly nothing free whatever was allocated: from the user's 5090
    (2026-12-06), 30.9 GB "taken" by a start that had put 31.9 GB of buffers on
    the card beside a 1.1 GB projector. So the reading is the larger of the
    card's figure and the report's device buffers
    (:attr:`Offload.device_footprint_bytes`, which hold no projector) together
    with what the server's own CUDA context took before llama.cpp read the
    card's free memory -- the card lost that too, and no buffer names it: what
    the card lost beyond the free memory llama.cpp saw, which a start that
    filled the card measures to within the little it left free. A report that
    does not itemise its buffers, or names no free memory, leaves the card's
    figure.
    """
    measured = max(int(observed) - max(int(projector), 0), 0)
    reported = free = 0
    if offload is not None:
        try:
            reported = int(offload.device_footprint_bytes)
            free = int(offload.free_at_start_bytes)
        except Exception:
            reported = free = 0
    if reported <= 0 or free <= 0:
        return measured
    return max(measured, reported + max(int(observed) - free, 0))


CUDA_CONTEXT_BYTES = 3 * _GB // 4
"""What a process's own CUDA context takes on a card, in no report of its buffers (0.74 GB on
the user's 5090, 2026-12-06)."""

OVERSPEND_TOLERANCE = 256 * 1024 * 1024
"""How far above its allowance a running server may sit before it is re-placed.

Both sides of that comparison are measurements. A quarter of a gigabyte is
larger than the noise in either and far smaller than any placement step the
ladder can offer, so a real overshoot is always acted on and a rounding error
never is.
"""

RETRY_HEADROOM = 3 * _GB
"""How much more room each retry leaves. Large enough to change the placement:
a step that only trimmed the context would ask the driver for the same
allocation that had just been refused."""


def _signature_of(configuration: Config, projector, placement,
                  plan: mc_llm_accel.Plan | None = None) -> tuple:
    """What a running server would have to be restarted to change.

    The expert split is in it because it is a start-time argument like the
    other two: a placement that moved two more blocks' experts is a different
    command line, and a signature that could not tell the two apart would hand
    back the server that had just run out of memory.

    The accelerator is in it for the same reason and one more. ``--spec-draft-
    model`` is a start-time argument, so a server started without one cannot be
    given one later, and a plan carrying a runtime of its own would be a
    different program besides. A signature blind to either would hand back an
    ordinary server for a request that had just been promised an accelerator.
    """
    return (plan.runtime if plan is not None and plan.runtime is not None
            else configuration.runtime,
            configuration.model, projector,
            configuration.gpu_index, configuration.device,
            placement.context, placement.gpu_layers, placement.cpu_expert_layers,
            # A start-time argument like the other three: --parallel and
            # --ctx-size are fixed when the process starts, so a server holding
            # one cache cannot be given three without being replaced.
            placement.slots,
            plan.identity if plan is not None else (),
            # Learn's start is a process of its own even where its placement came
            # out the same as the model's own: closing Learn stops it, and with it
            # everything it holds of that conversation (:meth:`Runtime.stop_asked`).
            int(getattr(configuration, "asked_context", 0) or 0))


def _next_expert_floor(placement) -> int:
    """The expert split to insist on after ``placement`` ran out of memory.

    Two more blocks than the attempt that failed -- see
    :data:`EXPERT_RETRY_STEP` -- and nothing at all when there were no experts
    moved yet, because the added headroom will have the ladder compute a real
    number for itself. A placement that had already moved every expert has
    nothing left to give at this rung and says so by keeping the sentinel.
    """
    layers = int(getattr(placement, "cpu_expert_layers", mc_llm_context.NO_EXPERTS))
    if layers == mc_llm_context.ALL_EXPERTS:
        return mc_llm_context.ALL_EXPERTS
    if layers <= mc_llm_context.NO_EXPERTS:
        return mc_llm_context.NO_EXPERTS
    return layers + EXPERT_RETRY_STEP


OUTGROWN_ROOM = "room"
OUTGROWN_OVERSPEND = "overspend"


@dataclass(frozen=True)
class _Working:
    """A start that came up: what it was negotiated, planned and signed as."""

    negotiated: "Negotiation"
    plan: "mc_llm_accel.Plan | None"
    signature: tuple


def _say_up() -> None:
    """Tell the card's queue the language model is back (:mod:`mc_card_queue`)."""
    try:
        import mc_card_queue

        mc_card_queue.llm_is_up()
    except Exception:
        logger.debug("Model Chain: could not note that the language model is back",
                     exc_info=True)


@dataclass(frozen=True)
class _RefusedUpgrade:
    """An upgrade that did not start, and what has to change before it is tried again.

    ``room`` is what :func:`_spendable` has to read, with the running server's
    counted bytes added back, before a placement that :func:`_covers` this one
    is proposed again: the room the upgrade was proposed in, and the shortfall
    llama.cpp measured on top (or :data:`RETRY_HEADROOM` where nothing measured
    it). ``identity`` is the server's it was refused for; another model, card or
    setting is another question."""

    identity: tuple
    placement: mc_llm_context.Placement
    room: int
    total_layers: int = 0


def _covers(wanted: mc_llm_context.Placement, refused: mc_llm_context.Placement,
            total_layers: int = 0) -> bool:
    """Whether ``wanted`` asks the card for at least everything ``refused`` asked.

    On the card where it was, as many blocks there, no more of their experts in
    system RAM, as many warm caches, as long a context, and the draft context if
    it had one. A placement smaller in any of those is a different question,
    and the negotiation that priced it is left to answer it."""
    if bool(refused.on_gpu) and not bool(wanted.on_gpu):
        return False
    return (_offloaded_layers(wanted, total_layers) >= _offloaded_layers(refused, total_layers)
            and _spilled_experts(wanted, total_layers) <= _spilled_experts(refused, total_layers)
            and int(wanted.slots) >= int(refused.slots)
            and int(wanted.context) >= int(refused.context)
            and (bool(getattr(wanted, "draft", False))
                 or not bool(getattr(refused, "draft", False))))


def _unreturned(counted: int, before_stop: int, card) -> int:
    """What of a stopped server's VRAM the card's free reading has not given back yet.

    ``counted`` is what the reading counted as the server's while it ran
    (:meth:`Runtime._counted`) and ``before_stop`` the reading just before it
    was stopped. A reading that has caught up has given all of it back, and
    adding it again would count it twice -- which every retry after a failed
    start did, by passing the stopped server's bytes as still ours: "Trying
    again with 5.3 GB more headroom" and then "10.7 GB more", each with the
    identical placement, because the headroom was taken out of 18.5 GB that were
    being counted a second time. A reading that lags is topped up by what it
    still owes; one that never saw the server is owed nothing. A card that
    cannot be read keeps the old answer, ``counted``.
    """
    counted = max(int(counted), 0)
    if counted <= 0 or before_stop <= 0:
        return counted
    try:
        now = int(mc_broker.device_free_vram_bytes(card))
    except Exception:
        return counted
    if now <= 0:
        return counted
    return max(counted - max(now - int(before_stop), 0), 0)


_glance = threading.local()


@contextlib.contextmanager
def glancing():
    """The runtimes read for a page being drawn, on this thread, without waiting for one.

    A model's whole start holds its runtime's lock, up to minutes for a large file, and
    so did every reading the Setup makes: the tab opened on what it had last shown and
    nothing in it moved until the load was over (2026-12-24: "the UI chugs in this
    tab"). Inside this, a reading waits :data:`CLIENT_NOW_SECONDS` for a held lock, once,
    and is then taken as it stands. Yields the answer to "was anything held", for the
    page to say so. For drawing only: nothing decided inside may start, stop or place."""
    outer = getattr(_glance, "missed", None)
    _glance.missed = missed = set() if outer is None else outer
    try:
        yield lambda: bool(missed)
    finally:
        _glance.missed = outer


class _RuntimeLock:
    """A runtime's lock: an ``RLock``, but for a page being drawn (:func:`glancing`)."""

    def __init__(self):
        self._lock = threading.RLock()
        self._held = threading.local()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self):
        missed = getattr(_glance, "missed", None)
        if missed is None:
            taken = self._lock.acquire()
        else:
            taken = self._lock.acquire(blocking=False) or (
                id(self) not in missed and self._lock.acquire(timeout=CLIENT_NOW_SECONDS))
            if not taken:
                missed.add(id(self))
        stack = getattr(self._held, "stack", None)
        if stack is None:
            stack = self._held.stack = []
        stack.append(taken)
        return self

    def __exit__(self, *_exc):
        if self._held.stack.pop():
            self._lock.release()
        return False


class Runtime:
    """One managed llama-server, placed by the broker and reclaimable by it."""

    def __init__(self, residency_key: str = "", roles: tuple = ()):
        self._lock = _RuntimeLock()
        self._process = None
        self._signature: tuple | None = None
        self._identity: tuple | None = None
        self._accelerator: tuple = ()
        """The accelerator identity the running server was started with.

        Beside ``_identity`` rather than inside it, because the two answer
        different questions. ``_identity`` is what the *user chose*, and a
        change to it is a setting change. This is what was *resolved* from that
        choice against the files on disk -- so installing a draft model turns
        an ``auto`` configuration from ordinary decoding into MTP without any
        setting having changed -- a different backbone, or a runtime that has
        learned what it accepts -- and the warm server has to be replaced."""
        self._projector: Path | None = None
        """The vision projector the *running* process was started with.

        The third of the three facts :mod:`mc_llm_vision` keeps apart, and the
        only one that is process state. ``configuration.mmproj`` says which
        projector is compatible with the selected model; this says whether the
        server that is up was actually launched with ``--mmproj``, which is the
        difference between a capability that has to be paid for and one that has
        already been paid for.

        It is what makes vision *sticky*. A text-only request reads this rather
        than deriving a wanted projector of ``None`` from its own needs, so a
        warm vision-capable server satisfies it as it stands -- see
        :meth:`_wanted_projector`, and design intent sections 5.6 and 6."""
        self._placement: mc_llm_context.Placement | None = None
        self._working: "_Working | None" = None
        """The start that is running -- its negotiation, plan and signature -- kept
        so that an upgrade which will not start can start it again (see
        :meth:`client`). Cleared with the rest of the process's state."""
        self._refused: "_RefusedUpgrade | None" = None
        """An upgrade that did not start, and the room it is waiting for.

        Kept past the stop that follows, deliberately: it is what keeps the next
        request from proposing the same placement again (rule 16), and a server
        started from other settings is a different question, which
        :meth:`_outgrown` tells by the identity it was recorded under."""
        self._why_outgrown = ""
        """Why :meth:`_outgrown` last said yes: :data:`OUTGROWN_ROOM` for a larger
        placement that now fits, :data:`OUTGROWN_OVERSPEND` for a server that
        holds more than the plan leaves it. Only the first is an upgrade that
        may go back to the placement it came from."""
        self._log: tuple | None = None
        """``(path, offset)`` of the running server's slice of the log."""
        self._video_dir: str | None = None
        """The ffmpeg folder the running server was started with
        (``--video-ffmpeg-dir``, :mod:`mc_llm_ffmpeg`), or None for a start
        without it. A video request finds a server started before ffmpeg was
        installed by this, and has it started again once (:meth:`_lacks_video`)."""
        self._saved_caches = None
        """What :mod:`mc_llm_slot_cache` knows about the running process, or None.

        Set when a start carried ``--slot-save-path`` and cleared with the rest
        of the process's state, so a conversation's cache is only ever saved
        from, and restored into, a server that was started able to do it."""
        self.report = Report()
        self._own_report = self.report
        """The report of the model's own last start -- never of a start a request asked a
        context of its own for (Learn's, :attr:`Report.asked_context`): what a request of
        the model's own is told it runs at while Learn's server runs, and after it
        stopped (:meth:`context_for`)."""
        self._asked = 0
        """The context of its own the running server was started for (Learn's), or 0 for
        the model's own start. Set with the process by every start and every move to
        system RAM (:meth:`_restart_in_system_ram`), and read only while a server runs
        (:meth:`serves`, :meth:`stop_asked`)."""
        self.residency_key = residency_key or RESIDENCY_KEY
        """This server's line in the broker's register.

        Per runtime rather than per module, because two of these may be up at
        once and one key between them would have each declaration overwrite the
        other's -- so the broker would believe there was one server holding
        whatever the last one to start happened to hold. Section 17: "residency
        keys must be runtime-specific rather than one global LLM key."
        """
        self.roles: tuple = tuple(roles)
        """Which roles resolved to this runtime. Every one of them, when they share it."""
        self._role: str = ""
        """Whose configuration to start from. See :meth:`configuration`."""
        self._key: tuple | None = None
        """The identity the registry filed this runtime under."""
        self._placed_for: tuple | None = None
        """Which image-plan boundary *this* server has been reconciled against.

        Per runtime, and that is section 8.3. It used to be one module-level
        value in :mod:`mc_plan`, which was right for as long as there could
        only be one llama-server; with two, whichever started last overwrote
        the other's baseline, so a Creative role on a second card inherited a
        boundary it had never been evaluated against and was re-placed for a
        plan that does not describe its card at all.

        None means "never placed under a plan". Cleared whenever the process
        stops, is replaced, or is demoted, because a baseline describes a
        placement and there is no longer one to describe.
        """
        self._card: int | None = None
        """The physical card the running process was launched against.

        Read from the configuration at launch rather than re-derived later, so
        that a reclaim aimed at this runtime is judged against the card it is
        actually on and not the card its settings currently say -- those can
        differ for exactly as long as it takes a reconfigured role to restart.
        """

    def _said_for(self) -> str:
        """``"[Creative] "`` or ``""``, for the front of this runtime's own lines.

        The placement lines used to say which model, which device and which
        context, and not which *configuration* they came from -- which is
        exactly the fact somebody needs when two servers are up and one of them
        is on the wrong card. A user reading "on Intel(R) Core(TM) Ultra 9" had
        no way to tell whether that was the Creative role they had pointed at a
        5090, or the Spatial one they had pointed at the processor.
        """
        import mc_llm_roles

        return mc_llm_roles.prefix(self._role)

    def adopt(self, role: str, key: tuple) -> None:
        """Record whose configuration this server runs on. Called by the registry."""
        if role:
            self._role, self._key = role, key
        elif self._key is None:
            self._key = key

    def configuration(self) -> Config:
        """The configuration this server is, or would be, started from.

        The bug this exists to close: the registry resolved *which* runtime
        serves a role, and then the runtime asked ``config()`` -- with no role
        -- for what to start. So a Creative role pinned to a 5090 got a server
        of its own, correctly, and that server was launched from the
        installation's settings. Two roles on different cards both came up on
        whatever the installation said, which in a user's log was the processor:
        two llama-servers, two prompt caches, and one wrong placement each.

        The identity is re-checked rather than trusted, because the shared
        runtime is also every non-role mode's server. A role that was mapped
        here and has since been reconfigured no longer belongs to this runtime,
        and starting Prompt Studio from the settings of a Creative role that has
        moved to another card would be this same bug pointing the other way.
        """
        if not self._role:
            return config()
        resolved = config(self._role)
        if self._key is not None and _identity(resolved, resolved.mmproj) != self._key:
            return config()
        if self is runtime:
            # The installation's own server, claimed by a role whose settings
            # happened to equal the installation's at the time. The role is
            # still on those settings and the installation has moved on -- a
            # backbone switch, another card -- and this process belongs to the
            # installation: it is what Load starts and what every mode that is
            # not a role talks to. Starting it from the role's settings here
            # would load the wrong model when Load is pressed, and the role is
            # the one the registry gives a server of its own at its next
            # request (see ``RuntimeRegistry._refile_shared``).
            shared = config()
            if self._key is not None and _identity(shared, shared.mmproj) != self._key:
                return shared
        return resolved

    def _held_host_ram(self) -> int:
        """Host RAM the running process holds, read under the lock already held."""
        if not self._running:
            return 0
        try:
            return max(int(host_ram_demand(self.configuration(), self._placement,
                                           vision=self._projector is not None)), 0)
        except Exception:
            logger.debug("Model Chain: could not size the running server's host RAM",
                         exc_info=True)
            return 0

    def forget_filing(self) -> None:
        """Forget which identity and roles the registry filed this server under.

        Called by the registry, and only for the installation's own server,
        when the installation's identity has moved and the entry that filed
        this runtime under the old one is being dropped. The next ``adopt``
        files it afresh; the roles that resolved to it re-attach on their next
        request, or find they now resolve somewhere else. Nothing about the
        running process changes -- ``client`` compares the settings in force
        with what is up, exactly as it does after any settings change.
        """
        self._role, self._key = "", None
        self.roles = ()

    # -- lifecycle -------------------------------------------------------- #

    waiting: str = ""
    """What a start is waiting for right now, in a sentence; "" when nothing.
    Read by the status lines while :meth:`_wait_out_wangp` waits."""

    def _wait_out_wangp(self, cancel=None, context: int = 0) -> None:
        """Wait while WanGP holds the room a long required context needs.

        :meth:`wangp_waits`, run to its end: what :meth:`client` does for a
        caller that has nobody to tell. Every request of :mod:`mc_llm_sessions`
        has waited already, before it took the card (``_Gpu.acquire``), with
        the sentence on its status line, so this finds the room there unless
        WanGP took it back in the moment between.
        """
        for _sentence in self.wangp_waits(cancel, context):
            pass

    def wangp_waits(self, cancel=None, context: int = 0):
        """Generator: the sentence to show, once a poll, while WanGP holds the room.

        Yields nothing at all when no wait is needed, so a caller can run it
        before every start at no cost.

        The Setup's promise for Qwen4 on WanGP's card: it steps off the card
        while WanGP generates (the WanGP watch stops it, :mod:`mc_wangp`), a
        message sent meanwhile waits, and the model comes back -- from its saved
        prompt cache -- once WanGP is idle. This is the waiting half. Only for a
        start that is needed, only for a context that steps aside
        (:func:`mc_wangp.steps_aside`) on the card WanGP runs on, and only while
        the start is refused for WanGP (a refusal of kind ``"wangp"``: WanGP
        generating, or holding room it gives back at rest); anything else goes
        on to the start, and its refusal if it has one. Once the room is back it
        has to stay for :data:`WANGP_SETTLE_SECONDS`, so a start does not land
        between two tasks of WanGP's queue. Polled every
        :data:`WANGP_POLL_SECONDS`, given up after :data:`WANGP_WAIT_SECONDS`
        (the start then says why), ended at once by ``cancel``. ``context``: a context
        of the request's own (Learn's, :func:`sized`), whose start is the one asked about.
        """
        try:
            configuration = sized(self.configuration(), context)
        except Exception:
            return
        if (not configuration.configured or not required(configuration)
                or not configuration.uses_cuda_compute):
            return
        try:
            import mc_wangp

            if not mc_wangp.steps_aside(configuration) or mc_wangp.room_at_rest(
                    card_of(configuration), configuration) < 0:
                return
        except Exception:
            return
        with self._lock:
            # A server already running from these settings needs no start, and
            # the watch is what moves it off the card.
            if self._running and self._identity == _identity(configuration, self._projector):
                return
        began = time.monotonic()
        waited = False
        settled_since = 0.0
        try:
            while time.monotonic() - began < WANGP_WAIT_SECONDS:
                if _cancelled(cancel):
                    return
                negotiated = negotiate(configuration, already_ours=self.counted_bytes())
                refusal = negotiated.refusal
                if negotiated.fits or refusal is None or refusal.kind != "wangp":
                    if not waited or not negotiated.fits:
                        return
                    # The room came back. It has to stay a moment, because
                    # WanGP's next queued task may be about to load.
                    now = time.monotonic()
                    settled_since = settled_since or now
                    if now - settled_since >= WANGP_SETTLE_SECONDS:
                        return
                else:
                    settled_since = 0.0
                    if not waited:
                        waited = True
                        where = _where(configuration)
                        self.waiting = f"Waiting for WanGP to give back {where}"
                        logger.info("Model Chain: %swaiting for WanGP before starting on "
                                    "%s — %s", self._said_for(), where, refusal)
                yield self.waiting
                time.sleep(WANGP_POLL_SECONDS)
        finally:
            self.waiting = ""

    def client(self, needs_vision: bool = False, reserve: int = 0, cancel=None,
               image_reclaim: bool = True, needs_video: bool = False, context: int = 0):
        """A client for a ready server, started or restarted as placement requires.

        ``context`` is a context this request asks for of its own -- Learn's
        conversation's (:mod:`mc_plus_learn`) -- rather than the model's own: the
        server is started at that many tokens, required, as a start of its own
        (:func:`sized`), so the model's own context is never changed for it and a
        request of the model's own after it starts the model's own server again.
        0, the default, is every other request, exactly as it always was.

        ``reserve`` is VRAM this request promises not to take: room for a
        workload the caller knows is coming. Krea Creative Mode is the caller
        that has one -- it runs the writer and then, a fraction of a second
        later, an image generation on a checkpoint that needs several
        gigabytes. Without the reserve llama.cpp sizes itself to an empty card
        and the checkpoint gets the remainder, which on a 24 GB card is the
        difference between "both fit" and "the image model does not". It is
        room on the *image* card, so a server placed anywhere else -- another
        card, the processor, an Intel GPU -- is not charged it
        (:func:`image_card_reserve`).

        ``image_reclaim`` is whether this request may use the one authority a
        configuration can carry to release image residency for the language
        model -- LLM priority, in :func:`_make_room_for_the_llm`. True for
        every caller that existed before the Neutralize Prompt stage, which
        is to say the old behaviour; false for that stage's request, which is
        defined never to displace the image checkpoint and may nonetheless
        share this server, and this configuration, with a writer that may.
        Everything else about the start is identical, so a server the
        Neutralizer starts is exactly the server the writer would have.

        Leaving the room is very much cheaper than reclaiming it afterwards.
        :meth:`release` can only give VRAM back by stopping the server, so a
        reserve that is right costs nothing and a reserve that is missing costs
        a restart per generation.

        Mirrors ``prompt_master.inference.service.InferenceService.client`` --
        the same validation, the same signature comparison, the same readiness
        wait -- and differs in exactly one way, which is the reason it is not
        simply called: the context size and offload this starts the server with
        come from :func:`negotiate` rather than from the state file, because
        the state file does not know what else is on the card.

        A server that is already up and was started from the settings in force
        is handed back without negotiating anything at all. That early return
        is not an optimisation, it is the fix for the thing that made a
        conversation unusable: negotiation reads free VRAM, a running server is
        *why* free VRAM is low, and re-deciding a placement against that number
        before every message produced a different answer before every message.
        Each different answer stopped the server and started another one --
        losing llama.cpp's prompt cache, so the whole conversation was
        processed again from the first token -- and each one was placed in the
        gap left by the model it had just evicted, which is how a card holding
        thirty layers came to be running two of them. What a warm turn costs
        now is a tuple comparison and one read of the model's header.

        The check is against the *settings*, not the placement: change the
        model, the device or the context and the server is replaced, as it has
        to be. A placement that merely came out differently is only acted on
        when it is a real improvement -- see :func:`_worth_restarting` -- and
        never when it is worse, because a running server holds its VRAM either
        way and giving it a smaller share of the card helps nobody.

        ``needs_vision`` is a *requirement*, not a description. True means this
        request cannot be served without the projector; False means it does not
        care, which is not the same as "start without one". So the flag can only
        ever move capability upward -- OFF to TEXT_ONLY to VISION_LOADED -- and
        the server that comes back for a text turn after a picture is the same
        process, with the same prompt cache. See :meth:`_wanted_projector` for
        the rule and :meth:`_prepare_vision` for where a missing projector is
        put back before any of this is reached.

        ``needs_video`` is a requirement too, and one more: a video is read by
        the projector, so it asks for vision, and by ffmpeg beside llama-server
        (:mod:`mc_llm_ffmpeg`), so a request carrying one is refused in a
        sentence while there is no ffmpeg, and a warm server started before
        ffmpeg was installed is started again with it, once (:meth:`_lacks_video`).
        """
        if not image_reclaim:
            # Defined never to displace the image model, whoever's turn it is.
            with _seen_as("beside"):
                return self._serve(needs_vision, reserve, cancel, image_reclaim, needs_video,
                                   context)
        return self._serve(needs_vision, reserve, cancel, image_reclaim, needs_video, context)

    def _serve(self, needs_vision: bool, reserve: int, cancel, image_reclaim: bool,
               needs_video: bool, context: int):
        """:meth:`client`, on the view of the card it chose."""
        if needs_video:
            needs_vision = True
            _require_ffmpeg()
        # Before the lock, and that is the whole reason it is a separate step.
        # Resolving a projector can mean a gigabyte over somebody's connection,
        # and section 13 is explicit that a slow transfer must not hold the
        # process lock of a server that is answering other requests perfectly
        # well meanwhile. Nothing is stopped here either, so a repair that
        # cannot be completed leaves a running text server running (24.1).
        if needs_vision:
            self._prepare_vision(cancel)
        # Before the lock as well: a required context that WanGP's generation
        # leaves no room for waits here for WanGP to finish, and a wait of
        # minutes must not hold the lock every other question about this server
        # takes. See :meth:`_wait_out_wangp`.
        self._wait_out_wangp(cancel, context)

        with self._lock:
            configuration = sized(self.configuration(), context)
            if not configuration.configured:
                raise NotConfigured(
                    "No local model is configured yet. Choose a GGUF and a llama.cpp runtime "
                    "in LLM Studio’s Setup mode."
                )
            # Capability, not request: what this server should be running with
            # once this request has been served. A picture asks for the
            # compatible projector; anything else asks for whatever is already
            # loaded, which is how vision stops being a mode that every turn
            # switches back off.
            projector = self._wanted_projector(configuration, needs_vision)
            vision = projector is not None
            for label, path in (("llama-server", configuration.runtime),
                                ("model", configuration.model),
                                ("vision projector", projector)):
                if path is not None and not Path(path).is_file():
                    raise RuntimeError(f"Configured {label} is missing: {path}")
            if needs_vision and projector is None:
                raise RuntimeError(mc_llm_vision.NO_PROJECTOR)
            # Room for an image generation is room on the image card, and a
            # server anywhere else takes none of it -- see image_card_reserve.
            reserve = image_card_reserve(configuration, reserve)
            beside = beside_image(configuration)
            if beside:
                # The room pictures need is out of what may be spent already.
                reserve = 0

            # Which mechanism this request can use, before anything is measured
            # and before anything is stopped. A forced accelerator that is
            # simply not installed refuses here, in a sentence, rather than
            # after a twenty-second model load -- and an automatic one has
            # already stepped down to whatever it can prove is available.
            chosen = accelerator_choice(configuration, vision)
            if chosen.refused:
                raise RuntimeError(chosen.refusal)

            # On the card this placement is for. Bytes a server holds on
            # another card come back on that card, and added to this one's
            # reading they are room that is not here.
            here = card_of(configuration)
            ours = (self.resident_bytes(card=here) if here is not None
                    else self.resident_bytes())
            counted = self._counted(ours)
            if configuration.uses_sycl_compute:
                # Unified memory: what this server holds is host RAM that a
                # re-placement gives back before the next start, exactly as a
                # CUDA server's VRAM is "free" to the negotiation that replaces
                # it. Without this a restart -- the projector arriving, a
                # setting change -- would be admitted against a budget the
                # running server itself had emptied.
                ours = counted = self._held_host_ram()
            # An Intel GPU server has nothing to grow into: every layer is on
            # the device already, and the question "could the card now hold
            # more" is about a card it is not on.
            self._why_outgrown = ""
            grown = (configuration.uses_cuda_compute
                     and self._outgrown(configuration, ours, vision))
            for_video = self._lacks_video(configuration, needs_video)
            if for_video:
                logger.info("Model Chain: %sthis request carries a video; restarting the warm "
                            "server so it can read one with ffmpeg", self._said_for())
            if (self._running and self._identity == _identity(configuration, projector)
                    and self._accelerator == chosen.identity and not grown
                    and not for_video):
                if self._projector is not None and not needs_vision:
                    logger.debug("Model Chain: %sreusing the vision-loaded server for a "
                                 "text-only request", self._said_for())
                self._touch(configuration, ours)
                return self._client(configuration)

            if self._running and vision and self._projector is None:
                logger.info("Model Chain: %svision is required by this request; restarting the "
                            "warm server with %s", self._said_for(), Path(projector).name)

            # Before anything is measured, and only on a path that is really
            # going to start a server. The image allocator keeps the blocks it
            # has finished with, which is free memory to this process and to no
            # other -- so it is handed back to the driver first, and the
            # placement below is decided against what llama.cpp will actually
            # be able to allocate.
            #
            # Only when this server can actually consume those blocks, which
            # means the same physical card (section 13). A 5090 llama-server
            # cannot be handed a cached 3090 block, so emptying the image
            # allocator for it gives up useful image state -- every one of
            # those blocks has to be re-obtained from the driver on the next
            # pass -- and frees nothing at all where the model is going.
            recovered = self._release_the_image_cache_if_it_helps(configuration)
            if recovered:
                logger.info("Model Chain: returned %.1f GB of cached VRAM to the driver before "
                            "placing the LLM", recovered / _GB)

            # ``counted`` from here on rather than ``ours``: each of these adds
            # it to a free reading, and the reading holds what it saw of this
            # server and nothing it did not (see :meth:`_counted`).
            plan = accelerator_plan(configuration, already_ours=counted,
                                    needs_vision=vision, extra_reserve=reserve,
                                    chosen=chosen)
            if plan.refused:
                raise RuntimeError(plan.refusal)

            # A warm speech guest on this card leaves first when the placement
            # the user configured does not fit beside it: it is the lowest-
            # ranking thing on any card (mc_turns, rule 6). Before the
            # negotiation, for the reason given below.
            _make_room_from_a_warm_guest(configuration, counted, vision, reserve)

            # The one place image residency can be released for the language
            # model, and only because somebody set LLM priority: on the card it
            # is being placed on, for the deficit and no more. Before the
            # negotiation rather than inside it, because :func:`negotiate`
            # promises to move nothing and is relied on for that by the
            # estimator -- what it does here is find more free VRAM than it
            # would have found a moment ago, and place against that.
            turn = image_yields(configuration)
            if not turn and not beside:
                _make_room_for_the_llm(configuration, counted, vision, reserve,
                                       allowed=image_reclaim)

            negotiated = negotiate(configuration, already_ours=counted, vision=vision,
                                   extra_reserve=reserve,
                                   expert_floor=_starting_expert_floor(configuration),
                                   draft=_decodes_with_a_draft(plan))
            placement = negotiated.placement
            launched = _plan_for(plan, negotiated)
            signature = _signature_of(configuration, projector, placement, launched)

            if self._running and signature == self._signature and not for_video:
                self._identity = _identity(configuration, projector)
                self._accelerator = plan.identity
                self._touch(configuration, ours)
                return self._client(configuration)

            # A required context that will not fit is refused here, with the
            # running server still running: the sentence says why and offers
            # the longest context that would fit, once. Nothing is stopped for
            # a start that is not going to be made.
            refusal = negotiated.refusal or ram_refusal(
                configuration, negotiated, held=self._held_host_ram(), already_ours=counted)
            if refusal is not None:
                logger.info("Model Chain: %snot started — %s", self._said_for(), refusal)
                raise refusal
            # Full speed's own length, priced now against the room this
            # negotiation saw: after the stop the card's reading is the new
            # server's, and the question would be answered against itself.
            fastest = _full_speed_for_log(configuration, negotiated, counted, vision, reserve)

            # An upgrade of a server that is working -- the same settings, the
            # card found roomier -- may go back to that server's placement if
            # the larger one will not start. Nothing else may: a setting change,
            # a projector arriving or a server giving back what the plan wants
            # are each a reason the old placement is no longer the answer.
            upgrading = (self._working if self._running and grown
                         and self._why_outgrown == OUTGROWN_ROOM
                         and self._identity == _identity(configuration, projector)
                         and self._accelerator == chosen.identity else None)
            upgrading_from = self._identity
            # The room the upgrade is proposed in, the reading just before the
            # stop, and the card both are of: what a failed upgrade is
            # remembered against, and what a retry asks the reading to have
            # given back (see :func:`_unreturned`).
            room = (_spendable(counted, here, configuration=configuration)
                    if upgrading is not None else 0)
            before_stop = (mc_broker.device_free_vram_bytes(here)
                           if configuration.uses_cuda_compute and counted > 0 else 0)
            self._stop_locked("making way for a new placement")
            # Only now, with this server stopped and a new one about to start:
            # a build of ours from an older release is replaced by the pinned
            # one first, in its own directory, so every role recording that
            # path starts the new build. See :func:`_bring_up_to_date`.
            _bring_up_to_date(configuration, self._said_for())

            # The card said it had room and the driver disagreed. That is not a
            # hypothetical: a 24 GB card with 22.8 GB free refuses a single
            # 17.8 GB allocation, because what a driver can give out in one
            # piece is not the same number as what it has left -- and Windows
            # is stricter about it than the arithmetic here can model. Nothing
            # this module knows can predict it, so it is *learned*, once, by
            # asking for less and trying again. Two extra attempts, each with
            # more headroom than the last, and every one of them says so.
            #
            # Every negotiation from here on is made with this server stopped,
            # so it counts only what the card's reading has not given back yet
            # (:func:`_unreturned`) -- which on a reading that has caught up is
            # nothing at all. Counting the stopped server again is what made
            # each retry's headroom come out of bytes that were already free.
            penalty = 0
            expert_floor = _starting_expert_floor(configuration)
            dropped_accelerator = False
            blamed = None
            going_back = False
            for attempt in range(START_ATTEMPTS):
                if (penalty or expert_floor) and not going_back:
                    negotiated = negotiate(configuration,
                                           already_ours=_unreturned(counted, before_stop, here),
                                           extra_reserve=reserve + penalty,
                                           vision=vision, expert_floor=expert_floor,
                                           draft=_decodes_with_a_draft(plan))
                    placement = negotiated.placement
                    launched = _plan_for(plan, negotiated)
                    signature = _signature_of(configuration, projector, placement, launched)
                returning, going_back = going_back, False
                _refuse_uma_shortfall(configuration, negotiated)
                if negotiated.refusal is not None:
                    raise negotiated.refusal
                if turn or beside:
                    # With the old server gone and before the new one measures the card.
                    cleared = _clear_the_image_card(configuration, negotiated, vision,
                                                    reserve + penalty, beside)
                    if turn and cleared > 0 and not returning:
                        # The card as it is now, not as it was reckoned to be with the image
                        # model gone: placed on the reckoning, a server came up with a few
                        # blocks' experts in system RAM and the next message stopped it.
                        larger = negotiate(configuration,
                                           already_ours=_unreturned(counted, before_stop, here),
                                           extra_reserve=reserve + penalty, vision=vision,
                                           expert_floor=expert_floor,
                                           draft=_decodes_with_a_draft(plan))
                        if larger.refusal is None and _covers(larger.placement, placement,
                                                              _blocks_of(configuration)):
                            negotiated, placement = larger, larger.placement
                            launched = _plan_for(plan, negotiated)
                            signature = _signature_of(configuration, projector, placement,
                                                      launched)
                try:
                    process, observed, offload, seen = self._launch(configuration, placement,
                                                                    projector, launched)
                    break
                except _StartFailed as failure:
                    # An option llama.cpp will not take is this extension's
                    # mistake, not the model's, and the model must not be what
                    # pays for it. Without this the start died at argument
                    # parsing, the switch that asked for it rolled back, and
                    # what the user read was "this backbone was downloaded but
                    # would not start" about a backbone that was perfectly fine.
                    if failure.bad_argument == PARALLEL_FLAG and placement.slots > 1:
                        # The caches, not the accelerator. A build that will not
                        # take --parallel beside a draft model is refusing the
                        # optimisation, and the accelerator is the setting: it
                        # was chosen, and it pays back on every token rather
                        # than once per prompt.
                        note_rejected_value(PARALLEL_FLAG, str(placement.slots),
                                            _with_runtime(configuration, plan.runtime))
                        logger.warning("Model Chain: %s. The accelerator was kept and the "
                                       "warm prompt caches were given up instead.", failure)
                        negotiated = negotiate(configuration,
                                               already_ours=_unreturned(counted, before_stop,
                                                                        here),
                                               extra_reserve=reserve + penalty,
                                               vision=vision, expert_floor=expert_floor,
                                               draft=_decodes_with_a_draft(plan))
                        placement = negotiated.placement
                        launched = _plan_for(plan, negotiated)
                        signature = _signature_of(configuration, projector, placement, launched)
                        continue
                    if failure.bad_argument and launched.flags and not dropped_accelerator:
                        dropped_accelerator = True
                        if launched.draft_model is not None:
                            blamed = _draft_stamp(configuration, launched.draft_model)
                            _drafts_refused.add(blamed)
                        if failure.bad_value:
                            note_rejected_value(failure.bad_argument, failure.bad_value,
                                                _with_runtime(configuration, plan.runtime))
                        logger.warning("Model Chain: %s. It has been left off and the "
                                       "start tried again.", failure)
                        plan = _without_accelerator(plan, str(failure))
                        negotiated = negotiate(configuration,
                                               already_ours=_unreturned(counted, before_stop,
                                                                        here),
                                               extra_reserve=reserve + penalty,
                                               vision=vision,
                                               expert_floor=expert_floor,
                                               draft=_decodes_with_a_draft(plan))
                        placement = negotiated.placement
                        launched = _plan_for(plan, negotiated)
                        signature = _signature_of(configuration, projector, placement, launched)
                        continue
                    if _control_vector_set_aside(failure):
                        # A vector llama-server would not load: the model is not
                        # to pay for it either. Started again without it, once.
                        continue
                    if (launched.draft_model is not None and not failure.out_of_memory
                            and not dropped_accelerator):
                        # The draft model is an extra and the model must not pay for
                        # it: whatever stopped this start, the next is without it.
                        # A start that fails again fails with its own reason.
                        dropped_accelerator = True
                        blamed = _draft_stamp(configuration, launched.draft_model)
                        _drafts_refused.add(blamed)
                        logger.warning("Model Chain: %s. The draft model has been left off "
                                       "and the start tried again.", failure)
                        plan = _without_accelerator(plan, str(failure))
                        negotiated = negotiate(configuration,
                                               already_ours=_unreturned(counted, before_stop,
                                                                        here),
                                               extra_reserve=reserve + penalty,
                                               vision=vision, expert_floor=expert_floor,
                                               draft=False)
                        placement = negotiated.placement
                        launched = _plan_for(plan, negotiated)
                        signature = _signature_of(configuration, projector, placement, launched)
                        continue
                    if not failure.out_of_memory or attempt == START_ATTEMPTS - 1:
                        # Without the draft it failed as well, so it was not the draft.
                        _drafts_refused.discard(blamed)
                        raise RuntimeError(str(failure)) from None
                    if upgrading is not None:
                        # An upgrade that will not start goes back to the
                        # placement it was upgrading, which was running a moment
                        # ago -- rather than down the ladder below it, and
                        # rather than leaving the request with no server, which
                        # is what the user's 3090 did on every second message.
                        # And it is remembered, so the next request does not
                        # stop that server to try it again (rule 16).
                        self._refuse_upgrade(configuration, upgrading_from, placement, room,
                                             failure)
                        negotiated, launched, signature = (upgrading.negotiated,
                                                           upgrading.plan,
                                                           upgrading.signature)
                        placement = negotiated.placement
                        upgrading, going_back = None, True
                        continue
                    # At least as much more room as the card was measured short,
                    # when llama.cpp's own projection measured it.
                    penalty += max(RETRY_HEADROOM, failure.deficit)
                    expert_floor = _next_expert_floor(placement)
                    # And hand the allocator's blocks back again. They were
                    # released before the first attempt, but a failed start
                    # takes seconds and the image side is free to re-cache in
                    # them -- which for the ``invalid device`` failure is the
                    # whole difference, because what that start could not find
                    # room for was a CUDA context of a few hundred megabytes,
                    # not the model.
                    reclaimed = self._release_the_image_cache_if_it_helps(configuration)
                    logger.warning("Model Chain: %s. Trying again with %.1f GB more headroom%s%s",
                                   failure, penalty / _GB,
                                   f" and the experts of at least {expert_floor} layers in "
                                   "system RAM" if expert_floor > 0 else "",
                                   f", having returned {reclaimed / _GB:.1f} GB of cached VRAM "
                                   "to the driver" if reclaimed else "")

            self._process, self._signature, self._placement = process, signature, placement
            self._asked = int(getattr(configuration, "asked_context", 0) or 0)
            self._working = _Working(negotiated, launched, signature)
            if _once(configuration):
                # Spent: the next start asks for the required context again.
                mc_llm_model_settings.clear_once(configuration.model)
            self._identity = _identity(configuration, projector)
            # The card this process is actually on, fixed at launch. Read later
            # from the configuration it would move with a setting change, and a
            # reclaim aimed at a running server has to be judged against where
            # the server is rather than where it is next going to be.
            self._card = card_of(configuration)
            self._projector = Path(projector) if projector is not None else None
            self._accelerator = plan.identity
            if self._projector is not None:
                # Section 25's transition line. Said once per capability change
                # and never per request, because what somebody debugging a slow
                # first token needs to know is which starts loaded a projector
                # -- not that every turn since has correctly reused it.
                logger.info("Model Chain: %sllama-server is now vision-loaded — %s",
                            self._said_for(), self._projector.name)
            self._record(configuration, negotiated, observed, offload, launched, seen)
            _say_speed(self._said_for(), configuration, negotiated, fastest)
            refused = self._refused
            if refused is not None and (refused.identity != self._identity or _covers(
                    placement, refused.placement, refused.total_layers)):
                # Other settings, or the very placement it was waiting for has
                # now started: either way it is no longer anything to wait for.
                self._refused = None
            # Which plan this placement answers. Everything after this point
            # compares against it rather than against free VRAM, so the server
            # survives every phase of the generation it was started for -- and
            # it is recorded on *this runtime*, so a second server on a second
            # card cannot inherit or overwrite the boundary (section 8.3).
            self._note_placement()
            self._placed_for_a_turn = turn
            _say_up()
            # After the declaration, never before it: the watch reads the card
            # and subtracts what is ours, and a server it has not been told
            # about yet would be counted as WanGP growing.
            _watch_for_wangp()
            prepared = self._client(configuration)
            _prime_prompt_cache(prepared)
            return prepared

    _placed_for_a_turn = False
    """Whether this server was placed with the image card to itself (:func:`image_yields`)."""

    def _refuse_upgrade(self, configuration: Config, identity: tuple | None,
                        placement: mc_llm_context.Placement, room: int,
                        failure: "_StartFailed") -> None:
        """Remember an upgrade that would not start, and say what happens instead.

        Waiting for the room llama.cpp said was missing, on top of the room the
        upgrade was proposed in -- :data:`RETRY_HEADROOM` where nothing measured
        it -- so the next request does not stop the working server to find out
        again. See :class:`_RefusedUpgrade` and :meth:`_outgrown`.
        """
        short = failure.deficit if failure.deficit > 0 else RETRY_HEADROOM
        total = 0
        try:
            described = mc_gguf.describe(configuration.model)
            total = int(described.block_count) if described is not None else 0
        except Exception:
            total = 0
        self._refused = _RefusedUpgrade(identity=identity, placement=placement,
                                        room=max(int(room), 0) + short, total_layers=total)
        logger.warning("Model Chain: %s%s. The placement that was running is started again, "
                       "and the larger one (%s) is not tried again until the card has %.1f GB "
                       "more room", self._said_for(), failure, placement.describe(total),
                       short / _GB)

    def _release_the_image_cache_if_it_helps(self, configuration: Config) -> int:
        """Empty Forge's allocator cache, but only for a start that can use it.

        Section 13, and the whole of the rule is "same physical card". The
        blocks the image allocator is sitting on belong to one GPU's driver:
        a llama-server being placed on that GPU can have them once they are
        handed back, and a llama-server anywhere else -- another card, or the
        processor -- cannot. Emptying it anyway costs the image side every
        cached block it had ready and buys the language model nothing.

        An unresolvable relation keeps the old behaviour, because the release
        is harmless when it turns out to be the same card and the reported
        figure is the image card's either way. What must never happen is
        reporting image-card bytes as though they had been freed on another
        target GPU, which is why the release is skipped rather than reported
        for a card known to be different.
        """
        try:
            if not configuration.uses_cuda_compute:
                logger.debug("Model Chain: this placement is not on a CUDA card; the image "
                             "allocator's cached VRAM was left where it is")
                return 0
            card = card_of(configuration)
            if card is not None and not shares_the_image_card(card, configuration):
                logger.info("Model Chain: llama-server is being placed on GPU %d and the image "
                            "allocator's cache is on %s — it was left alone, because a block "
                            "cached on one card cannot be handed to a process on another",
                            card, mc_broker.image_execution_domain().describe())
                return 0
        except Exception:
            logger.debug("Model Chain: could not compare the placement card with the image "
                         "card", exc_info=True)
        return mc_broker.release_cached_vram()

    def _admit_host_ram(self, configuration: Config,
                        placement: mc_llm_context.Placement | None = None) -> None:
        """Make host RAM safe for a materially RAM-backed placement (section 10.8).

        Never a refusal. llama.cpp will make an honest attempt whatever this
        finds, it is the user's machine, and the existing behaviour has always
        been to warn -- so what this adds is the step *before* the warning:
        when the demand does not fit above the host floor, explicitly managed
        warm image cache is asked to give ground first, because a checkpoint
        kept warm to shorten a future switch is exactly the thing that should
        yield to memory an active workload needs to run at all (invariant I-6).

        Nothing happens at all when it already fits, which is the common case
        and the one worth protecting: two RAM-backed servers and a warm Stage 2
        checkpoint that all fit above the reserve should all stay put
        (invariant I-5).
        """
        wanted = host_ram_demand(configuration, placement)
        # Weights another server already has mapped are memory that is already
        # spent. Mapping the same GGUF a second time allocates nothing -- the
        # pages are one set, shared -- so asking the machine to find room for
        # them again asks for memory it already has and is told no, and the
        # thing that then "gives ground" is the very server whose mapping made
        # the answer nothing. That is a sibling ended to make room for itself.
        #
        # The image side reached this conclusion first and states it in as many
        # words (see mc_memory.make_host_ram_room): "the weights that are in
        # system RAM are a stake, not a demand". Same rule, other family.
        # Not for an Intel placement, which reads the file into buffers of its
        # own (no_mapping_flags): another server's mapping of it saves that start
        # nothing.
        shared = 0 if getattr(placement, "uma", False) else registry.mapped_host_ram_bytes(
            getattr(configuration, "model", None), excluding=self)
        adding = max(wanted - shared, 0)

        if adding <= 0:
            if shared > 0:
                logger.info(
                    "Model Chain: %sthis model is already in system RAM for another "
                    "server — %.1f GB of it, mapped once and shared — so starting this "
                    "one asks the machine for nothing and nothing was moved to make room",
                    self._said_for(), shared / _GB)
            return
        if mc_broker.host_ram_fits(adding):
            return
        admission = mc_broker.admit_host_ram(
            adding, reason=f"{_backbone_label(configuration)} in system RAM")
        if admission.fits:
            if admission.moved_anything:
                logger.info("Model Chain: %s%s before starting llama-server",
                            self._said_for(), admission.describe())
            return
        logger.warning(
            "Model Chain: %sthis placement needs about %.1f GB of system RAM%s and only "
            "%.1f GB is available above the %.1f GB reserve%s. llama.cpp will still try, "
            "and reads through the page cache, so expect a slow load and slow replies "
            "until something on this machine gives that memory back.",
            self._said_for(), adding / _GB,
            f" beyond the {shared / _GB:.1f} GB already mapped for another server"
            if shared > 0 else "",
            admission.available / _GB, admission.reserve / _GB,
            f" (after {admission.describe()})" if admission.moved_anything else "")

    def _prepare_vision(self, cancel=None) -> None:
        """Make sure a compatible projector exists on disk. Outside the lock.

        The one place invariant I-4 is met -- "the backend must ensure the
        correct projector is available and loaded before sending image content"
        -- and the one place section 11's repair happens. What it can change is
        the *state file*: a managed bundle whose projector was missing has it
        downloaded and recorded here, so the ``configuration`` read a few lines
        later inside the lock already names it.

        A configuration that cannot be read at all is left to the locked path,
        which has the sentence for it. A selection that has no projector to
        find is left alone too: refusing here would mean this function decided
        what a text-only backbone does with a picture, and that answer belongs
        beside the one about a missing runtime.
        """
        try:
            configuration = self.configuration()
        except Exception:
            logger.debug("Model Chain: could not read the configuration before resolving a "
                         "vision projector", exc_info=True)
            return
        if not configuration.configured:
            return
        # The repair's own progress goes to the console rather than nowhere.
        # A projector is over a gigabyte, and a request that appears to have
        # hung for two minutes is the one thing a silent download guarantees.
        mc_llm_vision.ensure_projector(
            configuration, role=self._role, cancel=cancel,
            say=lambda text: logger.info("Model Chain: %s%s", self._said_for(), text))

    def _wanted_projector(self, configuration: Config, needs_vision: bool):
        """Which projector the server should be running with after this request.

        The asymmetry in section 6's table, as one function. A request that
        carries an image requires vision and names the compatible projector; a
        request that does not require vision requires *nothing about* vision,
        and so it inherits whatever the running process already has.

        That inheritance is the fix. The old rule read the request's own
        ``needs_vision`` as a complete description of the server that should be
        running, so a text turn after an image turn asked for a server with no
        projector, did not get one, and stopped a perfectly good process to
        build it -- which the next picture then paid to undo. Two restarts, a
        lost prompt cache each time, and a conversation that alternated between
        fast and thirteen seconds of prompt evaluation for no gain at all:
        vision capability is a superset of text capability, and a superset
        satisfies the subset.

        The projector is inherited only while it is still *this* configuration's
        compatible one and still on disk. A model change makes the running
        projector the wrong projector, and a file that has been deleted
        underneath a live server cannot be passed to the next start; both fall
        back to a text-only identity, which the lines below then treat as the
        ordinary replacement it is rather than as a downgrade this request asked
        for.

        And a start with nothing to inherit takes the projector anyway, by
        default (:data:`mc_llm_vision.PROJECTOR_ALWAYS`): an unused projector
        costs no tokens per second -- llama.cpp runs it only over image chunks
        -- and a picture attached to a warm text server used to cost a whole
        model load and the prompt cache. Only a projector that is on disk: a
        managed bundle whose projector has not been fetched yet is not
        downloaded for a text turn, and stays the lazy repair the first picture
        makes. The old rule is a setting, for a card with no gigabyte to spare.
        """
        if needs_vision:
            return configuration.mmproj
        known = configuration.mmproj
        loaded = self._projector if self._running else None
        if loaded is not None:
            if known is not None and Path(known) == Path(loaded) and Path(loaded).is_file():
                return loaded
            if known is None:
                return None
        if known is not None and mc_llm_vision.loaded_from_the_start():
            try:
                if Path(known).is_file():
                    return Path(known)
            except OSError:
                return None
        return None

    def vision_loaded(self) -> bool:
        """Whether the process that is up was started with a projector.

        Not ``configuration.sees``, which answers the different and equally
        real question of whether a compatible projector is *known*. Section 4's
        three states are OFF, TEXT_ONLY and VISION_LOADED, and this is the only
        thing that can tell the second from the third.
        """
        with self._lock:
            return self._running and self._projector is not None

    def loaded_projector(self) -> Path | None:
        """The projector the running process holds, or ``None``."""
        with self._lock:
            return self._projector if self._running else None

    def _launch(self, configuration: Config, placement: mc_llm_context.Placement,
                projector=None, plan: mc_llm_accel.Plan | None = None, *,
                moving: bool = False):
        """One llama-server, started and waited for. Returns it, its VRAM, its report and
        what the card's free reading saw of it (``Report.seen_bytes``).

        Raises :class:`_StartFailed` carrying llama.cpp's own reason rather
        than "llama-server exited before becoming ready", which is true of
        every failed start and useful for none of them. A process it started is
        stopped before any failure leaves it, so nothing is left running that no
        handle reaches (§21.2).

        ``moving`` is a server moved into system RAM because the image side took
        the card (:meth:`_restart_in_system_ram`): the same start, without the
        line that says the card is idle for want of room, which is advice for a
        placement nothing was free for and not for one the image side asked for.
        """
        from prompt_master.inference.device_detection import CPU_DEVICE, NO_OFFLOAD
        from prompt_master.inference.service import CPU_READY_TIMEOUT, GPU_READY_TIMEOUT

        # This card's, not the image side's: it is both what the start line
        # reports and what the residency is measured against afterwards, and a
        # reading of another card makes the second of those a subtraction of two
        # unrelated numbers.
        # Only a CUDA placement has a card to read. A processor or Intel GPU
        # placement measured against the image card's free VRAM produced a
        # "5.8 GB VRAM" ready line for a server holding none, from a user's
        # log, taken while the image model happened to be loading.
        before = (mc_broker.device_free_vram_bytes(card_of(configuration))
                  if configuration.uses_cuda_compute else 0)
        described = mc_gguf.describe(configuration.model)
        layers = _layers_argument(placement, described)
        expected = _expected_weights(described, placement)
        # Which program is started. The plan carries its own executable only
        # if it ever grows one; today this is the configured runtime, and the
        # line exists so that a plan which does grow one cannot be launched
        # against the wrong binary by omission.
        executable = plan.runtime if plan is not None and plan.runtime is not None \
            else configuration.runtime
        paths = mc_llm_paths.app_paths()
        paths.logs.mkdir(parents=True, exist_ok=True)
        log_path = paths.logs / "llama-server.log"
        # Where this start's log begins. The file is appended to across runs,
        # and what is read back afterwards has to be this run's.
        written_before = log_path.stat().st_size if log_path.exists() else 0

        logger.info(
            "Model Chain: %sstarting llama-server — %s on %s, %s, %s token context, "
            "%s%s",
            self._said_for(),
            configuration.quantization or Path(configuration.model).stem,
            _device_label(configuration),
            placement.describe(),
            f"{placement.context:,}",
            _room_clause(configuration, before),
            "" if plan is None or plan.accelerator == mc_llm_accel.ACCEL_NONE
            else f", {mc_llm_accel.short_label(plan.accelerator)}",
        )
        if configuration.uses_sycl_compute and _runtime_enumerates_a_device(executable) is False:
            # Never a silent start on the processor (design intent section
            # 8.4). The launcher drops a device selection a build cannot
            # enumerate and starts on the processor, which is the right
            # recovery for a CUDA token recorded beside a CPU-only build and
            # the wrong one for an Intel target somebody chose by name.
            import mc_llm_sycl

            raise _StartFailed(mc_llm_sycl.NO_DEVICE)
        # Said every time, and said in full. llama-server's own log is where the
        # answer lives when a placement and a reply speed disagree, and a log
        # nobody can find is a log nobody reads. It is one line per start, and
        # starts are rare.
        logger.info("Model Chain: llama-server log — llama-server.log in the logs folder of "
                    "the LLM data directory")
        if configuration.uses_sycl_compute:
            # Before the wait rather than after it. See
            # ``mc_llm_sycl.FIRST_START_SLOW``: the minutes this can take are
            # llama.cpp compiling kernels, they are not this extension's to
            # shorten, and a user watching a progress bar at nothing has no
            # other way to tell a compile from a hang.
            import mc_llm_sycl

            logger.info("Model Chain: %s%s", self._said_for(), mc_llm_sycl.FIRST_START_SLOW)
        # Asked for only when this build advertises the flag. A runtime too old
        # for --parallel is not a reason to refuse to start; it is a reason to
        # run the one cache it has always run, and to say so once rather than
        # to fail a start on an argument it will not parse.
        asked = _slots_for(configuration, placement)
        if asked != placement.slots:
            # A pool needs its two slots; a build that will not give them runs
            # one cache of the conversation's context, as before the pool.
            placement = placement.with_unified_extra(0).with_slots(asked)
        if not moving:
            _warn_about_an_idle_card(configuration, layers)
        # Ahead of the warning, and it is the same subject seen from a step
        # earlier: the warning says the machine is short of RAM for this model,
        # and this is the chance to stop being short of it by dropping warm
        # image cache nobody is executing against (section 10.8). When it
        # already fits, neither says anything and nothing moves.
        self._admit_host_ram(configuration, placement)
        _warn_about_system_ram(configuration, placement)
        self._log = (log_path, written_before)

        process = self._new_process()
        # Unified memory reads the weights at system-RAM speed, so an Intel GPU
        # start is given the processor's patience rather than a card's.
        from_system_ram = (configuration.device.casefold() == CPU_DEVICE
                           or layers == NO_OFFLOAD or configuration.uses_sycl_compute)
        # The accelerator's flags go on last, so a build that spells
        # ``--flash-attn`` as a switch does not get it twice: the ordinary set
        # adds it for a resident placement, and an accelerator's flags are
        # filtered against what it already carries. See ``_launch_flags``.
        flags = _launch_flags(configuration, placement, plan)
        _arm_flags(flags)
        self._video_dir = _video_dir_in(flags)
        _let_go_of_backups(getattr(self, "_saved_caches", None))
        self._saved_caches = None
        # The card, by the name both enumerations agree on. See
        # ``with_pinned_card``: the index recorded at setup is nvidia-smi's and
        # the variable it is written into is read in CUDA's order.
        _arm_visibility(getattr(configuration, "gpu_uuid", ""))
        _arm_backend(configuration.backend)
        kept = _kept_for_others(configuration, before)
        began = time.monotonic()
        guard = None
        try:
            process.start(executable, configuration.model, projector,
                          configuration.gpu_index, configuration.device,
                          _context_argument(placement),
                          log_path, gpu_layers=layers, slots=asked,
                          **_profile_arguments(configuration, placement))
            guard = _guard_the_projection(configuration, placement, projector, process,
                                          log_path, written_before, kept, described)
            process.wait_ready(CPU_READY_TIMEOUT if from_system_ram else GPU_READY_TIMEOUT)
        except Exception as exc:
            process.stop()
            if guard is not None:
                guard.stop()
                if guard.tripped:
                    raise _StartFailed(guard.tripped, True, deficit=guard.deficit) from exc
            said = read_failure(_text_since(log_path, written_before))
            raise _StartFailed(said.text or str(exc), said.out_of_memory,
                               said.bad_argument, said.bad_value) from exc
        if guard is not None:
            guard.stop()
            if guard.tripped:
                # Ended after it answered ready: only a guard kept from the
                # processor for the whole load reads that late, and the start
                # is as short as it was a second in.
                process.stop()
                raise _StartFailed(guard.tripped, True, deficit=guard.deficit)
        try:
            self._saved_caches = _saved_caches_for(process, flags, executable, configuration,
                                                   placement, projector)

            _report_start_time(configuration, time.monotonic() - began, self._said_for())
            observed = self._observed_residency(before, placement, card_of(configuration),
                                                expected)
            _check_slots(log_path, written_before, placement)
            offload = _await_offload(log_path, written_before)
            recorded = _reconciled_residency(observed, expected, offload, placement)
        except BaseException:
            # A server that answered ready and then could not be read is still a
            # server: stopped here, it is not left holding the card with nothing
            # that can reach it.
            process.stop()
            raise
        # What the reading saw, kept beside what is recorded when the report
        # stood in for it: the reading is what every later "free, plus ours"
        # is added to, and it does not hold what it never saw.
        seen = max(observed, 0) if before > 0 and recorded > observed else -1
        return process, recorded, offload, seen

    # -- how long that took ----------------------------------------------- #

    @staticmethod
    def _observed_residency(before: int, placement: mc_llm_context.Placement,
                            card: int | None, expected: int = 0) -> int:
        """How much VRAM the server that just started actually took, on ``card``.

        ``expected`` is what the estimator says the placement sends to the
        card, and it decides what counts as a reading worth waiting on: see
        :data:`RESIDENCY_PLAUSIBLE_FRACTION`. Zero switches that off and leaves
        only the zero-reading retry this always had.

        ``card`` has no default, deliberately: the default *was* the bug. The
        measurement is a difference of
        two free-VRAM readings, and a difference is only meaningful when both
        readings are of the same card -- which they were not: ``before`` came
        from the card the server is being placed on and ``after`` came from
        whichever card the image side is using, because it was read with no
        argument at all.

        On one card that subtracts a number from itself an instant later and is
        very nearly right. On two it subtracts one card from another and is
        nonsense: from a user's log, a 5090 with 31.4 GB free and a 3090 with
        22.7 GB produced "8.7 GB VRAM" for a model that had taken about twenty,
        a warning that llama.cpp had "left the rest in system RAM" about a
        server running at 92 tokens a second, and 8.7 GB of phantom residency
        declared to the broker.

        ``None`` still means the image card, and is right for a placement that
        is on it. What it must not be is what a caller gets for saying nothing.

        A difference of two free-VRAM readings, which is the only measurement
        available from outside another process -- and which came back as *zero*
        for a placement that llama.cpp was demonstrably running at 108 tokens a
        second on prompts, in a user's log with the clock on it. The card had
        not finished settling when the second reading was taken: the health
        endpoint answers as soon as the server will accept a request, and the
        driver's free figure is not obliged to have caught up by then.

        A zero there is not a small error. It is printed on the ready line as
        "0.0 GB VRAM" about a model holding fourteen, and it is the figure every
        later question about whether that server is overspending its allowance
        starts from.

        So a non-positive reading on a placement that is supposed to be on the
        card is retried, briefly, before it is believed.
        """
        if before <= 0:
            return 0

        def reading() -> int:
            return mc_broker.device_free_vram_bytes(card)

        observed = max(before - reading(), 0)
        if not getattr(placement, "on_gpu", False):
            return observed
        if placement.gpu_layers == mc_llm_context.NO_LAYERS:
            return observed  # nothing was asked for; zero is the right answer
        if not _implausible(observed, expected):
            return observed

        for _attempt in range(RESIDENCY_SETTLE_ATTEMPTS):
            time.sleep(RESIDENCY_SETTLE_SECONDS)
            observed = max(before - reading(), 0)
            if not _implausible(observed, expected):
                return observed

        logger.debug("Model Chain: the card reported %.1f GB taken after llama-server "
                     "started, against %.1f GB of weights sent to it; the reading is "
                     "recorded as it stands", observed / _GB, expected / _GB)
        return observed

    def _client(self, configuration: Config):
        """A client for the server that is up, carrying the profile's samplers.

        One helper rather than three constructions, because the three places
        this is reached from -- a warm server, a server whose placement did not
        change, and one that has just been started -- must not be able to
        disagree about which sampler fields a request goes out with. They did
        not disagree before because there were none.

        The fields are the managed profile's fixed ones and nothing else; a
        manual install builds exactly the client it always built.
        """
        from prompt_master.inference.llama_client import LlamaClient
        from prompt_master.models import managed_profiles

        address = f"http://127.0.0.1:{self._process.port}"
        sampling = managed_profiles.sampler_arguments(configuration.profile)
        # Thinking off in this model's own words, and the echo a continued
        # reply needs from a llama.cpp of b12971 on. See mc_llm_thinking.
        fields = mc_llm_thinking.request_fields(configuration.model)
        saving = getattr(self, "_saved_caches", None)
        if saving is not None:
            # The same client with one method more, which only a conversation
            # reply calls. See :mod:`mc_llm_slot_cache`.
            return mc_llm_slot_cache.client(address, self._process.api_key, sampling, saving,
                                            fields)
        return LlamaClient(address, self._process.api_key, sampling, fields)

    def _outgrown(self, configuration: Config, ours: int, vision: bool = False) -> bool:
        """Whether the card could now hold more of the model than this server does.

        Asked with ``reclaim=False``: this runs before every request, and a
        question that evicted a checkpoint to answer itself would be a worse
        bug than the degraded placement it was checking for. So it can only
        ever see room that is already free -- which is the right way round.
        A guess that goes wrong keeps the server that is running, because the
        placement it has is one that worked.

        Two things now stop the question being asked at all, and both are the
        same rule from different angles (sections 10 and 11): a placement is
        reconsidered at plan boundaries, and a normal phase transition inside
        one generation is not a plan boundary.

        The first is the image job. Halfway through a generation there is
        always memory that has just been released and is about to be taken
        again -- Stage 1's weights after sampling, a VAE between decodes, the
        gap before Stage 2 loads. Every one of those instants looks like room
        to grow into, and growing into them means stopping the server the next
        LLM call was going to reuse. Free VRAM during a generation is not an
        offer.

        The second is the plan. When the plan the running server was placed for
        is still the plan in force, its placement is by definition the one this
        module would choose again, and re-deriving it can only produce noise --
        which is exactly what a user's log shows it producing: a context of
        7168 and one of 8192 alternating across consecutive generations, each
        change a restart, each restart a lost prompt cache and a cold thirteen
        seconds of prompt evaluation.
        """
        current = self._placement
        if current is None:
            return True

        # The plan decides when there is one, and it decides both ways. Asking
        # about the image job first would be wrong in the case that matters
        # most: a user who has just switched Stage 2 off has genuinely freed
        # the room, and the first LLM call of the next generation is the one
        # that should be placed in it -- but it runs inside a host job, so a
        # host-busy check reached first would decline for the whole generation.
        overspending = False
        beside = beside_image(configuration)
        if beside:
            import mc_card_queue

            if mc_broker.inside_host_job() or mc_card_queue.picture_inside():
                # Nothing is loaded beside a picture being made.
                return False
            counted = self._counted(ours)
            room = (_beside_room(counted, card_of(configuration))
                    - projector_bytes(configuration, vision))
            if current.on_gpu and ours > room + OVERSPEND_TOLERANCE:
                logger.info("Model Chain: re-placing llama-server — side by side, it holds "
                            "%.1f GB where pictures leave it %.1f GB", ours / _GB,
                            max(room, 0) / _GB)
                self._why_outgrown = OUTGROWN_OVERSPEND
                return True
        turns = image_yields(configuration)
        if mc_broker.inside_host_job() and self._placed_for_a_turn:
            # A prompt the running generation waits for: this server writes it and then
            # leaves for the picture, so a smaller one started for it is only a second load.
            return False
        try:
            import mc_plan

            if beside:
                pass  # What pictures leave does not change with the plan in force.
            elif (mc_plan.current() is not None and self._plan_applies(configuration)
                    and not turns):
                overspending = self._overspending(ours)
                if not self._boundary_moved() and not overspending:
                    return False
                # A real boundary. Fall through and let the negotiation below
                # say whether the new plan is worth a restart; a boundary alone
                # is permission to ask, not an answer.
            elif self._image_job_conflicts(configuration):
                # "The host is busy" is not a fact about this server unless the
                # host's job is on the processor this server executes on
                # (section 8.4). A generation on GPU 0 is no reason to decline
                # to reconsider a placement on GPU 1 -- and it was: the
                # host-busy branch below is what a second card's role hit on
                # every request for the whole length of every generation.
                return False
        except Exception:
            logger.debug("Model Chain: could not check the plan boundary", exc_info=True)
            if self._image_job_conflicts(configuration):
                return False
        try:
            described = mc_gguf.describe(configuration.model)
            # ``vision`` and not ``False``: a preview that forgot the projector
            # this server is holding would price a placement nobody can have,
            # find it roomier than the one that is running, and restart a warm
            # vision-capable server to reach it. Section 21 -- once
            # VISION_LOADED, a request must not re-negotiate as though the
            # projector were absent.
            # What the card's reading counts as this server's, and no more:
            # see :meth:`_counted`. Added back in full on the user's 3090,
            # whose reading never saw the server, this preview found 41 GB on a
            # 24 GB card and stopped a working server for every second message.
            counted = self._counted(ours)
            preview = negotiate(configuration, described, reclaim=False,
                                already_ours=counted, vision=vision)
        except Exception:
            logger.debug("Model Chain: could not re-check the LLM placement", exc_info=True)
            return False
        if overspending:
            # Downwards, and the one direction :func:`_worth_restarting` will
            # never ask for. Its rule -- only ever an improvement -- was written
            # when a running server sat in VRAM nobody else had a claim on, and
            # moving it somewhere smaller really did free nothing anybody had
            # asked for. A plan is exactly that claim: it says how much the
            # image side needs, and a server holding more than what is left over
            # is holding memory the next pass is going to want.
            #
            # A user found this the hard way. A batch of five was planned for
            # while a llama-server placed under a batch-of-one plan held 1.4 GB,
            # and the generation died before its first step with 255 MB free on
            # the card. The placement that had been right five seconds earlier
            # was the thing in the way.
            logger.info("Model Chain: re-placing llama-server — it holds %.1f GB where the "
                        "active plan leaves %.1f GB, so it gives the difference back",
                        ours / _GB, max(self._allowance(counted), 0) / _GB)
            self._why_outgrown = OUTGROWN_OVERSPEND
            return True

        total = described.block_count if described else 0
        if not _worth_restarting(current, preview.placement, total):
            self._reconciled()
            return False
        refused = self._refused
        if (refused is not None and refused.identity == self._identity
                and _covers(preview.placement, refused.placement, refused.total_layers)):
            # Rule 16: not proposed again until the card has the room it was
            # missing. Without this, an upgrade that would not start was tried
            # again by the next request, and the one after it: a restart and a
            # lost prompt cache each time, for a placement known not to fit.
            room = _spendable(counted, card_of(configuration), configuration=configuration)
            if room < refused.room:
                logger.debug("Model Chain: %s did not start when it was tried, and the card "
                             "has %.1f GB of the %.1f GB it was waiting for; the server is "
                             "left where it is", refused.placement.describe(total),
                             room / _GB, refused.room / _GB)
                self._reconciled()
                return False
        logger.info("Model Chain: re-placing llama-server — %s now fits, where it is running %s",
                    preview.placement.describe(total), current.describe(total))
        self._why_outgrown = OUTGROWN_ROOM
        return True

    def _image_job_conflicts(self, configuration: Config | None = None) -> bool:
        """Whether a running image job is competing with this server's processor.

        Replaces a bare ``host_busy()`` in the two places where "busy" was
        being read as "busy with something that concerns you". It does not
        concern a runtime on another card or on the processor, and treating it
        as though it did is what froze a second card's placement decisions for
        the duration of every generation on the first (section 8.4).
        """
        settings = configuration if configuration is not None else self.configuration()
        try:
            mine = execution_domain(settings)
            if not (mc_broker.host_busy()
                    or mc_broker.active_family() == mc_broker.FAMILY_IMAGE):
                return False
            return mine.conflicts_with(mc_broker.image_execution_domain())
        except Exception:
            logger.debug("Model Chain: could not compare the image job's device",
                         exc_info=True)
            return True

    def _plan_applies(self, configuration: Config | None = None) -> bool:
        """Whether the active image plan says anything about *this* server.

        Section 8.2, and it is the difference between a language model that
        survives a generation on a second card and one that is stopped by a
        budget describing a card it has never touched. The plan is a statement
        about Forge's image card: how much of *that* card the image side needs
        and therefore how much of *that* card is left over. A runtime on
        another card is not competing for either number, and a processor
        runtime is not competing for VRAM at all.

        Unresolvable relationships answer yes, matching
        :func:`shares_the_image_card`: the cost of treating an unknown card as
        the image card is a language model sized more conservatively than it
        needed to be, and the cost of the opposite is an image generation that
        runs out of memory.
        """
        settings = configuration if configuration is not None else self.configuration()
        try:
            if not settings.uses_cuda_compute:
                return False
        except Exception:
            logger.debug("Model Chain: could not read the runtime's compute device",
                         exc_info=True)
            return True
        card = self._card if self._card is not None else card_of(settings)
        return shares_the_image_card(card, settings)

    def _boundary_moved(self) -> bool:
        """Whether the plan has changed since *this* server was placed under one.

        The per-runtime half of :func:`mc_plan.boundary_moved`. Same rule --
        a server placed with no plan in force is not re-placed merely because
        one has since appeared -- read from this runtime's own baseline, so
        two servers cannot answer each other's question (section 8.3, T13).
        """
        if self._placed_for is None:
            return False
        try:
            import mc_plan

            plan = mc_plan.current()
        except Exception:
            logger.debug("Model Chain: could not read the active plan", exc_info=True)
            return False
        if plan is None:
            return False
        return plan.identity() != self._placed_for

    def _note_placement(self) -> None:
        """Record the plan this runtime's placement answers.

        Only for a runtime the plan applies to. A different-card server that
        recorded boundaries would accumulate exactly the state section 8.3 says
        it must not: a baseline that later "moves", forcing a re-negotiation
        and a GGUF read for a plan about a card it is not on (T16).
        """
        try:
            import mc_plan

            plan = mc_plan.current() if self._plan_applies() else None
            self._placed_for = plan.identity() if plan is not None else None
            if plan is not None:
                # Kept in step for the panel and for anything still reading the
                # module-level value; the decision above is this runtime's.
                mc_plan.note_placement(plan)
        except Exception:
            logger.debug("Model Chain: could not record the placement plan", exc_info=True)

    def _reconciled(self) -> None:
        """Record that the running placement has been checked against this plan.

        The missing half of :func:`mc_plan.boundary_moved`, and the reason a
        warm request could pause for a second before every generation.

        ``mc_plan.note_placement`` was called from exactly one place -- the path
        that starts a server -- so a plan boundary that was examined and
        *declined* left the old plan recorded. ``boundary_moved`` then went on
        answering "yes" to every later request, and every one of them paid for
        the answer: a GGUF header re-read and a full re-negotiation, to reach
        the same conclusion as the request before it. It never healed, because
        the only thing that could record the new plan was the restart this
        function has just decided against.

        A boundary that has been considered has been considered whichever way it
        came out, so the plan is recorded here too. What that costs is nothing
        the overspend guard was doing: :meth:`_overspending` is measured on
        every call, before the boundary is consulted at all, and still forces
        the check through when a running server holds more than the plan leaves
        it.
        """
        self._note_placement()

    def _allowance(self, ours: int) -> int:
        """What the active plan leaves *this* server, or -1 when it says nothing.

        -1 is "not applicable", and it now covers two cases rather than one:
        no plan is published, or there is one and it does not describe this
        runtime's card (section 8.2). Both mean the same thing downstream --
        there is no plan-derived ceiling here -- which is why one value carries
        them: the alternative would be a second sentinel that every caller had
        to treat identically.
        """
        try:
            import mc_plan

            if mc_plan.current() is None or not self._plan_applies():
                return -1
            return mc_plan.persistent_llm_budget(ours)
        except Exception:
            logger.debug("Model Chain: could not read the LLM allowance", exc_info=True)
            return -1

    def _overspending(self, ours: int) -> bool:
        """Whether this server holds more VRAM than the active plan now allows.

        The question ``_worth_restarting`` cannot answer, because it compares
        two placements and this compares a placement with a *promise*. Both
        matter, and they point in opposite directions: one asks whether more of
        the model could be resident, the other whether it may still be.

        A tolerance, because both sides of the comparison are measurements and
        neither is exact -- the residency is a difference of two free-VRAM
        readings taken either side of a process start, and the allowance moves
        with whatever else is on the card. Restarting a server to recover a
        rounding error would be the flapping this whole change set removed.
        """
        # The allowance adds what the server holds back to a free reading, so
        # it adds what that reading counts as the server's (see
        # :meth:`_counted`); what is compared with it is what the server holds.
        allowance = self._allowance(self._counted(ours))
        if allowance < 0:
            return False
        return ours > allowance + OVERSPEND_TOLERANCE

    def _touch(self, configuration: Config, held: int) -> None:
        """Keep a reused server at the top of the register, and say nothing.

        Reuse is the common case -- every message of a conversation after the
        first -- so it is not narrated at INFO. What it does do is declare the
        residency again, which is what stops a server that is being used every
        minute from ageing into a stale entry the image side evicts first.

        A server with nothing on the card declares nothing. The figure to hand
        is the one measured when it started, and after a demotion to system RAM
        that figure describes VRAM the process gave back -- declaring it would
        put bytes in the register that nothing is holding, and the image side
        would come looking for them.
        """
        try:
            import mc_card_queue

            mc_card_queue.nothing_to_load()
        except Exception:
            logger.debug("Model Chain: could not say that nothing is loaded", exc_info=True)
        placement = self._placement
        if placement is not None and (not placement.on_gpu
                                      or getattr(placement, "uma", False)
                                      or placement.gpu_layers == mc_llm_context.NO_LAYERS):
            return
        estimated = self.report.estimate.resident_bytes if self.report.estimate else 0
        mc_broker.declare(mc_broker.FAMILY_LLM, self.residency_key, self._label(configuration),
                          held or self.report.observed_bytes or estimated,
                          rank=mc_broker.RANK_HOT,
                          card=self._card if self._card is not None
                          else card_of(configuration))
        _watch_for_wangp()

    def _new_process(self):
        from prompt_master.inference.llama_process import LlamaProcess

        _repair_launcher()
        return LlamaProcess()

    @property
    def _running(self) -> bool:
        return self._process is not None and self._process.running

    def running(self) -> bool:
        with self._lock:
            return self._running

    def settled(self, context: int = 0) -> bool:
        """Whether a request finds this server up as it is to be, with nothing to load: what
        decides, side by side, whether it waits for the picture being made
        (:mod:`mc_card_queue`). A server moved to system RAM for a picture is not."""
        with self._lock:
            if (not self.running() or self._placement is None
                    or not self._placement.on_gpu):
                return False
            configuration = sized(self.configuration(), context)
            return self._identity == _identity(
                configuration, self._wanted_projector(configuration, False))

    def serves(self, context: int = 0) -> bool:
        """Whether the running server is the start a request asking for ``context`` of
        its own would get: Learn's own start for Learn's (:func:`sized`), the model's
        own for 0. What the status line asks before a reply, to say whether the model
        is loaded again for it."""
        with self._lock:
            return self.running() and self._asked == max(int(context or 0), 0)

    def context_for(self, asked: int = 0) -> int:
        """The context a request runs at: ``asked`` tokens of its own (Learn's) or, for 0,
        the model's own context.

        What llama.cpp granted the last start made for it -- the last start, where that
        was Learn's own at ``asked``; the model's own last start, kept apart
        (``_own_report``), for 0 -- else what that start asked for; else ``asked`` itself,
        or the configuration's context for the model's own. A request of the model's own
        built while Learn's server runs, or after it stopped, is fitted to the model's own
        context: fitted to Learn's larger one, it would not fit the start it gets."""
        asked = max(int(asked or 0), 0)
        report = self.report if asked else self._own_report
        if asked and int(getattr(report, "asked_context", 0) or 0) != asked:
            return asked
        granted = report.offload.granted_context if report.offload else 0
        if granted:
            return int(granted)
        if report.placement is not None:
            return int(report.placement.context)
        if asked:
            return asked
        try:
            return int(self.configuration().context_size)
        except Exception:
            return int(config().context_size)

    def stop_asked(self, reason: str) -> bool:
        """Stop the running server when it is a start of its own (Learn's, :func:`sized`),
        and say whether one was stopped. Everything that start held of its conversation
        goes with the process -- its slots and llama-server's copies in system RAM, and
        nothing of it was ever written to disk (``ChatRequest.saved``). The model's own
        server is never stopped here."""
        with self._lock:
            if not self._running or not self._asked:
                return False
            self._stop_locked(reason)
            return True

    def end_stuck(self, sentence: str) -> bool:
        """End the running server because it stopped answering (:mod:`mc_llm_watchdog`),
        and say whether there was one.

        The child is ended first, without the lock: whoever holds the lock may be waiting
        on that same server -- a stop making its waiting saves -- and lets go once every
        request to it has failed. Then it is stopped as any stop is, with no save made: a
        server that does not answer writes nothing, and the saves still settling are
        dropped rather than sent to whatever starts next on its port."""
        process = self._process
        if process is None:
            return False
        _end_process(process)
        child = getattr(process, "process", None)
        if child is not None:
            try:
                child.wait(timeout=STUCK_EXIT_SECONDS)
            except Exception:
                try:
                    child.kill()
                except Exception:
                    logger.debug("Model Chain: could not kill a llama-server that stopped "
                                 "answering", exc_info=True)
        with self._lock:
            if self._process is not process:
                return True
            drop = getattr(getattr(self, "_saved_caches", None), "drop_waiting", None)
            if callable(drop):
                try:
                    drop()
                except Exception:
                    logger.debug("Model Chain: could not drop the waiting saves",
                                 exc_info=True)
            self._stop_locked("it stopped answering")
        return True

    def warm_client(self, needs_vision: bool = False, needs_video: bool = False):
        """A client for the server already up from the settings in force, or None.

        Starts, stops and negotiates nothing, which is what makes it the one a
        background job asks: the cache update after a reply written with an
        emotion (:mod:`mc_llm_cache_update`) is worth doing only on the server
        that wrote the reply. A server started from other settings, or without
        the projector a request with a picture needs, is none of its business.
        """
        with self._lock:
            if not self._running:
                return None
            configuration = self.configuration()
            if not configuration.configured:
                return None
            if (needs_vision or needs_video) and self._projector is None:
                return None
            if self._identity != _identity(configuration, self._projector):
                return None
            # A server that cannot read a video now is none of a background
            # job's business either: it starts nothing to be able to.
            if self._lacks_video(configuration, needs_video):
                return None
            return self._client(configuration)

    def client_now(self, needs_vision: bool = False, needs_video: bool = False):
        """:meth:`warm_client` for a page being drawn: None at once while a start, a stop or
        a move holds the runtime, rather than waiting for it (2026-12-21: "it should show
        me the conversation as soon as possible. right now, its waiting for load. the load
        should only possibly block or delay a response, not the viewing on a thread!").
        What the page counts is then estimated, as with no server up, and counted in the
        model's own tokens the next time it is drawn. Waits :data:`CLIENT_NOW_SECONDS` at
        most, and not at all within :data:`CLIENT_NOW_MEMORY` of finding it held."""
        missed = getattr(self, "_client_now_missed", None)
        if missed is not None and time.monotonic() - missed < CLIENT_NOW_MEMORY:
            taken = self._lock.acquire(blocking=False)
        else:
            taken = self._lock.acquire(timeout=CLIENT_NOW_SECONDS)
        if not taken:
            self._client_now_missed = time.monotonic()
            return None
        try:
            self._client_now_missed = None
            return self.warm_client(needs_vision, needs_video)
        finally:
            self._lock.release()

    def _lacks_video(self, configuration: Config, needs_video: bool) -> bool:
        """Whether a video request finds the running server started without ffmpeg.

        Only when a start now would name a folder (:func:`_video_flags`) that the
        running one was not given -- so a build that does not take the flag, or
        ffmpeg on the PATH, never restarts anything, and a server started with
        the Setup's ffmpeg is reused for every video after the first.
        """
        if not needs_video or not self._running:
            return False
        expected = _video_dir_in(_video_flags(configuration))
        return expected is not None and self._video_dir != expected

    def placement(self) -> mc_llm_context.Placement | None:
        """Where the running server was actually placed, or ``None``.

        The plan that was carried out, which is what a measurement taken from
        that server has to be filed under -- see :func:`speed_key`.
        """
        with self._lock:
            return self._placement if self._running else None

    def _record(self, configuration: Config, negotiated: Negotiation, observed: int,
                offload: Offload | None = None,
                plan: mc_llm_accel.Plan | None = None, seen: int = -1) -> None:
        # The placement's notes and the accelerator's, in one list. Both are
        # section 13's "say what you changed": a context that had to shrink and
        # an accelerator that stepped down are the same kind of news, and the
        # console and the panel print this list.
        notes = (*negotiated.notes, *(plan.notes if plan is not None else ()))
        self.report = Report(
            placement=negotiated.placement, estimate=negotiated.estimate,
            notes=notes, observed_bytes=observed, started_at=time.time(),
            model=Path(configuration.model).name if configuration.model else "",
            fits=negotiated.fits, offload=offload or Offload(),
            plan=plan or mc_llm_accel.Plan(), seen_bytes=int(seen),
            asked_context=int(getattr(configuration, "asked_context", 0) or 0),
        )
        if not self.report.asked_context:
            self._own_report = self.report
        for text in notes:
            mc_broker.note(mc_broker.FAMILY_LLM, text)

        # Which card these bytes are on, recorded with them. A residency the
        # broker cannot place on a card is a residency it must not target
        # (invariant I-11), and one it can is the whole reason a shortfall on
        # GPU 0 can leave a server on GPU 1 alone (invariant I-3).
        card = self._card if self._card is not None else card_of(configuration)
        uma = bool(getattr(negotiated.placement, "uma", False))
        reported = 0
        if uma:
            # Design intent invariant I-5: an Intel GPU's model memory is host
            # RAM. It is counted there, by host_ram_demand, and appears in the
            # VRAM register of no card -- so no image shortfall on any card can
            # ever pick it as a victim, and no card's budget subtracts it.
            mc_broker.retire(self.residency_key)
            # Before the lines below, which read the charge this changes.
            reported = _calibrate_shared_memory(configuration, negotiated.placement,
                                                offload)
        elif negotiated.placement.on_gpu and observed > 0:
            mc_broker.declare(mc_broker.FAMILY_LLM, self.residency_key, self._label(configuration),
                              observed, rank=mc_broker.RANK_HOT, card=card)
            mc_llm_context.record_observation(
                configuration.model, negotiated.placement,
                _calibration_reading(observed, offload,
                                     projector_bytes(configuration, self._projector is not None)))
        elif negotiated.placement.on_gpu:
            mc_broker.declare(mc_broker.FAMILY_LLM, self.residency_key, self._label(configuration),
                              negotiated.estimate.resident_bytes, rank=mc_broker.RANK_HOT,
                              card=card)
        else:
            mc_broker.retire(self.residency_key)

        hidden = 0
        if card is not None and not uma:
            if int(seen) >= 0:
                hidden = max(int(observed) - int(seen), 0)
                if hidden > 0:
                    # The report stood in for the reading, and it names the weights and the
                    # cache. The rest is on the card as well: with it left out, Forge was
                    # told of 1.9 GB more than there was beside a model that stays.
                    hidden += (max(int(getattr(offload, "device_footprint_bytes", 0) or 0)
                                   - int(observed), 0)
                               + projector_bytes(configuration, self._projector is not None)
                               + CUDA_CONTEXT_BYTES)
            elif observed <= 0 and negotiated.placement.on_gpu \
                    and negotiated.placement.gpu_layers != mc_llm_context.NO_LAYERS:
                # Neither the reading nor llama.cpp's report said what it holds.
                hidden = max(int(negotiated.estimate.resident_bytes), 0)
        mc_broker.note_unseen(self.residency_key, hidden, card)
        if hidden > 0:
            logger.info("Model Chain: %sGPU %s's free reading does not see %.1f GB of this "
                        "llama-server; it is counted as taken for every picture",
                        self._said_for(), card, hidden / _GB)

        said = list(notes)
        if _dropped_the_card:
            # Corrects the first half of this very line, which describes the
            # placement that was asked for rather than the one that happened.
            said.append("on the processor after all — this build enumerates no "
                        "offload device")
        # A resident placement whose residency could not be measured prints
        # "0.0 GB VRAM", which reads as a server holding nothing rather than as
        # a reading that did not come. From a user's log, on the one card an
        # image plan was protecting -- so the figure the whole budget is
        # answered from was a guess, and the line said so nowhere. Every check
        # downstream of here, this class's own shortfall warning included, sits
        # out a zero; saying which number is on the line is the least it can do.
        estimated = (observed <= 0 and negotiated.placement.on_gpu
                     and negotiated.estimate is not None)
        shown = negotiated.estimate.resident_bytes if estimated else observed
        if uma:
            # The memory in its own words. "GB VRAM" beside an Intel placement
            # is the sentence design intent section 11.4 forbids.
            unit, caveat = "GB of shared system memory", (
                " (estimated — shared system memory is not measured from outside the "
                "process; it is charged as host RAM)")
        else:
            unit, caveat = "GB VRAM", (
                " (estimated — the card reported no change in free VRAM after the server "
                "started, so nothing here has measured what it actually took)")
        qualifier = caveat if estimated else ""
        if uma and reported > 0:
            # What llama.cpp says it allocated, which is what the next start of
            # this placement is priced at now. The estimate it stands in for
            # left out the compute buffers and the host's copy of the embeddings:
            # from a user's log, 15.4 GB on this line where llama.cpp's own
            # buffers came to 16.1 GB.
            shown, qualifier = reported, ", as llama.cpp reported its buffers"
        logger.info(
            "Model Chain: %sllama-server ready — %s, %s token context, %.1f %s%s%s",
            self._said_for(),
            negotiated.placement.describe(),
            f"{negotiated.placement.context:,}",
            max(shown, 0) / _GB,
            unit,
            qualifier,
            "" if not said else f" ({'; '.join(said)})",
        )
        self._report_host_ram(negotiated)
        self._report_offload(negotiated)

    def _report_host_ram(self, negotiated: Negotiation) -> None:
        """What this server actually cost in system RAM, measured after the load.

        The gap this closes, and it was a real one. Everything about host RAM was
        logged on the way *in* -- the admission arithmetic, the shortfall
        warning, the reserve -- and nothing at all on the way out. So a log could
        say "12.5 GB wanted, 14.5 GB available" and then, thirty seconds later,
        show an image module moving at a quarter of its usual rate with no
        measurement anywhere near it to explain why. The decision was recorded
        and its consequence was not.

        Only for a placement that materially uses host RAM. A server whose
        weights went to the card has an mmap the operating system is free to
        drop, and reporting that as a cost would be inventing pressure -- which
        is the same distinction :func:`host_ram_demand` already draws.
        """
        try:
            if negotiated.placement.on_gpu and not getattr(negotiated.placement, "uma", False):
                return
            logger.info("Model Chain: %ssystem RAM after this server loaded — %s",
                        self._said_for(), mc_broker.describe_host_ram())
        except Exception:
            logger.debug("Model Chain: could not report system RAM after the load",
                         exc_info=True)

    def _report_offload(self, negotiated: Negotiation) -> None:
        """Say what llama.cpp reported, and say plainly when it is not the plan.

        The line above this one is what was *asked for*. This is what happened,
        and the two being printed together is the point: a placement that says
        "all layers on the GPU" while llama.cpp put a third of the weights in
        system RAM is a five-fold slowdown with nothing on screen to explain
        it, and no amount of reading the placement would ever have found it.
        The likeliest cause is not llama.cpp -- it is the card being fuller
        than this extension can see, or a driver quietly spilling an
        allocation it could not fit -- so what is said is what was observed
        rather than a diagnosis.
        """
        self._report_residency(negotiated)
        offload = self.report.offload
        granted = offload.granted_context
        # Against what a prompt can be read against: a shared pool's whole, which
        # llama.cpp reports as each sequence's (n_ctx_seq) -- not the
        # conversation's own context inside it, which is not what it settled on.
        if granted and self.report.placement is not None \
                and granted != self.report.placement.stream_cells:
            # A build with its own fitter adjusts the context to what it thinks
            # will fit, and then the number this extension is reasoning about is
            # not the number the server is running.
            logger.info("Model Chain: llama.cpp settled on a %s token context, not the %s "
                        "asked for", f"{granted:,}", f"{self.report.placement.context:,}")
        if not offload.known:
            # Not silence. The line above this one said where the model was
            # sent; with nothing after it there is no way to tell a report that
            # said everything was fine from a report that was never read.
            logger.info("Model Chain: llama.cpp wrote no load report this run — see "
                        "llama-server.log in the logs folder of the LLM data directory")
            return
        logger.info("Model Chain: llama.cpp reports %s", offload.describe())
        overflow = offload.overflow_bytes
        if (overflow > 0 and negotiated.placement.on_gpu
                and not getattr(negotiated.placement, "uma", False)):
            logger.warning(
                "Model Chain: llama.cpp put %.1f GB of buffers on a card that had %.1f GB free "
                "(%.1f GB more with the vision projector): %.1f GB did not fit, and on Windows "
                "the driver keeps it in shared system memory, read over PCIe on every token",
                offload.device_footprint_bytes / _GB, offload.free_at_start_bytes / _GB,
                offload.projector_worst * _MB / _GB, overflow / _GB)
        elif (offload.spilled and negotiated.placement.on_gpu
                and not getattr(negotiated.placement, "uma", False)
                and not negotiated.placement.cpu_experts
                and not _took_what_was_planned(offload, negotiated)):
            logger.warning(
                "Model Chain: %.1f GB of the weights (%.0f%%) are in system RAM, not on the "
                "card — generation will run at a fraction of the speed it would with all of "
                "them resident. The card has less room than this extension can see: check "
                "nvidia-smi for another process holding VRAM, and on Windows check that the "
                "driver's CUDA sysmem-fallback policy is not spilling the allocation",
                offload.system_bytes / _GB, offload.system_share * 100)

    RESIDENT_SHORTFALL = 0.75
    """How much of the weights have to reach the card before it counts as placed.

    Below three quarters something else decided where this model went. Not a
    tight bound on purpose: the measurement is a difference of two free-VRAM
    readings taken either side of a process start, and anything else on the
    machine moving in between is noise in it.
    """

    def _report_residency(self, negotiated: Negotiation) -> None:
        """Say when the card did not take what it was asked to take.

        The one check that works on every build of llama.cpp, because it reads
        nothing llama.cpp wrote: the placement says all thirty layers, the
        weights are seventeen gigabytes, and the card's free memory fell by
        four. Whatever the log format, whatever the fitter decided and did not
        mention, the rest of that model is being read over PCIe on every single
        token -- which is the difference between a reply that streams and one
        that arrives at five tokens a second.
        """
        estimate, placement = negotiated.estimate, negotiated.placement
        observed = self.report.observed_bytes
        if not placement.on_gpu or estimate is None or observed <= 0:
            return
        expected = estimate.weights_bytes
        if expected <= 0 or observed >= expected * self.RESIDENT_SHORTFALL:
            return
        logger.warning(
            "Model Chain: the card took %.1f GB where this placement needs %.1f GB of weights — "
            "llama.cpp has left the rest in system RAM and will read it over PCIe for every "
            "token. Something outside this extension is holding VRAM, or llama.cpp's own fitter "
            "made room for its context and compute buffers by moving weights off the card",
            observed / _GB, expected / _GB)

    def _label(self, configuration: Config) -> str:
        import mc_llm_roles

        name = configuration.quantization or (
            Path(configuration.model).stem if configuration.model else "the LLM")
        if not _roles_of(self):
            return f"the LLM ({name})"
        # Named roles rather than "the LLM", because with two servers up a
        # register that calls both of them the same thing is a register nobody
        # can read -- and because which one the broker is about to stop is
        # exactly what somebody reading that line needs to know. However many
        # roles share this server, the sentence names them all.
        who = mc_llm_roles.describe(_roles_of(self))
        return f"the {who} LLM ({name})"

    # -- the broker's reclaimer ------------------------------------------- #

    def on_card(self, card) -> bool:
        """Whether releasing this runtime could add VRAM to ``card``.

        Defence in depth (section 7.4). The registry already filters victims by
        card, and this is the second lock on the same door: a direct caller, or
        a filter that regresses, would otherwise be able to stop a language
        model on GPU 1 to answer a shortage on GPU 0 -- which frees exactly
        zero bytes where they were wanted and costs a prompt cache, a process
        start and a model load to do it.

        Three answers rather than two:

        * a known different card is a refusal;
        * a processor runtime holds no VRAM anywhere, so it is not a VRAM
          victim for any card;
        * an unknown card is *also* not a targeted victim -- section 7.3 --
          because a runtime whose card cannot be named cannot be shown to help.
        """
        if isinstance(card, mc_broker._AnyCard):
            return True
        mine = self._card
        if mine is None:
            settings = self.configuration()
            try:
                if not settings.uses_cuda_compute:
                    return False
            except Exception:
                return False
            mine = card_of(settings)
        if mine is None or card is None:
            return False
        return int(mine) == int(card)

    def host_ram_bytes(self) -> int:
        """Host RAM this server materially needs, or 0. See :func:`host_ram_demand`.

        A *timed* read, and the reason is the cycle :meth:`release` describes.
        The image side asks this from inside ``mc_memory``'s model lock -- a
        Stage 2 switch stashing the outgoing model notes what the LLM holds, a
        preload records system RAM beside its result -- while a server start
        holds this lock and may ask ``mc_memory`` for VRAM, which takes that
        same model lock. Two blocking acquires in opposite orders is a hang
        that survives until the process is killed; a reading that gives up is a
        number that is briefly zero. Zero is the safe direction for every
        caller: the image side reclaims nothing on it, and a note omits a clause.
        """
        if not self._lock.acquire(timeout=HOST_RAM_READ_TIMEOUT):
            logger.debug("Model Chain: the runtime was busy, so its host-RAM demand reads "
                         "as zero for now")
            return 0
        try:
            if not self._running:
                return 0
            return host_ram_demand(self.configuration(), self._placement,
                                   vision=self._projector is not None)
        finally:
            self._lock.release()

    def host_ram_claim(self) -> tuple[str, int]:
        """The GGUF this server holds in system RAM, and how much of it.

        A pair rather than two calls, and that is the whole reason it exists.
        The two halves have to describe one instant -- a server that stops
        between them would report a file it no longer holds, or a size against
        no file -- and one timed acquisition is also the whole of the deadlock
        discipline :meth:`host_ram_bytes` documents. Asking twice would take
        this lock twice and give a torn answer for the trouble.

        ``("", 0)`` when the runtime is busy, stopped, or cannot be sized, for
        the same reason zero is safe there: an unknown claim matches no other
        server's and is counted on its own. An Intel server names no file
        either, with its size: its weights are in buffers of its own.
        """
        if not self._lock.acquire(timeout=HOST_RAM_READ_TIMEOUT):
            logger.debug("Model Chain: the runtime was busy, so its host-RAM claim reads "
                         "as nothing for now")
            return "", 0
        try:
            if not self._running:
                return "", 0
            configuration = self.configuration()
            held = host_ram_demand(configuration, self._placement,
                                   vision=self._projector is not None)
            if held <= 0:
                return "", 0
            if getattr(self._placement, "uma", False):
                # Its own buffers, read out of the file rather than mapped from
                # it (no_mapping_flags): nothing another server holds is shared, so
                # the claim is keyed on nothing and counted on its own.
                return "", held
            return mapped_key(getattr(configuration, "model", None)), held
        finally:
            self._lock.release()

    def release(self, needed_bytes: int, reason: str = "", *,
                card=mc_broker.ANY_CARD) -> int:
        """Give VRAM back. Registered with the broker as the LLM family's reclaimer.

        ``needed_bytes`` is honoured in spirit rather than to the byte: a
        process either holds its allocation or it does not, and there is no
        partial surrender short of restarting somewhere else. So a request for
        any amount releases the whole of it, which is the only granularity the
        mechanism has -- and is why :func:`negotiate` works hard not to have to
        ask for image VRAM in the first place.

        ``card`` names the physical GPU the caller needs room on. A request for
        a card this server is not on is refused outright -- see
        :meth:`on_card` -- and the measurement below is taken on *that* card
        rather than on the image side's, because a release aimed at GPU 1 whose
        result was read from GPU 0 would report whatever the image job happened
        to be doing at the time (section 7.4).
        """
        # Timed rather than blocking, and that is a deliberate asymmetry. The
        # two reclaim paths take their locks in opposite orders -- an LLM load
        # holds this lock and asks mc_memory for room, an image pass holds
        # nothing and asks this for room, but mc_memory's own lock sits inside
        # the first path -- so a blocking acquire here is a cycle waiting for
        # the one moment the workload lock fails to keep the two apart. Giving
        # up costs an eviction that did not happen, which the caller already
        # handles: it is reported as a shortfall and the driver spills. A
        # deadlock would cost the whole WebUI.
        if not self.on_card(card):
            logger.info("Model Chain: %sllama-server was not asked to release for %s — it is "
                        "on %s and the memory is wanted on %s, so stopping it would free "
                        "nothing where it is needed", self._said_for(),
                        reason or "another workload",
                        mc_broker.cuda_execution(self._card).describe(),
                        mc_broker.cuda_execution(card).describe()
                        if card is not None else "an unidentified card")
            return 0
        if not self._lock.acquire(timeout=RELEASE_LOCK_TIMEOUT):
            logger.warning("Model Chain: the LLM runtime was busy and could not release VRAM "
                           "for %s", reason or "another workload")
            return 0
        try:
            if not self._running:
                mc_broker.retire(self.residency_key)
                return 0
            if self._placement is not None and (not self._placement.on_gpu
                                                or getattr(self._placement, "uma", False)):
                # Already in system RAM -- or on an Intel GPU, whose memory is
                # system RAM -- so there is nothing on any card to give. The
                # card filter above lets an unfiltered request through on a
                # machine the broker counts as single-card, which a machine
                # with Intel graphics beside one NVIDIA card is; the answer
                # has to be the same here (design intent invariant I-7).
                return 0

            where = self._card if self._card is not None else mc_broker._card_index(card)
            measure = (lambda: mc_broker.device_free_vram_bytes(where)) if where is not None \
                else mc_broker.free_vram_bytes
            before = measure()
            if _release_mode() == RELEASE_SYSTEM_RAM:
                freed = self._restart_in_system_ram(before, reason, measure)
                if freed or (self._running and self._placement is not None
                             and not self._placement.on_gpu):
                    # Moved, and answering from system RAM: a reading that has not
                    # caught up with the card is no reason to stop it again.
                    return freed
            self._stop_locked(reason or "another workload needed the VRAM")
            freed = max(measure() - before, 0)
            mc_broker.note(
                mc_broker.FAMILY_LLM,
                f"stopped llama-server for {reason or 'another workload'}; the weights stay warm "
                f"in the system page cache, so restarting it re-reads from RAM, not disk"
            )
            return freed or self.report.observed_bytes
        finally:
            self._lock.release()

    def give_way(self, reason: str = "") -> int:
        """Stop this server so another of ours can have its system RAM. What it held.

        Taking turns, for a server whose memory is system RAM -- on the
        processor or an Intel GPU. :meth:`release` gives back VRAM and answers
        zero for both, which is right for the image side and left "Take turns"
        doing nothing at all in system RAM: from a user's log, Creative Mode on
        the Intel GPU could not start beside the shared server, and the server
        it was meant to stand down never moved. Nor is it
        :meth:`release_host_ram`, which stands down for the *image* side and so
        refuses while any language model is answering -- and the role asking
        here holds the language model's turn itself. Whether this server is in
        the middle of a reply is the registry's question, asked before this is
        (:func:`_answering`).
        """
        if not self._lock.acquire(timeout=RELEASE_LOCK_TIMEOUT):
            logger.warning("Model Chain: %sllama-server was busy and could not make way for %s",
                           self._said_for(), reason or "another of our language models")
            return 0
        try:
            if not self._running:
                return 0
            held = max(int(self.host_ram_bytes() or 0), 0)
            self._stop_locked(reason or "another of our language models needed the memory")
            return held
        finally:
            self._lock.release()

    def release_host_ram(self, needed_bytes: int, reason: str = "") -> int:
        """Stop this server when its weights are in system RAM and it is idle.

        The host-RAM twin of :meth:`release`, and it keeps that method's two
        important properties. It is *timed* rather than blocking, for the same
        deadlock reason spelled out there -- an image pass holding nothing asks
        this for room while an LLM load holds this and asks ``mc_memory`` for
        room -- and it releases the whole of an allocation or none of it,
        because a process has no partial surrender to offer.

        What it does not do is restart anywhere. :meth:`release` has
        ``_restart_in_system_ram`` as a gentler answer to a VRAM shortage
        because system RAM is somewhere else to go; a *system RAM* shortage has
        no such place, and moving the model onto a card the image plan is
        already protecting would be solving this at the image side's expense
        twice over. So the answer here is stop, and section 3.4's consolation
        applies unchanged: the GGUF's pages stay in the OS cache, so the next
        start re-reads at memory bandwidth rather than from disk.

        A server whose weights are on the card is left alone and answers zero.
        Stopping it would free nothing where the memory is wanted, which is the
        same reasoning :meth:`release` applies to a server on the wrong GPU.
        """
        if needed_bytes <= 0:
            return 0
        if mc_broker.llm_busy():
            # Checked again here and not only in the broker: the caller's read
            # and this stop are not one atomic act, and the one thing this must
            # never do is end a reply somebody is watching arrive.
            return 0
        if not self._lock.acquire(timeout=RELEASE_LOCK_TIMEOUT):
            logger.warning("Model Chain: the LLM runtime was busy and could not release "
                           "system RAM for %s", reason or "the image model")
            return 0
        try:
            if not self._running:
                return 0
            held = self.host_ram_bytes()
            if held <= 0:
                # On the card, or unsizeable. Either way stopping it returns no
                # system RAM, and an eviction that frees nothing is pure cost.
                return 0
            self._stop_locked(reason or "the image model needed the system RAM")
            mc_broker.note(
                mc_broker.FAMILY_LLM,
                f"stopped an idle llama-server holding {held / _GB:.1f} GB of system RAM "
                f"for {reason or 'the image model'}; its weights stay warm in the page "
                f"cache, so the next start re-reads them from RAM rather than from disk")
            return held
        finally:
            self._lock.release()

    def _restart_in_system_ram(self, before: int, reason: str, measure=None) -> int:
        """Move the model off the card without losing the loaded server.

        Checks the *destination* first, which is section 17.9's whole point and
        the clearest thing cross-domain awareness buys. This move solves a VRAM
        shortage by creating a host-RAM demand of roughly the model's size: on
        a machine with room that is exactly the right trade -- the server keeps
        answering, more slowly, and its prompt cache survives. On a machine
        already near its host floor it is not a trade at all, it is swapping a
        problem the driver can spill around for one that pages the whole
        desktop, so stopping the server is the safer reclaim and the file pages
        stay soft-warm in the OS cache for the next start (section 18.11).

        The server it moves is the server that was running, started as a start
        of that placement in system RAM is (:meth:`_launch`) and recorded as one
        is, so the next request reuses it (docs/07 §77). Until 2026-12-12 it was
        started bare -- no cache types, template, control vector, saved prompt
        caches or accelerator -- and recorded as nothing a request could match:
        the accelerator the stop cleared was never put back, and its signature
        was the seven parts of an older one. So every next request stopped it and
        started the model again, and the move only put the reload off.
        """
        configuration = self.configuration()
        if not configuration.configured:
            return 0

        # Read before the stop, which clears all of it with the rest of the process's
        # state. A start of its own (Learn's, :func:`sized`) is moved as itself, at its
        # own size and still its own, so the model's own next request starts the model's
        # own and Learn's close stops this one (:meth:`stop_asked`).
        asked = self._asked
        configuration = sized(configuration, asked)
        # The placement it is moved with is the one it runs with. Read after the stop it
        # was nothing, and every server moved here came back at a placement's default of
        # 8,192 tokens, whatever it had run at (found 2026-12-12, by the first check that
        # let the stop run).
        placement = _moved_to_system_ram(self._placement or mc_llm_context.Placement())
        wanted = host_ram_demand(configuration, placement)
        if wanted > 0 and not mc_broker.host_ram_fits(wanted):
            admission = mc_broker.admit_host_ram(
                wanted,
                reason=f"moving {_backbone_label(configuration)} out of VRAM")
            if not admission.fits:
                mc_broker.note(
                    mc_broker.FAMILY_LLM,
                    f"llama-server was stopped rather than moved to system RAM for "
                    f"{reason or 'another workload'}: the move needs about "
                    f"{wanted / _GB:.1f} GB of host memory and only "
                    f"{admission.available / _GB:.1f} GB is available above the "
                    f"{admission.reserve / _GB:.1f} GB reserve. A VRAM shortage is not "
                    f"worth solving by exhausting system RAM")
                return 0
        # This move is a *relocation* of the server that is running, so the capability
        # it comes back with has to be the one it went away with: starting from
        # ``configuration.mmproj`` would give a text-only server eyes it never had -- a
        # projector loaded into system RAM to satisfy nothing -- and starting from
        # ``None`` would take vision away from a conversation that is mid-picture, which
        # section 7 lists nowhere among the ways stickiness ends. The accelerator likewise:
        # the plan it was started with, and the identity a request compares with it.
        projector = self._projector
        working = self._working
        plan = working.plan if working is not None else None
        if plan is not None and plan.draft_model is not None:
            # A draft model is for the card: in system RAM it is slower than none.
            plan = _replaced(plan, accelerator=mc_llm_accel.ACCEL_NONE, flags=(),
                             draft_model=None)
            placement = placement.with_draft(False)
        accelerator = self._accelerator
        held = self.report.observed_bytes or (
            self.report.estimate.resident_bytes if self.report.estimate else 0)
        self._stop_locked("moving the LLM to system RAM")
        try:
            process, observed, offload, seen = self._launch(configuration, placement,
                                                            projector, plan, moving=True)
        except Exception:
            # :meth:`_launch` stops a process it started before it lets go of the
            # failure. The move's branch once said "stopping it instead" and stopped
            # nothing, which left a live llama-server nothing had a handle to (§21.2).
            logger.warning("Model Chain: could not move the LLM to system RAM; it is stopped "
                           "instead", exc_info=True)
            return 0

        described = mc_gguf.describe(configuration.model)
        negotiated = Negotiation(
            placement, mc_llm_context.estimate(configuration.model, placement, described),
            (f"moved to system RAM for {reason or 'another workload'}; it stays loaded "
             f"and answering, more slowly",))
        signature = _signature_of(configuration, projector, placement, plan)
        self._process, self._signature, self._placement = process, signature, placement
        self._asked = asked
        self._working = _Working(negotiated, plan, signature)
        self._identity = _identity(configuration, projector)
        self._projector = Path(projector) if projector is not None else None
        self._accelerator = accelerator
        self._record(configuration, negotiated, observed, offload, plan, seen)
        # The plan that took the card is the plan this placement answers. A request under
        # it reuses the server; the next plan is when going back onto the card is asked
        # about, and :func:`_worth_restarting` answers it (section 8.3's boundary). Left
        # unrecorded, no plan after it was ever a boundary, and the server stayed in system
        # RAM for as long as any plan was in force -- which, once one generation has run,
        # is always.
        self._note_placement()
        freed = max((measure() if measure is not None else mc_broker.free_vram_bytes())
                    - before, 0)
        return freed or held

    def resident_bytes(self, *, card=mc_broker.ANY_CARD) -> int:
        """VRAM this server holds, on ``card`` when one is named.

        Zero for another card, and that is not a rounding-down -- it is the
        honest answer to the question asked. Reporting this runtime's bytes
        under another card's heading is how an image-card budget on a 3090
        comes to subtract a 5090's nineteen gigabytes (invariant I-2).
        """
        if not self.on_card(card):
            return 0
        with self._lock:
            if not self._running or (self._placement is not None and not self._placement.on_gpu):
                return 0
            if getattr(self._placement, "uma", False):
                return 0  # unified memory is host RAM; see host_ram_bytes
            return self.report.observed_bytes or (
                self.report.estimate.resident_bytes if self.report.estimate else 0)

    def counted_bytes(self, *, card=mc_broker.ANY_CARD) -> int:
        """What of :meth:`resident_bytes` the card's free reading counts as taken.

        The figure to add back to a free reading -- in a negotiation, a preview
        or a table -- for "the room this card would have without this server".
        Not the figure to declare: what the server holds is still
        :meth:`resident_bytes`. The two differ only where the reading did not
        see the server take its memory (``Report.seen_bytes``).
        """
        with self._lock:
            return self._counted(self.resident_bytes(card=card), card)

    def off_card_bytes(self, *, card=mc_broker.ANY_CARD) -> int:
        """VRAM a server placed off the card still holds on it, or 0.

        A server in system RAM that still names its card -- one moved there
        (:meth:`_restart_in_system_ram`), or Mixed Conservative's -- keeps its CUDA
        context and the buffers llama.cpp keeps for the work it hands the card: 2.4 GB
        on the user's 5090 (2026-12-12). None of it is :meth:`resident_bytes`, because a
        reclaim can give none of it back (:meth:`release` answers 0 for such a server);
        but it is not anybody else's either. The WanGP watch filed it as WanGP's -- a
        WanGP holding 1.0 GB read as 3.2 GB for the rest of the session -- and every
        "room without this server" left it out, so the server moved back onto the card
        smaller than it had been. Both read it here now."""
        with self._lock:
            return self._off_card(card)

    def _off_card(self, card=mc_broker.ANY_CARD) -> int:
        placement = self._placement
        if not self._running or placement is None or placement.on_gpu or not self.on_card(card):
            return 0
        try:
            if not self.configuration().uses_cuda_compute:
                return 0
        except Exception:
            return 0
        return int(self.report.observed_bytes)

    def _counted(self, ours: int, card=mc_broker.ANY_CARD) -> int:
        """``ours``, less what the card's free reading never saw this server take; with
        what a server placed off ``card`` still holds there (:meth:`off_card_bytes`),
        which the server's stop gives back as well.

        ``ours`` is what the server holds. A free reading that saw it all
        reads that much lower while the server runs, and adding it back is what
        stops the next placement reading its own footprint as somebody else's
        (:func:`_free_vram`). A reading that never saw it -- the user's Windows
        3090, "moved by 0.0 GB" beside llama.cpp's 18.5 -- reads as though the
        server were not there, and the same addition counts it twice: on
        2026-12-08 every second message on that card stopped a working server
        for a placement 5.3 GB larger than the card, because 22.7 GB free plus
        18.5 GB ours said 41 GB.
        """
        ours = max(int(ours), 0) + self._off_card(card)
        seen = int(getattr(self.report, "seen_bytes", -1))
        if seen < 0:
            return ours
        # And what it has come to see since (mc_broker.seen_since).
        return min(ours, seen + mc_broker.seen_since(self.residency_key))

    def speed(self) -> tuple[float, float]:
        """``(prompt, reply)`` tokens per second for the most recent request.

        The number every other number in this module is a proxy for. A
        placement is a plan; this is what the plan produced, measured by the
        process that produced it -- and on one card, one model and one week,
        those have differed by a factor of forty while every line this
        extension wrote said "all layers on the GPU".
        """
        with self._lock:
            if self._log is None or not self._running:
                return 0.0, 0.0
            path, offset = self._log
        return read_speed(_text_since(path, offset, tail=_TIMING_TAIL))

    def prompt_cache_bytes(self):
        """What llama-server's copies of conversations take in system RAM, as its log
        last said (:mod:`mc_llm_prompt_ram`); ``None`` when it has not said, or no
        server is running."""
        with self._lock:
            if self._log is None or not self._running:
                return None
            path, offset = self._log
        return mc_llm_prompt_ram.held_bytes(_text_since(path, offset, tail=_PROMPT_CACHE_TAIL))

    def speed_note(self) -> str:
        """:meth:`speed` as one clause, and kept for whoever asks for it.

        Recording it here rather than only printing it: the same measurement
        answers "how long will this take" for the progress bar and "which
        backbone is faster on this machine" for the catalogue, and both of those
        were being estimated from character counts while llama.cpp was measuring
        the real thing once per request and writing it to a log.
        """
        prompt, reply = self.speed()
        if reply <= 0:
            return ""
        remember_speed(prompt, reply, placement=self.measurement_token())
        measured = f"llama.cpp measured {reply:.1f} tokens/s"
        said = f"{measured}, prompt at {prompt:.0f} tokens/s" if prompt > 0 else measured
        accepted = self.speculation().describe()
        return f"{said}, {accepted}" if accepted else said

    def measurement_token(self) -> str:
        """The key this server's measured rates belong under.

        Composed from the running placement, the accelerator that is actually
        running and the physical card -- so an MTP rate on a 5090 and an
        ordinary rate on a 3090 are two measurements of two things rather than
        one average of neither.
        """
        with self._lock:
            configuration = self.configuration()
            return measurement_token(self._placement, self.report.plan.accelerator,
                                     card_of(configuration))

    def speculation(self) -> Speculation:
        """What llama.cpp reported about drafted and accepted tokens, if anything.

        Empty for an ordinary run, which is not a missing measurement -- there
        was nothing to draft. Empty too for an accelerated run on a build that
        does not print the counters, and the two are told apart by
        :attr:`Speculation.known` rather than by a zero.
        """
        with self._lock:
            accelerated = self.report.plan.accelerator not in (
                mc_llm_accel.ACCEL_NONE, mc_llm_accel.ACCEL_AUTO)
            if self._log is None or not self._running or not accelerated:
                return Speculation()
            path, offset = self._log
        return read_speculation(_text_since(path, offset, tail=_TIMING_TAIL))

    def describe(self) -> str:
        return self._label(self.configuration())

    def stop(self) -> None:
        with self._lock:
            self._stop_locked("stop requested")

    def _forget_placement_plan(self) -> None:
        """Let the next start re-decide, because this one is no longer running.

        Called wherever the server stops for a reason that was not a change of
        plan -- an emergency eviction, a demotion to system RAM, a shutdown.
        Without it the plan the dead server was placed for stays recorded, and
        :meth:`_boundary_moved` goes on answering "no" about a placement that
        no longer exists.

        This runtime's own baseline always clears (section 8.3: stopping,
        replacing or demoting clears the applicable baseline). The module-level
        one clears only when this runtime is the one it describes -- with two
        servers up, a Creative role stopping is no reason to tell the panel
        that a Spatial role placed under a plan was not.
        """
        mine, self._placed_for = self._placed_for, None
        try:
            import mc_plan

            if mine is None or mc_plan.placed_for() == mine:
                mc_plan.note_placement(None)
        except Exception:
            logger.debug("Model Chain: could not clear the recorded placement plan",
                         exc_info=True)

    def _stop_locked(self, reason: str) -> None:
        # A reply's save still settling is made while the server can still make it
        # (mc_llm_slot_cache.SAVE_SETTLE_SECONDS).
        _save_waiting(getattr(self, "_saved_caches", None), self._process)
        process, self._process = self._process, None
        held = self.report.observed_bytes if self._placement is not None else 0
        said_vision = self._projector is not None
        self._signature, self._identity, self._placement = None, None, None
        self._working = None
        # Section 7: vision residency ends when the server does, and only then.
        # Cleared with the rest of the running process's state rather than by
        # any request, so the next start is asked what it needs rather than
        # inheriting what a dead process happened to hold.
        self._projector = None
        # Cleared with the rest of the running server's identity. A stale
        # accelerator tuple surviving a stop is how a speculative flag comes
        # to be believed about a server that is not running, and the guarantee
        # wanted is the opposite one: no such flag reaches an ordinary start.
        self._accelerator = ()
        self._log = None
        # What re-rolls held of its conversations goes with it (mc_llm_reroll_backup).
        _let_go_of_backups(getattr(self, "_saved_caches", None))
        self._saved_caches = None
        self._video_dir = None
        mc_broker.retire(self.residency_key)
        mc_broker.note_unseen(self.residency_key, 0)
        self._placed_for_a_turn = False
        self._forget_placement_plan()
        if process is None:
            return
        try:
            process.stop()
        except Exception:
            logger.warning("Model Chain: failed to stop llama-server (%s)", reason, exc_info=True)
            return
        logger.info("Model Chain: llama-server stopped — %s%s%s", reason,
                    f", {held / _GB:.1f} GB of VRAM released" if held else "",
                    "; its vision projector is no longer resident" if said_vision else "")

    # -- status ----------------------------------------------------------- #

    def status(self) -> dict:
        """Everything the panel needs about the runtime, and nothing that costs a load."""
        with self._lock:
            configuration = self.configuration()
            return {
                "configured": configuration.configured,
                "has_runtime": configuration.runtime is not None,
                "has_model": configuration.model is not None,
                "running": self._running,
                "model": Path(configuration.model).name if configuration.model else "",
                "quantization": configuration.quantization,
                "device": configuration.device_name or configuration.device,
                "mode": configuration.mode,
                "backend": configuration.backend,
                "sees": configuration.sees,
                # Two answers because they are two facts (section 10): "sees"
                # is whether a compatible projector is known, and this is
                # whether the process that is up has actually loaded it.
                "vision_loaded": self._running and self._projector is not None,
                "placement": self._placement,
                "report": self.report,
                "resident_bytes": self.resident_bytes(),
                "accelerator": self.report.plan.accelerator,
                "memory_priority": configuration.memory_priority,
            }


# --------------------------------------------------------------------------- #
# Role-specific runtimes (design intent sections 9, 10 and 17)
# --------------------------------------------------------------------------- #

OPT_LLM_SLOTS = "model_chain_llm_prompt_caches"

SLOTS_AUTOMATIC = "auto"

SLOT_MODES = (
    (SLOTS_AUTOMATIC, "Automatic — as many as the card has room for once the model fits"),
    ("1", "One — every mode shares a single cache, as before"),
    ("2", "Two"),
    ("3", "Three — a cache each for Conversation, the Krea writer and the Composer"),
    ("4", "Four"),
    ("6", "Six — a cache for every mode that has its own system prompt"),
)
"""How many warm prompt caches llama.cpp keeps (``--parallel``).

Each mode here opens with a different system prompt -- Conversation, Prompt
Studio, MiniMax, the Krea writer, the Spatial Composer -- and with one cache
between them every switch re-reads a prefix the previous one had just cached.
With a cache each, llama.cpp routes an incoming prompt to the slot whose cached
prefix matches best and none of them evicts another. One process, one copy of
the weights, several caches.

The cost is a key/value cache per slot, which is why Automatic is defined the
way it is: see :func:`_slots_that_fit`.
"""

SLOT_CEILING = 8
"""Most caches anybody may ask for. Past this the cache is not the bottleneck."""

OPT_ROLE_PROCESSES = "model_chain_llm_role_processes"

PROCESSES_SHARED = "shared"
PROCESSES_SEPARATE = "separate"

PROCESS_MODES = (
    (PROCESSES_SHARED, "One server — identical roles share it, and its prompt cache"),
    (PROCESSES_SEPARATE, "One each — a server per role even when they are identical"),
)
"""What to do when Creative and Spatial are configured *identically*.

The other half of the memory question, and the half the design intent left
optional (section 10.3). Sharing is right when the memory is tight: one process,
one copy of the weights, one cache. It is wrong when it is not, and a user with
a 32 GB card said so plainly -- two servers on that card both stay warm, and
each keeps its own system prompt, so neither pass ever re-reads the other's.

Section 10.2's handoff cost is the thing being bought off here. Two roles on one
server switch system prompts, and switching system prompts re-reads a prefix
llama.cpp had cached; two servers never do. That is the entire trade, and it is
a memory decision, so it is the user's.
"""

OPT_ROLE_SHARING = "model_chain_llm_role_sharing"

SHARE_AUTO = "auto"
SHARE_TAKE_TURNS = "take_turns"
SHARE_COEXIST = "coexist"

SHARING_MODES = (
    (SHARE_AUTO, "Automatic — take turns on one card, coexist in system RAM"),
    (SHARE_TAKE_TURNS, "Take turns — stop one role's server before starting another's"),
    (SHARE_COEXIST, "Coexist — leave every server running and let them compete"),
)
"""What to do when two roles land in the same memory.

Only reached when roles are configured *differently* and still point at the
same pool: identical configurations share one server outright and have nothing
to decide. Two servers cannot share a process, so "one" here means one at a
time -- the next start stops the others through the release path that already
exists, which is the same mechanism the image side uses and obeys the same
rules. Three roles change nothing about this: whichever of them is about to
start asks the same question of every other server in its pool.

Automatic is not a fourth policy, it is the two above chosen per pool. Two
servers in system RAM coexist happily on a machine with the RAM for them, and
taking turns there would buy a model reload per role switch for nothing. Two
servers on one card are the case the user described as "fighting over what is
left", so that one takes turns. Either can be forced.
"""

POOL_SYSTEM_RAM = "ram"
"""Where the weights live for CPU and Mixed Conservative alike.

Conservative belongs here and not with the card it names: its whole promise is
that no model layer is resident in VRAM, so what two Conservative roles contend
for is system RAM, exactly as two CPU roles do. The card they are pointed at is
holding a context and compute buffers, which is real but is not the thing that
runs a machine out of memory.
"""


def pool(configuration: Config) -> str:
    """Which memory ``configuration`` will actually fill.

    The question the sharing option is asked about, and it is deliberately
    about *weights* rather than about devices. A role on CUDA0 in Conservative
    and a role on the processor are both spending system RAM and neither is
    spending the card, so they are in one pool; a role on CUDA0 in Aggressive is
    in the card's.
    """
    from prompt_master.core.models import (
        CPU_MODE, MIXED_CONSERVATIVE_MODE, normalise_mode)

    mode = normalise_mode(configuration.mode)
    if mode in (CPU_MODE, MIXED_CONSERVATIVE_MODE) or not configuration.uses_cuda_compute:
        return POOL_SYSTEM_RAM
    return f"cuda:{int(configuration.gpu_index)}"


def _process_mode() -> str:
    return mc_broker.resolve(mc_broker.option(OPT_ROLE_PROCESSES, PROCESSES_SHARED),
                             PROCESS_MODES, PROCESSES_SHARED)


def separate_processes() -> bool:
    """Whether identical roles should still get a server each."""
    return _process_mode() == PROCESSES_SEPARATE


def _sharing_mode() -> str:
    return mc_broker.resolve(mc_broker.option(OPT_ROLE_SHARING, SHARE_AUTO),
                             SHARING_MODES, SHARE_AUTO)


def resolved_sharing(where: str, chosen: str = "") -> str:
    """:data:`SHARE_TAKE_TURNS` or :data:`SHARE_COEXIST` for a pool.

    Automatic resolved to one of the two, so that every caller downstream is
    looking at a decision rather than at a policy that still has to be applied.
    """
    picked = chosen or _sharing_mode()
    if picked in (SHARE_TAKE_TURNS, SHARE_COEXIST):
        return picked
    return SHARE_COEXIST if where == POOL_SYSTEM_RAM else SHARE_TAKE_TURNS


def _answering(other, asking: mc_broker.ExecutionDomain) -> bool:
    """Whether ``other`` is in the middle of a reply, as far as the workload lock can say.

    Language-model turns on one processor are serialised by the workload lock,
    and every caller of :meth:`RuntimeRegistry.make_room_for` takes its turn
    before it asks for room -- so a turn on the asking role's own processor is
    the asking role's. A turn on another processor that ``other`` runs on is
    somebody's reply. A server that cannot say where it runs is taken to be
    answering and left up, which costs this start the room and nothing else.
    """
    try:
        theirs = execution_domain(other.configuration())
    except Exception:
        logger.debug("Model Chain: could not tell where another llama-server runs",
                     exc_info=True)
        return True
    return any(found.family == mc_broker.FAMILY_LLM
               and found.domain.conflicts_with(theirs)
               and not found.domain.conflicts_with(asking)
               for found in mc_broker.active_workloads())


class RuntimeRegistry:
    """The llama-servers this installation is running, one per distinct identity.

    Sections 9 and 10. A role asks for its runtime and gets one back; two roles
    whose complete resolved identity matches get the *same* one back, which is
    the whole of "shared-runtime coalescing" -- there is no branch anywhere that
    decides to share, only an identity that turns out to be equal.

    That is why the identity comes from :func:`_identity`, the function that
    already decides when a *single* runtime has to be restarted. The two
    questions are the same question asked from different directions: settings
    that would force a restart are exactly the settings two roles cannot share
    a process across. Keeping one answer for both is what stops the registry
    handing back a server that the next request would immediately replace.

    The registry is also the broker's reclaimer for the LLM family, in place of
    any one runtime, because with two servers up the broker asking one of them
    to give VRAM back would free half of what it asked for and be told it had
    freed all of it.
    """

    def __init__(self):
        self._lock = _RuntimeLock()
        self._runtimes: dict[tuple, Runtime] = {}

    # -- resolution ------------------------------------------------------- #

    def for_role(self, role: str = "", configuration: Config | None = None) -> Runtime:
        """The runtime that serves ``role``, started or not.

        Never starts anything: what comes back is the object that owns that
        role's server, and asking it for a client is what starts one. So this
        is safe to call from a status panel, which is where half the callers
        are.
        """
        import mc_llm_roles

        chosen = mc_llm_roles.named(role)
        configuration = configuration or config(chosen)
        return self._runtime_for(chosen, configuration)

    def _runtime_for(self, role: str, configuration: Config) -> Runtime:
        import mc_llm_roles

        key = self.key_for(role, configuration)
        with self._lock:
            found = self._runtimes.get(key)
            if found is None:
                found = self._instance(key)
                self._runtimes[key] = found
            try:
                found.adopt(role, key)
            except AttributeError:
                logger.debug("Model Chain: %s cannot be told which role it serves",
                             type(found).__name__)
            if role and role not in _roles_of(found):
                try:
                    found.roles = tuple(sorted({*_roles_of(found), role},
                                               key=mc_llm_roles.ROLES.index))
                except AttributeError:
                    # A stand-in for the module singleton -- a test double, or
                    # anything else somebody has substituted. It can still serve
                    # requests; it just cannot be labelled, and labelling is the
                    # least important thing this registry does.
                    logger.debug("Model Chain: %s cannot record which role it serves",
                                 type(found).__name__)
            self._forget_stale(key, role)
            return found

    def _instance(self, key: tuple) -> Runtime:
        """A new runtime, or the module singleton when this is its identity.

        The singleton is not a legacy wart to route around: it is the server
        every mode that is not a role already uses, and an installation with no
        role split resolves every role to exactly its identity. Adopting it
        there is what makes "nothing is configured differently" mean *one*
        llama-server rather than four -- the shared one, plus one per role
        pointing at the same model with the same settings.
        """
        try:
            shared = config()
            if key == _identity(shared, shared.mmproj):
                self._refile_shared(key)
                if not self._holds(runtime):
                    return runtime
        except Exception:
            logger.debug("Model Chain: could not compare the shared runtime identity",
                         exc_info=True)
        return Runtime(residency_key=_residency_key(key))

    def _refile_shared(self, key: tuple) -> None:
        """Drop the entry still filing the shared runtime under a superseded identity.

        The singleton is filed under the installation's identity the first
        time anything asks for it, and the installation's identity moves: a
        backbone switch, a device change in Setup, a different context size.
        The singleton moves with it -- ``client`` restarts it from the settings
        in force -- but the entry that filed it did not, and the next request
        for the new identity then found the singleton "already held" under the
        old one and built a second runtime for the same settings.

        What that cost, from a user's log: Load started the installation's
        llama-server on the card; the MiniMax request that followed resolved
        its server through this registry, got a *new* runtime, and started a
        second llama-server holding a second copy of the same 15.6 GB of
        weights on the same 24 GB card. The two were only ever told apart at
        Unload, which stopped both. In system RAM the second mapping had cost
        nothing -- the OS shares the pages -- which is why it went unnoticed
        until the placement was a card.

        The singleton keeps its residency key across the move, deliberately:
        a running process declared its VRAM under that key and retires it under
        the same one when it stops, and a key changed underneath it would leave
        a phantom line in the register. Every other runtime carries an
        identity-derived key with a digest suffix, so the two never collide.
        """
        for filed, existing in list(self._runtimes.items()):
            if existing is not runtime or filed == key:
                continue
            self._runtimes.pop(filed, None)
            try:
                runtime.forget_filing()
            except AttributeError:
                logger.debug("Model Chain: %s cannot forget its filing",
                             type(runtime).__name__)
            logger.info("Model Chain: the installation's llama-server follows the settings "
                        "now in force — the register files it under them, so a request "
                        "and the Load button drive one server rather than one each")

    def _holds(self, wanted: Runtime) -> bool:
        return any(found is wanted for found in self._runtimes.values())

    def _forget_stale(self, keeping: tuple, role: str) -> None:
        """Drop ``role`` from any other runtime, and forget one nobody wants.

        A role that has just been reconfigured leaves its old identity behind.
        Keeping the entry would keep a stopped server's residency key in the
        register and would make ``all()`` report a runtime nothing can reach.
        A runtime still claimed by another role is left exactly as it is --
        that is the un-sharing case, and the roles that stayed put must not have
        their server taken away because one of them moved.
        """
        if not role:
            return
        for key, existing in list(self._runtimes.items()):
            if key == keeping or role not in _roles_of(existing):
                continue
            existing.roles = tuple(other for other in _roles_of(existing) if other != role)
            if not existing.roles and not _is_running(existing):
                self._runtimes.pop(key, None)

    @staticmethod
    def key_for(role: str, configuration: Config) -> tuple:
        """What this role's runtime is filed under.

        The resolved identity, and the role beside it when the user has asked
        for a server each. Two roles cannot be told apart by an identity that is
        equal by definition, so the only way to give them separate processes is
        to file them separately -- everything downstream then follows, because
        the registry has never decided anything except by this key.
        """
        key = _identity(configuration, configuration.mmproj)
        if role and separate_processes():
            return (*key, role)
        return key

    def shared(self) -> bool:
        """Whether every role currently resolves to one server."""
        import mc_llm_roles

        try:
            keys = {self.key_for(role, config(role)) for role in mc_llm_roles.ROLES}
        except Exception:
            logger.debug("Model Chain: could not compare the role runtimes", exc_info=True)
            return True
        return len(keys) == 1

    def partners(self, role: str) -> tuple:
        """The other roles that resolve to the same server as ``role``.

        Empty for a role with a server of its own, and for the installation
        itself. With three roles "shared" stopped being one yes-or-no answer --
        a Neutralizer sharing the writer's server while the Composer runs on
        the processor is neither all-shared nor all-separate -- and this is
        the question the Setup notice actually needs answered about the role
        somebody is looking at.
        """
        import mc_llm_roles

        chosen = mc_llm_roles.named(role)
        if not chosen:
            return ()
        try:
            mine = self.key_for(chosen, config(chosen))
            return tuple(other for other in mc_llm_roles.others(chosen)
                         if self.key_for(other, config(other)) == mine)
        except Exception:
            logger.debug("Model Chain: could not compare the role runtimes", exc_info=True)
            return ()

    def contending(self) -> str:
        """A pool two roles' servers are both spending, or ``""`` when there is none.

        Empty when the roles coalesce -- one server is not two servers competing
        -- and empty when every server is in a pool of its own, which is the
        arrangement the scenarios companion recommends and which needs no
        policy at all. Counted per *identity* rather than per role: two roles
        sharing one server in system RAM are one server there, and only a
        second distinct server in the same pool makes it a contention. With
        three roles that is the difference between "two pools in use" and
        "nobody is competing" -- a Neutralizer and a writer on one card with
        the Composer on the processor is still two servers fighting for that
        card, and the old answer, which asked whether every role was in the
        same pool, would have said nothing was.
        """
        import mc_llm_roles

        try:
            filed: dict[str, set] = {}
            for role in mc_llm_roles.ROLES:
                configuration = config(role)
                filed.setdefault(pool(configuration), set()).add(
                    self.key_for(role, configuration))
        except Exception:
            logger.debug("Model Chain: could not compare the role pools", exc_info=True)
            return ""
        for where, keys in filed.items():
            if len(keys) > 1:
                return where
        return ""

    def all(self) -> tuple:
        """Every runtime this registry knows about, the shared one included.

        The singleton is unioned in even before any role has asked for it,
        because the broker registers this object as the LLM family's reclaimer
        at import and may ask what is resident long before Creative Mode runs.
        A registry that answered "nothing" then would be telling the image side
        there was VRAM to take that a running llama-server was holding.
        """
        with self._lock:
            found = list(self._runtimes.values())
            if not self._holds(runtime):
                found.append(runtime)
            return tuple(found)

    def running(self, *, card=mc_broker.ANY_CARD) -> tuple:
        """Every running server, or only those executing on ``card``.

        Executing rather than holding: the broker asks this to decide whether
        a CUDA context of ours explains VRAM on a card, and a server with its
        weights in system RAM still has one on the card it names.
        """
        return tuple(found for found in self.all()
                     if _is_running(found) and _executes_on(found, card))

    def forget(self) -> None:
        """Drop every entry. Stops nothing -- for tests and for a settings reset."""
        with self._lock:
            self._runtimes.clear()

    # -- taking turns ----------------------------------------------------- #

    def make_room_for(self, role: str, configuration: Config) -> int:
        """Stop the other roles' servers when they may not coexist with this one.

        Called on the way into a start rather than after one, because the point
        is that the memory is free *before* the next placement is negotiated
        against it -- a negotiation that reads the card while the other role is
        still holding it places this one in the gap, which is the flapping the
        placement rules already exist to prevent.

        Returns bytes released, and does nothing at all in the two cases that
        are not a contention: roles that share a runtime, and roles in different
        pools.

        The shared server asks too (``role`` empty): Conversation, Prompt
        Studio, MiniMax and the external API's prompts all run on it, and a
        policy that let a role stand it down but never the other way round
        left the next shared start to find the memory still taken.
        """
        import mc_llm_roles

        chosen = mc_llm_roles.named(role)
        where = pool(configuration)
        sharing = resolved_sharing(where)
        mine = self.key_for(chosen, configuration)
        if not any(_is_running(other) for other in self.all()
                   if other is not self._runtimes.get(mine)):
            # Nobody else is up: no contention, and no reason to weigh this
            # start against servers that are not there.
            return 0
        if sharing != SHARE_TAKE_TURNS:
            if where == POOL_SYSTEM_RAM and self._runtimes.get(mine) is not None \
                    and _is_running(self._runtimes[mine]):
                # Already up, so nothing is about to load and there is nothing
                # to make room for. Asking anyway would count this server's
                # own model as memory it still needs -- it is in "used"
                # already -- and stand somebody down on every turn.
                return 0
            if where == POOL_SYSTEM_RAM and not self._can_coexist_in_ram(chosen, configuration):
                # Section 11.4. "Coexist" is a preference about *warmth*, not a
                # licence to ignore the host's safety floor -- a second
                # RAM-backed server admitted below it does not run faster, it
                # pages, and takes the desktop with it. So the warm image cache
                # is asked first (inside :meth:`_can_coexist_in_ram`), and only
                # when that is not enough does this become a contention at all.
                if _sharing_mode() == SHARE_COEXIST:
                    logger.warning(
                        "Model Chain: %sanother role's server is in system RAM and the roles "
                        "were asked to coexist, but there is not enough of it left above the "
                        "safety reserve after releasing what warm image cache could be "
                        "released. The other server is being left up; this one may load "
                        "slowly or not at all.",
                        mc_llm_roles.prefix(chosen))
                    return 0
                logger.info("Model Chain: %ssystem RAM cannot safely hold this role's model "
                            "beside the others already there, so they take turns",
                            mc_llm_roles.prefix(chosen))
            else:
                return 0
        asking = execution_domain(configuration)
        who = mc_llm_roles.label(chosen) if chosen else "shared LLM"
        freed = 0
        stood_down = 0
        for other in self.all():
            if other is self._runtimes.get(mine) or not other.running():
                continue
            if not chosen and other is runtime:
                continue  # the shared server, filed under a key it has since left
            serves = _roles_of(other)
            if serves and not [name for name in serves if name != chosen]:
                continue  # this role's own server, under another key
            try:
                # A runtime nobody has claimed is the *shared* one -- the server
                # Conversation, Prompt Studio, MiniMax and LLM Studio all use --
                # and it was being skipped, because "serves no role other than
                # mine" and "serves no role at all" read the same way to the
                # test that used to be here.
                #
                # It is also, routinely, the largest thing on the card. From a
                # user's log: a conversation left a 20 GB server up, and the two
                # roles then took turns in the 11 GB that was left, each getting
                # 25 of 65 layers and four tokens a second, stopping and
                # reloading a model on every switch. Take turns has to mean all
                # of our servers or it does not mean anything.
                elsewhere = next((name for name in serves if name != chosen), "")
                if pool(config(elsewhere)) != where:
                    continue
                reason = f"the {who} runtime needs the same memory"
                if where == POOL_SYSTEM_RAM:
                    # Its memory is system RAM, which release() does not give
                    # back -- see Runtime.give_way. Never in the middle of a
                    # reply somebody is watching arrive.
                    if _answering(other, asking):
                        logger.info("Model Chain: %sthe llama-server in the way is answering "
                                    "a request, so it was left up; this one may not fit",
                                    mc_llm_roles.prefix(chosen))
                        continue
                    given = int(other.give_way(reason) or 0)
                else:
                    given = int(other.release(0, reason) or 0)
                freed += given
                # Counted only when it really went: the line below used to say
                # a server had been stood down when release() had declined.
                if given > 0 or not other.running():
                    stood_down += 1
            except Exception:
                logger.debug("Model Chain: could not stand down the other runtime",
                             exc_info=True)
        if stood_down:
            logger.info("Model Chain: %sstood %d other llama-server(s) down — %.1f GB, "
                        "they are configured for the same memory",
                        mc_llm_roles.prefix(chosen), stood_down, freed / _GB)
        return freed

    def _can_coexist_in_ram(self, role: str, configuration: Config) -> bool:
        """Whether this role's model fits in host RAM beside what is already there.

        Asked only when the sharing policy would otherwise have said "coexist",
        and answered by the same admission path everything else uses: read live
        available memory, and if the demand does not fit above the reserve, ask
        the explicitly managed warm image cache to give ground before deciding
        that two language models are in conflict at all (section 10.8, steps
        1-6).

        True when the demand cannot be sized, which preserves today's
        behaviour. A model whose size cannot be read is not evidence of
        pressure, and inventing pressure would stand a working server down for
        a number nobody has.
        """
        wanted = host_ram_demand(configuration, _requested_placement(configuration, None))
        if wanted <= 0:
            return True
        if mc_broker.host_ram_fits(wanted):
            return True
        admission = mc_broker.admit_host_ram(
            wanted, reason=f"the {role or 'shared'} role's model in system RAM")
        return admission.fits

    # -- the broker's reclaimer, fanned out ------------------------------- #

    def release(self, needed_bytes: int, reason: str = "", *,
                card=mc_broker.ANY_CARD) -> int:
        """Give VRAM back from every eligible runtime until ``needed_bytes`` is covered.

        Ordered by what each is holding, largest first, so the fewest servers
        are stopped for the memory asked for. A request for zero -- which is how
        the broker spells "everything" -- goes to all of them.

        ``card`` narrows "eligible" to runtimes whose reclaimable VRAM is on
        that card (section 7.3). Runtimes on another known card are *absent*
        from the victim set rather than ranked last; processor runtimes are
        absent because they hold no VRAM anywhere; and a runtime whose card
        cannot be resolved is absent too, because a targeted release has to be
        able to show that it helps. Every one of those exclusions is
        invariant I-3 -- a nineteen-gigabyte model on GPU 1 is not a smaller
        answer to a four-gigabyte shortage on GPU 0, it is not an answer at all.
        """
        eligible = [found for found in self.running() if self._may_release(found, card)]
        held = sorted(eligible, key=lambda found: -_held_by(found, card))
        freed = 0
        skipped = [found for found in self.running() if found not in eligible]
        if skipped and not isinstance(card, mc_broker._AnyCard):
            logger.info("Model Chain: %d llama-server(s) were not considered for %s — their "
                        "VRAM is not on %s", len(skipped), reason or "this reclaim",
                        mc_broker.cuda_execution(card).describe() if card is not None
                        else "the requested card")
        for found in held:
            if needed_bytes and freed >= needed_bytes:
                break
            try:
                freed += int(self._ask_release(found, max(needed_bytes - freed, 0),
                                               reason, card) or 0)
            except Exception:
                logger.debug("Model Chain: a runtime could not release", exc_info=True)
        return freed

    @staticmethod
    def _may_release(found, card) -> bool:
        if isinstance(card, mc_broker._AnyCard):
            return True
        asking = getattr(found, "on_card", None)
        if callable(asking):
            try:
                return bool(asking(card))
            except Exception:
                logger.debug("Model Chain: could not ask a runtime which card it is on",
                             exc_info=True)
                return False
        return False

    @staticmethod
    def _ask_release(found, needed: int, reason: str, card):
        if isinstance(card, mc_broker._AnyCard):
            return found.release(needed, reason)
        try:
            return found.release(needed, reason, card=card)
        except TypeError:
            logger.debug("Model Chain: %s cannot take a card-scoped release",
                         type(found).__name__)
            return 0

    def resident_bytes(self, *, card=mc_broker.ANY_CARD) -> int:
        return sum(_held_by(found, card) for found in self.all())

    def release_host_ram(self, needed_bytes: int, reason: str = "") -> int:
        """Stop idle servers until ``needed_bytes`` of system RAM is covered.

        Registered with the broker as the LLM family's host-RAM reclaimer, and
        ordered exactly as :meth:`release` orders its VRAM twin: largest holder
        first, so the fewest servers are stopped for the memory asked for, and
        stopping as soon as the request is covered rather than emptying the
        machine because one pass was short.

        The whole fan-out is skipped while any language model is generating.
        That is section 3.3's word "idle" doing its work: the rule is that an
        image generation outranks an LLM *with nothing to do*, and a reply
        somebody is waiting on is not that.
        """
        if needed_bytes <= 0 or mc_broker.llm_busy():
            return 0

        def held(found) -> int:
            asking = getattr(found, "host_ram_bytes", None)
            if not callable(asking):
                return 0
            try:
                return max(int(asking() or 0), 0)
            except Exception:
                return 0

        candidates = sorted(((held(found), found) for found in self.running()),
                            key=lambda pair: pair[0], reverse=True)
        freed = 0
        stopped = 0
        for size, found in candidates:
            if size <= 0 or freed >= needed_bytes:
                break
            releasing = getattr(found, "release_host_ram", None)
            if not callable(releasing):
                continue
            try:
                given = int(releasing(needed_bytes - freed, reason) or 0)
            except Exception:
                logger.debug("Model Chain: could not stop a runtime for system RAM",
                             exc_info=True)
                continue
            if given > 0:
                freed += given
                stopped += 1
        if stopped:
            logger.info("Model Chain: stopped %d idle llama-server(s) — %.1f GB of system "
                        "RAM given back to %s", stopped, freed / _GB,
                        reason or "the image model")
        return freed

    def host_ram_bytes(self) -> int:
        """System RAM the running servers materially need. See :func:`host_ram_demand`.

        Counted per *GGUF* and not per server, which is the whole of the
        correction. llama.cpp reads a model through ``mmap`` -- deliberately, on
        every placement that is entirely in system RAM, and :func:`no_mapping_flags`
        exists to say which single placement is the exception -- so two servers
        that name one file are two mappings of one set of physical pages. The
        weights are in memory once however many roles are answering from them.

        Summing per server said otherwise, and said it in gigabytes. From a
        user's log, two roles on one 12.5 GB model::

            [Neutralizer] system RAM after this server loaded — 47.3 GB free ...
                          12.5 GB in our language models
            [Creative]    system RAM after this server loaded — 39.1 GB free ...
                          25.0 GB in our language models

        The counter claimed a second 12.5 GB. Free RAM fell by 8.2 GB, and most
        of that is the second server's own KV cache and buffers rather than any
        second copy of the weights -- there was never a second copy to make.
        """
        return sum(self._host_ram_claims().values())

    def _host_ram_claims(self) -> dict[str, int]:
        """Per GGUF, the largest claim any running server makes on system RAM.

        The largest rather than the sum, because the physical thing being
        counted is one set of pages: two servers mapping the whole of a file
        hold that file's size between them, not twice it, and a server that maps
        only part of a file cannot make the whole cost more than the file. The
        answer is therefore bounded by the file, which a sum was not.

        A runtime that cannot say which file it holds is keyed on its own
        identity, so it is counted on its own exactly as it always was. That is
        the direction that over-states, and over-stating a claim only ever costs
        an eviction that was not needed -- never a load the machine could not
        take.
        """
        claims: dict[object, int] = {}
        for found in self.running():
            key, held = self._claim_of(found)
            if held <= 0:
                continue
            claims[key] = max(claims.get(key, 0), held)
        return claims

    @staticmethod
    def _claim_of(found) -> tuple[object, int]:
        """``(what it holds, how much)`` for one runtime, however little it will say.

        Duck-typed in the same shape as everything else the registry asks of a
        runtime, because the test doubles and the real class are both allowed to
        be here. A double that answers only ``host_ram_bytes`` is keyed on
        ``id`` -- its claim shares with nothing, which is what summing already
        assumed about every server.
        """
        asking = getattr(found, "host_ram_claim", None)
        if callable(asking):
            try:
                key, held = asking()
                held = max(int(held or 0), 0)
                return (key or id(found)), held
            except Exception:
                logger.debug("Model Chain: could not read a runtime's host-RAM claim",
                             exc_info=True)
                return id(found), 0

        asking = getattr(found, "host_ram_bytes", None)
        if not callable(asking):
            return id(found), 0
        try:
            return id(found), max(int(asking() or 0), 0)
        except Exception:
            logger.debug("Model Chain: could not read a runtime's host-RAM demand",
                         exc_info=True)
            return id(found), 0

    def mapped_host_ram_bytes(self, model: str | None, *, excluding=None) -> int:
        """How much of ``model`` a running server already has in system RAM.

        The question a *start* has to ask before it asks for room. Weights another
        server has already mapped are memory that is already spent: mapping them a
        second time allocates nothing, so asking the machine to find room for them
        again is asking it for memory it has, and being told no.

        ``excluding`` leaves a runtime out of the answer -- the one that is about
        to start, which must not be allowed to count its own previous mapping as
        somebody else's and conclude it needs nothing.

        That exclusion is about correctness and not about locks, which is worth
        saying because it looks like the other thing. ``_admit_host_ram`` runs
        inside ``_launch``'s ``with self._lock``, and the lock is an ``RLock``,
        so a starting runtime asking itself would succeed and answer with its
        own outgoing mapping -- a restart in place would then ask the machine
        for nothing at all. Sibling locks are taken with
        :data:`HOST_RAM_READ_TIMEOUT`, so a busy one costs a second and answers
        "nothing" rather than holding up a start.
        """
        key = mapped_key(model)
        if not key:
            return 0
        largest = 0
        for found in self.running():
            if excluding is not None and found is excluding:
                continue
            held_key, held = self._claim_of(found)
            if held_key == key and held > largest:
                largest = held
        return largest

    def describe(self) -> str:
        import mc_llm_roles

        live = self.running()
        if not live:
            return "the LLM"
        if len(live) == 1 and not live[0].roles:
            return live[0].describe()
        return " and ".join(
            f"{mc_llm_roles.describe(_roles_of(found)) if _roles_of(found) else 'the'} LLM"
            for found in live)


def _roles_of(found) -> tuple:
    """Which roles ``found`` serves, for an object that may not be a Runtime.

    ``mc_llm_runtime.runtime`` is a module-level name, and a module-level name
    is something callers substitute -- a test double stands in for it in several
    files here, and anything that does so is under no obligation to grow the
    attributes this registry added. Every question the registry asks of the
    objects it holds goes through one of these three helpers, so a stand-in
    degrades to "serves nobody in particular, holds nothing, is not running"
    rather than raising into a generation.
    """
    return tuple(getattr(found, "roles", ()) or ())


def _is_running(found) -> bool:
    try:
        return bool(found.running())
    except Exception:
        logger.debug("Model Chain: could not ask a runtime whether it is up", exc_info=True)
        return False


def _executes_on(found, card) -> bool:
    """Whether ``found`` issues CUDA work on ``card``.

    Execution, not residency -- so a Mixed Conservative server with every
    weight in system RAM counts here for the card it names. That is what makes
    the CUDA-context allowance in :func:`mc_broker.unaccounted_bytes` land on
    the right card, and what stops GPU 0's status hiding a gigabyte as "our own
    LLM context" for a process that is entirely on GPU 1 (section 7.6, T21).
    """
    if isinstance(card, mc_broker._AnyCard):
        return True
    try:
        settings = found.configuration()
        if not settings.uses_cuda_compute:
            return False
        mine = getattr(found, "_card", None)
        if mine is None:
            mine = card_of(settings)
    except Exception:
        logger.debug("Model Chain: could not ask a runtime which card it uses", exc_info=True)
        return False
    if mine is None or card is None:
        return False
    return int(mine) == int(card)


def _held_by(found, card=mc_broker.ANY_CARD) -> int:
    try:
        if isinstance(card, mc_broker._AnyCard):
            return max(int(found.resident_bytes() or 0), 0)
        return max(int(found.resident_bytes(card=card) or 0), 0)
    except TypeError:
        # A stand-in that predates card filtering. Answering with its
        # machine-wide total under one card's heading is exactly the mistake
        # this parameter exists to prevent, so it answers nothing instead.
        logger.debug("Model Chain: %s cannot report residency for one card",
                     type(found).__name__)
        return 0
    except Exception:
        logger.debug("Model Chain: could not ask a runtime what it holds", exc_info=True)
        return 0


def _residency_key(identity: tuple) -> str:
    """One register key per distinct runtime.

    Hashed rather than spelled out because the identity carries absolute paths,
    and a register the panel prints is not the place for somebody's model
    directory. Stable within a session, which is all the register needs.
    """
    import hashlib

    digest = hashlib.blake2b(repr(identity).encode("utf-8"), digest_size=6).hexdigest()
    return f"{RESIDENCY_KEY}:{digest}"


runtime = Runtime()
"""The single managed server. One process per WebUI, as the standalone app had
one per window: llama.cpp serialises requests within a process anyway, and two
would double the VRAM for no concurrency the broker would allow to be used."""

registry = RuntimeRegistry()
"""Every managed llama-server, by identity. See :class:`RuntimeRegistry`."""

mc_broker.register_reclaimer(mc_broker.FAMILY_LLM, registry)


def shutdown() -> None:
    """Stop every llama-server this extension started. Never raises.

    *Every* one, not the shared singleton: an installation with the Creative
    and Spatial roles split has two servers up, and a shutdown that stopped one
    of them left the other holding twenty gigabytes with nothing left in the
    process that knew about it.

    The stray sweep after it is the belt to that pair of braces. A server whose
    Python handle was lost -- a reload, an exception during a start, an
    extension update in place -- is not in the registry to be stopped and is
    still very much running, and it is recognisable in the process list by the
    ``--alias`` every one of ours carries. See :func:`strays`.
    """
    for found in registry.all():
        try:
            found.stop()
        except Exception:
            logger.warning("Model Chain: failed to stop %s", found.describe(), exc_info=True)
    try:
        stopped, freed = release_strays()
    except Exception:
        logger.debug("Model Chain: the stray sweep failed during shutdown", exc_info=True)
        return
    if stopped:
        logger.info("Model Chain: stopped %d llama-server process%s on shutdown, releasing "
                    "%.1f GB", stopped, "" if stopped == 1 else "es", freed / _GB)


_shutdown_registered = False
_shutdown_lock = threading.Lock()


def stop_on_exit() -> None:
    """Arrange for the servers to be stopped when this process ends.

    The reported symptom: *"if I kill the webui process, there tends to be
    llama-server.exe running on my system."* Three different exits, and the
    extension was covered for none of them.

    ``on_script_unloaded`` is Forge asking an extension to tidy up, and it does
    not fire when somebody closes the window or kills the process -- so it was
    the one exit already handled and the one exit nobody performs.

    ``atexit`` covers the ordinary ones: the interpreter finishing, and Ctrl+C
    unwinding out of the top of it. It is registered once, from the first thing
    that touches the runtime, rather than at import -- an installation that
    never starts a language model should not register a hook to stop one.

    The hard kill is the third, and no handler inside a process that is being
    killed can run at all. That one is answered where the child is started
    instead -- see :func:`_die_with_us`.
    """
    global _shutdown_registered

    with _shutdown_lock:
        if _shutdown_registered:
            return
        _shutdown_registered = True
    import atexit

    atexit.register(_at_exit)
    for name in ("SIGTERM", "SIGINT"):
        _relay_signal(name)


def _at_exit() -> None:
    """``shutdown``, with every failure swallowed. Nothing may raise here."""
    try:
        shutdown()
    except Exception:
        logger.debug("Model Chain: the shutdown hook failed", exc_info=True)


def _relay_signal(name: str) -> None:
    """Stop the servers on ``name``, then do whatever was going to happen.

    Chained rather than replaced: the WebUI installs its own handlers and a
    handler of ours that swallowed the signal would leave a window nobody can
    close. What this adds is a stop in front of whatever was already there.

    Only from the main thread, because that is the only one Python will let
    install a handler, and only where the signal exists.
    """
    import signal

    number = getattr(signal, name, None)
    if number is None:
        return
    try:
        previous = signal.getsignal(number)
    except (OSError, ValueError):
        return

    def handler(received, frame):
        _at_exit()
        if callable(previous) and previous not in (signal.SIG_IGN, signal.SIG_DFL):
            previous(received, frame)
        elif previous == signal.SIG_DFL:
            signal.signal(received, signal.SIG_DFL)
            signal.raise_signal(received)

    try:
        signal.signal(number, handler)
    except (OSError, ValueError):
        # Not the main thread, or a platform without it. The atexit hook and
        # the job object below both still apply.
        logger.debug("Model Chain: could not chain the %s handler", name, exc_info=True)


# --------------------------------------------------------------------------- #
# Servers this extension started and no longer owns
# --------------------------------------------------------------------------- #

SERVER_ALIAS = "prompt-master"
"""``--alias`` on every llama-server this extension starts.

It is set in ``prompt_master/inference/llama_process.py``, which is vendored
and not ours to edit, so the value is restated here and a test asserts the two
still agree. It is what makes one of these processes recognisable as ours in a
process list, which is the whole of how a stray is found.
"""


def _discard(process, reason: str) -> None:
    """Stop a server this module is about to lose its handle to.

    Never raises: every caller is already on a failure path and has something
    more useful to report than the failure of the cleanup. What it must not do
    is return without trying, because the handle is gone after this and nothing
    will ever be able to try again.
    """
    try:
        process.stop()
    except Exception:
        logger.warning("Model Chain: could not stop llama-server after %s; it may still be "
                       "running and holding VRAM", reason, exc_info=True)


def _own_pid() -> int:
    """The shared runtime's server pid, or 0. See :func:`_own_pids`."""
    return _pid_of(runtime)


def _pid_of(found) -> int:
    process = getattr(found, "_process", None)
    inner = getattr(process, "process", None) if process is not None else None
    return int(getattr(inner, "pid", 0) or 0)


def _own_pids() -> set:
    """Every llama-server pid this WebUI started, across every runtime.

    A stray is a server nothing here has a handle to. Asking only the shared
    runtime made that definition wrong the moment a role could have a server of
    its own: two perfectly live role servers answered to nobody's handle as far
    as this function was concerned, so Unload reported them as strays and killed
    them -- and any future sweep would have done the same mid-generation.
    """
    pids = {_pid_of(runtime)}
    try:
        pids.update(_pid_of(found) for found in registry.all())
    except Exception:
        logger.debug("Model Chain: could not enumerate the runtimes' server pids",
                     exc_info=True)
    return {pid for pid in pids if pid}


def strays() -> list[int]:
    """llama-server processes carrying our alias that this WebUI does not own.

    A stray is what is left when a server outlives the thing that started it:
    the WebUI was killed rather than closed, a start failed in a way that lost
    the handle, or a previous version of this extension dropped one. It is
    started in its own process group and with no console window, so it survives
    its parent and is invisible outside Task Manager -- and it is still holding
    a CUDA context and a model's worth of weights. What that looks like from
    the tab is a card with no free VRAM, a chip reading "Unloaded", and an
    Unload button that truthfully reports it has nothing to stop.

    Never raises, and returns nothing rather than guessing when the process
    list cannot be read: psutil may be absent, and a process belonging to
    another user answers ``AccessDenied`` rather than a command line.
    """
    try:
        import psutil
    except Exception:
        logger.debug("Model Chain: psutil is not available, so strays cannot be looked for",
                     exc_info=True)
        return []

    ours = _own_pids()
    found: list[int] = []
    try:
        for process in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                if process.info["pid"] in ours or process.info["pid"] == os.getpid():
                    continue
                name = (process.info.get("name") or "").casefold()
                if "llama-server" not in name:
                    continue
                command = process.info.get("cmdline") or []
                # The alias has to be the *value* of --alias rather than a word
                # somewhere on the line, so that a path which happens to
                # contain it cannot make somebody else's server look like ours.
                if SERVER_ALIAS not in _alias_of(command):
                    continue
                found.append(int(process.info["pid"]))
            except Exception:
                continue
    except Exception:
        logger.debug("Model Chain: could not read the process list", exc_info=True)
        return []
    return found


def _alias_of(command) -> str:
    """The ``--alias`` argument on a command line, or ""."""
    arguments = [str(part) for part in (command or [])]
    for position, part in enumerate(arguments[:-1]):
        if part == "--alias":
            return arguments[position + 1]
    return ""


def release_strays() -> tuple[int, int]:
    """Stop every stray, and say how many and how much VRAM came back.

    Deliberately not automatic. Two WebUIs sharing one card would each see the
    other's server as a stray, and a startup that quietly killed it would be a
    worse bug than the one this fixes. So it runs from Unload, where somebody
    has asked for their VRAM back and this is the only remaining thing holding
    it.
    """
    pids = strays()
    if not pids:
        return 0, 0
    try:
        import psutil
    except Exception:
        return 0, 0

    before = mc_broker.free_vram_bytes()
    stopped = 0
    for pid in pids:
        try:
            process = psutil.Process(pid)
            process.terminate()
            try:
                process.wait(10)
            except Exception:
                process.kill()
                process.wait(5)
            stopped += 1
        except Exception:
            logger.warning("Model Chain: could not stop the stray llama-server at pid %s", pid,
                           exc_info=True)
    freed = max(mc_broker.free_vram_bytes() - before, 0)
    if stopped:
        logger.info("Model Chain: stopped %d stray llama-server process(es)%s", stopped,
                    f", {freed / _GB:.1f} GB of VRAM released" if freed else "")
    return stopped, freed
