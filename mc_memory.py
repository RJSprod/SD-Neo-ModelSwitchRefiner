"""Model residency and cache management for the Model Chain extension.

Design principle (section 4.1): VRAM-FIRST, DEMOTE ONLY UNDER PRESSURE.
The residency cascade is VRAM -> system RAM -> disk, and it is demand driven
rather than a fixed evict-on-switch rule.


How this maps onto Forge Neo
----------------------------
Forge Neo keeps exactly one checkpoint in ``sd_models.model_data.sd_model``, and
``forge_model_reload()`` unconditionally calls ``memory_management.unload_all_models()``
and drops its reference before loading a new checkpoint from disk. Section 4.4
forbids reimplementing offload logic or moving raw state dicts between devices,
so we do not fight that path -- we cooperate with it:

* ``unload_all_models()`` calls ``ModelPatcher.detach()``, which moves weights to
  the patcher's *offload device* (system RAM). It does not free them. The only
  reason a checkpoint normally disappears from RAM is that ``forge_model_reload()``
  drops the last Python reference to it and the garbage collector reclaims it.

* So keeping a checkpoint resident in system RAM is exactly a matter of holding
  a reference to its ``sd_model`` across the switch. That is what this cache is.

* Restoring a cached checkpoint is then a pointer swap: put the object back into
  ``model_data``, set ``forge_hash`` to match ``forge_loading_parameters``, and the
  next ``forge_model_reload()`` returns early instead of touching the disk. No
  ``unload_all_models()`` runs on that path, so the *incoming* model is brought
  back to VRAM lazily by ``memory_management.load_models_gpu()``, which evicts the
  outgoing one only if the VRAM is actually needed. That is the demand-driven
  cascade section 4.2 asks for, implemented entirely through host entry points.

One consequence is worth stating plainly: the very first load of a checkpoint has
to go through ``forge_model_reload()``, and that host function unloads everything
before it loads. A cold first switch therefore always demotes the outgoing model
to RAM even when both models would have fit in VRAM together. Every subsequent
switch between two cached checkpoints is a warm pointer swap with demand-driven
VRAM eviction, which is where the "both models stay hot in VRAM" behaviour and
the measurable speedup over a disk reload come from.


Forward compatibility (section 4.3)
-----------------------------------
The two-slot limit lives behind ``ensure_resident()`` / ``get_model()`` and is a
private detail of this module. ``model_chain.py`` never assumes a slot count, so
swapping ``_Cache`` for an LRU pool of 3+ models needs no change to the
orchestration code -- only ``_MAX_SLOTS`` and ``_Cache.admit()``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field

import mc_log_privacy
import mc_lora


LOG_TIME_FORMAT = "%H:%M:%S"
"""Wall clock, to the millisecond -- see :class:`_Timestamped`."""


class _Timestamped(logging.Filter):
    """Stamps the time of day into every line this extension writes.

    The host's console handler prints the message, the module and the level and
    no clock at all, which is fine for a line that says what happened and
    useless for a line that says how long something took. Half of what this
    extension logs is the second kind: a plan and the budget it implies, a
    placement and the reason for it, a phase peak against the reserve that was
    meant to cover it. Reading those in order tells you what the extension
    decided; reading them against a clock tells you what it cost, and lets a
    console log be lined up with llama-server's own log, with a profiler, or
    with what Task Manager was showing at the time.

    Done here rather than at the two hundred and eighty-odd call sites, and
    done on the *formatted* message rather than the format string, because one
    of those call sites passes its whole sentence through ``%s`` -- so a filter
    that only rewrote ``record.msg`` would leave exactly one line unstamped,
    which is the sort of gap somebody eventually spends an afternoon on.

    Formatting the message here costs the laziness ``logging`` normally offers,
    and costs it only on records that are actually being emitted: a filter runs
    after the level check, so a suppressed ``debug`` call still never builds its
    string.

    The prefix is kept inside the extension's own name rather than in front of
    it -- ``Model Chain [10:14:07.912]: ...`` -- so that a log somebody greps
    for ``Model Chain:`` still finds every line it used to.
    """

    PREFIX = "Model Chain"

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            when = time.strftime(LOG_TIME_FORMAT, time.localtime(record.created))
            when = f"{when}.{int(record.msecs):03d}"
            message = record.getMessage()
            if message.startswith(f"{self.PREFIX}: "):
                message = (f"{self.PREFIX} [{when}]: "
                           f"{message[len(self.PREFIX) + 2:]}")
            else:
                # A line from somewhere that does not use the house prefix. It
                # still gets a clock, because a log with a hole in it is worse
                # than one with an odd-looking line in it.
                message = f"[{when}] {message}"
            record.msg = message
            record.args = ()
        except Exception:
            # A logger that raises while logging takes the caller with it, and
            # the caller is usually in the middle of a generation. An unstamped
            # line is a complete answer to that.
            pass
        return True


def _make_logger() -> logging.Logger:
    """Console logger using the host's Rich formatting, with a clock on it.

    ``logging.getLogger`` alone yields a logger with no handler, so every
    diagnostic this extension emits would be swallowed -- including the cache
    decisions that explain why a switch was slow. ``setup_logger`` attaches the
    same handler the host's own modules use.

    The filter goes on the *logger*, not on a handler, which is what makes one
    call here cover every module: they all reach this same object through
    ``logging.getLogger("model_chain")``, which is why each of them carries the
    note that the handler is attached once, here.
    """
    log = logging.getLogger("model_chain")
    try:
        from backend.logging import setup_logger

        setup_logger(log)
    except Exception:
        log.setLevel(logging.INFO)
    # No path on this machine reaches a handler, whatever a line says: the
    # user's rule, held by mc_log_privacy. Before the clock, so the stamped
    # message is the redacted one.
    mc_log_privacy.install(log)
    if not any(isinstance(existing, _Timestamped) for existing in log.filters):
        log.addFilter(_Timestamped())
    return log


logger = _make_logger()

_model_lock = threading.RLock()
"""Serialises this module's own model movement.

Everything here normally runs on the generation thread, one call at a time. The
background Stage 1 preload is the exception, so every entry point that moves or
reassigns weights takes this lock and the preload holds it for its whole run.
Re-entrant because the preload calls several of those entry points itself.
"""

OPT_PIN_ENCODERS = "model_chain_pin_stage1_encoders"
OPT_PRELOAD = "model_chain_preload_stage1"
OPT_PRESERVE_LORA = "model_chain_preserve_lora"
OPT_VRAM_RESERVE = "model_chain_vram_reserve_gb"
OPT_WARM_STAGE_2 = "model_chain_warm_stage_2"

OPT_RESTORE_ENCODERS = "model_chain_restore_encoders"
"""Whether a warm-up moves Stage 1's text encoder and VAE back onto the card.

Off, a warm-up moves the diffusion model and leaves the text encoder and the
VAE wherever the host put them -- in system RAM once the host's sampler has
pushed them off to make room for a batch's activations -- and the host loads
them again when a new prompt has to be encoded or a latent decoded. On, the
warm-up moves everything back, which is what it did before this setting
existed: a pass at a batch size above one then pushes the encoder off again
before its first step, and every generation pays the move twice.
"""

RESTORE_ENCODERS_DEFAULT = False

WARM_EVERYTHING = ("unet", "clip", "vae")
WARM_DIFFUSION = ("unet",)

PRELOAD_DEFAULT = False
"""Off by default: the preload is the one mechanism here that leaves the
generation thread, and moving weights off it has proved able to break a
generation outright rather than merely slow one down.

It is also the least valuable of the three. Pinning and the VRAM sizing remove
work; the preload only moves the same work earlier, so the cost of having it
wrong is out of all proportion to the benefit of having it right. Opt in per
machine, once it is known to be safe there.

What changed since that judgement was made is the *failure* behaviour, not the
success behaviour: a preload that goes wrong now falls back to the host's
synchronous load path, and two consecutive failures take the feature out for the
rest of the session rather than letting it fail on every generation. The default
stays off regardless -- a machine where it misbehaves still loses more than a
machine where it is off gains."""


def option(name: str, default):
    """Read one of this extension's settings, falling back before the UI exists.

    Settings registered through ``on_ui_settings`` are absent from ``opts``
    during early imports and in tests, and a missing setting must not change
    behaviour -- so the default is the documented behaviour, not a disabled one.
    """
    try:
        from modules import shared

        value = getattr(shared.opts, name, None)
    except Exception:
        return default
    return default if value is None else value

_MAX_SLOTS = 2
"""v1 holds Model A and Model B. See the forward-compatibility note above."""

_GB = 1024**3

VRAM_HEADROOM_BYTES = 1 * _GB
"""Baseline spare VRAM kept free for activations when judging whether two models fit."""

VRAM_HEADROOM_PER_MEGAPIXEL = 0.75 * _GB
"""Additional activation allowance per megapixel of output.

A flat allowance badly under-estimates a large pass: attention activations grow
with pixel count, so a 2048x2048 refine needs several times what 1024x1024
does. Getting this wrong is not a graceful failure -- on Windows the driver
silently spills the overflow to system RAM over PCIe, and sampling drops from
sub-second to tens of seconds per step with no error to explain it.
"""

VRAM_MODEL_OVERHEAD_FRACTION = 0.15
"""How much larger a model is in VRAM than its file is on disk.

``file_size_bytes`` measures the checkpoint on disk, but that is a floor, not
the resident footprint: weights stored below the compute dtype are widened on
load, and LoRA patches and the parameter bookkeeping the patcher keeps alongside
them are not in the file at all.

Under-estimating here is what produces the ``Unloaded partially`` lines in the
log immediately before a UNet load. ``free_memory`` hits our target and stops,
the target turns out to be short, and the host then makes up the difference the
expensive way -- unloading in chunks *while* it loads, which is the slow path
this module exists to avoid. Two measured chains were short by 11% and 14% of
model size, so the correction is proportional to the model rather than flat.

Over-estimating is much cheaper than under-estimating: it evicts a model that
might have fitted, and that model is still warm in the RAM cache.
"""


PEAK_MARGIN = 1.15
"""Safety factor on an observed activation peak before it is trusted as a reserve.

A peak is the largest thing that happened, not the largest thing that can
happen: a different sampler, a ControlNet unit or one more image in the batch
all push past it. The margin is the difference between "what we saw" and "what
we are prepared to be surprised by".
"""

MAX_LEARNED_BYTES_PER_MEGAPIXEL = 2.0 * VRAM_HEADROOM_PER_MEGAPIXEL
"""Ceiling on the learned activation rate.

An observation is ``peak allocation - weights resident at the end of the pass``,
and during a Model Chain generation weights move constantly, so anything that
left the card during the window is counted as activations. The reading is
therefore biased high by construction, and only bounded by how much moved.

The bound has to be *scale-free*, which an earlier version of this was not. It
capped the learned rate at a multiple of the static estimate for the pass that
produced it -- but the static estimate is mostly a flat 1 GB, so dividing it by
a small pass's megapixels let a 512x512 observation authorise 15 GB per
megapixel, which then applied to every larger pass for the rest of the session.
One real log reached 7.4 GB/megapixel against an a-priori 0.75, and the reserve
that produced (10.4 GB for a 1280x960 pass) was larger than the model it was
protecting. Expressing the ceiling in the same units as the a-priori rate is
what makes it independent of where it was learned.
"""

MAX_RESERVE_FRACTION = 0.25
"""Most of the card a *learned* reserve may claim.

The second half of the same guard. A manual reserve is the user's decision and
Forge's own reservation is the host's, so neither is clamped -- but nothing
inferred from a measurement should be able to quietly annex half the card.
"""


def vram_headroom_bytes(width: int = 0, height: int = 0, batch: int = 1) -> int:
    """VRAM to keep free for a pass at the given size and batch.

    ``batch`` multiplies the pixel count, because that is what it multiplies in
    the sampler: every image in a batch carries its own latents, its own
    attention buffers and its own residual stream, and they are all live at the
    same moment. A reserve sized for one image and spent on five is short by
    four images' worth.

    Not hypothetical. On a 24 GB card holding a 17.8 GB checkpoint, a batch of
    five needed 2.8 GB of activations where the reserve had allowed for one
    image's 0.6 GB -- and the difference was very nearly exactly the 1.4 GB a
    llama-server was holding under a promise the plan had made it. The
    generation died before its first step.

    Five floors, and the largest of them wins:

    * the static estimate below, which scales with pixel count,
    * the largest activation peak actually observed this session, plus a margin,
    * the user's manual reserve, if they set one,
    * whatever Forge has already reserved for its own inference,
    * what the host took back from the last preload, which is the only one of
      the five measured in the units the host's own eviction is decided in.

    Taking the maximum rather than a sum is the point. Each is an answer to the
    same question -- how much has to stay free for this pass to run without the
    driver spilling into system memory -- so the strongest answer is the useful
    one, and none of them may be undercut by the others.
    """
    return int(max(_static_headroom_bytes(width, height, batch),
                   _observed_headroom_bytes(width, height, batch),
                   manual_reserve_bytes(),
                   host_reserved_bytes(),
                   reclaimed_headroom_bytes()))


def _batched_megapixels(width: int, height: int, batch: int = 1) -> float:
    """Pixels in flight at once, in megapixels. Zero when the size is unknown."""
    if width <= 0 or height <= 0:
        return 0.0
    return (width * height) / 1_000_000 * max(int(batch or 1), 1)


def _static_headroom_bytes(width: int, height: int, batch: int = 1) -> int:
    """The a-priori estimate, from pass size alone."""
    megapixels = _batched_megapixels(width, height, batch)
    if megapixels <= 0:
        return int(VRAM_HEADROOM_BYTES)

    return int(VRAM_HEADROOM_BYTES + VRAM_HEADROOM_PER_MEGAPIXEL * max(megapixels - 1.0, 0.0))


def manual_reserve_bytes() -> int:
    """The user's minimum-VRAM-reserve setting, if they set one.

    Speculative warming may never eat into this, which is the whole reason the
    setting exists: automatic sizing is an estimate, and a user who knows their
    workload needs a way to say so that an estimate cannot argue with.
    """
    try:
        configured = float(option(OPT_VRAM_RESERVE, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0
    return int(max(configured, 0.0) * _GB)


def host_reserved_bytes() -> int:
    """VRAM Forge has already set aside for its own inference.

    Forge Neo exposes this under more than one name depending on build -- the
    "GPU Weights" slider becomes ``current_inference_memory``, and there are
    ``minimum_inference_memory()`` and ``extra_reserved_memory()`` helpers. The
    largest figure any of them reports is taken, because the failure mode is
    asymmetric: reserving more than the host asked for costs an eviction, and
    reserving less silently cancels a reservation the user made in the host's
    own settings.
    """
    try:
        from backend import memory_management
    except Exception:
        return 0

    reserved = 0
    for name in ("minimum_inference_memory", "extra_reserved_memory", "current_inference_memory"):
        source = getattr(memory_management, name, None)
        try:
            value = int(source() if callable(source) else source)
        except Exception:
            continue
        reserved = max(reserved, value)

    return max(reserved, 0)


def host_release() -> str:
    """The Forge build this is running against, or "" when it will not say.

    ``modules_forge.forge_version`` carries ``version`` ("neo") and ``release``
    (a number the maintainer bumps). It is the only thing the host publishes
    about itself that changes when its *behaviour* does, and the one place that
    matters is the measured-weights store: a checkpoint's file is proof that the
    file has not changed, and proof of nothing else. The same bytes can land on
    the card at a different size after a host update -- a quantisation format
    the previous build did not recognise, a layer type it used to widen -- and a
    plan built from the old measurement then reserves for a model that no longer
    exists.

    So this is deliberately *not* a compatibility layer and must not become one.
    Nothing branches on the number. It is a cache key, and the only property
    asked of it is that it changes when the host does; an empty answer keys as
    "a host that would not say", which is stable and therefore still safe to
    cache under.
    """
    try:
        from modules_forge import forge_version
    except Exception:
        return ""

    parts = []
    for name in ("version", "release"):
        try:
            value = str(getattr(forge_version, name, "") or "").strip()
        except Exception:
            continue
        if value:
            parts.append(value)
    return "-".join(parts)


# -- observed activation peaks --------------------------------------------- #
#
# The static estimate is a starting heuristic and was always documented as one.
# It cannot know the sampler, the batch size, or what else is hooked into the
# UNet on this machine. Watching what passes actually cost is how automatic mode
# stops being a guess.
#
# Only ever upward: the running figure is a maximum, not an average. A pass that
# happened to be cheap is not evidence that the next one will be, and the cost
# of an under-reserve -- the driver spilling into system RAM, sampling dropping
# from sub-second to tens of seconds per step, with no error to explain it -- is
# far worse than the cost of one unnecessary eviction.

_peak_bytes_per_megapixel = 0.0
_peak_observations = 0


def begin_pass_observation() -> None:
    """Start a measurement window for the pass about to run."""
    try:
        import torch

        from backend import memory_management

        torch.cuda.reset_peak_memory_stats(memory_management.get_torch_device())
    except Exception:
        pass


def observe_activation_peak(width: int, height: int, stage: str = "", batch: int = 1) -> int:
    """Fold the pass that just ran into the automatic reserve estimate.

    What is measured is the peak allocation minus the weights resident at the
    end of the pass, which is an estimate of the activations rather than a
    reading of them -- there is no host API that separates the two. It is used
    only as a *floor* on the reserve and only when it exceeds the static
    estimate, so an under-reading changes nothing and an over-reading is capped.

    The window opens with :func:`begin_pass_observation` before the generation,
    and for a Stage 1 pass is opened again at its first sampling step by
    :mod:`mc_working_vram`, so weights that left the card before sampling no
    longer count as activations there; what the sampling and the decode
    allocate still does.

    Returns the bytes-per-megapixel figure now in force, or 0 if nothing could
    be measured.
    """
    global _peak_bytes_per_megapixel, _peak_observations

    if width <= 0 or height <= 0:
        return 0

    try:
        import torch

        from backend import memory_management

        device = memory_management.get_torch_device()
        peak = int(torch.cuda.max_memory_allocated(device))
    except Exception:
        return 0

    if peak <= 0:
        return 0

    weights = _all_resident_bytes()
    # Divided by the batch as well as the size, so what is learned is the cost
    # of *one* image at this resolution. Without that, a batch of five would
    # teach the estimator a per-megapixel figure five times too large, and every
    # single-image generation afterwards would reserve for a batch nobody asked
    # for -- and squeeze the language model off the card to do it.
    megapixels = max(_batched_megapixels(width, height, batch), 0.05)
    per_megapixel = max(peak - weights, 0) / megapixels
    per_megapixel = min(per_megapixel, MAX_LEARNED_BYTES_PER_MEGAPIXEL)

    _peak_observations += 1
    if per_megapixel > _peak_bytes_per_megapixel:
        _peak_bytes_per_megapixel = per_megapixel
        logger.debug(
            "Model Chain: observed %.2f GB of activations for a %dx%d %s pass at batch %d; "
            "the automatic VRAM reserve now allows for it",
            (peak - weights) / _GB,
            width,
            height,
            stage or "generation",
            max(int(batch or 1), 1),
        )

    _report_pass_peak(stage, peak)
    return int(_peak_bytes_per_megapixel)


def _report_pass_peak(stage: str, peak: int) -> None:
    """Tell the plan what the pass really cost, so a wrong reserve is visible.

    The one thing the extension could not see before. When an estimate is short
    the failure does not come back through any of this module's own paths --
    the host's allocator spills, or a VRAM guard in another extension stops the
    generation at ``unet-forward`` and reports it in its own words. Either way
    nothing here noticed, and the panel went on claiming a budget that had just
    been exceeded.

    Comparing the measured peak with what the plan protected is how that
    becomes a recorded miss rather than somebody else's warning.
    """
    try:
        import mc_plan

        mc_plan.check_observed(stage or "the pass", int(peak))
    except Exception:
        logger.debug("Model Chain: could not report the pass peak", exc_info=True)


def _observed_headroom_bytes(width: int, height: int, batch: int = 1) -> int:
    """What the observed peaks say this pass needs free, or 0 before any."""
    megapixels = _batched_megapixels(width, height, batch)
    if _peak_bytes_per_megapixel <= 0 or megapixels <= 0:
        return 0

    estimate = _peak_bytes_per_megapixel * max(megapixels, 0.05) * PEAK_MARGIN

    total = total_vram_bytes()
    if total > 0:
        estimate = min(estimate, total * MAX_RESERVE_FRACTION)

    return int(estimate)


def observed_peaks() -> tuple[int, int]:
    """Bytes-per-megapixel currently in force, and how many passes fed it."""
    return int(_peak_bytes_per_megapixel), _peak_observations


_reclaimed_bytes = 0
"""How much of a finished preload the host took back during the pass that followed.

The one activation figure that is measured in the units the eviction is actually
decided in. :func:`observe_activation_peak` reads
``torch.cuda.max_memory_allocated``, which counts PyTorch's own allocator and
nothing else -- not the CUDA context, not cuBLAS workspaces, not fragmentation.
The host's ``load_models_gpu`` frees against *driver-reported* free VRAM, which
counts all of them, so the estimate can be honest about tensors and still be
short of what the host will insist on having free.

From a user's log, on a 24 GB card with the language model on the processor and
nothing else running::

    23:21:39  18.4 GB resident, 4.3 GB free   preloaded, whole
    23:22:18  17.6 GB resident, 5.0 GB free   the pass took 0.8 GB back
    23:22:19  0.8 GB moved (1.1s)             the next preload put it back
    23:23:05  17.6 GB resident, 5.0 GB free   and the one after took it again

Nothing in this module asked for that eviction -- ``make_vram_room`` said "no
eviction needed" on both sides of it -- and nothing here could see it either,
because the reserve it was working from said 1.5 GB and the host wanted rather
more than 4.3. So the preload refilled the same 0.8 GB before every generation,
for as long as the session lasted.

What closes the loop is the difference itself: weights that were resident when a
preload finished and are not resident when the next pass starts were taken by
the host, and that is a direct reading of how much more it needed free. Kept as
a floor under the reserve, the next preload stops short of the level the host
will claw back to, and the round trip does not happen again.

Monotonic within a session, for the reason the peak observation is: a pass that
happened to need less is not evidence the next one will.

Only ever a *trim*, though. See :data:`RECLAIM_TRIM_FRACTION`."""


RECLAIM_TRIM_FRACTION = 0.25
"""Most of a preload that one reclaim reading may account for.

The reserve above answers "how much does the host insist on having free *beside
a resident model*", and that question only has an answer while the model is
still there. Weights that have largely left the card left for some other reason
-- a checkpoint swap, an unload, or the round trip Forge makes through system
RAM when it merges a LoRA into weights that did not carry one -- and none of
those is a statement about headroom.

Read as one, they are ruinous, because the reserve they teach is the size of a
model rather than the size of an activation. From a user's log, on a 24 GB card:

    23:36:28  17.6 GB resident               preloaded, whole
    23:41:42  a generation, one LoRA tag     nothing applied yet, so Forge merges
    23:41:55  5.7 GB resident, 21.6 GB free  the weights made the round trip
    23:41:55  the host took 11.9 GB back     read as headroom, capped to 6.0 GB

From there the pass requirement was 17.6 + 6.0 = 23.6 GB on a card whose
obtainable figure was 22.6. Every generation for the rest of that session filed
*reserve miss -- Stage 1 exceeded the protected image budget by 1.0 GB*, drove
the language model's allowance to *0.0 GB for the LLM (auto)*, asked
``free_memory`` for room that did not exist, and left the preload 1.8 GB short
of fully warm while the card had 6.7 GB free. Note the 21.6 GB free on the third
line: the host was not short of anything.

A quarter is deliberately generous. The readings this exists to keep are a few
per cent of the model -- 0.8 GB of 18.4 -- and the ones it exists to refuse are
most of it. Card size does not enter into it, because the question is about the
model."""


def reclaimed_headroom_bytes() -> int:
    """What the host has taken back from a finished preload, as a reserve floor.

    Capped at the same share of the card the observed peak is, and for the same
    reason. This reads a difference between two residency measurements, and a
    difference has more than one possible cause: another application taking
    VRAM, a driver reset, a second card's worth of bookkeeping. None of those
    should be able to grow the image reserve without limit, because a reserve
    large enough squeezes out the very model it is protecting.
    """
    total = total_vram_bytes()
    if total > 0:
        return int(min(_reclaimed_bytes, total * MAX_RESERVE_FRACTION))
    return int(_reclaimed_bytes)


def _observe_reclaim(target_name: str, resident: int) -> None:
    """Fold "the host took weights back" into the reserve, if it did.

    Called where the answer is knowable and nowhere else: at the top of a pass's
    own :func:`make_vram_room`, which is the first moment after a generation
    that the residency can be compared with what the preload before it left.

    ``target_name`` is checked rather than assumed, and it is the whole
    difference between a measurement and a coincidence. The preload warms Stage
    1; a Stage 2 pass arrives at this same function with a different and usually
    smaller model resident, and subtracting one from the other would read the
    swap itself as the host reclaiming several gigabytes -- teaching the reserve
    a number with no relationship to activations at all.
    """
    global _reclaimed_bytes

    if not _preload_target or target_name != _preload_target:
        return
    if _preload_resident <= 0 or resident <= 0 or resident >= _preload_resident:
        return
    taken = _preload_resident - resident
    if taken > _preload_resident * RECLAIM_TRIM_FRACTION:
        logger.info(
            "Model Chain: %.1f GB of Stage 1's weights have left the card since the "
            "preload, which is too much of the model to be room the host needed — a "
            "swap, an unload or a LoRA merge moves them the same way. Not folded into "
            "the reserve",
            taken / _GB)
        return
    if taken <= _reclaimed_bytes:
        return
    _reclaimed_bytes = taken
    logger.info(
        "Model Chain: the host took %.1f GB of image weights back during the last pass, "
        "so the reserve now allows for it — the preload will stop that much short "
        "instead of refilling it before every generation",
        taken / _GB)


_preload_resident = 0
"""What the last finished preload left resident, for :func:`_observe_reclaim`."""

_preload_target = ""
"""Which checkpoint that residency belongs to. See :func:`_observe_reclaim`."""


def vram_required_bytes(name: str, modules=None, width: int = 0, height: int = 0,
                        batch: int = 1) -> int:
    """VRAM a pass on ``name`` needs: the model, resident, plus its activations.

    The estimated-weights twin of :func:`pass_bytes_from_weights`, and it trims
    its reserve the same way and for the same reason -- a requirement the card
    could never have satisfied is not a demanding target but an impossible one.
    Sharing the trim is the point: a plan must not describe a phase as fitting
    or not fitting according to whether the checkpoint behind it happens to
    have been loaded once already.
    """
    model = int(file_size_bytes(name, modules) * (1.0 + VRAM_MODEL_OVERHEAD_FRACTION))
    return model + _attainable_headroom(model, width, height, batch)

RAM_RESERVE_BYTES = 2 * _GB
"""System RAM never handed to the cache, so the host process cannot be OOM-killed."""


class ModelChainError(RuntimeError):
    """Raised when a requested checkpoint cannot be resolved or loaded."""


# --------------------------------------------------------------------------- #
# What the host's sampler is about to ask for
# --------------------------------------------------------------------------- #
#
# The one eviction this module cannot prevent and could not, until now, explain.
# ``sampling_prepare`` asks ``load_models_gpu`` for the UNet with a memory
# requirement of its own, and ``load_models_gpu`` frees against
#
#     off_card * 1.1 + max(floor, activations + preserved + reserved)
#
# with nothing protected. A request larger than what is free beside the
# resident weights evicts the text encoder, and the VAE with it, before the
# first step -- and the warm-up after the generation moved them straight back,
# until OPT_RESTORE_ENCODERS (off by default) left them where the host put
# them. With it on, every generation pays the same move twice, once out and
# once in, and the console shows only ``Moving model(s) has taken 4.55
# seconds`` with no word on why. This is that word.
#
# Nothing here changes what the host does. It is a reading, taken from the
# fields ``sampling_prepare`` reads at the moment it reads them, so the figure
# reported is the figure the host acts on a few milliseconds later.


@dataclass(frozen=True)
class SamplerDemand:
    """The VRAM the host's sampler will ask ``free_memory`` for, in its terms.

    Four things make up the host's request and they are kept apart because
    they have different owners:

    ``activations``
        ``unet.memory_required`` for this latent with the batch doubled -- the
        host's estimate of what the pass itself allocates. The one term that is
        about the image being made.
    ``preserved``
        ``extra_preserved_memory_during_sampling``, which any extension may add
        to through ``add_extra_preserved_memory_during_sampling``. Cumulative,
        and copied onto every clone of the patcher -- the clone the LoRA loader
        makes on each change of networks included -- so a reservation made once
        outlives the generation that made it. This extension makes none.
        ControlNet's requirement and an on-the-fly LoRA's weights are folded in
        here too, exactly as the host folds them.
    ``reserved``
        Forge's own settings: ``--reserve-vram`` and the VRAM slider.
    ``off_card``
        What the host counts as still to move: the bytes not loaded, or the
        *whole* model when the patcher's device tag says it was never loaded.
        A clone inherits that tag from a patcher that was never itself put on
        the card, so :attr:`stale_tag` marks the case where the weights are
        resident and the host will nonetheless ask for room to load them again.
    """

    activations: int
    preserved: int
    reserved: int
    floor: int
    off_card: int
    resident: int
    free: int
    evictable: int
    others: tuple
    """``(name, bytes)`` for every other model on the card, in the order the
    host would unload them: smallest first among fully loaded models."""
    latent: str
    stale_tag: bool
    spilled: int = 0
    """PyTorch allocations already outside dedicated VRAM going into this pass."""
    counted_once: bool = False
    """Whether the host counted each image once rather than twice -- the
    batch-count override at CFG 1 (mc_batch_once)."""

    @property
    def request(self) -> int:
        """What ``free_memory`` is asked to have free, summed as the host sums it."""
        return int(self.off_card * 1.1
                   + max(self.floor, self.activations + self.preserved + self.reserved))

    @property
    def shortfall(self) -> int:
        return max(self.request - self.free, 0)

    @property
    def evicts(self) -> int:
        """Bytes of *other* models the host will take off the card first."""
        return min(self.shortfall, self.evictable)

    def leaving(self) -> list:
        """The other models the host will unload, smallest first, until the
        shortfall is covered -- or all of them, when it cannot be."""
        gone, covered = [], 0
        for name, held in self.others:
            if covered >= self.shortfall:
                break
            gone.append((name, held))
            covered += held
        return gone


_last_sampler_demand: SamplerDemand | None = None
"""The reading taken before the most recent pass, for the warm-up that follows it."""


def _host_figure(memory_management, name: str) -> int:
    source = getattr(memory_management, name, None)
    try:
        return max(int(source() if callable(source) else (source or 0)), 0)
    except Exception:
        return 0


def _model_name(patcher) -> str:
    """The class name the host itself logs -- ``Requested to load KModel``."""
    return type(getattr(patcher, "model", patcher)).__name__


def _other_loaded_models(unet) -> list:
    """The other models on the card, in the order the host would unload them.

    ``free_memory`` sorts by most-offloaded first, then by the patcher's
    reference count, then by size ascending -- so among fully loaded models the
    smallest goes first, which is why a 0.1 GB VAE always leaves before a
    5.6 GB text encoder. Reference counts are not reproduced; size is what
    decides it among fully loaded models. A clone of the UNet's own weights is
    left out: the host pops its entry rather than moving anything.
    """
    try:
        from backend import memory_management

        registry = list(getattr(memory_management, "current_loaded_models", []))
    except Exception:
        return []

    inner = getattr(unet, "model", None)
    found = []
    for entry in registry:
        patcher = getattr(entry, "model", None)
        if patcher is None or patcher is unet:
            continue
        if inner is not None and getattr(patcher, "model", None) is inner:
            continue
        held = _entry_vram_bytes(entry)
        if held > 0:
            found.append((_model_name(patcher), held))
    found.sort(key=lambda item: item[1])
    return found


def sampler_demand(unet, noise_shape) -> SamplerDemand | None:
    """Read what the host's sampler is about to ask for. None when it cannot be read.

    Best-effort on purpose: this runs before every pass, on the generation
    thread, and a host whose patcher lacks any of these fields is a host this
    leaves exactly alone. A field the host does not have is not guessed at.
    """
    try:
        from backend import memory_management

        shape = [int(dim) for dim in noise_shape]
        if unet is None or len(shape) < 2:
            return None
        twice = _host_counts_the_batch_twice()
        activations = max(int(unet.memory_required([(2 if twice else 1) * shape[0]] + shape[1:])), 0)

        preserved = max(int(getattr(unet, "extra_preserved_memory_during_sampling", 0) or 0), 0)
        linked = getattr(unet, "controlnet_linked_list", None)
        if linked is not None:
            preserved += max(int(linked.inference_memory_requirements(unet.model_dtype())), 0)
        online = getattr(unet, "has_online_lora", None)
        if callable(online) and online():
            from backend import utils

            preserved += max(int(utils.nested_compute_size(
                unet.weight_wrapper_patches,
                element_size=utils.dtype_to_element_size(unet.model.computation_dtype))), 0)

        size = max(int(unet.model_size()), 0)
        resident = min(max(int(unet.loaded_size()), 0), size)
        on_card = unet.current_device == unet.load_device
        others = _other_loaded_models(unet)
        return SamplerDemand(
            activations=activations,
            preserved=preserved,
            reserved=_host_figure(memory_management, "extra_reserved_memory"),
            floor=_host_figure(memory_management, "minimum_inference_memory"),
            off_card=max(size - resident, 0) if on_card else size,
            resident=resident,
            free=free_vram_bytes(),
            evictable=sum(held for _name, held in others),
            others=tuple(others),
            latent="x".join(str(dim) for dim in shape),
            stale_tag=(not on_card) and size > 0 and resident >= size,
            spilled=spilled_vram_bytes(),
            counted_once=not twice,
        )
    except Exception:
        logger.debug("Model Chain: could not read what the sampler will ask for", exc_info=True)
        return None


def _host_counts_the_batch_twice() -> bool:
    """``shared.batch_cond_uncond`` as the host's ``sampling_prepare`` reads it.

    True on a host without the flag, which is what the host's own expression
    would read; False only while the batch-count override has flipped it.
    """
    try:
        from modules import shared

        return bool(getattr(shared, "batch_cond_uncond", True))
    except Exception:
        return True


def describe_sampler_demand(demand: SamplerDemand) -> str:
    """One sentence with the request, what is free, what leaves, and who asked."""
    gone = demand.leaving()
    if demand.shortfall <= 0:
        leaving = "and that fits"
    elif gone:
        names = " and ".join(f"the {held / _GB:.1f} GB {name}" for name, held in gone)
        leaving = f"so it will evict {demand.evicts / _GB:.1f} GB before the first step, taken from {names}"
        if demand.evictable < demand.shortfall:
            leaving += " — and that is everything else on the card, so the pass still starts short"
    else:
        leaving = "and there is nothing else on the card to evict, so the pass starts short"

    counted = ", each image counted once" if demand.counted_once else ""
    made_of = [f"{demand.activations / _GB:.1f} GB for this pass's activations "
               f"(a {demand.latent} latent{counted})"]
    if demand.preserved > 0:
        made_of.append(
            f"{demand.preserved / _GB:.1f} GB reserved during sampling on the model by another "
            "extension (Forge's extra_preserved_memory_during_sampling; this extension makes no "
            "such reservation)")
    if demand.reserved > 0:
        made_of.append(f"{demand.reserved / _GB:.1f} GB reserved in Forge's own settings")
    if demand.off_card > 0:
        if demand.stale_tag:
            made_of.append(
                f"{demand.off_card / _GB:.1f} GB of Stage 1's weights the host counts as still to "
                "load although they are resident — this copy of the model's patcher was never "
                "loaded itself and carries a stale device tag")
        else:
            made_of.append(f"{demand.off_card / _GB:.1f} GB of Stage 1's weights still to move")
    if demand.request <= demand.floor + int(demand.off_card * 1.1):
        made_of.append(f"Forge's minimum of {demand.floor / _GB:.1f} GB, which is what counts here")

    return (f"the host's sampler is about to ask for {demand.request / _GB:.1f} GB of free VRAM "
            f"beside Stage 1's weights and the card has {demand.free / _GB:.1f} GB, {leaving}. "
            f"The request is made of {', '.join(made_of)}{describe_spill(demand.spilled)}")


def note_sampler_demand(unet, noise_shape) -> SamplerDemand | None:
    """Take the reading for the pass about to run, and say it when it will cost something.

    Said before the pass rather than after, because the host's own line --
    ``Moving model(s) has taken 4.55 seconds`` -- comes with no explanation and
    this is the explanation. Silent when nothing leaves the card, which is every
    generation that is going well.
    """
    global _last_sampler_demand

    demand = sampler_demand(unet, noise_shape)
    _last_sampler_demand = demand
    if demand is None:
        return None
    if demand.shortfall > 0 or demand.spilled > 0:
        logger.info("Model Chain: %s", describe_sampler_demand(demand))
    else:
        logger.debug("Model Chain: the host's sampler will ask for %.1f GB free beside Stage 1's "
                     "weights and the card has %.1f GB — nothing leaves",
                     demand.request / _GB, demand.free / _GB)
    return demand


def _log_evicted_during_sampling(result: PreloadResult) -> None:
    """Tie the warm-up's move to the eviction that made it necessary.

    Only when this warm-up moved something *and* the reading before the last
    pass predicted an eviction, and only a move no larger than that eviction:
    a warm-up after a pass that fit has nothing to tie together, a first
    warm-up of a session has no pass before it, and a warm-up that moved a
    whole checkpoint back is a checkpoint change, not the sampler's doing.
    The tenth of slack is for the two figures being taken by different hands.

    The reading is spent by the warm-up that uses it, so it is said once per
    pass: a later warm-up undoing something else -- the LLM's turn on the
    card, say -- is not blamed on the sampler.
    """
    global _last_sampler_demand

    demand = _last_sampler_demand
    if result.moved_bytes <= 0 or demand is None or demand.shortfall <= 0:
        return
    if result.moved_bytes > demand.evicts * 1.1:
        return
    _last_sampler_demand = None
    logger.info(
        "Model Chain: the %.1f GB just moved back left the card during the last sampling, when "
        "the host's sampler asked for %.1f GB free beside the weights and had %.1f GB — the line "
        "before that pass says what the request was made of. Until it shrinks, every generation "
        "pays this move twice: once out, once back",
        result.moved_bytes / _GB, demand.request / _GB, demand.free / _GB,
    )


# --------------------------------------------------------------------------- #
# A change of merge is an eviction
# --------------------------------------------------------------------------- #
#
# With on-the-fly LoRA off, the host merges a LoRA *into* the weights and stamps
# the model with which merge it carries. A prompt that changes the merge -- a
# LoRA added, removed, reweighted or swapped -- reaches the sampler as a clone
# of the patcher with a new ``patches_uuid``, and ``partially_load`` answers
# the mismatch by moving the whole model to system RAM and loading all of it
# back with the new merge applied. It does that inside the sampler's own load,
# with the card's allocator cache holding the old copy's blocks the whole way
# through, and it says nothing but ``Moving model(s) has taken N seconds``.
#
# On a card the plan has filled that is not a slow path but a catastrophic one.
# From two users' logs, the first merge into resident weights took 102 and 107
# seconds against 11 for a re-merge and about 20 for the same load made into a
# cleared card, and both left so little of the card free that the pass behind
# them spilled into system memory. The README's LoRA section has the logs.
#
# So a change of merge is treated as what the user calls it: a change of model.
# The weights leave the card *here*, before the sampler asks for them, through
# the host's own ``free_memory`` -- the same move ``partially_load`` was about
# to make, made a few milliseconds earlier and followed by the host's cache
# flush, so the merge loads into free VRAM rather than on top of the old copy.
# Nothing else on the card is touched, and the language model is not involved:
# this is the image family rearranging its own weights.


@dataclass(frozen=True)
class Rebake:
    """A merge the host is about to redo, read from the fields it decides by."""

    name: str
    """The class the host logs -- ``Requested to load KModel``."""
    resident: int
    """Bytes of it on the card now."""


def pending_rebake(unet) -> Rebake | None:
    """The host's own test, asked before the sampler asks it.

    ``partially_load`` unpatches to the offload device exactly when the model's
    ``current_weight_patches_uuid`` is set and differs from the patcher's
    ``patches_uuid``. Those two fields and nothing else decide it, so those two
    fields and nothing else are read here. None when nothing will be redone,
    when nothing is on the card to redo it over, or when the host cannot be
    read -- a host this cannot read is a host this leaves exactly alone.
    """
    try:
        inner = unet.model
        stamped = getattr(inner, "current_weight_patches_uuid", None)
        wanted = getattr(unet, "patches_uuid", None)
        if stamped is None or wanted is None or stamped == wanted:
            return None
        resident = max(int(getattr(inner, "model_loaded_weight_memory", 0) or 0), 0)
        if resident <= 0:
            return None
        return Rebake(name=_model_name(unet), resident=resident)
    except Exception:
        return None


def evict_for_rebake(unet) -> int:
    """Take a model the host is about to re-merge off the card first. Bytes freed.

    Only that model leaves. Every other entry on the card -- the text encoder,
    the VAE, whatever else the host holds -- is named in ``keep_loaded``, and
    no language model is asked for anything: the eviction is the image family
    moving its own weights, which is the one reclaim that never crosses into
    the LLM's rules. A host whose ``free_memory`` cannot be told what to keep
    is left to make the move itself, as it always has.

    The move is the whole of the model, never part of it. ``free_memory``
    unloads a candidate *partially* when the shortfall is smaller than what the
    candidate holds, and a model left half on the card is the one state worse
    than either whole one -- so the figure asked for is beyond what any card
    holds, which reads as "all of this one" once everything else is kept.
    """
    rebake = pending_rebake(unet)
    if rebake is None:
        return 0
    try:
        from backend import memory_management

        registry = list(getattr(memory_management, "current_loaded_models", []))
        inner = getattr(unet, "model", None)
        own = [entry for entry in registry
               if getattr(getattr(entry, "model", None), "model", None) is inner]
        if not own:
            return 0
        keep = [entry for entry in registry if not any(entry is mine for mine in own)]
        device = memory_management.get_torch_device()
        before = free_vram_bytes()
        spilled = spilled_vram_bytes()
        started = time.perf_counter()
        try:
            _host_free_memory(memory_management)(float("inf"), device, keep_loaded=keep)
        except TypeError:
            logger.debug("Model Chain: free_memory does not take keep_loaded; the host "
                         "will move Stage 1 for its re-merge itself")
            return 0
        seconds = time.perf_counter() - started
        after = free_vram_bytes()
    except Exception:
        logger.warning("Model Chain: could not take Stage 1 off the card ahead of its "
                       "re-merge; the host will do it inside the sampler", exc_info=True)
        return 0
    logger.info(
        "Model Chain: Stage 1's %s left the card before this pass (%.1f GB in %.1fs, "
        "%.1f GB -> %.1f GB free): the prompt changed what is merged into its weights, "
        "and the host re-merges a LoRA by moving every weight to system RAM and back. "
        "Moved out here first, the merge loads into free VRAM instead of over the old "
        "copy. A change of LoRA is a change of model, and costs one load%s",
        rebake.name,
        rebake.resident / _GB,
        seconds,
        before / _GB,
        after / _GB,
        describe_spill(spilled),
    )
    return max(after - before, 0)


def image_held_bytes() -> int:
    """What the image model's leaving gives the card back: its weights, and the blocks
    PyTorch keeps around them, which are nobody else's until they are released.

    The weights alone were 1.6 GB short on the user's 3090 (2026-12-24: 15.5 GB resident,
    17.1 GB back), so the language model was placed with the experts of five blocks in system
    RAM and stopped for a larger placement by the next message. 0 with nothing resident: what
    is still held then does not leave with the model."""
    resident = resident_vram_bytes()
    if resident <= 0:
        return 0
    try:
        import torch
        from backend import memory_management

        return max(resident, int(torch.cuda.memory_reserved(memory_management.get_torch_device())))
    except Exception:
        return resident


def spilled_vram_bytes() -> int:
    """PyTorch allocations the driver has placed outside the card's own memory, or 0.

    A lower bound, and a certain one. ``memory_reserved`` is what this process
    has taken from the driver; ``mem_get_info`` says what the card has given
    out to everyone; and the first cannot exceed the second while every byte
    is in dedicated VRAM. On Windows the driver does not refuse an allocation
    the card cannot hold -- it puts it in shared system memory, and every
    kernel that touches it runs at the speed of the bus. That is the "VRAM is
    full and everything crawls" state a user reports from the task manager,
    and this is its measurement from inside the process.
    """
    try:
        import torch
        from backend import memory_management

        device = memory_management.get_torch_device()
        free, total = torch.cuda.mem_get_info(device)
        reserved = int(torch.cuda.memory_reserved(device))
        return max(reserved - (int(total) - int(free)), 0)
    except Exception:
        return 0


def describe_spill(spilled: int) -> str:
    """The over-commit clause for a console line, or "" when there is none."""
    if spilled <= 0:
        return ""
    return (f". The card was already over-committed: at least {spilled / _GB:.1f} GB of "
            "PyTorch's allocations sat outside its own memory, in shared system memory, "
            "where every step that touches them runs at bus speed")


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #


MODEL_FLAGS = ("kontext", "edit", "qwen21", "nunchaku", "klein", "wan", "pid", "anima",
               "krea2", "moss")
"""``backend.args.dynamic_args`` fields that describe *which model is loaded*.

``forge_loader`` sets these every time it loads a checkpoint, but a warm swap
never runs the loader, so they have to be carried with the cached model.
Leaving them describing the previously loaded checkpoint is not cosmetic:
``nunchaku`` selects a different LoRA application path, ``kontext`` and ``edit``
decide whether Flux.1 and Qwen-Image use reference conditioning, ``klein``
changes sampling, and ``pid`` changes the latent shape.

Forge's own ``dynamic_args.reset()`` does not touch these -- it clears only the
per-generation latents -- so a flag missing here keeps whatever the last real
load wrote. Two arrived after this list was written and were missing from it:
``qwen21`` (Forge Neo's Qwen-Image 2.1, 2026-10-07), which ``can_reference``
reads for ImageStitch, and ``moss`` (its native MOSS-Image, 2026-10-21), which
its Skip Layer Guidance reads to decide whether to skip block 22 in the
negative pass: a MOSS checkpoint brought back warm after another model ran
without it, and any other model brought back after MOSS was sampled with it.
The list is the loader's own assignments (``backend/loader.py``, after
``huggingface_guess``); each Forge update can add one.
"""


def snapshot_model_flags() -> dict:
    """Capture the loader-set flags describing the currently loaded model."""
    try:
        from backend.args import dynamic_args

        return {name: getattr(dynamic_args, name, False) for name in MODEL_FLAGS}
    except Exception:
        return {}


DEFAULT_LATENT_SCALE = 8
"""``modules.processing.opt_f``'s value for every VAE that does not override it.

The host's own fallback, repeated here because the warm path has to reproduce
the loader's arithmetic exactly rather than approximately.
"""


def _model_vae(model):
    """The VAE the loader would read a model's latent scale from.

    ``forge_objects`` is what ``forge_model_reload`` inspects; a generation
    reassigns it from ``forge_objects_original`` on every batch, and the two
    share the same VAE object, so either answers the question.
    """
    for attribute in ("forge_objects", "forge_objects_original"):
        vae = getattr(getattr(model, attribute, None), "vae", None)
        if vae is not None:
            return vae
    return None


def latent_scale_of(model) -> int | None:
    """Pixels per latent unit for ``model``, or None if it cannot be determined.

    The one line of ``forge_model_reload`` that survives it::

        processing.opt_f = vae.upscale_ratio if isinstance(vae.upscale_ratio, int) else 8

    ``opt_f`` is a module-level global in ``modules.processing``, and it is what
    ``process_images_inner`` divides the requested pixel size by to shape the
    noise. Flux.2's VAE sets it to 16; SD/SDXL/Flux.1/Qwen set it to 8; a Wan
    VAE (Krea 2) carries a tuple rather than an int, so it takes the fallback.

    Returning None means "no opinion" -- a model whose VAE is not reachable is
    left alone rather than guessed at, because writing the wrong divisor is the
    exact failure this exists to prevent.
    """
    vae = _model_vae(model)
    if vae is None:
        return None

    ratio = getattr(vae, "upscale_ratio", None)
    if ratio is None:
        return None

    # bool is an int subclass and would sail through isinstance().
    if isinstance(ratio, int) and not isinstance(ratio, bool):
        return int(ratio)
    return DEFAULT_LATENT_SCALE


def current_latent_scale() -> int | None:
    """``modules.processing.opt_f`` as it stands, or None if unreadable."""
    try:
        from modules import processing

        return int(processing.opt_f)
    except Exception:
        return None


def align_latent_scale() -> bool:
    """Make the host's latent divisor agree with the model that is loaded.

    The warm swap sets ``opt_f`` where the loader would have (see
    ``_apply_latent_scale``), so in the ordinary run of things this finds
    nothing to do. It exists because the value is a global that any code path
    can leave stale, and the symptom -- a pass sampled at the wrong size -- is
    both silent and expensive: it is only visible in the finished image.

    Checked at the top of a generation, where correcting it is still free.
    Returns True when it had to correct something, and says so in the log:
    reaching here means a swap happened that nothing accounted for, which is
    worth seeing even though it has just been made harmless.
    """
    try:
        model = model_data_sd_model()
        if model is None:
            return False

        wanted = latent_scale_of(model)
        if wanted is None or wanted == current_latent_scale():
            return False

        from modules import processing

        stale = processing.opt_f
        processing.opt_f = wanted
    except Exception:
        # Called from a generation hook: a diagnostic that cannot read the
        # state it checks must not be the thing that stops the generation.
        logger.warning("Model Chain: failed to align the latent scale", exc_info=True)
        return False

    logger.warning(
        "Model Chain: the host's latent scale said %s but the loaded model's VAE says %s — "
        "corrected before sampling. Left alone, this pass would have been sampled at %s of "
        "the requested size in each dimension.",
        stale,
        wanted,
        f"{wanted}/{stale}",
    )
    return True


def describe_latent_geometry() -> str:
    """The loaded model's state that decides what size a pass comes out at.

    ``process_images_inner`` builds its noise as ``(latent_channels, [frames,]
    height // opt_f, width // opt_f)``, branching on the engine's ``is_wan``,
    and the VAE's own ratio turns that back into pixels. Those values are the
    whole geometry contract, and a warm swap restores them by pointer rather
    than by running the loader -- so when an output arrives at the wrong size,
    this is the state that says which of them stopped describing the loaded
    model. ``opt_f`` is listed both as it stands and as the loaded model's VAE
    would set it, because those disagreeing *is* the wrong size.

    Best effort by construction: it is only ever used to annotate a report.
    """
    try:
        model = model_data_sd_model()
        if model is None:
            return "no model loaded"

        vae = _model_vae(model)
        flags = snapshot_model_flags()
        active = ", ".join(name for name, value in flags.items() if value) or "none"

        return (
            f"engine={type(model).__name__} is_wan={getattr(model, 'is_wan', '?')} "
            f"vae={type(getattr(vae, 'first_stage_model', vae)).__name__} "
            f"latent_channels={getattr(vae, 'latent_channels', '?')} "
            f"downscale={getattr(vae, 'downscale_ratio', '?')} "
            f"opt_f={current_latent_scale()} (model wants {latent_scale_of(model)}) "
            f"flags={active}"
        )
    except Exception:
        return "unavailable"


def _apply_model_flags(flags: dict) -> None:
    """Re-apply captured flags and clear per-generation latent state.

    Mirrors what ``forge_loader`` does after a real load: ``dynamic_args.reset()``
    followed by assigning each model flag.
    """
    if not flags:
        return
    try:
        from backend.args import dynamic_args

        dynamic_args.reset()
        for name, value in flags.items():
            setattr(dynamic_args, name, value)
    except Exception:
        logger.warning("Model Chain: failed to restore model flags on warm swap", exc_info=True)


def _start_without_references(model) -> None:
    """Leave a model put back by a warm swap holding no pictures, as a fresh load would.

    Edit-capable engines keep the pictures they were given on the engine
    object -- ImageStitch's in ``ref_latents``, the img2img input in
    ``ini_latent`` -- and a cached object comes back with whatever its last
    generation left there. A real load starts with neither, and ImageStitch is
    built on that: it encodes again only when its memo of loading parameters
    and picture hashes changes, and empties the engine only when it was on for
    the previous generation and is off for this one. So a Stage 1 model brought
    back after a Stage 2 on another checkpoint, into a generation with
    ImageStitch off, was sampled with the pictures of the generation before: a
    FIBO 2, Krea 2 or Klein txt2img that edited pictures no longer in the
    gallery. The memo goes too, so a generation with ImageStitch on encodes
    into the emptied engine rather than trusting what was there.

    The two are emptied here rather than through the engine's
    ``clear_references``, which also empties the CUDA cache behind a device
    synchronise -- not something a warm swap should pay for.
    """
    try:
        references = getattr(model, "ref_latents", None)
        if isinstance(references, list):
            references.clear()
        if getattr(model, "ini_latent", None) is not None:
            model.ini_latent = None
    except Exception:
        logger.debug("Model Chain: could not empty a reinstated model's references",
                     exc_info=True)
    forget_stitch_memo()


def forget_stitch_memo() -> None:
    """Make ImageStitch encode its pictures again at its next run.

    For every place this module changes the engine the host is holding: a warm
    swap, and a drop whose reload builds a new one. ImageStitch keys its memo on
    the loading parameters, which neither changes, so it would otherwise skip the
    encode the new engine needs (``mc_references.invalidate_stitch_cache``).
    """
    try:
        import mc_references

        mc_references.invalidate_stitch_cache()
    except Exception:
        logger.debug("Model Chain: could not reset ImageStitch's memo", exc_info=True)


def _apply_latent_scale(model) -> None:
    """Point ``modules.processing.opt_f`` at the model being restored.

    The other thing ``forge_model_reload`` leaves behind that is not carried on
    the model object. ``opt_f`` is the divisor turning the requested pixel size
    into a latent shape, and it is global: the loader rewrites it on every load,
    so it always describes whichever checkpoint was loaded last.

    A warm swap skips the loader, so without this the divisor keeps describing
    the *other* stage's model -- and a chain between two models with different
    latent scales then samples at the wrong size from the second generation
    onwards. Krea 2 (8) into Flux.2 Klein (16) is the case that showed it: the
    first run loads both from disk and is correct, the second run warm-swaps
    Krea 2 back in under Flux.2's 16, and Stage 1 samples a 60x40 latent for a
    640x960 request and hands Stage 2 a 320x480 image. Stage 2 then faithfully
    refines the half-size image it was given, which is where it surfaces.

    Silent on the way through: this runs on every warm swap, and a line per
    swap saying the divisor is still 8 would be noise. A model whose VAE cannot
    be read leaves the value alone -- see ``latent_scale_of``.
    """
    scale = latent_scale_of(model)
    if scale is None:
        logger.debug("Model Chain: could not read the latent scale of the restored model")
        return

    try:
        from modules import processing

        processing.opt_f = scale
    except Exception:
        logger.warning("Model Chain: failed to restore the latent scale on warm swap", exc_info=True)


@dataclass
class _Entry:
    key: str
    """``str(model_data.forge_loading_parameters)`` -- what ``forge_hash`` compares against."""
    checkpoint_name: str
    sd_model: object
    size_bytes: int
    model_flags: dict = field(default_factory=dict)
    """``dynamic_args`` state as of this model's load; see ``MODEL_FLAGS``."""
    last_used: float = field(default_factory=time.monotonic)

    lora_state: str | None = None
    """``current_lora_hash`` as of the moment this model was put away.

    Recorded so restoring it can tell "the prepared state is the one we left"
    from "something changed it while it was in the cache". Only the first is
    safe to hand back to the host as-is.
    """
    lora_preservable: bool = True
    """Whether this backend's LoRA path survives being cached; see mc_lora."""
    stage: str = ""
    """Which stage prepared this state.

    The prepared state is only ever reused for the stage that built it. Model
    Chain's two stages are separate cache entries whenever they use different
    checkpoints, so this normally decides nothing -- but when a model is used by
    Stage 1 in one job and Stage 2 in another, its prepared LoRA state belongs
    to whichever stage last ran, and reusing it for the other one is precisely
    the leak the extension is supposed to prevent.
    """


class _Cache:
    """Fixed-capacity residency cache keyed by loading parameters."""

    def __init__(self, capacity: int = _MAX_SLOTS):
        self._capacity = capacity
        self._entries: dict[str, _Entry] = {}

    # -- queries ---------------------------------------------------------- #

    def get(self, key: str) -> _Entry | None:
        entry = self._entries.get(key)
        if entry is not None:
            entry.last_used = time.monotonic()
        return entry

    def has(self, key: str) -> bool:
        return key in self._entries

    def total_bytes(self) -> int:
        return sum(e.size_bytes for e in self._entries.values())

    def names(self) -> list[str]:
        return [e.checkpoint_name for e in self._entries.values()]

    # -- mutation --------------------------------------------------------- #

    def admit(self, entry: _Entry, budget_bytes: int, protect: str | None = None) -> bool:
        """Take ``entry`` into the cache, evicting as needed to honour the budget.

        Returns False when the entry cannot be cached at all, in which case the
        caller must let the model be released (a disk reload next time). Host
        RAM exhaustion is far more disruptive than a VRAM OOM -- it can hang or
        kill the whole process -- so this check is fail-safe, never best-effort
        (section 4.5).

        ``protect`` names an entry that must not be evicted to make this room.
        Every switch stashes the outgoing model moments before restoring the
        incoming one, and plain recency picks the wrong victim at exactly that
        moment: the incoming model has not been touched since the last
        generation, so it is the least recently used, so it is the one thrown
        out -- immediately before it is needed. When the budget only fits one
        model, refusing to cache the model being *put away* costs a disk load
        on some later switch; evicting the one being *fetched* costs one now.
        """
        if entry.key in self._entries:
            self._entries[entry.key] = entry
            return True

        if entry.size_bytes > budget_bytes:
            logger.info(
                "Model Chain: %s (%.1f GB) exceeds the whole cache budget (%.1f GB); not caching",
                mc_log_privacy.model_file(entry.checkpoint_name),
                entry.size_bytes / _GB,
                budget_bytes / _GB,
            )
            return False

        while self._entries and (
            len(self._entries) >= self._capacity
            or self.total_bytes() + entry.size_bytes > budget_bytes
        ):
            if not self._evict_oldest(protect):
                # Only the protected entry is left. Refusing to cache the
                # incoming one is the better trade: see the note on ``protect``.
                break

        if self.total_bytes() + entry.size_bytes > budget_bytes:
            return False

        self._entries[entry.key] = entry
        return True

    def _evict_oldest(self, protect: str | None = None) -> bool:
        """Drop the least recently used entry. Returns False if none may go."""
        candidates = [e for e in self._entries.values() if e.key != protect]
        if not candidates:
            return False
        self.drop(min(candidates, key=lambda e: e.last_used).key)
        return True

    def drop(self, key: str) -> None:
        """Stop holding ``key``'s model. The entry object is left intact.

        Popping is the whole of the release: it drops the only reference the
        cache had, and the garbage collector reclaims the weights as soon as
        nothing else is using them.

        Emphatically *not* ``entry.sd_model = None``. An entry handed out by
        ``get()`` is a live object a caller may still be holding, and blanking
        it reaches into their hands rather than releasing ours. That is not
        theoretical: ``reinstate_pending`` looks its entry up, stashes the
        outgoing model -- which can evict the very entry it is holding -- and
        then installs it. Blanking made it install None, leaving no model
        loaded and ``forge_hash`` still claiming there was one, which
        ``forge_model_reload`` believes; every generation afterwards failed on
        a null model until the WebUI was restarted.
        """
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        logger.info("Model Chain: releasing cached model %s", mc_log_privacy.model_file(entry.checkpoint_name))

    def clear(self) -> None:
        for key in list(self._entries):
            self.drop(key)


_cache = _Cache()

_pending_restore: str | None = None
"""Checkpoint the extension owes a switch back to, set when Stage 2 leaves
Model B loaded while the UI selection has been put back to Model A."""

_last_refusal: str | None = None
"""Most recent model the cache could not take, if any.

Lets a cold load say whether it was a first load (expected, once) or the
consequence of a refused cache entry (actionable), instead of pointing at the
RAM setting every time.
"""


# --------------------------------------------------------------------------- #
# Host helpers
# --------------------------------------------------------------------------- #


def _loading_parameters_key() -> str:
    """Cache key for whatever the loading parameters currently *select*."""
    from modules.sd_models import model_data

    return str(model_data.forge_loading_parameters)


def _loaded_model_key() -> str:
    """Cache key for the model that is actually loaded right now.

    Deliberately not ``_loading_parameters_key()``. ``forge_loading_parameters``
    describes the *selection*, which routinely runs ahead of the loaded model:
    ``restore_selection`` points it back at Stage 1 while Stage 2's model is
    still the one in memory. Keying a stash off the selection there would file
    the outgoing model under the incoming model's key -- and since that key is
    already in the cache, the stash would be skipped entirely and the model
    dropped.

    ``forge_hash`` is by definition the loading-parameter string that produced
    the resident model, which is exactly what a later lookup will compare
    against.
    """
    from modules.sd_models import model_data

    return str(getattr(model_data, "forge_hash", "") or "")


def _is_real_model(model) -> bool:
    """False for ``FakeInitialModel``, the placeholder used before any load."""
    if model is None:
        return False
    return type(model).__name__ != "FakeInitialModel"


def checkpoint_info(name: str):
    from modules import sd_models

    if not name or name in ("None", "none"):
        return None
    return sd_models.get_closet_checkpoint_match(name)


INHERIT_MODULES = "Use same choices"
"""Sentinel meaning "keep Stage 1's VAE / text encoder selection".

Same spelling the host's own Hires VAE/TE dropdown uses, so the control reads
familiarly and infotext written by either is interchangeable.
"""


def resolve_modules(values) -> list[str] | None:
    """Turn a VAE/TE selection into the list of module paths to load.

    Returns None when Stage 1's selection should be inherited. An empty list is
    meaningful and distinct from None: it means "no additional modules", i.e.
    use whatever VAE and text encoder are built into the checkpoint.

    Resolution mirrors ``main_entry.modules_change``: names are looked up in the
    host's module list and the result is sorted, so a selection compares equal
    to what the host will actually store.
    """
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    if INHERIT_MODULES in values:
        return None

    from modules_forge.main_entry import module_list

    resolved = []
    for value in values:
        name = os.path.basename(str(value))
        if name in module_list:
            resolved.append(module_list[name])
        else:
            logger.warning("Model Chain: VAE/text encoder module %r was not found", value)

    return sorted(resolved)


def current_modules() -> list[str]:
    from modules import shared

    return list(getattr(shared.opts, "forge_additional_modules", []) or [])


def file_size_bytes(name: str, modules=None) -> int:
    """Disk footprint of a checkpoint plus the additional modules loaded with it.

    Used to size a model that is not currently loaded. The VAE and text encoders
    of Flux-family models live in separate files selected as additional modules,
    so a checkpoint file size alone would badly under-count them -- a Flux.2
    text encoder is several GB on its own.

    ``modules`` sizes a specific selection; None falls back to whatever is
    currently selected.
    """
    total = 0
    info = checkpoint_info(name)
    if info is not None:
        try:
            total += os.path.getsize(info.filename)
        except OSError:
            pass

    resolved = resolve_modules(modules)
    if resolved is None:
        resolved = current_modules()

    for module in resolved:
        try:
            total += os.path.getsize(module)
        except OSError:
            pass

    return total


def restore_encoders() -> bool:
    """The stored value of *Move the text encoder and VAE back to VRAM after a generation*."""
    return bool(option(OPT_RESTORE_ENCODERS, RESTORE_ENCODERS_DEFAULT))


def warm_attrs() -> tuple:
    """Which of a checkpoint's patchers a warm-up moves back onto the card.

    The diffusion model alone unless the setting asks for the text encoder and
    the VAE too. Sampling needs the diffusion model on the card every time; the
    encoder is needed only when a prompt has to be read, which a repeated
    prompt never is (the host caches the conditioning), and the VAE only at the
    decode, and the host loads either on demand.
    """
    return WARM_EVERYTHING if restore_encoders() else WARM_DIFFUSION


def warm_patchers(sd_model=None) -> list:
    """The patchers a warm-up is responsible for. See :func:`warm_attrs`.

    Empty for a host that cannot be read: a warm-up then behaves exactly as it
    did before the setting existed, which is what every other reader of the
    host does here.
    """
    try:
        model = model_data_sd_model() if sd_model is None else sd_model
        return model_patchers(model, warm_attrs())
    except Exception:
        return []


def encoders_off_card() -> tuple[int, int]:
    """Bytes of the loaded checkpoint's text encoder and VAE not on the card, and their total."""
    resident, total = _residency_of(model_patchers(model_data_sd_model(), attrs=("clip", "vae")))
    return max(total - resident, 0), total


def describe_encoders_left() -> str:
    """Where the text encoder and VAE are when a warm-up leaves them, or "".

    Empty when the setting moves them back (nothing is left behind) and when
    nothing of them is off the card (nothing to say).
    """
    if restore_encoders():
        return ""
    off, _total = encoders_off_card()
    if off <= 0:
        return ""
    return (f"its text encoder and VAE stay in system RAM ({off / _GB:.1f} GB) until a "
            "prompt or a decode needs them")


def model_patchers(sd_model, attrs=("unet", "clip", "vae")) -> list:
    """The ``ModelPatcher`` objects behind a loaded checkpoint, in load order.

    ``forge_objects.clip`` wraps its patcher rather than being one, so each
    entry is unwrapped before use. Duplicates are dropped: some architectures
    share one patcher between two slots, and both ``free_memory`` and
    ``load_models_gpu`` would otherwise see it twice.
    """
    if not _is_real_model(sd_model):
        return []

    objects = getattr(sd_model, "forge_objects", None)
    if objects is None:
        return []

    found: list = []
    seen: set[int] = set()
    for attr in attrs:
        patcher = getattr(objects, attr, None)
        if patcher is None:
            continue
        patcher = getattr(patcher, "patcher", patcher)
        if id(patcher) in seen:
            continue
        seen.add(id(patcher))
        found.append(patcher)
    return found


def loaded_size_bytes(sd_model) -> int:
    """Actual footprint of a loaded model, summed across its patchers."""
    total = 0
    for patcher in model_patchers(sd_model):
        try:
            total += int(patcher.model_size())
        except Exception:
            continue
    return total


def free_vram_bytes() -> int:
    """What the image side may allocate: the host's reading, less what that reading does
    not see of our own language model.

    On the user's Windows 3090 the driver never takes llama-server's memory off its free
    figure (docs/07 §63): 22.7 GB "free" with 18.5 GB of a model there, so every picture was
    told there was room and ran out of the card into system RAM (2026-12-24). Forge started
    with ``--pynvml`` counts other processes itself, and on a card whose reading did see them
    counts them twice and answers below nothing; there the driver is asked instead.

    Never 0 for a card that can be read: every caller takes 0 for "could not be asked".
    """
    try:
        from backend import memory_management

        device = memory_management.get_torch_device()
        found = None
        if getattr(memory_management, "PYNVML_IS_AVAILABLE", False):
            found = _torch_free_bytes(device)
        if found is None:
            reading = memory_management.get_free_memory
            found = int(getattr(reading, "_mc_original", reading)(device))
    except Exception:
        return 0
    if found <= 0:
        return found
    try:
        import mc_broker

        return max(found - mc_broker.unseen_vram_bytes(), 1)
    except Exception:
        return found


def vram_others_bytes() -> int:
    """What the driver's reading of the image card has other processes holding: all that is
    not free, less what PyTorch took in this one. -1 where that cannot be read."""
    try:
        import torch
        from backend import memory_management

        device = memory_management.get_torch_device()
        if getattr(device, "type", "") != "cuda":
            return -1
        free, total = torch.cuda.mem_get_info(device)
        return max(int(total) - int(free) - int(torch.cuda.memory_reserved(device)), 0)
    except Exception:
        return -1


def _torch_free_bytes(device) -> int | None:
    """The driver's free figure plus what torch holds unused, or None when not on CUDA."""
    try:
        import torch

        if getattr(device, "type", "") != "cuda":
            return None
        stats = torch.cuda.memory_stats(device)
        free, _total = torch.cuda.mem_get_info(device)
        return int(free) + int(stats.get("reserved_bytes.all.current", 0)
                               - stats.get("active_bytes.all.current", 0))
    except Exception:
        return None


def _host_free_memory(memory_management):
    """Forge's own ``free_memory``, without the check :mod:`mc_card_queue` puts after it:
    what is moved from here asks the language model for room itself, or must not."""
    freeing = memory_management.free_memory
    return getattr(freeing, "_mc_original", freeing)


# --------------------------------------------------------------------------- #
# Two namespaces for one set of cards
# --------------------------------------------------------------------------- #
#
# A machine with two GPUs has two ways of numbering them and they do not have
# to agree. ``nvidia-smi`` orders by PCI bus; the CUDA runtime orders by
# ``CUDA_DEVICE_ORDER``, which defaults to fastest-first; and a process started
# with ``CUDA_VISIBLE_DEVICES`` renumbers from zero over the subset it can see.
# The language-model side records the first kind at setup time and Forge speaks
# the second, so the only honest way to ask "are these the same card" is to
# compare something that survives renumbering.
#
# That something is the UUID. Both sides can produce one -- nvidia-smi reports
# it per card and ``torch.cuda.get_device_properties`` carries it -- and the
# maps below are built once, because a machine does not gain a GPU while it is
# running.


def _uuid_key(value) -> str:
    """A GPU UUID reduced to the part both sources agree on.

    nvidia-smi writes ``GPU-6a1f...``; torch hands back a ``uuid.UUID``. The
    hex digits are the same and everything around them is not, so the hex is
    what is compared.
    """
    text = str(value or "").strip().casefold()
    if not text:
        return ""
    return "".join(character for character in text if character in "0123456789abcdef")


_topology: dict | None = None
_topology_lock = threading.Lock()


def _cards() -> dict:
    """The machine's cards, keyed both ways, built once per session.

    Returns ``{"by_uuid": {uuid_key: physical_index},
               "ordinals": {physical_index: torch_ordinal},
               "names": {physical_index: name},
               "count": physical card count}``.

    Empty on any failure, and empty is a state every caller handles: it means
    the two namespaces cannot be reconciled, which is a reason to be careful
    rather than a reason to guess.
    """
    global _topology

    with _topology_lock:
        if _topology is not None:
            return _topology
        _topology = _read_topology()
        return _topology


def _read_topology() -> dict:
    found = {"by_uuid": {}, "ordinals": {}, "names": {}, "count": 0}
    try:
        from prompt_master.inference.device_detection import detect_gpus

        physical = detect_gpus()
    except Exception:
        logger.debug("Model Chain: could not enumerate the machine's GPUs", exc_info=True)
        physical = []
    for card in physical:
        key = _uuid_key(getattr(card, "uuid", ""))
        if key:
            found["by_uuid"][key] = int(card.physical_index)
        found["names"][int(card.physical_index)] = str(getattr(card, "name", "") or "")
    found["count"] = len(physical)

    try:
        import torch

        for ordinal in range(int(torch.cuda.device_count())):
            key = _uuid_key(getattr(torch.cuda.get_device_properties(ordinal), "uuid", ""))
            index = found["by_uuid"].get(key)
            if index is not None:
                found["ordinals"][index] = ordinal
    except Exception:
        logger.debug("Model Chain: could not read the CUDA devices' identities",
                     exc_info=True)

    if not found["ordinals"] and found["count"] == 1:
        # One card. There is nothing to confuse it with, and refusing to say so
        # would give every ordinary single-GPU installation the cautious
        # multi-card behaviour for no reason at all.
        only = next(iter(found["names"]), 0)
        found["ordinals"][only] = 0
    if found["ordinals"]:
        logger.info("Model Chain: GPU topology — %s",
                    "; ".join(f"physical {index} ({found['names'].get(index, '?')}) "
                              f"= CUDA ordinal {ordinal}"
                              for index, ordinal in sorted(found["ordinals"].items())))
    return found


def forget_topology() -> None:
    """Re-read the card map. For tests, and for a driver that came back."""
    global _topology, _smi_readings

    with _topology_lock:
        _topology = None
    _smi_readings = (0.0, {})
    _smi_totals.clear()


def _physical_index_of(ordinal: int) -> int:
    """The nvidia-smi index of the card this process calls ``ordinal``, or -1."""
    for index, mapped in _cards()["ordinals"].items():
        if mapped == ordinal:
            return int(index)
    return -1


def torch_ordinal_of(physical_index: int) -> int:
    """The ordinal this process uses for physical card ``physical_index``, or -1.

    -1 also means "visible to nvidia-smi and not to us", which is a real state
    rather than a failure: Forge started with ``CUDA_VISIBLE_DEVICES`` pinned to
    one card genuinely cannot address the other one through torch, and the
    honest answer is to say so and let the caller ask the driver instead.

    One card and *nothing known about the machine* is answered without any of
    that: there is exactly one ordinal it could be, so zero is the answer, and
    every ordinary single-GPU installation therefore behaves precisely as it
    did before any of this existed.

    That shortcut is deliberately not taken when the map does know something.
    A machine whose two cards nvidia-smi can see and this process can address
    only one of is the ``CUDA_VISIBLE_DEVICES`` case, and there the one visible
    ordinal is emphatically *not* the answer for the card that was hidden --
    saying it was is the same mistaken equality this whole function exists to
    stop making.
    """
    found = _cards()
    try:
        mapped = found["ordinals"].get(int(physical_index))
    except (TypeError, ValueError):
        return -1
    if mapped is not None:
        return int(mapped)
    if found["ordinals"] or found["count"] > 1:
        return -1
    try:
        import torch

        if int(torch.cuda.device_count()) == 1:
            return 0
    except Exception:
        logger.debug("Model Chain: could not count the visible CUDA devices", exc_info=True)
    return -1


def physical_card_name(physical_index: int) -> str:
    """What ``nvidia-smi`` calls physical card ``physical_index``, or ``""``."""
    try:
        return str(_cards()["names"].get(int(physical_index), ""))
    except (TypeError, ValueError):
        return ""


_SMI_READING_SECONDS = 0.5
"""How long a driver reading may be reused.

Short enough that it is still a live figure -- a placement decision that spans
a second is deciding against something that was true within it -- and long
enough that one negotiation asking the same question four times costs one
subprocess rather than four. nvidia-smi is tens of milliseconds each time, and
the negotiation ladder is a loop.
"""

_smi_readings: tuple[float, dict] = (0.0, {})

_smi_totals: dict = {}
"""Each physical card's total VRAM, from the same nvidia-smi reading.

Kept beside the free figures rather than inside them because it does not age:
a card does not change size, so a total read once is a total for the session,
and a caller that only wants the total should not pay for a fresh reading.
"""


def _smi_read(physical_index: int, what: str) -> dict:
    """The per-card nvidia-smi figures, refreshed when the reading has aged.

    Returns the free figures; the totals are filed in :data:`_smi_totals` on
    the way past. ``what`` is only for the log line when the driver cannot be
    asked, and an unaskable driver is an empty dict rather than an exception,
    which every caller reads as "unknown".
    """
    global _smi_readings

    now = time.monotonic()
    when, readings = _smi_readings
    if now - when > _SMI_READING_SECONDS or not readings:
        try:
            from prompt_master.inference.device_detection import detect_gpus

            cards = list(detect_gpus())
            readings = {int(card.physical_index): max(int(card.memory_free_mb), 0) * 1024 * 1024
                        for card in cards}
            _smi_readings = (now, readings)
            # The total is a second question, and a card that cannot answer it
            # has still answered the first: the free figure is never lost to a
            # missing total.
            for card in cards:
                try:
                    total = max(int(getattr(card, "memory_total_mb", 0) or 0), 0)
                except (TypeError, ValueError):
                    total = 0
                if total > 0:
                    _smi_totals[int(card.physical_index)] = total * 1024 * 1024
        except Exception:
            logger.debug("Model Chain: could not ask nvidia-smi for %s on GPU %s",
                         what, physical_index, exc_info=True)
            return {}
    return readings


def physical_free_vram_bytes(physical_index: int, fresh: bool = False) -> int:
    """Free VRAM on a physical card this process cannot address, via nvidia-smi.

    The slow path, and the only one there is for a card outside
    ``CUDA_VISIBLE_DEVICES``: torch cannot report on a device it was not given,
    and the driver can.

    ``fresh`` discards the cached reading first. A caller that has just freed
    memory on a card -- a speech guest unloaded, WanGP flushed -- and is about
    to decide on the strength of it wants the card as it is now, not as it was
    up to :data:`_SMI_READING_SECONDS` ago.
    """
    global _smi_readings

    if fresh:
        _smi_readings = (0.0, {})
    readings = _smi_read(physical_index, "free VRAM")
    try:
        return int(readings.get(int(physical_index), 0))
    except (TypeError, ValueError):
        return 0


def physical_total_vram_bytes(physical_index: int) -> int:
    """Total VRAM on physical card ``physical_index``, or 0 when it cannot be read.

    The other half of the reading above, for a caller that has to know how much
    of a card is *taken* rather than how much is free -- a subtraction from the
    total, and only the driver has the total for a card this process may not be
    able to address. nvidia-smi's figure first, because it comes without a CUDA
    context; torch's for a card that is addressable from here when nvidia-smi is
    not.
    """
    try:
        index = int(physical_index)
    except (TypeError, ValueError):
        return 0
    if index not in _smi_totals:
        _smi_read(index, "total VRAM")
    total = int(_smi_totals.get(index, 0))
    if total > 0:
        return total
    ordinal = torch_ordinal_of(index)
    if ordinal < 0:
        return 0
    try:
        import torch

        _free, total = torch.cuda.mem_get_info(torch.device("cuda", ordinal))
        return int(total)
    except Exception:
        logger.debug("Model Chain: could not ask the driver for the size of GPU %s", index,
                     exc_info=True)
        return 0


def image_device_uuid() -> str:
    """The UUID of the card the image side is on, or ``""``.

    The identity that survives both renumberings, and the one the
    language-model side already records at setup. When both halves can produce
    it, "are these the same card" stops being a question about indices at all.
    """
    ordinal = image_torch_ordinal()
    if ordinal < 0:
        return ""
    try:
        import torch

        return _uuid_key(getattr(torch.cuda.get_device_properties(ordinal), "uuid", ""))
    except Exception:
        logger.debug("Model Chain: could not read the image card's UUID", exc_info=True)
        return ""


def image_device_name() -> str:
    """What the driver calls the card the image side is on, or ``""``.

    The weaker identity, and worth having because it is available when the
    other two are not: an older torch exposes no UUID and a machine without
    nvidia-smi has no physical index to translate to, but a device name is
    there in both cases. Two *different* model names cannot be one card, which
    is enough to establish independence even when nothing can establish
    equality.
    """
    ordinal = image_torch_ordinal()
    if ordinal < 0:
        return ""
    try:
        import torch

        return str(torch.cuda.get_device_name(ordinal) or "").strip()
    except Exception:
        logger.debug("Model Chain: could not read the image card's name", exc_info=True)
        return ""


def image_torch_ordinal() -> int:
    """Forge's CUDA device as *this process* numbers it, or -1.

    A torch ordinal, and that is the whole of what it is. It indexes
    ``torch.cuda`` and nothing else: it is not comparable with a card index
    from ``nvidia-smi``, it is not stable across processes, and on a machine
    where Forge was started with ``CUDA_VISIBLE_DEVICES`` it is not even a
    number the rest of the system has heard of. Everything that needs to
    *compare* cards asks :func:`image_device_index` instead.
    """
    try:
        import torch
        from backend import memory_management

        device = memory_management.get_torch_device()
        if getattr(device, "type", "") != "cuda":
            return -1
        index = getattr(device, "index", None)
        if index is not None:
            return int(index)
        # ``torch.device("cuda")`` carries no index and does not mean card
        # zero -- it means whichever card is current, which on a two-card
        # machine is very often not card zero.
        return int(torch.cuda.current_device())
    except Exception:
        logger.debug("Model Chain: could not ask which card the image side is on",
                     exc_info=True)
        return -1


def image_device_index() -> int:
    """Which *physical* card the image side is on, or -1 when it cannot be said.

    Physical means the index ``nvidia-smi`` gives, because that is the number
    the language-model side records at setup time (``GpuInfo.physical_index``,
    written into the state file beside the card's UUID and name). This function
    exists to be compared with that number, and for a while it returned
    something else entirely.

    What it returned was the *torch ordinal* -- the index this process uses --
    and the two namespaces are genuinely different:

    * ``nvidia-smi`` numbers cards by PCI bus order;
    * the CUDA runtime numbers them by ``CUDA_DEVICE_ORDER``, which defaults to
      fastest-first, so a 5090 beside a 3090 is ordinal 0 whatever the bus says;
    * and a process started with ``CUDA_VISIBLE_DEVICES`` renumbers from zero
      over whatever it can see, so its ordinal 0 is any card at all.

    From a user's log: the language model was configured for physical card 0,
    named "NVIDIA GeForce RTX 5090"; Forge reported device 0 with 24.0 GB total,
    which is a 3090. Both were "card 0", they were not the same card, and every
    decision built on that equality was wrong in the same direction -- the
    3090's image plan resized the 5090's server, a 3090 shortfall evicted the
    checkpoint to make room on a card the model was not going to, and an image
    generation waited for a language model it shared nothing with.

    So the ordinal is translated, by UUID, into the physical namespace. -1 when
    that cannot be done, which every caller already treats as "unknown" and
    handles conservatively.
    """
    ordinal = image_torch_ordinal()
    if ordinal < 0:
        return -1
    return _physical_index_of(ordinal)


def device_free_vram_bytes(index: int | None = None) -> int:
    """VRAM the *driver* has free, which is a smaller number than :func:`free_vram_bytes`.

    The host's own figure is free device memory **plus** what its allocator is
    holding cached and not currently using, and for the host that is exactly
    right: torch will reuse its own cache before it asks the driver for
    anything. For another process it is a fiction. llama-server cannot be
    handed a block PyTorch is sitting on, and a placement sized against the
    host's number therefore asks for VRAM that only exists inside this process:
    the card reports twenty-two gigabytes free, the driver refuses an
    allocation of ten, and llama-server exits before it ever answers.

    So the LLM half of this extension asks the driver instead. Falls back to
    the host's figure when the question cannot be put -- a wrong number is
    still better than no placement at all, and it is the number this extension
    used for its whole first year.

    ``index`` is a **physical** card index -- the one ``nvidia-smi`` gives and
    the one the language-model side records at setup. It is translated to this
    process's ordinal before torch is asked, and that translation is the fix
    for a real failure: an index of 0 meaning "the 5090" was being handed
    straight to ``torch.device("cuda", 0)``, which in Forge's process is
    whichever card the CUDA runtime calls zero. On the machine that reported
    this, that was the 3090 -- so a placement destined for one card was sized
    against the free VRAM of another, and shrank to five of sixty-five layers
    because the *image* model had just filled the card it was reading.

    A card this process cannot address at all -- Forge pinned to one GPU with
    ``CUDA_VISIBLE_DEVICES`` -- is asked of the driver through nvidia-smi
    instead. Slower, and the only honest answer available: torch cannot report
    on a device it was not given.

    A machine with two cards has two answers to "how much is free", and
    answering the second card's question with the first card's number is how a
    role pinned to an otherwise idle 5090 gets placed against a 3090 that the
    image model has nearly filled.
    """
    ordinal = None
    if index is not None:
        if int(index) < 0:
            return free_vram_bytes()
        ordinal = torch_ordinal_of(int(index))
        if ordinal < 0:
            # Not addressable from here. nvidia-smi still sees it, and a
            # reading from the driver is better than this process's opinion
            # about a different card.
            reading = physical_free_vram_bytes(int(index))
            if reading > 0:
                return reading
            logger.debug("Model Chain: GPU %s could not be read from this process or "
                         "from nvidia-smi", index)
            return 0
    try:
        import torch
        from backend import memory_management

        if ordinal is None:
            device = memory_management.get_torch_device()
            if getattr(device, "type", "") != "cuda":
                return free_vram_bytes()
        else:
            device = torch.device("cuda", ordinal)
        free, _total = torch.cuda.mem_get_info(device)
        return int(free)
    except Exception:
        logger.debug("Model Chain: could not ask the driver for free VRAM", exc_info=True)
        return free_vram_bytes() if index is None else 0


def release_cached_vram() -> int:
    """Hand the allocator's cached blocks back to the driver. Returns bytes recovered.

    Free for the host and invisible to everybody else: an allocator that has
    finished with a block keeps it, because keeping it is how the next
    allocation is fast. Nothing is unloaded here and no model moves -- what is
    given up is the *empty* space between them, which is worth doing exactly
    once, immediately before another process is asked to fit in it.
    """
    before = device_free_vram_bytes()
    released = False
    try:
        from backend import memory_management

        try:
            memory_management.soft_empty_cache(True)
        except TypeError:
            memory_management.soft_empty_cache()
        released = True
    except Exception:
        logger.debug("Model Chain: the host has no cache-emptying entry point", exc_info=True)
    if not released:
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            logger.debug("Model Chain: could not empty the allocator cache", exc_info=True)
            return 0
    return max(device_free_vram_bytes() - before, 0)


def total_vram_bytes() -> int:
    try:
        from backend import memory_management

        return int(memory_management.get_total_memory(memory_management.get_torch_device()))
    except Exception:
        return 0


def free_ram_bytes() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return 0


def total_ram_bytes() -> int:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        return 0


DEFAULT_BUDGET_FRACTION = 0.6
"""Share of system RAM the cache may hold by default.

This is a *ceiling*, not a reservation. The real guard is the live free-RAM
check in ``_stash_current``, which refuses an entry that would push available
memory below ``RAM_RESERVE_BYTES``.

An earlier default of one third was too tight to be useful: a Flux.2 Klein
checkpoint with a Qwen3 text encoder occupies roughly 14 GB resident, so on a
32 GB machine the budget came to 10.6 GB and the model was refused outright --
every switch then cold-loaded from disk, which is exactly the cost this cache
exists to avoid. Because weights are *moved* between devices rather than
copied, the cache mostly holds whichever model is not currently in VRAM, so a
ceiling near a large model's full size is the useful setting.
"""


def cache_budget_bytes() -> int:
    """Ceiling for RAM held by the cache (section 4.5)."""
    from modules import shared

    configured = getattr(shared.opts, "model_chain_ram_budget_gb", 0) or 0
    if configured > 0:
        return int(configured * _GB)

    total = total_ram_bytes()
    if total <= 0:
        # System RAM could not be queried. Refusing to cache is the fail-safe
        # answer: models reload from disk, which is slow but cannot OOM the
        # host. Set the budget explicitly in Settings to override this.
        logger.warning(
            "Model Chain: unable to detect system RAM; the model cache is disabled. "
            'Set "Model Chain: max system RAM for model cache (GB)" in Settings to enable it.'
        )
        return 0

    return int(total * DEFAULT_BUDGET_FRACTION)


def default_ram_budget_gb() -> float:
    total = total_ram_bytes()
    if total <= 0:
        return 16.0
    return round(total / _GB / 3, 1)


# --------------------------------------------------------------------------- #
# Residency planning (section 6.6)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ResidencyPlan:
    kind: str
    """One of ``warm``, ``dual``, ``offload``, ``disk`` or ``unavailable``."""
    message: str

    @property
    def is_warning(self) -> bool:
        return self.kind in ("disk", "unavailable")


def plan(target_name: str, modules=None) -> ResidencyPlan:
    """Predict what the switch to ``target_name`` will cost, for the UI status line."""
    if not target_name or target_name in ("None", "none"):
        return ResidencyPlan("unavailable", "No Stage 2 model selected.")

    info = checkpoint_info(target_name)
    if info is None:
        return ResidencyPlan("unavailable", f'Checkpoint "{target_name}" was not found.')

    from modules import shared

    current = shared.sd_model
    current_size = loaded_size_bytes(current)
    target_size = file_size_bytes(target_name, modules)

    if _cache.has(_target_key_for(target_name, modules)):
        return ResidencyPlan(
            "warm",
            f"{info.name_for_extra} is cached in RAM — switch is a warm swap, no disk read.",
        )

    free_vram = free_vram_bytes()
    if free_vram <= 0:
        return ResidencyPlan(
            "unavailable",
            "Unable to query free VRAM — residency cannot be predicted.",
        )

    # Predict against the same figure make_vram_room() will act on, so the
    # pre-flight label does not promise dual residency the switch then breaks.
    target_required = vram_required_bytes(target_name, modules)
    if free_vram >= target_required:
        return ResidencyPlan(
            "dual",
            f"Both models fit in VRAM — no offload expected "
            f"({free_vram / _GB:.1f} GB free, {target_required / _GB:.1f} GB needed).",
        )

    budget = cache_budget_bytes()
    ram_headroom = min(free_ram_bytes() - RAM_RESERVE_BYTES, budget)
    if current_size and ram_headroom >= current_size:
        return ResidencyPlan(
            "offload",
            f"Insufficient VRAM for both — Model A will offload to system RAM "
            f"({free_vram / _GB:.1f} GB VRAM free, {target_size / _GB:.1f} GB needed).",
        )

    return ResidencyPlan(
        "disk",
        f"Insufficient RAM for cache — Model A will reload from disk on switch "
        f"(needs {current_size / _GB:.1f} GB, {max(ram_headroom, 0) / _GB:.1f} GB available to the cache).",
    )


def _target_key_for(name: str, modules=None) -> str:
    """Best-effort cache key for a checkpoint that is not currently selected.

    Mirrors how ``main_entry.refresh_model_loading_parameters`` builds
    ``forge_loading_parameters`` -- same keys, same order, same sorted module
    list -- so the prediction matches the real key without mutating any global
    state.
    """
    try:
        from modules import shared
        from modules_forge.main_entry import forge_unet_storage_dtype_options

        info = checkpoint_info(name)
        if info is None:
            return ""
        unet_storage_dtype, _ = forge_unet_storage_dtype_options.get(
            shared.opts.forge_unet_storage_dtype, (None, False)
        )
        resolved = resolve_modules(modules)
        if resolved is None:
            resolved = current_modules()
        return str(
            dict(
                checkpoint_info=info,
                additional_modules=resolved,
                unet_storage_dtype=unet_storage_dtype,
            )
        )
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Residency control
# --------------------------------------------------------------------------- #


def _stash_current(stage: str = "", protect: str | None = None) -> None:
    """Move the currently loaded model into the cache before it is displaced.

    ``stage`` is which stage this model was serving, and is carried on the entry
    so its prepared LoRA state is only ever offered back to the same stage.

    ``protect`` is the cache key of the model about to be swapped *in*, which
    must survive making room for this one. Callers know it; the cache's recency
    order does not, and would evict it first.
    """
    from modules.sd_models import model_data

    model = model_data.sd_model
    if not _is_real_model(model):
        return

    key = _loaded_model_key()
    if not key:
        logger.warning(
            "Model Chain: cannot identify the loaded checkpoint, so it will not be cached"
        )
        return

    flags = snapshot_model_flags()
    preservable, unpreservable_because = mc_lora.is_preservable(flags)
    lora_state = mc_lora.state_of(model)

    if _cache.has(key):
        existing = _cache.get(key)  # refresh recency
        # The same object can come back through here having been used by the
        # other stage, or with a different LoRA applied. The entry describes
        # what is being put away *now*, not what was put away last time.
        existing.lora_state = lora_state
        existing.lora_preservable = preservable
        existing.stage = stage or existing.stage
        return

    info = getattr(model, "sd_checkpoint_info", None)
    name = info.name_for_extra if info is not None else "(unknown)"
    size = loaded_size_bytes(model) or file_size_bytes(name)

    if lora_state and not preservable:
        logger.info(
            "Model Chain: %s keeps no reusable LoRA state — %s", mc_log_privacy.model_file(name), unpreservable_because
        )

    # What the cache may grow to right now: whatever it already holds, plus the
    # RAM actually free beyond the reserve. Expressing it this way lets admit()
    # evict older entries to make room instead of refusing outright, and keeps
    # the ceiling honest as free memory changes.
    headroom = max(free_ram_bytes() - RAM_RESERVE_BYTES, 0)
    budget = min(cache_budget_bytes(), _cache.total_bytes() + headroom)

    entry = _Entry(
        key=key,
        checkpoint_name=name,
        sd_model=model,
        size_bytes=size,
        model_flags=flags,
        lora_state=lora_state,
        lora_preservable=preservable,
        stage=stage,
    )

    global _last_refusal

    if _cache.admit(entry, budget, protect=protect):
        _last_refusal = None
        logger.info(
            "Model Chain: holding %s in the RAM cache (%.1f GB; cache now %.1f GB of %.1f GB budget)",
            mc_log_privacy.model_file(name),
            size / _GB,
            _cache.total_bytes() / _GB,
            budget / _GB,
        )
    else:
        _last_refusal = name
        # Say which of the two it is. "Not enough RAM" alone reads as a fault
        # when the cache has in fact just made the right choice on purpose.
        kept = protect is not None and _cache.has(protect)
        logger.warning(
            "Model Chain: not enough system RAM to cache %s (%.1f GB needed, %.1f GB available to "
            "the cache)%s%s — it will reload from disk on every switch. Raise "
            '"Model Chain: max system RAM for model cache (GB)" in Settings if you have the RAM.',
            mc_log_privacy.model_file(name),
            size / _GB,
            budget / _GB,
            ", and the model about to be swapped in was kept in preference to it" if kept else "",
            _llm_ram_note(),
        )


def _llm_ram_note() -> str:
    """Whether a RAM-backed language model is why this cache cannot grow.

    Section 10.9's addition, and it is *only* visibility. The admission
    arithmetic above is unchanged and correct as it stands: it reads live
    available memory, so a processor-resident llama-server has already reduced
    what the cache may take without anybody having to model it. What was
    missing was the sentence saying so -- otherwise the message points at the
    RAM-budget setting, and raising that setting cannot conjure memory another
    process is holding.

    Never adds LLM memory back as though the cache could have it. Deciding to
    stop a running language model is the broker's, and it is not made here.
    """
    try:
        import mc_broker

        held = int(mc_broker.llm_host_ram_bytes())
    except Exception:
        return ""
    if held <= 0:
        return ""
    return (f", while a language model configured for system RAM is using about "
            f"{held / _GB:.1f} GB of it")


def _rebuild_reason(entry: _Entry, stage: str) -> str | None:
    """Why a restored model may not keep its prepared LoRA state, or "" when it
    may, or None when there is no LoRA state either way.

    Pure: it decides and touches nothing, so the two restore paths can ask it
    before they install a model -- which matters for a blob (see
    :mod:`mc_lora_ram`), where the answer to "rebuild" is not an invalidation
    but a reload from disk, decided while the cache entry is still a cache
    entry and not the loaded model.
    """
    model = entry.sd_model
    live = mc_lora.state_of(model)

    if live is None and entry.lora_state is None:
        return None

    if not option(OPT_PRESERVE_LORA, True):
        return "preserving prepared LoRA state is disabled in Settings"

    if not entry.lora_preservable:
        return "this backend rebuilds its LoRA state rather than moving it"

    if entry.stage and stage and entry.stage != stage:
        # Same checkpoint on both stages. The state on the object belongs to
        # whichever stage last ran; handing it to the other one is exactly the
        # cross-stage leak this extension must not have.
        return f"the prepared state belongs to {entry.stage}, not {stage}"

    if live != entry.lora_state:
        # Something moved the hash on while the model sat in the cache. We do
        # not know what, so we do not trust it.
        return "its LoRA state changed while it was cached"

    return ""


def _restore_prepared_state(entry: _Entry, stage: str) -> str:
    """Decide whether a restored model may keep its prepared LoRA state.

    Preserving is the default and costs nothing to do -- the host's own early
    return handles it, and this function's whole job is to spot the cases where
    that early return would be wrong and take it away.

    Returns ``"preserved"``, ``"rebuilt"`` or ``"none"`` (there was no LoRA
    state either way), which is what the caller logs.
    """
    reason = _rebuild_reason(entry, stage)
    if reason is None:
        return "none"
    if reason:
        mc_lora.invalidate(entry.sd_model, f"{entry.checkpoint_name}: {reason}")
        return "rebuilt"
    return "preserved"


def _blob_barred(entry: _Entry, stage: str) -> str:
    """Why a cached *blob* cannot come back as it is, or "".

    A blob's merged weights are the model (:mod:`mc_lora_ram`), so "rebuild its
    LoRA state" -- the answer for an ordinary model whose state cannot be
    trusted -- would have the host merge the next set on top of the one baked
    in. For a blob the only honest rebuild is the checkpoint read from disk, so
    the entry is dropped and the caller takes its cold path.
    """
    import mc_lora_ram

    if not mc_lora_ram.is_blob(entry.sd_model):
        return ""
    return _rebuild_reason(entry, stage) or ""


def _log_restored(entry: _Entry, prepared: str) -> None:
    """One line saying what came back and whether its LoRA state came with it."""
    if prepared == "preserved":
        detail = " with its prepared LoRA state intact"
    elif prepared == "rebuilt":
        detail = "; its LoRA state will be rebuilt"
    else:
        detail = ""

    logger.info("Model Chain: restored %s from the RAM cache%s", mc_log_privacy.model_file(entry.checkpoint_name), detail)


def invalidate_prepared_state(reason: str = "") -> bool:
    """Force the loaded model's LoRA state to be rebuilt before it is next used.

    The failure valve for section 4.5's "never poison a cached model" rule. A
    LoRA that raised half way through application leaves the host believing a
    state is applied that partly is not, and because Model Chain keeps the model
    object rather than reloading it, that belief would outlive the job that
    caused it. Throwing the belief away costs one re-application.
    """
    try:
        import mc_lora_ram
        from modules.sd_models import model_data

        if mc_lora_ram.is_blob(model_data.sd_model):
            # A blob has no state to rebuild from: its merged weights are the
            # model. The one way to make the host start over is the checkpoint
            # read again, and nothing is ever merged on top of a blob.
            return bool(drop_image_model(f"Cold LoRA — {reason or 'its LoRA state cannot be trusted'}"))
        return mc_lora.invalidate(model_data.sd_model, reason)
    except Exception:
        logger.debug("Model Chain: could not invalidate the prepared LoRA state", exc_info=True)
        return False


def ensure_resident(name: str, modules=None) -> str:
    """Make ``name`` the loaded checkpoint, and report how it got there.

    ``modules`` is the VAE / text encoder selection for this checkpoint; None
    inherits whatever is currently selected. Because the host folds the module
    list into ``forge_loading_parameters``, a checkpoint paired with its own
    VAE and text encoder is a distinct cache entry -- which is what lets Stage 1
    and Stage 2 hold different encoders in memory at the same time.

    Returns ``"unchanged"``, ``"warm"`` (restored from the RAM cache) or
    ``"cold"`` (read from disk). This is the only entry point the orchestration
    code uses to change models; it knows nothing about slots.
    """
    from modules import processing, sd_models, shared
    from modules.sd_models import model_data
    from modules_forge import main_entry

    # A preload may still be moving Stage 1's weights. Never move models
    # underneath it -- wait, then proceed against a settled state. The lock is
    # belt and braces on top of the join: joining a thread that has already
    # finished starting a *second* one would otherwise be a race, and this way
    # serialisation does not depend on getting that ordering right.
    join_preload()

    info = checkpoint_info(name)
    if info is None:
        raise ModelChainError(f'Stage 2 checkpoint "{name}" was not found.')

    with _model_lock:
        resolved_modules = resolve_modules(modules)

        if _is_real_model(model_data.sd_model):
            current_info = getattr(model_data.sd_model, "sd_checkpoint_info", None)
            same_checkpoint = current_info is not None and current_info.filename == info.filename
            same_modules = resolved_modules is None or resolved_modules == current_modules()
            if same_checkpoint and same_modules:
                # Both stages on one checkpoint. There is no swap and therefore
                # no cache entry involved, so the host's own hash comparison is
                # the only thing deciding what happens to the LoRA state -- which
                # is correct, and is why nothing here interferes with it.
                return "unchanged"

        # Predicted without touching any global state, so it can be known
        # *before* the stash below -- which is the only place it is useful.
        # Evicting Stage 2 here to make room for Stage 1 is the expensive
        # mistake of the two: the swap that follows is the one that would have
        # been warm, and instead it reads the whole checkpoint back off disk.
        incoming_key = _target_key_for(name, resolved_modules) or None

        _stash_current(stage=STAGE_1, protect=incoming_key)

        # Let the host recompute loading parameters, dynamic LoRA flags and the
        # checkpoint selection. save=False keeps this transient switch out of the
        # user's config.json. Both changes are made with refresh=False and followed
        # by a single refresh, the same way the host's own hires-fix pass swaps
        # checkpoint and modules together.
        main_entry.checkpoint_change(name, None, save=False, refresh=False)
        if resolved_modules is not None:
            main_entry.modules_change(resolved_modules, None, save=False, refresh=False)
        main_entry.refresh_model_loading_parameters()

        target_key = _loading_parameters_key()
        entry = _cache.get(target_key)

        if entry is not None and _is_real_model(entry.sd_model):
            barred = _blob_barred(entry, STAGE_2)
            if barred:
                # A blob that may not keep its baked LoRA has no warm path: the
                # host must read the checkpoint, so the entry goes and the
                # reload below is the cold one it would have been without a
                # cache. Nothing is merged on top of a blob.
                _cache.drop(target_key)
                logger.info("Model Chain: %s carries a cold LoRA and %s — reloading it from "
                            "disk rather than merging on top of it", mc_log_privacy.model_file(entry.checkpoint_name),
                            barred)
                entry = None

        if entry is not None and _is_real_model(entry.sd_model):
            # Warm path: pointer swap. forge_model_reload() will return early, so no
            # unload_all_models() runs and VRAM is reclaimed only on demand.
            model_data.set_sd_model(entry.sd_model)
            model_data.forge_hash = target_key
            shared.opts.data["sd_checkpoint_hash"] = entry.sd_model.sd_checkpoint_info.sha256
            # The loader did not run, so re-apply the globals it would have set:
            # the model flags, and the latent scale that sizes the next pass --
            # and leave the engine as empty of pictures as a load would.
            _apply_model_flags(entry.model_flags)
            _apply_latent_scale(entry.sd_model)
            _start_without_references(entry.sd_model)
            prepared = _restore_prepared_state(entry, STAGE_2)
            processing.need_global_unload = False
            _log_restored(entry, prepared)
            return "warm"

        sd_models.forge_model_reload()
        return "cold"


def restore_selection(name: str, modules=None) -> None:
    """Point the UI selection and loading parameters back at Stage 1's pair.

    Both halves have to go back: restoring the checkpoint but leaving Stage 2's
    VAE and text encoder selected would silently change what Stage 1 loads next
    time, and would leave the user's VAE/TE dropdown showing Stage 2's files.

    Deliberately does *not* reload. Section 3.1 allows exactly one checkpoint
    switch per Generate click, so the swap back to Model A is deferred to the
    start of the next generation, where ``reinstate_pending()`` turns it into a
    warm pointer swap.
    """
    global _pending_restore

    info = checkpoint_info(name)
    if info is None:
        return

    from modules_forge import main_entry

    main_entry.checkpoint_change(name, None, save=False, refresh=False)
    if modules is not None:
        main_entry.modules_change(modules, None, save=False, refresh=False)
    main_entry.refresh_model_loading_parameters()
    _pending_restore = name


def reinstate_pending() -> bool:
    """Warm-swap the selected checkpoint back in, if we left a different one loaded.

    Called at the top of every generation. Returns True when a swap happened.
    """
    global _pending_restore

    from modules import processing
    from modules.sd_models import model_data

    with _model_lock:
        if _pending_restore is None:
            return False

        key = _loading_parameters_key()
        entry = _cache.get(key)
        if entry is None or not _is_real_model(entry.sd_model):
            # Nothing cached: leave it to forge_model_reload() to load from disk.
            _pending_restore = None
            return False

        if model_data.sd_model is entry.sd_model:
            _pending_restore = None
            return False

        # Held in a local across the stash below. Stashing Stage 2's model can
        # evict this very entry -- the two models are the two largest things in
        # the cache, and Stage 2's arrival is exactly when the budget runs out
        # -- so the entry must not be re-read afterwards.
        restored = entry.sd_model

        barred = _blob_barred(entry, STAGE_1)
        if barred:
            # See ensure_resident: a blob whose baked LoRA may not come back as
            # it is has no warm path. Stage 2's model is still put away, and the
            # host reads Stage 1 from disk.
            _cache.drop(key)
            logger.info("Model Chain: %s carries a cold LoRA and %s — Stage 1 reloads from "
                        "disk rather than merging on top of it", mc_log_privacy.model_file(entry.checkpoint_name), barred)
            capture_stage_2_components()
            _stash_current(stage=STAGE_2)
            _pending_restore = None
            return False

        # The outgoing model is Stage 2's, and this is the last moment it is
        # reachable. Both the preload and an ordinary Generate come through here.
        # Stage 1 is protected: it is the least recently used entry precisely
        # because it has been waiting for this moment, and it is about to be
        # installed on the very next line.
        capture_stage_2_components()
        _stash_current(stage=STAGE_2, protect=key)

        if not _is_real_model(restored):
            # Belt and braces. Installing a null model here would leave the host
            # with nothing loaded and forge_hash still asserting otherwise,
            # which wedges every following generation rather than costing this
            # one a reload. A cold load is the safe answer.
            logger.warning(
                "Model Chain: the cached %s went away during the swap back; "
                "Stage 1 will be loaded from disk instead",
                _pending_restore,
            )
            _pending_restore = None
            return False

        model_data.set_sd_model(restored)
        model_data.forge_hash = key
        _apply_model_flags(entry.model_flags)
        _apply_latent_scale(restored)
        _start_without_references(restored)
        prepared = _restore_prepared_state(entry, STAGE_1)
        processing.need_global_unload = False
        _log_restored(entry, prepared)
        _pending_restore = None
        return True


def ensure_model_loadable() -> bool:
    """Clear a stale loading hash when nothing is actually loaded.

    ``forge_model_reload`` returns early whenever ``forge_hash`` still matches
    the current loading parameters, handing back whatever ``model_data.sd_model``
    holds. If that is empty while the hash goes on asserting a load, every
    generation dies on a null model and retrying cannot help -- the only way out
    is restarting the WebUI.

    Model Chain writes ``forge_hash`` by hand to make its warm swaps work, so
    Model Chain is what should check the invariant those swaps depend on.
    Clearing the hash costs one disk load and gives the user back a working UI.
    Returns True when something was actually wrong.
    """
    try:
        from modules.sd_models import model_data

        if _is_real_model(model_data.sd_model) or not model_data.forge_hash:
            return False

        logger.warning(
            "Model Chain: no model is loaded, but the host still holds a loading hash — "
            "clearing it so this generation loads from disk instead of failing on a null "
            "model. If you saw this after a chained generation, please report it."
        )
        model_data.forge_hash = ""
        forget_stitch_memo()
        return True
    except Exception:
        logger.warning("Model Chain: failed to check the loaded-model state", exc_info=True)
        return False


def last_refusal() -> str | None:
    """Name of the last model the cache refused, or None."""
    return _last_refusal


# -- Stage 1 preload ------------------------------------------------------- #
#
# Restoring Stage 1 is two separate costs. reinstate_pending() does the cheap
# half -- a pointer swap out of the RAM cache -- but the weights themselves are
# still in system RAM at that point, and the expensive half happens lazily when
# the sampler first asks for them. Deferring both to the next Generate click
# means the user waits through the whole move before a single step runs.
#
# Doing it eagerly at the end of the generation only helps if it overlaps the
# time the user spends looking at the result. Running it inline in postprocess()
# would not overlap anything: the gallery is not populated until the generation
# call returns, so an inline preload would simply move the same wait to before
# the images appear and gain nothing. Hence a background thread.
#
# The thread is joined by every entry point of this module that touches models,
# so the extension can never race itself: the worst case is that the user clicks
# Generate immediately and waits exactly as long as they would have anyway.
#
# "Preloaded" has to mean generation-ready, not "a thread ran". The worker
# therefore does three things and checks the third: it swaps Stage 1 back in, it
# makes room for it, and it moves its weights -- and then measures how much of
# the model the host actually reports resident, so the next generation can say
# warm, partially warm or cold and mean it.
#
# And a preload that goes wrong must cost one generation, not every generation.
# Two consecutive failures retire the feature for the session; a single failure
# leaves the model exactly where the host's own synchronous path expects to find
# it, which is the path the next Generate then takes.

_preload_thread: threading.Thread | None = None
_preload_reinstated = False

PRELOAD_FAILURE_LIMIT = 2
"""Consecutive failures before the preload takes itself out of service.

One failure is a bad moment -- a driver hiccup, a model that had just been
evicted underneath it. Two in a row is a machine where this does not work, and
continuing to try on every generation would be a failure loop: the user would
pay the exception, the log noise and the fallback on every click, forever.
"""

READY_FRACTION = 0.98
"""Share of the model that must be on the GPU to call a preload "ready".

Not 1.0. ``model_size()`` and what the host reports loaded are computed
differently enough that an exactly-full model can read a hair under, and a
preload that did its whole job should not be reported as partial because of a
rounding difference.
"""

_preload_failures = 0
_preload_disabled_reason: str | None = None
_preload_option_seen: bool | None = None


@dataclass(frozen=True)
class PreloadResult:
    """What the last preload achieved, in the terms the next generation needs."""

    state: str
    """``ready``, ``partial``, ``held``, ``nothing`` or ``failed``.

    ``held`` is the one that did not fail and did not finish: the weights were
    deliberately left in system RAM because the pass behind this warm-up is
    going to re-merge them. See :func:`mc_lora.will_rebake`.
    """
    key: str = ""
    """Loading-parameter key the preload warmed, for detecting a stale result."""
    checkpoint: str = ""
    moved_bytes: int = 0
    resident_bytes: int = 0
    model_bytes: int = 0
    seconds: float = 0.0
    detail: str = ""
    moved_seconds: float = 0.0
    """Seconds spent moving weights alone, with the swap and the bookkeeping out.

    Kept separately from :attr:`seconds` so the rate below it means something.
    A preload that spent thirty seconds reinstating a cached checkpoint and four
    moving 12 GB is not a 400 MB/s move, and the whole point of recording a rate
    is to be able to tell a RAM-speed move from a pagefile-speed one at a glance.
    """
    host_ram: str = ""
    """What system RAM looked like when the move finished. See
    :func:`mc_broker.describe_host_ram`."""
    kept_off: str = ""
    """What the warm-up left in system RAM on purpose -- the text encoder and
    VAE, under the setting that leaves them. See :func:`describe_encoders_left`."""

    @property
    def megabytes_per_second(self) -> float:
        """How fast the weights actually moved, or 0.0 when it cannot be said.

        The number this whole record exists for. Host-RAM pressure has no error
        and no exception to announce it -- the operating system simply serves
        the pages it kept and reads the rest off the pagefile -- so the rate is
        the only place it is visible at all. On one user's machine the same
        module moved at 1134 MB/s with RAM free and 154 MB/s without.
        """
        if self.moved_seconds <= 0 or self.moved_bytes <= 0:
            return 0.0
        return self.moved_bytes / self.moved_seconds / (1024 * 1024)


_preload_result: PreloadResult | None = None


def preload_enabled() -> bool:
    """Whether a preload may start, honouring the setting and the failure limit.

    Flipping the setting off and on again clears the failure count. That is the
    only in-session way back from the circuit breaker, and it is the obvious
    one: a user who has just changed something and wants to retry reaches for
    the switch, not for a restart.
    """
    global _preload_failures, _preload_disabled_reason, _preload_option_seen

    enabled = bool(option(OPT_PRELOAD, PRELOAD_DEFAULT))
    if enabled and _preload_option_seen is False:
        _preload_failures = 0
        _preload_disabled_reason = None
    _preload_option_seen = enabled

    if not enabled:
        return False
    return _preload_disabled_reason is None


RESTORE = "restore"
"""Swap a checkpoint this extension swapped out back in from the RAM cache."""

RESIDENT = "resident"
"""Move the loaded checkpoint's own weights the rest of the way onto the card."""

FROM_DISK = "from disk"
"""Have the host load the selected checkpoint, because nothing usable is loaded."""


def _preload_task(allow_disk_load: bool = False) -> str | None:
    """What warming Stage 1 would actually have to do, or None for nothing.

    Three kinds of work, and telling them apart is the difference between a
    warm-up that warms something and one that reports success having moved
    nothing:

    :data:`RESTORE`
        A checkpoint this extension swapped out is waiting to come back. Until
        this function existed it was the *only* reason a preload ever ran --
        and a plan with no Stage 2 never swaps anything out, so on a
        single-stage plan the preload had nothing to trigger it, ever. The
        model then sat in system RAM between generations while the warm-up
        reported, accurately and uselessly, that it had finished in 0.0s with
        the image model cold.

    :data:`RESIDENT`
        The selected checkpoint *is* the loaded one and its weights are not all
        on the card. This is the state a generation ends in: the host moves out
        what it needs to and leaves the rest wherever it landed. Every
        following generation then pays to move it back, and every LoRA is
        applied against weights that have to be walked across the bus first --
        which is why a slow LoRA and a cold model are one symptom, not two.

    :data:`FROM_DISK`
        Nothing usable is loaded at all, or the selection has moved somewhere
        the cache cannot answer for. Only offered when the caller asks for it,
        because reading a checkpoint off disk is the one job here that is
        expensive whether or not anybody is waiting on it -- which makes it
        right for an explicit warm-up and wrong for the background pass that
        follows every generation.
    """
    if _pending_restore is not None:
        return RESTORE

    if not _is_real_model(model_data_sd_model()):
        return FROM_DISK if allow_disk_load else None

    try:
        selection, loaded = _loading_parameters_key(), _loaded_model_key()
    except Exception:
        selection = loaded = ""
    if selection and loaded and selection != loaded:
        # The UI points at something else. Installing a cache entry from here
        # is reinstate_pending()'s job and it has no pending restore to work
        # from, so the host's own loader is the honest answer.
        return FROM_DISK if allow_disk_load else None

    resident, total = _loaded_residency()
    if total <= 0:
        # Residency cannot be measured. Moving weights on a guess is how a
        # warm-up becomes the thing it was added to prevent.
        return None
    if resident >= total * READY_FRACTION:
        return None  # already where the next generation needs it

    return RESIDENT


def preload_async(width: int = 0, height: int = 0, *, allow_disk_load: bool = False,
                  force: bool = False, prompts: tuple = ()) -> bool:
    """Start warming Stage 1's weights into VRAM in the background.

    ``width``/``height`` size the VRAM budget, and are the *current*
    generation's Stage 1 size because the next one's is not knowable yet. That
    only affects how much room is freed, and ``before_process`` re-checks
    against the real size before Stage 1 runs.

    ``prompts`` are the prompts the generation behind this warm-up will hand the
    host, and they are what lets the warm-up decline to place weights the pass
    is about to move straight back off the card -- see :func:`mc_lora.will_rebake`.
    Empty is "not known", which is the honest answer from the background pass
    *after* a generation, and it holds nothing back.

    ``allow_disk_load`` permits the expensive case -- see :func:`_preload_task`.
    ``force`` runs even with the preload setting off, and is for :mod:`mc_arm`:
    that setting is consent to a background thread after every generation,
    which is not the same question as "load what this generation needs before
    it starts", and a user who turned the warm-up on and got a language model
    and no image model had answered the second question, not the first. The
    circuit breaker still applies to both -- a machine where this does not work
    is a machine where it does not work however it was asked for.

    Returns True if a preload was started.
    """
    global _preload_thread, _preload_result

    if not preload_enabled() and not (force and _preload_disabled_reason is None):
        return False

    # Before the task is decided, not after: an in-flight preload is moving the
    # very state that decision reads.
    join_preload()

    task = _preload_task(allow_disk_load)
    if task is None:
        return False

    _preload_result = None
    _preload_thread = threading.Thread(
        target=_preload_worker,
        args=(width, height, task, tuple(prompts or ())),
        name="model-chain-preload",
        daemon=True,
    )
    _preload_thread.start()
    return True


def join_preload(timeout: float | None = None) -> None:
    """Wait for any in-flight preload to finish.

    Waiting is always the right answer, even when it is the user's Generate
    click doing the waiting: the work being waited on is work that click needs
    doing anyway, so the wait is never wasted. It is logged when it is long
    enough to notice, so a slow first generation has a visible explanation.
    """
    global _preload_thread

    thread = _preload_thread
    if thread is None or thread is threading.current_thread():
        return

    started = time.perf_counter()
    thread.join(timeout)
    waited = time.perf_counter() - started

    if not thread.is_alive():
        _preload_thread = None
        if waited > 0.5:
            logger.info(
                "Model Chain: waited %.1fs for the Stage 1 preload to finish before continuing",
                waited,
            )
    elif timeout is not None:
        logger.warning(
            "Model Chain: the Stage 1 preload is still running after %.1fs; "
            "this generation will wait for the model lock rather than race it",
            waited,
        )


def consume_preload() -> bool:
    """True once if a background preload already moved Stage 1's weights.

    Swapped in from the cache, loaded from disk or topped up where they sat --
    all three leave VRAM looking different from however the last generation
    left it, and all three therefore have the same consequence here.

    Lets ``before_process`` tell "nothing to do" apart from "already done", so
    the VRAM budget still gets checked against this generation's real size.

    A preload whose result no longer describes the selected checkpoint does not
    count. Changing checkpoint, VAE, text encoder or storage dtype in the UI
    after the last job supersedes the preloaded state, and claiming the swap
    happened would skip the VRAM budgeting for a model the host is about to load
    from scratch.
    """
    global _preload_reinstated, _preload_result

    was_reinstated, _preload_reinstated = _preload_reinstated, False

    if was_reinstated and _stale_preload():
        logger.info(
            "Model Chain: the Stage 1 preload was superseded by a checkpoint or "
            "module change; loading the current selection instead"
        )
        _preload_result = None
        return False

    return was_reinstated


def _stale_preload() -> bool:
    """Whether the last preload warmed something other than what is now selected."""
    result = _preload_result
    if result is None or not result.key:
        return False

    try:
        return result.key != _loading_parameters_key()
    except Exception:
        return False


def preload_result() -> PreloadResult | None:
    """The last preload's outcome, or None if none has run since the last job."""
    return _preload_result


def preload_disabled_reason() -> str | None:
    """Why the preload took itself out of service this session, if it did."""
    return _preload_disabled_reason


def _host_torch_context():
    """The grad-mode context the host loads models under, for use off its thread.

    ``torch.inference_mode`` is thread-local, and the host holds it for the
    whole of a generation -- so every model load it performs produces *inference
    tensors*, and the weights of a checkpoint carry that property with them.

    A background thread starts with grad enabled instead. Loading or patching
    weights there produces tensors of the other kind, and mixing the two is not
    a slow path but a hard failure: the first sampling step raises
    ``RuntimeError: Inference tensors do not track version counter``. On-the-fly
    LoRA patching makes this far more likely, because then every load rewrites
    the weights rather than just moving them.

    Entering the same context here means the preload leaves the model in the
    state the host's own loader would have left it in.
    """
    try:
        import torch

        return torch.inference_mode()
    except Exception:
        import contextlib

        return contextlib.nullcontext()


def _loading_key_or_blank() -> str:
    """:func:`_loading_parameters_key`, and never a reason to fail a preload."""
    try:
        return _loading_parameters_key()
    except Exception:
        return ""


def _held_for_a_rebake(prompts: tuple) -> str:
    """Why this warm-up must not move weights onto the card, or "" to go ahead.

    The whole of the judgement is :func:`mc_lora.will_rebake`; what is added
    here is that it is only asked when the caller knows what the pass wants.
    The background warm-up that runs *after* a generation does not -- the next
    prompt has not been typed -- and it is also the cheap case, topping a
    resident model back up by a few hundred megabytes. It passes no prompts and
    is never held.

    Never raises. A host this cannot read is a host the warm-up behaves on
    exactly as it did before this existed.

    Why this became necessary when it did
    -------------------------------------
    None of the host machinery involved changed recently -- ``partially_load``,
    the ``current_weight_patches_uuid`` stamp and ``unpatch_model``'s move to
    the offload device are all byte-identical across the Forge Neo update the
    reporting user had just installed. What changed is this extension's own
    #191, which let a warm-up's disk load consume ``need_global_unload``.

    That flag being consumed means ``manage_model_and_prompt_cache`` no longer
    calls ``unload_all_models()`` after a warm-up -- and that call was, by
    accident, what kept the first generation of a session safe. It reaches
    ``model_unload`` -> ``detach(unpatch_weights=True)`` ->
    ``unpatch_model(offload_device, unpatch_weights=True)``, which clears the
    stamp on its way past. So the first pass used to start from an unstamped
    model whatever the prompt asked for, and took the single-pass branch.

    #191 fixed a real double load and is not undone by this. The placement is
    what is held, and only when it is provably about to be undone.
    """
    if not prompts:
        return ""
    try:
        return mc_lora.will_rebake(model_data_sd_model(), *prompts)
    except Exception:
        logger.debug("Model Chain: could not tell whether this pass will re-merge "
                     "the weights; warming as usual", exc_info=True)
        return ""


def _preload_worker(width: int, height: int, task: str = RESTORE,
                    prompts: tuple = ()) -> None:
    global _preload_reinstated, _preload_result, _preload_failures
    global _preload_resident, _preload_target

    started = time.perf_counter()
    try:
        with _model_lock, _host_torch_context():
            if task == RESTORE:
                # reinstate_pending() re-reads the live selection, so a checkpoint
                # changed in the UI since the generation ended is handled correctly
                # here: either it is cached and gets swapped in, or this returns
                # False and the next generation loads it from disk as usual.
                if not reinstate_pending():
                    _preload_result = PreloadResult(
                        "nothing", detail="Stage 1 was already the loaded model"
                    )
                    return
            elif task == FROM_DISK:
                if not _load_selected_from_disk():
                    _preload_result = PreloadResult(
                        "nothing", detail="no checkpoint is selected to load"
                    )
                    return

            # Set before anything can fail. It means "weights moved since the
            # last generation budgeted for them", which is true after all three
            # tasks, and it is what tells the next generation to work its VRAM
            # budget out again rather than inherit one -- especially if the rest
            # of this went wrong.
            _preload_reinstated = True

            from modules import shared

            name = shared.opts.sd_model_checkpoint

            # What is held back is the *placement*, and only when it provably
            # will not survive the pass. The load itself still happened: the
            # host has built the model, resolved its modules and consumed its
            # unload flag. The weight bytes have not been read, and that is not
            # a saving being given up -- Forge opens a safetensors file through
            # ``safetensors.safe_open`` (backend/utils.py), so the tensors are
            # memory-mapped and the pages fault in when something first touches
            # them, which is the move to the card. Held, that read is paid once,
            # by the host's own load, with the LoRA merged in the same pass.
            # Unheld, it was paid here and then paid for again by the round trip.
            held = _held_for_a_rebake(prompts)
            if held:
                logger.info(
                    "Model Chain: Stage 1 is loaded but its weights are staying off the "
                    "card for this generation — %s. Moving them there first would cost the "
                    "move twice, because the host takes them off again to merge",
                    held,
                )
                _preload_result = PreloadResult(
                    state="held",
                    key=_loading_key_or_blank(),
                    checkpoint=name,
                    seconds=time.perf_counter() - started,
                    detail=held,
                )
                return

            # Never at a language model's expense. See make_vram_room: a
            # warm-up is not a generation, and the generation that does arrive
            # asks this same question for itself.
            make_vram_room(name, current_modules(), width, height, stage=STAGE_1,
                           reclaim_foreign=False,
                           moving=None if restore_encoders() else (warm_patchers() or None))
            # Timed on its own, so the rate on the line below is a rate for the
            # move rather than for the whole warm-up. The host-RAM reading that
            # goes beside it is taken *after* this block releases _model_lock --
            # see the note past the ``with`` -- which is a few milliseconds
            # later than the move and no less true for it.
            moving = time.perf_counter()
            moved = _load_current_to_gpu(width, height)
            moved_seconds = time.perf_counter() - moving

            resident, total = _loaded_residency()
            # What the next pass will be compared against. Measured through the
            # same patchers make_vram_room reads, so "the host took some back"
            # is a difference between two readings of one thing rather than
            # between two ways of asking.
            _preload_resident = _resident_bytes(_loaded_target_patchers(name))
            _preload_target = name
            ready = total > 0 and resident >= total * READY_FRACTION
            _preload_result = PreloadResult(
                state="ready" if ready else "partial",
                key=_loading_parameters_key(),
                checkpoint=name,
                moved_bytes=moved,
                resident_bytes=resident,
                model_bytes=total,
                seconds=time.perf_counter() - started,
                detail=mc_lora.describe(mc_lora.state_of(model_data_sd_model())),
                moved_seconds=moved_seconds,
                kept_off=describe_encoders_left(),
            )

            # Whatever is left over after Stage 1 is safely warm belongs to
            # Stage 2, not to the driver.
            warm_secondary(width, height)
    except Exception as exc:
        _record_preload_failure(exc)
        return

    # Outside _model_lock, deliberately, and it is not a nicety. The reading
    # asks the LLM runtime what it holds, which takes the runtime lock; a server
    # start holds that lock and may ask this module for VRAM, which takes
    # _model_lock. Asking from inside the lock is the cycle Runtime.release
    # documents -- two blocking acquires in opposite orders -- and it hangs the
    # whole WebUI on the one occasion a start and a preload overlap.
    import dataclasses

    _preload_result = dataclasses.replace(_preload_result, host_ram=_describe_host_ram())
    _preload_failures = 0
    _log_preload_result(_preload_result)


def _load_selected_from_disk() -> bool:
    """Have the host load the selected checkpoint, the way a generation would.

    ``forge_model_reload`` is the host's own loader, and the only thing that
    knows which of its several load paths a given checkpoint and module set
    needs. Nothing is reimplemented here and nothing is assembled here; what
    this adds is the *timing*, which is the whole of the warm-up's value. The
    same twenty seconds are spent either way -- the question this answers is
    whether they are spent while somebody watches a progress bar sit still.

    Returns False when there is nothing to load. An installation with no
    checkpoint selected is a legitimate state, not a failure, and the warm-up
    simply has no work in it.

    The flag, and why a load that does not clear it is a load thrown away
    ------------------------------------------------------------------------
    Forge Neo's ``process_images`` runs ``manage_model_and_prompt_cache``
    between every script's ``before_process`` and every script's ``process``::

        p.sd_model, just_reloaded = forge_model_reload()
        if need_global_unload and not just_reloaded:
            memory_management.unload_all_models()
        need_global_unload = False

    ``need_global_unload`` is set by ``refresh_model_loading_parameters`` --
    at startup, and whenever the checkpoint, VAE, text encoder or storage dtype
    selection changes -- and it means "flush everything before the next pass".
    The host's own first generation satisfies it by *being* the reload: its
    ``forge_model_reload`` loads the model, ``just_reloaded`` is true, nothing
    is unloaded, and the flag is consumed.

    A warm-up that ran ``forge_model_reload`` here, earlier, did that work and
    consumed nothing. So the host's call returned early, ``just_reloaded`` was
    false, the flag was still up, and ``unload_all_models`` moved every weight
    the warm-up had just placed straight back off the card. From a user's log
    with the warm-up on::

        12:53:11  warm-up finished in 31.6s — armed             (18.4 GB on the card)
        12:53:55  Stage 1 has 18.4 GB of weights in system RAM   (fourteen seconds later)
        Moving model(s) has taken 5.54 seconds
        Moving model(s) has taken 11.62 seconds                 (all of it, again)

    and with it off, one load of 26 seconds and nothing after. The warm-up was
    making the first generation slower.

    So the flag is cleared here exactly when the host would have cleared it:
    after a ``forge_model_reload`` that actually reloaded. The two warm-swap
    paths in this module already do the same (see ``ensure_resident`` and
    ``reinstate_pending``), for the same reason and with the same test
    ("otherwise manage_model_and_prompt_cache would undo the swap's benefit").
    A call that returned early is left alone: the flag was raised for a flush
    that has not happened, and it is not this function's to cancel.
    """
    from modules import processing, sd_models, shared
    from modules.sd_models import model_data

    name = getattr(shared.opts, "sd_model_checkpoint", "")
    if not name or checkpoint_info(name) is None:
        return False

    # A stale loading hash makes forge_model_reload() return early and hand
    # back whatever is loaded -- which here is nothing. Clearing it first is
    # the difference between a warm-up that loads the model and one that
    # cheerfully reports having loaded a null.
    ensure_model_loadable()
    result = sd_models.forge_model_reload()
    # The host answers (model, just_reloaded). Anything else is a host this was
    # not written against, and the conservative reading of it is "not reloaded":
    # leaving Forge's flag up costs one avoidable reload, clearing it wrongly
    # would skip a flush the host asked for.
    just_reloaded = isinstance(result, tuple) and len(result) == 2 and bool(result[1])
    if just_reloaded and hasattr(processing, "need_global_unload"):
        processing.need_global_unload = False
    return _is_real_model(model_data.sd_model)


def model_data_sd_model():
    """The loaded ``sd_model``, or None if the host cannot be reached."""
    try:
        from modules.sd_models import model_data

        return model_data.sd_model
    except Exception:
        return None


def _record_preload_failure(exc: BaseException) -> None:
    """Leave a failed preload in a state the next generation can simply ignore.

    Three things have to be true afterwards, and none of them involve retrying:

    * the model is somewhere the host's normal synchronous path can find it.
      It is: either the swap never happened, in which case nothing moved, or it
      did, in which case Stage 1 is the loaded model with its weights in RAM --
      exactly the state a generation starts from without any of this.
    * nothing carries a claim that is no longer true. The pinned encoders are
      dropped, and the prepared LoRA state is invalidated rather than trusted,
      because a load that raised part way through is precisely the case where
      the host's belief about what is applied may have outrun what is.
    * a machine where this keeps failing stops doing it.
    """
    global _preload_failures, _preload_disabled_reason, _preload_result

    logger.warning("Model Chain: Stage 1 preload failed", exc_info=True)

    clear_pinned_encoders()
    clear_stage_2_components()
    invalidate_prepared_state("a Stage 1 preload failed part-way through")

    _preload_failures += 1
    _preload_result = PreloadResult(
        "failed", detail=str(exc) or type(exc).__name__
    )

    if _preload_failures >= PRELOAD_FAILURE_LIMIT:
        _preload_disabled_reason = (
            f"it failed {_preload_failures} times in a row"
        )
        logger.warning(
            "Model Chain: the Stage 1 preload has failed %d times in a row and is now off "
            "for the rest of this session. Generations continue normally on the host's own "
            'load path. Toggle "%s" in Settings off and on to try again.',
            _preload_failures,
            OPT_PRELOAD,
        )


def _describe_host_ram(label: str = "") -> str:
    """:func:`mc_broker.describe_host_ram`, and never a reason to fail a preload."""
    try:
        import mc_broker

        return mc_broker.describe_host_ram(label)
    except Exception:
        return ""


def _moved_at(result: PreloadResult) -> str:
    """", moved at N MB/s" when the rate is knowable, and "" when it is not.

    Appended to both preload lines rather than only to the partial one. A rate
    is only readable as slow if the fast ones are on the record too, and the
    line that says a model warmed perfectly in four seconds is where the number
    to compare against comes from.
    """
    rate = result.megabytes_per_second
    return f", moved at {rate:,.0f} MB/s" if rate > 0 else ""


def _log_preload_result(result: PreloadResult | None) -> None:
    if result is None:
        return

    if result.state == "nothing":
        logger.debug("Model Chain: nothing to preload; %s", result.detail)
        return

    if result.state == "held":
        # Said at the moment it was decided, where the reason is, rather than
        # again here. Repeating it would put two lines in the log for one
        # decision and neither would be the one with the numbers on it.
        return

    if result.state == "ready":
        logger.info(
            "Model Chain: %s is in VRAM — %.1f GB resident after %.1fs (%.1f GB moved%s, %s). "
            "It stays there until something needs the room, so the next generation starts "
            "sampling immediately%s",
            mc_log_privacy.model_file(result.checkpoint),
            result.resident_bytes / _GB,
            result.seconds,
            result.moved_bytes / _GB,
            _moved_at(result),
            result.detail,
            f"; {result.kept_off}" if result.kept_off else "",
        )
        if result.host_ram:
            logger.info("Model Chain: system RAM as Stage 1 finished warming — %s",
                        result.host_ram)
        _log_evicted_during_sampling(result)
        return

    logger.info(
        "Model Chain: warmed %.1f GB of %.1f GB of %s in %.1fs%s — the next generation "
        "will move the rest on demand",
        result.resident_bytes / _GB,
        result.model_bytes / _GB,
        mc_log_privacy.model_file(result.checkpoint),
        result.seconds,
        _moved_at(result),
    )
    _log_evicted_during_sampling(result)
    # Said on this branch above all others. A preload that stopped short is the
    # symptom whose cause is never in the log next to it: the card had room --
    # it says so two lines up -- so what it ran out of was somewhere else, and
    # this is the reading that says where.
    if result.host_ram:
        logger.info(
            "Model Chain: Stage 1 stopped %.1f GB short of fully warm — system RAM at that "
            "moment: %s",
            max(result.model_bytes - result.resident_bytes, 0) / _GB, result.host_ram)


def _load_current_to_gpu(width: int = 0, height: int = 0) -> int:
    """Move the loaded checkpoint's weights onto the GPU now.

    This is exactly the work the sampler would otherwise trigger on the next
    Generate click, done through the host's own entry point so the model ends
    up in the state normal sampling produces rather than one this extension
    invented. Returns the bytes moved, as best as free VRAM can report it.

    The reserve is handed to the host rather than assumed: a load that filled
    the card would be undone moments later by the host partially unloading to
    make room for its own activations, which is the thrash this module exists
    to avoid.

    It is the *attainable* reserve, for the reason :func:`_attainable_headroom`
    gives and with a symptom of its own. ``load_models_gpu`` honours
    ``memory_required`` by loading less of the model, so a reserve larger than
    the card can spare beside these weights does not produce a warning -- it
    produces a preload that stops short, every time, and a generation that
    moves the remainder on demand. From a user's log: *warmed 15.9 GB of
    17.6 GB ... Stage 1 stopped 1.8 GB short of fully warm*, on a card with
    6.7 GB free, on every warm-up for the rest of the session.
    """
    from backend import memory_management
    from modules.sd_models import model_data

    every = model_patchers(model_data.sd_model)
    patchers = warm_patchers(model_data.sd_model)
    if not patchers:
        return 0

    before = free_vram_bytes()
    try:
        # The reserve is trimmed against the whole checkpoint, not against the
        # part being moved: it is the pass's headroom, and a pass runs with the
        # encoder on the card whenever a prompt had to be read first.
        memory_management.load_models_gpu(
            patchers,
            memory_required=_attainable_headroom(_patcher_bytes(every), width, height),
        )
    except TypeError:
        memory_management.load_models_gpu(patchers)
    return max(before - free_vram_bytes(), 0)


def _patcher_bytes(patchers: list) -> int:
    """What these patchers weigh, wherever they currently are. Zero if unknowable.

    Zero is the safe answer rather than a guess: it leaves the reserve trimmed
    against the whole card, which is what this module did before the trim knew
    about the model at all.
    """
    size = 0
    for patcher in patchers:
        try:
            size += int(patcher.model_size())
        except Exception:
            return 0
    return max(size, 0)


STAGE_1 = "Stage 1"
STAGE_2 = "Stage 2"

_pinned_patchers: list = []
"""Stage 1's text encoder and VAE, held resident across the Stage 2 switch."""


def capture_stage_1_encoders() -> int:
    """Remember Stage 1's text encoder and VAE so the Stage 2 switch can spare them.

    Called while Model A is still the loaded model, immediately before the
    switch. Only the encoders: the UNet is far too large to keep resident
    alongside Stage 2's, and it is also the one part of Model A that Stage 2
    genuinely has no use for.

    The encoders are the opposite case. They are a small fraction of a
    checkpoint but a large fraction of the *time*, because every switch pays to
    move them: a measured Krea 2 -> Flux.2 cycle spent 3.7s on Stage 1's text
    encoder against 5.6s on its UNet. Keeping them put removes that from every
    subsequent generation.

    Re-captured each generation, so pointing Stage 1 at a different checkpoint
    leaves at most one generation's worth of stale entries -- and those are
    dropped anyway by the ``current_loaded_models`` lookup in ``_pinned_keep``.

    Returns the number of patchers captured.
    """
    global _pinned_patchers

    _pinned_patchers = []
    if not option(OPT_PIN_ENCODERS, True):
        return 0

    try:
        from modules.sd_models import model_data

        _pinned_patchers = model_patchers(model_data.sd_model, attrs=("clip", "vae"))
    except Exception:
        logger.debug("Model Chain: could not capture Stage 1's encoders", exc_info=True)
        _pinned_patchers = []

    return len(_pinned_patchers)


def clear_pinned_encoders() -> None:
    """Stop sparing Stage 1's encoders."""
    global _pinned_patchers

    _pinned_patchers = []


def _loaded_entries_for(patchers: list) -> list:
    """The host's ``LoadedModel`` records for ``patchers`` that are on the GPU now.

    ``free_memory`` compares ``keep_loaded`` against its own registry entries,
    not against patchers, so the patchers have to be looked up. Matching on
    identity avoids depending on how ``LoadedModel`` defines equality.
    """
    if not patchers:
        return []

    try:
        from backend import memory_management

        registry = list(getattr(memory_management, "current_loaded_models", []))
    except Exception:
        return []

    wanted = {id(p) for p in patchers}
    return [entry for entry in registry if id(getattr(entry, "model", None)) in wanted]


def _entry_vram_bytes(entry) -> int:
    """VRAM held by one ``LoadedModel``, across host versions."""
    for attribute in ("model_loaded_memory", "model_memory"):
        method = getattr(entry, attribute, None)
        if not callable(method):
            continue
        try:
            size = int(method())
        except Exception:
            continue
        if size > 0:
            return size

    try:
        return int(entry.model.model_size())
    except Exception:
        return 0


def _all_resident_bytes() -> int:
    """VRAM held by every model the host currently has loaded."""
    try:
        from backend import memory_management

        registry = list(getattr(memory_management, "current_loaded_models", []))
    except Exception:
        return 0

    return sum(_entry_vram_bytes(entry) for entry in registry)


def _patcher_bytes(patchers: list) -> int:
    """Total size of those patchers, resident or not."""
    total = 0
    for patcher in patchers:
        try:
            total += int(patcher.model_size())
        except Exception:
            continue
    return total


def _residency_of(patchers: list) -> tuple[int, int]:
    """How much of those patchers is on the GPU, and how much there is in total."""
    return _resident_bytes(patchers), _patcher_bytes(patchers)


def _loaded_residency() -> tuple[int, int]:
    """The same, for what a warm-up moves of the checkpoint loaded right now.

    This is the measurement that lets "preloaded" mean generation-ready. The
    host reports partially loaded models honestly -- ``model_loaded_memory()``
    is the share actually on the card -- so comparing it against the patchers'
    full size distinguishes a model that is ready to sample from one that will
    still be moving weights when the first step runs.

    Measured over :func:`warm_patchers`, so a text encoder the warm-up leaves
    in system RAM on purpose is neither counted against readiness nor moved.
    """
    return _residency_of(warm_patchers())


def _loaded_target_patchers(target_name: str) -> list:
    """The target's own patchers, but only if it really is the loaded model.

    Both call sites reach ``make_vram_room`` *after* the switch, so the target
    is normally ``model_data.sd_model`` already. Verifying that rather than
    assuming it means a caller that gets the order wrong falls back to the
    conservative estimate instead of sizing the budget from the wrong model.
    """
    try:
        from modules.sd_models import model_data

        loaded = model_data.sd_model
        info = checkpoint_info(target_name)
        loaded_info = getattr(loaded, "sd_checkpoint_info", None)
        if info is None or loaded_info is None or loaded_info.filename != info.filename:
            return []
        return model_patchers(loaded)
    except Exception:
        return []


def _weights_bytes(target_name: str, modules, patchers: list) -> int:
    """How big this checkpoint's weights are, activations excluded.

    When the target is the loaded model its patchers report their real size, so
    use that in preference to the disk estimate. The file size is a proxy that
    can be wrong in either direction -- quantised formats read larger than they
    land, mixed-precision builds land larger than they read -- and being wrong
    here either wastes an eviction or leaves the pass short.

    Split out of :func:`_pass_requirement` because two questions want this
    number and only one of them wants the headroom on top of it. Activations
    are a VRAM cost; the *host* RAM the image side needs is the weights alone,
    because that is what Forge parks on the offload device and reads back.
    """
    size = _patcher_bytes(patchers)

    if size > 0:
        # The one moment a real figure for this checkpoint exists. Both stages
        # pass through here as they are switched to, so recording it is how the
        # *plan* -- built long before either is loaded -- stops having to guess
        # from a file size. See :func:`mc_plan.remember_weights`.
        _remember_measured_weights(target_name, modules, size)
        return size

    return int(file_size_bytes(target_name, modules) * (1.0 + VRAM_MODEL_OVERHEAD_FRACTION))


def _pass_requirement(target_name: str, modules, width: int, height: int, patchers: list,
                      batch: int = 1) -> int:
    """VRAM the pass needs in total: the model, resident, plus its activations."""
    size = _weights_bytes(target_name, modules, patchers)
    return size + _attainable_headroom(size, width, height, batch)


def picture_bytes(name: str, modules=None, width: int = 0, height: int = 0,
                  batch: int = 1) -> int:
    """VRAM one pass on ``name`` needs in all, as :func:`make_vram_room` prices it: weights as
    measured where they are loaded or were, else read off the files, and its activations."""
    patchers = _loaded_target_patchers(name)
    if patchers:
        return _pass_requirement(name, modules, width, height, patchers, batch)
    try:
        import mc_plan

        weights = int(mc_plan.measured_weights(name, modules))
    except Exception:
        weights = 0
    if weights > 0:
        return pass_bytes_from_weights(weights, width, height, batch)
    return vram_required_bytes(name, modules, width, height, batch)


def _remember_measured_weights(name: str, modules, size: int) -> None:
    """Tell the plan what this checkpoint really weighs. Never raises."""
    try:
        import mc_plan

        mc_plan.remember_weights(name, modules, size)
    except Exception:
        logger.debug("Model Chain: could not record the measured weights", exc_info=True)


def measured_weight_bytes(name: str, modules=None) -> int:
    """What ``name``'s weights really occupy on the card, or 0 if it is not loaded.

    A checkpoint file's size is a proxy and it is wrong in both directions:
    quantised formats read larger than they land, and a mixed-precision build
    lands larger than it reads. The extension's own a-priori figure is the file
    plus 15%, and on one user's Krea 2 setup that came to 21.4 GB against the
    17.8 GB Forge actually loaded -- 3.6 GB of a 24 GB card reserved for
    nothing.

    That is not a cosmetic error. The language model gets what the image plan
    does not need, so 3.6 GB of phantom reserve was the whole difference
    between a placement with layers on the GPU and one with the entire model in
    system RAM, running its prompts at 67 tokens a second instead of several
    hundred.

    So when the model is loaded, it is asked rather than estimated. Zero when
    it is not the loaded model, which the caller reads as "no measurement,
    use the estimate".
    """
    patchers = _loaded_target_patchers(name)
    if not patchers:
        return 0
    size = _patcher_bytes(patchers)
    if size > 0:
        _remember_measured_weights(name, modules, size)
    return size


def pass_bytes_from_weights(weights: int, width: int = 0, height: int = 0,
                            batch: int = 1) -> int:
    """A pass requirement built from a known weight figure rather than a file size.

    The same arithmetic :func:`_pass_requirement` performs, exposed for the
    plan, which has a measurement and no patchers to hand. The headroom is the
    attainable one -- trimmed to what the card could actually have given -- for
    the reason given there: a reserve larger than the card is not a demanding
    target but an impossible one.
    """
    weights = max(int(weights), 0)
    if weights <= 0:
        return 0
    return weights + _attainable_headroom(weights, width, height, batch)


def _attainable_headroom(model_bytes: int, width: int, height: int, batch: int = 1) -> int:
    """The reserve, less anything the card could not have given anyway.

    A requirement larger than the whole card is not a demanding target, it is an
    impossible one, and it fails in the worst available way: ``free_memory`` is
    asked for more than exists, so it evicts *everything* it is allowed to and
    still reports a shortfall, and the pass then runs having thrown away models
    it could have kept. A real log showed a 13.9 GB model asking for 24.3 GB on
    a 24 GB card, on every single generation.

    Trimming the reserve rather than the model is the right way round: the model
    has to be resident to sample at all, whereas the reserve is a margin, and a
    margin that cannot be honoured is better spent than pretended.
    """
    headroom = vram_headroom_bytes(width, height, batch)

    total = total_vram_bytes()
    if total <= 0:
        return headroom

    return max(min(headroom, total - model_bytes), 0)


def _resident_bytes(patchers: list) -> int:
    """VRAM those patchers are already holding."""
    return sum(_entry_vram_bytes(entry) for entry in _loaded_entries_for(patchers))


def _pinned_keep(required: int, stage: str) -> tuple[list, int]:
    """Entries to spare in this eviction, and the VRAM they hold.

    Pinning is only ever applied on the way *into* Stage 2, and only when the
    incoming pass still fits with the pinned encoders in place. That condition
    is not a nicety: pinning more than the card can spare is worse than not
    pinning at all, because ``free_memory`` would fall short of its target and
    ``load_models_gpu`` would then make up the difference by partially
    unloading while it loads -- the slow path this whole function exists to
    avoid. Failing to fit therefore drops the pin rather than the target.
    """
    if stage != STAGE_2 or not _pinned_patchers:
        return [], 0

    entries = _loaded_entries_for(_pinned_patchers)
    if not entries:
        return [], 0

    pinned = sum(_entry_vram_bytes(entry) for entry in entries)
    total = total_vram_bytes()

    if total <= 0 or total - pinned < required:
        logger.info(
            "Model Chain: not pinning Stage 1's encoders — %.1f GB of VRAM less "
            "%.1f GB pinned leaves too little for the %.1f GB %s pass",
            total / _GB,
            pinned / _GB,
            required / _GB,
            stage,
        )
        return [], 0

    return entries, pinned


FIT_TOLERANCE_BYTES = int(0.15 * _GB)
"""Shortfall small enough that acting on it costs more than it could save.

From a user's log, on a card holding an 18.4 GB checkpoint and a llama-server:

    freed 2.8 GB for the Stage 1 pass (2.2 GB -> 4.9 GB free): demoted the LLM
    reserve miss — Stage 1 exceeded the protected image budget by 0.0 GB;
        llama-server was emergency-evicted

A whole language model stopped -- its process, its prompt cache, a twenty-second
restart -- because a pass wanted very slightly more than was free. Not 2.8 GB
more. Not 0.1 GB more. *Zero point zero*, which is what a requirement estimated
to the byte and a driver reading taken a moment later will differ by roughly
half the time.

"Demote only because the incoming workload actually needs the memory" cannot be
evaluated at infinite precision against a number that was never that precise:
``required`` is a file size plus an overhead fraction plus the largest of four
activation floors, and none of those is exact. A pass that ends up a hundred
megabytes into the driver's spill path has lost something too small to measure;
the eviction that avoids it has not.

So a deficit inside this is treated as a fit. It is deliberately larger than any
plausible rounding difference and far smaller than anything worth evicting for.
"""


def make_vram_room(target_name: str, modules=None, width: int = 0, height: int = 0,
                   stage: str = STAGE_2, batch: int = 1, *,
                   reclaim_foreign: bool = True, moving: list | None = None) -> int:
    """Evict other models from VRAM if the Stage 2 pass will not otherwise fit.

    ``moving`` names the patchers a warm-up is about to move when that is not
    the whole checkpoint -- the diffusion model alone, under the setting that
    leaves the text encoder and VAE in system RAM. Room is then made for that
    part and for the pass's headroom, and none for weights being left where
    they are: budgeting the encoder's room for a warm-up that will not move it
    evicted things for nothing and reported the model short of warm.

    ``reclaim_foreign=False`` keeps the eviction inside the image family: this
    call may move image weights around, and may not take VRAM from a language
    model. It is what a *warm-up* asks for, and the distinction is the user's
    rule rather than an implementation detail --

        free VRAM for the image model when the image model needs it; the moment
        there is not enough VRAM to make an image, that is when the LLM goes

    -- and a background warm-up is not making an image. Nobody has pressed
    anything. Stopping llama-server there would be paying a model load, a
    thrown-away prompt cache and possibly a whole conversation for a generation
    that may never be requested, and the warm-up gains nothing a real pass
    would not have gained for itself moments later: ``_make_room_for_stage_1``
    runs on the generation that actually arrives, asks this same question, and
    reclaims then, when the need is real.

    So the warm-up takes what is genuinely free, and stops. A model it could
    not finish moving is reported partially warm, which is exactly what it is.

    This is the "demote only under pressure" half of the residency policy, and
    the warm-swap path is where it has to be applied explicitly. A warm swap
    deliberately skips ``unload_all_models()`` so both checkpoints can stay hot
    -- but when the incoming model plus its activations do *not* fit alongside
    the outgoing one, leaving the outgoing one resident is actively harmful:
    the host only frees what each individual ``load_models_gpu`` call asks for,
    which is far less than the whole pass needs.

    Freeing here goes through ``memory_management.free_memory``, which moves
    weights to their offload device rather than discarding them, so the evicted
    model stays in this cache and switching back to it is still warm.

    What the pass needs and what has to be *freed* are different numbers
    whenever the target is already partly on the GPU -- after a preload it may
    be entirely on the GPU. Asking to free the whole requirement in that state
    is self-defeating: the target's own weights are the biggest evictable thing
    present, so the eviction throws out exactly what the next pass is about to
    load and the load happens all over again. So the target's resident bytes are
    subtracted from the requirement, and its patchers are spared from eviction.

    Returns the number of bytes freed (0 when nothing needed doing).
    """
    own = _loaded_target_patchers(target_name)
    resident = _resident_bytes(own)
    if reclaim_foreign:
        # A generation, not a warm-up, so the residency in front of us is what a
        # real pass left behind and the comparison means something. Done before
        # the requirement is computed, so this pass is budgeted with what the
        # last one taught rather than one generation later.
        _observe_reclaim(target_name, resident)
    if moving is None:
        required = _pass_requirement(target_name, modules, width, height, own, batch)
        needed = max(required - resident, 0)
        headroom = 0
    else:
        size = _weights_bytes(target_name, modules, own)
        headroom = _attainable_headroom(size, width, height, batch)
        required = size + headroom
        needed = _pending_bytes(moving) + headroom
    free = free_vram_bytes()

    if free <= 0:
        return 0  # cannot query VRAM; leave the host's own management alone

    if free + FIT_TOLERANCE_BYTES < needed and _llm_stays_beside():
        # The language model is staying, so the blocks PyTorch has finished with are the
        # first room there is.
        release_cached_vram()
        free = free_vram_bytes()

    if free + FIT_TOLERANCE_BYTES >= needed:
        if moving is None:
            logger.info(
                "Model Chain: %s needs %.1f GB, has %.1f GB free%s — no eviction needed",
                stage,
                required / _GB,
                free / _GB,
                f" and {resident / _GB:.1f} GB already resident" if resident else "",
            )
        else:
            moving_resident, moving_total = _residency_of(moving)
            logger.info(
                "Model Chain: %s needs %.1f GB for its diffusion model plus %.1f GB of "
                "headroom, has %.1f GB free%s — no eviction needed",
                stage,
                moving_total / _GB,
                headroom / _GB,
                free / _GB,
                f" and {moving_resident / _GB:.1f} GB of it already resident"
                if moving_resident else "",
            )
        return 0

    pinned_keep, pinned = _pinned_keep(required, stage)
    keep = _loaded_entries_for(own) + pinned_keep

    try:
        from backend import memory_management

        device = memory_management.get_torch_device()
        freeing = _host_free_memory(memory_management)
        if keep:
            try:
                evicted = freeing(needed, device, keep_loaded=keep)
            except TypeError:
                # A host without keep_loaded is a reason to lose the exemptions,
                # never a reason to skip freeing -- falling through to no
                # eviction at all would be far worse than an unpinned encoder.
                logger.debug("Model Chain: free_memory does not take keep_loaded")
                keep, pinned = [], 0
                evicted = freeing(needed, device)
        else:
            evicted = freeing(needed, device)
    except Exception:
        logger.warning("Model Chain: failed to free VRAM for %s", stage, exc_info=True)
        return 0

    after = free_vram_bytes()

    if after < needed and reclaim_foreign:
        # Forge's own eviction has done what it can and the pass still does not
        # fit. Only now is another workload's residency worth taking: moving an
        # image model to RAM is cheap and keeps it warm, and ending a
        # llama-server process is neither, so it is the second answer and not
        # the first (sections 8 and 9).
        #
        # Reaching here at all is a reserve miss. The plan said this phase would
        # fit inside the protected image budget and it did not, so it is filed
        # as such before anything is taken -- emergency eviction is recovery,
        # not scheduling, and a recovery nobody is told about is indistinguishable
        # from the policy working.
        shortfall = needed - after
        held = _llm_residency_bytes()
        foreign = _reclaim_foreign(shortfall, f"the {stage} pass")
        if foreign:
            after = _settled_free(needed)
        if not _llm_takes_turns():
            _record_reserve_miss(stage, shortfall, held, evicted=bool(foreign))
    elif after < needed and _llm_residency_bytes() > 0:
        # Not a miss, and deliberately not filed as one: no pass ran, so the
        # plan has not been shown to be wrong about anything. Auto's learned
        # cap is taught by generations, never by warm-ups.
        logger.info(
            "Model Chain: %s is %.1f GB short of fully warm and a language model is "
            "holding VRAM on this card — leaving it alone, because nothing is being "
            "generated yet. The generation that asks for this model will take the room "
            "then, if it turns out to need it",
            stage, (needed - after) / _GB)

    freed = max(after - free, 0)
    names = [type(getattr(m, "model", m)).__name__ for m in (evicted or [])]

    logger.info(
        "Model Chain: freed %.1f GB VRAM for %s (%.1f GB -> %.1f GB free, %.1f GB of %.1f GB "
        "still to load)%s%s",
        freed / _GB,
        stage,
        free / _GB,
        after / _GB,
        needed / _GB,
        required / _GB,
        f"; offloaded {', '.join(names)}" if names else "",
        f"; kept {pinned / _GB:.1f} GB of Stage 1 encoders resident" if pinned_keep else "",
    )

    if after < needed and reclaim_foreign:
        # Only for a real pass. Everything below describes what a *generation*
        # is about to run into, and a warm-up that came up short has not run
        # into anything: it leaves the model partially warm, says so through
        # the preload's own result line, and the pass that follows makes its
        # own room and its own diagnosis.
        total = total_vram_bytes()
        if 0 < total < required:
            # Not a shortfall to act on -- the pass is larger than the card. The
            # advice below would be misleading here, because no amount of
            # evicting reaches a target that does not fit in the first place.
            logger.warning(
                "Model Chain: the %s pass wants %.1f GB but the card holds %.1f GB, so part "
                "of it will run from system memory however much is evicted. A more heavily "
                "quantised model for this stage is the only thing that changes that.",
                stage,
                required / _GB,
                total / _GB,
            )
        else:
            logger.warning(
                "Model Chain: still only %.1f GB VRAM free against %.1f GB left to load for a "
                "%dx%d pass. Expect the driver to spill into system memory, which is "
                "very slow. A smaller Stage 2 size multiplier, a lower Hires. fix "
                "upscale, or a more heavily quantised Stage 2 model would each help.",
                after / _GB,
                needed / _GB,
                width,
                height,
            )

    return freed


# --------------------------------------------------------------------------- #
# Speed-first warming of what is left (section 4.2)
# --------------------------------------------------------------------------- #
#
# Stage 1 comes first and always: it is what the next Generate click needs, and
# nothing else may be warmed at its expense. But a 24 GB card running a pair of
# quantised models is routinely left with several GB doing nothing once Stage 1
# is back, and that spare capacity has an obvious use -- Stage 2's components,
# which the *following* generation will want and which are otherwise moved back
# across PCIe from scratch.
#
# The rule that makes this safe rather than greedy is that speculative warming
# never touches the reserve. Free VRAM is not the budget; free VRAM minus the
# reserve is, and the reserve already accounts for activations, the user's
# manual floor and anything Forge set aside for itself. Under pressure the warm
# components are simply the first thing make_vram_room() evicts -- they are not
# in any keep list -- so the next large pass reclaims them without ceremony.

_stage_2_patchers: list = []
"""Stage 2's patchers, captured while it is still the loaded model."""

WARM_MARGIN_BYTES = int(0.5 * _GB)
"""Slack a component must fit inside *on top of* the reserve to be warmed.

Warming right up to the boundary would make the reserve a number that is
technically respected and practically gone, and the next thing to allocate would
push the driver into system memory. Speculative work should only happen when
there is room to be wrong about it.
"""


def _llm_residency_bytes() -> int:
    """What the language model is holding on the card right now, or 0.

    Asked before the eviction rather than after it, because after it the answer
    is zero for every miss and the panel could not tell a model that gave up
    five gigabytes from one that was never on the card.
    """
    try:
        import mc_broker

        # On the image card, because that is the card the pass was short on.
        # A reserve miss filed with a second card's llama-server in it would
        # tell the panel -- and Auto's learned cap -- that nineteen gigabytes
        # of language model were in the way of a pass that could never have
        # reached them (design intent T19).
        index = mc_broker.image_device_index()
        return max(int(mc_broker.reported_bytes(
            mc_broker.FAMILY_LLM,
            card=index if index >= 0 else mc_broker.ANY_CARD)), 0)
    except Exception:
        return 0


def llm_vram_on_the_image_card() -> int:
    """Bytes of language model held on the card an image pass would run on.

    Public because the orchestration has to ask something this module had only
    ever answered privately: whether there is anything on the far side of the
    reclaim hook worth reaching for.

    That hook is reached from :func:`make_vram_room` and from nowhere else, and
    ``make_vram_room`` was reached for Stage 1 only after a swap -- so a plan
    with no Stage 2 had no path to it at all. llama-server could sit in the
    VRAM Stage 1 was about to fail to fit into, and nothing in the extension
    was in a position to ask for it back. Forge's own eviction cannot: those
    bytes belong to another process, and ``free_memory`` has never been able to
    see them.

    Zero is the ordinary answer and the cheap one -- no language model on this
    card, nothing to reclaim, and the host's own management is the whole of the
    right behaviour.
    """
    return _llm_residency_bytes()


def _record_reserve_miss(stage: str, shortfall: int, llm_bytes: int,
                         evicted: bool = False) -> None:
    """File the miss with the plan, so the panel can show it and Auto can learn.

    Never raises. A generation that is already short of VRAM must not also fail
    because the bookkeeping did.
    """
    try:
        import mc_plan

        mc_plan.record_miss(stage, shortfall, llm_bytes=llm_bytes, evicted=evicted)
    except Exception:
        logger.debug("Model Chain: could not record the reserve miss", exc_info=True)


def _warming_wanted() -> bool:
    """Whether anything is going to start a preload, and so consume a capture.

    Two settings can, and they ask different questions: the preload setting
    permits a background thread after a generation, and the warm-up setting
    asks for the pipeline to be loaded before somebody waits on it. Either one
    produces a preload thread, so either one is a reason to hold on to what a
    preload would warm.

    Read through :mod:`mc_arm` rather than the option directly, because that
    module owns the mapping from the stored label to a mode, and never at
    import time, because this module is the one :mod:`mc_arm` reaches into.
    """
    if option(OPT_PRELOAD, PRELOAD_DEFAULT):
        return True
    try:
        import mc_arm

        return mc_arm.mode() != mc_arm.WARM_OFF
    except Exception:
        return False


def capture_stage_2_components() -> int:
    """Remember Stage 2's patchers before the swap back to Stage 1 hides them.

    Called as the swap happens, for the same reason the encoders are captured
    before the switch into Stage 2: once the pointer moves,
    ``model_data.sd_model`` describes the other stage and these are unreachable.

    Nothing is captured when nothing can consume it. These are references to
    real weights, so holding them after the cache has dropped the model would
    keep gigabytes alive for a warm-up that is never going to run.
    """
    global _stage_2_patchers

    _stage_2_patchers = []
    if not option(OPT_WARM_STAGE_2, True):
        return 0
    if not _warming_wanted():
        # Warming only ever happens on the preload's thread; see the note above
        # warm_secondary. With nothing that would start one there is no consumer.
        return 0

    try:
        _stage_2_patchers = model_patchers(model_data_sd_model())
    except Exception:
        logger.debug("Model Chain: could not capture Stage 2's components", exc_info=True)
        _stage_2_patchers = []

    return len(_stage_2_patchers)


def clear_stage_2_components() -> None:
    """Stop trying to keep Stage 2 warm."""
    global _stage_2_patchers

    _stage_2_patchers = []


def warm_secondary(width: int = 0, height: int = 0) -> int:
    """Spend VRAM left over after Stage 1 on keeping Stage 2 warm.

    Returns the bytes moved, which is 0 whenever there was nothing to spare --
    the common case on a card that is tight for the pair, and not a failure.

    Components are dropped largest-first until the rest fit, so a card with a
    few GB spare keeps Stage 2's text encoder and VAE (small, and a
    disproportionate share of the switch's cost) rather than nothing at all
    because its UNet did not fit.
    """
    patchers = [p for p in _stage_2_patchers if p]
    if not patchers:
        return 0

    if not option(OPT_WARM_STAGE_2, True):
        return 0

    reserve = vram_headroom_bytes(width, height)
    free = free_vram_bytes()
    if free <= 0:
        return 0

    spare = free - reserve - WARM_MARGIN_BYTES
    if spare <= 0:
        logger.info(
            "Model Chain: no VRAM to spare for Stage 2 after Stage 1 (%.1f GB free, "
            "%.1f GB reserved) — it stays in system RAM",
            free / _GB,
            reserve / _GB,
        )
        return 0

    chosen = list(patchers)
    while chosen and _pending_bytes(chosen) > spare:
        largest = max(chosen, key=lambda p: _patcher_bytes([p]))
        chosen = [p for p in chosen if p is not largest]

    if not chosen:
        logger.info(
            "Model Chain: Stage 2 does not fit in the %.1f GB spare beyond the reserve — "
            "it stays in system RAM",
            spare / _GB,
        )
        return 0

    before = free
    try:
        from backend import memory_management

        try:
            memory_management.load_models_gpu(chosen, memory_required=reserve)
        except TypeError:
            # A host without memory_required still honours its own reserve; ours
            # is then advisory rather than enforced, which is why the components
            # were sized to fit before the call rather than during it.
            memory_management.load_models_gpu(chosen)
    except Exception:
        logger.debug("Model Chain: could not warm Stage 2's components", exc_info=True)
        return 0

    moved = max(before - free_vram_bytes(), 0)
    logger.info(
        "Model Chain: kept %d of Stage 2's %d components warm in VRAM (%.1f GB moved, "
        "%.1f GB free, %.1f GB reserved) — a Stage 2 retry starts sooner",
        len(chosen),
        len(patchers),
        moved / _GB,
        free_vram_bytes() / _GB,
        reserve / _GB,
    )
    return moved


def _pending_bytes(patchers: list) -> int:
    """What warming those patchers would still have to move."""
    resident, total = _residency_of(patchers)
    return max(total - resident, 0)


# Warming happens on the preload's thread and nowhere else, and the reason is
# not tidiness. Loading weights *in* rewrites and re-patches them, and doing
# that outside the torch context the host loads under leaves the model in a
# state the next sampling step rejects with "Inference tensors do not track
# version counter" -- the same failure this module's preload notes describe.
#
# The preload has a deliberate answer to that (_host_torch_context), an opt-in
# switch, and a circuit breaker. A hook on the generation thread has none of
# the three, so an attempt to warm from before_process was a way of running the
# riskiest operation here on the path that had opted out of the risk. Freeing
# is different and stays where it is: free_memory moves weights *out*, which is
# what the host does on every eviction anyway.


# --------------------------------------------------------------------------- #
# Readiness reporting
# --------------------------------------------------------------------------- #

WARM = "warm"
PARTIAL = "partially warm"
COLD = "cold"


def stage_1_readiness() -> tuple[str, str]:
    """How ready Stage 1 is for the generation about to start.

    Returns the state -- ``warm``, ``partially warm`` or ``cold`` -- and a line
    saying so in a form worth putting in the console. Deliberately measured
    against the host's live view rather than reported from what the preload
    believed it achieved: the preload's own record is used only to explain the
    measurement, never to stand in for it.
    """
    result = _preload_result
    because = _readiness_explanation(result)

    model = model_data_sd_model()
    if not _is_real_model(model):
        return COLD, f"Model Chain: Stage 1 will load from disk{because}."

    try:
        selection, loaded = _loading_parameters_key(), _loaded_model_key()
    except Exception:
        selection = loaded = ""

    if selection and loaded and selection != loaded:
        return COLD, (
            f"Model Chain: Stage 1 is a cold load — the selected checkpoint is not "
            f"the loaded one{because}."
        )

    resident, total = _loaded_residency()
    if total <= 0:
        return COLD, f"Model Chain: Stage 1 residency is unknown{because}."

    if resident >= total * READY_FRACTION:
        left = describe_encoders_left()
        return WARM, (
            f"Model Chain: Stage 1 is warm — {total / _GB:.1f} GB already in VRAM"
            f"{because}{'; ' + left if left else ''}."
        )

    if resident > 0:
        return PARTIAL, (
            f"Model Chain: Stage 1 is partially warm — {resident / _GB:.1f} GB of "
            f"{total / _GB:.1f} GB in VRAM, the rest moves on demand{because}."
        )

    return COLD, (
        f"Model Chain: Stage 1 is cold — {total / _GB:.1f} GB still to move from "
        f"system RAM{because}."
    )


def _readiness_explanation(result: PreloadResult | None) -> str:
    """The ", because ..." half of the readiness line."""
    retired = preload_disabled_reason()
    if retired is not None:
        return f" (the preload is off for this session: {retired})"

    if result is None:
        return "" if _warming_wanted() else " (no warm-up is enabled)"

    if result.state == "failed":
        return f" (the preload failed: {result.detail})"
    if result.state == "nothing":
        return ""
    if _stale_preload():
        return " (the preload was superseded by a checkpoint or module change)"
    return f" (preloaded in {result.seconds:.1f}s)"


def clear_references() -> None:
    """Drop reference latents held by the loaded model.

    Edit-capable engines build their reference list from the engine's own
    ``ref_latents`` (populated by ImageStitch) plus the img2img input. Stage 2
    runs with scripts disabled, so ImageStitch never gets to refresh or clear
    that list -- and because a cached model keeps its engine object across
    generations, entries from an earlier run would otherwise be silently mixed
    into every refined image.
    """
    try:
        from backend.args import dynamic_args
        from modules import shared

        model = shared.sd_model
        if hasattr(model, "clear_references"):
            model.clear_references()
        if getattr(model, "ini_latent", None) is not None:
            model.ini_latent = None
        dynamic_args.ref_latents.clear()
    except Exception:
        logger.warning("Model Chain: failed to clear stale references", exc_info=True)


_foreign_reclaim = None
"""Optional callback that frees VRAM held by *another* workload family.

Installed by ``mc_broker`` at import; ``None`` on an installation that never
loads it, and on every test of this module in isolation. That direction of
dependency is the point: this module is about image residency and stays
importable, testable and correct without knowing an LLM exists. What it gains
from the hook is one extra place to look when its own eviction has fallen
short -- and what it must never gain is an opinion about when the *other*
family should give ground, which is the broker's to hold.

Signature: ``reclaim(needed_bytes: int, reason: str) -> int`` (bytes freed).
"""


def set_foreign_reclaim(callback) -> None:
    """Register (or clear, with ``None``) the cross-workload reclaim hook."""
    global _foreign_reclaim

    _foreign_reclaim = callback


def make_host_ram_room(target_name: str, modules=None, *, stage: str = STAGE_1) -> int:
    """Get system RAM back from idle language models before image weights move.

    The host-RAM half of :func:`make_vram_room`, and the same rule as section
    3.3 of the LLM Studio intent states for the card::

        an image generation always outranks an idle LLM

    **The demand is the weights that are not on the card.** Not the model's
    size: the model's size minus what is already resident in VRAM, which after
    a good preload is nothing at all. This is the same subtraction
    :func:`make_vram_room` makes for its own domain and warns about in as many
    words -- "what the pass needs and what has to be freed are different numbers
    whenever the target is already partly on the GPU" -- and the first version
    of this function did not make it. From a user's log, four generations in a
    row on an unchanged model::

        Stage 1 wanted 18.4 GB of system RAM and had 17.7 GB — stopped idle
            language models holding 12.5 GB
        Stage 1 needs 19.9 GB, has 4.2 GB free and 18.4 GB already resident

    Eighteen gigabytes asked for on behalf of weights the very next line says
    were entirely on the card, and an idle llama-server ended for it on every
    press of Generate. A weight that is in VRAM is not going to be read from
    system RAM, so it is not a demand on system RAM. With the subtraction the
    demand there is zero and nothing happens, which is what "not competing"
    has to mean.

    **And the weights that are in system RAM are a stake, not a demand.** The
    second version got this wrong in the other direction: it asked for free RAM
    equal to the unresident weights plus the reserve, and stopped an idle server
    when there was not that much. But by the time this hook runs, those weights
    are already *committed in this process* -- Forge's offload copy after an
    unload, this module's RAM cache before a Stage 2 switch, the loader's state
    dict after a cold load. Reading them back onto the card allocates nothing
    of any size. So "is there room for them" is a question about memory that is
    already spent, and the answer it gives is always no on a full machine. From
    a user's log, the first generation after a load, with 18.4 GB of weights in
    RAM and 3.2 GB free::

        stopped an idle llama-server holding 12.5 GB ...
        Moving model(s) has taken 5.54 seconds      (1037 MB/s)
        Moving model(s) has taken 11.62 seconds     (1107 MB/s)

    Full RAM speed. The stop bought nothing and cost the next generation a
    server start and a cold prompt cache, thirty seconds together. The only
    thing that can go wrong with weights that are already in RAM is that the
    machine is so far below its floor it pages them out, and that is the one
    question asked: ``needed=0``, the reserve alone. Above the floor the server
    stays. Below it -- the crash log's shape, free RAM at nothing with a
    12.5 GB llama-server in it and weights already trimmed to the pagefile --
    it goes, and what comes back is room for the pages to land in.

    **When it is asked matters as much as what it asks for.** This runs after
    every language-model phase of the generation and before the first weight
    moves -- the model-chain ``process`` hook for Stage 1, the switch for Stage
    2 -- and not from ``make_vram_room``, where the first version put it. That
    function is reached from ``before_process``, which is *before* the Creative
    Writer runs, so a reclaim there stops a server the same generation starts
    again twenty milliseconds later: the log above shows exactly that, a stop at
    11:45:34.416 and "LLM run started" at 11:45:34.436. On a machine short of
    RAM the right order is the language model runs, *then* it goes, then the
    weights move -- never the other way round.

    Why before the move rather than after a shortfall, which is where the VRAM
    half acts: a VRAM shortage announces itself -- the pass does not fit,
    ``free_memory`` runs, and what is left over is measurable. A host-RAM
    shortage never announces anything. The operating system serves whichever
    pages it still has, reads the rest off the pagefile, and the only evidence
    is the clock: 12866.82 MB in 11.35 s with the RAM free, 83.30 s for the
    identical module with a 12.5 GB llama-server in it.

    Must be called outside ``_model_lock``. It asks the LLM runtime what it
    holds, which takes the runtime lock, and a server start holding that lock
    may ask this module for VRAM under ``_model_lock`` -- the cycle
    ``Runtime.release`` documents. Both call sites are hooks that hold nothing.

    Returns the bytes system RAM actually gained, a fresh reading rather than
    the reclaimer's arithmetic (invariant I-15). Never raises: a pass that could
    not get RAM back is slow, and slow is not a reason to fail the generation.
    """
    try:
        import mc_broker

        own = _loaded_target_patchers(target_name)
        weights = _weights_bytes(target_name, modules, own)
        resident = _resident_bytes(own)
        wanted = max(weights - resident, 0)
        if wanted <= 0:
            return 0  # on the card: nothing of the image side's is in system RAM

        # needed=0, and it is the precise statement rather than a shortcut. By
        # the time this runs the weights are already committed in this process
        # (see the docstring), so the image side needs no *new* memory. What it
        # needs is for the machine not to be below its floor while they are
        # read back, and the reserve on its own is exactly that question.
        admission = mc_broker.admit_image_host_ram(
            0, reason=f"the {stage} weights ({wanted / _GB:.1f} GB) in system RAM")
        if not admission.moved_anything:
            if admission.known and admission.fits:
                logger.info(
                    "Model Chain: %s has %.1f GB of weights in system RAM and %.1f GB free "
                    "above the %.1f GB floor — the language model was left where it is",
                    stage, wanted / _GB,
                    max(admission.available - admission.reserve, 0) / _GB,
                    admission.reserve / _GB)
            return 0
        gained = max(admission.available - admission.available_before, 0)
        logger.info(
            "Model Chain: %s has %.1f GB of weights in system RAM and the machine was "
            "%.1f GB below its %.1f GB floor — %s, and %.1f GB is available now",
            stage, wanted / _GB,
            max(admission.reserve - admission.available_before, 0) / _GB,
            admission.reserve / _GB, "; ".join(admission.actions),
            admission.available / _GB)
        return gained
    except Exception:
        logger.debug("Model Chain: could not reclaim system RAM for the image model",
                     exc_info=True)
        return 0


def _reclaim_foreign(needed: int, reason: str) -> int:
    """Ask another workload family for ``needed`` bytes. Never raises.

    A hook that fails is a reason to carry on with less VRAM than hoped -- the
    driver spills into system memory and the pass is slow -- and never a reason
    to fail the generation that called it.
    """
    if _foreign_reclaim is None or needed <= 0:
        return 0
    try:
        return int(_foreign_reclaim(needed, reason) or 0)
    except Exception:
        logger.warning("Model Chain: cross-workload reclaim failed", exc_info=True)
        return 0


# --------------------------------------------------------------------------- #
# The warm host-RAM tier, as the broker sees it (design intent section 10.2)
# --------------------------------------------------------------------------- #
#
# Three functions, deliberately narrow. The cross-workload broker needs to know
# how much system RAM this cache is holding, how much of it is safe to drop,
# and how to ask for some back -- and nothing else. Cache identity, module
# pairing, LRU order, prepared-state preservation and which incoming entry is
# protected all stay here, where the Forge entry points and the bookkeeping
# are; the broker is not given a way to reach a model object, because a broker
# that could reach one would eventually be written as though it understood one.


def warm_ram_bytes() -> int:
    """System RAM this cache is explicitly holding.

    Explicitly: cache entries, not "everything Forge's process has touched".
    Weights the current pass is executing against, arena fragmentation and the
    page cache are all real host memory and none of them is this number, which
    is the only one this module can honestly offer to give back.
    """
    return int(_cache.total_bytes())


def reclaimable_warm_ram_bytes() -> int:
    """Of :func:`warm_ram_bytes`, what could be released right now.

    Everything except the entry describing the checkpoint that is loaded. That
    one is the model the host is generating with; its weights may be partly on
    the card and partly offloaded here, and dropping this module's reference to
    it while a pass is running would be releasing memory the active workload
    is using -- section 10.10, which is explicit that active image host memory
    is not a generic victim for an LLM's admission arithmetic.
    """
    loaded = _loaded_model_key()
    return int(sum(entry.size_bytes for key, entry in _cache._entries.items()
                   if key != loaded))


def release_warm_ram(needed_bytes: int, reason: str = "") -> int:
    """Drop least-recently-used cache entries until ``needed_bytes`` is covered.

    Returns bytes given up, measured as the cache's own reduction. The caller
    re-reads available system RAM afterwards and believes that instead
    (invariant I-15): what is dropped here is a *reference*, and the memory
    comes back when the collector agrees, which is usually immediately and is
    not this function's to promise.

    The loaded checkpoint is never a candidate, for the reason
    :func:`reclaimable_warm_ram_bytes` gives. Nothing else is protected: the
    whole purpose of these entries is to make a future switch faster, and a
    future switch is exactly what should be given up before an active workload
    is refused the memory it needs to run at all.
    """
    wanted = max(int(needed_bytes), 0)
    if wanted <= 0:
        return 0
    loaded = _loaded_model_key()
    candidates = sorted(
        ((key, entry) for key, entry in _cache._entries.items() if key != loaded),
        key=lambda pair: pair[1].last_used,
    )
    freed = 0
    dropped: list[str] = []
    for key, entry in candidates:
        if freed >= wanted:
            break
        _cache.drop(key)
        freed += entry.size_bytes
        dropped.append(entry.checkpoint_name)
    if not dropped:
        return 0
    logger.info(
        "Model Chain: released %.1f GB of warm image RAM cache for %s — %s; %.1f GB of "
        "cache remains and those checkpoints will reload from disk on the next switch",
        freed / _GB, reason or "another workload", ", ".join(dropped),
        _cache.total_bytes() / _GB,
    )
    return int(freed)


def resident_vram_bytes() -> int:
    """VRAM the host's image models are holding right now.

    Deliberately not ``loaded_size_bytes(shared.sd_model)``, which sums each
    patcher's ``model_size()`` and is therefore the model's *total* footprint
    wherever it happens to live. A checkpoint that has been offloaded to system
    RAM still answers that question with gigabytes, so a caller asking "is
    there anything of yours on the card" would be told yes forever.

    This asks the host's own loaded-model registry instead, which is where the
    per-device figure lives.
    """
    return _all_resident_bytes()


def release_vram(needed_bytes: int, reason: str = "") -> int:
    """Move image weights out of VRAM until ``needed_bytes`` is free.

    The cross-workload half of ``make_vram_room``. That function knows which
    Stage 2 pass is coming and sizes the requirement from it; this one is
    called by the residency broker on behalf of a workload this module knows
    nothing about -- an LLM about to load -- and is handed the number instead.

    Everything else is deliberately identical, because the properties that make
    the image side safe are all in the mechanism rather than the caller:

    * ``free_memory`` moves weights to their offload device rather than
      discarding them, so an image model demoted for an LLM stays in this
      module's RAM cache and switching back to it is still a warm swap. That is
      section 7.3's "prefer RAM demotion over destruction", and it costs nothing
      extra to honour because it is what the host's own path already does.
    * the currently loaded model's patchers are *not* spared. A caller asking
      for room on another workload's behalf is asking for exactly that, and the
      loaded checkpoint is usually the only thing on the card large enough to
      answer with.
    * pinned Stage 1 encoders are spared while they fit, through the same
      ``_pinned_keep`` the image path uses, so a cross-workload reclaim cannot
      quietly undo a pin the user asked for.

    Returns the bytes actually freed, which the broker reports and logs.
    """
    needed = max(int(needed_bytes), 0)
    if needed <= 0:
        return 0

    before = free_vram_bytes()
    if before <= 0:
        return 0  # cannot query VRAM; leave the host's own management alone
    if before >= needed:
        return 0

    keep, pinned = _pinned_keep(needed, STAGE_2)

    with _model_lock:
        try:
            from backend import memory_management

            device = memory_management.get_torch_device()
            if keep:
                try:
                    _host_free_memory(memory_management)(needed, device, keep_loaded=keep)
                except TypeError:
                    keep, pinned = [], 0
                    _host_free_memory(memory_management)(needed, device)
            else:
                _host_free_memory(memory_management)(needed, device)
        except Exception:
            logger.warning("Model Chain: failed to free VRAM for %s", reason or "another workload",
                           exc_info=True)
            return 0

    freed = max(free_vram_bytes() - before, 0)
    logger.info(
        "Model Chain: released %.1f GB of image VRAM for %s (%.1f GB -> %.1f GB free)%s",
        freed / _GB,
        reason or "another workload",
        before / _GB,
        free_vram_bytes() / _GB,
        f"; kept {pinned / _GB:.1f} GB of pinned encoders resident" if keep else "",
    )
    return freed


def _llm_takes_turns() -> bool:
    """Whether the language model's room on the image card is :mod:`mc_card_queue`'s to
    give, by turns or side by side: it then leaves for a picture by plan, which is no miss
    of the image plan's arithmetic and teaches it no lower ceiling."""
    try:
        import mc_card_queue

        return mc_card_queue.shares() or mc_card_queue.beside()
    except Exception:
        return False


def _llm_stays_beside() -> bool:
    try:
        import mc_card_queue

        return mc_card_queue.side_by_side() and mc_card_queue.llm_bytes() > 0
    except Exception:
        return False


def _settled_free(needed: int) -> int:
    try:
        import mc_card_queue

        return mc_card_queue.settle(needed, free_vram_bytes)
    except Exception:
        return free_vram_bytes()


GIVE_WAY_RAM_MARGIN = 4 * _GB
"""System RAM left free beside an image model moved there for the language model: short of
it the model is dropped and read from its own files again, never paged out."""


def image_gives_way(needed_free: int, reason: str = "") -> int:
    """Take the image model off the card for the language model's turn, when ``needed_free``
    is not free without it. Bytes the driver got back.

    The whole of it, not the shortfall: Forge samples a model it moved out in part with that
    part in system RAM until it is loaded whole again, and a picture is never to run from
    there. It comes back in one piece at the next picture (:func:`mc_card_queue.image_starts`).
    """
    before = device_free_vram_bytes()
    if before >= int(needed_free):
        return 0
    release_cached_vram()
    resident = resident_vram_bytes()
    if device_free_vram_bytes() >= int(needed_free) or resident <= 0:
        return max(device_free_vram_bytes() - before, 0)
    ram = free_ram_bytes()
    if 0 < ram < resident + GIVE_WAY_RAM_MARGIN and can_drop_image_model():
        drop_image_model(reason)
    else:
        park_image_model(reason)
    return max(device_free_vram_bytes() - before, 0)


PARKED_RAM = "ram"
PARKED_RECIPE = "recipe"


def can_drop_image_model() -> bool:
    """Whether this Forge can forget its model and rebuild it from its recipe.

    Asked before anything moves, so that a caller who has measured system RAM
    too short to hold the model is never handed :func:`drop_image_model`'s
    fallback -- parking it in RAM, the one thing it just ruled out.
    """
    try:
        from modules import sd_models

        return callable(getattr(sd_models, "unload_model_weights", None))
    except Exception:
        return False


def park_image_model(reason: str = "") -> str:
    """Move every image weight off the card into system RAM, keeping the model.

    For a speech guest's turn on the image card (:mod:`mc_turns`), when the
    user's setting keeps the checkpoint in RAM rather than dropping it. The
    same model object stays loaded -- checkpoint, VAE, text encoders and
    whatever LoRA state it had -- all of it moved by the host's own
    ``unload_all_models`` (``ModelPatcher.detach``, which moves and frees
    nothing; see this module's header) to the offload device it was going to
    use anyway. So what comes back is what left, and it comes back the way
    every evicted model does: a generation's own load, or :mod:`mc_arm`'s
    warm-up, with no read of the checkpoint from disk.

    Nothing is written to disk. The one way this could end on the disk anyway
    is Windows paging the parked weights out under pressure, and that is the
    caller's to prevent before it calls: it checks available RAM first.

    Returns :data:`PARKED_RAM`, or ``""`` when nothing could be moved.
    """
    join_preload()
    before = device_free_vram_bytes()
    resident = resident_vram_bytes()
    with _model_lock:
        try:
            from backend import memory_management

            unload = getattr(memory_management, "unload_all_models", None)
            if callable(unload):
                unload()
            else:
                _host_free_memory(memory_management)(1e30, memory_management.get_torch_device())
        except Exception:
            logger.warning("Model Chain: could not move the image model into system RAM "
                           "for %s", reason or "another workload", exc_info=True)
            return ""
    release_cached_vram()
    freed = max(device_free_vram_bytes() - before, 0)
    logger.info("Model Chain: parked the image model in system RAM for %s — %.1f GB was "
                "on the card, %.1f GB of VRAM is free again", reason or "another workload",
                resident / _GB, freed / _GB)
    return PARKED_RAM


def drop_image_model(reason: str = "") -> str:
    """Forget the loaded model and keep only its recipe, freeing its VRAM *and* RAM.

    The recipe is the host's loading parameters -- checkpoint, VAE, text
    encoders, storage type -- which Forge keeps when it drops a model, so its
    next ``forge_model_reload`` builds the same model from the same files. The
    drop is the host's own ``sd_models.unload_model_weights``, the function
    behind its *Unload* button: every loaded weight unloaded, the model object
    deleted, the loading hash cleared so the next generation cannot be handed a
    model that is no longer there. LoRAs are not part of the recipe; the next
    prompt applies them again, as it applies them after any reload.

    Dropping the host's reference frees nothing while something else holds one,
    so the three references this module keeps to the loaded model go first: the
    pinned Stage 1 encoders, the captured Stage 2 components, and a warm-cache
    entry for the same checkpoint. Other cached checkpoints are left where they
    are; they are a different model, and they were already in RAM before this.

    Nothing is written to disk. A Forge without ``unload_model_weights`` is
    parked in RAM instead, and the answer says so.

    Returns :data:`PARKED_RECIPE`, :data:`PARKED_RAM` when it had to park
    instead, or ``""`` when nothing could be done.
    """
    join_preload()
    before_vram = device_free_vram_bytes()
    before_ram = free_ram_bytes()
    with _model_lock:
        try:
            from modules import sd_models

            unload = getattr(sd_models, "unload_model_weights", None)
            if not callable(unload):
                fallback = True
            else:
                fallback = False
                key = _loaded_model_key()
                clear_pinned_encoders()
                clear_stage_2_components()
                if key:
                    _cache.drop(key)
                unload()
                # The reload builds an engine with no pictures on it from the
                # same loading parameters, which ImageStitch's memo still matches.
                forget_stitch_memo()
        except Exception:
            logger.warning("Model Chain: could not drop the image model for %s",
                           reason or "another workload", exc_info=True)
            return ""
    if fallback:
        logger.info("Model Chain: this Forge has no model unload to reload from; parking the "
                    "image model in system RAM instead")
        return park_image_model(reason)
    try:
        import gc

        gc.collect()
    except Exception:
        pass
    release_cached_vram()
    logger.info("Model Chain: dropped the image model for %s and kept its recipe — %.1f GB of "
                "VRAM and %.1f GB of system RAM freed; it reloads from its own files",
                reason or "another workload",
                max(device_free_vram_bytes() - before_vram, 0) / _GB,
                max(free_ram_bytes() - before_ram, 0) / _GB)
    return PARKED_RECIPE


def get_model(name: str):
    """Return the cached ``sd_model`` for ``name``, or None if it is not resident."""
    entry = _cache.get(_target_key_for(name))
    return entry.sd_model if entry is not None else None


def cached_names() -> list[str]:
    return _cache.names()


def release_all() -> None:
    """Drop every cached model. Next use of any of them reloads from disk."""
    global _pending_restore, _preload_reinstated, _preload_result

    join_preload()

    _pending_restore = None
    _preload_reinstated = False
    _preload_result = None
    clear_pinned_encoders()
    clear_stage_2_components()
    _cache.clear()

    try:
        import gc

        from backend import memory_management

        gc.collect()
        memory_management.soft_empty_cache()
    except Exception:
        pass
