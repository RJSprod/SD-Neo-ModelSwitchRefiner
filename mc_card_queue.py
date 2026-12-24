"""One card, two models, one queue: whose work goes next on the image model's card.

The user's words (2026-12-24): "I was running LLM on my 3090 and i noticed that if i try to
run an image, it is not smartly leaving memory! ... it is never acceptable to spill over into
system ram for image generation! and i want full speed or fastest LLM", then: "The goal is for
our extension to manage the queue, and load / unload vram to allow for my request in best
order till queue is empty".

So where the language model runs on the card Forge generates on, the two take turns (the
choice called *Switch*, and the default), and each
has the card to itself for its turn when they do not both fit whole:

* **A picture.** :func:`image_starts` runs first in every txt2img and img2img job: it waits
  for a reply being written on the card, however long, and then makes room for the whole job
  -- the language model leaves the card before a byte of the image model is loaded. Behind it,
  :func:`install` puts one more check inside Forge's own loader (``free_memory``): whatever
  Forge is about to load that does not fit takes the language model's room, never system RAM.
* **The language model** is placed at the size it has with the card to itself
  (:func:`mc_llm_runtime.negotiate`), and the image model is moved to system RAM for it when
  it is in the way (:func:`mc_memory.image_gives_way`). Where both fit whole, neither moves.
* **The order** is the one with the fewest moves: the side that has the card keeps it while it
  has work ready, and then the other has it (:func:`image_waits`, :func:`llm_waits_for`).
  Every prompt is written, then every picture is made, then the replies that came meanwhile.
* **When the pictures are done** the language model comes back and reads the conversation
  again in the background, if it was on for one (:mod:`mc_plus_jobs`).

**What the card really has free.** On the user's Windows RTX 3090 the driver's free figure
never sees llama-server (docs/07 §63): it says 22.7 GB free with 18.5 GB of a model there. The
language model's side was corrected on 2026-12-08; the image side read the same figure and
was told there was room for everything. What a reading does not see is kept in the register
(``mc_broker.note_unseen``), and :func:`install` takes it out of what Forge itself reads.

Nothing here applies to a language model on another card, the Intel GPU or the processor; the
reading is corrected either way.

**Side by side** is the other choice (2026-12-24, after the user's two runs: "Slower without
interrupt is better than fast with many!", "lets keep switch and add side by side option. share
was no good"). The language model is placed once in the room the pictures leave
(:func:`picture_room`, read off the pictures made lately, a picture running or not) and stays:
most of a mixture-of-experts model's experts go to system RAM. Then nothing waits: replies are
written while pictures are drawn, and each picture of a reply starts as its call is written.
Three things still order the two, all of them so that a picture never runs from system RAM:

* a picture that needs more than the model leaves it (:func:`_beside_starts`) waits for the
  reply being written and takes the model's room; the model comes back smaller;
* a model being loaded has the card's memory to itself: a picture about to start waits for it
  and it waits for the picture being made (:func:`loads`, :func:`picture_inside`);
* what Forge asks for beyond the card is taken from the model, as on *Switch*.
"""

from __future__ import annotations

import collections
import functools
import json
import logging
import os
import threading
import time

import mc_broker

logger = logging.getLogger("model_chain")

_GB = 1024 ** 3

OPT_MODE = "model_chain_llm_image_card"
TURNS = "turns"
SIDE = "side"
MODES = (
    (TURNS, "Switch — the LLM leaves the card for the pictures, then comes back"),
    (SIDE, "Side by side — both stay on the card and work at the same time"),
)
"""A value stored by an older build -- *Take turns*, or the *Share* this replaced -- is neither
label, and reads as the default, *Switch*."""

IMAGE, LLM = "image", "llm"

SOFT_SECONDS = 20.0
"""How long work that is only announced -- a prompt still to be asked for, a Count between
two replies -- holds the other side back with nothing of it on the card or waiting for it."""

SETTLE_SECONDS = 6.0
"""How long a card's reading is waited for after llama-server left it: Windows gives the
memory back a moment after the process has ended."""

SHARES_SECONDS = 1.0
"""How long the answer to "do they share a card" is kept: it reads the setup's files."""

POLL_SECONDS = 0.25

SPARE = _GB
"""Side by side: kept free beside what a picture and the language model are priced at. What
llama-server's own CUDA context takes on a card (about 0.7 GB on the user's) is in no price
until a start there was measured."""

SLACK = _GB // 4
"""Side by side: how short of its price a picture may be before the language model gives way.
Inside the headroom every picture is priced with."""

PICTURES_KEPT = 10
"""How many of the last pictures :func:`picture_room` holds the room of: a larger one makes the
language model smaller at once, and a run of smaller ones gives it the room back."""

LEAST_PIXELS = (1024, 1088)
"""The size a picture is priced at, at least: pictures of about a megapixel differ by less than
one of the model's blocks, and are no reason to load it again."""

STORE = "model_chain_side_by_side.json"

UNLOADS = 1e15
"""Forge unloads everything by asking for more memory than there is (``1e30``, infinity):
no model is about to need it."""

_lock = threading.RLock()
_state = {"side": "", "aside": False, "llm_soft": 0.0, "image_soft": 0.0}
_waiting: dict = {}
"""The language model's requests waiting for the card, by the object that waits."""
_shares: dict = {}
_quiet = threading.local()
_gated = {"job": None}
_loads: dict = {}
"""Side by side: who is about to load the language model on the image card, or is loading it."""
_gate = {"held": 0}
"""Side by side: how many pictures wait at the start of their job for that load."""
_needs: "collections.deque | None" = None
"""What the last pictures needed of the card, newest last; None until read from its file."""


# --------------------------------------------------------------------- the choice --


def mode() -> str:
    try:
        return mc_broker.resolve(mc_broker.option(OPT_MODE, TURNS), MODES, TURNS)
    except Exception:
        return ""


def enabled() -> bool:
    """Whether the two take turns on one card (*Switch*)."""
    return mode() == TURNS


def side_by_side() -> bool:
    """Whether both stay on one card and work at the same time (*Side by side*)."""
    return mode() == SIDE


def on_image_card(configuration) -> bool:
    """Whether ``configuration`` puts weights on the very card Forge generates on. False
    where that cannot be told: nothing is moved on a guess."""
    try:
        import mc_llm_runtime

        if not configuration.uses_cuda_compute or mc_llm_runtime.is_conservative(configuration):
            return False
        return mc_broker._same_card_as_the_image_side(
            mc_llm_runtime.card_of(configuration),
            uuid=getattr(configuration, "gpu_uuid", "") or "",
            name=getattr(configuration, "card_name", "") or "")
    except Exception:
        logger.debug("Model Chain: could not tell whether the language model is on the image "
                     "card", exc_info=True)
        return False


def shares(role: str = "") -> bool:
    """Whether ``role``'s language model and the image model take turns on one card."""
    return enabled() and _on_one_card(role)


def beside(role: str = "") -> bool:
    """Whether ``role``'s language model works beside the image model on one card."""
    return side_by_side() and _on_one_card(role)


def _on_one_card(role: str) -> bool:
    now = time.monotonic()
    with _lock:
        kept = _shares.get(role)
        if kept is not None and now - kept[0] < SHARES_SECONDS:
            return kept[1]
    try:
        import mc_llm_runtime

        found = on_image_card(mc_llm_runtime.config(role))
    except Exception:
        found = False
    with _lock:
        _shares[role] = (now, found)
    return found


def reset() -> None:
    """Everything as at Forge's start. For tests, and for Reload UI."""
    with _lock:
        _state.update(side="", aside=False, llm_soft=0.0, image_soft=0.0)
        _waiting.clear()
        _shares.clear()
        _loads.clear()
        _gate["held"] = 0
        _gated["job"] = None
        globals()["_needs"] = None


# ---------------------------------------------------------------- whose turn it is --


def side() -> str:
    with _lock:
        return _state["side"]


def _take(which: str) -> None:
    with _lock:
        _state["side"] = which
        _state["llm_soft"] = _state["image_soft"] = 0.0
        if which == LLM:
            # The next picture asks for its room again, whatever job it says it is of.
            _gated["job"] = None


def llm_waiting(waiter, waiting: bool = True) -> None:
    """A request of the language model's is (or is no longer) waiting for its turn."""
    with _lock:
        if waiting:
            _waiting[id(waiter)] = time.monotonic()
        else:
            _waiting.pop(id(waiter), None)


def llm_has_card() -> None:
    """A request of the language model's has the card now."""
    _take(LLM)


def _held_back(name: str, now: float) -> bool:
    """Whether soft work still holds the other side back (:data:`SOFT_SECONDS`)."""
    with _lock:
        since = _state[name] or now
        _state[name] = since
    return now - since < SOFT_SECONDS


def image_waits() -> bool:
    """Whether Conversation+'s next picture waits: it is the language model's turn and it
    has work left. Never raises."""
    try:
        if side() == IMAGE or not shares():
            return False
        import mc_llm_cache_update

        # Reading a conversation ahead is nothing to hold a picture for: the server it
        # is read into leaves for the picture. It is read again when it is back.
        mc_llm_cache_update.give_way("", "pictures are waiting for the card")
        with _lock:
            waiting = bool(_waiting)
        if waiting or mc_broker.conflicting_llm(mc_broker.image_execution_domain()) is not None:
            with _lock:
                _state["llm_soft"] = 0.0
            return True
        if _llm_announced():
            return _held_back("llm_soft", time.monotonic())
        return False
    except Exception:
        logger.debug("Model Chain: could not ask whether a picture waits", exc_info=True)
        return False


def _llm_announced() -> bool:
    """Work the language model is about to be asked for: a reply under way, what follows
    one, a Count between two of its replies, or a call's prompt still to be written."""
    import mc_llm_conversation_ops as ops
    import mc_plus_jobs

    return bool(ops.at_work() or mc_plus_jobs.prompts_to_write())


def pictures_ready() -> int:
    """How many pictures could be made now: Conversation+'s with their prompts written, and
    the ones waiting in Forge's own queue."""
    import mc_plus_jobs

    return mc_plus_jobs.pictures_ready() + _forge_waiting()


def _forge_waiting() -> int:
    """Generates waiting in Forge's own queue, while something in it is being made: a task
    left listed with nothing running is no reason to wait."""
    try:
        from modules import progress

        if not mc_broker.host_busy():
            return 0
        import mc_plus_jobs

        listed = getattr(progress, "pending_tasks", None) or {}
        return max(len(listed) - mc_plus_jobs.pictures_running(), 0)
    except Exception:
        return 0


def llm_waits_for(role: str = "", background: bool = False) -> str:
    """What a request of the language model's waits for before it takes the image card, or
    ``""``: the pictures whose turn it is. ``background``: reading ahead, which waits for
    every picture there is, whoever's turn it is. Never raises."""
    try:
        if mc_broker.inside_host_job() or getattr(_quiet, "lane", False) or not shares(role):
            return ""
        if side() != IMAGE and not background:
            return ""
        ready = pictures_ready()
        if ready <= 0:
            return ""
        if mc_broker.host_busy():
            with _lock:
                _state["image_soft"] = 0.0
        elif not _held_back("image_soft", time.monotonic()):
            return ""
        return ("1 picture queued before it" if ready == 1
                else f"{ready} pictures queued before it")
    except Exception:
        logger.debug("Model Chain: could not ask whether the language model waits",
                     exc_info=True)
        return ""


class lane_thread:
    """The picture lane's own thread: a prompt it asks for itself is part of its job, and
    waiting for the pictures behind it would be waiting for itself."""

    def __enter__(self):
        self.was = getattr(_quiet, "lane", False)
        _quiet.lane = True
        return self

    def __exit__(self, *exc):
        _quiet.lane = self.was
        return False


# ------------------------------------------------------------- the picture's room --


class by_itself:
    """Moves of memory this extension makes itself: Forge's loader does not ask the
    language model for room inside one (:func:`install`)."""

    def __enter__(self):
        self.was = getattr(_quiet, "moving", False)
        _quiet.moving = True
        return self

    def __exit__(self, *exc):
        _quiet.moving = self.was
        return False


def _image_card():
    index = mc_broker.image_device_index()
    return index if index >= 0 else mc_broker.ANY_CARD


def llm_bytes() -> int:
    """What our language models hold on the image card, from the register: asking a runtime
    would wait for its lock, which another card's start holds until its model is loaded."""
    try:
        return int(mc_broker.resident_bytes(mc_broker.FAMILY_LLM, card=_image_card()))
    except Exception:
        return 0


def was_put_aside() -> bool:
    """Whether the language model left the card for a picture and has not been back."""
    with _lock:
        return _state["aside"]


def put_aside() -> None:
    with _lock:
        _state["aside"] = True


def llm_is_up() -> None:
    with _lock:
        _state["aside"] = False
        _loads.clear()


def _wait_for_the_llm(domain) -> bool:
    """Wait until no reply is being written on the image card: whether one was. No limit:
    a picture started beside one would share the card, which is what is never to happen. A
    llama-server that stopped answering is ended by its own watch (mc_llm_watchdog)."""
    waited = False
    while True:
        running = mc_broker.conflicting_llm(domain)
        if running is None:
            if waited:
                logger.info("Model Chain: the language model is done; the picture goes next")
                _say(None)
            return waited
        if not waited:
            waited = True
            logger.info("Model Chain: a picture waits for the language model on its card (%s)",
                        running.label)
        _say("Waiting for the language model to finish on this card…")
        time.sleep(POLL_SECONDS)


def _say(text) -> None:
    try:
        import mc_turns

        mc_turns._set_textinfo(text)
    except Exception:
        pass


def _asked_model(p) -> tuple:
    """The checkpoint and VAE/TE files this job runs with: a macro's own are in its
    override settings, which Forge applies after this."""
    import mc_memory
    from modules import shared

    asked = getattr(p, "override_settings", None) or {}
    name = asked.get("sd_model_checkpoint") or shared.opts.sd_model_checkpoint
    modules = asked.get("forge_additional_modules")
    return name, modules if modules is not None else mc_memory.current_modules()


def writer_first(p) -> bool:
    """Whether this generation's own prompt is written on this card before it loads
    anything (Creative Mode, a Smart layout, Neutralize Prompt): the language model stays
    for that, and leaves as Forge begins to load (:func:`_forge_needs`). Making the room
    first would stop the model the same generation starts again a second later."""
    try:
        if not shares():
            return False
        import mc_plan

        plan = mc_plan.build_for(p)
        return any(phase.name in (mc_plan.PROMPT_NEUTRALIZER, mc_plan.CREATIVE_WRITER,
                                  mc_plan.SPATIAL_COMPOSER)
                   for phase in getattr(plan, "phases", ()) or ())
    except Exception:
        logger.debug("Model Chain: could not ask whether a prompt is written first",
                     exc_info=True)
        return False


def image_starts(p) -> int:
    """First thing in a txt2img or img2img job: the card is the picture's. Waits for a
    reply being written there, then makes room for the whole job. The bytes freed. The
    second call in a job returns at once."""
    import mc_turns

    job = mc_turns._job_key(p)
    with _lock:
        if job is not None and _gated["job"] == job:
            return 0
    if side_by_side():
        with _lock:
            _gated["job"] = job
        return _beside_starts(p)
    _wait_for_the_llm(mc_broker.image_execution_domain())
    _take(IMAGE)
    with _lock:
        _gated["job"] = job
    if llm_bytes() <= 0 or writer_first(p):
        return 0
    import mc_arch
    import mc_memory

    mc_memory.join_preload()
    held = llm_bytes()
    name, modules = _asked_model(p)
    width, height = mc_arch.stage1_size(p)
    batch = _batch_of(p)
    freed = int(mc_memory.make_vram_room(name, modules, width, height, stage="this picture",
                                         batch=batch) or 0)
    if held > 0 and llm_bytes() <= 0:
        logger.info("Model Chain: the language model left the card for this picture; it comes "
                    "back at full size for its next turn")
    return freed


def _batch_of(p) -> int:
    try:
        return max(int(getattr(p, "batch_size", 1) or 1), 1)
    except (TypeError, ValueError):
        return 1


# ------------------------------------------------------------------- side by side --


def loads(waiter, loading: bool = True) -> None:
    """``waiter`` is about to load the language model on the image card (or no longer is):
    until it is up, a picture waits at the start of its job."""
    with _lock:
        if loading:
            _loads[id(waiter)] = time.monotonic()
        else:
            _loads.pop(id(waiter), None)


def nothing_to_load() -> None:
    """The request that has the turn found the language model up as it is to be."""
    with _lock:
        _loads.clear()


def picture_inside() -> bool:
    """Whether Forge has a job that is past :func:`image_starts`: its models are on the card
    or on their way there, and nothing is loaded beside them meanwhile."""
    return mc_broker.host_busy() and _gate["held"] <= 0


def _stopped() -> bool:
    try:
        from modules import shared

        return bool(getattr(shared.state, "interrupted", False))
    except Exception:
        return False


def _wait_for_a_load() -> None:
    """A picture about to start waits for the language model being loaded beside it: what
    the two take is measured before the picture loads anything."""
    with _lock:
        if not _loads:
            return
        _gate["held"] += 1
    logger.info("Model Chain: a picture waits for the language model to be loaded beside it")
    try:
        while _loads and not _stopped():
            _say("Waiting for the language model to load beside this picture…")
            time.sleep(POLL_SECONDS)
    finally:
        with _lock:
            _gate["held"] = max(_gate["held"] - 1, 0)
        _say(None)


def _store_path() -> str:
    try:
        from modules import paths

        base = paths.data_path
    except Exception:
        base = os.getcwd()
    return os.path.join(base, STORE)


def _known() -> "collections.deque":
    """The last pictures' needs, read from their file once: the language model is often
    started before the first picture after Forge."""
    global _needs
    with _lock:
        if _needs is None:
            found = []
            try:
                with open(_store_path(), encoding="utf-8") as file:
                    found = [int(one) for one in json.load(file).get("pictures", ())]
            except (OSError, ValueError, TypeError, AttributeError):
                found = []
            _needs = collections.deque((one for one in found if one > 0), PICTURES_KEPT)
        return _needs


def remember(needed: int) -> None:
    """A picture needed ``needed`` bytes of the card, activations and all."""
    needed = int(needed)
    if needed <= 0:
        return
    with _lock:
        known = _known()
        before = list(known)
        known.append(needed)
        after = list(known)
    if before == after:
        return
    path = _store_path()
    try:
        with open(path + ".tmp", "w", encoding="utf-8") as file:
            json.dump({"pictures": after}, file)
        os.replace(path + ".tmp", path)
    except OSError:
        logger.debug("Model Chain: could not keep what the last pictures needed", exc_info=True)


def picture_room() -> int:
    """What the language model leaves to pictures on the card they share, a picture being
    made or not: the most one of the last ones needed, else what the checkpoint chosen now
    is priced at, else 0."""
    with _lock:
        known = list(_known())
    if known:
        return max(known)
    try:
        import mc_memory
        import mc_plan
        from modules import shared

        name, modules = shared.opts.sd_model_checkpoint, mc_memory.current_modules()
        if not name:
            return 0
        weights = mc_plan.measured_weights(name, modules)
        if weights > 0:
            return int(mc_memory.pass_bytes_from_weights(weights, *LEAST_PIXELS))
        return int(mc_memory.vram_required_bytes(name, modules, *LEAST_PIXELS))
    except Exception:
        logger.debug("Model Chain: could not price a picture for the room it is left",
                     exc_info=True)
        return 0


def _picture_needs(p) -> int:
    """What this job needs of the card at its largest: its first pass at the checkpoint it
    runs with, and every stage of its plan."""
    import mc_arch
    import mc_memory

    name, modules = _asked_model(p)
    width, height = mc_arch.stage1_size(p)
    if width * height < LEAST_PIXELS[0] * LEAST_PIXELS[1]:
        width, height = LEAST_PIXELS
    needed = int(mc_memory.picture_bytes(name, modules, width, height, _batch_of(p)))
    try:
        import mc_plan

        plan = mc_plan.build_for(p)
        # The plan's own first stage is this pass at its asked size; a stage after it on
        # another checkpoint is what it can add.
        if plan is not None and len(plan.image_phases()) > 1:
            needed = max(needed, int(plan.image_working_peak()))
        needed += int(mc_plan.user_safety_bytes())
    except Exception:
        logger.debug("Model Chain: could not read this picture's plan", exc_info=True)
    return needed


def _beside_starts(p) -> int:
    """Side by side, first thing in a job: nothing, where the picture fits beside the
    language model. Else the reply being written is finished and the model leaves; it comes
    back in the room pictures of this size leave. The bytes freed."""
    import mc_memory

    _wait_for_a_load()
    mc_memory.join_preload()
    needed = _picture_needs(p)
    remember(needed)
    held = llm_bytes()
    if held <= 0 or needed <= 0:
        return 0
    room = int(mc_memory.free_vram_bytes()) + int(mc_memory.image_held_bytes())
    short = needed - room
    if short <= SLACK:
        logger.info("Model Chain: side by side — this picture needs %.1f GB and has %.1f GB "
                    "beside the language model's %.1f GB; both go on", needed / _GB,
                    room / _GB, held / _GB)
        return 0
    logger.info("Model Chain: side by side — this picture needs %.1f GB and has %.1f GB beside "
                "the language model's %.1f GB: the model leaves the card, and comes back in the "
                "room such a picture leaves", needed / _GB, room / _GB, held / _GB)
    return _take_the_models_room(short)


def _finish_the_reply() -> None:
    """Side by side, before the model leaves for a picture: a reply is finished, a
    conversation read ahead is stopped -- it is read again when the model is back."""
    try:
        import mc_llm_cache_update

        mc_llm_cache_update.give_way("", "a picture needs the card")
    except Exception:
        logger.debug("Model Chain: could not stop a reading ahead", exc_info=True)
    _wait_for_the_llm(mc_broker.image_execution_domain())


def _take_the_models_room(short: int) -> int:
    _finish_the_reply()
    _quiet.sized = True
    try:
        freed = int(mc_broker._reclaim_for_image(short, "this picture") or 0)
    finally:
        _quiet.sized = False
    if freed > 0:
        import mc_memory

        settle(int(mc_memory.free_vram_bytes()) + 1, lambda: int(mc_memory.free_vram_bytes()),
               seconds=min(SETTLE_SECONDS, 1.0))
    return freed


def picture_is_short(shortfall: int) -> int:
    """Side by side, before a pass takes the language model's room for ``shortfall`` bytes:
    what it still lacks once Forge's unused blocks are given back, 0 when that will do.
    What it lacked is remembered, so the model comes back small enough."""
    if getattr(_quiet, "sized", False) or llm_bytes() <= 0:
        return shortfall
    import mc_memory

    before = int(mc_memory.device_free_vram_bytes())
    mc_memory.release_cached_vram()
    short = int(shortfall) - max(int(mc_memory.device_free_vram_bytes()) - before, 0)
    if short <= SLACK:
        return 0
    remember(picture_room() + short)
    _finish_the_reply()
    return short


def _there_already(needed: int, free: int) -> bool:
    """Whether what Forge asks room for is on the card already: it asks for the whole of a
    model whose device tag says it was never loaded, and a copy made for a change of LoRAs
    inherits that tag from one that was not (``mc_memory.SamplerDemand.stale_tag``)."""
    import mc_memory

    resident = int(mc_memory.resident_vram_bytes() * 1.1)
    return resident >= needed // 2 and needed - resident <= free


def settle(needed: int, reading, seconds: float = SETTLE_SECONDS) -> int:
    """``reading()`` once it has reached ``needed``, or as it stands after ``seconds``: a
    process that ended gives its memory back a moment later, and what Forge reads now
    decides whether it loads the model whole."""
    until = time.monotonic() + seconds
    found = reading()
    while found < needed and time.monotonic() < until:
        time.sleep(0.1)
        found = reading()
    return found


# ---------------------------------------------------------------- inside Forge's loader --


def _is_image_device(device) -> bool:
    if getattr(device, "type", "") != "cuda":
        return False
    index = getattr(device, "index", None)
    if index is None:
        return True
    import mc_memory

    return int(index) == mc_memory.image_torch_ordinal()


def _host_counts_others(memory_management) -> bool:
    """Forge's ``--pynvml`` counts other processes itself."""
    return bool(getattr(memory_management, "PYNVML_IS_AVAILABLE", False))


def _forge_needs(memory_management, needed, device) -> None:
    """After Forge's own ``free_memory``: what it still lacks comes from the language model,
    never from system RAM. Any job, whatever tab or script loads the model."""
    if getattr(_quiet, "moving", False) or not mc_broker.host_busy():
        return
    if needed >= UNLOADS:
        return
    if llm_bytes() <= 0 or not _is_image_device(device):
        return
    import mc_memory

    free = int(memory_management.get_free_memory(device))
    short = int(needed - free)
    if short <= mc_memory.FIT_TOLERANCE_BYTES:
        return
    if side_by_side() and _there_already(int(needed), free):
        return
    with by_itself():
        if not side_by_side():
            _wait_for_the_llm(mc_broker.image_execution_domain())
        if mc_broker._reclaim_for_image(short, "what Forge is loading") > 0:
            settle(int(needed), lambda: int(memory_management.get_free_memory(device)))


def install() -> bool:
    """Put the true reading and the last check into Forge's memory management. Idempotent,
    and both ask on every call, so a changed setting needs no restart."""
    try:
        from backend import memory_management
    except Exception:
        return False
    if hasattr(getattr(memory_management, "get_free_memory", None), "_mc_original"):
        return True
    reading = getattr(memory_management, "get_free_memory", None)
    freeing = getattr(memory_management, "free_memory", None)
    if not callable(reading) or not callable(freeing):
        return False

    @functools.wraps(reading)
    def get_free_memory(dev=None, *args, **kwargs):
        found = reading(dev, *args, **kwargs)
        try:
            hidden = mc_broker.unseen_vram_bytes()
            if hidden <= 0 or _host_counts_others(memory_management) \
                    or not _is_image_device(dev or memory_management.get_torch_device()):
                return found
            if isinstance(found, tuple):
                return (max(found[0] - hidden, 0), *found[1:])
            return max(found - hidden, 0)
        except Exception:
            return found

    @functools.wraps(freeing)
    def free_memory(memory_required, device, *args, **kwargs):
        unloaded = freeing(memory_required, device, *args, **kwargs)
        try:
            _forge_needs(memory_management, memory_required, device)
        except Exception:
            logger.warning("Model Chain: could not ask the language model for the room Forge "
                           "needs", exc_info=True)
        return unloaded

    get_free_memory._mc_original = reading
    free_memory._mc_original = freeing
    memory_management.get_free_memory = get_free_memory
    memory_management.free_memory = free_memory
    return True


def uninstall() -> None:
    try:
        from backend import memory_management
    except Exception:
        return
    for name in ("get_free_memory", "free_memory"):
        original = getattr(getattr(memory_management, name, None), "_mc_original", None)
        if original is not None:
            setattr(memory_management, name, original)


def on_app_started(*_args) -> None:
    install()
