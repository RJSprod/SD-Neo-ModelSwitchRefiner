"""Every SeedVR2 and SAM2 request in one line, each on an NVIDIA card that has finished what it was
doing.

Asked for on 2026-12-29, when SeedVR2 took WinkyUpscaler 2's place: "make seedVR2 nvidia gpu only, no
fall back to intel arc or cpu ... if processors are busy, than we wait! It should simply delay what
ever we are doing and complete when a GPU frees up", and "Build with unloading".

SAM2, which outlines for ``@mask`` (:mod:`mc_sam2`), stands in the same line by the same rules since
2026-12-31: "Can we run the same rules as seedvr2 where I can choose and have fall back?" What is each
one's own is its :class:`Work`.

* **The line** (:func:`run`). ``@upscale``, MOSS Ref Fast's sharpening and ``@mask`` come here and
  nowhere else. One runs at a time, in the order asked, a reference a generation is waiting for first.
* **The card.** The NVIDIA cards, the one with the most memory first, from the one chosen in Settings
  down: never one above it. One that is working (:func:`busy_on`) is waited for. Of those that are
  not, the first with room takes it; when none has room, the first is made room on. When all are
  working it stands in line on each and takes the first that is given to it.
* **Its turn** (:mod:`mc_turns`), as a guest there: work that has started finishes, idle models are
  moved off only as far as it is short of room, a picture or a reply that comes meanwhile waits for
  it, and what was moved is let back when it ends. A reference is asked for from inside Forge's own
  generation, whose card it may need, so that turn does not wait for the generation (``inside_job``).
* **One that fails**, or cannot be cleared, hands its picture to the next card it may use. When there
  is none, :func:`run` raises: waiting would mend nothing.

SeedVR2 holds about 6 GB at most, whatever the picture's size (docs/31 §15), and SAM2 about 2
(docs/28 §132.5).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import mc_seedvr2_runtime as runtime
from mc_seedvr2_runtime import Failed, Stopped

logger = logging.getLogger("model_chain")

SECTION = ("model_chain_upscale", "Model Chain: Upscale")
OPT_DEVICE = "model_chain_upscale_device"
OPT_OUTLINES = "model_chain_mask_device"
AUTOMATIC = "Automatic"
PROCESSOR = "Processor"
"""SAM2's alone, and only where it is chosen: nothing falls to it."""
GONE = ("Intel Arc", "Processor")
"""Choices of WinkyUpscaler 2's that SeedVR2 has not: a saved one is Automatic."""
GUEST = "seedvr2"
"""The one process of both, as :mod:`mc_turns` knows it."""

GB = 1024 ** 3
NEED = 6 * GB
"""The weights and the driver's share, 3.1 GB, and at most 2.6 more while it works (16 megapixels)."""
NEED_OUTLINES = 5 * GB // 2
"""0.8 GB of weights, 0.5 while it works and the driver's share, with room to spare."""
NEED_RAM = 2 * GB

WORKING_PERCENT = 40
LOOK_AGAIN_SECONDS = 0.6
WAIT_SECONDS = 1.0
LOOK_SECONDS = 5.0
"""How often the other cards are looked at while it stands in line on one."""
STEP_SECONDS = 0.1
ELSEWHERE = "another program is working there"
LEAVE_SECONDS = 12.0
FAR = 24
"""Levels, of 255, a made picture's blocks may be from the picture's own, on average."""


@dataclass(frozen=True)
class Place:
    name: str
    index: int
    uuid: str
    total: int = 0
    free: int = 0


@dataclass(frozen=True)
class Work:
    """What is each network's own. ``instead`` ends the sentence that no card was found."""
    network: str
    option: str
    need: int
    doing: str
    instead: str = ""

    @property
    def label(self) -> str:
        return runtime.LABELS[self.network]


UPSCALE = Work(runtime.UPSCALER, OPT_DEVICE, NEED, "Upscaling")
OUTLINE = Work(runtime.OUTLINER, OPT_OUTLINES, NEED_OUTLINES, "Tracing its outline",
               " Settings, Model Chain: Upscale can put it on the processor.")


# --------------------------------------------------------------------- the setting --


def settings(shared) -> dict:
    import gradio as gr

    try:
        if shared.opts.data.get(OPT_DEVICE) in GONE:
            shared.opts.data[OPT_DEVICE] = AUTOMATIC
    except Exception:
        pass
    return {OPT_DEVICE: shared.OptionInfo(
        AUTOMATIC, "Run SeedVR2 on", gr.Dropdown, lambda: {"choices": names()}).info(
        "For @upscale and MOSS Ref Fast's sharpening, one picture at a time, on an NVIDIA card. Automatic takes the "
        "card with the most memory, or another that is free sooner. A card chosen by name is waited for; one with "
        "less memory may be used instead, never one above it. A working card finishes first, and idle models are "
        "unloaded when there is no room beside them. Set it before the next picture; nothing needs a restart"),
            OPT_OUTLINES: shared.OptionInfo(
        AUTOMATIC, "Run SAM2 on", gr.Dropdown, lambda: {"choices": names(OUTLINE)}).info(
        "For @mask, by the same rules and in the same line. Processor waits for no card and takes some seconds; it "
        "is used only when it is chosen here")}


def chosen(work: Work = UPSCALE) -> str:
    try:
        from modules import shared

        found = str(getattr(shared.opts, work.option, "") or AUTOMATIC)
        return AUTOMATIC if work is UPSCALE and found in GONE else found
    except Exception:
        return AUTOMATIC


def cards() -> list:
    """The NVIDIA cards as they are now, the one with the most memory first."""
    try:
        from prompt_master.inference.device_detection import detect_gpus

        found = [Place(str(gpu.name), int(gpu.physical_index), str(gpu.uuid), int(gpu.memory_total_mb or 0) * 1024 ** 2,
                       int(gpu.memory_free_mb or 0) * 1024 ** 2)
                 for gpu in detect_gpus(timeout=5) if gpu.uuid]
    except Exception:
        return []
    found.sort(key=lambda place: (-place.total, place.index))
    named: dict = {}
    for at, place in enumerate(found):
        named[place.name] = named.get(place.name, 0) + 1
        if named[place.name] > 1:  # two of one model are two choices
            found[at] = Place(f"{place.name} ({named[place.name]})", place.index, place.uuid, place.total, place.free)
    return found


def names(work: Work = UPSCALE) -> list:
    """What Settings offers. One saved for a card that is not there now stays in the list."""
    found = [AUTOMATIC, *(place.name for place in cards()), *([PROCESSOR] if work is OUTLINE else [])]
    return found if chosen(work) in found else [*found, chosen(work)]


def allowed(work: Work = UPSCALE) -> list:
    """The cards a picture may go to, the one it would rather have first."""
    found, wanted = cards(), chosen(work)
    if not found:
        raise Failed(f"{work.label} needs an NVIDIA graphics card, and none was found.{work.instead}")
    if wanted == AUTOMATIC:
        return found
    at = next((at for at, place in enumerate(found) if place.name == wanted), None)
    if at is None:
        raise Failed(f"The graphics card chosen for {work.label} under Settings, Model Chain: Upscale was not found.")
    return found[at:]


# ------------------------------------------------------------------------ the card --


def _domain(place: Place):
    import mc_broker

    return mc_broker.cuda_execution(place.index, uuid=place.uuid, name=place.name.split(" (")[0])


def _same(one, other) -> bool:
    import mc_broker

    return bool(one) and mc_broker.card_identity(one) == mc_broker.card_identity(other)


def is_forges(place: Place) -> bool:
    """Whether Forge makes its pictures on ``place``."""
    try:
        import mc_broker

        return mc_broker.image_execution_domain().conflicts_with(_domain(place))
    except Exception:
        return False


def _working(place: Place) -> int:
    """How busy the driver says a card is, in percent, or 0 when it does not say."""
    from prompt_master.inference import device_detection

    for row in device_detection._query("uuid,utilization.gpu", 5) or []:
        if len(row) == 2 and _same(row[0], place.uuid):
            try:
                return int(float(row[1]))
            except ValueError:
                return 0
    return 0


def busy_on(place: Place, first: bool = False) -> str:
    """What is working on ``place``, in words, or ``""``. ``first``: Forge is waiting for this
    itself, so its own card is not busy with the picture it is waiting to begin."""
    import mc_broker
    import mc_turns
    import mc_wangp

    domain = _domain(place)
    if any(entry.domain.conflicts_with(domain) for entry in mc_broker.active_workloads()):
        return "the language model is writing"
    ours = first and is_forges(place)
    if not ours and is_forges(place) and mc_broker.host_busy():
        return "Forge is making a picture"
    wan = mc_wangp.presence(fresh=True)
    if wan.available and wan.running and _same(wan.uuid, place.uuid) and (
            wan.generating is True or mc_wangp.busy() is True):
        return "WanGP is working"
    for each in mc_turns.snapshot():
        # A turn that waits for the generation that waits for this would be waited for in vain.
        if _same(each["uuid"], place.uuid) and (each["holding"] or (not ours and (each["active"] or each["queued"]))):
            return f"{each['guest']} has it"
    if not ours and not runtime.working(place.uuid) and _working(place) >= WORKING_PERCENT:
        # The driver's figure is over the last second: what has just ended still shows in it.
        time.sleep(LOOK_AGAIN_SECONDS)
        if _working(place) >= WORKING_PERCENT:
            return ELSEWHERE
    return ""


def _roomy(place: Place, need: int = NEED) -> bool:
    """Whether ``place`` has room beside everything on it."""
    import mc_broker
    import mc_turns

    free = place.free - mc_broker.unseen_vram_bytes(card=place.index) + runtime.held_bytes(place.uuid)
    return free >= need + mc_turns.VRAM_MARGIN_BYTES


class Guest:
    """The process as :mod:`mc_turns` sees it. ``label``: whose request stands first, which is what
    a picture or a reply that waits for it names."""

    label = "SeedVR2"

    def resident_bytes(self, card_uuid: str) -> int:
        return runtime.held_bytes(card_uuid)

    def rendering(self, card_uuid: str) -> bool:
        return runtime.working(card_uuid)

    def evict(self, card_uuid: str, reason: str) -> int:
        held = runtime.held_bytes(card_uuid)
        if held:
            runtime.stop(reason)
        return held


_guest = Guest()


# ------------------------------------------------------------------------ the line --

_line = threading.Condition()
_waiting: list = []
_firsts: set = set()
_running = None
_now_on = None


def on_card(card) -> bool:
    """Whether a picture is being worked on on the physical card ``card`` this moment."""
    return _now_on == card and card is not None


def _join(ticket, first: bool, again: bool = False) -> None:
    with _line:
        _waiting.insert(0 if again else sum(1 for each in _waiting if each in _firsts) if first else len(_waiting),
                        ticket)
        if first:
            _firsts.add(ticket)


def _ours(ticket) -> bool:
    with _line:
        return _running is None and bool(_waiting) and _waiting[0] is ticket


def _leave(ticket) -> None:
    global _running

    with _line:
        if ticket in _waiting:
            _waiting.remove(ticket)
        _firsts.discard(ticket)
        if _running is ticket:
            _running = None
        _line.notify_all()


def run(picture, size, tick=None, *, first=False, say=None):
    """``picture`` (RGB) as one of ``size`` (width, height), however long it takes a card to come free
    (the module's **The line**). ``tick(done, steps)`` is asked all the while, and True from it stops
    (:class:`Stopped`); ``say(words)`` is told what it is doing."""
    def made(place):
        return _made(place, picture, size, tick or _on)

    def told(made, seconds, place):
        logger.info("Model Chain: SeedVR2 made a picture of %dx%d into %dx%d in %.1f s on the %s",
                    *picture.size, *made.size, seconds, place.name)

    return take(UPSCALE, made, told, tick, first=first, say=say)


def _on(done, steps) -> bool:
    return False


def take(work: Work, make, told, tick=None, *, first=False, say=None):
    """``make(place)`` on the card ``work`` is given in the line, and ``told(made, seconds, place)``
    for the log. ``tick``, ``first`` and ``say`` are :func:`run`'s."""
    global _now_on

    ticket, tried = object(), {}
    say = say or (lambda words: None)
    tick = tick or _on
    _join(ticket, first)
    try:
        while True:
            place, turn = _card(work, ticket, first, tried, tick, say)
            kept = False
            try:
                began = time.perf_counter()
                say(f"{work.doing} on the {place.name}")
                _now_on = place.index
                try:
                    made = make(place)
                finally:
                    _now_on = None
                told(made, time.perf_counter() - began, place)
                kept = True
                return made
            except Stopped:
                raise
            except Exception as error:
                said = str(error) if isinstance(error, Failed) else type(error).__name__
                tried[place.uuid] = said
                logger.warning("Model Chain: %s could not run on the %s (%s)", work.label, place.name, said)
                _leave(ticket)
                _join(ticket, first, again=True)
            finally:
                with _line:
                    another = any(each is not ticket for each in _waiting)
                # Kept only for another picture that is waiting now, so what was moved comes back at once,
                # and never under a generation (mc_turns ends that one itself).
                turn.finish(keep_warm=kept and another)
                _gone(turn)
    finally:
        _leave(ticket)
        _let_go()


def _let_go() -> None:
    """The process kept for a picture that was called off meanwhile leaves too."""
    import mc_turns

    with _line:
        if _waiting or _running is not None:
            return
    for each in mc_turns.snapshot():
        if each["warm"] == GUEST:
            mc_turns.end_warm(mc_turns._state(each["uuid"]), "no more pictures are waiting")


def _gone(turn) -> None:
    """Waits until the card is the next one's: a generation about to begin measures what is free."""
    import mc_turns

    until = time.monotonic() + LEAVE_SECONDS
    while turn.phase not in mc_turns.FINAL and time.monotonic() < until:
        time.sleep(0.05)


def _card(work: Work, ticket, first: bool, tried: dict, tick, say) -> tuple:
    """The card this request runs on, and its turn there, granted.

    One that is idle is asked for alone. When none is, it stands in line on every one it may use
    and takes the first that is given to it: work that has started there finishes, and what comes
    after it waits. A card some other program is working on has no line, and is looked at again."""
    global _running

    import mc_turns

    said, asked, looked, known = "", {}, 0.0, []

    def told(words: str) -> None:
        nonlocal said
        if words != said:
            said = words
            logger.info("Model Chain: %s: %s", work.label, words)
            say(words)
        if tick(0, 1):
            raise Stopped()

    def ask(place: Place, why: str = "") -> None:
        _guest.label = work.label
        mc_turns.register_guest(GUEST, _guest)
        asked[place.uuid] = (place, why, mc_turns.request(
            GUEST, place.uuid, need_vram=work.need, need_ram=NEED_RAM, label=work.label, gentle=True,
            inside_job=first and is_forges(place)))

    def drop(but: str = "") -> None:
        for uuid in [each for each in asked if each != but]:
            turn = asked.pop(uuid)[2]
            # Both, or one given the card this very moment would keep it.
            turn.finish(keep_warm=False)
            turn.cancel()

    try:
        while True:
            if not _ours(ticket):
                drop()
                told("Waiting for the picture before this one")
                with _line:
                    _line.wait(WAIT_SECONDS / 4)
                continue
            for place, _why, turn in list(asked.values()):
                if turn.phase == mc_turns.BLOCKED:
                    tried[place.uuid] = (turn.warning or "The card could not be cleared").rstrip(".") + "."
                if turn.phase in mc_turns.FINAL:
                    del asked[place.uuid]
            given = next((each for each in asked.values() if each[2].granted), None)
            if given is not None:
                with _line:
                    if _running is None and _waiting and _waiting[0] is ticket:
                        _running = ticket
                        _waiting.remove(ticket)
                if _running is not ticket:
                    continue
                drop(but=given[0].uuid)
                return given[0], given[2]
            moving = next((place for place, _why, turn in asked.values() if turn.phase == mc_turns.MAKING_ROOM), None)
            if moving is not None:
                told(f"Making room on the {moving.name}")
            elif time.monotonic() - looked >= (LOOK_SECONDS if asked else WAIT_SECONDS):
                looked = time.monotonic()
                try:
                    known = allowed(work)
                except Failed:
                    if not known:
                        raise
                    # Asked for as long as a wait may last, the driver does not answer every time.
                left = [place for place in known if place.uuid not in tried]
                if not left and not asked:
                    raise Failed(list(tried.values())[-1])
                idle, busy = [], []
                for place in left:
                    if place.uuid not in asked:
                        why = _why_busy(place, first)
                        (busy if why else idle).append((place, why))
                if idle:
                    ask(next((place for place, _why in idle if _roomy(place, work.need)), idle[0][0]))
                else:
                    for place, why in busy:
                        if why != ELSEWHERE:
                            ask(place, why)
                    waited = [(place, why) for place, why, _turn in asked.values()] + [
                        each for each in busy if each[1] == ELSEWHERE]
                    told("Waiting for " + " or ".join(
                        f"the {place.name}" + (f" ({why})" if why else "") for place, why in waited))
            told(said)
            time.sleep(STEP_SECONDS)
    except BaseException:
        drop()
        raise


def _why_busy(place: Place, first: bool) -> str:
    try:
        return busy_on(place, first)
    except Exception:
        logger.debug("Model Chain: a card could not be asked whether it is busy", exc_info=True)
        return ""  # its turn asks again


def _made(place: Place, picture, size, tick):
    import numpy
    from PIL import Image

    import mc_moss_ref_upscale as upscale

    runtime.start(place.uuid, upscale.path(upscale.TRANSFORMER), upscale.path(upscale.AUTOENCODER))
    if tick(0, 1):
        raise Stopped()
    made = Image.fromarray(runtime.picture(numpy.asarray(picture, dtype=numpy.uint8), size, tick))
    if not alike(picture, made):
        raise Failed("Its answer was not the picture it was given.")
    return made


def alike(picture, made) -> bool:
    """Whether ``made`` shows what ``picture`` does, each brought down to a few blocks: a driver
    that computes nonsense gives a picture too."""
    import numpy
    from PIL import Image

    size = tuple(max(1, min(32, side // 16)) for side in picture.size)
    before, after = (numpy.asarray(each.resize(size, Image.BOX), dtype=numpy.float32) for each in (picture, made))
    return float(numpy.abs(before - after).mean()) <= FAR


def shutdown() -> None:
    """The extension's unload."""
    runtime.stop("the WebUI is reloading")
