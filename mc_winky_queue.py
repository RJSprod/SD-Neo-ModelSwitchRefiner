"""Every WinkyUpscaler 2 request in one line, each on a device with nothing else to do.

Asked for on 2026-12-29: "I want model switch refiner to manage a queue of all winky upscale
request, and send them to target of my choosing. Make upscale a settings menu option separate
where I can set CPU, Intel arc, 3090, or 5090 as target for queue. Rather than mandating a
processor, I would like there to be a fallback logic to try to avoid running on a device that has
activity. So prefer 5090, second 3090, [then] Intel Arc, and then last CPU."

* **The line** (:func:`run`). ``@upscale`` and MOSS Ref Fast's sharpening come here and nowhere
  else. One runs at a time, in the order asked, a reference a generation is waiting for first. One
  on the processor takes a minute, so while it runs the next may go to a card that has come free.
* **The device** (:func:`choose`), decided as each one's turn comes, down one list: the NVIDIA
  cards, the one with the most memory first, the Intel Arc, the processor. It starts at the one
  chosen in Settings and never goes to one above it ("If I set 3090, and 3090 is busy, it should
  fall back to arc or CPU, not 5090!"). One that is working (:func:`busy_on`) or has less than
  :data:`ROOM` free is passed over. Nothing is ever moved off a card for it.
* **One that fails** hands its picture to the next device, and is left alone for
  :data:`REST_SECONDS`; one whose answer is not the picture it was given, for the session.

On a card it holds about a gigabyte, whatever the picture's size, because it works a tile at a
time (docs/31 §13).
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass

import mc_moss_ref_upscale as winky
import mc_winky_runtime as runtime

logger = logging.getLogger("model_chain")

SECTION = ("model_chain_upscale", "Model Chain: Upscale")
OPT_DEVICE = "model_chain_upscale_device"
AUTOMATIC, ARC, PROCESSOR = "Automatic", "Intel Arc", "Processor"

GB = 1024 ** 3
ROOM = GB * 3 // 2
"""What a card must have free: about 0.3 GB for the largest tile at half precision, the weights, the
driver's own share of a new process, and some left over."""
ARC_ROOM = 2 * GB
"""The Arc's memory is system RAM."""

WORKING_PERCENT = 40
LOOK_AGAIN_SECONDS = 0.6
WAIT_SECONDS = 0.25
REST_SECONDS = 600.0
FAR = 24
"""Levels, of 255, a made picture's blocks may be from the picture's own, on average."""


@dataclass(frozen=True)
class Place:
    key: str
    kind: str
    name: str
    index: int = -1
    uuid: str = ""
    total: int = 0
    free: int = 0

    @property
    def words(self) -> str:
        return "processor" if self.kind == "cpu" else self.name


THE_ARC = Place("arc", "arc", ARC)
THE_PROCESSOR = Place("cpu", "cpu", PROCESSOR)


# --------------------------------------------------------------------- the setting --


def settings(shared) -> dict:
    import gradio as gr

    return {OPT_DEVICE: shared.OptionInfo(
        AUTOMATIC, "Run WinkyUpscaler 2 on", gr.Dropdown, lambda: {"choices": names()}).info(
        "For @upscale and MOSS Ref Fast's sharpening, one picture at a time. When this one is working or short of "
        "memory the next one down is used, never one above it: the NVIDIA card with the most memory, the other NVIDIA "
        "cards, the Intel Arc, the processor. Automatic starts at the top. The Arc needs Enhanced deep vision set up. Set it before "
        "the next picture; nothing needs a restart")}


def chosen() -> str:
    try:
        from modules import shared

        return str(getattr(shared.opts, OPT_DEVICE, "") or AUTOMATIC)
    except Exception:
        return AUTOMATIC


def cards() -> list:
    """The NVIDIA cards as they are now, the one with the most memory first."""
    try:
        from prompt_master.inference.device_detection import detect_gpus

        found = [Place(f"cuda:{gpu.uuid}", "cuda", str(gpu.name), int(gpu.physical_index), str(gpu.uuid),
                       int(gpu.memory_total_mb or 0) * 1024 ** 2, int(gpu.memory_free_mb or 0) * 1024 ** 2)
                 for gpu in detect_gpus(timeout=5) if gpu.uuid]
    except Exception:
        return []
    found.sort(key=lambda place: (-place.total, place.index))
    named: dict = {}
    for at, place in enumerate(found):
        named[place.name] = named.get(place.name, 0) + 1
        if named[place.name] > 1:  # two of one model are two choices
            found[at] = Place(place.key, place.kind, f"{place.name} ({named[place.name]})", place.index, place.uuid,
                              place.total, place.free)
    return found


def names() -> list:
    """What Settings offers. One saved for a card that is not there now stays in the list."""
    found = [AUTOMATIC, *(place.name for place in cards()), ARC, PROCESSOR]
    return found if chosen() in found else [*found, chosen()]


# ---------------------------------------------------------------------- the device --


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

        return place.kind == "cuda" and mc_broker.image_execution_domain().conflicts_with(_domain(place))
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

    if place.kind == "cpu":
        return ""
    if place.kind == "arc":
        if any(entry.domain.is_sycl for entry in mc_broker.active_workloads()):
            return "the language model is writing there"
        import mc_spatial_runtime

        return "deep vision is looking at a picture there" if mc_spatial_runtime.working() else ""
    domain = _domain(place)
    if any(entry.domain.conflicts_with(domain) for entry in mc_broker.active_workloads()):
        return "the language model is writing there"
    forges = is_forges(place)
    if forges and not first and mc_broker.host_busy():
        return "Forge is making a picture there"
    wan = mc_wangp.presence(fresh=True)
    if wan.available and wan.running and _same(wan.uuid, place.uuid) and (
            wan.generating is True or mc_wangp.busy() is True):
        return "WanGP is working there"
    if any(_same(each["uuid"], place.uuid) and (each["active"] or each["queued"]) for each in mc_turns.snapshot()):
        return "the Voice Box is speaking there"
    if not (forges and first) and _working(place) >= WORKING_PERCENT:
        # The driver's figure is over the last second: what has just ended still shows in it.
        time.sleep(LOOK_AGAIN_SECONDS)
        if _working(place) >= WORKING_PERCENT:
            return "something is working there"
    return ""


def _short(place: Place, first: bool) -> bool:
    """Whether ``place`` has too little memory free. A worker already there needs no more."""
    if place.kind == "cpu" or runtime.running(place.key):
        return False
    import mc_broker

    if place.kind == "arc":
        return not mc_broker.host_ram_fits(ARC_ROOM)
    # On some machines the driver's reading never saw a llama-server that is there.
    unseen = mc_broker.unseen_vram_bytes(card=place.index)
    if place.free - unseen >= ROOM:
        return False
    if first and is_forges(place) and mc_broker.release_cached_vram() > 0:
        # What Forge's allocator keeps for later, on its own thread and before it samples.
        return next((now.free for now in cards() if now.key == place.key), 0) - unseen < ROOM
    return True


_resting: dict = {}


def choose(first: bool = False, tried=()) -> tuple:
    """The device the next picture goes to (the module's **The device**), and why each one
    before it was passed over."""
    wanted = chosen()
    order = [*cards(), THE_ARC, THE_PROCESSOR]
    passed = []
    if wanted != AUTOMATIC:
        at = next((at for at, place in enumerate(order) if place.name == wanted), None)
        if at is None:  # a card that is not there now: which of the others stand above it is not known
            passed.append(f"{wanted}: it was not found")
            at = order.index(THE_ARC)
        order = order[at:]
    for place in order:
        if place.kind == "cpu":
            break
        why = ""
        if place.key in tried or _resting.get(place.key, 0.0) > time.monotonic():
            why = "it failed there"
        elif place.kind == "arc" and not runtime.arc_ready():
            why = "Enhanced deep vision is not set up" if wanted == ARC else "-"
        else:
            try:
                why = busy_on(place, first)
                if not why and _short(place, first):
                    why = "it has too little memory free"
            except Exception:
                logger.debug("Model Chain: a device could not be asked whether it is busy", exc_info=True)
                why = "it could not be read"
        if not why:
            break
        if why != "-":
            passed.append(f"{place.name}: {why}")
    return place, passed


# ------------------------------------------------------------------------ the line --

_line = threading.Condition()
_waiting: list = []
_firsts: set = set()
_on: dict = {"card": None, "cpu": None}


def _slot(place: Place) -> str:
    return "cpu" if place.kind == "cpu" else "card"


@contextlib.contextmanager
def _turn(first: bool, tried, tick, tiles: int):
    """This request's turn: waits for it, and is given the device it runs on."""
    ticket = object()
    with _line:
        at = sum(1 for each in _waiting if each in _firsts) if first or tried else len(_waiting)
        _waiting.insert(at, ticket)
        if first or tried:
            _firsts.add(ticket)
    held = ""
    try:
        while not held:
            with _line:
                ours = _waiting[0] is ticket and _on["card"] is None
            if ours:
                place, passed = choose(first, tried)
                with _line:
                    if _waiting[0] is ticket and _on["card"] is None and _on[_slot(place)] is None:
                        held = _slot(place)
                        _on[held] = ticket
                        _leave(ticket)
            if not held:
                if tick is not None and tick(0, tiles):
                    raise winky.Stopped()
                with _line:
                    _line.wait(LOOK_AGAIN_SECONDS if ours else WAIT_SECONDS)
        if passed:
            logger.info("Model Chain: WinkyUpscaler 2 goes to the %s (%s)", place.words, "; ".join(passed))
        yield place
    finally:
        with _line:
            _leave(ticket)
            if held:
                _on[held] = None
            _line.notify_all()


def _leave(ticket) -> None:
    if ticket in _waiting:
        _waiting.remove(ticket)
    _firsts.discard(ticket)
    _line.notify_all()


def on_card(card) -> bool:
    """Whether a picture is being upscaled on the physical card ``card`` this moment."""
    return _now_on == card and card is not None


_now_on = None


def run(picture, tick=None, *, first=False, on=None):
    """``picture`` (RGB) four times as large (the module's **The line**)."""
    tried: list = []
    tiles = winky.count(picture.size)
    while True:
        with _turn(first, tuple(tried), tick, tiles) as place:
            if on is not None:
                on(place.words)
            began = time.perf_counter()
            try:
                made = _made(place, picture, tick, first)
            except winky.Stopped:
                raise
            except Exception as error:
                if place.kind == "cpu":
                    raise
                tried.append(place.key)
                if not getattr(error, "short", False):
                    _resting[place.key] = (float("inf") if isinstance(error, NotThePicture)
                                           else time.monotonic() + REST_SECONDS)
                logger.warning("Model Chain: WinkyUpscaler 2 could not run on the %s (%s); the next device is "
                               "tried", place.words, error if isinstance(error, (runtime.Failed, NotThePicture))
                               else type(error).__name__)
                continue
            logger.info("Model Chain: WinkyUpscaler 2 made a picture of %dx%d into %dx%d in %.1f s on the %s",
                        *picture.size, *made.size, time.perf_counter() - began, place.words)
            return made


def _made(place: Place, picture, tick, first: bool):
    global _now_on

    if place.kind == "cpu":
        return winky.tiled(winky.on_processor(), picture, tick)
    _now_on = place.index if place.kind == "cuda" else None
    fresh = not runtime.running(place.key)
    done = False
    try:
        runtime.start(place.key, place.kind, winky.path(), place.uuid)
        made = winky.tiled(runtime.tile, picture, tick)
        if not alike(picture, made):
            raise NotThePicture("its answer was not the picture it was given")
        done = True
        return made
    except winky.Stopped:
        done = True
        raise
    finally:
        try:
            taken = 0
            if done and place.kind == "cuda":
                taken = (place.free - next((now.free for now in cards() if now.key == place.key), place.free)
                         if fresh else runtime.held_bytes(place.index))
            # A generation about to begin on this very card has the room back first.
            runtime.rest(place.index, taken, keep=done and not (first and is_forges(place)))
        finally:
            _now_on = None


class NotThePicture(RuntimeError):
    """A device answered with something that is not the picture it was given."""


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
