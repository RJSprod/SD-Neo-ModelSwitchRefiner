"""SeedVR2's or SAM2's process on a graphics card: started, asked, and ended here.

One at a time, with one of the two networks, on one NVIDIA card (``seedvr2_worker/worker.py``),
through Forge's own Python. Which card, whose turn it is and when it leaves are
:mod:`mc_seedvr2_queue`'s; its ties to this process are :mod:`mc_spatial_runtime`'s. Nothing logged here names a path or a picture.
"""

from __future__ import annotations

import atexit
import io
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import mc_spatial_runtime as spatial

logger = logging.getLogger("model_chain")

START_TIMEOUT = 300.0
"""PyTorch and 2.9 GB of weights from a cold disk."""
STEP_TIMEOUT = 180.0
STOP_TIMEOUT = 5.0
UPSCALER, OUTLINER = "seedvr2", "sam2"
LABELS = {UPSCALER: "SeedVR2", OUTLINER: "SAM2"}
STARTING = {UPSCALER: 3 * 1024 ** 3, OUTLINER: 3 * 1024 ** 3 // 2}
"""What it is said to hold until it says so itself: its weights and the driver's share."""


class Failed(RuntimeError):
    """The process could not start, did not answer, or could not make the picture."""


class Stopped(Exception):
    """``tick`` asked it to stop."""


_lock = threading.RLock()
_process = None
_answers = None
_uuid = ""
_network = UPSCALER
_held = 0
_working = False
_hooked = False


def _script() -> Path:
    return Path(__file__).resolve().parent / "seedvr2_worker" / "worker.py"


def _command() -> list:
    from seedvr2_worker.worker import MARKER

    return [sys.executable, str(_script()), MARKER, "--parent-pid", str(os.getpid())]


def _environment(uuid: str) -> dict:
    environ = dict(os.environ)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        environ.pop(name, None)
    # Its packages are found as Forge's are, a user's own folder of them included.
    environ.update(CUDA_VISIBLE_DEVICES=uuid, PYTHONIOENCODING="utf-8")
    return environ


def label() -> str:
    """The name of the network it has, or had last."""
    return LABELS[_network]


def start(uuid: str, *files: str, network: str = UPSCALER, device: str = "cuda:0") -> None:
    """The process on the card ``uuid`` with ``network`` read from ``files``, started unless it is
    there already."""
    global _process, _answers, _uuid, _held, _network

    with _lock:
        if running(uuid) and _network == network:
            return
        _end("another card or network was asked for")
        _network = network
        try:
            started = subprocess.Popen(  # noqa: S603 - a command this module built
                _command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=_environment(uuid), cwd=str(_script().parent.parent), bufsize=0, close_fds=True)
            _process, _uuid, _held = started, uuid, STARTING[network]
            # A picture of 50 MB in pieces the size of a pipe's would be joined again at each.
            _answers = io.BufferedReader(started.stdout, 1 << 20)
            spatial._die_with_us(started)
            threading.Thread(target=_drain, args=(started,), name="mc-seedvr2-stderr", daemon=True).start()
            reply, _body = _ask({"op": "start", "network": network, "files": list(files),
                                 "device": device, "parent_pid": os.getpid()}, b"", START_TIMEOUT)
            if _hex(reply.get("uuid")) and _hex(reply.get("uuid")) != _hex(uuid):
                raise Failed(f"{label()} came up on another card.")
        except Exception as error:
            _end("it did not start")
            if isinstance(error, Failed):
                raise
            raise Failed(f"{label()} could not be started ({type(error).__name__}).") from error
        _hook()


def picture(given, size, tick=None):
    """``given``'s pixels (height by width by 3) as a picture of ``size`` (width, height).
    ``tick(done, steps)`` is called as it goes; True from it stops (:class:`Stopped`)."""
    import numpy

    height, width = given.shape[:2]
    header = {"op": "picture", "width": width, "height": height, "across": int(size[0]), "down": int(size[1])}
    body = _worked(header, given.tobytes(), tick)
    if len(body) != size[0] * size[1] * 3:
        raise Failed("SeedVR2 answered with a picture of the wrong size.")
    return numpy.frombuffer(body, numpy.uint8).reshape(size[1], size[0], 3)


def outline(given, boxes, tick=None):
    """How sure SAM2 is, over 0 inside, that each of 256 by 256 places over the whole of ``given``
    (as :func:`picture`'s) is in what ``boxes`` (pixels: left, top, right, bottom) hold."""
    import numpy

    height, width = given.shape[:2]
    body = _worked({"op": "outline", "width": width, "height": height,
                    "boxes": [[float(side) for side in box] for box in boxes]}, given.tobytes(), tick)
    side = round((len(body) / 4) ** 0.5)
    found = numpy.frombuffer(body, numpy.float32) if body and side * side * 4 == len(body) else None
    if found is None or not numpy.isfinite(found).all():
        raise Failed("SAM2's answer was no outline.")
    return found.reshape(side, side)


def _worked(header: dict, payload: bytes, tick) -> bytes:
    """What the process makes of one request, asked after each step whether to go on."""
    global _working

    with _lock:
        _working = True
        try:
            reply, body = _ask(header, payload, STEP_TIMEOUT)
            while not reply.get("made"):
                if reply.get("stopped"):
                    raise Stopped()
                stop = tick is not None and tick(int(reply["done"]), int(reply["steps"]))
                reply, body = _ask({"op": "stop" if stop else "on"}, b"", STEP_TIMEOUT)
        finally:
            _working = False
    return body


def running(uuid: str = "") -> bool:
    found = _process
    return found is not None and found.poll() is None and (not uuid or _hex(uuid) == _hex(_uuid))


def held_bytes(uuid: str) -> int:
    """What the process holds on the card ``uuid``: nothing once it has gone."""
    return _held if running(uuid) else 0


def working(uuid: str = "") -> bool:
    return _working and running(uuid)


def _ask(header: dict, payload: bytes, timeout: float):
    global _held

    from spatial_worker import worker as wire

    with _lock:
        started, answers, answer = _process, _answers, {}
        if started is None or started.poll() is not None:
            raise Failed(f"{label()}'s process has ended.")

        def run():
            try:
                wire.write_frame(started.stdin, header, payload)
                answer["found"] = wire.read_frame(answers)
            except Exception as error:  # noqa: BLE001 - said below
                answer["error"] = error

        thread = threading.Thread(target=run, name="mc-seedvr2-request", daemon=True)
        thread.start()
        thread.join(timeout)
        found = answer.get("found")
        if thread.is_alive() or found is None:
            _end("it stopped answering")
            raise Failed(f"{label()}'s process stopped answering.")
        reply, body = found
        if not reply.get("ok"):
            said = str(reply.get("error") or "")
            if "outofmemory" in said.lower().replace(" ", ""):
                raise Failed("The card ran out of memory.")
            raise Failed(spatial._without_paths(said) or f"{label()} could not do that.")
        if reply.get("held"):
            _held = int(reply["held"])
        return reply, body


def stop(why: str = "it was asked to stop") -> None:
    try:
        with _lock:
            _end(why)
    except Exception:
        logger.debug("Model Chain: %s's process could not be ended cleanly", label(), exc_info=True)


def _end(why: str) -> None:
    global _process, _uuid, _held

    started = _process
    if started is None:
        return
    try:
        # Its input closed is its word to end; it holds nothing worth a longer goodbye.
        started.stdin.close()
        started.wait(timeout=STOP_TIMEOUT)
    except Exception:
        try:
            started.kill()
            started.wait(timeout=STOP_TIMEOUT)
        except Exception:
            logger.warning("Model Chain: %s's process could not be ended", label())
    # Only now: until it has gone, the card is still short of what it held.
    _process, _uuid, _held = None, "", 0
    for stream in (started.stdout, started.stderr):
        try:
            stream.close()
        except Exception:
            pass
    logger.info("Model Chain: %s left the graphics card: %s", label(), why)


def _drain(started) -> None:
    try:
        for line in iter(started.stderr.readline, b""):
            said = line.decode("utf-8", "replace").strip()
            if said.startswith("[seedvr2]"):
                logger.info("Model Chain: %s", spatial._without_paths(said))
    except Exception:
        pass


def _hook() -> None:
    global _hooked

    if not _hooked:
        _hooked = True
        atexit.register(stop, "the WebUI is shutting down")


def _hex(uuid) -> str:
    import mc_broker

    return mc_broker.card_identity(uuid)
