"""SeedVR2's process on a graphics card: started, asked, and ended here.

One at a time, on one NVIDIA card (``seedvr2_worker/worker.py``), through Forge's own Python. Which
card, whose turn it is and when it leaves are :mod:`mc_seedvr2_queue`'s; its ties to this process are
:mod:`mc_spatial_runtime`'s. Nothing logged here names a path or a picture.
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
STARTING = 3 * 1024 ** 3
"""What it is said to hold until it says so itself: its weights and the driver's share."""


class Failed(RuntimeError):
    """The process could not start, did not answer, or could not make the picture."""


class Stopped(Exception):
    """``tick`` asked it to stop."""


_lock = threading.RLock()
_process = None
_answers = None
_uuid = ""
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


def start(uuid: str, transformer: str, autoencoder: str, device: str = "cuda:0") -> None:
    """The process on the card ``uuid``, started unless it is there already."""
    global _process, _answers, _uuid, _held

    with _lock:
        if running(uuid):
            return
        _end("another card was asked for")
        try:
            started = subprocess.Popen(  # noqa: S603 - a command this module built
                _command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=_environment(uuid), cwd=str(_script().parent.parent), bufsize=0, close_fds=True)
            _process, _uuid, _held = started, uuid, STARTING
            # A picture of 50 MB in pieces the size of a pipe's would be joined again at each.
            _answers = io.BufferedReader(started.stdout, 1 << 20)
            spatial._die_with_us(started)
            threading.Thread(target=_drain, args=(started,), name="mc-seedvr2-stderr", daemon=True).start()
            reply, _body = _ask({"op": "start", "transformer": transformer, "autoencoder": autoencoder,
                                 "device": device, "parent_pid": os.getpid()}, b"", START_TIMEOUT)
            if _hex(reply.get("uuid")) and _hex(reply.get("uuid")) != _hex(uuid):
                raise Failed("SeedVR2 came up on another card.")
        except Exception as error:
            _end("it did not start")
            if isinstance(error, Failed):
                raise
            raise Failed(f"SeedVR2 could not be started ({type(error).__name__}).") from error
        _hook()


def picture(given, size, tick=None):
    """``given``'s pixels (height by width by 3) as a picture of ``size`` (width, height).
    ``tick(done, steps)`` is called as it goes; True from it stops (:class:`Stopped`)."""
    global _working

    import numpy

    height, width = given.shape[:2]
    header = {"op": "picture", "width": width, "height": height, "across": int(size[0]), "down": int(size[1])}
    with _lock:
        _working = True
        try:
            reply, body = _ask(header, given.tobytes(), STEP_TIMEOUT)
            while not reply.get("made"):
                if reply.get("stopped"):
                    raise Stopped()
                stop = tick is not None and tick(int(reply["done"]), int(reply["steps"]))
                reply, body = _ask({"op": "stop" if stop else "on"}, b"", STEP_TIMEOUT)
        finally:
            _working = False
    if len(body) != size[0] * size[1] * 3:
        raise Failed("SeedVR2 answered with a picture of the wrong size.")
    return numpy.frombuffer(body, numpy.uint8).reshape(size[1], size[0], 3)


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
            raise Failed("SeedVR2's process has ended.")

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
            raise Failed("SeedVR2's process stopped answering.")
        reply, body = found
        if not reply.get("ok"):
            said = str(reply.get("error") or "")
            if "outofmemory" in said.lower().replace(" ", ""):
                raise Failed("The card ran out of memory.")
            raise Failed(spatial._without_paths(said) or "SeedVR2 could not do that.")
        if reply.get("held"):
            _held = int(reply["held"])
        return reply, body


def stop(why: str = "it was asked to stop") -> None:
    try:
        with _lock:
            _end(why)
    except Exception:
        logger.debug("Model Chain: SeedVR2's process could not be ended cleanly", exc_info=True)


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
            logger.warning("Model Chain: SeedVR2's process could not be ended")
    # Only now: until it has gone, the card is still short of what it held.
    _process, _uuid, _held = None, "", 0
    for stream in (started.stdout, started.stderr):
        try:
            stream.close()
        except Exception:
            pass
    logger.info("Model Chain: SeedVR2 left the graphics card: %s", why)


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
