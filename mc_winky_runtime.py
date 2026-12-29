"""WinkyUpscaler 2's worker on a graphics card: started, asked, and ended here.

One worker at a time, on one card (``winky_worker/worker.py``): an NVIDIA card through Forge's
own Python, the Intel Arc through the OpenVINO that Enhanced deep vision installs. It is kept
:data:`KEEP_SECONDS` after its last picture, so several in a row start it once, and then ended,
which gives back everything it held.

Which card, and whose turn it is, are :mod:`mc_winky_queue`'s. Its ties to this process are
:mod:`mc_spatial_runtime`'s. Nothing logged here names a path or a picture.
"""

from __future__ import annotations

import atexit
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import mc_spatial_runtime as spatial

logger = logging.getLogger("model_chain")

START_TIMEOUT = 180.0
"""PyTorch or OpenVINO from a cold file cache, and the Arc's first compile."""
TILE_TIMEOUT = 60.0
KEEP_SECONDS = 30.0
MOST_HELD = 1536 * 1024 * 1024
STOP_TIMEOUT = 5.0


class Failed(RuntimeError):
    """The worker could not start or did not answer. ``short``: the card had no memory left."""

    def __init__(self, words: str, short: bool = False):
        super().__init__(words)
        self.short = short


_lock = threading.RLock()
_process = None
_key = ""
_name = ""
_held = (-1, 0)
"""The physical card the worker is on, and what it holds there."""
_timer = None
_hooked = False


def arc_ready() -> bool:
    """Whether Enhanced deep vision's OpenVINO, which the Arc needs, is installed."""
    return spatial.ready()


def _script() -> Path:
    return Path(__file__).resolve().parent / "winky_worker" / "worker.py"


def _command(kind: str) -> list:
    from winky_worker.worker import MARKER

    ours = [str(_script()), MARKER, "--parent-pid", str(os.getpid())]
    if kind == "arc":
        return [str(spatial.interpreter_in(spatial.environment_root())), "-I", *ours]
    return [sys.executable, *ours]


def _environment(kind: str, uuid: str) -> dict:
    if kind == "arc":
        return spatial._environment()
    environ = dict(os.environ)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        environ.pop(name, None)
    # Its packages are found as Forge's are, a user's own folder of them included.
    environ.update(CUDA_VISIBLE_DEVICES=uuid, PYTHONIOENCODING="utf-8")
    return environ


def start(key: str, kind: str, weights: str, uuid: str = "") -> str:
    """The worker on the card ``key``, started unless it is there already; the card's own name."""
    global _process, _key, _name

    with _lock:
        _cancel_timer()
        if _process is not None and _process.poll() is None and _key == key:
            return _name
        _end("another card was asked for")
        started = None
        try:
            started = subprocess.Popen(  # noqa: S603 - a command this module built
                _command(kind), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=_environment(kind, uuid), cwd=str(_script().parent.parent), bufsize=0, close_fds=True)
            _process, _key = started, key
            spatial._die_with_us(started)
            threading.Thread(target=_drain, args=(started,), name="mc-upscale-stderr", daemon=True).start()
            cache = ""
            if kind == "arc":
                spatial.cache_root().mkdir(parents=True, exist_ok=True)
                cache = str(spatial.cache_root())
            reply, _body = _ask({"op": "start", "backend": kind, "weights": weights, "cache": cache,
                                 "parent_pid": os.getpid()}, b"", START_TIMEOUT)
            if uuid and _hex(reply.get("uuid")) and _hex(reply.get("uuid")) != _hex(uuid):
                raise Failed("The upscaler came up on another card.")
        except Exception as error:
            _end("it did not start")
            if isinstance(error, Failed):
                raise
            raise Failed(f"The upscaler could not be started ({type(error).__name__}).") from error
        _hook()
        _name = str(reply.get("name") or "")
        return _name


def tile(part):
    """A tile's pixels (height by width by 3) four times as large."""
    import numpy

    height, width = part.shape[:2]
    _reply, body = _ask({"op": "tile", "width": width, "height": height}, part.tobytes(), TILE_TIMEOUT)
    if len(body) != height * width * 3 * 16:
        raise Failed("The upscaler answered with a tile of the wrong size.")
    return numpy.frombuffer(body, numpy.uint8).reshape(height * 4, width * 4, 3)


def rest(card: int = -1, taken: int = 0, keep: bool = True) -> None:
    """After a picture: what is cached on the card let go, and the worker kept a while, or
    ended now. ``taken`` is what the physical card ``card`` has less of since it started."""
    global _held, _timer

    with _lock:
        if _process is None:
            return
        if not keep:
            _end("a picture is waiting for the card")
            return
        try:
            reply, _body = _ask({"op": "rest"}, b"", TILE_TIMEOUT)
        except Failed:
            return
        _held = (int(card), min(max(int(taken), int(reply.get("held") or 0)), MOST_HELD))
        _cancel_timer()
        _timer = threading.Timer(KEEP_SECONDS, _idle)
        _timer.daemon = True
        _timer.start()


def held_bytes(card) -> int:
    """What the worker holds on the physical card ``card``, for whoever reads that card's free
    memory as somebody else's doing (``mc_wangp``)."""
    on, size = _held
    return size if _process is not None and on >= 0 and on == card else 0


def running(key: str = "") -> bool:
    found = _process
    return found is not None and found.poll() is None and (not key or key == _key)


def _ask(header: dict, payload: bytes, timeout: float):
    from spatial_worker import worker as wire

    with _lock:
        started, answer = _process, {}
        if started is None or started.poll() is not None:
            raise Failed("The upscaler's process has ended.")

        def run():
            try:
                wire.write_frame(started.stdin, header, payload)
                answer["found"] = wire.read_frame(started.stdout)
            except Exception as error:  # noqa: BLE001 - said below
                answer["error"] = error

        thread = threading.Thread(target=run, name="mc-upscale-request", daemon=True)
        thread.start()
        thread.join(timeout)
        found = answer.get("found")
        if thread.is_alive() or found is None:
            _end("it stopped answering")
            raise Failed("The upscaler's process stopped answering.")
        reply, body = found
        if not reply.get("ok"):
            said = str(reply.get("error") or "")
            raise Failed(spatial._without_paths(said) or "The upscaler's process could not do that.",
                         short="outofmemory" in said.lower().replace(" ", ""))
        return reply, body


def stop(why: str = "it was asked to stop") -> None:
    try:
        with _lock:
            _end(why)
    except Exception:
        logger.debug("Model Chain: the upscaler's process could not be ended cleanly", exc_info=True)


def _idle() -> None:
    with _lock:
        # One that was called off as it rang is not this worker's any more.
        if threading.current_thread() is _timer:
            _end("nothing more to upscale")


def _end(why: str) -> None:
    global _process, _key, _name, _held

    _cancel_timer()
    started, _process, _key, _name, _held = _process, None, "", "", (-1, 0)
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
            logger.warning("Model Chain: the upscaler's process could not be ended")
    for stream in (started.stdout, started.stderr):
        try:
            stream.close()
        except Exception:
            pass
    logger.info("Model Chain: WinkyUpscaler 2 left the graphics card: %s", why)


def _cancel_timer() -> None:
    global _timer

    if _timer is not None:
        _timer.cancel()
    _timer = None


def _drain(started) -> None:
    try:
        for line in iter(started.stderr.readline, b""):
            said = line.decode("utf-8", "replace").strip()
            if said.startswith("[upscale]"):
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
