"""SeedVR2 on one NVIDIA card, a picture at a time, in a process of its own.

Launched by ``mc_seedvr2_runtime`` on Forge's Python, which it is let see one card of
(``CUDA_VISIBLE_DEVICES``), so any card can be used whichever Forge draws on. What it held on the
card goes with the process, which nothing done inside Forge's own could promise.

The frames and the tie to the parent's life are ``spatial_worker``'s. It is sent a picture's RGB
bytes and the size to make it. While it works it says how far it is after every step and waits to be
told to go on, so a picture can be stopped between two steps with the network still loaded. It
writes nothing but its answers and its notes, and no note names a path or a picture.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from spatial_worker.worker import containment, read_frame, write_frame  # noqa: E402

PROTOCOL_VERSION = 1
MARKER = "--model-chain-seedvr2-worker"
CODE = os.path.join(ROOT, "vendor", "seedvr2")
CONTEXT = 512 * 1024 * 1024
"""The driver's own share of a process on a card, which PyTorch does not count."""


class Stopped(Exception):
    """The parent said to leave this picture."""


def _note(text: str) -> None:
    try:
        sys.stderr.write(f"[seedvr2] {text}\n")
        sys.stderr.flush()
    except Exception:
        pass


def network():
    """``vendor/seedvr2/still.py`` as a module."""
    spec = importlib.util.spec_from_file_location("mc_seedvr2_still", os.path.join(CODE, "still.py"))
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    return code


class Engine:
    """The network on the one card this process can see. ``device`` is another only for a check."""

    def __init__(self, transformer: str, autoencoder: str, device: str = "cuda:0"):
        import torch

        self.torch, self.device = torch, device
        self.name, self.uuid = "", ""
        kind = torch.bfloat16
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("this Python's PyTorch sees no NVIDIA card")
            about = torch.cuda.get_device_properties(0)
            self.name, self.uuid = str(about.name), str(getattr(about, "uuid", "") or "")
            if not torch.cuda.is_bf16_supported():
                kind = torch.float16
        self.code = network()
        self.still = self.code.Still(transformer, autoencoder, os.path.join(CODE, "pos_emb.pt"), device, kind)

    def picture(self, rgb, width: int, height: int, told):
        torch = self.torch
        try:
            return self.still(torch.from_numpy(rgb.copy()), width, height, told).numpy()
        finally:
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()

    def held(self) -> int:
        if not self.device.startswith("cuda"):
            return 0
        return int(self.torch.cuda.memory_reserved()) + CONTEXT


def serve(parent_pid: int) -> int:
    import numpy

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    engine = None
    while True:
        try:
            frame = read_frame(stdin)
        except Exception as exc:  # noqa: BLE001 - a bad frame ends the session
            _note(f"unreadable request: {exc.__class__.__name__}")
            return 1
        if frame is None:
            return 0
        header, payload = frame
        operation = str(header.get("op") or "")
        try:
            if operation == "start":
                death = containment(int(header.get("parent_pid") or parent_pid or 0))
                engine = Engine(str(header["transformer"]), str(header["autoencoder"]),
                                str(header.get("device") or "cuda:0"))
                write_frame(stdout, {"ok": True, "protocol_version": PROTOCOL_VERSION, "parent_death": death,
                                     "name": engine.name, "uuid": engine.uuid, "held": engine.held()})
            elif operation == "picture":
                rgb = numpy.frombuffer(payload, numpy.uint8).reshape(int(header["height"]), int(header["width"]), 3)
                across, down = int(header["across"]), int(header["down"])
                steps, done = engine.code.steps(across, down), 0

                def told():
                    nonlocal done
                    done += 1
                    write_frame(stdout, {"ok": True, "done": done, "steps": steps, "held": engine.held()})
                    answer = read_frame(stdin)
                    if answer is None:
                        raise SystemExit(0)
                    if answer[0].get("op") != "on":
                        raise Stopped()

                made = engine.picture(rgb, across, down, told)
                write_frame(stdout, {"ok": True, "made": True, "held": engine.held()}, made.tobytes())
            else:
                raise ValueError("unknown operation")
        except Stopped:
            write_frame(stdout, {"ok": True, "stopped": True, "held": engine.held()})
        except Exception as exc:  # noqa: BLE001 - reported, and the parent decides
            _note(f"{operation or 'request'} failed: {exc.__class__.__name__}")
            try:
                write_frame(stdout, {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"})
            except Exception:
                return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(MARKER, action="store_true", dest="marker")
    parser.add_argument("--parent-pid", type=int, default=0)
    found, _rest = parser.parse_known_args(argv)
    return serve(found.parent_pid)


if __name__ == "__main__":
    raise SystemExit(main())
