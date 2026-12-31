"""SeedVR2 or SAM2 on one NVIDIA card, a picture at a time, in a process of its own.

Launched by ``mc_seedvr2_runtime`` on Forge's Python, which it is let see one card of
(``CUDA_VISIBLE_DEVICES``), so any card can be used whichever Forge draws on. What it held on the
card goes with the process, which nothing done inside Forge's own could promise.

The frames and the tie to the parent's life are ``spatial_worker``'s. It is sent a picture's RGB
bytes and the size to make it, or the boxes to outline in it. While it works it says how far it is
after every step and waits to be told to go on, so a picture can be stopped between two steps with
the network still loaded. It writes nothing but its answers and its notes, and no note names a path
or a picture.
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

PROTOCOL_VERSION = 2
MARKER = "--model-chain-seedvr2-worker"
CODE = os.path.join(ROOT, "vendor", "seedvr2")
OUTLINES = os.path.join(ROOT, "vendor", "sam2")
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


def network(folder: str = CODE):
    """``vendor/seedvr2/still.py``, or another folder's, as a module."""
    spec = importlib.util.spec_from_file_location(f"mc_{os.path.basename(folder)}_still",
                                                  os.path.join(folder, "still.py"))
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    return code


class Card:
    """The one card this process can see. ``device`` is another only for a check."""

    def __init__(self, device: str = "cuda:0"):
        import torch

        self.torch, self.device = torch, device
        self.name, self.uuid = "", ""
        self.kind = torch.bfloat16
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("this Python's PyTorch sees no NVIDIA card")
            about = torch.cuda.get_device_properties(0)
            self.name, self.uuid = str(about.name), str(getattr(about, "uuid", "") or "")
            if not torch.cuda.is_bf16_supported():
                self.kind = torch.float16

    def emptied(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def held(self) -> int:
        if not self.device.startswith("cuda"):
            return 0
        return int(self.torch.cuda.memory_reserved()) + CONTEXT


class Upscaler(Card):
    """SeedVR2."""

    def __init__(self, transformer: str, autoencoder: str, device: str = "cuda:0"):
        super().__init__(device)
        self.code = network()
        self.still = self.code.Still(transformer, autoencoder, os.path.join(CODE, "pos_emb.pt"), device, self.kind)

    def work(self, header: dict, rgb, told) -> bytes:
        across, down = int(header["across"]), int(header["down"])
        steps, done = self.code.steps(across, down), 0

        def step():
            nonlocal done
            done += 1
            told(done, steps)

        try:
            return self.still(self.torch.from_numpy(rgb.copy()), across, down, step).numpy().tobytes()
        finally:
            self.emptied()


class Outliner(Card):
    """SAM2, in full precision: it is small, and in half the edges move."""

    def __init__(self, weights: str, device: str = "cuda:0"):
        super().__init__(device)
        from safetensors import safe_open

        self.code = network(OUTLINES)
        with safe_open(weights, framework="pt", device="cpu") as held:
            self.weights = {name: held.get_tensor(name).to(device, self.torch.float32)
                            for name in held.keys() if self.code.needed(name)}

    def work(self, header: dict, rgb, told) -> bytes:
        try:
            found = self.code.outlines(self.weights, self.torch.from_numpy(rgb.copy()),
                                       self.torch.tensor(header["boxes"], dtype=self.torch.float32), told)
            return found.amax(dim=0).float().cpu().numpy().tobytes()
        finally:
            self.emptied()


ENGINES = {"seedvr2": Upscaler, "sam2": Outliner}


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
                engine = ENGINES[header["network"]](*header["files"], device=str(header.get("device") or "cuda:0"))
                write_frame(stdout, {"ok": True, "protocol_version": PROTOCOL_VERSION, "parent_death": death,
                                     "name": engine.name, "uuid": engine.uuid, "held": engine.held()})
            elif operation in ("picture", "outline"):
                rgb = numpy.frombuffer(payload, numpy.uint8).reshape(int(header["height"]), int(header["width"]), 3)

                def told(done, steps):
                    write_frame(stdout, {"ok": True, "done": done, "steps": steps, "held": engine.held()})
                    answer = read_frame(stdin)
                    if answer is None:
                        raise SystemExit(0)
                    if answer[0].get("op") != "on":
                        raise Stopped()

                made = engine.work(header, rgb, told)
                write_frame(stdout, {"ok": True, "made": True, "held": engine.held()}, made)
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
