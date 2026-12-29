"""WinkyUpscaler 2 on one graphics card, a tile at a time, in a process of its own.

Launched by ``mc_winky_runtime``: on Forge's Python for an NVIDIA card, which is the only one
it is let see (``CUDA_VISIBLE_DEVICES``), so any card can be used whichever Forge draws on; on
Enhanced deep vision's Python for the Intel Arc, through OpenVINO. What it held on the card goes
with the process, which nothing done inside Forge's own could promise.

The frames, the tie to the parent's life and the choice of the Arc are ``spatial_worker``'s. It is
sent a tile's RGB bytes and answers with the same tile four times as large. It writes nothing but
its answers, its notes and OpenVINO's compiled model, and no note names a path or a picture.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from spatial_worker.worker import containment, pick_gpu, read_frame, write_frame  # noqa: E402

PROTOCOL_VERSION = 1
MARKER = "--model-chain-winky-worker"
TIMES = 4
BLOCKS = 20
SIDE = 448
"""The Arc's one tile size, so it compiles the model once: a smaller tile is carried out to it."""


def _note(text: str) -> None:
    try:
        sys.stderr.write(f"[upscale] {text}\n")
        sys.stderr.flush()
    except Exception:
        pass


class Cuda:
    """The author's own network at half precision, on the one card this process can see."""

    def __init__(self, weights: str, cache: str):
        import torch

        import mc_moss_ref_upscale as winky

        if not torch.cuda.is_available():
            raise RuntimeError("this Python's PyTorch sees no NVIDIA card")
        self.torch = torch
        self.net = winky.network(weights).half().to("cuda:0")
        about = torch.cuda.get_device_properties(0)
        self.name, self.uuid = str(about.name), str(getattr(about, "uuid", "") or "")

    def tile(self, rgb):
        torch = self.torch
        with torch.inference_mode():
            given = torch.from_numpy(rgb.copy()).to("cuda:0").permute(2, 0, 1)[None].half() / 255.0
            made = self.net(given)[0].clamp(0, 1)
            if not bool(torch.isfinite(made).all()):
                raise ArithmeticError("the card's answer is not a picture")
            return (made * 255).round().byte().permute(1, 2, 0).cpu().numpy()

    def rest(self) -> None:
        self.torch.cuda.empty_cache()

    def held(self) -> int:
        return int(self.torch.cuda.max_memory_reserved())


def tensors(path: str) -> dict:
    """A safetensors file of float32 as NumPy arrays: OpenVINO's Python has no safetensors."""
    import numpy

    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
        body = handle.read()
    header.pop("__metadata__", None)
    found = {}
    for name, about in header.items():
        if about["dtype"] != "F32":
            raise ValueError("the weights are not float32")
        first, last = about["data_offsets"]
        found[name] = numpy.frombuffer(body[first:last], dtype="<f4").reshape(about["shape"])
    return found


def bilinear(times: int = TIMES):
    """A 3x3 convolution that, its depth then spread to space, enlarges bilinearly."""
    import numpy

    line = numpy.zeros((times, 3), numpy.float32)
    for index in range(times):
        at = (index + 0.5) / times - 0.5
        line[index] = (max(-at, 0.0), 1.0 - abs(at), max(at, 0.0))
    made = numpy.zeros((3 * times * times, 3, 3, 3), numpy.float32)
    for colour in range(3):
        for down in range(times):
            for across in range(times):
                made[colour * times * times + down * times + across, colour] = numpy.outer(line[down], line[across])
    return made


def inside(height: int, width: int, side: int = SIDE):
    """Where a tile carried out to ``side`` is the picture's. The author's network carries an odd
    side out by one itself, so that much counts as inside."""
    import numpy

    made = numpy.zeros((1, 1, side, side), numpy.float32)
    made[..., :height + height % 2, :width + width % 2] = 1.0
    return made


def graph(held: dict, side: int = SIDE):
    """The Detailed network (``vendor/winky_upscaler/winkynet.py``, fused) as an OpenVINO model.

    ``inside`` is 1 where the tile is the picture's and 0 where it was carried out to ``side``.
    The author's network pads with zeros at a tile's own edge, so what lies outside is made zero
    before every step that looks round itself, and the answer is his to that edge."""
    import numpy
    import openvino
    import openvino.opset13 as ops

    whole = ops.parameter([1, 1, side, side], numpy.float32, name="inside")

    def conv(x, name, stride=1, pad=0, weights=None, inside=whole):
        if pad:
            x = ops.multiply(x, inside)
        kernel = held[name + ".weight"] if weights is None else weights
        x = ops.convolution(x, kernel, [stride, stride], [pad, pad], [pad, pad], [1, 1])
        return x if weights is not None else ops.add(x, held[name + ".bias"].reshape(1, -1, 1, 1))

    def each(x, name, pad, inside):  # one kernel a channel
        x = ops.multiply(x, inside)
        kernel = held[name + ".weight"]
        x = ops.group_convolution(x, kernel.reshape(kernel.shape[0], 1, *kernel.shape[1:]), [1, 1],
                                  [pad, pad], [pad, pad], [1, 1])
        return ops.add(x, held[name + ".bias"].reshape(1, -1, 1, 1))

    def spread(x, times):
        return ops.depth_to_space(x, "depth_first", times)

    def detail(x, name):
        return ops.add(x, conv(ops.relu(conv(x, name + ".a.fused", pad=1)), name + ".b.fused", pad=1))

    given = ops.parameter([1, 3, side, side], numpy.float32, name="x")
    half = ops.strided_slice(whole, [0, 0, 0, 0], [1, 1, side, side], [1, 1, 2, 2], [0] * 4, [0] * 4)
    twice = spread(ops.concat([whole] * 4, 1), 2)
    f = detail(conv(ops.subtract(given, numpy.float32(0.45)), "head", pad=1), "pre.0")
    start = t = conv(f, "to_half", stride=2)
    for index in range(BLOCKS):
        name = f"trunk.{index}"
        d = each(t, name + ".dw", 3, half)
        t = ops.add(t, conv(ops.multiply(conv(d, name + ".value"), ops.sigmoid(conv(d, name + ".gate"))),
                            name + ".down"))
        t = ops.add(t, conv(ops.relu(conv(t, name + ".local.fused", pad=1, inside=half)), name + ".mix"))
    f = ops.add(f, spread(conv(ops.add(t, start), "to_full.0"), 2))
    fourfold = spread(ops.concat([twice] * 4, 1), 2)
    f = detail(detail(f, "post.0"), "post.1")
    f = ops.relu(spread(conv(f, "up.0", pad=1), 2))
    f = conv(ops.relu(spread(conv(f, "up.3", pad=1, inside=twice), 2)), "tail", pad=1, inside=fourfold)
    edge = ops.pad(given, [0, 0, 1, 1], [0, 0, 1, 1], "edge")
    made = ops.clamp(ops.add(f, spread(conv(edge, "", weights=bilinear()), TIMES)), 0.0, 1.0)
    return openvino.Model([made], [given, whole], "winky")


class Arc:
    """The same network through OpenVINO, on the Intel GPU -- or, for a check, its CPU."""

    def __init__(self, weights: str, cache: str, device: str = ""):
        import numpy
        import openvino

        self.numpy = numpy
        core = openvino.Core()
        if cache:
            core.set_property({"CACHE_DIR": cache})
        found, self.name = pick_gpu(core)
        if not device and (not found or "intel" not in self.name.lower()):
            raise RuntimeError("OpenVINO finds no Intel GPU")
        self.uuid = ""
        self.model = core.compile_model(graph(tensors(weights)), device or found,
                                        {"PERFORMANCE_HINT": "LATENCY"})

    def tile(self, rgb):
        numpy = self.numpy
        height, width = rgb.shape[:2]
        whole = numpy.pad(rgb, ((0, SIDE - height), (0, SIDE - width), (0, 0)), mode="edge")
        made = self.model({0: whole.transpose(2, 0, 1)[None].astype(numpy.float32) / 255.0,
                           1: inside(height, width)})[0][0]
        made = made[:, :height * TIMES, :width * TIMES]
        if not numpy.isfinite(made).all():
            raise ArithmeticError("the Arc's answer is not a picture")
        return numpy.rint(made * 255.0).astype(numpy.uint8).transpose(1, 2, 0)

    def rest(self) -> None:
        pass

    def held(self) -> int:
        return 0


BACKENDS = {"cuda": Cuda, "arc": Arc}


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
                engine = BACKENDS[str(header.get("backend"))](str(header.get("weights") or ""),
                                                              str(header.get("cache") or ""))
                write_frame(stdout, {"ok": True, "protocol_version": PROTOCOL_VERSION, "parent_death": death,
                                     "name": engine.name, "uuid": engine.uuid})
            elif operation == "tile":
                rgb = numpy.frombuffer(payload, numpy.uint8).reshape(int(header["height"]), int(header["width"]), 3)
                write_frame(stdout, {"ok": True}, engine.tile(rgb).tobytes())
            elif operation == "rest":
                engine.rest()
                write_frame(stdout, {"ok": True, "held": engine.held()})
            elif operation == "stop":
                write_frame(stdout, {"ok": True})
                return 0
            else:
                raise ValueError("unknown operation")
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
