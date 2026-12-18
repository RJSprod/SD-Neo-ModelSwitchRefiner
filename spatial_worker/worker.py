"""Pose and depth in a process of their own, through OpenVINO on the Arc or the CPU.

Launched by ``mc_spatial_runtime`` on the interpreter ``mc_spatial_runtime``
installed, never by Forge's. It is the only file in this repository that imports
OpenVINO, and the import happens after the handshake's containment, so a parent
that refuses the handshake never pays for it. docs/30-spatial.md, section 10.

The protocol is byte-identical to the other workers' -- a big-endian length, a
JSON header, a big-endian length, a payload -- by agreement rather than by
import, because they run on different interpreters.

Three models, two jobs
----------------------
``pose``: YOLOX-m (Human-Art) finds people, and RTMPose-m (body7, 256x192) reads
COCO's 17 body points of each. ``depth``: Depth Anything V2 Small gives relative
inverse depth for the whole picture, normalized to 0--1 with 1 nearest. Both are
the end-to-end ONNX exports their publishers ship, read by OpenVINO directly.

Their pre- and post-processing is written here, in NumPy, rather than taken from
RTMLib: RTMLib's OpenVINO backend compiles for the CPU whatever it is asked, and
imports ``openvino.runtime``, which OpenVINO 2026 no longer has. What it does is
small and is followed exactly: the detector's 640x640 letterbox padded with 114
on BGR values, RTMPose's affine crop at 1.25 padding with ImageNet's mean and
standard deviation on RGB, SimCC decoded at a split ratio of 2 with each point's
score the lesser of its two maxima.

Where it runs
-------------
The parent says, with each request, where it wants the work: ``GPU`` (the Arc)
or ``CPU``. Each of the two jobs is placed on its own. A job on the Arc for the
first time is run on the CPU as well and the two answers compared -- every joint
within 2 grid units, the depth maps correlated above 0.99 -- and a job that does
not compile on the Arc or does not agree with the CPU stays on the CPU for the
rest of this process, with its reason said once. A picture with nobody in it
proves nothing about the pose model, so that check waits for one with a person.

What it never does
------------------
It has no HTTP client, it is told local model files rather than names, and its
environment has no visible CUDA device. It writes nothing except its replies, its
stderr notes and OpenVINO's compiled-model cache, and its notes carry numbers and
words of its own only: never a path or a picture.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

PROTOCOL_VERSION = 1
MARKER = "--model-chain-spatial-worker"

MAX_HEADER = 1 << 20
MAX_PAYLOAD = 64 * 1024 * 1024
"""A 2048-pixel picture as RGB is 12 MB; a 770 depth array back is under 4 MB."""

MAX_SIDE = 2048
"""The parent sends a picture no larger than this on its long side."""

DEVICES = ("GPU", "CPU")
JOBS = ("pose", "depth")

DET_SIZE = 640
DET_PAD = 114
DET_THRESHOLD = 0.3
MAX_PEOPLE = 20

POSE_W, POSE_H = 192, 256
POSE_PADDING = 1.25
POSE_MEAN = (123.675, 116.28, 103.53)
POSE_STD = (58.395, 57.12, 57.375)
SIMCC_SPLIT = 2.0
FLIP_INDEX = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15)
"""COCO's 17 points with each left and right swapped, for the flip test."""

DEPTH_SIZES = (518, 770)
DEPTH_MULTIPLE = 14
DEPTH_MEAN = (0.485, 0.456, 0.406)
DEPTH_STD = (0.229, 0.224, 0.225)
DEPTH_SHAPES_KEPT = 3
"""Compiled depth models kept per device, one per input shape seen most recently."""

CHECK_JOINTS = 2.0
"""Grid units (0--1000) a joint on the Arc may be from the same joint on the CPU."""
CHECK_SEEN = 0.3
CHECK_DEPTH = 0.99

_LENGTH = struct.Struct(">I")


# --------------------------------------------------------------------------- #
# Framing
# --------------------------------------------------------------------------- #


def _read_exactly(stream, count: int):
    found = b""
    while len(found) < count:
        chunk = stream.read(count - len(found))
        if not chunk:
            return None
        found += chunk
    return found


def read_frame(stream):
    """One frame, or ``None`` at end of input (the parent has gone)."""
    raw_length = _read_exactly(stream, 4)
    if raw_length is None:
        return None
    (size,) = _LENGTH.unpack(raw_length)
    if size > MAX_HEADER:
        raise ValueError("header too large")
    raw = _read_exactly(stream, size)
    if raw is None:
        return None
    header = json.loads(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("header is not an object")
    raw_length = _read_exactly(stream, 4)
    if raw_length is None:
        return None
    (size,) = _LENGTH.unpack(raw_length)
    if size > MAX_PAYLOAD:
        raise ValueError("payload too large")
    payload = b"" if size == 0 else _read_exactly(stream, size)
    if payload is None:
        return None
    return header, payload


def write_frame(stream, header: dict, payload: bytes = b"") -> None:
    raw = json.dumps(header).encode("utf-8")
    stream.write(_LENGTH.pack(len(raw)))
    stream.write(raw)
    stream.write(_LENGTH.pack(len(payload)))
    if payload:
        stream.write(payload)
    stream.flush()


def _note(text: str) -> None:
    """One line to stderr, which the parent drains into the log. Numbers and
    words of this file's own only."""
    try:
        sys.stderr.write(f"[spatial] {text}\n")
        sys.stderr.flush()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Containment
# --------------------------------------------------------------------------- #


def containment(parent_pid: int) -> str:
    """Ask the OS to end this process with its parent, and say what it got.

    The same arrangement as the other workers': ``PR_SET_PDEATHSIG`` on Linux,
    set here because only the child can set it; on Windows the parent's job
    object, which the parent proves, so this only corroborates.
    """
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            import signal

            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
        except Exception as exc:  # noqa: BLE001 - reported, never raised onward
            _note(f"parent-death containment unavailable: {exc.__class__.__name__}")
            return "pipe"
        if parent_pid and os.getppid() != parent_pid:
            _note("parent went away during start-up")
            raise SystemExit(0)
        return "pdeathsig"
    if os.name == "nt":
        return _in_a_job()
    return "pipe"


def _in_a_job() -> str:
    """``job``, ``none`` or ``unknown``."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                            ctypes.POINTER(wintypes.BOOL)]
        kernel32.IsProcessInJob.restype = wintypes.BOOL
        inside = wintypes.BOOL(0)
        if not kernel32.IsProcessInJob(kernel32.GetCurrentProcess(), None,
                                       ctypes.byref(inside)):
            raise OSError(ctypes.get_last_error(), "IsProcessInJob failed")
    except Exception as exc:  # noqa: BLE001 - reported, never raised onward
        _note(f"could not ask whether this process is in a job: {exc.__class__.__name__}")
        return "unknown"
    return "job" if inside.value else "none"


def peak_bytes() -> int:
    """This process's peak resident memory, or 0 when it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]

            counters = _Counters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                          ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
            return 0
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except Exception:
        return 0


# --------------------------------------------------------------------------- #
# Pictures, in NumPy alone. No OpenCV in this interpreter.
# --------------------------------------------------------------------------- #


def picture(payload: bytes, width: int, height: int):
    """The parent's RGB bytes as an ``(h, w, 3)`` uint8 array."""
    import numpy

    width, height = int(width), int(height)
    if not (0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE):
        raise ValueError(f"a picture of {width}x{height} is outside 1-{MAX_SIDE}")
    if len(payload) != width * height * 3:
        raise ValueError("the picture's bytes are not width x height x 3")
    return numpy.frombuffer(payload, dtype=numpy.uint8).reshape(height, width, 3)


def sample(image, xs, ys, fill=None):
    """Bilinear samples of ``image`` at pixel coordinates ``xs``, ``ys`` (pixel
    centres at whole numbers). Outside the picture: ``fill``, or the nearest edge
    when ``fill`` is None. Returns float32 ``(..., channels)``."""
    import numpy

    height, width = image.shape[:2]
    if fill is None:
        xs = numpy.clip(xs, 0, width - 1)
        ys = numpy.clip(ys, 0, height - 1)
    x0 = numpy.floor(xs)
    y0 = numpy.floor(ys)
    fx = (xs - x0).astype(numpy.float32)[..., None]
    fy = (ys - y0).astype(numpy.float32)[..., None]
    x0 = x0.astype(numpy.int64)
    y0 = y0.astype(numpy.int64)

    def take(yy, xx):
        values = image[numpy.clip(yy, 0, height - 1), numpy.clip(xx, 0, width - 1)]
        values = values.astype(numpy.float32)
        if fill is not None:
            outside = (xx < 0) | (xx >= width) | (yy < 0) | (yy >= height)
            values[outside] = fill
        return values

    top = take(y0, x0) * (1 - fx) + take(y0, x0 + 1) * fx
    bottom = take(y0 + 1, x0) * (1 - fx) + take(y0 + 1, x0 + 1) * fx
    return top * (1 - fy) + bottom * fy


def resize(image, width: int, height: int):
    """``image`` at ``width`` x ``height``, bilinear with half-pixel centres, as
    OpenCV's ``INTER_LINEAR`` resizes."""
    import numpy

    source_h, source_w = image.shape[:2]
    xs = (numpy.arange(width, dtype=numpy.float64) + 0.5) * (source_w / width) - 0.5
    ys = (numpy.arange(height, dtype=numpy.float64) + 0.5) * (source_h / height) - 0.5
    grid_x, grid_y = numpy.meshgrid(xs, ys)
    return sample(image, grid_x, grid_y)


def shrink(image, width: int, height: int):
    """Box-average a picture by a whole factor before a resize that halves it or
    more, so a large picture is not aliased on its way to the depth model."""
    import numpy

    factor = int(min(image.shape[1] / max(width, 1), image.shape[0] / max(height, 1)))
    if factor < 2:
        return image
    rows = image.shape[0] // factor * factor
    cols = image.shape[1] // factor * factor
    cut = image[:rows, :cols].astype(numpy.float32)
    return cut.reshape(rows // factor, factor, cols // factor, factor, -1).mean(axis=(1, 3))


# --------------------------------------------------------------------------- #
# The models' own arithmetic
# --------------------------------------------------------------------------- #


def letterbox(rgb):
    """YOLOX's input: the picture as BGR in a 640x640 box at its top left, the rest
    114, and the ratio it was scaled by."""
    import numpy

    height, width = rgb.shape[:2]
    ratio = min(DET_SIZE / height, DET_SIZE / width)
    new_w, new_h = max(1, int(width * ratio)), max(1, int(height * ratio))
    canvas = numpy.full((DET_SIZE, DET_SIZE, 3), DET_PAD, dtype=numpy.float32)
    canvas[:new_h, :new_w] = numpy.round(resize(rgb[..., ::-1], new_w, new_h))
    return canvas.transpose(2, 0, 1)[None], ratio


def detections(outputs: list, ratio: float, width: int, height: int,
               threshold: float = DET_THRESHOLD) -> list:
    """The end-to-end detector's ``dets`` (1, N, 5) -- NMS done inside it -- as
    ``[x1, y1, x2, y2, score]`` in the picture's pixels, best first."""
    import numpy

    dets = next((output for output in outputs if output.ndim == 3 and output.shape[-1] == 5),
                None)
    if dets is None:
        raise ValueError("the detector gave no (1, N, 5) output")
    labels = next((output for output in outputs
                   if output.ndim == 2 and output.shape[-1] == dets.shape[1]), None)
    found = []
    for index, row in enumerate(numpy.asarray(dets[0], dtype=numpy.float64)):
        score = float(row[4])
        if not numpy.isfinite(score) or score <= threshold:
            continue
        if labels is not None and int(labels[0][index]) != 0:
            continue
        x1, y1, x2, y2 = (float(value) / ratio for value in row[:4])
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        found.append([x1, y1, x2, y2, score])
    found.sort(key=lambda item: -item[4])
    return found[:MAX_PEOPLE]


def crop_frame(box, padding: float = POSE_PADDING):
    """RTMPose's crop of a box: its centre, and its size padded and widened or
    heightened to the model's 192:256."""
    x1, y1, x2, y2 = box[:4]
    center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    width, height = (x2 - x1) * padding, (y2 - y1) * padding
    aspect = POSE_W / POSE_H
    if width > height * aspect:
        height = width / aspect
    else:
        width = height * aspect
    return center, (width, height)


def crop(rgb, center, scale, flip: bool = False):
    """The model's input for one person: the affine crop (no rotation) that maps
    ``center`` to the middle of a 192x256 picture and ``scale`` to its size, as
    ``cv2.warpAffine`` with a black border, normalized, NCHW."""
    import numpy

    step = scale[0] / POSE_W
    xs = center[0] + (numpy.arange(POSE_W, dtype=numpy.float64) - POSE_W / 2.0) * step
    ys = center[1] + (numpy.arange(POSE_H, dtype=numpy.float64) - POSE_H / 2.0) * step
    grid_x, grid_y = numpy.meshgrid(xs, ys)
    patch = sample(rgb, grid_x, grid_y, fill=0.0)
    if flip:
        patch = patch[:, ::-1]
    patch = (patch - numpy.array(POSE_MEAN, numpy.float32)) / numpy.array(POSE_STD,
                                                                           numpy.float32)
    return numpy.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=numpy.float32)


def simcc_pair(outputs: list):
    """``simcc_x`` (1, 17, 384) and ``simcc_y`` (1, 17, 512), told apart by length."""
    found = [output for output in outputs if output.ndim == 3]
    by_length = {int(output.shape[-1]): output for output in found}
    x = by_length.get(int(POSE_W * SIMCC_SPLIT))
    y = by_length.get(int(POSE_H * SIMCC_SPLIT))
    if x is None or y is None:
        raise ValueError("the pose model gave no SimCC pair")
    return x, y


def flipped_back(simcc_x, simcc_y):
    """A flipped crop's SimCC as the unflipped crop's: each left and right swapped,
    and the horizontal axis mirrored about the crop's middle. Column ``u`` of the
    flipped crop is column ``W - 1 - u`` of the crop, so bin ``b`` (``u = b / 2``)
    goes to bin ``2W - 2 - b``: the reversed bins moved along by one."""
    import numpy

    index = list(FLIP_INDEX)
    reversed_x = simcc_x[:, index, ::-1]
    back_x = numpy.concatenate([reversed_x[..., 1:], reversed_x[..., -1:]], axis=-1)
    return back_x, simcc_y[:, index, :]


def decode(simcc_x, simcc_y, center, scale) -> list:
    """17 ``[x, y, score]`` in the picture's pixels. A point whose score is not
    above 0 is at -1, -1, as RTMPose leaves it."""
    import numpy

    x = numpy.asarray(simcc_x[0], dtype=numpy.float64)
    y = numpy.asarray(simcc_y[0], dtype=numpy.float64)
    best_x, best_y = x.argmax(axis=1), y.argmax(axis=1)
    score = numpy.minimum(x.max(axis=1), y.max(axis=1))
    points = []
    for joint in range(x.shape[0]):
        if not score[joint] > 0:
            points.append([-1.0, -1.0, 0.0])
            continue
        u = best_x[joint] / SIMCC_SPLIT
        v = best_y[joint] / SIMCC_SPLIT
        points.append([float(u / POSE_W * scale[0] + center[0] - scale[0] / 2.0),
                       float(v / POSE_H * scale[1] + center[1] - scale[1] / 2.0),
                       float(min(1.0, score[joint]))])
    return points


def depth_shape(width: int, height: int, short: int = DEPTH_SIZES[0]) -> tuple:
    """The depth model's input size for a picture, as its processor works it out:
    scaled as little as it can be so the short side is ``short`` (a picture
    smaller than that has its long side made ``short``), each side a multiple of 14."""
    scale_w, scale_h = short / width, short / height
    scale = scale_w if abs(1 - scale_w) < abs(1 - scale_h) else scale_h

    def multiple(value):
        return max(DEPTH_MULTIPLE, int(round(value / DEPTH_MULTIPLE)) * DEPTH_MULTIPLE)

    return multiple(width * scale), multiple(height * scale)


def depth_input(rgb, short: int = DEPTH_SIZES[0]):
    import numpy

    height, width = rgb.shape[:2]
    new_w, new_h = depth_shape(width, height, short)
    scaled = resize(shrink(rgb, new_w, new_h), new_w, new_h) / 255.0
    scaled = (scaled - numpy.array(DEPTH_MEAN, numpy.float32)) / numpy.array(DEPTH_STD,
                                                                              numpy.float32)
    return numpy.ascontiguousarray(scaled.transpose(2, 0, 1)[None], dtype=numpy.float32)


def normalized_depth(raw):
    """The model's relative inverse depth as 0--1, 1 nearest, NaN kept where it was
    not finite."""
    import numpy

    raw = numpy.asarray(raw, dtype=numpy.float32).reshape(raw.shape[-2:])
    finite = numpy.isfinite(raw)
    found = numpy.full(raw.shape, numpy.nan, dtype=numpy.float32)
    if not finite.any():
        return found
    low, high = float(raw[finite].min()), float(raw[finite].max())
    if high - low < 1e-12:
        found[finite] = 0.0
        return found
    found[finite] = (raw[finite] - low) / (high - low)
    return found


def joints_agree(first: list, second: list, width: int, height: int) -> "bool | None":
    """Whether two pose answers agree: the same people, and every joint seen in
    both within ``CHECK_JOINTS`` grid units. None when there is nobody to compare."""
    if len(first) != len(second):
        return False
    if not first:
        return None
    compared = 0
    for one, two in zip(first, second):
        for (x1, y1, s1), (x2, y2, s2) in zip(one["points"], two["points"]):
            if s1 < CHECK_SEEN or s2 < CHECK_SEEN:
                continue
            compared += 1
            if (abs(x1 - x2) * 1000.0 / width > CHECK_JOINTS
                    or abs(y1 - y2) * 1000.0 / height > CHECK_JOINTS):
                return False
    return True if compared else None


def depth_agrees(first, second) -> bool:
    import numpy

    finite = numpy.isfinite(first) & numpy.isfinite(second)
    if first.shape != second.shape or finite.sum() < 16:
        return False
    a, b = first[finite].astype(numpy.float64), second[finite].astype(numpy.float64)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return bool(numpy.allclose(a, b, atol=1e-3))
    return float(numpy.corrcoef(a, b)[0, 1]) > CHECK_DEPTH


# --------------------------------------------------------------------------- #
# The engine. Everything below this line imports OpenVINO.
# --------------------------------------------------------------------------- #


class Engine:
    """Three models, compiled where they are asked for and kept warm."""

    def __init__(self, models: dict, cache_dir: str = ""):
        import numpy
        import openvino

        self.numpy = numpy
        self.core = openvino.Core()
        if cache_dir:
            try:
                self.core.set_property({"CACHE_DIR": cache_dir})
            except Exception as exc:  # noqa: BLE001 - a cache is a courtesy
                _note(f"no compiled-model cache: {exc.__class__.__name__}")
        self.paths = {name: str(models.get(name) or "") for name in ("detector", "pose",
                                                                     "depth")}
        self.compiled = {}
        self.depth_order = []
        self.placed = {job: {"state": "unchecked", "reason": ""} for job in JOBS}
        self.said = set()
        devices = list(self.core.available_devices)
        self.gpu = "GPU" if any(name.startswith("GPU") for name in devices) else ""
        gpu_name = ""
        if self.gpu:
            try:
                gpu_name = str(self.core.get_property("GPU", "FULL_DEVICE_NAME"))
            except Exception:
                gpu_name = ""
        self.versions = {"openvino": str(openvino.__version__).split("-")[0],
                         "numpy": numpy.__version__, "devices": devices,
                         "gpu_name": gpu_name}

    # -- compiling --------------------------------------------------------- #

    def _compile(self, name: str, device: str, shape=None):
        key = (name, device, tuple(shape) if shape else None)
        found = self.compiled.get(key)
        if found is not None:
            return found
        path = self.paths.get(name) or ""
        if not path or not os.path.exists(path):
            raise RuntimeError(f"the {name} model is not installed")
        model = self.core.read_model(path)
        if shape is not None:
            model.reshape({model.inputs[0].get_any_name(): list(shape)})
        elif model.inputs[0].get_partial_shape().is_dynamic:
            fixed = {"detector": [1, 3, DET_SIZE, DET_SIZE],
                     "pose": [1, 3, POSE_H, POSE_W]}.get(name)
            if fixed:
                model.reshape({model.inputs[0].get_any_name(): fixed})
        compiled = self.core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
        self.compiled[key] = compiled
        if name == "depth":
            self.depth_order.append(key)
            kept = [item for item in self.depth_order if item[1] == device]
            while len(kept) > DEPTH_SHAPES_KEPT:
                oldest = kept.pop(0)
                self.depth_order.remove(oldest)
                self.compiled.pop(oldest, None)
        return compiled

    def _run(self, name: str, device: str, tensor, shape=None) -> list:
        compiled = self._compile(name, device, shape)
        answer = compiled({0: tensor})
        return [self.numpy.asarray(answer[port]) for port in compiled.outputs]

    def drop(self, job: str, device: str) -> None:
        """Let go of one job's compiled models on one device (the Arc's are system
        RAM: a job moved to the CPU should not keep holding them)."""
        names = ("detector", "pose") if job == "pose" else ("depth",)
        for key in [key for key in self.compiled if key[0] in names and key[1] == device]:
            self.compiled.pop(key, None)
            if key in self.depth_order:
                self.depth_order.remove(key)

    # -- the two jobs ------------------------------------------------------ #

    def pose(self, rgb, device: str, settings: dict) -> list:
        height, width = rgb.shape[:2]
        threshold = float(settings.get("threshold") or DET_THRESHOLD)
        padding = float(settings.get("padding") or POSE_PADDING)
        flip = bool(settings.get("flip"))
        tensor, ratio = letterbox(rgb)
        boxes = detections(self._run("detector", device, tensor), ratio, width, height,
                           threshold)
        people = []
        for box in boxes:
            center, scale = crop_frame(box, padding)
            simcc_x, simcc_y = simcc_pair(self._run("pose", device,
                                                    crop(rgb, center, scale)))
            if flip:
                back_x, back_y = flipped_back(*simcc_pair(self._run(
                    "pose", device, crop(rgb, center, scale, flip=True))))
                simcc_x = (simcc_x + back_x) / 2.0
                simcc_y = (simcc_y + back_y) / 2.0
            people.append({"box": [round(value, 2) for value in box[:4]],
                           "score": round(box[4], 4),
                           "points": [[round(x, 2), round(y, 2), round(s, 4)]
                                      for x, y, s in decode(simcc_x, simcc_y, center, scale)]})
        return people

    def depth(self, rgb, device: str, settings: dict):
        short = int(settings.get("input") or DEPTH_SIZES[0])
        if short not in DEPTH_SIZES:
            raise ValueError(f"depth input {short} is not one of {DEPTH_SIZES}")
        tensor = depth_input(rgb, short)
        outputs = self._run("depth", device, tensor, shape=tensor.shape)
        return normalized_depth(outputs[0])

    # -- placement --------------------------------------------------------- #

    def place(self, job: str, wanted: str) -> str:
        """The device this job runs on now, given what the parent wants."""
        state = self.placed[job]
        if wanted != "GPU":
            if self.gpu:
                self.drop(job, "GPU")
            return "CPU"
        if not self.gpu:
            self._say(job, "no Intel GPU was found by OpenVINO")
            return "CPU"
        if state["state"] == "refused":
            self._say(job, state["reason"])
            return "CPU"
        return "GPU"

    def _say(self, job: str, reason: str) -> None:
        if (job, reason) not in self.said:
            self.said.add((job, reason))
            _note(f"{job} runs on the CPU: {reason}")

    def _refuse(self, job: str, reason: str) -> None:
        self.placed[job] = {"state": "refused", "reason": reason}
        self.drop(job, "GPU")
        self._say(job, reason)

    def run(self, job: str, rgb, wanted: str, settings: dict):
        """One job where the parent wants it, checked against the CPU the first
        time it runs on the Arc. Returns the answer, the device and a note."""
        device = self.place(job, wanted)
        work = self.pose if job == "pose" else self.depth
        if device == "CPU":
            return work(rgb, "CPU", settings), "CPU", ""
        try:
            on_gpu = work(rgb, "GPU", settings)
        except Exception as exc:  # noqa: BLE001 - the CPU is the answer then
            self._refuse(job, f"it did not run on the Arc ({exc.__class__.__name__})")
            return work(rgb, "CPU", settings), "CPU", self.placed[job]["reason"]
        if self.placed[job]["state"] == "passed":
            return on_gpu, "GPU", ""
        on_cpu = work(rgb, "CPU", settings)
        height, width = rgb.shape[:2]
        agreed = (joints_agree(on_gpu, on_cpu, width, height) if job == "pose"
                  else depth_agrees(on_gpu, on_cpu))
        if agreed is False:
            self._refuse(job, "its answer on the Arc did not match the CPU's")
            return on_cpu, "CPU", self.placed[job]["reason"]
        if agreed:
            self.placed[job] = {"state": "passed", "reason": ""}
            self.drop(job, "CPU")
            _note(f"{job} runs on the Arc; it matched the CPU")
        return on_gpu, "GPU", ""


# --------------------------------------------------------------------------- #
# Self-test and the request loop
# --------------------------------------------------------------------------- #


def selftest() -> int:
    """Prove this interpreter imports OpenVINO and NumPy and compiles on the CPU
    (and the Arc, when there is one), with a model built here: no weights needed.
    One JSON line, which the installer reads."""
    report = {"ok": False}
    try:
        started = time.monotonic()
        import numpy
        import openvino
        import openvino.opset13 as ops

        core = openvino.Core()
        report.update(openvino=str(openvino.__version__).split("-")[0],
                      numpy=numpy.__version__, devices=list(core.available_devices))
        parameter = ops.parameter([1, 3, 8, 8], numpy.float32, name="x")
        model = openvino.Model([ops.relu(parameter)], [parameter], "selftest")
        for device in ("CPU", "GPU"):
            if device == "GPU" and not any(name.startswith("GPU")
                                           for name in report["devices"]):
                continue
            try:
                compiled = core.compile_model(model, device)
                out = compiled({0: numpy.full((1, 3, 8, 8), -1.0, numpy.float32)})
                value = float(numpy.asarray(out[compiled.outputs[0]]).max())
                report[device.lower()] = "ok" if value == 0.0 else "wrong answer"
            except Exception as exc:  # noqa: BLE001 - reported, the CPU decides
                report[device.lower()] = exc.__class__.__name__
        if report.get("cpu") != "ok":
            raise RuntimeError("OpenVINO did not run a model on the CPU")
        report["elapsed_ms"] = int((time.monotonic() - started) * 1000)
        report["ok"] = True
    except Exception as exc:  # noqa: BLE001 - the report is the point
        report["error"] = f"{exc.__class__.__name__}: {exc}"
    print(json.dumps(report))
    return 0 if report.get("ok") else 1


def serve(parent_pid: int) -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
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
        request = header.get("id")
        operation = str(header.get("op") or "")
        try:
            if operation == "start":
                death = containment(int(header.get("parent_pid") or parent_pid or 0))
                engine = Engine(header.get("models") or {}, str(header.get("cache") or ""))
                write_frame(stdout, {"id": request, "ok": True, "op": "ready",
                                     "protocol_version": PROTOCOL_VERSION,
                                     "backend": "openvino", "parent_death": death,
                                     "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                     **engine.versions})
            elif operation in JOBS:
                if engine is None:
                    raise RuntimeError("the engine is not started")
                rgb = picture(payload, header.get("width"), header.get("height"))
                wanted = str(header.get("device") or "CPU").upper()
                if wanted not in DEVICES:
                    raise ValueError(f"unknown device {wanted!r}")
                started = time.monotonic()
                answer, device, note = engine.run(operation, rgb, wanted,
                                                  dict(header.get("settings") or {}))
                reply = {"id": request, "ok": True, "op": operation, "device": device,
                         "note": note, "peak_bytes": peak_bytes(),
                         "elapsed_ms": int((time.monotonic() - started) * 1000)}
                if operation == "pose":
                    write_frame(stdout, dict(reply, people=answer))
                else:
                    write_frame(stdout, dict(reply, shape=list(answer.shape),
                                             dtype="float32"),
                                answer.astype("<f4").tobytes())
            elif operation == "stop":
                write_frame(stdout, {"id": request, "ok": True, "op": "stopping",
                                     "peak_bytes": peak_bytes()})
                return 0
            else:
                raise ValueError(f"unknown operation {operation!r}")
        except Exception as exc:  # noqa: BLE001 - reported, never fatal
            _note(f"{operation or 'request'} failed: {exc.__class__.__name__}")
            try:
                write_frame(stdout, {"id": request, "ok": False,
                                     "error": f"{exc.__class__.__name__}: {exc}"})
            except Exception:
                return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(MARKER, action="store_true", dest="marker")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--parent-pid", type=int, default=0)
    found, _rest = parser.parse_known_args(argv)
    if found.selftest:
        return selftest()
    return serve(found.parent_pid)


if __name__ == "__main__":
    raise SystemExit(main())
