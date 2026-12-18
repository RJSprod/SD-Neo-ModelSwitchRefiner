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
within 4 grid units, the depth maps correlated above 0.99 -- and a job that does
not compile on the Arc or does not agree with the CPU stays on the CPU for the
rest of this process, with its reason said once. A picture with nobody in it
proves nothing about the pose model, so that check waits for one with a person.
The pose models are compiled for the Arc at full precision (``f32``): the Arc's
default of half precision moved joints past the check on the user's machine.

What the check found is kept (``arc-checks.json`` in the compiled-model cache), by
the job's model files, the GPU's name, OpenVINO's version and this check's own
version: a job that did not match goes to the CPU at once in the next process, and
one that matched is not checked again (2026-12-18).

The Arc compiles while the CPU answers (2026-12-18). Compiling a model for the Arc
takes 30 to 50 seconds the first time on the user's machine, which every first
``@deepvision`` waited for. Now a job wanted on the Arc whose models are not
compiled there yet is answered by the CPU -- a second or so -- while one thread
compiles them for the Arc, one model at a time; the next request finds them ready.
OpenVINO's cache keeps each compiled model on disk, so the next session's compile
is a read.

Depth at fixed sizes (2026-12-18). Depth Anything takes any size that is a multiple
of 14, and its processor sized each picture by its own proportions: every new shape
of picture was a model of its own to compile for the Arc. Now a picture is fitted
into the nearest of nine shapes -- square, 4:3, 3:2, 16:9 and 21:9, upright and on
its side -- its edges carried out to fill the rest, and the answer cut back to the
picture: nine compiles, each once.

Which GPU is the Arc: OpenVINO may list several (``GPU.0`` to ``GPU.4`` on the
user's machine). The one whose name says Intel, and Arc before any other, is taken
by its own name, and that name is said in the handshake.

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
import math
import os
import queue
import struct
import sys
import threading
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

DEPTH_ASPECTS = ((1, 1), (4, 3), (3, 4), (3, 2), (2, 3), (16, 9), (9, 16), (21, 9), (9, 21))
"""The shapes, width to height, a picture's depth is worked out at: the nearest to the
picture's own, so each is compiled for the Arc once rather than once a picture."""

CHECK_JOINTS = 4.0
"""Grid units (0--1000) a joint on the Arc may be from the same joint on the CPU."""
CHECK_SEEN = 0.3
CHECK_DEPTH = 0.99
CHECK_VERSION = 2
"""Part of a kept verdict's key: a verdict of another check is not this one's."""

CHECKS_FILE = "arc-checks.json"
"""The verdicts kept, in the compiled-model cache the parent names."""

FULL_PRECISION = ("detector", "pose")
"""Models compiled for the Arc at ``f32``: small, and their answers checked to a joint."""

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


def _multiple(value: float) -> int:
    return max(DEPTH_MULTIPLE, int(round(value / DEPTH_MULTIPLE)) * DEPTH_MULTIPLE)


def depth_shapes(short: int = DEPTH_SIZES[0]) -> list:
    """Every ``(width, height)`` the depth model is run at for ``short``: one a shape of
    :data:`DEPTH_ASPECTS`, its short side ``short``, each side a multiple of 14."""
    found = []
    for across, down in DEPTH_ASPECTS:
        if across >= down:
            found.append((_multiple(short * across / down), _multiple(short)))
        else:
            found.append((_multiple(short), _multiple(short * down / across)))
    return found


def depth_shape(width: int, height: int, short: int = DEPTH_SIZES[0]) -> tuple:
    """The fixed shape a picture's depth is worked out at: of :func:`depth_shapes`, the
    one whose proportions are nearest the picture's (on a log scale, so 2:1 and 1:2 are
    as far from square)."""
    wanted = math.log(max(width, 1) / max(height, 1))
    return min(depth_shapes(short), key=lambda shape: abs(math.log(shape[0] / shape[1])
                                                           - wanted))


def depth_fit(width: int, height: int, short: int = DEPTH_SIZES[0]) -> tuple:
    """``(shape, box)``: the fixed shape for a picture and where the picture sits in it,
    ``(left, top, fitted width, fitted height)`` -- as large as it fits, centred."""
    shape_w, shape_h = depth_shape(width, height, short)
    scale = min(shape_w / width, shape_h / height)
    fitted_w = min(shape_w, max(1, int(round(width * scale))))
    fitted_h = min(shape_h, max(1, int(round(height * scale))))
    return (shape_w, shape_h), ((shape_w - fitted_w) // 2, (shape_h - fitted_h) // 2,
                                fitted_w, fitted_h)


def depth_input(rgb, short: int = DEPTH_SIZES[0]):
    """The depth model's input for a picture, and the box it sits in: the picture
    fitted into its fixed shape (:func:`depth_fit`), the rest filled by carrying its
    edges out -- a wall of one colour would read as a surface of its own -- then
    normalized as the model's processor does."""
    import numpy

    height, width = rgb.shape[:2]
    (shape_w, shape_h), box = depth_fit(width, height, short)
    left, top, fitted_w, fitted_h = box
    scaled = resize(shrink(rgb, fitted_w, fitted_h), fitted_w, fitted_h) / 255.0
    scaled = (scaled - numpy.array(DEPTH_MEAN, numpy.float32)) / numpy.array(DEPTH_STD,
                                                                              numpy.float32)
    scaled = numpy.pad(scaled, ((top, shape_h - fitted_h - top),
                                (left, shape_w - fitted_w - left), (0, 0)), mode="edge")
    return (numpy.ascontiguousarray(scaled.transpose(2, 0, 1)[None], dtype=numpy.float32),
            box)


def depth_cropped(raw, shape: tuple, box: tuple):
    """The model's answer cut back to the picture's own box, at the answer's scale."""
    import numpy

    raw = numpy.asarray(raw, dtype=numpy.float32)
    raw = raw.reshape(raw.shape[-2:])
    rows, columns = raw.shape
    shape_w, shape_h = shape
    left, top, fitted_w, fitted_h = box
    y0 = int(round(top * rows / shape_h))
    y1 = max(y0 + 1, int(round((top + fitted_h) * rows / shape_h)))
    x0 = int(round(left * columns / shape_w))
    x1 = max(x0 + 1, int(round((left + fitted_w) * columns / shape_w)))
    return raw[y0:y1, x0:x1]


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


def joints_apart(first: list, second: list, width: int, height: int) -> "float | None":
    """How far apart two pose answers are: the largest gap, in grid units, between a
    joint seen in both; ``inf`` for a different number of people; None when there is
    nobody, or no joint seen in both, to compare."""
    if len(first) != len(second):
        return math.inf
    worst, compared = 0.0, 0
    for one, two in zip(first, second):
        for (x1, y1, s1), (x2, y2, s2) in zip(one["points"], two["points"]):
            if s1 < CHECK_SEEN or s2 < CHECK_SEEN:
                continue
            compared += 1
            worst = max(worst, abs(x1 - x2) * 1000.0 / width, abs(y1 - y2) * 1000.0 / height)
    return worst if compared else None


def joints_agree(first: list, second: list, width: int, height: int) -> "bool | None":
    """Whether two pose answers agree: the same people, and every joint seen in
    both within ``CHECK_JOINTS`` grid units. None when there is nobody to compare."""
    apart = joints_apart(first, second, width, height)
    return None if apart is None else apart <= CHECK_JOINTS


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


def pick_gpu(core) -> tuple:
    """``(device, name)``: the GPU OpenVINO lists whose name says Intel, Arc first,
    then the lowest number -- or ``("", "")`` when it lists none. OpenVINO's plain
    ``GPU`` is ``GPU.0``, which is not always the Arc."""
    found = []
    for device in list(core.available_devices):
        device = str(device)
        if not device.startswith("GPU"):
            continue
        try:
            name = str(core.get_property(device, "FULL_DEVICE_NAME"))
        except Exception:  # noqa: BLE001 - a GPU without a name still counts
            name = ""
        found.append((device, name))
    if not found:
        return "", ""

    def rank(item):
        device, name = item
        lowered = name.lower()
        number = device.split(".", 1)[1] if "." in device else "0"
        return ("intel" not in lowered, "arc" not in lowered,
                int(number) if number.isdigit() else 99)

    return min(found, key=rank)


def shape_label(shape) -> str:
    """``"3:2"`` for a depth shape of :func:`depth_shapes`, else ``"WxH"``."""
    for short in DEPTH_SIZES:
        for (across, down), known in zip(DEPTH_ASPECTS, depth_shapes(short)):
            if tuple(known) == tuple(shape):
                return f"{across}:{down}"
    return f"{shape[0]}x{shape[1]}"


class Engine:
    """Three models, compiled where they are asked for and kept warm."""

    def __init__(self, models: dict, cache_dir: str = "", warm: str = ""):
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
        self._fresh()
        devices = list(self.core.available_devices)
        self.gpu, self.gpu_name = pick_gpu(self.core)
        self.openvino = str(openvino.__version__).split("-")[0]
        self.checks_path = os.path.join(cache_dir, CHECKS_FILE) if cache_dir else ""
        self.versions = {"openvino": self.openvino, "numpy": numpy.__version__,
                         "devices": devices, "gpu": self.gpu, "gpu_name": self.gpu_name}
        self._recall()
        if str(warm or "").upper() == "GPU":
            self.warm()

    def _fresh(self) -> None:
        """What the engine keeps of its own: compiled models, placements, the Arc's
        compiles still to come."""
        self.compiled = {}
        self.depth_order = []
        self.placed = {job: {"state": "unchecked", "reason": ""} for job in JOBS}
        self.said = set()
        self.failed = {}
        self.recent = {}
        self._guard = threading.Lock()
        self._later = None
        self._waiting = set()

    # -- compiling --------------------------------------------------------- #

    def _device(self, device: str) -> str:
        """OpenVINO's name for ``device``: the Arc by its own number."""
        return (getattr(self, "gpu", "") or "GPU") if device == "GPU" else device

    def _compile(self, name: str, device: str, shape=None):
        key = (name, device, tuple(shape) if shape else None)
        with self._guard:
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
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if device == "GPU" and name in FULL_PRECISION:
            config["INFERENCE_PRECISION_HINT"] = "f32"
        compiled = self.core.compile_model(model, self._device(device), config)
        with self._guard:
            self.compiled[key] = compiled
            if name == "depth":
                if key in self.depth_order:
                    self.depth_order.remove(key)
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
        with self._guard:
            for key in [key for key in self.compiled if key[0] in names and key[1] == device]:
                self.compiled.pop(key, None)
                if key in self.depth_order:
                    self.depth_order.remove(key)

    @staticmethod
    def _models(job: str, shape=None) -> list:
        """The ``(model, input shape)`` a job needs: the two pose models at their own
        sizes, or the depth model at ``shape``'s tensor."""
        if job == "pose":
            return [("detector", None), ("pose", None)]
        return [("depth", (1, 3, shape[1], shape[0]) if shape else None)]

    def _ready(self, job: str, shape=None) -> bool:
        """Whether every model the job needs is compiled for the Arc."""
        with self._guard:
            return all((name, "GPU", tensor) in self.compiled
                       for name, tensor in self._models(job, shape))

    def _failure(self, job: str, shape=None) -> str:
        """Why a model the job needs did not compile for the Arc, or ``""``."""
        with self._guard:
            for name, tensor in self._models(job, shape):
                found = self.failed.get((name, tensor))
                if found:
                    return found
        return ""

    def _compile_later(self, job: str, shape=None) -> None:
        """The job's models compiled for the Arc on the engine's one compiling thread,
        one at a time, while the CPU answers."""
        with self._guard:
            wanted = [(name, tensor) for name, tensor in self._models(job, shape)
                      if (name, "GPU", tensor) not in self.compiled
                      and (name, tensor) not in self._waiting
                      and (name, tensor) not in self.failed]
            if not wanted:
                return
            if self._later is None:
                self._later = queue.Queue()
                threading.Thread(target=self._compiling, name="spatial-arc-compile",
                                 daemon=True).start()
            for item in wanted:
                self._waiting.add(item)
                self._later.put((job, shape) + item)
        what = "pose" if job == "pose" else f"depth for {shape_label(shape)} pictures"
        _note(f"{what} is being compiled for the Arc; the CPU answers until it is ready")

    def _compiling(self) -> None:
        while True:
            job, shape, name, tensor = self._later.get()
            started = time.monotonic()
            try:
                self._compile(name, "GPU", tensor)
            except Exception as exc:  # noqa: BLE001 - the CPU goes on answering
                with self._guard:
                    self.failed[(name, tensor)] = exc.__class__.__name__
                _note(f"the {name} model did not compile for the Arc "
                      f"({exc.__class__.__name__})")
            else:
                what = ("the " + name + " model" if job == "pose"
                        else f"depth for {shape_label(shape)} pictures")
                _note(f"{what} is ready on the Arc "
                      f"({time.monotonic() - started:.1f} s to compile)")
            finally:
                with self._guard:
                    self._waiting.discard((name, tensor))

    def warm(self) -> None:
        """Begin compiling for the Arc what the last session used there: the pose
        models, and the depth shapes most recently asked for."""
        if not self.gpu:
            return
        if self.placed["pose"]["state"] != "refused":
            self._compile_later("pose")
        if self.placed["depth"]["state"] != "refused":
            for short, shapes in sorted(self.recent.items()):
                for shape in shapes:
                    self._compile_later("depth", tuple(shape))

    # -- what the checks found, kept --------------------------------------- #

    def _check_key(self, job: str) -> str:
        """The key a job's verdict is kept under: its model files by name and size,
        the GPU's name, OpenVINO's version and this check's own."""
        parts = [job, self.gpu_name or self.gpu, self.openvino, f"check {CHECK_VERSION}"]
        for name in ("detector", "pose") if job == "pose" else ("depth",):
            path = self.paths.get(name) or ""
            try:
                size = os.path.getsize(path)
            except OSError:
                size = -1
            parts.append(f"{os.path.basename(path)} {size}")
        return " | ".join(parts)

    def _read_checks(self) -> dict:
        if not self.checks_path:
            return {}
        try:
            with open(self.checks_path, "r", encoding="utf-8") as handle:
                found = json.load(handle)
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    def _write_checks(self, found: dict) -> None:
        if not self.checks_path:
            return
        partial = self.checks_path + ".partial"
        try:
            with open(partial, "w", encoding="utf-8") as handle:
                json.dump(found, handle, indent=1, sort_keys=True)
            os.replace(partial, self.checks_path)
        except OSError as exc:
            _note(f"the Arc's checks were not kept ({exc.__class__.__name__})")

    def _recall(self) -> None:
        """Each job's verdict from an earlier session, where its key is the same, and
        the depth shapes it last used."""
        found = self._read_checks()
        checks = found.get("checks") if isinstance(found.get("checks"), dict) else {}
        for job in JOBS:
            entry = checks.get(self._check_key(job))
            if isinstance(entry, dict) and entry.get("state") in ("passed", "refused"):
                self.placed[job] = {"state": entry["state"],
                                    "reason": str(entry.get("reason") or "")}
                if entry["state"] == "refused":
                    self._say(job, f"{self.placed[job]['reason']} (found in an earlier "
                                   f"session)")
        recent = found.get("recent_depth")
        if isinstance(recent, dict):
            self.recent = {str(short): [tuple(shape) for shape in shapes
                                        if isinstance(shape, list) and len(shape) == 2][:2]
                           for short, shapes in recent.items() if isinstance(shapes, list)}

    def _keep(self, job: str) -> None:
        found = self._read_checks()
        checks = found.get("checks") if isinstance(found.get("checks"), dict) else {}
        checks[self._check_key(job)] = dict(self.placed[job])
        found["checks"] = checks
        self._write_checks(found)

    def _used(self, short: int, shape: tuple) -> None:
        """Note a depth shape asked for on the Arc, the two most recent kept."""
        key = str(int(short))
        shapes = [tuple(item) for item in self.recent.get(key, [])]
        if shapes and shapes[0] == tuple(shape):
            return
        shapes = [tuple(shape)] + [item for item in shapes if item != tuple(shape)]
        self.recent[key] = shapes[:2]
        found = self._read_checks()
        found["recent_depth"] = {short: [list(item) for item in items]
                                 for short, items in self.recent.items()}
        self._write_checks(found)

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

    @staticmethod
    def _short(settings: dict) -> int:
        short = int(settings.get("input") or DEPTH_SIZES[0])
        if short not in DEPTH_SIZES:
            raise ValueError(f"depth input {short} is not one of {DEPTH_SIZES}")
        return short

    def depth(self, rgb, device: str, settings: dict):
        short = self._short(settings)
        tensor, box = depth_input(rgb, short)
        shape = (tensor.shape[3], tensor.shape[2])
        outputs = self._run("depth", device, tensor, shape=tensor.shape)
        return normalized_depth(depth_cropped(outputs[0], shape, box))

    def _shape_for(self, job: str, rgb, settings: dict):
        """The depth shape a picture is worked out at, or None for pose."""
        if job != "depth":
            return None
        height, width = rgb.shape[:2]
        return depth_shape(width, height, self._short(settings))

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

    def _refuse(self, job: str, reason: str, keep: bool = False) -> None:
        """The job on the CPU for the rest of this process; ``keep``: for the next
        sessions too, where the same models meet the same GPU and OpenVINO -- an
        answer that did not match, not a compile or a run that failed, which can be
        the machine's moment."""
        self.placed[job] = {"state": "refused", "reason": reason}
        self.drop(job, "GPU")
        self._say(job, reason)
        if keep:
            self._keep(job)

    def run(self, job: str, rgb, wanted: str, settings: dict):
        """One job where the parent wants it, checked against the CPU the first
        time it runs on the Arc. Returns the answer, the device and a note.

        A job whose models are not compiled for the Arc yet is answered by the CPU
        while they compile (:meth:`_compile_later`)."""
        device = self.place(job, wanted)
        work = self.pose if job == "pose" else self.depth
        if device == "CPU":
            return work(rgb, "CPU", settings), "CPU", ""
        shape = self._shape_for(job, rgb, settings)
        if shape is not None:
            self._used(self._short(settings), shape)
        failure = self._failure(job, shape)
        if failure:
            self._refuse(job, f"it did not compile for the Arc ({failure})")
            return work(rgb, "CPU", settings), "CPU", self.placed[job]["reason"]
        if not self._ready(job, shape):
            self._compile_later(job, shape)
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
        apart = None
        if job == "pose":
            apart = joints_apart(on_gpu, on_cpu, width, height)
            agreed = None if apart is None else apart <= CHECK_JOINTS
        else:
            agreed = depth_agrees(on_gpu, on_cpu)
        if agreed is False:
            gap = (f" (a joint {apart:.1f} grid units from the CPU's, {CHECK_JOINTS:g} "
                   f"allowed)" if apart is not None and math.isfinite(apart) else "")
            self._refuse(job, f"its answer on the Arc did not match the CPU's{gap}",
                         keep=True)
            return on_cpu, "CPU", self.placed[job]["reason"]
        if agreed:
            self.placed[job] = {"state": "passed", "reason": ""}
            self._keep(job)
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
                engine = Engine(header.get("models") or {}, str(header.get("cache") or ""),
                                str(header.get("warm") or ""))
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
