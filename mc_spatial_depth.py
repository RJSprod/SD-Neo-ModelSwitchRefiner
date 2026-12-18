"""The whole-image depth map, as vectors -- and back.

docs/30-spatial.md §6. The depth model gives one float per pixel for the whole picture:
relative inverse depth, normalized per picture to 0--1, **1 nearest** (§3). This turns it
into regions that together **cover the frame**, each a path and either one depth (flat)
or a linear depth gradient fitted to the array (smooth), with its measured error. The
array stays the truth (:mod:`mc_spatial_store` keeps it); the map is an approximation and
says so.

How a map is made (§6.2), deterministic, NumPy and OpenCV:

1. **Invalid depth** -- non-finite values and a margin the model padded -- is a region of
   its own (``depth: null``), never filled in.
2. **Edges first**: depth discontinuities from the Sobel gradient, relative to the local
   depth; no region crosses one.
3. **Bands** at the array's quantiles, cut along the edges; connected components give the
   regions, so the parts of one band are regions of their own.
4. **Fit**: a plane ``depth = a + b·x + c·y`` by least squares to each region's samples,
   its RMSE and largest residual measured.
5. **Refine**: a region whose error is over the tolerance is split where its residual
   changes sign, else in half across its longest side, and fitted again; a region with a
   tiny gradient is written flat.
6. **Outlines**: ``findContours`` with the two-level hierarchy -- each region's outer
   boundary and its holes -- simplified at the quality's tolerance; holes are subpaths of
   the same path, filled even-odd.
7. **Coverage**: the map starts with a base region covering the whole frame, and lists
   regions back to front, so painting them in order covers every pixel.

A plane over a region is exactly an SVG linear gradient along ``(b, c)``, so a planar fit
loses nothing in SVG (:func:`svg`). Coordinates are the 0--1000 grid of BBox, the pose and
``@deepvision``'s boxes (§6.3).
"""

from __future__ import annotations

import math
import re

SCALE = 1000

QUALITIES = {
    # bands, simplification (grid units), RMSE tolerance, split depth, least region
    # (share of the frame), working size (longest side), edge threshold (per pixel)
    "compact": {"bands": 4, "epsilon": 14.0, "tolerance": 0.06, "splits": 1,
                "least": 0.006, "size": 256, "edge": 0.05},
    "standard": {"bands": 6, "epsilon": 7.0, "tolerance": 0.035, "splits": 2,
                 "least": 0.002, "size": 320, "edge": 0.035},
    "detailed": {"bands": 10, "epsilon": 3.5, "tolerance": 0.02, "splits": 3,
                 "least": 0.0006, "size": 448, "edge": 0.025},
}
"""§6.5's table: what each quality is made with."""
ORDER = ("detailed", "standard", "compact")
DEFAULT = "compact"
FLAT = 0.03
"""A region whose plane changes depth by less than this across its extent is flat."""
MAX_SAMPLES = 4000
CHARS_PER_TOKEN = 3.5


class MapError(ValueError):
    """A map or an edit that cannot be read or kept, in words for the model."""


def quality_of(value) -> str:
    text = str(value or "").strip().lower()
    return text if text in QUALITIES else DEFAULT


def _cv2():
    import cv2

    return cv2


def normalized(array):
    """``array`` as kept: float32, 0--1, 1 nearest, non-finite left non-finite."""
    import numpy

    values = numpy.asarray(array, dtype=numpy.float32)
    finite = numpy.isfinite(values)
    if not finite.any():
        return numpy.full(values.shape, numpy.nan, dtype=numpy.float32)
    low, high = numpy.percentile(values[finite], [0.5, 99.5])
    span = float(high - low) or 1.0
    result = (values - low) / span
    result = numpy.clip(result, 0.0, 1.0)
    result[~finite] = numpy.nan
    return result.astype(numpy.float32)


def _fmt(value) -> str:
    """A depth as the compact form writes it: ``.36``, ``0``, ``1``."""
    if value is None:
        return "null"
    value = min(max(float(value), 0.0), 1.0)
    if value >= 0.995:
        return "1"
    if value < 0.005:
        return "0"
    return f"{value:.2f}".lstrip("0").rstrip("0").rstrip(".") or "0"


# ------------------------------------------------------------- the making --

def _working(array, size: int):
    import numpy

    cv2 = _cv2()
    height, width = array.shape[:2]
    factor = min(1.0, float(size) / max(height, width))
    if factor >= 1.0:
        return array.copy(), 1.0
    shape = (max(int(round(width * factor)), 8), max(int(round(height * factor)), 8))
    invalid = ~numpy.isfinite(array)
    filled = numpy.where(invalid, numpy.nanmedian(array) if (~invalid).any() else 0.0, array)
    small = cv2.resize(filled.astype(numpy.float32), shape, interpolation=cv2.INTER_AREA)
    if invalid.any():
        gone = cv2.resize(invalid.astype(numpy.uint8), shape,
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        small[gone] = numpy.nan
    return small, factor


def _fill_nearest(labels, unlabeled):
    """Give every pixel in ``unlabeled`` the label of the nearest labelled pixel."""
    import numpy

    cv2 = _cv2()
    if not unlabeled.any() or unlabeled.all():
        return labels
    source = unlabeled.astype(numpy.uint8)
    _distance, nearest = cv2.distanceTransformWithLabels(
        source, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    seeds = labels[~unlabeled]  # in raster order, as DIST_LABEL_PIXEL numbers them
    filled = labels.copy()
    filled[unlabeled] = seeds[nearest[unlabeled] - 1]
    return filled


def _edges(depth, threshold: float):
    import numpy

    cv2 = _cv2()
    smooth = cv2.GaussianBlur(depth, (3, 3), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    magnitude = numpy.sqrt(gx * gx + gy * gy) / (0.25 + smooth)
    return magnitude > threshold


def _plane(xs, ys, values):
    """``(a, b, c)``, RMSE and largest residual of the least-squares plane."""
    import numpy

    if len(values) > MAX_SAMPLES:
        step = int(math.ceil(len(values) / MAX_SAMPLES))
        xs, ys, values = xs[::step], ys[::step], values[::step]
    if len(values) < 3:
        mean = float(values.mean()) if len(values) else 0.0
        return (mean, 0.0, 0.0), 0.0, 0.0
    design = numpy.stack([numpy.ones_like(xs), xs, ys], axis=1).astype(numpy.float64)
    coefficients, *_ = numpy.linalg.lstsq(design, values.astype(numpy.float64), rcond=None)
    residual = values - design @ coefficients
    return (tuple(float(v) for v in coefficients), float(numpy.sqrt(numpy.mean(residual ** 2))),
            float(numpy.abs(residual).max()))


def _grid(width: int, height: int):
    import numpy

    gx = (numpy.arange(width, dtype=numpy.float32) + 0.5) * SCALE / width
    gy = (numpy.arange(height, dtype=numpy.float32) + 0.5) * SCALE / height
    return gx, gy


def _moments(labels, depth, count: int):
    """Each label's sums for a least-squares plane: n, x, y, xx, xy, yy, z, xz, yz, zz."""
    import numpy

    height, width = depth.shape
    gx, gy = _grid(width, height)
    xs = numpy.broadcast_to(gx[None, :], depth.shape).astype(numpy.float64) / SCALE
    ys = numpy.broadcast_to(gy[:, None], depth.shape).astype(numpy.float64) / SCALE
    z = depth.astype(numpy.float64)
    flat = labels.ravel()
    terms = (numpy.ones_like(z), xs, ys, xs * xs, xs * ys, ys * ys, z, xs * z, ys * z, z * z)
    return numpy.stack([numpy.bincount(flat, weights=term.ravel(), minlength=count)
                        for term in terms], axis=1)


def _moment_rmse(m) -> float:
    """The RMSE of the plane fitted to one set of sums."""
    import numpy

    n = m[0]
    if n < 3:
        return 0.0
    normal = numpy.array([[m[0], m[1], m[2]], [m[1], m[3], m[4]], [m[2], m[4], m[5]]])
    right = numpy.array([m[6], m[7], m[8]])
    try:
        coefficients = numpy.linalg.solve(normal + numpy.eye(3) * 1e-9, right)
    except numpy.linalg.LinAlgError:
        return float("inf")
    residual = m[9] - 2 * coefficients @ right + coefficients @ normal @ coefficients
    return float(math.sqrt(max(residual, 0.0) / n))


def _merge(labels, depth, edges, tolerance: float, edge: float):
    """Neighbouring regions one plane fits well enough, joined, never across an edge:
    the quantile bands cut a gently sloping wall into strips, and this puts it back."""
    import numpy

    labels = labels.copy()
    for _round in range(40):
        count = int(labels.max()) + 1
        if count <= 2:
            break
        moments = _moments(labels, depth, count)
        pairs = {}
        for a, b, da, db, ea, eb in (
                (labels[:, :-1], labels[:, 1:], depth[:, :-1], depth[:, 1:],
                 edges[:, :-1], edges[:, 1:]),
                (labels[:-1, :], labels[1:, :], depth[:-1, :], depth[1:, :],
                 edges[:-1, :], edges[1:, :])):
            touching = (a != b) & (a > 0) & (b > 0)
            if not touching.any():
                continue
            low = numpy.minimum(a[touching], b[touching]).astype(numpy.int64)
            high = numpy.maximum(a[touching], b[touching]).astype(numpy.int64)
            jump = numpy.abs(da[touching] - db[touching])
            crossing = ea[touching] | eb[touching]
            keys = low * count + high
            unique, inverse = numpy.unique(keys, return_inverse=True)
            jumps = numpy.bincount(inverse, weights=jump)
            crossed = numpy.bincount(inverse, weights=crossing.astype(numpy.float64))
            lengths = numpy.bincount(inverse)
            for key, total, cross, length in zip(unique, jumps, crossed, lengths):
                old = pairs.get(int(key), (0.0, 0.0, 0))
                pairs[int(key)] = (old[0] + total, old[1] + cross, old[2] + length)
        candidates = []
        for key, (total, cross, length) in pairs.items():
            if length < 3 or total / length > edge or cross / length > 0.25:
                continue
            a, b = divmod(key, count)
            joined = _moment_rmse(moments[a] + moments[b])
            if joined <= tolerance:
                candidates.append((joined, a, b))
        if not candidates:
            break
        candidates.sort()
        used = set()
        merged = False
        for _rmse, a, b in candidates:
            if a in used or b in used:
                continue
            labels[labels == b] = a
            used.update((a, b))
            merged = True
        if not merged:
            break
    return labels


def _split(mask, depth, plane, gx, gy, least: int):
    """Two or more masks ``mask`` splits into: where the residual changes sign, else in
    half across its longest side."""
    import numpy

    cv2 = _cv2()
    ys, xs = numpy.nonzero(mask)
    predicted = plane[0] + plane[1] * gx[xs] + plane[2] * gy[ys]
    above = numpy.zeros_like(mask)
    above[ys, xs] = depth[ys, xs] >= predicted
    parts = []
    for side in (above & mask, (~above) & mask):
        count, labels = cv2.connectedComponents(side.astype(numpy.uint8), connectivity=4)
        for label in range(1, count):
            part = labels == label
            if part.sum() >= least:
                parts.append(part)
    if len(parts) >= 2:
        return parts
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    halves = []
    if x2 - x1 >= y2 - y1:
        middle = (x1 + x2 + 1) // 2
        first = mask.copy()
        first[:, middle:] = False
    else:
        middle = (y1 + y2 + 1) // 2
        first = mask.copy()
        first[middle:, :] = False
    for half in (first, mask & ~first):
        count, labels = cv2.connectedComponents(half.astype(numpy.uint8), connectivity=4)
        for label in range(1, count):
            halves.append(labels == label)
    return halves if len(halves) >= 2 else [mask]


def _outline(mask, factor_x: float, factor_y: float, epsilon_px: float) -> list:
    """The subpaths of ``mask``: outer boundaries and their holes, in grid units."""
    import numpy

    cv2 = _cv2()
    found = cv2.findContours(mask.astype(numpy.uint8), cv2.RETR_CCOMP,
                             cv2.CHAIN_APPROX_SIMPLE)
    contours = found[-2]
    subpaths = []
    for contour in contours:
        simple = cv2.approxPolyDP(contour, max(epsilon_px, 0.5), True)
        if len(simple) < 3:
            continue
        if abs(cv2.contourArea(simple)) < 1.0:
            continue
        points = []
        for (x, y) in simple.reshape(-1, 2):
            gx_ = int(round(min(max((x + 0.5) * factor_x, 0), SCALE)))
            gy_ = int(round(min(max((y + 0.5) * factor_y, 0), SCALE)))
            if not points or points[-1] != [gx_, gy_]:
                points.append([gx_, gy_])
        if len(points) >= 3:
            subpaths.append(points)
    return subpaths


def _snap_edges(subpaths: list, near: float) -> list:
    """Points within ``near`` of the frame's edge are put on it, so regions reach it."""
    snapped = []
    for path in subpaths:
        made = []
        for x, y in path:
            x = 0 if x <= near else (SCALE if x >= SCALE - near else x)
            y = 0 if y <= near else (SCALE if y >= SCALE - near else y)
            if not made or made[-1] != [x, y]:
                made.append([x, y])
        if len(made) >= 3:
            snapped.append(made)
    return snapped


def _gradient(plane, xs, ys):
    """The two ends of a plane's linear gradient over a region's grid points:
    ``[x1, y1, x2, y2, d1, d2]``, or ``None`` for a flat region."""
    import numpy

    a, b, c = plane
    norm = math.hypot(b, c)
    if norm == 0:
        return None
    ux, uy = b / norm, c / norm
    t = xs * ux + ys * uy
    low, high = float(t.min()), float(t.max())
    if (high - low) * norm < FLAT:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    tc = cx * ux + cy * uy
    x1, y1 = cx + (low - tc) * ux, cy + (low - tc) * uy
    x2, y2 = cx + (high - tc) * ux, cy + (high - tc) * uy
    clip = lambda v: int(round(min(max(v, 0.0), SCALE)))  # noqa: E731
    d1 = min(max(a + b * x1 + c * y1, 0.0), 1.0)
    d2 = min(max(a + b * x2 + c * y2, 0.0), 1.0)
    x1, y1, x2, y2 = clip(x1), clip(y1), clip(x2), clip(y2)
    if (x1, y1) == (x2, y2):
        return None
    return [x1, y1, x2, y2, round(d1, 3), round(d2, 3)]


def vectorize(array, *, quality: str = DEFAULT, identifier: str = "m1", source: str = "",
              people=None, params: dict | None = None, keep_base: bool = True) -> dict:
    """The whole-image vector map of ``array`` (§6.2), at ``quality`` (§6.5).

    ``people``: the active pose's people (:mod:`mc_spatial_pose`), so a region mostly
    inside one person's body is marked ``person=N``. ``params`` overrides the quality's
    table (``depth_detail``, coarsening)."""
    import numpy

    cv2 = _cv2()
    quality = quality_of(quality)
    setting = dict(QUALITIES[quality])
    setting.update(params or {})
    full = numpy.asarray(array, dtype=numpy.float32)
    depth, factor = _working(full, int(setting["size"]))
    height, width = depth.shape
    invalid = ~numpy.isfinite(depth)
    valid_values = depth[~invalid]
    median = float(numpy.median(valid_values)) if valid_values.size else 0.0
    filled = numpy.where(invalid, median, depth).astype(numpy.float32)
    gx, gy = _grid(width, height)
    least = max(int(setting["least"] * width * height), 4)

    edges = _edges(filled, float(setting["edge"])) & ~invalid
    bands = int(setting["bands"])
    if valid_values.size:
        cuts = numpy.quantile(valid_values, numpy.linspace(0, 1, bands + 1)[1:-1])
    else:
        cuts = numpy.array([])
    band = numpy.digitize(filled, cuts)
    labels = numpy.zeros((height, width), dtype=numpy.int32)
    following = 1
    for number in range(bands):
        inside = (band == number) & ~edges & ~invalid
        if not inside.any():
            continue
        count, found = cv2.connectedComponents(inside.astype(numpy.uint8), connectivity=4)
        for label in range(1, count):
            labels[found == label] = following
            following += 1
    # Edge pixels, and pieces too small to keep, go to their nearest region.
    sizes = numpy.bincount(labels.ravel(), minlength=following)
    small = sizes < least
    small[0] = True
    if (~small[1:]).sum() == 0 and following > 1:
        small[1 + int(numpy.argmax(sizes[1:]))] = False  # keep the largest at least
    unlabeled = small[labels] | invalid
    if unlabeled.any() and not unlabeled.all():
        labels = _fill_nearest(labels, unlabeled)
    labels[invalid] = 0
    labels = _merge(labels, filled, edges, float(setting["tolerance"]) * 0.5,
                    float(setting["edge"]))

    regions_masks = []
    for label in numpy.unique(labels):
        if label <= 0:
            continue
        mask = labels == label
        if mask.sum():
            regions_masks.append((mask, 0))
    # Fit, and split where the fit is poor.
    fitted = []
    pending = list(regions_masks)
    while pending:
        mask, depth_of_split = pending.pop()
        ys, xs = numpy.nonzero(mask)
        plane, rmse, worst = _plane(gx[xs], gy[ys], filled[ys, xs])
        if (rmse > float(setting["tolerance"]) and depth_of_split < int(setting["splits"])
                and mask.sum() >= 2 * least):
            parts = _split(mask, filled, plane, gx, gy, least)
            if len(parts) >= 2:
                pending.extend((part, depth_of_split + 1) for part in parts)
                continue
        fitted.append((mask, plane, rmse, worst, xs, ys))

    factor_x, factor_y = SCALE / width, SCALE / height
    epsilon_px = float(setting["epsilon"]) / max(factor_x, factor_y)
    body = _body_masks(people or [], width, height)
    regions = []
    for mask, plane, rmse, worst, xs, ys in fitted:
        subpaths = _snap_edges(_outline(mask, factor_x, factor_y, epsilon_px),
                               near=max(factor_x, factor_y) * 1.5)
        if not subpaths:
            continue
        values = filled[ys, xs]
        gradient = _gradient(plane, gx[xs], gy[ys])
        person = None
        for number, body_mask in body:
            if (body_mask & mask).sum() >= 0.6 * mask.sum():
                person = number
                break
        regions.append({"depth": round(float(values.mean()), 3), "gradient": gradient,
                        "plane": [round(v, 6) for v in plane] if gradient else None,
                        "person": person, "invalid": False, "subpaths": subpaths,
                        "rmse": round(rmse, 4), "worst": round(worst, 4),
                        "area": round(float(mask.sum()) / (width * height), 5)})
    regions.sort(key=lambda region: (region["depth"], -region["area"]))
    made = []
    if keep_base:
        far = valid_values[valid_values <= numpy.quantile(valid_values, 0.25)] \
            if valid_values.size else numpy.array([0.0])
        made.append({"depth": round(float(numpy.median(far)), 3), "gradient": None,
                     "plane": None, "person": None, "invalid": False, "base": True,
                     "subpaths": [[[0, 0], [SCALE, 0], [SCALE, SCALE], [0, SCALE]]],
                     "rmse": None, "worst": None, "area": 1.0})
    made.extend(regions)
    if invalid.any():
        subpaths = _outline(invalid, factor_x, factor_y, epsilon_px)
        if subpaths:
            made.append({"depth": None, "gradient": None, "plane": None, "person": None,
                         "invalid": True, "subpaths": _snap_edges(
                             subpaths, near=max(factor_x, factor_y) * 1.5),
                         "rmse": None, "worst": None,
                         "area": round(float(invalid.sum()) / (width * height), 5)})
    for number, region in enumerate(made):
        region["id"] = f"{identifier}.{number}"
    result = {"id": identifier, "source": source, "quality": quality, "bands": bands,
              "params": setting, "width": int(full.shape[1]), "height": int(full.shape[0]),
              "regions": made, "parent": "", "changes": []}
    result["error"] = measure(result, full)
    return result


def _body_masks(people: list, width: int, height: int) -> list:
    """Each person's body as thick lines between their seen joints, for ``person=N``."""
    import numpy

    cv2 = _cv2()
    try:
        import mc_spatial_pose as pose
    except Exception:
        return []
    bones = (("neck", "mid_hip"), ("l_sho", "r_sho"), ("l_hip", "r_hip"), ("l_sho", "l_elb"),
             ("l_elb", "l_wri"), ("r_sho", "r_elb"), ("r_elb", "r_wri"), ("l_hip", "l_kne"),
             ("l_kne", "l_ank"), ("r_hip", "r_kne"), ("r_kne", "r_ank"), ("neck", "nose"))
    found = []
    for number, person in enumerate(pose.ordered(list(people)), 1):
        canvas = numpy.zeros((height, width), dtype=numpy.uint8)
        torso = math.dist(pose.point(person, "neck")[:2], pose.point(person, "mid_hip")[:2])
        thick = max(int(round(torso * 0.35 * width / SCALE)), 2)
        for a, b in bones:
            pa, pb = pose.point(person, a), pose.point(person, b)
            if pa[2] < pose.SEEN or pb[2] < pose.SEEN:
                continue
            cv2.line(canvas, (int(pa[0] * width / SCALE), int(pa[1] * height / SCALE)),
                     (int(pb[0] * width / SCALE), int(pb[1] * height / SCALE)), 1, thick)
        nose = pose.point(person, "nose")
        if nose[2] >= pose.SEEN:
            cv2.circle(canvas, (int(nose[0] * width / SCALE), int(nose[1] * height / SCALE)),
                       max(int(thick * 0.8), 2), 1, -1)
        found.append((number, canvas.astype(bool)))
    return found


# ------------------------------------------------------------ the measure --

def rasterize(map_data: dict, width: int, height: int):
    """The map painted in its order at ``width`` × ``height``: depth per pixel, NaN for
    invalid and for anything no region covers."""
    import numpy

    cv2 = _cv2()
    canvas = numpy.full((height, width), numpy.nan, dtype=numpy.float32)
    owner = numpy.full((height, width), -1, dtype=numpy.int32)
    gx, gy = _grid(width, height)
    grid_x, grid_y = numpy.meshgrid(gx, gy)
    for number, region in enumerate(map_data.get("regions") or ()):
        mask = numpy.zeros((height, width), dtype=numpy.uint8)
        polygons = [numpy.array([[x * width / SCALE - 0.5, y * height / SCALE - 0.5]
                                 for x, y in path], dtype=numpy.float32).round().astype(
                                     numpy.int32) for path in region.get("subpaths") or ()]
        polygons = [polygon for polygon in polygons if len(polygon) >= 3]
        if not polygons:
            continue
        cv2.fillPoly(mask, polygons, 1)
        inside = mask.astype(bool)
        if region.get("invalid") or region.get("depth") is None:
            canvas[inside] = numpy.nan
        elif region.get("gradient"):
            x1, y1, x2, y2, d1, d2 = region["gradient"]
            dx, dy = x2 - x1, y2 - y1
            length = dx * dx + dy * dy or 1.0
            t = ((grid_x - x1) * dx + (grid_y - y1) * dy) / length
            values = d1 + numpy.clip(t, 0.0, 1.0) * (d2 - d1)
            canvas[inside] = values[inside]
        else:
            canvas[inside] = float(region["depth"])
        owner[inside] = number
    return canvas, owner


def measure(map_data: dict, array) -> dict:
    """The map's error against the raw array: overall RMSE and each region's, over the
    pixels it is painted on (§6.5's ``depth_check``)."""
    import numpy

    truth, _factor = _working(numpy.asarray(array, dtype=numpy.float32), 320)
    height, width = truth.shape
    painted, owner = rasterize(map_data, width, height)
    both = numpy.isfinite(truth) & numpy.isfinite(painted)
    if not both.any():
        return {"rmse": None, "worst": None, "regions": {}}
    difference = painted - truth
    overall = float(numpy.sqrt(numpy.mean(difference[both] ** 2)))
    per = {}
    for number, region in enumerate(map_data.get("regions") or ()):
        here = both & (owner == number)
        if here.any() and not region.get("base"):
            # The base region shows only through gaps between outlines: not a region
            # the model would ask about.
            per[region["id"]] = round(float(numpy.sqrt(numpy.mean(difference[here] ** 2))), 3)
    worst = max(per.items(), key=lambda pair: pair[1]) if per else None
    return {"rmse": round(overall, 3), "worst": list(worst) if worst else None,
            "regions": per}


# ------------------------------------------------------- the compact form --

def path_text(subpaths: list) -> str:
    """Subpaths as SVG path data: ``M x y``, then ``H``, ``V`` or ``L``, closed ``Z``."""
    parts = []
    for path in subpaths:
        if not path:
            continue
        x0, y0 = path[0]
        piece = [f"M{x0} {y0}"]
        last = (x0, y0)
        for x, y in path[1:]:
            if (x, y) == last:
                continue
            if y == last[1]:
                step = f"H{x}"
            elif x == last[0]:
                step = f"V{y}"
            else:
                step = f"L{x} {y}"
            if step[0] in "HV" and piece[-1][0] == step[0]:
                piece[-1] = step  # one straight run, one command
            else:
                piece.append(step)
            last = (x, y)
        piece.append("Z")
        parts.append("".join(piece))
    return " ".join(parts)


_TOKEN = re.compile(r"[MLHVZmlhvz]|-?\d+(?:\.\d+)?|-?\.\d+")


def parse_path(text: str) -> list:
    """SVG path data (``M``, ``L``, ``H``, ``V``, ``Z``, absolute) as subpaths. Raises
    :class:`MapError` for anything else."""
    text = str(text or "")
    leftover = _TOKEN.sub(" ", text).replace(",", " ").strip()
    if leftover:
        raise MapError("A path may use only M, L, H, V and Z with numbers.")
    tokens = _TOKEN.findall(text)
    subpaths, current, command, x, y = [], None, "", 0.0, 0.0
    index = 0

    def number():
        nonlocal index
        if index >= len(tokens) or tokens[index].isalpha():
            raise MapError("A path command is missing its numbers.")
        value = float(tokens[index])
        index += 1
        return value

    closed = True
    while index < len(tokens):
        token = tokens[index]
        if token.isalpha():
            command = token
            index += 1
            if command.islower():
                raise MapError("Write path commands in capitals (absolute coordinates).")
            if command == "Z":
                if current is None:
                    raise MapError("Z closes nothing.")
                subpaths.append(current)
                current, closed = None, True
                continue
        elif not command:
            raise MapError("A path starts with M.")
        if command == "M":
            if current is not None:
                raise MapError("Every subpath must be closed with Z.")
            x, y = number(), number()
            current, closed = [[x, y]], False
            command = "L"
        elif command == "L":
            if current is None:
                raise MapError("A path starts with M.")
            x, y = number(), number()
            current.append([x, y])
        elif command == "H":
            if current is None:
                raise MapError("A path starts with M.")
            x = number()
            current.append([x, y])
        elif command == "V":
            if current is None:
                raise MapError("A path starts with M.")
            y = number()
            current.append([x, y])
    if current is not None or not closed:
        raise MapError("Every subpath must be closed with Z.")
    return [[[int(round(px)) if float(px).is_integer() else px,
              int(round(py)) if float(py).is_integer() else py] for px, py in path]
            for path in subpaths]


def region_line(region: dict) -> str:
    parts = [region["id"]]
    if region.get("invalid") or region.get("depth") is None:
        parts.append("d=null invalid")
    else:
        parts.append(f"d={_fmt(region['depth'])}")
        if region.get("gradient"):
            x1, y1, x2, y2, d1, d2 = region["gradient"]
            parts.append(f"g=[{x1},{y1},{x2},{y2}]>[{_fmt(d1)},{_fmt(d2)}]")
        if region.get("person"):
            parts.append(f"person={region['person']}")
    parts.append(f'path="{path_text(region.get("subpaths") or [])}"')
    return " ".join(parts)


def compact(map_data: dict, word: str = "", source: str = "") -> str:
    """The map in context (§6.3)."""
    regions = map_data.get("regions") or []
    error = map_data.get("error") or {}
    rmse = error.get("rmse")
    worst = error.get("worst")
    said = [f"Type: Estimated vector depth map. Image: {word or 'the picture'}. Source: "
            f"{source or map_data.get('source') or '?'} → {map_data['id']} (quality: "
            f"{map_data.get('quality', DEFAULT)}).",
            "Coordinates: 0–1000 across and down, origin top-left (viewBox 0 0 1000 1000).",
            "Depth: relative inverse, 0–1, 1 = nearest; this picture only, not metres.",
            "Coverage: entire image. Paint order: as listed, back to front. Fill rule: "
            "even-odd (holes are subpaths)."
            + (f" Error against the raw map: RMSE {rmse:.3f}" if rmse is not None else "")
            + (f", worst region {worst[0]} ({worst[1]:.3f})." if worst else
               ("." if rmse is not None else "")),
            f"Regions: {len(regions)}, from {map_data.get('bands', '?')} bands. Ask for a "
            "region in more detail, or for exact values, by id or box."]
    if map_data.get("parent"):
        said.append(f"Edited from {map_data['parent']}: {len(map_data.get('changes') or [])} "
                    "change(s); the raw depth is unchanged.")
    said.append("")
    said.extend(region_line(region) for region in regions)
    return "\n".join(said)


def tokens(text: str) -> int:
    return int(math.ceil(len(text) / CHARS_PER_TOKEN))


def within_budget(array, budget: int, *, identifier: str, source: str, people=None,
                  word: str = "") -> dict:
    """The finest map whose compact form fits ``budget`` tokens -- by coarsening, never
    by leaving regions out (§6.5)."""
    made = None
    for quality in ORDER:
        made = vectorize(array, quality=quality, identifier=identifier, source=source,
                         people=people)
        if tokens(compact(made, word)) <= budget:
            return made
    params = dict(QUALITIES["compact"])
    for _step in range(4):
        params["epsilon"] *= 1.6
        params["bands"] = max(params["bands"] - 1, 2)
        params["least"] *= 1.8
        params["splits"] = 0
        made = vectorize(array, quality="compact", identifier=identifier, source=source,
                         people=people, params=params)
        if tokens(compact(made, word)) <= budget:
            break
    return made


# ------------------------------------------------------------------ SVG --

def _grey(depth) -> str:
    value = int(round(min(max(float(depth), 0.0), 1.0) * 255))
    return f"#{value:02x}{value:02x}{value:02x}"


def svg(map_data: dict) -> str:
    """The full SVG of a map, deterministic (§6.4): one linear gradient per smooth
    region, one even-odd path per region in paint order, grey from depth (black far,
    white near, invalid a hatch), and the depth meaning in ``data-*`` attributes."""
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000" '
             f'data-map="{map_data["id"]}" data-quality="{map_data.get("quality", "")}" '
             'data-depth="relative inverse, 0-1, 1 nearest">', "<defs>",
             '<pattern id="invalid" width="16" height="16" patternUnits="userSpaceOnUse" '
             'patternTransform="rotate(45)"><rect width="16" height="16" fill="#800"/>'
             '<line x1="0" y1="0" x2="0" y2="16" stroke="#f66" stroke-width="6"/></pattern>']
    for region in map_data.get("regions") or ():
        if region.get("gradient") and not region.get("invalid"):
            x1, y1, x2, y2, d1, d2 = region["gradient"]
            ident = "g-" + region["id"].replace(".", "-")
            lines.append(f'<linearGradient id="{ident}" gradientUnits="userSpaceOnUse" '
                         f'x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}">'
                         f'<stop offset="0" stop-color="{_grey(d1)}"/>'
                         f'<stop offset="1" stop-color="{_grey(d2)}"/></linearGradient>')
    lines.append("</defs>")
    for region in map_data.get("regions") or ():
        data = f'data-id="{region["id"]}"'
        if region.get("invalid") or region.get("depth") is None:
            fill = "url(#invalid)"
            data += ' data-depth="null" data-invalid="true"'
        elif region.get("gradient"):
            fill = "url(#g-" + region["id"].replace(".", "-") + ")"
            x1, y1, x2, y2, d1, d2 = region["gradient"]
            data += (f' data-depth="{_fmt(region["depth"])}" data-gradient="{x1},{y1},{x2},'
                     f'{y2}:{_fmt(d1)},{_fmt(d2)}"')
        else:
            fill = _grey(region["depth"])
            data += f' data-depth="{_fmt(region["depth"])}"'
        if region.get("person"):
            data += f' data-person="{region["person"]}"'
        lines.append(f'<path {data} fill="{fill}" fill-rule="evenodd" '
                     f'd="{path_text(region.get("subpaths") or [])}"/>')
    lines.append("</svg>")
    return "\n".join(lines)


# -------------------------------------------------------- the round trip --

_LINE = re.compile(
    r"^\s*(?P<id>[a-z]\d+(?:\.e\d+)?\.\d+)\s+d=(?P<d>null|-?[\d.]+)"
    r"(?:\s+(?P<invalid>invalid))?"
    r"(?:\s+g=\[(?P<g>[^\]]*)\]>\[(?P<gd>[^\]]*)\])?"
    r"(?:\s+person=(?P<person>\d+))?"
    r'\s+path="(?P<path>[^"]*)"\s*$')


def read_line(line: str) -> dict:
    """A region from its compact line (§6.3). Raises :class:`MapError`."""
    found = _LINE.match(str(line or ""))
    if not found:
        raise MapError("A region is written as: m1.2 d=.36 g=[x1,y1,x2,y2]>[d1,d2] "
                       'path="M… Z" (g and person=N optional).')
    region = {"id": found["id"], "depth": None, "gradient": None, "plane": None,
              "person": int(found["person"]) if found["person"] else None,
              "invalid": bool(found["invalid"]) or found["d"] == "null",
              "subpaths": parse_path(found["path"]), "rmse": None, "worst": None}
    if found["d"] != "null":
        region["depth"] = float(found["d"])
    if found["g"]:
        try:
            ends = [float(v) for v in found["g"].split(",")]
            depths = [float(v) for v in found["gd"].split(",")]
        except ValueError:
            raise MapError("A gradient is g=[x1,y1,x2,y2]>[d1,d2], numbers only.")
        if len(ends) != 4 or len(depths) != 2:
            raise MapError("A gradient is g=[x1,y1,x2,y2]>[d1,d2].")
        region["gradient"] = [int(round(v)) for v in ends] + depths
    return region


def _segments_cross(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if abs(value) < 1e-9 else (1 if value > 0 else -1)

    o1, o2, o3, o4 = orient(p1, p2, p3), orient(p1, p2, p4), orient(p3, p4, p1), \
        orient(p3, p4, p2)
    return o1 * o2 < 0 and o3 * o4 < 0


def validate_region(region: dict) -> None:
    """Closed, inside the frame, depth 0--1, no self-intersection (§6.4)."""
    where = region.get("id", "a region")
    if not region.get("invalid"):
        depth = region.get("depth")
        if depth is None or not 0.0 <= float(depth) <= 1.0:
            raise MapError(f"{where}: depth must be from 0 to 1.")
        if region.get("gradient"):
            x1, y1, x2, y2, d1, d2 = region["gradient"]
            if not (0 <= d1 <= 1 and 0 <= d2 <= 1):
                raise MapError(f"{where}: gradient depths must be from 0 to 1.")
            if (x1, y1) == (x2, y2):
                raise MapError(f"{where}: a gradient's two points must differ.")
            for value in (x1, y1, x2, y2):
                if not 0 <= value <= SCALE:
                    raise MapError(f"{where}: gradient points must be inside 0–1000.")
    if not region.get("subpaths"):
        raise MapError(f"{where}: a region needs a path.")
    for path in region["subpaths"]:
        if len(path) < 3:
            raise MapError(f"{where}: every subpath needs three points or more.")
        for x, y in path:
            if not (0 <= x <= SCALE and 0 <= y <= SCALE):
                raise MapError(f"{where}: every point must be inside 0–1000.")
        count = len(path)
        if count > 400:
            continue
        for i in range(count):
            a, b = path[i], path[(i + 1) % count]
            for j in range(i + 2, count):
                if i == 0 and j == count - 1:
                    continue
                c, d = path[j], path[(j + 1) % count]
                if _segments_cross(a, b, c, d):
                    raise MapError(f"{where}: a subpath crosses itself.")


def _full_frame(region: dict) -> bool:
    if len(region.get("subpaths") or []) != 1:
        return False
    corners = {(x, y) for x, y in region["subpaths"][0]}
    return {(0, 0), (SCALE, 0), (SCALE, SCALE), (0, SCALE)} <= corners and len(corners) == 4


def apply_changes(map_data: dict, changes, new_id: str) -> dict:
    """A new version of ``map_data`` with ``changes`` made (§6.4): each a region's whole
    compact line (that region replaced, or added when its id is new) or ``remove <id>``.
    The base region stays a full-frame region. Raises :class:`MapError`."""
    import copy

    if isinstance(changes, str):
        changes = [line for line in changes.splitlines() if line.strip()]
    changes = [str(change).strip() for change in (changes or ()) if str(change).strip()]
    if not changes:
        raise MapError("No change was given.")
    made = copy.deepcopy(map_data)
    regions = made.get("regions") or []
    base_id = regions[0]["id"] if regions and regions[0].get("base") else ""
    prefix = (regions[0]["id"].rsplit(".", 1)[0] if regions else map_data["id"])
    by_id = {region["id"]: region for region in regions}
    for change in changes:
        removing = re.match(r"^remove\s+(\S+)$", change, re.IGNORECASE)
        if removing:
            target = removing.group(1)
            if target == base_id:
                raise MapError("The base region covers the frame and cannot be removed.")
            if target not in by_id:
                raise MapError(f"There is no region {target} to remove.")
            regions = [region for region in regions if region["id"] != target]
            by_id.pop(target)
            continue
        region = read_line(change)
        if not region["id"].startswith(prefix + "."):
            raise MapError(f"Region ids in this map start with {prefix}.")
        validate_region(region)
        if region["id"] == base_id:
            if not _full_frame(region) or region["gradient"] or region["invalid"]:
                raise MapError("The base region must stay a flat full-frame region; change "
                               "its depth only.")
            region["base"] = True
        if region["id"] in by_id:
            old = by_id[region["id"]]
            region["area"] = old.get("area")
            regions[regions.index(old)] = region
        else:
            region["area"] = None
            regions.append(region)
        by_id[region["id"]] = region
    base = [region for region in regions if region.get("base")]
    rest = [region for region in regions if not region.get("base") and not region["invalid"]]
    invalid = [region for region in regions if region["invalid"] and not region.get("base")]
    rest.sort(key=lambda region: float(region["depth"]))
    made["regions"] = base + rest + invalid
    made["id"] = new_id
    made["parent"] = map_data["id"]
    made["changes"] = list(map_data.get("changes") or []) + changes
    return made


def region_of(map_data: dict, identifier: str) -> dict | None:
    for region in map_data.get("regions") or ():
        if region["id"] == identifier:
            return region
    return None


def region_box(region: dict) -> list:
    xs = [x for path in region["subpaths"] for x, _ in path]
    ys = [y for path in region["subpaths"] for _, y in path]
    return [min(xs), min(ys), max(xs), max(ys)]


def detail(array, map_data: dict, *, region: str = "", box=None, quality: str = "") -> dict:
    """One region or box re-vectorized finer from the raw array (``depth_detail``),
    beside the whole map: its regions are ``<region>.N`` (or ``box.N``)."""
    import numpy

    cv2 = _cv2()
    values = numpy.asarray(array, dtype=numpy.float32)
    height, width = values.shape
    mask = None
    if region:
        found = region_of(map_data, region)
        if found is None:
            raise MapError(f"There is no region {region} in {map_data['id']}.")
        box = region_box(found)
        mask = numpy.zeros((height, width), dtype=numpy.uint8)
        polygons = [numpy.array([[x * width / SCALE, y * height / SCALE] for x, y in path],
                                dtype=numpy.float32).round().astype(numpy.int32)
                    for path in found["subpaths"]]
        cv2.fillPoly(mask, polygons, 1)
    if box is None:
        raise MapError("Name a region or give a box.")
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2 = sorted((max(x1, 0), min(x2, SCALE)))
    y1, y2 = sorted((max(y1, 0), min(y2, SCALE)))
    if x2 - x1 < 5 or y2 - y1 < 5:
        raise MapError("That box is too small to look at closer.")
    px1, px2 = int(x1 * width / SCALE), max(int(math.ceil(x2 * width / SCALE)), 1)
    py1, py2 = int(y1 * height / SCALE), max(int(math.ceil(y2 * height / SCALE)), 1)
    crop = values[py1:py2, px1:px2].copy()
    if mask is not None:
        crop[mask[py1:py2, px1:px2] == 0] = numpy.nan
    finer = quality_of(quality) if quality else (
        "detailed" if map_data.get("quality") != "detailed" else "detailed")
    params = dict(QUALITIES[finer])
    params["least"] = params["least"] * 0.5
    # Simplified as finely as the quality says in the picture's grid, not the crop's.
    params["epsilon"] = params["epsilon"] * SCALE / max(x2 - x1, y2 - y1)
    name = region or "box"
    made = vectorize(crop, quality=finer, identifier=name, params=params, keep_base=False)
    sx, sy = (x2 - x1) / SCALE, (y2 - y1) / SCALE
    kept = []
    for part in made["regions"]:
        if part.get("invalid"):
            continue
        part["subpaths"] = [[[int(round(x1 + x * sx)), int(round(y1 + y * sy))]
                             for x, y in path] for path in part["subpaths"]]
        if part.get("gradient"):
            gx1, gy1, gx2, gy2, d1, d2 = part["gradient"]
            part["gradient"] = [int(round(x1 + gx1 * sx)), int(round(y1 + gy1 * sy)),
                                int(round(x1 + gx2 * sx)), int(round(y1 + gy2 * sy)), d1, d2]
        kept.append(part)
    for number, part in enumerate(kept):
        part["id"] = f"{name}.{number}"
    return {"id": name, "of": map_data["id"], "quality": finer, "box": [x1, y1, x2, y2],
            "regions": kept, "error": made.get("error")}


def detail_text(found: dict) -> str:
    head = (f"Detail of {found['id']} in {found['of']} (quality: {found['quality']}, box "
            f"[{','.join(str(v) for v in found['box'])}]), beside the whole map, which is "
            "unchanged:")
    return "\n".join([head] + [region_line(region) for region in found["regions"]])


def depth_at(array, *, points=None, line=None, samples: int = 9, box=None) -> dict:
    """Exact values from the raw array (``depth_at``): at points, along a line, or a
    box's minimum, maximum, mean and median."""
    import numpy

    values = numpy.asarray(array, dtype=numpy.float32)
    height, width = values.shape

    def at(x, y):
        col = min(max(int(float(x) * width / SCALE), 0), width - 1)
        row = min(max(int(float(y) * height / SCALE), 0), height - 1)
        value = float(values[row, col])
        return None if not math.isfinite(value) else round(value, 3)

    if points:
        return {"points": [[int(x), int(y), at(x, y)] for x, y in
                           [(list(p) + [0, 0])[:2] for p in points][:64]]}
    if line:
        (ax, ay), (bx, by) = [(list(p) + [0, 0])[:2] for p in list(line)[:2]]
        count = min(max(int(samples or 9), 2), 64)
        return {"line": [[int(round(ax + (bx - ax) * t)), int(round(ay + (by - ay) * t)),
                          at(ax + (bx - ax) * t, ay + (by - ay) * t)]
                         for t in [step / (count - 1) for step in range(count)]]}
    if box:
        x1, y1, x2, y2 = [float(v) for v in list(box)[:4]]
        px1, px2 = sorted((int(x1 * width / SCALE), int(math.ceil(x2 * width / SCALE))))
        py1, py2 = sorted((int(y1 * height / SCALE), int(math.ceil(y2 * height / SCALE))))
        part = values[max(py1, 0):max(py2, py1 + 1), max(px1, 0):max(px2, px1 + 1)]
        finite = part[numpy.isfinite(part)]
        if not finite.size:
            return {"box": [x1, y1, x2, y2], "invalid": True}
        return {"box": [int(x1), int(y1), int(x2), int(y2)],
                "min": round(float(finite.min()), 3), "max": round(float(finite.max()), 3),
                "mean": round(float(finite.mean()), 3),
                "median": round(float(numpy.median(finite)), 3)}
    raise MapError("Give points, a line or a box.")


def sampler(array):
    """``depth(x, y)`` on the 0--1000 grid, for the pose's nearest and farthest."""
    import numpy

    values = numpy.asarray(array, dtype=numpy.float32)
    height, width = values.shape

    def read(x, y):
        col = min(max(int(float(x) * width / SCALE), 0), width - 1)
        row = min(max(int(float(y) * height / SCALE), 0), height - 1)
        window = values[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2]
        finite = window[numpy.isfinite(window)]
        return float(numpy.median(finite)) if finite.size else float("nan")

    return read


def summary(map_data: dict, people: list | None = None) -> str:
    """The one line that says what a map shows (§6.6)."""
    regions = [region for region in map_data.get("regions") or ()
               if not region.get("invalid") and region.get("depth") is not None
               and not region.get("base")]
    if not regions:
        return "nothing could be measured"
    said = []
    persons = [region for region in regions if region.get("person")]
    nearest = max(regions, key=lambda region: region["depth"])
    farthest = min(regions, key=lambda region: region["depth"])
    person_nearest = bool(persons) and nearest.get("person") is not None
    if persons:
        low = min(region["depth"] for region in persons)
        high = max(region["depth"] for region in persons)
        centre = sum((region_box(region)[0] + region_box(region)[2]) / 2
                     for region in persons) / len(persons)
        place = "left" if centre < 380 else ("right" if centre > 620 else "centre")
        said.append(f"{'nearest ' if person_nearest else ''}"
                    f"{'the people' if len({r['person'] for r in persons}) > 1 else 'the person'} "
                    f"({place}, {_fmt(low)}–{_fmt(high)})")
    if not person_nearest:
        box = region_box(nearest)
        said.append(f"nearest at [{','.join(str(v) for v in box)}] ({_fmt(nearest['depth'])})")
    rising = [region for region in regions if region.get("gradient")
              and region_box(region)[3] >= 950 and region["gradient"][5] != region["gradient"][4]]
    if rising:
        said.append("a floor or ground rising to the back")
    box = region_box(farthest)
    said.append(f"farthest at [{','.join(str(v) for v in box)}] ({_fmt(farthest['depth'])})")
    return ", ".join(said)


def note_text(map_data: dict, identifier: str, word: str, *, current: bool = True) -> str:
    """The depth finding of §6.6: one line saying what it shows, then the whole map."""
    mark = " (current)" if current else ""
    head = (f"Depth {identifier}{mark} of {word or 'the picture'}, estimated: "
            f"{summary(map_data)}. Map {map_data['id']}, {map_data.get('quality', DEFAULT)}, "
            f"{len(map_data.get('regions') or [])} regions:")
    return head + "\n" + "\n".join(region_line(region)
                                   for region in map_data.get("regions") or ())


def short_line(identifier: str, word: str, map_id: str, superseded_by: str) -> str:
    return (f"Depth {identifier} of {word or 'the picture'}, estimated: map {map_id}; "
            f"superseded by {superseded_by}.")


__all__ = ["DEFAULT", "MapError", "ORDER", "QUALITIES", "SCALE", "apply_changes", "compact",
           "depth_at", "detail", "detail_text", "measure", "normalized", "note_text",
           "parse_path", "path_text", "quality_of", "rasterize", "read_line", "region_box",
           "region_line", "region_of", "sampler", "short_line", "summary", "svg", "tokens",
           "validate_region", "vectorize", "within_budget"]
