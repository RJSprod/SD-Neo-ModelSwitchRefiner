"""3D, camera and lens for a pose: the geometry the spatial tools hand back.

docs/30-spatial.md §7 and §8. Qwen never computes geometry: it names an operation
(``turn``, ``limb``, ``preset``, ``camera``) and this answers the new coordinates.

* **Lift** (no MotionBERT): geometric. Bone lengths are standard adult proportions
  scaled to the person in the picture; each bone's out-of-plane angle comes from its
  foreshortened 2D length, and its sign -- toward or away from the camera -- from the
  depth at its two joints. Every joint is ``estimated``; one hidden in 2D is ``inferred``.
* **The subject frame** (§3): origin at the mid-hip, +Y up the spine, +X toward the
  person's own left, +Z out of their chest; units are torso lengths (torso = 1.0). A
  positive turn about +Y turns them toward **their own left**.
* **The camera** looks at a target (the mid-torso unless moved). ``orbit`` moves the camera
  around the subject and leaves the subject still; ``turn`` rotates the subject and
  leaves the camera still.
* **Projection**: perspective by the pinhole formula, or fisheye -- OpenCV's equidistant
  model with k1--k4, the same as ``cv2.fisheye.projectPoints``, written here in NumPy so
  a projection needs no image library. Under fisheye a limb is sampled at 16 points along
  its 3D bone and answered as a quadratic Bézier; under perspective it stays straight.

The projected joints are put back on the picture's 0--1000 grid through the mapping
fitted at the lift, so the unchanged view lies on the original pose and a camera moved
closer makes the person bigger. A skeleton is not a body surface: volume, clothing and
what was hidden are for the image model to invent.
"""

from __future__ import annotations

import copy
import math

import mc_spatial_pose as pose

SCALE = 1000
BODY = 3.4
"""A body height in torso lengths: what ``distance`` and ``height`` count in."""

LENGTHS = {("neck", "l_sho"): 0.40, ("neck", "r_sho"): 0.40, ("mid_hip", "l_hip"): 0.19,
           ("mid_hip", "r_hip"): 0.19, ("mid_hip", "neck"): 1.0,
           ("l_sho", "l_elb"): 0.60, ("l_elb", "l_wri"): 0.52, ("r_sho", "r_elb"): 0.60,
           ("r_elb", "r_wri"): 0.52, ("l_hip", "l_kne"): 0.86, ("l_kne", "l_ank"): 0.82,
           ("r_hip", "r_kne"): 0.86, ("r_kne", "r_ank"): 0.82, ("neck", "nose"): 0.42,
           ("nose", "l_eye"): 0.08, ("nose", "r_eye"): 0.08, ("l_eye", "l_ear"): 0.13,
           ("r_eye", "r_ear"): 0.13}
"""Standard adult proportions, in torso lengths, parent first in the order they are
lifted."""
ORDER = [("mid_hip", "neck"), ("neck", "l_sho"), ("neck", "r_sho"), ("mid_hip", "l_hip"),
         ("mid_hip", "r_hip"), ("l_sho", "l_elb"), ("l_elb", "l_wri"), ("r_sho", "r_elb"),
         ("r_elb", "r_wri"), ("l_hip", "l_kne"), ("l_kne", "l_ank"), ("r_hip", "r_kne"),
         ("r_kne", "r_ank"), ("neck", "nose"), ("nose", "l_eye"), ("nose", "r_eye"),
         ("l_eye", "l_ear"), ("r_eye", "r_ear")]
HEAD = ("nose", "l_eye", "r_eye", "l_ear", "r_ear")
UPPER = ("neck", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri") + HEAD
LIMBS = {"r_arm": ("r_sho", "r_elb", "r_wri"), "l_arm": ("l_sho", "l_elb", "l_wri"),
         "r_leg": ("r_hip", "r_kne", "r_ank"), "l_leg": ("l_hip", "l_kne", "l_ank")}
DRAWN = list(LIMBS.items()) + [("spine", ("mid_hip", "neck", "nose")),
                               ("shoulders", ("l_sho", "neck", "r_sho")),
                               ("hips", ("l_hip", "mid_hip", "r_hip"))]

TURN_LIMIT = 180.0
HEAD_LIMIT = 80.0
TORSO_LIMIT = 60.0
PITCH_LIMITS = (-80.0, 80.0)
FOV_LIMITS = (20.0, 160.0)
FISHEYE_FOV = 200.0
DISTANCE_LIMITS = (0.3, 10.0)
BEND_LIMIT = 150.0
ARM_REACH = 180.0
LEG_REACH = 130.0
DEFAULT_CAMERA = {"yaw": 0.0, "pitch": 0.0, "roll": 0.0, "distance": 2.5, "fov": 40.0,
                  "projection": "perspective", "k": [0.0, 0.0, 0.0, 0.0],
                  "target": "chest", "target_point": None}
LANDMARKS = {"face": "nose", "head": "nose", "chest": "chest", "waist": "mid_hip",
             "hips": "mid_hip", "knee": "knees", "knees": "knees", "ground": "ground",
             "feet": "ground"}


class GeometryError(ValueError):
    """An operation outside its limits, in a sentence for the model."""


# ----------------------------------------------------------- vector help --

def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def _mul(a, k):
    return [a[0] * k, a[1] * k, a[2] * k]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a, fallback=(0.0, -1.0, 0.0)):
    length = _norm(a)
    return [v / length for v in a] if length > 1e-9 else list(fallback)


def _rotate(vector, axis, degrees):
    """Rodrigues: ``vector`` turned ``degrees`` about the unit ``axis`` (right hand)."""
    axis = _unit(axis)
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    return _add(_add(_mul(vector, cos), _mul(_cross(axis, vector), sin)),
                _mul(axis, _dot(axis, vector) * (1 - cos)))


def _angle_between(a, b):
    cosine = _dot(a, b) / ((_norm(a) or 1.0) * (_norm(b) or 1.0))
    return math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))


# ------------------------------------------------------------------ lift --

def _length(bone):
    return LENGTHS.get(bone) or LENGTHS.get((bone[1], bone[0])) or 0.5


def lift(person: dict, depth_at=None, aspect: float = 1.0) -> dict:
    """A 3D skeleton of ``person`` (:mod:`mc_spatial_pose`) in the subject frame.

    ``depth_at(x, y)``: the raw depth on the 0--1000 grid (1 nearest), for each bone's
    sign; without it a bone comes toward the camera. ``aspect``: the picture's width over
    its height, so a bone's 2D length is measured in square units."""
    names = list(pose.COCO) + ["neck", "mid_hip"]
    flat = {}
    seen = {}
    for name in names:
        x, y, score = pose.point(person, name)
        flat[name] = (x * aspect, -y)
        seen[name] = score >= pose.SEEN
    ratios = []
    for bone in ORDER:
        a, b = bone
        if seen[a] and seen[b] and bone in LENGTHS and bone[0] != "nose":
            ratios.append(math.dist(flat[a], flat[b]) / LENGTHS[bone])
    ratios.sort()
    unit = ratios[int(len(ratios) * 0.75)] if ratios else 100.0
    unit = unit or 100.0
    camera_frame = {"mid_hip": [0.0, 0.0, 0.0]}
    inferred = set()
    for parent, child in ORDER:
        length = _length((parent, child))
        if seen[child] and seen[parent]:
            dx = (flat[child][0] - flat[parent][0]) / unit
            dy = (flat[child][1] - flat[parent][1]) / unit
            planar = math.hypot(dx, dy)
            if planar > length:
                dx, dy = dx * length / planar, dy * length / planar
                planar = length
            dz = math.sqrt(max(length * length - planar * planar, 0.0))
            sign = _bone_sign(person, parent, child, depth_at)
            step = [dx, dy, sign * dz]
        else:
            inferred.add(child)
            step = _default_step(parent, child, length, camera_frame)
        camera_frame[child] = _add(camera_frame[parent], step)
    across = _add(_sub(camera_frame["l_sho"], camera_frame["r_sho"]),
                  _sub(camera_frame["l_hip"], camera_frame["r_hip"]))
    across[1] = 0.0
    x_axis = _unit(across, (1.0, 0.0, 0.0))
    y_axis = [0.0, 1.0, 0.0]
    z_axis = _unit(_cross(x_axis, y_axis), (0.0, 0.0, 1.0))
    joints = {name: [round(_dot(point, x_axis), 4), round(_dot(point, y_axis), 4),
                     round(_dot(point, z_axis), 4)]
              for name, point in camera_frame.items()}
    toward_camera = [x_axis[2], y_axis[2], z_axis[2]]
    yaw = math.degrees(math.atan2(toward_camera[0], toward_camera[2]))
    camera = dict(DEFAULT_CAMERA, yaw=round(yaw, 2))
    skeleton = {"joints": joints, "inferred": sorted(inferred), "camera": camera,
                "aspect": aspect, "frame": None, "estimated": True}
    skeleton["frame"] = _fit_frame(skeleton, person, aspect)
    return skeleton


PAIRED = {"l_sho": "r_sho", "r_sho": "l_sho", "l_hip": "r_hip", "r_hip": "l_hip",
          "l_eye": "r_eye", "r_eye": "l_eye", "l_ear": "r_ear", "r_ear": "l_ear"}
"""Points across the body from each other: their bones come out of the picture in
opposite directions (a shoulder line turned), never both toward the camera."""
SAME_DEPTH = 0.01


def _depth(person, name, depth_at):
    if depth_at is None:
        return None
    try:
        value = float(depth_at(*pose.point(person, name)[:2]))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _bone_sign(person, parent, child, depth_at) -> float:
    """Which way a bone leaves the picture: +1 toward the camera, -1 away, 0 for a
    bone across the body that depth cannot tell apart (it is then taken as in the
    picture's plane, a narrower body rather than a guessed turn)."""
    if child in PAIRED:
        own, other = _depth(person, child, depth_at), _depth(person, PAIRED[child], depth_at)
        if own is None or other is None or abs(own - other) < SAME_DEPTH:
            return 0.0
        return 1.0 if own > other else -1.0
    near_child, near_parent = _depth(person, child, depth_at), _depth(person, parent, depth_at)
    if near_child is None or near_parent is None:
        return 1.0
    return 1.0 if near_child >= near_parent else -1.0


def _default_step(parent, child, length, placed):
    """Where a joint the model could not see goes: a limb hangs, the head sits on the
    neck, a side point mirrors its other side."""
    if child in ("l_elb", "r_elb", "l_wri", "r_wri", "l_kne", "r_kne", "l_ank", "r_ank"):
        return [0.0, -length, 0.0]
    if child == "nose":
        return [0.0, length * 0.9, length * 0.3]
    mirror = {"l_sho": "r_sho", "r_sho": "l_sho", "l_hip": "r_hip", "r_hip": "l_hip"}
    if child in mirror and mirror[child] in placed:
        other = _sub(placed[mirror[child]], placed[parent])
        return [-other[0], other[1], -other[2]]
    side = 1.0 if child.startswith("l_") else -1.0
    return [side * length, 0.0, 0.0]


def _fit_frame(skeleton: dict, person: dict, aspect: float) -> dict:
    """The 2D mapping that lays the lift's own view on the original joints: a scale
    and a shift, by least squares over the seen joints."""
    projected = _project_all(skeleton["joints"], skeleton["camera"])
    pairs = []
    for name, (pu, pv, _behind) in projected.items():
        if name in pose.INDEX or name in ("neck", "mid_hip"):
            x, y, score = pose.point(person, name)
            if score >= pose.SEEN:
                pairs.append((pu, pv, x * aspect, y))
    if len(pairs) < 2:
        return {"k": 600.0, "ou": 500.0 * aspect, "ov": 500.0}
    mean_pu = sum(p[0] for p in pairs) / len(pairs)
    mean_pv = sum(p[1] for p in pairs) / len(pairs)
    mean_u = sum(p[2] for p in pairs) / len(pairs)
    mean_v = sum(p[3] for p in pairs) / len(pairs)
    top = sum((p[0] - mean_pu) * (p[2] - mean_u) + (p[1] - mean_pv) * (p[3] - mean_v)
              for p in pairs)
    bottom = sum((p[0] - mean_pu) ** 2 + (p[1] - mean_pv) ** 2 for p in pairs) or 1.0
    k = top / bottom if top > 0 else 600.0
    return {"k": k, "ou": mean_u - k * mean_pu, "ov": mean_v - k * mean_pv}


# ------------------------------------------------------------ the camera --

def _target(joints: dict, camera: dict):
    if camera.get("target_point"):
        return list(camera["target_point"])
    return _landmark(joints, camera.get("target") or "chest")


def _landmark(joints: dict, name: str):
    name = LANDMARKS.get(str(name), str(name))
    if name == "chest":
        return _mul(_add(joints["neck"], joints["mid_hip"]), 0.5)
    if name == "knees":
        return _mul(_add(joints["l_kne"], joints["r_kne"]), 0.5)
    if name == "ground":
        low = min(joints["l_ank"][1], joints["r_ank"][1]) - 0.08
        return [0.0, low, 0.0]
    if name in joints:
        return list(joints[name])
    raise GeometryError(f"There is no landmark {name!r}: use face, chest, waist, knee or "
                        "ground, or a number in body heights.")


def basis(joints: dict, camera: dict) -> tuple:
    """The camera's position and its right, up and forward axes in the subject frame."""
    target = _target(joints, camera)
    yaw, pitch = math.radians(camera["yaw"]), math.radians(camera["pitch"])
    distance = float(camera["distance"]) * BODY
    direction = [math.sin(yaw) * math.cos(pitch), math.sin(pitch),
                 math.cos(yaw) * math.cos(pitch)]
    position = _add(target, _mul(direction, distance))
    forward = _unit(_sub(target, position))
    world_up = [0.0, 1.0, 0.0] if abs(forward[1]) < 0.999 else [0.0, 0.0, -1.0]
    right = _unit(_cross(forward, world_up))
    up = _cross(right, forward)
    if camera.get("roll"):
        right = _rotate(right, forward, -float(camera["roll"]))
        up = _rotate(up, forward, -float(camera["roll"]))
    return position, right, up, forward


def _focal(camera: dict) -> float:
    fov = math.radians(float(camera["fov"]))
    if camera.get("projection") == "fisheye":
        return 0.5 / (fov / 2)
    return 0.5 / math.tan(fov / 2)


def project_point(point, frame_basis, camera: dict) -> tuple:
    """``(u, v, behind)`` of one point: normalized picture units, +v down."""
    position, right, up, forward = frame_basis
    relative = _sub(point, position)
    xc, yc, zc = _dot(relative, right), _dot(relative, up), _dot(relative, forward)
    focal = _focal(camera)
    if camera.get("projection") == "fisheye":
        radius = math.hypot(xc, yc)
        theta = math.atan2(radius, zc)
        k1, k2, k3, k4 = (list(camera.get("k") or []) + [0.0] * 4)[:4]
        t2 = theta * theta
        theta_d = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
        if radius < 1e-9:
            return 0.0, 0.0, False
        return focal * theta_d * xc / radius, -focal * theta_d * yc / radius, theta > math.pi / 2
    behind = zc <= 0.05
    zc = max(zc, 0.05)
    return focal * xc / zc, -focal * yc / zc, behind


def _project_all(joints: dict, camera: dict) -> dict:
    frame_basis = basis(joints, camera)
    return {name: project_point(point, frame_basis, camera) for name, point in joints.items()}


def _to_grid(pu, pv, frame: dict, aspect: float) -> tuple:
    u = frame["ou"] + frame["k"] * pu
    v = frame["ov"] + frame["k"] * pv
    return u / aspect, v


def projected(skeleton: dict) -> dict:
    """The skeleton's joints on the picture's 0--1000 grid: name → ``[x, y, behind]``."""
    found = {}
    aspect = skeleton.get("aspect") or 1.0
    for name, (pu, pv, behind) in _project_all(skeleton["joints"],
                                               skeleton["camera"]).items():
        x, y = _to_grid(pu, pv, skeleton["frame"], aspect)
        found[name] = [round(x, 1), round(y, 1), bool(behind)]
    return found


def as_person(skeleton: dict) -> dict:
    """The projection as a pose person (:func:`mc_spatial_pose.person`), so it is
    described, boxed and laid out as any detected person is."""
    points = projected(skeleton)
    inferred = set(skeleton.get("inferred") or ())
    rows = []
    for name in pose.COCO:
        x, y, behind = points[name]
        visible = 0 <= x <= SCALE and 0 <= y <= SCALE and not behind
        rows.append([x, y, 0.9 if visible and name not in inferred else 0.1])
    found = pose.person(rows)
    if head_words(skeleton):
        # Said from the skeleton: its projection alone would guess (repose).
        found["said"] = {"pose": description(skeleton), "head": head_words(skeleton)}
    return found


def limb_paths(skeleton: dict, samples: int = 16) -> dict:
    """Each limb as an SVG path on the grid: straight segments under perspective, a
    quadratic Bézier per bone fitted to ``samples`` points under fisheye."""
    camera = skeleton["camera"]
    frame_basis = basis(skeleton["joints"], camera)
    aspect = skeleton.get("aspect") or 1.0
    fisheye = camera.get("projection") == "fisheye"

    def grid(point):
        pu, pv, _behind = project_point(point, frame_basis, camera)
        x, y = _to_grid(pu, pv, skeleton["frame"], aspect)
        return [int(round(x)), int(round(y))]

    paths = {}
    for name, chain in DRAWN:
        points3 = [skeleton["joints"][joint] for joint in chain]
        start = grid(points3[0])
        parts = [f"M{start[0]} {start[1]}"]
        for a, b in zip(points3, points3[1:]):
            end = grid(b)
            if not fisheye:
                parts.append(f"L{end[0]} {end[1]}")
                continue
            sampled = [grid(_add(a, _mul(_sub(b, a), step / (samples - 1))))
                       for step in range(samples)]
            control = _bezier_control(sampled)
            parts.append(f"Q{control[0]} {control[1]} {end[0]} {end[1]}")
        paths[name] = "".join(parts)
    return paths


def _bezier_control(points: list) -> list:
    """The control point of the quadratic Bézier through ``points``' ends that fits
    them best, by least squares with the ends fixed and uniform parameters."""
    count = len(points)
    p0, p2 = points[0], points[-1]
    top = [0.0, 0.0]
    bottom = 0.0
    for index, point in enumerate(points):
        t = index / (count - 1)
        weight = 2 * t * (1 - t)
        for axis in (0, 1):
            rest = point[axis] - (1 - t) ** 2 * p0[axis] - t * t * p2[axis]
            top[axis] += weight * rest
        bottom += weight * weight
    if bottom <= 0:
        return [(p0[0] + p2[0]) // 2, (p0[1] + p2[1]) // 2]
    return [int(round(top[0] / bottom)), int(round(top[1] / bottom))]


# --------------------------------------------------------------- the ops --

def _clamped(value, low, high, what: str, notes: list):
    if value < low or value > high:
        raise GeometryError(f"{what} must be from {low:g} to {high:g}.")
    return value


def _body_yaw(joints: dict) -> float:
    """Where the chest faces about +Y, in degrees from +Z (positive toward +X)."""
    across = _add(_sub(joints["l_sho"], joints["r_sho"]), _sub(joints["l_hip"],
                                                                joints["r_hip"]))
    across[1] = 0.0
    x_axis = _unit(across, (1.0, 0.0, 0.0))
    chest = _cross(x_axis, [0.0, 1.0, 0.0])
    return math.degrees(math.atan2(chest[0], chest[2]))


def turn(skeleton: dict, of: str = "body", degrees: float = 0.0, axis: str = "y",
         relative: bool = True) -> tuple:
    """Rotate the subject -- ``body``, ``head`` or ``torso`` -- and leave the camera
    still. Answers ``(skeleton, notes)``."""
    made = copy.deepcopy(skeleton)
    joints = made["joints"]
    notes: list = []
    degrees = float(degrees)
    of = str(of or "body")
    if of not in ("body", "head", "torso"):
        raise GeometryError("turn takes of: body, head or torso.")
    axis_vector = {"y": [0.0, 1.0, 0.0], "x": [1.0, 0.0, 0.0], "z": [0.0, 0.0, 1.0]}.get(
        str(axis or "y").lower())
    if axis_vector is None:
        raise GeometryError("axis is y (the vertical), x or z.")
    if of == "body" and axis_vector[1] == 1.0 and not relative:
        degrees = degrees - _body_yaw(joints)
    _clamped(abs(degrees), 0, TURN_LIMIT, "A turn", notes)
    if of == "body":
        pivot, moving = [0.0, 0.0, 0.0], list(joints)
    elif of == "torso":
        pivot, moving = [0.0, 0.0, 0.0], list(UPPER)
        degrees = _limit(degrees, TORSO_LIMIT, "the torso", notes)
    else:
        pivot, moving = list(joints["neck"]), list(HEAD)
        degrees = _limit(degrees, HEAD_LIMIT, "the head", notes)
    if of != "body":
        # The spine's own axis, not the frame's, for a torso or head turned about it.
        if axis_vector[1] == 1.0:
            axis_vector = _unit(_sub(joints["neck"], joints["mid_hip"]), (0.0, 1.0, 0.0))
    for name in moving:
        joints[name] = [round(v, 4) for v in _add(pivot, _rotate(_sub(joints[name], pivot),
                                                                 axis_vector, degrees))]
    return made, notes


def _limit(degrees, limit, what, notes):
    if abs(degrees) > limit:
        notes.append(f"{what} stopped at {limit:g}°")
        return math.copysign(limit, degrees)
    return degrees


def limb(skeleton: dict, which: str, action: str, degrees: float = 45.0) -> tuple:
    """Move one limb, keeping its bone lengths and clamping its joints to human ranges
    (an elbow or knee bends 0--150°). Answers ``(skeleton, notes)``."""
    made = copy.deepcopy(skeleton)
    joints = made["joints"]
    notes: list = []
    degrees = abs(float(degrees))
    if which == "head":
        axis = _unit(_sub(joints["l_sho"], joints["r_sho"]), (1.0, 0.0, 0.0))
        sign = {"raise": -1.0, "back": -1.0, "lower": 1.0, "forward": 1.0}.get(action)
        if sign is None:
            raise GeometryError("The head can raise, lower, go forward or back.")
        degrees = _limit(degrees, 60.0, "the head", notes)
        for name in HEAD:
            joints[name] = [round(v, 4) for v in _add(joints["neck"], _rotate(
                _sub(joints[name], joints["neck"]), axis, sign * degrees))]
        return made, notes
    if which not in LIMBS:
        raise GeometryError("limb is r_arm, l_arm, r_leg, l_leg or head.")
    root, middle, end = LIMBS[which]
    arm = which.endswith("arm")
    side = 1.0 if which.startswith("l_") else -1.0
    upper = _sub(joints[middle], joints[root])
    lower = _sub(joints[end], joints[middle])
    if action in ("bend", "straighten"):
        bend = _angle_between(upper, lower)
        wanted = bend + degrees if action == "bend" else bend - degrees
        limited = min(max(wanted, 0.0), BEND_LIMIT)
        if limited != wanted:
            notes.append(f"the {'elbow' if arm else 'knee'} stopped at {limited:g}°")
        hinge = _cross(upper, lower)
        if _norm(hinge) < 1e-6:
            # Straight: an elbow bends forward, a knee back.
            hinge = _rotate([1.0, 0.0, 0.0] if arm else [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                            _body_yaw(joints))
        new_lower = _rotate(lower, hinge, limited - bend)
        joints[end] = [round(v, 4) for v in _add(joints[middle], new_lower)]
        return made, notes
    goal = {"raise": [0.0, 1.0, 0.0], "lower": [0.0, -1.0, 0.0], "forward": [0.0, 0.0, 1.0],
            "back": [0.0, 0.0, -1.0], "out": [side, 0.0, 0.0],
            "in": [-side, 0.0, 0.0]}.get(action)
    if goal is None:
        raise GeometryError("action is raise, lower, bend, straighten, forward, back, out "
                            "or in.")
    # The facing of the body: forward and out are the person's own, not the frame's.
    yaw = _body_yaw(joints)
    goal = _rotate(goal, [0.0, 1.0, 0.0], yaw)
    hinge = _cross(upper, goal)
    if _norm(hinge) < 1e-6:
        notes.append(f"the {which.replace('_', ' ')} already points that way")
        return made, notes
    step = min(degrees, _angle_between(upper, goal))
    new_upper = _rotate(upper, hinge, step)
    reach = _angle_between(new_upper, [0.0, -1.0, 0.0])
    most = ARM_REACH if arm else LEG_REACH
    if reach > most:
        back = reach - most
        new_upper = _rotate(new_upper, hinge, -back)
        notes.append(f"the {'shoulder' if arm else 'hip'} stopped at {most:g}°")
        step -= back
    joints[middle] = [round(v, 4) for v in _add(joints[root], new_upper)]
    joints[end] = [round(v, 4) for v in _add(joints[middle], _rotate(lower, hinge, step))]
    return made, notes


PRESETS = {
    # bone directions in a body facing +Z: (parent, child) → direction
    "standing": {},
    "t_pose": {("l_sho", "l_elb"): [1, 0, 0], ("l_elb", "l_wri"): [1, 0, 0],
               ("r_sho", "r_elb"): [-1, 0, 0], ("r_elb", "r_wri"): [-1, 0, 0]},
    "hands_on_hips": {("l_sho", "l_elb"): [0.5, -0.86, -0.1], ("l_elb", "l_wri"): [-0.74, -0.67, 0.1],
                      ("r_sho", "r_elb"): [-0.5, -0.86, -0.1], ("r_elb", "r_wri"): [0.74, -0.67, 0.1]},
    "arms_crossed": {("l_sho", "l_elb"): [0.15, -0.9, 0.4], ("l_elb", "l_wri"): [-0.9, 0.25, 0.3],
                     ("r_sho", "r_elb"): [-0.15, -0.9, 0.4], ("r_elb", "r_wri"): [0.9, 0.3, 0.3]},
    "sitting": {("l_hip", "l_kne"): [0, -0.05, 1], ("l_kne", "l_ank"): [0, -1, 0.05],
                ("r_hip", "r_kne"): [0, -0.05, 1], ("r_kne", "r_ank"): [0, -1, 0.05],
                ("l_sho", "l_elb"): [0.1, -0.9, 0.3], ("l_elb", "l_wri"): [0, -0.3, 1],
                ("r_sho", "r_elb"): [-0.1, -0.9, 0.3], ("r_elb", "r_wri"): [0, -0.3, 1]},
    "walking": {("l_hip", "l_kne"): [0, -0.94, 0.33], ("l_kne", "l_ank"): [0, -0.97, -0.2],
                ("r_hip", "r_kne"): [0, -0.97, -0.25], ("r_kne", "r_ank"): [0, -0.9, -0.42],
                ("l_sho", "l_elb"): [0.05, -0.97, -0.25], ("l_elb", "l_wri"): [0, -0.9, 0.1],
                ("r_sho", "r_elb"): [-0.05, -0.95, 0.3], ("r_elb", "r_wri"): [0, -0.8, 0.6]},
    "kneeling": {("l_hip", "l_kne"): [0, -1, 0.05], ("l_kne", "l_ank"): [0, 0, -1],
                 ("r_hip", "r_kne"): [0, -1, 0.05], ("r_kne", "r_ank"): [0, 0, -1]},
}
_STANDING = {("mid_hip", "neck"): [0, 1, 0], ("neck", "l_sho"): [1, 0, 0],
             ("neck", "r_sho"): [-1, 0, 0], ("mid_hip", "l_hip"): [1, 0, 0],
             ("mid_hip", "r_hip"): [-1, 0, 0], ("l_sho", "l_elb"): [0.1, -1, 0],
             ("l_elb", "l_wri"): [0.05, -1, 0.05], ("r_sho", "r_elb"): [-0.1, -1, 0],
             ("r_elb", "r_wri"): [-0.05, -1, 0.05], ("l_hip", "l_kne"): [0.03, -1, 0],
             ("l_kne", "l_ank"): [0, -1, 0], ("r_hip", "r_kne"): [-0.03, -1, 0],
             ("r_kne", "r_ank"): [0, -1, 0]}


def preset(skeleton: dict, name: str) -> tuple:
    """A named pose built from the skeleton's own bone lengths, facing where the body
    faces now. Answers ``(skeleton, notes)``."""
    if name not in PRESETS:
        raise GeometryError("preset is one of: " + ", ".join(sorted(PRESETS)) + ".")
    made = copy.deepcopy(skeleton)
    joints = made["joints"]
    yaw = _body_yaw(joints)
    lengths = {bone: _norm(_sub(joints[bone[1]], joints[bone[0]])) for bone in ORDER}
    head = {joint: _sub(joints[joint], joints["neck"]) for joint in HEAD}
    head_yaw = yaw
    directions = dict(_STANDING)
    directions.update(PRESETS[name])
    placed = {"mid_hip": [0.0, 0.0, 0.0]}
    for bone in ORDER:
        parent, child = bone
        if child in HEAD:
            continue
        direction = _unit([float(v) for v in directions[bone]])
        direction = _rotate(direction, [0.0, 1.0, 0.0], yaw)
        placed[child] = _add(placed[parent], _mul(direction, lengths[bone]))
    for joint in HEAD:
        placed[joint] = _add(placed["neck"], _rotate(head[joint], [0.0, 1.0, 0.0],
                                                     head_yaw - yaw))
    if name == "kneeling":
        # The knees on the ground: the frame's origin stays the mid-hip.
        pass
    made["joints"] = {joint: [round(v, 4) for v in point] for joint, point in placed.items()}
    made["inferred"] = []
    return made, []


def camera(skeleton: dict, changes: dict) -> tuple:
    """Move the camera, leave the subject still (§7). ``changes``: any of ``orbit``
    ``[yaw, pitch]``, ``distance`` (body heights), ``height`` (a landmark or body
    heights), ``target`` (a landmark), ``roll``, ``fov`` or ``focal_mm``, ``projection``,
    ``fisheye_k``, ``relative`` (default true). Answers ``(skeleton, notes)``."""
    made = copy.deepcopy(skeleton)
    state = dict(DEFAULT_CAMERA)
    state.update(made.get("camera") or {})
    joints = made["joints"]
    notes: list = []
    relative = changes.get("relative", True) not in (False, "false", 0)
    if "projection" in changes:
        if changes["projection"] not in ("perspective", "fisheye"):
            raise GeometryError("projection is perspective or fisheye.")
        state["projection"] = changes["projection"]
    if "fisheye_k" in changes:
        values = [float(v) for v in list(changes["fisheye_k"] or [])[:4]]
        if any(abs(v) > 1.0 for v in values):
            raise GeometryError("fisheye_k values must be from -1 to 1.")
        state["k"] = (values + [0.0] * 4)[:4]
    if "target" in changes:
        _landmark(joints, changes["target"])
        state["target"], state["target_point"] = str(changes["target"]), None
    if "orbit" in changes:
        orbit = list(changes["orbit"]) if isinstance(changes["orbit"], (list, tuple)) \
            else [changes["orbit"], 0]
        yaw, pitch = float(orbit[0] if orbit else 0), float(orbit[1] if len(orbit) > 1 else 0)
        state["yaw"] = (state["yaw"] + yaw) if relative else yaw
        state["yaw"] = ((state["yaw"] + 180.0) % 360.0) - 180.0
        pitch = (state["pitch"] + pitch) if relative else pitch
        _clamped(pitch, *PITCH_LIMITS, "The camera's pitch", notes)
        state["pitch"] = pitch
    if "distance" in changes:
        distance = float(changes["distance"])
        distance = state["distance"] + distance if relative else distance
        _clamped(round(distance, 3), *DISTANCE_LIMITS, "distance", notes)
        state["distance"] = distance
    if "height" in changes:
        target = _target(joints, state)
        value = changes["height"]
        if isinstance(value, str) and not _is_number(value):
            height = _landmark(joints, value)[1]
        else:
            height = float(value) * BODY + min(joints["l_ank"][1], joints["r_ank"][1])
        horizontal = float(state["distance"]) * BODY * math.cos(math.radians(state["pitch"]))
        pitch = math.degrees(math.atan2(height - target[1], max(horizontal, 1e-6)))
        _clamped(pitch, *PITCH_LIMITS, "The camera's pitch", notes)
        state["pitch"] = pitch
        state["distance"] = math.hypot(horizontal, height - target[1]) / BODY
    if "roll" in changes:
        roll = float(changes["roll"])
        state["roll"] = state.get("roll", 0.0) + roll if relative else roll
        _clamped(abs(state["roll"]), 0, 180, "roll", notes)
    if "focal_mm" in changes:
        focal = float(changes["focal_mm"])
        if focal <= 0:
            raise GeometryError("focal_mm must be above 0.")
        state["fov"] = math.degrees(2 * math.atan(18.0 / focal))
    if "fov" in changes:
        fov = float(changes["fov"])
        state["fov"] = state["fov"] + fov if relative else fov
    low, high = FOV_LIMITS
    if state["projection"] == "fisheye":
        high = FISHEYE_FOV
    _clamped(round(state["fov"], 3), low, high, "fov", notes)
    made["camera"] = {key: (round(value, 3) if isinstance(value, float) else value)
                      for key, value in state.items()}
    return made, notes


# ------------------------------------------------- a new pose, said at once --

FACINGS = {"the camera": 0.0, "image-right, three-quarter": 45.0, "image-right, profile": 90.0,
           "image-right, back half turned": 135.0, "back to the camera": 180.0,
           "image-left, back half turned": -135.0, "image-left, profile": -90.0,
           "image-left, three-quarter": -45.0}
"""Where the body ends up facing as the picture shows it, in degrees from the camera
(positive toward image-right): the words :func:`facing` answers with."""
LEANS = {"upright": 0.0, "forward": 25.0, "back": -20.0}
"""The torso from the vertical, in degrees toward where the body faces."""
ARM_POSES = {
    # (upper arm, forearm), for the left arm of a body facing +Z; the right is its mirror.
    "down at the side": ([0.08, -1, 0], [0.04, -1, 0.06]),
    "raised straight up": ([0.06, 1, 0], [0.02, 1, 0]),
    "raised, elbow bent": ([0.85, 0.45, 0.15], [0.1, 1, 0.1]),
    "straight out to the side": ([1, 0, 0], [1, 0, 0]),
    "straight out in front": ([0.05, 0, 1], [0.02, 0, 1]),
    "bent, hand in front": ([0.12, -0.9, 0.35], [-0.1, 0.1, 1]),
    "hand on hip": ([0.5, -0.86, -0.1], [-0.74, -0.67, 0.1]),
    "across the chest": ([0.1, -0.9, 0.4], [-0.92, 0.3, 0.3]),
    "hand at the face": ([0.15, -0.6, 0.75], [-0.42, 0.9, 0.1]),
    "hand behind the head": ([0.9, 0.45, 0], [-0.75, 0.55, -0.35]),
    "behind the back": ([0.3, -0.9, -0.35], [-0.75, -0.55, -0.35])}
LEG_POSES = {
    "straight down": ([0.03, -1, 0], [0, -1, 0]),
    "a step forward": ([0.02, -0.9, 0.42], [0, -1, 0.1]),
    "a step back": ([0.02, -0.94, -0.3], [0, -0.85, -0.5]),
    "knee raised in front": ([0.05, -0.05, 1], [0, -1, 0.05]),
    "straight out in front": ([0.05, 0, 1], [0.02, 0, 1]),
    "out to the side": ([0.6, -0.8, 0], [0.6, -0.8, 0]),
    "knee bent, foot behind": ([0.03, -1, 0.08], [0, -0.25, -1])}
"""Each limb's whole position, by the words the model asks for it in and is answered
with: said once and reached at once (2026-12-23). An arm raised by degrees kept the bend
it had, and took the model three rounds to stop short of straight."""
HEADS = ("ahead", "camera", "image-left", "image-right", "up", "down")
CAMERAS = {"eye level": 0.0, "low": -30.0, "high": 30.0, "overhead": 65.0}
_FACE = {"nose": [0.0, 0.37, 0.2], "l_eye": [0.06, 0.42, 0.17], "r_eye": [-0.06, 0.42, 0.17],
         "l_ear": [0.14, 0.4, 0.03], "r_ear": [-0.14, 0.4, 0.03]}
"""A head looking where the body faces, from the neck: a head turned anew is this one,
since a lifted face is five points a few pixels apart."""
MARGIN = 20.0


def _wrapped(degrees: float) -> float:
    return ((degrees + 180.0) % 360.0) - 180.0


def _set_limb(joints: dict, which: str, directions, yaw: float) -> None:
    side = 1.0 if which.startswith("l_") else -1.0
    chain = LIMBS[which]
    for (parent, child), direction in zip(zip(chain, chain[1:]), directions):
        x, y, z = direction
        turned = _rotate(_unit([side * x, float(y), float(z)]), [0.0, 1.0, 0.0], yaw)
        joints[child] = _add(joints[parent], _mul(turned, _length((parent, child))))


def _head_of(skeleton: dict) -> dict:
    """Where the head looks: ``{"yaw", "tilt"}``, ``yaw`` in degrees from the body's own
    front. A version made here kept it; a lifted head is read as its picture's is."""
    kept = skeleton.get("head")
    if isinstance(kept, dict):
        return {"yaw": float(kept.get("yaw") or 0.0), "tilt": str(kept.get("tilt") or "")}
    seen = pose.head(as_person(skeleton))
    body = _wrapped(_body_yaw(skeleton["joints"]) - float(skeleton["camera"]["yaw"]))
    aim = {"front": 0.0, "three-quarter": 45.0, "profile": 90.0, "back": 180.0}.get(
        seen.get("turn"), body)
    if seen.get("facing") == "image-left":
        aim = -aim
    across = _wrapped(aim - body)
    pitch = str(seen.get("pitch") or "")
    return {"yaw": math.copysign(min(abs(across), HEAD_LIMIT), across),
            "tilt": pitch if pitch in ("up", "down") else ""}


def _set_head(joints: dict, head: dict, yaw: float) -> None:
    tilt = {"up": -30.0, "down": 30.0}.get(head["tilt"], 0.0)
    for name, offset in _FACE.items():
        point = _add(_rotate(_sub(offset, [0.0, 0.3, 0.0]), [1.0, 0.0, 0.0], tilt),
                     [0.0, 0.3, 0.0])
        joints[name] = _add(joints["neck"], _rotate(point, [0.0, 1.0, 0.0],
                                                    yaw + head["yaw"]))


def _aimed(degrees: float) -> str:
    """A direction, in degrees from the camera toward image-right, as words."""
    degrees = _wrapped(degrees)
    off = abs(degrees)
    if off < 25:
        return "facing the camera"
    if off > 155:
        return "turned away from the camera"
    side = "image-right" if degrees > 0 else "image-left"
    back = off > 112
    own = "their left" if (degrees > 0) != back else "their right"
    return f"facing {side} ({own}), " + ("back half turned" if back else
                                         "profile" if off > 67 else "three-quarter")


def head_words(skeleton: dict) -> str:
    """The head's direction of a version :func:`repose` made, from its own turn: its
    projected points cannot tell a face from the back of a head. ``""`` for any other."""
    head = skeleton.get("head")
    if not isinstance(head, dict):
        return ""
    aim = _body_yaw(skeleton["joints"]) + float(head.get("yaw") or 0.0) \
        - float(skeleton["camera"]["yaw"])
    return "Head: " + _aimed(aim) + (f", tilted {head['tilt']}" if head.get("tilt") else "") + "."


STANCE_ARMS = {"t_pose": "straight out to the side", "hands_on_hips": "hand on hip",
               "arms_crossed": "crossed over the chest"}


def _described(computed: str, limbs: dict) -> str:
    """:func:`mc_spatial_pose.describe`'s line with each limb of ``limbs`` said in the
    words it was asked for in, instead of those its angles come to."""
    if not limbs:
        return computed
    legs = any(name.endswith("leg") for name in limbs)
    kept, dropped = [], False
    for clause in computed.rstrip(".").split(", "):
        if clause == "elbow bent":
            if kept and not dropped:
                kept[-1] += ", elbow bent"
            continue
        side = clause.split(" ")[0]
        part = "arm" if clause.startswith((f"{side} arm", f"{side} hand")) else "leg"
        dropped = side in ("right", "left") and f"{side} {part}" in limbs
        if dropped or legs and clause.startswith(("weight on", "legs apart")):
            continue
        kept.append("standing" if legs and clause.startswith(("walking", "crouching"))
                    else clause)
    return "; ".join([", ".join(kept) or "standing"]
                     + [f"{name}: {words}" for name, words in limbs.items()]) + "."


def _refit(before: dict, made: dict) -> None:
    """Keep a person whose whole body was in the picture whole in it: a hand raised past
    the top edge would be cut off a layout's box. One the picture itself crops stays
    cropped as it was."""
    def inside(found):
        return all(0 <= x <= SCALE and 0 <= y <= SCALE and not behind
                   for x, y, behind in found.values())

    if not inside(projected(before)):
        return
    found = projected(made)
    if inside(found) or any(behind for _x, _y, behind in found.values()):
        return
    aspect = made.get("aspect") or 1.0
    frame = dict(made["frame"])
    xs, ys = [p[0] for p in found.values()], [p[1] for p in found.values()]
    room = SCALE - 2 * MARGIN
    scale = min(1.0, room / max(max(xs) - min(xs), 1.0), room / max(max(ys) - min(ys), 1.0))
    # Scaled about the mapping's own origin, then moved back inside.
    frame["k"] *= scale
    origin = (frame["ou"] / aspect, frame["ov"])
    for axis, values, key, unit in ((0, xs, "ou", aspect), (1, ys, "ov", 1.0)):
        low = origin[axis] + (min(values) - origin[axis]) * scale
        high = origin[axis] + (max(values) - origin[axis]) * scale
        move = max(MARGIN - low, 0.0) or min(SCALE - MARGIN - high, 0.0)
        frame[key] += move * unit
    made["frame"] = frame


TURNS = ("toward their own left", "toward their own right", "toward image-left",
         "toward image-right")
"""The way a turn by a number of degrees goes, in words: a model given a sign to choose
chose the wrong one (2026-12-23)."""


def repose(skeleton: dict, change: dict) -> tuple:
    """A whole new pose, from final positions rather than steps: ``change`` holds any of
    ``stance`` (:data:`PRESETS`), ``facing`` (:data:`FACINGS`), ``turn``
    (:data:`TURNS`) by ``degrees`` from how they stand now, ``lean``, ``head``, ``right_arm``,
    ``left_arm``, ``right_leg``, ``left_leg`` and ``camera``; ``keep`` or nothing leaves
    that as it is. Answers ``(skeleton, said, notes)``: ``said`` where the body and the
    head end up facing, then each other change, in words. A turn by
    degrees is what the message measured: it stands over a ``facing`` given with it. Raises :class:`GeometryError` for a
    word it does not know, or no change."""
    def wanted(name, known):
        value = str(change.get(name) or "").strip().lower()
        if value in ("", "keep"):
            return ""
        if value not in known:
            raise GeometryError(f"{name.replace('_', ' ')} is keep or one of: "
                                + "; ".join(known) + ".")
        return value

    made = copy.deepcopy(skeleton)
    said, notes = [], []
    looking = _head_of(skeleton)
    limbs = dict(made.get("limbs") or {})
    stance = wanted("stance", PRESETS)
    if stance:
        made, _ = preset(made, stance)
        limbs = {f"{side} arm": STANCE_ARMS[stance] for side in ("right", "left")
                 if stance in STANCE_ARMS}
        said.append(f"Stance: {stance.replace('_', ' ')}.")
    camera_yaw = float(made["camera"]["yaw"])
    where = wanted("facing", FACINGS)
    way = "" if str(change.get("turn") or "").strip().lower() == "no" else wanted("turn", TURNS)
    try:
        turned = _limit(abs(float(change.get("degrees") or 0.0)), TURN_LIMIT, "the turn", notes)
    except (TypeError, ValueError):
        turned = 0.0
    turned = turned if way else 0.0
    by, now = 0.0, _wrapped(_body_yaw(made["joints"]) - camera_yaw)
    if turned:
        by = turned
        if way.endswith("own right"):
            by = -turned
        elif "image" in way and _wrapped((90.0 if way.endswith("right") else -90.0) - now) < 0:
            by = -turned
    elif where:
        by = _wrapped(FACINGS[where] - now)
    if where or turned:
        made, _ = turn(made, "body", by)
    joints = {name: list(point) for name, point in made["joints"].items()}
    yaw = _body_yaw(joints)
    lean = wanted("lean", LEANS)
    if lean:
        spine = _sub(joints["neck"], joints["mid_hip"])
        toward = _rotate([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], yaw)
        goal = _add(_mul([0.0, 1.0, 0.0], math.cos(math.radians(LEANS[lean]))),
                    _mul(toward, math.sin(math.radians(LEANS[lean]))))
        hinge = _cross(spine, goal)
        if _norm(hinge) > 1e-6:
            by_lean = _angle_between(spine, goal)
            for name in UPPER:
                joints[name] = _add(joints["mid_hip"], _rotate(
                    _sub(joints[name], joints["mid_hip"]), hinge, by_lean))
    for which, name, poses in (("r_arm", "right_arm", ARM_POSES), ("l_arm", "left_arm", ARM_POSES),
                               ("r_leg", "right_leg", LEG_POSES), ("l_leg", "left_leg", LEG_POSES)):
        pose_name = wanted(name, poses)
        if pose_name:
            _set_limb(joints, which, poses[pose_name], yaw)
            said.append(f"{name.replace('_', ' ').capitalize()}: {pose_name}.")
            limbs[name.replace("_", " ")] = pose_name
    head = wanted("head", HEADS)
    if head:
        aim = {"camera": 0.0, "image-right": 90.0, "image-left": -90.0}.get(head)
        across = 0.0 if aim is None else _wrapped(camera_yaw + aim - yaw)
        looking = {"yaw": _limit(across, HEAD_LIMIT, "the head", notes),
                   "tilt": head if head in ("up", "down") else ""}
    angle = wanted("camera", CAMERAS)
    if angle:
        made["camera"] = dict(made["camera"], pitch=CAMERAS[angle])
        said.append(f"Camera: {angle}.")
    if lean:
        said.insert(0, "Torso: " + (
            "upright" if lean == "upright" else f"leaning {lean}") + ".")
    if not said and not head and not (where or turned):
        raise GeometryError("Nothing was changed: everything was left as it is.")
    _set_head(joints, looking, yaw)
    made["joints"] = {name: [round(v, 4) for v in point] for name, point in joints.items()}
    made["head"], made["limbs"] = dict(looking, yaw=round(looking["yaw"], 2)), limbs
    known = set(made.get("inferred") or ())
    for which, name in (("r_arm", "right_arm"), ("l_arm", "left_arm"), ("r_leg", "right_leg"),
                        ("l_leg", "left_leg")):
        if wanted(name, ARM_POSES if name.endswith("arm") else LEG_POSES):
            known -= set(LIMBS[which][1:])
    known -= set(HEAD)
    made["inferred"] = sorted(known)
    _refit(skeleton, made)
    said.insert(0, f"Body: {facing(made)}.")
    said.insert(1, head_words(made))
    return made, said, notes


def _is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


# -------------------------------------------------------------- answering --

def facing(skeleton: dict) -> str:
    """Where the body faces in the projected picture, in words (§3)."""
    position, right, _up, forward = basis(skeleton["joints"], skeleton["camera"])
    yaw = math.radians(_body_yaw(skeleton["joints"]))
    chest = [math.sin(yaw), 0.0, math.cos(yaw)]
    # Level with the ground: a camera looking down at someone's front still sees it.
    level = _unit([forward[0], 0.0, forward[2]], forward)
    toward = -_dot(chest, level)
    across = _dot(chest, right)
    if toward > 0.85:
        return "facing the camera"
    if toward < -0.85:
        return "back to the camera"
    side = "image-right" if across > 0 else "image-left"
    # Facing the camera, their own left is on the image's right; with their back to it,
    # on the image's left.
    back = toward < -0.1
    if not back:
        own = "their left" if across > 0 else "their right"
    else:
        own = "their right" if across > 0 else "their left"
    turn_words = "three-quarter" if abs(toward) > 0.35 else "profile"
    return f"facing {side} ({own}), {turn_words}" + (", back half turned" if back else "")


def description(skeleton: dict) -> str:
    joints = {name: tuple(point) for name, point in skeleton["joints"].items()}
    return _described(pose.describe(joints, torso=1.0), skeleton.get("limbs") or {})


def camera_words(state: dict) -> str:
    projection = state.get("projection", "perspective")
    words = (f"Camera: orbit {state['yaw']:.0f}°, pitch {state['pitch']:.0f}°, distance "
             f"{state['distance']:.2f} body heights, fov {state['fov']:.0f}°, {projection}")
    if projection == "fisheye" and any(state.get("k") or ()):
        words += " k=[" + ",".join(f"{v:g}" for v in state["k"]) + "]"
    if state.get("roll"):
        words += f", roll {state['roll']:.0f}°"
    return words + "."


def answer(identifier: str, parent: str, changed: str, skeleton: dict, notes=()) -> str:
    """What every geometry op answers (§7): the new id, what changed, the computed
    one-line description, the projected 13 joints and box, the camera and limb paths."""
    person = as_person(skeleton)
    lines = [f"Version {identifier} (from {parent}), estimated: {changed}."
             + (" " + "; ".join(notes).capitalize() + "." if notes else "")]
    lines.append(description(skeleton) + " Body " + facing(skeleton) + ".")
    lines.append(pose.joints_line(person))
    lines.append("Box [" + ",".join(str(v) for v in person["box"]) + "]. "
                 + camera_words(skeleton["camera"]))
    lines.append("Limbs: " + "; ".join(f"{name} {path}"
                                        for name, path in limb_paths(skeleton).items()) + ".")
    lines.append("A skeleton, not a body surface: volume, clothing and anything hidden are "
                 "for the image model to invent.")
    return "\n".join(lines)


def skeleton_words(identifier: str, skeleton: dict) -> str:
    """A 3D skeleton in the subject frame (``lift``'s answer)."""
    inferred = set(skeleton.get("inferred") or ())
    parts = []
    for name in ("mid_hip",) + pose.NOTE_JOINTS + ("nose",):
        x, y, z = skeleton["joints"][name]
        parts.append(f"{name} {x:.2f},{y:.2f},{z:.2f}" + (" inferred" if name in inferred else ""))
    return (f"Skeleton {identifier}, estimated, in the subject frame (origin the mid-hip, +Y "
            "up, +X toward their own left, +Z out of the chest; torso = 1.0): "
            + "; ".join(parts) + ". " + description(skeleton) + " "
            + camera_words(skeleton["camera"]))


__all__ = ["ARM_POSES", "BODY", "CAMERAS", "DEFAULT_CAMERA", "FACINGS", "GeometryError",
           "HEADS", "LEANS", "LEG_POSES", "LIMBS", "PRESETS", "answer",
           "as_person", "basis", "camera", "camera_words", "description", "facing",
           "head_words", "lift",
           "limb", "limb_paths", "preset", "project_point", "projected", "repose",
           "skeleton_words", "turn"]
