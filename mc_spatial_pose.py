"""A 2D pose as the note keeps it: head direction, body, arms and legs.

docs/30-spatial.md §4. The pose model (RTMPose-m, body only) gives COCO's 17 points with
scores for each person; the note keeps 13 of them -- the neck (the mid-shoulder point),
shoulders, elbows, wrists, hips, knees and ankles -- the person's box, the head's direction
computed from the nose, eyes and ears (never stored as face points), a one-line
description computed from joint angles (Qwen does not write it), and the nearest and
farthest body parts from depth. At most :data:`MAX_IN_NOTE` people go in the note, left
to right by box; the rest stay in the sidecar and are counted.

Conventions (§3): coordinates are whole numbers 0--1000 across and down, origin top-left;
joint names use the **person's own** left and right (``l_wrist`` is their left wrist);
a direction says both (*facing image-left (their right)*). Everything is ``estimated``,
and a joint the model could not see is marked ``?``.
"""

from __future__ import annotations

import math

COCO = ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb",
        "l_wri", "r_wri", "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank")
"""COCO's 17 body points, in the model's order, named for the person's own side."""
INDEX = {name: number for number, name in enumerate(COCO)}

NOTE_JOINTS = ("neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri", "r_hip",
               "l_hip", "r_kne", "l_kne", "r_ank", "l_ank")
"""The 13 points a note keeps (§4)."""

SEEN = 0.3
"""A point scored below this is one the model could not see: ``?`` in the note."""
MAX_IN_NOTE = 4
SPREAD = 0.03
"""Depth closer than this across the body names no nearest or farthest part."""
SCALE = 1000

PARTS = {"head": "nose", "right hand": "r_wri", "left hand": "l_wri", "right foot": "r_ank",
         "left foot": "l_ank", "right knee": "r_kne", "left knee": "l_kne",
         "right elbow": "r_elb", "left elbow": "l_elb", "hips": "mid_hip"}
"""Body parts named for nearest and farthest, and the point each is read at."""


def _clip(value: float) -> float:
    return min(max(float(value), 0.0), float(SCALE))


def person(points, box=None, score: float = 1.0) -> dict:
    """A person as the sidecar keeps one: ``points`` 17 ``[x, y, score]`` in 0--1000,
    ``box`` ``[x1, y1, x2, y2]`` (made from the points when not given)."""
    cleaned = []
    for entry in list(points)[:len(COCO)]:
        x, y, s = (list(entry) + [0.0, 0.0, 0.0])[:3]
        cleaned.append([round(_clip(x), 1), round(_clip(y), 1), round(float(s), 3)])
    while len(cleaned) < len(COCO):
        cleaned.append([0.0, 0.0, 0.0])
    if box is None:
        seen = [(x, y) for x, y, s in cleaned if s >= SEEN] or [(x, y) for x, y, _ in cleaned]
        xs, ys = [x for x, _ in seen], [y for _, y in seen]
        pad_x, pad_y = (max(xs) - min(xs)) * 0.1, (max(ys) - min(ys)) * 0.1
        box = [min(xs) - pad_x, min(ys) - pad_y * 1.5, max(xs) + pad_x, max(ys) + pad_y]
    box = [int(round(_clip(value))) for value in list(box)[:4]]
    return {"box": box, "points": cleaned, "score": round(float(score), 3)}


def point(found: dict, name: str):
    """``(x, y, score)`` of a named point; ``neck`` and ``mid_hip`` are made from two."""
    points = found["points"]
    if name == "neck":
        a, b = points[INDEX["l_sho"]], points[INDEX["r_sho"]]
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2]))
    if name == "mid_hip":
        a, b = points[INDEX["l_hip"]], points[INDEX["r_hip"]]
        return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, min(a[2], b[2]))
    x, y, s = points[INDEX[name]]
    return (x, y, s)


def seen(found: dict, name: str) -> bool:
    return point(found, name)[2] >= SEEN


def ordered(people: list) -> list:
    """People numbered by box from left to right (§4)."""
    return sorted(people, key=lambda entry: (entry["box"][0] + entry["box"][2]) / 2)


def in_note(people: list) -> tuple:
    """Which people the note holds: ``(kept, left)``, each ``[(number, person)]`` in
    the left-to-right numbering. The note keeps the :data:`MAX_IN_NOTE` largest by
    box, so a figure far in the background never pushes the subject out (a crowd
    photo, checked against the real models on 2026-12-18)."""
    numbered = list(enumerate(ordered(people), 1))

    def area(entry):
        x1, y1, x2, y2 = entry[1]["box"]
        return max(x2 - x1, 0) * max(y2 - y1, 0)

    largest = {number for number, _ in sorted(numbered, key=lambda entry: (-area(entry),
                                                                          entry[0]))
               [:MAX_IN_NOTE]}
    return ([entry for entry in numbered if entry[0] in largest],
            [entry for entry in numbered if entry[0] not in largest])


def _and(numbers: list) -> str:
    words = [str(number) for number in numbers]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


# ------------------------------------------------------------------- head --

def head(found: dict) -> dict:
    """The head's direction, tilt and roll in coarse words, computed from the nose,
    eyes and ears: ``{"facing", "turn", "pitch", "roll", "words"}``.

    ``facing``: ``camera``, ``image-left``, ``image-right`` or ``away``; ``turn``:
    ``front``, ``three-quarter``, ``profile`` or ``back``."""
    nose, l_eye, r_eye = point(found, "nose"), point(found, "l_eye"), point(found, "r_eye")
    l_ear, r_ear = point(found, "l_ear"), point(found, "r_ear")
    eyes = [p for p in (l_eye, r_eye) if p[2] >= SEEN]
    ears = [p for p in (l_ear, r_ear) if p[2] >= SEEN]
    nose_seen = nose[2] >= SEEN
    result = {"facing": "camera", "turn": "front", "pitch": "level", "roll": "", "words": ""}
    if not nose_seen and not eyes:
        if ears:
            result.update(facing="away", turn="back")
        else:
            result.update(facing="", turn="")
            result["words"] = "Head: not seen."
            return result
    elif len(eyes) == 2 and nose_seen:
        mid_x = (l_eye[0] + r_eye[0]) / 2
        span = max(abs(l_eye[0] - r_eye[0]), math.hypot(l_eye[0] - r_eye[0],
                                                        l_eye[1] - r_eye[1]), 1.0)
        offset = (nose[0] - mid_x) / span
        if abs(offset) < 0.22 and len(ears) != 1:
            result["turn"] = "front"
        elif abs(offset) < 0.7:
            result["turn"] = "three-quarter"
        else:
            result["turn"] = "profile"
        if result["turn"] != "front":
            result["facing"] = "image-left" if offset < 0 else "image-right"
        elif len(ears) == 1:
            result.update(turn="three-quarter",
                          facing="image-left" if ears[0] is r_ear and r_ear[0] > nose[0]
                          else "image-right" if ears[0] is l_ear and l_ear[0] < nose[0]
                          else "camera")
    else:
        result["turn"] = "profile"
        reference = eyes[0] if eyes else (ears[0] if ears else None)
        if reference is not None and nose_seen:
            result["facing"] = "image-left" if nose[0] < reference[0] else "image-right"
        else:
            result["facing"] = "image-left" if (l_eye[2] >= SEEN or l_ear[2] >= SEEN) \
                else "image-right"
    # A person whose own left eye is on the image's left has their back to the camera
    # (or the points are mirrored): read as away when the nose is weak.
    if len(eyes) == 2 and l_eye[0] < r_eye[0] and nose[2] < 0.5:
        result.update(facing="away", turn="back")
    if nose_seen and (eyes or ears):
        level_y = sum(p[1] for p in (eyes + ears)) / len(eyes + ears)
        span = max(abs(l_eye[0] - r_eye[0]) if len(eyes) == 2 else 0.0,
                   abs(l_ear[0] - r_ear[0]) / 2 if len(ears) == 2 else 0.0,
                   _torso(found) * 0.12, 1.0)
        drop = (nose[1] - level_y) / span
        if drop > 1.1:
            result["pitch"] = "down"
        elif drop > 0.75:
            result["pitch"] = "slightly down"
        elif drop < -0.1:
            result["pitch"] = "up"
        elif drop < 0.2:
            result["pitch"] = "slightly up"
    if len(eyes) == 2:
        left, right = sorted((l_eye, r_eye), key=lambda p: p[0])
        angle = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
        if abs(angle) > 12:
            # Image y runs down: the eye on the image's right lower is a tilt toward
            # the image's right.
            result["roll"] = "tilted toward image-right" if angle > 0 else \
                "tilted toward image-left"
    result["words"] = head_words(result)
    return result


def _own_side(facing: str, turn: str) -> str:
    """``image-left`` as the person's own side: facing the camera, image-left is their
    right; with their back to it, their left."""
    if facing not in ("image-left", "image-right"):
        return ""
    image_left = facing == "image-left"
    if turn == "back":
        return "their left" if image_left else "their right"
    return "their right" if image_left else "their left"


def head_words(found: dict) -> str:
    facing, turn = found.get("facing"), found.get("turn")
    if not turn:
        return "Head: not seen."
    if facing == "away" or turn == "back":
        said = "Head: turned away from the camera"
    elif facing == "camera" or turn == "front":
        said = "Head: facing the camera, front"
    else:
        said = f"Head: facing {facing} ({_own_side(facing, turn)}), {turn}"
    extras = []
    if found.get("pitch") and found["pitch"] != "level":
        extras.append(f"tilted {found['pitch']}" if "slightly" not in found["pitch"]
                      else f"tilted {found['pitch']}")
    if found.get("roll"):
        extras.append(found["roll"])
    return said + (", " + ", ".join(extras) if extras else "") + "."


# ------------------------------------------------------------ description --

def _torso(found: dict) -> float:
    neck, hip = point(found, "neck"), point(found, "mid_hip")
    return max(math.hypot(neck[0] - hip[0], neck[1] - hip[1]), 1.0)


def _angle(a, b, c) -> float:
    """The angle at ``b`` between ``a`` and ``c``, in degrees, 180 for straight."""
    v1 = [a[i] - b[i] for i in range(len(b))]
    v2 = [c[i] - b[i] for i in range(len(b))]
    n1 = math.sqrt(sum(v * v for v in v1)) or 1.0
    n2 = math.sqrt(sum(v * v for v in v2)) or 1.0
    cosine = sum(v1[i] * v2[i] for i in range(len(v1))) / (n1 * n2)
    return math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))


def describe(joints: dict, *, torso: float = 0.0) -> str:
    """A pose in one line, from joint positions with **+y up** -- 2D (image y turned
    over) or 3D (the subject frame, §3). ``joints``: name → tuple; a joint that is
    missing was not seen."""
    def has(*names):
        return all(name in joints for name in names)

    def up(name):
        return joints[name][1]

    if not torso and has("neck", "mid_hip"):
        torso = math.dist(joints["neck"], joints["mid_hip"])
    torso = torso or 1.0
    whole: list = []
    legs = ""
    knees = []
    for side in ("r", "l"):
        if has(f"{side}_hip", f"{side}_kne", f"{side}_ank"):
            knees.append(_angle(joints[f"{side}_hip"], joints[f"{side}_kne"],
                                joints[f"{side}_ank"]))
    thighs_level = []
    for side in ("r", "l"):
        if has(f"{side}_hip", f"{side}_kne"):
            hip, knee = joints[f"{side}_hip"], joints[f"{side}_kne"]
            drop = up(f"{side}_hip") - up(f"{side}_kne")
            length = math.dist(hip, knee) or 1.0
            thighs_level.append(drop / length < 0.5)
    if knees:
        least = min(knees)
        if has("l_kne", "r_kne", "l_ank", "r_ank") and min(up("l_kne"), up("r_kne")) < \
                min(up("l_ank"), up("r_ank")) + 0.12 * torso and least < 110:
            legs = "kneeling"
        elif thighs_level and all(thighs_level) and least < 135:
            legs = "sitting"
        elif least < 100 and has("mid_hip") and all(
                up("mid_hip") - up(f"{s}_kne") < 0.45 * torso for s in ("r", "l")
                if f"{s}_kne" in joints):
            legs = "crouching"
        elif len(knees) == 2 and has("l_ank", "r_ank") and \
                math.hypot(joints["l_ank"][0] - joints["r_ank"][0],
                           (list(joints["l_ank"]) + [0, 0, 0])[2]
                           - (list(joints["r_ank"]) + [0, 0, 0])[2]) > 0.55 * torso and \
                max(knees) > 150 and least > 120:
            across = abs(joints["l_ank"][0] - joints["r_ank"][0])
            legs = "standing, legs apart" if across > 0.55 * torso and \
                abs(up("l_ank") - up("r_ank")) < 0.15 * torso else "walking or striding"
        else:
            legs = "standing"
    if legs:
        whole.append(legs)
    if legs.startswith("standing") and has("mid_hip", "l_ank", "r_ank"):
        centre = joints["mid_hip"][0]
        left_off = abs(joints["l_ank"][0] - centre)
        right_off = abs(joints["r_ank"][0] - centre)
        if abs(left_off - right_off) > 0.15 * torso:
            whole.append("weight on left leg" if left_off < right_off else
                         "weight on right leg")
    for side, label in (("r", "right"), ("l", "left")):
        sho, elb, wri = f"{side}_sho", f"{side}_elb", f"{side}_wri"
        if not has(sho, elb, wri):
            if has(sho, elb):
                whole.append(f"{label} arm {'raised' if up(elb) > up(sho) else 'down'}")
            continue
        bend = 180 - _angle(joints[sho], joints[elb], joints[wri])
        head_top = up("nose") + 0.25 * torso if has("nose") else up(sho) + 0.6 * torso
        if up(wri) > head_top:
            arm = f"{label} arm raised above head"
        elif up(wri) > up(sho) - 0.1 * torso:
            arm = f"{label} arm raised"
        elif has(f"{side}_hip") and up(wri) < up(sho) - 0.55 * torso and bend < 35 and \
                abs(joints[wri][0] - joints[f"{side}_hip"][0]) < 0.4 * torso:
            arm = f"{label} arm at side"
        elif has(f"{side}_hip") and bend > 45 and \
                math.dist(joints[wri], joints[f"{side}_hip"]) < 0.35 * torso:
            arm = f"{label} hand on hip"
        else:
            arm = f"{label} arm out" if abs(joints[wri][0] - joints[sho][0]) > 0.5 * torso \
                else f"{label} arm down"
        if bend >= 60 and "on hip" not in arm:
            arm += ", elbow bent"
        whole.append(arm)
    for side, label in (("r", "right"), ("l", "left")):
        if legs.startswith("standing") and has(f"{side}_hip", f"{side}_kne", f"{side}_ank"):
            bend = 180 - _angle(joints[f"{side}_hip"], joints[f"{side}_kne"],
                                joints[f"{side}_ank"])
            if bend >= 35:
                whole.append(f"{label} knee bent")
    return ", ".join(whole) + "." if whole else "pose unclear."


def joints_2d(found: dict) -> dict:
    """The seen joints of a person, +y up, for :func:`describe`."""
    names = list(COCO) + ["neck", "mid_hip"]
    joints = {}
    for name in names:
        x, y, s = point(found, name)
        if s >= SEEN:
            joints[name] = (x, -y, 0.0)
    return joints


# --------------------------------------------------------------- the note --

def _number(value: float) -> str:
    return str(int(round(value)))


def joints_line(found: dict) -> str:
    parts = []
    for name in NOTE_JOINTS:
        x, y, s = point(found, name)
        parts.append(f"{name} {_number(x)},{_number(y)}" + ("?" if s < SEEN else ""))
    return "Joints: " + "; ".join(parts) + "."


def depth_parts(found: dict, depth_at) -> str:
    """``Nearest: …; farthest: ….`` from ``depth_at(x, y)`` (0--1, 1 nearest), over the
    body parts that were seen, or ``""``."""
    if depth_at is None:
        return ""
    values = []
    for label, name in PARTS.items():
        x, y, s = point(found, name)
        if s < SEEN:
            continue
        try:
            value = float(depth_at(x, y))
        except Exception:
            continue
        if math.isfinite(value):
            values.append((value, label))
    if len(values) < 2:
        return ""
    values.sort()
    if values[-1][0] - values[0][0] < SPREAD:
        return "Every part at about the same depth."

    def group(edge):
        near = {label for value, label in values if abs(value - edge) <= SPREAD / 2}
        found = [label for label in PARTS if label in near]
        return " and ".join(found) if len(found) <= 2 else "most of the body"

    return f"Nearest: {group(values[-1][0])}; farthest: {group(values[0][0])}."


def person_block(found: dict, number: int, depth_at=None) -> str:
    box = ",".join(_number(value) for value in found["box"])
    lines = [f"Person {number}, box [{box}]:",
             describe(joints_2d(found), torso=_torso(found)), head(found)["words"]]
    if any(seen(found, name) for name in NOTE_JOINTS):
        lines.append(joints_line(found))
    near = depth_parts(found, depth_at)
    if near:
        lines[-1] += " " + near
    return "\n".join(lines)


def note_text(identifier: str, word: str, people: list, *, depth_at=None,
              current: bool = True, view: str = "") -> str:
    """The pose finding of §4: one block per person, at most :data:`MAX_IN_NOTE`
    (:func:`in_note`)."""
    mark = f"(view {view})" if view else ("(current)" if current else "")
    head_line = f"Pose {identifier} {mark} of {word or 'the picture'}, estimated.".replace(
        "  ", " ")
    if not people:
        return head_line + " No person was found in the picture."
    blocks = [head_line]
    kept, left = in_note(people)
    for number, found in kept:
        blocks.append(person_block(found, number, depth_at))
    if left:
        extra = len(left)
        blocks.append(f"{extra} more {'person' if extra == 1 else 'people'} in the sidecar: "
                      f"{_and([number for number, _ in left])}.")
    return "\n".join(blocks)


def short_line(identifier: str, word: str, people: list, superseded_by: str) -> str:
    """What an older pose finding is shortened to (§6.6)."""
    count = len(people)
    return (f"Pose {identifier} of {word or 'the picture'}, estimated: {count} "
            f"{'person' if count == 1 else 'people'}; superseded by {superseded_by}.")


def detail(found: dict, number: int) -> str:
    """All 17 points of one person with their scores (``pose_detail``)."""
    box = ",".join(_number(value) for value in found["box"])
    points = "; ".join(f"{name} {_number(x)},{_number(y)} ({s:.2f})"
                       for name, (x, y, s) in zip(COCO, found["points"]))
    return f"Person {number}, box [{box}], points with scores: {points}."


__all__ = ["COCO", "INDEX", "MAX_IN_NOTE", "NOTE_JOINTS", "SEEN", "depth_parts", "describe",
           "detail", "head", "head_words", "in_note", "joints_2d", "joints_line", "note_text",
           "ordered", "person", "person_block", "point", "seen", "short_line"]
