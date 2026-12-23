"""Lift, turn, limb, presets, camera and lens (docs/30-spatial.md §7, §8).

"Qwen never computes geometry": every op answers the new coordinates, computed here.
"""

from __future__ import annotations

import math
import time

import pytest

import mc_spatial_geometry as geometry
from test_spatial_formats import POINTS, standing


@pytest.fixture
def skeleton():
    return geometry.lift(standing(), depth_at=lambda x, y: 0.5)


def test_the_lift_lies_on_the_original_pose(skeleton):
    original = standing()
    projected = geometry.as_person(skeleton)
    for index, (x, y, _score) in enumerate(original["points"]):
        px, py, _ = projected["points"][index]
        assert math.hypot(px - x, py - y) < 40  # one scale and shift for the whole body


def test_the_subject_frame_is_up_their_left_and_out_of_the_chest(skeleton):
    joints = skeleton["joints"]
    assert joints["neck"][1] > 0.8  # +Y up the spine, torso = 1.0
    assert joints["l_sho"][0] > 0 > joints["r_sho"][0]  # +X toward their own left
    assert joints["nose"][2] >= 0  # +Z out of the chest
    assert skeleton["camera"]["yaw"] == pytest.approx(0, abs=5)


def test_a_hidden_joint_is_inferred(skeleton):
    lifted = geometry.lift(standing(hidden=("l_wri",)))
    assert "l_wri" in lifted["inferred"]


def test_turn_45_to_their_left_moves_the_chest_toward_plus_x(skeleton):
    turned, notes = geometry.turn(skeleton, "body", 45)
    assert geometry._body_yaw(turned["joints"]) == pytest.approx(45, abs=2)
    assert not notes
    # The camera did not move.
    assert turned["camera"] == skeleton["camera"]
    assert "image-right (their left)" in geometry.facing(turned)


def test_a_turn_beyond_its_limit_is_refused_with_the_limit(skeleton):
    with pytest.raises(geometry.GeometryError, match="from 0 to 180"):
        geometry.turn(skeleton, "body", 200)


def test_a_head_turn_is_clamped_and_said(skeleton):
    _turned, notes = geometry.turn(skeleton, "head", 120)
    assert notes == ["the head stopped at 80°"]


def test_a_limb_keeps_its_bones_and_its_human_range(skeleton):
    raised, _ = geometry.limb(skeleton, "l_arm", "raise", 90)
    before = skeleton["joints"]
    after = raised["joints"]
    for a, b in (("l_sho", "l_elb"), ("l_elb", "l_wri")):
        assert math.dist(after[a], after[b]) == pytest.approx(math.dist(before[a], before[b]),
                                                              rel=1e-3)
    assert after["l_elb"][1] > before["l_elb"][1]
    _bent, notes = geometry.limb(skeleton, "r_arm", "bend", 400)
    assert notes == ["the elbow stopped at 150°"]


@pytest.mark.parametrize("name, said", [("sitting", "sitting"), ("kneeling", "kneeling"),
                                        ("walking", "walking"),
                                        ("hands_on_hips", "hand on hip"),
                                        ("t_pose", "right arm raised")])
def test_presets_are_built_from_the_skeletons_own_bones(skeleton, name, said):
    made, _ = geometry.preset(skeleton, name)
    assert said in geometry.description(made)
    assert math.dist(made["joints"]["l_hip"], made["joints"]["l_kne"]) == pytest.approx(
        math.dist(skeleton["joints"]["l_hip"], skeleton["joints"]["l_kne"]), rel=1e-3)


def test_orbit_moves_the_camera_and_leaves_the_subject(skeleton):
    moved, _ = geometry.camera(skeleton, {"orbit": [90, 0]})
    assert moved["joints"] == skeleton["joints"]
    assert moved["camera"]["yaw"] == pytest.approx(skeleton["camera"]["yaw"] + 90)
    assert "profile" in geometry.facing(moved)


def test_camera_changes_are_relative_unless_said(skeleton):
    once, _ = geometry.camera(skeleton, {"fov": 10})
    assert once["camera"]["fov"] == pytest.approx(50)
    set_, _ = geometry.camera(skeleton, {"fov": 90, "relative": False})
    assert set_["camera"]["fov"] == pytest.approx(90)


@pytest.mark.parametrize("changes, said", [({"orbit": [0, -95]}, "pitch"),
                                           ({"fov": 170, "relative": False}, "fov"),
                                           ({"distance": 12, "relative": False}, "distance"),
                                           ({"target": "elbowpit"}, "landmark")])
def test_camera_limits_are_said(skeleton, changes, said):
    with pytest.raises(geometry.GeometryError, match=said):
        geometry.camera(skeleton, changes)


def test_a_closer_camera_makes_the_person_bigger(skeleton):
    near, _ = geometry.camera(skeleton, {"distance": -1.5})

    def height(of):  # the joints themselves: the box is clipped to the picture
        points = geometry.projected(of)
        return points["r_ank"][1] - points["nose"][1]

    assert height(near) > height(skeleton) * 1.2


def test_a_low_camera_looks_up(skeleton):
    low, _ = geometry.camera(skeleton, {"height": "knee", "orbit": [0, -20]})
    assert low["camera"]["pitch"] < 0


def test_fisheye_limbs_are_beziers_and_perspective_limbs_straight(skeleton):
    straight = geometry.limb_paths(skeleton)
    assert "Q" not in straight["r_arm"] and straight["r_arm"].count("L") == 2
    wide, _ = geometry.camera(skeleton, {"projection": "fisheye", "fov": 180,
                                         "relative": False, "fisheye_k": [0.05, 0, 0, 0]})
    curved = geometry.limb_paths(wide)
    assert curved["r_arm"].count("Q") == 2


def test_fisheye_matches_opencvs_equidistant_model():
    cv2 = pytest.importorskip("cv2")
    import numpy

    camera = dict(geometry.DEFAULT_CAMERA, projection="fisheye", fov=150,
                  k=[0.02, -0.01, 0.0, 0.0])
    joints = {"mid_hip": [0, 0, 0], "neck": [0, 1, 0], "l_sho": [0.4, 1, 0],
              "l_hip": [0.2, 0, 0], "r_hip": [-0.2, 0, 0], "r_sho": [-0.4, 1, 0],
              "l_kne": [0.2, -0.9, 0], "r_kne": [-0.2, -0.9, 0], "l_ank": [0.2, -1.7, 0],
              "r_ank": [-0.2, -1.7, 0], "nose": [0, 1.4, 0.2]}
    frame_basis = geometry.basis(joints, camera)
    position, right, up, forward = frame_basis
    focal = geometry._focal(camera)
    for point in joints.values():
        relative = numpy.subtract(point, position)
        camera_point = numpy.array([[[relative @ right, -(relative @ up), relative @ forward]]],
                                   dtype=numpy.float64)
        image, _ = cv2.fisheye.projectPoints(camera_point, numpy.zeros(3), numpy.zeros(3),
                                             numpy.array([[focal, 0, 0], [0, focal, 0],
                                                          [0, 0, 1]], dtype=numpy.float64),
                                             numpy.array(camera["k"], dtype=numpy.float64))
        u, v, _behind = geometry.project_point(point, frame_basis, camera)
        assert (u, v) == pytest.approx(tuple(image[0][0]), abs=1e-6)


def test_every_answer_has_the_id_the_description_the_joints_and_the_box(skeleton):
    turned, notes = geometry.turn(skeleton, "body", 45)
    text = geometry.answer("v2", "v1", "turned the body 45° toward their own left", turned,
                           notes)
    assert text.startswith("Version v2 (from v1), estimated:")
    assert "Joints: neck" in text and "Box [" in text and "Camera: orbit" in text
    assert "not a body surface" in text


def test_a_geometry_operation_is_quick(skeleton):
    started = time.perf_counter()
    turned, _ = geometry.turn(skeleton, "body", 30)
    moved, _ = geometry.camera(turned, {"orbit": [20, -10]})
    geometry.answer("v2", "v1", "x", moved)
    assert time.perf_counter() - started < 0.2  # §14's 20 ms, with room for CI


def test_the_lift_words_name_the_frame(skeleton):
    words = geometry.skeleton_words("s1", skeleton)
    assert "+X toward their own left" in words and "torso = 1.0" in words
    assert POINTS


# ------------------------------------------------- a new pose, said at once (§16) --

def straight(joints, chain):
    a, b, c = (joints[name] for name in chain)
    return geometry._angle_between(geometry._sub(b, a), geometry._sub(c, b)) < 5


def test_an_arm_raised_straight_up_is_straight_and_up(skeleton):
    """2026-12-23: raised by degrees, it kept its bent elbow and took three tries."""
    made, said, notes = geometry.repose(skeleton, {"right_arm": "raised straight up"})
    joints = made["joints"]
    assert straight(joints, geometry.LIMBS["r_arm"])
    assert joints["r_wri"][1] > joints["r_sho"][1] + 1.0 and joints["r_wri"][1] > \
        joints["nose"][1]
    assert joints["l_wri"] == skeleton["joints"]["l_wri"], "the other arm as it was"
    assert "Right arm: raised straight up." in said and notes == []


@pytest.mark.parametrize("name", list(geometry.FACINGS))
def test_the_body_ends_facing_where_it_was_asked_to(skeleton, name):
    made, said, _notes = geometry.repose(skeleton, {"facing": name, "head": "ahead"})
    words = geometry.facing(made)
    expected = {"the camera": "facing the camera", "back to the camera": "back to the camera"}.get(name)
    if expected:
        assert words == expected
    else:
        side, how = name.split(", ")
        assert words.startswith(f"facing {side} (")
        assert ("profile" in words) == (how == "profile")
        assert ("back half turned" in words) == (how == "back half turned")
    assert said[0] == f"Body: {words}."
    # The head goes with it: never a face at the camera on a body turned away.
    assert ("facing the camera" in geometry.head_words(made)) == (name == "the camera")


@pytest.mark.parametrize("name", list(geometry.FACINGS))
def test_it_ends_there_however_they_stood(skeleton, name):
    first, _said, _notes = geometry.repose(skeleton, {"turn": "toward their own left", "degrees": 73})
    made, _said, _notes = geometry.repose(first, {"facing": name})
    straight_there, _said, _notes = geometry.repose(skeleton, {"facing": name})
    assert geometry.facing(made) == geometry.facing(straight_there)


def test_a_profile_shows_the_side_the_question_says_it_does(skeleton):
    for name, near, far in (("image-left, profile", "l_sho", "r_sho"),
                            ("image-right, profile", "r_sho", "l_sho")):
        made, _said, _notes = geometry.repose(skeleton, {"facing": name})
        yaw = made["camera"]["yaw"]
        toward = {side: geometry._rotate(made["joints"][side], [0.0, 1.0, 0.0], -yaw)[2]
                  for side in (near, far)}
        assert toward[near] > toward[far] + 0.2


@pytest.mark.parametrize("stands, way, by, ends", [
    ("the camera", "toward their own left", 45, "facing image-right (their left), three-quarter"),
    ("the camera", "toward their own right", 45, "facing image-left (their right), three-quarter"),
    ("the camera", "toward image-left", 45, "facing image-left (their right), three-quarter"),
    ("image-left, three-quarter", "toward their own left", 90,
     "facing image-right (their left), three-quarter"),
    ("back to the camera", "toward their own left", 90, "facing image-left (their right), profile"),
    ("back to the camera", "toward image-right", 90, "facing image-right (their left), profile"),
    ("the camera", "toward their own left", 180, "back to the camera")])
def test_a_turn_by_degrees_goes_the_way_its_words_say(skeleton, stands, way, by, ends):
    """2026-12-23, on the real model: "turned 90 degrees to her own left" was given a sign,
    or a facing beside it, and she ended turned the other way."""
    stood, _said, _notes = geometry.repose(skeleton, {"facing": stands})
    made, _said, _notes = geometry.repose(stood, {"turn": way, "degrees": by,
                                                  "facing": "image-left, profile"})
    assert geometry.facing(made) == ends, "the degrees stand over a facing beside them"


def test_a_head_cannot_turn_past_the_shoulders(skeleton):
    made, _said, notes = geometry.repose(skeleton, {"facing": "back to the camera", "head": "camera"})
    assert notes == ["the head stopped at 80°"]
    assert "facing the camera" not in geometry.head_words(made)


@pytest.mark.parametrize("which, poses", [("left_arm", geometry.ARM_POSES),
                                          ("right_arm", geometry.ARM_POSES),
                                          ("left_leg", geometry.LEG_POSES),
                                          ("right_leg", geometry.LEG_POSES)])
def test_every_position_keeps_the_bones_and_is_said_in_its_own_words(skeleton, which, poses):
    chain = geometry.LIMBS[which[0] + "_" + which.split("_")[1]]
    for name in poses:
        made, said, _notes = geometry.repose(skeleton, {which: name,
                                                        "facing": "image-left, three-quarter"})
        for bone in zip(chain, chain[1:]):
            assert math.dist(made["joints"][bone[0]], made["joints"][bone[1]]) == \
                pytest.approx(geometry._length(bone), abs=0.01)
        words = which.replace("_", " ")
        assert f"{words.capitalize()}: {name}." in said
        assert f"{words}: {name}" in geometry.description(made)
        assert f"{words}: {name}" in geometry.pose.person_block(geometry.as_person(made), 1)


def test_left_and_right_are_mirrors(skeleton):
    for name in geometry.ARM_POSES:
        made, _said, _notes = geometry.repose(skeleton, {
            "stance": "standing", "facing": "the camera", "left_arm": name, "right_arm": name})
        yaw = geometry._body_yaw(made["joints"])
        reach = {side: geometry._rotate(geometry._sub(made["joints"][f"{side}_wri"],
                                                      made["joints"][f"{side}_sho"]),
                                        [0.0, 1.0, 0.0], -yaw) for side in ("l", "r")}
        assert reach["l"][0] == pytest.approx(-reach["r"][0], abs=0.01)
        assert reach["l"][1:] == pytest.approx(reach["r"][1:], abs=0.01)


def test_a_hand_raised_past_the_edge_brings_the_whole_person_back_in(skeleton):
    top = min(y for _x, y, _b in geometry.projected(skeleton).values())
    skeleton["frame"] = dict(skeleton["frame"], ov=skeleton["frame"]["ov"] - top + 5)
    assert all(0 <= y <= 1000 for _x, y, _b in geometry.projected(skeleton).values())
    made, _said, _notes = geometry.repose(skeleton, {"right_arm": "raised straight up"})
    assert all(0 <= x <= 1000 and 0 <= y <= 1000
               for x, y, _behind in geometry.projected(made).values())
    # One the picture crops stays cropped: a portrait is not made a whole figure.
    skeleton["frame"] = dict(skeleton["frame"], ov=skeleton["frame"]["ov"] + 600)
    made, _said, _notes = geometry.repose(skeleton, {"right_arm": "raised straight up"})
    assert made["frame"] == skeleton["frame"]


def test_a_camera_from_above_still_sees_a_front(skeleton):
    made, said, _notes = geometry.repose(skeleton, {"facing": "the camera", "camera": "overhead"})
    assert geometry.facing(made) == "facing the camera" and "Camera: overhead." in said


def test_a_stance_with_a_limb_of_its_own(skeleton):
    made, said, _notes = geometry.repose(skeleton, {"stance": "arms_crossed",
                                                    "left_arm": "raised, elbow bent"})
    assert "Stance: arms crossed." in said
    words = geometry.description(made)
    assert "right arm: crossed over the chest" in words
    assert "left arm: raised, elbow bent" in words and words.count("left arm") == 1


def test_nothing_to_change_and_a_word_unknown_are_refused(skeleton):
    with pytest.raises(geometry.GeometryError, match="Nothing was changed"):
        geometry.repose(skeleton, {"facing": "keep", "turn": "no", "degrees": 90})
    with pytest.raises(geometry.GeometryError, match="facing is keep or one of"):
        geometry.repose(skeleton, {"facing": "sideways"})
