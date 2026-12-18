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
