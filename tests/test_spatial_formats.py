"""The spatial sidecar and the pose as the note keeps it (docs/30-spatial.md §4, §5).

"I want to keep the pose of the characters in the image notes ... I mainly want head
direction, body, arms, and legs. So, yes, lets keep the notes with only the necessary
info." (2026-12-18). And of the raw depth array: "if it never changes, im okay to put it
on SSD".
"""

from __future__ import annotations

import numpy
import pytest

import mc_llm_paths
import mc_spatial_pose as pose
import mc_spatial_store as store


@pytest.fixture
def sidecar(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    store.reset()
    yield tmp_path / store.DIRNAME
    store.reset()


RECORD = "Ada/0123abcd.jpg"

POINTS = {"nose": (300, 150), "l_eye": (310, 140), "r_eye": (290, 140), "l_ear": (322, 145),
          "r_ear": (278, 145), "l_sho": (350, 230), "r_sho": (250, 230), "l_elb": (360, 330),
          "r_elb": (230, 150), "l_wri": (362, 420), "r_wri": (240, 60), "l_hip": (330, 500),
          "r_hip": (270, 500), "l_kne": (335, 700), "r_kne": (268, 700), "l_ank": (338, 900),
          "r_ank": (265, 900)}


def standing(points=POINTS, hidden=(), shift=0):
    return pose.person([[points[name][0] + shift, points[name][1],
                         0.1 if name in hidden else 0.9] for name in pose.COCO])


# ------------------------------------------------------------- the store --

def test_items_are_numbered_by_kind_and_kept_in_the_pictures_folder(sidecar):
    first = store.add(RECORD, store.POSE, {"people": []}, active=True)
    second = store.add(RECORD, store.POSE, {"people": []})
    depth = store.add(RECORD, store.DEPTH, {"shape": [4, 4]}, active=True)
    assert (first, second, depth) == ("p1", "p2", "d1")
    assert store.active(RECORD, "pose") == "p1"
    assert (sidecar / store.key_of(RECORD) / store.INDEX).is_file()
    # The folder is named by the record's hash: no name or path of the picture in it.
    assert "Ada" not in store.key_of(RECORD)


def test_an_edited_map_is_a_version_of_its_parent(sidecar):
    store.add(RECORD, store.MAP, {}, active=True)
    assert store.add(RECORD, store.MAP, {}, parent="m1") == "m1.e1"
    assert store.add(RECORD, store.MAP, {}, parent="m1.e1") == "m1.e2"
    assert store.valid_id("m1.e2") and not store.valid_id("../x")


def test_a_new_active_pose_marks_what_was_made_from_the_old_one_outdated(sidecar):
    store.add(RECORD, store.POSE, {}, active=True)
    store.add(RECORD, store.POSE, {})
    skeleton = store.add(RECORD, store.SKELETON, {}, made_from={"pose": "p1"})
    view = store.add(RECORD, store.VIEW, {}, made_from={"pose": "p1"})
    untouched = store.add(RECORD, store.VIEW, {}, made_from={"pose": "p2"})
    assert set(store.make_active(RECORD, "p2")) == {skeleton, view}
    assert store.item(RECORD, skeleton)["state"] == store.OUTDATED
    assert store.item(RECORD, untouched)["state"] == ""
    # Nothing is deleted silently.
    assert len(store.items(RECORD)) == 5


def test_the_raw_depth_is_written_once_and_never_changed(sidecar):
    array = numpy.linspace(0, 1, 12, dtype=numpy.float32).reshape(3, 4)
    store.save_depth(RECORD, "d1", array)
    with pytest.raises(store.StoreError):
        store.save_depth(RECORD, "d1", array * 0)
    store.reset()
    read = store.load_depth(RECORD, "d1")
    assert read.dtype == numpy.float32 and numpy.allclose(read, array)
    assert (sidecar / store.key_of(RECORD) / "depth-d1.npz").is_file()


def test_ram_holds_at_most_eight_depth_arrays(sidecar):
    for number in range(1, 11):
        store.save_depth(f"pic{number}.jpg", "d1", numpy.zeros((2, 2)))
    assert len(store._arrays) == store.RAM_ARRAYS
    # The oldest went from RAM, not from the drive.
    assert store.load_depth("pic1.jpg", "d1") is not None


def test_deleting_a_pictures_spatial_data_takes_its_arrays(sidecar):
    store.add(RECORD, store.DEPTH, {})
    store.save_depth(RECORD, "d1", numpy.zeros((2, 2)))
    assert store.delete(RECORD)
    assert store.load_depth(RECORD, "d1") is None
    assert not store.exists(RECORD)


# --------------------------------------------------------------- the pose --

def test_the_note_keeps_thirteen_joints_the_box_head_and_a_computed_description():
    text = pose.note_text("p2", "@image.3", [standing()])
    assert text.startswith("Pose p2 (current) of @image.3, estimated.")
    assert "Person 1, box [" in text
    assert "standing, right arm raised above head, left arm at side." in text
    assert "Head: facing the camera, front." in text
    joints = text.split("Joints: ")[1]
    assert joints.count(";") == 12
    # Face, hands and feet are not in the note.
    for name in ("nose", "eye", "ear"):
        assert name not in joints


def test_a_joint_the_model_could_not_see_is_marked():
    text = pose.note_text("p1", "@image.1", [standing(hidden=("l_wri",))])
    assert "l_wri 362,420?" in text


def test_left_and_right_are_the_persons_own():
    # Facing the camera, the nose toward the image's left is a turn to their right.
    turned = dict(POINTS, nose=(293, 150))
    found = pose.head(standing(turned))
    assert found["facing"] == "image-left" and found["turn"] == "three-quarter"
    assert "facing image-left (their right)" in found["words"]


def test_a_head_seen_from_behind_reads_as_turned_away():
    found = pose.head(standing(hidden=("nose", "l_eye", "r_eye")))
    assert found["turn"] == "back"


def test_nearest_and_farthest_come_from_depth_and_ties_name_nothing():
    person = standing()
    text = pose.person_block(person, 1, depth_at=lambda x, y: 0.9 if y < 100 else
                             (0.1 if y > 850 else 0.5))
    assert "Nearest: right hand; farthest: right foot and left foot." in text
    flat = pose.person_block(person, 1, depth_at=lambda x, y: 0.5)
    assert "about the same depth" in flat


def test_at_most_four_people_go_in_the_note_left_to_right():
    people = [standing(shift=shift) for shift in (400, -200, 0, 200, 600)]
    text = pose.note_text("p1", "@image.1", people)
    assert text.count("Person ") == 4
    assert "1 more person in the sidecar: " in text
    boxes = [int(line.split("box [")[1].split(",")[0]) for line in text.splitlines()
             if line.startswith("Person")]
    assert boxes == sorted(boxes)


def test_the_note_keeps_the_largest_people_and_names_the_rest():
    """A crowd photo through the real models put a speck in the background first and
    the subject's companions in the sidecar."""
    people = [standing(shift=shift) for shift in (-300, -150, 0, 150, 300, 450)]
    small = [dict(people[0], box=[10, 100, 30, 160]), dict(people[3], box=[460, 100, 480, 160])]
    text = pose.note_text("p1", "@image.1", [small[0], people[1], people[2], small[1],
                                             people[4], people[5]])
    numbers = [line.split(",")[0] for line in text.splitlines() if line.startswith("Person")]
    assert numbers == ["Person 2", "Person 3", "Person 5", "Person 6"]
    assert text.endswith("2 more people in the sidecar: 1 and 4.")


def test_a_person_with_no_joint_seen_gets_no_joints_line():
    unclear = standing(hidden=tuple(pose.COCO))
    block = pose.person_block(unclear, 3)
    assert block.splitlines()[0].startswith("Person 3, box [")
    assert "Joints:" not in block and "pose unclear." in block
    assert "Joints:" in pose.person_block(standing(), 1)


def test_a_picture_with_no_person_says_so():
    assert "No person was found" in pose.note_text("p1", "@image.1", [])


def test_poses_are_described_from_their_angles():
    sitting = dict(POINTS, l_kne=(420, 520), r_kne=(360, 520), l_ank=(425, 720),
                   r_ank=(365, 720))
    assert pose.describe(pose.joints_2d(standing(sitting))).startswith("sitting")
    hands = dict(POINTS, r_elb=(170, 370), r_wri=(262, 480), l_elb=(430, 370),
                 l_wri=(338, 480))
    said = pose.describe(pose.joints_2d(standing(hands)))
    assert "right hand on hip" in said and "left hand on hip" in said
