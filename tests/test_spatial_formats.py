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


class TestDepthByPart:
    """Depth at a limb's level (2026-12-18: "i was hoping for depth detail at a limb level.
    so body, head, and limbs ... it should go into the notes, not the sidecar")."""

    @staticmethod
    def line(person, depth_at):
        return [line for line in pose.person_block(person, 1, depth_at=depth_at).splitlines()
                if line.startswith("Depth by part:")]

    def test_the_head_the_torso_and_each_segment_are_read_with_the_nearest_and_farthest(self):
        # Nearer up the picture: the raised right forearm nearest, the shins farthest.
        [line] = self.line(standing(), lambda x, y: 0.9 - 0.6 * y / 1000)
        assert line.startswith("Depth by part: head .81; torso .68 (shoulders nearer than hips);")
        assert "right arm: upper .79, forearm .84;" in line
        assert "left arm: upper .73, forearm .68;" in line
        # Along a shin this slope is .036 from end to end: below ENDS, so nothing is said.
        assert "right leg: thigh .54, shin .42;" in line
        assert line.endswith("Nearest: right forearm; farthest: right shin and left shin.")

    def test_a_segment_says_which_end_is_nearer_not_how_it_moves(self):
        # Steeply nearer down the picture: every leg's foot end nearer, none "kicked".
        [line] = self.line(standing(), lambda x, y: 0.1 + 0.8 * y / 1000)
        assert "right leg: thigh .58 (knee end nearer), shin .74 (foot end nearer)" in line
        assert "toward the camera" not in line and "away from the camera" not in line
        assert "(hips nearer than shoulders)" in line

    def test_a_body_at_one_depth_names_no_nearest_part(self):
        [line] = self.line(standing(), lambda x, y: 0.5)
        assert "(" not in line
        assert line.endswith("Every part at about the same depth.")

    def test_a_forearm_reaching_toward_the_camera_has_its_hand_end_nearer(self):
        # The right wrist at (240, 60): nearer the closer to it.
        def depth_at(x, y):
            return 0.4 + 0.5 * max(0.0, 1 - ((x - 240) ** 2 + (y - 60) ** 2) ** 0.5 / 100)

        [line] = self.line(standing(), depth_at)
        right_arm = line.split("right arm: ")[1].split(";")[0]
        assert right_arm.split(", forearm ")[1].endswith("(hand end nearer)")
        assert "Nearest: right forearm;" in line

    def test_a_nose_on_the_heads_outline_does_not_read_the_background(self):
        """In profile the nose is the head's edge: through the real models it read .27
        where the rest of the head read .83 (a catcher, 2026-12-18)."""
        def depth_at(x, y):
            return 0.2 if abs(x - 300) < 4 and abs(y - 150) < 4 else 0.8

        [line] = self.line(standing(), depth_at)
        assert line.startswith("Depth by part: head .8;")

    def test_a_head_with_one_point_seen_is_not_read(self):
        lone = standing(hidden=("nose", "l_eye", "r_eye", "l_ear"))
        [line] = self.line(lone, lambda x, y: 0.5)
        assert line.startswith("Depth by part: torso .5;")

    def test_which_side_of_the_torso_is_nearer_is_the_persons_own(self):
        # Their right shoulder and hip are on the image's left (x 250-270).
        [line] = self.line(standing(), lambda x, y: 0.8 if x < 300 else 0.5)
        assert "torso .8 (their right side nearer)" in line or \
            "(their right side nearer)" in line.split(";")[1]

    def test_a_forearm_over_the_chest_lies_across_the_body(self):
        crossed = dict(POINTS, r_elb=(260, 380), r_wri=(330, 300))
        [line] = self.line(standing(crossed), lambda x, y: 0.5)
        assert "right arm: upper .5, forearm .5 (across the body)" in line

    def test_a_segment_with_an_end_not_seen_is_marked_and_a_limb_with_none_is_not_seen(self):
        [line] = self.line(standing(hidden=("l_wri",)), lambda x, y: 0.5)
        assert "left arm: upper .5, forearm ?" in line
        [line] = self.line(standing(hidden=("r_elb", "r_wri")), lambda x, y: 0.5)
        assert "right arm not seen" in line

    def test_a_person_too_small_for_limbs_has_the_head_and_torso_alone(self):
        small = standing({name: (x // 8 + 400, y // 8 + 400) for name, (x, y) in POINTS.items()})
        [line] = self.line(small, lambda x, y: 0.5)
        assert line.startswith("Depth by part: head .5; torso .5.")
        assert "arm" not in line and "leg" not in line
        assert "Too small in the picture to read the limbs one by one." in line

    def test_without_depth_there_is_no_line(self):
        assert not self.line(standing(), None)
        assert pose.depth_by_part(standing(), lambda x, y: float("nan")) == ""


class TestPartBoxes:
    """A layout's people each with "a box for the head, body, and limbs" (2026-12-18),
    measured from the pose when deep vision found them."""

    @staticmethod
    def inside(box, outer):
        return outer[0] <= box[0] < box[2] <= outer[2] and outer[1] <= box[1] < box[3] <= outer[3]

    def test_every_part_seen_has_a_box_inside_the_persons_box_in_the_layouts_order(self):
        found = standing()
        parts = pose.part_boxes(found)
        assert tuple(parts) == ("head", "body", "left arm", "right arm", "left leg", "right leg")
        assert all(self.inside(box, found["box"]) for box in parts.values())

    def test_the_head_goes_round_the_face_above_the_body(self):
        parts = pose.part_boxes(standing())
        head, body = parts["head"], parts["body"]
        for name in pose.FACE:
            x, y = POINTS[name]
            assert head[0] < x < head[2] and head[1] < y < head[3], name
        assert head[1] < body[1] and head[3] < body[3]

    def test_the_body_runs_from_the_shoulders_to_the_hips(self):
        body = pose.part_boxes(standing())["body"]
        assert body[1] < 230 and body[3] > 500

    def test_an_arm_reaches_past_the_wrist_for_the_hand(self):
        parts = pose.part_boxes(standing())
        assert parts["right arm"][1] < POINTS["r_wri"][1], "the raised arm's hand above it"
        assert parts["left arm"][3] > POINTS["l_wri"][1] + 40, "the hanging arm's hand below"
        assert parts["left leg"][3] > POINTS["l_ank"][1]

    def test_without_the_wrist_the_arm_stops_round_the_elbow(self):
        whole = pose.part_boxes(standing())["left arm"]
        cut = pose.part_boxes(standing(hidden=("l_wri",)))["left arm"]
        assert cut[3] < POINTS["l_wri"][1] < whole[3]

    def test_a_part_with_fewer_than_two_points_seen_has_none(self):
        parts = pose.part_boxes(standing(hidden=("l_elb", "l_wri", "nose", "l_eye", "r_eye",
                                                 "l_ear")))
        assert "left arm" not in parts and "head" not in parts
        assert {"body", "right arm", "left leg", "right leg"} <= set(parts)

    def test_a_body_whose_hips_were_not_seen_goes_a_torso_down_from_the_shoulders(self):
        body = pose.part_boxes(standing(hidden=("l_hip", "r_hip")))["body"]
        assert body[1] < 230 < body[3] - 100

    @pytest.mark.parametrize("aspect", [2 / 3, 1.0, 1.5])
    def test_a_box_stands_as_far_off_down_as_across_whatever_the_pictures_shape(self, aspect):
        head = pose.part_boxes(standing(), aspect)["head"]
        in_pixels = (head[2] - head[0]) * aspect / (head[3] - head[1])
        assert in_pixels == pytest.approx(0.72, abs=0.03)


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
