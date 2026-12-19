"""Enhanced deep vision inside ``@deepvision``: the switch, one message's spatial work, the
notes it grows and the rounds it runs in (docs/30-spatial.md §4, §6.6, §7, §9, §9.1).

"I should be able to say @deepvision and the LLM uses all these tools to build the
enhanced image notes context. The LLM uses that context to create prompts, either normal
or bbox ... I want the enhanced deepvision to be capable of being toggled on and off. When
on, we get all these new tools available and applied, but when off, things should work
like how they do now." -- "I want the switch to be for all thread in conversation+"
(2026-12-18).

The worker is stood in for (``Runtime``): these hold what is done with its answers. The
worker itself is ``tests/test_spatial_runtime.py``'s.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import mc_llm_deep_vision as deep
import mc_llm_paths
import mc_llm_picture_notes as notes
import mc_plus
import mc_spatial_pose as pose
import mc_spatial_store as store
import mc_spatial_tools as tools
from prompt_master.chat.history import ASSISTANT, USER, Message
from test_spatial_depth import scene
from test_spatial_formats import standing

RECORD = "Ada/0123abcd.jpg"


@pytest.fixture
def sidecar(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    store.reset()
    notes.reset()
    yield tmp_path
    store.reset()
    notes.reset()


class SpatialRuntimeError(RuntimeError):
    """Named as the runtime's own, which is how a session knows the worker failed."""


class Runtime:
    """The worker's answers: one standing person, and a room with a floor and a wall."""

    def __init__(self, people=1, fail=""):
        self.calls = []
        self.people = people
        self.fail = fail

    def pose(self, source, settings=None):
        self.calls.append("pose")
        if self.fail:
            raise SpatialRuntimeError(self.fail)
        found = [standing(shift=300 * number) for number in range(self.people)]
        return {"people": [{"box": person["box"], "score": 0.9, "points": person["points"]}
                           for person in found],
                "device": "CPU", "elapsed_ms": 3, "width": 700, "height": 518}

    def depth(self, source, settings=None):
        self.calls.append("depth")
        if self.fail:
            raise SpatialRuntimeError(self.fail)
        return scene(), {"device": "CPU", "elapsed_ms": 4}


def choice(tmp_path, record=RECORD, word="@image.1"):
    path = tmp_path / "picture.png"
    path.write_bytes(b"not read: the worker is stood in for")
    found = deep.Candidate(record=record, word=word)
    found.file = lambda: path
    return found


def session(tmp_path, runtime=None, replies=(), **kwargs):
    return tools.Session([choice(tmp_path, **kwargs)], "Ada", runtime=runtime or Runtime(),
                         replies=replies)


# ------------------------------------------------------------------ the switch --

class TestTheSwitch:
    def test_it_is_off_until_turned_on_for_every_thread(self, sidecar):
        assert tools.enabled() is False

        tools.set_enabled(True)
        assert tools.enabled() is True

    def test_off_stops_the_worker(self, sidecar, monkeypatch):
        import mc_spatial_runtime

        stopped = []
        monkeypatch.setattr(mc_spatial_runtime, "stop", lambda why="": stopped.append(why))
        tools.set_enabled(True)
        tools.set_enabled(False)

        assert tools.enabled() is False and len(stopped) == 1

    def test_the_depth_map_is_compact_until_chosen(self, sidecar):
        assert tools.default_quality() == "compact"
        tools.set_quality("detailed")
        assert tools.default_quality() == "detailed"
        with pytest.raises(tools.SpatialError):
            tools.set_quality("huge")

    def test_a_switch_that_cannot_be_read_is_off(self, monkeypatch):
        import mc_llm_state

        def broken():
            raise OSError("unreadable")

        monkeypatch.setattr(mc_llm_state, "preferences", broken)
        assert tools.enabled() is False


# --------------------------------------------------------- before the first look --

class TestPrepare:
    def test_pose_and_depth_are_read_once_and_kept(self, sidecar, tmp_path):
        runtime = Runtime()
        said = session(tmp_path, runtime).prepare()

        assert runtime.calls == ["depth", "pose"]
        assert "Pose p1 (current) of @image.1" in said and "Person 1, box" in said
        assert "Depth d1 (current) of @image.1" in said and "Map m1, compact" in said
        assert "0-1000 across and down" in said and "1 nearest" in said
        assert store.active(RECORD, "pose") == "p1" and store.active(RECORD, "depth") == "d1"
        assert store.active(RECORD, "map") == "m1"

        again = Runtime()
        repeated = session(tmp_path, again).prepare()
        assert again.calls == [], "read from the sidecar"
        assert "Pose p1 (current)" in repeated and "Map m1" in repeated

    def test_the_depth_by_part_goes_in_the_note_and_never_in_the_sidecar(self, sidecar,
                                                                         tmp_path):
        """2026-12-18: "it should go into the notes, not the sidecar"."""
        found = session(tmp_path)
        said = found.prepare()

        assert "Depth by part: head " in said
        [pose_note] = [text for _record, _word, tool, text, _mark in found.findings
                       if tool == tools.POSE]
        assert "Depth by part: head " in pose_note
        kept = [path for path in (tmp_path / store.DIRNAME).rglob("*") if path.is_file()]
        assert kept, "the sidecar was written"
        for path in kept:
            assert b"Depth by part" not in path.read_bytes(), path.name

    def test_its_findings_are_the_pose_and_the_map(self, sidecar, tmp_path):
        made = session(tmp_path)
        made.prepare()

        assert [(found[2], found[4]["id"]) for found in made.findings] == [
            ("pose", "p1"), ("depth", "m1")]
        assert made.findings[0][4]["short"].startswith("Pose p1 of @image.1, estimated: 1 ")

    def test_a_finding_the_thread_carries_is_not_written_again(self, sidecar, tmp_path):
        first = session(tmp_path)
        first.prepare()
        record = deep.Record(findings=first.findings)
        deep.keep(record, "Ada", "r1", thread={"r1"})

        same_thread = session(tmp_path, replies={"r1"})
        said = same_thread.prepare()
        assert same_thread.findings == [] and "Pose p1" in said, "on the wire all the same"

        other_thread = session(tmp_path, replies={"r9"})
        other_thread.prepare()
        assert len(other_thread.findings) == 2, "another thread carries none of it"

    def test_the_dedicated_pose_is_fresh_and_written_again(self, sidecar, tmp_path):
        session(tmp_path).prepare()
        runtime = Runtime()
        made = session(tmp_path, runtime)
        said = made.prepare(tools.POSE)

        assert runtime.calls == ["pose"]
        assert "Pose p2 (current)" in said and "Depth d" not in said
        # The picture's depth, already read, gives the new pose its depth by part.
        assert "Depth by part: " in said
        assert [found[4]["id"] for found in made.findings] == ["p2"]

    def test_the_dedicated_depth_is_fresh_and_keeps_the_pose(self, sidecar, tmp_path):
        session(tmp_path).prepare()
        runtime = Runtime()
        made = session(tmp_path, runtime)
        said = made.prepare(tools.DEPTH)

        assert runtime.calls == ["depth"]
        assert "Depth d2 (current)" in said and "Pose" not in said
        assert store.active(RECORD, "pose") == "p1"

    def test_spatial_lifts_the_pose(self, sidecar, tmp_path):
        said = session(tmp_path).prepare(tools.SPATIAL)

        assert "Skeleton s1, estimated, in the subject frame" in said
        assert store.item(RECORD, "s1")["made_from"] == {"pose": "p1", "depth": "d1"}

    def test_a_picture_with_nobody_is_not_asked_again(self, sidecar, tmp_path):
        runtime = Runtime(people=0)
        made = session(tmp_path, runtime)
        said = made.prepare()

        assert "No person was found in @image.1" in said
        assert [found[2] for found in made.findings] == ["depth"], "no pose finding"
        session(tmp_path, runtime).prepare()
        assert runtime.calls.count("pose") == 1

    def test_a_worker_that_fails_is_said_and_not_waited_for_again(self, sidecar, tmp_path):
        runtime = Runtime(fail="Enhanced deep vision is not installed.")
        made = tools.Session([choice(tmp_path), choice(tmp_path, record="Ada/b.jpg",
                                                       word="@image.2")],
                             "Ada", runtime=runtime)
        said = made.prepare()

        assert runtime.calls == ["depth"]
        assert said.count("Enhanced deep vision is not installed.") == 2
        assert made.findings == []

    def test_time_up_leaves_the_rest(self, sidecar, tmp_path):
        runtime = Runtime()
        said = session(tmp_path, runtime).prepare(stopped=lambda: True)

        assert runtime.calls == [] and "the time for looking ran out" in said

    def test_a_video_is_never_read(self, sidecar, tmp_path):
        video = choice(tmp_path, record="Ada/v.mp4")
        video.video = True
        made = tools.Session([video], "Ada", runtime=Runtime())

        assert made.choices == [] and made.prepare() == ""


# ------------------------------------------------------------------ operations --

class TestOperations:
    @pytest.fixture
    def made(self, sidecar, tmp_path):
        found = session(tmp_path)
        found.prepare()
        return found

    def test_every_answer_is_marked_and_a_refusal_is_a_sentence(self, made):
        assert made.run("nothing").startswith("[Deep vision: spatial] There is no operation")
        said = made.run("pose_detail", {"picture": 3})
        assert said.startswith("[Deep vision: spatial pose_detail] That could not be done:")
        assert "There is no picture 3 here" in said

    def test_pose_detail_gives_every_point(self, made):
        said = made.run("pose_detail", {"person": 1})
        assert "points with scores" in said and "r_ear" in said

    def test_depth_at_reads_the_raw_values(self, made):
        said = made.run("depth_at", {"points": [[500, 900]]})
        assert said.startswith("[Deep vision: spatial depth_at] Depth d1, from the raw values")

    def test_depth_check_measures_the_map(self, made):
        said = made.run("depth_check", {})
        assert "Map m1 against its raw depth: RMSE" in said and "worst region" in said

    def test_depth_map_set_keeps_a_version(self, made):
        last = store.load_map(RECORD, "m1")["regions"][-1]["id"]
        said = made.run("depth_map_set", {"changes": [f"remove {last}"]})

        assert "m1.e1" in said and store.active(RECORD, "map") == "m1.e1"
        assert store.item(RECORD, "m1.e1")["parent"] == "m1"

    def test_depth_svg_is_written_beside_the_map(self, made):
        said = made.run("depth_svg", {})
        assert "written to the picture's spatial data" in said
        assert store.file_of(RECORD, "m1.svg") is not None

    def test_turn_limb_preset_and_camera_make_versions_of_the_lift(self, made):
        assert "Skeleton s1" in made.run("lift", {})
        assert "Version v1 (from s1)" in made.run("turn", {"of": "body", "degrees": 45})
        assert "Version v2 (from v1)" in made.run("limb", {"limb": "r_arm",
                                                            "action": "raise",
                                                            "degrees": 90})
        assert "Version v3 (from v2)" in made.run("preset", {"name": "t_pose"})
        assert "Version v4 (from v3)" in made.run("camera", {"orbit": [30, 0]})
        assert "Version v1" in made.run("view", {"id": "v1"})

    def test_a_turn_without_a_lift_lifts_first(self, made):
        said = made.run("turn", {"degrees": 20})
        assert "Version v1 (from s1)" in said

    def test_use_makes_a_version_the_next_layouts_and_notes_it(self, made):
        made.run("turn", {"degrees": 30})
        said = made.run("use", {"id": "v1"})

        assert "Version v1 is now the one the next layout and prompt" in said
        assert store.active(RECORD, "view") == "v1"
        marked = made.findings[-1]
        assert marked[2] == "pose" and marked[4]["view"] is True
        assert "(view v1)" in marked[3]
        assert len(made.people_boxes(made.choices[0])) == 1

    def test_without_a_view_the_layout_s_people_are_the_pose_s(self, made):
        assert made.people_boxes(made.choices[0]) == [standing()["box"]]

    def test_sixteen_operations_a_message(self, made):
        for _ in range(tools.MAX_OPS):
            made.run("pose_detail", {})
        assert "No spatial operations are left (16 a message)" in made.run("pose_detail", {})


# -------------------------------------------------------------------- .layout --

class TestFitLayout:
    def test_the_detected_people_take_the_character_boxes(self):
        layout = {"caption": "two people", "items": [
            {"label": "character", "caption": "the knight", "box": [600, 100, 900, 900]},
            {"label": "object", "caption": "a tree", "box": [0, 0, 100, 900]},
            {"label": "character", "caption": "the squire", "box": [50, 100, 300, 900]}]}
        fitted = tools.fit_layout(layout, [[100, 120, 280, 950], [620, 110, 880, 960]])

        assert fitted["items"][0] == {"label": "character", "caption": "the knight",
                                      "box": [620, 110, 880, 960], "person": 2}
        assert fitted["items"][2]["box"] == [100, 120, 280, 950]
        assert fitted["items"][2]["person"] == 1, "numbered from the left as found"
        assert fitted["items"][1] == layout["items"][1]
        assert layout["items"][0]["box"] == [600, 100, 900, 900], "a copy"

    def test_a_person_the_layout_left_out_is_put_in(self):
        fitted = tools.fit_layout({"caption": "c", "items": []}, [[1, 2, 3, 4]])
        assert fitted["items"] == [{"label": "character", "caption": "a person",
                                    "box": [1, 2, 3, 4], "person": 1}]

    def test_the_models_person_of_the_same_number_takes_the_box(self):
        layout = {"caption": "two", "items": [
            {"label": "character", "person": 2, "caption": "the squire", "box": [0, 0, 300, 900]},
            {"label": "character", "person": 1, "caption": "the knight", "box": [600, 0, 900, 900]}]}
        fitted = tools.fit_layout(layout, [[100, 120, 280, 950], [620, 110, 880, 960]])
        assert fitted["items"][1]["box"] == [100, 120, 280, 950]
        assert fitted["items"][0]["box"] == [620, 110, 880, 960]

    def test_each_part_found_takes_its_box_and_the_rest_are_put_in(self):
        layout = {"caption": "a knight", "items": [
            {"label": "character", "person": 1, "caption": "the knight", "box": [0, 0, 500, 900]},
            {"label": "character", "person": 1, "part": "head", "caption": "a helmet",
             "box": [10, 10, 60, 60]},
            {"label": "character", "person": 1, "part": "left leg", "caption": "armoured",
             "box": [10, 500, 60, 900]}]}
        parts = {"head": [200, 100, 300, 220], "body": [180, 220, 320, 500],
                 "right arm": [120, 220, 190, 480]}
        fitted = tools.fit_layout(layout, [{"box": [100, 90, 400, 950], "parts": parts}])
        items = fitted["items"]
        assert items[1] == {"label": "character", "person": 1, "part": "head",
                            "caption": "a helmet", "box": [200, 100, 300, 220]}
        assert items[2]["box"] == [10, 500, 60, 900], "a part not found keeps the model's box"
        assert items[3:] == [
            {"label": "character", "caption": "body", "box": [180, 220, 320, 500],
             "person": 1, "part": "body"},
            {"label": "character", "caption": "right arm", "box": [120, 220, 190, 480],
             "person": 1, "part": "right arm"}]

    def test_the_models_parts_follow_their_person_to_the_number_found(self):
        layout = {"caption": "c", "items": [
            {"label": "character", "person": 1, "caption": "the knight", "box": [600, 0, 900, 900]},
            {"label": "character", "person": 1, "part": "head", "caption": "a helmet",
             "box": [700, 0, 800, 100]},
            {"label": "character", "person": 2, "caption": "a ghost", "box": [0, 0, 100, 100]}]}
        fitted = tools.fit_layout(layout, [{"box": [610, 10, 890, 950], "parts": {}}])
        assert [(item["caption"], item["person"]) for item in fitted["items"]] == [
            ("the knight", 1), ("a helmet", 1), ("a ghost", 2)]

    def test_parts_are_added_only_while_the_layout_has_room_the_largest_first(self):
        import mc_plus_layout

        layout = {"caption": "c", "items": [
            {"label": "object", "caption": f"thing {at}", "box": [0, 0, 10, 10]}
            for at in range(mc_plus_layout.MAX_ITEMS - 4)]}
        small = {"box": [0, 0, 100, 200], "parts": {"head": [10, 10, 50, 50],
                                                    "body": [10, 50, 90, 150]}}
        large = {"box": [500, 0, 900, 900], "parts": {"head": [600, 10, 700, 150],
                                                      "body": [550, 150, 850, 500]}}
        fitted = tools.fit_layout(layout, [small, large])
        assert len(fitted["items"]) == mc_plus_layout.MAX_ITEMS
        parted = [(item["person"], item["part"]) for item in fitted["items"] if item.get("part")]
        assert parted == [(2, "head"), (2, "body")]


# ---------------------------------------------------------------------- notes --

def pose_mark(identifier, view=False):
    mark = {"id": identifier, "short": f"Pose {identifier} of @image.1, estimated: 1 person."}
    if view:
        mark["view"] = True
    return mark


def add_pose(identifier, reply, thread=None, view=False, pending=False):
    return notes.add_finding(RECORD, "Ada", f"Pose {identifier} (current) of @image.1 ...",
                             word="@image.1", tool="pose", reply=reply,
                             spatial=pose_mark(identifier, view), thread=thread,
                             pending=pending)


def texts(reply):
    return [finding["text"] for finding in notes.findings_for_reply("Ada", reply)]


class TestTheNotes:
    def test_a_spatial_finding_may_hold_a_whole_map(self, sidecar):
        """A detailed map, about 3,400 tokens, is kept whole; since 2026-12-19 every
        finding holds the same 5,000 tokens, a spatial one no more than another."""
        whole = "m1.0 d=.18 " * 1100
        notes.add_finding(RECORD, "Ada", whole, tool="depth", reply="r1",
                          spatial={"id": "m1", "short": "Depth d1"})
        long = "m1.0 d=.18 " * 2000
        notes.add_finding(RECORD, "Ada", long, tool="depth", reply="r2",
                          spatial={"id": "m2", "short": "Depth d2"})
        notes.add_finding(RECORD, "Ada", long, tool="zoom", reply="r1")
        kept = [f["text"] for f in notes.find(RECORD, "Ada")["findings"]]

        assert kept[0] == whole.strip()
        assert [len(text) for text in kept[1:]] == [notes.MAX_SPATIAL_FINDING,
                                                    notes.MAX_FINDING]
        assert notes.MAX_SPATIAL_FINDING == notes.MAX_FINDING == 17_500

    def test_a_newer_pose_shortens_the_older_one_in_its_thread(self, sidecar):
        add_pose("p1", "r1", thread={"r1"})
        add_pose("p2", "r2", thread={"r1"})

        assert texts("r1") == ["Pose p1 of @image.1, estimated: 1 person; superseded by p2."]
        assert texts("r2")[0].startswith("Pose p2 (current)")

    def test_another_thread_keeps_its_own(self, sidecar):
        add_pose("p1", "r1", thread={"r1"})
        add_pose("p2", "r9", thread={"r8"})

        assert texts("r1")[0].startswith("Pose p1 (current)")

    def test_the_same_pose_written_again_says_so(self, sidecar):
        add_pose("p1", "r1", thread={"r1"})
        add_pose("p1", "r2", thread={"r1"})

        assert texts("r1") == ["Pose p1 of @image.1, estimated: 1 person; written again later."]

    def test_a_version_in_use_and_the_picture_s_pose_are_kept_apart(self, sidecar):
        add_pose("p1", "r1", thread={"r1"})
        add_pose("v1", "r2", thread={"r1"}, view=True)

        assert texts("r1")[0].startswith("Pose p1 (current)")

    def test_has_spatial_is_the_thread_s(self, sidecar):
        add_pose("p1", "r1", thread={"r1"})

        assert notes.has_spatial(RECORD, "Ada", "pose", "p1", thread={"r1", "r0"})
        assert not notes.has_spatial(RECORD, "Ada", "pose", "p1", thread={"r9"})
        assert not notes.has_spatial(RECORD, "Ada", "depth", "p1", thread={"r1"})
        add_pose("p2", "r2", thread={"r1"})
        assert not notes.has_spatial(RECORD, "Ada", "pose", "p1", thread={"r1"})

    def test_a_pending_finding_reaches_the_next_reply(self, sidecar):
        add_pose("p1", "r1", thread={"r1"})
        add_pose("p3", "", pending=True)

        assert notes.findings_for_reply("Ada", "") == []
        assert notes.has_spatial(RECORD, "Ada", "pose", "p3", thread={"r9"}), "pending"
        assert notes.stamp_pending("Ada", "r5", [RECORD, "Ada/other.jpg"], thread={"r1"}) == 1
        assert texts("r5")[0].startswith("Pose p3 (current)")
        assert texts("r1") == ["Pose p1 of @image.1, estimated: 1 person; superseded by p3."]
        assert notes.stamp_pending("Ada", "r6", [RECORD]) == 0

    def test_a_pending_finding_older_than_one_found_never_arrives(self, sidecar):
        add_pose("p3", "", pending=True)
        add_pose("p4", "r6", thread={"r1"})

        assert notes.stamp_pending("Ada", "r7", [RECORD], thread={"r1", "r6"}) == 0
        mark = notes.find(RECORD, "Ada")["findings"][0]["spatial"]
        assert mark["superseded"] == "p4"

    def test_two_pending_reach_the_reply_newest_current(self, sidecar):
        add_pose("p3", "", pending=True)
        add_pose("p4", "", pending=True)

        assert notes.stamp_pending("Ada", "r7", [RECORD], thread=set()) == 2
        assert texts("r7")[0].endswith("superseded by p4.")
        assert texts("r7")[1].startswith("Pose p4 (current)")

    def test_the_library_shows_the_mark(self, sidecar):
        add_pose("p1", "r1", thread={"r1"})
        add_pose("p2", "r2", thread={"r1"})
        shown = notes.listing("Ada")[0]["findings"]

        assert shown[0]["spatial"] == {"id": "p1", "view": False, "superseded": "p2"}
        assert shown[1]["pending"] is False

    def history(self):
        return [Message(role=USER, versions=["@deepvision what is she doing?"]),
                Message(role=ASSISTANT, versions=["She is waving."]),
                Message(role=USER, versions=["and now?"])]

    def key(self):
        return SimpleNamespace(character="Ada", thread_id="t")

    def test_off_leaves_spatial_findings_out_of_prompts(self, sidecar, monkeypatch):
        reply = mc_plus.digest("She is waving.")
        notes.add_finding(RECORD, "Ada", "her arm is raised", word="@image.1",
                          tool="zoom", reply=reply)
        plain = [m.text for m in notes.as_sent(self.key(), self.history(), once=False)]
        add_pose("p1", reply, thread={reply})

        monkeypatch.setattr(tools, "enabled", lambda: False)
        off = [m.text for m in notes.as_sent(self.key(), self.history(), once=False)]
        monkeypatch.setattr(tools, "enabled", lambda: True)
        on = [m.text for m in notes.as_sent(self.key(), self.history(), once=False)]

        assert off == plain, "byte for byte as if it had never been found"
        assert "Pose p1 (current)" in on[0] and "her arm is raised" in on[0]


# -------------------------------------------------------------------- rounds --

class TestRounds:
    def wire(self, text="@deepvision what is she doing?"):
        return [{"role": "system", "content": "You are Ada."},
                {"role": "user", "content": text}]

    def asker(self, *answers):
        queue = [json.dumps(answer) for answer in answers]
        asked = []

        def ask(messages, fields):
            asked.append((messages, fields))
            return (queue.pop(0) if queue else '{"saw": "", "next": "answer"}'), ""
        return ask, asked

    def schema(self, fields):
        return fields["response_format"]["json_schema"]["schema"]

    def test_the_pose_and_depth_are_on_the_wire_before_the_first_round(self, sidecar,
                                                                       tmp_path):
        made = session(tmp_path)
        ask, asked = self.asker()
        messages, record = deep.rounds(self.wire(), made.choices, "", ask, left=2,
                                       spatial=made)

        first = json.dumps(asked[0][0])
        assert "[Deep vision: spatial]" in first and "Pose p1 (current)" in first
        assert "Pose p1 (current)" in json.dumps(messages)
        assert record.spatial is True and record.looks == 0
        assert [found[2] for found in record.findings] == ["pose", "depth"]

    def test_the_rounds_offer_the_operations_beside_the_looks(self, sidecar, tmp_path):
        made = session(tmp_path)
        ask, asked = self.asker()
        deep.rounds(self.wire(), made.choices, "", ask, left=2, spatial=made)
        schema = self.schema(asked[0][1])

        assert schema["properties"]["next"]["enum"][-2:] == ["spatial", "answer"]
        assert schema["properties"]["op"]["enum"] == list(tools.OPS)
        assert schema["properties"]["args"]["additionalProperties"] is False
        assert "spatial -- pose, depth and 3D geometry" in json.dumps(asked[0][0])
        assert "16 spatial operations left" in json.dumps(asked[0][0])

    def test_an_operation_spends_no_look(self, sidecar, tmp_path):
        made = session(tmp_path)
        ask, asked = self.asker(
            {"saw": "", "next": "spatial", "op": "turn",
             "args": {"picture": 1, "of": "body", "degrees": 45}},
            {"saw": "", "next": "zoom", "picture": 1, "box": [0, 0, 500, 500]},
            {"saw": "a raised hand", "next": "answer"})
        messages, record = deep.rounds(self.wire(), made.choices, "", ask, left=1,
                                       spatial=made)

        assert record.operations == 1 and record.looks == 0, "the zoom needs a picture"
        assert any("[Deep vision: spatial turn] Version v1" in str(m.get("content"))
                   for m in messages)
        assert "Now answer the message above" in json.dumps(messages[-1])
        assert "15 spatial operations left" in json.dumps(asked[1][0])

    def test_a_look_and_an_operation_together(self, sidecar, tmp_path, monkeypatch):
        made = session(tmp_path)
        monkeypatch.setattr(deep, "run_tool", lambda plan, choices: deep.Look(
            tool="zoom", pictures=[], words="a zoom"))
        ask, _asked = self.asker(
            {"saw": "", "next": "zoom", "picture": 1, "box": [0, 0, 500, 500]},
            {"saw": "a hand", "next": "spatial", "op": "pose_detail", "args": {}},
            {"saw": "", "next": "answer"})
        _messages, record = deep.rounds(self.wire(), made.choices, "", ask, left=1,
                                        spatial=made)

        assert record.looks == 1 and record.operations == 1
        assert [found[3] for found in record.findings][-1] == "a hand"

    def test_the_dedicated_tools_spend_no_look(self, sidecar, tmp_path):
        made = session(tmp_path)
        ask, asked = self.asker()
        messages, record = deep.rounds(self.wire("@deepvision.pose how is she standing?"),
                                       made.choices, "pose", ask, left=4, spatial=made)

        assert self.schema(asked[0][1])["properties"]["next"]["enum"] == ["spatial", "answer"]
        assert "no looks and 16 spatial operations left" in json.dumps(asked[0][0])
        assert "using the pose and depth worked out above" in json.dumps(messages[-1])
        assert [found[2] for found in record.findings] == ["pose"]

    def test_a_recipe_still_starts_with_its_scan(self, sidecar, tmp_path):
        made = session(tmp_path)
        ask, asked = self.asker()
        deep.rounds(self.wire(), made.choices, "check", ask, left=2, spatial=made)

        assert self.schema(asked[0][1])["properties"]["next"]["enum"] == ["scan", "answer"]

    def test_without_a_session_the_dedicated_tools_are_a_plain_look(self, tmp_path):
        from test_llm_deep_vision import candidate

        ask, asked = self.asker()
        deep.rounds(self.wire(), [candidate(tmp_path)], "pose", ask, left=2)
        schema = self.schema(asked[0][1])

        assert "spatial" not in schema["properties"]["next"]["enum"]
        assert "op" not in schema["properties"] and "spatial" not in json.dumps(asked[0][0])

    def test_layout_puts_the_detected_people_in(self, sidecar, tmp_path):
        made = session(tmp_path)
        layout = {"caption": "a woman waving", "items": [
            {"label": "character", "caption": "a woman waving",
             "box": [100, 100, 200, 200]}]}
        asked = []

        def ask(messages, fields):
            asked.append((messages, fields))
            name = fields.get("response_format", {}).get("json_schema", {}).get("name")
            return (json.dumps(layout) if name == "deep_vision_layout"
                    else '{"saw": "", "next": "answer"}'), ""

        _messages, record = deep.rounds(self.wire("@deepvision.layout"), made.choices,
                                        deep.LAYOUT, ask, left=1, spatial=made)

        question = json.dumps(asked[-1][0])
        assert ("The people in the picture were found, left to right, with the boxes of the "
                "parts that could be seen: person 1 [") in question
        assert "(head [" in question and "; left arm [" in question
        assert record.layout["items"][0]["box"] == standing()["box"]
        assert record.layout["items"][0]["caption"] == "a woman waving"
        assert record.layout["items"][0]["person"] == 1
        parts = {item["part"]: item["box"] for item in record.layout["items"] if item.get("part")}
        aspect = store.active_item(made.choices[0].record, "pose")["data"]["aspect"]
        assert aspect != 1.0 and parts == pose.part_boxes(standing(), aspect)


class TestAsking:
    @pytest.mark.parametrize("tool", ["pose", "depth", "spatial"])
    def test_the_dedicated_tools_are_read(self, tool):
        assert deep.asked(f"@deepvision.{tool} and her arms?") == {"tool": tool}
        assert deep.without(f"@deepvision.{tool} and her arms?") == "and her arms?"
