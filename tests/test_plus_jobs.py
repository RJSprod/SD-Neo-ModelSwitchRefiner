"""Conversation+'s jobs: made from a saved reply's calls, run in two lanes, written back.

The lanes' and the writer's threads are never started here: each test takes the
next job itself (``_next``), runs it (``_work``) and writes its result
(``_write_result``, ``write_pending``), so what happens and in which order is the
test's to say. Forge's run and Mini Paint NEO's WanGP are stand-ins with the shapes
:mod:`mc_plus_forge` and ``minipaint_neo.wangp.macros`` answer with; the
conversation a result is written into is the real store.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import json
import logging
import re
import threading
import time
import types

import pytest

import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_paths
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_size
from mc_llm_conversation_store import Key

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k.st"}
WANGP_SETTINGS = {"snapshot": {"model_type": "ltx23"}, "target": {"model": "ltx23"}, "model": "ltx23"}
RESOLUTIONS = {"block": 16, "presets": [
    {"value": "1920x1088", "label": "1080p (16:9)", "recommended": False},
    {"value": "1280x720", "label": "720p (16:9)", "recommended": True},
    {"value": "720x1280", "label": "720p (9:16)", "recommended": True},
    {"value": "832x480", "label": "480p (16:9)", "recommended": True},
    {"value": "480x832", "label": "480p (9:16)", "recommended": True}]}
"""WanGP's list of a model's sizes as Mini Paint NEO's bridge 1.24.0 hands it over."""


def sides(size):
    """A run's size as its two sides."""
    return size["width"], size["height"]


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    service.reset()
    store_module.registry.reset()
    jobs.reset()
    yield tmp_path
    jobs.reset()
    service.reset()
    store_module.registry.reset()


@pytest.fixture
def key():
    found = Key(character="Ada", thread_id="t1")
    mc_plus.set_state(found, on=True)
    return found


def macro(name, target="txt2img", family="krea2", kind="image", **fields):
    settings = WANGP_SETTINGS if target == "wangp" else dict(SETTINGS, tab=target)
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(settings), stitch=kind == "edit" and target == "txt2img",
                         **fields)


def call(name, prompt="a cat", settings=None, **inputs):
    return {"name": name, "prompt": prompt, "inputs": inputs, "fixed": False, "settings": settings or {}}


def made(key, calls, *, named=(), ask_first=False, given="", pictures=None):
    ids = [jobs.new_id() for _ in calls]
    return jobs.create(key, calls, ids, named=named, ask_first=ask_first, given=given,
                       pictures=pictures)


def job(job_id):
    return jobs._jobs[job_id]


def picture(tmp_path, name, size=(64, 48), colour="red"):
    from PIL import Image

    where = tmp_path / name
    Image.new("RGB", size, colour).save(where)
    return where


class TestMakingJobs:
    def test_a_macro_you_named_runs_at_once_with_the_prompt_the_model_wrote(self, key):
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat", "a grey cat")], named=["krea.cat"])
        assert (found["state"], found["refine"], found["chosen"]) == ("queued", False, False)
        assert found["draft"] == "a grey cat" and found["kind"] == "image" and found["lane"] == "forge"

    def test_a_macro_the_model_chose_runs_the_prompt_its_reply_wrote(self, key):
        # 2026-12-14: one reply's calls run back to back, with no pass of the model
        # between them, whoever chose the macro.
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")])
        assert (found["state"], found["refine"], found["chosen"]) == ("queued", False, True)
        assert found["wrote"] == jobs.WROTE_REPLY

    def test_every_call_of_one_reply_runs_without_a_refine_pass(self, key):
        macro("krea.cat")
        three = made(key, [call("krea.cat", "a cat in snow"), call("krea.cat", "a cat at sea"),
                           call("krea.cat", "a cat in a city")])
        assert [entry["refine"] for entry in three] == [False, False, False]

    def test_with_bbox_on_words_the_model_chose_are_written_as_a_layout(self, key):
        # The layout's form is in the macro's guide, which the reply never had.
        macro("krea.cat")
        ids = [jobs.new_id(), jobs.new_id()]
        layout = '{"caption": "a cat", "items": [{"label": "cat", "box": [100, 100, 600, 600]}]}'
        words, ready = jobs.create(key, [call("krea.cat", "a cat"), call("krea.cat", layout)],
                                   ids, bbox=True)
        assert (words["refine"], ready["refine"]) == (True, False)
        (off,) = jobs.create(key, [call("krea.cat", "a cat")], [jobs.new_id()], bbox=False)
        assert off["refine"] is False

    def test_a_macro_the_model_chose_without_words_still_has_them_written(self, key):
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat", "  ")])
        assert (found["refine"], found["wrote"]) == (True, jobs.WROTE_REFINE)

    def test_under_ask_first_what_the_model_chose_waits_for_run(self, key):
        macro("krea.cat")
        macro("moss.night", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "night"})
        first, second = made(key, [call("krea.cat"), call("moss.night", "")], ask_first=True)
        assert first["state"] == second["state"] == "proposed"
        assert second["fixed"] is True and second["prompt"] == "night"
        # What you named is yours to have asked for: it runs.
        (named,) = made(key, [call("krea.cat")], named=["krea.cat"], ask_first=True)
        assert named["state"] == "queued"

    def test_a_named_macro_called_without_words_has_them_written(self, key):
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat", "  ")], named=["krea.cat"])
        assert found["refine"] is True

    def test_a_call_the_reply_did_not_make_has_your_words_written_out(self, key):
        macro("krea.cat")
        (found,) = made(key, [dict(call("krea.cat", "a ginger cat"), added=True)],
                        named=["krea.cat"])
        assert (found["state"], found["refine"], found["chosen"]) == ("queued", True, False)
        assert found["note"] == ("The reply did not call it, so it ran from your message: your "
                                 "words were its draft.")

    def test_a_call_the_check_added_is_the_models_choice_and_says_so(self, key):
        # mc_plus.check_question: the reply called nothing; asked, the model chose it.
        macro("krea.cat")
        (found,) = made(key, [dict(call("krea.cat", "a cat"), checked=True)])
        assert (found["state"], found["refine"], found["chosen"]) == ("queued", True, True)
        assert found["note"] == ("The reply called no macro, so the model was asked again and "
                                 "chose it.")
        (waiting,) = made(key, [dict(call("krea.cat", "a cat"), checked=True)], ask_first=True)
        assert waiting["state"] == "proposed"

    def edit_macro(self):
        return macro("krea.fokima", target="txt2img", family="krea2", kind="edit")

    def test_every_edit_of_one_reply_edits_the_picture_your_message_carried(self, key):
        # 2026-12-14: three variants of one picture, never of the picture made before.
        self.edit_macro()
        ids = [jobs.new_id() for _ in range(3)]
        three = jobs.create(key, [call("krea.fokima", "variant one", picture="@image.4"),
                                  call("krea.fokima", "variant two", picture="@output.last"),
                                  call("krea.fokima", "variant three", picture="@step.1")],
                            ids, given="@image.4", pictures=["@image.4"])
        assert [entry["inputs"] for entry in three] == [{"picture": "@image.4"}] * 3
        assert [jobs._blocked_by(entry) for entry in three] == ["", "", ""]

    def test_an_edit_naming_a_picture_your_message_did_not_carry_gets_yours(self, key):
        self.edit_macro()
        (found,) = jobs.create(key, [call("krea.fokima", "x", picture="@image.9")],
                               [jobs.new_id()], pictures=["@image.4"])
        assert found["inputs"] == {"picture": "@image.4"}
        (as_first,) = jobs.create(key, [call("krea.fokima", "x", first="@output.last")],
                                  [jobs.new_id()], pictures=["@image.4"])
        assert as_first["inputs"] == {"picture": "@image.4"}

    def test_an_edit_keeps_the_one_of_your_pictures_it_names(self, key):
        self.edit_macro()
        (found,) = jobs.create(key, [call("krea.fokima", "x", picture="@IMAGE.5")],
                               [jobs.new_id()], pictures=["@image.4", "@image.5"])
        assert found["inputs"] == {"picture": "@IMAGE.5"}

    def test_an_edit_naming_one_of_your_pictures_as_its_first_frame_keeps_it(self, key):
        self.edit_macro()
        (found,) = jobs.create(key, [call("krea.fokima", "x", first="@image.5")],
                               [jobs.new_id()], pictures=["@image.4", "@image.5"])
        assert found["inputs"] == {"first": "@image.5"}

    def test_with_no_picture_in_your_message_an_edit_edits_what_it_names(self, key):
        self.edit_macro()
        (found,) = jobs.create(key, [call("krea.fokima", "x", picture="@output.last")],
                               [jobs.new_id()], pictures=[])
        assert found["inputs"] == {"picture": "@output.last"}

    def test_a_macro_that_makes_a_new_picture_is_left_as_it_is(self, key):
        macro("krea.cat")
        (found,) = jobs.create(key, [call("krea.cat", "x", picture="@output.last")],
                               [jobs.new_id()], pictures=["@image.4"])
        assert found["inputs"] == {"picture": "@output.last"}

    def test_a_call_by_a_name_cut_short_runs_the_macro_it_means(self, key):
        macro("moss.image", family="moss")
        (found,) = made(key, [call("moss", "a fox")], named=["moss.image"])
        assert (found["macro"], found["state"], found["chosen"]) == ("moss.image", "queued", False)

    def test_a_call_to_no_macro_has_failed(self, key):
        (found,) = made(key, [call("nothing")])
        assert found["state"] == "failed" and found["error"] == "There is no macro called @nothing."

    def test_a_replys_calls_know_each_other_and_the_picture_they_are_given(self, key):
        macro("krea.cat")
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video")
        first, second = made(key, [call("krea.cat"), call("ltx.go", first="@step.1")],
                             given="@image.2")
        assert (first["step"], second["step"], second["steps"]) == (1, 2, 2)
        assert second["siblings"] == [first["id"], second["id"]]
        assert second["given"] == "@image.2" and second["lane"] == "wangp"
        assert second["inputs"] == {"first": "@step.1"}

    def test_jobs_are_kept_on_disk_and_a_restart_ends_those_it_cut_short(self, key, data):
        macro("krea.cat")
        first, second, third = made(key, [call("krea.cat")] * 3, named=["krea.cat"])
        jobs._next("forge")
        jobs.dismiss  # noqa: B018 -- a page's action, below
        with jobs._lock:
            jobs._end_locked(job(third["id"]), jobs.DONE)
        jobs.reset()
        found = {item["id"]: item for item in jobs.for_thread(key)}
        assert found[first["id"]]["state"] == "failed"
        assert found[first["id"]]["error"] == "Forge was restarted before it finished."
        assert found[second["id"]]["state"] == "failed"
        assert found[third["id"]]["state"] == "done"
        assert job(first["id"])["written"] is False

    def test_a_page_that_has_the_rest_is_told_what_changed(self, key):
        """A long thread's jobs were all sent every two seconds while one ran (docs/28 §135)."""
        macro("krea.cat")
        first, second, third = made(key, [call("krea.cat")] * 3, named=["krea.cat"])

        def told(since):
            return {item["id"]: item["state"] for item in jobs.for_thread(key, since=jobs.changes_since(since))}

        with jobs._lock:
            jobs._end_locked(job(first["id"]), jobs.DONE)
        at = jobs.changes_at()
        # One that is over and was told already is not told again; those not over always are.
        assert told(at) == {second["id"]: "queued", third["id"]: "queued"}
        with jobs._lock:
            jobs._end_locked(job(second["id"]), jobs.CANCELLED)
        assert told(at) == {second["id"]: "cancelled", third["id"]: "queued"}
        assert told(jobs.changes_at()) == {third["id"]: "queued"}
        # Another process's count, or none, or not one: every job.
        for said in ("", None, "other.3", at.partition(".")[0] + ".x", at.partition(".")[0]):
            assert len(told(said)) == 3

    def test_a_file_that_cannot_be_read_is_no_jobs(self, data):
        (data / jobs.FILE_NAME).write_text("{not json", encoding="utf-8")
        assert jobs.for_ids(["j0123456789abcdef"])[0]["state"] == "gone"

    def test_a_record_that_is_not_a_job_is_left_out(self, data, key):
        own = {"created": 1, "step": 1, "character": "Ada", "thread_id": "t1"}
        (data / jobs.FILE_NAME).write_text(json.dumps({"jobs": [
            dict(own, id="../x", state="done"), dict(own, id="j0123456789abcdef", state="lost"),
            dict(own, id="j00000000000000ff", state="done"), "not a job"]}), encoding="utf-8")
        assert [item["id"] for item in jobs.for_thread(key)] == ["j00000000000000ff"]


class TestWhatAPageSees:
    def test_no_file_no_path_and_no_wangp_job_id(self, key):
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        record = job(found["id"])
        record.update({"outputs": [{"kind": "image", "number": 3, "file": "secret.png"}],
                       "wangp_job": "w1", "task": "task(plus-1)", "state": "done"})
        shown = jobs.get(found["id"])
        assert "wangp_job" not in shown and "character" not in shown and "thread_id" not in shown
        assert shown["outputs"] == [{"kind": "image", "number": 3,
                                     "url": jobs.OUTPUT_ROUTE + "/" + found["id"] + "/1"}]
        assert shown["task"] == "" and shown["over"] is True and shown["state_text"] == "Done"
        record["state"] = "running"
        assert jobs.get(found["id"])["task"] == "task(plus-1)"

    def test_jobs_by_id_in_the_order_asked_and_those_that_are_gone(self, key):
        macro("krea.cat")
        first, second = made(key, [call("krea.cat")] * 2, named=["krea.cat"])
        found = jobs.for_ids([second["id"], "jdeadbeefdeadbeef", first["id"]])
        assert [item["id"] for item in found] == [second["id"], "jdeadbeefdeadbeef", first["id"]]
        assert found[1] == {"id": "jdeadbeefdeadbeef", "state": "gone", "over": True, "outputs": []}

    def test_busy_means_a_job_of_the_thread_is_queued_writing_or_running(self, key):
        macro("krea.cat")
        other = Key(character="Ada", thread_id="t2")
        assert jobs.busy() is False
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        assert jobs.busy(key) and jobs.busy() and not jobs.busy(other)
        jobs.cancel(found["id"])
        assert jobs.busy() is False


class TestAPagesActions:
    def test_run_takes_the_prompt_as_changed_on_its_card(self, key):
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], ask_first=True)
        before = job(found["id"])["seq"]
        shown = jobs.run(found["id"], "  a ginger cat ")
        assert (shown["state"], shown["prompt"], shown["refine"]) == ("queued", "a ginger cat", False)
        assert shown["seq"] > before
        with pytest.raises(jobs.Refused, match="not waiting for Run"):
            jobs.run(found["id"])

    def test_run_as_proposed_leaves_its_prompt_to_be_written(self, key):
        macro("krea.cat")
        # A call with no words of its own: the model writes its prompt once it runs.
        (found,) = made(key, [call("krea.cat", " ")], ask_first=True)
        shown = jobs.run(found["id"])
        assert shown["refine"] is True and shown["prompt"] == ""

    def test_a_fixed_prompt_stays_fixed(self, key):
        macro("moss.night", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "night"})
        (found,) = made(key, [call("moss.night", "")], ask_first=True)
        assert jobs.run(found["id"], "day instead")["prompt"] == "night"

    def test_dismiss_and_cancel_of_a_job_that_waits(self, key):
        macro("krea.cat")
        first, second = made(key, [call("krea.cat")] * 2, ask_first=True)
        assert jobs.dismiss(first["id"])["state"] == "dismissed"
        with pytest.raises(jobs.Refused):
            jobs.dismiss(first["id"])
        assert jobs.cancel(second["id"])["state"] == "cancelled"
        seq = job(second["id"])["seq"]
        again = jobs.cancel(second["id"])
        assert (again["state"], again["status"], job(second["id"])["seq"]) == ("cancelled", "", seq)
        with pytest.raises(jobs.Refused, match="gone"):
            jobs.cancel("jdeadbeefdeadbeef")

    def test_cancel_stops_a_running_forge_job_and_only_its_own_run(self, key, monkeypatch):
        import mc_plus_forge

        interrupted = []
        monkeypatch.setattr(mc_plus_forge, "interrupt", lambda task: interrupted.append(task))
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        taken = jobs._next("forge")
        taken["task"] = "task(plus-77)"
        tokens = jobs._cancels[found["id"]]
        shown = jobs.cancel(found["id"])
        assert shown["status"] == "Stopping…" and shown["state"] == "running"
        assert tokens["job"].is_set() and tokens["model"].is_set()
        assert interrupted == ["task(plus-77)"]

    def test_cancel_of_a_wangp_job_interrupts_no_forge_run(self, key, monkeypatch):
        import mc_plus_forge

        interrupted = []
        monkeypatch.setattr(mc_plus_forge, "interrupt", lambda task: interrupted.append(task))
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._next("wangp")["task"] = "task(plus-78)"
        jobs.cancel(found["id"])
        assert interrupted == [] and jobs._cancels[found["id"]]["job"].is_set()


class TestTheLanes:
    def test_each_lane_takes_its_own_oldest_job(self, key):
        macro("krea.cat")
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        first, = made(key, [call("krea.cat")], named=["krea.cat"])
        video, = made(key, [call("ltx.cat")], named=["ltx.cat"])
        # A call with no words: the model writes its prompt when its turn comes.
        second, = made(key, [call("krea.cat", "")])
        taken = jobs._next("forge")
        assert taken["id"] == first["id"] and taken["state"] == "running" and taken["started"]
        assert jobs._next("wangp")["id"] == video["id"]
        written = jobs._next("forge")
        assert written["id"] == second["id"] and written["state"] == "writing"
        assert jobs._next("forge") is None

    def test_a_later_call_waits_for_every_earlier_one(self, key):
        macro("krea.cat")
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video")
        first, second = made(key, [call("krea.cat"), call("ltx.go", first="@image.1")],
                             named=["krea.cat", "ltx.go"])
        assert jobs._next("wangp") is None
        assert jobs._next("forge")["id"] == first["id"]
        assert jobs._next("wangp") is None
        jobs._end(job(first["id"]), jobs.FAILED, "x")
        assert jobs._next("wangp")["id"] == second["id"]

    def test_a_call_whose_picture_was_never_made_is_not_started(self, key):
        macro("krea.cat")
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video")
        first, second = made(key, [call("krea.cat"), call("ltx.go", first="@step.1")],
                             named=["krea.cat", "ltx.go"])
        jobs._next("forge")
        jobs._end(job(first["id"]), jobs.DONE)
        assert jobs._next("wangp") is None
        assert job(second["id"])["state"] == "not_started"
        assert job(second["id"])["error"] == "step 1 did not make its picture."

    def test_a_step_that_names_no_earlier_call(self, key):
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat", picture="@step.1")], named=["krea.cat"])
        assert jobs._next("forge") is None
        assert job(found["id"])["error"] == "@step.1 names no earlier call of this reply."


class Forge:
    """mc_plus_forge as the job runner asks it."""

    def __init__(self, monkeypatch, pictures=None, fail=None):
        import mc_plus_forge

        self.runs, self.prepared, self.settings, self.wanted = [], [], [], []
        self.pictures = pictures
        self.fail = fail
        monkeypatch.setattr(mc_plus_forge, "wired", lambda tab: True)
        monkeypatch.setattr(mc_plus_forge, "prepared", self.prepare)
        monkeypatch.setattr(mc_plus_forge, "task_id", lambda: "task(plus-1)")
        monkeypatch.setattr(mc_plus_forge, "run", self.run)

    def prepare(self, tab, frozen, **given):
        self.prepared.append(dict(given, tab=tab))
        return ["args"]

    def run(self, tab, args, task, stop, settings=None, wanted=1):
        self.runs.append((tab, task, stop))
        self.settings.append(settings)
        self.wanted.append(wanted)
        if self.fail:
            raise self.fail
        from PIL import Image

        image = Image.new("RGB", (80, 64), "blue")
        image.info["parameters"] = "a cat\nSteps: 8"
        return [image] if self.pictures is None else self.pictures


class TestAMacroTakenOnAnOlderForge:
    """One taken before a Forge update runs after it (Forge Neo 2.29 to 2.34)."""

    FROZEN = {"values": [True, {"$": "skip"}, 512],
              "descriptors": [{"script": "ImageStitch Integrated", "arg": 0, "label": "ImageStitch Integrated"},
                              {"script": "ImageStitch Integrated", "arg": 1, "label": ""},
                              {"script": "ImageStitch Integrated", "arg": 2, "label": "Maximum Side Length"}]}

    def run(self, key, monkeypatch, *, held, now, family="moss"):
        import mc_plus_forge

        forge = Forge(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "references_now", lambda family: dict(now))
        name = family + ".edit"
        record = macros.create(target="txt2img", family=family, kind="edit", name=name, stitch=True,
                               settings=dict(SETTINGS, references=held, frozen=self.FROZEN))
        stop = threading.Event()
        try:
            jobs._run_forge({"id": "j1"}, record, "a cat", {}, None, stop, seed=7)
        except jobs.Refused as said:
            return forge, str(said)
        return forge, ""

    def test_imagestitchs_own_size_is_handed_to_forge(self, key, monkeypatch):
        forge, said = self.run(key, monkeypatch, family="klein", held={"klein_do_reference": True}, now={})
        assert said == ""
        assert forge.settings == [{"reference_max_side": 512, "klein_do_reference": True}]

    def test_a_reference_setting_forge_added_since_and_leaves_off_is_said(self, key, monkeypatch):
        """2.29 had no ``moss_do_reference``: its snapshot holds none, and Forge's default
        since would make the picture without looking at the one it is given."""
        forge, said = self.run(key, monkeypatch, held={}, now={"moss_do_reference": {"value": "Disable"}})
        assert "MOSS-Image's Reference Method" in said and forge.runs == []

    def test_one_it_added_and_the_settings_page_has_on_runs(self, key, monkeypatch):
        forge, said = self.run(key, monkeypatch, held={},
                               now={"moss_do_reference": {"value": "Moss-Image-Edit"}})
        assert said == "" and len(forge.runs) == 1

    def test_one_the_snapshot_holds_is_its_own(self, key, monkeypatch):
        forge, said = self.run(key, monkeypatch, held={"moss_do_reference": "ai-toolkit"},
                               now={"moss_do_reference": {"value": "Disable"}})
        assert said == "" and forge.settings[0]["moss_do_reference"] == "ai-toolkit"


class TestAForgeJob:
    def test_it_runs_on_its_macros_model_and_keeps_what_it_made(self, key, monkeypatch, data):
        forge = Forge(monkeypatch)
        record = macro("krea.cat", size={"width": 640, "height": 960},
                       loras=[{"name": "Fur", "weight": 0.5}])
        (found,) = made(key, [call("krea.cat", "a grey cat")], named=["krea.cat"])
        mc_plus.number_pictures(key, ["you.jpg"])
        jobs._work(jobs._next("forge"))
        done = job(found["id"])
        assert done["state"] == "done" and done["task"] == "" and done["prompt"] == "a grey cat"
        assert forge.prepared == [{"tab": "txt2img", "prompt": "a grey cat",
                                   "size": {"width": 640, "height": 960},
                                   "loras": [{"name": "Fur", "weight": 0.5}], "picture": None,
                                   # No more pictures than the one, and its family.
                                   "references": [], "family": "krea2",
                                   "checkpoint": "k.st", "modules": None, "options": None,
                                   "changes": {}, "sheet": [],
                                   # A macro of no literals of its own, its snapshot no boxes.
                                   "literals": {"positive": "", "negative": ""},
                                   # The thread's batch: one picture until its bar says more.
                                   "batch": {"size": 1, "count": 1},
                                   # Words, not a layout: the thread's BBox is off.
                                   "layout": False,
                                   # The seed Conversation+ chose for the run, and records.
                                   "seed": done["seed"]}]
        assert isinstance(done["seed"], int) and 0 <= done["seed"] <= jobs.DRAWN_SEED_TOP
        assert done["seed_fixed"] is False and done["seed_asked"] == ""
        assert forge.runs[0][:2] == ("txt2img", "task(plus-1)")
        # Its picture's infotext says no seed: the run's is its own.
        assert done["outputs"] == [{"kind": "image", "number": 2, "width": 80, "height": 64,
                                    "file": found["id"] + "-1.png", "seed": done["seed"]}]
        kept = data / jobs.OUTPUTS_DIRNAME / (found["id"] + "-1.png")
        from PIL import Image

        with Image.open(kept) as opened:
            assert opened.size == (80, 64) and opened.info.get("parameters") == "a cat\nSteps: 8"
        assert mc_plus.picture_record(key, 2) == "plus:" + found["id"] + ":1"
        assert record["name"] == "krea.cat"

    def test_it_runs_with_its_macros_literals_as_they_are_when_it_runs(self, key, monkeypatch, caplog):
        """The model writes the prompt; the macro's literals go round it, as the macro has
        them when the job runs, and its card says so. The log says where, never the words."""
        forge = Forge(monkeypatch)
        record = macro("krea.cat", literals={"positive": "ohwx woman", "negative": "__outfit__"})
        (found,) = made(key, [call("krea.cat", "a grey cat")], named=["krea.cat"])
        assert found["literals"] == {"positive": "ohwx woman", "negative": "__outfit__"}
        macros.update(record["id"], {"literals": {"negative": "__dress__"}})
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        ran = {"positive": "ohwx woman", "negative": "__dress__"}
        assert forge.prepared[0]["prompt"] == "a grey cat" and forge.prepared[0]["literals"] == ran
        assert job(found["id"])["literals"] == ran and jobs.get(found["id"])["literals"] == ran
        said = lines(caplog)
        assert f"Conversation+ macro @{TAG('krea.cat')} puts its literals in front of and after its prompt" in said
        assert not any("ohwx" in line or "__" in line for line in said)

    def test_one_literal_is_said_on_its_side_and_none_says_nothing(self, key, monkeypatch, caplog):
        Forge(monkeypatch)
        macro("krea.front", literals={"positive": "ohwx", "negative": ""})
        macro("krea.after", literals={"positive": " ", "negative": "__a__"})
        macro("krea.plain", literals={"positive": "", "negative": ""})
        made(key, [call("krea.front"), call("krea.after"), call("krea.plain")],
             named=["krea.front", "krea.after", "krea.plain"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            for _ in range(3):
                jobs._work(jobs._next("forge"))
        said = [line for line in lines(caplog) if "literals" in line]
        assert said == [f"Conversation+ macro @{TAG('krea.front')} puts its literals in front of its prompt",
                        f"Conversation+ macro @{TAG('krea.after')} puts its literals after its prompt"]

    def test_a_wangp_job_has_none(self, key):
        macro("ltx.walk", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.walk")], named=["ltx.walk"])
        assert found["literals"] is None

    def test_an_edit_is_handed_your_picture_whole(self, key, monkeypatch, data):
        forge = Forge(monkeypatch)
        from PIL import Image

        macro("krea.fix", kind="edit")
        mc_plus.keep_original("you.jpg", Image.new("RGB", (300, 200), "green"))
        mc_plus.number_pictures(key, ["you.jpg"])
        made(key, [call("krea.fix", "add a hat")], named=["krea.fix"], pictures=["@image.1"])
        jobs._work(jobs._next("forge"))
        handed = forge.prepared[0]["picture"]
        assert handed.size == (300, 200) and handed.getpixel((0, 0)) == (0, 128, 0)

    def test_an_edit_takes_the_picture_a_call_names_over_the_one_it_is_given(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        from PIL import Image

        macro("krea.fix", kind="edit")
        mc_plus.keep_original("a.jpg", Image.new("RGB", (10, 10), "red"))
        mc_plus.keep_original("b.jpg", Image.new("RGB", (20, 20), "red"))
        mc_plus.number_pictures(key, ["a.jpg", "b.jpg"])
        made(key, [call("krea.fix", "x", picture="@image.1")], named=["krea.fix"], given="@image.2")
        jobs._work(jobs._next("forge"))
        assert forge.prepared[0]["picture"].size == (10, 10)

    def test_an_edit_with_no_picture_runs_without_one(self, key, monkeypatch):
        # 2026-12-14: "edit models allows input images but should not require it, let
        # forge handle" -- and an older picture of yours it did not name is not handed it.
        forge = Forge(monkeypatch)
        from PIL import Image

        macro("krea.fix", kind="edit")
        mc_plus.keep_original("old.jpg", Image.new("RGB", (10, 10), "red"))
        mc_plus.number_pictures(key, ["old.jpg"])
        (found,) = made(key, [call("krea.fix")], named=["krea.fix"], given="@image.1")
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "done"
        assert forge.prepared[0]["picture"] is None and forge.prepared[0]["references"] == []

    def test_a_picture_that_is_not_there(self, key, monkeypatch):
        Forge(monkeypatch)
        macro("krea.fix", kind="edit")
        (found,) = made(key, [call("krea.fix", picture="@image.9")], named=["krea.fix"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == "There is no @image.9 in this conversation."

    def test_the_newest_picture_a_macro_made_is_output_last(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        macro("krea.cat")
        macro("krea.fix", kind="edit")
        from PIL import Image

        made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        forge.pictures = [Image.new("RGB", (48, 40), "white")]
        made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        made(key, [call("krea.fix", "x", picture="@output.last")], named=["krea.fix"])
        jobs._work(jobs._next("forge"))
        assert forge.prepared[2]["picture"].size == (48, 40)
        nothing = Key(character="Ada", thread_id="t2")
        mc_plus.set_state(nothing, on=True)
        (found,) = made(nothing, [call("krea.fix", "x", picture="@output.last")], named=["krea.fix"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == "No macro has made a picture in this conversation yet."

    def test_a_later_call_is_handed_an_earlier_ones_picture(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        macro("krea.cat")
        macro("krea.fix", kind="edit")
        made(key, [call("krea.cat"), call("krea.fix", "x", picture="@step.1")],
             named=["krea.cat", "krea.fix"])
        jobs._work(jobs._next("forge"))
        jobs._work(jobs._next("forge"))
        assert forge.prepared[1]["picture"].size == (80, 64)

    def test_a_job_forge_could_not_finish_fails_with_forges_words(self, key, monkeypatch):
        Forge(monkeypatch, fail=RuntimeError("OOM"))
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        assert (job(found["id"])["state"], job(found["id"])["error"]) == ("failed", "OOM")

    def test_a_job_stopped_while_forge_ran_it_is_cancelled(self, key, monkeypatch):
        import mc_plus_forge

        forge = Forge(monkeypatch)

        def run(tab, args, task, stop, settings=None, wanted=1):
            stop.cancel()
            raise mc_plus_forge.Stopped("Stopped before Forge began it.")

        forge.run = run
        monkeypatch.setattr(mc_plus_forge, "run", run)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "cancelled" and job(found["id"])["outputs"] == []

    def test_a_tab_whose_generate_was_not_found(self, key, monkeypatch):
        import mc_plus_forge

        Forge(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "wired", lambda tab: False)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        assert "Restart Forge" in job(found["id"])["error"]

    def test_a_macro_deleted_before_its_turn(self, key, monkeypatch):
        Forge(monkeypatch)
        record = macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        macros.delete(record["id"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == "The macro @krea.cat is gone."


class TestThePromptWrittenAgain:
    def test_the_model_writes_it_with_the_guide_and_the_job_runs_that(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        asked = []
        monkeypatch.setattr(jobs, "_refine", lambda job, record, token: (asked.append(job["draft"])
                                                                          or ("A ginger cat, 85mm", "")))
        macro("krea.cat")
        # The check's choice (mc_plus.check_question): a draft from a one-line answer.
        (found,) = made(key, [dict(call("krea.cat", "ginger cat"), checked=True)])
        jobs._work(jobs._next("forge"))
        assert asked == ["ginger cat"]
        assert job(found["id"])["prompt"] == "A ginger cat, 85mm" and job(found["id"])["refine"] is False
        assert forge.prepared[0]["prompt"] == "A ginger cat, 85mm"

    def test_a_draft_that_ran_as_written_says_why(self, key, monkeypatch):
        Forge(monkeypatch)
        monkeypatch.setattr(jobs, "_refine", lambda job, record, token: (job["draft"], "the model failed"))
        macro("krea.cat")
        (found,) = made(key, [dict(call("krea.cat", "ginger cat"), checked=True)])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["prompt"] == "ginger cat"
        assert job(found["id"])["note"].endswith(" Its draft ran as written: the model failed.")
        assert jobs.get(found["id"])["note"] == job(found["id"])["note"]

    def test_a_note_the_job_was_made_with_is_kept(self, key, monkeypatch):
        Forge(monkeypatch)
        monkeypatch.setattr(jobs, "_refine", lambda job, record, token: (job["draft"], "the model failed"))
        macro("krea.cat")
        (found,) = made(key, [dict(call("krea.cat", "ginger cat"), added=True)], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["note"] == ("The reply did not call it, so it ran from your "
                                            "message: your words were its draft. Its draft ran "
                                            "as written: the model failed.")

    def test_stopped_while_the_model_wrote(self, key, monkeypatch):
        forge = Forge(monkeypatch)

        def refine(job, record, token):
            jobs._cancels[job["id"]]["job"].cancel()
            return "x", ""

        monkeypatch.setattr(jobs, "_refine", refine)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat", " ")])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "cancelled" and forge.runs == []

    def test_stopped_while_the_model_wrote_nothing_is_cancelled_not_failed(self, key, monkeypatch):
        forge = Forge(monkeypatch)

        def refine(job, record, token):
            jobs._cancels[job["id"]]["job"].cancel()
            return "", "the model took too long"

        monkeypatch.setattr(jobs, "_refine", refine)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat", "")])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "cancelled" and forge.runs == []

    def test_a_job_stopped_before_its_turn_came_is_never_run(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        taken = jobs._next("forge")
        jobs._cancels[found["id"]]["job"].cancel()
        jobs._work(taken)
        assert job(found["id"])["state"] == "cancelled" and forge.runs == []

    def test_no_words_at_all_is_no_run(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        monkeypatch.setattr(jobs, "_refine", lambda job, record, token: ("", "the model wrote nothing"))
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat", "")])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == "No prompt was written for it." and forge.runs == []

    def test_what_the_model_puts_round_a_prompt_is_taken_off(self):
        assert jobs.clean_prompt('Prompt: "a cat on a mat"', False) == "a cat on a mat"
        assert jobs.clean_prompt('<macro name="x">  a dog </macro>', False) == "a dog"
        # A call with nothing in it is no prompt, and markup is never one.
        assert jobs.clean_prompt('<macro name="x"></macro>', False) == ""
        assert jobs.clean_prompt('A dog. <macro name="x"/>', False) == "A dog."
        assert jobs.clean_prompt("a dog</macro>", False) == "a dog"
        assert jobs.clean_prompt("```\nline one\nline two\n```", False) == "line one\nline two"
        assert jobs.clean_prompt("Final prompt: one\n\ntwo", True) == "one two"
        assert jobs.clean_prompt("“curly”", False) == "curly"
        assert len(jobs.clean_prompt("x" * 30000, False)) == jobs.MAX_PROMPT == 24000


class TestTheRefinePass:
    def ask(self, monkeypatch, events=None, request=object(), slow=False):
        import mc_llm_conversation_ops as ops

        seen = {}
        monkeypatch.setattr(ops, "plus_request", lambda key, instruction, tokens: (
            seen.update(instruction=instruction, tokens=tokens) or request))

        def conversation(request, token):
            seen["token"] = token
            if slow:
                token.event.wait(5)
                yield sessions.Event(sessions.CANCELLED, "")
                return
            yield from events

        monkeypatch.setattr(sessions, "conversation", conversation)
        return seen

    def test_the_final_prompt_from_the_draft_and_the_guide(self, key, monkeypatch):
        record = macro("krea.cat", guide="Describe the fur.")
        seen = self.ask(monkeypatch, [sessions.Event(sessions.CHUNK, "A"),
                                      sessions.Event(sessions.DONE, '"A tabby cat"')])
        (found,) = made(key, [call("krea.cat", "tabby")])
        assert jobs._refine(job(found["id"]), record, None) == ("A tabby cat", "")
        assert "Describe the fur." in seen["instruction"] and "tabby" in seen["instruction"]
        assert seen["tokens"] == jobs.REFINE_TOKENS

    def test_a_video_prompt_is_one_line(self, key, monkeypatch):
        record = macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        self.ask(monkeypatch, [sessions.Event(sessions.DONE, "a cat\nwalks")])
        (found,) = made(key, [call("ltx.cat")])
        assert jobs._refine(job(found["id"]), record, None) == ("a cat walks", "")

    def test_a_model_that_fails_or_cannot_be_asked_leaves_the_draft(self, key, monkeypatch):
        record = macro("krea.cat")
        (found,) = made(key, [call("krea.cat", "tabby")])
        self.ask(monkeypatch, [sessions.Event(sessions.FAILED, "no server")])
        assert jobs._refine(job(found["id"]), record, None) == ("tabby", "no server")
        self.ask(monkeypatch, request=None)
        assert jobs._refine(job(found["id"]), record, None) == ("tabby", "the conversation could not be read")

    def test_a_model_that_takes_too_long_is_stopped(self, key, monkeypatch):
        record = macro("krea.cat")
        (found,) = made(key, [call("krea.cat", "tabby")])
        monkeypatch.setattr(jobs, "REFINE_LIMIT_SECONDS", 0.05)
        seen = self.ask(monkeypatch, slow=True)
        started = time.monotonic()
        assert jobs._refine(job(found["id"]), record, None) == ("tabby", "the model took too long")
        assert time.monotonic() - started < 3 and seen["token"].is_set()


class TestTheSize:
    def test_the_macros_own_size(self):
        record = {"size": {"width": 640, "height": 960, "mode": "fixed"}, "target": "txt2img"}
        # Named by its table's shape; nothing was asked, so nothing is said of it.
        assert jobs._size_for(record, {}) == {"width": 640, "height": 960, "shape": "2:3",
                                              "asked": "", "note": ""}
        assert jobs._size_for({"size": None, "target": "txt2img"}, {}) is None

    def test_the_pictures_shape_at_the_macros_area_on_the_models_grid(self):
        source = types.SimpleNamespace(size=(1600, 900))
        forge = {"size": {"width": 1024, "height": 1024, "mode": "picture"}, "target": "img2img"}
        width, height = sides(jobs._size_for(forge, {"picture": source}))
        # On Img2Img's sliders: 64 a step from 64, as Forge Neo has them unless changed.
        assert width % 64 == 0 and height % 64 == 0
        assert abs(width / height - 16 / 9) < 0.05 and abs(width * height - 1024 * 1024) < 40000
        # A WanGP macro taken before WanGP said its sizes keeps the old grid of 32.
        wangp = {"size": {"width": 832, "height": 480, "mode": "picture"}, "target": "wangp"}
        width, height = sides(jobs._size_for(wangp, {"first": types.SimpleNamespace(size=(480, 832))}))
        assert width % 32 == 0 and height % 32 == 0 and height > width
        width, height = sides(jobs._size_for(wangp, {"first": types.SimpleNamespace(size=(1000, 700))}))
        assert (width, height) == (768, 544)
        # One that has WanGP's list takes the nearest size of it, and says nothing: it
        # was not asked for.
        listed = dict(wangp, resolutions=RESOLUTIONS)
        found = jobs._size_for(listed, {"first": types.SimpleNamespace(size=(480, 832))})
        assert sides(found) == (480, 832) and found["note"] == "" and found["shape"] == "9:16"

    def test_a_shape_too_thin_is_held_to_the_sides_a_macro_may_have(self):
        record = {"size": {"width": 512, "height": 512, "mode": "picture"}, "target": "txt2img"}
        width, height = sides(jobs._size_for(record, {"picture": types.SimpleNamespace(size=(10000, 10))}))
        assert (width, height) == (macros.MAX_SIDE, macros.MIN_SIDE)


class Mini:
    """minipaint_neo.wangp.macros as Conversation+ reads it."""

    def __init__(self, monkeypatch, phases, files=(), answer=None):
        import mc_wangp

        self.phases = list(phases)
        self.files = list(files)
        self.submitted, self.cancelled = [], []
        self.answer = answer or {"ok": True, "job_id": "w-1"}
        monkeypatch.setattr(mc_wangp, "macros_module", lambda: self)
        monkeypatch.setattr(jobs, "WANGP_POLL_SECONDS", 0.01)

    def submit(self, macro, prompt, images=None, size=None, loras=None):
        self.submitted.append({"macro": macro, "prompt": prompt, "images": images, "size": size,
                               "loras": loras})
        return self.answer

    def status(self, job_id):
        phase = self.phases.pop(0) if len(self.phases) > 1 else self.phases[0]
        return phase if isinstance(phase, dict) else {"found": True, "phase": phase}

    def output_files(self, job_id):
        return self.files

    def cancel(self, job_id):
        self.cancelled.append(job_id)
        return {"ok": False}


class TestAWanGPJob:
    def test_a_video_from_a_first_frame(self, key, monkeypatch, tmp_path):
        from PIL import Image

        video = tmp_path / "clip.mp4"
        video.write_bytes(b"not really a video")
        mini = Mini(monkeypatch, [{"found": True, "phase": "queued"},
                                  {"found": True, "phase": "running", "stage": "Step 3 / 8"},
                                  "done"], [video])
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video",
              size={"width": 832, "height": 480}, loras=[{"name": "Slow", "weight": 1}])
        mc_plus.keep_original("you.jpg", Image.new("RGB", (64, 64), "red"))
        mc_plus.number_pictures(key, ["you.jpg"])
        (found,) = made(key, [call("ltx.go", "it walks", first="@image.1")], named=["ltx.go"])
        jobs._work(jobs._next("wangp"))
        done = job(found["id"])
        assert done["state"] == "done" and done["wangp_job"] == "w-1"
        (sent,) = mini.submitted
        assert sent["macro"] == {"snapshot": {"model_type": "ltx23"}, "target": {"model": "ltx23"},
                                 "model": "ltx23"}
        assert sent["prompt"] == "it walks" and sent["size"] == {"width": 832, "height": 480}
        assert sent["images"]["start"].size == (64, 64) and "end" not in sent["images"]
        # Not the snapshot's own LoRAs, so every one goes with its token (2026-12-10).
        assert sent["loras"] == [{"name": "Slow", "weight": 1.0, "multiplier": "1"}]
        assert done["outputs"] == [{"kind": "video", "number": 1, "width": 832, "height": 480,
                                    "type": "mp4", "seed": done["seed"]}]
        assert mc_plus.state(key)["videos"] == {"plus:" + found["id"] + ":1": 1}

    def test_a_videos_first_frame_is_kept_as_it_is_made_and_is_all_its_card_is_handed(
            self, key, monkeypatch, tmp_path):
        """2026-12-24: "I would rather them actually use a cached thumbnail"."""
        import mc_llm_video
        import mc_plus_api
        from PIL import Image

        video = tmp_path / "clip.mp4"
        video.write_bytes(b"a video")
        read = []
        monkeypatch.setattr(mc_llm_video, "first_picture",
                            lambda path: read.append(path) or Image.new("RGB", (1280, 720), "red"))
        Mini(monkeypatch, ["done"], [video])
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert read == [video], "before anything asked"

        path, kind = mc_plus_api.output(found["id"], "1", small=True)
        assert kind == "image/jpeg" and path.parent == jobs.outputs_root()
        with Image.open(path) as opened:
            assert opened.size == (384, 216)
        assert read == [video], "read once"
        assert mc_plus_api.output(found["id"], "1") == (video, "video/mp4")
        assert [one.name for one in jobs.outputs_root().iterdir()] == [path.name], "no part left"
        jobs.forget(key)
        assert not path.exists()

    @pytest.mark.parametrize("name, small", [("clip.mp4", None), ("clip.gif", "image/gif")])
    def test_a_video_whose_first_frame_cannot_be_read_is_never_handed_as_its_thumbnail(
            self, key, monkeypatch, tmp_path, name, small):
        import mc_plus_api

        clip = tmp_path / name
        clip.write_bytes(b"not really a video")
        Mini(monkeypatch, ["done"], [clip])
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        answered = mc_plus_api.output(found["id"], "1", small=True)
        assert (answered and answered[1]) == small

    def test_wangp_is_handed_capital_and_and_or_in_lower_case(self, key, monkeypatch):
        """mc_prompt_capitals, for a video as for a picture: "that's for every image and
        media we create" (2026-12-19)."""
        mini = Mini(monkeypatch, ["done"], [])
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        made(key, [call("ltx.cat", "a cat walks AND runs OR jumps")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        (sent,) = mini.submitted
        assert sent["prompt"] == "a cat walks and runs or jumps"

    def test_a_picture_wangp_made_is_kept_as_a_picture_of_the_conversation(self, key, monkeypatch,
                                                                         tmp_path):
        frame = picture(tmp_path, "frame.png", (40, 30))
        Mini(monkeypatch, ["done"], [frame])
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert job(found["id"])["outputs"][0]["kind"] == "image"
        assert job(found["id"])["outputs"][0]["number"] == 1

    def test_what_wangp_refused_is_said_in_its_words(self, key, monkeypatch):
        Mini(monkeypatch, ["done"], answer={"ok": False, "message": "WanGP is not running."})
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert job(found["id"])["error"] == "WanGP is not running."

    def test_a_job_wangp_failed_or_lost(self, key, monkeypatch):
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        Mini(monkeypatch, [{"found": True, "phase": "failed", "error": {"message": "Out of VRAM"}}])
        (first,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert job(first["id"])["error"] == "Out of VRAM"
        Mini(monkeypatch, [{"found": False}])
        (second,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert job(second["id"])["error"] == "WanGP's queue no longer has the job."
        Mini(monkeypatch, ["done"], [])
        (third,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert job(third["id"])["error"] == "WanGP finished without a file."

    def test_a_stopped_job_is_taken_out_of_wangps_queue(self, key, monkeypatch):
        mini = Mini(monkeypatch, [{"found": True, "phase": "queued"}])
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        taken = jobs._next("wangp")
        worker = threading.Thread(target=jobs._work, args=(taken,))
        worker.start()
        for _ in range(200):
            if job(found["id"])["wangp_job"]:
                break
            time.sleep(0.01)
        jobs.cancel(found["id"])
        worker.join(5)
        assert job(found["id"])["state"] == "cancelled" and mini.cancelled == ["w-1"]

    def test_without_mini_paints_half(self, key, monkeypatch):
        import mc_wangp

        monkeypatch.setattr(mc_wangp, "macros_module", lambda: None)
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert "Update Mini Paint NEO" in job(found["id"])["error"]


@pytest.fixture
def conversation(data):
    """A Conversation+ thread whose last reply calls two macros, saved as a reply is."""
    from prompt_master.chat.history import ASSISTANT, USER, ChatStore

    chats = ChatStore(data / "chats")
    found = chats.new("Ada")
    found.append(USER, "a cat, then make it night")
    text = 'Here.\n<macro name="krea.cat">a cat</macro>\n<macro name="krea.fix" picture="@step.1">night</macro>\nDone?'
    found.append(ASSISTANT, text)
    key = Key(character="Ada", thread_id=found.identifier)
    mc_plus.set_state(key, on=True)
    macro("krea.cat", sheet=SHEET)
    macro("krea.fix", kind="edit")
    ids = [jobs.new_id(), jobs.new_id()]
    mc_plus.keep_jobs(found, text, ids)
    chats.save(found)
    jobs.create(key, mc_plus.calls(text), ids, named=["krea.cat", "krea.fix"])
    return types.SimpleNamespace(chats=chats, key=key, ids=ids, text=text, thread=found)


def reread(conversation):
    return conversation.chats.load("Ada", conversation.thread.identifier)


class TestWritingTheResult:
    def test_each_result_goes_after_its_call_and_the_reply_keeps_its_jobs(self, conversation):
        first, second = conversation.ids
        with jobs._lock:
            job(first)["outputs"] = [{"kind": "image", "number": 4}]
            job(first)["prompt"] = "a tabby cat, 85mm"
            jobs._end_locked(job(first), jobs.DONE)
        assert jobs._write_result(job(first)) == "written"
        text = reread(conversation).messages[-1].text
        assert text == ('Here.\n<macro name="krea.cat">a tabby cat, 85mm</macro>\n'
                        '[@image.4 made by @krea.cat]\n'
                        '<macro name="krea.fix" picture="@step.1">night</macro>\nDone?')
        with jobs._lock:
            jobs._end_locked(job(second), jobs.CANCELLED)
        assert jobs._write_result(job(second)) == "written"
        thread = reread(conversation)
        assert thread.messages[-1].text.endswith('night</macro>\n[@krea.fix was cancelled]\nDone?')
        assert mc_plus.kept_jobs(thread) == {mc_plus.digest(thread.messages[-1].text): [first, second]}

    def test_a_result_waits_while_a_reply_is_being_written_into_the_thread(self, conversation):
        first, _ = conversation.ids
        with jobs._lock:
            jobs._end_locked(job(first), jobs.FAILED, "OOM")
        chats = service.chats()
        store_module.claim(chats, conversation.key, "op-busy", {"action": "send", "page_id": "p"})
        try:
            assert jobs._write_result(job(first)) == "busy"
            assert jobs.write_pending() is True and job(first)["written"] is False
        finally:
            store_module.release(chats, conversation.key, "op-busy")
        assert jobs.write_pending() is False and job(first)["written"] is True
        assert "[@krea.cat did not run: OOM]" in reread(conversation).messages[-1].text

    def test_a_result_given_up_after_an_hour_of_waiting(self, conversation, monkeypatch):
        first, _ = conversation.ids
        with jobs._lock:
            jobs._end_locked(job(first), jobs.FAILED, "OOM")
            job(first)["finished"] = time.time() - jobs.RESULT_LIMIT_SECONDS - 1
        monkeypatch.setattr(jobs, "_write_result", lambda job: "busy")
        assert jobs.write_pending() is False and job(first)["written"] is True

    def test_a_reply_that_is_gone_takes_nothing(self, conversation):
        first, _ = conversation.ids
        thread = reread(conversation)
        thread.messages[-1].versions = ["something else"]
        conversation.chats.save(thread)
        with jobs._lock:
            jobs._end_locked(job(first), jobs.DONE)
        assert jobs._write_result(job(first)) == "gone"
        assert reread(conversation).messages[-1].text == "something else"

    def test_a_result_is_written_once(self, conversation):
        first, _ = conversation.ids
        with jobs._lock:
            jobs._end_locked(job(first), jobs.DISMISSED)
        assert jobs.write_pending() is False
        jobs.write_pending()
        assert reread(conversation).messages[-1].text.count("[@krea.cat was not run]") == 1

    def test_run_again_is_a_new_job_on_the_same_reply(self, conversation):
        first, _ = conversation.ids
        with jobs._lock:
            job(first)["prompt"] = "a tabby cat"
            jobs._end_locked(job(first), jobs.FAILED, "OOM")
        fresh = jobs.again(first)
        assert fresh["id"] != first and fresh["state"] == "queued" and fresh["refine"] is False
        assert fresh["prompt"] == "a tabby cat" and fresh["step"] == 1
        thread = reread(conversation)
        assert mc_plus.kept_jobs(thread)[mc_plus.digest(conversation.text)] == \
            conversation.ids + [fresh["id"]]
        with pytest.raises(jobs.Refused, match="has not finished"):
            jobs.again(fresh["id"])

    def test_run_again_of_an_early_call_is_no_replys_early_call(self, conversation):
        # 2026-12-21: a reply being written fills its frames with its own early calls
        # alone; Again's run is the saved reply's, never an early call of any.
        first, _ = conversation.ids
        with jobs._lock:
            job(first).update({jobs.EARLY: True, jobs.FOR_REPLY: "op-1"})
            jobs._end_locked(job(first), jobs.DONE)
        fresh = jobs.again(first)
        assert not any(mark in fresh for mark in (jobs.EARLY, jobs.FOR_REPLY, jobs.DROPPED))

    def test_run_again_runs_at_the_settings_its_call_changed(self, conversation):
        first, _ = conversation.ids
        macros.update(macros.get("krea.cat")["id"], {"editable": ["steps"]})
        with jobs._lock:
            job(first)["changes"] = {"steps": 40}
            job(first)["note"] = "@krea.cat does not let the model change cfg_scale: it ran as the macro has it."
            jobs._end_locked(job(first), jobs.DONE)
        fresh = jobs.again(first)
        assert fresh["changes"] == {"steps": 40} and fresh["note"] == ""

    def test_run_again_runs_only_what_its_macro_still_lets_the_model_change(self, conversation):
        # A job run while a setting was ticked: Again, once it is not, runs as the macro
        # has it, and its card says no change from the moment it is queued.
        first, second = conversation.ids
        macros.update(macros.get("krea.cat")["id"], {"editable": ["seed"]})
        with jobs._lock:
            job(first)["changes"] = {"steps": 40, "seed": 3}
            job(second)["changes"] = {"steps": 40}
            jobs._end_locked(job(first), jobs.DONE)
            jobs._end_locked(job(second), jobs.DONE)
        assert jobs.again(first)["changes"] == {"seed": 3}
        # A macro that is gone keeps what the job had: its run fails for the macro.
        macros.delete(macros.get("krea.fix")["id"])
        assert jobs.again(second)["changes"] == {"steps": 40}

    def test_a_deleted_thread_takes_its_jobs_and_their_pictures(self, conversation, monkeypatch, data):
        Forge(monkeypatch)
        first, second = conversation.ids
        jobs._work(jobs._next("forge"))
        kept = data / jobs.OUTPUTS_DIRNAME / (first + "-1.png")
        assert kept.is_file() and job(second)["state"] == "queued"
        jobs.forget(conversation.key)
        assert not kept.exists() and first not in jobs._jobs and second not in jobs._jobs
        assert jobs.for_thread(conversation.key) == []


class TestServed:
    def test_a_picture_from_its_file_and_a_video_from_wangps(self, key, monkeypatch, tmp_path):
        Forge(monkeypatch)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        where, kind = jobs.served(found["id"], 1)
        assert kind == "image/png" and where.name == found["id"] + "-1.png"
        assert jobs.served(found["id"], 2) is None and jobs.served("jdeadbeefdeadbeef", 1) is None
        video = tmp_path / "clip.webm"
        video.write_bytes(b"x")
        Mini(monkeypatch, ["done"], [video])
        macro("ltx.cat", target="wangp", family="ltx23", kind="video")
        (clip,) = made(key, [call("ltx.cat")], named=["ltx.cat"])
        jobs._work(jobs._next("wangp"))
        assert jobs.served(clip["id"], 1) == (video, "video/webm")


# ------------------------------------------------------- the settings a call changes --


SHEET = [
    {"key": "size", "name": "Size", "value": "1024x768", "type": "size"},
    {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 27, "min": 1, "max": 150},
    {"key": "sampler", "name": "Sampler", "value": "Euler", "type": "choice", "at": 28,
     "choices": ["Euler", "DPM++ 2M"]},
    {"key": "seed", "name": "Seed", "value": 1234, "type": "int", "at": 31},
    {"key": "model", "name": "Model", "value": "k.st", "type": "fixed"},
    {"key": "clip_skip", "name": "Clip skip", "value": 2, "type": "int", "option": True, "default": 1},
]


def lines(caplog) -> list:
    return [record.getMessage().split("]: ", 1)[-1] for record in caplog.records]


class TestACallsSettings:
    def test_the_settings_a_call_changes_are_kept_with_its_job_and_shown(self, key):
        macro("krea.cat", sheet=SHEET, editable=["steps", "sampler"])
        (found,) = made(key, [call("krea.cat", settings={"steps": "40", "sampler": "dpm++ 2m",
                                                         "type": "image"})], named=["krea.cat"])
        assert found["changes"] == {"steps": 40, "sampler": "DPM++ 2M"} and found["note"] == ""
        assert jobs.get(found["id"])["changes"] == {"steps": 40, "sampler": "DPM++ 2M"}

    def test_what_a_call_may_not_change_runs_as_the_macro_has_it_and_its_card_says_why(self, key):
        macro("krea.cat", sheet=SHEET, editable=["steps", "seed"])
        (found,) = made(key, [call("krea.cat", settings={"steps": "x", "sampler": "Euler", "clip_skip": 1,
                                                         "model": "other.st", "seed": 3})],
                        named=["krea.cat"])
        assert found["changes"] == {"seed": 3}
        assert found["note"] == ('steps is a number, not "x". It ran as the macro has it. '
                                 "@krea.cat does not let the model change sampler: it ran as the macro "
                                 "has it. @krea.cat does not let the model change clip_skip: it ran as "
                                 "the macro has it.")

    def test_what_the_reply_was_left_without_is_said_on_its_card(self, key):
        # mc_plus.settle leaves a setting the macro does not let the model change out of
        # the reply and hands it over as ``refused``: the card says it ran as the macro has it.
        macro("krea.cat", sheet=SHEET)
        (found,) = made(key, [dict(call("krea.cat"), refused={"steps": "20", "type": "image"})],
                        named=["krea.cat"])
        assert found["changes"] == {}
        assert found["note"] == "@krea.cat does not let the model change steps: it ran as the macro has it."

    def test_a_run_changes_only_what_its_macro_lets_the_model_change_as_it_runs(self, key, monkeypatch):
        # A change kept on a job from before -- Again on an older job, a tick taken off
        # while it waited -- runs as the macro has it.
        forge = Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET, editable=["steps", "seed"])
        (found,) = made(key, [call("krea.cat", settings={"steps": 20, "seed": 7})], named=["krea.cat"])
        assert found["changes"] == {"steps": 20, "seed": 7}
        macros.update(record["id"], {"editable": ["seed"]})
        jobs._work(jobs._next("forge"))
        (given,) = forge.prepared
        # The seed is the run's own, handed apart from the other changes.
        assert given["changes"] == {} and given["seed"] == 7
        done = job(found["id"])
        assert done["changes"] == {"seed": 7}
        assert done["seed"] == 7 and done["seed_fixed"] is True and done["seed_asked"] == "7"

    def test_a_checked_call_keeps_both_sentences(self, key):
        macro("krea.cat", sheet=SHEET, editable=[])
        (found,) = made(key, [dict(call("krea.cat", settings={"steps": 9}), checked=True)])
        assert found["note"].startswith("The reply called no macro, so the model was asked again")
        assert found["note"].endswith("@krea.cat does not let the model change steps: it ran as the "
                                      "macro has it.")

    def test_a_forge_job_runs_at_its_snapshots_settings_with_the_calls_changes(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        record = macros.create(target="txt2img", family="krea2", kind="image", name="krea.cat",
                               settings=dict(SETTINGS, options={"Clip skip": 2}), sheet=SHEET,
                               size={"width": 640, "height": 960}, editable=["steps", "size"])
        made(key, [call("krea.cat", settings={"steps": 40, "size": "1010x770"})], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        (given,) = forge.prepared
        # The size is the run's own, handed apart from the other changes.
        assert given["changes"] == {"steps": 40}
        assert given["options"] == {"Clip skip": 2} and given["sheet"] == record["sheet"]
        # The size asked for, as Forge's sliders take it, over the macro's own -- and said.
        assert given["size"] == {"width": 1024, "height": 768}
        done = jobs.for_thread(key)[-1]
        assert done["size"]["asked"] == "1010x770"
        assert done["note"] == ("1010x770 is not a size Forge's sliders take (64 to 4096, in steps "
                                "of 64): it ran at 1024x768.")

    def test_a_snapshot_that_is_not_generates_own_asks_for_it_again(self, key, monkeypatch, caplog):
        import mc_plus_forge

        forge = Forge(monkeypatch)

        def stale(tab, frozen, **given):
            raise mc_plus_forge.Stale(mc_plus_forge.STALE)

        monkeypatch.setattr(mc_plus_forge, "prepared", stale)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        assert job(found["id"])["state"] == "failed" and forge.runs == []
        assert job(found["id"])["error"] == "@krea.cat: " + mc_plus_forge.STALE
        assert (f"Conversation+ macro @{TAG('krea.cat')}'s snapshot does not hold Generate's own settings; "
                "it is to be taken again") in lines(caplog)

    def test_settings_that_cannot_be_laid_out_say_to_take_the_snapshot_again(self, key, monkeypatch):
        import mc_plus_forge

        Forge(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "prepared", lambda tab, frozen, **given: [][1])
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == ("Its settings could not be laid out for Generate "
                                             "(IndexError). Take its snapshot again: Macros…, Edit, "
                                             "Retake snapshot.")

    def test_a_wangp_job_puts_the_changes_into_wangps_settings_by_wangps_keys(self, key, monkeypatch):
        mini = Mini(monkeypatch, ["done"])
        snapshot = {"model_type": "ltx2_22B_distilled",
                    "settings": {"num_inference_steps": 8, "NAG_scale": 1.0, "seed": -1,
                                 "resolution": "832x480"}}
        macros.create(target="wangp", family="ltx23", kind="video", name="ltx.walk",
                      settings={"snapshot": snapshot, "target": "ltx23", "model": {"type": "x"}},
                      sheet=macros.wangp_sheet(snapshot["settings"]),
                      editable=["size", "num_inference_steps", "nag_scale"])
        made(key, [call("ltx.walk", "it walks", settings={"num_inference_steps": "12", "NAG-scale": "1.5",
                                                          "size": "1010x770", "seed": 5})],
             named=["ltx.walk"])
        jobs._work(jobs._next("wangp"))
        (sent,) = mini.submitted
        done = jobs.for_thread(key)[-1]
        # The seed the run chose goes in as WanGP's: the call's 5 is not one it may set.
        assert isinstance(done["seed"], int) and done["seed_fixed"] is False
        assert sent["macro"]["snapshot"] == {
            "model_type": "ltx2_22B_distilled",
            "settings": {"num_inference_steps": 12, "NAG_scale": 1.5, "seed": done["seed"],
                         "resolution": "832x480"}}
        # Taken before WanGP said its model's sizes: it runs at its own, and says why.
        assert sent["size"] == {"width": 832, "height": 480}
        assert mc_plus_size.UNKNOWN.format(name="ltx.walk") in done["note"]
        # The macro's own snapshot is as it was.
        assert macros.get("ltx.walk")["settings"]["snapshot"] == snapshot

    def test_a_snapshot_is_changed_only_by_what_its_sheet_says_may_change(self):
        record = {"sheet": [{"key": "size", "name": "resolution", "type": "size"},
                            {"key": "steps", "name": "num_inference_steps", "type": "int"},
                            {"key": "model", "name": "model_filename", "type": "fixed"}]}
        snapshot = {"settings": {"num_inference_steps": 8}}
        assert jobs.changed_snapshot(snapshot, record, {}) is snapshot
        assert jobs.changed_snapshot(snapshot, record, {"steps": 3}) == {"settings": {"num_inference_steps": 3}}
        assert snapshot == {"settings": {"num_inference_steps": 8}}
        assert jobs.changed_snapshot(snapshot, record, {"size": "64x64", "model": "x", "other": 1}) is snapshot
        assert jobs.changed_snapshot(None, record, {"steps": 2}) is None
        # A snapshot holding no settings is no job with the changes alone: it goes as it
        # is, for Mini Paint to refuse.
        empty = {"target": "wangp"}
        assert jobs.changed_snapshot(empty, record, {"steps": 2}) is empty
        assert jobs.changed_snapshot({"settings": None}, record, {"steps": 2}) == {"settings": None}

    def test_a_size_asked_for_is_on_the_models_grid_and_within_the_sides_a_macro_may_have(self):
        forge = {"size": {"width": 640, "height": 960, "mode": "picture"}, "target": "img2img"}
        picture = {"picture": types.SimpleNamespace(size=(1600, 900))}
        found = jobs._size_for(forge, picture, {"size": "1010x770"})
        assert sides(found) == (1024, 768) and found["asked"] == "1010x770" and found["shape"] == "4:3"
        assert found["note"] == ("1010x770 is not a size Forge's sliders take (64 to 2048, in steps "
                                 "of 64): it ran at 1024x768.")
        # Within Img2Img's sliders: 64 to 2048.
        assert sides(jobs._size_for(forge, picture, {"size": "5000x30"})) == (2048, 64)
        # One on the grid runs as asked, and says nothing.
        found = jobs._size_for(forge, picture, {"size": "1344x768"})
        assert sides(found) == (1344, 768) and found["note"] == "" and found["shape"] == "16:9"
        # A WanGP macro with WanGP's list: the nearest of it.
        wangp = {"size": None, "target": "wangp", "name": "ltx.walk", "resolutions": RESOLUTIONS}
        found = jobs._size_for(wangp, {}, {"size": "1010x770"})
        assert sides(found) == (1280, 720)
        assert found["note"] == ("1010x770 is not a size WanGP offers for this model: it ran at "
                                 "1280x720, the nearest.")
        assert sides(jobs._size_for(wangp, {}, {"size": "832x480"})) == (832, 480)
        # Without it, nothing it is asked changes its size: it runs at its own.
        unknown = {"size": None, "target": "wangp", "name": "ltx.walk"}
        assert jobs._size_for(unknown, {}, {"size": "1010x770"}) == {
            "note": mc_plus_size.UNKNOWN.format(name="ltx.walk")}
        assert jobs._size_for(unknown, {}, {"steps": 3}) is None



class TestAFailureIsInTheLog:
    """Every red or amber line the page shows has a line in the log (the standing rule).
    2026-12-12: a card said "TypeError: 'float' object cannot be interpreted as an
    integer" and model_chain.log only "Conversation+ job for @object.info failed"."""

    FORGES = "TypeError: 'float' object cannot be interpreted as an integer"

    @pytest.fixture(autouse=True)
    def fresh(self):
        import mc_log_shown

        mc_log_shown.forget()
        yield
        mc_log_shown.forget()

    @staticmethod
    def said(record) -> str:
        """A record's line without the time the logger stamps into it."""
        return re.sub(r"^Model Chain \[[\d:.]+\]:", "Model Chain:", record.getMessage())

    def lines(self, caplog, level=None):
        return [self.said(record) for record in caplog.records
                if record.name == "model_chain" and (level is None or record.levelno == level)]

    def test_forges_own_failure_says_its_words_and_where_its_traceback_is(self, key, monkeypatch,
                                                                          caplog):
        import mc_plus_forge

        Forge(monkeypatch, fail=mc_plus_forge.Failed(self.FORGES))
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"] == self.FORGES
        (record,) = [one for one in caplog.records if "Generate failed" in self.said(one)]
        assert self.said(record) == (f"Model Chain: Conversation+ macro @{TAG('krea.cat')}: Forge's Generate "
                                       f"failed: {self.FORGES} -- Forge's console has its traceback")
        assert record.levelno == logging.WARNING and record.exc_info is None
        # Written once: the card that shows the same words adds no line of its own.
        assert not [line for line in self.lines(caplog) if " showed: " in line]

    def test_one_raised_on_the_way_to_forge_goes_with_its_traceback(self, key, monkeypatch, caplog):
        Forge(monkeypatch, fail=ValueError("the arguments did not fit"))
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        (record,) = [one for one in caplog.records if "Generate failed" in self.said(one)]
        assert self.said(record) == (f"Model Chain: Conversation+ macro @{TAG('krea.cat')}: Forge's Generate "
                                       "failed: the arguments did not fit")
        assert record.exc_info is not None and record.exc_info[0] is ValueError
        assert job(found["id"])["error"] == "the arguments did not fit"
        assert not [line for line in self.lines(caplog) if " showed: " in line]

    @pytest.mark.parametrize("words", [
        "TypeError: " + "the arguments did not fit; " * 30,
        "RuntimeError: @object.info.attach.tmpcnssi7yx.png could not be run",
    ], ids=["longer than a card keeps", "naming an object's macro"])
    def test_forges_words_are_written_once_whatever_they_hold(self, key, monkeypatch, caplog,
                                                             words):
        """The card keeps the words cut to what it shows, an object's macro named without
        its file, and the log's line with their cause stands for them as they are there."""
        import mc_plus_forge

        Forge(monkeypatch, fail=mc_plus_forge.Failed(words))
        macro("krea.cat")
        made(key, [call("krea.cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        lines = self.lines(caplog)
        assert len([line for line in lines if "Generate failed" in line]) == 1
        assert not [line for line in lines if " showed: " in line]
        assert not [line for line in lines if "tmpcnssi7yx" in line]

    def test_a_cards_error_is_a_line_of_its_own_once(self, key, monkeypatch, caplog):
        Forge(monkeypatch)
        record = macro("krea.cat")
        made(key, [call("krea.cat"), call("krea.cat", "a dog")], named=["krea.cat"])
        macros.delete(record["id"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
            jobs._work(jobs._next("forge"))
        assert self.lines(caplog, logging.WARNING) == [
            f"Model Chain: Conversation+'s card for @{TAG('krea.cat')} showed: The macro @{TAG('krea.cat')} is gone."]

    def test_one_made_failed_says_why_too(self, key, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            made(key, [call("krea.nowhere")], named=["krea.nowhere"])
        assert (f"Model Chain: Conversation+'s card for @{TAG('krea.nowhere')} showed: There is no macro "
                f"called @{TAG('krea.nowhere')}.") in self.lines(caplog, logging.WARNING)

    def test_one_that_never_started_says_why_too(self, key, caplog):
        import mc_log_shown

        macro("krea.cat")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            (found,) = made(key, [dict(call("krea.cat"), cut=True)], named=["krea.cat"])
        assert job(found["id"])["state"] == jobs.NOT_STARTED
        assert (f"Model Chain: Conversation+'s card for @{TAG('krea.cat')} showed: "
                f"{mc_log_shown.plain(jobs.CUT_CALL)}") in self.lines(caplog, logging.WARNING)

    def test_an_objects_macro_is_named_without_its_file(self, key, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            made(key, [call("object.info.attach.tmpcnssi7yx.png")],
                 named=["object.info.attach.tmpcnssi7yx.png"])
        lines = self.lines(caplog)
        assert ("Model Chain: Conversation+'s card for @object.info showed: There is no macro "
                "called @object.info.") in lines
        assert not [line for line in lines if "tmpcnssi7yx" in line]

    def test_what_a_card_quotes_is_left_out(self, key, monkeypatch, caplog):
        Forge(monkeypatch, fail=RuntimeError('No LoRA named "my secret.safetensors" here'))
        macro("krea.cat")
        made(key, [call("krea.cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        assert not [line for line in self.lines(caplog) if "secret" in line]

    def test_settings_that_could_not_be_laid_out_are_written_once_with_their_cause(
            self, key, monkeypatch, caplog):
        import mc_plus_forge

        Forge(monkeypatch)

        def broken(tab, frozen, **given):
            raise IndexError("list index out of range")

        monkeypatch.setattr(mc_plus_forge, "prepared", broken)
        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        assert job(found["id"])["error"].startswith("Its settings could not be laid out for "
                                                    "Generate (IndexError).")
        warnings = [one for one in caplog.records if one.levelno == logging.WARNING]
        assert [self.said(one) for one in warnings] == [
            "Model Chain: a Conversation+ macro's settings could not be laid out for Generate"]
        assert warnings[0].exc_info is not None

    def test_a_job_that_raised_is_written_once_with_its_traceback(self, key, monkeypatch, caplog):
        class Over(BaseException):
            pass

        macro("krea.cat")
        (found,) = made(key, [call("krea.cat")], named=["krea.cat"])
        taken = jobs._next("forge")
        handed = iter([taken])

        def next_one(lane):
            try:
                return next(handed)
            except StopIteration:
                raise Over() from None

        def broken(job):
            raise ValueError("boom")

        monkeypatch.setattr(jobs, "_next", next_one)
        monkeypatch.setattr(jobs, "_work", broken)
        with caplog.at_level(logging.INFO, logger="model_chain"), pytest.raises(Over):
            jobs._lane("forge")
        assert job(found["id"])["error"] == "ValueError: boom"
        warnings = [one for one in caplog.records if one.levelno == logging.WARNING]
        assert [self.said(one) for one in warnings] == [
            f"Model Chain: a Conversation+ job for @{TAG('krea.cat')} failed"]
        assert warnings[0].exc_info is not None
