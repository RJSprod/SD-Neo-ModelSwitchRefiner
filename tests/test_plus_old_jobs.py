"""Conversation+'s older jobs, 2026-12-24: one past the newest keeps its record in a file
of its own, and one dropped before is made again from its reply, its thread's numbers and
its pictures. The user, of threads whose pictures were gone from the list and the cards:
"can we initialize it?", "fix the old picture cards first" (docs/28 §111)."""

from __future__ import annotations

import json
import os

import pytest

import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_media
import mc_llm_paths
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_old_jobs as old
from mc_llm_conversation_store import Key

SETTINGS = {"tab": "txt2img", "values": [], "scripts": [], "alwayson": [], "width": 1024,
            "height": 1024, "seed": 7, "prompt": "", "negative": "", "options": {}}


def info(prompt, seed=41, size="1344x768", typed=None):
    said = f"{prompt}\nNegative prompt: blur\nSteps: 8, Seed: {seed}, Size: {size}, Model: krea"
    return said + (f", msr_prompt_positive: {json.dumps(typed)}" if typed else "")


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    service.reset()
    store_module.registry.reset()
    jobs.reset()
    mc_plus.forget_inherited()
    macros.create(target="txt2img", family="krea2", kind="image", name="krea.cat",
                  settings=dict(SETTINGS))
    yield tmp_path
    jobs.reset()
    mc_plus.forget_inherited()
    service.reset()
    store_module.registry.reset()


def picture(job_id, index=1, said="", at=None, size=(64, 32)):
    from PIL import Image, PngImagePlugin

    where = jobs.outputs_root() / f"{job_id}-{index}.png"
    where.parent.mkdir(parents=True, exist_ok=True)
    held = PngImagePlugin.PngInfo()
    if said:
        held.add_text("parameters", said)
    Image.new("RGB", size, "red").save(where, pnginfo=held)
    if at:
        os.utime(where, (at, at))
    return f"plus:{job_id}:{index}"


def job_id(at):
    return "j%016x" % at


class Thread:
    def __init__(self, data, text, ids, who="Ada", ident=""):
        from prompt_master.chat.history import ASSISTANT, USER, ChatStore

        self.chats = ChatStore(data / "chats")
        self.held = self.chats.new(who)
        if ident:
            self.held.identifier = ident
        self.held.append(USER, "a cat")
        self.held.append(ASSISTANT, text)
        self.key = Key(character=who, thread_id=self.held.identifier)
        mc_plus.set_state(self.key, on=True)
        mc_plus.keep_jobs(self.held, text, ids)
        self.save()

    def save(self):
        self.chats.save(self.held)

    def jobs(self):
        return {job["id"]: job for job in jobs.for_thread(self.key)}


A, B, C, D = (job_id(at) for at in (1, 2, 3, 4))


class TestPastTheNewest:
    def made(self, data, count=5):
        ids = [job_id(at) for at in range(count)]
        text = "\n".join(f'<macro name="krea.cat">cat {at}</macro>' for at in range(count))
        thread = Thread(data, text, ids)
        jobs.create(thread.key, mc_plus.calls(text), ids, named=["krea.cat"])
        for at, one in enumerate(ids):
            held = jobs._jobs[one]
            record = picture(one)
            held.update(state=jobs.DONE, written=True, created=100.0 + at, finished=200.0 + at,
                        macro_id=macros.get("krea.cat")["id"], prompt=f"cat {at}", seed=at,
                        ran={"seed": at},
                        outputs=[{"kind": "image", "number": mc_plus.number_pictures(
                            thread.key, [record])[record], "file": f"{one}-1.png", "seed": at,
                            "width": 64, "height": 32}])
        return thread, ids

    def test_they_are_kept_in_files_of_their_own_and_shown_as_they_were(self, data, monkeypatch):
        monkeypatch.setattr(jobs, "MAX_KEPT", 2)
        thread, ids = self.made(data)
        before = thread.jobs()
        jobs._save()
        assert jobs.flush()
        assert list(jobs._jobs) == ids[3:]
        assert sorted(path.stem for path in old.root().glob("*.json")) == ids[:3]
        assert len(json.loads(jobs.path().read_text())["jobs"]) == 2
        jobs.reset()                                     # a restart
        after = thread.jobs()
        assert list(after) == ids and after == before
        assert not any(job.get("rebuilt") for job in after.values())
        assert [job["state"] for job in jobs.for_ids(ids)] == ["done"] * 5
        assert jobs.get(ids[0])["prompt"] == "cat 0"
        assert jobs.served(ids[0], 1)[1] == "image/png"
        assert mc_llm_media.made_by(thread.key, "image", 1)["prompt"] == "cat 0"
        assert jobs.media_seed(thread.key, "image", 1) == 0

    def test_one_that_cannot_be_put_by_stays(self, data, monkeypatch):
        monkeypatch.setattr(jobs, "MAX_KEPT", 2)
        monkeypatch.setattr(old, "keep", lambda job: False)
        _thread, ids = self.made(data)
        jobs._save()
        assert jobs.flush()
        assert list(jobs._jobs) == ids

    def test_one_still_to_run_or_to_be_written_is_never_put_by(self, data, monkeypatch):
        monkeypatch.setattr(jobs, "MAX_KEPT", 1)
        _thread, ids = self.made(data)
        jobs._jobs[ids[0]]["state"] = jobs.PROPOSED
        jobs._jobs[ids[1]]["written"] = False
        jobs._put_by()
        assert list(jobs._jobs) == ids[:2]

    def test_again_runs_an_old_one(self, data, monkeypatch):
        monkeypatch.setattr(jobs, "MAX_KEPT", 1)
        thread, ids = self.made(data)
        jobs._put_by()
        fresh = jobs.again(ids[0], thread=thread.key.thread_id)
        assert fresh["prompt"] == "cat 0" and fresh["state"] == jobs.QUEUED and fresh["call"] == ids[0]
        assert fresh["id"] in jobs._jobs and ids[0] not in jobs._jobs

    def test_the_newest_of_an_old_thread_is_still_its_newest(self, data, monkeypatch):
        thread, ids = self.made(data)
        monkeypatch.setattr(jobs, "MAX_KEPT", 0)
        jobs._put_by()
        assert not jobs._jobs
        macro = macros.get("krea.cat")["id"]
        assert jobs.newest_made(thread.key)["outputs"][0]["number"] == 5
        assert jobs.newest_run(thread.key, macro)["id"] == ids[4]
        assert jobs.last_run(thread.key, macro)["seed"] == 4
        asking = {"id": job_id(99), "character": "Ada", "thread_id": thread.key.thread_id, "macro_id": macro}
        assert jobs._last_seed(asking) == 4
        assert jobs._newest_output(asking).name == f"{ids[4]}-1.png"

    def test_a_deleted_thread_takes_them_with_it(self, data, monkeypatch):
        monkeypatch.setattr(jobs, "MAX_KEPT", 1)
        thread, ids = self.made(data)
        jobs._put_by()
        jobs.forget(thread.key, {}, mc_plus.made_in(thread.key, {}))
        assert not jobs._jobs and not list(old.root().glob("*"))
        assert not list(jobs.outputs_root().glob("*"))
        assert jobs.get(ids[0]) is None

    def test_what_another_thread_shows_stays_and_is_its_own(self, data, monkeypatch):
        monkeypatch.setattr(jobs, "MAX_KEPT", 0)
        thread, ids = self.made(data, 1)
        jobs._put_by()
        monkeypatch.setattr(mc_plus, "keepers", lambda *_: {ids[0]: "another"})
        jobs.forget(thread.key, {"x": ids}, ())
        jobs._old.clear()
        assert jobs._known(ids[0])["thread_id"] == "another"
        assert jobs.served(ids[0], 1) is not None


class TestMadeAgain:
    def test_a_replys_calls_from_their_own_words_and_pictures(self, data):
        text = ('Two.\n<macro name="krea.cat">a cat asleep on the sill</macro>\n'
                '[@image.1, @image.2 made by @krea.cat]\n'
                '<macro name="krea.cat" picture="@image.1">a cat awake at noon</macro>\n'
                '[@image.3 made by @krea.cat]')
        thread = Thread(data, text, [A, B])
        records = [picture(A, 1, info("front, a cat asleep on the sill <lora:x:1>", 41), at=1000),
                   picture(A, 2, info("front, a cat asleep on the sill", 42), at=1000),
                   picture(B, 1, info("a cat awake at noon", 50, "1024x1024"), at=2000)]
        mc_plus.number_pictures(thread.key, records)
        assert jobs.for_ids([A])[0]["state"] == "gone"
        found = thread.jobs()
        one, two = found[A], found[B]
        assert (one["state"], one["state_text"], one["over"], one["lane"]) == \
            ("done", jobs.STATE_TEXT["done"], True, jobs.FORGE)
        assert one["macro"] == "krea.cat" and one["macro_id"] == macros.get("krea.cat")["id"]
        assert one["prompt"] == "a cat asleep on the sill"
        assert [(o["number"], o["seed"], o["width"], o["height"]) for o in one["outputs"]] == \
            [(1, 41, 64, 32), (2, 42, 64, 32)]
        assert one["outputs"][1]["url"] == jobs.output_url(A, 2)
        assert one["size"]["width"] == 1344 and one["seed"] == 41
        assert two["prompt"] == "a cat awake at noon" and two["inputs"] == {"picture": "@image.1"}
        assert (one["call"], two["call"], two["step"], two["siblings"]) == (A, B, 2, [A, B])
        assert one["created"] < two["created"]
        assert one["note"] == old.FROM_PICTURE
        # Kept: made once.
        assert old.read(A)["rebuilt"] and jobs.for_ids([A])[0]["state"] == "done"
        assert jobs.served(A, 2)[1] == "image/png"

    def test_a_rerolled_run_says_the_prompt_its_picture_does_and_is_its_calls(self, data):
        text = ('<macro name="krea.cat">a cat asleep on the sill</macro>\n[@image.1 made by @krea.cat]\n'
                '[@image.3 made by @krea.cat]\n<macro name="krea.cat">a dog at the door</macro>\n'
                '[@image.2 made by @krea.cat]')
        thread = Thread(data, text, [A, B, C, D])
        mc_plus.number_pictures(thread.key, [
            picture(A, 1, info("a cat asleep on the sill")), picture(B, 1, info("a dog at the door")),
            picture(C, 1, info("neon, a cat, in the rain", typed="a cat, in the rain"))])
        # No line names it: its picture's own prompt says whose run it was.
        picture(D, 1, info("front, a dog at the door, after"))
        found = thread.jobs()
        assert found[C]["prompt"] == "a cat, in the rain" and found[C]["call"] == A
        assert found[D]["call"] == B and found[D]["prompt"] == "a dog at the door"

    def test_a_call_that_made_nothing_says_what_its_line_says(self, data):
        text = ('<macro name="krea.cat">one</macro>\n[@krea.cat did not run: out of memory]\n'
                '<macro name="krea.cat">two</macro>\n[@krea.cat was cancelled]\n'
                '<macro name="krea.cat">three</macro>')
        found = Thread(data, text, [A, B, C]).jobs()
        assert (found[A]["state"], found[A]["error"]) == ("failed", "out of memory.")
        assert found[B]["state"] == "cancelled" and found[B]["prompt"] == "two"
        # Nothing is left of the third, not even a line: no record is made up.
        assert C not in found and jobs.for_ids([C])[0]["state"] == "gone"

    def test_a_kept_runs_line_is_not_given_to_another(self, data):
        text = '<macro name="krea.cat">one</macro>\n[@krea.cat did not run: out of memory]'
        thread = Thread(data, text, [A, B])
        jobs.create(thread.key, mc_plus.calls(text), [A], named=["krea.cat"])
        jobs._jobs[A].update(state=jobs.FAILED, written=True)
        assert list(thread.jobs()) == [A]

    def test_an_old_video_shows_its_first_frame_and_says_where_it_is(self, data):
        text = '<macro name="ltx.gone">a wave</macro>\n[@video.1 made by @ltx.gone]'
        thread = Thread(data, text, [A])
        mc_plus.number_videos(thread.key, [f"plus:{A}:1"])
        first = jobs.outputs_root() / jobs.first_name(A, 1)
        first.parent.mkdir(parents=True, exist_ok=True)
        first.write_bytes(b"jpeg")
        job = thread.jobs()[A]
        assert (job["lane"], job["macro"], job["macro_id"], job["prompt"]) == \
            (jobs.WANGP, "ltx.gone", "", "a wave")
        assert job["outputs"][0]["kind"] == "video" and job["outputs"][0]["number"] == 1
        assert job["note"] == old.VIDEO_LOST
        assert jobs.small(A, 1) == (first, "image/jpeg") and jobs.served(A, 1) is None

    def test_one_no_reply_shows_is_its_own_threads_alone_and_in_the_gallery(self, data):
        thread = Thread(data, "words", [], ident="20260101-000000-b")
        mc_plus.number_pictures(thread.key, [picture(A, 1, info("a fox"))])
        branch = Thread(data, "words", [], ident="20260102-000000-a")
        mc_plus.carry(thread.key, branch.key)
        assert branch.jobs() == {}
        jobs._lost.clear()
        job = thread.jobs()[A]
        assert (job["macro"], job["prompt"], job["thread_id"] if "thread_id" in job else None) == \
            ("", "a fox", None)
        assert branch.jobs() == {}
        groups = mc_llm_media.gallery("Ada")
        assert [(g["thread_id"], [i["label"] for i in g["items"]]) for g in groups] == \
            [(thread.key.thread_id, ["Made by a macro"])]

    def test_a_branch_opened_first_gives_the_job_to_the_thread_that_made_it(self, data):
        text = '<macro name="krea.cat">one</macro>\n[@image.1 made by @krea.cat]'
        thread = Thread(data, text, [A], ident="20260101-000000-b")
        mc_plus.number_pictures(thread.key, [picture(A, 1, info("one"))])
        branch = Thread(data, text, [A], ident="20260102-000000-a")
        mc_plus.carry(thread.key, branch.key)
        assert list(branch.jobs()) == [A]
        assert jobs._known(A)["thread_id"] == thread.key.thread_id

    def test_what_is_lost_for_good_is_looked_for_once(self, data, monkeypatch):
        thread = Thread(data, '<macro name="krea.cat">one</macro>', [A])
        asked, own = [], old.rebuild
        monkeypatch.setattr(old, "rebuild", lambda *args: asked.append(1) or own(*args))
        thread.jobs()
        thread.jobs()
        assert asked == [1]

    def test_a_job_being_made_is_never_taken_for_a_lost_one(self, data):
        text = '<macro name="krea.cat">one</macro>'
        thread = Thread(data, text, [A])
        assert thread.jobs() == {}                       # the reply saved, its job not made yet
        jobs.create(thread.key, mc_plus.calls(text), [A], named=["krea.cat"])
        assert thread.jobs()[A]["state"] == jobs.QUEUED

    def test_again_on_one_made_again(self, data):
        text = '<macro name="krea.cat">a cat asleep on the sill</macro>\n[@image.1 made by @krea.cat]'
        thread = Thread(data, text, [A])
        mc_plus.number_pictures(thread.key, [picture(A, 1, info("a cat asleep on the sill"))])
        thread.jobs()
        fresh = jobs.again(A, thread=thread.key.thread_id)
        assert fresh["prompt"] == "a cat asleep on the sill" and fresh["call"] == A
        assert not fresh.get("rebuilt") and old.FROM_PICTURE not in fresh["note"]

    def test_a_layout_is_the_replys_and_runs_as_one_again(self, data):
        layout = '{"caption": "a yard", "items": [{"label": "object", "caption": "a cat", "box": [0, 0, 500, 500]}]}'
        thread = Thread(data, f'<macro name="krea.cat">{layout}</macro>\n[@image.1 made by @krea.cat]', [A])
        mc_plus.number_pictures(thread.key, [picture(A, 1, info("a yard. a cat"))])
        job = thread.jobs()[A]
        assert job["prompt"] == layout and job["bbox"] is True

    def test_the_first_start_makes_every_threads_again(self, data, caplog):
        for at, who in enumerate(("Ada", "Ben"), start=1):
            thread = Thread(data, f'<macro name="krea.cat">{who}</macro>\n[@image.1 made by @krea.cat]',
                            [job_id(at)], who=who)
            mc_plus.number_pictures(thread.key, [picture(job_id(at), 1, info(who))])
        with caplog.at_level("INFO", logger="model_chain"):
            jobs._recall_all()
        assert sorted(path.stem for path in old.root().glob("*.json")) == [A, B]
        assert "made 1 older job record again" in caplog.text
        assert "krea.cat" not in caplog.text and "Ada" not in caplog.text

    def test_a_picture_that_cannot_be_read_is_still_shown(self, data):
        thread = Thread(data, '<macro name="krea.cat">one</macro>\n[@image.1 made by @krea.cat]', [A])
        record = picture(A)
        (jobs.outputs_root() / f"{A}-1.png").write_bytes(b"no picture")
        mc_plus.number_pictures(thread.key, [record])
        job = thread.jobs()[A]
        assert job["prompt"] == "one" and job["outputs"][0]["number"] == 1


def test_only_a_jobs_own_name_is_a_file(data):
    assert old.read("../plus-jobs") is None and old.keep({"id": "../x"}) is False
    old.drop("../x")
