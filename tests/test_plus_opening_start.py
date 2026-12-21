"""A picture is got ready the moment its call opens, and the jobs file is written apart.

2026-12-21, the user's #2 ("start setting up a picture as soon as its call opens"): a
Forge call whose opening tag is written is made into its job at once, held by its lane
for its words (``mc_plus_jobs.AWAITING``), and given them when the call closes
(``fill_early``); a reply that is not saved, or writes the call otherwise, stops it.

The same round: the jobs file is written by a thread of its own, gathered, so a lane
taking a job and handing it to Forge no longer waits on the disk five times
(``mc_plus_jobs._save_locked``, ``flush``).
"""

from __future__ import annotations

import json
import threading
import time

import pytest

import mc_llm_sessions as sessions
import mc_plus_jobs as jobs
from test_plus_chosen_guides import Model, reply_jobs
from test_plus_conversation import key_of, macro, plus, send, store, thread, chats  # noqa: F401


@pytest.fixture
def apart(monkeypatch):
    monkeypatch.setattr(sessions, "apart_from_images", lambda role="": True)


def context(**changes):
    return dict(dict(named=["krea.cat"], ask_first=False, given="", wildcards=[],
                     bbox=False, loras={}, pictures=[], offered=None), **changes)


def call(prompt="a grey cat", name="krea.cat"):
    return {"name": name, "prompt": prompt, "inputs": {}, "fixed": False, "settings": {}}


class TestAReplyOpensACall:
    def test_its_job_is_made_before_its_words(self, plus, monkeypatch, apart):
        macro("krea.cat")
        seen = []
        Model(monkeypatch, ['Here it is.\n<macro name="krea.cat">', "a grey cat ",
                            "on a sofa</macro>", "\nMore words."],
              between=lambda index: seen.append({job_id: dict(job) for job_id, job in jobs._jobs.items()}))
        send(plus, "@krea.cat a cat")
        (opened,) = seen[0]
        assert seen[0][opened][jobs.AWAITING] is True
        assert seen[0][opened]["draft"] == ""
        assert seen[1][opened][jobs.AWAITING] is True, "still being written"
        assert jobs.AWAITING not in seen[2][opened]
        assert seen[2][opened]["draft"] == "a grey cat on a sofa"
        assert seen[2][opened]["refine"] is False
        assert reply_jobs(plus) == [opened]

    def test_a_reply_not_saved_stops_it(self, plus, monkeypatch, apart):
        import mc_llm_conversation_ops as ops

        macro("krea.cat")
        dropped = []
        monkeypatch.setattr(jobs, "drop_early", lambda ids, why: dropped.extend(ids))
        monkeypatch.setattr(ops, "_commit", lambda operation, plan, whole: (_ for _ in ()).throw(
            ops.store_module.StoreRefusal("no")))
        Model(monkeypatch, ['<macro name="krea.cat">', "a grey cat"])
        send(plus, "@krea.cat a cat")
        assert len(dropped) == 1

    def test_a_video_waits_for_the_reply(self, plus, monkeypatch, apart):
        macro("ltx.clip", target="wangp", family="ltx23", kind="video")
        seen = []
        Model(monkeypatch, ['<macro name="ltx.clip">', "a cat walks</macro>", "\nDone."],
              between=lambda index: seen.append(dict(jobs._jobs)))
        send(plus, "@ltx.clip go")
        assert seen[0] == {} and seen[1] == {}


class TestTheLaneHoldsItForItsWords:
    def test_it_runs_the_words_it_is_given(self, plus, monkeypatch):
        macro("krea.cat")
        key = key_of(plus)
        assert jobs.start_early(key, call(prompt="\u2026"), "j1", 1, ["j1"], awaiting=True, **context())
        ran = []
        monkeypatch.setattr(jobs, "_run_forge", lambda job, record, prompt, *rest, **named: ran.append(prompt) or [])
        job = jobs._next(jobs.FORGE)
        assert job["id"] == "j1"
        worker = threading.Thread(target=jobs._work, args=(job,), daemon=True)
        worker.start()
        time.sleep(0.4)
        assert worker.is_alive() and not ran
        assert job["status"] == jobs.WAITING_FOR_WORDS
        assert jobs.fill_early("j1", key, call(), 1, ["j1"], **context())
        worker.join(5)
        assert ran == ["a grey cat"]
        assert job["state"] == jobs.DONE

    def test_a_stop_ends_its_wait(self, plus):
        macro("krea.cat")
        key = key_of(plus)
        jobs.start_early(key, call(prompt="\u2026"), "j1", 1, ["j1"], awaiting=True, **context())
        job = jobs._next(jobs.FORGE)
        worker = threading.Thread(target=jobs._work, args=(job,), daemon=True)
        worker.start()
        time.sleep(0.2)
        jobs.drop_early(["j1"], "the reply was not saved")
        worker.join(5)
        assert not worker.is_alive()
        assert job["state"] == jobs.CANCELLED

    def test_words_that_would_need_a_pass_are_refused(self, plus):
        macro("krea.cat")
        key = key_of(plus)
        jobs.start_early(key, call(prompt="\u2026"), "j1", 1, ["j1"], awaiting=True, **context())
        assert not jobs.fill_early("j1", key, call(prompt=""), 1, ["j1"], **context())
        assert jobs._jobs["j1"][jobs.AWAITING] is True

    def test_a_fixed_prompt_is_not_held(self, plus):
        import mc_plus_macros as macros

        made = macro("krea.cat")
        macros.update(made["id"], {"prompt": {"mode": macros.FIXED, "text": "a cat"}})
        assert not jobs.start_early(key_of(plus), call(prompt="\u2026"), "j1", 1, ["j1"],
                                    awaiting=True, **context())


class TestTheJobsFile:
    def test_a_change_is_written_by_the_writer(self, plus):
        macro("krea.cat")
        jobs.start_early(key_of(plus), call(), "j1", 1, ["j1"], **context())
        assert jobs.flush()
        written = json.loads(jobs.path().read_text(encoding="utf-8"))
        assert [job["id"] for job in written["jobs"]] == ["j1"]

    def test_changes_close_together_are_one_write(self, plus, monkeypatch):
        macro("krea.cat")
        jobs.flush()
        writes = []
        real = jobs._write_text
        monkeypatch.setattr(jobs, "_write_text", lambda where, text: writes.append(1) or real(where, text))
        jobs.start_early(key_of(plus), call(), "j1", 1, ["j1"], **context())
        for _ in range(5):
            jobs._set(jobs._jobs["j1"], status="x")
        assert jobs.flush()
        assert len(writes) <= 2

    def test_reset_reads_what_was_written(self, plus):
        macro("krea.cat")
        job_id = jobs.new_id()
        jobs.start_early(key_of(plus), call(), job_id, 1, [job_id], **context())
        jobs.reset()
        jobs._load()
        assert job_id in jobs._jobs


class TestAnEarlyJobIsItsRepliesAlone:
    """2026-12-21: "ensure that only the images that I want to be created get put into the
    placeholder card". The page fills a reply's frames with the early jobs that reply
    started, by the operation's id each records (``FOR_REPLY``), and none it did not keep
    (``DROPPED``)."""

    def test_it_names_the_reply_that_started_it(self, plus, monkeypatch, apart):
        macro("krea.cat")
        Model(monkeypatch, ['<macro name="krea.cat">', "a grey cat</macro>", "\nDone."])
        send(plus, "@krea.cat a cat", operation_id="op-early")
        (made,) = reply_jobs(plus)
        assert jobs._jobs[made][jobs.EARLY] is True
        assert jobs._jobs[made][jobs.FOR_REPLY] == "op-early"
        assert jobs.describe(jobs._jobs[made])[jobs.FOR_REPLY] == "op-early"
        assert not jobs._jobs[made].get(jobs.DROPPED)

    def test_one_its_reply_did_not_keep_says_so_even_once_it_is_done(self, plus):
        macro("krea.cat")
        jobs.start_early(key_of(plus), call(), "j1", 1, ["j1"], reply="op-1", **context())
        jobs._jobs["j1"]["state"] = jobs.DONE
        seq = jobs._jobs["j1"]["seq"]
        jobs.drop_early(["j1"], "the reply wrote its call again otherwise")
        assert jobs._jobs["j1"]["state"] == jobs.DONE
        assert jobs._jobs["j1"][jobs.DROPPED] is True
        # Its change is one a page sees.
        assert jobs._jobs["j1"]["seq"] > seq

    def test_again_and_a_count_run_are_no_replys_early_call(self, plus, monkeypatch):
        macro("krea.cat")
        jobs.start_early(key_of(plus), call(), "j1", 1, ["j1"], reply="op-1", **context())
        jobs._jobs["j1"][jobs.DROPPED] = True
        copy = jobs._count_run(jobs._jobs["j1"], 2, "j2")
        assert not any(mark in copy for mark in (jobs.EARLY, jobs.FOR_REPLY, jobs.DROPPED))
