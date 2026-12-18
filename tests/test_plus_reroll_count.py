"""A card's Again runs once at the bar's Batch size, its Re-roll prompt runs the bar's
Reroll, and a re-roll sets the conversation's cache aside in RAM (mc_llm_reroll_backup).

2026-12-17: "if I hit reroll on any one of those, then I would get four more images,
because the reroll button adheres to the value"; "Again, should use my batch size from
the settings bar". Before that day Again and Re-roll ran the bar's Count, which is
replies to your message now.
"""

from __future__ import annotations

import pytest

import mc_llm_cache_update
import mc_llm_conversation_ops as ops
import mc_plus
import mc_plus_jobs as jobs
from test_plus_conversation import (chats, key_of, plus, snapshot, store,  # noqa: F401
                                    thread)
from mc_llm_conversation_store import Key
from test_plus_jobs import Forge
from test_plus_media_once import CALL, data, still  # noqa: F401
from test_plus_media_once import thread as media_thread
from test_plus_reroll import Writer, ran


def runs_of(fresh_id):
    """The jobs a press made: the one it answered with, then its count's runs in order."""
    others = sorted((job for job in jobs._jobs.values() if job.get("count_of") == fresh_id),
                    key=lambda job: int(job.get("run") or 1))
    return [jobs._jobs[fresh_id]] + others


class TestTheBarsReroll:
    def test_again_is_one_run_at_the_bars_batch_size_with_the_prompt_it_ran(
            self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch)
        mc_plus.set_state(key_of(plus), batch_size=3, reroll=4, batch_count=5)

        fresh = jobs.again(job_id)

        made = runs_of(fresh["id"])
        assert len(made) == 1
        assert made[0]["reroll"] is None and made[0]["prompt"] == jobs._jobs[job_id]["prompt"]
        assert made[0]["batch"] == {"size": 3, "count": 1}

    def test_reroll_with_a_reroll_of_three_makes_three_rerolled_runs(self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch)
        mc_plus.set_state(key_of(plus), reroll=3, batch_count=5)

        fresh = jobs.again(job_id, reroll=True)

        made = runs_of(fresh["id"])
        assert len(made) == 3 and all(job["reroll"] for job in made)
        assert [job.get("run") or 1 for job in made] == [1, 2, 3]
        # Every run waits for its pass: the conversation is set aside for each in turn.
        assert all(job["pass_wait"] for job in made)

    def test_every_run_is_kept_with_the_reply(self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch)
        mc_plus.set_state(key_of(plus), reroll=2)

        fresh = jobs.again(job_id, reroll=True)

        kept = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert {job["id"] for job in runs_of(fresh["id"])} <= set(kept)

    def test_a_reroll_of_one_is_one_run(self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch)

        fresh = jobs.again(job_id, reroll=True)

        assert runs_of(fresh["id"]) == [jobs._jobs[fresh["id"]]]

    def test_a_fixed_prompt_runs_once_whatever_the_reroll(self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch, reply='<macro name="krea.cat"/>', text="@krea.cat",
                     prompt={"mode": "fixed", "text": "a cat, always"})
        mc_plus.set_state(key_of(plus), reroll=3)

        fresh = jobs.again(job_id)

        assert len(runs_of(fresh["id"])) == 1
        # Re-roll prompt has nothing to write again.
        with pytest.raises(jobs.Refused):
            jobs.again(job_id, reroll=True)

    def test_the_reroll_and_the_runs_are_the_thread_pressed_ins(self, data):
        """A branch shows its reply's cards: a press there runs the branch's Reroll, and
        every run is the branch's."""
        made = media_thread(data, still(), CALL)
        copy = made.chats.branch(made.thread, 1)
        branch = Key(character="Ada", thread_id=copy.identifier)
        mc_plus.carry(made.key, branch)
        mc_plus.set_state(made.key, reroll=1)
        mc_plus.set_state(branch, reroll=3)

        fresh = jobs.again(made.ids[0], reroll=True, thread=copy.identifier)

        made_now = runs_of(fresh["id"])
        assert len(made_now) == 3
        assert {job["thread_id"] for job in made_now} == {copy.identifier}


class TestTheRerollSetsTheCacheAside:
    def test_its_request_is_marked_aside_and_the_conversation_given_back_after(
            self, plus, monkeypatch):
        warmed = []
        monkeypatch.setattr(ops, "rewarm",
                            lambda key, said="", restore=False: warmed.append((said, restore)))
        job_id = ran(plus, monkeypatch)
        writer = Writer(monkeypatch)
        Forge(monkeypatch)

        fresh = jobs.again(job_id, reroll=True)
        jobs._work(jobs._next("forge"))

        assert jobs._jobs[fresh["id"]]["state"] == jobs.DONE
        assert [request.aside for request in writer.requests] == [True]
        assert warmed == [(mc_llm_cache_update.RESTORE, True)]
