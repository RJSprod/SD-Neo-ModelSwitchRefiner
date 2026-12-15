"""A Forge macro's Count: runs of their own, each after the first re-rolled (docs/28 §27).

2026-12-11, approved: "Count re-rolls the prompt. Forge image macros only. With Count
above 1, the first run uses the model's prompt; each further run re-rolls it. All runs
land on the same card, to swipe through. Size stays as is."

The real conversation service, store and job runner; the model and Forge are stand-ins,
as ``test_plus_reroll`` has them.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import logging

import mc_plus
import mc_plus_jobs as jobs
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    snapshot, store, thread)
from test_plus_jobs import Forge
from test_plus_reroll import REPLY, Writer, warmed  # noqa: F401

TWO_CALLS = ('Here.\n<macro name="krea.cat">a grey cat</macro>\n'
             '<macro name="krea.dog">a brown dog</macro>\nDone.')


def counted(plus, monkeypatch, size=2, count=3, reply=REPLY, text="@krea.cat a grey cat", **fields):
    """A reply whose call is counted: its jobs, the reply's ids in order."""
    macro("krea.cat", **fields)
    mc_plus.set_state(key_of(plus), batch_size=size, batch_count=count)
    Model(monkeypatch, reply=reply)
    send(plus, text)
    ids = snapshot(plus)["messages"][-1]["plus_jobs"]
    return [jobs._jobs[job_id] for job_id in ids]


def run_all(lane="forge"):
    taken = []
    while True:
        job = jobs._next(lane)
        if job is None:
            return taken
        taken.append(job["id"])
        jobs._work(job)


class TestARepliesCount:
    def test_each_run_of_the_count_is_a_run_of_its_call_kept_with_the_reply(self, plus, monkeypatch):
        first, second, third = counted(plus, monkeypatch)
        assert first["batch"] == {"size": 2, "count": 1}
        assert (first["refine"], first["draft"]) == (False, "a grey cat")
        for run, extra in ((2, second), (3, third)):
            assert extra["count_of"] == first["id"] and extra["run"] == run
            assert extra["batch"] == {"size": 2, "count": 1}
            assert (extra["prompt"], extra["refine"]) == ("", True)
            assert extra["reroll"] == {"how": jobs.WROTE_REPLY, "of": first["id"]}
            assert extra["state"] == jobs.QUEUED
        # One call: one card, its runs to swipe through.
        assert {jobs.describe(job)["call"] for job in (first, second, third)} == {first["id"]}

    def test_the_first_runs_the_replys_prompt_and_each_after_it_is_rerolled(self, plus, monkeypatch, warmed):
        counted(plus, monkeypatch)
        writer = Writer(monkeypatch)
        forge = Forge(monkeypatch)
        run_all()
        prompts = [given["prompt"] for given in forge.prepared]
        assert prompts[0] == "a grey cat"
        assert prompts[1:] == ["a ginger cat", "a ginger cat"]
        assert [given["batch"] for given in forge.prepared] == [{"size": 2, "count": 1}] * 3
        # Each re-roll with a seed of its own, from the reply's own call.
        first, second = writer.requests
        assert first.seed != second.seed
        assert first.messages[-1]["content"].endswith('<macro name="krea.cat">')
        assert all(job["state"] == jobs.DONE for job in jobs._jobs.values())

    def test_a_count_of_one_is_one_run(self, plus, monkeypatch):
        (only,) = counted(plus, monkeypatch, count=1)
        assert only["batch"] == {"size": 2, "count": 1}
        assert "count_of" not in only

    def test_a_fixed_prompt_runs_its_count_as_forges_own(self, plus, monkeypatch):
        (only,) = counted(plus, monkeypatch, prompt={"mode": "fixed", "text": "a fixed cat"})
        assert only["batch"] == {"size": 2, "count": 3}
        assert only["fixed"] is True

    def test_a_wangp_macros_count_is_runs_each_after_the_first_rerolled(self, plus, monkeypatch):
        """2026-12-14: "batch count greater than one should work as defined and re roll
        with new prompt for that request in queue, as many as the count"."""
        import mc_plus_macros as macros

        record = macros.get(macro("ltx.move", target="wangp", family="ltx23", kind="video")["id"])
        assert jobs.rerolls_its_count(record) is True
        mc_plus.set_state(key_of(plus), batch_size=1, batch_count=3)
        runs = jobs.count_runs(key_of(plus), [{"name": "ltx.move"}], ["j0000000000000001"])
        assert len(runs["j0000000000000001"]) == 2
        first, second, third = jobs.create(key_of(plus), [{"name": "ltx.move", "prompt": "a fox runs"}],
                                           ["j0000000000000001"], named=("ltx.move",), runs=runs)
        assert first["batch"] == {"size": 1, "count": 1}
        assert first["draft"] == "a fox runs" and first["note"] == ""
        for run, extra in ((2, second), (3, third)):
            assert extra["count_of"] == first["id"] and extra["run"] == run
            assert extra["reroll"] == {"how": jobs.WROTE_REPLY, "of": first["id"]}
            assert extra["batch"] == {"size": 1, "count": 1}

    def test_a_wangp_macros_size_is_one_and_its_card_says_why(self, plus, monkeypatch):
        """2026-12-14: "make size always map to 1 with a graceful message"."""
        import mc_plus_macros as macros

        macro("ltx.move", target="wangp", family="ltx23", kind="video")
        record = macros.get("ltx.move")
        mc_plus.set_state(key_of(plus), batch_size=4, batch_count=1)
        assert mc_plus.batch_for(key_of(plus), record) == {"size": 1, "count": 1}
        Model(monkeypatch, reply='Here.\n<macro name="ltx.move">a fox runs</macro>')
        send(plus, "@ltx.move a fox runs")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        only = jobs._jobs[job_id]
        assert only["batch"] == {"size": 1, "count": 1}
        assert only["note"] == ("WanGP makes one video a run, so Batch size 4 ran as 1; "
                                "Batch count makes more.")
        # Again says it again, at the bar as it is then.
        only["state"] = jobs.DONE
        made = jobs.again(only["id"])
        made = made if isinstance(made, list) else [made]
        assert "Batch size 4 ran as 1" in made[0]["note"]
        assert jobs.batch_of(made[0]) == {"size": 1, "count": 1}

    def test_a_fixed_wangp_macro_runs_once_and_says_so(self, plus, monkeypatch):
        import mc_plus_macros as macros

        macro("ltx.fixed", target="wangp", family="ltx23", kind="video",
              prompt={"mode": "fixed", "text": "a fox runs"})
        record = macros.get("ltx.fixed")
        mc_plus.set_state(key_of(plus), batch_size=1, batch_count=3)
        assert jobs.rerolls_its_count(record) is False
        assert mc_plus.batch_for(key_of(plus), record) == {"size": 1, "count": 1}
        assert mc_plus.batch_note(key_of(plus), record) == (
            "Its prompt is fixed, so Batch count has nothing to re-roll: one video.")

    def test_a_forge_macros_card_says_nothing_of_its_batch(self, plus, monkeypatch):
        import mc_plus_macros as macros

        macro("krea.cat")
        mc_plus.set_state(key_of(plus), batch_size=4, batch_count=3)
        assert mc_plus.batch_note(key_of(plus), macros.get("krea.cat")) == ""

    def test_each_call_takes_its_count_in_turn(self, plus, monkeypatch, warmed):
        macro("krea.dog")
        found = counted(plus, monkeypatch, count=2, reply=TWO_CALLS,
                        text="@krea.cat and @krea.dog: a grey cat and a brown dog")
        cat, dog = found[0], found[1]
        by_call = {}
        for job in found:
            by_call.setdefault(jobs.describe(job)["call"], []).append(job["id"])
        assert list(by_call) == [cat["id"], dog["id"]]
        Writer(monkeypatch)
        Forge(monkeypatch)
        taken = run_all()
        # Each call's runs one after another, in the reply's order.
        assert taken == by_call[cat["id"]] + by_call[dog["id"]]

    def test_a_call_whose_macro_is_gone_fails_with_its_count(self, plus, monkeypatch):
        (first, second) = jobs.create(key_of(plus), [{"name": "gone.cat", "prompt": "a cat"}],
                                      ["j00000000000000a1"], runs={"j00000000000000a1": ["j00000000000000a2"]})
        assert (first["state"], second["state"]) == (jobs.FAILED, jobs.FAILED)
        assert second["error"] == first["error"] == "There is no macro called @gone.cat."
        assert second["finished"] == first["finished"] > 0

    def test_the_log_says_how_many_runs(self, plus, monkeypatch, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            counted(plus, monkeypatch, count=4)
        lines = [record.getMessage().split(": ", 1)[1] for record in caplog.records
                 if f"reply called @{TAG('krea.cat')}" in record.getMessage()]
        assert lines == [f"Conversation+ reply called @{TAG('krea.cat')} "
                         "(queued, 4 runs, each after the first with its prompt re-rolled)"]


class TestAskFirst:
    def proposed(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), ask_first=True)
        # Your message names no macro: the model chose it, and it waits for Run.
        found = counted(plus, monkeypatch, text="a cat please")
        assert [job["state"] for job in found] == [jobs.PROPOSED] * 3
        return found

    def test_run_runs_the_count_at_the_size_the_bar_says_now(self, plus, monkeypatch):
        first, second, third = self.proposed(plus, monkeypatch)
        mc_plus.set_state(key_of(plus), batch_size=5, batch_count=9)
        jobs.run(first["id"])
        for job in (first, second, third):
            assert job["state"] == jobs.QUEUED
            assert job["batch"] == {"size": 5, "count": 1}

    def test_run_adds_the_runs_a_count_raised_since_the_reply_lacks(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), ask_first=True)
        (first,) = counted(plus, monkeypatch, count=1, text="a cat please")
        mc_plus.set_state(key_of(plus), batch_count=3)
        jobs.run(first["id"])
        extras = sorted((job for job in jobs._jobs.values() if job.get("count_of") == first["id"]),
                        key=lambda job: job["run"])
        assert [(job["run"], job["state"], job["batch"]) for job in extras] == [
            (2, jobs.QUEUED, {"size": 2, "count": 1}), (3, jobs.QUEUED, {"size": 2, "count": 1})]
        assert first["batch"] == {"size": 2, "count": 1}
        assert snapshot(plus)["messages"][-1]["plus_jobs"] == [first["id"]] + [job["id"] for job in extras]

    def test_run_leaves_the_runs_past_a_count_lowered_since_the_reply(self, plus, monkeypatch):
        first, second, third = self.proposed(plus, monkeypatch)
        mc_plus.set_state(key_of(plus), batch_count=2)
        jobs.run(first["id"])
        assert [job["state"] for job in (first, second, third)] == [jobs.QUEUED, jobs.QUEUED, jobs.DISMISSED]

    def test_run_on_a_count_whose_reply_is_gone_runs_the_rest_as_forges_own_count(self, plus, monkeypatch):
        mc_plus.set_state(key_of(plus), ask_first=True)
        (first,) = counted(plus, monkeypatch, count=1, text="a cat please")
        mc_plus.set_state(key_of(plus), batch_count=4)
        monkeypatch.setattr(jobs, "_locate", lambda conversation, job_id: None)
        jobs.run(first["id"])
        assert first["batch"] == {"size": 2, "count": 4}
        assert not [job for job in jobs._jobs.values() if job.get("count_of")]

    def test_not_now_ends_the_count(self, plus, monkeypatch):
        found = self.proposed(plus, monkeypatch)
        jobs.dismiss(found[0]["id"])
        assert [job["state"] for job in found] == [jobs.DISMISSED] * 3


class TestCancel:
    def test_cancelling_its_first_run_ends_the_count(self, plus, monkeypatch):
        found = counted(plus, monkeypatch)
        jobs.cancel(found[0]["id"])
        assert [job["state"] for job in found] == [jobs.CANCELLED] * 3

    def test_cancelling_a_later_run_ends_those_after_it_and_leaves_those_before(self, plus, monkeypatch):
        first, second, third = counted(plus, monkeypatch)
        with jobs._lock:
            first.update(state=jobs.DONE)
        jobs.cancel(second["id"])
        assert [job["state"] for job in (first, second, third)] == [jobs.DONE, jobs.CANCELLED, jobs.CANCELLED]

    def test_cancelling_the_last_run_leaves_one_still_waiting_before_it(self, plus, monkeypatch):
        first, second, third = counted(plus, monkeypatch)
        jobs.cancel(third["id"])
        assert [job["state"] for job in (first, second, third)] == [jobs.QUEUED, jobs.QUEUED, jobs.CANCELLED]


class TestAgain:
    def done(self, plus, monkeypatch, **fields):
        found = counted(plus, monkeypatch, count=1, **fields)
        with jobs._lock:
            found[0].update(state=jobs.DONE, prompt="a grey cat", refine=False)
        return found[0]

    def test_again_makes_as_many_runs_as_the_bar_says_each_after_the_first_rerolled(self, plus, monkeypatch):
        old = self.done(plus, monkeypatch)
        mc_plus.set_state(key_of(plus), batch_count=3)
        fresh = jobs.again(old["id"])
        made = [job for job in jobs._jobs.values() if job["id"] != old["id"]]
        assert len(made) == 3
        head = jobs._jobs[fresh["id"]]
        assert (head["prompt"], head["refine"], head["batch"]) == ("a grey cat", False, {"size": 2, "count": 1})
        extras = sorted((job for job in made if job.get("count_of") == fresh["id"]), key=lambda job: job["run"])
        assert [job["run"] for job in extras] == [2, 3]
        assert all(job["refine"] and job["reroll"]["of"] == fresh["id"] for job in extras)
        # Every one kept with the reply, on the call's card.
        kept = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert kept == [old["id"], fresh["id"]] + [job["id"] for job in extras]
        assert {jobs.describe(job)["call"] for job in made} == {old["id"]}

    def test_a_rerolled_again_rerolls_its_first_run_too(self, plus, monkeypatch):
        old = self.done(plus, monkeypatch)
        mc_plus.set_state(key_of(plus), batch_count=2)
        fresh = jobs.again(old["id"], reroll=True)
        head = jobs._jobs[fresh["id"]]
        assert (head["prompt"], head["refine"]) == ("", True)
        (extra,) = [job for job in jobs._jobs.values() if job.get("count_of") == fresh["id"]]
        assert extra["run"] == 2

    def test_again_on_a_run_of_a_count_is_a_count_of_its_own(self, plus, monkeypatch):
        first, second, third = counted(plus, monkeypatch, count=3)
        with jobs._lock:
            for job in (first, second, third):
                job.update(state=jobs.DONE, prompt="a cat", refine=False)
        mc_plus.set_state(key_of(plus), batch_count=1)
        fresh = jobs.again(third["id"])
        head = jobs._jobs[fresh["id"]]
        assert "count_of" not in head and "run" not in head
        assert jobs.describe(head)["call"] == first["id"]

    def test_a_fixed_prompt_runs_again_as_forges_own_count(self, plus, monkeypatch):
        old = self.done(plus, monkeypatch, prompt={"mode": "fixed", "text": "a fixed cat"})
        mc_plus.set_state(key_of(plus), batch_count=3)
        fresh = jobs.again(old["id"])
        assert jobs._jobs[fresh["id"]]["batch"] == {"size": 2, "count": 3}
        assert not [job for job in jobs._jobs.values() if job.get("count_of")]
