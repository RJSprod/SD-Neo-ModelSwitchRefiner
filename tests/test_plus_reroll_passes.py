"""Reroll on the room's bar: each call of a reply run that many times, the reply's words
kept, each run after the first with its prompt written again in passes (docs/28 §79).

2026-12-17: "let's say I have a retry reply set to 3 and reroll set to 2. I expect to get
3 replies that have 2 rows in them each for each image"; "if I have a request to create
3 images and I currently have reroll set to 4 ... it creates 3 images, then rerolls, then
creates 3 more, then rerolls. The LLM reply should stay the same"; "The 4 rows should mean
that we have to interact with refreshing cache 3 times, after the first takes place".

The real conversation service, store and job runner; the model and Forge are stand-ins.
"""

from __future__ import annotations

import mc_llm_cache_update
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_plus
import mc_plus_api as api
import mc_plus_jobs as jobs
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    snapshot, store, thread)
from test_plus_jobs import Forge
from test_plus_reroll import Writer, warmed  # noqa: F401

THREE = ('Here are three.\n<macro name="krea.cat">a grey cat</macro>\n'
         '<macro name="krea.dog">a brown dog</macro>\n'
         '<macro name="krea.owl">a white owl</macro>\nEnjoy.')

WRITTEN = ('a ginger cat</macro>\n<macro name="krea.dog">a black dog</macro>\n'
           '<macro name="krea.owl">a snowy owl</macro>\nmore words')


class Several(Writer):
    """The writer, with more than one run writing at a time."""

    def card(self):
        return None


def asked(plus, monkeypatch, reroll=4, count=1, reply=THREE):
    for name in ("krea.cat", "krea.dog", "krea.owl"):
        macro(name)
    mc_plus.set_state(key_of(plus), reroll=reroll, batch_count=count)
    model = Model(monkeypatch, reply=reply)
    send(plus, "@krea.cat @krea.dog @krea.owl three animals")
    return model


def passes(plus):
    """``{run: [job, ...]}`` of the newest reply's jobs, each pass in step order."""
    found = {}
    for job_id in snapshot(plus)["messages"][-1]["plus_jobs"]:
        job = jobs._jobs[job_id]
        found.setdefault(int(job.get("run") or 1), []).append(job)
    return {run: sorted(made, key=lambda job: job["step"]) for run, made in sorted(found.items())}


class TestAReplysCalls:
    def test_reroll_four_is_four_runs_of_each_call_kept_with_the_reply(self, plus, monkeypatch):
        asked(plus, monkeypatch)
        made = passes(plus)
        assert sorted(made) == [1, 2, 3, 4]
        assert all(len(made[run]) == 3 for run in made)
        # The first pass runs the prompts the reply wrote; every later one has its
        # prompt written again from the reply's own words up to its call.
        assert [job["prompt"] or job["draft"] for job in made[1]] == ["a grey cat", "a brown dog",
                                                                       "a white owl"]
        for run in (2, 3, 4):
            assert all(job["reroll"]["how"] == jobs.WROTE_REPLY and job["pass_wait"]
                       for job in made[run])

    def test_the_reply_stays_as_it_was(self, plus, monkeypatch):
        asked(plus, monkeypatch)
        last = current(plus).messages[-1]
        assert len(last.versions) == 1 and last.text == THREE

    def test_a_reroll_of_one_is_one_run_of_each(self, plus, monkeypatch):
        asked(plus, monkeypatch, reroll=1)
        assert sorted(passes(plus)) == [1]

    def test_count_three_and_reroll_two_is_three_replies_of_two_rows(self, plus, monkeypatch):
        model = asked(plus, monkeypatch, reroll=2, count=3)
        assert len(model.requests) == 3
        assert len(current(plus).messages[-1].versions) == 3
        # Every reply's three calls, twice each.
        assert len(jobs._jobs) == 3 * 3 * 2
        assert sum(1 for job in jobs._jobs.values() if job.get("count_of")) == 3 * 3

    def test_a_fixed_prompt_runs_once_and_says_so(self, plus, monkeypatch):
        macro("krea.fix", prompt={"mode": "fixed", "text": "a cat, always"})
        mc_plus.set_state(key_of(plus), reroll=3)
        Model(monkeypatch, reply='<macro name="krea.fix"/>')
        send(plus, "@krea.fix")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert jobs.FIXED_ONCE in jobs._jobs[job_id]["note"]


class TestThePasses:
    def test_a_whole_pass_runs_before_the_next_begins(self, plus, monkeypatch):
        asked(plus, monkeypatch)
        made = passes(plus)
        order = []
        for _ in range(3):
            job = jobs._next("forge")
            order.append((job["run"] if job.get("run") else 1, job["step"]))
            with jobs._lock:
                jobs._end_locked(job, jobs.DONE)
        assert order == [(1, 1), (1, 2), (1, 3)]
        assert int(jobs._next("forge").get("run") or 1) == 2
        assert made

    def test_a_pass_writes_every_calls_prompt_in_one_go_and_gives_the_cache_back_once(
            self, plus, monkeypatch, warmed):
        asked(plus, monkeypatch)
        made = passes(plus)
        with jobs._lock:
            for job in made[1]:
                job["prompt"] = job["prompt"] or job["draft"]
                jobs._end_locked(job, jobs.DONE)
        writer = Writer(monkeypatch, pieces=(WRITTEN,))
        Forge(monkeypatch)
        jobs._work(jobs._next("forge"))
        (request,) = writer.requests
        # Written on from the reply's words up to its first call, the reply unchanged.
        assert request.messages[-1] == {"role": "assistant",
                                        "content": 'Here are three.\n<macro name="krea.cat">'}
        assert request.prefilled is True
        assert [jobs._jobs[job["id"]]["prompt"] for job in made[2]] == ["a ginger cat", "a black dog",
                                                                       "a snowy owl"]
        assert not any(jobs._jobs[job["id"]]["pass_wait"] for job in made[2])
        # The conversation is brought back once for the pass, not once a call.
        assert warmed == [(key_of(plus), mc_llm_cache_update.RESTORE)]
        # The next pass is still to be written.
        assert all(jobs._jobs[job["id"]]["pass_wait"] for job in made[3])

    def test_a_call_the_pass_did_not_write_is_written_on_its_own(self, plus, monkeypatch, warmed):
        asked(plus, monkeypatch)
        made = passes(plus)
        with jobs._lock:
            for job in made[1]:
                jobs._end_locked(job, jobs.DONE)
        # The model stopped after the first call.
        writer = Several(monkeypatch, pieces=("a ginger cat</macro>\nThat is all.",))
        Forge(monkeypatch)
        jobs._work(jobs._next("forge"))
        assert jobs._jobs[made[2][0]["id"]]["prompt"] == "a ginger cat"
        # Each of the other two had a request of its own.
        assert len(writer.requests) == 3
        assert all(not jobs._jobs[job["id"]]["pass_wait"] for job in made[2])


class TestPresses:
    def test_reroll_on_a_card_runs_the_bars_reroll(self, plus, monkeypatch):
        asked(plus, monkeypatch, reroll=4)
        first = passes(plus)[1][0]
        with jobs._lock:
            jobs._end_locked(first, jobs.DONE)
        fresh = jobs.again(first["id"], reroll=True)
        runs = [job for job in jobs._jobs.values() if job.get("count_of") == fresh["id"]]
        assert len(runs) == 3 and fresh["reroll"]

    def test_again_on_a_card_is_one_run_at_the_bars_batch_size(self, plus, monkeypatch):
        asked(plus, monkeypatch, reroll=4)
        mc_plus.set_state(key_of(plus), batch_size=5)
        first = passes(plus)[1][0]
        with jobs._lock:
            first["prompt"] = "a grey cat"
            jobs._end_locked(first, jobs.DONE)
        fresh = jobs.again(first["id"])
        assert fresh["prompt"] == "a grey cat" and fresh["batch"] == {"size": 5, "count": 1}
        assert not any(job.get("count_of") == fresh["id"] for job in jobs._jobs.values())

    def test_run_under_ask_first_starts_every_row(self, plus, monkeypatch):
        macro("krea.cat")
        mc_plus.set_state(key_of(plus), reroll=3, ask_first=True)
        # A macro the reply chose waits for Run.
        Model(monkeypatch, reply='Here.\n<macro name="krea.cat">a grey cat</macro>')
        send(plus, "a grey cat, please")
        made = [jobs._jobs[job_id] for job_id in snapshot(plus)["messages"][-1]["plus_jobs"]]
        head = [job for job in made if not job.get("count_of")][0]
        assert head["state"] == jobs.PROPOSED
        jobs.run(head["id"])
        rows = [job for job in jobs._jobs.values() if job.get("count_of") == head["id"]]
        assert len(rows) == 2 and all(job["state"] == jobs.QUEUED for job in rows)


class TestTheBar:
    def test_the_thread_keeps_its_reroll_and_the_route_changes_it(self, plus):
        key = key_of(plus)
        assert mc_plus.state(key)["reroll"] == 1
        status, found = api.thread_set({"character": key.character, "thread": key.thread_id,
                                        "reroll": 6})
        assert status == 200 and found["reroll"] == 6
        assert mc_plus.state(key)["reroll"] == 6
        status, found = api.thread_set({"character": key.character, "thread": key.thread_id,
                                        "reroll": 11})
        assert status != 200
        assert mc_plus.state(key)["reroll"] == 6

    def test_the_snapshot_says_the_reroll(self, plus):
        mc_plus.set_state(key_of(plus), reroll=3)
        assert snapshot(plus)["plus"]["reroll"] == 3


class TestTheCountsNextReply:
    def test_it_is_begun_again_when_a_result_was_written_under_it(self, plus, monkeypatch):
        monkeypatch.setattr(ops, "COUNT_RETRY_SECONDS", 0)
        begin = ops.begin
        refused = []

        def racing(envelope, scope=None):
            if ops.COUNT_SEEDED in (envelope.payload or {}) and not refused:
                refused.append(envelope)
                raise service.Refused(service.STALE_REVISION, "This thread has changed.")
            return begin(envelope, scope)

        monkeypatch.setattr(ops, "begin", racing)
        model = asked(plus, monkeypatch, reroll=1, count=3)
        assert refused and len(model.requests) == 3
        assert len(current(plus).messages[-1].versions) == 3

    def test_another_refusal_ends_the_count(self, plus, monkeypatch):
        monkeypatch.setattr(ops, "COUNT_RETRY_SECONDS", 0)
        begin = ops.begin
        tried = []

        def refusing(envelope, scope=None):
            if ops.COUNT_SEEDED in (envelope.payload or {}):
                tried.append(envelope)
                raise service.Refused("NO", "No.")
            return begin(envelope, scope)

        monkeypatch.setattr(ops, "begin", refusing)
        model = asked(plus, monkeypatch, reroll=1, count=3)
        assert len(model.requests) == 1
        # Asked once: only a thread that changed or was busy is tried again.
        assert len(tried) == 1


class TestACallStartedAsItsReplyWasWritten:
    """2026-12-22: "something broke in re roll logic, now re roll does not produce images,
    just waiting". A call started as its reply was written (start_early) was running in
    Forge by the time the reply was saved and its runs made, and each run was a copy of it
    in that state: born running, so no lane or roller took it, and the card waited. At
    20:55 the same reply of three calls re-rolled two of them a pass: the first was the
    one running. A run waits its turn whatever its call is doing."""

    def sent(self, plus, monkeypatch, then, reroll=3):
        from test_plus_chosen_guides import Model as Pieces

        macro("krea.cat")
        mc_plus.set_state(key_of(plus), reroll=reroll)
        Pieces(monkeypatch, ['<macro name="krea.cat">a grey cat</macro>', "\nMore words."],
               between=lambda index: index == 0 and then())
        send(plus, "@krea.cat a cat")
        return passes(plus)

    def test_its_runs_are_queued_for_the_roller_while_it_runs(self, plus, monkeypatch):
        monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
        import mc_llm_sessions as sessions

        monkeypatch.setattr(sessions, "apart_from_images", lambda role="": True)
        taken = []

        def take():
            job = jobs._next("forge")
            taken.append(job)

        made = self.sent(plus, monkeypatch, take)
        (first,) = taken
        assert first[jobs.EARLY] is True and first["state"] == jobs.RUNNING
        assert sorted(made) == [1, 2, 3]
        assert made[1][0]["id"] == first["id"] and made[1][0]["state"] == jobs.RUNNING
        later = [made[run][0] for run in (2, 3)]
        assert all(job["state"] == jobs.QUEUED and job["pass_wait"] for job in later)
        with jobs._lock:
            pending = jobs._pending(jobs._root(later[0]))
        assert {job["id"] for job in pending} == {job["id"] for job in later}

    def test_and_once_it_is_done_the_lane_takes_the_next(self, plus, monkeypatch):
        monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
        import mc_llm_sessions as sessions

        monkeypatch.setattr(sessions, "apart_from_images", lambda role="": True)

        def take_and_finish():
            job = jobs._next("forge")
            with jobs._lock:
                jobs._end_locked(job, jobs.DONE)

        made = self.sent(plus, monkeypatch, take_and_finish)
        assert made[1][0]["state"] == jobs.DONE
        later = [made[run][0] for run in (2, 3)]
        assert all(job["state"] == jobs.QUEUED and not job["outputs"] for job in later)
        assert jobs._next("forge")["id"] == later[0]["id"]

    def test_a_call_that_could_not_run_makes_runs_that_cannot(self):
        job = {"id": "a" * 16, "state": jobs.FAILED, "error": "No picture.", "finished": 5.0,
               "draft": "x", "prompt": "x"}
        run = jobs._count_run(job, 2, "b" * 16)
        assert run["state"] == jobs.FAILED and run["error"] == "No picture."
        assert jobs._count_run(dict(job, state=jobs.PROPOSED, error=""), 2, "c" * 16)["state"] \
            == jobs.PROPOSED
        for state in (jobs.QUEUED, jobs.WRITING, jobs.RUNNING, jobs.DONE):
            assert jobs._count_run(dict(job, state=state, error=""), 2, "d" * 16)["state"] \
                == jobs.QUEUED
