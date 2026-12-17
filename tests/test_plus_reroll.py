"""Re-roll a call's prompt (docs/28 §24).

2026-12-10: "I want for the exact same message to generate a brand new prompt. I believe
this would have to switch out a cache. So the cache up to the point of creating the
prompt, so it can generate another prompt with the same information that would have been
used to generate the prompt in the first place, and then just a different seed. And after
I do a re-roll, I imagine that if I want to start typing to the last message in the
conversation, I have to get the cache back. I'm okay with this reload. I just want it to
be very explicitly shown within the progress dialog."

The real conversation service, store and job runner; the model and Forge are stand-ins.
"""

from __future__ import annotations

import pytest

import mc_llm_cache_update
import mc_llm_conversation_ops as ops
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_api as api
import mc_plus_jobs as jobs
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, png, send,  # noqa: F401
                                    snapshot, store, thread)
from test_plus_jobs import Forge

REPLY = 'Here you are.\n<macro name="krea.cat">a grey cat</macro>\nEnjoy.'


class Writer:
    """The model asked to write a call's prompt again: each request, what the job's card
    said while it read and while it wrote, and what it writes."""

    def __init__(self, monkeypatch, pieces=("a ginger ", "cat</macro>", " more"), fail=""):
        self.requests, self.cards = [], []
        self.pieces = pieces
        self.fail = fail
        # What it had written when it was told to stop, or None while it never was.
        self.stopped = None
        monkeypatch.setattr(sessions, "conversation", self.conversation)

    def card(self):
        (job,) = [job for job in jobs._jobs.values()
                  if job.get("reroll") and job["state"] == jobs.WRITING]
        return job["status"], job.get("progress")

    def conversation(self, request, cancel):
        self.requests.append(request)
        yield sessions.Event(sessions.STATUS, sessions.READING + " 40% of 2,000 tokens",
                             data={"progress": {"share": 0.4, "left": 3.0}})
        self.cards.append(self.card())
        if self.fail:
            yield sessions.Event(sessions.FAILED, self.fail)
            return
        written = []
        for piece in self.pieces:
            if cancel.is_set():
                self.stopped = list(written)
                yield sessions.Event(sessions.CANCELLED, "".join(written))
                return
            written.append(piece)
            yield sessions.Event(sessions.CHUNK, piece)
            self.cards.append(self.card())
        yield sessions.Event(sessions.DONE, "".join(written))


@pytest.fixture
def warmed(monkeypatch):
    """Every read the conversation is given again afterwards, and what it says."""
    found = []
    monkeypatch.setattr(ops, "rewarm",
                        lambda key, said="", restore=False: found.append((key, said)))
    return found


def ran(plus, monkeypatch, reply=REPLY, text="@krea.cat a grey cat", **fields):
    """A reply whose call ran: the job, finished."""
    macro("krea.cat", **fields)
    Model(monkeypatch, reply=reply)
    send(plus, text)
    (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
    with jobs._lock:
        jobs._jobs[job_id].update(state=jobs.DONE, prompt=jobs._jobs[job_id].get("draft") or "x",
                                  refine=False)
    return job_id


def rerolled(job_id, monkeypatch, writer=None):
    """The job a re-roll makes, run: ``(job, Forge stand-in)``."""
    forge = Forge(monkeypatch)
    fresh = jobs.again(job_id, reroll=True)
    jobs._work(jobs._next("forge"))
    return jobs._jobs[fresh["id"]], forge


class TestAsked:
    def test_a_rerolled_run_writes_its_prompt_again_where_the_reply_wrote_it(
            self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        fresh = jobs.again(job_id, reroll=True)
        assert (fresh["prompt"], fresh["refine"]) == ("", True)
        assert fresh["reroll"] == {"how": jobs.WROTE_REPLY, "of": job_id}
        writer = Writer(monkeypatch)
        Forge(monkeypatch)
        jobs._work(jobs._next("forge"))
        (request,) = writer.requests
        # The reply's own words up to its call, the call's opening tag the last of them:
        # written on from there, as it was.
        assert request.messages[-1] == {"role": "assistant",
                                        "content": 'Here you are.\n<macro name="krea.cat">'}
        assert request.prefilled is True and isinstance(request.seed, int)
        assert all("a grey cat" not in str(item.get("content")) for item in request.messages
                   if item["role"] == "assistant")

    def test_each_reroll_has_a_seed_of_its_own(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        writer = Writer(monkeypatch)
        rerolled(job_id, monkeypatch)
        rerolled(job_id, monkeypatch)
        assert writer.requests[0].seed != writer.requests[1].seed

    def test_one_the_refine_pass_wrote_is_asked_of_the_refine_pass_again(
            self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch, reply='<macro name="krea.cat"/>',  # no words: the refine pass writes them
                     text="draw me a cat")
        assert jobs.wrote(jobs._jobs[job_id]) == jobs.WROTE_REFINE
        writer = Writer(monkeypatch, pieces=("A ginger cat, 85mm",))
        job, forge = rerolled(job_id, monkeypatch)
        (request,) = writer.requests
        assert request.messages[-1]["role"] == "user"
        assert request.messages[-2] == {"role": "assistant",
                                        "content": '<macro name="krea.cat"/>'}
        assert job["prompt"] == "A ginger cat, 85mm"
        assert forge.prepared[0]["prompt"] == "A ginger cat, 85mm"

    def test_a_call_added_for_a_macro_your_message_named_is_asked_of_the_refine_pass(
            self, plus, monkeypatch, warmed):
        """The reply did not call it: a call with your words was written into the reply
        for it, and the refine pass wrote its prompt -- which is where a re-roll writes it
        again, not on from the call your words are in."""
        job_id = ran(plus, monkeypatch, reply="Here you are.", text="@krea.cat a grey cat")
        assert jobs.wrote(jobs._jobs[job_id]) == jobs.WROTE_REFINE
        writer = Writer(monkeypatch, pieces=("A ginger cat",))
        job, _ = rerolled(job_id, monkeypatch)
        assert job["reroll"]["how"] == jobs.WROTE_REFINE
        (request,) = writer.requests
        assert request.messages[-1]["role"] == "user"
        assert job["prompt"] == "A ginger cat"

    THINKS = {"chat_template_kwargs": {"enable_thinking": True}}

    def test_written_on_from_the_reply_without_thinking_first(self, plus, monkeypatch, warmed):
        """In the middle of its answer: it writes on, as it did."""
        job_id = ran(plus, monkeypatch)
        monkeypatch.setattr(ops, "_thinking_for", lambda state, *keys: (dict(self.THINKS), {}))
        writer = Writer(monkeypatch)
        rerolled(job_id, monkeypatch)
        assert writer.requests[0].thinking == {}

    def test_the_refine_pass_thinks_as_the_thread_does(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch, reply='<macro name="krea.cat"/>',  # no words: the refine pass writes them
                     text="draw me a cat")
        monkeypatch.setattr(ops, "_thinking_for", lambda state, *keys: (dict(self.THINKS), {}))
        writer = Writer(monkeypatch, pieces=("A ginger cat",))
        rerolled(job_id, monkeypatch)
        assert writer.requests[0].thinking == self.THINKS

    def test_the_reply_is_read_as_the_version_that_made_the_call(self, plus, monkeypatch,
                                                                warmed):
        job_id = ran(plus, monkeypatch, reply='<macro name="krea.cat"/>',  # no words: the refine pass writes them
                     text="draw me a cat")
        conversation = current(plus)
        conversation.messages[-1].add_version("Another answer, from Regenerate.")
        from mc_llm_conversation_service import chats as service_chats

        service_chats().save(conversation)
        writer = Writer(monkeypatch, pieces=("A ginger cat",))
        job, _ = rerolled(job_id, monkeypatch)
        (request,) = writer.requests
        assert request.messages[-2] == {"role": "assistant",
                                        "content": '<macro name="krea.cat"/>'}
        assert job["prompt"] == "A ginger cat"

    def test_what_was_said_after_the_reply_is_not_read(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        Model(monkeypatch, reply="A later answer.")
        send(plus, "A later question.", operation_id="op-2")
        writer = Writer(monkeypatch)
        rerolled(job_id, monkeypatch)
        (request,) = writer.requests
        said = " ".join(str(item.get("content")) for item in request.messages)
        assert "A later question." not in said and "A later answer." not in said
        assert request.messages[-1] == {"role": "assistant",
                                        "content": 'Here you are.\n<macro name="krea.cat">'}

    def test_a_fixed_prompt_has_nothing_to_reroll(self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch, reply='<macro name="krea.cat"/>', text="@krea.cat",
                     prompt={"mode": "fixed", "text": "a cat, always"})
        with pytest.raises(jobs.Refused) as refusal:
            jobs.again(job_id, reroll=True)
        assert str(refusal.value) == ("@krea.cat always runs the prompt it was given: there "
                                      "is no prompt to re-roll.")


class TestWritten:
    def test_the_prompt_ends_where_the_call_closes_and_the_job_runs_it(
            self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        Writer(monkeypatch)
        job, forge = rerolled(job_id, monkeypatch)
        assert job["state"] == jobs.DONE and job["prompt"] == "a ginger cat"
        assert forge.prepared[0]["prompt"] == "a ginger cat"
        assert job["note"] == "Its prompt was re-rolled: written again with a new seed."
        assert job["refine"] is False and job["progress"] is None

    def test_the_card_says_it_sets_the_conversation_aside_how_far_it_has_read_and_writes(
            self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        writer = Writer(monkeypatch)
        rerolled(job_id, monkeypatch)
        (status, progress), (writing, after) = writer.cards[0], writer.cards[1]
        assert status == jobs.REROLL_READING + " 40% of 2,000 tokens"
        assert progress["fraction"] == 0.4 and progress["left"] == 3.0
        assert (writing, after) == (jobs.REROLL_WRITING, None)

    def test_the_conversation_is_read_again_afterwards_and_says_so(self, plus, monkeypatch,
                                                                   warmed):
        job_id = ran(plus, monkeypatch)
        Writer(monkeypatch)
        rerolled(job_id, monkeypatch)
        assert warmed == [(key_of(plus), mc_llm_cache_update.RESTORE)]

    def test_a_model_that_fails_fails_the_job_and_the_conversation_is_still_read_again(
            self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        Writer(monkeypatch, fail="the server went away")
        job, forge = rerolled(job_id, monkeypatch)
        assert job["state"] == jobs.FAILED and forge.prepared == []
        assert job["error"] == "Its prompt could not be re-rolled: the server went away."
        assert warmed == [(key_of(plus), mc_llm_cache_update.RESTORE)]

    def test_the_model_is_stopped_where_it_closes_the_call(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        writer = Writer(monkeypatch)
        job, _ = rerolled(job_id, monkeypatch)
        assert writer.stopped == ["a ginger ", "cat</macro>"]
        assert job["state"] == jobs.DONE and job["prompt"] == "a ginger cat"

    def test_a_model_that_writes_nothing_fails_it_in_a_sentence(self, plus, monkeypatch,
                                                                 warmed):
        job_id = ran(plus, monkeypatch)
        Writer(monkeypatch, pieces=("</macro>",))
        job, forge = rerolled(job_id, monkeypatch)
        assert job["state"] == jobs.FAILED and forge.prepared == []
        assert job["error"] == "Its prompt could not be re-rolled: the model wrote nothing."

    def test_again_on_a_rerolled_run_runs_the_prompt_it_ran(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        Writer(monkeypatch)
        job, _ = rerolled(job_id, monkeypatch)
        fresh = jobs.again(job["id"])
        assert fresh["reroll"] is None and fresh["refine"] is False
        assert fresh["prompt"] == "a ginger cat"

    def test_a_prompt_never_closed_in_time_fails_it(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        writer = Writer(monkeypatch, pieces=("a ginger ", "cat"))
        monkeypatch.setattr(jobs, "REFINE_LIMIT_SECONDS", 0.0)
        job, _ = rerolled(job_id, monkeypatch)
        assert writer.requests and job["state"] == jobs.FAILED
        assert job["error"] == "Its prompt could not be re-rolled: the model took too long."

    def test_a_reply_gone_since_fails_it_in_a_sentence(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        fresh = jobs.again(job_id, reroll=True)
        conversation = current(plus)
        conversation.messages[-1].versions = ["Something else entirely."]
        from mc_llm_conversation_service import chats as service_chats

        service_chats().save(conversation)
        Writer(monkeypatch)
        Forge(monkeypatch)
        jobs._work(jobs._next("forge"))
        assert jobs._jobs[fresh["id"]]["error"] == ("Its prompt could not be re-rolled: the "
                                                    "reply that made it is gone.")


class TestTheReplysWords:
    def test_up_to_the_calls_opening_tag(self):
        text = 'One.\n<macro name="a">x</macro>\nTwo.\n<macro name="b">y</macro>'
        assert mc_plus.before_call(text, 1) == 'One.\n<macro name="a">'
        assert mc_plus.before_call(text, 2) == 'One.\n<macro name="a">x</macro>\nTwo.\n<macro name="b">'

    def test_without_the_result_lines_written_after_an_earlier_call(self):
        text = ('<macro name="a">x</macro>\n[@image.3 made by @a]\nThen.\n'
                '<macro name="b">y</macro>')
        found = mc_plus.before_call(text, 2)
        assert "[@image.3" not in found and found.endswith('Then.\n<macro name="b">')

    @pytest.mark.parametrize("text, step", [
        ('<macro name="a">x</macro>', 2), ('<macro name="a">x</macro>', 0),
        ('<macro name="a"/>', 1), ('<macro name="a">x</macro>', "one")])
    def test_none_for_a_call_that_is_not_there_or_has_no_prompt(self, text, step):
        assert mc_plus.before_call(text, step) is None


class TestAsAPageAsks:
    def test_reroll_is_one_of_a_jobs_actions(self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch)
        code, answer = api.job_action(job_id, "reroll", {})
        assert code == 200 and answer["job"]["reroll"] == {"how": jobs.WROTE_REPLY,
                                                           "of": job_id}

    def test_refused_in_its_own_words(self, plus, monkeypatch):
        job_id = ran(plus, monkeypatch, reply='<macro name="krea.cat"/>', text="@krea.cat",
                     prompt={"mode": "fixed", "text": "a cat, always"})
        code, answer = api.job_action(job_id, "reroll", {})
        assert code == 409 and "no prompt to re-roll" in answer["error"]["message"]
