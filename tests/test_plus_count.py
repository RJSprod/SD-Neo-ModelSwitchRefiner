"""Conversation+'s Count: replies to your message, each written fresh (docs/28 §73, round 137).

The user, 2026-12-17: "tell the LLM how many times to auto 'retry' its response. So if i
tell it to make ten images with batch count 2, then i should get two replies, each with ten
images"; "make sure they give the LLM the ability to compose the most fresh prompt, so it
does not get influenced by an effort to create the same thing already due to reroll /
retry"; and, of a reply that makes nothing, "Yes" -- it is answered again too.

Until then (docs/28 §27) the Count re-rolled each call's prompt from the reply's own words,
up to its call, which the model read first. Each reply of a count is now a version of the
reply to your message, written from the conversation as it stood at your message: it
never reads the replies before it, and it has a seed of its own.
"""

from __future__ import annotations

import mc_llm_conversation_ops as ops
import mc_plus
import mc_plus_jobs as jobs
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    snapshot, store, thread)

REPLY = 'Here.\n<macro name="krea.cat">a grey cat</macro>\nDone.'


def counted(plus, monkeypatch, count=3, size=2, reply=REPLY):
    macro("krea.cat")
    mc_plus.set_state(key_of(plus), batch_size=size, batch_count=count)
    model = Model(monkeypatch, reply=reply)
    send(plus, "@krea.cat a grey cat")
    return model


class TestACountIsReplies:
    def test_count_three_is_three_versions_of_the_reply(self, plus, monkeypatch):
        model = counted(plus, monkeypatch)
        last = current(plus).messages[-1]
        assert len(last.versions) == 3
        assert len(model.requests) == 3

    def test_each_reply_reads_the_conversation_as_it_stood_at_your_message(self, plus,
                                                                         monkeypatch):
        model = counted(plus, monkeypatch)
        first, *later = [request.messages for request in model.requests]
        for messages in later:
            assert messages == first
            assert messages[-1]["role"] == "user"
            assert not any(REPLY in str(item.get("content")) for item in messages)

    def test_each_reply_has_a_seed_of_its_own(self, plus, monkeypatch):
        model = counted(plus, monkeypatch)
        seeds = [request.seed for request in model.requests]
        fixed = [seed for seed in seeds if seed >= 0]
        # A new seed each reply: drawn by llama-server (-1), or by the request, never one
        # reply's seed for another.
        assert len(seeds) == 3 and len(set(fixed)) == len(fixed)

    def test_each_reply_runs_its_own_calls_once(self, plus, monkeypatch):
        counted(plus, monkeypatch)
        made = [job for job in jobs._jobs.values()]
        assert len(made) == 3
        assert all(job["batch"] == {"size": 2, "count": 1} for job in made)
        assert not any("count_of" in job or job.get("reroll") for job in made)

    def test_a_count_of_one_is_one_reply(self, plus, monkeypatch):
        model = counted(plus, monkeypatch, count=1)
        assert len(model.requests) == 1
        assert len(current(plus).messages[-1].versions) == 1

    def test_a_reply_that_makes_nothing_is_answered_again_too(self, plus, monkeypatch):
        model = counted(plus, monkeypatch, count=2, reply="Just words.")
        assert len(model.requests) == 2
        assert len(current(plus).messages[-1].versions) == 2

    def test_a_plain_thread_has_no_count(self, thread, monkeypatch):
        mc_plus.set_state(key_of(thread), on=False, batch_count=3)
        model = Model(monkeypatch)
        send(thread, "hello again")
        assert len(model.requests) == 1

    def test_a_retry_you_press_is_one_reply(self, plus, monkeypatch):
        from test_plus_conversation import run

        model = counted(plus, monkeypatch, count=2)
        run("regenerate", current(plus), operation_id="op-2")
        assert len(model.requests) == 3
        assert len(current(plus).messages[-1].versions) == 3

    def test_the_window_is_not_moved_until_the_last_reply(self, plus, monkeypatch):
        looked = []
        monkeypatch.setattr(ops, "_look_ahead", lambda key, plan: looked.append(1) or False)
        counted(plus, monkeypatch, count=3)
        assert len(looked) == 1


class TestCallsAreNotRerolled:
    def test_no_call_is_run_again_with_its_prompt_rerolled(self, plus, monkeypatch):
        counted(plus, monkeypatch)
        assert jobs.count_runs(key_of(plus), [{"name": "krea.cat"}], ["j0000000000000001"]) == {}

    def test_a_jobs_batch_is_the_bars_size_once(self, plus, monkeypatch):
        record = macro("krea.cat")
        mc_plus.set_state(key_of(plus), batch_size=4, batch_count=5)
        assert mc_plus.batch_for(key_of(plus), record) == {"size": 4, "count": 1}

    def test_a_wangp_job_is_one_video(self, plus, monkeypatch):
        record = {"target": "wangp", "prompt": {"mode": "model"}}
        mc_plus.set_state(key_of(plus), batch_size=4, batch_count=5)
        assert mc_plus.batch_for(key_of(plus), record) == {"size": 1, "count": 1}
