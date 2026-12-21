"""The thread on screen goes first (2026-12-21).

The user's words: "If i switch conversations ... when I return, any work that was in
progress and abandoned should continue. Let's say ten images are being created and we
were on number three when I abandoned by starting a new prompt in a new thread,
switching back to that thread should continue what was queued for generation, or text
that being written."

- a message in thread B holds every other Conversation+ thread's work: a reply being
  written stops where it is, its words kept (``ops.hold_others``), its pictures not yet
  started wait in their lane (``mc_plus_jobs.hold_except``), and so do its Count's next
  reply and its prompts' passes;
- opening the thread again (``ops.resume``, from ``ops.get_ready``) lets it all go on:
  the reply from its own words, a prefill, as a guide's continuation does;
- every lane serves the thread on screen first (``mc_plus_jobs.on_screen``);
- only a message holds anything: looking at another thread does not.
"""

from __future__ import annotations

import threading

import pytest

import mc_llm_conversation_ops as ops
import mc_plus
import mc_plus_jobs as jobs
from mc_llm_conversation_store import Key
from test_plus_chosen_guides import Model, saved_reply
from test_plus_conversation import key_of, macro, plus, send, store, thread, chats  # noqa: F401

OTHER = Key(character="Ada", thread_id="elsewhere")


@pytest.fixture(autouse=True)
def clean():
    ops._held.clear()
    ops._held_counts.clear()
    jobs._held.clear()
    jobs._screen["thread"] = None
    yield
    ops._held.clear()
    ops._held_counts.clear()
    jobs._held.clear()
    jobs._screen["thread"] = None


class TestAHeldReply:
    def test_it_stops_and_goes_on_from_its_words_when_opened(self, plus, monkeypatch):
        key = key_of(plus)
        statuses = []
        once = []

        def between(index):
            if index == 0 and not once:
                once.append(1)
                ops.hold_others(OTHER)
                threading.Timer(0.4, lambda: ops.resume(key)).start()

        real_advance = ops._advance

        def advance(operation, phase, status="", **rest):
            statuses.append(status)
            return real_advance(operation, phase, status=status, **rest)

        monkeypatch.setattr(ops, "_advance", advance)
        model = Model(monkeypatch, ["A grey cat sits ", "on the warm sofa."], between=between)
        send(plus, "Tell me about a cat")
        assert saved_reply(plus) == "A grey cat sits on the warm sofa."
        assert len(model.replies) == 2, "written again from its words once opened"
        prefill = model.replies[1].messages[-1]
        assert prefill["role"] == "assistant" and prefill["content"] == "A grey cat sits "
        assert ops.HELD_TEXT in statuses

    def test_a_reply_in_the_thread_sent_in_is_not_held(self, plus, monkeypatch):
        key = key_of(plus)
        model = Model(monkeypatch, ["One ", "two."],
                      between=lambda index: ops.hold_others(key) if index == 0 else None)
        send(plus, "Count")
        assert saved_reply(plus) == "One two."
        assert len(model.replies) == 1

    def test_a_stop_ends_its_wait(self, plus, monkeypatch):
        once = []

        def between(index):
            if index == 0 and not once:
                once.append(1)
                ops.hold_others(OTHER)
                operation = next(iter(ops._operations.values()))
                threading.Timer(0.3, lambda: ops.stop(operation.operation_id)).start()

        Model(monkeypatch, ["Stopped ", "here."], between=between)
        send(plus, "Go")
        assert ops.drain(timeout=10)

    def test_replying_leaves_a_held_reply_out(self, plus):
        operation = type("Operation", (), {"key": key_of(plus), "phase": ops.GENERATING,
                                           "held": True})()
        with ops._guard:
            ops._operations["held-op"] = operation
        try:
            assert not ops.replying(besides="")
        finally:
            with ops._guard:
                ops._operations.pop("held-op", None)


class TestTheCount:
    def test_a_held_thread_s_count_waits_until_it_is_opened(self, plus, monkeypatch):
        key = key_of(plus)
        begun = []
        monkeypatch.setattr(ops, "begin", lambda envelope, scope: begun.append(envelope))
        operation = type("Operation", (), {"key": key, "count_left": 2, "page_id": "",
                                           "scope": "studio"})()
        ops._held.add(ops._ready_id(key))
        assert ops._next_of_count(operation) is True
        assert begun == [] and ops._held_counts
        ops.resume(key)
        for worker in threading.enumerate():
            if worker.name == "mc-conversation-count":
                worker.join(5)
        assert len(begun) == 1


def context(**changes):
    return dict(dict(named=["krea.cat"], ask_first=False, given="", wildcards=[],
                     bbox=False, loras={}, pictures=[], offered=None), **changes)


def made(key, name="krea.cat"):
    job_id = jobs.new_id()
    jobs.create(key, [{"name": name, "prompt": "a cat", "inputs": {}, "fixed": False,
                       "settings": {}}], [job_id], **context())
    return job_id


class TestTheLanes:
    def test_the_thread_on_screen_goes_first(self, plus):
        macro("krea.cat")
        mc_plus.set_state(OTHER, on=True)
        older = made(OTHER)
        newer = made(key_of(plus))
        jobs.on_screen(key_of(plus))
        assert jobs._next(jobs.FORGE)["id"] == newer
        assert jobs._next(jobs.FORGE)["id"] == older

    def test_a_held_thread_s_pictures_wait_until_it_is_opened(self, plus):
        macro("krea.cat")
        mc_plus.set_state(OTHER, on=True)
        waiting = made(OTHER)
        assert jobs.hold_except(key_of(plus)) == {jobs._ident(OTHER)}
        assert jobs._next(jobs.FORGE) is None
        assert jobs.describe(jobs._jobs[waiting])["status"] == jobs.HELD_STATUS
        ops.resume(OTHER)
        assert jobs._next(jobs.FORGE)["id"] == waiting

    def test_a_running_picture_is_not_stopped(self, plus):
        macro("krea.cat")
        mc_plus.set_state(OTHER, on=True)
        running = made(OTHER)
        assert jobs._next(jobs.FORGE)["id"] == running
        jobs.hold_except(key_of(plus))
        assert jobs._jobs[running]["state"] == jobs.RUNNING

    def test_looking_at_another_thread_holds_nothing(self, plus):
        macro("krea.cat")
        mc_plus.set_state(OTHER, on=True)
        waiting = made(OTHER)
        ops.get_ready(key_of(plus))
        assert jobs._next(jobs.FORGE)["id"] == waiting
