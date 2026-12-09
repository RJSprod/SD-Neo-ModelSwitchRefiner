"""A reply that failed says why, and the thread says so wherever it is shown.

2026-12-08: "I was trying to chat in the new superfocus mode. I submitted a
prompt and nothing happened." The reply had failed -- the server it needed was
stopped and would not start again -- and every view said either nothing or
"That did not work.", with the reason in the log alone. Here, the server's half
(docs/07 section 64): a failed reply's status is ``The reply failed:`` and the
failure's own words (``failed_status``), and the conversation's snapshot carries
the thread's newest reply when it failed and nothing has changed the thread
since (``last_failure``), so the panel, the studio and LLM Studio can say it and
offer the unanswered message again -- after a reload too. The page's half is
``tests/test_reply_failure_js.py``.

``mc_llm_sessions.conversation`` is replaced with a list of events, as in
``tests/test_conversation_ops.py``, whose fixtures these are.
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_sessions as sessions
from test_conversation_ops import chats, replies, run, store, thread  # noqa: F401

REASON = ("llama.cpp projected 26.7 GB on the card, 1.2 GB more beside it, against 22.8 GB "
          "free: 5.3 GB short, so the start was stopped before the weights loaded")


def failing(monkeypatch, text=REASON, pieces=()):
    events = [sessions.Event(sessions.CHUNK, piece) for piece in pieces]
    events.append(sessions.Event(sessions.FAILED, text))
    monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter(events))


def shown(conversation):
    return service.snapshot(conversation.character, conversation.identifier)


class TestTheStatusSaysWhy:
    def test_a_failed_reply_says_why(self, thread, monkeypatch):
        failing(monkeypatch)

        run("send", thread, payload={"text": "a question"})

        found = ops.get("op-1")
        assert found.phase == ops.FAILED
        assert found.status_text == "The reply failed: Llama.cpp projected 26.7 GB on the " \
            "card, 1.2 GB more beside it, against 22.8 GB free: 5.3 GB short, so the start " \
            "was stopped before the weights loaded."
        assert found.error == REASON
        assert found.describe()["status"] == found.status_text

    def test_the_end_every_view_hears_says_it_too(self, thread, monkeypatch):
        """The terminal event is what the panel and LLM Studio's follower read."""
        import mc_llm_conversation_feed as feed

        failing(monkeypatch, "the server would not start")
        opened = feed.subscribe(page_id="p")

        run("send", thread, payload={"text": "a question"})

        ended = [event for event in opened.poll()
                 if event.get("kind") == service.OPERATION_TERMINAL]
        assert [event["payload"]["status"] for event in ended] == [
            "The reply failed: The server would not start."]
        assert ended[0]["payload"]["phase"] == ops.FAILED

    def test_a_reply_that_raised_says_why(self, thread, monkeypatch):
        def broken(request, cancel):
            raise RuntimeError("the model file could not be read")
            yield  # pragma: no cover

        monkeypatch.setattr(sessions, "conversation", broken)

        run("send", thread, payload={"text": "a question"})

        assert ops.get("op-1").status_text == \
            "The reply failed: The model file could not be read."

    def test_with_no_reason_it_says_what_it_always_said(self, thread, monkeypatch):
        failing(monkeypatch, "")

        run("send", thread, payload={"text": "a question"})

        assert ops.get("op-1").status_text == ops.PHASE_TEXT[ops.FAILED] == "That did not work."

    def test_a_reply_that_was_stopped_is_not_a_failure(self, thread, monkeypatch):
        replies(monkeypatch, pieces=("so far",), terminal=sessions.CANCELLED)

        run("send", thread, payload={"text": "a question"})

        assert ops.get("op-1").status_text == ops.PHASE_TEXT[ops.STOPPED]


class TestFailedStatus:
    def test_on_one_line_as_a_sentence(self):
        assert ops.failed_status("could not\n   start\tthe server") == \
            "The reply failed: Could not start the server."

    def test_a_sentence_keeps_its_own_end(self):
        assert ops.failed_status("Out of memory!") == "The reply failed: Out of memory!"
        assert ops.failed_status("Why?") == "The reply failed: Why?"
        assert ops.failed_status("Done.") == "The reply failed: Done."

    def test_a_long_reason_is_cut_where_the_log_has_the_rest(self):
        said = ops.failed_status("word " * 200)

        assert said.startswith(ops.FAILED_SAYS + "Word word")
        assert said.endswith("…")
        assert len(said) <= len(ops.FAILED_SAYS) + ops.FAILED_WORDS

    def test_a_blank_reason_is_no_reason(self):
        assert ops.failed_status("  \n ") == ops.PHASE_TEXT[ops.FAILED]
        assert ops.failed_status(None) == ops.PHASE_TEXT[ops.FAILED]


class TestTheThreadSaysItsReplyFailed:
    def test_after_a_failed_send_the_snapshot_says_so(self, thread, monkeypatch):
        failing(monkeypatch, "the server would not start")

        run("send", thread, payload={"text": "a question"})

        found = shown(thread)
        assert found["messages"][-1]["role"] == "user"
        assert found["messages"][-1]["text"] == "a question"
        assert found["operation"] is None
        assert found["failure"]["operation_id"] == "op-1"
        assert found["failure"]["action"] == "send"
        assert found["failure"]["status"] == "The reply failed: The server would not start."
        assert found["failure"]["error"] == "the server would not start"

    def test_a_reply_that_came_leaves_none(self, thread, monkeypatch):
        replies(monkeypatch)

        run("send", thread, payload={"text": "a question"})

        assert shown(thread)["failure"] is None

    def test_sending_it_again_and_getting_a_reply_takes_it_away(self, chats, thread,
                                                                monkeypatch):
        failing(monkeypatch)
        run("send", thread, payload={"text": "a question"})
        asked = len(chats.load("Ada", thread.identifier).messages) - 1

        replies(monkeypatch)
        again = run("resend_from_user", thread, index=asked, operation_id="op-2")

        assert again["ok"] is True
        kept = chats.load("Ada", thread.identifier)
        assert [message.role for message in kept.messages][-2:] == ["user", "assistant"]
        assert len(kept.messages) == asked + 2, "answered in place, not in a branch"
        assert shown(thread)["failure"] is None

    def test_sending_it_again_and_failing_again_says_the_new_one(self, chats, thread,
                                                                 monkeypatch):
        failing(monkeypatch, "first")
        run("send", thread, payload={"text": "a question"})
        asked = len(chats.load("Ada", thread.identifier).messages) - 1

        failing(monkeypatch, "second")
        run("resend_from_user", thread, index=asked, operation_id="op-2")

        found = shown(thread)["failure"]
        assert (found["operation_id"], found["action"], found["status"]) == (
            "op-2", "resend_from_user", "The reply failed: Second.")

    def test_a_thread_changed_since_is_one_the_failure_no_longer_describes(
            self, chats, thread, monkeypatch):
        failing(monkeypatch)
        run("send", thread, payload={"text": "a question"})
        asked = len(chats.load("Ada", thread.identifier).messages) - 1
        from test_conversation_service import envelope

        edited = service.submit(envelope("edit_message", thread, index=asked,
                                         payload={"text": "asked differently"},
                                         operation_id="op-edit"))

        assert edited["ok"] is True
        assert shown(thread)["failure"] is None

    def test_a_failure_that_saved_what_it_had_written_stands_at_its_own_write(
            self, chats, thread, monkeypatch):
        """Words written before the failure are kept as the reply; the thread
        then ends with them, and the failure is still its newest news."""
        failing(monkeypatch, "the connection dropped", pieces=("Half an ", "answer"))

        run("send", thread, payload={"text": "a question"})

        kept = chats.load("Ada", thread.identifier)
        assert kept.messages[-1].text == "Half an answer"
        found = shown(thread)["failure"]
        assert found["status"] == "The reply failed: The connection dropped."

    def test_another_threads_failure_is_not_this_ones(self, chats, thread, monkeypatch):
        from prompt_master.chat.history import ASSISTANT, USER

        other = chats.new("Ada")
        other.append(USER, "elsewhere")
        other.append(ASSISTANT, "an answer")
        chats.save(other)
        failing(monkeypatch)

        run("send", thread, payload={"text": "a question"})

        assert shown(other)["failure"] is None
        assert shown(thread)["failure"]["operation_id"] == "op-1"

    def test_a_reply_on_its_way_is_not_a_failure(self, thread, monkeypatch):
        """The newest operation decides: one still running is no failure yet,
        whatever the one before it did."""
        import threading

        failing(monkeypatch)
        run("send", thread, payload={"text": "a question"})
        started, release = threading.Event(), threading.Event()

        def slow(request, cancel):
            started.set()
            release.wait(5)
            yield sessions.Event(sessions.DONE, "eventually")

        monkeypatch.setattr(sessions, "conversation", slow)
        from test_conversation_service import envelope

        asked = len(shown(thread)["messages"]) - 1
        service.submit(envelope("resend_from_user", thread, index=asked, operation_id="op-2"))
        assert started.wait(5)
        try:
            found = shown(thread)
            assert found["operation"]["operation_id"] == "op-2"
            assert found["failure"] is None
        finally:
            release.set()
            assert ops.drain(timeout=10)

    @pytest.mark.parametrize("revision", [None, True, 0])
    def test_a_revision_that_is_not_the_threads_matches_nothing(self, thread, monkeypatch,
                                                               revision):
        failing(monkeypatch)
        run("send", thread, payload={"text": "a question"})
        key = ops.get("op-1").key

        assert ops.last_failure(key, revision) is None
        assert ops.last_failure(key, shown(thread)["conversation"]["revision"]) is not None
