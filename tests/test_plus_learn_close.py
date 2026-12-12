"""When Learn's conversation closes, its start of the model goes; its thread stays.

The user, 2026-12-12: "we can keep the history of the text (thread) that was put into the
learn conversation, but let's not keep the cache around after it closes." Learn's questions
run the model on a start of its own (``mc_llm_runtime.sized``, ``test_plus_learn_start``),
which holds the conversation's slots and llama-server's copies of it in system RAM; nothing
of it is ever written to disk. Closing Learn -- Back, another thread or character, the page
put away, or :data:`mc_plus_learn.IDLE_SECONDS` with no question -- stops that start, now or
when the answer being written ends (``mc_plus_learn.close``, ``POST …/plus/learn/close``).
"""
from __future__ import annotations

import logging
import threading
import types

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_sessions as sessions
import mc_plus_api as api
import mc_plus_learn as learn
from test_plus_conversation import (Model, chats, current, key_of, send, store,  # noqa: F401
                                    thread)
from test_plus_learn import guide, learning, on_the_fastest_card, submitted  # noqa: F401


class Stand:
    """``mc_llm_runtime.runtime`` as Learn's closing sees it: what it was asked to stop."""

    def __init__(self):
        self.reasons = []
        self.stops = True

    def stop_asked(self, reason):
        self.reasons.append(reason)
        if isinstance(self.stops, Exception):
            raise self.stops
        return self.stops


@pytest.fixture
def stand(monkeypatch):
    import mc_llm_runtime

    found = Stand()
    monkeypatch.setattr(mc_llm_runtime, "runtime", found)
    return found


class Timers:
    """``threading.Timer`` as the idle close makes them: started, run only by the test."""

    def __init__(self):
        self.made = []

    def __call__(self, interval, function, args=()):
        timer = types.SimpleNamespace(interval=interval, function=function, args=tuple(args),
                                      daemon=False, started=False, cancelled=False)
        timer.start = lambda: setattr(timer, "started", True)
        timer.cancel = lambda: setattr(timer, "cancelled", True)
        self.made.append(timer)
        return timer

    @staticmethod
    def fire(timer):
        timer.function(*timer.args)


@pytest.fixture
def timers(monkeypatch):
    found = Timers()
    monkeypatch.setattr(learn, "threading", types.SimpleNamespace(Timer=found))
    return found


ADA = learn.key_for("Ada")
PLAIN = types.SimpleNamespace(character="Ada", thread_id="thread-1")


def settled():
    """Every reply ended and its thread gone: Learn is told an answer ended as the reply's
    thread ends, a moment after the reply says it has (``ops._run``)."""
    assert ops.drain(timeout=10)
    for found in threading.enumerate():
        if found.name.startswith("mc-conversation-"):
            found.join(10)


# ------------------------------------------------------------------- closing --


class TestClosing:
    def test_with_nothing_asked_learn_s_start_is_stopped_now(self, stand, timers):
        assert learn.close() == {"ok": True, "stopped": True, "when": "now"}
        assert stand.reasons == [learn.CLOSED]

    def test_while_an_answer_is_written_it_waits_for_its_end(self, stand, timers):
        learn.asking(ADA)

        assert learn.close() == {"ok": True, "stopped": False, "when": "answered"}
        assert stand.reasons == []

        learn.answered(ADA)

        assert stand.reasons == [learn.CLOSED]
        assert timers.made == [], "nothing is left to close later"

    def test_closing_while_two_answers_are_written_waits_for_both(self, stand, timers):
        learn.asking(ADA)
        learn.asking(ADA)
        assert learn.close()["when"] == "answered"

        learn.answered(ADA)

        assert stand.reasons == [], "an answer is still being written"

        learn.answered(ADA)

        assert stand.reasons == [learn.CLOSED]

    def test_a_question_after_closing_keeps_it_open(self, stand, timers):
        learn.asking(ADA)
        learn.close()
        learn.asking(ADA)

        learn.answered(ADA)
        learn.answered(ADA)

        assert stand.reasons == []
        assert len(timers.made) == 1 and timers.made[0].started

    def test_closing_twice_stops_once_what_runs(self, stand, timers):
        learn.close()
        stand.stops = False

        assert learn.close() == {"ok": True, "stopped": False, "when": "now"}
        assert stand.reasons == [learn.CLOSED, learn.CLOSED]

    def test_another_conversation_s_questions_are_not_counted(self, stand, timers):
        learn.asking(PLAIN)
        learn.answered(PLAIN)

        assert timers.made == []
        assert learn.close()["when"] == "now"
        assert stand.reasons == [learn.CLOSED]

    def test_a_runtime_that_cannot_stop_is_said_and_close_still_answers(self, stand, timers,
                                                                       caplog):
        stand.stops = RuntimeError("no")

        with caplog.at_level(logging.WARNING, logger="model_chain"):
            answer = learn.close()

        assert answer == {"ok": True, "stopped": False, "when": "now"}
        assert any("Learn's own start of the model could not be stopped" in record.getMessage()
                   for record in caplog.records)

    def test_the_log_says_what_went_and_that_the_thread_stays(self, stand, timers, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            learn.close()

        (line,) = [record.getMessage() for record in caplog.records
                   if "start of its own for Learn" in record.getMessage()]
        assert line.startswith("Model Chain")
        assert line.endswith(": Conversation+ — Learn's conversation was closed: the model's "
                             "start of its own for Learn was stopped, and nothing of the "
                             "conversation is kept in memory; its thread stays")

    def test_nothing_stopped_is_nothing_said(self, stand, timers, caplog):
        stand.stops = False

        with caplog.at_level(logging.INFO, logger="model_chain"):
            learn.close()

        assert not any("start of its own for Learn" in record.getMessage()
                       for record in caplog.records)


class TestTheIdleClose:
    def test_an_answer_arms_it_for_fifteen_minutes(self, stand, timers):
        learn.asking(ADA)
        learn.answered(ADA)

        (timer,) = timers.made
        assert timer.interval == learn.IDLE_SECONDS == 15 * 60
        assert timer.started and timer.daemon

    def test_it_stops_learn_s_start_and_says_why(self, stand, timers):
        learn.asking(ADA)
        learn.answered(ADA)

        timers.fire(timers.made[0])

        assert stand.reasons == [f"{learn.CLOSED}: no question for 15 minutes"]

    def test_a_question_before_it_cancels_it(self, stand, timers):
        learn.asking(ADA)
        learn.answered(ADA)
        learn.asking(ADA)

        first = timers.made[0]
        assert first.cancelled
        timers.fire(first)  # one whose thread had already woken

        assert stand.reasons == []

    def test_the_next_answer_arms_a_new_one(self, stand, timers):
        learn.asking(ADA)
        learn.answered(ADA)
        learn.asking(ADA)
        learn.answered(ADA)

        assert len(timers.made) == 2
        timers.fire(timers.made[1])
        assert stand.reasons == [f"{learn.CLOSED}: no question for 15 minutes"]

    def test_closing_cancels_it(self, stand, timers):
        learn.asking(ADA)
        learn.answered(ADA)

        learn.close()

        assert timers.made[0].cancelled
        assert stand.reasons == [learn.CLOSED]

    def test_forgetting_cancels_it(self, stand, timers):
        learn.asking(ADA)
        learn.answered(ADA)

        learn.forget()

        assert timers.made[0].cancelled


# ------------------------------------------------------- the questions tell it --


class Slow:
    """A model whose answer waits for the test to let it go."""

    def __init__(self, monkeypatch, fails=False):
        self.asked = threading.Event()
        self.go = threading.Event()
        self.fails = fails
        monkeypatch.setattr(sessions, "conversation", self.conversation)

    def conversation(self, request, cancel):
        self.asked.set()
        self.go.wait(10)
        if self.fails:
            raise RuntimeError("the server went away")
        yield sessions.Event(sessions.CHUNK, "An answer.")
        yield sessions.Event(sessions.DONE, "An answer.")


class TestTheQuestionsTellIt:
    def test_learn_closed_while_its_answer_is_written_is_stopped_when_it_ends(
            self, stand, timers, monkeypatch):
        slow = Slow(monkeypatch)

        assert submitted(learning(), "what is a macro?")["ok"]
        assert slow.asked.wait(10)
        assert learn.close() == {"ok": True, "stopped": False, "when": "answered"}
        assert stand.reasons == []

        slow.go.set()
        settled()

        assert stand.reasons == [learn.CLOSED]

    def test_an_answer_that_failed_ends_it_too(self, stand, timers, monkeypatch):
        slow = Slow(monkeypatch, fails=True)

        assert submitted(learning(), "what is a macro?")["ok"]
        assert slow.asked.wait(10)
        learn.close()
        slow.go.set()
        settled()

        assert stand.reasons == [learn.CLOSED]

    def test_an_answer_that_ended_arms_the_idle_close(self, stand, timers, monkeypatch):
        Model(monkeypatch)

        send(learning(), "what is a macro?")
        settled()

        (timer,) = timers.made
        assert timer.started and stand.reasons == []

    def test_a_question_in_a_thread_of_the_model_s_own_tells_it_nothing(self, thread, stand,
                                                                        timers, monkeypatch):
        Model(monkeypatch)

        send(thread, "hello")
        settled()

        assert timers.made == []
        assert learn.close()["when"] == "now"

    def test_its_questions_run_at_learn_s_own_context_and_the_meter_says_it(self, monkeypatch):
        Model(monkeypatch)
        monkeypatch.setattr(ops, "_context_size", lambda: 8192)
        conversation = learning()

        send(conversation, "what is a macro?")

        key = key_of(conversation)
        assert ops._context_of(key) == learn.context_of(key) > 8192
        assert ops._context_of(types.SimpleNamespace(character="Ada", thread_id="t1")) == 8192


# ------------------------------------------------------------------ the routes --


class TestTheRoutes:
    def test_ask_about_this_says_both_contexts(self, monkeypatch):
        monkeypatch.setattr(ops, "_context_size", lambda: 8192)

        status, body = api.learn({"character": "Ada"})

        assert status == 200
        assert body["context"] in learn.CONTEXT_STEPS and body["context"] > 8192
        assert body["model_context"] == 8192
        assert body["context"] == learn.context_of(learn.key_for("Ada"))

    def test_a_context_that_cannot_be_worked_out_is_none(self, monkeypatch):
        def broken(key):
            raise RuntimeError("no")

        monkeypatch.setattr(ops, "_learn_context", broken)

        status, body = api.learn({"character": "Ada"})

        assert status == 200
        assert (body["context"], body["model_context"]) == (0, 0)

    def test_close_stops_learn_s_start(self, stand, timers):
        status, body = api.learn_close({})

        assert status == 200
        assert body == {"ok": True, "stopped": True, "when": "now"}
        assert stand.reasons == [learn.CLOSED]

    def test_close_that_fails_says_the_log_has_it(self, monkeypatch, caplog):
        def broken(reason=learn.CLOSED):
            raise RuntimeError("no")

        monkeypatch.setattr(learn, "close", broken)
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            status, body = api.learn_close({})

        assert (status, body["error"]["code"]) == (500, "failed")
        assert body["error"]["message"] == "Learn could not be closed; the log says why."
        assert any("Learn could not be closed" in record.getMessage()
                   for record in caplog.records)

    def test_it_is_one_of_the_routes(self):
        assert api.LEARN_CLOSE_ROUTE == api.PREFIX + "/learn/close"
        assert api.LEARN_CLOSE_ROUTE in api.ROUTES

    def test_on_fastapi_only_the_page_may_close_it(self, stand, timers):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import mc_llm_conversation_api as conversation

        app = fastapi.FastAPI()
        assert api.install(None, app) is True
        client = testclient.TestClient(app)

        assert client.post(api.LEARN_CLOSE_ROUTE, json={}).status_code == 401
        assert stand.reasons == []

        answered = client.post(api.LEARN_CLOSE_ROUTE, json={},
                               headers={conversation.HEADER: conversation.session_token()})

        assert answered.status_code == 200
        assert answered.json() == {"ok": True, "stopped": True, "when": "now"}
        assert stand.reasons == [learn.CLOSED]
