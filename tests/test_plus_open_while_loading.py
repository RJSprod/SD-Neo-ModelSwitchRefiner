"""A thread opened while the model loads shows at once; a message elsewhere stops its load.

2026-12-21, the user, after a restart: "when. open conversation +, it should show me the
conversation as soon as possible. right now, its waiting for load. the load should only
possibly block or delay a response, not the viewing on a thread!" -- and then: "make it
show asap while load is in background. Load get interrupted if I send a prompt from a
different thread than what's loading".

The thread's snapshot counted its context and its injected words in the running model's
tokens, and asking whether a model ran (``Runtime.warm_client``) waited for the runtime's
lock, which a model's start holds from end to end: 23 s in the user's log. A page now asks
``Runtime.client_now`` (``mc_llm_tokens.for_view``), which does not wait, and estimates
meanwhile. A reply, Trim and every request built still count in the model's own tokens.

A thread being got ready as it was opened (``ops._open_ready``) stops for your message in
another thread (``ops._stop_openings``): waiting for the card's turn it starts nothing, a
start under way goes on for the message, and it is not read ahead after it.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import pytest

import mc_llm_cache_update as cache_update
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_runtime
import mc_llm_sessions as sessions
import mc_llm_tokens
import mc_plus
from test_plus_conversation import Model, chats, key_of, plus, send, store, thread  # noqa: F401

SECRET = "zebra-umbrella"
"""Words of the conversation that no log line may carry."""


def until(check, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


class Held:
    """The runtime's lock held by another thread, as a model's start holds it."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.held, self.let_go = threading.Event(), threading.Event()

    def __enter__(self):
        def hold():
            with self.runtime._lock:
                self.held.set()
                self.let_go.wait(30)

        self.thread = threading.Thread(target=hold, daemon=True)
        self.thread.start()
        assert self.held.wait(5)
        return self

    def __exit__(self, *_):
        self.let_go.set()
        self.thread.join(5)


def timed(call, limit=3.0):
    """``(answer, seconds)``, or a failure when it took longer than ``limit``."""
    box = {}
    began = time.monotonic()
    worker = threading.Thread(target=lambda: box.setdefault("answer", call()), daemon=True)
    worker.start()
    worker.join(limit)
    assert not worker.is_alive(), "it waited for the model's start"
    return box.get("answer"), time.monotonic() - began


class TestTheThreadShowsWhileTheModelStarts:
    def test_its_snapshot_is_drawn_with_its_counts_estimated(self, plus):
        runtime = sessions._runtime_for("").runtime
        runtime._client_now_missed = None
        with Held(runtime):
            shown, seconds = timed(lambda: service.snapshot(plus.character, plus.identifier))
        assert seconds < 1.0
        assert [message["text"] for message in shown["messages"]] == ["hello", "hello to you"]
        assert shown["context"] is not None and shown["context"]["exact"] is False

    def test_client_now_waits_a_moment_and_then_not_at_all_while_the_start_goes_on(self):
        runtime = sessions._runtime_for("").runtime
        runtime._client_now_missed = None
        with Held(runtime):
            first, waited = timed(runtime.client_now)
            second, again = timed(runtime.client_now)
        assert first is None and second is None
        assert mc_llm_runtime.CLIENT_NOW_SECONDS * 0.8 <= waited < 1.0
        assert again < 0.1
        # Once the lock is free it is asked as warm_client asks, and remembers no miss.
        answer, _ = timed(runtime.client_now)
        assert answer == runtime.warm_client()
        assert runtime._client_now_missed is None

    def test_a_page_counts_by_client_now_and_a_request_by_warm_client(self, monkeypatch):
        asked = []

        class Runtime:
            def warm_client(self, needs_vision=False):
                asked.append("warm_client")

            def client_now(self, needs_vision=False):
                asked.append("client_now")

        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": sessions._Resolved(Runtime(), None, None))
        assert mc_llm_tokens.for_view().exact is False
        assert mc_llm_tokens.for_server().exact is False
        assert asked == ["client_now", "warm_client"]

    def test_a_runtime_without_client_now_is_asked_warm_client(self, monkeypatch):
        asked = []

        class Runtime:
            def warm_client(self, needs_vision=False):
                asked.append("warm_client")

        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": sessions._Resolved(Runtime(), None, None))
        mc_llm_tokens.for_view()
        assert asked == ["warm_client"]

    def test_the_views_count_by_for_view(self):
        folder = Path(__file__).resolve().parent.parent
        ops_source = (folder / "mc_llm_conversation_ops.py").read_text(encoding="utf-8")
        service_source = (folder / "mc_llm_conversation_service.py").read_text(encoding="utf-8")
        panel = (folder / "mc_llm_chat_panel.py").read_text(encoding="utf-8")
        assert "counter = mc_llm_tokens.for_view(window.ratio)\n    memo = " in ops_source
        assert ops_source.count("mc_llm_tokens.for_view(window.ratio)") == 2
        assert "mc_llm_injection.view(key.character, key.thread_id, mc_llm_tokens.for_view())" \
            in service_source
        assert "mc_llm_injection.view(who, identifier, mc_llm_tokens.for_view())" in panel
        # Trim keeps the model's own count.
        assert "history, before, mc_llm_tokens.for_server(before.ratio), keep," in service_source

    def test_the_page_draws_it_again_once_the_reading_is_over(self):
        store_js = (Path(__file__).resolve().parent.parent / "javascript"
                    / "forge_assistant_store.js").read_text(encoding="utf-8")
        assert ("if (!payload.updating && mine && shown.context && shown.context.exact === false) {\n"
                "                    this.refresh();") in store_js


@pytest.fixture
def other(chats, plus):
    """A second Conversation+ thread of the same character."""
    from prompt_master.chat.history import ASSISTANT, USER

    found = chats.new("Ada")
    found.append(USER, f"another {SECRET}")
    found.append(ASSISTANT, "another reply")
    chats.save(found)
    mc_plus.set_state(key_of(found), on=True)
    return found


class Loading:
    """The model's start for an opened thread, stood in for: it waits for the test's word."""

    def __init__(self, monkeypatch):
        self.asked = []
        self.entered, self.gate = threading.Event(), threading.Event()
        self.warmed = []
        self.dropped = []
        self.published = []
        monkeypatch.setattr(cache_update, "warm", lambda: False)
        monkeypatch.setattr(sessions, "preload", self.preload)
        monkeypatch.setattr(ops, "rewarm", lambda key, said="": self.warmed.append(key) or True)
        monkeypatch.setattr(cache_update, "drop",
                            lambda name, why="": self.dropped.append(name) or True)
        real = service.publish

        def publish(kind, key, **payload):
            if kind == service.CACHE_UPDATE:
                self.published.append((key, payload.get("updating"), payload.get("line")))
            return real(kind, key, **payload)

        monkeypatch.setattr(service, "publish", publish)

    def preload(self, needs_vision=False, needs_video=False, waiting=None, why=""):
        self.asked.append({"waiting": waiting, "why": why})
        self.entered.set()
        self.gate.wait(10)
        return True


class TestAMessageInAnotherThreadStopsTheLoad:
    def test_the_opened_thread_is_not_read_after_its_load(self, plus, other, monkeypatch,
                                                         caplog):
        loading = Loading(monkeypatch)
        Model(monkeypatch)
        opened = key_of(plus)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert ops.get_ready(opened)["started"] is True
            assert loading.entered.wait(5)
            (asked,) = loading.asked
            assert asked["why"] == sessions.PRELOAD_FOR_OPENING
            assert asked["waiting"].is_set() is False
            send(other, f"hello {SECRET}")
            assert asked["waiting"].is_set() is True
            # Its line is put away at once.
            assert (opened, False, None) in loading.published
            loading.gate.set()
            assert until(lambda: any("so this one is not read" in record.getMessage()
                                     for record in caplog.records))
        # Read ahead after its reply, the thread the message went to alone.
        assert opened not in loading.warmed
        lines = [record.getMessage() for record in caplog.records]
        assert any("1 other conversation(s) being got ready as opened stopped" in line
                   for line in lines)
        assert not any(SECRET in line or "Ada" in line for line in lines)
        # Opened again, it is got ready again at once.
        loading.gate.clear()
        loading.entered.clear()
        assert ops.get_ready(opened)["started"] is True
        loading.gate.set()
        assert until(lambda: opened in loading.warmed)

    def test_a_message_in_the_same_thread_does_not_stop_it(self, plus, monkeypatch):
        loading = Loading(monkeypatch)
        Model(monkeypatch)
        assert ops.get_ready(key_of(plus))["started"] is True
        assert loading.entered.wait(5)
        send(plus, "hello again")
        assert loading.asked[0]["waiting"].is_set() is False
        loading.gate.set()

    def test_one_scheduled_as_the_message_came_is_dropped(self, plus, monkeypatch, caplog):
        loading = Loading(monkeypatch)
        loading.gate.set()
        opened = key_of(plus)

        def rewarm(key, said=""):
            # The message elsewhere comes just as its reading is scheduled.
            ops._stop_openings(service.store_module.Key(character="Ada", thread_id="elsewhere"))
            loading.warmed.append(key)
            return True

        monkeypatch.setattr(ops, "rewarm", rewarm)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert ops.get_ready(opened)["started"] is True
            assert until(lambda: loading.dropped)
        assert loading.dropped == [service.conversation_name(opened)]
        assert until(lambda: any("so this one is not read" in record.getMessage()
                                 for record in caplog.records))

    def test_the_line_of_a_thread_opened_again_since_is_left(self, plus, monkeypatch):
        loading = Loading(monkeypatch)
        opened = key_of(plus)
        ident = ops._ready_id(opened)
        stop = sessions.Cancellation()
        newer = sessions.Cancellation()
        with ops._opened_guard:
            ops._opened_now[ident] = newer
        stop.cancel()
        ops._stood_down(opened, stop, time.monotonic(), True)
        assert loading.published == []
        with ops._opened_guard:
            ops._opened_now.pop(ident, None)


@pytest.mark.llm_preload
class TestThePreloadsStop:
    @pytest.fixture
    def card(self, monkeypatch):
        seen = {"acquired": 0, "released": 0, "clients": []}

        def acquire(self):
            seen["acquired"] += 1
            return not self.cancel.is_set()
            yield  # pragma: no cover

        monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
        monkeypatch.setattr(sessions._Gpu, "release",
                            lambda self: seen.__setitem__("released", seen["released"] + 1))
        monkeypatch.setattr(sessions, "_client",
                            lambda *args, **kwargs: seen["clients"].append(kwargs))

        class Runtime:
            def warm_client(self, needs_vision=False, needs_video=False):
                return None

        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": sessions._Resolved(Runtime(), None, None))
        return seen

    def test_stopped_while_it_waits_for_the_turn_it_starts_nothing(self, card):
        waiting = sessions.Cancellation()
        waiting.cancel()
        assert sessions.preload(True, waiting=waiting) is False
        assert card["clients"] == []

    def test_a_start_under_way_is_not_stopped_with_it(self, card, caplog):
        waiting = sessions.Cancellation()
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert sessions.preload(True, waiting=waiting,
                                    why=sessions.PRELOAD_FOR_OPENING) is True
        (started,) = card["clients"]
        assert started["cancel"] is not waiting.event
        waiting.cancel()
        assert started["cancel"].is_set() is False
        assert any("loaded for a Conversation+ thread opened" in record.getMessage()
                   for record in caplog.records)

    def test_deep_visions_says_what_it_said(self, card, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert sessions.preload(True) is True
        assert any("loaded while pose and depth were read" in record.getMessage()
                   for record in caplog.records)
