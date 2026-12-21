"""The thread on screen goes first (2026-12-21).

The user, after a restart: "I just opened after update, and went to my conversation+ and
tried to open a new thread with a new message. Its been over two minutes and i just see a
status message about cache updating ... if I send a new message, i really need all the
cache loading for none relevant content to be halted ... It looks like its loading cache for
a thread im not even on." The logs: every thread opened was read whole in turn -- 90,787
tokens in 110.9 s, then 185,707 in 233.7 s -- and the message waited 3.5 minutes behind them.

These hold: a message sent stops every other conversation's cache update, one waiting and
one reading alike, the reading's request ended where it is; a re-roll's giving back is left
to finish; an update of another conversation waits while a reply is under way, and never
for its own; a thread opened stops the others' and is the one a model's load is finished
for; a thread whose reading stopped is read again when it is opened again, at once; a new
thread's system prompt is read ahead for its first message; and the log lines say counts
and seconds alone.
"""

from __future__ import annotations

import logging
import threading
import time

import pytest

import mc_llm_cache_update as cache_update
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_next_turn as next_turn
import mc_llm_sessions as sessions
from test_plus_conversation import (Model, chats, current, key_of, plus, send,  # noqa: F401
                                    store, thread)

SECRET = "zebra-umbrella"
"""Words of the conversation that no log line may carry."""


@pytest.fixture(autouse=True)
def _fresh():
    cache_update.reset()
    next_turn.reset()
    yield
    cache_update.reset()
    next_turn.reset()


def until(check, timeout=5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.01)
    return False


def registered(name: str, key=None, reading=False, holds=False) -> cache_update._Update:
    """An update of ``name`` in the register, as schedule would leave it."""
    update = cache_update._Update()
    update.name = name
    update.key = key
    update.reading = reading
    update.holds = holds
    with cache_update._guard:
        cache_update._pending[name] = update
    return update


class TestGivingWay:
    def test_every_other_conversations_update_stops_waiting_or_reading(self):
        waiting = registered("Ada/two")
        reading = registered("Ada/three", reading=True)
        own = registered("Ada/one", reading=True)

        stopped = cache_update.give_way("Ada/one")

        assert waiting.cancel.is_set() and reading.cancel.is_set()
        assert not own.cancel.is_set()
        assert sorted(was for _, was in stopped) == [False, True]
        assert reading.stopped == cache_update.SENT

    def test_a_reroll_giving_back_is_left_to_finish(self):
        giving = registered("Ada/two", holds=True)
        assert cache_update.give_way("Ada/one") == []
        assert not giving.cancel.is_set()

    def test_one_stopped_is_no_longer_pending(self):
        update = registered("Ada/two", reading=True)
        assert cache_update.pending("Ada/two")
        cache_update.give_way("Ada/one", cache_update.OPENED)
        assert not cache_update.pending("Ada/two")
        assert update.stopped == cache_update.OPENED

    def test_a_new_update_takes_a_stopped_ones_place(self, monkeypatch):
        old = registered("Ada/two", reading=True)
        cache_update.give_way("Ada/one")
        monkeypatch.setattr(cache_update, "_run", lambda *args: None)
        monkeypatch.setattr(service, "publish", lambda *args, **kwargs: None)
        key = type("Key", (), {})()
        monkeypatch.setattr(service, "conversation_name", lambda found: "Ada/two")

        assert cache_update.schedule(key, lambda: None) is True
        with cache_update._guard:
            assert cache_update._pending["Ada/two"] is not old
        assert old.replaced and old.again is None


class Streaming:
    """A client whose reading reports twice and stops when its cancel is set."""

    base_url, api_key = "http://127.0.0.1:1", "k"

    def __init__(self, stop_between=None):
        self.cancels = []
        self.stop_between = stop_between

    def stream_conversation(self, conversation, messages, max_tokens, seed, on_text,
                            cancel=None, **kwargs):
        self.cancels.append(cancel)
        heard = kwargs.get("on_progress")
        if heard is not None:
            heard({"total": 185707, "cache": 0, "processed": 84211, "time_ms": 100000})
        if self.stop_between is not None:
            self.stop_between()
        if cancel is not None and cancel.is_set():
            return ""
        if heard is not None:
            heard({"total": 185707, "cache": 0, "processed": 185707, "time_ms": 230000})
        return "x"


class Warm:
    def __init__(self, client):
        self.client = client

    def warm_client(self, needs_vision=False, **_):
        return self.client


ENDING = [{"role": "system", "content": "rules"},
          {"role": "user", "content": f"a word {SECRET}"},
          {"role": "assistant", "content": f"a reply {SECRET}"}]


def request_for(conversation="Ada/two"):
    return sessions.ChatRequest(messages=list(ENDING), max_tokens=1, seed=3,
                                conversation=conversation)


@pytest.fixture
def real_update(monkeypatch):
    """The update as written, llama-server and the runtime replaced, the card free."""
    import mc_broker

    monkeypatch.setattr(cache_update, "continues", lambda client, messages, *thinking: True)
    monkeypatch.setattr(sessions, "WAIT_POLL_SECONDS", 0.02)
    monkeypatch.setattr(cache_update, "POLL", 0.01)
    monkeypatch.setattr(sessions._Gpu, "_domain",
                        lambda self: mc_broker.UNKNOWN_CUDA_EXECUTION)
    monkeypatch.setattr(sessions._Gpu, "_blocked_by_the_image_job",
                        staticmethod(lambda domain: False))
    monkeypatch.setattr(sessions._Gpu, "_blocked_by_a_guest",
                        staticmethod(lambda domain, ours: ""))
    monkeypatch.setattr(ops, "replying", lambda besides="": False)

    def resolve(client):
        monkeypatch.setattr(sessions, "_runtime_for",
                            lambda role="": sessions._Resolved(Warm(client), None, None))
    return resolve


class TestAReadingStopped:
    def test_the_reading_is_given_its_stop(self, real_update):
        client = Streaming()
        real_update(client)
        update = cache_update._Update()
        update.name = "Ada/two"

        said = cache_update._update(request_for, update)

        assert client.cancels == [update.cancel.event]
        assert said.startswith("the cache update read the conversation again")

    def test_stopped_where_it_is_it_says_how_far_in_counts(self, real_update):
        update = registered("Ada/two")
        client = Streaming(stop_between=lambda: cache_update.give_way("Ada/one"))
        real_update(client)

        said = cache_update._update(request_for, update)

        assert said.startswith("the cache update stopped reading a conversation, because "
                               + cache_update.SENT)
        assert "after 84,211 of 185,707 tokens" in said
        assert SECRET not in said and "Ada" not in said

    def test_nothing_is_read_ahead_after_it(self, real_update, monkeypatch):
        update = registered("Ada/two")
        update.ahead = lambda: {"messages": [{"role": "user"}], "mark": "M"}
        read = []
        monkeypatch.setattr(next_turn, "read", lambda *args, **kwargs: read.append(1) or "x")
        real_update(Streaming(stop_between=lambda: cache_update.give_way("Ada/one")))

        cache_update._update(request_for, update)
        assert read == []


class TestARepliesGoFirst:
    def test_an_update_waits_while_another_conversation_replies(self, real_update,
                                                                monkeypatch, caplog):
        client = Streaming()
        real_update(client)
        replies = {"under way": True}
        asked = []
        monkeypatch.setattr(ops, "replying",
                            lambda besides="": asked.append(besides) or replies["under way"])
        update = cache_update._Update()
        update.name = "Ada/two"
        answer = {}
        with caplog.at_level(logging.INFO, logger="model_chain"):
            worker = threading.Thread(
                target=lambda: answer.setdefault("said", cache_update._update(request_for,
                                                                              update)))
            worker.start()
            assert until(lambda: len(asked) > 3)
            assert client.cancels == []
            replies["under way"] = False
            worker.join(5)
        assert answer["said"].startswith("the cache update read the conversation again")
        assert set(asked) == {"Ada/two"}
        said = [record.getMessage() for record in caplog.records
                if cache_update.BEHIND in record.getMessage()]
        assert len(said) == 1

    def test_stopped_while_it_waits_it_reads_nothing(self, real_update, monkeypatch):
        client = Streaming()
        real_update(client)
        monkeypatch.setattr(ops, "replying", lambda besides="": True)
        update = registered("Ada/two")
        answer = {}
        worker = threading.Thread(
            target=lambda: answer.setdefault("said", cache_update._update(request_for, update)))
        worker.start()
        time.sleep(0.05)
        cache_update.give_way("Ada/one")
        worker.join(5)
        assert answer["said"] == "" and client.cancels == []

    def test_a_reroll_giving_back_never_waits_for_a_reply(self, monkeypatch):
        monkeypatch.setattr(ops, "replying", lambda besides="": True)
        update = cache_update._Update()
        update.name, update.holds = "Ada/two", True
        assert cache_update._after_replies(update) is True

    def test_replying_names_the_other_conversations(self, plus, monkeypatch):
        operation = ops.Operation(operation_id="o-1", key=key_of(plus), action="send",
                                  target_index=0, target_kind="append", target_version=0,
                                  accepted_revision=0, accepted_fingerprint="",
                                  opening="", fresh_opening=False, page_id="p",
                                  voice_wanted=False, request=None)
        with ops._guard:
            ops._operations["o-1"] = operation
        try:
            name = service.conversation_name(key_of(plus))
            assert ops.replying(besides="Ada/elsewhere") is True
            assert ops.replying(besides=name) is False
            operation.phase = ops.COMPLETED
            assert ops.replying(besides="Ada/elsewhere") is False
        finally:
            with ops._guard:
                ops._operations.pop("o-1", None)


class TestAMessageSent:
    def test_it_stops_the_other_conversations_updates(self, plus, monkeypatch, caplog):
        Model(monkeypatch, reply="Hello.")
        other = registered("Ada/elsewhere", key=ops.Key(character="Ada", thread_id="elsewhere"),
                           reading=True)
        with ops._opened_guard:
            ops._opened_at[("Ada", "elsewhere")] = time.monotonic()
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, f"hi {SECRET}", "s-1")
        assert other.cancel.is_set() and other.stopped == cache_update.SENT
        with ops._opened_guard:
            assert ("Ada", "elsewhere") not in ops._opened_at
        lines = [record.getMessage().split("]: ", 1)[-1].split("Chain: ", 1)[-1]
                 for record in caplog.records if "gave way" in record.getMessage()]
        assert lines == ["a message was sent: the cache updates of other conversations gave "
                         "way -- 1 other conversation's reading stopped"]
        assert not any(SECRET in record.getMessage() for record in caplog.records)

    def test_its_own_conversations_update_is_left_alone(self, plus, monkeypatch):
        Model(monkeypatch, reply="Hello.")
        own = registered(service.conversation_name(key_of(plus)), key=key_of(plus))
        own.done.set()
        send(plus, "hi", "s-1")
        assert not own.cancel.is_set()


class TestAThreadOpened:
    def test_it_stops_the_others_and_is_the_one_on_screen(self, plus, monkeypatch, caplog):
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        monkeypatch.setattr(ops, "rewarm", lambda key, said="": True)
        other = registered("Ada/elsewhere", key=ops.Key(character="Ada", thread_id="elsewhere"))
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert ops.get_ready(key_of(plus))["started"] is True
        assert other.cancel.is_set() and other.stopped == cache_update.OPENED
        assert ops._still_on_screen(key_of(plus))
        assert any("a thread was opened: the cache updates of other conversations gave way "
                   "-- 1 waiting dropped" in record.getMessage() for record in caplog.records)

    def test_one_opened_while_the_model_loaded_stands_down(self, plus, monkeypatch, caplog):
        monkeypatch.setattr(cache_update, "warm", lambda: False)
        loading = threading.Event()
        monkeypatch.setattr(sessions, "preload",
                            lambda needs_vision=False, **_: loading.wait(5) or True)
        warmed = []
        monkeypatch.setattr(ops, "rewarm", lambda key, said="": warmed.append(key) or True)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert ops.get_ready(key_of(plus))["started"] is True
            with ops._opened_guard:
                ops._on_screen = ("Ada", "another")
            loading.set()
            assert until(lambda: any("another was opened since" in record.getMessage()
                                     for record in caplog.records))
        assert warmed == []
        # Opened again, it is read: the time it was opened is forgotten.
        with ops._opened_guard:
            assert ops._ready_id(key_of(plus)) not in ops._opened_at

    def test_a_thread_whose_reading_stopped_is_read_again_when_opened_again(self, plus,
                                                                         monkeypatch):
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        warmed = []
        monkeypatch.setattr(ops, "rewarm", lambda key, said="": warmed.append(key) or True)
        assert ops.get_ready(key_of(plus))["started"] is True
        assert until(lambda: warmed)
        registered(service.conversation_name(key_of(plus)), key=key_of(plus), reading=True)
        # Another thread opened: this one's reading stops ...
        ops._others_give_way(ops.Key(character="Ada", thread_id="another"), ops.OPENED_WORDS)
        # ... and opened again at once, it is read again.
        assert ops.get_ready(key_of(plus))["started"] is True
        assert until(lambda: len(warmed) == 2)


class TestANewThreadsFirstMessage:
    @pytest.fixture
    def empty(self, chats):
        import mc_plus

        found = chats.new("Ada")
        chats.save(found)
        mc_plus.set_state(key_of(found), on=True)
        return found

    def test_its_system_prompt_is_read_ahead(self, empty):
        found = ops._ahead_request(key_of(empty))
        assert found is not None and found["first"] is True
        assert found["mark"] == ops.NEXT_MARK
        assert found["messages"][0]["role"] == "system"

    def test_the_update_reads_it_alone(self, monkeypatch):
        read = []
        monkeypatch.setattr(cache_update, "_warm_client", lambda *args: object())
        monkeypatch.setattr(next_turn, "read",
                            lambda client, found, name, cancel, on_progress=None:
                            read.append(name) or "read ahead")
        update = cache_update._Update()
        update.name = "Ada/new"
        update.ahead = lambda: {"messages": [{"role": "system"}], "mark": "M", "first": True}

        assert cache_update._ahead_alone(update) == "read ahead"
        assert read == ["Ada/new"]
        assert update.lead == next_turn.FIRST_LINE
        text, _data, _heard = cache_update._told(update)
        assert text.startswith(cache_update.FIRST_WAITING)

    def test_without_an_ahead_nothing_is_read(self):
        update = cache_update._Update()
        update.name = "Ada/new"
        assert cache_update._ahead_alone(update) == ""


class TestAPauseIsNotACancel:
    """The second log: "LLM run cancelled — a conversation reply after 1.6s" where the
    reply only paused for the guide of the macro it chose."""

    def _said(self, caplog, cancel):
        events = iter([sessions.Event(sessions.CANCELLED, "Cancelled")])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            list(sessions._traced("a conversation reply", events, cancel))
        return [record.getMessage() for record in caplog.records if "LLM run" in record.getMessage()]

    def test_a_pause_says_paused_and_why(self, caplog):
        cancel = sessions.Cancellation()
        cancel.pause(ops.PAUSED_FOR_GUIDE)
        assert cancel.is_set()
        lines = self._said(caplog, cancel)
        assert any("LLM run paused — a conversation reply" in line
                   and ops.PAUSED_FOR_GUIDE in line for line in lines)
        assert not any("cancelled" in line for line in lines)

    def test_a_stop_still_says_cancelled(self, caplog):
        cancel = sessions.Cancellation()
        cancel.cancel()
        lines = self._said(caplog, cancel)
        assert any("LLM run cancelled — a conversation reply" in line for line in lines)

    def test_the_users_stop_after_a_pause_is_a_cancel(self):
        parent = sessions.Cancellation()
        link = ops._Linked(parent)
        link.token.pause(ops.PAUSED_FOR_NOTES)
        parent.cancel()
        assert until(lambda: link.token.paused == "")
        link.close()

    def test_both_pauses_say_so(self):
        source = open(ops.__file__, encoding="utf-8").read()
        assert "link.token.pause(PAUSED_FOR_GUIDE)" in source
        assert "link.token.pause(PAUSED_FOR_NOTES)" in source
        assert "link.token.cancel()" not in source
