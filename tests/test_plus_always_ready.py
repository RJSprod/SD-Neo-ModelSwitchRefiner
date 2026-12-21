"""Always ready (2026-12-19).

The user: "It should always be ready for me to hit the button ... I would be okay with that
going into some sort of queue"; then "we definitely need more statuses as well, because now
I often have to wait and it's not clear what is happening"; and "Please make sure you set logs
so we know if this is effective ... ensure no PII in logs. No prompts or names".

These hold: a reply is shown and done before its pictures are noted, the notes written after
it in the background and said on the quiet line by number; a message sent meanwhile waits in
line, says so, and is built again with the notes; Stop ends it while it waits; the next
message's start -- the notes in play it carries -- is built for the read-ahead
(``_ahead_request``) and read into llama-server's cache up to its words
(:mod:`mc_llm_next_turn`), and the reply that follows says whether its prompt found it; the
room's route gets an opened thread ready; and none of the log lines carries a word of the
conversation.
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
import mc_plus
import mc_plus_api
from mc_llm_conversation_ops import TERMINAL
from test_conversation_service import envelope
from test_plus_conversation import (NOTE_ASKED, Model, _text_of, chats, current,  # noqa: F401
                                    key_of, plus, png, send, store, thread)
import mc_llm_attachment_staging as staging

pytestmark = pytest.mark.pictures_as_shipped

SECRET = "zebra-umbrella"
"""Words of the conversation that no log line may carry."""


@pytest.fixture(autouse=True)
def _fresh():
    next_turn.reset()
    yield
    next_turn.reset()


class SlowNotes(Model):
    """The model, whose note question waits for the test's word."""

    def __init__(self, monkeypatch, **kwargs):
        super().__init__(monkeypatch, **kwargs)
        self.gate = threading.Event()
        self.noting = threading.Event()

    def conversation(self, request, cancel):
        last = request.messages[-1] if request.messages else {}
        if last.get("role") == "user" and _text_of(last).startswith(NOTE_ASKED):
            self.noting.set()
            self.gate.wait(10)
        yield from Model.conversation(self, request, cancel)


def submit(conversation, text, operation_id, attachment: bytes = b""):
    payload = {"text": text}
    if attachment:
        staged = staging.stage(attachment, "photo.png")
        assert staged.ready, staged.reason
        payload["attachment_token"] = staged.token
    outcome = service.submit(envelope("send", current(conversation), payload=payload,
                                      operation_id=operation_id))
    assert outcome["ok"], outcome
    return outcome


def until(check, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.02)
    return False


class TestTheReplyIsShownFirst:
    def test_it_is_done_before_its_pictures_are_noted(self, plus, monkeypatch):
        model = SlowNotes(monkeypatch)
        key = key_of(plus)
        submit(plus, "look at this", "s-1", attachment=png())
        try:
            assert model.noting.wait(10)
            assert until(lambda: ops.get("s-1") is not None
                         and ops.get("s-1").phase in TERMINAL)
            assert current(plus).messages[-1].role == "assistant"
            assert ops.getting_ready(key)
            shown = service.snapshot(plus.character, plus.identifier)["conversation"]
            assert shown["cache_update"] is True
            assert shown["cache_reading"] == {"line": "Noting @image.1 for later…"}
        finally:
            model.gate.set()
        assert ops.drain(10)
        assert not ops.getting_ready(key)
        assert len(model.notes) == 1
        shown = service.snapshot(plus.character, plus.identifier)["conversation"]
        assert shown["cache_update"] is False

    def test_the_log_says_how_long_it_took_and_nothing_of_the_conversation(self, plus,
                                                                         monkeypatch, caplog):
        Model(monkeypatch)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, f"look at this {SECRET}", "s-1", attachment=png())
        said = [record.getMessage() for record in caplog.records]
        after = [line for line in said if "after the reply was shown" in line]
        assert after and "notes written in" in after[-1]
        assert not any(SECRET in line for line in said)


class TestAMessageSentMeanwhile:
    def test_it_waits_in_line_saying_so_and_is_built_with_the_notes(self, plus, monkeypatch,
                                                                    caplog):
        model = SlowNotes(monkeypatch, reply=f"Noted {SECRET}.")
        submit(plus, "look at this", "s-1", attachment=png())
        try:
            assert model.noting.wait(10)
            assert until(lambda: ops.get("s-1").phase in TERMINAL)
            with caplog.at_level(logging.INFO, logger="model_chain"):
                submit(plus, "and now?", "s-2")
                assert until(lambda: ops.get("s-2") is not None
                             and "In line:" in (ops.get("s-2").status_text or ""))
                assert ops.get("s-2").status_text == \
                    "In line: Noting @image.1 for later… Your message goes next."
                waiting = len(model.requests)
        finally:
            model.gate.set()
        assert ops.drain(10)
        assert len(model.requests) == waiting + 1
        # The second message carries the note written while it waited.
        assert f"Noted {SECRET}." in model.last_user()
        assert ops.get("s-2").phase in TERMINAL
        lines = [record.getMessage() for record in caplog.records]
        assert any("waited" in line and "in line for the last reply's notes" in line
                   and "built again with them" in line for line in lines)
        assert not any(SECRET in line for line in lines)

    def test_stop_ends_it_while_it_waits(self, plus, monkeypatch):
        model = SlowNotes(monkeypatch)
        submit(plus, "look at this", "s-1", attachment=png())
        try:
            assert model.noting.wait(10)
            assert until(lambda: ops.get("s-1").phase in TERMINAL)
            submit(plus, "and now?", "s-2")
            assert until(lambda: "In line:" in (ops.get("s-2").status_text or ""))
            before = len(model.requests)
            ops.stop("s-2")
            assert until(lambda: ops.get("s-2").phase in TERMINAL)
            assert len(model.requests) == before
        finally:
            model.gate.set()
        assert ops.drain(10)


class TestTheNextMessagesStart:
    def test_it_carries_the_notes_in_play_before_its_words(self, plus, monkeypatch):
        Model(monkeypatch, reply=f"A red square {SECRET}.")
        send(plus, "look at this", "s-1", attachment=png())
        found = ops._ahead_request(key_of(plus))

        assert found is not None
        assert found["mark"] == ops.NEXT_MARK
        last = _text_of(found["messages"][-1])
        assert last.rstrip().endswith(ops.NEXT_MARK)
        assert f"A red square {SECRET}." in last[:last.index(ops.NEXT_MARK)]

    def test_nothing_when_no_notes_go_with_it(self, plus, monkeypatch):
        Model(monkeypatch)
        send(plus, "hello again", "s-1")
        assert ops._ahead_request(key_of(plus)) is None

    def test_nothing_for_a_plain_thread(self, thread, monkeypatch):
        Model(monkeypatch)
        send(thread, "look at this", "s-1", attachment=png())
        assert ops._ahead_request(key_of(thread)) is None

    def test_rewarm_gives_the_cache_update_the_read_ahead(self, plus, monkeypatch):
        asked = {}
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        monkeypatch.setattr(cache_update, "schedule",
                            lambda key, build, **kwargs: asked.update(kwargs) or True)
        assert ops.rewarm(key_of(plus))
        assert callable(asked.get("ahead"))

    def test_a_plain_thread_is_read_as_before(self, thread, monkeypatch):
        asked = {}
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        monkeypatch.setattr(cache_update, "schedule",
                            lambda key, build, **kwargs: asked.update(kwargs) or True)
        assert ops.rewarm(key_of(thread))
        assert "ahead" not in asked


class Server:
    def __init__(self, slot=2):
        self.slot = slot
        self.noted = []

    def clean_slot(self, conversation):
        return (self.slot, 7)

    def note(self, conversation, slot, how="kept"):
        self.noted.append((conversation, slot, how))


class Client:
    base_url, api_key = "http://127.0.0.1:1", "k"

    def __init__(self, server=None):
        self.saved_caches = server


RENDERED = "<s>system\nrules\n<s>user\nnotes of @image.1\n" + ops.NEXT_MARK + "<e>\n"


def tokens_of(text: str) -> list:
    return [ord(letter) for letter in text]


class TestTheReadAhead:
    @pytest.fixture
    def llama(self, monkeypatch):
        sent = {}
        monkeypatch.setattr(cache_update, "_render", lambda client, messages, *thinking: RENDERED)
        monkeypatch.setattr(next_turn, "_tokens", lambda client, text: tokens_of(text))

        def stream(client, body, finished, cancel, on_progress):
            sent.update(body)
            if on_progress is not None:
                on_progress({"total": len(body["prompt"]), "cache": 20,
                             "processed": len(body["prompt"]), "time_ms": 400})
            finished.update({"id_slot": body.get("id_slot"), "stop": True,
                             "timings": {"prompt_n": len(body["prompt"]) - 20,
                                         "prompt_ms": 400.0}})
            return False

        monkeypatch.setattr(next_turn, "_stream", stream)
        return sent

    def test_it_reads_up_to_the_words_into_the_conversations_slot(self, llama):
        server = Server(slot=2)
        heard = []
        said = next_turn.read(Client(server), {"messages": [{"role": "user", "content": "x"}],
                                                "mark": ops.NEXT_MARK},
                              "Ada/one", on_progress=heard.append)

        cut = RENDERED[:RENDERED.index(ops.NEXT_MARK)]
        assert llama["prompt"] == tokens_of(cut)
        assert llama["n_predict"] == 1 and llama["cache_prompt"] is True
        assert llama["id_slot"] == 2
        assert server.noted == [("Ada/one", 2, "kept")]
        assert heard
        assert said.startswith(f"read ahead the next message's start -- {len(cut):,} tokens")
        assert "notes of" not in said and "@image" not in said
        assert next_turn.ready("Ada/one")

    def test_without_its_place_in_the_rendering_nothing_is_read(self, llama, monkeypatch):
        monkeypatch.setattr(cache_update, "_render", lambda client, messages, *thinking: "no mark")
        said = next_turn.read(Client(Server()), {"messages": [{"role": "user"}],
                                                  "mark": ops.NEXT_MARK}, "Ada/one")
        assert "not read ahead" in said
        assert llama == {}
        assert not next_turn.ready("Ada/one")

    def test_the_reply_that_follows_says_whether_it_found_it(self, llama):
        next_turn.read(Client(Server()), {"messages": [{"role": "user"}],
                                          "mark": ops.NEXT_MARK}, "Ada/one")
        tokens = len(RENDERED[:RENDERED.index(ops.NEXT_MARK)])
        next_turn.taken("Ada/one")
        assert not next_turn.ready("Ada/one")
        assert next_turn.verdict("Ada/one", tokens + 3).startswith(
            f"; the read-ahead's {tokens:,} were ready")
        assert next_turn.verdict("Ada/one", tokens) == ""

    def test_a_prompt_that_parted_earlier_says_where(self, llama):
        next_turn.read(Client(Server()), {"messages": [{"role": "user"}],
                                          "mark": ops.NEXT_MARK}, "Ada/one")
        assert "parted from them at token 12" in next_turn.verdict("Ada/one", 12)

    def test_the_replys_line_carries_it(self, llama, caplog):
        next_turn.read(Client(Server()), {"messages": [{"role": "user"}],
                                          "mark": ops.NEXT_MARK}, "Ada/one")
        tokens = len(RENDERED[:RENDERED.index(ops.NEXT_MARK)])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            sessions._say_cached({"total": tokens + 40, "cache": tokens, "processed": tokens + 40,
                                  "ms": 300}, conversation="Ada/one")
        line = caplog.records[-1].getMessage()
        assert "the read-ahead's" in line and "were ready" in line


class TestTheCacheUpdateReadsAhead:
    def test_after_the_conversation_on_the_same_turn(self, monkeypatch):
        update = cache_update._Update()
        update.ahead = lambda: {"messages": [{"role": "user"}], "mark": "M"}
        read = []
        monkeypatch.setattr(next_turn, "read",
                            lambda client, found, name, cancel, on_progress=None:
                            read.append((found, name)) or "read ahead")
        request = sessions.ChatRequest(messages=[{"role": "user", "content": "x"}],
                                       conversation="Ada/one")
        said = cache_update._read_ahead(update, object(), request)

        assert said == "read ahead"
        assert read == [({"messages": [{"role": "user"}], "mark": "M"}, "Ada/one")]
        assert update.lead == next_turn.LINE

    def test_a_message_waiting_for_it_says_what_it_is(self):
        update = cache_update._Update()
        update.lead = next_turn.LINE
        text, _data, _heard = cache_update._told(update)
        assert text.startswith(cache_update.AHEAD_WAITING)

    def test_nothing_without_an_ahead(self):
        update = cache_update._Update()
        request = sessions.ChatRequest(messages=[], conversation="Ada/one")
        assert cache_update._read_ahead(update, object(), request) == ""


class TestTheRoomGetsAThreadReady:
    def test_the_route_asks_the_conversation_to_get_ready(self, plus, monkeypatch):
        asked = []
        monkeypatch.setattr(ops, "get_ready",
                            lambda key: asked.append(key) or {"started": True, "why": ""})
        status, body = mc_plus_api.ready({"character": plus.character,
                                          "thread": plus.identifier})
        assert status == 200 and body["started"] is True
        assert asked == [key_of(plus)]

    def test_which_conversation_is_asked(self):
        status, body = mc_plus_api.ready({})
        assert status == 400 and not body["ok"]

    def test_a_plain_thread_is_not_got_ready(self, thread):
        assert ops.get_ready(key_of(thread)) == {"started": False,
                                                 "why": "not a Conversation+ thread"}

    def test_it_loads_the_model_and_reads_the_thread_ahead(self, plus, monkeypatch, caplog):
        loaded, warmed = [], []
        monkeypatch.setattr(cache_update, "warm", lambda: False)
        monkeypatch.setattr(sessions, "preload", lambda needs_vision=False, **_: loaded.append(1) or True)
        monkeypatch.setattr(ops, "rewarm", lambda key, said="": warmed.append(said) or True)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert ops.get_ready(key_of(plus))["started"] is True
            assert until(lambda: warmed)
            assert until(lambda: any("a thread was opened" in record.getMessage()
                                     for record in caplog.records))
        assert loaded == [1]
        assert warmed == [ops.OPENING_TEXT]
        # Not again within its time.
        assert ops.get_ready(key_of(plus)) == {"started": False, "why": "recent"}

    def test_the_room_asks_when_a_thread_shows(self):
        from pathlib import Path

        source = (Path(__file__).resolve().parent.parent / "javascript"
                  / "forge_assistant_plus.js").read_text(encoding="utf-8")
        assert 'api("/ready", {json: {character, thread}})' in source
        assert "this.getReady(view);" in source


class TestReady:
    def test_the_snapshot_says_ready_once_read_ahead_and_not_after_a_message(self, plus):
        name = service.conversation_name(key_of(plus))
        with next_turn._guard:
            next_turn._ready[name] = [100, time.monotonic(), False]
        shown = service.snapshot(plus.character, plus.identifier)["conversation"]
        assert shown["ready_ahead"] is True
        next_turn.taken(name)
        shown = service.snapshot(plus.character, plus.identifier)["conversation"]
        assert shown["ready_ahead"] is False

    def test_every_view_says_it(self):
        from pathlib import Path

        folder = Path(__file__).resolve().parent.parent / "javascript"
        store = (folder / "forge_assistant_store.js").read_text(encoding="utf-8")
        panel = (folder / "forge_assistant.js").read_text(encoding="utf-8")
        studio = (folder / "forge_assistant_studio.js").read_text(encoding="utf-8")
        assert "readyAhead: this.readyAhead()," in store
        assert 'const READY_AHEAD = "Ready: your next message starts at once.";' in panel
        assert next_turn.READY_LINE == "Ready: your next message starts at once."
        assert "view.readyAhead ? READY_AHEAD" in panel
        assert "view.readyAhead ? (NS.READY_AHEAD" in studio
