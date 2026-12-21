"""Qwen4's Thinking mode: what a thread that thinks asks for, hears and keeps.

The user's word (2026-12-05): "add it specificcally for qwen 4. there should be
a new 'thinking mode'", Off, Low, High and Extra high, kept per thread, and
"keep off as default". Read against Qwen4's own chat template and llama.cpp
b13007's server:

* a thinking request names its effort in the template's own words, turns the
  template's thinking on (``enable_thinking`` true, never beside the off pair:
  the template raises on that), and names its length -- the server starts with
  ``--reasoning-budget 0``, which ends a thinking at once;
* the thinking streams as ``delta.reasoning_content``, apart from the answer:
  it is shown folded, never part of the reply's text and never spoken;
* it is kept with the reply and sent back as the past reply's
  ``reasoning_content`` while the thread keeps earlier thinking, so the next
  prompt renders as llama-server's cache holds it;
* the effort is written on the prompt's first line, so every rendering that
  stands for a reply -- the token counter, the cache update, the look-ahead,
  compaction -- carries the thread's own fields.
"""

from __future__ import annotations

import json
import types

import pytest

import mc_gguf
import mc_llm_cache_update as cache_update
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_generation as generation
import mc_llm_sessions as sessions
import mc_llm_thinking as thinking
from test_conversation_ops import _Turn, chats, run, store, thread  # noqa: F401 (fixtures)
from test_llm_generation_defaults import Configuration, a_gguf
from test_llm_slot_cache import a_server, folder, server, wait_for  # noqa: F401 (fixtures)

HIGH = {"reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        "reasoning_budget_tokens": 262144}

QUESTION = [{"role": "user", "content": "Why?"}]


def lines_of(thoughts=(), pieces=()):
    """A streamed reply as llama-server writes it: the thinking, then the answer."""
    found = []
    for thought in thoughts:
        found += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {
            "reasoning_content": thought}, "finish_reason": None}]}), ""]
    for piece in pieces:
        found += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {
            "content": piece}, "finish_reason": None}]}), ""]
    found += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {},
                                                  "finish_reason": "stop"}]}),
              "", "data: [DONE]"]
    return found


@pytest.fixture
def qwen(tmp_path, monkeypatch):
    """LLM Studio running Qwen4, with room for a thinking reply."""
    mc_gguf.forget()
    model = a_gguf(tmp_path / "models" / "Qwen4-27B-Q4_K_M.gguf", "qwen4exp", "Qwen4 27B")
    monkeypatch.setattr(generation, "_configuration", lambda: Configuration(model=model))
    monkeypatch.setattr(ops, "_context_size", lambda: 65536)
    yield model
    mc_gguf.forget()


# --------------------------------------------------------------------------- #
# The fields of a thinking request
# --------------------------------------------------------------------------- #


class TestTheFieldsOfAThinkingRequest:
    def test_each_level_in_the_templates_own_words(self):
        for level in ("low", "high", "xhigh"):
            assert thinking.architecture_fields("qwen4exp", level, 32768) == {
                "reasoning_effort": level,
                "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
                "reasoning_budget_tokens": 32768}, level

    def test_off_and_every_other_model_add_nothing(self):
        """The client's own off fields stand: a reply is made as it always was."""
        assert thinking.architecture_fields("qwen4exp", "off") == {}
        assert thinking.architecture_fields("gemma4", "high") == {}
        assert thinking.architecture_fields("", "high") == {}
        assert thinking.architecture_fields("qwen4exp", "maximum") == {}

    def test_a_thinking_request_always_names_its_length(self):
        """-1 would be the server's ``--reasoning-budget``, which the launcher
        sets to 0: the thinking ended before it began."""
        def length(value):
            return thinking.architecture_fields("qwen4exp", "low", value)[
                "reasoning_budget_tokens"]

        assert length(None) == length("many") == thinking.DEFAULT_LENGTH == 262144
        assert length(0) == length(-1) == 1
        assert length(4096.0) == 4096

    def test_keeping_earlier_thinking_is_the_templates_preserve_thinking(self):
        found = thinking.architecture_fields("qwen4exp", "high", 4096, keep=False)

        assert found["chat_template_kwargs"] == {"enable_thinking": True,
                                                 "preserve_thinking": False}

    def test_a_level_is_read_whatever_its_case_and_anything_else_is_off(self):
        assert thinking.level_of(" High ") == "high" and thinking.level_of("XHIGH") == "xhigh"
        assert thinking.level_of("none") == thinking.level_of(None) == "off"
        assert thinking.thinks("low") and not thinking.thinks("off")
        assert not thinking.thinks("maximum")

    def test_the_levels_and_their_names(self):
        assert thinking.LEVELS == ("off", "low", "high", "xhigh")
        assert thinking.DEFAULT_LEVEL == "off", "keep off as default"
        assert thinking.LEVEL_NAMES == {"off": "Off", "low": "Low", "high": "High",
                                        "xhigh": "Extra high"}

    def test_a_model_file_thinks_by_its_architecture(self, tmp_path):
        mine = a_gguf(tmp_path / "my-finetune.gguf", "qwen4exp", "Something I trained")
        gemma = a_gguf(tmp_path / "gemma.gguf", "gemma4")

        assert thinking.supports(mine) and not thinking.supports(gemma)
        assert thinking.thread_fields(mine, "high", 4096)["reasoning_effort"] == "high"
        assert thinking.thread_fields(gemma, "high") == {}
        assert thinking.thread_fields(mine, "off") == {}

    def test_a_rendering_lays_the_threads_fields_over_the_clients_whole(self, tmp_path):
        """Qwen4's template raises on ``enable_thinking: false`` beside any
        effort but off, so a thinking rendering never keeps the client's off
        pair; and a rendering never asks for the echo."""
        model = a_gguf(tmp_path / "q.gguf", "qwen4exp")
        client = types.SimpleNamespace(request_fields=thinking.request_fields(model))

        found = thinking.fields_of(client, HIGH)

        assert found == HIGH
        assert thinking.fields_of(client, {}) == thinking.fields_of(client) == \
            thinking.template_fields(model)
        assert "echo" not in thinking.fields_of(client, dict(HIGH, echo=True))


# --------------------------------------------------------------------------- #
# The thinking kept with a reply
# --------------------------------------------------------------------------- #


def a_conversation(*replies):
    from prompt_master.chat.history import ASSISTANT, USER, Conversation

    found = Conversation(character="Ada", identifier="t1")
    for reply in replies:
        found.append(USER, "Why?")
        found.append(ASSISTANT, reply)
    return found


class TestTheThinkingKeptWithAReply:
    def test_it_is_kept_by_the_answer_it_came_before(self):
        conversation = a_conversation("Because.")

        thinking.keep(conversation, "Because.", "  I should explain.  ")

        assert thinking.reasoning_for(conversation, "Because.") == "I should explain."
        assert thinking.reasoning_for(conversation, " Because. ") == "I should explain."
        assert thinking.reasoning_for(conversation, "Other.") == ""
        assert list(conversation.extra) == [thinking.REASONING_KEY]

    def test_what_no_reply_has_any_more_is_dropped_with_the_next_write(self):
        conversation = a_conversation("First.", "Second.")
        thinking.keep(conversation, "First.", "one")
        thinking.keep(conversation, "Second.", "two")

        conversation.delete(1)
        thinking.keep(conversation, "Third.", "three")

        assert thinking.kept(conversation) == {thinking.digest("Second."): "two"}

    def test_a_reply_without_thinking_keeps_nothing(self):
        conversation = a_conversation("Because.")

        thinking.keep(conversation, "Because.", "   ")

        assert thinking.kept(conversation) == {}
        assert thinking.REASONING_KEY not in conversation.extra

    def test_it_is_sent_back_beside_the_reply_it_came_before(self):
        conversation = a_conversation("First.", "Second.")
        thinking.keep(conversation, "Second.", "two")
        wire = [{"role": "system", "content": "You are Ada."},
                {"role": "user", "content": "Why?"},
                {"role": "assistant", "content": "First."},
                {"role": "user", "content": "Why?"},
                {"role": "assistant", "content": "Second."}]

        sent = thinking.with_reasoning(wire, conversation)

        assert sent[-1] == {"role": "assistant", "content": "Second.",
                            "reasoning_content": "two"}
        assert sent[:-1] == wire[:-1] and "reasoning_content" not in wire[-1]
        assert thinking.with_reasoning(wire, thinking.kept(conversation)) == sent
        assert thinking.with_reasoning(wire, {}) == wire

    def test_it_survives_the_conversations_file(self, chats):
        conversation = chats.new("Ada")
        conversation.append("user", "Why?")
        conversation.append("assistant", "Because.")
        thinking.keep(conversation, "Because.", "I should explain.")
        chats.save(conversation)

        loaded = chats.load("Ada", conversation.identifier)

        assert thinking.reasoning_for(loaded, "Because.") == "I should explain."


# --------------------------------------------------------------------------- #
# The vendored client
# --------------------------------------------------------------------------- #


def streamed_through(monkeypatch, lines):
    from prompt_master.inference import llama_client

    sent = {}

    class Response:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            return iter(lines)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Http:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url, json=None):
            sent.update(json)
            return Response()

    monkeypatch.setattr(llama_client.httpx, "Client", Http)
    return sent


class TestTheVendoredClient:
    def test_the_thinking_and_the_answer_are_read_apart(self):
        from prompt_master.inference.llama_client import assistant_parts

        found = list(assistant_parts(lines_of(("Hmm,", " yes."), ("Yes", "."))))

        assert found == [("reasoning", "Hmm,"), ("reasoning", " yes."), ("content", "Yes"),
                         ("content", "."), ]

    def test_what_is_no_piece_is_passed_over_and_done_ends_the_stream(self):
        from prompt_master.inference.llama_client import assistant_parts

        lines = [": ping", "", "event: message", "data: not json", 'data: {"choices": []}',
                 'data: {"choices": [{"delta": {"reasoning_content": ""}}]}',
                 'data: {"choices": [{"delta": {"reasoning_content": "a"}}]}',
                 "data: [DONE]",
                 'data: {"choices": [{"delta": {"content": "after"}}]}']

        assert list(assistant_parts(lines)) == [("reasoning", "a")]

    def test_a_thinking_request_lays_its_fields_last_and_hears_its_thinking_apart(
            self, monkeypatch, tmp_path):
        from prompt_master.inference.llama_client import LlamaClient

        model = a_gguf(tmp_path / "q.gguf", "qwen4exp")
        client = LlamaClient("http://127.0.0.1:1", "k", None, thinking.request_fields(model))
        sent = streamed_through(monkeypatch, lines_of(("Hmm,", " yes."), ("Yes", ".")))
        heard, thought = [], []

        text = client.stream_chat(QUESTION, 8, 1, heard.append, fields=HIGH,
                                  on_reasoning=thought.append)

        assert text == "Yes." and heard == ["Yes", "."] and thought == ["Hmm,", " yes."]
        assert sent["reasoning_effort"] == "high"
        assert sent["chat_template_kwargs"] == HIGH["chat_template_kwargs"]
        assert sent["reasoning_budget_tokens"] == 262144
        assert sent["echo"] is True, "the client's own fields stay under them"

    def test_without_asking_for_the_thinking_the_stream_is_read_as_upstream_reads_it(
            self, monkeypatch):
        from prompt_master.inference.llama_client import LlamaClient

        sent = streamed_through(monkeypatch, lines_of(("Hmm,",), ("Yes", ".")))
        heard = []

        text = LlamaClient("http://127.0.0.1:1", "k").stream_chat(QUESTION, 8, 1, heard.append)

        assert text == "Yes." and heard == ["Yes", "."]
        assert sent["reasoning_effort"] == "none" and "reasoning_budget_tokens" not in sent

    def test_the_exception_is_recorded_where_the_vendored_package_is(self):
        """A re-copy of the package has to carry each change forward."""
        from pathlib import Path

        record = (Path(__file__).resolve().parent.parent / "prompt_master"
                  / "VENDORED_FROM.txt").read_text(encoding="utf-8")
        flat = " ".join(record.split())

        assert "stream_chat's fields" in flat and "on_reasoning" in flat
        assert "assistant_parts" in flat


# --------------------------------------------------------------------------- #
# The client that saves a conversation's cache
# --------------------------------------------------------------------------- #


def thinking_first(fake, thoughts=("Let me", " see.")):
    """The fake llama-server, thinking before every answer."""
    answer = fake.chat

    def chat(body):
        return lines_of(thoughts)[:-1] + answer(body)

    fake.chat = chat
    return fake


class TestTheSavingClient:
    def made(self, folder, model):
        import mc_llm_slot_cache as cache

        return cache.client("http://127.0.0.1:58915", "k", None, a_server(folder),
                            thinking.request_fields(model))

    def test_its_body_lays_the_threads_fields_last(self, folder, tmp_path):
        made = self.made(folder, a_gguf(tmp_path / "q.gguf", "qwen4exp"))

        body = made.request_body(QUESTION, 8, 1, 0.8, 0.9, fields=HIGH)
        plain = made.request_body(QUESTION, 8, 1, 0.8, 0.9)

        assert {key: body[key] for key in HIGH} == HIGH and body["echo"] is True
        assert plain["reasoning_effort"] == "off" and "reasoning_budget_tokens" not in plain

    def test_a_saved_conversation_hears_its_thinking_apart(self, server, folder, tmp_path):
        thinking_first(server)
        made = self.made(folder, a_gguf(tmp_path / "q.gguf", "qwen4exp"))
        heard, thought = [], []

        text = made.stream_conversation("Ada/thread-1", QUESTION, 512, 7, heard.append,
                                        fields=HIGH, on_reasoning=thought.append)

        assert text == "Hello there" and heard == ["Hello", " there"]
        assert thought == ["Let me", " see."]
        assert server.chats()[-1]["reasoning_effort"] == "high"
        assert wait_for(lambda: server.saved), "the slot is still saved"

    def test_without_asking_for_it_the_thinking_is_passed_over(self, server, folder,
                                                                 tmp_path):
        thinking_first(server)
        made = self.made(folder, a_gguf(tmp_path / "q.gguf", "qwen4exp"))
        heard = []

        text = made.stream_conversation("Ada/thread-1", QUESTION, 512, 7, heard.append)

        assert text == "Hello there" and heard == ["Hello", " there"]

    def test_without_a_conversation_the_fields_and_the_thinking_still_go(self, server,
                                                                         folder, tmp_path):
        thinking_first(server)
        made = self.made(folder, a_gguf(tmp_path / "q.gguf", "qwen4exp"))
        thought = []

        text = made.stream_conversation("", QUESTION, 512, 7, lambda _text: None,
                                        fields=HIGH, on_reasoning=thought.append)

        assert text == "Hello there" and thought == ["Let me", " see."]
        assert server.chats()[-1]["reasoning_budget_tokens"] == 262144


# --------------------------------------------------------------------------- #
# The reply's stream
# --------------------------------------------------------------------------- #


class Thinker:
    """A server that thinks before it answers: how it was called, each time."""

    def __init__(self, thoughts=("Let me", " see."), pieces=("Yes", ".")):
        self.thoughts, self.pieces = thoughts, pieces
        self.calls = []

    def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, **kwargs):
        self.calls.append(dict(kwargs))
        heard = kwargs.get("on_reasoning")
        for thought in self.thoughts:
            if heard is not None:
                heard(thought)
        for piece in self.pieces:
            on_text(piece)
        return "".join(self.pieces)


class SavingThinker(Thinker):
    def stream_conversation(self, conversation, messages, max_tokens, seed, on_text,
                            cancel=None, **kwargs):
        return self.stream_chat(messages, max_tokens, seed, on_text, cancel, **kwargs)


@pytest.fixture
def serving(monkeypatch):
    """The real reply runtime, with its card always free and ``client`` its server."""
    def acquire(self):
        return True
        yield  # pragma: no cover

    monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
    monkeypatch.setattr(sessions, "_preparing", lambda role="": "Preparing…")
    monkeypatch.setattr(sessions, "_placement_notes", lambda role="": [])

    def serve(client):
        monkeypatch.setattr(sessions, "_client", lambda *args, **kwargs: client)
        return client

    return serve


def events_of(request):
    return list(sessions._conversation(request, sessions.Cancellation()))


class TestTheReplysStream:
    def test_a_reply_that_thinks_streams_its_thinking_apart_from_its_answer(self, serving):
        client = serving(Thinker())

        events = events_of(sessions.ChatRequest(messages=QUESTION, thinking=dict(HIGH)))

        kinds = [(event.kind, event.text) for event in events
                 if event.kind in (sessions.THINKING, sessions.CHUNK, sessions.DONE)]
        assert kinds == [(sessions.THINKING, "Let me"), (sessions.THINKING, " see."),
                         (sessions.CHUNK, "Yes"), (sessions.CHUNK, "."),
                         (sessions.DONE, "Yes.")]
        assert client.calls[0]["fields"] == HIGH and callable(client.calls[0]["on_reasoning"])

    def test_a_reply_without_thinking_calls_the_client_as_it_always_did(self, serving):
        client = serving(Thinker())

        events = events_of(sessions.ChatRequest(messages=QUESTION))

        assert "fields" not in client.calls[0] and "on_reasoning" not in client.calls[0]
        assert not [event for event in events if event.kind == sessions.THINKING]
        assert events[-1].kind == sessions.DONE and events[-1].text == "Yes."

    def test_fields_that_do_not_think_hear_no_thinking(self, serving):
        client = serving(Thinker())

        events_of(sessions.ChatRequest(messages=QUESTION,
                                       thinking={"reasoning_effort": "off"}))

        assert client.calls[0]["fields"] == {"reasoning_effort": "off"}
        assert "on_reasoning" not in client.calls[0]

    def test_a_requests_own_fields_go_after_its_thinkings(self, serving):
        # Conversation+'s check asks for its answer in a schema (mc_plus.check_format).
        schema = {"response_format": {"type": "json_schema", "json_schema": {"schema": {}}}}
        client = serving(Thinker())
        events_of(sessions.ChatRequest(messages=QUESTION, fields=dict(schema)))
        assert client.calls[0]["fields"] == schema and "on_reasoning" not in client.calls[0]
        saving = serving(SavingThinker())
        events_of(sessions.ChatRequest(messages=QUESTION, conversation="Ada/one",
                                       prefilled=True, thinking={"reasoning_effort": "off",
                                                                 "response_format": "lost"},
                                       fields=dict(schema)))
        assert saving.calls[0]["fields"] == dict({"reasoning_effort": "off"}, **schema)
        assert saving.calls[0]["save"] is False

    def test_a_saved_conversation_is_asked_the_same_way(self, serving):
        client = serving(SavingThinker())

        events = events_of(sessions.ChatRequest(messages=QUESTION, conversation="Ada/one",
                                                thinking=dict(HIGH)))

        assert client.calls[0]["fields"] == HIGH and callable(client.calls[0]["on_reasoning"])
        assert [event.text for event in events if event.kind == sessions.THINKING] == \
            ["Let me", " see."]


# --------------------------------------------------------------------------- #
# A thread that thinks
# --------------------------------------------------------------------------- #


class Model:
    """The language model, thinking before it answers: every request it was
    asked, and what a page could read of the reply between the two."""

    def __init__(self, monkeypatch, thoughts=("I should", " answer."), answer="Yes."):
        self.asked, self.seen = [], []
        self.thoughts, self.answer = thoughts, answer
        monkeypatch.setattr(sessions, "conversation", self.reply)

    def reply(self, request, cancel):
        self.asked.append(request)
        for thought in self.thoughts:
            yield sessions.Event(sessions.THINKING, thought)
        self.seen.extend(ops.running())
        yield sessions.Event(sessions.CHUNK, self.answer)
        yield sessions.Event(sessions.DONE, self.answer)


def replies_in(request):
    return [message for message in request.messages if message.get("role") == "assistant"]


class TestAThreadThatThinks:
    def test_it_asks_for_its_thinking_with_the_cards_values(self, qwen, thread,
                                                             monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        model = Model(monkeypatch)

        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        request = model.asked[-1]
        assert request.thinking == HIGH
        assert (request.temperature, request.top_p) == (1.0, 0.95)
        assert request.sampling == {"top_k": 20, "min_p": 0.0}

    def test_without_thinking_it_asks_for_none_with_the_other_set(self, qwen, thread,
                                                                   monkeypatch):
        model = Model(monkeypatch, thoughts=())

        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        request = model.asked[-1]
        assert request.thinking == {}
        assert (request.temperature, request.top_p) == (0.7, 0.8)
        assert request.sampling == {"top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}

    def test_its_budget_is_the_answer_and_the_thinking_never_past_the_context(
            self, qwen, thread, monkeypatch):
        for key, value in (("thinking", "low"), ("reply_tokens", 1024),
                           ("thinking_length", 4096)):
            generation.choose_value("Ada", thread.identifier, key, value)
        model = Model(monkeypatch)

        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")
        assert model.asked[-1].max_tokens == 1024 + 4096

        monkeypatch.setattr(ops, "_context_size", lambda: 3000)
        run("send", thread, payload={"text": "And?"}, operation_id="s-2")
        assert model.asked[-1].max_tokens == 3000

    def test_its_thinking_is_kept_with_the_reply_and_never_in_its_text(self, qwen, chats,
                                                                       thread, monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        Model(monkeypatch)

        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        saved = chats.load("Ada", thread.identifier)
        assert saved.messages[-1].text == "Yes."
        assert thinking.reasoning_for(saved, "Yes.") == "I should answer."
        assert not any("I should" in message.text for message in saved.messages)

    def test_the_next_reply_sends_it_back_while_the_thread_keeps_earlier_thinking(
            self, qwen, thread, monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        model = Model(monkeypatch)
        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        run("send", thread, payload={"text": "And?"}, operation_id="s-2")

        sent = replies_in(model.asked[-1])
        assert {"role": "assistant", "content": "Yes.",
                "reasoning_content": "I should answer."} in sent
        assert [message for message in sent if "reasoning_content" in message] == \
            [{"role": "assistant", "content": "Yes.", "reasoning_content": "I should answer."}]

    def test_a_thread_that_does_not_keep_it_sends_none_back(self, qwen, thread, monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        model = Model(monkeypatch)
        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")
        generation.choose_value("Ada", thread.identifier, "keep_thinking", False)

        run("send", thread, payload={"text": "And?"}, operation_id="s-2")

        request = model.asked[-1]
        assert not [message for message in replies_in(request) if "reasoning_content" in message]
        assert request.thinking["chat_template_kwargs"]["preserve_thinking"] is False

    def test_a_thread_that_stopped_thinking_sends_neither_thinking_nor_its_past(
            self, qwen, thread, monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        model = Model(monkeypatch)
        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")
        generation.choose_value("Ada", thread.identifier, "thinking", "off")

        run("send", thread, payload={"text": "And?"}, operation_id="s-2")

        request = model.asked[-1]
        assert request.thinking == {}
        assert not [message for message in replies_in(request) if "reasoning_content" in message]

    def test_the_page_sees_the_thinking_as_it_comes(self, qwen, thread, monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        model = Model(monkeypatch)

        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        seen = model.seen[0]
        assert seen["generated_thinking"] == "I should answer."
        assert seen["generated_text"] == "" and seen["status"] == ops.THINKING_TEXT

    def test_only_the_answer_is_spoken(self, qwen, thread, monkeypatch):
        import mc_voice_ui

        turn = _Turn()
        monkeypatch.setattr(mc_voice_ui, "begin_speech", lambda **kwargs: turn)
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        Model(monkeypatch)

        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        assert turn.text == ["Yes."]

    def test_the_panel_reads_each_replys_thinking_beside_it(self, qwen, thread,
                                                             monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        Model(monkeypatch)
        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        found = service.snapshot("Ada", thread.identifier)

        views = [view for view in found["messages"] if view["role"] == "assistant"]
        assert views[-1]["text"] == "Yes." and views[-1]["thinking"] == "I should answer."
        assert all(view["thinking"] == "" for view in views[:-1])
        assert all("thinking" not in view for view in found["messages"]
                   if view["role"] == "user")


# --------------------------------------------------------------------------- #
# Every rendering that stands for a reply
# --------------------------------------------------------------------------- #


def a_key(conversation):
    return store_module.Key(character="Ada", thread_id=conversation.identifier)


class TestEveryRenderingStandsForTheReply:
    def test_the_counter_renders_in_the_threads_words(self, monkeypatch, tmp_path):
        import mc_llm_tokens

        model = a_gguf(tmp_path / "q.gguf", "qwen4exp")
        client = types.SimpleNamespace(request_fields=thinking.request_fields(model),
                                       base_url="http://127.0.0.1:1", api_key="k")
        counter = mc_llm_tokens.Counter(client)
        counter.thinking = dict(HIGH)
        posted = []
        monkeypatch.setattr(counter, "_post",
                            lambda route, body: posted.append((route, body)) or {"prompt": "p"})
        monkeypatch.setattr(counter, "_tokenized", lambda prompt, special=False: 7)

        counter.prompt(QUESTION + [{"role": "assistant", "content": "Yes.",
                                    "reasoning_content": "I should answer."}])

        route, body = posted[0]
        assert route == "/apply-template"
        assert {key: body[key] for key in HIGH} == HIGH and "echo" not in body
        assert body["messages"][-1] == {"role": "assistant", "content": "Yes.",
                                        "reasoning_content": "I should answer."}

    def test_the_cache_update_renders_in_the_threads_words(self, monkeypatch, tmp_path):
        import httpx

        bodies = []

        class Http:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def post(self, url, json=None):
                bodies.append(json)
                return types.SimpleNamespace(raise_for_status=lambda: None,
                                             json=lambda: {"prompt": "rendered"})

        monkeypatch.setattr(httpx, "Client", Http)
        model = a_gguf(tmp_path / "q.gguf", "qwen4exp")
        client = types.SimpleNamespace(request_fields=thinking.request_fields(model),
                                       base_url="http://127.0.0.1:1", api_key="k")
        reply = QUESTION + [{"role": "assistant", "content": "Yes."}]

        cache_update.continues(client, reply, dict(HIGH))

        assert len(bodies) == 2
        assert all({key: body[key] for key in HIGH} == HIGH for body in bodies)
        bodies.clear()
        cache_update.continues(client, reply)
        assert all(body["reasoning_effort"] == "off" for body in bodies)

    def test_the_cache_update_reads_the_conversation_under_its_thinking(self, monkeypatch):
        asked, rendered = [], []

        class Client:
            base_url, api_key = "http://127.0.0.1:1", "k"

            def stream_conversation(self, conversation, messages, max_tokens, seed, on_text,
                                    cancel=None, **kwargs):
                asked.append(kwargs)
                return ""

        def acquire(self):
            return True
            yield  # pragma: no cover

        monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
        monkeypatch.setattr(cache_update, "_warm_client", lambda needs_vision: Client())
        monkeypatch.setattr(cache_update, "continues",
                            lambda client, messages, *own: rendered.append(own) or True)
        reply = QUESTION + [{"role": "assistant", "content": "Yes."}]

        cache_update._update(lambda: sessions.ChatRequest(
            messages=reply, conversation="Ada/one", thinking=dict(HIGH)),
            cache_update._Update())
        cache_update._update(lambda: sessions.ChatRequest(
            messages=reply, conversation="Ada/one"), cache_update._Update())

        assert rendered == [(HIGH,), ()]
        assert asked[0]["fields"] == HIGH and "fields" not in asked[1]

    def test_a_server_that_keeps_no_saved_caches_is_read_under_its_thinking_too(
            self, monkeypatch):
        """A client without ``stream_conversation`` reads through ``stream_chat``,
        and the thread's thinking goes with it all the same."""
        asked = []

        class Client:
            base_url, api_key = "http://127.0.0.1:1", "k"

            def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, **kwargs):
                asked.append(kwargs)
                return ""

        def acquire(self):
            return True
            yield  # pragma: no cover

        monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
        monkeypatch.setattr(cache_update, "_warm_client", lambda needs_vision: Client())
        monkeypatch.setattr(cache_update, "continues", lambda client, messages, *own: True)
        reply = QUESTION + [{"role": "assistant", "content": "Yes."}]

        cache_update._update(lambda: sessions.ChatRequest(
            messages=reply, conversation="Ada/one", thinking=dict(HIGH)),
            cache_update._Update())
        cache_update._update(lambda: sessions.ChatRequest(
            messages=reply, conversation="Ada/one"), cache_update._Update())

        assert asked[0]["fields"] == HIGH and "fields" not in asked[1]

    def test_the_conversation_read_again_after_a_change_carries_its_thinking(
            self, qwen, thread, monkeypatch):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        Model(monkeypatch)
        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        request = ops._thread_request(a_key(thread))

        assert request.thinking == HIGH
        assert {"role": "assistant", "content": "Yes.",
                "reasoning_content": "I should answer."} in replies_in(request)

    def test_the_cache_update_after_a_started_reply_carries_its_thinking(
            self, qwen, thread, monkeypatch):
        """A reply started from words of yours is read again as it was saved,
        its own thinking beside it."""
        import mc_llm_start_with

        scheduled = []
        monkeypatch.setattr(cache_update, "schedule",
                            lambda key, build, said="": scheduled.append(build) or True)
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        mc_llm_start_with.write("Ada", thread.identifier, "Well,")
        Model(monkeypatch, answer=" yes.")

        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")

        request = scheduled[-1]()
        assert request.thinking == HIGH
        assert replies_in(request)[-1] == {"role": "assistant", "content": "Well, yes.",
                                           "reasoning_content": "I should answer."}

    def test_the_context_meter_counts_the_thread_as_its_next_reply_is_sent(
            self, qwen, thread, monkeypatch):
        import mc_llm_tokens

        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        Model(monkeypatch)
        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")
        client = types.SimpleNamespace(request_fields=thinking.request_fields(qwen),
                                       base_url="http://127.0.0.1:1", api_key="k")
        counter = mc_llm_tokens.Counter(client)
        posted = []

        def post(route, body):
            posted.append((route, body))
            return {"prompt": "p"} if route == "/apply-template" else {"tokens": [1, 2]}

        monkeypatch.setattr(counter, "_post", post)
        # The meter is a page's: it counts by for_view (docs/07 §93).
        monkeypatch.setattr(mc_llm_tokens, "for_view", lambda ratio=0.0: counter)

        assert ops.context_reading(a_key(thread)) is not None

        rendered = [body for route, body in posted if route == "/apply-template"]
        assert rendered and {key: rendered[-1][key] for key in HIGH} == HIGH
        assert {"role": "assistant", "content": "Yes.",
                "reasoning_content": "I should answer."} in rendered[-1]["messages"]


# --------------------------------------------------------------------------- #
# LLM Studio's transcript
# --------------------------------------------------------------------------- #


def drawn(rows) -> str:
    return "\n".join(cell for row in rows for cell in row if cell)


LIVE_LABEL = f'<span class="{thinking.THINKING_CLASS}-label">Thinking…</span>'
DONE_LABEL = f'<span class="{thinking.THINKING_CLASS}-label">Thinking</span>'


class TestLLMStudiosTranscript:
    def test_a_replys_thinking_is_folded_above_its_answer(self):
        import mc_llm_chat_panel as panel

        conversation = a_conversation("Because.")
        thinking.keep(conversation, "Because.", "I should explain.")

        rows, _ = panel._view(conversation)

        mine, reply = rows[0]
        assert thinking.THINKING_CLASS not in mine
        fold = f'<details class="{thinking.THINKING_CLASS}" data-mc-thinking="done">'
        assert fold in reply and reply.index(fold) < reply.index("Because.")
        assert f'<span class="{thinking.THINKING_CLASS}-label">Thinking</span>' in reply
        assert reply.index("I should explain.") < reply.index("Because.")

    def test_a_reply_without_thinking_has_no_fold(self):
        import mc_llm_chat_panel as panel

        rows, _ = panel._view(a_conversation("Because."))

        assert thinking.THINKING_CLASS not in drawn(rows)

    def test_the_fold_is_its_words_as_written_on_one_line(self):
        """Escaped, never Markdown; one line, because marked ends an HTML block
        at the first blank line; and none of the Chatbot's math delimiters,
        which Gradio would lift out of the middle of the fold."""
        import mc_llm_chat_panel as panel
        import mc_llm_format

        marks = "".join(mc_llm_format.INLINE_MATH + mc_llm_format.DISPLAY_MATH)

        found = panel._folded_thinking(f"First <b>this</b>.\n\nThen{marks} *that*.")

        assert "\n" not in found
        assert "First &lt;b&gt;this&lt;/b&gt;.<br><br>Then *that*." in found
        assert not any(mark in found for mark in marks)
        assert panel._folded_thinking("  ") == ""

    def test_a_reply_still_thinking_says_so(self):
        import mc_llm_chat_panel as panel

        conversation = a_conversation("")

        rows, _ = panel._view(conversation, {1: "So far"})

        assert LIVE_LABEL in rows[0][1] and "So far" in rows[0][1]
        assert 'data-mc-thinking="live"' in rows[0][1]
        assert LIVE_LABEL in panel._folded_thinking("", live=True)

    def test_the_box_is_drawn_shut_and_says_whether_its_reply_is_being_written(self):
        """2026-12-08: "it should stay open when I open it. The box closes while
        an active reply is being written." Whether it is open is the reader's,
        kept by the page (llm_studio.js) across every copy of the box the tab
        draws; an `open` written here would decide for them at every piece."""
        import re

        import mc_llm_chat_panel as panel

        for live in (True, False):
            found = panel._folded_thinking("Let me see.", live=live)
            opening = re.match(r"<details[^>]*>", found).group(0)
            assert " open" not in opening, opening
            assert f'data-mc-thinking="{"live" if live else "done"}"' in opening

    def test_the_header_is_the_whole_top_row_and_counts_the_words_held(self):
        """2026-12-08: "Its too hard to tap it": the header is a row of its own
        -- a mark, the label, the count of words the box holds -- which the
        stylesheet makes the height of a button; the mark is an element, not a
        pseudo-element a theme may draw into."""
        import mc_llm_chat_panel as panel

        found = panel._folded_thinking("one two\nthree")
        name = thinking.THINKING_CLASS
        head = found[found.index("<summary"):found.index("</summary>")]
        assert f'<summary class="{name}-head">' in head
        assert f'<span class="{name}-mark" aria-hidden="true"></span>' in head
        assert f'<span class="{name}-size">3 words</span>' in head
        assert head.index(f"{name}-mark") < head.index(f"{name}-label") < head.index(f"{name}-size")
        assert "one two" not in head, "the words are below the header, not in it"
        assert panel._thinking_size("") == ""
        assert panel._thinking_size("one") == "1 word"
        assert panel._thinking_size("a " * 1234) == "1,234 words"
        assert f'<span class="{name}-size"></span>' in panel._folded_thinking("", live=True)

    def test_the_tab_draws_the_thinking_while_it_comes_and_keeps_it_after(
            self, qwen, thread, monkeypatch):
        import threading

        import mc_llm_chat_panel as panel

        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        shown = threading.Event()

        def reply(request, cancel):
            yield sessions.Event(sessions.THINKING, "I should answer.")
            shown.wait(5)
            yield sessions.Event(sessions.CHUNK, "Yes.")
            yield sessions.Event(sessions.DONE, "Yes.")

        monkeypatch.setattr(sessions, "conversation", reply)
        while_thinking, last = "", ""
        for event in panel._send("Ada", thread.identifier, "Why?", None):
            last = drawn(event[1])
            if "I should answer." in last and not shown.is_set():
                while_thinking = last
                shown.set()
        assert ops.drain(timeout=10)

        assert LIVE_LABEL in while_thinking and 'data-mc-thinking="live"' in while_thinking
        assert DONE_LABEL in last and "I should answer." in last
        assert 'data-mc-thinking="done"' in last


# --------------------------------------------------------------------------- #
# The window, while a thread keeps its thinking
# --------------------------------------------------------------------------- #


THOUGHT = "the reader asked and I should think about the river and the mill " * 60
"""About four thousand characters of a reply's thinking."""


def thoughtful(chats, replies=4):
    """A thread whose short replies each kept a long thinking."""
    from prompt_master.chat.history import ASSISTANT, USER

    found = chats.new("Ada")
    for index in range(replies):
        found.append(USER, f"ask {index}")
        found.append(ASSISTANT, f"Yes {index}.")
        thinking.keep(found, f"Yes {index}.", f"{index}: {THOUGHT}")
    chats.save(found)
    generation.choose_value("Ada", found.identifier, "thinking", "high")
    generation.choose_value("Ada", found.identifier, "reply_tokens", 512)
    return found


class TestTheWindowCountsTheThinking:
    def test_the_meter_counts_the_thinking_sent_back_and_only_while_it_is(
            self, qwen, chats, monkeypatch):
        monkeypatch.setattr(ops, "_context_size", lambda: 3000)
        conversation = thoughtful(chats)

        keeping = ops.context_reading(a_key(conversation))
        generation.choose_value("Ada", conversation.identifier, "keep_thinking", False)
        not_keeping = ops.context_reading(a_key(conversation))

        assert keeping["front"] > 0, "four long thinkings do not fit 3,000 tokens"
        assert not_keeping["front"] == 0, "read again: a change of thinking is a new reading"

    def test_a_reply_makes_room_for_the_thinking_it_sends_back(self, qwen, chats,
                                                               monkeypatch):
        monkeypatch.setattr(ops, "_context_size", lambda: 3000)
        conversation = thoughtful(chats)
        model = Model(monkeypatch)

        run("send", conversation, payload={"text": "Why?"}, operation_id="s-1")

        sent = replies_in(model.asked[-1])
        assert 0 < len(sent) < 4
        assert all("reasoning_content" in message for message in sent)

    def test_the_meter_reads_the_reply_length_in_force(self, qwen, chats):
        """Qwen4's answers may be 131,072 tokens long by its card: the room kept
        for the reply follows the thread's replies up to that, not the 512 of a
        thread that chose nothing on another model."""
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        conversation.append(USER, "Tell me everything.")
        conversation.append(ASSISTANT, "the river ran past the mill all day long " * 200)
        chats.save(conversation)

        reading = ops.context_reading(a_key(conversation))

        assert reading["reserve"] > 512
