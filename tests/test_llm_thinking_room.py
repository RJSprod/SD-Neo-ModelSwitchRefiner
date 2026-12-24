"""A reply's thinking is held to the room its answer leaves, and a note is not thought about.

2026-12-24, "thinking mode failed to render images": three replies on Qwen4 at a
16,384-token context, each let think for 262,144. One thought through about 6,800 of the
7,378 tokens its prompt had left, and was cut off inside its first picture's call. And the
notes asked after each reply thought first too, 11 and 19 seconds of it, with the pictures
waiting.
"""

from __future__ import annotations

import logging
import types

import pytest

import mc_llm_compact as compact
import mc_llm_conversation_ops as ops
import mc_llm_generation as generation
import mc_llm_picture_notes as notes
import mc_llm_sessions as sessions
import mc_llm_thinking as thinking
import mc_llm_tokens
import mc_llm_window as window
import mc_plus_made_notes as made_notes
from test_conversation_ops import chats, run, store, thread  # noqa: F401 (fixtures)
from test_llm_thinking_mode import (HIGH, QUESTION, Model, SavingThinker, Thinker,  # noqa: F401
                                    events_of, qwen, serving)

CONTEXT = 16384
LONGEST = 262144


class TestTheShare:
    @pytest.mark.parametrize("prompt", [11025, 9006, 9315])
    def test_the_three_replies_that_failed_keep_half_their_room_for_the_answer(self, prompt):
        room = CONTEXT - prompt
        budget = thinking.share(room, LONGEST, 8192)
        assert 0 < budget <= room - room // 2

    def test_what_the_window_kept_for_the_reply_is_kept(self):
        assert thinking.share(7378, LONGEST, 8192, kept=6000) == 1378

    def test_the_answer_never_keeps_more_than_its_own_length(self):
        assert thinking.share(100_000, LONGEST, 8192, kept=20_000) == 100_000 - 8192

    def test_the_length_asked_for_is_the_most(self):
        assert thinking.share(100_000, 4096, 8192) == 4096

    @pytest.mark.parametrize("room", [6300, 6000, 500, 0, -400])
    def test_too_little_to_think_in_is_no_thinking(self, room):
        found = thinking.share(room, LONGEST, 8192, kept=6100)
        assert found == 0

    def test_the_least_is_thought_in(self):
        assert thinking.share(6000 + thinking.LEAST_THINKING, LONGEST, 8192, kept=6000) == \
            thinking.LEAST_THINKING


@pytest.fixture
def placed(monkeypatch):
    """The model's context, and a prompt of ``tokens`` as its server counts it."""
    asked = types.SimpleNamespace(contexts=[], counted=[], tokens=9006, context=CONTEXT)

    def context_for(own=0):
        asked.contexts.append(own)
        return own or asked.context

    # Learn's own start names the context it needs as it takes the card.
    monkeypatch.setattr(sessions, "_preparing", lambda *args, **kwargs: "Preparing…")
    runtime = types.SimpleNamespace(context_for=context_for)
    monkeypatch.setattr(sessions, "_runtime_for",
                        lambda role="": types.SimpleNamespace(runtime=runtime))

    def prompt(self, wire):
        asked.counted.append((self.client, dict(self.thinking), list(wire)))
        return asked.tokens, True

    monkeypatch.setattr(mc_llm_tokens.Counter, "prompt", prompt)
    return asked


def reply(**more):
    return sessions.ChatRequest(messages=QUESTION, conversation="Ada/one",
                                **dict(dict(thinking=dict(HIGH), max_tokens=CONTEXT,
                                            answer=8192), **more))


class TestWhatAReplyAsksFor:
    def sent(self, serving, request):
        seen = {}

        class Server(SavingThinker):
            def stream_conversation(self, conversation, messages, max_tokens, *rest, **more):
                seen["max_tokens"] = max_tokens
                return super().stream_conversation(conversation, messages, max_tokens, *rest,
                                                   **more)

        client = serving(Server())
        events = events_of(request)
        assert events[-1].kind == sessions.DONE, events[-1]
        return seen["max_tokens"], client.calls[0], client

    def test_its_thinking_is_held_to_the_room_and_its_effort_is_kept(self, serving, placed,
                                                                     caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            most, call, client = self.sent(serving, reply(answer_room=6000))
        budget = CONTEXT - 9006 - sessions.PROMPT_SLACK - 6000
        assert call["fields"] == dict(HIGH, reasoning_budget_tokens=budget)
        assert most == 8192 + budget
        assert callable(call["on_reasoning"])
        # Counted by the server it goes to, under the reply's own thinking.
        (counted_by, under, wire), = placed.counted
        assert counted_by is client and under == HIGH and wire == QUESTION
        said = [record.getMessage() for record in caplog.records
                if "may think for" in record.getMessage()]
        assert len(said) == 1 and f"{budget:,} tokens, not 262,144" in said[0]

    def test_a_context_with_room_for_all_of_it_changes_nothing(self, serving, placed, caplog):
        placed.context = 1_048_576
        with caplog.at_level(logging.INFO, logger="model_chain"):
            most, call, _client = self.sent(serving, reply())
        assert call["fields"] == HIGH and most == 8192 + LONGEST
        assert "may think for" not in caplog.text

    def test_its_limits_never_pass_the_context(self, serving, placed):
        placed.tokens = 200
        most, call, _client = self.sent(serving, reply(answer=16000))
        assert most == CONTEXT and call["fields"]["reasoning_budget_tokens"] > 0

    def test_a_request_with_a_context_of_its_own_is_measured_against_it(self, serving, placed):
        _most, call, _client = self.sent(serving, reply(context=65536))
        assert placed.contexts[0] == 65536
        assert call["fields"]["reasoning_budget_tokens"] == \
            65536 - 9006 - sessions.PROMPT_SLACK - 8192

    @pytest.mark.parametrize("changed", [
        {"thinking": {}}, {"answer": 0},
        {"thinking": dict(HIGH, reasoning_budget_tokens=0)},
        {"thinking": dict(HIGH, reasoning_effort="off")}])
    def test_a_request_with_no_thinking_to_hold_is_sent_as_it_was(self, serving, placed,
                                                                 changed):
        most, call, _client = self.sent(serving, reply(**changed))
        assert most == CONTEXT and call.get("fields", {}) == changed.get("thinking", HIGH)
        assert not placed.counted

    def test_a_context_that_cannot_be_read_stops_no_reply(self, serving, placed, monkeypatch):
        monkeypatch.setattr(sessions, "_runtime_for", lambda role="": 1 / 0)
        most, call, _client = self.sent(serving, reply())
        assert most == CONTEXT and call["fields"] == HIGH


class TestAThreadsRequests:
    def test_a_reply_says_its_answers_length_and_what_the_window_kept(self, qwen, thread,
                                                                     monkeypatch):
        for key, value in (("thinking", "high"), ("reply_tokens", 4096)):
            generation.choose_value("Ada", thread.identifier, key, value)
        monkeypatch.setattr(window, "reserve", lambda history, limit, counter: 777)
        model = Model(monkeypatch)
        run("send", thread, payload={"text": "Why?"}, operation_id="s-1")
        assert (model.asked[-1].answer, model.asked[-1].answer_room) == (4096, 777)

    def test_a_calls_prompt_written_after_the_reply_says_its_own_length(self, qwen, thread):
        generation.choose_value("Ada", thread.identifier, "thinking", "high")
        from test_llm_thinking_mode import a_key

        found = ops.plus_request(a_key(thread), "Write its final prompt.", 4096)
        assert found.thinking == HIGH and found.answer == 4096
        assert found.max_tokens == 65536

    def test_a_reply_gone_on_with_is_not_thought_about(self):
        found = ops._continued(reply(answer_room=5), "So far", 6)
        assert found.thinking == {} and found.answer == 0


class TestANoteIsNotThoughtAbout:
    def asked(self, own):
        request = sessions.ChatRequest(
            messages=[{"role": "system", "content": "You are Ada."}, *QUESTION],
            needs_vision=True, conversation="Ada/one", thinking=own)
        return types.SimpleNamespace(request=request)

    def test_a_pictures_note_keeps_the_effort_and_ends_the_thinking(self):
        own = dict(HIGH)
        found = ops._note_request(self.asked(own), "A cat.", 1)
        assert found.thinking == dict(HIGH, reasoning_budget_tokens=0)
        assert own == HIGH, "the reply's own thinking is left as it was"
        assert found.max_tokens == min(notes.NOTE_TOKENS, ops._context_size())

    def test_a_thread_that_does_not_think_asks_as_it_did(self):
        assert ops._note_request(self.asked({}), "A cat.", 1).thinking == {}
        assert thinking.silent(None) == {}

    def test_a_note_of_what_a_macro_made_is_not_either(self, monkeypatch):
        monkeypatch.setattr(ops, "plus_request", lambda key, parts, tokens: reply(
            max_tokens=CONTEXT, answer=tokens))
        monkeypatch.setattr(ops, "_context_of", lambda key: CONTEXT)
        found = made_notes.request_for(("Ada", "one"), ["data:image/png;base64,AA"], ["a cat"])
        assert found.thinking == dict(HIGH, reasoning_budget_tokens=0)
        assert found.max_tokens == max(notes.NOTE_TOKENS, made_notes.TOKENS_EACH)


class TestAQuestionBesideAReplyIsReadOnce:
    """2026-12-24: deep vision's questions before a reply, and the question after one that
    called no macro, were asked with thinking off. Qwen4 writes the effort on its prompt's
    first line, so a thread that thinks was read whole for them, and whole again for what
    came next. They are asked with the reply's own effort now, and not thought about."""

    SILENT = dict(HIGH, reasoning_budget_tokens=0)

    def deep(self, monkeypatch, own, answers=("{\"looks\": []}", "")):
        """The requests deep vision asks before the reply to a message, and the reply's."""
        import mc_llm_deep_vision as deep

        asked = []

        def ask_check(operation, request, deadline):
            asked.append(request)
            return (*answers, "")

        def rounds(wire, choices, recipe, ask, **_given):
            ask([*wire, {"role": "user", "content": "What to look at?"}], {"one": 1})
            ask([*wire, {"role": "user", "content": "A layout."}], {"max_tokens": 4096})
            return [*wire, {"role": "user", "content": "Now reply."}], \
                deep.Record(recipe=recipe, looks=1)

        monkeypatch.setattr(deep, "rounds", rounds)
        monkeypatch.setattr(deep, "candidates", lambda *given: ["a picture"])
        monkeypatch.setattr(ops, "_spatial_session", lambda *given: None)
        monkeypatch.setattr(ops, "_advance", lambda *given, **more: None)
        monkeypatch.setattr(ops, "_ask_check", ask_check)
        said = "@deepvision look"
        found = types.SimpleNamespace(key=("Ada", "one"), deep_vision=None,
                                      request=sessions.ChatRequest(
            messages=[{"role": "user", "content": said}], conversation="Ada/one",
            thinking=own))
        ops._deep_vision(found, {"plus": {"plus": True}, "history": [
            types.SimpleNamespace(role="user", text=said)]})
        return asked, found.request

    def test_deep_visions_questions_keep_the_replys_effort(self, monkeypatch):
        own = dict(HIGH)
        asked, reply = self.deep(monkeypatch, own)
        assert [request.thinking for request in asked] == [self.SILENT, self.SILENT]
        assert reply.thinking == own == HIGH, "the reply itself still thinks"
        assert reply.messages[-1]["content"] == "Now reply."
        # Nothing is added to their lengths, or to the fields each brought.
        assert [request.max_tokens for request in asked] == [1024, 4096]
        assert [request.fields for request in asked] == [{"one": 1}, {}]

    def test_a_thread_that_does_not_think_asks_them_as_it_did(self, monkeypatch):
        asked, _reply = self.deep(monkeypatch, {})
        assert [request.thinking for request in asked] == [{}, {}]

    @pytest.mark.parametrize("schema", [True, False])
    def test_so_does_the_question_after_a_reply_that_called_nothing(self, schema):
        for own, sent in ((dict(HIGH), self.SILENT), ({}, {})):
            request = sessions.ChatRequest(messages=QUESTION, conversation="Ada/one",
                                           thinking=own)
            found = ops._check_request(types.SimpleNamespace(request=request), "On it!", [],
                                       schema=schema)
            assert found.thinking == sent
            assert request.thinking == own

    def test_what_llama_server_is_sent_has_the_replys_first_line(self, serving, placed):
        """The effort and the template's switch, which are what Qwen4's first line is
        written from, are the reply's on the wire too."""
        client = serving(Thinker())
        question = reply(thinking=dict(self.SILENT), answer=0, max_tokens=1024,
                         prefilled=True, fields={"response_format": {"type": "json_schema"}})
        events_of(question)
        events_of(reply())
        first, second = (call["fields"] for call in client.calls)
        for key in ("reasoning_effort", "chat_template_kwargs"):
            assert first[key] == second[key] == HIGH[key]
        assert first["reasoning_budget_tokens"] == 0 < second["reasoning_budget_tokens"]
        assert first["response_format"] == {"type": "json_schema"}


class TestASummaryKeepsItsRoom:
    def test_the_thinking_before_it_leaves_it_its_own_length(self, serving, monkeypatch):
        seen = {}

        class Writer(Thinker):
            def stream_chat(self, messages, max_tokens, *rest, **more):
                seen.update(max_tokens=max_tokens, fields=more["fields"])
                return super().stream_chat(messages, max_tokens, *rest, **more)

        serving(Writer())
        monkeypatch.setattr(ops, "_context_size", lambda: 8000)
        monkeypatch.setattr(compact, "_publish", lambda *args, **kwargs: None)
        monkeypatch.setattr(compact, "_keep", lambda key, job, summary: ("done", ""))
        monkeypatch.setattr(compact, "_count", lambda text: 1)
        job = compact.Job(name="Ada/one", cancel=sessions.Cancellation(), target=1000,
                          messages=4, tokens=900, cut=4, digest="d")
        compact._run(None, job, list(QUESTION), 5000, dict(HIGH))
        room = 8000 - 5000 - 16
        kept = int(1000 * compact.SLACK)
        budget = seen["fields"]["reasoning_budget_tokens"]
        assert budget == room - max(kept, min(kept, room // 2))
        assert seen["max_tokens"] == kept + budget <= room
