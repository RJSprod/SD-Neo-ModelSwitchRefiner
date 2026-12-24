"""The context a Conversation+ thread runs in: the window makes room for everything a
message carries, and what is said when the context, not Reply length, ends a reply.

2026-12-24: a card said to raise Reply length, and doing so changed nothing. The prompt was
16,102 tokens of a 16,384-token context: the macro's guide, put after the message once the
window had been worked out, was counted by nothing, so the window did not move and the
reply had 282 tokens. llama-server's word for that and for a reply's own limit is one word,
``length``.
"""

from __future__ import annotations

import pytest

import mc_llm_cache_update as cache_update
import mc_llm_conversation_ops as ops
import mc_llm_conversation_store as store_module
import mc_llm_conversation_service as service
import mc_llm_sessions as sessions
import mc_llm_tokens
import mc_llm_window as window
import mc_plus
import mc_plus_jobs as jobs
from test_llm_thinking_mode import QUESTION, events_of, serving  # noqa: F401
from test_llm_window import Counter, thread as messages
from test_plus_conversation import (Model, chats, key_of, macro, plus, send, snapshot,  # noqa: F401
                                    store, thread)
from test_plus_limits import LAYOUT, lines  # noqa: F401
from test_plus_reroll import Writer, ran, rerolled, warmed  # noqa: F401

CONTEXT = 8000
GUIDE = "Write one plain sentence about the finished picture and nothing else at all. " * 76
"""About 1,850 tokens at the 3.2 characters a token counted with no server."""


def cost(request) -> int:
    """A request's prompt, counted as the window counts with no server running."""
    counter = mc_llm_tokens.for_server(0.0)
    return sum(counter.message("\n".join(
        part.get("text") or "" for part in message["content"] if isinstance(part, dict))
        if isinstance(message["content"], list) else message["content"])
        for message in request.messages)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(ops, "_context_size", lambda: CONTEXT)


def fill(conversation, exchanges=16, size=600):
    """Exchanges of about 375 tokens each."""
    from prompt_master.chat.history import ASSISTANT, USER

    chats_, key = service.chats(), key_of(conversation)
    found, _ = store_module.read(chats_, key)
    for index in range(exchanges):
        found.append(USER, f"{index}: " + "river " * (size // 6))
        found.append(ASSISTANT, f"{index}: " + "mill " * (size // 5))
    chats_.save(found)


# ------------------------------------------------------------------ the window --


class TestTheWindowCountsWhatAMessageCarries:
    def at(self, carried=0, ahead=0, context=1000):
        return window.plan(messages(*([92] * 8)), window.Window(), Counter(), 100, context, 100,
                           ahead=ahead, carried=carried)

    def test_a_thread_that_fits_without_it_moves_once_it_does_not_fit_with_it(self):
        # Eight messages of 100 and 100 besides: 900 of the 900 there is.
        assert not self.at().moved and self.at().total == 900
        found = self.at(carried=200)
        assert found.moved and found.total <= found.room

    def test_the_step_is_a_quarter_of_what_is_left_beside_it(self):
        # 900 of room less 300 carried is 600, and three quarters of that is 450: with the
        # 100 besides, three messages. A quarter of the whole room would have left two.
        found = self.at(carried=300)
        assert (found.front, found.total) == (5, 100 + 300 + 300)

    def test_with_nothing_carried_the_step_is_as_it_was(self):
        found = self.at(ahead=100)
        assert (found.front, found.total) == (4, 500)

    def test_looking_ahead_makes_the_room_and_leaves_it_out_of_the_total(self):
        found = window.lookahead(messages(*([92] * 8)), window.Window(), Counter(), 100, 1300,
                                 100, carried=300)
        assert found.moved
        assert found.total == 100 + sum(found.costs[found.front:])


# ------------------------------------------------------------- a reply's prompt --


class TestAReplysPromptLeavesItsRoom:
    def test_a_macros_guide_is_counted_before_the_window_is_worked_out(self, plus, small,
                                                                       monkeypatch):
        macro("krea.cat", guide=GUIDE)
        fill(plus)
        model = Model(monkeypatch, reply="Here.")
        send(plus, "@krea.cat a cat on a sill")
        request = model.requests[0]
        assert GUIDE.strip() in model.last_user()
        assert cost(request) <= CONTEXT - window.RESERVE_FLOOR

    def test_a_message_that_names_none_keeps_more_of_the_conversation(self, plus, small,
                                                                      monkeypatch):
        macro("krea.cat", guide=GUIDE)
        fill(plus)
        model = Model(monkeypatch, reply="Here.")
        send(plus, "hello again")
        without = len(model.requests[0].messages)
        send(plus, "@krea.cat a cat on a sill", operation_id="op-2")
        assert len(model.requests[1].messages) < without

    def test_after_a_reply_the_window_moves_for_the_guide_the_next_message_will_bring(
            self, plus, small, monkeypatch):
        macro("krea.cat", guide=GUIDE)
        scheduled = []
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        monkeypatch.setattr(cache_update, "schedule",
                            lambda key, build, **rest: scheduled.append(key) or True)
        fill(plus, exchanges=13)
        Model(monkeypatch, reply="Here.")
        key = key_of(plus)
        found, _ = store_module.read(service.chats(), key)
        plan = {"character": ops._character("Ada"), "persona": ops._persona()}
        assert not ops._look_ahead(key, plan)
        assert ops._look_ahead(key, dict(plan, plus={"guides": GUIDE}))
        assert window.for_thread(key.character, key.thread_id).front > 0
        # And the message then fits where that left it.
        before = window.for_thread(key.character, key.thread_id).front
        send(plus, "@krea.cat a cat on a sill")
        assert window.for_thread(key.character, key.thread_id).front == before

    def test_the_pinned_macros_guide_is_expected_of_the_next_message(self, plus):
        from prompt_master.chat.history import USER, Message

        macro("krea.cat", guide=GUIDE)
        waiting = [Message(role=USER, versions=["x"])]
        assert GUIDE.strip() not in mc_plus.next_guides(key_of(plus), waiting)
        mc_plus.set_state(key_of(plus), pin="krea.cat")
        assert GUIDE.strip() in mc_plus.next_guides(key_of(plus), waiting)

    def test_a_thread_that_is_not_conversation_plus_expects_nothing(self, thread):
        found, _ = store_module.read(service.chats(), key_of(thread))
        assert ops._next_carries(key_of(thread), found.messages,
                                 {"plus": {"guides": GUIDE}}) == ()

    def test_a_reroll_makes_room_for_the_guides_it_is_written_with(self, plus, small,
                                                                   monkeypatch, warmed):
        fill(plus)
        job_id = ran(plus, monkeypatch, guide=GUIDE)
        # As if the reply had been sent under a longer context: nothing moved for it.
        window.clear(plus.character, plus.identifier)
        writer = Writer(monkeypatch)
        rerolled(job_id, monkeypatch)
        (request,) = writer.requests
        assert any(GUIDE.strip() in str(message["content"]) for message in request.messages)
        assert cost(request) <= CONTEXT - window.RESERVE_FLOOR


# ----------------------------------------------------- which limit ended a reply --


class Reading:
    """A server that says how long the prompt was and ends for ``length``."""

    def __init__(self, prompt):
        self.prompt = prompt

    def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, on_finish=None,
                    on_progress=None, **kwargs):
        if self.prompt:
            on_progress({"total": self.prompt, "cache": 0, "processed": self.prompt,
                         "time_ms": 10})
        on_text("Yes.")
        on_finish("length")
        return "Yes."


class TestWhichLimitEndedAReply:
    @pytest.fixture(autouse=True)
    def context(self, monkeypatch):
        import mc_llm_runtime

        monkeypatch.setattr(mc_llm_runtime.runtime, "context_for", lambda asked=0: 16384,
                            raising=False)

    def ended(self, serving, prompt, limit):
        serving(Reading(prompt))
        return events_of(sessions.ChatRequest(messages=QUESTION, max_tokens=limit))[-1]

    def test_a_context_its_prompt_all_but_filled_is_what_ended_it(self, serving, lines):
        event = self.ended(serving, 16102, 8192)
        assert sessions.finish_of(event) == sessions.LENGTH_FINISH
        assert sessions.filled_of(event) == 16384
        assert ("the conversation filled the model's context (16,384 tokens) before a reply "
                "ended: its prompt was 16,102 of them, which left 282 for the reply") in lines
        assert not [line for line in lines if "length limit" in line]

    def test_a_limit_shorter_than_the_room_left_is_the_limits(self, serving, lines):
        event = self.ended(serving, 8192, 8192)
        assert sessions.filled_of(event) == 0
        assert "a reply reached its length limit (8,192 tokens) before it ended" in lines

    def test_with_no_word_of_the_prompt_it_is_the_limits(self, serving):
        event = self.ended(serving, 0, 32768)
        assert sessions.finish_of(event) == sessions.LENGTH_FINISH
        assert sessions.filled_of(event) == 0

    def test_an_event_that_says_nothing_filled_nothing(self):
        assert sessions.filled_of(object()) == 0
        assert sessions.filled_of(sessions.Event(sessions.DONE, "x", data={"filled": "?"})) == 0


class TestWhatTheCardSays:
    def replying(self, monkeypatch, reply, filled=16384):
        asked = []

        def conversation(request, cancel):
            asked.append(request)
            yield sessions.Event(sessions.CHUNK, reply)
            yield sessions.Event(sessions.DONE, reply, data={"finish": "length",
                                                             "filled": filled})

        monkeypatch.setattr(sessions, "conversation", conversation)
        return asked

    def test_a_call_the_context_cut_off_says_to_raise_the_context(self, plus, monkeypatch):
        macro("krea.cat")
        self.replying(monkeypatch, LAYOUT)
        send(plus, "@krea.cat a cat on a sill")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert jobs.get(job_id)["state"] == jobs.NOT_STARTED
        assert jobs.get(job_id)["error"] == (
            "The conversation filled the model's context (16,384 tokens) before this call was "
            "finished, so it was not run. Raise the context in LLM Studio → Setup, then Retry "
            "the reply.")

    def test_one_its_own_length_cut_off_still_says_reply_length(self, plus, monkeypatch):
        macro("krea.cat")
        self.replying(monkeypatch, LAYOUT, filled=0)
        send(plus, "@krea.cat a cat on a sill")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert jobs.get(job_id)["error"] == jobs.CUT_CALL

    def test_a_reply_cut_off_before_any_call_says_so_and_asks_the_model_nothing(
            self, plus, monkeypatch):
        macro("krea.cat")
        asked = self.replying(monkeypatch, "Of course, I will")
        send(plus, "make me a picture of a cat")
        assert len(asked) == 1
        said = snapshot(plus)["messages"][-1]["plus_note"]
        assert said == jobs.FILLED_REPLY.format(tokens="16,384")

    def test_a_cards_prompt_cut_off_the_same_way_says_it(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter([
            sessions.Event(sessions.CHUNK, "a ginger cat on a"),
            sessions.Event(sessions.DONE, "a ginger cat on a",
                           data={"finish": "length", "filled": 16384})]))
        job, _forge = rerolled(job_id, monkeypatch)
        assert job["error"] == jobs.FILLED_PROMPT.format(tokens="16,384")

    def test_a_draft_the_refine_pass_was_writing_says_it_too(self, plus, monkeypatch):
        record = macro("krea.cat")
        monkeypatch.setattr(ops, "plus_request", lambda *args: object())
        self.replying(monkeypatch, "a cat on")
        with pytest.raises(jobs.Refused) as refusal:
            jobs._refine({"draft": "a cat", "character": "Ada", "thread_id": "t"}, record, None)
        assert str(refusal.value) == jobs.FILLED_PROMPT.format(tokens="16,384")
