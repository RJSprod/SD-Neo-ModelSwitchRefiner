"""A reply's length, and what its limit cuts off (docs/28 §45).

2026-12-12: "512 tokens is, by default, is a very low number ... can you please update
those token limits to be something that is a lot more useful for me, creating very long
prompts and long conversations? I have the VRAM" -- after a BBox layout prompt "abruptly
stopped". Where nothing names a length a reply has 8,192 tokens; the refine pass and a
re-roll 4,096, the check's answer 4,096, a video's description 2,048; a call's prompt and
a fixed prompt 24,000 characters. And llama-server's word for why a reply ended -- its
``finish_reason`` -- is read: a call the reply's limit cut off, or a card's prompt the
refine pass or a re-roll was writing when its limit came, is never run.

The real conversation service, store and job runner; the model, Forge and llama-server's
stream are stand-ins.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import json
import logging

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros
from prompt_master.inference import llama_client
from test_llm_thinking_mode import QUESTION, events_of, serving, streamed_through  # noqa: F401
from test_plus_conversation import (chats, current, key_of, macro, plus, send, snapshot,  # noqa: F401
                                    store, thread)
from test_plus_jobs import Forge
from test_plus_reroll import ran, rerolled, warmed  # noqa: F401
from test_llm_slot_cache import a_server, folder, server  # noqa: F401 (fixtures)

LAYOUT = ('Here is the room.\n<macro name="krea.cat">{"caption": "a cat on a sill", '
          '"boxes": [{"label": "cat", "box": [120, 80, 640, 700]}, {"label": "sill", "box"')
"""A reply its limit ended inside its call: a layout cut off mid-box."""


def stream(pieces, finish):
    """A streamed reply as llama-server writes it, ended for ``finish``."""
    found = []
    for piece in pieces:
        found += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": piece},
                                                      "finish_reason": None}]}), ""]
    found += ["data: " + json.dumps({"choices": [{"index": 0, "delta": {},
                                                  "finish_reason": finish}]}),
              "", "data: [DONE]"]
    return found


@pytest.fixture
def lines():
    """The ``model_chain`` logger's lines, as its handlers see them."""
    logger = logging.getLogger("model_chain")
    kept = []

    class Keep(logging.Handler):
        def emit(self, record):
            # Without the time the logger stamps after its name.
            kept.append(record.getMessage().split("]: ", 1)[-1])

    handler = Keep(level=logging.INFO)
    was = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(was)


# ------------------------------------------------------------ why it ended --


class TestWhyAReplyEnded:
    def test_the_chunk_that_ends_it_says_why(self):
        ended = stream(["a"], "length")
        assert [llama_client.finish_reason_of(line) for line in ended if line] == ["", "length", ""]
        assert llama_client.finish_reason_of("data: " + json.dumps(
            {"choices": [{"delta": {}, "finish_reason": "stop"}]})) == "stop"
        for said_nothing in ("", ": ping", "data: [DONE]", "data: {not json", "data: []",
                             'data: {"choices": []}', 'data: {"choices": [1]}'):
            assert llama_client.finish_reason_of(said_nothing) == ""

    def test_the_lines_are_read_as_they_would_be_and_the_reason_told_once(self):
        told = []
        given = stream(["a", "b"], "length")
        assert list(llama_client.finishing(iter(given), told.append)) == given
        assert told == ["length"]

    def test_the_client_tells_whoever_asks(self, monkeypatch):
        streamed_through(monkeypatch, stream(["Yes", "."], "length"))
        told = []
        client = llama_client.LlamaClient("http://127.0.0.1:1", "k")
        assert client.stream_chat(QUESTION, 64, 7, lambda _text: None, on_finish=told.append) == "Yes."
        assert told == ["length"]

    def test_and_reads_the_same_lines_for_whoever_does_not(self, monkeypatch):
        streamed_through(monkeypatch, stream(["Yes", "."], "length"))
        heard = []
        client = llama_client.LlamaClient("http://127.0.0.1:1", "k")
        assert client.stream_chat(QUESTION, 64, 7, heard.append) == "Yes."
        assert heard == ["Yes", "."]


class TestTheSavingClientSaysWhyToo:
    """The client a conversation with a saved cache streams through (mc_llm_slot_cache)."""

    def test_a_saved_conversation_is_told_why_its_reply_ended(self, server, folder):
        import mc_llm_slot_cache as cache

        answer = server.chat
        server.chat = lambda body: [line.replace('"finish_reason": "stop"', '"finish_reason": "length"')
                                    for line in answer(body)]
        made = cache.client("http://127.0.0.1:58915", "k", None, a_server(folder))
        told = []

        text = made.stream_conversation("Ada/thread-1", QUESTION, 512, 7, lambda _text: None,
                                        on_finish=told.append)

        assert text and told == ["length"]

    def test_one_that_does_not_ask_streams_as_it_did(self, server, folder):
        import mc_llm_slot_cache as cache

        made = cache.client("http://127.0.0.1:58915", "k", None, a_server(folder))
        heard = []

        assert made.stream_conversation("Ada/thread-1", QUESTION, 512, 7, heard.append)
        assert heard


class Ending:
    """A server that answers and says why it ended, to a client that asks."""

    def __init__(self, finish):
        self.finish = finish

    def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, on_finish=None,
                    **kwargs):
        on_text("Yes.")
        if on_finish is not None:
            on_finish(self.finish)
        return "Yes."


class Unasked:
    """A client from before the reason: no ``on_finish``, no ``**kwargs``."""

    def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, temperature=0.85,
                    top_p=0.95):
        on_text("Yes.")
        return "Yes."


class TestTheReplySaysWhyItEnded:
    def test_a_reply_its_limit_ended_says_so_and_the_log_says_at_which_length(self, serving,
                                                                               lines):
        serving(Ending("length"))
        events = events_of(sessions.ChatRequest(messages=QUESTION, max_tokens=8192))
        assert events[-1].kind == sessions.DONE and events[-1].text == "Yes."
        assert sessions.finish_of(events[-1]) == sessions.LENGTH_FINISH
        assert [line for line in lines if "length limit" in line] == [
            "a reply reached its length limit (8,192 tokens) before it ended"]

    def test_one_the_model_ended_says_nothing_in_the_log(self, serving, lines):
        serving(Ending("stop"))
        events = events_of(sessions.ChatRequest(messages=QUESTION))
        assert sessions.finish_of(events[-1]) == "stop"
        assert not [line for line in lines if "length limit" in line]

    def test_a_client_that_cannot_be_asked_is_called_as_it_always_was(self, serving, lines):
        serving(Unasked())
        events = events_of(sessions.ChatRequest(messages=QUESTION))
        assert events[-1].kind == sessions.DONE and events[-1].text == "Yes."
        assert sessions.finish_of(events[-1]) == ""

    def test_an_event_that_says_nothing_has_no_reason(self):
        assert sessions.finish_of(sessions.Event(sessions.DONE, "x")) == ""
        assert sessions.finish_of(sessions.Event(sessions.DONE, "x", data={"other": 1})) == ""
        assert sessions.finish_of(object()) == ""


# ------------------------------------------------------- a call cut short --


def replying(monkeypatch, reply, finish):
    """The model writes ``reply`` and ends it for ``finish``."""
    def conversation(request, cancel):
        yield sessions.Event(sessions.CHUNK, reply)
        yield sessions.Event(sessions.DONE, reply, data={"finish": finish} if finish else None)

    monkeypatch.setattr(sessions, "conversation", conversation)


class TestACallCutShortIsNeverRun:
    def test_settle_marks_the_last_call_the_limit_left_open_and_says_so(self):
        macro("krea.cat")
        _text, found, notes = mc_plus.settle(LAYOUT, cut=True)
        assert found[-1]["cut"] is True
        assert (f"the reply reached its length limit inside its call of @{TAG('krea.cat')}, which was cut "
                "off and is not run") in notes

    def test_without_the_limit_an_open_call_is_read_as_before(self):
        macro("krea.cat")
        _text, found, notes = mc_plus.settle(LAYOUT)
        assert "cut" not in found[-1] and not any("length limit" in note for note in notes)

    def test_a_call_that_closed_is_never_cut(self):
        macro("krea.cat")
        _text, found, notes = mc_plus.settle('<macro name="krea.cat">a cat</macro> and then I',
                                             cut=True)
        assert "cut" not in found[-1] and not any("length limit" in note for note in notes)

    def test_only_the_last_call_is_the_one_cut(self):
        macro("krea.cat")
        text = '<macro name="krea.cat">a cat</macro>\n' + LAYOUT
        _text, found, _notes = mc_plus.settle(text, cut=True)
        assert [bool(call.get("cut")) for call in found] == [False, True]

    def test_its_job_is_not_started_and_its_card_says_why(self, plus, monkeypatch, lines):
        macro("krea.cat")
        replying(monkeypatch, LAYOUT, "length")
        send(plus, "@krea.cat a cat on a sill")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        job = jobs.get(job_id)
        assert (job["state"], job["error"]) == (jobs.NOT_STARTED, jobs.CUT_CALL)
        assert any("which was cut off and is not run" in line for line in lines)

    def test_the_same_reply_the_model_ended_itself_runs(self, plus, monkeypatch):
        macro("krea.cat")
        replying(monkeypatch, LAYOUT, "stop")
        send(plus, "@krea.cat a cat on a sill")
        (job_id,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        assert jobs.get(job_id)["state"] == jobs.QUEUED

    def test_a_cut_call_makes_no_runs_of_a_count(self, plus):
        macro("krea.cat")
        mc_plus.set_state(key_of(plus), batch_count=3)
        whole = {"name": "krea.cat", "prompt": "a cat", "inputs": {}, "fixed": False, "settings": {}}
        # Since 2026-12-17 no call makes runs of a count (the Count is replies,
        # test_plus_count): a cut call least of all.
        assert jobs.count_runs(key_of(plus), [dict(whole, cut=True)], ["j1"]) == {}

    def test_its_words_say_where_to_give_it_room(self):
        assert "Raise Reply length in ⚙ Settings, then Retry the reply." in jobs.CUT_CALL


# ----------------------------------------------------- a prompt cut short --


class TestAPromptCutShortIsNeverRun:
    def ask(self, monkeypatch, written, finish):
        monkeypatch.setattr(ops, "plus_request", lambda key, instruction, tokens: object())

        def conversation(request, token):
            yield sessions.Event(sessions.CHUNK, written)
            yield sessions.Event(sessions.DONE, written, data={"finish": finish})

        monkeypatch.setattr(sessions, "conversation", conversation)

    def made(self, plus, refine=True):
        record = macro("krea.cat")
        # The check's choice: a draft the refine pass writes again before its run.
        (found,) = jobs.create(key_of(plus), [{"name": "krea.cat", "prompt": "a cat",
                                                "inputs": {}, "fixed": False, "settings": {},
                                                "checked": True}],
                               [jobs.new_id()])
        return record, jobs._jobs[found["id"]]

    def test_the_refine_pass_its_limit_ended_is_refused_in_a_sentence(self, plus, monkeypatch):
        record, job = self.made(plus)
        self.ask(monkeypatch, '{"caption": "a cat", "boxes": [{"label": "c', "length")
        with pytest.raises(jobs.Refused) as refusal:
            jobs._refine(job, record, None)
        assert str(refusal.value) == ("The model reached its length limit (4,096 tokens) while "
                                      "writing this prompt, so it was not run.")

    def test_and_its_job_fails_with_it_and_runs_nothing(self, plus, monkeypatch):
        _record, job = self.made(plus)
        forge = Forge(monkeypatch)
        self.ask(monkeypatch, "a cat on a si", "length")
        jobs._work(jobs._next("forge"))
        assert job["state"] == jobs.FAILED and job["error"].startswith("The model reached its length")
        assert forge.prepared == []

    def test_one_the_model_ended_itself_runs(self, plus, monkeypatch):
        _record, job = self.made(plus)
        forge = Forge(monkeypatch)
        self.ask(monkeypatch, "a cat on a sill", "stop")
        jobs._work(jobs._next("forge"))
        assert job["state"] == jobs.DONE and forge.prepared[0]["prompt"] == "a cat on a sill"

    def test_a_reroll_its_limit_ended_before_its_call_closed_fails(self, plus, monkeypatch,
                                                                    warmed):
        job_id = ran(plus, monkeypatch)
        monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter([
            sessions.Event(sessions.CHUNK, "a ginger cat on a"),
            sessions.Event(sessions.DONE, "a ginger cat on a", data={"finish": "length"})]))
        job, forge = rerolled(job_id, monkeypatch)
        assert job["state"] == jobs.FAILED and forge.prepared == []
        assert job["error"] == jobs.CUT_PROMPT.format(tokens="4,096")

    def test_one_whose_call_closed_before_the_limit_runs(self, plus, monkeypatch, warmed):
        job_id = ran(plus, monkeypatch)
        monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter([
            sessions.Event(sessions.CHUNK, "a ginger cat</macro> and more"),
            sessions.Event(sessions.DONE, "a ginger cat</macro> and more", data={"finish": "length"})]))
        job, forge = rerolled(job_id, monkeypatch)
        assert job["state"] == jobs.DONE and job["prompt"] == "a ginger cat"


# ----------------------------------------------------------------- the limits --


class TestTheLimits:
    def test_where_nothing_names_a_length_a_reply_has_8192(self):
        assert ops._reply_tokens({}) == 8192
        assert ops._reply_tokens({"reply_tokens": 1024}) == 1024
        assert ops._reply_tokens({}, {"reply_tokens": 2048}) == 2048

    def test_the_writers_have_room_for_a_layout(self):
        assert jobs.REFINE_TOKENS == 4096
        assert mc_plus.CHECK_TOKENS == 4096
        assert ops.DESCRIBE_TOKENS == 2048

    def test_a_calls_prompt_keeps_24000_characters(self):
        long = "a cat on a sill, " * 2000
        (found,) = mc_plus.calls(f'<macro name="krea.cat">{long}</macro>')
        assert len(found["prompt"]) == mc_plus.MAX_PROMPT == 24000
        assert jobs.clean_prompt(long, False) == long.strip()[:24000]

    def test_a_fixed_prompt_of_24000_characters_is_kept_and_one_more_refused(self):
        record = macro("krea.fixed", prompt={"mode": "fixed", "text": "y" * 24000})
        assert len(record["prompt"]["text"]) == 24000
        with pytest.raises(macros.Refused) as refusal:
            macros.update(record["id"], {"prompt": {"mode": "fixed", "text": "y" * 24001}})
        assert str(refusal.value) == "A fixed prompt is at most 24,000 characters."
