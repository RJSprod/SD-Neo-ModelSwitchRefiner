"""A reply written inside JSON is read out of it, and your message is never a prompt.

2026-12-24, the user's first run of ``@deepvision`` with BBox and Thinking on: deep vision's
questions were answered in JSON and the model went on in JSON for the reply. Its nine calls,
each a layout, had their quotes escaped, were read as calls of a macro named ``\\`` and none
ran. The reply had filled the context, so the refine pass of the call added for the named
macro was refused (*Client error '400 Bad Request'*), and the message ran as the prompt: one
picture made of ten.
"""

from __future__ import annotations

import http.server
import json
import threading

import httpx
import pytest

import mc_llm_conversation_ops as ops
import mc_llm_deep_vision as deep
import mc_llm_sessions as sessions
import mc_llm_slot_cache as slots
import mc_plus
import mc_plus_jobs as jobs
from prompt_master.inference.llama_client import LlamaClient, PromptRefused, answered
from test_plus_conversation import (chats, current, macro, plus, send, snapshot,  # noqa: F401
                                    store, thread)
from test_plus_limits import lines  # noqa: F401


def layout(number: int) -> str:
    return json.dumps({"caption": f"cat {number}, \"Tom\"", "items": [
        {"label": "character", "caption": "a cat 🐈", "box": [10, 10, 900, 900]}]})


def reply(count: int = 3) -> str:
    return "Here they are 🐈.\n\n" + "\n\n".join(
        f'<macro name="krea.cat" size="1024x768">{layout(n)}</macro>' for n in range(count))


class TestAReplyWrittenInsideJson:
    @pytest.mark.parametrize("wrap", [
        lambda text: json.dumps({"reply": text}),
        lambda text: json.dumps({"reply": text}, ensure_ascii=False),
        lambda text: json.dumps({"looks": [{"tool": "zoom", "picture": 1}], "answer": text}),
        lambda text: "```json\n" + json.dumps({"reply": text}, indent=1) + "\n```",
        lambda text: json.dumps(text),
        lambda text: json.dumps(text)[1:-1],
        lambda text: json.dumps([text]),
    ], ids=["object", "unicode", "beside looks", "fenced", "string", "no wrapper", "list"])
    def test_it_is_the_reply_it_holds(self, wrap):
        assert mc_plus.unwrapped(wrap(reply())) == reply()

    def test_words_before_the_json_are_kept(self):
        wrapped = "Of course.\n" + json.dumps({"reply": reply()})
        assert mc_plus.unwrapped(wrapped) == "Of course.\n\n" + reply()

    def test_one_that_was_cut_off_keeps_every_whole_call_and_the_last_open(self):
        whole = json.dumps({"reply": reply(3)})
        text = mc_plus.unwrapped(whole[:-70])
        found = mc_plus.calls(text)
        assert [call["name"] for call in found] == ["krea.cat"] * 3
        assert [call["form"] for call in found] == ["macro", "macro", "open"]
        assert json.loads(found[0]["prompt"]) == json.loads(layout(0))

    @pytest.mark.parametrize("cut", range(1, 12))
    def test_wherever_an_escape_is_cut_nothing_of_it_is_left(self, cut):
        whole = json.dumps({"reply": 'One.\n\n<macro name="krea.cat">a "b" c'})
        assert mc_plus.calls(mc_plus.unwrapped(whole[:-cut]))[0]["name"] == "krea.cat"
        assert not mc_plus.unwrapped(whole[:-cut]).endswith("\\")

    def test_a_layout_with_plain_quotes_in_a_call_with_escaped_ones_is_left_whole(self):
        one = f'<macro name=\\"krea.cat\\">{layout(1)}</macro>'
        text = mc_plus.unwrapped(f"Two.\\n\\n{one}\\n\\n{one}")
        assert text == "\n\n".join(["Two."] + [
            f'<macro name="krea.cat">{layout(1)}</macro>'] * 2)

    def test_words_beside_the_calls_are_kept(self):
        text = json.dumps({"words": "Here is your cat.", "call": '<macro name="krea.cat">a cat</macro>'})
        assert mc_plus.unwrapped(text) == ('Here is your cat.\n\n'
                                           '<macro name="krea.cat">a cat</macro>')

    def test_words_that_open_with_a_quotation_mark_are_no_json(self):
        escaped = json.dumps(reply(2))[1:-1]
        text = mc_plus.unwrapped('"Sure," she said, "right away."\n' + escaped)
        assert len(mc_plus.calls(text)) == 2 and text.startswith('"Sure," she said')

    @pytest.mark.parametrize("text", [
        reply(), "", "No call here, \\n and \\\" as typed.",
        json.dumps({"reply": "words and no call at all"}),
        '<macro name="krea.cat">a sign that says \\"hello\\"</macro>'])
    def test_any_other_reply_is_as_it_was(self, text):
        assert mc_plus.unwrapped(text) == text

    def test_its_calls_run_and_the_thread_keeps_it_as_words(self, plus, monkeypatch, lines):
        macro("krea.cat")
        wrapped = json.dumps({"reply": reply()})
        monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter([
            sessions.Event(sessions.CHUNK, wrapped), sessions.Event(sessions.DONE, wrapped)]))
        send(plus, "@krea.cat three cats")
        last = snapshot(plus)["messages"][-1]
        made = [jobs.get(job_id) for job_id in last["plus_jobs"]]
        assert [job["macro"] for job in made] == ["krea.cat"] * 3
        assert [json.loads(job["draft"])["caption"] for job in made] == [
            'cat 0, "Tom"', 'cat 1, "Tom"', 'cat 2, "Tom"']
        assert current(plus).messages[-1].text.startswith("Here they are 🐈.\n\n<macro name=")
        assert any("was written inside JSON" in line for line in lines)

    @pytest.mark.parametrize("recipe,posed", [("", False), (deep.CHECK, False), ("", True)])
    def test_after_its_questions_the_model_is_told_to_write_it_plainly(self, recipe, posed):
        assert deep.answer_words(recipe, posed=posed).endswith(deep.AS_A_REPLY)

    @pytest.mark.parametrize("recipe", [deep.LAYOUT, *deep.SPATIAL_RECIPES])
    def test_a_recipe_that_wants_words_alone_offers_no_call(self, recipe):
        assert "<macro" not in deep.answer_words(recipe, layout=True)


# ------------------------------------------------------ what llama-server refused --

FULL = {"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 16511,
                  "n_ctx": 16384, "message": "request (16511 tokens) exceeds the available "
                                             "context size (16384 tokens), try increasing it"}}


@pytest.fixture
def refusing():
    """A real server on this machine that refuses every request with ``said``."""
    held = {"said": json.dumps(FULL), "code": 400}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = held["said"].encode()
            self.send_response(held["code"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    held["url"] = f"http://127.0.0.1:{server.server_address[1]}"
    yield held
    server.shutdown()
    server.server_close()


def asked(url, kind):
    if kind == "plain":
        return LlamaClient(url, "key").stream_chat([{"role": "user", "content": "x"}], 8, 1, print)
    client = slots.client(url, "key", {}, None)
    return client._streamed_to({}, {}, [], print, None, None, None, None)


class TestWhatLlamaServerRefused:
    @pytest.mark.parametrize("kind", ["plain", "saving"])
    def test_a_prompt_over_the_context_says_so_with_what_to_do(self, refusing, kind):
        with pytest.raises(PromptRefused) as refusal:
            asked(refusing["url"], kind)
        assert str(refusal.value) == (
            "this conversation is 16,511 tokens and the model's context is 16,384; raise the "
            "context in LLM Studio → Setup")

    def test_the_kind_alone_is_enough(self, refusing):
        refusing["said"] = json.dumps({"error": dict(FULL["error"], message="too long")})
        with pytest.raises(PromptRefused) as refusal:
            asked(refusing["url"], "plain")
        assert (refusal.value.tokens, refusal.value.context) == (16511, 16384)

    @pytest.mark.parametrize("kind", ["plain", "saving"])
    def test_any_other_refusal_is_in_its_own_words(self, refusing, kind):
        refusing.update(said=json.dumps({"error": {"message": "Failed to load image"}}), code=500)
        with pytest.raises(httpx.HTTPStatusError) as refusal:
            asked(refusing["url"], kind)
        assert str(refusal.value) == "llama-server answered 500: Failed to load image"
        assert refusal.value.response.status_code == 500

    @pytest.mark.parametrize("said", ["", "<html>", "[]", "{}"])
    def test_one_that_says_nothing_readable_is_as_httpx_says_it(self, refusing, said):
        refusing["said"] = said
        with pytest.raises(httpx.HTTPStatusError) as refusal:
            asked(refusing["url"], "plain")
        assert "400 Bad Request" in str(refusal.value)

    def test_an_answer_is_let_through(self):
        assert answered(httpx.Response(200, request=httpx.Request("POST", "http://x"))) is None

    def test_a_question_that_cannot_fit_is_not_asked_twice(self, plus, monkeypatch):
        macro("krea.cat")
        asked_for = []

        def conversation(request, cancel):
            asked_for.append(request)
            if len(asked_for) > 1:
                yield sessions.Event(sessions.FAILED, "too long", error=PromptRefused(9000, 8192))
                return
            yield sessions.Event(sessions.DONE, "Of course.")

        monkeypatch.setattr(sessions, "conversation", conversation)
        send(plus, "make me a picture of a cat")
        assert len(asked_for) == 2
        assert "(too long)" in snapshot(plus)["messages"][-1]["plus_note"]


# ----------------------------------------------------- your message is no prompt --


class Refining:
    """A reply that calls nothing, then refine passes answered in turn: words, or an error."""

    def __init__(self, monkeypatch, *answers, said="I will make ten of them."):
        self.requests, self.answers, self.said = [], list(answers), said
        monkeypatch.setattr(sessions, "conversation", self.conversation)

    def conversation(self, request, cancel):
        self.requests.append(request)
        answer = self.said if len(self.requests) == 1 else self.answers.pop(0)
        if isinstance(answer, Exception):
            yield sessions.Event(sessions.FAILED, str(answer), error=answer)
        else:
            yield sessions.Event(sessions.DONE, answer)


def refined(conversation, text="@krea.cat give me ten images of a cat"):
    """The refine pass of the call added for the macro the message named."""
    send(conversation, text)
    (job_id,) = snapshot(conversation)["messages"][-1]["plus_jobs"]
    job = jobs._jobs[job_id]
    import mc_plus_macros

    return job, lambda: jobs._refine(job, mc_plus_macros.get(job["macro_id"]), None)


class TestYourMessageIsNoPrompt:
    def test_when_its_prompt_cannot_be_written_it_is_not_run(self, plus, monkeypatch):
        macro("krea.cat")
        model = Refining(monkeypatch, RuntimeError("the model failed"))
        job, refine = refined(plus)
        assert job["yours"]
        with pytest.raises(jobs.Refused) as refusal:
            refine()
        assert str(refusal.value) == ("Its prompt could not be written, so it was not run: the "
                                      "model failed. Again tries it once more.")
        assert len(model.requests) == 2

    def test_a_draft_the_model_wrote_still_runs_as_written(self, plus, monkeypatch):
        macro("krea.cat")
        Refining(monkeypatch, RuntimeError("the model failed"))
        job, refine = refined(plus)
        job["yours"] = False
        assert refine() == (job["draft"], "the model failed")

    def test_a_reply_that_fills_the_context_is_left_out_and_it_is_asked_again(
            self, plus, monkeypatch, lines):
        macro("krea.cat")
        model = Refining(monkeypatch, PromptRefused(22626, 16384), "a ginger cat on a sill")
        job, refine = refined(plus)
        assert refine() == ("a ginger cat on a sill", "")
        first, again = model.requests[1:]
        words = [str(message["content"]) for message in first.messages]
        fewer = [str(message["content"]) for message in again.messages]
        assert any("I will make ten of them." in said for said in words)
        assert not any("I will make ten of them." in said for said in fewer)
        assert any("give me ten images" in said for said in fewer[:-1])
        assert fewer[-1] == words[-1]
        assert any("its reply fills the context" in line for line in lines)

    def test_when_it_does_not_fit_even_so_its_card_says_what_to_raise(self, plus, monkeypatch):
        macro("krea.cat")
        Refining(monkeypatch, PromptRefused(22626, 16384), PromptRefused(17000, 16384))
        job, refine = refined(plus)
        with pytest.raises(jobs.Refused) as refusal:
            refine()
        assert "17,000 tokens" in str(refusal.value) and "raise the context" in str(refusal.value)

    def test_another_failure_is_not_asked_again(self, plus, monkeypatch):
        macro("krea.cat")
        model = Refining(monkeypatch, RuntimeError("no"), "never")
        with pytest.raises(jobs.Refused):
            refined(plus)[1]()
        assert model.answers == ["never"]
