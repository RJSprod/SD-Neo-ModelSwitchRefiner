"""A reply is on screen from Send, its words and frames as they are written, and each picture
starts as its prompt is there (2027-01-02, docs/28 §136).

"when i submit a message, i would like for the reply to be populated ahead of time with
placeholder. I should see the text the LLM is writing populate word by word, and the reply
gallery should populate as soon as possible"; "the first image does not start until all ten
image prompts are done being written. it shouldve started right away!"

The calls started as they are written are read with the real conversation service; the page's
questions with the real store under node; the bubble with the real room in Chromium; and, where
FastAPI and uvicorn are installed, all of it together on a server of its own.
"""

from __future__ import annotations

import json
import logging
import re
import socket
import threading
import time
from pathlib import Path

import pytest

import mc_llm_conversation_api as api
import mc_llm_conversation_ops as ops
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_jobs as jobs
from test_assistant_js import run as node
from test_plus_chosen_guides import Model, reply_jobs
from test_plus_conversation import chats, key_of, macro, plus, send, store, thread  # noqa: F401

LAYOUT = json.dumps({"caption": "a cat on a sofa", "items": [
    {"type": "character", "box": [100, 100, 500, 900], "description": "a grey cat"}]})


@pytest.fixture
def apart(monkeypatch):
    monkeypatch.setattr(sessions, "apart_from_images", lambda role="": True)


def write(monkeypatch, plus, calls, message="@krea.cat three cats"):
    """A reply of ``calls`` written word by word: the steps whose picture had started, its
    words there, once each call was closed."""
    started = []
    text = "Here. " + "".join(f"One. {call}\n" for call in calls) + "Done."
    pieces = re.findall(r"\S+\s*", text)
    closes = [index for index, piece in enumerate(pieces) if "</macro>" in piece or "/>" in piece]

    def between(index):
        if index in closes:
            started.append(sorted(job["step"] for job in jobs._jobs.values()
                                  if not job.get(jobs.AWAITING) and not job.get(jobs.DROPPED)))

    Model(monkeypatch, pieces, between=between)
    send(plus, message)
    return started


def call(prompt, attrs=""):
    return f'<macro name="krea.cat"{attrs}>{prompt}</macro>'


class TestACallThatCannotStartIsPassedOver:
    @pytest.fixture(autouse=True)
    def ready(self, plus, apart):
        macro("krea.cat")
        mc_plus.set_state(key_of(plus), bbox=True)

    def test_the_ones_after_it_start_as_they_are_written(self, plus, monkeypatch, caplog):
        caplog.set_level(logging.INFO, "model_chain")
        started = write(monkeypatch, plus, [call(LAYOUT), call("a cat in words"), call(LAYOUT), call(LAYOUT)])
        assert started == [[1], [1], [1, 3], [1, 3, 4]]
        said = [record.getMessage() for record in caplog.records]
        assert any("call 2 of the reply starts once it is written" in line and "BBox" in line for line in said)
        assert any("3 of the reply's 4 call(s) were started" in line for line in said)

    def test_the_saved_reply_keeps_each_in_its_place(self, plus, monkeypatch):
        write(monkeypatch, plus, [call("a cat in words"), call(LAYOUT), call(LAYOUT)])
        kept = [jobs._jobs[job_id] for job_id in reply_jobs(plus)]
        assert [job["step"] for job in kept] == [1, 2, 3]
        assert [bool(job.get(jobs.EARLY)) for job in kept] == [False, True, True]
        assert [bool(job["refine"]) for job in kept] == [True, False, False]
        assert not any(job.get(jobs.DROPPED) for job in kept)

    def test_the_lane_draws_the_ready_ones_first(self, plus, monkeypatch):
        write(monkeypatch, plus, [call("a cat in words"), call(LAYOUT), call(LAYOUT)])
        order = []
        for _ in range(3):
            job = jobs._next(jobs.FORGE)
            order.append(job["step"])
            job["state"] = jobs.DONE
        assert order == [2, 3, 1]

    def test_no_lane_is_held_for_the_next_one_s_words(self, plus, monkeypatch):
        """Each of three in words was set up at its opening, then stopped."""
        write(monkeypatch, plus, [call("one cat"), call("two cats"), call("three cats")])
        assert sum(1 for job in jobs._jobs.values() if job.get(jobs.DROPPED)) == 1


class TestOneThatTakesAnotherCallsPictureHoldsTheRest:
    def test_and_the_log_says_why(self, plus, monkeypatch, apart, caplog):
        caplog.set_level(logging.INFO, "model_chain")
        macro("krea.cat")
        macro("krea.ed", target="img2img", kind="edit")
        started = write(monkeypatch, plus, [
            call("a cat"), '<macro name="krea.ed" picture="@step.1">make it red</macro>', call("a dog")],
            message="@krea.cat and @krea.ed")
        assert started == [[1], [1], [1]]
        assert any("start once it is written: it takes a picture another call makes" in record.getMessage()
                   for record in caplog.records)

    def test_a_video_is_passed_over(self, plus, monkeypatch, apart):
        macro("krea.cat")
        macro("ltx.clip", target="wangp", family="ltx23", kind="video")
        started = write(monkeypatch, plus, ['<macro name="ltx.clip">a cat walks</macro>', call("a cat")],
                        message="@ltx.clip and @krea.cat")
        assert started == [[], [2]]

    def test_one_card_for_both_says_so(self, plus, monkeypatch, caplog):
        caplog.set_level(logging.INFO, "model_chain")
        monkeypatch.setattr(sessions, "apart_from_images", lambda role="": False)
        macro("krea.cat")
        assert write(monkeypatch, plus, [call("a cat"), call("a dog")]) == [[], []]
        said = [record.getMessage() for record in caplog.records if "start once it is written" in record.getMessage()]
        assert len(said) == 1 and "works on the card that draws them" in said[0]


class TestAQuestionIsHeldUntilThereIsSomethingToSay:
    @pytest.fixture
    def asked(self, monkeypatch):
        class Found:
            phase = ops.WAITING
            seq = 3

        monkeypatch.setattr(ops, "get", lambda operation_id: Found if operation_id == "op" else None)
        return Found

    def test_nothing_new_waits_two_seconds_at_most(self, asked):
        assert not api.worth_saying("op", 3, 1.9)
        assert api.worth_saying("op", 3, 2.0)

    @pytest.mark.parametrize("phase", [ops.GENERATING, ops.SAVING, ops.COMPLETED, ops.FAILED])
    def test_words_or_an_end_are_said_at_once(self, asked, phase):
        asked.phase = phase
        assert api.worth_saying("op", 3, 0.0)

    def test_other_news_gathers_for_a_moment(self, asked):
        assert not api.worth_saying("op", 2, 0.1)
        assert api.worth_saying("op", 2, 0.4)

    def test_one_nobody_knows_is_not_asked_after_in_a_storm(self, asked):
        assert not api.worth_saying("other", 0, 0.1)
        assert api.worth_saying("other", 0, 0.4)

    def test_the_page_is_told_the_server_waits(self):
        assert api.bootstrap("p")["waits"] is True


ASKS = """
const waits = [];
const real = window.setTimeout;
const store = new NS.Store();
store.ready = true; store.serverWaits = %s; store.sleeping = true;
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
store.operations.set("op1", {id: "op1", key: NS.conversationKey("Ada", "t1"), phase: "waiting", seq: 7});
const paths = [];
store.request = (path) => { paths.push(path); return %s; };
window.setTimeout = (call, ms) => { waits.push(ms); return 1; };
store.watchOperation();
store._watchTimer = null;
const told = store.pollOperation();
Promise.resolve(told).then(() => console.log(JSON.stringify({waits, paths})));
"""
ANSWER = 'Promise.resolve({operation: {operation_id: "op1", phase: "waiting", operation_seq: 8}})'


class TestThePageAsksAgainAtOnce:
    def test_a_server_that_waits_is_asked_with_what_was_seen(self):
        found = node(ASKS % ("true", ANSWER), sources=("store",))
        assert found["paths"] == ["/operations/op1?seen=7"]
        assert found["waits"][0] == 60 and found["waits"][-1] == 60

    def test_an_older_one_every_two_seconds_as_before(self):
        found = node(ASKS % ("false", ANSWER), sources=("store",))
        assert found["paths"] == ["/operations/op1"]
        assert found["waits"][0] == 2000 and found["waits"][-1] == 2000

    def test_one_that_did_not_answer_is_not_asked_in_a_storm(self):
        found = node(ASKS % ("true", 'Promise.reject(new Error("no"))'), sources=("store",))
        assert found["waits"][-1] == 2000


sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402
from test_plus_page import FAKES, PAGE, SCRIPTS, settle  # noqa: E402

LAST = """() => { const node = $$('.bubble').pop(); const text = node.querySelector('.text');
    return {count: $$('.bubble').length, provisional: node.classList.contains('provisional'),
            reply: node.classList.contains('reply'), words: text.textContent,
            dots: getComputedStyle(text, '::before').content !== 'none'}; }"""
COMING = """(at) => { fake.view.operation = {id: 'op1', terminal: false, targetIndex: at, text: '', phase: 'waiting'};
    fake.announce(); }"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture()
def page(browser):
    made = browser.new_page(viewport={"width": 1000, "height": 760})
    made.route("http://plus.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    made.goto("http://plus.test/")
    for script in SCRIPTS:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=FAKES)
    yield made
    made.close()


class TestTheReplysBubbleIsThereFromSend:
    @pytest.fixture(autouse=True)
    def room(self, page):
        page.evaluate("openPlus()")
        settle(page)
        page.evaluate("setPlus(fake.view.conversation.plus, [{index: 0, role: 'user', text: 'Make a cat.', active: 0}])")
        settle(page)

    def test_empty_until_its_first_word_and_the_same_one_then(self, page):
        page.evaluate(COMING, 1)
        settle(page)
        assert page.evaluate(LAST) == {"count": 2, "provisional": True, "reply": True, "words": "", "dots": True}
        page.evaluate("() => { window.first = $$('.bubble').pop(); fake.view.operation.text = 'Here'; "
                      "fake.view.operation.phase = 'generating'; fake.announce(); }")
        settle(page, 200)
        found = page.evaluate(LAST)
        assert found["words"].strip() == "Here" and not found["dots"]
        assert page.evaluate("$$('.bubble').pop() === window.first")

    def test_one_written_over_another_leaves_that_one_until_its_first_word(self, page):
        page.evaluate("setPlus(fake.view.conversation.plus, [{index: 0, role: 'user', text: 'Make a cat.', active: 0},"
                      "{index: 1, role: 'assistant', text: 'An earlier one.', active: 0, versions: ['x']}])")
        page.evaluate(COMING, 1)
        settle(page)
        found = page.evaluate(LAST)
        assert found["count"] == 2 and found["words"].strip() == "An earlier one." and not found["provisional"]
        # With a message of yours after it, too.
        page.evaluate("setPlus(fake.view.conversation.plus, fake.view.conversation.messages.concat("
                      "[{index: 2, role: 'user', text: 'And a dog.', active: 0}]))")
        settle(page)
        assert page.evaluate("$$('.bubble .text').map((text) => text.textContent.trim())") == [
            "Make a cat.", "An earlier one.", "And a dog."]


class TestAllOfItOnAServer:
    """The real service, store and room, a model that writes a word every 30 ms, and a Forge
    that takes half a second a picture."""

    def test_a_reply_as_it_is_written(self, browser, plus, monkeypatch, apart):
        pytest.importorskip("fastapi")
        uvicorn = pytest.importorskip("uvicorn")
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse
        from PIL import Image

        import mc_plus_api

        macro("krea.cat")
        pieces = ["Here are your cats. "]
        for number in range(3):
            pieces += [f"Number {number}. ", '<macro name="krea.cat">'] + ["word "] * 15 + ["</macro>\n"]
        when = {}

        def conversation(request, cancel):
            if "words" in when:             # What is asked after the reply.
                yield sessions.Event(sessions.DONE, "{}")
                return
            time.sleep(0.5)
            when["words"] = time.monotonic()
            for piece in pieces:
                yield sessions.Event(sessions.CHUNK, piece)
                time.sleep(0.03)
            when["written"] = time.monotonic()
            yield sessions.Event(sessions.DONE, "".join(pieces))

        def forge(job, *rest, seed=None, **named):
            when.setdefault(f"picture {job['step']}", time.monotonic())
            time.sleep(0.5)
            return jobs._keep_outputs(job, [Image.new("RGB", (64, 48), (90, 120, 60))], seed=seed)

        monkeypatch.setattr(sessions, "conversation", conversation)
        monkeypatch.setattr(jobs, "_run_forge", forge)
        lane = threading.Event()

        def draw():
            while not lane.is_set():
                job = jobs._next(jobs.FORGE)
                if job is None:
                    time.sleep(0.02)
                else:
                    jobs._work(job)

        app = FastAPI()
        api.install(None, app)
        monkeypatch.setattr(jobs, "start", lambda: None)
        mc_plus_api.install(None, app)
        scripts = Path(api.__file__).parent / "javascript"
        names = ("markdown", "host", "layout", "store", "", "plus", "studio")
        made = ("<div id='mc-llm-chat-conversation-key'><textarea>" + api._token + "</textarea></div>"
                "<script>window.gradioApp = () => document;"
                "window.onUiLoaded = (call) => document.addEventListener('DOMContentLoaded', call);"
                "window.onAfterUiUpdate = () => {};</script>"
                + "".join("<script>" + (scripts / ("forge_assistant" + (name and "_" + name) + ".js"))
                          .read_text(encoding="utf-8") + "</script>" for name in names))
        app.add_api_route("/", lambda: HTMLResponse(PAGE.replace("</body>", made + "</body>")))
        with socket.socket() as spare:
            spare.bind(("127.0.0.1", 0))
            port = spare.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        for target in (server.run, draw):
            threading.Thread(target=target, daemon=True).start()
        while not server.started:
            time.sleep(0.02)
        page = browser.new_page(viewport={"width": 900, "height": 760})
        try:
            page.goto(f"http://127.0.0.1:{port}/")
            page.wait_for_function("window.forgeAssistant && forgeAssistant.plusStore().ready")
            page.evaluate("([who, thread]) => forgeAssistant.plusStore().select(who, thread)",
                          [plus.character, plus.identifier])
            page.evaluate("window.$$ = (s) => [...document.getElementById('mc-plus-room').shadowRoot.querySelectorAll(s)]")
            page.wait_for_function("$$('.bubble').length === 2")
            page.locator(".composer textarea").fill("@krea.cat three cats")
            sent = time.monotonic()
            page.locator(".composer textarea").press("Enter")
            page.wait_for_function("$$('.bubble.reply.provisional').length === 1", polling=20)
            assert time.monotonic() - sent < 0.5 and "words" not in when, "before a word is written"
            page.wait_for_function("$$('.bubble.provisional .strip-item').length >= 1", polling=20)
            assert time.monotonic() - when["words"] < 0.8 and "written" not in when
            page.wait_for_function("$$('.strip-item').length === 3", polling=20)
            assert when["picture 1"] < when["words"] + 1.0
            page.wait_for_function("$$('.bubble.reply:not(.provisional) .strip-item').length === 3")
            assert when["picture 1"] < when["written"]
        finally:
            lane.set()
            page.close()
            server.should_exit = True
