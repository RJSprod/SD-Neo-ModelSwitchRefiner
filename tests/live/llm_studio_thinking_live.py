"""A reply's thinking in LLM Studio's Conversation tab, on a real Gradio 4.40 page.

The ask (2026-12-08): "Want to see what it's thinking. So it should be in a
subtle, maybe like within its own outline box that is within the paragraphs of
response. It should stand out a little bit and indicate that it's the
thinking. And I should be able to collapse and expand whatever the thoughts
were." And of the box as it was: "Its too hard to tap it. Make it easier tap,
and also, it should stay open when I open it. The box closes while an active
reply is being written."

What only a real page decides:

* Gradio 4.40's Chatbot draws a message's HTML with ``{@html}``, which makes
  every node again whenever the message changes -- and LLM Studio hands it the
  whole transcript with every piece of a reply being written and once more
  after it -- so a ``<details>`` the reader opened came back shut at the next
  piece. The page keeps it (``llm_studio.js``, the thinking's section) by
  setting each new copy open before the browser draws it, from the
  transcript's MutationObserver: one frame drawn shut is a flicker, and this
  counts the frames;
* the box's header is inside Gradio's message button, whose press is Gradio's
  select and LLM Studio's tap that shows the message's actions: a press on the
  header has to be the box's alone;
* the header's height is the stylesheet's, linked after everything Gradio
  draws as Forge links it; the words scroll inside the box once they pass its
  height, following the newest while the reply is written unless the reader
  scrolled them -- a scroll the transcript's own listeners never hear, since a
  ``scroll`` does not bubble.

This builds the panel itself (``mc_llm_chat_panel.build()``) inside
``#mc-llm-studio`` with the real ``javascript/llm_studio.js``,
``javascript/mc_message_editor.js``, ``javascript/mc_text_size.js`` and
``style.css``, in Forge's order, on the host the tests stand in
(``tests/conftest.py``), over a data folder of its own, with a thread of one
exchange. The model is a stand-in that thinks in pieces and then answers a word
at a time; the first reply is held after its first piece until its box has
been pressed, the second once its words overflow the box, until they have been
scrolled. Everything between it and the page is the extension's own.

Run by ``tests/test_llm_studio_thinking_live.py`` in the interpreter
``MC_GRADIO_PYTHON`` names; by hand::

    <venv>/bin/python tests/live/llm_studio_thinking_live.py

With ``MC_LIVE_SHOTS`` naming a folder it leaves screenshots there. It prints
one JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import forge_bundle
from llm_studio_conversation_live import free_port, host, launch_browser
from llm_studio_text_size_live import FRAMES, build, forge_stylesheet

THOUGHT = ("weighing the river against the mill: how fast the water runs in spring, "
           "what the stones weigh, and what the miller would say if he were asked. ")
PIECES = 18
OVERFLOWS_AFTER = 12
"""The second reply is held here, its words past the box's height."""
ANSWER = "The mill, because the river keeps turning it all year."
WORDS = PIECES * (2 + len(THOUGHT.split()))
"""How many words a reply thinks: each piece is "Step N:" and the thought."""

FOLDS = "#mc-llm-chat-transcript details.mc-llm-thinking"

# Every box, as the page shows it.
BOXES = """() => [...document.querySelectorAll('%s')].map((fold) => {
    const head = fold.querySelector('summary'), words = fold.querySelector('.mc-llm-thinking-text');
    const h = head.getBoundingClientRect(), b = fold.getBoundingClientRect();
    return {open: fold.open, live: fold.getAttribute('data-mc-thinking'),
            label: fold.querySelector('.mc-llm-thinking-label').textContent,
            size: fold.querySelector('.mc-llm-thinking-size').textContent,
            head: {top: h.top, left: h.left, right: h.right, bottom: h.bottom, height: h.height},
            box: {left: b.left, right: b.right},
            words: words ? {top: words.scrollTop, height: words.scrollHeight,
                            shown: words.clientHeight} : null};
})""" % FOLDS

# Every frame drawn while this watches, before the browser paints it: how many
# had a box being written, how many of those were shut, how many of any other
# box the reader had opened were shut, and how far each open box being written
# had its words from their end.
WATCH = """() => {
    const seen = window.__seen = {frames: 0, shut: 0, others: 0, others_shut: 0, gaps: [],
                                  overflowed: false, stop: false};
    const step = () => {
        if (seen.stop) return;
        const folds = [...document.querySelectorAll('%s')];
        const live = folds.find((f) => f.getAttribute('data-mc-thinking') === 'live');
        if (live) {
            seen.frames += 1;
            if (!live.open) seen.shut += 1;
            const words = live.querySelector('.mc-llm-thinking-text');
            if (live.open && words) {
                seen.gaps.push(Math.round(words.scrollHeight - words.scrollTop - words.clientHeight));
                if (words.scrollHeight > words.clientHeight + 40) seen.overflowed = true;
            }
        }
        const rows = [...document.querySelectorAll('#mc-llm-chat-transcript .message-row')];
        folds.forEach((f) => {
            if (f === live || !window.__opened) return;
            if (!window.__opened.has(rows.indexOf(f.closest('.message-row')))) return;
            seen.others += 1;
            if (!f.open) seen.others_shut += 1;
        });
        requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
}""" % FOLDS

# The rows whose boxes the reader opened, by their place among the rows.
OPENED = """(places) => { window.__opened = new Set(places); }"""

ROW_OF = """(index) => { const fold = document.querySelectorAll('%s')[index];
    return [...document.querySelectorAll('#mc-llm-chat-transcript .message-row')]
        .indexOf(fold.closest('.message-row')); }""" % FOLDS

ANSWERED = """(count) => {
    const done = document.querySelectorAll('%s[data-mc-thinking="done"]');
    const bots = document.querySelectorAll('#mc-llm-chat-transcript button[data-testid="bot"]');
    const send = document.getElementById('mc-llm-chat-send');
    return done.length >= count && bots[bots.length - 1].textContent.includes('%s')
        && !!send && send.getClientRects().length > 0;
}""" % (FOLDS, ANSWER)

REVEALED = "() => document.querySelectorAll('#mc-llm-chat-transcript .mc-llm-revealed').length"
WANTED = "() => localStorage.getItem('mc-llm:thinking-open')"


def thread() -> str:
    """Ada, with a thread of one exchange."""
    import mc_llm_chat_panel
    import mc_llm_paths
    import mc_llm_state
    from prompt_master.chat.characters import Character
    from prompt_master.chat.history import ASSISTANT, USER, ChatStore

    mc_llm_chat_panel._characters().save(Character(name="Ada", context="Ada, who answers briefly."))
    chats = ChatStore.from_paths(mc_llm_paths.app_paths())
    conversation = chats.new("Ada")
    conversation.title = "the river and the mill"
    conversation.append(USER, "Good morning.")
    conversation.append(ASSISTANT, "Good morning to you.")
    chats.save(conversation)
    mc_llm_state.remember(character="Ada", thread=conversation.identifier)
    return conversation.identifier


def model(first: threading.Event, second: threading.Event) -> dict:
    """A model that thinks in pieces and answers a word at a time: the first
    reply held after its first piece until ``first`` is set, the second after
    ``OVERFLOWS_AFTER`` pieces until ``second`` is."""
    import mc_llm_sessions as sessions

    asked = {"count": 0}

    def answer(request, cancel):
        asked["count"] += 1
        which = asked["count"]

        def reply():
            for step in range(PIECES):
                time.sleep(0.12)
                yield sessions.Event(sessions.THINKING, f"Step {step + 1}: {THOUGHT}")
                if which == 1 and step == 0:
                    first.wait(60)
                if which == 2 and step == OVERFLOWS_AFTER - 1:
                    second.wait(60)
            for piece in ANSWER.split(" "):
                time.sleep(0.12)
                yield sessions.Event(sessions.CHUNK, piece + " ")
            yield sessions.Event(sessions.DONE, ANSWER)
        return reply()

    sessions.conversation = answer
    return asked


def main() -> int:  # noqa: C901 -- one walk through two replies, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-thinking-live-"))
    host(data)
    thread()
    first, second = threading.Event(), threading.Event()
    asked = model(first, second)
    forge_stylesheet(data)
    demo = build()
    port = free_port()
    app, _url, _share = demo.launch(server_name="127.0.0.1", server_port=port,
                                    prevent_thread_lock=True, quiet=True, show_api=False,
                                    share=False, allowed_paths=[str(data)])
    bundle = forge_bundle.install(app)
    url = f"http://127.0.0.1:{port}/"
    shots = os.environ.get("MC_LIVE_SHOTS", "").strip()
    found: dict = {"bundle": bundle}
    errors: list = []

    def shoot(page, name: str) -> None:
        if shots:
            Path(shots).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(shots) / f"thinking-{bundle}-{name}.png"))

    def ready(page) -> None:
        page.wait_for_selector('#mc-llm-chat-transcript button[data-testid="bot"]', timeout=30000)
        page.wait_for_function("() => [...document.styleSheets].some((sheet) => (sheet.href || '')"
                               ".includes('style.css') && sheet.cssRules.length > 100)", timeout=15000)
        page.evaluate(FRAMES, 4)

    def send(page, words: str) -> None:
        page.fill("#mc-llm-chat-message textarea", words)
        page.click("#mc-llm-chat-send")

    def press_head(page, index: int, end: bool = False) -> dict:
        """A press on the ``index``-th box's header -- at its far end, away
        from its word, when ``end`` -- and where the header was before it."""
        boxes = page.evaluate(BOXES)
        head = boxes[index]["head"]
        x = head["right"] - 8 if end else head["left"] + 16
        page.mouse.click(x, head["top"] + head["height"] / 2)
        page.evaluate(FRAMES, 3)
        return head

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            context = browser.new_context(viewport={"width": 900, "height": 900})
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
            page.on("console", lambda message: errors.append(f"console.{message.type}: {message.text}")
                    if message.type == "error" and "Failed to load resource" not in message.text
                    else None)
            page.goto(url)
            ready(page)
            if bundle == "forge":
                found["forge_bundle_served"] = forge_bundle.served(page)

            # The first reply: its box shows as it thinks, shut -- no box has
            # ever been opened in this browser.
            send(page, "Which matters more, the river or the mill?")
            page.wait_for_selector(FOLDS + '[data-mc-thinking="live"]', timeout=30000)
            page.evaluate(FRAMES, 3)
            found["first_seen"] = page.evaluate(BOXES)
            shoot(page, "1-thinking-shut")

            # A press at the header's far end, away from its word, opens it,
            # and shows no row of the message's actions.
            press_head(page, 0, end=True)
            found["after_press"] = page.evaluate(BOXES)
            found["revealed_after_press"] = page.evaluate(REVEALED)
            found["wanted_after_press"] = page.evaluate(WANTED)
            page.evaluate(OPENED, [page.evaluate(ROW_OF, 0)])
            page.evaluate(WATCH)
            first.set()
            page.wait_for_function(ANSWERED, arg=1, timeout=60000)
            page.evaluate(FRAMES, 6)
            page.evaluate("window.__seen.stop = true")
            found["first_watched"] = page.evaluate(
                "() => Object.assign({}, window.__seen, {gaps: window.__seen.gaps.slice(-40),"
                " counted: window.__seen.gaps.length})")
            found["first_written"] = page.evaluate(BOXES)
            shoot(page, "2-written-open")

            # Shut by a press, which the browser remembers; open again by a
            # press on its label, the header staying where it was under the
            # finger, and remembered too.
            press_head(page, 0)
            found["shut_again"] = page.evaluate(BOXES)
            found["wanted_after_shut"] = page.evaluate(WANTED)
            page.evaluate(
                """() => { const fold = document.querySelector('%s');
                           fold.scrollIntoView({block: 'center'}); }""" % FOLDS)
            page.evaluate(FRAMES, 4)
            before = press_head(page, 0)
            found["opened_in_place"] = {"before": before, "after": page.evaluate(BOXES)[0]}
            found["wanted_after_open"] = page.evaluate(WANTED)

            # The second reply: its box starts open, as the last was left, and
            # the first stays open through every copy of the transcript.
            page.evaluate(OPENED, [page.evaluate(ROW_OF, 0)])
            page.evaluate(WATCH)
            send(page, "And in winter?")
            page.wait_for_function(
                "() => document.querySelectorAll('%s').length >= 2" % FOLDS, timeout=30000)
            page.evaluate(FRAMES, 2)
            found["second_seen"] = page.evaluate(BOXES)[1]
            # Held with its words past the box's height: the reader scrolls
            # them up, and the pieces after it leave them there.
            page.wait_for_function(
                """() => { const fold = document.querySelectorAll('%s')[1];
                           const w = fold && fold.querySelector('.mc-llm-thinking-text');
                           return !!w && w.textContent.includes('Step %d:'); }"""
                % (FOLDS, OVERFLOWS_AFTER), timeout=30000)
            page.evaluate(FRAMES, 3)
            page.evaluate(
                """() => document.querySelectorAll('%s')[1].scrollIntoView({block: 'center'})"""
                % FOLDS)
            page.evaluate(FRAMES, 3)
            words = page.evaluate(
                """() => { const r = document.querySelectorAll('%s')[1]
                           .querySelector('.mc-llm-thinking-text').getBoundingClientRect();
                           return [r.left + r.width / 2, r.top + r.height / 2]; }""" % FOLDS)
            page.mouse.move(*words)
            page.mouse.wheel(0, -160)
            page.wait_for_timeout(250)
            page.evaluate(FRAMES, 3)
            found["scrolled_by_reader"] = page.evaluate(BOXES)[1]["words"]
            second.set()
            page.wait_for_function(ANSWERED, arg=2, timeout=60000)
            page.evaluate(FRAMES, 6)
            page.evaluate("window.__seen.stop = true")
            found["second_watched"] = page.evaluate(
                "() => Object.assign({}, window.__seen, {gaps: window.__seen.gaps.slice(-20),"
                " counted: window.__seen.gaps.length})")
            found["second_written"] = page.evaluate(BOXES)
            shoot(page, "3-second-written")

            # Shut, and the page loaded again: every box drawn shut.
            press_head(page, 1)
            found["wanted_last"] = page.evaluate(WANTED)
            page.reload()
            ready(page)
            # This page's transcript is the one built at its start, as a
            # reloaded WebUI's is until the tab is drawn again: the refresh
            # bridge the page store presses draws the thread as it is now.
            page.evaluate("document.getElementById('mc-llm-chat-refresh-now').click()")
            page.wait_for_function("() => document.querySelectorAll('%s').length >= 2" % FOLDS,
                                   timeout=30000)
            page.evaluate(FRAMES, 3)
            found["after_reload"] = page.evaluate(BOXES)
            found["wanted_after_reload"] = page.evaluate(WANTED)
            shoot(page, "4-reloaded")
            browser.close()
    except Exception:
        errors.append(traceback.format_exc())

    found["asked"] = asked["count"]

    def header_a_button_high(box) -> bool:
        head = (box or {}).get("head") or {}
        edges = (box or {}).get("box") or {}
        return (head.get("height", 0) >= 43.5
                and head.get("left", 0) - edges.get("left", 0) <= 2
                and edges.get("right", 0) - head.get("right", 0) <= 2)

    seen = found.get("first_seen") or [{}]
    pressed = found.get("after_press") or [{}]
    watched = found.get("first_watched") or {}
    written = found.get("first_written") or [{}]
    shut = found.get("shut_again") or [{}]
    in_place = found.get("opened_in_place") or {}
    second_seen = found.get("second_seen") or {}
    second_watched = found.get("second_watched") or {}
    second_written = found.get("second_written") or [{}, {}]
    scrolled = found.get("scrolled_by_reader") or {}
    reloaded = found.get("after_reload") or []
    checks = {
        "a reply's thinking shows in a box of its own as it comes, shut until opened, "
        "and says it is still thinking":
            len(seen) == 1 and seen[0].get("open") is False and seen[0].get("live") == "live"
            and seen[0].get("label") == "Thinking…",
        "the box's header is the whole of its top row and a button's height":
            header_a_button_high(seen[0]),
        "a press at the header's far end opens the box, and shows no row of actions":
            pressed[0].get("open") is True and found.get("revealed_after_press") == 0
            and found.get("wanted_after_press") == "open",
        "the box stays open through every piece of the reply and its completion, "
        "never a frame drawn shut":
            watched.get("frames", 0) >= 20 and watched.get("shut") == 0
            and watched.get("others", 0) >= 3 and watched.get("others_shut") == 0,
        "while open its words follow the newest, scrolling inside the box":
            watched.get("overflowed") is True and watched.get("counted", 0) >= 10
            and max(watched.get("gaps") or [99]) <= 2,
        "written, the box is still open, says Thinking and counts its words":
            len(written) == 1 and written[0].get("open") is True
            and written[0].get("live") == "done" and written[0].get("label") == "Thinking"
            and written[0].get("size") == f"{WORDS:,} words",
        "a press shuts it, and the browser remembers it was shut":
            shut[0].get("open") is False and found.get("wanted_after_shut") == "shut",
        "opened by a press on its word, the header stays where it was under the finger":
            (in_place.get("after") or {}).get("open") is True
            and abs(((in_place.get("after") or {}).get("head") or {}).get("top", 1e9)
                    - (in_place.get("before") or {}).get("top", -1e9)) <= 2
            and found.get("wanted_after_open") == "open",
        "a new reply's box starts open, as the last one was left, and stays open":
            second_seen.get("open") is True and second_seen.get("live") == "live"
            and second_watched.get("frames", 0) >= 20 and second_watched.get("shut") == 0,
        "the box the reader opened on the reply before stays open while the next is written":
            second_watched.get("others", 0) >= 20 and second_watched.get("others_shut") == 0
            and len(second_written) == 2 and second_written[0].get("open") is True,
        "words the reader scrolled up stay where they left them as more come":
            bool(scrolled) and scrolled.get("height", 0) - scrolled.get("top", 0)
            - scrolled.get("shown", 0) > 100
            and abs((second_written[1].get("words") or {}).get("top", -99)
                    - scrolled.get("top", 99)) <= 2,
        "the last box shut, a page loaded again draws every box shut":
            found.get("wanted_last") == "shut" and found.get("wanted_after_reload") == "shut"
            and len(reloaded) == 2 and all(box.get("open") is False for box in reloaded),
        "the model was asked twice": found.get("asked") == 2,
        "no page errors": not errors,
    }
    if bundle == "forge":
        checks["Forge's patched Gradio bundle is the page's"] = bool(found.get("forge_bundle_served"))
    found["checks"] = checks
    found["errors"] = errors
    print(json.dumps(found, indent=1, default=str))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
