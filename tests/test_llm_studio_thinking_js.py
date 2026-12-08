"""A reply's thinking in LLM Studio's transcript, kept as the reader left it (javascript/llm_studio.js).

2026-12-08: "Its too hard to tap it. Make it easier tap, and also, it should
stay open when I open it. The box closes while an active reply is being
written." Run for real in Chromium, on a transcript in Gradio 4.40's shape --
``div.message-row > div.flex-wrap > div.message > button[data-testid]`` -- whose
messages are drawn again the way Gradio's ``{@html}`` draws them: every node of
a message made anew whenever it changes. The boxes are the ones
``mc_llm_chat_panel._folded_thinking`` draws, the stylesheet the real one.

What is held: a box the reader opened is open in every new copy of it before
the browser draws it, through the reply's completion; a reply's box starts the
way the reader last left one, shut until one is opened, and a reply already
written starts shut; a box at the same place with other words, one being
written again after it was written, or the same reply in another thread (a
branch), starts afresh; a press on the header is the box's alone -- no select of
the message, no row of actions -- and keeps the header under the finger; opened
on a reply being written that the transcript follows, the transcript stays at
its end, docked; the words follow the newest while the reply is written unless
the reader scrolled them, and a reply opened only after it was written is read
from the beginning of its thinking; and the header is a button's height across
the box's whole width. ``tests/live/llm_studio_thinking_live.py`` holds the same
on a real Gradio page.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import mc_llm_chat_panel

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "javascript" / "llm_studio.js"
ORIGIN = "http://llm-studio-thinking.test"

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<style>body { margin: 0; font: 15px sans-serif; }
#scroller { height: 520px; overflow-y: auto; }
.message-row { padding: 6px 12px; }
.message button { display: block; width: 100%; text-align: left; font: inherit;
                  background: none; border: 0; padding: 8px; }
</style>
<style>__STYLE__</style></head><body>
<gradio-app><div id="mc-llm-studio"><div id="mc-llm-chat" class="mc-llm-workspace mc-llm-chat-workspace">
<div id="mc-llm-chat-transcript" class="mc-llm-transcript"><div class="wrapper">
<div id="scroller" class="bubble-wrap"></div></div></div></div></div></gradio-app>
<script>
window.selected = 0;
// Gradio's Chatbot: a row kept for each message, every node inside its button
// made again whenever the transcript is drawn; a click on the button is its
// select.
window.draw = function (rows) {
    const scroller = document.getElementById("scroller");
    rows.forEach(function (row, index) {
        let node = scroller.children[index];
        if (!node) {
            node = document.createElement("div");
            node.className = "message-row " + row.role + "-row";
            node.innerHTML = '<div class="flex-wrap"><div class="message ' + row.role
                + '"><button data-testid="' + row.role + '"></button></div></div>';
            node.querySelector("button").addEventListener("click", function () {
                window.selected += 1;
            });
            scroller.appendChild(node);
        }
        node.querySelector("button").innerHTML = row.html;
    });
    while (scroller.children.length > rows.length) scroller.removeChild(scroller.lastChild);
};
// Drawn inside a frame, and asked in a callback after it in the same frame:
// what the browser is about to paint.
window.drawnAs = function (rows) {
    return new Promise(function (done) {
        requestAnimationFrame(function () { window.draw(rows); });
        requestAnimationFrame(function () { done(window.boxes()); });
    });
};
window.boxes = function () {
    return Array.prototype.map.call(document.querySelectorAll("details.mc-llm-thinking"), function (fold) {
        const head = fold.querySelector("summary"), words = fold.querySelector(".mc-llm-thinking-text");
        const h = head.getBoundingClientRect(), b = fold.getBoundingClientRect();
        return {open: fold.open, live: fold.getAttribute("data-mc-thinking"),
                head: {top: h.top, left: h.left, right: h.right, height: h.height},
                box: {left: b.left, right: b.right},
                border: getComputedStyle(fold).borderTopWidth,
                words: {top: words.scrollTop, height: words.scrollHeight, shown: words.clientHeight}};
    });
};
</script>
<script src="/javascript/llm_studio.js"></script>
</body></html>"""

THOUGHT = ("weighing the river against the mill: how fast the water runs in spring, "
           "what the stones weigh, and what the miller would say if he were asked. ")


def marker(role: str, key: str) -> str:
    return (f'<span class="mc-llm-meta" data-mc-role="{role}" data-mc-versions="1" '
            f'data-mc-active="0" data-mc-key="t1:{key}" hidden></span>')


def reply(key: str, thought: str = "", answer: str = "", live: bool = False) -> dict:
    """A reply as the tab draws it: its marker, its box, its answer."""
    fold = mc_llm_chat_panel._folded_thinking(thought, live=live) if (thought or live) else ""
    return {"role": "bot", "html": marker("assistant", key) + fold + (f"<p>{answer}</p>" if answer else "")}


def mine(key: str, words: str) -> dict:
    return {"role": "user", "html": marker("user", key) + f"<p>{words}</p>"}


def steps(count: int) -> str:
    return "".join(f"Step {n + 1}: {THOUGHT}" for n in range(count))


def branched(rows: list, thread: str) -> list:
    """The same rows as another thread draws them: a branch of this one."""
    return [dict(row, html=row["html"].replace('data-mc-key="t1:', f'data-mc-key="{thread}:'))
            for row in rows]


START = [mine("u0", "Good morning."), reply("a0", answer="Good morning to you."),
         mine("u1", "Which matters more, the river or the mill?")]


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 900, "height": 700})
    tab = context.new_page()
    style = (ROOT / "style.css").read_text(encoding="utf-8")

    def serve(route):
        path = route.request.url[len(ORIGIN):]
        if path == "/":
            route.fulfill(status=200, content_type="text/html", body=PAGE.replace("__STYLE__", style))
        elif path == "/javascript/llm_studio.js":
            route.fulfill(status=200, content_type="text/javascript",
                          body=SCRIPT.read_text(encoding="utf-8"))
        else:
            route.fulfill(status=404, body="")

    tab.route(ORIGIN + "/**", serve)
    tab.goto(ORIGIN + "/")
    tab.wait_for_timeout(30)
    yield tab
    context.close()


def draw(page, rows) -> list:
    """The transcript drawn as Gradio draws it, and its boxes as about to be painted."""
    return page.evaluate("(rows) => window.drawnAs(rows)", rows)


def press(page, index: int, end: bool = True) -> dict:
    """A press on the ``index``-th box's header, at its far end or on its word;
    the header as it was before."""
    head = page.evaluate("() => window.boxes()")[index]["head"]
    x = head["right"] - 8 if end else head["left"] + 16
    page.mouse.click(x, head["top"] + head["height"] / 2)
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => done()))")
    return head


def wanted(page):
    return page.evaluate("() => localStorage.getItem('mc-llm:thinking-open')")


def frames(page, count: int = 3) -> None:
    page.evaluate("""(count) => new Promise((done) => {
        const step = (left) => (left ? requestAnimationFrame(() => step(left - 1)) : done());
        step(count); })""", count)


def docked(page) -> dict:
    """How far the transcript is from its end, and whether Jump to latest shows."""
    return page.evaluate("""() => { const s = document.getElementById('scroller');
        const jump = document.querySelector('.mc-llm-jump');
        return {gap: s.scrollHeight - s.scrollTop - s.clientHeight,
                jump: !!jump && !jump.hidden}; }""")


def test_a_box_opened_stays_open_in_every_copy_before_it_is_drawn(page):
    first = draw(page, START + [reply("a1", steps(1), live=True)])
    press(page, 0)
    opened = page.evaluate("() => window.boxes()")
    copies = [draw(page, START + [reply("a1", steps(count), live=True)]) for count in range(2, 6)]
    answering = draw(page, START + [reply("a1", steps(5), "The mill", live=True)])
    written = draw(page, START + [reply("a1b", steps(5), "The mill, all year.")])

    assert first[0]["open"] is False, "no box has been opened in this browser"
    assert opened[0]["open"] is True and wanted(page) == "open"
    assert [copy[0]["open"] for copy in copies] == [True] * 4
    assert answering[0]["open"] is True
    assert written[0]["open"] is True and written[0]["live"] == "done"


def test_a_new_reply_starts_as_the_last_one_was_left_and_a_written_one_shut(page):
    draw(page, START + [reply("a1", steps(1), live=True)])
    press(page, 0)
    second = START + [reply("a1", steps(3), "The mill.")] + [mine("u2", "And in winter?")]
    opened = draw(page, second + [reply("a2", steps(1), live=True)])
    press(page, 1)
    shut = draw(page, second + [reply("a2", steps(2), "The river.")] + [mine("u3", "Why?")]
                + [reply("a3", steps(1), live=True)])
    page.reload()
    page.wait_for_timeout(30)
    page.evaluate("() => localStorage.setItem('mc-llm:thinking-open', 'open')")
    loaded = draw(page, START + [reply("a1", steps(3), "The mill.")])

    assert opened[1]["open"] is True, "the last box was left open"
    assert shut[2]["open"] is False and wanted(page) == "open", "the press shut it"
    assert loaded[0]["open"] is False, "a reply written before the page drew it starts shut"


def test_another_reply_at_its_place_starts_afresh(page):
    """Other words at the box's place: a message deleted above it. Being
    written again after it was written: Regenerate, Continue."""
    draw(page, START + [reply("a1", steps(2), "The mill.")])
    press(page, 0)
    kept = draw(page, START + [reply("a1", steps(2), "The mill.")])
    other = draw(page, START + [reply("a9", "Something else entirely, " + THOUGHT, "Other.")])
    draw(page, START + [reply("a1", steps(2), "The mill.")])
    press(page, 0)
    page.evaluate("() => localStorage.setItem('mc-llm:thinking-open', 'shut')")
    again = draw(page, START + [reply("a1", steps(1), live=True)])

    assert kept[0]["open"] is True
    assert other[0]["open"] is False
    assert again[0]["open"] is False


def test_a_box_belongs_to_its_thread(page):
    """A branch is another thread with the same replies at the same places:
    its boxes start as a written reply's does, shut, and the first thread's are
    as the reader left them when it is drawn again."""
    rows = START + [reply("a1", steps(2), "The mill.")]
    draw(page, rows)
    press(page, 0)
    branch = draw(page, branched(rows, "t2"))
    back = draw(page, rows)

    assert wanted(page) == "open"
    assert branch[0]["open"] is False
    assert back[0]["open"] is True


def test_a_press_on_the_header_is_the_boxs_alone(page):
    """No select of the message (Gradio's, on its button) and no row of
    actions; a press on the answer still is the message's."""
    draw(page, START + [reply("a1", steps(2), "The mill.")])
    press(page, 0)
    after_head = page.evaluate("() => ({selected: window.selected, "
                               "revealed: document.querySelectorAll('.mc-llm-revealed').length})")
    page.click("#scroller .message-row:last-child p")
    after_answer = page.evaluate("() => window.selected")

    assert after_head == {"selected": 0, "revealed": 0}
    assert after_answer == 1


def test_opened_on_a_written_reply_the_header_stays_under_the_finger(page):
    rows = list(START)
    for index in range(1, 5):
        rows += [reply(f"a{index}", steps(3), "The mill, all year."), mine(f"u{index + 1}", "And?")]
    draw(page, rows)
    # The reader scrolls up to the second reply: a wheel, which is theirs,
    # where a scroll of the page's own would be put back at the end.
    where = page.evaluate("""() => { const s = document.getElementById('scroller').getBoundingClientRect();
        const h = document.querySelectorAll('details.mc-llm-thinking summary')[1].getBoundingClientRect();
        return {x: s.left + s.width / 2, y: s.top + s.height / 2, by: h.top - (s.top + s.height / 2)}; }""")
    page.mouse.move(where["x"], where["y"])
    page.mouse.wheel(0, where["by"])
    page.wait_for_timeout(400)
    before = press(page, 1, end=False)
    after = page.evaluate("() => window.boxes()")[1]

    assert after["open"] is True
    assert abs(after["head"]["top"] - before["top"]) <= 2, (before, after["head"])


def test_opened_on_a_reply_being_written_that_is_followed_the_transcript_stays_at_its_end(page):
    """Docked at the end while a reply is written, the reader opens its box to
    watch the thinking come: the transcript stays at its end, docked, through
    the pieces after it -- not left at the header with the end pushed out of
    sight and Jump to latest showing."""
    rows = list(START)
    for index in range(1, 6):
        rows += [reply(f"a{index}", answer="The mill, all year round. " * 5),
                 mine(f"u{index + 1}", "And?")]
    draw(page, rows + [reply("a9", steps(4), live=True)])
    frames(page)
    before = docked(page)
    press(page, 0)
    page.wait_for_timeout(450)
    opened = dict(docked(page), box=page.evaluate("() => window.boxes()")[0])
    draw(page, rows + [reply("a9", steps(8), live=True)])
    frames(page)
    after = docked(page)

    assert before == {"gap": 0, "jump": False}, "a thread opens at its newest message"
    assert opened["box"]["open"] is True and opened["box"]["live"] == "live"
    assert opened["gap"] <= 2 and opened["jump"] is False, opened
    assert after["gap"] <= 2 and after["jump"] is False, after


def test_its_words_follow_the_newest_unless_the_reader_scrolled_them(page):
    draw(page, START + [reply("a1", steps(1), live=True)])
    press(page, 0)
    followed = draw(page, START + [reply("a1", steps(14), live=True)])
    words = page.evaluate("""() => { const r = document.querySelector('.mc-llm-thinking-text')
        .getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }""")
    page.mouse.move(*words)
    page.mouse.wheel(0, -160)
    page.wait_for_timeout(300)
    scrolled = page.evaluate("() => window.boxes()")[0]["words"]
    held = draw(page, START + [reply("a1", steps(16), live=True)])
    page.evaluate("""() => { const w = document.querySelector('.mc-llm-thinking-text');
        w.scrollTop = w.scrollHeight; }""")
    page.wait_for_timeout(100)
    again = draw(page, START + [reply("a1", steps(18), live=True)])

    end = followed[0]["words"]
    assert end["height"] > end["shown"] + 100, "the words overflow the box"
    assert end["height"] - end["top"] - end["shown"] <= 2, end
    assert scrolled["height"] - scrolled["top"] - scrolled["shown"] > 100, scrolled
    assert abs(held[0]["words"]["top"] - scrolled["top"]) <= 2, (scrolled, held[0]["words"])
    gone = again[0]["words"]
    assert gone["height"] - gone["top"] - gone["shown"] <= 2, "at their end again, followed again"


def test_opened_only_after_it_was_written_a_replys_thinking_is_read_from_its_beginning(page):
    """Shut while the reply was written, its words were followed to their end
    then; opened afterwards, they are read from the start."""
    draw(page, START + [reply("a1", steps(1), live=True)])
    written = draw(page, START + [reply("a1", steps(14), "The mill.")])
    press(page, 0)
    opened = page.evaluate("() => window.boxes()")[0]

    assert written[0]["open"] is False and written[0]["live"] == "done"
    assert opened["open"] is True
    assert opened["words"]["height"] > opened["words"]["shown"] + 100, "the words overflow the box"
    assert opened["words"]["top"] == 0, opened["words"]


def test_the_header_is_a_buttons_height_across_the_whole_box(page):
    found = draw(page, START + [reply("a1", steps(1), live=True)])[0]

    assert found["head"]["height"] >= 43.5, found
    assert found["head"]["left"] - found["box"]["left"] <= 2
    assert found["box"]["right"] - found["head"]["right"] <= 2
    assert found["border"] == "1px", "an outlined box of its own"
