"""A turn to another branch keeps what both show, and full screen leaves the page at rest
(2026-12-29), in Chromium.

"I noticed that switching between sub threads ( from retries and send again ) is very slow";
"It's also very slow to enter and exit the full screen image of a gallery image or reply
image".

The room is ``tests/test_plus_page.py``'s.
"""

from __future__ import annotations

from test_plus_page import browser, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import VIEWER, centre_of, double_tap, run

BRANCH = """() => {
    const here = fake.view.conversation;
    window.threads = {t8: {conversation: {character: "Ada", thread_id: "t8", title: "Cats", revision: 3},
        messages: JSON.parse(JSON.stringify(here.messages.slice(0, 2))).concat([
            {index: 2, role: "user", text: "Now a dog, bigger."},
            {index: 3, role: "assistant", text: "Here is a big dog.", versions: ["Here is a big dog."], active: 0}]),
        threads: [], plus: Object.assign({}, here.plus, {ways: {}})}};
}"""


def talked(page):
    page.evaluate("openPlus()")
    rows = reply_with('<macro name="krea.cat">A cat</macro>', ["j1"])
    rows[0] = dict(rows[0], attachment={"url": "/pic/7", "available": True, "name": "@image.7"})
    rows += [{"index": 2, "role": "user", "text": "Now a dog."},
             {"index": 3, "role": "assistant", "text": "Here is a dog.", "versions": ["Here is a dog."],
              "active": 0}]
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": {"j1": run("j1", 1)}}, rows])
    settle(page, 150)
    page.wait_for_function("!!$('.job-out img[src]')")
    page.evaluate(BRANCH)
    page.evaluate("$$('.bubble').forEach((node, at) => { node.mark = at; })")


def marks(page):
    return page.evaluate("$$('.bubble').map((node) => node.mark === undefined ? null : node.mark)")


def pictures(page):
    return page.evaluate("calls.filter((c) => c[0] === 'picture').length")


def test_what_two_branches_share_stays_as_it_is_drawn(page):
    talked(page)
    before = pictures(page)
    page.evaluate("$('.job-out img').mark = 'made'")
    page.evaluate("fake.select('Ada', 't8')")
    settle(page, 150)
    assert page.evaluate("$$('.bubble .text').map((node) => node.textContent.trim())")[2:] == [
        "Now a dog, bigger.", "Here is a big dog."]
    # The two before the parting are the very bubbles that were there, their pictures and
    # the card in them, and no picture was asked for again.
    assert marks(page) == [0, 1, None, None]
    assert page.evaluate("$('.job-out img').mark") == "made"
    assert pictures(page) == before


def test_a_message_that_reads_the_same_but_has_other_versions_is_drawn_again(page):
    talked(page)
    page.evaluate("""() => { const row = threads.t8.messages[1];
                             row.versions = ["Another", row.text]; row.active = 1; }""")
    page.evaluate("fake.select('Ada', 't8')")
    settle(page, 150)
    assert marks(page)[:2] == [0, None]


def test_the_branches_a_turn_away_are_read_ahead_the_newest_message_first(page):
    page.evaluate("() => { fake.readAhead = (character, threads) => { calls.push(['ahead', character, threads]); }; }")
    talked(page)
    page.evaluate("""() => setPlus(Object.assign({}, fake.view.conversation.plus, {ways: {
        "0": [{own: 0, here: true}, {thread: "t5"}, {thread: "t6"}],
        "3": [{thread: "t7"}, {own: 0, here: true}, {thread: "t8"}]}}), fake.view.conversation.messages)""")
    settle(page, 900)
    assert page.evaluate("calls.filter((c) => c[0] === 'ahead').map((c) => c.slice(1))") == [
        ["Ada", ["t7", "t8", "t5"]]]


REST = """() => Array.from(document.body.children).filter((node) => !node.classList.contains('mc-plus-viewer'))
    .map((node) => [node.id, getComputedStyle(node).contentVisibility, node.getAttribute('style') || ''])"""
WIDTH = "document.querySelector('#mc-plus-holder').offsetWidth"


def opened(page):
    spot = centre_of(page, ".job-frame")
    double_tap(page, spot["x"], spot["y"])
    # The browser's own full screen, by ⛶ (docs/28 §130): only then does the page rest.
    page.wait_for_function(f"!!{VIEWER}")
    box = page.evaluate(f"""() => {{ const r = {VIEWER}.shadowRoot.querySelector('.whole').getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}""")
    page.mouse.click(box["x"], box["y"])
    page.wait_for_function(f"!!{VIEWER} && document.fullscreenElement === {VIEWER}")


def test_the_page_rests_while_a_picture_covers_it_and_is_as_it_was_after(page):
    talked(page)
    before, wide = page.evaluate(REST), page.evaluate(WIDTH)
    place = page.evaluate("[$('.transcript').scrollTop, document.documentElement.scrollHeight]")
    opened(page)
    shown = [row for row in page.evaluate(REST) if row[0] == "mc-plus-holder"]
    assert shown and shown[0][1] == "hidden"
    # Its size is kept, so nothing under the picture scrolls.
    assert page.evaluate("document.documentElement.scrollHeight") == place[1]
    # The browser's full screen gives the window another size: the page keeps its own.
    size = page.viewport_size
    page.set_viewport_size({"width": 1400, "height": 900})
    page.wait_for_timeout(100)
    assert page.evaluate(WIDTH) == wide
    page.set_viewport_size(size)
    page.wait_for_timeout(100)
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER}")
    after = page.evaluate(REST)
    assert [row[:2] for row in after] == [row[:2] for row in before]
    assert not any("content-visibility" in row[2] or "width" in row[2] for row in after)
    page.wait_for_timeout(800)
    assert page.evaluate("$('.transcript').scrollTop") == place[0]


def test_a_window_of_another_size_after_it_is_the_pages_again(page):
    talked(page)
    opened(page)
    page.set_viewport_size({"width": 900, "height": 700})
    page.wait_for_timeout(100)
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER}")
    assert page.evaluate(WIDTH) == 900
