"""The @ list's history on the page (mc_plus_history): the likeliest nearest the box.

2026-12-15: "if I type @d and I've been using layout over and over, it should be the first
result closest to the input field in order. This goes for images as well"; "I should be
able to erase that history in the settings menu".

The room is drawn as ``test_plus_page`` draws it, with ``/plus/history`` answered as the
route answers it; ``mcMedia`` is driven on its own page, its server answering ranks.
"""

from __future__ import annotations

from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_settings_page import LAYER, opened, serve_settings, settings

SERVE_HISTORY = """([tools, media]) => {
    window.history_answer = {ok: true, window: 50, tools, media};
    const serve = window.serve;
    window.serve = (m, p, b) => {
        if (p.indexOf("/plus/history") !== 0) return serve(m, p, b);
        if (m === "POST") {
            window.history_answer = {ok: true, window: 50, tools: {}, media: {}};
            return {ok: true, said: "The @ history is cleared."};
        }
        return window.history_answer;
    };
}"""


def drawn(page):
    """The rows as drawn, top to bottom: the bottom is nearest the box."""
    return page.evaluate("$$('.atlist .at-row .at-name').map((n) => n.textContent)")


def typed(page, text, wait=250):
    box = page.locator("#mc-plus-room .input")
    box.click()
    box.press("Control+a")
    box.press("Backspace")
    box.type(text)
    settle(page, wait)


def room(page, tools=None, media=None):
    page.evaluate(SERVE_HISTORY, [tools or {}, media or {}])
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', bbox: false, jobs: {}})")
    settle(page, 150)
    return page


def test_with_no_history_the_likeliest_is_nearest_the_box(page):
    room(page)
    typed(page, "@deepvision")
    rows = drawn(page)
    assert rows[-1] == "@deepvision" and rows[0] == "@deepvision.layout"
    page.keyboard.press("Enter")
    settle(page, 80)
    assert page.locator("#mc-plus-room .input").input_value() == "@deepvision "


def test_the_tool_used_most_is_nearest_the_box_and_enter_takes_it(page):
    room(page, tools={"deepvision.layout": 3 * 51 + 40, "deepvision.zoom": 1 * 51 + 49})
    typed(page, "@d")
    rows = drawn(page)
    assert rows[-2:] == ["@deepvision.zoom", "@deepvision.layout"]
    asked = page.evaluate("requests('GET', '/plus/history').map((c) => c[2])")
    assert asked and "character=Ada" in asked[0] and "thread=t1" in asked[0]
    page.keyboard.press("Enter")
    settle(page, 80)
    assert page.locator("#mc-plus-room .input").input_value() == "@deepvision.layout "


def test_a_macro_used_lately_comes_before_one_that_was_not(page):
    room(page, tools={"ltx.move": 52})
    typed(page, "@")
    rows = drawn(page)
    assert rows[-1] == "@ltx.move"
    assert rows.index("@krea.cat") < rows.index("@ltx.move")


def test_the_history_is_asked_again_after_a_send(page):
    room(page)
    typed(page, "@d")
    before = page.evaluate("requests('GET', '/plus/history').length")
    assert before == 1
    typed(page, "@de")
    assert page.evaluate("requests('GET', '/plus/history').length") == 1, "kept a while"
    page.locator("#mc-plus-room .input").press("Escape")
    page.evaluate("""() => { const box = $('.input'); box.value = 'hello';
        box.dispatchEvent(new Event('input', {bubbles: true})); }""")
    page.locator("#mc-plus-room .input").press("Enter")
    settle(page, 150)
    typed(page, "@d")
    assert page.evaluate("requests('GET', '/plus/history').length") == 2


def test_clear_at_history_takes_two_presses_and_says_so(page):
    opened(page)
    serve_settings(page)
    page.evaluate(SERVE_HISTORY, [{"deepvision.zoom": 60}, {}])
    settings(page)
    clear = LAYER + " .mc-plus-settings-clear"
    assert page.evaluate(f"document.querySelector('{clear}').textContent") == "Clear @ history"
    page.evaluate(f"document.querySelector('{clear}').click()")
    settle(page, 80)
    assert page.evaluate(f"document.querySelector('{clear}').textContent") == "Clear it? Press again"
    assert page.evaluate("requests('POST', '/plus/history').length") == 0
    page.evaluate(f"document.querySelector('{clear}').click()")
    settle(page, 150)
    assert page.evaluate("requests('POST', '/plus/history').map((c) => c[3])") == [{"clear": True}]
    said = page.evaluate(f"(document.querySelector('{LAYER} .mc-sheet-message') || {{}}).textContent")
    assert said == "The @ history is cleared."


def test_pictures_used_most_are_nearest_the_box(page):
    """mcMedia: the rows oldest first, then those this thread used most lately, the most
    used last; an old one used lately is kept though it is past the newest forty."""
    page.set_content("<html><body></body></html>")
    from pathlib import Path

    page.add_script_tag(content=(Path(__file__).resolve().parents[1] / "javascript"
                                 / "mc_media.js").read_text(encoding="utf-8"))
    found = page.evaluate("""() => {
        const items = [];
        for (let n = 50; n >= 1; n -= 1) items.push({name: 'image.' + n, kind: 'image', number: n,
                                                     rank: n === 2 ? 120 : n === 30 ? 60 : 0});
        const kept = mcMedia.matching(items, {word: 'image', number: ''});
        const rows = mcMedia.nearest(kept.slice().reverse()).map((item) => item.name);
        return {count: kept.length, rows};
    }""")
    assert found["count"] == 41, "the newest forty, and the old one used lately"
    assert found["rows"][-2:] == ["image.30", "image.2"]
    assert found["rows"][0] == "image.11" and found["rows"][-3] == "image.50"
