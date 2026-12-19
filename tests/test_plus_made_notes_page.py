"""Note what macros make in Conversation+'s ⚙ Settings, on the page (docs/28 §83).

2026-12-19: "yes build it behind the switch, default off". One switch, off as it ships,
after Enhanced deep vision; a press sends ``{"on": true}`` and draws what the route
answers; a route that cannot be read leaves the rest of Settings working.
"""

from __future__ import annotations

from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_settings_page import LAYER, opened, serve_settings, settings

PART = LAYER + " .mc-plus-made-notes"

SERVE = """(on) => {
    window.madeNotes = {on: !!on};
    const serve = window.serve;
    window.serve = (m, p, b) => {
        if (p !== "/plus/made-notes") return serve(m, p, b);
        if (m === "POST") window.madeNotes.on = !!b.on;
        return {ok: true, on: window.madeNotes.on, most: 8};
    };
}"""

SHOWN = """() => {
    const part = document.querySelector('%s');
    const toggle = part.querySelector('.mc-plus-made-notes-switch');
    return {checked: toggle.getAttribute('aria-checked'), role: toggle.getAttribute('role'),
            disabled: toggle.disabled,
            words: part.querySelector('.mc-plus-made-notes-words').textContent,
            head: part.querySelector('.mc-plus-settings-head').textContent,
            note: part.querySelector('.mc-plus-note').textContent};
}""" % PART


def open_settings(page, on=False):
    opened(page)
    serve_settings(page)
    page.evaluate(SERVE, on)
    settings(page)
    page.wait_for_selector(PART + " .mc-plus-made-notes-switch")
    settle(page, 100)


def posted(page):
    return page.evaluate("requests('POST', '/plus/made-notes').map((c) => c[3])")


def test_it_is_off_as_it_ships_and_says_what_it_does(page):
    open_settings(page)
    shown = page.evaluate(SHOWN)
    assert shown["role"] == "switch" and shown["checked"] == "false"
    assert shown["disabled"] is False and shown["words"] == "Off"
    assert shown["head"] == "Note what macros make"
    assert "up to 8" in shown["note"] and "stops when you send" in shown["note"]
    heads = page.evaluate("[...document.querySelectorAll('%s .mc-plus-settings-head')]"
                          ".map((h) => h.textContent)" % LAYER)
    assert heads.index("Note what macros make") == heads.index("Enhanced deep vision") + 1


def test_a_press_turns_it_on_and_another_off(page):
    open_settings(page)
    page.click(PART + " .mc-plus-made-notes-switch")
    settle(page, 100)
    assert posted(page) == [{"on": True}]
    shown = page.evaluate(SHOWN)
    assert shown["checked"] == "true" and shown["words"] == "On for every Conversation+ thread"
    page.click(PART + " .mc-plus-made-notes-switch")
    settle(page, 100)
    assert posted(page) == [{"on": True}, {"on": False}]
    assert page.evaluate(SHOWN)["checked"] == "false"


def test_on_already_it_is_drawn_on(page):
    open_settings(page, on=True)
    assert page.evaluate(SHOWN)["checked"] == "true"


def test_unread_it_says_so_and_the_rest_of_settings_works(page):
    opened(page)
    serve_settings(page)
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) =>
        p === '/plus/made-notes' ? new Error('The conversation is not connected yet.') : serve(m, p, b); }""")
    settings(page)
    settle(page, 150)
    shown = page.evaluate(SHOWN)
    assert shown["words"] == "The conversation is not connected yet." and shown["disabled"] is True
    assert page.evaluate("document.querySelector('%s .mc-sheet-message').hidden" % LAYER) is True
    assert page.locator(LAYER + " .mc-plus-settings-row").count() == 5
