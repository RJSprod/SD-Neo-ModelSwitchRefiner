"""A reply's gallery dragged with the mouse, in Chromium (docs/28 §112).

2026-12-24: "I want the ability to drag to scroll left to right. I should be able to drag
by using my left mouse click to press down and drag left and right. Holding in one place
should still have its current action of attaching to my reply, but dragging will move the
gallery left and right."

The room of ``tests/test_plus_page.py``.
"""

from __future__ import annotations

import pytest

from test_plus_attach_page import ATTACH_FAKES
from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_versions_page import run, shown

STATE = """() => { const row = $('.strip-row'); return {scroll: Math.round(row.scrollLeft),
    room: row.scrollWidth - row.clientWidth, dragging: row.classList.contains('dragging'),
    current: ($('.strip-item.current') || {dataset: {}}).dataset.run || '',
    attached: attachedAll().length,
    details: !!($('.job .job-head') && $('.job .job-head').getClientRects().length),
    viewer: !!document.querySelector('.viewer') || $$('.viewer').length > 0}; }"""


def many(page, count=8):
    page.add_script_tag(content=ATTACH_FAKES)
    ids = [f"j{at}" for at in range(1, count + 1)]
    shown(page, ids, {one: run(one, at) for at, one in enumerate(ids, start=1)})
    page.evaluate("$('.strip-row').scrollLeft = 0")
    settle(page, 500)
    return page.evaluate("""() => { const r = $('.strip-row').getBoundingClientRect();
        return {x: r.left + r.width * 0.75, y: r.top + r.height / 2}; }""")


def drag(page, at, along, steps=8, wait=0):
    page.mouse.move(at["x"], at["y"])
    page.mouse.down()
    page.wait_for_timeout(wait)
    page.mouse.move(at["x"] + along, at["y"] + 4, steps=steps)


def test_a_drag_moves_the_row_by_as_much_and_is_no_tap_and_no_hold(page):
    at = many(page)
    before = page.evaluate(STATE)
    assert before["room"] > 300 and before["scroll"] == 0
    drag(page, at, -200)
    now = page.evaluate(STATE)
    assert now["scroll"] == 200 and now["dragging"]
    # Held where it was dragged to for longer than a hold: still a drag.
    page.wait_for_timeout(700)
    page.mouse.move(at["x"] - 120, at["y"])
    assert page.evaluate(STATE)["scroll"] == 120
    page.mouse.up()
    settle(page, 500)
    after = page.evaluate(STATE)
    assert after["scroll"] == 120 and not after["dragging"]
    assert (after["current"], after["attached"], after["details"], after["viewer"]) == \
        (before["current"], 0, before["details"], before["viewer"])
    # The next tap is a tap.
    page.mouse.click(at["x"], at["y"])
    settle(page, 500)
    assert page.evaluate(STATE)["current"] != before["current"]


def test_one_quick_move_onto_another_tile_is_a_drag_too_and_attaches_nothing(page):
    at = many(page)
    drag(page, at, -260, steps=1)
    page.wait_for_timeout(700)
    page.mouse.up()
    settle(page, 200)
    after = page.evaluate(STATE)
    assert after["scroll"] == 260 and after["attached"] == 0


def test_a_press_held_still_attaches_and_what_follows_moves_nothing(page):
    at = many(page)
    drag(page, at, -200, wait=700)
    now = page.evaluate(STATE)
    assert now["attached"] == 1 and now["scroll"] == 0 and not now["dragging"]
    page.mouse.up()
    settle(page, 500)
    assert page.evaluate(STATE)["attached"] == 1


def test_a_tremble_is_a_tap(page):
    at = many(page)
    before = page.evaluate(STATE)
    drag(page, at, -6)
    page.mouse.up()
    settle(page, 500)
    after = page.evaluate(STATE)
    assert after["current"] != before["current"] and after["scroll"] == 0


def test_a_drag_from_the_space_between_the_pictures_shows_no_details(page):
    at = many(page)
    spot = page.evaluate("""() => { const items = $$('.strip-item').map((one) => one.getBoundingClientRect());
        return {x: items[0].right + (items[1].left - items[0].right) / 2, y: items[0].top + 20}; }""")
    before = page.evaluate(STATE)
    drag(page, spot, -100)
    page.mouse.up()
    settle(page, 400)
    after = page.evaluate(STATE)
    assert after["scroll"] == 100 and after["details"] == before["details"]
    assert at


@pytest.mark.parametrize("button", ["right", "middle"])
def test_only_the_left_button_drags(page, button):
    at = many(page)
    page.mouse.move(at["x"], at["y"])
    page.mouse.down(button=button)
    page.mouse.move(at["x"] - 200, at["y"], steps=5)
    assert not page.evaluate(STATE)["dragging"]
    page.mouse.up(button=button)


def test_a_drag_stops_at_the_ends_and_with_the_windows_focus(page):
    at = many(page)
    drag(page, at, 200)
    assert page.evaluate(STATE)["scroll"] == 0
    page.evaluate("window.dispatchEvent(new Event('blur'))")
    assert not page.evaluate(STATE)["dragging"]
    page.mouse.move(at["x"] - 200, at["y"], steps=3)
    assert page.evaluate(STATE)["scroll"] == 0
    page.mouse.up()


def test_the_browser_never_drags_a_picture_out_of_a_row_that_scrolls(page):
    at = many(page)
    page.evaluate("""() => { window.taken = [];
        $('.strip-row').parentNode.addEventListener('dragstart', (event) => taken.push(event.defaultPrevented)); }""")
    drag(page, at, -200)
    page.mouse.up()
    assert all(page.evaluate("taken"))


def test_a_row_the_reader_dragged_stays_when_a_run_comes(page):
    at = many(page)
    drag(page, at, -60)
    page.mouse.up()
    settle(page, 400)
    ids = [f"j{one}" for one in range(1, 10)]
    shown(page, ids, {one: run(one, place) for place, one in enumerate(ids, start=1)})
    assert page.evaluate(STATE)["scroll"] == 60


def test_a_saves_button_is_its_own_press(page):
    many(page)
    spot = page.evaluate("""() => { const one = $('.strip-item button, .strip-item a');
        if (!one) return null; const r = one.getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    assert spot
    drag(page, spot, -60)
    assert page.evaluate(STATE)["scroll"] == 0
    page.mouse.up()


def test_the_row_is_not_in_the_messages_swipe(page):
    many(page)
    assert page.evaluate("!$('.strip-row').closest('[data-swipe-wired]')")
