"""Conversation+'s room in Chromium: the BBox switch in its bar, and the @ list going on
to your wildcards (docs/28 §33 and §34). The room's own page and stand-ins
(``test_plus_page``), with the wildcard names served as the server lists them."""

from __future__ import annotations

import pytest

from test_plus_page import browser, page, settle  # noqa: F401

NAMES = ["cam/lens", "kangles", "light"]

SERVE_NAMES = """(names) => {
    const serve = window.serve;
    window.serve = (method, path, body) => (path === '/plus/wildcards' && method === 'GET'
        ? {ok: true, names} : serve(method, path, body));
}"""


def rows(page):
    return page.evaluate("$$('.atlist .at-row .at-name').map((n) => n.textContent).reverse()")  # read from the box up: the likeliest first (2026-12-15)


def bbox(page, what):
    return page.evaluate(f"(() => {{ const box = $$('.plusbar .switch-input')[1]; return {what}; }})()")


@pytest.fixture()
def room(page):
    page.evaluate(SERVE_NAMES, NAMES)
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', bbox: false, jobs: {}})")
    settle(page, 150)
    return page


def test_the_bbox_switch_is_the_threads_own_and_says_what_it_does(room):
    assert bbox(room, "box.closest('.switch').querySelector('.switch-text').textContent") == "BBox"
    assert "layout" in bbox(room, "box.closest('.switch').title")
    assert bbox(room, "[box.checked, box.disabled, box.getAttribute('aria-checked')]") == [False, False, "false"]
    room.evaluate("$$('.plusbar .switch-input')[1].click()")
    settle(room, 150)
    sent = room.evaluate("requests('POST', '/plus/thread').map((c) => c[3])")
    assert sent == [{"character": "Ada", "thread": "t1", "bbox": True}]
    assert bbox(room, "[box.checked, box.getAttribute('aria-checked')]") == [True, "true"]
    # Ask first is its own switch, untouched.
    assert room.evaluate("$$('.plusbar .switch-input')[0].checked") is False


def test_it_follows_the_thread_it_shows(room):
    room.evaluate("setPlus({on: true, ask_first: false, pin: '', bbox: true, jobs: {}})")
    settle(room, 100)
    assert bbox(room, "box.checked") is True
    room.evaluate("setPlus({on: true, ask_first: false, pin: '', jobs: {}})")
    settle(room, 100)
    # A thread whose answer says nothing of it: off.
    assert bbox(room, "box.checked") is False


def test_it_is_held_while_its_answer_is_on_its_way(room):
    room.evaluate("window.hold = '/plus/thread'")
    room.evaluate("$$('.plusbar .switch-input')[1].click()")
    settle(room, 150)
    assert bbox(room, "[box.checked, box.disabled]") == [True, True]
    room.evaluate("window.hold = ''; window.release()")
    settle(room, 150)
    assert bbox(room, "[box.checked, box.disabled]") == [True, False]


def test_the_at_list_goes_on_to_your_wildcards(room):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("a knight @wil")
    settle(room, 100)
    assert rows(room) == ["@wildcard."]
    room.keyboard.press("Enter")
    settle(room, 200)
    # The word goes on to a name: no space after it, and the list stays with the names.
    assert box.input_value() == "a knight @wildcard."
    assert rows(room) == ["@wildcard.cam/lens", "@wildcard.kangles", "@wildcard.light"]
    box.type("kan")
    settle(room, 100)
    assert rows(room) == ["@wildcard.kangles"]
    box.type("gles")
    settle(room, 100)
    assert rows(room) == ["@wildcard.kangles", "@wildcard.kangles.before", "@wildcard.kangles.after"]
    # The list starts on the likeliest, nearest the box; ↑ goes on to the next.
    room.keyboard.press("ArrowUp")
    room.keyboard.press("Enter")
    settle(room, 100)
    assert box.input_value() == "a knight @wildcard.kangles.before "
    assert room.evaluate("$('.atlist').hidden")
    assert not room.evaluate("calls.filter((c) => c[0] === 'submit')")
    # Asked for once, when the list first needed them.
    assert room.evaluate("requests('GET', '/plus/wildcards').length") == 1


def test_a_folder_and_a_name_held_inside_it(room):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@wildcard.cam/")
    settle(room, 200)
    assert rows(room) == ["@wildcard.cam/lens"]
    box.press("Control+a")
    box.press("Backspace")
    box.type("@wildcard.gle")
    settle(room, 100)
    assert rows(room) == ["@wildcard.kangles"]


def test_the_word_is_offered_with_the_macros_and_after_them(room):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@")
    settle(room, 150)
    listed = rows(room)
    assert listed[:2] == ["@krea.cat", "@ltx.move"]
    assert listed[-1] == "@wildcard."
    box.type("zzz")
    settle(room, 80)
    assert room.evaluate("$('.atlist').hidden")


def test_a_name_and_its_dot_go_on_to_its_places(room):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@wildcard.kangles.")
    settle(room, 200)
    assert rows(room) == ["@wildcard.kangles", "@wildcard.kangles.before", "@wildcard.kangles.after"]


def test_names_that_start_with_it_come_before_those_that_hold_it(room):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@wildcard.l")
    settle(room, 200)
    assert rows(room) == ["@wildcard.light", "@wildcard.cam/lens", "@wildcard.kangles"]


def test_a_file_added_since_is_offered_once_a_while_has_passed(room):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@wildcard.")
    settle(room, 200)
    assert room.evaluate("requests('GET', '/plus/wildcards').length") == 1
    room.evaluate(SERVE_NAMES, NAMES + ["weather"])
    box.type("w")
    settle(room, 100)
    # Within the while, the names it has.
    assert rows(room) == []
    assert room.evaluate("requests('GET', '/plus/wildcards').length") == 1
    room.evaluate("(() => { const real = Date.now.bind(Date); Date.now = () => real() + 20000; })()")
    box.press("Backspace")
    box.type("w")
    settle(room, 200)
    assert rows(room) == ["@wildcard.weather"]
    assert room.evaluate("requests('GET', '/plus/wildcards').length") == 2


MANAGER = """() => {
    window.managerOpened = 0;
    window.mcWildcards = {open() { window.managerOpened += 1; }};
}"""


def test_the_manager_is_the_last_row_after_the_names_and_opens_over_the_room(room):
    room.evaluate(MANAGER)
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("a knight @wildcard.")
    settle(room, 200)
    assert rows(room) == ["@wildcard.cam/lens", "@wildcard.kangles", "@wildcard.light", "Wildcards…"]
    detail = room.evaluate("$$('.atlist .at-row')[0].querySelector('.at-detail').textContent")
    assert detail == "See, add and change your wildcard files"
    assert room.evaluate("$$('.atlist .at-row')[0].classList.contains('manage')")
    # Drawn the other way up, the manager is the row farthest from the box: ↓ from the
    # likeliest goes round to it.
    room.keyboard.press("ArrowDown")
    room.keyboard.press("Enter")
    settle(room, 100)
    assert room.evaluate("window.managerOpened") == 1
    # What is typed stays as it was, and the list is put away.
    assert box.input_value() == "a knight @wildcard."
    assert room.evaluate("$('.atlist').hidden")
    assert not room.evaluate("calls.filter((c) => c[0] === 'submit')")


def test_after_the_manager_the_names_are_asked_for_again(room):
    room.evaluate(MANAGER)
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@wildcard.")
    settle(room, 200)
    assert room.evaluate("requests('GET', '/plus/wildcards').length") == 1
    room.evaluate("$$('.atlist .at-row')[0].click()")
    settle(room, 100)
    assert room.evaluate("window.managerOpened") == 1
    # A file added there is offered at once, not after the while.
    room.evaluate(SERVE_NAMES, NAMES + ["weather"])
    box.type("w")
    settle(room, 200)
    assert room.evaluate("requests('GET', '/plus/wildcards').length") == 2
    assert rows(room) == ["@wildcard.weather", "Wildcards…"]


def test_with_no_files_the_manager_says_so_and_without_it_nothing_is_offered(room):
    room.evaluate(SERVE_NAMES, [])
    room.evaluate(MANAGER)
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@wildcard.")
    settle(room, 200)
    assert rows(room) == ["Wildcards…"]
    detail = room.evaluate("$$('.atlist .at-row')[0].querySelector('.at-detail').textContent")
    assert detail == "Your Wildcards folder has no files yet: add one"
    # Without the manager on the page, no row of it.
    room.evaluate("delete window.mcWildcards")
    box.press("Backspace")
    box.type(".")
    settle(room, 150)
    assert room.evaluate("$('.atlist').hidden")


def test_the_manager_is_never_offered_beside_the_macros(room):
    room.evaluate(MANAGER)
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@")
    settle(room, 150)
    assert "Wildcards…" not in rows(room)
    assert rows(room)[-1] == "@wildcard."


def test_a_page_whose_manager_cannot_open_offers_no_row_of_it(room):
    room.evaluate("window.mcWildcards = {}")
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@wildcard.")
    settle(room, 200)
    assert rows(room) == ["@wildcard.cam/lens", "@wildcard.kangles", "@wildcard.light"]
