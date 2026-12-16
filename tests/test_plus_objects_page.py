"""Conversation+'s room in Chromium: the @ list going on to your objects folder (docs/28
§37). The room's own page and stand-ins (``test_plus_page``), with the folder served as
``mc_plus_api.objects`` lists it and the Wildcards folder as ``mc_plus_api.wildcards`` does.

2026-12-11, the user's words: "We need the real name and extension for objects", "just
text, picture, and videos", and "the model should not search!" -- so the list is yours,
for writing a name, and nothing of it reaches the model.
"""

from __future__ import annotations

import pytest

from test_plus_page import browser, page, settle  # noqa: F401

ROUTE = "/model-chain/conversation/v2/plus/objects/picture?name="
OBJECTS = [
    {"name": "manual.txt", "kind": "text"},
    {"name": "My Notes v2.txt", "kind": "text"},
    {"name": "cars/cary.png", "kind": "image", "url": ROUTE + "cars%2Fcary.png"},
    {"name": "clip.mp4", "kind": "video", "url": ROUTE + "clip.mp4"},
    {"name": "info.txt", "kind": "text"},
]
NAMES = ["colors", "people/names"]

SERVE = """([objects, names]) => {
    const serve = window.serve;
    window.serve = (method, path, body) => {
        if (method === 'GET' && path === '/plus/objects') return {ok: true, objects: window.objects || objects};
        if (method === 'GET' && path === '/plus/wildcards') return {ok: true, names};
        return serve(method, path, body);
    };
}"""


def rows(page):
    return page.evaluate("$$('.atlist .at-row .at-name').map((n) => n.textContent).reverse()")  # read from the box up: the likeliest first (2026-12-15)


def details(page):
    return page.evaluate("$$('.atlist .at-row').map((r) => (r.querySelector('.at-detail') || {}).textContent || '').reverse()")  # read from the box up: the likeliest first (2026-12-15)


@pytest.fixture()
def room(page):
    page.evaluate(SERVE, [OBJECTS, NAMES])
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', bbox: false, jobs: {}})")
    settle(page, 150)
    return page


def typed(room, text, wait=200):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.press("Control+a")
    box.press("Backspace")
    box.type(text)
    settle(room, wait)
    return box


def test_the_word_goes_on_to_your_files_by_their_full_names(room):
    box = typed(room, "follow @obj", 100)
    assert rows(room) == ["@object."]
    assert details(room) == ["A file from your objects folder"]
    room.keyboard.press("Enter")
    settle(room, 250)
    # No space after it, and the list stays, now with the folder's files.
    assert box.input_value() == "follow @object."
    assert rows(room) == ["@object.manual.txt", "@object.My Notes v2.txt", "@object.cars/cary.png",
                          "@object.clip.mp4", "@object.info.txt", "@object.info.", "@object.wildcard."]
    assert details(room)[:4] == ["Text, read for this reply", "Text, read for this reply",
                                 "A picture, shown for this reply",
                                 "A video's first 20 seconds, shown for this reply"]
    assert not room.evaluate("calls.filter((c) => c[0] === 'send')")


def test_a_file_is_put_in_whole_with_its_own_case_and_its_spaces(room):
    box = typed(room, "read @object.my n")
    # A space ends the word being completed: the list goes.
    assert room.evaluate("$('.atlist').hidden")
    box = typed(room, "read @object.my")
    assert rows(room) == ["@object.My Notes v2.txt"]
    room.keyboard.press("Enter")
    settle(room, 150)
    assert box.input_value() == "read @object.My Notes v2.txt "
    assert room.evaluate("$('.atlist').hidden")


def test_names_that_start_with_it_come_before_names_that_hold_it(room):
    typed(room, "@object.m")
    assert rows(room) == ["@object.manual.txt", "@object.My Notes v2.txt", "@object.clip.mp4"]


def test_a_full_folder_offers_eight_at_a_time(room):
    room.evaluate("window.objects = Array.from({length: 12}, (_, i) => ({name: `note${i}.txt`,"
                  " kind: 'text'}))")
    typed(room, "@object.", 250)
    assert len(rows(room)) == 8 and rows(room)[0] == "@object.note0.txt"


def test_after_the_word_only_your_files_are_offered(page):
    # A macro of yours may hold "object." in its name; after "@object." it is not offered.
    page.evaluate("window.MACROS.push(Object.assign({}, window.MACROS[0],"
                  " {id: 'm000000000003', name: 'moss.object.cat', label: ''}))")
    page.evaluate(SERVE, [OBJECTS, NAMES])
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', bbox: false, jobs: {}})")
    settle(page, 150)
    typed(page, "@moss.o")
    assert rows(page) == ["@moss.object.cat"]
    typed(page, "@object.c", 250)
    assert rows(page) == ["@object.cars/cary.png", "@object.clip.mp4"]


def test_a_picture_and_a_video_show_a_small_copy_of_themselves(room):
    typed(room, "@object.c")
    assert rows(room) == ["@object.cars/cary.png", "@object.clip.mp4"]
    thumbs = room.evaluate("$$('.atlist .at-row').map((r) => { const t = r.querySelector('.at-thumb');"
                           " return t ? t.getAttribute('src') : null; })")
    assert thumbs == [room.evaluate("GIF"), room.evaluate("GIF")]
    asked = room.evaluate("calls.filter((c) => c[0] === 'picture').map((c) => c[1])")
    assert ROUTE + "cars%2Fcary.png" in asked and ROUTE + "clip.mp4" in asked
    # Text has none.
    typed(room, "@object.man")
    assert room.evaluate("$$('.atlist .at-thumb').length") == 0


def test_a_small_copy_that_cannot_be_had_leaves_the_row_without_one(room):
    room.evaluate("(() => { const store = window.fake; const was = store.picture;"
                  " store.picture = (address) => address.indexOf('clip') !== -1"
                  " ? Promise.reject(new Error('gone')) : was.call(store, address); })()")
    typed(room, "@object.c")
    assert room.evaluate("$$('.atlist .at-row').map((r) => !!r.querySelector('.at-thumb')).reverse()") == [True, False]
    assert rows(room) == ["@object.cars/cary.png", "@object.clip.mp4"]


def test_info_goes_on_to_the_pictures_and_videos_whose_settings_make_a_macro(room):
    typed(room, "@object.in")
    assert rows(room)[0] == "@object.info."
    assert details(room)[0] == "A picture's or a video's settings, as a macro"
    room.keyboard.press("Enter")
    settle(room, 250)
    assert rows(room) == ["@object.info.cars/cary.png", "@object.info.clip.mp4", "@object.info.txt"]
    assert details(room)[:2] == ["Its settings, as a macro for this conversation"] * 2
    assert room.evaluate("$$('.atlist .at-row').map((r) => !!r.querySelector('.at-thumb')).reverse()") == [
        True, True, False]
    room.keyboard.press("Enter")
    settle(room, 150)
    assert room.locator("#mc-plus-room .input").input_value() == "@object.info.cars/cary.png "


def test_a_folder_with_no_picture_or_video_offers_no_info(room):
    room.evaluate("window.objects = [{name: 'manual.txt', kind: 'text'}]")
    typed(room, "@object.", 250)
    assert rows(room) == ["@object.manual.txt", "@object.wildcard."]
    typed(room, "@object.i")
    assert "@object.info." not in rows(room)


def test_wildcard_goes_on_to_your_wildcard_files_by_their_file_names(room):
    typed(room, "@object.wi")
    assert rows(room) == ["@object.wildcard."]
    room.keyboard.press("Enter")
    settle(room, 250)
    assert rows(room) == ["@object.wildcard.colors.txt", "@object.wildcard.people/names.txt"]
    typed(room, "@object.wildcard.peo")
    assert rows(room) == ["@object.wildcard.people/names.txt"]
    # Its name written in full, .txt and all, is still offered to be chosen.
    typed(room, "@object.wildcard.colors.txt")
    assert rows(room) == ["@object.wildcard.colors.txt"]
    room.keyboard.press("Enter")
    settle(room, 150)
    assert room.locator("#mc-plus-room .input").input_value() == "@object.wildcard.colors.txt "


def test_the_word_is_offered_with_the_macros_before_the_wildcards(room):
    typed(room, "@", 150)
    listed = rows(room)
    assert listed[:2] == ["@krea.cat", "@ltx.move"]
    assert listed[-2:] == ["@object.", "@wildcard."]


def test_the_folder_is_asked_for_when_the_list_needs_it_and_not_again_while_fresh(room):
    typed(room, "hello")
    assert room.evaluate("requests('GET', '/plus/objects').length") == 0
    typed(room, "@object.", 250)
    typed(room, "@object.c")
    typed(room, "@object.m")
    assert room.evaluate("requests('GET', '/plus/objects').length") == 1


def test_one_request_while_the_folder_is_on_its_way(room):
    room.evaluate("window.hold = '/plus/objects'")
    typed(room, "@object.cl", 150)
    assert room.evaluate("requests('GET', '/plus/objects').length") == 1
    room.evaluate("window.hold = null; window.release()")
    settle(room, 200)
    assert rows(room) == ["@object.clip.mp4"]


def test_a_wildcard_written_after_the_word_asks_nothing_of_the_folder(room):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.fill("@object.wildcard.co")
    settle(room, 250)
    assert rows(room) == ["@object.wildcard.colors.txt"]
    assert room.evaluate("requests('GET', '/plus/objects').length") == 0


def test_a_folder_that_cannot_be_read_offers_only_the_words(room):
    room.evaluate("(() => { const serve = window.serve; window.serve = (method, path, body) =>"
                  " path === '/plus/objects' ? new Error('unreadable') : serve(method, path, body); })()")
    typed(room, "@object.", 250)
    assert rows(room) == ["@object.wildcard."]


def test_a_send_refused_over_an_object_keeps_the_message_and_says_why(room):
    # The server refuses at Send, before anything is stored (mc_plus_objects.plan): an
    # unknown name, a kind switched off, too much of the room. The message stays in its
    # box to be put right, and the sentence is said in amber and in the log.
    said = "There is no “nope.txt” in your objects folder."
    room.evaluate("""(said) => { const store = window.fake; store.submit = function () {
        calls.push(['submit', this.view.draft.text]);
        return Promise.resolve({ok: false, error: {message: said}}); }; }""", said)
    box = typed(room, "read @object.nope.txt for me", 80)
    assert room.evaluate("$('.atlist').hidden")
    box.press("Enter")
    settle(room, 200)
    found = room.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind'),
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1]),
        sent: calls.filter((c) => c[0] === 'submit').map((c) => c[1])})""")
    assert found["sent"] == ["read @object.nope.txt for me"]
    assert found["line"] == said and found["kind"] == "warn"
    assert said in found["logged"]
    assert box.input_value() == "read @object.nope.txt for me"
