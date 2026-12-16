"""@media, @image and @video, and what a character saw, for real in Chromium.

Asked on 2026-12-09: "I need a new tool, something like @media where I can see a
list of media, that way I can choose to insert media from the current conversation
as apart of current reply", and a way to read, edit and delete what the model wrote
down about each video. On 2026-12-10, the list the other way up, as a grid of pictures
with the Clipboard's scrubber, and several chosen in one go: "its should be newest on
bottom, oldest on top. Also option to not only list view, but gallery thumbs with
scrubber style we talk about", "I can upload multiple by attach, or @image to select
from gallery". ``javascript/mc_media.js`` draws the list over a conversation's
box, the "What <character> saw" box under a reply and the library on the pop-over
(``mc_sheet.js``); every request it makes is answered here by this extension's own
Python (``mc_llm_media_api`` over a thread written by ``test_llm_media``'s helpers),
so what is listed, edited and deleted is real.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pytest

import mc_llm_attachments
import mc_llm_media_api as api
import mc_llm_video_descriptions as library

sync_api = pytest.importorskip("playwright.sync_api")
from test_llm_media import (  # noqa: E402,F401  (data is autouse: the thread's folder)
    TIMELINE, data, describe, fake_video, reply, still, thread_with, user)
from test_sheet_layout import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ORIGIN = "http://forge-media.test"
KEY = "the-page-key"

HOST_CSS = """
:root { --background-fill-primary: #0b0f19; --background-fill-secondary: #111827;
        --border-color-primary: #374151; --body-text-color: #e5e7eb;
        --body-text-color-subdued: #9ca3af; --input-background-fill: #1f2937;
        --button-secondary-background-fill: #1f2937; --color-accent: #ff7c00; }
*, ::before, ::after { box-sizing: border-box; }
html, body { margin: 0; }
body { background: #0b0f19; color: #e5e7eb; font: 14px sans-serif; min-height: 2400px; }
.hidden { display: none; }
#panel { margin: 420px 40px 0; width: 460px; }
#panel textarea, #clip textarea { width: 100%; height: 40px; font: inherit; }
#clip { position: fixed; left: 60px; bottom: 24px; width: 520px; height: 56px; overflow: hidden; }
"""

PAGE = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{HOST_CSS}</style>
<link rel="stylesheet" href="/style.css">
</head><body class="dark">
<div id="mc-llm-chat-conversation-key" class="hidden"><textarea>{KEY}</textarea></div>
<div id="panel"><textarea id="box"></textarea></div>
<div id="clip"><textarea id="studio"></textarea></div>
<script>
window.whose = {{character: "Ada", thread: "t1"}};
window.shown = [];
window.mcShown = {{say: (text, kind, where) => window.shown.push([text, kind, where])}};
window.sent = {{keypress: 0, keydown: 0, capture: 0}};
window.chosen = [];
window.blurs = 0;
window.inputs = [];
</script>
<script src="/javascript/mc_sheet.js"></script>
<script src="/javascript/mc_media.js"></script>
<script>
const box = document.getElementById('box');
// The box's own Enter, as Gradio's Textbox and the panel hear it: after the list's.
box.addEventListener('keypress', (event) => {{ if (event.key === 'Enter') window.sent.keypress += 1; }});
box.addEventListener('keydown', (event) => {{ if (event.key === 'Enter') window.sent.keydown += 1; }});
mcMedia.attach(box, {{whose: () => window.whose,
                     chosen: (item, again) => window.chosen.push([item.name, again]),
                     quiet: () => !!window.quiet}});
// And one that comes after the list's, in the same phase: a key the list takes is
// the list's alone.
box.addEventListener('keydown', (event) => {{ if (event.key === 'Enter') window.sent.capture += 1; }}, true);
// What a page that keeps the box's value hears: Gradio's Textbox, the panel's draft.
box.addEventListener('blur', () => {{ window.blurs += 1; }});
box.addEventListener('input', () => {{ window.inputs.push(box.value); }});
mcMedia.attach(document.getElementById('studio'), {{fixed: true, whose: () => window.whose}});
</script>
</body></html>"""

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360f8cfc0000003010100c9fe92ef0000000049454e44ae426082")


class Served:
    """The page, its files, and the conversation's media routes answered by their own
    Python; a path in ``hold`` is kept unanswered."""

    def __init__(self):
        self.asked: list = []
        self.hold: set = set()
        self.held: list = []

    def __call__(self, request_route):
        request = request_route.request
        parts = urllib.parse.urlsplit(request.url)
        path = parts.path
        if path in self.hold:
            self.held.append(request_route)
            return None
        if path == "/":
            return request_route.fulfill(status=200, content_type="text/html", body=PAGE)
        if path == "/style.css":
            return request_route.fulfill(status=200, content_type="text/css",
                                         body=(ROOT / "style.css").read_text(encoding="utf-8"))
        if path.startswith("/javascript/") and (ROOT / path[1:]).is_file():
            return request_route.fulfill(status=200, content_type="text/javascript",
                                         body=(ROOT / path[1:]).read_text(encoding="utf-8"))
        if path.startswith(api.PREFIX):
            return self.media(request_route, request, path, urllib.parse.parse_qs(parts.query))
        return request_route.fulfill(status=404, body="")

    def answer(self, request_route, status, payload):
        request_route.fulfill(status=status, content_type="application/json",
                              body=json.dumps(payload))

    def media(self, request_route, request, path, query):
        self.asked.append((request.method, path, request.headers.get("x-mc-conversation-key")))
        if request.headers.get("x-mc-conversation-key") != KEY:
            return self.answer(request_route, 401, {"ok": False, "error": {
                "code": "auth_required", "message": "Reload the page.", "retryable": False}})
        rest = path[len(api.PREFIX):]
        one = lambda name: (query.get(name) or [""])[0]  # noqa: E731
        if rest.startswith("/attachment/"):
            found = mc_llm_attachments.serving_path(rest[len("/attachment/"):])
            if found is None:
                return request_route.fulfill(status=404, body="")
            return request_route.fulfill(status=200, content_type="image/jpeg",
                                         body=found.read_bytes())
        if rest == "/media":
            return self.answer(request_route, *api.media(one("character"), one("thread")))
        if rest == "/video-descriptions":
            return self.answer(request_route, *api.descriptions(one("character") or None))
        if rest.startswith("/video-descriptions/"):
            entry = urllib.parse.unquote(rest[len("/video-descriptions/"):])
            if entry.endswith("/thumb"):
                found = library.thumb(entry[:-len("/thumb")])
                return request_route.fulfill(status=200 if found else 404,
                                             content_type="image/png",
                                             body=found.read_bytes() if found else b"")
            if request.method == "PUT":
                return self.answer(request_route,
                                   *api.edit(entry, json.loads(request.post_data or "{}")))
            if request.method == "DELETE":
                return self.answer(request_route, *api.delete(entry))
            return self.answer(request_route, *api.description(entry))
        return self.answer(request_route, 404, {"ok": False})


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture
def conversation(data):
    """Ada's thread: a picture, a video she described, then a picture."""
    first, clip, last = still(), fake_video(), still((9, 9, 9))
    sheet = data / "sheet.png"
    sheet.write_bytes(PNG)
    kept = describe(clip, name="beach.mp4", sheet=sheet)
    thread_with([user("a", first), reply(), user("b", clip), reply(), user("c", last), reply()])
    return kept


@pytest.fixture
def page(browser, conversation):
    context = browser.new_context(viewport={"width": 900, "height": 700})
    opened = context.new_page()
    served = Served()
    opened.route(ORIGIN + "/**", served)
    opened.goto(ORIGIN + "/")
    opened.wait_for_function("!!(window.mcSheet && window.mcMedia)")
    yield opened, served, conversation
    context.close()


def type_in(page_, selector, text):
    page_.click(selector)
    page_.keyboard.type(text)


def listed(page_, selector=".mc-media-list"):
    page_.wait_for_function(f"""() => {{
        const list = document.querySelector('{selector}');
        return list && !list.hidden && (list.querySelector('.mc-media-row, .mc-media-note'));
    }}""")
    return page_.evaluate(f"""() => {{
        const list = document.querySelector('{selector}');
        return {{rows: [...list.querySelectorAll('.mc-media-row')].map((row) => ({{
                    name: row.querySelector('.mc-media-name').textContent,
                    detail: (row.querySelector('.mc-media-detail') || {{}}).textContent || '',
                    active: row.classList.contains('mc-media-active'),
                    added: row.getAttribute('aria-selected') === 'true',
                    again: !!row.querySelector('[data-again]'),
                    play: !!row.querySelector('.mc-media-thumb-video .mc-media-thumb')
                        && !!row.querySelector('.mc-media-thumb-play')}})),
                note: (list.querySelector('.mc-media-note') || {{}}).textContent || '',
                library: !!list.querySelector('[data-library]')}};
    }}""")


def shut(page_, selector=".mc-media-list"):
    return page_.evaluate(f"() => {{ const list = document.querySelector('{selector}');"
                          " return !list || list.hidden; }")


def box_state(page_, selector="#box"):
    return page_.evaluate(f"() => {{ const box = document.querySelector('{selector}');"
                          " return {value: box.value, caret: box.selectionStart,"
                          " focused: document.activeElement === box}; }")


class TestTheList:
    def test_at_media_lists_the_threads_pictures_and_videos_oldest_at_the_top(self, page):
        """Translated on 2026-12-10 from newest first: "its should be newest on bottom,
        oldest on top" -- and the newest, next to the box, is the one the keys are on."""
        page_, served, _kept = page
        type_in(page_, "#box", "look at @media")
        found = listed(page_)
        assert [row["name"] for row in found["rows"]] == ["@image.1", "@video.1", "@image.2"]
        assert [row["active"] for row in found["rows"]] == [False, False, True]
        assert [row["added"] for row in found["rows"]] == [False, False, False]
        assert found["rows"][1]["detail"] == "Your video · 20 s, 0:00–0:20 · described"
        assert found["rows"][1]["again"] is True and found["rows"][0]["again"] is False
        # Since 2026-12-10 a video is shown by its first frame, marked ▶.
        assert [row["play"] for row in found["rows"]] == [False, True, False]
        assert found["library"] is True
        page_.wait_for_function("() => [...document.querySelectorAll('.mc-media-thumb')]"
                                ".every((image) => image.src.startsWith('blob:'))")
        assert all(key == KEY for _method, _path, key in served.asked)

    def test_the_ones_used_most_lately_are_nearest_the_box(self, page, monkeypatch):
        """2026-12-15: "If I have @i, It should pull whichever image in that thread I've
        been using the most": under the newest, the keys on it (mc_plus_history)."""
        import mc_plus_history

        monkeypatch.setattr(mc_plus_history, "ranks",
                            lambda key=None: {"tools": {}, "media": {"image.1": 2 * 51 + 3}})
        page_, _served, _kept = page
        type_in(page_, "#box", "look at @media")
        found = listed(page_)
        assert [row["name"] for row in found["rows"]] == ["@video.1", "@image.2", "@image.1"]
        assert [row["active"] for row in found["rows"]] == [False, False, True]

    def test_the_list_is_asked_for_once_as_it_opens(self, page):
        page_, served, _kept = page
        # Three keys that each draw the list: "@image", "@image." and "@image.2".
        type_in(page_, "#box", "@image.2")
        page_.wait_for_function("() => document.querySelectorAll('.mc-media-row').length === 1")
        assert sum(1 for _method, path, _key in served.asked if path.endswith("/media")) == 1, \
            "the list is asked for once as it opens, not again at every key"

    def test_image_and_video_list_one_kind_and_a_number_narrows_it(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@image")
        found = listed(page_)
        assert [row["name"] for row in found["rows"]] == ["@image.1", "@image.2"]
        # Since 2026-12-15 a picture's notes are kept, so its list offers them.
        assert page_.evaluate("() => document.querySelector('[data-library]').dataset.library") \
            == "notes", "a picture's foot is its notes, not what a video was seen to be"
        page_.keyboard.type(".2")
        page_.wait_for_function("() => document.querySelectorAll('.mc-media-row').length === 1")
        assert [row["name"] for row in listed(page_)["rows"]] == ["@image.2"]
        page_.fill("#box", "")
        type_in(page_, "#box", "@video.7")
        assert listed(page_)["note"] == "None with that number."
        page_.fill("#box", "")
        type_in(page_, "#box", "@video")
        assert [row["name"] for row in listed(page_)["rows"]] == ["@video.1"]

    def test_the_keys_choose_and_enter_sends_nothing_while_it_is_open(self, page):
        """Translated on 2026-12-10: the keys start on the newest, at the bottom, and
        up is older ("Up goes to older"); Enter adds and leaves the list open for
        another, and Escape puts it away."""
        page_, _served, _kept = page
        type_in(page_, "#box", "look at @media")
        listed(page_)
        page_.keyboard.press("ArrowUp")
        assert [row["active"] for row in listed(page_)["rows"]] == [False, True, False]
        page_.keyboard.press("ArrowDown")
        page_.keyboard.press("ArrowDown")
        assert [row["active"] for row in listed(page_)["rows"]] == [True, False, False]
        page_.keyboard.press("Enter")
        assert box_state(page_) == {"value": "look at @image.1 ", "caret": 17, "focused": True}
        found = listed(page_)
        assert [row["added"] for row in found["rows"]] == [True, False, False], \
            "open still, the one chosen marked"
        assert page_.evaluate("window.sent") == {"keypress": 0, "keydown": 0, "capture": 0}
        assert page_.evaluate("window.chosen") == [["image.1", False]]
        page_.keyboard.press("Escape")
        assert shut(page_) and box_state(page_)["value"] == "look at @image.1 "
        page_.keyboard.press("Enter")
        assert page_.evaluate("window.sent") == {"keypress": 1, "keydown": 1, "capture": 1}, \
            "with the list shut, Enter is the box's again"

    def test_shift_enter_is_the_boxs_new_line_with_the_list_open(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "look at @media")
        listed(page_)
        page_.keyboard.press("Shift+Enter")
        assert page_.evaluate("window.chosen") == []
        assert box_state(page_)["value"] == "look at @media\n"
        assert shut(page_)

    def test_tab_chooses_and_escape_puts_it_away_leaving_the_words(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@video")
        listed(page_)
        page_.keyboard.press("Escape")
        assert shut(page_) and box_state(page_)["value"] == "@video"
        page_.keyboard.type(".")
        listed(page_)
        page_.keyboard.press("Tab")
        assert box_state(page_) == {"value": "@video.1 ", "caret": 9, "focused": True}

    def test_a_press_chooses_and_the_keyboard_stays_in_the_box(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@media")
        listed(page_)
        page_.click(".mc-media-row >> nth=0")
        assert box_state(page_) == {"value": "@image.1 ", "caret": 9, "focused": True}
        assert page_.evaluate("window.blurs") == 0, "the press never took the keyboard away"
        assert page_.evaluate("window.inputs.slice(-1)") == ["@image.1 "], \
            "the box's own listeners hear the name as typed"

    def test_watch_again_names_the_video_to_be_watched_again(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "what is @video")
        listed(page_)
        page_.click(".mc-media-row [data-again]")
        assert box_state(page_)["value"] == "what is @video.1.again "
        assert page_.evaluate("window.chosen") == [["video.1", True]]

    def test_words_after_the_caret_keep_their_place_and_the_list_stays_shut(self, page):
        """Translated on 2026-12-10: Enter leaves the list open for another; put away,
        it stays shut -- the caret is past the name's space, not after a word."""
        page_, _served, _kept = page
        page_.fill("#box", "see @video more")
        page_.evaluate("() => { const box = document.getElementById('box');"
                       " box.focus(); box.setSelectionRange(10, 10);"
                       " box.dispatchEvent(new Event('input', {bubbles: true})); }")
        listed(page_)
        page_.keyboard.press("Enter")
        assert box_state(page_) == {"value": "see @video.1 more", "caret": 13, "focused": True}
        page_.keyboard.press("Escape")
        page_.evaluate("() => document.getElementById('box')"
                       ".dispatchEvent(new Event('input', {bubbles: true}))")
        page_.wait_for_timeout(200)
        assert shut(page_)

    def test_a_word_inside_another_lists_nothing(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "mail me@media")
        page_.wait_for_timeout(300)
        assert shut(page_)
        found = page_.evaluate("""() => [mcMedia.query('(@video.1'), mcMedia.query('@Video'),
                                        mcMedia.query('x@media'), mcMedia.query('@image.12345'),
                                        mcMedia.query('@media more', 6)]""")
        assert found[0] == {"word": "video", "number": "1", "start": 1, "end": 9}
        assert found[1]["word"] == "video" and found[2] is None and found[3] is None
        assert found[4] == {"word": "media", "number": "", "start": 0, "end": 6}

    def test_a_video_a_macro_made_says_it_has_not_been_shown_yet(self, page):
        page_, _served, _kept = page
        said = page_.evaluate("""() => [
            mcMedia.detail({kind: 'video', label: 'Made by @wan.clip', cut: false}),
            mcMedia.detail({kind: 'video', label: 'Made by @wan.clip', cut: true, seconds: 5,
                            span: '0:00–0:05'}),
            mcMedia.detail({kind: 'image', label: 'Your picture', cut: false})]""")
        assert said == ["Made by @wan.clip · not shown yet", "Made by @wan.clip · 5 s, 0:00–0:05",
                        "Your picture"]
        again = page_.evaluate("""() => {
            const list = new mcMedia.List(document.getElementById('box'), {});
            return [{kind: 'video', name: 'video.2', label: 'Your video', cut: true, described: null},
                    {kind: 'video', name: 'video.1', label: 'Your video', cut: true,
                     described: {id: 'x'}}]
                .map((item, at) => !!list.row(item, at).querySelector('[data-again]'));
        }""")
        assert again == [False, True], "only a video with something written down is watched again"

    def test_a_late_answer_for_another_thread_is_not_drawn(self, page):
        page_, served, _kept = page
        thread_with([user("only this", still((5, 120, 200)))], identifier="t2")
        served.hold.add(f"{api.PREFIX}/media")
        type_in(page_, "#box", "@media")
        page_.wait_for_function("() => true")
        assert len(served.held) == 1
        served.hold.clear()
        page_.evaluate("window.whose = {character: 'Ada', thread: 't2'}")
        page_.keyboard.type(".")
        page_.wait_for_function("() => document.querySelectorAll('.mc-media-row').length === 1")
        served(served.held.pop())
        page_.wait_for_timeout(300)
        assert [row["name"] for row in listed(page_)["rows"]] == ["@image.1"], \
            "the list keeps the thread it is on"

    def test_a_quiet_box_opens_no_list_and_asks_nothing(self, page):
        """Conversation+'s room in Learn's conversation (mc_plus_learn): an @ name there
        is a word asked about, so no list of the thread's pictures opens."""
        page_, served, _kept = page
        thread_with([user("a picture", still((5, 120, 200)))])
        page_.evaluate("window.quiet = true")
        type_in(page_, "#box", "@media")
        page_.wait_for_timeout(250)
        assert shut(page_)
        assert not [path for _method, path, _key in served.asked if path.endswith("/media")]

        page_.evaluate("window.quiet = false")
        page_.keyboard.type(".")
        assert [row["name"] for row in listed(page_)["rows"]] == ["@image.1"]

    def test_a_thread_with_nothing_in_it_says_so(self, page):
        page_, served, _kept = page
        page_.evaluate("window.whose = {character: 'Ada', thread: ''}")
        type_in(page_, "#box", "@media")
        assert listed(page_)["note"] == ("Pictures and videos are listed once this conversation "
                                         "has a message.")
        assert not [path for _method, path, _key in served.asked if path.endswith("/media")]

    def test_on_the_pages_body_over_a_box_that_clips(self, page):
        page_, _served, _kept = page
        type_in(page_, "#studio", "@media")
        listed(page_, ".mc-media-fixed")
        placed = page_.evaluate("""() => {
            const list = document.querySelector('.mc-media-fixed');
            const box = document.getElementById('studio').getBoundingClientRect();
            const rect = list.getBoundingClientRect();
            return {parent: list.parentNode === document.body,
                    position: getComputedStyle(list).position,
                    left: rect.left - box.left, gap: box.top - rect.bottom,
                    top: rect.top, rows: list.querySelectorAll('.mc-media-row').length};
        }""")
        assert placed["parent"] and placed["position"] == "fixed"
        assert placed["left"] == 0 and 0 <= placed["gap"] <= 6 and placed["top"] >= 4
        assert placed["rows"] == 3

    def test_a_list_that_is_not_answered_in_time_says_so(self, browser, conversation):
        context = browser.new_context(viewport={"width": 900, "height": 700})
        page_ = context.new_page()
        page_.clock.install()
        served = Served()
        served.hold.add(f"{api.PREFIX}/media")
        page_.route(ORIGIN + "/**", served)
        page_.goto(ORIGIN + "/")
        page_.wait_for_function("!!(window.mcSheet && window.mcMedia)")
        try:
            type_in(page_, "#box", "@media")
            page_.wait_for_function("() => true")
            assert len(served.held) == 1
            page_.clock.run_for(10_500)
            assert listed(page_)["note"] == "The conversation's pictures were not listed in time."
        finally:
            for held in served.held:
                held.fulfill(status=200, content_type="application/json", body='{"ok": true}')
            context.close()


# --------------------------------------------------------------------------- #
# 2026-12-10: oldest at the top, a grid with the Clipboard's scrubber, several
# chosen in one go ("its should be newest on bottom, oldest on top. Also option to
# not only list view, but gallery thumbs with scrubber style we talk about"; "I can
# upload multiple by attach, or @image to select from gallery").
# --------------------------------------------------------------------------- #

PICTURES = 30


@pytest.fixture
def gallery(data):
    """Ada's thread of thirty pictures, each a different one: more than the list
    shows at once."""
    thread_with([user(str(index), still((10 + index * 7, 60, 250 - index * 6)))
                 for index in range(PICTURES)])


@pytest.fixture
def many(browser, gallery):
    context = browser.new_context(viewport={"width": 900, "height": 700})
    opened = context.new_page()
    served = Served()
    opened.route(ORIGIN + "/**", served)
    opened.goto(ORIGIN + "/")
    opened.wait_for_function("!!(window.mcSheet && window.mcMedia)")
    yield opened, served
    context.close()


ROWS = """(selector) => {
    const list = document.querySelector(selector || '#panel .mc-media-list');
    const scroller = list.querySelector('.mc-media-scroll');
    const view = scroller.getBoundingClientRect();
    const rows = [...scroller.querySelectorAll('.mc-media-row')];
    const active = rows.findIndex((row) => row.classList.contains('mc-media-active'));
    const inView = (row) => { const box = row.getBoundingClientRect();
        return box.top >= view.top - 1 && box.bottom <= view.bottom + 1; };
    return {view: list.dataset.view, names: rows.map((row) => row.querySelector('.mc-media-name').textContent),
            active, activeInView: active >= 0 && inView(rows[active]),
            firstInView: rows.length ? inView(rows[0]) : false,
            added: rows.map((row) => row.getAttribute('aria-selected') === 'true'),
            ticks: rows.map((row) => getComputedStyle(row.querySelector('.mc-media-check')).display !== 'none'),
            scroll: scroller.scrollTop, end: scroller.scrollHeight - scroller.clientHeight,
            multiple: scroller.getAttribute('role') === 'listbox'
                && scroller.getAttribute('aria-multiselectable') === 'true'};
}"""


def rows_of(page_, selector="#panel .mc-media-list"):
    return page_.evaluate(ROWS, selector)


def switch(page_, which):
    page_.click(f".mc-media-view[data-show={which}]")
    page_.wait_for_function(f"() => document.querySelector('#panel .mc-media-list')"
                            f".dataset.view === '{which}'")


SCRUB = """() => {
    const list = document.querySelector('#panel .mc-media-list');
    const scroller = list.querySelector('.mc-media-scroll');
    const bar = list.querySelector('.mc-media-scrubber');
    const handle = bar.querySelector('.mc-media-scrub-handle');
    const label = bar.querySelector('.mc-media-scrub-label');
    const b = bar.getBoundingClientRect(), h = handle.getBoundingClientRect();
    const v = scroller.getBoundingClientRect();
    // Which pictures are in view, counted from the top: those whose middle is.
    const seen = [...scroller.querySelectorAll('.mc-media-row')].map((row, at) => {
        const box = row.getBoundingClientRect(); const middle = (box.top + box.bottom) / 2;
        return middle >= v.top && middle <= v.bottom ? at + 1 : 0; }).filter(Boolean);
    return {shown: !bar.hidden && getComputedStyle(bar).display !== 'none',
            bar: {top: b.top, bottom: b.bottom, height: b.height, x: (b.left + b.right) / 2,
                  right: b.right},
            grid: {right: v.right},
            handle: {top: h.top, bottom: h.bottom, height: h.height},
            scroll: scroller.scrollTop, room: scroller.scrollHeight - scroller.clientHeight,
            share: scroller.clientHeight / scroller.scrollHeight,
            label: label.hidden ? null : label.textContent,
            seen: seen.length ? [seen[0], seen[seen.length - 1]] : [],
            open: !list.hidden, focused: document.activeElement === document.getElementById('box')};
}"""


def scrub_state(page_):
    return page_.evaluate(SCRUB)


def in_grid(page_, words="@image"):
    type_in(page_, "#box", words)
    listed(page_, "#panel .mc-media-list")
    switch(page_, "grid")


class TestTheOrder:
    def test_it_opens_on_the_newest_at_the_bottom_in_view(self, many):
        page_, _served = many
        type_in(page_, "#box", "@image")
        listed(page_)
        found = rows_of(page_)
        assert found["names"] == [f"@image.{number}" for number in range(1, PICTURES + 1)]
        assert found["end"] > 200, "more than the list shows at once"
        assert found["scroll"] == found["end"], "opened at its end"
        assert found["active"] == PICTURES - 1 and found["activeInView"]
        assert not found["firstInView"], "the oldest is the one scrolled away"
        assert found["multiple"], "a list several are chosen from"

    def test_up_goes_to_older_and_the_row_stays_in_view(self, many):
        page_, _served = many
        type_in(page_, "#box", "@image")
        listed(page_)
        for _ in range(12):
            page_.keyboard.press("ArrowUp")
        found = rows_of(page_)
        assert found["active"] == PICTURES - 13 and found["activeInView"]
        assert found["names"][found["active"]] == f"@image.{PICTURES - 12}"
        page_.keyboard.press("ArrowDown")
        assert rows_of(page_)["active"] == PICTURES - 12
        assert box_state(page_)["value"] == "@image", "the keys moved nothing in the box"

    def test_a_narrower_word_opens_on_its_own_newest(self, many):
        page_, _served = many
        type_in(page_, "#box", "@image")
        listed(page_)
        for _ in range(25):
            page_.keyboard.press("ArrowUp")
        assert rows_of(page_)["active"] == 4
        page_.keyboard.type(".1")
        page_.wait_for_function("() => document.querySelectorAll('#panel .mc-media-row').length === 11")
        found = rows_of(page_)
        assert found["names"][0] == "@image.1" and found["names"][-1] == "@image.19"
        assert found["active"] == 10 and found["activeInView"]
        assert found["scroll"] == found["end"] > 0


class TestTheGrid:
    def test_the_switch_draws_a_grid_and_this_browser_keeps_it(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@media")
        listed(page_)
        pressed = ("() => [...document.querySelectorAll('#panel .mc-media-view')]"
                   ".map((b) => [b.textContent, b.getAttribute('aria-pressed')])")
        assert page_.evaluate(pressed) == [["List", "true"], ["Grid", "false"]]
        assert rows_of(page_)["view"] == "list"
        switch(page_, "grid")
        assert page_.evaluate(pressed) == [["List", "false"], ["Grid", "true"]]
        assert page_.evaluate("localStorage.getItem('mc-media:view')") == "grid"
        page_.wait_for_function("() => [...document.querySelectorAll('#panel .mc-media-thumb')]"
                                ".every((image) => image.src.startsWith('blob:') && image.complete)")
        tiles = page_.evaluate("""() => [...document.querySelectorAll('#panel .mc-media-row')].map((row) => {
            const thumb = row.querySelector('.mc-media-thumb').getBoundingClientRect();
            const name = row.querySelector('.mc-media-name').getBoundingClientRect();
            return {name: row.querySelector('.mc-media-name').textContent,
                    square: Math.abs(thumb.width - thumb.height) <= 1 && thumb.width >= 90,
                    under: name.top >= thumb.bottom - 0.5,
                    play: !!row.querySelector('.mc-media-thumb-video .mc-media-thumb')
                        && !!row.querySelector('.mc-media-thumb-play'),
                    detail: getComputedStyle(row.querySelector('.mc-media-detail')).display,
                    title: row.title, top: Math.round(row.getBoundingClientRect().top)}; })""")
        assert [tile["name"] for tile in tiles] == ["@image.1", "@video.1", "@image.2"]
        assert all(tile["square"] and tile["under"] for tile in tiles), tiles
        assert [tile["play"] for tile in tiles] == [False, True, False], "a video's first frame, marked"
        assert {tile["detail"] for tile in tiles} == {"none"}
        assert tiles[1]["title"] == "@video.1 · Your video · 20 s, 0:00–0:20 · described"
        assert len({tile["top"] for tile in tiles}) == 1, "three fit in a row"
        assert box_state(page_)["focused"] and not shut(page_), \
            "the switch kept the keyboard in the box and the list open"
        # Kept by this browser: the next page opens on the grid.
        page_.goto(ORIGIN + "/")
        page_.wait_for_function("!!(window.mcSheet && window.mcMedia)")
        type_in(page_, "#box", "@image")
        listed(page_)
        assert rows_of(page_)["view"] == "grid"
        assert page_.evaluate(pressed) == [["List", "false"], ["Grid", "true"]]
        switch(page_, "list")
        assert page_.evaluate("localStorage.getItem('mc-media:view')") == "list"

    def test_as_many_columns_as_fit_and_opened_on_the_newest(self, many):
        page_, _served = many
        in_grid(page_)
        found = rows_of(page_)
        assert found["names"] == [f"@image.{number}" for number in range(1, PICTURES + 1)]
        tops = page_.evaluate("() => [...document.querySelectorAll('#panel .mc-media-row')]"
                              ".map((row) => Math.round(row.getBoundingClientRect().top))")
        columns = tops.count(tops[0])
        assert columns == 4, "four in a row, on a list 460 pixels wide"
        assert found["active"] == PICTURES - 1 and found["activeInView"]
        assert found["scroll"] == found["end"] > 200

    def test_its_keys_move_by_a_picture_and_by_a_row(self, many):
        page_, _served = many
        in_grid(page_)

        def active():
            return rows_of(page_)["active"]

        # Thirty in rows of four: the last row holds the 29th and the 30th.
        assert active() == 29
        page_.keyboard.press("ArrowLeft")
        assert active() == 28
        page_.keyboard.press("ArrowUp")
        assert active() == 24
        page_.keyboard.press("ArrowRight")
        page_.keyboard.press("ArrowRight")
        assert active() == 26
        page_.keyboard.press("ArrowDown")
        assert active() == 29, "the last row is short of this place: its last picture"
        page_.keyboard.press("ArrowRight")
        page_.keyboard.press("ArrowDown")
        assert active() == 29, "nothing after the newest"
        for _ in range(7):
            page_.keyboard.press("ArrowUp")
        found = rows_of(page_)
        assert found["active"] == 1 and found["activeInView"]
        page_.keyboard.press("ArrowUp")
        assert active() == 1, "nothing above the top row"
        assert box_state(page_) == {"value": "@image", "caret": 6, "focused": True}, \
            "the grid's keys moved nothing in the box"
        assert not shut(page_)
        page_.keyboard.press("Enter")
        assert box_state(page_)["value"] == "@image.2 "
        assert rows_of(page_)["added"][1] is True

    def test_the_keys_the_grid_takes_ask_the_server_nothing(self, browser, conversation):
        """Left and right move the grid, not the caret: their keyup is no move of the
        caret to read the word again by, which would ask for the list again once the
        one kept had gone stale."""
        context = browser.new_context(viewport={"width": 900, "height": 700})
        page_ = context.new_page()
        page_.clock.install()
        served = Served()
        page_.route(ORIGIN + "/**", served)
        page_.goto(ORIGIN + "/")
        page_.wait_for_function("!!(window.mcSheet && window.mcMedia)")
        try:
            in_grid(page_, "@media")
            page_.clock.run_for(5_000)
            page_.keyboard.press("ArrowLeft")
            page_.keyboard.press("ArrowRight")
            page_.wait_for_timeout(100)
            assert sum(1 for _method, path, _key in served.asked if path.endswith("/media")) == 1
            assert rows_of(page_)["active"] == 2
        finally:
            context.close()

    def test_a_keyup_lost_with_the_focus_swallows_no_later_key(self, page):
        page_, _served, _kept = page
        in_grid(page_, "@image")
        # A key the grid took, whose keyup never came: the focus went first.
        page_.evaluate("() => document.getElementById('box').dispatchEvent("
                       "new KeyboardEvent('keydown', {key: 'ArrowLeft', bubbles: true, cancelable: true}))")
        page_.mouse.click(860, 680)
        page_.wait_for_function("() => document.querySelector('#panel .mc-media-list').hidden")
        page_.fill("#box", "@image ")
        page_.keyboard.press("ArrowLeft")
        assert box_state(page_)["caret"] == 6
        page_.wait_for_function("() => !document.querySelector('#panel .mc-media-list').hidden",
                                timeout=3000)

    def test_a_picture_in_the_grid_is_chosen_and_taken_back_out_the_same_way(self, page):
        page_, _served, _kept = page
        in_grid(page_, "look at @media")
        page_.click("#panel .mc-media-row >> nth=0")
        assert box_state(page_)["value"] == "look at @image.1 "
        found = rows_of(page_)
        assert found["added"] == [True, False, False] and found["ticks"] == [True, False, False]
        ringed = page_.evaluate("() => [...document.querySelectorAll('#panel .mc-media-thumb')]"
                                ".map((thumb) => getComputedStyle(thumb).boxShadow !== 'none')")
        assert ringed == [True, False, False]
        tick = page_.evaluate("""() => { const row = document.querySelector('#panel .mc-media-row');
            const thumb = row.querySelector('.mc-media-thumb').getBoundingClientRect();
            const tick = row.querySelector('.mc-media-check').getBoundingClientRect();
            return tick.top >= thumb.top && tick.bottom <= thumb.bottom
                && tick.right <= thumb.right && tick.left >= thumb.left + thumb.width / 2; }""")
        assert tick, "the tick over the picture's top right corner"
        page_.click("#panel .mc-media-row >> nth=0")
        assert box_state(page_)["value"] == "look at "
        assert rows_of(page_)["added"] == [False, False, False]
        page_.click("#panel .mc-media-row [data-again]")
        assert box_state(page_)["value"] == "look at @video.1.again "


class TestTheScrubber:
    def test_only_the_grid_has_it(self, many):
        page_, _served = many
        type_in(page_, "#box", "@image")
        listed(page_)
        assert not scrub_state(page_)["shown"], "the list keeps a plain scroll"
        switch(page_, "grid")
        assert scrub_state(page_)["shown"]
        switch(page_, "list")
        assert not scrub_state(page_)["shown"]

    def test_only_while_the_grid_holds_more_than_it_shows(self, page):
        page_, _served, _kept = page
        in_grid(page_, "@media")
        assert not scrub_state(page_)["shown"], "three pictures: nothing to scrub"

    def test_its_handle_is_the_share_in_view_and_a_drag_moves_the_grid(self, many):
        page_, _served = many
        in_grid(page_)
        start = scrub_state(page_)
        assert start["shown"] and start["room"] > 200
        # Down the grid's right side, over its edge.
        assert abs(start["bar"]["right"] - start["grid"]["right"]) <= 3
        assert abs(start["handle"]["height"] - max(32, start["bar"]["height"] * start["share"])) <= 1.5
        assert abs(start["handle"]["bottom"] - start["bar"]["bottom"]) <= 1.5, "at the newest"
        assert start["label"] is None
        travel = start["bar"]["height"] - start["handle"]["height"]
        x, y = start["bar"]["x"], (start["handle"]["top"] + start["handle"]["bottom"]) / 2
        page_.mouse.move(x, y)
        page_.mouse.down()
        # A finger drifts off the bar as it drags: the bar holds the pointer.
        page_.mouse.move(x - 120, y - 60, steps=6)
        held = scrub_state(page_)
        assert abs(held["scroll"] - round((1 - 60 / travel) * start["room"])) <= 2
        assert held["label"] == f"{held['seen'][0]}–{held['seen'][1]} of {PICTURES}"
        assert held["seen"][1] < PICTURES
        assert held["open"] and held["focused"], "the list open, the keyboard in the box"
        page_.mouse.move(x - 120, y - 60 - travel, steps=4)
        assert scrub_state(page_)["scroll"] == 0
        assert scrub_state(page_)["label"].startswith("1–")
        page_.mouse.up()
        after = scrub_state(page_)
        assert after["label"] is None and after["scroll"] == 0
        assert abs(after["handle"]["top"] - after["bar"]["top"]) <= 1.5

    def test_a_press_on_the_rail_jumps_there(self, many):
        page_, _served = many
        in_grid(page_)
        start = scrub_state(page_)
        x = start["bar"]["x"]
        third = start["bar"]["top"] + start["bar"]["height"] / 3
        page_.mouse.move(x, third)
        page_.mouse.down()
        held = scrub_state(page_)
        assert abs((held["handle"]["top"] + held["handle"]["bottom"]) / 2 - third) <= 2, \
            "the handle's middle comes to the pointer"
        assert 0 < held["scroll"] < start["scroll"]
        assert held["label"] is not None
        page_.mouse.up()
        page_.mouse.click(x, start["bar"]["top"] + 2)
        assert scrub_state(page_)["scroll"] == 0, "at the top of the rail, the oldest"
        assert scrub_state(page_)["open"]


class TestSeveral:
    def test_presses_add_several_and_a_second_press_takes_one_back_out(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "look at @media")
        listed(page_)
        page_.click(".mc-media-row >> nth=0")
        assert box_state(page_) == {"value": "look at @image.1 ", "caret": 17, "focused": True}
        found = rows_of(page_)
        assert found["added"] == [True, False, False] and found["ticks"] == [True, False, False]
        page_.click(".mc-media-row >> nth=2")
        assert box_state(page_) == {"value": "look at @image.1 @image.2 ", "caret": 26,
                                    "focused": True}
        assert rows_of(page_)["added"] == [True, False, True]
        page_.click(".mc-media-row >> nth=0")
        assert box_state(page_) == {"value": "look at @image.2 ", "caret": 17, "focused": True}
        found = rows_of(page_)
        assert found["added"] == [False, False, True] and found["ticks"] == [False, False, True]
        assert not shut(page_)
        assert page_.evaluate("window.inputs") == [
            "l", "lo", "loo", "look", "look ", "look a", "look at", "look at ", "look at @",
            "look at @m", "look at @me", "look at @med", "look at @medi", "look at @media",
            "look at @image.1 ", "look at @image.1 @image.2 ", "look at @image.2 "], \
            "the box's own listeners hear every change"
        assert page_.evaluate("window.chosen") == [["image.1", False], ["image.2", False]]
        assert page_.evaluate("window.blurs") == 0

    def test_enter_adds_and_enter_on_one_added_is_done(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@image")
        listed(page_)
        page_.keyboard.press("Enter")
        assert box_state(page_)["value"] == "@image.2 "
        page_.keyboard.press("ArrowUp")
        page_.keyboard.press("Enter")
        assert box_state(page_)["value"] == "@image.2 @image.1 "
        assert rows_of(page_)["added"] == [True, True]
        page_.keyboard.press("Enter")
        assert shut(page_), "Enter on one added: the choosing is done"
        assert box_state(page_)["value"] == "@image.2 @image.1 ", "and nothing taken back out"
        assert page_.evaluate("window.sent") == {"keypress": 0, "keydown": 0, "capture": 0}
        page_.keyboard.press("Enter")
        assert page_.evaluate("window.sent")["keydown"] == 1

    def test_tab_adds_the_one_it_is_on_and_puts_the_list_away(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@image")
        listed(page_)
        page_.keyboard.press("Enter")
        page_.keyboard.press("Tab")
        assert shut(page_) and box_state(page_)["value"] == "@image.2 ", \
            "on one added, Tab only puts it away"

    def test_typing_on_puts_it_away_and_the_names_stay_marked(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@image")
        listed(page_)
        page_.click(".mc-media-row >> nth=0")
        page_.keyboard.type("and")
        assert shut(page_), "typed on: the choosing is over"
        assert box_state(page_)["value"] == "@image.1 and"
        page_.keyboard.type(" @image")
        found = listed(page_)
        assert [row["added"] for row in found["rows"]] == [True, False], \
            "a name already in the message is marked"
        page_.click(".mc-media-row >> nth=0")
        assert box_state(page_)["value"] == "and @image"
        assert not shut(page_)
        page_.click(".mc-media-row >> nth=1")
        assert box_state(page_)["value"] == "and @image.2 ", "the word, where it still was"
        # With nothing added, the word gone closes it.
        page_.fill("#box", "")
        type_in(page_, "#box", "@image")
        listed(page_)
        page_.keyboard.press("Backspace")
        assert shut(page_)

    def test_a_tap_outside_puts_it_away_and_the_names_stay(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@media")
        listed(page_)
        page_.click(".mc-media-row >> nth=1")
        page_.mouse.click(860, 680)
        page_.wait_for_function("() => document.querySelector('#panel .mc-media-list').hidden")
        assert box_state(page_)["value"] == "@video.1 "

    def test_watch_again_on_a_video_already_named(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@video")
        listed(page_)
        page_.click(".mc-media-row")
        assert box_state(page_)["value"] == "@video.1 "
        page_.click(".mc-media-row [data-again]")
        assert box_state(page_)["value"] == "@video.1.again "
        assert rows_of(page_)["added"] == [True]
        page_.click(".mc-media-row [data-again]")
        assert box_state(page_)["value"] == ""
        assert page_.evaluate("window.chosen") == [["video.1", False], ["video.1", True]]

    def test_on_the_pages_body_too_and_still_over_its_box(self, page):
        page_, _served, _kept = page
        # A box that grows up the window as it fills, as a composer at the
        # window's foot does: the list placed over it follows.
        page_.evaluate("""() => { const studio = document.getElementById('studio');
            const clip = document.getElementById('clip');
            studio.addEventListener('input', () => {
                const tall = studio.value.length > 12;
                clip.style.height = (tall ? 96 : 56) + 'px';
                studio.style.height = (tall ? 80 : 40) + 'px'; }); }""")
        type_in(page_, "#studio", "@media")
        listed(page_, ".mc-media-fixed")
        page_.click(".mc-media-fixed .mc-media-row >> nth=0")
        page_.click(".mc-media-fixed .mc-media-row >> nth=2")
        assert box_state(page_, "#studio")["value"] == "@image.1 @image.2 "
        placed = page_.evaluate("""() => {
            const list = document.querySelector('.mc-media-fixed');
            const box = document.getElementById('studio').getBoundingClientRect();
            return {open: !list.hidden, gap: box.top - list.getBoundingClientRect().bottom}; }""")
        assert placed["open"] and 0 <= placed["gap"] <= 6


class TestTheLibrary:
    def open_library(self, page_):
        type_in(page_, "#box", "@video")
        listed(page_)
        page_.click("[data-library]")
        page_.wait_for_function("() => document.querySelectorAll('.mc-media-entry').length === 1")

    def test_the_lists_foot_opens_every_description_on_the_pop_over(self, page):
        page_, _served, kept = page
        self.open_library(page_)
        found = page_.evaluate("""() => ({
            sheets: mcSheet.state().open,
            chosen: document.querySelector('.mc-media-library-filter select').value,
            name: document.querySelector('.mc-media-entry-name').textContent,
            meta: document.querySelector('.mc-media-entry-meta').textContent,
            preview: document.querySelector('.mc-media-entry-preview').textContent})""")
        assert found["sheets"] == ["video-descriptions"]
        assert found["chosen"] == "Ada" and found["name"] == "beach.mp4"
        assert found["meta"].startswith("by Ada · 0:00–0:20 · ")
        assert found["preview"] == " ".join(TIMELINE.split())
        page_.wait_for_function("() => document.querySelector('.mc-media-entry-thumb')"
                                ".src.startsWith('blob:')")
        assert shut(page_), "the list goes as the library opens"

    def test_it_opens_on_the_characters_own_and_shows_all_when_asked(self, page):
        page_, _served, _kept = page
        describe(fake_video(character="Bea", colour=(200, 200, 10)), character="Bea",
                 text="0:00 a yellow field", name="field.mp4")
        self.open_library(page_)

        def names():
            return page_.evaluate("() => [...document.querySelectorAll('.mc-media-entry-name')]"
                                  ".map((name) => name.textContent)")

        assert names() == ["beach.mp4"]
        page_.select_option(".mc-media-library-filter select", "")
        page_.wait_for_function("() => document.querySelectorAll('.mc-media-entry').length === 2")
        assert sorted(names()) == ["beach.mp4", "field.mp4"]

    def test_an_edit_is_saved_where_it_is_kept(self, page):
        page_, _served, kept = page
        self.open_library(page_)
        page_.click(".mc-media-entry-actions button >> text=Edit")
        page_.wait_for_function("() => mcSheet.state().open.join() === "
                                "'video-descriptions,video-description'")
        assert page_.input_value(".mc-sheet-text") == TIMELINE
        page_.fill(".mc-sheet-text", "0:00 a blue square")
        page_.click(".mc-sheet-done")
        page_.wait_for_function("() => mcSheet.state().open.join() === 'video-descriptions'")
        page_.wait_for_function("() => document.querySelector('.mc-media-entry-preview')"
                                ".textContent === '0:00 a blue square'")
        assert library.get(kept["id"])["text"] == "0:00 a blue square"
        assert library.get(kept["id"])["edited"] is True

    def test_a_delete_takes_two_presses(self, page):
        page_, _served, kept = page
        self.open_library(page_)
        drop = ".mc-media-entry-actions button >> nth=1"
        page_.click(drop)
        assert page_.text_content(drop) == "Delete? Press again"
        assert library.get(kept["id"]) is not None
        page_.click(drop)
        page_.wait_for_function("() => !!document.querySelector('.mc-media-library-empty')")
        assert page_.text_content(".mc-media-library-empty") == \
            "Ada has not described a video yet."
        assert library.get(kept["id"]) is None


class TestWhatTheCharacterSaw:
    def draw(self, page_, kept):
        page_.evaluate("""(saw) => {
            window.changed = 0;
            const fold = mcMedia.sawFold(document, saw, {prefix: 'forge-assistant',
                                                         changed: () => { window.changed += 1; }});
            fold.id = 'fold';
            document.body.appendChild(fold);
        }""", {"id": kept["id"], "character": "Ada", "span": "0:00–0:20", "text": TIMELINE})

    def test_it_is_folded_shut_with_its_words_and_two_actions(self, page):
        page_, _served, kept = page
        self.draw(page_, kept)
        found = page_.evaluate("""() => {
            const fold = document.getElementById('fold');
            return {tag: fold.tagName, open: fold.open, label: fold.querySelector('summary').textContent,
                    text: fold.querySelector('.forge-assistant-saw-text').textContent,
                    buttons: [...fold.querySelectorAll('button')].map((b) => b.textContent)};
        }""")
        assert found == {"tag": "DETAILS", "open": False, "label": "What Ada saw0:00–0:20",
                         "text": TIMELINE, "buttons": ["Edit", "Delete"]}
        assert page_.evaluate("mcMedia.sawFold(document, {id: 'x', text: '  '}, {})") is None

    def test_edit_and_delete_reach_the_library_and_say_so(self, page):
        page_, _served, kept = page
        self.draw(page_, kept)
        page_.evaluate("document.getElementById('fold').open = true")
        page_.click("#fold .forge-assistant-saw-edit")
        page_.wait_for_function("() => mcSheet.state().open.join() === 'video-description'")
        page_.fill(".mc-sheet-text", "0:00 it is green")
        page_.click(".mc-sheet-done")
        page_.wait_for_function("() => window.changed === 1")
        assert library.get(kept["id"])["text"] == "0:00 it is green"
        page_.click("#fold .forge-assistant-saw-delete")
        page_.wait_for_timeout(100)
        assert library.get(kept["id"]) is not None, "one press arms it"
        page_.click("#fold .forge-assistant-saw-delete")
        page_.wait_for_function("() => window.changed === 2")
        assert library.get(kept["id"]) is None

    def test_one_that_cannot_be_saved_is_said_and_logged(self, page):
        page_, served, kept = page
        self.draw(page_, kept)
        library.delete(kept["id"])
        page_.evaluate("document.getElementById('fold').open = true")
        page_.click("#fold .forge-assistant-saw-edit")
        page_.wait_for_function("() => window.shown.length === 1")
        assert page_.evaluate("window.shown") == [[
            "That description is not in the library any more.", "warn",
            "the video descriptions"]]

    def test_a_press_inside_it_is_its_own(self, page):
        page_, _served, kept = page
        self.draw(page_, kept)
        page_.evaluate("window.heard = 0; document.body.addEventListener('click', "
                       "() => { window.heard += 1; })")
        page_.click("#fold summary")
        assert page_.evaluate("document.getElementById('fold').open") is True
        assert page_.evaluate("window.heard") == 0, "a tap on the box is not the bubble's"

    def test_an_edit_that_changed_nothing_saves_nothing(self, page):
        page_, served, kept = page
        self.draw(page_, kept)
        page_.evaluate("document.getElementById('fold').open = true")
        page_.click("#fold .forge-assistant-saw-edit")
        page_.wait_for_function("() => mcSheet.state().open.join() === 'video-description'")
        page_.click(".mc-sheet-done")
        page_.wait_for_function("() => mcSheet.state().open.length === 0")
        page_.wait_for_timeout(200)
        assert not [method for method, _path, _key in served.asked if method == "PUT"]
        assert page_.evaluate("window.changed") == 0
        assert library.get(kept["id"])["edited"] is False

    def test_an_edit_or_a_delete_has_the_list_asked_again(self, page):
        page_, served, kept = page

        def asked():
            return sum(1 for _method, path, _key in served.asked if path.endswith("/media"))

        def look():
            page_.fill("#box", "")
            type_in(page_, "#box", "@video")
            listed(page_)
            page_.keyboard.press("Escape")

        look()
        assert asked() == 1
        self.draw(page_, kept)
        page_.evaluate("document.getElementById('fold').open = true")
        page_.click("#fold .forge-assistant-saw-edit")
        page_.wait_for_function("() => mcSheet.state().open.join() === 'video-description'")
        page_.fill(".mc-sheet-text", "0:00 it is green")
        page_.click(".mc-sheet-done")
        page_.wait_for_function("() => window.changed === 1")
        look()
        assert asked() == 2, "what was written down changed: the list is not kept"
        page_.click("#fold .forge-assistant-saw-delete")
        page_.click("#fold .forge-assistant-saw-delete")
        page_.wait_for_function("() => window.changed === 2")
        look()
        assert asked() == 3


class TestInfo:
    """2026-12-14: "Do we have a @image.N.info as well, so the image is not reread? I'd like
    that for consistency" -- each row's Info names its settings, not the picture."""

    def test_info_names_the_settings_and_a_second_press_takes_it_out(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "redo @image")
        listed(page_)
        page_.click(".mc-media-row >> nth=0 >> [data-info]")
        assert box_state(page_)["value"] == "redo @image.1.info "
        pressed = page_.evaluate("""() => [...document.querySelectorAll('.mc-media-row')]
            .map((row) => [row.getAttribute('aria-selected'),
                           row.querySelector('[data-info]').getAttribute('aria-pressed')])""")
        # Its settings named, the picture itself not: the row is not ticked.
        assert pressed[0] == ["false", "true"]
        page_.click(".mc-media-row >> nth=0 >> [data-info]")
        assert box_state(page_)["value"] == "redo "
        assert page_.evaluate("window.chosen") == [["image.1", False]]

    def test_the_picture_and_its_settings_are_named_apart(self, page):
        page_, _served, _kept = page
        type_in(page_, "#box", "@image")
        listed(page_)
        page_.click(".mc-media-row >> nth=0")
        page_.click(".mc-media-row >> nth=0 >> [data-info]")
        assert box_state(page_)["value"] == "@image.1 @image.1.info "
        # A press on the row takes back the picture alone.
        page_.click(".mc-media-row >> nth=0")
        assert box_state(page_)["value"] == "@image.1.info "
        # And with only its settings named, a press adds the picture.
        page_.click(".mc-media-row >> nth=0")
        assert box_state(page_)["value"] == "@image.1.info @image.1 "

    def test_named_reads_info_as_the_server_does(self, page):
        page_, _served, _kept = page
        found = page_.evaluate("""() => window.mcMedia.named(
            '@image.4.info @image.5 @video.2.again @image.6.infos @image.7.info-x')
            .map((one) => [one.name, one.again, one.info])""")
        assert found == [["image.4", False, True], ["image.5", False, False],
                         ["video.2", True, False], ["image.6", False, False],
                         ["image.7", False, False]]
