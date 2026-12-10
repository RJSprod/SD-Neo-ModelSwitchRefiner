"""@media, @image and @video, and what a character saw, for real in Chromium.

Asked on 2026-12-09: "I need a new tool, something like @media where I can see a
list of media, that way I can choose to insert media from the current conversation
as apart of current reply", and a way to read, edit and delete what the model wrote
down about each video. ``javascript/mc_media.js`` draws the list over a conversation's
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
                     chosen: (item, again) => window.chosen.push([item.name, again])}});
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
                    selected: row.getAttribute('aria-selected') === 'true',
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
    def test_at_media_lists_the_threads_pictures_and_videos_newest_first(self, page):
        page_, served, _kept = page
        type_in(page_, "#box", "look at @media")
        found = listed(page_)
        assert [row["name"] for row in found["rows"]] == ["@image.2", "@video.1", "@image.1"]
        assert found["rows"][1]["detail"] == "Your video · 20 s, 0:00–0:20 · described"
        assert found["rows"][1]["again"] is True and found["rows"][0]["again"] is False
        # Since 2026-12-10 a video is shown by its first frame, marked ▶.
        assert [row["play"] for row in found["rows"]] == [False, True, False]
        assert found["library"] is True
        page_.wait_for_function("() => [...document.querySelectorAll('.mc-media-thumb')]"
                                ".every((image) => image.src.startsWith('blob:'))")
        assert all(key == KEY for _method, _path, key in served.asked)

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
        assert [row["name"] for row in found["rows"]] == ["@image.2", "@image.1"]
        assert found["library"] is False, "a picture has nothing written down"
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
        page_, _served, _kept = page
        type_in(page_, "#box", "look at @media")
        listed(page_)
        page_.keyboard.press("ArrowDown")
        assert [row["selected"] for row in listed(page_)["rows"]] == [False, True, False]
        page_.keyboard.press("ArrowUp")
        page_.keyboard.press("ArrowUp")
        assert [row["selected"] for row in listed(page_)["rows"]] == [False, False, True]
        page_.keyboard.press("Enter")
        assert box_state(page_) == {"value": "look at @image.1 ", "caret": 17, "focused": True}
        assert shut(page_)
        assert page_.evaluate("window.sent") == {"keypress": 0, "keydown": 0, "capture": 0}
        assert page_.evaluate("window.chosen") == [["image.1", False]]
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
        page_.click(".mc-media-row >> nth=2")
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
        page_, _served, _kept = page
        page_.fill("#box", "see @video more")
        page_.evaluate("() => { const box = document.getElementById('box');"
                       " box.focus(); box.setSelectionRange(10, 10);"
                       " box.dispatchEvent(new Event('input', {bubbles: true})); }")
        listed(page_)
        page_.keyboard.press("Enter")
        assert box_state(page_) == {"value": "see @video.1 more", "caret": 13, "focused": True}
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
