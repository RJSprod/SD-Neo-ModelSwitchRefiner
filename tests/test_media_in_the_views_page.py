"""@media and "What <character> saw" in each view of a conversation, in Chromium.

2026-12-09 (``mc_llm_media``): LLM Studio's Conversation, the Forge Assistant's panel,
the WanGP studio and Conversation+'s room each list the thread's pictures and videos
on ``@media``, ``@image`` and ``@video`` (``javascript/mc_media.js``), and draw under a
reply that watched a video what the character wrote down about it, folded, with Edit
and Delete. Each view is the page its own checks build -- LLM Studio's transcript in
Gradio 4.40's shape (``test_llm_studio_thinking_js``), the panel on the Forge-shaped
page (``test_assistant_layout``), the studio in its WanGP frame
(``test_assistant_studio_layout``), the room (``test_plus_page``) -- with this
extension's own Python answering the media routes (``test_media_list_page.Served``).
"""

from __future__ import annotations

import json
import urllib.parse

import pytest

import mc_llm_chat_panel
import mc_llm_media_api as api
import mc_llm_video_descriptions as library

sync_api = pytest.importorskip("playwright.sync_api")

import test_assistant_studio_layout as studio_page  # noqa: E402
import test_plus_cards_page as cards  # noqa: E402
import test_plus_page as room_page  # noqa: E402
from test_assistant_layout import ORIGIN, _answer, _launch, page_html, settle  # noqa: E402
from test_llm_media import (  # noqa: E402,F401  (data is autouse: the thread's folder)
    TIMELINE, data, describe, fake_video, reply, still, thread_with, user)
from test_media_list_page import KEY, PNG, Served  # noqa: E402

ROOT = cards.studio_page.ROOT
MEDIA_SCRIPTS = [ROOT / "javascript" / name for name in ("mc_sheet.js", "mc_media.js")]


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture
def described(data):
    """Ada's thread: a picture, then a video she described."""
    first, clip = still(), fake_video()
    sheet = data / "sheet.png"
    sheet.write_bytes(PNG)
    kept = describe(clip, name="beach.mp4", sheet=sheet)
    thread_with([user("a", first), reply(), user("b", clip), reply("It slides.")])
    return kept


def answer_media(page, origin):
    """The conversation's media routes on ``page``, by this extension's Python."""
    served = Served()

    def route(request_route):
        path = urllib.parse.urlsplit(request_route.request.url).path
        if path.startswith(api.PREFIX + "/media") or path.startswith(api.PREFIX + "/video-desc") \
                or path.startswith(api.PREFIX + "/attachment/"):
            # The page's key is not on every view's page: answer as if it were.
            headers = dict(request_route.request.headers, **{"x-mc-conversation-key": KEY})
            served.media(_Keyed(request_route, headers), _Request(request_route.request, headers),
                         path, urllib.parse.parse_qs(urllib.parse.urlsplit(
                             request_route.request.url).query))
            return None
        return request_route.fallback()

    page.route(origin + "/model-chain/**", route)
    return served


class _Request:
    def __init__(self, request, headers):
        self._request, self.headers = request, headers

    def __getattr__(self, name):
        return getattr(self._request, name)


class _Keyed:
    def __init__(self, route, headers):
        self._route, self.request = route, _Request(route.request, headers)

    def fulfill(self, **named):
        return self._route.fulfill(**named)


def saw_of(kept, **changed):
    found = {"id": kept["id"], "character": "Ada", "span": "0:00–0:20", "text": TIMELINE,
             "written": kept["written"], "changed": kept["changed"], "edited": False,
             "words": kept["words"], "model": "", "shown_as": "look"}
    found.update(changed)
    return found


# --------------------------------------------------------------------------- #
# LLM Studio
# --------------------------------------------------------------------------- #

STUDIO_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<style>body { margin: 0; font: 15px sans-serif; }
#scroller { height: 420px; overflow-y: auto; }
.message-row { padding: 6px 12px; }
.message button { display: block; width: 100%; text-align: left; font: inherit;
                  background: none; border: 0; padding: 8px; }
.hidden { display: none; }
#mc-llm-chat-message { overflow: hidden; margin: 8px 12px; }
#mc-llm-chat-message textarea { width: 100%; height: 40px; font: inherit; }
</style>
<style>__STYLE__</style></head><body>
<gradio-app><div id="mc-llm-studio"><div id="mc-llm-chat" class="mc-llm-workspace mc-llm-chat-workspace">
<div id="mc-llm-chat-conversation-key" class="hidden"><textarea>__KEY__</textarea></div>
<div id="mc-llm-chat-transcript" class="mc-llm-transcript"><div class="wrapper">
<div id="scroller" class="bubble-wrap"></div></div></div>
<div id="mc-llm-chat-status"><span class="mc-llm-notice"></span></div>
<div id="mc-llm-chat-message" class="block"><label><textarea></textarea></label></div>
<div id="more">__MORE__</div>
</div></div></gradio-app>
<script>
window.selected = 0;
window.sent = 0;
window.shown = [];
window.mcShown = {say: (text, kind, where) => window.shown.push([text, kind, where])};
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
};
// Gradio's Textbox: Enter in a box one line tall is its submit.
document.querySelector("#mc-llm-chat-message textarea").addEventListener("keypress", function (event) {
    if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); window.sent += 1; }
});
</script>
__SCRIPTS__
<script src="/javascript/llm_studio.js"></script>
</body></html>"""


def marker(role: str, key: str) -> str:
    return (f'<span class="mc-llm-meta" data-mc-role="{role}" data-mc-versions="1" '
            f'data-mc-active="0" data-mc-key="t1:{key}" hidden></span>')


@pytest.fixture
def tab(browser, described):
    context = browser.new_context(viewport={"width": 900, "height": 760})
    page = context.new_page()
    scripts = "".join(f'<script src="/javascript/{path.name}"></script>' for path in MEDIA_SCRIPTS)
    html = (STUDIO_PAGE.replace("__STYLE__", (ROOT / "style.css").read_text(encoding="utf-8"))
            .replace("__KEY__", KEY).replace("__SCRIPTS__", scripts)
            .replace("__MORE__", mc_llm_chat_panel._descriptions_row("Ada")))
    served = Served()

    def serve(request_route):
        path = urllib.parse.urlsplit(request_route.request.url).path
        if path == "/":
            return request_route.fulfill(status=200, content_type="text/html", body=html)
        return served(request_route)

    page.route(ORIGIN + "/**", serve)
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!(window.mcMedia && window.mcSheet)")
    page.wait_for_timeout(30)
    saw = mc_llm_chat_panel._folded_saw(saw_of(described))
    page.evaluate("(rows) => window.draw(rows)", [
        {"role": "user", "html": marker("user", "u0") + "<p>b</p>"},
        {"role": "bot", "html": marker("assistant", "a0") + "<p>It slides.</p>" + saw}])
    yield page, served, described
    context.close()


class TestLLMStudio:
    def test_a_press_on_the_box_is_the_boxs_alone(self, tab):
        page, _served, _kept = tab
        page.click("details.mc-llm-saw summary")
        found = page.evaluate("""() => ({open: document.querySelector('details.mc-llm-saw').open,
            selected: window.selected, row: !!document.querySelector('.mc-llm-actions')})""")
        assert found == {"open": True, "selected": 0, "row": False}
        page.click("details.mc-llm-saw summary")
        assert page.evaluate("document.querySelector('details.mc-llm-saw').open") is False

    def test_edit_saves_where_it_is_kept_and_the_box_shows_it_at_once(self, tab):
        page, _served, kept = tab
        page.click("details.mc-llm-saw summary")
        page.click("[data-mc-saw-action=edit]")
        page.wait_for_function("() => mcSheet.state().open.join() === 'video-description'")
        assert page.input_value(".mc-sheet-text") == TIMELINE
        page.fill(".mc-sheet-text", "0:00 it is blue")
        page.click(".mc-sheet-done")
        page.wait_for_function("() => document.querySelector('.mc-llm-saw-text').textContent"
                               " === '0:00 it is blue'")
        assert page.text_content(".mc-llm-saw-span") == "0:00–0:20 · edited"
        assert library.get(kept["id"])["text"] == "0:00 it is blue"
        assert page.evaluate("window.selected") == 0

    def test_delete_takes_two_presses_and_takes_the_box_away(self, tab):
        page, _served, kept = tab
        page.click("details.mc-llm-saw summary")
        page.click("[data-mc-saw-action=delete]")
        assert page.text_content("[data-mc-saw-action=delete]") == "Delete? Press again"
        assert library.get(kept["id"]) is not None
        page.click("[data-mc-saw-action=delete]")
        page.wait_for_function("() => !document.querySelector('details.mc-llm-saw')")
        assert library.get(kept["id"]) is None

    def test_its_actions_answer_the_keyboard(self, tab):
        page, _served, _kept = tab
        page.click("details.mc-llm-saw summary")
        page.focus("[data-mc-saw-action=edit]")
        page.keyboard.press("Enter")
        page.wait_for_function("() => mcSheet.state().open.join() === 'video-description'")
        assert page.evaluate("window.selected") == 0

    def test_at_media_in_the_send_box_is_a_word(self, tab):
        """Translated on 2026-12-15: LLM Studio's own send box has no @ list -- "That @
        symbol to open up a tool is intended to only be used in the conversation+ mode".
        Nothing is listed or asked for, and Enter sends."""
        page, served, _kept = tab
        page.click("#mc-llm-chat-message textarea")
        page.keyboard.type("look at @media")
        page.wait_for_timeout(400)
        assert page.evaluate("document.querySelectorAll('.mc-media-row').length") == 0
        assert [path for _method, path, _key in served.asked if path.endswith("/media")] == []
        page.keyboard.press("Enter")
        assert page.evaluate("window.sent") == 1

    def test_mores_row_opens_the_library_on_the_conversations_character(self, tab):
        page, _served, _kept = tab
        page.click("[data-mc-library]")
        page.wait_for_function("() => document.querySelectorAll('.mc-media-entry').length === 1")
        assert page.evaluate("document.querySelector('.mc-media-library-filter select').value") \
            == "Ada"


def test_llm_studio_without_the_module_says_so(browser, described):
    context = browser.new_context(viewport={"width": 900, "height": 700})
    page = context.new_page()
    html = (STUDIO_PAGE.replace("__STYLE__", "").replace("__KEY__", KEY)
            .replace("__SCRIPTS__", "").replace("__MORE__", ""))
    page.route(ORIGIN + "/**", lambda request_route: request_route.fulfill(
        status=200, content_type="text/html", body=html)
        if urllib.parse.urlsplit(request_route.request.url).path == "/"
        else request_route.fulfill(status=200, content_type="text/javascript",
                                   body=(ROOT / "javascript" / "llm_studio.js").read_text())
        if request_route.request.url.endswith("llm_studio.js")
        else request_route.fulfill(status=404, body=""))
    page.goto(ORIGIN + "/")
    page.wait_for_timeout(50)
    page.evaluate("(rows) => window.draw(rows)", [
        {"role": "bot", "html": marker("assistant", "a0") + "<p>x</p>"
         + mc_llm_chat_panel._folded_saw(saw_of(described))}])
    page.click("details.mc-llm-saw summary")
    page.click("[data-mc-saw-action=edit]")
    assert page.text_content("#mc-llm-chat-status .mc-llm-notice") == \
        "The video descriptions did not load. Reload the page."
    context.close()


# --------------------------------------------------------------------------- #
# The Forge Assistant's panel
# --------------------------------------------------------------------------- #


@pytest.fixture
def panel(browser, described):
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    html = page_html()
    page.route(ORIGIN + "/**", lambda route: _answer(route, html))
    served = answer_media(page, ORIGIN)
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell)")
    page.click(".forge-assistant-launcher")
    page.wait_for_function("forgeAssistant.shell.state.panelOpen === true", timeout=3000)
    page.add_script_tag(content=cards.PANEL_FAKES)
    for script in MEDIA_SCRIPTS:
        page.add_script_tag(content=script.read_text(encoding="utf-8"))
    page.evaluate("""() => { const store = forgeAssistant.shell.store;
        store.look = () => { calls.push(['look']); return Promise.resolve(null); };
        store.snapshot = () => ({selection: {character: 'Ada', thread: 't1'}}); }""")
    settle(page)
    yield page, served, described
    page.close()


def panel_view(saw=None, revision=4):
    rows = [{"index": 0, "role": "user", "active": 0, "versions": ["b"], "text": "b"},
            {"index": 1, "role": "assistant", "active": 0, "versions": ["a"],
             "text": "It slides."}]
    if saw is not None:
        rows[1]["saw"] = saw
    return {"conversation": {"conversation": {"character": "Ada", "thread_id": "t1",
                                              "revision": revision},
                             "messages": rows, "plus": {"on": False}},
            "selection": {"character": "Ada", "thread": "t1", "epoch": "e1"}, "unread": 0,
            "operation": None}


BOX = """() => { const bubble = reply(); const box = bubble.querySelector(':scope > .forge-assistant-saw');
    return box && {open: box.open, text: box.querySelector('.forge-assistant-saw-text').textContent,
                   label: box.querySelector('.forge-assistant-saw-label').textContent,
                   span: box.querySelector('.forge-assistant-saw-span').textContent,
                   after: box.previousElementSibling.className}; }"""


class TestThePanel:
    def test_written_down_after_its_reply_the_box_comes_on_the_same_revision(self, panel):
        page, _served, kept = panel
        page.evaluate("(v) => draw(v)", panel_view())
        assert page.evaluate(BOX) is None
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept)))
        found = page.evaluate(BOX)
        assert found == {"open": False, "text": TIMELINE, "label": "What Ada saw",
                         "span": "0:00–0:20", "after": "forge-assistant-text"}

    def test_it_stays_as_the_reader_left_it_and_follows_a_change(self, panel):
        page, _served, kept = panel
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept)))
        page.click(".forge-assistant-reply .forge-assistant-saw summary")
        # The browser says a box was opened a task later (its `toggle`).
        page.wait_for_function("() => !!(forgeAssistant.shell.sawOpen && "
                               "forgeAssistant.shell.sawOpen.size === 1)")
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept), revision=5))
        assert page.evaluate(BOX)["open"] is True, "kept open across a redraw"
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept, text="0:00 blue", changed=9e9,
                                                          edited=True), revision=5))
        found = page.evaluate(BOX)
        assert found["open"] is True and found["text"] == "0:00 blue"
        assert found["span"] == "0:00–0:20 · edited"
        page.evaluate("(v) => draw(v)", panel_view(None, revision=5))
        assert page.evaluate(BOX) is None

    def test_drawn_again_for_something_else_the_box_is_left_as_it_is(self, panel):
        """The thread drawn again on the same revision for something else -- its
        Conversation+ switch turned on -- leaves the box alone: the same box, still
        open, its Delete still waiting for the second press."""
        page, _served, kept = panel
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept)))
        page.click(".forge-assistant-reply .forge-assistant-saw summary")
        page.wait_for_function("() => !!(forgeAssistant.shell.sawOpen && "
                               "forgeAssistant.shell.sawOpen.size === 1)")
        page.click(".forge-assistant-reply .forge-assistant-saw-delete")
        page.evaluate("() => { reply().querySelector('.forge-assistant-saw').dataset.held = 'yes'; }")
        view = panel_view(saw_of(kept))
        view["conversation"]["plus"] = {"on": True}
        page.evaluate("(v) => draw(v)", view)
        found = page.evaluate("""() => {
            const box = reply().querySelector(':scope > .forge-assistant-saw');
            return {held: box.dataset.held || '', open: box.open,
                    delete: box.querySelector('.forge-assistant-saw-delete').textContent}; }""")
        assert found == {"held": "yes", "open": True, "delete": "Delete? Press again"}

    def test_a_reply_being_written_again_has_no_box_until_it_is_saved(self, panel):
        """Regenerate and Continue write into the reply the box is under: the box is
        not drawn under words being written, and comes back with the reply saved."""
        page, _served, kept = panel
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept)))
        assert page.evaluate(BOX) is not None
        writing = panel_view(saw_of(kept))
        writing["operation"] = {"terminal": False, "targetIndex": 1, "text": "It slides o"}
        page.evaluate("(v) => draw(v)", writing)
        assert page.evaluate("() => reply().textContent").startswith("It slides o")
        assert page.evaluate(BOX) is None
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept), revision=5))
        assert page.evaluate(BOX) is not None

    def test_an_edit_reaches_the_library_and_the_panel_looks_again(self, panel):
        page, _served, kept = panel
        page.evaluate("(v) => draw(v)", panel_view(saw_of(kept)))
        page.click(".forge-assistant-reply .forge-assistant-saw summary")
        page.click(".forge-assistant-reply .forge-assistant-saw-edit")
        page.wait_for_function("() => mcSheet.state().open.join() === 'video-description'")
        page.fill(".mc-sheet-text", "0:00 it is red")
        page.click(".mc-sheet-done")
        page.wait_for_function("() => calls.some((c) => c[0] === 'look')")
        assert library.get(kept["id"])["text"] == "0:00 it is red"

    def test_at_media_in_the_composer_lists_and_enter_chooses_without_sending(self, panel):
        page, served, _kept = panel
        page.evaluate("() => { forgeAssistant.shell.store.submit = () => { calls.push(['submit']);"
                      " return Promise.resolve({ok: true}); }; }")
        # A Conversation+ thread: where @ names are tools (2026-12-15).
        page.evaluate("""() => { forgeAssistant.shell.store.snapshot = () => ({
            selection: {character: 'Ada', thread: 't1'},
            conversation: {plus: {on: true}}}); }""")
        page.click("#forge-assistant-root .forge-assistant-input")
        page.keyboard.type("@video")
        page.wait_for_function("() => document.querySelectorAll('#forge-assistant-root "
                               ".mc-media-row').length === 1")
        page.keyboard.press("Enter")
        assert page.input_value("#forge-assistant-root .forge-assistant-input") == "@video.1 "
        assert not page.evaluate("calls.filter((c) => c[0] === 'submit')")
        assert [path for _m, path, _k in served.asked if path.endswith("/media")] == \
            [api.MEDIA_ROUTE]

    def test_on_a_plain_thread_at_media_is_a_word(self, panel):
        """2026-12-15: "I actually don't want any of these tools to be available to the
        normal conversation mode"."""
        page, served, _kept = panel
        page.click("#forge-assistant-root .forge-assistant-input")
        page.keyboard.type("@video")
        page.wait_for_timeout(400)
        assert page.evaluate("document.querySelectorAll('#forge-assistant-root .mc-media-row')"
                             ".length") == 0
        assert [path for _m, path, _k in served.asked if path.endswith("/media")] == []


# --------------------------------------------------------------------------- #
# The WanGP studio
# --------------------------------------------------------------------------- #


@pytest.fixture
def wangp(browser, described):
    page = browser.new_page(viewport={"width": 1000, "height": 760})
    page.route("http://studio.test/**",
               lambda route: route.fulfill(body=studio_page.PAGE, content_type="text/html"))
    served = answer_media(page, "http://studio.test")
    page.goto("http://studio.test/")
    page.evaluate("""(frame) => new Promise((resolve) => {
        const iframe = document.getElementById("wangp");
        iframe.addEventListener("load", () => resolve(true), {once: true});
        iframe.srcdoc = frame;
    })""", studio_page.FRAME)
    for script in cards.STUDIO_SCRIPTS + MEDIA_SCRIPTS:
        page.add_script_tag(content=script.read_text(encoding="utf-8"))
    page.add_script_tag(content=studio_page.FAKES)
    page.add_script_tag(content=cards.STUDIO_FAKES)
    page.evaluate("() => { fake.look = () => { calls.push(['look']); return Promise.resolve(null); }; }")
    yield page, served, described
    page.close()


def studio_rows(saw=None):
    rows = [{"index": 0, "role": "user", "text": "b"},
            {"index": 1, "role": "assistant", "text": "It slides."}]
    if saw is not None:
        rows[1]["saw"] = saw
    return rows


STUDIO_BOX = """() => { const box = root().querySelector('.bubble.reply > .forge-assistant-saw');
    return box && {open: box.open, text: box.querySelector('.forge-assistant-saw-text').textContent,
                   dashed: room().ownerDocument.defaultView.getComputedStyle(box).borderTopStyle}; }"""


class TestTheStudio:
    def test_the_box_comes_on_the_same_revision_and_keeps_its_place(self, wangp):
        page, _served, kept = wangp
        page.evaluate("openStudio()")
        page.evaluate("(rows) => { fake.view.conversation.messages = rows; fake.announce(); }",
                      studio_rows())
        settle(page)
        assert page.evaluate(STUDIO_BOX) is None
        page.evaluate("(rows) => { fake.view.conversation.messages = rows; fake.announce(); }",
                      studio_rows(saw_of(kept)))
        page.wait_for_function("() => !!root().querySelector('.bubble.reply > .forge-assistant-saw')")
        assert page.evaluate(STUDIO_BOX) == {"open": False, "text": TIMELINE, "dashed": "dashed"}
        page.evaluate("root().querySelector('.bubble.reply .forge-assistant-saw summary').click()")
        page.evaluate("(rows) => setPlus({on: false}, rows)", studio_rows(saw_of(
            kept, text="0:00 red", changed=9e9)))
        page.wait_for_function("() => root().querySelector('.forge-assistant-saw-text')"
                               ".textContent === '0:00 red'")
        assert page.evaluate(STUDIO_BOX)["open"] is True
        # Edited and then deleted in the library, which moves no revision of the
        # thread's: the same bubble, its box changed and then gone.
        page.evaluate("() => { root().querySelector('.bubble.reply').dataset.held = 'yes'; }")
        same = "(rows) => { fake.view.conversation.messages = rows; fake.announce(); }"
        page.evaluate(same, studio_rows(saw_of(kept, text="0:00 blue", changed=9e9 + 1)))
        page.wait_for_function("() => root().querySelector('.forge-assistant-saw-text')"
                               ".textContent === '0:00 blue'", timeout=3000)
        assert page.evaluate(STUDIO_BOX)["open"] is True
        page.evaluate(same, studio_rows())
        page.wait_for_function("() => !root().querySelector('.bubble.reply > .forge-assistant-saw')",
                               timeout=3000)
        assert page.evaluate("() => { const bubble = root().querySelector('.bubble.reply');"
                             " return [bubble.dataset.held || '', "
                             "bubble.querySelector('.text').textContent]; }") == ["yes", "It slides."]

    def test_at_media_in_the_studios_box_lists_in_its_own_room(self, wangp):
        page, _served, _kept = wangp
        page.evaluate("openStudio()")
        typing = """() => { const input = root().querySelector('.input'); input.focus();
            input.value = '@media'; input.setSelectionRange(6, 6);
            input.dispatchEvent(new Event('input', {bubbles: true})); }"""
        # On a plain thread the words are words (2026-12-15) ...
        page.evaluate("(rows) => setPlus({on: false}, rows)", studio_rows())
        page.evaluate(typing)
        page.wait_for_timeout(400)
        assert page.evaluate("root().querySelectorAll('.mc-media-row').length") == 0
        # ... and on a Conversation+ thread the list comes.
        page.evaluate("(rows) => setPlus({on: true}, rows)", studio_rows())
        page.evaluate(typing)
        page.wait_for_function("() => root().querySelectorAll('.mc-media-row').length === 2")
        assert page.evaluate("!!root().querySelector('style[data-mc-media]')"), \
            "its rules in the room's own shadow root"


# --------------------------------------------------------------------------- #
# Conversation+'s room
# --------------------------------------------------------------------------- #


@pytest.fixture
def room(browser, described):
    made = browser.new_page(viewport={"width": 1000, "height": 760})
    made.route("http://plus.test/**",
               lambda route: route.fulfill(body=room_page.PAGE, content_type="text/html"))
    made.served = answer_media(made, "http://plus.test")
    made.goto("http://plus.test/")
    for script in room_page.SCRIPTS + MEDIA_SCRIPTS[1:]:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=room_page.FAKES)
    yield made
    made.close()


def test_the_rooms_own_list_stands_aside_for_media_and_offers_output_last(room):
    # A macro the room's list would offer on @video, by its label, were it not to
    # stand aside.
    room.evaluate("() => { window.MACROS[1].label = 'A video of it moving'; }")
    room.evaluate("openPlus()")
    room.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j9": room_page.job(id="j9", outputs=[
            {"kind": "image", "number": 5, "url": "/x"}])}},
        room_page.reply_with('<macro name="krea.cat">x</macro>', ["j9"])])
    room_page.settle(room, 150)
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("@")
    room_page.settle(room, 100)
    listed = room.evaluate("$$('.atlist .at-row .at-name').map((n) => n.textContent)")
    assert "@krea.cat" in listed and "@output.last" in listed
    assert "@image.5" not in listed, "a picture is chosen on @image, with its picture"
    box.type("video")
    room.wait_for_function("() => $$('.mc-media-row').length === 1")
    assert room.evaluate("$('.atlist').hidden")
    room.keyboard.press("Enter")
    room_page.settle(room, 60)
    assert box.input_value() == "@video.1 "
    assert not room.evaluate("calls.filter((c) => c[0] === 'submit')")


def test_in_learns_conversation_no_list_of_pictures_opens_and_nothing_is_asked(room):
    """Learn's conversation (docs/28 §43) takes words: @video there is a word asked about,
    so the room's media list stays shut and asks the server for nothing (``quiet``)."""
    room.evaluate("""() => {
        fake.view.selection = {character: 'Ada', thread: '.learn', epoch: 'el'};
        fake.view.conversation = {conversation: {character: 'Ada', thread_id: '.learn',
                                                 title: 'Learn', revision: 'rl'},
                                  messages: [], threads: [], plus: {on: false}};
    }""")
    room.evaluate("openPlus()")
    room_page.settle(room, 150)
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.type("what is @video")
    room_page.settle(room, 400)

    assert room.evaluate("$$('.mc-media-row').length") == 0
    assert room.evaluate("$('.atlist').hidden")
    assert [asked for asked in room.served.asked if asked[1].endswith("/media")] == []

