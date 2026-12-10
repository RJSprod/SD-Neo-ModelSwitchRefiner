"""Several pictures in one message, drawn and pressed, in Chromium.

2026-12-10: the user asked for several pictures in one message -- picked together
from the paperclip, pasted together, or held one after another in Conversation+ --
with at most eight in a message and a video alone in its own. A draft keeps the
first as its ``attachment`` and the rest after it in ``more``
(``javascript/forge_assistant_store.js``); the server's snapshot gives a message of
several pictures the same shape (``attachment.more``), and in a Conversation+ thread
the numbers of the second and later beside the first's (``plus_more`` beside
``plus_picture``).

The panel is ``tests/test_assistant_layout.py``'s Forge-shaped page with its real
store, whose requests and uploads are answered here; the studio is
``tests/test_plus_cards_page.py``'s frame with Conversation+ loaded; the room is
``tests/test_plus_attach_page.py``'s. ``tests/test_several_pictures_js.py`` holds the
store's and the shell's rules one by one.
"""

from __future__ import annotations

import struct
import zlib

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_assistant_layout import ORIGIN, _answer, _launch, page_html, settle  # noqa: E402
from test_plus_attach_page import ATTACH_FAKES, hold  # noqa: E402
from test_plus_attach_views_page import hold_at, steady  # noqa: E402
from test_plus_cards_page import GIF, studio  # noqa: E402,F401
from test_plus_page import page  # noqa: E402,F401


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


def png(red, green, blue):
    """A picture of one pixel of the colour given, as a file the browser decodes."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes([0, red, green, blue]))) + chunk(b"IEND", b""))


def files(*names):
    return [{"name": name, "mimeType": "image/png", "buffer": png(40 * at, 90, 160)}
            for at, name in enumerate(names)]


# Pictures of a size a message shows: one wide and one tall, so that how wide a
# picture in a row may be and how tall it may be both show (a picture of one pixel
# is never wider or taller than anything).
SHAPES = r"""
window.shaped = (width, height) => { const canvas = document.createElement("canvas");
    canvas.width = width; canvas.height = height; const paint = canvas.getContext("2d");
    paint.fillStyle = "#c33"; paint.fillRect(0, 0, width, height); return canvas.toDataURL("image/png"); };
window.WIDE = shaped(600, 300);
window.TALL = shaped(300, 600);
// The server's picture at an address, by its address: a tall one when it says so.
window.served = (address) => (/tall/.test(address) ? TALL : WIDE) + "#" + address;
"""


def box(name):
    return "const %s = (node) => node.getBoundingClientRect();" % name


# -- the Forge Assistant's panel ---------------------------------------------------- #

# The panel's real store, on the thread Ada/t1 of two messages. Its requests are
# answered at once: a command is accepted as the server accepts a Send, and anything
# else is the thread as `window.thread` says. Each upload is held until the test
# lets it land or fail, and an upload given up on the server is written down.
PANEL = SHAPES + r"""
(() => {
const store = forgeAssistant.shell.store;
store.serverEpoch = "e";
store.ready = true;
// Nothing here opens a feed or asks after a reply: the test says what happens.
store.review = () => {};
store.connect = () => Promise.resolve();
store.ensureFeed = () => Promise.resolve();
window.calls = [];
window.message = (index, role, text, extra) => Object.assign({index, role, text, active: 0,
                                                              versions: [text]}, extra || {});
window.thread = {conversation: {character: "Ada", thread_id: "t1", revision: 4},
                 messages: [message(0, "user", "Hi"), message(1, "assistant", "Hello")],
                 operation: null, failure: null, characters: ["Ada"]};
const ACCEPTED = {ok: true, operation_id: "op1", phase: "accepted", revision: 5,
                  resulting_conversation: {character: "Ada", thread_id: "t1"},
                  target: {index: 3, kind: "append", version: 0}, speech_turn_id: ""};
store.request = (path, options) => {
    const body = options && options.body ? JSON.parse(options.body) : null;
    calls.push(["request", path, body]);
    let answer = window.thread;
    if (path === "/commands") answer = ACCEPTED;
    else if (path.indexOf("/plus/jobs?") === 0) answer = {ok: true, jobs: [], busy: false};
    else if (path === "/plus/macros") answer = {ok: true, macros: [], kinds: {}, families: {}, targets: {}, can: {}};
    return Promise.resolve(JSON.parse(JSON.stringify(answer)));
};
// The server's pictures by their address; one the page holds is drawn as it is.
const picture = store.picture.bind(store);
store.picture = (address) => /^\/pic\//.test(address) ? Promise.resolve(served(address)) : picture(address);
window.uploads = [];
store.upload = (file) => new Promise((resolve, reject) => {
    uploads.push({name: file.name, land: () => resolve({token: "tok-" + file.name, name: file.name}),
                  fail: (why) => reject(new Error(why))});
});
const fetched = window.fetch.bind(window);
window.fetch = (address, options) => {
    if (options && options.method === "DELETE") {
        calls.push(["given up", String(address).replace(/^.*\/attachments\//, "")]);
        return Promise.resolve(new Response("{}", {status: 200}));
    }
    return fetched(address, options);
};
window.KEY = forgeAssistant.conversationKey("Ada", "t1");
window.heldNow = () => { const draft = store.draft(KEY);
    return [draft.attachment].concat(draft.more || []).filter(Boolean); };
window.drafted = () => heldNow().map((one) => [one.token || one.ref || one.name, one.state]);
window.chipNow = () => { const chip = forgeAssistant.shell.nodes.chip;
    const state = chip.querySelector(".forge-assistant-chip-state");
    return {hidden: chip.hidden, first: state && state.textContent,
            extras: [...chip.querySelectorAll(".forge-assistant-chip-extra")].map((item) => ({
                state: item.dataset.state, title: item.title,
                thumb: !!item.querySelector("img.forge-assistant-chip-extra-thumb[src^='blob:']"),
                label: item.querySelector(".forge-assistant-chip-extra-remove").getAttribute("aria-label")}))}; };
window.given = () => calls.filter((c) => c[0] === "given up").map((c) => c[1]);
window.bubbles = () => [...document.querySelectorAll("#forge-assistant-root .forge-assistant-bubble")];
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
store.refresh();
})();
"""


@pytest.fixture()
def panel(browser):
    made = browser.new_page(viewport={"width": 1400, "height": 900})
    made.set_default_timeout(10000)
    html = page_html()
    made.route(ORIGIN + "/**", lambda route: _answer(route, html))
    made.goto(ORIGIN + "/")
    made.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell && window.forgeAssistant.plus)")
    made.click(".forge-assistant-launcher")
    made.wait_for_function("forgeAssistant.shell.state.panelOpen === true", timeout=3000)
    settle(made)
    made.add_script_tag(content=PANEL)
    made.wait_for_function("bubbles().length === 2")
    yield made
    made.close()


PICKER = "#forge-assistant-root .forge-assistant-composer input[type=file]"


def test_the_paperclip_attaches_every_picture_picked_and_send_carries_them_all(panel):
    assert panel.evaluate(f"document.querySelector('{PICKER}').multiple") is True
    panel.locator(PICKER).set_input_files(files=files("a.png", "b.png", "c.png"))
    panel.wait_for_function("uploads.length === 3")
    assert panel.evaluate("uploads.map((upload) => upload.name)") == ["a.png", "b.png", "c.png"]
    panel.wait_for_function("chipNow().extras.length === 2")
    found = panel.evaluate("chipNow()")
    assert found["first"] == "Uploading…"
    assert [extra["state"] for extra in found["extras"]] == ["uploading", "uploading"]
    assert all(extra["thumb"] for extra in found["extras"])
    assert panel.evaluate("document.querySelector('.forge-assistant-send').disabled") is True
    # They land in any order, each in its own place; Send waits for the last.
    panel.evaluate("() => { uploads[2].land(); uploads[0].land(); }")
    panel.wait_for_function("(chipNow().extras[1] || {}).state === 'ready'")
    assert panel.evaluate("drafted()") == [["tok-a.png", "ready"], ["b.png", "uploading"],
                                           ["tok-c.png", "ready"]]
    assert panel.evaluate("document.querySelector('.forge-assistant-send').disabled") is True
    panel.evaluate("uploads[1].land()")
    panel.wait_for_function("!document.querySelector('.forge-assistant-send').disabled")
    # The ✕ of the third takes off that one alone, and gives its upload up.
    panel.locator(".forge-assistant-chip-extra-remove").nth(1).click()
    panel.wait_for_function("chipNow().extras.length === 1")
    assert panel.evaluate("drafted()") == [["tok-a.png", "ready"], ["tok-b.png", "ready"]]
    assert panel.evaluate("given()") == ["tok-c.png"]
    # Send carries both, in the order they were picked, and your message shows them.
    panel.fill(".forge-assistant-input", "Which is better?")
    panel.click(".forge-assistant-send")
    panel.wait_for_function("calls.some((c) => c[1] === '/commands')")
    payload = panel.evaluate("calls.find((c) => c[1] === '/commands')[2].payload")
    assert payload["text"] == "Which is better?"
    assert payload["attachment_tokens"] == ["tok-a.png", "tok-b.png"]
    assert "attachment_token" not in payload and "media" not in payload
    panel.wait_for_function("bubbles().length === 3 && "
                            "bubbles()[2].querySelectorAll('.forge-assistant-attachments img[src^=\"blob:\"]')"
                            ".length === 2")
    assert panel.evaluate("chipNow().hidden") is True
    assert panel.evaluate("drafted()") == []
    # Nothing sent is given up.
    assert panel.evaluate("given()") == ["tok-c.png"]


def test_pictures_pasted_together_go_with_one_message(panel):
    panel.evaluate("""() => { const data = new DataTransfer();
        for (const name of ['one.png', 'two.png']) {
            data.items.add(new File([new Uint8Array([137, 80, 78, 71])], name, {type: 'image/png'}));
        }
        data.items.add('some words', 'text/plain');
        document.querySelector('.forge-assistant-input').dispatchEvent(
            new ClipboardEvent('paste', {clipboardData: data, bubbles: true, cancelable: true})); }""")
    panel.wait_for_function("uploads.length === 2")
    assert panel.evaluate("uploads.map((upload) => upload.name)") == ["one.png", "two.png"]
    assert panel.evaluate("drafted()") == [["one.png", "uploading"], ["two.png", "uploading"]]


LONG_NAME = "a-picture-with-a-rather-long-name.png"


def test_each_picture_after_the_first_is_drawn_under_it_with_a_cross_of_its_own(panel):
    panel.locator(PICKER).set_input_files(files=files("a.png", "b.png", "c.png", "d.png"))
    panel.wait_for_function("uploads.length === 4")
    # And one with no copy of it to show, which goes by its name. (Added before the
    # failure: one added after it takes the failed one's place.)
    panel.evaluate("""(name) => forgeAssistant.shell.store.addAttachment({localId: "named", state: "ready",
        ref: {kind: "image", number: 9}, name, preview: ""}, KEY)""", LONG_NAME)
    panel.evaluate("() => { uploads[0].land(); uploads[3].land(); uploads[2].fail('That picture is too large.'); }")
    panel.wait_for_function("(chipNow().extras[1] || {}).state === 'failed' "
                            "&& (chipNow().extras[2] || {}).state === 'ready' && chipNow().extras.length === 4")
    found = panel.evaluate("() => { " + box("box") + """
        const chip = forgeAssistant.shell.nodes.chip;
        const first = box(chip.querySelector(':scope > .forge-assistant-thumb'));
        const row = chip.querySelector('.forge-assistant-chip-more');
        const items = [...row.querySelectorAll('.forge-assistant-chip-extra')];
        const crosses = items.map((item) => box(item.querySelector('.forge-assistant-chip-extra-remove')));
        const thumbs = items.slice(0, 3).map((item) => box(item.querySelector('.forge-assistant-chip-extra-thumb')));
        const name = items[3].querySelector('.forge-assistant-chip-extra-name');
        const style = getComputedStyle(name);
        const composer = box(document.querySelector('#forge-assistant-root .forge-assistant-composer'));
        return {line: box(row).top >= first.bottom - 0.5,
                abreast: items.every((item) => Math.abs(box(item).top - box(items[0]).top) < 1),
                apart: items.slice(1).every((item, at) => Math.abs(box(item).left - box(items[at]).right
                    - parseFloat(getComputedStyle(row).columnGap)) < 0.6),
                gap: parseFloat(getComputedStyle(row).columnGap) > 0,
                cornered: items.every((item, at) => crosses[at].right <= box(item).right + 0.5
                    && crosses[at].right >= box(item).right - 4 && crosses[at].top >= box(item).top - 0.5
                    && crosses[at].top <= box(item).top + 4),
                crosses: crosses.map((cross) => [Math.round(cross.width), Math.round(cross.height)]),
                sizes: thumbs.map((thumb) => [Math.round(thumb.width), Math.round(thumb.height)]),
                dimmed: getComputedStyle(items[0].querySelector('img')).opacity,
                ringed: getComputedStyle(items[1]).outlineStyle,
                plain: getComputedStyle(items[2]).outlineStyle,
                // A long name is cut short, and its ✕ is beside the words, never over them.
                cut: name.scrollWidth > name.clientWidth
                    && box(name).width <= 8 * parseFloat(style.fontSize) + parseFloat(style.paddingLeft)
                        + parseFloat(style.paddingRight) + 0.5,
                clear: crosses[3].left >= box(name).right - parseFloat(style.paddingRight) - 0.5,
                inside: box(chip).right <= composer.right + 0.5 && box(chip).left >= composer.left - 0.5}; }""")
    assert found == {"line": True, "abreast": True, "apart": True, "gap": True, "cornered": True,
                     "crosses": [[20, 20]] * 4, "sizes": [[40, 40]] * 3, "dimmed": "0.5", "ringed": "solid",
                     "plain": "none", "cut": True, "clear": True, "inside": True}
    extras = panel.evaluate("chipNow().extras")
    assert [extra["title"] for extra in extras] == ["b.png · Uploading…",
                                                    "c.png · That picture is too large.", "d.png", LONG_NAME]
    assert [extra["label"] for extra in extras] == [
        "Remove attached image 2 (Uploading…)", "Remove attached image 3 (That picture is too large.)",
        "Remove attached image 4", "Remove attached image 5"]
    assert [extra["thumb"] for extra in extras] == [True, True, True, False]
    # The first's own ✕ takes off the first alone: the next is the first now.
    panel.locator(".forge-assistant-chip > .forge-assistant-icon-button").click()
    panel.wait_for_function("chipNow().extras.length === 3")
    assert panel.evaluate("drafted()") == [["b.png", "uploading"], ["c.png", "failed"], ["tok-d.png", "ready"],
                                           [{"kind": "image", "number": 9}, "ready"]]
    assert panel.evaluate("given()") == ["tok-a.png"]
    assert panel.evaluate("chipNow().first") == "Uploading…"


def test_one_picture_after_the_first_goes_on_a_line_of_its_own_with_room_beside_it(panel):
    """The pictures after the first are a line of their own, never beside the first's
    words, however few there are and however much room the line has."""
    panel.locator(PICKER).set_input_files(files=files("a.png", "b.png"))
    panel.wait_for_function("uploads.length === 2")
    panel.evaluate("() => { uploads[0].land(); uploads[1].land(); }")
    panel.wait_for_function("chipNow().extras.length === 1 && chipNow().extras[0].state === 'ready' "
                            "&& chipNow().first === 'Ready'")
    found = panel.evaluate("() => { " + box("box") + """
        const chip = forgeAssistant.shell.nodes.chip;
        const row = chip.querySelector('.forge-assistant-chip-more');
        const first = [...chip.children].filter((child) => child !== row);
        const end = Math.max(...first.map((child) => box(child).right));
        return {under: box(row).top >= Math.max(...first.map((child) => box(child).bottom)) - 0.5,
                room: box(chip).right - end > box(row.querySelector('.forge-assistant-chip-extra')).width + 20}; }""")
    assert found == {"under": True, "room": True}


ROW = "() => { " + box("box") + """
    const several = __SEVERAL__; const one = __ONE__;
    const row = several.querySelector(':scope > __ROW__');
    const figures = [...row.children];
    const images = figures.map((figure) => figure.querySelector('img'));
    return {srcs: images.map((image) => image.getAttribute('src').split('#')[1]),
            kinds: figures.map((figure) => figure.className),
            abreast: Math.abs(box(figures[0]).top - box(figures[1]).top) < 1
                && box(figures[1]).left >= box(figures[0]).right - 0.5,
            halves: figures.every((figure) => box(figure).width <= box(row).width / 2 + 0.5),
            low: box(images[1]).height <= __TALLEST__ + 0.5 && box(images[1]).height > 0,
            inside: box(row).right <= box(several).right + 0.5,
            oneAlone: !!one.querySelector(':scope > figure.__FIGURE__ img[src]') && !one.querySelector('__ROW__')}; }"""


def test_a_message_of_several_pictures_shows_them_in_a_row_in_the_panel(panel):
    panel.evaluate("""() => { thread.conversation.revision = 6;
        thread.messages.push(message(2, "user", "Compare these", {attachment: {url: "/pic/1",
            available: true, name: "a.png", more: [{url: "/pic/2-tall", available: true, name: "b.png"},
                                                   {url: "/pic/3", available: true, name: "c.png"}]}}));
        thread.messages.push(message(3, "assistant", "The second."));
        thread.messages.push(message(4, "user", "And this one?", {attachment: {url: "/pic/4",
            available: true, name: "d.png"}}));
        forgeAssistant.shell.store.refresh(); }""")
    panel.wait_for_function("bubbles().length === 5 && bubbles()[2].querySelectorAll('img[src]').length === 3")
    found = panel.evaluate(ROW.replace("__SEVERAL__", "bubbles()[2]").replace("__ONE__", "bubbles()[4]")
                           .replace("__ROW__", ".forge-assistant-attachments")
                           .replace("__FIGURE__", "forge-assistant-attachment").replace("__TALLEST__", "160"))
    assert found == {"srcs": ["/pic/1", "/pic/2-tall", "/pic/3"], "kinds": ["forge-assistant-attachment"] * 3,
                     "abreast": True, "halves": True, "low": True, "inside": True, "oneAlone": True}


def test_a_hold_on_each_of_your_pictures_in_the_panel_adds_it_beside_the_last(panel):
    panel.evaluate("""() => { thread.conversation.revision = 6;
        thread.plus = {on: true, jobs: {}, busy: false};
        thread.messages.push(message(2, "user", "Compare these", {plus_picture: 2, plus_more: [3],
            attachment: {url: "/pic/2", available: true, name: "@image.2",
                         more: [{url: "/pic/3", available: true, name: "@image.3"}]}}));
        forgeAssistant.shell.store.refresh(); }""")
    figures = "bubbles()[2].querySelectorAll('figure.forge-assistant-attachment')"
    panel.wait_for_function(f"bubbles().length === 3 && [...{figures}].every((f) => !!f.querySelector('img[src]'))"
                            " && !!bubbles()[2].querySelector('.forge-assistant-plus')")
    badges = panel.evaluate("[...bubbles()[2].querySelector('.forge-assistant-plus').shadowRoot"
                            ".querySelectorAll('.badge')].map((badge) => badge.textContent)")
    assert badges == ["@image.2", "@image.3"]
    spot = """(at) => { const r = bubbles()[2].querySelectorAll('figure.forge-assistant-attachment')[at]
        .getBoundingClientRect(); return {x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)}; }"""
    hold_at(panel, steady(panel, f"() => ({spot})(1)"))
    hold_at(panel, steady(panel, f"() => ({spot})(0)"))
    assert panel.evaluate("drafted()") == [[{"kind": "image", "number": 3}, "ready"],
                                           [{"kind": "image", "number": 2}, "ready"]]
    assert panel.evaluate(f"[...{figures}].map((f) => f.getAttribute('data-attached'))") == ["true", "true"]
    found = panel.evaluate("chipNow()")
    assert found["first"] == "@image.3"
    assert [extra["title"] for extra in found["extras"]] == ["@image.2"]


# -- the WanGP studio ------------------------------------------------------------- #

STUDIO_DRAFT = """(name) => { fake.view.draft = {text: "", draftVersion: 0,
    attachment: {localId: "l1", state: "ready", token: "t1", name: "a.png", preview: GIF},
    more: [{localId: "l2", state: "uploading", name: "b.png", preview: GIF},
           {localId: "l3", state: "failed", name: "c.png", preview: GIF, reason: "That picture is too large."},
           {localId: "l4", state: "ready", token: "t4", name, preview: ""}]};
    forgeAssistant.shell.dropAttachment = (key, store, localId) => {
        calls.push(["drop", key === "Ada\\u0000t1", store === fake, localId]); };
    fake.announce(); }"""

ATTACHED_ROW = "() => { " + box("box") + """
    const row = root().querySelector('.attached');
    const items = [...row.querySelectorAll('.more .extra')];
    const w = room().ownerDocument.defaultView;
    const more = row.querySelector('.more');
    const name = items[2].querySelector('.name');
    const thumb = items[0].querySelector('.thumb'), drop = items[0].querySelector('[data-drop]');
    return {words: row.querySelector(':scope > .words').textContent,
            extras: items.map((item) => [item.getAttribute('data-state'), item.title,
                                         !!item.querySelector('img.thumb'),
                                         item.querySelector('[data-drop]').getAttribute('data-local-id'),
                                         item.querySelector('[data-drop]').getAttribute('aria-label'),
                                         item.querySelector('[data-drop]').title]),
            line: box(more).top >= box(row.querySelector(':scope > .thumb')).bottom - 0.5,
            abreast: items.every((item) => Math.abs(box(item).top - box(items[0]).top) < 1),
            apart: items.slice(1).every((item, at) => Math.abs(box(item).left - box(items[at]).right
                - parseFloat(w.getComputedStyle(more).columnGap)) < 0.6)
                && parseFloat(w.getComputedStyle(more).columnGap) > 0,
            beside: box(drop).left - box(thumb).right >= 1.5,
            cut: name.scrollWidth > name.clientWidth
                && box(name).width <= 8 * parseFloat(w.getComputedStyle(name).fontSize) + 0.5,
            above: box(row).bottom <= box(root().querySelector('.composer')).top + 0.5,
            dimmed: w.getComputedStyle(items[0].querySelector('.thumb')).opacity,
            ringed: w.getComputedStyle(items[1]).outlineStyle}; }"""

TAKE_OFF = "Take this picture off this message"


def test_the_studio_shows_every_picture_attached_and_each_cross_takes_off_its_own(studio):
    studio.evaluate(STUDIO_DRAFT, LONG_NAME)
    studio.evaluate("openStudio()")
    studio.wait_for_function("!root().querySelector('.attached').hidden")
    found = studio.evaluate(ATTACHED_ROW)
    assert found == {
        "words": "Attached: a.png",
        "extras": [["uploading", "b.png · Attaching…", True, "l2",
                    "Remove attached picture 2 (Attaching…)", TAKE_OFF],
                   ["failed", "c.png · That picture is too large.", True, "l3",
                    "Remove attached picture 3 (That picture is too large.)", TAKE_OFF],
                   ["ready", LONG_NAME, False, "l4", "Remove attached picture 4", TAKE_OFF]],
        "line": True, "abreast": True, "apart": True, "beside": True, "cut": True, "above": True,
        "dimmed": "0.5", "ringed": "solid"}
    # Send waits for every picture: one on its way, or one that failed, holds it.
    studio.frame_locator("#wangp").locator(".input").fill("which?")
    assert studio.evaluate("root().querySelector('.send').disabled") is True
    studio.evaluate("""() => { fake.view.draft.more = fake.view.draft.more.map((one) =>
        Object.assign({}, one, {state: "ready", token: "t-" + one.localId})); fake.announce(); }""")
    studio.wait_for_function("!root().querySelector('.send').disabled")
    # Drawn again as they are now.
    assert studio.evaluate("[...root().querySelectorAll('.attached .more .extra')]"
                           ".map((item) => [item.getAttribute('data-state'), item.title])") == [
        ["ready", "b.png"], ["ready", "c.png"], ["ready", LONG_NAME]]
    # Each ✕ takes off its own: the third's by its identity, the first's the first.
    studio.evaluate("root().querySelectorAll('.attached .more [data-drop]')[1].click()")
    studio.evaluate("root().querySelector('.attached > [data-drop]').click()")
    assert studio.evaluate("calls.filter((c) => c[0] === 'drop')") == [
        ["drop", True, True, "l3"], ["drop", True, True, None]]


def test_one_picture_after_the_first_goes_on_a_line_of_its_own_in_the_studio_too(studio):
    """One picture after the first would fit beside its words, which stretch to share
    the line with it: it goes on a line of its own all the same."""
    studio.evaluate("""() => { fake.view.draft = {text: "", draftVersion: 0,
        attachment: {localId: "l1", state: "ready", token: "t1", name: "a.png", preview: GIF},
        more: [{localId: "l2", state: "ready", token: "t2", name: "b.png", preview: GIF}]};
        fake.announce(); }""")
    studio.evaluate("openStudio()")
    studio.wait_for_function("!root().querySelector('.attached').hidden "
                             "&& !!root().querySelector('.attached .more .extra')")
    found = studio.evaluate("() => { " + box("box") + """
        const row = root().querySelector('.attached');
        const more = row.querySelector(':scope > .more');
        const first = [...row.children].filter((child) => child !== more && !child.hidden
                                                          && box(child).width > 0);
        return {under: box(more).top >= Math.max(...first.map((child) => box(child).bottom)) - 0.5,
                firsts: first.length}; }""")
    assert found == {"under": True, "firsts": 3}


def test_the_studio_shows_a_message_of_several_pictures_in_a_row_and_each_opens_full_screen(studio):
    studio.add_script_tag(content=SHAPES)
    studio.evaluate("""() => { fake.picture = (address) => Promise.resolve(served(address));
        forgeAssistant.plus.fullScreen = (media) => calls.push(["full screen", media.getAttribute("src")]); }""")
    studio.evaluate("openStudio()")
    studio.evaluate("(rows) => setPlus({on: false}, rows)", [
        {"index": 0, "role": "user", "text": "Compare these",
         "attachment": {"url": "/pic/1", "available": True, "name": "a.png",
                        "more": [{"url": "/pic/2-tall", "available": True, "name": "b.png"},
                                 {"url": "/pic/3", "available": True, "name": "c.png"}]}},
        {"index": 1, "role": "assistant", "text": "The second."},
        {"index": 2, "role": "user", "text": "And this?",
         "attachment": {"url": "/pic/4", "available": True, "name": "d.png"}}])
    studio.wait_for_function("root().querySelectorAll('.bubble.mine img[src]').length === 4")
    tallest = studio.evaluate("10 * parseFloat(room().ownerDocument.defaultView.getComputedStyle("
                              "root().querySelector('.bubble.mine .figures .picture img')).fontSize)")
    found = studio.evaluate(ROW.replace(
        "__SEVERAL__", "[...root().querySelectorAll('.bubble.mine')][0]").replace(
        "__ONE__", "[...root().querySelectorAll('.bubble.mine')][1]").replace("__ROW__", ".figures").replace(
        "__FIGURE__", "picture").replace("__TALLEST__", str(tallest)))
    assert found == {"srcs": ["/pic/1", "/pic/2-tall", "/pic/3"], "kinds": ["picture"] * 3, "abreast": True,
                     "halves": True, "low": True, "inside": True, "oneAlone": True}
    spot = studio.evaluate("""() => { const r = root().querySelectorAll('.bubble.mine .figures .picture')[2]
        .getBoundingClientRect(); const f = document.getElementById('wangp').getBoundingClientRect();
        return {x: Math.round(f.left + r.left + r.width / 2), y: Math.round(f.top + r.top + r.height / 2)}; }""")
    studio.mouse.click(spot["x"], spot["y"])
    studio.mouse.click(spot["x"], spot["y"])
    studio.wait_for_function("calls.some((c) => c[0] === 'full screen')")
    assert studio.evaluate("calls.filter((c) => c[0] === 'full screen').map((c) => c[1].split('#')[1])") == ["/pic/3"]


# -- Conversation+'s room -------------------------------------------------------------- #

CAT = {"word": "@image.4", "macro": "krea.cat", "prompt": "A grey cat on a sill"}
DOG = {"word": "@image.5", "macro": "krea.dog", "prompt": "A dog in a hat"}
MINE = {"index": 2, "role": "user", "text": "Compare these", "plus_picture": 4, "plus_more": [5, 6],
        "attachment": {"url": "/pic/4", "available": True, "name": "@image.4",
                       "more": [{"url": "/pic/5", "available": True, "name": "@image.5", "made": DOG},
                                {"url": "/pic/6", "available": True, "name": "@image.6"}]},
        "made": CAT}

BASE = [{"index": 0, "role": "user", "text": "Make a cat."}, {"index": 1, "role": "assistant", "text": "Here."}]

YOURS = "() => { " + box("box") + """
    const mine = $$('.bubble.mine').pop(); const holder = mine.querySelector('.badges');
    const badges = [...mine.querySelectorAll('.badges .badge')];
    return {badges: badges.map((badge) => badge.textContent),
            titles: badges.map((badge) => badge.title),
            abreast: badges.every((badge) => Math.abs(box(badge).top - box(badges[0]).top) < 1),
            apart: badges.slice(1).every((badge, at) => Math.abs(box(badge).left - box(badges[at]).right - 4) < 0.6),
            wrapped: !!holder && box(holder).right <= box(badges[badges.length - 1]).right + 0.5,
            folds: [...mine.querySelectorAll('.made')].map((fold) => [fold.querySelector('summary').textContent,
                                                                     fold.querySelector('.made-prompt').textContent]),
            figures: [...mine.querySelectorAll('.figures > figure')].length}; }"""


def title(number):
    return ("Name this picture in a message as @image.%d; hold it, or right-click it, to attach it to your "
            "next message" % number)


@pytest.fixture()
def room(page):  # noqa: F811
    page.add_script_tag(content=ATTACH_FAKES)
    page.add_script_tag(content=SHAPES)
    page.evaluate("""() => { fake.picture = (address) => { calls.push(["picture", address]);
        return Promise.resolve(served(address)); };
        // What the server says of the thread's messages, with nothing else moved: a
        // message drawn already is painted again, never made again.
        window.asItIs = (rows) => { fake.view.conversation.messages = rows; fake.announce(); }; }""")
    page.evaluate("openPlus()")
    return page


def test_each_of_your_pictures_carries_its_own_number_and_what_made_it(room):
    # Numbered as the server numbers them: the first, then the others once listed.
    first = dict(MINE, plus_more=[])
    room.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", BASE + [first])
    room.wait_for_function("$$('.bubble.mine').pop().querySelectorAll('.figures img[src]').length === 3")
    assert room.evaluate(YOURS) == {"badges": ["@image.4"], "titles": [title(4)], "abreast": True, "apart": True,
                                    "wrapped": True, "folds": [["Made by @krea.cat", "A grey cat on a sill"]],
                                    "figures": 3}
    room.evaluate("(rows) => asItIs(rows)", BASE + [MINE])
    room.wait_for_function("$$('.bubble.mine').pop().querySelectorAll('.badges .badge').length === 3")
    every = {"badges": ["@image.4", "@image.5", "@image.6"], "titles": [title(4), title(5), title(6)],
             "abreast": True, "apart": True, "wrapped": True,
             "folds": [["@image.4 · Made by @krea.cat", "A grey cat on a sill"],
                       ["@image.5 · Made by @krea.dog", "A dog in a hat"]],
             "figures": 3}
    assert room.evaluate(YOURS) == every
    # Painted again as it is: nothing twice.
    room.evaluate("(rows) => asItIs(rows)", BASE + [MINE])
    room.wait_for_timeout(120)
    assert room.evaluate(YOURS) == every
    # And back to the first alone: one badge, and its fold says only who made it.
    room.evaluate("(rows) => asItIs(rows)", BASE + [first])
    room.wait_for_function("$$('.bubble.mine').pop().querySelectorAll('.badges .badge').length === 1")
    assert room.evaluate(YOURS)["folds"] == [["Made by @krea.cat", "A grey cat on a sill"]]


FIGURES = "$$('.bubble.mine').pop().querySelectorAll('.figures > figure')"
MARKS = f"[...{FIGURES}].map((f) => f.getAttribute('data-attached'))"


def drawn_mine(page, mine):
    page.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", BASE + [mine])
    page.wait_for_function(f"[...{FIGURES}].length === {len(mine['attachment']['more']) + 1}")
    page.wait_for_function(f"[...{FIGURES}].filter((f) => !!f.querySelector('img[src]')).length >= 2")


def test_a_hold_on_any_of_your_pictures_attaches_that_one_with_what_made_it(room):
    drawn_mine(room, MINE)
    hold(room, ".bubble.mine .figures > figure", 1)
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 5}]
    assert room.evaluate("attachedNow().made") == {"macro": "krea.dog", "prompt": "A dog in a hat"}
    hold(room, ".bubble.mine .figures > figure", 2)
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 5}, {"kind": "image", "number": 6}]
    assert room.evaluate(MARKS) == [None, "true", "true"]
    # A second hold on one takes off that one, and only it.
    hold(room, ".bubble.mine .figures > figure", 2)
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 5}]
    assert room.evaluate(MARKS) == [None, "true", None]
    # Full screen, a hold attaches the one shown, by its own name.
    room.evaluate(f"forgeAssistant.plus.fullScreen({FIGURES}[2].querySelector('img'))")
    room.wait_for_timeout(120)
    viewer = "document.querySelector('.mc-plus-viewer').shadowRoot"
    spot = room.evaluate(f"() => {{ const r = {viewer}.querySelector('.tap').getBoundingClientRect();"
                         " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }")
    hold(room, None, at=spot)
    assert room.evaluate(f"{viewer}.querySelector('.toast').textContent") == (
        "@image.6 is attached to your next message")
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 5}, {"kind": "image", "number": 6}]


def test_a_picture_with_no_number_or_none_to_show_is_passed_over_and_the_rest_keep_their_own(room):
    mine = dict(MINE, plus_more=[0, 6, 7],
                attachment=dict(MINE["attachment"], more=[{"url": "/pic/x", "available": True, "name": "",
                                                           "made": DOG},
                                                          {"url": "", "available": False, "name": ""},
                                                          {"url": "/pic/7", "available": True, "name": ""}]))
    drawn_mine(room, mine)
    room.wait_for_function(f"!!{FIGURES}[3].querySelector('img[src]')")
    found = room.evaluate(YOURS)
    assert found["badges"] == ["@image.4", "@image.6", "@image.7"]
    # What made the one with no number is said with no name to it.
    assert found["folds"] == [["@image.4 · Made by @krea.cat", "A grey cat on a sill"],
                              ["Made by @krea.dog", "A dog in a hat"]]
    hold(room, ".bubble.mine .figures > figure", 1)
    assert room.evaluate("attachedAll()") == []
    hold(room, ".bubble.mine .figures > figure", 3)
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 7}]
    assert room.evaluate(MARKS) == [None, None, None, "true"]


def test_a_video_whose_upload_failed_gives_way_to_a_picture_without_asking(room):
    drawn_mine(room, MINE)
    room.evaluate("""() => { fake.view.draft.attachment = {localId: "v1", state: "failed", kind: "video",
        name: "beach.mp4", reason: "The video could not be read."}; fake.announce(); }""")
    hold(room, ".bubble.mine .figures > figure", 1)
    assert [c for c in room.evaluate("calls") if c[0] == "confirm"] == []
    assert room.evaluate("attachedAll()")[-1] == {"kind": "image", "number": 5}


def test_the_at_list_names_every_picture_of_yours(room):
    found = room.evaluate("""() => forgeAssistant.plus.referencesOf({conversation: {messages: [
        {role: "user", plus_picture: 2, plus_more: [3, 4]}, {role: "assistant", text: "Both."}]}}, new Map())
        .map((reference) => [reference.name, reference.detail])""")
    assert found == [["output.last", "The newest picture"], ["image.4", "Your picture"],
                     ["image.3", "Your picture"], ["image.2", "Your picture"]]
