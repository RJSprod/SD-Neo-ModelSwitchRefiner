"""Conversation+'s workspace, drawn and pressed, in Chromium (docs/28).

LLM Studio's Conversation+ is one room (``#mc-plus-room``) that
``javascript/forge_assistant_plus.js`` draws the conversation in, with the WanGP
studio's own class and what Conversation+ adds: the thread's switches, a card in
each reply for every macro it called, the @ list, the paperclip, the macros
manager on the pop-over and Snapshot as macro from the Forge Assistant's menu.
Here the real scripts -- the renderer, the shell (for the thinking box), the
studio, the pop-over and Conversation+'s own -- run against a stand-in of the
store and of the Conversation+ routes, and of the hidden capture box and button
LLM Studio puts on the page for Txt2Img.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# In the page's own order: this file before the studio's, as Forge loads them.
SCRIPTS = [ROOT / "javascript" / name for name in
           ("forge_assistant_markdown.js", "forge_assistant.js", "forge_assistant_plus.js",
            "forge_assistant_studio.js", "mc_sheet.js")]

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body { margin: 0; font: 14px sans-serif; --color-accent: rgb(37, 99, 235);
       --border-color-primary: rgb(200, 200, 200); --body-text-color: rgb(20, 20, 20); }
#mc-plus-room { display: flex; flex-direction: column; height: 640px; width: 760px; }
</style></head><body>
<div id="mc-plus-holder"><div id="mc-plus-room" class="mc-plus-room"><p>drawn by its script</p></div></div>
<div id="mc-plus-capture-token" style="display: none"><textarea></textarea></div>
<div id="mc-plus-capture-txt2img" style="display: none"><button>Snapshot txt2img</button></div>
</body></html>"""

GIF = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"

MACROS = [
    {"id": "m000000000001", "name": "krea.cat", "label": "Cats in Krea 2", "kind": "image",
     "family": "krea2", "target": "txt2img", "stitch": False, "guide": "Describe the cat.",
     "prompt": {"mode": "model", "text": ""}, "size": {"width": 1024, "height": 768, "mode": "fixed"},
     "loras": [{"name": "fluffy", "weight": 0.8}], "kind_label": "New picture",
     "family_label": "Krea 2", "target_label": "Txt2Img", "needs_picture": False,
     "makes_video": False, "kinds": ["image"], "default_guides": {"image": "Krea's guide."}},
    {"id": "m000000000002", "name": "ltx.move", "label": "", "kind": "frame_video",
     "family": "ltx23", "target": "wangp", "stitch": False, "guide": "Say what moves.",
     "prompt": {"mode": "model", "text": ""}, "size": None, "loras": [],
     "kind_label": "Video from a first frame", "family_label": "LTX 2.3",
     "target_label": "WanGP", "needs_picture": True, "makes_video": True,
     "kinds": ["video", "frame_video"], "default_guides": {"video": "v", "frame_video": "fv"}},
]

FAKES = r"""
window.calls = [];
window.answers = {};
const NS = window.forgeAssistant = window.forgeAssistant || {};
window.MACROS = __MACROS__;
window.GIF = "__GIF__";
window.fake = {
    view: {
        ready: true, connected: true, everConnected: true, idle: true, waiting: false,
        writing: false, stalled: false, error: "", capabilities: {vision: true},
        selection: {character: "Ada", thread: "t1", epoch: "e1"},
        conversation: {
            conversation: {character: "Ada", thread_id: "t1", title: "Cats", revision: "r1"},
            messages: [
                {index: 0, role: "user", text: "Make a cat."},
                {index: 1, role: "assistant", text: "Here it is."},
            ],
            // Conversation+'s threads are a bank of their own: the room is on one,
            // and lists them alone (t2 is an ordinary conversation's).
            threads: [{thread_id: "t1", title: "Cats", plus: true}, {thread_id: "t2", title: "Dogs"}],
            plus: {on: true},
        },
        characters: ["Ada"], draft: {text: "", attachment: null, draftVersion: 0},
        operation: null, cacheUpdate: false, cacheReading: null,
    },
    listeners: new Set(),
    snapshot() { return JSON.parse(JSON.stringify(this.view)); },
    subscribeState(fn) {
        this.listeners.add(fn);
        fn(this.snapshot());
        return () => this.listeners.delete(fn);
    },
    announce() { const view = this.snapshot(); this.listeners.forEach((fn) => fn(view)); },
    setPlusShown(on) { calls.push(["plusShown", on]); },
    setStudioShown(on) { calls.push(["studioShown", on]); },
    look() { calls.push(["look"]); return Promise.resolve(null); },
    refresh() { calls.push(["refresh"]); if (window.onRefresh) window.onRefresh(); this.announce(); return Promise.resolve(null); },
    setDraftText(text) { this.view.draft.text = text; },
    draft() { return this.view.draft; },
    submit() {
        calls.push(["submit", this.view.draft.text]);
        this.view.draft = {text: "", attachment: null, draftVersion: 1};
        this.announce();
        return Promise.resolve({ok: true});
    },
    stop(id) { calls.push(["stop", id]); return Promise.resolve({ok: true}); },
    // As the store does: the selection moves and is said at once, and the thread
    // is drawn once it is read -- here, at once, from `window.threads`, else with
    // nothing open.
    select(character, thread) {
        calls.push(["select", character, thread]);
        this.view.selection = {character, thread, epoch: "e-" + thread};
        const read = (window.threads || {})[thread];
        if (read) this.view.conversation = JSON.parse(JSON.stringify(read));
        else if (!thread) this.view.conversation = null;
        this.announce();
        return Promise.resolve(null);
    },
    createThread(character, options) {
        calls.push(["create", character, options || null]);
        const made = {conversation: {character, thread_id: "t9", title: "New", revision: "r9"},
                      messages: [], threads: [{thread_id: "t9", title: "New", plus: true}],
                      plus: {on: true}};
        window.threads = Object.assign({}, window.threads, {t9: made});
        window.plusThreads = (window.plusThreads || ["t1"]).concat(["t9"]);
        return this.select(character, "t9").then(() => (
            {ok: true, resulting_conversation: {character, thread_id: "t9"}}));
    },
    envelope(action, extra) {
        return Object.assign({conversation: {character: this.view.selection.character,
                                             thread_id: this.view.selection.thread},
                              payload: {}}, extra || {}, {action});
    },
    send(envelope) {
        // As it goes on the wire: what is undefined is left out.
        const sent = JSON.parse(JSON.stringify(envelope));
        calls.push(["send", sent.action, sent.target || null, sent.payload || {},
                    sent.expected_revision || null]);
        const answer = window.answers.send ? window.answers.send(envelope) : {ok: true};
        return Promise.resolve(JSON.parse(JSON.stringify(answer)));
    },
    picture(address) { calls.push(["picture", address]); return Promise.resolve(window.GIF); },
    request(path, options) {
        const settings = options || {};
        const method = settings.method || "GET";
        const body = settings.body ? JSON.parse(settings.body) : null;
        calls.push(["request", method, path, body]);
        const answer = window.serve(method, path, body);
        if (answer instanceof Error) return Promise.reject(answer);
        const copy = JSON.parse(JSON.stringify(answer));
        // An answer held on its way: `window.hold` names the path, `release()` lets it go.
        if (window.hold && path === window.hold) {
            return new Promise((resolve) => { window.release = () => resolve(copy); });
        }
        return Promise.resolve(copy);
    },
};
window.serve = (method, path, body) => {
    if (path === "/plus/macros" && method === "GET") {
        return {ok: true, macros: window.MACROS, can: {txt2img: true, img2img: false, wangp: true},
                kinds: {image: "New picture", edit: "Picture edit", video: "New video",
                        frame_video: "Video from a first frame"},
                families: {krea2: "Krea 2", moss: "MOSS-Image", ltx23: "LTX 2.3"},
                targets: {txt2img: "Txt2Img", img2img: "Img2Img", wangp: "WanGP"}};
    }
    if (path.indexOf("/plus/threads") === 0) {
        const ids = window.plusThreads || ["t1"];
        const titles = Object.assign({t1: "Cats"}, window.plusTitles || {});
        return {ok: true, threads: ids,
                listed: ids.map((id) => ({thread_id: id, title: titles[id] || "", updated: 0, pinned: false}))};
    }
    if (path === "/plus/thread" && method === "POST") {
        const plus = Object.assign({}, window.fake.view.conversation.plus, body);
        delete plus.character; delete plus.thread;
        window.fake.view.conversation.plus = plus;
        return {ok: true, on: !!plus.on, ask_first: !!plus.ask_first, pin: plus.pin || ""};
    }
    if (path.indexOf("/plus/jobs?") === 0) return window.answers.jobs || {ok: true, jobs: [], busy: false};
    const acted = /^\/plus\/jobs\/([^/]+)\/([a-z]+)$/.exec(path);
    if (acted) return window.answers.act || {ok: true, job: {id: acted[1], state: "queued", seq: 99, outputs: []}};
    if (path === "/plus/snapshot") return window.answers.snapshot;
    if (path === "/plus/macros" && method === "POST") {
        return window.answers.save || {ok: true, macro: Object.assign({}, window.MACROS[0], {name: body.name})};
    }
    if (path.indexOf("/plus/macros/") === 0) return {ok: true, macro: window.MACROS[0]};
    // Enhanced deep vision, as a machine that has not set it up answers (docs/30 §9.1).
    if (path === "/plus/spatial" && method === "GET") {
        return window.answers.spatial || {ok: true, on: false, quality: "compact", qualities: [],
                                          ready: false, setting_up: false, on_when_ready: false,
                                          runtime: {supported: true, ready: false, bytes: 0,
                                                    message: "Not installed", progress: {}}};
    }
    // How the language model and pictures use the card they share (docs/07 §96).
    if (path === "/plus/card" && method === "GET") {
        return window.answers.card || {ok: true, mode: "turns", shared: true, where: "", choices: [
            {value: "turns", label: "Switch"}, {value: "side", label: "Side by side"}]};
    }
    // Note what macros make, off as it ships (docs/28 §83).
    if (path === "/plus/made-notes" && method === "GET") {
        return window.answers.madeNotes || {ok: true, on: false, most: 8};
    }
    return new Error("no such route: " + method + " " + path);
};
NS.store = () => window.fake;
NS.shell = {
    // Several files at once go with one message: their names, and whose draft.
    pickFiles(files, into, tell) {
        calls.push(["picked", files.map((file) => file.name).join(","), into === window.fake]);
        if (typeof tell === "function") tell("picked here", "info");
    },
    tell(text, kind) { calls.push(["told", text, kind]); },
    openInStudio(thread) { calls.push(["open", thread]); return true; },
    // And which one a ✕ takes off, by its identity.
    dropAttachment(key, store, localId) {
        calls.push(["dropped", key, store === window.fake].concat(localId ? [localId] : []));
    },
};
window.mcShown = {say(text, kind, where) { calls.push(["logged", text, kind, where]); }};
window.root = () => document.getElementById("mc-plus-room").shadowRoot;
window.$ = (selector) => window.root().querySelector(selector);
window.$$ = (selector) => [...window.root().querySelectorAll(selector)];
window.requests = (method, prefix) => calls.filter((c) => c[0] === "request" && c[1] === method
                                                      && c[2].indexOf(prefix) === 0);
window.setPlus = (plus, messages) => {
    window.fake.view.conversation.plus = plus;
    if (messages) window.fake.view.conversation.messages = messages;
    window.fake.view.conversation.conversation.revision = "r" + Math.random();
    window.fake.announce();
};
window.openPlus = () => window.forgeAssistant.plus.look();
""".replace("__MACROS__", json.dumps(MACROS)).replace("__GIF__", GIF)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture()
def page(browser):
    made = browser.new_page(viewport={"width": 1000, "height": 760})
    made.route("http://plus.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    made.goto("http://plus.test/")
    for script in SCRIPTS:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=FAKES)
    yield made
    made.close()


def settle(page, ms=80):
    page.wait_for_timeout(ms)


def job(**fields):
    shown = {"id": "j1", "macro": "krea.cat", "family": "krea2", "kind": "image", "state": "done",
             "state_text": "Done", "status": "", "error": "", "seq": 3, "lane": "forge", "task": "",
             "prompt": "A grey cat on a sill", "draft": "a cat", "fixed": False, "refine": False,
             "outputs": [], "over": True}
    shown.update(fields)
    return shown


def reply_with(text, ids, extra=None):
    rows = [{"index": 0, "role": "user", "text": "Make a cat."},
            {"index": 1, "role": "assistant", "text": text, "plus_jobs": ids}]
    if extra:
        rows.extend(extra)
    return rows


def pick_run(page, run_id):
    """A tap on a run's tile in its reply's gallery: the card under the gallery is then
    that run's (2026-12-21, one card a reply, docs/28 §91.4). A single tap is the tile's
    once no second follows."""
    spot = page.evaluate("""(id) => { const tile = $(`.strip-item[data-run="${id}"]`);
        tile.scrollIntoView({block: 'nearest', inline: 'nearest'});
        const box = tile.getBoundingClientRect();
        return {x: box.left + box.width / 2, y: box.top + box.height / 2}; }""", run_id)
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 450)


def show_details(page, card=".job"):
    """A tap on a reply's card at its edge, a tap on its message: the message's actions shown
    and the card's details with them -- its heading, status, prompt and buttons -- hidden
    until then (2026-12-21, docs/28 §97, §98). A proposed card shows them always."""
    spot = page.evaluate("""(selector) => { const card = $(selector);
        card.scrollIntoView({block: 'nearest'});
        const box = card.getBoundingClientRect();
        return {x: box.left + 4, y: box.top + Math.min(box.height / 2, 60)}; }""", card)
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 150)


def test_the_room_draws_its_own_thread_with_conversation_pluss_controls(page):
    assert page.evaluate("openPlus()")
    settle(page)
    found = page.evaluate("""() => ({
        who: $(".who").textContent,
        macros: $(".more-menu .macros").textContent,
        switches: $$(".topbar .switch-text").map((n) => n.textContent),
        banner: $(".banner").hidden ? "" : $(".banner-text").textContent,
        threads: $$(".threads option").map((o) => o.textContent),
        light: document.getElementById("mc-plus-room").children.length,
        clip: !!$(".composer .clip"),
        shown: calls.filter((c) => c[0] === "plusShown"),
        studio: calls.filter((c) => c[0] === "studioShown")})""")

    assert found["who"] == "Ada"
    assert found["macros"] == "Macros…"
    # Every thread here is Conversation+'s: there is no switch to turn it on, and Ask
    # first is in Settings (2026-12-26).
    assert found["switches"] == ["BBox"]
    assert found["banner"] == ""
    # Its own bank alone: Dogs is an ordinary conversation's, LLM Studio's to list.
    assert found["threads"] == ["Cats"]
    assert found["clip"]
    # On screen, said as Conversation+'s and never as the WanGP studio's.
    assert found["shown"] == [["plusShown", True]]
    assert found["studio"] == []


BIRDS = {"conversation": {"character": "Ada", "thread_id": "t3", "title": "Birds", "revision": "r3"},
         "messages": [{"index": 0, "role": "user", "text": "Birds?"}],
         "threads": [{"thread_id": "t2", "title": "Dogs"}, {"thread_id": "t3", "title": "Birds", "plus": True},
                     {"thread_id": "t5", "title": "Fish", "plus": True}],
         "plus": {"on": True}}
FISH = dict(BIRDS, conversation=dict(BIRDS["conversation"], thread_id="t5", title="Fish", revision="r5"),
            messages=[{"index": 0, "role": "user", "text": "Fish?"}])


def on_an_ordinary_thread(page):
    """The room opened where LLM Studio's tab is: Dogs, an ordinary conversation."""
    page.evaluate("""([birds, fish]) => {
        window.threads = {t3: birds, t5: fish};
        window.plusThreads = ["t3", "t5"];
        window.plusTitles = {t3: "Birds", t5: "Fish"};
        fake.view.selection = {character: "Ada", thread: "t2", epoch: "e2"};
        fake.view.conversation = {conversation: {character: "Ada", thread_id: "t2", title: "Dogs",
            revision: "r2"}, messages: [{index: 0, role: "user", text: "Dogs?"}],
            threads: birds.threads, plus: {on: false}}; }""", [BIRDS, FISH])


def test_the_room_never_stays_on_an_ordinary_conversations_thread(page):
    on_an_ordinary_thread(page)
    page.evaluate("openPlus()")
    settle(page, 200)
    found = page.evaluate("""() => ({
        moves: calls.filter((c) => c[0] === "select").map((c) => c.slice(1)),
        threads: $$(".threads option").map((o) => o.textContent),
        words: $$(".bubble").map((n) => n.textContent),
        turned: requests("POST", "/plus/thread").length})""")
    # To the newest of its own; nothing of the ordinary thread's is turned into one.
    assert found["moves"] == [["Ada", "t3"]]
    assert found["threads"] == ["Birds", "Fish"]
    assert any("Birds?" in words for words in found["words"])
    assert not any("Dogs?" in words for words in found["words"])
    assert found["turned"] == 0


def test_the_room_goes_back_to_the_thread_it_was_left_on(page):
    page.evaluate("localStorage.setItem('forge-assistant:/:plus-room-thread:Ada', 't5')")
    on_an_ordinary_thread(page)
    page.evaluate("openPlus()")
    settle(page, 200)
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))") == [["Ada", "t5"]]
    # And a thread chosen in the room is the one it goes back to next time.
    page.evaluate("""() => { const select = $('.threads'); select.value = 't3';
        select.dispatchEvent(new Event('change')); }""")
    settle(page, 150)
    found = page.evaluate("""() => ({kept: localStorage.getItem('forge-assistant:/:plus-room-thread:Ada'),
        opened: calls.filter((c) => c[0] === 'open')})""")
    assert found["kept"] == "t3"
    # The room's alone: LLM Studio's tab stays where it is, the two being banks apart.
    assert found["opened"] == []


def test_a_reply_shows_its_calls_as_its_gallery_and_a_card_for_the_run(page):
    """A reply's calls are its gallery, never lines of its words (2026-12-21: "I have
    only one sub component "in reply card" gallery"; docs/28 §91.4): no "@krea.cat" in
    what it says, a tile in the gallery at the top of its one card for what the call
    made, and the card under it the run's."""
    page.evaluate("openPlus()")
    text = ('Here is your cat.\n\n<macro name="krea.cat">A grey cat on a sill</macro>\n'
            '[@image.3 made by @krea.cat]\n\nAnything else?')
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "ask_first": False, "pin": "",
         "jobs": {"j1": job(outputs=[{"kind": "image", "number": 3, "width": 64, "height": 48,
                                      "url": "/model-chain/conversation/v2/plus/output/j1/1"}])},
         "busy": False},
        reply_with(text, ["j1"])])
    settle(page, 150)
    found = page.evaluate("""() => { const reply = $(".bubble.reply");
        const card = reply.querySelector(".job");
        const tile = card.querySelector(".job-strip .strip-item");
        return {words: reply.querySelector(".text").textContent,
                html: reply.querySelector(".text").innerHTML,
                cards: reply.querySelectorAll(".job").length,
                top: card.firstElementChild.className,
                tiles: [...card.querySelectorAll(".strip-item")].map((one) => [one.dataset.run, one.dataset.key,
                                                                             one.classList.contains("current")]),
                // The card's own picture gives way to the gallery.
                media: [...card.querySelectorAll(".job-media")].every((node) => node.hidden),
                name: card.querySelector(".job-name").textContent,
                what: card.querySelector(".job-what").textContent,
                state: card.querySelector(".job-state").textContent,
                src: tile.querySelector(".job-out img").getAttribute("src"),
                // No words under it (2026-12-11, docs/28 §35): its number is said
                // where it takes no room.
                caption: !!tile.querySelector(".job-out figcaption"),
                title: tile.querySelector(".job-out").title,
                label: tile.getAttribute("aria-label"),
                alt: tile.querySelector(".job-out img").alt,
                tall: tile.querySelector(".job-out").getBoundingClientRect().height
                    - tile.querySelector(".job-frame").getBoundingClientRect().height,
                acts: [...card.querySelectorAll(".job-act")].map((b) => b.textContent),
                asked: calls.filter((c) => c[0] === "picture").map((c) => c[1])}; }""")

    assert "<macro" not in found["html"] and "&lt;macro" not in found["html"]
    # No call lines in the words: the call is the gallery's.
    assert "@krea.cat" not in found["words"] and "krea.cat" not in found["html"]
    assert "[@image.3" not in found["words"]
    assert "Here is your cat." in found["words"] and "Anything else?" in found["words"]
    assert found["cards"] == 1
    assert found["top"] == "job-strip"
    assert found["tiles"] == [["j1", "c0:1", True]]
    assert found["media"] is True
    assert found["name"] == "@krea.cat"
    assert found["what"] == "Krea 2 · New picture"
    assert found["state"] == "Done"
    assert found["src"] == GIF
    assert found["caption"] is False and found["alt"] == "@image.3"
    assert found["title"] == found["label"] == "Picture 1 · @image.3"
    assert abs(found["tall"]) < 1, "the picture is all of its figure: nothing under it"
    # A finished card whose prompt the model wrote can re-roll it (docs/28 §24).
    assert found["acts"] == ["Again", "Re-roll prompt"]
    # A reply's lone picture is asked for whole, once: the card's own hidden place for it
    # asks for nothing.
    assert found["asked"] == ["/model-chain/conversation/v2/plus/output/j1/1"]


def test_a_reply_being_written_never_shows_a_call_still_arriving(page):
    """No markup of a call flickers through the words of a reply being written, and no
    call is written in them at all (2026-12-21, docs/28 §91.4): a call is a frame of the
    reply's gallery, given once its macro's name is written whole."""
    page.evaluate("openPlus()")
    found = page.evaluate("""() => { const shown = forgeAssistant.plus.shownText;
        return [shown('Sure. <macro name="krea.cat">A grey ca', true),
                shown('Sure. <macro name="kre', true),
                shown('Sure. <mac', true),
                shown('Two: <macro name="a.b"/> and <macro name="c.d">x</macro>', false),
                shown('done\\n[@krea.cat did not run: no picture]\\nbye', false)]; }""")

    assert found[0] == "Sure."
    assert found[1] == "Sure."
    assert found[2] == "Sure."
    # The words round the calls stay; the calls are not written.
    assert " ".join(found[3].split()) == "Two: and"
    assert found[4] == "done\n\nbye" or found[4] == "done\nbye"
    assert not any("@" in text or "<" in text or "krea" in text for text in found)

    def written(text):
        page.evaluate("""(text) => { fake.view.conversation.messages = [{index: 0, role: 'user', text: 'A cat.'}];
            fake.view.operation = {id: 'op', terminal: false, targetIndex: 1, thinking: '', text: text};
            fake.view.conversation.conversation.revision = 'r' + Math.random(); fake.announce(); }""", text)
        settle(page, 150)
        return page.evaluate("""() => { const reply = $('.bubble.reply');
            return {words: reply ? reply.querySelector('.text').textContent : '',
                    frames: $$('.strip-item').map((tile) => [tile.dataset.key,
                                                             tile.classList.contains('waiting')])}; }""")

    # A name still arriving: neither in the words nor a frame.
    arriving = written('Sure. <macro name="kre')
    assert arriving["words"] == "Sure." and arriving["frames"] == []
    # Its name written: a frame waiting for its picture, the words as they were.
    named = written('Sure. <macro name="krea.cat">A grey ca')
    assert named["words"] == "Sure." and named["frames"] == [["c0:1", True]]


def test_ask_first_shows_the_prompt_to_change_and_run(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "ask_first": True, "pin": "",
         "jobs": {"j2": job(id="j2", state="proposed", state_text="Waiting for Run", prompt="",
                             draft="a cat by a window", over=False)}, "busy": False},
        reply_with('<macro name="krea.cat">a cat by a window</macro>', ["j2"])])
    settle(page, 120)
    box = page.locator("#mc-plus-room .job-prompt")
    assert box.input_value() == "a cat by a window"
    box.fill("a ginger cat by a window, morning light")
    # The reply drawn again keeps what was typed.
    page.evaluate("setPlus(fake.view.conversation.plus)")
    settle(page, 80)
    assert box.input_value() == "a ginger cat by a window, morning light"
    page.locator("#mc-plus-room [data-job-act=run]").click()
    settle(page, 120)
    found = page.evaluate("""() => ({run: requests("POST", "/plus/jobs/j2/run").map((c) => c[3]),
        acts: $$(".job-act").map((b) => b.textContent)})""")

    assert found["run"] == [{"prompt": "a ginger cat by a window, morning light"}]
    # The answer is a queued job: Cancel now, and its queue's Stop beside it.
    assert found["acts"] == ["Cancel", "Stop all images"]


def test_run_with_the_draft_untouched_sends_no_prompt_so_the_guide_still_writes_it(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "ask_first": True,
         "jobs": {"j14": job(id="j14", state="proposed", state_text="Waiting for Run", prompt="",
                              draft="a cat", refine=True, over=False)}},
        reply_with('<macro name="krea.cat">a cat</macro>', ["j14"])])
    settle(page, 120)
    page.locator("#mc-plus-room [data-job-act=run]").click()
    settle(page, 120)
    assert page.evaluate("requests('POST', '/plus/jobs/j14/run').map((c) => c[3])") == [{}]


def test_not_now_and_cancel_and_again_are_the_jobs_own(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j3": job(id="j3", state="proposed", state_text="Waiting for Run",
                                        over=False),
                              "j4": job(id="j4", state="running", state_text="Running…",
                                        status="Running in Forge…", over=False),
                              "j5": job(id="j5", state="failed", state_text="Failed",
                                        error="It needs a picture.")}},
        reply_with('<macro name="krea.cat">x</macro> <macro name="krea.cat">y</macro> '
                   '<macro name="krea.cat">z</macro>', ["j3", "j4", "j5"])])
    settle(page, 120)
    card = ("() => $$('.job').map((c) => [c.dataset.job, c.dataset.state, c.querySelector('.job-state').textContent,"
            " [...c.querySelectorAll('.job-act')].map((b) => b.textContent)])")
    # One card a reply, the run being made's until a tile is tapped (docs/28 §91.4); each
    # run's own buttons on it once it is tapped, and Stop all images while one is still
    # to be made, whichever is shown.
    assert page.evaluate(card) == [["j4", "running", "Running in Forge…", ["Cancel", "Stop all images"]]]
    states = []
    for run in ("j3", "j4", "j5"):
        pick_run(page, run)
        states.extend(page.evaluate(card))
    assert states == [["j3", "proposed", "Waiting for Run", ["Run", "Not now", "Stop all images"]],
                      ["j4", "running", "Running in Forge…", ["Cancel", "Stop all images"]],
                      ["j5", "failed", "Failed", ["Again", "Re-roll prompt", "Stop all images"]]]
    assert page.evaluate("$('.job').querySelector('.job-error').textContent") == "It needs a picture."
    pick_run(page, "j3")
    page.locator("#mc-plus-room [data-job=j3][data-job-act=dismiss]").click()
    pick_run(page, "j4")
    show_details(page)
    page.locator("#mc-plus-room [data-job=j4][data-job-act=cancel]").click()
    pick_run(page, "j5")
    page.locator("#mc-plus-room [data-job=j5][data-job-act=again]").click()
    settle(page, 150)
    done = page.evaluate("calls.filter((c) => c[0] === 'request' && c[1] === 'POST').map((c) => c[2])")
    assert "/plus/jobs/j3/dismiss" in done
    assert "/plus/jobs/j4/cancel" in done
    assert "/plus/jobs/j5/again" in done
    # Again runs in the thread whose card was pressed: a branch's card is the branch's.
    bodies = page.evaluate("calls.filter((c) => c[0] === 'request' && c[2] === '/plus/jobs/j5/again')"
                           ".map((c) => c[3])")
    assert [body.get("thread") for body in bodies] == ["t1"]


def test_an_active_job_is_asked_after_until_it_ends_and_the_reply_is_read_again(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j6": job(id="j6", state="queued", state_text="Queued", seq=1, over=False)},
         "busy": True},
        reply_with('<macro name="krea.cat">x</macro>', ["j6"])])
    page.evaluate("""() => { answers.jobs = {ok: true, busy: false, jobs: [{id: "j6", macro: "krea.cat",
        state: "done", state_text: "Done", seq: 5, family: "krea2", kind: "image", over: true,
        outputs: [{kind: "image", number: 4, url: "/model-chain/conversation/v2/plus/output/j6/1"}]}]};
        // What the server's snapshot says once the job has ended.
        window.onRefresh = () => { fake.view.conversation.plus.busy = false;
            fake.view.conversation.plus.jobs.j6 = answers.jobs.jobs[0]; }; }""")
    page.wait_for_timeout(2600)
    first = page.evaluate("""() => ({asked: requests("GET", "/plus/jobs?").map((c) => c[2]),
        state: $(".job-state").textContent})""")
    assert first["asked"] == ["/plus/jobs?character=Ada&thread=t1"] or \
        first["asked"][-1] == "/plus/jobs?character=Ada&thread=t1"
    assert first["state"] == "Done"
    page.wait_for_timeout(1500)
    refreshed = page.evaluate("calls.filter((c) => c[0] === 'refresh').length")
    assert refreshed >= 1
    # Over and not busy: nothing more is asked.
    count = len(page.evaluate("requests('GET', '/plus/jobs?')"))
    page.wait_for_timeout(2500)
    assert len(page.evaluate("requests('GET', '/plus/jobs?')")) == count


def test_a_job_the_reply_names_before_the_server_has_it_says_starting(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j7": {"id": "j7", "state": "gone", "over": True, "outputs": []}}, "busy": False},
        reply_with('<macro name="krea.cat">x</macro>', ["j7"])])
    settle(page, 100)
    assert page.evaluate("$('.job-state').textContent") == "Starting…"
    # Nothing to press on a job the server has not made yet.
    assert page.evaluate("$$('.job-act').length") == 0
    page.evaluate("""() => { answers.jobs = {ok: true, busy: true, jobs: [{id: "j7", macro: "krea.cat",
        state: "running", state_text: "Running…", seq: 2, over: false, outputs: []}]}; }""")
    page.wait_for_timeout(2500)
    assert page.evaluate("$('.job').dataset.state") == "running"


def test_a_running_forge_job_shows_forges_progress_and_no_live_preview(page):
    """Only how far: Forge's live preview is never asked for or drawn (2026-12-21: "the
    media should all be empty until real content arrives")."""
    progress = []

    def answer(route):
        progress.append(json.loads(route.request.post_data))
        route.fulfill(content_type="application/json", body=json.dumps({
            "active": True, "queued": False, "completed": False, "progress": 0.5, "eta": 3.2,
            "live_preview": GIF, "id_live_preview": 7, "textinfo": ""}))

    page.route("**/internal/progress", answer)
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j8": job(id="j8", state="running", state_text="Running…",
                                        task="task(plus-0123456789abcdef)", over=False)}, "busy": True},
        reply_with('<macro name="krea.cat">x</macro>', ["j8"])])
    page.wait_for_timeout(2000)
    found = page.evaluate("""() => ({state: $(".job-state").textContent,
        meter: !$(".job-meter").hidden, width: $(".job-fill").style.width,
        previews: $$(".job-preview").length, pictures: $$(".job img").length})""")

    assert progress and progress[0]["id_task"] == "task(plus-0123456789abcdef)"
    assert progress[0]["live_preview"] is False and progress[0]["id_live_preview"] == -1
    assert found["state"].startswith("50%") and "about 4 s left" in found["state"]
    assert found["meter"] and found["width"] == "50%"
    # Even a preview Forge sends unasked is drawn nowhere.
    assert found["previews"] == 0 and found["pictures"] == 0
    page.wait_for_timeout(1700)
    assert all(ask["live_preview"] is False and ask["id_live_preview"] == -1 for ask in progress)


def test_the_at_list_offers_macros_and_enter_chooses_without_sending(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j9": job(id="j9", outputs=[{"kind": "image", "number": 5, "url": "/x"}])}},
        reply_with('<macro name="krea.cat">x</macro>', ["j9"])])
    settle(page, 150)
    box = page.locator("#mc-plus-room .input")
    box.click()
    box.type("make it move @l")
    settle(page, 100)
    rows = page.evaluate("$$('.atlist .at-row .at-name').map((n) => n.textContent)")
    assert rows == ["@ltx.move"]
    page.keyboard.press("Enter")
    settle(page, 80)
    assert box.input_value() == "make it move @ltx.move "
    assert page.evaluate("$('.atlist').hidden")
    assert not page.evaluate("calls.filter((c) => c[0] === 'submit')")
    box.type("@")
    settle(page, 80)
    # Read from the box up, the likeliest first (2026-12-15: drawn the other way up).
    listed = page.evaluate("$$('.atlist .at-row .at-name').map((n) => n.textContent).reverse()")
    assert listed[:2] == ["@krea.cat", "@ltx.move"]
    assert "@image.5" in listed and "@output.last" in listed
    # The keys start on the likeliest, nearest the box; ↑ goes on to the next.
    page.keyboard.press("ArrowUp")
    page.keyboard.press("Tab")
    settle(page, 60)
    assert box.input_value() == "make it move @ltx.move @ltx.move "
    box.type("@zzz")
    settle(page, 60)
    assert page.evaluate("$('.atlist').hidden")
    page.keyboard.press("Enter")
    settle(page, 80)
    # With no list, Enter is the composer's: it sends.
    assert page.evaluate("calls.filter((c) => c[0] === 'submit').length") == 1


def test_the_switches_and_the_pin_are_the_threads(page):
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', jobs: {}})")
    settle(page, 150)
    options = page.evaluate("$$('.pinned option').map((o) => [o.value, o.textContent])")
    assert options == [["", "None"], ["krea.cat", "@krea.cat"], ["ltx.move", "@ltx.move"]]
    page.evaluate("$('.more-set .switch-input').click()")
    settle(page, 120)
    page.evaluate("""() => { const select = $('.pinned'); select.value = 'krea.cat';
        select.dispatchEvent(new Event('change')); }""")
    settle(page, 120)
    saved = page.evaluate("requests('POST', '/plus/thread').map((c) => c[3])")
    assert saved == [{"character": "Ada", "thread": "t1", "bbox": True},
                     {"character": "Ada", "thread": "t1", "pin": "krea.cat"}]
    assert page.evaluate("$('.pinned').value") == "krea.cat"


def test_a_refused_switch_says_why_and_goes_back(page):
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', jobs: {}})")
    settle(page, 120)
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) =>
        p === '/plus/thread' ? new Error('There is no macro called @gone.') : serve(m, p, b); }""")
    page.evaluate("""() => { const select = $('.pinned'); select.value = 'ltx.move';
        select.dispatchEvent(new Event('change')); }""")
    settle(page, 150)
    found = page.evaluate("""() => ({value: $('.pinned').value, line: $('.status .line').textContent,
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1])})""")
    assert found["value"] == ""
    assert found["line"] == "There is no macro called @gone."
    assert found["logged"] == ["There is no macro called @gone."]


def test_a_new_thread_here_is_a_conversation_plus_thread_from_the_start(page):
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("$('.head .new').click()")
    settle(page, 200)
    found = page.evaluate("""() => ({made: calls.filter((c) => c[0] === 'create'),
        saved: requests("POST", "/plus/thread").map((c) => c[3]),
        on: $('.threads').value,
        kept: localStorage.getItem('forge-assistant:/:plus-room-thread:Ada')})""")
    # Made one by the command that makes it, so no second request turns it on.
    assert found["made"] == [["create", "Ada", {"plus": True}]]
    assert found["saved"] == []
    assert found["on"] == "t9"
    assert found["kept"] == "t9"


def test_with_no_threads_of_its_own_the_room_offers_a_new_one(page):
    page.evaluate("""() => { window.plusThreads = [];
        fake.view.conversation.threads = [{thread_id: "t1", title: "Cats"}];
        fake.view.conversation.plus = {on: false}; }""")
    page.evaluate("openPlus()")
    settle(page, 200)
    found = page.evaluate("""() => ({
        moves: calls.filter((c) => c[0] === "select").map((c) => c.slice(1)),
        banner: $(".banner").hidden ? "" : $(".banner-text").textContent,
        offers: $$(".banner .banner-act").filter((n) => !n.hidden).map((n) => n.textContent),
        threads: $$(".threads option").map((o) => o.textContent),
        words: $$(".bubble").length})""")
    assert found["moves"] == [["Ada", ""]]
    assert found["banner"].startswith("No Conversation+ threads with Ada yet.")
    assert found["offers"] == ["New thread", "Learn"]
    assert found["threads"] == ["No Conversation+ threads yet"]
    assert found["words"] == 0
    page.evaluate("[...$$('.banner .banner-act')].find((n) => !n.hidden).click()")
    settle(page, 200)
    assert page.evaluate("calls.filter((c) => c[0] === 'create')") == [["create", "Ada", {"plus": True}]]
    assert page.evaluate("$('.banner').hidden") is True


def test_the_paperclip_hands_the_file_to_the_panels_own_for_the_rooms_draft(page):
    page.evaluate("openPlus()")
    settle(page)
    page.locator("#mc-plus-room .file").set_input_files(files=[{
        "name": "cat.png", "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n"}])
    settle(page, 80)
    # Into the room's own store: its drafts are its own bank's.
    assert page.evaluate("calls.filter((c) => c[0] === 'picked')") == [["picked", "cat.png", True]]
    # And several at once, what happened said on the room's own line.
    page.locator("#mc-plus-room .file").set_input_files(files=[
        {"name": name, "mimeType": "image/png", "buffer": b"\x89PNG\r\n\x1a\n"}
        for name in ("a.png", "b.png", "c.png")])
    settle(page, 80)
    assert page.evaluate("calls.filter((c) => c[0] === 'picked')")[-1] == ["picked", "a.png,b.png,c.png", True]
    assert page.evaluate("$('.status .line').textContent") == "picked here"



def test_the_rooms_cross_takes_the_attachment_off_the_rooms_own_draft(page):
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("""() => { fake.view.draft.attachment = {localId: "a1", state: "ready", name: "cat.png",
        kind: "picture"}; fake.announce(); }""")
    settle(page, 80)
    assert page.evaluate("$('.attached').hidden") is False
    page.evaluate("$('.attached [data-drop]').click()")
    settle(page, 80)
    # The room's store, not the panel's: its drafts are its own bank's.
    assert page.evaluate("calls.filter((c) => c[0] === 'dropped')") == [["dropped", "Ada\u0000t1", True, "a1"]]


def test_a_picture_of_yours_carries_its_number(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {}},
        [{"index": 0, "role": "user", "text": "Edit this", "plus_picture": 2},
         {"index": 1, "role": "assistant", "text": "Done."}]])
    settle(page, 120)
    assert page.evaluate("$('.bubble.mine .badge').textContent") == "@image.2"


def test_a_video_of_yours_carries_its_own_number(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {}},
        [{"index": 0, "role": "user", "text": "Watch this", "plus_video": 3},
         {"index": 1, "role": "assistant", "text": "Done."}]])
    settle(page, 120)
    badge = page.evaluate("(() => { const b = $('.bubble.mine .badge'); "
                          "return [b.textContent, b.title]; })()")
    # Named in a message as its number; a hold, or a right click, attaches it (docs/28 §21).
    assert badge == ["@video.3", "Name this video in a message as @video.3; hold it, or right-click it, "
                                 "to attach it to your next message"]


def tap(page, selector):
    """A tap on the words of a message: what opens its actions."""
    page.evaluate("""(selector) => { const node = $(selector);
        const words = node.querySelector('.text, p') || node;
        words.dispatchEvent(new MouseEvent('click', {bubbles: true, composed: true})); }""", selector)


def test_a_message_shows_its_actions_only_once_it_is_tapped(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    # The newest reply too waits for its tap.
    assert page.evaluate("$$('.actions').length") == 0
    tap(page, ".bubble.reply")
    settle(page, 80)
    assert page.evaluate("$$('.bubble.reply .actions button').map((b) => b.textContent)") == [
        "Retry", "Continue", "Branch", "New thread", "Copy", "Delete", "Delete from here"]
    # A message of yours has Edit for Retry and Continue; one tapped puts the other's away.
    tap(page, ".bubble.mine")
    settle(page, 80)
    found = page.evaluate("""() => ({mine: $$('.bubble.mine .actions button').map((b) => b.textContent),
        reply: $$('.bubble.reply .actions').length})""")
    assert found["mine"] == ["Edit", "Branch", "New thread", "Copy", "Delete", "Delete from here"]
    assert found["reply"] == 0
    # Tapped again, put away.
    tap(page, ".bubble.mine")
    settle(page, 80)
    assert page.evaluate("$$('.actions').length") == 0


def test_a_message_of_yours_the_thread_does_not_hold_yet_offers_nothing(page):
    """Your message is drawn from the moment Send is accepted (the store's `sentRow`),
    before the thread holds it: a tap on it opens nothing, since nothing it offers
    could reach it yet (2026-12-10)."""
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {}},
        reply_with("Here.", [], extra=[{"index": 2, "role": "user", "text": "And now?", "active": 0,
                                        "versions": ["And now?"], "sending": True}])])
    settle(page, 120)
    press = """(at) => { const node = $$('.bubble.mine')[at];
        const words = node.querySelector('.text, p') || node;
        words.dispatchEvent(new MouseEvent('click', {bubbles: true, composed: true}));
        return node.textContent.trim(); }"""
    assert page.evaluate(press, 1).startswith("And now?")
    settle(page, 80)
    assert page.evaluate("$$('.actions').length") == 0
    # Your earlier message, the thread's own, still opens its row.
    page.evaluate(press, 0)
    settle(page, 80)
    assert page.evaluate("$$('.bubble.mine .actions').length") == 1


def test_copy_copies_a_replys_words_without_markup(page):
    page.evaluate("""() => Object.defineProperty(navigator, "clipboard", {configurable: true, value: {
        writeText(text) { calls.push(["copied", text]); return Promise.resolve(); }}})""")
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j1": job()}},
        reply_with('Here.\n<macro name="krea.cat">A cat</macro>\n[@image.3 made by @krea.cat]', ["j1"])])
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .copy').click()")
    settle(page, 120)
    copied = page.evaluate("calls.filter((c) => c[0] === 'copied').map((c) => c[1])")
    # Its words as shown: its call is its gallery's, not a line of them (docs/28 §91.4).
    assert copied == ["Here."]


def test_continue_carries_the_newest_reply_on_where_it_is(page):
    page.evaluate("""() => { answers.send = () => ({ok: true,
        resulting_conversation: {character: "Ada", thread_id: "t1"}}); }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .continue').click()")
    settle(page, 150)
    found = page.evaluate("""() => ({sent: calls.filter((c) => c[0] === 'send'),
        moves: calls.filter((c) => c[0] === 'select').length, open: $$('.actions').length})""")
    assert found["sent"] == [["send", "continue", {"index": 1}, {},
                              {"kind": "legacy", "fingerprint": "r1"}]]
    assert found["moves"] == 0
    assert found["open"] == 0


def test_branch_and_continue_on_an_earlier_reply_go_to_the_new_thread(page):
    page.evaluate("""() => {
        window.threads = {t7: {conversation: {character: "Ada", thread_id: "t7", title: "Cats (2)",
            revision: "r7"}, messages: [{index: 0, role: "user", text: "Make a cat."}],
            threads: [{thread_id: "t1", title: "Cats", plus: true},
                      {thread_id: "t7", title: "Cats (2)", plus: true}], plus: {on: true}}};
        answers.send = (envelope) => ({ok: true, resulting_conversation: {character: "Ada", thread_id: "t7"}});
    }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    asked = len(page.evaluate("requests('GET', '/plus/threads')"))
    page.evaluate("$('.bubble.mine .actions .branch').click()")
    settle(page, 200)
    found = page.evaluate("""() => ({sent: calls.filter((c) => c[0] === 'send').map((c) => c.slice(1, 3)),
        moves: calls.filter((c) => c[0] === 'select').map((c) => c.slice(1)),
        line: $('.status .line').textContent, on: $('.threads').value,
        kept: localStorage.getItem('forge-assistant:/:plus-room-thread:Ada')})""")
    assert found["sent"] == [["branch", {"index": 0}]]
    assert found["moves"] == [["Ada", "t7"]]
    assert found["line"] == "A branch of the thread, from that message."
    assert found["on"] == "t7"
    assert found["kept"] == "t7"
    # Its bank is read again, so the branch is listed with the rest.
    assert len(page.evaluate("requests('GET', '/plus/threads')")) > asked



def test_continue_on_an_earlier_reply_goes_to_the_branch_it_is_carried_on_in(page):
    page.evaluate("""() => {
        fake.view.conversation.messages = [
            {index: 0, role: "user", text: "Make a cat."}, {index: 1, role: "assistant", text: "Here it is."},
            {index: 2, role: "user", text: "And a dog."}, {index: 3, role: "assistant", text: "Here he is."}];
        window.threads = {t8: {conversation: {character: "Ada", thread_id: "t8", title: "Cats (2)",
            revision: "r8"}, messages: [{index: 0, role: "user", text: "Make a cat."},
                                        {index: 1, role: "assistant", text: "Here it is, and more."}],
            threads: [{thread_id: "t1", title: "Cats", plus: true},
                      {thread_id: "t8", title: "Cats (2)", plus: true}], plus: {on: true}}};
        answers.send = () => ({ok: true, resulting_conversation: {character: "Ada", thread_id: "t8"}});
    }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    # The first reply: an earlier one, which the server carries on in a branch.
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .continue').click()")
    settle(page, 200)
    found = page.evaluate("""() => ({sent: calls.filter((c) => c[0] === 'send').map((c) => c.slice(1, 3)),
        moves: calls.filter((c) => c[0] === 'select').map((c) => c.slice(1)),
        line: $('.status .line').textContent, on: $('.threads').value,
        kept: localStorage.getItem('forge-assistant:/:plus-room-thread:Ada')})""")
    assert found == {"sent": [["continue", {"index": 1}]], "moves": [["Ada", "t8"]],
                     "line": "Carried on in a branch: ‹ › beside the reply goes back.", "on": "t8", "kept": "t8"}


def test_delete_and_delete_from_here_ask_for_a_second_press(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .delete_from').click()")
    settle(page, 60)
    armed = page.evaluate("""() => ({text: $('.bubble.mine .actions .delete_from').textContent,
        sent: calls.filter((c) => c[0] === 'send').length})""")
    # Two messages from here: the count is said, and nothing is sent yet.
    assert armed == {"text": "Delete 2? Press again", "sent": 0}
    page.evaluate("$('.bubble.mine .actions .delete_from').click()")
    settle(page, 150)
    found = page.evaluate("""() => ({sent: calls.filter((c) => c[0] === 'send').map((c) => c.slice(1, 4)),
        line: $('.status .line').textContent})""")
    # The count goes with it, for the server to check against the thread as it is.
    assert found["sent"] == [["delete_from", {"index": 0}, {"confirm_count": 2}]]
    assert found["line"] == "Deleted 2 messages."


def test_delete_says_one_and_an_unpressed_second_press_lapses(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .delete').click()")
    settle(page, 60)
    assert page.evaluate("$('.bubble.reply .actions .delete').textContent") == "Delete? Press again"
    page.wait_for_timeout(3200)
    # Unpressed, it lapses: the next press asks again.
    assert page.evaluate("$('.bubble.reply .actions .delete').textContent") == "Delete"
    page.evaluate("$('.bubble.reply .actions .delete').click()")
    settle(page, 60)
    page.evaluate("$('.bubble.reply .actions .delete').click()")
    settle(page, 150)
    found = page.evaluate("""() => ({sent: calls.filter((c) => c[0] === 'send').map((c) => c.slice(1, 4)),
        line: $('.status .line').textContent})""")
    assert found["sent"] == [["delete_message", {"index": 1}, {}]]
    assert found["line"] == "Deleted."


def test_a_refused_action_says_why_in_amber_and_in_the_log(page):
    page.evaluate("""() => { answers.send = () => ({ok: false,
        error: {message: "This thread changed while you were reading it."}}); }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .branch').click()")
    settle(page, 150)
    found = page.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind'),
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1]),
        moves: calls.filter((c) => c[0] === 'select').length})""")
    assert found["line"] == "This thread changed while you were reading it."
    assert found["kind"] == "warn"
    assert found["logged"] == ["This thread changed while you were reading it."]
    assert found["moves"] == 0


def test_new_thread_from_a_message_starts_one_of_conversation_pluss(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .new').click()")
    settle(page, 200)
    assert page.evaluate("calls.filter((c) => c[0] === 'create')") == [["create", "Ada", {"plus": True}]]
    assert page.evaluate("$('.threads').value") == "t9"


def test_the_menu_offers_snapshot_on_the_three_tabs_and_nowhere_else(page):
    found = page.evaluate("""() => { const shell = {groupLabel: (t) => { const n = document.createElement('div');
            n.textContent = t; return n; }, closeMenu() {}};
        const on = (w) => forgeAssistant.plus.menuItems(shell, w).map((n) => n.textContent);
        return {t2i: on('tab_txt2img'), i2i: on('tab_img2img'), wangp: on('tab_wangp'),
                extras: on('tab_extras'), none: on('')}; }""")

    assert found["t2i"][0] == "Macros"
    assert found["t2i"][1].startswith("Snapshot as macro")
    assert "Txt2Img" in found["t2i"][1]
    assert found["i2i"][1].startswith("Snapshot as macro") and "Img2Img" in found["i2i"][1]
    assert "WanGP" in found["wangp"][1]
    assert found["extras"] == [] and found["none"] == []


SHEET = [
    {"key": "size", "name": "Size", "value": "1024x1024", "type": "size"},
    {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 27},
    {"key": "sampler", "name": "Sampler", "value": "Euler", "type": "choice", "at": 28,
     "choices": ["Euler", "DPM++ 2M"]},
    {"key": "seed", "name": "Seed", "value": 1234, "type": "int", "at": 31},
    {"key": "hires_fix", "name": "Hires. fix", "value": False, "type": "bool", "at": 10},
    {"key": "model", "name": "Model", "value": "krea2.safetensors", "type": "fixed"},
    {"key": "clip_skip", "name": "Clip skip", "value": 2, "type": "int", "option": True, "default": 1},
    {"key": "rng", "name": "RNG", "value": "GPU", "type": "text", "option": True, "default": "GPU"},
    {"key": "eta", "name": "Eta", "value": 0.0, "type": "float", "option": True, "default": 0.0},
]

SNAPSHOT = {"ok": True, "preview": "p1", "target": "txt2img", "target_label": "Txt2Img",
            "family": "krea2", "family_label": "Krea 2", "stitch": False,
            "kinds": [{"value": "image", "label": "New picture"}], "kind": "image",
            "name": "krea2.picture", "guides": {"image": "Krea's guide."}, "size_modes": False,
            "prompt": "a cat", "size": {"width": 1024, "height": 1024},
            "loras": [{"name": "fluffy", "weight": 0.7}], "model_label": "krea2.safetensors",
            # As the server answers since 2026-12-09: nothing ticked until the user ticks it.
            "sheet": SHEET, "editable": []}


def test_snapshot_presses_the_capture_and_saves_the_form(page):
    page.evaluate("""(answer) => { answers.snapshot = answer;
        const box = document.querySelector('#mc-plus-capture-token textarea');
        document.querySelector('#mc-plus-capture-txt2img button').addEventListener('click', () =>
            calls.push(['captured', box.value])); }""", SNAPSHOT)
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)
    found = page.evaluate("""() => { const sheet = document.querySelector('.mc-sheet-plus');
        return {asked: requests('POST', '/plus/snapshot').map((c) => c[3]),
                captured: calls.filter((c) => c[0] === 'captured').map((c) => c[1]),
                name: sheet.querySelector('.mc-plus-name input').value,
                facts: [...sheet.querySelectorAll('.mc-plus-fact')].map((n) => n.textContent),
                guide: sheet.querySelector('.mc-plus-guide').value,
                loras: [...sheet.querySelectorAll('.mc-plus-lora-name')].map((n) => n.value)}; }""")

    assert len(found["asked"]) == 1 and found["asked"][0]["source"] == "txt2img"
    token = found["asked"][0]["token"]
    assert len(token) == 32 and found["captured"] == [token]
    assert found["name"] == "krea2.picture"
    assert found["facts"] == ["krea2.safetensors", "Krea 2", "Txt2Img"]
    assert found["guide"] == "Krea's guide."
    assert found["loras"] == ["fluffy"]
    page.locator(".mc-sheet-plus .mc-plus-name input").fill("krea.portrait")
    page.locator(".mc-sheet-plus .mc-sheet-save").click()
    settle(page, 200)
    saved = page.evaluate("requests('POST', '/plus/macros').filter((c) => c[2] === '/plus/macros')"
                          ".map((c) => c[3])")
    assert saved == [{"preview": "p1", "name": "krea.portrait", "label": "", "kind": "image",
                      "prompt": {"mode": "model", "text": "a cat"},
                      "size": {"width": 1024, "height": 1024, "mode": "fixed"},
                      "loras": [{"name": "fluffy", "weight": 0.7}],
                      "editable": [], "guide": "Krea's guide.",
                      # The recommended sizes unticked: none (this answer offers none).
                      "sizes_off": [],
                      # A Forge macro's literals: none in this snapshot's answer.
                      "literals": {"positive": "", "negative": ""}}]
    assert page.evaluate("document.querySelector('.mc-sheet-plus')") is None


SETTINGS_SHOWN = """() => { const sheet = [...document.querySelectorAll('.mc-sheet-plus')].pop();
    const rows = (holder) => [...holder.querySelectorAll(':scope > .mc-plus-setting')].map((row) => {
        const tick = row.querySelector('input.mc-plus-setting-tick');
        return [row.querySelector('.mc-plus-setting-name').textContent,
                row.querySelector('.mc-plus-setting-value').textContent,
                tick ? tick.checked : null]; });
    const list = sheet.querySelector('.mc-plus-settings-rows');
    const more = sheet.querySelector('.mc-plus-settings-more');
    return {said: sheet.querySelector('.mc-plus-settings-said').textContent,
            listed: !sheet.querySelector('.mc-plus-settings-list').hidden,
            rows: list ? rows(list) : [], folded: more ? rows(more) : [],
            more: more ? more.querySelector('summary').textContent : "",
            retake: !!sheet.querySelector('.mc-plus-retake')}; }"""


def test_a_snapshot_shows_its_settings_and_the_ones_the_model_may_change(page):
    page.evaluate("(answer) => { answers.snapshot = answer; }", SNAPSHOT)
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)
    found = page.evaluate(SETTINGS_SHOWN)
    assert found["said"] == "9 settings kept · the model may change none of them"
    assert found["rows"] == [["Size", "1024x1024", False], ["Steps", "30", False],
                             ["Sampler", "Euler", False], ["Seed", "a new one each run", False],
                             ["Hires. fix", "off", False], ["Model", "krea2.safetensors", None],
                             ["Clip skip", "2", False]]
    # The Settings page's settings at their defaults are what every picture has: folded.
    assert found["more"] == "2 more at the Settings page's defaults"
    assert found["folded"] == [["RNG", "GPU", False], ["Eta", "0", False]]
    # A new macro is not taken again: it is being taken.
    assert found["retake"] is False

    sheet = page.locator(".mc-sheet-plus")
    # The field holds several controls: a press on its words ticks none of them.
    sheet.locator(".mc-plus-settings-said").click()
    assert page.evaluate(SETTINGS_SHOWN)["said"] == found["said"]
    sheet.locator(".mc-plus-settings-list > summary").click()
    sheet.locator("[data-setting=steps]").click()
    sheet.locator("[data-setting=seed]").click()
    # A press on a setting's words ticks it, as on its box.
    sheet.locator(".mc-plus-setting", has_text="Hires. fix").locator(".mc-plus-setting-name").click()
    sheet.locator(".mc-plus-settings-more > summary").click()
    sheet.locator("[data-setting=rng]").click()
    assert page.evaluate(SETTINGS_SHOWN)["said"] == \
        "9 settings kept · the model may change steps, seed, hires_fix, rng"
    # And a second press unticks it.
    sheet.locator("[data-setting=seed]").click()
    assert page.evaluate(SETTINGS_SHOWN)["said"] == \
        "9 settings kept · the model may change steps, hires_fix, rng"
    sheet.locator(".mc-sheet-save").click()
    settle(page, 200)
    saved = page.evaluate("requests('POST', '/plus/macros').filter((c) => c[2] === '/plus/macros')"
                          ".map((c) => c[3].editable)")
    assert saved == [["steps", "hires_fix", "rng"]]


def test_a_macro_saved_before_its_settings_says_to_take_it_again(page):
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    found = page.evaluate(SETTINGS_SHOWN)
    assert found["said"].startswith("Saved before a macro kept its settings: take its snapshot again")
    assert found["listed"] is False and found["retake"] is True
    page.locator(".mc-sheet-plus").last.locator(".mc-sheet-save").click()
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/macros/').map((c) => c[3].editable)") == [[]]


def test_retake_snapshot_takes_the_tabs_settings_again_and_shows_them(page):
    retaken = dict(MACROS[0], sheet=SHEET, editable=["steps", "rng"])
    page.evaluate("""(answer) => { answers.snapshot = answer;
        const box = document.querySelector('#mc-plus-capture-token textarea');
        document.querySelector('#mc-plus-capture-txt2img button').addEventListener('click', () =>
            calls.push(['captured', box.value])); }""", {"ok": True, "macro": retaken})
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    before = len(page.evaluate("requests('GET', '/plus/macros')"))
    editor = page.locator(".mc-sheet-plus").last
    editor.locator(".mc-plus-guide").fill("My own guide.")
    editor.locator(".mc-plus-retake").click()
    settle(page, 250)
    asked = page.evaluate("requests('POST', '/plus/snapshot').map((c) => c[3])")
    assert len(asked) == 1 and asked[0]["source"] == "txt2img" and asked[0]["macro"] == "m000000000001"
    assert page.evaluate("calls.filter((c) => c[0] === 'captured').map((c) => c[1])") == [asked[0]["token"]]
    found = page.evaluate(SETTINGS_SHOWN)
    assert found["said"] == "9 settings kept · the model may change steps, rng"
    # A setting at the Settings page's default the model may change is not folded away.
    assert ["RNG", "GPU", True] in found["rows"] and found["folded"] == [["Eta", "0", False]]
    assert editor.locator(".mc-sheet-message").text_content() == \
        "@krea.cat's settings were taken again from Txt2Img as it is now."
    # The list behind it is read again; the guide typed meanwhile is still there to save.
    assert len(page.evaluate("requests('GET', '/plus/macros')")) > before
    assert editor.locator(".mc-plus-guide").input_value() == "My own guide."
    editor.locator(".mc-sheet-save").click()
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/macros/').map((c) => [c[3].editable, c[3].guide])") == [
        [["steps", "rng"], "My own guide."]]


def test_a_refused_retake_says_why_and_a_wangp_macro_saves_wangps_form_first(page):
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) => p === '/plus/snapshot'
        ? new Error('@ltx.move is a LTX 2.3 macro, and the snapshot is of MiniMax H3.') : serve(m, p, b);
        window.minipaintWanGP = {saveForSend(reason) { calls.push(['saved', reason]);
                                                      return Promise.resolve({ok: true}); }}; }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-retake").click()
    settle(page, 250)
    found = page.evaluate("""() => ({asked: requests('POST', '/plus/snapshot').map((c) => c[3]),
        saved: calls.filter((c) => c[0] === 'saved').map((c) => c[1]),
        said: [...document.querySelectorAll('.mc-sheet-plus')].pop().querySelector('.mc-sheet-message').textContent,
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1]),
        again: [...document.querySelectorAll('.mc-sheet-plus')].pop().querySelector('.mc-plus-retake').disabled})""")
    assert found["saved"] == ["snapshot as macro"]
    assert found["asked"] == [{"source": "wangp", "macro": "m000000000002"}]
    assert found["said"] == "@ltx.move is a LTX 2.3 macro, and the snapshot is of MiniMax H3."
    assert found["logged"] == [found["said"]]
    assert found["again"] is False


def test_a_card_says_what_its_call_changed_and_the_list_what_may_change(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j10": job(id="j10", changes={"steps": 40, "sampler": "DPM++ 2M"}),
                              "j11": job(id="j11", changes={})}},
        reply_with('<macro name="krea.cat" steps="40" sampler="DPM++ 2M">x</macro> '
                   '<macro name="krea.cat">y</macro>', ["j10", "j11"])])
    settle(page, 120)
    # One card a reply, showing the run tapped in its gallery (docs/28 §91.4).
    changes = "$$('.job').map((c) => [...c.querySelectorAll('.job-changes')].map((n) => n.textContent))"
    changed = []
    for run in ("j10", "j11"):
        pick_run(page, run)
        changed.extend(page.evaluate(changes))
    assert changed == [["Changed: steps 40 · sampler DPM++ 2M"], []]
    page.evaluate("() => { window.MACROS[0].editable = ['size', 'steps', 'sampler', 'seed', 'cfg_scale']; }")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    extras = page.evaluate("[...document.querySelectorAll('.mc-sheet-plus .mc-plus-macro-extras')]"
                           ".map((n) => n.textContent)")
    assert extras[0].endswith("The model may change size, steps, sampler, seed…")


def test_a_refused_snapshot_says_why_on_the_sheet_and_in_the_log(page):
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) => p === '/plus/snapshot'
        ? new Error('Macros are made of MOSS-Image or Krea 2, and the loaded checkpoint is neither.')
        : serve(m, p, b); }""")
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)
    found = page.evaluate("""() => ({said: document.querySelector('.mc-sheet-plus .mc-sheet-message').textContent,
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1])})""")
    assert found["said"].startswith("Macros are made of MOSS-Image or Krea 2")
    assert found["logged"] == [found["said"]]


def test_a_tab_whose_capture_is_not_on_the_page_is_refused_without_asking(page):
    # The page carries Txt2Img's capture alone: Img2Img's Generate was not found when
    # LLM Studio was built, or LLM Studio's tab is not on the page.
    page.evaluate("() => { forgeAssistant.plus.snapshot('img2img'); }")
    settle(page, 200)
    found = page.evaluate("""() => ({said: document.querySelector('.mc-sheet-plus .mc-sheet-message').textContent,
        asked: requests('POST', '/plus/snapshot').length,
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1])})""")
    assert found["said"].startswith("Conversation+'s capture of Img2Img is not on this page.")
    assert "LLM Studio's tab" in found["said"]
    assert found["asked"] == 0
    assert found["logged"] == [found["said"]]


def test_the_manager_lists_edits_and_deletes_macros(page):
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    found = page.evaluate("""() => { const sheet = document.querySelector('.mc-sheet-plus');
        return {names: [...sheet.querySelectorAll('.mc-plus-macro-name')].map((n) => n.textContent),
                facts: [...sheet.querySelectorAll('.mc-plus-macro-facts')].map((n) => n.textContent),
                from: [...sheet.querySelectorAll('[data-source]')].map((n) => [n.textContent, n.disabled])}; }""")
    assert found["names"] == ["@krea.cat", "@ltx.move"]
    assert found["facts"][0] == "Krea 2 · New picture · Txt2Img"
    assert found["from"] == [["Txt2Img", False], ["Img2Img", True], ["WanGP", False]]

    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    editor = page.locator(".mc-sheet-plus").last
    assert editor.locator(".mc-plus-name input").input_value() == "krea.cat"
    assert editor.locator(".mc-plus-lora-weight").input_value() == "0.8"
    editor.locator(".mc-plus-field input.mc-plus-input").nth(1).fill("Cats, any light")
    editor.locator(".mc-sheet-save").click()
    settle(page, 200)
    updated = page.evaluate("requests('POST', '/plus/macros/').map((c) => [c[2], c[3].label, c[3].size])")
    assert updated == [["/plus/macros/m000000000001", "Cats, any light",
                        {"width": 1024, "height": 768, "mode": "fixed"}]]

    page.locator(".mc-sheet-plus .mc-plus-delete").first.click()
    settle(page, 100)
    page.locator(".mc-sheet-plus .mc-sheet-discard").click()
    settle(page, 200)
    assert page.evaluate("requests('DELETE', '/plus/macros/').map((c) => c[2])") == [
        "/plus/macros/m000000000001"]


def test_an_edited_macro_closed_unsaved_is_asked_about(page):
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    editor = page.locator(".mc-sheet-plus").last
    editor.locator(".mc-plus-guide").fill("A new guide.")
    editor.locator(".mc-plus-cancel").click()
    settle(page, 100)
    assert page.locator(".mc-sheet-confirm").last.is_visible()
    page.locator(".mc-sheet-confirm").last.locator(".mc-sheet-discard").click()
    settle(page, 150)
    assert page.locator(".mc-sheet-plus").count() == 1
    assert page.evaluate("requests('POST', '/plus/macros/')") == []


def test_leaving_the_screen_stops_saying_it_is_on_screen(page):
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("document.getElementById('mc-plus-holder').style.display = 'none'")
    settle(page, 150)
    assert page.evaluate("calls.filter((c) => c[0] === 'plusShown')") == [["plusShown", True],
                                                                           ["plusShown", False]]


def test_nothing_is_asked_while_the_room_is_off_screen(page):
    progress = []

    def answer(route):
        progress.append(1)
        route.fulfill(content_type="application/json", body=json.dumps({"active": True, "progress": 0.2}))

    page.route("**/internal/progress", answer)
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j13": job(id="j13", state="running", state_text="Running…",
                                         task="task(plus-0000000000000013)", over=False)}, "busy": True},
        reply_with('<macro name="krea.cat">x</macro>', ["j13"])])
    page.evaluate("""() => { answers.jobs = {ok: true, busy: true,
        jobs: [Object.assign({}, fake.view.conversation.plus.jobs.j13)]}; }""")
    page.wait_for_timeout(2300)
    assert page.evaluate("requests('GET', '/plus/jobs?').length") >= 1 and progress
    page.evaluate("document.getElementById('mc-plus-holder').style.display = 'none'")
    settle(page, 150)
    asked, shown = page.evaluate("requests('GET', '/plus/jobs?').length"), len(progress)
    # Drawn again while away: still nothing is asked.
    page.evaluate("setPlus(fake.view.conversation.plus)")
    page.wait_for_timeout(2600)
    assert page.evaluate("requests('GET', '/plus/jobs?').length") == asked
    assert len(progress) == shown


def test_a_jobs_note_says_why_its_draft_ran_as_written(page):
    note = "Its draft ran as written: the model did not answer in time."
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j10": job(id="j10", note=note),
                              "j11": job(id="j11", state="proposed", state_text="Waiting for Run",
                                         refine=True, over=False, note=note)}},
        reply_with('<macro name="krea.cat">x</macro> <macro name="krea.cat">y</macro>', ["j10", "j11"])])
    settle(page, 120)
    # One card a reply, showing the run tapped in its gallery (docs/28 §91.4).
    notes = []
    for run in ("j10", "j11"):
        pick_run(page, run)
        notes.extend(page.evaluate("$$('.job').map((c) => [...c.querySelectorAll('.job-note')]"
                                   ".map((n) => n.textContent))"))

    assert notes[0] == [note]
    # Waiting for Run, the card says what Run will do, never what a run did.
    assert note not in notes[1] and notes[1][0].startswith("A draft: Run writes it out")


def test_the_rooms_list_is_conversation_pluss_threads_alone(page):
    page.evaluate("""() => { fake.view.conversation.threads = [
        {thread_id: "t1", title: "Cats", plus: true}, {thread_id: "t2", title: "Dogs"},
        {thread_id: "t3", title: "Birds", plus: true}]; window.plusThreads = ["t1", "t3"]; }""")
    page.evaluate("openPlus()")
    settle(page, 150)
    assert page.evaluate("$$('.threads option').map((o) => o.textContent)") == ["Cats", "Birds"]



def test_with_no_thread_open_the_room_lists_its_bank_by_the_titles_it_read(page):
    page.evaluate("""() => { fake.view.selection = {character: "Ada", thread: "", epoch: "e0"};
        fake.view.conversation = null; window.plusThreads = ["t5"]; window.plusTitles = {t5: "Owls"}; }""")
    page.evaluate("openPlus()")
    settle(page, 200)
    # The room goes to its newest, which is not drawn yet: its title is the bank's.
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))") == [["Ada", "t5"]]
    assert page.evaluate("$$('.threads option').map((o) => o.textContent)") == ["Owls"]


def test_a_busy_thread_is_asked_after_before_any_job_is_known(page):
    page.evaluate("openPlus()")
    page.evaluate("() => { answers.jobs = {ok: true, jobs: [], busy: true}; }")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {}, "busy": True}, reply_with("Making it.", [])])
    page.wait_for_timeout(4600)
    # Once as it came on screen, and again every two seconds while the thread is busy.
    assert page.evaluate("requests('GET', '/plus/jobs?').length") >= 2


def test_another_characters_conversation_plus_threads_are_read_when_it_is_chosen(page):
    page.evaluate("openPlus()")
    settle(page, 150)
    page.evaluate("""() => { window.plusThreads = ['t3'];
        const view = fake.view;
        const threads = [{thread_id: "t3", title: "Birds", plus: true}, {thread_id: "t4", title: "Fish"}];
        window.threads = {t3: {conversation: {character: "Bob", thread_id: "t3", title: "Birds", revision: "rb3"},
            messages: [], threads, plus: {on: true}}};
        view.selection = {character: "Bob", thread: "t4", epoch: "e4"};
        view.characters = ["Ada", "Bob"];
        view.conversation = {conversation: {character: "Bob", thread_id: "t4", title: "Fish", revision: "rb"},
            messages: [], threads, plus: {on: false}};
        fake.announce(); }""")
    settle(page, 250)
    asked = page.evaluate("requests('GET', '/plus/threads').map((c) => c[2])")
    assert asked[-1] == "/plus/threads?character=Bob"
    # Bob's ordinary thread is left for his Conversation+ one.
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))") == [["Bob", "t3"]]
    assert page.evaluate("$$('.threads option').map((o) => o.textContent)") == ["Birds"]


def test_a_switch_shows_what_was_asked_while_its_answer_is_on_its_way(page):
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', jobs: {}})")
    settle(page, 150)
    page.evaluate("window.hold = '/plus/thread'")
    page.evaluate("$('.more-set .switch-input').click()")
    settle(page, 150)
    shown = "(() => { const box = $('.more-set .switch-input'); return [box.checked, box.disabled]; })()"
    # As asked, and not pressable again until the server has answered.
    assert page.evaluate(shown) == [True, True]
    page.evaluate("window.hold = ''; window.release()")
    settle(page, 150)
    assert page.evaluate(shown) == [True, False]


def test_an_answer_older_than_the_card_never_takes_it_back(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j12": job(id="j12", seq=5)}, "busy": True},
        reply_with('<macro name="krea.cat">x</macro>', ["j12"])])
    page.evaluate("""() => { answers.jobs = {ok: true, busy: false, jobs: [{id: "j12", macro: "krea.cat",
        state: "running", state_text: "Running…", seq: 3, over: false, outputs: []}]}; }""")
    page.wait_for_timeout(2500)
    assert page.evaluate("requests('GET', '/plus/jobs?').length") >= 1
    assert page.evaluate("$('.job').dataset.state") == "done"


def test_a_pin_to_a_macro_no_longer_kept_still_shows_what_is_pinned(page):
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: 'gone.macro', jobs: {}})")
    settle(page, 150)
    found = page.evaluate("({options: $$('.pinned option').map((o) => o.value), value: $('.pinned').value})")
    assert found["options"] == ["", "krea.cat", "ltx.move", "gone.macro"]
    assert found["value"] == "gone.macro"


def test_with_no_macros_the_banner_says_how_to_make_one(page):
    page.evaluate("window.MACROS = []")
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, jobs: {}})")
    settle(page, 150)
    found = page.evaluate("""() => ({text: $(".banner").hidden ? "" : $(".banner-text").textContent,
        offers: $$(".banner .banner-act").filter((n) => !n.hidden).map((n) => n.textContent)})""")
    assert found["text"].startswith("No macros yet.")
    assert found["offers"] == ["Macros…", "Learn"]


EDIT_SNAPSHOT = dict(SNAPSHOT, kinds=[{"value": "edit", "label": "Picture edit"}], kind="edit",
                     stitch=True, name="krea2.edit")


def test_the_form_saves_a_name_as_it_is_called_and_a_pictures_shape(page):
    page.evaluate("(answer) => { answers.snapshot = answer; }", EDIT_SNAPSHOT)
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)
    sheet = page.locator(".mc-sheet-plus")
    sheet.locator(".mc-plus-name input").fill("@Krea.Portrait ")
    shape = sheet.locator(".mc-plus-size input[type=checkbox]").nth(1)
    assert shape.is_enabled()
    shape.check()
    sheet.locator(".mc-sheet-save").click()
    settle(page, 200)
    saved = page.evaluate("requests('POST', '/plus/macros').filter((c) => c[2] === '/plus/macros')"
                          ".map((c) => c[3])")
    assert saved[0]["name"] == "krea.portrait"
    assert saved[0]["kind"] == "edit"
    assert saved[0]["size"] == {"width": 1024, "height": 1024, "mode": "picture"}


def test_references_are_newest_first_and_a_names_start_comes_first(page):
    found = page.evaluate("""() => {
        const plus = forgeAssistant.plus;
        const view = {conversation: {messages: [
            {role: "user", plus_picture: 2},
            {role: "assistant", plus_jobs: ["a", "b"]}]}};
        const jobs = new Map([["a", {id: "a", macro: "krea.cat", outputs: [{kind: "image", number: 5}]}],
                              ["b", {id: "b", macro: "ltx.move", outputs: [{kind: "video", number: 6}]}]]);
        return {refs: plus.referencesOf(view, jobs).map((r) => [r.name, r.detail]),
                rows: plus.atMatches("m", [{name: "ltx.move"}, {name: "moss.cat"}], []).map((r) => r.name)};
    }""")
    assert found["refs"] == [["output.last", "The newest picture"], ["video.6", "Made by @ltx.move"],
                             ["image.5", "Made by @krea.cat"], ["image.2", "Your picture"]]
    assert found["rows"] == ["moss.cat", "ltx.move"]


WANGP_ANSWER = dict(SNAPSHOT, target="wangp", target_label="WanGP", family="ltx23", family_label="LTX 2.3",
                    kinds=[{"value": "video", "label": "New video"},
                           {"value": "frame_video", "label": "Video from a first frame"}],
                    kind="frame_video", name="ltx23.video", model_label="LTX 2.3 Distilled", size=None, loras=[])
REFERENCE_MACRO = {"kind": "ref_video", "kinds": ["ref_video", "video"], "family": "minimax_h3",
                   "note_words": {"family": "MiniMax H3", "limit": 1, "kinds": {
                       "ref_video": "new video of who or what a reference picture shows",
                       "video": "new video"}}}
#: What WanGP's page said it was on, on 2026-12-09: the user's LTX 2.3 Distilled, a GGUF build.
ON_SCREEN = {"type": "ltx2_22B_gguf", "label": "LTX-2 2.3 Distilled GGUF", "family": "ltx2",
             "architecture": "ltx2_22B"}
HEARD = {"type": "minimax_h3_fl2va", "label": "MiniMax H3 FL2VA", "family": "minimax", "architecture": ""}


def wangp_stand_in(page, capabilities):
    """Mini Paint's tab: ``saveForSend``, which takes a moment as a save does,
    ``capabilities`` as the test says (``answer``, ``refused``, ``throws``, ``never``, or
    None for a tab without it) and ``state``, which holds the model the tab last heard."""
    page.evaluate("""([answer, capabilities, heard]) => { answers.snapshot = answer;
        window.minipaintWanGP = {
            saveForSend(reason) {
                calls.push(["saved form", reason]);
                return new Promise((resolve) => setTimeout(() => {
                    calls.push(["form saved"]); resolve({ok: true}); }, 150)); },
            state() { return {model: Object.assign({}, heard)}; }};
        const said = {answer: {ok: true, model: Object.assign({extra: "not one of the four"}, window.ON_SCREEN)},
                      refused: {ok: false, code: "IFRAME_NOT_READY"}};
        if (capabilities) window.minipaintWanGP.capabilities = () => {
            calls.push(["asked the page"]);
            if (capabilities === "throws") throw new Error("no page");
            if (capabilities === "never") return new Promise(() => {});
            return Promise.resolve(said[capabilities]); }; }""", [WANGP_ANSWER, capabilities, HEARD])


def wangp_order(page):
    return page.evaluate("""() => calls.filter((c) => c[0] === 'saved form' || c[0] === 'form saved'
        || c[0] === 'asked the page' || (c[0] === 'request' && c[2] === '/plus/snapshot'))
        .map((c) => c[0] === 'request' ? ['asked', c[3]] : c)""")


def test_a_reference_to_videos_editor_says_it_needs_its_picture_and_may_take_its_shape(page):
    """The note as the server writes it (mc_plus.macro_note, held in
    tests/test_plus_reference_video.py), and the size's *Take the picture's shape*."""
    page.evaluate("(fields) => Object.assign(window.MACROS[1], fields)", REFERENCE_MACRO)
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    read = """() => ({note: document.querySelector('.mc-sheet-plus .mc-plus-note-line').textContent,
        shape: ![...document.querySelectorAll('.mc-sheet-plus .mc-plus-radio')]
            .find((n) => n.textContent.includes("Take the picture's shape")).hidden})"""
    assert page.evaluate(read) == {
        "note": "@ltx.move: new video of who or what a reference picture shows, MiniMax H3, takes "
                "that one picture, as picture=\"@image.N\", or picture=\"none\" when the user wants none", "shape": True}
    page.evaluate("""() => { const kind = [...document.querySelectorAll('.mc-sheet-plus select')]
        .find((node) => [...node.options].some((option) => option.value === 'ref_video'));
        kind.value = 'video'; kind.dispatchEvent(new Event('change')); }""")
    assert page.evaluate(read) == {"note": "@ltx.move: new video, MiniMax H3", "shape": False}


def test_a_reference_to_videos_size_is_its_pictures_shape_until_you_say_otherwise(page):
    """2026-12-26: "i want our reference macro to use first reference image as output
    dimensions"."""
    page.evaluate("(fields) => Object.assign(window.MACROS[1], fields, {size: null})", REFERENCE_MACRO)
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    read = """() => { const box = (words) => [...document.querySelectorAll('.mc-sheet-plus .mc-plus-radio')]
            .find((n) => n.textContent.includes(words)).querySelector('input');
        const size = document.querySelector('.mc-sheet-plus .mc-plus-size').parentNode;
        return {set: box('Set a size').checked, shape: box("Take the picture's shape").checked,
                hint: size.querySelector('.mc-plus-hint').textContent}; }"""
    assert page.evaluate(read) == {"set": False, "shape": True, "hint":
        "Unset, the video takes your reference picture's shape, at the area the snapshot was taken with."}
    page.evaluate("""() => { const kind = [...document.querySelectorAll('.mc-sheet-plus select')]
        .find((node) => [...node.options].some((option) => option.value === 'ref_video'));
        kind.value = 'video'; kind.dispatchEvent(new Event('change')); }""")
    assert page.evaluate(read) == {"set": False, "shape": False, "hint":
        "Unset, it runs at the size the snapshot was taken with."}


def test_a_wangp_snapshot_is_of_the_model_wangps_page_says_it_is_on(page):
    page.evaluate("(model) => { window.ON_SCREEN = model; }", ON_SCREEN)
    wangp_stand_in(page, "answer")
    page.evaluate("forgeAssistant.plus.snapshot('wangp')")
    settle(page, 200)
    # WanGP's form saved first -- the settings read are the ones on screen -- then the page
    # asked, and the model it named sent: Mini Paint's four strings and nothing else,
    # whatever the tab last heard.
    assert wangp_order(page) == [["saved form", "snapshot as macro"], ["form saved"], ["asked the page"],
                                 ["asked", {"source": "wangp", "model": ON_SCREEN}]]


@pytest.mark.parametrize("capabilities", ["refused", "throws", None])
def test_a_page_that_cannot_say_leaves_the_tabs_last_word(page, capabilities):
    page.evaluate("(model) => { window.ON_SCREEN = model; }", ON_SCREEN)
    wangp_stand_in(page, capabilities)
    page.evaluate("forgeAssistant.plus.snapshot('wangp')")
    settle(page, 200)
    assert wangp_order(page)[-1] == ["asked", {"source": "wangp", "model": HEARD}]


def test_a_page_that_never_answers_is_waited_for_no_longer_than_its_deadline(page):
    page.evaluate("(model) => { window.ON_SCREEN = model; }", ON_SCREEN)
    wangp_stand_in(page, "never")
    page.evaluate("() => { forgeAssistant.plus.snapshot('wangp'); }")
    settle(page, 1000)
    assert wangp_order(page) == [["saved form", "snapshot as macro"], ["form saved"], ["asked the page"]]
    settle(page, 3600)
    assert wangp_order(page)[-1] == ["asked", {"source": "wangp", "model": HEARD}]


def test_a_tab_that_has_heard_nothing_sends_no_model(page):
    page.evaluate("""(answer) => { answers.snapshot = answer;
        window.minipaintWanGP = {saveForSend() { return Promise.resolve({ok: true}); },
                                 state() { return {model: null}; },
                                 capabilities() { return Promise.resolve({ok: true, model: {type: ""}}); }}; }""",
                  WANGP_ANSWER)
    page.evaluate("forgeAssistant.plus.snapshot('wangp')")
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/snapshot').map((c) => c[3])") == [{"source": "wangp"}]


def test_a_wangp_retake_is_of_the_model_wangps_page_is_on_too(page):
    page.evaluate("(model) => { window.ON_SCREEN = model; }", ON_SCREEN)
    wangp_stand_in(page, "answer")
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) => p === '/plus/snapshot'
        ? {ok: true, macro: window.MACROS[1]} : serve(m, p, b); }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-retake").click()
    settle(page, 250)
    assert page.evaluate("requests('POST', '/plus/snapshot').map((c) => c[3])") == [
        {"source": "wangp", "macro": "m000000000002", "model": ON_SCREEN}]


def test_a_wangp_snapshot_saves_wangps_form_first(page):
    answer = dict(SNAPSHOT, target="wangp", target_label="WanGP", family="ltx23", family_label="LTX 2.3",
                  kinds=[{"value": "video", "label": "New video"},
                         {"value": "frame_video", "label": "Video from a first frame"}],
                  kind="frame_video", name="ltx23.video", model_label="LTX 2.3 Distilled", size=None, loras=[])
    page.evaluate("""(answer) => { answers.snapshot = answer;
        window.minipaintWanGP = {saveForSend(reason) { calls.push(["saved form", reason]);
                                                       return Promise.resolve({ok: true}); }}; }""", answer)
    page.evaluate("forgeAssistant.plus.snapshot('wangp')")
    settle(page, 200)
    order = page.evaluate("""() => calls.filter((c) => c[0] === 'saved form' || (c[0] === 'request'
        && c[2] === '/plus/snapshot')).map((c) => c[0] === 'request' ? ['asked', c[3]] : c)""")
    assert order == [["saved form", "snapshot as macro"], ["asked", {"source": "wangp"}]]
    kinds = page.evaluate("[...document.querySelectorAll('.mc-sheet-plus .mc-plus-select option')]"
                          ".map((o) => o.value)")
    assert kinds == ["video", "frame_video"]
    assert page.evaluate("document.querySelector('.mc-sheet-plus .mc-plus-select').value") == "frame_video"


# -- 2026-12-09: a MOSS macro "did not generate an image or return one inline" ---- #


def test_a_message_sent_from_the_room_says_it_was_sent_from_conversation_plus(page):
    """The server turns its thread on for it, unless its switch was turned off
    by hand (mc_plus.adopt)."""
    page.evaluate("""() => { const submit = fake.submit.bind(fake);
        fake.submit = (extra) => { calls.push(["extra", extra === undefined ? null : extra]); return submit(); }; }""")
    page.evaluate("openPlus()")
    settle(page)
    box = page.locator("#mc-plus-room .input")
    box.click()
    box.type("draw me a fox")
    page.keyboard.press("Enter")
    settle(page, 120)
    assert page.evaluate("calls.filter((c) => c[0] === 'extra')") == [["extra", {"payload": {"plus": True}}]]


def test_a_thread_no_longer_conversation_pluss_is_left_for_one_that_is(page):
    page.evaluate("openPlus()")
    settle(page, 150)
    # Turned off by hand elsewhere (the panel's ⋯ menu): the room's next reading of
    # its bank no longer lists it, and the room goes to one that is.
    page.evaluate("""() => { window.plusThreads = ['t3'];
        window.threads = {t3: {conversation: {character: "Ada", thread_id: "t3", title: "Birds", revision: "r3"},
            messages: [], threads: [{thread_id: "t3", title: "Birds", plus: true}], plus: {on: true}}};
        fake.view.conversation.threads = [{thread_id: "t1", title: "Cats"},
                                          {thread_id: "t3", title: "Birds", plus: true}]; }""")
    page.evaluate("setPlus({on: false, kept_off: true})")
    page.evaluate("document.getElementById('mc-plus-holder').style.display = 'none'")
    settle(page, 120)
    page.evaluate("document.getElementById('mc-plus-holder').style.display = ''")
    settle(page, 250)
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))") == [["Ada", "t3"]]
    assert page.evaluate("$('.threads').value") == "t3"


def test_a_card_whose_job_did_not_change_is_kept_as_it_was(page):
    """A reply drawn again -- a new revision makes every bubble again -- keeps its
    card while the run it shows did not change, and its gallery's tiles with their
    pictures: a tile is only added or filled, never made again (docs/28 §91.4)."""
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j1": job(outputs=[{"kind": "image", "number": 3, "url": "/out/1"}]),
                              "j2": job(id="j2", state="running", state_text="Running…", over=False)},
         "busy": False},
        reply_with('<macro name="krea.cat">a</macro> <macro name="krea.cat">b</macro>', ["j1", "j2"])])
    settle(page, 150)
    # The card shows the run the reader tapped: j1's, which does not change.
    pick_run(page, "j1")
    page.evaluate("""() => { $$('.job').forEach((card) => { card.querySelector('.job-head').kept = card.dataset.job; });
        window.keptTiles = $$('.strip-item');
        window.askedBefore = calls.filter((c) => c[0] === 'picture').length; }""")
    page.evaluate("""() => { const plus = fake.view.conversation.plus;
        plus.jobs.j2 = Object.assign({}, plus.jobs.j2, {state: "done", state_text: "Done", seq: 9, over: true});
        setPlus(plus); }""")
    settle(page, 150)
    found = page.evaluate("""() => ({kept: $$('.job').map((card) => card.querySelector('.job-head').kept || ''),
        states: $$('.job').map((card) => card.dataset.state),
        tiles: $$('.strip-item').length === keptTiles.length
            && $$('.strip-item').every((tile, at) => tile === keptTiles[at]),
        asked: calls.filter((c) => c[0] === 'picture').length - askedBefore,
        j1: !!$('.strip-item[data-run="j1"] img'),
        j2: ($('.strip-item[data-run="j2"]') || {}).title || ''})""")
    assert found["kept"] == ["j1"]
    assert found["states"] == ["done"]
    assert found["tiles"] is True and found["j1"] is True
    assert found["asked"] == 0, "its picture is not asked for again"
    # The run that ended is the card's, drawn again, once it is tapped.
    assert found["j2"] == "Picture 2 · Nothing made"
    pick_run(page, "j2")
    assert page.evaluate("$$('.job').map((card) => [card.dataset.job, card.dataset.state, "
                         "card.querySelector('.job-head').kept || ''])") \
        == [["j2", "done", ""]]


QUOTED = [
    ["A: <macro name='krea.cat'>x</macro>", False],
    ["B: <macro name=krea.cat>x</macro>", False],
    ["C: <macro name=“krea.cat”/>", False],
    ["D: <macro name=krea.c", True],
    ['E: <tool_call>{"name": "krea.cat"', True],
    ["F: <tool_c", True],
    ['G: <macro name="a.b"> and <macro name="c.d">y</macro>', False],
]


def test_calls_are_read_however_a_model_quotes_them(page):
    page.evaluate("openPlus()")
    found = page.evaluate("(cases) => cases.map(([text, open]) => forgeAssistant.plus.shownText(text, open))",
                          QUOTED)

    # However quoted, a call is taken out of the words: it is its reply's gallery
    # (2026-12-21, docs/28 §91.4), never a line of them.
    assert found[0] == "A:"
    assert found[1] == "B:"
    assert found[2] == "C:"
    # A call still arriving is not shown at all.
    assert found[3] == "D:"
    # A tool call is the server's to write as a call once the reply is saved.
    assert found[4] == "E: …"
    assert found[5] == "F:"
    # A call left open never swallows the words after it, nor the next call.
    assert " ".join(found[6].split()) == "G: and"
    assert not any("macro" in text or "krea" in text or "@" in text for text in found)
    names = page.evaluate("""(text) => forgeAssistant.plus.callNames(text)""",
                          "<macro name='krea.cat'>x</macro><macro name=LTX.move/>")
    assert names == ["krea.cat", "ltx.move"]
    words = page.evaluate("(text) => forgeAssistant.plus.promptText(text)",
                          'Here.\n\n<macro name="krea.cat">A cat</macro>\n[@image.3 made by @krea.cat]')
    assert words == "Here."
    # A reply that ran a macro has its call taken out of its words in any thread -- its
    # gallery is the call; a call in a plain thread is only words the model wrote.
    shown = page.evaluate("""() => { const p = forgeAssistant.plus; const off = {conversation: {plus: {on: false}}};
        return [p.wordsOf(off, {text: '<macro name="a.b">x</macro>', plus_jobs: ["j1"]}),
                p.wordsOf(off, {text: '<macro name="a.b">x</macro>', plus_jobs: []}),
                p.promptOf(off, {text: 'Yes. <macro name="a.b">x</macro>', plus_jobs: ["j1"]})]; }""")
    assert shown == ["", '<macro name="a.b">x</macro>', "Yes."]


def test_a_reply_in_a_plain_thread_is_shown_as_written_in_the_room(page):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": False, "kept_off": True},
        [{"index": 0, "role": "user", "text": "hi"},
         {"index": 1, "role": "assistant", "text": 'I would write <macro name="krea.cat">x</macro>.'}]])
    settle(page, 120)
    assert '<macro name="krea.cat">' in page.evaluate("$('.bubble.reply .text').textContent")
    assert page.evaluate("$$('.job').length") == 0


# --------------------------------------------------------------------- the literals --


FORM_SHOWN = """() => { const sheet = [...document.querySelectorAll('.mc-sheet-plus')].pop();
    const box = (side) => sheet.querySelector('.mc-plus-literal-' + side);
    return {fields: [...sheet.querySelectorAll('.mc-plus-field-label')].map((n) => n.textContent),
            positive: box('positive') ? box('positive').value : null,
            negative: box('negative') ? box('negative').value : null}; }"""


def test_a_forge_snapshot_starts_its_literals_from_what_the_server_found(page):
    """The server moved the prompt's wildcard to the Negative Literal; the form shows the
    two after the prompt, and saves them as they are left."""
    answer = dict(SNAPSHOT, literals={"positive": "ohwx", "negative": "film grain, __outfit__"})
    page.evaluate("(answer) => { answers.snapshot = answer; }", answer)
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)
    found = page.evaluate(FORM_SHOWN)
    labels = found["fields"]
    assert labels[labels.index("Prompt") + 1:labels.index("Prompt") + 3] == ["Positive Literal",
                                                                          "Negative Literal"]
    assert (found["positive"], found["negative"]) == ("ohwx", "film grain, __outfit__")
    sheet = page.locator(".mc-sheet-plus")
    sheet.locator(".mc-plus-literal-negative").fill("  __dress__ \n")
    sheet.locator(".mc-sheet-save").click()
    settle(page, 200)
    saved = page.evaluate("requests('POST', '/plus/macros').filter((c) => c[2] === '/plus/macros')"
                          ".map((c) => c[3].literals)")
    assert saved == [{"positive": "ohwx", "negative": "__dress__"}]


def test_a_macros_literals_are_edited_with_it_and_a_wangp_macro_has_none(page):
    page.evaluate("""() => { window.MACROS[0].literals = {positive: 'ohwx', negative: '__outfit__'};
        window.MACROS[1].literals = null; }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    extras = page.evaluate("[...document.querySelectorAll('.mc-sheet-plus .mc-plus-macro-extras')]"
                           ".map((n) => n.textContent)")
    assert "Literal in front and after" in extras[0].split(" · ")
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    found = page.evaluate(FORM_SHOWN)
    assert (found["positive"], found["negative"]) == ("ohwx", "__outfit__")
    editor = page.locator(".mc-sheet-plus").last
    editor.locator(".mc-plus-literal-positive").fill("ohwx woman, ")
    editor.locator(".mc-sheet-save").click()
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/macros/').map((c) => c[3].literals)") == [
        {"positive": "ohwx woman,", "negative": "__outfit__"}]

    # WanGP's form has no literal fields, and sends none.
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    found = page.evaluate(FORM_SHOWN)
    assert "Positive Literal" not in found["fields"] and found["positive"] is None
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-field input.mc-plus-input").nth(1).fill("Moves")
    page.locator(".mc-sheet-plus").last.locator(".mc-sheet-save").click()
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/macros/').map((c) => 'literals' in c[3])") == [True, False]


def test_the_macros_list_says_which_literal_a_macro_has(page):
    page.evaluate("""() => { window.MACROS[0].literals = {positive: '', negative: '__outfit__'};
        window.MACROS[1].literals = null; }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    extras = page.evaluate("[...document.querySelectorAll('.mc-sheet-plus .mc-plus-macro-words')]"
                           ".map((n) => (n.querySelector('.mc-plus-macro-extras') || {}).textContent || '')")
    assert "Literal after" in extras[0].split(" · ")
    assert "Literal" not in extras[1]


CARDS_SHOWN = """() => $$('.job').map((card) => {
    const words = card.querySelector('.job-words');
    const line = card.querySelector('.job-literals');
    return {summary: words ? words.querySelector('summary').textContent : null,
            text: words ? words.querySelector('.job-words-text').textContent : null,
            spans: [...card.querySelectorAll('.job-literal')].map((n) => [n.className, n.textContent, n.title]),
            line: line ? line.textContent : null}; })"""


def test_a_card_shows_the_literals_round_its_prompt_and_under_one_still_to_run(page):
    page.evaluate("openPlus()")
    waiting = dict(state="proposed", state_text="Waiting for Run", over=False)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {
            "j20": job(id="j20", literals={"positive": "ohwx", "negative": "__outfit__"}),
            "j21": job(id="j21", literals={"positive": "", "negative": ""}),
            "j22": job(id="j22", literals={"positive": "", "negative": "__outfit__"}, **waiting),
            "j23": job(id="j23", literals={"positive": "ohwx", "negative": "__outfit__"}, **waiting),
            "j24": job(id="j24", literals=None, **waiting)}},
        reply_with(" ".join(f'<macro name="krea.cat">{word}</macro>' for word in "vwxyz"),
                   ["j20", "j21", "j22", "j23", "j24"])])
    settle(page, 150)
    # One card a reply, showing the run tapped in its gallery (docs/28 §91.4).
    found = []
    for run in ("j20", "j21", "j22", "j23", "j24"):
        pick_run(page, run)
        found.extend(page.evaluate(CARDS_SHOWN))
    assert found[0]["summary"] == "Its prompt, with its literals"
    assert found[0]["text"] == "ohwx A grey cat on a sill __outfit__"
    assert found[0]["spans"] == [
        ["job-literal job-literal-positive", "ohwx", "Its Positive Literal: put in front of the prompt as written"],
        ["job-literal job-literal-negative", "__outfit__", "Its Negative Literal: put after the prompt as written"]]
    assert found[1] == {"summary": "Its prompt", "text": "A grey cat on a sill", "spans": [], "line": None}
    # Told apart from the model's words by an outline of their own.
    pick_run(page, "j20")
    assert page.evaluate("getComputedStyle($('.job-literal')).boxShadow") != "none"
    assert page.evaluate("getComputedStyle($('.job-words-text')).boxShadow") == "none"
    assert found[2]["line"] == "After: __outfit__"
    assert found[3]["line"] == "In front: ohwx · After: __outfit__"
    assert found[4]["line"] is None and found[4]["spans"] == []


def test_a_card_is_drawn_again_when_only_its_literals_change(page):
    """A job's literals are read from its macro again when it runs: its card follows."""
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j30": job(id="j30", literals={"positive": "ohwx", "negative": ""})}},
        reply_with('<macro name="krea.cat">x</macro>', ["j30"])])
    settle(page, 150)
    assert page.evaluate(CARDS_SHOWN)[0]["text"] == "ohwx A grey cat on a sill"
    page.evaluate("""() => { const plus = fake.view.conversation.plus;
        plus.jobs.j30.literals = {positive: 'ohwx', negative: '__new__'}; setPlus(plus); }""")
    settle(page, 150)
    assert page.evaluate(CARDS_SHOWN)[0]["text"] == "ohwx A grey cat on a sill __new__"


def test_an_img2img_macro_has_its_literals_too(page):
    page.evaluate("""() => { Object.assign(window.MACROS[0], {target: 'img2img', target_label: 'Img2Img',
        kind: 'edit', kinds: ['edit'], literals: {positive: 'ohwx', negative: ''}}); }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    found = page.evaluate(FORM_SHOWN)
    assert (found["positive"], found["negative"]) == ("ohwx", "")
