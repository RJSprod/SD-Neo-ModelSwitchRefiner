"""The conversation in WanGP's studio, drawn and pressed, in Chromium.

2026-12-08: "So we introduced a super focused mode for wan2gp ... i want to
enhance it" -- the conversation with the language model beside WanGP's prompt
in Super Focused's studio -- and, of its mockup, "I would like the ability,
from this view, to set the first frame, last frame, or reference image.
Additionally, the prompt should only take one image ... i should have option
to select which (if any) are used in the prompt to LLM"; "you need to support
thinking in case i turn that on for qwen4"; no quick asks.

Mini Paint NEO's bridge (1.20.0) keeps a room for the conversation in WanGP's
page, inside Mini Paint's frame, and its tab announces it
(``minipaint:wangp-studio``). Here the room is in a same-origin frame shaped
the same way -- WanGP's page hostile to what is drawn in it, the LoRA panel's
Triggers bar beside it -- and the real ``javascript/forge_assistant_studio.js``
draws in it, with the real renderer and thinking box, against a stand-in of
the store, the panel's picture staging and Mini Paint's tab.
"""

from __future__ import annotations

from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = [ROOT / "javascript" / name for name in
           ("forge_assistant_markdown.js", "forge_assistant.js", "forge_assistant_studio.js")]

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
body { margin: 0; } iframe { width: 900px; height: 700px; border: 0; display: block; }
</style></head><body><iframe id="wangp"></iframe></body></html>"""

# WanGP's page, as far as the room is concerned: the room where the bridge
# puts it, with the inline sizing the bridge writes; WanGP's colours; rules of
# the page's that would take a button's colour and a text box away from
# anything drawn in the page itself; and the LoRA panel's Triggers bar, one
# word in the prompt, one not.
FRAME = """<!doctype html><html><head><meta charset="utf-8"><style>
body { margin: 0; font: 14px sans-serif; --color-accent: rgb(37, 99, 235);
       --border-color-primary: rgb(200, 200, 200); --body-text-color: rgb(20, 20, 20); }
button { background: rgb(255, 0, 0) !important; }
textarea { display: none !important; }
</style></head><body>
<div id="settings">
  <div id="room" data-minipaint-studio="chat"
       style="display: flex; flex-direction: column; overflow: hidden; height: 420px; width: 420px"></div>
  <div class="lb-triggers"><span class="lb-trig" data-word="ohwx" data-state="present"></span>
    <button type="button" class="lb-trig" data-word="zzz" data-state="missing"></button></div>
</div></body></html>"""

FAKES = r"""
window.calls = [];
const NS = window.forgeAssistant = window.forgeAssistant || {};
const GIF = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
window.GIF = GIF;
window.fake = {
    view: {
        ready: true, connected: true, everConnected: true, idle: true, waiting: false,
        writing: false, stalled: false, error: "", capabilities: {vision: true},
        selection: {character: "Ada", thread: "t1", epoch: "e1"},
        conversation: {
            conversation: {character: "Ada", thread_id: "t1", title: "Foxes", revision: "r1"},
            messages: [
                {index: 0, role: "user", text: "Write a prompt about a fox."},
                {index: 1, role: "assistant", text: "A fox runs.\n\nIt leaps.",
                 thinking: "First I consider the fox."},
            ],
            threads: [{thread_id: "t1", title: "Foxes"}, {thread_id: "t2", title: "Hares"}],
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
    setStudioShown(on) { calls.push(["shown", on]); },
    look() { calls.push(["look"]); return Promise.resolve(null); },
    setDraftText(text) { this.view.draft.text = text; },
    draft() { return this.view.draft; },
    submit() {
        const draft = this.view.draft;
        calls.push(["submit", draft.text, draft.attachment ? draft.attachment.token : null]);
        this.view.draft = {text: "", attachment: null, draftVersion: draft.draftVersion + 1};
        this.announce();
        return Promise.resolve({ok: true});
    },
    stop(id) { calls.push(["stop", id]); return Promise.resolve({ok: true}); },
    select(character, thread) { calls.push(["select", character, thread]); return Promise.resolve(null); },
    createThread(character) {
        calls.push(["create", character]);
        return Promise.resolve({ok: true, resulting_conversation: {character, thread_id: "t9"}});
    },
    picture() { return Promise.resolve(GIF); },
};
NS.store = () => window.fake;
NS.shell = {
    attachFailure: "",
    attachShowing(picture, key) {
        calls.push(["attach", picture.src.slice(-2), picture.name, picture.label]);
        window.fake.view.draft.attachment = {state: "ready", token: "tok"};
        window.fake.announce();
        return Promise.resolve(true);
    },
    openInStudio(thread) { calls.push(["open", thread]); return true; },
    // The panel's trimmer, as the studio hands WanGP's video to it: what it
    // was given, and what it answers (the trimmer's refusal said through the
    // studio's own line).
    stageVideo(what, tell) {
        calls.push(["stageVideo", what]);
        if (window.stageRefusal) {
            tell(window.stageRefusal, "warn");
            return Promise.resolve(null);
        }
        if (window.stageAnswer) {
            window.fake.view.draft.attachment = window.stageAnswer;
            window.fake.announce();
        }
        return Promise.resolve(window.stageAnswer || null);
    },
    dropAttachment(key) {
        calls.push(["drop", key]);
        window.fake.view.draft.attachment = null;
        window.fake.announce();
    },
};
// Every amber or red line the page shows has a line in the log (mc_shown.js).
window.mcShown = {say(text, kind, where) { calls.push(["logged", text, kind, where]); }};
window.wangpPrompt = "ohwx, a cat sits";
window.pictures = [];
// The video WanGP's gallery shows (bridge 1.21.0), or null.
window.galleryVideo = null;
window.minipaintWanGP = {
    studio() { return {open: false, room: null}; },
    studioImages() { return window.pictures; },
    studioVideo() { return window.galleryVideo; },
    prompt() { return Promise.resolve({ok: true, prompt: window.wangpPrompt}); },
    setPrompt(value) {
        calls.push(["setPrompt", value]);
        window.wangpPrompt = value;
        return Promise.resolve({ok: true, prompt: value, written: true});
    },
    generate() {
        calls.push(["generate"]);
        return Promise.resolve({ok: true, status: "started", message: "WanGP is generating."});
    },
};
window.room = () => document.getElementById("wangp").contentDocument.getElementById("room");
window.root = () => window.room().shadowRoot;
window.openStudio = () => {
    document.dispatchEvent(new CustomEvent("minipaint:wangp-studio",
                                           {detail: {open: true, room: window.room()}}));
    return !!window.root();
};
window.readPictures = () => NS.studio.current().readPictures();
window.statusLine = () => {
    const status = window.root().querySelector(".status");
    return [status.querySelector(".line").textContent, status.getAttribute("data-kind")];
};
"""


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
    # A page of an origin of its own, so the browser keeps what it is told to
    # (the picture chosen, how a thinking box was left).
    made.route("http://studio.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    made.goto("http://studio.test/")
    made.evaluate("""(frame) => new Promise((resolve) => {
        const iframe = document.getElementById("wangp");
        iframe.addEventListener("load", () => resolve(true), {once: true});
        iframe.srcdoc = frame;
    })""", FRAME)
    for script in SCRIPTS:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=FAKES)
    yield made
    made.close()


def frame(page):
    return page.frame_locator("#wangp")


def settle(page, ms=60):
    page.wait_for_timeout(ms)


def test_the_conversation_is_drawn_in_the_rooms_shadow_root(page):
    assert page.evaluate("openStudio()")
    found = page.evaluate("""() => { const r = root(); return {
        who: r.querySelector(".who").textContent,
        threads: [...r.querySelectorAll(".threads option")].map((o) => [o.value, o.textContent, o.selected]),
        bubbles: [...r.querySelectorAll(".transcript .bubble")].map((b) => b.className),
        actions: [...r.querySelectorAll(".bubble.reply .actions button")].map((b) => b.textContent),
        lightDom: room().children.length,
        calls: calls.slice()}; }""")

    assert found["who"] == "Ada"
    assert found["threads"] == [["t1", "Foxes", True], ["t2", "Hares", False]]
    assert found["bubbles"] == ["bubble mine", "bubble reply"]
    assert found["actions"] == ["Use", "Use & Generate", "Copy"]
    # Nothing of the studio's in WanGP's own document but the room.
    assert found["lightDom"] == 0
    assert ["shown", True] in found["calls"] and ["look"] in found["calls"]


def test_wangps_stylesheet_does_not_reach_the_conversation(page):
    """WanGP's page says things about every button and text box in it; the
    shadow root keeps them out, so the composer is there and the buttons are
    the conversation's own."""
    page.evaluate("openStudio()")
    found = page.evaluate("""() => { const r = root(); const w = room().ownerDocument.defaultView;
        const input = r.querySelector(".input"); const send = r.querySelector(".send");
        return {display: w.getComputedStyle(input).display, height: input.getBoundingClientRect().height,
                background: w.getComputedStyle(send).backgroundColor,
                accent: w.getComputedStyle(r.querySelector(".mine")).borderTopColor}; }""")

    assert found["display"] != "none" and found["height"] > 20
    assert found["background"] != "rgb(255, 0, 0)"
    # And the page's own colours are what it is drawn in.
    assert found["accent"] != "rgb(200, 200, 200)"


def test_the_whole_conversation_fits_the_room_with_the_composer_at_its_foot(page):
    page.evaluate("openStudio()")
    found = page.evaluate("""() => { const r = root(); const box = (s) => r.querySelector(s).getBoundingClientRect();
        const roomBox = room().getBoundingClientRect();
        return {room: [roomBox.top, roomBox.bottom], composer: [box(".composer").top, box(".composer").bottom],
                transcript: [box(".transcript").top, box(".transcript").bottom], head: box(".head").top}; }""")

    room_top, room_bottom = found["room"]
    assert room_top <= found["head"] < found["transcript"][0]
    assert found["transcript"][1] <= found["composer"][0]
    assert room_bottom - 16 <= found["composer"][1] <= room_bottom


def test_a_replys_thinking_is_in_its_box_and_kept_open_when_the_reply_is_drawn_again(page):
    page.evaluate("localStorage.removeItem('forge-assistant:thinking-open'); openStudio()")
    shut = page.evaluate("""() => { const fold = root().querySelector(".bubble.reply details.forge-assistant-thinking");
        return {open: fold.open, words: fold.querySelector(".forge-assistant-thinking-text").textContent,
                answer: root().querySelector(".bubble.reply .text").textContent}; }""")
    assert shut == {"open": False, "words": "First I consider the fox.", "answer": "A fox runs.It leaps."}

    frame(page).locator(".bubble.reply summary").click()
    settle(page)
    # The thread moves on: a new revision makes every bubble again, and the
    # box is given back open before the browser draws it.
    found = page.evaluate("""() => {
        const old = root().querySelector(".bubble.reply details");
        old.setAttribute("data-old", "1");
        fake.view.conversation.conversation.revision = "r2";
        fake.announce();
        const fold = root().querySelector(".bubble.reply details");
        return {made: !fold.hasAttribute("data-old"), open: fold.open,
                wanted: localStorage.getItem("forge-assistant:thinking-open")}; }""")

    assert found == {"made": True, "open": True, "wanted": "open"}


def test_a_reply_being_written_shows_its_thinking_live_as_the_reader_last_left_a_box(page):
    page.evaluate("""() => { localStorage.setItem('forge-assistant:thinking-open', 'open');
        fake.view.operation = {id: "op1", terminal: false, status: "Generating…", text: "",
                               thinking: "Hmm, a hare.", since: Date.now()};
        openStudio(); }""")
    found = page.evaluate("""() => { const bubbles = root().querySelectorAll(".bubble.reply");
        const fold = bubbles[bubbles.length - 1].querySelector("details");
        return {count: bubbles.length, live: fold.getAttribute("data-thinking"), open: fold.open,
                label: fold.querySelector(".forge-assistant-thinking-label").textContent,
                send: root().querySelector(".send").textContent}; }""")

    assert found == {"count": 2, "live": "live", "open": True, "label": "Thinking…", "send": "Stop"}


def test_use_makes_the_reply_wangps_prompt_on_one_line_after_its_trigger_words(page):
    page.evaluate("openStudio()")
    frame(page).locator(".bubble.reply .act.use").click()
    page.wait_for_function("calls.some((c) => c[0] === 'setPrompt')")
    settle(page)
    found = page.evaluate("() => ({calls: calls.filter((c) => c[0] !== 'shown' && c[0] !== 'look'), status: statusLine()})")

    # "ohwx" was in the prompt it replaces; "zzz" was not.
    assert found["calls"] == [["setPrompt", "ohwx, A fox runs. It leaps."]]
    assert found["status"] == ["The reply is WanGP's prompt now, after its trigger words.", "info"]


def test_use_and_generate_writes_the_prompt_then_presses_wangps_generate(page):
    page.evaluate("openStudio()")
    frame(page).locator(".bubble.reply .act.go").click()
    page.wait_for_function("calls.some((c) => c[0] === 'generate')")
    settle(page)
    found = page.evaluate("() => ({calls: calls.filter((c) => c[0] === 'setPrompt' || c[0] === 'generate'), status: statusLine()})")

    assert found["calls"] == [["setPrompt", "ohwx, A fox runs. It leaps."], ["generate"]]
    assert found["status"] == ["WanGP is generating.", "info"]


def test_copy_puts_the_answer_on_the_clipboard_never_the_thinking(page):
    page.evaluate("""() => { const w = room().ownerDocument.defaultView;
        Object.defineProperty(w.navigator, "clipboard", {configurable: true,
            value: {writeText: (text) => { calls.push(["copy", text]); return Promise.resolve(); }}});
        openStudio(); }""")
    frame(page).locator(".bubble.reply .act.copy").click()
    page.wait_for_function("calls.some((c) => c[0] === 'copy')")

    assert page.evaluate("calls.filter((c) => c[0] === 'copy')") == [["copy", "A fox runs.\n\nIt leaps."]]


def test_an_older_reply_shows_its_actions_when_tapped(page):
    page.evaluate("""() => { fake.view.conversation.messages.push(
        {index: 2, role: "user", text: "Another."}, {index: 3, role: "assistant", text: "A hare sits."});
        openStudio(); }""")
    before = page.evaluate("[...root().querySelectorAll('.bubble.reply')].map((b) => !!b.querySelector('.actions'))")
    frame(page).locator(".bubble.reply .text").first.click()
    after = page.evaluate("[...root().querySelectorAll('.bubble.reply')].map((b) => !!b.querySelector('.actions'))")

    assert before == [False, True]
    assert after == [True, True]



def test_a_tap_on_a_message_of_yours_changes_nothing_here(page):
    """Only a reply opens its actions in the studio; Conversation+'s room opens any
    message's (its `tappable`)."""
    page.evaluate("""() => { fake.view.conversation.messages.push(
        {index: 2, role: "user", text: "Another."}, {index: 3, role: "assistant", text: "A hare sits."});
        openStudio(); }""")
    frame(page).locator(".bubble.reply .text").first.click()
    frame(page).locator(".bubble.mine").last.click()
    after = page.evaluate("[...root().querySelectorAll('.bubble.reply')].map((b) => !!b.querySelector('.actions'))")

    assert after == [True, True]
    assert page.evaluate("root().querySelectorAll('.bubble.mine .actions').length") == 0


PICTURES = """() => { window.pictures = [
    {kind: "first", index: 0, label: "First frame", src: GIF + "#a"},
    {kind: "last", index: 0, label: "Last frame", src: GIF + "#b"},
    {kind: "reference", index: 0, label: "Reference 1", src: GIF + "#c"}]; }"""

CHIPS = """() => [...root().querySelectorAll('.pictures .chip')].map((c) =>
    [c.textContent, c.getAttribute('aria-checked'), c.disabled])"""


def test_the_model_is_shown_no_picture_until_one_of_wangps_is_chosen(page):
    page.evaluate("localStorage.removeItem('forge-assistant:studio-picture'); openStudio()")
    assert page.evaluate("root().querySelector('.pictures').hidden")
    page.evaluate(PICTURES)
    page.evaluate("readPictures()")
    chips = page.evaluate(CHIPS)

    assert chips == [["None", "true", False], ["First frame", "false", False],
                     ["Last frame", "false", False], ["Reference 1", "false", False]]
    frame(page).locator(".input").fill("hello")
    frame(page).locator(".input").press("Enter")
    page.wait_for_function("calls.some((c) => c[0] === 'submit')")

    assert page.evaluate("calls.filter((c) => c[0] === 'attach' || c[0] === 'submit')") == [["submit", "hello", None]]


def test_the_picture_chosen_goes_with_the_message_once_and_only_it(page):
    page.evaluate("localStorage.removeItem('forge-assistant:studio-picture'); openStudio()")
    page.evaluate(PICTURES)
    page.evaluate("readPictures()")
    frame(page).locator(".chip", has_text="Last frame").click()
    chosen = page.evaluate(CHIPS)
    assert [c[1] for c in chosen] == ["false", "false", "true", "false"]
    assert page.evaluate("localStorage.getItem('forge-assistant:studio-picture')") == "last:0"

    frame(page).locator(".input").fill("hello")
    frame(page).locator(".input").press("Enter")
    page.wait_for_function("calls.some((c) => c[0] === 'submit')")
    first = page.evaluate("calls.filter((c) => c[0] === 'attach' || c[0] === 'submit')")
    assert first == [["attach", "#b", "wangp-last-frame.png", "WanGP's last frame"], ["submit", "hello", "tok"]]

    # The thread now holds it; the same picture again is context spent on
    # nothing, so the next message goes without it, and says so.
    page.evaluate("""() => { calls.length = 0;
        fake.view.conversation.messages.push({index: 2, role: "user", text: "hello",
                                              attachment: {url: "/p/1", available: true}});
        fake.view.conversation.conversation.revision = "r3"; fake.announce(); }""")
    frame(page).locator(".input").fill("again")
    frame(page).locator(".input").press("Enter")
    page.wait_for_function("calls.some((c) => c[0] === 'submit')")
    again = page.evaluate("calls.filter((c) => c[0] === 'attach' || c[0] === 'submit')")
    status = page.evaluate("statusLine()")

    assert again == [["submit", "again", None]]
    assert status == ["Same last frame as last time, so it was not sent again.", "info"]


def test_a_model_that_cannot_see_is_sent_no_picture_and_told_so(page):
    page.evaluate("""() => { localStorage.setItem('forge-assistant:studio-picture', 'first:0');
        fake.view.capabilities.vision = false; openStudio(); }""")
    page.evaluate(PICTURES)
    page.evaluate("readPictures()")
    chips = page.evaluate(CHIPS)
    note = page.evaluate("root().querySelector('.pictures .note') && root().querySelector('.pictures .note').textContent")
    frame(page).locator(".input").fill("hi")
    frame(page).locator(".input").press("Enter")
    page.wait_for_function("calls.some((c) => c[0] === 'submit')")

    assert [c[2] for c in chips] == [False, True, True, True]
    assert note == "The model running cannot see pictures."
    assert page.evaluate("calls.filter((c) => c[0] === 'attach' || c[0] === 'submit')") == [["submit", "hi", None]]
    assert page.evaluate("statusLine()") == ["The model running cannot see pictures, so the first frame was left out.",
                                            "warn"]
    # In the log, once, however often the line is drawn again.
    page.evaluate("fake.announce(); fake.announce()")
    assert page.evaluate("calls.filter((c) => c[0] === 'logged')") == [
        ["logged", "The model running cannot see pictures, so the first frame was left out.", "warn",
         "the WanGP studio's conversation"]]


def test_enter_never_stops_a_reply_and_stop_is_the_buttons(page):
    page.evaluate("""() => { fake.view.operation = {id: "op1", terminal: false, status: "Generating…",
                                                   text: "partial", since: Date.now()};
        openStudio(); }""")
    frame(page).locator(".input").fill("next")
    frame(page).locator(".input").press("Enter")
    settle(page, 100)
    assert page.evaluate("calls.filter((c) => c[0] === 'stop' || c[0] === 'submit')") == []
    assert page.evaluate("root().querySelector('.send').textContent") == "Stop"

    frame(page).locator(".send").click()
    page.wait_for_function("calls.some((c) => c[0] === 'stop')")
    assert page.evaluate("calls.filter((c) => c[0] === 'stop')") == [["stop", "op1"]]


LONG = """() => { const messages = [];
    for (let i = 0; i < 40; i += 1) messages.push({index: i, role: i % 2 ? "assistant" : "user",
                                                    text: "Line " + i + " of a long conversation."});
    fake.view.conversation.messages = messages; }"""

DOCK = """() => { const t = root().querySelector('.transcript');
    return {end: Math.round(t.scrollHeight - t.scrollTop - t.clientHeight), jump: root().querySelector('.jump').hidden}; }"""


def test_the_conversation_follows_its_end_until_the_reader_scrolls(page):
    page.evaluate(LONG)
    page.evaluate("openStudio()")
    settle(page)
    assert page.evaluate(DOCK) == {"end": 0, "jump": True}

    # The room fitted again (the window, the phone's pages): still at the end.
    page.evaluate("room().style.height = '300px'")
    settle(page, 120)
    assert page.evaluate(DOCK) == {"end": 0, "jump": True}

    # The reader's wheel: undocked, and a reply growing does not move them.
    frame(page).locator(".transcript").hover()
    page.mouse.wheel(0, -300)
    settle(page, 150)
    undocked = page.evaluate(DOCK)
    top = page.evaluate("root().querySelector('.transcript').scrollTop")
    page.evaluate("""() => { fake.view.conversation.messages[39].text += " More words, and more, and more.";
                             fake.view.conversation.conversation.revision = "r9"; fake.announce(); }""")
    settle(page)
    kept = page.evaluate("root().querySelector('.transcript').scrollTop")

    assert undocked["end"] > 100 and undocked["jump"] is False
    assert kept == top

    frame(page).locator(".jump").click()
    settle(page)
    assert page.evaluate(DOCK) == {"end": 0, "jump": True}


def test_a_thread_chosen_or_started_here_moves_llm_studios_tab_with_it(page):
    page.evaluate("openStudio()")
    frame(page).locator(".threads").select_option("t2")
    frame(page).locator(".new").click()
    page.wait_for_function("calls.some((c) => c[0] === 'open' && c[1] === 't9')")

    assert page.evaluate("calls.filter((c) => ['select', 'create', 'open'].includes(c[0]))") == [
        ["select", "Ada", "t2"], ["open", "t2"], ["create", "Ada"], ["open", "t9"]]


def test_the_studio_ending_takes_the_conversation_out_of_the_room(page):
    page.evaluate("openStudio()")
    page.evaluate("""() => document.dispatchEvent(new CustomEvent("minipaint:wangp-studio",
                                                                  {detail: {open: false, room: null}}))""")
    found = page.evaluate("() => ({children: root().childNodes.length, shown: calls.filter((c) => c[0] === 'shown')})")

    assert found == {"children": 0, "shown": [["shown", True], ["shown", False]]}

    # And the next studio's room -- the same element, kept by the bridge --
    # is drawn again.
    page.evaluate("openStudio()")
    assert page.evaluate("root().querySelectorAll('.bubble').length") == 2


def test_a_room_already_there_is_drawn_when_the_page_looks(page):
    """A studio already showing when the scripts ran: Mini Paint's tab is
    asked once (`minipaintWanGP.studio()`)."""
    page.evaluate("() => { minipaintWanGP.studio = () => ({open: true, room: room()}); }")
    page.add_script_tag(content=(ROOT / "javascript" / "forge_assistant_studio.js").read_text(encoding="utf-8"))

    assert page.evaluate("root() && root().querySelectorAll('.bubble').length") == 2


FAILED_LINE = "The reply failed: The server would not start."

UNANSWERED = """() => {
    fake.view.conversation.messages.push({index: 2, role: "user", text: "And a hare?", active: 0});
    fake.view.failure = {id: "op-1", line: "The reply failed: The server would not start."};
    fake.view.unanswered = {index: 2, version: 0};
    fake.sendAgain = () => {
        calls.push(["sendAgain"]);
        fake.view.failure = null;
        fake.view.unanswered = null;
        fake.view.operation = {id: "op-2", terminal: false, status: "Starting…", since: Date.now()};
        fake.announce();
        return Promise.resolve({ok: true});
    };
}"""


def test_a_failed_reply_is_said_in_amber_with_send_again_beside_it(page):
    """2026-12-08: "I submitted a prompt and nothing happened." The reply had
    failed, and the studio's line went back to nothing."""
    page.evaluate(UNANSWERED)
    page.evaluate("openStudio()")
    settle(page)
    found = page.evaluate("""() => { const r = root(); const retry = r.querySelector('.status .retry');
        const w = room().ownerDocument.defaultView;
        return {line: statusLine(), shown: !retry.hidden && retry.getBoundingClientRect().width > 0,
                words: retry.textContent, background: w.getComputedStyle(retry).backgroundColor,
                logged: calls.filter((c) => c[0] === 'logged')}; }""")

    assert found["line"] == [FAILED_LINE, "warn"]
    assert found["shown"] is True and found["words"] == "Send again"
    assert found["background"] != "rgb(255, 0, 0)", "WanGP's button rule does not reach it"
    assert found["logged"] == [["logged", FAILED_LINE, "warn", "the WanGP studio's conversation"]]

    frame(page).locator(".status .retry").click()
    page.wait_for_function("calls.some((c) => c[0] === 'sendAgain')")
    settle(page)
    after = page.evaluate("""() => ({line: statusLine(),
        hidden: root().querySelector('.status .retry').hidden,
        sent: calls.filter((c) => c[0] === 'sendAgain').length})""")
    assert after == {"line": ["Starting…", "info"], "hidden": True, "sent": 1}


def test_a_message_with_no_reply_offers_send_again_and_a_reply_takes_it_away(page):
    """After a reload, or a reply stopped before its first word: no failure to
    say, and the message still waits for an answer."""
    page.evaluate(UNANSWERED)
    page.evaluate("fake.view.failure = null; openStudio()")
    settle(page)
    waiting = page.evaluate("""() => ({line: statusLine(),
        hidden: root().querySelector('.status .retry').hidden})""")
    assert waiting == {"line": ["Your last message has no reply.", "info"], "hidden": False}

    page.evaluate("""() => { fake.view.conversation.messages.push(
            {index: 3, role: "assistant", text: "A hare sits.", active: 0});
        fake.view.unanswered = null; fake.announce(); }""")
    settle(page)
    answered = page.evaluate("""() => ({line: statusLine(),
        hidden: root().querySelector('.status .retry').hidden})""")
    assert answered == {"line": ["", "info"], "hidden": True}


def test_send_again_that_could_not_be_says_why(page):
    page.evaluate(UNANSWERED)
    page.evaluate("""() => { fake.sendAgain = () => { calls.push(["sendAgain"]);
            return Promise.resolve({ok: false, error: {code: "THREAD_BUSY",
                message: "A reply is already being written in this conversation."}}); };
        openStudio(); }""")
    settle(page)
    frame(page).locator(".status .retry").click()
    page.wait_for_function("calls.some((c) => c[0] === 'sendAgain')")
    settle(page)

    assert page.evaluate("statusLine()") == [
        "A reply is already being written in this conversation.", "warn"]


# -- WanGP's video: Video…, the trimmer, and what the next message carries ---------- #

VIDEO = """() => { window.galleryVideo = {src: "/file=outputs/clip.mp4", name: "clip.mp4", seconds: 42.5}; }"""

VIDEO_ATTACHED = """() => { fake.view.draft.attachment = {localId: "l1", state: "ready", token: "clip1",
    kind: "video", name: "WanGP's video \u00b7 clip.mp4", preview: GIF,
    video: {seconds: 20, frames: 40, tokens: 4522}}; fake.announce(); }"""

ATTACHED = """() => { const row = root().querySelector('.attached');
    const drop = row.querySelector('[data-drop]');
    return {hidden: row.hidden, kind: row.getAttribute('data-kind'),
            words: row.querySelector('.words') && row.querySelector('.words').textContent,
            thumb: !!row.querySelector('img.thumb'),
            label: drop && drop.getAttribute('aria-label'), title: drop && drop.title}; }"""


def test_wangps_video_is_offered_with_its_pictures_and_without_them(page):
    page.evaluate("localStorage.removeItem('forge-assistant:studio-picture'); openStudio()")
    page.evaluate(VIDEO)
    page.evaluate("readPictures()")
    alone = page.evaluate(CHIPS)
    shown = page.evaluate("!root().querySelector('.pictures').hidden")

    # A video alone is no choice of pictures: no None, only Video….
    assert shown
    assert alone == [["\u25b6Video\u2026", None, False]]

    page.evaluate(PICTURES)
    page.evaluate("readPictures()")
    both = page.evaluate(CHIPS)
    assert both == [["None", "true", False], ["First frame", "false", False],
                    ["Last frame", "false", False], ["Reference 1", "false", False],
                    ["\u25b6Video\u2026", None, False]]

    # The gallery shows a picture again: Video… goes.
    page.evaluate("() => { window.galleryVideo = null; readPictures(); }")
    assert [chip[0] for chip in page.evaluate(CHIPS)] == ["None", "First frame", "Last frame", "Reference 1"]


def test_video_opens_the_trimmer_on_wangps_video_and_the_cut_waits_for_the_next_message(page):
    page.evaluate("""() => { window.stageAnswer = {localId: "l1", state: "ready", token: "clip1", kind: "video",
        name: "WanGP's video \u00b7 clip.mp4", preview: GIF, video: {seconds: 20, frames: 40, tokens: 4522}};
        openStudio(); }""")
    page.evaluate(VIDEO)
    page.evaluate("readPictures()")
    frame(page).locator(".chip.video").click()
    page.wait_for_function("calls.some((c) => c[0] === 'stageVideo')")
    settle(page)

    assert page.evaluate("calls.filter((c) => c[0] === 'stageVideo')") == [
        ["stageVideo", {"wangp": {"src": "/file=outputs/clip.mp4", "seconds": 42.5}, "name": "clip.mp4",
                        "label": "WanGP's video \u00b7 clip.mp4"}]]
    # The keyboard is back in the message box, and nothing was sent.
    assert page.evaluate("root().activeElement === root().querySelector('.input')")
    assert not page.evaluate("calls.some((c) => c[0] === 'submit' || c[0] === 'attach')")
    assert page.evaluate(ATTACHED)["words"] == "With your next message: 20 s video \u00b7 about 4,522 tokens"

    frame(page).locator(".input").fill("what happens in it?")
    frame(page).locator(".input").press("Enter")
    page.wait_for_function("calls.some((c) => c[0] === 'submit')")
    assert page.evaluate("calls.filter((c) => c[0] === 'submit')") == [["submit", "what happens in it?", "clip1"]]


@pytest.mark.parametrize("answer, offered, staged", [
    # No address: nothing to cut.
    ('{name: "clip.mp4", seconds: 4}', False, None),
    ('{src: "", name: "clip.mp4"}', False, None),
    ('"clip.mp4"', False, None),
    # No name and a length that is no number: the trimmer measures it, and
    # its subtitle says only whose video it is.
    ('{src: "/file=outputs/v.mp4", seconds: "soon"}', True,
     {"wangp": {"src": "/file=outputs/v.mp4", "seconds": 0}, "name": "WanGP's video", "label": "WanGP's video"}),
    ('{src: "/file=outputs/v.mp4", name: "v.mp4", seconds: -3}', True,
     {"wangp": {"src": "/file=outputs/v.mp4", "seconds": 0}, "name": "v.mp4", "label": "WanGP's video \u00b7 v.mp4"}),
])
def test_the_tabs_answer_is_kept_to_its_shape(page, answer, offered, staged):
    page.evaluate("() => { window.galleryVideo = " + answer + "; openStudio(); readPictures(); }")
    shown = page.evaluate("!!root().querySelector('.chip.video')")
    if offered:
        frame(page).locator(".chip.video").click()
        page.wait_for_function("calls.some((c) => c[0] === 'stageVideo')")

    assert shown is offered
    assert page.evaluate("(calls.find((c) => c[0] === 'stageVideo') || [null, null])[1]") == staged


def test_a_refused_video_is_said_on_the_studios_line(page):
    page.evaluate("""() => { window.stageRefusal = "Videos need ffmpeg. Install it from LLM Studio's Setup.";
        openStudio(); }""")
    page.evaluate(VIDEO)
    page.evaluate("readPictures()")
    frame(page).locator(".chip.video").click()
    page.wait_for_function("calls.some((c) => c[0] === 'stageVideo')")
    settle(page)

    assert page.evaluate("statusLine()") == ["Videos need ffmpeg. Install it from LLM Studio's Setup.", "warn"]
    assert page.evaluate("root().querySelector('.attached').hidden")


def test_without_the_panels_trimmer_video_says_it_cannot_attach(page):
    page.evaluate("() => { delete forgeAssistant.shell.stageVideo; openStudio(); }")
    page.evaluate(VIDEO)
    page.evaluate("readPictures()")
    frame(page).locator(".chip.video").click()
    settle(page)

    assert page.evaluate("statusLine()") == ["WanGP's video could not be attached here.", "warn"]
    assert page.evaluate("calls.filter((c) => c[0] === 'logged')") == [
        ["logged", "WanGP's video could not be attached here.", "warn", "the WanGP studio's conversation"]]


def test_a_model_that_cannot_see_is_offered_no_video(page):
    page.evaluate("() => { fake.view.capabilities.vision = false; openStudio(); }")
    page.evaluate(VIDEO)
    page.evaluate("readPictures()")
    chips = page.evaluate(CHIPS)
    note = page.evaluate("root().querySelector('.pictures .note').textContent")
    frame(page).locator(".chip.video").click(force=True)
    # A press that reaches the row all the same opens nothing either.
    page.evaluate("""() => root().querySelector('.chip.video span:last-child')
        .dispatchEvent(new MouseEvent('click', {bubbles: true, composed: true}))""")
    settle(page)

    assert chips == [["\u25b6Video\u2026", None, True]]
    assert note == "The model running cannot see pictures."
    assert not page.evaluate("calls.some((c) => c[0] === 'stageVideo')")


def test_the_video_attached_is_said_over_the_composer_and_its_cross_takes_it_off(page):
    page.evaluate("openStudio()")
    assert page.evaluate("root().querySelector('.attached').hidden")
    page.evaluate(VIDEO_ATTACHED)
    row = page.evaluate(ATTACHED)
    placed = page.evaluate("""() => { const at = (n) => n.getBoundingClientRect();
        const row = at(root().querySelector('.attached')), composer = at(root().querySelector('.composer')),
              room = at(window.room());
        return {above: row.bottom <= composer.top + 0.5, close: composer.top - row.bottom < 16,
                inside: row.top >= 0 && row.bottom <= room.height + 0.5 && row.width > 0}; }""")

    assert row == {"hidden": False, "kind": "video",
                   "words": "With your next message: 20 s video \u00b7 about 4,522 tokens", "thumb": True,
                   "label": "Remove the attached video", "title": "Take the video off this message"}
    assert placed == {"above": True, "close": True, "inside": True}

    frame(page).locator(".attached [data-drop]").click()
    settle(page)
    assert page.evaluate("calls.filter((c) => c[0] === 'drop').map((c) => c[1] === 'Ada\\u0000t1')") == [True]
    assert page.evaluate("root().querySelector('.attached').hidden")


def test_a_picture_attached_in_the_panel_is_said_as_a_picture(page):
    page.evaluate("""() => { fake.view.draft.attachment = {localId: "l2", state: "ready", token: "pic1",
        name: "photo.png", preview: GIF}; openStudio(); }""")
    row = page.evaluate(ATTACHED)

    assert row == {"hidden": False, "kind": "picture", "words": "Attached: photo.png", "thumb": True,
                   "label": "Remove the attached picture", "title": "Take the picture off this message"}


def test_a_picture_chosen_is_not_added_to_a_message_that_carries_a_video(page):
    page.evaluate("""() => { localStorage.setItem('forge-assistant:studio-picture', 'first:0'); openStudio(); }""")
    page.evaluate(PICTURES)
    page.evaluate("readPictures()")
    page.evaluate(VIDEO_ATTACHED)
    frame(page).locator(".input").fill("what happens?")
    frame(page).locator(".input").press("Enter")
    page.wait_for_function("calls.some((c) => c[0] === 'submit')")

    assert page.evaluate("calls.filter((c) => c[0] === 'attach' || c[0] === 'submit')") == [
        ["submit", "what happens?", "clip1"]]
    assert page.evaluate("statusLine()") == [
        "A video is already attached to this message, so the first frame was not added.", "info"]
