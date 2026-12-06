"""The Conversation pop-up, a screen at a time: the page's half.

Since 2026-12-05 ("the views are hard to navigate ... top layer to nest")
Python draws every screen of the pop-up and the page keeps which one shows:
the steps taken, ``data-mc-screen`` on the pop-up, the title and what ‹ says.
What a row asks for is written on it -- ``data-mc-go``, ``data-mc-long``,
``data-mc-system``, ``data-mc-ask``, ``data-mc-press`` -- and a handler that
moves the pop-up when it is done says so in a hidden channel. All of that is
run here, in node, against a page in the pop-up's shape: the script's own
``wire()``, a person's presses (trusted, through the window's capture phase,
the button's own handler and the document), a script's presses (not), and the
observers the channel and the editor's title are heard through.
(``tests/test_llm_conversation_screens.py`` holds Python's half and that the
two name the same things.)
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "javascript" / "llm_studio.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

PAGE = r"""
function matches(node, selector) {
    return selector.split(",").some((part) => {
        let rest = part.trim();
        if (!rest) return false;
        const tag = (rest.match(/^[a-z][a-z0-9]*/i) || [""])[0];
        if (tag && node.tagName.toLowerCase() !== tag.toLowerCase()) return false;
        rest = rest.slice(tag.length);
        const id = rest.match(/#([\w-]+)/);
        if (id && node.getAttribute("id") !== id[1]) return false;
        const classes = rest.replace(/\[[^\]]*\]/g, "").match(/\.[\w-]+/g) || [];
        if (!classes.every((c) => node.classList.contains(c.slice(1)))) return false;
        const attrs = rest.match(/\[[^\]]+\]/g) || [];
        return attrs.every((a) => {
            const [, name, value] = a.match(/^\[([\w-]+)(?:="([^"]*)")?\]$/) || [];
            if (!name) return false;
            const held = node.getAttribute(name);
            return value === undefined ? held !== null : held === value;
        });
    });
}

const byId = {};
const pressed = [];

class El {
    constructor(tag, id, className) {
        this.tagName = tag.toUpperCase();
        this.attributes = {};
        this.dataset = {};
        this.children = [];
        this.parentNode = null;
        this.handlers = {};
        this.disabled = false;
        this._text = "";
        this.className = className || "";
        this.scrollTop = 0;
        this.classList = {
            contains: (c) => this.classes().includes(c),
            add: (c) => { if (!this.classes().includes(c)) this.className = this.classes().concat(c).join(" "); },
            remove: (c) => { this.className = this.classes().filter((x) => x !== c).join(" "); },
        };
        if (id) { this.setAttribute("id", id); byId[id] = this; }
    }
    classes() { return this.className.split(/\s+/).filter(Boolean); }
    get parentElement() { return this.parentNode; }
    get textContent() {
        return this.children.length ? this.children.map((c) => c.textContent).join("") : this._text;
    }
    set textContent(value) { this._text = String(value); this.children = []; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
    removeAttribute(name) { delete this.attributes[name]; }
    hasAttribute(name) { return name in this.attributes; }
    append(...children) {
        children.forEach((child) => { child.parentNode = this; this.children.push(child); });
        return this;
    }
    contains(node) {
        for (let at = node; at; at = at.parentNode) if (at === this) return true;
        return false;
    }
    closest(selector) {
        for (let at = this; at; at = at.parentNode) if (at.tagName && matches(at, selector)) return at;
        return null;
    }
    all() { return this.children.flatMap((c) => [c].concat(c.all())); }
    querySelectorAll(selector) { return this.all().filter((n) => matches(n, selector)); }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    addEventListener(kind, fn) { (this.handlers[kind] = this.handlers[kind] || []).push(fn); }
    dispatchEvent(event) {
        event.target = event.target || this;
        for (let at = this; at && !event.stopped; at = at.parentNode) {
            (at.handlers[event.type] || []).forEach((fn) => fn.call(at, event));
            if (!event.bubbles) break;
        }
        return true;
    }
    // A script's press: recorded, then the click goes where a browser sends
    // one, as an event a person did not make.
    click() {
        pressed.push(this.getAttribute("id") || this.className);
        tap(this, false);
    }
    focus() { this.focused = true; }
}

function el(tag, id, className, text, attributes) {
    const node = new El(tag, id, className);
    if (text) node.textContent = text;
    Object.entries(attributes || {}).forEach(([k, v]) => node.setAttribute(k, v));
    return node;
}

// Gradio's hidden text box: the id on its wrapper, the textarea inside.
function box(id, value) {
    const holder = el("div", id, "block mc-llm-long-box");
    const field = el("textarea");
    field.value = value || "";
    field.events = [];
    field.dispatchEvent = (event) => { field.events.push(event.type); return true; };
    holder.append(field);
    return holder;
}

// The page in the pop-up's shape (mc_llm_chat_panel.build).
const chip = el("button", "mc-llm-chat-to-conversation", "", "Conversation");
const sheet = el("div", "mc-llm-chat-conversation", "mc-llm-sheet mc-llm-conversation-sheet");
const back = el("button", "mc-llm-chat-conversation-back", "mc-llm-sheet-back", "‹ Chat");
let closes = 0;
back.addEventListener("click", () => { closes += 1; });     // Gradio's own handler: close
const heading = el("h2", "", "mc-llm-screen-title", "Conversation");
const title = el("div", "mc-llm-chat-conversation-title").append(heading);
const head = el("div", "", "mc-llm-sheet-head").append(back, title);
const nav = el("div", "mc-llm-chat-conversation-nav", "mc-llm-quiet");
const screens = {};
function screen(name, ...children) {
    screens[name] = el("div", "mc-llm-chat-screen-" + name, "mc-llm-screen").append(...children);
    return screens[name];
}
const go = (where, words) => el("button", "", "mc-llm-go-row", words || where, {"data-mc-go": where});
const greetingRow = el("button", "", "mc-llm-go-row mc-llm-long-row", "Greeting",
                       {"data-mc-long": "mc-llm-chat-greeting", "data-mc-long-title": "Greeting",
                        "data-mc-long-subtitle": "Ada"});
const contextRow = el("button", "", "mc-llm-go-row mc-llm-long-row", "Context",
                      {"data-mc-long": "mc-llm-chat-character-context", "data-mc-long-title": "Context",
                       "data-mc-long-placeholder": "Who the character is."});
const systemRow = el("button", "", "mc-llm-go-row mc-llm-long-row", "System prompt",
                     {"data-mc-system": "Ada"});
const texts = el("div", "", "mc-llm-character-texts", "", {"data-mc-title": "Edit Ada"})
    .append(greetingRow, contextRow, systemRow);
const threadRow = el("button", "", "mc-llm-thread-open", "The river",
                     {"data-character": "Ada", "data-thread": "t-2"});
const starRow = el("button", "", "mc-llm-thread-star", "☆", {"data-character": "Ada", "data-thread": "t-2"});
const renamePencil = el("button", "", "mc-llm-thread-rename", "✎",
                        {"data-mc-press": "mc-llm-chat-rename-start"});
const askThread = el("button", "", "mc-llm-danger-ask", "Delete “The river”…", {"data-mc-ask": "thread"});
const askCharacter = el("button", "", "mc-llm-danger-ask", "Delete Ada…", {"data-mc-ask": "character"});
const graceRow = el("button", "", "mc-llm-character-row", "Grace", {"data-character": "Grace"});
const editWords = el("span", "", "", "Edit Ada");
const edit = el("button", "mc-llm-chat-edit-character", "", "").append(editWords);
sheet.append(
    head, nav,
    el("button", "mc-llm-chat-screen-now"), el("button", "mc-llm-chat-system-now"),
    box("mc-llm-chat-character-at"), el("button", "mc-llm-chat-character-now"),
    box("mc-llm-chat-thread-at"), el("button", "mc-llm-chat-thread-now"),
    screen("top", el("div", "mc-llm-chat-thread-card").append(starRow, renamePencil),
           el("button", "mc-llm-chat-go-threads", "", "All threads"),
           el("div", "mc-llm-chat-character-card").append(go("characters", "Talking to Ada")),
           edit, go("more", "More")),
    screen("threads", threadRow, askThread, el("button", "mc-llm-chat-thread-keep", "", "Keep it"),
           el("button", "mc-llm-chat-delete-thread", "", "Delete")),
    screen("characters", graceRow, el("button", "mc-llm-chat-new-character-list", "", "+ New character")),
    screen("character", el("div", "mc-llm-chat-character-texts").append(texts),
           box("mc-llm-chat-greeting", "Hello"), box("mc-llm-chat-character-context", "a reader of maps"),
           askCharacter, el("button", "mc-llm-chat-character-keep", "", "Keep"),
           el("button", "mc-llm-chat-delete-character", "", "Delete"),
           el("button", "mc-llm-chat-editor-cancel", "", "Cancel"),
           el("button", "mc-llm-chat-new-character", "", "+ New")),
    screen("more", go("emotion", "Emotion"), go("context", "Context window")),
    screen("emotion"), screen("context"),
);
const app = el("div", "", "gradio-app").append(chip, sheet);
const outside = el("div", "", "elsewhere");

// The window and the document, and where a click goes: the window's capture
// listeners, the target and what holds it (Gradio's own handlers), the
// document's listeners, then the window's bubbling ones.
const documentListeners = {};
const windowListeners = {};
const errors = [];
const observers = [];
globalThis.console.error = (...args) => { errors.push(args.map(String).join(" ")); };
globalThis.Event = function (kind, init) { this.type = kind; this.bubbles = !!(init && init.bubbles); };
globalThis.CustomEvent = function (kind, init) { this.type = kind; this.detail = init && init.detail; };
globalThis.document = {
    documentElement: {scrollTop: 0, getAttribute: () => null, setAttribute() {}, removeAttribute() {}},
    body: el("body"),
    querySelector: (selector) => (selector.startsWith("#") ? byId[selector.slice(1)] || null
                                  : app.querySelector(selector)),
    querySelectorAll: (selector) => app.querySelectorAll(selector),
    createElement: (tag) => el(tag),
    addEventListener(kind, fn) { (documentListeners[kind] = documentListeners[kind] || []).push(fn); },
    dispatchEvent(event) { (documentListeners[event.type] || []).forEach((fn) => fn(event)); return true; },
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.addEventListener = (kind, fn, capture) => {
    (windowListeners[kind] = windowListeners[kind] || []).push({fn, capture: !!capture});
};
globalThis.innerHeight = 900;
globalThis.innerWidth = 1200;
globalThis.scrollY = 0;
const timeouts = [];
globalThis.setTimeout = (fn, ms) => { if (!ms) { fn(); return 0; } timeouts.push(fn); return timeouts.length; };
globalThis.clearTimeout = () => {};
globalThis.setInterval = () => 0;
globalThis.clearInterval = () => {};
globalThis.MutationObserver = function (heard) {
    this.observe = (node, options) => observers.push({node, heard, options});
    this.disconnect = () => {};
};
globalThis.gradioApp = () => globalThis.document;
const updates = [];
globalThis.updateInput = UPDATE_INPUT ? (field) => updates.push(field.value) : undefined;
const sheets = [];
globalThis.mcSheet = SHARED_SHEET ? {prompt(spec) { sheets.push(spec); return {close() {}}; }} : undefined;
const opened = [];
globalThis.forgeAssistant = {systemEditor: {open(who) { opened.push(who); }}};

function tap(target, trusted) {
    const event = {type: "click", target, isTrusted: trusted !== false, bubbles: true, button: 0,
                   stopped: false, defaulted: false,
                   stopPropagation() { this.stopped = true; },
                   stopImmediatePropagation() { this.stopped = true; },
                   preventDefault() { this.defaulted = true; }};
    for (const one of windowListeners.click || []) {
        if (one.capture && !event.stopped) one.fn(event);
    }
    for (let at = target; at && !event.stopped; at = at.parentNode) {
        (at.handlers.click || []).forEach((fn) => fn.call(at, event));
    }
    if (!event.stopped) (documentListeners.click || []).forEach((fn) => fn(event));
    for (const one of windowListeners.click || []) {
        if (!one.capture && !event.stopped) one.fn(event);
    }
    return event;
}

// What a handler answered, drawn into a component a script is watching.
function mutate(node) {
    observers.filter((one) => one.node === node || one.node.contains(node))
             .forEach((one) => one.heard([], one));
}

let stamps = 0;
function answer(where) {
    stamps += 1;
    nav.children = [];
    nav.append(el("span", "", "mc-llm-nav", "", {"data-mc-nav": where, "data-mc-stamp": String(stamps)}));
    mutate(nav);
}

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = (fn) => loaded.push(fn);

SOURCE

// What the page holds before the script first runs.
SETUP

loaded.forEach((fn) => fn());

function shows() {
    return {screen: sheet.getAttribute("data-mc-screen"), title: heading.textContent,
            back: back.textContent, says: back.getAttribute("aria-label"),
            asking: sheet.getAttribute("data-mc-asking"), scroll: sheet.scrollTop};
}

const out = {};
SCENARIO
out.errors = errors;
console.log(JSON.stringify(out));
"""


def page(scenario: str, *, setup: str = "", shared_sheet: bool = True,
         update_input: bool = True) -> dict:
    """What ``scenario`` found, run on the page after ``wire()``; ``setup``
    runs before it. The script goes in last, so nothing in it is replaced."""
    harness = (PAGE.replace("SCENARIO", scenario)
               .replace("SETUP", setup)
               .replace("SHARED_SHEET", json.dumps(shared_sheet))
               .replace("UPDATE_INPUT", json.dumps(update_input))
               .replace("SOURCE", SCRIPT.read_text(encoding="utf-8")))
    result = subprocess.run(["node", "--input-type=module", "-e", harness],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    found = json.loads(result.stdout.strip().splitlines()[-1])
    assert not [line for line in found["errors"] if "Conversation pop-up" in line], found["errors"]
    return found


class TestStepping:
    def test_it_opens_on_the_top(self):
        shown = page("out.shown = shows();")["shown"]

        assert shown["screen"] == "top"
        assert shown["title"] == "Conversation"
        assert (shown["back"], shown["says"]) == ("‹ Chat", "Close Conversation")

    def test_a_row_steps_into_its_screen_and_says_where_back_goes(self):
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            out.more = shows();
            tap(screens.more.querySelector('[data-mc-go="emotion"]'));
            out.emotion = shows();
        """)

        assert found["more"]["screen"] == "more" and found["more"]["title"] == "More"
        assert (found["more"]["back"], found["more"]["says"]) == ("‹ Conversation",
                                                                   "Back to Conversation")
        assert found["emotion"]["title"] == "Emotion"
        assert (found["emotion"]["back"], found["emotion"]["says"]) == ("‹ More", "Back to More")

    def test_a_second_press_of_a_row_is_not_a_second_step(self):
        """A double tap, or Edit pressed again on its own screen, takes one step:
        ‹ then goes back where the person came from, not to the same screen."""
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            out.twice = shows();
            tap(back);
            out.back = shows();
        """)

        assert found["twice"]["screen"] == "more"
        assert found["twice"]["back"] == "‹ Conversation"
        assert found["back"]["screen"] == "top"

    def test_a_press_on_a_row_s_words_is_the_row_s(self):
        found = page("""
            const words = el("span", "", "mc-llm-go-label", "Talking to");
            screens.top.querySelector('[data-mc-go="characters"]').append(words);
            tap(words);
            out.shown = shows();
        """)

        assert found["shown"]["screen"] == "characters"
        assert found["shown"]["title"] == "Talking to"

    def test_a_person_s_back_steps_back_and_does_not_close(self):
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            tap(screens.more.querySelector('[data-mc-go="context"]'));
            const event = tap(back);
            out.once = shows();
            out.stopped = event.stopped;
            tap(back);
            out.twice = shows();
            out.closes = closes;
        """)

        assert found["once"]["screen"] == "more" and found["stopped"] is True
        assert found["twice"]["screen"] == "top"
        assert found["closes"] == 0, "Gradio's handler, which closes, never heard them"

    def test_back_on_the_top_is_left_to_close_the_pop_up(self):
        found = page("tap(back); out.closes = closes; out.shown = shows();")

        assert found["closes"] == 1
        assert found["shown"]["screen"] == "top"

    def test_a_script_s_press_of_back_closes_from_any_screen(self):
        """A tap outside presses ‹ (``element.click()``): the pop-up goes."""
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            back.click();
            out.closes = closes;
            out.shown = shows();
        """)

        assert found["closes"] == 1
        assert found["shown"]["screen"] == "more", "the steps are the page's; Gradio closes"

    def test_a_step_back_to_the_top_or_more_draws_them_again(self):
        """What a screen below changed -- a star, an emotion -- shows there."""
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            tap(screens.more.querySelector('[data-mc-go="emotion"]'));
            out.into = pressed.slice();
            tap(back);
            out.toMore = pressed.slice();
            pressed.length = 0;
            tap(back);
            out.toTop = pressed.slice();
            pressed.length = 0;
            tap(screens.top.querySelector('[data-mc-go="characters"]'));
            tap(back);
            out.fromCharacters = pressed.slice();
        """)

        assert found["into"] == [], "a step in asks nothing of the server"
        assert found["toMore"] == ["mc-llm-chat-screen-now"]
        assert found["toTop"] == ["mc-llm-chat-screen-now"]
        assert found["fromCharacters"] == ["mc-llm-chat-screen-now"]

    def test_a_screen_stepped_into_starts_at_its_top_and_back_finds_the_place(self):
        found = page("""
            sheet.scrollTop = 640;
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            out.into = sheet.scrollTop;
            sheet.scrollTop = 120;
            tap(back);
            out.back = sheet.scrollTop;
        """)

        assert found["into"] == 0
        assert found["back"] == 640

    def test_the_chip_opens_it_on_the_top_whatever_it_showed_last(self):
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            tap(screens.more.querySelector('[data-mc-go="emotion"]'));
            tap(chip);
            out.shown = shows();
        """)

        assert found["shown"]["screen"] == "top"
        assert found["shown"]["back"] == "‹ Chat"

    def test_a_thread_opened_is_what_the_top_shows(self):
        found = page("""
            tap(screens.top.querySelector("#mc-llm-chat-go-threads"));
            out.list = shows();
            tap(threadRow);
            out.shown = shows();
            out.asked = byId["mc-llm-chat-thread-at"].children[0].value;
            out.pressed = pressed.slice();
        """)

        assert found["list"]["screen"] == "threads" and found["list"]["title"] == "Threads"
        assert found["shown"]["screen"] == "top"
        assert json.loads(found["asked"]) == {"do": "open", "character": "Ada", "thread": "t-2"}
        assert "mc-llm-chat-thread-now" in found["pressed"]

    def test_a_star_stays_where_it_is(self):
        found = page("""
            tap(screens.top.querySelector("#mc-llm-chat-go-threads"));
            const star = el("button", "", "mc-llm-thread-star", "☆", {"data-character": "Ada", "data-thread": "t-2"});
            screens.threads.append(star);
            tap(star);
            out.shown = shows();
        """)

        assert found["shown"]["screen"] == "threads"


class TestTheCharacterScreens:
    def test_edit_steps_to_the_editor_at_its_top_titled_by_the_character(self):
        """+ New and Edit brought the editor into view while it was part of the
        one long sheet; it is a screen of its own now, and starts at its top."""
        found = page("""
            sheet.scrollTop = 800;
            tap(editWords);
            out.shown = shows();
        """)

        assert found["shown"]["screen"] == "character"
        assert found["shown"]["title"] == "Edit Ada"
        assert found["shown"]["scroll"] == 0

    def test_new_steps_to_the_editor_as_a_new_character(self):
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="characters"]'));
            sheet.scrollTop = 300;
            tap(byId["mc-llm-chat-new-character-list"]);
            out.shown = shows();
        """)

        assert found["shown"]["screen"] == "character"
        assert found["shown"]["title"] == "New character"
        assert found["shown"]["scroll"] == 0
        assert found["shown"]["back"] == "‹ Talking to"

    def test_the_title_follows_what_the_editor_was_drawn_for(self):
        """A new character saved is the character it is now: Python draws the
        rows again with their title, and the page hears it."""
        found = page("""
            tap(byId["mc-llm-chat-new-character-list"]);
            texts.setAttribute("data-mc-title", "Edit Grace");
            mutate(texts);
            out.shown = shows();
        """)

        assert found["shown"]["title"] == "Edit Grace"

    def test_cancel_steps_back(self):
        found = page("""
            tap(editWords);
            tap(byId["mc-llm-chat-editor-cancel"]);
            out.shown = shows();
        """)

        assert found["shown"]["screen"] == "top"

    def test_a_character_row_talks_to_it_and_goes_to_the_top(self):
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="characters"]'));
            tap(graceRow);
            out.shown = shows();
            out.asked = byId["mc-llm-chat-character-at"].children[0].value;
            out.pressed = pressed.slice();
        """)

        assert found["shown"]["screen"] == "top"
        assert json.loads(found["asked"]) == {"character": "Grace"}
        assert found["pressed"][-1] == "mc-llm-chat-character-now"


class TestWhatAHandlerSays:
    def test_back_and_top_move_the_pop_up(self):
        found = page("""
            tap(editWords);
            answer("back");
            out.saved = shows();
            tap(editWords);
            tap(byId["mc-llm-chat-new-character"]);
            answer("top");
            out.deleted = shows();
        """)

        assert found["saved"]["screen"] == "top"
        assert found["deleted"]["screen"] == "top"

    def test_an_answer_is_read_once(self):
        """Gradio may draw the channel again with the same answer in it."""
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            tap(screens.more.querySelector('[data-mc-go="emotion"]'));
            answer("back");
            out.once = shows();
            mutate(nav);
            out.again = shows();
        """)

        assert found["once"]["screen"] == "more"
        assert found["again"]["screen"] == "more"

    def test_what_the_channel_held_when_the_page_came_is_an_old_answer(self):
        """The last save's answer is still in the channel after a reload; the
        first time Gradio draws it again must not step anywhere."""
        found = page("""
            tap(screens.top.querySelector('[data-mc-go="more"]'));
            mutate(nav);
            out.shown = shows();
        """, setup="""
            nav.append(el("span", "", "mc-llm-nav", "", {"data-mc-nav": "back", "data-mc-stamp": "41"}));
        """)

        assert found["shown"]["screen"] == "more"


class TestLongTexts:
    def test_a_long_text_opens_in_the_shared_sheet(self):
        found = page("""
            tap(editWords);
            tap(contextRow);
            out.spec = {name: sheets[0].name, title: sheets[0].title, text: sheets[0].text,
                        placeholder: sheets[0].placeholder, subtitle: sheets[0].subtitle};
        """)

        assert found["spec"] == {"name": "conversation-text", "title": "Context",
                                 "text": "a reader of maps", "placeholder": "Who the character is.",
                                 "subtitle": ""}

    def test_done_writes_the_hidden_box_as_typing_would(self):
        found = page("""
            tap(greetingRow);
            sheets[0].done("Good evening", {changed: true});
            out.value = byId["mc-llm-chat-greeting"].children[0].value;
            out.updates = updates;
        """)

        assert found["value"] == "Good evening"
        assert found["updates"] == ["Good evening"]

    def test_without_forge_s_update_input_it_is_an_input_event(self):
        found = page("""
            tap(greetingRow);
            sheets[0].done("Good evening", {changed: true});
            out.events = byId["mc-llm-chat-greeting"].children[0].events;
        """, update_input=False)

        assert found["events"] == ["input"]

    def test_done_with_nothing_changed_writes_nothing(self):
        found = page("""
            tap(greetingRow);
            sheets[0].done("Hello", {changed: false});
            out.updates = updates;
            out.value = byId["mc-llm-chat-greeting"].children[0].value;
        """)

        assert found["updates"] == []
        assert found["value"] == "Hello"

    def test_without_the_shared_sheet_the_box_is_shown_where_it_is(self):
        found = page("""
            tap(contextRow);
            const holder = byId["mc-llm-chat-character-context"];
            out.shown = holder.classList.contains("mc-llm-long-shown");
            out.focused = !!holder.children[0].focused;
        """, shared_sheet=False)

        assert found["shown"] is True and found["focused"] is True


class TestTheSystemPrompt:
    def test_its_row_opens_the_full_window_editor_on_the_character(self):
        found = page("tap(editWords); tap(systemRow); out.opened = opened; out.shown = shows();")

        assert found["opened"] == ["Ada"]
        assert found["shown"]["screen"] == "character", "the editor opens over the pop-up"

    def test_a_save_in_the_editor_draws_the_card_again(self):
        found = page("""
            document.dispatchEvent(new CustomEvent("mc:system-prompt-saved",
                                                   {detail: {character: "Ada", source: "llm-studio"}}));
            out.pressed = pressed.slice();
        """)

        assert found["pressed"] == ["mc-llm-chat-system-now"]


class TestADeleteAsksFirst:
    def test_the_question_is_asked_on_the_pop_up(self):
        found = page("""
            tap(screens.top.querySelector("#mc-llm-chat-go-threads"));
            tap(askThread);
            out.asking = shows().asking;
            tap(byId["mc-llm-chat-thread-keep"]);
            out.kept = shows().asking;
        """)

        assert found["asking"] == "thread"
        assert found["kept"] is None

    def test_a_step_puts_the_question_away(self):
        found = page("""
            tap(editWords);
            tap(askCharacter);
            out.asking = shows().asking;
            tap(back);
            out.after = shows().asking;
        """)

        assert found["asking"] == "character"
        assert found["after"] is None

    def test_the_answer_delete_puts_it_away_too(self):
        found = page("""
            tap(editWords);
            tap(askCharacter);
            tap(byId["mc-llm-chat-delete-character"]);
            out.after = shows().asking;
        """)

        assert found["after"] is None


class TestAPressNamed:
    def test_a_row_presses_the_hidden_button_it_names(self):
        found = page("""
            const target = el("button", "mc-llm-chat-rename-start");
            sheet.append(target);
            tap(renamePencil);
            out.pressed = pressed.slice();
            out.shown = shows();
        """)

        assert found["pressed"] == ["mc-llm-chat-rename-start"]
        assert found["shown"]["screen"] == "top"

    def test_a_press_outside_the_pop_up_is_not_its(self):
        found = page("""
            outside.append(el("button", "", "mc-llm-go-row", "x", {"data-mc-go": "more"}));
            app.append(outside);
            tap(outside.children[0]);
            out.shown = shows();
        """)

        assert found["shown"]["screen"] == "top"
