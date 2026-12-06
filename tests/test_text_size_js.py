"""The conversation's text sizes, executed under node.

2026-12-06: "I want the conversation view to have a scroll bar just like that
one we added to the gear icon in the text to image / image to image prompt input
pop up ... I should be able to not only resize the text in the conversation, but
resize the text in the input field i use to send ... my big problem right now is
font size and text editing, because its so small right now."

``javascript/mc_text_size.js`` keeps two sizes per view in this browser --
Messages and Typing -- and draws their sliders; LLM Studio's Conversation tab
puts them under its Aa button and says each on the tab's root
(``javascript/llm_studio.js``), and hands the typing size and the edited
message's picture to the message editor. What is run here is the keeping, the
drawing and that wiring; the cascade they feed is checked on a real Gradio 4.40
page (``tests/live/llm_studio_text_size_live.py``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JAVASCRIPT = Path(__file__).resolve().parent.parent / "javascript"
SIZES = JAVASCRIPT / "mc_text_size.js"
STUDIO = JAVASCRIPT / "llm_studio.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

DOM = r"""
const elements = {};
const documentListeners = [];
const timers = [];
let focused = null;
class ClassList {
    constructor() { this.names = new Set(); }
    add(...names) { names.forEach((n) => this.names.add(n)); }
    remove(...names) { names.forEach((n) => this.names.delete(n)); }
    contains(name) { return this.names.has(name); }
    toggle(name, on) { if (on) this.add(name); else this.remove(name); }
}
function make(tag, id) {
    const node = {
        tagName: (tag || "div").toUpperCase(), id: id || "", nodeType: 1, dataset: {},
        children: [], parentElement: null, attrs: {}, listeners: {}, shown: true,
        offsetTop: 0, offsetHeight: 0, value: "", textContent: "", title: "", type: "",
        fontSize: "16px",
        style: {values: {},
                setProperty(name, value) { this.values[name] = String(value); },
                getPropertyValue(name) { return this.values[name] || ""; },
                removeProperty(name) { delete this.values[name]; }},
        get offsetParent() {
            let at = this;
            while (at) { if (!at.shown) return null; at = at.parentElement; }
            return this.parentElement ? page : null;
        },
        get parentNode() { return this.parentElement; },
        get className() { return Array.from(this.classList.names).join(" "); },
        set className(value) {
            this.classList.names = new Set(String(value).split(/\s+/).filter(Boolean));
        },
        setAttribute(name, value) { this.attrs[name] = String(value); },
        getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; },
        hasAttribute(name) { return name in this.attrs; },
        removeAttribute(name) { delete this.attrs[name]; },
        appendChild(child) {
            if (child.parentElement) child.parentElement.removeChild(child);
            child.parentElement = this; this.children.push(child); return child;
        },
        removeChild(child) {
            this.children = this.children.filter((c) => c !== child);
            child.parentElement = null; return child;
        },
        addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
        removeEventListener(type, fn) {
            this.listeners[type] = (this.listeners[type] || []).filter((f) => f !== fn);
        },
        fire(type, event) {
            (this.listeners[type] || []).forEach((fn) => fn(Object.assign({target: this,
                preventDefault() {}, stopPropagation() {}}, event || {})));
        },
        click() { this.fire("click"); },
        focus() { focused = this; },
        querySelector(selector) { return findAll(this, selector)[0] || null; },
        querySelectorAll(selector) { return findAll(this, selector); },
        contains(other) {
            let at = other;
            while (at) { if (at === this) return true; at = at.parentElement; }
            return false;
        },
        getClientRects() { return this.shown ? [1] : []; },
        getBoundingClientRect() { return {top: 0, left: 0, width: 0, height: 0}; },
    };
    node.classList = new ClassList();
    if (id) elements[id] = node;
    return node;
}
function matches(node, selector) {
    if (selector.startsWith("#")) return node.id === selector.slice(1);
    if (selector.startsWith(".")) return node.classList.contains(selector.slice(1));
    return node.tagName === selector.toUpperCase();
}
function findAll(root, selector) {
    const found = [];
    for (const child of root.children) {
        if (matches(child, selector)) found.push(child);
        found.push(...findAll(child, selector));
    }
    return found;
}
const page = make("div", "page");
globalThis.document = {
    documentElement: {scrollTop: 0, clientWidth: 1280, clientHeight: 900,
                      getAttribute: () => null, setAttribute() {}, removeAttribute() {}},
    body: page,
    querySelector: (selector) => selector.startsWith("#")
        ? (elements[selector.slice(1)] || null) : (findAll(page, selector)[0] || null),
    querySelectorAll: (selector) => findAll(page, selector),
    getElementById: (id) => elements[id] || null,
    createElement: (tag) => make(tag),
    addEventListener(type, fn, capture) { documentListeners.push({type, fn, capture: !!capture}); },
    removeEventListener(type, fn, capture) {
        const at = documentListeners.findIndex((l) => l.type === type && l.fn === fn
                                               && l.capture === !!capture);
        if (at >= 0) documentListeners.splice(at, 1);
    },
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.getComputedStyle = (node) => ({visibility: "visible", fontSize: node.fontSize,
                                          getPropertyValue: () => ""});
globalThis.requestAnimationFrame = (fn) => { fn(); return 1; };
globalThis.setTimeout = (fn, ms) => { timers.push(fn); return timers.length; };
globalThis.clearTimeout = (handle) => { if (handle) timers[handle - 1] = null; };
globalThis.setInterval = () => 0;
const observers = [];
globalThis.MutationObserver = function (callback) {
    const watching = {callback, target: null, live: true};
    observers.push(watching);
    this.observe = (target) => { watching.target = target; };
    this.disconnect = () => { watching.live = false; };
};
const mutate = () => observers.filter((o) => o.live).forEach((o) => o.callback([]));
const store = {};
globalThis.localStorage = {
    getItem: (key) => (key in store ? store[key] : null),
    setItem: (key, value) => { store[key] = String(value); },
    removeItem: (key) => { delete store[key]; },
};
globalThis.gradioApp = () => globalThis.document;
const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};
const settle = () => new Promise((resolve) => setImmediate(resolve));
const press = (type, target, extra) => documentListeners.filter((l) => l.type === type)
    .forEach((l) => l.fn(Object.assign({target, key: "", preventDefault() {},
                                        stopPropagation() {}}, extra || {})));
"""


def run(scenario: str, sources=("sizes",), before: str = "") -> dict:
    files = {"sizes": SIZES, "studio": STUDIO}
    body = "\n".join(files[name].read_text(encoding="utf-8") for name in sources)
    harness = DOM + before + "\n" + body + "\n" + scenario
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestKeeping:
    def test_a_size_is_kept_per_view_and_kind_and_nothing_else_is(self):
        found = run("""
            const sizes = window.mcTextSize;
            const kept = sizes.keep("llm-studio", "messages", 22);
            console.log(JSON.stringify({
                kept, store,
                here: sizes.kept("llm-studio", "messages"),
                panel: sizes.kept("panel", "messages"),
                typing: sizes.kept("llm-studio", "typing"),
            }));
        """)

        assert found["kept"] == 22
        assert found["store"] == {"mc-text-size:llm-studio:messages": "22"}
        assert found["here"] == 22
        assert found["panel"] == 0 and found["typing"] == 0

    def test_a_size_outside_the_range_or_not_a_number_is_none(self):
        found = run("""
            const sizes = window.mcTextSize;
            const answers = [11, 41, "x", null, 0, 12, 40, 17.6].map(
                (size) => sizes.keep("v", "messages", size));
            store["mc-text-size:v:typing"] = "999";
            console.log(JSON.stringify({answers, typing: sizes.kept("v", "typing"), store}));
        """)

        assert found["answers"] == [0, 0, 0, 0, 0, 12, 40, 18]
        assert found["typing"] == 0, "a stored value out of range is no size"

    def test_zero_forgets_it(self):
        found = run("""
            const sizes = window.mcTextSize;
            sizes.keep("v", "messages", 20);
            sizes.keep("v", "messages", 0);
            console.log(JSON.stringify({store, kept: sizes.kept("v", "messages")}));
        """)

        assert found == {"store": {}, "kept": 0}

    def test_a_browser_that_keeps_nothing_still_has_the_size_while_the_page_is_open(self):
        """A private window, a full quota: the size is the page's until it is
        reloaded, and the row says the size the page shows."""
        found = run("""
            Object.defineProperty(globalThis, "localStorage", {get() { throw new Error("denied"); }});
            const told = [];
            const rows = window.mcTextSize.rows({view: "v", kinds: ["messages"],
                                                 apply: (kind, size) => told.push([kind, size])});
            const range = rows.querySelector(".mc-text-size-range");
            range.value = "24";
            range.fire("input");
            console.log(JSON.stringify({told, kept: window.mcTextSize.kept("v", "messages"),
                said: rows.querySelector(".mc-text-size-value").textContent}));
        """)

        assert found == {"told": [["messages", 24]], "kept": 24, "said": "24 px"}


class TestTheRows:
    def test_a_row_per_kind_like_the_prompt_editors_slider(self):
        found = run("""
            const rows = window.mcTextSize.rows({view: "v", kinds: ["messages", "typing", "nope"]});
            const each = rows.querySelectorAll(".mc-text-size-row").map((row) => ({
                kind: row.dataset.kind,
                parts: row.children.map((n) => n.className),
                name: row.children[0].textContent,
                range: (() => { const r = row.querySelector(".mc-text-size-range");
                                return [r.type, r.min, r.max, r.step,
                                        r.getAttribute("aria-label")]; })(),
            }));
            console.log(JSON.stringify({role: rows.getAttribute("role"),
                                        label: rows.getAttribute("aria-label"), each,
                                        reset: rows.querySelector(".mc-text-size-reset").textContent}));
        """)

        assert found["role"] == "group" and found["label"] == "Text size"
        assert [row["kind"] for row in found["each"]] == ["messages", "typing"]
        assert found["each"][0]["parts"] == ["mc-text-size-name", "mc-text-size-small",
                                             "mc-text-size-range", "mc-text-size-large",
                                             "mc-text-size-value"]
        assert found["each"][0]["name"] == "Messages" and found["each"][1]["name"] == "Typing"
        assert found["each"][1]["range"] == ["range", "12", "40", "1", "Typing text size"]
        assert found["reset"] == "Reset"

    def test_a_slider_starts_at_the_size_kept_else_at_the_size_shown(self):
        found = run("""
            window.mcTextSize.keep("v", "messages", 26);
            const rows = window.mcTextSize.rows({view: "v", kinds: ["messages", "typing"],
                                                 drawn: (kind) => kind === "typing" ? 14 : 99});
            const [messages, typing] = rows.querySelectorAll(".mc-text-size-row");
            console.log(JSON.stringify({
                messages: [messages.querySelector(".mc-text-size-range").value,
                           messages.querySelector(".mc-text-size-value").textContent],
                typing: [typing.querySelector(".mc-text-size-range").value,
                         typing.querySelector(".mc-text-size-value").textContent],
            }));
        """)

        assert found["messages"] == ["26", "26 px"]
        assert found["typing"] == ["14", "Default"], "the page's own until one is chosen"

    def test_a_move_is_applied_and_kept_at_once(self):
        found = run("""
            const told = [];
            const rows = window.mcTextSize.rows({view: "v", kinds: ["messages", "typing"],
                                                 apply: (kind, size) => told.push([kind, size])});
            const typing = rows.querySelectorAll(".mc-text-size-range")[1];
            typing.value = "21";
            typing.fire("input");
            console.log(JSON.stringify({told, store,
                said: rows.querySelectorAll(".mc-text-size-value")[1].textContent}));
        """)

        assert found["told"] == [["typing", 21]]
        assert found["store"] == {"mc-text-size:v:typing": "21"}
        assert found["said"] == "21 px"

    def test_reset_puts_both_back_to_the_page_s_own(self):
        found = run("""
            const told = [];
            let reset = 0;
            window.mcTextSize.keep("v", "messages", 30);
            window.mcTextSize.keep("v", "typing", 20);
            const rows = window.mcTextSize.rows({view: "v", kinds: ["messages", "typing"],
                apply: (kind, size) => told.push([kind, size]), drawn: () => 15,
                onReset: () => { reset += 1; }});
            rows.querySelector(".mc-text-size-reset").fire("click");
            console.log(JSON.stringify({told, store, reset,
                said: rows.querySelectorAll(".mc-text-size-value").map((n) => n.textContent)}));
        """)

        assert found["told"] == [["messages", 0], ["typing", 0]]
        assert found["store"] == {}
        assert found["reset"] == 1
        assert found["said"] == ["Default", "Default"]


# -- LLM Studio's Aa button --------------------------------------------------- #

TAB = """
const studio = page.appendChild(make("div", "mc-llm-studio"));
const stage = studio.appendChild(make("div", "mc-llm-chat-stage"));
const header = stage.appendChild(make("div"));
header.className = "mc-llm-chat-header";
header.offsetTop = 6;
header.offsetHeight = 48;
const aaHolder = header.appendChild(make("div", "mc-llm-chat-text-size"));
const aa = aaHolder.appendChild(make("button"));
const transcript = stage.appendChild(make("div", "mc-llm-chat-transcript"));
const bubble = transcript.appendChild(make("div"));
bubble.className = "message";
bubble.fontSize = "16px";
const composerHolder = stage.appendChild(make("div", "mc-llm-chat-message"));
const composer = composerHolder.appendChild(make("textarea"));
composer.fontSize = "14px";
const root = () => ({message: studio.style.getPropertyValue("--mc-llm-message-size"),
                     typing: studio.style.getPropertyValue("--mc-llm-typing-size"),
                     marks: [studio.getAttribute("data-mc-message-size"),
                             studio.getAttribute("data-mc-typing-size")]});
const panel = () => stage.querySelector(".mc-llm-text-sizes");
"""


def studio_run(scenario: str, before: str = "") -> dict:
    files = DOM + TAB + before + "\n" + SIZES.read_text(encoding="utf-8") + "\n" \
        + STUDIO.read_text(encoding="utf-8") + "\nloaded.forEach((fn) => fn());\n" + scenario
    result = subprocess.run(["node", "--input-type=module"], input=files,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestLLMStudiosSizes:
    def test_the_sizes_kept_are_said_on_the_tab_s_root_and_nothing_for_the_rest(self):
        found = studio_run("""
            console.log(JSON.stringify(root()));
        """, before="""
            store["mc-text-size:llm-studio:messages"] = "22";
        """)

        assert found["message"] == "22px"
        assert found["typing"] == ""
        assert found["marks"] == ["22", None]

    def test_a_size_forgotten_elsewhere_is_taken_off_at_the_next_update(self):
        found = studio_run("""
            const before = root();
            delete store["mc-text-size:llm-studio:messages"];
            loaded.forEach((fn) => fn());
            console.log(JSON.stringify({before, after: root()}));
        """, before="""
            store["mc-text-size:llm-studio:messages"] = "30";
        """)

        assert found["before"]["message"] == "30px"
        assert found["after"] == {"message": "", "typing": "", "marks": [None, None]}

    def test_aa_opens_the_two_sliders_under_the_header_and_closes_them_again(self):
        found = studio_run("""
            const wired = {expanded: aa.getAttribute("aria-expanded"),
                           controls: aa.getAttribute("aria-controls"),
                           label: aa.getAttribute("aria-label")};
            const before = documentListeners.length;
            aa.click();
            const open = panel();
            const shown = {role: open.getAttribute("role"), id: open.id, top: open.style.top,
                           kinds: open.querySelectorAll(".mc-text-size-row").map((r) => r.dataset.kind),
                           expanded: aa.getAttribute("aria-expanded"),
                           focused: focused === open.querySelector("input"),
                           listening: documentListeners.slice(before)
                               .map((l) => l.type + (l.capture ? "!" : ""))};
            aa.click();
            console.log(JSON.stringify({wired, shown, closed: panel(),
                                        expanded: aa.getAttribute("aria-expanded"),
                                        listening: documentListeners.length - before}));
        """)

        assert found["wired"] == {"expanded": "false", "controls": "mc-llm-chat-text-sizes",
                                  "label": "Text size"}
        assert found["shown"]["role"] == "dialog" and found["shown"]["id"] == "mc-llm-chat-text-sizes"
        assert found["shown"]["top"] == "58px", "under the header, whatever its height"
        assert found["shown"]["kinds"] == ["messages", "typing"]
        assert found["shown"]["expanded"] == "true" and found["shown"]["focused"] is True
        assert sorted(found["shown"]["listening"]) == ["keydown!", "pointerdown!"]
        assert found["closed"] is None and found["expanded"] == "false"
        assert found["listening"] == 0, "nothing left listening once it is shut"

    def test_it_is_wired_once_however_often_the_tab_updates(self):
        """Counted, and not only pressed: three wirings open the panel on a
        press as one does -- open, shut, open."""
        found = studio_run("""
            loaded.forEach((fn) => fn());
            loaded.forEach((fn) => fn());
            aa.click();
            console.log(JSON.stringify({panels: stage.querySelectorAll(".mc-llm-text-sizes").length,
                                        listening: (aa.listeners.click || []).length}));
        """)

        assert found == {"panels": 1, "listening": 1}

    def test_a_press_outside_closes_it_and_one_inside_does_not(self):
        found = studio_run("""
            aa.click();
            const range = panel().querySelector(".mc-text-size-range");
            press("pointerdown", range);
            const inside = !!panel();
            press("pointerdown", aa);
            const onButton = !!panel();
            press("pointerdown", transcript);
            console.log(JSON.stringify({inside, onButton, outside: !!panel()}));
        """)

        assert found == {"inside": True, "onButton": True, "outside": False}

    def test_escape_closes_it_and_gives_the_button_the_focus(self):
        found = studio_run("""
            aa.click();
            press("keydown", panel().querySelector("input"), {key: "Escape"});
            console.log(JSON.stringify({open: !!panel(), focused: focused === aa}));
        """)

        assert found == {"open": False, "focused": True}

    def test_a_slider_says_its_size_on_the_root_as_it_moves(self):
        found = studio_run("""
            aa.click();
            const [messages, typing] = panel().querySelectorAll(".mc-text-size-range");
            const starts = [messages.value, typing.value];
            typing.value = "24";
            typing.fire("input");
            const moved = root();
            panel().querySelector(".mc-text-size-reset").fire("click");
            console.log(JSON.stringify({starts, moved, reset: root(), store}));
        """)

        assert found["starts"] == ["16", "14"], "from the sizes the page shows"
        assert found["moved"]["typing"] == "24px" and found["moved"]["marks"] == [None, "24"]
        assert found["reset"] == {"message": "", "typing": "", "marks": [None, None]}
        assert found["store"] == {}

    def test_a_new_typing_size_fits_the_boxes_gradio_has_sized_again(self):
        """Gradio fits a box to its words on ``input`` alone, so a box it has
        sized keeps the old size's height until the next key. Asked again
        through its own listener, by an ``input`` that does not bubble -- and
        only when the typing size changed, and only a box with a height of its
        own."""
        found = studio_run("""
            const editHolder = stage.appendChild(make("div", "mc-llm-chat-editor"));
            const editField = editHolder.appendChild(make("textarea"));
            const heard = [];
            const listen = (name, field) => {
                field.dispatchEvent = (event) => heard.push([name, event.type, event.bubbles]);
            };
            listen("send box", composer);
            listen("edit box", editField);
            aa.click();
            const [messages, typing] = panel().querySelectorAll(".mc-text-size-range");
            typing.value = "24";
            typing.fire("input");
            const untouched = heard.length;
            composer.style.height = "42px";
            typing.value = "26";
            typing.fire("input");
            const sized = heard.slice();
            editField.style.height = "60px";
            messages.value = "30";
            messages.fire("input");
            loaded.forEach((fn) => fn());
            const unchanged = heard.length;
            panel().querySelector(".mc-text-size-reset").fire("click");
            console.log(JSON.stringify({untouched, sized, unchanged, reset: heard.slice(sized.length)}));
        """)

        assert found["untouched"] == 0, "a box Gradio never sized is as tall as its line"
        assert found["sized"] == [["send box", "input", False]]
        assert found["unchanged"] == 1, "the messages' size, and the same size again, fit nothing"
        assert found["reset"] == [["send box", "input", False], ["edit box", "input", False]]


# -- the message editor's picture and typing size, from LLM Studio ---------- #

EDIT = """
const editRow = stage.appendChild(make("div", "mc-llm-chat-edit"));
const editorHolder = editRow.appendChild(make("div", "mc-llm-chat-editor"));
const field = editorHolder.appendChild(make("textarea"));
field.value = "the words";
const chip = editRow.appendChild(make("div", "mc-llm-chat-edit-image"));
const opened = [];
window.mcMessageEditor = {open(options) { opened.push(options); return true; }};
"""


class TestTheEditPopUp:
    def test_it_is_handed_the_message_s_picture_and_the_typing_size(self):
        found = studio_run("""
            const options = opened[0];
            options.picture.load().then((address) => console.log(JSON.stringify({
                opened: opened.length, text: options.text, size: options.textSize,
                alt: options.picture.alt, address})));
        """, before=EDIT + """
            const shown = chip.appendChild(make("img"));
            shown.setAttribute("src", "/file=/chats/picture.png");
            store["mc-text-size:llm-studio:typing"] = "20";
        """)

        assert found["opened"] == 1 and found["text"] == "the words"
        assert found["size"] == 20
        assert found["alt"] == "This message’s picture"
        assert found["address"] == "/file=/chats/picture.png"

    def test_a_message_without_a_picture_has_none_in_the_pop_up(self):
        found = studio_run("""
            console.log(JSON.stringify({picture: opened[0].picture, size: opened[0].textSize}));
        """, before=EDIT + """
            chip.shown = false;
        """)

        assert found == {"picture": None, "size": 0}

    def test_a_picture_drawn_a_moment_after_the_row_is_waited_for(self):
        found = studio_run("""
            const waiting = opened[0].picture.load();
            const late = chip.appendChild(make("img"));
            late.setAttribute("src", "/file=/late.png");
            mutate();
            waiting.then((address) => console.log(JSON.stringify({address})));
        """, before=EDIT)

        assert found == {"address": "/file=/late.png"}

    def test_a_picture_never_drawn_is_given_up_on(self):
        found = studio_run("""
            const waiting = opened[0].picture.load();
            timers.filter(Boolean).forEach((fn) => fn());
            waiting.then(() => console.log(JSON.stringify({refused: false})),
                         () => console.log(JSON.stringify({refused: true})));
        """, before=EDIT)

        assert found == {"refused": True}
