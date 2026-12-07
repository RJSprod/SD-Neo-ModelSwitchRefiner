"""A Send pressed while its picture is still uploading, executed under node.

A Gradio 4.40 image chip holds nothing while its upload is in flight: the
picture is its value only once the upload has landed. A Send pressed in between
went without the picture, and the picture landed a moment later in the chip
that Send had just emptied, to go with the next message instead (reproduced on
real Gradio 4.40, on the tab's page with both bundles and on a plain page).
``javascript/llm_studio.js`` holds such a press on the window's capture phase,
before Gradio's own listeners, and makes it again once the picture is in. The
picture that went again with message after message (2026-12-07: "when i tap
the paper clip attachment icon, then i see that the previous image is
attached") was the server's clear, emptying the chip only once after a start:
``tests/test_llm_thread_pictures.py`` and ``tests/test_gradio_updates.py``.

The harness dispatches an event as a browser does: the window's capture
listeners first, then the target and its ancestors -- where Gradio's own
listeners sit, counted here as what Gradio heard -- then the document. A key
whose ``keydown`` was cancelled sends no ``keypress``, which is how Gradio
hears Enter. Enter sends from the send box, and since 2026-12-07 saves from the
edit row's box, which is one line tall as the send box is and the editor itself
("lets remove that edit pop up ... edits take place in the normal prompt input
field"): an Enter in either while its picture uploads is held as a press of the
button. Enter was a new line in both for the day before ("let's restore
pressing enter to send"), which ``tests/test_llm_studio_enter_js.py`` keeps
from coming back.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "javascript" / "llm_studio.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

HARNESS = r"""
const elements = {};
const observers = [];
const windowListeners = [];
const documentListeners = {};
const said = [];
const gradio = {send: 0, save: 0, enter: 0, heard: 0};
let clock = 0;
let timers = [];
let nextHandle = 1;

class ClassList {
    constructor() { this.names = new Set(); }
    add(name) { this.names.add(name); }
    remove(name) { this.names.delete(name); }
    contains(name) { return this.names.has(name); }
    toggle(name, on) { if (on === undefined ? !this.names.has(name) : on) this.names.add(name);
                       else this.names.delete(name); }
}

function matches(node, selector) {
    if (selector.startsWith("#")) return node.id === selector.slice(1);
    if (selector.startsWith(".")) return node.classList.contains(selector.slice(1));
    if (selector === 'input[type="file"]') {
        return node.tagName === "INPUT" && node.getAttribute("type") === "file";
    }
    if (/^[a-z]+$/.test(selector)) return node.tagName === selector.toUpperCase();
    return false;
}

function findAll(root, selector, into) {
    for (const child of root.children) {
        if (selector.split(",").some((one) => matches(child, one.trim()))) into.push(child);
        findAll(child, selector, into);
    }
    return into;
}

// What a MutationObserver on an ancestor would hear: delivered at once, which
// is no earlier than any timer the script could have set meanwhile.
function mutated(node) {
    observers.filter((o) => o.live && o.target.contains(node))
        .forEach((o) => o.callback([{target: node}]));
}

function make(tag, id) {
    const node = {
        tagName: (tag || "div").toUpperCase(), id: id || "", nodeType: 1, dataset: {},
        attrs: {}, children: [], parentElement: null, listeners: {}, disabled: false,
        textContent: "", title: "", type: "", value: "", shown: true, style: {},
        get className() { return Array.from(this.classList.names).join(" "); },
        set className(value) {
            this.classList.names = new Set(String(value).split(/\s+/).filter(Boolean));
        },
        setAttribute(name, value) { this.attrs[name] = String(value); },
        getAttribute(name) { return name in this.attrs ? this.attrs[name] : null; },
        hasAttribute(name) { return name in this.attrs; },
        removeAttribute(name) { delete this.attrs[name]; },
        appendChild(child) {
            child.parentElement = this; this.children.push(child); mutated(this); return child;
        },
        remove() {
            const parent = this.parentElement;
            if (!parent) return;
            parent.children = parent.children.filter((c) => c !== this);
            this.parentElement = null;
            mutated(parent);
        },
        addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
        removeEventListener() {},
        click() { dispatch(this, {type: "click"}); },
        focus() {},
        getClientRects() { return this.shown ? [1] : []; },
        getBoundingClientRect() { return {top: 0, left: 0, width: 0, height: 0, bottom: 0, right: 0}; },
        querySelector(selector) { return findAll(this, selector, [])[0] || null; },
        querySelectorAll(selector) { return findAll(this, selector, []); },
        contains(other) {
            for (let at = other; at; at = at.parentElement) if (at === this) return true;
            return false;
        },
        closest(selector) {
            for (let at = this; at; at = at.parentElement) if (matches(at, selector)) return at;
            return null;
        },
    };
    node.classList = new ClassList();
    if (id) elements[id] = node;
    return node;
}

function dispatch(target, init) {
    const event = Object.assign({
        target, defaultPrevented: false, stopped: false, immediate: false, isTrusted: true,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() { this.stopped = true; },
        stopImmediatePropagation() { this.stopped = true; this.immediate = true; },
    }, init);
    for (const entry of windowListeners.filter((l) => l.type === event.type && l.capture)) {
        entry.fn(event);
        if (event.immediate) return event;
    }
    if (event.stopped) return event;
    for (let at = target; at; at = at.parentElement) {
        for (const fn of at.listeners[event.type] || []) {
            fn(event);
            if (event.immediate) return event;
        }
        if (event.stopped) return event;
    }
    for (const fn of documentListeners[event.type] || []) fn(event);
    return event;
}

// A key as a browser sends it: a cancelled keydown sends no keypress, unless
// `anyway` -- a browser that sends it all the same.
function key(target, init, anyway) {
    const down = dispatch(target, Object.assign({type: "keydown"}, init));
    if (down.defaultPrevented && !anyway) return {down, press: null};
    return {down, press: dispatch(target, Object.assign({type: "keypress"}, init))};
}

const page = make("div", "page");
globalThis.document = {
    documentElement: {scrollTop: 0, clientWidth: 1280, clientHeight: 900, style: {},
                      getAttribute: () => null, setAttribute() {}, removeAttribute() {}},
    body: page,
    querySelector: (selector) => selector.startsWith("#") ? (elements[selector.slice(1)] || null)
                                                          : page.querySelector(selector),
    querySelectorAll: (selector) => page.querySelectorAll(selector),
    getElementById: (id) => elements[id] || null,
    createElement: (tag) => make(tag),
    addEventListener: (type, fn) => (documentListeners[type] ||= []).push(fn),
    removeEventListener() {},
    readyState: "complete",
    visibilityState: "visible",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.innerWidth = 1280;
globalThis.scrollY = 0;
globalThis.addEventListener = (type, fn, options) => windowListeners.push(
    {type, fn, capture: options === true || !!(options && options.capture)});
globalThis.removeEventListener = () => {};
globalThis.getComputedStyle = () => ({visibility: "visible", getPropertyValue: () => ""});
globalThis.setTimeout = (fn, ms) => {
    const handle = nextHandle++;
    timers.push({at: clock + (ms || 0), fn, handle});
    return handle;
};
globalThis.clearTimeout = (handle) => { timers = timers.filter((t) => t.handle !== handle); };
globalThis.setInterval = () => 0;
globalThis.clearInterval = () => {};
globalThis.requestAnimationFrame = () => 0;
globalThis.MutationObserver = function (callback) {
    const entry = {callback, target: null, live: false};
    this.observe = (target) => { entry.target = target; entry.live = true; observers.push(entry); };
    this.disconnect = () => { entry.live = false; };
    this.takeRecords = () => [];
};
globalThis.ResizeObserver = function () { this.observe = () => {}; this.disconnect = () => {}; };
globalThis.gradioApp = () => globalThis.document;
globalThis.mcShown = {say: (text, kind, where) => said.push({text, kind, where}), caught() {}};
const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

function advance(ms) {
    const until = clock + ms;
    for (;;) {
        const due = timers.filter((t) => t.at <= until).sort((a, b) => a.at - b.at)[0];
        if (!due) break;
        timers = timers.filter((t) => t !== due);
        clock = due.at;
        due.fn();
    }
    clock = until;
}

// The status line as Python draws it.
const status = page.appendChild(make("div", "mc-llm-chat-status"));
const notice = status.appendChild(make("div"));
notice.className = "mc-llm-notice";
notice.textContent = "Ready.";

// A row as Gradio draws it: the box, Send with Gradio's own listener on it,
// and the picture's chip with its file input.
function row(names, rows, counter) {
    const holder = page.appendChild(make("div", names.box));
    const box = holder.appendChild(make("textarea"));
    box.setAttribute("rows", String(rows));
    // Gradio 4.40's Textbox (`handle_keypress`): Enter without Shift submits
    // from a box one line tall, Shift+Enter from a taller one, cancelling the
    // key; `heard` counts every Enter that reaches it.
    box.addEventListener("keypress", (event) => {
        if (event.key !== "Enter") return;
        gradio.heard += 1;
        const tall = box.getAttribute("rows") !== "1";
        if (event.shiftKey ? tall : !tall) {
            event.preventDefault();
            gradio.enter += 1;
        }
    });
    const sendHolder = page.appendChild(make("div", names.send));
    const button = sendHolder.appendChild(make("button"));
    button.addEventListener("click", () => { gradio[counter] += 1; });
    const chip = page.appendChild(make("div", names.chip));
    const container = chip.appendChild(make("div"));
    const input = container.appendChild(make("input"));
    input.setAttribute("type", "file");
    return {holder, box, button, chip, container, input, progress: null, picture: null};
}

const composer = row({box: "mc-llm-chat-message", send: "mc-llm-chat-send",
                      chip: "mc-llm-chat-image"}, 1, "send");
const editor = row({box: "mc-llm-chat-editor", send: "mc-llm-chat-edit-save",
                    chip: "mc-llm-chat-edit-image"}, 1, "save");

// Gradio's upload, in its two halves: the progress drawn while the file is on
// its way, then the picture -- or none, for an upload that failed.
function startUpload(at) {
    const progress = make("div");
    progress.className = "wrap";
    const spinner = make("span");
    spinner.className = "uploading";
    progress.appendChild(spinner);
    at.container.appendChild(progress);
    at.progress = progress;
}
function endUpload(at, withPicture) {
    at.progress.remove();
    at.progress = null;
    if (withPicture) {
        at.picture = make("img");
        at.container.appendChild(at.picture);
    }
}
const waiting = (at) => ({waiting: at.button.getAttribute("data-mc-waiting"),
                          busy: at.button.getAttribute("aria-busy")});

SOURCE
loaded.forEach((fn) => fn());
SCENARIO
"""


def page(scenario: str):
    harness = (HARNESS.replace("SOURCE", SCRIPT.read_text())
               .replace("SCENARIO", scenario))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestASendPressedWhileItsPictureUploads:
    def test_waits_for_the_picture_and_is_made_once_it_is_in(self):
        found = page("""
            startUpload(composer);
            const press = dispatch(composer.button, {type: "click"});
            const early = Object.assign({heard: gradio.send, prevented: press.defaultPrevented},
                                        waiting(composer));
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({early, heard: gradio.send, after: waiting(composer),
                                        said}));
        """)

        assert found == {"early": {"heard": 0, "prevented": True, "waiting": "upload",
                                   "busy": "true"},
                         "heard": 1, "after": {"waiting": None, "busy": None}, "said": []}

    def test_a_second_press_while_it_waits_adds_nothing(self):
        found = page("""
            startUpload(composer);
            composer.button.click();
            composer.button.click();
            key(composer.box, {key: "Enter"});
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({send: gradio.send, enter: gradio.enter}));
        """)

        assert found == {"send": 1, "enter": 0}

    def test_once_the_picture_is_in_nothing_of_the_wait_is_left(self):
        """No observer on the chip and no deadline after the press is made --
        however often it was pressed meanwhile."""
        found = page("""
            startUpload(composer);
            composer.button.click();
            composer.button.click();
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({
                watching: observers.filter((o) => o.live && o.target === composer.chip).length,
                deadlines: timers.filter((t) => t.at - clock > 60000).length,
                send: gradio.send}));
        """)

        assert found == {"watching": 0, "deadlines": 0, "send": 1}

    def test_a_press_between_the_progress_going_and_the_picture_showing_waits_too(self):
        """Gradio takes the progress away a frame before it draws the picture:
        a press in that frame waits for it with the first, and is not a
        second send."""
        found = page("""
            startUpload(composer);
            composer.button.click();
            composer.progress.remove();
            advance(20);
            composer.button.click();
            const early = gradio.send;
            composer.picture = composer.container.appendChild(make("img"));
            advance(200);
            console.log(JSON.stringify({early, send: gradio.send}));
        """)

        assert found == {"early": 0, "send": 1}

    def test_a_picture_chosen_again_while_the_last_one_settles_is_waited_for(self):
        """An upload that starts again before the last is looked at is waited
        for: the press is not let go as an upload with no picture."""
        found = page("""
            startUpload(composer);
            composer.button.click();
            endUpload(composer, false);
            advance(30);
            startUpload(composer);
            advance(200);
            const early = {send: gradio.send, said: said.length,
                           waiting: waiting(composer).waiting};
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({early, send: gradio.send, said: said.length}));
        """)

        assert found == {"early": {"send": 0, "said": 0, "waiting": "upload"},
                         "send": 1, "said": 0}

    def test_a_press_on_something_inside_send_is_its_press(self):
        found = page("""
            const icon = composer.button.appendChild(make("svg"));
            startUpload(composer);
            dispatch(icon, {type: "click"});
            const early = Object.assign({send: gradio.send}, waiting(composer));
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({early, send: gradio.send}));
        """)

        assert found == {"early": {"send": 0, "waiting": "upload", "busy": "true"}, "send": 1}

    def test_a_picture_drawn_a_moment_after_its_progress_goes_is_in(self):
        """Gradio takes the progress away a frame or so before it draws the
        picture; the press is not let go as an upload with no picture."""
        found = page("""
            startUpload(composer);
            composer.button.click();
            composer.progress.remove();
            advance(30);
            composer.picture = composer.container.appendChild(make("img"));
            advance(200);
            console.log(JSON.stringify({send: gradio.send, said}));
        """)

        assert found == {"send": 1, "said": []}

    def test_an_upload_that_ends_with_no_picture_sends_nothing_and_says_so(self):
        found = page("""
            startUpload(composer);
            composer.button.click();
            endUpload(composer, false);
            advance(200);
            console.log(JSON.stringify({send: gradio.send, line: notice.textContent,
                                        style: notice.className, said, after: waiting(composer)}))
        """)

        text = ("The picture did not upload, so nothing was sent. Attach it again, "
                "or send the words alone.")
        assert found == {"send": 0, "line": text, "style": "mc-llm-notice mc-llm-notice-warn",
                         "said": [{"text": text, "kind": "warn", "where": "LLM Studio"}],
                         "after": {"waiting": None, "busy": None}}

    def test_one_still_uploading_at_the_deadline_lets_go_and_says_so(self):
        """Two minutes: the press is let go, nothing is sent, and the picture
        that lands later is not sent by it either."""
        found = page("""
            startUpload(composer);
            composer.button.click();
            advance(119000);
            const before = waiting(composer).waiting;
            advance(1000);
            const at = {send: gradio.send, said: said.map((s) => s.text), after: waiting(composer),
                        watching: observers.filter((o) => o.live && o.target === composer.chip).length};
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify(Object.assign(at, {before, later: gradio.send})));
        """)

        assert found == {"before": "upload", "send": 0,
                         "said": ["The picture is still uploading, so nothing was sent. "
                                  "Press Send again once it shows."],
                         "after": {"waiting": None, "busy": None}, "watching": 0, "later": 0}

    def test_after_the_deadline_a_press_waits_again(self):
        found = page("""
            startUpload(composer);
            composer.button.click();
            advance(120000);
            composer.button.click();
            const again = waiting(composer).waiting;
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({again, send: gradio.send}));
        """)

        assert found == {"again": "upload", "send": 1}

    def test_a_send_that_cannot_be_pressed_when_the_picture_is_in_says_so(self):
        """Send greyed meanwhile -- a reply on its way -- is not pressed behind
        the person's back once it is back; the line says to press it."""
        found = page("""
            startUpload(composer);
            composer.button.click();
            composer.button.disabled = true;
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({send: gradio.send, line: notice.textContent}));
        """)

        assert found == {"send": 0, "line": "The picture is in. Press Send to send it."}


class TestAPressThatDoesNotWait:
    def test_with_no_picture_on_its_way_it_goes_at_once(self):
        found = page("""
            const press = dispatch(composer.button, {type: "click"});
            console.log(JSON.stringify(Object.assign(
                {send: gradio.send, prevented: press.defaultPrevented}, waiting(composer))));
        """)

        assert found == {"send": 1, "prevented": False, "waiting": None, "busy": None}

    def test_with_its_picture_already_in_it_goes_at_once(self):
        found = page("""
            startUpload(composer);
            endUpload(composer, true);
            composer.button.click();
            console.log(JSON.stringify({send: gradio.send}));
        """)

        assert found == {"send": 1}

    def test_a_send_does_not_wait_for_the_edit_row_s_picture(self):
        found = page("""
            startUpload(editor);
            composer.button.click();
            console.log(JSON.stringify(Object.assign({send: gradio.send}, waiting(composer))));
        """)

        assert found == {"send": 1, "waiting": None, "busy": None}


class TestTheEditRowsSave:
    def test_waits_for_its_own_picture(self):
        found = page("""
            startUpload(editor);
            editor.button.click();
            const early = Object.assign({save: gradio.save}, waiting(editor));
            endUpload(editor, true);
            advance(200);
            console.log(JSON.stringify({early, save: gradio.save, send: gradio.send}));
        """)

        assert found == {"early": {"save": 0, "waiting": "upload", "busy": "true"},
                         "save": 1, "send": 0}

    def test_a_save_pressed_from_the_script_is_held_as_a_press(self):
        """Ctrl/Cmd+Enter in the box presses Save from the script, and the
        message editor's Done did until 2026-12-07: a click like any other."""
        found = page("""
            startUpload(editor);
            elements["mc-llm-chat-edit-save"].querySelector("button").click();
            const early = gradio.save;
            endUpload(editor, true);
            advance(200);
            console.log(JSON.stringify({early, save: gradio.save}));
        """)

        assert found == {"early": 0, "save": 1}

    def test_enter_in_its_box_waits_for_its_picture(self):
        """One line tall since 2026-12-07, as the send box is: Enter there is
        Save, and a Save the picture is not in for yet. Gradio never hears the
        Enter; the Save is pressed once the picture is in."""
        found = page("""
            startUpload(editor);
            const enter = key(editor.box, {key: "Enter"});
            const early = Object.assign({save: gradio.save, heard: gradio.heard,
                                         prevented: enter.down.defaultPrevented},
                                        waiting(editor));
            endUpload(editor, true);
            advance(200);
            console.log(JSON.stringify({early, save: gradio.save, heard: gradio.heard,
                                        send: gradio.send}));
        """)

        assert found == {"early": {"save": 0, "heard": 0, "prevented": True,
                                   "waiting": "upload", "busy": "true"},
                         "save": 1, "heard": 0, "send": 0}

    def test_enter_and_ctrl_enter_together_save_once(self):
        found = page("""
            startUpload(editor);
            key(editor.box, {key: "Enter"});
            key(editor.box, {key: "Enter", ctrlKey: true});
            endUpload(editor, true);
            advance(200);
            console.log(JSON.stringify({save: gradio.save}));
        """)

        assert found == {"save": 1}

    def test_shift_enter_in_its_box_is_a_new_line(self):
        found = page("""
            startUpload(editor);
            const enter = key(editor.box, {key: "Enter", shiftKey: true});
            console.log(JSON.stringify({prevented: [enter.down.defaultPrevented,
                                                    enter.press.defaultPrevented],
                                        waiting: waiting(editor).waiting}));
        """)

        assert found == {"prevented": [False, False], "waiting": None}

    def test_enter_with_nothing_on_its_way_is_gradio_s_save(self):
        found = page("""
            key(editor.box, {key: "Enter"});
            console.log(JSON.stringify({enter: gradio.enter, save: gradio.save,
                                        waiting: waiting(editor).waiting}));
        """)

        assert found == {"enter": 1, "save": 0, "waiting": None}


class TestKeysInTheComposer:
    def test_enter_waits_for_the_picture(self):
        found = page("""
            startUpload(composer);
            const enter = key(composer.box, {key: "Enter"});
            const early = Object.assign({enter: gradio.enter, prevented: enter.down.defaultPrevented},
                                        waiting(composer));
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({early, enter: gradio.enter, send: gradio.send}));
        """)

        assert found == {"early": {"enter": 0, "prevented": True, "waiting": "upload",
                                   "busy": "true"},
                         "enter": 0, "send": 1}

    def test_a_keypress_sent_after_a_cancelled_keydown_is_taken_too(self):
        found = page("""
            startUpload(composer);
            key(composer.box, {key: "Enter"}, true);
            const early = gradio.enter;
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({early, send: gradio.send, enter: gradio.enter}));
        """)

        assert found == {"early": 0, "send": 1, "enter": 0}

    def test_ctrl_enter_waits_for_the_picture(self):
        found = page("""
            startUpload(composer);
            const enter = key(composer.box, {key: "Enter", ctrlKey: true});
            const early = Object.assign({send: gradio.send, enter: gradio.enter},
                                        waiting(composer));
            endUpload(composer, true);
            advance(200);
            console.log(JSON.stringify({early, send: gradio.send, enter: gradio.enter}));
        """)

        assert found == {"early": {"send": 0, "enter": 0, "waiting": "upload", "busy": "true"},
                         "send": 1, "enter": 0}

    def test_enter_in_a_box_drawn_taller_is_a_new_line(self):
        """Gradio's rule, kept: Enter sends only from a box one line tall."""
        found = page("""
            composer.box.setAttribute("rows", "3");
            startUpload(composer);
            const enter = key(composer.box, {key: "Enter"});
            console.log(JSON.stringify({prevented: enter.down.defaultPrevented,
                                        waiting: waiting(composer).waiting}));
        """)

        assert found == {"prevented": False, "waiting": None}

    def test_shift_enter_is_a_new_line_and_left_alone(self):
        found = page("""
            startUpload(composer);
            const enter = key(composer.box, {key: "Enter", shiftKey: true});
            console.log(JSON.stringify({prevented: enter.down.defaultPrevented,
                                        waiting: waiting(composer).waiting}));
        """)

        assert found == {"prevented": False, "waiting": None}

    def test_enter_with_nothing_on_its_way_is_gradio_s(self):
        found = page("""
            key(composer.box, {key: "Enter"});
            console.log(JSON.stringify({enter: gradio.enter, waiting: waiting(composer).waiting}));
        """)

        assert found == {"enter": 1, "waiting": None}

    def test_a_key_while_the_person_writes_in_another_script_is_left_alone(self):
        """Enter that ends an input method's composition is the method's."""
        found = page("""
            startUpload(composer);
            const enter = key(composer.box, {key: "Enter", isComposing: true});
            console.log(JSON.stringify({prevented: enter.down.defaultPrevented,
                                        waiting: waiting(composer).waiting}));
        """)

        assert found == {"prevented": False, "waiting": None}


class TestWiring:
    def test_wiring_again_adds_no_listener(self):
        found = page("""
            const before = windowListeners.length;
            loaded.forEach((fn) => fn());
            loaded.forEach((fn) => fn());
            console.log(JSON.stringify({added: windowListeners.length - before}));
        """)

        assert found == {"added": 0}

    def test_it_listens_on_the_window_s_capture_phase(self):
        """Before Gradio's own listeners on the button and the box, and
        before anything a theme put between."""
        found = page("""
            const kinds = windowListeners.filter((l) => l.capture).map((l) => l.type);
            console.log(JSON.stringify(["click", "keydown", "keypress"]
                .map((type) => kinds.includes(type))));
        """)

        assert found == [True, True, True]
