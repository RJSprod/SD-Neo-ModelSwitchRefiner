"""The panel's Aa: the conversation's two text sizes, in view, executed under node.

2026-12-07: "i want updated UI for the fly out that matches the new
conversation view, and ability to resize conversation and input field".

The panel had the two sizes since 2026-12-06, in ⋯ → Text size -- a menu, which
has the conversation's place while it is up, so a slider moved there resized
words nobody could see until the menu closed. LLM Studio's Conversation has
them under an Aa in its header; the panel now has an Aa too, in the composer's
row of tools beside Start with (its header has no button's room to spare at
the panel's narrowest). A press draws the same sliders
(``javascript/mc_text_size.js``) in the conversation between its messages and
the send box, in its flow, so both are on screen and follow each slider as it
moves. Aa again, a press anywhere else, Escape, or the conversation going --
put away, a menu opened, the panel closed -- puts them away. The menu's Text
size stays.

The harness is ``tests/test_assistant_text_size_js.py``'s, with a DOM that
keeps parents, inserts before a node and knows what it contains, and a document
that keeps its listeners: what the sliders' box needs to be put in its place
and taken out of it.
"""

from __future__ import annotations

from test_assistant_js import run
from test_assistant_text_size_js import HARNESS

BUILT = """
const created = document.createElement;
function enrich(node) {
    node.parentNode = null;
    node.appendChild = (child) => {
        node.children.push(child);
        child.parentNode = node;
        return child;
    };
    node.insertBefore = (child, before) => {
        const at = node.children.indexOf(before);
        if (at < 0) node.children.push(child);
        else node.children.splice(at, 0, child);
        child.parentNode = node;
        return child;
    };
    node.removeChild = (child) => {
        node.children = node.children.filter((c) => c !== child);
        child.parentNode = null;
        return child;
    };
    node.contains = (other) => {
        for (let at = other; at; at = at.parentNode) if (at === node) return true;
        return false;
    };
    node.querySelector = (selector) => {
        const tag = String(selector).toUpperCase();
        const walk = (from) => {
            for (const child of from.children || []) {
                if (child.tagName === tag) return child;
                const found = walk(child);
                if (found) return found;
            }
            return null;
        };
        return walk(node);
    };
    return node;
}
document.createElement = (tag) => enrich(created(tag));
const heard = [];
document.addEventListener = (type, fn, capture) => heard.push({type, fn, capture});
document.removeEventListener = (type, fn, capture) => {
    const at = heard.findIndex((l) => l.type === type && l.fn === fn && l.capture === capture);
    if (at >= 0) heard.splice(at, 1);
};
const pressOn = (target) => heard.filter((l) => l.type === "pointerdown").slice()
    .forEach((l) => l.fn({target}));

const panel = Object.create(NS.Shell.prototype);
panel.settings = {label: "Forge Assistant", bubbleWidth: 80};
panel.state = {conversationExpanded: true, panelOpen: true};
panel.nodes = {root: made("div")};
panel.disposers = [];
panel.host = {registerMenu: () => () => undefined,
              getActiveWorkspace: () => "tab_txt2img", listWorkspaces: () => []};
panel.place = () => undefined;
panel.buildPanel();
panel.applyChat();
const nodes = panel.nodes;
const aa = nodes.textSize;
const box = () => nodes.body.children.find((c) => c.id === "forge-assistant-text-sizes") || null;
const ranges = () => {
    const shown = box();
    if (!shown) return {};
    const group = shown.children[0];
    const found = {};
    group.children.filter((c) => c.className === "mc-text-size-row").forEach((row) => {
        found[row.dataset.kind] = row.children.find((c) => c.className === "mc-text-size-range");
    });
    return found;
};
const said = () => ({open: !!box(), expanded: aa.getAttribute("aria-expanded"),
                     listening: heard.filter((l) => l.type === "pointerdown").length});
// A press on Aa, as its click does (`wire`, which the Chromium check in
// tests/test_assistant_layout.py presses for real).
const pressAa = () => panel.toggleTextSizes();
"""


def aa(body: str) -> dict:
    # The host's file too: the Escape order the panel asks is its.
    return run(HARNESS + BUILT + body, sources=("shell", "host"))


class TestTheButton:
    def test_aa_is_in_the_composer_s_row_beside_start_with(self):
        """In the row of the conversation's own tools, after Start with and
        before the quiet words about pictures: the header has no button's room
        to spare at the panel's narrowest (320 px, the ✕ shown), where one more
        put its buttons on two rows."""
        found = aa("""
            const row = nodes.toolbar.children;
            console.log(JSON.stringify({
                after: row[row.indexOf(aa) - 1] === nodes.start,
                before: row[row.indexOf(aa) + 1].className === "forge-assistant-seen-line",
                header: nodes.header.children.indexOf(aa),
                label: aa.getAttribute("aria-label"), glyph: aa.textContent,
                controls: aa.getAttribute("aria-controls"),
                expanded: aa.getAttribute("aria-expanded"), hidden: aa.hidden}));
        """)

        assert found == {"after": True, "before": True, "header": -1, "label": "Text size",
                         "glyph": "Aa", "controls": "forge-assistant-text-sizes",
                         "expanded": "false", "hidden": False}


class TestTheSliders:
    def test_a_press_draws_them_between_the_messages_and_the_send_box(self):
        found = aa("""
            pressAa();
            const shown = box();
            const order = nodes.body.children.map((c) => c === nodes.transcript ? "transcript"
                : c === nodes.composer ? "composer" : c === shown ? "sizes" : "other")
                .filter((name) => name !== "other");
            const group = shown.children[0];
            console.log(JSON.stringify(Object.assign(said(), {
                order,
                role: shown.getAttribute("role"), name: shown.getAttribute("aria-label"),
                kinds: group.children.filter((c) => c.className === "mc-text-size-row")
                    .map((r) => r.dataset.kind),
                focused: ranges().messages.focused === true})));
        """)

        assert found == {"open": True, "expanded": "true", "listening": 1,
                         "order": ["transcript", "sizes", "composer"], "role": "dialog",
                         "name": "Text size", "kinds": ["messages", "typing"],
                         "focused": True}

    def test_they_size_the_messages_and_the_box_as_they_move(self):
        """The panel's own sizes, kept for the panel: what the menu's Text size
        says, and what a panel built later starts at."""
        found = aa("""
            pressAa();
            const {messages, typing} = ranges();
            messages.value = "24";
            messages.handlers.input.forEach((fn) => fn({}));
            typing.value = "21";
            typing.handlers.input.forEach((fn) => fn({}));
            const drawn = nodes.root.style;
            console.log(JSON.stringify({
                messages: drawn.getPropertyValue("--forge-assistant-message-size"),
                typing: drawn.getPropertyValue("--forge-assistant-typing-size"),
                open: !!box(), kept: [window.mcTextSize.kept("panel", "messages"),
                                      window.mcTextSize.kept("panel", "typing"),
                                      window.mcTextSize.kept("llm-studio", "messages")]}));
        """)

        assert found == {"messages": "24px", "typing": "21px", "open": True,
                         "kept": [24, 21, 0]}

    def test_aa_again_puts_them_away_and_the_keyboard_back_on_aa(self):
        found = aa("""
            pressAa();
            aa.focused = false;
            pressAa();
            console.log(JSON.stringify(Object.assign(said(), {focused: aa.focused})));
        """)

        assert found == {"open": False, "expanded": "false", "listening": 0, "focused": True}

    def test_without_the_sizes_script_aa_draws_nothing(self):
        found = aa("""
            delete window.mcTextSize;
            const answer = panel.toggleTextSizes();
            console.log(JSON.stringify(Object.assign(said(), {answer})));
        """)

        assert found == {"open": False, "expanded": "false", "listening": 0, "answer": False}


class TestPutAway:
    def test_a_press_anywhere_else_and_not_on_them_or_on_aa(self):
        found = aa("""
            pressAa();
            pressOn(ranges().typing);
            const inside = said();
            pressOn(aa);
            const onAa = said();
            aa.focused = false;
            pressOn(nodes.transcript);
            console.log(JSON.stringify({inside, onAa, elsewhere: said(), focused: aa.focused}));
        """)

        assert found["inside"]["open"] is True
        assert found["onAa"]["open"] is True, "Aa's own press is Aa's, which puts them away"
        assert found["elsewhere"] == {"open": False, "expanded": "false", "listening": 0}
        assert found["focused"] is False, "a press elsewhere leaves the focus where it went"

    def test_escape_puts_them_away_before_anything_of_the_panel_s(self):
        """Tap Outside to Close on, there is no ✕ and Escape puts the panel
        away; with the sliders up the first Escape is theirs."""
        found = aa("""
            let closed = 0;
            panel.close = () => { closed += 1; };
            panel.state.tapToClose = true;
            panel.focus = {isActive: () => false};
            NS.hostInDialog = () => false;
            pressAa();
            aa.focused = false;
            const key = {key: "Escape", prevented: 0, stopped: 0,
                         preventDefault() { this.prevented += 1; },
                         stopPropagation() { this.stopped += 1; }};
            // An Escape that ends a word being composed (an IME, in the send
            // box) is the composition's.
            panel.documentKey(Object.assign({}, key, {isComposing: true}));
            const composing = said().open;
            // The keyboard on a slider, as the press left it.
            document.activeElement = ranges().typing;
            panel.documentKey(key);
            const first = Object.assign(said(), {focused: aa.focused, closed,
                                                 prevented: key.prevented, stopped: key.stopped});
            // The keyboard is on Aa now, in the panel: Escape there is the
            // panel's own, and with no ✕ it puts the panel away.
            document.activeElement = aa;
            panel.documentKey(Object.assign({}, key, {prevented: 0, stopped: 0}));
            console.log(JSON.stringify({composing, first, then: closed}));
        """)

        assert found["first"] == {"open": False, "expanded": "false", "listening": 0,
                                  "focused": True, "closed": 0, "prevented": 1, "stopped": 1}
        assert found["then"] == 1, "the next Escape is the panel's again"
        assert found["composing"] is True

    def test_escape_with_the_keyboard_carried_on_to_the_send_box_leaves_it_there(self):
        """Tab from the last slider goes on into the send box, which is the
        next thing in the conversation; an Escape typed there puts the sliders
        away and leaves the keyboard where the words are, not on Aa."""
        found = aa("""
            pressAa();
            aa.focused = false;
            nodes.input.focused = true;
            document.activeElement = nodes.input;
            const key = {key: "Escape", preventDefault() {}, stopPropagation() {}};
            panel.documentKey(key);
            console.log(JSON.stringify(Object.assign(said(), {aa: aa.focused,
                                                              input: nodes.input.focused})));
        """)

        assert found == {"open": False, "expanded": "false", "listening": 0, "aa": False,
                         "input": True}

    def test_the_conversation_put_away_takes_them_with_it(self):
        found = aa("""
            pressAa();
            panel.state.conversationExpanded = false;
            panel.applyChat();
            console.log(JSON.stringify(said()));
        """)

        assert found == {"open": False, "expanded": "false", "listening": 0}

    def test_a_menu_taking_the_conversation_s_place_takes_them_too(self):
        found = aa("""
            pressAa();
            panel.applyMenu(true);
            console.log(JSON.stringify(said()));
        """)

        assert found == {"open": False, "expanded": "false", "listening": 0}

    def test_a_menu_that_is_up_goes_when_aa_is_pressed(self):
        found = aa("""
            nodes.menu.hidden = false;
            nodes.menu.dataset.which = "utilities";
            panel.applyMenu(true);
            pressAa();
            console.log(JSON.stringify(Object.assign(said(), {menu: nodes.menu.hidden,
                                                              body: nodes.body.hidden})));
        """)

        assert found == {"open": True, "expanded": "true", "listening": 1, "menu": True,
                         "body": False}

    def test_the_panel_closed_and_the_panel_gone_take_them_too(self):
        found = aa("""
            nodes.launcher = nodes.launcher || made("button");
            panel._save = () => undefined;
            panel.placeNow = () => undefined;
            panel.stopMemory = () => undefined;
            pressAa();
            panel.showOpen(false);
            const closed = said();
            panel.showOpen(true);
            pressAa();
            const again = said().open;
            panel.dispose();
            console.log(JSON.stringify({closed, again, gone: heard.filter(
                (l) => l.type === "pointerdown").length}));
        """)

        assert found["closed"] == {"open": False, "expanded": "false", "listening": 0}
        assert found["again"] is True
        assert found["gone"] == 0, "nothing of theirs is left listening"
