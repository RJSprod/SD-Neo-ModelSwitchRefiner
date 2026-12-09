"""The Forge Assistant's browser code, executed rather than read.

Four things in those files are worth running, and all four are things that
cannot be found by reading:

    *the anchor arithmetic*, because a panel that docks to the wrong place on a
    phone with its keyboard up is off-screen rather than merely misplaced, and
    the mistake that does it -- gap before inset, or the layout viewport instead
    of the visual one -- looks correct on a desktop;

    *the nearest-anchor choice*, because a tie between two anchors has to be
    broken the same way every time or the preview flickers under the finger;

    *the Markdown renderer*, which takes text a language model wrote and turns
    it into HTML this page inserts -- the one place in the whole feature where
    a mistake is a cross-site scripting hole rather than a layout bug;

    *the Escape precedence*, because Escape means six different things on this
    page and the wrong order stops a reply somebody was reading instead of
    closing the menu in front of them.

These run under node, which is not a Forge dependency, so they skip without it.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import tempfile

import pytest

JAVASCRIPT = pathlib.Path(__file__).resolve().parent.parent / "javascript"
SHELL = JAVASCRIPT / "forge_assistant.js"
LOOK = JAVASCRIPT / "forge_assistant_look.js"
HOST = JAVASCRIPT / "forge_assistant_host.js"
STORE = JAVASCRIPT / "forge_assistant_store.js"
SYSTEM = JAVASCRIPT / "forge_assistant_system.js"
EDITOR = JAVASCRIPT / "mc_message_editor.js"
LAYOUT = JAVASCRIPT / "forge_assistant_layout.js"
# The renderer of a message's words, its own file since the formatting round:
# the shell reaches it when it draws, as `NS.renderMarkdown`.
MARKDOWN = JAVASCRIPT / "forge_assistant_markdown.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


HARNESS = r"""
// A document with enough of a DOM for the modules to load. Nothing here has
// opinions; the tests that need opinions set them in the scenario.

const listeners = {};
const elements = {};

function element(id, tag) {
    const node = {
        id,
        tagName: tag || "DIV",
        dataset: {},
        handlers: {},
        style: {values: {},
                setProperty(name, value) { node.style.values[name] = value; },
                removeProperty(name) { delete node.style.values[name]; },
                getPropertyValue(name) { return node.style.values[name] || ""; }},
        hidden: false,
        children: [],
        className: "",
        textContent: "",
        innerHTML: "",
        value: "",
        offsetWidth: 0,
        offsetHeight: 0,
        classList: {names: new Set(),
                    add(...names) { names.forEach((n) => node.classList.names.add(n)); },
                    remove(...names) { names.forEach((n) => node.classList.names.delete(n)); },
                    toggle(name, on) {
                        if (on) node.classList.add(name);
                        else node.classList.remove(name);
                    },
                    contains(name) { return node.classList.names.has(name); }},
        setAttribute(name, value) { node[name] = value; },
        getAttribute(name) { return node[name] === undefined ? null : node[name]; },
        removeAttribute(name) { delete node[name]; },
        hasAttribute(name) { return node[name] !== undefined; },
        appendChild(child) { node.children.push(child); return child; },
        removeChild(child) { node.children = node.children.filter((c) => c !== child); },
        querySelector() { return null; },
        querySelectorAll() { return []; },
        addEventListener(type, fn) {
            (listeners[id + ":" + type] ||= []).push(fn);
            (node.handlers[type] ||= []).push(fn);
        },
        removeEventListener() {},
        focus() { node.focused = true; },
        click() { node.clicks = (node.clicks || 0) + 1; },
        contains() { return false; },
        getBoundingClientRect() { return {top: 0, left: 0, width: node.offsetWidth,
                                          height: node.offsetHeight}; },
    };
    elements[id] = node;
    return node;
}

globalThis.document = {
    body: element("body"),
    documentElement: {clientWidth: 1280, clientHeight: 800},
    readyState: "complete",
    hidden: false,
    activeElement: null,
    createElement: (tag) => element("made-" + Math.random().toString(16).slice(2),
                                   tag.toUpperCase()),
    // The accordion heading is a glyph plus a text node, so the panel cannot
    // be built at all without this.
    createTextNode: (text) => ({nodeType: 3, textContent: String(text)}),
    getElementById: (id) => elements[id] || null,
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener() {},
    removeEventListener() {},
    contains() { return false; },
};

globalThis.window = globalThis;
globalThis.location = {pathname: "/", origin: "https://forge.example"};
const INSET_VALUES = __INSETS__;
globalThis.getComputedStyle = () => ({
    getPropertyValue: (name) => (INSET_VALUES[name] === undefined
        ? "0px" : INSET_VALUES[name] + "px"),
});
globalThis.visualViewport = __VIEWPORT__;
globalThis.requestAnimationFrame = (fn) => { fn(); return 1; };
globalThis.setTimeout = (fn) => { return 1; };
globalThis.clearTimeout = () => {};
globalThis.setInterval = () => 1;
globalThis.clearInterval = () => {};
globalThis.fetch = () => Promise.reject(new Error("no network in this harness"));
globalThis.sessionStorage = {
    store: {},
    getItem(key) { return this.store[key] === undefined ? null : this.store[key]; },
    setItem(key, value) { this.store[key] = String(value); },
};
// node 22 makes `crypto` a getter, so it is defined rather than assigned.
Object.defineProperty(globalThis, "crypto", {
    configurable: true,
    value: {getRandomValues(array) {
        for (let i = 0; i < array.length; i += 1) {
            array[i] = Math.floor(Math.random() * 256);
        }
        return array;
    }},
});
globalThis.MutationObserver = function () {
    return {observe() {}, disconnect() {}};
};
globalThis.ResizeObserver = function () {
    return {observe() {}, disconnect() {}};
};
globalThis.TextDecoder = function () { return {decode: (value) => String(value || "")}; };
globalThis.URL = {createObjectURL: () => "blob:x", revokeObjectURL: () => {}};
globalThis.console = console;

// The mount hook Forge supplies, collecting rather than running: a scenario
// that wants the panel built calls `loaded.forEach((fn) => fn())` itself, and
// one that only wants a pure function does not pay for a DOM it is not
// asserting anything about.
const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);

__SOURCE__

const NS = globalThis.forgeAssistant;

__SCENARIO__
"""


def run(scenario: str, viewport=None, insets=None, sources=("shell",)) -> dict:
    """One scenario, in a real JavaScript engine, against the real files.

    Written to a file rather than passed with ``node -e``: a single argument is
    capped at 128 KiB on Linux and the harness plus the sources is past that.
    """
    order = {"shell": SHELL, "host": HOST, "store": STORE, "look": LOOK, "system": SYSTEM,
             "editor": EDITOR, "layout": LAYOUT, "markdown": MARKDOWN}
    body = "\n".join(order[name].read_text(encoding="utf-8") for name in sources)
    # The scalars first and the sources last, deliberately. The sources contain
    # the word VIEWPORT (in ``NARROW_VIEWPORT``), so substituting them first
    # would rewrite a constant inside the file under test -- which fails as a
    # syntax error a long way from the line that caused it.
    harness = (HARNESS
               .replace("__VIEWPORT__", json.dumps(viewport if viewport is not None
                                                   else {"offsetLeft": 0, "offsetTop": 0,
                                                         "width": 1280, "height": 800}))
               .replace("__INSETS__", json.dumps(insets or {}))
               .replace("__SOURCE__", body)
               .replace("__SCENARIO__", scenario))
    with tempfile.TemporaryDirectory() as room:
        entry = pathlib.Path(room) / "scenario.mjs"
        entry.write_text(harness, encoding="utf-8")
        result = subprocess.run(["node", str(entry)], capture_output=True, text=True,
                                timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


BOX = "{width: 360, height: 480}"


class TestTheAnchorArithmetic:
    def test_all_six_anchors_land_inside_the_viewport(self):
        found = run(f"""
            const view = NS.viewport();
            const out = {{}};
            NS.ANCHORS.forEach((anchor) => {{
                const at = NS.anchorPoint(anchor, {BOX}, view, null);
                out[anchor] = at;
            }});
            console.log(JSON.stringify(out));
        """)

        for anchor, at in found.items():
            assert at["left"] >= 0, anchor
            assert at["top"] >= 0, anchor
            assert at["left"] + at["width"] <= 1280, anchor
            assert at["top"] + at["height"] <= 800, anchor

    def test_the_six_are_where_their_names_say(self):
        found = run(f"""
            const view = NS.viewport();
            const out = {{}};
            NS.ANCHORS.forEach((anchor) => {{
                out[anchor] = NS.anchorPoint(anchor, {BOX}, view, null);
            }});
            console.log(JSON.stringify(out));
        """)

        assert found["top-left"]["left"] == 24
        assert found["top-left"]["top"] == 24
        assert found["top-right"]["left"] == 1280 - 24 - 360
        assert found["bottom-left"]["top"] == 800 - 24 - 480
        assert found["top-center"]["left"] == (1280 - 360) / 2
        assert found["bottom-center"]["left"] == found["top-center"]["left"]
        assert found["bottom-right"]["top"] == found["bottom-left"]["top"]

    def test_a_narrow_viewport_uses_the_smaller_gap(self):
        found = run(f"""
            console.log(JSON.stringify(NS.anchorPoint("top-left", {BOX}, NS.viewport(), null)));
        """, viewport={"offsetLeft": 0, "offsetTop": 0, "width": 390, "height": 720})

        assert found["left"] == 16

    def test_the_safe_area_is_added_once_and_then_the_gap(self):
        """The mistake that puts a panel on an iPhone's home indicator is
        adding the gap first and the inset afterwards -- or adding neither."""
        found = run(f"""
            const view = NS.viewport();
            const inset = {{top: 47, right: 0, bottom: 34, left: 0}};
            console.log(JSON.stringify({{
                top: NS.anchorPoint("top-left", {BOX}, view, inset),
                bottom: NS.anchorPoint("bottom-left", {BOX}, view, inset),
            }}));
        """)

        assert found["top"]["top"] == 47 + 24
        assert found["bottom"]["top"] == 800 - 34 - 24 - found["bottom"]["height"]

    def test_the_visual_viewport_is_what_is_measured(self):
        """A phone with its keyboard up has a visual viewport shorter than the
        layout one. A panel positioned against the layout viewport ends up
        under the keyboard."""
        found = run(f"""
            console.log(JSON.stringify(NS.anchorPoint("bottom-left", {BOX}, NS.viewport(),
                                                      null)));
        """, viewport={"offsetLeft": 0, "offsetTop": 0, "width": 390, "height": 360})

        assert found["top"] + found["height"] <= 360

    def test_a_panel_taller_than_the_screen_is_clamped_rather_than_pushed_off(self):
        found = run("""
            console.log(JSON.stringify(NS.anchorPoint("bottom-right",
                {width: 360, height: 2000}, NS.viewport(), null)));
        """, viewport={"offsetLeft": 0, "offsetTop": 0, "width": 390, "height": 600})

        assert found["top"] >= 0
        assert found["top"] + found["height"] <= 600

    def test_an_offset_visual_viewport_is_respected(self):
        """Pinch-zoom moves the visual viewport's origin; a fixed element is
        positioned in that space, not at the document's origin."""
        found = run(f"""
            console.log(JSON.stringify(NS.anchorPoint("top-left", {BOX}, NS.viewport(),
                                                      null)));
        """, viewport={"offsetLeft": 120, "offsetTop": 60, "width": 800, "height": 500})

        assert found["left"] == 120 + 24
        assert found["top"] == 60 + 24

    def test_an_anchor_it_has_never_heard_of_falls_back_rather_than_breaking(self):
        found = run(f"""
            const view = NS.viewport();
            console.log(JSON.stringify({{
                unknown: NS.anchorPoint("middle-of-nowhere", {BOX}, view, null),
                bottomRight: NS.anchorPoint("bottom-right", {BOX}, view, null),
            }}));
        """)

        assert found["unknown"] == found["bottomRight"]


class TestNearestAnchor:
    def test_a_drag_to_a_corner_snaps_to_that_corner(self):
        found = run(f"""
            const view = NS.viewport();
            const out = {{}};
            out.topLeft = NS.nearestAnchor({{x: 40, y: 40}}, {BOX}, view, null, null);
            out.bottomRight = NS.nearestAnchor({{x: 1240, y: 760}}, {BOX}, view, null, null);
            out.topCenter = NS.nearestAnchor({{x: 640, y: 30}}, {BOX}, view, null, null);
            console.log(JSON.stringify(out));
        """)

        assert found["topLeft"] == "top-left"
        assert found["bottomRight"] == "bottom-right"
        assert found["topCenter"] == "top-center"

    def test_an_exact_tie_keeps_the_candidate_it_already_had(self):
        """Otherwise a drag held exactly between two anchors flickers between
        them under the finger."""
        found = run(f"""
            const view = NS.viewport();
            // The centre of the viewport is equidistant from the two centre
            // anchors' snapped rectangles.
            const centre = {{x: 640, y: 400}};
            console.log(JSON.stringify({{
                fromTop: NS.nearestAnchor(centre, {BOX}, view, null, "top-center"),
                fromBottom: NS.nearestAnchor(centre, {BOX}, view, null, "bottom-center"),
            }}));
        """)

        assert found["fromTop"] == "top-center"
        assert found["fromBottom"] == "bottom-center"

    def test_it_always_answers_with_one_of_the_six(self):
        found = run(f"""
            const view = NS.viewport();
            const seen = [];
            for (let x = -500; x < 2000; x += 137) {{
                for (let y = -500; y < 1500; y += 149) {{
                    seen.push(NS.nearestAnchor({{x, y}}, {BOX}, view, null, null));
                }}
            }}
            console.log(JSON.stringify({{seen: Array.from(new Set(seen))}}));
        """)

        assert set(found["seen"]) <= {"top-left", "top-center", "top-right",
                                      "bottom-left", "bottom-center", "bottom-right"}


def render(scenario: str) -> dict:
    """A scenario with the renderer loaded beside the shell, as Forge loads them."""
    return run(scenario, sources=("shell", "markdown"))


class TestTheMarkdownRenderer:
    """Text a language model wrote, turned into HTML this page inserts.

    The one place in the feature where a mistake is a cross-site scripting hole
    rather than a layout bug, so the tests are mostly about what does *not*
    come out.
    """

    def test_html_in_a_reply_is_shown_rather_than_run(self):
        found = render("""
            console.log(JSON.stringify({
                out: NS.renderMarkdown("<script>alert(1)</script>"),
            }));
        """)

        assert "<script>" not in found["out"]
        assert "&lt;script&gt;" in found["out"]

    def test_an_image_tag_cannot_be_smuggled_in(self):
        found = render("""
            console.log(JSON.stringify({
                out: NS.renderMarkdown("<img src=x onerror=alert(1)>"),
            }));
        """)

        assert "<img" not in found["out"]
        assert "onerror" not in found["out"] or "&lt;img" in found["out"]

    @pytest.mark.parametrize("scheme", ["javascript:alert(1)", "data:text/html,<x>",
                                        "vbscript:x", "JaVaScRiPt:alert(1)",
                                        " javascript:alert(1)"])
    def test_a_link_with_an_unsafe_scheme_loses_its_href(self, scheme):
        found = render("""
            console.log(JSON.stringify({
                out: NS.renderMarkdown("[click me](" + %s + ")"),
                url: NS.safeUrl(%s),
            }));
        """ % (json.dumps(scheme), json.dumps(scheme)))

        assert found["url"] == ""
        assert "href" not in found["out"]
        assert "click me" in found["out"]

    @pytest.mark.parametrize("url", ["https://example.com/x",
                                     "http://example.com",
                                     "mailto:someone@example.com",
                                     "/model-chain/conversation/v2/attachment/abc"])
    def test_a_safe_link_survives(self, url):
        found = render("""
            console.log(JSON.stringify({out: NS.renderMarkdown("[go](" + %s + ")")}));
        """ % json.dumps(url))

        assert 'href="' in found["out"]
        assert 'rel="noopener noreferrer"' in found["out"], (
            "a link in a reply must not be able to reach back into this page")
        assert 'target="_blank"' in found["out"]

    def test_a_protocol_relative_url_is_not_treated_as_a_path(self):
        found = render("""
            console.log(JSON.stringify({url: NS.safeUrl("//evil.example/x")}));
        """)

        assert found["url"] == ""

    def test_a_fenced_block_is_not_formatted_inside(self):
        found = render("""
            console.log(JSON.stringify({
                out: NS.renderMarkdown("```\\nnot **bold** here\\n```"),
            }));
        """)

        assert "<strong>" not in found["out"]
        assert "<pre" in found["out"]

    def test_ordinary_formatting_still_works(self):
        found = render("""
            console.log(JSON.stringify({
                bold: NS.renderMarkdown("**loud**"),
                italic: NS.renderMarkdown("a *quiet* word"),
                code: NS.renderMarkdown("call `now()`"),
                paragraphs: NS.renderMarkdown("one\\n\\ntwo"),
                breaks: NS.renderMarkdown("one\\ntwo"),
            }));
        """)

        assert "<strong>loud</strong>" in found["bold"]
        assert "<em>quiet</em>" in found["italic"]
        assert "<code>now()</code>" in found["code"]
        assert found["paragraphs"].count("<p>") == 2
        assert "<br>" in found["breaks"]

    def test_an_ampersand_is_escaped_once(self):
        found = render("""
            console.log(JSON.stringify({out: NS.renderMarkdown("Tom & Jerry")}));
        """)

        assert "Tom &amp; Jerry" in found["out"]
        assert "&amp;amp;" not in found["out"]

    def test_nothing_at_all_renders_to_nothing_dangerous(self):
        found = render("""
            console.log(JSON.stringify({
                empty: NS.renderMarkdown(""),
                nothing: NS.renderMarkdown(null),
                undefinedValue: NS.renderMarkdown(undefined),
            }));
        """)

        assert "undefined" not in found["undefinedValue"]
        assert "null" not in found["nothing"]


class TestEscapePrecedence:
    """One key event, at most one action, in a fixed order.

    Escape means six things on this page. The wrong precedence is how Escape
    stops a reply somebody was reading instead of closing the menu in front of
    them, and it cannot be produced reliably by hand -- six of these cases need
    a dialog, an IME and a running job at once.
    """

    def order(self, context):
        return run("""
            console.log(JSON.stringify({
                action: NS.escapeOrder({}, %s),
            }));
        """ % json.dumps(context), sources=("host",))["action"]

    def test_an_ime_composition_is_never_ours(self):
        assert self.order({"composing": True, "assistantMenuOpen": True,
                           "focusActive": True}) == ""

    def test_a_native_dialog_wins(self):
        assert self.order({"nativeDialog": True, "assistantMenuOpen": True}) == ""

    def test_a_host_dialog_wins_unless_the_assistant_has_focus(self):
        assert self.order({"hostDialogOpen": True, "assistantMenuOpen": True,
                           "insideAssistant": False}) == ""
        assert self.order({"hostDialogOpen": True, "assistantMenuOpen": True,
                           "insideAssistant": True}) == "close-menu"

    def test_the_menu_closes_before_focus_exits(self):
        assert self.order({"assistantMenuOpen": True, "focusActive": True}) \
            == "close-menu"

    def test_focus_exits_when_nothing_else_wants_it(self):
        assert self.order({"focusActive": True}) == "exit-focus"

    def test_otherwise_the_host_keeps_its_escape(self):
        """Interrupt is the host's. An assistant that swallowed Escape would
        stop being able to stop an image generation."""
        assert self.order({}) == ""
        assert self.order({"insideAssistant": True}) == ""


class TestTheSubmitShortcut:
    def submits(self, event, context):
        return run("""
            console.log(JSON.stringify({
                submits: NS.submitShortcut(%s, %s),
            }));
        """ % (json.dumps(event), json.dumps(context)), sources=("host",))["submits"]

    def test_ctrl_enter_in_a_composer_submits(self):
        assert self.submits({"key": "Enter", "ctrlKey": True},
                            {"focusedComposer": True}) is True

    def test_cmd_enter_in_a_composer_submits(self):
        assert self.submits({"key": "Enter", "metaKey": True},
                            {"focusedComposer": True}) is True

    def test_ctrl_enter_outside_a_composer_does_nothing(self):
        """G08: never the image workspaces' Generate, which is what a
        document-wide binding would eventually reach."""
        assert self.submits({"key": "Enter", "ctrlKey": True},
                            {"focusedComposer": False}) is False

    def test_a_plain_enter_is_not_this_shortcut(self):
        assert self.submits({"key": "Enter"}, {"focusedComposer": True}) is False

    def test_an_ime_composition_never_submits(self):
        assert self.submits({"key": "Enter", "ctrlKey": True},
                            {"focusedComposer": True, "composing": True}) is False


class TestTheStylesheetCanHideThings:
    """One missing rule, three bugs.

    `hidden` is how every piece of this panel is shown and hidden, and the
    browser implements it in its *user-agent* stylesheet. Any author
    declaration of `display` beats a user-agent one outright, whatever the
    specificity -- so `.forge-assistant-panel { display: flex }` made the
    panel, the menu and the conversation body unhideable.

    From the outside that was: ✕ did nothing, the workspace menu stayed open
    after a workspace was chosen, and the collapsed launcher sat beside a panel
    that was supposed to be closed. None of it is visible in the JavaScript,
    which is why it is asserted against the stylesheet.
    """

    def stylesheet(self):
        return (pathlib.Path(__file__).resolve().parent.parent
                / "style.css").read_text(encoding="utf-8")

    def test_the_root_carries_a_hidden_rule(self):
        css = self.stylesheet()

        assert "#forge-assistant-root [hidden]" in css
        block = css.split("#forge-assistant-root [hidden]", 1)[1].split("}", 1)[0]
        assert "display: none" in block
        assert "!important" in block, (
            "a plain declaration ties with the display rules below it and loses "
            "on source order")

    def test_the_root_is_contained_and_sized_as_the_viewport_it_covers(self):
        """What changes inside the panel is laid out within the root and
        never reaches the page's layout (Chromium: about a third less layout for a
        streaming reply; Gecko reflows a contained box of a written size on
        its own). Nowhere in Forge's own columns: containment makes a box a
        stacking context and the containing block of its fixed descendants,
        which paints a column's dropdown list under the next column (seen
        in Chromium, `document.elementFromPoint` on a probe) and moves
        Forge's popups."""
        css = self.stylesheet()
        root = only(css, "#forge-assistant-root")

        assert "contain: strict" in root
        assert "inset: 0" in root and "width: 100%" in root and "height: 100%" in root, (
            "the same box, said as a size as well, for Gecko's reflow root")
        for rule in re.finditer(r"([^{}]+)\{([^{}]*)\}", re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)):
            selector, body = rule.group(1), rule.group(2)
            if "contain:" in body and "forge-assistant-root" not in selector:
                raise AssertionError("containment outside the assistant's root: " + selector.strip())

    def test_every_part_that_is_hidden_from_script_is_inside_that_root(self):
        """The rule is scoped to the assistant's root, so anything the script
        hides has to be a descendant of it or the rule does not reach it."""
        shell = SHELL.read_text(encoding="utf-8")
        hidden = set(re.findall(r"nodes\.(\w+)\.hidden", shell))

        assert hidden, "nothing is hidden from script any more; this test is stale"
        assert hidden <= {"panel", "launcher", "menu", "body", "chip", "jump", "stop",
                          "send", "unread", "suppressed", "selector", "transcript",
                          "composer", "status", "filePicker", "launcherIcon",
                          "launcherLabel", "input", "ghost", "workspaces",
                          "picker", "editBar", "dock", "wangp", "promptNote",
                          "context", "retry"}, hidden


class TestOpeningAndClosing:
    def build(self, scenario):
        return run("""
            const shell = new NS.Shell(NEW_STORE, NEW_HOST, NEW_FOCUS);
            shell.mount();
            %s
        """ % scenario, sources=("shell",))

    def test_exactly_one_of_the_launcher_and_the_panel_is_ever_drawn(self):
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            shell.state = {panelOpen: false, conversationExpanded: true};
            shell.nodes = {
                panel: {hidden: false},
                launcher: {hidden: false, setAttribute(n, v) { this[n] = v; },
                           focus() { this.focused = true; }},
            };
            shell._save = () => {};
            shell.placeNow = () => {};
            shell.closeMenu = () => { shell.menuClosed = true; };
            const seen = [];
            shell.showOpen(true);
            seen.push([shell.nodes.panel.hidden, shell.nodes.launcher.hidden]);
            shell.showOpen(false);
            seen.push([shell.nodes.panel.hidden, shell.nodes.launcher.hidden]);
            console.log(JSON.stringify({seen, expanded: shell.nodes.launcher["aria-expanded"],
                                        menuClosed: !!shell.menuClosed}));
        """, sources=("shell",))

        assert found["seen"] == [[False, True], [True, False]]
        assert found["expanded"] == "false"

    def test_closing_the_panel_also_closes_its_menu(self):
        """A menu left open on a panel that is not drawn is a menu that comes
        back with it."""
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            shell.state = {panelOpen: true};
            shell.nodes = {panel: {hidden: false},
                           launcher: {hidden: true, setAttribute() {}, focus() {}}};
            shell._save = () => {};
            shell.placeNow = () => {};
            shell.closeMenu = () => { shell.menuClosed = true; };
            shell.close();
            console.log(JSON.stringify({menuClosed: !!shell.menuClosed,
                                        open: shell.state.panelOpen}));
        """, sources=("shell",))

        assert found["menuClosed"] is True
        assert found["open"] is False

    def test_the_header_carries_no_pin(self):
        """It was a preference nobody asked for, in the corner everybody aims
        at."""
        shell = SHELL.read_text(encoding="utf-8")

        # The header's pin was `state.pinned`, written by a `nodes.pin` button.
        # A *thread* pinned in LLM Studio (2026-11-06) is another thing: a
        # favourite the Threads menu marks, never a preference of the panel's.
        assert "state.pinned" not in shell
        assert "nodes.pin" not in shell
        assert "thread.pinned" in shell


class TestTheUtilityMenu:
    def test_it_offers_exactly_the_two_actions(self):
        """It used to walk the header and offer whatever it found, which on a
        real installation is "Apply settings", "Reload UI" and a column of
        controls whose only visible text is the word JSON."""
        found = run("""
            const host = NS.host();
            console.log(JSON.stringify({
                items: host.listUtilities().map((u) => [u.label, u.kind, u.scope]),
            }));
        """, sources=("host",))

        assert found["items"] == [["Unload All Models", "unload", "all"],
                                  ["Unload LLM", "unload", "llm"]]

    def test_it_never_reads_the_host_s_header(self):
        host = HOST.read_text(encoding="utf-8")
        utilities = host.split("Host.prototype.listUtilities = function", 1)[1] \
            .split("Host.prototype", 1)[0]

        assert "querySelector" not in utilities
        assert "quicksettings" not in utilities
        assert "settings_submit" not in utilities


PICKER = """
// A shell with just enough around it to press a menu item: the picker calls
// into the host, into focus mode and into the status line, and a test that
// stubbed only the host would pass or fail on whichever of the three it
// happened to reach first.
function picker(host, focus) {
    const shell = Object.create(NS.Shell.prototype);
    shell.state = {panelOpen: true, focusEnabled: false, focusWorkspaceId: null};
    shell.closed = 0;
    shell.said = [];
    shell.closeMenu = () => { shell.closed += 1; };
    shell.say = (text, tone) => shell.said.push({text, tone});
    shell._save = () => {};
    shell.place = () => {};
    // Focus is marked on the panel now that there is no Focus button.
    shell.nodes = {panel: {dataset: {}}};
    // The ⋯ menu's conversation entries ask which conversation is on screen.
    shell.store = {snapshot: () => ({selection: {character: "Ada", thread: "t1"}})};
    shell.host = Object.assign({
        getActiveWorkspace: () => "tab_txt2img",
        listWorkspaces: () => [{id: "tab_img2img", label: "Img2Img", available: true}],
        activateWorkspace: () => Promise.resolve("tab_img2img"),
    }, host || {});
    shell.focus = Object.assign({
        calls: [],
        on: "",
        isActive() { return !!this.on; },
        activeWorkspace() { return this.on; },
        exit() { this.calls.push("exit:" + this.on); this.on = ""; return true; },
        enter(id) {
            this.calls.push("enter:" + id);
            this.on = id;
            return {ok: true, reason: "", note: ""};
        },
    }, focus || {});
    return shell;
}
"""


class TestTheWorkspacePicker:
    def test_the_menu_closes_on_the_press_not_on_the_confirmation(self):
        """Held open until the host confirmed, it stayed open for ever whenever
        the confirmation did not arrive -- and it did not, because the watchdog
        rejects after four seconds on any page whose tab bar this adapter reads
        differently from the way it expected to."""
        found = run(PICKER + """
            const shell = picker({activateWorkspace: () => new Promise(() => {})});
            shell.workspaceItems()[0].handlers.click.forEach((fn) => fn());
            console.log(JSON.stringify({closed: shell.closed}));
        """, sources=("shell",))

        assert found["closed"] == 1


class TestTheStore:
    def test_the_base_path_follows_a_reverse_proxy(self):
        found = run("""
            console.log(JSON.stringify({route: NS.route("/snapshot")}));
        """, sources=("store",))

        assert found["route"].endswith("/model-chain/conversation/v2/snapshot")

    def test_a_conversation_key_cannot_be_confused_by_a_name(self):
        """Two threads whose character and id happen to concatenate the same
        way must not share a draft."""
        found = run("""
            console.log(JSON.stringify({
                same: NS.conversationKey("a", "bc") === NS.conversationKey("ab", "c"),
            }));
        """, sources=("store",))

        assert found["same"] is False

    def test_an_event_from_another_epoch_is_refused(self):
        """Never applied: nothing from another process means anything to this
        page. What the page does about it changed -- it used to stop with
        "Reload the page to carry on", and now it starts the session over
        (see test_assistant_recovery_js) -- so that is what is observed."""
        found = run("""
            const store = new NS.Store();
            let started = 0;
            store.start = () => { started += 1; return Promise.resolve(); };
            store.serverEpoch = "this-process";
            const applied = store.apply({protocol_version: 2, server_epoch: "another",
                                         stream_cursor: 1, kind: "conversation_changed"});
            console.log(JSON.stringify({applied, error: store.error, started,
                                        epoch: store.serverEpoch,
                                        connected: store.connected}));
        """, sources=("store",))

        assert found["applied"] is False
        assert found["connected"] is False
        assert found["epoch"] == "", "the old process's epoch is let go of"
        assert found["started"] == 1
        assert "Reload" not in found["error"]

    def test_a_duplicate_or_older_cursor_cannot_regress_the_view(self):
        """T03. Reordered, duplicated and old events are the ordinary weather
        of a reconnect."""
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.cursor = 5;
            const older = store.apply({protocol_version: 2, server_epoch: "e",
                                       stream_cursor: 4, kind: "conversation_changed"});
            const same = store.apply({protocol_version: 2, server_epoch: "e",
                                      stream_cursor: 5, kind: "conversation_changed"});
            console.log(JSON.stringify({older, same, cursor: store.cursor}));
        """, sources=("store",))

        assert found["older"] is False
        assert found["same"] is False
        assert found["cursor"] == 5

    def test_a_reply_patch_with_an_obsolete_sequence_is_dropped(self):
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.apply({protocol_version: 2, server_epoch: "e", stream_cursor: 1,
                         kind: "reply_patch", operation_id: "op", operation_seq: 5,
                         conversation: {character: "Ada", thread_id: "t"},
                         payload: {text: "later"}});
            store.apply({protocol_version: 2, server_epoch: "e", stream_cursor: 2,
                         kind: "reply_patch", operation_id: "op", operation_seq: 2,
                         conversation: {character: "Ada", thread_id: "t"},
                         payload: {text: "earlier"}});
            console.log(JSON.stringify({text: store.operations.get("op").text}));
        """, sources=("store",))

        assert found["text"] == "later"

    def test_an_event_for_another_thread_never_touches_this_one(self):
        """I07. A badge, and nothing else."""
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.selection = {character: "Ada", thread: "mine", epoch: "x"};
            store.drafts.set(NS.conversationKey("Ada", "mine"),
                             {text: "half a message", draftVersion: 1,
                              pendingTranscripts: [], attachment: null, editBuffer: null});
            store.apply({protocol_version: 2, server_epoch: "e", stream_cursor: 1,
                         kind: "reply_patch", operation_id: "op", operation_seq: 1,
                         conversation: {character: "Ada", thread_id: "theirs"},
                         payload: {text: "somebody else's reply"}});
            const view = store.snapshot();
            console.log(JSON.stringify({draft: view.draft.text,
                                        operation: view.operation}));
        """, sources=("store",))

        assert found["draft"] == "half a message"
        assert found["operation"] is None

    def test_a_draft_is_never_evicted_by_the_cache(self):
        """A cache may forget a conversation. It may not forget what somebody
        typed into one."""
        found = run("""
            const store = new NS.Store();
            store.drafts.set(NS.conversationKey("Ada", "t0"), {text: "kept"});
            for (let index = 0; index < 30; index += 1) {
                store.remember(NS.conversationKey("Ada", "t" + index), {messages: []});
            }
            console.log(JSON.stringify({
                kept: store.snapshots.has(NS.conversationKey("Ada", "t0")),
                text: store.drafts.get(NS.conversationKey("Ada", "t0")).text,
            }));
        """, sources=("store",))

        assert found["kept"] is True
        assert found["text"] == "kept"

    def test_storage_that_throws_leaves_the_store_working(self):
        found = run("""
            globalThis.sessionStorage = {
                getItem() { throw new Error("blocked"); },
                setItem() { throw new Error("blocked"); },
            };
            const store = new NS.Store();
            store.setDraftText("still typed");
            store.flushDrafts();
            console.log(JSON.stringify({
                text: store.draft().text,
                available: store.storageAvailable,
            }));
        """, sources=("store",))

        assert found["text"] == "still typed"
        assert found["available"] is False

    def test_a_send_latches_one_operation_id(self):
        """9.3. A duplicate click, a duplicate Enter and a retry after a lost
        response are all the same request -- minting a second id is exactly how
        one message becomes two."""
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.selection = {character: "Ada", thread: "t", epoch: "x"};
            store.setDraftText("hello");
            const seen = [];
            store.send = (envelope) => {
                seen.push(envelope.operation_id);
                return new Promise(() => {});   // never settles: still in flight
            };
            store.submit();
            store.submit();
            store.submit();
            console.log(JSON.stringify({seen}));
        """, sources=("store",))

        assert len(found["seen"]) == 1

    def test_a_retry_reuses_the_very_same_envelope(self):
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.selection = {character: "Ada", thread: "t", epoch: "x"};
            store.setDraftText("hello");
            const seen = [];
            store.send = (envelope) => {
                seen.push(envelope.operation_id);
                return Promise.resolve({ok: false, lost: true, envelope});
            };
            store.submit().then(() => store.retryPending()).then(() => {
                console.log(JSON.stringify({seen, same: seen[0] === seen[1]}));
            });
        """, sources=("store",))

        assert found["same"] is True

    def test_newer_typing_is_not_cleared_by_an_older_acknowledgement(self):
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.selection = {character: "Ada", thread: "t", epoch: "x"};
            store.setDraftText("first");
            store.refresh = () => Promise.resolve(null);
            let settle = null;
            store.send = () => new Promise((resolve) => { settle = resolve; });
            const sending = store.submit();
            store.setDraftText("typed while it was in flight");
            settle({ok: true, operation_id: "op", phase: "completed",
                    resulting_conversation: {character: "Ada", thread_id: "t"}});
            sending.then(() => {
                console.log(JSON.stringify({text: store.draft().text}));
            });
        """, sources=("store",))

        assert found["text"] == "typed while it was in flight"


class TestWhichConversationIsOnScreen:
    """Reported in use: the panel came up on "Reconnecting… Your draft is safe."
    with an empty transcript and never drew anything.

    Nothing was broken in the transport. The panel simply never learned *which*
    conversation to show: nothing called `select()`, so the selection stayed
    empty, `refresh()` returned early because there was nothing to ask about,
    and the transcript was never going to be given anything to draw. The fix is
    two halves -- a seed at startup, and following the tab afterwards -- and
    both halves are here.
    """

    def test_the_bootstrap_seeds_which_conversation_to_show(self):
        found = run("""
            globalThis.fetch = (url) => Promise.resolve({
                ok: true,
                json: () => Promise.resolve(String(url).indexOf("/bootstrap") >= 0
                    ? {server_epoch: "e", page_id: "p", characters: ["Ada"],
                       selection: {character: "Ada", thread_id: "t-42"}}
                    : {}),
            });
            const store = new NS.Store();
            store.connect = () => Promise.resolve();
            store.start().then(() => {
                console.log(JSON.stringify({
                    character: store.selection.character,
                    thread: store.selection.thread,
                    characters: store.characters,
                }));
            });
        """, sources=("store",))

        assert found["character"] == "Ada"
        assert found["thread"] == "t-42"
        assert found["characters"] == ["Ada"]

    def test_a_page_that_already_chose_keeps_its_choice(self):
        """A seed, not a source of truth. The preference it comes from is
        installation-wide, so a second window that has deliberately been put on
        another thread must not be dragged back to the first one."""
        found = run("""
            globalThis.fetch = () => Promise.resolve({
                ok: true,
                json: () => Promise.resolve({server_epoch: "e",
                    selection: {character: "Ada", thread_id: "t-42"}}),
            });
            const store = new NS.Store();
            store.selection = {character: "Bob", thread: "t-9", epoch: "x"};
            store.connect = () => Promise.resolve();
            store.start().then(() => {
                console.log(JSON.stringify({character: store.selection.character,
                                            thread: store.selection.thread}));
            });
        """, sources=("store",))

        assert found["character"] == "Bob"
        assert found["thread"] == "t-9"

    def test_the_panel_follows_the_tab_to_another_conversation(self):
        """Being a second window onto the same work is the whole point. A panel
        that stayed on the thread it was seeded with would show a different
        conversation from the one behind it, with nothing on screen to say so.
        """
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.selection = {character: "Ada", thread: "t-1", epoch: "x"};
            const asked = [];
            store.refresh = () => { asked.push(store.selection.thread);
                                    return Promise.resolve(null); };
            store.apply({protocol_version: 2, server_epoch: "e", stream_cursor: 1,
                         kind: "character_changed",
                         payload: {character: "Bob", thread_id: "t-2"}});
            console.log(JSON.stringify({character: store.selection.character,
                                        thread: store.selection.thread, asked}));
        """, sources=("store",))

        assert found["character"] == "Bob"
        assert found["thread"] == "t-2"
        assert found["asked"] == ["t-2"], "the new conversation has to be fetched"

    def test_following_the_tab_onto_the_thread_already_shown_changes_nothing(self):
        """The tab re-announces its selection on every rebuild. Re-selecting
        would mint a new epoch, clear the unread badge and re-fetch, all for a
        conversation already on screen."""
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.selection = {character: "Ada", thread: "t-1", epoch: "keep-me"};
            let asked = 0;
            store.refresh = () => { asked += 1; return Promise.resolve(null); };
            store.follow({character: "Ada", thread_id: "t-1"});
            console.log(JSON.stringify({epoch: store.selection.epoch, asked}));
        """, sources=("store",))

        assert found["epoch"] == "keep-me"
        assert found["asked"] == 0

    def test_an_announcement_with_no_thread_is_not_a_selection(self):
        """Choosing a character before opening one of its threads announces an
        empty thread id. Following that would clear a conversation somebody was
        reading."""
        found = run("""
            const store = new NS.Store();
            store.serverEpoch = "e";
            store.selection = {character: "Ada", thread: "t-1", epoch: "x"};
            store.follow({character: "Bob", thread_id: ""});
            console.log(JSON.stringify({character: store.selection.character,
                                        thread: store.selection.thread}));
        """, sources=("store",))

        assert found["character"] == "Ada"
        assert found["thread"] == "t-1"

    def test_a_feed_that_never_opened_is_connecting_rather_than_reconnecting(self):
        """"Reconnecting" is only true the second time. It was the first thing
        on screen when the panel came up with nothing in it -- a sentence
        pointing at the wrong problem."""
        found = run("""
            const said = [];
            const shell = Object.create(NS.Shell.prototype);
            shell.say = (text, tone) => said.push({text, tone});
            shell.renderStatus({ready: true, connected: false, everConnected: false,
                                selection: {thread: ""}, characters: []});
            shell.renderStatus({ready: true, connected: false, everConnected: true,
                                selection: {thread: "t"}, characters: ["Ada"]});
            console.log(JSON.stringify({said}));
        """)

        assert found["said"][0]["text"] == "Connecting…"
        assert found["said"][0]["tone"] == "info"
        assert "Reconnecting" in found["said"][1]["text"]

    def test_connected_with_nothing_chosen_says_so(self):
        """An empty transcript under the word "Ready" reads like a conversation
        that lost its messages rather than one that was never picked."""
        found = run("""
            const said = [];
            const shell = Object.create(NS.Shell.prototype);
            shell.say = (text) => said.push(text);
            shell.renderStatus({ready: true, connected: true, everConnected: true,
                                selection: {thread: ""}, characters: ["Ada"]});
            shell.renderStatus({ready: true, connected: true, everConnected: true,
                                selection: {thread: ""}, characters: []});
            shell.renderStatus({ready: true, connected: true, everConnected: true,
                                selection: {thread: "t"}, characters: ["Ada"]});
            console.log(JSON.stringify({said}));
        """)

        assert found["said"][0] == "Pick a conversation to begin."
        assert found["said"][1] == "No conversations yet. Start one in LLM Studio."
        assert found["said"][2] == "Ready."


TRANSCRIPT = """
// A transcript that can be scrolled and measured. The scroll arithmetic is the
// whole of what these tests are about, so a stub that merely stored the number
// it was handed would agree with any implementation -- including one that
// scrolls past the end.
function fakeTranscript(rows) {
    const node = {
        children: [],
        clientHeight: 100,
        rowHeight: 40,
        get scrollHeight() { return node.children.length * node.rowHeight; },
        set innerHTML(value) { if (!value) node.children.length = 0; },
        get innerHTML() { return ""; },
        appendChild(child) { node.children.push(child); return child; },
        querySelector() { return node.children.length ? node.children[0] : null; },
    };
    let top = 0;
    Object.defineProperty(node, "scrollTop", {
        get() { return top; },
        set(value) {
            top = Math.max(0, Math.min(value, node.scrollHeight - node.clientHeight));
        },
    });
    return node;
}

function bottom(node) {
    return Math.max(0, node.scrollHeight - node.clientHeight);
}

function shellWith(transcript) {
    const shell = Object.create(NS.Shell.prototype);
    shell.state = {};
    shell.nodes = {transcript, jump: {hidden: true, textContent: ""}};
    shell.settings = {bubbleWidth: 80};
    shell.following = true;
    shell.shownEpoch = "";
    shell.lastRendered = "";
    shell.settled = false;
    shell.settling = false;
    shell.bubble = (row) => ({
        dataset: {index: String(row.index)},
        getBoundingClientRect: () => ({top: -transcript.scrollTop}),
    });
    shell.updateBubble = () => undefined;
    return shell;
}

function conversationOf(count, epoch) {
    const messages = [];
    for (let index = 0; index < count; index += 1) {
        messages.push({index, role: index % 2 ? "assistant" : "user",
                       text: "m" + index, active: 0, versions: ["m" + index]});
    }
    return {conversation: {messages}, selection: {epoch: epoch || "e1"},
            unread: 0, operation: null};
}
"""


class TestLeavingTheEnd:
    """Reported in use: while a reply streamed, the transcript could not be
    scrolled away from the end -- every chunk put the reader back. The first
    pixels of a wheel notch are inside the slack, and a render in that instant
    read "at the bottom". Leaving is a gesture now, read before the scroll it
    starts, and the position only ever re-follows on a scroll that moved down.

    Then the rule as asked for (docs/22 §3.32): docked at the end, undocked by
    any move away from it however small, docked again only at the very end.
    """

    def test_one_notch_of_the_wheel_upward_holds_the_end_and_its_scroll_leaves(self):
        """The wheel is the reader's hand, heard before the scroll it starts: a
        chunk landing between the two is not followed out from under it, and
        the scroll, when it comes, is what undocks (2026-12-06: "always shows
        the last reply unless I explicitly scroll")."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.settled = true;
            const left = shell.wheelTranscript({deltaY: -3, deltaMode: 1});   // Firefox: lines
            const turned = {following: shell.following, jump: shell.nodes.jump.hidden,
                            top: transcript.scrollTop, end: bottom(transcript)};
            shell.renderTranscript(conversationOf(21));                      // a chunk meanwhile
            const landed = {top: transcript.scrollTop, end: bottom(transcript)};
            transcript.scrollTop -= 48;                                       // the wheel's scroll
            shell.scrolledTranscript();
            console.log(JSON.stringify({left, turned, landed, following: shell.following,
                                        jump: shell.nodes.jump.hidden}));
        """)

        assert found["left"] is False
        assert found["turned"]["following"] is True and found["turned"]["jump"] is True
        assert found["turned"]["top"] == found["turned"]["end"]
        assert found["landed"]["top"] < found["landed"]["end"], "held, not followed"
        assert found["following"] is False
        assert found["jump"] is False, "the way back is offered as soon as it scrolled"

    def test_no_wheel_leaves_by_itself_and_a_scroll_upward_however_small_does(self):
        """The rule as asked for: "if i scroll away from the bottom even just a
        little bit, i become undocked". A brush of a trackpad that scrolls is a
        little bit; one that scrolls nothing is not a scroll."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            const down = shell.wheelTranscript({deltaY: 100, deltaMode: 0});
            const afterDown = shell.following;
            const brush = shell.wheelTranscript({deltaY: -2, deltaMode: 0});
            const afterBrush = shell.following;
            transcript.scrollTop -= 3;
            shell.scrolledTranscript();
            console.log(JSON.stringify({down, afterDown, brush, afterBrush, following: shell.following}));
        """)

        assert found["down"] is False and found["afterDown"] is True
        assert found["brush"] is False and found["afterBrush"] is True
        assert found["following"] is False

    def test_a_wheel_downward_at_the_end_docks_again_without_a_scroll(self):
        """At the very end nothing can scroll, so no scroll event comes: the
        wheel pushing down there is the reader arriving."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 200; shell.scrolledTranscript();
            const away = shell.wheelTranscript({deltaY: 100, deltaMode: 0});
            const awayFollowing = shell.following;
            transcript.scrollTop = bottom(transcript);
            shell.lastScrollTop = transcript.scrollTop;   // the event already read
            const there = shell.wheelTranscript({deltaY: 100, deltaMode: 0});
            console.log(JSON.stringify({away, awayFollowing, there, following: shell.following}));
        """)

        assert found["away"] is False and found["awayFollowing"] is False
        assert found["there"] is True and found["following"] is True

    def test_nothing_above_to_go_to_is_not_leaving(self):
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            transcript.scrollTop = 0; shell.lastScrollTop = 0;
            const left = shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            console.log(JSON.stringify({left, following: shell.following}));
        """)

        assert found["left"] is False and found["following"] is True

    def test_the_first_pixels_of_leaving_do_not_put_the_reader_back(self):
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 5;                     // upward, inside the slack
            shell.scrolledTranscript();
            const inside = shell.following;
            shell.renderTranscript(conversationOf(21));    // a chunk arrives meanwhile
            const afterRender = {following: shell.following, top: transcript.scrollTop,
                                 end: bottom(transcript)};
            transcript.scrollTop = bottom(transcript);     // back down to the end
            shell.scrolledTranscript();
            console.log(JSON.stringify({inside, afterRender, back: shell.following,
                                        jump: shell.nodes.jump.hidden}));
        """)

        assert found["inside"] is False
        assert found["afterRender"]["following"] is False
        assert found["afterRender"]["top"] < found["afterRender"]["end"], "the reader was not moved"
        assert found["back"] is True and found["jump"] is True

    def test_a_render_that_keeps_the_place_is_not_the_reader_coming_down(self):
        """The exact case: one notch up is inside the slack, the chunk's render
        keeps the reader's place, and the scroll event that move fires must not
        read as them scrolling down to the end."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 48;
            shell.scrolledTranscript();
            // The last few pixels of the reader's move, not yet reported:
            // scroll events are coalesced, and a render can land between the
            // move and its event.
            transcript.scrollTop += 3;
            shell.renderTranscript(conversationOf(21));
            shell.scrolledTranscript();                    // the event the render's own move fires
            console.log(JSON.stringify({following: shell.following, top: transcript.scrollTop,
                                        end: bottom(transcript)}));
        """)

        assert found["following"] is False
        assert found["top"] < found["end"]

    def test_a_finger_down_the_glass_and_a_key_that_reads_back_hold_and_their_scroll_leaves(self):
        """A finger trembles in a tap; the old rule took four pixels of it down
        the glass for leaving."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.touchTranscript({touches: [{clientY: 300}]}, true);
            const small = shell.touchTranscript({touches: [{clientY: 302}]}, false);
            const drag = shell.touchTranscript({touches: [{clientY: 306}]}, false);
            const afterTouch = shell.following;
            const key = shell.bubbleKey({key: "ArrowUp"});
            const afterKey = shell.following;
            transcript.scrollTop -= 40;                   // the scroll they make
            shell.scrolledTranscript();
            console.log(JSON.stringify({small, drag, afterTouch, key, afterKey,
                                        held: shell.transcriptHeld(), following: shell.following}));
        """)

        assert found["small"] is False and found["drag"] is False and found["afterTouch"] is True
        assert found["key"] is False, "the key is left to the browser, which scrolls"
        assert found["afterKey"] is True and found["held"] is True
        assert found["following"] is False

    def test_only_reaching_the_very_end_docks_again(self):
        """Coming most of the way down is still reading; the end is the end.
        And from the end, any scroll up the reader makes -- a scrollbar nudge
        -- leaves."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop = 0; shell.scrolledTranscript();
            const far = shell.following;
            transcript.scrollTop = bottom(transcript) - 60; shell.scrolledTranscript();
            const near = shell.following;
            transcript.scrollTop = bottom(transcript); shell.scrolledTranscript();
            const end = shell.following;
            shell.pressTranscript({pointerType: "mouse"});                // on the scroll bar
            transcript.scrollTop -= 30; shell.scrolledTranscript();   // a scrollbar nudge
            shell.releaseTranscript();
            console.log(JSON.stringify({far, near, end, nudged: shell.following}));
        """)

        assert found["far"] is False
        assert found["near"] is False, "most of the way down is not the end"
        assert found["end"] is True
        assert found["nudged"] is False, "a little away from the end is away from it"


HAND = """
// A clock that moves only when a scenario waits, and timers that run then.
let now = 1000;
const timers = [];
globalThis.performance = {now: () => now};
globalThis.setTimeout = (fn, ms) => { timers.push({at: now + (Number(ms) || 0), fn}); return timers.length; };
function wait(ms) {
    const until = now + ms;
    for (;;) {
        timers.sort((a, b) => a.at - b.at);
        const next = timers[0];
        if (!next || next.at > until) break;
        timers.shift();
        now = Math.max(now, next.at);
        next.fn();
    }
    now = until;
}
"""


class TestDockedUntilTheReaderScrolls:
    """2026-12-06: "make it so it always shows the last reply unless I
    explicitly scroll. It seems like a screen resize or window resize or some
    other actions cause it to lose the dock. I need to dock the stick until I
    explicitly start scrolling the page." Only a scroll the reader makes
    undocks; a hand on the transcript holds it still while it is there."""

    def test_a_scroll_the_layout_made_is_not_the_reader_leaving(self):
        """A phone turned: the box shorter, the messages shorter for the wider
        line, and the scroll moved upward with them -- the move the old rule
        read as the reader scrolling away. It goes back to the end."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            transcript.rowHeight = 30;
            transcript.clientHeight = 80;
            transcript.scrollTop = 400;
            shell.scrolledTranscript();
            console.log(JSON.stringify({following: shell.following, top: transcript.scrollTop,
                                        end: bottom(transcript), jump: shell.nodes.jump.hidden}));
        """)

        assert found["following"] is True
        assert found["top"] == found["end"] == 520
        assert found["jump"] is True

    def test_a_scroll_with_no_hand_heard_is_never_the_readers(self):
        """The first build of this rule took a scroll that came with the box
        and its content as they were for the reader's -- a scroll bar in a
        browser that tells the page nothing of the press. The user, after it
        undocked them as they typed: "it should not be any other event but me
        touching the screen, dpad, or scroll wheel. No other event should un
        dock it." """
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            transcript.scrollTop -= 200;
            shell.scrolledTranscript();
            console.log(JSON.stringify({following: shell.following, top: transcript.scrollTop,
                                        end: bottom(transcript), jump: shell.nodes.jump.hidden}));
        """)

        assert found == {"following": True, "top": 700, "end": 700, "jump": True}

    def test_a_box_that_fits_itself_is_not_the_reader_leaving(self):
        """A text box that fits itself to what is typed shrinks for an
        instant and grows back in one go; in between the transcript is taller
        and the browser pulls its scroll into range, and after it the
        transcript is its own size again, a few pixels short of its end."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            transcript.clientHeight = 140;                    // the box at one line
            transcript.scrollTop = transcript.scrollTop;      // kept in range
            transcript.clientHeight = 100;                    // and grown back
            const fitted = {top: transcript.scrollTop, end: bottom(transcript)};
            shell.scrolledTranscript();
            console.log(JSON.stringify({fitted, following: shell.following,
                                        top: transcript.scrollTop, jump: shell.nodes.jump.hidden}));
        """)

        assert found["fitted"] == {"top": 660, "end": 700}, "the scroll the old rule read"
        assert found["following"] is True and found["top"] == 700 and found["jump"] is True

    def test_a_press_holds_for_as_long_as_it_is_down_and_letting_go_follows(self):
        """A press on the scroll bar's thumb can rest longer than a hold
        before it drags; the drag is still the reader's. A reply that landed
        under a press that was let go is followed a moment later; a finger's
        press holds no longer than the finger is heard."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.pressTranscript({pointerType: "mouse"});
            wait(1000);
            shell.renderTranscript(conversationOf(21));
            const resting = transcript.scrollTop < bottom(transcript);
            shell.releaseTranscript();
            const released = transcript.scrollTop < bottom(transcript);
            wait(400);
            const followed = transcript.scrollTop === bottom(transcript);
            shell.pressTranscript({pointerType: "mouse"});
            wait(1000);
            transcript.scrollTop -= 100;                      // the drag, after the rest
            shell.scrolledTranscript();
            const dragged = shell.following;
            shell.releaseTranscript();
            wait(400);
            shell.toLatest();
            shell.pressTranscript({pointerType: "touch"});
            wait(400);
            shell.renderTranscript(conversationOf(23));
            console.log(JSON.stringify({resting, released, followed, dragged,
                                        finger: transcript.scrollTop === bottom(transcript)}));
        """)

        assert found == {"resting": True, "released": True, "followed": True,
                         "dragged": False, "finger": True}

    def test_a_press_held_still_sets_no_timer_going(self):
        """Its release lets go of it: nothing waits on a clock meanwhile."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.pressTranscript({pointerType: "mouse"});
            wait(1000);
            shell.renderTranscript(conversationOf(21));
            wait(1000);
            const pending = timers.length;
            shell.releaseTranscript();
            console.log(JSON.stringify({pending, after: timers.length}));
        """)

        assert found == {"pending": 0, "after": 1}

    def test_jump_to_latest_and_another_conversation_drop_a_press_still_down(self):
        """A press the page never heard let go of must not hold the transcript
        past the reader asking for the latest, or past another conversation."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20, "e1"));
            shell.pressTranscript({pointerType: "mouse"});
            shell.toLatest();
            shell.renderTranscript(conversationOf(22, "e1"));
            const jumped = transcript.scrollTop === bottom(transcript);
            shell.pressTranscript({pointerType: "mouse"});
            shell.renderTranscript(conversationOf(30, "e2"));
            console.log(JSON.stringify({jumped, opened: transcript.scrollTop === bottom(transcript)}));
        """)

        assert found == {"jumped": True, "opened": True}

    def test_a_scroll_down_to_the_end_docks_whoever_made_it(self):
        """A scroll bar in a browser that tells the page nothing of the press,
        a search that went to the last word: there is nothing to lose by
        following from the end."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 300;
            shell.scrolledTranscript();
            wait(400);
            const reading = shell.following;
            transcript.scrollTop += 100;
            shell.scrolledTranscript();
            const lower = shell.following;
            transcript.scrollTop = bottom(transcript);
            shell.scrolledTranscript();
            console.log(JSON.stringify({reading, lower, there: shell.following,
                                        jump: shell.nodes.jump.hidden}));
        """)

        assert found == {"reading": False, "lower": False, "there": True, "jump": True}

    def test_ctrl_and_the_wheel_zoom_and_hold_nothing(self):
        """A touchpad's pinch arrives as a wheel with Ctrl held."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            const zoom = shell.wheelTranscript({deltaY: -120, deltaMode: 0, ctrlKey: true});
            const held = shell.transcriptHeld();
            shell.renderTranscript(conversationOf(21));
            const followed = transcript.scrollTop === bottom(transcript);
            const cmd = shell.wheelTranscript({deltaY: -120, deltaMode: 0, metaKey: true});
            console.log(JSON.stringify({zoom, held, followed, cmd, heldAgain: shell.transcriptHeld(),
                                        following: shell.following}));
        """)

        assert found == {"zoom": False, "held": False, "followed": True, "cmd": False,
                         "heldAgain": False, "following": True}

    def test_a_tap_that_trembles_leaves_the_reader_docked_and_letting_go_catches_up(self):
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.touchTranscript({touches: [{clientY: 300}]}, true);
            shell.touchTranscript({touches: [{clientY: 306}]}, false);
            shell.touchTranscript({touches: [{clientY: 309}]}, false);
            const tapped = shell.following;
            shell.renderTranscript(conversationOf(21));      // a chunk under the finger
            const during = {top: transcript.scrollTop, end: bottom(transcript)};
            wait(350);                                        // the finger has let go
            console.log(JSON.stringify({tapped, during, after: {top: transcript.scrollTop,
                                        end: bottom(transcript), following: shell.following}}));
        """)

        assert found["tapped"] is True
        assert found["during"]["top"] < found["during"]["end"], "not followed out from under it"
        assert found["after"] == {"top": 740, "end": 740, "following": True}

    def test_a_finger_pushing_up_at_the_end_docks_and_two_fingers_do_not(self):
        """Undocked and at the end once the box grew to meet the reader (a
        composer that shrank), which moves nothing and fires nothing."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 30;
            shell.scrolledTranscript();
            wait(400);
            transcript.clientHeight = 130;                    // the end comes to the reader
            const undocked = shell.following;
            shell.touchTranscript({touches: [{clientY: 300}, {clientY: 500}]}, true);
            const pinch = shell.touchTranscript({touches: [{clientY: 280}, {clientY: 520}]}, false);
            const afterPinch = shell.following;
            shell.touchTranscript({touches: [{clientY: 300}]}, true);
            const push = shell.touchTranscript({touches: [{clientY: 290}]}, false);
            console.log(JSON.stringify({undocked, pinch, afterPinch, push, following: shell.following}));
        """)

        assert found == {"undocked": False, "pinch": False, "afterPinch": False,
                         "push": True, "following": True}

    def test_a_picture_that_grows_a_message_under_the_hand_waits_for_it(self):
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.holdTranscript();
            transcript.rowHeight = 50;                       // a picture arrived
            shell.followNow();
            const held = transcript.scrollTop;
            wait(350);
            console.log(JSON.stringify({held, after: transcript.scrollTop, end: bottom(transcript)}));
        """)

        assert found["held"] == 700
        assert found["after"] == found["end"] == 900

    def test_a_frame_queued_while_following_does_not_pull_from_a_hand_that_arrived(self):
        found = run(TRANSCRIPT + HAND + """
            let pending = null;
            globalThis.requestAnimationFrame = (fn) => { pending = fn; return 1; };
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.rowHeight = 50;
            pending();
            console.log(JSON.stringify({top: transcript.scrollTop, settled: shell.settled}));
        """)

        assert found == {"top": 700, "settled": True}

    def test_jump_to_latest_and_another_conversation_are_not_held_back(self):
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20, "e1"));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 100;
            shell.scrolledTranscript();
            const away = shell.following;
            shell.toLatest();
            shell.renderTranscript(conversationOf(22, "e1"));
            const jumped = transcript.scrollTop === bottom(transcript);
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            shell.renderTranscript(conversationOf(30, "e2"));
            console.log(JSON.stringify({away, jumped, opened: transcript.scrollTop === bottom(transcript)}));
        """)

        assert found == {"away": False, "jumped": True, "opened": True}

    def test_a_key_typed_in_a_box_or_with_a_modifier_is_not_the_hand(self):
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            const held = (event) => {
                shell.heldUntil = 0;
                shell.bubbleKey(event);
                return shell.transcriptHeld();
            };
            console.log(JSON.stringify({
                typed: held({key: "ArrowUp", target: {tagName: "TEXTAREA"}}),
                edited: held({key: "Home", target: {tagName: "DIV", isContentEditable: true}}),
                chord: held({key: "Home", ctrlKey: true}),
                up: held({key: "ArrowUp"}),
                page: held({key: "PageUp"}),
                home: held({key: "Home"}),
                shiftSpace: held({key: " ", shiftKey: true}),
                space: held({key: " "}),
                down: held({key: "ArrowDown"}),
            }));
        """)

        assert found == {"typed": False, "edited": False, "chord": False, "up": True,
                         "page": True, "home": True, "shiftSpace": True, "space": False,
                         "down": False}

    def test_scrolls_the_hand_makes_keep_it_held(self):
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            wait(200);
            transcript.scrollTop -= 100;
            shell.scrolledTranscript();
            wait(200);
            transcript.scrollTop = bottom(transcript);        // back down: docked again
            shell.scrolledTranscript();
            wait(200);
            shell.renderTranscript(conversationOf(21));
            const still = transcript.scrollTop === bottom(transcript);
            wait(200);
            console.log(JSON.stringify({still, after: transcript.scrollTop === bottom(transcript),
                                        following: shell.following}));
        """)

        assert found == {"still": False, "after": True, "following": True}

    def test_a_hand_heard_again_while_waiting_is_let_go_of_when_it_last_stopped(self):
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            wait(200);
            shell.holdTranscript();                           // heard again while the timer waits
            wait(150);                                        // the first timer runs out
            shell.renderTranscript(conversationOf(21));
            const held = transcript.scrollTop < bottom(transcript);
            wait(200);
            console.log(JSON.stringify({held, after: transcript.scrollTop === bottom(transcript)}));
        """)

        assert found == {"held": True, "after": True}

    def test_a_clock_that_runs_a_timer_at_once_is_not_the_hand_letting_go(self):
        """Nothing loops: the next thing that would move the transcript does
        the settling instead."""
        found = run(TRANSCRIPT + HAND + """
            globalThis.setTimeout = (fn) => { fn(); return 1; };
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.holdTranscript();
            shell.renderTranscript(conversationOf(21));
            const held = transcript.scrollTop < bottom(transcript);
            now += 400;
            shell.renderTranscript(conversationOf(22));
            console.log(JSON.stringify({held, after: transcript.scrollTop === bottom(transcript)}));
        """)

        assert found == {"held": True, "after": True}

    def test_a_second_finger_set_down_elsewhere_is_no_push(self):
        """A move that lists two touches, the second set down outside the
        transcript and its order not promised, is no push past the end."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 30;
            shell.scrolledTranscript();
            wait(400);
            transcript.clientHeight = 130;
            shell.touchTranscript({touches: [{clientY: 300}]}, true);
            const two = shell.touchTranscript({touches: [{clientY: 280}, {clientY: 600}]}, false);
            console.log(JSON.stringify({two, following: shell.following}));
        """)

        assert found == {"two": False, "following": False}

    def test_no_scroll_anchoring_while_docked(self):
        """The browser's anchoring moves the scroll when content above the fold
        changes -- the move that read as the reader leaving."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            transcript.style = {};
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            const docked = transcript.style.overflowAnchor;
            shell.wheelTranscript({deltaY: -100, deltaMode: 0});
            transcript.scrollTop -= 200;
            shell.scrolledTranscript();
            const reading = transcript.style.overflowAnchor;
            transcript.scrollTop = bottom(transcript);
            shell.scrolledTranscript();
            console.log(JSON.stringify({docked, reading, back: transcript.style.overflowAnchor}));
        """)

        assert found == {"docked": "none", "reading": "", "back": "none"}

    def test_every_message_is_watched_for_a_change_of_size(self):
        """A picture arriving or a formula typeset grows a message without a
        redraw; each message drawn is observed, once, and let go when it is no
        longer drawn."""
        found = run(TRANSCRIPT + HAND + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            const observed = new Set();
            let observes = 0;
            shell.transcriptSized = {observe(node) { observed.add(node); observes += 1; },
                                     unobserve(node) { observed.delete(node); }};
            shell.observedRows = [];
            shell.renderTranscript(conversationOf(3, "e1"));
            const first = {size: observed.size, observes};
            shell.renderTranscript(conversationOf(3, "e1"));
            const same = observes;
            shell.renderTranscript(conversationOf(4, "e1"));
            const grown = {size: observed.size, observes};
            shell.renderTranscript(conversationOf(2, "e2"));
            const drawn = Array.prototype.every.call(transcript.children, (node) => observed.has(node));
            console.log(JSON.stringify({first, same, grown, other: observed.size, drawn}));
        """)

        assert found["first"] == {"size": 3, "observes": 3}
        assert found["same"] == 3, "a redraw of the same messages observes nothing again"
        assert found["grown"] == {"size": 4, "observes": 4}
        assert found["other"] == 2 and found["drawn"] is True


class TestTheTranscriptScroll:
    """Reported in use: the thread showed, but not at the end of itself.

    Three behaviours, and they are one rule seen from three places: a
    conversation opens at its latest message; a reader who is at the end stays
    at the end as replies arrive; a reader who has scrolled away is not moved.
    """

    def test_a_conversation_opens_at_its_latest_message(self):
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            console.log(JSON.stringify({top: transcript.scrollTop,
                                        end: bottom(transcript)}));
        """)

        assert found["top"] == found["end"]
        assert found["end"] > 0, "the fixture has to be long enough to scroll"

    def test_a_reader_at_the_end_is_kept_there_by_a_new_message(self):
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.renderTranscript(conversationOf(21));
            console.log(JSON.stringify({top: transcript.scrollTop,
                                        end: bottom(transcript),
                                        jump: shell.nodes.jump.hidden}));
        """)

        assert found["top"] == found["end"]
        assert found["jump"] is True

    def test_a_reader_who_scrolled_away_is_not_moved_by_a_new_message(self):
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            transcript.scrollTop = 120;
            shell.following = false;           // what the scroll listener sets
            const before = transcript.scrollTop;
            shell.renderTranscript(conversationOf(21));
            console.log(JSON.stringify({before, after: transcript.scrollTop,
                                        jump: shell.nodes.jump.hidden}));
        """)

        assert found["after"] == found["before"]
        assert found["jump"] is False, "there has to be a way back to the latest"

    def test_another_conversation_opens_at_its_own_latest_message(self):
        """A thread left scrolled halfway up must not put the next thread
        halfway up -- at an offset measured against a message that is not even
        on the page any more."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20, "e1"));
            transcript.scrollTop = 40;
            shell.following = false;
            shell.renderTranscript(conversationOf(30, "e2"));
            console.log(JSON.stringify({top: transcript.scrollTop,
                                        end: bottom(transcript),
                                        following: shell.following}));
        """)

        assert found["following"] is True
        assert found["top"] == found["end"]

    def test_two_threads_that_read_the_same_are_still_two_threads(self):
        """The redraw is skipped when the content fingerprint is unchanged.
        Without the conversation in that fingerprint, switching between two
        threads whose messages happen to match leaves the first one's DOM up --
        with its bubble actions aimed at the wrong file."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            let built = 0;
            const make = shell.bubble;
            shell.bubble = (row) => { built += 1; return make(row); };
            shell.renderTranscript(conversationOf(4, "e1"));
            const first = built;
            shell.renderTranscript(conversationOf(4, "e2"));
            console.log(JSON.stringify({first, second: built - first}));
        """)

        assert found["second"] == found["first"], "the second thread is drawn too"

    def test_a_bubble_is_not_reused_across_a_revision(self):
        """`updateBubble` refreshes the text of a reused node and nothing else.
        The action buttons under it closed over the row and the revision they
        were *built* with, and they send those -- so a bubble reused after the
        thread moved sends a revision the server will refuse, on every action,
        for as long as the node survives.

        A reply arriving token by token does not move the revision, so the
        per-token redraw this keying exists to avoid is still avoided.
        """
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            let built = 0;
            const make = shell.bubble;
            shell.bubble = (row) => { built += 1; return make(row); };
            const at = (revision, text) => ({
                conversation: {conversation: {revision},
                               messages: [{index: 0, role: "user", text,
                                           active: 0, versions: [text]}]},
                selection: {epoch: "e1"}, unread: 0, operation: null});
            shell.renderTranscript(at(4, "first"));
            const start = built;
            shell.renderTranscript(at(4, "edited in place"));
            const sameRevision = built - start;
            shell.renderTranscript(at(5, "edited in place"));
            console.log(JSON.stringify({start, sameRevision,
                                        moved: built - start - sameRevision}));
        """)

        assert found["start"] == 1
        assert found["sameRevision"] == 0, "the same revision reuses the node"
        assert found["moved"] == 1, "a moved thread rebuilds it"

    def test_a_redraw_that_changed_nothing_still_holds_the_bottom(self):
        """A panel that has just opened -- or whose conversation section was
        collapsed -- has a transcript of no height at the moment the messages
        go into it, so scrolling to the end scrolls nothing. The box arrives
        afterwards, and the end has to be found again when it does."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            transcript.clientHeight = 0;
            transcript.rowHeight = 0;          // nothing has a size yet
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            const whileFlat = transcript.scrollTop;
            transcript.rowHeight = 40;         // the panel got its box
            transcript.clientHeight = 100;
            shell.renderTranscript(conversationOf(20));
            console.log(JSON.stringify({whileFlat, after: transcript.scrollTop,
                                        end: bottom(transcript)}));
        """)

        assert found["whileFlat"] == 0
        assert found["after"] == found["end"]
        assert found["end"] > 0

    def test_the_jump_button_only_claims_a_new_response_when_there_is_one(self):
        """It sits there for as long as somebody is scrolled up. A button
        labelled "New response" the whole time is a button nobody believes the
        second time it is right."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            shell.following = false;
            const quiet = Object.assign(conversationOf(21), {unread: 0});
            shell.renderTranscript(quiet);
            const idle = shell.nodes.jump.textContent;
            const loud = Object.assign(conversationOf(22), {unread: 2});
            shell.renderTranscript(loud);
            console.log(JSON.stringify({idle, loud: shell.nodes.jump.textContent}));
        """)

        assert found["idle"] == "Jump to latest"
        assert found["loud"] == "New response"

    def test_the_end_is_found_again_once_the_panel_has_a_size(self):
        """The synchronous scroll covers the ordinary case, where replacing the
        messages forces the layout that answers "how tall is this". It does not
        cover a box that arrives *later* -- a panel opening, a conversation
        section expanding -- and a transcript that scrolled to the end of
        nothing is a transcript at the top."""
        found = run(TRANSCRIPT + """
            let pending = null;
            globalThis.requestAnimationFrame = (fn) => { pending = fn; return 1; };
            const transcript = fakeTranscript();
            transcript.clientHeight = 0;
            transcript.rowHeight = 0;
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            const flat = transcript.scrollTop;
            transcript.rowHeight = 40;         // the box arrives
            transcript.clientHeight = 100;
            pending();                         // ... and the frame runs
            console.log(JSON.stringify({flat, after: transcript.scrollTop,
                                        end: bottom(transcript)}));
        """)

        assert found["flat"] == 0
        assert found["after"] == found["end"]
        assert found["end"] > 0

    def test_a_later_frame_never_drags_a_reader_who_has_scrolled_away(self):
        """The other half of it. A frame queued while following, running after
        somebody has scrolled up, must not take them back down."""
        found = run(TRANSCRIPT + """
            let pending = null;
            globalThis.requestAnimationFrame = (fn) => { pending = fn; return 1; };
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            transcript.scrollTop = 40;
            shell.following = false;           // what the scroll listener sets
            pending();
            console.log(JSON.stringify({top: transcript.scrollTop}));
        """)

        assert found["top"] == 40

    def test_an_empty_conversation_leaves_nothing_behind(self):
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(20));
            transcript.scrollTop = 40;
            shell.following = false;
            shell.renderTranscript(conversationOf(21));   // the jump appears
            const shown = shell.nodes.jump.hidden;
            shell.renderTranscript({conversation: null, selection: {epoch: "e2"},
                                    unread: 0, operation: null});
            console.log(JSON.stringify({shown, rows: transcript.children.length,
                                        jump: shell.nodes.jump.hidden}));
        """)

        assert found["shown"] is False
        assert found["rows"] == 0
        assert found["jump"] is True, (
            "a button offering to jump to the latest of nothing is a dead control")

    def test_a_conversation_that_comes_back_is_drawn_again(self):
        """A snapshot can arrive without its conversation -- a refresh in
        flight, a thread being read. What must not happen is the transcript
        staying empty when it returns, because the redraw was skipped on the
        grounds that the messages had not changed since the last time they
        were drawn."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            shell.renderTranscript(conversationOf(6, "e1"));
            shell.renderTranscript({conversation: null, selection: {epoch: "e1"},
                                    unread: 0, operation: null});
            const gone = transcript.children.length;
            shell.renderTranscript(conversationOf(6, "e1"));
            console.log(JSON.stringify({gone, back: transcript.children.length}));
        """)

        assert found["gone"] == 0
        assert found["back"] == 6


HOST_TREE = r"""
// A DOM with the shape Gradio actually renders, because the stub above has no
// shape at all and that is how four rounds of focus-mode reports got past
// this file. `gr.Tabs` is
//
//     div#tabs.tabs
//       div.tab-nav[role=tablist] > button[role=tab][aria-controls=tab_x] ...
//       div#tab_x.tabitem[role=tabpanel][style="display: block|none"]
//
// and every NESTED gr.Tabs -- Forge's extra networks inside Txt2Img, the mode
// tabs inside Img2Img -- is rendered with the same classes and roles. Enough of
// a selector engine to ask the questions the adapter asks: a selector list,
// `:scope >`, tag, #id, .class, [attr], [attr=v], [attr^=v], [attr$=v].

function el(tag, attrs, parent) {
    attrs = attrs || {};
    const node = {
        tagName: tag.toUpperCase(),
        id: attrs.id || "",
        attributes: {},
        children: [],
        parentElement: parent || null,
        style: {display: attrs.display || ""},
        computedPosition: attrs.position || "static",
        textContent: attrs.text || "",
        disabled: !!attrs.disabled,
        clicks: 0,
        classList: {
            names: new Set((attrs.className || "").split(" ").filter(Boolean)),
            add(...names) { names.forEach((n) => node.classList.names.add(n)); },
            remove(...names) { names.forEach((n) => node.classList.names.delete(n)); },
            contains(name) { return node.classList.names.has(name); },
        },
        getAttribute(name) {
            if (name === "id") return node.id || null;
            return name in node.attributes ? node.attributes[name] : null;
        },
        hasAttribute(name) { return name === "id" ? !!node.id : name in node.attributes; },
        setAttribute(name, value) {
            if (name === "id") node.id = String(value);
            else node.attributes[name] = String(value);
        },
        contains(other) {
            let walk = other;
            while (walk) {
                if (walk === node) return true;
                walk = walk.parentElement;
            }
            return false;
        },
        querySelector(selector) { return query(node, selector)[0] || null; },
        querySelectorAll(selector) { return query(node, selector); },
        click() { node.clicks += 1; },
        get offsetParent() {
            if (effectiveDisplay(node) === "none") return null;
            if (node.computedPosition === "fixed") return null;
            return node.parentElement;
        },
    };
    Object.keys(attrs).forEach((key) => {
        if (["id", "className", "display", "position", "text", "disabled"].indexOf(key) < 0) {
            node.attributes[key] = String(attrs[key]);
        }
    });
    if (parent) parent.children.push(node);
    return node;
}

function effectiveDisplay(node) {
    let walk = node;
    while (walk) {
        if (walk.style && walk.style.display === "none") return "none";
        walk = walk.parentElement;
    }
    return (node.style && node.style.display) || "block";
}

function descendants(node) {
    const out = [];
    (function walk(parent) {
        parent.children.forEach((child) => {
            out.push(child);
            walk(child);
        });
    })(node);
    return out;
}

function parseCompound(text) {
    const out = {tag: null, id: null, classes: [], attrs: []};
    const re = /([a-zA-Z][\w-]*|\*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:([\^$*]?=)(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]/g;
    let m;
    while ((m = re.exec(text))) {
        if (m[1]) out.tag = m[1] === "*" ? null : m[1].toUpperCase();
        else if (m[2]) out.id = m[2];
        else if (m[3]) out.classes.push(m[3]);
        else if (m[4]) {
            const value = m[6] !== undefined ? m[6] : (m[7] !== undefined ? m[7] : m[8]);
            out.attrs.push({name: m[4], op: m[5] || null,
                            value: value === undefined ? null : value});
        }
    }
    return out;
}

function matchesCompound(node, c) {
    if (c.tag && node.tagName !== c.tag) return false;
    if (c.id && node.id !== c.id) return false;
    if (!c.classes.every((name) => node.classList.contains(name))) return false;
    return c.attrs.every((a) => {
        const v = node.getAttribute(a.name);
        if (v === null) return false;
        if (!a.op) return true;
        if (a.op === "=") return v === a.value;
        if (a.op === "^=") return v.indexOf(a.value) === 0;
        if (a.op === "$=") return v.slice(-a.value.length) === a.value;
        if (a.op === "*=") return v.indexOf(a.value) >= 0;
        return false;
    });
}

function query(root, selector) {
    const found = [];
    String(selector).split(",").map((s) => s.trim()).filter(Boolean).forEach((s) => {
        let pool;
        let compound;
        if (s.indexOf(":scope >") === 0) {
            pool = root.children;
            compound = parseCompound(s.slice(8).trim());
        } else {
            pool = descendants(root);
            compound = parseCompound(s);
        }
        pool.forEach((node) => {
            if (matchesCompound(node, compound) && found.indexOf(node) < 0) found.push(node);
        });
    });
    const order = descendants(root);
    found.sort((a, b) => order.indexOf(a) - order.indexOf(b));
    return found;
}

function forgeTree(options) {
    options = options || {};
    const body = el("body", {id: "body"});
    const gradioApp = el("gradio-app", {}, body);
    const container = el("div", {className: "gradio-container app"}, gradioApp);
    const contain = el("div", {className: "contain"},
                       el("div", {className: "wrap"}, el("div", {className: "main"}, container)));
    el("div", {id: "quicksettings"}, contain);
    const tabs = el("div", {id: "tabs", className: "tabs"}, contain);
    const nav = el("div", {className: "tab-nav scroll-hide", role: "tablist"}, tabs);
    const button = (name, id, selected) => el("button", {
        id: id + "-button", role: "tab", "aria-controls": id,
        "aria-selected": selected ? "true" : "false",
        className: selected ? "selected" : "", text: name,
    }, nav);
    button("txt2img", "tab_txt2img", true);
    button("img2img", "tab_img2img", false);
    button("LLM Studio", "tab_llm_studio", false);

    const txt2img = el("div", {id: "tab_txt2img", className: "tabitem", role: "tabpanel",
                              display: "block"}, tabs);
    // Forge's extra networks: a nested gr.Tabs holding the whole of the
    // generation UI, so this panel has a tab bar inside it on every install.
    const extra = el("div", {id: "txt2img_extra_tabs", className: "tabs"}, txt2img);
    const extraNav = el("div", {className: "tab-nav", role: "tablist"}, extra);
    el("button", {role: "tab", "aria-controls": "txt2img_generation", text: "Generation",
                  className: "selected"}, extraNav);
    el("button", {role: "tab", "aria-controls": "txt2img_lora", text: "Lora"}, extraNav);
    el("div", {id: "txt2img_generation", className: "tabitem", role: "tabpanel",
               display: "block"}, extra);
    el("div", {id: "txt2img_lora", className: "tabitem", role: "tabpanel",
               display: "none"}, extra);

    const img2img = el("div", {id: "tab_img2img", className: "tabitem", role: "tabpanel",
                              display: "none"}, tabs);
    const modes = el("div", {id: "mode_img2img", className: "tabs"}, img2img);
    const modeNav = el("div", {className: "tab-nav", role: "tablist"}, modes);
    el("button", {role: "tab", text: "img2img", className: "selected"}, modeNav);
    el("button", {role: "tab", text: "Inpaint"}, modeNav);

    const studio = el("div", {id: "tab_llm_studio", className: "tabitem", role: "tabpanel",
                             display: "none"}, tabs);
    el("div", {id: "footer"}, contain);
    const assistant = el("div", {id: "forge-assistant-root"}, body);
    const tree = {body, gradioApp, container, contain, tabs, nav, txt2img, img2img, studio,
                  extraNav, modeNav, assistant};
    if (options.lobe) lobify(tree);
    globalThis.gradioApp = () => tree.gradioApp;
    globalThis.getComputedStyle = (node) => (node && node.tagName ? {
        display: effectiveDisplay(node), visibility: "visible",
        position: node.computedPosition, getPropertyValue() { return "0px"; },
    } : {getPropertyValue() { return "0px"; }});
    return tree;
}

// What sd-webui-lobe-theme does at load, read from its source: a React root
// appended to <gradio-app>; Gradio's `.app` container moved inside that root's
// <main>; the original bar hidden with an inline style; and a header of its
// own -- position: sticky, z-index 999 -- carrying a tablist that is NOT
// under #tabs and whose entries are not <button>s with aria-controls.
function lobify(tree) {
    const root = el("div", {id: "root"}, tree.gradioApp);
    const header = el("header", {id: "lobe-header", position: "sticky"}, root);
    const lobeNav = el("div", {id: "lobe-nav", role: "tablist", className: "ant-tabs-nav"},
                       header);
    ["Txt 2 Img", "Img 2 Img", "LLM Studio"].forEach((label) => {
        el("div", {role: "tab", text: label}, lobeNav);
    });
    el("button", {text: "settings"}, header);
    const main = el("main", {id: "lobe-main"}, root);
    el("div", {id: "lobe-background", className: "background", position: "absolute"}, main);
    const asideLeft = el("aside", {id: "lobe-aside-left", position: "sticky"}, main);
    const content = el("div", {id: "lobe-content", className: "content"}, main);
    const asideRight = el("aside", {id: "lobe-aside-right", position: "sticky"}, main);
    const footer = el("footer", {id: "lobe-footer"}, root);
    tree.gradioApp.children = tree.gradioApp.children.filter((c) => c !== tree.container);
    content.children.push(tree.container);
    tree.container.parentElement = content;
    tree.nav.style.display = "none";
    Object.assign(tree, {root, header, lobeNav, main, asideLeft, content, asideRight, footer});
}
"""


class TestTheHostReadsForgesTabs:
    """The adapter between this panel and the page, against the page's real
    shape -- which is the thing the stub DOM above does not have, and the
    reason every round of "focus mode does not work" got past this file.

    The version these replace collected every tab button on the page as a
    workspace (nested tab groups have the same class and the same role), threw
    away every panel with a nested tab group inside it (which is most of them,
    Txt2Img included), and paired what was left of the two lists by position.
    Txt2Img came out as a hidden panel or as nothing, and focus mode did what
    it was told with that.
    """

    def test_a_workspace_is_a_top_level_tab_and_only_that(self):
        found = run(HOST_TREE + """
            forgeTree();
            const host = NS.host();
            console.log(JSON.stringify({
                ids: host.listWorkspaces().map((w) => w.id),
                labels: host.listWorkspaces().map((w) => w.label),
            }));
        """, sources=("host",))

        assert found["ids"] == ["tab_txt2img", "tab_img2img", "tab_llm_studio"]
        assert found["labels"] == ["txt2img", "img2img", "LLM Studio"]
        assert "Generation" not in found["labels"], "a nested tab is not a workspace"

    def test_a_panel_holding_nested_tabs_is_still_a_workspace(self):
        """Txt2Img has a tab bar inside it on every Forge there is: the extra
        networks are a nested gr.Tabs around the whole generation UI. Excluding
        a panel for that made the one workspace everybody focuses first the one
        that could not be."""
        found = run(HOST_TREE + """
            forgeTree();
            const host = NS.host();
            const root = host.resolveWorkspaceRoot("tab_txt2img");
            console.log(JSON.stringify({root: root ? root.id : null,
                                        panels: host.panels().map((p) => p.id)}));
        """, sources=("host",))

        assert found["root"] == "tab_txt2img"
        assert found["panels"] == ["tab_txt2img", "tab_img2img", "tab_llm_studio"]

    def test_the_active_workspace_is_the_panel_on_screen(self):
        found = run(HOST_TREE + """
            const tree = forgeTree();
            const host = NS.host();
            const first = host.getActiveWorkspace();
            tree.txt2img.style.display = "none";
            tree.img2img.style.display = "block";
            console.log(JSON.stringify({first, second: host.getActiveWorkspace()}));
        """, sources=("host",))

        assert found["first"] == "tab_txt2img"
        assert found["second"] == "tab_img2img"

    def test_a_focused_workspace_is_still_the_active_one(self):
        """Focus makes the panel `position: fixed`, and a fixed element has no
        offsetParent -- the shortcut for "not laid out". Read from the inline
        style, where the class says nothing, the one workspace on screen was
        reported as the one that was not, and the next thing asked for was a
        workspace switch to where the person already was."""
        found = run(HOST_TREE + """
            const tree = forgeTree();
            tree.txt2img.computedPosition = "fixed";
            // A theme that does not keep the button's selected state in step:
            // only the panel can answer.
            tree.nav.children.forEach((b) => {
                b.classList.remove("selected");
                b.attributes["aria-selected"] = "false";
            });
            console.log(JSON.stringify({active: NS.host().getActiveWorkspace()}));
        """, sources=("host",))

        assert found["active"] == "tab_txt2img"

    def test_in_focus_mode_the_hosts_choice_is_gradios_own_word_on_each_panel(self):
        """Focus's rules draw the panels: the focused one fixed over the window
        whatever is selected, the others out of the layout. With the tab bar
        kept in focus mode a tab pressed on it -- Gradio switching its panels'
        inline display -- read as no change, and focus stayed on the old
        workspace. In focus mode the inline display Gradio wrote decides."""
        found = run(HOST_TREE + """
            const tree = forgeTree();
            document.body = tree.body;
            tree.body.classList.add("forge-assistant-focused");
            tree.txt2img.style.display = "none";
            tree.img2img.style.display = "block";
            const drawn = {tab_txt2img: "block", tab_img2img: "none", tab_llm_studio: "none"};
            const computed = globalThis.getComputedStyle;
            globalThis.getComputedStyle = (node) => Object.assign({}, computed(node),
                node && drawn[node.id] ? {display: drawn[node.id]} : {});
            const host = NS.host();
            const focused = host.getActiveWorkspace();
            tree.body.classList.remove("forge-assistant-focused");
            console.log(JSON.stringify({focused, page: host.getActiveWorkspace()}));
        """, sources=("host",))

        assert found["focused"] == "tab_img2img"
        assert found["page"] == "tab_txt2img", "out of focus mode, what is drawn decides, as before"

    def test_buttons_are_paired_with_panels_by_aria_controls_not_by_position(self):
        """Gradio renders the panel of a tab that is not offered -- `visible`
        false -- and leaves out its button. Paired by position, every workspace
        after it is one panel off, and "focus Txt2Img" focuses whatever comes
        next."""
        found = run(HOST_TREE + """
            const tree = forgeTree();
            // A panel with no button, ahead of the others in the DOM.
            const ghost = el("div", {id: "tab_hidden_extension", className: "tabitem",
                                     role: "tabpanel", display: "none"});
            tree.tabs.children.splice(1, 0, ghost);
            ghost.parentElement = tree.tabs;
            // Only aria-controls can answer: the buttons carry no id of their own.
            tree.nav.children.forEach((b) => { b.id = ""; });
            const host = NS.host();
            console.log(JSON.stringify({
                pairs: host.listWorkspaces().map((w) => [w.button.getAttribute("aria-controls"),
                                                         w.panel && w.panel.id]),
            }));
        """, sources=("host",))

        for controls, panel in found["pairs"]:
            assert controls == panel, found["pairs"]

    def test_a_button_named_after_its_panel_pairs_without_aria_controls(self):
        """Gradio also names the button `<panel id>-button`. Second in line,
        and enough on its own for the same ghost panel."""
        found = run(HOST_TREE + """
            const tree = forgeTree();
            const ghost = el("div", {id: "tab_hidden_extension", className: "tabitem",
                                     role: "tabpanel", display: "none"});
            tree.tabs.children.splice(1, 0, ghost);
            ghost.parentElement = tree.tabs;
            tree.nav.children.forEach((b) => { delete b.attributes["aria-controls"]; });
            console.log(JSON.stringify({
                ids: NS.host().listWorkspaces().map((w) => w.id),
            }));
        """, sources=("host",))

        assert found["ids"] == ["tab_txt2img", "tab_img2img", "tab_llm_studio"]

    def test_the_bar_is_the_shallowest_one_not_the_first_one(self):
        """A theme may move the strip -- below the panels, into a wrapper --
        and a nested bar can then come first in document order. The top-level
        bar is never inside a panel, so it is always the shallowest; the first
        one found is whichever the theme happened to put on top."""
        found = run(HOST_TREE + """
            const tree = forgeTree();
            tree.tabs.children = tree.tabs.children.filter((c) => c !== tree.nav);
            tree.tabs.children.push(tree.nav);          // now after every panel
            console.log(JSON.stringify({
                labels: NS.host().listWorkspaces().map((w) => w.label),
            }));
        """, sources=("host",))

        assert found["labels"] == ["txt2img", "img2img", "LLM Studio"]

    def test_a_host_writing_no_aria_controls_still_gets_a_positional_pairing(self):
        found = run(HOST_TREE + """
            const tree = forgeTree();
            tree.nav.children.forEach((b) => { delete b.attributes["aria-controls"]; b.id = ""; });
            console.log(JSON.stringify({
                ids: NS.host().listWorkspaces().map((w) => w.id),
            }));
        """, sources=("host",))

        assert found["ids"] == ["tab_txt2img", "tab_img2img", "tab_llm_studio"]

    def test_a_box_wrapped_around_the_bar_is_not_a_workspace(self):
        """The one exclusion that is right, kept and made precise. A candidate
        that has the WORKSPACE bar inside it, focused, is the tab bar laid over
        the window. A candidate with a nested bar inside it is a workspace."""
        found = run(HOST_TREE + """
            const tree = forgeTree();
            const wrapper = el("div", {id: "tab_wrapper"});
            tree.tabs.children = tree.tabs.children.filter((c) => c !== tree.nav);
            tree.tabs.children.unshift(wrapper);
            wrapper.parentElement = tree.tabs;
            wrapper.children.push(tree.nav);
            tree.nav.parentElement = wrapper;
            const host = NS.host();
            console.log(JSON.stringify({
                panels: host.panels().map((p) => p.id),
                ids: host.listWorkspaces().map((w) => w.id),
            }));
        """, sources=("host",))

        assert "tab_wrapper" not in found["panels"]
        assert found["ids"] == ["tab_txt2img", "tab_img2img", "tab_llm_studio"]

    def test_under_the_lobe_theme_the_workspaces_are_still_forge_s(self):
        """sd-webui-lobe-theme, read from its source: it appends a React root
        to <gradio-app>, moves Gradio's `.app` container inside it, hides the
        original bar with an inline style, and draws a header of its own with
        a tablist that is not under #tabs. None of that is a workspace, and
        the hidden bar is still the one that says which tabs there are."""
        found = run(HOST_TREE + """
            forgeTree({lobe: true});
            const host = NS.host();
            console.log(JSON.stringify({
                ids: host.listWorkspaces().map((w) => w.id),
                active: host.getActiveWorkspace(),
                root: (host.resolveWorkspaceRoot("tab_txt2img") || {}).id,
            }));
        """, sources=("host",))

        assert found["ids"] == ["tab_txt2img", "tab_img2img", "tab_llm_studio"]
        assert found["active"] == "tab_txt2img"
        assert found["root"] == "tab_txt2img"

    def test_activating_a_workspace_presses_forge_s_own_button(self):
        """Lobe's own nav does exactly this -- finds the hidden Gradio button
        and clicks it -- so a hidden button is a button that works."""
        found = run(HOST_TREE + """
            const tree = forgeTree({lobe: true});
            const host = NS.host();
            host.activateWorkspace("tab_img2img").catch(() => undefined);
            const pressed = tree.nav.children.map((b) => b.clicks);
            console.log(JSON.stringify({pressed}));
        """, sources=("host",))

        assert found["pressed"] == [0, 1, 0]


class TestEveryMenuHasAWayOut:
    """Reported in use: once a menu was open there was no easy exit unless you
    chose something from it.

    Escape closes them, and so does opening the other one, and so would a press
    on the button that opened it. None of that is any use to a thumb: a phone
    has no Escape key, and the two header buttons are a small target beside a
    menu that is covering them.
    """

    def test_every_menu_ends_with_cancel(self):
        found = run(PICKER + """
            const shell = picker();
            shell.nodes.menu = {hidden: true, dataset: {}, items: [],
                                set innerHTML(v) { if (!v) this.items.length = 0; },
                                get innerHTML() { return ""; },
                                appendChild(node) { this.items.push(node); }};
            shell.nodes.picker = {setAttribute() {}};
            shell.nodes.utilities = {setAttribute() {}};
            shell.closeMenu = () => {};
            shell.host.openOnly = () => {};
            shell.host.listUtilities = () => [{id: "u", label: "Unload LLM",
                                               enabled: true, kind: "unload", scope: "llm"}];
            shell.store = {snapshot: () => ({conversation: {threads: []},
                                             selection: {character: "", thread: ""}})};
            const last = {};
            ["workspaces", "threads", "utilities"].forEach((which) => {
                shell.nodes.menu.dataset.which = "";
                shell.toggleMenu(which);
                const items = shell.nodes.menu.items;
                last[which] = items[items.length - 1].textContent;
            });
            console.log(JSON.stringify(last));
        """, sources=("shell",))

        assert found == {"workspaces": "Cancel", "threads": "Cancel",
                         "utilities": "Cancel"}

    def test_cancel_closes_the_menu_and_chooses_nothing(self):
        found = run(PICKER + """
            const shell = picker();
            let activated = 0;
            shell.host.activateWorkspace = () => { activated += 1;
                                                   return Promise.resolve(""); };
            const cancel = shell.cancelItem();
            cancel.handlers.click.forEach((fn) => fn());
            console.log(JSON.stringify({closed: shell.closed, activated,
                                        role: cancel.getAttribute("role")}));
        """, sources=("shell",))

        assert found["closed"] == 1
        assert found["activated"] == 0
        assert found["role"] == "menuitem"

    def test_a_thread_pinned_in_llm_studio_is_marked_in_the_threads_menu(self):
        """Pinned in LLM Studio's Threads (2026-11-06): listed first by the
        conversation service, and marked here by a class the stylesheet draws
        the pin from -- never a character in the button, which the host's
        theme would turn into an icon with the title gone."""
        found = run(PICKER + """
            const shell = picker();
            shell.backItem = () => ({});
            shell.groupLabel = () => ({});
            shell.store = {snapshot: () => ({selection: {character: "Ada", thread: "t2"},
                conversation: {threads: [{thread_id: "t1", title: "harbour", pinned: true},
                                         {thread_id: "t2", title: "road", pinned: false}]}})};
            const items = shell.threadItems().slice(2);
            console.log(JSON.stringify(items.map((item) => ({
                text: item.textContent, pinned: item.classList.contains("forge-assistant-thread-pinned"),
                label: item.getAttribute("aria-label")}))));
        """, sources=("shell",))

        assert found == [{"text": "harbour", "pinned": True, "label": "Pinned: harbour"},
                         {"text": "road", "pinned": False, "label": None}]

    def test_the_way_out_is_added_where_a_new_menu_cannot_forget_it(self):
        """In `showMenu`, which draws every list -- the ⋯ menu's own and its
        submenus alike -- and not in each builder. A fourth list added later
        gets one without anybody remembering to."""
        shell = SHELL.read_text(encoding="utf-8")
        builders = [shell.split("Shell.prototype." + name + " = function", 1)[1]
                    .split("Shell.prototype", 1)[0]
                    for name in ("workspaceItems", "threadItems", "utilityItems")]

        for body in builders:
            assert "cancelItem" not in body, (
                "the way out belongs in showMenu, once, not in every builder")
        show = shell.split("Shell.prototype.showMenu = function", 1)[1] \
            .split("Shell.prototype", 1)[0]
        assert "cancelItem" in show
        toggle = shell.split("Shell.prototype.toggleMenu = function", 1)[1] \
            .split("Shell.prototype", 1)[0]
        assert "showMenu" in toggle and "cancelItem" not in toggle


PEEK = """
// A shell whose focus answers for the tab bar it keeps, and timers a test can
// run: the peek's moment is a timeout.
const timers = [];
window.setTimeout = (fn, ms) => { timers.push({fn, ms, cleared: false}); return timers.length; };
window.clearTimeout = (id) => { if (timers[id - 1]) timers[id - 1].cleared = true; };
const live = () => timers.filter((t) => !t.cleared);
const fire = () => { const t = live().pop(); t.cleared = true; t.fn(); };
const store = {};
globalThis.localStorage = {getItem: (k) => (k in store ? store[k] : null),
                           setItem: (k, v) => { store[k] = String(v); }};
NS.basePath = NS.basePath || (() => "/");
function peeking(options) {
    const bar = {matches: () => false, contains: () => false};
    const shell = picker(null, {
        on: "tab_txt2img", barMode: "shown", modes: [],
        setBar(mode) { this.barMode = mode; this.modes.push(mode); return mode; },
        keptBar() { return this.on ? bar : null; },
    });
    shell.state.focusBar = !!(options && options.shown);
    shell.peekTimer = 0;
    shell.told = [];
    shell.tell = (text) => shell.told.push(text);
    shell.leaveScreen = () => {};
    shell.resetTaps = () => {};
    shell.resetHeaderTaps = () => {};
    shell.open = () => {};
    return {shell, bar};
}
"""


class TestTheTabBarInFocusMode:
    """The ⋯ menu's Tab Bar in Focus, and the moment a tap brings the hidden
    bar back for. Chromium holds what is drawn (tests/test_theme_layout.py,
    `TestTheBarInFocusMode`); node holds the rules and the clock."""

    def test_the_switch_is_a_checkbox_that_is_remembered_and_tells_focus(self):
        found = run(PICKER + PEEK + """
            const {shell} = peeking({shown: true});
            const item = shell.focusBarItem();
            const before = {checked: item.getAttribute("aria-checked"), role: item.getAttribute("role")};
            item.handlers.click.forEach((fn) => fn());
            shell._restoreFocusBar();
            console.log(JSON.stringify({before, after: shell.state.focusBar, modes: shell.focus.modes,
                                        stored: Object.values(store), closed: shell.closed}));
        """, sources=("shell",))

        assert found["before"] == {"checked": "true", "role": "menuitemcheckbox"}
        assert found["after"] is False, "read back off, as a reload would"
        assert found["modes"] == ["hidden"] and found["stored"] == ["off"]
        assert found["closed"] == 1

    def test_on_until_turned_off(self):
        found = run(PICKER + PEEK + """
            const {shell} = peeking();
            shell._restoreFocusBar();
            console.log(JSON.stringify({on: shell.state.focusBar}));
        """, sources=("shell",))

        assert found["on"] is True

    def test_a_tap_brings_the_hidden_bar_only_in_focus_mode(self):
        found = run(PICKER + PEEK + """
            const out = {};
            let {shell} = peeking();
            out.hidden = [shell.peekBar(), shell.focus.barMode, live().map((t) => t.ms)];
            ({shell} = peeking({shown: true}));
            out.shown = [shell.peekBar(), shell.focus.modes];
            ({shell} = peeking());
            shell.focus.on = "";
            out.unfocused = [shell.peekBar(), shell.focus.modes];
            console.log(JSON.stringify(out));
        """, sources=("shell",))

        assert found["hidden"][:2] == [True, "peek"] and found["hidden"][2][-1] == 4000
        assert found["shown"] == [False, []], "a shown bar has nothing to peek"
        assert found["unfocused"] == [False, []]

    def test_the_launcher_and_the_headers_space_both_bring_it(self):
        found = run(PICKER + PEEK + """
            const out = {};
            let {shell} = peeking();
            shell.tapLauncher({detail: 1});
            out.launcher = shell.focus.barMode;
            ({shell} = peeking());
            shell.tapLauncher(null);
            out.keyboard = shell.focus.barMode;
            ({shell} = peeking());
            shell.tapHeader();
            out.header = shell.focus.barMode;
            console.log(JSON.stringify(out));
        """, sources=("shell",))

        assert found == {"launcher": "peek", "keyboard": "peek", "header": "peek"}

    def test_the_moment_ends_unless_something_holds_it(self):
        found = run(PICKER + PEEK + """
            const out = {};
            let {shell, bar} = peeking();
            shell.peekBar();
            fire();
            out.alone = shell.focus.barMode;
            // A mouse resting on the bar holds it; its moment begins again.
            ({shell, bar} = peeking());
            shell.peekBar();
            shell.notePeek({pointerType: "mouse", target: {closest: () => null}});
            bar.matches = (selector) => selector === ":hover";
            fire();
            out.mouse = [shell.focus.barMode, live().length];
            // A finger's tap leaves :hover on what it tapped: that holds nothing.
            ({shell, bar} = peeking());
            shell.peekBar();
            shell.notePeek({pointerType: "touch", target: {closest: () => null}});
            bar.matches = (selector) => selector === ":hover";
            fire();
            out.finger = shell.focus.barMode;
            console.log(JSON.stringify(out));
        """, sources=("shell",))

        assert found["alone"] == "hidden"
        assert found["mouse"] == ["peek", 1]
        assert found["finger"] == "hidden"

    def test_focus_held_by_a_pressed_button_holds_nothing_but_a_typed_one_does(self):
        found = run(PICKER + PEEK + """
            const out = {};
            const pressed = {matches: (s) => false};
            const typed = {matches: (s) => s === ":focus-visible"};
            let {shell, bar} = peeking();
            bar.contains = (node) => node === pressed || node === typed;
            shell.peekBar();
            document.activeElement = pressed;
            fire();
            out.pressed = shell.focus.barMode;
            ({shell, bar} = peeking());
            bar.contains = (node) => node === pressed || node === typed;
            shell.peekBar();
            document.activeElement = typed;
            fire();
            out.typed = shell.focus.barMode;
            document.activeElement = null;
            console.log(JSON.stringify(out));
        """, sources=("shell",))

        assert found == {"pressed": "hidden", "typed": "peek"}

    def test_something_done_on_the_bar_renews_the_moment_and_elsewhere_does_not(self):
        found = run(PICKER + PEEK + """
            const {shell} = peeking();
            shell.peekBar();
            const first = live().length;
            shell.notePeek({target: {closest: () => null}});
            const elsewhere = timers.length;
            shell.notePeek({target: {closest: (s) => s.indexOf("forge-assistant-focus-bar") >= 0 ? {} : null}});
            console.log(JSON.stringify({first, elsewhere, on: timers.length, live: live().length}));
        """, sources=("shell",))

        assert found["first"] == 1
        assert found["elsewhere"] == 1, "a press elsewhere renews nothing"
        assert found["on"] == 2 and found["live"] == 1, "renewed: the old moment cleared, a new one armed"

    DRAG = """
        // The launcher or the panel, dragged by a mouse: pressed, moved past
        // the threshold, let go. What a drag moves is the shell's own; only
        // the box it draws is stood in for.
        const node = () => ({style: {}, setPointerCapture() {}, releasePointerCapture() {},
                             getBoundingClientRect: () => ({left: 1100, top: 700, width: 140,
                                                            height: 44})});
        function handles(shell) {
            shell.nodes.root = {classList: {add() {}, remove() {}}, appendChild() {}};
            shell.nodes.launcher = node();
            shell.nodes.panel = Object.assign(node(), {dataset: {}});
            shell.nodes.header = {contains: () => false};
            shell.state.freeFloat = false;
            shell.settings = {defaultAnchor: "bottom-right"};
            shell.preview = () => {};
            shell.placeNow = () => {};
            shell.shiftDock = () => {};
            shell.fitDrag = (drag, left, top) => ({left, top, width: drag.width, height: drag.height});
        }
        const at = (x, y) => ({pointerId: 1, button: 0, buttons: 1, isPrimary: true,
                               pointerType: "mouse", clientX: x, clientY: y, target: null,
                               preventDefault() {}});
    """

    def test_a_drag_of_the_launcher_or_the_panel_brings_it_too(self):
        """Asked for: "Let's make that temporary show also map to moving /
        dragging the flyout menu or button. So simply jiggling the position of
        it will cause the tab bar to temporarily show up, and then it will
        dismiss itself." Not at the press -- a press that does not move is a
        tap, which brings it already -- but at the drag's first move; and not
        with the bar shown, or out of focus mode."""
        found = run(PICKER + PEEK + self.DRAG + """
            const out = {};
            const drag = (which, options, focusOn) => {
                const {shell} = peeking(options);
                if (focusOn === false) shell.focus.on = "";
                handles(shell);
                shell.state.panelOpen = which === "panel";
                const target = which === "panel" ? shell.nodes.panel : shell.nodes.launcher;
                shell.startDrag(at(1170, 722), target);
                const pressed = shell.focus.barMode;
                shell.moveDrag(at(1172, 723));
                const nudged = shell.focus.barMode;
                shell.moveDrag(at(1150, 700));
                const moved = shell.focus.barMode;
                shell.endDrag(at(1150, 700), false);
                return [pressed, nudged, moved, shell.focus.modes];
            };
            out.launcher = drag("launcher");
            out.panel = drag("panel");
            out.shown = drag("launcher", {shown: true});
            out.unfocused = drag("launcher", null, false);
            console.log(JSON.stringify(out));
        """, sources=("shell",))

        # Pressed and nudged within the threshold, nothing; moved, the peek.
        assert found["launcher"] == ["shown", "shown", "peek", ["peek"]]
        assert found["panel"] == ["shown", "shown", "peek", ["peek"]]
        assert found["shown"][3] == [], "a shown bar has nothing to peek"
        assert found["unfocused"][3] == []

    def test_the_bar_a_drag_brought_stays_while_it_lasts_and_goes_after_the_release(self):
        """A drag longer than the moment holds the bar; let go, its moment
        starts again from the release, and then it goes."""
        found = run(PICKER + PEEK + self.DRAG + """
            const {shell} = peeking();
            handles(shell);
            shell.state.panelOpen = false;
            shell.startDrag(at(1170, 722), shell.nodes.launcher);
            shell.moveDrag(at(1150, 700));
            fire();                       // the moment runs out mid-drag
            const during = [shell.focus.barMode, live().length];
            shell.moveDrag(at(1100, 600));
            const armed = timers.length;
            shell.endDrag(at(1100, 600), false);
            const released = [shell.focus.barMode, live().length, timers.length > armed];
            fire();
            console.log(JSON.stringify({during, released, after: shell.focus.barMode}));
        """, sources=("shell",))

        assert found["during"] == ["peek", 1], "held while the drag lasts"
        assert found["released"] == ["peek", 1, True], "a fresh moment from the release"
        assert found["after"] == "hidden"

    def test_focus_going_off_ends_the_moment(self):
        found = run(PICKER + PEEK + """
            const {shell} = peeking();
            shell.peekBar();
            shell.focusOff();
            console.log(JSON.stringify({mode: shell.focus.barMode, live: live().length}));
        """, sources=("shell",))

        assert found == {"mode": "hidden", "live": 0}


class TestSwitchingWorkspaceWhileFocused:
    """Reported in use: the picker would not switch tabs until focus mode was
    turned off.

    Focus hides every panel but the one it is filling, with `display: none
    !important` -- which beats the inline `display: block` Gradio writes on the
    panel it has just switched to. So the destination stayed hidden, the old
    workspace stayed fixed to the viewport, and `getActiveWorkspace()` went on
    naming the focused one. The switch could not be observed, so the
    confirmation watchdog timed out and said the workspace had not opened.
    """

    def test_focus_comes_off_for_the_switch_and_goes_on_at_the_destination(self):
        found = run(PICKER + """
            const shell = picker();
            shell.focus.on = "tab_txt2img";
            shell.state.focusEnabled = true;
            shell.switchWorkspace("tab_img2img").then(() => {
                console.log(JSON.stringify({
                    calls: shell.focus.calls,
                    on: shell.focus.activeWorkspace(),
                    remembered: shell.state.focusWorkspaceId,
                    marked: shell.nodes.panel.dataset.focus,
                }));
            });
        """, sources=("shell",))

        assert found["calls"] == ["exit:tab_txt2img", "enter:tab_img2img"], (
            "off before the host is asked to show a panel this code is hiding")
        assert found["on"] == "tab_img2img"
        assert found["remembered"] == "tab_img2img"
        assert found["marked"] == "on"

    def test_the_host_is_asked_while_nothing_is_being_hidden(self):
        """The order is the fix. Asked first and unfocused second, the host
        would be switching to a panel that is still `display: none`."""
        found = run(PICKER + """
            const order = [];
            const shell = picker({activateWorkspace: (id) => {
                order.push("activate:" + id + " focus=" + (shell.focus.on || "none"));
                return Promise.resolve(id);
            }});
            shell.focus.on = "tab_txt2img";
            shell.state.focusEnabled = true;
            shell.switchWorkspace("tab_img2img").then(() => {
                console.log(JSON.stringify({order}));
            });
        """, sources=("shell",))

        assert found["order"] == ["activate:tab_img2img focus=none"]

    def test_a_switch_that_fails_does_not_also_cost_focus_mode(self):
        found = run(PICKER + """
            const shell = picker({
                activateWorkspace: () => Promise.reject(new Error("did not open")),
            });
            shell.focus.on = "tab_txt2img";
            shell.state.focusEnabled = true;
            shell.switchWorkspace("tab_img2img").then(() => {
                console.log(JSON.stringify({on: shell.focus.activeWorkspace(),
                                            enabled: shell.state.focusEnabled,
                                            said: shell.said.map((s) => s.text)}));
            });
        """, sources=("shell",))

        assert found["on"] == "tab_txt2img", "put back where it was"
        assert found["enabled"] is True
        assert found["said"] == ["did not open"]

    def test_a_switch_with_focus_off_never_touches_focus(self):
        found = run(PICKER + """
            const shell = picker();
            shell.switchWorkspace("tab_img2img").then(() => {
                console.log(JSON.stringify({calls: shell.focus.calls,
                                            enabled: shell.state.focusEnabled}));
            });
        """, sources=("shell",))

        assert found["calls"] == []
        assert found["enabled"] is False

    def test_a_destination_that_cannot_be_focused_says_so_and_stays_switched(self):
        """The switch happened; only the mode could not follow. Reporting it as
        a failed switch would be a lie about where the person now is."""
        found = run(PICKER + """
            const shell = picker({}, {
                enter(id) { this.calls.push("enter:" + id);
                            return {ok: false, reason: "No panel to fill with."}; },
            });
            shell.focus.on = "tab_txt2img";
            shell.state.focusEnabled = true;
            shell.switchWorkspace("tab_img2img").then(() => {
                console.log(JSON.stringify({enabled: shell.state.focusEnabled,
                                            marked: shell.nodes.panel.dataset.focus,
                                            said: shell.said.map((s) => s.text)}));
            });
        """, sources=("shell",))

        assert found["enabled"] is False
        assert found["marked"] == "off"
        assert found["said"] == ["No panel to fill with."]

    def test_navigation_never_tries_to_move_focus_that_is_off(self):
        """Between the exit and the re-entry above, focus is off. `moveTo`
        refuses with "Focus is not on.", which would turn a working switch into
        a warning and a lost mode."""
        shell = SHELL.read_text(encoding="utf-8")
        subscriber = shell.split("subscribeNavigation((active)", 1)[1] \
            .split("}));", 1)[0]

        assert "this.focus.isActive()" in subscriber, (
            "only focus that is on can be moved")
        assert "moveTo" in subscriber


class TestThePerMessageActions:
    """Reported in use: eight buttons and a version pager under every bubble,
    wrapping onto three rows at panel width.

    What is left is what somebody wants on the thing they just said or just
    read -- Edit, Regenerate and Delete on the newest message, Send to prompt on
    a reply, Send again on an unanswered message of yours -- and none of it is
    drawn until the message is tapped (`test_assistant_v2_js.py`). Nothing here
    removes an action from the conversation -- the tab keeps the whole set, and
    it has the room to explain what branching and truncating are about to do.
    """

    @staticmethod
    def bar(row, count, role="assistant"):
        return PICKER + """
            const shell = picker();
            shell.settings = {bubbleWidth: 80};
            const messages = [];
            for (let i = 0; i < %d; i += 1) {
                messages.push({index: i, role: "user", text: "m" + i, active: 0,
                               versions: ["m" + i]});
            }
            const row = {index: %d, role: "%s", text: "hello", active: 0,
                         versions: ["hello"]};
            messages[%d] = row;
            const view = {conversation: {conversation: {revision: 3}, messages}};
            const bar = shell.actions(row, view);
            console.log(JSON.stringify({
                glyphs: bar.children.map((b) => b.textContent),
                labels: bar.children.map((b) => b.getAttribute("aria-label")),
                titles: bar.children.map((b) => b.title),
            }));
        """ % (count, row, role, row)

    def test_an_older_message_carries_nothing_but_a_reply_s_send_to_prompt(self):
        """Edit, Regenerate and Delete are the newest message's. Send to prompt
        changes nothing in the conversation, so an older reply has it too."""
        reply = run(self.bar(2, 5, "assistant"), sources=("shell",))
        mine = run(self.bar(2, 5, "user"), sources=("shell",))

        assert reply["labels"] == ["Send to prompt"]
        assert mine["labels"] == []

    def test_the_last_reply_offers_edit_regenerate_delete_and_send_to_prompt(self):
        found = run(self.bar(4, 5, "assistant"), sources=("shell",))

        assert found["labels"] == ["Edit", "Regenerate", "Delete", "Send to prompt"]

    def test_the_last_message_of_yours_is_sent_again_rather_than_regenerated(self):
        """Regenerate is a reply's action. On an unanswered message of yours
        there is no reply to replace -- what there is to do is ask again."""
        found = run(self.bar(4, 5, "user"), sources=("shell",))

        assert found["labels"] == ["Edit", "Delete", "Send again"]

    def test_each_one_is_a_glyph_with_the_word_kept_for_the_reader(self):
        """An icon with no accessible name is a button only sighted people
        have, and it is the thing that goes wrong when labels come off."""
        found = run(self.bar(4, 5, "assistant"), sources=("shell",))

        for glyph, label, title in zip(found["glyphs"], found["labels"],
                                       found["titles"]):
            assert len(glyph) == 1, f"{label} is still a word: {glyph!r}"
            assert glyph.isascii() is False
            assert label and title == label

    def test_regenerate_is_the_glyph_the_tab_already_draws(self):
        """The same action in two views of one conversation. Two glyphs for it
        would be two things to learn."""
        shell = SHELL.read_text(encoding="utf-8")
        studio = (JAVASCRIPT / "llm_studio.js").read_text(encoding="utf-8")

        assert '"\\u21bb"' in shell
        assert '"\\u21bb"' in studio

    def test_the_actions_nobody_asked_for_are_gone_from_this_view(self):
        """Branching, truncating and version paging are the heavy ones, and
        they are the ones that want a screen to explain themselves on.

        Send again is back, and only in the shape that needs no explaining: on
        your own last message, which the server answers in place rather than
        in a branch."""
        shell = SHELL.read_text(encoding="utf-8")
        table = shell.split("const ACTIONS = [", 1)[1].split("];", 1)[0]
        bar = shell.split("Shell.prototype.actions = function", 1)[1] \
            .split("function actionsOf", 1)[0]
        offered = re.findall(r'action: "([a-z_]+)"', table)

        assert offered == ["edit_message", "regenerate", "delete_message",
                           "send_prompt", "resend_from_user"]
        for gone in ("branch", "delete_from", "select_version", "drop_version",
                     "continue", "listen"):
            assert gone not in table + bar, gone

    def test_nothing_is_left_dispatching_an_action_no_button_sends(self):
        """`act` special-cased Listen, a truncation confirm and the version
        pager. With the buttons gone those branches are unreachable, and dead
        code that looks live is how the next person concludes the panel still
        does all of it."""
        shell = SHELL.read_text(encoding="utf-8")
        act = shell.split("Shell.prototype.act = function", 1)[1] \
            .split("Shell.prototype", 1)[0]

        for gone in ("listen", "delete_from", "select_version", "confirm_count"):
            assert gone not in act, gone


def only(css, selector):
    """Every declaration of the rules whose selector is exactly `selector`.

    Parsed rather than split on text, because `.forge-assistant-panel` shares a
    selector list with the launcher and a plain split finds that one first --
    which is a test that reads the wrong rule and says so convincingly.
    """
    import re

    bare = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    found = []
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", bare):
        names = [piece.strip() for piece in match.group(1).split(",")]
        if selector in names:
            found.append(match.group(2))
    assert found, selector + " has no rule of its own"
    return "\n".join(found)


PANEL = """
// A shell with the geometry stubbed: a header whose rectangle a test chooses,
// a menu that can be measured, and the two nodes `placeNow` positions. Every
// one of these is read by the code under test, and a stub missing one of them
// fails somewhere that has nothing to do with what is being asserted.
function panel(options) {
    options = options || {};
    const shell = Object.create(NS.Shell.prototype);
    shell.state = Object.assign({
        panelOpen: true, conversationExpanded: false, panelWidth: 360,
        anchorOverride: null, panelAnchor: null, freeFloat: false, floatAt: null,
        panelAt: null, focusEnabled: false, focusWorkspaceId: null,
    }, options.state || {});
    shell.settings = {label: "Forge Assistant", defaultAnchor: "bottom-right",
                      bubbleWidth: 80};
    shell.frame = 0;
    shell.said = [];
    shell.say = (text) => shell.said.push(text);
    shell._save = () => { shell.saved = true; };
    const box = Object.assign({top: 40, left: 100, width: 360, height: 48},
                              options.header || {});
    box.bottom = box.top + box.height;
    box.right = box.left + box.width;
    const styleOf = () => {
        const values = {};
        return {values,
                setProperty(n, v) { values[n] = v; },
                removeProperty(n) { delete values[n]; },
                getPropertyValue(n) { return values[n] || ""; }};
    };
    shell.nodes = {
        root: {setAttribute(n, v) { this[n] = v; },
               classList: {names: new Set(),
                           add(n) { this.names.add(n); },
                           remove(n) { this.names.delete(n); },
                           toggle(n, on) { if (on) this.names.add(n);
                                           else this.names.delete(n); },
                           contains(n) { return this.names.has(n); }},
               appendChild() {}},
        header: {getBoundingClientRect: () => box},
        menu: {hidden: options.menuOpen === false, style: styleOf(),
               offsetHeight: options.menuHeight === undefined ? 300 : options.menuHeight},
        panel: {style: styleOf(), offsetWidth: 360, offsetHeight: 140,
                classList: {add() {}, remove() {}, contains() { return false; }},
                setAttribute() {}, removeAttribute() {},
                getBoundingClientRect: () => ({left: 900, top: 500,
                                               width: 360, height: 140})},
        launcher: {style: styleOf(), offsetWidth: 140, offsetHeight: 44,
                   getBoundingClientRect: () => ({left: 1100, top: 700,
                                                  width: 140, height: 44})},
        focusToggle: {setAttribute() {}},
    };
    return shell;
}

// The geometry the code actually sets, which it sets as plain style
// properties. Only the four that are positions, so a stub gaining a property
// cannot change what a test is asserting.
function placed(node) {
    const out = {};
    ["left", "top", "width", "maxHeight"].forEach((name) => {
        if (node.style[name]) out[name] = node.style[name];
    });
    return out;
}

function sized(width, height) {
    globalThis.visualViewport = {offsetLeft: 0, offsetTop: 0,
                                 width: width, height: height};
}
"""


IN_PANEL = """
// A panel with a conversation, a workspace row and the menus' box, and the
// real menu code over it.
const shell = Object.create(NS.Shell.prototype);
shell.state = {conversationExpanded: true, panelOpen: true, freeFloat: false,
               autoAttach: false, sendToGenerate: false};
shell.placed = 0;
shell.place = () => { shell.placed += 1; };
shell._save = () => {};
shell.rendered = 0;
shell.renderWorkspaces = () => { shell.rendered += 1; };
shell.host = {listUtilities: () => [], openOnly() {}, listWorkspaces: () => [],
              getActiveWorkspace: () => "tab_txt2img"};
shell.store = {snapshot: () => ({selection: {character: "Ada", thread: "t1"},
                                 conversation: {threads: []}})};
const made = (tag) => document.createElement(tag);
const menu = made("div");
menu.hidden = true;
Object.defineProperty(menu, "innerHTML", {get: () => "", set: () => { menu.children = []; }});
shell.nodes = {menu, body: made("div"), workspaces: made("div"), panel: made("section"),
               chat: made("button"), picker: made("button"), utilities: made("button")};
shell.nodes.workspaces.hidden = true;
shell.menuHandle = {};
const seen = () => ({menu: menu.hidden, body: shell.nodes.body.hidden,
                     strip: shell.nodes.workspaces.hidden,
                     marked: shell.nodes.panel.classList.contains("forge-assistant-menu-open"),
                     placed: shell.placed, expanded: shell.state.conversationExpanded});
"""


class TestTheMenuIsInsideThePanel:
    """Asked for: "Make it so that the ⋯ menu and any future menu land within
    our view, simply replacing what would have been the window for the
    conversation and user prompt". It was fixed to the window beside the
    panel, so that a panel that clips its contents could not cut a long list
    off; now the conversation gives it its place and takes it back after.
    """

    def test_a_menu_takes_the_conversation_s_place_and_gives_it_back(self):
        found = run(IN_PANEL + """
            shell.toggleMenu("utilities");
            const up = seen();
            shell.closeMenu();
            console.log(JSON.stringify({up, down: seen()}));
        """, sources=("shell",))

        assert found["up"] == {"menu": False, "body": True, "strip": True, "marked": True,
                               "placed": 1, "expanded": True}
        assert found["down"] == {"menu": True, "body": False, "strip": True, "marked": False,
                                 "placed": 2, "expanded": True}

    def test_collapsed_it_takes_the_workspace_row_s_place(self):
        found = run(IN_PANEL + """
            shell.state.conversationExpanded = false;
            shell.nodes.body.hidden = true;
            shell.nodes.workspaces.hidden = false;
            shell.toggleMenu("utilities");
            const up = seen();
            shell.closeMenu();
            console.log(JSON.stringify({up, down: seen(), rendered: shell.rendered}));
        """, sources=("shell",))

        assert found["up"]["strip"] is True and found["up"]["body"] is True
        assert found["down"]["strip"] is False and found["down"]["body"] is True
        assert found["rendered"] == 1, "the row is drawn again when it comes back"

    def test_a_submenu_keeps_the_place_and_places_the_panel_again(self):
        found = run(IN_PANEL + """
            shell.store = {snapshot: () => ({selection: {character: "Ada", thread: "t1"},
                conversation: {threads: [{thread_id: "t1", title: "Harbour"}]}})};
            shell.toggleMenu("utilities");
            menu.children.find((c) => c.textContent === "Threads").handlers.click.forEach((fn) => fn());
            console.log(JSON.stringify(Object.assign(seen(), {which: menu.dataset.which})));
        """, sources=("shell",))

        assert found["which"] == "threads"
        assert found["body"] is True and found["menu"] is False
        assert found["placed"] == 2

    def test_chat_with_a_menu_up_brings_the_conversation_back(self):
        """Whether or not it was showing before the menu took its place: a
        press on Chat over a menu is a press for the conversation."""
        found = run(IN_PANEL + """
            shell.toggleMenu("utilities");
            shell.toggleChat();
            const fromOpen = seen();
            shell.state.conversationExpanded = false;
            shell.applyChat();
            shell.toggleMenu("utilities");
            shell.toggleChat();
            console.log(JSON.stringify({fromOpen, fromCollapsed: seen()}));
        """, sources=("shell",))

        for name in ("fromOpen", "fromCollapsed"):
            assert found[name]["menu"] is True, name
            assert found[name]["body"] is False, name
            assert found[name]["expanded"] is True, name

    def test_it_is_a_child_of_the_panel_that_scrolls_inside_it(self):
        css = (pathlib.Path(__file__).resolve().parent.parent
               / "style.css").read_text(encoding="utf-8")
        rule = only(css, ".forge-assistant-menu")

        assert "position: fixed" not in rule
        assert "min-height: 0" in rule and "overflow-y: auto" in rule, (
            "what lets a long list scroll inside a flex column instead of growing the panel")
        assert "overflow: hidden" in only(css, ".forge-assistant-panel")

    def test_nothing_places_a_menu_against_the_window_any_more(self):
        shell = SHELL.read_text(encoding="utf-8")

        assert "placeMenu" not in shell
        assert "MENU_GAP" not in shell
        placing = shell.split("Shell.prototype.placeNow = function", 1)[1] \
            .split("Shell.prototype", 1)[0]
        assert "menu" not in placing.lower()


class TestFreeFloat:
    """Asked for: a mode where the panel goes anywhere in the window rather
    than snapping to one of six resting places, remembered between sessions.
    """

    def test_the_utility_menu_offers_it_in_the_panel_group(self):
        """It is a mode of the panel, so it is in the group about the panel;
        the two that give a card back are last, under a heading of their
        own, and not what anybody hits on the way to something else."""
        found = run(PICKER + """
            const shell = picker();
            shell.state.freeFloat = false;
            shell.host.listUtilities = () => [
                {id: "a", label: "Unload All Models", enabled: true,
                 kind: "unload", scope: "all"},
                {id: "l", label: "Unload LLM", enabled: true,
                 kind: "unload", scope: "llm"}];
            const items = shell.utilityItems();
            const item = items.find((i) => i.textContent === "Free Float Panel");
            console.log(JSON.stringify({
                labels: items.map((i) => i.textContent),
                checked: item.getAttribute("aria-checked"),
                role: item.getAttribute("role"),
            }));
        """, sources=("shell",))

        assert found["labels"] == ["Chat · Ada", "New thread", "Threads", "More",
                                   "Composer", "Auto Attach", "Pictures", "Send to Generate",
                                   "Panel", "Text size", "Free Float Button",
                                   "Free Float Panel", "Tab Bar in Focus",
                                   "Tap Outside to Close", "Transpose View", "Models",
                                   "Warm LoRA", "Cold LoRA",
                                   "Unload All Models", "Unload LLM"]
        assert found["checked"] == "false"
        assert found["role"] == "menuitemcheckbox", (
            "it reports a state, so a screen reader can say whether it is on")

    def test_it_reports_being_on(self):
        found = run(PICKER + """
            const shell = picker();
            shell.state.freeFloat = true;
            shell.host.listUtilities = () => [];
            const item = shell.utilityItems().find((i) => i.textContent === "Free Float Panel");
            console.log(JSON.stringify({checked: item.getAttribute("aria-checked")}));
        """, sources=("shell",))

        assert found["checked"] == "true"

    def test_turning_it_on_leaves_the_panel_where_it_already_was(self):
        """A mode that moves the thing you were looking at is a mode people
        turn off again to find it.

        Asserted on where the panel is put, not on the fraction alone: the
        first version stored the fraction of the whole window and placed it
        across the travel inside the gap, so turning it on moved this panel
        23 px left and 7 px up while the fraction looked right."""
        found = run(PANEL + """
            sized(1280, 900);
            const shell = panel({state: {anchorOverride: "top-left"}});
            shell.setFreeFloat(true);
            console.log(JSON.stringify({at: shell.state.panelAt,
                                        launcher: shell.state.floatAt,
                                        placed: placed(shell.nodes.panel)}));
        """, sources=("shell",))

        # The launcher, put away, is where its own resting place is: the
        # top left is a free place of none across and none down.
        assert found["launcher"] == {"x": 0, "y": 0}

        # The stub panel sits at left 900, top 500. 900 is 4 px past the
        # furthest a panel 360 wide goes inside the 24 px gap (896), so it is
        # held there; 500 is inside the travel, so it stays exactly. Up and
        # down the travel is the header's (48 px), which is what keeps its
        # place as the panel changes height.
        assert found["at"]["x"] == 1
        assert abs(found["at"]["y"] - (500 - 24) / (900 - 48 - 48)) < 1e-9
        assert found["placed"]["left"] == "896px"
        assert found["placed"]["top"] == "500px"

    def test_a_floated_panel_is_placed_from_its_fraction(self):
        found = run(PANEL + """
            sized(1280, 900);
            const shell = panel({state: {freeFloat: true, panelAt: {x: 0, y: 0}}});
            shell.placeNow();
            const topLeft = placed(shell.nodes.panel);
            shell.state.panelAt = {x: 1, y: 1};
            shell.placeNow();
            console.log(JSON.stringify({topLeft,
                                        bottomRight: placed(shell.nodes.panel)}));
        """, sources=("shell",))

        assert found["topLeft"]["left"] == "24px"
        assert found["topLeft"]["top"] == "24px"
        assert found["bottomRight"]["left"] == "896px"
        assert found["bottomRight"]["top"] == "736px"

    def test_a_resized_window_cannot_strand_a_floated_panel(self):
        """The whole reason a fraction is stored rather than a pixel. The six
        anchors were protecting exactly this, and a remembered pixel position
        is what would have lost it."""
        found = run(PANEL + """
            const shell = panel({state: {freeFloat: true, panelAt: {x: 1, y: 1}}});
            const seen = [];
            // Phones as well: free float floats below the 640px breakpoint
            // too, where the panel is otherwise a sheet.
            [[1920, 1080], [1280, 900], [900, 700], [700, 500], [420, 640],
             [360, 600], [640, 360]].forEach((size) => {
                sized(size[0], size[1]);
                shell.placeNow();
                const style = shell.nodes.panel.style;
                seen.push([size[0], size[1],
                           parseInt(style.left, 10), parseInt(style.top, 10)]);
            });
            console.log(JSON.stringify({seen}));
        """, sources=("shell",))

        for width, height, left, top in found["seen"]:
            assert left >= 0 and top >= 0, (width, height, left, top)
            assert left < width and top < height, (width, height, left, top)

    def test_a_phone_with_it_on_gets_a_floating_panel_where_it_was_put(self):
        """Reported: "on mobile, the fly-out menu is docking instead of being
        able to move anywhere in free float". It used to: a phone always got
        the sheet, so a drag moved the panel and the release put it back."""
        found = run(PANEL + """
            sized(420, 640);
            const shell = panel({state: {freeFloat: true, panelAt: {x: 1, y: 1}}});
            const roles = {};
            // What says whether it is modal; the resize corner's place is
            // written on the panel too, and is not that.
            shell.nodes.panel.setAttribute = (n, v) => { if (n !== "data-corner") roles[n] = v; };
            shell.nodes.panel.removeAttribute = (n) => { delete roles[n]; };
            const classes = new Set();
            shell.nodes.panel.classList = {add: (n) => classes.add(n),
                                           remove: (n) => classes.delete(n),
                                           contains: (n) => classes.has(n)};
            shell.placeNow();
            console.log(JSON.stringify({placed: placed(shell.nodes.panel), roles,
                                        sheet: classes.has("forge-assistant-sheet")}));
        """, sources=("shell",))

        # Against the far corner, 16 px in (a phone's gap), and never taller
        # than what shows.
        assert found["placed"] == {"left": "44px", "top": "484px", "width": "360px",
                                   "maxHeight": "608px"}
        assert found["sheet"] is False
        assert found["roles"] == {"role": "complementary"}, "not modal: it floats"

    def test_a_phone_with_it_off_still_gets_the_sheet(self):
        """Anchored, a phone keeps the sheet: anchored to a half of the screen
        and modal, positioned by the stylesheet."""
        found = run(PANEL + """
            sized(420, 640);
            const shell = panel({state: {freeFloat: false, panelAt: {x: 1, y: 1}}});
            shell.nodes.panel.style.maxHeight = "500px";
            shell.placeNow();
            console.log(JSON.stringify({placed: placed(shell.nodes.panel)}));
        """, sources=("shell",))

        assert found["placed"] == {}, "the sheet is positioned by the stylesheet"

    def test_with_it_off_the_panel_still_snaps(self):
        found = run(PANEL + """
            sized(1280, 900);
            const shell = panel({state: {freeFloat: false,
                                         panelAt: {x: 0, y: 0},
                                         panelAnchor: "bottom-right",
                                         anchorOverride: "top-left"}});
            shell.placeNow();
            console.log(JSON.stringify(placed(shell.nodes.panel)));
        """, sources=("shell",))

        assert found["left"] == "896px", (
            "a stale fraction is ignored while off, and the launcher's place is its own")
        assert found["top"] == "736px"

    def test_the_choice_outlives_the_session(self):
        """`sessionStorage` is where a panel left open and a width dragged
        wider belong. Whether the panel snaps to corners at all is answered
        once and should stay answered."""
        found = run(PANEL + """
            const store = {};
            globalThis.localStorage = {
                getItem: (k) => (k in store ? store[k] : null),
                setItem: (k, v) => { store[k] = String(v); },
            };
            sized(1280, 900);
            const shell = panel();
            shell.setFreeFloat(true);
            const next = panel();
            next.state.freeFloat = false;
            next.state.floatAt = null;
            next._restoreFloat();
            console.log(JSON.stringify({keys: Object.keys(store).length,
                                        on: next.state.freeFloat,
                                        at: next.state.floatAt !== null}));
        """, sources=("shell", "store"))

        assert found["keys"] == 1
        assert found["on"] is True
        assert found["at"] is True

    def test_a_remembered_position_is_clamped_when_it_is_read(self):
        """Storage is editable by anybody with the developer tools open, and a
        fraction of 40 is a panel nobody can reach."""
        found = run(PANEL + """
            globalThis.localStorage = {
                getItem: () => JSON.stringify({freeFloat: true,
                                               floatAt: {x: 40, y: -12}}),
                setItem: () => {},
            };
            const shell = panel();
            shell._restoreFloat();
            console.log(JSON.stringify({at: shell.state.floatAt}));
        """, sources=("shell", "store"))

        assert found["at"] == {"x": 1, "y": 0}

    def test_storage_that_throws_leaves_the_mode_working(self):
        found = run(PANEL + """
            globalThis.localStorage = {
                getItem() { throw new Error("blocked"); },
                setItem() { throw new Error("blocked"); },
            };
            sized(1280, 900);
            const shell = panel();
            shell._restoreFloat();
            shell.setFreeFloat(true);
            console.log(JSON.stringify({on: shell.state.freeFloat}));
        """, sources=("shell", "store"))

        assert found["on"] is True

    def test_a_drag_in_free_float_stores_a_fraction_and_previews_nothing(self):
        """There is nothing to snap to, so there is nothing to show a ghost of
        and no anchor to choose."""
        found = run(PANEL + """
            sized(1280, 900);
            const shell = panel({state: {freeFloat: true}});
            shell.preview = () => { shell.previewed = true; };
            shell.drag = {node: shell.nodes.panel, pointerId: 1,
                          startX: 500, startY: 400, offsetX: 10, offsetY: 10,
                          width: 360, height: 140, moved: false,
                          anchor: "bottom-right", committed: false};
            shell.moveDrag({pointerId: 1, clientX: 600, clientY: 300});
            const at = shell.drag.at;
            shell.endDrag({pointerId: 1}, false);
            console.log(JSON.stringify({at, stored: shell.state.panelAt,
                                        anchor: shell.state.panelAnchor,
                                        launcher: shell.state.floatAt,
                                        previewed: !!shell.previewed}));
        """, sources=("shell",))

        assert found["previewed"] is False
        assert found["anchor"] is None, "free float chooses no anchor"
        assert found["stored"] == found["at"]
        assert found["launcher"] is None, "the panel's drag is the panel's place alone"

    def test_a_drag_with_it_off_still_chooses_an_anchor(self):
        found = run(PANEL + """
            sized(1280, 900);
            const shell = panel({state: {freeFloat: false}});
            shell.preview = () => { shell.previewed = true; };
            shell.drag = {node: shell.nodes.panel, pointerId: 1,
                          startX: 500, startY: 400, offsetX: 10, offsetY: 10,
                          width: 360, height: 140, moved: false,
                          anchor: "bottom-right", committed: false};
            shell.moveDrag({pointerId: 1, clientX: 200, clientY: 100});
            shell.endDrag({pointerId: 1}, false);
            console.log(JSON.stringify({anchor: shell.state.panelAnchor,
                                        at: shell.state.panelAt,
                                        launcher: shell.state.anchorOverride,
                                        previewed: !!shell.previewed}));
        """, sources=("shell",))

        assert found["previewed"] is True
        assert found["anchor"] == "top-left"
        assert found["at"] is None
        assert found["launcher"] is None, "the panel's drag is the panel's place alone"


    def test_a_drop_is_placed_back_exactly_where_it_was_let_go(self):
        """The fraction is measured on the same travel it is laid out on, so a
        panel let go anywhere inside that travel stays there, on a desktop
        and on a phone."""
        found = run(PANEL + """
            const seen = [];
            [[1280, 900, 700, 300], [420, 640, 30, 250], [390, 844, 16, 600]]
                .forEach(([width, height, left, top]) => {
                    sized(width, height);
                    const shell = panel({state: {freeFloat: true}});
                    shell.preview = () => undefined;
                    shell.drag = {node: shell.nodes.panel, pointerId: 1,
                                  startX: 0, startY: 0, offsetX: 0, offsetY: 0,
                                  width: Math.min(360, width - 32), height: 140,
                                  moved: false, anchor: "bottom-right", committed: false};
                    shell.moveDrag({pointerId: 1, clientX: left, clientY: top});
                    shell.endDrag({pointerId: 1}, false);
                    const where = placed(shell.nodes.panel);
                    seen.push([left, top, parseInt(where.left, 10), parseInt(where.top, 10)]);
                });
            console.log(JSON.stringify({seen}));
        """, sources=("shell",))

        for left, top, placed_left, placed_top in found["seen"]:
            assert (placed_left, placed_top) == (left, top), found["seen"]

    def test_an_axis_with_no_room_keeps_the_fraction_it_had(self):
        """On a phone the panel is as wide as the screen allows, so there is
        nowhere across to put it; a drag there must not forget where it was
        across on a wider window."""
        found = run(PANEL + """
            sized(390, 844);
            const shell = panel({state: {freeFloat: true, panelAt: {x: 0.8, y: 0.1}}});
            shell.preview = () => undefined;
            shell.drag = {node: shell.nodes.panel, pointerId: 1,
                          startX: 0, startY: 0, offsetX: 0, offsetY: 0,
                          width: 358, height: 140, moved: false,
                          anchor: "bottom-right", committed: false};
            shell.moveDrag({pointerId: 1, clientX: 16, clientY: 400});
            shell.endDrag({pointerId: 1}, false);
            console.log(JSON.stringify({at: shell.state.panelAt}));
        """, sources=("shell",))

        assert found["at"]["x"] == 0.8
        assert abs(found["at"]["y"] - (400 - 16) / (844 - 32 - 48)) < 1e-9

    def test_the_header_keeps_its_place_as_the_panel_changes_height(self):
        """Docking the settings column, opening the conversation, collapsing
        to the tab bar: the panel changes height under its header, and the
        header -- the button just pressed in it -- stays where it was put. It
        moves only as far as the panel needs to stay on screen, and comes back
        when it no longer needs to."""
        found = run(PANEL + """
            sized(390, 844);
            const shell = panel({state: {freeFloat: true}});
            shell.preview = () => undefined;
            shell.drag = {node: shell.nodes.panel, pointerId: 1,
                          startX: 0, startY: 0, offsetX: 0, offsetY: 0,
                          width: 358, height: 140, moved: false,
                          anchor: "bottom-right", committed: false};
            shell.moveDrag({pointerId: 1, clientX: 16, clientY: 300});
            shell.endDrag({pointerId: 1}, false);
            const tops = [];
            [140, 342, 90, 700, 140].forEach((height) => {
                shell.nodes.panel.offsetHeight = height;
                shell.placeNow();
                tops.push(parseInt(shell.nodes.panel.style.top, 10));
            });
            console.log(JSON.stringify({tops}));
        """, sources=("shell",))

        # 700 does not fit under 300 (844 - 16 is the floor), so it goes up
        # only as far as it has to: 128. Back at 140, it is at 300 again.
        assert found["tops"] == [300, 300, 300, 128, 300]

    def test_a_panel_put_against_the_bottom_stays_against_it(self):
        """A panel let go against the bottom edge is kept against it as it
        grows or shrinks, rather than its header being kept mid-screen."""
        found = run(PANEL + """
            sized(390, 844);
            const shell = panel({state: {freeFloat: true}});
            shell.preview = () => undefined;
            shell.drag = {node: shell.nodes.panel, pointerId: 1,
                          startX: 0, startY: 0, offsetX: 0, offsetY: 0,
                          width: 358, height: 140, moved: false,
                          anchor: "bottom-right", committed: false};
            // Let go with its bottom on the window's (688 + 140 = 828) and its
            // header still well inside its own range (688 < 780): it was put
            // against the bottom. (Taken past it, a drag now cuts the panel
            // at the edge instead: TestTheIntelligentDrag.)
            shell.moveDrag({pointerId: 1, clientX: 16, clientY: 688});
            shell.endDrag({pointerId: 1}, false);
            const bottoms = [];
            [140, 342, 90].forEach((height) => {
                shell.nodes.panel.offsetHeight = height;
                shell.placeNow();
                bottoms.push(parseInt(shell.nodes.panel.style.top, 10) + height);
            });
            console.log(JSON.stringify({bottoms, y: shell.state.panelAt.y}));
        """, sources=("shell",))

        assert found["y"] == 1
        assert found["bottoms"] == [828, 828, 828]

    def test_a_floating_panel_is_never_taller_than_what_shows(self):
        """A phone's keyboard shrinks the visible viewport and not the window
        the stylesheet's cap is taken from; the cap is written from what
        shows, inside the gap and the safe-area insets, on every placement."""
        found = run(PANEL + """
            element("forge-assistant-root");   // where the insets are read
            const shell = panel({state: {freeFloat: true, panelAt: {x: 0, y: 1}}});
            const seen = [];
            [[390, 844], [390, 380], [1280, 900], [390, 90]].forEach(([w, h]) => {
                sized(w, h);
                shell.placeNow();
                seen.push(shell.nodes.panel.style.maxHeight);
            });
            console.log(JSON.stringify({seen}));
        """, insets={"--forge-assistant-inset-top": 20, "--forge-assistant-inset-bottom": 34},
            sources=("shell",))

        # Less the insets and a gap above and below; never under 120 px.
        assert found["seen"] == ["758px", "294px", "798px", "120px"]


class TestThePageThatNeverSettles:
    """Forge runs every extension's after-update callbacks 250 ms after any
    change to a child list inside its app element, and a callback that makes
    such a change on every run raises the next run itself: the page updates
    forever, about 50 ms out of every 300 on the user's machine, which their
    drag log showed as a stall under every drag. Two of this extension's own
    did it (the theme's header and the spatial canvas, since fixed); another
    extension's cannot be seen from here. So the shell counts the runs and,
    when they go on while nobody is doing anything, writes one line to the
    journal naming what kept changing -- once per page."""

    WATCH = PANEL + """
        sized(1280, 900);
        const shell = panel({});
        shell.disposers = [];
        shell.told = null;
        const posts = [];
        shell.store = {request: (path, options) => { posts.push(JSON.parse(options.body));
                                                     return Promise.resolve({ok: true}); }};
        const hooks = [];
        globalThis.onAfterUiUpdate = (fn) => hooks.push(fn);
        const listened = [];
        globalThis.addEventListener = (type, fn, options) => listened.push([type, options]);
        globalThis.removeEventListener = () => {};
        globalThis.gradioApp = () => ({nodeType: 1});
        let observing = null;
        globalThis.MutationObserver = function (callback) {
            return {observe(node, options) { observing = {node, options, callback}; },
                    disconnect() { observing = null; }};
        };
        console.info = () => {};
        const watched = shell.watchChurn();
        const runs = (n) => { let last = null; for (let i = 0; i < n; i += 1) last = shell.noteUpdate(); return last; };
    """

    def test_runs_that_go_on_while_nobody_does_anything_are_reported_once_with_what_changed(self):
        found = run(self.WATCH + """
            const node = {nodeType: 1, nodeName: "DIV", id: "txt2img_settings", classList: {length: 0}};
            const other = {nodeType: 1, nodeName: "SPAN", id: "", classList: {length: 1, 0: "progress"}};
            const options = observing.options;
            observing.callback([{target: node}, {target: node}, {target: other}]);
            shell.churn.lastInput = Date.now() - 5000;
            const early = runs(19);
            const report = runs(1);
            const again = runs(25);
            console.log(JSON.stringify({watched, hooks: hooks.length, listened, options,
                                        observed: observing === null, early, report, again, posts}));
        """, sources=("shell",))

        assert found["watched"] is True and found["hooks"] == 1
        assert found["options"] == {"childList": True, "subtree": True}, "what Forge's own observer hears"
        assert found["listened"] == [[kind, {"capture": True, "passive": True}]
                                     for kind in ("pointerdown", "keydown", "wheel", "touchstart")]
        assert found["early"] is None, "nineteen runs are not yet a page that never settles"
        report = found["report"]
        assert report["kind"] == "churn" and report["runs"] == 20 and report["quiet"] >= 5
        assert report["targets"] == [{"node": "div#txt2img_settings", "count": 2},
                                     {"node": "span.progress", "count": 1}]
        assert found["again"] is None and found["posts"] == [report], "once per page"
        assert found["observed"] is True, "and counted no more"

    def test_a_press_a_generation_or_a_reply_in_flight_is_not_churn(self):
        """A page updating because somebody is using it, or because a
        generation or a reply is running, is a page doing its job."""
        found = run(self.WATCH + """
            const out = {};
            shell.churn.lastInput = Date.now();
            out.pressed = [runs(20), shell.churn.runs.length];
            shell.churn.lastInput = Date.now() - 5000;
            element("txt2img_interrupt").style.display = "block";
            out.generating = [runs(20), shell.churn.runs.length];
            element("txt2img_interrupt").style.display = "none";
            shell.store.snapshot = () => ({operation: {terminal: false}});
            out.replying = runs(20);
            shell.store.snapshot = () => ({operation: {terminal: true}});
            out.settled = runs(20) !== null;
            console.log(JSON.stringify(Object.assign(out, {posts: posts.length})));
        """, sources=("shell",))

        assert found["pressed"] == [None, 0], "a press just now: counted from nothing again"
        assert found["generating"] == [None, 0]
        assert found["replying"] is None
        assert found["settled"] is True and found["posts"] == 1

    def test_a_journal_the_server_refuses_costs_the_page_one_quiet_line(self):
        """The watch writes through the journal. A server that refuses the
        entry is one debug line on the console, and a shell with no server
        posts nothing and throws nothing."""
        found = run(self.WATCH + """
            const noted = [];
            console.debug = (line) => noted.push(line);
            shell.store = {request: () => Promise.reject(new Error("The server answered 404"))};
            const refused = shell.journal({kind: "churn", runs: 20});
            shell.store = null;
            const none = shell.journal({kind: "churn", runs: 20});
            refused.then(() => {}, () => {}).then(() => Promise.resolve()).then(() => {
                console.log(JSON.stringify({noted, none}));
            });
        """, sources=("shell",))

        assert found["noted"] == ["Forge Assistant: the journal was not written: The server answered 404"]
        assert found["none"] is None

    def test_a_page_without_forges_hooks_is_not_watched(self):
        found = run(PANEL + """
            const shell = panel({});
            shell.disposers = [];
            delete globalThis.onAfterUiUpdate;
            console.log(JSON.stringify({watched: shell.watchChurn(), churn: shell.churn === undefined,
                                        noted: shell.noteUpdate()}));
        """, sources=("shell",))

        assert found == {"watched": False, "churn": True, "noted": None}


class TestADragTakesOnlyTheHandle:
    """Reported: "sometimes when I drag it, it drags the whole page instead of
    just dragging the fly out menu button or the fly out menu itself." Left to
    the browser, a press on the header's text begins a selection that grows
    across the page as the hand moves, and a press inside a selection that
    already holds the handle begins a native drag of it -- the whole page as a
    ghost under the cursor, the panel going nowhere. So the press an accepted
    drag begins with is cancelled, and one the shell refuses is still the
    browser's. The pan a finger would start is the handles' `touch-action`,
    and `blockPan` under a live drag for a host whose stylesheet took it
    (`tests/test_assistant_layout.py` drives both in Chromium)."""

    SHELL = PANEL + """
        sized(1280, 900);
        const shell = panel({state: {freeFloat: true}});
        [shell.nodes.panel, shell.nodes.launcher].forEach((node) => {
            node.setPointerCapture = () => {};
            node.releasePointerCapture = () => {};
        });
        shell.anchor = () => "bottom-right";
        shell.placeNow = () => {};
        shell._saveFloat = () => {};
        shell.syncDock = () => {};
        const press = (over) => Object.assign({
            pointerId: 1, button: 0, isPrimary: true, pointerType: "mouse",
            clientX: 950, clientY: 520, target: null, cancelled: false,
            defaultPrevented: false,
            preventDefault() { this.cancelled = true; this.defaultPrevented = true; }}, over || {});
        const move = (cancelable) => ({cancelable, cancelled: false,
                                       preventDefault() { this.cancelled = true; }});
    """

    def test_an_accepted_press_is_cancelled(self):
        found = run(self.SHELL + """
            const event = press();
            shell.startDrag(event, shell.nodes.panel);
            console.log(JSON.stringify({cancelled: event.cancelled, dragging: !!shell.drag}));
        """, sources=("shell",))

        assert found == {"cancelled": True, "dragging": True}

    def test_a_fingers_press_begins_the_drag_uncancelled(self):
        """A finger selects nothing by dragging, and Chromium delivers the
        click after a cancelled touch pointerdown with `detail` 0, which
        `headerClick` reads as a keyboard activation: cancelled, three taps
        on the header stopped toggling focus (seen in Chromium, not guessed).
        A pen is a mouse here: it selects as one."""
        found = run(self.SHELL + """
            const finger = press({pointerType: "touch"});
            shell.startDrag(finger, shell.nodes.panel);
            const began = !!shell.drag;
            shell.endDrag({pointerId: 1}, true);
            const pen = press({pointerType: "pen"});
            shell.startDrag(pen, shell.nodes.panel);
            console.log(JSON.stringify({finger: finger.cancelled, began, pen: pen.cancelled,
                                        penBegan: !!shell.drag}));
        """, sources=("shell",))

        assert found == {"finger": False, "began": True, "pen": True, "penBegan": True}

    def test_a_press_the_shell_refuses_is_left_to_the_browser(self):
        """A second button, a second finger, a press on a control: none of
        them begins a drag, and the browser does with them what it does."""
        found = run(self.SHELL + """
            const control = {closest: () => control};
            const out = {};
            [["secondButton", press({button: 2})],
             ["secondFinger", press({isPrimary: false})],
             ["control", press({target: control})]].forEach(([name, event]) => {
                shell.startDrag(event, shell.nodes.panel);
                out[name] = {cancelled: event.cancelled, dragging: !!shell.drag};
            });
            console.log(JSON.stringify(out));
        """, sources=("shell",))

        assert found == {name: {"cancelled": False, "dragging": False}
                         for name in ("secondButton", "secondFinger", "control")}

    def test_a_fingers_move_is_cancelled_only_under_a_live_drag(self):
        """Never a move the browser has already taken (one that is not
        cancelable), nothing before a drag, and nothing once it has ended."""
        found = run(self.SHELL + """
            const idle = move(true);
            shell.blockPan(idle);
            shell.startDrag(press(), shell.nodes.panel);
            const under = move(true);
            shell.blockPan(under);
            const taken = move(false);
            shell.blockPan(taken);
            shell.endDrag({pointerId: 1}, true);
            const after = move(true);
            shell.blockPan(after);
            console.log(JSON.stringify({idle: idle.cancelled, under: under.cancelled,
                                        taken: taken.cancelled, after: after.cancelled}));
        """, sources=("shell",))

        assert found == {"idle": False, "under": True, "taken": False, "after": False}

    def test_a_drag_writes_nothing_anywhere(self):
        """"remove those flyout movement logs from all logs, i should not see
        those drag events anymore". Every drag used to keep an account of
        what else moved, write it to the console, post it to the journal for
        model_chain.log and, when the page had moved under it, say so on the
        status line (docs/22 §3.34). Now a drag -- a mouse's, a finger's with
        its touch moves and the page scrolling under it, one the browser
        ended -- writes to no console, posts nothing, tells the status line
        nothing and keeps no account."""
        found = run(self.SHELL + """
            const real = console.log;
            const written = [];
            ["log", "info", "debug", "warn", "error"].forEach((name) => {
                console[name] = (...args) => written.push(name + ": " + String(args[0]).slice(0, 60));
            });
            const posts = [];
            shell.store = {request: (path) => { posts.push(path); return Promise.resolve({ok: true}); }};
            shell.told = null;
            shell.startDrag(press(), shell.nodes.panel);
            shell.moveDrag(press({clientX: 960, clientY: 540}));
            shell.moveDrag(press({clientX: 990, clientY: 560}));
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            shell.startDrag(press({pointerId: 2, pointerType: "touch"}), shell.nodes.launcher);
            shell.blockPan(move(true));
            shell.moveDrag(press({pointerId: 2, pointerType: "touch", clientX: 900, clientY: 500}));
            globalThis.scrollY = 120;
            shell.endDrag({pointerId: 2, type: "pointerup"}, false);
            shell.startDrag(press({pointerId: 3}), shell.nodes.panel);
            shell.moveDrag(press({pointerId: 3, clientX: 900, clientY: 500}));
            shell.endDrag({pointerId: 3, type: "pointercancel"}, true);
            globalThis.scrollY = 0;
            Promise.resolve().then(() => Promise.resolve()).then(() => {
                console.log = real;
                console.log(JSON.stringify({written, posts, told: shell.told,
                                            kept: "lastDrag" in shell,
                                            accounts: typeof shell.accountForDrag}));
            });
        """, sources=("shell",))

        assert found["written"] == [], "nothing on the console"
        assert found["posts"] == [], "nothing for model_chain.log"
        assert found["told"] is None, "nothing on the status line"
        assert found["kept"] is False and found["accounts"] == "undefined", "and no account kept"

    HELD = """
        const scroller = {style: {overflow: "auto", scrollbarGutter: ""}, nodeType: 1,
                          nodeName: "HTML", classList: {length: 0}, id: ""};
        document.scrollingElement = scroller;
        const scrolledTo = [];
        globalThis.scrollTo = (x, y) => { scrolledTo.push([x, y]); globalThis.scrollX = x; globalThis.scrollY = y; };
        globalThis.scrollX = 0;
        globalThis.scrollY = 0;
    """

    def test_a_fingers_drag_holds_the_pages_scroll_once_it_moves_and_a_mouses_never(self):
        """From the user's log: a finger on the launcher in a Gecko browser,
        `touch-action: none` on the handle, every touchmove cancelled, and the
        page panned by the finger's travel under every drag. Held at the
        press, the hold cost the whole visible tab a layout at the press and
        another at the release, on every drag, in browsers that never pan.
        So the hold waits for the pan: nothing is held at the press; the
        first scroll of the page under a finger's (or a pen's) drag holds it
        -- the scrolling element `overflow: hidden` with its gutter kept, the
        page put back where the press found it -- once, and the drag's end
        puts it back as found, by its pointerup, by a cancel, by the shell
        going. A mouse's drag watches nothing."""
        found = run(self.SHELL + self.HELD + """
            const out = {};
            const locked = () => (shell.scrollLock || []).map((was) => was.node.nodeName.toLowerCase());
            shell.startDrag(press({pointerType: "touch"}), shell.nodes.launcher);
            out.pressed = [scroller.style.overflow, locked(), !!shell.drag.pan, shell.drag.pan.held];
            // The page pans 48 px under the finger: a compositor that read
            // nothing the handle said.
            globalThis.scrollY = 48;
            out.held = [shell.holdPage(shell.drag), scroller.style.overflow, scroller.style.scrollbarGutter,
                        locked(), scrolledTo.slice(), scrollY];
            // Once: a pan the browser keeps making against the hold is not
            // fought frame by frame.
            globalThis.scrollY = 60;
            out.again = [shell.holdPage(shell.drag), scrolledTo.length];
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            out.released = [scroller.style.overflow, scroller.style.scrollbarGutter, locked()];
            globalThis.scrollY = 0;
            shell.startDrag(press({pointerType: "mouse"}), shell.nodes.launcher);
            out.mouse = [scroller.style.overflow, locked(), shell.drag.pan === undefined,
                         shell.holdPage(shell.drag)];
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            shell.startDrag(press({pointerType: "pen"}), shell.nodes.panel);
            out.pen = [scroller.style.overflow, !!shell.drag.pan];
            shell.holdPage(shell.drag);
            out.penHeld = scroller.style.overflow;
            shell.cancelGestures();
            out.cancelled = scroller.style.overflow;
            // Under focus mode the focused root scrolls in the page's place.
            const focused = {style: {overflow: "", scrollbarGutter: ""}, nodeType: 1,
                             nodeName: "DIV", classList: {length: 1, 0: "forge-assistant-focus-root"},
                             id: "", scrollTop: 10, scrollLeft: 0};
            document.querySelector = (s) => (s === ".forge-assistant-focus-root" ? focused : null);
            shell.startDrag(press({pointerType: "touch"}), shell.nodes.panel);
            focused.scrollTop = 130;
            shell.holdPage(shell.drag);
            out.focus = [focused.style.overflow, scroller.style.overflow, locked(), focused.scrollTop];
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            out.focusReleased = [focused.style.overflow, scroller.style.overflow];
            document.querySelector = () => null;
            shell.startDrag(press({pointerType: "touch"}), shell.nodes.panel);
            shell.holdPage(shell.drag);
            shell.nodes.root.parentElement = null;
            shell.disposers = [];
            shell.stopMemory = () => {};
            shell.dispose();
            out.disposed = scroller.style.overflow;
            console.log(JSON.stringify(out));
        """, sources=("shell",))

        assert found["pressed"] == ["auto", [], True, False], "nothing is held at the press"
        assert found["held"] == [True, "hidden", "stable", ["html"], [[0, 0]], 0]
        assert found["again"] == [False, 1], "held once"
        assert found["released"] == ["auto", "", []], "put back as found"
        assert found["mouse"] == ["auto", [], True, False], "a mouse never pans"
        assert found["pen"] == ["auto", True] and found["penHeld"] == "hidden"
        assert found["cancelled"] == "auto"
        assert found["focus"] == ["hidden", "hidden", ["html", "div"], 10]
        assert found["focusReleased"] == ["", "auto"]
        assert found["disposed"] == "auto"

    def test_the_hold_hears_the_pages_scroll_and_not_a_boxs(self):
        """Heard on the document in the capture phase, so the page's own
        scroll (at the document) and the focused root's (at itself) both
        reach it; a box scrolling inside the page -- the transcript, the
        docked column -- is not the page moving. Nothing is heard after the
        drag, and the listener goes with it."""
        found = run(self.SHELL + self.HELD + """
            const added = [];
            const removed = [];
            let heard = null;
            document.addEventListener = (type, fn, options) => { added.push([type, options]); heard = fn; };
            document.removeEventListener = (type, fn, options) => { removed.push([type, options, fn === heard]); };
            shell.startDrag(press({pointerType: "touch"}), shell.nodes.launcher);
            heard({target: {nodeType: 1, nodeName: "DIV"}});
            const box = scroller.style.overflow;
            heard({target: document});
            const page = scroller.style.overflow;
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            heard({target: document});
            console.log(JSON.stringify({added, removed, box, page, after: scroller.style.overflow}));
        """, sources=("shell",))

        assert found["added"] == [["scroll", {"capture": True, "passive": True}]]
        assert found["box"] == "auto", "a box's scroll is not the page's"
        assert found["page"] == "hidden"
        assert found["after"] == "auto"
        assert found["removed"] == [["scroll", {"capture": True, "passive": True}, True]]

    def test_a_drag_moves_the_handle_by_transform_and_settles_it_by_position(self):
        """A box moved by `left` and `top` is laid out and painted again on
        every move -- in Gecko the whole panel, every frame. Dragged, the
        handle is moved by a transform on a layer of its own, and where it
        is let go is written once, as a position, by the placement."""
        found = run(self.SHELL + """
            const handle = shell.nodes.panel;
            let placements = 0;
            shell.placeNow = () => { placements += 1; };
            shell.startDrag(press(), handle);
            shell.moveDrag(press({clientX: 960, clientY: 541}));
            const first = [handle.style.transform, handle.style.willChange,
                           handle.style.left || "", handle.style.top || ""];
            // Inside the room: the panel starts against the right edge, and a
            // move past it is drawn cut (TestTheIntelligentDrag).
            shell.moveDrag(press({clientX: 930, clientY: 600}));
            const second = handle.style.transform;
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            console.log(JSON.stringify({first, second, placed: placements,
                                        after: [handle.style.transform, handle.style.willChange,
                                                handle.style.left || "", handle.style.top || ""]}));
        """, sources=("shell",))

        assert found["first"] == ["translate(10px, 21px)", "transform", "", ""]
        assert found["second"] == "translate(-20px, 80px)"
        assert found["after"] == ["", "", "", ""] and found["placed"] == 1

    def test_a_dragged_panel_shifts_the_docked_column_and_places_it_where_it_is_let_go(self):
        """The docked settings column travels with the panel by the panel's
        own transform (`Dock.shift`), and is placed again -- laid out once --
        where the panel is let go. Placed on every move, its guard measured
        every text box in it each time. The launcher's drag carries no
        column."""
        found = run(self.SHELL + """
            const shifts = [];
            let placements = 0;
            NS.dock = {shift(dx, dy) { shifts.push([dx, dy]); return true; },
                       place() { placements += 1; return true; },
                       release() { return true; },
                       available() { return true; }};
            shell.state.settingsDocked = true;
            shell.syncDock = NS.Shell.prototype.syncDock;
            shell.placeNow = NS.Shell.prototype.placeNow;
            shell.placePanel = () => {};
            shell.nodes.dock = {hidden: false,
                                getBoundingClientRect: () => ({left: 1, top: 2, width: 300, height: 400})};
            shell.startDrag(press(), shell.nodes.panel);
            // Inside the room: leftwards, the panel starting against the
            // right edge (a move past an edge cuts it and places the column
            // instead: TestTheIntelligentDrag).
            shell.moveDrag(press({clientX: 940, clientY: 540}));
            shell.moveDrag(press({clientX: 930, clientY: 550}));
            const during = placements;
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            const afterPanel = placements;
            shell.startDrag(press(), shell.nodes.launcher);
            shell.moveDrag(press({clientX: 960, clientY: 540}));
            shell.endDrag({pointerId: 1, type: "pointerup"}, false);
            console.log(JSON.stringify({shifts, during, afterPanel, placed: placements}));
        """, sources=("shell",))

        assert found["shifts"] == [[-10, 20], [-20, 30]]
        assert found["during"] == 0 and found["afterPanel"] == 1
        assert found["placed"] == 2, "the launcher's end places too, and shifts nothing"

    def test_a_drags_housekeeping_is_done_once(self):
        """What cannot change under a drag is read or written once: the
        safe-area insets (a computed style), the dragging class on the root,
        and the outline at the anchor the drag would snap to, drawn again
        only when that anchor changes. Four style writes a move on the ghost
        woke whatever watched the root, for the same box at the same corner."""
        found = run(self.SHELL + """
            element("forge-assistant-root");
            let styled = 0;
            const realStyle = globalThis.getComputedStyle;
            globalThis.getComputedStyle = (node) => { styled += 1; return realStyle(node); };
            let classed = 0;
            const rootClasses = shell.nodes.root.classList;
            const realAdd = rootClasses.add.bind(rootClasses);
            rootClasses.add = (name) => { if (name === "forge-assistant-dragging") classed += 1; realAdd(name); };
            shell.state.freeFloat = false;
            const oneDrag = (moves, far) => {
                styled = 0;
                classed = 0;
                shell.startDrag(press(), shell.nodes.panel);
                let ghostWrites = null;
                for (let i = 1; i <= moves; i += 1) {
                    shell.moveDrag(press({clientX: 950 + 8 * i, clientY: 520 + 8 * i}));
                    if (i === 1) {
                        ghostWrites = {count: 0};
                        shell.nodes.ghost.style = new Proxy(shell.nodes.ghost.style, {
                            set(target, key, value) { ghostWrites.count += 1; target[key] = value; return true; }});
                    }
                }
                const settled = ghostWrites.count;
                if (far) shell.moveDrag(press({clientX: 40, clientY: 40}));
                const out = {styled, classed, settled, moved: ghostWrites.count - settled,
                             anchor: shell.drag.anchor};
                shell.endDrag({pointerId: 1, type: "pointerup"}, false);
                return out;
            };
            console.log(JSON.stringify({three: oneDrag(3, false), thirty: oneDrag(30, false), far: oneDrag(30, true)}));
        """, sources=("shell",))

        three, thirty, far = found["three"], found["thirty"], found["far"]
        assert three["styled"] == thirty["styled"] <= 6, "the insets once a drag, not once a move"
        assert three["classed"] == thirty["classed"] == 1
        assert three["settled"] == thirty["settled"] == 0, "the ghost drawn once for one anchor"
        assert far["moved"] == 4 and far["anchor"] == "top-left", "and again where the anchor changed"

    def test_the_pan_blocker_is_on_the_handles_and_never_the_window(self):
        """A non-passive touchmove listener on the window makes every scroll
        of the page wait for the main thread, which a Gradio page can hold for
        a long moment. On the handles it costs only the touches that start
        there, which wait anyway. And the browser's own drag of a handle is
        refused where it would begin."""
        source = SHELL.read_text(encoding="utf-8")
        wiring = re.search(r"\[nodes\.launcher, nodes\.header\]\.forEach\(\(handle\) => \{(.*?)\n        \}\);",
                           source, re.S)
        assert wiring, "the two handles are wired together"
        assert re.search(r'this\.on\(handle, "touchmove", [^;]*\{passive: false\}\);',
                         wiring.group(1)), "a non-passive touchmove on each handle"
        assert re.search(r'this\.on\(handle, "dragstart", ', wiring.group(1))
        assert not re.search(r'this\.on\(window, "touch(move|start)"', source)


class TestTheHeaderIsOneRow:
    """Asked for: one row carrying Workspace, Focus, ⋯ and ✕, with the title
    gone. It was two rows, and above a collapsed conversation that was most of
    the panel. Then the words went too: Workspace and Chat are glyphs, Focus
    is three presses on the row's space, and the accordion heading under the
    row is the Chat glyph."""

    def test_the_row_carries_all_four_controls_and_no_title(self):
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            shell.settings = {label: "Forge Assistant", bubbleWidth: 80};
            shell.state = {conversationExpanded: false};
            shell.nodes = {root: {appendChild() {}}};
            shell.disposers = [];
            shell.menuHandle = {close() {}};
            shell.host = {registerMenu: () => () => undefined,
                          getActiveWorkspace: () => "tab_txt2img",
                          listWorkspaces: () => []};
            shell.place = () => undefined;
            shell.buildPanel();
            const header = shell.nodes.header;
            console.log(JSON.stringify({
                order: header.children.map((c) => c["aria-label"] || c.className),
                words: header.children.map((c) => c.textContent),
                title: shell.nodes.title === undefined,
                nav: shell.nodes.nav === undefined,
                focusButton: shell.nodes.focusToggle === undefined,
                heading: shell.nodes.heading === undefined,
                who: shell.nodes.who === undefined,
                chat: shell.nodes.chat["aria-expanded"],
                controls: shell.nodes.chat["aria-controls"],
                named: shell.nodes.panel["aria-label"],
            }));
        """, sources=("shell",))

        # Generate in WanGP is in the row on every tab and shown only on
        # WanGP's (test_assistant_generate_js); Generation settings likewise,
        # shown only on Txt2Img's (test_assistant_dock_js).
        assert found["order"] == ["Workspace", "Chat", "Generation settings", "More actions",
                                 "Generate in WanGP", "forge-assistant-grip",
                                 "Minimize the assistant"]
        # Glyphs, every one: nothing in the row is a word.
        assert all(len(word) <= 2 for word in found["words"]), found["words"]
        assert found["title"] is True
        assert found["nav"] is True
        assert found["focusButton"] is True, "three presses on the row do its job"
        assert found["heading"] is True and found["who"] is True, (
            "the accordion heading and the character · thread line are gone")
        assert found["chat"] == "false" and found["controls"] == "forge-assistant-conversation"
        assert found["named"] == "Forge Assistant", (
            "the panel keeps its name where a name is used")

    def test_the_grip_is_space_and_not_a_control(self):
        """It exists so there is something left to drag by, and it must not
        read as a button to anybody."""
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            shell.settings = {label: "Forge Assistant", bubbleWidth: 80};
            shell.state = {conversationExpanded: false};
            shell.nodes = {root: {appendChild() {}}};
            shell.disposers = [];
            shell.menuHandle = {close() {}};
            shell.host = {registerMenu: () => () => undefined,
                          getActiveWorkspace: () => "tab_txt2img",
                          listWorkspaces: () => []};
            shell.place = () => undefined;
            shell.buildPanel();
            console.log(JSON.stringify({
                tag: shell.nodes.grip.tagName,
                hidden: shell.nodes.grip.getAttribute("aria-hidden"),
                children: (shell.nodes.grip.children || []).map((node) => node.tagName),
            }));
        """, sources=("shell",))

        assert found["tag"] == "DIV"
        assert found["hidden"] == "true"
        # It carries the free-memory reading now, as text: a span, no control.
        assert found["children"] == ["SPAN"]

    def test_the_grip_can_take_the_rows_leftover_room(self):
        """It grows into the row's leftover room, and from a basis of nothing:
        with its content as the basis, the memory reading inside it was
        counted before the row wrapped, and a reading one digit wider put the
        close button on a second row (seen on the user's page under the Model
        Chain theme; `tests/test_theme_layout.py` renders it)."""
        css = (pathlib.Path(__file__).resolve().parent.parent
               / "style.css").read_text(encoding="utf-8")
        rule = css.split(".forge-assistant-grip {", 1)[1].split("}", 1)[0]

        assert "flex: 1 1 0%" in rule
        assert "flex: 1 1 auto" not in rule

    def test_the_rules_for_the_rows_that_went_are_gone_too(self):
        """Dead CSS that names a class nothing emits is the next person's
        wrong mental model of the panel."""
        css = (pathlib.Path(__file__).resolve().parent.parent
               / "style.css").read_text(encoding="utf-8")

        assert ".forge-assistant-title" not in css
        assert ".forge-assistant-nav {" not in css
        # The accordion heading, the character · thread line and the edit
        # strip in the composer went in the round after.
        assert ".forge-assistant-accordion" not in css
        assert ".forge-assistant-chevron" not in css
        assert ".forge-assistant-who" not in css
        assert ".forge-assistant-selector" not in css
        assert ".forge-assistant-edit-bar" not in css
        assert ".forge-assistant-editing" not in css
        # The button class the three menus share is still in use.
        assert ".forge-assistant-nav-button" in css


class TestGivingWayToAForeignDialog:
    """Reported in use: Mini Paint NEO's Send to WanGP popup could not be used
    with the assistant on screen. Its launcher sat on top of it, and in focus
    mode the focused workspace covered it outright.

    Both were stacking order -- that popup drew at `z-index: 60` against this
    extension's 1100 and 1200 -- and both are fixed in the extension that owns
    the number. What is left is the half only this side can do: a panel
    covering a dialog is still covering it, whatever the numbers say.
    """

    @staticmethod
    def shell(open_panel=True):
        return PICKER + """
            const shell = picker();
            shell.state.panelOpen = %s;
            shell.closedPanel = 0;
            shell.close = () => { shell.closedPanel += 1; shell.state.panelOpen = false; };
        """ % ("true" if open_panel else "false")

    def test_an_open_panel_puts_itself_away(self):
        found = run(self.shell() + """
            const yielded = shell.yieldTo({detail: {name: "intercept", open: true}});
            console.log(JSON.stringify({yielded, closed: shell.closedPanel,
                                        menu: shell.closed}));
        """, sources=("shell",))

        assert found["yielded"] is True
        assert found["closed"] == 1
        assert found["menu"] == 1, "a menu of ours over the dialog is the same problem"

    def test_the_dialog_closing_does_not_bring_it_back(self):
        """A panel that springs back over the page somebody has just returned
        to is the same complaint from the other end."""
        found = run(self.shell() + """
            shell.yieldTo({detail: {name: "intercept", open: true}});
            shell.showOpen = () => { shell.reopened = true; };
            shell.yieldTo({detail: {name: "intercept", open: false}});
            console.log(JSON.stringify({closed: shell.closedPanel,
                                        reopened: !!shell.reopened,
                                        open: shell.state.panelOpen}));
        """, sources=("shell",))

        assert found["closed"] == 1
        assert found["reopened"] is False
        assert found["open"] is False

    def test_a_dialog_giving_way_is_not_a_reason_to_put_the_panel_away(self):
        """The event is published in both directions, and only one of them is
        a request for room. Acting on the other closes the panel of somebody
        who has just dismissed a popup and gone back to what they were doing.
        """
        found = run(self.shell() + """
            const yielded = shell.yieldTo({detail: {name: "intercept", open: false}});
            console.log(JSON.stringify({yielded, closed: shell.closedPanel,
                                        open: shell.state.panelOpen}));
        """, sources=("shell",))

        assert found["yielded"] is False
        assert found["closed"] == 0
        assert found["open"] is True

    def test_a_panel_already_away_is_not_disturbed(self):
        found = run(self.shell(open_panel=False) + """
            const yielded = shell.yieldTo({detail: {name: "intercept", open: true}});
            console.log(JSON.stringify({yielded, closed: shell.closedPanel}));
        """, sources=("shell",))

        assert found["yielded"] is False
        assert found["closed"] == 0

    def test_focus_mode_is_left_alone(self):
        """The dialog draws above the focused workspace now, so there is
        nothing to leave -- and a workspace that emptied itself every time a
        popup opened would be worse than the bug."""
        found = run(self.shell() + """
            shell.focus.on = "tab_txt2img";
            shell.state.focusEnabled = true;
            shell.yieldTo({detail: {name: "intercept", open: true}});
            console.log(JSON.stringify({calls: shell.focus.calls,
                                        enabled: shell.state.focusEnabled}));
        """, sources=("shell",))

        assert found["calls"] == []
        assert found["enabled"] is True

    def test_it_listens_for_the_event_the_other_extension_publishes(self):
        """The name is a contract between two repositories. Mini Paint NEO
        dispatches it on `document` when its popup opens and closes; this is
        the half that hears it."""
        shell = SHELL.read_text(encoding="utf-8")

        assert '"minipaint:overlay"' in shell
        wiring = shell.split("Shell.prototype.wire = function", 1)[1] \
            .split("Shell.prototype", 1)[0]
        assert "FOREIGN_OVERLAY" in wiring and "yieldTo" in wiring

    def test_this_extension_stays_below_the_dialog_layer(self):
        """The mirror of Mini Paint NEO's own check. Its dialog sits at 2000
        so that it is above the focused workspace and the panel; if either of
        these ever climbed past it, the popup would go back under the page and
        the symptom would look like anything but a z-index."""
        import re

        css = (pathlib.Path(__file__).resolve().parent.parent
               / "style.css").read_text(encoding="utf-8")
        layers = [int(found) for found in
                  re.findall(r"--forge-assistant-(?:layer|workspace-layer):\s*(\d+)", css)]

        assert len(layers) == 2, layers
        for layer in layers:
            assert layer < 2000, (
                "a dialog another extension owns is drawn at 2000; this one has to "
                f"stay under it, and {layer} does not")


ROW = """
// A shell built far enough to draw the workspace row. `renderWorkspaces`
// reaches the host for the list and the selection, and pressing an entry goes
// through `close` and `switchWorkspace`, so all three are watched here rather
// than stubbed away.
function rowShell(workspaces, active) {
    const shell = Object.create(NS.Shell.prototype);
    shell.state = {panelOpen: true, conversationExpanded: false,
                   focusEnabled: false, focusWorkspaceId: null};
    shell.closed = 0;
    shell.switched = [];
    shell.close = () => { shell.closed += 1; };
    shell.switchWorkspace = (id) => { shell.switched.push(id); };
    shell.place = () => {};
    shell.nodes = {workspaces: document.createElement("div")};
    shell.nodes.workspaces.hidden = false;
    shell.host = {
        getActiveWorkspace: () => active,
        listWorkspaces: () => workspaces,
    };
    return shell;
}
const TABS = [
    {id: "tab_txt2img", label: "Txt2Img", available: true},
    {id: "tab_img2img", label: "Img2Img", available: true},
    {id: "tab_extras", label: "Extras", available: false},
];
"""


class TestTheCollapsedPanelIsARowOfWorkspaces:
    """Asked for: collapsed, the flyout was a header and nothing else. It now
    carries every workspace side by side, and a press both switches and puts
    the panel away."""

    def test_the_row_is_drawn_only_while_the_conversation_is_collapsed(self):
        """Expanded, the panel is the conversation and the picker in the
        header is how you move; the row would be duplicate chrome eating the
        transcript's height."""
        found = run(ROW + """
            const shell = rowShell(TABS, "tab_txt2img");
            shell.nodes.chat = document.createElement("button");
            shell.nodes.body = document.createElement("div");
            shell.nodes.panel = document.createElement("div");
            shell.nodes.picker = document.createElement("button");
            shell.nodes.menu = document.createElement("div");
            shell.nodes.menu.hidden = true;
            shell.nodes.menu.dataset.owner = "";
            const seen = [];
            [false, true].forEach((open) => {
                shell.state.conversationExpanded = open;
                shell.applyChat();
                seen.push({open, hidden: shell.nodes.workspaces.hidden,
                           drawn: shell.nodes.workspaces.children.length,
                           menuButton: shell.nodes.picker.hidden});
            });
            console.log(JSON.stringify({seen}));
        """, sources=("shell",))

        assert found["seen"] == [
            {"open": False, "hidden": False, "drawn": 3, "menuButton": True},
            {"open": True, "hidden": True, "drawn": 3, "menuButton": False},
        ], ("collapsed the strip is there and populated and the header's "
            "Workspace menu -- the same list, one press further away -- is "
            "not; expanded it is the other way round, and what the strip "
            "still holds is out of the accessibility tree rather than merely "
            "unpainted")

    def test_collapsing_closes_a_workspace_menu_that_is_open(self):
        """Its button is about to be hidden, and a menu whose button is gone
        cannot be dismissed by pressing that button again."""
        found = run(ROW + """
            const shell = rowShell(TABS, "tab_txt2img");
            shell.nodes.chat = document.createElement("button");
            shell.nodes.body = document.createElement("div");
            shell.nodes.panel = document.createElement("div");
            shell.nodes.picker = document.createElement("button");
            shell.nodes.menu = document.createElement("div");
            shell.closed = [];
            shell.closeMenu = () => { shell.closed.push(shell.nodes.menu.dataset.owner); };
            const seen = [];
            ["workspaces", "utilities"].forEach((which) => {
                shell.nodes.menu.dataset.owner = which;
                shell.state.conversationExpanded = false;
                shell.applyChat();
            });
            console.log(JSON.stringify({closed: shell.closed}));
        """, sources=("shell",))

        assert found["closed"] == ["workspaces"], (
            "only the one this replaces; the ⋯ menu's button is still there "
            "and closing it would be closing somebody's open menu for them")

    def test_every_workspace_gets_a_button_and_the_active_one_is_marked(self):
        found = run(ROW + """
            const shell = rowShell(TABS, "tab_img2img");
            shell.renderWorkspaces();
            const row = shell.nodes.workspaces;
            console.log(JSON.stringify({
                labels: row.children.map((c) => c.textContent),
                current: row.children.map((c) => c.getAttribute("aria-current")),
                disabled: row.children.map((c) => !!c.disabled),
                grouped: row.children.every((c) => c.type === "button"),
            }));
        """, sources=("shell",))

        assert found["labels"] == ["Txt2Img", "Img2Img", "Extras"]
        assert found["current"] == ["false", "true", "false"], (
            "the mark follows the host's selection, not the last press here")
        assert found["disabled"] == [False, False, True]
        assert found["grouped"] is True, (
            "inside a form a bare <button> submits it")

    def test_a_press_switches_and_puts_the_panel_away(self):
        """The ask was that it goes back to being a button after a choice, and
        the order matters: away first, so the page is not switching underneath
        a panel that is on its way out."""
        found = run(ROW + """
            const shell = rowShell(TABS, "tab_txt2img");
            shell.renderWorkspaces();
            const order = [];
            shell.close = () => order.push("close");
            shell.switchWorkspace = (id) => order.push("switch:" + id);
            shell.nodes.workspaces.children[1].handlers.click.forEach((fn) => fn());
            console.log(JSON.stringify({order}));
        """, sources=("shell",))

        assert found["order"] == ["close", "switch:tab_img2img"]

    def test_a_page_with_no_workspaces_says_so_rather_than_drawing_nothing(self):
        found = run(ROW + """
            const shell = rowShell([], "");
            shell.renderWorkspaces();
            const row = shell.nodes.workspaces;
            console.log(JSON.stringify({
                text: row.children.map((c) => c.textContent),
            }));
        """, sources=("shell",))

        assert found["text"] == ["No workspaces on this page."]

    def test_the_row_follows_a_switch_made_anywhere_else_on_the_page(self):
        """Pressing a tab in the page's own bar has to move the highlight
        here; the subscriber that redraws the header picker redraws this too."""
        shell = SHELL.read_text(encoding="utf-8")
        subscriber = shell.split("subscribeNavigation((active)", 1)[1] \
            .split("}));", 1)[0]

        assert "this.renderWorkspaces();" in subscriber, (
            "drawn once at collapse and never again, the highlight would sit "
            "on whichever tab was open when the panel folded")

    def test_the_panel_keeps_its_own_width_collapsed_or_not(self):
        """Grown to its contents the row reached most of the way across the
        screen on an installation with a dozen tabs -- a control covering the
        page it is a control for. The panel is a column in both states now and
        the strip scrolls inside it."""
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            shell.state = {panelOpen: true, panelWidth: 360, freeFloat: false,
                           panelAt: null, panelAnchor: "bottom-right"};
            shell.settings = {defaultAnchor: "bottom-right"};
            shell.placeMenu = () => {};
            const seen = [];
            [true, false].forEach((open) => {
                // A fresh panel each time. Reusing one lets the previous pass's
                // width stand in for a width this pass never wrote.
                const panel = document.createElement("div");
                shell.nodes = {root: document.createElement("div"), panel,
                               launcher: document.createElement("button")};
                shell.state.conversationExpanded = open;
                shell.placeNow();
                seen.push(panel.style.width);
            });
            console.log(JSON.stringify({seen}));
        """, sources=("shell",))

        assert found["seen"] == ["360px", "360px"]

    def test_the_strip_is_one_line_that_scrolls_rather_than_wrapping(self):
        css = (pathlib.Path(__file__).resolve().parent.parent
               / "style.css").read_text(encoding="utf-8")
        row = css.split(".forge-assistant-workspaces {", 1)[1].split("}", 1)[0]

        assert "flex-wrap: nowrap" in row, (
            "wrapped, a dozen tabs are six lines and the panel is a wall")
        assert "overflow-x: auto" in row, "and the rest has to stay reachable"
        assert "touch-action: pan-x" in row, (
            "touch pans natively; `startStrip` declines every pointer that is "
            "not a mouse on the strength of this")
        assert "overflow-y: hidden" in row
        assert "overscroll-behavior-x: contain" in row, (
            "a flick off the end must not become the browser's back gesture")

    def test_the_buttons_keep_their_size_instead_of_being_squeezed(self):
        """`flex: 0 0 auto` is the half of the scrolling that is easy to lose:
        shrinkable buttons fit twelve tabs into 360px by making every label
        unreadable, and nothing ever overflows to scroll."""
        css = (pathlib.Path(__file__).resolve().parent.parent
               / "style.css").read_text(encoding="utf-8")
        rule = css.split(".forge-assistant-workspace {", 1)[1].split("}", 1)[0]

        assert "flex: 0 0 auto" in rule
        assert "white-space: nowrap" in rule


class TestDraggingTheWorkspaceStrip:
    """Asked for: the strip stays the panel's width and you drag it sideways to
    reach the rest. Touch pans natively; a mouse has neither a swipe nor,
    without a scrollbar, anything to aim at -- so a mouse drags it."""

    @staticmethod
    def shell():
        return """
            const shell = Object.create(NS.Shell.prototype);
            const row = document.createElement("div");
            row.hidden = false;
            row.scrollLeft = 0;
            row.scrollWidth = 900;
            row.clientWidth = 340;
            row.setPointerCapture = () => { row.captured = true; };
            row.releasePointerCapture = () => { row.released = true; };
            shell.nodes = {workspaces: row};
            shell.strip = null;
            const press = (over) => ({pointerId: 1, button: 0, isPrimary: true,
                                     pointerType: "mouse", clientX: 100,
                                     ...(over || {})});
        """

    def test_a_drag_scrolls_the_strip_the_way_the_hand_goes(self):
        found = run(self.shell() + """
            shell.startStrip(press());
            shell.moveStrip(press({clientX: 40}));
            const dragged = row.scrollLeft;
            shell.endStrip(press({clientX: 40}), false);
            console.log(JSON.stringify({dragged, captured: !!row.captured,
                                        released: !!row.released,
                                        idle: shell.strip === null}));
        """, sources=("shell",))

        assert found["dragged"] == 60, (
            "drag left by 60 and the row behind the right edge comes in")
        assert found["captured"] is True, (
            "without capture the gesture dies the moment the pointer leaves "
            "the strip, which for a strip this short is immediately")
        assert found["released"] is True
        assert found["idle"] is True

    def test_a_press_that_barely_moved_is_a_press(self):
        """Six pixels is the threshold everything else here uses. Under it the
        strip must not move and the click must go through, or a tab would take
        two attempts on any hand that is not perfectly still."""
        found = run(self.shell() + """
            shell.startStrip(press());
            shell.moveStrip(press({clientX: 97}));
            const scrolled = row.scrollLeft;
            shell.endStrip(press({clientX: 97}), false);
            console.log(JSON.stringify({scrolled, suppress: shell.stripMoved}));
        """, sources=("shell",))

        assert found["scrolled"] == 0
        assert found["suppress"] is False

    def test_the_click_that_ends_a_real_drag_does_not_choose_a_tab(self):
        found = run(self.shell() + """
            shell.startStrip(press());
            shell.moveStrip(press({clientX: 40}));
            shell.endStrip(press({clientX: 40}), false);
            console.log(JSON.stringify({suppress: shell.stripMoved}));
        """, sources=("shell",))

        assert found["suppress"] is True

    def test_a_cancelled_gesture_suppresses_nothing(self):
        """`pointercancel` is the browser taking the gesture over -- the strip
        did not end anywhere, and there is no trailing click to swallow."""
        found = run(self.shell() + """
            shell.startStrip(press());
            shell.moveStrip(press({clientX: 40}));
            shell.endStrip(press({clientX: 40}), true);
            console.log(JSON.stringify({suppress: shell.stripMoved}));
        """, sources=("shell",))

        assert found["suppress"] is False

    def test_a_drag_that_ends_over_a_gap_does_not_eat_the_next_press(self):
        """Let go between two buttons and no click follows, so nothing
        consumes the flag. The next press clears it, or the tab after this one
        silently would not switch."""
        found = run(self.shell() + """
            shell.startStrip(press());
            shell.moveStrip(press({clientX: 40}));
            shell.endStrip(press({clientX: 40}), false);
            const stale = shell.stripMoved;
            shell.startStrip(press({pointerId: 2}));
            console.log(JSON.stringify({stale, cleared: shell.stripMoved}));
        """, sources=("shell",))

        assert found["stale"] is True
        assert found["cleared"] is False

    def test_touch_and_pen_are_left_to_the_browser(self):
        """`touch-action: pan-x` means the browser pans them and then cancels
        this pointer. Driving both fights the native gesture with a frame of
        lag."""
        found = run(self.shell() + """
            const seen = {};
            ["touch", "pen", "mouse"].forEach((kind) => {
                shell.strip = null;
                shell.startStrip(press({pointerType: kind}));
                seen[kind] = shell.strip !== null;
            });
            console.log(JSON.stringify(seen));
        """, sources=("shell",))

        assert found == {"touch": False, "pen": False, "mouse": True}

    def test_a_secondary_button_does_not_start_one(self):
        found = run(self.shell() + """
            shell.startStrip(press({button: 2}));
            const right = shell.strip === null;
            shell.startStrip(press({isPrimary: false}));
            const second = shell.strip === null;
            console.log(JSON.stringify({right, second}));
        """, sources=("shell",))

        assert found["right"] is True
        assert found["second"] is True

    def test_nothing_starts_while_the_strip_is_not_there(self):
        """Expanded, the row is hidden and the panel's own drag owns the
        pointer. A strip gesture starting under the conversation would scroll
        something nobody can see."""
        found = run(self.shell() + """
            row.hidden = true;
            shell.startStrip(press());
            console.log(JSON.stringify({idle: shell.strip === null}));
        """, sources=("shell",))

        assert found["idle"] is True

    def test_the_faded_edge_is_the_one_with_row_behind_it(self):
        found = run(self.shell() + """
            const seen = [];
            [[0, 900], [280, 900], [560, 900], [0, 340]].forEach(([at, wide]) => {
                row.scrollLeft = at;
                row.scrollWidth = wide;
                shell.markOverflow();
                seen.push(row.getAttribute("data-overflow"));
            });
            console.log(JSON.stringify({seen}));
        """, sources=("shell",))

        assert found["seen"] == ["end", "both", "start", "none"], (
            "at the left there is row to the right; in the middle both; at the "
            "right only behind; and when it all fits, neither")

    def test_the_stylesheet_fades_only_when_there_is_something_to_fade(self):
        css = (pathlib.Path(__file__).resolve().parent.parent
               / "style.css").read_text(encoding="utf-8")

        for side in ("end", "start", "both"):
            rule = css.split(
                f'.forge-assistant-workspaces[data-overflow="{side}"] {{',
                1)[1].split("}", 1)[0]
            # Spelled out, because "mask-image" alone is satisfied by the
            # vendor-prefixed line and would not notice the standard one going.
            assert "\n    mask-image:" in rule, side
            assert "\n    -webkit-mask-image:" in rule, side
        assert '[data-overflow="none"]' not in css, (
            "it all fits, so there is no mask at all -- a rule here would be a "
            "gradient over a row that ends where it looks like it ends")


class TestADrawerKeepsThePeekingBar:
    """Asked for: "I should be able to open extra networks in focus mode and
    be able to type / search, scroll, and investigate extra networks". With
    the bar hidden in focus mode, a drawer opened from the peeking bar went
    when the moment did, under the hand searching in it. A drawer that goes
    with the bar (the theme marks it `forge-assistant-focus-keep`) holds the
    bar for as long as it is drawn."""

    def kept(self, drawn):
        return """
            const drawer = {getClientRects: () => (DRAWN ? [{}] : []), contains: () => false,
                            matches: () => false};
            document.querySelectorAll = (selector) => (selector === ".forge-assistant-focus-keep" ? [drawer] : []);
        """.replace("DRAWN", "true" if drawn else "false")

    def test_an_open_drawer_holds_the_bar_and_a_closed_one_does_not(self):
        found = run(PICKER + PEEK + self.kept(True) + """
            const {shell} = peeking();
            shell.peekBar();
            fire();
            const held = {mode: shell.focus.barMode, timers: live().map((t) => t.ms)};
            console.log(JSON.stringify({held, asked: shell.peekHeld()}));
        """, sources=("shell",))

        assert found["held"] == {"mode": "peek", "timers": [4000]}, "the moment starts again"
        assert found["asked"] is True

    def test_a_drawer_not_drawn_lets_the_moment_end(self):
        found = run(PICKER + PEEK + self.kept(False) + """
            const {shell} = peeking();
            shell.peekBar();
            fire();
            console.log(JSON.stringify({asked: shell.peekHeld(), timers: live().length,
                                        modes: shell.focus.modes}));
        """, sources=("shell",))

        assert found["asked"] is False and found["timers"] == 0
        assert found["modes"][-1] == "hidden"


CONVERSATION_AT_END = """
function talking(options) {
    const shell = Object.create(NS.Shell.prototype);
    const transcript = Object.assign({scrollTop: 120, scrollHeight: 2400, clientHeight: 300}, options || {});
    shell.nodes = {transcript, jump: {hidden: false, textContent: ""}, input: {hidden: true, focus() {}},
                   menu: {hidden: true, dataset: {}}};
    shell.state = {conversationExpanded: true};
    shell.store = {check() {}, clearUnread() {}};
    shell.showOpen = (open) => { shell.state.panelOpen = open; };
    shell.applyChat = () => {};
    shell._save = () => {};
    shell.following = false;
    shell.lastScrollTop = 120;
    return {shell, transcript, jump: shell.nodes.jump};
}
"""


class TestTheConversationOpensAtItsLatest:
    """Asked for: "sometimes when i open conversation mode it is not at the
    most recent message by default. Lets fix this." Opening the panel, or
    showing the conversation with Chat, lands on the latest message and
    follows it again; a transcript drawn again after a time with no box --
    the panel put away, a menu or the docked settings in its place -- is put
    back at the end while it follows, because a reply that landed meanwhile
    could not be followed into a box with no height."""

    def test_opening_the_panel_follows_and_lands_at_the_end(self):
        found = run(CONVERSATION_AT_END + """
            const {shell, transcript, jump} = talking();
            shell.open();
            console.log(JSON.stringify({following: shell.following, top: transcript.scrollTop,
                                        jump: jump.hidden, open: shell.state.panelOpen}));
        """)

        assert found == {"following": True, "top": 2400, "jump": True, "open": True}

    def test_chat_showing_the_conversation_lands_at_the_end_and_folding_it_does_not(self):
        found = run(CONVERSATION_AT_END + """
            const {shell, transcript} = talking();
            shell.state.conversationExpanded = false;
            shell.toggleChat();
            const shown = {expanded: shell.state.conversationExpanded, following: shell.following,
                           top: transcript.scrollTop};
            shell.following = false;
            transcript.scrollTop = 500;
            shell.toggleChat();
            console.log(JSON.stringify({shown, folded: {expanded: shell.state.conversationExpanded,
                                                        following: shell.following, top: transcript.scrollTop}}));
        """)

        assert found["shown"] == {"expanded": True, "following": True, "top": 2400}
        assert found["folded"] == {"expanded": False, "following": False, "top": 500}

    def test_back_from_the_docked_settings_by_chat_lands_at_the_end(self):
        found = run(CONVERSATION_AT_END + """
            const {shell, transcript} = talking();
            shell.dockedNow = true;
            shell.currentWorkspace = () => "tab_txt2img";
            shell.setDocked = () => { shell.dockedNow = false; };
            shell.toggleChat();
            console.log(JSON.stringify({following: shell.following, top: transcript.scrollTop}));
        """)

        assert found == {"following": True, "top": 2400}

    def test_drawn_again_while_following_it_goes_to_the_end(self):
        found = run(CONVERSATION_AT_END + """
            const {shell, transcript} = talking({clientHeight: 0});
            shell.following = true;
            shell.transcriptShown();
            const hidden = transcript.scrollTop;
            transcript.clientHeight = 300;
            transcript.scrollHeight = 3100;
            shell.transcriptShown();
            const shown = transcript.scrollTop;
            console.log(JSON.stringify({hidden, shown}));
        """)

        assert found["hidden"] == 120, "no box, nothing to scroll"
        assert found["shown"] == 3100

    def test_any_change_of_size_while_following_goes_to_the_end_and_reading_moves_nothing(self):
        """2026-12-06: "It seems like a screen resize or window resize or some
        other actions cause it to lose the dock." A box already drawn that
        changes size -- the panel or the window resized, a phone turned, a
        message grown -- leaves the end below the fold, and nothing used to
        bring it back while the reader was docked."""
        found = run(CONVERSATION_AT_END + """
            const {shell, transcript} = talking({clientHeight: 300});
            shell.transcriptShown();                       // drawn, and observed
            shell.following = true;
            transcript.scrollTop = 2100;                   // the end, as it was
            transcript.clientHeight = 220;                 // ... and the box shrank
            shell.transcriptShown();
            const docked = transcript.scrollTop;
            shell.following = false;
            transcript.scrollTop = 700;
            transcript.clientHeight = 300;
            shell.transcriptShown();
            console.log(JSON.stringify({docked, reading: transcript.scrollTop}));
        """)

        assert found["docked"] == 2400
        assert found["reading"] == 700

    def test_drawn_again_while_reading_it_is_where_the_reader_was(self):
        found = run(CONVERSATION_AT_END + """
            const {shell, transcript, jump} = talking({clientHeight: 0});
            shell.lastScrollTop = 640;
            shell.settled = true;
            shell.transcriptShown();
            transcript.clientHeight = 300;
            transcript.scrollTop = 0;
            shell.transcriptShown();
            console.log(JSON.stringify({top: transcript.scrollTop, following: shell.following,
                                        jump: jump.hidden}));
        """)

        assert found == {"top": 640, "following": False, "jump": False}
