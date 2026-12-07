"""The Forge Assistant's half of the conversation's text sizes, executed under node.

2026-12-06: "I should be able to not only resize the text in the conversation,
but resize the text in the input field i use to send. If i type something that
is long the input field should grow as it wraps text ... Also need to add the
attached image to the edit pop up when i edit a message i previously sent with
an image."

The panel's ⋯ menu gains Text size in its Panel group: two sliders drawn by
``javascript/mc_text_size.js`` -- Messages and Typing -- kept for the panel in
this browser, each a custom property on the panel's root. The send box grows a
line at a time from its own line height, to eight lines or a third of the window
and no further. And Edit hands the message editor the message's picture,
fetched with the page's key as the bubble's is, and the typing size.
"""

from __future__ import annotations

from pathlib import Path

from test_assistant_js import run

SIZES = (Path(__file__).resolve().parent.parent / "javascript" / "mc_text_size.js").read_text(
    encoding="utf-8")

HARNESS = """
const store = {};
globalThis.localStorage = {
    getItem: (key) => (key in store ? store[key] : null),
    setItem: (key, value) => { store[key] = String(value); },
    removeItem: (key) => { delete store[key]; },
};
""" + SIZES + """
const made = (tag) => document.createElement(tag);
const shell = Object.create(NS.Shell.prototype);
shell.state = {panelOpen: true, conversationExpanded: true};
shell.disposers = [];
shell.host = {listUtilities: () => [], getActiveWorkspace: () => "tab_txt2img"};
const menu = made("div");
menu.hidden = true;
Object.defineProperty(menu, "innerHTML", {get: () => "", set: () => { menu.children = []; }});
const root = made("div");
const input = made("textarea");
input.scrollHeight = 40;
shell.nodes = {menu, root, input, picker: made("button"), utilities: made("button"),
               transcript: made("div")};
shell.place = () => {};
shell.menuHandle = {};
shell.store = {snapshot: () => ({selection: {character: "Ada", thread: "t1"}})};
const press = (item) => (item.handlers.click || []).forEach((fn) => fn({}));
const labels = () => menu.children.map((c) => c.textContent);
const sizes = () => ({messages: root.style.getPropertyValue("--forge-assistant-message-size"),
                      typing: root.style.getPropertyValue("--forge-assistant-typing-size")});
"""


def scenario(body: str) -> dict:
    return run(HARNESS + body, sources=("shell",))


class TestTheMenuEntry:
    def test_text_size_is_in_the_panel_group_and_says_what_is_set(self):
        found = scenario("""
            const first = shell.textSizeItem();
            window.mcTextSize.keep("panel", "messages", 20);
            const second = shell.textSizeItem();
            const items = shell.utilityItems().map((i) => i.textContent);
            console.log(JSON.stringify({
                said: [first.children.map((c) => c.textContent), second.children.map((c) => c.textContent)],
                role: first.getAttribute("role"), popup: first.getAttribute("aria-haspopup"),
                disabled: first.disabled,
                after: items[items.indexOf("Panel") + 1].slice(0, 9),
            }));
        """)

        assert found["said"][0] == ["Messages default · Typing default"]
        assert found["said"][1] == ["Messages 20 px · Typing default"]
        assert found["role"] == "menuitem" and found["popup"] == "menu"
        assert found["disabled"] is False
        assert found["after"] == "Text size", "first in the Panel group"

    def test_without_the_sizes_script_it_is_there_and_greyed(self):
        found = scenario("""
            delete window.mcTextSize;
            const item = shell.textSizeItem();
            console.log(JSON.stringify({disabled: item.disabled, said: item.children.length,
                                        sub: shell.textSizeItems().length}));
        """)

        assert found == {"disabled": True, "said": 0, "sub": 2}

    def test_it_opens_a_submenu_of_the_two_sliders(self):
        found = scenario("""
            press(shell.textSizeItem());
            const group = menu.children[2];
            console.log(JSON.stringify({
                which: menu.dataset.which, labels: labels().slice(0, 2),
                classes: [group.className, group.classList.contains("forge-assistant-text-sizes")],
                rows: group.children.filter((c) => c.className === "mc-text-size-row")
                    .map((r) => r.dataset.kind),
                last: labels()[labels().length - 1],
            }));
        """)

        assert found["which"] == "text-size"
        assert found["labels"] == ["‹ Back", "Text size"]
        assert found["classes"] == ["mc-text-size", True]
        assert found["rows"] == ["messages", "typing"]
        assert found["last"] == "Cancel"


class TestTheSizes:
    def test_a_slider_says_its_size_on_the_panel_s_root(self):
        found = scenario("""
            let grown = 0;
            shell.grow = () => { grown += 1; };
            const group = shell.textSizeItems()[2];
            const [messages, typing] = group.children.filter((c) => c.className === "mc-text-size-row")
                .map((row) => row.children.find((c) => c.className === "mc-text-size-range"));
            messages.value = "22";
            messages.handlers.input.forEach((fn) => fn({}));
            const one = Object.assign(sizes(), {grown});
            typing.value = "19";
            typing.handlers.input.forEach((fn) => fn({}));
            const two = Object.assign(sizes(), {grown});
            shell.applyTextSize("messages", 0);
            console.log(JSON.stringify({one, two, three: sizes(), store}));
        """)

        assert found["one"] == {"messages": "22px", "typing": "", "grown": 0}
        assert found["two"] == {"messages": "22px", "typing": "19px", "grown": 1}, \
            "a new typing size is a new height for the box"
        assert found["three"]["messages"] == ""
        assert found["store"] == {"mc-text-size:panel:messages": "22",
                                  "mc-text-size:panel:typing": "19"}

    def test_the_sizes_kept_are_put_on_when_the_panel_is_built(self):
        found = scenario("""
            store["mc-text-size:panel:typing"] = "24";
            store["mc-text-size:llm-studio:messages"] = "30";
            shell.applyTextSizes();
            console.log(JSON.stringify(sizes()));
        """)

        assert found == {"messages": "", "typing": "24px"}, "the panel's own, not LLM Studio's"

    def test_a_panel_built_carries_them_from_the_start(self):
        """Built, not only asked: a reload draws the panel at the sizes this
        browser keeps before anything is pressed."""
        found = scenario("""
            store["mc-text-size:panel:messages"] = "26";
            const built = Object.create(NS.Shell.prototype);
            built.settings = {label: "Forge Assistant", bubbleWidth: 80};
            built.state = {conversationExpanded: false};
            const builtRoot = made("div");
            built.nodes = {root: builtRoot};
            built.disposers = [];
            built.host = {registerMenu: () => () => undefined,
                          getActiveWorkspace: () => "tab_txt2img", listWorkspaces: () => []};
            built.place = () => undefined;
            built.buildPanel();
            console.log(JSON.stringify({
                messages: builtRoot.style.getPropertyValue("--forge-assistant-message-size"),
                typing: builtRoot.style.getPropertyValue("--forge-assistant-typing-size")}));
        """)

        assert found == {"messages": "26px", "typing": ""}

    def test_the_bubble_and_the_box_read_them_over_the_settings_page_s_size(self):
        css = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")

        assert ("font-size: var(--forge-assistant-message-size, var(--forge-assistant-text, "
                "inherit));") in css.split(".forge-assistant-bubble {", 1)[1].split("}", 1)[0]
        box = css.split(".forge-assistant-input {", 1)[1].split("}", 1)[0]
        # And at the page's own size never under 16 pixels, as LLM Studio's
        # send box (2026-12-07): a phone zooms the page for a smaller box.
        assert ("font-size: var(--forge-assistant-typing-size, var(--forge-assistant-text, "
                "max(16px, 1em)));") in box
        assert "line-height: 1.4;" in box, "the script grows the box from a stated line height"


class TestTheBoxGrows:
    def grow(self, line: str, height: int, content: int) -> dict:
        return scenario(f"""
            globalThis.getComputedStyle = () => ({{fontSize: "20px", lineHeight: {line!r},
                                                   getPropertyValue: () => ""}});
            globalThis.innerHeight = {height};
            input.scrollHeight = {content};
            shell.grow();
            console.log(JSON.stringify({{height: input.style.height,
                                         overflow: input.style.overflowY}}));
        """)

    def test_it_takes_its_words_height_while_they_fit(self):
        assert self.grow("28px", 900, 90) == {"height": "90px", "overflow": "hidden"}

    def test_eight_lines_of_its_own_size_and_then_it_scrolls(self):
        assert self.grow("28px", 2000, 5000) == {"height": str(28 * 8 + 12) + "px",
                                                 "overflow": "auto"}

    def test_never_more_than_a_third_of_the_window(self):
        assert self.grow("28px", 500, 5000) == {"height": str(round(500 * 0.35)) + "px",
                                                "overflow": "auto"}

    def test_a_line_height_the_browser_calls_normal_is_read_from_the_size(self):
        assert self.grow("normal", 2000, 5000)["height"] == str(round(20 * 1.4 * 8 + 12)) + "px"

    def test_its_own_padding_and_border_are_counted(self):
        """The rounded field of 2026-12-07 has more padding than the twelve
        pixels once counted for padding and border together: eight lines are
        eight lines of words and the box's own frame, and the box is as tall
        as its words and its border -- its height is the border box's."""
        found = scenario("""
            globalThis.getComputedStyle = () => ({fontSize: "20px", lineHeight: "28px",
                paddingTop: "8px", paddingBottom: "8px",
                borderTopWidth: "1px", borderBottomWidth: "1px",
                getPropertyValue: () => ""});
            globalThis.innerHeight = 2000;
            input.scrollHeight = 5000;
            shell.grow();
            const full = {height: input.style.height, overflow: input.style.overflowY};
            input.scrollHeight = 28 * 8 + 16;
            shell.grow();
            const eight = {height: input.style.height, overflow: input.style.overflowY};
            input.scrollHeight = 28 + 16;
            shell.grow();
            console.log(JSON.stringify({full, eight, one: input.style.height}));
        """)

        assert found["full"] == {"height": str(28 * 8 + 18) + "px", "overflow": "auto"}
        assert found["eight"] == {"height": str(28 * 8 + 18) + "px", "overflow": "hidden"}, \
            "eight lines fit without a scroll bar"
        assert found["one"] == str(28 + 18) + "px"


EDIT = """
const opened = [];
window.mcMessageEditor = {open(options) { opened.push(options); return true; },
                          isOpen: () => false};
NS.conversationKey = (character, thread) => character + "/" + thread;
shell.markEditTarget = () => {};
const fetched = [];
shell.store = {
    snapshot: () => ({selection: {character: "Ada", thread: "t1"},
                      conversation: {conversation: {character: "Ada"}}}),
    picture(url) { fetched.push(url); return Promise.resolve("blob:" + url); },
};
"""


class TestTheEditPopUp:
    def test_edit_hands_over_the_message_s_picture_and_the_typing_size(self):
        found = scenario(EDIT + """
            window.mcTextSize.keep("panel", "typing", 21);
            shell.startEdit({index: 2, role: "user", active: 0, text: "the words",
                             attachment: {url: "/p/c", available: true}}, 7);
            const options = opened[0];
            const before = fetched.slice();
            options.picture.load().then((address) => console.log(JSON.stringify({
                text: options.text, size: options.textSize, alt: options.picture.alt,
                before, address, fetched})));
        """)

        assert found["text"] == "the words" and found["size"] == 21
        assert found["alt"] == "This message’s picture"
        assert found["before"] == [], "fetched only when the dialog asks"
        assert found["address"] == "blob:/p/c" and found["fetched"] == ["/p/c"]

    def test_a_message_without_one_has_none_and_a_gone_one_says_so(self):
        found = scenario(EDIT + """
            shell.startEdit({index: 1, role: "assistant", active: 0, text: "reply",
                             attachment: null}, 7);
            shell.editing = null;
            shell.startEdit({index: 2, role: "user", active: 0, text: "mine",
                             attachment: {url: "/p/c", available: false}}, 7);
            console.log(JSON.stringify({none: opened[0].picture, gone: opened[1].picture,
                                        size: opened[0].textSize}));
        """)

        assert found["none"] is None
        assert found["gone"] == {"missing": True, "alt": "This message’s picture"}
        assert found["size"] == 0, "the page's own size when none is chosen"
