"""Enter is a new line in LLM Studio's Conversation, executed under node.

"for the input fields for the conversation view in llm studio, please make it
so enter is new line. i never want to send by pressing enter on this page. the
flyout menu can stay how it is." (2026-12-07)

Gradio 4.40 hears Enter in a text box as a ``keypress`` on the box
(Textbox.svelte's ``handle_keypress``): in a box declared one line tall Enter
submits, in a taller one Shift+Enter does, and either way the key is cancelled
so no line is broken. ``javascript/llm_studio.js`` stops that keypress on the
window's capture phase for the boxes words are written in -- the send box, the
edit row's, Start reply with's -- so Gradio never hears it and the browser
breaks the line; Ctrl/Cmd+Enter does what Enter did, as a click on the box's
button. Boxes of one line by intent keep Gradio's Enter, and so does every other
workspace. The server's half (no ``submit`` on those boxes) is
``tests/test_llm_studio_enter.py``; the edit dialog's is
``tests/test_message_editor_js.py``.

The harness is the upload hold's (``tests/test_llm_studio_upload_hold_js.py``):
a browser's dispatch -- the window's capture listeners, then the target and its
ancestors, where Gradio's own listener on a box counts every Enter it hears as
``gradio.heard`` and the ones it acts on as ``gradio.enter`` -- and a key whose
``keydown`` was cancelled sends no ``keypress``.
"""

from __future__ import annotations

from test_llm_studio_upload_hold_js import page

# A box of the page's own, drawn after the script was wired, with Gradio's
# listener on it -- and the script wired again, as every update wires it.
EXTRA = """
gradio.set = 0;
function box(holderId, tag, rows) {
    const holder = page.appendChild(make("div", holderId));
    const inner = holder.appendChild(make("div"));
    const field = inner.appendChild(make(tag));
    if (rows) field.setAttribute("rows", String(rows));
    field.addEventListener("keypress", (event) => {
        if (event.key !== "Enter") return;
        gradio.heard += 1;
        event.preventDefault();
        gradio.enter += 1;
    });
    return field;
}
function rewire() { loaded.forEach((fn) => fn()); }
const prevented = (k) => [k.down.defaultPrevented, k.press ? k.press.defaultPrevented : null];
"""


def run(scenario: str):
    return page(EXTRA + scenario)


class TestTheSendBox:
    def test_enter_is_a_new_line_and_sends_nothing(self):
        found = run("""
            const enter = key(composer.box, {key: "Enter"});
            console.log(JSON.stringify({prevented: prevented(enter), heard: gradio.heard,
                                        send: gradio.send}));
        """)

        assert found == {"prevented": [False, False], "heard": 0, "send": 0}

    def test_shift_and_alt_with_enter_are_new_lines_too(self):
        found = run("""
            const shift = key(composer.box, {key: "Enter", shiftKey: true});
            const alt = key(composer.box, {key: "Enter", altKey: true});
            console.log(JSON.stringify({shift: prevented(shift), alt: prevented(alt),
                                        heard: gradio.heard, send: gradio.send}));
        """)

        assert found == {"shift": [False, False], "alt": [False, False], "heard": 0,
                         "send": 0}

    def test_ctrl_or_cmd_enter_sends(self):
        """Pressing Send, which is the one way a message goes."""
        found = run("""
            const ctrl = key(composer.box, {key: "Enter", ctrlKey: true});
            const meta = key(composer.box, {key: "Enter", metaKey: true});
            console.log(JSON.stringify({ctrl: prevented(ctrl), meta: prevented(meta),
                                        send: gradio.send, heard: gradio.heard}));
        """)

        assert found == {"ctrl": [True, None], "meta": [True, None], "send": 2, "heard": 0}

    def test_another_key_is_gradio_s_as_ever(self):
        found = run("""
            let other = 0;
            composer.box.addEventListener("keypress", (event) => {
                if (event.key === "a") other += 1;
            });
            key(composer.box, {key: "a"});
            console.log(JSON.stringify({other}));
        """)

        assert found == {"other": 1}


class TestTheOtherBoxesWordsAreWrittenIn:
    def test_the_edit_row_s_box_breaks_the_line_on_shift_enter_and_saves_on_ctrl_enter(self):
        """Gradio submits a box two lines tall on Shift+Enter, and the edit
        row's has no submit, so the line break was swallowed."""
        found = run("""
            const shift = key(editor.box, {key: "Enter", shiftKey: true});
            const plain = key(editor.box, {key: "Enter"});
            const early = {save: gradio.save, heard: gradio.heard};
            key(editor.box, {key: "Enter", ctrlKey: true});
            console.log(JSON.stringify({shift: prevented(shift), plain: prevented(plain),
                                        early, save: gradio.save, send: gradio.send}));
        """)

        assert found == {"shift": [False, False], "plain": [False, False],
                         "early": {"save": 0, "heard": 0}, "save": 1, "send": 0}

    def test_start_reply_with_breaks_the_line_and_sets_on_ctrl_enter(self):
        """A start keeps its line breaks (the emotion's trap in CLAUDE.md);
        Enter set it until 2026-12-07."""
        found = run("""
            const start = row({box: "mc-llm-chat-start-text", send: "mc-llm-chat-start-set",
                               chip: "mc-llm-chat-start-chip"}, 1, "set");
            rewire();
            const plain = key(start.box, {key: "Enter"});
            const early = {set: gradio.set, heard: gradio.heard};
            const ctrl = key(start.box, {key: "Enter", ctrlKey: true});
            console.log(JSON.stringify({plain: prevented(plain), early, ctrl: prevented(ctrl),
                                        set: gradio.set}));
        """)

        assert found == {"plain": [False, False], "early": {"set": 0, "heard": 0},
                         "ctrl": [True, None], "set": 1}

    def test_escape_in_them_stops_nothing(self):
        """Neither has a Stop; Escape there is the page's own."""
        found = run("""
            const start = row({box: "mc-llm-chat-start-text", send: "mc-llm-chat-start-set",
                               chip: "mc-llm-chat-start-chip"}, 1, "set");
            rewire();
            const one = key(editor.box, {key: "Escape"});
            const two = key(start.box, {key: "Escape"});
            console.log(JSON.stringify({prevented: [one.down.defaultPrevented,
                                                    two.down.defaultPrevented],
                                        save: gradio.save, set: gradio.set}));
        """)

        assert found == {"prevented": [False, False], "save": 0, "set": 0}


class TestWhatKeepsGradiosEnter:
    def test_a_name_drawn_as_a_text_area_one_line_tall(self):
        """Gradio draws a box with its default ``max_lines`` as a text area, so
        a character's name and yours are text areas: a line break would end up
        in the name."""
        found = run("""
            const name = box("mc-llm-chat-name", "textarea", 1);
            const enter = key(name, {key: "Enter"});
            console.log(JSON.stringify({heard: gradio.heard, prevented: prevented(enter)}));
        """)

        assert found == {"heard": 1, "prevented": [False, True]}

    def test_a_one_line_input(self):
        """A thread's title, an emotion's line, the search: Enter is what they
        are for, and none of them sends a message."""
        found = run("""
            const title = box("mc-llm-chat-rename", "input", 0);
            title.setAttribute("type", "text");
            key(title, {key: "Enter"});
            console.log(JSON.stringify({heard: gradio.heard}));
        """)

        assert found == {"heard": 1}

    def test_another_workspace_s_composer(self):
        """The rule is the Conversation's: Prompt Studio's, MiniMax's and
        Krea's composers keep Gradio's keys."""
        found = run("""
            const intent = box("mc-llm-prompt-intent", "textarea", 1);
            const enter = key(intent, {key: "Enter"});
            console.log(JSON.stringify({heard: gradio.heard, prevented: prevented(enter)}));
        """)

        assert found == {"heard": 1, "prevented": [False, True]}


class TestWiring:
    def test_once_however_often_the_page_is_wired(self):
        found = run("""
            const before = windowListeners.filter((l) => l.type === "keypress").length;
            rewire();
            rewire();
            const after = windowListeners.filter((l) => l.type === "keypress").length;
            key(composer.box, {key: "Enter"});
            console.log(JSON.stringify({before, after, heard: gradio.heard}));
        """)

        assert found == {"before": 1, "after": 1, "heard": 0}

    def test_a_box_drawn_again_is_kept_from_gradio_too(self):
        """Gradio can draw a box's text area again; the rule asks at the key,
        not at the wiring."""
        found = run("""
            const holder = elements["mc-llm-chat-message"];
            holder.children = [];
            const fresh = holder.appendChild(make("textarea"));
            fresh.setAttribute("rows", "1");
            fresh.addEventListener("keypress", (event) => {
                if (event.key === "Enter") gradio.heard += 1;
            });
            const enter = key(fresh, {key: "Enter"});
            console.log(JSON.stringify({heard: gradio.heard, prevented: prevented(enter)}));
        """)

        assert found == {"heard": 0, "prevented": [False, False]}
