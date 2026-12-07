"""Enter in LLM Studio's Conversation, executed under node.

Enter sends. It was a new line in every box of the Conversation for one day
(2026-12-07, "for the input fields for the conversation view in llm studio,
please make it so enter is new line"), and sends again at the user's word the
same day: "Actually, let's restore pressing enter to send. I want to undo that
change". So nothing of the page's stands between Gradio and an Enter: Gradio
4.40 hears Enter in a text box as a ``keypress`` on the box (Textbox.svelte's
``handle_keypress``), and in a box declared one line tall -- the send box, the
edit row's, Start reply with's -- Enter submits and Shift+Enter breaks the line.
What the page adds is Ctrl/Cmd+Enter, which presses the box's button -- Send,
Save, Set -- and goes no further, because Forge's script.js presses the tab's
Generate on it from the document; and Escape, which stops a reply from the send
box and is Cancel in the edit row's box, the editor since the same day ("lets
remove that edit pop up ... edits take place in the normal prompt input
field"). The server's half (``submit`` bound on those boxes) is
``tests/test_llm_studio_enter.py``; the edit row's own is in
``tests/test_llm_studio_js.py``.

The harness is the upload hold's (``tests/test_llm_studio_upload_hold_js.py``):
a browser's dispatch -- the window's capture listeners, then the target and its
ancestors, where Gradio's own listener on a box counts every Enter it hears as
``gradio.heard`` and the ones it submits as ``gradio.enter`` -- and a key whose
``keydown`` was cancelled sends no ``keypress``.
"""

from __future__ import annotations

from test_llm_studio_upload_hold_js import page

# A box of the page's own, drawn after the script was wired, with Gradio's
# listener on it -- and the script wired again, as every update wires it.
# `forge` counts what reaches Forge's own Ctrl+Enter listener on the document.
EXTRA = """
gradio.set = 0;
gradio.cancel = 0;
let forge = 0;
document.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) forge += 1;
});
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
const cancelHolder = page.appendChild(make("div", "mc-llm-chat-edit-cancel"));
const cancelButton = cancelHolder.appendChild(make("button"));
cancelButton.addEventListener("click", () => { gradio.cancel += 1; });
const start = row({box: "mc-llm-chat-start-text", send: "mc-llm-chat-start-set",
                   chip: "mc-llm-chat-start-chip"}, 1, "set");
rewire();
"""


def run(scenario: str):
    return page(EXTRA + scenario)


class TestTheSendBox:
    def test_enter_sends(self):
        """Gradio's: a box one line tall submits on Enter, which the server
        binds to the reply, as Send."""
        found = run("""
            const enter = key(composer.box, {key: "Enter"});
            console.log(JSON.stringify({prevented: prevented(enter), heard: gradio.heard,
                                        enter: gradio.enter}));
        """)

        assert found == {"prevented": [False, True], "heard": 1, "enter": 1}

    def test_shift_enter_is_a_new_line(self):
        found = run("""
            const shift = key(composer.box, {key: "Enter", shiftKey: true});
            console.log(JSON.stringify({shift: prevented(shift), heard: gradio.heard,
                                        enter: gradio.enter, send: gradio.send}));
        """)

        assert found == {"shift": [False, False], "heard": 1, "enter": 0, "send": 0}

    def test_ctrl_or_cmd_enter_presses_send_and_goes_no_further(self):
        """A click on Send, so a picture on its way is waited for; and Forge's
        own Ctrl+Enter, which would press the tab's Generate, never hears it."""
        found = run("""
            const ctrl = key(composer.box, {key: "Enter", ctrlKey: true});
            const meta = key(composer.box, {key: "Enter", metaKey: true});
            console.log(JSON.stringify({ctrl: prevented(ctrl), meta: prevented(meta),
                                        send: gradio.send, heard: gradio.heard, forge}));
        """)

        assert found == {"ctrl": [True, None], "meta": [True, None], "send": 2, "heard": 0,
                         "forge": 0}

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


class TestTheEditRowsBox:
    """The editor since 2026-12-07, with the send box's keys."""

    def test_enter_saves(self):
        found = run("""
            const enter = key(editor.box, {key: "Enter"});
            console.log(JSON.stringify({prevented: prevented(enter), enter: gradio.enter}));
        """)

        assert found == {"prevented": [False, True], "enter": 1}

    def test_shift_enter_is_a_new_line(self):
        found = run("""
            const shift = key(editor.box, {key: "Enter", shiftKey: true});
            console.log(JSON.stringify({shift: prevented(shift), enter: gradio.enter,
                                        save: gradio.save}));
        """)

        assert found == {"shift": [False, False], "enter": 0, "save": 0}

    def test_ctrl_enter_presses_save_and_goes_no_further(self):
        found = run("""
            const ctrl = key(editor.box, {key: "Enter", ctrlKey: true});
            console.log(JSON.stringify({ctrl: prevented(ctrl), save: gradio.save,
                                        send: gradio.send, heard: gradio.heard, forge}));
        """)

        assert found == {"ctrl": [True, None], "save": 1, "send": 0, "heard": 0, "forge": 0}

    def test_escape_is_cancel(self):
        """As it was in the message editor's dialog the row stands in for."""
        found = run("""
            const escape = key(editor.box, {key: "Escape"});
            console.log(JSON.stringify({prevented: escape.down.defaultPrevented,
                                        stopped: escape.down.stopped,
                                        cancel: gradio.cancel, save: gradio.save}));
        """)

        assert found == {"prevented": True, "stopped": True, "cancel": 1, "save": 0}

    def test_an_escape_that_ends_a_composition_gives_up_nothing(self):
        """An input method's Escape is the composition's."""
        found = run("""
            const one = key(editor.box, {key: "Escape", isComposing: true});
            const two = key(editor.box, {key: "Escape", keyCode: 229});
            console.log(JSON.stringify({prevented: [one.down.defaultPrevented,
                                                    two.down.defaultPrevented],
                                        cancel: gradio.cancel}));
        """)

        assert found == {"prevented": [False, False], "cancel": 0}


class TestStartReplyWith:
    def test_enter_sets_and_shift_enter_keeps_a_line_break(self):
        """A start keeps its line breaks (the emotion's trap in CLAUDE.md)."""
        found = run("""
            const plain = key(start.box, {key: "Enter"});
            const shift = key(start.box, {key: "Enter", shiftKey: true});
            console.log(JSON.stringify({plain: prevented(plain), shift: prevented(shift),
                                        enter: gradio.enter}));
        """)

        assert found == {"plain": [False, True], "shift": [False, False], "enter": 1}

    def test_ctrl_enter_presses_set_and_goes_no_further(self):
        found = run("""
            const ctrl = key(start.box, {key: "Enter", ctrlKey: true});
            console.log(JSON.stringify({ctrl: prevented(ctrl), set: gradio.set, forge}));
        """)

        assert found == {"ctrl": [True, None], "set": 1, "forge": 0}

    def test_escape_there_is_the_page_s_own(self):
        """No Stop and no Cancel: nothing is pressed and the key goes on."""
        found = run("""
            const escape = key(start.box, {key: "Escape"});
            console.log(JSON.stringify({prevented: escape.down.defaultPrevented,
                                        cancel: gradio.cancel, set: gradio.set}));
        """)

        assert found == {"prevented": False, "cancel": 0, "set": 0}


class TestNothingKeepsEnterFromGradio:
    """The day's new line is gone, and nothing of it is left on the page."""

    def test_no_keypress_listener_of_the_page_s_takes_enter(self):
        """The upload hold's is the one on the window, and it takes an Enter
        only while a picture is on its way."""
        found = run("""
            rewire();
            const presses = windowListeners.filter((l) => l.type === "keypress").length;
            const fresh = box("mc-llm-chat-name", "textarea", 1);
            key(fresh, {key: "Enter"});
            key(composer.box, {key: "Enter"});
            console.log(JSON.stringify({presses, heard: gradio.heard}));
        """)

        assert found == {"presses": 1, "heard": 2}

    def test_another_workspace_s_composer_is_gradio_s_too(self):
        found = run("""
            const intent = box("mc-llm-prompt-intent", "textarea", 1);
            const enter = key(intent, {key: "Enter"});
            console.log(JSON.stringify({heard: gradio.heard, prevented: prevented(enter)}));
        """)

        assert found == {"heard": 1, "prevented": [False, True]}
