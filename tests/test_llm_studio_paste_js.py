"""A picture or a video pasted into LLM Studio's send box, executed under node.

Asked on 2026-12-11: "i need the ability to copy and paste files into the reply box if
they have accepted file types". ``javascript/llm_studio.js`` hears a paste on the window's
capture phase and asks the Forge Assistant's ``pastedFiles`` what it carries (its own
reading is ``tests/test_plus_loras_js.py``'s): a picture is handed to the box's chip --
set on Gradio's file input and its change sent, which Gradio's upload hears -- and a video
goes to the trimmer, as one picked with the paperclip does. The edit row's box takes
pictures alone, as its chip does. Whether Gradio's own upload takes a file handed to it
that way is ``tests/test_llm_studio_paste_live.py``'s, on a real page.

The harness is the paperclip's video tests' (``tests/test_llm_studio_video_js.py``), with
a stand-in of ``pastedFiles`` that records which box asked and whether videos were
offered, and a ``DataTransfer`` the node harness lacks.
"""

from __future__ import annotations

import pytest

from test_llm_studio_video_js import page as video_page

PASTE = r"""
const asks = [];
globalThis.DataTransfer = function () {
    if (globalThis.refuseTransfer) throw new Error("no DataTransfer here");
    const list = [];
    this.items = {add: (file) => list.push(file)};
    this.files = list;
};
globalThis.forgeAssistant = {pastedFiles(event, box, options) {
    asks.push({box: box === composer.box ? "composer" : box === editor.box ? "editor" : "other",
               videos: !!(options && options.videos)});
    const files = (event.clipboardData.files || []).filter((file) => /^image\/(png|jpeg|webp)$/.test(file.type)
        || (options && options.videos && /^video\//.test(file.type)));
    if (files.length) event.preventDefault();
    return files;
}};
for (const at of [composer, editor]) at.input.dispatchEvent = (event) => dispatch(at.input, {type: event.type});
const paste = (target, files) => dispatch(target, {type: "paste", clipboardData: {files}});
// The status line's own notice, as Python draws it.
const statusLine = () => [notice.className, notice.textContent];
"""


def page(scenario: str, trimmer=None):
    if trimmer is None:
        return video_page(PASTE + scenario)
    return video_page(PASTE + scenario, trimmer=trimmer)


class TestAPictureIsPasted:
    def test_into_the_send_box_it_goes_into_its_chip_as_gradio_hears_a_pick(self):
        found = page("""
            const pasted = paste(composer.box, [PICTURE]);
            console.log(JSON.stringify({files: (composer.input.files || []).map((f) => f.name),
                                        heard: heard.composer, taken: pasted.defaultPrevented,
                                        opened, asks}));
        """)

        assert found == {"files": ["photo.png"], "heard": 1, "taken": True, "opened": [],
                         "asks": [{"box": "composer", "videos": True}]}

    def test_into_the_edit_rows_box_it_goes_into_the_rows_chip_and_videos_are_not_offered(self):
        found = page("""
            const pasted = paste(editor.box, [PICTURE]);
            console.log(JSON.stringify({files: (editor.input.files || []).map((f) => f.name),
                                        heard: heard.editor, composer: heard.composer, asks}));
        """)

        assert found == {"files": ["photo.png"], "heard": 1, "composer": 0,
                         "asks": [{"box": "editor", "videos": False}]}

    def test_of_several_the_first_is_attached_and_the_line_says_so(self):
        found = page("""
            const second = Object.assign({}, PICTURE, {name: "second.png"});
            paste(composer.box, [PICTURE, second]);
            console.log(JSON.stringify({files: composer.input.files.map((f) => f.name), notice: statusLine(),
                                        said}));
        """)

        assert found["files"] == ["photo.png"]
        assert found["notice"] == ["mc-llm-notice mc-llm-notice-info",
                                   "A message here takes one picture: the first one you pasted is attached."]
        # A note, not a warning: nothing in the log.
        assert found["said"] == []

    def test_a_browser_that_cannot_hand_it_over_says_so(self):
        found = page("""
            globalThis.refuseTransfer = true;
            paste(composer.box, [PICTURE]);
            console.log(JSON.stringify({heard: heard.composer, notice: statusLine(), said}));
        """)

        text = "This browser cannot attach a pasted picture. Use the paperclip."
        assert found["heard"] == 0
        assert found["notice"] == ["mc-llm-notice mc-llm-notice-warn", text]
        assert found["said"] == [{"text": text, "kind": "warn", "where": "LLM Studio"}]

    def test_a_chip_with_no_file_input_says_so(self):
        found = page("""
            composer.input.remove();
            paste(composer.box, [PICTURE]);
            console.log(JSON.stringify({notice: statusLine(), said: said.map((one) => one.text)}));
        """)

        text = "The picture could not be attached here. Use the paperclip."
        assert found == {"notice": ["mc-llm-notice mc-llm-notice-warn", text], "said": [text]}


class TestAVideoIsPasted:
    def test_into_the_send_box_it_is_cut_and_the_chip_never_hears_of_it(self):
        found = page("""
            answer = Promise.resolve({token: "clip-1", name: "clip.mp4", video: {seconds: 20}});
            const before = statusLine();
            const pasted = paste(composer.box, [VIDEO]);
            const heardThen = heard.composer;
            await settled();
            console.log(JSON.stringify({opened, heard: heardThen, taken: pasted.defaultPrevented,
                                        box: tokenBox.value, pressed: bridge.pressed,
                                        line: JSON.stringify(statusLine()) === JSON.stringify(before)}));
        """)

        # A video alone says nothing: there was nothing to leave out.
        assert found == {"opened": [{"name": "clip.mp4", "file": "clip.mp4"}], "heard": 0, "taken": True,
                         "box": "clip-1", "pressed": 1, "line": True}

    def test_with_pictures_the_video_alone_is_cut_and_the_line_says_so(self):
        found = page("""
            answer = Promise.resolve({token: "clip-1", name: "clip.mp4", video: {seconds: 20}});
            paste(composer.box, [PICTURE, VIDEO]);
            const heardThen = heard.composer;
            const line = statusLine();
            await settled();
            console.log(JSON.stringify({opened, heard: heardThen, line, box: tokenBox.value, said}));
        """)

        assert found["opened"] == [{"name": "clip.mp4", "file": "clip.mp4"}]
        assert found["heard"] == 0 and found["box"] == "clip-1"
        # As the panel says it, a note and nothing in the log.
        assert found["line"] == ["mc-llm-notice mc-llm-notice-info",
                                 "A video goes alone in its message, so only the video was taken."]
        assert found["said"] == []

    def test_into_the_edit_rows_box_it_is_left_alone(self):
        found = page("""
            const pasted = paste(editor.box, [VIDEO]);
            console.log(JSON.stringify({opened, heard: heard.editor, taken: pasted.defaultPrevented}));
        """)

        assert found == {"opened": [], "heard": 0, "taken": False}

    def test_without_the_trimmer_only_pictures_are_offered(self):
        found = page("""
            const pasted = paste(composer.box, [VIDEO]);
            console.log(JSON.stringify({asks, taken: pasted.defaultPrevented, heard: heard.composer}));
        """, trimmer="undefined")

        assert found == {"asks": [{"box": "composer", "videos": False}], "taken": False, "heard": 0}


class TestAnyOtherPaste:
    def test_words_alone_are_the_boxs_own(self):
        found = page("""
            const pasted = paste(composer.box, []);
            console.log(JSON.stringify({taken: pasted.defaultPrevented, heard: heard.composer}));
        """)

        assert found == {"taken": False, "heard": 0}

    @pytest.mark.parametrize("where", ["another box", "a text field"])
    def test_a_paste_anywhere_else_is_not_read(self, where):
        found = page(f"""
            const other = page.appendChild(make({"'textarea'" if where == "another box" else "'input'"}));
            paste(other, [PICTURE]);
            console.log(JSON.stringify({{asks, heard: heard.composer}}));
        """)

        assert found == {"asks": [], "heard": 0}

    def test_without_the_assistants_reading_a_paste_is_left_alone(self):
        found = page("""
            delete globalThis.forgeAssistant;
            const pasted = paste(composer.box, [PICTURE]);
            console.log(JSON.stringify({taken: pasted.defaultPrevented, heard: heard.composer}));
        """)

        assert found == {"taken": False, "heard": 0}
