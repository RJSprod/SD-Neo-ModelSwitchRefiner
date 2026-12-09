"""A video from LLM Studio's paperclip, executed under node.

Asked on 2026-12-09: "enhance conversation mode with the ability to attach
video or reasonable length (maybe need a quick trimmer option)". The
composer's chip is Gradio's picture component, which would refuse a video, so
``javascript/llm_studio.js`` offers its file input videos as well, takes a
video picked there on the window's capture phase before Gradio hears of it,
has the trimmer (``mc_video_trimmer.js``) cut it, and hands the clip to Python
by its token over the paste bridge (``_attach_staged``). A picture picked there
is Gradio's, as it always was; the edit row's chip is offered pictures only.

The harness is the upload hold's (``tests/test_llm_studio_upload_hold_js.py``):
an event goes to the window's capture listeners first, then the target and its
ancestors, where Gradio's own listener on the input counts what Gradio heard.
The trimmer is a stand-in that records what it was opened with and answers what
the scenario tells it to.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from test_llm_studio_upload_hold_js import HARNESS, SCRIPT

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# Before the script loads: the trimmer, Forge's `updateInput`, and the paste
# bridge Python draws -- a hidden box and a hidden button.
PRELUDE = r"""
const opened = [];
const written = [];
let answer = Promise.resolve(null);
globalThis.mcVideoTrimmer = TRIMMER;
globalThis.updateInput = (field) => written.push(field.value);
const tokenHolder = page.appendChild(make("div", "mc-llm-chat-paste-token"));
const tokenBox = tokenHolder.appendChild(make("textarea"));
const nowHolder = page.appendChild(make("div", "mc-llm-chat-paste-now"));
const nowButton = nowHolder.appendChild(make("button"));
const bridge = {pressed: 0};
nowButton.addEventListener("click", () => { bridge.pressed += 1; });
// Gradio's own listener on each chip's input: what Gradio heard.
const heard = {composer: 0, editor: 0};
// A file input as the browser has it: its type a property too.
composer.input.type = "file";
editor.input.type = "file";
composer.input.setAttribute("accept", "image/*");
editor.input.setAttribute("accept", "image/*");
composer.input.addEventListener("change", () => { heard.composer += 1; });
editor.input.addEventListener("change", () => { heard.editor += 1; });
function pick(at, file) {
    at.input.files = [file];
    at.input.value = "C:\\fakepath\\" + file.name;
    return dispatch(at.input, {type: "change"});
}
const VIDEO = {name: "clip.mp4", type: "video/mp4", size: 1000};
const PICTURE = {name: "photo.png", type: "image/png", size: 1000};
async function settled() {
    for (let turn = 0; turn < 5; turn += 1) await Promise.resolve();
    advance(10);
}
"""

STAND_IN = r"""{
    open(what) { opened.push({name: what.name, file: what.file ? what.file.name : null}); return answer; },
    isVideo(file) { return /^video\//.test(file.type || ""); },
}"""


def page(scenario: str, trimmer: str = STAND_IN):
    prelude = PRELUDE.replace("TRIMMER", trimmer)
    harness = (HARNESS.replace("SOURCE", prelude + "\n" + SCRIPT.read_text())
               .replace("SCENARIO", scenario))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestTheChipIsOfferedVideos:
    def test_the_composers_input_takes_videos_as_well_and_the_edit_rows_does_not(self):
        found = page("""
            const first = composer.input.getAttribute("accept");
            // Wired again, as every update of the page wires it: said once.
            loaded.forEach((fn) => fn());
            console.log(JSON.stringify({first, again: composer.input.getAttribute("accept"),
                                        editor: editor.input.getAttribute("accept")}));
        """)

        assert found == {"first": "image/*,video/*", "again": "image/*,video/*", "editor": "image/*"}

    def test_an_input_gradio_drew_again_is_offered_them_at_the_press(self):
        found = page("""
            // Gradio draws the chip's input again with its own accept.
            composer.input.setAttribute("accept", "image/*");
            elements["mc-llm-chat-attach"] = page.appendChild(make("button", "mc-llm-chat-attach"));
            loaded.forEach((fn) => fn());
            composer.input.setAttribute("accept", "image/*");
            elements["mc-llm-chat-attach"].click();
            console.log(JSON.stringify({accept: composer.input.getAttribute("accept")}));
        """)

        assert found == {"accept": "image/*,video/*"}

    def test_an_input_with_no_accept_is_offered_pictures_and_videos(self):
        found = page("""
            composer.input.removeAttribute("accept");
            loaded.forEach((fn) => fn());
            console.log(JSON.stringify({accept: composer.input.getAttribute("accept")}));
        """)

        assert found == {"accept": "image/*,video/*"}

    def test_without_the_trimmer_the_chip_is_offered_pictures_only(self):
        found = page("""
            const picked = pick(composer, VIDEO);
            console.log(JSON.stringify({accept: composer.input.getAttribute("accept"),
                                        heard: heard.composer, stopped: picked.immediate}));
        """, trimmer="undefined")

        assert found == {"accept": "image/*", "heard": 1, "stopped": False}


class TestAVideoPicked:
    def test_is_cut_and_handed_to_python_by_its_token(self):
        found = page("""
            answer = Promise.resolve({token: "clip-1", name: "clip.mp4", video: {seconds: 20}});
            const picked = pick(composer, VIDEO);
            const before = {heard: heard.composer, value: composer.input.value, written: written.slice()};
            await settled();
            console.log(JSON.stringify({before, opened, written, pressed: bridge.pressed,
                                        box: tokenBox.value, said}));
        """)

        # Gradio's picture component never hears of it, and the input is
        # emptied so the same file can be picked again.
        assert found["before"] == {"heard": 0, "value": "", "written": []}
        assert found["opened"] == [{"name": "clip.mp4", "file": "clip.mp4"}]
        assert found["written"] == ["clip-1"]
        assert found["box"] == "clip-1"
        assert found["pressed"] == 1
        assert found["said"] == []

    def test_the_trimmer_is_told_whose_conversation_the_clip_goes_to(self):
        """By the thread on screen, which the library is asked about: a part its
        character watched before goes as what it wrote down about it."""
        found = page("""
            const transcript = page.appendChild(make("div", "mc-llm-chat-transcript"));
            const marker = transcript.appendChild(make("span"));
            marker.className = "mc-llm-meta";
            marker.setAttribute("data-mc-key", "t-42:abc123");
            pick(composer, VIDEO);
            await settled();
            console.log(JSON.stringify({opened}));
        """, trimmer=r"""{
            open(what) { opened.push({name: what.name, thread: what.thread}); return answer; },
            isVideo(file) { return /^video\//.test(file.type || ""); },
        }""")

        assert found["opened"] == [{"name": "clip.mp4", "thread": "t-42"}]

    def test_wired_twice_it_is_taken_once(self):
        found = page("""
            loaded.forEach((fn) => fn());
            loaded.forEach((fn) => fn());
            answer = Promise.resolve({token: "clip-1"});
            pick(composer, VIDEO);
            await settled();
            console.log(JSON.stringify({opened: opened.length, pressed: bridge.pressed}));
        """)

        assert found == {"opened": 1, "pressed": 1}

    def test_a_trimmer_put_away_attaches_nothing(self):
        found = page("""
            answer = Promise.resolve(null);
            pick(composer, VIDEO);
            await settled();
            console.log(JSON.stringify({opened: opened.length, written, pressed: bridge.pressed, said}));
        """)

        assert found == {"opened": 1, "written": [], "pressed": 0, "said": []}

    def test_a_refusal_is_said_on_the_status_line_and_in_the_log(self):
        found = page("""
            answer = Promise.resolve({refused: "Videos need ffmpeg. Install it from the Setup."});
            pick(composer, VIDEO);
            await settled();
            console.log(JSON.stringify({line: notice.textContent, kind: notice.className, written,
                                        pressed: bridge.pressed, said}));
        """)

        assert found == {"line": "Videos need ffmpeg. Install it from the Setup.",
                         "kind": "mc-llm-notice mc-llm-notice-warn", "written": [], "pressed": 0,
                         "said": [{"text": "Videos need ffmpeg. Install it from the Setup.", "kind": "warn",
                                   "where": "LLM Studio"}]}

    def test_a_trimmer_that_fails_says_so(self):
        found = page("""
            answer = Promise.reject(new Error("no"));
            pick(composer, VIDEO);
            await settled();
            console.log(JSON.stringify({line: notice.textContent, pressed: bridge.pressed}));
        """)

        assert found == {"line": "The video trimmer could not be opened. Reload the page.", "pressed": 0}

    @pytest.mark.parametrize("cut", ["remove", "no token"])
    def test_a_clip_with_nowhere_to_go_says_so(self, cut):
        found = page("""
            if (CUT === "remove") {
                tokenHolder.remove();
                delete elements["mc-llm-chat-paste-token"];
            }
            answer = Promise.resolve(CUT === "remove" ? {token: "clip-1"} : {name: "clip.mp4"});
            pick(composer, VIDEO);
            await settled();
            console.log(JSON.stringify({line: notice.textContent, pressed: bridge.pressed}));
        """.replace("CUT", json.dumps(cut)))

        assert found == {"line": "The clip was cut, but this page could not attach it. Reload the page "
                                 "and choose the video again.", "pressed": 0}


class TestWhatIsLeftToGradio:
    def test_a_picture_picked_is_gradios_as_it_always_was(self):
        found = page("""
            const picked = pick(composer, PICTURE);
            await settled();
            console.log(JSON.stringify({heard: heard.composer, stopped: picked.immediate,
                                        value: composer.input.value, opened: opened.length}))
        """)

        assert found == {"heard": 1, "stopped": False, "value": "C:\\fakepath\\photo.png", "opened": 0}

    def test_a_video_picked_in_the_edit_rows_chip_is_not_taken(self):
        """A message's video is kept through an edit of its words, never
        replaced by another: the edit row's chip is a picture's alone."""
        found = page("""
            const picked = pick(editor, VIDEO);
            await settled();
            console.log(JSON.stringify({heard: heard.editor, stopped: picked.immediate, opened: opened.length}));
        """)

        assert found == {"heard": 1, "stopped": False, "opened": 0}

    def test_a_change_that_is_no_files_input_is_left_alone(self):
        found = page("""
            const box = composer.chip.appendChild(make("input"));
            box.setAttribute("type", "text");
            box.type = "text";
            let heardText = 0;
            box.addEventListener("change", () => { heardText += 1; });
            box.files = [VIDEO];
            const changed = dispatch(box, {type: "change"});
            await settled();
            console.log(JSON.stringify({heardText, stopped: changed.immediate, opened: opened.length}));
        """)

        assert found == {"heardText": 1, "stopped": False, "opened": 0}

    def test_an_input_picked_with_no_file_is_left_alone(self):
        found = page("""
            composer.input.files = [];
            const changed = dispatch(composer.input, {type: "change"});
            await settled();
            console.log(JSON.stringify({heard: heard.composer, stopped: changed.immediate,
                                        opened: opened.length}));
        """)

        assert found == {"heard": 1, "stopped": False, "opened": 0}
