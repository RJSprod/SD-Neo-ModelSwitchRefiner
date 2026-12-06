"""Every page script's red and amber lines reach ``mcShown`` -- and so the log.

The user, 2026-12-06: "i need all errors in logs. it flashes some red text but
you don't see it in logs?" ``javascript/mc_shown.js`` posts what it is handed
to the journal (``tests/test_log_shown_js.py``); these hold that each script
that draws a red or amber line on its own hands it over as it draws it, says
where, hands nothing else, and draws the line whatever the log does. Each runs
the real script in the harness its own tests use. The sheet's lines are held
in Chromium (``tests/test_sheet_layout.py``, ``TestItsRedLinesAreLogged``).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from test_assistant_js import JAVASCRIPT, run as assistant
from test_voice_box_js import run as voice_box
from test_voice_chat_js import DEFAULTS as VOICE_CHAT_DEFAULTS, run as voice_chat

HEAR = """
const heard = [];
window.mcShown = {
    say: (text, kind, where) => { heard.push({text, kind, where}); return true; },
    caught: (what, error, where) => { heard.push({what, where, message: error && error.message}); return true; },
};
"""


class TestTheForgeAssistant:
    def test_its_status_lines_red_and_amber_are_handed_over_and_the_rest_are_not(self):
        found = assistant(HEAR + """
            const shell = Object.create(NS.Shell.prototype);
            shell.nodes = {status: {dataset: {}, textContent: ""}};
            shell.say("Ready.", "info");
            shell.say("Your message was not sent. Press Send to try again.", "error");
            shell.say("Dictation is not available on this page.", "warn");
            shell.say("Updating cache…", "updating");
            const drawn = shell.nodes.status.textContent;
            window.mcShown = {say() { throw new Error("the log is gone"); }};
            shell.say("It broke.", "error");
            console.log(JSON.stringify({heard, drawn, after: shell.nodes.status.textContent}));
        """)

        assert found["heard"] == [
            {"text": "Your message was not sent. Press Send to try again.", "kind": "error",
             "where": "the Forge Assistant"},
            {"text": "Dictation is not available on this page.", "kind": "warn",
             "where": "the Forge Assistant"},
        ]
        assert found["drawn"] == "Updating cache…"
        assert found["after"] == "It broke.", "a log that throws never keeps the line off the panel"

    def test_a_view_that_throws_is_handed_over_as_well_as_put_on_the_console(self):
        found = assistant(HEAR + """
            const consoled = [];
            console.error = (...args) => consoled.push(String(args[0]));
            const store = new NS.Store();
            store.subscribeState(() => { throw new TypeError("row is null"); });
            store.announce();
            console.log(JSON.stringify({heard, consoled}));
        """, sources=("store",))

        assert found["heard"] == [{"what": "A view of the Forge Assistant failed to render",
                                   "where": "the Forge Assistant", "message": "row is null"}] * 2
        assert found["consoled"] == ["Forge Assistant: a view failed to render"] * 2

    def test_the_character_editors_note_tells_the_sheet_red_from_amber(self):
        """The sheet logs what it is told is a failure, at the level it is told."""
        found = assistant("""
            const said = [];
            const sheet = {say: (text, failure) => said.push([text, failure]), message: {dataset: {}}};
            const note = NS.systemEditor.Editor.prototype.note;
            note.call({sheet}, "The override was not saved.", "error");
            note.call({sheet}, "Not saved yet.", "warn");
            note.call({sheet}, "Saved.", "info");
            note.call({sheet}, "", undefined);
            console.log(JSON.stringify({said}));
        """, sources=("system",))

        assert found["said"] == [["The override was not saved.", "error"], ["Not saved yet.", "warn"],
                                 ["Saved.", False], ["", False]]

    def test_the_message_editors_red_note_is_handed_over_and_never_the_message(self):
        found = assistant(HEAR + """
            const editor = window.mcMessageEditor;
            editor.open({title: "Edit your message", text: "my private words",
                         done() { return {ok: false, message: "That message changed in another window."}; },
                         cancel() {}});
            const it = editor.editor();
            it.note("That message changed in another window.", "error");
            it.note("Saving…", "info");
            it.note("", "warn");
            console.log(JSON.stringify({heard, note: it.controls.note.textContent}));
        """, sources=("editor",))

        assert found["heard"] == [{"text": "That message changed in another window.", "kind": "error",
                                   "where": "the message editor"}]
        assert "my private words" not in json.dumps(found["heard"])


class TestTheVoicePages:
    def test_the_voice_boxs_amber_line_is_handed_over_and_a_plain_one_is_not(self):
        found = voice_box(HEAR + """
            await flush();
            globalThis.getSelection = () => ({selectAllChildren() {}});
            const lane = find(".mc-voice-box-lane");
            lane.click();
            navigator.clipboard = {writeText() { return Promise.resolve(); }};
            press("Copy", lane);
            await flush();
            const plain = heard.length;
            navigator.clipboard = {writeText() { return Promise.reject(new Error("NotAllowedError")); }};
            press("Copy", lane);
            await flush();
            report({heard, plain});
        """)

        assert found["plain"] == 0
        assert found["heard"] == [{
            "text": "The browser would not copy it, so the infotext is selected: copy it from there.",
            "kind": "warn", "where": "the Voice Box"}]

    def test_voice_chats_amber_line_is_handed_over_without_the_microphones_name(self):
        answers = json.loads(VOICE_CHAT_DEFAULTS["ANSWERS"])
        answers["voice/stt"] = {"json": {"ok": False, "error": "No speech was detected."}}
        found = voice_chat(HEAR + """
            await hold(900, 16000, 0.3);
            console.log(JSON.stringify(report({heard})));
        """, ANSWERS=json.dumps(answers), SAMPLE_RATE="16000", TRACK_RATE="8000",
            TRACK_LABEL='"Jabra Elite (Bluetooth)"')

        assert "Jabra Elite" in found["status"], "the page still names it"
        assert found["heard"] == [{"text": "No speech was detected. (recorded from a Bluetooth microphone)",
                                   "kind": "warn", "where": "Voice Chat"}]


def attempt_of(script: str) -> str:
    """A script's ``attempt``, as written in it: the helper every step of its
    wiring runs through."""
    source = (JAVASCRIPT / script).read_text(encoding="utf-8")
    found = re.search(r"\n    function attempt\(what, run\) \{\n.*?\n    \}\n", source, re.DOTALL)
    assert found, script + " has no attempt helper"
    return found.group(0)


@pytest.mark.parametrize("script, said, where", [
    ("llm_studio.js", "LLM Studio could not wire the composers", "LLM Studio"),
    ("model_chain_theme.js", "The Model Chain theme could not wire the composers", "the Model Chain theme"),
])
def test_a_step_that_failed_to_wire_is_handed_over_as_well_as_put_on_the_console(script, said, where):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    harness = "const window = globalThis;\n" + HEAR + """
        const consoled = [];
        console.error = (...args) => consoled.push(String(args[0]));
        """ + attempt_of(script) + """
        attempt("wire the composers", () => { throw new TypeError("composer is null"); });
        attempt("wire the rest", () => {});
        window.mcShown = {caught() { throw new Error("the log is gone"); }};
        attempt("wire the composers", () => { throw new TypeError("composer is null"); });
        console.log(JSON.stringify({heard, consoled}));
    """
    result = subprocess.run(["node", "--input-type=module"], input=harness, capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    found = json.loads(result.stdout.strip().splitlines()[-1])

    assert found["heard"] == [{"what": said, "where": where, "message": "composer is null"}]
    assert len(found["consoled"]) == 2, "the console has every one, the log as well"
