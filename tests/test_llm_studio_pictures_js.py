"""LLM Studio's strip over the composer, executed under node.

Python draws the pictures the next message carries over the composer
(``mc_llm_chat_panel._pictures_strip``), with a cross that names the hidden
button putting them out of view (2026-12-06: "make sure the image attachment is
always there visible so it does not get mistakenly attached"). The strip is
outside the Conversation pop-up, so ``javascript/llm_studio.js`` hears its press
on the document and presses the button it names -- and nothing else.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from test_llm_studio_context_js import PAGE, SCRIPT

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# The document's listeners recorded, before the script wires them.
RECORDING = """
const documentListeners = {};
document.addEventListener = (type, fn) => (documentListeners[type] ||= []).push(fn);
globalThis.window = globalThis;
"""

STRIP = """
const strip = page.appendChild(make("div", "mc-llm-chat-pictures"));
const box = strip.appendChild(make("div"));
const thumb = box.appendChild(make("img"));
const cross = box.appendChild(make("button"));
cross.setAttribute("data-mc-press", "mc-llm-chat-pictures-unsee");
const unseeHolder = page.appendChild(make("div", "mc-llm-chat-pictures-unsee"));
const unsee = unseeHolder.appendChild(make("button"));
const elsewhere = page.appendChild(make("button"));
elsewhere.setAttribute("data-mc-press", "mc-llm-chat-pictures-unsee");
for (const node of [strip, box, thumb, cross, elsewhere]) {
    node.closest = (selector) => {
        let at = node;
        while (at) {
            if (selector === "[data-mc-press]" && at.hasAttribute("data-mc-press")) return at;
            at = at.parentElement;
        }
        return null;
    };
}
const tap = (target) => {
    let prevented = false;
    (documentListeners.click || []).forEach((fn) => fn({target,
                                                         preventDefault() { prevented = true; }}));
    return prevented;
};
"""


def page(scenario: str):
    harness = (PAGE.replace("globalThis.window = globalThis;", RECORDING, 1)
               .replace("SOURCE", SCRIPT.read_text())
               .replace("READING_TEXT", json.dumps("4,401 / 8,192"))
               .replace("READING_STATE", json.dumps("ok"))
               .replace("SCENARIO", STRIP + scenario))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestTheStripsCross:
    def test_it_presses_the_button_it_names(self):
        found = page("""
            const prevented = tap(cross);
            console.log(JSON.stringify({clicks: unsee.clicks, prevented}));
        """)

        assert found == {"clicks": 1, "prevented": True}

    def test_a_press_elsewhere_on_the_strip_presses_nothing(self):
        found = page("""
            tap(thumb);
            console.log(JSON.stringify({clicks: unsee.clicks}));
        """)

        assert found == {"clicks": 0}

    def test_a_press_outside_the_strip_is_not_the_strip_s(self):
        """A `data-mc-press` elsewhere on the page is the pop-up's to hear, not this."""
        found = page("""
            tap(elsewhere);
            console.log(JSON.stringify({clicks: unsee.clicks}));
        """)

        assert found == {"clicks": 0}

    def test_it_is_heard_once_however_often_the_tab_is_wired(self):
        found = page("""
            loaded.forEach((fn) => fn());
            tap(cross);
            console.log(JSON.stringify({clicks: unsee.clicks}));
        """)

        assert found == {"clicks": 1}
