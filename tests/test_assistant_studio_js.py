"""The conversation in WanGP's studio, its pure parts, executed under node.

2026-12-08, of the studio Super Focused lays WanGP's page out as (Mini Paint
NEO's bridge 1.20.0): "I would like the ability, from this view, to set the
first frame, last frame, or reference image. Additionally, the prompt should
only take one image ... i should have option to select which (if any) are
used in the prompt to LLM." ``javascript/forge_assistant_studio.js`` draws
the conversation in the studio's room; what it makes of a reply for WanGP's
prompt, of the LoRA panel's trigger words and of the pictures Mini Paint's tab
lists is held here, and the store's idle look, which the studio keeps going
while it puts the panel away, beside them. What the module draws, and what its
presses do, are ``tests/test_assistant_studio_layout.py``'s, in Chromium.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile

from test_assistant_js import HARNESS, JAVASCRIPT, STORE, pytestmark  # noqa: F401

STUDIO = JAVASCRIPT / "forge_assistant_studio.js"


def run(scenario: str, sources=(STUDIO,)):
    body = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    harness = (HARNESS
               .replace("__VIEWPORT__", json.dumps({"offsetLeft": 0, "offsetTop": 0,
                                                    "width": 1280, "height": 800}))
               .replace("__INSETS__", "{}")
               .replace("__SOURCE__", body)
               .replace("__SCENARIO__", scenario))
    with tempfile.TemporaryDirectory() as room:
        entry = pathlib.Path(room) / "scenario.mjs"
        entry.write_text(harness, encoding="utf-8")
        result = subprocess.run(["node", str(entry)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestAReplyAsWanGPsPrompt:
    def test_it_is_put_on_one_line_because_wangp_reads_a_line_as_a_prompt(self):
        found = run("""
            console.log(JSON.stringify(NS.studio.promptOf(
                "A fox runs through snow.\\n\\nIt leaps over a log,\\n  landing softly.  ")));
        """)

        assert found == "A fox runs through snow. It leaps over a log, landing softly."

    def test_a_reply_that_is_one_fenced_block_or_one_quotation_is_taken_out_of_it(self):
        found = run("""
            const of = NS.studio.promptOf;
            console.log(JSON.stringify([
                of("```\\nA fox runs.\\nIt leaps.\\n```"),
                of("```text\\nA fox runs.\\n```"),
                of('"A fox runs."'),
                of("\\u201cA fox runs.\\u201d"),
                of('"A fox" and "a hare" run.'),
                of(""),
                of(null),
            ]));
        """)

        assert found == ["A fox runs. It leaps.", "A fox runs.", "A fox runs.", "A fox runs.",
                         '"A fox" and "a hare" run.', "", ""]

    def test_the_trigger_words_the_old_prompt_held_lead_the_new_one(self):
        """A trigger leads its prompt (the LoRA panel puts one at the start),
        and a reply written for the scene knows nothing of them: those the
        prompt it replaces held are kept, in the panel's order, and no
        others; one the reply has already is not said twice."""
        found = run("""
            const w = NS.studio.withTriggers;
            console.log(JSON.stringify([
                w("A fox runs.", "ohwx, a cat sits", ["ohwx", "zzz"]),
                w("A fox runs.", "zzz, ohwx, a cat", ["ohwx", "zzz"]),
                w("A fox runs.", "a cat", ["ohwx"]),
                w("ohwx fox runs.", "ohwx, a cat", ["ohwx"]),
                w("A fox runs.", "ohwxy, a cat", ["ohwx"]),
                w("A fox runs.", "OHWX, a cat", ["ohwx"]),
                w("A fox runs.", "", []),
            ]));
        """)

        assert found == ["ohwx, A fox runs.", "ohwx, zzz, A fox runs.", "A fox runs.",
                         "ohwx fox runs.", "A fox runs.", "ohwx, A fox runs.", "A fox runs."]

    def test_the_trigger_words_are_read_off_the_lora_panels_bar_once_each(self):
        found = run("""
            const chip = (word) => ({getAttribute: (name) => name === "data-word" ? word : null});
            const doc = {querySelectorAll: (selector) => selector === ".lb-triggers [data-word]"
                ? [chip("ohwx"), chip(" zzz "), chip("ohwx"), chip("")] : []};
            console.log(JSON.stringify([NS.studio.triggerWords(doc), NS.studio.triggerWords(null)]));
        """)

        assert found == [["ohwx", "zzz"], []]


class TestWanGPsPictures:
    def test_each_picture_is_named_by_its_kind_and_its_place_among_that_kinds(self):
        """The choice kept in the browser names a picture the way its label
        counts it, so "Reference 2" is still Reference 2 when the list is
        read again; anything not a frame or a reference, or without an
        address, is no choice at all."""
        found = run("""
            console.log(JSON.stringify(NS.studio.picturesFrom([
                {kind: "first", label: "First frame", src: "a"},
                {kind: "last", label: "Last frame", src: "b"},
                {kind: "reference", label: "Reference 1", src: "c"},
                {kind: "reference", label: "Reference 2", src: "d"},
                {kind: "video", label: "Control", src: "e"},
                {kind: "first", label: "First frame", src: ""},
                null,
            ]).map((p) => [p.choice, p.label, p.src])));
        """)

        assert found == [["first:0", "First frame", "a"], ["last:0", "Last frame", "b"],
                         ["reference:0", "Reference 1", "c"], ["reference:1", "Reference 2", "d"]]

    def test_a_pictures_file_is_named_by_its_address_or_by_what_it_was(self):
        found = run("""
            const name = NS.studio.pictureName;
            console.log(JSON.stringify([
                name({kind: "first", src: "/wan2gp/gradio_api/file=C%3A%5Ctmp%5Cgradio%5Cstart.png"}),
                name({kind: "last", src: "/wan2gp/gradio_api/file=/tmp/gradio/abc/end.webp?x=1"}),
                name({kind: "reference", src: "data:image/gif;base64,R0lGOD#g2n0"}),
                name({kind: "last", src: "blob:https://host/123"}),
            ]));
        """)

        assert found == ["start.png", "end.webp", "wangp-reference.png", "wangp-last-frame.png"]


class TestTheStoreLooksWhileTheStudioShows:
    def test_the_idle_look_goes_on_while_the_studio_shows_the_conversation(self):
        """Super Focused puts the panel away and the store looked now and then
        only while the panel was on screen; the studio is the conversation on
        screen too, and the two say so apart, so neither takes back the
        other's word."""
        found = run("""
            const store = new NS.Store();
            store.ready = true;
            store.asleep = false;
            const seen = [];
            const note = (what) => seen.push([what, !!store._lookTimer, store.onScreen()]);
            store.setShown(false);
            note("panel away");
            store.setStudioShown(true);
            note("studio shows");
            store.setShown(false);
            note("panel away again");
            store.setStudioShown(false);
            note("studio gone");
            store.setShown(true);
            note("panel shown");
            console.log(JSON.stringify(seen));
        """, sources=(STORE, STUDIO))

        assert found == [["panel away", False, False], ["studio shows", True, True],
                         ["panel away again", True, True], ["studio gone", False, False],
                         ["panel shown", True, True]]
