"""A function declared twice in one scope of a page script is the later one everywhere.

Each script in ``javascript/`` is one IIFE, and a second ``function name`` at its top
level replaces the first for every caller before any of them runs -- with nothing said.
On 2026-12-11 the Gallery's ``galleryTile(item, store, list)`` replaced the size of
Again's row's pictures, ``galleryTile(width, count)``, in ``forge_assistant_plus.js``,
and five checks of the row failed; the WanGP progress's ``clock`` had replaced the
full-screen player's in the same file since 2026-12-10, so the player's time lost its
hours. LLM Studio's script met the same in handoff 86 (a ``settle`` of the dock's).

Read by indentation: a script's top level is four spaces in, inside its IIFE.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted((ROOT / "javascript").glob("*.js"))
DECLARED = re.compile(r"^    function\s+([A-Za-z_$][\w$]*)\s*\(", re.MULTILINE)

# Found by this check and left as it was, outside the round that wrote it: Voice Chat's
# two `setText`, the later (without the first's guard on a missing root) the one every
# caller gets.
KNOWN = {("voice_chat.js", "setText")}


def twice(text):
    names = DECLARED.findall(text)
    return sorted({name for name in names if names.count(name) > 1})


def test_the_reading_finds_a_name_declared_twice():
    text = ("(function () {\n    function one() {}\n    function two(a) {\n        function one() {}\n"
            "    }\n    function one(b) {}\n})();\n")
    assert twice(text) == ["one"], "the nested one is another scope; the two at the top are one"


def test_no_page_script_declares_a_function_twice_at_its_top_level():
    assert SCRIPTS, "the page scripts were not found"
    found = {}
    for script in SCRIPTS:
        names = [name for name in twice(script.read_text(encoding="utf-8"))
                 if (script.name, name) not in KNOWN]
        if names:
            found[script.name] = names
    assert not found, "declared twice, so the later is the one every caller gets: %s" % found


def test_the_known_ones_are_still_there():
    """A known pair taken out of the list once it is fixed, so the list says what is true."""
    for script, name in KNOWN:
        assert name in twice((ROOT / "javascript" / script).read_text(encoding="utf-8")), (script, name)
