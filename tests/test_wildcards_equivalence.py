"""The engine draws what Dynamic Prompts 0.31.0 drew -- in the library's own words.

``tests/fixtures/wildcards_dp031.json`` was written by ``tools/make_wildcards_fixture.py``
with the real ``dynamicprompts`` 0.31.0, the version the sd-dynamic-prompts extension
pins, driven the way that extension drives it at its defaults: a wildcard manager that
drops a file's repeats and sorts its lines, no shuffle, and picture ``i`` of a batch
from ``random.Random(seed + i)``. The fixture holds the folder too, byte for byte --
CRLF, a byte-order mark, bytes that are not UTF-8, folders, a hidden folder, a line
that names its own file, globs -- and every draw the library made from it.

This rebuilds the folder in ``tmp_path`` and asks :meth:`mc_wildcards.Library.fill`
for the same batches. A template holding a comment is the one place the two are not
compared letter for letter: the library deletes a comment's words itself, with the
white space around them, and this engine leaves the comment for Forge's own *Remove
Comments from Prompts*, which runs after every extension's script. Those are compared
as the model is handed them -- Forge's removal applied to both, white space read as a
tokenizer reads it.

To make the fixture again: ``tools/make_wildcards_fixture.py`` says how.
"""

from __future__ import annotations

import base64
import json
import random
import re
from pathlib import Path

import pytest

import mc_wildcards

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wildcards_dp031.json"
RECORDED = json.loads(FIXTURE.read_text(encoding="utf-8"))
TEMPLATES = list(dict.fromkeys(case["template"] for case in RECORDED["cases"]))


def forge(text: str) -> str:
    """What reaches the text encoder of a prompt holding comments: Forge Neo's
    *Remove Comments from Prompts* (``processing_scripts/comments.py``), then white
    space as a tokenizer reads it."""
    text = re.sub(r"\/\*.*?\*\/", "", text, flags=re.DOTALL)
    text = re.sub(r"[^\S\n]*(\#|\/\/).*", "", text)
    return re.sub(r"\s+", " ", text).strip()


def build(root: Path) -> Path:
    for entry in RECORDED["files"]:
        path = root / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if "text" in entry:
            path.write_bytes(entry["text"].encode("utf-8"))
        else:
            path.write_bytes(base64.b64decode(entry["base64"]))
    return root


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = build(tmp_path / "wildcards")
    monkeypatch.setattr(mc_wildcards, "FOLDER", root)
    mc_wildcards.refresh()
    yield root
    mc_wildcards.refresh()


class TestTheFixture:
    def test_it_is_the_librarys_word_and_large_enough_to_mean_something(self):
        assert RECORDED["library"] == "dynamicprompts 0.31.0"
        prompts = [prompt for case in RECORDED["cases"] for prompt in case["prompts"]]
        assert len(prompts) >= 300
        # The library drew: a batch is not its template handed back, and seeds pick
        # different lines (a fixture of one answer would pass a constant engine).
        drawn = [case for case in RECORDED["cases"] if "__" in case["template"]
                 and case["prompts"] != [case["template"]] * case["count"]]
        assert len(drawn) >= 100
        assert len({tuple(case["prompts"]) for case in RECORDED["cases"]}) >= 100

    def test_its_folder_holds_the_cases_that_matter(self):
        paths = {entry["path"] for entry in RECORDED["files"]}
        raw = {entry["path"]: base64.b64decode(entry["base64"]) for entry in RECORDED["files"]
               if "base64" in entry}
        assert b"\r\n" in raw["shade.txt"]
        assert raw["bom.txt"].startswith("﻿".encode("utf-8"))
        assert b"\xff" in raw["bad.txt"]
        assert ".hidden/secret.txt" in paths and "deep/er/kangles.txt" in paths
        assert any(case["comments"] for case in RECORDED["cases"])


@pytest.mark.parametrize("template", TEMPLATES, ids=[f"t{n}" for n in range(len(TEMPLATES))])
def test_every_batch_draws_what_the_library_drew(folder, template):
    library = mc_wildcards.Library()
    for case in RECORDED["cases"]:
        if case["template"] != template:
            continue
        seeds = [case["seed"] + index for index in range(case["count"])]
        mine = library.fill([template] * case["count"], seeds)
        if case["comments"]:
            assert [forge(text) for text in mine] == [forge(text) for text in case["prompts"]], \
                (case["seed"], mine, case["prompts"])
        else:
            assert mine == case["prompts"], (case["seed"], mine, case["prompts"])


def test_one_library_for_a_run_draws_as_a_new_one_for_each_picture(folder):
    """A run reads the folder once (one Library); that changes nothing a picture
    draws, because every picture's draws come from its own seed."""
    shared = mc_wildcards.Library()
    for case in RECORDED["cases"][:40]:
        for index in range(case["count"]):
            seed = case["seed"] + index
            alone = mc_wildcards.Library().expand(case["template"], random.Random(seed))
            assert shared.expand(case["template"], random.Random(seed)) == alone


def test_a_line_written_more_than_once_is_drawn_as_one(folder):
    """weather.txt says sun three times; the library drew from it as from one sun,
    and so does the engine: repeating a line does not weight it."""
    assert mc_wildcards.values("weather").count("sun") == 1
    assert mc_wildcards.values("weather") == sorted(set(mc_wildcards.values("weather")))
