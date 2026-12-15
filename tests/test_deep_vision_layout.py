"""``@deepvision.layout`` with a macro named: the layout the reply writes is the macro's
prompt, run as written (2026-12-15: "My goal here, is to take the layout of image one,
and create a BBOX layout with character from image 2" -- the macro ran from the
message's words instead)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_deep_vision as deep
import mc_plus
import mc_plus_jobs as jobs
from test_llm_deep_vision import candidate
from test_plus_jobs import TAG, data, key, macro  # noqa: F401  (fixtures)

LAYOUT = {"caption": "a knight in a misty forest", "background": "a misty forest",
          "items": [{"label": "character", "caption": "the knight from the second picture",
                     "box": [300, 150, 700, 950]}]}
REPLY = ("Here is the layout.\n```json\n" + json.dumps(LAYOUT) + "\n```\n"
         "A knight stands in a misty forest.")


def operation(recipe=deep.LAYOUT):
    return SimpleNamespace(deep_vision=deep.Record(recipe=recipe), key=None)


class TestTheAsk:
    def test_with_a_macro_the_layout_is_its_prompt(self):
        words = deep.answer_words(deep.LAYOUT, "krea.scene")
        assert '<macro name="krea.scene">' in words and "@krea.scene" in words
        assert "Do not call a macro" not in words
        assert "the subject of another" in words

    def test_without_a_macro_it_is_a_reply_of_its_own(self):
        words = deep.answer_words(deep.LAYOUT)
        assert "Do not call a macro" in words and "<macro" not in words

    def test_the_rounds_hand_it_the_macro_and_keep_the_recipe(self, tmp_path):
        wire = [{"role": "user", "content": "@deepvision.layout @krea.scene"}]
        messages, record = deep.rounds(wire, [candidate(tmp_path)], deep.LAYOUT,
                                       lambda m, f: ('{"saw": "", "next": "answer"}', ""),
                                       left=2, macro="krea.scene")
        assert record.recipe == deep.LAYOUT
        assert '<macro name=\\"krea.scene\\">' in json.dumps(messages[-1])
        _m, plain = deep.rounds(wire, [candidate(tmp_path)], "", lambda m, f: ("", "slow"))
        assert plain.recipe == ""


    def test_after_a_look_the_answer_still_names_the_macro(self, tmp_path):
        answers = [{"saw": "", "next": "scan", "picture": 1},
                   {"saw": "a knight", "next": "answer"}]
        wire = [{"role": "user", "content": "@deepvision.layout @krea.scene"}]
        messages, record = deep.rounds(
            wire, [candidate(tmp_path)], deep.LAYOUT,
            lambda m, f: (json.dumps(answers.pop(0)) if answers else
                          '{"saw": "", "next": "answer"}', ""), left=2, macro="krea.scene")
        assert record.looks == 1
        assert '<macro name=\\"krea.scene\\">' in json.dumps(messages[-1])


class TestTheMacroItIsFor:
    def plan(self, **plus):
        return {"plus": dict({"plus": True, "bbox": True, "mentioned": ["krea.scene"],
                              "pinned": ""}, **plus)}

    def test_the_named_macro_that_takes_a_layout(self, key, monkeypatch):
        macro("krea.scene")
        monkeypatch.setattr(ops, "_object_macros", lambda key: [])
        assert ops._layout_macro(SimpleNamespace(key=key), self.plan()) == "krea.scene"

    def test_none_with_bbox_off_or_a_macro_that_takes_none(self, key, monkeypatch):
        macro("krea.scene")
        macro("moss.night", target="img2img", family="moss", kind="edit")
        monkeypatch.setattr(ops, "_object_macros", lambda key: [])
        found = SimpleNamespace(key=key)
        assert ops._layout_macro(found, self.plan(bbox=False)) == ""
        assert ops._layout_macro(found, self.plan(mentioned=["moss.night"])) == ""
        assert ops._layout_macro(found, self.plan(mentioned=[], pinned="krea.scene")) == "krea.scene"


class TestWhatTheMacroRuns:
    def test_with_bbox_on_the_reply_s_layout(self):
        drafted = ops._reply_layout(operation(), {"plus": {"bbox": True}}, REPLY)
        assert json.loads(drafted) == {"caption": LAYOUT["caption"], "items": LAYOUT["items"],
                                       "background": LAYOUT["background"]}

    def test_with_bbox_off_the_reply_s_prompt_without_the_json(self):
        drafted = ops._reply_layout(operation(), {"plus": {"bbox": False}}, REPLY)
        assert "{" not in drafted and "A knight stands in a misty forest." in drafted

    def test_any_other_message_keeps_your_words(self):
        assert ops._reply_layout(operation(deep.CHECK), {"plus": {"bbox": True}}, REPLY) == ""
        assert ops._reply_layout(SimpleNamespace(deep_vision=None), {"plus": {}}, REPLY) == ""
        assert ops._reply_layout(operation(), {"plus": {"bbox": True}}, "no layout here") == ""

    def test_settle_calls_the_named_macro_with_it(self):
        macro("krea.scene")
        drafted = json.dumps(LAYOUT)
        settled, found, notes = mc_plus.settle(REPLY, mentioned=["krea.scene"],
                                               words="your words", drafted=drafted)
        assert [(call["name"], call.get("added"), call.get("drafted")) for call in found] == \
            [("krea.scene", True, True)]
        assert mc_plus.calls(settled)[0]["prompt"] == drafted
        assert notes == [f"the reply did not call @{TAG('krea.scene')}, which your message "
                         "named; it was called with the layout the reply wrote"]

    def test_a_fixed_macro_keeps_its_own_prompt(self):
        macro("krea.fixed", prompt={"mode": "fixed", "text": "night"})
        _s, found, _n = mc_plus.settle("ok", mentioned=["krea.fixed"], words="w",
                                       drafted=json.dumps(LAYOUT))
        assert not found[0].get("drafted")

    def test_the_job_runs_it_as_written_and_says_so(self, key):
        record = macro("krea.scene")
        layout = json.dumps(LAYOUT)
        call = {"name": "krea.scene", "prompt": layout, "inputs": {}, "settings": {},
                "added": True, "drafted": True}
        (job,) = jobs.create(key, [call], [jobs.new_id()], named=["krea.scene"], bbox=True)
        assert (job["refine"], job["draft"]) == (False, layout)
        assert job["note"] == "The reply did not call it, so it ran from the layout the reply wrote."
        # Your words, as before, are written out.
        words = dict(call, prompt="a knight", drafted=False)
        (job,) = jobs.create(key, [words], [jobs.new_id()], named=["krea.scene"], bbox=True)
        assert job["refine"] is True
        assert record["name"] == "krea.scene"

    def test_with_bbox_off_the_job_says_it_ran_from_the_reply_s_prompt(self, key):
        macro("krea.scene")
        call = {"name": "krea.scene", "prompt": "A knight stands in a misty forest.",
                "inputs": {}, "settings": {}, "added": True, "drafted": True}
        (job,) = jobs.create(key, [call], [jobs.new_id()], named=["krea.scene"], bbox=False)
        assert job["refine"] is False
        assert job["note"] == "The reply did not call it, so it ran from the prompt the reply wrote."
