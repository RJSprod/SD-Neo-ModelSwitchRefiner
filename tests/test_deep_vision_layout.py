"""``@deepvision.layout``: the layout is asked on its own and kept in the picture's note,
the reply describes the picture in words (2026-12-15: "i want those details to go into the
image notes that are hidden, not in the reply"), and a named macro runs the layout (2026-12-15: "My goal here, is to take the layout of image one,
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
    def test_with_a_macro_the_reply_says_it_runs_and_does_not_call_it(self):
        words = deep.answer_words(deep.LAYOUT, "krea.scene", layout=True)
        assert "@krea.scene is run with that layout" in words
        assert "do not write a call" in words and "<macro" not in words
        assert "write no JSON" in words and "in your own words" in words

    def test_without_a_macro_the_reply_is_words_alone(self):
        words = deep.answer_words(deep.LAYOUT, layout=True)
        assert "kept in the picture's note" in words and "write no JSON" in words
        assert "@" not in words
        assert "kept in the picture's note" not in deep.answer_words(deep.LAYOUT)

    def test_the_layout_question_keeps_from_each_picture_with_a_macro(self):
        assert "the subject of another" in deep.layout_question("krea.scene")
        assert "the picture you looked at" in deep.layout_question()
        assert deep.layout_format()["max_tokens"] == deep.LAYOUT_TOKENS

    def answers(self, *plans):
        queue = [json.dumps(plan) if isinstance(plan, dict) else plan for plan in plans]
        asked = []

        def ask(messages, fields):
            asked.append((messages, fields))
            return (queue.pop(0) if queue else '{"saw": "", "next": "answer"}'), ""
        return ask, asked

    def test_the_layout_is_asked_on_its_own_and_kept_as_a_finding(self, tmp_path):
        wire = [{"role": "user", "content": "@deepvision.layout"}]
        ask, asked = self.answers({"saw": "", "next": "answer"}, LAYOUT)
        messages, record = deep.rounds(wire, [candidate(tmp_path)], deep.LAYOUT, ask, left=2)
        assert record.recipe == deep.LAYOUT and record.layout["items"] == LAYOUT["items"]
        assert asked[-1][1]["response_format"]["json_schema"]["name"] == "deep_vision_layout"
        (finding,) = record.findings
        assert finding[2] == deep.LAYOUT and json.loads(finding[3][len("Layout: "):]) == \
            {"caption": LAYOUT["caption"], "items": LAYOUT["items"],
             "background": LAYOUT["background"]}
        # The reply's wire: the layout as the model's own turn, then words asked for.
        assert messages[-2]["role"] == "assistant" and json.loads(messages[-2]["content"])
        assert "write no JSON" in messages[-1]["content"]

    def test_the_rounds_hand_the_answer_the_macro(self, tmp_path):
        wire = [{"role": "user", "content": "@deepvision.layout @krea.scene"}]
        ask, asked = self.answers({"saw": "", "next": "answer"}, LAYOUT)
        messages, record = deep.rounds(wire, [candidate(tmp_path)], deep.LAYOUT, ask,
                                       left=2, macro="krea.scene")
        assert "the subject of another" in json.dumps(asked[-1][0])
        assert "@krea.scene is run with that layout" in messages[-1]["content"]
        _m, plain = deep.rounds(wire, [candidate(tmp_path)], "", lambda m, f: ("", "slow"))
        assert plain.recipe == "" and plain.layout is None

    def test_after_a_look_the_layout_is_still_asked(self, tmp_path):
        wire = [{"role": "user", "content": "@deepvision.layout"}]
        ask, asked = self.answers({"saw": "", "next": "scan", "picture": 1},
                                  {"saw": "a knight", "next": "answer"}, LAYOUT)
        messages, record = deep.rounds(wire, [candidate(tmp_path)], deep.LAYOUT, ask, left=2)
        assert record.looks == 1 and record.layout is not None
        assert [finding[2] for finding in record.findings] == ["scan", deep.LAYOUT]
        assert "write no JSON" in messages[-1]["content"]

    def test_no_layout_read_still_asks_for_words(self, tmp_path):
        wire = [{"role": "user", "content": "@deepvision.layout"}]
        ask, _asked = self.answers({"saw": "", "next": "answer"}, "not json")
        messages, record = deep.rounds(wire, [candidate(tmp_path)], deep.LAYOUT, ask, left=2)
        assert record.layout is None and record.findings == []
        assert "Write no JSON" in json.dumps(messages[-1])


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
    def test_with_bbox_on_the_layout_deep_vision_wrote(self):
        found = operation()
        found.deep_vision.layout = dict(LAYOUT)
        drafted = ops._reply_layout(found, {"plus": {"bbox": True}}, REPLY)
        assert json.loads(drafted) == LAYOUT

    def test_with_bbox_off_its_descriptions_as_words(self):
        found = operation()
        found.deep_vision.layout = dict(LAYOUT)
        drafted = ops._reply_layout(found, {"plus": {"bbox": False}}, REPLY)
        assert "{" not in drafted and drafted.startswith("a knight in a misty forest.")
        assert "the knight from the second picture." in drafted

    def test_any_other_message_keeps_your_words(self):
        assert ops._reply_layout(operation(deep.CHECK), {"plus": {"bbox": True}}, REPLY) == ""
        assert ops._reply_layout(SimpleNamespace(deep_vision=None), {"plus": {}}, REPLY) == ""
        # The reply's own words are never read for a layout any more.
        assert ops._reply_layout(operation(), {"plus": {"bbox": True}}, REPLY) == ""

    def test_settle_calls_the_named_macro_with_it(self):
        macro("krea.scene")
        drafted = json.dumps(LAYOUT)
        settled, found, notes = mc_plus.settle(REPLY, mentioned=["krea.scene"],
                                               words="your words", drafted=drafted)
        assert [(call["name"], call.get("added"), call.get("drafted")) for call in found] == \
            [("krea.scene", True, True)]
        assert mc_plus.calls(settled)[0]["prompt"] == drafted
        assert notes == [f"the reply did not call @{TAG('krea.scene')}, which your message "
                         "named; it was called with the layout deep vision wrote"]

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
        assert job["note"] == "The reply did not call it, so it ran from the layout deep vision wrote."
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
        assert job["note"] == "The reply did not call it, so it ran from the layout deep vision wrote, as words."


class TestWhatIsKept:
    def answers(self, *replies):
        queue = list(replies)
        asked = []

        def ask(messages, fields):
            asked.append(fields)
            return queue.pop(0) if queue else ('{"saw": "", "next": "answer"}', "")
        return ask, asked

    def test_a_failed_ask_keeps_no_layout(self, tmp_path):
        wire = [{"role": "user", "content": "@deepvision.layout"}]
        ask, _ = self.answers(('{"saw": "", "next": "answer"}', ""), (json.dumps(LAYOUT), "slow"))
        _m, record = deep.rounds(wire, [candidate(tmp_path)], deep.LAYOUT, ask, left=2)
        assert record.layout is None and record.findings == []

    def test_a_refused_schema_is_asked_again_with_the_length_alone(self, tmp_path):
        wire = [{"role": "user", "content": "@deepvision.layout"}]
        ask, asked = self.answers(('{"saw": "", "next": "answer"}', ""), ("", "failed"),
                                  (json.dumps(LAYOUT), ""))
        _m, record = deep.rounds(wire, [candidate(tmp_path)], deep.LAYOUT, ask, left=2)
        assert asked[-1] == {"max_tokens": deep.LAYOUT_TOKENS}
        assert record.layout is not None

    def test_a_layout_without_boxes_is_none(self):
        assert deep.read_layout(json.dumps({"caption": "a forest", "items": []})) is None
        assert deep.read_layout(json.dumps(LAYOUT))["items"] == LAYOUT["items"]

    def test_without_a_layout_the_macro_is_not_said_to_run(self):
        assert "@krea.scene" not in deep.answer_words(deep.LAYOUT, "krea.scene", layout=False)

    def test_the_length_is_the_reply_s_never_a_field(self):
        fields, tokens = ops._deep_fields(deep.layout_format())
        assert tokens == deep.LAYOUT_TOKENS and "max_tokens" not in fields
        assert ops._deep_fields({})[1] == deep.PLAN_TOKENS
