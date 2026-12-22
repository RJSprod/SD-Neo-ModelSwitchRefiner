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
import mc_llm_sessions as sessions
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

    @pytest.mark.parametrize("macro", ["", "krea.scene"])
    def test_the_layout_question_mandates_the_parts_as_a_bbox_prompt_does(self, macro):
        import mc_plus_layout

        assert mc_plus_layout.BOXES in deep.layout_question(macro)
        assert mc_plus_layout.SHAPE in deep.layout_question(macro)

    def test_the_schema_takes_a_persons_number_and_part(self):
        item = deep.layout_schema()["properties"]["items"]["items"]["properties"]
        assert item["person"] == {"type": "integer", "minimum": 1}
        assert item["part"]["enum"] == ["head", "body", "left arm", "right arm", "left leg",
                                        "right leg"]

    def test_the_people_found_are_listed_with_their_parts(self):
        said = deep.layout_question("", [
            {"box": [100, 90, 400, 950], "parts": {"head": [200, 100, 300, 220],
                                                   "left arm": [300, 220, 380, 480]}},
            [500, 90, 700, 950]])
        assert ("person 1 [100,90,400,950] (head [200,100,300,220]; left arm "
                "[300,220,380,480]); person 2 [500,90,700,950]") in said
        assert "and each part listed with exactly its box" in said
        assert "give any other part of theirs that is in the picture a box of your own" in said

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

    def test_with_bbox_off_nothing_is_made_of_it(self):
        """2026-12-15: "The toggle in the UI for Bbox is just to tell the model to create
        an image using Bbox or to not create an image using Bbox. Only when it's turned on
        should it use that format": the layout stays in the note alone."""
        found = operation()
        found.deep_vision.layout = dict(LAYOUT)
        found.deep_vision.macro = "krea.scene"
        assert ops._reply_layout(found, {"plus": {"bbox": False}}, REPLY) == ""
        assert ops._layout_chosen(found, {"plus": {"bbox": False}}) == ""
        assert ops._layout_chosen(found, {"plus": {"bbox": True}}) == "krea.scene"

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


class TestAMacroChosenForTheLayout:
    """2026-12-15: "When I use layout, I'm often intending to make an image right away, so I
    would like the context to be passed to the model to look for the request to create an
    image." With BBox on and no macro named, the model is asked, before the layout,
    whether the message asks for a picture and with which macro that takes a layout."""

    MACROS = [("krea.scene", "A scene"), ("moss.photo", "")]

    def answers(self, *replies):
        queue = [json.dumps(reply) if isinstance(reply, dict) else reply for reply in replies]
        asked = []

        def ask(messages, fields):
            asked.append((messages, fields))
            answer = queue.pop(0) if queue else '{"saw": "", "next": "answer"}'
            return (answer, "") if isinstance(answer, str) else answer
        return ask, asked

    def wire(self, text="@deepvision.layout make a knight like this"):
        return [{"role": "user", "content": text}]

    def test_the_model_chooses_one_and_the_layout_is_written_for_it(self, tmp_path):
        ask, asked = self.answers({"saw": "", "next": "answer"}, {"make": "krea.scene"}, LAYOUT)
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], deep.LAYOUT, ask,
                                       left=2, macros=self.MACROS)
        choice = asked[1]
        schema = choice[1]["response_format"]["json_schema"]
        assert schema["name"] == "deep_vision_make"
        assert schema["schema"]["properties"]["make"]["enum"] == ["", "krea.scene", "moss.photo"]
        asked_words = json.dumps(choice[0])
        assert "@krea.scene (A scene)" in asked_words and "make a knight" in asked_words
        assert record.macro == "krea.scene"
        assert "the subject of another" in json.dumps(asked[2][0]), "written for the macro"
        assert "@krea.scene is run with that layout" in messages[-1]["content"]

    def test_the_layout_follows_the_rule_of_the_macro_it_is_for_alone(self, tmp_path):
        for made, said in (("moss.photo", True), ("krea.scene", False)):
            ask, asked = self.answers({"saw": "", "next": "answer"}, {"make": made}, LAYOUT)
            deep.rounds(self.wire(), [candidate(tmp_path)], deep.LAYOUT, ask, left=2,
                        macros=self.MACROS, rules={"moss.photo": "Never say how she looks."})
            words = json.dumps(asked[2][0])
            assert ("Never say how she looks.\\nAnswer with the JSON alone." in words) is said
            assert "Never say how she looks." not in json.dumps(asked[1][0])

    def test_a_named_macros_rule_is_given_too(self, tmp_path):
        ask, asked = self.answers({"saw": "", "next": "answer"}, LAYOUT)
        deep.rounds(self.wire(), [candidate(tmp_path)], deep.LAYOUT, ask, left=2,
                    macro="ada", rules={"ada": "Never say how she looks."})
        assert "Never say how she looks." in json.dumps(asked[1][0])

    def test_the_rules_are_the_macros_own(self, key):
        import mc_plus_layout
        import mc_plus_macros as macros

        macro("krea.scene")
        settings = dict(macros.get("krea.scene")["settings"])
        macros.create(target="txt2img", family="moss", kind="ref", name="ada", stitch=True,
                      settings=settings)
        assert ops._layout_rules(SimpleNamespace(key=key)) == {"ada": mc_plus_layout.REF_RULE}

    @pytest.mark.parametrize("tool, handed", [("layout", {"ada": "a rule"}), ("check", None)])
    def test_a_message_s_deep_look_is_handed_them_for_a_layout_alone(self, key, monkeypatch,
                                                                     tool, handed):
        seen = {}

        def rounds(wire, choices, recipe, ask, **given):
            seen.update(given)
            return wire, deep.Record(recipe=recipe)

        monkeypatch.setattr(deep, "rounds", rounds)
        monkeypatch.setattr(deep, "candidates", lambda *given: ["a picture"])
        monkeypatch.setattr(ops, "_spatial_session", lambda *given: None)
        monkeypatch.setattr(ops, "_layout_rules", lambda operation: {"ada": "a rule"})
        monkeypatch.setattr(ops, "_advance", lambda *given, **more: None)
        said = f"@deepvision.{tool} look"
        found = SimpleNamespace(key=key, deep_vision=None, request=sessions.ChatRequest(
            messages=[{"role": "user", "content": said}]))
        ops._deep_vision(found, {"plus": {"plus": True, "bbox": True}, "history": [
            SimpleNamespace(role="user", text=said)]})
        assert seen["rules"] == handed

    def test_none_chosen_keeps_the_layout_in_the_note_alone(self, tmp_path):
        ask, asked = self.answers({"saw": "", "next": "answer"}, {"make": ""}, LAYOUT)
        messages, record = deep.rounds(self.wire("@deepvision.layout what is where?"),
                                       [candidate(tmp_path)], deep.LAYOUT, ask, left=2,
                                       macros=self.MACROS)
        assert record.macro == "" and record.layout is not None
        assert "the picture you looked at" in json.dumps(asked[2][0])
        assert "@" not in messages[-1]["content"]

    def test_a_refused_schema_is_asked_again_with_the_length_alone(self, tmp_path):
        ask, asked = self.answers({"saw": "", "next": "answer"}, ("", "failed"),
                                  '{"make": "@moss.photo"}', LAYOUT)
        _m, record = deep.rounds(self.wire(), [candidate(tmp_path)], deep.LAYOUT, ask, left=2,
                                 macros=self.MACROS)
        assert asked[2][1] == {"max_tokens": deep.CHOICE_TOKENS}
        assert record.macro == "moss.photo"

    def test_a_failed_choice_makes_nothing(self, tmp_path):
        # An answer that came too late is not taken, whatever it says.
        ask, _asked = self.answers({"saw": "", "next": "answer"},
                                   ('{"make": "krea.scene"}', "slow"), LAYOUT)
        _m, record = deep.rounds(self.wire(), [candidate(tmp_path)], deep.LAYOUT, ask, left=2,
                                 macros=self.MACROS)
        assert record.macro == "" and record.layout is not None

    def test_no_question_with_a_macro_named_or_none_offered(self, tmp_path):
        for given in ({"macro": "krea.scene", "macros": self.MACROS}, {"macros": ()}):
            ask, asked = self.answers({"saw": "", "next": "answer"}, LAYOUT)
            deep.rounds(self.wire(), [candidate(tmp_path)], deep.LAYOUT, ask, left=2, **given)
            names = [fields.get("response_format", {}).get("json_schema", {}).get("name")
                     for _messages, fields in asked]
            assert "deep_vision_make" not in names

    def test_a_choice_is_one_of_those_offered(self):
        names = ["krea.scene", "moss.photo"]
        assert deep.read_choice('{"make": "Krea.Scene"}', names) == "krea.scene"
        assert deep.read_choice('sure: {"make": "@moss.photo"}', names) == "moss.photo"
        assert deep.read_choice('{"make": "krea.other"}', names) == ""
        assert deep.read_choice("no", names) == ""
        assert deep.read_choice('["krea.scene"]', names) == ""

    def test_offered_only_in_a_conversation_plus_thread_with_bbox_on(self, key, monkeypatch):
        macro("krea.scene")
        macro("moss.night", target="img2img", family="moss", kind="edit")
        monkeypatch.setattr(ops, "_object_macros", lambda key: [])
        found = SimpleNamespace(key=key)
        assert ops._layout_macros(found, {"plus": {"plus": True, "bbox": True}}) == [
            ("krea.scene", "")]
        assert ops._layout_macros(found, {"plus": {"plus": True, "bbox": False}}) == []
        assert ops._layout_macros(found, {"plus": {"plus": False, "bbox": True}}) == []

    def test_settle_calls_the_chosen_macro_with_the_layout(self):
        macro("krea.scene")
        drafted = json.dumps(LAYOUT)
        settled, found, notes = mc_plus.settle("A knight stands there.", chosen="krea.scene",
                                               words="your words", drafted=drafted)
        assert [(call["name"], call.get("added"), call.get("drafted")) for call in found] == \
            [("krea.scene", True, True)]
        assert mc_plus.calls(settled)[0]["prompt"] == drafted
        assert notes == [f"the reply did not call @{TAG('krea.scene')}, which deep vision "
                         "chose for its layout; it was called with the layout deep vision wrote"]
