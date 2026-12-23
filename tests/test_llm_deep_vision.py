"""@deepvision: the model looks closer at a picture before it answers.

"what if there is image of a guy wearing a red hat. The first pass doesnt see it's design
well, so i say "@deepvision tell me about that red hat", would that work? ... I want the
LLM to decide what tool to use, which could be multiple"; "build a new prompt that matches
this image layout @deepvision"; and of the looks: "hidden" (2026-12-15).

Since 2026-12-23 the model is asked once for every look it wants ("going back and forth
between the LLM is slow ... bundle the other ones into a single context and then allow the
model to choose where it wants to zoom").

These hold the reading of ``@deepvision`` and its tools, the tools on real pictures, the
one question and its looks (``mc_llm_deep_vision.rounds``) with a stand-in model, and,
through the real service, a reply written after its looks, its slot unsaved, what they showed
kept in the picture's note once the reply is shown, and read back where it was found.
"""

from __future__ import annotations

import io
import json

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_deep_vision as deep
import mc_llm_picture_notes as notes
from test_llm_picture_notes import Model, pictures_in
from test_llm_thread_pictures import (  # noqa: F401  (fixtures)
    chats, png, send, store, texts_sent)

pytestmark = pytest.mark.pictures_as_shipped


def picture_file(tmp_path, size=(400, 300), name="p.png"):
    from PIL import Image, ImageDraw

    made = Image.new("RGB", size, (20, 20, 160))
    draw = ImageDraw.Draw(made)
    draw.rectangle([size[0] // 2, 0, size[0], size[1] // 2], fill=(220, 20, 20))
    path = tmp_path / name
    made.save(path)
    return path


def candidate(tmp_path, **kwargs):
    path = picture_file(tmp_path, **kwargs)
    found = deep.Candidate(record="x", word="@image.1")
    found.file = lambda: path
    return found


def size_of(jpeg: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(jpeg)).size


class TestAsking:
    @pytest.mark.parametrize("text, tool", [
        ("@deepvision tell me about the hat", ""), ("look @deepvision.zoom", "zoom"),
        ("@DeepVision.colours?", "colors"), ("@deepvision.layout", "layout"),
        ("and @deepvision.check.", "check")])
    def test_it_is_read_anywhere_with_its_tool(self, text, tool):
        assert deep.asked(text) == {"tool": tool}

    @pytest.mark.parametrize("text, wanted", [
        ("@deepvision.rotate to the side", {"tool": "rotate"}),
        ("@deepvision @deepvision.rotate", {"tool": "rotate"}),
        ("@deepvision.rotate her, @deepvision.layout", {"tool": "layout", "rotate": True}),
        ("@deepvision.layout and @deepvision.rotate", {"tool": "layout", "rotate": True}),
        ("rotate her @deepvision", {"tool": ""})])
    def test_a_new_pose_is_asked_for_by_name_alone(self, text, wanted):
        """2026-12-23: "i don't want the LLM to call it always, or call it by mistake"."""
        assert deep.asked(text) == wanted

    @pytest.mark.parametrize("text", ["deepvision", "me@deepvision", "@deepvisions",
                                      "@deepvision.blur", "@image.3"])
    def test_anything_else_is_not(self, text):
        assert deep.asked(text) is None

    def test_it_is_taken_out_of_what_is_answered(self):
        assert deep.without("tell me @deepvision about the hat") == "tell me about the hat"

    @pytest.mark.parametrize("place, looks", [("card:0", 4), ("sycl:0", 2), ("cpu", 1)])
    def test_the_looks_are_the_device_s(self, place, looks):
        assert deep.budget(place) == looks

    def test_it_is_no_macro_s_name(self):
        import mc_plus
        import mc_plus_macros

        assert "deepvision" in mc_plus.RESERVED and "deepvision" in mc_plus_macros.RESERVED


class TestBoxes:
    def test_a_box_is_put_in_order_and_inside(self):
        assert deep.box_of([800, 900, 100, -5]) == [100, 0, 800, 900]
        assert deep.box_of([1, 1, 1, 400]) is None
        assert deep.box_of("box") is None

    def test_a_crop_is_widened_and_stays_inside(self):
        left, top, right, bottom = deep.crop_box([500, 0, 1000, 500], 400, 300)

        assert 0 <= left < 200 and top == 0 and right == 400 and bottom > 150

    def test_a_tiny_box_is_widened_to_the_least_crop(self):
        left, top, right, bottom = deep.crop_box([500, 500, 501, 501], 4000, 3000)

        assert right - left >= deep.MIN_CROP and bottom - top >= deep.MIN_CROP

    @pytest.mark.parametrize("size, grid", [((3000, 1000), (3, 1)), ((1000, 3000), (1, 3)),
                                            ((1000, 1000), (2, 2)), ((400, 300), (2, 2))])
    def test_a_scan_cuts_square_ish_tiles(self, size, grid):
        assert deep.scan_grid(*size, most=4) == grid


class TestTheTools:
    def test_a_zoom_shows_the_box_in_full_detail(self, tmp_path, monkeypatch):
        import mc_llm_vision

        look = deep.zoom(candidate(tmp_path, size=(4000, 3000)), [500, 0, 1000, 500])
        width, height = size_of(look.pictures[0])

        assert len(look.pictures) == 1
        assert width * height <= mc_llm_vision.HIGH_PIXELS
        assert width > 640, "a zoom is never shown at the small size"

    def test_a_zoom_is_cut_from_the_picture_as_it_was(self, tmp_path):
        from PIL import Image

        look = deep.zoom(candidate(tmp_path), [600, 50, 950, 400])
        shown = Image.open(io.BytesIO(look.pictures[0])).convert("RGB")
        red, green, blue = shown.getpixel((shown.width // 2, shown.height // 2))

        assert red > 150 and blue < 100

    def test_a_scan_shows_every_part(self, tmp_path):
        look = deep.scan(candidate(tmp_path, size=(1000, 1000)), 4)

        assert len(look.pictures) == 4
        assert "[0, 0, 500, 500]" in look.words

    def test_colours_are_measured_and_named(self, tmp_path):
        look = deep.colours(candidate(tmp_path))

        assert not look.pictures
        assert "blue" in look.words or "navy" in look.words
        assert "red" in look.words

    def test_compare_shows_two(self, tmp_path):
        one = candidate(tmp_path)
        other = candidate(tmp_path, name="q.png")
        other.word = "@image.2"

        look = deep.compare(one, other)
        assert len(look.pictures) == 2 and "@image.2" in look.words

    def test_frame_needs_a_video(self, tmp_path):
        plan = {"tool": deep.FRAME, "picture": 1, "box": None, "time": 1.0}

        with pytest.raises(ValueError):
            deep.run_tool(plan, [candidate(tmp_path)])

    def test_a_frame_tool_is_offered_only_for_a_video(self, tmp_path):
        assert deep.FRAME not in deep.tools_for("", [candidate(tmp_path)])
        assert deep.COMPARE not in deep.tools_for("", [candidate(tmp_path)])
        assert deep.tools_for("zoom", [candidate(tmp_path)]) == ("zoom",)

    def test_a_scan_is_a_recipes_or_yours(self, tmp_path):
        assert deep.tools_for("", [candidate(tmp_path)]) == ("zoom", "colors")
        assert deep.SCAN in deep.tools_for("check", [candidate(tmp_path)])
        assert deep.tools_for("scan", [candidate(tmp_path)]) == ("scan",)


def zoomed(*boxes, **more):
    """The answer that asks for a zoom of each box."""
    return {"looks": [dict({"tool": "zoom", "picture": 1, "box": box}, **more)
                      for box in boxes]}


class TestTheLooksAskedFor:
    def test_the_schema_holds_the_tools_and_how_many(self):
        listed = deep.looks_schema(("zoom", "colors"), 2, 4, 1)["properties"]["looks"]

        assert (listed["minItems"], listed["maxItems"]) == (1, 4)
        fields = listed["items"]["properties"]
        assert fields["tool"]["enum"] == ["zoom", "colors"]
        assert fields["picture"]["maximum"] == 2
        assert "other" not in fields and "time" not in fields
        more = deep.looks_schema(("compare", "frame"), 2, 4)["properties"]["looks"]
        assert {"other", "time"} <= set(more["items"]["properties"]) and more["minItems"] == 0

    def test_an_answer_is_read(self, tmp_path):
        said = "Sure: " + json.dumps(zoomed([10, 20, 300, 400], [500, 0, 900, 90]))
        looks = deep.read_looks(said, [candidate(tmp_path)], deep.TOOLS, 4)

        assert [(look["tool"], look["box"]) for look in looks] == [
            ("zoom", [10, 20, 300, 400]), ("zoom", [500, 0, 900, 90])]

    def test_no_more_than_allowed_none_twice_and_none_unknown(self, tmp_path):
        boxes = [[0, 0, 100, 100], [0, 0, 100, 100], [0, 0, 200, 200], [0, 0, 300, 300]]
        looks = deep.read_looks(json.dumps(zoomed(*boxes)), [candidate(tmp_path)],
                                deep.TOOLS, 2)
        assert [look["box"] for look in looks] == [boxes[0], boxes[2]]
        blur = json.dumps({"looks": [{"tool": "blur", "picture": 1}, "zoom", None]})
        assert deep.read_looks(blur, [candidate(tmp_path)], deep.TOOLS, 4) == []
        scan = json.dumps({"looks": [{"tool": "scan", "picture": 1}]})
        assert deep.read_looks(scan, [candidate(tmp_path)], ("zoom",), 4) == []

    def test_one_that_cannot_be_read_is_no_look(self, tmp_path):
        assert deep.read_looks("no idea", [candidate(tmp_path)], deep.TOOLS, 4) == []
        assert deep.read_looks('{"looks": 3}', [candidate(tmp_path)], deep.TOOLS, 4) == []


class TestTheRounds:
    def wire(self):
        return [{"role": "system", "content": "be Ada"},
                {"role": "user", "content": "@deepvision what is on the hat?"}]

    def asker(self, answers):
        asked = []

        def ask(messages, fields):
            asked.append((messages, fields))
            return json.dumps(answers.pop(0)) if answers else '{"looks": []}', ""

        return ask, asked

    def listed(self, asked):
        return asked[1]["response_format"]["json_schema"]["schema"]["properties"]["looks"]

    def test_every_look_is_asked_for_at_once_and_shown_at_once(self, tmp_path):
        ask, asked = self.asker([zoomed([500, 0, 1000, 500], [0, 0, 300, 300],
                                        [0, 500, 500, 1000])])
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4)

        assert len(asked) == 1, "one question, however many looks"
        assert record.looks == 3
        assert [message["role"] for message in messages] == [
            "system", "user", "assistant", "user"]
        shown = messages[-1]["content"]
        assert sum(1 for part in shown if part["type"] == "image_url") == 3
        assert "zoom 1 of 3" in shown[0]["text"] and "zoom 3 of 3" in shown[4]["text"]
        assert "Now answer the message above" in shown[-1]["text"]

    def test_the_wire_goes_on_from_the_question_it_answered(self, tmp_path):
        """llama-server reads again whatever is written over (2026-12-18)."""
        ask, asked = self.asker([zoomed([0, 0, 500, 500])])
        messages, _record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=2)
        assert messages[:len(asked[0][0])] == asked[0][0]

    def test_a_look_that_shows_is_written_down_later_one_that_measures_now(self, tmp_path):
        ask, _asked = self.asker([{"looks": [
            {"tool": "zoom", "picture": 1, "box": [500, 0, 1000, 500]},
            {"tool": "colors", "picture": 1, "box": [500, 0, 1000, 400]}]}])
        _messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4)

        assert record.shown == [("x", "@image.1", "zoom")]
        [(_record, _word, tool, text)] = record.findings
        assert tool == "colors" and "red" in text

    def test_a_zoom_of_the_whole_picture_is_not_made_unless_you_named_it(self, tmp_path):
        """2026-12-23, on the real model: asked for beside the zoom it needed."""
        for forced, looks in (("", 1), ("zoom", 2)):
            ask, _asked = self.asker([zoomed([400, 100, 700, 900], [0, 0, 1000, 1000])])
            _messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], forced, ask,
                                            left=4)
            assert record.looks == looks

    def test_no_look_leaves_the_wire_as_it_was(self, tmp_path):
        ask, asked = self.asker([{"looks": []}])
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4)

        assert len(asked) == 1 and record.looks == 0 and messages == self.wire()

    def test_the_looks_asked_for_are_the_budgets(self, tmp_path):
        ask, asked = self.asker([zoomed([0, 0, 500, 500], [0, 0, 400, 400])])
        _messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=1)

        assert record.looks == 1 and self.listed(asked[0])["maxItems"] == 1
        assert "Ask for one look" in json.dumps(asked[0][0])

    def test_a_named_tool_is_the_only_one_offered_and_is_used(self, tmp_path):
        """2026-12-23: "@deepvision.zoom What do you see?" had been answered with no zoom."""
        ask, asked = self.asker([zoomed([0, 0, 500, 500])])
        deep.rounds(self.wire(), [candidate(tmp_path)], "zoom", ask, left=2)

        assert self.listed(asked[0])["items"]["properties"]["tool"]["enum"] == ["zoom"]
        assert self.listed(asked[0])["minItems"] == 1

    def test_a_named_scan_of_one_picture_asks_nothing(self, tmp_path):
        ask, asked = self.asker([])
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "scan", ask, left=2)

        assert asked == [] and record.looks == 1
        assert sum(1 for part in messages[-1]["content"] if part["type"] == "image_url") > 1

    def test_a_check_may_scan_and_looks_at_least_once(self, tmp_path):
        ask, asked = self.asker([])
        deep.rounds(self.wire(), [candidate(tmp_path)], "check", ask, left=2)

        assert "scan" in self.listed(asked[0])["items"]["properties"]["tool"]["enum"]
        assert self.listed(asked[0])["minItems"] == 1
        assert "what went wrong" in json.dumps(asked[0][0])

    def test_layout_asks_for_a_layout_even_without_a_look(self, tmp_path):
        ask, _asked = self.asker([])
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "layout", ask, left=2)

        assert record.looks == 0
        assert '\\"caption\\"' in json.dumps(_asked[-1][0])
        assert "write no json" in json.dumps(messages[-1]).lower()

    def test_a_look_that_cannot_be_made_is_said_and_the_rest_are_shown(self, tmp_path,
                                                                       monkeypatch):
        real = deep.run_tool

        def run(asked_for, choices, **more):
            if asked_for["box"] == [0, 0, 100, 100]:
                raise OSError("unreadable")
            return real(asked_for, choices, **more)

        monkeypatch.setattr(deep, "run_tool", run)
        ask, _asked = self.asker([zoomed([0, 0, 100, 100], [0, 0, 500, 500])])
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4)

        assert record.looks == 1 and record.shown == [("x", "@image.1", "zoom")]
        assert "This one could not be made." in json.dumps(messages[-1])

        ask, _asked = self.asker([zoomed([0, 0, 100, 100])])
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4)
        assert record.looks == 0 and messages == self.wire()
        ask, _asked = self.asker([zoomed([0, 0, 100, 100])])
        messages, _record = deep.rounds(self.wire(), [candidate(tmp_path)], "layout", ask, left=4)
        assert "could not be made" not in json.dumps(messages), "with none made, none is said"

    def test_a_refused_schema_is_asked_again_without_it(self, tmp_path):
        asked = []

        def ask(messages, fields):
            asked.append((messages, fields))
            return ("", "failed") if fields else (json.dumps(zoomed([0, 0, 500, 500])), "")

        _messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4)
        assert len(asked) == 2 and asked[0][0] == asked[1][0] and record.looks == 1

    def test_a_failed_ask_looks_no_more(self, tmp_path):
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "",
                                       lambda m, f: ("", "slow"), left=4)

        assert record.looks == 0 and messages == self.wire()

    def test_stop_looks_no_more(self, tmp_path):
        ask, asked = self.asker([])
        deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4, stopped=lambda: True)

        assert asked == []

    def test_the_log_says_how_long_each_step_took_and_nothing_of_yours(self, tmp_path, caplog):
        ask, _asked = self.asker([zoomed([0, 0, 500, 500])])
        with caplog.at_level("INFO", logger="model_chain"):
            deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4)

        [line] = [record.getMessage() for record in caplog.records
                  if "before the reply" in record.getMessage()]
        assert "choosing 0." in line and "1 look(s) 0." in line
        assert "hat" not in line and "image" not in line


class TestWhatTheLooksShowed:
    def test_the_question_and_its_answer(self):
        assert "each of the 3 looks" in deep.saw_question(3)
        listed = deep.saw_format(3)["response_format"]["json_schema"]["schema"][
            "properties"]["saw"]
        assert (listed["minItems"], listed["maxItems"]) == (3, 3)
        assert deep.read_saw('so {"saw": ["a band", 3]}', 3) == ["a band", "", ""]
        assert deep.read_saw("nothing", 2) == ["", ""]


def plus(conversation):
    """@deepvision is Conversation+'s (2026-12-15): a thread made one."""
    import mc_llm_conversation_store as store_module
    import mc_plus

    mc_plus.set_state(store_module.Key(character=conversation.character,
                                       thread_id=conversation.identifier), on=True)
    return conversation


class TestThroughTheService:
    def test_in_a_plain_thread_it_is_a_word(self, chats, monkeypatch):
        """2026-12-15: "I actually don't want any of these tools to be available to the
        normal conversation mode": no look, and the reply saved as any other."""
        conversation = chats.new("Ada")
        chats.save(conversation)
        model = Model(monkeypatch, plans=[zoomed([0, 0, 500, 500])])
        send(conversation, "@deepvision what is on the hat?", "d-0", attachment=png())

        assert not [r for r in model.asked
                    if (r.fields or {}).get("response_format", {}).get("json_schema", {})
                    .get("name") == "deep_vision"]
        assert model.replies()[-1].saved is True

    def test_a_reply_is_written_after_its_looks_and_what_it_found_grows_the_note(
            self, chats, monkeypatch):
        monkeypatch.setattr(deep, "budget", lambda place=None: 2)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, reply="The hat has a gold band.",
                      plans=[zoomed([400, 0, 1000, 500])], saw=["a gold band with stars"])
        send(conversation, "@deepvision what is on the hat?", "d-1", attachment=png())

        reply = model.replies()[-1]
        assert reply.saved is False, "the looks are never saved"
        assert pictures_in(reply) == 2, "the message's picture and the zoom"
        names = [((r.fields or {}).get("response_format") or {}).get("json_schema", {})
                 .get("name", "reply") for r in model.asked]
        assert names.index("deep_vision_saw") > names.index("reply"), "no reply waits for it"
        written = next(r for r in model.asked if ((r.fields or {}).get("response_format")
                       or {}).get("json_schema", {}).get("name") == "deep_vision_saw")
        assert written.messages[:len(reply.messages)] == reply.messages
        entry = notes.listing("Ada")[0]
        assert [finding["text"] for finding in entry["findings"]] == ["a gold band with stars"]

        send(conversation, "and its colour?", "d-2")
        later = " ".join(texts_sent(model.replies()[-1]))
        assert "you found:\na gold band with stars" in later

    def test_a_message_without_it_takes_no_look(self, chats, monkeypatch):
        conversation = chats.new("Ada")
        chats.save(conversation)
        model = Model(monkeypatch)
        send(conversation, "what is on the hat?", "d-3", attachment=png())

        assert not [r for r in model.asked
                    if (r.fields or {}).get("response_format", {}).get("json_schema", {})
                    .get("name") == "deep_vision"]
        assert model.replies()[-1].saved is True

    def test_an_earlier_picture_is_looked_at_by_its_note(self, chats, monkeypatch):
        monkeypatch.setattr(deep, "budget", lambda place=None: 1)
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, plans=[
            {"looks": [{"tool": "colors", "picture": 1, "box": [0, 0, 1000, 1000]}]}])
        send(conversation, "look", "d-4", attachment=png())
        send(conversation, "@deepvision.colors what colours?", "d-5")

        planned = [r for r in model.asked if (r.fields or {}).get("response_format", {})
                   .get("json_schema", {}).get("name") == "deep_vision"]
        assert planned, "the earlier picture was offered"
        assert "note of picture 1" in json.dumps(planned[0].messages)
        found = notes.listing("Ada")[0]["findings"]
        [measured] = found
        assert measured["tool"] == "colors" and "The colours of @image.1" in measured["text"]

    def test_a_look_at_a_picture_already_noted_is_still_written_down(self, chats, monkeypatch):
        """Nothing else follows such a reply: the looks alone are reason enough."""
        conversation = chats.new("Ada")
        chats.save(plus(conversation))
        model = Model(monkeypatch, plans=[zoomed([0, 0, 500, 500])], saw=["a red corner"])
        send(conversation, "look", "d-6", attachment=png())
        send(conversation, "@deepvision what is in the corner?", "d-7")

        assert [f["text"] for f in notes.listing("Ada")[0]["findings"]] == ["a red corner"]
        assert model.plans == []
