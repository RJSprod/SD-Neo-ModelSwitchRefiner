"""@deepvision: the model looks closer at a picture before it answers.

"what if there is image of a guy wearing a red hat. The first pass doesnt see it's design
well, so i say "@deepvision tell me about that red hat", would that work? ... I want the
LLM to decide what tool to use, which could be multiple"; "build a new prompt that matches
this image layout @deepvision"; and of the looks: "hidden" (2026-12-15).

These hold the reading of ``@deepvision`` and its tools, the tools on real pictures, the
rounds the model plans in (``mc_llm_deep_vision.rounds``) with a stand-in model, and,
through the real service, a reply written after its looks, its slot unsaved, what was found
kept in the picture's note and read back where it was found.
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
        plan = {"next": deep.FRAME, "picture": 1, "box": None, "time": 1.0}

        with pytest.raises(ValueError):
            deep.run_tool(plan, [candidate(tmp_path)])

    def test_a_frame_tool_is_offered_only_for_a_video(self, tmp_path):
        assert deep.FRAME not in deep.tools_for("", [candidate(tmp_path)])
        assert deep.COMPARE not in deep.tools_for("", [candidate(tmp_path)])
        assert deep.tools_for("zoom", [candidate(tmp_path)]) == ("zoom",)


class TestThePlan:
    def test_its_schema_holds_the_tools(self):
        schema = deep.plan_schema(("zoom", "scan"), 2)

        assert schema["properties"]["next"]["enum"] == ["zoom", "scan", "answer"]
        assert schema["properties"]["picture"]["maximum"] == 2

    def test_an_answer_is_read(self, tmp_path):
        plan = deep.read_plan('{"saw": "a hat", "next": "zoom", "picture": 1, '
                              '"box": [10, 20, 300, 400]}', [candidate(tmp_path)], deep.TOOLS)

        assert plan["next"] == "zoom" and plan["box"] == [10, 20, 300, 400]
        assert plan["saw"] == "a hat"

    def test_one_that_cannot_be_read_answers(self, tmp_path):
        assert deep.read_plan("no idea", [candidate(tmp_path)], deep.TOOLS)["next"] == "answer"
        assert deep.read_plan('{"next": "blur"}', [candidate(tmp_path)],
                              deep.TOOLS)["next"] == "answer"


class TestTheRounds:
    def wire(self):
        return [{"role": "system", "content": "be Ada"},
                {"role": "user", "content": "@deepvision what is on the hat?"}]

    def asker(self, answers):
        asked = []

        def ask(messages, fields):
            asked.append((messages, fields))
            return json.dumps(answers.pop(0)) if answers else '{"saw": "", "next": "answer"}', ""

        return ask, asked

    def test_the_model_chooses_its_looks_and_what_it_saw_is_kept(self, tmp_path):
        chosen = candidate(tmp_path)
        ask, asked = self.asker([
            {"saw": "", "next": "zoom", "picture": 1, "box": [500, 0, 1000, 500]},
            {"saw": "a gold band", "next": "colors", "picture": 1},
            {"saw": "mostly red", "next": "answer"}])
        messages, record = deep.rounds(self.wire(), [chosen], "", ask, left=4)

        assert record.looks == 2
        assert [finding[3] for finding in record.findings] == ["a gold band", "mostly red"]
        assert [finding[2] for finding in record.findings] == ["zoom", "colors"]
        assert sum(1 for m in messages if isinstance(m["content"], list)
                   for p in m["content"] if p.get("type") == "image_url") == 1
        assert "Now answer the message above" in json.dumps(messages[-1])
        assert all(fields.get("response_format") for _m, fields in asked)

    def test_the_looks_stop_at_the_budget_and_the_last_is_asked_about(self, tmp_path):
        ask, asked = self.asker([
            {"saw": "", "next": "zoom", "picture": 1, "box": [0, 0, 500, 500]},
            {"saw": "the last look", "next": "answer"}])
        _messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=1)

        assert record.looks == 1
        assert record.findings[0][3] == "the last look"
        last_schema = asked[-1][1]["response_format"]["json_schema"]["schema"]
        assert last_schema["properties"]["next"]["enum"] == ["answer"]

    def test_a_named_tool_is_the_only_one_offered(self, tmp_path):
        ask, asked = self.asker([{"saw": "", "next": "scan", "picture": 1}])
        deep.rounds(self.wire(), [candidate(tmp_path)], "zoom", ask, left=2)

        assert asked[0][1]["response_format"]["json_schema"]["schema"]["properties"][
            "next"]["enum"] == ["zoom", "answer"]

    def test_a_recipe_starts_with_a_scan(self, tmp_path):
        ask, asked = self.asker([])
        deep.rounds(self.wire(), [candidate(tmp_path)], "check", ask, left=2)

        assert asked[0][1]["response_format"]["json_schema"]["schema"]["properties"][
            "next"]["enum"] == ["scan", "answer"]
        assert "what went wrong" in json.dumps(asked[0][0])

    def test_layout_asks_for_a_layout_even_without_a_look(self, tmp_path):
        ask, _asked = self.asker([])
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "layout", ask, left=2)

        assert record.looks == 0
        assert '\\"caption\\"' in json.dumps(_asked[-1][0])
        assert "write no json" in json.dumps(messages[-1]).lower()

    def test_a_failed_ask_looks_no_more(self, tmp_path):
        messages, record = deep.rounds(self.wire(), [candidate(tmp_path)], "",
                                       lambda m, f: ("", "slow"), left=4)

        assert record.looks == 0 and messages == self.wire()

    def test_stop_looks_no_more(self, tmp_path):
        ask, asked = self.asker([])
        deep.rounds(self.wire(), [candidate(tmp_path)], "", ask, left=4, stopped=lambda: True)

        assert asked == []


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
        model = Model(monkeypatch, plans=[{"saw": "", "next": "answer"}])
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
        model = Model(monkeypatch, reply="The hat has a gold band.", plans=[
            {"saw": "", "next": "zoom", "picture": 1, "box": [400, 0, 1000, 500]},
            {"saw": "a gold band with stars", "next": "answer"}])
        send(conversation, "@deepvision what is on the hat?", "d-1", attachment=png())

        reply = model.replies()[-1]
        assert reply.saved is False, "the looks are never saved"
        assert pictures_in(reply) == 2, "the message's picture and the zoom"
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
            {"saw": "", "next": "colors", "picture": 1},
            {"saw": "red and blue", "next": "answer"}])
        send(conversation, "look", "d-4", attachment=png())
        send(conversation, "@deepvision.colors what colours?", "d-5")

        planned = [r for r in model.asked if (r.fields or {}).get("response_format", {})
                   .get("json_schema", {}).get("name") == "deep_vision"]
        assert planned, "the earlier picture was offered"
        assert "note of picture 1" in json.dumps(planned[0].messages)
        found = notes.listing("Ada")[0]["findings"]
        assert [(f["text"], f["tool"]) for f in found] == [("red and blue", "colors")]
