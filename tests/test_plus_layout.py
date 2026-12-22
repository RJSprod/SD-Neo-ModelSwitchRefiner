"""Conversation+'s BBox (mc_plus_layout, docs/28 §33): the layout a reply writes for a
Krea 2 or MOSS-Image macro, read leniently, and made into the image model's own --
Krea 2's Spatial Layout through the Txt2Img editor's composer, MOSS-Image's
model-facing layout as OpenMOSS documents it.
"""

from __future__ import annotations

import json
import math
import random

import pytest

import mc_plus_layout as layout


def openmoss_box(box, width, height):
    """OpenMOSS's rule for a box, from its USERGUIDE ("The compiler encloses fractional
    draft edges at pixel boundaries before subtracting the canvas center"): a top-left
    box in pixels, ``xyxy``, made ``yxyx`` from the centre, the near edges floored and
    the far ones raised -- with the compiler's rounding to nine places first."""
    x1, y1, x2, y2 = box
    return [math.floor(round(y1, 9)) - height // 2, math.floor(round(x1, 9)) - width // 2,
            math.ceil(round(y2, 9)) - height // 2, math.ceil(round(x2, 9)) - width // 2]


class TestMossImagesBoxes:
    def test_the_guides_own_example(self):
        # USERGUIDE: "on a 1536×1024 canvas, the draft box [176,224,800,864] becomes
        # [-288,-592,352,32] in the model prompt" -- the same box given as 0 to 1000.
        box = [176 * 1000 / 1536, 224 * 1000 / 1024, 800 * 1000 / 1536, 864 * 1000 / 1024]
        assert layout.moss_box(box, 1536, 1024) == [-288, -592, 352, 32]

    def test_every_box_as_the_guide_encloses_it(self):
        rng = random.Random(7)
        for _ in range(4000):
            width, height = rng.choice((512, 768, 832, 1024, 1216, 1536)), rng.choice((512, 832, 1024, 1344))
            left, right = sorted(rng.uniform(0, 1000) for _ in range(2))
            top, bottom = sorted(rng.uniform(0, 1000) for _ in range(2))
            if right - left < 2 or bottom - top < 2:
                continue
            pixels = [left * width / 1000, top * height / 1000, right * width / 1000, bottom * height / 1000]
            assert layout.moss_box([left, top, right, bottom], width, height) == \
                openmoss_box(pixels, width, height)

    def test_whole_numbers_on_a_grid_are_exact(self):
        # 0 to 1000 on a 1000-wide picture is the pixels themselves: nothing to enclose.
        assert layout.moss_box([0, 0, 1000, 1000], 1000, 1000) == [-500, -500, 500, 500]
        assert layout.moss_box([250, 500, 750, 1000], 1024, 1024) == [0, -256, 512, 256]

    def test_the_least_box_a_layout_holds_is_a_pixel_or_more(self):
        # read() keeps whole numbers with an area, so the narrowest is one unit of 1000.
        for width, height in ((512, 512), (1024, 1024), (1536, 640)):
            found = layout.moss_box([500, 500, 501, 501], width, height)
            assert found[2] > found[0] and found[3] > found[1]


class TestMossImagesLayout:
    def test_written_as_the_guide_shows_it(self):
        draft = {"caption": "A travel poster.", "background": "", "items": [
            {"label": "text", "caption": "A blue title.", "text": "EXPLORE", "box": [125, 94, 875, 218]},
            {"label": "object", "caption": "A mountain.", "box": [219, 313, 781, 875]}]}
        written = layout.moss_prompt(draft, 1024, 1024, "A travel poster.")
        # Compact, in the guide's order: summary, items, then the space and the order;
        # an item's label, caption, text and box.
        assert written == (
            '{"summary":{"caption":"A travel poster."},"items":['
            '{"label":"text","caption":"A blue title.","text":"EXPLORE","bbox":[-416,-384,-288,384]},'
            '{"label":"object","caption":"A mountain.","bbox":[-192,-288,384,288]}],'
            '"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}')

    def test_the_background_is_said_in_the_summary(self):
        draft = {"caption": "A knight.", "background": "a ruined chapel", "items": []}
        found = json.loads(layout.moss_prompt(draft, 1024, 1024, "A knight."))
        assert found["summary"]["caption"] == "A knight. Background: a ruined chapel"
        alone = json.loads(layout.moss_prompt(dict(draft, caption=""), 1024, 1024, ""))
        assert alone["summary"]["caption"] == "a ruined chapel"

    def test_its_own_words_are_kept_as_written(self):
        draft = {"caption": "Café, «Ὀδυσσεύς»", "background": "", "items": []}
        written = layout.moss_prompt(draft, 512, 512, draft["caption"])
        assert "Café, «Ὀδυσσεύς»" in written


class TestKrea2sLayout:
    def test_it_is_the_spatial_editors_own(self):
        from prompt_master.krea import spatial

        draft = layout.read('{"caption": "a knight at dusk", "background": "a ruined chapel", '
                            '"items": [{"label": "character", "caption": "a knight in armour", '
                            '"box": [300, 200, 700, 950]}, {"label": "text", "caption": "gold letters", '
                            '"text": "VALOR", "box": [100, 40, 900, 160]}]}')
        written = layout.krea_prompt(draft, 832, 1248, "a knight at dusk")
        found = json.loads(written)
        assert found["aspect_ratio"] == spatial.aspect_ratio(832, 1248)
        assert found["high_level_description"] == "a knight at dusk"
        deconstruction = found["compositional_deconstruction"]
        assert deconstruction["background"] == "a ruined chapel"
        elements = deconstruction["elements"]
        assert len(elements) == 2
        texts = [element for element in elements if element.get("text")]
        assert texts and texts[0]["text"] == "VALOR"

    def test_prompt_for_goes_by_the_family(self):
        draft = layout.read('{"caption": "a cup", "items": [{"label": "object", "caption": "a cup", '
                            '"box": [100, 100, 900, 900]}]}')
        moss = json.loads(layout.prompt_for(layout.MOSS, draft, 1024, 1024))
        krea = json.loads(layout.prompt_for(layout.KREA2, draft, 1024, 1024))
        assert moss["bbox_format"] == "yxyx" and "compositional_deconstruction" in krea


class TestWhatTheModelWrote:
    def test_its_json_is_read_leniently(self):
        found = layout.read('Here it is:\n```json\n{"caption": "two people", "items": ['
                            '{"label": "person", "caption": "a woman", "box": [100, 100, 500, 900]},\n'
                            '{"label": "subject", "caption": "a man", "box": [500, 100, 900, 900]},]}\n```')
        assert [item["label"] for item in found["items"]] == ["character", "character"]
        assert found["caption"] == "two people"

    def test_plain_words_are_no_layout(self):
        assert layout.read("a cat on a mat, golden hour") is None
        assert layout.read("") is None
        assert layout.read("{not json at all") is None

    def test_a_box_is_clamped_ordered_and_needs_an_area(self):
        found = layout.read('{"caption": "c", "items": ['
                            '{"caption": "a", "box": [900, 1200, -50, 300]},'
                            '{"caption": "b", "box": [100, 100, 100, 500]},'
                            '{"caption": "c", "box": [1, 2, 3]}]}')
        assert [item["box"] for item in found["items"]] == [[0, 300, 900, 1000]]
        assert len(found["notes"]) == 2

    def test_a_text_box_without_its_words_is_an_object(self):
        found = layout.read('{"caption": "c", "items": [{"label": "text", "caption": "a sign", '
                            '"box": [10, 10, 90, 90]}]}')
        assert found["items"][0]["label"] == "object" and "text" not in found["items"][0]

    def test_an_item_that_says_nothing_is_left_out(self):
        found = layout.read('{"caption": "c", "items": [{"label": "object", "box": [10, 10, 90, 90]}]}')
        assert found["items"] == [] and found["notes"]

    def test_at_most_twenty_four_boxes_as_krea_2_takes(self):
        from prompt_master.krea import spatial

        assert layout.MAX_ITEMS == spatial.MAX_REGIONS == 24
        items = ",".join('{"caption": "x%d", "box": [10, 10, 90, 90]}' % at for at in range(30))
        found = layout.read('{"caption": "many", "items": [%s]}' % items)
        assert len(found["items"]) == layout.MAX_ITEMS
        assert any("first" in note for note in found["notes"])

    def test_a_caption_alone_is_a_layout_without_boxes(self):
        found = layout.read('{"caption": "a quiet lake"}')
        assert found == {"caption": "a quiet lake", "background": "", "items": [], "notes": []}

    def test_boxes_alone_describe_the_whole(self):
        found = layout.read('{"items": [{"caption": "a fox", "box": [0, 0, 500, 500]}]}')
        assert found["caption"] == "a fox"


class TestPeopleAndTheirParts:
    """Every person with "a box for the head, body, and limbs" (2026-12-18)."""

    @staticmethod
    def read(*items):
        return layout.read(json.dumps({"caption": "c", "items": list(items)}))

    def test_a_persons_number_and_part_are_kept(self):
        found = self.read(
            {"label": "character", "person": 1, "caption": "a knight", "box": [0, 0, 500, 900]},
            {"label": "character", "person": 1, "part": "head", "caption": "a helmet",
             "box": [200, 0, 300, 120]},
            {"label": "character", "person": 1, "part": "body", "caption": "a breastplate",
             "box": [150, 120, 350, 450]})
        assert found["items"][1] == {"label": "character", "caption": "a helmet",
                                     "box": [200, 0, 300, 120], "person": 1, "part": "head"}
        assert found["notes"] == []

    @pytest.mark.parametrize("written, part", [
        ("torso", "body"), ("Left_Arm", "left arm"), ("right-leg", "right leg"), ("face", "head"),
        ("l arm", "left arm"), ("tail", "")])
    def test_a_part_is_read_leniently(self, written, part):
        found = self.read({"label": "character", "person": "person 2", "part": written,
                           "caption": "x", "box": [0, 0, 10, 10]})
        assert found["items"][0].get("part", "") == part
        assert found["items"][0]["person"] == 2

    def test_a_part_is_a_character_whatever_its_label(self):
        found = self.read({"label": "object", "person": 1, "part": "head", "caption": "x",
                           "box": [0, 0, 10, 10]})
        assert found["items"][0]["label"] == "character"

    def test_a_part_that_names_no_person_is_the_only_persons(self):
        found = self.read(
            {"label": "character", "caption": "a knight", "box": [0, 0, 500, 900]},
            {"label": "character", "part": "head", "caption": "a helmet", "box": [0, 0, 10, 10]})
        assert found["items"][1]["person"] == 1 and found["items"][1]["part"] == "head"

    def test_with_two_people_a_part_that_names_neither_is_no_part(self):
        found = self.read(
            {"label": "character", "person": 1, "caption": "a", "box": [0, 0, 100, 900]},
            {"label": "character", "person": 2, "caption": "b", "box": [500, 0, 600, 900]},
            {"label": "character", "part": "head", "caption": "a hat", "box": [0, 0, 10, 10]})
        assert "part" not in found["items"][2] and "person" not in found["items"][2]

    def test_a_part_that_is_not_there_is_not_asked_for(self):
        found = self.read(
            {"label": "character", "person": 1, "caption": "a portrait cut at the chest",
             "box": [200, 100, 800, 1000]},
            {"label": "character", "person": 1, "part": "head", "caption": "smiling",
             "box": [350, 100, 650, 500]})
        assert found["notes"] == [] and len(found["items"]) == 2

    def test_the_image_model_reads_each_part_as_that_persons_after_the_person(self):
        draft = self.read(
            {"label": "character", "person": 1, "part": "left arm", "caption": "raised, a torch",
             "box": [100, 0, 200, 400]},
            {"label": "object", "caption": "a tree", "box": [800, 0, 1000, 1000]},
            {"label": "character", "person": 1, "caption": "a knight", "box": [0, 0, 500, 900]})
        krea = json.loads(layout.krea_prompt(draft, 1024, 1024, "a knight"))
        descs = [element["desc"] for element in krea["compositional_deconstruction"]["elements"]]
        assert descs[0].startswith("a tree")
        assert descs[1].startswith("person 1: a knight")
        assert descs[2].startswith("person 1's left arm: raised, a torch")
        moss = json.loads(layout.moss_prompt(draft, 1024, 1024, "a knight"))
        assert [item["caption"] for item in moss["items"]] == [
            "a tree", "person 1: a knight", "person 1's left arm: raised, a torch"]

    @pytest.mark.parametrize("item, said", [
        ({"caption": "a tree"}, "a tree"),
        ({"caption": "head", "person": 1, "part": "head"}, "person 1's head"),
        ({"caption": "person 1's head: a helmet", "person": 1, "part": "head"},
         "person 1's head: a helmet"),
        ({"caption": "", "person": 3}, "person 3")])
    def test_what_an_item_says(self, item, said):
        assert layout.item_words(item) == said


class TestWhatStandsInTheDescription:
    def test_literals_and_drawn_lines_in_their_places(self):
        draft = {"caption": "a knight", "items": []}
        assert layout.described(draft, ["low angle"], ["film grain"],
                                {"positive": "masterpiece", "negative": "sharp"}) == \
            "masterpiece, low angle, a knight, film grain, sharp"

    def test_nothing_empty_is_joined(self):
        draft = {"caption": "a knight,", "items": []}
        assert layout.described(draft, ["", "  "], [], {"positive": "", "negative": None}) == "a knight"

    def test_the_drawn_lines_reach_the_image_models_prompt(self):
        draft = layout.read('{"caption": "a knight", "items": [{"caption": "a knight", "box": [0, 0, 500, 500]}]}')
        moss = json.loads(layout.prompt_for(layout.MOSS, draft, 1024, 1024, before=["low angle"],
                                            after=["film grain"], literals={"positive": "masterpiece"}))
        assert moss["summary"]["caption"] == "masterpiece, low angle, a knight, film grain"
        krea = json.loads(layout.prompt_for(layout.KREA2, draft, 1024, 1024, before=["low angle"]))
        assert krea["high_level_description"] == "low angle, a knight"


class TestWhichMacrosTakeOne:
    @pytest.mark.parametrize("family, kind, takes", [
        ("krea2", "image", True), ("krea2", "edit", True), ("moss", "image", True),
        ("moss", "edit", False), ("moss", "ref", True), ("krea2", "ref", False), ("ltx23", "video", False), ("minimax_h3", "frame_video", False),
        ("", "image", False)])
    def test_by_family_and_kind(self, family, kind, takes):
        assert layout.takes_layout({"family": family, "kind": kind}) is takes

    def test_nothing_else_takes_one(self):
        assert layout.takes_layout(None) is False
        assert layout.takes_layout("krea2") is False


class TestWhatTheModelIsAsked:
    def test_the_note_shows_the_shape_and_the_rule(self):
        assert '"box": [left, top, right, bottom]' in layout.NOTE
        assert "0 to 1000" in layout.NOTE and '<macro name="NAME">' in layout.NOTE

    def test_the_refine_pass_asks_for_the_json_alone(self):
        assert layout.REFINE.endswith("Reply with the JSON alone.")
        assert layout.SHAPE in layout.REFINE

    def test_every_person_must_have_a_head_a_body_and_each_limb(self):
        assert ('Every person must have a character item with "person"' in layout.BOXES)
        assert "head, body, left arm, right arm, left leg and right leg" in layout.BOXES
        assert 'one item for each of their parts that is in the picture' in layout.BOXES
        assert ("A part that is not in the picture -- outside it, or hidden entirely -- has "
                "no box: a portrait cut at the chest has no leg boxes.") in layout.BOXES
        assert '"part": "head"' in layout.SHAPE and '"person": 1' in layout.SHAPE
        assert layout.BOXES in layout.NOTE and layout.BOXES in layout.REFINE

