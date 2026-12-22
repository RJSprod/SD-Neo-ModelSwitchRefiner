"""A macro's sizes: what its generator allows, and the recommended ones the model picks
from (docs/28 §49).

The user, 2026-12-12: "the resolution needs to be based on what the generator deeme
acceptable ... for an image, the allowed settings are only those i could have set myself
in forge neo, and same with video, has to be one of wan2gp allowable resolution ... the
macro should have a "allowable resolutions table" ... from that list of allowable, our LLM
should be left to decide from whast is recommmended... which is a subset table".

So a Forge macro's sizes are the ones its tab's Width and Height sliders take, and a WanGP
macro's the ones WanGP's Resolution list offers for its model (Mini Paint NEO's bridge
1.24.0). The model is told the recommended ones -- the common shapes at 1, 1.5 and 2
megapixels on Forge's grid, the ones WanGP calls recommended -- and anything else asked
runs at the nearest size allowed, said on its card.
"""

from __future__ import annotations

import math

import pytest

import mc_llm_paths
import mc_plus
import mc_plus_forge as forge
import mc_plus_macros as macros
import mc_plus_size as size
from mc_llm_conversation_store import Key
from test_plus_forge import Control, clean, host, sheet_tab  # noqa: F401

SETTINGS = {"tab": "txt2img", "checkpoint": "krea2.safetensors", "modules": [],
            "frozen": {"values": ["a cat"], "descriptors": [{"fixed": 1, "type": "Textbox"}]}}
WANGP_SETTINGS = {"snapshot": {"model_type": "ltx23"}, "target": {"model": "ltx23"}, "model": "ltx23"}
SHEET = [{"key": "size", "name": "Size", "value": "1024x768", "type": "size"},
         {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 27, "min": 1, "max": 150,
          "step": 1},
         {"key": "seed", "name": "Seed", "value": 1234, "type": "int", "at": 31}]
WANGP_SHEET = [{"key": "size", "name": "resolution", "value": "832x480", "type": "size"},
               {"key": "num_inference_steps", "name": "num_inference_steps", "value": 8, "type": "int"},
               {"key": "seed", "name": "seed", "value": -1, "type": "int"}]
RESOLUTIONS = {"block": 16, "presets": [
    {"value": "1920x1088", "label": "1080p (16:9)", "recommended": False},
    {"value": "1088x1920", "label": "1080p (9:16)", "recommended": False},
    {"value": "1280x720", "label": "720p (16:9)", "recommended": True},
    {"value": "720x1280", "label": "720p (9:16)", "recommended": True},
    {"value": "960x960", "label": "720p (1:1)", "recommended": True},
    {"value": "832x480", "label": "480p (16:9)", "recommended": True},
    {"value": "480x832", "label": "480p (9:16)", "recommended": True}]}
"""WanGP's list of a model's sizes as Mini Paint NEO's bridge 1.24.0 hands it over."""


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    return tmp_path


def made(name="krea.cat", target="txt2img", family="krea2", kind="image", **fields):
    settings = WANGP_SETTINGS if target == "wangp" else dict(SETTINGS, tab=target)
    fields.setdefault("sheet", WANGP_SHEET if target == "wangp" else SHEET)
    return macros.create(target=target, family=family, kind=kind, name=name, settings=dict(settings),
                         **fields)


def forge_record(target="txt2img", **fields):
    return dict({"target": target, "name": "krea.cat", "sheet": []}, **fields)


def wangp_record(resolutions=RESOLUTIONS, **fields):
    return dict({"target": "wangp", "name": "ltx.walk", "sheet": [], "resolutions": resolutions},
                **fields)


def sliders(monkeypatch, tab="txt2img", low=64, high=4096, step=64):
    """Generate's Width and Height sliders as Forge built them, wired."""
    width = Control(tab + "_width", 1024, kind="Slider")
    height = Control(tab + "_height", 1024, kind="Slider")
    for slider in (width, height):
        slider.minimum, slider.maximum, slider.step = low, high, step
    monkeypatch.setitem(forge._wired, tab, {"inputs": [Control("", None, kind="State"), width, height]})
    return width, height


# ------------------------------------------------------------------- Forge's --


class TestWhatForgesSlidersTake:
    def test_its_sizes_are_the_sliders_own_read_off_them(self, monkeypatch):
        sliders(monkeypatch, step=8)
        assert forge.size_limits("txt2img") == {"min": 64, "max": 4096, "step": 8}
        assert size.limits(forge_record()) == {"min": 64, "max": 4096, "step": 8}
        # Not wired: nothing to read.
        assert forge.size_limits("img2img") is None

    def test_two_sliders_that_differ_are_held_to_their_common_ground(self, monkeypatch):
        width, height = sliders(monkeypatch)
        height.maximum, height.step = 2048, 128
        assert forge.size_limits("txt2img") == {"min": 64, "max": 2048, "step": 128}
        width.minimum = 256
        assert forge.size_limits("txt2img") == {"min": 256, "max": 2048, "step": 128}
        height.minimum = 4097
        assert forge.size_limits("txt2img") is None

    def test_a_slider_that_says_no_range_is_no_answer(self, monkeypatch):
        width, _ = sliders(monkeypatch)
        width.step = None
        assert forge.size_limits("txt2img") is None
        width.step, width.minimum = 64, 0
        assert forge.size_limits("txt2img") is None

    def test_else_what_the_snapshot_kept_else_forge_neos_own(self):
        held = forge_record(sheet=[{"key": "size", "value": "1024x1024", "type": "size",
                                    "min": 64, "max": 2048, "step": 32}])
        assert size.limits(held) == {"min": 64, "max": 2048, "step": 32}
        assert size.limits(forge_record()) == {"min": 64, "max": 4096, "step": 64}
        assert size.limits(forge_record("img2img")) == {"min": 64, "max": 2048, "step": 64}

    def test_a_snapshot_keeps_what_its_sliders_take_on_its_size_row(self, host, monkeypatch):
        tab = sheet_tab(monkeypatch, host)
        for name in ("width", "height"):
            slider = tab.inputs[tab.at[name]]
            slider.minimum, slider.maximum, slider.step = 64, 4096, 32
        (row, *_) = forge.sheet_of("txt2img", tab.frozen["values"])
        assert row == {"key": "size", "name": "Size", "value": "1024x768", "type": "size",
                       "min": 64, "max": 4096, "step": 32}

    def test_a_size_is_the_sliders_minimum_and_a_whole_number_of_steps(self):
        held = {"min": 64, "max": 4096, "step": 64}
        assert size.snap(1000, held) == 1024 and size.snap(990, held) == 960
        # Half a step goes up, as Gradio's own slider rounds.
        assert size.snap(1024 + 32, held) == 1088 and size.snap(1024 + 31, held) == 1024
        assert size.snap(10, held) == 64 and size.snap(9000, held) == 4096
        odd = {"min": 100, "max": 1000, "step": 64}
        # A range its steps do not reach the end of stops at its last step.
        assert size.snap(1000, odd) == 100 + 14 * 64 == 996
        assert size.snap(170, odd) == 164

    def test_the_recommended_sizes_are_the_common_shapes_at_1_1_5_and_2_megapixels(self):
        rows = size.table(forge_record())
        assert len(rows) == 27
        assert [row["group"] for row in rows[::9]] == ["1 MP", "1.5 MP", "2 MP"]
        assert [row["label"] for row in rows[:9]] == ["1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16",
                                                      "21:9", "9:21"]
        assert [row["value"] for row in rows[:9]] == [
            "1024x1024", "1152x896", "896x1152", "1280x832", "832x1280", "1344x768", "768x1344",
            "1536x640", "640x1536"]
        assert [row["value"] for row in rows if row["group"] == "2 MP"][:6] == [
            "1472x1472", "1664x1280", "1280x1664", "1792x1152", "1152x1792", "1920x1088"]
        for row in rows:
            # "resolution is in increments of 8": these are of Forge's 64.
            assert row["width"] % 64 == 0 and row["height"] % 64 == 0
            assert row["value"] == f"{row['width']}x{row['height']}" and row["on"] is True
            area = {"1 MP": 1.0, "1.5 MP": 1.5, "2 MP": 2.0}[row["group"]] * size.MEGAPIXEL
            assert abs(row["width"] * row["height"] - area) / area < 0.12

    def test_on_a_finer_grid_its_sizes_follow_it(self, monkeypatch):
        sliders(monkeypatch, step=8)
        rows = size.table(forge_record())
        sixteen_nine = next(row for row in rows if row["group"] == "1 MP" and row["label"] == "16:9")
        assert (sixteen_nine["width"], sixteen_nine["height"]) == (1368, 768)
        assert all(row["width"] % 8 == 0 and row["height"] % 8 == 0 for row in rows)

    def test_a_size_twice_on_a_coarse_grid_is_one_row(self, monkeypatch):
        sliders(monkeypatch, step=256)
        values = [row["value"] for row in size.table(forge_record())]
        assert len(values) == len(set(values)) < 27

    def test_a_size_it_does_not_take_runs_at_the_nearest_and_says_so(self):
        assert size.fit(forge_record(), 1344, 768) == (1344, 768, "")
        assert size.fit(forge_record(), 1000, 777) == (
            1024, 768, "1000x777 is not a size Forge's sliders take (64 to 4096, in steps of 64): it "
                       "ran at 1024x768.")
        # Img2Img's sliders stop at 2048.
        assert size.fit(forge_record("img2img"), 4000, 3000)[:2] == (2048, 2048)


# ------------------------------------------------------------------- WanGP's --


class TestWhatWanGPsListOffers:
    def test_the_recommended_sizes_are_the_ones_wangp_calls_recommended(self):
        rows = size.table(wangp_record())
        assert [(row["value"], row["label"], row["group"]) for row in rows] == [
            ("1280x720", "16:9", "720p"), ("720x1280", "9:16", "720p"), ("960x960", "1:1", "720p"),
            ("832x480", "16:9", "480p"), ("480x832", "9:16", "480p")]

    def test_a_size_of_its_list_runs_as_it_is_and_another_at_the_nearest(self):
        record = wangp_record()
        # One WanGP offers but does not recommend is still one it takes.
        assert size.fit(record, 1920, 1088) == (1920, 1088, "")
        assert size.fit(record, 1200, 700) == (
            1280, 720, "1200x700 is not a size WanGP offers for this model: it ran at 1280x720, the nearest.")
        # The nearest shape before the nearest area: 1010x770 is nearer a square than 16:9.
        assert size.fit(record, 1010, 770)[:2] == (960, 960)
        # The nearest group, then the nearest shape, then the nearest area, as WanGP's own.
        assert size.fit(record, 900, 900)[:2] == (960, 960)
        # A square of 480p's pixels stays in 480p, which has no square: WanGP's own order.
        assert size.fit(record, 700, 700)[:2] == (832, 480)
        assert size.fit(record, 500, 900)[:2] == (480, 832)
        assert size.fit(record, 3000, 1700)[:2] == (1920, 1088)

    def test_in_one_group_the_nearest_shape_wins_over_the_nearest_area(self):
        """960x900 is nearer 1280x720's pixels and nearer 1024x1024's shape: WanGP takes the
        shape (its ``closest_resolution``)."""
        record = wangp_record(resolutions={"block": 16, "presets": [
            {"value": "1280x720", "label": "720p (16:9)", "recommended": True},
            {"value": "1024x1024", "label": "720p (1:1)", "recommended": True}]})
        assert size.fit(record, 960, 900)[:2] == (1024, 1024)

    def test_a_macro_taken_before_wangp_said_its_sizes_offers_none(self):
        record = wangp_record(resolutions=None)
        with pytest.raises(size.Unknown) as said:
            size.fit(record, 1280, 720)
        assert str(said.value) == ("WanGP has not said which sizes @ltx.walk can make: reinstall the "
                                   "bridge from the WanGP tab, then Retake snapshot on the macro. It ran "
                                   "at its own size.")
        assert size.table(record) == [] and size.model_line(record) == ""
        assert size.allowed_words(record).startswith("Not known yet: reinstall the bridge")

    def test_a_forge_macro_keeps_no_list_of_wangps(self):
        record = made()
        found = macros._read()
        for one in found["macros"]:
            one["resolutions"] = RESOLUTIONS
        macros._write(found)
        assert macros.get(record["id"])["resolutions"] is None

    def test_wangps_list_is_kept_as_it_was_said(self):
        raw = dict(RESOLUTIONS, locked=True, max_width=1920, max_height=1088, min_pixels=0,
                   budget=1048576)
        raw["presets"] = RESOLUTIONS["presets"] + [{"value": "big", "label": "x"}, "junk",
                                                   {"value": "9000x9000", "label": "too big"}]
        kept = macros._clean_resolutions(raw)
        assert kept["block"] == 16 and kept["locked"] is True and kept["budget"] == 1048576
        assert [preset["value"] for preset in kept["presets"]] == [
            preset["value"] for preset in RESOLUTIONS["presets"]]
        assert macros._clean_resolutions({"presets": []}) is None
        assert macros._clean_resolutions("x") is None


# -------------------------------------------------------------- the tables --


class TestTheTable:
    def test_a_size_unticked_is_not_offered_to_the_model(self):
        record = forge_record(sizes_off=["1344x768", "1024×1024", "junk"])
        rows = {row["value"]: row["on"] for row in size.table(record)}
        assert rows["1344x768"] is False and rows["1024x1024"] is False and rows["1152x896"] is True
        assert "1344x768" not in size.model_line(record) and "1152x896 (4:3)" in size.model_line(record)
        assert len(size.offered(record)) == 25

    def test_the_sizes_unticked_are_kept_once_in_order(self):
        assert size.clean_sizes_off(["1344x768", "1344 x 768", "x", 5, "640×480"]) == ["1344x768", "640x480"]
        assert len(size.clean_sizes_off([f"{n}x64" for n in range(64, 1000)])) == size.MAX_SIZES_OFF
        assert size.clean_sizes_off("1344x768") == []

    def test_the_model_is_told_them_by_area(self):
        line = size.model_line(forge_record())
        assert line.startswith("1 MP: 1024x1024 (1:1), 1152x896 (4:3), ")
        assert "; 1.5 MP: 1280x1280 (1:1), " in line and "; 2 MP: 1472x1472 (1:1), " in line
        assert size.model_line(wangp_record(), " / ") == (
            "720p: 1280x720 (16:9), 720x1280 (9:16), 960x960 (1:1) / 480p: 832x480 (16:9), "
            "480x832 (9:16)")

    def test_a_size_is_named_by_its_tables_shape_else_by_its_own(self):
        assert size.named(forge_record(), 1344, 768) == "16:9"
        assert size.named(wangp_record(), 832, 480) == "16:9"
        assert size.shape_of(1920, 1088) == "16:9" and size.shape_of(640, 480) == "4:3"
        assert size.shape_of(1000, 777) == "1.29:1" and size.shape_of(777, 1000) == "1:1.29"
        # The golden ratio is its own number.
        assert size.shape_of(1296, 800) == "1.62:1"
        assert size.shape_of(0, 5) == ""

    def test_a_size_is_written_one_way(self):
        assert size.parse("1344x768") == (1344, 768) == size.parse(" 1344 × 768 ")
        assert size.parse("1344*768") == (1344, 768) and size.parse("1344,768") == (1344, 768)
        assert size.parse("big") is None and size.parse(None) is None and size.parse("1x2") is None
        assert size.text(1344.0, 768) == "1344x768"

    def test_what_its_generator_allows_is_said_on_its_form(self, monkeypatch):
        assert size.allowed_words(forge_record()) == ("What Forge's sliders take: 64 to 4096 a side, in "
                                                      "steps of 64.")
        assert size.allowed_words(wangp_record()) == "The 7 sizes WanGP's Resolution list offers for this model."


# ------------------------------------------------------------------ a macro --


class TestAMacrosSizes:
    def test_its_form_is_given_them(self):
        shown = macros.public(made(sizes_off=["1344x768"]))
        assert len(shown["size_table"]) == 27 and shown["size_limits"] == {"min": 64, "max": 4096, "step": 64}
        assert {row["value"]: row["on"] for row in shown["size_table"]}["1344x768"] is False
        assert shown["allowed_sizes"].startswith("What Forge's sliders take")
        wangp = macros.public(made("ltx.walk", target="wangp", family="ltx23", kind="video",
                                   resolutions=RESOLUTIONS))
        assert [row["value"] for row in wangp["size_table"]][:2] == ["1280x720", "720x1280"]
        assert wangp["size_limits"] is None and wangp["resolutions"]["block"] == 16

    def test_a_size_set_by_hand_is_one_its_generator_takes(self):
        record = made()
        with pytest.raises(macros.Refused) as said:
            macros.update(record["id"], {"size": {"width": 1000, "height": 1000}})
        assert str(said.value) == "1000x1000 is not a size Forge's sliders take: the nearest is 1024x1024."
        assert macros.update(record["id"], {"size": {"width": 1344, "height": 768}})["size"]["width"] == 1344
        # The size its snapshot ran at is its own, on any grid.
        assert macros.update(record["id"], {"size": {"width": 1024, "height": 768}})["size"]["height"] == 768
        odd = made("krea.odd", sheet=[dict(SHEET[0], value="1000x777")] + SHEET[1:])
        assert macros.update(odd["id"], {"size": {"width": 1000, "height": 777}})["size"]["width"] == 1000
        wangp = made("ltx.walk", target="wangp", family="ltx23", kind="video", resolutions=RESOLUTIONS)
        with pytest.raises(macros.Refused, match="1000x600 is not a size WanGP offers for this model: "
                                                 "the nearest is 1280x720."):
            macros.update(wangp["id"], {"size": {"width": 1000, "height": 600}})

    def test_a_size_it_has_already_is_kept_and_one_from_its_picture_is_an_area(self):
        record = made(kind="image")
        # A size saved before sizes were asked, on the old grid of 16: kept as it is.
        found = macros._read()
        for one in found["macros"]:
            one["size"] = {"width": 832, "height": 1248, "mode": "fixed"}
        macros._write(found)
        kept = macros.update(record["id"], {"label": "kept", "size": {"width": 832, "height": 1248}})
        assert kept["size"] == {"width": 832, "height": 1248, "mode": "fixed"} and kept["label"] == "kept"
        edit = made("moss.edit", target="img2img", family="moss", kind="edit")
        assert macros.update(edit["id"], {"size": {"width": 1000, "height": 1000, "mode": "picture"}})[
            "size"]["mode"] == "picture"
        # A WanGP macro whose sizes are not known takes a size as it is.
        unknown = made("ltx.old", target="wangp", family="ltx23", kind="video")
        assert macros.update(unknown["id"], {"size": {"width": 1000, "height": 600}})["size"]["width"] == 1000

    def test_a_calls_size_written_as_the_model_was_shown_it_is_its_two_numbers(self):
        """2026-12-21: "the macro are not able to properly grab what the LLM wants for
        resolution" -- a call wrote size="1920x1088 (16:9)", as its macro's sizes are listed
        to the model, and was refused and run at the macro's own size."""
        record = made()
        for written in ("1344x768 (16:9)", "1344 x 768 16:9", "1344×768", "1344px x 768px"):
            assert macros.changes(record, {"size": written}) == ({"size": "1344x768"}, []), written
        # WanGP's labels hold a bracket of their own.
        assert size.parse("1920x1088 (1080p (16:9))") == (1920, 1088)
        # Still two numbers, and nothing else after them.
        kept, notes = macros.changes(record, {"size": "1344x768 please"})
        assert kept == {} and notes == [
            'size is two numbers, as 1024x768, not "1344x768 please". It ran as the macro has it.']

    def test_the_sizes_unticked_are_edited_as_a_list(self):
        record = made()
        assert macros.update(record["id"], {"sizes_off": ["1344x768", "1344x768"]})["sizes_off"] == ["1344x768"]
        with pytest.raises(macros.Refused, match="are a list"):
            macros.update(record["id"], {"sizes_off": "1344x768"})
        # A retake keeps them, and takes WanGP's list again.
        wangp = made("ltx.walk", target="wangp", family="ltx23", kind="video", sizes_off=["832x480"])
        assert wangp["sizes_off"] == ["832x480"] and wangp["resolutions"] is None
        again = macros.retake(wangp["id"], target="wangp", family="ltx23", settings=dict(WANGP_SETTINGS),
                              sheet=WANGP_SHEET, resolutions=RESOLUTIONS)
        assert again["sizes_off"] == ["832x480"] and again["resolutions"]["presets"][0]["value"] == "1920x1088"


# ------------------------------------------------------ what the model is told --


class TestWhatTheModelIsTold:
    @pytest.fixture
    def plus(self):
        found = Key(character="Ada", thread_id="t1")
        mc_plus.set_state(found, on=True)
        return found

    def test_a_macro_whose_size_it_may_set_lists_its_sizes_in_its_reference(self, plus):
        # 2026-12-22: "having every width and height possible for a macro in the cache is a
        # waste!" -- its sizes and how to write one go with its reference, never in the
        # system prompt.
        cat = made()
        note = mc_plus.plus_note(plus)
        assert "1024x1024" not in note and mc_plus.SIZE_RULE not in note
        assert mc_plus.SEED_RULE not in note
        block = mc_plus.guide_block(cat, key=plus)
        assert "Its sizes, by area: 1 MP: 1024x1024 (1:1)," in block
        assert ('A size is written size="WIDTHxHEIGHT", the two numbers alone, and is one of its '
                "sizes here.") in block
        assert 'seed="same" fixes the seed the macro last used here' in block
        assert mc_plus.settable_keys(cat) == ["size", "seed"]

    def test_one_whose_sizes_wangp_has_not_said_is_not_offered_a_size(self, plus):
        walk = made("ltx.walk", target="wangp", family="ltx23", kind="video")
        block = mc_plus.guide_block(walk, key=plus)
        assert "You may change its seed, only when the user asks" in block
        assert "A size is written" not in block and 'seed="same"' in block

    def test_nothing_ticked_tells_it_nothing_of_sizes_or_seeds(self, plus):
        block = mc_plus.guide_block(made(editable=[]), key=plus)
        assert "A size is written" not in block and 'seed="same"' not in block
        assert "Its sizes" not in block

    def test_with_every_size_unticked_a_calls_size_is_the_macros(self, plus):
        """Unticking every recommended size locks the size as unticking Size does: the model
        is not offered one, and one it writes anyway is left out, said on its card."""
        cat = made()
        every = [row["value"] for row in size.table(cat)]
        cat = macros.update(cat["id"], {"sizes_off": every})
        assert "size" in cat["editable"] and size.offered(cat) == []
        assert mc_plus.settable_keys(cat) == ["seed"] and macros.allowed_keys(cat) == {"seed"}
        kept, notes = macros.changes(cat, {"size": "1344x768", "seed": "same"})
        assert kept == {"seed": "same"}
        assert notes == ["@krea.cat does not let the model change size: it ran as the macro has it."]
        assert mc_plus._settings_kept(cat, {"size": "1344x768"}) == ({}, {"size": "1344x768"})
        import mc_plus_jobs

        assert mc_plus_jobs._allowed(cat, {"size": "1344x768", "seed": 5}) == {"seed": 5}
        # One size ticked again, and a call's size is the model's to choose once more.
        cat = macros.update(cat["id"], {"sizes_off": every[1:]})
        assert macros.allowed_keys(cat) == {"size", "seed"}
        assert macros.changes(cat, {"size": "1344x768"})[0] == {"size": "1344x768"}

    def test_a_wangp_macro_whose_sizes_are_not_known_keeps_a_calls_size_to_say_why(self):
        """It offers no size, and a size the model writes anyway runs at the macro's own with
        the sentence that says to reinstall the bridge -- not as a setting it may not change."""
        walk = made("ltx.walk", target="wangp", family="ltx23", kind="video")
        assert size.resolutions_of(walk) is None and mc_plus.settable_keys(walk) == ["seed"]
        assert macros.allowed_keys(walk) == {"size", "seed"}
        assert macros.changes(walk, {"size": "1280x720"}) == ({"size": "1280x720"}, [])
        listed = macros.update(walk["id"], {"resolutions": RESOLUTIONS,
                                            "sizes_off": [row["value"] for row in size.wangp_table(RESOLUTIONS)]})
        assert macros.allowed_keys(listed) == {"seed"}

    def test_its_guide_block_says_its_sizes_by_area_when_a_size_is_asked(self):
        record = made()
        lines = mc_plus.settings_lines(record)
        assert lines[0] == ('You may change its size and seed, only when the user asks: put the change '
                            'in the call, as <macro name="krea.cat" size="...">the prompt</macro>.')
        # Its size and the sizes it may choose go with a message that asks about a size
        # (2026-12-12: "I don't want the model to store any of its settings or data in our
        # cache if it's not requested to be changed or read").
        assert not any("1024x768" in line or "by area" in line for line in lines)
        # Its own size set by hand, and a value an update saved, are the ones it runs at.
        record = macros.update(record["id"], {"size": {"width": 1344, "height": 768},
                                              "editable": ["size", "steps", "seed"]})
        record = macros.update(record["id"], {"saved": {"steps": 40}})
        lines = mc_plus.settings_lines(record, asked=mc_plus.asked_in("wider, and 10 more steps"))
        assert 'As the user asked, as they are now: size="1344x768"; steps=40.' in lines
        assert lines[-1] == "Its sizes, by area: " + size.model_line(record) + "."

    def test_a_result_line_says_neither_the_size_nor_the_seed_it_ran_at(self):
        # What the model reads back of every run from then on: until 2026-12-12 it said
        # both, and so put them in the conversation's history whether or not the user ever
        # asked ("If I don't ever ask about the seed, the model should never put it into the
        # history of my conversation"). A message that asks is told them.
        job = {"state": "done", "macro": "krea.cat", "outputs": [{"kind": "image", "number": 2, "seed": 77}],
               "size": {"width": 1344, "height": 768, "shape": "16:9", "asked": "", "note": ""},
               "seed": 77, "changes": {"steps": 40, "size": "1344x768", "seed": 77}}
        assert mc_plus.result_line(job) == "[@image.2 made by @krea.cat with steps=40]"
        job["size"]["asked"] = "1000x777"
        assert mc_plus.result_line(job) == "[@image.2 made by @krea.cat with steps=40]"
