"""Conversation+'s macros: what a snapshot is saved as, and what may be changed of it.

docs/28-conversation-plus.md. A macro is a snapshot of Txt2Img, Img2Img or WanGP
kept under a name, with a kind (a new image, an image edit, a new video, a first
frame to video), a family (MOSS-Image, Krea 2, MiniMax H3, LTX 2.3, LTX 2.5), a
guide to prompting its model, and only its size, its LoRAs and its prompt (the
model's, or fixed) to edit -- "most of the settings should be hidden".
"""

from __future__ import annotations

import json

import pytest

import mc_llm_paths
import mc_plus_macros as macros


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    return tmp_path


SETTINGS = {"tab": "txt2img", "checkpoint": "krea2.safetensors", "modules": [],
            "frozen": {"values": ["a cat"], "descriptors": [{"fixed": 1, "type": "Textbox"}]}}


def made(name="krea.cat", target="txt2img", family="krea2", kind="image", **fields):
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(SETTINGS), **fields)


class TestWhatASnapshotCanBe:
    def test_the_kinds_each_tab_makes(self):
        assert macros.kinds_for("txt2img") == ("image",)
        # Txt2Img with ImageStitch on is an edit, told apart from Img2Img's.
        assert macros.kinds_for("txt2img", stitch=True) == ("edit",)
        assert macros.kinds_for("img2img") == ("edit",)
        assert macros.kinds_for("wangp") == ("video", "frame_video")
        assert macros.kinds_for("extras") == ()

    def test_the_six_kinds_and_the_eight_families(self):
        assert macros.KINDS == ("image", "edit", "ref", "video", "frame_video", "ref_video")
        assert set(macros.FAMILIES) == {"moss", "krea2", "sdxl", "klein", "qwen21", "minimax_h3",
                                        "ltx23", "ltx25"}
        assert macros.NEEDS_PICTURE == ("edit", "frame_video", "ref_video")
        assert macros.MAKES_VIDEO == ("video", "frame_video", "ref_video")

    def test_a_family_runs_only_where_it_runs(self):
        with pytest.raises(macros.Refused):
            made(target="wangp", family="krea2", kind="video")
        with pytest.raises(macros.Refused):
            made(target="txt2img", family="ltx23", kind="image")

    def test_a_kind_must_be_one_the_snapshot_can_make(self):
        with pytest.raises(macros.Refused):
            made(kind="edit")
        with pytest.raises(macros.Refused):
            macros.create(target="txt2img", family="krea2", kind="image", name="krea.stitch",
                          settings=dict(SETTINGS), stitch=True)
        record = macros.create(target="txt2img", family="krea2", kind="edit", name="krea.stitch",
                               settings=dict(SETTINGS), stitch=True)
        assert record["stitch"] is True and record["kind"] == "edit"

    def test_a_snapshot_with_nothing_in_it_is_refused(self):
        with pytest.raises(macros.Refused):
            macros.create(target="txt2img", family="krea2", kind="image", name="krea.x", settings={})


class TestSaving:
    def test_a_macro_starts_with_its_familys_guide_for_its_kind(self, data):
        record = made()
        assert record["guide"] == macros.default_guide("krea2", "image")
        assert record["guide"].startswith("Krea 2 reads plain, descriptive English")
        assert record["prompt"] == {"mode": "model", "text": ""}
        assert record["size"] is None and record["loras"] == []
        stored = json.loads((data / macros.FILE_NAME).read_text(encoding="utf-8"))
        assert stored["macros"][0]["settings"] == SETTINGS

    def test_an_edit_and_a_first_frame_are_told_what_they_are_given(self):
        assert "changes a picture" in macros.default_guide("moss", "edit")
        assert "first frame" in macros.default_guide("ltx23", "frame_video")
        assert macros.default_guide("ltx25", "video") == macros.default_guide("ltx23", "video")

    def test_what_a_page_sees_is_everything_but_the_settings(self):
        shown = macros.public(made(size={"width": 1024, "height": 768}))
        assert "settings" not in shown
        assert shown["kind_label"] == "New image"
        assert shown["family_label"] == "Krea 2"
        assert shown["target_label"] == "Txt2Img"
        assert shown["needs_picture"] is False and shown["makes_video"] is False
        assert shown["kinds"] == ["image"]
        assert shown["default_guides"] == {"image": macros.default_guide("krea2", "image")}
        assert shown["size"] == {"width": 1024, "height": 768, "mode": "fixed"}

    def test_the_fields_given_at_saving_are_kept(self):
        record = made(label="  Cats,\n  any light ", guide="My guide.",
                      prompt={"mode": "fixed", "text": "a cat on a sill"},
                      loras=[{"name": "fluffy", "weight": 0.8}])
        assert record["label"] == "Cats, any light"
        assert record["guide"] == "My guide."
        assert record["prompt"] == {"mode": "fixed", "text": "a cat on a sill"}
        assert record["loras"] == [{"name": "fluffy", "weight": 0.8}]

    def test_the_list_is_by_name_and_a_macro_is_found_by_name_or_id(self):
        second = made(name="b.second")
        first = made(name="a.first")
        assert [record["name"] for record in macros.catalog()] == ["a.first", "b.second"]
        assert macros.get("@A.First")["id"] == first["id"]
        assert macros.get(second["id"])["name"] == "b.second"
        assert macros.get("nothing") is None and macros.get("") is None

    def test_a_suggested_name_is_free(self):
        assert macros.suggest_name("krea2", "image") == "krea.image"
        made(name="krea.image")
        assert macros.suggest_name("krea2", "image") == "krea.image2"
        made(name="krea.image2")
        assert macros.suggest_name("krea2", "image") == "krea.image3"
        assert macros.suggest_name("ltx23", "frame_video") == "ltx23.animate"

    def test_imagestitch_belongs_to_txt2img_alone(self):
        record = made(name="moss.fix", target="img2img", family="moss", kind="edit", stitch=True)
        assert record["stitch"] is False


class TestNames:
    @pytest.mark.parametrize("name", ["Has Space", "-dash.first", "", "a" * 49, "emoji✨",
                                      "under/slash"])
    def test_a_name_is_a_word_the_conversation_can_say(self, name):
        with pytest.raises(macros.Refused):
            made(name=name)

    @pytest.mark.parametrize("name", ["image", "image.cat", "video.long", "output", "step.1"])
    def test_a_name_never_takes_the_conversations_own_words(self, name):
        with pytest.raises(macros.Refused, match="pictures and videos"):
            made(name=name)

    def test_two_macros_never_share_a_name(self):
        made()
        with pytest.raises(macros.Refused, match="already"):
            made(name="KREA.cat")

    def test_an_at_and_capitals_are_taken_off(self):
        assert made(name="@Krea.Portrait")["name"] == "krea.portrait"


class TestEditing:
    def test_only_the_editable_fields_change_and_the_settings_never(self):
        record = made()
        changed = macros.update(record["id"], {
            "label": "Cats", "guide": "Shorter.", "prompt": {"mode": "fixed", "text": "a cat"},
            "size": {"width": 832, "height": 1216}, "loras": [{"name": "x", "weight": -0.5}],
            "settings": {"stolen": True}, "target": "wangp", "family": "moss"})
        assert changed["label"] == "Cats" and changed["guide"] == "Shorter."
        assert changed["prompt"] == {"mode": "fixed", "text": "a cat"}
        assert changed["size"] == {"width": 832, "height": 1216, "mode": "fixed"}
        assert changed["loras"] == [{"name": "x", "weight": -0.5}]
        assert changed["settings"] == SETTINGS
        assert changed["target"] == "txt2img" and changed["family"] == "krea2"
        assert macros.get(record["id"]) == changed

    def test_a_rename_is_checked_as_a_new_name_is(self):
        made(name="taken")
        record = made()
        with pytest.raises(macros.Refused):
            macros.update(record["id"], {"name": "taken"})
        with pytest.raises(macros.Refused):
            macros.update(record["id"], {"name": "image.1"})
        assert macros.update(record["id"], {"name": "krea.renamed"})["name"] == "krea.renamed"
        # Keeping its own name is no clash.
        assert macros.update(record["id"], {"name": "krea.renamed"})["name"] == "krea.renamed"

    def test_a_fixed_prompt_needs_its_words(self):
        record = made()
        with pytest.raises(macros.Refused, match="words"):
            macros.update(record["id"], {"prompt": {"mode": "fixed", "text": "   "}})

    def test_a_fixed_prompt_has_a_length_it_may_be(self):
        record = made()
        with pytest.raises(macros.Refused, match="at most"):
            macros.update(record["id"], {"prompt": {"mode": "fixed", "text": "x" * (macros.MAX_FIXED + 1)}})
        assert macros.update(record["id"], {"prompt": {"mode": "fixed", "text": "x" * macros.MAX_FIXED}})

    def test_only_a_macro_given_a_picture_takes_its_shape(self):
        record = made()
        with pytest.raises(macros.Refused, match="picture"):
            macros.update(record["id"], {"size": {"width": 1024, "height": 1024, "mode": "picture"}})
        edit = made(name="moss.edit", target="img2img", family="moss", kind="edit")
        assert macros.update(edit["id"], {"size": {"width": 1024, "height": 1024, "mode": "picture"}}
                             )["size"]["mode"] == "picture"

    @pytest.mark.parametrize("size", [{"width": 10, "height": 1024}, {"width": 1024, "height": 5000},
                                      {"width": "x", "height": 1}])
    def test_a_size_is_two_whole_numbers_in_range(self, size):
        with pytest.raises(macros.Refused):
            macros.update(made()["id"], {"size": size})

    def test_no_size_runs_the_snapshots_own(self):
        record = made(size={"width": 1024, "height": 768})
        assert macros.update(record["id"], {"size": None})["size"] is None

    @pytest.mark.parametrize("loras", [[{"name": "", "weight": 1}], [{"name": "a<b", "weight": 1}],
                                       [{"name": "a", "weight": 11}], [{"name": "a", "weight": "x"}],
                                       "not a list"])
    def test_loras_are_names_and_weights(self, loras):
        with pytest.raises(macros.Refused):
            macros.update(made()["id"], {"loras": loras})

    def test_the_kind_changes_only_to_another_the_snapshot_can_make(self):
        video = made(name="ltx.move", target="wangp", family="ltx23", kind="video")
        assert macros.update(video["id"], {"kind": "frame_video"})["kind"] == "frame_video"
        with pytest.raises(macros.Refused):
            macros.update(video["id"], {"kind": "image"})

    def test_a_macro_that_is_gone_says_so(self):
        with pytest.raises(macros.Refused, match="gone"):
            macros.update("m000000000000", {"label": "x"})

    def test_delete(self):
        record = made()
        assert macros.delete(record["id"]) is True
        assert macros.get("krea.cat") is None


class TestTheFile:
    def test_an_unreadable_file_is_never_saved_over(self, data):
        (data / macros.FILE_NAME).write_text("{not json", encoding="utf-8")
        assert macros.catalog() == []
        with pytest.raises(macros.Refused, match="could not be read"):
            made()
        with pytest.raises(macros.Refused, match="could not be read"):
            macros.delete("m000000000000")
        assert (data / macros.FILE_NAME).read_text(encoding="utf-8") == "{not json"

    def test_a_record_that_is_not_a_macro_is_left_out(self, data):
        made()
        stored = json.loads((data / macros.FILE_NAME).read_text(encoding="utf-8"))
        stored["macros"].append({"name": "Bad Name", "target": "txt2img", "family": "krea2",
                                 "kind": "image"})
        stored["macros"].append({"name": "wrong.kind", "target": "txt2img", "family": "krea2",
                                 "kind": "video"})
        (data / macros.FILE_NAME).write_text(json.dumps(stored), encoding="utf-8")
        assert [record["name"] for record in macros.catalog()] == ["krea.cat"]

    def test_a_record_written_by_hand_is_read_as_one_that_works(self, data):
        (data / macros.FILE_NAME).write_text(json.dumps({"macros": [
            {"name": "moss.fix", "target": "img2img", "family": "moss", "kind": "edit",
             "stitch": True, "prompt": {"mode": "fixed", "text": "  "}, "settings": {"x": 1}}]}),
            encoding="utf-8")
        (found,) = macros.catalog()
        # A fixed prompt with no words is the model's to write; ImageStitch is Txt2Img's.
        assert found["prompt"]["mode"] == "model" and found["stitch"] is False

    def test_the_lists_fingerprint_moves_with_the_list_and_not_with_a_guide(self):
        record = made()
        before = macros.fingerprint()
        macros.update(record["id"], {"guide": "Another guide.", "size": {"width": 512, "height": 512}})
        assert macros.fingerprint() == before
        macros.update(record["id"], {"label": "Now labelled"})
        assert macros.fingerprint() != before


# ----------------------------------------------- the settings a macro shows and lets go --


FORGE_SHEET = [
    {"key": "size", "name": "Size", "value": "1024x768", "type": "size"},
    {"key": "negative_prompt", "name": "Negative prompt", "value": "blurry", "type": "text", "at": 2},
    {"key": "cfg_scale", "name": "CFG scale", "value": 7.0, "type": "float", "at": 6,
     "min": 1, "max": 30, "step": 0.5},
    {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 27, "min": 1, "max": 150, "step": 1},
    {"key": "sampler", "name": "Sampler", "value": "Euler", "type": "choice", "at": 28,
     "choices": ["Euler", "DPM++ 2M"]},
    {"key": "hires_fix", "name": "Hires. fix", "value": False, "type": "bool", "at": 10},
    {"key": "seed", "name": "Seed", "value": 1234, "type": "int", "at": 31},
    {"key": "model", "name": "Model", "value": "moss.safetensors", "type": "fixed"},
    {"key": "clip_skip", "name": "Clip skip", "value": 2, "type": "int", "option": True, "default": 1},
]


class TestTheSheet:
    def test_a_new_forge_macro_keeps_its_sheet_and_lets_the_model_change_its_size_and_seed_alone(self):
        # 2026-12-09: "it should not be changing these values ... I didn't enable that yet."
        # 2026-12-12: "lets unlock the ability to set resolution ... let the model choose to
        # fix the seed": those two, and nothing else until the user ticks it.
        record = made(sheet=FORGE_SHEET)
        assert record["sheet"] == FORGE_SHEET
        assert record["editable"] == ["size", "seed"]

    def test_a_new_wangp_macro_lets_the_model_change_its_size_and_seed_alone(self):
        sheet = macros.wangp_sheet({"resolution": "832x480", "num_inference_steps": 8, "seed": -1,
                                    "guidance_scale": 1.0, "video_length": 121, "flow_shift": 5.0})
        record = macros.create(target="wangp", family="ltx23", kind="video", name="ltx.walk",
                               settings={"snapshot": {}}, sheet=sheet)
        assert record["editable"] == ["size", "seed"]
        # A sheet without them has none of them ticked.
        assert made(name="krea.none", sheet=[])["editable"] == []

    def test_the_settings_chosen_at_saving_are_kept_and_a_fixed_one_is_never_one(self):
        record = made(sheet=FORGE_SHEET, editable=["steps", "model", "clip_skip", "nothing", 3])
        assert record["editable"] == ["steps", "clip_skip"]
        assert made(name="krea.none", sheet=FORGE_SHEET, editable=[])["editable"] == []

    def test_what_a_page_sees_has_the_sheet_and_what_may_change(self):
        shown = macros.public(made(sheet=FORGE_SHEET, editable=["steps", "size"]))
        # In the sheet's order, and only what the sheet has.
        assert shown["sheet"] == FORGE_SHEET and shown["editable"] == ["size", "steps"]
        assert "settings" not in shown

    def test_what_may_change_is_edited_from_the_sheet(self):
        record = made(sheet=FORGE_SHEET)
        changed = macros.update(record["id"], {"editable": ["seed", "steps", "model", "gone"]})
        assert changed["editable"] == ["steps", "seed"]
        with pytest.raises(macros.Refused, match="are a list"):
            macros.update(record["id"], {"editable": "steps"})

    def test_the_lists_fingerprint_moves_with_what_may_change(self):
        record = made(sheet=FORGE_SHEET)
        before = macros.fingerprint()
        macros.update(record["id"], {"editable": ["steps"]})
        assert macros.fingerprint() != before

    def first_file(self, data, macros_in_it, schema=1):
        (data / macros.FILE_NAME).write_text(json.dumps({"schema": schema, "macros": macros_in_it}),
                                             encoding="utf-8")

    def stored(self, name, editable, target="txt2img", sheet=None):
        family, kind = ("ltx23", "video") if target == "wangp" else ("krea2", "image")
        return {"name": name, "target": target, "family": family, "kind": kind, "settings": {"x": 1},
                "sheet": FORGE_SHEET if sheet is None else sheet, "editable": editable}

    def test_the_ticks_the_first_build_gave_are_cleared_once_and_any_other_kept(self, data, caplog):
        import logging

        wangp = macros.wangp_sheet({"resolution": "832x480", "num_inference_steps": 8, "seed": -1,
                                    "guidance_scale": 1.0, "video_length": 121})
        self.first_file(data, [
            # What the first build ticked on every new macro, in its sheet's order.
            self.stored("krea.cat", ["size", "negative_prompt", "cfg_scale", "steps", "sampler", "seed"]),
            self.stored("ltx.walk", ["size", "num_inference_steps", "seed", "guidance_scale",
                                     "video_length"], target="wangp", sheet=wangp),
            # Ticks someone chose, and none: kept as they are, and not counted cleared --
            # a macro from before sheets had nothing to clear.
            self.stored("krea.dog", ["steps"]),
            self.stored("krea.fox", []),
            self.stored("moss.old", [], sheet=[]),
        ])
        with caplog.at_level(logging.INFO, logger="model_chain"):
            found = {record["name"]: record["editable"] for record in macros.catalog()}
            again = {record["name"]: record["editable"] for record in macros.catalog()}
        # Then, as a file of the second form is, its size and its seed ticked (2026-12-12).
        assert found == again == {"krea.cat": ["size", "seed"], "ltx.walk": ["size", "seed"],
                                  "krea.dog": ["size", "steps", "seed"], "krea.fox": ["size", "seed"],
                                  "moss.old": []}
        written = json.loads((data / macros.FILE_NAME).read_text(encoding="utf-8"))
        assert written["schema"] == macros.SCHEMA == 3
        assert {record["name"]: record["editable"] for record in written["macros"]} == found
        # Once: said once, and a file written since is read as it is.
        assert [record.getMessage().split("]: ", 1)[-1] for record in caplog.records] == [
            "Conversation+: the settings ticked for the model by default were cleared from 2 "
            "macros; a macro runs at its own settings until you tick one",
            "Conversation+: size and seed are ticked for the model on 4 macros now; untick either "
            "on a macro to keep it as the macro has it"]

    def test_a_tick_made_since_is_never_cleared(self, data):
        self.first_file(data, [self.stored("krea.cat", ["size", "negative_prompt", "cfg_scale",
                                                        "steps", "sampler", "seed"])], schema=2)
        (found,) = macros.catalog()
        assert found["editable"] == ["size", "negative_prompt", "cfg_scale", "steps", "sampler", "seed"]

    def test_a_first_file_that_cannot_be_written_again_is_read_cleared(self, data, monkeypatch, caplog):
        import logging

        monkeypatch.setattr(macros, "_rewrite_failed", False)
        self.first_file(data, [self.stored("krea.cat", ["size", "negative_prompt", "cfg_scale",
                                                        "steps", "sampler", "seed"])])

        def refused(_data):
            raise OSError("read-only")

        monkeypatch.setattr(macros, "_write", refused)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert macros.catalog()[0]["editable"] == ["size", "seed"]
            assert macros.catalog()[0]["editable"] == ["size", "seed"]
        # Tried once a run, and said once.
        assert [record.getMessage().split("]: ", 1)[-1] for record in caplog.records] == [
            "Conversation+'s macros could not be written again in their new form; they are "
            "read that way until they are saved"]

    def test_a_macro_from_before_its_sheet_still_reads_and_lets_nothing_change(self, data):
        (data / macros.FILE_NAME).write_text(json.dumps({"macros": [
            {"name": "moss.image", "target": "txt2img", "family": "moss", "kind": "image",
             "settings": {"x": 1}}]}), encoding="utf-8")
        (found,) = macros.catalog()
        assert found["sheet"] == [] and found["editable"] == []

    def test_a_row_that_is_not_one_is_left_out(self):
        rows = [
            {"key": "Steps", "name": "Steps", "value": 30, "type": "int"},
            {"key": "steps", "name": "Steps", "value": 30, "type": "number"},
            {"key": "steps", "name": "Steps", "value": [30], "type": "int"},
            {"key": "steps", "name": "Steps", "value": float("nan"), "type": "float"},
            {"key": "steps", "name": "Steps\nsecond line", "value": 30, "type": "int", "at": True,
             "min": "1", "max": float("inf")},
            {"key": "steps", "name": "Again", "value": 31, "type": "int"},
            {"key": "sampler", "name": "Sampler", "value": "Euler", "type": "choice", "choices": []},
            {"key": "rng", "name": "RNG", "value": "CPU", "type": "text", "option": True, "default": ["x"]},
            "not a row",
        ]
        assert macros._clean_sheet(rows) == [
            {"key": "steps", "name": "Steps second line", "value": 30, "type": "int"},
            {"key": "sampler", "name": "Sampler", "value": "Euler", "type": "text"},
            {"key": "rng", "name": "RNG", "value": "CPU", "type": "text", "option": True, "default": None}]
        assert len(macros._clean_sheet([{"key": f"k{n}", "name": "x", "value": n, "type": "int"}
                                        for n in range(macros.MAX_ROWS + 5)])) == macros.MAX_ROWS


class TestWanGPsSheet:
    def test_wangps_settings_by_its_own_keys_the_size_first(self):
        sheet = macros.wangp_sheet({
            "prompt": "a cat walks", "negative_prompt": "", "resolution": "832x480",
            "num_inference_steps": 8, "guidance_scale": 1.0, "NAG_scale": 1.5, "seed": -1,
            "video_length": 121, "activated_loras": ["a.safetensors"], "loras_multipliers": "1",
            "model_type": "ltx2_22B_distilled", "image_prompt_type": "S", "multi": "a\nb",
            "listed": [1, 2], "nothing": None, "flow_shift": 5.0, "remove_background": True})
        assert sheet == [
            {"key": "size", "name": "resolution", "value": "832x480", "type": "size"},
            {"key": "negative_prompt", "name": "negative_prompt", "value": "", "type": "text",
             "hint": "negative prompt"},
            {"key": "num_inference_steps", "name": "num_inference_steps", "value": 8, "type": "int",
             "hint": "steps"},
            {"key": "guidance_scale", "name": "guidance_scale", "value": 1.0, "type": "float",
             "hint": "guidance"},
            {"key": "nag_scale", "name": "NAG_scale", "value": 1.5, "type": "float"},
            {"key": "seed", "name": "seed", "value": -1, "type": "int"},
            {"key": "video_length", "name": "video_length", "value": 121, "type": "int", "hint": "frames"},
            {"key": "image_prompt_type", "name": "image_prompt_type", "value": "S", "type": "text"},
            {"key": "flow_shift", "name": "flow_shift", "value": 5.0, "type": "float", "hint": "shift"},
            {"key": "remove_background", "name": "remove_background", "value": True, "type": "bool"}]

    def test_nothing_that_is_not_wangps_settings_makes_a_sheet(self):
        assert macros.wangp_sheet(None) == [] and macros.wangp_sheet({"resolution": "big"}) == []


class TestACallsChanges:
    def record(self, **fields):
        return made(sheet=FORGE_SHEET, editable=["size", "steps", "cfg_scale", "sampler", "seed",
                                                 "hires_fix", "negative_prompt", "clip_skip"], **fields)

    def test_each_is_read_as_its_kind_of_value(self):
        kept, notes = macros.changes(self.record(), {
            "steps": "40", "cfg-scale": "5.5", "sampler": "dpm++ 2m", "hires_fix": "on",
            "seed": 7, "size": "640 x 960", "negative_prompt": "  dark  ", "clip_skip": "1"})
        assert kept == {"steps": 40, "cfg_scale": 5.5, "sampler": "DPM++ 2M", "hires_fix": True,
                        "seed": 7, "size": "640x960", "negative_prompt": "  dark  ", "clip_skip": 1}
        assert notes == []

    def test_a_value_that_is_not_one_runs_as_the_macro_has_it_and_says_so(self):
        kept, notes = macros.changes(self.record(), {
            "steps": "40.5", "cfg_scale": "50", "sampler": "Heun", "hires_fix": "maybe",
            "size": "big", "seed": "x"})
        assert kept == {}
        assert notes == [
            'steps is a whole number, not "40.5". It ran as the macro has it.',
            'cfg_scale "50" is not 1 to 30. It ran as the macro has it.',
            'sampler "Heun" is not one of its choices. It ran as the macro has it.',
            'hires_fix is on or off, not "maybe". It ran as the macro has it.',
            'size is two numbers, as 1024x768, not "big". It ran as the macro has it.',
            'seed is a number, "same", "new", @image.N or @video.N, not "x". It ran as the macro has it.']

    def test_a_setting_the_macro_keeps_is_not_changed_and_a_word_that_is_none_is_passed_over(self):
        record = made(sheet=FORGE_SHEET, editable=["steps"])
        kept, notes = macros.changes(record, {"cfg_scale": "5", "model": "other.st", "type": "image",
                                              "steps": 12})
        assert kept == {"steps": 12}
        assert notes == ["@krea.cat does not let the model change cfg_scale: it ran as the macro has it.",
                         "@krea.cat does not let the model change model: it ran as the macro has it."]

    def test_a_size_in_range_and_bounds_on_a_number(self):
        row = {"key": "size", "type": "size"}
        assert macros.read_value(row, "1024×768") == "1024x768"
        with pytest.raises(macros.Refused, match="64 to 4096 a side"):
            macros.read_value(row, "8000x512")
        low = {"key": "steps", "type": "int", "min": 1}
        with pytest.raises(macros.Refused, match="is not at least 1"):
            macros.read_value(low, 0)
        high = {"key": "cfg", "type": "float", "max": 2}
        with pytest.raises(macros.Refused, match="is not at most 2"):
            macros.read_value(high, 3)
        with pytest.raises(macros.Refused, match="is a number"):
            macros.read_value(high, True)
        assert macros.read_value({"key": "denoise", "type": "float"}, "0.35") == 0.35
        with pytest.raises(macros.Refused, match="does not change"):
            macros.read_value({"key": "model", "type": "fixed"}, "x")

    def test_nothing_asked_is_nothing_changed(self):
        assert macros.changes(self.record(), None) == ({}, [])
        assert macros.changes(made(name="krea.bare"), {"steps": 40}) == ({}, [])


class TestTakingASnapshotAgain:
    def test_the_settings_and_the_sheet_are_the_new_snapshots_and_the_rest_is_kept(self):
        record = made(sheet=FORGE_SHEET, editable=["steps", "sampler"], label="Cats",
                      guide="Mine.", prompt={"mode": "fixed", "text": "a cat"},
                      size={"width": 640, "height": 960}, loras=[{"name": "Fur", "weight": 0.5}])
        sheet = [row for row in FORGE_SHEET if row["key"] != "sampler"]
        changed = macros.retake(record["id"], target="txt2img", family="krea2",
                                settings={"tab": "txt2img", "frozen": {"values": [1]}}, sheet=sheet)
        assert changed["settings"] == {"tab": "txt2img", "frozen": {"values": [1]}}
        assert changed["sheet"] == sheet and changed["editable"] == ["steps"]
        for field in ("id", "name", "label", "guide", "prompt", "size", "loras", "kind", "created"):
            assert changed[field] == record[field]
        assert macros.get(record["id"]) == changed

    def test_only_a_snapshot_of_the_macros_own_tab_and_model(self):
        record = made()
        with pytest.raises(macros.Refused, match="runs on Txt2Img; take its snapshot there"):
            macros.retake(record["id"], target="img2img", family="krea2", settings={"x": 1}, sheet=[])
        with pytest.raises(macros.Refused, match="is a Krea 2 macro, and the snapshot is of MOSS-Image"):
            macros.retake(record["id"], target="txt2img", family="moss", settings={"x": 1}, sheet=[])
        with pytest.raises(macros.Refused, match="with ImageStitch on the tab makes something else"):
            macros.retake(record["id"], target="txt2img", family="krea2", settings={"x": 1}, sheet=[],
                          stitch=True)
        with pytest.raises(macros.Refused, match="holds no settings"):
            macros.retake(record["id"], target="txt2img", family="krea2", settings={}, sheet=[])
        with pytest.raises(macros.Refused, match="gone"):
            macros.retake("m000000000000", target="txt2img", family="krea2", settings={"x": 1}, sheet=[])
        assert macros.get(record["id"]) == record



# --------------------------------------------------------------------- the literals --


BOXES = {"tab": "txt2img", "checkpoint": "krea2.safetensors", "modules": [],
         "frozen": {"values": ["a cat", "ohwx", "film grain"],
                    "descriptors": [{"fixed": 1, "type": "Textbox"},
                                    {"elem_id": "mc-krea-creative-literal-positive"},
                                    {"elem_id": "mc-krea-creative-literal-negative"}]}}
"""A Txt2Img snapshot whose two Literal Prompt boxes held words."""


class TestTheLiterals:
    """A Forge macro's own Positive and Negative Literal (2026-12-10: "the ability to add a
    postive or negative literal by editing the macro")."""

    def test_a_forge_macro_keeps_its_own_trimmed_at_their_edges(self, data):
        record = made(literals={"positive": " ohwx woman ", "negative": "__a__,\n__b__\n"})
        assert record["literals"] == {"positive": "ohwx woman", "negative": "__a__,\n__b__"}
        assert macros.public(record)["literals"] == record["literals"]
        stored = json.loads((data / macros.FILE_NAME).read_text(encoding="utf-8"))["macros"][0]
        assert stored["literals"] == record["literals"]
        assert macros.get("krea.cat")["literals"] == record["literals"]

    def test_one_made_before_them_shows_what_txt2imgs_boxes_held_in_its_snapshot(self):
        older = macros.create(target="txt2img", family="krea2", kind="image", name="krea.old",
                              settings=dict(BOXES))
        assert older["literals"] is None
        assert macros.literals_of(older) == {"positive": "ohwx", "negative": "film grain"}
        assert macros.public(older)["literals"] == {"positive": "ohwx", "negative": "film grain"}
        moss = made(name="moss.fix", target="img2img", family="moss", kind="edit")
        assert macros.literals_of(moss) == {"positive": "", "negative": ""}
        wangp = made(name="ltx.walk", target="wangp", family="ltx23", kind="video")
        assert wangp["literals"] is None and macros.literals_of(wangp) is None
        assert macros.public(wangp)["literals"] is None

    def test_edited_a_side_at_a_time(self):
        record = made(literals={"positive": "ohwx", "negative": "__a__"})
        changed = macros.update(record["id"], {"literals": {"negative": "__b__"}})
        assert changed["literals"] == {"positive": "ohwx", "negative": "__b__"}
        changed = macros.update(record["id"], {"literals": {"positive": " x ", "negative": ""}})
        assert changed["literals"] == {"positive": "x", "negative": ""}
        # An older macro's side not given is what its boxes held.
        older = macros.create(target="txt2img", family="krea2", kind="image", name="krea.old",
                              settings=dict(BOXES))
        changed = macros.update(older["id"], {"literals": {"negative": "__c__"}})
        assert changed["literals"] == {"positive": "ohwx", "negative": "__c__"}
        # None gives it back to what the boxes held.
        assert macros.update(older["id"], {"literals": None})["literals"] is None

    def test_refused_for_wangp_and_when_they_are_not_words(self):
        wangp = made(name="ltx.walk", target="wangp", family="ltx23", kind="video")
        with pytest.raises(macros.Refused, match="Literals are for Forge's macros"):
            macros.update(wangp["id"], {"literals": {"positive": "ohwx"}})
        with pytest.raises(macros.Refused, match="Literals are for Forge's macros"):
            made(name="ltx.two", target="wangp", family="ltx23", kind="video",
                 literals={"negative": "__a__"})
        assert macros.update(wangp["id"], {"literals": {"positive": " ", "negative": ""}})["literals"] is None
        record = made(literals={"positive": "ohwx", "negative": ""})
        with pytest.raises(macros.Refused, match="a Positive Literal and a Negative Literal"):
            macros.update(record["id"], {"literals": "ohwx"})
        with pytest.raises(macros.Refused, match="A literal is words"):
            macros.update(record["id"], {"literals": {"positive": 5}})
        with pytest.raises(macros.Refused, match="at most 2,000 characters"):
            macros.update(record["id"], {"literals": {"negative": "x" * (macros.MAX_LITERAL + 1)}})
        assert macros.update(record["id"], {"literals": {"negative": "x" * macros.MAX_LITERAL}})["literals"][
            "negative"] == "x" * macros.MAX_LITERAL
        assert macros.get(record["id"])["literals"]["positive"] == "ohwx"

    def test_a_retake_keeps_them(self):
        record = made(literals={"positive": "ohwx", "negative": "__a__"})
        changed = macros.retake(record["id"], target="txt2img", family="krea2", settings=dict(BOXES), sheet=[])
        assert changed["literals"] == {"positive": "ohwx", "negative": "__a__"}

    def test_the_models_list_does_not_move_with_them(self):
        """The model is never told them, so its system prompt -- and its cache -- stays."""
        record = made()
        before = macros.fingerprint()
        macros.update(record["id"], {"literals": {"positive": "ohwx", "negative": "__a__"}})
        assert macros.fingerprint() == before

    def test_a_record_written_by_hand_is_read_as_one_that_works(self, data):
        (data / macros.FILE_NAME).write_text(json.dumps({"macros": [
            {"name": "krea.hand", "target": "txt2img", "family": "krea2", "kind": "image",
             "literals": {"positive": "  a ", "negative": None}, "settings": {"x": 1}},
            {"name": "ltx.hand", "target": "wangp", "family": "ltx23", "kind": "video",
             "literals": {"positive": "a"}, "settings": {"x": 1}},
            {"name": "krea.list", "target": "txt2img", "family": "krea2", "kind": "image",
             "literals": ["a"], "settings": {"x": 1}},
            {"name": "krea.long", "target": "img2img", "family": "krea2", "kind": "edit",
             "literals": {"negative": "x" * 3000}, "settings": {"x": 1}}]}), encoding="utf-8")
        found = {record["name"]: record["literals"] for record in macros.catalog()}
        assert found == {"krea.hand": {"positive": "a", "negative": ""}, "ltx.hand": None, "krea.list": None,
                         "krea.long": {"positive": "", "negative": "x" * macros.MAX_LITERAL}}
