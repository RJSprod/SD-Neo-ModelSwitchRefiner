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

    def test_the_four_kinds_and_the_five_families(self):
        assert macros.KINDS == ("image", "edit", "video", "frame_video")
        assert set(macros.FAMILIES) == {"moss", "krea2", "minimax_h3", "ltx23", "ltx25"}
        assert macros.NEEDS_PICTURE == ("edit", "frame_video")
        assert macros.MAKES_VIDEO == ("video", "frame_video")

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
        assert record["guide"].startswith(macros.DEFAULT_GUIDES["krea2"])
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
