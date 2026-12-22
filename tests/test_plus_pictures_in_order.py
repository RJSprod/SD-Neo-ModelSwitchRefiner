"""Several pictures for one edit, in the order you attached them, and SDXL macros.

2026-12-14: "i want krea2 image edit and moss image edit to support two input images ...
when i attach an image to a message, i need the LLM to know about them in the order they
were attached, so i can refer to them in my message, like "image 1", or "the second
image" ... if attach more than what the macro needs, than take the first in order";
"lets support up to 3 images for krea image edit v2 ... a macro should not require the
number of images"; "edit models allows input images but should not require it, let forge
handle"; "lets make support for SDXL macros!"
"""

from __future__ import annotations

import types

import pytest

import mc_plus
import mc_plus_api as api
import mc_plus_forge as forge
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_size
from prompt_master.chat.history import Message
from test_plus_jobs import Forge, call, data, job, key, made, macro  # noqa: F401


def pictures(key, count, size=(10, 10)):
    """``count`` pictures of yours in ``key``'s thread, ``@image.1`` on, each a width of its
    own so the run says which went where."""
    from PIL import Image

    names = [f"p{number}.jpg" for number in range(1, count + 1)]
    for number, name in enumerate(names, 1):
        mc_plus.keep_original(name, Image.new("RGB", (size[0] * number, size[1]), "red"))
    mc_plus.number_pictures(key, names)
    return [f"@image.{number}" for number in range(1, count + 1)]


def handed(forge_):
    """The widths of what a run was handed, its picture first."""
    given = forge_.prepared[0]
    first = [given["picture"].size[0]] if given["picture"] is not None else []
    return first + [each.size[0] for each in given["references"]]


class TestACallNamesSeveral:
    def test_picture_takes_several_references_in_order_each_once(self):
        assert mc_plus.picture_refs("@image.3 @image.5") == ["@image.3", "@image.5"]
        assert mc_plus.picture_refs("@image.5, @image.3,@image.5") == ["@image.5", "@image.3"]
        assert mc_plus.picture_refs("@image.3 and @image.5") == []
        assert mc_plus.picture_refs("") == []

    def test_a_call_reads_them_and_first_and_last_stay_one(self):
        macro("krea.fix", kind="edit")
        (found,) = mc_plus.calls('<macro name="krea.fix" picture="@image.2 @image.1">hats</macro>')
        assert found["inputs"] == {"picture": "@image.2 @image.1"}
        assert mc_plus.inputs_of({"first": "@image.1 @image.2"}) == {}
        assert mc_plus.inputs_of({"first": "@image.1"}) == {"first": "@image.1"}


class TestTheModelReadsThemInOrder:
    def test_a_message_of_several_numbers_each_with_its_place(self, key):
        message = Message(role="user", versions=["swap their hats"], image_path="a.jpg",
                          more_images=[{"path": "b.jpg"}, {"path": "c.jpg"}])
        (shown,) = mc_plus.labelled(key, [message])
        assert shown.text == ("[picture 1: @image.1] [picture 2: @image.2] [picture 3: @image.3] "
                              "swap their hats")
        assert mc_plus.your_words(shown.text) == "swap their hats"

    def test_a_message_of_one_keeps_its_number_alone(self, key):
        message = Message(role="user", versions=["a hat"], image_path="a.jpg")
        assert mc_plus.labelled(key, [message])[0].text == "[@image.1] a hat"

    def test_the_note_says_how_and_each_edit_how_many_it_reads(self, key):
        macro("krea.fix", kind="edit")
        macro("moss.fix", target="img2img", family="moss", kind="edit")
        macro("sdxl.fix", target="img2img", family="sdxl", kind="edit")
        note = mc_plus.plus_note(key)
        assert "[picture 1: @image.N], in the order the user attached them" in note
        assert 'picture="@image.3 @image.5", up to its limit, and runs with none too' in note
        assert "- @krea.fix: image edit, Krea 2, up to 3 pictures" in note
        assert "- @moss.fix: image edit, MOSS-Image, up to 4 pictures" in note
        assert "- @sdxl.fix: image edit, SDXL, 1 picture" in note

    def test_a_named_edit_the_reply_did_not_call_gets_every_picture(self):
        macro("moss.fix", target="img2img", family="moss", kind="edit")
        text, found, _ = mc_plus.settle("Sure.", mentioned=["moss.fix"], words="swap",
                                        picture="@image.4 @image.6")
        assert found[0]["inputs"] == {"picture": "@image.4 @image.6"}
        assert 'picture="@image.4 @image.6"' in text


class TestAJobIsHandedThemInOrder:
    @pytest.mark.parametrize("family, target, limit", [("krea2", "txt2img", 3),
                                                       ("moss", "img2img", 4),
                                                       ("sdxl", "img2img", 1)])
    def test_up_to_its_models_limit_the_first_in_order(self, key, monkeypatch, family, target,
                                                       limit):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 5)
        macro("fix", target=target, family=family, kind="edit")
        (found,) = made(key, [call("fix", "swap")], named=["fix"], pictures=refs)
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [10 * number for number in range(1, limit + 1)]
        said = job(found["id"])["note"]
        left = refs[limit:]
        verb = "was" if len(left) == 1 else "were"
        assert f"{' '.join(left)} {verb} left out" in said

    def test_fewer_than_its_limit_are_all_handed_with_nothing_said(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 2)
        macro("krea.fix", kind="edit")
        (found,) = made(key, [call("krea.fix", "swap")], named=["krea.fix"], pictures=refs)
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [10, 20]
        assert "left out" not in str(job(found["id"])["note"] or "")

    def test_a_call_that_names_only_yours_keeps_its_own_order(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 2)
        macro("krea.fix", kind="edit")
        made(key, [call("krea.fix", "x", picture="@image.2 @image.1")], named=["krea.fix"],
             pictures=refs)
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [20, 10]

    def test_one_that_names_another_is_given_all_of_yours_in_order(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 3)
        macro("krea.fix", kind="edit")
        made(key, [call("krea.fix", "x", picture="@image.3")], named=["krea.fix"],
             pictures=refs[:2])
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [10, 20]

    def test_one_that_names_yours_and_another_is_given_all_of_yours(self, key, monkeypatch):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 3)
        macro("krea.fix", kind="edit")
        made(key, [call("krea.fix", "x", picture="@image.2 @image.3")], named=["krea.fix"],
             pictures=refs[:2])
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [10, 20]

    def test_a_video_from_a_frame_still_needs_one(self, key, monkeypatch):
        assert macros.needs_picture({"kind": "frame_video"})
        assert not macros.needs_picture({"kind": "edit"})
        assert macros.picture_limit({"target": "wangp", "family": "ltx23"}) == 1


class TestSDXL:
    def test_it_is_a_forge_family_with_its_own_name_and_guide(self):
        assert "sdxl" in macros.FORGE_FAMILIES and macros.FAMILIES["sdxl"] == "SDXL"
        assert macros.suggest_name("sdxl", "image") == "sdxl.image"
        assert "comma-separated phrases" in macros.default_guide("sdxl", "image")

    def test_its_sizes_are_one_megapixel_shapes(self):
        rows = mc_plus_size.table({"target": "txt2img", "family": "sdxl", "sheet": []})
        assert {row["group"] for row in rows} == {"1 MP"}
        assert "1024x1024" in {row["value"] for row in rows}
        krea = mc_plus_size.table({"target": "txt2img", "family": "krea2", "sheet": []})
        assert {row["group"] for row in krea} == {"1 MP", "1.5 MP", "2 MP"}

    def test_a_snapshot_of_it_is_taken(self, monkeypatch):
        import test_plus_api

        test_plus_api.TestASnapshotOfForge().captured(monkeypatch, family="sdxl")
        monkeypatch.setattr(forge, "references_now", lambda family: {})
        monkeypatch.setattr(forge, "reference_rows", lambda references: [])
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 200 and (found["family"], found["family_label"]) == ("sdxl", "SDXL")
        assert {row["group"] for row in found["size_table"]} == {"1 MP"}

    def test_its_snapshot_with_imagestitch_on_is_refused(self, monkeypatch):
        import test_plus_api

        test_plus_api.TestASnapshotOfForge().captured(monkeypatch, family="sdxl", stitch=True)
        monkeypatch.setattr(forge, "references_now", lambda family: {})
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 409 and "SDXL reads no ImageStitch pictures" in found["error"]["message"]

    def test_a_picture_made_with_it_is_a_macro_of_words_on_txt2img(self, monkeypatch):
        import mc_arch
        import mc_plus_objects as objects

        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key="sdxl"))
        info = types.SimpleNamespace(filename="/x/model.safetensors", title="m")
        assert objects.family_of(info, "m") == "sdxl"
        assert not macros.takes_pictures({"kind": "image", "optional_picture": False})

    def test_its_loras_are_known_by_forges_xl_preset(self):
        import mc_plus_loras as loras

        assert loras.PRESET_OF["sdxl"] == "xl" and loras.PRESET_FAMILY["xl"] == "sdxl"
