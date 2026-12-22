"""Qwen-Image 2.1 macros: new pictures and edits, by ImageStitch or on Img2Img.

2026-12-16: "Let's add macro support for qwen 2.1 image and edit." Forge Neo's own
Qwen-Image 2.1 (``backend/diffusion_engine/qwen21.py``) reads up to ten references under its
"[Qwen 2.1] Enable Reference", which is on by default.
"""

from __future__ import annotations

import types

import pytest

import mc_arch
import mc_plus
import mc_plus_api as api
import mc_plus_forge as forge
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_size
from test_plus_jobs import Forge, call, data, job, key, made, macro  # noqa: F401
from test_plus_pictures_in_order import handed, pictures


def snapshot(monkeypatch, *, stitch=False, references=None, arch="qwen21"):
    import test_plus_api

    test_plus_api.TestASnapshotOfForge().captured(monkeypatch, family=arch, stitch=stitch)
    monkeypatch.setattr(forge, "references_now", lambda family: dict(references or {}))
    return api.snapshot({"source": "txt2img", "token": "t" * 32})


ON = {"qwen21_do_reference": {"value": True, "default": True, "name": "[Qwen 2.1] Enable Reference"}}
OFF = {"qwen21_do_reference": {"value": False, "default": True, "name": "[Qwen 2.1] Enable Reference"}}


class TestTheArchitecture:
    def test_forge_neos_class_names_are_qwen_image_2_1(self):
        assert mc_arch._GUESS_CLASS_TO_KEY["QwenImage21"] == "qwen21"
        assert mc_arch._ENGINE_CLASS_TO_KEY["QwenImage21"] == "qwen21"
        assert mc_arch._GUESS_CLASS_TO_KEY["QwenImage"] == "qwen"

    def test_its_row_edits_through_its_own_setting_as_a_deliberate_mode(self):
        arch = mc_arch.by_key("qwen21")
        assert (arch.label, arch.alignment, arch.cfg) == ("Qwen-Image 2.1", 16, 1.0)
        assert (arch.edit_option, arch.edit_on_value) == ("qwen21_do_reference", True)
        assert arch.edit_needs_lora is False and arch.edit_is_default is False
        assert arch.reference_flag == "qwen21"


class TestAFamilyOfItsOwn:
    def test_it_is_a_forge_family_with_its_name_guide_and_limit(self):
        assert "qwen21" in macros.FORGE_FAMILIES
        assert macros.FAMILIES["qwen21"] == "Qwen-Image 2.1"
        assert macros.suggest_name("qwen21", "image") == "qwen.image"
        assert macros.suggest_name("qwen21", "edit") == "qwen.edit"
        assert "renders text well" in macros.default_guide("qwen21", "image")
        assert "instruction" in macros.default_guide("qwen21", "edit")
        assert "up to ten" in macros.default_guide("qwen21", "edit", True)
        assert macros.picture_limit({"target": "img2img", "family": "qwen21"}) == 10

    def test_it_is_offered_the_three_areas_on_forges_grid(self):
        rows = mc_plus_size.table({"target": "txt2img", "family": "qwen21", "sheet": []})
        assert {row["group"] for row in rows} == {"1 MP", "1.5 MP", "2 MP"}

    def test_the_note_names_it_and_how_many_pictures_it_reads(self, key):
        macro("qwen.fix", target="img2img", family="qwen21", kind="edit")
        assert "- @qwen.fix: image edit, Qwen-Image 2.1, up to 10 pictures" in mc_plus.plus_note(key)


class TestASnapshot:
    def test_of_txt2img_is_a_new_image(self, monkeypatch):
        status, found = snapshot(monkeypatch, references=ON)
        assert status == 200
        assert (found["family"], found["family_label"]) == ("qwen21", "Qwen-Image 2.1")
        assert found["kinds"] == [{"value": "image", "label": "New image"}]
        held, _ = api._previews[found["preview"]]
        assert held["settings"]["references"] == {"qwen21_do_reference": True}

    def test_with_imagestitch_is_a_reference_to_image(self, monkeypatch):
        status, found = snapshot(monkeypatch, stitch=True, references=ON)
        assert status == 200 and found["stitch"] is True and found["kind"] == "edit"

    def test_with_imagestitch_and_its_reference_setting_off_is_refused(self, monkeypatch):
        status, found = snapshot(monkeypatch, stitch=True, references=OFF)
        assert status == 409 and found["error"]["code"] == "reference"
        assert "Qwen-Image 2.1's Enable Reference is off" in found["error"]["message"]
        assert forge.reference_refusal("qwen21", False, OFF) == ""
        assert forge.reference_refusal("qwen21", True, ON) == ""

    def test_of_the_qwen_image_before_it_is_refused(self, monkeypatch):
        status, found = snapshot(monkeypatch, arch="qwen")
        assert status == 409 and found["error"]["code"] == "unsupported"
        assert "Qwen-Image 2.1" in found["error"]["message"]

    def test_its_reference_setting_is_qwen21_do_reference(self):
        assert forge.REFERENCE_OPTIONS["qwen21"] == "qwen21_do_reference"
        assert forge.reference_off("qwen21", OFF) and not forge.reference_off("qwen21", ON)


class TestARun:
    @pytest.mark.parametrize("target", ["txt2img", "img2img"])
    def test_an_edit_is_handed_every_picture_in_order(self, key, monkeypatch, target):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 5)
        macro("fix", target=target, family="qwen21", kind="edit")
        (found,) = made(key, [call("fix", "swap")], named=["fix"], pictures=refs)
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [10, 20, 30, 40, 50]
        assert "left out" not in (job(found["id"])["note"] or "")

    def test_creative_mode_and_spatial_layout_are_off_for_it(self, monkeypatch):
        import test_plus_forge

        frozen, _ = test_plus_forge.TestSeveralPictures().img2img(monkeypatch, creative=True)
        start = len(test_plus_forge.IMG2IMG_NAMES) + 1
        args = forge.prepared("img2img", frozen, prompt="x", size=None, loras=[],
                              picture=object(), family="qwen21")
        assert args[start:start + 3] == [False, False, True]


class TestItsLorasAndPictures:
    def test_its_loras_are_known_by_forges_qwen21_preset(self):
        import mc_plus_loras as loras

        assert loras.PRESET_OF["qwen21"] == "qwen21" and loras.PRESET_FAMILY["qwen21"] == "qwen21"
        assert loras.FAMILY_LABELS["qwen21"] == "Qwen-Image 2.1"
        assert "qwen" not in loras.PRESET_FAMILY

    def test_a_base_model_of_2_1_is_qwen21_and_the_one_before_is_not(self):
        import mc_plus_loras as loras

        assert loras._from_words(["Qwen-Image 2.1"]) == "qwen21"
        assert loras._from_words(["Qwen Image 2.1"]) == "qwen21"
        assert loras._from_words(["Qwen-Image"]) == ""
        assert loras._from_words(["Qwen-Image-Edit-2511"]) == ""

    def test_a_picture_made_with_it_is_a_macro_of_qwen21(self, monkeypatch):
        import mc_plus_objects as objects

        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key="qwen21"))
        info = types.SimpleNamespace(filename="/x/model.safetensors", title="m")
        assert objects.family_of(info, "m") == "qwen21"
        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key="qwen"))
        assert objects.family_of(info, "m") is None

    @pytest.mark.parametrize("name, family", [
        ("qwen_image_2.1_bf16.gguf", "qwen21"),
        ("Qwen-Image-2.1-Q8_0.gguf", "qwen21"),
        ("qwen-image-2512-Q8_0.gguf", None),
        ("qwen_image_edit_2511.gguf", None),
        ("flux-2-klein-9b-Q8_0.gguf", "klein"),
    ])
    def test_a_gguf_is_known_by_its_name(self, monkeypatch, name, family):
        import mc_plus_objects as objects

        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key="unknown"))
        named = types.SimpleNamespace(filename="/x/" + name, title="q")
        assert objects.family_of(named, "q") == family
