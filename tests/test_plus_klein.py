"""Flux.2 Klein 9B macros: new pictures and edits, by ImageStitch or on Img2Img.

2026-12-15: "lets add support for flux klien 9b macro. That model is able to support both
text to image and reference to image (edit)."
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
from test_plus_jobs import Forge, call, data, job, key, made, macro  # noqa: F401
from test_plus_pictures_in_order import handed, pictures


def snapshot(monkeypatch, *, stitch=False, references=None, arch="flux2_9b"):
    import test_plus_api

    test_plus_api.TestASnapshotOfForge().captured(monkeypatch, family=arch, stitch=stitch)
    monkeypatch.setattr(forge, "references_now", lambda family: dict(references or {}))
    return api.snapshot({"source": "txt2img", "token": "t" * 32})


ON = {"klein_do_reference": {"value": True, "default": True, "name": "Klein reference"}}
OFF = {"klein_do_reference": {"value": False, "default": True, "name": "Klein reference"}}


class TestAFamilyOfItsOwn:
    def test_it_is_a_forge_family_with_its_name_guide_and_limit(self):
        assert "klein" in macros.FORGE_FAMILIES
        assert macros.FAMILIES["klein"] == "Flux.2 Klein 9B"
        assert macros.suggest_name("klein", "image") == "klein.image"
        assert macros.suggest_name("klein", "edit") == "klein.edit"
        assert "full sentences" in macros.default_guide("klein", "image")
        assert macros.picture_limit({"target": "img2img", "family": "klein"}) == 4

    def test_it_is_offered_the_three_areas_on_forges_grid(self):
        rows = mc_plus_size.table({"target": "txt2img", "family": "klein", "sheet": []})
        assert {row["group"] for row in rows} == {"1 MP", "1.5 MP", "2 MP"}

    def test_the_note_names_it_and_how_many_pictures_it_reads(self, key):
        macro("klein.fix", target="img2img", family="klein", kind="edit")
        assert "- @klein.fix: image edit, Flux.2 Klein 9B, up to 4 pictures" in mc_plus.plus_note(key)


class TestASnapshot:
    def test_of_txt2img_is_a_new_image(self, monkeypatch):
        status, found = snapshot(monkeypatch, references=ON)
        assert status == 200
        assert (found["family"], found["family_label"]) == ("klein", "Flux.2 Klein 9B")
        assert found["kinds"] == [{"value": "image", "label": "New image"}]
        held, _ = api._previews[found["preview"]]
        assert held["settings"]["references"] == {"klein_do_reference": True}

    def test_with_imagestitch_is_a_reference_to_image(self, monkeypatch):
        status, found = snapshot(monkeypatch, stitch=True, references=ON)
        assert status == 200 and found["stitch"] is True and found["kind"] == "edit"

    def test_with_imagestitch_and_its_reference_setting_off_is_refused(self, monkeypatch):
        status, found = snapshot(monkeypatch, stitch=True, references=OFF)
        assert status == 409 and found["error"]["code"] == "reference"
        assert "Flux.2 Klein's reference setting is off" in found["error"]["message"]
        assert forge.reference_refusal("klein", False, OFF) == ""
        assert forge.reference_refusal("klein", True, ON) == ""

    def test_of_klein_4b_is_refused(self, monkeypatch):
        status, found = snapshot(monkeypatch, arch="flux2_4b")
        assert status == 409 and found["error"]["code"] == "unsupported"
        assert "Flux.2 Klein 9B" in found["error"]["message"]

    def test_its_reference_setting_is_klein_do_reference(self):
        assert forge.REFERENCE_OPTIONS["klein"] == "klein_do_reference"
        assert forge.reference_off("klein", OFF) and not forge.reference_off("klein", ON)


class TestARun:
    @pytest.mark.parametrize("target", ["txt2img", "img2img"])
    def test_an_edit_is_handed_up_to_four_pictures_in_order(self, key, monkeypatch, target):
        forge_ = Forge(monkeypatch)
        refs = pictures(key, 5)
        macro("fix", target=target, family="klein", kind="edit")
        (found,) = made(key, [call("fix", "swap")], named=["fix"], pictures=refs)
        jobs._work(jobs._next("forge"))
        assert handed(forge_) == [10, 20, 30, 40]
        assert "@image.5 was left out" in job(found["id"])["note"]


class TestItsLorasAndPictures:
    def test_its_loras_are_known_by_forges_klein_preset(self):
        import mc_plus_loras as loras

        assert loras.PRESET_OF["klein"] == "klein" and loras.PRESET_FAMILY["klein"] == "klein"
        assert loras.FAMILY_LABELS["klein"] == "Flux.2 Klein 9B"

    def test_a_base_model_of_klein_9b_is_klein_and_4b_is_not(self):
        import mc_plus_loras as loras

        assert loras._from_words(["Flux.2 Klein 9B"]) == "klein"
        assert loras._from_words(["Flux.2 Klein 4B"]) == ""

    def test_a_picture_made_with_it_is_a_macro_of_klein(self, monkeypatch):
        import mc_arch
        import mc_plus_objects as objects

        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key="flux2_9b"))
        info = types.SimpleNamespace(filename="/x/model.safetensors", title="m")
        assert objects.family_of(info, "m") == "klein"
        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key="flux2_4b"))
        assert objects.family_of(info, "m") is None

    def test_a_gguf_is_known_by_klein_and_9b_in_its_name(self, monkeypatch):
        import mc_arch
        import mc_plus_objects as objects

        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key="unknown"))
        named = types.SimpleNamespace(filename="/x/flux-2-klein-9b-Q8_0.gguf", title="k")
        assert objects.family_of(named, "k") == "klein"
        named = types.SimpleNamespace(filename="/x/flux-2-klein-4b-Q8_0.gguf", title="k")
        assert objects.family_of(named, "k") is None
