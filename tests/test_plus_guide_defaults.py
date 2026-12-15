"""Conversation+'s how-to-prompt defaults: the system's for each model and variant, yours
over them, and each macro's own (docs/28 §69).

2026-12-15: "there should be a system default "how to prompt" for each macro variant.
Krea 2 edit should be different than Krea 2 text to image ... i should be able to set a
default that overrides that ... if i dont like the default override, i should be able to
set it to the system default ... new macro to inherit my customized one ... a custom "how
to prompt" specifically for a macro that is not seen or inheritted by other macro"; "After
a macro is created, its content should only be explicitly updated"; a reference to image
and an image edit are separate.
"""

from __future__ import annotations

import json

import pytest

import mc_llm_paths
import mc_plus_api as api
import mc_plus_guides as guides
import mc_plus_macros as macros


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    return tmp_path


SETTINGS = {"tab": "txt2img", "checkpoint": "krea2.safetensors", "modules": [],
            "frozen": {"values": ["a cat"], "descriptors": [{"fixed": 1, "type": "Textbox"}]}}


def made(name, target="txt2img", family="krea2", kind="image", stitch=False):
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(SETTINGS), stitch=stitch)


FORGE_VARIANTS = [(family, kind, stitch) for family in ("krea2", "moss", "klein")
                  for kind, stitch in (("image", False), ("edit", False), ("edit", True))]
FORGE_VARIANTS += [("sdxl", "image", False), ("sdxl", "edit", False)]
WANGP_VARIANTS = [(family, kind, False) for family in ("minimax_h3", "ltx23", "ltx25")
                  for kind in ("video", "frame_video")]


class TestTheSystemDefaults:
    @pytest.mark.parametrize("family, kind, stitch", FORGE_VARIANTS + WANGP_VARIANTS)
    def test_every_model_and_variant_has_its_own_text(self, family, kind, stitch):
        text = guides.system_guide(family, kind, stitch)
        assert text != guides.FALLBACK and len(text) > 120
        assert (family, guides.variant(kind, stitch)) in guides.SYSTEM_GUIDES

    @pytest.mark.parametrize("family", ["krea2", "moss", "klein"])
    def test_new_image_edit_and_reference_differ(self, family):
        image = guides.system_guide(family, "image")
        edit = guides.system_guide(family, "edit")
        reference = guides.system_guide(family, "edit", stitch=True)
        assert len({image, edit, reference}) == 3
        assert "changes a picture" in edit and "new picture" in reference

    def test_ltx25_is_prompted_as_ltx23(self):
        for kind in ("video", "frame_video"):
            assert guides.system_guide("ltx25", kind) == guides.system_guide("ltx23", kind)

    def test_a_reference_is_an_edit_made_through_imagestitch(self):
        assert guides.variant("edit", True) == "reference"
        assert guides.variant("edit") == "edit"
        assert guides.variant("image", True) == "image"


class TestYourDefault:
    def test_a_new_macro_starts_with_yours_and_the_system_text_stays(self, data):
        before = guides.system_guide("krea2", "edit")
        guides.set_your_guide("krea2", "edit", False, "My Krea edit tips.")
        record = made("krea.fix", target="img2img", kind="edit")
        assert record["guide"] == "My Krea edit tips."
        assert guides.system_guide("krea2", "edit") == before
        kept = json.loads((data / guides.FILE_NAME).read_text(encoding="utf-8"))
        assert kept["guides"] == {"krea2:edit": "My Krea edit tips."}

    def test_it_reaches_only_its_own_model_and_variant(self):
        guides.set_your_guide("krea2", "edit", False, "My Krea edit tips.")
        assert made("krea.pic")["guide"] == guides.system_guide("krea2", "image")
        assert made("krea.ref", kind="edit", stitch=True)["guide"] == guides.system_guide(
            "krea2", "edit", True)
        assert made("moss.fix", target="img2img", family="moss", kind="edit")["guide"] == \
            guides.system_guide("moss", "edit")

    def test_a_macro_made_before_is_never_changed(self):
        first = made("krea.one", target="img2img", kind="edit")
        guides.set_your_guide("krea2", "edit", False, "Tips, first take.")
        guides.set_your_guide("krea2", "edit", False, "Tips, second take.")
        assert macros.get("krea.one")["guide"] == first["guide"]
        assert made("krea.two", target="img2img", kind="edit")["guide"] == "Tips, second take."
        guides.set_your_guide("krea2", "edit", False, None)
        assert macros.get("krea.two")["guide"] == "Tips, second take."

    def test_clearing_it_puts_the_system_default_back_for_new_macros(self, data):
        guides.set_your_guide("krea2", "image", False, "Mine.")
        guides.set_your_guide("krea2", "edit", False, "Mine for edits.")
        assert guides.set_your_guide("krea2", "image", False, "   ") is None
        assert guides.your_guide("krea2", "image") is None
        kept = json.loads((data / guides.FILE_NAME).read_text(encoding="utf-8"))
        assert kept["guides"] == {"krea2:edit": "Mine for edits."}
        assert made("krea.pic")["guide"] == guides.system_guide("krea2", "image")

    def test_a_macros_own_guide_is_seen_by_no_other(self):
        record = made("krea.mine")
        macros.update(record["id"], {"guide": "Only for this one."})
        assert guides.your_guide("krea2", "image") is None
        assert made("krea.other")["guide"] == guides.system_guide("krea2", "image")

    def test_a_macro_of_an_objects_settings_starts_with_yours_too(self):
        guides.set_your_guide("krea2", "image", False, "Mine for pictures.")
        record = macros.temporary(target="txt2img", family="krea2", kind="image", name="object.info.x",
                                  settings=dict(SETTINGS), label="x", size=None, loras=[], sheet=[])
        assert record["guide"] == "Mine for pictures."

    def test_an_entry_that_is_no_text_is_left_out(self, data):
        (data / guides.FILE_NAME).write_text(json.dumps({"schema": 1, "guides": {
            "krea2:image": 5, "krea2:edit": "  ", "moss:image": "Mine."}}), encoding="utf-8")
        assert guides.starting_guide("krea2", "image") == guides.system_guide("krea2", "image")
        assert guides.your_guide("krea2", "edit") is None
        assert guides.your_guide("moss", "image") == "Mine."

    def test_an_unreadable_file_leaves_the_system_defaults(self, data):
        (data / guides.FILE_NAME).write_text("{not json", encoding="utf-8")
        assert guides.starting_guide("krea2", "image") == guides.system_guide("krea2", "image")


class TestWhatThePageIsGiven:
    def test_a_macro_carries_the_system_and_your_text_for_its_kinds(self):
        guides.set_your_guide("ltx23", "frame_video", False, "My LTX first-frame tips.")
        record = made("ltx.walk", target="wangp", family="ltx23", kind="video")
        shown = macros.public(record)
        assert shown["default_guides"] == {
            "video": guides.system_guide("ltx23", "video"),
            "frame_video": guides.system_guide("ltx23", "frame_video")}
        assert shown["your_guides"] == {"video": None, "frame_video": "My LTX first-frame tips."}
        assert shown["guide"] == guides.system_guide("ltx23", "video")

    def test_a_snapshot_starts_its_form_with_yours(self, monkeypatch):
        import mc_plus_forge as forge
        import test_plus_api

        guides.set_your_guide("krea2", "edit", True, "My reference tips.")
        test_plus_api.TestASnapshotOfForge().captured(monkeypatch, stitch=True)
        monkeypatch.setattr(forge, "references_now", lambda family: {})
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 200
        assert found["guides"] == {"edit": "My reference tips."}
        assert found["your_guides"] == {"edit": "My reference tips."}
        assert found["default_guides"] == {"edit": guides.system_guide("krea2", "edit", True)}


class TestTheRoute:
    def test_it_sets_and_clears_your_default(self):
        status, found = api.guide_default_set({"family": "klein", "kind": "edit", "stitch": True,
                                               "text": "  My Klein reference tips.  "})
        assert status == 200 and found["yours"] == "My Klein reference tips."
        assert found["system"] == guides.system_guide("klein", "edit", True)
        assert guides.your_guide("klein", "edit", True) == "My Klein reference tips."
        status, found = api.guide_default_set({"family": "klein", "kind": "edit", "stitch": True})
        assert status == 200 and found["yours"] is None
        assert guides.your_guide("klein", "edit", True) is None

    @pytest.mark.parametrize("body", [{"family": "flux", "kind": "image", "text": "x"},
                                      {"family": "krea2", "kind": "poster", "text": "x"}, None])
    def test_it_refuses_what_is_not_a_kind_of_macro(self, body):
        status, found = api.guide_default_set(body)
        assert status == 400 and found["ok"] is False
        assert not (mc_llm_paths.data_root() / guides.FILE_NAME).exists()

    def test_it_is_registered(self):
        assert api.GUIDE_DEFAULTS_ROUTE in api.ROUTES
        assert api.GUIDE_DEFAULTS_ROUTE.endswith("/plus/guide-defaults")
