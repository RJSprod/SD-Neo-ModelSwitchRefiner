"""Conversation+ over HTTP: each route's answer, and the routes on a real FastAPI app.

The answers are the module's own functions, asked directly; the gate and the
registration are checked through a real FastAPI app where there is one (they skip
without it, as the other route tests here do).
"""

from __future__ import annotations

import types

import pytest

import mc_llm_conversation_service as service
import mc_llm_paths
import mc_plus
import mc_plus_api as api
import mc_plus_forge as forge
import mc_plus_jobs as jobs
import mc_plus_macros as macros
from mc_llm_conversation_store import Key

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k"}


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    monkeypatch.setattr(api, "_previews", {})
    monkeypatch.setattr(forge, "_wired", {})
    monkeypatch.setattr(forge, "_captures", {})
    jobs.reset()
    yield tmp_path
    jobs.reset()


@pytest.fixture
def published(monkeypatch):
    found = []
    monkeypatch.setattr(service, "publish", lambda kind, key, **extra: found.append((kind, key)))
    return found


def macro(name, target="txt2img", family="krea2", kind="image", **fields):
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(SETTINGS, tab=target), **fields)


class Mini:
    """Mini Paint NEO's macros module, as its snapshot answers: ``snapshot(model=None)``,
    its real signature, with the model it was handed kept."""

    VERSION = 1

    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    def snapshot(self, model=None):
        self.asked.append(model)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    submit = status = output_files = cancel = lambda *args, **kwargs: None


@pytest.fixture
def wangp(monkeypatch):
    import mc_wangp

    holder = {"module": None}
    monkeypatch.setattr(mc_wangp, "macros_module", lambda: holder["module"])
    return holder


def a_wangp_snapshot(**changes):
    found = {"ok": True, "version": 1, "target": "ltx23", "label": "LTX 2.3 Distilled",
             "family": "ltx23", "model": {"type": "ltx2_22B_distilled", "label": "LTX 2.3"},
             "fields": ["start", "end"], "snapshot": {"model_type": "ltx2_22B_distilled",
                                                     "settings": {"prompt": "a cat walks"}},
             "prompt": "a cat walks", "size": {"width": 832, "height": 480},
             "loras": [{"name": "Slow", "weight": 1.0}]}
    found.update(changes)
    return found


class TestTheMacros:
    def test_every_macro_without_its_settings_and_where_a_snapshot_can_be_taken(self, wangp,
                                                                                 monkeypatch):
        macro("krea.cat", label="Cats")
        forge._wired["img2img"] = {"inputs": ["x"]}
        status, found = api.macros_list()
        assert status == 200 and found["ok"] is True
        (shown,) = found["macros"]
        assert shown["name"] == "krea.cat" and "settings" not in shown
        assert found["kinds"] == macros.KIND_LABELS and found["families"] == macros.FAMILIES
        assert found["can"] == {"txt2img": False, "img2img": True, "wangp": False}
        wangp["module"] = Mini({})
        assert api.macros_list()[1]["can"]["wangp"] is True

    def test_a_macros_editable_fields_change_and_its_settings_do_not(self):
        record = macro("krea.cat")
        status, found = api.macro_update(record["id"], {"label": "Cats", "settings": {"x": 1},
                                                        "target": "wangp", "name": "krea.kitten"})
        assert status == 200 and found["macro"]["label"] == "Cats"
        assert found["macro"]["name"] == "krea.kitten" and found["macro"]["target"] == "txt2img"
        assert macros.get(record["id"])["settings"] == SETTINGS

    def test_a_change_refused_and_a_macro_that_is_gone(self):
        record = macro("krea.cat")
        macro("krea.dog")
        status, found = api.macro_update(record["id"], {"name": "krea.dog"})
        assert status == 409 and found["ok"] is False and found["error"]["code"] == "taken"
        status, found = api.macro_update("mnothing", {"label": "x"})
        assert status == 409 and found["error"]["message"] == "That macro is gone."

    def test_delete(self):
        record = macro("krea.cat")
        assert api.macro_delete(record["id"]) == (200, {"ok": True})
        status, found = api.macro_delete(record["id"])
        assert status == 409 and found["error"]["message"] == "That macro is gone."
        assert macros.catalog() == []


def generates_own(tab):
    """A capture of Generate's own values, as Forge lays them out where its function cannot
    be read: the task id, then the tab's prompt, then a control Forge's paste fields name."""
    return {"values": ["task", "a cat", 30],
            "descriptors": [{"fixed": 0}, {"fixed": 1, "elem_id": f"{tab}_prompt"},
                            {"fixed": 2, "elem_id": f"{tab}_steps"}]}


class TestASnapshotOfForge:
    def captured(self, monkeypatch, *, family="krea2", stitch=False, tab="txt2img", frozen=None):
        forge._wired[tab] = {"inputs": ["x", "y", "z"], "names": {1: "Prompt", 2: "Steps"}}
        held = frozen or generates_own(tab)
        monkeypatch.setattr(forge, "captured", lambda token: dict(held, tab=tab) if token == "t" * 32 else None)
        monkeypatch.setattr(forge, "options_now", lambda: {"Clip skip": {"value": 2, "default": 1}})
        monkeypatch.setattr(forge, "model_now", lambda: {
            "checkpoint": "krea2.safetensors", "modules": ["vae.st"], "family": family,
            "label": {"sdxl": "SDXL", "flux": "Flux"}.get(family, "Krea 2")})
        monkeypatch.setattr(forge, "read", lambda tab_, values, descriptors: {
            "prompt": "a cat", "size": {"width": 1024, "height": 768},
            "loras": [{"name": "Fur", "weight": 0.5}], "stitch": stitch})

    def test_what_it_shows_and_the_preview_it_is_saved_by(self, monkeypatch):
        self.captured(monkeypatch)
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 200 and found["ok"] is True
        assert (found["target"], found["family"], found["stitch"]) == ("txt2img", "krea2", False)
        assert found["kinds"] == [{"value": "image", "label": "New image"}]
        assert (found["kind"], found["name"]) == ("image", "krea.image")
        assert found["prompt"] == "a cat" and found["size"] == {"width": 1024, "height": 768}
        assert found["loras"] == [{"name": "Fur", "weight": 0.5}]
        assert found["guides"]["image"] == macros.default_guide("krea2", "image")
        assert found["size_modes"] is False
        held, _ = api._previews[found["preview"]]
        # The stand-in host registers no reference setting, so none is kept.
        assert held["settings"] == {"tab": "txt2img", "checkpoint": "krea2.safetensors",
                                    "modules": ["vae.st"], "frozen": generates_own("txt2img"),
                                    "options": {"Clip skip": 2}, "references": {}}

    def test_imagestitch_on_makes_it_an_edit(self, monkeypatch):
        self.captured(monkeypatch, stitch=True)
        found = api.snapshot({"source": "txt2img", "token": "t" * 32})[1]
        assert [kind["value"] for kind in found["kinds"]] == ["edit"]
        assert (found["kind"], found["name"], found["stitch"]) == ("edit", "krea.edit", True)
        assert found["size_modes"] is True
        held, _ = api._previews[found["preview"]]
        assert held["stitch"] is True

    KREA_REFERENCE = {"name": "[Krea2] Enable Reference", "default": False, "choices": None,
                      "min": None, "max": None, "step": None}
    REFERENCE_SIZE = {"name": "Maximum Side Length for Reference Images", "value": 768, "default": 1024,
                      "choices": None, "min": 0, "max": 2048, "step": 256}

    def test_imagestitch_on_with_a_model_that_would_not_read_its_picture_is_refused(self, monkeypatch,
                                                                                  caplog):
        import logging

        self.captured(monkeypatch, stitch=True)
        monkeypatch.setattr(forge, "references_now", lambda family: {
            "krea2_do_reference": dict(self.KREA_REFERENCE, value=False)})
        held = dict(api._previews)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 409 and found["error"]["code"] == "reference"
        assert found["error"]["message"].startswith(
            "ImageStitch is on, but Krea 2's Enable Reference is off on the Settings page")
        assert dict(api._previews) == held
        assert ("Conversation+ snapshot of txt2img refused: ImageStitch is on and Krea 2's Enable "
                "Reference leaves its picture unread") in [
            record.getMessage().split("]: ", 1)[-1].replace("Model Chain: ", "") for record in caplog.records]

    def test_imagestitch_on_keeps_the_models_reference_settings_and_says_so(self, monkeypatch):
        self.captured(monkeypatch, stitch=True)
        monkeypatch.setattr(forge, "references_now", lambda family: {
            "krea2_do_reference": dict(self.KREA_REFERENCE, value=True),
            "reference_max_side": dict(self.REFERENCE_SIZE)})
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 200
        assert found["kinds"] == [{"value": "edit", "label": "Reference to image"}]
        assert (found["via"], found["reference"]) == ("ImageStitch", "Reference on")
        rows = [row for row in found["sheet"] if row.get("setting")]
        assert [(row["setting"], row["value"], row["option"]) for row in rows] == [
            ("krea2_do_reference", True, True), ("reference_max_side", 768, True)]
        held, _ = api._previews[found["preview"]]
        assert held["settings"]["references"] == {"krea2_do_reference": True, "reference_max_side": 768}

    def test_without_imagestitch_a_reference_off_is_no_refusal_and_not_said(self, monkeypatch):
        self.captured(monkeypatch)
        monkeypatch.setattr(forge, "references_now", lambda family: {
            "krea2_do_reference": dict(self.KREA_REFERENCE, value=False)})
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 200 and (found["via"], found["reference"]) == ("", "")
        held, _ = api._previews[found["preview"]]
        assert held["settings"]["references"] == {"krea2_do_reference": False}

    def test_img2img_says_the_reference_setting_that_decides_its_edit(self, monkeypatch):
        self.captured(monkeypatch, tab="img2img")
        monkeypatch.setattr(forge, "references_now", lambda family: {
            "krea2_do_reference": dict(self.KREA_REFERENCE, value=True)})
        found = api.snapshot({"source": "img2img", "token": "t" * 32})[1]
        assert (found["via"], found["reference"]) == ("", "Reference on")

    def test_img2img_is_an_edit_whose_size_can_follow_the_picture(self, monkeypatch):
        self.captured(monkeypatch, tab="img2img")
        found = api.snapshot({"source": "img2img", "token": "t" * 32})[1]
        assert found["kind"] == "edit" and found["size_modes"] is True

    def test_a_checkpoint_that_is_neither_family_is_refused_by_name(self, monkeypatch):
        self.captured(monkeypatch, family="flux")
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 409 and found["error"]["code"] == "unsupported"
        assert "Flux is none of them" in found["error"]["message"]

    def test_a_tab_whose_generate_was_not_found(self):
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 409 and found["error"]["code"] == "unavailable"

    def test_values_that_never_arrive(self, monkeypatch):
        self.captured(monkeypatch)
        monkeypatch.setattr(api, "CAPTURE_WAIT", 0.3)
        status, found = api.snapshot({"source": "txt2img", "token": "u" * 32})
        assert status == 408 and found["error"]["code"] == "timeout"

    def test_values_of_the_other_tab_are_not_this_ones(self, monkeypatch):
        self.captured(monkeypatch, tab="img2img")
        forge._wired["txt2img"] = {"inputs": ["x"]}
        monkeypatch.setattr(api, "CAPTURE_WAIT", 0.3)
        status, _ = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 408

    def test_a_snapshot_not_asked_for_properly(self):
        assert api.snapshot({"source": "txt2img"})[0] == 400
        assert api.snapshot({"source": "nothing", "token": "t" * 32})[0] == 400

    def test_what_png_info_would_show_and_what_the_model_may_change(self, monkeypatch, caplog):
        import logging

        self.captured(monkeypatch)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            found = api.snapshot({"source": "txt2img", "token": "t" * 32})[1]
        assert found["sheet"] == [
            {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 2},
            {"key": "model", "name": "Model", "value": "krea2.safetensors", "type": "fixed"},
            {"key": "vae_te", "name": "VAE/TE", "value": "vae.st", "type": "fixed"},
            {"key": "clip_skip", "name": "Clip skip", "value": 2, "type": "int", "option": True, "default": 1}]
        # Nothing ticked: a macro runs at its own settings until the user ticks one.
        assert found["editable"] == []
        held, _ = api._previews[found["preview"]]
        assert held["sheet"] == found["sheet"]
        assert [record.getMessage().split("]: ", 1)[-1] for record in caplog.records] == [
            "Conversation+ snapshot of txt2img (krea2, 4 settings)"]

    def test_another_events_values_are_never_taken_for_generates(self, monkeypatch, caplog):
        import logging

        # Before 2026-12-09 a snapshot could be another extension's handful.
        self.captured(monkeypatch, frozen={"values": ["a cat", 0.5],
                                           "descriptors": [{"fixed": 0, "elem_id": "something"},
                                                           {"fixed": 1}]})
        with caplog.at_level(logging.INFO, logger="model_chain"):
            status, found = api.snapshot({"source": "txt2img", "token": "t" * 32})
        assert status == 409 and found["error"]["code"] == "unavailable"
        assert "not Txt2Img Generate's own" in found["error"]["message"]
        assert api._previews == {}
        assert [record.getMessage().split("]: ", 1)[-1] for record in caplog.records] == [
            "Conversation+'s capture of txt2img held 2 values, not Generate's own"]


class TestASnapshotOfWanGP:
    def test_what_mini_paint_answers(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        status, found = api.snapshot({"source": "wangp"})
        assert status == 200
        assert (found["target"], found["family"], found["kind"]) == ("wangp", "ltx23", "frame_video")
        assert [kind["value"] for kind in found["kinds"]] == ["video", "frame_video"]
        assert found["prompt"] == "a cat walks" and found["model_label"] == "LTX 2.3 Distilled"
        held, _ = api._previews[found["preview"]]
        assert held["settings"] == {"target": "ltx23",
                                    "model": {"type": "ltx2_22B_distilled", "label": "LTX 2.3"},
                                    "snapshot": a_wangp_snapshot()["snapshot"]}

    def test_a_model_that_takes_no_first_frame_is_offered_as_a_new_video(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot(fields=[]))
        assert api.snapshot({"source": "wangp"})[1]["kind"] == "video"

    def test_what_wangp_or_mini_paint_refused(self, wangp):
        status, found = api.snapshot({"source": "wangp"})
        assert status == 409 and "Mini Paint NEO" in found["error"]["message"]
        wangp["module"] = Mini({"ok": False, "message": "WanGP is not on a model macros are made of."})
        status, found = api.snapshot({"source": "wangp"})
        assert status == 409 and found["error"]["message"] == "WanGP is not on a model macros are made of."
        wangp["module"] = Mini(a_wangp_snapshot(family="wan22"))
        assert api.snapshot({"source": "wangp"})[1]["error"]["code"] == "unsupported"
        wangp["module"] = Mini(RuntimeError("boom"))
        assert api.snapshot({"source": "wangp"})[0] == 500


#: What WanGP's page said it was on, on 2026-12-09: the user's LTX 2.3 Distilled, a GGUF
#: build, in Mini Paint's four strings (``minipaintWanGP.capabilities().model``).
PAGE_MODEL = {"type": "ltx2_22B_gguf", "label": "LTX-2 2.3 Distilled GGUF", "family": "ltx2",
              "architecture": "ltx2_22B"}


class TestTheModelWanGPsPageIsOn:
    """A WanGP snapshot is of the model WanGP's page is on. Until 2026-12-09 no model was
    handed to Mini Paint, whose fallback reads WanGP only while its queue is busy, so an
    idle WanGP on LTX 2.3 Distilled was refused as "WanGP has not said which model it is
    on yet"."""

    def test_the_model_the_page_names_is_handed_to_mini_paint(self, wangp):
        wangp["module"] = mini = Mini(a_wangp_snapshot())
        status, _ = api.snapshot({"source": "wangp", "model": dict(PAGE_MODEL, label="  LTX-2 2.3 Distilled GGUF ",
                                                                   extra="not one of the four")})
        assert status == 200
        assert mini.asked == [PAGE_MODEL]

    def test_no_model_or_one_that_names_no_type_hands_over_none(self, wangp):
        wangp["module"] = mini = Mini(a_wangp_snapshot())
        for model in (None, "ltx2_22B_gguf", ["ltx2_22B_gguf"], {"label": "LTX 2.3"}, {"type": "  "}, {"type": 7}):
            assert api.snapshot({"source": "wangp", "model": model})[0] == 200
        assert api.snapshot({"source": "wangp"})[0] == 200
        assert mini.asked == [None] * 7

    def test_each_string_is_held_to_a_short_one(self):
        found = api.page_model({"type": "t" * 500, "label": "l" * 500, "family": None})
        assert found == {"type": "t" * 120, "label": "l" * 120, "family": "", "architecture": ""}

    def test_a_retake_hands_it_over_too(self, wangp):
        wangp["module"] = mini = Mini(a_wangp_snapshot())
        preview = api.snapshot({"source": "wangp"})[1]["preview"]
        saved = api.macro_save({"preview": preview, "name": "ltx.walk", "kind": "video"})[1]["macro"]
        status, _ = api.snapshot({"source": "wangp", "macro": saved["id"], "model": PAGE_MODEL})
        assert status == 200 and mini.asked == [None, PAGE_MODEL]

    def test_a_forge_snapshot_takes_no_model_of_wangps(self, wangp, monkeypatch):
        wangp["module"] = mini = Mini(a_wangp_snapshot())
        asked = []
        monkeypatch.setattr(api, "retake", lambda *args: asked.append(args) or (200, {}))
        monkeypatch.setattr(api, "snapshot_forge", lambda *args: asked.append(args) or (200, {}))
        api.snapshot({"source": "txt2img", "token": "t" * 32, "model": PAGE_MODEL})
        api.snapshot({"source": "txt2img", "token": "t" * 32, "macro": "m1", "model": PAGE_MODEL})
        assert asked == [("txt2img", "t" * 32), ("m1", "txt2img", "t" * 32, None)] and mini.asked == []

    def test_the_log_says_which_model_a_snapshot_was_of_or_was_refused_for(self, wangp, caplog):
        import logging

        wangp["module"] = Mini(a_wangp_snapshot())
        with caplog.at_level(logging.INFO, logger="model_chain"):
            api.snapshot({"source": "wangp", "model": PAGE_MODEL})
        wangp["module"] = Mini({"ok": False, "code": "TARGET_UNKNOWN",
                                "message": "WanGP has not said which model it is on yet."})
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert api.snapshot({"source": "wangp", "model": PAGE_MODEL})[0] == 409
            assert api.snapshot({"source": "wangp"})[0] == 409
        wangp["module"] = Mini("not an answer")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert api.snapshot({"source": "wangp"})[0] == 409
        assert [record.getMessage().split("]: ", 1)[-1] for record in caplog.records] == [
            "Conversation+ snapshot of WanGP (LTX 2.3, ltx2_22B_distilled, 0 settings)",
            "Conversation+'s snapshot of WanGP was refused (TARGET_UNKNOWN, the page on ltx2_22B_gguf)",
            "Conversation+'s snapshot of WanGP was refused (TARGET_UNKNOWN, the page named no model)",
            "Conversation+'s snapshot of WanGP was refused (no answer, the page named no model)"]


class TestSavingASnapshot:
    def test_a_preview_is_saved_once_with_the_settings_it_held(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        preview = api.snapshot({"source": "wangp"})[1]["preview"]
        status, found = api.macro_save({"preview": preview, "name": "ltx.walk", "kind": "frame_video",
                                        "label": "Walks", "prompt": {"mode": "model", "text": ""},
                                        "size": {"width": 832, "height": 480, "mode": "picture"},
                                        "loras": [{"name": "Slow", "weight": 0.8}], "guide": "Say it."})
        assert status == 200 and found["macro"]["name"] == "ltx.walk"
        record = macros.get("ltx.walk")
        assert record["settings"]["snapshot"] == a_wangp_snapshot()["snapshot"]
        assert (record["guide"], record["label"], record["size"]["mode"]) == ("Say it.", "Walks", "picture")
        status, found = api.macro_save({"preview": preview, "name": "ltx.again", "kind": "video"})
        assert status == 410 and found["error"]["code"] == "expired"

    def test_an_imagestitch_snapshot_is_saved_as_an_edit(self, monkeypatch):
        TestASnapshotOfForge().captured(monkeypatch, stitch=True)
        preview = api.snapshot({"source": "txt2img", "token": "t" * 32})[1]["preview"]
        status, found = api.macro_save({"preview": preview, "name": "krea.fix", "kind": "edit"})
        assert status == 200 and found["macro"]["stitch"] is True and found["macro"]["kind"] == "edit"

    def test_the_settings_the_model_may_change_are_chosen_at_saving(self, monkeypatch, wangp):
        TestASnapshotOfForge().captured(monkeypatch)
        preview = api.snapshot({"source": "txt2img", "token": "t" * 32})[1]["preview"]
        found = api.macro_save({"preview": preview, "name": "krea.cat", "kind": "image",
                                "editable": ["clip_skip", "model"]})[1]
        assert found["macro"]["editable"] == ["clip_skip"]
        assert [row["key"] for row in found["macro"]["sheet"]] == ["steps", "model", "vae_te", "clip_skip"]
        assert "settings" not in found["macro"]
        # Not chosen: its size and its seed where its sheet has them, as for any new macro.
        wangp["module"] = Mini(a_wangp_snapshot(snapshot={"model_type": "x", "settings": {
            "prompt": "a cat walks", "num_inference_steps": 8, "resolution": "832x480"}}))
        preview = api.snapshot({"source": "wangp"})[1]["preview"]
        found = api.macro_save({"preview": preview, "name": "ltx.walk", "kind": "video", "editable": "x"})[1]
        assert found["macro"]["editable"] == ["size"]
        assert [row["key"] for row in found["macro"]["sheet"]] == ["size", "num_inference_steps"]

    def test_and_changed_afterwards(self, monkeypatch):
        TestASnapshotOfForge().captured(monkeypatch)
        preview = api.snapshot({"source": "txt2img", "token": "t" * 32})[1]["preview"]
        saved = api.macro_save({"preview": preview, "name": "krea.cat", "kind": "image"})[1]["macro"]
        status, found = api.macro_update(saved["id"], {"editable": []})
        assert status == 200 and found["macro"]["editable"] == []
        assert api.macro_update(saved["id"], {"editable": "steps"})[0] == 400

    def test_a_macro_refused_keeps_its_preview_for_another_try(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        preview = api.snapshot({"source": "wangp"})[1]["preview"]
        status, found = api.macro_save({"preview": preview, "name": "image.1", "kind": "video"})
        assert status == 400 and found["ok"] is False
        assert api.macro_save({"preview": preview, "name": "ltx.ok", "kind": "video"})[0] == 200

    def test_previews_are_few(self):
        names = [api._hold({"n": n}) for n in range(api.MAX_PREVIEWS + 2)]
        assert set(api._previews) == set(names[2:])

    def test_previews_are_short_lived(self):
        stale, kept = api._hold({"n": 1}), api._hold({"n": 2})
        held, at = api._previews[stale]
        api._previews[stale] = (held, at - api.PREVIEW_TTL - 1)
        fresh = api._hold({"n": 3})
        assert set(api._previews) == {kept, fresh}


class TestTakingASnapshotAgain:
    def saved(self, monkeypatch, **fields):
        TestASnapshotOfForge().captured(monkeypatch)
        preview = api.snapshot({"source": "txt2img", "token": "t" * 32})[1]["preview"]
        return api.macro_save(dict({"preview": preview, "name": "krea.cat", "kind": "image",
                                    "label": "Cats", "guide": "Mine."}, **fields))[1]["macro"]

    def test_the_settings_are_taken_again_and_everything_else_is_kept(self, monkeypatch):
        saved = self.saved(monkeypatch, editable=["steps", "clip_skip"])
        frozen = generates_own("txt2img")
        frozen["values"][2] = 45
        TestASnapshotOfForge().captured(monkeypatch, frozen=frozen)
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32, "macro": saved["id"]})
        assert status == 200
        macro = found["macro"]
        assert [row["value"] for row in macro["sheet"] if row["key"] == "steps"] == [45]
        assert (macro["name"], macro["label"], macro["guide"]) == ("krea.cat", "Cats", "Mine.")
        assert macro["editable"] == ["steps", "clip_skip"]
        assert macros.get(saved["id"])["settings"]["frozen"] == frozen
        # A retake is saved at once: nothing is held to be saved.
        assert api._previews == {}

    def test_from_its_own_tab_and_model_only(self, monkeypatch):
        saved = self.saved(monkeypatch)
        TestASnapshotOfForge().captured(monkeypatch, tab="img2img")
        status, found = api.snapshot({"source": "img2img", "token": "t" * 32, "macro": saved["id"]})
        assert status == 409 and "runs on Txt2Img" in found["error"]["message"]
        TestASnapshotOfForge().captured(monkeypatch, family="moss")
        status, found = api.snapshot({"source": "txt2img", "token": "t" * 32, "macro": saved["id"]})
        assert status == 409 and "is a Krea 2 macro" in found["error"]["message"]
        assert macros.get(saved["id"])["settings"]["frozen"] == generates_own("txt2img")

    def test_a_macro_that_is_gone_or_a_tab_not_asked_for_properly(self, monkeypatch):
        saved = self.saved(monkeypatch)
        assert api.snapshot({"source": "txt2img", "token": "t" * 32, "macro": "m000000000000"})[0] == 409
        assert api.snapshot({"source": "txt2img", "macro": saved["id"]})[0] == 400

    def test_a_wangp_macro_from_wangp(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        preview = api.snapshot({"source": "wangp"})[1]["preview"]
        saved = api.macro_save({"preview": preview, "name": "ltx.walk", "kind": "video"})[1]["macro"]
        again = a_wangp_snapshot(snapshot={"model_type": "ltx2_22B_distilled",
                                           "settings": {"prompt": "x", "num_inference_steps": 12}})
        wangp["module"] = Mini(again)
        status, found = api.snapshot({"source": "wangp", "macro": saved["id"]})
        assert status == 200 and found["macro"]["sheet"] == [
            {"key": "num_inference_steps", "name": "num_inference_steps", "value": 12, "type": "int",
             "hint": "steps"}]
        assert macros.get(saved["id"])["settings"]["snapshot"] == again["snapshot"]


class TestAThreadsSwitches:
    def test_read_and_changed(self, published):
        macro("krea.cat")
        assert api.thread_state({"character": "Ada", "thread": "t1"}) == \
            (200, {"ok": True, "on": False, "ask_first": False, "pin": "", "batch_size": 1, "batch_count": 1,
                   "reroll": 1, "bbox": False})
        status, found = api.thread_set({"character": "Ada", "thread": "t1", "on": True,
                                        "ask_first": 1, "pin": "@krea.cat"})
        assert (status, found) == (200, {"ok": True, "on": True, "ask_first": True, "pin": "krea.cat",
                                         "batch_size": 1, "batch_count": 1, "reroll": 1, "bbox": False})
        # The system prompt ends otherwise now: the page reads the thread again.
        assert published == [(service.CONVERSATION_CHANGED, Key("Ada", "t1"))]
        # No thread file for t1: its id is listed, and nothing with a title.
        assert api.threads({"character": "Ada"}) == (200, {"ok": True, "threads": ["t1"], "listed": []})

    def test_only_the_switches_sent_change(self, published):
        api.thread_set({"character": "Ada", "thread": "t1", "on": True, "ask_first": True})
        api.thread_set({"character": "Ada", "thread": "t1", "pin": ""})
        assert mc_plus.state(Key("Ada", "t1"))["ask_first"] is True

    def test_which_conversation_and_a_pin_that_is_no_macro(self, published):
        assert api.thread_state({"character": "Ada"})[1]["error"]["message"] == "Which conversation?"
        status, found = api.thread_set({"character": "Ada", "thread": "t1", "pin": "nothing"})
        assert status == 400 and "no macro" in found["error"]["message"]
        assert published == []


class TestTheJobs:
    def job(self):
        macro("krea.cat")
        key = Key("Ada", "t1")
        mc_plus.set_state(key, on=True, ask_first=True)
        # The check's choice (mc_plus.check_question): its prompt is written again
        # when it runs, and it waits for Run under Ask first.
        (found,) = jobs.create(key, [{"name": "krea.cat", "prompt": "a cat", "inputs": {},
                                      "checked": True}],
                               [jobs.new_id()], ask_first=True)
        return key, found

    def test_a_threads_jobs(self):
        key, found = self.job()
        status, answer = api.jobs({"character": "Ada", "thread": "t1"})
        assert status == 200 and [item["id"] for item in answer["jobs"]] == [found["id"]]
        assert answer["busy"] is False
        assert api.jobs({"thread": "t1"})[0] == 400
        # Asked again from there: what has changed since, and where that stands.
        jobs.dismiss(found["id"])
        status, later = api.jobs({"character": "Ada", "thread": "t1", "since": answer["at"]})
        assert [item["state"] for item in later["jobs"]] == ["dismissed"] and later["at"] != answer["at"]
        assert api.jobs({"character": "Ada", "thread": "t1", "since": later["at"]})[1]["jobs"] == []

    def test_each_action_a_card_has(self):
        _, found = self.job()
        status, answer = api.job_action(found["id"], "run", {"prompt": "a ginger cat"})
        assert status == 200 and answer["job"]["prompt"] == "a ginger cat"
        assert answer["job"]["state"] == "queued"
        status, answer = api.job_action(found["id"], "dismiss", {})
        assert status == 409 and answer["error"]["code"] == "refused"
        assert api.job_action(found["id"], "cancel", {})[1]["job"]["state"] == "cancelled"
        assert api.job_action(found["id"], "nothing", {})[0] == 404

    def test_run_with_a_prompt_that_is_not_words_runs_it_as_proposed(self):
        _, found = self.job()
        answer = api.job_action(found["id"], "run", {"prompt": {"not": "words"}})[1]
        assert answer["job"]["refine"] is True and answer["job"]["prompt"] == ""

    def test_what_a_job_made_for_its_card(self, monkeypatch):
        monkeypatch.setattr(jobs, "served", lambda job_id, index: ("file", "image/png")
                            if (job_id, index) == ("j1", 2) else None)
        assert api.output("j1", "2") == ("file", "image/png")
        assert api.output("j1", "two") is None and api.output("j1", 3) is None


class TestTheGallery:
    def test_a_characters_media_a_group_a_thread(self, monkeypatch):
        import mc_llm_media

        asked = []
        monkeypatch.setattr(mc_llm_media, "gallery", lambda character: asked.append(character) or [
            {"thread_id": "t1", "title": "Cats", "updated": 1, "items": []}])
        assert api.gallery({"character": " Ada "}) == (200, {"ok": True, "groups": [
            {"thread_id": "t1", "title": "Cats", "updated": 1, "items": []}]})
        assert asked == ["Ada"]

    def test_whose_gallery(self):
        status, found = api.gallery({})
        assert status == 400 and found["error"]["message"] == "Whose gallery?"

    def test_it_is_a_route_of_its_own(self):
        assert api.GALLERY_ROUTE in api.ROUTES
        assert api.GALLERY_ROUTE == api.PREFIX + "/gallery"


class TestTheRoutes:
    def test_where_the_other_routes_are(self):
        from pathlib import Path

        script = (Path(__file__).resolve().parents[1] / "scripts" / "model_chain.py").read_text(
            encoding="utf-8")
        assert "script_callbacks.on_app_started(mc_plus_api.install)" in script
        assert "script_callbacks.on_after_component(mc_plus_forge.on_after_component)" in script

    def test_the_job_lanes_start_with_the_app_whatever_else_happens(self, monkeypatch):
        started = []
        monkeypatch.setattr(jobs, "start", lambda: started.append(True))
        assert api.install(None, None) is False and started == [True]
        monkeypatch.setattr(api, "Request", None)

        class App:
            routes: list = []

            def add_api_route(self, *args, **kwargs):
                raise AssertionError("registered without FastAPI")

        assert api.install(None, App()) is False

    def test_every_route_is_under_the_conversations_prefix(self):
        assert all(path.startswith("/model-chain/conversation/v2/plus/") for path in api.ROUTES)
        assert jobs.OUTPUT_ROUTE == api.PREFIX + "/output"


class TestTheRoutesOnFastAPI:
    """The gate and the answers through a real FastAPI app, where there is one."""

    @pytest.fixture
    def http(self):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import mc_llm_conversation_api as conversation

        app = fastapi.FastAPI()
        assert api.install(None, app) is True
        assert api.install(None, app) is True, "a second install is the first"
        paths = [getattr(route, "path", "") for route in app.routes]
        assert all(paths.count(path) == 1 for path in api.ROUTES)
        return testclient.TestClient(app), {conversation.HEADER: conversation.session_token()}

    def test_without_the_pages_key_every_route_is_refused(self, http):
        client, _key = http
        for method, path in (("get", api.MACROS_ROUTE), ("post", api.MACROS_ROUTE),
                             ("post", api.PREFIX + "/macros/m1"), ("delete", api.PREFIX + "/macros/m1"),
                             ("post", api.SNAPSHOT_ROUTE), ("get", api.THREAD_ROUTE),
                             ("post", api.THREAD_ROUTE), ("get", api.THREADS_ROUTE),
                             ("get", api.JOBS_ROUTE), ("post", api.PREFIX + "/jobs/j1/run"),
                             ("get", api.PREFIX + "/output/j1/1"),
                             ("post", api.PREFIX + "/output/j1/1/save")):
            assert getattr(client, method)(path).status_code == 401, path

    def test_with_it_each_answers_and_nothing_is_cached(self, http, published):
        client, key = http
        macro("krea.cat")
        answered = client.get(api.MACROS_ROUTE, headers=key)
        assert answered.status_code == 200 and answered.headers["cache-control"] == "no-store"
        assert answered.json()["macros"][0]["name"] == "krea.cat"
        changed = client.post(api.THREAD_ROUTE, headers=key,
                              json={"character": "Ada", "thread": "t1", "on": True})
        assert changed.status_code == 200 and changed.json()["on"] is True
        read = client.get(api.THREAD_ROUTE, headers=key, params={"character": "Ada", "thread": "t1"})
        assert read.json()["on"] is True
        assert client.get(api.THREADS_ROUTE, headers=key,
                          params={"character": "Ada"}).json()["threads"] == ["t1"]
        refused = client.post(api.PREFIX + "/jobs/jdeadbeefdeadbeef/cancel", headers=key, json={})
        assert refused.status_code == 409 and refused.json()["error"]["message"] == "That job is gone."
        missing = client.get(api.PREFIX + "/output/jdeadbeefdeadbeef/1", headers=key)
        assert missing.status_code == 404

    def test_a_picture_a_job_made_is_served_as_a_file(self, http, monkeypatch, tmp_path):
        client, key = http
        from PIL import Image

        where = tmp_path / "made.png"
        Image.new("RGB", (4, 4)).save(where)
        monkeypatch.setattr(jobs, "served", lambda job_id, index: (where, "image/png"))
        answered = client.get(api.PREFIX + "/output/j0/1", headers=key)
        assert answered.status_code == 200 and answered.headers["content-type"] == "image/png"
        assert answered.content == where.read_bytes()

    def test_a_save_says_where_it_went_or_why_not(self, http, monkeypatch):
        client, key = http
        asked = []

        def save(job_id, index, to):
            asked.append((job_id, index, to))
            if to != "folder":
                raise jobs.Refused("Forge's Save keeps pictures. Save a video with ⬇.")
            return {"ok": True, "name": "clip.mp4"}

        monkeypatch.setattr(jobs, "save_output", save)
        answered = client.post(api.PREFIX + "/output/j0/2/save", headers=key, json={"to": "folder"})
        assert answered.status_code == 200 and answered.json() == {"ok": True, "name": "clip.mp4"}
        assert answered.headers["cache-control"] == "no-store"
        refused = client.post(api.PREFIX + "/output/j0/2/save", headers=key, json={"to": "forge"})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "refused"
        assert asked == [("j0", "2", "folder"), ("j0", "2", "forge")]
        # Asked for, never fetched: a save is a POST.
        assert client.get(api.PREFIX + "/output/j0/2/save", headers=key).status_code in (404, 405)

    def test_a_body_too_large_or_not_json_is_an_empty_one(self, http, published):
        client, key = http
        body = {"character": "Ada", "thread": "t1", "on": True, "pad": "x" * api.MAX_JSON}
        answered = client.post(api.THREAD_ROUTE, headers=key, json=body)
        assert answered.status_code == 400 and answered.json()["error"]["message"] == "Which conversation?"
        assert mc_plus.state(Key("Ada", "t1"))["on"] is False
        answered = client.post(api.THREAD_ROUTE, headers={**key, "content-type": "application/json"},
                               content=b"[1, 2]")
        assert answered.status_code == 400


# --------------------------------------------------------------------- the literals --


def with_boxes(positive="ohwx", negative="film grain"):
    """Generate's own values with this extension's two Literal Prompt boxes among them."""
    held = generates_own("txt2img")
    held["values"] += [positive, negative]
    held["descriptors"] += [{"script": "Krea Creative Mode", "arg": 1, "elem_id": forge.LITERAL_IDS["positive"]},
                            {"script": "Krea Creative Mode", "arg": 2, "elem_id": forge.LITERAL_IDS["negative"]}]
    return held


class TestTheLiterals:
    """A Forge macro's Positive and Negative Literal: from Txt2Img's two boxes and the
    prompt's wildcards at a snapshot, and from the form after (2026-12-10)."""

    def snapshot(self, monkeypatch, prompt="a cat, __outfit__, in a park __light__", **boxes):
        TestASnapshotOfForge().captured(monkeypatch, frozen=with_boxes(**boxes))
        monkeypatch.setattr(forge, "read", lambda tab_, values, descriptors: {
            "prompt": prompt, "size": {"width": 1024, "height": 768}, "loras": [], "stitch": False})
        return api.snapshot({"source": "txt2img", "token": "t" * 32})[1]

    def test_a_snapshot_moves_its_prompts_wildcards_to_the_negative_literal(self, monkeypatch, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="model_chain"):
            found = self.snapshot(monkeypatch)
        assert found["prompt"] == "a cat, in a park"
        assert found["literals"] == {"positive": "ohwx", "negative": "film grain, __outfit__, __light__"}
        said = [record.getMessage().split("]: ", 1)[-1] for record in caplog.records]
        assert said[-1] == "2 wildcards in the snapshot's prompt went to its Negative Literal"
        assert not any("__" in line or "ohwx" in line or "film grain" in line for line in said)

    def test_a_snapshot_without_a_wildcard_keeps_its_prompt_and_the_boxes(self, monkeypatch, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="model_chain"):
            found = self.snapshot(monkeypatch, prompt="a cat", positive="", negative="")
        assert found["prompt"] == "a cat"
        assert found["literals"] == {"positive": "", "negative": ""}
        assert not any("Negative Literal" in record.getMessage() for record in caplog.records)

    def test_saved_with_the_forms_literals_and_changed_afterwards(self, monkeypatch):
        found = self.snapshot(monkeypatch)
        status, saved = api.macro_save({"preview": found["preview"], "name": "krea.cat", "kind": "image",
                                        "literals": {"positive": "ohwx woman", "negative": "__outfit__"}})
        assert status == 200
        assert saved["macro"]["literals"] == {"positive": "ohwx woman", "negative": "__outfit__"}
        assert macros.get("krea.cat")["literals"] == {"positive": "ohwx woman", "negative": "__outfit__"}
        status, changed = api.macro_update(saved["macro"]["id"], {"literals": {"positive": "", "negative": "__x__"}})
        assert status == 200 and changed["macro"]["literals"] == {"positive": "", "negative": "__x__"}
        status, refused = api.macro_update(saved["macro"]["id"], {"literals": {"negative": "x" * 3000}})
        assert status == 400 and "at most 2,000 characters" in refused["error"]["message"]

    def test_saved_without_them_it_runs_with_what_the_boxes_held(self, monkeypatch):
        found = self.snapshot(monkeypatch)
        saved = api.macro_save({"preview": found["preview"], "name": "krea.cat", "kind": "image"})[1]["macro"]
        assert macros.get("krea.cat")["literals"] is None
        assert saved["literals"] == {"positive": "ohwx", "negative": "film grain"}

    def test_a_retake_keeps_the_macros_own(self, monkeypatch):
        found = self.snapshot(monkeypatch)
        saved = api.macro_save({"preview": found["preview"], "name": "krea.cat", "kind": "image",
                                "literals": {"positive": "mine", "negative": ""}})[1]["macro"]
        self.snapshot(monkeypatch, positive="another", negative="other")
        status, changed = api.snapshot({"source": "txt2img", "token": "t" * 32, "macro": saved["id"]})
        assert status == 200 and changed["macro"]["literals"] == {"positive": "mine", "negative": ""}

    def test_wangps_snapshot_and_macros_have_none(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        found = api.snapshot({"source": "wangp"})[1]
        assert "literals" not in found
        saved = api.macro_save({"preview": found["preview"], "name": "ltx.walk", "kind": "video"})[1]["macro"]
        assert saved["literals"] is None
        status, refused = api.macro_save({"preview": api.snapshot({"source": "wangp"})[1]["preview"],
                                          "name": "ltx.two", "kind": "video", "literals": {"positive": "x"}})
        assert status == 400 and "Literals are for Forge's macros" in refused["error"]["message"]


class TestASnapshotsSizes:
    """What a macro's generator allows of its size reaches its form and its record
    (docs/28 §49): WanGP's list with a WanGP snapshot (Mini Paint NEO's bridge 1.24.0),
    Forge's sliders' grid with a Forge one."""

    RESOLUTIONS = {"block": 16, "presets": [
        {"value": "1280x720", "label": "720p (16:9)", "recommended": True},
        {"value": "832x480", "label": "480p (16:9)", "recommended": True},
        {"value": "1920x1088", "label": "1080p (16:9)", "recommended": False}]}

    def test_wangps_list_comes_with_its_snapshot_and_is_kept_on_the_macro(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot(resolutions=self.RESOLUTIONS, snapshot={
            "model_type": "x", "settings": {"prompt": "a cat walks", "resolution": "832x480"}}))
        preview = api.snapshot({"source": "wangp"})[1]
        assert [row["value"] for row in preview["size_table"]] == ["1280x720", "832x480"]
        assert preview["allowed_sizes"] == "The 3 sizes WanGP's Resolution list offers for this model."
        assert preview["size_limits"] is None and preview["editable"] == ["size"]
        found = api.macro_save({"preview": preview["preview"], "name": "ltx.walk", "kind": "video",
                                "sizes_off": ["832x480"]})[1]["macro"]
        assert found["resolutions"]["presets"][0]["value"] == "1280x720"
        assert found["sizes_off"] == ["832x480"]
        assert [row["on"] for row in found["size_table"]] == [True, False]

    def test_an_older_bridge_says_no_list_and_its_macro_offers_no_size(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        preview = api.snapshot({"source": "wangp"})[1]
        assert preview["size_table"] == [] and preview["allowed_sizes"].startswith("Not known yet")
        found = api.macro_save({"preview": preview["preview"], "name": "ltx.walk", "kind": "video"})[1]
        assert found["macro"]["resolutions"] is None

    def test_a_retake_takes_wangps_list_again(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        preview = api.snapshot({"source": "wangp"})[1]["preview"]
        saved = api.macro_save({"preview": preview, "name": "ltx.walk", "kind": "video"})[1]["macro"]
        wangp["module"] = Mini(a_wangp_snapshot(resolutions=self.RESOLUTIONS))
        status, found = api.retake(saved["id"], "wangp")
        assert status == 200 and found["macro"]["resolutions"]["presets"][1]["value"] == "832x480"

    def test_the_sizes_unticked_are_changed_from_its_form(self):
        record = macro("krea.cat")
        status, found = api.macro_update(record["id"], {"sizes_off": ["1344x768"]})
        assert status == 200 and found["macro"]["sizes_off"] == ["1344x768"]
        assert {row["value"]: row["on"] for row in found["macro"]["size_table"]}["1344x768"] is False
        assert api.macro_update(record["id"], {"sizes_off": "1344x768"})[0] == 400


class TestWhatASnapshotWasMadeWith:
    """The prompt a snapshot was taken with reaches a new macro's form, as the saved macro's
    editor will show it, and a retake's answer brings the new one (docs/28 §64)."""

    def test_a_wangp_snapshot_says_wangps_form_prompt_and_the_saved_macro_keeps_it(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        found = api.snapshot({"source": "wangp"})[1]
        assert found["made_with"] == "a cat walks"
        saved = api.macro_save({"preview": found["preview"], "name": "ltx.walk", "kind": "video"})[1]["macro"]
        assert saved["made_with"] == "a cat walks"
        assert api.macros_list()[1]["macros"][0]["made_with"] == "a cat walks"

    def test_a_forge_snapshot_says_the_tabs_prompt_box_without_its_lora_tags(self, monkeypatch):
        held = generates_own("txt2img")
        held["values"][1] = "a cat on a roof <lora:Fur:0.5>"
        TestASnapshotOfForge().captured(monkeypatch, frozen=held)
        found = api.snapshot({"source": "txt2img", "token": "t" * 32})[1]
        assert found["made_with"] == "a cat on a roof"

    def test_a_retake_answers_the_new_one(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        found = api.snapshot({"source": "wangp"})[1]
        saved = api.macro_save({"preview": found["preview"], "name": "ltx.walk", "kind": "video"})[1]["macro"]
        wangp["module"] = Mini(a_wangp_snapshot(snapshot={"model_type": "ltx2_22B_distilled",
                                                          "settings": {"prompt": "a dog runs"}}))
        status, changed = api.snapshot({"source": "wangp", "macro": saved["id"]})
        assert status == 200 and changed["macro"]["made_with"] == "a dog runs"
