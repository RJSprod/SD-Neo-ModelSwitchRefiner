"""Conversation+'s reference-to-image macros: an edit model's own reference setting (docs/28 §19).

2026-12-10: "I want to make sure we support MOSS edit. So I should be able to see that I
set a macro that is already set up with an image stitch ... I should be able to set up
macros for Krea and Moss text to image and Krea and Moss reference to image via image
stitch input." Forge Neo reads ImageStitch's picture as an edit's reference only while
the model's own setting on the Settings page says so -- MOSS-Image's Reference Method
(``moss_do_reference``), Krea 2's Enable Reference (``krea2_do_reference``) -- and sizes it
by ``reference_max_side`` (Forge Neo's ``modules/shared_options.py``). None has an
infotext name, so a snapshot never kept them. Now it does, shows them in its sheet,
refuses an ImageStitch snapshot whose model would not read the picture, and a run hands
them to Forge as that run's own override settings from ``before_process`` -- which
Forge's ``process_images`` calls before it applies a run's override settings and loads
the model, and puts back after.
"""

from __future__ import annotations

import types

import pytest

import mc_plus_forge as forge
from conftest import FakeOptionInfo
from test_plus_forge import TXT2IMG_NAMES, clean, host, place, sheet_tab  # noqa: F401

# As Forge Neo registers them.
MOSS = FakeOptionInfo("Disable", "[Moss-Image] Reference Method", None,
                      {"choices": ("Disable", "ai-toolkit", "Moss-Image-Edit")})
KREA = FakeOptionInfo(False, "[Krea2] Enable Reference")
SIZE = FakeOptionInfo(1024, "Maximum Side Length for Reference Images", None,
                      {"minimum": 0, "maximum": 2048, "step": 256})
SIZE_HELD = {"value": 1024, "default": 1024, "name": "Maximum Side Length for Reference Images",
             "min": 0, "max": 2048, "step": 256}


@pytest.fixture
def opts(host, monkeypatch):
    found = host.modules.shared.opts
    monkeypatch.setattr(found, "data_labels", {"moss_do_reference": MOSS, "krea2_do_reference": KREA,
                                               "reference_max_side": SIZE}, raising=False)
    return found


@pytest.fixture
def for_run(monkeypatch):
    held = {"task": "", "settings": {}}
    monkeypatch.setattr(forge, "_for_run", held)
    return held


class TestTheSizeImageStitchHadOfItsOwn:
    """Until Forge Neo's ``reference_max_side``, ImageStitch had a *Maximum Side Length*
    slider of its own, among Generate's values: a macro taken then runs at that size."""

    def frozen(self, on=True, side=512, label=forge.STITCH_SIDE):
        titled = [{"script": forge.STITCH_TITLE, "arg": arg, "label": name}
                  for arg, name in enumerate((forge.STITCH_TITLE, "References", label))]
        return {"values": ["x", on, forge.SKIP, side], "descriptors": [{"fixed": 0, "label": "Prompt"}] + titled}

    def test_it_is_the_runs_reference_size(self):
        assert forge.stitch_side(self.frozen()) == {"reference_max_side": 512}
        assert forge.run_settings({"klein_do_reference": True}, frozen=self.frozen()) == {
            "reference_max_side": 512, "klein_do_reference": True}

    def test_no_limit_is_a_size_too(self):
        assert forge.stitch_side(self.frozen(side=0)) == {"reference_max_side": 0}

    def test_one_the_snapshot_kept_from_the_settings_page_stands(self):
        assert forge.run_settings({"reference_max_side": 1536}, frozen=self.frozen()) == {
            "reference_max_side": 1536}

    def test_with_imagestitch_off_or_without_the_slider_the_settings_page_says(self):
        assert forge.stitch_side(self.frozen(on=False)) == {}
        assert forge.stitch_side(self.frozen(side=forge.SKIP)) == {}
        assert forge.stitch_side(self.frozen(label="Something else")) == {}
        assert forge.stitch_side(None) == {} and forge.stitch_side({}) == {}


class TestWhatASnapshotKeeps:
    def test_a_moss_snapshot_keeps_its_reference_method_and_forges_reference_size(self, opts, monkeypatch):
        monkeypatch.setitem(opts.data, "moss_do_reference", "Moss-Image-Edit")
        assert forge.references_now("moss") == {
            "moss_do_reference": {"value": "Moss-Image-Edit", "default": "Disable",
                                  "name": "[Moss-Image] Reference Method",
                                  "choices": ["Disable", "ai-toolkit", "Moss-Image-Edit"]},
            "reference_max_side": SIZE_HELD}

    def test_a_krea_snapshot_keeps_enable_reference_as_the_page_has_it(self, opts, monkeypatch):
        monkeypatch.setitem(opts.data, "krea2_do_reference", True)
        assert forge.references_now("krea2") == {
            "krea2_do_reference": {"value": True, "default": False, "name": "[Krea2] Enable Reference"},
            "reference_max_side": SIZE_HELD}

    def test_a_setting_never_saved_is_kept_at_its_default(self, opts):
        assert forge.references_now("moss")["moss_do_reference"]["value"] == "Disable"

    def test_choices_given_as_a_function_are_read(self, opts, monkeypatch):
        late = FakeOptionInfo("Disable", "[Moss-Image] Reference Method", None,
                              lambda: {"choices": ["Disable", "ai-toolkit"]})
        monkeypatch.setitem(opts.data_labels, "moss_do_reference", late)
        assert forge.references_now("moss")["moss_do_reference"]["choices"] == ["Disable", "ai-toolkit"]

    def test_a_forge_without_them_keeps_none_and_a_value_that_is_not_plain_data_is_left(self, host, opts,
                                                                                      monkeypatch):
        monkeypatch.setitem(opts.data, "moss_do_reference", ["not", "a", "value"])
        assert list(forge.references_now("moss")) == ["reference_max_side"]
        # A family with no reference setting keeps Forge's size alone.
        assert list(forge.references_now("ltx23")) == ["reference_max_side"]
        monkeypatch.setattr(opts, "data_labels", {}, raising=False)
        assert forge.references_now("moss") == {}
        monkeypatch.setattr(host.modules.shared, "opts", types.SimpleNamespace(), raising=False)
        assert forge.references_now("moss") == {}


class TestTheSheetAndTheRefusal:
    def test_the_sheet_shows_them_by_their_settings_names_to_be_handed_over_by_key(self, opts, monkeypatch):
        monkeypatch.setitem(opts.data, "moss_do_reference", "ai-toolkit")
        assert forge.reference_rows(forge.references_now("moss")) == [
            {"key": "moss_do_reference", "name": "[Moss-Image] Reference Method", "value": "ai-toolkit",
             "type": "choice", "option": True, "setting": "moss_do_reference", "default": "Disable",
             "choices": ["Disable", "ai-toolkit", "Moss-Image-Edit"]},
            {"key": "reference_max_side", "name": "Maximum Side Length for Reference Images",
             "value": 1024, "type": "int", "option": True, "setting": "reference_max_side",
             "default": 1024, "min": 0, "max": 2048, "step": 256}]
        (switch, _) = forge.reference_rows(forge.references_now("krea2"))
        assert (switch["type"], switch["value"], switch["setting"]) == ("bool", False, "krea2_do_reference")

    @pytest.mark.parametrize("family, value, off", [
        ("moss", "Disable", True), ("moss", "ai-toolkit", False), ("moss", "Moss-Image-Edit", False),
        ("krea2", False, True), ("krea2", True, False)])
    def test_whether_the_model_would_read_the_picture(self, family, value, off):
        key = forge.REFERENCE_OPTIONS[family]
        assert forge.reference_off(family, {key: {"value": value}}) is off
        assert forge.reference_off(family, {key: value}) is off

    def test_a_setting_the_host_does_not_have_says_nothing(self):
        assert forge.reference_off("moss", {}) is False
        assert forge.reference_off("ltx23", {"moss_do_reference": {"value": "Disable"}}) is False

    def test_an_imagestitch_snapshot_of_a_model_that_would_not_read_its_picture_is_refused(self):
        moss = forge.reference_refusal("moss", True, {"moss_do_reference": {"value": "Disable"}})
        assert moss.startswith("ImageStitch is on, but MOSS-Image's Reference Method is Disable")
        assert "Moss-Image-Edit or ai-toolkit" in moss
        krea = forge.reference_refusal("krea2", True, {"krea2_do_reference": {"value": False}})
        assert krea.startswith("ImageStitch is on, but Krea 2's Enable Reference is off")
        assert "Edit LoRA" in krea
        # Without ImageStitch the setting is the page's business: a new picture reads none.
        assert forge.reference_refusal("moss", False, {"moss_do_reference": {"value": "Disable"}}) == ""
        assert forge.reference_refusal("moss", True, {"moss_do_reference": {"value": "ai-toolkit"}}) == ""


class TestTheRun:
    def test_a_run_hands_over_what_was_kept_with_a_calls_change_to_one_it_may_change(self):
        sheet = [{"key": "moss_do_reference", "setting": "moss_do_reference"}, {"key": "steps", "at": 3}]
        assert forge.run_settings({"moss_do_reference": {"value": "Moss-Image-Edit"}, "reference_max_side": 768},
                                  {"moss_do_reference": "ai-toolkit", "steps": 40}, sheet) == {
            "moss_do_reference": "ai-toolkit", "reference_max_side": 768}
        assert forge.run_settings(None) == {}
        assert forge.run_settings({"odd": {"value": [1]}}) == {}

    def test_forge_is_handed_them_for_the_run_they_belong_to_alone(self, opts, for_run, host):
        for_run.update(task="task(plus-9)", settings={"moss_do_reference": "Moss-Image-Edit",
                                                      "removed_by_forge": 1})
        host.state.job = "task(plus-9)"
        p = types.SimpleNamespace(override_settings={"CLIP_stop_at_last_layers": 2})
        forge.before_process(p)
        # A setting the host no longer registers is never handed to it (Options.set looks it up).
        assert p.override_settings == {"CLIP_stop_at_last_layers": 2, "moss_do_reference": "Moss-Image-Edit"}
        # Somebody's own Generate, while the macro's waits: nothing of the macro's.
        host.state.job = "task(somebody)"
        other = types.SimpleNamespace(override_settings={})
        forge.before_process(other)
        assert other.override_settings == {}
        host.state.job = "task(plus-9)"
        forge.before_process(types.SimpleNamespace())

    def test_with_no_run_of_a_macros_nothing_is_handed_over(self, opts, for_run, host):
        host.state.job = ""
        p = types.SimpleNamespace(override_settings={})
        forge.before_process(p)
        assert p.override_settings == {}

    def test_a_run_names_its_settings_while_it_runs_and_forgets_them_after(self, host, for_run):
        from PIL import Image

        seen = []
        original = host.txt2img.txt2img

        def generate(*args):
            seen.append({"task": for_run["task"], "settings": dict(for_run["settings"])})
            return original(*args)

        host.txt2img.txt2img = generate
        host.pictures["made"] = [Image.new("RGB", (8, 8))]
        forge.run("txt2img", ["x"], "task(plus-3)", settings={"moss_do_reference": "Moss-Image-Edit"})
        assert seen == [{"task": "task(plus-3)", "settings": {"moss_do_reference": "Moss-Image-Edit"}}]
        assert for_run == {"task": "", "settings": {}}

        def broken(*args):
            raise ValueError("boom")

        host.txt2img.txt2img = broken
        with pytest.raises(ValueError):
            forge.run("txt2img", ["x"], "task(plus-4)", settings={"reference_max_side": 512})
        assert for_run == {"task": "", "settings": {}}

    def test_a_reference_setting_never_goes_into_generates_override_box(self, host, monkeypatch, opts):
        monkeypatch.setitem(opts.data, "moss_do_reference", "Moss-Image-Edit")
        tab = sheet_tab(monkeypatch, host)
        sheet = forge.sheet_of("txt2img", tab.frozen["values"], checkpoint="moss.st")
        sheet += forge.reference_rows(forge.references_now("moss"))
        plain = forge.prepared("txt2img", tab.frozen, prompt="a cat", size=None, loras=[],
                               checkpoint="moss.st", sheet=sheet)
        changed = forge.prepared("txt2img", tab.frozen, prompt="a cat", size=None, loras=[],
                                 checkpoint="moss.st", sheet=sheet,
                                 changes={"moss_do_reference": "ai-toolkit", "reference_max_side": 512})
        at = place(TXT2IMG_NAMES, "override_settings_texts")
        # Handed to Forge by key in before_process; the box takes infotext names only.
        assert changed[at] == plain[at]
        assert not any("Reference" in text for text in changed[at])


class TestTheTurnsScript:
    def test_its_before_process_hands_a_macros_run_its_settings_and_never_stops_a_generation(
            self, monkeypatch):
        import model_chain_turns
        import mc_turns
        from modules import errors

        seen, reported = [], []
        monkeypatch.setattr(mc_turns, "image_gate", lambda p: None)
        monkeypatch.setattr(forge, "before_process", lambda p: seen.append(p))
        monkeypatch.setattr(errors, "report", lambda message, *, exc_info=False: reported.append(message))
        script = model_chain_turns.ScriptModelChainTurns()
        p = object()
        script.before_process(p)
        assert seen == [p]
        monkeypatch.setattr(forge, "before_process", lambda p: (_ for _ in ()).throw(RuntimeError("x")))
        script.before_process(p)
        assert reported and "reference settings could not be handed to Forge" in reported[-1]
