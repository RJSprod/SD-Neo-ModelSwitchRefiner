"""A picture's own record of the reference settings it was made under (docs/28 §62).

2026-12-12, of Krea 2 Edit V2's settings and the macros made of a picture (``@object.info``,
``@object.info.attach``): "if those aren't being set in the PNG info today, then I need it
to be saved by our extension so it can be reloaded or fetched again for Conversation+".
V2 writes its own settings into a picture. Forge writes neither Krea 2's Enable Reference
(nor MOSS-Image's Reference Method) nor its reference size: they have no infotext name. A
macro made of a picture took both from the Settings page as it was when the macro was
made, so a Krea 2 edit's picture read while Enable Reference was off ran as a plain
img2img, V2 standing down with one line in Forge's console. Every Krea 2 or MOSS-Image
picture made from pictures now records them (``mc_plus_forge.record_references``, from the
card turns script's ``process``), and a picture's macro reads them back
(``picture_references``); a picture made before carrying V2's own key keeps Enable
Reference on.
"""

from __future__ import annotations

import logging
import types

import pytest

import mc_plus_forge as forge
import mc_plus_objects as objects
from test_plus_forge import clean, host  # noqa: F401
from test_plus_objects import (INFOTEXT, Checkpoints, Generate, folder, infotext_of,  # noqa: F401
                               key, no_lanes, plus)
from test_plus_references import SIZE_HELD, opts  # noqa: F401

KREA_HELD = {"value": False, "default": False, "name": "[Krea2] Enable Reference"}
MOSS_HELD = {"value": "Disable", "default": "Disable", "name": "[Moss-Image] Reference Method",
             "choices": ["Disable", "ai-toolkit", "Moss-Image-Edit"]}


@pytest.fixture
def loaded(monkeypatch):
    """The family of the model Forge has loaded for the run, as mc_arch reads it."""
    import mc_arch

    held = {"key": "krea2"}
    monkeypatch.setattr(mc_arch, "detect_loaded", lambda: types.SimpleNamespace(key=held["key"]))
    return held


def generation(*, pictures=None, stitch=None, params=None):
    """A Forge run as record_references reads one: Img2Img's pictures, ImageStitch's two
    arguments (its switch and its gallery), and the infotext's extra parameters."""
    scripts, args = [], []
    if stitch is not None:
        scripts.append(types.SimpleNamespace(title=lambda: forge.STITCH_TITLE, args_from=0, args_to=2))
        args = list(stitch)
    p = types.SimpleNamespace(extra_generation_params={} if params is None else params,
                              scripts=types.SimpleNamespace(alwayson_scripts=scripts),
                              script_args=args)
    if pictures is not None:
        p.init_images = pictures
    return p


class TestWhatAPictureRecords:
    def test_an_img2img_edit_on_krea2_records_enable_reference_and_the_size_it_ran_under(
            self, opts, loaded, monkeypatch):
        # The run's own override settings, which Forge has written into the settings by
        # the time a script's process runs.
        monkeypatch.setitem(opts.data, "krea2_do_reference", True)
        monkeypatch.setitem(opts.data, "reference_max_side", 1536)
        p = generation(pictures=[object()])
        assert forge.record_references(p) == {"msr_krea2_do_reference": True,
                                              "msr_reference_max_side": 1536}
        assert p.extra_generation_params == {"msr_krea2_do_reference": True,
                                             "msr_reference_max_side": 1536}

    def test_one_made_with_enable_reference_off_records_that_too(self, opts, loaded):
        p = generation(pictures=[object()])
        forge.record_references(p)
        # Never saved: its default, as Forge reads it.
        assert p.extra_generation_params == {"msr_krea2_do_reference": False,
                                             "msr_reference_max_side": 1024}

    @pytest.mark.parametrize("stitch, records", [
        ((True, [("picture", None)]), True),
        ((True, []), False),
        ((False, [("picture", None)]), False),
    ], ids=["imagestitch with a picture", "imagestitch empty", "imagestitch off"])
    def test_txt2img_records_them_only_while_imagestitch_hands_it_pictures(self, opts, loaded,
                                                                         stitch, records):
        p = generation(stitch=stitch)
        forge.record_references(p)
        assert ("msr_krea2_do_reference" in p.extra_generation_params) is records

    def test_a_picture_made_from_no_picture_records_nothing(self, opts, loaded):
        for p in (generation(), generation(pictures=[])):
            assert forge.record_references(p) == {}
            assert p.extra_generation_params == {}

    def test_moss_records_its_reference_method(self, opts, loaded, monkeypatch):
        loaded["key"] = "moss"
        monkeypatch.setitem(opts.data, "moss_do_reference", "Moss-Image-Edit")
        p = generation(pictures=[object()])
        forge.record_references(p)
        assert p.extra_generation_params == {"msr_moss_do_reference": "Moss-Image-Edit",
                                             "msr_reference_max_side": 1024}

    @pytest.mark.parametrize("family", ["sdxl", ""])
    def test_a_model_no_macro_can_be_made_of_records_nothing(self, opts, loaded, family):
        loaded["key"] = family
        p = generation(pictures=[object()])
        assert forge.record_references(p) == {} and p.extra_generation_params == {}

    def test_a_setting_the_host_does_not_register_is_not_written(self, opts, loaded, monkeypatch):
        monkeypatch.delitem(opts.data_labels, "reference_max_side")
        p = generation(pictures=[object()])
        forge.record_references(p)
        assert p.extra_generation_params == {"msr_krea2_do_reference": False}

    def test_a_value_already_written_is_kept(self, opts, loaded, monkeypatch):
        monkeypatch.setitem(opts.data, "krea2_do_reference", True)
        p = generation(pictures=[object()], params={"msr_krea2_do_reference": False, "Steps": 8})
        forge.record_references(p)
        assert p.extra_generation_params == {"msr_krea2_do_reference": False, "Steps": 8,
                                             "msr_reference_max_side": 1024}

    def test_a_value_that_is_not_plain_data_is_left_out(self, opts, loaded, monkeypatch):
        monkeypatch.setitem(opts.data, "reference_max_side", [1024, 768])
        p = generation(pictures=[object()])
        forge.record_references(p)
        assert p.extra_generation_params == {"msr_krea2_do_reference": False}

    def test_it_never_raises(self, opts, loaded, monkeypatch):
        import mc_arch

        assert forge.record_references(types.SimpleNamespace(init_images=[object()])) == {}
        p = generation(pictures=[object()])
        monkeypatch.setattr(opts, "data_labels", types.SimpleNamespace(), raising=False)
        assert forge.record_references(p) == {} and p.extra_generation_params == {}
        monkeypatch.setattr(mc_arch, "detect_loaded", lambda: (_ for _ in ()).throw(RuntimeError("x")))
        assert forge.record_references(p) == {} and p.extra_generation_params == {}

    def test_what_it_writes_reads_back_from_the_pictures_text(self, host, opts, loaded, monkeypatch):
        monkeypatch.setitem(opts.data, "krea2_do_reference", True)
        p = generation(pictures=[object()])
        forge.record_references(p)
        # As Forge's create_infotext writes a parameter: its key, a colon, its value.
        line = "Steps: 8, Sampler: Euler, Size: 1024x1024, " + ", ".join(
            f"{name}: {value}" for name, value in p.extra_generation_params.items())
        params = host.modules.infotext_utils.parse_generation_parameters("a cat\n" + line)
        found, taken = forge.picture_references(
            "krea2", params, {"krea2_do_reference": dict(KREA_HELD), "reference_max_side": dict(SIZE_HELD)})
        assert taken == ["krea2_do_reference", "reference_max_side"]
        assert found["krea2_do_reference"]["value"] is True
        assert found["reference_max_side"]["value"] == 1024


class TestWhatAPicturesMacroRunsUnder:
    def references(self):
        return {"krea2_do_reference": dict(KREA_HELD), "reference_max_side": dict(SIZE_HELD)}

    def test_the_pictures_record_is_taken_over_the_settings_page(self):
        found, taken = forge.picture_references(
            "krea2", {"msr_krea2_do_reference": "True", "msr_reference_max_side": "1536"},
            self.references())
        assert {key: held["value"] for key, held in found.items()} == {
            "krea2_do_reference": True, "reference_max_side": 1536}
        # Held as the setting holds it: a whole number, never 1536.0.
        assert type(found["reference_max_side"]["value"]) is int
        assert taken == ["krea2_do_reference", "reference_max_side"]
        assert found["krea2_do_reference"]["name"] == "[Krea2] Enable Reference"

    def test_a_moss_pictures_reference_method_is_taken_when_it_is_one_of_its_choices(self):
        given = {"moss_do_reference": dict(MOSS_HELD)}
        found, taken = forge.picture_references("moss", {"msr_moss_do_reference": "ai-toolkit"}, given)
        assert found["moss_do_reference"]["value"] == "ai-toolkit" and taken == ["moss_do_reference"]
        for written in ("Sideways", " "):
            found, taken = forge.picture_references("moss", {"msr_moss_do_reference": written}, given)
            assert found["moss_do_reference"]["value"] == "Disable" and taken == []
        # A Forge that registers it with no list of choices: any word but none.
        bare = {"moss_do_reference": {key: value for key, value in MOSS_HELD.items() if key != "choices"}}
        found, taken = forge.picture_references("moss", {"msr_moss_do_reference": " "}, bare)
        assert found["moss_do_reference"]["value"] == "Disable" and taken == []
        found, taken = forge.picture_references("moss", {"msr_moss_do_reference": "ai-toolkit"}, bare)
        assert found["moss_do_reference"]["value"] == "ai-toolkit" and taken == ["moss_do_reference"]

    @pytest.mark.parametrize("written", [
        {"msr_krea2_do_reference": "maybe"}, {"msr_reference_max_side": "big"},
        {"msr_reference_max_side": ""}])
    def test_a_value_no_such_setting_could_hold_is_not_taken(self, written):
        found, taken = forge.picture_references("krea2", written, self.references())
        assert taken == []
        assert {key: held["value"] for key, held in found.items()} == {
            "krea2_do_reference": False, "reference_max_side": 1024}

    def test_a_picture_from_before_the_record_carrying_krea_2_edit_v2s_key_keeps_enable_reference_on(self):
        params = {"Krea2 Edit V2": "fit", "Krea2 Edit V2 boost": "2.5"}
        found, taken = forge.picture_references("krea2", params, self.references())
        assert found["krea2_do_reference"]["value"] is True and taken == ["krea2_do_reference"]
        # Its size it does not say: the Settings page's.
        assert found["reference_max_side"]["value"] == 1024

    def test_that_key_says_nothing_of_another_family_or_a_setting_the_host_lacks(self):
        params = {"Krea2 Edit V2": "fit"}
        found, taken = forge.picture_references("moss", params, {"moss_do_reference": dict(MOSS_HELD)})
        assert found["moss_do_reference"]["value"] == "Disable" and taken == []
        found, taken = forge.picture_references("krea2", params, {"reference_max_side": dict(SIZE_HELD)})
        assert taken == [] and list(found) == ["reference_max_side"]

    def test_such_a_key_turns_on_only_a_switch(self, monkeypatch):
        # A setting that is a choice has no one value that means "on".
        monkeypatch.setitem(forge.MADE_WITH_REFERENCE, "moss", ("Some Moss Edit",))
        found, taken = forge.picture_references("moss", {"Some Moss Edit": "1"},
                                                {"moss_do_reference": dict(MOSS_HELD)})
        assert found["moss_do_reference"]["value"] == "Disable" and taken == []

    def test_the_record_wins_over_that_key(self):
        params = {"Krea2 Edit V2": "fit", "msr_krea2_do_reference": "False"}
        found, taken = forge.picture_references("krea2", params, self.references())
        assert found["krea2_do_reference"]["value"] is False and taken == ["krea2_do_reference"]

    def test_a_picture_that_says_nothing_leaves_the_settings_page_as_it_is(self):
        given = self.references()
        given["krea2_do_reference"]["value"] = True
        found, taken = forge.picture_references("krea2", {"Steps": "8"}, given)
        assert found == given and taken == []

    def test_the_settings_pages_answer_is_left_as_it_was(self):
        given = self.references()
        forge.picture_references("krea2", {"msr_krea2_do_reference": "True"}, given)
        assert given["krea2_do_reference"]["value"] is False


class TestAPicturesMacro:
    def made(self, plus, monkeypatch, tmp_path, text, now=False):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        held = dict(KREA_HELD, value=now)
        monkeypatch.setattr(forge, "references_now", lambda family: {
            "krea2_do_reference": dict(held), "reference_max_side": dict(SIZE_HELD)})
        infotext_of(monkeypatch, text)
        (item,) = objects.plan(plus, "@object.info.cars/cary.png").items
        return item.macro

    def test_it_runs_under_what_the_picture_was_made_with(self, plus, monkeypatch, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger="model_chain")
        macro = self.made(plus, monkeypatch, tmp_path, INFOTEXT + ", Denoising strength: 1, "
                          "msr_krea2_do_reference: True, msr_reference_max_side: 1536")
        assert macro["settings"]["references"] == {"krea2_do_reference": True,
                                                   "reference_max_side": 1536}
        # What a run hands Forge as its own settings, and what the macro's list shows.
        assert forge.run_settings(macro["settings"]["references"]) == {
            "krea2_do_reference": True, "reference_max_side": 1536}
        shown = {row["key"]: row["value"] for row in macro["sheet"] if row.get("setting")}
        assert shown == {"krea2_do_reference": True, "reference_max_side": 1536}
        # The logger stamps the time after "Model Chain".
        said = [record.getMessage().split("]: ", 1)[-1] for record in caplog.records
                if "reference settings the picture was made with" in record.getMessage()]
        assert said == ["a macro of a picture's settings runs under the reference settings the "
                        "picture was made with: [Krea2] Enable Reference True; Maximum Side "
                        "Length for Reference Images 1536"]
        assert "cary" not in said[0]

    def test_a_v2_edit_made_before_the_record_keeps_enable_reference_on(self, plus, monkeypatch, tmp_path):
        macro = self.made(plus, monkeypatch, tmp_path, INFOTEXT + ", Denoising strength: 1, "
                          "Krea2 Edit V2: fit, Krea2 Edit V2 boost: 2.5, Krea2 Edit V2 placement: beside")
        assert macro["settings"]["references"] == {"krea2_do_reference": True,
                                                   "reference_max_side": 1024}

    def test_one_that_says_nothing_runs_under_the_settings_page(self, plus, monkeypatch, tmp_path, caplog):
        caplog.set_level(logging.INFO, logger="model_chain")
        macro = self.made(plus, monkeypatch, tmp_path, INFOTEXT + ", Denoising strength: 1", now=True)
        assert macro["settings"]["references"] == {"krea2_do_reference": True,
                                                   "reference_max_side": 1024}
        assert not [record for record in caplog.records
                    if "reference settings the picture was made with" in record.getMessage()]


class TestTheTurnsScript:
    def test_its_process_records_them_and_never_stops_a_generation(self, monkeypatch):
        import model_chain_turns
        from modules import errors

        seen, reported = [], []
        monkeypatch.setattr(forge, "record_references", lambda p: seen.append(p))
        monkeypatch.setattr(errors, "report", lambda message, *, exc_info=False: reported.append(message))
        script = model_chain_turns.ScriptModelChainTurns()
        p = object()
        script.process(p, "an argument")
        assert seen == [p] and reported == []
        monkeypatch.setattr(forge, "record_references", lambda p: (_ for _ in ()).throw(RuntimeError("x")))
        script.process(p)
        assert reported and "reference settings could not be recorded" in reported[-1]
