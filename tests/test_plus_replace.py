"""Saving a macro over the one that has its name, and what a WanGP macro's LoRA strengths
are spread over (docs/28 §109).

The user, 2026-12-24: "I should be able to save macro and overwrite an existing macro of the
same name."
"""

from __future__ import annotations

import pytest

import mc_plus_api as api
import mc_plus_compare as compare
import mc_plus_macros as macros
from test_plus_api import Mini, a_wangp_snapshot, wangp  # noqa: F401
from test_plus_macros import data, made  # noqa: F401


class TestOverTheMacroThatHasTheName:
    def test_it_is_asked_first_and_nothing_is_changed(self):
        old = made(label="Cats")
        with pytest.raises(macros.Taken) as said:
            made(label="Dogs")
        assert str(said.value) == "There is already a macro called @krea.cat."
        assert macros.catalog() == [old]

    def test_replaced_it_is_the_same_macro_with_the_new_ones_settings(self):
        old = made(label="Cats", loras=[{"name": "a", "weight": 1}])
        new = made(label="Dogs", loras=[{"name": "b", "weight": 0.5}], replace=True)
        # Its cards, its fixed seed and its chosen LoRAs are kept by its id.
        assert (new["id"], new["created"]) == (old["id"], old["created"])
        assert macros.catalog() == [new]
        assert new["label"] == "Dogs" and new["loras"] == [{"name": "b", "weight": 0.5}]

    def test_what_the_form_leaves_out_stays_as_it_was(self):
        made(label="Cats", guide="My own words.")
        kept = made(replace=True)
        assert (kept["label"], kept["guide"]) == ("Cats", "My own words.")
        assert made(replace=True, guide="New words.")["guide"] == "New words."

    def test_of_another_model_it_is_another_macro_with_that_models_guide(self):
        old = made(guide="My own words.")
        new = made(family="moss", replace=True)
        assert new["id"] != old["id"] and macros.catalog() == [new]
        assert new["guide"] == macros.starting_guide("moss", "image", False)

    def test_replacing_needs_no_room_for_one_more(self, monkeypatch):
        made()
        monkeypatch.setattr(macros, "MAX_MACROS", 1)
        made(replace=True)
        with pytest.raises(macros.Refused, match="Delete one first"):
            made("krea.dog", replace=True)

    def test_with_the_name_free_it_is_saved_as_ever(self):
        assert made(replace=True)["name"] == "krea.cat"

    def test_a_reserved_name_is_refused_all_the_same(self):
        with pytest.raises(macros.Refused, match="choose another name"):
            made("image.cat", replace=True)


class TestARename:
    def test_onto_anothers_name_deletes_that_one(self):
        cat, dog = made(), made("krea.dog")
        with pytest.raises(macros.Taken):
            macros.update(dog["id"], {"name": "krea.cat"})
        assert len(macros.catalog()) == 2
        macros.update(dog["id"], {"name": "krea.cat"}, replace=True)
        assert [(one["id"], one["name"]) for one in macros.catalog()] == [(dog["id"], "krea.cat")]
        assert cat["id"] != dog["id"]

    def test_its_own_name_is_no_ones_else(self):
        cat = made()
        made("krea.dog")
        macros.update(cat["id"], {"name": "krea.cat", "label": "x"}, replace=True)
        assert len(macros.catalog()) == 2


class TestTheRoutes:
    def test_a_snapshot_is_still_held_when_the_name_was_taken(self, wangp):
        wangp["module"] = Mini(a_wangp_snapshot())
        first = api.snapshot({"source": "wangp"})[1]
        assert api.macro_save({"preview": first["preview"], "name": "ltx.walk", "kind": "video"})[0] == 200
        body = {"preview": api.snapshot({"source": "wangp"})[1]["preview"], "name": "ltx.walk", "kind": "video"}
        status, answer = api.macro_save(body)
        assert (status, answer["error"]["code"]) == (409, "taken")
        status, answer = api.macro_save(dict(body, replace=True))
        assert status == 200 and len(macros.catalog()) == 1
        assert answer["macro"]["lora_run"]["steps"] == first["lora_run"]["steps"] == [8, 3]

    def test_a_rename(self):
        made()
        dog = made("krea.dog")
        status, answer = api.macro_update(dog["id"], {"name": "krea.cat"})
        assert (status, answer["error"]["code"]) == (409, "taken")
        assert api.macro_update(dog["id"], {"name": "krea.cat", "replace": True})[0] == 200
        assert len(macros.catalog()) == 1

    def test_loras_saved_as_a_new_macro(self, monkeypatch):
        cat = made()
        dog = made("krea.dog")
        monkeypatch.setattr(compare, "_record", lambda *args: cat)
        monkeypatch.setattr(compare, "_found", lambda *args: (0, None))
        monkeypatch.setattr(compare, "_known", lambda *args: {})
        monkeypatch.setattr(compare, "read", lambda *args: [{"name": "a", "weight": 0.5}])
        with pytest.raises(compare.CompareRefused) as said:
            compare.save_new(None, "x", [], [], name="krea.dog")
        assert said.value.code == "taken" and "Save it again to replace that one." in str(said.value)
        compare.save_new(None, "x", [], [], name="krea.dog", replace=True)
        assert macros.get("krea.dog")["loras"] == [{"name": "a", "weight": 0.5}]
        assert macros.get("krea.dog")["id"] == dog["id"]


def run_of(family, **settings):
    return macros.lora_run({"target": "wangp", "family": family,
                            "settings": {"snapshot": {"settings": settings}}})


class TestWhatStrengthsAreSpreadOver:
    """As the user's WanGP plugin has it (Wan2GP_lora's ``ui_payloads``)."""

    @pytest.mark.parametrize("mode, steps, capacity", [
        (2, [8, 3], 2), ("2~", [8, 3], 2), (None, [8, 3], 2), (1, [8], 1), ("1", [8], 1)])
    def test_ltx_runs_eight_steps_then_three_whatever_the_counter_says(self, mode, steps, capacity):
        settings = {"num_inference_steps": 30}
        if mode is not None:
            settings["guidance_phases"] = mode
        for family in ("ltx23", "ltx25"):
            found = run_of(family, **settings)
            assert (found["steps"], found["phases"], found["capacity"]) == (steps, len(steps), capacity)
            assert found["match"] == [6, 7, 8]

    def test_minimax_runs_its_own_counts_and_always_takes_two_phases(self):
        found = run_of("minimax_h3", num_inference_steps=20, num_inference_steps2=5, guidance_phases=2)
        assert found == {"steps": [20, 5], "phases": 2, "capacity": 2, "match": []}
        assert run_of("minimax_h3", num_inference_steps=20, guidance_phases=2)["steps"] == [20, 3]
        found = run_of("minimax_h3", num_inference_steps=20, guidance_phases=1)
        assert (found["steps"], found["capacity"]) == ([20], 2)

    def test_steps_saved_over_the_snapshots_are_the_ones_that_run(self):
        found = macros.lora_run({"target": "wangp", "family": "minimax_h3", "saved": {"num_inference_steps": 12},
                                 "sheet": [{"key": "num_inference_steps", "name": "num_inference_steps"}],
                                 "settings": {"snapshot": {"settings": {"num_inference_steps": 20}}}})
        assert found["steps"] == [12, 3]

    def test_a_forge_macro_has_none(self):
        assert macros.public(made())["lora_run"] is None
