"""A WanGP macro's LoRA schedules (docs/28 §23).

2026-12-10: "the macro are not supporting phases that have different values for each
step. I need that. I currently have it supported for my wan2gp plugin, and need my macro
to support step wise scheduling." A WanGP LoRA keeps WanGP's own multiplier token -- one
strength, one a guidance phase (``1;0.5``), one a step (``1,0.8,0.6``), one a step in
each phase (``1,0.8;0.7,0.5``) -- and a run hands WanGP nothing of its LoRAs while they
are the snapshot's own, so WanGP runs the string it recorded byte for byte.
"""

from __future__ import annotations

import pytest

import mc_plus_jobs as jobs
import mc_plus_macros as macros
from test_plus_jobs import Mini, call, data, job, key, made  # noqa: F401

SNAPSHOT = {"activated_loras": ["high.safetensors", "low.safetensors"],
            "loras_multipliers": "1,0.8;0 0;1\n#lora_off 0 0"}


def wangp_macro(name="ltx.go", loras=None, settings=None):
    held = {"snapshot": {"model_type": "ltx23", "settings": dict(settings or SNAPSHOT)},
            "target": {"model": "ltx23"}, "model": "ltx23"}
    fields = {} if loras is None else {"loras": loras}
    return macros.create(target="wangp", family="ltx23", kind="video", name=name,
                         settings=held, **fields)


class TestTheToken:
    @pytest.mark.parametrize("token", ["0.8", "1;0.5", "1,0.8,0.6", "1,0.8;0.7,0.5", "0.5:0.9",
                                       "-10,10", ".5", "-0.25"])
    def test_wangps_own_tokens_are_kept_as_written(self, token):
        assert macros.clean_multiplier(token) == token

    @pytest.mark.parametrize("token", ["", None, "1;", ";1", "a", "1 2", "11", "1,-10.5",
                                       "1e3", "1,,2", "nan", "1;" * 200 + "1"])
    def test_anything_else_is_none(self, token):
        assert macros.clean_multiplier(token) is None

    def test_a_schedule_is_more_than_one_strength(self):
        assert not macros.scheduled("0.8")
        assert all(macros.scheduled(token) for token in ("1;0.5", "1,0.5", "0.5:1"))

    @pytest.mark.parametrize("one, other, same", [
        ("1.0", "1", True), ("1;0.50", "1;0.5", True), ("1,0.8;0.6", "1.0,.8;0.6", True),
        ("1;0.5", "1,0.5", False), ("1;0.5", "1;0.6", False), ("1;0.5", "1;0.5;0", False),
        ("1", "a", False)])
    def test_two_tokens_are_the_same_when_they_say_the_same_strengths(self, one, other, same):
        assert macros.same_multiplier(one, other) is same


class TestReadFromWanGP:
    def test_each_activated_lora_has_its_token_as_wangp_reads_it(self):
        found = macros.wangp_loras({"activated_loras": ["a", "b", "c", "d"],
                                    "loras_multipliers": "#all off 0 0 0\n1 1|0.8;0.4,0.2"})
        assert found == [{"name": "a", "multiplier": "1"}, {"name": "b", "multiplier": "1"},
                         {"name": "c", "multiplier": "0.8;0.4,0.2"},
                         {"name": "d", "multiplier": "1"}]

    def test_no_loras_activated_is_none(self):
        assert macros.wangp_loras({"activated_loras": "a", "loras_multipliers": "1"}) == []
        assert macros.wangp_loras(None) == []


class TestKept:
    def test_a_wangp_lora_keeps_its_token_and_its_first_number(self):
        record = wangp_macro(loras=[{"name": "high.safetensors", "multiplier": "1,0.8;0"},
                                    {"name": "low.safetensors", "multiplier": "0;1"}])
        assert record["loras"] == [
            {"name": "high.safetensors", "weight": 1.0, "multiplier": "1,0.8;0"},
            {"name": "low.safetensors", "weight": 0.0, "multiplier": "0;1"}]

    def test_a_forge_lora_takes_one_weight(self):
        record = macros.create(target="txt2img", family="krea2", kind="image", name="krea.cat",
                               settings={"tab": "txt2img", "frozen": {"values": [],
                                                                      "descriptors": []},
                                         "checkpoint": "k"},
                               loras=[{"name": "detail", "weight": 0.7, "multiplier": "1;0.5"}])
        assert record["loras"] == [{"name": "detail", "weight": 0.7}]

    def test_an_edit_with_a_token_wangp_cannot_read_is_refused_in_a_sentence(self):
        record = wangp_macro()
        with pytest.raises(macros.Refused) as refusal:
            macros.update(record["id"], {"loras": [{"name": "high.safetensors",
                                                    "multiplier": "1;"}]})
        assert str(refusal.value).endswith(
            "-- one number, or a schedule: 1;0.5 a strength per phase, 1,0.8,0.6 per step.")

    def test_a_macro_flattened_before_has_its_snapshots_schedule_again(self):
        """Saved before LoRAs kept their tokens: each kept its first number alone."""
        record = wangp_macro(loras=[{"name": "high.safetensors", "weight": 1},
                                    {"name": "low.safetensors", "weight": 0.4}])
        assert record["loras"] == [
            {"name": "high.safetensors", "weight": 1.0, "multiplier": "1,0.8;0"},
            # Changed since -- the schedule's first number was 0 -- so it stays yours.
            {"name": "low.safetensors", "weight": 0.4}]
        assert macros.get(record["id"])["loras"] == record["loras"]

    def test_one_kept_by_an_older_build_is_read_with_its_snapshots_schedule(self):
        import json

        record = wangp_macro(loras=[{"name": "high.safetensors", "multiplier": "1,0.8;0"}])
        stored = json.loads(macros.path().read_text(encoding="utf-8"))
        # As a build before tokens wrote it: the first number alone.
        stored["macros"][0]["loras"] = [{"name": "high.safetensors", "weight": 1.0}]
        macros.path().write_text(json.dumps(stored), encoding="utf-8")
        assert macros.get(record["id"])["loras"] == [
            {"name": "high.safetensors", "weight": 1.0, "multiplier": "1,0.8;0"}]


class TestRun:
    def _run(self, key, monkeypatch, record):
        mini = Mini(monkeypatch, ["done"])
        (found,) = made(key, [call(record["name"], "it walks")], named=[record["name"]])
        jobs._work(jobs._next("wangp"))
        assert job(found["id"])["state"] in ("done", "failed")
        (sent,) = mini.submitted
        return sent["loras"]

    def test_the_snapshots_own_loras_are_left_to_wangp(self, key, monkeypatch):
        record = wangp_macro(loras=[{"name": "high.safetensors", "multiplier": "1.0,.8;0"},
                                    {"name": "low.safetensors", "multiplier": "0;1"}])
        assert self._run(key, monkeypatch, record) is None

    def test_a_macro_flattened_before_is_left_to_wangp_too(self, key, monkeypatch):
        record = wangp_macro(loras=[{"name": "high.safetensors", "weight": 1},
                                    {"name": "low.safetensors", "weight": 0}])
        assert self._run(key, monkeypatch, record) is None

    def test_a_changed_schedule_goes_with_every_lora_and_its_token(self, key, monkeypatch):
        record = wangp_macro(loras=[{"name": "high.safetensors", "multiplier": "1,0.9;0"},
                                    {"name": "low.safetensors", "multiplier": "0;1"}])
        assert self._run(key, monkeypatch, record) == [
            {"name": "high.safetensors", "weight": 1.0, "multiplier": "1,0.9;0"},
            {"name": "low.safetensors", "weight": 0.0, "multiplier": "0;1"}]

    def test_one_taken_off_or_moved_goes_as_the_list_now_is(self, key, monkeypatch):
        record = wangp_macro(loras=[{"name": "low.safetensors", "multiplier": "0;1"},
                                    {"name": "high.safetensors", "multiplier": "1,0.8;0"}])
        assert [entry["name"] for entry in self._run(key, monkeypatch, record)] == [
            "low.safetensors", "high.safetensors"]

    def test_a_lora_put_in_anothers_place_at_its_strength_goes_as_the_list_now_is(
            self, key, monkeypatch):
        record = wangp_macro(loras=[{"name": "other.safetensors", "multiplier": "1,0.8;0"},
                                    {"name": "low.safetensors", "multiplier": "0;1"}])
        assert [entry["name"] for entry in self._run(key, monkeypatch, record)] == [
            "other.safetensors", "low.safetensors"]

    def test_one_strength_with_more_places_than_a_weight_keeps_is_left_to_wangp(
            self, key, monkeypatch):
        """Kept before as its rounded first number: 0.8125 as the weight 0.812."""
        record = wangp_macro(loras=[{"name": "high.safetensors", "weight": 0.812}],
                             settings={"activated_loras": ["high.safetensors"],
                                       "loras_multipliers": "0.8125"})
        assert record["loras"] == [{"name": "high.safetensors", "weight": 0.812,
                                    "multiplier": "0.8125"}]
        assert self._run(key, monkeypatch, record) is None

    def test_a_plain_weight_goes_as_its_own_token(self, key, monkeypatch):
        record = wangp_macro(loras=[{"name": "extra.safetensors", "weight": 0.75}],
                             settings={"activated_loras": [], "loras_multipliers": ""})
        assert self._run(key, monkeypatch, record) == [
            {"name": "extra.safetensors", "weight": 0.75, "multiplier": "0.75"}]
