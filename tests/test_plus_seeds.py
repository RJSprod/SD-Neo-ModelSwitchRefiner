"""Seeds chosen and recorded for every run, kept when asked (docs/28 §50); size and seed
ticked on every macro (§49); and @NAME.update saving a whole run (§51).

The user, 2026-12-12: "let the model choose to fix the seed. all of the settings should
be capable of being recorded as default by .update". Approved the same day: .update saves
a seed only when the run's seed was fixed on purpose, and size and seed are ticked on every
macro, old and new, each lockable on the macro.

The real job runner and macro store; Forge and WanGP are stand-ins, as ``test_plus_jobs``
has them.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import json
import logging

import pytest

import mc_plus
import mc_plus_jobs as jobs
import mc_plus_loras as loras
import mc_plus_macros as macros
from mc_llm_conversation_store import Key
from prompt_master.chat.history import Message
from test_plus import message
from test_plus_jobs import (RESOLUTIONS, SHEET, Forge, Mini, call, conversation, data, job, key,  # noqa: F401
                            lines, macro, made, sides)

WANGP_SHEET = [{"key": "size", "name": "resolution", "value": "832x480", "type": "size"},
               {"key": "num_inference_steps", "name": "num_inference_steps", "value": 8, "type": "int"},
               {"key": "seed", "name": "seed", "value": -1, "type": "int"}]


@pytest.fixture
def drawn(monkeypatch):
    """The seeds Conversation+ draws, in order: 500, 501, ..."""
    seeds = iter(range(500, 600))
    monkeypatch.setattr(jobs, "_draw_seed", lambda: next(seeds))


def run(lane="forge"):
    found = jobs._next(lane)
    jobs._work(found)
    return job(found["id"])


def seeded(seed, size=(64, 48)):
    """A picture whose infotext says the seed it was made with, as Forge writes it."""
    from PIL import Image

    image = Image.new("RGB", size, "blue")
    image.info["parameters"] = f"a cat\nSteps: 8, Seed: {seed}, Size: {size[0]}x{size[1]}"
    return image


def wangp_macro(name="ltx.walk", **fields):
    fields.setdefault("sheet", WANGP_SHEET)
    return macros.create(target="wangp", family="ltx23", kind="video", name=name,
                         settings={"snapshot": {"model_type": "ltx23", "settings": {"seed": -1}},
                                   "target": {"model": "ltx23"}, "model": "ltx23"}, **fields)


# ------------------------------------------------------------------ the seed --


class TestEveryRunsSeed:
    def test_each_run_draws_one_records_it_and_hands_it_to_forge(self, key, monkeypatch, drawn):
        forge = Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat")], named=["krea.cat"])
        done = run()
        assert forge.prepared[0]["seed"] == 500 == done["seed"]
        assert done["seed_fixed"] is False and done["seed_asked"] == ""
        assert done["outputs"][0]["seed"] == 500
        # The next draws another: the Seed box Forge's snapshot holds (1234) is never used.
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert run()["seed"] == 501 and forge.prepared[1]["seed"] == 501

    def test_the_seed_a_pictures_infotext_says_is_its_own(self, key, monkeypatch, drawn):
        Forge(monkeypatch, pictures=[seeded(4242), seeded(4243)])
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat")], named=["krea.cat"])
        done = run()
        assert [output["seed"] for output in done["outputs"]] == [4242, 4243] and done["seed"] == 500

    def test_a_batch_without_seeds_in_its_infotext_counts_them_as_forge_does(self, key, monkeypatch, drawn):
        from PIL import Image

        Forge(monkeypatch, pictures=[Image.new("RGB", (8, 8)) for _ in range(3)])
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert [output["seed"] for output in run()["outputs"]] == [500, 501, 502]

    def test_a_seed_drawn_is_one_both_lanes_take(self):
        for _ in range(300):
            assert 0 <= jobs._draw_seed() <= jobs.DRAWN_SEED_TOP
        assert jobs.DRAWN_SEED_TOP <= min(jobs.SEED_TOP.values())

    def test_a_seed_is_read_off_an_infotext_as_forge_writes_it(self):
        assert jobs.seed_in("a cat\nSteps: 20, Seed: 1234, Size: 512x512") == 1234
        assert jobs.seed_in("Seed: 7") == 7
        # A variation seed is not the seed.
        assert jobs.seed_in("Steps: 2, Variation seed: 9, Seed: 3") == 3
        assert jobs.seed_in("Steps: 2, Variation seed: 9") is None
        assert jobs.seed_in("no seed here") is None and jobs.seed_in(None) is None
        assert jobs.seed_in("Seed: 1\nSteps: 2, Seed: 5") == 5


class TestASeedKept:
    def test_a_call_may_give_a_number(self, key, monkeypatch, drawn):
        forge = Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        done = run()
        assert forge.prepared[0]["seed"] == 1234 and forge.prepared[0]["changes"] == {}
        assert (done["seed"], done["seed_fixed"], done["seed_asked"]) == (1234, True, "1234")

    def test_same_is_the_seed_the_macro_last_used_in_this_conversation(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        macro("krea.dog", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "same"})], named=["krea.cat"])
        first = run()
        # Nothing of it ran here to be the same as: the seed drawn is the one kept from now on.
        assert (first["seed"], first["seed_fixed"]) == (500, True)
        assert first["note"] == ('seed="same": @krea.cat has not run in this conversation yet, so a new '
                                 "seed was drawn and fixed.")
        # Another macro's run is not this one's.
        made(key, [call("krea.dog")], named=["krea.dog"])
        assert run()["seed"] == 501
        made(key, [call("krea.cat", settings={"seed": "same"})], named=["krea.cat"])
        second = run()
        assert (second["seed"], second["seed_fixed"], second["note"]) == (500, True, "")
        # Nor is another thread's.
        other = Key(character="Ada", thread_id="t2")
        mc_plus.set_state(other, on=True)
        made(other, [call("krea.cat", settings={"seed": "same"})], named=["krea.cat"])
        assert run()["seed"] == 502

    def test_at_image_n_is_the_seed_that_picture_was_made_with(self, key, monkeypatch, drawn):
        Forge(monkeypatch, pictures=[seeded(4242)])
        macro("krea.cat", sheet=SHEET)
        mc_plus.number_pictures(key, ["you.jpg"])
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert run()["outputs"][0]["number"] == 2
        made(key, [call("krea.cat", settings={"seed": "@image.2"})], named=["krea.cat"])
        kept = run()
        assert (kept["seed"], kept["seed_fixed"], kept["seed_asked"]) == (4242, True, "@image.2")
        # A picture of yours says no seed: a new one, and said.
        made(key, [call("krea.cat", settings={"seed": "@image.1"})], named=["krea.cat"])
        yours = run()
        assert yours["seed_fixed"] is False
        assert yours["note"] == "@image.1 does not say the seed it was made with, so a new seed was drawn."

    def test_new_is_a_new_one_over_a_seed_the_macro_keeps(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        macros.update(record["id"], {"saved": {"seed": 77}})
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert (run()["seed"], job(jobs.for_thread(key)[-1]["id"])["seed_fixed"]) == (77, True)
        made(key, [call("krea.cat", settings={"seed": "new"})], named=["krea.cat"])
        fresh = run()
        assert (fresh["seed"], fresh["seed_fixed"], fresh["seed_asked"]) == (500, False, "new")
        # A new one asked for is no seed refused: nothing to say.
        assert fresh["note"] == ""

    def test_a_number_a_lane_does_not_take_is_a_new_one_said(self, key):
        found = {"id": "j1", "macro": "ltx.walk", "target": "wangp", "character": "Ada", "thread_id": "t1"}
        # WanGP's Seed slider stops at 999999999; Forge's own draw at 4294967294.
        assert jobs._resolve_seed(found, "1500000000") == (
            None, "seed 1500000000 is not one it takes, so a new seed was drawn.")
        assert jobs._resolve_seed(found, "999999999") == (999999999, "")
        assert jobs._resolve_seed(dict(found, target="txt2img"), "1500000000") == (1500000000, "")
        assert jobs._resolve_seed(dict(found, target="txt2img"), "4294967295")[0] is None

    def test_a_wangp_snapshots_own_seed_is_kept_and_at_minus_one_a_new_one_is_drawn(
            self, key, monkeypatch, drawn):
        mini = Mini(monkeypatch, ["done", "done"])
        kept = [dict(row, value=99) if row["key"] == "seed" else row for row in WANGP_SHEET]
        wangp_macro("ltx.keep", sheet=kept)
        wangp_macro("ltx.new")
        made(key, [call("ltx.keep")], named=["ltx.keep"])
        made(key, [call("ltx.new")], named=["ltx.new"])
        first, second = run("wangp"), run("wangp")
        assert (first["seed"], first["seed_fixed"]) == (99, True)
        assert (second["seed"], second["seed_fixed"]) == (500, False)
        assert [sent["macro"]["snapshot"]["settings"]["seed"] for sent in mini.submitted] == [99, 500]


class TestAgainAndReroll:
    def test_again_is_another_take_and_re_roll_keeps_the_calls_seed(self, conversation, monkeypatch, drawn):
        first, _ = conversation.ids
        with jobs._lock:
            job(first)["changes"] = {"seed": 1234}
            job(first)["prompt"] = "a tabby cat"
            jobs._end_locked(job(first), jobs.DONE)
        again = jobs.again(first)
        assert again["seed_new"] is True and "seed" not in again
        assert jobs._seed_for(job(again["id"]), macros.get("krea.cat")) == {
            "value": 500, "fixed": False, "asked": "", "here": False, "note": ""}
        rerolled = jobs.again(first, reroll=True)
        assert rerolled["seed_new"] is False
        assert jobs._seed_for(job(rerolled["id"]), macros.get("krea.cat"))["value"] == 1234


# ------------------------------------------------------------ ticked by default --


class TestSizeAndSeedTickedOnEveryMacro:
    def test_a_file_of_the_second_form_is_ticked_once_and_an_untick_after_stays(self, data, caplog):
        def stored(name, editable, sheet=SHEET):
            return {"name": name, "target": "txt2img", "family": "krea2", "kind": "image",
                    "settings": {"x": 1}, "sheet": sheet, "editable": editable}

        (data / macros.FILE_NAME).write_text(json.dumps({"schema": 2, "macros": [
            stored("krea.cat", []), stored("krea.dog", ["steps"]), stored("krea.old", [], sheet=[])]}),
            encoding="utf-8")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            found = {record["name"]: record["editable"] for record in macros.catalog()}
        assert found == {"krea.cat": ["size", "seed"], "krea.dog": ["size", "steps", "seed"],
                         "krea.old": []}
        written = json.loads((data / macros.FILE_NAME).read_text(encoding="utf-8"))
        assert written["schema"] == macros.SCHEMA == 3
        assert lines(caplog) == ["Conversation+: size and seed are ticked for the model on 2 macros "
                                 "now; untick either on a macro to keep it as the macro has it"]
        # Unticked after: it stays unticked, and nothing more is said.
        caplog.clear()
        macros.update(macros.get("krea.cat")["id"], {"editable": []})
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert macros.get("krea.cat")["editable"] == []
        assert lines(caplog) == []

    def test_a_macro_of_an_objects_settings_lets_the_model_set_them_too(self):
        temporary = macros.temporary(target="txt2img", family="krea2", kind="image", name="object.info.cat.png",
                                     settings={"x": 1}, sheet=SHEET)
        assert temporary["editable"] == ["size", "seed"]

    def test_unticked_a_call_changes_neither(self, key, monkeypatch, drawn):
        forge = Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET, editable=[])
        (found,) = made(key, [call("krea.cat", settings={"seed": "1234", "size": "1344x768"})],
                        named=["krea.cat"])
        assert found["changes"] == {}
        done = run()
        assert forge.prepared[0]["seed"] == 500 and done["seed_fixed"] is False
        assert "@krea.cat does not let the model change size" in done["note"]


# --------------------------------------------------- @NAME.update saves a run --


def you(text):
    return Message(role="user", versions=[text], loras=[])


class TestUpdateSavesTheLastRun:
    def ran(self, **fields):
        found = {"size": {"width": 1344, "height": 768}, "size_asked": True, "seed": 5, "seed_fixed": False,
                 "seed_asked": "", "changes": {}, "loras": None}
        found.update(fields)
        return lambda macro_id: found

    def test_the_size_asked_its_settings_and_its_loras_are_saved(self, key):
        macro("krea.photo", sheet=SHEET, editable=["size", "steps", "seed"])
        found = loras.save_last_run(key, "krea.photo", [you("x")], last_run=self.ran(
            changes={"steps": 40}, loras=[{"name": "base", "weight": 1.0}, {"name": "realism", "weight": -0.5}]))
        record = macros.get("krea.photo")
        assert record["size"] == {"width": 1344, "height": 768, "mode": "fixed"}
        assert record["saved"] == {"steps": 40} and len(record["loras"]) == 2
        assert found["said"] == "@krea.photo keeps 1344x768, steps 40 and 2 LoRAs now: base 1, realism -0.5."
        # Its sheet shows what was saved, marked; and every run uses it.
        (steps,) = [row for row in macros.public(record)["sheet"] if row["key"] == "steps"]
        assert steps["value"] == 40 and steps["saved"] is True
        assert record["saved"] == {"steps": 40}

    def test_a_seed_is_saved_only_when_the_call_kept_one(self, key):
        macro("krea.photo", sheet=SHEET)
        said = loras.save_last_run(key, "krea.photo", [you("x")], last_run=self.ran(
            size_asked=False, seed=777, seed_fixed=True, seed_asked="same"))["said"]
        assert said == "@krea.photo keeps seed 777 now." and macros.get("krea.photo")["saved"] == {"seed": 777}
        assert macros.seed_of(macros.get("krea.photo")) == 777
        # seed="new" saves a new one each run again.
        said = loras.save_last_run(key, "krea.photo", [you("x")], last_run=self.ran(
            size_asked=False, seed=9, seed_fixed=False, seed_asked="new"))["said"]
        assert said == "@krea.photo keeps a new seed each run now."
        assert macros.get("krea.photo")["saved"] == {"seed": -1} and macros.seed_of(macros.get("krea.photo")) is None
        # A seed drawn as every run draws one is not saved.
        loras.save_last_run(key, "krea.photo", [you("x")], last_run=self.ran())
        assert macros.get("krea.photo")["saved"] == {"seed": -1}

    def test_a_wangp_macro_is_saved_into_too(self, key):
        record = wangp_macro("ltx.move", resolutions=RESOLUTIONS,
                             editable=["size", "num_inference_steps", "seed"])
        found = loras.save_last_run(key, "ltx.move", [you("x")], last_run=self.ran(
            size={"width": 1280, "height": 720}, changes={"num_inference_steps": 12}))
        assert found["said"] == "@ltx.move keeps 1280x720 and num_inference_steps 12 now."
        saved = macros.get("ltx.move")
        assert saved["size"]["width"] == 1280 and saved["saved"] == {"num_inference_steps": 12}
        # Its LoRAs are its own as it runs them: kept.
        assert saved["loras"] == record["loras"]

    def test_a_run_at_its_own_settings_has_nothing_to_save(self, key):
        wangp_macro("ltx.move")
        with pytest.raises(loras.LoraRefused) as said:
            loras.save_last_run(key, "ltx.move", [you("x")], last_run=self.ran(size_asked=False))
        assert str(said.value) == "@ltx.move's last run here used its own settings, so there is nothing to save."

    def test_what_update_saved_goes_with_a_retake(self, key):
        record = wangp_macro("ltx.move", editable=["num_inference_steps"])
        macros.update(record["id"], {"saved": {"num_inference_steps": 12, "seed": 5}})
        assert macros.get("ltx.move")["saved"] == {"num_inference_steps": 12, "seed": 5}
        again = macros.retake(record["id"], target="wangp", family="ltx23",
                              settings={"snapshot": {"model_type": "ltx23"}}, sheet=WANGP_SHEET)
        assert again["saved"] == {}

    def test_a_saved_setting_runs_under_what_a_call_changes(self, key, monkeypatch, drawn):
        forge = Forge(monkeypatch)
        record = macro("krea.photo", sheet=SHEET, editable=["steps"])
        macros.update(record["id"], {"saved": {"steps": 40}})
        made(key, [call("krea.photo")], named=["krea.photo"])
        made(key, [call("krea.photo", settings={"steps": "20"})], named=["krea.photo"])
        run(), run()
        assert [given["changes"] for given in forge.prepared] == [{"steps": 40}, {"steps": 20}]

    def test_what_cannot_be_saved_is_left_out(self):
        assert macros._clean_saved({"steps": "x", "model": "m", "size": "1344x768", "seed": "same",
                                    "nothing": 1, "sampler": "DPM++ 2M"}, SHEET) == {"sampler": "DPM++ 2M"}
        assert macros._clean_saved("x", SHEET) == {}

    def test_the_last_run_is_the_newest_with_what_it_ran(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.photo", sheet=SHEET, loras=[{"name": "base", "weight": 1.0}])
        assert jobs.last_run(key, macros.get("krea.photo")["id"]) is None
        made(key, [call("krea.photo", settings={"size": "1344x768", "seed": "same"})], named=["krea.photo"])
        run()
        found = jobs.last_run(key, macros.get("krea.photo")["id"])
        assert found["size"] == {"width": 1344, "height": 768} and found["size_asked"] is True
        assert (found["seed"], found["seed_fixed"], found["seed_asked"]) == (500, True, "same")
        assert found["changes"] == {} and found["loras"] == [{"name": "base", "weight": 1.0}]
        # A run at the macro's own size asked for none, which an update then leaves as it is.
        made(key, [call("krea.photo")], named=["krea.photo"])
        run()
        assert jobs.last_run(key, macros.get("krea.photo")["id"])["size_asked"] is False



class TestTheSeedsGaps:
    """What the first mutation checks of round 109 found no test for."""

    def test_same_is_the_newest_runs_seed(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        for _ in range(3):
            made(key, [call("krea.cat")], named=["krea.cat"])
            run()
        made(key, [call("krea.cat", settings={"seed": "same"})], named=["krea.cat"])
        assert run()["seed"] == 502

    def test_a_batchs_picture_is_its_own_seed(self, key, monkeypatch, drawn):
        from PIL import Image

        Forge(monkeypatch, pictures=[Image.new("RGB", (8, 8)) for _ in range(3)])
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat")], named=["krea.cat"])
        numbers = [output["number"] for output in run()["outputs"]]
        made(key, [call("krea.cat", settings={"seed": f"@image.{numbers[2]}"})], named=["krea.cat"])
        assert run()["seed"] == 502

    def test_again_draws_a_new_seed_over_one_the_macro_keeps(self, conversation, drawn):
        first, _ = conversation.ids
        record = macros.get("krea.cat")
        macros.update(record["id"], {"saved": {"seed": 77}})
        with jobs._lock:
            job(first)["prompt"] = "a tabby cat"
            jobs._end_locked(job(first), jobs.DONE)
        assert jobs._seed_for(job(first), macros.get("krea.cat"))["value"] == 77
        again = jobs.again(first)
        assert jobs._seed_for(job(again["id"]), macros.get("krea.cat"))["value"] == 500

    def test_every_picture_of_one_wangp_run_has_its_seed(self, key, monkeypatch, drawn, tmp_path):
        from PIL import Image

        files = []
        for index in range(2):
            found = tmp_path / f"frame{index}.png"
            Image.new("RGB", (8, 8), "red").save(found)
            files.append(found)
        Mini(monkeypatch, ["done"], files)
        wangp_macro("ltx.still")
        made(key, [call("ltx.still")], named=["ltx.still"])
        assert [output["seed"] for output in run("wangp")["outputs"]] == [500, 500]

    def test_a_count_run_starts_with_nothing_of_a_run_recorded(self):
        ran = {"id": "j1", "state": "done", "seed": 5, "seed_fixed": True, "seed_asked": "same",
               "seed_here": True, "ran": {"seed": 5}, "ran_loras": [], "prompt": "x", "chosen": False,
               "draft": "x"}
        fresh = jobs._count_run(ran, 2, "j2")
        assert not set(jobs.RAN_KEYS) & set(fresh) and "seed_here" not in fresh

    def test_a_seed_past_any_lanes_is_refused_as_the_call_wrote_it(self):
        assert macros.read_seed(str(macros.SEED_ROW_TOP)) == macros.SEED_ROW_TOP
        with pytest.raises(macros.Refused) as said:
            macros.read_seed(str(macros.SEED_ROW_TOP + 1))
        assert str(said.value) == 'seed "4294967295" is not a whole number from -1 to 4294967294.'


# ------------------------------------------------------- a fixed seed stays --


class TestAFixedSeedStays:
    """2026-12-12: "lets give llm the ability to fix or set a seed instead if random". A
    seed a call gives is fixed: every later run of its macro in the thread uses it, until a
    call gives seed="new" (docs/28 §54)."""

    def test_a_number_a_call_gives_is_every_later_runs(self, key, monkeypatch, drawn):
        forge = Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        run()
        made(key, [call("krea.cat")], named=["krea.cat"])
        later = run()
        assert forge.prepared[1]["seed"] == 1234
        assert (later["seed"], later["seed_fixed"], later["seed_asked"], later["seed_here"]) == (
            1234, True, "", True)
        assert later["ran"]["seed_here"] is True
        assert mc_plus.fixed_seed(key, record["id"]) == 1234
        # The line the model reads back after the call says nothing of its seed (2026-12-12:
        # "If I don't ever ask about the seed, the model should never put it into the
        # history of my conversation"); a message that asks about one is told it is fixed.
        line = mc_plus.result_line(later)
        assert line.startswith("[@image.") and "1234" not in line and "seed" not in line
        assert "@krea.cat 1234, fixed in this conversation" in mc_plus.seeds_line(key)

    def test_same_fixes_the_seed_the_macro_last_drew(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat")], named=["krea.cat"])
        first = run()
        assert (first["seed"], first["seed_fixed"], first["seed_here"]) == (500, False, False)
        made(key, [call("krea.cat", settings={"seed": "same"})], named=["krea.cat"])
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert [run()["seed"], run()["seed"]] == [500, 500]

    def test_same_before_any_run_keeps_the_seed_it_draws(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "same"})], named=["krea.cat"])
        made(key, [call("krea.cat")], named=["krea.cat"])
        first, second = run(), run()
        assert (first["seed"], first["seed_fixed"], first["seed_here"]) == (500, True, False)
        assert (second["seed"], second["seed_fixed"], second["seed_here"]) == (500, True, True)

    def test_a_pictures_seed_is_fixed_too(self, key, monkeypatch, drawn):
        Forge(monkeypatch, pictures=[seeded(4242)])
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert run()["outputs"][0]["number"] == 1
        made(key, [call("krea.cat", settings={"seed": "@image.1"})], named=["krea.cat"])
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert [run()["seed"], run()["seed"]] == [4242, 4242]

    @pytest.mark.parametrize("word", ["new", "random", "-1"])
    def test_new_goes_back_to_a_new_seed_each_run_over_the_macros_own(self, key, monkeypatch, drawn, word):
        Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        macros.update(record["id"], {"saved": {"seed": 77}})
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        assert run()["seed"] == 1234
        made(key, [call("krea.cat", settings={"seed": word})], named=["krea.cat"])
        made(key, [call("krea.cat")], named=["krea.cat"])
        fresh, later = run(), run()
        assert (fresh["seed"], fresh["seed_fixed"]) == (500, False)
        # The thread's word stands over the seed the macro keeps: a new one each run here.
        assert (later["seed"], later["seed_fixed"], later["seed_here"]) == (501, False, True)
        assert mc_plus.fixed_seed(key, record["id"]) == -1
        # Another thread runs the macro as it keeps its seed.
        other = Key(character="Ada", thread_id="t2")
        mc_plus.set_state(other, on=True)
        made(other, [call("krea.cat")], named=["krea.cat"])
        assert run()["seed"] == 77

    def test_one_macros_seed_is_its_own_and_one_threads_its_own(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        macro("krea.dog", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        made(key, [call("krea.dog")], named=["krea.dog"])
        assert [run()["seed"], run()["seed"]] == [1234, 500]
        other = Key(character="Ada", thread_id="t2")
        mc_plus.set_state(other, on=True)
        made(other, [call("krea.cat")], named=["krea.cat"])
        assert run()["seed"] == 501

    def test_a_branch_keeps_it_and_a_deleted_thread_takes_it_away(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        run()
        branch = Key(character="Ada", thread_id="t9")
        mc_plus.carry(key, branch)
        assert mc_plus.fixed_seed(branch, record["id"]) == 1234
        mc_plus.forget(key)
        assert mc_plus.fixed_seed(key, record["id"]) is None
        assert mc_plus.fixed_seed(branch, record["id"]) == 1234

    def test_again_is_a_take_of_its_own_and_re_roll_keeps_the_fixed_seed(self, conversation, drawn):
        first, _ = conversation.ids
        record = macros.get("krea.cat")
        here = jobs._key(job(first))
        mc_plus.fix_seed(here, record["id"], 1234)
        with jobs._lock:
            job(first)["prompt"] = "a tabby cat"
            jobs._end_locked(job(first), jobs.DONE)
        again = jobs.again(first)
        assert jobs._seed_for(job(again["id"]), record)["value"] == 500
        # Another take leaves the seed the thread fixed as it was.
        assert mc_plus.fixed_seed(here, record["id"]) == 1234
        rerolled = jobs.again(first, reroll=True)
        assert jobs._seed_for(job(rerolled["id"]), record) == {
            "value": 1234, "fixed": True, "asked": "", "here": True, "note": ""}

    def test_unticked_the_seed_is_the_macros_own_until_ticked_again(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        run()
        macros.update(record["id"], {"editable": ["size"]})
        made(key, [call("krea.cat")], named=["krea.cat"])
        unticked = run()
        assert (unticked["seed"], unticked["seed_fixed"], unticked["seed_here"]) == (500, False, False)
        macros.update(record["id"], {"editable": ["size", "seed"]})
        made(key, [call("krea.cat")], named=["krea.cat"])
        assert run()["seed"] == 1234

    def test_a_seed_that_cannot_be_had_leaves_the_one_fixed(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        made(key, [call("krea.cat", settings={"seed": "@image.99"})], named=["krea.cat"])
        made(key, [call("krea.cat")], named=["krea.cat"])
        _fixed, missing, later = run(), run(), run()
        assert (missing["seed"], missing["seed_fixed"]) == (500, False)
        assert missing["note"] == "@image.99 does not say the seed it was made with, so a new seed was drawn."
        assert later["seed"] == 1234

    def test_a_thread_that_cannot_keep_it_still_runs_at_it(self, key, monkeypatch, drawn, caplog):
        Forge(monkeypatch)
        macro("krea.cat", sheet=SHEET)

        def broken(*_args):
            raise OSError("disk full")

        monkeypatch.setattr(mc_plus, "fix_seed", broken)
        made(key, [call("krea.cat", settings={"seed": "1234"})], named=["krea.cat"])
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            assert run()["seed"] == 1234
        assert f"could not keep the seed a call fixed for @{TAG('krea.cat')}" in caplog.text

    def test_update_saves_the_seed_the_thread_fixed_or_its_new_one_each_run(self, key, monkeypatch, drawn):
        Forge(monkeypatch)
        macro("krea.photo", sheet=SHEET)
        made(key, [call("krea.photo", settings={"seed": "1234"})], named=["krea.photo"])
        made(key, [call("krea.photo")], named=["krea.photo"])
        run(), run()

        def last(macro_id):
            return jobs.last_run(key, macro_id)

        loras.save_last_run(key, "krea.photo", [you("x")], last_run=last)
        assert macros.get("krea.photo")["saved"] == {"seed": 1234}
        made(key, [call("krea.photo", settings={"seed": "new"})], named=["krea.photo"])
        made(key, [call("krea.photo")], named=["krea.photo"])
        run(), run()
        assert loras.save_last_run(key, "krea.photo", [you("x")], last_run=last)["said"] == (
            "@krea.photo keeps a new seed each run and no LoRAs now.")
        assert macros.get("krea.photo")["saved"] == {"seed": -1}

    def test_the_model_is_told_how_and_the_seed_its_thread_has(self, key):
        record = macro("krea.cat", sheet=SHEET, guide="Describe the cat.")
        # In its reference since 2026-12-22, never in the system prompt.
        block = mc_plus.guide_block(record, key=key)
        assert ('seed="same" fixes the seed the macro last used here, seed="@image.N" or '
                '"@video.N" the seed that picture or video was made with, and a number that number. '
                "A fixed seed stays for every later run of that macro in this conversation, until a "
                'call gives seed="new"') in block
        assert mc_plus.SEED_RULE not in mc_plus.plus_note(key)

        def said(found):
            # Its settings, as they go with a message that names it and asks about its seed.
            return "\n".join(mc_plus.settings_lines(found, key, asked=mc_plus.asked_in("its seed?")))

        assert "seed=a new one each run" in said(record)
        mc_plus.fix_seed(key, record["id"], 1234)
        assert "seed=1234 (fixed in this conversation)" in said(record)
        # Only a message that asks about a seed is told the thread's (2026-12-12).
        found = mc_plus.decide(key, [message("user", "@krea.cat a cat")], "send")
        assert "1234" not in found["guides"] and "seed=1234" not in found["guides"]
        assert "As the user asked" not in found["guides"]
        found = mc_plus.decide(key, [message("user", "@krea.cat a cat, which seed is it on?")], "send")
        assert "seed=1234 (fixed in this conversation)" in found["guides"]
        mc_plus.fix_seed(key, record["id"], -1)
        assert "seed=a new one each run" in said(record)
        # Unticked, its seed is the macro's own, whatever the thread fixed.
        mc_plus.fix_seed(key, record["id"], 1234)
        macros.update(record["id"], {"editable": ["size", "seed", "steps"]})
        assert "seed=1234 (fixed in this conversation)" in said(macros.get("krea.cat"))
        macros.update(record["id"], {"editable": ["size", "steps"]})
        assert mc_plus._fixed_here(key, macros.get("krea.cat")) is None
        # Without a thread, the macro's own way.
        assert mc_plus._fixed_here(None, macros.get("krea.cat")) is None

    def test_a_fixed_seed_the_file_garbles_is_none(self, key):
        found = json.loads(mc_plus.path().read_text())
        found["threads"]["Ada/t1"]["fixed_seeds"] = {"a": True, "b": -5, "c": "12", "d": 7, "e": -1, "f": 0}
        mc_plus.path().write_text(json.dumps(found))
        assert [mc_plus.fixed_seed(key, name) for name in "abcdef"] == [None, None, None, 7, -1, 0]
        found["threads"]["Ada/t1"]["fixed_seeds"] = ["d"]
        mc_plus.path().write_text(json.dumps(found))
        assert mc_plus.fixed_seed(key, "d") is None
        # A call fixing one over it writes the thread's fixed seeds again.
        mc_plus.fix_seed(key, "d", 4)
        assert mc_plus.fixed_seed(key, "d") == 4
        # A thread nothing was written for has none.
        assert mc_plus.fixed_seed(Key(character="Ada", thread_id="t5"), "d") is None
        mc_plus.fix_seed(Key(character="Ada", thread_id="t5"), "d", 3)
        assert mc_plus.fixed_seed(Key(character="Ada", thread_id="t5"), "d") == 3
