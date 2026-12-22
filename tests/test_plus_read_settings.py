"""What the model is told of a macro's settings and of a picture's (docs/28 §55).

The user, 2026-12-12: "I need the LLM to be able to read the current seed of the macro if
there's one set, or to read the current seed of a info of an image i attached applied via
attach . So I want the model to know what it can and cannot edit, and the ability to read
content from a particular image." And then, of what reaches the conversation: "I don't want
the model to store any of its settings or data in our cache if it's not requested to be
changed or read. So simply attaching an image that has info should not cause its info to
appear in our cache, only if I reference it"; "A prompt, text, raw, should be seen ... But
that's the only thing that gets seen by default."

So a macro's guide names the settings the model may change and the main ones it may not,
and says a value only for a message that asks about it, for that request alone; a message
that asks about a seed is told the seeds set now and the seeds its pictures were made with;
the picture or video an ``@object.info`` names is its prompt and how to call it, and a call
with no prompt makes another from that prompt; ``seed="@image.N"`` and ``seed="@video.N"``
read the seed that picture or video was made with on the server, never in the conversation;
and the line a reply keeps for a run says neither its size nor its seed, nor do replies
saved before, as every prompt reads them.

The real macro store, thread file and job runner; Forge is a stand-in, as
``test_plus_jobs`` has it.
"""

from __future__ import annotations

import json
import time

import pytest

import mc_llm_conversation_service as service
import mc_llm_media
import mc_plus
import mc_plus_attached as attached
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_objects as objects
import mc_plus_size
from mc_llm_conversation_store import Key
from prompt_master.chat.history import Message
from test_plus_jobs import SHEET, Forge, call, data, key, macro, made  # noqa: F401
from test_plus_seeds import drawn, run  # noqa: F401

FORGE = "a red cat\nNegative prompt: blurry\nSteps: 12, Sampler: Euler, CFG scale: 1, Seed: 31337"
WANGP = json.dumps({"type": "WanGP v9.2 by DeepBeepMeep - LTX 2.3 Distilled", "prompt": "a fox",
                    "seed": 271828, "num_inference_steps": 8})


def you(text, **fields):
    found = Message(role="user", versions=[text])
    for name, value in fields.items():
        setattr(found, name, value)
    return found


def reply(text):
    return Message(role="assistant", versions=[text])


def wangp_record(name="ltx.walk", settings=None, editable=("seed",), **fields):
    sheet = macros.wangp_sheet(settings if settings is not None else
                               {"num_inference_steps": 8, "video_length": 121, "seed": -1,
                                "flow_shift": 5})
    return macros.create(target="wangp", family="ltx23", kind="video", name=name,
                         settings={"snapshot": {}}, sheet=sheet, editable=list(editable), **fields)


def asked(text):
    return mc_plus.asked_in(text)


def planned(key, the_call, named=()):
    """The job :func:`mc_plus_jobs.create` plans for ``the_call``, as it keeps it."""
    (view,) = made(key, [the_call], named=named)
    return jobs._jobs[view["id"]]


# ------------------------------------------------- what it may and may not change --


class TestWhatItMayAndMayNotChange:
    def test_by_name_the_ticked_ones_then_the_main_locked_ones(self, key):
        record = macro("krea.cat", sheet=SHEET)
        lines = mc_plus.settings_lines(record, key)
        assert lines == [
            'You may change its size and seed, only when the user asks: put the change in the '
            'call, as <macro name="krea.cat" size="...">the prompt</macro>.',
            # Steps and the sampler are main ones, named; the model and Clip skip counted.
            "Locked: steps, sampler, and 2 more.",
            mc_plus.LOCKED_WORDS]
        # No value of any of them, unless a message asks.
        said = "\n".join(lines)
        for value in ("1024x768", "30", "Euler", "1234", "k.st", "by area"):
            assert value not in said
        # And all of it goes with the macro's guide.
        assert said in mc_plus.guide_block(record, key=key)

    def test_with_nothing_ticked_every_main_one_is_locked(self, key):
        record = macro("krea.cat", sheet=SHEET, editable=[])
        assert mc_plus.settings_lines(record, key) == [
            "Locked: size, steps, sampler, seed, and 2 more.", mc_plus.LOCKED_WORDS]

    def test_a_wangp_macros_by_wangps_words(self):
        assert mc_plus.settings_lines(wangp_record()) == [
            'You may change its seed, only when the user asks: put the change in the call, as '
            '<macro name="ltx.walk" seed="...">the prompt</macro>.',
            "Locked: num_inference_steps, video_length, and 1 more.",
            mc_plus.LOCKED_WORDS]

    def test_none_of_the_main_ones_locked_the_rest_are_counted(self):
        record = macro("krea.cat", sheet=SHEET, editable=["size", "steps", "sampler", "seed"])
        assert mc_plus.settings_lines(record)[-2:] == ["Every other setting it has is locked (2).",
                                                      mc_plus.LOCKED_WORDS]
        bare = macro("krea.dog", sheet=[row for row in SHEET if row["key"] in ("model", "clip_skip")],
                     editable=[])
        assert mc_plus.settings_lines(bare) == ["Every setting it has is locked (2).",
                                                mc_plus.LOCKED_WORDS]

    def test_with_everything_ticked_nothing_is_said_locked(self):
        sheet = [row for row in SHEET if row["key"] in ("size", "steps", "sampler", "seed")]
        record = macro("krea.cat", sheet=sheet, editable=["size", "steps", "sampler", "seed"])
        said = "\n".join(mc_plus.settings_lines(record))
        assert "Locked" not in said and "locked" not in said and mc_plus.LOCKED_WORDS not in said

    def test_a_size_ticked_that_the_model_cannot_set_is_in_neither_list(self):
        # A WanGP macro whose sizes WanGP has not said: ticked, so not locked; not offered,
        # so not the model's either.
        record = wangp_record(settings={"resolution": "832x480", "num_inference_steps": 8, "seed": -1},
                              editable=("size", "seed"))
        (may, locked, _words) = mc_plus.settings_lines(record)
        assert "size" not in may and "size" not in locked
        assert locked == "Locked: num_inference_steps."

    def test_its_reference_says_what_is_locked_and_the_system_prompt_names_none(self, key):
        # 2026-12-22: what a macro lets the model change is its reference's to say, never
        # the system prompt's, so ticking one reads nothing again.
        record = macro("krea.cat", sheet=SHEET)
        note = mc_plus.plus_note(key)
        assert "Locked" not in note and "steps" not in note
        assert mc_plus.LOCKED_WORDS in mc_plus.guide_block(record, key=key)
        # The size it is at now comes with a message that asks, not with a result line.
        assert ("from the size it is at now, which comes with a message that asks about a "
                "size.") in mc_plus.guide_block(record, key=key)
        assert "result line says" not in note
        macros.update(macros.get("krea.cat")["id"], {"editable": []})
        assert "You may change" not in mc_plus.guide_block(macros.get("krea.cat"), key=key)
        assert mc_plus.plus_note(key) == note


# ------------------------------------------------------------ what a message asks --


class TestWhatAMessageAsks:
    @pytest.mark.parametrize("text, found", [
        ("which seed is it using?", {"seed"}),
        ("SEEDS please", {"seed"}),
        ("make it wider", {"size"}),
        ("a smaller one, in portrait", {"size"}),
        ("at 1344x768 please", {"size"}),
        ("at 1344 \u00d7 768 please", {"size"}),
        ("in 16:9", {"size"}),
        ("what resolution is it?", {"size"}),
        ("how many steps?", {"steps"}),
        ("another sampler and scheduler", {"sampler", "schedule"}),
        ("lower the CFG", {"cfg"}),
        ("less guidance", {"cfg"}),
        ("less denoising", {"denoise"}),
        ("make the video longer", {"frames"}),
        ("how many frames?", {"frames"}),
        ("what is in the negative prompt?", {"negative"}),
        ("which LoRAs does it use?", {"loras"}),
        ("which checkpoint?", {"checkpoint"}),
        ("which VAE", {"checkpoint"}),
        ("what are its literals?", {"literals"}),
        ("steps and seed", {"steps", "seed"}),
    ])
    def test_the_settings_its_words_name(self, text, found):
        assert asked(text) == frozenset(found)

    @pytest.mark.parametrize("text", ["what are its settings?", "show me the info",
                                      "read me the infotext", "what parameters made it?",
                                      "its metadata"])
    def test_one_that_asks_about_them_all(self, text):
        found = asked(text)
        assert "all" in found and "seed" in found and "loras" in found and "literals" in found

    @pytest.mark.parametrize("text", [
        "make a cat", "a seedy bar at night", "reseed the lawn", "a steppe at dusk",
        "a framed print", "", None,
        # A name written with an @ asks nothing, whatever it holds.
        "@object.info.cat.png another one like this", "@object.info.attach.photo.png",
        "@image.3 again", "@krea.steps a cat", "@object.info.seeds.png make one"])
    def test_one_that_asks_nothing(self, text):
        assert asked(text) == frozenset()


# -------------------------------------------------- the values a message asks for --


class TestTheValuesAskedFor:
    def test_each_as_it_runs_now_for_that_request(self, key):
        record = macro("krea.cat", sheet=SHEET, editable=["size", "sampler", "seed"])
        mc_plus.fix_seed(key, record["id"], 1234)
        lines = mc_plus.settings_lines(record, key, asked("which seed, how many steps, which sampler?"))
        # A choice it may change says what it may be; one locked does not.
        assert ('As the user asked, as they are now: steps=30; sampler="Euler" (one of: Euler, '
                'DPM++ 2M); seed=1234 (fixed in this conversation).') in lines
        locked = macro("krea.dog", sheet=SHEET, editable=[])
        assert ('As the user asked, as they are now: sampler="Euler".'
                in mc_plus.settings_lines(locked, key, asked("which sampler")))

    def test_a_size_with_the_sizes_it_may_choose(self, key):
        record = macro("krea.cat", sheet=SHEET)
        lines = mc_plus.settings_lines(record, key, asked("make it wider"))
        assert 'As the user asked, as they are now: size="1024x768".' in lines
        assert lines[-1] == "Its sizes, by area: " + mc_plus_size.model_line(record) + "."
        # A locked size: its value, and no sizes to choose from.
        locked = macro("krea.dog", sheet=SHEET, editable=[])
        lines = mc_plus.settings_lines(locked, key, asked("make it wider"))
        assert 'As the user asked, as they are now: size="1024x768".' in lines
        assert not any("by area" in line for line in lines)

    def test_a_size_says_the_one_its_newest_run_here_was_made_at(self, key, monkeypatch, drawn):
        # What "bigger" or "wider" goes from, where a call changed it, or a size asked for
        # was moved to one it takes.
        Forge(monkeypatch)
        record = macro("krea.cat", sheet=SHEET, size={"width": 1024, "height": 768, "mode": "fixed"})
        assert mc_plus.setting_value(record, SHEET[0], key) == '"1024x768"'
        made(key, [call("krea.cat", settings={"size": "1344x768"})], named=["krea.cat"])
        run()
        assert mc_plus.setting_value(record, SHEET[0], key) == (
            '"1024x768" (its newest run here was made at 1344x768)')
        # Made at its own size: said once.
        made(key, [call("krea.cat")], named=["krea.cat"])
        run()
        assert jobs.last_run(key, record["id"])["size"] == {"width": 1024, "height": 768}
        assert mc_plus.setting_value(record, SHEET[0], key) == '"1024x768"'
        # Another thread's runs are not this one's, and without a thread none is read.
        other = Key(character="Ada", thread_id="t2")
        made(other, [call("krea.cat", settings={"size": "1344x768"})], named=["krea.cat"])
        run()
        assert mc_plus.setting_value(record, SHEET[0], key) == '"1024x768"'
        assert mc_plus.setting_value(record, SHEET[0]) == '"1024x768"'

    def test_them_all_says_the_main_ones_and_its_model_and_counts_the_rest(self, key):
        record = macro("krea.cat", sheet=SHEET, editable=["size", "seed"])
        lines = mc_plus.settings_lines(record, key, asked("what are its settings?"))
        assert ('As the user asked, as they are now: size="1024x768"; steps=30; sampler="Euler"; '
                'seed=a new one each run; model="k.st"; and 1 more.') in lines

    def test_vae_and_text_encoders_by_their_files_names(self):
        row = {"key": "vae_te", "value": "C:\\models\\VAE\\flux_vae.safetensors, /m/te/qwen.safetensors",
               "type": "fixed"}
        assert mc_plus.setting_value({"target": "txt2img"}, row) == (
            '"flux_vae.safetensors, qwen.safetensors"')

    def test_an_objects_macro_says_the_seed_its_picture_was_made_with(self, key):
        # 2026-12-12: "read the current seed of a info of an image i attached" -- asked.
        sheet = [dict(row, value=42) if row["key"] == "seed" else row for row in SHEET]
        record = macros.temporary(target="txt2img", family="krea2", kind="image",
                                  name="object.info.cat.png", settings={"x": 1}, sheet=sheet)
        row = next(row for row in record["sheet"] if row["key"] == "seed")
        assert mc_plus.setting_value(record, row, key) == "a new one each run (its picture was made with 42)"
        # A seed it was made with that says none, a fixed one, and a saved macro's own.
        assert mc_plus.setting_value(record, dict(row, value=-1), key) == "a new one each run"
        mc_plus.fix_seed(key, record["id"], 5)
        assert mc_plus.setting_value(record, row, key) == "5 (fixed in this conversation)"
        saved = macro("krea.cat", sheet=sheet, editable=[])
        assert mc_plus.setting_value(saved, row, key) == "a new one each run"

    def test_its_loras_with_those_the_thread_added_and_its_literals(self, key, monkeypatch):
        import mc_plus_loras

        record = macro("krea.cat", sheet=SHEET, loras=[{"name": "Fur", "weight": 0.7}],
                       literals={"positive": "masterpiece", "negative": "__mood__"})
        monkeypatch.setattr(mc_plus_loras, "layer", lambda found_key, history, networks=None: {
            record["id"]: [{"name": "Grain", "file": "Grain", "weight": 0.4}]})
        lines = mc_plus.data_lines(record, key, asked("which loras and literals?"), history=[])
        assert lines == ["Its LoRAs: Fur at 0.7; Grain at 0.4.",
                         "Its literals: in front of the prompt you write, masterpiece; after it, "
                         "__mood__."]
        # Asked about them all: both -- and, since 2026-12-13, the prompt it was made with,
        # a look at the macro as a whole (docs/28 §64; this one was made with none).
        assert mc_plus.data_lines(record, asked=asked("show me all its settings")) == [
            "Its LoRAs: Fur at 0.7.",
            "Its literals: in front of the prompt you write, masterpiece; after it, __mood__.",
            "It was made with no prompt."]
        # Without the thread, its own; and nothing for a message that asks for neither.
        assert mc_plus.data_lines(record, asked=asked("loras")) == ["Its LoRAs: Fur at 0.7."]
        assert mc_plus.data_lines(record, key, asked("which seed"), history=[]) == []
        bare = macro("krea.dog", sheet=SHEET)
        assert mc_plus.data_lines(bare, asked=asked("loras? literals?")) == [
            "Its LoRAs: none.", "Its literals: in front of the prompt you write, nothing; after "
            "it, nothing."]
        # A WanGP macro's LoRAs by WanGP's word for each, its schedule whole.
        walk = wangp_record(loras=[{"name": "Snow", "weight": 1.0, "multiplier": "1;0.5"}])
        assert mc_plus.data_lines(walk, asked=asked("loras")) == ["Its LoRAs: Snow at 1;0.5."]


# ------------------------------------------------------------ through decide --


class TestAMessageThatAsks:
    @pytest.fixture
    def cat(self, key):
        record = macro("krea.cat", sheet=SHEET, guide="Describe the cat.")
        mc_plus.fix_seed(key, record["id"], 1234)
        return record

    @pytest.mark.parametrize("text", ["which seed is it using?", "SEEDS please", "seed: keep it"])
    def test_about_a_seed_is_told_the_seeds_now(self, key, cat, text):
        found = mc_plus.decide(key, [you(text)], "fresh")
        assert found["guides"] == mc_plus.seeds_line(key)
        assert "@krea.cat 1234, fixed in this conversation" in found["guides"]

    @pytest.mark.parametrize("text", ["make a cat", "a seedy bar at night", "reseed the lawn",
                                      "make it wider"])
    def test_about_no_seed_naming_no_macro_is_told_nothing_more(self, key, cat, text):
        assert mc_plus.decide(key, [you(text)], "fresh")["guides"] == ""

    def test_naming_a_macro_its_guide_names_its_settings_and_says_no_value(self, key, cat):
        guides = mc_plus.decide(key, [you("@krea.cat a cat")], "fresh")["guides"]
        assert guides.startswith("[How to prompt @krea.cat") and "Describe the cat." in guides
        assert "You may change its size and seed" in guides and "Locked: steps, sampler" in guides
        for value in ("1234", "1024x768", "30", "Euler", "As the user asked", "[Seeds now"):
            assert value not in guides

    def test_naming_one_and_asking_its_seed_says_its_and_the_line_the_others(self, key, cat):
        dog = macro("krea.dog", sheet=SHEET)
        macros.update(dog["id"], {"saved": {"seed": 77}})
        guides = mc_plus.decide(key, [you("@krea.cat a cat, same seed")], "fresh")["guides"]
        block, line = guides.rsplit("\n\n", 1)
        assert "seed=1234 (fixed in this conversation)" in block and "steps=30" not in block
        assert line == ("[Seeds now: @krea.dog 77, the macro's own. Every other macro draws a new "
                        "seed each run.]")

    def test_naming_one_and_asking_for_a_size(self, key, cat):
        guides = mc_plus.decide(key, [you("@krea.cat a wider one")], "fresh")["guides"]
        assert 'As the user asked, as they are now: size="1024x768".' in guides
        assert "Its sizes, by area: " in guides
        assert "1234" not in guides and "[Seeds now" not in guides

    def test_a_fixed_prompt_answered_without_the_model_is_told_nothing(self, key, cat):
        macros.create(target="txt2img", family="krea2", kind="image", name="krea.set",
                      settings={"tab": "txt2img"}, sheet=SHEET,
                      prompt={"mode": macros.FIXED, "text": "a cat"})
        found = mc_plus.decide(key, [you("@krea.set the same seed")], "fresh")
        assert found["canned"] and found["guides"] == ""


# --------------------------------------------------------------- the seeds now --


class TestTheSeedsNow:
    def test_nothing_set_says_every_run_draws_a_new_one(self, key):
        macro("krea.cat", sheet=SHEET)
        assert mc_plus.seeds_line(key) == ("[Seeds now: no macro runs at a fixed seed in this "
                                           "conversation; every run draws a new one.]")

    def test_each_macro_whose_runs_use_one_by_name(self, key):
        cat = macro("krea.cat", sheet=SHEET)
        mc_plus.fix_seed(key, cat["id"], 1234)
        dog = macro("krea.dog", sheet=SHEET)
        macros.update(dog["id"], {"saved": {"seed": 77}})
        owl = macro("krea.owl", sheet=SHEET, editable=[])
        macros.update(owl["id"], {"saved": {"seed": 55}})
        # A new one each run here, over the macro's own: not listed.
        fox = macro("krea.fox", sheet=SHEET)
        macros.update(fox["id"], {"saved": {"seed": 66}})
        mc_plus.fix_seed(key, fox["id"], -1)
        # Fixed while Seed was ticked, unticked since: its runs draw a new one.
        bee = macro("krea.bee", sheet=SHEET, editable=[])
        mc_plus.fix_seed(key, bee["id"], 999)
        assert mc_plus.seeds_line(key) == (
            "[Seeds now: @krea.cat 1234, fixed in this conversation; @krea.dog 77, the "
            "macro's own; @krea.owl 55, the macro's own, locked. Every other macro draws a new "
            "seed each run.]")
        # Another thread's are its own.
        other = Key(character="Ada", thread_id="t2")
        mc_plus.set_state(other, on=True)
        assert "@krea.cat" not in mc_plus.seeds_line(other)

    def test_a_wangp_macros_own_and_an_objects_macro_fixed_here(self, key):
        wangp_record(settings={"num_inference_steps": 8, "seed": 42})
        record = objects.keep_macro(key, macros.temporary(
            target="txt2img", family="krea2", kind="image", name="object.info.cat.png",
            settings={"x": 1}, sheet=SHEET))
        mc_plus.fix_seed(key, record["id"], 5)
        said = mc_plus.seeds_line(key)
        assert "@ltx.walk 42, the macro's own" in said
        assert "@object.info.cat.png 5, fixed in this conversation" in said

    def test_the_macros_whose_guides_go_with_the_message_are_left_out(self, key):
        cat = macro("krea.cat", sheet=SHEET)
        mc_plus.fix_seed(key, cat["id"], 1234)
        assert "krea.cat" not in mc_plus.seeds_line(key, skip={"krea.cat"})


def finished(key, macro_name, outputs, at, size=None):
    """A job of ``key``'s thread that ended at ``at`` having made ``outputs`` at ``size``."""
    jobs._load()
    job_id = jobs.new_id()
    with jobs._lock:
        jobs._jobs[job_id] = {
            "id": job_id, "macro": macro_name, "state": jobs.DONE, "prompt": "a cat",
            "character": key.character, "thread_id": key.thread_id, "created": at - 10,
            "finished": at, "outputs": outputs, "size": size}
    return job_id


WIDE = {"width": 1344, "height": 768, "shape": "16:9", "asked": "", "note": ""}


class TestTheSeedsTheyWereMadeWith:
    def test_with_none_named_the_newest_a_macro_made_here(self, key):
        macro("krea.cat", sheet=SHEET)
        assert mc_plus.seeds_line(key).count("\n") == 0
        finished(key, "krea.dog", [{"kind": "image", "number": 1, "seed": 9}], time.time() - 100)
        finished(key, "krea.cat", [{"kind": "image", "number": 2, "seed": 11}], time.time())
        assert mc_plus.seeds_line(key).splitlines()[1] == (
            "[The newest, @image.2 by @krea.cat, was made with seed 11.]")
        # A batch's in a row; and a run that says no seed.
        finished(key, "krea.cat", [{"kind": "image", "number": 3, "seed": 20},
                                   {"kind": "image", "number": 4, "seed": 21}], time.time() + 5)
        assert mc_plus.seeds_line(key).splitlines()[1] == (
            "[The newest, @image.3, @image.4 by @krea.cat, was made with seeds 20 to 21.]")
        finished(key, "ltx.walk", [{"kind": "video", "number": 1}], time.time() + 9)
        assert mc_plus.seeds_line(key).splitlines()[1] == (
            "[The newest, @video.1 by @ltx.walk, says no seed.]")
        # Another thread's newest is its own.
        assert jobs.newest_made(Key(character="Ada", thread_id="t2")) is None

    def test_newest_made_by_when_it_ended(self, key):
        finished(key, "krea.cat", [{"kind": "image", "number": 2, "seed": 11}], time.time())
        finished(key, "krea.dog", [{"kind": "image", "number": 1, "seed": -1}], time.time() - 100)
        assert jobs.newest_made(key) == {"macro": "krea.cat", "size": None,
                                         "outputs": [{"kind": "image", "number": 2, "seed": 11}]}
        # Nothing made, nothing newest; a seed of -1 is none.
        assert jobs.newest_made(Key(character="Ada", thread_id="t9")) is None
        finished(key, "krea.dog", [{"kind": "image", "number": 3, "seed": -1}], time.time() + 1)
        assert jobs.newest_made(key)["outputs"] == [{"kind": "image", "number": 3, "seed": None}]

    def test_those_the_message_names_or_carries(self, key):
        job_id = finished(key, "krea.cat", [{"kind": "image", "number": 1, "seed": 10},
                                            {"kind": "image", "number": 2, "seed": 11}], time.time())
        record = f"{jobs.OUTPUT_PREFIX}{job_id}:2"
        number = mc_plus.number_pictures(key, [record])[record]
        line = mc_plus.seeds_line(key, media=[("image", number), ("image", 99)]).splitlines()[1]
        assert line == f"[Seeds they were made with: @image.{number} 11; @image.99 says none.]"

    def test_which_a_message_names_or_carries(self, key, monkeypatch):
        monkeypatch.setattr(mc_llm_media, "number_of", lambda found_key, record, video: {
            "you.png": 4, "sheet.png": 2, "obj.png": 6, "notes.png": 9}.get(record, 0))
        monkeypatch.setattr(mc_llm_media, "record_is_video", lambda record: record == "sheet.png")
        message = you("compare @image.3 with @video.1 and @image.3",
                      image_path="you.png", more_images=[{"path": "sheet.png"}],
                      objects=[{"kind": "image", "record": "obj.png"},
                               {"kind": "text", "record": "notes.png"},
                               {"kind": "image", "record": "gone.png"}])
        assert mc_plus.media_asked(key, message) == [
            ("image", 3), ("video", 1), ("image", 4), ("video", 2), ("image", 6)]
        assert mc_plus.media_asked(key, you("which seed?")) == []

    def test_a_clip_it_carries_is_a_video(self, key, monkeypatch):
        import mc_llm_video

        monkeypatch.setattr(mc_llm_video, "meta_of", lambda record: {"frames": 2}
                            if record == "clip.png" else None)
        monkeypatch.setattr(mc_llm_media, "number_of", lambda found_key, record, video: {
            ("clip.png", True): 3, ("you.png", False): 5}.get((record, video), 0))
        assert mc_llm_media.record_is_video("clip.png") is True
        assert mc_llm_media.record_is_video("you.png") is False
        assert mc_llm_media.record_is_video("") is False
        message = you("which seed?", image_path="you.png", more_images=[{"path": "clip.png"}])
        assert mc_llm_media.records_in(message) == ["you.png", "clip.png"]
        assert mc_plus.media_asked(key, message) == [("image", 5), ("video", 3)]

    def test_a_message_naming_a_picture_and_asking_its_seed_is_told_it(self, key):
        job_id = finished(key, "krea.cat", [{"kind": "image", "number": 1, "seed": 4242}],
                          time.time())
        record = f"{jobs.OUTPUT_PREFIX}{job_id}:1"
        number = mc_plus.number_pictures(key, [record])[record]
        found = mc_plus.decide(key, [you(f"which seed made @image.{number}?")], "fresh")
        assert found["guides"].endswith(f"[Seeds they were made with: @image.{number} 4242.]")
        # Named without a word of a seed: nothing of it.
        assert mc_plus.decide(key, [you(f"@image.{number} is lovely")], "fresh")["guides"] == ""


class TestTheSizesTheyWereMadeAt:
    """A message that asks about a size is told the size it starts from, for that request
    alone, now that the line after a call says none: "bigger" needs a size to be bigger
    than."""

    def test_with_none_named_the_newest_a_macro_made_here(self, key):
        assert mc_plus.sizes_line(key) == ""
        finished(key, "krea.dog", [{"kind": "image", "number": 1, "seed": 9}], time.time() - 100,
                 size=dict(WIDE, width=1024, height=1024, shape="1:1"))
        finished(key, "krea.cat", [{"kind": "image", "number": 2, "seed": 11}], time.time(),
                 size=WIDE)
        assert mc_plus.sizes_line(key) == (
            "[The newest, @image.2 by @krea.cat, was made at 1344x768 (16:9).]")
        assert jobs.newest_made(key)["size"] == {"width": 1344, "height": 768, "shape": "16:9"}
        # Only where it is asked for: a macro the message names says its own in its guide.
        assert mc_plus.sizes_line(key, newest=False) == ""
        # A run whose size could not be read says nothing; a shape not known, the size alone.
        finished(key, "krea.owl", [{"kind": "image", "number": 3}], time.time() + 5)
        assert mc_plus.sizes_line(key) == ""
        finished(key, "krea.owl", [{"kind": "image", "number": 4}], time.time() + 9,
                 size={"width": 1000, "height": 777})
        assert mc_plus.sizes_line(key) == "[The newest, @image.4 by @krea.owl, was made at 1000x777.]"
        for broken in ({"width": 0, "height": 768}, {"width": "wide", "height": 9}, "1344x768"):
            finished(key, "krea.owl", [{"kind": "image", "number": 5}], time.time() + 20,
                     size=broken)
            assert jobs.newest_made(key)["size"] is None
            time.sleep(0.01)

    def test_those_the_message_names_or_carries(self, key):
        job_id = finished(key, "krea.cat", [{"kind": "image", "number": 1, "seed": 10},
                                            {"kind": "image", "number": 2, "seed": 11}],
                          time.time(), size=WIDE)
        record = f"{jobs.OUTPUT_PREFIX}{job_id}:2"
        number = mc_plus.number_pictures(key, [record])[record]
        assert mc_plus.sizes_line(key, media=[("image", number), ("image", 99)]) == (
            f"[Sizes they were made at: @image.{number} 1344x768 (16:9); @image.99 says none.]")
        assert jobs.media_size(key, "image", number) == {"width": 1344, "height": 768,
                                                         "shape": "16:9"}
        # A job no longer kept says none.
        with jobs._lock:
            jobs._jobs.pop(job_id)
        assert jobs.media_size(key, "image", number) is None

    def test_a_message_that_asks_about_a_size_and_names_no_macro_is_told_it(self, key):
        macro("krea.cat", sheet=SHEET)
        finished(key, "krea.cat", [{"kind": "image", "number": 2, "seed": 11}], time.time(),
                 size=WIDE)
        newest = "[The newest, @image.2 by @krea.cat, was made at 1344x768 (16:9).]"
        for text in ("make it bigger", "the same, but 16:9", "what size was that?"):
            assert mc_plus.decide(key, [you(text)], "fresh")["guides"] == newest
        both = mc_plus.decide(key, [you("which seed and size was it?")], "fresh")["guides"]
        assert both == mc_plus.seeds_line(key) + "\n" + newest
        # Nothing made yet, or a message about neither: nothing more.
        assert mc_plus.decide(key, [you("make a cat")], "fresh")["guides"] == ""
        assert mc_plus.decide(Key(character="Ada", thread_id="t9"), [you("bigger")],
                              "fresh")["guides"] == ""

    def test_naming_a_macro_and_a_picture_its_guide_and_the_pictures_size(self, key):
        macro("krea.cat", sheet=SHEET)
        job_id = finished(key, "krea.cat", [{"kind": "image", "number": 1}], time.time(),
                          size=WIDE)
        record = f"{jobs.OUTPUT_PREFIX}{job_id}:1"
        number = mc_plus.number_pictures(key, [record])[record]
        guides = mc_plus.decide(key, [you(f"@krea.cat like @image.{number}, but wider")],
                                "fresh")["guides"]
        block, line = guides.rsplit("\n\n", 1)
        assert block.startswith("[How to prompt @krea.cat") and 'size="1024x768"' in block
        assert line == f"[Sizes they were made at: @image.{number} 1344x768 (16:9).]"
        # Naming the macro alone: its guide says its size, no line after it.
        alone = mc_plus.decide(key, [you("@krea.cat wider")], "fresh")["guides"]
        assert "[Sizes they were made at" not in alone and "[The newest" not in alone
        assert alone.startswith("[How to prompt @krea.cat") and not alone.endswith("\n")


# ---------------------------------------- what a reply keeps for a run, and kept --


class TestTheLineAReplyKeeps:
    def test_says_what_was_made_and_by_which_macro_alone(self):
        job = {"state": "done", "macro": "krea.cat", "seed": 77, "seed_fixed": True,
               "size": {"width": 1344, "height": 768, "shape": "16:9", "asked": "1000x777"},
               "outputs": [{"kind": "image", "number": 2, "seed": 77}],
               "changes": {"steps": 40, "size": "1344x768", "seed": "@image.1"}}
        assert mc_plus.result_line(job) == "[@image.2 made by @krea.cat with steps=40]"
        job["changes"] = {}
        assert mc_plus.result_line(job) == "[@image.2 made by @krea.cat]"

    @pytest.mark.parametrize("said, read", [
        ("[@image.2 made by @krea.cat at 1344x768 (16:9), seed 2210483]",
         "[@image.2 made by @krea.cat]"),
        ("[@image.2 made by @krea.cat at 1344x768 (16:9, not the 1000x777 asked), seed 77 (fixed) "
         "with steps=40]", "[@image.2 made by @krea.cat with steps=40]"),
        ("[@image.3, @image.4 made by @krea.cat at 1024x1024, seeds 20 to 21]",
         "[@image.3, @image.4 made by @krea.cat]"),
        ("[@video.1 made by @ltx.walk at 832x480, seed 9]", "[@video.1 made by @ltx.walk]"),
        ("[@image.2 made by @krea.cat, seed 11]", "[@image.2 made by @krea.cat]"),
        # A line of the reply's own words keeps them; only a run's line is read so.
        ("[@image.2 made by @krea.cat at 64x48, seed 9] A cat at 1344x768, seed 12.",
         "[@image.2 made by @krea.cat] A cat at 1344x768, seed 12."),
        # What is not a run's size or seed stays.
        ("[@krea.cat did not run: at 5x5 it is too small, seed 3 is gone]",
         "[@krea.cat did not run: at 5x5 it is too small, seed 3 is gone]"),
        ("A cat at 1344x768, seed 12, in words of the reply.",
         "A cat at 1344x768, seed 12, in words of the reply."),
    ])
    def test_one_saved_before_is_read_without_its_size_and_seed(self, key, said, read):
        mc_plus.set_state(key, on=True)
        text = f'<macro name="krea.cat">a cat</macro>\n{said}\nThere it is.'
        history = [you("a cat"), reply(text)]
        shown = mc_plus.without_specs(key, history)
        assert shown[1].text == f'<macro name="krea.cat">a cat</macro>\n{read}\nThere it is.'
        # The thread's own message is never changed: what is read is a copy.
        assert history[1].text == text and shown[0] is history[0]

    def test_only_in_a_conversation_plus_thread_and_only_replies(self):
        thread = Key(character="Ada", thread_id="t7")
        said = "[@image.2 made by @krea.cat at 1344x768, seed 2210483]"
        history = [you(said), reply(said)]
        assert mc_plus.without_specs(thread, history)[1].text == said
        mc_plus.set_state(thread, on=True)
        shown = mc_plus.without_specs(thread, history)
        assert shown[0].text == said and shown[1].text == "[@image.2 made by @krea.cat]"
        assert mc_plus.without_specs(thread, []) == []
        # Only the lines that say what was made: another kept line is read as it was.
        both = said + "\n[@krea.dog did not run: WanGP had no room at 1344x768]"
        assert mc_plus.without_specs(thread, [reply(both)])[0].text == (
            "[@image.2 made by @krea.cat]\n[@krea.dog did not run: WanGP had no room at 1344x768]")

    def test_every_prompt_reads_them_so(self, key):
        import mc_llm_conversation_ops as ops

        mc_plus.set_state(key, on=True)
        history = [you("a cat"), reply("[@image.2 made by @krea.cat at 64x48, seed 31337]"),
                   you("another")]
        sent = ops._as_sent(key, history)
        assert [message.text for message in sent][1] == "[@image.2 made by @krea.cat]"


# ------------------------------------------------- the seed a picture was made with --


class TestTheSeedAPictureWasMadeWith:
    @pytest.mark.parametrize("text, seed", [
        ("a cat\nSteps: 8, Seed: 1234, Size: 64x48", 1234),
        # Forge writes Variation seed after Seed; the prompt may hold the word too.
        ("a cat\nSteps: 8, Seed: 9, Size: 64x48, Variation seed: 5, Variation seed strength: 0.3", 9),
        ("Seed: 3 on a sign\nSteps: 8, Seed: 9, Size: 64x48", 9),
        ("Seed: 3", 3),
        ("a cat\nSteps: 8, Seed: -1", None),
        ("a cat\nSteps: 8", None),
        ("", None),
    ])
    def test_a_forge_infotexts_own(self, text, seed):
        assert jobs.seed_in(text) == seed

    def test_an_objects_macro_draws_a_new_one_each_run_a_videos_too(self):
        # A WanGP video's snapshot says the seed it was made with: its macro's runs do not
        # use it (2026-12-11: "My goal is not to recreate the exact image or video").
        record = macros.temporary(target="wangp", family="ltx23", kind="video",
                                  name="object.info.walk.mp4", settings={"snapshot": {}},
                                  sheet=macros.wangp_sheet({"seed": 42, "num_inference_steps": 8}))
        assert macros.seed_of(record) is None
        assert macros.seed_of(dict(record, saved={"seed": 7})) == 7
        # A saved WanGP macro keeps its snapshot's, as before.
        assert macros.seed_of(dict(record, temporary=False)) == 42

    def test_the_note_says_what_the_model_is_told_and_how_to_make_another(self):
        assert ("You are told its prompt; it keeps every other setting itself, and you are told "
                "one only when the user asks about it.") in objects.NOTE
        assert ('Called with no prompt, <macro name="object.info.FILE"/>, it makes another from '
                "its own prompt.") in objects.NOTE
        assert ('It makes something like the original: each run draws a new seed unless a call '
                'fixes one, and seed="@image.N" fixes the seed that picture was made with.') in objects.NOTE
        assert "never the same" not in objects.NOTE and "comes with it" not in objects.NOTE


# ------------------------------------------------ seed="@image.N" of a picture of yours --


def thread_with(**fields):
    """A thread of Ada's whose one message of the user's carries ``fields``; its key."""
    from prompt_master.chat.history import USER

    chats = service.chats()
    found = chats.new("Ada")
    found.append(USER, "here")
    for name, value in fields.items():
        setattr(found.messages[-1], name, value)
    chats.save(found)
    thread = Key(character="Ada", thread_id=found.identifier)
    mc_plus.set_state(thread, on=True)
    return thread


class TestAPictureOfYours:
    def test_the_settings_it_carried_say_its_seed(self):
        forge = thread_with(image_path="you.png", infos=[
            {"record": "you.png", "name": "photo.png", "kind": "image", "settings": "forge",
             "file": attached.keep("forge", FORGE)}])
        assert mc_plus.number_pictures(forge, ["you.png"])["you.png"] == 1
        assert jobs.picture_seed(forge, 1) == 31337
        assert jobs.media_seed(forge, "image", 1) == 31337
        wangp = thread_with(image_path="fox.png", infos=[
            {"record": "fox.png", "name": "fox.png", "kind": "image", "settings": "wangp",
             "file": attached.keep("wangp", WANGP)}])
        mc_plus.number_pictures(wangp, ["fox.png"])
        assert jobs.picture_seed(wangp, 1) == 271828

    def test_an_object_of_the_folder_says_it_by_its_macro(self):
        thread = thread_with(image_path="obj.png", objects=[
            {"kind": "image", "name": "cat.png", "written": "@object.info.cat.png", "info": True,
             "record": "obj.png", "macro": "object.info.cat.png"}])
        sheet = [dict(row, value=4242) if row["key"] == "seed" else row for row in SHEET]
        objects.keep_macro(thread, macros.temporary(
            target="txt2img", family="krea2", kind="image", name="object.info.cat.png",
            settings={"x": 1}, sheet=sheet))
        mc_plus.number_pictures(thread, ["obj.png"])
        assert jobs.picture_seed(thread, 1) == 4242
        # Its macro drawing a new one each run says no seed.
        other = thread_with(image_path="obj.png", objects=[
            {"kind": "image", "name": "cat.png", "written": "@object.info.cat.png", "info": True,
             "record": "obj.png", "macro": "object.info.cat.png"}])
        objects.keep_macro(other, macros.temporary(
            target="txt2img", family="krea2", kind="image", name="object.info.cat.png",
            settings={"x": 1},
            sheet=[dict(row, value=-1) if row["key"] == "seed" else row for row in SHEET]))
        mc_plus.number_pictures(other, ["obj.png"])
        assert jobs.picture_seed(other, 1) is None

    def test_one_that_carried_none_says_none(self):
        thread = thread_with(image_path="plain.png")
        mc_plus.number_pictures(thread, ["plain.png"])
        assert jobs.picture_seed(thread, 1) is None
        # A kept file gone, or settings that say no seed: none either.
        bare = thread_with(image_path="bare.png", infos=[
            {"record": "bare.png", "name": "bare.png", "kind": "image", "settings": "forge",
             "file": attached.keep("forge", "a cat\nSteps: 8, Sampler: Euler")}])
        mc_plus.number_pictures(bare, ["bare.png"])
        assert jobs.picture_seed(bare, 1) is None
        assert attached.seed_of_kept("forge", "0" * 32 + ".txt") is None
        assert attached.seed_of_kept("wangp", attached.keep("forge", FORGE)) is None
        new_each_run = json.dumps(dict(json.loads(WANGP), seed=-1))
        assert attached.seed_of_kept("wangp", attached.keep("wangp", new_each_run)) is None

    def test_the_settings_it_carried_say_its_size(self):
        forge = thread_with(image_path="you.png", infos=[
            {"record": "you.png", "name": "photo.png", "kind": "image", "settings": "forge",
             "file": attached.keep("forge", FORGE + ", Size: 1024x1536, Model: krea")}])
        mc_plus.number_pictures(forge, ["you.png"])
        assert jobs.media_size(forge, "image", 1) == {"width": 1024, "height": 1536,
                                                      "shape": "2:3"}
        assert mc_plus.sizes_line(forge, media=[("image", 1)]) == (
            "[Sizes they were made at: @image.1 1024x1536 (2:3).]")
        wangp = thread_with(image_path="fox.png", infos=[
            {"record": "fox.png", "name": "fox.png", "kind": "image", "settings": "wangp",
             "file": attached.keep("wangp", json.dumps(dict(json.loads(WANGP),
                                                            resolution="832x480")))}])
        mc_plus.number_pictures(wangp, ["fox.png"])
        assert jobs.media_size(wangp, "image", 1) == {"width": 832, "height": 480, "shape": "7:4"}
        # Settings that say no size, or a file gone, say none; never the kept copy's own.
        bare = thread_with(image_path="bare.png", infos=[
            {"record": "bare.png", "name": "bare.png", "kind": "image", "settings": "forge",
             "file": attached.keep("forge", FORGE)}])
        mc_plus.number_pictures(bare, ["bare.png"])
        assert jobs.media_size(bare, "image", 1) is None
        assert attached.size_of_kept("forge", "0" * 32 + ".txt") is None
        assert attached.size_of_kept("wangp", attached.keep("wangp", WANGP)) is None
        assert attached.size_of_kept("wangp", attached.keep("forge", FORGE + ", Size: 9x9")) is None
        assert jobs.size_in("Steps: 8, Size: 640 x 480, Seed: 1") == (640, 480)
        assert jobs.size_in("Steps: 8, Hires size: 2x") is None
        assert jobs.size_in("Steps: 8, MaxSize: 64x64") is None

    def test_an_object_of_the_folder_says_its_size_by_its_macro(self):
        def thread_of(**fields):
            thread = thread_with(image_path="obj.png", objects=[
                {"kind": "image", "name": "cat.png", "written": "@object.info.cat.png",
                 "info": True, "record": "obj.png", "macro": "object.info.cat.png"}])
            objects.keep_macro(thread, macros.temporary(
                target="txt2img", family="krea2", kind="image", name="object.info.cat.png",
                settings={"x": 1}, **fields))
            mc_plus.number_pictures(thread, ["obj.png"])
            return thread

        sized = thread_of(sheet=SHEET, size={"width": 896, "height": 1152, "mode": "fixed"})
        assert jobs.media_size(sized, "image", 1) == {"width": 896, "height": 1152,
                                                      "shape": "7:9"}
        by_sheet = thread_of(sheet=[dict(row, value="1216x832") if row["key"] == "size" else row
                                    for row in SHEET])
        assert jobs.media_size(by_sheet, "image", 1)["width"] == 1216
        none = thread_of(sheet=[row for row in SHEET if row["key"] != "size"])
        assert jobs.media_size(none, "image", 1) is None

    def test_another_pictures_settings_are_not_its(self):
        from prompt_master.chat.history import USER

        chats = service.chats()
        found = chats.new("Ada")
        found.append(USER, "here")
        found.messages[-1].image_path = "you.png"
        found.messages[-1].infos = [
            {"record": "you.png", "name": "photo.png", "kind": "image", "settings": "forge",
             "file": attached.keep("forge", FORGE)}]
        found.append(USER, "and this")
        found.messages[-1].image_path = "plain.png"
        chats.save(found)
        thread = Key(character="Ada", thread_id=found.identifier)
        mc_plus.set_state(thread, on=True)
        numbers = mc_plus.number_pictures(thread, ["you.png", "plain.png"])
        assert jobs.picture_seed(thread, numbers["plain.png"]) is None
        assert jobs.picture_seed(thread, numbers["you.png"]) == 31337

    def test_a_call_fixes_it(self, monkeypatch, drawn):
        Forge(monkeypatch)
        thread = thread_with(image_path="you.png", infos=[
            {"record": "you.png", "name": "photo.png", "kind": "image", "settings": "forge",
             "file": attached.keep("forge", FORGE)}])
        mc_plus.number_pictures(thread, ["you.png"])
        macro("krea.cat", sheet=SHEET)
        made(thread, [call("krea.cat", settings={"seed": "@image.1"})], named=["krea.cat"])
        made(thread, [call("krea.cat")], named=["krea.cat"])
        first, later = run(), run()
        assert (first["seed"], first["seed_fixed"], first["note"]) == (31337, True, "")
        assert (later["seed"], later["seed_fixed"]) == (31337, True)


class TestAVideosSeed:
    def test_seed_at_video_n_is_the_seed_a_macros_video_was_made_with(self, key, monkeypatch,
                                                                       drawn):
        Forge(monkeypatch)
        job_id = finished(key, "ltx.walk", [{"kind": "video", "number": 1, "seed": 271828}],
                          time.time())
        record = f"{jobs.OUTPUT_PREFIX}{job_id}:1"
        assert mc_plus.number_videos(key, [record])[record] == 1
        assert jobs.media_seed(key, "video", 1) == 271828
        # The picture numbered 1 is another thing, which says none.
        assert jobs.media_seed(key, "image", 1) is None
        macro("krea.cat", sheet=SHEET)
        made(key, [call("krea.cat", settings={"seed": "@video.1"})], named=["krea.cat"])
        made(key, [call("krea.cat", settings={"seed": "@video.7"})], named=["krea.cat"])
        first, missing = run(), run()
        assert (first["seed"], first["seed_fixed"]) == (271828, True)
        assert missing["note"] == "@video.7 does not say the seed it was made with, so a new seed was drawn."

    def test_a_call_may_name_one(self):
        assert macros.read_seed("@VIDEO.12") == "@video.12"
        assert macros.read_seed(" @image.3 ") == "@image.3"
        with pytest.raises(macros.Refused) as refused:
            macros.read_seed("@clip.1")
        assert str(refused.value) == 'seed is a number, "same", "new", @image.N or @video.N, not "@clip.1".'


# ----------------------------------------- a macro of a picture's own, called empty --


def object_macro(key, own="a red cat"):
    return objects.keep_macro(key, macros.temporary(
        target="txt2img", family="krea2", kind="image", name="object.info.cat.png",
        settings={"tab": "txt2img"}, sheet=SHEET, own_prompt=own))


class TestMakingAnotherFromItsOwnPrompt:
    def test_a_call_with_no_prompt_runs_the_one_it_was_made_with(self, key):
        # 2026-12-12: "make another one of these with a random seed ... none of the other
        # data should be seen by the model. It should just be passed on to the temporary
        # macro."
        object_macro(key)
        found = planned(key, call("object.info.cat.png", prompt=""), named=["object.info.cat.png"])
        assert (found["prompt"], found["refine"], found["wrote"]) == ("a red cat", False, jobs.WROTE_REPLY)
        # The model's choice too: the prompt it was made with, not a draft to write.
        found = planned(key, call("object.info.cat.png", prompt=""))
        assert (found["prompt"], found["refine"]) == ("a red cat", False)

    def test_a_call_with_a_prompt_runs_that(self, key):
        object_macro(key)
        found = planned(key, call("object.info.cat.png", prompt="a grey dog"),
                        named=["object.info.cat.png"])
        assert (found["draft"], found["prompt"], found["refine"]) == ("a grey dog", "", False)

    def test_one_your_message_named_and_the_reply_did_not_call_is_your_words(self, key):
        # Called at the reply's end with your words as its draft (mc_plus.settle): written
        # by the refine pass from them, as any macro you name is.
        object_macro(key)
        found = planned(key, dict(call("object.info.cat.png", prompt=""), added=True),
                        named=["object.info.cat.png"])
        assert (found["prompt"], found["refine"]) == ("", True)

    def test_a_macro_with_no_prompt_of_its_own_is_written_as_any(self, key):
        record = object_macro(key, own="")
        assert "own" not in record["prompt"]
        found = planned(key, call("object.info.cat.png", prompt=""), named=["object.info.cat.png"])
        assert (found["prompt"], found["refine"]) == ("", True)
        record = macro("krea.cat", sheet=SHEET)
        assert "own" not in record["prompt"]
        found = planned(key, call("krea.cat", prompt=""), named=["krea.cat"])
        assert (found["prompt"], found["refine"]) == ("", True)

    def test_its_own_prompt_is_kept_whole_to_a_fixed_prompts_length(self, key):
        record = object_macro(key, own="  a red cat\nby the sea  " + "x" * 30000)
        assert record["prompt"]["own"].startswith("a red cat\nby the sea")
        assert len(record["prompt"]["own"]) == macros.MAX_FIXED

    def test_it_runs_in_forge(self, key, monkeypatch, drawn):
        forge = Forge(monkeypatch)
        object_macro(key, own="a red cat by the sea")
        made(key, [call("object.info.cat.png", prompt="")], named=["object.info.cat.png"])
        done = run()
        assert done["state"] == jobs.DONE, done
        assert forge.prepared[-1]["prompt"] == "a red cat by the sea"
