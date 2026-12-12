"""What the model can read of a macro's settings and of a picture's (docs/28 §55).

The user, 2026-12-12: "I need the LLM to be able to read the current seed of the macro if
there's one set, or to read the current seed of a info of an image i attached applied via
attach . So I want the model to know what it can and cannot edit, and the ability to read
content from a particular image."

A macro's guide lists the settings the model may change and the main ones it may not, with
their values; a message that speaks of a seed is told the seeds set now; the picture or
video an ``@object.info`` names says the seed it was made with; ``seed="@image.N"`` of a
picture of the user's that carried its settings is that seed; and a picture a macro made
goes with its size and seed.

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
from prompt_master.chat.history import Message, made_from_of
from test_plus_jobs import SHEET, Forge, call, data, key, macro, made  # noqa: F401
from test_plus_seeds import drawn, run  # noqa: F401

FORGE = "a red cat\nNegative prompt: blurry\nSteps: 12, Sampler: Euler, CFG scale: 1, Seed: 31337"
WANGP = json.dumps({"type": "WanGP v9.2 by DeepBeepMeep - LTX 2.3 Distilled", "prompt": "a fox",
                    "seed": 271828, "num_inference_steps": 8})


def you(text):
    return Message(role="user", versions=[text])


def wangp_record(name="ltx.walk", settings=None, editable=("seed",), **fields):
    sheet = macros.wangp_sheet(settings if settings is not None else
                               {"num_inference_steps": 8, "video_length": 121, "seed": -1,
                                "flow_shift": 5})
    return macros.create(target="wangp", family="ltx23", kind="video", name=name,
                         settings={"snapshot": {}}, sheet=sheet, editable=list(editable), **fields)


# ------------------------------------------------- what it may and may not change --


class TestWhatItMayAndMayNotChange:
    def test_the_ticked_ones_then_the_main_locked_ones_with_their_values(self, key):
        record = macro("krea.cat", sheet=SHEET)
        lines = mc_plus.settings_lines(record, key)
        assert lines[0] == 'Settings you may change, as they are now: size="1024x768"; seed=a new one each run.'
        assert lines[1] == "Its sizes, by area: " + mc_plus_size.model_line(record) + "."
        assert lines[2].startswith("Change one only when the user asks for it")
        # Steps and the sampler are main ones, said with their values; the model and Clip
        # skip are counted.
        assert lines[3] == 'Locked, as they are now: steps=30; sampler="Euler"; and 2 more.'
        assert lines[4] == mc_plus.LOCKED_WORDS
        assert len(lines) == 5
        # And all of it goes with the macro's guide.
        assert "\n".join(lines) in mc_plus.guide_block(record, key=key)

    def test_with_nothing_ticked_every_main_one_is_said_locked_its_seed_as_it_runs(self, key):
        record = macro("krea.cat", sheet=SHEET, editable=[])
        macros.update(record["id"], {"saved": {"seed": 77}})
        record = macros.get("krea.cat")
        # A seed the thread fixed while Seed was ticked is not the one its runs use now.
        mc_plus.fix_seed(key, record["id"], 1234)
        assert mc_plus.settings_lines(record, key) == [
            'Locked, as they are now: size="1024x768"; steps=30; sampler="Euler"; '
            "seed=77 (fixed); and 2 more.",
            mc_plus.LOCKED_WORDS]

    def test_a_wangp_macros_locked_ones_have_wangps_words(self):
        (may, how, locked, words) = mc_plus.settings_lines(wangp_record())
        assert may == "Settings you may change, as they are now: seed=a new one each run."
        assert locked == ("Locked, as they are now: num_inference_steps=8 (steps); "
                          "video_length=121 (frames); and 1 more.")
        assert words == mc_plus.LOCKED_WORDS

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
        said = "\n".join(mc_plus.settings_lines(record))
        assert "size=" not in said
        assert "num_inference_steps=8 (steps)" in said

    def test_the_system_prompt_says_a_setting_its_entry_does_not_list_is_locked(self, key):
        macro("krea.cat", sheet=SHEET)
        note = mc_plus.plus_note(key)
        assert ("Every setting its entry does not list is locked: only the user can unlock one, "
                "in the macro's Settings list, so when they ask for one, say so instead of "
                "writing it.") in note
        macros.update(macros.get("krea.cat")["id"], {"editable": []})
        assert ("Its settings are locked: only the user can unlock one, in the macro's Settings "
                "list.") in mc_plus.plus_note(key)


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


class TestAMessageThatSpeaksOfASeed:
    @pytest.fixture
    def cat(self, key):
        record = macro("krea.cat", sheet=SHEET)
        mc_plus.fix_seed(key, record["id"], 1234)
        return record

    @pytest.mark.parametrize("text", ["which seed is it using?", "SEEDS please", "seed: keep it"])
    def test_is_told_the_seeds_now(self, key, cat, text):
        found = mc_plus.decide(key, [you(text)], "fresh")
        assert found["guides"] == mc_plus.seeds_line(key)
        assert "@krea.cat 1234, fixed in this conversation" in found["guides"]

    @pytest.mark.parametrize("text", ["make a cat", "a seedy bar at night", "reseed the lawn"])
    def test_one_that_does_not_is_told_nothing_more(self, key, cat, text):
        assert mc_plus.decide(key, [you(text)], "fresh")["guides"] == ""

    def test_naming_a_macro_its_guide_says_its_seed_and_the_line_the_others(self, key, cat):
        dog = macro("krea.dog", sheet=SHEET)
        macros.update(dog["id"], {"saved": {"seed": 77}})
        guides = mc_plus.decide(key, [you("@krea.cat a cat, same seed")], "fresh")["guides"]
        block, line = guides.rsplit("\n\n", 1)
        assert block.startswith("[How to prompt @krea.cat") and "seed=1234 (fixed in this conversation)" in block
        assert line == ("[Seeds now: @krea.dog 77, the macro's own. Every other macro draws a new "
                        "seed each run.]")
        # Named, without a word of a seed: its guide alone.
        assert "[Seeds now" not in mc_plus.decide(key, [you("@krea.cat a cat")], "fresh")["guides"]

    def test_a_fixed_prompt_answered_without_the_model_is_told_nothing(self, key, cat):
        macros.create(target="txt2img", family="krea2", kind="image", name="krea.set",
                      settings={"tab": "txt2img"}, sheet=SHEET,
                      prompt={"mode": macros.FIXED, "text": "a cat"})
        found = mc_plus.decide(key, [you("@krea.set the same seed")], "fresh")
        assert found["canned"] and found["guides"] == ""


# ------------------------------------------------- the seed a picture was made with --


class TestTheSeedAnObjectWasMadeWith:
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
        assert objects.infotext_seed(text) == seed

    def test_what_the_model_is_told_of_it(self):
        assert objects.seed_words(1234) == ('It was made with seed 1234: a call that gives '
                                            'seed="1234" makes it with that seed.')
        for nothing in (None, -1, True, "1234"):
            assert objects.seed_words(nothing) == ""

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

    def test_the_note_says_a_run_draws_a_new_one_unless_a_call_fixes_one(self):
        assert ("It makes something like the original: each run draws a new seed unless a call "
                "fixes one, and the seed the original was made with comes with it, for when "
                "the user wants that one.") in objects.NOTE
        assert "never the same" not in objects.NOTE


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


# ---------------------------------------------- a picture a macro made, as it goes --


class TestAPictureAMacroMade:
    def test_its_size_and_seed_go_with_its_prompt(self):
        assert mc_llm_media.made_line({"word": "@image.5", "macro": "krea.cat", "prompt": "a cat",
                                       "size": "1344x768", "seed": 2210483}) == \
            "[@image.5 was made by @krea.cat at 1344x768, seed 2210483, from this prompt: a cat]"
        assert mc_llm_media.made_line({"word": "@image.5", "macro": "krea.cat", "prompt": "a cat",
                                       "size": "1344x768"}) == \
            "[@image.5 was made by @krea.cat at 1344x768 from this prompt: a cat]"
        assert mc_llm_media.made_line({"word": "@image.5", "macro": "krea.cat", "prompt": "a cat",
                                       "seed": 7}) == \
            "[@image.5 was made by @krea.cat, seed 7, from this prompt: a cat]"
        # A message kept before says neither, as before.
        assert mc_llm_media.made_line({"word": "@image.5", "macro": "krea.cat", "prompt": "a cat"}) == \
            "[@image.5 was made by @krea.cat from this prompt: a cat]"

    def test_they_are_read_off_its_run(self, key):
        jobs._load()
        job_id = jobs.new_id()
        record = f"{jobs.OUTPUT_PREFIX}{job_id}:2"
        number = mc_plus.number_pictures(key, [record])[record]
        with jobs._lock:
            jobs._jobs[job_id] = {
                "id": job_id, "macro": "krea.cat", "state": jobs.DONE, "prompt": "a cat",
                "character": key.character, "thread_id": key.thread_id, "created": time.time(),
                "outputs": [{"kind": "image", "number": number - 1, "width": 64, "height": 48,
                             "seed": 10},
                            {"kind": "image", "number": number, "width": 1344, "height": 768,
                             "seed": 11}]}
        assert mc_llm_media.made_by(key, "image", number) == {
            "word": f"@image.{number}", "macro": "krea.cat", "prompt": "a cat",
            "size": "1344x768", "seed": 11}
        # A run that says no seed of its own (-1) says none.
        with jobs._lock:
            jobs._jobs[job_id]["outputs"][1]["seed"] = -1
        assert "seed" not in mc_llm_media.made_by(key, "image", number)

    def test_a_message_keeps_them(self):
        made = {"word": "@image.5", "macro": "krea.cat", "prompt": "a cat"}
        assert made_from_of(dict(made, size="1344x768", seed=11)) == dict(made, size="1344x768", seed=11)
        for size, seed in (("big", -1), ("1344 x 768", True), (1344, "11")):
            assert made_from_of(dict(made, size=size, seed=seed)) == made
