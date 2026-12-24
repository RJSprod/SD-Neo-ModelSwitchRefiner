"""``.new``: what a macro runs now in a Conversation+ thread, saved as a new macro.

2026-12-12, the user's words: "I also need a way to create a macro from an attached image.
I think we have a good notation, so please suggest a way to expand it for a create brand
new"; and of the proposal, "That's good. Now, what if I want to take a macro from an
uploaded attached image and add a lora all in the same prompt? Or I load a macro from an
image, and in another prompt, I add a LoRa, and I want to save that save the current setup
that's running as a brand new macro."

Here, the module itself (``mc_plus_new``), the readers it teaches ``.new`` to
(``mc_plus_attached``, ``mc_plus_objects``), ``mc_plus_macros.copy_as`` and
``mc_plus_loras.current_setup``. The conversation itself is
``tests/test_plus_new_conversation.py``'s.
"""

from __future__ import annotations

import types

import pytest

import mc_plus
import mc_plus_attached as attached
import mc_plus_jobs as jobs
import mc_plus_loras as loras
import mc_plus_macros as macros
import mc_plus_new as new
import mc_plus_objects as objects
from mc_llm_conversation_store import Key
from prompt_master.chat.history import Message
from test_plus_jobs import SHEET
from test_plus_loras import Networks
from test_plus_objects import (INFOTEXT, Checkpoints, Generate, folder, infotext_of,  # noqa: F401
                               no_lanes, png)

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k.st"}


@pytest.fixture(autouse=True)
def lora_readers(monkeypatch):
    # LoRA Details' presets and library are their own tests': here they tell nothing.
    monkeypatch.setattr(loras, "_from_folders", lambda entry: "")
    monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "")
    monkeypatch.setattr(loras, "_panel_rules", lambda preset: None)
    monkeypatch.setattr(loras, "_held_by_another_preset", lambda entry, preset: "")


@pytest.fixture
def networks(tmp_path, monkeypatch):
    import mc_lora_viewer

    where = tmp_path / "Lora"
    where.mkdir()
    found = Networks(where, ["realism.safetensors", "detail.safetensors"])
    monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: found)
    monkeypatch.setattr(loras, "_roots", lambda: [where])
    return found


@pytest.fixture
def key():
    found = Key(character="Ada", thread_id="t1")
    mc_plus.set_state(found, on=True)
    return found


@pytest.fixture
def forge(monkeypatch, tmp_path):
    Checkpoints(monkeypatch, tmp_path)
    Generate(monkeypatch)
    infotext_of(monkeypatch)


def macro(name, target="txt2img", family="krea2", kind="image", **fields):
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(SETTINGS, tab=target), **fields)


def you(text, added=None, **fields):
    return Message(role="user", versions=[text], loras=added or [], **fields)


def entry(name, weight, record):
    return {"name": name, "file": name + ".safetensors", "weight": weight,
            "macro": record["name"], "macro_id": record["id"]}


def upload(name="cat.png", text=INFOTEXT, token="tok1"):
    return types.SimpleNamespace(name=name, info="forge", info_text=text, token=token, video=None)


def saved(key, text, history=(), **given):
    return new.save_message(key, text, list(history), **given)


def refused(key, text, history=(), **given):
    with pytest.raises(new.NewRefused) as caught:
        saved(key, text, history, **given)
    return caught.value


# --------------------------------------------------------------------------- #
# Reading a message
# --------------------------------------------------------------------------- #


class TestReadingAMacroOfYours:
    def test_with_a_name_after_it(self):
        record = macro("krea.photo")
        (ref,) = new.references("@krea.photo.new.krea.photo2")
        assert (ref.form, ref.source, ref.name, ref.written) == (
            new.MACRO, "krea.photo", "krea.photo2", "@krea.photo.new.krea.photo2")
        assert ref.record["id"] == record["id"]

    def test_with_no_name_after_it_the_name_is_chosen_when_it_is_saved(self):
        macro("krea.photo")
        (ref,) = new.references("@krea.photo.new")
        assert (ref.source, ref.name) == ("krea.photo", "")

    def test_a_full_stop_that_ends_a_sentence_is_no_part_of_the_name(self):
        macro("krea.photo")
        (ref,) = new.references("save it as @krea.photo.new.krea.cats.")
        assert (ref.name, ref.written) == ("krea.cats", "@krea.photo.new.krea.cats")

    def test_a_macro_whose_name_ends_in_new_is_the_longest_that_is_one(self):
        macro("krea")
        macro("krea.new")
        (ref,) = new.references("@krea.new.new")
        assert (ref.source, ref.name) == ("krea.new", "")

    def test_new_in_capitals_is_new_and_the_name_is_lower_case(self):
        macro("krea.photo")
        (ref,) = new.references("@Krea.Photo.NEW.Krea.X")
        assert (ref.source, ref.name, ref.written) == ("krea.photo", "krea.x", "@Krea.Photo.NEW.Krea.X")

    def test_a_name_that_means_one_macro_reads_as_it(self):
        macro("moss.image", family="moss")
        (ref,) = new.references("@moss.new.moss.mine")
        assert (ref.source, ref.name) == ("moss.image", "moss.mine")

    def test_words_that_name_no_macro_are_words(self):
        macro("krea.photo")
        assert new.references("@weather.new.season is here") == []
        assert new.references("mail@krea.photo.new") == []
        assert new.references("@krea.photo.news") == []

    def test_a_name_of_a_lora_a_picture_or_a_list_is_none(self):
        macro("krea.photo")
        assert new.references("@forge.lora.x.new @image.4.new @wildcard.kangles.new") == []

    def test_a_lora_is_never_a_macro_whatever_a_macro_is_called(self):
        macro("forge.lora.style")
        assert new.references("@forge.lora.style.new") == []

    def test_a_macro_whose_name_begins_with_forge_is_one(self):
        macro("forge.portrait")
        (ref,) = new.references("@forge.portrait.new.forge.mine")
        assert (ref.source, ref.name) == ("forge.portrait", "forge.mine")


class TestReadingAnAttachment:
    def test_by_its_name_with_the_new_macros_name(self):
        (ref,) = new.references("@object.info.attach.cat.png.new.krea.cats",
                                attached_names=["cat.png"])
        assert (ref.form, ref.source, ref.name, ref.status) == (new.ATTACHED, "cat.png",
                                                                "krea.cats", new.OK)

    def test_a_name_with_spaces_in_quotes(self):
        (ref,) = new.references('@object.info.attach."my cat".png.new',
                                attached_names=["my cat.png"])
        assert (ref.source, ref.name) == ("my cat.png", "")

    def test_one_the_thread_has_not_is_unknown_with_its_name(self):
        (ref,) = new.references("@object.info.attach.dog.png.new.x", attached_names=["cat.png"])
        assert (ref.source, ref.name, ref.status) == ("dog.png", "x", new.UNKNOWN)

    def test_named_without_new_it_is_read_as_before(self):
        (ref,) = attached.references("@object.info.attach.cat.png and more", ["cat.png"])
        assert (ref.name, ref.new, ref.written) == ("cat.png", False, "@object.info.attach.cat.png")

    def test_an_attachment_whose_name_ends_in_new_is_that_attachment(self):
        (ref,) = attached.references("@object.info.attach.photo.new", ["photo.new", "photo"])
        assert (ref.name, ref.new) == ("photo.new", False)

    def test_a_full_stop_that_ends_a_sentence_is_no_part_of_it(self):
        (ref,) = new.references("save @object.info.attach.cat.png.new.krea.cats.",
                                attached_names=["cat.png"])
        assert (ref.name, ref.status, ref.written) == ("krea.cats", new.OK,
                                                       "@object.info.attach.cat.png.new.krea.cats")

    def test_the_new_macros_name_is_lower_case(self):
        (ref,) = new.references("@object.info.attach.cat.png.new.Krea.Cats",
                                attached_names=["cat.png"])
        assert ref.name == "krea.cats"

    def test_one_the_thread_has_not_has_its_new_name_lower_case_too(self):
        (ref,) = new.references("@object.info.attach.dog.png.new.Krea.Dogs", attached_names=["cat.png"])
        assert (ref.source, ref.name) == ("dog.png", "krea.dogs")

    def test_one_the_thread_has_not_is_named_up_to_its_last_new(self):
        (ref,) = new.references("@object.info.attach.my.new.png.new", attached_names=["cat.png"])
        assert (ref.source, ref.name, ref.status) == ("my.new.png", "", new.UNKNOWN)

    def test_a_picture_named_without_new_saves_nothing(self):
        macro("krea.photo")
        refs = new.references("@object.info.attach.cat.png and @krea.photo.new",
                              attached_names=["cat.png"])
        assert [ref.form for ref in refs] == [new.MACRO]

    def test_a_macro_inside_a_pictures_quoted_name_is_the_pictures(self):
        macro("krea.photo")
        refs = new.references('@object.info.attach."at @krea.photo.new now".png.new',
                              attached_names=["at @krea.photo.new now.png"])
        assert [(ref.form, ref.source) for ref in refs] == [(new.ATTACHED, "at @krea.photo.new now.png")]


class TestReadingAFileOfTheObjectsFolder:
    def test_its_settings_with_new(self):
        (ref,) = new.references("@object.info.cars/cary.png.new.krea.car")
        assert (ref.form, ref.source, ref.name, ref.status) == (new.OBJECT, "cars/cary.png",
                                                                "krea.car", new.OK)

    def test_without_info_new_is_no_part_of_it(self):
        assert new.references("@object.cars/cary.png.new") == []

    def test_one_the_folder_does_not_hold_is_unknown(self):
        (ref,) = new.references("@object.info.cars/gone.png.new")
        assert (ref.source, ref.status) == ("cars/gone.png", new.UNKNOWN)


class TestAlone:
    @pytest.mark.parametrize("text", [
        "@krea.photo.new", " @krea.photo.new.a, @krea.photo.new.b. ",
        "@krea.photo.new.a @forge.lora.realism.safetensors@-0.5",
        "@krea.photo.new.a; @krea.photo.update"])
    def test_saves_and_loras_and_the_marks_between_them(self, text):
        macro("krea.photo")
        refs = new.references(text)
        assert new.alone(text, refs, loras.update_names(text))

    @pytest.mark.parametrize("text", ["@krea.photo.new and a cat", "please @krea.photo.new",
                                      "@krea.photo.new @weather.update"])
    def test_any_other_word_is_not_alone(self, text):
        macro("krea.photo")
        updates = [name for name in loras.update_names(text) if loras.saves(name)]
        assert not new.alone(text, new.references(text), updates)


# --------------------------------------------------------------------------- #
# Saving a macro of yours as a new one
# --------------------------------------------------------------------------- #


class TestSavingAMacroAsANewOne:
    def test_a_copy_under_the_name_given_and_the_macro_left_as_it_was(self, key):
        record = macro("krea.photo", label="Photos", guide="Short, plain words.",
                       loras=[{"name": "base", "weight": 1.0}])
        found = saved(key, "@krea.photo.new.krea.photo2")
        assert found == {"saved": ["krea.photo2"], "used": [],
                         "said": "Saved @krea.photo2, a new macro of @krea.photo."}
        made = macros.get("krea.photo2")
        assert made["id"] != record["id"] and made["id"].startswith("m")
        for field in ("label", "guide", "loras", "settings", "kind", "family", "target",
                      "editable", "prompt"):
            assert made[field] == record[field], field
        assert macros.get("krea.photo") == record

    def test_with_no_name_one_is_chosen_as_snapshot_as_macro_chooses_one(self, key):
        macro("krea.image")
        assert saved(key, "@krea.image.new")["saved"] == ["krea.image2"]
        assert saved(key, "@krea.image.new")["saved"] == ["krea.image3"]

    def test_what_its_last_run_here_used(self, key):
        record = macro("krea.photo", loras=[{"name": "base", "weight": 1.0}], sheet=SHEET)
        ran = {"size": {"width": 1344, "height": 768}, "size_asked": True, "seed": 1234,
               "seed_fixed": True, "seed_asked": True, "seed_here": False,
               "changes": {"steps": 20}, "loras": [{"name": "base", "weight": 0.6}]}
        found = saved(key, "@krea.photo.new.krea.wide", last_run=lambda macro_id: ran
                      if macro_id == record["id"] else None)
        made = macros.get("krea.wide")
        assert made["size"] == {"width": 1344, "height": 768, "mode": "fixed"}
        assert made["loras"] == [{"name": "base", "weight": 0.6}]
        assert made["saved"] == {"steps": 20, "seed": 1234}
        assert found["said"] == ("Saved @krea.wide, a new macro of @krea.photo: 1344x768, steps 20, "
                                 "seed 1234 and 1 LoRA (base 0.6).")
        # The macro it came from keeps its own.
        assert macros.get("krea.photo") == record

    def test_not_run_here_its_own_loras_with_the_threads(self, key, networks):
        record = macro("krea.photo", loras=[{"name": "base", "weight": 1.0}])
        history = [you("x", [entry("realism", -0.5, record)])]
        saved(key, "@krea.photo.new.krea.real", history, networks=networks)
        assert macros.get("krea.real")["loras"] == [{"name": "base", "weight": 1.0},
                                                    {"name": "realism", "weight": -0.5}]
        # The thread's additions stay the macro's own in the thread: it was not saved into.
        assert loras.layer(key, history, networks)[record["id"]]

    def test_the_messages_loras_go_into_it(self, key, networks):
        macro("krea.photo", loras=[{"name": "base", "weight": 1.0}])
        found = saved(key, "@krea.photo.new.krea.real @forge.lora.realism.safetensors@-0.5",
                      networks=networks)
        assert macros.get("krea.real")["loras"] == [{"name": "base", "weight": 1.0},
                                                    {"name": "realism", "weight": -0.5}]
        assert found["said"].endswith("2 LoRAs (base 1, realism -0.5).")

    def test_two_at_once_each_saved(self, key):
        macro("krea.photo")
        assert saved(key, "@krea.photo.new.a, @krea.photo.new.b")["saved"] == ["a", "b"]

    def test_a_lora_goes_only_to_the_new_macros_it_fits(self, key, networks, monkeypatch):
        # As Send gives it (mc_plus_loras.plan): to every macro named that can load it.
        macro("krea.photo")
        macro("moss.image", family="moss")
        monkeypatch.setattr(loras, "misfit", lambda found, family, *rest, **known: (
            "" if family == "krea2" else "its card's Preset is Krea 2."))
        saved(key, "@krea.photo.new.krea.real @moss.image.new.moss.plain "
                   "@forge.lora.realism.safetensors@0.6", networks=networks)
        assert macros.get("krea.real")["loras"] == [{"name": "realism", "weight": 0.6}]
        assert macros.get("moss.plain")["loras"] == []

    # 2026-12-18: "macro should support whatever i set. No limit!" -- what twelve
    # LoRAs were refused for until then is saved whole.
    def test_more_than_twelve_loras_are_kept_after_a_run_too(self, key, networks):
        twelve = [{"name": f"l{n}", "weight": 1.0} for n in range(12)]
        record = macro("krea.photo", loras=twelve)
        saved(key, "@krea.photo.new.krea.full @forge.lora.realism.safetensors",
              networks=networks, last_run=lambda macro_id: {"loras": twelve})
        assert len(macros.get("krea.full")["loras"]) == 13
        assert macros.get("krea.photo") == record

    def test_more_than_twelve_loras_are_kept(self, key, networks):
        record = macro("krea.photo", loras=[{"name": f"l{n}", "weight": 1.0}
                                            for n in range(12)])
        saved(key, "@krea.photo.new.krea.full @forge.lora.realism.safetensors",
              networks=networks)
        assert len(macros.get("krea.full")["loras"]) == 13
        assert macros.get("krea.photo") == record


class TestWhatIsRefused:
    def test_a_name_already_taken_is_replaced_by_sending_it_again(self, key):
        macro("krea.photo")
        macro("krea.cats")
        said = refused(key, "@krea.photo.new.krea.cats")
        assert str(said) == ("There is already a macro called @krea.cats: send this again to "
                             "replace it, or give the new one another name.")
        assert said.code == "taken"
        before = macros.get("krea.cats")
        found = new.save_message(key, "@krea.photo.new.krea.cats", [], replace=True)
        assert found["said"].startswith("Replaced @krea.cats with @krea.photo")
        assert macros.get("krea.cats")["id"] == before["id"] and len(macros.catalog()) == 2

    def test_a_name_starting_with_a_word_of_the_conversations(self, key):
        macro("krea.photo")
        assert str(refused(key, "@krea.photo.new.image.cats")) == (
            "@image names the conversation's pictures and videos; choose another name.")

    def test_among_other_words_it_is_refused_and_nothing_is_saved(self, key):
        macro("krea.photo")
        said = refused(key, "@krea.photo.new.krea.cats and make a cat")
        assert str(said) == ("@krea.photo.new.krea.cats saves a new macro and sends nothing to the "
                             "model: send it alone in its message -- with @forge.lora, if the new "
                             "macro is to have a LoRA.")
        assert macros.get("krea.cats") is None

    def test_a_message_that_saves_nothing_is_said_so_for_the_page_to_send_as_words(self, key):
        said = refused(key, "@weather.new.season")
        assert said.code == loras.UNKNOWN_MACRO

    @pytest.mark.parametrize("second", ["krea.photo", "image.cats"])
    def test_one_refusal_saves_nothing_of_the_rest(self, key, second):
        macro("krea.photo")
        refused(key, f"@krea.photo.new.first @krea.photo.new.{second}")
        assert macros.get("first") is None

    def test_the_same_name_twice_in_one_message(self, key):
        macro("krea.photo")
        said = refused(key, "@krea.photo.new.twin @krea.photo.new.twin")
        assert str(said) == "This message saves @twin twice: give the new one another name."
        with pytest.raises(new.NewRefused):
            new.save_message(key, "@krea.photo.new.twin @krea.photo.new.twin", [], replace=True)
        assert macros.get("twin") is None

    def test_one_replaced_needs_no_room(self, key, monkeypatch):
        macro("krea.photo")
        macro("krea.cats")
        monkeypatch.setattr(macros, "MAX_MACROS", 2)
        new.save_message(key, "@krea.photo.new.krea.cats", [], replace=True)
        assert len(macros.catalog()) == 2

    def test_more_than_a_hundred(self, key, monkeypatch):
        macro("krea.photo")
        every = macros.catalog()
        monkeypatch.setattr(macros, "catalog", lambda: every * macros.MAX_MACROS)
        said = refused(key, "@krea.photo.new.one.more")
        assert "delete one first" in str(said)

    def test_a_lora_for_another_model(self, key, networks):
        macro("krea.photo")
        Networks.add(networks, "moss_skin.safetensors", metadata={"ss_base_model_version": "moss"})
        import mc_plus_loras

        original = mc_plus_loras.misfit
        mc_plus_loras.misfit = lambda found, family, *rest, **k: "its card's Preset is moss."
        try:
            said = refused(key, "@krea.photo.new.x @forge.lora.realism.safetensors", networks=networks)
        finally:
            mc_plus_loras.misfit = original
        assert macros.get("x") is None and str(said)

    def test_the_pages_update_of_a_pictures_macro_points_to_new_too(self, key):
        # @NAME.update alone goes the way it always went (mc_plus_api.save_loras).
        with pytest.raises(loras.LoraRefused) as caught:
            loras.save_last_run(key, "object.info.attach.cat.png", [])
        assert str(caught.value) == ("@object.info.attach.cat.png is a macro of a file's settings, "
                                     "for this conversation alone: it cannot be saved into. "
                                     "@object.info.attach.cat.png.new saves it as a new macro.")

    def test_an_update_of_a_pictures_macro_points_to_new(self, key):
        said = refused(key, "@object.info.attach.cat.png.update")
        assert str(said) == ("@object.info.attach.cat.png is a macro of a file's settings, for this "
                             "conversation alone: it cannot be saved into. "
                             "@object.info.attach.cat.png.new saves it as a new macro.")


# --------------------------------------------------------------------------- #
# A picture's settings, as a new macro
# --------------------------------------------------------------------------- #


class TestAPictureAttachedToThisMessage:
    def test_its_settings_become_a_macro_of_yours_and_the_thread_keeps_none(self, key, forge):
        found = saved(key, "@object.info.attach.cat.png.new.krea.cats", uploads=[upload()])
        assert found["saved"] == ["krea.cats"] and found["used"] == ["tok1"]
        # Its LoRAs are the picture's own: the words say only what the thread changed.
        assert found["said"] == "Saved @krea.cats, a new macro of cat.png."
        made = macros.get("krea.cats")
        assert (made["target"], made["family"], made["kind"]) == ("txt2img", "krea2", macros.IMAGE)
        assert made["settings"]["checkpoint"] == "krea2_dev.safetensors [abc123]"
        assert made["loras"] == [{"name": "Fur", "weight": 0.7}]
        # Its own prompt goes with it: called with none, it makes another as it was made.
        assert made["prompt"] == {"mode": macros.MODEL_WRITES, "text": "", "own": "a cat"}
        assert made["optional_picture"] is True
        assert made["literals"]["negative"] == "__colour__"
        # A macro of yours, in your list; the thread was never sent the picture.
        assert made in macros.catalog() and "temporary" not in made
        assert objects.temporary(key, "object.info.attach.cat.png") is None

    def test_with_a_lora_in_the_same_message(self, key, forge, networks):
        # 2026-12-12: "take a macro from an uploaded attached image and add a lora all in the
        # same prompt".
        saved(key, "@object.info.attach.cat.png.new.krea.cats @forge.lora.realism.safetensors@0.6",
              uploads=[upload()], networks=networks)
        assert macros.get("krea.cats")["loras"] == [{"name": "Fur", "weight": 0.7},
                                                    {"name": "realism", "weight": 0.6}]

    def test_with_no_name_one_is_chosen(self, key, forge):
        assert saved(key, "@object.info.attach.cat.png.new", uploads=[upload()])["saved"] == [
            "krea.image"]

    def test_one_with_no_settings_is_refused_in_sends_words(self, key, forge):
        said = refused(key, "@object.info.attach.cat.png.new",
                       uploads=[types.SimpleNamespace(name="cat.png", info="", info_text="",
                                                      token="t", video=None)])
        assert "holds no settings it was made with" in str(said)

    def test_a_checkpoint_this_forge_has_not_is_refused(self, key, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        said = refused(key, "@object.info.attach.cat.png.new.krea.cats", uploads=[upload()])
        assert "checkpoint" in str(said) and macros.get("krea.cats") is None

    def test_one_the_thread_has_not_is_refused(self, key, forge):
        said = refused(key, "@object.info.attach.dog.png.new", uploads=[upload()])
        assert str(said).startswith('Nothing named "dog.png" is attached in this thread.')


class TestAPictureTheThreadAlreadyRan:
    def first(self, key):
        """The thread's own macro of the picture, as a message naming it makes it."""
        planned = objects.plan(key, "@object.info.attach.cat.png",
                               attached=attached.candidates([upload()], []), context=100000)
        (item,) = planned.items
        return item.macro

    def test_what_it_last_ran_with_in_the_thread(self, key, forge):
        # 2026-12-12: "I load a macro from an image, and in another prompt, I add a LoRa, and I
        # want to save ... the current setup that's running as a brand new macro."
        record = self.first(key)
        ran = {"size": {"width": 1024, "height": 1024}, "size_asked": False, "seed": 99,
               "seed_fixed": False, "seed_asked": False, "seed_here": False, "changes": {},
               "loras": [{"name": "Fur", "weight": 0.7}, {"name": "detail", "weight": 0.6}]}
        # Named by its name alone: no upload goes with this message.
        found = saved(key, "@object.info.attach.cat.png.new.krea.cats",
                      last_run=lambda macro_id: ran if macro_id == record["id"] else None)
        assert macros.get("krea.cats")["loras"] == [{"name": "Fur", "weight": 0.7},
                                                    {"name": "detail", "weight": 0.6}]
        assert found["used"] == []
        # Its own stays the thread's, as it was.
        assert objects.temporary(key, "object.info.attach.cat.png")["loras"] == [
            {"name": "Fur", "weight": 0.7}]

    def test_by_the_name_its_cards_give_it(self, key, forge):
        record = self.first(key)
        (ref,) = new.references("@object.info.attach.cat.png.new.krea.cats", attached_names=[])
        assert ref.status == new.UNKNOWN
        saved(key, "@object.info.attach.cat.png.new.krea.cats",
              last_run=lambda macro_id: None)
        assert macros.get("krea.cats")["settings"] == record["settings"]

    def test_a_new_upload_of_the_same_name_is_the_one_read(self, key, monkeypatch, tmp_path, forge):
        self.first(key)
        other = INFOTEXT.replace("a __colour__ cat", "a dog").replace(
            '"<lora:Fur:0.7> a __colour__ cat"', '"a dog"')
        infotext_of(monkeypatch, other)
        saved(key, "@object.info.attach.cat.png.new.krea.dogs",
              uploads=[upload(text=other, token="tok2")])
        assert macros.get("krea.dogs")["prompt"]["own"] == "a dog"


class TestAFileOfTheObjectsFolder:
    def test_its_settings_become_a_macro_of_yours(self, key, forge):
        found = saved(key, "@object.info.cars/cary.png.new.krea.car")
        assert found["said"] == "Saved @krea.car, a new macro of cars/cary.png."
        assert macros.get("krea.car")["settings"]["checkpoint"] == "krea2_dev.safetensors [abc123]"
        assert objects.temporary(key, "object.info.cars-cary.png") is None

    def test_a_text_file_has_no_settings(self, key, forge):
        said = refused(key, "@object.info.manual.txt.new")
        assert str(said) == ('@object.info reads the settings a picture or a video was made '
                             'with, and "manual.txt" is not one.')

    def test_one_the_folder_does_not_hold(self, key, forge):
        said = refused(key, "@object.info.cars/gone.png.new")
        assert str(said).startswith('There is no object named "cars/gone.png"')

    def test_pictures_switched_off_are_not_read(self, key, forge, monkeypatch):
        monkeypatch.setattr(objects, "switched_on", lambda kind: kind != objects.IMAGE)
        said = refused(key, "@object.info.cars/cary.png.new")
        assert str(said) == ('Pictures are switched off for objects, so "cars/cary.png" cannot be '
                             'read. Settings -> Model Chain: Objects.')

    def test_with_no_objects_folder(self, key, forge, folder):
        import shutil

        shutil.rmtree(folder)
        said = refused(key, "@object.info.cars/cary.png.new")
        assert str(said) == ("The objects folder is not there: choose it in Settings -> Model "
                             "Chain: Objects.")


# --------------------------------------------------------------------------- #
# The new macro, read back and edited
# --------------------------------------------------------------------------- #


class TestItsOwnPromptIsKept:
    def test_read_back_and_through_an_edit_of_its_prompt(self, key, forge):
        saved(key, "@object.info.attach.cat.png.new.krea.cats", uploads=[upload()])
        made = macros.get("krea.cats")
        edited = macros.update(made["id"], {"prompt": {"mode": macros.MODEL_WRITES, "text": ""},
                                            "label": "Cats"})
        assert edited["prompt"]["own"] == "a cat"
        assert macros.get("krea.cats")["prompt"]["own"] == "a cat"
        assert macros.get("krea.cats")["optional_picture"] is True

    def test_a_call_with_no_prompt_makes_another_from_it(self, key, forge):
        saved(key, "@object.info.attach.cat.png.new.krea.cats", uploads=[upload()])
        (job,) = jobs.create(key, [{"name": "krea.cats"}], ["j1"])
        assert job["prompt"] == "a cat" and not job.get("refine")


# --------------------------------------------------------------------------- #
# @NAME.update takes the message's LoRAs too
# --------------------------------------------------------------------------- #


class TestUpdateWithALora:
    def test_a_macro_that_has_not_run_is_given_the_lora(self, key, networks):
        macro("krea.photo", loras=[{"name": "base", "weight": 1.0}])
        found = saved(key, "@krea.photo.update @forge.lora.realism.safetensors@0.4",
                      networks=networks)
        assert found["said"] == "@krea.photo keeps 2 LoRAs now: base 1, realism 0.4."
        assert macros.get("krea.photo")["loras"] == [{"name": "base", "weight": 1.0},
                                                     {"name": "realism", "weight": 0.4}]

    def test_alone_it_still_says_there_is_nothing_to_save(self, key):
        macro("krea.photo")
        said = refused(key, "@krea.photo.update")
        assert "has not run in this conversation" in str(said)

    def test_with_a_new_in_the_same_message_both_are_saved(self, key, networks):
        macro("krea.photo")
        found = saved(key, "@krea.photo.update @krea.photo.new.krea.real "
                           "@forge.lora.realism.safetensors", networks=networks)
        assert found["saved"] == ["krea.photo", "krea.real"]
        assert macros.get("krea.photo")["loras"] == [{"name": "realism", "weight": 0.5}]
        assert macros.get("krea.real")["loras"] == [{"name": "realism", "weight": 0.5}]


class TestCurrentSetup:
    def test_the_last_run_as_it_ran_whatever_the_thread_adds_since(self, key, networks):
        # .update's rule (2026-12-11: "that should update the macro to the last run"), and
        # so .new's.
        record = macro("krea.photo", loras=[{"name": "base", "weight": 1.0}])
        history = [you("y", [entry("detail", 0.8, record)])]
        ran = [{"name": "base", "weight": 1.0}]
        setup = loras.current_setup(key, record, history, last_run=lambda macro_id: ran,
                                    networks=networks)
        assert setup["changes"]["loras"] == ran and setup["ran"] is True

    def test_the_messages_loras_go_in_last(self, key, networks):
        record = macro("krea.photo", loras=[{"name": "realism", "weight": 1.0}])
        setup = loras.current_setup(key, record, [], networks=networks,
                                    extra=[{"name": "realism", "weight": 0.3},
                                           {"name": "detail", "weight": 0.5}])
        assert setup["changes"]["loras"] == [{"name": "realism", "weight": 0.3},
                                             {"name": "detail", "weight": 0.5}]

    def test_a_wangp_macro_keeps_its_own(self, key):
        record = macros.create(target="wangp", family="ltx23", kind="video", name="ltx.video",
                               settings={"snapshot": {"model_type": "ltx23"},
                                         "target": {"model": "ltx23"}, "model": "ltx23"})
        setup = loras.current_setup(key, record, [], last_run=lambda macro_id: {
            "loras": None, "changes": {}, "size_asked": False})
        assert "loras" not in setup["changes"] and setup["loras"] is None


class TestTheLogNamesNoFile:
    def test_a_pictures_name_is_not_in_the_log(self, key, forge, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="model_chain"):
            saved(key, "@object.info.attach.cat.png.new.krea.cats", uploads=[upload()])
        lines = [record.getMessage() for record in caplog.records]
        assert any("a new macro of @object.info" in line for line in lines), lines
        assert not any("cat.png" in line for line in lines), lines


def test_refusal_at_send_is_the_same_sentence():
    macro("krea.photo")
    assert new.refusal("@krea.photo.new.x make a cat") == (
        "@krea.photo.new.x saves a new macro and sends nothing to the model: send it alone in its "
        "message -- with @forge.lora, if the new macro is to have a LoRA.")
    assert new.refusal("a cat") == ""
    assert new.refusal("@object.info.attach.cat.png.new and words").startswith(
        "@object.info.attach.cat.png.new saves a new macro")
