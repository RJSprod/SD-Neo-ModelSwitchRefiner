"""``@forge.lora``: a Forge LoRA a Conversation+ message adds to a macro, at a strength.

2026-12-11, the user's words: "So lets say i have a macro @krea.realism I should be to
specify lora for it by @forge.lora. That should render a list of lora just like the othe
drop down ... Once i select a lora, it should be applied at default weight, or i can
extra the model to apply a weight of my choice. Take this example. "create an image with
@krea.photo with @forge.lora.realism.safetensor @-0.5 strength" ... The lora format is to
always be followed by an @ symbol to define strength, or it just applies it at 0.5 as
default. This should remain applied just that same way to the macro, until i decide to
name the macro again by name in the conversation ... If i type "@krea.photo.update" that
should update the macro to the last run"; and, asked, "Lets go with lora preferred" and
"I cannot load a krea lora for moss for instance".

Here, the module itself (``mc_plus_loras``) and the job runner's half: the reading of a
message, Forge's LoRAs and what they are for, the plan at Send, the thread's layer, the
model's view, and ``@NAME.update``. The conversation itself is
``tests/test_plus_loras_conversation.py``'s.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import json
import logging
import types
from pathlib import Path

import pytest

import mc_llm_paths
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_loras as loras
import mc_plus_macros as macros
from mc_llm_conversation_store import Key
from prompt_master.chat.history import Message

# The readers the autouse fixture stands in for, as the module has them.
FROM_FOLDERS = loras._from_folders
PANEL_RULES = loras._panel_rules
HELD_BY_ANOTHER = loras._held_by_another_preset
SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k.st"}
WANGP_SETTINGS = {"snapshot": {"model_type": "ltx23"}, "target": {"model": "ltx23"}, "model": "ltx23"}


class Networks:
    """Forge's LoRA registry (``extensions-builtin/sd_forge_lora``'s ``networks``) as the
    module reads it: each LoRA a file in a folder, by its name without the extension, with
    its alias and the metadata Forge read from it."""

    def __init__(self, root: Path, files, *, aliases=None, metadata=None):
        self.root = root
        self.available_networks = {}
        self.available_network_aliases = {}
        self.forbidden_network_aliases = set()
        self.rescans = []
        for name in files:
            self.add(name, (aliases or {}).get(name), (metadata or {}).get(name))

    def add(self, name, alias=None, metadata=None):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a real LoRA")
        stem = Path(name).name.rsplit(".", 1)[0]
        entry = types.SimpleNamespace(filename=str(path), alias=alias or stem, name=stem,
                                      metadata=dict(metadata or {}))
        entry.get_alias = lambda entry=entry: entry.alias
        self.available_networks[stem] = entry
        self.available_network_aliases[entry.alias] = entry
        return entry

    def update_available_networks_by_names(self, names):
        self.rescans.append(list(names))


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    # LoRA Details' presets and library are their own tests': here they tell nothing.
    monkeypatch.setattr(loras, "_from_folders", lambda entry: "")
    monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "")
    monkeypatch.setattr(loras, "_panel_rules", lambda preset: None)
    monkeypatch.setattr(loras, "_held_by_another_preset", lambda entry, preset: "")
    jobs.reset()
    yield tmp_path
    jobs.reset()


@pytest.fixture
def folder(tmp_path):
    found = tmp_path / "Lora"
    found.mkdir()
    return found


@pytest.fixture
def networks(folder, monkeypatch):
    import mc_lora_viewer

    found = Networks(folder, ["realism.safetensors", "styles/detail tweaker.safetensors",
                              "moss_skin.safetensors", "realistic_eyes.safetensors"])
    monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: found)
    monkeypatch.setattr(loras, "_roots", lambda: [folder])
    return found


def card(networks, name, **fields):
    """A LoRA's card as Forge keeps it beside its file: its user metadata."""
    entry = loras.resolve(name, networks)[1]
    Path(entry.filename).with_suffix(".json").write_text(json.dumps(fields), encoding="utf-8")
    loras._cards.clear()
    return entry


@pytest.fixture
def key():
    found = Key(character="Ada", thread_id="t1")
    mc_plus.set_state(found, on=True)
    return found


def macro(name, target="txt2img", family="krea2", kind="image", **fields):
    settings = WANGP_SETTINGS if target == "wangp" else dict(SETTINGS, tab=target)
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(settings), **fields)


def you(text, added=None, **fields):
    return Message(role="user", versions=[text], loras=added or [], **fields)


def reply(text):
    return Message(role="assistant", versions=[text])


def entry(name, weight, record, file=None):
    return {"name": name, "file": file or name + ".safetensors", "weight": weight,
            "macro": record["name"], "macro_id": record["id"]}


# --------------------------------------------------------------------------- #
# Reading a message
# --------------------------------------------------------------------------- #


class TestReadingAMessage:
    def test_the_users_example_reads_its_lora_and_its_strength(self):
        (ref,) = loras.references("create an image with @krea.photo with "
                                  "@forge.lora.realism.safetensor @-0.5 strength")
        assert (ref.name, ref.weight, ref.written) == ("realism.safetensor", -0.5,
                                                       "@forge.lora.realism.safetensor @-0.5")

    @pytest.mark.parametrize("text, weight", [
        ("@forge.lora.realism.safetensors@0.8", 0.8),
        ("@forge.lora.realism.safetensors @ 1", 1.0),
        ("@forge.lora.realism.safetensors\t@+.25", 0.25),
        ("@forge.lora.realism.safetensors @-2.", -2.0)])
    def test_a_strength_stands_right_after_the_name(self, text, weight):
        (ref,) = loras.references(text)
        assert ref.weight == weight and ref.name == "realism.safetensors"

    def test_with_no_strength_it_is_none(self):
        (ref,) = loras.references("@forge.lora.realism.safetensors and a cat")
        assert ref.weight is None and ref.written == "@forge.lora.realism.safetensors"

    def test_a_name_in_quotes_holds_its_spaces_and_the_quotes_are_no_part_of_it(self):
        # "@forge.lora."this lora".safetensor is correct handling ... "" are not apart of
        # the real name, just their to maintain syntax."
        (ref,) = loras.references('with @forge.lora."this lora".safetensors @0.3 please')
        assert (ref.name, ref.weight) == ("this lora.safetensors", 0.3)
        (bare,) = loras.references('@forge.lora."this lora"')
        assert bare.name == "this lora"

    def test_a_mark_that_ends_a_sentence_is_no_part_of_the_name_and_no_strength_follows(self):
        (ref,) = loras.references("use @forge.lora.realism.safetensors. @0.5 is my age")
        assert (ref.name, ref.weight) == ("realism.safetensors", None)

    def test_a_word_glued_to_the_strength_is_no_strength(self):
        (ref,) = loras.references("@forge.lora.realism.safetensors @0.5x")
        assert ref.weight is None

    def test_one_with_no_name_is_unfinished(self):
        assert [ref.status for ref in loras.references("@forge.lora and @forge.lora.")] == [
            loras.UNFINISHED, loras.UNFINISHED]

    def test_inside_a_word_or_an_address_it_is_none(self):
        assert loras.references("mail@forge.lora.x") == []
        assert loras.references("@forge.loras.x") == []

    def test_without_takes_each_out_with_its_strength(self):
        assert loras.without("a cat @forge.lora.realism.safetensors @-0.5 on @krea.photo") \
            == "a cat on @krea.photo"
        assert loras.without("nothing here") == "nothing here"

    def test_update_names_and_a_message_of_them_alone(self):
        assert loras.update_names("@krea.photo.update, @Moss.Cat.update @krea.photo.update") == [
            "krea.photo", "moss.cat"]
        assert loras.only_updates("@krea.photo.update") is True
        assert loras.only_updates(" @krea.photo.update, @moss.cat.update. ") is True
        assert loras.only_updates("@krea.photo.update and make one") is False
        assert loras.only_updates("make one") is False
        # A word that only reads so is none.
        assert loras.update_names("me@krea.photo.update @krea.photo.updated") == []


# --------------------------------------------------------------------------- #
# Forge's LoRAs
# --------------------------------------------------------------------------- #


class TestForgesLoras:
    def test_a_name_is_found_by_its_file_its_stem_its_alias_or_a_beginning_it_alone_has(
            self, networks):
        networks.add("old.safetensors", alias="vintage look")
        for name in ("realism.safetensors", "REALISM.SAFETENSORS", "realism", "vintage look",
                     "realism.safetensor", "detail tweaker.safetensors", "styles/realism.safetensors"):
            assert loras.resolve(name, networks) is not None, name
        assert loras.resolve("realism", networks)[0] == "realism"
        assert loras.resolve("old", networks)[0] == "old"

    def test_a_name_without_its_extension_is_that_file_whatever_else_begins_with_it(self, networks):
        networks.add("realism_v2.safetensors")
        assert loras.resolve("realism", networks)[0] == "realism"
        assert loras.resolve("realism_v", networks)[0] == "realism_v2"

    def test_a_name_without_its_extension_is_that_file_whatever_forge_calls_it(self, networks):
        # Forge's alias is the name the file says it was trained as, where it says one.
        networks.available_networks["realism"].alias = "Photo Realism"
        networks.add("realism_v2.safetensors")
        assert loras.resolve("realism", networks)[0] == "realism"
        assert loras.resolve("photo realism", networks)[0] == "realism"

    def test_a_beginning_two_files_share_is_none(self, networks):
        assert loras.resolve("reali", networks) is None
        assert loras.resolve("", networks) is None
        assert loras.resolve("realism.safetensors", None.__class__) is None

    def test_the_folder_is_under_the_lora_folder_never_a_path(self, networks, folder):
        entry = loras.resolve("detail tweaker", networks)[1]
        assert loras.folder_of(entry, [folder]) == "styles"
        assert loras.folder_of(loras.resolve("realism", networks)[1], [folder]) == ""
        assert loras.folder_of(entry, [folder / "elsewhere"]) == ""

    def test_the_default_strength_is_the_cards_preferred_weight_else_half(self, networks):
        card(networks, "realism", **{"preferred weight": 0.75})
        card(networks, "moss_skin", **{"preferred weight": 0})
        assert loras.default_weight(loras.resolve("realism", networks)[1]) == 0.75
        # 0 is no Preferred weight to Forge.
        assert loras.default_weight(loras.resolve("moss_skin", networks)[1]) == 0.5
        assert loras.default_weight(loras.resolve("realistic_eyes", networks)[1]) == 0.5
        assert loras.DEFAULT_WEIGHT == 0.5

    def test_a_preferred_weight_a_lora_cannot_take_is_no_default(self, key, networks):
        card(networks, "realism", **{"preferred weight": 15})
        assert loras.default_weight(loras.resolve("realism", networks)[1]) == 0.5
        record = macro("krea.photo")
        (found,) = loras.plan(key, "@krea.photo with @forge.lora.realism", named_records=[record],
                              networks=networks)
        assert found["weight"] == 0.5

    def test_a_card_is_read_again_when_its_file_changes(self, networks):
        entry = card(networks, "realism", **{"preferred weight": 0.75})
        assert loras.preferred_weight(entry) == 0.75
        path = Path(entry.filename).with_suffix(".json")
        path.write_text(json.dumps({"preferred weight": 1.25}), encoding="utf-8")
        import os

        stamp = path.stat().st_mtime_ns + 5_000_000
        os.utime(path, ns=(stamp, stamp))
        assert loras.preferred_weight(entry) == 1.25

    @pytest.mark.parametrize("version, family", [("krea", "krea2"), ("moss", "moss"),
                                                 ("xl", "sdxl"), ("flux", "other"), ("Unknown", ""),
                                                 ("", "")])
    def test_what_a_lora_is_for_is_its_cards_sd_version_first(self, networks, version, family):
        entry = card(networks, "realism", **{"sd version": version})
        assert loras.family_of(entry, "realism") == family

    def test_else_the_base_model_its_file_names(self, networks):
        entry = networks.add("meta.safetensors", metadata={"ss_base_model_version": "Krea 2"})
        assert loras.family_of(entry, "meta") == "krea2"
        entry = networks.add("meta2.safetensors", metadata={"modelspec.architecture": "MOSS-Image"})
        assert loras.family_of(entry, "meta2") == "moss"
        entry = networks.add("meta3.safetensors", metadata={"ss_base_model_version": "sdxl_base_v1-0"})
        assert loras.family_of(entry, "meta3") == "sdxl"
        entry = networks.add("meta4.safetensors", metadata={"ss_base_model_version": "flux1-dev"})
        assert loras.family_of(entry, "meta4") == ""

    def test_the_card_is_yours_and_comes_before_what_the_file_says(self, networks):
        entry = networks.add("both.safetensors", metadata={"ss_base_model_version": "MOSS Image"})
        assert loras.family_of(entry, "both") == "moss"
        card(networks, "both", **{"sd version": "krea"})
        assert loras.family_of(entry, "both") == "krea2"

    def test_a_ui_presets_folders_tell_it_only_when_one_familys_alone_hold_it(
            self, networks, folder, monkeypatch):
        import mc_extra_networks_folders as folders

        held = {}
        monkeypatch.setattr(folders, "get_store",
                            lambda: types.SimpleNamespace(rules=lambda preset, page: held.get(preset, [])))
        entry = loras.resolve("realism", networks)[1]
        assert FROM_FOLDERS(entry) == ""
        held["krea"] = [folders.Rule(str(folder), True)]
        assert FROM_FOLDERS(entry) == "krea2"
        # MOSS-Image's folders hold it too: which it is for cannot be told from them.
        held["moss"] = [folders.Rule(str(folder), True)]
        assert FROM_FOLDERS(entry) == ""

    def test_a_lora_a_message_names_is_read_deeper(self, networks, monkeypatch):
        entry = loras.resolve("realistic_eyes", networks)[1]
        monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "moss")
        assert loras.family_of(entry, "realistic_eyes") == ""
        assert loras.family_of(entry, "realistic_eyes", deep=True) == "moss"

    def test_one_that_cannot_be_told_goes_anywhere(self, networks):
        entry = loras.resolve("realistic_eyes", networks)[1]
        assert loras.misfit(entry, "moss") == "" and loras.misfit(entry, "krea2") == ""

    def test_one_whose_card_says_whose_it_is_goes_there_alone(self, networks):
        entry = card(networks, "realism", **{"sd version": "krea"})
        assert loras.misfit(entry, "krea2") == ""
        assert loras.misfit(entry, "moss") == "its card's Preset is krea"
        card(networks, "realism", **{"sd version": "xl"})
        assert loras.misfit(entry, "krea2") == "its card's Preset is xl"

    def test_the_list_is_every_lora_by_name_with_nothing_of_a_path(self, networks, folder):
        card(networks, "realism", **{"preferred weight": 0.75, "sd version": "krea"})
        found = loras.listing(networks, [folder])
        assert [row["name"] for row in found] == ["detail tweaker.safetensors", "moss_skin.safetensors",
                                                  "realism.safetensors", "realistic_eyes.safetensors"]
        assert found[2] == {"name": "realism.safetensors", "folder": "", "weight": 0.75,
                            "family": "krea2"}
        assert found[0]["folder"] == "styles" and found[0]["weight"] is None
        assert str(folder) not in json.dumps(found)


class TestALorasPicture:
    def test_the_picture_beside_its_file_is_made_small_once(self, networks, data):
        from PIL import Image

        entry = loras.resolve("realism", networks)[1]
        Image.new("RGB", (512, 768), "red").save(Path(entry.filename).with_suffix(".preview.png"))
        path, kind = loras.thumbnail("realism.safetensors", networks)
        assert kind == "image/jpeg" and path.parent == data / "plus-loras" / "pictures"
        with Image.open(path) as small:
            assert max(small.size) == loras.THUMB_SIDE
        again, _ = loras.thumbnail("realism", networks)
        assert again == path

    def test_one_with_no_picture_and_one_forge_has_not_have_none(self, networks, monkeypatch):
        import mc_lora_details

        monkeypatch.setattr(mc_lora_details, "gather", lambda *a, **k: {})
        assert loras.thumbnail("realistic_eyes", networks) is None
        assert loras.thumbnail("nowhere.safetensors", networks) is None


# --------------------------------------------------------------------------- #
# The plan at Send
# --------------------------------------------------------------------------- #


class TestThePlanAtSend:
    def test_a_named_macro_gets_the_lora_at_the_strength_written(self, key, networks):
        record = macro("krea.photo")
        found = loras.plan(key, "@krea.photo @forge.lora.realism.safetensor @-0.5",
                           named_records=[record], networks=networks)
        assert found == [{"name": "realism", "file": "realism.safetensors", "weight": -0.5,
                          "macro": "krea.photo", "macro_id": record["id"]}]

    def test_with_no_strength_it_goes_at_its_cards_preferred_weight(self, key, networks):
        card(networks, "realism", **{"preferred weight": 0.75})
        record = macro("krea.photo")
        (found,) = loras.plan(key, "@forge.lora.realism.safetensors", named_records=[record],
                              networks=networks)
        assert found["weight"] == 0.75
        (other,) = loras.plan(key, "@forge.lora.realistic_eyes.safetensors", named_records=[record],
                              networks=networks)
        assert other["weight"] == 0.5

    def test_with_no_macro_named_the_pin_then_the_last_forge_macro_run(self, key, networks):
        photo = macro("krea.photo")
        moss = macro("moss.cat", family="moss")
        (pinned,) = loras.plan(key, "@forge.lora.realism", pinned=photo, last_forge=moss,
                               networks=networks)
        assert pinned["macro"] == "krea.photo"
        (last,) = loras.plan(key, "@forge.lora.moss_skin", last_forge=moss, networks=networks)
        assert last["macro"] == "moss.cat"

    def test_the_last_forge_macro_is_the_newest_replys_last_forge_call(self, key):
        photo = macro("krea.photo")
        macro("ltx.move", target="wangp", family="ltx23", kind="video")
        history = [you("a"), reply('<macro name="krea.photo">a cat</macro>'),
                   you("b"), reply('<macro name="krea.photo">x</macro> <macro name="ltx.move">y</macro>'),
                   you("c"), reply("Nothing made.")]
        assert loras.last_forge(key, history)["id"] == photo["id"]
        assert loras.last_forge(key, [you("a"), reply("no call")]) is None

    def test_a_wangp_macro_named_alone_is_refused(self, key, networks):
        video = macro("ltx.move", target="wangp", family="ltx23", kind="video")
        with pytest.raises(loras.LoraRefused) as caught:
            loras.plan(key, "@ltx.move @forge.lora.realism", named_records=[video], networks=networks)
        assert str(caught.value) == ("@forge.lora adds a LoRA to a Forge macro, and @ltx.move makes "
                                     "its videos in WanGP: name a Krea 2, MOSS-Image, SDXL, Flux.2 Klein 9B or "
                                     "Qwen-Image 2.1 macro for it.")

    def test_no_macro_at_all_is_refused(self, key, networks):
        with pytest.raises(loras.LoraRefused) as caught:
            loras.plan(key, "@forge.lora.realism", networks=networks)
        assert "Name the macro the LoRA is for, such as @krea.photo" in str(caught.value)

    def test_a_lora_for_another_model_is_refused(self, key, networks):
        # "I cannot load a krea lora for moss for instance."
        card(networks, "realism", **{"sd version": "krea"})
        moss = macro("moss.cat", family="moss")
        with pytest.raises(loras.LoraRefused) as caught:
            loras.plan(key, "@moss.cat @forge.lora.realism.safetensors", named_records=[moss],
                       networks=networks)
        assert str(caught.value) == ('"realism.safetensors" cannot go to @moss.cat, which makes '
                                     "its pictures with MOSS-Image: its card's Preset is krea.")

    def test_of_two_macros_named_it_goes_to_the_one_that_loads_it(self, key, networks):
        card(networks, "moss_skin", **{"sd version": "moss"})
        photo = macro("krea.photo")
        moss = macro("moss.cat", family="moss")
        found = loras.plan(key, "@forge.lora.moss_skin", named_records=[photo, moss], networks=networks)
        assert [one["macro"] for one in found] == ["moss.cat"]

    def test_an_unknown_lora_is_refused_after_forge_looks_again(self, key, networks):
        record = macro("krea.photo")
        with pytest.raises(loras.LoraRefused) as caught:
            loras.plan(key, "@forge.lora.nowhere.safetensors", named_records=[record],
                       networks=networks)
        assert str(caught.value) == ('Forge has no LoRA named "nowhere.safetensors". Type '
                                     "@forge.lora. to choose one.")
        assert networks.rescans == [["nowhere"]]

    @pytest.mark.parametrize("text, said", [
        ("@forge.lora. and more", "Choose a LoRA after @forge.lora."),
        ("@forge.lora.realism @11", "a LoRA's strength is from -10 to 10."),
        (" ".join(["@forge.lora.realism"] * 13), "A message adds at most 12 LoRAs.")])
    def test_what_cannot_go_is_said(self, key, networks, text, said):
        record = macro("krea.photo")
        with pytest.raises(loras.LoraRefused) as caught:
            loras.plan(key, text, named_records=[record], networks=networks)
        assert said in str(caught.value)

    def test_a_message_with_none_plans_nothing(self, key, networks):
        assert loras.plan(key, "a cat", networks=networks) is None

    def test_the_log_names_the_macro_never_the_lora(self, key, networks, caplog):
        record = macro("krea.photo")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            loras.plan(key, "@forge.lora.realism", named_records=[record], networks=networks)
        line = " ".join(r.getMessage() for r in caplog.records)
        assert f"adds 1 LoRA(s) to @{TAG('krea.photo')}" in line and "realism" not in line


# --------------------------------------------------------------------------- #
# The thread's layer
# --------------------------------------------------------------------------- #


class TestTheThreadsLayer:
    def test_each_message_adds_and_a_lora_added_again_takes_its_new_strength(self, key, networks):
        record = macro("krea.photo")
        history = [you("one", [entry("realism", -0.5, record)]),
                   reply("…"),
                   you("two", [entry("detail", 0.8, record, "detail tweaker.safetensors")]),
                   reply("…"),
                   you("three", [entry("realism", 0.3, record)])]
        assert loras.layer(key, history, networks)[record["id"]] == [
            {"name": "realism", "file": "realism.safetensors", "weight": 0.3},
            {"name": "detail", "file": "detail tweaker.safetensors", "weight": 0.8}]

    def test_naming_the_macro_again_starts_its_list_again(self, key, networks):
        # "until i decide to name the macro again by name in the conversation. That would
        # be like resetting the macro and removing any additions i made."
        record = macro("krea.photo")
        other = macro("moss.cat", family="moss")
        history = [you("@krea.photo with @forge.lora.realism", [entry("realism", -0.5, record),
                                                                  entry("moss_skin", 1, other)]),
                   reply("…"),
                   you("lets try again with @krea.photo")]
        found = loras.layer(key, history, networks)
        assert record["id"] not in found
        assert found[other["id"]] == [{"name": "moss_skin", "file": "moss_skin.safetensors",
                                       "weight": 1.0}]

    def test_a_message_naming_it_keeps_the_loras_it_adds_itself(self, key, networks):
        record = macro("krea.photo")
        history = [you("x", [entry("realism", -0.5, record)]),
                   you("@krea.photo with @forge.lora.detail", [entry("detail", 0.8, record)])]
        assert [one["name"] for one in loras.layer(key, history, networks)[record["id"]]] == ["detail"]

    def test_an_update_spends_what_came_before_it(self, key, networks):
        record = macro("krea.photo")
        history = [you("x", [entry("realism", -0.5, record)]), reply("…")]
        mc_plus.clear_loras(key, record["id"], {"count": 1, "digest": loras._digest("x")})
        assert loras.layer(key, history, networks) == {}
        history.append(you("y", [entry("detail", 0.8, record)]))
        assert [one["name"] for one in loras.layer(key, history, networks)[record["id"]]] == ["detail"]

    def test_merged_overwrites_the_strength_of_one_the_macro_has_where_it_stands(self, networks):
        own = [{"name": "realism", "weight": 1.0}, {"name": "detail", "weight": 0.4}]
        added = [{"name": "realism", "file": "realism.safetensors", "weight": -0.5},
                 {"name": "eyes", "file": "realistic_eyes.safetensors", "weight": 0.6}]
        assert loras.merged(own, added, networks) == [{"name": "realism", "weight": -0.5},
                                                      {"name": "detail", "weight": 0.4},
                                                      {"name": "eyes", "weight": 0.6}]

    def test_a_kept_lora_out_of_range_is_left_out(self):
        assert loras.entries_of([{"name": "a", "macro_id": "m1", "weight": 12},
                                 {"name": "b", "macro_id": "m1", "weight": -10}]) == [
            {"name": "b", "file": "b", "weight": -10.0, "macro": "", "macro_id": "m1"}]

    def test_merged_keeps_the_macros_own_name_for_a_lora_it_has(self, networks):
        networks.add("vintage.safetensors", alias="old look")
        own = [{"name": "old look", "weight": 1.0}]
        added = [{"name": "vintage", "file": "vintage.safetensors", "weight": 0.4}]
        assert loras.merged(own, added, networks) == [{"name": "old look", "weight": 0.4}]

    def test_a_saved_marker_finds_its_message_by_its_words_when_one_before_it_has_gone(self):
        users = [you("b"), you("c")]
        assert loras._cut(users, {"count": 2, "digest": loras._digest("b")}) == 1
        assert loras._cut(users, {"count": 1, "digest": loras._digest("b")}) == 1
        assert loras._cut(users, {"count": 2, "digest": loras._digest("c")}) == 2

    def test_naming_an_objects_macro_again_starts_its_list_again(self, key, networks, monkeypatch):
        import mc_plus_objects

        record = {"id": "t000000000001", "name": "object.info.photo.png", "target": "txt2img",
                  "family": "krea2", "temporary": True}
        monkeypatch.setattr(mc_plus_objects, "temporary",
                            lambda key, name: record if name == record["name"] else None)
        monkeypatch.setattr(mc_plus_objects, "temporaries", lambda key: [record])
        monkeypatch.setattr(mc_plus_objects, "named_macros", lambda text, objects=None: (
            [record["name"]] if "@object.info.photo.png" in text else []))
        history = [you("@object.info.photo.png with @forge.lora.realism", [entry("realism", 0.5, record)]),
                   reply("…")]
        assert list(loras.layer(key, history, networks)) == [record["id"]]
        history.append(you("again with @object.info.photo.png"))
        assert loras.layer(key, history, networks) == {}

    def test_a_branch_carries_what_was_saved(self, key):
        mc_plus.clear_loras(key, "m1", {"count": 2, "digest": "d"})
        other = Key(character="Ada", thread_id="t2")
        mc_plus.carry(key, other)
        assert mc_plus.lora_cleared(other) == {"m1": {"count": 2, "digest": "d"}}


class TestAMacrosDraft:
    def test_holds_none_of_the_loras_a_message_adds(self):
        macro("krea.photo")
        words = mc_plus.your_words("create an image with @krea.photo with "
                                   "@forge.lora.realism.safetensor @-0.5 strength")
        assert "forge.lora" not in words and "-0.5" not in words
        assert words.startswith("create an image with") and words.endswith("strength")


class TestWhatTheModelReads:
    def test_each_lora_is_said_as_what_it_did(self, key, networks):
        record = macro("krea.photo")
        history = [you("a cat @forge.lora.realism.safetensor @-0.5 please",
                       [entry("realism", -0.5, record)])]
        (shown,) = loras.as_sent(key, history)
        assert shown.text == ("a cat [LoRA realism.safetensors at -0.5, added to @krea.photo for "
                              "this conversation] please")
        assert history[0].text == "a cat @forge.lora.realism.safetensor @-0.5 please"

    def test_elsewhere_a_message_goes_as_it_was_typed(self, networks):
        plain = Key(character="Ada", thread_id="plain")
        history = [you("@forge.lora.realism", [])]
        assert loras.as_sent(plain, history)[0].text == "@forge.lora.realism"

    def test_the_note_is_in_every_conversation_plus_prompt(self, key):
        assert loras.NOTE in mc_plus.plus_note(key)


# --------------------------------------------------------------------------- #
# @NAME.update
# --------------------------------------------------------------------------- #


class TestSavingAMacro:
    def test_the_last_runs_loras_are_saved_into_it_and_the_threads_spent(self, key, networks):
        record = macro("krea.photo", loras=[{"name": "base", "weight": 1.0}])
        history = [you("x", [entry("realism", -0.5, record)]), reply("…")]
        ran = [{"name": "base", "weight": 1.0}, {"name": "realism", "weight": -0.5}]
        found = loras.save_last_run(key, "krea.photo", history, last_run=lambda macro_id: ran,
                                    networks=networks)
        assert macros.get("krea.photo")["loras"] == ran
        assert found["said"] == "@krea.photo keeps 2 LoRAs now: base 1, realism -0.5."
        assert loras.layer(key, history, networks) == {}

    def test_one_that_has_not_run_saves_what_the_thread_adds_to_its_own(self, key, networks):
        record = macro("krea.photo", loras=[{"name": "realism", "weight": 1.0}])
        history = [you("x", [entry("realism", 0.2, record), entry("detail", 0.8, record)])]
        loras.save_last_run(key, "krea.photo", history, last_run=lambda macro_id: None,
                            networks=networks)
        assert macros.get("krea.photo")["loras"] == [{"name": "realism", "weight": 0.2},
                                                     {"name": "detail", "weight": 0.8}]

    def test_the_last_run_is_saved_as_it_ran_whatever_the_thread_adds_since(self, key, networks):
        record = macro("krea.photo", loras=[{"name": "base", "weight": 1.0}])
        history = [you("x", [entry("realism", -0.5, record)]), reply("…"),
                   you("y", [entry("detail", 0.8, record)])]
        ran = [{"name": "base", "weight": 1.0}, {"name": "realism", "weight": -0.5}]
        loras.save_last_run(key, "krea.photo", history, last_run=lambda macro_id: ran, networks=networks)
        assert macros.get("krea.photo")["loras"] == ran

    def test_one_lora_or_none_is_said_as_such(self, key, networks):
        macro("krea.photo")
        found = loras.save_last_run(key, "krea.photo", [you("x")], networks=networks,
                                    last_run=lambda macro_id: [{"name": "realism", "weight": 0.7}])
        assert found["said"] == "@krea.photo keeps 1 LoRA now: realism 0.7."
        found = loras.save_last_run(key, "krea.photo", [you("x")], networks=networks,
                                    last_run=lambda macro_id: [])
        assert found["said"] == "@krea.photo keeps no LoRAs now."

    def test_more_loras_than_a_macro_keeps_is_said(self, key, networks):
        macro("krea.photo")
        ran = [{"name": f"l{n}", "weight": 0.5} for n in range(macros.MAX_LORAS + 1)]
        with pytest.raises(loras.LoraRefused) as caught:
            loras.save_last_run(key, "krea.photo", [you("x")], last_run=lambda macro_id: ran,
                                networks=networks)
        assert str(caught.value) == (f"@krea.photo's last run used {macros.MAX_LORAS + 1} LoRAs, and a "
                                     f"macro keeps at most {macros.MAX_LORAS}.")

    @pytest.mark.parametrize("name, said, code", [
        ("nowhere", "There is no macro called @nowhere.", loras.UNKNOWN_MACRO),
        ("object.info.cary.png", "@object.info.cary.png is a macro of a file's settings",
         "invalid_input"),
        # A WanGP macro is saved into too (2026-12-12): one that has not run here has nothing.
        ("ltx.move", "@ltx.move has not run in this conversation, so there is nothing to save",
         "invalid_input"),
        ("krea.photo", "@krea.photo has not run in this conversation and has no LoRAs from it",
         "invalid_input")])
    def test_what_cannot_be_saved_is_said(self, key, networks, name, said, code):
        macro("krea.photo")
        macro("ltx.move", target="wangp", family="ltx23", kind="video")
        with pytest.raises(loras.LoraRefused) as caught:
            loras.save_last_run(key, name, [you("x")], last_run=lambda macro_id: None,
                                networks=networks)
        assert said in str(caught.value) and caught.value.code == code

    def test_only_a_macros_name_saves(self):
        macro("krea.photo")
        assert loras.saves("krea.photo") and loras.saves("@KREA.PHOTO")
        assert loras.saves("object.info.cary.png")
        assert not loras.saves("weather")


# --------------------------------------------------------------------------- #
# The job runner
# --------------------------------------------------------------------------- #


class Forge:
    """mc_plus_forge as the job runner asks it: what each run was laid out with."""

    def __init__(self, monkeypatch):
        import mc_plus_forge

        self.prepared = []
        monkeypatch.setattr(mc_plus_forge, "wired", lambda tab: True)
        monkeypatch.setattr(mc_plus_forge, "prepared", self.prepare)
        monkeypatch.setattr(mc_plus_forge, "task_id", lambda: "task(plus-1)")
        monkeypatch.setattr(mc_plus_forge, "run", self.run)

    def prepare(self, tab, frozen, **given):
        self.prepared.append(given)
        return ["args"]

    def run(self, tab, args, task, stop, settings=None, wanted=1):
        from PIL import Image

        return [Image.new("RGB", (8, 8), "blue")]


def call(name, prompt="a cat"):
    return {"name": name, "prompt": prompt, "inputs": {}, "fixed": False, "settings": {}}


def made(key, calls, added=None):
    ids = [jobs.new_id() for _ in calls]
    return jobs.create(key, calls, ids, named=[one["name"] for one in calls], loras=added)


class TestTheJobRunner:
    def test_a_forge_job_keeps_what_the_thread_adds_and_runs_with_it_over_its_own(
            self, key, monkeypatch, networks):
        forge = Forge(monkeypatch)
        record = macro("krea.photo", loras=[{"name": "realism", "weight": 1.0},
                                            {"name": "base", "weight": 0.4}])
        added = {record["id"]: [{"name": "realism", "file": "realism.safetensors", "weight": -0.5},
                                {"name": "detail", "file": "detail tweaker.safetensors", "weight": 0.8}]}
        (found,) = made(key, [call("krea.photo")], added)
        assert found["thread_loras"] == added[record["id"]]
        jobs._work(jobs._next("forge"))
        assert forge.prepared[0]["loras"] == [{"name": "realism", "weight": -0.5},
                                              {"name": "base", "weight": 0.4},
                                              {"name": "detail", "weight": 0.8}]
        assert jobs._jobs[found["id"]]["ran_loras"] == forge.prepared[0]["loras"]
        assert jobs.last_run(key, record["id"])["loras"] == forge.prepared[0]["loras"]

    def test_with_nothing_added_it_runs_with_its_own_and_says_so(self, key, monkeypatch):
        forge = Forge(monkeypatch)
        record = macro("krea.photo", loras=[{"name": "base", "weight": 0.4}])
        (found,) = made(key, [call("krea.photo")])
        assert found["thread_loras"] == []
        jobs._work(jobs._next("forge"))
        assert forge.prepared[0]["loras"] == [{"name": "base", "weight": 0.4}]
        assert jobs.last_run(key, record["id"])["loras"] == [{"name": "base", "weight": 0.4}]

    def test_a_wangp_job_keeps_none(self, key):
        record = macro("ltx.move", target="wangp", family="ltx23", kind="video")
        (found,) = made(key, [call("ltx.move")], {record["id"]: [{"name": "x", "file": "x",
                                                                 "weight": 1}]})
        assert found["thread_loras"] is None

    def test_the_newest_run_is_the_last(self, key, monkeypatch):
        Forge(monkeypatch)
        record = macro("krea.photo")
        (first,) = made(key, [call("krea.photo")], {record["id"]: [{"name": "a", "file": "a", "weight": 1}]})
        jobs._work(jobs._next("forge"))
        (second,) = made(key, [call("krea.photo")], {record["id"]: [{"name": "b", "file": "b", "weight": 2}]})
        jobs._work(jobs._next("forge"))
        assert jobs.last_run(key, record["id"])["loras"] == [{"name": "b", "weight": 2.0}]
        assert jobs.last_run(Key(character="Ada", thread_id="t2"), record["id"]) is None

    def test_again_keeps_the_threads_loras_and_forgets_the_last_runs(self, monkeypatch, data):
        from prompt_master.chat.history import ASSISTANT, USER, ChatStore

        Forge(monkeypatch)
        record = macro("krea.photo")
        chats = ChatStore(data / "chats")
        thread = chats.new("Ada")
        thread.append(USER, "a cat")
        text = 'Here.\n<macro name="krea.photo">a cat</macro>'
        thread.append(ASSISTANT, text)
        key = Key(character="Ada", thread_id=thread.identifier)
        mc_plus.set_state(key, on=True)
        ids = [jobs.new_id()]
        mc_plus.keep_jobs(thread, text, ids)
        chats.save(thread)
        jobs.create(key, mc_plus.calls(text), ids, named=["krea.photo"],
                    loras={record["id"]: [{"name": "a", "file": "a", "weight": 1}]})
        jobs._work(jobs._next("forge"))
        assert jobs._jobs[ids[0]]["ran_loras"] == [{"name": "a", "weight": 1.0}]
        fresh = jobs._jobs[jobs.again(ids[0])["id"]]
        assert fresh["thread_loras"] == [{"name": "a", "file": "a", "weight": 1}]
        assert "ran_loras" not in fresh

    def test_the_log_names_no_file_of_an_objects_macro(self, key, monkeypatch, caplog):
        Forge(monkeypatch)
        record = macros.temporary(target="txt2img", family="krea2", kind="image",
                                  name="object.info.my-secret-photo.png",
                                  settings=dict(SETTINGS), label="x", size=None, loras=[],
                                  sheet=[], literals={}, optional_picture=True, source="x")
        import mc_plus_objects

        monkeypatch.setattr(mc_plus_objects, "temporary", lambda key, name: record
                            if name == record["name"] else None)
        job = jobs.create(key, [call(record["name"])], [jobs.new_id()], named=[record["name"]],
                          loras={record["id"]: [{"name": "a", "file": "a", "weight": 1}]})
        with caplog.at_level(logging.INFO, logger="model_chain"):
            jobs._work(jobs._next("forge"))
        text = " ".join(r.getMessage() for r in caplog.records)
        assert job and "secret" not in text


class TestKeptWithTheMessage:
    def test_a_strength_outside_minus_ten_to_ten_is_never_read_back(self):
        record = {"name": "krea.photo", "id": "m1"}
        written = [entry("realism", weight, record) for weight in (12, -10.5, -10, 0.5, 10)]
        kept = Message.from_dict({"role": "user", "versions": ["x"], "active": 0,
                                  "loras": written})
        assert [one["weight"] for one in kept.loras] == [-10.0, 0.5, 10.0]


class TestTheList:
    def test_a_name_with_a_space_is_whole_in_its_pictures_address(self, key, networks):
        import mc_plus_api as api

        macro("krea.photo")
        status, answer = api.loras({"character": "Ada", "thread": "t1",
                                    "text": "@krea.photo @forge.lora."})
        assert status == 200
        found = {row["name"]: row["url"] for row in answer["loras"]}
        assert found["detail tweaker.safetensors"] == (
            api.LORA_PICTURE_ROUTE + "?name=detail%20tweaker.safetensors")
