"""The ``@forge.lora.`` list offers only the LoRAs the macro it goes to can load (round 112).

The user, 2026-12-12: "the forge.lora command is not respecting my model preset. I should
only see lora for the model i am using via last macro, or last temp macro, or temp macro
being planned. The list should only populate compatible lora! forge neo has this with
presets ... just make sure the list is only a list of compatible, not every lora in my
library."

A LoRA's fit is judged as Forge's extra networks panel shows LoRAs under the macro's UI
Preset (``mc_plus_loras.misfit``): its card's Preset, then the LoRA folders that preset
shows (LoRA Details' folders for each UI Preset), then the model its file names. The list
(``mc_plus_loras.offered``) is for the macros Send would give the LoRA to, and Send refuses
what the list leaves out in a sentence that says why.
"""

from __future__ import annotations

import sys
import types

import pytest

import mc_extra_networks_folders as folders
import mc_plus
import mc_plus_api as api
import mc_plus_loras as loras
from modules import shared
from prompt_master.chat.history import Message
from test_plus_loras import (FROM_FOLDERS, HELD_BY_ANOTHER, PANEL_RULES, card, data, folder, key,  # noqa: F401
                             macro, networks)

KREA_ONLY = ["detail tweaker.safetensors", "realism.safetensors", "realistic_eyes.safetensors"]
MOSS_ONLY = ["detail tweaker.safetensors", "moss_skin.safetensors", "realistic_eyes.safetensors"]
EVERY = ["detail tweaker.safetensors", "moss_skin.safetensors", "realism.safetensors",
         "realistic_eyes.safetensors"]
NO_MACRO = ("Name the macro the LoRA is for, such as @krea.photo: this thread has run no Forge "
            "macro yet.")


def names(rows) -> list:
    return [row["name"] for row in rows]


@pytest.fixture
def presets(tmp_path, monkeypatch):
    """LoRA Details' folders for each UI Preset, in a file of the test's own, read as the
    extra networks panel reads them (the readers the other LoRA tests stand in for)."""
    store = folders.PresetFolderStore(tmp_path / "preset-folders.json")
    monkeypatch.setattr(folders, "get_store", lambda: store)
    monkeypatch.setattr(loras, "_panel_rules", PANEL_RULES)
    monkeypatch.setattr(loras, "_held_by_another_preset", HELD_BY_ANOTHER)
    return store


@pytest.fixture
def cards(networks):
    """Two LoRAs whose cards say whose they are; the other two say nothing."""
    card(networks, "realism", **{"sd version": "krea"})
    card(networks, "moss_skin", **{"sd version": "moss"})
    return networks


def ran(name) -> list:
    """A thread whose reply ran ``name``."""
    return [Message(role="user", versions=["make one"]),
            Message(role="assistant", versions=[f'<macro name="{name}">a cat</macro>'])]


# --------------------------------------------------------------- what fits --


class TestThePresetsFolders:
    def test_a_lora_in_the_folders_the_macros_preset_shows_goes_and_no_other(
            self, presets, networks, folder):
        presets.set_rules("krea", "lora", [folders.Rule(str(folder / "styles"), True)])
        inside = loras.resolve("detail tweaker", networks)[1]
        outside = loras.resolve("realism", networks)[1]

        assert loras.misfit(inside, "krea2") == ""
        assert loras.misfit(outside, "krea2") == ("it is not in the LoRA folders the krea "
                                                  "preset shows")

    def test_where_the_macros_preset_shows_every_folder_anothers_folders_are_its_own(
            self, presets, networks, folder):
        presets.set_rules("krea", "lora", [folders.Rule(str(folder / "styles"), True)])
        inside = loras.resolve("detail tweaker", networks)[1]
        outside = loras.resolve("realism", networks)[1]

        assert loras.misfit(inside, "moss") == "it is in the LoRA folders the krea preset shows"
        assert loras.misfit(outside, "moss") == ""

    def test_a_preset_of_the_same_model_is_not_another_s(self, presets, networks, folder):
        """Forge's krea2 preset and this extension's krea are one model's: a LoRA in the
        folders only krea2 shows is still Krea 2's."""
        presets.set_rules("krea2", "lora", [folders.Rule(str(folder / "styles"), True)])
        presets.set_rules("moss", "lora", [folders.Rule(str(folder / "moss"), True)])
        inside = loras.resolve("detail tweaker", networks)[1]

        assert loras.misfit(inside, "krea2") == ""
        assert loras.misfit(inside, "moss") != ""

    def test_the_card_says_whose_it_is_before_the_folders(self, presets, networks, folder):
        presets.set_rules("krea", "lora", [folders.Rule(str(folder / "styles"), True)])
        entry = card(networks, "realism", **{"sd version": "krea"})

        assert loras.misfit(entry, "krea2") == ""

    def test_with_the_panels_folders_off_they_say_nothing(self, presets, networks, folder,
                                                          monkeypatch):
        presets.set_rules("krea", "lora", [folders.Rule(str(folder / "styles"), True)])
        monkeypatch.setattr(shared.opts, "model_chain_lora_folder_filter_enabled", False,
                            raising=False)
        outside = loras.resolve("realism", networks)[1]

        assert loras.misfit(outside, "krea2") == ""

    def test_folders_assigned_to_a_named_preset_are_its_architectures(self, presets, networks, folder,
                                                                      monkeypatch):
        """Forge Neo 2.34's presets have names of their own (``Krea-2-Turbo``)."""
        monkeypatch.setitem(sys.modules, "modules_forge.main_entry", types.SimpleNamespace(
            ALL_PRESETS={"Krea-2-Turbo": types.SimpleNamespace(arch="krea")}))
        presets.set_rules("Krea-2-Turbo", "lora", [folders.Rule(str(folder / "styles"), True)])
        inside = loras.resolve("detail tweaker", networks)[1]

        assert loras.misfit(inside, "krea2") == ""
        assert loras.misfit(inside, "moss") == "it is in the LoRA folders the Krea-2-Turbo preset shows"
        assert FROM_FOLDERS(inside) == "krea2"

    def test_strict_with_none_assigned_shows_none(self, presets, networks, monkeypatch):
        monkeypatch.setattr(shared.opts, "model_chain_lora_folder_filter_strict", True,
                            raising=False)
        entry = loras.resolve("realism", networks)[1]

        assert loras.misfit(entry, "krea2") == "the krea preset shows no LoRA folders"

    def test_the_panel_reads_the_same_rules_for_the_preset_forge_is_on(self, presets, folder,
                                                                       monkeypatch):
        import mc_extra_networks_filter as panel

        rules = [folders.Rule(str(folder / "styles"), True)]
        presets.set_rules("krea", "lora", rules)
        monkeypatch.setattr(shared.opts, "forge_preset", "krea", raising=False)

        assert panel.active_rules("lora") == panel.rules_for("krea", "lora") == rules
        assert panel.rules_for("moss", "lora") is None


class TestWhatItsFileSays:
    def test_another_macro_familys_model_does_not_fit(self, networks):
        entry = networks.add("meta.safetensors", metadata={"ss_base_model_version": "MOSS Image"})

        assert loras.misfit(entry, "krea2") == "it is a MOSS-Image LoRA"
        assert loras.misfit(entry, "moss") == ""

    def test_send_reads_lora_details_library_and_its_tensors_too(self, networks, monkeypatch):
        entry = loras.resolve("realistic_eyes", networks)[1]
        monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "moss")

        assert loras.misfit(entry, "krea2", "realistic_eyes") == ""
        assert loras.misfit(entry, "krea2", "realistic_eyes", deep=True) == "it is a MOSS-Image LoRA"

        monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "")
        monkeypatch.setattr(loras, "_from_tensors", lambda entry: "moss")

        assert loras.misfit(entry, "krea2", "realistic_eyes", deep=True) == "it is a MOSS-Image LoRA"


# ---------------------------------------------------------------- the list --


class TestTheListHoldsWhatTheMacroLoads:
    def test_only_what_the_families_load(self, cards, folder):
        assert names(loras.listing(cards, [folder], ["krea2"])) == KREA_ONLY
        assert names(loras.listing(cards, [folder], ["moss"])) == MOSS_ONLY
        assert names(loras.listing(cards, [folder], ["krea2", "moss"])) == EVERY
        assert names(loras.listing(cards, [folder])) == EVERY

    def test_for_the_macro_the_message_names(self, key, cards, folder):
        macro("moss.cat", family="moss")

        found = loras.offered(key, "@moss.cat @forge.lora.", networks=cards, roots=[folder])

        assert names(found["loras"]) == MOSS_ONLY
        assert found["for"] == [{"name": "moss.cat", "family": "moss", "label": "MOSS-Image"}]
        assert found["note"] == ""

    def test_else_for_the_thread_s_pin(self, key, cards, folder):
        macro("moss.cat", family="moss")
        mc_plus.set_state(key, pin="moss.cat")

        found = loras.offered(key, "@forge.lora.", networks=cards, roots=[folder])

        assert names(found["loras"]) == MOSS_ONLY

    def test_else_for_the_forge_macro_the_thread_ran_last(self, key, cards, folder):
        macro("moss.cat", family="moss")
        macro("ltx.clip", target="wangp", family="ltx23", kind="video")
        history = ran("moss.cat") + ran("ltx.clip")

        found = loras.offered(key, "@forge.lora.", history, networks=cards, roots=[folder])

        assert names(found["loras"]) == MOSS_ONLY
        assert found["for"][0]["name"] == "moss.cat"

    def test_a_macro_named_comes_before_the_pin_and_the_last_run(self, key, cards, folder):
        macro("moss.cat", family="moss")
        macro("krea.photo")
        mc_plus.set_state(key, pin="moss.cat")

        found = loras.offered(key, "@krea.photo @forge.lora.", ran("moss.cat"), networks=cards,
                              roots=[folder])

        assert names(found["loras"]) == KREA_ONLY

    def test_two_macros_named_offer_what_either_loads(self, key, cards, folder):
        macro("moss.cat", family="moss")
        macro("krea.photo")

        found = loras.offered(key, "@krea.photo and @moss.cat @forge.lora.", networks=cards,
                              roots=[folder])

        assert names(found["loras"]) == EVERY
        assert [one["name"] for one in found["for"]] == ["krea.photo", "moss.cat"]

    def test_with_no_forge_macro_to_go_to_there_is_none_and_why(self, key, cards, folder):
        assert loras.offered(key, "@forge.lora.", networks=cards, roots=[folder]) == {
            "loras": [], "for": [], "note": NO_MACRO}

    def test_a_wangp_macro_named_alone_is_none_either(self, key, cards, folder):
        macro("ltx.clip", target="wangp", family="ltx23", kind="video")

        found = loras.offered(key, "@ltx.clip @forge.lora.", networks=cards, roots=[folder])

        assert found["loras"] == [] and found["for"] == []
        assert found["note"].startswith("@forge.lora adds a LoRA to a Forge macro, and @ltx.clip "
                                        "makes its videos in WanGP")

    def test_a_lora_s_name_is_never_a_macro_s(self, key, cards, folder):
        macro("krea.photo")

        found = loras.offered(key, "@forge.lora.krea.photo", networks=cards, roots=[folder])

        assert found["note"] == NO_MACRO

    def test_a_macro_of_an_object_the_message_names_is_one(self, key, cards, folder, monkeypatch):
        """2026-12-12: "temp macro being planned"."""
        import mc_plus_objects

        asked = []

        def planned(key, text, history=(), uploads=()):
            asked.append(text)
            return [{"name": "object.info.cary.png", "target": "txt2img", "family": "moss"}]

        monkeypatch.setattr(mc_plus_objects, "planned_macros", planned)

        found = loras.offered(key, "@object.info.cary.png @forge.lora.realism", networks=cards,
                              roots=[folder])

        assert names(found["loras"]) == MOSS_ONLY
        assert found["for"] == [{"name": "object.info.cary.png", "family": "moss",
                                 "label": "MOSS-Image"}]
        assert asked == ["@object.info.cary.png "], "read without the LoRA being typed"

    def test_the_folders_of_the_macro_s_preset_decide_the_list(self, key, presets, networks,
                                                                folder):
        presets.set_rules("krea", "lora", [folders.Rule(str(folder / "styles"), True)])
        macro("krea.photo")

        found = loras.offered(key, "@krea.photo @forge.lora.", networks=networks, roots=[folder])

        assert names(found["loras"]) == ["detail tweaker.safetensors"]


class TestSendRefusesWhatTheListLeavesOut:
    def test_a_lora_outside_the_presets_folders(self, key, presets, networks, folder):
        presets.set_rules("krea", "lora", [folders.Rule(str(folder / "styles"), True)])
        photo = macro("krea.photo")

        with pytest.raises(loras.LoraRefused) as caught:
            loras.plan(key, "@krea.photo @forge.lora.realism", named_records=[photo],
                       networks=networks)

        assert str(caught.value) == ('"realism.safetensors" cannot go to @krea.photo, which makes '
                                     "its pictures with Krea 2: it is not in the LoRA folders the "
                                     "krea preset shows.")

    def test_one_in_them_goes(self, key, presets, networks, folder):
        presets.set_rules("krea", "lora", [folders.Rule(str(folder / "styles"), True)])
        photo = macro("krea.photo")

        found = loras.plan(key, '@krea.photo @forge.lora."detail tweaker".safetensors',
                           named_records=[photo], networks=networks)

        assert [one["file"] for one in found] == ["detail tweaker.safetensors"]


# --------------------------------------------------------------- the route --


class TestTheRoute:
    def test_it_lists_for_the_thread_and_the_message(self, key, cards):
        macro("krea.photo")

        status, answer = api.loras({"character": "Ada", "thread": "t1",
                                    "text": "@krea.photo @forge.lora."})

        assert status == 200
        assert names(answer["loras"]) == KREA_ONLY
        assert answer["for"] == [{"name": "krea.photo", "family": "krea2", "label": "Krea 2"}]
        assert answer["note"] == "" and answer["default"] == 0.5

    def test_with_no_macro_to_go_to_it_says_why(self, key, cards):
        status, answer = api.loras({"character": "Ada", "thread": "t1", "text": "@forge.lora."})

        assert status == 200 and answer["loras"] == [] and answer["note"] == NO_MACRO

    def test_it_reads_the_thread_the_message_is_written_in(self, key, cards, monkeypatch):
        import mc_llm_conversation_store as store_module

        macro("moss.cat", family="moss")
        monkeypatch.setattr(store_module, "read", lambda store, wanted: (
            type("Conversation", (), {"messages": ran("moss.cat")})(), None))

        status, answer = api.loras({"character": "Ada", "thread": "t1", "text": "@forge.lora."})

        assert names(answer["loras"]) == MOSS_ONLY

    def test_with_no_thread_it_is_refused(self):
        status, answer = api.loras({})

        assert status == 400 and answer["error"]["message"] == "Which conversation?"

    def test_the_message_s_uploads_are_read_where_they_are_staged(self):
        import mc_llm_attachment_staging as staging
        from test_plus_objects import png

        staged = staging.stage(png(), "cary.png")
        assert staged.ready

        found = api._staged_uploads([staged.token, "not-a-token"])

        assert [one.token for one in found] == [staged.token]
        assert staging.resolve(staged.token) is staged, "kept where it is"
        assert [one.token for one in api._staged_uploads(staged.token)] == [staged.token]
        staging.discard(staged.token)

    def test_a_macro_of_an_upload_the_message_names_is_read_from_the_upload(
            self, key, cards, monkeypatch, tmp_path):
        """"temp macro being planned": the message's own attachment, by the token the page
        sends for it, before it is sent."""
        import mc_llm_attachment_staging as staging
        import mc_lora_viewer
        from test_plus_attached import png
        from test_plus_objects import INFOTEXT, Checkpoints, infotext_of

        # The checkpoint the picture was made with, read as MOSS-Image's; the LoRAs listed
        # are still the test's own.
        listed = mc_lora_viewer.forge_networks, mc_lora_viewer.resolve
        Checkpoints(monkeypatch, tmp_path, family="moss")
        monkeypatch.setattr(mc_lora_viewer, "forge_networks", listed[0])
        monkeypatch.setattr(mc_lora_viewer, "resolve", listed[1])
        infotext_of(monkeypatch)
        staged = staging.stage(png(INFOTEXT), "photo.png")
        assert staged.ready and staged.info == "forge"
        try:
            status, answer = api.loras({"character": "Ada", "thread": "t1",
                                        "text": "@object.info.attach.photo.png @forge.lora.",
                                        "tokens": [staged.token]})
        finally:
            staging.discard(staged.token)

        assert status == 200 and answer["note"] == ""
        assert answer["for"] == [{"name": "object.info.attach.photo.png", "family": "moss",
                                  "label": "MOSS-Image"}]
        assert names(answer["loras"]) == MOSS_ONLY

    def test_an_upload_that_failed_or_is_not_one_is_not_read(self):
        import mc_llm_attachment_staging as staging

        failed = staging.stage(b"\x89PNG\r\n\x1a\nnot a picture", "photo.png")
        assert not failed.ready
        try:
            assert api._staged_uploads([failed.token, "", None]) == []
        finally:
            staging.discard(failed.token)

    def test_a_message_s_uploads_are_read_sixteen_at_most(self, monkeypatch):
        import mc_llm_attachment_staging as staging

        read = []
        ready = types.SimpleNamespace(ready=True)
        monkeypatch.setattr(staging, "resolve", lambda token: read.append(token) or ready)

        found = api._staged_uploads([f"t{n}" for n in range(20)])

        assert len(found) == 16 and read == [f"t{n}" for n in range(16)]

    def test_on_fastapi_the_page_asks_with_its_message(self, key, cards):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import mc_llm_conversation_api as conversation

        macro("krea.photo")
        app = fastapi.FastAPI()
        assert api.install(None, app) is True
        client = testclient.TestClient(app)
        headers = {conversation.HEADER: conversation.session_token()}

        assert client.post(api.LORAS_ROUTE, json={}).status_code == 401
        answered = client.post(api.LORAS_ROUTE, headers=headers,
                               json={"character": "Ada", "thread": "t1",
                                     "text": "@krea.photo @forge.lora."})

        assert answered.status_code == 200
        assert names(answered.json()["loras"]) == KREA_ONLY
        read = client.get(api.LORAS_ROUTE, headers=headers,
                          params={"character": "Ada", "thread": "t1"})
        assert read.status_code == 200 and read.json()["note"] == NO_MACRO
