"""``@forge.lora`` and ``@NAME.update`` in the conversation itself: what a message keeps,
what the model reads, what a reply's macros run with, what Send refuses, and saving a
macro from the conversation.

The real conversation service, store and job runner; the model, Forge and Forge's LoRA
registry are stand-ins (test_plus_conversation, test_plus_jobs, test_plus_loras).

2026-12-11, the user's words: "create an image with @krea.photo with
@forge.lora.realism.safetensor @-0.5 strength ... This should remain applied just that
same way to the macro, until i decide to name the macro again by name in the
conversation ... I would just need to say, something like "lets try again with
@krea.photo" ... If i type "@krea.photo.update" that should update the macro to the last
run. In this scenario, 4 lora values added to or overwriting existing lora values."
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_service as service
import mc_plus
import mc_plus_api as api
import mc_plus_jobs as jobs
import mc_plus_loras as loras
import mc_plus_macros as macros
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    store, thread)
from test_plus_jobs import Forge
from test_plus_loras import Networks, card

CALL = '<macro name="krea.photo">a cat</macro>'


@pytest.fixture(autouse=True)
def networks(store, monkeypatch):
    import mc_lora_viewer

    folder = store / "Lora"
    folder.mkdir()
    found = Networks(folder, ["realism.safetensors", "detail.safetensors", "moss_skin.safetensors"])
    monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: found)
    monkeypatch.setattr(loras, "_roots", lambda: [folder])
    monkeypatch.setattr(loras, "_from_folders", lambda entry: "")
    monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "")
    monkeypatch.setattr(loras, "_panel_rules", lambda preset: None)
    monkeypatch.setattr(loras, "_held_by_another_preset", lambda entry, preset: "")
    return found


@pytest.fixture
def photo():
    return macro("krea.photo", loras=[{"name": "base", "weight": 1.0}])


def you(conversation):
    return [message for message in current(conversation).messages if message.role == "user"][-1]


def submitted(conversation, text, operation_id="op-9", **extra):
    from test_conversation_service import envelope

    return service.submit(envelope("send", current(conversation),
                                   payload=dict({"text": text}, **extra), operation_id=operation_id))


def newest_job(conversation):
    key = key_of(conversation)
    mine = [job for job in jobs._jobs.values() if job["thread_id"] == key.thread_id]
    return max(mine, key=lambda job: job["created"])


def run_newest(forge):
    jobs._work(jobs._next("forge"))
    return forge.prepared[-1]


class TestTheUsersExample:
    def test_the_lora_goes_with_the_macro_at_the_strength_written(self, plus, photo, monkeypatch):
        model = Model(monkeypatch, reply=CALL)
        forge = Forge(monkeypatch)
        send(plus, "create an image with @krea.photo with @forge.lora.realism.safetensor @-0.5 "
                   "strength")
        assert you(plus).loras == [{"name": "realism", "file": "realism.safetensors", "weight": -0.5,
                                    "macro": "krea.photo", "macro_id": photo["id"]}]
        # Kept as typed; the model reads what it did.
        assert you(plus).text.endswith("@forge.lora.realism.safetensor @-0.5 strength")
        # (A named macro's guide follows the message.)
        assert model.last_user().startswith(
            "create an image with @krea.photo with [LoRA realism.safetensors at -0.5, added to "
            "@krea.photo for this conversation] strength\n")
        assert loras.NOTE in model.system
        job = newest_job(plus)
        assert job["thread_loras"] == [{"name": "realism", "file": "realism.safetensors",
                                        "weight": -0.5}]
        assert run_newest(forge)["loras"] == [{"name": "base", "weight": 1.0},
                                              {"name": "realism", "weight": -0.5}]

    def test_it_stays_with_the_macro_until_the_macro_is_named_again(self, plus, photo, monkeypatch):
        Model(monkeypatch, reply=CALL)
        forge = Forge(monkeypatch)
        send(plus, "@krea.photo @forge.lora.realism @-0.5", "op-1")
        run_newest(forge)
        send(plus, "now a dog", "op-2")
        assert run_newest(forge)["loras"] == [{"name": "base", "weight": 1.0},
                                              {"name": "realism", "weight": -0.5}]
        # "lets try again with @krea.photo": the macro as it is saved.
        send(plus, "lets try again with @krea.photo", "op-3")
        assert newest_job(plus)["thread_loras"] == []
        assert run_newest(forge)["loras"] == [{"name": "base", "weight": 1.0}]

    def test_a_lora_it_has_takes_the_strength_given_where_it_stands(self, plus, monkeypatch):
        macro("krea.photo", loras=[{"name": "realism", "weight": 1.0}, {"name": "base", "weight": 0.4}])
        Model(monkeypatch, reply=CALL)
        forge = Forge(monkeypatch)
        send(plus, "@krea.photo @forge.lora.realism @0.2 @forge.lora.detail")
        assert run_newest(forge)["loras"] == [{"name": "realism", "weight": 0.2},
                                              {"name": "base", "weight": 0.4},
                                              {"name": "detail", "weight": 0.5}]

    def test_with_no_macro_named_it_goes_to_the_last_one_the_thread_ran(self, plus, photo, monkeypatch):
        Model(monkeypatch, reply=CALL)
        send(plus, "@krea.photo a cat", "op-1")
        send(plus, "add @forge.lora.detail @0.7", "op-2")
        assert [(one["name"], one["macro"], one["weight"]) for one in you(plus).loras] == [
            ("detail", "krea.photo", 0.7)]

    def test_with_no_macro_named_the_threads_pin_comes_before_its_last_run(
            self, plus, photo, monkeypatch):
        macro("krea.other")
        Model(monkeypatch, reply='<macro name="krea.other">a dog</macro>')
        send(plus, "@krea.other a dog", "op-1")
        mc_plus.set_state(key_of(plus), pin="krea.photo")
        send(plus, "add @forge.lora.detail @0.7", "op-2")
        assert [(one["name"], one["macro"], one["weight"]) for one in you(plus).loras] == [
            ("detail", "krea.photo", 0.7)]

    def test_an_objects_macro_named_in_the_message_takes_its_loras(self, plus, monkeypatch, store,
                                                                   networks):
        import mc_lora_viewer
        from test_plus_attached import png as picture
        from test_plus_objects import INFOTEXT, Checkpoints, Generate, infotext_of

        Checkpoints(monkeypatch, store)
        # (The object's own LoRAs are Checkpoints' stand-in; Forge's list is this file's.)
        monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: networks)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        Model(monkeypatch)
        send(plus, "again @object.info.attach.photo.png with @forge.lora.detail @0.7",
             attachment=picture(INFOTEXT))
        assert [(one["name"], one["macro"], one["weight"]) for one in you(plus).loras] == [
            ("detail", "object.info.attach.photo.png", 0.7)]

    def test_with_its_cards_preferred_weight_when_none_is_given(self, plus, photo, monkeypatch,
                                                                networks):
        card(networks, "detail", **{"preferred weight": 0.65})
        Model(monkeypatch, reply=CALL)
        send(plus, "@krea.photo @forge.lora.detail.safetensors")
        assert you(plus).loras[0]["weight"] == 0.65


class TestRefusedAtSend:
    @pytest.mark.parametrize("text, said", [
        ("@krea.photo @forge.lora.nowhere.safetensors", 'Forge has no LoRA named "nowhere.safetensors"'),
        ("@krea.photo @forge.lora.", "Choose a LoRA after @forge.lora."),
        ("@forge.lora.realism", "Name the macro the LoRA is for, such as @krea.photo"),
        ("@krea.photo @forge.lora.realism @12", "a LoRA's strength is from -10 to 10.")])
    def test_what_cannot_go_is_said_and_nothing_is_kept(self, plus, photo, monkeypatch, text, said):
        Model(monkeypatch)
        outcome = submitted(plus, text)
        assert outcome["ok"] is False and said in outcome["error"]["message"]
        assert [message.text for message in current(plus).messages] == ["hello", "hello to you"]

    def test_a_krea_lora_for_a_moss_macro_is_refused(self, plus, monkeypatch, networks):
        # "I cannot load a krea lora for moss for instance."
        macro("moss.cat", family="moss")
        card(networks, "realism", **{"sd version": "krea"})
        Model(monkeypatch)
        outcome = submitted(plus, "@moss.cat @forge.lora.realism.safetensors")
        assert outcome["ok"] is False
        assert outcome["error"]["message"] == (
            '"realism.safetensors" cannot go to @moss.cat, which makes its pictures with '
            "MOSS-Image: its card's Preset is krea.")

    def test_an_update_with_more_words_is_refused_and_one_naming_no_macro_is_words(
            self, plus, photo, monkeypatch):
        model = Model(monkeypatch)
        outcome = submitted(plus, "@krea.photo.update and make another")
        assert outcome["ok"] is False
        assert outcome["error"]["message"] == ("@krea.photo.update saves the macro's last run "
                                               "into it and sends nothing to the model: "
                                               "send it alone in its message.")
        send(plus, "the @weather.update is sunny")
        assert model.last_user() == "the @weather.update is sunny"

    def test_elsewhere_a_message_goes_as_it_was_typed(self, thread, photo, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@forge.lora.realism @0.5 is a name")
        assert model.last_user() == "@forge.lora.realism @0.5 is a name"
        assert you(thread).loras == []

    def test_elsewhere_an_update_with_more_words_goes_as_it_was_typed(self, thread, photo,
                                                                       monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@krea.photo.update and make another")
        assert model.last_user() == "@krea.photo.update and make another"
        assert not mc_plus.is_plus(key_of(thread))


class TestSavingTheMacro:
    def save(self, conversation, name):
        return api.lora_save({"character": "Ada", "thread": key_of(conversation).thread_id,
                              "name": name})

    def test_update_saves_the_last_runs_loras_into_the_macro(self, plus, photo, monkeypatch):
        Model(monkeypatch, reply=CALL)
        forge = Forge(monkeypatch)
        send(plus, "@krea.photo @forge.lora.realism @-0.5 @forge.lora.detail @0.8", "op-1")
        run_newest(forge)
        status, answer = self.save(plus, "krea.photo.update")
        assert status == 200
        assert answer["said"] == ("@krea.photo keeps 3 LoRAs now: base 1, realism -0.5, "
                                  "detail 0.8.")
        assert macros.get("krea.photo")["loras"] == [{"name": "base", "weight": 1.0},
                                                     {"name": "realism", "weight": -0.5},
                                                     {"name": "detail", "weight": 0.8}]
        # The thread's additions are spent: the next run is the macro as saved, once.
        send(plus, "another", "op-2")
        assert newest_job(plus)["thread_loras"] == []
        assert run_newest(forge)["loras"] == macros.get("krea.photo")["loras"]

    def test_a_name_that_is_no_macro_is_said_so_with_its_code(self, plus, monkeypatch):
        status, answer = self.save(plus, "weather.update")
        assert status == 404 and answer["error"]["code"] == "unknown_macro"

    def test_a_macro_that_has_not_run_has_nothing_to_save(self, plus, photo):
        status, answer = self.save(plus, "krea.photo")
        assert status == 409 and "has not run in this conversation" in answer["error"]["message"]


class TestTheRoutes:
    def test_the_list_has_every_lora_with_its_small_pictures_address(self, plus, photo, networks):
        status, answer = api.loras({"character": "Ada", "thread": key_of(plus).thread_id,
                                    "text": "@krea.photo @forge.lora."})
        assert status == 200 and answer["default"] == 0.5
        assert [row["name"] for row in answer["loras"]] == ["detail.safetensors", "moss_skin.safetensors",
                                                           "realism.safetensors"]
        assert answer["loras"][2]["url"] == api.LORA_PICTURE_ROUTE + "?name=realism.safetensors"

    def test_a_lora_with_no_picture_has_none(self, monkeypatch):
        import mc_lora_details

        monkeypatch.setattr(mc_lora_details, "gather", lambda *a, **k: {})
        assert api.lora_picture("realism.safetensors") is None

    def test_the_routes_are_registered(self):
        for path in (api.LORAS_ROUTE, api.LORA_PICTURE_ROUTE, api.LORA_SAVE_ROUTE, api.ATTACHED_ROUTE):
            assert path in api.ROUTES


class TestAnEditedMessage:
    def test_its_new_words_add_their_own_loras(self, plus, photo, monkeypatch):
        from test_conversation_service import envelope

        Model(monkeypatch, reply=CALL)
        send(plus, "@krea.photo a cat", "op-1")
        conversation = current(plus)
        index = [at for at, message in enumerate(conversation.messages) if message.role == "user"][-1]
        outcome = service.submit(envelope("resend_from_user", conversation, index=index,
                                          payload={"text": "@krea.photo a cat @forge.lora.detail @0.3"},
                                          operation_id="op-2"))
        assert outcome["ok"], outcome
        import mc_llm_conversation_ops as ops

        assert ops.drain(timeout=10)
        made = service.chats().load("Ada", outcome["resulting_conversation"]["thread_id"])
        edited = [message for message in made.messages if message.role == "user"][-1]
        assert [(one["name"], one["weight"]) for one in edited.loras] == [("detail", 0.3)]
        assert mc_plus.is_plus(key_of(made))

    def test_an_edit_to_an_update_with_more_words_is_refused(self, plus, photo, monkeypatch):
        from test_conversation_service import envelope

        Model(monkeypatch, reply=CALL)
        send(plus, "@krea.photo a cat", "op-1")
        conversation = current(plus)
        index = [at for at, message in enumerate(conversation.messages) if message.role == "user"][-1]
        outcome = service.submit(envelope("resend_from_user", conversation, index=index,
                                          payload={"text": "@krea.photo.update and a dog"},
                                          operation_id="op-2"))
        assert outcome["ok"] is False
        assert outcome["error"]["message"] == ("@krea.photo.update saves the macro's last run "
                                               "into it and sends nothing to the model: "
                                               "send it alone in its message.")


class TestAModelNamedForALora:
    """2026-12-27: "override whatever I'm prompting in to build a new prompt by referencing a
    checkpoint that is not the current"."""

    def test_the_other_models_macro_makes_it_though_the_reply_called_nothing(
            self, plus, photo, networks, monkeypatch):
        skin = macro("moss.cat", family="moss")
        card(networks, "moss_skin", **{"sd version": "moss"})
        Model(monkeypatch, reply=CALL)
        forge = Forge(monkeypatch)
        send(plus, "@krea.photo a cat", "op-1")
        run_newest(forge)

        Model(monkeypatch, reply="Here you go.")
        send(plus, "a cat at dusk @.moss.moss_skin @0.7", "op-2")

        assert you(plus).loras == [{"name": "moss_skin", "file": "moss_skin.safetensors", "weight": 0.7,
                                    "macro": "moss.cat", "macro_id": skin["id"]}]
        job = newest_job(plus)
        assert job["macro"] == "moss.cat"
        assert job["thread_loras"] == [{"name": "moss_skin", "file": "moss_skin.safetensors",
                                        "weight": 0.7}]

    def test_the_short_form_reads_the_thread_for_the_macro_it_ran_last(self, plus, photo, monkeypatch):
        Model(monkeypatch, reply=CALL)
        send(plus, "@krea.photo a cat", "op-1")
        send(plus, "more @.detail @0.7", "op-2")
        assert [(one["name"], one["macro"]) for one in you(plus).loras] == [("detail", "krea.photo")]

    def test_of_two_macros_of_the_model_the_one_this_thread_ran(self, plus, photo, networks, monkeypatch):
        import mc_plus_history

        macro("moss.cat", family="moss"), macro("moss.dog", family="moss")
        card(networks, "moss_skin", **{"sd version": "moss"})
        Model(monkeypatch, reply='<macro name="moss.cat">a cat</macro>')
        send(plus, "@moss.cat a cat", "op-1")
        mc_plus_history.clear()
        send(plus, "again @.moss.moss_skin", "op-2")
        assert [one["macro"] for one in you(plus).loras] == ["moss.cat"]
