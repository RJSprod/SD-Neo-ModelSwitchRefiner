""".new in the conversation itself: the user's two cases, through Send, Forge's runs and
the page's save of a message that saves (``mc_plus_api.save_message``), and what Send and
an edit refuse.

2026-12-12, the user's words: "what if I want to take a macro from an uploaded attached
image and add a lora all in the same prompt? Or I load a macro from an image, and in
another prompt, I add a LoRa, and I want to save that save the current setup that's
running as a brand new macro."

The real conversation service, store and job runner; the model and Forge are stand-ins
(test_plus_conversation, test_plus_jobs, test_plus_objects).
"""

from __future__ import annotations

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_conversation_service as service
import mc_plus_api as api
import mc_plus_jobs as jobs
import mc_plus_loras as loras
import mc_plus_macros as macros
import mc_plus_objects as objects
from test_plus_attached import png
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    store, thread)
from test_plus_jobs import Forge
from test_plus_loras import Networks
from test_plus_objects import INFOTEXT, Checkpoints, Generate, infotext_of

CALL = '<macro name="object.info.attach.photo.png">a cat in the snow</macro>'


@pytest.fixture
def forge(monkeypatch, store):
    import mc_lora_viewer

    Checkpoints(monkeypatch, store, loras=("Fur", "detail", "realism"))
    Generate(monkeypatch)
    infotext_of(monkeypatch)
    where = store / "Lora"
    where.mkdir()
    found = Networks(where, ["Fur.safetensors", "detail.safetensors", "realism.safetensors"])
    monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: found)
    monkeypatch.setattr(loras, "_roots", lambda: [where])
    monkeypatch.setattr(loras, "_from_folders", lambda entry: "")
    monkeypatch.setattr(loras, "_from_library", lambda entry, stem: "")
    monkeypatch.setattr(loras, "_panel_rules", lambda preset: None)
    monkeypatch.setattr(loras, "_held_by_another_preset", lambda entry, preset: "")
    return Forge(monkeypatch)


def save(conversation, text, tokens=()):
    return api.save_message({"character": "Ada", "thread": key_of(conversation).thread_id,
                             "text": text, "tokens": list(tokens)})


def run_newest(forge):
    jobs._work(jobs._next("forge"))
    return forge.prepared[-1]


def submitted(conversation, text, operation_id="op-9", **extra):
    from test_conversation_service import envelope

    return service.submit(envelope("send", current(conversation), payload=dict({"text": text}, **extra),
                                   operation_id=operation_id))


class TestTheUsersTwoCases:
    def test_a_picture_uploaded_with_a_lora_all_in_one_message(self, plus, forge):
        # "take a macro from an uploaded attached image and add a lora all in the same prompt"
        staged = staging.stage(png(INFOTEXT), "photo.png")
        before = len(current(plus).messages)
        status, answer = save(plus, "@object.info.attach.photo.png.new.krea.cats "
                                    "@forge.lora.detail.safetensors@0.6", [staged.token])
        assert status == 200, answer
        assert answer["saved"] == ["krea.cats"] and answer["used"] == [staged.token]
        assert answer["said"] == ("Saved @krea.cats, a new macro of photo.png: 2 LoRAs "
                                  "(Fur 0.7, detail 0.6).")
        assert macros.get("krea.cats")["loras"] == [{"name": "Fur", "weight": 0.7},
                                                    {"name": "detail", "weight": 0.6}]
        # Nothing was sent: the thread is as it was, and keeps no macro of the picture.
        assert len(current(plus).messages) == before
        assert objects.temporary(key_of(plus), "object.info.attach.photo.png") is None

    def test_loaded_then_a_lora_added_then_what_runs_saved_as_a_new_macro(self, plus, monkeypatch,
                                                                          forge):
        # "I load a macro from an image, and in another prompt, I add a LoRa, and I want to
        # save ... the current setup that's running as a brand new macro."
        Model(monkeypatch, reply=CALL)
        send(plus, "make one like @object.info.attach.photo.png", "op-1", attachment=png(INFOTEXT))
        assert run_newest(forge)["loras"] == [{"name": "Fur", "weight": 0.7}]
        send(plus, "again, with @forge.lora.detail.safetensors@0.6", "op-2")
        assert run_newest(forge)["loras"] == [{"name": "Fur", "weight": 0.7},
                                              {"name": "detail", "weight": 0.6}]
        status, answer = save(plus, "@object.info.attach.photo.png.new.krea.cats")
        assert status == 200, answer
        made = macros.get("krea.cats")
        assert made["loras"] == [{"name": "Fur", "weight": 0.7}, {"name": "detail", "weight": 0.6}]
        assert made["prompt"]["own"] == "a cat"
        # A macro of yours now: named in another message, it runs as it was saved.
        Model(monkeypatch, reply='<macro name="krea.cats">a cat on a roof</macro>')
        send(plus, "one more with @krea.cats", "op-3")
        ran = run_newest(forge)
        assert ran["loras"] == [{"name": "Fur", "weight": 0.7}, {"name": "detail", "weight": 0.6}]
        assert ran["checkpoint"] == "krea2_dev.safetensors [abc123]"

    def test_a_macro_of_yours_with_a_lora_added_saved_as_another(self, plus, monkeypatch, forge):
        macro("krea.photo", loras=[{"name": "realism", "weight": 1.0}])
        Model(monkeypatch, reply='<macro name="krea.photo">a cat</macro>')
        send(plus, "@krea.photo @forge.lora.detail.safetensors@0.3", "op-1")
        run_newest(forge)
        status, answer = save(plus, "@krea.photo.new.krea.photo2")
        assert status == 200, answer
        assert macros.get("krea.photo2")["loras"] == [{"name": "realism", "weight": 1.0},
                                                      {"name": "detail", "weight": 0.3}]
        # The macro it came from is as it was, and the thread goes on adding to it.
        assert macros.get("krea.photo")["loras"] == [{"name": "realism", "weight": 1.0}]
        send(plus, "another", "op-2")
        assert run_newest(forge)["loras"] == [{"name": "realism", "weight": 1.0},
                                              {"name": "detail", "weight": 0.3}]


    def test_what_the_last_run_here_fixed_is_saved(self, plus, monkeypatch, forge):
        # As .update saves it: the run, not the macro as it is.
        from test_plus_jobs import SHEET

        macro("krea.photo", sheet=SHEET)
        Model(monkeypatch, reply='<macro name="krea.photo" seed="1234">a cat</macro>')
        send(plus, "@krea.photo a cat with seed 1234", "op-1")
        run_newest(forge)
        status, answer = save(plus, "@krea.photo.new.krea.fixed")
        assert status == 200, answer
        assert macros.get("krea.fixed")["saved"].get("seed") == 1234
        assert "seed 1234" in answer["said"]

    def test_a_picture_attached_earlier_and_never_named(self, plus, monkeypatch, forge):
        Model(monkeypatch)
        send(plus, "a photo of mine", "op-1", attachment=png(INFOTEXT))
        status, answer = save(plus, "@object.info.attach.photo.png.new.krea.mine")
        assert status == 200, answer
        assert answer["used"] == []
        assert macros.get("krea.mine")["prompt"]["own"] == "a cat"


class TestWhatTheRouteAnswers:
    def test_words_that_save_nothing_are_said_so_for_the_page_to_send(self, plus, forge):
        status, answer = save(plus, "@weather.new.season")
        assert status == 404 and answer["error"]["code"] == "unknown_macro"

    def test_a_refusal_is_said_and_nothing_is_saved(self, plus, forge):
        macro("krea.photo")
        status, answer = save(plus, "@krea.photo.new.krea.photo")
        assert status == 409
        assert answer["error"]["message"] == (
            "There is already a macro called @krea.photo: send this again to replace it, or "
            "give the new one another name.")
        assert answer["error"]["code"] == "taken"

    def test_with_more_words_the_route_refuses_it_too(self, plus, forge):
        macro("krea.photo")
        status, answer = save(plus, "@krea.photo.new.x and a cat")
        assert status == 409 and "send it alone in its message" in answer["error"]["message"]
        assert macros.get("x") is None

    def test_the_route_is_registered(self):
        assert api.SAVE_MESSAGE_ROUTE in api.ROUTES


class TestSendAndAnEditRefuseIt:
    def test_among_other_words_send_refuses_it_in_the_status_lines_sentence(self, plus, monkeypatch,
                                                                            forge):
        macro("krea.photo")
        Model(monkeypatch)
        outcome = submitted(plus, "@krea.photo.new.krea.cats and make a cat")
        assert outcome["ok"] is False
        assert outcome["error"]["message"] == (
            "@krea.photo.new.krea.cats saves a new macro and sends nothing to the model: send it "
            "alone in its message -- with @forge.lora, if the new macro is to have a LoRA.")
        assert macros.get("krea.cats") is None

    def test_a_pictures_new_among_words_too(self, plus, monkeypatch, forge):
        Model(monkeypatch)
        outcome = submitted(plus, "@object.info.attach.photo.png.new and a dog")
        assert outcome["ok"] is False
        assert outcome["error"]["message"].startswith("@object.info.attach.photo.png.new saves a new "
                                                      "macro")

    def test_words_that_name_no_macro_go_as_they_were_typed(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "the @weather.new season is here")
        assert model.last_user() == "the @weather.new season is here"

    def test_in_a_thread_turned_off_by_hand_it_is_words(self, thread, monkeypatch, forge):
        import mc_plus
        from test_plus_conversation import key_of as key_for

        macro("krea.photo")
        model = Model(monkeypatch)
        mc_plus.set_state(key_for(thread), on=False)
        send(thread, "make @krea.photo.new a cat")
        assert model.last_user() == "make @krea.photo.new a cat"
        assert macros.get("krea.photo.new") is None

    def test_an_edit_to_one_with_more_words_is_refused(self, plus, monkeypatch, forge):
        from test_conversation_service import envelope

        macro("krea.photo")
        Model(monkeypatch, reply='<macro name="krea.photo">a cat</macro>')
        send(plus, "@krea.photo a cat", "op-1")
        conversation = current(plus)
        index = [at for at, message in enumerate(conversation.messages) if message.role == "user"][-1]
        outcome = service.submit(envelope("resend_from_user", conversation, index=index,
                                          payload={"text": "@krea.photo.new.x and a dog"},
                                          operation_id="op-2"))
        assert outcome["ok"] is False
        assert "saves a new macro and sends nothing to the model" in outcome["error"]["message"]
