"""Conversation+'s settings: one set a character, for every Conversation+ thread of it (docs/28 §44).

2026-12-12: "There's no setting available to set the generation settings in Conversation+
mode right now ... I want this to be a very lightweight version of the conversation
button we currently have in the conversation mode. Less options, just the important
ones ... the simple ones, not the stuff with penalties. Just the simple stuff like top K
and temperature and response token length. in conversation+ mode, I want these settings
to be separate from the Regular conversation mode. I want my characters to be consistent
across all the conversation+ conversations."

So a Conversation+ thread -- and the character's Learn conversation -- has no settings of
its own: its character's are its (``plus-generation.json``), over the model's defaults as
a thread's are; LLM Studio's threads keep theirs, and neither reaches the other. Settings
in the room shows Temperature, Top-k, Top-p, Reply length and, for a model that thinks,
Thinking.

The real conversation service and store; the model is a stand-in.
"""

from __future__ import annotations

import json
import logging

import pytest

import mc_llm_generation as generation
import mc_plus
import mc_plus_api as api
import mc_plus_learn
from test_plus_conversation import (Model, chats, key_of, plus, send, store,  # noqa: F401
                                    thread)

THINKER = generation.Model(key="qwen4exp:qwen4 27b", name="Qwen4 27B", architecture="qwen4exp")
"""A model a thread may think on (mc_llm_thinking)."""


@pytest.fixture
def lines():
    """The ``model_chain`` logger's lines, without the time it stamps after its name."""
    logger = logging.getLogger("model_chain")
    kept = []

    class Keep(logging.Handler):
        def emit(self, record):
            kept.append(record.getMessage().split("]: ", 1)[-1])

    handler = Keep(level=logging.INFO)
    was = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(was)


@pytest.fixture
def no_model(monkeypatch):
    """LLM Studio set to run nothing the defaults know."""
    monkeypatch.setattr(generation, "current", lambda configuration=None: None)


def made(chats, character="Ada", on=True):
    """A new thread of ``character``'s, Conversation+'s when ``on``."""
    from prompt_master.chat.history import ASSISTANT, USER

    found = chats.new(character)
    found.append(USER, "hello")
    found.append(ASSISTANT, "hello to you")
    chats.save(found)
    if on:
        mc_plus.set_state(key_of(found), on=True)
    return found


def kept_on_disk(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TestOneSetACharacter:
    def test_every_conversation_plus_thread_of_a_character_shares_its_settings(self, chats):
        first, second, plain = made(chats), made(chats), made(chats, on=False)

        generation.choose("Ada", first.identifier, "temperature", 1.4)

        assert generation.for_thread("Ada", second.identifier) == {"temperature": 1.4}
        assert generation.for_character("Ada") == {"temperature": 1.4}
        assert generation.for_thread("Ada", plain.identifier) == {}

    def test_a_plain_thread_keeps_its_own_and_never_the_characters(self, chats):
        plus_thread, plain = made(chats), made(chats, on=False)
        generation.choose("Ada", plus_thread.identifier, "temperature", 1.4)

        generation.choose("Ada", plain.identifier, "temperature", 0.3)

        assert generation.for_thread("Ada", plain.identifier) == {"temperature": 0.3}
        assert generation.for_character("Ada") == {"temperature": 1.4}

    def test_each_character_has_its_own(self, chats, store):
        from prompt_master.chat.characters import Character, CharacterStore

        CharacterStore(store / "characters").save(Character(name="Bo", context="a cook"))
        ada, bo = made(chats), made(chats, "Bo")

        generation.choose("Ada", ada.identifier, "top_k", 12)
        generation.choose("Bo", bo.identifier, "top_k", 90)

        assert generation.for_character("Ada") == {"top_k": 12}
        assert generation.for_character("Bo") == {"top_k": 90}

    def test_learns_conversation_is_the_characters_too(self, chats):
        made(chats)
        generation.choose_for_character("Ada", "reply_tokens", 2048)

        assert generation.is_plus_thread("Ada", mc_plus_learn.LEARN_ID)
        assert generation.for_thread("Ada", mc_plus_learn.LEARN_ID) == {"reply_tokens": 2048}

    def test_a_thread_turned_off_is_its_own_again(self, chats):
        found = made(chats)
        generation.choose("Ada", found.identifier, "temperature", 1.4)

        mc_plus.set_state(key_of(found), on=False)

        assert generation.for_thread("Ada", found.identifier) == {}
        assert generation.for_character("Ada") == {"temperature": 1.4}

    def test_nothing_or_no_thread_is_not_a_conversation_plus_thread(self):
        assert not generation.is_plus_thread("", "t1")
        assert not generation.is_plus_thread("Ada", "")
        assert generation.for_character("") == {}


class TestForgettingAndBackToDefaults:
    def test_a_deleted_conversation_plus_thread_keeps_the_characters_settings(self, chats):
        first, second = made(chats), made(chats)
        generation.choose("Ada", first.identifier, "temperature", 1.4)

        generation.forget("Ada", first.identifier)

        assert generation.for_character("Ada") == {"temperature": 1.4}
        assert generation.for_thread("Ada", second.identifier) == {"temperature": 1.4}

    def test_back_to_defaults_from_one_thread_is_the_characters(self, chats):
        first, second, plain = made(chats), made(chats), made(chats, on=False)
        generation.choose("Ada", first.identifier, "temperature", 1.4)
        generation.choose("Ada", plain.identifier, "temperature", 0.3)

        generation.reset("Ada", second.identifier)

        assert generation.for_character("Ada") == {}
        assert generation.for_thread("Ada", first.identifier) == {}
        assert generation.for_thread("Ada", plain.identifier) == {"temperature": 0.3}

    def test_a_value_put_back_to_the_models_own_is_the_characters_no_longer(self, no_model):
        generation.choose_character_value("Ada", "temperature", 1.2)
        assert generation.for_character("Ada") == {"temperature": 1.2}

        generation.choose_character_value("Ada", "temperature", 0.8)

        assert generation.for_character("Ada") == {}

    def test_only_the_simple_ones_are_offered(self, no_model):
        assert generation.PLUS_KEYS == (generation.THINKING_KEY, "temperature", "top_k", "top_p",
                                        "reply_tokens")
        for refused in ("repeat_penalty", "dry_multiplier", "seed", "min_p", ""):
            with pytest.raises(generation.Refused) as refusal:
                generation.choose_character_value("Ada", refused, 1.1)
            assert str(refusal.value) == "That is not one of Conversation+'s settings."
        assert generation.for_character("Ada") == {}

    def test_thinking_is_refused_for_a_model_that_does_not_think(self, no_model):
        with pytest.raises(generation.Refused) as refusal:
            generation.choose_character_value("Ada", generation.THINKING_KEY, "high")
        assert str(refusal.value) == "This model does not think."


class TestTheFile:
    def test_one_file_a_character_beside_the_threads(self, chats, store):
        plus_thread, plain = made(chats), made(chats, on=False)
        generation.choose("Ada", plus_thread.identifier, "temperature", 1.4)
        generation.choose("Ada", plain.identifier, "top_k", 7)

        assert generation.plus_path() == store / "plus-generation.json"
        assert kept_on_disk(generation.plus_path()) == {
            "version": generation.VERSION, "characters": {"Ada": {"temperature": 1.4}}}
        threads = kept_on_disk(generation.path())["threads"]
        assert list(threads.values()) == [{"top_k": 7}]

    def test_the_last_setting_forgotten_takes_the_character_out(self, chats):
        found = made(chats)
        generation.choose("Ada", found.identifier, "temperature", 1.4)

        generation.choose("Ada", found.identifier, "temperature", None)

        assert kept_on_disk(generation.plus_path())["characters"] == {}

    def test_a_file_that_cannot_be_read_is_none_and_said(self, chats, lines):
        generation.plus_path().write_text("{not json", encoding="utf-8")

        assert generation.for_character("Ada") == {}
        assert [line for line in lines if "Conversation+'s generation settings" in line] == [
            "Conversation+'s generation settings could not be read; every "
            "character follows the model's defaults until one is changed again"]

    def test_what_is_not_a_setting_in_it_is_left_out(self):
        generation.plus_path().write_text(json.dumps({"version": 1, "characters": {
            "Ada": {"temperature": 1.1, "nonsense": 3}, " ": {"top_k": 3}, "Bo": "no"}}),
            encoding="utf-8")

        assert generation.for_character("Ada") == {"temperature": 1.1}
        assert generation.for_character("Bo") == {}


class TestEveryRequestOfTheCharacter:
    def test_a_reply_in_a_conversation_plus_thread_is_made_from_the_characters(
            self, plus, chats, monkeypatch, no_model):
        for key, value in (("temperature", 1.3), ("top_p", 0.7), ("top_k", 12),
                           ("reply_tokens", 2048)):
            generation.choose_character_value("Ada", key, value)
        model = Model(monkeypatch)

        send(plus, "Paint me a fox.")

        request = model.requests[-1]
        assert (request.temperature, request.top_p, request.max_tokens) == (1.3, 0.7, 2048)
        assert request.sampling == {"top_k": 12}

    def test_a_plain_thread_of_the_same_character_is_not(self, thread, monkeypatch, no_model):
        generation.choose_character_value("Ada", "temperature", 1.3)
        model = Model(monkeypatch)

        send(thread, "Hello again.")

        request = model.requests[-1]
        assert (request.temperature, request.max_tokens) == (0.8, generation.REPLY_DEFAULT)


class TestWhatSettingsShows:
    def test_its_controls_in_order_with_what_is_in_force(self, monkeypatch, no_model):
        monkeypatch.setattr(api, "_context_now", lambda: 8192)
        generation.choose_character_value("Ada", "top_k", 12)

        found = api.settings_answer("Ada")

        assert (found["ok"], found["character"], found["model"], found["own"]) == (
            True, "Ada", "", 1)
        assert [control["key"] for control in found["controls"]] == [
            "temperature", "top_k", "top_p", "reply_tokens"]
        temperature, top_k, top_p, length = found["controls"]
        assert temperature == {"key": "temperature", "label": "Temperature", "kind": "number",
                               "own": False, "value": 0.8, "min": 0.0, "max": 2.0, "step": 0.05,
                               "info": "Higher is more varied"}
        assert (top_k["value"], top_k["own"], top_k["min"], top_k["max"]) == (12, True, 0, 200)
        assert (top_p["label"], top_p["value"]) == ("Top-p", 0.95)
        assert (length["label"], length["kind"], length["value"]) == ("Reply length", "choice",
                                                                      8192)

    def test_reply_length_is_never_longer_than_the_context(self, monkeypatch, no_model):
        monkeypatch.setattr(api, "_context_now", lambda: 8192)
        (length,) = [control for control in api.settings_answer("Ada")["controls"]
                     if control["key"] == "reply_tokens"]
        assert [choice["value"] for choice in length["choices"]] == [512, 1024, 2048, 4096, 8192]
        assert length["choices"][-1]["label"] == "8,192 tokens"

        monkeypatch.setattr(api, "_context_now", lambda: 1_048_576)
        (length,) = [control for control in api.settings_answer("Ada")["controls"]
                     if control["key"] == "reply_tokens"]
        assert [choice["value"] for choice in length["choices"]] == list(generation.REPLY_LENGTHS)

    def test_a_length_chosen_for_a_longer_context_is_still_listed(self, monkeypatch, no_model):
        monkeypatch.setattr(api, "_context_now", lambda: 1_048_576)
        generation.choose_character_value("Ada", "reply_tokens", 32768)
        monkeypatch.setattr(api, "_context_now", lambda: 8192)

        (length,) = [control for control in api.settings_answer("Ada")["controls"]
                     if control["key"] == "reply_tokens"]

        assert length["value"] == 32768
        assert [choice["value"] for choice in length["choices"]][-2:] == [8192, 32768]

    def test_thinking_only_for_a_model_that_thinks(self, monkeypatch):
        monkeypatch.setattr(api, "_context_now", lambda: 65536)
        monkeypatch.setattr(generation, "current", lambda configuration=None: THINKER)

        found = api.settings_answer("Ada")

        assert found["model"] == "Qwen4 27B"
        thinking = found["controls"][0]
        assert (thinking["key"], thinking["label"], thinking["kind"], thinking["value"]) == (
            generation.THINKING_KEY, "Thinking", "choice", "off")
        assert [choice["label"] for choice in thinking["choices"]] == [
            "Off", "Low", "High", "Extra high"]

        generation.choose_character_value("Ada", generation.THINKING_KEY, "high")

        again = api.settings_answer("Ada")
        assert (again["controls"][0]["value"], again["controls"][0]["own"], again["own"]) == (
            "high", True, 1)


class TestTheRoutes:
    def test_a_character_is_needed(self):
        status, body = api.settings({})
        assert (status, body["error"]["message"]) == (400, "Choose who you are talking to first.")
        status, body = api.settings_set({"key": "temperature", "value": 1.0})
        assert (status, body["error"]["message"]) == (400, "Choose who you are talking to first.")

    def test_a_setting_is_kept_and_the_answer_is_what_settings_draws(self, no_model, lines):
        status, body = api.settings_set({"character": "Ada", "key": "temperature", "value": 1.2})

        assert status == 200 and body["own"] == 1
        assert body["controls"][0]["value"] == 1.2 and body["controls"][0]["own"] is True
        assert generation.for_character("Ada") == {"temperature": 1.2}
        assert "Conversation+ — a character's temperature was changed" in lines
        assert not any("Ada" in line or "1.2" in line for line in lines)

    def test_one_that_is_not_offered_is_refused(self, no_model):
        status, body = api.settings_set({"character": "Ada", "key": "repeat_penalty", "value": 1.1})

        assert (status, body["error"]["code"], body["error"]["message"]) == (
            409, "refused", "That is not one of Conversation+'s settings.")

    def test_back_to_the_models_defaults(self, no_model, lines):
        generation.choose_character_value("Ada", "temperature", 1.2)
        generation.choose_character_value("Ada", "top_k", 9)

        status, body = api.settings_set({"character": "Ada", "reset": True})

        assert status == 200 and body["own"] == 0
        assert generation.for_character("Ada") == {}
        assert ("Conversation+ — a character's settings went back to the "
                "model's defaults") in lines

    def test_settings_answers_its_controls(self, no_model):
        status, body = api.settings({"character": " Ada "})
        assert status == 200 and body["character"] == "Ada" and len(body["controls"]) == 4

    def test_both_routes_are_registered(self):
        assert api.SETTINGS_ROUTE == "/model-chain/conversation/v2/plus/settings"
        assert api.LANE_ROUTE == "/model-chain/conversation/v2/plus/lanes/{lane}/stop"
        assert api.SETTINGS_ROUTE in api.ROUTES and api.LANE_ROUTE in api.ROUTES
