"""Conversation+ overrides *Pictures the model sees* (2026-12-19).

The user: "earlier videos should just be a reference. I need to override the everything
or last setting. Does that suddenly even make sense anymore? knowing what I need..."

These hold: a Conversation+ thread shows a picture only with its message whatever the
thread chose or Setup says -- an earlier picture is its number, never the picture again --
and writes its notes after the reply; the reading says so and offers no other choice, and
the service keeps none; a plain thread keeps its choice.
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_window
import mc_plus
from test_conversation_service import envelope
from test_plus_conversation import (Model, chats, current, key_of, plus, png, send,  # noqa: F401
                                    store, thread)

pytestmark = pytest.mark.pictures_as_shipped


def pictures_of(request) -> int:
    return sum(1 for message in request.messages
               if isinstance(message.get("content"), list)
               for part in message["content"]
               if isinstance(part, dict) and part.get("type") == "image_url")


def choose(conversation, choice):
    return mc_llm_window.set_pictures(conversation.character, conversation.identifier, choice)


class TestAConversationPlusThread:
    @pytest.mark.parametrize("choice", [mc_llm_window.EVERY, mc_llm_window.LAST])
    def test_whatever_it_chose_shows_a_picture_only_with_its_message(self, plus, monkeypatch,
                                                                     choice):
        choose(plus, choice)
        found = key_of(plus)
        assert ops._picture_mode(found) == mc_llm_window.ONCE
        assert ops._every_picture(found) is False

        model = Model(monkeypatch)
        send(plus, "look at this", "s-1", attachment=png())
        send(plus, "and now?", "s-2")

        first, second = model.requests[-2:]
        assert pictures_of(first) == 1
        assert pictures_of(second) == 0
        assert "[@image.1 was shown here]" in "\n".join(
            str(message.get("content")) for message in second.messages)

    def test_setup_s_every_picture_changes_nothing(self, plus, monkeypatch):
        import mc_llm_vision

        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: True)
        model = Model(monkeypatch)
        send(plus, "look at this", "s-1", attachment=png())
        send(plus, "and now?", "s-2")

        assert pictures_of(model.requests[-1]) == 0

    def test_its_pictures_are_noted_after_the_reply(self, plus, monkeypatch):
        choose(plus, mc_llm_window.EVERY)
        model = Model(monkeypatch)
        send(plus, "look at this", "s-1", attachment=png())

        assert len(model.notes) == 1

    def test_the_reading_says_only_with_its_message_and_nothing_in_view(self, plus,
                                                                        monkeypatch):
        choose(plus, mc_llm_window.EVERY)
        Model(monkeypatch)
        send(plus, "look at this", "s-1", attachment=png())
        pictures = ops.context_reading(key_of(plus))["pictures"]

        assert pictures["choice"] == mc_llm_window.ONCE
        assert pictures["plus"] is True
        assert pictures["in_view"] == []

    def test_the_service_keeps_no_other_choice(self, plus):
        refused = service.submit(envelope("set_pictures", current(plus),
                                          payload={"pictures": "every"}))
        kept = service.submit(envelope("set_pictures", current(plus),
                                       payload={"pictures": "message"}, operation_id="op-2"))

        assert not refused["ok"]
        assert refused["error"]["code"] == service.INVALID_INPUT
        assert "Conversation+" in refused["error"]["message"]
        assert kept["ok"]
        assert mc_llm_window.for_thread(plus.character, plus.identifier).pictures \
            == mc_llm_window.ONCE


class TestAPlainThread:
    def test_keeps_every_picture_when_it_chose_it(self, thread, monkeypatch):
        choose(thread, mc_llm_window.EVERY)
        found = key_of(thread)
        assert not mc_plus.is_plus(found)
        assert ops._picture_mode(found) == mc_llm_window.EVERY
        assert ops._every_picture(found) is True

        model = Model(monkeypatch)
        send(thread, "look at this", "s-1", attachment=png())
        send(thread, "and now?", "s-2")

        assert pictures_of(model.requests[-1]) == 1
        assert ops.context_reading(found)["pictures"]["plus"] is False

    def test_can_choose_every_one(self, thread):
        outcome = service.submit(envelope("set_pictures", current(thread),
                                          payload={"pictures": "every"}))

        assert outcome["ok"]
        assert outcome["context"]["pictures"]["choice"] == mc_llm_window.EVERY

    def test_under_only_with_its_message_says_nothing_in_view(self, thread, monkeypatch):
        choose(thread, mc_llm_window.ONCE)
        Model(monkeypatch)
        send(thread, "look at this", "s-1", attachment=png())

        assert ops.context_reading(key_of(thread))["pictures"]["in_view"] == []


class TestThePopUpsCard:
    def test_is_fixed_and_says_why_in_a_conversation_plus_thread(self, plus, monkeypatch):
        import mc_llm_chat_panel

        choose(plus, mc_llm_window.EVERY)
        Model(monkeypatch)
        send(plus, "look at this", "s-1", attachment=png())
        reading = ops.context_reading(key_of(plus))
        control, note = mc_llm_chat_panel._pictures_card(reading)

        assert control["value"] == mc_llm_window.ONCE
        assert control["interactive"] is False
        assert "Conversation+ shows the model a picture only with its message" in note
        assert "Stop showing" not in note
        assert mc_llm_chat_panel._pictures_strip("Ada", plus.identifier, reading)["visible"] \
            is False

    def test_is_a_choice_in_a_plain_thread(self, thread, monkeypatch):
        import mc_llm_chat_panel

        choose(thread, mc_llm_window.EVERY)
        Model(monkeypatch)
        send(thread, "look at this", "s-1", attachment=png())
        control, note = mc_llm_chat_panel._pictures_card(ops.context_reading(key_of(thread)))

        assert control["value"] == mc_llm_window.EVERY
        assert control["interactive"] is True
        assert "Conversation+" not in note
