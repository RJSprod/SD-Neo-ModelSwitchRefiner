"""A turn to another branch does not wait for a count, and an uploaded picture's notes stay
with the conversation it was uploaded into (2026-12-29).

"I noticed that switching between sub threads ( from retries and send again ) is very slow";
"Anytime I attach an image via upload, it needs to get new notes ... if I upload an image to a
different thread, it should have no notes from the previous activities ... I'm only talking
about images that I uploaded via the attachment button".
"""

from __future__ import annotations

import threading

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_media as media
import mc_llm_picture_notes as notes
import mc_llm_tokens
import mc_plus
from prompt_master.chat.history import ASSISTANT, USER
from test_conversation_service import envelope
from test_plus_conversation import (Model, chats, current, key_of, plus, png, send,  # noqa: F401
                                    store, thread)
from test_several_pictures import last_user, staged


class Slow(mc_llm_tokens.Counter):
    """The model's own count, which answers when the test says so."""

    gate = None
    counted = 0

    def __init__(self, ratio=0.0):
        super().__init__(None, ratio=ratio)
        self.exact, self.server = True, "the server"

    def prompt(self, wire):
        type(self).counted += 1
        assert self.gate.wait(10)
        return 777, True


@pytest.fixture
def counting(monkeypatch):
    Slow.gate, Slow.counted = threading.Event(), 0
    monkeypatch.setattr(mc_llm_tokens, "for_view", lambda ratio=0.0: Slow(ratio))
    monkeypatch.setattr(ops, "VIEW_WAIT", 0.05)
    yield Slow
    Slow.gate.set()
    for one in threading.enumerate():
        if one.name == "mc-context-count":
            one.join(10)


def context(conversation, **more):
    return service.snapshot("Ada", conversation.identifier, **more)["context"]


def test_a_thread_waits_for_a_count_no_longer_than_an_eye_does():
    assert 0 < ops.VIEW_WAIT <= 0.25


class TestADrawnThreadWaitsForNoCount:
    def test_it_is_estimated_while_the_count_goes_on_and_exact_after(self, plus, counting):
        first = context(plus)
        assert first["exact"] is False and first["used"] != 777
        # A second look meanwhile starts no second count.
        assert context(plus)["exact"] is False
        assert counting.counted == 1
        counting.gate.set()
        for one in threading.enumerate():
            if one.name == "mc-context-count":
                one.join(10)
        done = context(plus)
        assert (done["used"], done["exact"]) == (777, True) and counting.counted == 1

    def test_a_count_quick_enough_is_shown_at_once(self, plus, counting):
        counting.gate.set()
        ops.VIEW_WAIT = 10
        assert context(plus)["used"] == 777

    def test_a_thread_read_ahead_is_not_counted(self, plus, counting):
        assert context(plus, ahead=True)["exact"] is False
        assert counting.counted == 0

    def test_what_a_request_is_built_on_waits_for_it(self, plus, counting):
        counting.gate.set()
        assert ops.context_reading(service.Key("Ada", plus.identifier))["used"] == 777

    def test_a_count_makes_no_tls_context_for_llama_server(self, monkeypatch):
        import httpx

        asked = []
        real = httpx.Client

        def made(*args, **kwargs):
            asked.append(kwargs.get("verify"))
            return real(*args, **kwargs)

        monkeypatch.setattr(httpx, "Client", made)
        for base in ("http://127.0.0.1:9", "https://127.0.0.1:9"):
            client = type("Client", (), {"base_url": base, "api_key": "k"})()
            mc_llm_tokens.Counter(client).text("words " + base)
        assert asked == [False, True]


def another(chats):
    found = chats.new("Ada")
    found.append(USER, "hello")
    found.append(ASSISTANT, "hello to you")
    chats.save(found)
    mc_plus.set_state(key_of(found), on=True)
    return found


def note_of(conversation):
    record = last_user(conversation).image_path
    key = service.Key("Ada", conversation.identifier)
    found = notes.entry_of(media.copies(key, record), "Ada")
    return record, (found or {}).get("note")


RED = (200, 30, 30)


class TestAnUploadedPicturesNotes:
    def upload(self, conversation, operation, colour=RED):
        send(conversation, "look", operation, attachment_token=staged(colour))
        return last_user(conversation).image_path

    def test_uploaded_into_another_conversation_it_has_none(self, chats, plus, monkeypatch):
        Model(monkeypatch)
        first = self.upload(plus, "op-a")
        notes.save_note(first, "Ada", "A red square.")
        other = another(chats)
        second = self.upload(other, "op-b")

        assert second != first
        # Noted anew after the reply that saw it, as a picture never noted is.
        assert note_of(other) == (second, "A reply.")
        assert note_of(plus) == (first, "A red square.")
        # Its own, from then on.
        notes.save_note(second, "Ada", "Something else.")
        assert note_of(plus)[1] == "A red square." and note_of(other)[1] == "Something else."

    def test_the_picture_kept_is_the_whole_one_uploaded(self, chats, plus, monkeypatch):
        import mc_llm_attachments

        Model(monkeypatch)
        self.upload(plus, "op-a")
        other = another(chats)
        second = self.upload(other, "op-b")
        assert mc_llm_attachments.locate(second) is not None
        assert mc_llm_attachments.original_path(second).is_file()

    def test_uploaded_again_into_the_same_one_it_keeps_them(self, chats, plus, monkeypatch):
        Model(monkeypatch)
        first = self.upload(plus, "op-a")
        notes.save_note(first, "Ada", "A red square.")
        assert self.upload(plus, "op-b") == first
        other = another(chats)
        mine = self.upload(other, "op-c")
        assert self.upload(other, "op-d") == mine

    def test_a_branch_of_it_is_the_same_conversation(self, chats, plus, monkeypatch):
        Model(monkeypatch)
        first = self.upload(plus, "op-a")
        outcome = service.submit(envelope("branch", current(plus), index=1, operation_id="op-b"))
        assert outcome["ok"], outcome
        branch = chats.load("Ada", outcome["resulting_conversation"]["thread_id"])
        assert media.records_in(branch.messages[-1]) == []
        assert self.upload(branch, "op-c") == first

    def test_a_picture_a_macro_made_here_and_uploaded_here_is_that_picture(self, plus):
        import mc_llm_attachments

        made = mc_llm_attachments.store(png(RED), "Ada")
        key = service.Key("Ada", plus.identifier)
        mc_plus.number_pictures(key, [made])
        assert media.keep_upload(png(RED), key) == made

    def test_one_edited_into_a_message_is_an_upload_too(self, chats, plus, monkeypatch):
        Model(monkeypatch)
        first = self.upload(plus, "op-a")
        other = another(chats)
        outcome = service.submit(envelope(
            "edit_message", current(other), index=0, operation_id="op-e",
            payload={"text": "hello", "image_action": "replace", "attachment_token": staged(RED)}))
        assert outcome["ok"], outcome
        assert current(other).messages[0].image_path not in ("", first)

    def test_one_sent_from_the_thread_itself_is_no_upload(self, chats, plus, monkeypatch):
        """A generated picture, or one of the thread's own named again, keeps its record."""
        Model(monkeypatch)
        first = self.upload(plus, "op-a")
        send(plus, "again @image.1", "op-b")
        assert last_user(plus).image_path == first
