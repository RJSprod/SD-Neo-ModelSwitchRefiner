"""A picture only with its message, and the notes that take its place.

"I like that third option you mention and i want it to be default. Just as well, i want
the model to read all images i have attached to it explicitly. Not just the last. So i
should be able to attach 3 images, and the reply to my message should "see" all three,
but further messages should not. They can only see the notes! Those notes need to be
living, just incase i ask to @deepvision, the notes for an image should grow in detail
as the LLM finds out more." (2026-12-15)

These hold the note library (``mc_llm_picture_notes``), the third choice of a thread's
pictures as the default (``mc_llm_window``), and, through the real service, store and
builder with only the model stood in, what each request sends: every picture of the
message being answered, and each earlier picture as its note; the note asked after the
reply, held to one a picture by its schema; and a deep look's findings where they were
found.
"""

from __future__ import annotations

import json

import pytest

import mc_llm_attachments
import mc_llm_conversation_ops as ops
import mc_llm_picture_notes as notes
import mc_llm_sessions as sessions
import mc_llm_vision
import mc_llm_window as window_module
from prompt_master.chat.history import ASSISTANT, USER, Message
from test_llm_thread_pictures import (  # noqa: F401  (fixtures)
    chats, key_of, picture, png, send, store, texts_sent)

pytestmark = pytest.mark.pictures_as_shipped


class Model:
    """The language model: every request, a reply, the notes it is asked for, the looks
    of each deep look in turn, and what they showed it."""

    def __init__(self, monkeypatch, reply="I see them.", note_words=None, plans=(), saw=()):
        self.asked = []
        self.reply = reply
        self.note_words = note_words
        self.plans = list(plans)
        self.saw = list(saw)
        monkeypatch.setattr(sessions, "conversation", self.answer)

    def answer(self, request, cancel):
        self.asked.append(request)
        name = ((request.fields or {}).get("response_format") or {}).get(
            "json_schema", {}).get("name")
        if name == "picture_notes":
            count = request.fields["response_format"]["json_schema"]["schema"][
                "properties"]["notes"]["minItems"]
            words = self.note_words or [f"note of picture {n + 1}" for n in range(count)]
            text = json.dumps({"notes": words[:count]})
        elif name == "deep_vision":
            text = json.dumps(self.plans.pop(0) if self.plans else {"looks": []})
        elif name == "deep_vision_saw":
            text = json.dumps({"saw": self.saw})
        else:
            text = self.reply
        return iter([sessions.Event(sessions.CHUNK, text), sessions.Event(sessions.DONE, text)])

    def replies(self):
        return [request for request in self.asked if not request.fields]


def pictures_in(request) -> int:
    return sum(1 for message in request.messages if isinstance(message.get("content"), list)
               for part in message["content"] if part.get("type") == "image_url")


class TestTheLibrary:
    def test_a_note_is_kept_by_picture_and_character(self, store):
        notes.save_note("Ada/a.jpg", "Ada", "a red hat on a man", name="hat.png")

        assert notes.find("Ada/a.jpg", "Ada")["note"] == "a red hat on a man"
        assert notes.find("Ada/a.jpg", "Bo") is None
        assert notes.find("Ada/b.jpg", "Ada") is None

    def test_nothing_is_no_note(self, store):
        with pytest.raises(notes.NoteError):
            notes.save_note("Ada/a.jpg", "Ada", "   ")

    def test_a_finding_is_added_never_written_over(self, store):
        notes.save_note("Ada/a.jpg", "Ada", "a man in a hat")
        notes.add_finding("Ada/a.jpg", "Ada", "the hat has a gold band", word="@image.1",
                          tool="zoom", reply="r1")
        notes.add_finding("Ada/a.jpg", "Ada", "the band has stars", reply="r2")
        entry = notes.find("Ada/a.jpg", "Ada")

        assert entry["note"] == "a man in a hat"
        assert [finding["text"] for finding in entry["findings"]] == [
            "the hat has a gold band", "the band has stars"]
        combined = notes.combined(entry)
        assert combined.startswith("a man in a hat")
        assert "gold band" in combined and "stars" in combined

    def test_a_finding_is_read_back_by_the_reply_that_found_it(self, store):
        notes.add_finding("Ada/a.jpg", "Ada", "gold band", word="@image.1", reply="r1")
        notes.add_finding("Ada/b.jpg", "Ada", "blue sky", word="@image.2", reply="r2")

        assert notes.findings_for_reply("Ada", "r1") == [{"word": "@image.1", "tool": "",
                                                          "text": "gold band"}]
        assert notes.findings_for_reply("Bo", "r1") == []

    def test_a_new_first_note_keeps_its_findings(self, store):
        notes.add_finding("Ada/a.jpg", "Ada", "gold band", reply="r1")
        notes.save_note("Ada/a.jpg", "Ada", "a man")

        assert len(notes.find("Ada/a.jpg", "Ada")["findings"]) == 1

    def test_edit_and_delete(self, store):
        made = notes.save_note("Ada/a.jpg", "Ada", "a man")
        edited = notes.edit(made["id"], "a woman")
        assert edited["note"] == "a woman" and edited["edited"]
        notes.add_finding("Ada/a.jpg", "Ada", "x", reply="r")
        assert notes.delete_finding(made["id"], 0)["findings"] == []
        assert notes.delete(made["id"]) is True
        assert notes.find("Ada/a.jpg", "Ada") is None
        assert notes.delete(made["id"]) is False

    def test_the_findings_kept_are_the_newest(self, store, monkeypatch):
        monkeypatch.setattr(notes, "MAX_FINDINGS", 3)
        for number in range(5):
            notes.add_finding("Ada/a.jpg", "Ada", f"finding {number}", reply="r")

        assert [f["text"] for f in notes.find("Ada/a.jpg", "Ada")["findings"]] == [
            "finding 2", "finding 3", "finding 4"]

    def test_a_long_note_goes_in_a_prompt_cut(self):
        long = ("word " * 1000).strip()

        assert len(notes.prompt_note({"note": long})) <= notes.PROMPT_CHARS + 2

    def test_the_listing_never_says_the_pictures_record(self, store):
        notes.save_note("Ada/a.jpg", "Ada", "a man")

        assert "Ada/a.jpg" not in json.dumps(notes.listing())


class TestTheNotesAnswer:
    def test_it_is_one_note_a_picture(self):
        schema = notes.note_schema(3)["response_format"]["json_schema"]["schema"]

        assert schema["properties"]["notes"]["minItems"] == 3
        assert schema["properties"]["notes"]["maxItems"] == 3

    def test_it_is_read_from_json_and_padded(self):
        assert notes.read_notes('{"notes": ["a", "b"]}', 3) == ["a", "b", ""]
        assert notes.read_notes('sure: {"notes": ["a", "b", "c", "d"]}', 2) == ["a", "b"]

    def test_one_picture_may_be_answered_in_plain_words(self):
        assert notes.read_notes("a red hat", 1) == ["a red hat"]
        assert notes.read_notes("not json {", 2) == ["", ""]


class TestTheDefault:
    def test_a_thread_that_has_not_chosen_sees_a_picture_only_with_its_message(self):
        assert window_module.mode(window_module.Window()) == window_module.ONCE
        assert window_module.sees_once(window_module.Window())

    def test_setup_s_every_picture_still_wins(self, monkeypatch):
        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: True)

        assert window_module.mode(window_module.Window()) == window_module.EVERY

    def test_the_third_choice_is_kept(self, store):
        window_module.set_pictures("Ada", "t1", window_module.ONCE)

        assert window_module.for_thread("Ada", "t1").pictures == "message"


class TestAsSent:
    def history(self):
        return [Message(role=USER, versions=["look"], image_path="Ada/a.jpg",
                        more_images=[{"path": "Ada/b.jpg", "name": "b.png"}]),
                Message(role=ASSISTANT, versions=["two pictures"]),
                Message(role=USER, versions=["and now?"])]

    def key(self):
        return type("Key", (), {"character": "Ada", "thread_id": "t"})()

    def test_an_earlier_message_s_pictures_go_as_their_notes(self, store, monkeypatch):
        monkeypatch.setattr("mc_llm_media.number_of",
                            lambda key, record, video: {"Ada/a.jpg": 1, "Ada/b.jpg": 2}[record])
        notes.save_note("Ada/a.jpg", "Ada", "a man in a hat")
        sent = notes.as_sent(self.key(), self.history())

        assert sent[0].image_path == "" and sent[0].more_images == []
        assert "[@image.1 was shown here. What you noted:\na man in a hat]" in sent[0].text
        assert "[@image.2 was shown here. You kept no note of it.]" in sent[0].text
        assert sent[0].text.endswith("look")

    def test_the_message_being_answered_keeps_every_picture(self, store):
        history = self.history()[:1]
        sent = notes.as_sent(self.key(), history)

        assert sent[0] is history[0]

    def test_spent_is_the_next_message_s_prompt(self, store, monkeypatch):
        monkeypatch.setattr("mc_llm_media.number_of", lambda *args: 1)
        sent = notes.as_sent(self.key(), self.history()[:2], spent=True)

        assert sent[0].image_path == ""

    def test_the_older_choices_keep_their_pictures(self, store):
        history = self.history()
        sent = notes.as_sent(self.key(), history, once=False)

        assert sent[0] is history[0]

    def test_an_earlier_video_is_left_to_what_was_written_of_it(self, store, monkeypatch):
        """A video is seen only by its own message's reply, and every later prompt reads
        its description (docs/07 §68): it is never written down as a picture's note."""
        monkeypatch.setattr("mc_llm_media.record_is_video", lambda record: record == "Ada/v.jpg")
        monkeypatch.setattr("mc_llm_media.number_of", lambda *args: 1)
        history = [Message(role=USER, versions=["watch"], image_path="Ada/v.jpg"),
                   Message(role=ASSISTANT, versions=["seen"]),
                   Message(role=USER, versions=["and now?"])]
        sent = notes.as_sent(self.key(), history)

        assert sent[0] is history[0]
        assert "was shown here" not in sent[0].text

    def test_the_thread_s_own_messages_are_never_changed(self, store, monkeypatch):
        monkeypatch.setattr("mc_llm_media.number_of", lambda *args: 1)
        history = self.history()
        notes.as_sent(self.key(), history)

        assert history[0].image_path == "Ada/a.jpg"

    def test_a_finding_goes_in_the_message_that_asked(self, store):
        import mc_plus

        history = [Message(role=USER, versions=["@deepvision the hat?"]),
                   Message(role=ASSISTANT, versions=["It has a gold band."])]
        notes.add_finding("Ada/a.jpg", "Ada", "gold band with stars", word="@image.1",
                          reply=mc_plus.digest("It has a gold band."))
        sent = notes.as_sent(self.key(), history, once=False)

        assert "Looking closer at @image.1, you found:\ngold band with stars" in sent[0].text
        assert sent[1] is history[1]


class TestThroughTheService:
    def test_the_reply_sees_every_picture_and_the_next_message_only_notes(
            self, chats, monkeypatch):
        conversation = chats.new("Ada")
        chats.save(conversation)
        model = Model(monkeypatch, note_words=["a red hat", "a blue sky"])
        from test_conversation_service import envelope
        import mc_llm_attachment_staging as staging
        import mc_llm_conversation_service as service
        from test_llm_thread_pictures import current

        first = staging.stage(png(), "a.png")
        second = staging.stage(png((10, 200, 10)), "b.png")
        outcome = service.submit(envelope("send", current(conversation), payload={
            "text": "look at these", "attachment_token": first.token,
            "attachment_tokens": [first.token, second.token]}, operation_id="p-1"))
        assert outcome["ok"], outcome
        assert ops.drain(timeout=10)
        reply = model.replies()[-1]
        assert pictures_in(reply) == 2
        asked = [r for r in model.asked if r.fields]
        assert len(asked) == 1 and asked[0].prefilled

        send(conversation, "what was on his head?", "p-2")
        later = model.replies()[-1]
        assert pictures_in(later) == 0
        words = " ".join(texts_sent(later))
        assert "a red hat" in words and "a blue sky" in words

    def test_a_picture_already_noted_is_not_asked_again(self, chats, monkeypatch):
        conversation = chats.new("Ada")
        chats.save(conversation)
        model = Model(monkeypatch)
        send(conversation, "look", "q-1", attachment=png())
        send(conversation, "again", "q-2", attachment=png())

        assert len([r for r in model.asked if r.fields]) == 1

    def test_under_the_last_one_no_note_is_asked(self, chats, monkeypatch):
        conversation = chats.new("Ada")
        chats.save(conversation)
        window_module.set_pictures("Ada", conversation.identifier, window_module.LAST)
        model = Model(monkeypatch)
        send(conversation, "look", "r-1", attachment=png())

        assert not [r for r in model.asked if r.fields]
