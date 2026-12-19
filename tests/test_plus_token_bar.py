"""The token bar in Conversation+'s Settings: what a thread's next prompt is made of.

"I want you to build a token visualizer that i can access in conversation+ settings. I
just want a bar that shows how much of the conversation is taken up in text, or media.
Each media should be represented uniquely on the bar." (2026-12-18)

These hold the lines a prompt puts in for a picture or video, kept with what they are
about (``mc_llm_media.noted``); the split of a prompt into its parts
(``mc_llm_prompt_parts``); and, through the real service, store and builder with only
the model stood in, the reading the route answers (``ops.prompt_parts``).
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_media
import mc_llm_picture_notes as notes
import mc_llm_prompt_parts as parts
import mc_plus_api as api
from prompt_master.chat.history import ASSISTANT, USER, Message
from test_llm_picture_notes import Model
from test_llm_thread_pictures import (  # noqa: F401  (fixtures)
    chats, key_of, picture, png, send, store, texts_sent)

pytestmark = pytest.mark.pictures_as_shipped


class Counter:
    """Four characters a token, and a message's markers eight."""

    def text(self, text):
        return len(text or "") // 4

    def message(self, text, still=False, media=None):
        return self.text(text) + 8


def key():
    return type("Key", (), {"character": "Ada", "thread_id": "t"})()


class TestWhatAPromptPutsIn:
    def history(self):
        return [Message(role=USER, versions=["look"], image_path="Ada/a.jpg",
                        more_images=[{"path": "Ada/b.jpg", "name": "b.png"}]),
                Message(role=ASSISTANT, versions=["two pictures"]),
                Message(role=USER, versions=["and now?"])]

    def test_each_note_is_kept_with_its_picture(self, store, monkeypatch):
        monkeypatch.setattr("mc_llm_media.number_of",
                            lambda key, record, video: {"Ada/a.jpg": 1, "Ada/b.jpg": 2}[record])
        notes.save_note("Ada/a.jpg", "Ada", "a man in a hat")
        sent = notes.as_sent(key(), self.history())

        kept = getattr(sent[0], mc_llm_media.PARTS)
        assert [(part["kind"], part["word"]) for part in kept] == [("note", "@image.1"),
                                                                   ("note", "@image.2")]
        assert "a man in a hat" in kept[0]["text"]
        # The thread's own message is never given any.
        assert getattr(self.history()[0], mc_llm_media.PARTS, None) is None

    def test_a_finding_is_kept_with_its_picture(self, store):
        import mc_plus

        history = [Message(role=USER, versions=["@deepvision the hat?"]),
                   Message(role=ASSISTANT, versions=["It has a gold band."])]
        notes.add_finding("Ada/a.jpg", "Ada", "gold band with stars", word="@image.1",
                          reply=mc_plus.digest("It has a gold band."))
        sent = notes.as_sent(key(), history, once=False)

        kept = getattr(sent[0], mc_llm_media.PARTS)
        assert [(part["kind"], part["word"]) for part in kept] == [("finding", "@image.1")]

    def test_a_copy_keeps_what_an_earlier_pass_put_in(self):
        first = Message(role=USER, versions=["x"])
        middle = Message(role=USER, versions=["x"])
        mc_llm_media.noted(middle, first, [("video", "@video.2", "[A video was shown here]")])
        last = Message(role=USER, versions=["x"])
        mc_llm_media.noted(last, middle, [("note", "@image.4", "[@image.4 was shown here]"),
                                          ("note", "", "")])
        assert [part["word"] for part in getattr(last, mc_llm_media.PARTS)] == ["@video.2",
                                                                               "@image.4"]
        assert len(getattr(middle, mc_llm_media.PARTS)) == 1

    def test_a_video_is_numbered_from_its_message(self):
        message = Message(role=USER, versions=["[@video.12] watch this"])
        assert mc_llm_media._video_word(message) == "@video.12"
        assert mc_llm_media._video_word(Message(role=USER, versions=["watch"])) == ""


class TestTheParts:
    def sent(self):
        noted = Message(role=USER, versions=["x" * 400])
        mc_llm_media.noted(noted, noted, [("note", "@image.1", "n" * 120),
                                          ("finding", "@image.1", "f" * 40)])
        return [Message(role=USER, versions=["hello there"]),
                Message(role=ASSISTANT, versions=["hi"]),
                noted,
                Message(role=ASSISTANT, versions=["r" * 80])]

    def media(self, message, index):
        return [{"kind": parts.PICTURE, "word": "@image.2", "tokens": 1000, "at": index}]

    def test_the_words_and_each_line_apart_in_the_prompts_order(self):
        found = parts.breakdown(self.sent(), 4, {6}, Counter(), self.media)

        assert [(part["kind"], part["word"], part["tokens"]) for part in found] == [
            ("text", "", (2 + 8) + (0 + 8) + (100 + 8 - 30 - 10)),
            ("note", "@image.1", 30),
            ("finding", "@image.1", 10),
            ("picture", "@image.2", 1000),
            ("text", "", 20 + 8),
        ]
        assert found[0]["at"] == 4 and found[3]["at"] == 6

    def test_the_bar_each_kind_and_each_picture_once(self):
        found = parts.summary(parts.breakdown(self.sent(), 4, {6}, Counter(), self.media),
                              used=1500)

        kinds = {kind["kind"]: kind["tokens"] for kind in found["kinds"]}
        assert [kind["kind"] for kind in found["kinds"]] == list(parts.KINDS)
        assert kinds["note"] == 30 and kinds["finding"] == 10 and kinds["picture"] == 1000
        assert kinds["instructions"] == 1500 - sum(value for name, value in kinds.items()
                                                   if name != "instructions")
        assert found["total"] == 1500 and found["media"] == 1040
        assert [(item["word"], item["tokens"]) for item in found["items"]] == [
            ("@image.1", 40), ("@image.2", 1000)]
        assert found["items"][0]["by_kind"] == {"picture": 0, "note": 30, "finding": 10,
                                                "video": 0}
        assert abs(sum(kind["share"] for kind in found["kinds"]) - 1.0) < 1e-9

    def test_a_count_past_the_reading_leaves_no_instructions_below_nothing(self):
        found = parts.summary(parts.breakdown(self.sent(), 0, set(), Counter(), self.media),
                              used=10)
        assert found["kinds"][0]["tokens"] == 0

    def test_a_picture_with_no_number_is_named_by_its_message(self):
        found = parts.summary([{"kind": "note", "word": "", "tokens": 5, "at": 2}], used=5)
        assert found["items"][0]["word"] == "a picture in message 3"


class TestThroughTheService:
    def test_the_next_prompt_has_the_notes_and_no_picture(self, chats, monkeypatch):
        conversation = chats.new("Ada")
        chats.save(conversation)
        Model(monkeypatch, note_words=["a red hat " * 20, "a blue sky " * 30])
        from test_conversation_service import envelope
        import mc_llm_attachment_staging as staging
        import mc_llm_conversation_service as service
        from test_llm_thread_pictures import current

        first = staging.stage(png(), "a.png")
        second = staging.stage(png((10, 200, 10)), "b.png")
        outcome = service.submit(envelope("send", current(conversation), payload={
            "text": "look at these", "attachment_token": first.token,
            "attachment_tokens": [first.token, second.token]}, operation_id="t-1"))
        assert outcome["ok"], outcome
        assert ops.drain(timeout=10)

        thread = key_of(conversation)
        found = ops.prompt_parts(thread)
        kinds = {kind["kind"]: kind["tokens"] for kind in found["kinds"]}
        # Under *Only with its message*, the reply is over: the next prompt carries the
        # two pictures as their notes, and no picture.
        assert kinds["picture"] == 0
        assert kinds["note"] > 0 and kinds["text"] > 0 and kinds["instructions"] > 0
        words = [item["word"] for item in found["items"]]
        assert len(words) == 2 and all(word.startswith("@image.") for word in words)
        assert all(item["by_kind"]["note"] > 0 for item in found["items"])
        assert found["used"] == ops.context_reading(thread)["used"]
        assert found["pictures"] == "message"

        status, body = api.tokens({"character": "Ada", "thread": conversation.identifier})
        assert status == 200 and body["ok"] and body["kinds"] == found["kinds"]

    def test_the_message_being_answered_carries_its_pictures(self, chats, monkeypatch):
        conversation = chats.new("Ada")
        chats.save(conversation)
        from prompt_master.chat.history import Message as Kept

        conversation.messages.append(Kept(role=USER, versions=["look"], image_path="Ada/a.jpg"))
        chats.save(conversation)
        found = ops.prompt_parts(key_of(conversation))
        kinds = {kind["kind"]: kind["tokens"] for kind in found["kinds"]}
        assert kinds["picture"] > 0


class TestTheRoute:
    def test_which_conversation(self):
        assert api.tokens({"character": "Ada"})[0] == 400

    def test_a_thread_with_nothing_in_it(self, chats):
        conversation = chats.new("Ada")
        chats.save(conversation)
        status, body = api.tokens({"character": "Ada", "thread": conversation.identifier})
        assert status in (200, 404)
        if status == 200:
            assert body["total"] >= 0
