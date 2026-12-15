"""Which of a thread's pictures the model sees, and a picture put out of view.

"Please for vision capable models, i need an option that lets the model see all
images in a thread, or just the last one ive shared. By default, it should be
just the last." -- and, of a picture that went on being sent: "after i attach an
image to a message, the next message has it already attached, but its no
visible in the UI that a image is attached. Maybe need to make sure the image
attachment is always there visible so it does not get mistakenly attached."
(2026-12-06)

These hold the thread's choice and its out-of-view boundary as the window
record keeps them (``mc_llm_window``), the stills a request carries -- a
picture kept on disk counted, which it was not -- and, through the real
service, store and builder with only the model stood in, what each request
actually sends: the newest picture by default, every one when the thread or
Setup says so, none from before the composer's ✕, and the reading a page draws
the chip from.
"""

from __future__ import annotations

import io

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_attachments
import mc_llm_cache_update as cache_update
import mc_llm_chat_panel
import mc_llm_compact as compact
import mc_llm_conversation_feed as feed
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_paths
import mc_llm_tokens
import mc_llm_vision
import mc_llm_window as window_module
from test_llm_context_window import Model, Writer, command, compacted, quick_turn, words


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(ops, "_context_size", lambda: 8192)
    monkeypatch.setattr(ops, "_sees", lambda: True)
    monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: False)
    service.reset()
    store_module.registry.reset()
    ops.reset()
    feed.reset()
    compact.reset()
    cache_update.reset()
    staging.reset()
    mc_llm_tokens.forget()
    from prompt_master.chat.characters import Character, CharacterStore

    CharacterStore(tmp_path / "characters").save(Character(name="Ada",
                                                           context="a reader of maps"))
    yield tmp_path
    compact.reset()
    cache_update.reset()
    ops.reset()
    service.reset()
    store_module.registry.reset()
    feed.reset()
    staging.reset()


@pytest.fixture
def chats(store):
    from prompt_master.chat.history import ChatStore

    return ChatStore(store / "chats")


def picture(colour=(200, 30, 30), size=(24, 18)):
    from PIL import Image

    return Image.new("RGB", size, colour)


def png(colour=(200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    picture(colour).save(buffer, format="PNG")
    return buffer.getvalue()


def pictured_thread(chats, pictures: int = 2):
    """A thread whose first ``pictures`` messages of yours each carry a picture
    kept on disk, as every picture sent since the attachments moved to disk is."""
    from prompt_master.chat.history import ASSISTANT, USER

    found = chats.new("Ada")
    for index in range(pictures):
        kept = mc_llm_attachments.store(picture((40 * index, 90, 200)), "Ada")
        found.append(USER, f"look at {index}", image_name=f"frame{index}.png",
                     image_path=kept)
        found.append(ASSISTANT, f"I see frame {index}")
    found.append(USER, "and these words")
    found.append(ASSISTANT, "are words")
    chats.save(found)
    return found


def key_of(conversation):
    return store_module.Key(character=conversation.character,
                            thread_id=conversation.identifier)


def current(conversation):
    found, _ = store_module.read(service.chats(), key_of(conversation))
    return found


def send(conversation, text, operation_id, attachment: bytes = b""):
    from test_conversation_service import envelope

    payload = {"text": text}
    if attachment:
        staged = staging.stage(attachment, "photo.png")
        assert staged.ready, staged.reason
        payload["attachment_token"] = staged.token
    outcome = service.submit(envelope("send", current(conversation), payload=payload,
                                      operation_id=operation_id))
    assert outcome["ok"], outcome
    assert ops.drain(timeout=10), "a reply did not finish on its own thread"
    return outcome


def pictures_sent(request) -> list:
    """The words of every message a request sent with a picture, in order."""
    found = []
    for message in request.messages:
        content = message.get("content")
        if isinstance(content, list) and any(part.get("type") == "image_url"
                                             for part in content):
            found.append(next(part["text"] for part in content if part.get("type") == "text"))
    return found


def texts_sent(request) -> list:
    found = []
    for message in request.messages[1:]:
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(part.get("text", "") for part in content)
        found.append(content)
    return found


class TestTheWindowKeepsTheChoice:
    def test_the_choice_and_the_sight_are_kept_with_the_thread(self, store):
        window_module.set_pictures("Ada", "t1", window_module.EVERY)
        window_module.set_sight("Ada", "t1", 3)

        kept = window_module.for_thread("Ada", "t1")

        assert (kept.pictures, kept.sight) == ("every", 3)
        assert window_module.Window.from_dict(kept.to_dict()) == kept

    def test_a_thread_that_has_not_chosen_writes_neither(self):
        written = window_module.Window().to_dict()

        assert "pictures" not in written and "sight" not in written

    def test_a_choice_this_build_does_not_know_is_no_choice(self):
        read = window_module.Window.from_dict({"pictures": "some", "sight": -4})

        assert (read.pictures, read.sight) == ("", 0)

    def test_nothing_else_is_taken_for_a_choice(self, store):
        with pytest.raises(ValueError):
            window_module.set_pictures("Ada", "t1", "all")

    def test_clearing_the_window_keeps_which_pictures_it_shows(self, store):
        """Clear is about the messages sent, not the reader's choice of pictures."""
        window_module.set_pictures("Ada", "t1", window_module.EVERY)
        window_module.set_sight("Ada", "t1", 4)
        window_module.set_front("Ada", "t1", 6)

        cleared = window_module.clear("Ada", "t1")

        assert (cleared.front, cleared.pictures, cleared.sight) == (0, "every", 4)


class TestTheDefaultIsSetups:
    def test_a_thread_that_has_not_chosen_follows_setup(self, monkeypatch):
        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: True)

        assert window_module.sees_every(window_module.Window()) is True

    def test_setup_off_is_the_last_picture(self):
        assert window_module.sees_every(window_module.Window()) is False

    @pytest.mark.parametrize("setup", [True, False])
    def test_the_thread_s_own_choice_wins_either_way(self, monkeypatch, setup):
        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: setup)

        assert window_module.sees_every(window_module.Window(pictures="every")) is True
        assert window_module.sees_every(window_module.Window(pictures="last")) is False


class TestWhichStillsGo:
    def history(self):
        from prompt_master.chat.history import Message

        return [Message(role="user", versions=["a"], image_path="Ada/a.jpg"),
                Message(role="assistant", versions=["b"]),
                Message(role="user", versions=["c"], image="data:image/jpeg;base64,AA"),
                Message(role="assistant", versions=["d"]),
                Message(role="user", versions=["e"], image_path="Ada/e.jpg"),
                Message(role="assistant", versions=["f"])]

    def test_a_picture_kept_on_disk_is_a_still(self):
        """The defect found on the way: the window asked of the inline copy
        alone, which a message whose picture is on disk never holds, so every
        picture sent since they moved to disk was counted at nothing."""
        assert window_module.stills(self.history()) == {4}

    def test_every_picture_is_each_one(self):
        assert window_module.stills(self.history(), True) == {0, 2, 4}

    def test_a_picture_before_the_sight_is_out_of_view(self):
        assert window_module.stills(self.history(), True, sight=1) == {2, 4}
        assert window_module.stills(self.history(), False, sight=5) == set()

    def test_the_newest_in_view_is_the_last_one(self):
        history = self.history()[:4]

        assert window_module.stills(history, False, sight=1) == {2}

    def test_a_still_is_charged_as_one(self):
        class Counter:
            def message(self, text, still=False, media=None):
                return len(text) + ((300 if media is None else media) if still else 0)

        spent = window_module.costs(self.history(), Counter(), sight=5)
        charged = window_module.costs(self.history(), Counter())

        assert charged[4] > spent[4]
        assert spent == [1, 1, 1, 1, 1, 1]

    def test_in_view_is_what_the_window_sends(self):
        history = self.history()

        assert window_module.in_view(history, window_module.Window(pictures="every")) \
            == [0, 2, 4]
        assert window_module.in_view(history, window_module.Window(pictures="every",
                                                                   front=2)) == [2, 4]
        assert window_module.in_view(history, window_module.Window(sight=6)) == []
        assert window_module.in_view(history, window_module.Window()) == [4]


class TestABranchAndADelete:
    def test_a_branch_keeps_the_choice_and_what_of_its_messages_was_out_of_view(self, store):
        window_module.set_pictures("Ada", "source", window_module.EVERY)
        window_module.set_sight("Ada", "source", 8)

        window_module.carry("Ada", "source", "made", 3)
        made = window_module.for_thread("Ada", "made")

        assert (made.pictures, made.sight) == ("every", 4)

    def test_a_branch_from_after_the_sight_keeps_it_whole(self, store):
        window_module.set_sight("Ada", "source", 2)

        window_module.carry("Ada", "source", "made", 7)

        assert window_module.for_thread("Ada", "made").sight == 2

    def test_deleting_messages_before_the_sight_moves_it_with_them(self, store):
        window_module.set_sight("Ada", "t1", 6)

        window_module.removed("Ada", "t1", 1, 2, 10)

        assert window_module.for_thread("Ada", "t1").sight == 4

    def test_deleting_after_it_leaves_it(self, store):
        window_module.set_sight("Ada", "t1", 2)

        window_module.removed("Ada", "t1", 4, 2, 10)

        assert window_module.for_thread("Ada", "t1").sight == 2


class TestTheReadBeforeARequest:
    def test_a_picture_out_of_view_is_not_read(self, store):
        from prompt_master.chat.history import Message

        kept = mc_llm_attachments.store(picture(), "Ada")
        messages = [Message(role="user", versions=["old"], image_path=kept),
                    Message(role="user", versions=["new"], image_path=kept)]

        read = mc_llm_chat_panel._with_pictures(messages, True, sight=1)

        assert not read[0].image
        assert read[1].image.startswith("data:image/")

    def test_an_inline_picture_out_of_view_is_left_out_of_a_copy(self):
        """The thread keeps its picture: only the request leaves it out."""
        from prompt_master.chat.history import Message

        inline = Message(role="user", versions=["old"], image="data:image/jpeg;base64,AA")

        read = mc_llm_chat_panel._with_pictures([inline], False, sight=1)

        assert read[0].image == "" and read[0].text == "old"
        assert inline.image == "data:image/jpeg;base64,AA"


class TestWhatEachRequestSends:
    def test_by_default_the_newest_picture_goes_with_every_later_message(
            self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))

        send(conversation, "what did you see?", "s-1")

        assert pictures_sent(model.asked[-1]) == ["look at 1"]

    def test_every_one_when_the_thread_says_so(self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))

        assert command("set_pictures", conversation, {"pictures": "every"})["ok"]
        send(conversation, "what did you see?", "s-1")

        assert pictures_sent(model.asked[-1]) == ["look at 0", "look at 1"]

    def test_setup_s_every_picture_is_the_default_a_thread_can_turn_down(
            self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))
        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: True)

        send(conversation, "what did you see?", "s-1")
        command("set_pictures", conversation, {"pictures": "last"})
        send(conversation, "and now?", "s-2")

        assert pictures_sent(model.asked[0]) == ["look at 0", "look at 1"]
        assert pictures_sent(model.asked[1]) == ["look at 1"]

    def test_the_picture_you_sent_goes_on_until_you_put_it_out_of_view(
            self, chats, monkeypatch):
        """The user's report, whole: a picture attached to one message went with
        the next one too. It still does -- the model is asked about the newest
        picture until there is a newer -- but the reading says so, and the ✕ on
        the chip puts it out of view for every message after."""
        conversation = chats.new("Ada")
        chats.save(conversation)
        model = Model(monkeypatch, reply=words(80))

        send(conversation, "look at this", "s-1", attachment=png())
        send(conversation, "and tell me more", "s-2")
        before = ops.context_reading(key_of(conversation))["pictures"]
        outcome = command("set_pictures", conversation, {"sight": "now"})
        send(conversation, "something else now", "s-3")

        assert pictures_sent(model.asked[0]) == ["look at this"]
        assert pictures_sent(model.asked[1]) == ["look at this"]
        assert before["in_view"] == [0]
        assert outcome["context"]["pictures"]["in_view"] == []
        assert outcome["context"]["pictures"]["out_of_view"] == 1
        assert pictures_sent(model.asked[2]) == []
        assert "look at this" in texts_sent(model.asked[2])

    def test_a_picture_attached_after_that_goes(self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))

        command("set_pictures", conversation, {"pictures": "every", "sight": "now"})
        send(conversation, "a new one", "s-1", attachment=png((10, 200, 10)))

        assert pictures_sent(model.asked[-1]) == ["a new one"]

    def test_all_brings_them_back(self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))

        command("set_pictures", conversation, {"sight": "now"})
        command("set_pictures", conversation, {"sight": "all"}, operation_id="w-2")
        send(conversation, "what did you see?", "s-1")

        assert pictures_sent(model.asked[-1]) == ["look at 1"]

    def test_the_conversation_read_again_in_the_background_leaves_them_out_too(
            self, chats):
        """The cache update reads the conversation as the next message will
        send it; a different set of pictures there would be a different front."""
        conversation = pictured_thread(chats)

        command("set_pictures", conversation, {"sight": "now"})
        request = ops._thread_request(key_of(conversation))

        assert pictures_sent(request) == []


class TestTheLogSaysHowManyWent:
    """One line in the log for each reply in a thread with pictures
    (2026-12-07: "the model says it only sees the last image still. What is
    going wrong?"): how many of the thread's pictures went with it, under which
    choice, and where each of the others is -- so a reply that says it sees one
    picture can be told from a reply that was sent one. Counts only."""

    @staticmethod
    def lines(caplog) -> list:
        """The lines, past the logger's ``Model Chain [time]:`` prefix."""
        return [record.getMessage().split("]: ", 1)[-1] for record in caplog.records
                if "of the thread's" in record.getMessage()]

    def test_the_last_one_says_one_of_them_went(self, chats, monkeypatch, caplog):
        import logging

        conversation = pictured_thread(chats)
        Model(monkeypatch, reply=words(80))

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "what did you see?", "s-1")

        assert self.lines(caplog) == [
            "LLM conversation reply \u2014 1 of the thread's 2 pictures sent "
            "(the last one)"]

    def test_every_one_says_every_one_went_a_new_picture_with_them(
            self, chats, monkeypatch, caplog):
        import logging

        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))
        command("set_pictures", conversation, {"pictures": "every"})

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "and this one", "s-1", attachment=png((10, 200, 10)))

        assert pictures_sent(model.asked[-1]) == ["look at 0", "look at 1", "and this one"]
        assert self.lines(caplog) == [
            "LLM conversation reply \u2014 3 of the thread's 3 pictures sent "
            "(every one)"]

    def test_a_picture_whose_file_is_gone_is_counted_as_not_found(
            self, chats, monkeypatch, caplog):
        import logging

        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))
        command("set_pictures", conversation, {"pictures": "every"})
        first = current(conversation).messages[0]
        mc_llm_attachments.locate(first.image_path).unlink()

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "what did you see?", "s-1")

        assert pictures_sent(model.asked[-1]) == ["look at 1"]
        assert self.lines(caplog) == [
            "LLM conversation reply \u2014 1 of the thread's 2 pictures sent "
            "(every one); 1 not found in the attachments folder"]

    def test_pictures_out_of_view_are_counted_apart(self, chats, monkeypatch, caplog):
        import logging

        conversation = pictured_thread(chats)
        Model(monkeypatch, reply=words(80))
        command("set_pictures", conversation, {"pictures": "every", "sight": "now"})

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "a new one", "s-1", attachment=png((10, 200, 10)))

        assert self.lines(caplog) == [
            "LLM conversation reply \u2014 1 of the thread's 3 pictures sent "
            "(every one); 2 out of view"]

    def test_pictures_before_the_window_s_front_are_counted_apart(
            self, chats, monkeypatch, caplog):
        """Trimmed or compacted away: the model is not sent what the window
        no longer holds, whatever the choice."""
        import logging

        conversation = pictured_thread(chats)
        model = Model(monkeypatch, reply=words(80))
        command("set_pictures", conversation, {"pictures": "every"})
        window_module.set_front("Ada", conversation.identifier, 2)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "what did you see?", "s-1")

        assert pictures_sent(model.asked[-1]) == ["look at 1"]
        assert self.lines(caplog) == [
            "LLM conversation reply \u2014 1 of the thread's 2 pictures sent "
            "(every one); 1 before the window's front"]

    def test_out_of_view_and_before_the_front_are_each_counted_once(
            self, chats, monkeypatch, caplog):
        """A picture out of view is said to be out of view, wherever the front
        is; one in view but before the front, to be before it."""
        import logging

        conversation = pictured_thread(chats, pictures=3)
        Model(monkeypatch, reply=words(80))
        command("set_pictures", conversation, {"pictures": "every"})
        window_module.set_sight("Ada", conversation.identifier, 2)
        window_module.set_front("Ada", conversation.identifier, 4)

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "what did you see?", "s-1")

        assert self.lines(caplog) == [
            "LLM conversation reply \u2014 1 of the thread's 3 pictures sent "
            "(every one); 1 out of view; 1 before the window's front"]

    def test_a_thread_without_a_picture_adds_no_line(self, chats, monkeypatch, caplog):
        import logging

        from prompt_master.chat.history import USER

        conversation = chats.new("Ada")
        conversation.append(USER, "only words")
        chats.save(conversation)
        Model(monkeypatch, reply=words(80))

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "and more words", "s-1")

        assert self.lines(caplog) == []

    def test_the_line_names_no_picture_and_no_folder(self, chats, monkeypatch, caplog):
        import logging

        conversation = pictured_thread(chats)
        Model(monkeypatch, reply=words(80))
        mc_llm_attachments.locate(current(conversation).messages[2].image_path).unlink()

        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(conversation, "what did you see?", "s-1")

        (line,) = self.lines(caplog)
        assert "0 of the thread's 2 pictures sent (the last one); 1 not found" in line
        assert "frame" not in line and ".png" not in line
        assert "/" not in line and "\\" not in line


class TestTheCommand:
    def test_it_asks_for_no_revision_and_changes_none(self, chats):
        conversation = pictured_thread(chats)
        was = store_module.token_of(*store_module.read(service.chats(),
                                                       key_of(conversation)))
        written = chats.path_for("Ada", conversation.identifier).read_bytes()

        outcome = command("set_pictures", conversation, {"pictures": "every"})

        assert outcome["ok"], outcome
        assert outcome["revision"] == was
        assert chats.path_for("Ada", conversation.identifier).read_bytes() == written

    @pytest.mark.parametrize("payload", [{}, {"pictures": "all"}, {"sight": "later"},
                                         {"pictures": "every", "sight": 3}])
    def test_anything_else_is_refused_with_a_sentence(self, chats, payload):
        conversation = pictured_thread(chats)

        outcome = command("set_pictures", conversation, payload)

        assert outcome["ok"] is False
        assert outcome["error"]["code"] == service.INVALID_INPUT
        assert window_module.for_thread("Ada", conversation.identifier) \
            == window_module.Window()

    def test_a_change_reads_the_conversation_again_and_the_same_choice_does_not(
            self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        read = []
        monkeypatch.setattr(ops, "rewarm", lambda key: read.append(key) or True)

        command("set_pictures", conversation, {"pictures": "every"})
        command("set_pictures", conversation, {"pictures": "every"}, operation_id="w-2")
        command("set_pictures", conversation, {"sight": "now"}, operation_id="w-3")

        assert len(read) == 2

    def test_the_answer_and_the_reading_say_which_pictures_go(self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: True)

        before = ops.context_reading(key_of(conversation))["pictures"]
        outcome = command("set_pictures", conversation, {"pictures": "last"})
        after = outcome["context"]["pictures"]

        assert (before["choice"], before["chosen"], before["default"]) \
            == ("every", False, "every")
        assert before["in_view"] == [0, 2]
        assert (after["choice"], after["chosen"], after["default"]) \
            == ("last", True, "every")
        assert after["in_view"] == [2]
        assert (after["out_of_view"], after["sight"]) == (0, 0)

    def test_the_window_charges_the_stills_it_carries(self, chats):
        """The meter counts a picture in view and not one out of it."""
        conversation = pictured_thread(chats)

        seen = ops.context_reading(key_of(conversation))["used"]
        outcome = command("set_pictures", conversation, {"sight": "now"})

        assert seen - outcome["context"]["used"] >= 200


class TestCompaction:
    def test_it_counts_the_pictures_the_window_carries_and_none_out_of_view(
            self, chats, quick_turn):
        """What a compaction says it takes in is what those messages cost the
        window: every picture when the thread shows every one, and none that
        is out of view."""
        seen = pictured_thread(chats, pictures=4)
        unseen = pictured_thread(chats, pictures=4)
        for conversation in (seen, unseen):
            command("set_pictures", conversation, {"pictures": "every"})
        command("set_pictures", unseen, {"sight": "now"}, operation_id="w-2")

        counted = [compacted(conversation, quick_turn, Writer(), keep=20,
                             operation_id=f"k-{index}")["compacting"]["tokens"]
                   for index, conversation in enumerate((seen, unseen))]

        assert counted[0] - counted[1] >= 4 * 300


class TestInLLMStudio:
    """The choice on the Conversation pop-up's top, with which pictures go and
    Stop showing under it, and the few words in the composer's tools row that
    say the same (2026-12-07: "Images that are previous in the conversation
    dont need that wide strip line. Maybe a very subtle hint somewhere that
    says "All previous images included")."""

    def test_the_line_is_hidden_while_the_next_message_carries_no_earlier_picture(
            self, chats):
        from prompt_master.chat.history import USER

        conversation = chats.new("Ada")
        conversation.append(USER, "only words")
        chats.save(conversation)

        drawn = mc_llm_chat_panel._pictures_strip("Ada", conversation.identifier)

        assert drawn["visible"] is False

    def test_the_line_says_the_last_picture_goes_in_a_few_words_and_no_strip(self, chats):
        conversation = pictured_thread(chats)

        drawn = mc_llm_chat_panel._pictures_strip("Ada", conversation.identifier)

        markup = drawn["value"]
        assert drawn["visible"] is True
        assert ">Last picture included<" in markup
        assert 'data-choice="last"' in markup and 'data-count="1"' in markup
        assert 'class="mc-llm-pictures-count">1<' in markup
        # Words and a drawn glyph: no thumbnail, no cross, nothing pressed for
        # it but the pop-up (javascript/llm_studio.js opens it).
        assert "<img" not in markup and "src=" not in markup
        assert "data-mc-press" not in markup
        assert "<svg" in markup and "×" not in markup and "✕" not in markup
        assert "Conversation" in markup

    def test_under_every_one_it_counts_every_earlier_picture(self, chats):
        conversation = pictured_thread(chats, pictures=6)
        command("set_pictures", conversation, {"pictures": "every"})

        markup = mc_llm_chat_panel._pictures_strip("Ada", conversation.identifier)["value"]

        assert ">All 6 previous pictures included<" in markup
        assert 'data-choice="every"' in markup and 'data-count="6"' in markup
        assert 'class="mc-llm-pictures-count">6<' in markup
        assert "<img" not in markup

    def test_one_earlier_picture_under_every_one(self, chats):
        conversation = pictured_thread(chats, pictures=1)
        command("set_pictures", conversation, {"pictures": "every"})

        markup = mc_llm_chat_panel._pictures_strip("Ada", conversation.identifier)["value"]

        assert ">Previous picture included<" in markup

    def test_the_pop_up_says_which_go_and_offers_stop_showing(self, chats):
        conversation = pictured_thread(chats, pictures=3)

        reading = ops.context_reading(key_of(conversation))
        last = mc_llm_chat_panel._pictures_note(reading)
        command("set_pictures", conversation, {"pictures": "every"})
        every = mc_llm_chat_panel._pictures_note(ops.context_reading(key_of(conversation)))

        assert "The last picture goes with your next message." in last
        assert "All 3 pictures go with your next message." in every
        for note in (last, every):
            assert f'data-mc-press="{mc_llm_chat_panel.PICTURES_UNSEE}"' in note
            assert ">Stop showing<" in note

    def test_stop_showing_puts_them_out_of_view_and_show_again_brings_them_back(
            self, chats):
        conversation = pictured_thread(chats)

        note, meter, strip, status = mc_llm_chat_panel._pictures_unseen(
            "Ada", conversation.identifier)

        assert strip["visible"] is False
        assert "2 earlier pictures are out of view" in note
        assert f'data-mc-press="{mc_llm_chat_panel.PICTURES_ALL}"' in note
        assert "Stop showing" not in note
        assert "no longer sees" in status
        assert 'class="mc-llm-context"' in meter

        note, meter, strip, status = mc_llm_chat_panel._pictures_back(
            "Ada", conversation.identifier)

        assert strip["visible"] is True
        assert "out of view" not in note
        assert "Stop showing" in note
        assert "back in view" in status

    def test_choosing_every_one_keeps_it_for_the_thread(self, chats):
        conversation = pictured_thread(chats)

        note, meter, strip, status = mc_llm_chat_panel._pictures_chosen(
            "Ada", conversation.identifier, "every")

        assert window_module.for_thread("Ada", conversation.identifier).pictures == "every"
        assert "All 2 previous pictures included" in strip["value"]
        assert "every picture" in status
        assert "default" not in note

    def test_a_thread_that_has_not_chosen_shows_setup_s_default_and_says_so(
            self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: True)

        drawn = mc_llm_chat_panel._conversation_cards("Ada", conversation.identifier)
        choice, note = drawn[-3], drawn[-2]

        assert choice["value"] == "every"
        assert "default" in note

    def test_with_no_thread_nothing_is_sent(self, monkeypatch):
        sent = []
        monkeypatch.setattr(mc_llm_chat_panel, "_command",
                            lambda *args, **kwargs: sent.append(args) or {"ok": True})

        drawn = mc_llm_chat_panel._pictures_chosen("", "", "every")

        assert sent == []
        assert "Choose a character and a thread first." in drawn[-1]

    def test_a_choice_it_does_not_offer_changes_nothing(self, chats, monkeypatch):
        conversation = pictured_thread(chats)
        sent = []
        monkeypatch.setattr(mc_llm_chat_panel, "_command",
                            lambda *args, **kwargs: sent.append(args) or {"ok": True})

        mc_llm_chat_panel._pictures_chosen("Ada", conversation.identifier, "some")

        assert sent == []

    def test_the_meter_s_bridge_draws_the_line_with_it(self, chats):
        conversation = pictured_thread(chats)

        meter, strip = mc_llm_chat_panel._context_now("Ada", conversation.identifier)

        assert 'class="mc-llm-context"' in meter
        assert strip["visible"] is True

    def test_the_controls_are_wired_and_the_line_sits_in_the_tools_row(self, monkeypatch):
        from test_llm_panels import _built, _by_id

        built = _built(monkeypatch)
        choice = _by_id(built, "pictures-choice")
        strip = _by_id(built, "pictures")

        assert [(kind, kwargs["fn"].__name__, kwargs.get("trigger_mode"))
                for kind, kwargs in choice._callbacks] \
            == [("input", "_pictures_chosen", "always_last")]
        for name, handler in (("pictures-unsee", "_pictures_unseen"),
                              ("pictures-all", "_pictures_back")):
            button = _by_id(built, name)
            assert button.visible is False
            assert [(kind, kwargs["fn"].__name__) for kind, kwargs in button._callbacks] \
                == [("click", handler)]
            assert strip in button._callbacks[0][1]["outputs"]
        now = _by_id(built, "context-now")
        assert strip in now._callbacks[0][1]["outputs"]
        assert strip.visible is False
        # A class of its own: Gradio puts an HTML block's classes on the prose
        # inside it too, and the button's class there sized its words three
        # times over.
        assert "mc-llm-pictures-line" in strip.elem_classes
        assert "mc-llm-pictures-hint" not in strip.elem_classes
        # In the tools row: after the paperclip and the picture's chip, before
        # the microphone and Send -- no longer over the composer.
        order = [getattr(one, "elem_id", None) for one in built]
        assert order.index("mc-llm-chat-composer") < order.index("mc-llm-chat-composer-tools") \
            < order.index("mc-llm-chat-attach") < order.index("mc-llm-chat-image") \
            < order.index("mc-llm-chat-pictures") < order.index("mc-llm-chat-send")


CHIP = 4
"""Which of the tab's yielded values is the composer's picture chip.

Named for the reason ``STATUS`` is in ``test_llm_krea``: ``frames[0][4]`` is a
test nobody can check without counting an outputs list.
"""


class Seeing:
    """The runtime's configuration, with a vision projector loaded."""

    def __init__(self, inner):
        self._inner = inner
        self.sees = True

    def __getattr__(self, name):
        return getattr(self._inner, name)


class TestTheChipIsEmptiedAfterEverySend:
    """A picture sent is gone from the composer, after every message -- not
    only the first since Forge started (2026-12-07: "In conversation mode, after
    an image is attached and sent, it should not stay attached")."""

    def test_every_message_empties_it_however_gradio_spent_the_last_update(
            self, chats, monkeypatch):
        """Gradio 4.40 takes ``value`` out of the update it is handed
        (``blocks.postprocess_update_dict`` pops it). One update kept at module
        level therefore emptied the chip once and only hid it after that, with
        the picture still in it for the next message -- so each update here is
        spent the way Gradio spends it before the next message is sent."""
        import threading

        import mc_llm_runtime
        import mc_llm_sessions as sessions

        real = mc_llm_runtime.config
        monkeypatch.setattr(mc_llm_runtime, "config", lambda *a, **k: Seeing(real(*a, **k)))
        released = threading.Event()
        asked = []

        def answer(request, cancel):
            asked.append(request)
            released.wait(5)
            yield sessions.Event(sessions.CHUNK, "Seen.")
            yield sessions.Event(sessions.DONE, "Seen.")

        monkeypatch.setattr(sessions, "conversation", answer)
        conversation = chats.new("Ada")
        chats.save(conversation)

        chips = []
        for turn in range(3):
            released.clear()
            frames = mc_llm_chat_panel._send("Ada", conversation.identifier, f"look {turn}",
                                             picture((60 * turn, 30, 30)))
            first = next(frames)
            chips.append(dict(first[CHIP]))
            first[CHIP].pop("value", None)
            released.set()
            for _ in frames:
                pass
            assert ops.drain(timeout=10), "a reply did not finish on its own thread"

        assert chips == [{"value": None, "visible": False}] * 3
        # Each went with its picture, the newest the one the model was shown.
        assert [pictures_sent(request) for request in asked] \
            == [["look 0"], ["look 1"], ["look 2"]]
