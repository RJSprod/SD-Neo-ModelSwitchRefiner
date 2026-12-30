"""@image and @video in a conversation, a video seen once, and what the character saw.

Asked on 2026-12-09: "I need a new tool, something like @media where I can see a list
of media ... Video takes up more space, I never want it to be apart of that list of
everything or even last... Once a video is generated, the only way for the model to see
it should be with the @media tool"; then a library of what the model wrote down about
each video, "on the lens of the character", that can be read, edited and deleted, and
an inline way to "reanalyze this rather than using the existing description".

Everything here runs without PyAV: a video record is the files ``mc_llm_video.keep``
leaves -- the sheet, a clip beside it and its numbers -- written by hand. What a real
clip goes through, from its cut to its description, is ``test_llm_media_video.py``.
"""

from __future__ import annotations

import json
import logging

import pytest

import mc_llm_attachments
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_media as media
import mc_llm_media_api as api
import mc_llm_paths
import mc_llm_video as video
import mc_llm_video_descriptions as library
import mc_llm_window as window_module
import mc_plus
from prompt_master.chat.history import ASSISTANT, USER, Message

KEY = store_module.Key(character="Ada", thread_id="t1")
TIMELINE = "0:00 a red square on grey\n0:04 it slides to the right"


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    service.reset()
    store_module.registry.reset()
    video.forget_metas()
    library.reset()
    from prompt_master.chat.characters import Character, CharacterStore

    characters = CharacterStore(tmp_path / "characters")
    characters.save(Character(name="Ada", context="a reader of maps"))
    characters.save(Character(name="Bea", context="a painter"))
    yield tmp_path
    service.reset()
    store_module.registry.reset()
    video.forget_metas()
    library.reset()


def still(colour=(200, 30, 30), character="Ada") -> str:
    from PIL import Image

    return mc_llm_attachments.store(Image.new("RGB", (24, 18), colour), character)


def fake_video(character="Ada", colour=(10, 200, 30), **numbers) -> str:
    """A video record as :func:`mc_llm_video.keep` leaves one: the sheet, the clip
    beside it and its numbers -- a part of a twenty-second video by default."""
    record = still(colour, character)
    sheet = mc_llm_attachments.locate(record)
    sheet.with_suffix(video.CLIP_SUFFIX).write_bytes(b"RIFF\x00\x00\x00\x00AVI LIST")
    meta = {"kind": "video", "version": 1, "fps": 2, "seconds": 20.0, "frames": 40,
            "width": 640, "height": 360, "tokens": 4522, "start": 0.0, "end": 20.0,
            "source_seconds": 20.0, "source": "ab" * 32, "clock": True}
    meta.update(numbers)
    sheet.with_suffix(video.META_SUFFIX).write_text(json.dumps(meta), encoding="utf-8")
    video.forget_metas()
    return record


def user(text, record="", shown_as="", name=""):
    return Message(role=USER, versions=[text], image_path=record, shown_as=shown_as,
                   image_name=name)


def reply(text="ok"):
    return Message(role=ASSISTANT, versions=[text])


def describe(record, character="Ada", text=TIMELINE, **named):
    meta = video.meta_of(record)
    return library.save(video.identity(record, meta), character, text, meta=meta, **named)


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #


class TestNames:
    def test_a_message_names_the_threads_pictures_and_videos_by_number(self):
        found = media.references("look at @image.3, then @video.12.again and @Video.2")
        assert [(item["kind"], item["number"], item["again"]) for item in found] == [
            ("image", 3, False), ("video", 12, True), ("video", 2, False)]
        assert [item["word"] for item in found] == ["@image.3", "@video.12.again", "@Video.2"]

    def test_again_is_a_videos_alone(self):
        assert media.named("@image.1.again")["again"] is False

    @pytest.mark.parametrize("text", ["mail me@image.3", "https://x.test/@video.2",
                                      "@image.3x", "@image.", "@video", "a.@image.1",
                                      "~/clips/@video.4", "@image.12345"])
    def test_a_name_inside_a_word_or_an_address_is_not_one(self, text):
        assert media.references(text) == []

    def test_the_first_name_is_what_a_message_goes_with(self):
        assert media.named("(@video.2) and @image.1")["word"] == "@video.2"
        assert media.named("nothing named") is None

    def test_media_is_no_macros_name(self):
        import mc_plus_macros

        with pytest.raises(mc_plus_macros.Refused, match="@media names the conversation"):
            mc_plus_macros._check_name("media.list", [])
        assert mc_plus_macros._check_name("medias", []) == "medias"


# --------------------------------------------------------------------------- #
# A video is seen once
# --------------------------------------------------------------------------- #


class TestSeenOnce:
    def test_your_last_message_carries_its_video_and_says_where_it_is(self):
        record = fake_video(start=30.0, end=50.0, source_seconds=90.0)
        history = [user("what happens?", record)]

        (shown,) = media.as_sent(KEY, history)

        assert shown.image_path == record
        assert shown.text == ("[A video (20 s, 0:30–0:50 of 1:30). Each frame shows its time "
                              "in the video in its top-left corner.]\nwhat happens?")

    def test_an_earlier_video_is_what_the_character_wrote_down_about_it(self):
        record = fake_video()
        describe(record)
        history = [user("what happens?", record), reply("It slides."), user("and then?")]

        shown = media.as_sent(KEY, history)

        assert shown[0].image_path == "" and shown[0].image_name == ""
        assert shown[0].text == ("[A video was shown here (20 s, 0:00–0:20). What you saw:\n"
                                 f"{TIMELINE}]\nwhat happens?")
        assert shown[1:] == history[1:]

    def test_with_nothing_written_down_a_line_says_a_video_was_there(self):
        record = fake_video(clock=False)
        history = [user("", record), reply(), user("and then?")]
        assert media.as_sent(KEY, history)[0].text == (
            "[A video was shown here (20 s, 0:00–0:20). You kept no description of it.]")

    def test_a_video_sent_as_its_description_was_watched_before(self):
        record = fake_video()
        describe(record)
        history = [user("this again", record, shown_as=media.DESCRIPTION)]
        (shown,) = media.as_sent(KEY, history)
        assert shown.image_path == ""
        assert shown.text.startswith("[A video you watched before (20 s, 0:00–0:20). "
                                     f"What you saw then:\n{TIMELINE}]")
        assert media.carried(history) is None

    def test_another_characters_description_is_not_this_ones(self):
        record = fake_video()
        describe(record, character="Bea", text="Bea's own account")
        history = [user("watch", record), reply(), user("next")]
        assert "You kept no description" in media.as_sent(KEY, history)[0].text
        bea = store_module.Key(character="Bea", thread_id="t2")
        assert "Bea's own account" in media.as_sent(bea, history)[0].text

    def test_spent_is_the_last_messages_video_as_a_later_message_has_it(self):
        record = fake_video()
        describe(record)
        history = [user("watch", record), reply()]
        assert media.as_sent(KEY, history)[0].image_path == record
        assert media.as_sent(KEY, history, spent=True)[0].image_path == ""

    def test_the_threads_own_messages_are_never_changed(self):
        record = fake_video()
        history = [user("watch", record), reply(), user("next")]
        media.as_sent(KEY, history)
        assert history[0].text == "watch" and history[0].image_path == record

    def test_a_history_as_sent_twice_is_changed_once(self):
        record = fake_video()
        describe(record)
        once = media.as_sent(KEY, [user("watch", record), reply(), user("w", fake_video(
            colour=(1, 2, 3)))])
        twice = media.as_sent(KEY, once)
        assert [message.text for message in twice] == [message.text for message in once]
        assert twice[2].text.count("[A video") == 1

    def test_a_conversation_plus_number_stays_first(self):
        record = fake_video()
        (shown,) = media.as_sent(KEY, [user("[@video.1] what happens?", record)])
        assert shown.text.startswith("[@video.1] [A video (20 s, 0:00–0:20).")
        assert shown.text.endswith("]\nwhat happens?")

    def test_a_picture_is_left_as_it_is(self):
        record = still()
        history = [user("a still", record), reply(), user("next")]
        assert media.as_sent(KEY, history) == history

    def test_where_a_thread_ends(self):
        assert media.ends_on_reply([user("a"), reply()]) is True
        assert media.ends_on_reply([user("a")]) is False
        assert media.ends_on_reply([]) is False

    def test_a_last_message_with_no_video_carries_none(self):
        picture = still()
        history = [user("a", picture), reply(), user("no picture")]
        assert media.carried(history) is None
        assert window_module.stills(history) == {0}

    def test_a_reply_holding_a_picture_is_not_one_of_yours(self):
        record = fake_video()
        answered = Message(role=ASSISTANT, versions=["here"], image_path=record)
        assert media.video_meta(answered) is None
        assert media.as_sent(KEY, [user("a"), answered]) == [user("a"), answered]
        thread_with([user("a"), answered])
        assert media.listing(KEY) == []

    def test_how_a_video_goes_is_decided_as_it_is_sent(self):
        record = fake_video()
        meta = video.meta_of(record)
        assert media.decide("Ada", None) == ""
        assert media.decide("Ada", meta, record) == media.LOOK
        describe(record)
        assert media.decide("Ada", meta, record) == media.DESCRIPTION
        assert media.decide("Ada", meta, record, again=True) == media.AGAIN
        assert media.decide("Bea", meta, record) == media.LOOK


class TestTheWindowAndTheBuilder:
    def test_a_video_is_no_part_of_the_last_or_every_picture(self):
        first, last = still(), still((1, 2, 3))
        history = [user("a", first), reply(), user("b", fake_video()), reply(),
                   user("c", last)]
        assert window_module.stills(history, False) == {4}
        assert window_module.stills(history, True) == {0, 4}

    def test_your_last_message_carries_its_video_beside_the_pictures(self):
        first = still()
        history = [user("a", first), reply(), user("b", fake_video())]
        assert window_module.stills(history, False) == {0, 2}
        assert window_module.stills(history, False, carry=False) == {0}

    def test_a_new_messages_pictures_in_view_are_never_a_video(self):
        history = [user("a", still()), reply(), user("b", fake_video())]
        window = window_module.for_thread("Ada", "t1")
        assert window_module.in_view(history, window, False) == [0]

    def test_the_builder_carries_a_video_beside_the_newest_picture(self):
        from prompt_master.chat.prompt import _limit_images

        messages = [Message(role=USER, versions=["a"], image="data:image/png;base64,AAAA"),
                    Message(role=ASSISTANT, versions=["b"]),
                    Message(role=USER, versions=["c"], image="data:image/png;base64,BBBB"),
                    Message(role=ASSISTANT, versions=["d"]),
                    Message(role=USER, versions=["e"],
                            image="data:video/x-msvideo;base64,CCCC")]
        kept = [keep for _message, keep in _limit_images(messages)]
        assert kept == [False, False, True, False, True]

    def test_the_builders_own_fit_charges_a_video_what_a_still_costs(self):
        """For a caller without a window: a video goes as it is, so it is charged a
        still's price, not the note a picture left behind costs."""
        from prompt_master.chat import prompt

        messages = [Message(role=USER, versions=["a" * 40]),
                    Message(role=ASSISTANT, versions=["b" * 40]),
                    Message(role=USER, versions=["c"], image="data:video/x-msvideo;base64,CCCC")]
        noted = sum(prompt._cost(message) for message in messages)
        stilled = noted - prompt._cost(messages[2]) + prompt._cost(messages[2], still=True)
        assert noted < stilled

        assert prompt._fit(messages, stilled) == messages
        cut = prompt._fit(messages, stilled - 1)
        assert len(cut) < len(messages) and cut[-1] is messages[-1]


# --------------------------------------------------------------------------- #
# The library
# --------------------------------------------------------------------------- #


VIDEO = "ab" * 32 + ":0.0:40"


class TestTheLibrary:
    def test_a_description_is_kept_as_a_text_file_and_found_again(self, data):
        meta = {"start": 30.0, "end": 50.0, "seconds": 20.0, "source_seconds": 90.0,
                "frames": 40}
        kept = library.save(VIDEO, "Ada", f"  {TIMELINE}  \r\n", name="C:/clips/beach.mp4",
                            meta=meta, model="Qwen4")
        assert kept["text"] == TIMELINE and kept["words"] == len(TIMELINE.split())
        assert kept["span"] == "0:30–0:50 of 1:30" and kept["character"] == "Ada"
        assert "file" not in kept and "video" not in kept, "a page is given no file or path"
        files = sorted(path.name for path in (data / library.DIRNAME).iterdir())
        assert files == [f"Ada - beach - {kept['id'][:8]}.txt", "index.json"]
        found = library.find(VIDEO, "Ada")
        assert found["text"] == TIMELINE and found["model"] == "Qwen4"
        assert found == library.get(kept["id"])

    def test_another_data_folder_is_read_as_itself(self, data, monkeypatch, tmp_path_factory):
        import os
        import shutil

        library.save(VIDEO, "Ada", TIMELINE, model="Qwen4")
        assert library.listing()[0]["model"] == "Qwen4"
        index = library.root() / library.INDEX_NAME
        other = tmp_path_factory.mktemp("other-data")
        shutil.copytree(library.root(), other / library.DIRNAME)
        moved = other / library.DIRNAME / library.INDEX_NAME
        # The same size and the same time to the nanosecond: only its folder differs.
        moved.write_text(index.read_text(encoding="utf-8").replace("Qwen4", "Gemma"),
                         encoding="utf-8")
        stat = index.stat()
        os.utime(moved, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert (moved.stat().st_size, moved.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
        monkeypatch.setattr(mc_llm_paths, "data_root", lambda: other)
        assert library.listing()[0]["model"] == "Gemma"

    def test_it_belongs_to_one_character_and_one_part_of_one_video(self):
        library.save(VIDEO, "Ada", TIMELINE)
        assert library.find(VIDEO, "Bea") is None
        assert library.find("ab" * 32 + ":10.0:40", "Ada") is None
        assert library.find("", "Ada") is None
        assert library.entry_id(VIDEO, "Ada") != library.entry_id(VIDEO, "Bea")

    def test_written_again_it_replaces_what_was_there(self, data):
        first = library.save(VIDEO, "Ada", "first", name="a.mp4")
        second = library.save(VIDEO, "Ada", "second", name="b.mp4")
        assert first["id"] == second["id"]
        assert library.find(VIDEO, "Ada")["text"] == "second"
        texts = [path.name for path in (data / library.DIRNAME).glob("*.txt")]
        assert texts == [f"Ada - b - {second['id'][:8]}.txt"], "the old file goes"

    def test_an_edit_is_marked_and_kept(self):
        kept = library.save(VIDEO, "Ada", TIMELINE)
        edited = library.edit(kept["id"], "0:00 a blue square")
        assert edited["edited"] is True and edited["words"] == 4
        assert library.find(VIDEO, "Ada")["text"] == "0:00 a blue square"
        with pytest.raises(library.DescriptionError, match="Delete it instead"):
            library.edit(kept["id"], "   ")
        with pytest.raises(library.DescriptionError, match="not in the library"):
            library.edit("nope", "words")

    def test_deleted_it_is_gone_with_its_picture(self, data):
        sheet = data / "sheet.jpg"
        sheet.write_bytes(b"jpeg")
        kept = library.save(VIDEO, "Ada", TIMELINE, sheet=sheet)
        assert library.thumb(kept["id"]).read_bytes() == b"jpeg"
        assert library.delete(kept["id"]) is True
        assert library.find(VIDEO, "Ada") is None and library.thumb(kept["id"]) is None
        assert [path.name for path in (data / library.DIRNAME).iterdir()] == ["index.json"]
        assert library.delete(kept["id"]) is False

    def test_one_kept_without_a_picture_has_none(self, data):
        kept = library.save(VIDEO, "Ada", TIMELINE)
        assert library.thumb(kept["id"]) is None
        assert library.listing()[0]["thumb"] is False

    def test_a_text_file_taken_out_by_hand_is_no_description(self, data):
        kept = library.save(VIDEO, "Ada", TIMELINE)
        next((data / library.DIRNAME).glob("*.txt")).unlink()
        assert library.find(VIDEO, "Ada") is None and library.get(kept["id"]) is None
        assert library.listing() == []
        # Nor is it written again by an edit from a page that still shows it.
        with pytest.raises(library.DescriptionError, match="not in the library any more"):
            library.edit(kept["id"], "0:00 a blue square")
        assert list((data / library.DIRNAME).glob("*.txt")) == []

    def test_a_text_file_emptied_by_hand_is_no_description(self, data):
        kept = library.save(VIDEO, "Ada", TIMELINE)
        next((data / library.DIRNAME).glob("*.txt")).write_text("  \n\n", encoding="utf-8")
        assert library.find(VIDEO, "Ada") is None and library.get(kept["id"]) is None
        assert library.listing() == []

    def test_an_entry_whose_file_name_was_changed_by_hand_reads_nothing(self, data):
        kept = library.save(VIDEO, "Ada", TIMELINE)
        index = data / library.DIRNAME / library.INDEX_NAME
        found = json.loads(index.read_text())
        found["entries"][kept["id"]]["file"] = "../outside"
        index.write_text(json.dumps(found))
        # A file there to be read, were the name followed out of the library's folder.
        (data / "outside.txt").write_text("not a description", encoding="utf-8")
        (data / "outside.jpg").write_bytes(b"not its picture")
        library.reset()
        assert library.get(kept["id"]) is None and library.thumb(kept["id"]) is None
        assert library.listing() == []

    def test_the_list_is_newest_first_with_the_start_of_each(self, monkeypatch):
        clock = iter([100.0, 200.0, 300.0])
        monkeypatch.setattr(library.time, "time", lambda: next(clock))
        library.save("v:1", "Ada", "old")
        library.save("v:2", "Bea", "x " * 200)
        library.save("v:3", "Ada", "new")
        assert [entry["character"] for entry in library.listing()] == ["Ada", "Bea", "Ada"]
        assert [entry["preview"] for entry in library.listing("Ada")] == ["new", "old"]
        (long,) = library.listing("Bea")
        assert len(long["preview"]) == library.PREVIEW_CHARS + 1 and long["preview"][-1] == "…"
        assert long["thumb"] is False and "text" not in long

    def test_what_is_kept_is_trimmed_and_bounded(self):
        assert library.clean("  a  \r\nb\t \n\n") == "a\nb"
        assert len(library.clean("x" * (library.MAX_CHARS + 50))) == library.MAX_CHARS
        with pytest.raises(library.DescriptionError):
            library.save(VIDEO, "Ada", " \n ")
        with pytest.raises(library.DescriptionError):
            library.save("", "Ada", TIMELINE)

    def test_every_change_moves_its_revision_on(self):
        before = library.revision()
        kept = library.save(VIDEO, "Ada", TIMELINE)
        assert library.revision() > before
        before = library.revision()
        library.edit(kept["id"], "other")
        assert library.revision() > before
        before = library.revision()
        library.delete(kept["id"])
        assert library.revision() > before

    def test_a_damaged_index_is_read_as_empty_and_said(self, data, caplog):
        (data / library.DIRNAME).mkdir()
        (data / library.DIRNAME / library.INDEX_NAME).write_text("{not json")
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            assert library.listing() == []
        assert any("could not be read" in record.getMessage() for record in caplog.records)
        library.save(VIDEO, "Ada", TIMELINE)
        assert library.find(VIDEO, "Ada")["text"] == TIMELINE

    def test_the_log_says_nothing_of_the_words_or_the_name(self, caplog):
        with caplog.at_level(logging.INFO, logger="model_chain"):
            kept = library.save(VIDEO, "Ada", "secret plans", name="holiday.mp4")
            library.edit(kept["id"], "more secret plans")
            library.delete(kept["id"])
        said = " ".join(record.getMessage() for record in caplog.records)
        assert "secret" not in said and "holiday" not in said
        assert "a video description was kept (2 words)" in said


# --------------------------------------------------------------------------- #
# The question after the reply
# --------------------------------------------------------------------------- #


class TestTheQuestion:
    def test_the_times_are_read_off_each_frame_when_it_carries_them(self):
        asked = ops.describe_instruction({"start": 30.0, "end": 50.0, "source_seconds": 90.0,
                                          "clock": True})
        assert "It was 0:30–0:50 of 1:30 of the video." in asked
        assert "top-left corner of each frame is its time in the video" in asked
        assert "two frames a second and heard nothing" in asked
        assert asked.endswith("Write only the timeline.")

    def test_a_clip_without_a_clock_is_told_where_it_starts(self):
        asked = ops.describe_instruction({"start": 30.0, "end": 50.0, "source_seconds": 90.0})
        assert "which is 0:30 in the video: add that to them" in asked
        whole = ops.describe_instruction({"start": 0.0, "end": 20.0, "source_seconds": 20.0})
        assert "Use the times you were given." in whole
        assert "It was 0:00–0:20 of the video." in whole and "add that" not in whole

    def test_it_goes_after_the_reply_on_the_replys_own_wire(self, monkeypatch):
        import mc_llm_sessions as sessions

        monkeypatch.setattr(ops, "_context_size", lambda: 32768)
        thinking = {"chat_template_kwargs": {"reasoning_effort": "high"}}
        asked = sessions.ChatRequest(
            messages=[{"role": "system", "content": "You are Ada."},
                      {"role": "user", "content": [{"type": "text", "text": "watch"}]},
                      {"role": "assistant", "content": "*leans in*"}],
            needs_vision=True, needs_video=True, conversation="Ada/t1", thinking=thinking)
        operation = type("Operation", (), {"request": asked})()

        found = ops._describe_request(operation, "*leans in* It slides.",
                                      {"start": 0.0, "end": 20.0, "source_seconds": 20.0,
                                       "clock": True})

        assert found.messages[:2] == asked.messages[:2]
        assert found.messages[2] == {"role": "assistant", "content": "*leans in* It slides."}
        assert found.messages[3]["role"] == "user"
        assert found.messages[3]["content"].startswith("Write down what you saw")
        assert len(found.messages) == 4, "the reply's own start gives way to the whole reply"
        # The reply's own effort, its prompt's first line, and no thinking (2026-12-24).
        assert found.thinking == dict(thinking, reasoning_budget_tokens=0)
        assert "reasoning_budget_tokens" not in asked.thinking
        assert found.max_tokens == ops.DESCRIBE_TOKENS
        assert found.prefilled is True and found.conversation == "Ada/t1"
        assert found.needs_video is True and found.needs_vision is True
        assert found.temperature == ops.DESCRIBE_TEMPERATURE


# --------------------------------------------------------------------------- #
# What the pages draw
# --------------------------------------------------------------------------- #


def thread_with(messages, character="Ada", identifier="t1"):
    from prompt_master.chat.history import ChatStore

    chats = ChatStore(mc_llm_paths.data_root() / "chats")
    conversation = chats.new(character)
    conversation.identifier = identifier
    for message in messages:
        conversation.messages.append(message)
    chats.save(conversation)
    return conversation


class TestWhatTheCharacterSaw:
    def test_a_reply_to_a_described_video_carries_it(self):
        record = fake_video()
        kept = describe(record)
        conversation = thread_with([user("watch", record), reply("It slides."),
                                    user("ok"), reply()])

        found = service.saw_of(conversation, 1)

        assert found == {"id": kept["id"], "character": "Ada", "span": "0:00–0:20",
                         "text": TIMELINE, "written": kept["written"],
                         "changed": kept["changed"], "edited": False,
                         "words": kept["words"], "model": "", "shown_as": media.LOOK}
        assert service.saw_of(conversation, 3) is None, "a message without a video"
        assert service.saw_of(conversation, 0) is None, "your message is no reply"
        assert service.saw_of(conversation, 9) is None

    def test_the_meter_reads_what_was_written_down_as_it_changes(self, monkeypatch):
        """A description is written after its reply is saved and may be edited or
        deleted later, none of which moves the thread's revision: the meter counts it
        again each time all the same."""
        monkeypatch.setattr(ops, "_context_size", lambda: 32768)
        record = fake_video()
        thread_with([user("watch", record, shown_as=media.LOOK), reply("It slides.")])
        ops._readings.clear()
        try:
            nothing = ops.context_reading(KEY)["used"]
            kept = describe(record, text="0:00 " + "a red ball rolls across the floor. " * 30)
            written = ops.context_reading(KEY)["used"]
            assert written > nothing
            assert library.delete(kept["id"])
            assert ops.context_reading(KEY)["used"] == nothing
        finally:
            ops._readings.clear()

    def test_compaction_summarizes_a_video_from_what_was_written_down(self, monkeypatch):
        """Compaction's frame sends words alone: a video goes into the summary as what
        the character wrote down about it, as every prompt the thread builds sends it."""
        import threading

        import mc_llm_compact as compact

        monkeypatch.setattr(ops, "_context_size", lambda: 32768)
        record = fake_video()
        describe(record, text="0:00 a red ball rolls across the floor")
        thread_with([user("watch", record, shown_as=media.LOOK), reply("It slides."),
                     user("ok"), reply("Fine."), user("and now?"), reply("Sure.")])
        sent, asked = [], threading.Event()

        def run(key, job, wire, *rest):
            sent.append(wire)
            asked.set()

        monkeypatch.setattr(compact, "_run", run)
        compact.reset()
        try:
            compact.start(KEY, 1, 200)
            assert asked.wait(10), "nothing was asked"
        finally:
            compact.reset()

        first = [message["content"] for message in sent[0] if message["role"] == "user"][0]
        assert "What you saw:\n0:00 a red ball rolls across the floor" in first
        assert first.endswith("watch")

    def test_the_snapshot_puts_it_under_the_reply(self):
        record = fake_video()
        describe(record)
        conversation = thread_with([user("watch", record), reply("It slides.")])
        found = service.snapshot("Ada", conversation.identifier)
        assert "saw" not in found["messages"][0]
        assert found["messages"][1]["saw"]["text"] == TIMELINE

    def test_llm_studio_draws_it_folded_under_the_reply_and_never_while_it_is_written(self):
        import mc_llm_chat_panel as panel

        record = fake_video()
        describe(record)
        conversation = thread_with([user("watch", record), reply("It slides.")])

        rows, *_ = panel._view(conversation)
        assert 'data-mc-saw="' in rows[-1][1] and "What Ada saw" in rows[-1][1]
        assert "data-mc-saw" not in str(rows[0][0])
        rows, *_ = panel._view(conversation, live={1: ("It sl", True)})
        assert "data-mc-saw" not in str(rows[-1][1])

    def test_the_box_is_one_line_escaped_with_its_two_actions(self):
        import mc_llm_chat_panel as panel

        drawn = panel._folded_saw({"id": "e1", "character": "<Ada>", "span": "0:00–0:20",
                                   "edited": True,
                                   "text": "0:00 a <b>bold</b> move\n0:02 \u2061x\u2062 \u2063"})
        assert "\n" not in drawn
        assert drawn.startswith('<details class="mc-llm-saw" data-mc-saw="e1">')
        assert "What &lt;Ada&gt; saw" in drawn and "0:00–0:20 · edited" in drawn
        assert "0:00 a &lt;b&gt;bold&lt;/b&gt; move<br>0:02 x " in drawn
        assert not any(mark in drawn for mark in "\u2061\u2062\u2063")
        assert drawn.count('role="button"') == 2 and "<button" not in drawn
        assert 'data-mc-saw-action="edit"' in drawn and 'data-mc-saw-action="delete"' in drawn
        assert "open" not in drawn.split(">", 1)[0], "drawn shut: the page keeps it open"
        assert panel._folded_saw(None) == ""
        assert panel._folded_saw({"id": "e1", "text": "  "}) == ""
        assert panel._folded_saw({"text": "words"}) == ""

    def test_more_lists_the_characters_descriptions(self):
        import mc_llm_chat_panel as panel

        none = panel._descriptions_row("Ada")
        assert "What each character saw in its videos" in none
        library.save("v:1", "Ada", "a")
        library.save("v:2", "Ada", "b")
        library.save("v:3", "Bea", "c")
        drawn = panel._descriptions_row("Ada")
        assert "2 by Ada" in drawn
        assert 'data-mc-library="video-descriptions"' in drawn
        assert 'data-mc-library-character="Ada"' in drawn
        assert 'data-mc-library-character="&lt;x&gt;"' in panel._descriptions_row("<x>")
        assert panel._descriptions_row("Ada") in panel._more_rows("Ada", "t1")


# --------------------------------------------------------------------------- #
# The list
# --------------------------------------------------------------------------- #


class TestTheList:
    def test_a_thread_is_numbered_in_order_and_listed_newest_first(self):
        first, clip, last = still(), fake_video(), still((9, 9, 9))
        describe(clip)
        thread_with([user("a", first), reply(), user("b", clip), reply(), user("c", last),
                     reply()])

        items = media.listing(KEY)

        assert [item["name"] for item in items] == ["image.2", "video.1", "image.1"]
        assert mc_plus.state(KEY)["pictures"] == {first: 1, last: 2}
        assert mc_plus.state(KEY)["videos"] == {clip: 1}
        shown = items[1]
        assert shown["label"] == "Your video" and shown["cut"] is True
        assert shown["tokens"] == 4522 and shown["seconds"] == 20.0
        assert shown["span"] == "0:00–0:20"
        assert shown["described"]["character"] == "Ada" and "text" not in shown["described"]
        # Translated on 2026-12-10: a video's thumbnail was its contact sheet; it is
        # its first frame ("can we get first frames as the thumb on @video").
        assert shown["thumb"] == mc_llm_attachments.serving_url(clip) + "?first=1"
        assert items[0]["label"] == "Your picture" and items[0]["described"] is None
        # A list's tile is the record at 640; a full view the picture as attached.
        assert items[0]["thumb"] == mc_llm_attachments.serving_url(last, whole=False)
        assert items[0]["url"] == mc_llm_attachments.serving_url(last)

    def test_the_list_is_the_newest_sixty(self):
        from PIL import Image

        def pattern(index):
            # Each a different picture: its number's bits as black and white squares.
            made = Image.new("RGB", (32, 8), (255, 255, 255))
            for bit in range(8):
                if index >> bit & 1:
                    made.paste((0, 0, 0), (bit * 4, 0, bit * 4 + 4, 8))
            return mc_llm_attachments.store(made, "Ada")

        records = [pattern(index) for index in range(media.MOST_LISTED + 1)]
        assert len(set(records)) == media.MOST_LISTED + 1
        thread_with([user(str(index), record) for index, record in enumerate(records)])
        items = media.listing(KEY)
        assert len(items) == media.MOST_LISTED
        assert items[0]["name"] == f"image.{media.MOST_LISTED + 1}"
        assert items[-1]["name"] == "image.2"

    def test_what_a_macro_made_says_which_macro(self, monkeypatch):
        import mc_plus_jobs

        mine = still()
        thread_with([user("make one", mine), reply("done")])
        mc_plus.alias(KEY, "image", "plus:j0123456789abcdef:0", 2)
        monkeypatch.setattr(mc_plus_jobs, "for_thread", lambda key, conversation=None: [
            {"id": "j0123456789abcdef", "macro": "krea.cat", "outputs": [
                {"number": 2, "kind": "image", "url": "/made/picture"},
                {"number": 1, "kind": "video", "url": "/made/video"}]}])
        found = {item["name"]: item for item in media.listing(KEY)}
        assert found["image.1"]["label"] == "Your picture"
        assert (found["image.2"]["label"], found["image.2"]["thumb"]) == (
            "Made by @krea.cat", "/made/picture")
        # Translated on 2026-12-10: a video a macro made had no thumbnail until it
        # was cut; it is its first frame, its card's small copy.
        assert (found["video.1"]["label"], found["video.1"]["thumb"], found["video.1"]["cut"]) == (
            "Made by @krea.cat", "/made/video?small=1", False)

    def test_what_a_macro_made_is_listed_where_its_reply_is(self, monkeypatch):
        import mc_plus_jobs

        later = still((9, 9, 9))
        thread_with([user("make one"), reply("made it"), user("and this", later), reply()])
        monkeypatch.setattr(mc_plus, "kept_jobs", lambda conversation: {
            mc_plus.digest("made it"): ["j0123456789abcdef"]})
        monkeypatch.setattr(mc_plus_jobs, "for_thread", lambda key, conversation=None: [
            {"id": "j0123456789abcdef", "macro": "krea.cat", "outputs": [
                {"number": 2, "kind": "image", "url": "/made/picture"}]}])
        assert [item["name"] for item in media.listing(KEY)] == ["image.1", "image.2"], \
            "the macro's picture came in before your later one"

    def test_a_picture_sent_again_is_listed_where_it_was_last_sent(self):
        first, second = still(), still((9, 9, 9))
        thread_with([user("a", first), reply(), user("b", second), reply(),
                     user("this one again", first), reply()])
        assert [item["name"] for item in media.listing(KEY)] == ["image.1", "image.2"]

    def test_a_number_is_kept_for_the_threads_life(self):
        first = still()
        thread_with([user("a", first), reply()])
        assert media.listing(KEY)[0]["name"] == "image.1"
        mc_plus.number_pictures(KEY, ["other"])
        assert media.listing(KEY)[0]["name"] == "image.1"

    def test_a_name_resolves_to_the_record_it_numbers(self):
        clip = fake_video()
        thread_with([user("b", clip), reply()])
        found = media.resolve(KEY, "Ada", media.named("@video.1.again"))
        assert found.record == clip and found.video and found.again
        assert found.meta["frames"] == 40
        with pytest.raises(media.MediaRefused, match="There is no @image.4 in this"):
            media.resolve(KEY, "Ada", media.named("@image.4"))

    def test_a_picture_whose_file_is_gone_is_said(self):
        first = still()
        thread_with([user("a", first), reply()])
        mc_llm_attachments.locate(first).unlink()
        with pytest.raises(media.MediaRefused, match="no longer on disk"):
            media.resolve(KEY, "Ada", media.named("@image.1"))

    def test_a_thread_is_found_by_its_own_id(self):
        thread_with([user("a"), reply()], character="Ada", identifier="t1")
        folder = mc_llm_paths.data_root() / "chats" / "Bea"
        folder.mkdir(parents=True, exist_ok=True)
        # A file whose name is a thread's but whose record is another's.
        (folder / "t2.json").write_text(json.dumps({"id": "t9", "character": "Bea"}),
                                        encoding="utf-8")
        assert media.character_of("t1") == "Ada"
        assert media.character_of("t2") == ""
        assert media.character_of("") == ""


class TestTheGallery:
    """Conversation+'s Gallery, 2026-12-11: "a media gallery view for all the media
    grouped by its thread ... a mixed gallery of both images and videos ... if I tap on
    one, I should see the video start playing. Otherwise, it's the first frame." Each
    item says what a full view shows (``url``), a small copy for its tile (``tile``) and
    whether it plays (``playable``)."""

    def test_each_item_says_what_it_shows_full_small_and_whether_it_plays(self, monkeypatch):
        import mc_plus_jobs

        mine, clip = still(), fake_video()
        thread_with([user("look", mine), reply(), user("watch", clip), reply("done")])
        monkeypatch.setattr(mc_plus_jobs, "for_thread", lambda key, conversation=None: [
            {"id": "j0123456789abcdef", "macro": "krea.cat", "outputs": [
                {"number": 2, "kind": "image", "url": "/made/picture"},
                {"number": 2, "kind": "video", "url": "/made/video"}]}])
        found = {item["name"]: item for item in media.listing(KEY)}
        served = mc_llm_attachments.serving_url(mine)
        small = mc_llm_attachments.serving_url(mine, whole=False)
        assert {key: found["image.1"][key] for key in ("url", "tile", "playable")} == {
            "url": served, "tile": small, "playable": False}
        # A clip of yours is kept for the model as frames, which no browser plays: it is
        # shown as its first frame.
        first = mc_llm_attachments.serving_url(clip) + "?first=1"
        assert {key: found["video.1"][key] for key in ("url", "tile", "playable")} == {
            "url": first, "tile": first, "playable": False}
        assert {key: found["image.2"][key] for key in ("url", "tile", "playable")} == {
            "url": "/made/picture", "tile": "/made/picture?small=1", "playable": False}
        assert {key: found["video.2"][key] for key in ("url", "tile", "playable")} == {
            "url": "/made/video", "tile": "/made/video?small=1", "playable": True}

    def test_a_macros_video_sent_again_is_shown_from_what_the_macro_made(self, monkeypatch):
        import mc_plus_jobs

        clip = fake_video()
        thread_with([user("make one"), reply("made it"), user("this again", clip), reply()])
        mc_plus.alias(KEY, "video", clip, 1)
        monkeypatch.setattr(mc_plus_jobs, "for_thread", lambda key, conversation=None: [
            {"id": "j0123456789abcdef", "macro": "ltx.move", "outputs": [
                {"number": 1, "kind": "video", "url": "/made/video?x=1"}]}])
        (item,) = media.listing(KEY)
        assert (item["name"], item["url"], item["tile"], item["playable"]) == (
            "video.1", "/made/video?x=1", "/made/video?x=1&small=1", True)

    def test_a_characters_threads_each_a_group_newest_first_its_media_oldest_first(self):
        older = thread_with([user("a", still((1, 1, 1))), reply(), user("b", still((2, 2, 2))),
                             reply()], identifier="t1")
        newer = thread_with([user("c", still((3, 3, 3))), reply()], identifier="t2")
        thread_with([user("d", still((4, 4, 4))), reply()], identifier="t3")
        thread_with([user("e", still((5, 5, 5), "Bea")), reply()], character="Bea",
                    identifier="t4")
        empty = thread_with([user("nothing"), reply()], identifier="t5")
        for conversation in (older, newer, empty):
            mc_plus.set_state(store_module.Key(character="Ada", thread_id=conversation.identifier),
                              on=True)
        mc_plus.set_state(store_module.Key(character="Bea", thread_id="t4"), on=True)
        import os
        import time

        # The newer thread was written last: it comes first, as the room lists them.
        stamp = time.time()
        for conversation, at in ((older, stamp - 60), (newer, stamp)):
            path = mc_llm_paths.data_root() / "chats"
            for found in path.rglob(conversation.identifier + "*"):
                os.utime(found, (at, at))
        service.reset()
        groups = media.gallery("Ada")
        # t3 is not a Conversation+ thread, t4 is Bea's, and t5 has nothing to show.
        assert [group["thread_id"] for group in groups] == ["t2", "t1"]
        assert [item["name"] for item in groups[1]["items"]] == ["image.1", "image.2"]
        assert groups[1]["title"] == next(thread["title"] for thread in service.threads("Ada")
                                          if thread["thread_id"] == "t1")
        assert media.gallery("") == []

    def test_a_thread_that_cannot_be_read_is_left_out(self, monkeypatch):
        thread_with([user("a", still()), reply()], identifier="t1")
        thread_with([user("b", still((7, 7, 7))), reply()], identifier="t2")
        for identifier in ("t1", "t2"):
            mc_plus.set_state(store_module.Key(character="Ada", thread_id=identifier), on=True)
        listing = media.listing

        def refuses(key, most=media.MOST_LISTED, **kwargs):
            if key.thread_id == "t1":
                raise store_module.StoreRefusal("damaged")
            return listing(key, most=most, **kwargs)

        monkeypatch.setattr(media, "listing", refuses)
        assert [group["thread_id"] for group in media.gallery("Ada")] == ["t2"]

    def test_what_two_threads_carry_is_listed_once_by_the_first(self):
        # 2026-12-14: "When I look into Gallery, I see the same media over and over":
        # a branch copies the messages before it, and what they carry is one file.
        same, other = still(), still((7, 7, 7))
        thread_with([user("a", same), reply()], identifier="t1")
        thread_with([user("a", same), reply(), user("b", other), reply()], identifier="t2")
        for identifier in ("t1", "t2"):
            mc_plus.set_state(store_module.Key(character="Ada", thread_id=identifier), on=True)
        groups = {group["thread_id"]: group["items"] for group in media.gallery("Ada")}
        served = mc_llm_attachments.serving_url
        assert [item["url"] for item in groups["t1"]] == [served(same)]
        assert [item["url"] for item in groups["t2"]] == [served(other)]
        assert all("same" not in item for items in groups.values() for item in items)

    def test_what_a_macro_made_held_from_another_thread_is_one_picture_there(self):
        from PIL import Image
        import io

        raw = io.BytesIO()
        Image.new("RGB", (8, 8), (1, 2, 3)).save(raw, format="PNG")
        made = "plus:j0123456789abcdef:1"
        found = media.Found(kind="image", number=0, word="A picture from another thread",
                            picture=raw.getvalue(), alias=made,
                            source=store_module.Key(character="Ada", thread_id="t2"),
                            source_number=3)
        record = media.keep(found, KEY, "Ada")
        numbers = mc_plus.state(KEY)["pictures"]
        assert numbers[record] == numbers[made] == 1

    def test_a_thread_shows_every_one_with_the_message_it_came_in(self, monkeypatch):
        records = [still((index * 50, 0, 0)) for index in range(5)]
        assert len(set(records)) == 5
        thread_with([user(str(index), record) for index, record in enumerate(records)])
        mc_plus.set_state(KEY, on=True)
        monkeypatch.setattr(media, "MOST_LISTED", 3)
        (group,) = media.gallery("Ada")
        assert [item["name"] for item in group["items"]] == [f"image.{n}" for n in range(1, 6)]
        assert [(item["index"], item["version"]) for item in group["items"]] == [(n, 0) for n in range(5)]


class TestConversationPlusCountsAVideoAsOne:
    """A Conversation+ thread numbers what you send for its model to read: a video is
    ``[@video.N]`` on a count of its own, never one of the ``@image.N`` its macros are
    handed as a picture."""

    def test_the_model_reads_a_video_by_its_own_number(self):
        mc_plus.set_state(KEY, on=True)
        first, clip, last = still(), fake_video(), still((9, 9, 9))
        history = [user("look", first), reply(), user("watch", clip), reply(),
                   user("and this", last)]

        shown = mc_plus.labelled(KEY, history)

        assert [message.text for message in shown] == [
            "[@image.1] look", "ok", "[@video.1] watch", "ok", "[@image.2] and this"]
        assert mc_plus.state(KEY)["pictures"] == {first: 1, last: 2}
        assert mc_plus.state(KEY)["videos"] == {clip: 1}

    def test_a_video_is_no_picture_for_a_macro(self):
        mc_plus.set_state(KEY, on=True)
        clip = fake_video()

        found = mc_plus.decide(KEY, [user("make one like this", clip)], "image")

        assert found["plus"] is True and found["picture"] == ""
        assert mc_plus.state(KEY)["pictures"] == {}
        picture = still()
        found = mc_plus.decide(KEY, [user("make one like this", picture)], "image")
        assert found["picture"] == "@image.1"

    def test_a_replys_macros_are_given_your_picture_and_never_your_video(self, monkeypatch):
        import types

        import mc_plus_jobs

        mc_plus.set_state(KEY, on=True)
        made = []
        monkeypatch.setattr(mc_plus_jobs, "create",
                            lambda key, calls, ids, **named: made.append(named["given"]))
        operation = types.SimpleNamespace(key=KEY)
        clip, picture = fake_video(), still()

        for record in (clip, picture):
            ops._plus_jobs(operation, {"plus_ids": ["m1"], "plus_calls": [{"name": "m"}],
                                       "history": [user("make one like this", record), reply()]})

        assert made == ["", "@image.1"]
        assert mc_plus.state(KEY)["pictures"] == {picture: 1}

    def test_the_snapshot_names_your_video_by_its_own_number(self):
        """What the room's badge on your message says: @video.N for a video."""
        mc_plus.set_state(KEY, on=True)
        clip, picture = fake_video(), still()
        thread_with([user("watch", clip), reply(), user("and this", picture), reply()])
        mc_plus.number_videos(KEY, [clip])
        mc_plus.number_pictures(KEY, [picture])

        rows = service.snapshot("Ada", "t1")["messages"]

        assert rows[0].get("plus_video") == 1 and "plus_picture" not in rows[0]
        assert rows[2].get("plus_picture") == 1 and "plus_video" not in rows[2]

    def test_a_number_given_again_is_the_one_it_had(self):
        mc_plus.alias(KEY, "video", "made.png", 3)
        assert mc_plus.state(KEY)["videos"] == {"made.png": 3}
        mc_plus.alias(KEY, "video", "made.png", 5)
        mc_plus.alias(KEY, "image", "still.png", 2)
        mc_plus.alias(KEY, "image", "", 4)
        mc_plus.alias(KEY, "image", "zero.png", 0)
        assert mc_plus.state(KEY)["videos"] == {"made.png": 3}
        assert mc_plus.state(KEY)["pictures"] == {"still.png": 2}


# --------------------------------------------------------------------------- #
# Over HTTP
# --------------------------------------------------------------------------- #


class TestTheAnswers:
    def test_a_threads_media(self):
        thread_with([user("a", still()), reply()])
        assert api.media("Ada", "t1")[0] == 200
        status, found = api.media("Ada", "t1")
        assert found["words"] == ["media", "image", "video"]
        assert [item["name"] for item in found["items"]] == ["image.1"]
        assert api.media("", "")[0] == 400
        assert api.media("Ada", "gone")[0] == 404
        assert api.media("", "gone")[0] == 400, "no character for a thread that is not there"

    def test_a_thread_alone_is_enough(self):
        """LLM Studio's send box knows its thread and not its character."""
        thread_with([user("a", still()), reply()], character="Bea", identifier="t9")
        status, found = api.media("", "t9")
        assert status == 200 and [item["name"] for item in found["items"]] == ["image.1"]

    def test_the_library(self):
        kept = library.save(VIDEO, "Ada", TIMELINE)
        library.save("v:2", "Bea", "b")
        assert len(api.descriptions()[1]["entries"]) == 2
        assert [entry["character"] for entry in api.descriptions("Ada")[1]["entries"]] == ["Ada"]
        assert api.description(kept["id"])[1]["entry"]["text"] == TIMELINE
        assert api.description("nope")[0] == 404

    def test_an_edit_and_a_delete(self):
        kept = library.save(VIDEO, "Ada", TIMELINE)
        assert api.edit(kept["id"], {})[0] == 400
        assert api.edit(kept["id"], {"text": " "})[0] == 400
        assert api.edit("nope", {"text": "x"})[0] == 404
        status, found = api.edit(kept["id"], {"text": "changed"})
        assert status == 200 and found["entry"]["edited"] is True
        assert api.delete(kept["id"]) == (200, {"ok": True})
        assert api.delete(kept["id"])[0] == 404

    def test_the_routes_are_registered_once_where_the_others_are(self, monkeypatch):
        added = []

        class App:
            routes = []

            def add_api_route(self, path, handler, methods):
                added.append((path, tuple(methods)))
                self.routes.append(type("Route", (), {"path": path})())

        monkeypatch.setattr(api, "Request", object)
        monkeypatch.setattr(api, "JSONResponse", object)
        app = App()
        assert api.install(None, app) is True
        assert api.install(None, app) is True
        assert added == [(api.MEDIA_ROUTE, ("GET",)), (api.NOTES_ROUTE, ("GET",)),
                         (api.NOTE_ROUTE, ("GET", "PUT", "DELETE")),
                         (api.NOTE_THUMB_ROUTE, ("GET",)), (api.DESCRIPTIONS_ROUTE, ("GET",)),
                         (api.DESCRIPTION_ROUTE, ("GET", "PUT", "DELETE")),
                         (api.THUMB_ROUTE, ("GET",))]
        assert api.install(None, None) is False

    def test_over_a_real_app_behind_the_conversations_key(self, data):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import mc_llm_conversation_api as conversation

        app = fastapi.FastAPI()
        assert api.install(None, app) is True
        client = testclient.TestClient(app)
        key = {conversation.HEADER: conversation.session_token()}
        sheet = data / "sheet.jpg"
        sheet.write_bytes(b"\xff\xd8jpeg")
        kept = library.save(VIDEO, "Ada", TIMELINE, sheet=sheet)
        entry = f"{api.DESCRIPTIONS_ROUTE}/{kept['id']}"

        assert client.get(api.DESCRIPTIONS_ROUTE).status_code == 401
        assert client.get(f"{api.MEDIA_ROUTE}?character=Ada&thread=t1").status_code == 401
        assert client.get(api.DESCRIPTIONS_ROUTE, headers=key).json()["entries"][0]["id"] \
            == kept["id"]
        assert client.get(f"{api.DESCRIPTIONS_ROUTE}?character=Bea",
                          headers=key).json()["entries"] == []
        assert client.get(entry, headers=key).json()["entry"]["text"] == TIMELINE
        assert client.get(f"{entry}/thumb", headers=key).content == b"\xff\xd8jpeg"
        assert client.put(entry, headers=key, json={"text": "new"}).json()["entry"]["edited"]
        assert client.delete(entry, headers=key).json() == {"ok": True}
        assert client.get(f"{entry}/thumb", headers=key).status_code == 404
        thread_with([user("a", still()), reply()])
        listed = client.get(f"{api.MEDIA_ROUTE}?character=Ada&thread=t1", headers=key).json()
        assert [item["name"] for item in listed["items"]] == ["image.1"]


class TestTheCommandsRouteRunsOffTheLoop:
    """A message naming a video a macro made has it cut before it is saved, which is
    blocking work: the commands route runs it on Starlette's pool, never on the loop
    that answers every other request (CLAUDE.md, "A blocking read in an async def
    route blocks every other request")."""

    def test_the_command_runs_on_another_thread(self):
        pytest.importorskip("starlette")
        import asyncio
        import threading

        import mc_llm_conversation_api as conversation

        async def go():
            loop_thread = threading.current_thread()
            ran = await conversation._off_loop(lambda: threading.current_thread())
            return loop_thread, ran

        loop_thread, ran = asyncio.run(go())
        assert ran is not loop_thread

    def test_the_route_awaits_it(self, monkeypatch):
        fastapi = pytest.importorskip("fastapi")
        testclient = pytest.importorskip("fastapi.testclient")
        import threading

        import mc_llm_conversation_api as conversation

        seen = {}

        def commands(body):
            seen["thread"] = threading.current_thread()
            return {"ok": True}, 200

        monkeypatch.setattr(conversation, "commands", commands)
        app = fastapi.FastAPI()
        conversation.install(None, app)
        client = testclient.TestClient(app)
        main = threading.main_thread()
        answered = client.post(conversation.COMMANDS_ROUTE, json={"action": "send"},
                               headers={conversation.HEADER: conversation.session_token()})
        assert answered.status_code == 200
        assert seen["thread"] is not main
        assert seen["thread"].name.startswith("AnyIO") or "worker" in seen["thread"].name.lower()


class TestAMessagesVideoIsKeptWithIt:
    def test_how_it_went_is_written_only_when_there_is_one(self):
        message = Message(role=USER, versions=["a"], image_path="x", shown_as="again")
        assert message.to_dict()["shown_as"] == "again"
        assert Message.from_dict(message.to_dict()).shown_as == "again"
        assert "shown_as" not in Message(role=USER, versions=["a"]).to_dict()
        assert Message.from_dict({"role": "user", "versions": ["a"],
                                  "shown_as": "sideways"}).shown_as == ""


class TestWhatAMacroMadeBringsItsPrompt:
    """A picture or video a macro made, attached to a message, goes with the prompt the
    model wrote for it (2026-12-10: "when an image is attached, so should be its prompt
    llm used to create it (not the literals)"): kept with the message, and said in
    every prompt the thread builds (docs/28 §21)."""

    MADE = {"word": "@image.2", "macro": "krea.cat", "prompt": "a cat on a mat"}

    def made(self, text, record, made=None, **fields):
        message = user(text, record, **fields)
        message.made_from = dict(made or self.MADE)
        return message

    def test_a_picture_says_what_made_it_before_your_words(self):
        record = still()
        (shown,) = media.as_sent(KEY, [self.made("make it night", record)])
        assert shown.text == "[@image.2 was made by @krea.cat from this prompt: a cat on a mat]\n" \
                             "make it night"
        assert shown.image_path == record, "the picture goes with it"

    def test_a_conversation_plus_number_stays_first(self):
        (shown,) = media.as_sent(KEY, [self.made("[@image.2] again", still())])
        assert shown.text.startswith("[@image.2] [@image.2 was made by @krea.cat")
        assert shown.text.endswith("]\nagain")

    def test_a_video_your_last_message_carries_says_both(self):
        record = fake_video()
        made = dict(self.MADE, word="@video.1")
        (shown,) = media.as_sent(KEY, [self.made("watch", record, made)])
        first, second, words = shown.text.split("\n")
        assert first == "[@video.1 was made by @krea.cat from this prompt: a cat on a mat]"
        assert second.startswith("[A video (20 s") and words == "watch"
        assert shown.image_path == record

    def test_a_video_seen_before_is_its_description_and_what_made_it(self):
        record = fake_video()
        describe(record)
        history = [self.made("watch", record, dict(self.MADE, word="@video.1")), reply(),
                   user("next")]
        shown = media.as_sent(KEY, history)[0]
        assert shown.text.startswith("[@video.1 was made by @krea.cat from this prompt: "
                                     "a cat on a mat]\n[A video was shown here")
        assert TIMELINE in shown.text and not shown.image_path

    def test_a_video_nobody_described_says_so_and_what_made_it(self):
        record = fake_video()
        history = [self.made("watch", record, dict(self.MADE, word="@video.1")), reply(),
                   user("next")]
        shown = media.as_sent(KEY, history)[0]
        assert shown.text.split("\n")[1].startswith("[A video was shown here")
        assert "You kept no description of it." in shown.text

    def test_said_once_however_often_it_is_read(self):
        once = media.as_sent(KEY, [self.made("a", still()), reply(), user("b")])
        twice = media.as_sent(KEY, once)
        assert [message.text for message in twice] == [message.text for message in once]
        assert twice[0].text.count("was made by") == 1

    def test_the_threads_own_message_is_never_changed(self):
        message = self.made("a", still())
        media.as_sent(KEY, [message])
        assert message.text == "a"

    def test_a_message_whose_picture_was_taken_off_says_nothing(self):
        (shown,) = media.as_sent(KEY, [self.made("no picture now", "")])
        assert shown.text == "no picture now"

    def test_a_reply_never_says_it(self):
        found = reply("a reply")
        found.made_from = dict(self.MADE)
        assert media.as_sent(KEY, [found])[0].text == "a reply"

    @pytest.mark.parametrize("made, said", [
        ({"word": "@image.4", "macro": "moss.edit", "prompt": "p"},
         "[@image.4 was made by @moss.edit from this prompt: p]"),
        ({"word": "", "macro": "", "prompt": " p "},
         "[This picture was made by a macro from this prompt: p]"),
        ({"prompt": ""}, ""), (None, ""), ("p", "")])
    def test_the_line(self, made, said):
        assert media.made_line(made) == said

    def test_what_made_a_number_is_the_job_that_made_it(self, monkeypatch):
        import mc_plus_jobs

        record = "plus:j0123456789abcdef:1"
        video_record = "plus:j0123456789abcdee:1"
        mc_plus.number_pictures(KEY, ["mine", record])
        mc_plus.number_videos(KEY, [video_record])
        found = {"j0123456789abcdef": {"macro": "krea.cat", "prompt": " a cat ", "draft": "d",
                                       "literals": {"positive": "TRIGGER"}},
                 "j0123456789abcdee": {"macro": "ltx.walk", "prompt": "a walk"}}
        monkeypatch.setattr(mc_plus_jobs, "get", lambda job_id: found.get(job_id))
        assert media.made_by(KEY, "image", 2) == {"word": "@image.2", "macro": "krea.cat",
                                                  "prompt": "a cat"}
        assert media.made_by(KEY, "video", 1) == {"word": "@video.1", "macro": "ltx.walk",
                                                  "prompt": "a walk"}
        assert media.made_by(KEY, "image", 1) is None, "a picture of yours"
        assert media.made_by(KEY, "image", 3) is None, "a number not given"
        found["j0123456789abcdef"]["prompt"] = ""
        assert media.made_by(KEY, "image", 2) is None, "a job that wrote no prompt"
        found.clear()
        assert media.made_by(KEY, "video", 1) is None, "a job no longer kept"

    def test_the_macros_record_is_found_whatever_the_thread_lists_first(self, monkeypatch):
        """A number can carry a picture of yours and what a macro made (mc_plus.alias);
        whichever the thread lists first, the macro's record says what made it."""
        import mc_plus_jobs

        mc_plus.number_pictures(KEY, ["Ada/kept.png"])
        mc_plus.alias(KEY, "image", "plus:j0123456789abcdef:1", 1)
        assert media.records_of(KEY, "image", 1) == ["Ada/kept.png", "plus:j0123456789abcdef:1"]
        monkeypatch.setattr(mc_plus_jobs, "get", lambda job_id: {"macro": "krea.cat",
                                                                 "prompt": "a cat"})
        assert media.made_by(KEY, "image", 1) == {"word": "@image.1", "macro": "krea.cat",
                                                  "prompt": "a cat"}

    def test_a_picture_kept_from_a_macros_output_is_still_the_macros(self, monkeypatch):
        import mc_plus_jobs

        record = "plus:j0123456789abcdef:1"
        mc_plus.number_pictures(KEY, [record])
        mc_plus.alias(KEY, "image", "Ada/kept.png", 1)
        monkeypatch.setattr(mc_plus_jobs, "get", lambda job_id: {"macro": "krea.cat",
                                                                 "prompt": "a cat"})
        assert media.made_by(KEY, "image", 1)["macro"] == "krea.cat"
