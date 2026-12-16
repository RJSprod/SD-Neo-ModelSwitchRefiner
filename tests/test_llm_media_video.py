"""A real clip through a conversation, seen once and then remembered as the character saw it.

Asked on 2026-12-09 (``mc_llm_media``): a video is shown to the model with its own
message and that message's reply, and then the character writes down what it saw --
"on the lens of the character", as a timeline in the video's own times -- which is
what every later prompt carries in the video's place, until the video is attached
again and that description goes instead, or ``@video.N.again`` (the trimmer's *Watch
it again*) has it watched and written down anew.

Through the real service, store, builder, window, library and a real cut clip, with
only the model stood in (:class:`Watcher`); needs PyAV, as ``test_llm_video`` does.
The parts that need no clip are ``test_llm_media.py``.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time

import pytest

pytest.importorskip("av")

import mc_llm_attachment_staging as staging  # noqa: E402
import mc_llm_cache_update as cache_update  # noqa: E402
import mc_llm_conversation_ops as ops  # noqa: E402
import mc_llm_conversation_service as service  # noqa: E402
import mc_llm_media as media  # noqa: E402
import mc_llm_sessions as sessions  # noqa: E402
import mc_llm_video as video  # noqa: E402
import mc_llm_video_api as video_api  # noqa: E402
import mc_llm_video_descriptions as library  # noqa: E402
import mc_plus  # noqa: E402
from test_llm_video import frames_of, make_video  # noqa: E402
from test_llm_video_conversation import (  # noqa: E402,F401  (fixtures: store is autouse)
    NO_PICTURES, chats, current, keep_picture, key_of, parts, readable, send, staged_clip, store,
    submit)

REAL_PLUS_THREAD = ops._plus_thread
TIMELINE = "0:00 a grey field\n0:01 a yellow square waits in the corner"
ASKED = "Write down what you saw"


class Watcher:
    """The language model: a reply to every message, and what it writes down when it
    is asked what it saw. Either may be a generator of its own."""

    def __init__(self, monkeypatch, reply="I watched it.", describe=TIMELINE):
        self.asked, self.described = [], []
        self.reply, self.describe = reply, describe
        self.asking = threading.Event()
        monkeypatch.setattr(sessions, "conversation", self.answer)

    def answer(self, request, cancel):
        last = request.messages[-1] if request.messages else {}
        asking = (last.get("role") == "user" and isinstance(last.get("content"), str)
                  and last["content"].startswith(ASKED))
        (self.described if asking else self.asked).append(request)
        if asking:
            self.asking.set()
        given = self.describe if asking else self.reply
        if callable(given):
            yield from given(request, cancel)
            return
        yield sessions.Event(sessions.CHUNK, given)
        yield sessions.Event(sessions.DONE, given)


@pytest.fixture
def model(monkeypatch):
    return Watcher(monkeypatch)


def waits_for_stop(request, cancel):
    while not cancel.is_set():
        time.sleep(0.01)
    yield sessions.Event(sessions.CANCELLED, "")


@pytest.fixture
def film(tmp_path):
    """A video file and a copy of it in another folder: the same video."""
    first = make_video(tmp_path / "beach.mp4", width=640, height=360, seconds=4.0)
    (tmp_path / "elsewhere").mkdir()
    second = tmp_path / "elsewhere" / "copy.mp4"
    shutil.copyfile(first, second)
    return first, second


def staged_from(path, start=0.0, end=2.0, name="beach.mp4", look=False):
    clip = video.cut(video.adopt_file(path), start, end)
    return staging.stage_video(clip, name, look=look)


def last_user(request) -> dict:
    return [message for message in request.messages if message["role"] == "user"][-1]


def text_of(message) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def thread(chats, character="Ada"):
    conversation = chats.new(character)
    chats.save(conversation)
    return conversation


def messages_of(chats, conversation):
    return chats.load(conversation.character, conversation.identifier).messages


# --------------------------------------------------------------------------- #
# The clip
# --------------------------------------------------------------------------- #


class TestTheClip:
    def test_a_clip_says_which_part_of_which_video_it_is(self, film):
        clip = video.cut(video.adopt_file(film[0]), 1.0, 3.0)
        meta = clip.meta()
        assert meta["source"] == video.digest_of(film[0]) and meta["clock"] is True
        assert video.identity("", meta) == f"{meta['source']}:1.0:4"

    def test_the_same_file_in_another_folder_is_the_same_video(self, film):
        here = video.cut(video.adopt_file(film[0]), 1.0, 3.0).meta()
        there = video.cut(video.adopt_file(film[1]), 1.0, 3.0).meta()
        other = video.cut(video.adopt_file(film[1]), 0.0, 2.0).meta()
        assert video.identity("", here) == video.identity("", there)
        assert video.identity("", other) != video.identity("", here)

    def test_a_video_uploaded_is_the_video_it_was_read_from(self, film):
        data = film[0].read_bytes()
        uploaded = video.receive([data[:4096], data[4096:]])
        assert uploaded.digest == video.digest_of(film[0])
        assert video.cut(uploaded, 0.0, 2.0).meta()["source"] == \
            video.cut(video.adopt_file(film[1]), 0.0, 2.0).meta()["source"]

    @pytest.mark.parametrize("start,end", [(0, 2), (0.3, 1.7), (1.0, 3.0), (3.5, 9.0)])
    def test_the_trimmer_asks_after_the_part_it_will_cut(self, film, start, end):
        source = video.adopt_file(film[0])
        planned = video.planned_identity(source, start, end)
        clip = video.cut(source, start, end)
        assert planned == video.identity("", clip.meta())

    def test_a_clip_from_before_fingerprints_is_known_by_its_own_bytes(self):
        meta = {"kind": "video", "start": 0.0, "frames": 4}
        assert video.identity("Ada/0123abcd.jpg", meta) == "clip:0123abcd"
        assert video.identity("whatever", {}) == ""
        # Not kept yet and with no fingerprint: no video the library can know, never
        # one key shared by every such clip.
        assert video.identity("", meta) == ""

    def test_a_part_is_known_by_where_it_starts_to_the_half_second(self):
        """Two parts a few tenths apart -- a handle let go a little to one side -- are
        one part to the library; one a half second on is another."""
        def at(start):
            return video.identity("", {"source": "ab" * 32, "start": start, "frames": 4})

        assert at(0.3) == at(0.5) == at(0.74) == "ab" * 32 + ":0.5:4"
        assert at(0.76) == "ab" * 32 + ":1.0:4"

    def test_every_frame_carries_its_time_in_the_video(self, film, tmp_path):
        clip = video.cut(video.adopt_file(film[0]), 1.0, 3.0)
        first = frames_of(clip.clip)[0]
        size = max(int(round(first.height * video.STAMP_HEIGHT)), 10)
        inside = max(size // 4, 2) + 1
        corner = first.getpixel((inside, inside))
        assert max(corner) < 80, "the clock's dark box over the source's yellow corner"
        right = first.getpixel((first.width - 4, first.height - 4))
        assert min(right) > 40, "the rest of the frame is the video's own"

    def test_a_part_further_in_shows_each_frames_time_in_the_video(self, film):
        """The clock says where a frame is in the video, not in its clip: the first
        frame of a part from 0:01 shows the clock the third of a part from 0:00 does."""
        from PIL import ImageChops, ImageStat

        source = video.adopt_file(film[0])
        whole = frames_of(video.cut(source, 0.0, 2.0).clip)
        later = frames_of(video.cut(source, 1.0, 3.0).clip)
        size = max(int(round(whole[0].height * video.STAMP_HEIGHT)), 10)
        margin = max(size // 4, 2)
        clock = (margin + 1, margin + 1, 3 * margin + 2 * size, 2 * margin + size)

        def apart(one, other):
            return sum(ImageStat.Stat(ImageChops.difference(one.crop(clock),
                                                            other.crop(clock))).mean)

        assert apart(later[0], whole[2]) < 3 < apart(later[0], whole[0])

    def test_the_clock_is_drawn_on_a_copy_at_each_frames_time(self):
        from PIL import Image, ImageChops

        plain = Image.new("RGB", (320, 180), (120, 120, 120))
        made = video.stamped([plain, plain], 0.5, 320, 180)
        assert made[0] is not made[1] and made[0] is not plain
        assert ImageChops.difference(plain, Image.new("RGB", (320, 180), (120,) * 3)).getbbox() \
            is None, "the decoded frame is never drawn on"
        changed = ImageChops.difference(made[0], made[1]).getbbox()
        assert changed is not None and changed[2] < 160 and changed[3] < 60, \
            "0:00 and 0:01 differ in the corner alone"
        assert video._clock(65) == "1:05"

    def test_where_a_part_is_in_its_video(self):
        assert video.span_words({"start": 30, "end": 50, "source_seconds": 90}) == \
            "0:30–0:50 of 1:30"
        assert video.span_words({"start": 0, "end": 20, "source_seconds": 20}) == "0:00–0:20"
        assert video.span_words(None) == ""

    def test_what_a_record_says_is_remembered_until_forgotten(self, tmp_path):
        record = video.keep(video.cut(video.adopt_file(
            make_video(tmp_path / "a.mp4", seconds=2.5)), 0, 2), "Ada")
        assert video.meta_of(record)["frames"] == 4
        import mc_llm_attachments

        mc_llm_attachments.locate(record).with_suffix(video.META_SUFFIX).unlink()
        assert video.meta_of(record) is not None, "remembered for a while"
        video.reset()
        assert video.meta_of(record) is None

    def test_what_a_record_says_is_read_again_after_a_while(self, tmp_path, monkeypatch):
        """A kept clip never changes, but its files are the user's to remove: what a
        record says is read again once :data:`mc_llm_video.META_TTL` has passed."""
        import types

        import mc_llm_attachments

        record = video.keep(video.cut(video.adopt_file(
            make_video(tmp_path / "a.mp4", seconds=2.5)), 0, 2), "Ada")
        clock = [1000.0]
        monkeypatch.setattr(video, "time", types.SimpleNamespace(
            monotonic=lambda: clock[0], time=time.time))
        assert video.meta_of(record)["frames"] == 4
        mc_llm_attachments.locate(record).with_suffix(video.META_SUFFIX).unlink()
        clock[0] += video.META_TTL - 1
        assert video.meta_of(record) is not None, "remembered for a while"
        clock[0] += 2
        assert video.meta_of(record) is None, "and then read again"


# --------------------------------------------------------------------------- #
# Seen once, then written down
# --------------------------------------------------------------------------- #


class TestWrittenDownAfterItsReply:
    def test_the_character_writes_down_what_it_saw_on_the_replys_own_wire(
            self, chats, model, readable, tmp_path):
        conversation = thread(chats)
        held = staged_clip(tmp_path)

        assert send(conversation, "what happens?", "v-1", held.token)["ok"]

        (replied,), (asked,) = model.asked, model.described
        assert parts(replied) == ["input_video"]
        assert asked.messages[:-2] == replied.messages, "the video is in its cache already"
        assert asked.messages[-2] == {"role": "assistant", "content": "I watched it."}
        assert "top-left corner of each frame" in asked.messages[-1]["content"]
        assert asked.prefilled is True and asked.thinking == replied.thinking
        message = messages_of(chats, conversation)[0]
        assert message.shown_as == media.LOOK
        found = library.find(video.identity(message.image_path), "Ada")
        assert found["text"] == TIMELINE and found["name"] == "beach.mp4"
        assert found["character"] == "Ada" and library.thumb(found["id"]) is not None
        snapshot = service.snapshot("Ada", conversation.identifier)
        assert snapshot["messages"][1]["saw"]["text"] == TIMELINE

    def test_the_status_line_says_so(self, chats, model, readable, tmp_path, monkeypatch):
        said = []
        advance = ops._advance

        def told(operation, phase, *rest, **named):
            said.append((phase, named.get("status", rest[0] if rest else "")))
            return advance(operation, phase, *rest, **named)

        monkeypatch.setattr(ops, "_advance", told)
        assert send(thread(chats), "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        assert (ops.SAVING, "Describing the video…") in said

    def test_a_reply_regenerated_or_continued_watches_it_again_and_writes_nothing_new(
            self, chats, model, readable, tmp_path):
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]

        for action, operation in (("regenerate", "v-2"), ("continue", "v-3")):
            outcome = submit(action, conversation, {}, operation, index=1)
            assert outcome["ok"], outcome
            assert ops.drain(timeout=10)
            assert parts(model.asked[-1]) == ["input_video"], action
        assert len(model.described) == 1

    def test_the_next_message_carries_what_was_written_down(self, chats, model, readable,
                                                            tmp_path):
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        assert send(conversation, "and then?", "v-2")["ok"]

        request = model.asked[-1]
        assert parts(request) == [] and request.needs_video is False
        first = [message for message in request.messages if message["role"] == "user"][0]
        assert first["content"] == ("[A video was shown here (2 s, 0:00–0:02). What you saw:\n"
                                    f"{TIMELINE}]\nwatch")
        assert len(model.described) == 1, "a message without a video asks nothing"

    def test_once_written_down_the_thread_is_read_ahead_as_the_next_message_begins(
            self, chats, model, readable, tmp_path, monkeypatch):
        scheduled = []
        monkeypatch.setattr(cache_update, "warm", lambda: True)
        monkeypatch.setattr(cache_update, "schedule",
                            lambda key, build, said="": scheduled.append((key, build)) or True)
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]

        key, build = scheduled[-1]
        assert key == key_of(conversation)
        ahead = build()
        assert parts(ahead) == [] and TIMELINE in text_of(ahead.messages[1])

        assert send(conversation, "and then?", "v-2")["ok"]
        assert model.asked[-1].messages[:len(ahead.messages)] == ahead.messages

    def test_a_stopped_reply_writes_nothing_down(self, chats, model, readable, tmp_path):
        def stopped(request, cancel):
            yield sessions.Event(sessions.CHUNK, "I wat")
            yield sessions.Event(sessions.CANCELLED, "I wat")

        model.reply = stopped
        assert send(thread(chats), "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        assert model.described == [] and library.listing() == []

    def test_stop_ends_the_writing_down_and_keeps_nothing(self, chats, model, readable,
                                                          tmp_path):
        conversation = thread(chats)
        model.describe = waits_for_stop
        outcome = submit("send", conversation, {"text": "watch",
                                                "attachment_token": staged_clip(tmp_path).token},
                         "v-1")
        assert outcome["ok"], outcome
        assert model.asking.wait(10), "the character was never asked"
        assert ops.stop(outcome["operation_id"]) is True
        assert ops.drain(timeout=10)

        assert library.listing() == []
        assert messages_of(chats, conversation)[1].text == "I watched it."
        model.describe = TIMELINE
        assert send(conversation, "and then?", "v-2")["ok"]
        assert "You kept no description of it." in text_of(
            [message for message in model.asked[-1].messages if message["role"] == "user"][0])

    def test_a_failure_is_said_without_words_and_the_next_attach_watches(
            self, chats, model, readable, tmp_path, film, caplog):
        def fails(request, cancel):
            yield sessions.Event(sessions.FAILED, "the server went away")

        model.describe = fails
        conversation = thread(chats)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert send(conversation, "watch", "v-1", staged_from(film[0]).token)["ok"]
        warned = [record.getMessage() for record in caplog.records
                  if record.levelname == "WARNING"]
        assert any("could not be written down (the server went away)" in line
                   for line in warned), warned
        assert library.listing() == []

        model.describe = TIMELINE
        assert send(conversation, "once more", "v-2", staged_from(film[1]).token)["ok"]
        assert messages_of(chats, conversation)[2].shown_as == media.LOOK
        assert len(model.described) == 2

    def test_one_that_takes_too_long_is_given_up(self, chats, model, readable, tmp_path,
                                                 monkeypatch, caplog):
        monkeypatch.setattr(ops, "DESCRIBE_LIMIT_SECONDS", 0.3)
        model.describe = waits_for_stop
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert send(thread(chats), "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        assert library.listing() == []
        assert any("it took too long" in record.getMessage() for record in caplog.records)


class TestAttachedAgain:
    def test_the_same_part_attached_again_goes_as_what_was_written_down(
            self, chats, model, readable, film):
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_from(film[0]).token)["ok"]
        readable["text"] = NO_PICTURES

        outcome = send(conversation, "this one again", "v-2", staged_from(film[1]).token)

        assert outcome["ok"], "words are read by any model"
        message = messages_of(chats, conversation)[2]
        assert message.shown_as == media.DESCRIPTION
        request = model.asked[-1]
        assert parts(request) == [] and request.needs_video is False
        assert last_user(request)["content"] == (
            "[A video you watched before (2 s, 0:00–0:02 of 0:04). What you saw then:\n"
            f"{TIMELINE}]\nthis one again")
        assert len(model.described) == 1

    def test_nothing_is_written_down_after_a_reply_that_was_not_shown_the_video(
            self, chats, model, readable, film):
        """A reply regenerated after its message's description was deleted is sent
        with the line that says a video was there, not the video: it was shown
        nothing, and is asked to write nothing down."""
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_from(film[0]).token)["ok"]
        assert send(conversation, "this one again", "v-2", staged_from(film[1]).token)["ok"]
        assert messages_of(chats, conversation)[2].shown_as == media.DESCRIPTION
        listed = library.listing()
        assert len(listed) == 1 and library.delete(listed[0]["id"])

        outcome = submit("regenerate", conversation, {}, "v-3", index=3)
        assert outcome["ok"], outcome
        assert ops.drain(timeout=10)

        assert parts(model.asked[-1]) == [] and model.asked[-1].needs_video is False
        assert len(model.described) == 1, "asked only after the reply that watched it"
        assert library.listing() == []

    def test_watch_it_again_looks_and_writes_over(self, chats, model, readable, film):
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_from(film[0]).token)["ok"]
        model.describe = "0:00 now it is blue"

        assert send(conversation, "look again", "v-2", staged_from(film[1], look=True).token)["ok"]

        assert messages_of(chats, conversation)[2].shown_as == media.AGAIN
        assert parts(model.asked[-1]) == ["input_video"]
        assert len(model.described) == 2
        (entry,) = library.listing()
        assert library.get(entry["id"])["text"] == "0:00 now it is blue"

    def test_another_part_of_it_is_another_video(self, chats, model, readable, film):
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_from(film[0], 0.0, 2.0).token)["ok"]
        assert send(conversation, "and later", "v-2",
                    staged_from(film[1], 2.0, 4.0).token)["ok"]
        assert messages_of(chats, conversation)[2].shown_as == media.LOOK
        assert len(model.described) == 2

    def test_another_character_watches_it_for_itself(self, chats, model, readable, film):
        from prompt_master.chat.characters import Character, CharacterStore

        CharacterStore(chats.directory.parent / "characters").save(
            Character(name="Bea", context="a painter"))
        assert send(thread(chats), "watch", "v-1", staged_from(film[0]).token)["ok"]
        model.describe = "0:00 grey, like wet slate"
        bea = thread(chats, "Bea")
        assert send(bea, "watch", "v-2", staged_from(film[1]).token)["ok"]

        assert messages_of(chats, bea)[0].shown_as == media.LOOK
        assert sorted(entry["character"] for entry in library.listing()) == ["Ada", "Bea"]


class TestNamed:
    @pytest.fixture(autouse=True)
    def conversation_plus(self, monkeypatch):
        """@image.N and @video.N are Conversation+'s (2026-12-15): these threads are."""
        monkeypatch.setattr(ops, "_plus_thread", lambda envelope, key: True)

    def test_in_a_plain_thread_a_video_named_is_a_word(self, chats, model, readable, tmp_path,
                                                       monkeypatch):
        """2026-12-15: "I actually don't want any of these tools to be available to the
        normal conversation mode": the real gate, not this class's stand-in."""
        monkeypatch.setattr(ops, "_plus_thread", REAL_PLUS_THREAD)
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        assert send(conversation, "what colour was @video.1?", "v-2")["ok"]
        message = messages_of(chats, conversation)[2]
        assert message.image_path == "" and message.shown_as == ""
        assert not str(last_user(model.asked[-1])["content"]).startswith("[A video you watched")

    def test_a_message_naming_a_video_goes_with_what_was_written_down(
            self, chats, model, readable, tmp_path):
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        first = messages_of(chats, conversation)[0]

        assert send(conversation, "what colour was @video.1?", "v-2")["ok"]

        message = messages_of(chats, conversation)[2]
        assert message.image_path == first.image_path and message.image_name == "@video.1"
        assert message.shown_as == media.DESCRIPTION
        assert parts(model.asked[-1]) == []
        assert last_user(model.asked[-1])["content"].startswith("[A video you watched before")

    def test_named_again_it_is_watched_again(self, chats, model, readable, tmp_path):
        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]

        assert send(conversation, "@video.1.again what colour?", "v-2")["ok"]

        assert messages_of(chats, conversation)[2].shown_as == media.AGAIN
        assert parts(model.asked[-1]) == ["input_video"]
        assert len(model.described) == 2

    def test_a_message_naming_a_picture_goes_with_it(self, chats, model, readable):
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        record = keep_picture()
        conversation.append(USER, "a still", image_name="a.png", image_path=record)
        conversation.append(ASSISTANT, "a still")
        chats.save(conversation)

        assert send(conversation, "is @image.1 blue?", "v-1")["ok"]

        message = messages_of(chats, conversation)[2]
        assert message.image_path == record and message.image_name == "@image.1"
        assert parts(model.asked[-1]) == ["image_url"]

    def test_a_named_picture_is_refused_to_a_model_that_cannot_see_and_nothing_is_kept(
            self, chats, model, readable, monkeypatch):
        """As an attached picture is: refused before the message is kept, not kept
        and then failed by its reply."""
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        record = keep_picture()
        conversation.append(USER, "a still", image_name="a.png", image_path=record)
        conversation.append(ASSISTANT, "a still")
        chats.save(conversation)
        monkeypatch.setattr(ops, "_sees", lambda: False)

        outcome = send(conversation, "is @image.1 blue?", "v-1")

        assert outcome["ok"] is False
        assert outcome["error"]["code"] == service.VISION_UNAVAILABLE
        assert "no vision projector" in outcome["error"]["message"]
        assert model.asked == [] and len(messages_of(chats, conversation)) == 2

    def test_a_picture_is_numbered_as_it_is_sent_whether_or_not_the_list_was_opened(
            self, chats, model, readable):
        """A number is the thread's from the moment its picture enters it, so it is
        never given twice: the second picture of a thread whose first went with a
        message deleted before anybody typed @ is @image.2, as it is in a thread whose
        list was opened in between."""
        import io

        from PIL import Image

        def staged(colour):
            buffer = io.BytesIO()
            Image.new("RGB", (24, 18), colour).save(buffer, format="PNG")
            return staging.stage(buffer.getvalue(), "mine.png").token

        names = []
        for opened in (False, True):
            conversation = thread(chats)
            at = f"n-{int(opened)}-"
            assert send(conversation, "this", at + "1", staged((1, 2, 3)))["ok"]
            if opened:
                media.listing(key_of(conversation))
            assert submit("delete_from", conversation, {}, at + "2", index=0)["ok"]
            assert send(conversation, "and this", at + "3", staged((4, 5, 6)))["ok"]
            names.append([item["name"] for item in media.listing(key_of(conversation))])

        assert names == [["image.2"], ["image.2"]]

    def test_a_name_the_thread_has_not_given_is_refused_and_nothing_is_sent(
            self, chats, model, readable):
        conversation = thread(chats)
        outcome = send(conversation, "look at @video.3", "v-1")
        assert outcome["ok"] is False and outcome["error"]["code"] == service.INVALID_INPUT
        assert outcome["error"]["message"] == ("There is no @video.3 in this conversation. "
                                               "Type @video to choose one.")
        assert model.asked == [] and messages_of(chats, conversation) == []

    def test_a_message_with_a_picture_of_its_own_keeps_it(self, chats, model, readable,
                                                          tmp_path):
        import io

        from PIL import Image

        conversation = thread(chats)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        buffer = io.BytesIO()
        Image.new("RGB", (24, 18), (1, 2, 3)).save(buffer, format="PNG")
        held = staging.stage(buffer.getvalue(), "mine.png")

        assert send(conversation, "this, not @video.1", "v-2", held.token)["ok"]

        message = messages_of(chats, conversation)[2]
        assert message.image_name == "mine.png" and not video.is_video(message)
        assert message.shown_as == ""

    def test_a_video_never_written_down_is_refused_to_a_model_that_cannot_read_it(
            self, chats, model, readable, tmp_path):
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        record = video.keep(video.cut(video.adopt_file(
            make_video(tmp_path / "a.mp4", seconds=2.5)), 0, 2), "Ada")
        conversation.append(USER, "watch", image_name="a.mp4", image_path=record)
        conversation.append(ASSISTANT, "ok")
        chats.save(conversation)
        readable["text"] = NO_PICTURES

        refused = send(conversation, "@video.1 again?", "v-1")
        assert refused["ok"] is False and refused["error"]["message"] == NO_PICTURES

        meta = video.meta_of(record)
        library.save(video.identity(record, meta), "Ada", TIMELINE, meta=meta)
        assert send(conversation, "@video.1 again?", "v-2")["ok"]
        assert messages_of(chats, conversation)[2].shown_as == media.DESCRIPTION

    def test_a_video_a_macro_made_is_cut_when_it_is_first_named(
            self, chats, model, readable, tmp_path, monkeypatch):
        import mc_plus_jobs

        made = make_video(tmp_path / "wangp.mp4", width=320, height=180, fps=5, seconds=22.0)
        output = "plus:j0123456789abcdef:1"
        conversation = thread(chats)
        key = key_of(conversation)
        mc_plus.number_videos(key, [output])
        monkeypatch.setattr(mc_plus_jobs, "served",
                            lambda job, index: (made, "video/mp4")
                            if (job, index) == ("j0123456789abcdef", 1) else None)

        assert send(conversation, "@video.1 what happens?", "v-1")["ok"]

        message = messages_of(chats, conversation)[0]
        meta = video.meta_of(message.image_path)
        assert meta["start"] == 0.0 and meta["seconds"] == video.DEFAULT_SECONDS
        assert message.image_name == "@video.1" and message.shown_as == media.LOOK
        assert mc_plus.state(key)["videos"] == {output: 1, message.image_path: 1}
        assert parts(model.asked[-1]) == ["input_video"]
        assert list(video.staging_root().iterdir()) == [], "the cut clip's folder goes"
        assert media.named("@video.1") and media.listing(key)[0]["name"] == "video.1"


class TestTheTrimmersQuestion:
    def test_it_is_told_whether_the_part_it_will_cut_was_written_down(
            self, chats, model, readable, film, monkeypatch):
        conversation = thread(chats)
        source = video.adopt_file(film[1])
        asked = {"start": 0.0, "end": 2.0, "character": "Ada"}
        assert video_api.described(source.token, asked) == (200, {"ok": True,
                                                                   "described": None})

        assert send(conversation, "watch", "v-1", staged_from(film[0]).token)["ok"]

        status, found = video_api.described(source.token, asked)
        assert status == 200 and found["described"]["character"] == "Ada"
        assert "text" not in found["described"]
        assert video_api.described(source.token, {**asked, "start": 1.0})[1]["described"] \
            is None
        by_thread = {"start": 0.0, "end": 2.0, "thread": conversation.identifier}
        assert video_api.described(source.token, by_thread)[1]["described"] is not None
        monkeypatch.setattr(service, "remembered_selection",
                            lambda: {"character": "Ada", "thread_id": ""})
        assert video_api.described(source.token, {"start": 0.0, "end": 2.0})[1]["described"] \
            is not None
        assert video_api.described("gone", asked)[0] == 404

    def test_its_watch_it_again_goes_with_the_cut(self, film, monkeypatch):
        monkeypatch.setattr(video, "refusal", lambda configuration=None: "")
        source = video.adopt_file(film[0])
        status, found = video_api.cut(source.token, {"start": 0, "end": 2, "look": True})
        assert status == 200
        assert staging.resolve(found["token"]).look is True
