"""A video as its frames, for every model that reads pictures; and a video's first frame.

2026-12-10: "wan2gp video file was not read! I think we need a converter to convert
first so that we can allow the LLM to read images. Also, can we get first frames as
the thumb on @video so i can see what?" A clip went to the model only as llama.cpp's
video: a model that reads pictures but not video, or a llama-server without ffmpeg,
was refused it. Now a clip goes as its frames wherever it cannot go as a video --
read off its AVI's packets, nothing decoded -- and a llama-server that could not read
one is sent the frames at once and from then on (mc_llm_sessions). The @video list
shows each video's first frame.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from fractions import Fraction

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_sessions as sessions
import mc_llm_video as video

pytest.importorskip("av")
from PIL import Image  # noqa: E402

from test_llm_video import Configuration, make_video  # noqa: E402
from test_llm_video_conversation import (STILL, chats, current, cut_clip, key_of,  # noqa: E402,F401
                                         keep_picture, model, parts, readable, send,
                                         staged_clip, store, submit)

NOT_READ = "llama-server answered 400: Failed to load image or audio file"


def clip_url(tmp_path, seconds=2.0, name="in.mp4"):
    clip = cut_clip(tmp_path, seconds, name)
    return clip, "data:video/x-msvideo;base64," + base64.b64encode(clip.clip.read_bytes()).decode()


def packets(clip) -> list:
    import av

    with av.open(str(clip.clip)) as container:
        return [bytes(packet) for packet in container.demux(container.streams.video[0])
                if packet.size]


def jpeg_urls(parts_) -> list:
    return [part["image_url"]["url"] for part in parts_ if part.get("type") == "image_url"]


# --------------------------------------------------------------------------- #
# How a clip goes
# --------------------------------------------------------------------------- #


class TestHowAClipGoes:
    @pytest.fixture
    def ffmpeg(self, monkeypatch):
        import mc_llm_ffmpeg

        state = {"ready": True, "downloadable": True}

        class Found:
            @property
            def ready(self):
                return state["ready"]

        monkeypatch.setattr(mc_llm_ffmpeg, "find", lambda: Found())
        monkeypatch.setattr(mc_llm_ffmpeg, "downloadable", lambda: state["downloadable"])
        return state

    @pytest.fixture
    def projector(self, monkeypatch):
        held = {"kind": "qwen3vl_merger"}
        monkeypatch.setattr(video, "_projector_metadata",
                            lambda path: {"clip.vision.projector_type": held["kind"]} if path else {})
        return held

    QWEN = Configuration("/models/mmproj.gguf")

    def test_a_model_shown_no_pictures_is_the_one_refused_a_video(self, ffmpeg):
        assert "no vision projector" in video.refusal(Configuration(None))
        assert video.way(Configuration(None)) == ""
        assert not video.sendable(Configuration(None))

    def test_a_model_that_reads_pictures_only_is_sent_a_clips_frames(self, ffmpeg, projector):
        projector["kind"] = "gemma3"
        assert video.refusal(self.QWEN) == ""
        assert video.way(self.QWEN) == video.FRAMES
        assert "reads pictures but not video" in video.frames_reason(self.QWEN)
        assert video.sendable(self.QWEN) and not video.readable(self.QWEN)

    def test_qwen_with_ffmpeg_is_sent_a_video(self, ffmpeg, projector):
        assert video.way(self.QWEN) == video.VIDEO
        assert video.frames_reason(self.QWEN) == "" and video.readable(self.QWEN)

    def test_qwen_without_ffmpeg_is_sent_frames_and_told_where_ffmpeg_is(self, ffmpeg, projector):
        ffmpeg["ready"] = False
        assert video.way(self.QWEN) == video.FRAMES
        assert "Setup → Advanced → Video" in video.frames_reason(self.QWEN)
        ffmpeg["downloadable"] = False
        assert "PATH" in video.frames_reason(self.QWEN)

    def test_a_server_that_could_not_read_one_is_sent_frames_until_forge_starts_again(
            self, ffmpeg, projector, monkeypatch):
        import mc_llm_runtime

        monkeypatch.setattr(mc_llm_runtime, "config", lambda: self.QWEN)
        assert video.way() == video.VIDEO
        assert video.note_refused() is True
        assert video.note_refused() is False, "said once"
        assert video.way() == video.FRAMES and "could not read a video" in video.frames_reason()
        video.reset()
        assert video.way() == video.VIDEO

    def test_another_models_server_is_not_held_to_it(self, ffmpeg, projector, monkeypatch):
        import mc_llm_runtime

        monkeypatch.setattr(mc_llm_runtime, "config", lambda: self.QWEN)
        video.note_refused()
        assert video.way(Configuration("/models/other-mmproj.gguf")) == video.VIDEO

    def test_the_trimmer_is_told_how_and_what_frames_cost(self, ffmpeg, projector):
        projector["kind"] = "gemma3"
        found = video.capability(self.QWEN)
        assert found["readable"] is True and found["reason"] == ""
        assert found["way"] == video.FRAMES and "reads pictures but not video" in found["frames_reason"]
        assert (found["frames_most"], found["still_tokens"], found["note_tokens"]) == (
            video.FRAMES_MOST, STILL, video.FRAMES_NOTE_TOKENS)
        projector["kind"] = "qwen3vl_merger"
        found = video.capability(self.QWEN)
        assert found["way"] == video.VIDEO and found["frames_reason"] == ""


class TestWhichFrames:
    def test_every_frame_of_a_short_clip_goes(self):
        assert video.frames_sent(10) == list(range(10))
        assert video.frames_sent(video.FRAMES_MOST) == list(range(video.FRAMES_MOST))
        assert video.frames_sent(0) == []

    def test_a_longer_clips_are_spread_evenly_first_and_last_among_them(self):
        sent = video.frames_sent(120)
        assert len(sent) == video.FRAMES_MOST and sent[0] == 0 and sent[-1] == 119
        assert sent == sorted(set(sent))
        steps = [later - earlier for earlier, later in zip(sent, sent[1:])]
        assert max(steps) - min(steps) <= 1

    def test_one_at_most_is_the_first(self):
        assert video.frames_sent(9, most=1) == [0]

    def test_frames_cost_a_stills_price_each_and_the_line_before_them(self):
        assert video.frames_tokens(10) == 10 * STILL + video.FRAMES_NOTE_TOKENS
        assert video.frames_tokens(120) == video.FRAMES_MOST * STILL + video.FRAMES_NOTE_TOKENS
        assert video.frames_tokens(0) == 0

    def test_the_trimmers_estimate_as_frames(self):
        found = video.estimate(640, 360, 20.0, how=video.FRAMES)
        assert found["frames"] == 40 and found["pictures"] == video.FRAMES_MOST
        assert found["tokens"] == video.frames_tokens(40)
        assert "pictures" not in video.estimate(640, 360, 20.0)


# --------------------------------------------------------------------------- #
# The frames, read off a clip
# --------------------------------------------------------------------------- #


class TestTheFrames:
    def test_a_short_clips_frames_are_its_own_jpegs_in_order(self, tmp_path):
        clip, url = clip_url(tmp_path, seconds=5.0)
        frames = video.clip_frames(url)
        assert clip.frames == 10 and frames == packets(clip)
        for frame in frames:
            with Image.open(io.BytesIO(frame)) as opened:
                assert opened.format == "JPEG" and opened.size == (clip.width, clip.height)

    def test_a_longer_clips_are_spread_over_it(self, tmp_path):
        clip, url = clip_url(tmp_path, seconds=15.0)
        frames = video.clip_frames(url)
        held = packets(clip)
        assert clip.frames == 30 and len(frames) == video.FRAMES_MOST
        assert frames == [held[at] for at in video.frames_sent(30)]
        assert frames[0] == held[0] and frames[-1] == held[-1]

    def test_they_are_read_once_a_clip(self, tmp_path, monkeypatch):
        import av

        _clip, url = clip_url(tmp_path)
        first = video.clip_frames(url)
        monkeypatch.setattr(av, "open", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("read")))
        assert video.clip_frames(url) == first

    def test_anything_else_has_none(self):
        assert video.clip_frames("data:image/png;base64,AAAA") == []
        assert video.clip_frames("data:video/x-msvideo;base64,bm90IGFuIGF2aQ==") == []

    def test_a_short_clip_goes_as_a_line_then_every_frame(self, tmp_path):
        clip, url = clip_url(tmp_path, seconds=5.0)
        made = video.frame_parts(url)
        assert made[0] == {"type": "text", "text": (
            "[The video, as its 10 frames in order, two a second; each shows its time in the "
            "video at its top left.]")}
        sent = jpeg_urls(made)
        assert len(sent) == 10 and len(made) == 11
        assert [base64.b64decode(one.split(",", 1)[1]) for one in sent] == packets(clip)
        assert all(one.startswith("data:image/jpeg;base64,") for one in sent)

    def test_a_longer_clip_says_how_many_of_its_frames_go(self, tmp_path):
        _clip, url = clip_url(tmp_path, seconds=15.0)
        made = video.frame_parts(url)
        assert made[0]["text"] == (
            f"[The video, as {video.FRAMES_MOST} of its frames in order, spread over its 15 "
            "seconds; each shows its time in the video at its top left.]")
        assert len(jpeg_urls(made)) == video.FRAMES_MOST

    def test_a_clip_that_cannot_be_read_is_a_line_saying_so(self):
        made = video.frame_parts("data:video/x-msvideo;base64,bm90IGFuIGF2aQ==")
        assert made == [{"type": "text", "text": "[The video attached here could not be read."}]


class TestTheRequest:
    def wire(self, url):
        return [{"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "what happens?"},
                                             {"type": "image_url", "image_url": {"url": url}}]}]

    def test_as_frames_the_clip_is_its_line_and_its_frames(self, tmp_path):
        clip, url = clip_url(tmp_path)
        wire = self.wire(url)
        moved = video.as_video_parts(wire, video.FRAMES)
        assert moved[0] is wire[0]
        assert moved[1]["content"][0] == {"type": "text", "text": "what happens?"}
        assert moved[1]["content"][1:] == video.frame_parts(url)
        assert wire[1]["content"][1]["image_url"]["url"] == url, "the request handed in is not changed"
        assert not video.carries_video(moved) and video.frames_in(moved) == clip.frames

    def test_as_a_video_it_is_llama_cpps_video_part(self, tmp_path):
        _clip, url = clip_url(tmp_path)
        moved = video.as_video_parts(self.wire(url), video.VIDEO)
        assert moved[1]["content"][1] == {"type": "input_video", "input_video": {"url": url}}
        assert video.frames_in(moved) == 0

    def test_the_way_is_asked_once_and_only_of_a_request_with_a_clip(self, tmp_path, monkeypatch):
        _clip, url = clip_url(tmp_path)
        asked = []
        monkeypatch.setattr(video, "way", lambda configuration=None: asked.append(1) or video.FRAMES)
        plain = [{"role": "user", "content": "no clip"}]
        assert video.as_video_parts(plain) is plain and asked == []
        twice = self.wire(url) + self.wire(url)
        video.as_video_parts(twice)
        assert asked == [1]

    def test_as_frames_turns_every_video_part_to_frames(self, tmp_path):
        clip, url = clip_url(tmp_path)
        as_video = video.as_video_parts(self.wire(url), video.VIDEO)
        framed = video.as_frames(as_video)
        assert framed[1]["content"][1:] == video.frame_parts(url)
        assert video.as_frames(self.wire(url))[1]["content"][1:] == video.frame_parts(url)
        plain = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        assert video.as_frames(plain) is plain
        assert video.frames_in(framed) == clip.frames

    def test_a_clips_price_follows_how_it_goes(self, tmp_path):
        from prompt_master.chat.history import Message

        clip = cut_clip(tmp_path, seconds=5.0)
        record = video.keep(clip, "Ada")
        message = Message(role="user", versions=["watch"], image_path=record)
        assert video.message_tokens(message, video.VIDEO) == clip.tokens
        assert video.message_tokens(message, video.FRAMES) == video.frames_tokens(10)
        assert video.message_tokens(message, "") is None
        assert video.request_url(record, video.FRAMES).startswith("data:video/x-msvideo;base64,")
        assert video.request_url(record, "").startswith("data:image/jpeg;base64,"), "its sheet"


# --------------------------------------------------------------------------- #
# Sent as frames, through the conversation
# --------------------------------------------------------------------------- #


PICTURES_ONLY = "The model running reads pictures but not video, so a clip goes as its frames."


class TestSentAsFrames:
    def test_a_model_that_reads_pictures_only_is_sent_the_clips_frames(
            self, chats, model, readable, tmp_path):
        conversation = chats.new("Ada")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        clip = held.video
        readable["frames"] = PICTURES_ONLY

        assert send(conversation, "what happens here?", "v-1", held.token)["ok"]

        request = model.asked[-1]
        assert parts(request) == ["image_url"] * clip.frames
        assert request.needs_video is False and request.needs_vision is True
        user = [message for message in request.messages if message["role"] == "user"][-1]
        lines = [part["text"] for part in user["content"] if part["type"] == "text"]
        assert any(line.startswith(video.FRAMES_NOTE) for line in lines)
        message = chats.load("Ada", conversation.identifier).messages[0]
        assert video.is_video(message), "the thread keeps the video, however it was sent"

    def test_the_log_says_it_went_as_its_frames(self, chats, model, readable, tmp_path, caplog):
        conversation = chats.new("Ada")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        frames = held.video.frames
        readable["frames"] = PICTURES_ONLY

        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert send(conversation, "watch", "v-1", held.token)["ok"]

        lines = [record.getMessage() for record in caplog.records
                 if "picture" in record.getMessage() and "LLM conversation reply" in record.getMessage()]
        assert lines and f"the video your message carries as {frames} of its frames" in lines[-1]
        assert "0 of the thread's 0 pictures sent" in lines[-1], "frames are not the thread's pictures"

    def test_the_meter_charges_its_frames(self, chats, readable, tmp_path):
        from prompt_master.chat.history import USER

        clip = cut_clip(tmp_path)
        conversation = chats.new("Ada")
        conversation.append(USER, "watch", image_name="beach.mp4", image_path=video.keep(clip, "Ada"))
        chats.save(conversation)
        key = key_of(conversation)

        as_video = ops.context_reading(key)["used"]
        readable["frames"] = PICTURES_ONLY
        ops._readings.clear()
        as_frames = ops.context_reading(key)["used"]

        assert as_frames - as_video == video.frames_tokens(clip.frames) - clip.tokens

    def test_an_edit_puts_a_video_in_place_for_a_model_that_reads_pictures(
            self, chats, readable, tmp_path):
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        conversation.append(USER, "look", image_name="a.png", image_path=keep_picture())
        conversation.append(ASSISTANT, "a still")
        chats.save(conversation)
        readable["frames"] = PICTURES_ONLY

        outcome = submit("edit_message", conversation,
                         {"text": "watch instead", "image_action": service.REPLACE,
                          "attachment_token": staged_clip(tmp_path).token}, "e-1", index=0)

        assert outcome["ok"], outcome
        assert video.is_video(chats.load("Ada", conversation.identifier).messages[0])


# --------------------------------------------------------------------------- #
# A llama-server that could not read a video
# --------------------------------------------------------------------------- #


class Request:
    def __init__(self, messages):
        self.messages = messages
        self.needs_video = True


class TestAServerThatCouldNotReadIt:
    @pytest.fixture
    def qwen(self, monkeypatch):
        import mc_llm_runtime

        monkeypatch.setattr(mc_llm_runtime, "config", lambda: Configuration("/models/mmproj.gguf"))

    def wire(self, url):
        return [{"role": "user", "content": [{"type": "text", "text": "watch"},
                                             {"type": "input_video", "input_video": {"url": url}}]}]

    def test_it_is_sent_the_frames_once_and_every_video_after_it(self, tmp_path, qwen, caplog):
        clip, url = clip_url(tmp_path)
        request = Request(self.wire(url))
        seen = []

        def work(on_text):
            seen.append(request.messages)
            if video.carries_video(request.messages):
                raise RuntimeError(NOT_READ)
            on_text("I see it.")
            return "I see it."

        heard = []
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            assert sessions._frames_if_refused(work, request)(heard.append) == "I see it."

        assert len(seen) == 2 and request.needs_video is False
        assert video.frames_in(seen[1]) == clip.frames and not video.carries_video(seen[1])
        assert heard == ["I see it."]
        assert any("could not read the video a reply carries" in record.getMessage()
                   and f"sent as {clip.frames} of its frames instead, as every video is"
                   in record.getMessage() for record in caplog.records)
        assert video.frames_reason() and video.way() != video.VIDEO

    def test_a_failure_after_the_reply_began_is_the_replys(self, tmp_path, qwen):
        _clip, url = clip_url(tmp_path)
        request = Request(self.wire(url))
        calls = []

        def work(on_text):
            calls.append(1)
            on_text("Half a")
            raise RuntimeError(NOT_READ)

        with pytest.raises(RuntimeError):
            sessions._frames_if_refused(work, request)(lambda piece: None)
        assert calls == [1] and request.needs_video is True

    def test_a_failure_that_is_not_about_the_video_is_the_replys(self, tmp_path, qwen):
        _clip, url = clip_url(tmp_path)
        request = Request(self.wire(url))
        calls = []

        def work(on_text):
            calls.append(1)
            raise RuntimeError("the request exceeds the available context size")

        with pytest.raises(RuntimeError):
            sessions._frames_if_refused(work, request)(lambda piece: None)
        assert calls == [1] and video._refused == {}, "nothing remembered against the server"

    def test_a_request_with_nothing_to_turn_to_frames_is_not_sent_again(self, qwen):
        """A request said to carry a video whose messages hold none -- a clip that
        could not be read goes as a line of words -- has nothing to send as frames:
        its failure is the reply's, and nothing is remembered against the server."""
        request = Request([{"role": "user", "content": [{"type": "text", "text": "watch"}]}])
        calls = []

        def work(on_text):
            calls.append(1)
            raise RuntimeError(NOT_READ)

        with pytest.raises(RuntimeError):
            sessions._frames_if_refused(work, request)(lambda piece: None)
        assert calls == [1] and video._refused == {} and request.needs_video is True

    def test_how_far_the_prompt_was_read_is_no_reply_begun(self, tmp_path, qwen):
        _clip, url = clip_url(tmp_path)
        request = Request(self.wire(url))
        calls = []

        def work(on_text):
            calls.append(1)
            if len(calls) == 1:
                on_text(sessions._Reading({"total": 10, "cache": 0, "processed": 1}))
                raise RuntimeError(NOT_READ)
            return "seen"

        assert sessions._frames_if_refused(work, request)(lambda piece: None) == "seen"
        assert calls == [1, 1]

    def test_through_a_reply_the_server_is_asked_twice_and_the_reply_comes(self, tmp_path, qwen,
                                                                            monkeypatch):
        clip, url = clip_url(tmp_path)
        asked = []

        class Client:
            def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, **kwargs):
                asked.append(messages)
                if video.carries_video(messages):
                    raise RuntimeError(NOT_READ)
                on_text("A beach.")
                return "A beach."

        class Gpu:
            def __init__(self, *args, **kwargs):
                pass

            def acquire(self):
                if False:
                    yield
                return True

            def release(self):
                pass

        monkeypatch.setattr(sessions, "_client", lambda *args, **kwargs: Client())
        monkeypatch.setattr(sessions, "_placement_notes", lambda: [])
        monkeypatch.setattr(sessions, "_Gpu", Gpu)
        request = sessions.ChatRequest(messages=self.wire(url), needs_vision=True, needs_video=True)

        events = list(sessions._conversation(request, sessions.Cancellation()))

        assert events[-1].kind == sessions.DONE and events[-1].text == "A beach."
        assert len(asked) == 2 and video.frames_in(asked[1]) == clip.frames

    def test_a_reply_without_a_video_is_never_wrapped(self, monkeypatch):
        wrapped = []
        monkeypatch.setattr(sessions, "_frames_if_refused",
                            lambda work, request: wrapped.append(1) or work)

        class Client:
            def stream_chat(self, messages, max_tokens, seed, on_text, cancel=None, **kwargs):
                on_text("ok")
                return "ok"

        class Gpu:
            def __init__(self, *args, **kwargs):
                pass

            def acquire(self):
                if False:
                    yield
                return True

            def release(self):
                pass

        monkeypatch.setattr(sessions, "_client", lambda *args, **kwargs: Client())
        monkeypatch.setattr(sessions, "_placement_notes", lambda: [])
        monkeypatch.setattr(sessions, "_Gpu", Gpu)
        request = sessions.ChatRequest(messages=[{"role": "user", "content": "hi"}])
        assert list(sessions._conversation(request, sessions.Cancellation()))[-1].kind == sessions.DONE
        assert wrapped == []


# --------------------------------------------------------------------------- #
# A video's first frame
# --------------------------------------------------------------------------- #


class TestTheFirstFrame:
    def test_a_videos_first_frame_as_a_player_shows_it(self, tmp_path):
        from test_llm_video import frames_of

        made = make_video(tmp_path / "w.mp4", width=320, height=240, seconds=1.0)
        found = video.first_picture(made)
        assert found.size == (320, 240)
        expected = frames_of(made)[0]
        assert found.getpixel((160, 200)) == expected.getpixel((160, 200))
        assert video.first_picture(tmp_path / "missing.mp4") is None
        # Upright and at its shown shape, as a player shows it: a phone's turn and
        # an anamorphic pixel.
        turned = make_video(tmp_path / "t.mp4", width=320, height=240, seconds=1.0, rotation=90)
        assert video.first_picture(turned).size == (240, 320)
        wide = make_video(tmp_path / "a.mp4", width=320, height=240, seconds=1.0,
                          aspect=Fraction(2, 1))
        assert video.first_picture(wide).size == (640, 240)

    def test_a_kept_clips_is_the_first_jpeg_of_its_clip(self, tmp_path):
        import mc_llm_attachments

        clip = cut_clip(tmp_path)
        held = packets(clip)
        record = video.keep(clip, "Ada")
        sheet = mc_llm_attachments.locate(record)
        assert video.first_frame(sheet) == held[0]
        assert video.first_frame(tmp_path / "a-picture.jpg") is None
        # An AVI beside a sheet whose packets are not JPEGs has no first frame to
        # read off: the sheet is shown instead.
        make_video(tmp_path / "other.avi", width=64, height=48, seconds=0.5, codec="mpeg4")
        assert video.first_frame(tmp_path / "other.jpg") is None

    def test_a_video_a_macro_made_is_shown_by_its_first_frame_kept_apart(self, tmp_path,
                                                                         monkeypatch):
        import mc_plus_jobs

        monkeypatch.setattr(mc_plus_jobs, "outputs_root", lambda: tmp_path / "plus-outputs")
        wangp = tmp_path / "wangp-outputs"
        wangp.mkdir()
        made = make_video(wangp / "w.mp4", width=640, height=360, seconds=1.0)
        monkeypatch.setattr(mc_plus_jobs, "served", lambda job_id, index: (made, "video/mp4"))

        found = mc_plus_jobs.small("j0123456789abcdef", 1)

        assert found == (tmp_path / "plus-outputs" / "j0123456789abcdef.1.first.jpg", "image/jpeg")
        with Image.open(found[0]) as opened:
            assert opened.format == "JPEG" and max(opened.size) == mc_plus_jobs.SMALL_SIDE
        assert sorted(path.name for path in wangp.iterdir()) == ["w.mp4"], "WanGP's folder is WanGP's"
        stamp = found[0].stat().st_mtime_ns
        assert mc_plus_jobs.small("j0123456789abcdef", 1) == found and found[0].stat().st_mtime_ns == stamp
        later = time.time() + 5
        os.utime(made, (later, later))
        mc_plus_jobs.small("j0123456789abcdef", 1)
        assert found[0].stat().st_mtime_ns != stamp, "made again for a newer video"

    def test_a_video_that_cannot_be_read_is_answered_whole(self, tmp_path, monkeypatch):
        import mc_plus_jobs

        monkeypatch.setattr(mc_plus_jobs, "outputs_root", lambda: tmp_path / "plus-outputs")
        broken = tmp_path / "w.mp4"
        broken.write_bytes(b"not a video")
        monkeypatch.setattr(mc_plus_jobs, "served", lambda job_id, index: (broken, "video/mp4"))
        assert mc_plus_jobs.small("j0123456789abcdef", 1) == (broken, "video/mp4")

    def test_a_deleted_thread_takes_its_videos_first_frames_with_it(self, tmp_path, monkeypatch):
        import mc_plus_jobs
        from mc_llm_conversation_store import Key

        monkeypatch.setattr(mc_plus_jobs, "outputs_root", lambda: tmp_path / "plus-outputs")
        (tmp_path / "plus-outputs").mkdir()
        kept = tmp_path / "plus-outputs" / mc_plus_jobs.first_name("j0123456789abcdef", 1)
        kept.write_bytes(b"jpeg")
        monkeypatch.setattr(mc_plus_jobs, "_load", lambda: None)
        monkeypatch.setattr(mc_plus_jobs, "_save_locked", lambda: None)
        monkeypatch.setattr(mc_plus_jobs, "_jobs", {"j0123456789abcdef": {
            "id": "j0123456789abcdef", "character": "Ada", "thread_id": "t1", "state": "done",
            "outputs": [{"kind": "video", "number": 1}]}})

        mc_plus_jobs.forget(Key(character="Ada", thread_id="t1"))

        assert not kept.exists()


class TestTheRoute:
    def test_first_asks_for_a_clips_first_frame_and_a_picture_is_its_own(self, tmp_path,
                                                                        monkeypatch):
        import asyncio

        import mc_llm_attachments
        import mc_llm_conversation_api as api

        if api.Request is None:
            pytest.skip("FastAPI is not installed")

        class App:
            routes = []
            added = {}

            def add_api_route(self, path, handler, methods):
                self.added[path] = handler

        class Asked:
            def __init__(self, url):
                path, _, query = url.partition("?")
                self.path_params = {"ticket": path.rsplit("/", 1)[-1]}
                self.query_params = dict(part.split("=", 1) for part in query.split("&") if part)
                self.headers = {}

        clip = cut_clip(tmp_path)
        held = packets(clip)
        record = video.keep(clip, "Ada")
        plain = keep_picture()
        monkeypatch.setattr(api, "checked", lambda request: None)
        app = App()
        api.install(app=app)
        route = app.added[api.SERVED_ROUTE]

        def body(url):
            answer = asyncio.run(route(Asked(url)))
            return answer.body, answer.media_type

        served = mc_llm_attachments.serving_url(record)
        assert body(served + "?first=1") == (held[0], "image/jpeg")
        assert body(served)[0] == mc_llm_attachments.locate(record).read_bytes(), "its sheet"
        still = mc_llm_attachments.serving_url(plain)
        assert body(still + "?first=1")[0] == mc_llm_attachments.shown_file(plain).read_bytes()
