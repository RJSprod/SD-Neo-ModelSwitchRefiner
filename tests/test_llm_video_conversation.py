"""A video through a conversation: staged, sent, kept, counted and read back.

"Just enhance conversation mode with the ability to attach video or reasonable
length (maybe need a quick trimmer option)", then "yes to all" (2026-12-09): a
cut clip goes with a message as llama.cpp's ``input_video`` part, the thread
keeps its contact sheet as the message's picture with the clip beside it, a
video is one picture for the thread's last picture or every picture, and an
earlier video goes as its sheet whenever the model running cannot read video.

Through the real service, store, builder and window, with only the model, the
card and the clip's readability stood in -- as ``test_llm_thread_pictures``
checks pictures -- and then each seam a request crosses: the window's prices,
the counter, the local-only guard, the runtime's ffmpeg, the cache update, the
Setup and LLM Studio's composer.
"""

from __future__ import annotations

import logging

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
import mc_llm_video as video
import mc_llm_vision
import mc_llm_window as window_module
from test_llm_context_window import Model
from test_llm_runtime import placed  # noqa: F401  (a fixture)

pytest.importorskip("av")
from test_llm_video import make_video  # noqa: E402  (after the skip: it imports PyAV)

STILL = 300
"""What the builder charges a still (``prompt_master.chat.prompt.IMAGE_TOKENS``)."""

NO_PICTURES = ("The model running has no vision projector, so a video cannot be sent to it. "
               "Choose one in Setup.")
"""The one refusal of a video left since 2026-12-10 (:func:`mc_llm_video.refusal`): a
model that reads pictures but not video, or a llama-server without ffmpeg, is sent a
clip's frames (``test_llm_video_frames``)."""


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(video, "staging_root", lambda: tmp_path / "video-staging")
    monkeypatch.setattr(ops, "_context_size", lambda: 32768)
    monkeypatch.setattr(ops, "_sees", lambda: True)
    monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: False)
    service.reset()
    store_module.registry.reset()
    ops.reset()
    feed.reset()
    compact.reset()
    cache_update.reset()
    staging.reset()
    video.reset()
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
    video.reset()


@pytest.fixture
def chats(store):
    from prompt_master.chat.history import ChatStore

    return ChatStore(store / "chats")


@pytest.fixture
def readable(monkeypatch):
    """Whether the model running is sent a video, as one sentence: ``""`` for yes
    (``text``, :func:`mc_llm_video.refusal`); and whether it goes as its frames
    rather than as a video, as another: ``""`` for a video (``frames``,
    :func:`mc_llm_video.frames_reason`)."""
    said = {"text": "", "frames": ""}
    monkeypatch.setattr(video, "refusal", lambda configuration=None: said["text"])
    monkeypatch.setattr(video, "frames_reason", lambda configuration=None: said["frames"])
    return said


@pytest.fixture
def model(monkeypatch):
    return Model(monkeypatch, reply="I watched it.")


def cut_clip(tmp_path, seconds=2.0, name="in.mp4"):
    source = video.adopt_file(make_video(tmp_path / name, width=640, height=360,
                                         seconds=seconds + 0.5))
    return video.cut(source, 0, seconds)


def staged_clip(tmp_path, seconds=2.0, name="beach.mp4"):
    return staging.stage_video(cut_clip(tmp_path, seconds, name), name)


def picture(colour=(200, 30, 30), size=(24, 18)):
    from PIL import Image

    return Image.new("RGB", size, colour)


def key_of(conversation):
    return store_module.Key(character=conversation.character,
                            thread_id=conversation.identifier)


def current(conversation):
    found, _ = store_module.read(service.chats(), key_of(conversation))
    return found


def submit(action, conversation, payload, operation_id, index=None):
    from test_conversation_service import envelope

    return service.submit(envelope(action, current(conversation), payload=payload,
                                   operation_id=operation_id, index=index))


def send(conversation, text, operation_id, token=""):
    payload = {"text": text}
    if token:
        payload["attachment_token"] = token
    outcome = submit("send", conversation, payload, operation_id)
    if outcome["ok"]:
        assert ops.drain(timeout=10), "a reply did not finish on its own thread"
    return outcome


def parts(request) -> list:
    """Every non-text part a request carried, by its type, in order."""
    return [part["type"] for message in request.messages
            if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") != "text"]


def urls(request, kind) -> list:
    found = []
    for message in request.messages:
        if isinstance(message.get("content"), list):
            for part in message["content"]:
                if part.get("type") == kind:
                    held = part[kind]
                    found.append(held["url"] if isinstance(held, dict) else held)
    return found


def keep_picture(colour=(40, 90, 200)) -> str:
    return mc_llm_attachments.store(picture(colour), "Ada")


# --------------------------------------------------------------------------- #
# Staged
# --------------------------------------------------------------------------- #


class TestStaged:
    def test_a_cut_clip_is_staged_ready_and_described_with_its_numbers(self, tmp_path):
        held = staged_clip(tmp_path)
        assert held.ready and held.kind == "VIDEO" and (held.width, held.height) == (640, 352)
        described = staging.describe(held.token)
        assert described["video"]["frames"] == 4 and described["video"]["kind"] == "video"
        assert described["video"]["preview"].startswith("data:image/jpeg;base64,")

    @pytest.mark.parametrize("ending", ["discard", "consume", "reset"])
    def test_a_staged_clips_folder_goes_with_it(self, tmp_path, ending):
        held = staged_clip(tmp_path)
        folder = held.video.folder
        assert folder.is_dir()
        {"discard": lambda: staging.discard(held.token),
         "consume": lambda: staging.consume(held.token),
         "reset": staging.reset}[ending]()
        assert not folder.exists()

    def test_an_expired_clips_folder_goes_too(self, tmp_path, monkeypatch):
        held = staged_clip(tmp_path)
        held.created -= staging.STAGING_TTL + 5
        staging.expire()
        assert staging.resolve(held.token) is None and not held.video.folder.exists()


# --------------------------------------------------------------------------- #
# Sent and kept
# --------------------------------------------------------------------------- #


class TestSent:
    def test_a_video_goes_as_llama_cpps_video_part_and_is_kept_as_its_picture(
            self, chats, model, readable, tmp_path):
        conversation = chats.new("Ada")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        clip = held.video
        clip_bytes = clip.clip.read_bytes()

        assert send(conversation, "what happens here?", "v-1", held.token)["ok"]

        request = model.asked[-1]
        assert parts(request) == ["input_video"]
        assert request.needs_video is True
        sent = urls(request, "input_video")[0]
        assert sent.startswith("data:video/x-msvideo;base64,")
        assert video.url_tokens(sent) == clip.tokens
        message = chats.load("Ada", conversation.identifier).messages[0]
        assert video.is_video(message) and message.image_name == "beach.mp4"
        assert video.clip_of(message.image_path).read_bytes() == clip_bytes
        assert not clip.folder.exists(), "the staged clip's folder goes once it is kept"

    def test_a_model_shown_no_pictures_refuses_the_attachment_and_keeps_it(
            self, chats, model, readable, tmp_path):
        """Translated on 2026-12-10: a model that reads pictures but not video was
        refused; it is sent the frames now, and only a model shown no pictures is."""
        conversation = chats.new("Ada")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        readable["text"] = NO_PICTURES

        outcome = send(conversation, "what happens here?", "v-1", held.token)

        assert not outcome["ok"] and outcome["error"]["code"] == service.VISION_UNAVAILABLE
        assert outcome["error"]["message"] == readable["text"]
        assert chats.load("Ada", conversation.identifier).messages == []
        assert model.asked == []
        assert staging.resolve(held.token) is held and held.video.folder.is_dir()

    @pytest.mark.parametrize("now", ["", NO_PICTURES], ids=["reads video", "cannot"])
    def test_an_earlier_video_goes_as_what_was_written_down_about_it(
            self, chats, model, readable, tmp_path, now):
        """Translated on 2026-12-09, when a video came to be seen once ("Video takes up
        more space, I never want it to be apart of that list of everything or even
        last"): an earlier video went as its sheet when the model running could not read
        video, and as its clip when it could. It goes as what the character wrote down
        about it either way -- never as a picture, and never refused."""
        conversation = chats.new("Ada")
        chats.save(conversation)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        readable["text"] = now

        assert send(conversation, "and now?", "v-2")["ok"], "a reply is never refused for it"

        request = model.asked[-1]
        assert parts(request) == [] and request.needs_video is False
        first = [message for message in request.messages if message["role"] == "user"][0]
        assert isinstance(first["content"], str)
        assert "What you saw:\nI watched it." in first["content"]
        assert first["content"].endswith("watch")

    def test_a_video_is_no_part_of_the_threads_last_or_every_picture(self, chats, model,
                                                                     readable, tmp_path):
        """Translated on 2026-12-09: a video was one picture for the thread's last
        picture, and taken the still's place. It is none now: the last picture is the
        still, and the video goes with its own message besides; after its reply, every
        picture is the still alone."""
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        conversation.append(USER, "a still first", image_name="a.png", image_path=keep_picture())
        conversation.append(ASSISTANT, "a still")
        chats.save(conversation)

        assert send(conversation, "then a video", "v-1", staged_clip(tmp_path).token)["ok"]
        replied = [request for request in model.asked if not request.prefilled][-1]
        assert parts(replied) == ["image_url", "input_video"], \
            "the still is the last picture, and the video goes with its message besides"

        window_module.set_pictures("Ada", conversation.identifier, window_module.EVERY)
        assert send(conversation, "both?", "v-2")["ok"]
        assert parts(model.asked[-1]) == ["image_url"], "the video is what was written down"

    def test_the_pictures_line_counts_what_went_as_video(self, chats, model, readable, tmp_path,
                                                         caplog):
        conversation = chats.new("Ada")
        chats.save(conversation)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        lines = [record.getMessage() for record in caplog.records
                 if "the video your message carries as its clip" in record.getMessage()]
        assert lines, [record.getMessage() for record in caplog.records]
        assert "0 of the thread's 0 pictures sent" in lines[0], \
            "a video is not counted among the thread's pictures"

    def test_stop_showing_counts_the_pictures_it_put_out_of_view_and_no_video(
            self, chats, model, readable, tmp_path):
        import io

        conversation = chats.new("Ada")
        chats.save(conversation)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        buffer = io.BytesIO()
        picture().save(buffer, format="PNG")
        assert send(conversation, "and this", "v-2",
                    staging.stage(buffer.getvalue(), "still.png").token)["ok"]

        assert submit("set_pictures", conversation, {"sight": "now"}, "v-3")["ok"]

        shown = ops.context_reading(key_of(conversation))["pictures"]
        assert shown["out_of_view"] == 1, "a video is no picture put out of view"
        assert shown["sight"] == 4

    def test_the_cache_and_the_look_ahead_send_the_video_as_the_next_message_will(
            self, chats, model, readable, tmp_path):
        """Translated on 2026-12-09: the cache update read the thread with the clip, as
        the reply had. After the reply, the thread's next prompt begins with your next
        message, which carries what the character wrote down about the video, so that is
        what the update reads -- and so its cache is the next message's."""
        conversation = chats.new("Ada")
        chats.save(conversation)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]

        asked = ops._thread_request(key_of(conversation))

        assert asked.needs_video is False and parts(asked) == []
        assert "What you saw:\nI watched it." in asked.messages[1]["content"]

        assert send(conversation, "and then?", "v-2")["ok"]
        nxt = model.asked[-1]
        assert nxt.messages[:len(asked.messages)] == asked.messages, \
            "the next message's prompt begins with what the update read"


class TestEdited:
    def test_an_edit_puts_a_video_in_place_of_a_picture(self, chats, readable, tmp_path):
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        conversation.append(USER, "look", image_name="a.png", image_path=keep_picture())
        conversation.append(ASSISTANT, "a still")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        folder = held.video.folder

        outcome = submit("edit_message", conversation,
                         {"text": "watch instead", "image_action": service.REPLACE,
                          "attachment_token": held.token}, "e-1", index=0)

        assert outcome["ok"], outcome
        message = chats.load("Ada", conversation.identifier).messages[0]
        assert video.is_video(message) and message.text == "watch instead"
        assert not folder.exists()

    def test_an_edit_refuses_a_video_to_a_model_shown_no_pictures(self, chats, readable,
                                                                    tmp_path):
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        kept = keep_picture()
        conversation.append(USER, "look", image_name="a.png", image_path=kept)
        conversation.append(ASSISTANT, "a still")
        chats.save(conversation)
        readable["text"] = NO_PICTURES

        outcome = submit("edit_message", conversation,
                         {"text": "watch instead", "image_action": service.REPLACE,
                          "attachment_token": staged_clip(tmp_path).token}, "e-1", index=0)

        assert not outcome["ok"] and outcome["error"]["code"] == service.VISION_UNAVAILABLE
        assert chats.load("Ada", conversation.identifier).messages[0].image_path == kept

    def test_the_service_says_what_the_trimmer_estimates_with(self, readable):
        found = service.capabilities()["video"]
        assert found["readable"] is True and found["max_seconds"] == video.MAX_SECONDS


# --------------------------------------------------------------------------- #
# Counted
# --------------------------------------------------------------------------- #


class Counter:
    def message(self, text, still=False, media=None):
        return len(text) + ((STILL if media is None else media) if still else 0)


class TestCounted:
    @pytest.fixture
    def history(self, tmp_path):
        from prompt_master.chat.history import Message

        clip = cut_clip(tmp_path)
        return clip, [Message(role="user", versions=["a"], image_path=keep_picture()),
                      Message(role="assistant", versions=["b"]),
                      Message(role="user", versions=["c"], image_path=video.keep(clip, "Ada")),
                      Message(role="assistant", versions=["d"])]

    def test_the_window_charges_a_video_its_clip_and_a_still_a_stills_price(self, history,
                                                                            readable):
        clip, messages = history
        assert window_module.costs(messages, Counter(), every_picture=True) == [
            1 + STILL, 1, 1 + clip.tokens, 1]

    def test_a_video_sent_as_its_sheet_is_charged_as_a_still(self, history, readable):
        _clip, messages = history
        readable["text"] = "no video"
        assert window_module.costs(messages, Counter(), every_picture=True) == [
            1 + STILL, 1, 1 + STILL, 1]

    def test_a_reading_charges_a_carried_video_its_clip(self, history, readable):
        clip, messages = history
        assert ops._picture_tokens(messages[2], STILL) == clip.tokens
        assert ops._picture_tokens(messages[0], STILL) == STILL

    def test_the_meter_charges_a_video_without_a_reply_its_clip(self, chats, readable,
                                                                 tmp_path):
        """Translated on 2026-12-09: the meter charged the clip after its reply. Now it
        charges the clip only while the message that carries it has no reply -- what
        Send again would send -- and after that what the character wrote down."""
        from prompt_master.chat.history import USER

        clip = cut_clip(tmp_path)
        conversation = chats.new("Ada")
        conversation.append(USER, "watch", image_name="beach.mp4",
                            image_path=video.keep(clip, "Ada"))
        chats.save(conversation)
        key = key_of(conversation)

        as_video = ops.context_reading(key)["used"]
        readable["text"] = NO_PICTURES
        ops._readings.clear()
        as_sheet = ops.context_reading(key)["used"]

        assert clip.tokens != STILL
        assert as_video - as_sheet == clip.tokens - STILL

    def test_after_its_reply_the_meter_charges_what_was_written_down(self, chats, model,
                                                                     readable, tmp_path):
        conversation = chats.new("Ada")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        clip = held.video
        assert send(conversation, "watch", "v-1", held.token)["ok"]
        key = key_of(conversation)

        described = ops.context_reading(key)["used"]
        readable["text"] = NO_PICTURES
        ops._readings.clear()
        assert ops.context_reading(key)["used"] == described, \
            "what was written down is words, whatever the model reads"
        assert described < clip.tokens

    def test_the_window_moves_by_what_the_next_request_carries(self, chats, model, readable,
                                                               tmp_path):
        """Looking ahead after the reply that watched it, the window counts the video
        as the next message will send it -- what was written down -- and not as the
        clip that went once."""
        conversation = chats.new("Ada")
        chats.save(conversation)
        assert send(conversation, "watch", "v-1", staged_clip(tmp_path).token)["ok"]
        key = key_of(conversation)
        history = list(current(conversation).messages)

        def total(**named):
            found, _extra, _counter = ops._windowed(
                key, history, ops._character("Ada"), ops._persona(), reply_limit=64,
                every=False, emotion="", steer="", persist=False, **named)
            return found.total

        ahead = total(ahead=True)
        assert ahead == total(ahead=True, spent=True)
        assert total(ahead=True, spent=False) > ahead, "the clip costs more than its words"

    def test_a_requests_count_reads_a_clips_cost_off_its_header(self, history):
        clip, messages = history
        url = video.clip_url(messages[2].image_path)
        counter = mc_llm_tokens.Counter(None)
        with_clip, _ = counter.prompt([{"role": "user", "content": [
            {"type": "text", "text": "watch"},
            {"type": "input_video", "input_video": {"url": url}}]}])
        alone, _ = counter.prompt([{"role": "user", "content": [
            {"type": "text", "text": "watch"}]}])
        assert with_clip - alone == clip.tokens


# --------------------------------------------------------------------------- #
# The guard every request passes
# --------------------------------------------------------------------------- #


class TestLocalOnly:
    @pytest.mark.parametrize("part", [
        {"type": "input_video", "input_video": {"url": "data:video/x-msvideo;base64,AAAA"}},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
        {"type": "input_video", "input_video": "data:video/x-msvideo;base64,AAAA"}])
    def test_an_embedded_clip_goes(self, part):
        from prompt_master.inference.local_only import check_messages

        check_messages([{"role": "user", "content": [part]}])

    @pytest.mark.parametrize("url", ["https://example.com/clip.mp4", "file:///tmp/clip.mp4",
                                     "/tmp/clip.mp4", "C:\\clips\\clip.mp4", ""])
    @pytest.mark.parametrize("kind", ["input_video", "video_url"])
    def test_a_clip_by_reference_is_refused(self, url, kind):
        from prompt_master.inference.local_only import NotLocal, check_messages

        with pytest.raises(NotLocal, match="by reference"):
            check_messages([{"role": "user", "content": [{"type": kind, kind: {"url": url}}]}])


# --------------------------------------------------------------------------- #
# The runtime's ffmpeg
# --------------------------------------------------------------------------- #


HELP = "  --mmproj FILE\n  --video-ffmpeg-dir DIR\n"


@pytest.fixture
def ffmpeg_state(monkeypatch, tmp_path):
    """ffmpeg where llama-server looks: nowhere, on the PATH, or the Setup's."""
    import mc_llm_ffmpeg

    state = {"where": "none"}
    folder = tmp_path / "runtime-ffmpeg"

    def find():
        if state["where"] == "setup":
            return mc_llm_ffmpeg.Found(mc_llm_ffmpeg.INSTALLED, folder, "8.1.2")
        if state["where"] == "path":
            return mc_llm_ffmpeg.Found(mc_llm_ffmpeg.ON_PATH, tmp_path / "usr-bin")
        return mc_llm_ffmpeg.Found(mc_llm_ffmpeg.MISSING if mc_llm_ffmpeg.downloadable()
                                   else mc_llm_ffmpeg.UNAVAILABLE)

    monkeypatch.setattr(mc_llm_ffmpeg, "find", find)
    monkeypatch.setattr(mc_llm_ffmpeg, "installed",
                        lambda: folder if state["where"] == "setup" else None)
    return state


class TestTheRuntime:
    @pytest.fixture
    def server(self, monkeypatch, tmp_path, ffmpeg_state):
        import mc_llm_runtime as runtime
        from test_llm_runtime import set_free
        from test_llm_vision import configure

        configure(monkeypatch, tmp_path)
        set_free(monkeypatch, 40)
        monkeypatch.setattr(runtime, "_capability_text", lambda configuration=None: HELP)
        armed = []
        monkeypatch.setattr(runtime, "_arm_flags", lambda flags: armed.append(list(flags)))
        monkeypatch.setattr(runtime, "OFFLOAD_WAIT_SECONDS", 0.0)
        from test_llm_runtime import FakeProcess

        started = []
        managed = runtime.Runtime()
        monkeypatch.setattr(managed, "_new_process", lambda: FakeProcess(started))
        yield managed, started, armed
        managed.stop()

    def test_a_video_with_no_ffmpeg_anywhere_is_refused_before_anything_starts(
            self, server, ffmpeg_state):
        import mc_llm_ffmpeg

        managed, started, _armed = server
        with pytest.raises(RuntimeError) as refused:
            managed.client(needs_video=True)
        assert str(refused.value) == mc_llm_ffmpeg.missing_sentence()
        assert started == []

    def test_a_warm_server_from_before_the_setups_ffmpeg_is_started_again_once(
            self, server, ffmpeg_state, placed):
        managed, started, armed = server
        ffmpeg_state["where"] = "path"
        managed.client(needs_vision=True)
        assert len(started) == 1 and "--video-ffmpeg-dir" not in armed[-1]

        ffmpeg_state["where"] = "setup"
        assert managed.warm_client(needs_vision=True) is not None, "a picture is still read"
        assert managed.warm_client(needs_video=True) is None, "a video is not, until restarted"
        managed.client(needs_video=True)
        assert len(started) == 2
        assert armed[-1][armed[-1].index("--video-ffmpeg-dir") + 1].endswith("runtime-ffmpeg")

        managed.client(needs_video=True)
        managed.client()
        assert len(started) == 2, "the server started with it is kept for every video after"
        assert managed.warm_client(needs_video=True) is not None

    def test_ffmpeg_on_the_path_restarts_nothing(self, server, ffmpeg_state, placed):
        managed, started, armed = server
        ffmpeg_state["where"] = "path"
        managed.client(needs_vision=True)
        managed.client(needs_video=True)
        assert len(started) == 1 and all("--video-ffmpeg-dir" not in flags for flags in armed)

    def test_a_video_needs_the_projector(self, server, ffmpeg_state, placed):
        managed, started, _armed = server
        ffmpeg_state["where"] = "path"
        managed.client(needs_video=True)
        assert started[-1][0][2] is not None, "started without --mmproj"

    def test_a_video_asks_for_the_projector_where_it_loads_only_for_a_picture(
            self, server, ffmpeg_state, placed, host):
        managed, started, _armed = server
        host.shared.opts.set(mc_llm_vision.OPT_PROJECTOR, mc_llm_vision.PROJECTOR_ON_DEMAND)
        ffmpeg_state["where"] = "path"
        managed.client()
        assert started[-1][0][2] is None, "a text turn starts with no projector here"
        managed.client(needs_video=True)
        assert len(started) == 2 and started[-1][0][2] is not None, "started without --mmproj"


class TestTheWordsReachTheRuntime:
    def test_a_client_is_asked_for_video_only_when_a_request_carries_one(self, monkeypatch):
        import mc_llm_sessions as sessions

        asked = []

        class Runtime:
            def client(self, needs_vision, **words):
                asked.append((needs_vision, words))
                return "client"

        class Chosen:
            runtime = Runtime()
            configuration = None

            class registry:
                @staticmethod
                def make_room_for(role, configuration):
                    return None

        monkeypatch.setattr(sessions, "_runtime_for", lambda role: Chosen())
        sessions._client(False)
        sessions._client(True, needs_video=True)
        assert asked == [(False, {"reserve": 0, "cancel": None}),
                         (True, {"reserve": 0, "cancel": None, "needs_video": True})]

    def test_a_reply_carrying_a_video_asks_its_client_for_one(self, monkeypatch):
        import mc_llm_sessions as sessions

        def acquire(self):
            return True
            yield  # pragma: no cover

        monkeypatch.setattr(sessions._Gpu, "acquire", acquire)
        monkeypatch.setattr(sessions, "_preparing", lambda role="": "Preparing…")
        monkeypatch.setattr(sessions, "_placement_notes", lambda role="": [])
        asked = []

        def client(needs_vision=False, **words):
            asked.append((needs_vision, words.get("needs_video")))
            raise RuntimeError("Video needs ffmpeg.")

        monkeypatch.setattr(sessions, "_client", client)
        for request in (sessions.ChatRequest(messages=[], needs_video=True),
                        sessions.ChatRequest(messages=[], needs_vision=True),
                        sessions.ChatRequest(messages=[])):
            events = list(sessions._conversation(request, sessions.Cancellation()))
            assert events[-1].kind == sessions.FAILED and "ffmpeg" in events[-1].text
        assert asked == [(True, True), (True, None), (False, None)]

    def test_the_cache_update_asks_a_warm_server_that_can_read_the_threads_video(
            self, monkeypatch):
        import mc_llm_sessions as sessions

        asked = []

        class Runtime:
            def warm_client(self, needs_vision=False, **words):
                asked.append((needs_vision, words))
                return "client"

        class Chosen:
            runtime = Runtime()

        monkeypatch.setattr(sessions, "_runtime_for", lambda role: Chosen())
        cache_update._warm(sessions.ChatRequest(messages=[], needs_vision=True))
        cache_update._warm(sessions.ChatRequest(messages=[], needs_video=True))
        assert asked == [(True, {}), (True, {"needs_video": True})]


# --------------------------------------------------------------------------- #
# The Setup
# --------------------------------------------------------------------------- #


class TestTheSetup:
    def test_the_video_line_says_where_ffmpeg_is_and_offers_the_download_on_windows(
            self, monkeypatch, ffmpeg_state):
        import mc_llm_ffmpeg
        import mc_llm_setup_panel as setup

        monkeypatch.setattr(mc_llm_ffmpeg, "downloadable", lambda: True)
        monkeypatch.setattr(mc_llm_ffmpeg, "status", lambda: {
            "state": "missing", "release": "", "installing": False, "offer_install": True,
            "message": "Not installed. Videos in a conversation need it."})
        assert setup.video_offered() is True
        assert "Not installed" in setup.video_html()
        assert setup.install_label() == "Install ffmpeg (110 MB)"

    def test_a_press_installs_it_and_says_so(self, monkeypatch, ffmpeg_state):
        import mc_llm_ffmpeg
        import mc_llm_setup_panel as setup

        installed = []

        def install(on_status=None, on_progress=None):
            on_status("Downloading ffmpeg 8.1.2…")
            on_progress(0.5)
            installed.append(True)
            ffmpeg_state["where"] = "setup"
            return "folder"

        monkeypatch.setattr(mc_llm_ffmpeg, "downloadable", lambda: True)
        monkeypatch.setattr(mc_llm_ffmpeg, "install", install)
        frames = list(setup.on_install_ffmpeg(progress=lambda *a, **k: None))
        assert installed == [True]
        line, button = frames[-1]
        assert "is installed for llama.cpp" in line and "starts the model again" in line
        assert button.get("visible") is False

    def test_nothing_is_offered_while_an_install_runs(self, monkeypatch):
        import mc_llm_ffmpeg
        import mc_llm_setup_panel as setup

        monkeypatch.setattr(mc_llm_ffmpeg, "status", lambda: {
            "state": "missing", "release": "", "installing": True, "offer_install": True,
            "message": "Not installed."})
        assert setup.video_offered() is False
        assert "being installed" in setup.video_html()

    def test_nothing_is_installed_where_nothing_is_offered(self, monkeypatch, ffmpeg_state):
        import mc_llm_ffmpeg
        import mc_llm_setup_panel as setup

        monkeypatch.setattr(mc_llm_ffmpeg, "downloadable", lambda: False)
        monkeypatch.setattr(mc_llm_ffmpeg, "install", lambda *a, **k: pytest.fail("installed"))
        frames = list(setup.on_install_ffmpeg(progress=lambda *a, **k: None))
        assert len(frames) == 1 and frames[0][1].get("visible") is False


# --------------------------------------------------------------------------- #
# LLM Studio's composer
# --------------------------------------------------------------------------- #


class Seeing:
    def __init__(self, inner):
        self._inner = inner
        self.sees = True

    def __getattr__(self, name):
        return getattr(self._inner, name)


class TestTheComposer:
    def test_a_clip_handed_over_shows_its_sheet_says_its_cost_and_is_remembered(self, tmp_path):
        held = staged_clip(tmp_path)
        from PIL import Image, ImageChops

        chip, notice, remembered = mc_llm_chat_panel._attach_staged(held.token)
        sheet = Image.open(held.video.sheet).convert("RGB")
        assert chip["visible"] is True and chip["value"].size == sheet.size
        assert ImageChops.difference(chip["value"], sheet).getbbox() is None
        assert "A 2 s clip (4 frames, about 454 tokens) of beach.mp4" in notice
        assert remembered == held.token

    def test_a_picture_handed_over_remembers_no_clip(self, tmp_path):
        import io

        buffer = io.BytesIO()
        picture().save(buffer, format="PNG")
        held = staging.stage(buffer.getvalue(), "photo.png")
        _chip, _notice, remembered = mc_llm_chat_panel._attach_staged(held.token)
        assert remembered == ""

    def test_the_chips_own_choices_forget_the_clip(self):
        assert mc_llm_chat_panel._cleared_attachment()[2] == ""
        assert mc_llm_chat_panel._picked_picture() == ""

    def test_send_sends_the_clip_while_the_chip_shows_it_and_never_again(
            self, chats, model, readable, tmp_path, monkeypatch):
        import mc_llm_runtime

        real = mc_llm_runtime.config
        monkeypatch.setattr(mc_llm_runtime, "config", lambda *a, **k: Seeing(real(*a, **k)))
        conversation = chats.new("Ada")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        sheet = mc_llm_chat_panel._sheet_of(held.video)

        for _ in mc_llm_chat_panel._send("Ada", conversation.identifier, "watch", sheet, None,
                                         held.token):
            pass
        assert ops.drain(timeout=10)
        replies = [request for request in model.asked if not request.prefilled]
        assert parts(replies[-1]) == ["input_video"]

        # The token stays in the page's State; the chip Send emptied sends nothing.
        for _ in mc_llm_chat_panel._send("Ada", conversation.identifier, "and?", None, None,
                                         held.token):
            pass
        assert ops.drain(timeout=10)
        replies = [request for request in model.asked if not request.prefilled]
        # Translated on 2026-12-09: the earlier video went as the thread's last picture.
        # It goes as what the character wrote down about it now (mc_llm_media).
        assert len(replies) == 2 and parts(replies[-1]) == [], \
            "the earlier video goes as what was written down, not as a new attachment"
        thread = chats.load("Ada", conversation.identifier).messages
        assert [bool(message.image_path) for message in thread] == [True, False, False, False]

    def test_send_says_why_a_clip_cannot_go_and_sends_nothing(self, chats, model, readable,
                                                              tmp_path):
        conversation = chats.new("Ada")
        chats.save(conversation)
        held = staged_clip(tmp_path)
        readable["text"] = NO_PICTURES

        frames = list(mc_llm_chat_panel._send("Ada", conversation.identifier, "watch",
                                              mc_llm_chat_panel._sheet_of(held.video), None,
                                              held.token))

        assert any(NO_PICTURES in str(part) for part in frames[-1])
        assert model.asked == [] and chats.load("Ada", conversation.identifier).messages == []

    def test_an_edit_whose_chip_still_shows_the_sheet_keeps_the_clip(self, chats, readable,
                                                                     tmp_path):
        from prompt_master.chat.history import ASSISTANT, USER

        conversation = chats.new("Ada")
        kept = video.keep(cut_clip(tmp_path), "Ada")
        conversation.append(USER, "watch", image_name="beach.mp4", image_path=kept)
        conversation.append(ASSISTANT, "watched")
        chats.save(conversation)
        message = chats.load("Ada", conversation.identifier).messages[0]
        from PIL import Image

        shown = Image.open(mc_llm_attachments.locate(kept)).convert("RGB")
        assert mc_llm_chat_panel._shows_its_clip(message, shown)
        assert not mc_llm_chat_panel._shows_its_clip(message, picture(size=shown.size))

        mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 0, "watch again", shown)

        edited = chats.load("Ada", conversation.identifier).messages[0]
        assert edited.image_path == kept and video.is_video(edited)
        assert edited.text == "watch again"
