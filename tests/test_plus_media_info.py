"""``@image.N.info`` and ``@video.N.info``: the settings a picture or video of the
conversation was made with, without the picture or video itself.

2026-12-14, the user's words: "can i use @video to get the LLM to read a videos prompt and
settings? i want to. i dont want it to analyze the video frames, just its content. also
would like @video to be able to access that embedded image. i should be able to @video, for
example, "create this video again but make a new prompt with a new camera angle""; and "Do
we have a @image.N.info as well, so the image is not reread? I'd like that for
consistency."
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest

import mc_llm_media
import mc_plus
import mc_plus_attached as attached
import mc_plus_jobs
import mc_plus_objects as objects
from test_plus_attached import png, pictures_in, submitted, you
from test_plus_conversation import (Model, chats, current, key_of, plus, send,  # noqa: F401
                                    store, thread)
from test_plus_objects import INFOTEXT, MiniPaint
from test_plus_attached import forge  # noqa: F401

FIXTURE = Path(__file__).parent / "fixtures" / "wangp_embedded_source_images.mp4"


# --------------------------------------------------------------------------- #
# The names
# --------------------------------------------------------------------------- #


class TestTheNames:
    def test_info_is_its_own_name_and_never_attaches_the_picture(self):
        text = "@image.4.info and @image.5, @video.2.again, @video.3.info."
        assert [one["word"] for one in mc_llm_media.references(text)] == ["@image.5", "@video.2.again"]
        assert [(one["kind"], one["number"]) for one in mc_llm_media.info_references(text)] == [
            ("image", 4), ("video", 3)]

    @pytest.mark.parametrize("text", ["@image.4.infos", "x@image.4.info", "@image.4.info-x"])
    def test_info_run_on_into_more_of_a_word_is_not_info(self, text):
        assert mc_llm_media.info_references(text) == []
        assert not mc_llm_media.names_info(text)

    def test_it_is_an_object_a_message_names(self):
        assert objects.names_in("make @video.2.info again")
        assert not objects.names_in("make @video.2 again")

    def test_its_macro_is_named_by_the_number(self):
        assert objects.named_macros("again: @video.12.info") == ["object.info.video.12"]
        assert objects.named_macros("@image.3.info") == ["object.info.image.3"]


# --------------------------------------------------------------------------- #
# The pictures a video embeds
# --------------------------------------------------------------------------- #


@pytest.fixture
def kept_store(monkeypatch, tmp_path):
    monkeypatch.setattr(attached, "store_root", lambda: tmp_path / "plus-attached")
    return tmp_path / "plus-attached"


class TestEmbeddedPictures:
    def test_wangps_first_frame_is_read_by_its_own_name(self):
        ((tag, raw),) = attached.embedded_pictures(FIXTURE)
        assert tag == "image_start" and raw.startswith(b"\x89PNG")

    def test_a_video_with_none_or_none_at_all_has_none(self, tmp_path):
        nothing = tmp_path / "x.mp4"
        nothing.write_bytes(b"\0\0\0\x08free" * 4)
        assert attached.embedded_pictures(nothing) == []
        assert attached.embedded_pictures(tmp_path / "missing.mp4") == []

    def test_they_are_kept_beside_the_settings_and_found_again(self, kept_store):
        settings, text = attached.settings_of_video(FIXTURE)
        assert attached.keep_embedded(settings, text, attached.embedded_pictures(FIXTURE)) == 1
        file = attached.keep(settings, text)
        ((tag, path),) = attached.embedded_kept(file)
        assert tag == "image_start" and path.read_bytes().startswith(b"\x89PNG")
        # Kept once: a second cut of the same video writes nothing more.
        assert attached.keep_embedded(settings, text, attached.embedded_pictures(FIXTURE)) == 1

    def test_a_name_not_of_the_stores_shape_finds_none(self, kept_store):
        assert attached.embedded_kept("../x.png") == []


# --------------------------------------------------------------------------- #
# In the conversation
# --------------------------------------------------------------------------- #


def made_by_a_macro(monkeypatch, kind, number, record, path):
    """``@kind.number`` of the thread is what a macro made, ``record``, whose file is ``path``."""
    real = mc_llm_media.records_of
    monkeypatch.setattr(mc_llm_media, "records_of",
                        lambda key, k, n: [record] if (k, int(n)) == (kind, number) else real(key, k, n))
    if kind == "video":
        monkeypatch.setattr(mc_plus_jobs, "served",
                            lambda job, index: (str(path), "video/mp4"))
    else:
        monkeypatch.setattr(mc_plus_jobs, "output_file", lambda found: Path(path))


class TestAPictureOfTheConversation:
    def test_its_settings_go_and_the_picture_does_not(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "here is one", "op-1", attachment=png(INFOTEXT))
        before = pictures_in(model.requests[-1])
        send(plus, "make @image.1.info again in a wide shot", "op-2")
        sent = you(plus)
        assert not sent.image_path
        (kept,) = sent.objects
        assert (kept["attach"], kept["macro"], kept["name"]) == ("media", "object.info.image.1", "@image.1")
        # "so the image is not reread"
        assert pictures_in(model.requests[-1]) <= before
        words = model.last_user()
        assert ("make [object 1: @image.1.info, the settings the picture @image.1 of this "
                "conversation was made with, not the picture itself; they are the macro "
                "object.info.image.1, below] again in a wide shot") in words
        assert "Its prompt: a cat" in words
        assert objects.temporary(key_of(plus), "object.info.image.1")["temporary"] is True

    def test_one_a_macro_made_is_read_from_its_file(self, plus, monkeypatch, forge, tmp_path):
        picture = tmp_path / "made.png"
        picture.write_bytes(png(INFOTEXT))
        made_by_a_macro(monkeypatch, "image", 7, "plus:j0123456789abcdef:1", picture)
        item = objects.media_item(key_of(plus), "image", 7)
        assert item.infotext == INFOTEXT and item.attach == objects.MEDIA

    def test_the_next_reply_reads_a_line_in_its_place(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "here is one", "op-1", attachment=png(INFOTEXT))
        send(plus, "read @image.1.info", "op-2")
        send(plus, "and now?", "op-3")
        earlier = [item for item in model.requests[-1].messages if item["role"] == "user"][-2]
        text = earlier["content"] if isinstance(earlier["content"], str) else " ".join(
            part.get("text", "") for part in earlier["content"] if part.get("type") == "text")
        assert "[object @image.1.info: the settings of the picture @image.1; its macro " \
               "object.info.image.1 can still be called" in text
        assert "Its prompt:" not in text

    @pytest.mark.parametrize("text, said", [
        ("@image.9.info", "There is no @image.9 in this conversation. Type @image to choose one."),
        ("@image.1.info", "@image.1 holds no settings it was made with, so @image.1.info cannot "
                          "read any")])
    def test_what_cannot_go_is_said_and_nothing_is_kept(self, plus, monkeypatch, forge, text, said):
        Model(monkeypatch)
        send(plus, "here is one", "op-1", attachment=png())
        outcome = submitted(plus, text, operation_id="op-2")
        assert outcome["ok"] is False and said in outcome["error"]["message"]
        assert you(plus).text == "here is one"

    def test_a_file_gone_is_said_to_be(self, plus, monkeypatch, forge, tmp_path):
        made_by_a_macro(monkeypatch, "image", 7, "plus:j0123456789abcdef:1", tmp_path / "x.png")
        monkeypatch.setattr(mc_plus_jobs, "output_file", lambda found: None)
        with pytest.raises(objects.ObjectRefused, match="@image.7 is no longer on disk."):
            objects.media_item(key_of(plus), "image", 7)

    def test_the_plain_name_still_attaches_the_picture(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "here is one", "op-1", attachment=png(INFOTEXT))
        send(plus, "look at @image.1", "op-2")
        assert you(plus).image_path and you(plus).objects == []
        assert pictures_in(model.requests[-1]) >= 1


class TestAVideoOfTheConversation:
    def test_its_settings_and_its_first_frame_numbered(self, plus, monkeypatch, tmp_path):
        mini = MiniPaint(monkeypatch)
        model = Model(monkeypatch)
        video = tmp_path / "made.mp4"
        shutil.copy(FIXTURE, video)
        made_by_a_macro(monkeypatch, "video", 1, "plus:j0123456789abcdef:1", video)
        send(plus, "create @video.1.info again with a new camera angle", "op-1")
        (kept,) = you(plus).objects
        assert (kept["kind"], kept["macro"]) == ("video", "object.info.video.1")
        assert mini.asked == [str(video)]
        # No frames: the message carries no picture and no clip.
        assert not you(plus).image_path and pictures_in(model.requests[-1]) == 0
        number = mc_plus.state(key_of(plus))["pictures"]
        (record,) = number
        word = f"@image.{number[record]}"
        assert f"its first frame {word}" in kept["about"]
        assert f"its first frame {word}" in model.last_user()
        # The embedded picture is a picture of the thread a call can name.
        assert mc_plus.picture_file(mc_plus.picture_record(key_of(plus), number[record])) is not None

    def test_named_again_its_first_frame_keeps_its_number(self, plus, monkeypatch, tmp_path):
        MiniPaint(monkeypatch)
        Model(monkeypatch)
        video = tmp_path / "made.mp4"
        shutil.copy(FIXTURE, video)
        made_by_a_macro(monkeypatch, "video", 1, "plus:j0123456789abcdef:1", video)
        send(plus, "@video.1.info", "op-1")
        send(plus, "@video.1.info once more", "op-2")
        assert len(mc_plus.state(key_of(plus))["pictures"]) == 1

    def test_a_clip_of_yours_has_its_embedded_pictures_from_when_it_was_cut(
            self, plus, monkeypatch):
        MiniPaint(monkeypatch)
        settings, text = attached.settings_of_video(FIXTURE)
        attached.keep_embedded(settings, text, attached.embedded_pictures(FIXTURE))
        file = attached.keep(settings, text)
        one = attached.Candidate(name="clip.mp4", kind="video", settings=settings, file=file,
                                 record="ada/clip.avi")
        monkeypatch.setattr(mc_llm_media, "records_of",
                            lambda key, kind, number: ["ada/clip.avi"] if kind == "video" else [])
        item = objects.media_item(key_of(plus), "video", 1, [one])
        assert item.path == attached.path_of(file)
        assert [tag for tag, _raw in item.embedded] == ["image_start"]

    def test_the_log_names_no_file(self, plus, monkeypatch, tmp_path, caplog):
        MiniPaint(monkeypatch)
        Model(monkeypatch)
        video = tmp_path / "secret-name.mp4"
        shutil.copy(FIXTURE, video)
        made_by_a_macro(monkeypatch, "video", 1, "plus:j0123456789abcdef:1", video)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "@video.1.info", "op-1")
        text = " ".join(record.getMessage() for record in caplog.records)
        assert "secret-name" not in text and "numbered 1 picture(s) a video embeds" in text


class TestCuttingAClip:
    def test_the_pictures_it_embeds_are_kept_with_its_settings(self, kept_store):
        import types

        import mc_llm_video_api

        found = mc_llm_video_api._settings_of(types.SimpleNamespace(path=FIXTURE))
        assert found is not None and found[0] == "wangp"
        ((tag, _path),) = attached.embedded_kept(attached.keep(*found))
        assert tag == "image_start"
