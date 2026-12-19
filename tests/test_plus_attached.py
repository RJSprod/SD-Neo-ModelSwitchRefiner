"""``@object.info.attach``: a picture or video attached in a Conversation+ thread, named by
the settings it was made with.

2026-12-11, the user's words: "If i attach an image that has png info, or content for
wan2gp, it should be treated like an object. @object.info.attach should be a way reference
my attachments which have info. This should not cause any of the information to be
attached twice! the @object.info.attach becomes the only copy. So i should be able to say
"show me the prompt from @object.info.attach.someimage.png""; and, asked which, "This is
only for attachments from the conversation. SO anything i attached in that message thread
shows up."

The module (``mc_plus_attached``) -- reading settings from a picture's own bytes as it
arrives, keeping them alone, naming an attachment, the page's list -- then staging, then the
conversation: the real service and store, the model, Forge and Mini Paint NEO stand-ins.
"""

from __future__ import annotations

import io
import json
import logging
import types

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_conversation_service as service
import mc_plus
import mc_plus_api as api
import mc_plus_attached as attached
import mc_plus_objects as objects
from prompt_master.chat.history import Message
from test_plus_conversation import (Model, chats, current, key_of, plus, send,  # noqa: F401
                                    store, thread)
from test_plus_objects import INFOTEXT, Checkpoints, Generate, MiniPaint, infotext_of

WANGP = json.dumps({"type": "WanGP v9.2 by DeepBeepMeep - LTX 2.3 Distilled", "prompt": "a fox",
                    "model_type": "ltx2_22B_distilled", "num_inference_steps": 8})
FORGE = "a red cat\nNegative prompt: blurry\nSteps: 12, Sampler: Euler, CFG scale: 1, Seed: 7"


def png(text=None, key="parameters", colour=(200, 30, 30), itxt=False) -> bytes:
    from PIL import Image, PngImagePlugin

    meta = None
    if text is not None:
        meta = PngImagePlugin.PngInfo()
        (meta.add_itxt if itxt else meta.add_text)(key, text)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), colour).save(buffer, format="PNG", pnginfo=meta)
    return buffer.getvalue()


def jpeg(comment: bytes) -> bytes:
    """A JPEG with an EXIF UserComment, as Forge (big-endian UTF-16 or ASCII) and WanGP
    (little-endian UTF-16) write one."""
    from PIL import Image

    exif = Image.Exif()
    ifd = exif.get_ifd(0x8769)
    ifd[0x9286] = comment
    exif[0x8769] = ifd
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buffer, "JPEG", exif=exif.tobytes())
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Reading a picture's own settings
# --------------------------------------------------------------------------- #


class TestReadingSettings:
    def test_forges_infotext_in_a_png(self):
        assert attached.settings_of_picture(png(FORGE)) == ("forge", FORGE)

    def test_wangps_settings_in_a_pngs_comment(self):
        assert attached.settings_of_picture(png(WANGP, "comment", itxt=True)) == ("wangp", WANGP)

    def test_wangps_settings_whose_prompt_reads_like_forges_are_still_wangps(self):
        settings = json.dumps({"type": "WanGP v9.2 by DeepBeepMeep - LTX 2.3 Distilled",
                               "prompt": "a fox, Steps: 20 of them, slowly"})
        assert attached._forge(settings), "the prompt alone reads as a Forge parameter line"
        assert attached.settings_of_picture(png(settings, "comment", itxt=True)) == (
            "wangp", settings)

    @pytest.mark.parametrize("comment, settings, text", [
        (b"UNICODE\0" + WANGP.encode("utf-16-le"), "wangp", WANGP),
        (b"UNICODE\0" + FORGE.encode("utf-16-be"), "forge", FORGE),
        (b"ASCII\0\0\0" + FORGE.encode("ascii"), "forge", FORGE)])
    def test_an_exif_user_comment_either_way_round(self, comment, settings, text):
        assert attached.settings_of_picture(jpeg(comment)) == (settings, text)

    @pytest.mark.parametrize("raw", [png(), png("a cat with no parameters"),
                                     png('{"type": "Something else"}', "comment"),
                                     b"not a picture", b""])
    def test_a_picture_that_carries_neither_has_none(self, raw):
        assert attached.settings_of_picture(raw) is None

    def test_a_video_is_read_by_its_container_and_never_raises(self, tmp_path, monkeypatch):
        av = types.SimpleNamespace()

        class Opened:
            def __init__(self, tags):
                self.metadata = tags

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        tags = {"comment": WANGP}
        # metadata_errors: WanGP's embedded source pictures are read past (mc_llm_video).
        av.open = lambda path, metadata_errors="strict": Opened(tags)
        monkeypatch.setitem(__import__("sys").modules, "av", av)
        assert attached.settings_of_video(tmp_path / "x.mp4") == ("wangp", WANGP)
        tags.clear()
        assert attached.settings_of_video(tmp_path / "x.mp4") is None
        av.open = lambda path: (_ for _ in ()).throw(OSError("no"))
        assert attached.settings_of_video(tmp_path / "x.mp4") is None


class TestKeeping:
    def test_forges_are_kept_as_text_once(self, store):
        name = attached.keep("forge", FORGE)
        assert name.endswith(".txt") and attached.keep("forge", FORGE) == name
        assert attached.text_of(name) == FORGE
        assert attached.path_of(name).parent == attached.store_root()

    def test_wangps_are_kept_in_a_picture_wangps_reader_reads(self, store):
        from PIL import Image

        name = attached.keep("wangp", WANGP)
        assert name.endswith(".png") and attached.text_of(name) is None
        kept = attached.path_of(name)
        with Image.open(kept) as picture:
            assert picture.size == (1, 1) and picture.text["comment"] == WANGP
        assert attached.settings_of_picture(kept.read_bytes()) == ("wangp", WANGP)

    @pytest.mark.parametrize("name", ["../secret.txt", "x.txt", "", None,
                                      "0" * 32 + ".jpg", "0" * 32 + ".txt"])
    def test_only_a_kept_file_of_its_own_shape_is_found(self, store, name):
        assert attached.path_of(name) is None

    def test_a_file_in_the_store_not_of_its_shape_is_never_one(self, store):
        root = attached.store_root()
        root.mkdir(parents=True, exist_ok=True)
        (root / "other.txt").write_text(FORGE, encoding="utf-8")
        (root.parent / "secret.txt").write_text(FORGE, encoding="utf-8")
        for name in ("other.txt", "../secret.txt"):
            assert attached.path_of(name) is None and attached.text_of(name) is None

    def test_nothing_is_kept_of_no_settings(self, store):
        with pytest.raises(ValueError):
            attached.keep("forge", "")
        with pytest.raises(ValueError):
            attached.keep("other", "x")


# --------------------------------------------------------------------------- #
# Naming one
# --------------------------------------------------------------------------- #


def upload(name, settings="", text="", token="tok", video=None):
    return types.SimpleNamespace(name=name, info=settings, info_text=text, token=token, video=video)


def message(role, text, image_path="", image_name="", more=None, infos=None):
    return Message(role=role, versions=[text], image_path=image_path, image_name=image_name,
                   more_images=more or [], infos=infos or [])


class TestWhichAttachments:
    def test_this_messages_uploads_then_the_threads_newest_first(self):
        history = [message("user", "one", "a.png", "first.png",
                           infos=[{"record": "a.png", "name": "first.png", "kind": "image",
                                   "settings": "forge", "file": "0" * 32 + ".txt"}]),
                   message("assistant", "ok"),
                   message("user", "two", "b.png", "second.png",
                           more=[{"path": "c.png", "name": "third.png"}])]
        found = attached.candidates([upload("here.png", "forge", FORGE)], history)
        assert [(one.name, one.here) for one in found] == [("here.png", True), ("second.png", False),
                                                           ("third.png", False), ("first.png", False)]
        assert found[0].text == FORGE and found[0].token == "tok"
        assert (found[3].settings, found[3].record) == ("forge", "a.png")
        assert found[1].settings == ""

    def test_a_video_upload_is_a_video(self):
        (found,) = attached.candidates([upload("clip.mp4", video=object())], [])
        assert found.kind == attached.VIDEO

    def test_a_replys_pictures_are_never_the_users_attachments(self):
        # "anything i attached in that message thread": a picture a reply holds is not one.
        history = [message("user", "one", "a.png", "mine.png"),
                   message("assistant", "made", "b.png", "made.png",
                           more=[{"path": "c.png", "name": "also made.png"}])]
        assert [one.name for one in attached.candidates([], history)] == ["mine.png"]


class TestReadingNames:
    NAMES = ["photo.png", "photo.png.png", "my photo.png", "PIC.JPG"]

    def test_the_longest_name_its_words_begin_with(self):
        found = attached.references("from @object.info.attach.photo.png.png, and "
                                    "@object.info.attach.photo.png please", self.NAMES)
        assert [(ref.name, ref.status) for ref in found] == [("photo.png.png", "ok"),
                                                             ("photo.png", "ok")]

    def test_a_name_with_a_space_with_quotes_or_without_ignoring_case(self):
        found = attached.references('@object.info.attach."my photo".png and '
                                    "@object.info.attach.My Photo.png, @object.info.attach.pic.jpg.",
                                    self.NAMES)
        assert [ref.name for ref in found] == ["my photo.png", "my photo.png", "PIC.JPG"]
        assert all(ref.status == "ok" for ref in found)

    def test_one_the_thread_has_not_is_unknown_and_none_at_all_unfinished(self):
        found = attached.references("@object.info.attach.nowhere.png and @object.info.attach "
                                    "and @object.info.attach.", self.NAMES)
        assert [(ref.name, ref.status) for ref in found] == [("nowhere.png", "unknown"),
                                                             ("", "unfinished"), ("", "unfinished")]

    def test_a_folder_object_named_info_attach_is_none_of_these(self):
        # @object.info.attachments.png is a picture of the folder whose name starts so.
        assert attached.references("@object.info.attachments.png", self.NAMES) == []

    def test_the_longest_name_whatever_order_the_names_come_in(self):
        found = attached.references("@object.info.attach.my photo 2.png please",
                                    ["my photo", "my photo 2.png"])
        assert [(ref.name, ref.status) for ref in found] == [("my photo 2.png", "ok")]

    def test_a_name_runs_on_into_more_of_a_word_is_not_that_name(self):
        found = attached.references("@object.info.attach.cat.pngx", ["cat.png"])
        assert [(ref.name, ref.status) for ref in found] == [("cat.pngx", "unknown")]

    def test_a_quoted_name_the_thread_has_not_is_unknown(self):
        found = attached.references('@object.info.attach."no where".png', ["cat.png"])
        assert [(ref.name, ref.status) for ref in found] == [("no where.png", "unknown")]

    def test_a_mark_that_ends_the_sentence_is_no_part_of_an_unknown_name(self):
        found = attached.references("is it @object.info.attach.nope.png. Or "
                                    "@object.info.attach.gone.jpg: that one", ["cat.png"])
        assert [(ref.name, ref.status, ref.written) for ref in found] == [
            ("nope.png", "unknown", "@object.info.attach.nope.png"),
            ("gone.jpg", "unknown", "@object.info.attach.gone.jpg")]

    def test_beside_a_folder_object_an_attachment_is_no_file_of_the_folders(self):
        # The folder's own reading leaves @object.info.attach to mc_plus_attached.
        found = objects.references("@object.manual.txt with @object.info.attach.photo.png",
                                   ["manual.txt"])
        assert [(ref.name, ref.status) for ref in found] == [("manual.txt", "ok")]

    def test_a_messages_own_record_names_its_attachments_macro(self):
        # The words alone cannot reach "my photo.png" (a space, no quotes): the record can.
        assert "object.info.attach.my-photo.png" in objects.named_macros(
            "again @object.info.attach.my photo.png",
            objects=[{"macro": "object.info.attach.my-photo.png"}])


class TestThePagesList:
    def test_newest_first_a_name_once_with_its_settings_and_a_small_copy(self, store):
        kept = attached.keep("forge", FORGE)
        history = [message("user", "one", "rec1.png", "first.png",
                           infos=[{"record": "rec1.png", "settings": "forge", "file": kept}]),
                   message("user", "two", "rec2.png", "first.png"),
                   message("user", "three", "rec3.png", "gone.png",
                           infos=[{"record": "rec3.png", "settings": "forge", "file": "1" * 32 + ".txt"}])]
        found = attached.listing(None, history)
        # A kept file that is gone is no settings; the name once, the newest's.
        assert [(row["name"], row["info"]) for row in found] == [("gone.png", ""), ("first.png", "")]
        # A picture no longer kept has no small copy to offer.
        assert found[0]["url"] == ""

    def test_a_videos_small_copy_is_its_first_frame(self, store, monkeypatch):
        import mc_llm_attachments

        monkeypatch.setattr(mc_llm_attachments, "serving_url", lambda record: "/served/" + record)
        history = [message("user", "a clip", "clip.png", "clip.mp4",
                           infos=[{"record": "clip.png", "kind": "video", "settings": "",
                                   "file": ""}]),
                   message("user", "a picture", "pic.png", "pic.png")]
        found = attached.listing(None, history)
        assert [(row["name"], row["kind"], row["url"]) for row in found] == [
            ("pic.png", "image", "/served/pic.png"),
            ("clip.mp4", "video", "/served/clip.png?first=1")]


# --------------------------------------------------------------------------- #
# Staging: read as it arrives, before it is rebuilt
# --------------------------------------------------------------------------- #


class TestStaging:
    def test_a_pictures_settings_are_read_and_the_picture_kept_has_none(self, store):
        staged = staging.stage(png(FORGE), "photo.png")
        assert (staged.info, staged.info_text) == ("forge", FORGE)
        assert staged.describe()["info"] == "forge"
        assert "info_text" not in staged.describe()
        from PIL import Image

        buffer = io.BytesIO()
        staged.image.save(buffer, "PNG")
        assert attached.settings_of_picture(buffer.getvalue()) is None

    def test_one_with_none_says_none(self, store):
        staged = staging.stage(png(), "plain.png")
        assert staged.info == "" and "info" not in staged.describe()


# --------------------------------------------------------------------------- #
# In the conversation
# --------------------------------------------------------------------------- #


def you(conversation):
    return [message for message in current(conversation).messages if message.role == "user"][-1]


def submitted(conversation, text, attachment=b"", operation_id="op-9"):
    from test_conversation_service import envelope

    payload = {"text": text}
    if attachment:
        payload["attachment_token"] = staging.stage(attachment, "photo.png").token
    return service.submit(envelope("send", current(conversation), payload=payload,
                                   operation_id=operation_id))


def pictures_in(request):
    found = 0
    for item in request.messages:
        content = item.get("content")
        if isinstance(content, list):
            found += sum(1 for part in content if part.get("type") == "image_url")
    return found


@pytest.fixture
def forge(monkeypatch, tmp_path):
    Checkpoints(monkeypatch, tmp_path)
    Generate(monkeypatch)
    infotext_of(monkeypatch)


class TestInTheConversation:
    def test_the_picture_goes_once_and_its_settings_with_it(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "show me the prompt from @object.info.attach.photo.png", attachment=png(INFOTEXT))
        sent = you(plus)
        assert sent.image_path
        (info,) = sent.infos
        assert (info["record"], info["settings"]) == (sent.image_path, "forge")
        assert attached.text_of(info["file"]) == INFOTEXT
        (kept,) = sent.objects
        assert (kept["attach"], kept["macro"], kept["record"]) == ("here", "object.info.attach.photo.png",
                                                                  sent.image_path)
        # "This should not cause any of the information to be attached twice!"
        assert pictures_in(model.requests[-1]) == 1
        words = model.last_user()
        assert words.startswith("[@image.1] show me the prompt from [object 1: photo.png, the picture "
                                "@image.1 attached to this message; its settings are the macro "
                                "object.info.attach.photo.png, below]")
        assert "Its prompt: a cat\n" in words
        assert objects.temporary(key_of(plus), "object.info.attach.photo.png")["temporary"] is True

    def test_an_earlier_attachment_is_named_without_sending_it_again(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "here is one", "op-1", attachment=png(INFOTEXT))
        first = you(plus)
        before = pictures_in(model.requests[-1])
        send(plus, "what was @object.info.attach.photo.png made with?", "op-2")
        sent = you(plus)
        assert not sent.image_path and sent.infos == []
        (kept,) = sent.objects
        assert kept["attach"] == "earlier" and kept["macro"] == "object.info.attach.photo.png"
        # Named by where the thread keeps it, so the model is told which picture it is.
        assert kept["record"] == first.image_path
        # The thread's picture is not sent again: no more pictures than the thread had.
        assert pictures_in(model.requests[-1]) <= before
        assert ("[object 1: photo.png, the picture @image.1 the user attached earlier; its "
                "settings are the macro object.info.attach.photo.png, below]") in model.last_user()

    def test_one_attachment_named_twice_is_read_once(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "compare @object.info.attach.photo.png with @object.info.attach.photo.png",
             attachment=png(INFOTEXT))
        (kept,) = you(plus).objects
        assert kept["macro"] == "object.info.attach.photo.png"
        assert model.last_user().count("Its prompt: ") == 1

    def test_the_next_reply_reads_a_line_in_its_place(self, plus, monkeypatch, forge):
        model = Model(monkeypatch)
        send(plus, "read @object.info.attach.photo.png", "op-1", attachment=png(INFOTEXT))
        send(plus, "and now?", "op-2")
        earlier = [item for item in model.requests[-1].messages if item["role"] == "user"][-2]
        text = earlier["content"] if isinstance(earlier["content"], str) else " ".join(
            part.get("text", "") for part in earlier["content"] if part.get("type") == "text")
        assert "[object photo.png: the picture " in text
        assert "Its prompt as typed" not in text
        # Its settings are read once; the picture itself is its number from then on, as
        # every earlier picture of a Conversation+ thread is, whatever the thread's choice
        # (docs/28 §88.5).
        assert "was shown here]" in text
        assert pictures_in(model.requests[-1]) == 0

    @pytest.mark.parametrize("text, attachment, said", [
        ("@object.info.attach.nowhere.png", b"", 'Nothing named "nowhere.png" is attached in this '
                                                 "thread. Type @object.info.attach. to choose one."),
        ("@object.info.attach.", b"", "Name the attachment after @object.info.attach."),
        ("@object.info.attach.photo.png", png(), '"photo.png" holds no settings it was made with, '
                                                 "so @object.info.attach cannot read any.")])
    def test_what_cannot_go_is_said_and_nothing_is_kept(self, plus, monkeypatch, forge, text,
                                                        attachment, said):
        Model(monkeypatch)
        outcome = submitted(plus, text, attachment)
        assert outcome["ok"] is False and said in outcome["error"]["message"]
        assert [m.text for m in current(plus).messages] == ["hello", "hello to you"]

    def test_wangps_settings_are_read_by_mini_paint_from_what_was_kept(self, plus, monkeypatch):
        mini = MiniPaint(monkeypatch)
        Model(monkeypatch)
        send(plus, "@object.info.attach.photo.png again please",
             attachment=png(WANGP, "comment", itxt=True))
        (kept,) = you(plus).objects
        assert kept["macro"] == "object.info.attach.photo.png"
        (asked,) = mini.asked
        assert asked.endswith(".png") and attached.STORE_DIRNAME in asked
        from PIL import Image

        with Image.open(asked) as picture:
            assert picture.text["comment"] == WANGP

    def test_elsewhere_a_message_goes_as_it_was_typed(self, thread, monkeypatch):
        model = Model(monkeypatch)
        send(thread, "@object.info.attach.photo.png", attachment=png(INFOTEXT))
        assert model.last_user() == "@object.info.attach.photo.png"
        assert you(thread).objects == []
        # Its settings are kept with it all the same, for a thread made Conversation+ later.
        assert [one["settings"] for one in you(thread).infos] == ["forge"]

    def test_the_log_names_no_file(self, plus, monkeypatch, forge, caplog):
        Model(monkeypatch)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "@object.info.attach.photo.png", attachment=png(INFOTEXT))
        text = " ".join(record.getMessage() for record in caplog.records)
        assert "photo.png" not in text and "(attached)" in text


class TestTheRoute:
    def test_the_threads_attachments_are_listed(self, plus, monkeypatch):
        Model(monkeypatch)
        send(plus, "here", attachment=png(FORGE))
        status, answer = api.attached({"character": "Ada", "thread": key_of(plus).thread_id})
        assert status == 200
        (row,) = answer["attached"]
        assert (row["name"], row["kind"], row["info"]) == ("photo.png", "image", "forge")
        assert row["url"]

    def test_a_thread_that_is_not_there_lists_nothing(self, store):
        status, answer = api.attached({"character": "Ada", "thread": "nowhere"})
        assert status != 200 or answer["attached"] == []

    def test_a_message_keeps_its_infos_through_a_save(self):
        kept = message("user", "x", "r.png", "p.png",
                       infos=[{"record": "r.png", "name": "p.png", "kind": "image", "settings": "forge",
                               "file": "0" * 32 + ".txt"}])
        again = Message.from_dict(kept.to_dict())
        assert again.infos == kept.infos
        bad = Message.from_dict(dict(kept.to_dict(), infos=[{"record": "r.png", "settings": "x"},
                                                           {"record": "", "settings": "forge"}]))
        assert bad.infos == []
