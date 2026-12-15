"""A conversation's pictures: on disk, findable, and shown where they belong.

A chat used to carry its attachments inside itself, base64-encoded, in the same
JSON file as the words. What that cost was reported from use rather than
guessed at: the transcript is streamed to the browser on every token, so a
picture inside a message is re-sent on every token -- which is why the
transcript only ever showed *the name* of the picture, and why reopening a chat
a week later showed a line of italic text where a photograph had been.

So the bytes go into a folder somebody can open, and the conversation keeps a
path. These tests are mostly about the properties that makes possible: the same
picture stored twice is one file, a record cannot point outside the folder, and
a chat written before the folder existed is moved into it the first time it is
opened rather than by a script somebody has to know to run.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

import mc_llm_attachments as attachments
import mc_llm_chat_panel
import mc_llm_paths


@pytest.fixture(autouse=True)
def root(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    return tmp_path


def picture(colour=(200, 30, 30), size=(24, 18)):
    from PIL import Image

    return Image.new("RGB", size, colour)


def inline(colour=(10, 90, 200)) -> str:
    from prompt_master.imaging.preprocess import encode

    return encode(picture(colour))


class TestWhereTheyGo:
    def test_a_picture_lands_in_the_character_s_own_folder(self, root):
        record = attachments.store(picture(), "Ada")

        found = attachments.locate(record)
        assert found is not None and found.is_file()
        assert found.parent == root / attachments.DIRNAME / "Ada"

    def test_the_record_is_relative_so_the_install_can_move(self, root):
        """The same rule the state file follows for a model: an installation
        copied to another drive keeps its conversations whole."""
        record = attachments.store(picture(), "Ada")

        assert record == f"Ada/{record.split('/')[-1]}"
        assert not record.startswith("/") and ":" not in record

    def test_the_same_picture_twice_is_one_file(self, root):
        """The name is the hash of the bytes. A branch shares its parent's
        pictures rather than copying them, and an edit that re-attaches the
        same photograph writes nothing."""
        first = attachments.store(picture(), "Ada")
        second = attachments.store(picture(), "Ada")

        assert first == second
        assert len(list((root / attachments.DIRNAME / "Ada").glob("*.jpg"))) == 1

    def test_two_different_pictures_are_two_files(self, root):
        first = attachments.store(picture((200, 30, 30)), "Ada")
        second = attachments.store(picture((30, 200, 30)), "Ada")

        assert first != second

    def test_a_character_whose_name_is_not_a_filename_still_gets_a_folder(self, root):
        record = attachments.store(picture(), "Ada / Lovelace?")

        assert attachments.locate(record) is not None

    def test_nothing_is_left_half_written(self, root):
        """Written beside and renamed. A file named after what its contents
        hash to must never be able to hold something else."""
        attachments.store(picture(), "Ada")

        assert list((root / attachments.DIRNAME / "Ada").glob("*.part")) == []


class TestFindingThemAgain:
    def test_a_record_whose_file_has_gone_finds_nothing(self, root):
        record = attachments.store(picture(), "Ada")
        attachments.locate(record).unlink()

        assert attachments.locate(record) is None

    def test_a_record_cannot_point_outside_the_folder(self, root):
        """A record comes out of a JSON file, and a JSON file is a thing
        somebody can edit."""
        secret = root / "setup-state.json"
        secret.write_text("{}", encoding="utf-8")

        assert attachments.locate("../setup-state.json") is None

    def test_nothing_recorded_finds_nothing(self):
        assert attachments.locate("") is None

    def test_a_stored_picture_reads_back_as_the_url_inference_carries(self, root):
        record = attachments.store(picture(), "Ada")

        assert attachments.data_url(record).startswith("data:image/jpeg;base64,")

    def test_a_picture_that_has_gone_reads_back_as_nothing(self, root):
        record = attachments.store(picture(), "Ada")
        attachments.locate(record).unlink()

        assert attachments.data_url(record) == ""


class TestShowingThem:
    def test_the_markup_points_at_the_file_rather_than_carrying_it(self, root):
        """The whole reason there is a folder. The transcript is re-sent on
        every token of a reply, so what is in it has to be a path."""
        record = attachments.store(picture(), "Ada")

        shown = attachments.markup(record, "frame.png")

        assert shown.startswith("<img src=\"file=")
        assert "base64" not in shown
        assert 'alt="frame.png"' in shown

    def test_a_name_with_markup_in_it_is_escaped(self, root):
        record = attachments.store(picture(), "Ada")

        shown = attachments.markup(record, '"><script>alert(1)</script>')

        assert "<script>" not in shown

    def test_a_picture_that_has_gone_says_so_rather_than_vanishing(self, root):
        """A message that was sent with a picture is not the same message
        without one, and the reply underneath is about something the reader can
        no longer see."""
        record = attachments.store(picture(), "Ada")
        attachments.locate(record).unlink()

        assert attachments.markup(record) == attachments.MISSING


class TestMovingAnOldChatIn:
    def thread(self, root, count=1):
        from prompt_master.chat.history import ASSISTANT, ChatStore, USER

        chats = ChatStore(root / "chats")
        conversation = chats.new("Ada")
        for index in range(count):
            conversation.append(USER, f"look {index}", inline((10 * index, 90, 200)),
                                f"frame{index}.png")
            conversation.append(ASSISTANT, f"I see {index}")
        chats.save(conversation)
        return chats, conversation

    def test_an_inline_picture_becomes_a_file(self, root):
        chats, conversation = self.thread(root)

        assert attachments.adopt(conversation, "Ada") is True
        assert attachments.locate(conversation.messages[0].image_path) is not None

    def test_the_chat_stops_carrying_it(self, root):
        chats, conversation = self.thread(root)

        attachments.adopt(conversation, "Ada")
        chats.save(conversation)

        written = json.loads(chats.path_for("Ada", conversation.identifier).read_text())
        assert "image" not in written["messages"][0]
        assert written["messages"][0]["image_path"]

    def test_the_bytes_are_the_bytes_that_were_sent(self, root):
        chats, conversation = self.thread(root)
        was = conversation.messages[0].image

        attachments.adopt(conversation, "Ada")

        kept = attachments.locate(conversation.messages[0].image_path).read_bytes()
        assert base64.b64encode(kept).decode() == was.split(",", 1)[1]

    def test_a_chat_with_nothing_to_move_is_not_touched(self, root):
        from prompt_master.chat.history import ChatStore, USER

        chats = ChatStore(root / "chats")
        conversation = chats.new("Ada")
        conversation.append(USER, "just words")

        assert attachments.adopt(conversation, "Ada") is False

    def test_a_picture_that_cannot_be_decoded_stays_where_it_is(self, root):
        """Losing an attachment to a tidying-up would be far worse than a chat
        that goes on carrying one."""
        from prompt_master.chat.history import ChatStore, USER

        chats = ChatStore(root / "chats")
        conversation = chats.new("Ada")
        conversation.append(USER, "look", "data:image/jpeg;base64,not base64 at all", "x.png")

        assert attachments.adopt(conversation, "Ada") is False
        assert conversation.messages[0].image

    def test_opening_a_thread_moves_it_without_being_asked(self, root):
        """The migration runs where a chat is read, not in a script somebody
        has to know about."""
        chats, conversation = self.thread(root, count=2)

        opened = mc_llm_chat_panel._load("Ada", conversation.identifier)

        assert all(message.image_path or not message.attached
                   for message in opened.messages)
        assert not any(message.image for message in opened.messages)

    def test_and_the_move_is_written_down(self, root):
        chats, conversation = self.thread(root)

        mc_llm_chat_panel._load("Ada", conversation.identifier)
        reopened = chats.load("Ada", conversation.identifier)

        assert reopened.messages[0].image_path
        assert not reopened.messages[0].image


class TestTheMessageKeepsOneOrTheOther:
    def test_a_stored_picture_is_written_as_a_path(self):
        from prompt_master.chat.history import Message

        written = Message(role="user", image_path="Ada/abc.jpg").to_dict()

        assert written["image_path"] == "Ada/abc.jpg"
        assert "image" not in written

    def test_a_message_that_never_moved_keeps_its_inline_copy(self):
        from prompt_master.chat.history import Message

        written = Message(role="user", image="data:image/jpeg;base64,AA").to_dict()

        assert written["image"] == "data:image/jpeg;base64,AA"
        assert "image_path" not in written

    def test_a_message_with_no_picture_writes_neither(self):
        from prompt_master.chat.history import Message

        written = Message(role="user").to_dict()

        assert "image" not in written and "image_path" not in written

    def test_attached_answers_for_both(self):
        from prompt_master.chat.history import Message

        assert Message(role="user", image_path="Ada/a.jpg").attached
        assert Message(role="user", image="data:image/jpeg;base64,AA").attached
        assert not Message(role="user").attached

    def test_a_chat_written_before_any_of_this_still_reads(self):
        from prompt_master.chat.history import Message

        found = Message.from_dict({"role": "user", "versions": ["look"],
                                   "image": "data:image/jpeg;base64,AA",
                                   "image_name": "frame.png"})

        assert found.image == "data:image/jpeg;base64,AA"
        assert found.image_path == ""


class TestTheRequestReadsThemBack:
    def test_the_picture_is_loaded_for_the_message_being_sent(self, root):
        from prompt_master.chat.history import Message

        record = attachments.store(picture(), "Ada")
        messages = [Message(role="user", versions=["look"], image_path=record)]

        mc_llm_chat_panel._with_pictures(messages)

        assert messages[0].image.startswith("data:image/jpeg;base64,")

    def test_only_as_many_as_a_request_can_carry_are_read(self, root):
        """The builder keeps at most MAX_IMAGES of the stills that survive
        trimming. Decoding forty photographs to send four would be forty reads
        a message."""
        from prompt_master.chat.history import Message
        from prompt_master.chat.prompt import MAX_IMAGES

        messages = [Message(role="user", versions=[f"look {index}"],
                            image_path=attachments.store(picture((index, 90, 200)), "Ada"))
                    for index in range(MAX_IMAGES + 3)]

        mc_llm_chat_panel._with_pictures(messages)

        assert sum(bool(message.image) for message in messages) == MAX_IMAGES
        # The newest, because those are the ones a request keeps.
        assert all(message.image for message in messages[-MAX_IMAGES:])

    def test_every_picture_is_read_when_the_setting_asks(self, root):
        from prompt_master.chat.history import Message

        messages = [Message(role="user", versions=[f"look {index}"],
                            image_path=attachments.store(picture((index, 90, 200)), "Ada"))
                    for index in range(4)]

        mc_llm_chat_panel._with_pictures(messages, every_picture=True)

        assert all(message.image for message in messages)

    def test_what_was_read_is_never_written_back(self, root):
        """The conversation on disk holds paths. A chat that saved the decoded
        copy beside the path would be exactly as large as it was before any of
        this."""
        from prompt_master.chat.history import Message

        record = attachments.store(picture(), "Ada")
        message = Message(role="user", versions=["look"], image_path=record)

        mc_llm_chat_panel._with_pictures([message])

        assert "image" not in message.to_dict()


def _decoded(url: str):
    import io

    from PIL import Image

    _, _, encoded = url.partition(",")
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def _jpeg(size, colour=(40, 120, 60)) -> bytes:
    import io

    buffer = io.BytesIO()
    picture(colour, size).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


class TestNothingLargerThanTheCapReachesTheModel:
    """Every picture the model is shown fits inside 640 by 640, its shape
    kept, and nothing is ever enlarged. The picker's path has sized pictures
    since the folder existed; these are the paths that did not: bytes stored
    as bytes, an old chat's inline picture moved onto disk, a picture that was
    on disk before the cap or was put there by hand, and an inline picture the
    move could not take.

    At Setup's Standard detail, which was the only one until 2026-12-15; High's
    megapixel is held in tests/test_llm_picture_detail.py."""

    @pytest.fixture(autouse=True)
    def standard(self, monkeypatch):
        import mc_llm_vision

        monkeypatch.setattr(mc_llm_vision, "picture_detail", lambda: mc_llm_vision.DETAIL_STANDARD)

    def test_the_cap_is_the_preprocessors(self):
        from prompt_master.imaging.preprocess import MAX_SIDE

        assert attachments.VISION_MAX_SIDE == MAX_SIDE == 640, (
            "a pose or an outfit, never a face: a third off the picture's tokens")

    def test_a_decoded_picture_is_sized_as_it_is_stored(self, root):
        from PIL import Image

        record = attachments.store(picture(size=(2000, 1000)), "Ada")

        with Image.open(attachments.locate(record)) as kept:
            assert kept.size == (640, 320)

    def test_bytes_stored_as_bytes_are_sized_too(self, root):
        from PIL import Image

        record = attachments.store(_jpeg((1000, 2000)), "Ada")

        with Image.open(attachments.locate(record)) as kept:
            assert kept.size == (320, 640)

    def test_a_small_picture_is_never_enlarged_and_its_bytes_are_its_own(self, root):
        raw = _jpeg((500, 300))

        record = attachments.store(raw, "Ada")

        assert attachments.locate(record).read_bytes() == raw
        assert _decoded(attachments.data_url(record)).size == (500, 300)

    def test_a_picture_already_on_disk_is_sized_on_the_way_to_the_model(self, root):
        """Kept before the cap existed, or put in the folder by hand: the file
        is left as it is, and what the model is shown is not."""
        raw = _jpeg((1600, 800))
        import hashlib

        destination = attachments.folder("Ada") / (hashlib.sha256(raw).hexdigest()[:32] + ".jpg")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        record = "Ada/" + destination.name

        shown = _decoded(attachments.data_url(record))

        assert shown.size == (640, 320)
        assert destination.read_bytes() == raw, "the file on disk is not rewritten"

    def test_the_sized_copy_is_remembered_for_the_next_turn(self, root, monkeypatch):
        raw = _jpeg((1600, 800))
        record = attachments.store(picture(size=(24, 18)), "Ada")
        # What it is sent from: the picture as it was attached (shown_file).
        attachments.shown_file(record).write_bytes(raw)
        import mc_llm_vision

        calls = []
        real = mc_llm_vision.for_model

        def counted(data, detail=None):
            calls.append(len(data))
            return real(data, detail)

        monkeypatch.setattr(mc_llm_vision, "for_model", counted)
        first = attachments.data_url(record)
        second = attachments.data_url(record)

        assert first == second and len(calls) == 1

    def test_an_old_chats_picture_is_sized_as_it_moves_onto_disk(self, root):
        from PIL import Image
        from prompt_master.chat.history import ChatStore

        chats = ChatStore(root / "chats")
        conversation = chats.new("Ada")
        conversation.append("user", "look")
        conversation.messages[-1].image = ("data:image/jpeg;base64,"
                                           + base64.b64encode(_jpeg((2000, 1000))).decode("ascii"))

        assert attachments.adopt(conversation, "Ada")

        with Image.open(attachments.locate(conversation.messages[-1].image_path)) as kept:
            assert kept.size == (640, 320)

    def test_an_inline_picture_the_move_could_not_take_is_sized_for_the_request(self, root):
        from prompt_master.chat.history import Message

        message = Message(role="user", versions=["look"],
                          image="data:image/jpeg;base64,"
                                + base64.b64encode(_jpeg((1000, 2000))).decode("ascii"))

        mc_llm_chat_panel._with_pictures([message])

        assert _decoded(message.image).size == (320, 640)

    def test_something_that_is_not_a_picture_passes_through_the_guard(self):
        from prompt_master.imaging.preprocess import fit_bytes, fit_data_url

        assert fit_bytes(b"not a picture") == b"not a picture"
        assert fit_data_url("data:text/plain,hello") == "data:text/plain,hello"


class TestTheFacesBesideTheMessages:
    """Two speakers, one grey column. A long thread of identical blocks has
    nothing to scan for, and "which of these did I write" should not be a
    question the reader answers by reading."""

    def test_a_drawn_face_is_produced_for_a_name(self, root):
        found = attachments.default_avatar("Ada")

        assert found is not None and found.is_file()
        assert found.parent == root / attachments.AVATARS_DIRNAME

    def test_the_same_name_is_the_same_face_and_written_once(self, root):
        first = attachments.default_avatar("Ada")
        written = first.stat().st_mtime_ns
        second = attachments.default_avatar("Ada")

        assert first == second
        assert second.stat().st_mtime_ns == written

    def test_two_names_get_two_faces(self, root):
        assert attachments.default_avatar("Ada") != attachments.default_avatar("Chatbot")

    def test_the_two_sides_cannot_come_out_the_same_colour(self, root):
        """Name-derived hues are well spread and still land next to each other
        often enough to matter when there are only two on screen: "Ada" and
        "Chatbot" are three degrees apart, which on a dark theme is the same red
        twice. So the other side is turned half a circle by construction."""
        for name in ("Ada", "Chatbot", "You", ""):
            mine = attachments._tint(name, attachments.OPPOSITE)
            theirs = attachments._tint(name)
            assert _apart(mine, theirs) > 0x30

    def test_a_name_with_no_letters_in_it_still_gets_a_face(self, root):
        assert attachments.default_avatar("!!!") is not None
        assert attachments.default_avatar("") is not None

    def test_a_face_is_handed_over_in_the_shape_gradio_takes(self, root):
        """``avatar_images`` goes through ``serve_static_file``, which passes a
        dict straight through and *copies* a bare path into Gradio's cache. The
        dict is one code path for the build and for a later change, and nothing
        is copied out of the folder the user can edit."""
        found = attachments.file_data(attachments.default_avatar("Ada"))

        assert found["url"].startswith("/file=")
        assert found["path"].endswith(".png")
        assert found["meta"] == {"_type": "gradio.FileData"}

    def test_the_face_still_names_the_file_once_gradio_puts_its_root_in_front(self, root):
        """Gradio joins the page's root and a file URL with nothing between
        (``processing_utils.add_root_url``), and the root has no slash at its
        end. Without a slash of its own the face was ``http://host:7860file=...``,
        a picture that never loaded, and the browser drew Gradio's alternative
        text in its place -- "bot avatar", cut to the circle as "bc"."""
        from urllib.parse import unquote, urlsplit

        found = attachments.file_data(attachments.default_avatar("Ada"))
        for page_root in ("http://127.0.0.1:7860", "https://forge.example:7861/sub"):
            joined = urlsplit(page_root + found["url"])
            assert joined.netloc == urlsplit(page_root).netloc
            assert joined.path.startswith(urlsplit(page_root).path + "/file=")
            assert unquote(joined.path).endswith(Path(found["path"]).as_posix())

    def test_the_letter_is_whole_and_centred_inside_the_disc(self, root):
        """The letter is cut to its own ink and centred, so none of it can fall
        outside the circle the page clips the face to."""
        from PIL import Image

        for name in ("Ada", "Bob", "gwen", "Quill", "Wolf", "Mia"):
            face = Image.open(attachments.default_avatar(name)).convert("RGBA")
            size = face.width
            ink = [(x, y) for y in range(size) for x in range(size)
                   if min(face.getpixel((x, y))[:3]) > 200]
            assert ink, name
            left, right = min(x for x, _ in ink), max(x for x, _ in ink)
            top, bottom = min(y for _, y in ink), max(y for _, y in ink)
            middle = (size - 1) / 2
            assert abs((left + right) / 2 - middle) <= 3, name
            assert abs((top + bottom) / 2 - middle) <= 3, name
            # Every corner of the letter's box is well inside the circle.
            for x, y in ((left, top), (right, top), (left, bottom), (right, bottom)):
                assert ((x - middle) ** 2 + (y - middle) ** 2) ** 0.5 < middle - 4, name
            # And it is a letter's size, not a speck: about half the disc.
            assert size * 0.3 <= max(right - left, bottom - top) <= size * 0.5, name

    def test_a_face_drawn_by_an_earlier_build_is_drawn_again(self, root):
        """A face is drawn once and kept, so the better drawing needs a name of
        its own: the earlier build's small bitmap scaled up stays on disk, and
        is not what the transcript shows."""
        initial = attachments._initial("Ada")
        earlier = (root / attachments.AVATARS_DIRNAME
                   / f"{initial.lower()}-{attachments._tint('Ada'):06x}.png")
        earlier.parent.mkdir(parents=True, exist_ok=True)
        earlier.write_bytes(b"an earlier drawing")

        found = attachments.default_avatar("Ada")

        assert found != earlier and found.is_file()
        assert found.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    def test_the_letter_is_drawn_at_its_size_where_pillow_can(self, root, monkeypatch):
        """A small bitmap scaled up six times is a soft letter; Pillow 10.1 and
        later size their own font, and the letter is drawn at its size."""
        from PIL import ImageFont

        asked = []
        plain = ImageFont.load_default

        def spy(*args, **kwargs):
            asked.append(kwargs.get("size", args[0] if args else None))
            return plain(*args, **kwargs)

        monkeypatch.setattr(ImageFont, "load_default", spy)
        attachments._glyph("B", 58)

        assert asked and asked[0] is not None and asked[0] >= 58

    def test_a_pillow_that_cannot_size_its_font_still_draws_the_letter(self, root, monkeypatch):
        """Pillow before 10.1 has one bitmap font and no ``size``: the letter is
        drawn small and scaled, softer but whole."""
        from PIL import ImageFont

        plain = ImageFont.load_default

        def unsized(*args, **kwargs):
            if args or kwargs:
                raise TypeError("load_default() takes 0 positional arguments")
            return plain()

        monkeypatch.setattr(ImageFont, "load_default", unsized)
        glyph = attachments._glyph("B", 58)

        assert glyph is not None
        assert max(glyph.size) == 58

    def test_nothing_is_handed_over_for_a_file_that_is_not_there(self, root):
        assert attachments.file_data(None) is None
        assert attachments.file_data(root / "never-written.png") is None


def _apart(first: int, second: int) -> int:
    """How far two packed RGB colours are, as the largest channel difference."""
    return max(abs(((first >> shift) & 0xFF) - ((second >> shift) & 0xFF))
               for shift in (16, 8, 0))
