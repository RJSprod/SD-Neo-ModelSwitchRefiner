"""``@object``: a file of the user's objects folder, named in a Conversation+ message.

2026-12-11, the user's words, over that day's messages: "let's create a new @object ...
to a folder directory on my computer ... I'm actually referencing something. So its
placement within my prompt matters"; "We need the real name and extension for
objects"; "just text, picture, and videos"; "objects should always require the extra
time when i put them in my prompt. Following messages should not waste round with my
previous prompts objects"; "the model should not search!"; "it should fail gracefully
with messaging"; and "If a macro from an object tries to recall a LoRa or a model
checkpoint that doesn't exist, I should get an error."
"""

from __future__ import annotations

import hashlib
import io
import logging
import sys
import types

import pytest

import mc_llm_paths
import mc_llm_video
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_objects as objects
import mc_raw_prompt
from mc_llm_conversation_store import Key
from modules import shared
from prompt_master.chat.history import Message


def png(colour=(200, 30, 30), size=(64, 48), info=None) -> bytes:
    from PIL import Image, PngImagePlugin

    buffer = io.BytesIO()
    meta = None
    if info:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("parameters", info)
    Image.new("RGB", size, colour).save(buffer, format="PNG", pnginfo=meta)
    return buffer.getvalue()


MANUAL = "Step one: open the box.\nStep two: smile.\n"


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    found = tmp_path / "my objects"
    (found / "cars").mkdir(parents=True)
    (found / "manual.txt").write_text(MANUAL, encoding="utf-8")
    (found / "My Notes v2.txt").write_text("notes", encoding="utf-8")
    (found / "notes.md").write_text("short", encoding="utf-8")
    (found / "notes.md.txt").write_text("longer", encoding="utf-8")
    (found / "info.txt").write_text("a file named info", encoding="utf-8")
    (found / "cars" / "cary.png").write_bytes(png())
    (found / "data.bin").write_bytes(b"\x00\x01")
    (found / "broken.png").write_bytes(b"not a png")
    (found / "binary.txt").write_bytes(b"abc\x00def")
    (found / ".hidden.txt").write_text("hidden", encoding="utf-8")
    (found / "clip.mp4").write_bytes(b"a video, as far as the stand-in is concerned")
    (tmp_path / "secret.txt").write_text("outside the folder", encoding="utf-8")
    monkeypatch.setattr(shared.opts, objects.OPT_FOLDER, str(found), raising=False)
    monkeypatch.setattr(objects, "_listing", {"root": None, "at": 0.0, "names": []})
    return found


@pytest.fixture(autouse=True)
def no_lanes(monkeypatch, folder):
    """No job runs by itself here: a lane outliving its test would write its jobs into
    the host's data directory once the data root is put back. Forgotten before the
    data root is (this fixture asks for ``monkeypatch``, so it ends first)."""
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    jobs.reset()
    yield
    jobs.reset()


@pytest.fixture
def key():
    return Key(character="Ada", thread_id="t1")


@pytest.fixture
def plus(key):
    mc_plus.set_state(key, on=True)
    return key


def refused(text, **given):
    with pytest.raises(objects.ObjectRefused) as caught:
        objects.plan(Key(character="Ada", thread_id="t1"), text, **given)
    return str(caught.value)


class Clip:
    """A cut clip, as far as a message's objects read one."""

    def __init__(self, start, end):
        self.start, self.end, self.tokens = start, end, 777

    def meta(self):
        return {"kind": "video", "seconds": self.end - self.start, "tokens": self.tokens}


class Video:
    """mc_llm_video for a video object: probed, adopted and cut, with no PyAV."""

    def __init__(self, monkeypatch, seconds=42.0):
        self.cuts, self.discarded, self.forgotten = [], [], []
        monkeypatch.setattr(mc_llm_video, "probe", lambda path: {
            "seconds": seconds, "width": 640, "height": 360, "fps": 24.0})
        monkeypatch.setattr(mc_llm_video, "way", lambda configuration=None: mc_llm_video.VIDEO)
        monkeypatch.setattr(mc_llm_video, "adopt_file",
                            lambda path, scope="": types.SimpleNamespace(token="tok", path=path,
                                                                         scope=scope))
        monkeypatch.setattr(mc_llm_video, "cut", self.cut)
        monkeypatch.setattr(mc_llm_video, "discard_source", self.discarded.append)
        monkeypatch.setattr(mc_llm_video, "forget_clip", self.forgotten.append)

    def cut(self, source, start, end, factor=mc_llm_video.FACTOR, cancel=None, on_progress=None):
        self.cuts.append((source.scope, start, end))
        return Clip(start, end)


# --------------------------------------------------------------------------- #
# What a message names
# --------------------------------------------------------------------------- #


def names(text):
    return [(ref.name, ref.info, ref.status, ref.written) for ref in objects.references(text)]


class TestWhatAMessageNames:
    def test_a_full_file_name_in_a_folder_or_not(self):
        assert names("read @object.manual.txt and look at @object.cars/cary.png") == [
            ("manual.txt", False, objects.OK, "@object.manual.txt"),
            ("cars/cary.png", False, objects.OK, "@object.cars/cary.png")]

    def test_case_does_not_matter_and_the_name_is_the_files(self):
        assert names("@object.MANUAL.TXT")[0][:3] == ("manual.txt", False, objects.OK)

    def test_a_name_with_spaces_and_dots_is_the_longest_file_that_fits(self):
        assert names("see @object.My Notes v2.txt, then")[0][0] == "My Notes v2.txt"
        assert names("@object.notes.md.txt")[0][0] == "notes.md.txt"
        assert names("@object.notes.md, please")[0][0] == "notes.md"

    def test_a_name_written_as_code_or_in_bold_is_the_files(self):
        assert names("read `@object.manual.txt` now")[0] == (
            "manual.txt", False, objects.OK, "@object.manual.txt")
        assert names("**@object.cars/cary.png**")[0][:3] == ("cars/cary.png", False, objects.OK)
        assert names("`@object.nope.txt`")[0][:3] == ("nope.txt", False, objects.UNKNOWN)

    def test_a_sentences_full_stop_is_no_part_of_a_name(self):
        ((name, _info, status, written),) = names("Read @object.manual.txt.")
        assert (name, status, written) == ("manual.txt", objects.OK, "@object.manual.txt")

    def test_info_names_a_picture_and_its_settings(self):
        assert names("@object.info.cars/cary.png")[0][:3] == ("cars/cary.png", True, objects.OK)

    def test_a_file_named_info_is_a_file(self):
        assert names("@object.info.txt")[0][:3] == ("info.txt", False, objects.OK)
        assert names("@object.info.info.txt")[0][:3] == ("info.txt", True, objects.OK)

    @pytest.mark.parametrize("text", ["@object", "an @object here", "@object.", "@object.info",
                                      "@object.info.", "(@object)"])
    def test_a_reference_not_finished_names_nothing(self, text):
        ((name, _info, status, _written),) = names(text)
        assert (name, status) == ("", objects.UNFINISHED)

    def test_a_name_the_folder_does_not_hold(self):
        assert names("@object.nothing.txt now")[0][:3] == ("nothing.txt", False, objects.UNKNOWN)

    def test_a_name_ends_where_a_file_name_can_end(self):
        # "manual.txt" is a file, "manual.txtx" is not: a name is never cut short to fit.
        assert names("@object.manual.txtx please") == [
            ("manual.txtx", False, objects.UNKNOWN, "@object.manual.txtx")]
        assert names("@object.manual.txt-2")[0][2] == objects.UNKNOWN

    @pytest.mark.parametrize("text", ["mail@object.manual.txt", "@objects.manual.txt",
                                      "@object.wildcard.kangles.txt", "no reference at all"])
    def test_what_is_no_reference(self, text):
        assert names(text) == []

    def test_a_hidden_file_and_one_outside_the_folder_are_not_there(self):
        assert names("@object..hidden.txt")[0][2] == objects.UNKNOWN
        assert names("@object.../secret.txt")[0][2] == objects.UNKNOWN

    def test_the_listing_leaves_out_hidden_files_and_goes_into_folders(self, folder):
        found = objects.listing(fresh=True)
        assert "cars/cary.png" in found and "manual.txt" in found
        assert not any(name.startswith(".") for name in found)

    def test_a_path_is_only_ever_one_the_listing_holds(self, folder):
        assert objects.path_of("manual.txt") == (folder / "manual.txt").resolve()
        assert objects.path_of("../secret.txt") is None
        assert objects.path_of("cars") is None


class TestTheSettings:
    def test_the_section_and_its_defaults(self):
        options = objects.settings(shared)
        assert list(options) == [objects.OPT_FOLDER, objects.OPT_TEXT, objects.OPT_PICTURES,
                                 objects.OPT_VIDEOS, objects.OPT_SHARE]
        assert options[objects.OPT_SHARE].default == 25
        assert all(options[name].default is True
                   for name in (objects.OPT_TEXT, objects.OPT_PICTURES, objects.OPT_VIDEOS))
        assert objects.SECTION == ("model_chain_objects", "Model Chain: Objects")

    def test_the_share_is_held_to_its_range(self, monkeypatch):
        monkeypatch.setattr(shared.opts, objects.OPT_SHARE, 500, raising=False)
        assert objects.share() == objects.SHARE_MAX
        monkeypatch.setattr(shared.opts, objects.OPT_SHARE, "nonsense", raising=False)
        assert objects.share() == objects.DEFAULT_SHARE

    def test_an_empty_folder_setting_is_the_extensions_own(self, monkeypatch):
        monkeypatch.setattr(shared.opts, objects.OPT_FOLDER, "", raising=False)
        assert objects.folder() == objects.DEFAULT_FOLDER

    def test_a_relative_folder_is_inside_the_extensions_own(self, monkeypatch):
        monkeypatch.setattr(shared.opts, objects.OPT_FOLDER, "mine/objects", raising=False)
        assert objects.folder() == objects.EXTENSION_DIR / "mine" / "objects"
        monkeypatch.setattr(shared.opts, objects.OPT_FOLDER, '"/somewhere/else"', raising=False)
        assert objects.folder().as_posix() == "/somewhere/else"

    def test_a_fresh_listing_sees_a_file_just_added_and_a_cached_one_may_not(self, monkeypatch,
                                                                              folder):
        monkeypatch.setattr(objects, "LISTING_TTL", 3600.0)
        assert "new.txt" not in objects.listing(folder, fresh=True)
        (folder / "new.txt").write_text("new", encoding="utf-8")
        assert "new.txt" not in objects.listing(folder)
        assert "new.txt" in objects.listing(folder, fresh=True)

    def test_only_a_listed_file_inside_the_folder_is_ever_a_path(self, folder, tmp_path):
        assert objects.path_of("manual.txt", folder) == (folder / "manual.txt").resolve()
        assert objects.path_of(".hidden.txt", folder) is None
        assert objects.path_of("../secret.txt", folder) is None
        (folder / "link.txt").symlink_to(tmp_path / "secret.txt")
        assert "link.txt" in objects.listing(folder, fresh=True)
        assert objects.path_of("link.txt", folder) is None

    def test_the_extensions_own_readme_there_is_no_object(self):
        # The repository's one file in its objects folder says what the folder is for;
        # it is read by nobody's message.
        assert (objects.DEFAULT_FOLDER / "README.md").is_file()
        assert "README.md" not in objects.listing(objects.DEFAULT_FOLDER, fresh=True)

    def test_a_readme_of_the_users_own_folder_is_theirs_to_name(self, folder):
        (folder / "README.md").write_text("my own notes", encoding="utf-8")
        assert "README.md" in objects.listing(folder, fresh=True)

    def test_the_section_is_registered(self):
        import model_chain  # noqa: F401  -- imported for its registrations

        assert objects.OPT_SHARE in shared.options_templates

    def test_a_macros_name_is_the_files_in_lower_case(self):
        assert objects.macro_name("Cars/Cary Photo.PNG") == "object.info.cars-cary-photo.png"

    def test_no_pdf(self):
        assert objects.kind_of("a.pdf") == ""
        assert objects.kind_of("a.TXT") == objects.TEXT
        assert objects.kind_of("a.webp") == objects.IMAGE
        assert objects.kind_of("a.MP4") == objects.VIDEO


# --------------------------------------------------------------------------- #
# What is read at Send, and what is refused
# --------------------------------------------------------------------------- #


class TestReadAtSend:
    def test_a_text_object_is_read_whole(self, key):
        planned = objects.plan(key, "follow @object.manual.txt please", context=8192)
        (item,) = planned.items
        assert (item.kind, item.name, item.text) == (objects.TEXT, "manual.txt", MANUAL)
        assert item.digest == hashlib.sha256(MANUAL.encode("utf-8")).hexdigest()
        assert item.tokens > 0

    def test_its_words_are_counted_by_the_running_server(self, key):
        counter = types.SimpleNamespace(text=lambda text: 100)
        (item,) = objects.plan(key, "@object.manual.txt", counter=counter).items
        assert item.tokens == 124

    def test_a_picture_is_read_and_checked(self, key, folder):
        (item,) = objects.plan(key, "@object.cars/cary.png", context=8192).items
        assert item.kind == objects.IMAGE
        assert item.picture == (folder / "cars" / "cary.png").read_bytes()
        assert item.tokens == objects._image_tokens()

    def test_a_video_is_its_first_twenty_seconds(self, key, monkeypatch):
        video = Video(monkeypatch)
        (item,) = objects.plan(key, "@object.clip.mp4", context=100000).items
        assert video.cuts == [("object", 0.0, mc_llm_video.DEFAULT_SECONDS)]
        assert video.discarded == ["tok"]
        assert item.tokens == 777 and item.meta["tokens"] == 777

    def test_a_name_twice_is_read_once(self, key):
        planned = objects.plan(key, "@object.manual.txt and again @object.manual.txt")
        assert [item.name for item in planned.items] == ["manual.txt"]

    def test_a_message_naming_none_is_no_plan(self, key):
        assert objects.plan(key, "just words") is None

    def test_an_unfinished_reference_is_counted_and_read_as_nothing(self, key):
        planned = objects.plan(key, "look at @object.")
        assert planned.items == [] and planned.unfinished == 1

    def test_a_message_says_in_the_log_what_kinds_it_carried_and_never_a_name(self, key, caplog):
        caplog.set_level(logging.INFO, logger="model_chain")
        objects.plan(key, "@object.manual.txt @object.cars/cary.png")
        assert "sent with 2 object(s): text, image" in caplog.text
        assert "manual" not in caplog.text and "cary" not in caplog.text


class Words:
    """llama-server's count of a text's tokens, as a message's objects ask it."""

    def __init__(self, count):
        self.count = count

    def text(self, text):
        return self.count


class TestTheTextItself:
    def test_utf_16_as_notepad_saves_it_utf_8_with_its_mark_and_windows_own(self, plus, folder):
        (folder / "wide.txt").write_bytes("h\u00e9llo w\u00f6rld".encode("utf-16"))
        (folder / "marked.txt").write_bytes(b"\xef\xbb\xbfplain")
        (folder / "old.txt").write_bytes("caf\u00e9".encode("cp1252"))
        items = objects.plan(plus, "@object.wide.txt @object.marked.txt @object.old.txt").items
        assert [item.text for item in items] == ["h\u00e9llo w\u00f6rld", "plain", "caf\u00e9"]

    def test_a_text_file_past_its_size_is_refused(self, monkeypatch):
        monkeypatch.setattr(objects, "MAX_TEXT_BYTES", 10)
        assert refused("@object.manual.txt").startswith('"manual.txt" is 0.0 MB, more than')

    def test_exactly_the_share_goes_and_a_token_more_does_not(self, plus):
        # 76 tokens of words and 24 of its frame: 100, a quarter of 400.
        assert objects.plan(plus, "@object.manual.txt", context=400, counter=Words(76)).items
        assert "more than the 25% of the context window (99 of 399" in refused(
            "@object.manual.txt", context=399, counter=Words(76))

    def test_kept_words_are_read_by_their_digest_alone(self):
        root = objects.store_root()
        root.mkdir(parents=True, exist_ok=True)
        (root.parent / "elsewhere.txt").write_text("not an object's", encoding="utf-8")
        assert objects.kept_text("../elsewhere") is None
        assert objects.kept_text("A" * 64) is None


class TestRefusedAtSend:
    def test_a_name_the_folder_does_not_hold(self):
        assert refused("@object.nothing.txt") == ('There is no object named "nothing.txt" in '
                                                  'the objects folder. Type @object. to choose one.')

    def test_a_folder_that_is_not_there(self, monkeypatch, tmp_path):
        monkeypatch.setattr(shared.opts, objects.OPT_FOLDER, str(tmp_path / "gone"), raising=False)
        assert refused("@object.manual.txt").startswith("The objects folder is not there")

    @pytest.mark.parametrize("option, text, words", [
        (objects.OPT_TEXT, "@object.manual.txt", "Text files"),
        (objects.OPT_PICTURES, "@object.cars/cary.png", "Pictures"),
        (objects.OPT_VIDEOS, "@object.clip.mp4", "Videos")])
    def test_a_kind_switched_off(self, monkeypatch, option, text, words):
        monkeypatch.setattr(shared.opts, option, False, raising=False)
        said = refused(text)
        assert said.startswith(f"{words} are switched off for objects")
        assert said.endswith("Settings -> Model Chain: Objects.")

    def test_a_file_that_is_no_kind(self):
        assert refused("@object.data.bin") == ('"data.bin" is not a text file, a picture or a '
                                               'video, which are what an object can be.')

    def test_info_of_a_text_file(self):
        assert "is a text file" in refused("@object.info.manual.txt")

    def test_a_picture_for_a_model_that_sees_none(self):
        assert refused("@object.cars/cary.png", sees=False).startswith(
            'The model running sees no pictures, so "cars/cary.png" cannot be shown to it.')

    def test_a_text_object_needs_no_eyes(self, key):
        assert objects.plan(key, "@object.manual.txt", sees=False).items

    def test_more_than_the_share_of_the_context_names_each_size(self):
        counter = types.SimpleNamespace(text=lambda text: 3000)
        said = refused("@object.manual.txt and @object.notes.md", context=8192, counter=counter)
        assert said.startswith("These objects come to about 6,048 tokens, more than the 25% of "
                               "the context window (2,048 of 8,192 tokens)")
        assert '"manual.txt" about 3,024' in said and '"notes.md" about 3,024' in said

    def test_the_share_is_the_settings(self, key, monkeypatch):
        counter = types.SimpleNamespace(text=lambda text: 3000)
        monkeypatch.setattr(shared.opts, objects.OPT_SHARE, 50, raising=False)
        assert objects.plan(key, "@object.manual.txt", context=8192, counter=counter).items

    def test_a_picture_that_will_not_open(self):
        assert refused("@object.broken.png") == '"broken.png" is not a picture this machine can open.'

    def test_a_text_file_that_is_not_text(self):
        assert "is not plain text" in refused("@object.binary.txt")

    def test_too_many_objects(self, folder):
        for at in range(objects.MAX_PER_MESSAGE + 1):
            (folder / f"n{at}.txt").write_text("x", encoding="utf-8")
        text = " ".join(f"@object.n{at}.txt" for at in range(objects.MAX_PER_MESSAGE + 1))
        assert refused(text) == f"A message names at most {objects.MAX_PER_MESSAGE} objects."

    def test_a_refused_messages_clips_are_let_go(self, key, monkeypatch):
        video = Video(monkeypatch)
        planned = objects.plan(key, "@object.clip.mp4", context=100000)
        objects.release(planned)
        assert len(video.forgotten) == 1


# --------------------------------------------------------------------------- #
# Read once: what every prompt sends
# --------------------------------------------------------------------------- #


def entry(name, kind=objects.TEXT, text=MANUAL, written=None, **more):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest() if kind == objects.TEXT else ""
    if kind == objects.TEXT:
        objects.keep_text(objects.Item(kind=kind, name=name, written="", text=text, digest=digest))
    found = {"kind": kind, "name": name, "written": written or f"@object.{name}", "info": False,
             "digest": digest, "tokens": 10, "record": "", "macro": "", "about": ""}
    found.update(more)
    return found


def you(text, entries=(), **more):
    return Message(role="user", versions=[text], objects=list(entries), **more)


def reply(text="ok"):
    return Message(role="assistant", versions=[text])


class TestReadOnce:
    def test_the_message_that_names_it_carries_its_words(self, plus):
        history = [you("follow @object.manual.txt now", [entry("manual.txt")])]
        (sent,) = objects.as_sent(plus, history)
        assert sent.text == ("follow [object 1: manual.txt, a text file: its words follow this "
                             "message] now\n\n[object 1: manual.txt, for your reply to this "
                             "message only]\n" + MANUAL.rstrip() + "\n[end of object 1]")
        assert history[0].text == "follow @object.manual.txt now"

    def test_every_later_prompt_has_a_line_and_no_words(self, plus):
        history = [you("follow @object.manual.txt now", [entry("manual.txt")]), reply(),
                   you("and then?")]
        sent = objects.as_sent(plus, history)
        assert sent[0].text == ("follow [object manual.txt: a text file the user showed you "
                                "earlier, read once; to read it again the user names it again] now")
        assert "Step one" not in "".join(message.text for message in sent)
        assert sent[2] is history[2]

    def test_spent_reads_the_last_message_as_an_earlier_one(self, plus):
        history = [you("@object.manual.txt", [entry("manual.txt")]), reply()]
        (sent, _reply) = objects.as_sent(plus, history, spent=True)
        assert "Step one" not in sent.text

    def test_an_earlier_messages_picture_is_left_out(self, plus):
        history = [you("@object.cars/cary.png", [entry("cars/cary.png", kind=objects.IMAGE,
                                                       record="kept.png")],
                       image_path="kept.png", image_name="cary.png"),
                   reply(), you("more")]
        sent = objects.as_sent(plus, history)
        assert sent[0].image_path == ""
        assert history[0].image_path == "kept.png"

    def test_the_message_that_names_it_keeps_its_picture(self, plus):
        history = [you("@object.cars/cary.png", [entry("cars/cary.png", kind=objects.IMAGE,
                                                       record="kept.png")],
                       image_path="kept.png")]
        (sent,) = objects.as_sent(plus, history)
        assert sent.image_path == "kept.png"

    def test_an_unfinished_reference_is_said_to_be_one(self, plus):
        (sent,) = objects.as_sent(plus, [you("look at @object. please")])
        assert sent.text == f"look at {objects.UNFINISHED_WORDS} please"

    def test_words_no_longer_kept_are_said_to_be_gone(self, plus):
        gone = entry("manual.txt")
        (objects.store_root() / f"{gone['digest']}.txt").unlink()
        (sent,) = objects.as_sent(plus, [you("@object.manual.txt", [gone])])
        assert "[object 1: manual.txt: its words are no longer kept]" in sent.text

    def test_a_prompt_read_twice_carries_the_words_once(self, plus):
        history = [you("follow @object.manual.txt now", [entry("manual.txt")])]
        once = objects.as_sent(plus, history)
        twice = objects.as_sent(plus, once)
        assert [message.text for message in twice] == [message.text for message in once]
        assert twice[0].text.count("Step one") == 1

    def test_a_plain_thread_sends_its_messages_as_typed(self, key):
        history = [you("follow @object.manual.txt now", [entry("manual.txt")])]
        assert objects.as_sent(key, history) == history

    def test_the_words_kept_are_the_ones_sent_whatever_the_file_says_now(self, plus, folder):
        kept = entry("manual.txt")
        (folder / "manual.txt").write_text("changed since", encoding="utf-8")
        (sent,) = objects.as_sent(plus, [you("@object.manual.txt", [kept])])
        assert "Step one" in sent.text and "changed since" not in sent.text


class TestWhatTheModelIsTold:
    def test_the_system_prompt_names_it_and_its_message_has_the_whole_note(self, plus):
        # 2026-12-11: "This @object tool should be defined somewhere teh same as the other
        # in the hidden system prompt"; 2026-12-22: the whole of it with the message that
        # uses it, so the cache holds a line.
        note = mc_plus.plus_note(plus)
        assert mc_plus.OBJECTS_LINE in note and objects.NOTE not in note
        assert "@object.info.FILE" in mc_plus.OBJECTS_LINE
        rules = mc_plus.message_rules(plus, Message(role="user", versions=["read @object.manual.txt"]),
                                      False)
        assert objects.NOTE in rules
        plain = mc_plus.message_rules(plus, Message(role="user", versions=["a cat"]), False)
        assert objects.NOTE not in plain
        info = mc_plus.message_rules(plus, Message(role="user", versions=["@image.2.info again"]),
                                     False)
        assert objects.NOTE in info

    def test_it_says_the_model_cannot_search(self):
        assert "You cannot list, search or open objects" in objects.NOTE

    def test_object_is_no_macros_name(self):
        assert "object" in macros.RESERVED and "object" in mc_plus.RESERVED
        with pytest.raises(macros.Refused):
            macros.create(target="txt2img", family="krea2", kind="image", name="object.cat",
                          settings={"tab": "txt2img", "frozen": {"values": [], "descriptors": []}})


class TestObjectWildcards:
    @pytest.fixture(autouse=True)
    def wildcards(self, tmp_path, monkeypatch):
        import mc_wildcards

        found = tmp_path / "wildcards"
        found.mkdir()
        (found / "kangles.txt").write_text("low angle\nhigh angle\n", encoding="utf-8")
        monkeypatch.setattr(mc_wildcards, "FOLDER", found)

    def test_it_is_a_wildcard_by_its_full_file_name(self):
        (ref,) = mc_plus.wildcard_refs("a knight, @object.wildcard.kangles.txt, at dusk")
        assert ref["name"] == "kangles" and ref["place"] == ""
        assert ref["written"] == "@object.wildcard.kangles.txt"

    def test_it_stands_in_order_with_the_others(self):
        found = mc_plus.wildcard_refs("@wildcard.light then @object.wildcard.kangles.txt")
        assert [ref["name"] for ref in found] == ["light", "kangles"]

    def test_a_missing_one_is_refused_as_it_was_written(self, plus):
        said = mc_plus.wildcard_refusal(plus, "@object.wildcard.nowhere.txt")
        assert said == 'The Wildcards folder has no lines for "@object.wildcard.nowhere.txt".'


# --------------------------------------------------------------------------- #
# @object.info: a picture's or a video's own settings as a macro
# --------------------------------------------------------------------------- #

INFOTEXT = ("<lora:Fur:0.7> a __colour__ cat\nNegative prompt: blurry\n"
            "Steps: 12, Sampler: Euler, CFG scale: 1, Seed: 42, Size: 1024x1024, "
            "Model: krea2_dev, Model hash: abc123, Module 1: qwen_te.safetensors, "
            'msr_prompt_positive: "<lora:Fur:0.7> a __colour__ cat"')


class Checkpoints:
    """Forge's checkpoints, modules and LoRAs as the info macro asks them."""

    def __init__(self, monkeypatch, tmp_path, *, checkpoint=True, module=True, loras=("Fur",),
                 family="krea2"):
        from modules import sd_models

        self.module_path = tmp_path / "qwen_te.safetensors"
        self.module_path.write_bytes(b"te")
        info = types.SimpleNamespace(title="krea2_dev.safetensors [abc123]",
                                     filename=str(tmp_path / "krea2_dev.safetensors"),
                                     name="krea2_dev.safetensors")
        monkeypatch.setattr(sd_models, "get_closet_checkpoint_match",
                            lambda name: info if checkpoint else None)
        main_entry = types.SimpleNamespace(
            module_list={"qwen_te.safetensors": str(self.module_path)} if module else {})
        monkeypatch.setitem(sys.modules, "modules_forge", types.SimpleNamespace(main_entry=main_entry))
        monkeypatch.setitem(sys.modules, "modules_forge.main_entry", main_entry)
        import mc_arch

        monkeypatch.setattr(mc_arch, "detect_from_file",
                            lambda path: types.SimpleNamespace(key=family))
        import mc_lora_viewer

        here = set(loras)
        monkeypatch.setattr(mc_lora_viewer, "forge_networks", lambda: {"Fur": object()})
        monkeypatch.setattr(mc_lora_viewer, "resolve",
                            lambda wanted, networks: {name: (object() if name in here else None)
                                                      for name in wanted})


class Generate:
    """mc_plus_forge's half of a picture's settings: Generate's values from its paste."""

    def __init__(self, monkeypatch):
        import mc_plus_forge as forge

        monkeypatch.setattr(forge, "wired", lambda tab: True)
        monkeypatch.setattr(forge, "frozen_from", lambda tab, params: {
            "values": [params.get("Prompt")], "descriptors": [{"key": "prompt"}]})
        # As the real one reads it: the prompt without its LoRA tags, which are its LoRAs.
        monkeypatch.setattr(forge, "read", lambda tab, values, descriptors: {
            "prompt": forge.LORA_TAG.sub("", values[0] or "").strip(),
            "size": {"width": 1024, "height": 1024},
            "loras": [{"name": "Fur", "weight": 0.7}]})
        monkeypatch.setattr(forge, "references_now", lambda family: {})
        monkeypatch.setattr(forge, "options_now", lambda: {})
        monkeypatch.setattr(forge, "sheet_of", lambda *a, **k: [])
        monkeypatch.setattr(forge, "snapshot_literals", lambda frozen, wildcards: {
            "positive": "", "negative": " ".join(wildcards)})


def infotext_of(monkeypatch, text=INFOTEXT):
    """Forge's reading of a picture's text: the stand-in host's parse, with its prompt."""
    from modules import images, infotext_utils, script_callbacks

    def read_info(picture):
        return text, {}

    original = infotext_utils.parse_generation_parameters

    def parse(found):
        params = original(found)
        prompt, _, rest = found.partition("\nNegative prompt: ")
        params["Prompt"], params["Negative prompt"] = prompt, rest.split("\n")[0]
        return params

    monkeypatch.setattr(images, "read_info_from_image", read_info, raising=False)
    monkeypatch.setattr(infotext_utils, "parse_generation_parameters", parse)
    # Forge runs every extension's paste hook; this one's puts the prompt back as it was
    # typed (mc_saved_prompt, mc_raw_prompt.on_paste).
    monkeypatch.setattr(script_callbacks, "infotext_pasted_callback",
                        lambda found, params: mc_raw_prompt.on_paste(params), raising=False)


class TestAPicturesSettings:
    def test_an_sdxl_pictures_txt2img_settings_take_no_picture(self, plus, monkeypatch, tmp_path):
        # SDXL reads no ImageStitch picture (2026-12-14): its macro makes pictures of words.
        Checkpoints(monkeypatch, tmp_path, family="sdxl")
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        (item,) = objects.plan(plus, "@object.info.cars/cary.png", context=100000).items
        assert item.macro["family"] == "sdxl" and item.macro["optional_picture"] is False

    def test_they_are_a_macro_for_this_thread_alone(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        planned = objects.plan(plus, "@object.info.cars/cary.png", context=100000)
        (item,) = planned.items
        record = item.macro
        assert record["name"] == "object.info.cars-cary.png" and record["temporary"] is True
        assert record["target"] == "txt2img" and record["family"] == "krea2"
        assert record["kind"] == macros.IMAGE and record["optional_picture"] is True
        assert record["settings"]["checkpoint"] == "krea2_dev.safetensors [abc123]"
        assert record["settings"]["modules"] == [str(tmp_path / "qwen_te.safetensors")]
        assert record["loras"] == [{"name": "Fur", "weight": 0.7}]
        assert record not in macros.catalog()
        assert objects.temporary(plus, "object.info.cars-cary.png")["id"] == record["id"]
        # The prompt it was made with, which a call with no prompt runs.
        assert record["prompt"] == {"mode": macros.MODEL_WRITES, "text": "", "own": "a cat"}
        assert item.about.splitlines() == [
            "Made on Txt2Img with Krea 2.",
            "Its prompt: a cat",
            "Its wildcards, drawn anew for every picture, are put after the prompt you write: "
            "__colour__",
            'Call it as <macro name="object.info.cars-cary.png">the prompt</macro>. Given a '
            'picture as picture="@image.N", it uses it as a reference.',
            'Called with no prompt, as <macro name="object.info.cars-cary.png"/>, it makes '
            "another from its own prompt."]

    def test_what_the_model_is_told_is_its_prompt_alone(self, plus, monkeypatch, tmp_path):
        # 2026-12-12: "A prompt, text, raw, should be seen ... But that's the only thing that
        # gets seen by default." Its seed, size, checkpoint, VAE/TE, LoRAs, steps, sampler
        # and negative prompt are its macro's, and go with a message that asks about them.
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        (item,) = objects.plan(plus, "@object.info.cars/cary.png", context=100000).items
        for kept in ("42", "1024", "krea2_dev", "abc123", "qwen_te", "Fur", "0.7", "<lora",
                     "blurry", "12", "Euler", "seed", "LoRA"):
            assert kept not in item.about, kept
        # Its runs draw a new seed: a call fixes one, from this picture or another.
        assert macros.seed_of(item.macro) is None

    def test_one_with_no_prompt_of_its_own_says_none_and_no_empty_line(self, plus, monkeypatch,
                                                                        tmp_path):
        # Its prompt was its LoRA tags and its wildcards alone: nothing to make another
        # from but what the call writes.
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT.replace("<lora:Fur:0.7> a __colour__ cat",
                                                  "<lora:Fur:0.7> __colour__"))
        (item,) = objects.plan(plus, "@object.info.cars/cary.png", context=100000).items
        assert "Its prompt" not in item.about and "Called with no prompt" not in item.about
        assert "" not in item.about.splitlines()
        assert "own" not in item.macro["prompt"]

    def test_its_wildcards_go_to_the_negative_literal_to_be_drawn_again(self, plus, monkeypatch,
                                                                          tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        (item,) = objects.plan(plus, "@object.info.cars/cary.png").items
        assert item.macro["literals"]["negative"] == "__colour__"

    def test_named_again_it_keeps_its_id(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        first = objects.plan(plus, "@object.info.cars/cary.png").items[0].macro
        again = objects.plan(plus, "@object.info.cars/cary.png").items[0].macro
        assert again["id"] == first["id"]

    def test_a_missing_checkpoint_is_refused(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        assert refused("@object.info.cars/cary.png") == (
            '"cars/cary.png" was made with the checkpoint "krea2_dev", which this Forge does '
            'not have.')

    def test_a_missing_module_is_refused(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, module=False)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        assert refused("@object.info.cars/cary.png") == (
            '"cars/cary.png" was made with the VAE/TE module "qwen_te.safetensors", which this '
            'Forge does not have.')

    def test_a_missing_lora_is_refused(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, loras=())
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        assert refused("@object.info.cars/cary.png") == (
            '"cars/cary.png" was made with the LoRA "Fur", which this Forge does not have.')

    def test_several_missing_loras_are_named_four_at_most(self):
        assert objects._lora_refusal("cary.png", ["A", "B"]) == (
            '"cary.png" was made with LoRAs this Forge does not have: "A", "B".')
        assert objects._lora_refusal("cary.png", list("ABCDEF")) == (
            '"cary.png" was made with LoRAs this Forge does not have: "A", "B", "C", "D" and 2 '
            'more.')
        assert objects._lora_refusal("cary.png", list("ABCD")).endswith('"D".')
        assert objects._lora_refusal("cary.png", ["A", "B"], now=True) == (
            '"cary.png" was made with LoRAs this Forge does not have now: "A", "B".')

    def test_a_txt2img_picture_with_hires_fix_is_no_edit(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT + ", Denoising strength: 0.4, Hires upscale: 2")
        (item,) = objects.plan(plus, "@object.info.cars/cary.png").items
        assert item.macro["target"] == "txt2img" and item.macro["kind"] == macros.IMAGE

    def test_a_tab_whose_generate_was_not_found_is_said(self, monkeypatch, tmp_path):
        import mc_plus_forge

        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "wired", lambda tab: False)
        assert "was not found when LLM Studio was built" in refused("@object.info.cars/cary.png")

    def test_the_settings_pages_values_are_the_pictures_own(self, plus, monkeypatch, tmp_path):
        import mc_plus_forge

        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        monkeypatch.setattr(mc_plus_forge, "options_now", lambda: {
            "Clip skip": {"value": 1, "default": 1},
            "Some switch": {"value": True, "default": True},
            "Other switch": {"value": False, "default": False},
            "Some ratio": {"value": 0.5, "default": 0.5},
            "Some word": {"value": "a", "default": "a"},
            "Not in it": {"value": 7, "default": 7}})
        infotext_of(monkeypatch, INFOTEXT + ", Clip skip: 2, Some switch: False, "
                                            "Other switch: True, Some ratio: 0.25, Some word: b")
        (item,) = objects.plan(plus, "@object.info.cars/cary.png").items
        assert item.macro["settings"]["options"] == {
            "Clip skip": 2, "Some switch": False, "Other switch": True, "Some ratio": 0.25,
            "Some word": "b", "Not in it": 7}

    def test_a_checkpoint_known_by_its_hash_alone(self, plus, monkeypatch, tmp_path):
        from modules import sd_models

        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT.replace("Model: krea2_dev", "Model: renamed_since"))
        info = types.SimpleNamespace(title="krea2_dev.safetensors [abc123]",
                                     filename=str(tmp_path / "krea2_dev.safetensors"))
        monkeypatch.setattr(sd_models, "get_closet_checkpoint_match",
                            lambda name: info if name == "abc123" else None)
        (item,) = objects.plan(plus, "@object.info.cars/cary.png").items
        assert item.macro["settings"]["checkpoint"] == "krea2_dev.safetensors [abc123]"

    def test_a_picture_that_names_no_checkpoint_is_refused(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT.replace("Model: krea2_dev, Model hash: abc123, ", ""))
        assert refused("@object.info.cars/cary.png") == (
            '"cars/cary.png" does not say which checkpoint made it, so its settings cannot be '
            'run.')

    def test_another_architecture_is_refused(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, family="flux")
        Generate(monkeypatch)
        infotext_of(monkeypatch)
        assert "was made with none of them" in refused("@object.info.cars/cary.png")

    def test_a_picture_with_no_settings_is_refused(self, monkeypatch):
        infotext_of(monkeypatch, text="")
        monkeypatch.setattr(__import__("mc_wangp"), "macros_module", lambda: None)
        assert refused("@object.info.cars/cary.png") == (
            '"cars/cary.png" holds no settings it was made with, so @object.info cannot make a '
            'macro of it.')

    def test_a_picture_made_on_img2img_is_an_edit(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        Generate(monkeypatch)
        infotext_of(monkeypatch, INFOTEXT + ", Denoising strength: 0.6")
        (item,) = objects.plan(plus, "@object.info.cars/cary.png").items
        assert item.macro["target"] == "img2img" and item.macro["kind"] == macros.EDIT
        assert item.macro["optional_picture"] is False


class TestTheFamily:
    def test_a_gguf_is_the_loaded_models_when_it_is_loaded(self, monkeypatch):
        import mc_arch

        monkeypatch.setattr(mc_arch, "detect_from_file", lambda path: mc_arch.UNKNOWN)
        monkeypatch.setattr(mc_arch, "detect_loaded", lambda: types.SimpleNamespace(key="moss"))
        monkeypatch.setattr(shared.opts, "sd_model_checkpoint", "my_model.gguf", raising=False)
        info = types.SimpleNamespace(filename="/x/my_model.gguf", title="my_model.gguf")
        assert objects.family_of(info, "my_model.gguf") == "moss"

    def test_else_a_word_in_its_name(self, monkeypatch):
        import mc_arch

        monkeypatch.setattr(mc_arch, "detect_from_file", lambda path: mc_arch.UNKNOWN)
        monkeypatch.setattr(shared.opts, "sd_model_checkpoint", "other.safetensors", raising=False)
        info = types.SimpleNamespace(filename="/x/Krea2-Q8.gguf", title="Krea2-Q8.gguf")
        assert objects.family_of(info, "Krea2-Q8.gguf") == "krea2"
        info = types.SimpleNamespace(filename="/x/pony.gguf", title="pony.gguf")
        assert objects.family_of(info, "pony.gguf") is None

    def test_a_header_that_says_another_family_is_believed(self, monkeypatch):
        import mc_arch

        monkeypatch.setattr(mc_arch, "detect_from_file", lambda path: types.SimpleNamespace(key="flux"))
        info = types.SimpleNamespace(filename="/x/krea_lookalike.safetensors", title="k")
        assert objects.family_of(info, "k") is None


class MiniPaint:
    """Mini Paint NEO's ``minipaint_neo.wangp.macros`` as far as a video's settings go."""

    def __init__(self, monkeypatch, answer=None):
        import mc_wangp

        self.asked = []
        self.answer = answer if answer is not None else {
            "ok": True, "family": "ltx23", "target": "wangp", "model": "ltx2_22B_distilled",
            "label": "LTX 2.3 Distilled", "fields": ["start", "end"],
            "snapshot": {"settings": {"prompt": "a fox", "num_inference_steps": 8}},
            "prompt": "a fox in snow", "size": {"width": 832, "height": 480},
            "loras": [{"name": "Snow", "weight": 1.0, "multiplier": "1;0.5"}]}
        module = types.SimpleNamespace(snapshot_of_file=self.read)
        monkeypatch.setattr(mc_wangp, "macros_module", lambda: module)

    def read(self, path):
        self.asked.append(path)
        return self.answer


class TestAVideosSettings:
    def test_they_are_read_by_mini_paint(self, plus, monkeypatch, folder):
        Video(monkeypatch)
        mini = MiniPaint(monkeypatch)
        (item,) = objects.plan(plus, "@object.info.clip.mp4", context=100000).items
        assert mini.asked == [str((folder / "clip.mp4").resolve())]
        record = item.macro
        assert record["target"] == macros.WANGP and record["family"] == "ltx23"
        assert record["kind"] == macros.FRAME_VIDEO
        assert record["loras"][0]["multiplier"] == "1;0.5"
        assert "Its prompt: a fox in snow" in item.about and 'first="@image.N"' in item.about

    def test_what_the_model_is_told_is_its_prompt_alone(self, plus, monkeypatch):
        # As a picture's (2026-12-12: "I want the editable data of a image info or video info
        # to be treated the same"): its prompt and how to call it; its model's own name, its
        # LoRAs and its seed only for a message that asks. Its macro's runs draw a new seed,
        # as a picture's do (2026-12-11: "My goal is not to recreate the exact image or video").
        Video(monkeypatch)
        answer = dict(MiniPaint(monkeypatch).answer)
        answer["snapshot"] = {"settings": {"prompt": "a fox", "num_inference_steps": 8,
                                           "seed": 271828}}
        MiniPaint(monkeypatch, answer)
        (item,) = objects.plan(plus, "@object.info.clip.mp4", context=100000).items
        assert item.about.splitlines() == [
            "Made in WanGP with LTX 2.3.",
            "Its prompt: a fox in snow",
            'It makes a video from a first frame: call it as <macro name="object.info.clip.mp4" '
            'first="@image.N">the prompt</macro>.',
            'Called with no prompt, as <macro name="object.info.clip.mp4" first="@image.N"/>, it '
            "makes another from its own prompt."]
        assert item.macro["prompt"]["own"] == "a fox in snow"
        assert macros.seed_of(item.macro) is None
        # One that makes a video from words alone is called with no picture.
        answer["fields"] = []
        answer["prompt"] = ""
        MiniPaint(monkeypatch, answer)
        (item,) = objects.plan(plus, "@object.info.clip.mp4", context=100000).items
        assert item.about.splitlines() == [
            "Made in WanGP with LTX 2.3.",
            'Call it as <macro name="object.info.clip.mp4">the prompt</macro>.']

    def test_a_refusal_is_said_in_mini_paints_words(self, monkeypatch):
        Video(monkeypatch)
        MiniPaint(monkeypatch, {"ok": False, "code": "TARGET_NOT_DOWNLOADED",
                                "message": "LTX 2.3 Distilled is not downloaded."})
        assert refused("@object.info.clip.mp4", context=100000) == "LTX 2.3 Distilled is not downloaded."

    def test_a_missing_lora_in_wangp_is_its_refusal(self, monkeypatch):
        Video(monkeypatch)
        MiniPaint(monkeypatch, {"ok": False, "code": "LORA_MISSING",
                                "message": '"clip.mp4" was made with the LoRA "Snow", which '
                                           "WanGP does not have."})
        assert "WanGP does not have" in refused("@object.info.clip.mp4", context=100000)

    def test_an_older_mini_paint_is_said(self, monkeypatch):
        import mc_wangp

        Video(monkeypatch)
        monkeypatch.setattr(mc_wangp, "macros_module", lambda: types.SimpleNamespace())
        assert refused("@object.info.clip.mp4", context=100000).startswith(
            "A video's settings are read by Mini Paint NEO")

    def test_another_model_is_refused(self, monkeypatch):
        Video(monkeypatch)
        MiniPaint(monkeypatch, {"ok": True, "family": "wan22", "snapshot": {}, "fields": []})
        assert "was made with another model" in refused("@object.info.clip.mp4", context=100000)


class TestTheThreadsMacros:
    def record(self, plus, name="object.info.cary.png"):
        found = macros.temporary(target="txt2img", family="krea2", kind=macros.IMAGE, name=name,
                                 settings={"tab": "txt2img", "checkpoint": "k",
                                           "frozen": {"values": [], "descriptors": []}},
                                 source="cary.png")
        return objects.keep_macro(plus, found)

    def test_found_by_name_and_by_id_and_by_id_alone_for_a_job(self, plus):
        record = self.record(plus)
        assert objects.temporary(plus, "@object.info.cary.png")["id"] == record["id"]
        assert objects.temporary(plus, record["id"])["name"] == record["name"]
        assert macros.get(record["id"])["name"] == record["name"]
        assert objects.temporary_by_id("not-ours") is None

    def test_a_reply_calls_it_by_name_and_no_list_holds_it(self, plus):
        record = self.record(plus)
        assert mc_plus.resolve("object.info.cary.png") is None
        assert mc_plus.resolve("object.info.cary.png", objects.temporaries(plus))["id"] == record["id"]
        text, calls, _notes = mc_plus.settle('<macro name="object.info.cary.png">a dog</macro>',
                                             extra=objects.temporaries(plus))
        assert [call["name"] for call in calls] == ["object.info.cary.png"]

    def test_a_branch_carries_them_and_a_deleted_thread_forgets_them(self, plus):
        self.record(plus)
        branch = Key(character="Ada", thread_id="t2")
        mc_plus.carry(plus, branch)
        assert objects.temporary(branch, "object.info.cary.png")
        mc_plus.forget(plus)
        assert objects.temporaries(plus) == []
        assert objects.temporaries(branch)

    def test_a_message_naming_one_asks_for_it(self):
        assert objects.named_macros("use @object.info.cars/cary.png and @object.manual.txt") == \
            ["object.info.cars-cary.png"]

    def test_a_message_naming_one_asks_for_it_as_it_asks_for_a_saved_one(self, plus):
        self.record(plus, name="object.info.cars-cary.png")
        found = mc_plus.decide(plus, [you("one like @object.info.cars/cary.png, please")], "send")
        assert found["named"] == found["mentioned"] == ["object.info.cars-cary.png"]
        assert (found["check"], found["refine"], found["propose"]) == (False, False, False)
        assert "[How to prompt @object.info.cars-cary.png (Krea 2" in found["guides"]

    def test_the_threads_pin_stands_aside_for_it(self, plus):
        self.record(plus, name="object.info.cars-cary.png")
        macros.create(target="txt2img", family="krea2", kind="image", name="portrait",
                      settings={"tab": "txt2img", "checkpoint": "k",
                                "frozen": {"values": [], "descriptors": []}})
        mc_plus.set_state(plus, pin="portrait")
        found = mc_plus.decide(plus, [you("one like @object.info.cars/cary.png")], "send")
        assert found["named"] == ["object.info.cars-cary.png"] and found["pinned"] == ""
        assert mc_plus.decide(plus, [you("one more")], "send")["pinned"] == "portrait"

    def test_a_job_finds_it_by_its_name(self, plus):
        record = self.record(plus)
        (made,) = jobs.create(plus, [{"name": "object.info.cary.png", "prompt": "a dog"}], ["j1"])
        assert made["macro_id"] == record["id"] and made["target"] == "txt2img"
        assert macros.get(made["macro_id"])["name"] == "object.info.cary.png"


class TestTheLogNamesNoFile:
    """A macro of an object is named by the user's file (``object.info.FILE``), and a log
    line names no file of the user's: it says ``@object.info`` alone, wherever the macro's
    name would have been."""

    def test_the_name_a_log_line_carries(self):
        assert mc_plus.logged("object.info.harbour-at-dusk.png") == "object.info"
        assert mc_plus.logged("Object.Info.Harbour.png") == "object.info"
        # Any other macro is a tag, never its name (2026-12-14: "that's leaking PII").
        assert mc_plus.logged("portrait").startswith("macro-")
        assert "mine" not in mc_plus.logged("objects-of-mine")
        assert mc_plus.logged(None) == ""
        assert jobs._logged("object.info.harbour.png") == "object.info"

    def test_a_reply_calling_one_and_its_job(self, plus, caplog):
        caplog.set_level(logging.INFO, logger="model_chain")
        TestTheThreadsMacros().record(plus, name="object.info.harbour-at-dusk.png")
        jobs.create(plus, [{"name": "object.info.harbour-at-dusk.png", "prompt": "a dog"}], ["j1"])
        assert "Conversation+ reply called @object.info (" in caplog.text
        assert "harbour" not in caplog.text

    def test_the_notes_of_a_settled_reply(self, plus):
        TestTheThreadsMacros().record(plus, name="object.info.harbour-at-dusk.png")
        every = objects.temporaries(plus)
        tool = ('<tool_call>{"name": "object.info.harbour-at-dusk.png", '
                '"arguments": {"prompt": "a dog"}}</tool_call>')
        written = ("<macro name='object.info.harbour-at-dusk.png' steps=\"9\">a cat</macro>\n"
                   "<macro name=\"object.info.harbour\">a fox</macro>")
        notes = []
        for text, extra in ((tool, {}), (written, {}),
                            ("A reply.", {"mentioned": ["object.info.harbour-at-dusk.png"],
                                          "words": "a bird"})):
            notes += mc_plus.settle(text, extra=every, **extra)[2]
        assert len(notes) >= 4 and any("@object.info" in note for note in notes)
        assert not [note for note in notes if "harbour" in note]

    def test_a_message_that_attaches_what_one_made(self, monkeypatch, caplog):
        import mc_llm_conversation_ops as ops
        import mc_llm_media

        caplog.set_level(logging.INFO, logger="model_chain")
        monkeypatch.setattr(mc_llm_media, "made_by",
                            lambda key, kind, number: {"macro": "object.info.harbour.png"})
        found = types.SimpleNamespace(kind="image", number=4)
        assert ops._made_by(Key(character="Ada", thread_id="t1"), found)
        assert "@image.4 goes with the prompt @object.info made it from" in caplog.text
        assert "harbour" not in caplog.text


class TestAtRunTime:
    """A macro of an object whose checkpoint, VAE/TE or LoRA has gone since it was made
    fails its run with the reason, before Forge is asked anything."""

    def record(self, tmp_path, **settings):
        base = {"tab": "txt2img", "checkpoint": "krea2_dev", "modules": [],
                "frozen": {"values": [], "descriptors": []}}
        base.update(settings)
        return macros.temporary(target="txt2img", family="krea2", kind=macros.IMAGE,
                                name="object.info.cary.png", settings=base, source="cary.png",
                                loras=[{"name": "Fur", "weight": 0.7}])

    def test_a_checkpoint_gone(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        assert objects.run_refusal(self.record(tmp_path)) == (
            '"cary.png" was made with the checkpoint "krea2_dev", which this Forge does not '
            'have now.')

    def test_a_module_gone(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path)
        record = self.record(tmp_path, modules=[str(tmp_path / "gone.safetensors")])
        assert objects.run_refusal(record) == (
            '"cary.png" was made with the VAE/TE module "gone.safetensors", which this Forge does '
            'not have now.')

    def test_a_lora_gone(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, loras=())
        assert objects.run_refusal(self.record(tmp_path)) == (
            '"cary.png" was made with the LoRA "Fur", which this Forge does not have now.')

    def test_several_loras_gone(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, loras=())
        record = dict(self.record(tmp_path), loras=[{"name": "Fur", "weight": 0.7},
                                                    {"name": "Snow", "weight": 1.0}])
        assert objects.run_refusal(record) == (
            '"cary.png" was made with LoRAs this Forge does not have now: "Fur", "Snow".')

    def test_everything_there(self, monkeypatch, tmp_path):
        checkpoints = Checkpoints(monkeypatch, tmp_path)
        record = self.record(tmp_path, modules=[str(checkpoints.module_path)])
        assert objects.run_refusal(record) == ""

    def test_a_saved_macro_or_a_wangp_one_is_not_asked(self, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        assert objects.run_refusal(dict(self.record(tmp_path), temporary=False)) == ""
        assert objects.run_refusal(dict(self.record(tmp_path), target="wangp")) == ""

    def test_the_run_fails_with_it(self, monkeypatch, tmp_path):
        import mc_plus_forge

        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        asked = []
        monkeypatch.setattr(mc_plus_forge, "wired", lambda tab: asked.append(tab) or True)
        with pytest.raises(jobs.Refused) as caught:
            jobs._run_forge({"id": "j1"}, self.record(tmp_path), "a dog", {}, None, None)
        assert "which this Forge does not have now" in str(caught.value)
        assert asked == []

    def test_given_a_picture_a_txt2img_one_takes_it(self, monkeypatch, tmp_path):
        record = dict(self.record(tmp_path), optional_picture=True)
        monkeypatch.setattr(jobs, "_picture", lambda job, reference: ("picture", reference))
        assert jobs._inputs({"inputs": {"picture": "@image.3"}}, record) == {
            "picture": ("picture", "@image.3"), "pictures": [("picture", "@image.3")]}
        assert jobs._inputs({"inputs": {}}, record) == {}


# --------------------------------------------------------------------------- #
# The page's list
# --------------------------------------------------------------------------- #


class TestTheList:
    def test_it_lists_the_kinds_switched_on(self, monkeypatch):
        import mc_plus_api

        status, answer = mc_plus_api.objects({})
        assert status == 200 and answer["ok"] is True
        listed = {item["name"]: item["kind"] for item in answer["objects"]}
        assert listed["manual.txt"] == "text" and listed["cars/cary.png"] == "image"
        assert listed["clip.mp4"] == "video" and "data.bin" not in listed
        monkeypatch.setattr(shared.opts, objects.OPT_TEXT, False, raising=False)
        monkeypatch.setattr(objects, "_listing", {"root": None, "at": 0.0, "names": []})
        listed = {item["name"] for item in mc_plus_api.objects({})[1]["objects"]}
        assert "manual.txt" not in listed and "cars/cary.png" in listed

    def test_a_picture_and_a_video_carry_the_address_of_their_small_copy(self, folder):
        import mc_plus_api

        (folder / "two words.png").write_bytes(png())
        objects._listing.update(root=None, at=0.0, names=[])
        by_name = {item["name"]: item for item in mc_plus_api.objects({})[1]["objects"]}
        assert by_name["cars/cary.png"]["url"] == mc_plus_api.OBJECT_PICTURE_ROUTE + "?name=cars%2Fcary.png"
        assert by_name["two words.png"]["url"].endswith("?name=two%20words.png")
        assert by_name["clip.mp4"]["url"].endswith("?name=clip.mp4")
        assert "url" not in by_name["manual.txt"]

    def test_a_pictures_small_copy(self):
        import mc_plus_api
        from PIL import Image

        path, media = mc_plus_api.object_picture("cars/cary.png")
        assert media == "image/jpeg"
        with Image.open(path) as picture:
            assert max(picture.size) <= mc_plus_api.THUMB_SIDE
        assert mc_plus_api.object_picture("cars/cary.png")[0] == path

    def test_no_small_copy_of_a_file_outside_the_folder(self):
        import mc_plus_api

        assert mc_plus_api.object_picture("../secret.txt") is None
        assert mc_plus_api.object_picture("manual.txt") is None


class TestTheMacroAMessageWouldMake:
    """What the @forge.lora list asks before a message is sent (2026-12-12: "temp macro
    being planned"): the macro an object it names would make, read and kept nowhere."""

    def test_a_forge_picture_s_is_its_checkpoint_s_family_and_nothing_is_kept(
            self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, family="moss")
        infotext_of(monkeypatch)

        found = objects.planned_macros(plus, "@object.info.cars/cary.png a dog")

        assert found == [{"name": "object.info.cars-cary.png", "target": "txt2img",
                          "family": "moss"}]
        assert objects.temporaries(plus) == []

    def test_the_one_the_thread_keeps_comes_first(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, family="moss")
        infotext_of(monkeypatch)
        kept = objects.keep_macro(plus, macros.temporary(
            target="txt2img", family="krea2", kind=macros.IMAGE,
            name="object.info.cars-cary.png", source="cars/cary.png",
            settings={"tab": "txt2img", "checkpoint": "k",
                      "frozen": {"values": [], "descriptors": []}}))

        found = objects.planned_macros(plus, "@object.info.cars/cary.png")

        assert [(one["id"], one["family"]) for one in found] == [(kept["id"], "krea2")]

    def test_a_video_s_is_wangp_s(self, plus):
        assert objects.planned_macros(plus, "@object.info.clip.mp4") == [
            {"name": "object.info.clip.mp4", "target": "wangp", "family": ""}]

    def test_a_picture_with_no_forge_settings_is_wangp_s(self, plus, monkeypatch):
        infotext_of(monkeypatch, text="")

        assert objects.planned_macros(plus, "@object.info.cars/cary.png") == [
            {"name": "object.info.cars-cary.png", "target": "wangp", "family": ""}]

    def test_one_whose_checkpoint_this_forge_has_not_is_left_out(self, plus, monkeypatch,
                                                                 tmp_path):
        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        infotext_of(monkeypatch)

        assert objects.planned_macros(plus, "@object.info.cars/cary.png") == []

    def test_one_made_with_neither_model_is_left_out(self, plus, monkeypatch, tmp_path):
        Checkpoints(monkeypatch, tmp_path, family="flux")
        infotext_of(monkeypatch)

        assert objects.planned_macros(plus, "@object.info.cars/cary.png") == []

    def test_an_object_named_without_info_and_a_text_file_make_none(self, plus):
        assert objects.planned_macros(plus, "@object.cars/cary.png @object.info.manual.txt "
                                            "@object.info.nowhere.png") == []

    def test_an_attachment_of_the_message_is_read_from_its_upload(self, plus, monkeypatch,
                                                                 tmp_path):
        Checkpoints(monkeypatch, tmp_path, family="krea2")
        infotext_of(monkeypatch)
        picture = types.SimpleNamespace(name="photo.png", video=None, info="forge",
                                        info_text=INFOTEXT, token="t1")
        clip = types.SimpleNamespace(name="clip.mp4", video=object(), info="wangp",
                                     info_text="{}", token="t2")

        found = objects.planned_macros(plus, "@object.info.attach.photo.png and "
                                             "@object.info.attach.clip.mp4", (), [picture, clip])

        assert found == [
            {"name": "object.info.attach.photo.png", "target": "txt2img", "family": "krea2"},
            {"name": "object.info.attach.clip.mp4", "target": "wangp", "family": ""}]

    def test_an_attachment_with_no_settings_makes_none(self, plus):
        bare = types.SimpleNamespace(name="photo.png", video=None, info="", info_text="",
                                     token="t1")

        assert objects.planned_macros(plus, "@object.info.attach.photo.png", (), [bare]) == []

    def test_an_attachment_the_thread_made_a_macro_of_is_that_macro(self, plus, monkeypatch,
                                                                    tmp_path):
        """The macro the thread keeps, whatever its picture's settings read as now -- here
        with the checkpoint it was made with gone."""
        Checkpoints(monkeypatch, tmp_path, checkpoint=False)
        infotext_of(monkeypatch)
        kept = objects.keep_macro(plus, macros.temporary(
            target="txt2img", family="krea2", kind=macros.IMAGE,
            name="object.info.attach.photo.png", source="photo.png",
            settings={"tab": "txt2img", "checkpoint": "k",
                      "frozen": {"values": [], "descriptors": []}}))
        picture = types.SimpleNamespace(name="photo.png", video=None, info="forge",
                                        info_text=INFOTEXT, token="t1")

        found = objects.planned_macros(plus, "@object.info.attach.photo.png", (), [picture])

        assert [(one["id"], one["family"]) for one in found] == [(kept["id"], "krea2")]
