"""Words for a Conversation+ thread's pictures and videos (2026-12-19, docs/28 §85).

The user: "when I refer to something as the last image, I am talking about the
chronological order of the last thing added to the conversation, whether it was generated
or if it was added by me as an attachment ... if I say my last image, that means my last
attached image ... If I say your, that is definitely the LLM's work"; "I would like it to
be by a message as well. So I can say 2 messages ago, my last image. Or I should be able to
say the first and the last"; "If I don't specify anything at all, I would like my last
attachments to be automatically the reference"; "Satisfaction means use what the model
returned. Or try again means my attachments"; "redo from the accepted message"; "this is
about the image or media notes. We should not be attaching back the raw images".

These hold what the words name, the line the model reads with the notes of what they name
(never the pictures), the two sets a message that names nothing is offered, the walk back
to what the last request worked from, a reply's call written as one call a picture, and a
job given what a call naming none falls back to.
"""

from __future__ import annotations

import logging

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_media
import mc_llm_paths
import mc_llm_picture_notes as notes
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros
import mc_plus_refer as refer
from mc_llm_conversation_store import Key
from prompt_master.chat.history import ASSISTANT, USER, Message

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k.st"}


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    service.reset()
    store_module.registry.reset()
    jobs.reset()
    yield tmp_path
    jobs.reset()
    service.reset()
    store_module.registry.reset()


@pytest.fixture
def key():
    found = Key(character="Ada", thread_id="t1")
    mc_plus.set_state(found, on=True)
    return found


def macro(name, kind="edit", family="krea2"):
    return macros.create(target="txt2img", family=family, kind=kind, name=name,
                         settings=dict(SETTINGS), stitch=kind == "edit")


def yours(text, *records):
    """A message of yours carrying ``records``, first to last."""
    if not records:
        return Message(role=USER, versions=[text])
    return Message(role=USER, versions=[text], image_path=records[0],
                   more_images=[{"path": record} for record in records[1:]])


def reply(text):
    return Message(role=ASSISTANT, versions=[text])


def numbered(found, *records):
    numbers = mc_plus.number_pictures(found, list(records))
    return [numbers[record] for record in records]


def made(numbers, name="krea.edit", call=""):
    """A reply that made ``numbers`` with ``name``, after ``call``."""
    lines = "\n".join(f"[@image.{number} made by @{name}]" for number in numbers)
    return reply((call + "\n" if call else "Done.\n") + lines)


def thread(found):
    """Three of yours (@image.1-3), a reply that made two (@image.4, @image.5), one of
    yours again (@image.6), a reply that made one (@image.7)."""
    numbered(found, "Ada/a.jpg", "Ada/b.jpg", "Ada/c.jpg", "plus:j00000000000000a1:1",
             "plus:j00000000000000a1:2", "Ada/d.jpg", "plus:j00000000000000a2:1")
    return [yours("make these night", "Ada/a.jpg", "Ada/b.jpg", "Ada/c.jpg"),
            made([4, 5]),
            yours("and this", "Ada/d.jpg"),
            made([7])]


def named(found, history, text):
    """What ``text``, sent after ``history``, names: ``{said: words}``."""
    read = refer.read(found, history + [yours(text)])
    return {phrase["said"]: phrase["words"] for phrase in read["named"]}


class TestTheWords:
    def test_the_last_image_is_the_newest_of_the_conversation_whoever_added_it(self, key):
        history = thread(key)
        assert named(key, history, "make the last image brighter") == {"the last image": ["@image.7"]}
        history.append(yours("here", "Ada/e.jpg"))
        numbered(key, "Ada/e.jpg")
        history.append(reply("Nice."))
        assert named(key, history, "the last image") == {"the last image": ["@image.8"]}

    def test_a_picture_named_again_is_one_picture_at_its_newest_place(self, key):
        # @image.7, made by the last reply, then named in your next message: not two pictures.
        history = thread(key) + [yours("this one again", "plus:j00000000000000a2:1"), reply("Sure.")]
        assert named(key, history, "the second to last image") == {
            "the second to last image": ["@image.6"]}
        assert named(key, history, "the last 2 images") == {"the last 2 images": ["@image.6", "@image.7"]}

    def test_my_is_what_you_gave(self, key):
        history = thread(key)
        for words in ("my last image", "my last attachment", "my last media", "my previous photo"):
            assert named(key, history, words) == {words: ["@image.6"]}

    def test_your_is_what_its_macros_made(self, key):
        history = thread(key)
        assert named(key, history, "your last image") == {"your last image": ["@image.7"]}
        assert named(key, history, "your last 2 images") == {"your last 2 images": ["@image.5", "@image.7"]}
        assert named(key, history, "the second to last picture you made") == {
            "the second to last picture you made": ["@image.5"]}
        assert named(key, history, "your last result") == {"your last result": ["@image.7"]}

    def test_last_counts_back_through_the_conversation(self, key):
        history = thread(key)
        assert named(key, history, "my last 3 images") == {"my last 3 images": ["@image.2", "@image.3", "@image.6"]}
        assert named(key, history, "my second to last image") == {"my second to last image": ["@image.3"]}

    def test_first_an_ordinal_and_a_plural_read_inside_the_newest_message_with_them(self, key):
        history = thread(key)[:2]
        assert named(key, history, "the first and the last image of mine") == {
            "the first and the last image of mine": ["@image.1", "@image.3"]}
        assert named(key, history, "the first and the last image") == {
            "the first and the last image": ["@image.4", "@image.5"]}
        assert named(key, history, "my first and my last image") == {
            "my first and my last image": ["@image.1", "@image.3"]}
        assert named(key, history, "my second image") == {"my second image": ["@image.2"]}
        assert named(key, history, "my last images") == {
            "my last images": ["@image.1", "@image.2", "@image.3"]}
        assert named(key, history, "your first image") == {"your first image": ["@image.4"]}

    def test_a_message_by_how_far_back_it_is_yours_and_the_replies_both_counted(self, key):
        history = thread(key)
        assert named(key, history, "1 message ago, your last image") == {
            "1 message ago, your last image": ["@image.7"]}
        assert named(key, history, "my last image from 2 messages ago") == {
            "my last image from 2 messages ago": ["@image.6"]}
        assert named(key, history, "the first image 4 messages ago") == {
            "the first image 4 messages ago": ["@image.1"]}

    def test_a_message_by_whose_it_is(self, key):
        history = thread(key)
        assert named(key, history, "use the images from my last message") == {
            "the images from my last message": ["@image.6"]}
        history = thread(key)[:2] + [yours("hmm")]
        assert named(key, history, "the first image in your last reply") == {
            "the first image in your last reply": ["@image.4"]}
        assert named(key, history, "use both pictures of your last reply") == {
            "both pictures of your last reply": ["@image.4", "@image.5"]}

    def test_words_that_name_nothing_say_so(self, key):
        history = thread(key)
        assert named(key, history, "your last video") == {"your last video": []}
        assert named(key, history, "my last image 3 messages ago") == {"my last image 3 messages ago": []}
        read = refer.read(key, history + [yours("your last video")])
        assert refer.lines(read) == ["[In this message “your last video” names nothing in this conversation.]"]

    def test_the_message_being_sent_is_never_last(self, key):
        history = thread(key)
        numbered(key, "Ada/new.jpg")
        read = refer.read(key, history + [yours("put this on my last image", "Ada/new.jpg")])
        assert read["named"] == [{"said": "my last image", "words": ["@image.6"]}]
        assert read["own"] == ["@image.8"] and refer.forced(read) == ["@image.8", "@image.6"]

    def test_a_made_picture_you_attach_is_yours_in_that_message(self, key):
        history = thread(key)
        history += [yours("this one", "plus:j00000000000000a2:1"), reply("Ok.")]
        assert named(key, history, "my last image") == {"my last image": ["@image.7"]}
        assert named(key, history, "your second to last image") == {"your second to last image": ["@image.5"]}

    def test_videos(self, key):
        mc_plus.number_videos(key, ["plus:j00000000000000b1:1"])
        history = thread(key) + [yours("a clip"), reply("[@video.1 made by @wan.clip]")]
        assert named(key, history, "your last video") == {"your last video": ["@video.1"]}
        assert named(key, history, "the last clip") == {"the last clip": ["@video.1"]}
        assert named(key, history, "your last media") == {"your last media": ["@video.1"]}
        read = refer.read(key, history + [yours("your last video")])
        assert read["pictures"] == [] and read["media"] == ["@video.1"]

    def test_words_that_are_no_position_and_kind_name_nothing(self, key):
        history = thread(key)
        for words in ("make an image of a cat", "make 3 images", "the images were nice", "this image"):
            assert named(key, history, words) == {}

    def test_each(self, key):
        history = thread(key)
        for words in ("edit each of my last 3 images", "make each one night", "do them one by one",
                      "each image separately"):
            assert refer.read(key, history + [yours(words)])["each"], words
        for words in ("make them hug each other", "each person gets a hat"):
            assert not refer.read(key, history + [yours(words)])["each"], words
        read = refer.read(key, history + [yours("edit each of my last 2 images")])
        assert refer.each_of(read) == (["@image.3", "@image.6"], ["@image.3", "@image.6"])
        assert refer.lines(read)[1] == "[One call for each of @image.3 and @image.6, each naming its picture.]"


class TestNothingNamed:
    def setup_method(self):
        self.edit = None

    def test_offers_what_the_last_reply_made_and_what_the_last_request_worked_from(self, key):
        macro("krea.edit")
        history = thread(key)[:2]
        history[1] = made([4, 5], call='<macro name="krea.edit" picture="@image.1 @image.2 @image.3">night</macro>')
        read = refer.read(key, history + [yours("try that again")])
        assert read["default"] == {"results": ["@image.4", "@image.5"],
                                   "base": ["@image.1", "@image.2", "@image.3"], "apart": False}
        assert refer.lines(read) == [
            "[No picture is named. If the user is pleased with your last result, work from what it "
            "made: @image.4 and @image.5, one call for each, naming it. If not, work again from "
            "@image.1, @image.2 and @image.3, together, as the last request did. A call that names "
            "no picture is given @image.1, @image.2 and @image.3.]"]

    def test_tries_go_back_to_your_attachments_however_many(self, key):
        macro("krea.edit")
        numbered(key, "Ada/a.jpg", "Ada/b.jpg", "plus:j00000000000000c1:1", "plus:j00000000000000c2:1",
                 "plus:j00000000000000c3:1")
        history = [yours("night", "Ada/a.jpg", "Ada/b.jpg"),
                   made([3], call='<macro name="krea.edit">night</macro>'),
                   yours("try again"),
                   made([4], call='<macro name="krea.edit">night</macro>'),
                   yours("no, again"),
                   made([5], call='<macro name="krea.edit" picture="@image.1 @image.2">night</macro>')]
        read = refer.read(key, history + [yours("again please")])
        assert read["default"]["base"] == ["@image.1", "@image.2"]
        assert read["default"]["results"] == ["@image.5"]

    def test_after_a_result_is_taken_further_try_again_redoes_from_it(self, key):
        macro("krea.edit")
        numbered(key, "Ada/a.jpg", "plus:j00000000000000d1:1", "plus:j00000000000000d1:2",
                 "plus:j00000000000000d2:1", "plus:j00000000000000d3:1")
        history = [yours("night", "Ada/a.jpg"),
                   made([2, 3], call='<macro name="krea.edit">night</macro>'),
                   yours("perfect, now add snow"),
                   made([4, 5], call='<macro name="krea.edit" picture="@image.2">snow</macro>\n'
                                     '<macro name="krea.edit" picture="@image.3">snow</macro>')]
        read = refer.read(key, history + [yours("try that again")])
        assert read["default"] == {"results": ["@image.4", "@image.5"],
                                   "base": ["@image.2", "@image.3"], "apart": True}
        assert refer.each_of(read) == (["@image.4", "@image.5", "@image.2", "@image.3"],
                                       ["@image.2", "@image.3"])
        assert "work again from @image.2 and @image.3, one call for each" in refer.lines(read)[0]

    def test_what_your_words_named_is_what_the_request_worked_from(self, key):
        macro("krea.edit")
        history = thread(key)
        history += [yours("make my second to last image brighter"),
                    made([8], call='<macro name="krea.edit">brighter</macro>')]
        numbered(key, "plus:j00000000000000e1:1")
        read = refer.read(key, history + [yours("again")])
        assert read["default"]["base"] == ["@image.3"]

    def test_a_reply_of_new_pictures_worked_from_none(self, key):
        macro("krea.edit")
        macro("krea.cat", kind="image")
        history = thread(key) + [yours("a cat"), made([8], call='<macro name="krea.cat">a cat</macro>')]
        numbered(key, "plus:j00000000000000f1:1")
        read = refer.read(key, history + [yours("again")])
        assert read["default"] == {"results": ["@image.8"], "base": [], "apart": False}
        assert refer.lines(read)[0].endswith("A call that names no picture is given none.]")

    def test_talk_ends_it(self, key):
        history = thread(key)[:2] + [yours("why blue?"), reply("Because."), yours("and red?"),
                                     reply("Also.")]
        assert refer.read(key, history + [yours("again")])["default"] is None
        history = thread(key)[:2] + [yours("why blue?"), reply("Because.")]
        assert refer.read(key, history + [yours("again")])["default"]["base"] == [
            "@image.1", "@image.2", "@image.3"]

    def test_none_when_the_message_carries_names_or_says_anything(self, key):
        history = thread(key)
        numbered(key, "Ada/e.jpg")
        assert refer.read(key, history + [yours("again", "Ada/e.jpg")])["default"] is None
        assert refer.read(key, history + [yours("again with @image.2")])["default"] is None
        assert refer.read(key, history + [yours("again with my last image")])["default"] is None


class TestWhatTheModelReads:
    def test_the_line_and_the_notes_of_what_the_words_name_never_the_picture(self, key):
        history = thread(key)
        notes.save_note("Ada/b.jpg", "Ada", "a blue boat")
        sent = notes.as_sent(key, history + [yours("Use the second image 4 messages ago. And your last one.")])
        last = sent[-1]
        assert last.image_path == "" and not getattr(last, "more_images", [])
        assert last.text.startswith("[In this message “the second image 4 messages ago” is @image.2.]\n"
                                    "[What you noted of @image.2:\na blue boat]\n")

    def test_named_pictures_bring_their_notes_and_a_made_one_its_prompt(self, key, monkeypatch):
        history = thread(key)
        notes.save_note("Ada/b.jpg", "Ada", "a blue boat")

        def made_by(found, kind, number):
            if (kind, number) == ("image", 4):
                return {"word": "@image.4", "macro": "krea.edit", "prompt": "a night harbour"}
            return None

        monkeypatch.setattr(mc_llm_media, "made_by", made_by)
        said = "the second image 4 messages ago, and your first image 3 messages ago"
        sent = notes.as_sent(key, history + [yours(said)])
        text = sent[-1].text
        assert "[What you noted of @image.2:\na blue boat]" in text
        assert "[@image.4 was made by @krea.edit from this prompt: a night harbour]" in text
        assert text.endswith(said)
        assert text.index("[In this message") < text.index("[@image.4 was made by")

    def test_the_last_reply_s_own_pictures_bring_no_second_copy_of_their_prompt(self, key, monkeypatch):
        history = thread(key)
        monkeypatch.setattr(mc_llm_media, "made_by", lambda found, kind, number: {
            "word": f"@{kind}.{number}", "macro": "krea.edit", "prompt": "a prompt"})
        sent = notes.as_sent(key, history + [yours("your last image")])
        assert "@image.7 was made by" not in sent[-1].text

    def test_the_prompt_the_next_message_begins_with_has_none_of_it(self, key):
        history = thread(key) + [yours("your last image")]
        sent = notes.as_sent(key, history, spent=True)
        assert "In this message" not in sent[-1].text

    def test_a_plain_thread_reads_no_words(self, key):
        mc_plus.set_state(key, on=False)
        sent = notes.as_sent(key, thread(key) + [yours("your last image")])
        assert "In this message" not in sent[-1].text

    def test_in_play_puts_named_pictures_before_the_last_exchange_s(self, key, monkeypatch):
        monkeypatch.setattr(notes, "MAX_IN_PLAY", 2)
        history = thread(key)
        words = [word for word, _ in notes.in_play(
            key, history + [yours("my second to last image")], 4)]
        # Your last attachments first (2026-12-19), then what the words name; the last
        # exchange's @image.7 has no room left.
        assert words == ["@image.6", "@image.3"]


class TestTheCalls:
    def test_a_call_of_several_results_is_one_call_each(self):
        macro("krea.edit")
        text, found, notes_said = mc_plus.settle(
            'Sure.\n<macro name="krea.edit" picture="@image.4 @image.5">snow</macro>',
            each=(["@image.4", "@image.5"], []))
        assert [call["inputs"] for call in found] == [{"picture": "@image.4"}, {"picture": "@image.5"}]
        assert [call["prompt"] for call in found] == ["snow", "snow"]
        assert any("written as 2 calls" in note for note in notes_said)

    def test_a_call_that_names_others_too_is_left_as_written(self):
        macro("krea.edit")
        _, found, _ = mc_plus.settle('<macro name="krea.edit" picture="@image.4 @image.9">x</macro>',
                                     each=(["@image.4", "@image.5"], []))
        assert [call["inputs"] for call in found] == [{"picture": "@image.4 @image.9"}]

    def test_a_call_naming_none_is_one_call_each_of_unnamed(self):
        macro("krea.edit")
        _, found, _ = mc_plus.settle('<macro name="krea.edit">x</macro>',
                                     each=(["@image.2", "@image.3"], ["@image.2", "@image.3"]))
        assert [call["inputs"] for call in found] == [{"picture": "@image.2"}, {"picture": "@image.3"}]
        _, found, _ = mc_plus.settle('<macro name="krea.edit">x</macro>', each=(["@image.4", "@image.5"], []))
        assert [call["inputs"] for call in found] == [{}]

    def test_a_named_macro_the_reply_did_not_call_is_called_once_each(self):
        macro("krea.edit")
        _, found, _ = mc_plus.settle("Sure.", mentioned=["krea.edit"], words="night",
                                     picture="@image.2 @image.3",
                                     each=(["@image.2", "@image.3"], ["@image.2", "@image.3"]))
        assert [call["inputs"] for call in found] == [{"picture": "@image.2"}, {"picture": "@image.3"}]
        assert all(call.get("added") for call in found)

    def test_a_macro_that_takes_no_picture_is_left_as_written(self):
        macro("krea.cat", kind="image")
        _, found, _ = mc_plus.settle('<macro name="krea.cat">x</macro>',
                                     each=(["@image.2", "@image.3"], ["@image.2", "@image.3"]))
        assert len(found) == 1


class TestTheJobs:
    def call(self, **inputs):
        return {"name": "krea.edit", "prompt": "x", "inputs": inputs, "fixed": False, "settings": {}}

    def test_an_edit_naming_none_is_given_what_the_last_request_worked_from(self, key):
        macro("krea.edit")
        offered = {"results": ["@image.4"], "base": ["@image.1", "@image.2"], "apart": False}
        (found,) = jobs.create(key, [self.call()], [jobs.new_id()], offered=offered)
        assert found["inputs"] == {"picture": "@image.1 @image.2"}
        assert found["note"] == "Its call named no picture, so it worked again from @image.1 @image.2."

    def test_its_card_says_which_it_chose(self, key):
        macro("krea.edit")
        offered = {"results": ["@image.4"], "base": ["@image.1"], "apart": False}
        (result,) = jobs.create(key, [self.call(picture="@image.4")], [jobs.new_id()], offered=offered)
        (again,) = jobs.create(key, [self.call(picture="@image.1")], [jobs.new_id()], offered=offered)
        (other,) = jobs.create(key, [self.call(picture="@image.9")], [jobs.new_id()], offered=offered)
        assert result["note"] == "It worked from your last result: @image.4."
        assert again["note"] == "It worked again from @image.1."
        assert other["note"] == "" and other["inputs"] == {"picture": "@image.9"}

    def test_nothing_offered_changes_nothing(self, key):
        macro("krea.edit")
        (found,) = jobs.create(key, [self.call()], [jobs.new_id()])
        assert found["inputs"] == {} and found["note"] == ""

    def test_your_pictures_are_those_your_message_carried_then_those_its_words_name(self, key):
        history = thread(key)
        numbered(key, "Ada/new.jpg")
        assert ops._your_pictures(key, history + [yours("blend with my second to last image",
                                                        "Ada/new.jpg")]) == ["@image.8", "@image.3"]
        assert ops._your_pictures(key, history + [yours("your last 2 images")]) == ["@image.5", "@image.7"]

    def test_decide_hands_settle_the_pictures_the_words_name(self, key):
        macro("krea.edit")
        history = thread(key) + [yours("@krea.edit my last image at night")]
        decided = mc_plus.decide(key, history, "")
        assert decided["picture"] == "@image.6"
        assert decided["refer"]["named"] == [{"said": "my last image", "words": ["@image.6"]}]

    def test_the_log_says_counts_never_words(self, key, caplog):
        macro("krea.edit")
        history = thread(key) + [yours("my secret last image")]
        with caplog.at_level(logging.INFO, logger="model_chain"):
            mc_plus.decide(key, history, "")
        said = " ".join(record.getMessage() for record in caplog.records)
        assert "1 phrase(s) naming 1 picture(s)" in said
        assert "secret" not in said and "last image" not in said
