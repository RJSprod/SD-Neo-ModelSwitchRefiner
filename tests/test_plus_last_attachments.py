"""References in the cache, your last attachments always whole (2026-12-19).

The user: "I don't want every note from the conversation to be in the cache. I want the
reference to the note, and only bring the note into the cache when I ask to look at a
particular image or a last message or a last media ... We just have the references so
that the LLM can fetch them when it needs it ... the last attachments that I gave are
always there in full. But messages before that should just be the reference to its note."

These hold, in a Conversation+ thread under *Only with its message*: your last attachments
-- pictures or a video -- in play however much was said since and whatever the message
names; an earlier video as its number alone, what was written down about it going with the
message being answered while it is in play and found by ``<notes of="@video.N"/>``; the
prompt a macro made a picture from in the message being answered alone, and while the
picture is in play; the prompt the next message begins with (the cache) holding no note,
description or prompt of any of them; a plain thread as it was.
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_media
import mc_llm_picture_notes as notes
import mc_plus_refer as refer
from prompt_master.chat.history import ASSISTANT, USER, Message
from test_llm_media import TIMELINE, describe, fake_video
from test_llm_thread_pictures import store  # noqa: F401  (fixture)
from test_plus_notes_in_play import EARLIER_MADE, key, numbered

pytestmark = pytest.mark.pictures_as_shipped

PROMPT = "a fox in deep snow at dusk"
SAW = f"[What you saw of @video.1 (20 s, 0:00–0:20):\n{TIMELINE}]"


def yours(text, record="", made=None):
    return Message(role=USER, versions=[text], image_path=record, made_from=made)


def reply(text="Fine."):
    return Message(role=ASSISTANT, versions=[text])


def thread(found, video=True):
    """A picture of yours (@image.1), a reply that made @image.2, @image.2 named in your
    next message (which kept the prompt it was made from), a video of yours (@video.1)
    unless not, then two exchanges of talk; the message being answered last."""
    numbered(found, "Ada/a.jpg", EARLIER_MADE)
    made = {"word": "@image.2", "macro": "krea.x", "prompt": PROMPT}
    history = [yours("[@image.1] look at this", "Ada/a.jpg"),
               reply('Here.\n<macro name="krea.x">a fox</macro>\n[@image.2 made by @krea.x]'),
               yours("[@image.2] make this one darker", EARLIER_MADE, made),
               reply("Sure.")]
    if video:
        clip = fake_video()
        describe(clip)
        mc_llm_media.number_of(found, clip, True)
        history += [yours("[@video.1] what happens here?", clip), reply("It slides.")]
    return history + [yours("nice, thanks"), reply("You're welcome."), yours("what else?")]


def noted(found):
    notes.save_note("Ada/a.jpg", "Ada", "a man in a red hat")
    notes.save_note(EARLIER_MADE, "Ada", "a fox in snow")


def words(sent) -> str:
    return "\n".join(str(message.text or "") for message in sent)


class TestTheCache:
    def test_the_prompt_the_next_message_begins_with_holds_references_alone(self, store):
        found = key()
        noted(found)
        spent = ops._as_sent(found, thread(found), spent=True)

        said = words(spent)
        for kept in ("a man in a red hat", "a fox in snow", PROMPT, "a red square"):
            assert kept not in said
        assert "[@image.1 was shown here]" in spent[0].text
        assert "[@image.2 was shown here]" in spent[2].text
        assert spent[4].text == "[@video.1] [@video.1 was shown here]\nwhat happens here?"
        assert spent[4].image_path == "" and spent[-1].text == "what else?"

    def test_the_reply_s_prompt_is_the_cache_s_and_the_message_being_answered(self, store):
        found = key()
        noted(found)
        history = thread(found)
        sent = ops._as_sent(found, history)
        spent = ops._as_sent(found, history, spent=True)

        assert [message.text for message in sent[:-1]] == [message.text for message in spent[:-1]]
        assert sent[-1].text.endswith("what else?") and sent[-1].text != "what else?"


class TestYourLastAttachments:
    def test_a_video_goes_whole_after_any_talk(self, store):
        found = key()
        noted(found)
        sent = ops._as_sent(found, thread(found))

        # Two replies of talk end what the last request worked from (mc_plus_refer.MAX_TALK);
        # your last attachment stays.
        assert sent[-1].text == SAW + "\nwhat else?"

    def test_pictures_go_whole_with_their_made_prompt_after_any_talk(self, store):
        found = key()
        noted(found)
        # Two replies of talk since the request that worked from it, so it is no longer
        # offered to work from (mc_plus_refer.MAX_TALK): only your last attachments keep it.
        history = thread(found, video=False)[:-1] + [yours("ok"), reply("Ok."), yours("what else?")]
        sent = ops._as_sent(found, history)

        assert sent[-1].text == (
            f"[@image.2 was made by @krea.x from this prompt: {PROMPT}]\n"
            "[What you noted of @image.2:\na fox in snow]\nwhat else?")

    def test_they_go_beside_what_the_message_names(self, store):
        found = key()
        noted(found)
        history = thread(found)
        history[-1] = yours("what was in the second to last image?")
        sent = ops._as_sent(found, history)

        assert "a man in a red hat" in sent[-1].text, "named"
        assert SAW in sent[-1].text, "your last attachments"

    def test_a_message_with_its_own_has_none_from_before(self, store):
        found = key()
        noted(found)
        history = thread(found)
        numbered(found, "Ada/c.jpg")
        history[-1] = yours("and this?", "Ada/c.jpg")
        sent = ops._as_sent(found, history)

        assert "a red square" not in sent[-1].text
        assert [word for word, _ in notes.in_play(found, history, len(history) - 1)] == ["@image.3"]

    def test_the_message_of_your_last_attachments_is_found_through_talk(self, store):
        found = key()
        history = thread(found)
        assert notes.last_given(history, len(history) - 1) == 4
        assert notes.last_given(history, 3) == 2
        assert notes.last_given(history, 2) == 2
        assert notes.last_given([reply(), yours("hi")], 1) is None


class TestAnEarlierVideo:
    def test_is_its_number_alone(self, store):
        found = key()
        history = thread(found) + [reply("Good."), yours("one more", "Ada/a.jpg")]
        sent = ops._as_sent(found, history)
        assert sent[4].text == "[@video.1] [@video.1 was shown here]\nwhat happens here?"
        assert "a red square" not in words(sent)

    def test_goes_whole_when_the_last_reply_answered_it(self, store):
        found = key()
        history = thread(found)[:6] + [yours("and then?")]
        sent = ops._as_sent(found, history)
        assert sent[-1].text.endswith(SAW + "\nand then?")
        assert sent[4].text == "[@video.1] [@video.1 was shown here]\nwhat happens here?"

    def test_goes_whole_when_your_words_name_it(self, store):
        found = key()
        history = thread(found) + [reply("Good."), yours("pic", "Ada/a.jpg"), reply("Nice."),
                                   yours("what happened in my last video?")]
        sent = ops._as_sent(found, history)
        assert SAW in sent[-1].text
        assert "“my last video” is @video.1" in sent[-1].text

    def test_your_message_s_own_is_sent_as_itself(self, store):
        found = key()
        history = thread(found)[:5]
        sent = ops._as_sent(found, history)
        assert sent[4].image_path and "[A video (20 s, 0:00–0:20). Each frame" in sent[4].text
        assert "What you saw" not in sent[4].text

    def test_is_looked_up_by_its_number(self, store):
        found = key()
        history = thread(found)
        assert notes.looked_up(found, history, "@video.1", "Ada") == SAW
        assert notes.looked_up(found, history, "@video.9", "Ada") == (
            "[There is no @video.9 in this conversation.]")
        match = notes.LOOKUP.search('so <notes of="@video.1"/> then')
        assert match and match.group(1) == "@video.1"

    def test_nothing_written_down_is_said(self, store):
        found = key()
        clip = fake_video(colour=(1, 2, 3))
        mc_llm_media.number_of(found, clip, True)
        assert mc_llm_media.video_note(found, "@video.1", "Ada") == (
            "[You kept no description of @video.1 (20 s, 0:00–0:20).]")


class TestAMadePrompt:
    def test_stays_with_the_message_being_answered(self, store):
        found = key()
        numbered(found, "Ada/a.jpg", EARLIER_MADE)
        made = {"word": "@image.2", "macro": "krea.x", "prompt": PROMPT}
        sent = ops._as_sent(found, [yours("[@image.2] redo this", EARLIER_MADE, made)])
        assert f"from this prompt: {PROMPT}]" in sent[0].text

    def test_an_earlier_one_is_its_number_and_in_play_whole_once(self, store):
        found = key()
        noted(found)
        history = thread(found, video=False)
        sent = ops._as_sent(found, history)
        assert sent[2].text == "[@image.2] [@image.2 was shown here]\nmake this one darker"
        assert words(sent).count(PROMPT) == 1


class TestCopiesAsSent:
    def test_keep_what_their_message_carried(self, store):
        found = key()
        history = thread(found)
        sent = mc_llm_media.as_sent(found, history)
        assert sent[4].image_path == ""
        assert mc_llm_media.records_given(sent[4]) == mc_llm_media.records_in(history[4])
        assert mc_llm_media.records_in(sent[4]) == []

    def test_your_words_read_them(self, store):
        found = key()
        history = thread(found) + [reply("Good."), yours("pic", "Ada/a.jpg"), reply("Nice."),
                                   yours("my last video")]
        stripped = mc_llm_media.as_sent(found, history)
        read = refer.read(found, stripped)
        assert read["media"] == ["@video.1"]


class TestAPlainThread:
    def test_keeps_its_video_s_description_and_made_prompt_in_place(self, store):
        found = key(on=False)
        noted(found)
        sent = ops._as_sent(found, thread(found), spent=True)
        assert "What you saw:\n0:00 a red square" in sent[4].text
        assert f"from this prompt: {PROMPT}]" in sent[2].text
