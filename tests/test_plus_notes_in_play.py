"""Notes only while their picture is in play, and a lookup for the rest (2026-12-19).

The user: "Notes for every image in my thread is not needed! Just the notes for images i
attach or reference"; then "i want the LLM last reply and its image notes to be in cache,
but no earlier. that way, i should be able to talk to the LLM about the images it created,
with those full notes in memory, but notes before that need to be pulled in by
reference."

These hold, in a Conversation+ thread: an earlier picture as one line; the whole note and
this thread's findings of each picture in play -- the message's own, the message the last
reply answered, what that reply made -- with the message being answered, at the prompt's
end, so the prompt before it is the one the last reply left; nothing in the prompt the next
message begins with; a plain thread as it was; and through the real service, a reply that
looks a picture's notes up with ``<notes of="@image.N"/>``, pauses there, is given them on
its wire and goes on, the page and the thread never seeing the tag or the notes.
"""

from __future__ import annotations

import json

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_store as store_module
import mc_llm_picture_notes as notes
import mc_llm_sessions as sessions
import mc_plus
from prompt_master.chat.history import ASSISTANT, USER, Message
from test_llm_thread_pictures import (  # noqa: F401  (fixtures)
    chats, png, send, store, texts_sent)

pytestmark = pytest.mark.pictures_as_shipped

MADE = "plus:j0123456789abcdef:1"
EARLIER_MADE = "plus:jfedcba9876543210:1"


def key(thread="t1", on=True):
    found = store_module.Key(character="Ada", thread_id=thread)
    mc_plus.set_state(found, on=on)
    return found


def numbered(found, *records):
    numbers = mc_plus.number_pictures(found, list(records))
    return [numbers[record] for record in records]


def thread(found):
    """Four exchanges: a picture of yours, a reply that made one, another picture of
    yours, a reply that made another; then the message being answered."""
    numbered(found, "Ada/a.jpg", EARLIER_MADE, "Ada/b.jpg", MADE)
    return [Message(role=USER, versions=["look at this"], image_path="Ada/a.jpg"),
            Message(role=ASSISTANT, versions=[
                'Here.\n<macro name="krea.x">a fox</macro>\n[@image.2 made by @krea.x]']),
            Message(role=USER, versions=["and this one"], image_path="Ada/b.jpg"),
            Message(role=ASSISTANT, versions=[
                'Done.\n<macro name="krea.x">a cat</macro>\n[@image.4 made by @krea.x]']),
            Message(role=USER, versions=["what do you think?"])]


OFFERED = ("[No picture is named. If the user is pleased with your last result, work from "
           "what it made: @image.4, naming it in your call. If not, work again from @image.3, "
           "as the last request did. A call that names no picture is given @image.3.]")


def note_all():
    notes.save_note("Ada/a.jpg", "Ada", "a man in a red hat")
    notes.save_note(EARLIER_MADE, "Ada", "a fox in snow")
    notes.save_note("Ada/b.jpg", "Ada", "a blue boat")
    notes.save_note(MADE, "Ada", "a grey cat on a wall")


def words(sent) -> str:
    return "\n".join(str(message.text or "") for message in sent)


class TestAnEarlierPicture:
    def test_is_one_line_whatever_was_noted(self, store):
        found = key()
        note_all()
        sent = notes.as_sent(found, thread(found))

        assert sent[0].text == "[@image.1 was shown here]\nlook at this"
        assert sent[0].image_path == ""
        assert "a man in a red hat" not in words(sent)
        assert "a fox in snow" not in words(sent)

    def test_a_plain_thread_keeps_the_note_in_its_place(self, store):
        found = key(on=False)
        note_all()
        sent = notes.as_sent(found, thread(found))

        assert "[@image.1 was shown here. What you noted:\na man in a red hat]" in sent[0].text
        assert "What you noted of" not in words(sent)


class TestInPlay:
    def test_the_last_exchange_s_pictures_go_with_the_message_being_answered(self, store):
        found = key()
        note_all()
        sent = notes.as_sent(found, thread(found))

        assert sent[2].text == "[@image.3 was shown here]\nand this one"
        # It names no picture, so it is offered what the last reply made and what the last
        # request worked from (mc_plus_refer, 2026-12-19), before the notes.
        assert sent[4].text == (OFFERED + "\n"
                                "[What you noted of @image.3:\na blue boat]\n"
                                "[What you noted of @image.4:\na grey cat on a wall]\n"
                                "what do you think?")

    def test_in_play_is_the_message_the_last_reply_answered_and_what_it_made(self, store):
        found = key()
        history = thread(found)
        numbered(found, "Ada/c.jpg")
        history[4] = Message(role=USER, versions=["and mine"], image_path="Ada/c.jpg")
        found_in_play = [word for word, _ in notes.in_play(found, history, 4)]

        assert found_in_play == ["@image.3", "@image.4", "@image.5"]

    def test_a_picture_you_attach_again_brings_its_note_and_stays_a_picture(self, store):
        found = key()
        note_all()
        history = thread(found)
        history[4] = Message(role=USER, versions=["again?"], image_path="Ada/a.jpg")
        sent = notes.as_sent(found, history)

        assert sent[4].image_path == "Ada/a.jpg"
        assert "[What you noted of @image.1:\na man in a red hat]" in sent[4].text
        assert sent[0].text == "[@image.1 was shown here]\nlook at this"

    def test_the_whole_note_goes_however_long(self, store):
        found = key()
        long = " ".join(["word"] * 900)
        notes.save_note("Ada/b.jpg", "Ada", long)
        sent = notes.as_sent(found, thread(found))

        assert long in sent[4].text
        assert len(long) > notes.PROMPT_CHARS

    def test_a_picture_with_nothing_noted_adds_nothing(self, store):
        found = key()
        history = thread(found)
        sent = notes.as_sent(found, history)

        assert sent[4].text == OFFERED + "\nwhat do you think?"

    def test_a_batch_s_range_is_read(self, store):
        found = key()
        records = [f"plus:j00000000000000aa:{n}" for n in range(1, 6)]
        numbered(found, *records)
        notes.save_note(records[2], "Ada", "the third of five")
        history = [Message(role=USER, versions=["five please"]),
                   Message(role=ASSISTANT, versions=["[@image.1 to @image.5 made by @krea.x]"]),
                   Message(role=USER, versions=["the middle one?"])]
        sent = notes.as_sent(found, history)

        assert "[What you noted of @image.3:\nthe third of five]" in sent[2].text

    def test_at_most_so_many_the_message_s_own_always_among_them(self, store, monkeypatch):
        monkeypatch.setattr(notes, "MAX_IN_PLAY", 2)
        found = key()
        history = thread(found)
        numbered(found, "Ada/c.jpg")
        history[4] = Message(role=USER, versions=["mine"], image_path="Ada/c.jpg")

        assert [word for word, _ in notes.in_play(found, history, 4)] == ["@image.4", "@image.5"]


class TestFindings:
    def test_go_only_with_their_picture_in_play(self, store):
        found = key()
        history = thread(found)
        notes.add_finding("Ada/a.jpg", "Ada", "gold band with stars", word="@image.1",
                          reply=mc_plus.digest(history[1].text))
        notes.add_finding("Ada/b.jpg", "Ada", "the sail is torn", word="@image.3",
                          reply=mc_plus.digest(history[3].text))
        sent = notes.as_sent(found, history)

        assert "gold band with stars" not in words(sent)
        assert "[Looking closer at @image.3, you found:\nthe sail is torn]" in sent[4].text
        assert "the sail is torn" not in sent[2].text

    def test_another_thread_s_findings_stay_in_it(self, store):
        found = key()
        notes.add_finding("Ada/b.jpg", "Ada", "seen elsewhere", word="@image.9",
                          reply=mc_plus.digest("a reply of another thread"))
        sent = notes.as_sent(found, thread(found))

        assert "seen elsewhere" not in words(sent)

    def test_a_pending_one_waits_for_its_reply(self, store, monkeypatch):
        monkeypatch.setattr(notes, "_spatial_on", lambda: True)
        found = key()
        notes.add_finding("Ada/b.jpg", "Ada", "pose of one person", word="@image.3",
                          tool="pose", spatial={"id": "p1", "short": "a pose"}, pending=True)
        sent = notes.as_sent(found, thread(found))

        assert "pose of one person" not in words(sent)

    def test_a_spatial_one_is_left_out_while_the_switch_is_off(self, store, monkeypatch):
        monkeypatch.setattr(notes, "_spatial_on", lambda: False)
        found = key()
        history = thread(found)
        notes.add_finding("Ada/b.jpg", "Ada", "pose of one person", word="@image.3",
                          tool="pose", spatial={"id": "p1", "short": "a pose"},
                          reply=mc_plus.digest(history[3].text))
        sent = notes.as_sent(found, history)

        assert "pose of one person" not in words(sent)

    def test_under_every_picture_they_still_go_only_in_play(self, store):
        """And the picture is its number there too: a Conversation+ thread shows a
        picture only with its message, whatever its choice (2026-12-19)."""
        found = key()
        history = thread(found)
        notes.add_finding("Ada/a.jpg", "Ada", "gold band with stars", word="@image.1",
                          reply=mc_plus.digest(history[1].text))
        sent = notes.as_sent(found, history, once=False)

        assert sent[0].text.startswith("[@image.1 was shown here]")
        assert not sent[0].image_path
        assert "gold band with stars" not in words(sent)


class TestTheCache:
    def test_the_prompt_before_the_message_is_the_one_the_last_reply_left(self, store):
        """What the thread is read ahead as after a reply (``spent``) is what the next
        message's prompt begins with: only its tail is new to llama-server."""
        found = key()
        note_all()
        history = thread(found)
        ahead = notes.as_sent(found, history[:4], spent=True)
        sent = notes.as_sent(found, history)

        assert [m.text for m in sent[:4]] == [m.text for m in ahead]
        assert "What you noted of" not in words(ahead)


class TestTheLookup:
    def test_answers_the_note_and_this_thread_s_findings(self, store):
        found = key()
        history = thread(found)
        notes.save_note("Ada/a.jpg", "Ada", "a man in a red hat")
        notes.add_finding("Ada/a.jpg", "Ada", "gold band with stars", word="@image.1",
                          reply=mc_plus.digest(history[1].text))

        assert notes.looked_up(found, history, "@image.1", "Ada") == (
            "[What you noted of @image.1:\na man in a red hat]\n"
            "[Looking closer at @image.1, you found:\ngold band with stars]")

    def test_finds_a_made_picture_kept_again_as_yours(self, store):
        found = key()
        thread(found)
        mc_plus.alias(found, "image", "Ada/kept-again.jpg", 4)
        notes.save_note("Ada/kept-again.jpg", "Ada", "a grey cat on a wall")

        assert "a grey cat on a wall" in notes.looked_up(found, [], "@image.4", "Ada")

    @pytest.mark.parametrize("word, said", [
        ("@image.3", "[You kept no note of @image.3.]"),
        ("@image.40", "[There is no @image.40 in this conversation.]")])
    def test_says_when_there_is_nothing(self, store, word, said):
        found = key()
        assert notes.looked_up(found, thread(found), word, "Ada") == said

    @pytest.mark.parametrize("tag", ['<notes of="@image.7"/>', "<notes of='@image.7' />",
                                     "<NOTES of=@image.7>", '<notes of=“@image.7”/>'])
    def test_its_tag_is_read_as_written(self, tag):
        assert notes.LOOKUP.search(f"so {tag} then").group(1).lower() == "@image.7"

    def test_the_page_is_given_only_more_and_never_the_tag(self):
        written = ('Let me look. <notes of="@image.12"/></notes> It was brown < 3, '
                   '<macro name="x">p</macro> <notes')
        before = ""
        for end in range(len(written) + 1):
            now = notes.shown_so_far(written[:end])
            assert now.startswith(before)
            assert "<notes" not in now and "</notes" not in now
            before = now
        assert notes.without_lookups(written) == (
            'Let me look. It was brown < 3, <macro name="x">p</macro> <notes')

    def test_the_system_note_says_how(self, store):
        note = mc_plus.plus_note(key())

        assert '<notes of="@image.N"/>' in note
        assert mc_plus.LOOKUP_LINE in note

    def test_a_plain_thread_has_no_such_note(self, store):
        assert mc_plus.plus_note(key(on=False)) == ""


class Model:
    """The language model: each reply's pieces in turn; a note asked of it, answered, and
    Conversation+'s check told there is nothing to make."""

    def __init__(self, monkeypatch, *replies, notes=None):
        self.asked = []
        self.replies = list(replies)
        self.notes = list(notes or ())
        monkeypatch.setattr(sessions, "conversation", self.answer)

    def answer(self, request, cancel):
        self.asked.append(request)
        name = ((request.fields or {}).get("response_format") or {}).get(
            "json_schema", {}).get("name")
        if name == "picture_notes":
            count = request.fields["response_format"]["json_schema"]["schema"][
                "properties"]["notes"]["minItems"]
            said = self.notes.pop(0) if self.notes else "a red hat"
            text = json.dumps({"notes": [said] * count})
            return iter([sessions.Event(sessions.CHUNK, text), sessions.Event(sessions.DONE, text)])
        if request.fields:
            # Conversation+'s check: nothing to make.
            text = json.dumps({"make": False})
            return iter([sessions.Event(sessions.CHUNK, text), sessions.Event(sessions.DONE, text)])
        pieces = self.replies.pop(0) if self.replies else ["Fine."]
        whole = "".join(pieces)
        return iter([sessions.Event(sessions.CHUNK, piece) for piece in pieces]
                    + [sessions.Event(sessions.DONE, whole)])

    def written(self):
        return [request for request in self.asked if not request.fields]


def plus_thread(chats):
    conversation = chats.new("Ada")
    chats.save(conversation)
    mc_plus.set_state(store_module.Key(character="Ada", thread_id=conversation.identifier),
                      on=True)
    return conversation


def last_reply(chats, conversation) -> str:
    found = chats.load("Ada", conversation.identifier)
    return [message.text for message in found.messages if message.role == ASSISTANT][-1]


class TestThroughTheService:
    def test_a_lookup_pauses_the_reply_and_it_goes_on_with_the_notes(self, chats, monkeypatch):
        conversation = plus_thread(chats)
        published = []
        real = ops._publish

        def publish(operation, kind, **fields):
            published.append(str(fields.get("text") or ""))
            return real(operation, kind, **fields)

        monkeypatch.setattr(ops, "_publish", publish)
        model = Model(monkeypatch, ["I see it."], ["Fine."], ["Fine."],
                      ["Let me check. <no", 'tes of="@image.1"/> and then I made', " this up"],
                      [" It had a red hat."], notes=["a red hat", "a blue boat"])
        send(conversation, "look", "l-1", attachment=png())
        # Your last attachments are always in play (2026-12-19): another one puts @image.1
        # out of it.
        send(conversation, "and this", "l-2", attachment=png((20, 60, 220)))
        send(conversation, "nice", "l-3")
        send(conversation, "what was in the first one?", "l-4")

        first, then = model.written()[-2:]
        assert "a red hat" not in json.dumps(first.messages), "@image.1 is not in play"
        assert "a blue boat" in json.dumps(first.messages), "your last attachment is"
        assert then.prefilled and then.thinking == {}
        prefill = then.messages[-1]
        assert prefill["role"] == "assistant"
        assert prefill["content"] == ('Let me check. <notes of="@image.1"/>\n'
                                      "[What you noted of @image.1:\na red hat]\n")
        assert last_reply(chats, conversation) == "Let me check. It had a red hat."
        assert not [text for text in published if "<no" in text or "made this up" in text]

    def test_at_most_so_many_and_the_rest_taken_out(self, chats, monkeypatch):
        monkeypatch.setattr(ops, "MAX_LOOKUPS", 2)
        conversation = plus_thread(chats)
        tag = '<notes of="@image.1"/>'
        model = Model(monkeypatch, ["Seen."], [f"a {tag}"], [f" b {tag}"], [f" c {tag} d"])
        send(conversation, "look", "m-1", attachment=png())
        send(conversation, "tell me", "m-2")

        assert len(model.written()) == 4
        assert last_reply(chats, conversation) == "a b c d"

    def test_in_a_plain_thread_it_is_words(self, chats, monkeypatch):
        conversation = chats.new("Ada")
        chats.save(conversation)
        Model(monkeypatch, ['so <notes of="@image.1"/> there'])
        send(conversation, "hello", "n-1")

        assert last_reply(chats, conversation) == 'so <notes of="@image.1"/> there'
