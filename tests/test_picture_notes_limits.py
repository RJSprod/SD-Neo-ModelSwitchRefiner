"""A note's 5,000 tokens, a layout kept whole, and one picture's copies read as one.

The user, 2026-12-19, after the summary of what each kind of picture note holds: "Let's
move the token limit for notes to 5,000. Fix both then PR and merge." The two were:

- a layout of two people or more (2,328 characters for two) was cut at a finding's 2,000
  characters, leaving JSON no one could read in the note;
- a picture a macro made and you named later is kept again as yours, under a record of
  its own with the same ``@image.N``: the made one's note was read and nothing kept under
  your copy -- its own note, every deep look's finding -- and a second note was written
  for it.

These hold: one limit of 5,000 tokens (17,500 characters) for a note and every finding,
and for what the character may write when asked for its notes; a layout too long for it
kept as JSON, its descriptions shortened, every box there; every copy of a picture read
as one note, wherever a note is read; and no second note asked for a picture one copy
already has a note of, while a picture with only a deep look's findings still gets its
first.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_store as store_module
import mc_llm_deep_vision as deep
import mc_llm_media
import mc_llm_picture_notes as notes
import mc_plus
import mc_plus_layout as layout_module
from prompt_master.chat.history import ASSISTANT, USER, Message
from test_llm_picture_notes import Model
from test_llm_thread_pictures import (  # noqa: F401  (fixtures)
    chats, png, send, store, texts_sent)

pytestmark = pytest.mark.pictures_as_shipped

MADE = "plus:j0123456789abcdef:1"
NAMED = "Ada/kept-again.jpg"
CAPTION = "a woman in a long red coat standing beside the lamp post, holding an umbrella "


def key(thread="t1", on=True):
    found = store_module.Key(character="Ada", thread_id=thread)
    mc_plus.set_state(found, on=on)
    return found


def made_and_named(found) -> list:
    """A reply that made ``@image.1``; your next message names it, which keeps it again
    as yours under :data:`NAMED`; then the message being answered."""
    mc_plus.number_pictures(found, [MADE])
    mc_plus.alias(found, "image", NAMED, 1)
    return [Message(role=USER, versions=["a cat please"]),
            Message(role=ASSISTANT, versions=[
                'Here.\n<macro name="krea.x">a cat</macro>\n[@image.1 made by @krea.x]']),
            Message(role=USER, versions=["@image.1 look closer"], image_path=NAMED),
            Message(role=ASSISTANT, versions=["Its collar has a bell."]),
            Message(role=USER, versions=["and the bell?"])]


def a_layout(people: int, caption: str = CAPTION, parts=layout_module.PARTS) -> dict:
    items = []
    for person in range(1, people + 1):
        for part in (None,) + tuple(parts):
            item = {"label": "character", "caption": caption, "box": [0.1, 0.1, 0.4, 0.9],
                    "person": person}
            if part:
                item["part"] = part
            items.append(item)
    return {"caption": caption, "background": caption, "items": items}


class TestTheLimit:
    def test_a_note_and_every_finding_hold_5000_tokens(self):
        assert notes.NOTE_TOKENS_MOST == 5_000
        assert notes.MAX_NOTE == notes.MAX_FINDING == notes.MAX_SPATIAL_FINDING == 17_500
        assert notes.MAX_NOTE == int(notes.NOTE_TOKENS_MOST * notes.CHARS_PER_TOKEN)
        assert {notes.finding_limit(tool) for tool in ("zoom", "layout", "pose", "depth")} \
            == {17_500}

    def test_the_notes_are_asked_for_in_5000_tokens(self, store):
        operation = SimpleNamespace(request=SimpleNamespace(
            messages=[{"role": "user", "content": "look"}], needs_vision=True,
            needs_video=False, thinking={}, conversation=None))
        request = ops._note_request(operation, "I see.", 2)

        assert notes.NOTE_TOKENS == 5_000
        assert request.max_tokens == 5_000

    def test_a_long_note_is_kept_to_the_limit_and_no_further(self, store):
        long = "word " * 5_000
        notes.save_note("Ada/a.jpg", "Ada", long)
        kept = notes.find("Ada/a.jpg", "Ada")["note"]

        assert 17_000 < len(kept) <= 17_500

    def test_a_long_finding_of_any_tool_is_kept_to_the_same_limit(self, store):
        long = "m1.0 d=.18 " * 2_000
        notes.add_finding("Ada/a.jpg", "Ada", long, tool="zoom", reply="r1")
        notes.add_finding("Ada/a.jpg", "Ada", long, tool="depth", reply="r1",
                          spatial={"id": "m1", "short": "Depth d1"})
        kept = [len(f["text"]) for f in notes.find("Ada/a.jpg", "Ada")["findings"]]

        assert kept == [17_500, 17_500]


class TestALayout:
    def test_of_two_people_is_kept_whole(self, store):
        layout = a_layout(2)
        text = "Layout: " + json.dumps(layout, ensure_ascii=False)
        assert 2_000 < len(text) < 17_500
        notes.add_finding("Ada/a.jpg", "Ada", text, tool="layout", reply="r1")
        kept = notes.find("Ada/a.jpg", "Ada")["findings"][0]["text"]

        assert kept == text
        assert json.loads(kept[len("Layout: "):]) == layout

    def test_too_long_for_the_note_is_kept_as_json_every_box_there(self, store):
        layout = a_layout(3, CAPTION * 20)
        layout["items"].append({"label": "text", "caption": CAPTION * 20,
                                "text": "OPEN ALL NIGHT", "box": [0.6, 0.1, 0.9, 0.2]})
        text = "Layout: " + json.dumps(layout, ensure_ascii=False)
        assert len(text) > 17_500
        notes.add_finding("Ada/a.jpg", "Ada", text, tool="layout", reply="r1")
        kept = notes.find("Ada/a.jpg", "Ada")["findings"][0]["text"]
        read = json.loads(kept[len("Layout: "):])

        assert len(kept) <= 17_500
        assert len(read["items"]) == len(layout["items"])
        assert [item["box"] for item in read["items"]] == [item["box"] for item in layout["items"]]
        assert all(item["caption"].endswith("…") for item in read["items"])
        assert read["items"][-1]["text"] == "OPEN ALL NIGHT"
        assert read["items"][0]["caption"].startswith(CAPTION.strip()[:40])

    def test_the_finding_deep_vision_makes_fits_and_reads(self):
        layout = a_layout(3, CAPTION * 20)
        made = deep.layout_finding(layout)
        read = json.loads(made[len(deep.LAYOUT_LEAD):])

        assert made.startswith("Layout: {")
        assert len(made) <= notes.finding_limit(deep.LAYOUT)
        assert len(read["items"]) == len(layout["items"])
        assert deep.layout_words(layout) == json.dumps(layout, ensure_ascii=False)

    def test_one_that_fits_is_left_as_it_is(self):
        layout = a_layout(1)
        assert layout_module.fitted_words(layout, 17_500) == json.dumps(layout,
                                                                        ensure_ascii=False)

    def test_shortened_after_a_whole_word(self):
        assert layout_module._shortened("a long red coat", 9) == "a long…"
        assert layout_module._shortened("a long red coat", 40) == "a long red coat"
        assert layout_module._shortened("abcdefghij", 5) == "abcd…"
        assert layout_module._shortened("a long red coat", 1) == ""

    def test_boxes_are_left_out_only_when_no_description_would_do(self):
        layout = a_layout(3)
        fitted = json.loads(layout_module.fitted_words(layout, 600))

        assert 0 < len(fitted["items"]) < len(layout["items"])
        assert fitted["items"] == [dict(item, caption="") for item in
                                   layout["items"][:len(fitted["items"])]]
        assert layout_module.fitted_words(layout, 10) == ""

    def test_a_layout_finding_that_is_not_json_is_cut_as_any_finding(self, store):
        notes.add_finding("Ada/a.jpg", "Ada", "Layout: " + "x" * 20_000, tool="layout",
                          reply="r1")
        assert len(notes.find("Ada/a.jpg", "Ada")["findings"][0]["text"]) == 17_500


class TestOnePictureSeveralCopies:
    def test_the_note_is_the_first_written_and_the_findings_every_copy_s(self, store):
        notes.save_note(MADE, "Ada", "a grey cat on a wall")
        notes.add_finding(NAMED, "Ada", "a bell on the collar", word="@image.1", reply="r1")
        notes.save_note(NAMED, "Ada", "a cat, written again")
        notes.add_finding(NAMED, "Ada", "the bell is brass", word="@image.1", reply="r2")
        entry = notes.entry_of([MADE, NAMED], "Ada")

        assert entry["note"] == "a grey cat on a wall"
        assert [f["text"] for f in entry["findings"]] == ["a bell on the collar",
                                                          "the bell is brass"]
        assert notes.entry_of([NAMED, MADE], "Ada")["note"] == "a grey cat on a wall"

    def test_an_edited_note_wins(self, store):
        notes.save_note(MADE, "Ada", "a grey cat on a wall")
        named = notes.save_note(NAMED, "Ada", "a cat")
        notes.edit(named["id"], "a grey cat with a brass bell")

        assert notes.entry_of([MADE, NAMED], "Ada")["note"] == "a grey cat with a brass bell"

    def test_one_copy_is_read_as_it_is(self, store):
        notes.save_note(MADE, "Ada", "a grey cat on a wall")

        assert notes.entry_of([MADE, NAMED], "Ada") == notes.find(MADE, "Ada")
        assert notes.entry_of([NAMED], "Ada") is None

    def test_the_copies_of_a_record_are_its_number_s(self, store):
        found = key()
        made_and_named(found)

        assert mc_llm_media.copies(found, MADE) == [MADE, NAMED]
        assert mc_llm_media.copies(found, NAMED) == [MADE, NAMED]
        assert mc_llm_media.copies(found, "Ada/never.jpg") == ["Ada/never.jpg"]
        assert "Ada/never.jpg" not in mc_plus.state(found)["pictures"]

    def test_in_play_it_carries_the_made_note_and_your_copy_s_findings(self, store):
        found = key()
        history = made_and_named(found)
        notes.save_note(MADE, "Ada", "a grey cat on a wall")
        notes.add_finding(NAMED, "Ada", "a brass bell on the collar", word="@image.1",
                          reply=mc_plus.digest(history[3].text))
        history[4] = Message(role=USER, versions=["and the bell?"], image_path=NAMED)
        sent = notes.as_sent(found, history)

        assert "[What you noted of @image.1:\na grey cat on a wall]" in sent[4].text
        assert ("[Looking closer at @image.1, you found:\na brass bell on the collar]"
                in sent[4].text)
        assert sent[4].text.count("What you noted of @image.1") == 1

    def test_a_lookup_reads_every_copy(self, store):
        found = key()
        history = made_and_named(found)
        notes.save_note(MADE, "Ada", "a grey cat on a wall")
        notes.add_finding(NAMED, "Ada", "a brass bell on the collar", word="@image.1",
                          reply=mc_plus.digest(history[3].text))

        assert notes.looked_up(found, history, "@image.1", "Ada") == (
            "[What you noted of @image.1:\na grey cat on a wall]\n"
            "[Looking closer at @image.1, you found:\na brass bell on the collar]")

    def test_a_deep_look_is_given_the_note_of_either_copy(self, store, monkeypatch):
        found = key()
        history = made_and_named(found)
        notes.save_note(MADE, "Ada", "a grey cat on a wall")
        monkeypatch.setattr(deep.Candidate, "file", lambda self: "a file")
        candidates = deep.candidates(found, history, history[2])

        assert [c.note for c in candidates] == ["a grey cat on a wall"]


def answered(found, record) -> tuple:
    """An operation whose reply saw ``record`` in the message it answered."""
    operation = SimpleNamespace(key=found, request=SimpleNamespace(needs_vision=True))
    plan = {"history": [Message(role=USER, versions=["look"], image_path=record,
                                image_name="cat.png")]}
    return operation, plan


class TestTheFirstNote:
    def test_is_not_asked_for_a_picture_another_copy_has_a_note_of(self, store):
        found = key()
        made_and_named(found)
        notes.save_note(MADE, "Ada", "a grey cat on a wall")

        assert ops._pictures_to_note(*answered(found, NAMED)) == []

    def test_is_asked_for_a_picture_with_only_a_deep_look_s_findings(self, store):
        found = key()
        made_and_named(found)
        notes.add_finding(NAMED, "Ada", "a brass bell", word="@image.1", reply="r1")

        assert ops._pictures_to_note(*answered(found, NAMED)) == [(NAMED, "cat.png")]

    def test_a_plain_thread_is_numbered_by_nothing(self, store):
        found = key(on=False)
        notes.save_note("Ada/a.jpg", "Ada", "a red hat")

        assert ops._pictures_to_note(*answered(found, "Ada/a.jpg")) == []
        assert ops._pictures_to_note(*answered(found, "Ada/b.jpg")) == [("Ada/b.jpg",
                                                                          "cat.png")]
        assert mc_plus.state(found)["pictures"] == {}


class TestThroughTheService:
    def test_a_picture_attached_with_a_deep_look_still_gets_its_first_note(
            self, chats, monkeypatch):
        """``_keep_findings`` keeps the look's findings before the notes are asked for,
        which made an entry with no note; before 2026-12-19 that was read as a note, and
        the picture was never noted."""
        monkeypatch.setattr(deep, "budget", lambda place=None: 2)
        conversation = chats.new("Ada")
        chats.save(conversation)
        mc_plus.set_state(store_module.Key(character="Ada",
                                           thread_id=conversation.identifier), on=True)
        model = Model(monkeypatch, note_words=["a red square"], plans=[
            {"saw": "", "next": "zoom", "picture": 1, "box": [400, 0, 1000, 500]},
            {"saw": "a gold band with stars", "next": "answer"}])
        send(conversation, "@deepvision what is on the hat?", "d-1", attachment=png())

        entry = notes.listing("Ada")[0]
        assert [finding["text"] for finding in entry["findings"]] == ["a gold band with stars"]
        assert entry["note"] == "a red square"
        assert [r for r in model.asked
                if ((r.fields or {}).get("response_format") or {}).get(
                    "json_schema", {}).get("name") == "picture_notes"]
