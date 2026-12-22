"""Macro notes in the system prompt, each macro's reference only while it is in use, and
BBox's rules with the message (2026-12-22).

The user, of a token bar whose Instructions were most of the prompt: "Just like how
images have notes, i expected macro to have notes. Just a high level of what it is (model
type, image, edit, or video) etc, then the greater detail could be pulled from the
reference only when we need to create content"; "The macro notes should not be written by
the LLM, it just needs to be extracted content from the full macro"; "if i mention
macro(s) or attach an image(s) created by a macro, I'd like its full content handed to
the LLM before it replies"; of BBox, "can we make the model aware before a reply but not
at the top of the cache?". These hold:

- a macro's note is taken from the macro as saved -- its name, what it makes, its model,
  its About, a fixed prompt, how many pictures an edit reads, a first frame's picture --
  and never its guide, settings, sizes or LoRAs;
- a macro whose picture or video is in play -- the message's own, your last attachments,
  the last exchange's -- has its reference go with the message, once, and a call of it in
  the reply is not given it again;
- BBox's rules go with the message being answered, on, or off in a thread that wrote
  layouts; the system prompt is the same whatever BBox says;
- the editor shows a macro's note, and the page is given what it is built from.
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_layout
import mc_plus_macros as macros
from prompt_master.chat.history import ASSISTANT, USER, Message
from test_plus_chosen_guides import GUIDE_MARK, WIRE_MARK, Model
from test_plus_conversation import (chats, current, key_of, macro, plus, send, store,  # noqa: F401
                                    thread)

MADE = "plus:j0123456789abcdef:1"
"""A picture a macro made, as a thread records it."""


@pytest.fixture
def made_by(monkeypatch):
    """``made_by(macro_name)``: the job of :data:`MADE` says that macro made it, with a
    prompt; every other job is read as it is."""
    real = jobs.get
    said = {}

    def get(job_id):
        if job_id == MADE.split(":")[1] and said.get("macro"):
            return {"macro": said["macro"], "prompt": "a grey cat on a sofa"}
        return real(job_id)

    monkeypatch.setattr(jobs, "get", get)

    def choose(name):
        said["macro"] = name

    return choose


def you(text, picture=""):
    return Message(role=USER, versions=[text], image_path=picture)


def reply(text):
    return Message(role=ASSISTANT, versions=[text])


class TestAMacrosNote:
    def test_is_taken_from_the_macro_as_it_is_saved(self):
        record = macro("krea.cat", label="Cats  on\nsofas", guide="SECRET GUIDE",
                       loras=[{"name": "fur", "multiplier": 0.8}])
        note = mc_plus.macro_note(record)
        assert note == '@krea.cat: new image, Krea 2, "Cats on sofas"'
        assert "SECRET" not in note and "fur" not in note

    def test_every_kind_says_what_it_makes(self):
        assert mc_plus.macro_note(macro("moss.fix", target="img2img", family="moss", kind="edit")) \
            == "@moss.fix: image edit, MOSS-Image, up to 4 pictures"
        walk = macros.create(target="wangp", family="ltx23", kind="video", name="ltx.walk",
                             settings={"snapshot": {}})
        assert mc_plus.macro_note(walk) == "@ltx.walk: new video, LTX 2.3"

    def test_the_editor_is_given_it_and_what_it_is_built_from(self):
        record = macro("moss.fix", target="img2img", family="moss", kind="edit", label="Fixes")
        shown = macros.public(record)
        assert shown["note"] == '@moss.fix: image edit, MOSS-Image, "Fixes", up to 4 pictures'
        assert shown["note_words"] == {"family": "MOSS-Image", "kinds": macros.KIND_WORDS,
                                       "limit": 4}

    def test_the_editor_draws_it_from_the_form(self):
        from pathlib import Path

        script = (Path(__file__).resolve().parent.parent / "javascript"
                  / "forge_assistant_plus.js").read_text(encoding="utf-8")
        assert "function noteOf(model, after, fields)" in script
        assert "noteOf(model, aboutRow, {name, label, kind, writes, fixed});" in script
        # Never a box to type in: the note is the macro's, never written by anyone.
        body = script[script.index("function noteOf("):script.index("function macroForm(")]
        assert "textarea" not in body and '"input"' not in body.replace('addEventListener("input"', "")
        assert "No About yet" in body


class TestInUse:
    def test_a_picture_it_made_that_your_message_carries_brings_its_reference(self, plus, made_by):
        key = key_of(plus)
        macro("krea.cat", guide="Describe the cat.")
        made_by("krea.cat")
        mc_plus.number_pictures(key, [MADE])
        found = mc_plus.decide(key, [you("make it night", MADE)], "send")
        assert found["guided"] == ["krea.cat"] and found["named"] == []
        assert GUIDE_MARK in found["guides"] and "Describe the cat." in found["guides"]
        # Still the model's choice whether to call it: nothing named, nothing called for it.
        assert found["check"] is True

    def test_what_the_last_reply_made_brings_its_reference(self, plus, made_by):
        key = key_of(plus)
        macro("krea.cat", guide="Describe the cat.")
        made_by("krea.cat")
        mc_plus.number_pictures(key, [MADE])
        history = [you("a cat"),
                   reply('Here.\n<macro name="krea.cat">a cat</macro>\n[@image.1 made by @krea.cat]'),
                   you("nicer, and bigger")]
        found = mc_plus.decide(key, history, "send")
        assert found["guided"] == ["krea.cat"]
        assert found["guides"].count(GUIDE_MARK) == 1

    def test_named_and_in_use_it_comes_once(self, plus, made_by):
        key = key_of(plus)
        macro("krea.cat")
        made_by("krea.cat")
        mc_plus.number_pictures(key, [MADE])
        found = mc_plus.decide(key, [you("@krea.cat again, night", MADE)], "send")
        assert found["named"] == ["krea.cat"] and found["guided"] == ["krea.cat"]
        assert found["guides"].count(GUIDE_MARK) == 1

    def test_one_named_and_another_in_use_both_come(self, plus, made_by):
        key = key_of(plus)
        macro("krea.cat")
        macro("moss.fix", target="img2img", family="moss", kind="edit", guide="Say the change.")
        made_by("krea.cat")
        mc_plus.number_pictures(key, [MADE])
        found = mc_plus.decide(key, [you("@moss.fix make it night", MADE)], "send")
        assert found["guided"] == ["moss.fix", "krea.cat"]
        assert "[How to prompt @moss.fix" in found["guides"] and GUIDE_MARK in found["guides"]
        # Only the one named is the user's call: the other is the model's to use or not.
        assert found["named"] == ["moss.fix"]

    def test_none_for_a_fixed_prompt_a_macro_gone_or_a_picture_of_yours(self, plus, made_by):
        key = key_of(plus)
        macro("krea.fixed", prompt={"mode": macros.FIXED, "text": "a red barn"})
        made_by("krea.fixed")
        mc_plus.number_pictures(key, [MADE, "Ada/mine.png"])
        assert mc_plus.in_use(key, [you("again", MADE)]) == []
        made_by("krea.gone")
        assert mc_plus.in_use(key, [you("again", MADE)]) == []
        assert mc_plus.in_use(key, [you("again", "Ada/mine.png")]) == []
        assert mc_plus.in_use(key, [reply("hi")]) == []

    def test_its_settings_values_are_still_sent_only_when_asked(self, plus, made_by):
        key = key_of(plus)
        macro("krea.cat", sheet=[{"key": "steps", "name": "Steps", "value": 12, "type": "int"}],
              editable=["steps"])
        made_by("krea.cat")
        mc_plus.number_pictures(key, [MADE])
        plain = mc_plus.decide(key, [you("make it night", MADE)], "send")["guides"]
        assert "You may change its steps" in plain and "steps=12" not in plain
        asked = mc_plus.decide(key, [you("how many steps was that?", MADE)], "send")["guides"]
        assert "steps=12" in asked


class TestTheReplyIsNotGivenItAgain:
    def test_a_call_of_a_macro_in_use_goes_on_without_a_pause(self, plus, made_by, monkeypatch,
                                                               chats):
        key = key_of(plus)
        macro("krea.cat")
        made_by("krea.cat")
        mc_plus.number_pictures(key, [MADE])
        conversation = current(plus)
        conversation.append(USER, "a cat")
        conversation.append(ASSISTANT, 'Here.\n<macro name="krea.cat">a cat</macro>\n'
                                       "[@image.1 made by @krea.cat]")
        chats.save(conversation)
        model = Model(monkeypatch, ['Again.\n<macro name="krea.cat">a nicer cat</macro>'])
        send(plus, "nicer please")
        (only,) = model.replies
        asked = only.messages[-1]
        assert asked["role"] == "user"
        assert GUIDE_MARK in str(asked["content"])
        assert WIRE_MARK not in str(only.messages)

    def test_the_names_it_skips(self):
        assert ops._guided({"named": ["a.b"], "guided": ["c.d"]}) == ["a.b", "c.d"]
        assert ops._guided({}) == []


class TestBBoxWithTheMessage:
    def test_on_its_rules_and_its_macros_go_with_the_message(self, plus):
        key = key_of(plus)
        macro("krea.cat")
        mc_plus.set_state(key, bbox=True)
        rules = mc_plus.message_rules(key, you("a box for the basketball"), True)
        assert rules[0] == mc_plus_layout.NOTE + "\nThe macros that take a layout: @krea.cat."

    def test_a_named_macros_reference_says_its_prompt_is_a_layout(self, plus):
        key = key_of(plus)
        macro("krea.cat")
        mc_plus.set_state(key, bbox=True)
        found = mc_plus.decide(key, [you("@krea.cat a knight")], "send")
        assert mc_plus_layout.LAYOUT_REMINDER in found["guides"]
        mc_plus.set_state(key, bbox=False)
        found = mc_plus.decide(key, [you("@krea.cat a knight")], "send")
        assert mc_plus_layout.LAYOUT_REMINDER not in found["guides"]

    def test_off_with_no_layout_macro_says_nothing(self, plus):
        key = key_of(plus)
        macro("ltx.walk", target="wangp", family="ltx23", kind="video")
        history = [you("go"), reply('<macro name="ltx.walk">{"caption": "x"}</macro>'), you("again")]
        assert mc_plus.message_rules(key, history[-1], False, history=history) == []

    def test_a_continued_reply_has_them_with_the_message_it_answers(self, plus):
        key = key_of(plus)
        macro("krea.cat")
        mc_plus.set_state(key, bbox=True)
        found = mc_plus.decide(key, [you("a knight"), reply("Here")], "continue")
        assert found["guides"].startswith(mc_plus_layout.NOTE)

    def test_the_system_prompt_is_the_same_on_or_off(self, plus):
        key = key_of(plus)
        macro("krea.cat")
        before = mc_plus.plus_note(key)
        mc_plus.set_state(key, bbox=True)
        assert mc_plus.plus_note(key) == before
        assert "[Layouts]" not in before


class TestTheSystemPromptIsSmaller:
    def test_a_macro_costs_a_line(self, plus):
        key = key_of(plus)
        for index in range(10):
            macro(f"krea.k{index}", sheet=[{"key": "steps", "name": "Steps", "value": 12,
                                            "type": "int"}],
                  editable=["size", "seed", "steps"], label="A portrait macro")
        note = mc_plus.plus_note(key)
        listed = [line for line in note.splitlines() if line.startswith("- @krea.k")]
        assert len(listed) == 10
        assert all(len(line) < 80 for line in listed)
