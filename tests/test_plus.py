"""Conversation+'s threads and its text protocol (docs/28-conversation-plus.md).

A thread's switches (on, Ask first, a pinned macro) and its pictures' numbers;
what the model is told -- the four kinds of request and the macros for each, at
the end of the system prompt and never a guide there (its cache); the guides
that go with a message that names a macro; a call as the model writes it; the
line a job's result leaves in its reply; and a reply read aloud without its
calls.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it
from mc_log_privacy import unmacro

import types

import pytest

import mc_llm_paths
import mc_plus
import mc_plus_macros as macros
import mc_plus_size
from mc_llm_conversation_store import Key
from prompt_master.chat.history import Message

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k"}


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def key():
    return Key(character="Ada", thread_id="t1")


@pytest.fixture
def plus(key):
    mc_plus.set_state(key, on=True)
    return key


def macro(name, target="txt2img", family="krea2", kind="image", **fields):
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(SETTINGS), **fields)


def message(role, text, image_path=""):
    # The thread's own message: its text is a property over its versions, and a
    # copy that shared them would write the label into the thread.
    return Message(role=role, versions=[text], image_path=image_path)


class TestTheThreadsSwitches:
    def test_a_thread_starts_off(self, key):
        assert mc_plus.state(key)["on"] is False
        assert mc_plus.is_plus(key) is False

    def test_on_ask_first_and_a_pin_are_the_threads_own(self, key):
        macro("krea.cat")
        mc_plus.set_state(key, on=True, ask_first=True, pin="@Krea.Cat")
        found = mc_plus.state(key)
        assert (found["on"], found["ask_first"], found["pin"]) == (True, True, "krea.cat")
        other = Key(character="Ada", thread_id="t2")
        assert mc_plus.state(other)["on"] is False
        mc_plus.number_pictures(other, ["a.jpg"])
        mc_plus.set_state(Key(character="Ada", thread_id="t4"), on=True)
        mc_plus.set_state(Key(character="Ada", thread_id="t4"), on=False)
        assert mc_plus.threads_of("Ada") == ["t1"]
        assert mc_plus.threads_of("Bea") == []

    def test_a_pin_names_a_macro_there_is(self, key):
        with pytest.raises(ValueError, match="no macro"):
            mc_plus.set_state(key, pin="nothing")
        mc_plus.set_state(key, on=True, pin="")
        assert mc_plus.state(key)["pin"] == ""

    def test_a_branch_keeps_its_threads_and_a_deleted_thread_forgets(self, key):
        mc_plus.set_state(key, on=True)
        mc_plus.number_pictures(key, ["a.jpg"])
        branch = Key(character="Ada", thread_id="t3")
        mc_plus.carry(key, branch)
        assert mc_plus.state(branch)["on"] is True
        assert mc_plus.state(branch)["pictures"] == {"a.jpg": 1}
        mc_plus.forget(key)
        assert mc_plus.state(key)["on"] is False
        assert mc_plus.state(branch)["on"] is True


class TestPictureNumbers:
    def test_pictures_are_numbered_in_order_and_keep_their_numbers(self, key):
        assert mc_plus.number_pictures(key, ["a", "b"]) == {"a": 1, "b": 2}
        assert mc_plus.number_pictures(key, ["c", "a"]) == {"c": 3, "a": 1}
        assert mc_plus.picture_record(key, 2) == "b"
        assert mc_plus.picture_record(key, 9) == ""
        # Videos count on their own.
        assert mc_plus.number_videos(key, ["v"]) == {"v": 1}

    def test_the_model_reads_each_picture_of_yours_by_its_number(self, plus):
        history = [message("user", "look", "a.jpg"), message("assistant", "nice"),
                   message("user", "and this", "b.jpg"), message("user", "no picture")]
        shown = mc_plus.labelled(plus, history)
        assert [item.text for item in shown] == ["[@image.1] look", "nice", "[@image.2] and this",
                                                 "no picture"]
        # Copies: the thread's own messages are never changed.
        assert [item.text for item in history] == ["look", "nice", "and this", "no picture"]
        assert history[0].versions == ["look"] and shown[0] is not history[0]
        assert shown[1] is history[1]

    def test_a_plain_thread_is_read_as_it_is(self, key):
        history = [message("user", "look", "a.jpg")]
        assert mc_plus.labelled(key, history)[0].text == "look"
        assert mc_plus.state(key)["pictures"] == {}


class TestWhatIsSaid:
    def test_a_message_names_macros_there_are_once_each(self):
        macro("krea.cat")
        macro("krea.dog")
        text = "@krea.cat then @KREA.dog, again @krea.cat, not @nothing nor me@krea.cat or @image.2"
        assert mc_plus.mentions(text) == ["krea.cat", "krea.dog"]

    def test_an_address_is_not_a_name(self):
        macro("krea.cat")
        assert mc_plus.mentions("write to me@krea.cat or x.@krea.cat") == []

    def test_a_name_at_the_end_of_a_sentence_is_still_the_name(self):
        macro("krea.cat")
        assert mc_plus.mentions("Use @krea.cat.") == ["krea.cat"]

    def test_a_call_as_the_model_writes_it(self):
        text = ('Sure!\n<macro name="@Krea.Cat" picture="@image.3">  A grey cat  </macro>\n'
                '<macro name="ltx.move" first="@step.1" last="nonsense"/>')
        found = mc_plus.calls(text)
        assert [(call["name"], call["prompt"], call["inputs"], call["fixed"]) for call in found] == [
            ("krea.cat", "A grey cat", {"picture": "@image.3"}, False),
            ("ltx.move", "", {"first": "@step.1"}, True)]
        start, end = found[0]["span"]
        assert text[start:end].startswith("<macro") and text[start:end].endswith("</macro>")

    def test_every_call_a_reply_writes_is_read_in_order(self):
        # 2026-12-11: "I told the LLM to create me 5 images of a dog in different
        # environments, but it ran the image creation only for 4? ... I need it to run
        # however many i told it to!" -- the fifth and every later call used to be dropped.
        text = "\n".join(f'<macro name="m{n}">dog {n}</macro>' for n in range(12))
        found = mc_plus.calls(text)
        assert [(call["name"], call["prompt"]) for call in found] == [
            (f"m{n}", f"dog {n}") for n in range(12)]
        # Each where it was written, so each result goes after its own call.
        assert [text[call["span"][0]:call["span"][1]] for call in found] == text.split("\n")

    def test_a_call_without_a_name_is_no_call(self):
        assert mc_plus.calls('<macro picture="@image.1">x</macro>') == []


class TestWhatANameMeans:
    def test_a_name_its_id_or_the_name_cut_at_a_dot(self):
        record = macro("moss.image", family="moss")
        assert mc_plus.resolve("@Moss.Image")["id"] == record["id"]
        assert mc_plus.resolve(record["id"])["name"] == "moss.image"
        assert mc_plus.resolve("moss")["name"] == "moss.image"
        assert mc_plus.resolve("moss.")["name"] == "moss.image"
        # Cut anywhere but at a dot is another name.
        assert mc_plus.resolve("mos") is None
        assert mc_plus.mentions("make @moss a fox") == ["moss.image"]

    def test_a_short_name_two_macros_share_means_neither(self):
        macro("moss.image", family="moss")
        macro("moss.edit", target="img2img", family="moss", kind="edit")
        assert mc_plus.resolve("moss") is None
        assert mc_plus.mentions("@moss a fox") == []
        assert mc_plus.resolve("@image.2") is None and mc_plus.resolve("") is None

    def test_the_conversations_own_words_name_no_macro_saved_before_they_were_its(
            self, data):
        """``media`` was reserved on 2026-12-09, when ``@media`` came to list the
        thread's pictures and videos: a macro already saved under it names nothing."""
        import json

        record = macro("medias.mix", family="moss")
        stored = json.loads(macros.path().read_text(encoding="utf-8"))
        stored["macros"][0]["name"] = "media.mix"
        macros.path().write_text(json.dumps(stored), encoding="utf-8")
        assert macros.get(record["id"])["name"] == "media.mix"

        assert mc_plus.resolve("media") is None and mc_plus.resolve("@media.mix") is None
        assert mc_plus.mentions("what is in @media and @media.mix?") == []
        assert mc_plus.your_words("@media.mix a fox") == "@media.mix a fox"

    def test_your_words_without_the_macros_and_your_pictures_number(self):
        macro("moss.image", family="moss")
        assert mc_plus.your_words("[@image.3] @moss.image, a fox by @image.2 and @nobody") == \
            "a fox by @image.2 and @nobody"
        assert mc_plus.your_words("@moss.image") == ""
        assert mc_plus.your_words("a fox, by @moss") == "a fox, by"


class TestCallsAsModelsWriteThem:
    @pytest.mark.parametrize("attrs", ["name='krea.cat' picture='@image.1'",
                                       "name=\u201ckrea.cat\u201d picture=\u201c@image.1\u201d",
                                       "name=\u2018krea.cat\u2019 picture=\u2018@image.1\u2019",
                                       "name=krea.cat picture=@image.1"])
    def test_in_other_quotes_or_none(self, attrs):
        (found,) = mc_plus.calls(f"<macro {attrs}>a cat</macro>")
        assert (found["name"], found["prompt"], found["form"]) == ("krea.cat", "a cat", "quotes")
        assert found["inputs"] == {"picture": "@image.1"}

    def test_as_asked_is_its_own_form(self):
        (found,) = mc_plus.calls('<macro name="krea.cat" picture="@image.1">a cat</macro>')
        assert found["form"] == "macro"
        (fixed,) = mc_plus.calls("<macro name=krea.cat/>")
        assert (fixed["name"], fixed["fixed"], fixed["form"]) == ("krea.cat", True, "quotes")

    def test_with_its_prompt_in_an_attribute(self):
        (found,) = mc_plus.calls('<macro name="krea.cat" prompt="a cat"/>')
        assert (found["prompt"], found["fixed"], found["form"]) == ("a cat", False, "prompt")

    def test_the_last_call_left_open_ends_with_its_paragraph(self):
        text = 'Here: <macro name="krea.cat">a grey cat  \n\nEnjoy!'
        (found,) = mc_plus.calls(text)
        assert (found["prompt"], found["fixed"], found["form"]) == ("a grey cat", False, "open")
        assert text[slice(*found["span"])] == '<macro name="krea.cat">a grey cat'

    def test_a_call_left_open_ends_where_the_next_begins(self):
        first, second = mc_plus.calls('<macro name="a">x then <macro name="b">y</macro>')
        assert [(call["prompt"], call["form"]) for call in (first, second)] == \
            [("x then", "open"), ("y", "macro")]

    def test_a_tag_without_a_name_takes_nothing_from_the_next_call(self):
        (found,) = mc_plus.calls('<macro what>\n\n<macro name="b">y</macro>')
        assert (found["name"], found["prompt"]) == ("b", "y")

    def test_a_call_as_the_thread_keeps_it(self):
        assert mc_plus.written("a", "a <cat>", {"picture": "@image.2", "first": ""}) == \
            '<macro name="a" picture="@image.2">a \u2039cat\u203a</macro>'
        assert mc_plus.written("a", "  ") == '<macro name="a"/>'
        assert mc_plus.written("a", "words", fixed=True) == '<macro name="a"/>'


class TestAReplyAsItIsSaved:
    def test_calls_written_as_asked_are_left_as_they_are(self):
        macro("krea.cat")
        text = 'Sure.\n<macro name="@krea.cat">  a grey cat  </macro>\nEnjoy.'
        assert mc_plus.settle(text, mentioned=["krea.cat"]) == (text, mc_plus.calls(text), [])

    @pytest.mark.parametrize("text, wanted, said", [
        ("Sure! <macro name='moss.image'>A fox</macro> enjoy",
         'Sure! <macro name="moss.image">A fox</macro> enjoy', "written in other quotes"),
        ('Sure <macro name="moss">A fox</macro>', 'Sure <macro name="moss.image">A fox</macro>',
         "named @moss"),
        ('Here: <macro name="moss.image">A fox\n\nI hope you like it!',
         'Here: <macro name="moss.image">A fox</macro>\n\nI hope you like it!', "left open"),
        ('Here: <macro name="moss.image" prompt="A fox"/>',
         'Here: <macro name="moss.image">A fox</macro>', "with its prompt in an attribute"),
    ])
    def test_a_call_written_otherwise_is_written_as_asked(self, text, wanted, said):
        macro("moss.image", family="moss")
        settled, found, notes = mc_plus.settle(text)
        assert settled == wanted
        assert [(call["name"], call["prompt"]) for call in found] == [("moss.image", "A fox")]
        assert notes == [f"a call of @{TAG('moss.image')} {unmacro(said)} was written as asked"]

    @pytest.mark.parametrize("body", [
        '{"name": "moss.image", "arguments": {"prompt": "A fox in snow"}}',
        '{"name": "moss.image", "arguments": "{\\"prompt\\": \\"A fox in snow\\"}"}',
        '{"name": "macro", "arguments": {"name": "moss.image", "prompt": "A fox in snow"}}',
        "\n<function=moss.image>\n<parameter=prompt>\nA fox in snow\n</parameter>\n</function>\n",
    ])
    def test_a_tool_call_naming_a_macro_is_written_as_a_macro_call(self, body):
        macro("moss.image", family="moss")
        settled, found, notes = mc_plus.settle(f"Here.\n<tool_call>{body}</tool_call>\nDone.")
        assert settled == 'Here.\n<macro name="moss.image">A fox in snow</macro>\nDone.'
        assert [(call["name"], call["prompt"]) for call in found] == [("moss.image", "A fox in snow")]
        assert notes == [f"a tool call of @{TAG('moss.image')} was written as a macro call"]

    def test_a_tool_call_naming_no_macro_is_left_as_it_is(self):
        text = '<tool_call>{"name": "search", "arguments": {"q": "x"}}</tool_call>'
        assert mc_plus.settle(text) == (text, [], ["a tool call that names no macro was left as "
                                                   "written"])

    def test_a_named_macro_the_reply_did_not_call_is_called_with_your_words(self):
        macro("moss.image", family="moss")
        settled, found, notes = mc_plus.settle("Sure! Here is a fox.  ", mentioned=["moss.image"],
                                               words="a fox in snow")
        assert settled == 'Sure! Here is a fox.\n\n<macro name="moss.image">a fox in snow</macro>'
        assert [(call["name"], call.get("added")) for call in found] == [("moss.image", True)]
        assert notes == [f"the reply did not call @{TAG('moss.image')}, which your message named; it was "
                         "called with your words as its draft"]
        # Called by the reply, it is not called again.
        text = '<macro name="moss.image">x</macro>'
        assert mc_plus.settle(text, mentioned=["moss.image"], words="y")[0] == text

    def test_a_fixed_one_is_called_with_its_own_prompt(self):
        macro("moss.night", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "make it night"})
        settled, found, _ = mc_plus.settle("Okay.", mentioned=["moss.night"], words="ignored",
                                           picture="@image.1")
        assert settled == 'Okay.\n\n<macro name="moss.night" picture="@image.1"/>'
        assert found[0]["fixed"] is True and found[0]["added"] is True

    def test_one_that_needs_a_picture_is_called_only_with_yours(self):
        macro("moss.edit", target="img2img", family="moss", kind="edit")
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video")
        # An edit runs with no picture -- Forge's to handle (2026-12-14); a video from a
        # first frame needs one.
        text, found, notes = mc_plus.settle("Which picture?", mentioned=["moss.edit", "ltx.go"],
                                            words="darker")
        assert text == 'Which picture?\n\n<macro name="moss.edit">darker</macro>'
        assert [call["inputs"] for call in found] == [{}]
        assert notes[1] == (f"the reply did not call @{TAG('ltx.go')}, which your message named; it "
                            "needs a picture and your message carries none, so nothing ran")
        text, found, _ = mc_plus.settle("Okay.", mentioned=["moss.edit", "ltx.go"], words="darker",
                                        picture="@image.4")
        assert text == ('Okay.\n\n<macro name="moss.edit" picture="@image.4">darker</macro>\n\n'
                        '<macro name="ltx.go" first="@image.4">darker</macro>')
        assert [call["inputs"] for call in found] == [{"picture": "@image.4"}, {"first": "@image.4"}]

    def test_the_threads_pin_the_reply_did_not_call_is_called_too(self):
        # E: the pinned macro is named in every message that names none.
        macro("moss.image", family="moss")
        settled, found, notes = mc_plus.settle("A fox, coming up!", pinned="moss.image",
                                               words="a fox in snow")
        assert settled == 'A fox, coming up!\n\n<macro name="moss.image">a fox in snow</macro>'
        assert [(call["name"], call.get("added")) for call in found] == [("moss.image", True)]
        assert notes == [f"the reply did not call @{TAG('moss.image')}, which the thread pins; it was "
                         "called with your words as its draft"]
        # Called by the reply, it is not called again.
        text = '<macro name="moss.image">x</macro>'
        assert mc_plus.settle(text, pinned="moss.image", words="y")[0] == text

    def test_a_named_macro_that_could_not_run_is_said_for_the_page(self):
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video")
        said = []
        text, found, _ = mc_plus.settle("Which picture?", mentioned=["ltx.go"], words="darker",
                                        said=said)
        assert (text, found) == ("Which picture?", [])
        assert said == ["Nothing was made: @ltx.go needs a picture, and your message "
                        "carries none."]
        said = []
        mc_plus.settle("Okay.", mentioned=["ltx.go"], words="darker", picture="@image.2",
                       said=said)
        assert said == []

    def test_a_named_macro_is_called_whatever_the_reply_already_calls(self):
        # Four calls used to be a reply's last: a macro your message named was then not
        # called at all.
        macro("moss.image", family="moss")
        text = "".join(f'<macro name="m{n}">p</macro>' for n in range(4))
        settled, found, _ = mc_plus.settle(text, mentioned=["moss.image"], words="w")
        assert settled == text + '\n\n<macro name="moss.image">w</macro>'
        assert [call["name"] for call in found] == ["m0", "m1", "m2", "m3", "moss.image"]
        assert found[-1].get("added") is True

    def test_a_call_that_could_not_be_read_is_said_without_its_words(self):
        text, found, notes = mc_plus.settle("Here <macro SECRET WORDS> more SECRET")
        assert found == [] and notes == ["the reply wrote a call that could not be read"]

    def test_a_call_left_open_is_closed_before_its_result(self):
        found = mc_plus.with_result('Here <macro name="a">open words', 1, "[@image.1 made by @a]")
        assert found == 'Here <macro name="a">open words</macro>\n[@image.1 made by @a]'
        assert mc_plus.calls(found)[0]["form"] == "macro"
        again = mc_plus.with_result("<macro name='a'>x</macro>", 1, "[@a was cancelled]")
        assert again == '<macro name="a">x</macro>\n[@a was cancelled]'


class TestAThreadMadeConversationPlus:
    @staticmethod
    def lines(caplog) -> list:
        return [line for line in (record.getMessage().split("]: ", 1)[-1]
                                  for record in caplog.records)
                if line.startswith("Conversation+ on")]

    def test_a_message_naming_a_macro_leaves_a_plain_thread_plain(self, key, caplog):
        """Until 2026-12-15 naming a macro turned a thread on wherever it was sent from;
        since then @ names are Conversation+'s alone ("I actually don't want any of
        these tools to be available to the normal conversation mode")."""
        import logging

        macro("moss.image", family="moss")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert mc_plus.adopt(key, "hello there") is False
            assert mc_plus.adopt(key, "@moss.image a fox") is False
        assert mc_plus.state(key)["on"] is False
        assert mc_plus.becomes_plus(key, "@moss.image a fox") is False
        assert self.lines(caplog) == []

    def test_a_message_from_the_room_turns_it_on_unless_it_was_turned_off_by_hand(self, key):
        assert mc_plus.adopt(key, "hello", asked=True) is True
        mc_plus.set_state(key, on=False)
        assert mc_plus.state(key)["kept_off"] is True
        assert mc_plus.adopt(key, "hello", asked=True) is False
        assert mc_plus.state(key)["on"] is False
        # Naming a macro is no longer asking for Conversation+: the switch decides.
        macro("moss.image", family="moss")
        assert mc_plus.adopt(key, "@moss.image a fox", asked=True) is False
        assert (mc_plus.state(key)["on"], mc_plus.state(key)["kept_off"]) == (False, True)

    def test_no_thread_is_none_and_one_already_on_stays_on(self, plus):
        assert mc_plus.adopt(Key(character="", thread_id=""), "x", asked=True) is False
        assert mc_plus.adopt(plus, "hi") is True


class TestTheSystemPromptsNote:
    def test_a_plain_thread_has_none(self, key):
        macro("krea.cat")
        assert mc_plus.plus_note(key) == ""

    def test_each_macro_a_note_and_what_to_do_when_none_fits(self, plus):
        # 2026-12-22: a note a macro -- its name, what it makes, its model, its About, and a
        # fixed prompt, how many pictures an edit reads or that it needs one -- taken from
        # the macro, never written by the model.
        macro("krea.cat", label="Cats in Krea 2")
        macro("moss.edit", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "make it night"})
        note = mc_plus.plus_note(plus)
        lines = note.splitlines()
        assert lines[0] == "[Pictures and videos]"
        assert '- @krea.cat: new image, Krea 2, "Cats in Krea 2"' in lines
        assert "- @moss.edit: image edit, MOSS-Image, up to 4 pictures, fixed prompt" in lines
        assert '<macro name="NAME">the prompt for its model</macro>' in note
        assert "Snapshot as macro" in note
        assert "Never invent a macro" in note
        assert "ask for one" in note

    def test_with_no_macros_the_list_says_so(self, plus):
        assert "- none yet" in mc_plus.plus_note(plus).splitlines()

    def test_a_note_says_a_first_frame_needs_a_picture_and_an_sdxl_edit_reads_one(self):
        frame = {"name": "ltx.go", "kind": "frame_video", "family": "ltx23", "target": "wangp",
                 "label": "", "prompt": {"mode": "model"}}
        assert mc_plus.macro_note(frame) == "@ltx.go: first frame to video, LTX 2.3, needs a picture"
        edit = {"name": "xl.fix", "kind": "edit", "family": "sdxl", "target": "img2img",
                "label": "  two   spaces ", "prompt": {"mode": "model"}}
        assert mc_plus.macro_note(edit) == '@xl.fix: image edit, SDXL, "two spaces", 1 picture'

    def test_it_never_holds_a_macros_settings_sizes_or_guide(self, plus):
        # 2026-12-22: "having every width and height possible for a macro in the cache is a
        # waste! The how to prompt doesnt even need to be there."
        macro("krea.cat", guide="Describe the cat in detail.", sheet=SHEET,
              editable=["size", "steps", "seed"])
        note = mc_plus.plus_note(plus)
        assert "Describe the cat" not in note
        assert "1024x1024" not in note and "Its sizes" not in note
        assert "you may set" not in note and "steps" not in note
        assert 'seed="same"' not in note
        assert mc_plus.SIZE_RULE not in note and mc_plus.SEED_RULE not in note

    def test_ticking_a_setting_or_changing_a_guide_or_bbox_leaves_it_as_it_was(self, plus):
        # So llama-server's cache of the conversation holds: only adding, removing or
        # renaming a macro, or a change of its About, kind or fixed prompt, changes it.
        record = macro("krea.cat", guide="Describe the cat.", sheet=SHEET, editable=[])
        before = mc_plus.plus_note(plus)
        macros.update(record["id"], {"editable": ["size", "seed", "steps"],
                                     "guide": "Something else entirely."})
        mc_plus.set_state(plus, bbox=True)
        assert mc_plus.plus_note(plus) == before
        macros.update(record["id"], {"label": "Cats"})
        assert mc_plus.plus_note(plus) != before

    def test_a_call_is_asked_for_plainly_with_an_example(self, plus):
        macro("moss.night", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "night"})
        bare = mc_plus.plus_note(plus)
        assert "Nothing is made unless your reply calls a macro" in bare
        assert "For example" not in bare
        assert "write a plain description and you will be asked" not in bare
        macro("moss.image", family="moss")
        assert 'For example: <macro name="moss.image">A red fox' in mc_plus.plus_note(plus)

    def test_no_guide_is_ever_in_it_and_editing_one_changes_nothing(self, plus):
        record = macro("krea.cat", guide="SECRET GUIDE WORDS")
        before = mc_plus.plus_note(plus)
        assert "SECRET GUIDE WORDS" not in before
        macros.update(record["id"], {"guide": "Other words entirely.",
                                     "size": {"width": 512, "height": 512},
                                     "loras": [{"name": "x", "weight": 1}]})
        assert mc_plus.plus_note(plus) == before

    def test_a_guide_goes_with_its_macro_alone(self):
        record = macro("krea.cat", guide="Describe the cat.")
        block = mc_plus.guide_block(record)
        assert block.startswith("[How to prompt @krea.cat (Krea 2, new image)]\nDescribe the cat.")
        assert block.endswith('Call it in your reply as <macro name="krea.cat">the prompt</macro>.')
        asked = mc_plus.refine_instruction(record, "  a fluffy cat ")
        assert "Describe the cat." in asked and "a fluffy cat" in asked
        assert "Call it" not in asked
        assert asked.endswith("nothing before or after it.")


class TestTheFiveWays:
    def test_a_plain_thread_decides_nothing(self, key):
        assert mc_plus.decide(key, [message("user", "@krea.cat x")], "send")["plus"] is False

    def test_a_named_macro_brings_its_guide_once(self, plus):
        macro("krea.cat", guide="Describe the cat.")
        found = mc_plus.decide(plus, [message("user", "@krea.cat a cat")], "send")
        assert found["named"] == ["krea.cat"]
        assert "Describe the cat." in found["guides"]
        assert (found["canned"], found["refine"], found["propose"]) == (None, False, False)

    def test_plain_words_leave_the_choice_to_the_model_and_its_prompt_to_the_refine_pass(self, plus):
        macro("krea.cat")
        mc_plus.set_state(plus, ask_first=True)
        found = mc_plus.decide(plus, [message("user", "make me a picture of a cat")], "send")
        assert found["named"] == [] and found["guides"] == ""
        assert found["refine"] is True and found["propose"] is True

    def test_a_fixed_prompt_named_needs_no_model(self, plus):
        macro("moss.night", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "make it night"})
        found = mc_plus.decide(plus, [message("user", "@moss.night", "p.jpg")], "send")
        assert found["canned"] == '<macro name="moss.night" picture="@image.1"/>'
        assert found["guides"] == ""

    def test_a_fixed_macro_named_beside_one_that_is_not_asks_the_model_with_one_guide(self, plus):
        macro("moss.night", target="img2img", family="moss", kind="edit", guide="NIGHT GUIDE",
              prompt={"mode": "fixed", "text": "make it night"})
        macro("krea.cat", guide="CAT GUIDE")
        found = mc_plus.decide(plus, [message("user", "@krea.cat then @moss.night")], "send")
        assert found["canned"] is None
        assert found["named"] == ["krea.cat", "moss.night"]
        assert "CAT GUIDE" in found["guides"] and "NIGHT GUIDE" not in found["guides"]

    def test_a_fixed_first_frame_macro_is_given_the_picture_as_its_first_frame(self, plus):
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video",
              prompt={"mode": "fixed", "text": "it moves"})
        found = mc_plus.decide(plus, [message("user", "@ltx.go", "p.jpg")], "send")
        assert found["canned"] == '<macro name="ltx.go" first="@image.1"/>'

    def test_a_pinned_macro_is_used_when_none_is_named(self, plus):
        macro("krea.cat", guide="Describe the cat.")
        macro("krea.dog", guide="Describe the dog.")
        mc_plus.set_state(plus, pin="krea.cat")
        assert mc_plus.decide(plus, [message("user", "darker")], "send")["named"] == ["krea.cat"]
        named = mc_plus.decide(plus, [message("user", "@krea.dog now")], "send")
        assert named["named"] == ["krea.dog"] and "Describe the dog." in named["guides"]

    def test_what_a_named_macro_the_reply_does_not_call_is_called_with(self, plus):
        macro("krea.cat")
        found = mc_plus.decide(plus, [message("user", "@krea.cat a ginger cat", "p.jpg")], "send")
        assert (found["mentioned"], found["words"], found["picture"]) == \
            (["krea.cat"], "a ginger cat", "@image.1")
        # A pin is the thread's, not a name your message gave: called the same way.
        mc_plus.set_state(plus, pin="krea.cat")
        pinned = mc_plus.decide(plus, [message("user", "darker")], "send")
        assert (pinned["named"], pinned["mentioned"], pinned["pinned"]) == \
            (["krea.cat"], [], "krea.cat")
        named = mc_plus.decide(plus, [message("user", "@krea.cat x")], "send")
        assert named["pinned"] == ""

    def test_the_model_is_asked_again_only_where_the_choice_was_its_own(self, plus):
        macro("krea.cat")
        assert mc_plus.decide(plus, [message("user", "draw a cat")], "send")["check"] is True
        assert mc_plus.decide(plus, [message("user", "@krea.cat x")], "send")["check"] is False
        assert mc_plus.decide(plus, [message("user", "x"), message("assistant", "y")],
                              "continue")["check"] is False
        mc_plus.set_state(plus, pin="krea.cat")
        assert mc_plus.decide(plus, [message("user", "draw a cat")], "send")["check"] is False
        mc_plus.set_state(plus, on=False)
        assert mc_plus.decide(plus, [message("user", "draw a cat")], "send")["check"] is False

    def test_a_reply_written_again_has_its_choice_written_again(self, plus):
        macro("krea.cat")
        found = mc_plus.decide(plus, [message("user", "@krea.cat x"), message("assistant", "y")],
                               "regenerate")
        assert found["refine"] is True and found["named"] == []

    def test_the_guides_go_after_your_words_whatever_their_shape(self):
        wire = [{"role": "system", "content": "s"}, {"role": "user", "content": "first"},
                {"role": "assistant", "content": "a"}, {"role": "user", "content": "draw"}]
        assert mc_plus.with_guides(wire, "GUIDE")[3]["content"] == "draw\n\nGUIDE"
        assert wire[1]["content"] == "first"
        pictured = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}},
                                                 {"type": "text", "text": "edit it"}]}]
        assert mc_plus.with_guides(pictured, "G")[0]["content"] == [
            {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "edit it\n\nG"}]
        only = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
        assert mc_plus.with_guides(only, "G")[0]["content"][-1] == {"type": "text", "text": "G"}
        assert mc_plus.with_guides(wire, "") is wire


class TestARepliesJobs:
    def conversation(self, *replies):
        messages = [types.SimpleNamespace(role="assistant", versions=list(texts))
                    for texts in replies]
        return types.SimpleNamespace(extra={}, messages=messages)

    def test_jobs_are_kept_with_the_reply_by_its_words(self):
        found = self.conversation(["one", "two"])
        mc_plus.keep_jobs(found, "two", ["j1", "j2"])
        assert mc_plus.kept_jobs(found) == {mc_plus.digest("two"): ["j1", "j2"]}
        views = [{"role": "user", "text": "two"}, {"role": "assistant", "text": " two "}]
        mc_plus.with_jobs(views, found)
        assert "plus_jobs" not in views[0] and views[1]["plus_jobs"] == ["j1", "j2"]

    def test_each_version_of_a_reply_says_its_own_jobs(self):
        found = self.conversation(["one", "two", "three"], ["alone"])
        mc_plus.keep_jobs(found, "one", ["j1"])
        mc_plus.keep_jobs(found, "three", ["j3"])
        mc_plus.keep_jobs(found, "alone", ["j4"])
        views = [{"role": "assistant", "text": "three", "versions": ["one", "two", "three"]},
                 {"role": "assistant", "text": "alone", "versions": ["alone"]}]
        mc_plus.with_jobs(views, found)
        assert views[0]["version_jobs"] == [["j1"], [], ["j3"]] and views[0]["plus_jobs"] == ["j3"]
        assert "version_jobs" not in views[1]

    def test_a_job_added_to_a_reply_comes_after_those_it_has(self):
        found = self.conversation(["one"])
        mc_plus.keep_jobs(found, "one", ["j1", "j2"])
        mc_plus.keep_jobs(found, "one", ["j3", "j1"])
        assert mc_plus.kept_jobs(found) == {mc_plus.digest("one"): ["j1", "j2", "j3"]}

    def test_a_reply_written_again_takes_its_jobs_with_it(self):
        found = self.conversation(["old"])
        mc_plus.keep_jobs(found, "old", ["j1"])
        found.messages[0].versions = ["new"]
        mc_plus.keep_jobs(found, "new", ["j2"], replace="old")
        assert mc_plus.kept_jobs(found) == {mc_plus.digest("new"): ["j1", "j2"]}

    def test_jobs_of_a_reply_that_is_gone_are_let_go(self):
        found = self.conversation(["kept"])
        found.extra[mc_plus.JOBS_KEY] = {mc_plus.digest("gone"): ["j0"]}
        mc_plus.keep_jobs(found, "kept", ["j1"])
        assert mc_plus.kept_jobs(found) == {mc_plus.digest("kept"): ["j1"]}
        found.messages = []
        mc_plus.keep_jobs(found, "kept", [])
        assert mc_plus.JOBS_KEY not in found.extra

    def test_why_a_reply_made_nothing_is_kept_with_it_and_shown_beside_it(self):
        found = self.conversation(["made nothing", "chat"])
        mc_plus.keep_note(found, "made nothing", "Nothing was made:\n no macro  fits.")
        assert mc_plus.kept_notes(found) == {mc_plus.digest("made nothing"):
                                             "Nothing was made: no macro fits."}
        views = [{"role": "user", "text": "made nothing"},
                 {"role": "assistant", "text": "made nothing"},
                 {"role": "assistant", "text": "chat"}]
        mc_plus.with_jobs(views, found)
        assert "plus_note" not in views[0] and "plus_note" not in views[2]
        assert views[1]["plus_note"] == "Nothing was made: no macro fits."
        assert "plus_jobs" not in views[1]

    def test_the_note_of_a_reply_that_is_gone_is_let_go(self):
        found = self.conversation(["kept"])
        found.extra[mc_plus.NOTES_KEY] = {mc_plus.digest("gone"): "old"}
        mc_plus.keep_note(found, "kept", "new")
        assert mc_plus.kept_notes(found) == {mc_plus.digest("kept"): "new"}
        found.messages = []
        mc_plus.keep_note(found, "kept", "")
        assert mc_plus.NOTES_KEY not in found.extra


class TestTheCheck:
    """2026-12-09: asked in plain words for a picture, the model said twice that it was
    making one and wrote no call. Its reply is followed by a question of its own."""

    def test_the_question_names_the_three_answers_and_is_marked(self):
        question = mc_plus.check_question()
        assert question.startswith(mc_plus.CHECK_MARK + "\n")
        assert '{"make": false}' in question and '"fits": false' in question
        assert '"macro": "NAME"' in question

    def test_the_schema_allows_a_macro_by_its_name_and_nothing_else(self):
        cat, fox = macro("krea.cat"), macro("moss.fox", family="moss")
        schema = mc_plus.check_schema([cat, fox])
        nothing, chosen, unfit = schema["anyOf"]
        assert nothing == {"type": "object", "properties": {"make": {"const": False}},
                           "required": ["make"], "additionalProperties": False}
        assert chosen["properties"]["macro"] == {"type": "string",
                                                 "enum": ["krea.cat", "moss.fox"]}
        assert chosen["required"] == ["make", "macro"]
        assert list(chosen["properties"]) == ["make", "macro", "prompt", "picture"]
        assert unfit["properties"] == {"make": {"const": True}, "fits": {"const": False}}
        assert unfit["additionalProperties"] is False
        # No macro: no name to give, and no empty list of them.
        assert [form["properties"].get("macro") for form in
                mc_plus.check_schema([])["anyOf"]] == [None, None]
        assert mc_plus.check_format([cat]) == {"response_format": {
            "type": "json_schema", "json_schema": {"name": "conversation_plus_check",
                                                   "schema": mc_plus.check_schema([cat])}}}

    @pytest.mark.parametrize("answer, make, name, prompt, picture", [
        ('{"make": false}', False, None, "", ""),
        ('{"make": true, "macro": "moss.fox", "prompt": " a fox in snow "}', True,
         "moss.fox", "a fox in snow", ""),
        ('{"make": true, "macro": "moss", "prompt": "a fox"}', True, "moss.fox", "a fox", ""),
        ('{"make": true, "macro": "@moss.fox", "picture": "@image.3"}', True, "moss.fox", "",
         "@image.3"),
        ('{"make": true, "macro": "moss.fox", "picture": "a fox.png"}', True, "moss.fox", "", ""),
        ('{"make": true, "fits": false}', True, None, "", ""),
        ('{"make": true, "fits": false, "macro": "moss.fox"}', True, None, "", ""),
        ('{"make": true, "macro": "nothing"}', True, None, "", ""),
        ('Sure! {"make": "yes", "macro": "moss.fox", "prompt": "x"} done', True, "moss.fox",
         "x", ""),
        ('{"note": 1} {"make": false}', False, None, "", ""),
        ('<macro name="moss.fox" picture="@image.2">a fox</macro>', True, "moss.fox", "a fox",
         "@image.2"),
        ("Yes, I will make a fox for you.", None, None, "", ""),
        ('{"make": "perhaps"}', None, None, "", ""),
        ("", None, None, "", ""),
    ])
    def test_the_answer_is_read_as_a_server_may_send_it(self, answer, make, name, prompt,
                                                        picture):
        fox = macro("moss.fox", family="moss")
        found = mc_plus.read_check(answer, [fox])
        assert (found["make"], found["macro"] and found["macro"]["name"], found["prompt"],
                found["picture"]) == (make, name, prompt, picture)


class TestTheResultLine:
    @pytest.mark.parametrize("job, line", [
        ({"macro": "krea.cat", "state": "done", "outputs": [{"kind": "image", "number": 7}]},
         "[@image.7 made by @krea.cat]"),
        ({"macro": "ltx.go", "state": "done", "outputs": [{"kind": "video", "number": 2},
                                                          {"kind": "image", "number": 9}]},
         "[@video.2, @image.9 made by @ltx.go]"),
        ({"macro": "m", "state": "done", "outputs": []}, "[@m made nothing]"),
        ({"macro": "m", "state": "failed", "error": "It needs a picture."},
         "[@m did not run: It needs a picture]"),
        ({"macro": "m", "state": "failed", "error": "a [bracket] here"},
         "[@m did not run: a (bracket) here]"),
        ({"macro": "m", "state": "cancelled"}, "[@m was cancelled]"),
        ({"macro": "m", "state": "dismissed"}, "[@m was not run]"),
        ({"macro": "m", "state": "not_started", "error": "step 1 did not make its picture."},
         "[@m was not started: step 1 did not make its picture]"),
        ({"macro": "m", "state": "running"}, ""),
    ])
    def test_what_each_end_leaves(self, job, line):
        assert mc_plus.result_line(job) == line

    def test_the_line_goes_after_its_call_and_after_the_lines_before_it(self):
        text = 'Two.\n<macro name="a">x</macro>\n<macro name="b">y</macro>\nDone?'
        first = mc_plus.with_result(text, 1, "[@image.1 made by @a]")
        assert first == 'Two.\n<macro name="a">x</macro>\n[@image.1 made by @a]\n' \
                        '<macro name="b">y</macro>\nDone?'
        second = mc_plus.with_result(first, 2, "[@b was cancelled]")
        assert second.endswith('<macro name="b">y</macro>\n[@b was cancelled]\nDone?')
        # A second line for the same call goes after the first.
        again = mc_plus.with_result(second, 1, "[@image.4 made by @a]")
        assert "[@image.1 made by @a]\n[@image.4 made by @a]\n<macro name=\"b\">" in again

    def test_the_prompt_it_ran_takes_the_drafts_place(self):
        text = '<macro name="a" picture="@image.2">a cat</macro> after'
        found = mc_plus.with_result(text, 1, "[@image.3 made by @a]", "A ginger <cat>")
        assert found == ('<macro name="a" picture="@image.2">A ginger ‹cat›</macro>\n'
                         '[@image.3 made by @a]\n after')
        assert mc_plus.calls(found)[0]["prompt"] == "A ginger ‹cat›"

    def test_a_fixed_call_keeps_its_shape(self):
        text = '<macro name="a"/>'
        assert mc_plus.with_result(text, 1, "[@a was cancelled]", "never shown") == \
            '<macro name="a"/>\n[@a was cancelled]'

    def test_a_reply_without_that_call_is_left_alone(self):
        assert mc_plus.with_result("no calls", 1, "[@a was cancelled]") == "no calls"
        assert mc_plus.with_result('<macro name="a">x</macro>', 2, "[@b was cancelled]") == \
            '<macro name="a">x</macro>'


class TestWhatIsReadAloud:
    def test_a_streamed_reply_loses_its_calls_wherever_they_are_cut(self):
        text = 'Here you go. <macro name="krea.cat">a grey cat</macro> Enjoy! <macro name="b"/> Bye.'
        for size in (1, 2, 3, 5, 7, 11, len(text)):
            spoken = mc_plus._Unspoken()
            said = "".join(spoken.feed(text[at:at + size]) for at in range(0, len(text), size))
            assert said == "Here you go.  Enjoy!  Bye.", size

    def test_a_less_than_that_is_no_call_is_read(self):
        spoken = mc_plus._Unspoken()
        assert spoken.feed("3 < 4 and ") + spoken.feed("more") == "3 < 4 and more"

    def test_the_whole_reply_is_read_without_its_calls_and_results(self):
        assert mc_plus.unspoken('A <macro name="a">x</macro>\n[@image.2 made by @a] B') == "A \n B"

    def test_the_speech_turn_hears_only_the_words(self):
        heard = []
        turn = types.SimpleNamespace(add_text=heard.append,
                                     complete=lambda whole=None: heard.append(("end", whole)),
                                     cancel=lambda reason="user": heard.append(("cancel", reason)),
                                     id="t-1")
        quiet = mc_plus.QuietCalls(turn)
        quiet.add_text('Look <macro name="a">x')
        quiet.add_text("</macro> there")
        quiet.complete('Look <macro name="a">x</macro> there')
        quiet.cancel("stopped")
        assert heard == ["Look ", " there", ("end", "Look  there"), ("cancel", "stopped")]
        # The reply's speech id is the turn's own (the page asks for its audio by it).
        assert quiet.id == "t-1"


class TestYourPicturesWhole:
    def test_a_picture_is_kept_at_its_own_size_beside_the_conversations_copy(self, data):
        from PIL import Image

        picture = Image.new("RGB", (2000, 1500), "red")
        mc_plus.keep_original("chats/a.jpg", picture)
        import mc_llm_attachments

        found = mc_plus.picture_file("chats/a.jpg")
        # Kept with every conversation's originals since 2026-12-15.
        assert found == mc_llm_attachments.original_path("chats/a.jpg")
        with Image.open(found) as opened:
            assert opened.size == (2000, 1500)
        # Kept once.
        mc_plus.keep_original("chats/a.jpg", Image.new("RGB", (8, 8)))
        with Image.open(found) as opened:
            assert opened.size == (2000, 1500)

    def test_without_one_the_conversations_copy_is_read(self, monkeypatch):
        import mc_llm_attachments

        monkeypatch.setattr(mc_llm_attachments, "locate", lambda record: "copy:" + record)
        assert mc_plus.picture_file("r.jpg") == "copy:r.jpg"
        assert mc_plus.picture_file("") is None

    def test_a_picture_that_cannot_be_kept_fails_nothing(self, monkeypatch):
        class Broken:
            mode = "RGB"

            def save(self, *args, **kwargs):
                raise OSError("disk full")

        mc_plus.keep_original("r.jpg", Broken())
        assert not (mc_plus.originals_root()).exists() or not any(mc_plus.originals_root().glob("*.png"))


# ------------------------------------------------------------ a call's settings --


SHEET = [
    {"key": "size", "name": "Size", "value": "1024x768", "type": "size"},
    {"key": "steps", "name": "Steps", "value": 30, "type": "int", "at": 27},
    {"key": "sampler", "name": "Sampler", "value": "Euler", "type": "choice", "at": 28,
     "choices": ["Euler", "DPM++ 2M"]},
    {"key": "seed", "name": "Seed", "value": 1234, "type": "int", "at": 31},
    {"key": "cfg_scale", "name": "CFG scale", "value": 7.0, "type": "float", "at": 6},
    {"key": "model", "name": "Model", "value": "krea.safetensors", "type": "fixed"},
    {"key": "clip_skip", "name": "Clip skip", "value": 2, "type": "int", "option": True, "default": 1},
]


class TestACallsSettings:
    def test_a_calls_other_attributes_are_the_settings_it_changes(self):
        (found,) = mc_plus.calls('<macro name="moss.image" steps="40" CFG-Scale=5.5 picture="@image.1" '
                                 'seed=\u201c12\u201d>a fox</macro>')
        assert found["settings"] == {"steps": "40", "cfg_scale": "5.5", "seed": "12"}
        assert found["inputs"] == {"picture": "@image.1"} and found["prompt"] == "a fox"
        (bare,) = mc_plus.calls('<macro name="moss.image">a fox</macro>')
        assert bare["settings"] == {}

    def test_at_most_twelve_each_cut_short(self):
        attrs = " ".join(f's{n}="{n}"' for n in range(15))
        (found,) = mc_plus.calls(f'<macro name="m" {attrs}>p</macro>')
        assert list(found["settings"]) == [f"s{n}" for n in range(12)]
        (cut,) = mc_plus.calls(f'<macro name="m" negative_prompt="{"x" * 300}">p</macro>')
        assert cut["settings"]["negative_prompt"] == "x" * 200

    def test_a_call_with_settings_as_the_thread_keeps_it(self):
        settings = {"steps": 40, "negative_prompt": 'say "no" <b>', "Bad Key": 1, "name": "x",
                    "picture": "@image.9"}
        assert mc_plus.written("a", "a cat", {"picture": "@image.2"}, settings=settings) == \
            '<macro name="a" picture="@image.2" steps="40" negative_prompt="say \'no\' \u2039b\u203a">a cat</macro>'
        assert mc_plus.written("a", "", settings={"seed": 7}) == '<macro name="a" seed="7"/>'

    def test_a_call_written_otherwise_keeps_its_settings_when_written_as_asked(self):
        macro("moss.image", family="moss", sheet=SHEET, editable=["steps"])
        settled, found, _ = mc_plus.settle("Sure <macro name='moss' steps='40'>A fox</macro>")
        assert settled == 'Sure <macro name="moss.image" steps="40">A fox</macro>'
        assert found[0]["settings"] == {"steps": "40"}

    @pytest.mark.parametrize("body", [
        '{"name": "moss.image", "arguments": {"prompt": "A fox", "steps": 40, "cfg-scale": "5"}}',
        '{"name": "macro", "arguments": {"name": "moss.image", "prompt": "A fox", "steps": "40", '
        '"cfg_scale": 5, "picture": "", "Odd Key": 1, "list": [1]}}',
        "<function=moss.image>\n<parameter=prompt>\nA fox\n</parameter>\n<parameter=steps>\n40\n"
        "</parameter>\n<parameter=cfg-scale>5</parameter>\n</function>",
    ])
    def test_a_tool_calls_other_arguments_are_its_settings(self, body):
        macro("moss.image", family="moss", sheet=SHEET, editable=["steps", "cfg_scale"])
        settled, found, _ = mc_plus.settle(f"<tool_call>{body}</tool_call>")
        assert settled == '<macro name="moss.image" steps="40" cfg_scale="5">A fox</macro>'
        assert found[0]["settings"] == {"steps": "40", "cfg_scale": "5"}

    def test_a_tool_calls_settings_are_twelve_besides_its_own_words(self):
        sheet = [{"key": f"s{n}", "name": f"S{n}", "value": 0, "type": "int"} for n in range(14)]
        macro("moss.image", family="moss", sheet=sheet, editable=[row["key"] for row in sheet])
        settings = ", ".join(f'"S{n}": {n}' for n in range(14))
        body = ('{"name": "macro", "arguments": {"name": "moss.image", "prompt": "A fox", '
                f'"picture": "", "Odd Key": 1, "text": "x", {settings}}}}}')
        _, found, _ = mc_plus.settle(f"<tool_call>{body}</tool_call>")
        assert found[0]["settings"] == {f"s{n}": str(n) for n in range(12)}

    def test_a_setting_its_macro_does_not_let_the_model_change_is_left_out_of_the_reply(self):
        # 2026-12-09: a MOSS macro's call ran at 20 steps where its snapshot said 12, and
        # the user had ticked nothing. What is not ticked is left out of the saved reply,
        # so the model never reads back a change that did not run, and is handed to the
        # job as refused, for its card to say it ran as the macro has it.
        macro("krea.cat", sheet=SHEET, editable=["seed"])
        settled, found, notes = mc_plus.settle(
            'Here: <macro name="krea.cat" steps="20" Seed="5" type="image">A fox</macro>')
        assert settled == 'Here: <macro name="krea.cat" seed="5">A fox</macro>'
        assert found[0]["settings"] == {"seed": "5"}
        assert found[0]["refused"] == {"steps": "20", "type": "image"}
        assert notes == [f"the call of @{TAG('krea.cat')} set steps, which the macro does not let the model "
                         "change: left out, it runs as the macro has it",
                         f"the call of @{TAG('krea.cat')} had 1 word(s) that name no setting of its, left out"]

    def test_a_call_that_sets_only_what_it_may_is_left_as_written(self):
        macro("krea.cat", sheet=SHEET, editable=["seed"])
        text = 'Here:  <macro  name="krea.cat"  seed="5">A fox</macro>'
        settled, found, notes = mc_plus.settle(text)
        assert settled == text and notes == []
        assert found[0]["settings"] == {"seed": "5"} and "refused" not in found[0]
        # A call of no macro keeps what it says: it fails for its name.
        settled, found, _ = mc_plus.settle('<macro name="nope" steps="3">A fox</macro>')
        assert settled == '<macro name="nope" steps="3">A fox</macro>'
        assert found[0]["settings"] == {"steps": "3"} and "refused" not in found[0]

    def test_a_macro_with_nothing_ticked_keeps_no_setting_in_any_call(self):
        macro("moss.image", family="moss", sheet=SHEET)
        settled, found, _ = mc_plus.settle(
            '<tool_call>{"name": "moss.image", "arguments": {"prompt": "A fox", "steps": 20}}</tool_call>'
            "\n\n<macro name='moss' cfg_scale='9'>A hare</macro>")
        assert settled == ('<macro name="moss.image">A fox</macro>\n\n'
                           '<macro name="moss.image">A hare</macro>')
        assert [call["settings"] for call in found] == [{}, {}]
        assert [call["refused"] for call in found] == [{"steps": "20"}, {"cfg_scale": "9"}]

    def test_its_result_keeps_the_settings_it_was_called_with(self):
        text = "<macro name='a' steps='40'>a cat</macro> after"
        found = mc_plus.with_result(text, 1, "[@image.3 made by @a with steps=40]", "A ginger cat")
        assert found.startswith('<macro name="a" steps="40">A ginger cat</macro>\n'
                                "[@image.3 made by @a with steps=40]")
        asked = '<macro name="a" steps="40">a cat</macro>'
        assert mc_plus.with_result(asked, 1, "[@image.3 made by @a]", "A ginger cat").startswith(
            '<macro name="a" steps="40">A ginger cat</macro>')
        # Written otherwise, with no prompt run, it is written as asked, its settings kept.
        assert mc_plus.with_result(text, 1, "[@a was cancelled]") == \
            '<macro name="a" steps="40">a cat</macro>\n[@a was cancelled]\n after'

    def test_the_result_line_says_what_was_changed(self):
        job = {"macro": "krea.cat", "state": "done", "outputs": [{"kind": "image", "number": 7}],
               "changes": {"steps": 40, "sampler": "DPM++ 2M", "negative_prompt": "a ]b["}}
        line = mc_plus.result_line(job)
        assert line == "[@image.7 made by @krea.cat with steps=40, sampler=DPM++ 2M, negative_prompt=a )b(]"
        # Read back whole, after its call, as every result line is.
        assert mc_plus.RESULT.fullmatch(line)
        assert mc_plus.result_line(dict(job, changes={})) == "[@image.7 made by @krea.cat]"


class TestWhatTheModelIsToldOfTheSettings:
    def test_the_system_prompt_says_a_setting_goes_only_where_the_reference_allows(self, plus):
        macro("krea.cat", sheet=SHEET, editable=["size", "steps", "sampler", "seed", "cfg_scale"])
        macro("krea.dog", sheet=SHEET, editable=[])
        note = mc_plus.plus_note(plus)
        assert ("A macro runs at the settings it was saved with: a call carries its name, its "
                "prompt and its pictures, and a setting only where the macro's reference says you "
                "may change it and the user asks for a different one. Never change a setting the "
                "user did not ask for.") in note.splitlines()
        # The list says nothing of them: they are each macro's reference's to say.
        listed = note.replace(mc_plus.OBJECTS_LINE, "")
        assert "steps=" not in listed and "seed=" not in listed and "you may set" not in listed

    def test_a_macros_settings_go_with_its_guide_by_name_and_as_they_are_now_when_asked(self):
        record = macro("krea.cat", guide="Describe the cat.", sheet=SHEET,
                       editable=["size", "steps", "sampler", "seed", "cfg_scale"])
        lines = mc_plus.guide_block(record).splitlines()
        # By name alone, unless the user's message asks (2026-12-12: "I don't want the model
        # to store any of its settings or data in our cache if it's not requested to be
        # changed or read").
        assert lines[2] == ('You may change its size, steps, sampler, seed and cfg_scale, only when '
                            'the user asks: put the change in the call, as <macro name="krea.cat" '
                            'size="...">the prompt</macro>.')
        # What it may not change: here none of the main ones, so the rest are counted.
        assert lines[3] == "Every other setting it has is locked (2)."
        assert lines[4] == mc_plus.LOCKED_WORDS
        # How a size and a seed are written, and its sizes, by area (2026-12-22: in its
        # reference, never in the system prompt).
        assert lines[5] == mc_plus.SIZE_RULE
        assert lines[6] == "Its sizes, by area: " + mc_plus_size.model_line(record) + "."
        assert "1 MP: 1024x1024 (1:1), 1152x896 (4:3)" in lines[6]
        assert lines[7] == mc_plus.SEED_RULE
        assert lines[8] == 'Call it in your reply as <macro name="krea.cat">the prompt</macro>.'
        assert len(lines) == 9
        # Asked about its sampler and its size: their values, a choice with what it may be,
        # and the sizes it may choose, by area, once.
        lines = mc_plus.guide_block(record, asked=mc_plus.asked_in("a bigger one, another sampler")).splitlines()
        assert lines[5] == ('As the user asked, as they are now: size="1024x768"; '
                            'sampler="Euler" (one of: Euler, DPM++ 2M).')
        assert lines[6] == "Its sizes, by area: " + mc_plus_size.model_line(record) + "."
        assert lines[7] == mc_plus.SIZE_RULE
        assert lines[8] == mc_plus.SEED_RULE
        assert sum(line.startswith("Its sizes") for line in lines) == 1
        assert lines[9] == 'Call it in your reply as <macro name="krea.cat">the prompt</macro>.'
        # The refine pass writes the prompt alone: it is told nothing of settings.
        refine = mc_plus.refine_instruction(record, "a cat")
        assert "You may change" not in refine and "locked" not in refine
        assert mc_plus.SIZE_RULE not in refine
        dog = mc_plus.guide_block(macro("krea.dog", sheet=SHEET, editable=[]))
        assert "You may change" not in dog and mc_plus.SIZE_RULE not in dog
        assert mc_plus.SEED_RULE not in dog

    def test_a_wangp_macros_settings_are_said_with_wangps_word_for_them(self):
        sheet = macros.wangp_sheet({"num_inference_steps": 8, "video_length": 121, "seed": -1})
        record = macros.create(target="wangp", family="ltx23", kind="video", name="ltx.walk",
                               settings={"snapshot": {}}, sheet=sheet,
                               editable=["num_inference_steps", "video_length", "seed"])
        (how,) = mc_plus.settings_lines(record)
        assert how == ("You may change its num_inference_steps, video_length and seed, only when the "
                       "user asks: put the change in the call, as <macro name=\"ltx.walk\" "
                       "num_inference_steps=\"...\">the prompt</macro>.")
        (_, said) = mc_plus.settings_lines(record, asked=mc_plus.asked_in("what are its settings?"))
        assert said == ("As the user asked, as they are now: num_inference_steps=8 (steps); "
                        "video_length=121 (frames); seed=a new one each run.")

    def test_a_wangp_seed_is_said_as_it_is(self):
        # A WanGP snapshot's own seed is kept by its runs, as before Conversation+ chose seeds;
        # at -1, and on Forge (whose snapshot's seed no run uses), a new one each run.
        row = {"key": "seed", "value": 42}
        record = {"target": "wangp", "name": "ltx.walk", "sheet": [row]}
        assert mc_plus.setting_value(record, row) == "42 (fixed)"
        record["sheet"] = [{"key": "seed", "value": -1}]
        assert mc_plus.setting_value(record, {"key": "seed", "value": -1}) == "a new one each run"
        assert mc_plus.setting_value({"target": "txt2img", "sheet": [row]}, row) == "a new one each run"
        # One @NAME.update saved is kept, on either.
        assert mc_plus.setting_value({"target": "txt2img", "sheet": [row], "saved": {"seed": 7}}, row) \
            == "7 (fixed)"
        assert mc_plus.setting_value({"target": "wangp", "sheet": [row], "saved": {"seed": -1}}, row) \
            == "a new one each run"
        assert mc_plus.setting_value(record, {"key": "x", "value": True}) == "on"
        assert mc_plus.setting_value(record, {"key": "x", "value": 0.25}) == "0.25"
        assert mc_plus.setting_value(record, {"key": "x", "value": " two\n lines "}) == '"two lines"'

