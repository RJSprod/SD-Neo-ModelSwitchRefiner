"""The Conversation pop-up as screens (2026-12-05), Python's half.

"the views are hard to navigate ... top layer to nest: new thread, system
prompt, character, generation settings that are simple not the complicated
ones like repeat and penalty". Python draws every screen and the rows that
step between them; which screen shows is the page's
(``javascript/llm_studio.js``, held by ``tests/test_llm_studio_screens_js.py``).
What joins the two halves is strings -- ids, ``data-mc-go`` screens, the
nav channel's words -- so they are compared here rather than trusted.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pytest

import mc_llm_chat_panel as chat
import mc_llm_paths
import mc_llm_ui as ui
from test_llm_panels import _built, _by_id, views_in

SCRIPT = Path(chat.__file__).resolve().parent / "javascript" / "llm_studio.js"
STYLE = Path(chat.__file__).resolve().parent / "style.css"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    from prompt_master.chat.characters import Character, CharacterStore

    characters = CharacterStore(tmp_path / "characters")
    characters.save(Character(name="Ada", context="a reader of maps"))
    characters.save(Character(name="Grace", context="a rear admiral"))
    yield tmp_path


def thread(store, who="Ada", exchanges=1):
    from prompt_master.chat.history import ASSISTANT, ChatStore, USER

    chats = ChatStore(store / "chats")
    conversation = chats.new(who)
    for index in range(exchanges):
        conversation.append(USER, f"where does the river go {index}")
        conversation.append(ASSISTANT, f"past the mill {index}")
    chats.save(conversation)
    return conversation


def built_ids(monkeypatch) -> list:
    return [getattr(one, "elem_id", None) for one in _built(monkeypatch)]


def screens_built(monkeypatch) -> set:
    prefix = ui.ident("chat", "screen") + "-"
    return {name[len(prefix):] for name in built_ids(monkeypatch)
            if name and name.startswith(prefix) and name != ui.ident("chat", "screen-now")}


def gone_to(drawn) -> list:
    """Every screen a piece of drawn HTML steps to, in order."""
    found = []
    for piece in drawn:
        text = piece.get("value", "") if isinstance(piece, dict) else piece
        if isinstance(text, str):
            found += [html.unescape(where) for where in re.findall(r'data-mc-go="([^"]*)"', text)]
    return found


# --------------------------------------------------------------------------- #
# The two halves agree
# --------------------------------------------------------------------------- #


class TestTheTwoHalvesAgree:
    def test_every_id_the_page_names_is_built(self, monkeypatch):
        """A name the script looks for and nothing draws is a press that does
        nothing, said by no one."""
        built = set(filter(None, built_ids(monkeypatch)))
        script = SCRIPT.read_text(encoding="utf-8")
        named = set(re.findall(r'"(mc-llm-chat-[a-z0-9-]*[a-z0-9])"', script))

        assert {"mc-llm-chat-conversation-back", "mc-llm-chat-screen-now",
                "mc-llm-chat-character-at"} <= named, "the scan reads the script's own names"
        assert sorted(named - built) == []

    def test_the_screens_the_page_titles_are_the_screens_drawn(self, monkeypatch):
        """Every screen has its title; a character's editor is titled by the
        character it edits (``Edit Ada``, ``New character``)."""
        script = SCRIPT.read_text(encoding="utf-8")
        block = re.search(r"const SCREEN_TITLES = \{(.*?)\};", script, re.S).group(1)
        titled = {key.strip('"') for key in re.findall(r'("[\w-]+"|\w+):', block)}

        assert 'if (screen === "character") return characterTitle' in script
        assert titled | {"character"} == screens_built(monkeypatch)

    def test_the_stylesheet_shows_each_screen_by_its_name(self, monkeypatch):
        """The page writes a screen's name; the stylesheet alone shows it."""
        style = STYLE.read_text(encoding="utf-8")
        for screen in screens_built(monkeypatch):
            rule = (f'.mc-llm-conversation-sheet[data-mc-screen="{screen}"] '
                    f'.mc-llm-screen:not(#mc-llm-chat-screen-{screen})')
            assert rule in style, screen

    def test_every_row_steps_to_a_screen_that_is_drawn(self, store, monkeypatch):
        """Every ``data-mc-go`` the cards, More and Generation draw, and every
        button the page steps on, lands on a screen Python built."""
        conversation = thread(store)
        drawn = (chat._conversation_cards("Ada", conversation.identifier)
                 + chat._generation_view("Ada", conversation.identifier)
                 + chat._defaults_view())
        went = gone_to(drawn)
        script = SCRIPT.read_text(encoding="utf-8")
        block = re.search(r"const STEP_BUTTONS = \{(.*?)\};", script, re.S).group(1)
        stepped = re.findall(r':\s*"([\w-]+)"', block)

        assert {"characters", "more", "emotion", "start", "context", "injection", "voice",
                "you", "defaults", "generation-more", "defaults-more"} <= set(went)
        assert stepped and set(went + stepped) <= screens_built(monkeypatch)

    def test_the_nav_channel_says_only_what_the_page_reads(self):
        """``readNav`` goes home on ``top`` and a step back on ``back``."""
        script = SCRIPT.read_text(encoding="utf-8")

        assert 'if (where === "top") goHome();' in script
        assert 'else if (where === "back") goBack();' in script
        for where in ("top", "back"):
            assert f'data-mc-nav="{where}"' in chat._nav(where)


# --------------------------------------------------------------------------- #
# What the rows and cards are drawn from
# --------------------------------------------------------------------------- #


class TestTheNavChannel:
    def test_two_answers_in_a_row_are_two_strings(self):
        """Gradio applies a string equal to the one a component holds as no
        change at all, so two saves in a row would move the pop-up once."""
        first, second = chat._nav("back"), chat._nav("back")

        assert first != second
        stamps = [re.search(r'data-mc-stamp="(\d+)"', one).group(1) for one in (first, second)]
        assert stamps[0] != stamps[1]

    def test_it_is_never_shown(self):
        assert re.search(r"<span [^>]*hidden></span>", chat._nav("top"))


class TestARowThatSteps:
    def test_it_names_its_screen_and_what_is_in_force(self):
        row = chat._go_row("emotion", "Emotion", "happy", on=True)

        assert 'data-mc-go="emotion"' in row
        assert '>Emotion<' in row and 'data-on="true">happy<' in row

    def test_what_is_not_on_is_drawn_plain(self):
        assert 'data-on="false"' in chat._go_row("emotion", "Emotion", "Off")

    def test_nothing_said_draws_no_status(self):
        assert "go-status" not in chat._go_row("more", "More")

    def test_what_it_says_is_escaped(self):
        row = chat._go_row("start", "Start reply with", 'She said "<b>no</b>"')

        assert "<b>" not in row and "&lt;b&gt;" in row


class TestALongText:
    def test_it_shows_its_beginning_on_one_line(self):
        row = chat._long_row(chat.GREETING_BOX, "Greeting", "Hello\n\n  there,   traveller", "Empty")

        assert f'data-mc-long="{chat.GREETING_BOX}"' in row
        assert 'data-empty="false">Hello there, traveller<' in row

    def test_a_long_one_is_cut(self):
        row = chat._long_row(chat.CONTEXT_BOX, "Context", "word " * 100, "Empty")
        shown = re.search(r'data-empty="false">([^<]*)<', row).group(1)

        assert len(shown) <= 90 and shown.endswith("…")

    def test_an_empty_one_says_so(self):
        row = chat._long_row(chat.CONTEXT_BOX, "Context", "  \n ", "Who the character is.")

        assert 'data-empty="true">Who the character is.<' in row

    def test_the_sheet_is_told_its_title_and_nothing_it_was_not_given(self):
        plain = chat._long_row(chat.CONTEXT_BOX, "Context", "x", "Empty")
        given = chat._long_row(chat.CONTEXT_BOX, "Context", "x", "Empty", title="The context",
                               subtitle="Ada", placeholder="Who the character is.")

        assert 'data-mc-long-title="Context"' in plain
        assert "data-mc-long-subtitle" not in plain and "data-mc-long-placeholder" not in plain
        assert 'data-mc-long-title="The context"' in given
        assert 'data-mc-long-subtitle="Ada"' in given
        assert 'data-mc-long-placeholder="Who the character is."' in given

    def test_it_is_a_dialog_s_opener(self):
        assert 'aria-haspopup="dialog"' in chat._long_row(chat.CONTEXT_BOX, "Context", "", "x")


class TestASectionsStatus:
    @pytest.mark.parametrize("label, said, on", [
        ("Emotion · happy", "happy", "true"),
        ("Emotion · Off", "Off", "false"),
        ("Injection · 3 words, off", "3 words, off", "false"),
        ("Injection · 3 words", "3 words", "true"),
        ("Start reply with", "Off", "false"),
    ])
    def test_it_says_what_is_in_force_and_marks_what_is_on(self, label, said, on):
        drawn = chat._section_status(label)

        assert f'data-on="{on}">{html.escape(said)}<' in drawn

    def test_a_reading_is_never_on(self):
        """The context window's line is a measurement, not a choice."""
        assert 'data-on="false"' in chat._section_status("Context · 4,401 of 8,192 tokens",
                                                         on=False)

    def test_nothing_to_say_draws_an_empty_line(self):
        assert chat._section_status("Voice", bare="") == '<div class="mc-llm-section-status"></div>'


class TestMore:
    def test_its_six_sections_in_order(self, store):
        conversation = thread(store)
        rows = chat._more_rows("Ada", conversation.identifier)

        assert gone_to([rows]) == ["emotion", "start", "context", "injection", "voice", "you"]

    def test_each_says_what_it_has(self, store, monkeypatch):
        conversation = thread(store)
        monkeypatch.setattr(chat, "_emotion_of", lambda who, identifier: "happy")
        monkeypatch.setattr(chat, "_start_of", lambda who, identifier: "")
        rows = chat._more_rows("Ada", conversation.identifier)

        assert 'data-on="true">happy<' in rows
        assert 'data-on="false">Not set<' in rows

    def test_the_top_s_row_says_what_of_it_is_on(self, store, monkeypatch):
        conversation = thread(store)
        monkeypatch.setattr(chat, "_emotion_of", lambda who, identifier: "happy")
        monkeypatch.setattr(chat, "_start_of", lambda who, identifier: "The colour is")
        row = chat._more_row("Ada", conversation.identifier)

        assert 'data-mc-go="more"' in row
        assert "On: Emotion (happy), Start reply with" in row

    def test_nothing_on_says_nothing_more(self, store):
        conversation = thread(store)

        assert "On:" not in chat._more_row("Ada", conversation.identifier)


class TestTheCharacterScreens:
    def test_every_character_is_a_row_and_the_one_talking_is_marked(self, store):
        thread(store, "Ada")
        thread(store, "Ada")
        rows = chat._character_rows("Ada")

        assert re.findall(r'data-character="([^"]*)"', rows) == ["Ada", "Grace"]
        assert 'data-character="Ada" aria-current="true"' in rows
        assert "2 threads · talking now" in rows and "0 threads" in rows

    def test_a_row_pressed_is_who_you_are_talking_to(self):
        chosen = chat._character_pressed("Ada", json.dumps({"character": "Grace"}))

        assert chosen == {"choices": ["Ada", "Grace"], "value": "Grace"}

    @pytest.mark.parametrize("nomination", [
        json.dumps({"character": "Ada"}),         # the one already talking
        json.dumps({"character": "Hopper"}),      # nobody of that name
        json.dumps({"character": ""}),
        "not json",
        json.dumps(["Grace"]),
    ])
    def test_anything_else_changes_nothing(self, nomination):
        assert chat._character_pressed("Ada", nomination) == {}

    def test_the_editor_s_title_and_its_rows(self):
        made = chat._character_texts("")
        edited = chat._character_texts("Ada", "Ada", "Hello", "a reader of maps")

        assert 'data-mc-title="New character"' in made and "data-mc-system" not in made
        assert 'data-mc-title="Edit Ada"' in edited and 'data-mc-system="Ada"' in edited
        assert re.findall(r'data-mc-long="([^"]*)"', edited) == [chat.GREETING_BOX,
                                                                 chat.CONTEXT_BOX]

    def test_the_system_prompt_row_says_whether_it_is_an_override(self, store):
        from dataclasses import replace

        from prompt_master.chat.characters import CharacterStore

        characters = CharacterStore(store / "characters")
        assert "Default, built from Context" in chat._character_texts("Ada")
        characters.save(replace(characters.load("Ada"), system="You are {{char}}."))

        assert "Override saved" in chat._character_texts("Ada")

    def test_only_a_character_on_disk_can_be_deleted(self):
        assert chat._character_danger("") == ""
        danger = chat._character_danger("Ada")

        assert 'data-mc-ask="character"' in danger
        assert "the threads stay on disk" in danger


class TestTheThreadsDangerZone:
    def test_it_asks_with_what_would_go(self, store):
        conversation = thread(store, exchanges=2)
        danger = chat._thread_danger("Ada", conversation.identifier)

        assert 'data-mc-ask="thread"' in danger
        assert "Delete this thread and its 4 messages?" in danger

    def test_an_empty_thread_has_nothing_to_count(self, store):
        conversation = thread(store, exchanges=0)

        assert "Delete this thread?" in chat._thread_danger("Ada", conversation.identifier)

    def test_no_thread_no_zone(self):
        assert chat._thread_danger("Ada", "") == ""


# --------------------------------------------------------------------------- #
# The hidden buttons the page presses
# --------------------------------------------------------------------------- #


def bound(built, name, kind="click"):
    component = _by_id(built, name)
    return [dependency for dependency in component._dependencies if dependency.kind == kind]


def ids_of(components) -> list:
    return [getattr(one, "elem_id", None) for one in components]


class TestWhatThePagePresses:
    def test_a_step_back_to_the_top_draws_what_the_chip_draws(self, monkeypatch):
        """A star, a rename, a character saved a screen below shows on top."""
        built = _built(monkeypatch)
        (redraw,) = bound(built, "screen-now")
        chip = [outputs for dependency in bound(built, "to-conversation")
                for fn, _, outputs in views_in(dependency.kwargs)
                if fn is chat._conversation_cards]

        assert redraw.kwargs["fn"] is chat._conversation_cards
        assert len(chip) == 1
        assert ids_of(redraw.kwargs["outputs"]) == ids_of(chip[0])
        assert len(redraw.kwargs["outputs"]) == len(chat._conversation_cards("", ""))

    def test_the_editor_s_save_draws_the_card_and_the_rows_again(self, monkeypatch):
        built = _built(monkeypatch)
        (drawn,) = bound(built, "system-now")

        assert drawn.kwargs["fn"] is chat._system_views
        assert ids_of(drawn.kwargs["outputs"]) == [ui.ident("chat", "system-card"),
                                                   ui.ident("chat", "character-texts")]

    def test_a_character_row_chooses_through_talking_to(self, monkeypatch):
        built = _built(monkeypatch)
        (chosen,) = bound(built, "character-now")

        assert chosen.kwargs["fn"] is chat._character_pressed
        assert ids_of(chosen.kwargs["inputs"]) == [ui.ident("chat", "who"),
                                                   ui.ident("chat", "character-at")]
        assert ids_of(chosen.kwargs["outputs"]) == [ui.ident("chat", "who")]

    def test_back_from_the_top_closes_the_pop_up(self, monkeypatch):
        """The page takes a person's ‹ below the top for a step; at the top
        the button's own handler closes, as a tap outside's press does."""
        built = _built(monkeypatch)
        (closing,) = bound(built, "conversation-back")

        assert closing.kwargs["fn"] is chat._close_screens

    def test_the_hidden_parts_are_hidden(self, monkeypatch):
        built = _built(monkeypatch)

        for name in ("screen-now", "system-now", "character-at", "character-now"):
            assert _by_id(built, name).visible is False, name
        assert ui.classes("quiet") == _by_id(built, "conversation-nav").elem_classes


class TestAValueTypedIsTheValueKept:
    def test_every_keeping_event_sends_the_latest_once_the_last_has_answered(self, monkeypatch):
        """Gradio drops an event fired while the last one is still pending (its
        ``once``): a number typed into a slider's box -- one ``input`` a key --
        kept its first digit, "0" of "0.9", on a real Gradio 4.40 page. Every
        control of the thread's and of the defaults' sends the latest instead,
        once the last has answered (``always_last``)."""
        built = _built(monkeypatch)
        keeping = {}
        for one in built:
            for dependency in getattr(one, "_dependencies", []):
                name = getattr(dependency.kwargs.get("fn"), "__name__", "")
                if dependency.kind in ("input", "release") and name.startswith(
                        ("_generation_chosen_", "_defaults_chosen_")):
                    keeping.setdefault(name, []).append(dependency.kwargs.get("trigger_mode"))

        assert len(keeping) == 2 * len(chat.GENERATION_CHOSEN)
        assert {mode for modes in keeping.values() for mode in modes} == {"always_last"}


class TestAnEmotionPressedShowsNoSpinner:
    def test_choosing_or_adding_an_emotion_draws_no_progress_of_gradios(self, monkeypatch):
        """The emotion's status is one line, and the stylesheet keeps it that
        height while a press's answer is on its way (Gradio would make it 96 px:
        docs/07 §49). Gradio's spinner over it would stand out over the rows
        for the round trip, so the choice and the additions draw none, as the
        update after them does not."""
        built = _built(monkeypatch)
        shown = {}
        for one in built:
            for dependency in getattr(one, "_dependencies", []):
                name = getattr(dependency.kwargs.get("fn"), "__name__", "")
                if name in ("_emotion_pressed", "_emotion_added"):
                    shown.setdefault(name, []).append(dependency.kwargs.get("show_progress"))

        assert shown == {"_emotion_pressed": ["hidden"], "_emotion_added": ["hidden", "hidden"]}
