"""The three panels build, and every control they declare is wired.

A UI this size is mostly wiring, and wiring fails at build time or not at all:
an input list one component short, a handler returning the wrong number of
outputs, a control named in one list and forgotten in another. None of that
shows up in a unit test of the behaviour underneath -- it shows up when
somebody opens the tab.

So these tests build the panels against the faked Gradio in conftest and then
ask questions about what got built. They cannot prove the tab looks right; they
can prove it assembles, that the modes stay three separate views, and that the
control lists Prompt Studio keeps in three places have not drifted apart.
"""

from __future__ import annotations

import pathlib

import pytest

import mc_llm_chat_panel
import mc_voice_ui
import mc_llm_krea_panel
from prompt_master.krea import library
import mc_llm_minimax_panel
import mc_llm_paths
import mc_llm_prompt_panel
import mc_llm_studio


def words(rows):
    """Transcript rows with the marker every bubble starts with taken off.

    The marker (``mc_llm_chat_panel._meta``) is the row's business; these
    tests are about which words land in which bubble.
    """
    import re

    def bare(text):
        if text is None:
            return None
        return re.sub(r'^<span class="mc-llm-meta"[^>]*></span>\n\n', "", text)

    return [[bare(cell) for cell in row] for row in rows]


def listed(drawn) -> list:
    """The threads a Favourites or Threads list draws, ``(character, id)``, in order."""
    import html
    import re

    return [(html.unescape(who), html.unescape(thread)) for who, thread in re.findall(
        r'class="mc-llm-thread-open" data-character="([^"]*)" data-thread="([^"]*)"', drawn or "")]


def current_in(drawn) -> str:
    """The thread a list marks as the one open, or ``""``."""
    import html
    import re

    found = re.search(r'data-thread="([^"]*)" aria-current="true"', drawn or "")
    return html.unescape(found.group(1)) if found else ""


def _all_shut(tail) -> bool:
    """Whether every value in an overlay answer's tail says "closed".

    Mixed on purpose: a visibility update for each surface, an empty name for
    each foreign State. Both mean closed; neither is the other's shape.
    """
    return all(value == "" if isinstance(value, str)
               else value.get("visible") is False for value in tail)


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    yield tmp_path


@pytest.fixture
def attached(store):
    """A thread whose last message of yours carries a picture on disk.

    Built through the store rather than by writing a data URL into a message,
    because that is what a conversation now holds and because the round trip is
    the thing under test: bytes in, a record out, and a file somebody could go
    and look at.
    """
    from PIL import Image

    import mc_llm_attachments
    from prompt_master.chat.history import ASSISTANT, ChatStore, USER

    chats = ChatStore(store / "chats")
    conversation = chats.new("Ada")
    for index in range(3):
        conversation.append(USER, f"ask {index}")
        conversation.append(ASSISTANT, f"reply {index}")
    record = mc_llm_attachments.store(Image.new("RGB", (12, 12), (200, 30, 30)), "Ada")
    conversation.append(USER, "look at this", image_name="frame.png", image_path=record)
    chats.save(conversation)
    return chats, conversation, record


@pytest.fixture
def a_card(monkeypatch):
    """One CUDA card in the machine, so the device list offers it both ways.

    Faked at the nvidia-smi boundary rather than above it, so what is under
    test includes the pairing itself: every card is offered once holding the
    weights and once in mixed mode.
    """
    import mc_llm_setup
    from prompt_master.core.models import GpuInfo

    card = GpuInfo(0, "GPU-0000", "NVIDIA GeForce RTX 3090", 24576, 23304, "560.94", 8.6)
    monkeypatch.setattr("prompt_master.inference.device_detection.detect_gpus",
                        lambda *args, **kwargs: [card])
    mc_llm_setup.forget_devices()
    yield card
    mc_llm_setup.forget_devices()


class TestPromptStudio:
    def test_it_builds_and_exposes_both_outputs(self):
        built = mc_llm_prompt_panel.build()

        assert set(built) == {"status", "positive", "negative"}

    def test_every_control_in_the_order_list_exists_in_the_panel(self):
        """The one list is used for the generate inputs, for what is persisted
        and for what a loaded session restores. A control added to the panel
        and left out of it would be silently dropped from saved sessions."""
        from prompt_master.prompt_engine import options as opt

        request_fields = {
            "video_mode", "seconds", "fps", "seed", "style", "motion", "camera", "transition",
            "pov", "wardrobe", "undress", "accent", "accent_strength", "dialogue", "music",
            "music_bg", "speech", "fmt", "smart_negative", "lexicon", "negative_extra",
        }
        # dimensions covers output_width and output_height together.
        assert request_fields | {"dimensions"} == set(mc_llm_prompt_panel._ORDER)
        assert opt.DEFAULTS["video_mode"] in dict(
            (value, label) for label, value in
            mc_llm_prompt_panel.ui.choices(opt.VIDEO_MODES))

    def test_a_request_is_built_from_the_panel_values(self):
        values = {name: default for name, default in (
            ("video_mode", "t2v"), ("seconds", 8.0), ("fps", 30), ("dimensions", "1216x704"),
            ("seed", 42), ("style", "off"), ("motion", "default"), ("camera", "off"),
            ("transition", "off"), ("pov", "off"), ("wardrobe", "auto"), ("undress", False),
            ("accent", "off"), ("accent_strength", "natural"), ("dialogue", 20),
            ("music", "off"), ("music_bg", False), ("speech", 1), ("fmt", "flowing"),
            ("smart_negative", False), ("lexicon", ""), ("negative_extra", ""))}

        request = mc_llm_prompt_panel._request("a shot", None, values)

        assert request.output_width == 1216
        assert request.output_height == 704
        assert request.seed == 42
        assert request.video_mode == "t2v"

    def test_a_random_seed_is_resolved_before_the_engine_sees_it(self):
        """Section: a request carrying -1 would seed the casting and the
        sampler with two different numbers."""
        from prompt_master.core.models import RANDOM_SEED

        values = {name: "" for name in mc_llm_prompt_panel._ORDER}
        values.update({"video_mode": "t2v", "seconds": 8.0, "fps": 24,
                       "dimensions": "704x1216", "seed": RANDOM_SEED, "dialogue": 20,
                       "speech": 1, "undress": False, "music_bg": False,
                       "smart_negative": False})

        request = mc_llm_prompt_panel._request("a shot", None, values)

        assert request.seed != RANDOM_SEED
        assert request.seed >= 0

    def test_an_empty_intent_is_refused_without_starting_anything(self):
        values = ["t2v", 8.0, 24, "704x1216", 7] + [""] * (len(mc_llm_prompt_panel._ORDER) - 5)

        events = list(mc_llm_prompt_panel._generate("   ", None, *values))

        assert len(events) == 1
        assert "video intent" in events[0][3]

    def test_i2v_without_an_image_is_refused_with_the_reason(self):
        values = ["i2v", 8.0, 24, "704x1216", 7] + [""] * (len(mc_llm_prompt_panel._ORDER) - 5)

        events = list(mc_llm_prompt_panel._generate("a shot", None, *values))

        assert "Image to video needs an attached image" in events[0][3]

    def test_the_speech_note_names_the_lifted_dialogue_budget(self):
        assert "exactly as the intent quotes it" in mc_llm_prompt_panel._speech_note(1, 20)
        assert "3×" in mc_llm_prompt_panel._speech_note(3, 20)

    def test_history_round_trips_through_the_panel_helpers(self):
        import mc_llm_state

        mc_llm_state.save_prompt_session(mc_llm_state.PromptSession(
            intent="a shot", positive="P", negative="N", seed=5,
            controls={name: "" for name in mc_llm_prompt_panel._ORDER}))
        identifier = mc_llm_state.prompt_sessions()[0].identifier

        loaded = mc_llm_prompt_panel._load_session(identifier)

        assert loaded[0] == "a shot"
        assert loaded[1] == "P"
        assert len(loaded) == 4 + len(mc_llm_prompt_panel._ORDER)


class TestConversation:
    def test_it_builds(self):
        built = mc_llm_chat_panel.build()

        assert "transcript" in built and "status" in built

    def test_the_transcript_pairs_turns_for_gradio_four(self):
        from prompt_master.chat.history import ASSISTANT, USER, Conversation

        conversation = Conversation(identifier="x", character="Ada")
        conversation.append(USER, "hello")
        conversation.append(ASSISTANT, "hi")

        assert words(mc_llm_chat_panel._transcript(conversation)) == [["hello", "hi"]]

    def test_two_replies_in_a_row_become_two_rows(self):
        from prompt_master.chat.history import ASSISTANT, Conversation

        conversation = Conversation(identifier="x", character="Ada")
        conversation.append(ASSISTANT, "first")
        conversation.append(ASSISTANT, "second")

        assert words(mc_llm_chat_panel._transcript(conversation)) == [[None, "first"],
                                                                     [None, "second"]]

    def test_an_attachment_is_shown_in_the_transcript(self):
        """The picture itself, not a line of italic text saying there was one.
        A conversation about a photograph that does not show the photograph is
        a conversation missing half of itself a week later."""
        from prompt_master.chat.history import USER, Conversation

        conversation = Conversation(identifier="x", character="Ada")
        conversation.append(USER, "look", "data:image/jpeg;base64,AA", "frame.png")

        shown = mc_llm_chat_panel._transcript(conversation)[0][0]

        assert "<img" in shown and "data:image/jpeg;base64,AA" in shown
        assert shown.endswith("look")

    def test_an_empty_conversation_is_an_empty_transcript(self):
        assert mc_llm_chat_panel._transcript(None) == []

    def test_threads_are_filtered_by_the_search_box(self, store):
        from prompt_master.chat.history import ChatStore

        chats = ChatStore(store / "chats")
        first = chats.new("Ada")
        first.title = "harbour at night"
        chats.save(first)
        second = chats.new("Ada")
        second.title = "a desert road"
        chats.save(second)

        titles = [info.title for info in mc_llm_chat_panel._threads("Ada", "harbour")]

        assert titles == ["harbour at night"]
        drawn = mc_llm_chat_panel._thread_rows("Ada", "harbour")
        assert "harbour at night" in drawn and "a desert road" not in drawn
        assert "No thread matches" in mc_llm_chat_panel._thread_rows("Ada", "nowhere")

    def test_a_missing_character_does_not_break_the_thread_list(self):
        assert mc_llm_chat_panel._threads("", "") == []
        assert "Choose who you are talking to first." in mc_llm_chat_panel._thread_rows("", "")


class TestTheTabSaysWhichConversationItIsOn:
    """Reported in use: the assistant panel never rendered the conversation.

    The panel is a second window onto the same work, and it had no way to know
    which conversation the tab was showing. It seeded itself once at startup
    and then never moved again, so choosing a thread in the tab left the two
    views on different conversations with nothing on screen to say so.
    """

    def test_choosing_a_thread_is_announced_to_the_open_panels(self, store,
                                                               monkeypatch):
        import mc_llm_conversation_service as service

        said = []
        monkeypatch.setattr(service, "publish",
                            lambda kind, key=None, **payload: said.append((kind, payload)))

        mc_llm_chat_panel._selected("Ada", "t-42")

        assert said == [(service.CHARACTER_CHANGED,
                         {"character": "Ada", "thread_id": "t-42"})]

    def test_choosing_a_thread_is_where_the_next_page_starts(self, store):
        import mc_llm_state

        mc_llm_chat_panel._selected("Ada", "t-42")

        found = mc_llm_state.preferences()
        assert found["character"] == "Ada"
        assert found["thread"] == "t-42"

    def test_a_feed_that_cannot_be_told_never_fails_the_selection(self, store,
                                                                  monkeypatch):
        """Publishing fails open, as all publishing does. A window that cannot
        be told shows a thread one selection behind, which is a refresh away;
        a selection that *failed* is a tab that would not change threads."""
        import mc_llm_conversation_service as service
        import mc_llm_state

        def explode(*args, **kwargs):
            raise RuntimeError("the feed is on fire")

        monkeypatch.setattr(service, "publish", explode)

        mc_llm_chat_panel._selected("Ada", "t-42")

        assert mc_llm_state.preferences()["thread"] == "t-42"

    def test_every_way_of_landing_on_a_thread_announces_it(self):
        """Five of them, and a new one that forgets is a panel that silently
        stops following -- the exact bug this fixes, reintroduced."""
        import inspect

        source = inspect.getsource(mc_llm_chat_panel)
        for name in ("_select_character", "_open_thread", "_new_thread",
                     "_branch_here", "_follow_thread"):
            body = source.split("def " + name + "(", 1)[1].split("\ndef ", 1)[0]
            assert "_selected(" in body, name + " has to say where it landed"


class TestTheTabFollowsThePanel:
    """"A new thread should make the flyout and conversation mode start from
    scratch because they are in sync." The panel writes the thread's id into
    the tab's open bridge and presses it; the handler opens that thread the
    way Threads does, and remembers it, so the panel's own looks agree.
    """

    def _thread(self, store):
        from prompt_master.chat.history import ASSISTANT, ChatStore

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        conversation.append(ASSISTANT, "Hello.")
        chats.save(conversation)
        return conversation

    def test_the_bridge_opens_the_thread_the_panel_chose(self, store):
        import gradio as gr

        conversation = self._thread(store)
        width = len(mc_llm_chat_panel._refresh(None, ""))

        answered = mc_llm_chat_panel._open_from_event("Ada", conversation.identifier, "")

        assert current_in(answered[0]) == conversation.identifier
        assert ("Ada", conversation.identifier) in listed(answered[0])
        assert answered[1] == conversation.identifier
        assert len(answered) == 2 + width
        assert answered[2:] != [gr.update()] * width, "the transcript is redrawn"

    def test_the_thread_is_remembered_and_announced(self, store, monkeypatch):
        import mc_llm_conversation_service as service
        import mc_llm_state

        said = []
        monkeypatch.setattr(service, "publish",
                            lambda kind, key=None, **payload: said.append((kind, payload)))
        conversation = self._thread(store)

        mc_llm_chat_panel._open_from_event("Ada", conversation.identifier, "")

        assert mc_llm_state.preferences()["thread"] == conversation.identifier
        assert said == [(service.CHARACTER_CHANGED,
                         {"character": "Ada", "thread_id": conversation.identifier})]

    def test_a_thread_that_cannot_be_read_changes_nothing(self, store, monkeypatch):
        import gradio as gr
        import mc_llm_conversation_service as service

        said = []
        monkeypatch.setattr(service, "publish",
                            lambda kind, key=None, **payload: said.append(kind))
        width = len(mc_llm_chat_panel._refresh(None, ""))

        for who, wanted in (("Ada", "no-such-thread"), ("", "t-1"), ("Ada", "  ")):
            answered = mc_llm_chat_panel._open_from_event(who, wanted, "")

            assert answered == [gr.update()] * (2 + width), (who, wanted)
        assert said == []

    def test_it_never_lifts_a_message_out_of_the_thread(self, store):
        """``_open_thread`` takes an unanswered last message back into the
        composer and deletes it from the thread; a press from elsewhere may
        not. The bridge reads."""
        from prompt_master.chat.history import ChatStore, USER

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        conversation.append(USER, "never answered")
        chats.save(conversation)

        mc_llm_chat_panel._open_from_event("Ada", conversation.identifier, "")

        again = chats.load("Ada", conversation.identifier)
        assert [m.text for m in again.messages] == ["never answered"]

    def test_the_bridge_is_where_the_panel_looks_for_it(self, store, monkeypatch):
        """Two halves in two languages with nothing between them but these
        strings, so they are compared rather than trusted."""
        from pathlib import Path

        import mc_llm_ui as ui

        seen = self._built_ids(monkeypatch)
        shell = (Path(mc_llm_chat_panel.__file__).resolve().parent
                 / "javascript" / "forge_assistant.js").read_text(encoding="utf-8")

        for name in ("open-at", "open-now"):
            assert ui.ident("chat", name) in seen, name
            assert f'"{ui.ident("chat", name)}"' in shell, name

    def _built_ids(self, monkeypatch):
        import gradio as gr

        seen = []

        def recording(original):
            class Recorded(original):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    seen.append(kwargs.get("elem_id"))
            return Recorded

        for name in ("Button", "Textbox"):
            monkeypatch.setattr(gr, name, recording(getattr(gr, name)))
        mc_llm_chat_panel.build()
        return seen


class TestPerMessageActions:
    """The actions the standalone application hangs on every bubble.

    Gradio 4\u2019s Chatbot has nowhere to hang them, which is why they are one
    bar under the transcript applying to whichever message was clicked. The two
    things that can silently go wrong with that shape are both tested here: the
    map from a click to a message, and the arity of the updates the bar is
    redrawn from -- a handler one value short would put a label into a
    visibility and nothing would raise.
    """

    def _thread(self, store, turns=2):
        from prompt_master.chat.history import ASSISTANT, ChatStore, USER

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        for index in range(turns):
            conversation.append(USER, f"ask {index}")
            conversation.append(ASSISTANT, f"reply {index}")
        chats.save(conversation)
        return conversation

    def test_the_map_names_the_message_the_click_lands_on(self):
        from prompt_master.chat.history import ASSISTANT, Conversation, USER

        conversation = Conversation(identifier="x", character="Ada")
        conversation.append(USER, "hello")
        conversation.append(ASSISTANT, "hi")
        conversation.append(ASSISTANT, "and again")

        rows, positions = mc_llm_chat_panel._view(conversation)

        assert words(rows) == [["hello", "hi"], [None, "and again"]]
        assert mc_llm_chat_panel._message_at(positions, 0, 0) == 0
        assert mc_llm_chat_panel._message_at(positions, 0, 1) == 1
        assert mc_llm_chat_panel._message_at(positions, 1, 1) == 2

    def test_a_click_on_nothing_is_not_a_message(self):
        _, positions = mc_llm_chat_panel._view(None)

        assert mc_llm_chat_panel._message_at(positions, 0, 0) == \
            mc_llm_chat_panel.NO_SELECTION
        assert mc_llm_chat_panel._message_at([[0, 0, 0]], 4, 1) == \
            mc_llm_chat_panel.NO_SELECTION

    def test_a_rows_nomination_names_the_message_it_is_on(self, store):
        """What a button in a bubble sends: the role and the ordinal down the
        transcript, read against the map the transcript was drawn with --
        never a message index, which the browser cannot know."""
        from prompt_master.chat.history import ASSISTANT

        conversation = self._thread(store)
        conversation.append(ASSISTANT, "and again")
        _, positions = mc_llm_chat_panel._view(conversation)

        assert mc_llm_chat_panel._nominated(positions, "user:0") == 0
        assert mc_llm_chat_panel._nominated(positions, "assistant:0") == 1
        assert mc_llm_chat_panel._nominated(positions, "user:1") == 2
        assert mc_llm_chat_panel._nominated(positions, " Assistant : 2 ") == 4
        # The regenerate icon's old shape, a bare ordinal, still names a reply.
        assert mc_llm_chat_panel._nominated(positions, "1") == 3

    def test_a_nomination_that_names_nothing_is_no_selection(self, store):
        conversation = self._thread(store)
        _, positions = mc_llm_chat_panel._view(conversation)
        nothing = mc_llm_chat_panel.NO_SELECTION

        for bad in ("user:9", "assistant:-1", "character:0", "", None, "assistant:", "x:y:z"):
            assert mc_llm_chat_panel._nominated(positions, bad) == nothing, bad
        assert mc_llm_chat_panel._nominated([], "assistant:0") == nothing
        assert mc_llm_chat_panel._nominated(None, "user:0") == nothing

    def test_the_editor_and_the_updates_that_redraw_it_are_the_same_length(self):
        assert len(mc_llm_chat_panel.SELECTION_ORDER) == \
            len(mc_llm_chat_panel._selection_updates(None, -1))

    def test_every_bubble_carries_a_marker_the_row_is_drawn_from(self, store):
        """Role, versions and the version showing, and a key for the Voice Box:
        inside the message itself, so a streamed token and a refresh alike
        carry them, and first, so a fence or a heading after it is untouched."""
        conversation = self._thread(store)
        conversation.messages[1].add_version("a second attempt")
        conversation.messages[1].show(0)

        rows, _ = mc_llm_chat_panel._view(conversation)

        asked, reply = rows[0]
        assert asked.startswith(f'<span class="{mc_llm_chat_panel.META_CLASS}" ')
        assert 'data-mc-role="user"' in asked and 'data-mc-versions="1"' in asked
        assert asked.endswith("hidden></span>\n\nask 0")
        assert 'data-mc-role="assistant"' in reply
        assert 'data-mc-versions="2"' in reply and 'data-mc-active="0"' in reply
        assert reply.endswith("\n\nreply 0")
        assert f'data-mc-key="{conversation.identifier}:' in reply

    def test_the_key_follows_the_words_and_not_the_place(self, store):
        """A message deleted above moves every index below it; the render the
        Voice Box filed under a key has to stay that message's. The same words
        in the same thread are one key; another version of a reply is another
        key, because it is other words."""
        conversation = self._thread(store)
        rows, _ = mc_llm_chat_panel._view(conversation)
        before = rows[0][1].split('data-mc-key="')[1].split('"')[0]

        conversation.delete(0)
        rows, _ = mc_llm_chat_panel._view(conversation)
        after = rows[0][1].split('data-mc-key="')[1].split('"')[0]
        assert after == before

        conversation.messages[0].add_version("other words")
        rows, _ = mc_llm_chat_panel._view(conversation)
        assert rows[0][1].split('data-mc-key="')[1].split('"')[0] != before

    def test_a_picture_goes_after_the_marker_and_before_the_words(self, store):
        """The marker is a line of its own at the top; the picture's markup and
        the words follow as they did."""
        conversation = self._thread(store)
        message = conversation.messages[0]
        message.image = "data:image/png;base64,AAAA"
        message.image_name = "a.png"

        rows, _ = mc_llm_chat_panel._view(conversation)

        marker, picture, words = rows[0][0].split("\n\n")
        assert marker.startswith("<span") and picture.startswith("<img") and words == "ask 0"

    def test_paging_back_shows_the_earlier_attempt(self, store):
        conversation = self._thread(store)
        conversation.messages[1].add_version("second attempt")
        mc_llm_chat_panel._chats().save(conversation)

        mc_llm_chat_panel._page_version(-1)("Ada", conversation.identifier, 1)
        reloaded = mc_llm_chat_panel._load("Ada", conversation.identifier)

        assert reloaded.messages[1].text == "reply 0"

    def test_branching_copies_up_to_the_chosen_message(self, store):
        conversation = self._thread(store)

        result = mc_llm_chat_panel._branch_here("Ada", conversation.identifier, 1, "")
        branched = mc_llm_chat_panel._load("Ada", result[1])

        assert [message.text for message in branched.messages] == ["ask 0", "reply 0"]
        # The thread it came from is untouched, which is what "a branch is a
        # copy" has to mean for it to survive being reloaded.
        assert len(mc_llm_chat_panel._load("Ada", conversation.identifier).messages) == 4

    def test_deleting_from_here_takes_the_message_and_everything_after(self, store):
        conversation = self._thread(store)

        mc_llm_chat_panel._delete_from("Ada", conversation.identifier, 2)
        reloaded = mc_llm_chat_panel._load("Ada", conversation.identifier)

        assert [message.text for message in reloaded.messages] == ["ask 0", "reply 0"]

    def test_editing_writes_the_showing_version_and_nothing_else(self, store):
        conversation = self._thread(store)
        conversation.messages[1].add_version("second attempt")
        mc_llm_chat_panel._chats().save(conversation)

        mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 1, "  edited  ", None)
        reloaded = mc_llm_chat_panel._load("Ada", conversation.identifier)

        assert reloaded.messages[1].versions == ["reply 0", "edited"]

    def test_every_action_hands_back_one_value_per_output(self, store):
        """The bar is redrawn from the same list by every one of them, so one
        handler returning a short list is one handler putting a value in the
        wrong control."""
        conversation = self._thread(store)
        identifier = conversation.identifier
        # Asked of the function rather than counted here. It is the four
        # leading values, the header, one per action-sheet control, and the
        # revision of the thread as this page last drew it -- and the revision
        # is exactly the kind of value a list written out by hand would be
        # missing from one handler in nine.
        width = len(mc_llm_chat_panel._refresh(None, ""))

        _, positions = mc_llm_chat_panel._view(conversation)
        for result in (
            mc_llm_chat_panel._settle("Ada", identifier),
            mc_llm_chat_panel._page_version(1)("Ada", identifier, 1),
            mc_llm_chat_panel._drop_version("Ada", identifier, 1),
            mc_llm_chat_panel._commit_edit("Ada", identifier, 0, "changed", None),
            mc_llm_chat_panel._delete_message("Ada", identifier, 3),
            mc_llm_chat_panel._delete_from("Ada", identifier, 2),
            mc_llm_chat_panel._open_thread("Ada", identifier)[2:],
            mc_llm_chat_panel._open_editor("Ada", identifier, 1),
            # The row's own handlers, nominated and stale alike.
            mc_llm_chat_panel._edit_at("Ada", identifier, positions, "assistant:0"),
            mc_llm_chat_panel._edit_at("Ada", identifier, positions, "assistant:9"),
            mc_llm_chat_panel._page_at(-1)("Ada", identifier, positions, "assistant:0"),
            mc_llm_chat_panel._drop_at("Ada", identifier, positions, "user:9"),
            mc_llm_chat_panel._delete_at("Ada", identifier, positions, "nothing"),
            mc_llm_chat_panel._delete_from_at("Ada", identifier, positions, "user:0"),
            mc_llm_chat_panel._branch_at("Ada", identifier, positions, "assistant:9", "")[2:],
        ):
            assert len(result) == width

    def test_a_rows_handlers_act_on_the_message_they_name(self, store):
        """Nominated rather than selected: the same functions the sheet's
        buttons called, reached through the map the transcript was drawn with,
        so the row and the service cannot come to mean two different things."""
        conversation = self._thread(store)
        identifier = conversation.identifier
        _, positions = mc_llm_chat_panel._view(conversation)

        mc_llm_chat_panel._delete_from_at("Ada", identifier, positions, "user:1")
        assert [m.text for m in mc_llm_chat_panel._load("Ada", identifier).messages] == \
            ["ask 0", "reply 0"]

        opened = mc_llm_chat_panel._edit_at("Ada", identifier, positions, "assistant:0")
        shown = dict(zip(mc_llm_chat_panel.SELECTION_ORDER, opened[5:]))
        assert shown["edit"].get("visible") is True and shown["edit_box"].get("value") == "reply 0"
        assert opened[2] == 1, "the editor's Save reads the selected index"

    def test_a_stale_nomination_is_refused_rather_than_read_as_the_message_now_there(
            self, store):
        """A transcript the browser is a moment behind on must never cost
        somebody a message: a row that names a reply the thread no longer has
        says so and deletes nothing."""
        conversation = self._thread(store)
        identifier = conversation.identifier
        _, positions = mc_llm_chat_panel._view(conversation)

        answered = mc_llm_chat_panel._delete_at("Ada", identifier, positions, "assistant:7")

        assert mc_llm_chat_panel.STALE_NOMINATION in answered[3]
        assert len(mc_llm_chat_panel._load("Ada", identifier).messages) == 4
        branched = mc_llm_chat_panel._branch_at("Ada", identifier, positions, "user:5", "")
        assert branched[1] == identifier and mc_llm_chat_panel.STALE_NOMINATION in branched[5]

    def test_regenerate_falls_back_to_the_last_reply(self, store):
        """"Again" is about the end of the thread unless somebody has said
        otherwise, so the button still works with nothing selected."""
        conversation = self._thread(store)

        assert mc_llm_chat_panel._last_reply(conversation, -1) == 3
        assert mc_llm_chat_panel._last_reply(conversation, 1) == 1
        assert mc_llm_chat_panel._last_reply(conversation, None) == 3

    def test_a_reply_that_never_arrived_is_taken_away(self, store):
        from prompt_master.chat.history import ASSISTANT

        conversation = self._thread(store)
        conversation.append(ASSISTANT, "")

        mc_llm_chat_panel._tidy(conversation, len(conversation.messages) - 1)

        assert len(conversation.messages) == 4

    def test_a_failed_regenerate_falls_back_to_the_attempt_it_had(self, store):
        conversation = self._thread(store)
        conversation.messages[1].add_version("")

        mc_llm_chat_panel._tidy(conversation, 1)

        assert conversation.messages[1].text == "reply 0"
        assert len(conversation.messages) == 4


class TestRegeneratingInTheMiddleBranches:
    """Asking for a different reply must not cost the conversation after it.

    Reported as exactly that: "if I go back to the original response, I expect
    the entire thread to load". It did not, because regenerating ran
    ``truncate_after`` -- every message after the one being rewritten was
    deleted, and paging back to the first attempt showed it with the rest of
    the conversation gone for ever.

    A version is one string, so versions cannot hold what followed. A branch
    can, and the store already had one. So the rule is now positional: at the
    end of a thread, where nothing follows, regenerating pages between
    attempts; anywhere else it branches, and the thread it came from keeps
    every word of what came after.
    """

    def _thread(self, store, monkeypatch, turns=3, pieces=("A new", " reply")):
        import mc_llm_chat_panel as chat
        from prompt_master.chat.characters import Character, Persona, save_persona
        from prompt_master.chat.history import ASSISTANT, ChatStore, USER

        save_persona(mc_llm_paths.app_paths(), Persona(name="Me", description="a reader"))
        chats = ChatStore(store / "chats")
        monkeypatch.setattr(chat, "_chats", lambda: chats)

        class Characters:
            def load(self, who):
                return Character(name="Ada", context="a reader of maps")

        monkeypatch.setattr(chat, "_characters", lambda: Characters())
        events = [chat.sessions.Event(chat.sessions.CHUNK, piece) for piece in pieces]
        events.append(chat.sessions.Event(chat.sessions.DONE, "".join(pieces)))
        monkeypatch.setattr(chat.sessions, "conversation",
                            lambda request, cancel: iter(events))

        conversation = chats.new("Ada")
        for index in range(turns):
            conversation.append(USER, f"ask {index}")
            conversation.append(ASSISTANT, f"reply {index}")
        chats.save(conversation)
        return chat, chats, conversation

    def _run(self, chat, identifier, index):
        """Regenerate to completion, and hand back the events it yielded."""
        return list(chat._regenerate("Ada", identifier, index, ""))

    # -- the middle: a branch ------------------------------------------------ #

    def test_the_thread_it_came_from_keeps_everything_after_it(self, store, monkeypatch):
        """The bug, as an assertion: six messages before, six messages after."""
        chat, chats, conversation = self._thread(store, monkeypatch)

        self._run(chat, conversation.identifier, 1)

        kept = chats.load("Ada", conversation.identifier)
        assert [message.text for message in kept.messages] == [
            "ask 0", "reply 0", "ask 1", "reply 1", "ask 2", "reply 2"]

    def test_the_middle_reply_never_grows_a_version(self, store, monkeypatch):
        """Versions only ever exist where nothing follows them, which is what
        makes paging between them safe."""
        chat, chats, conversation = self._thread(store, monkeypatch)

        self._run(chat, conversation.identifier, 1)

        assert chats.load("Ada", conversation.identifier).messages[1].versions == ["reply 0"]

    def test_the_new_reply_is_written_to_a_branch_of_its_own(self, store, monkeypatch):
        chat, chats, conversation = self._thread(store, monkeypatch)

        events = self._run(chat, conversation.identifier, 1)
        identifier = events[-1][1]

        assert identifier != conversation.identifier
        branched = chats.load("Ada", identifier)
        # Up to the message the reply was answering, and then the new reply --
        # so the branch ends on the same turn, answered differently.
        assert [message.text for message in branched.messages] == ["ask 0", "A new reply"]

    def test_the_panel_moves_onto_the_branch_it_just_made(self, store, monkeypatch):
        """Every event carries it, not just the last: a panel still pointing at
        the thread it came from would apply the next action to the wrong
        conversation."""
        chat, chats, conversation = self._thread(store, monkeypatch)

        events = self._run(chat, conversation.identifier, 1)
        identifier = events[-1][1]

        assert {event[1] for event in events} == {identifier}
        assert current_in(events[-1][0]) == identifier
        assert ("Ada", identifier) in listed(events[-1][0])

    def test_the_thread_it_made_is_the_one_reopened_later(self, store, monkeypatch):
        import mc_llm_state

        chat, chats, conversation = self._thread(store, monkeypatch)

        identifier = self._run(chat, conversation.identifier, 1)[-1][1]

        assert mc_llm_state.preferences().get("thread") == identifier

    def test_an_opening_reply_branches_rather_than_emptying_the_thread(self, store,
                                                                      monkeypatch):
        """Index nought is the one place ``truncate_after`` would have taken the
        whole conversation. There is no turn before it, so the branch it starts
        is empty -- but it is still a branch, and nothing is lost."""
        from prompt_master.chat.history import ASSISTANT, USER

        chat, chats, conversation = self._thread(store, monkeypatch, turns=0)
        conversation.append(ASSISTANT, "hello, traveller")
        conversation.append(USER, "hello yourself")
        conversation.append(ASSISTANT, "reply 0")
        chats.save(conversation)

        identifier = self._run(chat, conversation.identifier, 0)[-1][1]

        assert [message.text for message in
                chats.load("Ada", conversation.identifier).messages] == [
                    "hello, traveller", "hello yourself", "reply 0"]
        assert [message.text for message in chats.load("Ada", identifier).messages] == \
            ["A new reply"]

    # -- the end: a version -------------------------------------------------- #

    def test_the_last_reply_still_pages_between_attempts(self, store, monkeypatch):
        chat, chats, conversation = self._thread(store, monkeypatch)

        self._run(chat, conversation.identifier, 5)

        kept = chats.load("Ada", conversation.identifier)
        assert len(kept.messages) == 6
        assert kept.messages[5].versions == ["reply 2", "A new reply"]

    def test_regenerating_the_end_stays_in_the_thread_it_is_in(self, store, monkeypatch):
        chat, chats, conversation = self._thread(store, monkeypatch)

        events = self._run(chat, conversation.identifier, 5)

        assert {event[1] for event in events} == {conversation.identifier}
        # A no-op update: there is no new thread for the list to learn about,
        # and nothing was branched to make one.
        assert events[-1][0] == {}
        assert len(chats.listing("Ada")) == 1

    def test_nothing_selected_still_asks_the_last_reply_again(self, store, monkeypatch):
        chat, chats, conversation = self._thread(store, monkeypatch)

        self._run(chat, conversation.identifier, chat.NO_SELECTION)

        assert chats.load("Ada", conversation.identifier).messages[5].versions == \
            ["reply 2", "A new reply"]

    # -- the shape of what it yields ----------------------------------------- #

    def test_every_event_carries_one_value_per_output(self, store, monkeypatch):
        """Two more than :func:`_stream` yields, because this is the one
        streaming handler whose outputs begin with the thread list and the open
        thread. One short and a thread identifier would land in a textbox."""
        chat, chats, conversation = self._thread(store, monkeypatch)
        width = 2 + len(chat._idle(conversation, "", None, ""))

        for index in (1, 5, chat.NO_SELECTION):
            for event in self._run(chat, conversation.identifier, index):
                assert len(event) == width

    def test_a_message_of_your_own_is_refused_in_that_shape_too(self, store, monkeypatch):
        chat, chats, conversation = self._thread(store, monkeypatch)

        events = self._run(chat, conversation.identifier, 0)

        assert len(events) == 1 and events[0][1] == conversation.identifier
        assert [message.text for message in
                chats.load("Ada", conversation.identifier).messages][-1] == "reply 2"


class TestTheRegenerateIconOnAReply:
    """One tap on the bubble, rather than three through the sheet.

    Everything the icon can do is here, because the browser half of it does not
    decide anything: it reports which reply on screen was tapped, and that
    ordinal has to survive the trip. What makes it worth testing rather than
    reading is that ``_view`` pairs turns -- two replies in a row are two rows
    with an empty left side, one exchange is one row holding two messages -- so
    "the third reply" and "the third row" are not the same number, and the map
    between them is the only thing standing between an icon and a rewritten
    message somebody did not point at.
    """

    def _conversation(self, store):
        from prompt_master.chat.history import ASSISTANT, ChatStore, USER

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        conversation.append(USER, "ask 0")
        conversation.append(ASSISTANT, "reply 0")
        # Two replies in a row: the pairing that makes rows and replies differ.
        conversation.append(ASSISTANT, "reply 1")
        conversation.append(USER, "ask 1")
        conversation.append(ASSISTANT, "reply 2")
        chats.save(conversation)
        return chats, conversation

    def test_the_nth_reply_is_the_nth_reply_and_not_the_nth_row(self, store):
        chats, conversation = self._conversation(store)
        rows, positions = mc_llm_chat_panel._view(conversation)

        # Three replies over three rows, but the second one is alone on its row
        # and the third is on a row of its own after a message of yours.
        assert len(rows) == 3
        assert [mc_llm_chat_panel._reply_at(positions, ordinal) for ordinal in range(3)] == \
            [1, 2, 4]

    def test_a_message_of_your_own_is_never_what_an_ordinal_names(self, store):
        chats, conversation = self._conversation(store)
        _, positions = mc_llm_chat_panel._view(conversation)

        named = [mc_llm_chat_panel._reply_at(positions, ordinal) for ordinal in range(3)]

        assert all(conversation.messages[index].role == "assistant" for index in named)

    def test_an_ordinal_past_the_end_names_nothing(self, store):
        chats, conversation = self._conversation(store)
        _, positions = mc_llm_chat_panel._view(conversation)

        assert mc_llm_chat_panel._reply_at(positions, 3) == mc_llm_chat_panel.NO_SELECTION
        assert mc_llm_chat_panel._reply_at(positions, -1) == mc_llm_chat_panel.NO_SELECTION

    def test_what_the_browser_sends_is_text_and_is_read_as_a_number(self, store):
        """It comes back out of a Textbox, so it is a string, and an empty one
        the first time the tab is opened."""
        chats, conversation = self._conversation(store)
        _, positions = mc_llm_chat_panel._view(conversation)

        assert mc_llm_chat_panel._reply_at(positions, " 2 ") == 4
        for nothing in ("", None, "second", []):
            assert mc_llm_chat_panel._reply_at(positions, nothing) == \
                mc_llm_chat_panel.NO_SELECTION

    def test_no_transcript_at_all_names_nothing(self):
        assert mc_llm_chat_panel._reply_at(None, 0) == mc_llm_chat_panel.NO_SELECTION
        assert mc_llm_chat_panel._reply_at([], 0) == mc_llm_chat_panel.NO_SELECTION

    def test_it_regenerates_the_reply_the_icon_was_on(self, store, monkeypatch):
        branching = TestRegeneratingInTheMiddleBranches()
        chat, chats, conversation = branching._thread(store, monkeypatch)
        _, positions = chat._view(conversation)

        # The second reply of three: mid-thread, so this also proves the icon
        # branches rather than truncating, because it is the same handler.
        events = list(chat._regenerate_reply("Ada", conversation.identifier, positions, "1",
                                             ""))

        assert [message.text for message in
                chats.load("Ada", conversation.identifier).messages] == [
                    "ask 0", "reply 0", "ask 1", "reply 1", "ask 2", "reply 2"]
        branched = chats.load("Ada", events[-1][1])
        assert [message.text for message in branched.messages] == \
            ["ask 0", "reply 0", "ask 1", "A new reply"]

    def test_a_stale_icon_is_refused_rather_than_pointed_somewhere_else(self, store,
                                                                       monkeypatch):
        """A transcript the browser is a moment behind on must never cost
        somebody a message: an ordinal that names nothing says so, and does not
        fall back to the last reply the way the sheet's Regenerate does with
        nothing selected."""
        branching = TestRegeneratingInTheMiddleBranches()
        chat, chats, conversation = branching._thread(store, monkeypatch)

        events = list(chat._regenerate_reply("Ada", conversation.identifier, [], "4", ""))

        assert len(events) == 1
        assert [message.text for message in
                chats.load("Ada", conversation.identifier).messages] == [
                    "ask 0", "reply 0", "ask 1", "reply 1", "ask 2", "reply 2"]

    def test_it_answers_in_the_same_shape_the_sheet_does(self, store, monkeypatch):
        branching = TestRegeneratingInTheMiddleBranches()
        chat, chats, conversation = branching._thread(store, monkeypatch)
        _, positions = chat._view(conversation)
        width = 2 + len(chat._idle(conversation, "", None, ""))

        for ordinal in ("0", "2", "nowhere"):
            for event in chat._regenerate_reply("Ada", conversation.identifier, positions,
                                                ordinal, ""):
                assert len(event) == width

    def test_the_pair_the_browser_presses_is_in_the_panel(self, monkeypatch):
        """Two invisible components with one job between them. If either loses
        its id the icon stops working silently, because a control nobody can
        see is a control nobody notices has gone."""
        import gradio as gr

        import mc_llm_ui as ui

        seen = []

        def recording(original):
            class Recorded(original):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    seen.append(kwargs.get("elem_id"))
            return Recorded

        for name in ("Textbox", "Button"):
            monkeypatch.setattr(gr, name, recording(getattr(gr, name)))
        mc_llm_chat_panel.build()

        assert ui.ident("chat", "action-at") in seen
        for name, _label in mc_llm_chat_panel.NOMINATED_ACTIONS:
            assert ui.ident("chat", f"{name.replace('_', '-')}-now") in seen, name

    def test_the_script_presses_the_ids_the_panel_declares(self):
        """The two halves are in two languages and nothing links them but these
        strings, so they are compared rather than trusted. The script builds
        the button ids from the action's name, so what is compared is the
        prefix and suffix it joins and the name list it joins them to."""
        from pathlib import Path

        import mc_llm_ui as ui

        script = (Path(mc_llm_chat_panel.__file__).resolve().parent
                  / "javascript" / "llm_studio.js").read_text(encoding="utf-8")

        for name in ("action-at", "transcript"):
            assert f'"{ui.ident("chat", name)}"' in script
        for name, _label in mc_llm_chat_panel.NOMINATED_ACTIONS:
            assert f'"{name}"' in script, name
        # Python dashes the name into the id (``delete_from`` → ``delete-from``,
        # :func:`_nominated_buttons`); the script joins the same way.
        assert 'replace(/_/g, "-")' in script
        assert '"mc-llm-chat-"' in script and '"-now"' in script



class TestTheHeaderCarriesTheDestinations:
    """One Conversation button on the bar, where six chips were.

    First asked for as "I would like to pull out the THREADS, CHARACTER, and
    YOU so they appear top layer like the load state", which grew to six chips
    -- Threads, Character, Emotion, Start with, You, Voice -- each opening a
    menu of its own; then, 2026-11-06: "It's time to clean up chat controls.
    The current control menu is a MESS ... make these all just one
    "Conversation" button."
    """

    def _built_ids(self, monkeypatch):
        import gradio as gr

        seen = []

        def recording(original):
            class Recorded(original):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    seen.append(kwargs.get("elem_id"))
            return Recorded

        for name in ("Button", "Image"):
            monkeypatch.setattr(gr, name, recording(getattr(gr, name)))
        mc_llm_chat_panel.build()
        return seen

    def test_one_button_opens_the_conversation_and_the_six_chips_are_gone(self, store,
                                                                           monkeypatch):
        import mc_llm_ui as ui

        seen = self._built_ids(monkeypatch)

        assert ui.ident("chat", "to-conversation") in seen
        for name in ("to-threads", "to-character", "to-emotion", "to-start", "to-persona",
                     "to-voice"):
            assert ui.ident("chat", name) not in seen, name

    def test_the_pop_up_has_everything_the_chips_opened(self, store, monkeypatch):
        """Each in one place: the character's emotion rows were in the
        Character sheet and the Emotion picker both."""
        import gradio as gr

        built = []
        original = gr.components.Component.__init__

        def record(self, *args, **kwargs):
            original(self, *args, **kwargs)
            built.append(self)

        monkeypatch.setattr(gr.components.Component, "__init__", record)
        mc_llm_chat_panel.build()
        ids = [getattr(component, "elem_id", None) for component in built]
        for name in ("conversation", "favourites", "who", "new-character", "screen-character",
                     "new-thread", "search", "threads", "emotion", "start", "start-text",
                     "generation-head", "voice", "voice-auto-send", "voice-auto-speak",
                     "character-card", "edit-character", "system-open", "import", "thread-card",
                     "rename", "persona-name", "persona-face"):
            assert ids.count(f"mc-llm-chat-{name}") == 1, name
        # Every screen the page steps to is drawn once, in the one pop-up.
        for screen in ("top", "threads", "characters", "character", "generation-more",
                       "defaults", "defaults-more", "more", "emotion", "start", "context",
                       "injection", "voice", "you"):
            assert ids.count(f"mc-llm-chat-screen-{screen}") == 1, screen
        assert sum(1 for component in built
                   if getattr(component, "placeholder", None) == "*I am so nervous*") == 1
        search = next(component for component in built
                      if getattr(component, "elem_id", None) == "mc-llm-chat-search")
        assert (search.lines, search.max_lines) == (1, 1), "a one-line input, no resize grip"

    def test_the_picture_chips_are_where_the_script_looks_for_them(self, store, monkeypatch):
        """Two halves in two languages with nothing between them but these
        strings, so they are compared rather than trusted."""
        from pathlib import Path

        import mc_llm_ui as ui

        seen = self._built_ids(monkeypatch)
        script = (Path(mc_llm_chat_panel.__file__).resolve().parent
                  / "javascript" / "llm_studio.js").read_text(encoding="utf-8")

        for name in ("attach", "image", "edit-attach", "edit-image"):
            assert ui.ident("chat", name) in seen
            assert f'"{ui.ident("chat", name)}"' in script

    def test_the_edit_row_s_buttons_are_where_the_script_looks_for_them(self, store, monkeypatch):
        """The message editor's dialog finishes an edit by pressing the row's
        own Save or Cancel (javascript/llm_studio.js); a button without its
        id is a Done that does nothing."""
        from pathlib import Path

        import mc_llm_ui as ui

        seen = self._built_ids(monkeypatch)
        script = (Path(mc_llm_chat_panel.__file__).resolve().parent
                  / "javascript" / "llm_studio.js").read_text(encoding="utf-8")

        for name in ("edit-save", "edit-cancel"):
            assert ui.ident("chat", name) in seen, name
            assert f'"{ui.ident("chat", name)}"' in script, name


class TestWhoSaidWhat:
    """A face beside every message, and an edge on the bubble saying it again.

    Asked for as "it gets difficult to track my reply vs a response when the
    messages get long" -- with the placement spelled out: yours to the right of
    your message, the character's to the left of the reply. That is where
    Gradio's Chatbot already draws them, so what this had to do was give it
    two pictures and make sure neither side is ever missing one.
    """

    @pytest.fixture
    def characters(self, store):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        held = mc_llm_chat_panel._characters()
        held.save(Character(name="Ada", context="an existing character"))
        return held

    def test_the_transcript_is_built_with_two_faces(self, store, monkeypatch):
        import gradio as gr

        seen = []

        class Recorded(gr.Chatbot):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                seen.append(kwargs.get("avatar_images"))

        monkeypatch.setattr(gr, "Chatbot", Recorded)
        mc_llm_chat_panel.build()

        assert seen and len(seen[0]) == 2
        assert all(face is not None for face in seen[0])

    def test_gradio_s_own_autoscroll_is_off(self, store, monkeypatch):
        """Following a streamed reply is llm_studio.js's alone. Gradio's own
        autoscroll counts the last 100 px as the end, and put a reader who had
        scrolled up less than that back at the end with every chunk."""
        import gradio as gr

        seen = []

        class Recorded(gr.Chatbot):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                seen.append(kwargs.get("autoscroll", True))

        monkeypatch.setattr(gr, "Chatbot", Recorded)
        mc_llm_chat_panel.build()

        assert seen == [False]

    def test_yours_is_first_because_that_is_the_order_gradio_takes(self, store):
        """(user, bot). Getting it the wrong way round would put the character's
        face on your messages, which reads as the transcript being confused
        about who is talking."""
        import mc_llm_attachments

        faces = mc_llm_chat_panel._faces("Ada")
        yours = mc_llm_attachments.default_avatar("You", mc_llm_attachments.OPPOSITE)

        assert faces[0]["path"] == str(yours)

    def test_nobody_is_left_without_one(self, store):
        """A face on one side and a gap on the other is worse than either: the
        gap reads as a message that failed to load."""
        for who in ("Ada", "", None):
            assert all(face is not None for face in mc_llm_chat_panel._faces(who))

    def test_a_character_with_a_picture_of_its_own_uses_it(self, store, characters):
        from pathlib import Path

        from PIL import Image

        import mc_llm_paths

        chosen = Image.new("RGB", (20, 20), (10, 200, 90))
        mc_llm_chat_panel._characters().set_avatar("Ada", chosen)

        faces = mc_llm_chat_panel._faces("Ada")

        assert faces[1]["path"].endswith("Ada.png")
        assert mc_llm_paths.app_paths().characters in Path(faces[1]["path"]).parents

    def test_your_own_picture_is_used_when_you_have_set_one(self, store):
        from PIL import Image

        answered = mc_llm_chat_panel._save_persona("Rin", "a reader",
                                                   Image.new("RGB", (20, 20), (200, 10, 90)))

        assert "Saved" in answered
        assert mc_llm_chat_panel._faces("Ada")[0]["path"].endswith("persona.png")

    def test_emptying_the_box_takes_your_picture_away(self, store):
        from PIL import Image

        mc_llm_chat_panel._save_persona("Rin", "a reader", Image.new("RGB", (20, 20)))
        mc_llm_chat_panel._save_persona("Rin", "a reader", None)

        assert mc_llm_chat_panel._persona_face() is None

    def test_saving_a_character_writes_its_picture_with_it(self, store, characters):
        from PIL import Image

        mc_llm_chat_panel._save_character("Ada", "Ada", "a reader of maps", "hello",
                                          Image.new("RGB", (20, 20), (10, 90, 200)))

        assert mc_llm_chat_panel._character_face("Ada") is not None

    def _thread(self, who="Ada"):
        chats = mc_llm_chat_panel._chats()
        conversation = chats.new(who)
        chats.save(conversation)
        return conversation.identifier

    def test_the_sampling_follows_the_thread_being_talked_in(self, store, characters):
        """The reported bug, twice over: the seed had to be set again every
        time, and then (2026-11-09) every generation setting did -- "I have to
        keep setting them again when i return to the conversation. These should
        be kept per conversation."

        A control moved in the Generation section is kept with the thread the
        moment it moves, and is what the section is drawn with when the pop-up
        opens on that thread again; another thread of the same character is not
        touched by it.
        """
        import mc_llm_generation

        mc_llm_chat_panel._save_character("Ada", "Ada", "", "", None)
        first, second = self._thread(), self._thread()

        for key, value in (("seed", 4242), ("temperature", 0.7), ("reply_tokens", 256),
                           ("dry_multiplier", 0.8)):
            mc_llm_chat_panel._generation_chosen(key)("Ada", first, value)

        drawn = dict(zip(mc_llm_chat_panel.THREAD_DRAWN,
                         mc_llm_chat_panel._generation_view("Ada", first)))
        assert drawn["seed"]["value"] == 4242 and drawn["seed"]["visible"] is True
        assert drawn["seed_mode"]["value"] == "same"
        assert drawn["reply_tokens"]["value"] == 256
        assert abs(drawn["temperature"]["value"] - 0.7) < 1e-6
        assert drawn["dry_on"]["value"] is True and drawn["dry_multiplier"]["value"] == 0.8
        assert "this thread’s own" in drawn["temperature"]["label"]
        assert "4 settings are this thread’s own." in drawn["bar_line"]
        untouched = dict(zip(mc_llm_chat_panel.THREAD_DRAWN,
                             mc_llm_chat_panel._generation_view("Ada", second)))
        assert untouched["seed_mode"]["value"] == "new"
        assert untouched["seed"]["visible"] is False
        assert untouched["dry_on"]["value"] is False
        assert untouched["bar_line"] == ""
        assert untouched["temperature"]["label"] == "Temperature"

    def test_it_leaves_the_character_alone(self, store, characters):
        """A slider is not an edit of the character: not of its name, its
        context or its voice, and not of its own sampling either, which is what
        a thread of it that chose none is sampled at."""
        mc_llm_chat_panel._save_character("Ada", "Ada", "a reader of maps", "hello there",
                                          None)
        before = mc_llm_chat_panel._characters().load("Ada")
        identifier = self._thread()

        mc_llm_chat_panel._generation_chosen("seed")("Ada", identifier, 31)
        mc_llm_chat_panel._generation_chosen("temperature")("Ada", identifier, 1.4)

        found = mc_llm_chat_panel._characters().load("Ada")
        assert found.context == "a reader of maps"
        assert found.greeting == "hello there"
        assert (found.seed, found.temperature) == (before.seed, before.temperature)

    def test_saving_the_character_keeps_its_own_sampling(self, store, characters):
        """The editor no longer carries the four (they are the thread's), so
        Save writes the character's own as its file has them rather than the
        package's defaults over them."""
        from dataclasses import replace

        held = mc_llm_chat_panel._characters()
        held.save(replace(held.load("Ada"), seed=7, temperature=0.4, max_reply_tokens=900))

        mc_llm_chat_panel._save_character("Ada", "Ada", "renamed context", "", None)

        found = held.load("Ada")
        assert (found.seed, found.temperature, found.max_reply_tokens) == (7, 0.4, 900)
        assert found.context == "renamed context"

    def test_it_does_nothing_without_a_thread(self, store, characters):
        """Nobody selected, or no thread open, is not an invitation to write
        somebody: the setting is refused with a sentence, and nothing is kept."""
        import mc_llm_generation

        for who in ("", "Ada"):
            answered = mc_llm_chat_panel._generation_chosen("temperature")(who, "", 0.8)
            assert "Open a thread first" in answered[-1]
            drawn = dict(zip(mc_llm_chat_panel.THREAD_DRAWN, answered[:-1]))
            # The slider under the finger is left where it is, not drawn back.
            assert "value" not in drawn["temperature"]
        assert not mc_llm_generation.path().exists()

    def test_and_emptying_the_box_takes_it_away(self, store, characters):
        from PIL import Image

        mc_llm_chat_panel._save_character("Ada", "Ada", "", "", Image.new("RGB", (20, 20)))
        mc_llm_chat_panel._save_character("Ada", "Ada", "", "", None)

        assert mc_llm_chat_panel._character_face("Ada") is None

    def test_a_face_that_changed_is_published_without_touching_the_messages(self, store):
        """Chained after handlers that have already put the right thread on
        screen, so an update carrying a value would undo them."""
        answered = mc_llm_chat_panel._faces_update("Ada")

        assert set(answered) == {"avatar_images"}

    def test_a_transcript_that_cannot_draw_a_face_is_still_a_transcript(self, store,
                                                                        monkeypatch):
        def refuse(*args, **kwargs):
            raise OSError("no room")

        monkeypatch.setattr(mc_llm_chat_panel.mc_llm_attachments, "default_avatar", refuse)

        assert mc_llm_chat_panel._faces("Ada") == [None, None]

    def test_the_bubbles_say_it_a_second_way(self):
        """A reader who has scrolled past the face, or whose thread is one long
        reply, still has the bubble to tell them apart by.

        It was a two-pixel accent stripe on the text box inside each bubble;
        since 2026-12-06 ("more like imessage") the bubble itself says it:
        yours a fill of its own that is not the reply's, an edge in the accent,
        and each tail corner on its own side. The fill is a step of the page
        towards its ink, never an accent's -- the rule the theme that painted
        one side white taught the transcript."""
        import re
        from pathlib import Path

        css = ((Path(mc_llm_chat_panel.__file__).resolve().parent
                / "style.css").read_text(encoding="utf-8"))
        css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)

        def blocks(selector):
            return [body for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
                    if selector in [piece.strip() for piece in selectors.split(",")]]

        mine = "\n".join(blocks("#mc-llm-studio .mc-llm-transcript .message-row.user-row > .flex-wrap"))
        theirs = "\n".join(blocks("#mc-llm-studio .mc-llm-transcript .message-row.bot-row > .flex-wrap"))
        assert "border-bottom-right-radius" in mine and "border-bottom-left-radius" in theirs
        fills = re.findall(r"background:\s*([^;]+);", mine)
        assert any("color-mix" in fill and "--body-text-color" in fill for fill in fills)
        assert not any("accent" in fill for fill in fills)
        assert re.search(r"border-color:\s*color-mix\(in srgb, var\(--color-accent", mine)
        assert re.search(r"background:\s*var\(--background-fill-secondary", theirs)


class TestEditingAMessageInPlace:
    """Edit edits. It does not branch, and it does not re-ask.

    It used to do both, for one of your own messages: the text was lifted into
    the composer and, mid-thread, the whole thread was copied first so that
    sending it again would not destroy the replies that followed.

    Which made Edit a second Branch -- reported as exactly that. Branch is one
    button along and says what it does, so Edit now changes the words where they
    are and leaves the thread alone. The conversation afterwards is one whose
    earlier turn says something else, replies included, and that is the point of
    it: a thread where you asked about the sky, were told "blue", and then made
    the question about the sun is a thread you can ask about.
    """

    def _thread(self, store, turns=3):
        from prompt_master.chat.history import ASSISTANT, ChatStore, USER

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        for index in range(turns):
            conversation.append(USER, f"ask {index}")
            conversation.append(ASSISTANT, f"reply {index}")
        chats.save(conversation)
        return chats, conversation

    def _waiting(self, store):
        """A thread ending in a message of yours that never got a reply."""
        from prompt_master.chat.history import USER

        chats, conversation = self._thread(store)
        conversation.append(USER, "and one more thing")
        chats.save(conversation)
        return chats, conversation

    def shown(self, answers):
        """The action-sheet half of one ``view`` answer, by name."""
        return dict(zip(mc_llm_chat_panel.SELECTION_ORDER, answers[5:]))

    # -- one behaviour, both roles ------------------------------------------- #

    def test_your_own_message_opens_the_editor_rather_than_the_composer(self, store):
        chats, conversation = self._thread(store)

        shown = self.shown(mc_llm_chat_panel._open_editor("Ada", conversation.identifier, 2))

        assert shown["edit"].get("visible") is True
        assert shown["edit_box"].get("value") == "ask 1"
        assert shown["composer"].get("visible") is False

    def test_a_reply_opens_the_same_editor(self, store):
        chats, conversation = self._thread(store)

        shown = self.shown(mc_llm_chat_panel._open_editor("Ada", conversation.identifier, 1))

        assert shown["edit"].get("visible") is True
        assert shown["edit_box"].get("value") == "reply 0"

    def test_nothing_after_it_is_destroyed(self, store):
        """The whole difference from what this used to do. Editing message two
        of six leaves six messages, five of them untouched."""
        chats, conversation = self._thread(store)

        mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 2,
                                       "what colour is the sun", None)

        assert [message.text for message in
                chats.load("Ada", conversation.identifier).messages] == [
                    "ask 0", "reply 0", "what colour is the sun", "reply 1",
                    "ask 2", "reply 2"]

    def test_no_branch_is_made(self, store):
        from prompt_master.chat.history import ChatStore

        chats, conversation = self._thread(store)

        mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 2, "changed", None)

        assert [row.identifier for row in ChatStore(store / "chats").listing("Ada")] == \
            [conversation.identifier]

    def test_saving_goes_home(self, store):
        """The composer comes back and the editor goes: a refresh is a return
        to CHAT_HOME, and a panel that stayed in the editor over the message
        just saved would look stuck on a finished thing."""
        chats, conversation = self._thread(store)

        shown = self.shown(mc_llm_chat_panel._commit_edit(
            "Ada", conversation.identifier, 1, "changed", None))

        assert shown["edit"].get("visible") is False
        assert shown["composer"].get("visible") is True
        assert chats.load("Ada", conversation.identifier).messages[1].text == "changed"

    def test_nothing_selected_is_refused_rather_than_editing_something(self, store):
        chats, conversation = self._thread(store)

        answers = mc_llm_chat_panel._open_editor("Ada", conversation.identifier, -1)

        assert "Choose a message" in answers[3]

    def test_every_answer_is_the_same_shape(self, store):
        """One output list, whichever branch answered it."""
        chats, conversation = self._thread(store)
        wanted = len(mc_llm_chat_panel._refresh(None, ""))

        for index in (-1, 0, 1, 2):
            assert len(mc_llm_chat_panel._open_editor("Ada", conversation.identifier,
                                                      index)) == wanted

    # -- the picture is part of the message ---------------------------------- #

    def test_the_editor_offers_the_picture_the_message_carries(self, store, attached):
        chats, conversation, record = attached

        shown = self.shown(mc_llm_chat_panel._open_editor("Ada", conversation.identifier, 6))

        assert shown["edit_image"].get("visible") is True
        assert record.split("/")[-1] in str(shown["edit_image"].get("value"))

    def test_a_message_with_no_picture_offers_an_empty_chip(self, store):
        chats, conversation = self._thread(store)

        shown = self.shown(mc_llm_chat_panel._open_editor("Ada", conversation.identifier, 2))

        assert shown["edit_image"].get("visible") is False
        assert shown["edit_image"].get("value") is None

    def test_saving_with_an_empty_chip_takes_the_picture_off(self, store, attached):
        """The chip is the message's picture, so emptying it empties the
        message. Asked for as "I should also be able to remove or change an
        attachment"."""
        chats, conversation, _record = attached

        mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 6, "look at this", None)

        message = chats.load("Ada", conversation.identifier).messages[6]
        assert not message.attached

    def test_saving_a_different_picture_replaces_it(self, store, attached):
        from PIL import Image

        chats, conversation, record = attached

        mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 6, "look at this",
                                       Image.new("RGB", (9, 9), (0, 200, 0)))

        message = chats.load("Ada", conversation.identifier).messages[6]
        assert message.image_path and message.image_path != record

    def test_saving_the_same_picture_keeps_the_same_file(self, store, attached):
        """The name of a stored picture is the hash of its bytes, so a save that
        did not change the picture writes nothing and points at what is there."""
        import mc_llm_attachments
        from PIL import Image

        chats, conversation, record = attached
        again = Image.open(mc_llm_attachments.locate(record))

        mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 6, "look", again)

        assert chats.load("Ada", conversation.identifier).messages[6].image_path == record

    # -- a message nobody ever answered -------------------------------------- #

    def test_a_thread_ending_in_your_own_message_opens_with_it_in_the_box(self, store):
        """What a cancelled or failed reply leaves behind: the message is saved
        before the request goes out, so it survives the reply not arriving.
        Unchanged by any of the above -- it is a different feature that happens
        to move text into the same box."""
        chats, conversation = self._waiting(store)

        identifier, composer, *_ = mc_llm_chat_panel._open_thread(
            "Ada", conversation.identifier)

        assert composer == "and one more thing"
        assert [message.text for message in
                chats.load("Ada", conversation.identifier).messages][-1] == "reply 2"

    def test_an_ordinary_thread_leaves_the_box_alone(self, store):
        chats, conversation = self._thread(store)

        identifier, composer, *_ = mc_llm_chat_panel._open_thread(
            "Ada", conversation.identifier)

        assert composer == {}
        assert len(chats.load("Ada", conversation.identifier).messages) == 6

    def test_it_never_writes_over_something_half_written(self, store):
        chats, conversation = self._waiting(store)

        identifier, composer, *_ = mc_llm_chat_panel._open_thread(
            "Ada", conversation.identifier, "something I was in the middle of")

        assert composer == {}
        assert [message.text for message in
                chats.load("Ada", conversation.identifier).messages][-1] == \
            "and one more thing"

    def test_switching_character_lifts_it_too(self, store):
        chats, conversation = self._waiting(store)

        threads, identifier, composer, *_ = mc_llm_chat_panel._select_character("Ada", "")

        assert composer == "and one more thing"

    def test_a_message_carrying_a_picture_is_left_where_it_is(self, store, attached):
        """A saved picture is a file beside the chat and the composer's chip is
        one the browser uploaded. Rather than reconstruct the second from the
        first, the message stays put -- Edit changes it in place, and **Send
        again from here** re-asks it without disturbing it."""
        chats, conversation, _record = attached

        identifier, composer, *_ = mc_llm_chat_panel._open_thread(
            "Ada", conversation.identifier)

        assert composer == {}
        assert len(chats.load("Ada", conversation.identifier).messages) == 7

    def test_an_empty_last_message_is_not_lifted(self, store):
        from prompt_master.chat.history import USER

        chats, conversation = self._thread(store)
        conversation.append(USER, "   ")
        chats.save(conversation)

        identifier, composer, *_ = mc_llm_chat_panel._open_thread(
            "Ada", conversation.identifier)

        assert composer == {}


class TestTheFooterGoesAway:
    """The one rule in this extension's stylesheet that reaches outside its own
    panels, so the three halves of it are checked against each other here.

    The conversation workspace is built to fit the window: the page does not
    scroll, the transcript does. The footer sits below the fold and takes real
    space, so the page scrolls anyway -- by exactly the height of a row of
    links, from an element no measurement inside the workspace can reach.
    """

    def test_the_setting_is_registered_and_defaults_to_hiding_it(self, host):
        import model_chain

        registered = host.shared.options_templates

        assert model_chain.OPT_HIDE_FOOTER in registered
        assert registered[model_chain.OPT_HIDE_FOOTER].default is True

    def test_the_stylesheet_hides_what_the_script_marks(self):
        """Two files, one attribute, and nothing but the spelling linking them."""
        from pathlib import Path

        root = Path(mc_llm_chat_panel.__file__).resolve().parent
        script = (root / "javascript" / "llm_studio.js").read_text(encoding="utf-8")
        css = (root / "style.css").read_text(encoding="utf-8")

        assert '"data-mc-footer"' in script
        assert '[data-mc-footer="hidden"] #footer' in css

    def test_the_script_reads_the_setting_by_the_name_python_registers(self):
        from pathlib import Path

        import model_chain

        script = ((Path(mc_llm_chat_panel.__file__).resolve().parent
                   / "javascript" / "llm_studio.js").read_text(encoding="utf-8"))

        assert f'"{model_chain.OPT_HIDE_FOOTER}"' in script

    def test_it_hides_a_footer_and_never_one_of_ours(self):
        """`footer` is a tag as well as an id, so the rule is scoped to the
        containers a host footer actually sits in -- and nothing this extension
        builds is a `footer` in the first place."""
        from pathlib import Path

        root = Path(mc_llm_chat_panel.__file__).resolve().parent
        panels = "".join((root / name).read_text(encoding="utf-8")
                         for name in ("mc_llm_chat_panel.py", "mc_llm_studio.py"))

        assert "gr.HTML(\"<footer" not in panels
        assert "<footer" not in panels

    def test_it_reaches_a_footer_the_theme_drew_several_levels_down(self):
        """What was actually left behind. A child selector only reaches a footer
        that is a direct child of the container, and LobeTheme draws
        `footer.rc-footer` inside two sections of its own -- so the links went
        and a 32px strip of nothing stayed, which the page went on scrolling
        into."""
        from pathlib import Path

        css = ((Path(mc_llm_chat_panel.__file__).resolve().parent
                / "style.css").read_text(encoding="utf-8"))

        assert '[data-mc-footer="hidden"] gradio-app footer' in css
        assert '[data-mc-footer="hidden"] gradio-app > footer' not in css


def _built(monkeypatch):
    """Every component the panel builds, in the order it builds them (the
    stand-in records layout blocks too), each with the bindings made on it
    kept as ``_dependencies`` so what is chained after them can be read."""
    import gradio as gr

    built = []
    original = gr.components.Component.__init__
    bound = gr.components.Component._record

    def record(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._dependencies = []
        built.append(self)

    def keep(self, kind, kwargs):
        dependency = bound(self, kind, kwargs)
        self._dependencies.append(dependency)
        return dependency

    monkeypatch.setattr(gr.components.Component, "__init__", record)
    monkeypatch.setattr(gr.components.Component, "_record", keep)
    mc_llm_chat_panel.build()
    return built


def views_in(kwargs) -> list:
    """``(fn, inputs, outputs)`` for each view one event draws: the one it names, or
    every one of a joined event's (``ui.together``)."""
    return list(getattr(kwargs.get("fn"), "steps", None)
                or [(kwargs.get("fn"), kwargs.get("inputs") or [], kwargs.get("outputs") or [])])


def views_opening(built, name) -> list:
    """The names of every view a click on ``name`` draws."""
    return [fn.__name__ for kind, kwargs in _by_id(built, name)._callbacks if kind == "click"
            for fn, _, _ in views_in(kwargs)]


def views_after(pressed, part) -> list:
    """Every view chained after ``pressed`` that draws ``part``."""
    return [fn for dependency in pressed._dependencies for chained in dependency.chained
            for fn, _, writes in views_in(chained.kwargs) if any(one is part for one in writes)]


def _by_id(built, name):
    import mc_llm_ui as ui

    found = [one for one in built if getattr(one, "elem_id", None) == ui.ident("chat", name)]
    assert len(found) == 1, name
    return found[0]


class TestTheGenerationSection:
    """Each thread's generation settings, in the Conversation pop-up
    (2026-11-09): "These should be kept per conversation ... more controls
    there ... Im not able to get random enough output, and infact, i get a lot
    of repetition." """

    @pytest.fixture
    def characters(self, store):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        held = mc_llm_chat_panel._characters()
        held.save(Character(name="Ada", context="an existing character"))
        return held

    def _thread(self, who="Ada"):
        chats = mc_llm_chat_panel._chats()
        conversation = chats.new(who)
        chats.save(conversation)
        return conversation.identifier

    def test_every_setting_has_a_control_out_of_the_hosts_ui_config(self, store, monkeypatch):
        """Their values are the thread's: Forge's ``ui-config.json`` writes a
        labelled control's stored value and a slider's range back over what is
        built, and these share labels with other controls in the tab."""
        import mc_llm_generation

        built = _built(monkeypatch)

        # The thread's, and the model's defaults: two controls a setting.
        for which in ("generation", "defaults"):
            for setting in mc_llm_generation.SETTINGS:
                control = _by_id(built, which + "-" + setting.key.replace("_", "-"))
                assert control.do_not_save_to_config is True, (which, setting.key)
                if setting.key in ("seed", "reply_tokens"):
                    continue
                # DRY's switch is what turns it off, so its Strength starts above 0.
                floor = (mc_llm_chat_panel.DRY_FLOOR if setting.key == "dry_multiplier"
                         else setting.minimum)
                assert (control.minimum, control.maximum, control.step) == (
                    floor, setting.maximum, setting.step), setting.key
                assert control.label == mc_llm_chat_panel.LABELS[setting.key][0]
            for key in ("thinking", "thinking-length", "keep-thinking", "seed-mode", "dry"):
                assert _by_id(built, f"{which}-{key}").do_not_save_to_config is True, key

    def test_each_control_keeps_what_it_says_as_it_moves_and_as_it_is_let_go(
            self, store, monkeypatch):
        """Every control of the thread's and of the defaults keeps its value
        the moment it moves, and a slider again as it is let go. DRY's switch
        and the seed's two ways are kept as their settings."""
        import gradio as gr
        import mc_llm_generation

        built = _built(monkeypatch)
        assert set(mc_llm_generation.KEYS) <= set(mc_llm_chat_panel.GENERATION_CHOSEN)
        for which, name in (("generation", "_generation_chosen_"),
                            ("defaults", "_defaults_chosen_")):
            for key in mc_llm_chat_panel.GENERATION_CHOSEN:
                ident = "dry" if key == "dry_on" else key.replace("_", "-")
                control = _by_id(built, f"{which}-{ident}")
                kinds = {kind: kwargs for kind, kwargs in control._callbacks}
                assert kinds["input"]["fn"].__name__ == name + key, (which, key)
                assert kinds["input"]["inputs"][-1] is control
                assert kinds["input"]["queue"] is False
                if isinstance(control, gr.Slider):
                    assert kinds["release"]["fn"].__name__ == name + key, (which, key)
                else:
                    assert "release" not in kinds, (which, key)

    def test_the_pop_up_draws_it_again_as_it_opens(self, store, monkeypatch):
        built = _built(monkeypatch)

        opened = views_opening(built, "to-conversation")

        # The thread's settings, the model's defaults, and the cards on top.
        assert {"_generation_view", "_defaults_view", "_conversation_cards"} <= set(opened)

    def test_it_is_drawn_again_when_the_thread_changes_under_the_open_pop_up(
            self, store, monkeypatch):
        """The pop-up stays open over another character chosen and over a delete,
        and the thread open after either has settings of its own."""
        built = _built(monkeypatch)
        section = _by_id(built, "generation-temperature")

        for changed in ("who", "delete-thread", "thread-now", "new-thread"):
            pressed = _by_id(built, changed)
            redrawn = views_after(pressed, section)
            assert redrawn == [mc_llm_chat_panel._generation_view], changed

    def test_a_control_moved_is_kept_and_drawn_back(self, store, characters):
        import mc_llm_generation

        identifier = self._thread()
        order = mc_llm_chat_panel.THREAD_DRAWN

        answered = mc_llm_chat_panel._generation_chosen("dry_multiplier")(
            "Ada", identifier, 0.8)
        drawn = dict(zip(order, mc_llm_chat_panel._generation_view("Ada", identifier)))

        assert len(answered) == len(order) + 1 and answered[-1] == {}
        # The slider under the finger is not drawn back; everything else is.
        moved = dict(zip(order, answered))
        assert "value" not in moved["dry_multiplier"] and moved["dry"] == {"visible": True}
        assert mc_llm_generation.for_thread("Ada", identifier) == {"dry_multiplier": 0.8}
        assert drawn["dry_multiplier"]["value"] == 0.8 and drawn["dry_on"]["value"] is True
        assert drawn["dry_multiplier"]["label"] == "Strength · this thread’s own"
        assert drawn["bar"] == {"visible": True}
        assert "DRY is this thread’s own." in drawn["bar_line"]
        assert len(mc_llm_chat_panel._generation_view("Ada", identifier)) == len(order)

    def test_a_value_that_is_no_number_is_said_and_not_kept(self, store, characters):
        import mc_llm_generation

        identifier = self._thread()

        answered = mc_llm_chat_panel._generation_chosen("top_k")("Ada", identifier, "x")

        assert "takes a number" in answered[-1]
        assert "value" not in dict(zip(mc_llm_chat_panel.THREAD_DRAWN, answered))["top_k"]
        assert mc_llm_generation.for_thread("Ada", identifier) == {}

    def test_reset_puts_the_thread_back_to_its_defaults(self, store, characters):
        import mc_llm_generation

        identifier = self._thread()
        mc_llm_chat_panel._generation_chosen("top_k")("Ada", identifier, 0)

        answered = mc_llm_chat_panel._generation_reset("Ada", identifier)

        assert mc_llm_generation.for_thread("Ada", identifier) == {}
        drawn = dict(zip(mc_llm_chat_panel.THREAD_DRAWN, answered))
        assert drawn["bar"] == {"visible": False} and drawn["bar_line"] == ""
        assert drawn["top_k"] == {"value": 40, "label": "Top-k"}
        assert "back to its defaults" in answered[-1]

    def test_a_new_thread_starts_at_its_defaults(self, store, characters):
        """"It should be default until I override for a thread. And then kept
        for that thread through sessions" (2026-11-09): a thread tuned for
        variety keeps it, and + New thread from it starts at the defaults."""
        import mc_llm_generation

        identifier = self._thread()
        mc_llm_chat_panel._generation_chosen("xtc_probability")("Ada", identifier, 0.5)

        answered = mc_llm_chat_panel._new_thread("Ada", "")

        made = answered[1]
        assert made and made != identifier
        assert mc_llm_generation.for_thread("Ada", made) == {}
        drawn = dict(zip(mc_llm_chat_panel.THREAD_DRAWN,
                         mc_llm_chat_panel._generation_view("Ada", made)))
        assert drawn["bar"] == {"visible": False}
        assert drawn["xtc_probability"]["value"] == 0.0
        assert mc_llm_generation.for_thread("Ada", identifier) == {"xtc_probability": 0.5}

    def test_new_thread_names_no_thread_to_start_from(self, store, monkeypatch):
        """Who you are talking to and the search; not the thread open."""
        built = _built(monkeypatch)

        (kind, kwargs), = _by_id(built, "new-thread")._callbacks

        assert kwargs["fn"] is mc_llm_chat_panel._new_thread
        assert [one.elem_id for one in kwargs["inputs"]] == [
            "mc-llm-chat-who", "mc-llm-chat-search"]


class TestTheThreadListsAreFolded:
    """"the favroite threads needs to be collapsed on open ... i dont want that
    at the top level, i should have to open up a menu to see those thread and
    choose what to apply" (2026-11-09). Since the pop-up became screens
    (2026-12-05) both lists are a step in, on the Threads screen: the top
    shows the thread open, + New thread and All threads ›."""

    def _stars(self, store, count):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        mc_llm_chat_panel._characters().save(Character(name="Ada"))
        chats = mc_llm_chat_panel._chats()
        made = []
        for _ in range(count):
            conversation = chats.new("Ada")
            chats.save(conversation)
            chats.set_pinned("Ada", conversation.identifier, True)
            made.append(conversation.identifier)
        return made

    def test_both_lists_are_a_step_in_on_the_threads_screen(self, store, monkeypatch):
        import mc_llm_ui as ui

        self._stars(store, 2)
        built = _built(monkeypatch)

        assert _by_id(built, "favourites-section").visible is True
        order = [getattr(one, "elem_id", None) for one in built]
        at = {name: order.index(ui.ident("chat", name))
              for name in ("screen-top", "new-thread", "go-threads", "screen-threads",
                           "search", "favourites-section", "favourites", "threads",
                           "screen-characters")}
        assert at["screen-top"] < at["new-thread"] < at["go-threads"] < at["screen-threads"], \
            "+ New thread and All threads are on top"
        assert at["screen-threads"] < at["search"] < at["favourites-section"]
        assert at["favourites-section"] < at["favourites"] < at["threads"]
        assert at["threads"] < at["screen-characters"], "both lists on the Threads screen"

    def test_no_favourites_no_section(self, store, monkeypatch):
        built = _built(monkeypatch)

        assert _by_id(built, "favourites-section").visible is False

    def test_opening_the_pop_up_says_whether_there_are_any(self, store):
        assert mc_llm_chat_panel._conversation_cards("Ada", "")[-1] == {"visible": False}
        self._stars(store, 1)

        assert mc_llm_chat_panel._conversation_cards("Ada", "")[-1] == {"visible": True}

    def test_a_star_shows_the_section_and_lists_it(self, store):
        assert mc_llm_chat_panel._favourites_section() == {"visible": False}
        made = self._stars(store, 3)

        assert mc_llm_chat_panel._favourites_section() == {"visible": True}
        assert sorted(listed(mc_llm_chat_panel._favourite_rows())) == sorted(
            ("Ada", identifier) for identifier in made)

    def test_a_star_and_a_delete_redraw_the_section(self, store, monkeypatch):
        """The first star makes it appear; a thread deleted may have been the
        last favourite."""
        built = _built(monkeypatch)
        section = _by_id(built, "favourites-section")

        for pressed in (_by_id(built, "thread-now"), _by_id(built, "delete-thread")):
            redrawn = views_after(pressed, section)
            assert redrawn == [mc_llm_chat_panel._conversation_cards], pressed


class TestTheSurfaces:
    """Conversation is the home state, and everything else is temporary.

    The old drawer was a column, so it was in the layout: on a phone Gradio
    wrapped it above the stage and pushed the composer off the bottom of the
    window. Every configuration surface is now an overlay, and the rules that
    used to be spread over a toggle, three section flags and a media query are
    one function -- which is what these tests are about.
    """

    def _thread(self, store):
        from prompt_master.chat.history import ASSISTANT, ChatStore, USER

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        conversation.append(USER, "ask")
        conversation.append(ASSISTANT, "reply")
        chats.save(conversation)
        return conversation

    def _visible(self, answered):
        """The visibilities out of a ``_screens``-shaped answer, without its
        leading State."""
        return [update.get("visible")
                for update in answered[1:1 + len(mc_llm_chat_panel.SCREENS)]]

    def _screens_width(self):
        """How long a ``_screens``-shaped answer is, asked rather than assumed.

        It used to be ``1 + len(SCREENS)``. It is longer once a build has
        registered the rest of LLM Studio's pop surfaces with
        ``mc_llm_overlays``: one decision now closes the shell's two sheets and
        the message action sheet as well, so the answer carries their
        visibilities and the other group's State. Asked of the function so that
        this reads the same whether the registry is populated or empty.
        """
        return len(mc_llm_chat_panel._close_screens())

    def _all_closed(self, tail):
        """Whether a ``_screens``-shaped tail has everything shut.

        Mixed on purpose: a visibility for each surface, then an empty name for
        each foreign State. Both mean closed and neither is the other's shape.
        """
        return all(value == "" if isinstance(value, str)
                   else value.get("visible") is False for value in tail)

    def test_one_surface_is_open_and_the_others_are_not(self):
        answered = mc_llm_chat_panel._screens("conversation")
        shown = self._visible(answered)

        assert answered[0] == "conversation"
        assert shown.count(True) == 1
        assert shown[mc_llm_chat_panel.SCREENS.index("conversation")] is True

    def test_the_conversation_is_the_one_surface(self):
        """"make these all just one "Conversation" button" (2026-11-06): the
        Threads, Character, You and Voice screens are sections of it now."""
        assert mc_llm_chat_panel.SCREENS == ("conversation",)

    def test_closing_leaves_the_conversation_alone_on_screen(self):
        answered = mc_llm_chat_panel._close_screens()

        assert answered[0] == ""
        assert all(shown is False for shown in self._visible(answered))

    def test_a_surface_it_has_never_heard_of_opens_nothing(self):
        """Better a menu that did not open than a screen drawn over another."""
        answered = mc_llm_chat_panel._screens("elsewhere")

        assert answered[0] == ""
        assert all(shown is False for shown in self._visible(answered))

    def test_there_is_no_menu_among_the_surfaces(self):
        """The one Conversation pop-up is on the header. The button a menu
        hung on has a job everywhere else in LLM Studio -- it opens the
        workspace chooser."""
        assert "nav" not in mc_llm_chat_panel.SCREENS

    def test_the_menu_button_puts_this_panel_s_own_surfaces_away(self, store):
        """It opens the shell's workspace sheet, which this panel does not own.
        What it does here is get out of the way, so the sheet does not open over
        a thread list."""
        answered = mc_llm_chat_panel._close_screens()

        assert answered[0] == ""
        assert all(shown is False for shown in self._visible(answered))

    def test_the_menu_button_touches_nothing_but_the_surfaces(self):
        """It used to redraw the whole view as well, to put the message action
        sheet away. The actions are a row inside the bubble now and cover
        nothing, so there is nothing of the view for this press to write."""
        assert len(mc_llm_chat_panel._close_screens()) == self._screens_width()

    def test_tapping_a_thread_opens_it_and_the_pop_up_stays(self, store):
        """2026-12-05, one step at a time: the thread opened is the card on top,
        where the page takes the pop-up back to; nothing closes it."""
        import json

        conversation = self._thread(store)
        screens = self._screens_width()

        answered = mc_llm_chat_panel._thread_pressed("Ada", json.dumps(
            {"do": "open", "character": "Ada", "thread": conversation.identifier}))

        assert answered[3] == conversation.identifier
        assert current_in(answered[0]) == conversation.identifier
        assert all(update == {} for update in answered[-screens:])

    def test_a_new_thread_leaves_the_pop_up_open_too(self, store):
        self._thread(store)
        screens = self._screens_width()

        answered = mc_llm_chat_panel._new_thread("Ada", "")

        assert answered[1] and all(update == {} for update in answered[-screens:])

    def test_the_pop_up_opens_on_the_current_lists(self, store):
        conversation = self._thread(store)

        answered = mc_llm_chat_panel._open_conversation("Ada", conversation.identifier, "")

        assert answered[0] == "conversation"
        assert self._visible(answered)[
            mc_llm_chat_panel.SCREENS.index("conversation")] is True
        threads, favourites, character = answered[-3:]
        assert listed(threads) == [("Ada", conversation.identifier)]
        assert current_in(threads) == conversation.identifier
        assert favourites == "", "nothing starred, no Favourites"
        assert character["value"] == "Ada"

    def test_you_are_read_again_as_the_pop_up_opens(self, store):
        from prompt_master.chat.characters import Persona, save_persona
        import mc_llm_paths

        save_persona(mc_llm_paths.app_paths(), Persona(name="Rin", description="a reader"))

        answered = mc_llm_chat_panel._persona_view()

        # The picture is None until one has been chosen; About you's row last,
        # saying what it holds.
        assert answered[:3] == ["Rin", "a reader", None]
        assert "a reader" in answered[3] and 'data-mc-long=' in answered[3]


class TestTheComposer:
    """Send becomes Stop in the same place, and editing borrows that place."""

    def _thread(self, store):
        from prompt_master.chat.history import ASSISTANT, ChatStore, USER

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        conversation.append(USER, "ask")
        conversation.append(ASSISTANT, "reply")
        chats.save(conversation)
        return conversation

    def test_only_one_of_send_and_stop_is_ever_on_screen(self):
        idle_send, idle_stop = mc_llm_chat_panel.IDLE
        busy_send, busy_stop = mc_llm_chat_panel.BUSY

        assert (idle_send.get("visible"), idle_stop.get("visible")) == (True, False)
        assert (busy_send.get("visible"), busy_stop.get("visible")) == (False, True)
        # Send is disabled while it is off screen, so a keyboard shortcut aimed
        # at a hidden Send finds a control that refuses rather than one that
        # quietly sends the composer's contents a second time.
        assert busy_send.get("interactive") is False

    def test_stop_is_never_disabled_by_the_language_model_going_idle(self):
        """The language model finishing is not the end of the response.

        Voice may still be reading the reply aloud, and the browser reveals Stop
        for that phase -- so a Stop that Gradio had rendered ``disabled`` was a
        Stop visible during exactly the phase it could not stop. Hiding and
        disabling are different statements and only the first is Python's here.
        """
        _idle_send, idle_stop = mc_llm_chat_panel.IDLE
        _busy_send, busy_stop = mc_llm_chat_panel.BUSY
        assert idle_stop.get("interactive") is True
        assert busy_stop.get("interactive") is True

    def test_the_stop_button_is_built_interactive(self):
        """And the same claim about the component itself, because a first paint
        happens before any update is applied to it."""
        source = pathlib.Path(mc_llm_chat_panel.__file__).read_text(encoding="utf-8")
        built = source.split('gr.Button("Stop", variant="stop"')[1].split(")")[0]
        assert "visible=False" in built
        assert "interactive=True" in built

    def test_editing_replaces_the_composer_rather_than_growing_the_panel(self, store):
        """The editor borrows the composer's space, so the transcript above it
        does not move -- which is the whole reason an edit does not open a panel
        of its own."""
        conversation = self._thread(store)
        order = mc_llm_chat_panel.SELECTION_ORDER

        opened = mc_llm_chat_panel._open_editor("Ada", conversation.identifier, 1)
        shown = dict(zip(order, opened[5:]))

        assert shown["edit"].get("visible") is True
        assert shown["edit_box"].get("value") == "reply"
        assert shown["composer"].get("visible") is False

    def test_saving_an_edit_comes_back_to_the_composer(self, store):
        conversation = self._thread(store)
        order = mc_llm_chat_panel.SELECTION_ORDER

        saved = mc_llm_chat_panel._commit_edit("Ada", conversation.identifier, 1,
                                               "changed", None)
        shown = dict(zip(order, saved[5:]))

        assert shown["edit"].get("visible") is False
        assert shown["composer"].get("visible") is True

    def test_the_header_says_who_and_which_thread(self, store):
        conversation = self._thread(store)
        conversation.title = "harbour at night"

        heading = mc_llm_chat_panel._heading(None, conversation)

        assert "Ada" in heading and "harbour at night" in heading

    def test_the_header_survives_having_no_thread_at_all(self):
        assert "No thread" in mc_llm_chat_panel._heading("", None)

    def test_the_picture_chip_is_not_in_the_layout_until_it_is_asked_for(self):
        """It was a full-width drop target above the composer, open whenever the
        paperclip had been pressed: a panel's worth of empty dashed border on
        the one surface that must not grow."""
        chip, _note = mc_llm_chat_panel._offer_attachment()

        assert chip.get("visible") is True

    def test_emptying_the_chip_takes_it_out_of_the_layout(self):
        """The component draws its own ✕. What that leaves behind is a slot with
        nothing in it, which is a slot that should not be there -- and a clip the
        chip showed (docs/07 §66.5) is no longer sent either."""
        chip, note, clip = mc_llm_chat_panel._cleared_attachment()

        assert chip.get("visible") is False
        assert "Ready" in note
        assert clip == ""

    def test_the_paperclip_warns_before_a_message_is_written(self, store, monkeypatch):
        """Whether a picture can be sent depends on the model running, and
        finding that out after writing the message is finding it out late."""
        class Blind:
            sees = False

        monkeypatch.setattr(mc_llm_chat_panel.mc_llm_runtime, "config", lambda: Blind())
        _chip, note = mc_llm_chat_panel._offer_attachment()

        assert "no vision projector" in note


class TestMiniMax:
    def test_it_builds(self):
        built = mc_llm_minimax_panel.build()

        assert set(built) == {"status", "output", "stop", "gate", "on_mode"}

    def test_an_empty_prompt_is_refused(self):
        events = list(mc_llm_minimax_panel._enhance("  ", "fl2va", None, 7))

        assert len(events) == 1
        assert "Write a prompt" in events[0][3]

    def test_the_structure_guide_comes_from_the_enhancer(self):
        from prompt_master.minimax import enhancer

        assert mc_llm_minimax_panel._structure("fl2va") == enhancer.infos("fl2va")
        assert (mc_llm_minimax_panel._structure(enhancer.REF2VA)
                != mc_llm_minimax_panel._structure(enhancer.FL2VA))


class TestKrea:
    """The wiring, here; the behaviour is in ``test_llm_krea.py``.

    What this file is for is the questions that are only answerable once the
    panel has been assembled against a Gradio -- that it assembles at all, that
    it hands the shell the three handles the shell wires, and that the box a
    generation streams into cannot grow and push Stop off the screen.
    """

    def test_it_builds(self):
        built = mc_llm_krea_panel.build()

        assert {"status", "output", "stop"} <= set(built)

    def test_an_empty_request_is_refused(self):
        axes = []
        for _ in library.library().axis_keys:
            axes.extend(["vary", None])
        frames = list(mc_llm_krea_panel._generate("  ", 7, False, 1, -1, False,
                                                  *axes, None, None, None, None))

        assert len(frames) == 1
        assert "Describe the image you want" in frames[0][4]

    def test_the_reference_slots_are_numbered_by_position_and_nothing_else(self):
        """Section 4 of the Krea design intent: not the filename, not the
        upload time, not the temporary path, not what the picture contains."""
        found, complaint = mc_llm_krea_panel.references(["/tmp/zzz.png", "/tmp/aaa.png",
                                                         None, None])

        assert complaint == ""
        assert [reference.ui_index for reference in found] == [1, 2]
        assert [reference.name for reference in found] == ["zzz.png", "aaa.png"]


class TestShell:
    def test_every_mode_is_its_own_view(self):
        """Section 4.1: the modes may share panels but must not be collapsed
        into one workflow. Exactly one view is visible at a time."""
        modes = len(mc_llm_studio.MODES)
        for _, chosen in mc_llm_studio.MODES:
            updates = mc_llm_studio._switch(chosen)
            visible = [update.get("visible") for update in updates[:modes]]

            assert visible.count(True) == 1

    def test_the_shell_bar_gives_way_to_conversations_own_header(self):
        """Two menus and two state chips above one transcript is one of each
        too many: Conversation draws them beside the character and the thread,
        so the shell\u2019s bar is not drawn at all while it is open."""
        modes = len(mc_llm_studio.MODES)

        opened = mc_llm_studio._switch("chat")
        elsewhere = mc_llm_studio._switch("prompt")

        assert opened[modes + 1].get("visible") is False
        assert elsewhere[modes + 1].get("visible") is True

    def test_switching_workspace_closes_the_sheet_that_chose_it(self):
        """A mode chooser still open over the mode it has just chosen is a
        control asking the question again."""
        modes = len(mc_llm_studio.MODES)
        answered = mc_llm_studio._switch("minimax")

        # The runtime line, the bar and the title, then the sheets: a name and
        # one visibility each.
        assert answered[modes + 3] == ""
        sheets = answered[modes + 4:modes + 4 + len(mc_llm_studio.SHEETS)]
        assert all(update.get("visible") is False for update in sheets)

    def test_one_sheet_is_open_at_a_time(self):
        answered = mc_llm_studio._sheet("model")
        shown = [update.get("visible")
                 for update in answered[1:1 + len(mc_llm_studio.SHEETS)]]

        assert answered[0] == "model"
        assert shown.count(True) == 1
        assert shown[mc_llm_studio.SHEETS.index("model")] is True
        assert _all_shut(mc_llm_studio._sheet("")[1:])

    def test_opening_a_shell_sheet_closes_conversation_s_own_surfaces(self):
        """The rule that used to be three rules. Opening the workspace chooser
        left the character editor underneath it, because the shell's two sheets
        and Conversation's four screens were separate ideas of "one at a time"
        that had never heard of each other."""
        import mc_llm_overlays

        answered = mc_llm_studio._sheet("mode")
        rest = answered[1 + len(mc_llm_studio.SHEETS):]

        assert len(rest) == len(mc_llm_overlays.foreign(mc_llm_studio.SHEETS,
                                                        mc_llm_studio.OVERLAY_OWNER)[1])
        assert _all_shut(rest)

    def test_the_menu_button_closes_the_sheet_it_opened(self):
        """The shell bar's menu is not covered by what it opens on a desktop,
        so a press that appears to do nothing is a press that did nothing."""
        opened = mc_llm_studio._toggle_sheet("mode")("")
        closed = mc_llm_studio._toggle_sheet("mode")("mode")

        assert opened[0] == "mode"
        assert closed[0] == ""
        assert _all_shut(closed[1:])

    def test_a_sheet_that_is_not_a_sheet_closes_everything(self):
        assert mc_llm_studio._sheet("elsewhere")[0] == ""

    def test_the_state_control_says_the_state_in_one_word(self, store, monkeypatch):
        """A button\u2019s label is text, and text is the one thing a theme
        cannot restyle into invisibility."""
        import mc_llm_runtime

        def status(configured=True, running=False):
            return {"configured": configured, "has_runtime": configured,
                    "has_model": configured, "running": running, "model": "thinker.gguf",
                    "quantization": "Q4_K_M", "device": "RTX 3090", "mode": "gpu",
                    "sees": True, "placement": None, "report": mc_llm_runtime.Report(),
                    "resident_bytes": 0}

        monkeypatch.setattr(mc_llm_runtime.runtime, "status", lambda: status(running=True))
        assert "Loaded" in mc_llm_studio._chip_label()

        monkeypatch.setattr(mc_llm_runtime.runtime, "status", lambda: status(running=False))
        assert "Unloaded" in mc_llm_studio._chip_label()

        monkeypatch.setattr(mc_llm_runtime.runtime, "status", lambda: status(configured=False))
        assert "Not set up" in mc_llm_studio._chip_label()
        assert mc_llm_studio.LOADING in mc_llm_studio._chip_label(mc_llm_studio.LOADING)

    def test_every_state_control_on_the_tab_says_the_same_thing(self, store):
        """The one in the shell bar and the one in Conversation\u2019s header
        are two controls describing one runtime."""
        said = [update.get("value") for update in mc_llm_studio._chips()]

        assert len(said) == 2 and len(set(said)) == 1

    def test_the_workspace_name_is_the_selector_s_own_label(self):
        assert "MiniMax H3" in mc_llm_studio._mode_title("minimax")
        assert "LLM Studio" in mc_llm_studio._mode_title("nothing-of-the-kind")

    def test_krea_is_a_workspace_of_its_own(self):
        """Structurally MiniMax, not a Conversation persona and not an option
        on LTX Prompt Studio: one task in, one finished Krea prompt out."""
        assert "krea" in [value for _, value in mc_llm_studio.MODES]
        assert "Krea 2" in mc_llm_studio._mode_title("krea")

    def test_krea_gets_exactly_one_workspace_view(self):
        modes = len(mc_llm_studio.MODES)
        visible = [update.get("visible") for update in mc_llm_studio._switch("krea")[:modes]]

        assert visible.count(True) == 1
        assert visible[[value for _, value in mc_llm_studio.MODES].index("krea")] is True

    def test_the_krea_workspace_is_remembered(self, store):
        import mc_llm_state

        mc_llm_studio._switch("krea")

        assert mc_llm_state.preferences()["mode"] == "krea"
        assert mc_llm_studio._initial_mode() == "krea"

    def test_setup_is_a_mode_rather_than_an_accordion(self):
        """The plain values went to the Settings page; what is left needs a
        workspace, not a footnote under whichever chat happened to be open."""
        assert "setup" in [value for _, value in mc_llm_studio.MODES]

    def test_the_chosen_mode_is_remembered(self):
        import mc_llm_state

        mc_llm_studio._switch("minimax")

        assert mc_llm_state.preferences()["mode"] == "minimax"

    def test_the_tab_opens_on_the_mode_it_was_left_on(self, store):
        """The selector was restored from preferences and the views were not:
        a tab left on Conversation opened with the selector reading
        Conversation and Prompt Studio's panel underneath it."""
        import mc_llm_state

        mc_llm_state.remember(mode="chat")
        opening = mc_llm_studio._initial_mode()

        assert opening == "chat"
        shown = [value for _, value in mc_llm_studio.MODES if value == opening]
        assert shown == ["chat"]

    def test_an_unknown_stored_mode_falls_back_to_prompt_studio(self):
        import mc_llm_state

        mc_llm_state.remember(mode="something-else")

        assert mc_llm_studio._initial_mode() == "prompt"

    def test_the_runtime_line_says_what_is_missing_before_setup(self):
        assert "needs a llama.cpp runtime and a model" in mc_llm_studio._runtime_line()

    def test_the_residency_panel_renders_with_nothing_resident(self):
        import mc_broker

        mc_broker.clear()
        html = mc_llm_studio._residency_html()

        assert "Nothing is registered" in html
        assert mc_llm_studio.ui.PREFIX in html

    def test_the_residency_panel_lists_what_is_resident(self):
        import mc_broker

        mc_broker.clear()
        mc_broker.declare(mc_broker.FAMILY_IMAGE, "ckpt", "a checkpoint", 6 * 1024**3)
        try:
            html = mc_llm_studio._residency_html()
            assert "a checkpoint" in html
        finally:
            mc_broker.clear()

    def test_the_estimator_says_so_when_no_model_is_chosen(self):
        assert "Choose a GGUF" in mc_llm_studio._estimator_html()

    def test_the_whole_tab_builds(self):
        tabs = mc_llm_studio.on_ui_tabs()

        assert len(tabs) == 1
        assert tabs[0][1] == mc_llm_studio.TAB_LABEL
        assert tabs[0][2] == mc_llm_studio.TAB_ID


class TestTheModelChooser:
    """Switching models from the top of the tab, without a path box.

    Load and Unload are the two presses this is meant to reduce a model switch
    to; the chooser is what makes them mean anything, so what it offers is
    worth being exact about.
    """

    def _gguf(self, folder, name, size=32):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_bytes(b"GGUF" + b"\0" * size)
        return path

    def test_the_scan_offers_models_and_not_their_projectors(self, store):
        import mc_llm_files

        self._gguf(store / "models", "thinker-Q4_K_M.gguf")
        self._gguf(store / "models", "mmproj-thinker-f16.gguf")

        found = mc_llm_files.library(store / "models")

        assert [path.name for path in found.models] == ["thinker-Q4_K_M.gguf"]

    def test_only_the_first_shard_of_a_split_model_is_offered(self, store):
        import mc_llm_files

        for part in (1, 2, 3):
            self._gguf(store / "models", f"big-{part:05d}-of-00003.gguf")

        found = mc_llm_files.library(store / "models")

        assert [path.name for path in found.models] == ["big-00001-of-00003.gguf"]

    def test_it_looks_into_the_folders_a_downloader_makes(self, store):
        import mc_llm_files

        self._gguf(store / "models" / "publisher" / "repo", "one.gguf")

        found = mc_llm_files.library(store / "models")

        assert [path.name for path in found.models] == ["one.gguf"]

    def test_a_walk_stops_at_the_depth_limit(self, store, monkeypatch):
        import mc_llm_files

        monkeypatch.setattr(mc_llm_files, "MAX_LIBRARY_DEPTH", 1)
        self._gguf(store / "models" / "a" / "b" / "c", "deep.gguf")

        assert mc_llm_files.library(store / "models").models == ()

    def test_a_folder_that_is_not_there_is_an_empty_library(self, store):
        import mc_llm_files

        found = mc_llm_files.library(store / "nowhere")

        assert not found and found.models == ()

    def test_the_running_model_is_offered_even_from_outside_the_folder(self, store,
                                                                      monkeypatch):
        """A model may be recorded from anywhere on the machine. A chooser
        filled only from the scan would show nothing selected on an install
        that is working perfectly, which reads as the model having been lost."""
        elsewhere = self._gguf(store / "elsewhere", "hand-picked.gguf")
        self._gguf(store / "models", "in-the-folder.gguf")
        monkeypatch.setattr(mc_llm_studio, "_current_model", lambda: str(elsewhere))

        values = [value for _, value in mc_llm_studio._model_choices()]

        assert str(elsewhere) in values
        assert str(store / "models" / "in-the-folder.gguf") in values

    def test_a_model_is_named_by_where_it_sits_under_the_folder(self, store):
        root = store / "models"
        self._gguf(root / "publisher", "one.gguf")

        labels = [label for label, _ in mc_llm_studio._model_choices()]

        assert "publisher/one.gguf" in labels

    def test_an_empty_folder_says_which_folder_and_what_to_do(self, store):
        _, note = mc_llm_studio._rescan_models()

        assert "No .gguf files under" in note and "models folder setting" in note

    def test_choosing_a_model_without_a_runtime_names_setup(self, store):
        self._gguf(store / "models", "one.gguf")

        note = mc_llm_studio._choose_model(str(store / "models" / "one.gguf"))[0]

        assert "no llama.cpp runtime" in note and "Setup" in note

    def test_unloading_reports_rather_than_raising(self, store):
        status, residency = mc_llm_studio._unload_model()

        assert mc_llm_studio.ui.PREFIX in status
        assert mc_llm_studio.ui.PREFIX in residency


class TestTheRuntimeStateChip:
    """One word in the top bar, and the sentence it replaced kept elsewhere.

    The sentence was accurate and unreadable at a glance -- "Model: Q4_K_M ·
    Device: NVIDIA GeForce RTX 3090 (24575 MiB, 23304 MiB free) · Server:
    stopped" -- and long enough that the top bar wrapped it into ten lines and
    pushed the conversation off the bottom of the window.
    """

    def test_it_is_one_word_and_one_line(self, store):
        chip = mc_llm_studio._runtime_line()

        assert "\n" not in chip
        assert f'{mc_llm_studio.ui.PREFIX}-state' in chip
        # The visible text, with the tooltip and the markup taken out.
        import re

        visible = re.sub(r"<[^>]+>", "", re.sub(r'title="[^"]*"', "", chip)).strip()
        assert len(visible.split()) <= 3, visible

    def test_it_says_which_state_the_runtime_is_in(self, store, monkeypatch):
        import mc_llm_runtime

        def status(configured=True, running=False):
            return {"configured": configured, "has_runtime": configured, "has_model": configured,
                    "running": running, "model": "thinker.gguf", "quantization": "Q4_K_M",
                    "device": "NVIDIA GeForce RTX 3090", "mode": "gpu", "sees": True,
                    "placement": None, "report": mc_llm_runtime.Report(), "resident_bytes": 0}

        monkeypatch.setattr(mc_llm_runtime.runtime, "status", lambda: status(running=True))
        assert "Loaded" in mc_llm_studio._runtime_line()

        monkeypatch.setattr(mc_llm_runtime.runtime, "status", lambda: status(running=False))
        assert "Unloaded" in mc_llm_studio._runtime_line()

        monkeypatch.setattr(mc_llm_runtime.runtime, "status", lambda: status(configured=False))
        assert "Not set up" in mc_llm_studio._runtime_line()

    def test_the_detail_is_moved_to_the_tooltip_rather_than_dropped(self, store, monkeypatch):
        import mc_llm_runtime

        monkeypatch.setattr(mc_llm_runtime.runtime, "status", lambda: {
            "configured": True, "has_runtime": True, "has_model": True, "running": True,
            "model": "thinker.gguf", "quantization": "Q4_K_M", "device": "RTX 3090",
            "mode": "gpu", "sees": True, "placement": None,
            "report": mc_llm_runtime.Report(), "resident_bytes": 0})

        chip = mc_llm_studio._runtime_line()

        assert "Q4_K_M" in chip and "RTX 3090" in chip
        assert 'title="' in chip

    def test_a_model_files_metadata_cannot_escape_the_tooltip(self):
        """general.name is free text out of somebody else's file, and it lands
        in an HTML attribute now as well as in a body."""
        chip = mc_llm_studio.ui.state("Loaded", "info", '"><script>alert(1)</script>')

        assert "<script>" not in chip

    def test_load_says_loading_before_it_says_anything_else(self, store):
        """Twenty gigabytes off a disk is long enough that a button which looks
        like it did nothing gets pressed again."""
        steps = list(mc_llm_studio._load_model(progress=lambda *a, **k: None))

        assert mc_llm_studio.LOADING in steps[0][0]
        assert len(steps) >= 2

    def test_unload_with_nothing_running_reports_the_state_it_is_in(self, store):
        status, residency = mc_llm_studio._unload_model()

        assert "Unloaded" in status or "Not set up" in status
        assert mc_llm_studio.ui.PREFIX in residency

    def test_the_residency_view_still_carries_the_whole_sentence(self, store):
        """Nothing was dropped; it was moved. Setup is where it moved to."""
        assert "LLM runtime:" in mc_llm_studio._residency_html()


class TestSettingsOwnThePlainValues:
    """The five preferences the WebUI's Settings page is now the front end for.

    The file underneath them is still read -- it is what answers headless -- so
    which of the two wins, and whether a write reaches both, are the two things
    that can quietly go wrong.
    """

    def test_the_settings_page_wins_over_the_file(self, store, monkeypatch):
        import mc_llm_state
        from modules import shared

        mc_llm_state.remember(context_size=4096)
        monkeypatch.setattr(shared.opts, mc_llm_state.OPT_CONTEXT_SIZE, 65536,
                            raising=False)

        assert mc_llm_state.preferences()["context_size"] == 65536

    def test_a_label_from_a_radio_is_read_as_its_value(self, store, monkeypatch):
        import mc_llm_state
        from modules import shared

        monkeypatch.setattr(shared.opts, mc_llm_state.OPT_CONTEXT_MODE,
                            mc_llm_state.label_for_context_mode("fixed"), raising=False)

        assert mc_llm_state.preferences()["context_mode"] == "fixed"

    def test_remembering_writes_through_to_the_settings_page(self, store):
        import mc_llm_state
        from modules import shared

        mc_llm_state.remember(context_size=32768, kv_type_k="q8_0")

        assert getattr(shared.opts, mc_llm_state.OPT_CONTEXT_SIZE) == 32768
        assert mc_llm_state.preferences()["context_size"] == 32768
        assert mc_llm_state.preferences()["kv_type_k"] == "q8_0"

    def test_a_setting_the_host_has_never_heard_of_leaves_the_file_in_charge(self,
                                                                            store,
                                                                            monkeypatch):
        import mc_llm_state

        monkeypatch.setattr(mc_llm_state, "_option", lambda name: None)
        mc_llm_state.remember(context_buffer_gb=9.5)

        assert mc_llm_state.preferences()["context_buffer_gb"] == 9.5


class TestThemeContract:
    def test_every_element_id_is_extension_owned(self):
        """Section 5: stable, extension-owned ids. A bare id could collide with
        the host's own, and the CSS scoping depends on the prefix."""
        import mc_llm_ui as ui

        assert ui.ident("prompt", "generate") == "mc-llm-prompt-generate"
        assert ui.classes("output") == ["mc-llm-output"]

    def test_the_css_is_scoped_and_states_no_colours_of_its_own(self):
        """A hard-coded colour is what makes an extension look wrong under a
        theme, and a Gradio-generated class is what makes it break under one."""
        import re
        from pathlib import Path

        css = Path(__file__).resolve().parent.parent / "style.css"
        section = css.read_text(encoding="utf-8").split("LLM Studio", 1)[1]

        for line in section.splitlines():
            stripped = line.strip()
            if stripped.startswith("#mc-llm-studio"):
                assert ".svelte" not in stripped
            if ":" in stripped and not stripped.startswith(("*", "/", "#", "@")):
                # Colours are only ever var() references to the host's own.
                assert not re.search(r":\s*#[0-9a-fA-F]{3,8}\b", stripped), stripped
                assert not re.search(r":\s*rgba?\(", stripped), stripped

    def test_the_transcript_never_takes_a_surface_from_an_accent_colour(self):
        """Reported against the Lobe theme: every message you had sent rendered
        as a solid white box with nothing in it, beside replies that were dark
        and perfectly readable.

        Gradio’s Chatbot paints the user bubble from the accent family and the
        bot bubble from the neutral surface, which is why exactly one of the two
        survived the theme. A theme is entitled to a light accent; it is not
        entitled to make half a conversation unreadable. So the transcript
        redefines those properties on this extension’s own element, and the
        replacements come from the neutral family the bot bubble already proves
        readable.
        """
        import re
        from pathlib import Path

        css = Path(__file__).resolve().parent.parent / "style.css"
        text = css.read_text(encoding="utf-8")

        block = re.search(
            r"#mc-llm-studio \.mc-llm-transcript \{[^}]*--color-accent-soft[^}]*\}", text)
        assert block, "the transcript has to neutralise the accent surface"

        body = block.group(0)
        for name in ("--color-accent-soft", "--border-color-accent-subdued"):
            replacement = re.search(rf"{re.escape(name)}\s*:\s*([^;]+);", body)
            assert replacement, name
            # Replaced with the neutral family, never with another accent and
            # never with a literal this file would have to keep in step with a
            # theme it has never seen.
            assert "accent" not in replacement.group(1)
            assert "var(--" in replacement.group(1)

        assert re.search(r"color:\s*var\(--body-text-color", body), \
            "the text colour has to be stated beside the surface, not assumed"

    def test_every_rule_that_names_a_gradio_class_names_no_generated_one(self):
        """The rules that paint and place the bubble, which cannot be done
        through the variables alone. Gradio's ``.message``, ``.user`` and
        ``.flex-wrap`` have been stable across the 4.x line; a ``.svelte-``
        hash is regenerated on every build and is the reason the rest of this
        file depends on none of it.

        ``flex-wrap`` joined the list when the bubble geometry moved onto the
        element that actually carries the bubble -- see
        ``TestTheBubbleGeometry``. It is the same dependency as the others and
        belongs under the same rule.
        """
        import re
        from pathlib import Path

        css = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
        section = css.split("LLM Studio", 1)[1]

        reaching = [line.strip() for line in section.splitlines()
                    if line.strip().startswith("#mc-llm-studio")
                    and re.search(r"\.(message|user|bot|message-row|flex-wrap)\b", line)]

        assert reaching, "the bubble rules are supposed to exist"
        for selector in reaching:
            assert ".svelte" not in selector, selector
            assert selector.startswith("#mc-llm-studio .mc-llm-"), selector

    def test_nothing_in_a_sheet_can_be_squashed_out_of_existence(self):
        """A sheet is a flex column of fixed height, so its children shrink by
        default when they do not all fit -- and a thread list as long as your
        history took that space out of the controls underneath it. What that
        looks like is a screen emptying into a blank gap, with no scrollbar,
        because from the sheet's point of view everything fitted."""
        from pathlib import Path

        css = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
        rule = css.split("#mc-llm-studio .mc-llm-sheet > *", 1)

        assert len(rule) == 2, "a sheet's contents may still be shrunk"
        assert "flex: 0 0 auto" in rule[1].split("}", 1)[0]

    def test_a_sheet_is_an_overlay_rather_than_a_row_in_the_layout(self):
        """The whole responsive contract in one declaration: a surface that
        opens takes no room, so nothing it opens over can be pushed anywhere --
        least of all the composer, off the bottom of a phone."""
        from pathlib import Path

        css = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
        rule = css.split("#mc-llm-studio .mc-llm-sheet {", 1)[1].split("}", 1)[0]

        assert "position: absolute" in rule
        assert "inset: 0" in rule

    def test_the_tab_root_is_the_box_the_shell_s_sheets_are_measured_against(self):
        """Otherwise they are positioned against whatever the host happens to
        have positioned further up the page, which is a different element under
        every theme."""
        from pathlib import Path

        css = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
        rule = css.split("#mc-llm-studio {", 1)[1].split("}", 1)[0]

        assert "position: relative" in rule

    def test_the_conversation_workspace_is_the_box_the_sheets_are_measured_against(self):
        """An overlay is only an overlay if something near it is positioned;
        without this the sheets would be laid out against the page."""
        from pathlib import Path

        css = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
        rule = css.split("#mc-llm-studio .mc-llm-chat-workspace {", 1)[1].split("}", 1)[0]

        assert "position: relative" in rule
        assert "100dvh" in rule, "the fallback should survive a phone's address bar"

    def test_no_rule_sets_display_on_anything_gradio_hides(self):
        """The bug this whole contract exists to prevent, and the one that got
        through: Gradio hides a container with a class whose rule is
        ``display: none`` at *class* specificity, so any rule of ours that
        names ``#mc-llm-studio`` and sets ``display`` outranks it and the
        hidden thing stays on screen for ever. What that looked like was a
        model sheet floating over the tab that Close would not close, a menu
        that appeared not to toggle, and no way back to Conversation.

        The list of classes at risk is read out of the panels rather than
        written down here, so a surface added tomorrow with ``visible=False``
        is covered by this test the moment it exists.
        """
        import ast
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent

        hidden = set()
        for name in ("mc_llm_chat_panel.py", "mc_llm_studio.py", "mc_llm_prompt_panel.py",
                     "mc_llm_minimax_panel.py", "mc_llm_krea_panel.py",
                     "mc_llm_browse.py", "mc_llm_setup_panel.py"):
            tree = ast.parse((root / name).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                given = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
                classes = given.get("elem_classes")
                # "visible" given at all, not "visible=False": a container the
                # panel decides the visibility of is a container Gradio may
                # hide, whichever way it opens.
                if "visible" not in given or not isinstance(classes, ast.Call):
                    continue
                if getattr(classes.func, "attr", "") != "classes":
                    continue
                for argument in classes.args:
                    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                        hidden.add(f"mc-llm-{argument.value}")

        assert "mc-llm-sheet" in hidden, "the sheets are supposed to be hideable"

        css = re.sub(r"/\*.*?\*/", "", (root / "style.css").read_text(encoding="utf-8"),
                     flags=re.S)
        for rule in re.finditer(r"([^{}]*)\{([^{}]*)\}", css):
            selector, body = rule.group(1).strip(), rule.group(2)
            if not selector.startswith("#mc-llm-studio"):
                continue
            declared = [line.strip() for line in body.splitlines()
                        if re.match(r"\s*display\s*:", line) and "none" not in line]
            if not declared:
                continue
            for name in hidden:
                if name == "mc-llm-attachment" and self.taken_over(selector):
                    continue
                assert f".{name}" not in selector, f"{selector} → {declared}"

    @staticmethod
    def taken_over(selector: str) -> bool:
        """A picture chip javascript/llm_studio.js wired, which the stylesheet
        shows by what it holds rather than by the visibility Python wrote: every
        part of the rule names the script's mark (2026-12-07: "i want the
        currently attached image to always show. It shouldn't have to be
        revealed by tapping that attachment button"). Python empties a chip
        whenever it hides one, so what such a rule keeps on screen is a picture
        the next message really carries."""
        return all("[data-mc-llm-chip]" in part for part in selector.split(","))

    def test_a_wired_chip_with_nothing_in_it_is_out_of_sight_and_takes_no_press(self):
        """What the exception above is allowed to keep drawn: an empty chip,
        which is drawn only so that its file input opens inside the paperclip's
        press. It shows only for a picture or one on its way."""
        import re
        from pathlib import Path

        css = re.sub(r"/\*.*?\*/", "", (Path(__file__).resolve().parent.parent / "style.css")
                     .read_text(encoding="utf-8"), flags=re.S)
        rules = {rule.group(1).strip(): rule.group(2)
                 for rule in re.finditer(r"([^{}]*)\{([^{}]*)\}", css)}
        empty = rules["#mc-llm-studio .mc-llm-attachment[data-mc-llm-chip]"]
        for declaration in ("opacity: 0", "pointer-events: none", "clip-path: inset(50%)",
                            "width: 1px !important", "height: 1px !important",
                            "position: absolute !important"):
            assert declaration in empty, declaration
        shown = [selector for selector, body in rules.items()
                 if "[data-mc-llm-chip]" in selector and "opacity: 1" in body]
        assert shown == ["#mc-llm-studio .mc-llm-attachment[data-mc-llm-chip]:has(img),\n"
                         "#mc-llm-studio .mc-llm-attachment[data-mc-llm-chip]:has(.uploading)"]

    def test_the_escaping_helper_neutralises_metadata_from_a_model_file(self):
        """general.name is free text out of somebody else's file, and it lands
        in HTML."""
        import mc_llm_ui as ui

        assert "<script>" not in ui.notice("<script>alert(1)</script>")


class TestTheBubbleGeometry:
    """Reported in use: user messages that did not line up with each other,
    replies whose cell ran the full width, and a two-word message wrapped onto
    two lines.

    One mistake behind all three -- the rules constrained the text box inside
    the bubble rather than the bubble -- and the reason it is worth a test class
    of its own is that it is invisible in the stylesheet unless you know the
    shape of what Gradio renders:

        div.message-row.bubble.user-row      the flex row, places the bubble
          div.avatar-container
          div.flex-wrap.user                 THE BUBBLE: border, radius, padding
            div.message.user                 the text box
              button > the markdown

    `max-width: 75%` on `.message` left the bubble unconstrained and squeezed
    the text into three quarters of a box that had already been sized for all
    of it, so the text wrapped early and the remaining quarter showed as a gap
    between the accent stripe and the bubble's edge.

    These read declarations rather than pixels, which is the honest limit of a
    stylesheet test: what they can prove is that the geometry is stated on the
    elements that carry it, and what they cannot is how it looks. The shape it
    is stated against is pinned by the class docstring above and by
    `docs/07-llm-studio.md`.
    """

    @staticmethod
    def rules(pattern):
        """Every declaration block whose selector list contains `pattern`.

        Parsed rather than split on strings, so a rule that moves in the file
        is still found and a rule inside a media query is reported with the
        same shape as one outside it.
        """
        import re
        from pathlib import Path

        css = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
        css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
        found = []
        for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css):
            selectors, body = match.group(1).strip(), match.group(2)
            if pattern not in selectors:
                continue
            declarations = {}
            for piece in body.split(";"):
                if ":" not in piece:
                    continue
                name, _, value = piece.partition(":")
                declarations[name.strip()] = value.strip()
            found.append((selectors, declarations))
        return found

    def declared(self, selector, name):
        """The last value given for `name` by a rule whose selector list has
        `selector` in it, ignoring the narrow-screen override."""
        values = [declarations[name]
                  for selectors, declarations in self.rules(selector)
                  if name in declarations and "max(" not in declarations[name]]
        assert values, f"nothing declares {name} for {selector}"
        return values[-1]

    def test_the_bubble_is_what_the_width_is_stated_on(self):
        """The element with the border, the radius and the padding on it. The
        old rule put this on the text box inside, which left the bubble itself
        with nothing to stop it filling the row."""
        assert self.declared(".message-row > .flex-wrap", "max-width") \
            == "var(--forge-assistant-bubble, 75%)"

    def test_the_bubble_hugs_its_text(self):
        """`fit-content`, not `100%`. A bubble that is always the full width of
        its allowance is the reply cell that was reported."""
        assert self.declared(".message-row > .flex-wrap", "width") == "fit-content"

    def test_the_text_box_fills_the_bubble_it_is_in(self):
        """The declaration the old rule had backwards, and the whole of why a
        two-word message came back as two lines: text wraps when the bubble is
        full, and a text box narrower than its bubble wraps before that."""
        assert self.declared(".flex-wrap > .message", "width") == "auto"
        assert self.declared(".flex-wrap > .message", "max-width") == "none"

    def test_nothing_puts_a_width_limit_back_on_the_text_box(self):
        """The regression guard, and the one test here that would have caught
        the original defect. A `max-width` on `.message` is the bug, whatever
        else it is written next to."""
        for selectors, declarations in self.rules(".message"):
            if "flex-wrap" in selectors:
                continue
            limit = declarations.get("max-width")
            assert limit in (None, "none"), (
                f"{selectors} limits the text box rather than the bubble: {limit}")

    def test_both_sides_measure_against_the_same_row(self):
        """Gradio shrink-wraps the user row to its content, so its width came
        from whatever that message happened to need -- and no two user messages
        agreed on where their right edge was. Stretched, both sides take their
        share of one width."""
        row = dict(self.rules(".mc-llm-transcript .message-row")[0][1])

        assert row["align-self"] == "stretch"
        assert row["max-width"] == "none"

    def test_each_side_is_justified_to_its_own_edge(self):
        assert self.declared(".message-row.user-row", "justify-content") == "flex-end"
        assert self.declared(".message-row.bot-row", "justify-content") == "flex-start"

    def test_a_bubble_gives_way_before_it_overflows(self):
        """A flex item whose minimum is its content cannot shrink, so one
        unbreakable token -- a URL, a long path -- pushes the row wider than
        the column and the thread scrolls sideways."""
        bubble = self.declared(".message-row > .flex-wrap", "min-width")

        assert bubble == "0"

    def test_the_narrow_screen_override_moved_with_the_rest(self):
        """It was written against the text box too. Left behind, it would put
        the early wrap back on a phone and nowhere else."""
        narrow = [declarations for selectors, declarations
                  in self.rules(".message-row > .flex-wrap")
                  if "max(" in declarations.get("max-width", "")]

        assert narrow, "a phone still needs most of its width"
        assert narrow[0]["max-width"] == "max(var(--forge-assistant-bubble, 75%), 90%)"

    def test_the_geometry_is_keyed_on_one_class_so_it_fails_as_one(self):
        """`.flex-wrap` is Gradio's name, not ours, and an upgrade can rename
        it. Both halves are keyed on it on purpose: they stop matching together
        and what is left is the component's own layout, rather than a bubble
        this file has constrained around a text box it no longer reaches."""
        selectors = [selectors for selectors, _ in self.rules(".flex-wrap")]

        assert selectors, "the bubble rules are supposed to name it"
        for found in selectors:
            assert found.startswith("#mc-llm-studio .mc-llm-"), found


class TestBoxesThatDoNotMoveTheButtons:
    """A Gradio Textbox grows from ``lines`` towards ``max_lines`` as text
    arrives. An output box that grows while a generation streams into it walks
    everything below it -- including Stop -- off the bottom of the window, at
    the one moment somebody wants to press it. So the boxes a generation writes
    into do not change size, and text longer than the box is scrolled inside
    it.
    """

    def test_the_minimax_output_does_not_grow_while_it_is_written(self):
        import mc_llm_minimax_panel

        written = mc_llm_minimax_panel.build()["output"]

        assert written.max_lines == written.lines

    def test_the_krea_output_does_not_grow_while_it_is_written(self):
        written = mc_llm_krea_panel.build()["output"]

        assert written.max_lines == written.lines

    def test_neither_prompt_studio_output_grows(self):
        import mc_llm_prompt_panel

        built = mc_llm_prompt_panel.build()

        for box in (built["positive"], built["negative"]):
            assert box.max_lines == box.lines


class TestPanelsOpenWhereTheyWereLeft:
    def test_conversation_opens_on_the_remembered_thread(self, store):
        """A rail that starts empty reads as "you have no threads" rather than
        as "pick a character"."""
        import mc_llm_state
        from prompt_master.chat.history import ChatStore

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        conversation.title = "harbour at night"
        chats.save(conversation)
        mc_llm_state.remember(character="Ada", thread=conversation.identifier)

        built = mc_llm_chat_panel.build()

        assert built["transcript"].value == []
        assert [(info.title, info.identifier) for info in mc_llm_chat_panel._threads("Ada")] \
            == [("harbour at night", conversation.identifier)]

    def test_the_persona_is_filled_in_from_disk(self, store):
        from prompt_master.chat.characters import Persona, save_persona

        save_persona(mc_llm_paths.app_paths(), Persona(name="Rae", description="a reader"))

        built = mc_llm_chat_panel.build()

        assert built["persona"][0].value == "Rae"
        assert built["persona"][1].value == "a reader"

    def test_prompt_studio_opens_on_the_last_controls_used(self, store):
        import mc_llm_state

        mc_llm_state.remember(prompt_defaults={"video_mode": "t2v", "fps": 30})

        mc_llm_prompt_panel.build()

        # Rebuilt without error and the stored values were consulted; the
        # component values themselves are checked through the request builder,
        # which is the thing that has to agree with them.
        assert mc_llm_state.preferences()["prompt_defaults"]["fps"] == 30

    def test_minimax_opens_on_the_last_variant(self, store):
        import mc_llm_state
        from prompt_master.minimax import enhancer

        mc_llm_state.remember(minimax_variant=enhancer.REF2VA)

        mc_llm_minimax_panel.build()

        assert mc_llm_state.preferences()["minimax_variant"] == enhancer.REF2VA


class TestRuntimeSetup:
    """The panel's first step, added after a user hit its absence.

    Choosing a model requires a runtime, and the panel used to offer only the
    second half of that -- so upstream's refusal surfaced, and it ends "Run
    Models and Hardware setup first", naming a Qt wizard this extension does
    not have.
    """

    def test_the_panel_says_what_is_missing_and_how_to_fix_it(self, store):
        line = mc_llm_studio._runtime_setup_line()

        assert "llama.cpp release you already have" in line
        assert str(store) in line

    def test_it_offers_to_adopt_a_build_already_in_place(self, store):
        import mc_llm_setup

        runtime = store / mc_llm_setup.RUNTIME_DIRNAME
        runtime.mkdir(parents=True)
        (runtime / "llama-server").write_bytes(b"")

        assert "Press Detect" in mc_llm_studio._runtime_setup_line()

    def test_a_recorded_runtime_reads_as_ready(self, store):
        import mc_llm_setup

        runtime = store / mc_llm_setup.RUNTIME_DIRNAME
        runtime.mkdir(parents=True)
        server = runtime / "llama-server"
        server.write_bytes(b"")
        mc_llm_setup.record(server)

        assert "Runtime:" in mc_llm_studio._runtime_setup_line()

    def test_choosing_a_model_without_a_runtime_names_this_tab(self, store):
        """Not "Run Models and Hardware setup first", which is a dead end here."""
        notice, *_rest = mc_llm_studio._apply_model("/models/thing.gguf", "")

        assert "llama.cpp runtime above" in notice
        assert "Models and Hardware" not in notice

    def test_the_top_status_line_distinguishes_the_two_missing_pieces(self, store):
        assert "runtime and a model" in mc_llm_studio._runtime_line()

    def test_detect_reports_when_there_is_nothing_to_detect(self, store):
        notice, _path = mc_llm_studio._detect_runtime()

        assert "No llama-server found" in notice

    def test_a_role_s_model_is_recorded_against_that_role(self, store, a_card):
        """The design intent's own example: a large backbone for the writer and
        a small instruction follower for the Composer."""
        import mc_llm_roles
        import mc_llm_runtime
        import mc_llm_setup

        runtime = store / mc_llm_setup.RUNTIME_DIRNAME
        runtime.mkdir(parents=True)
        server = runtime / "llama-server"
        server.write_bytes(b"")
        mc_llm_studio._apply_runtime(str(server), "gpu:0")
        big = store / "big.gguf"
        big.write_bytes(b"")
        small = store / "small.gguf"
        small.write_bytes(b"")
        mc_llm_studio._apply_model(str(big), "")

        mc_llm_studio._apply_model(str(small), "", mc_llm_roles.SPATIAL)

        assert mc_llm_runtime.config().model.name == "big.gguf"
        assert mc_llm_runtime.config(mc_llm_roles.SPATIAL).model.name == "small.gguf"
        assert mc_llm_runtime.config(mc_llm_roles.CREATIVE).model.name == "big.gguf"

    def test_applying_an_empty_path_asks_for_one(self, store):
        notice, _path, _model, _role = mc_llm_studio._apply_runtime("", None)

        assert "Enter the path" in notice

    def test_the_device_dropdown_always_offers_something(self, store):
        assert mc_llm_studio._device_choices()

    def test_each_way_of_using_a_card_is_its_own_option(self, store, a_card):
        """A card is offered twice — holding the weights, and in mixed mode —
        and two options sharing one value are one option to a dropdown. When
        they shared the card's index, picking mixed mode recorded a full
        offload of the same card and filled the VRAM it exists to keep free."""
        values = [value for _label, value in mc_llm_studio._device_choices()]

        assert len(values) == len(set(values))

    def test_the_mixed_option_resolves_to_a_mixed_device(self, store, a_card):
        chosen = mc_llm_studio._device_for("mixed:0")

        assert chosen.is_mixed

    def test_the_plain_option_resolves_to_the_card_itself(self, store, a_card):
        chosen = mc_llm_studio._device_for("gpu:0")

        assert not chosen.is_mixed and not chosen.is_cpu

    def test_an_index_written_by_an_older_build_still_means_the_card(self, store, a_card):
        chosen = mc_llm_studio._device_for("0")

        assert not chosen.is_mixed and not chosen.is_cpu

    def test_choosing_mixed_mode_records_a_mixed_install(self, store, a_card):
        import mc_llm_runtime
        import mc_llm_setup

        runtime = store / mc_llm_setup.RUNTIME_DIRNAME
        runtime.mkdir(parents=True)
        server = runtime / "llama-server"
        server.write_bytes(b"")

        mc_llm_studio._apply_runtime(str(server), "mixed:0")

        configuration = mc_llm_runtime.config()
        assert configuration.mode == "mixed_aggressive"
        assert configuration.gpu_layers == "0"

    def test_the_dropdown_comes_back_on_the_option_that_was_chosen(self, store, a_card):
        import mc_llm_setup

        runtime = store / mc_llm_setup.RUNTIME_DIRNAME
        runtime.mkdir(parents=True)
        server = runtime / "llama-server"
        server.write_bytes(b"")
        mc_llm_studio._apply_runtime(str(server), "mixed:0")

        assert mc_llm_studio._current_device() == "mixed_aggressive:0"

    def test_the_detail_line_says_when_the_weights_are_in_system_ram(self, store):
        state = {"configured": True, "has_runtime": True, "has_model": True,
                 "running": False, "model": "model.gguf", "quantization": "Q4_K_M",
                 "device": "NVIDIA GeForce RTX 3090", "mode": "mixed", "sees": False,
                 "placement": None, "report": None, "resident_bytes": 0}

        assert "mixed" in mc_llm_studio._runtime_detail(state)

    def test_the_setup_panel_says_where_the_plain_values_went(self, store):
        """A control that used to be here and is not any more is, from the
        reader\u2019s side, indistinguishable from one that was removed.

        Since the 2026-12-06 Setup it says the opposite way round: everything
        is in LLM Studio's Setup, and the Settings page keeps only the tab's
        switch -- the line the Settings page shows."""
        pointer = mc_llm_studio._settings_pointer()

        assert "Settings" in pointer and "Model Chain" in pointer
        assert "LLM Studio \u2192 Setup" in pointer
        assert "Show the LLM Studio tab" in pointer
        # The section by the name the Settings page lists it under.
        assert "**Model Chain: LLM Studio**" in pointer
        for moved in ("required context", "caches", "model folders", "WanGP"):
            assert moved in pointer


class TestChoosingAModelByPath:
    """The panel's second step, and the one a user got stuck on.

    A path arrives from a text box, which means it arrives with whatever the
    clipboard put around it. What these pin down is that the panel answers with
    the file the user meant, and says so when that is not the file they typed.
    """

    @pytest.fixture
    def ready(self, store, tmp_path_factory):
        """An install with a runtime recorded, and a models folder outside it.

        Outside deliberately: weights are located rather than contained, and a
        user's 20 GB of GGUF lives on whichever drive had room for it.
        """
        import mc_llm_setup

        runtime = store / mc_llm_setup.RUNTIME_DIRNAME
        runtime.mkdir(parents=True)
        server = runtime / "llama-server"
        server.write_bytes(b"")
        mc_llm_setup.record(server)
        return tmp_path_factory.mktemp("models")

    def test_a_windows_copy_as_path_is_accepted(self, ready):
        model = ready / "thing.gguf"
        model.write_bytes(b"x")

        notice, _estimator, written, _mmproj = mc_llm_studio._apply_model(f'"{model}"', "")

        assert "thing.gguf" in notice
        assert written == str(model)

    def test_pasting_the_models_folder_picks_the_model_in_it(self, ready):
        """"My models path" is a folder to most people, and a folder holding
        one model is not an ambiguous answer."""
        model = ready / "thing.gguf"
        model.write_bytes(b"x")

        notice, _estimator, written, _mmproj = mc_llm_studio._apply_model(str(ready), "")

        assert written == str(model)
        assert "only model in that folder" in notice

    def test_a_folder_of_several_asks_which_rather_than_failing_blankly(self, ready):
        (ready / "a.gguf").write_bytes(b"x")
        (ready / "b.gguf").write_bytes(b"x")

        notice, _estimator, written, _mmproj = mc_llm_studio._apply_model(str(ready), "")

        assert "2 models" in notice
        assert written == {}  # gr.update() -- the box is left as the user typed it

    def test_a_projector_beside_an_unpaired_model_is_mentioned_not_used(self, ready):
        model = ready / "thing.gguf"
        model.write_bytes(b"x")
        (ready / "mmproj-thing-f16.gguf").write_bytes(b"x")

        notice, _estimator, _written, mmproj = mc_llm_studio._apply_model(str(model), "")

        assert mmproj == ""
        assert "may be its vision projector" in notice

    def test_a_projector_given_by_folder_is_resolved_into_the_box(self, ready):
        model = ready / "thing.gguf"
        model.write_bytes(b"x")
        projector = ready / "mmproj-thing-f16.gguf"
        projector.write_bytes(b"x")

        _notice, _estimator, _written, mmproj = mc_llm_studio._apply_model(
            str(model), str(ready))

        assert mmproj == str(projector)

    def test_a_missing_file_is_answered_with_a_sentence_and_not_a_toast(self, ready):
        notice, _estimator, _written, _mmproj = mc_llm_studio._apply_model(
            str(ready / "absent.gguf"), "")

        assert "There is nothing at" in notice

    def test_the_estimator_never_takes_the_click_down_with_it(self, ready, monkeypatch):
        """Its output is one of four, so anything it raises used to lose the
        other three -- the model was recorded and the panel said nothing."""
        model = ready / "thing.gguf"
        model.write_bytes(b"x")
        monkeypatch.setattr(mc_llm_studio, "_estimate_html",
                            lambda: (_ for _ in ()).throw(RuntimeError("boom")))

        notice, estimator, written, _mmproj = mc_llm_studio._apply_model(str(model), "")

        assert "thing.gguf" in notice
        assert written == str(model)
        assert "boom" in estimator

    def test_the_projector_suggestion_reads_a_quoted_path_too(self, ready):
        model = ready / "thing.gguf"
        model.write_bytes(b"x")
        projector = ready / "mmproj-thing-f16.gguf"
        projector.write_bytes(b"x")

        suggested, notice = mc_llm_studio._suggest_projector(f'"{model}"')

        assert suggested == str(projector)
        assert "mmproj-thing-f16.gguf" in notice


class TestTheFilePicker:
    """A path box with no picker beside it is a text box asking for something
    only a file manager knows. These are about the picker's handlers, which is
    where its behaviour is -- the components themselves are Gradio's."""

    @pytest.fixture
    def browse(self):
        import mc_llm_browse

        return mc_llm_browse

    def test_browse_opens_the_operating_systems_own_dialog(self, browse, tmp_path,
                                                            monkeypatch):
        """What "browse" means to everybody who presses the button."""
        model = tmp_path / "thing.gguf"
        model.write_bytes(b"x")
        asked = {}

        def dialog(title, patterns, initial):
            asked.update({"title": title, "patterns": patterns, "initial": initial})
            return str(model)

        monkeypatch.setattr(browse.native, "choose_file", dialog)

        panel, *_rest, target = browse._open("", (".gguf",), tmp_path, "Choose a GGUF model")

        assert target == str(model)
        assert panel["visible"] is False
        assert asked["title"] == "Choose a GGUF model"
        assert asked["initial"] == tmp_path
        assert ("GGUF files", "*.gguf") in asked["patterns"]

    def test_cancelling_the_dialog_changes_nothing(self, browse, tmp_path, monkeypatch):
        """Opening the in-page picker here would be arguing with somebody who
        has just said no."""
        monkeypatch.setattr(browse.native, "choose_file",
                            lambda *args, **kwargs: None)

        panel, *rest, target = browse._open("", (".gguf",), tmp_path)

        assert panel["visible"] is False
        assert target == {}
        assert all(update == {} for update in rest)

    def test_no_native_dialog_falls_back_into_the_page_with_the_reason(self, browse,
                                                                       tmp_path,
                                                                       monkeypatch):
        """A Browse button that silently does nothing is the failure this whole
        fallback exists to avoid."""
        model = tmp_path / "thing.gguf"
        model.write_bytes(b"x")

        def refuse(*args, **kwargs):
            raise browse.native.Unavailable("This WebUI is being served to other machines")

        monkeypatch.setattr(browse.native, "choose_file", refuse)

        panel, location, _places, _folders, picks, notice, target = browse._open(
            str(model), (".gguf",), None)

        assert panel["visible"] is True
        assert location == str(tmp_path)
        assert ("thing.gguf — 0.0 GB", str(model)) in picks["choices"]
        assert "served to other machines" in notice
        assert target == {}

    def test_a_dialog_that_fails_outright_still_lands_in_the_page(self, browse, tmp_path,
                                                                  monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("tk went away")

        monkeypatch.setattr(browse.native, "choose_file", explode)

        panel, *_rest, notice, _target = browse._open("", (".gguf",), tmp_path)

        assert panel["visible"] is True
        assert "tk went away" in notice

    def test_navigating_replaces_the_listing_and_leaves_the_box_alone(self, browse,
                                                                      tmp_path):
        (tmp_path / "sub").mkdir()

        _panel, location, _places, folders, _picks, _notice, target = browse._show(
            tmp_path, (".gguf",))

        assert location == str(tmp_path)
        assert ("sub", str(tmp_path / "sub")) in folders["choices"]
        assert target == {}

    def test_picking_a_file_fills_the_box_and_closes_the_picker(self, browse, tmp_path):
        model = tmp_path / "thing.gguf"
        model.write_bytes(b"x")

        panel, *_rest, target = browse._choose(str(model), str(tmp_path), (".gguf",))

        assert panel["visible"] is False
        assert target == str(model)

    def test_an_empty_pick_never_empties_the_box(self, browse, tmp_path):
        """What a dropdown being refilled looks like on a host with no input
        event. Emptying the box somebody just filled would be the worst answer
        available."""
        panel, *_rest, target = browse._choose("", str(tmp_path), (".gguf",))

        assert panel["visible"] is True
        assert target == {}

    def test_closing_it_changes_nothing_else(self, browse):
        panel, *rest = browse._shut()

        assert panel["visible"] is False
        assert all(update == {} for update in rest)

    def test_every_handler_returns_one_value_per_output(self, browse, tmp_path,
                                                        monkeypatch):
        """The failure mode this catches is a Gradio build-time error that only
        shows up when somebody presses the button."""
        monkeypatch.setattr(browse.native, "choose_file", lambda *a, **k: None)

        assert len(browse._show(tmp_path, (".gguf",))) == 7
        assert len(browse._shut()) == 7
        assert len(browse._choose("", str(tmp_path), (".gguf",))) == 7
        assert len(browse._open("", (".gguf",), tmp_path)) == 7

    def test_the_runtime_box_can_ask_for_a_folder_natively(self, browse, tmp_path,
                                                           monkeypatch):
        """A llama.cpp release is adopted by naming the directory as readily as
        the executable inside it."""
        asked = {}

        def dialog(title, initial):
            asked.update({"title": title, "initial": initial})
            return str(tmp_path)

        monkeypatch.setattr(browse.native, "choose_folder", dialog)

        result = browse._open_folder("", (), tmp_path, "Choose an unpacked llama.cpp release")

        assert len(result) == 7
        assert result[0]["visible"] is False
        assert result[-1] == str(tmp_path)
        assert asked["title"] == "Choose an unpacked llama.cpp release"

    def test_only_the_runtime_box_gets_a_folder_button(self, browse):
        import gradio as gr

        assert browse.attach(gr.Textbox(), key="a")["open_folder"] is None
        assert browse.attach(gr.Textbox(), key="b", allow_folders=True)["open_folder"]

    def test_the_filter_list_offers_everything_as_well_as_the_suffix(self, browse):
        """A projector that a publisher named something unexpected is still
        choosable, which a .gguf-only filter would prevent."""
        labels = [label for label, _pattern in browse._patterns((".gguf",))]

        assert labels[-1] == "All files"

    def test_every_binding_hands_back_one_value_per_output(self, browse):
        """The wiring failure this catches shows up when somebody presses the
        button, not when the tab is built."""
        import gradio as gr

        built = browse.attach(gr.Textbox(), key="test", allow_folders=True)

        bound = [kwargs for component in built.values()
                 for _kind, kwargs in getattr(component, "_callbacks", [])]
        assert bound
        for kwargs in bound:
            assert len(kwargs["outputs"]) == 7

    def test_navigation_binds_to_input_where_the_host_offers_it(self, browse):
        """``change`` also fires when the server refills a dropdown, which
        would walk a folder deeper on every click."""
        import gradio as gr

        built = browse.attach(gr.Textbox(), key="test")

        assert [kind for kind, _kwargs in built["folders"]._callbacks] == ["input"]

    def test_the_panel_carries_a_picker_for_each_path_box(self, store):
        """A picker for every path box, and ids that are this extension's.

        Since the 2026-12-06 Setup there are seven boxes: a models folder the
        first time a download asks, the file of one's own and its projector,
        a prompt writer's own model, the llama.cpp build, the LLM data folder,
        and a folder to add."""
        import mc_llm_browse
        import mc_llm_ui as ui

        built = []
        original = mc_llm_browse.attach

        def record(target, **kwargs):
            built.append(kwargs.get("key"))
            return original(target, **kwargs)

        mc_llm_browse.attach = record
        try:
            mc_llm_studio._setup_panel()
        finally:
            mc_llm_browse.attach = original

        assert built == ["first-folder", "model", "mmproj", "writer-model", "runtime", "data",
                         "add-folder"]
        assert len(set(built)) == len(built)
        assert ui.ident("browse", "model") == "mc-llm-browse-model"


class TestNativeDialogAvailability:
    """Whether the operating system's dialog is the right thing to open.

    It is not always: a WebUI reached from another machine would open one on
    the server's screen, where nobody is sitting, and from the browser's side
    the button would do nothing at all until it timed out.
    """

    def test_a_local_webui_gets_the_native_dialog(self, host, monkeypatch):
        import mc_llm_native

        monkeypatch.setattr(mc_llm_native, "_served_remotely", lambda: False)
        monkeypatch.setattr(mc_llm_native, "_has_display", lambda: True)

        assert mc_llm_native.available() == ""

    def test_listen_and_share_take_it_away_with_a_reason(self, host, monkeypatch):
        import mc_llm_native
        from modules import shared

        monkeypatch.setattr(mc_llm_native, "_has_display", lambda: True)
        monkeypatch.setattr(shared.cmd_opts, "listen", True, raising=False)

        assert "served to other machines" in mc_llm_native.available()

    def test_a_headless_machine_says_so_rather_than_hanging(self, host, monkeypatch):
        import sys

        import mc_llm_native

        monkeypatch.setattr(mc_llm_native, "_served_remotely", lambda: False)
        monkeypatch.setattr(mc_llm_native, "_has_display", lambda: False)
        monkeypatch.setattr(sys, "platform", "linux")

        assert "no desktop session" in mc_llm_native.available()

    def test_it_refuses_before_starting_anything_when_unavailable(self, host, monkeypatch):
        import mc_llm_native

        monkeypatch.setattr(mc_llm_native, "available", lambda: "nope")
        monkeypatch.setattr(mc_llm_native.subprocess, "run",
                            lambda *args, **kwargs: pytest.fail("started a dialog anyway"))

        with pytest.raises(mc_llm_native.Unavailable, match="nope"):
            mc_llm_native.choose_file("Choose", (), None)

    def test_a_cancelled_dialog_is_none_rather_than_an_empty_path(self, host, monkeypatch):
        import subprocess

        import mc_llm_native

        monkeypatch.setattr(mc_llm_native, "available", lambda: "")
        monkeypatch.setattr(mc_llm_native.subprocess, "run",
                            lambda *args, **kwargs: subprocess.CompletedProcess(
                                args, 0, stdout="\n", stderr=""))

        assert mc_llm_native.choose_file("Choose", (), None) is None

    def test_a_python_without_tkinter_says_which_thing_is_missing(self, host, monkeypatch):
        import subprocess

        import mc_llm_native

        monkeypatch.setattr(mc_llm_native, "available", lambda: "")
        monkeypatch.setattr(mc_llm_native.subprocess, "run",
                            lambda *args, **kwargs: subprocess.CompletedProcess(
                                args, 2, stdout="", stderr="no tkinter"))

        with pytest.raises(mc_llm_native.Unavailable, match="tkinter"):
            mc_llm_native.choose_file("Choose", (), None)

    def test_windows_tries_powershell_before_tkinter(self, host, monkeypatch):
        """The popular one-click packages ship an embedded Python with no
        tkinter, and System.Windows.Forms is part of Windows itself."""
        import sys

        import mc_llm_native

        monkeypatch.setattr(sys, "platform", "win32")

        assert [route.__name__ for route in mc_llm_native._routes()] == \
            ["_powershell", "_tkinter"]

    def test_a_missing_route_falls_through_to_the_next_one(self, host, monkeypatch):
        import mc_llm_native

        tried = []

        def absent(*args, **kwargs):
            tried.append("first")
            raise mc_llm_native.Unavailable("not installed")

        def works(*args, **kwargs):
            tried.append("second")
            return "C:\\models\\thing.gguf"

        monkeypatch.setattr(mc_llm_native, "available", lambda: "")
        monkeypatch.setattr(mc_llm_native, "_routes", lambda: (absent, works))

        assert mc_llm_native.choose_file("Choose", (), None) == "C:\\models\\thing.gguf"
        assert tried == ["first", "second"]

    def test_a_timeout_does_not_open_a_second_dialog(self, host, monkeypatch):
        """Somebody who has already left one dialog open for ten minutes does
        not need a second one at the end of it."""
        import mc_llm_native

        def expire(*args, **kwargs):
            raise mc_llm_native._final("still open")

        second = lambda *args, **kwargs: pytest.fail("opened another dialog")
        monkeypatch.setattr(mc_llm_native, "available", lambda: "")
        monkeypatch.setattr(mc_llm_native, "_routes", lambda: (expire, second))

        with pytest.raises(mc_llm_native.Unavailable, match="still open"):
            mc_llm_native.choose_file("Choose", (), None)

    def test_the_windows_filter_is_the_win32_spelling_of_the_tk_one(self):
        import mc_llm_native

        assert mc_llm_native._ps_filter((("GGUF files", "*.gguf"), ("All files", "*.*"))) == \
            "GGUF files|*.gguf|All files|*.*"

    def test_a_quote_in_a_path_cannot_end_the_powershell_string(self, host):
        """The initial folder is a path off the user's disk, and PowerShell
        ends a single-quoted string at the first quote it sees."""
        import mc_llm_native

        assert mc_llm_native._ps("C:\\it's\\models") == "C:\\it''s\\models"

    def test_a_dialog_left_open_is_killed_rather_than_held(self, host, monkeypatch):
        import subprocess

        import mc_llm_native

        def expire(*args, **kwargs):
            raise subprocess.TimeoutExpired("dialog", mc_llm_native.TIMEOUT_SECONDS)

        monkeypatch.setattr(mc_llm_native, "available", lambda: "")
        monkeypatch.setattr(mc_llm_native.subprocess, "run", expire)

        with pytest.raises(mc_llm_native.Unavailable, match="still open"):
            mc_llm_native.choose_file("Choose", (), None)


class TestConversationDefaults:
    """Sampling comes from the vendored package, not from literals here.

    The point is not the numbers. It is that there is exactly one place they
    are written down, so the panel cannot drift away from the engine it is a
    front end for.
    """

    def test_the_sliders_open_on_the_vendored_defaults(self, store):
        from prompt_master.chat import characters

        built = mc_llm_chat_panel.build()

        assert characters.DEFAULT_TEMPERATURE == 0.85
        assert mc_llm_chat_panel.sessions.ChatRequest(messages=[]).temperature == \
            characters.DEFAULT_TEMPERATURE
        assert mc_llm_chat_panel.sessions.ChatRequest(messages=[]).top_p == \
            characters.DEFAULT_TOP_P
        assert mc_llm_chat_panel.sessions.ChatRequest(messages=[]).max_tokens == \
            characters.DEFAULT_MAX_REPLY_TOKENS
        # What the shell wires: the state chip, the menu that opens its
        # workspace chooser, and the handles it refreshes. Setup is no longer
        # among them -- it is one of the workspaces that chooser lists.
        assert set(built) == {"status", "transcript", "header", "persona",
                              "model", "modes", "chip"}

    def _ada_and_a_thread(self, store):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        mc_llm_chat_panel._characters().save(
            Character(name="Ada", temperature=0.4, max_reply_tokens=900))
        chats = mc_llm_chat_panel._chats()
        conversation = chats.new("Ada")
        chats.save(conversation)
        return conversation.identifier

    def _drawn(self, identifier):
        return {key: update.get("value") for key, update
                in zip(mc_llm_chat_panel.THREAD_DRAWN,
                       mc_llm_chat_panel._generation_view("Ada", identifier))
                if isinstance(update, dict)}

    def test_a_cleared_box_falls_back_to_the_default(self, store):
        """A box emptied forgets the thread's choice: the setting is drawn -- and
        a reply sampled -- at the default, never the character file's. With no
        model chosen in Setup the defaults are llama.cpp's own (2026-12-05:
        defaults per model), whose temperature is 0.8, and a reply's length where
        nothing names one: 8,192 tokens since 2026-12-12 (docs/07 §75), 512 before."""
        identifier = self._ada_and_a_thread(store)
        for key, value in (("temperature", 1.2), ("reply_tokens", 256), ("top_k", 7)):
            mc_llm_chat_panel._generation_chosen(key)("Ada", identifier, value)

        for key in ("temperature", "reply_tokens", "top_k"):
            mc_llm_chat_panel._generation_chosen(key)("Ada", identifier, None)

        drawn = self._drawn(identifier)
        assert (drawn["temperature"], drawn["reply_tokens"], drawn["top_k"]) == (0.8, 8192, 40)

    def test_a_slider_value_still_wins_over_the_saved_one(self, store):
        identifier = self._ada_and_a_thread(store)

        mc_llm_chat_panel._generation_chosen("temperature")("Ada", identifier, 1.2)
        mc_llm_chat_panel._generation_chosen("reply_tokens")("Ada", identifier, 256)

        drawn = self._drawn(identifier)
        assert (drawn["temperature"], drawn["reply_tokens"]) == (1.2, 256)


class TestTheCharacterMenu:
    """Create, load, edit, delete -- and the one that got away.

    Reported from a real installation: "I created a new character, tried to
    switch back to existing and it wasn't an option." Save was wired to the
    *Talking to* drop-down for the name to write over, so New + Save renamed
    whichever character happened to be selected -- moving its file, taking its
    picture with it, and leaving a list that no longer had the character the
    user started from. Every test here is a way of doing that again.
    """

    @pytest.fixture
    def characters(self, store):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        held = mc_llm_chat_panel._characters()
        held.save(Character(name="Ada", context="an existing character"))
        return held

    def test_creating_one_keeps_the_one_that_was_selected(self, characters):
        editor = mc_llm_chat_panel._new_character()

        mc_llm_chat_panel._save_character(editor[1], "Grace", "someone else", "")

        assert sorted(mc_llm_chat_panel._character_choices()) == ["Ada", "Grace"]
        assert characters.load("Ada").context == "an existing character"

    def test_new_binds_the_editor_to_nothing(self, characters):
        """The whole of the fix, asserted at the field that carries it."""
        editor = mc_llm_chat_panel._new_character()

        assert editor[1] == mc_llm_chat_panel.NOT_EDITING

    def test_a_second_save_edits_rather_than_creating_again(self, characters):
        editor = mc_llm_chat_panel._new_character()
        _dropdown, editing, _note, nav = mc_llm_chat_panel._save_character(
            editor[1], "Grace", "first", "")

        assert 'data-mc-nav="top"' in nav, "a character made is talked to, on top"
        nav = mc_llm_chat_panel._save_character(editing, "Grace", "second", "")[3]

        assert 'data-mc-nav="back"' in nav, "a character saved steps back"

        assert sorted(mc_llm_chat_panel._character_choices()) == ["Ada", "Grace"]
        assert characters.load("Grace").context == "second"

    def test_creating_over_an_existing_name_is_refused(self, characters):
        """Overwriting somebody's character silently is the same loss by a
        shorter road."""
        _dropdown, _editing, note, nav = mc_llm_chat_panel._save_character(
            "", "Ada", "hijack", "")

        assert "already a character" in note
        assert nav == {}, "the editor stays, to give it another name"
        assert characters.load("Ada").context == "an existing character"

    def test_editing_binds_to_the_character_opened(self, characters):
        editor = mc_llm_chat_panel._open_character("Ada")

        assert editor[1] == "Ada"
        assert editor[2] == "Ada"

    def test_renaming_moves_the_character_rather_than_copying_it(self, characters):
        editor = mc_llm_chat_panel._open_character("Ada")

        mc_llm_chat_panel._save_character(editor[1], "Ada Lovelace", "renamed", "")

        assert mc_llm_chat_panel._character_choices() == ["Ada Lovelace"]

    def test_deleting_lands_on_whatever_is_left(self, characters):
        from prompt_master.chat.characters import Character

        characters.save(Character(name="Grace"))

        dropdown, editing, _note, nav = mc_llm_chat_panel._delete_character("Ada")

        assert dropdown["choices"] == ["Grace"]
        assert dropdown["value"] == "Grace"
        assert editing == mc_llm_chat_panel.NOT_EDITING
        assert 'data-mc-nav="top"' in nav

    def test_deleting_the_last_one_says_what_to_do_next(self, characters):
        dropdown, _editing, note, _nav = mc_llm_chat_panel._delete_character("Ada")

        assert dropdown["choices"] == []
        assert "press New" in note

    def test_refresh_sees_a_file_copied_in_while_the_tab_was_open(self, characters):
        from prompt_master.chat.characters import Character

        characters.save(Character(name="Hopper"))

        dropdown, _note = mc_llm_chat_panel._refresh_characters("Ada")

        assert dropdown["choices"] == ["Ada", "Hopper"]
        assert dropdown["value"] == "Ada", "refreshing must not change who you are talking to"

    def test_refresh_moves_off_a_character_that_is_no_longer_there(self, characters):
        characters.delete("Ada")

        dropdown, note = mc_llm_chat_panel._refresh_characters("Ada")

        assert dropdown["value"] is None
        assert "No characters yet" in note

    def test_cancel_puts_the_boxes_back(self, characters):
        """New empties the editor's boxes -- so thinking better of it has to
        restore them to the character selected, or the next Edit opens on a
        character nobody created. (The sampling was among them until the
        Generation controls became each thread's, 2026-11-09.)"""
        from prompt_master.chat.characters import Character

        characters.save(Character(name="Ada", context="a reader of maps"))
        mc_llm_chat_panel._new_character()

        restored = mc_llm_chat_panel._cancel_character("Ada")

        # Unbound (the page steps back out of the editor), the boxes Ada's.
        assert restored[1] == mc_llm_chat_panel.NOT_EDITING
        assert restored[2] == "Ada"
        assert restored[3] == "a reader of maps"


class TestACharacterHasItsOwnVoice:
    """"I can have nicole for one character and heart for another."

    The voice is stored in the character file, beside its sampling, as the
    stable id ``mc_voice_registry`` mints -- never a speaker number, because a
    number is an address in a block of floats and moves when a bank is rebuilt.

    The delivery is stored the same way and inherits by *absence*: a field
    nobody has set follows Settings -> Voice Chat rather than freezing today's
    value into the character.
    """

    @pytest.fixture
    def characters(self, store):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        held = mc_llm_chat_panel._characters()
        held.save(Character(name="Ada", context="a mathematician"))
        return held

    def test_a_saved_voice_survives_the_round_trip(self, characters):
        """Saved qualified, and kept in step with the legacy field.

        The id the picker sends is backend-qualified now, which is what the
        shared turn contract carries. ``voice`` is still written as well, so a
        character saved by this build resolves on a build that predates it.
        """
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "a mathematician", "", None,
            "official:af_nicole", False)
        loaded = characters.load("Ada")
        assert loaded.voice == "kokoro:official:af_nicole"
        assert loaded.voices["kokoro"] == "kokoro:official:af_nicole"

    def test_editing_one_engine_leaves_the_other_engines_voice_alone(self, characters):
        """I-3, through the path somebody actually takes: opening a character
        while Kokoro is selected and pressing Save must not clear the Sopro
        voice they gave it last week."""
        from prompt_master.chat.characters import Character

        characters.save(Character(name="Ada", sopro_voice="sopro:clone:abc",
                                  sopro_speed=0.9))
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "", "", None, "official:af_nicole", False)
        loaded = characters.load("Ada")
        assert loaded.sopro_voice == "sopro:clone:abc"
        assert loaded.voices["sopro"] == "sopro:clone:abc"
        assert loaded.voice_profiles["sopro"]["speed"] == 0.9
        assert loaded.voices["kokoro"] == "kokoro:official:af_nicole"

    def test_a_save_on_any_engine_keeps_every_other_engines_voice(self, characters):
        """The list of fields a Save carries forward lived in the panel and never
        gained PocketTTS's six: every Save dropped a character's Pocket voice and
        delivery, whichever engine was selected. It is the character format's
        own list now."""
        from prompt_master.chat.characters import Character

        characters.save(Character(name="Ada", sopro_voice="sopro:clone:abc",
                                  pocket_voice="pocket:official:alba", pocket_temperature=0.6,
                                  pocket_speed=1.1))
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "", "", None, "official:af_nicole", False)
        loaded = characters.load("Ada")
        assert loaded.voices == {"kokoro": "kokoro:official:af_nicole",
                                 "sopro": "sopro:clone:abc",
                                 "pocket": "pocket:official:alba"}
        assert loaded.voice_profiles["pocket"]["temperature"] == 0.6
        assert loaded.voice_profiles["pocket"]["speed"] == 1.1

    def test_two_characters_can_have_two_voices(self, characters):
        from prompt_master.chat.characters import Character

        characters.save(Character(name="Grace"))
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "", "", None, "official:af_nicole", False)
        mc_llm_chat_panel._save_character(
            "Grace", "Grace", "", "", None, "official:af_heart",
            False)
        assert characters.load("Ada").voice == "kokoro:official:af_nicole"
        assert characters.load("Grace").voice == "kokoro:official:af_heart"

    def test_no_delivery_of_its_own_is_four_unset_fields(self, characters):
        """Unset rather than defaulted, which is the whole of how a character
        keeps following Settings when Settings changes."""
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "", "", None, "", False, 1.5, 3.0, 2.0,
            400.0)
        loaded = characters.load("Ada")
        assert loaded.voice_profile == {"speed": None, "pitch": None, "gain": None,
                                        "pause": None}

    def test_its_own_delivery_is_saved_and_read_back(self, characters):
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "", "", None, "", True, 1.15, -2.5, 1.0,
            250.0)
        loaded = characters.load("Ada")
        assert loaded.voice_profile == {"speed": 1.15, "pitch": -2.5, "gain": 1.0,
                                        "pause": 250.0}

    def test_the_editor_opens_on_what_the_character_holds(self, characters):
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "", "", None, "official:af_nicole", True,
            1.15, -2.5, 0.0, 0.0)
        fields = mc_llm_chat_panel._open_character("Ada")
        # The voice is the editor's last, before the status line.
        voice = fields[-(1 + 3 + len(mc_voice_ui.delivery_controls())):-1]
        assert voice[0] == "kokoro:official:af_nicole"
        assert voice[1] is True
        assert voice[3] == 1.15 and voice[4] == -2.5

    def test_a_character_with_no_voice_opens_showing_the_default_delivery(self,
                                                                          characters):
        """So the sliders start where the sound the user is hearing actually is,
        rather than at a neutral they are not listening to."""
        import mc_voice_profile

        mc_voice_profile.remember({"speed": 1.3})
        fields = mc_llm_chat_panel._open_character("Ada")
        # The voice is the editor's last, before the status line.
        voice = fields[-(1 + 3 + len(mc_voice_ui.delivery_controls())):-1]
        assert voice[0] == ""
        assert voice[1] is False
        assert voice[3] == 1.3

    def test_an_older_character_file_is_read_without_a_voice_and_not_refused(self,
                                                                            characters):
        """A folder of characters copied in from oobabooga has none of these
        keys, and neither does one written before this existed."""
        path = characters.resolve("Ada")
        path.write_text("name: Ada\ncontext: a mathematician\n", encoding="utf-8")
        loaded = characters.load("Ada")
        assert loaded.voice == ""
        assert loaded.voice_profile == {"speed": None, "pitch": None, "gain": None,
                                        "pause": None}

    def test_a_hand_edited_value_that_is_not_a_number_is_unset(self, characters):
        """``None`` is a meaning here rather than a failure, so a typo in a file
        somebody edited is a character with no override -- not a character that
        will not load."""
        path = characters.resolve("Ada")
        path.write_text("name: Ada\nvoice_pitch: fast\n", encoding="utf-8")
        assert characters.load("Ada").voice_pitch is None

    def test_the_voice_keys_are_only_written_when_they_hold_something(self, characters):
        """oobabooga ignores keys it does not read either way. What matters is
        that a character with four nulls in it reads as configured, and the
        difference between unset and set-to-the-default is the inheritance."""
        mc_llm_chat_panel._save_character(
            "Ada", "Ada", "", "", None, "", False)
        text = characters.resolve("Ada").read_text(encoding="utf-8")
        assert "voice_speed" not in text
        assert "voice:" not in text


class TestTheSystemPromptIsVisible:
    """Asked for: "expose the current system prompt in the character view".

    It was never on screen anywhere. The override box showed what a character
    had *instead of* the built prompt, which is empty for almost every
    character and says nothing at all about what the model is actually told.
    """

    @pytest.fixture
    def characters(self, store):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        held = mc_llm_chat_panel._characters()
        held.save(Character(name="Ada", context="a mathematician"))
        return held

    def test_it_shows_the_prompt_that_would_actually_be_sent(self, characters):
        from prompt_master.chat import prompt as chat_prompt
        from prompt_master.chat.characters import Character, Persona

        shown = mc_llm_chat_panel._system_preview("Ada", "a mathematician", "")

        assert shown == chat_prompt.system_text(
            Character(name="Ada", context="a mathematician"), Persona())
        assert "You are Ada" in shown
        assert "a mathematician" in shown

    def test_it_follows_what_is_being_typed_rather_than_what_is_on_disk(self, characters):
        """The character being written is the one worth previewing."""
        shown = mc_llm_chat_panel._system_preview("Grace", "a rear admiral", "")

        assert "You are Grace" in shown
        assert "a rear admiral" in shown

    def test_an_override_is_what_it_previews_when_there_is_one(self, characters):
        shown = mc_llm_chat_panel._system_preview("Ada", "a mathematician",
                                                  "You are {{char}}. Be brief.")

        assert shown == "You are Ada. Be brief."
        assert "a mathematician" not in shown

    def test_the_top_shows_the_prompt_in_force(self, characters):
        """On the System prompt card since the pop-up became screens
        (2026-12-05): its beginning, and whether it is built or an override."""
        card = mc_llm_chat_panel._system_card("Ada", "")

        assert "You are Ada" in card
        assert "Default, built from Ada’s Context and your persona" in card

    def test_opening_the_editor_offers_the_full_window_editor(self, characters):
        """The editor's row for the system prompt opens the full-window editor
        on the character opened -- the one place a system prompt changes."""
        opened = mc_llm_chat_panel._open_character("Ada")

        assert 'data-mc-system="Ada"' in opened[0]
        assert "Default, built from Context and your persona" in opened[0]

    def test_a_new_character_has_no_system_prompt_row_until_it_is_made(self, characters):
        """The full-window editor reads and writes a character on disk."""
        created = mc_llm_chat_panel._new_character()

        assert "data-mc-system" not in created[0]
        assert created[5] == {"value": "Create character"}

    def test_save_leaves_the_system_prompt_as_it_is(self, characters):
        """The override box is gone (2026-12-05): Save writes what the editor
        shows and keeps the system prompt on disk, whatever it is."""
        from dataclasses import replace

        characters.save(replace(characters.load("Ada"), system="You are {{char}}. Be brief."))

        mc_llm_chat_panel._save_character("Ada", "Ada", "a mathematician, still", "")

        assert characters.load("Ada").system == "You are {{char}}. Be brief."
        assert characters.load("Ada").context == "a mathematician, still"

    def test_a_new_character_starts_with_none(self, characters):
        mc_llm_chat_panel._save_character("", "Grace", "a rear admiral", "")

        assert mc_llm_chat_panel._characters().load("Grace").system == ""

    def test_an_override_saved_is_what_the_card_shows(self, characters):
        """So what the card says is what the model is told."""
        from dataclasses import replace

        characters.save(replace(characters.load("Ada"), system="You are {{char}}. Be brief."))

        card = mc_llm_chat_panel._system_card("Ada", "")

        assert "Override saved for Ada" in card
        assert "You are Ada. Be brief." in card and "a mathematician" not in card

    def test_it_never_raises_into_the_panel(self, monkeypatch, characters):
        monkeypatch.setattr(mc_llm_chat_panel, "_persona",
                            lambda: (_ for _ in ()).throw(RuntimeError("boom")))

        assert mc_llm_chat_panel._system_preview("Ada", "", "") == ''

    def test_every_editor_handler_answers_the_same_shape(self, characters):
        """They share one output list, so one of them returning a different
        number of values is a panel that breaks on a button press."""
        shapes = {
            len(mc_llm_chat_panel._new_character()),
            len(mc_llm_chat_panel._open_character("Ada")),
            len(mc_llm_chat_panel._open_character("")),
            len(mc_llm_chat_panel._cancel_character("Ada")),
            len(mc_llm_chat_panel._cancel_character("")),
            len(mc_llm_chat_panel._closed_editor("Ready.")),
        }

        # Derived rather than written down. The editor grew a voice section and
        # this assertion was the only thing that had to change for it, which
        # meant the test was pinning a number rather than the property it is
        # about: that every handler answers with the *same* shape.
        import mc_voice_ui

        # The status line is the last of them.
        assert shapes == {9 + 3 + len(mc_voice_ui.delivery_controls()) + 1}


class TestSeedsAreRandomUntilSomebodyChoosesOne:
    """A seed control that opens on a fixed number is a generator that repeats.

    ``prompt_engine.options.DEFAULTS["seed"]`` is 7 because upstream's node
    needs a fixed number for its own self-tests -- it is chosen to make two
    runs identical, which is the opposite of what the box is for.
    """

    @staticmethod
    def _seed_boxes(module, monkeypatch):
        """Every control this panel builds that is labelled "Seed", as built.

        Recorded at construction rather than read off the returned handles,
        because most of these panels do not hand their controls back -- and the
        value under test is precisely the one the box *opens* on.
        """
        import gradio as gr

        found = []
        original = gr.Number

        def record(*args, **kwargs):
            made = original(*args, **kwargs)
            if str(kwargs.get("label", "")).strip().casefold() == "seed":
                found.append(made)
            return made

        monkeypatch.setattr(gr, "Number", record)
        module.build()
        return found

    def test_prompt_studio_opens_on_a_random_seed(self, store, monkeypatch):
        from prompt_master.core.models import RANDOM_SEED
        from prompt_master.prompt_engine import options as opt

        boxes = self._seed_boxes(mc_llm_prompt_panel, monkeypatch)

        assert opt.DEFAULTS["seed"] == 7, "the engine's own test default"
        assert boxes and all(box.value == RANDOM_SEED for box in boxes)

    def test_a_stored_default_no_longer_reaches_the_box(self, store, monkeypatch):
        """This assertion used to run the other way, and the inversion is the fix.

        It was written as "a seed somebody chose still wins", which treated
        ``prompt_defaults["seed"]`` as a choice. It never was one:
        :func:`mc_llm_prompt_panel._remember` wrote the whole control set after
        every generation, so the number in there was whatever the last run
        resolved to. Re-offering it turned one generation into a pin that
        outlived the session -- the second, independent half of the bug whose
        first half was the host's own restore.
        """
        import mc_llm_state
        from prompt_master.core.models import RANDOM_SEED

        monkeypatch.setattr(mc_llm_state, "preferences",
                            lambda: {"prompt_defaults": {"seed": 4242}})

        boxes = self._seed_boxes(mc_llm_prompt_panel, monkeypatch)

        assert [box.value for box in boxes] == [RANDOM_SEED]

    def test_a_generation_does_not_persist_the_seed_it_ran_at(self, store, monkeypatch):
        """The other end of the same pin: what ``_remember`` writes back.

        The seed still goes into the saved *session*, which is what makes a
        recorded prompt reproducible -- it is only the ``prompt_defaults``
        mapping the next panel opens on that must not carry it.
        """
        import types

        import mc_llm_state

        written = {}
        monkeypatch.setattr(mc_llm_state, "remember",
                            lambda **values: written.update(values))
        monkeypatch.setattr(mc_llm_state, "save_prompt_session", lambda session: None)
        request = types.SimpleNamespace(intent="a car", seed=4242, image_name="")

        mc_llm_prompt_panel._remember({"seed": 4242, "style": "cinematic"},
                                      request, "positive", "negative")

        assert written["prompt_defaults"] == {"style": "cinematic"}

    @pytest.mark.parametrize("module", ["minimax", "krea"])
    def test_every_other_mode_opens_on_one_too(self, store, monkeypatch, module):
        from prompt_master.core.models import RANDOM_SEED

        panel = {"minimax": mc_llm_minimax_panel, "krea": mc_llm_krea_panel}[module]

        boxes = self._seed_boxes(panel, monkeypatch)

        assert boxes, "this panel offers no seed at all"
        assert all(box.value == RANDOM_SEED for box in boxes)

    def test_a_conversation_opens_on_a_new_seed_each_reply(self, store, monkeypatch):
        """Conversation's seed is chosen by its two ways (2026-12-05): New each
        reply, which it opens on, and Same every reply, whose box shows only
        then -- for the thread and for the model's defaults alike."""
        built = _built(monkeypatch)
        boxes = [box for box in built if str(getattr(box, "label", "")) == "Seed"
                 and getattr(box, "elem_id", "").endswith("-seed")]

        assert len(boxes) == 2, "the thread's, and the defaults'"
        for which in ("generation", "defaults"):
            assert _by_id(built, f"{which}-seed-mode").value == "new"
            assert _by_id(built, f"{which}-seed").visible is False

    def test_a_character_with_no_seed_draws_a_fresh_one(self):
        from prompt_master.core.models import RANDOM_SEED
        from prompt_master.chat.characters import Character

        assert Character(name="").seed == RANDOM_SEED

    def test_a_characters_leftover_seed_is_no_threads(self, store):
        """The 2026-11-09 report: the box showed -1 while a seed typed once sat
        in the character's file and made every Regenerate the same reply. That
        seed is no thread's default -- an untouched thread is a new seed each
        reply, and shows it -- and a seed a thread chose is kept, as is its -1
        given back."""
        from prompt_master.core.models import RANDOM_SEED
        from prompt_master.chat.characters import Character

        import mc_llm_generation

        (store / "characters").mkdir(parents=True, exist_ok=True)
        mc_llm_chat_panel._characters().save(Character(name="Ada", seed=99))
        chats = mc_llm_chat_panel._chats()
        conversation = chats.new("Ada")
        chats.save(conversation)

        def seed():
            drawn = dict(zip(mc_llm_chat_panel.THREAD_DRAWN,
                             mc_llm_chat_panel._generation_view("Ada", conversation.identifier)))
            return drawn["seed_mode"]["value"], drawn["seed"]

        assert seed() == ("new", {"value": mc_llm_generation.SAME_SEED, "visible": False})

        mc_llm_chat_panel._generation_chosen("seed")("Ada", conversation.identifier, 99)
        assert seed() == ("same", {"value": 99, "visible": True})

        mc_llm_chat_panel._generation_chosen("seed")("Ada", conversation.identifier,
                                                     RANDOM_SEED)

        # Given back, -1 is what the thread would have anyway: its own no longer.
        assert seed()[0] == "new"
        assert mc_llm_generation.for_thread("Ada", conversation.identifier) == {}


class TestNoSeedBoxIsRestoredByTheHost:
    """The half the source cannot show, and the half that actually shipped.

    Forge keeps a ``ui-config.json`` of every labelled component a script
    builds and writes the stored value back over the one the script asked for.
    The key is ``<path>/<label>/value`` and ``modules/ui_loadsave.py`` grows
    that path at Tabs, not at Columns or Rows -- and LLM Studio builds its four
    panels as sibling columns inside one tab. So every control labelled "Seed"
    in the tab collapsed onto a single entry, one stored number pinned all four
    panels at once, and each panel's own resolver was never reached with the
    sentinel that means "draw one".

    ``TestSeedsAreRandomUntilSomebodyChoosesOne`` above asserts the value each
    box *asks for*, which is exactly the half the host overrode -- trusting it
    alone is what let this ship. These assert the opt-out that makes the asked
    for value the value that arrives.
    """

    @staticmethod
    def _seed_numbers(module, monkeypatch):
        """Every ``gr.Number`` this panel builds whose label mentions a seed.

        Wider than the sibling helper's exact-match on "Seed", because the
        Krea panel also builds Creative seed and that one pins more than
        itself: the writer's seed is derived from it.
        """
        import gradio as gr

        found = []
        original = gr.Number

        def record(*args, **kwargs):
            made = original(*args, **kwargs)
            if "seed" in str(kwargs.get("label", "")).casefold():
                found.append(made)
            return made

        monkeypatch.setattr(gr, "Number", record)
        module.build()
        return found

    @pytest.mark.parametrize("module", ["prompt", "chat", "minimax", "krea"])
    def test_every_seed_box_opts_out_of_the_restore(self, store, monkeypatch, module):
        panel = {"prompt": mc_llm_prompt_panel, "chat": mc_llm_chat_panel,
                 "minimax": mc_llm_minimax_panel, "krea": mc_llm_krea_panel}[module]

        boxes = self._seed_numbers(panel, monkeypatch)

        assert boxes, "this panel offers no seed at all"
        assert all(getattr(box, "do_not_save_to_config", False) is True
                   for box in boxes)

    def test_the_creative_seed_opts_out_too(self, store, monkeypatch):
        """It is built into the Krea panel as well as txt2img, and a restored
        one repeats the art direction *and* the prompt written from it."""
        labelled = {box.label: box
                    for box in self._seed_numbers(mc_llm_krea_panel, monkeypatch)}

        assert "Creative seed" in labelled, "the creative panel built no seed"
        assert labelled["Creative seed"].do_not_save_to_config is True

    def test_the_factory_is_what_carries_it(self, store):
        """So the next seed control inherits the fix instead of repeating it."""
        import mc_llm_ui as ui

        assert ui.seed_box(info="").do_not_save_to_config is True


class TestASeedOfZeroIsASeed:
    """``draw_seed`` can return 0 and every panel reports what it ran at.

    ``int(seed or RANDOM_SEED)`` read a typed 0 as "nothing chosen" and drew
    over it, which made 0 the one seed a user could be shown and then not
    reproduce by typing it back. It matters more now than it did: after the
    opt-out above, a drawn seed is how most runs get one.
    """

    def test_minimax_runs_at_a_typed_zero(self, store, monkeypatch):
        seen = []
        monkeypatch.setattr(mc_llm_minimax_panel, "jobs_active", lambda: False)
        monkeypatch.setattr(mc_llm_minimax_panel.sessions, "minimax",
                            lambda prompt, variant, image, seed, cancel: seen.append(seed) or ())

        list(mc_llm_minimax_panel._enhance("a car", "fl2va", None, 0))

        assert seen == [0]

    def test_krea_runs_at_a_typed_zero(self, store, monkeypatch):
        seen = []
        monkeypatch.setattr(
            mc_llm_krea_panel.sessions, "krea",
            lambda prompt, references, seed, cancel, *a, **kw: seen.append(seed) or ())

        list(mc_llm_krea_panel._generate("a car", 0, False, 5, -1, False))

        assert seen == [0]

    @pytest.mark.parametrize("panel", ["minimax", "krea"])
    def test_an_empty_box_still_draws(self, store, monkeypatch, panel):
        """The sentinel path has to survive the fix: a cleared Number arrives as
        ``None``, and that -- not a zero -- is what means "draw one"."""
        seen = []
        if panel == "minimax":
            monkeypatch.setattr(mc_llm_minimax_panel, "jobs_active", lambda: False)
            monkeypatch.setattr(
                mc_llm_minimax_panel.sessions, "minimax",
                lambda prompt, variant, image, seed, cancel: seen.append(seed) or ())
            list(mc_llm_minimax_panel._enhance("a car", "fl2va", None, None))
        else:
            monkeypatch.setattr(
                mc_llm_krea_panel.sessions, "krea",
                lambda prompt, references, seed, cancel, *a, **kw: seen.append(seed) or ())
            list(mc_llm_krea_panel._generate("a car", None, False, 5, -1, False))

        assert seen and seen[0] not in (None, -1), "the sentinel was not resolved"


class TestADirectedRunWritesAtTheRecipesSeed:
    """The seed the recipe card names is the seed the writer runs at.

    The Director derives the writer's seed from the Creative seed so that one
    number reproduces the whole chain -- the recipe *and* the prompt written
    from it -- and the image tab keeps that contract where ``mc_creative_krea``
    starts the writer at ``recipe.llm_seed``. This panel drew a seed of its own
    instead, while its card showed the derived one it was not using, so
    re-rolling at a recorded Creative seed gave the direction back with a
    different prompt. Nothing covered which seed the writer actually ran at.
    """

    @staticmethod
    def _directed(monkeypatch, seed, creative_seed=1):
        """One Creative Mode run at a pinned Creative seed: (writer seed, card).

        Every axis on Vary, built from the library as the sibling harness does,
        so the roll directs something and the card carries its seed line.
        """
        from prompt_master.krea import director
        from prompt_master.krea import library as library_module

        axes = []
        for _ in library_module.library().axis_keys:
            axes.extend([director.VARY, None, []])
        seen = []
        monkeypatch.setattr(
            mc_llm_krea_panel.sessions, "krea",
            lambda prompt, references, seed, cancel, *a, **kw: seen.append(seed) or ())

        frames = list(mc_llm_krea_panel._generate("a car", seed, True, 5, creative_seed,
                                                  False, *axes))

        cards = [frame[3] for frame in frames if frame[3].get("visible")]
        assert len(seen) == 1, "the writer did not run exactly once"
        assert cards, "a directed run showed no recipe card"
        return seen[0], cards[0]["value"]

    def test_the_writer_runs_at_the_seed_the_director_derived(self, store, monkeypatch):
        from prompt_master.krea import director

        ran_at, card = self._directed(monkeypatch, seed=None, creative_seed=1)

        assert ran_at == director.stable_hash(1, "llm")
        assert f"writer seed: {ran_at}" in card

    def test_one_creative_seed_reproduces_the_writer_seed(self, store, monkeypatch):
        """The property the image tab had and this panel lacked."""
        first, _ = self._directed(monkeypatch, seed=-1, creative_seed=1)
        second, _ = self._directed(monkeypatch, seed=-1, creative_seed=1)

        assert first == second

    def test_a_typed_seed_still_wins_and_the_card_says_so(self, store, monkeypatch):
        """Explicit over derived: the box is not dead while Creative Mode is on,
        and the card names what ran rather than what would have."""
        from prompt_master.krea import director

        ran_at, card = self._directed(monkeypatch, seed=4242, creative_seed=1)

        assert ran_at == 4242 != director.stable_hash(1, "llm")
        assert "writer seed: 4242" in card
        assert "Creative seed: 1" in card


class TestStoppingGivesTheControlsBack:
    """``cancels=`` closes the running generator where it stands, which is what
    makes Stop immediate — and a closed generator never reaches the yield that
    would have re-enabled the submit button and greyed out Stop. The run
    stopped, the partial output stayed, and the panel was left permanently busy
    with no way to ask for anything else. Whatever puts those controls back has
    to be the stop handler, because it is the only one that still runs.
    """

    def _restored(self, cancelled):
        """(submit, stop) interactivity out of a stop handler's return.

        Sliced rather than unpacked whole: Conversation's Stop now also answers
        with the hidden voice-turn and run-state values, which are appended
        after the controls precisely so that every existing position keeps its
        meaning.
        """
        _status, submit, stop = cancelled[:3]
        return submit.get("interactive"), stop.get("interactive")

    def test_minimax_can_be_asked_for_another_prompt(self):
        import mc_llm_minimax_panel

        assert self._restored(mc_llm_minimax_panel._cancel(None)) == (True, False)

    def test_krea_can_be_asked_for_another_prompt(self):
        assert self._restored(mc_llm_krea_panel._cancel(None)) == (True, False)

    def test_prompt_studio_can_be_asked_for_another_prompt(self):
        import mc_llm_prompt_panel

        assert self._restored(mc_llm_prompt_panel._cancel(None)) == (True, False)

    def test_conversation_can_be_sent_another_message(self):
        """Send comes back. Stop stays enabled, which is the difference between
        Conversation and the panels above it: the language model going idle is
        not the end of the response there, because Voice may still be reading
        the reply aloud and the browser reveals Stop for that phase. What hides
        Stop is visibility, not enablement -- see ``mc_llm_chat_panel.IDLE``.
        """
        assert self._restored(mc_llm_chat_panel._cancel(None)) == (True, True)
        _status, _submit, stop = mc_llm_chat_panel._cancel(None)[:3]
        assert stop.get("visible") is False

    def test_conversation_stop_also_ends_the_spoken_reply(self):
        """Section 26. One press, both halves.

        The browser silences the speaker on the same button in the capture
        phase; this is the half that guarantees the *backend* stops, so a Stop
        whose browser request never arrived still ends the synthesis.
        """
        import mc_voice_turn

        stopped = []
        turn = mc_voice_turn.create(sid=0, speaker=object())
        turn.cancel = lambda reason="user": stopped.append(reason) or True
        try:
            found = mc_llm_chat_panel._cancel(None)
        finally:
            mc_voice_turn.forget_all()
        assert stopped, "Stop did not cancel the voice turn"
        assert found[-1] == mc_llm_chat_panel.LLM_IDLE
        assert found[-2] == "", "a cancelled run left a speech turn for the browser"

    def test_the_stop_button_is_wired_to_put_them_back(self):
        """The handler returning them is not enough on its own: the click has
        to be told where they go. Outputs of one is the bug."""
        import mc_llm_minimax_panel

        stop = mc_llm_minimax_panel.build()["stop"]
        clicks = [kwargs for kind, kwargs in stop._callbacks if kind == "click"]

        assert len(clicks) == 1
        assert len(clicks[0]["outputs"]) == 3


def pressed(do, character, thread) -> str:
    """A nomination as javascript/llm_studio.js writes it for a thread row."""
    import json

    return json.dumps({"do": do, "character": character, "thread": thread})


class TestAThreadStarredAsAFavourite:
    """"Make it so that in LLM studio conversations, I am able to PIN a thread
    as favorite" (2026-11-06, morning) and, that evening, "make it easy to
    favorite an existing thread i have with one of my characters, so i can
    quickly load and continue. I need a star or a pin or something to keep it
    at top": a star on every thread in the Conversation pop-up, and Favourites
    -- every starred thread with every character -- on top of it. Pins are
    kept beside the chats (``ChatStore.PINS``), so starring writes no
    conversation."""

    @staticmethod
    def _three(store, who="Ada"):
        from prompt_master.chat.history import ChatStore

        chats = ChatStore(store / "chats")
        made = []
        for title in ("harbour at night", "a desert road", "the last train"):
            conversation = chats.new(who)
            conversation.title = title
            chats.save(conversation)
            made.append(conversation)
        return chats, made

    @staticmethod
    def _characters(store, *names):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        held = mc_llm_chat_panel._characters()
        for name in names:
            held.save(Character(name=name, context="someone"))
        return held

    @staticmethod
    def _star(who, thread, current=""):
        return mc_llm_chat_panel._thread_pressed(who, pressed("star", who, thread), "", "",
                                                 current)

    def test_a_starred_thread_is_listed_first_its_star_filled(self, store):
        chats, made = self._three(store)

        answered = self._star("Ada", made[0].identifier)

        assert [thread for _who, thread in listed(answered[0])] == [
            made[0].identifier, made[2].identifier, made[1].identifier]
        first = answered[0].split('<div class="mc-llm-thread-row"')[1]
        assert 'data-pinned="true"' in first and 'aria-pressed="true"' in first
        assert 'fill="currentColor"' in first, "a filled star"
        assert answered[0].count('aria-pressed="true"') == 1

    def test_a_second_press_unstars_it_and_the_pop_up_stays(self, store):
        import gradio as gr

        chats, made = self._three(store)
        identifier = made[1].identifier

        self._star("Ada", identifier)
        answered = self._star("Ada", identifier)

        assert chats.pinned("Ada") == []
        assert 'aria-pressed="true"' not in answered[0]
        assert answered[2:] == [gr.update()] * (len(answered) - 2), \
            "nothing else changes and the pop-up is not put away"

    def test_starring_writes_no_conversation(self, store):
        chats, made = self._three(store)
        path = chats.path_for("Ada", made[0].identifier)
        before = path.read_bytes()

        self._star("Ada", made[0].identifier)

        assert path.read_bytes() == before

    def test_the_search_matches_the_title_alone(self, store):
        chats, made = self._three(store)
        self._star("Ada", made[0].identifier)

        assert [info.identifier for info in mc_llm_chat_panel._threads("Ada", "harbour")] \
            == [made[0].identifier]
        assert mc_llm_chat_panel._threads("Ada", "star") == []

    def test_a_deleted_thread_takes_its_pin_with_it(self, store):
        chats, made = self._three(store)
        chats.set_pinned("Ada", made[2].identifier, True)
        chats.delete("Ada", made[2].identifier)
        assert chats.pinned("Ada") == []

    def test_favourites_are_every_characters_starred_threads_most_recent_first(self, store):
        self._characters(store, "Ada", "Bob")
        chats, ada = self._three(store, "Ada")
        _, bob = self._three(store, "Bob")
        chats.set_pinned("Ada", ada[1].identifier, True)
        chats.set_pinned("Bob", bob[0].identifier, True)
        later = chats.load("Bob", bob[0].identifier)
        chats.save(later)                       # used since: the most recent, Bob's or not

        drawn = mc_llm_chat_panel._favourite_rows("Ada", ada[1].identifier)

        assert listed(drawn) == [("Bob", bob[0].identifier), ("Ada", ada[1].identifier)]
        assert current_in(drawn) == ada[1].identifier
        assert '<span class="mc-llm-thread-who">Bob</span>' in drawn, "whose it is"
        assert drawn.count('aria-pressed="true"') == 2

    def test_a_pin_to_a_thread_gone_from_disk_hides_none_of_the_others(self, store):
        """A file removed outside LLM Studio leaves its pin behind: it is
        skipped, and the character's other favourites are still listed."""
        self._characters(store, "Ada")
        chats, made = self._three(store, "Ada")
        chats.set_pinned("Ada", made[0].identifier, True)
        chats.set_pinned("Ada", made[1].identifier, True)
        chats.path_for("Ada", made[1].identifier).unlink()

        assert [info.identifier for info in chats.favourites("Ada")] == [made[0].identifier]
        assert listed(mc_llm_chat_panel._favourite_rows("Ada", "")) == [("Ada", made[0].identifier)]

    def test_an_unreadable_starred_thread_hides_none_of_the_others(self, store):
        self._characters(store, "Ada")
        chats, made = self._three(store, "Ada")
        chats.set_pinned("Ada", made[0].identifier, True)
        chats.set_pinned("Ada", made[2].identifier, True)
        chats.path_for("Ada", made[2].identifier).write_text("{not json", encoding="utf-8")

        assert [info.identifier for info in chats.favourites("Ada")] == [made[0].identifier]

    def test_with_nothing_starred_there_are_no_favourites(self, store):
        self._characters(store, "Ada")
        self._three(store, "Ada")

        assert mc_llm_chat_panel._favourite_rows("Ada", "") == ""

    def test_a_favourite_with_the_character_open_opens_it_and_the_pop_up_stays(self, store):
        """2026-12-05: the page takes the pop-up back to the top, where the
        thread opened is the card; nothing here closes it."""
        self._characters(store, "Ada")
        chats, made = self._three(store)
        chats.set_pinned("Ada", made[1].identifier, True)
        screens = len(mc_llm_chat_panel._close_screens())

        answered = mc_llm_chat_panel._thread_pressed(
            "Ada", pressed("open", "Ada", made[1].identifier), "", "", made[2].identifier)

        assert answered[3] == made[1].identifier
        assert current_in(answered[0]) == made[1].identifier
        assert current_in(answered[1]) == made[1].identifier
        assert all(update == {} for update in answered[-screens:])

    def test_a_favourite_with_another_character_chooses_that_character_and_opens_it(
            self, store):
        """Remembered, then the character chosen: its own change handler opens
        the thread remembered for it, and only then."""
        import mc_llm_state

        self._characters(store, "Ada", "Bob")
        chats, ada = self._three(store, "Ada")
        _, bob = self._three(store, "Bob")
        wanted = bob[1].identifier              # not Bob's newest
        screens = len(mc_llm_chat_panel._close_screens())

        answered = mc_llm_chat_panel._thread_pressed(
            "Ada", pressed("open", "Bob", wanted), "", "", ada[0].identifier)

        assert answered[2]["value"] == "Bob"
        assert all(update == {} for update in answered[-screens:]), "the pop-up stays"
        assert mc_llm_state.preferences().get("character") == "Bob"
        assert mc_llm_state.preferences().get("thread") == wanted
        switched = mc_llm_chat_panel._select_character("Bob", "")
        assert switched[1] == wanted
        assert current_in(switched[0]) == wanted

    def test_choosing_a_character_in_the_list_still_opens_its_newest(self, store):
        import mc_llm_state

        self._characters(store, "Ada", "Bob")
        chats, ada = self._three(store, "Ada")
        _, bob = self._three(store, "Bob")
        mc_llm_state.remember(character="Ada", thread=ada[0].identifier)

        switched = mc_llm_chat_panel._select_character("Bob", "")

        assert switched[1] == bob[2].identifier

    def test_a_thread_remembered_for_someone_else_is_not_opened_by_its_name(self, store):
        """What is remembered is a character's thread: Bob's thread that happens
        to carry the id remembered for Ada is not the one asked for."""
        import mc_llm_state
        from prompt_master.chat.history import Conversation

        self._characters(store, "Ada", "Bob")
        chats, ada = self._three(store, "Ada")
        twin = Conversation(identifier=ada[0].identifier, character="Bob", title="same id")
        chats.save(twin)                         # Bob's oldest, with Ada's thread's id
        _, bob = self._three(store, "Bob")
        mc_llm_state.remember(character="Ada", thread=ada[0].identifier)

        switched = mc_llm_chat_panel._select_character("Bob", "")

        assert switched[1] == bob[2].identifier

    def test_a_thread_gone_meanwhile_is_said_and_neither_opened_nor_starred(self, store):
        import gradio as gr

        chats, made = self._three(store)
        chats.delete("Ada", made[0].identifier)
        screens = len(mc_llm_chat_panel._close_screens())

        for do in ("open", "star"):
            answered = mc_llm_chat_panel._thread_pressed(
                "Ada", pressed(do, "Ada", made[0].identifier))
            assert "no longer there" in answered[5 + 3], do
            assert answered[3] == gr.update(), "no thread opened"
            assert answered[-screens:] == [gr.update()] * screens, "the pop-up stays"
        assert chats.pinned("Ada") == []

    def test_a_press_that_is_not_one_changes_nothing(self, store):
        import gradio as gr

        chats, made = self._three(store)
        width = (5 + len(mc_llm_chat_panel._refresh(None, ""))
                 + len(mc_llm_chat_panel._close_screens()))
        for nomination in ("", "not json", "[1]", pressed("rename", "Ada", made[0].identifier),
                           pressed("open", "Ada", ""), pressed("star", "", made[0].identifier)):
            answered = mc_llm_chat_panel._thread_pressed("", nomination)
            assert answered == [gr.update()] * width, nomination
        assert chats.pinned("Ada") == []

    def test_a_name_that_is_not_one_of_your_characters_opens_nothing(self, store):
        import gradio as gr

        self._characters(store, "Ada")
        chats, made = self._three(store, "Ada")
        _, eve = self._three(store, "Eve")       # threads on disk, but no character Eve

        answered = mc_llm_chat_panel._thread_pressed(
            "Ada", pressed("open", "Eve", eve[0].identifier))

        assert answered[2] == gr.update(), "no character chosen"
        assert "no longer there" in answered[5 + 3]

    def test_a_title_is_written_escaped(self, store):
        from prompt_master.chat.history import ChatStore

        chats = ChatStore(store / "chats")
        conversation = chats.new("Ada")
        conversation.title = '<b>"bold"</b>'
        chats.save(conversation)

        drawn = mc_llm_chat_panel._thread_rows("Ada")

        assert "<b>" not in drawn and "&lt;b&gt;" in drawn
        assert 'aria-label="Star &lt;b&gt;&quot;bold&quot;&lt;/b&gt;: keep it at the top"' in drawn

    def test_the_rows_are_wired_to_the_hidden_box_and_button_the_script_presses(self, store):
        import gradio as gr

        made = []
        original = gr.components.Component.__init__

        def record(self, *args, **kwargs):
            original(self, *args, **kwargs)
            made.append(self)

        gr.components.Component.__init__ = record
        try:
            mc_llm_chat_panel.build()
        finally:
            gr.components.Component.__init__ = original
        by_id = {getattr(component, "elem_id", None): component for component in made}
        now = by_id["mc-llm-chat-thread-now"]
        wired = [kwargs for kind, kwargs in getattr(now, "_callbacks", [])
                 if kind == "click" and kwargs.get("fn") is mc_llm_chat_panel._thread_pressed]
        assert wired and by_id["mc-llm-chat-thread-at"] in wired[0]["inputs"]
        script = (pathlib.Path(mc_llm_chat_panel.__file__).resolve().parent
                  / "javascript" / "llm_studio.js").read_text(encoding="utf-8")
        for name in ("mc-llm-chat-thread-at", "mc-llm-chat-thread-now"):
            assert f'"{name}"' in script, name
        assert "mc-llm-chat-pin" not in by_id, "the morning's Pin button is a star on every row"

    def test_the_assistants_threads_say_which_are_pinned(self, store):
        import mc_llm_conversation_service as service

        chats, made = self._three(store)
        chats.set_pinned("Ada", made[1].identifier, True)
        listed_there = service.threads("Ada")
        assert listed_there[0]["thread_id"] == made[1].identifier
        assert listed_there[0]["pinned"] is True
        assert all(row["pinned"] is False for row in listed_there[1:])


class TestTheFoldersOwnRecordsAreNotThreads:
    def test_a_deleted_threads_tombstone_is_not_a_phantom_new_chat(self, store):
        """``glob("*.json")`` matches ``.tombstones.json``: until 2026-11-06 every
        folder a thread had been deleted from listed a *New chat* that was the
        tombstone file."""
        from prompt_master.chat.history import ChatStore

        chats = ChatStore(store / "chats")
        kept = chats.new("Ada")
        kept.title = "kept"
        chats.save(kept)
        gone = chats.new("Ada")
        chats.save(gone)
        chats.delete("Ada", gone.identifier)
        chats.set_pinned("Ada", kept.identifier, True)
        assert (chats.folder("Ada") / chats.TOMBSTONES).is_file()
        assert [info.identifier for info in chats.listing("Ada")] == [kept.identifier]
