"""LLM Studio follows the thread the Forge Assistant writes to, with nothing held open.

2026-12-08: "I submitted a prompt and nothing happened. I go over to LLM studio
conversation view and the message is not there ... I expect to see content
reflected in both LLM studio, flyout, and the super focus mode to be in sync. I
don't want live connection though." The panel and the studio draw from the
page's store; LLM Studio's tab is Gradio, given its thread when Forge built the
page, and nothing told it what the others wrote. Here, the server's half
(docs/07 section 65): the tab's refresh bridge draws the thread as it is now,
says what the thread has to say (a reply being written elsewhere, one that
failed, a message with no reply), leaves an edit in progress and a reply the
tab itself is drawing alone, redraws the Threads list with the transcript, and
on the tab's first showing in a page moves it onto the thread the Forge
Assistant is on; Cancel draws the thread an edit held back. The page's half --
who presses it and when -- is ``tests/test_llm_studio_follow_js.py``.

``mc_llm_sessions.conversation`` is replaced with a list of events, as in
``tests/test_conversation_ops.py``, whose fixtures these are.
"""

from __future__ import annotations

import pathlib
import threading

import pytest

import mc_llm_chat_panel as panel
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as guarded
import mc_llm_sessions as sessions
from test_conversation_ops import chats, replies, run, store, thread  # noqa: F401
from test_conversation_service import envelope
from test_llm_panels import _built, _by_id

VIEW = (("transcript", "positions", "selected", "status", "header")
        + panel.SELECTION_ORDER + ("revision",))
UNCHANGED = {}
PANEL_PAGE = "page-of-the-forge-assistant"
REASON = "the server it needed would not start"


def named(answer) -> dict:
    """One ``view`` answer, by name."""
    assert len(answer) == len(VIEW)
    return dict(zip(VIEW, answer))


def key_of(conversation):
    return guarded.Key(character=conversation.character, thread_id=conversation.identifier)


def drawn_as(conversation):
    """What the tab holds for a thread it drew: the thread read back, and its revision."""
    found = panel._load(conversation.character, conversation.identifier)
    return found, panel._token(found)


def from_the_panel(action, conversation, *, payload=None, operation_id="op-panel"):
    """A command the Forge Assistant sent -- the panel's or the studio's -- run to its end."""
    outcome = service.submit(envelope(action, conversation, payload=payload,
                                      operation_id=operation_id, page_id=PANEL_PAGE))
    assert outcome.get("ok"), outcome
    assert ops.drain(timeout=10), "a reply did not finish on its own thread"
    return outcome


def failing(monkeypatch, text=REASON):
    monkeypatch.setattr(sessions, "conversation",
                        lambda request, cancel: iter([sessions.Event(sessions.FAILED, text)]))


@pytest.fixture
def holding(monkeypatch):
    """A reply held running until the test lets it go."""
    started, release = threading.Event(), threading.Event()

    def slow(request, cancel):
        started.set()
        release.wait(5)
        yield sessions.Event(sessions.CHUNK, "eventually")
        yield sessions.Event(sessions.DONE, "eventually")

    monkeypatch.setattr(sessions, "conversation", slow)

    def begin(conversation, *, page_id=PANEL_PAGE, text="one"):
        extra = {"page_id": page_id} if page_id else {}
        outcome = service.submit(envelope("send", conversation, payload={"text": text},
                                          operation_id="op-held", **extra))
        assert outcome.get("ok"), outcome
        assert started.wait(5)
        return outcome

    yield begin
    release.set()
    ops.drain(timeout=10)


def texts(conversation) -> list:
    return [message.text for message in conversation.messages]


# --------------------------------------------------------------------------- #


class TestTheThreadSaysWhereItIs:
    """The status line a refresh says, in the Forge Assistant's words."""

    def test_a_thread_with_nothing_to_say_is_ready(self, thread):
        found, _ = drawn_as(thread)

        assert panel._thread_said(key_of(thread), found) == (panel.READY, "info")

    def test_your_message_with_no_reply_says_so(self, chats, thread):
        from prompt_master.chat.history import USER

        thread.append(USER, "and one more")
        chats.save(thread)
        found, _ = drawn_as(thread)

        assert panel._thread_said(key_of(thread), found) == (panel.NO_REPLY, "info")

    def test_a_reply_the_forge_assistant_is_writing_says_where(self, thread, holding):
        holding(thread)
        found, _ = drawn_as(thread)

        assert panel._thread_said(key_of(thread), found) == (panel.ELSEWHERE_REPLY, "info")

    def test_a_reply_this_tab_is_writing_says_its_own_words(self, thread, holding):
        holding(thread, page_id="")
        found, _ = drawn_as(thread)
        running = ops.for_conversation(key_of(thread))

        said = panel._thread_said(key_of(thread), found)

        assert said[0] != panel.ELSEWHERE_REPLY
        assert said == (running.status_text or ops.PHASE_TEXT[running.phase], "info")

    def test_a_reply_that_failed_says_why_in_amber(self, thread, monkeypatch):
        failing(monkeypatch)
        from_the_panel("send", thread, payload={"text": "a question"})
        found, _ = drawn_as(thread)

        note, kind = panel._thread_said(key_of(thread), found)

        assert kind == "warn"
        assert note == "The reply failed: The server it needed would not start."


class TestARefreshDrawsTheThreadAsItIsNow:
    def test_a_message_and_its_reply_sent_from_the_panel_are_drawn(self, thread, monkeypatch):
        _, seen = drawn_as(thread)
        replies(monkeypatch, pieces=("From", " the studio"))
        from_the_panel("send", thread, payload={"text": "asked in the studio"})

        drawn = named(panel._refresh_from_event("Ada", thread.identifier, thread.identifier,
                                                False, seen))

        now, revision = drawn_as(thread)
        assert texts(now)[-2:] == ["asked in the studio", "From the studio"]
        assert "asked in the studio" in str(drawn["transcript"])
        assert "From the studio" in str(drawn["transcript"])
        assert drawn["positions"] == panel._view(now)[1]
        assert drawn["revision"] == revision, "the next command claims the thread it shows"
        assert drawn["header"] == panel._heading(None, now)
        assert "Ready." in drawn["status"]

    def test_it_puts_nothing_away_and_opens_nothing(self, thread, monkeypatch):
        """The editor, the selection and the composer are this tab's: a press
        from elsewhere answers none of them."""
        _, seen = drawn_as(thread)
        replies(monkeypatch)
        from_the_panel("send", thread, payload={"text": "elsewhere"})

        drawn = named(panel._refresh_from_event("Ada", thread.identifier, "", False, seen))

        for name in ("selected",) + panel.SELECTION_ORDER:
            assert drawn[name] == UNCHANGED, name

    def test_a_thread_that_has_not_moved_is_left_as_it_is(self, thread):
        _, seen = drawn_as(thread)

        drawn = panel._refresh_from_event("Ada", thread.identifier, "", False, seen)

        assert drawn == [UNCHANGED] * len(VIEW), \
            "nothing to draw, and the status line keeps what this tab last said there"

    def test_a_failure_that_changed_no_file_is_still_said(self, thread, monkeypatch):
        """A reply that failed leaves the thread where the message put it: the
        tab drew that much, and only the status line has news."""
        failing(monkeypatch)
        from_the_panel("send", thread, payload={"text": "a question"})
        _, seen = drawn_as(thread)

        drawn = named(panel._refresh_from_event("Ada", thread.identifier, "", False, seen))

        assert drawn["transcript"] == UNCHANGED and drawn["revision"] == UNCHANGED
        assert "The reply failed: The server it needed would not start." in drawn["status"]
        assert "notice-warn" in drawn["status"]

    def test_your_message_is_drawn_while_the_forge_assistant_writes_its_reply(self, thread,
                                                                             holding):
        _, seen = drawn_as(thread)
        holding(thread, text="asked in the studio")

        drawn = named(panel._refresh_from_event("Ada", thread.identifier, "", False, seen))

        assert "asked in the studio" in str(drawn["transcript"])
        assert panel.ELSEWHERE_REPLY in drawn["status"]

    def test_a_reply_this_tab_is_writing_is_left_to_its_own_follower(self, thread, holding):
        """Its follower draws it a piece at a time; the file holds none of it
        until it ends, so a drawing from the file would take it off the
        screen."""
        _, seen = drawn_as(thread)
        holding(thread, page_id="")

        drawn = panel._refresh_from_event("Ada", thread.identifier, "", False, seen)

        assert drawn == [UNCHANGED] * len(VIEW)

    def test_a_press_about_another_thread_changes_nothing(self, thread, monkeypatch):
        _, seen = drawn_as(thread)
        replies(monkeypatch)
        from_the_panel("send", thread, payload={"text": "elsewhere"})

        drawn = panel._refresh_from_event("Ada", thread.identifier, "some-other-thread", False,
                                          seen)

        assert drawn == [UNCHANGED] * len(VIEW)

    @pytest.mark.parametrize("who, identifier", [("", "t"), ("Ada", ""), (None, None)])
    def test_no_thread_on_the_tab_changes_nothing(self, who, identifier):
        """Never a blank transcript: a press cannot know what the tab meant to show."""
        drawn = panel._refresh_from_event(who, identifier, "", False, None)

        assert drawn == [UNCHANGED] * len(VIEW)

    def test_a_thread_that_cannot_be_read_changes_nothing(self, thread):
        drawn = panel._refresh_from_event("Ada", "no-such-thread", "", False, None)

        assert drawn == [UNCHANGED] * len(VIEW)

    def test_it_never_writes_the_thread(self, chats, thread, monkeypatch):
        replies(monkeypatch)
        from_the_panel("send", thread, payload={"text": "elsewhere"})
        path = pathlib.Path(chats.path_for("Ada", thread.identifier))
        before = (path.read_bytes(), path.stat().st_mtime_ns)

        panel._refresh_from_event("Ada", thread.identifier, "", False, None)
        panel._follow_from_event("Ada", thread.identifier, "", False, None, "", "")

        assert (path.read_bytes(), path.stat().st_mtime_ns) == before


class TestAnEditInProgressIsLeftAlone:
    def test_the_editor_and_its_revision_are_kept_and_the_status_says_why(self, thread,
                                                                         monkeypatch):
        opened = named(panel._open_editor("Ada", thread.identifier, 1))
        assert opened["editing"] is True
        replies(monkeypatch)
        from_the_panel("send", thread, payload={"text": "elsewhere"})

        drawn = named(panel._refresh_from_event("Ada", thread.identifier, "", True,
                                                opened["revision"]))

        assert panel.CHANGED_WHILE_EDITING in drawn["status"]
        assert "notice-warn" in drawn["status"]
        others = {name: value for name, value in drawn.items() if name != "status"}
        assert all(value == UNCHANGED for value in others.values()), others

    def test_an_edit_with_nothing_changed_hears_nothing(self, thread):
        opened = named(panel._open_editor("Ada", thread.identifier, 1))

        drawn = panel._refresh_from_event("Ada", thread.identifier, "", True,
                                          opened["revision"])

        assert drawn == [UNCHANGED] * len(VIEW)

    def test_a_message_selected_with_the_editor_shut_is_not_an_edit(self, chats, thread,
                                                                    monkeypatch):
        """Paging a reply's versions keeps it selected with the editor shut:
        ``selected`` says a message, and only ``editing`` says the editor."""
        thread.messages[1].add_version("another reply")
        chats.save(thread)
        paged = named(panel._page_version(-1)("Ada", thread.identifier, 1,
                                              drawn_as(thread)[1]))
        assert paged["selected"] == 1 and paged["editing"] is False
        replies(monkeypatch)
        from_the_panel("send", chats.load("Ada", thread.identifier),
                       payload={"text": "elsewhere"})

        drawn = named(panel._refresh_from_event("Ada", thread.identifier, "",
                                                paged["editing"], paged["revision"]))

        assert "elsewhere" in str(drawn["transcript"])

    def test_every_answer_says_whether_the_editor_is_open(self, thread):
        found, _ = drawn_as(thread)

        assert panel._selection_updates(None, panel.NO_SELECTION)[-1] is False
        assert panel._selection_updates(found, 1)[-1] is False
        assert panel._selection_updates(found, 1, True)[-1] is True
        assert named(panel._refresh(found, "x"))["editing"] is False
        saved = named(panel._commit_edit("Ada", thread.identifier, 1, "changed", None))
        assert saved["editing"] is False


class TestCancelDrawsTheThreadAsItIsNow:
    def test_cancel_draws_what_changed_while_the_edit_was_open(self, thread, monkeypatch):
        panel._open_editor("Ada", thread.identifier, 1)
        replies(monkeypatch, pieces=("Written", " meanwhile"))
        from_the_panel("send", thread, payload={"text": "elsewhere"})

        drawn = named(panel._cancel_edit("Ada", thread.identifier))

        now, revision = drawn_as(thread)
        assert "Written meanwhile" in str(drawn["transcript"])
        assert drawn["revision"] == revision
        assert drawn["selected"] == panel.NO_SELECTION
        assert drawn["edit"].get("visible") is False
        assert drawn["composer"].get("visible") is True
        assert drawn["edit_image"].get("value", "kept") is None
        assert drawn["editing"] is False
        assert drawn["edit_box"] == UNCHANGED, "the editor's words are not written over"

    def test_cancel_says_what_the_thread_has_to_say(self, thread, monkeypatch):
        failing(monkeypatch)
        from_the_panel("send", thread, payload={"text": "a question"})

        drawn = named(panel._cancel_edit("Ada", thread.identifier))

        assert "The reply failed: The server it needed would not start." in drawn["status"]

    def test_cancel_with_no_thread_still_puts_the_editor_away(self):
        drawn = named(panel._cancel_edit("", ""))

        assert drawn["transcript"] == UNCHANGED and drawn["revision"] == UNCHANGED
        assert drawn["selected"] == panel.NO_SELECTION
        assert drawn["edit"].get("visible") is False
        assert drawn["composer"].get("visible") is True
        assert drawn["editing"] is False


class TestTheFirstShowingFollowsTheForgeAssistant:
    """A reload gives the tab the thread Forge built it with; the panel starts
    on the thread last chosen. The first showing of the tab moves it there."""

    @pytest.fixture
    def second(self, chats):
        from prompt_master.chat.history import ASSISTANT, USER

        found = chats.new("Ada")
        found.append(USER, "the question asked in the panel")
        found.append(ASSISTANT, "the answer the panel drew")
        chats.save(found)
        return found

    def follow(self, tab, wanted, *, edit_open=False, revision=None):
        answer = panel._follow_from_event("Ada", tab.identifier, "", edit_open, revision,
                                          wanted, "")
        return answer[0], answer[1], named(answer[2:])

    def test_the_tab_opens_the_thread_the_panel_is_on(self, thread, second):
        import mc_llm_state

        _, seen = drawn_as(thread)

        listed, opened, drawn = self.follow(thread, second.identifier, revision=seen)

        assert opened == second.identifier
        assert second.identifier in listed
        assert "the answer the panel drew" in str(drawn["transcript"])
        assert drawn["revision"] == drawn_as(second)[1]
        assert mc_llm_state.preferences()["thread"] == second.identifier, \
            "remembered, as the open bridge remembers it"

    def test_nothing_to_follow_is_the_refresh_alone(self, thread, monkeypatch):
        _, seen = drawn_as(thread)
        replies(monkeypatch)
        from_the_panel("send", thread, payload={"text": "elsewhere"})

        listed, opened, drawn = self.follow(thread, "", revision=seen)

        assert opened == UNCHANGED
        assert "elsewhere" in str(drawn["transcript"])
        assert thread.identifier in listed, \
            "the Threads list is drawn with the transcript: the thread moved up it"

    def test_the_list_is_left_when_the_transcript_is(self, thread):
        _, seen = drawn_as(thread)

        listed, opened, drawn = self.follow(thread, "", revision=seen)

        assert (listed, opened) == (UNCHANGED, UNCHANGED)
        assert all(value == UNCHANGED for value in drawn.values())

    def test_the_thread_the_tab_is_on_is_the_refresh_alone(self, thread):
        _, seen = drawn_as(thread)

        listed, opened, _ = self.follow(thread, thread.identifier, revision=seen)

        assert opened == UNCHANGED

    def test_not_over_an_edit(self, thread, second):
        opened_editor = named(panel._open_editor("Ada", thread.identifier, 1))

        listed, opened, drawn = self.follow(thread, second.identifier, edit_open=True,
                                            revision=opened_editor["revision"])

        assert opened == UNCHANGED
        assert drawn["transcript"] == UNCHANGED and drawn["editing"] == UNCHANGED

    def test_not_while_this_tab_draws_its_own_reply(self, thread, second, holding):
        holding(thread, page_id="")

        listed, opened, drawn = self.follow(thread, second.identifier)

        assert opened == UNCHANGED
        assert drawn["transcript"] == UNCHANGED

    def test_not_onto_a_thread_this_character_does_not_have(self, thread):
        _, seen = drawn_as(thread)

        listed, opened, _ = self.follow(thread, "a-thread-of-somebody-else", revision=seen)

        assert opened == UNCHANGED


class TestTheBridgeIsWired:
    def binding(self, component, kind):
        found = [kwargs for name, kwargs in component._callbacks if name == kind]
        assert len(found) == 1
        return found[0]

    def test_the_press_reads_the_state_every_answer_writes(self, monkeypatch):
        """Whether the editor is open is read off the same State every ``view``
        answer writes beside the edit row's visibility -- Edit's included."""
        built = _built(monkeypatch)
        pressed = self.binding(_by_id(built, "refresh-now"), "click")
        edit = self.binding(_by_id(built, "edit-now"), "click")
        at = len(("transcript", "positions", "selected", "status", "header")) \
            + panel.SELECTION_ORDER.index("editing")

        assert pressed["inputs"][3] is edit["outputs"][at]
        assert pressed["outputs"][2:] == edit["outputs"], "the whole view, after the list"
        assert pressed["inputs"][4] is edit["outputs"][-1], "the revision this tab drew"
        assert pressed["inputs"][2] is _by_id(built, "refresh-at")
        assert pressed["inputs"][5] is _by_id(built, "follow-at")

    def test_a_second_press_is_sent_once_the_first_has_answered(self, monkeypatch):
        """A message accepted and its reply ended are two presses close
        together, and the second is the one that draws the reply: Gradio 4.40's
        default drops an event fired while the last is on its way."""
        built = _built(monkeypatch)
        pressed = self.binding(_by_id(built, "refresh-now"), "click")

        assert pressed.get("trigger_mode") == panel.CHOSEN_TRIGGER == "always_last"

    def test_cancel_answers_the_whole_view(self, monkeypatch):
        built = _built(monkeypatch)
        cancel = self.binding(_by_id(built, "edit-cancel"), "click")
        edit = self.binding(_by_id(built, "edit-now"), "click")

        assert cancel["outputs"] == edit["outputs"]
        assert cancel["fn"] is panel._cancel_edit

    def test_the_bridge_is_where_the_page_presses_it(self, monkeypatch):
        built = _built(monkeypatch)
        script = (pathlib.Path(panel.__file__).parent / "javascript"
                  / "forge_assistant.js").read_text(encoding="utf-8")

        for name in ("refresh-at", "follow-at", "refresh-now"):
            assert _by_id(built, name).elem_id in script, name
