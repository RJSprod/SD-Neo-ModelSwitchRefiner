"""Enter in LLM Studio's Conversation, the server's half.

Enter sends from the send box, saves from the edit row's box and sets Start
reply with: Gradio 4.40 submits a box declared one line tall on Enter, and each
of the three is bound to ``submit`` beside its button. Enter was a new line in
all three for one day (2026-12-07, "i never want to send by pressing enter on
this page"), and the server bound no ``submit`` then; it sends again at the
user's word the same day: "Actually, let's restore pressing enter to send. I
want to undo that change". The page's half -- nothing of its own between Gradio
and the key, Ctrl/Cmd+Enter the button -- is
``tests/test_llm_studio_enter_js.py``.
"""

from __future__ import annotations

import pytest

import mc_llm_paths
from test_llm_panels import _built, _by_id


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    yield tmp_path


def callbacks(component) -> list:
    return list(getattr(component, "_callbacks", []))


def kinds(component) -> set:
    return {kind for kind, _kwargs in callbacks(component)}


def wiring(component, kind: str) -> tuple:
    """What a press does: its handler and the names of what it reads and draws."""
    found = [kwargs for name, kwargs in callbacks(component) if name == kind]
    assert len(found) == 1, f"one {kind} handler, found {len(found)}"
    kwargs = found[0]
    ids = lambda items: [getattr(item, "elem_id", None) for item in (items or [])]
    return kwargs.get("fn"), ids(kwargs.get("inputs")), ids(kwargs.get("outputs"))


class TestEnterIsTheButton:
    def test_enter_in_the_send_box_sends_as_send_does(self, monkeypatch):
        built = _built(monkeypatch)

        assert wiring(_by_id(built, "message"), "submit") \
            == wiring(_by_id(built, "send"), "click")

    def test_enter_in_the_edit_row_s_box_saves_as_save_does(self, monkeypatch):
        """The editor since 2026-12-07 ("edits take place in the normal prompt
        input field"), with the send box's keys."""
        built = _built(monkeypatch)

        assert wiring(_by_id(built, "editor"), "submit") \
            == wiring(_by_id(built, "edit-save"), "click")

    def test_enter_in_start_reply_with_sets_as_set_does(self, monkeypatch):
        built = _built(monkeypatch)

        assert wiring(_by_id(built, "start-text"), "submit") \
            == wiring(_by_id(built, "start-set"), "click")


class TestTheyAreOneLineTall:
    """Gradio submits on Enter only from a box declared one line tall; a
    taller one breaks the line on Enter and submits on Shift+Enter."""

    @pytest.mark.parametrize("name", ["message", "editor", "start-text"])
    def test_declared_one_line_tall(self, monkeypatch, name):
        built = _built(monkeypatch)

        assert getattr(_by_id(built, name), "lines", None) == 1

    def test_the_edit_row_s_box_grows_as_the_send_box_does(self, monkeypatch):
        built = _built(monkeypatch)

        assert getattr(_by_id(built, "editor"), "max_lines", None) \
            == getattr(_by_id(built, "message"), "max_lines", None)


class TestWhatKeepsItsEnter:
    def test_a_thread_s_title_and_an_emotion_s_line_still_take_enter(self, monkeypatch):
        """One line each, an ``<input>``: Enter saves the title and adds the
        line, and neither sends a message."""
        built = _built(monkeypatch)

        assert "submit" in kinds(_by_id(built, "rename"))
        assert "submit" in kinds(_by_id(built, "emotion-new"))
