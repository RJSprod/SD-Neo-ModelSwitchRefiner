"""Enter is a new line in LLM Studio's Conversation (2026-12-07), the server's half.

"for the input fields for the conversation view in llm studio, please make it
so enter is new line. i never want to send by pressing enter on this page."

Gradio 4.40 submits a box declared one line tall on Enter. The page keeps
Enter in the boxes words are written in from Gradio
(``javascript/llm_studio.js``, ``tests/test_llm_studio_enter_js.py``), and the
server listens for no ``submit`` from them either: nothing on either side sends
a message, or sets the start of a reply, from a key. The one way a message
goes is Send, which Ctrl/Cmd+Enter presses.
"""

from __future__ import annotations

import pytest

import mc_llm_paths
from test_llm_panels import _built, _by_id


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    yield tmp_path


def kinds(component) -> set:
    return {kind for kind, _kwargs in getattr(component, "_callbacks", [])}


class TestNothingSendsOnEnter:
    def test_the_send_box_listens_for_no_submit(self, monkeypatch):
        built = _built(monkeypatch)

        assert "submit" not in kinds(_by_id(built, "message"))
        assert "click" in kinds(_by_id(built, "send")), "Send is still the way a message goes"

    def test_start_reply_with_is_set_by_set_alone(self, monkeypatch):
        built = _built(monkeypatch)

        assert "submit" not in kinds(_by_id(built, "start-text"))
        assert "click" in kinds(_by_id(built, "start-set"))

    def test_no_box_words_are_written_in_has_a_submit(self, monkeypatch):
        """The page's list of them is the server's: a box the page breaks the
        line in that the server still submitted from would be a key that does
        both, on a page whose script came late."""
        import re
        from pathlib import Path

        import mc_llm_chat_panel as chat

        script = (Path(chat.__file__).resolve().parent / "javascript"
                  / "llm_studio.js").read_text(encoding="utf-8")
        listed = re.search(r"const NEW_LINE_BOXES = \[([^\]]*)\]", script)
        assert listed, "the page's list of the boxes words are written in"
        names = re.findall(r'"mc-llm-chat-([a-z0-9-]+)"', listed.group(1))
        assert sorted(names) == ["editor", "message", "start-text"]
        built = _built(monkeypatch)
        assert [name for name in names if "submit" in kinds(_by_id(built, name))] == []


class TestWhatKeepsItsEnter:
    def test_a_thread_s_title_and_an_emotion_s_line_still_take_enter(self, monkeypatch):
        """One line each, an ``<input>``: Enter saves the title and adds the
        line, and neither sends a message."""
        built = _built(monkeypatch)

        assert "submit" in kinds(_by_id(built, "rename"))
        assert "submit" in kinds(_by_id(built, "emotion-new"))
