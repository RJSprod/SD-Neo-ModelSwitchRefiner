"""Editing a message in the send box's place, the server's half.

"now that we have a pretty good edit view thanks to text resize, lets remove
that edit pop up. I noticed that the editable text shows up in the input field
anyways, so lets make it so, edits take place in the normal prompt input
field, and when done editing, whatever was in there before gets returned."
(2026-12-07)

LLM Studio's Edit puts its row in the send box's place, and that row is the
editor: the composer is put out of sight while the row shows and given back
when Save or Cancel puts the row away (``tests/test_llm_panels.py`` holds the
two visibilities), and no step of an edit writes the send box or its picture --
so whatever was in them is there again after it. The page's half (no dialog;
the keyboard in the row's box, and back in the send box after an edit ended
from its keys) is ``tests/test_llm_studio_js.py``; the keys themselves are
``tests/test_llm_studio_enter.py`` and ``tests/test_llm_studio_enter_js.py``.
"""

from __future__ import annotations

import pytest

import mc_llm_paths
from test_llm_panels import _built, _by_id


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    yield tmp_path


def binding(component, kind: str) -> dict:
    found = [kwargs for name, kwargs in getattr(component, "_callbacks", []) if name == kind]
    assert len(found) == 1, f"one {kind} on {component.elem_id}, found {len(found)}"
    return found[0]


STEPS = [("edit-now", "click"), ("edit-save", "click"), ("editor", "submit"),
         ("edit-cancel", "click")]


class TestWhatWasInTheSendBoxIsThereAfter:
    @pytest.mark.parametrize("name, kind", STEPS)
    def test_no_step_of_an_edit_writes_the_send_box_or_its_picture(self, monkeypatch, name,
                                                                   kind):
        """Opening it, Save, Enter in its box, Cancel: none of them is handed
        the send box or its chip to answer, so neither can be emptied or
        written over by an edit."""
        built = _built(monkeypatch)
        message, chip = _by_id(built, "message"), _by_id(built, "image")

        written = binding(_by_id(built, name), kind).get("outputs") or []

        assert all(component is not message and component is not chip
                   for component in written)

    @pytest.mark.parametrize("name, kind", STEPS)
    def test_every_step_decides_where_the_composer_is(self, monkeypatch, name, kind):
        """Put out of sight while the row shows, given back when it goes: each
        step answers for the composer's column, so none can leave the row and
        the send box both showing, or neither."""
        built = _built(monkeypatch)
        composer, row = _by_id(built, "composer"), _by_id(built, "edit")

        written = binding(_by_id(built, name), kind).get("outputs") or []

        assert any(component is composer for component in written)
        assert any(component is row for component in written)

    def test_cancel_gives_the_composer_back_and_empties_only_the_row_s_chip(self,
                                                                           monkeypatch):
        """Since 2026-12-08 Cancel also draws the thread as it is now -- an edit
        keeps the revision it began on while the Forge Assistant writes to the
        thread (``tests/test_llm_studio_follow.py``) -- so it answers the whole
        view; with no thread to draw, what it writes is still the composer, the
        row and the row's chip, and never the row's words."""
        built = _built(monkeypatch)
        cancel = binding(_by_id(built, "edit-cancel"), "click")
        names = [component.elem_id for component in cancel["outputs"]]

        answered = cancel["fn"]("", "")
        drawn = {name: value for name, value in zip(names, answered) if name}

        assert drawn["mc-llm-chat-composer"].get("visible") is True
        assert drawn["mc-llm-chat-edit"].get("visible") is False
        assert drawn["mc-llm-chat-edit-image"].get("value", "kept") is None
        assert drawn["mc-llm-chat-editor"] == {}
        assert sorted(name for name, value in drawn.items() if value != {}) == [
            "mc-llm-chat-composer", "mc-llm-chat-edit", "mc-llm-chat-edit-image"]
