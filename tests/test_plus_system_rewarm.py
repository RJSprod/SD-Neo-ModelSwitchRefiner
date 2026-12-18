"""A Conversation+ thread read again in the background when its system prompt changes.

Every Conversation+ thread's system prompt ends with the list of the user's macros and,
with BBox on, the layout's rule (``mc_plus.plus_note``). A change of either left the
next message to read the whole conversation again before its first word: on the user's
machine 28.8 s for 25,676 tokens after a macro was saved and two deleted, and 41.2 s
for 36,237 after BBox was turned on ("Fix rereads then merge"; "Also those BBOX changes
too"). Since 2026-12-18 the thread is read again in the background once the changes
settle (``mc_llm_conversation_ops.system_changed``), as a change of emotion is
(docs/07 §40) -- and only when its note is not the one its cache was read with.
"""

from __future__ import annotations

import logging

import pytest

import mc_llm_cache_update
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_paths
import mc_plus
import mc_plus_api as api
import mc_plus_learn
import mc_plus_macros as macros
from mc_llm_conversation_store import Key

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k"}
KEY = Key(character="Ada", thread_id="t1")


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(service, "publish", lambda *args, **kwargs: None)
    ops.forget_notes()
    yield tmp_path
    ops.forget_notes()


@pytest.fixture
def warm(monkeypatch):
    """A server running, and every background reading asked for kept."""
    asked = []
    monkeypatch.setattr(mc_llm_cache_update, "warm", lambda: True)
    monkeypatch.setattr(ops, "rewarm", lambda key, said="", restore=False: asked.append(key) or True)
    monkeypatch.setattr(ops, "SETTLE_SECONDS", 0.05)
    return asked


def macro(name, family="krea2", **fields):
    return macros.create(target="txt2img", family=family, kind="image", name=name,
                         settings=dict(SETTINGS), **fields)


def sent(key=KEY):
    """A request built for the thread, as every reply's is: its note read."""
    return ops._plus_note(key)


def settle(key=KEY):
    """Wait for the reading set to follow, if one is."""
    timer = ops._settling.get((key.character, key.thread_id))
    if timer is not None:
        timer.join(5)
        assert not timer.is_alive()


def plus_thread(key=KEY, **switches):
    mc_plus.set_state(key, on=True, **switches)
    if macros.get("krea.cat") is None:
        macro("krea.cat")
    sent(key)
    return key


class TestTheNoteItsCacheWasReadWith:
    def test_kept_for_every_thread_a_request_was_built_for(self, warm):
        macro("krea.cat")
        assert sent() == ""
        assert ops._notes_read[("Ada", "t1")] == ops._digest("")
        mc_plus.set_state(KEY, on=True)
        note = sent()
        assert note.startswith("[Pictures and videos]")
        assert ops._notes_read[("Ada", "t1")] == ops._digest(note)
        assert ops._latest_plus["key"] == KEY

    def test_a_plain_thread_is_never_the_one_the_macros_follow(self, warm):
        macro("krea.cat")
        sent(Key("Ada", "plain"))
        assert ops._latest_plus["key"] is None

    def test_learns_conversation_is_not_kept(self, warm, monkeypatch):
        monkeypatch.setattr(mc_plus_learn, "note", lambda key: "Learn's own guide")
        learn = mc_plus_learn.key_for("Ada")
        assert ops._plus_note(learn) == "Learn's own guide"
        assert ops._notes_read == {}


class TestAChangeOfTheMacros:
    def test_the_thread_last_sent_is_read_again_once_it_settles(self, warm, caplog):
        plus_thread()
        with caplog.at_level(logging.INFO, logger="model_chain"):
            macro("moss.image", family="moss")
            settle()
        assert warm == [KEY]
        assert ("Conversation+ — the macros changed, so a thread's system prompt changed; it is "
                "read again in the background") in caplog.text

    def test_a_burst_of_changes_is_one_reading(self, warm, monkeypatch):
        plus_thread()
        monkeypatch.setattr(ops, "SETTLE_SECONDS", 0.3)
        first = macro("moss.image", family="moss")
        second = macro("krea.dog")
        macros.delete(first["id"])
        macros.delete(second["id"])
        macro("krea.fox")
        settle()
        assert warm == [KEY]

    def test_a_change_the_note_does_not_show_reads_nothing(self, warm):
        plus_thread()
        macros.update(macros.get("krea.cat")["id"], {"guide": "Other words entirely."})
        assert ops._settling, "a reading was set to follow the write"
        settle()
        assert warm == []

    def test_back_as_it_was_reads_nothing(self, warm, monkeypatch):
        plus_thread()
        monkeypatch.setattr(ops, "SETTLE_SECONDS", 0.3)
        added = macro("krea.dog")
        macros.delete(added["id"])
        settle()
        assert warm == []

    def test_read_again_once_and_not_for_the_same_note_after(self, warm):
        plus_thread()
        macro("krea.dog")
        settle()
        assert warm == [KEY]
        # The reading builds the thread's request: its note is the one kept now.
        sent()
        ops.system_changed(None, ops.MACROS_CHANGED)
        settle()
        assert warm == [KEY]

    def test_nothing_without_a_server_running(self, warm, monkeypatch):
        plus_thread()
        monkeypatch.setattr(mc_llm_cache_update, "warm", lambda: False)
        macro("krea.dog")
        assert ops._settling == {}
        assert ops.system_changed(None, ops.MACROS_CHANGED) is False

    def test_nothing_before_any_conversation_plus_request_in_this_process(self, warm):
        macro("krea.cat")
        assert ops.system_changed(None, ops.MACROS_CHANGED) is False
        assert ops._settling == {}

    def test_forgetting_cancels_a_reading_waiting_to_follow(self, warm, monkeypatch):
        plus_thread()
        monkeypatch.setattr(ops, "SETTLE_SECONDS", 30)
        macro("krea.dog")
        timer = ops._settling[("Ada", "t1")]
        ops.forget_notes()
        timer.join(5)
        assert not timer.is_alive() and warm == []


class TestAThreadsSwitches:
    def test_bbox_turned_on_reads_the_thread_again(self, warm, caplog):
        plus_thread()
        with caplog.at_level(logging.INFO, logger="model_chain"):
            assert api.thread_set({"character": "Ada", "thread": "t1", "bbox": True})[0] == 200
            settle()
        assert warm == [KEY]
        assert "Conversation+ — BBox was turned on, so a thread's system prompt changed" in caplog.text

    def test_bbox_turned_off_reads_it_again_too(self, warm, caplog):
        plus_thread(bbox=True)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            api.thread_set({"character": "Ada", "thread": "t1", "bbox": False})
            settle()
        assert warm == [KEY]
        assert "BBox was turned off" in caplog.text

    def test_bbox_on_for_another_thread_reads_that_one(self, warm):
        plus_thread()
        other = Key("Ada", "t2")
        plus_thread(other)
        api.thread_set({"character": "Ada", "thread": "t1", "bbox": True})
        settle()
        assert warm == [KEY]

    def test_turned_off_and_on(self, warm, caplog):
        plus_thread()
        with caplog.at_level(logging.INFO, logger="model_chain"):
            api.thread_set({"character": "Ada", "thread": "t1", "on": False})
            settle()
        assert warm == [KEY]
        assert "Conversation+ was turned off" in caplog.text
        sent()
        api.thread_set({"character": "Ada", "thread": "t1", "on": True})
        settle()
        assert warm == [KEY, KEY]

    def test_a_switch_the_system_prompt_does_not_carry_reads_nothing(self, warm):
        plus_thread()
        for change in ({"ask_first": True}, {"pin": "@krea.cat"}, {"batch_size": 2},
                       {"reroll": 2}, {"bbox": False}):
            api.thread_set(dict({"character": "Ada", "thread": "t1"}, **change))
        assert ops._settling == {}
        assert warm == []

    def test_a_thread_never_sent_in_this_process_has_no_cache_to_keep(self, warm):
        macro("krea.cat")
        api.thread_set({"character": "Ada", "thread": "t1", "on": True, "bbox": True})
        assert ops._settling == {}
        assert warm == []


class TestNeverInTheWay:
    def test_a_failing_reading_is_no_failing_write(self, warm, monkeypatch):
        plus_thread()
        monkeypatch.setattr(mc_plus, "plus_note", lambda key: 1 / 0)
        macro("krea.dog")
        settle()
        assert warm == [] and macros.get("krea.dog")

    def test_the_route_answers_whatever_the_reading_does(self, warm, monkeypatch):
        plus_thread()
        monkeypatch.setattr(mc_llm_cache_update, "warm", lambda: 1 / 0)
        status, found = api.thread_set({"character": "Ada", "thread": "t1", "bbox": True})
        assert status == 200 and found["bbox"] is True
