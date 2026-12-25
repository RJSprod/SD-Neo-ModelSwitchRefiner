"""The @ names of an edited message, and the snapshot taken as a reply is saved.

2026-12-25: "add the ability for me to call tools inside of the edit of a previous
message." An edit sent again -- Branch and send, or Send here -- reads its new words as
Send reads a new message's: a picture or video of the thread, a file of the objects
folder, a LoRA, a wildcard. ``@image`` and ``@object`` were words alone in an edit until
then. The real conversation service and store; the model is a stand-in.
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_plus
import mc_plus_api as api
import mc_plus_objects as objects
from modules import shared
from test_plus_attached import forge  # noqa: F401
from test_plus_conversation import (Model, chats, current, key_of, plus, png, send,  # noqa: F401
                                    store, thread)


@pytest.fixture(autouse=True)
def folder(store, monkeypatch):
    found = store / "objects"
    found.mkdir()
    (found / "manual.txt").write_text("Step one: open the box.", encoding="utf-8")
    (found / "cary.png").write_bytes(png((10, 90, 200)))
    monkeypatch.setattr(shared.opts, objects.OPT_FOLDER, str(found), raising=False)
    monkeypatch.setattr(objects, "_listing", {"root": None, "at": 0.0, "names": []})
    return found


def edit(conversation, text, at=-1, here=True, operation_id="op-edit"):
    """Your message ``at`` of yours edited to ``text`` and sent again: the outcome, and
    the message as the thread it went to keeps it."""
    from test_conversation_service import envelope

    before = current(conversation)
    index = [place for place, message in enumerate(before.messages) if message.role == "user"][at]
    payload = {"text": text, "in_place": True} if here else {"text": text}
    outcome = service.submit(envelope("resend_from_user", before, index=index, payload=payload,
                                      operation_id=operation_id))
    assert ops.drain(timeout=10)
    if not outcome["ok"]:
        return outcome, None
    where = outcome["resulting_conversation"]["thread_id"]
    key = ops.Key(character="Ada", thread_id=where)
    found, _ = ops.store_module.read(service.chats(), key)
    return outcome, found.messages[index]


def numbers(outcome, message):
    key = ops.Key(character="Ada", thread_id=outcome["resulting_conversation"]["thread_id"])
    held = mc_plus.state(key)["pictures"]
    return [held.get(record) for record in message.records]


@pytest.fixture
def pictured(plus, monkeypatch):
    """A thread of two pictures of yours, then a message of words."""
    model = Model(monkeypatch)
    send(plus, "one", "op-1", attachment=png((200, 0, 0)))
    send(plus, "two", "op-2", attachment=png((0, 200, 0)))
    send(plus, "and now?", "op-3")
    return model


@pytest.mark.parametrize("here", [True, False])
class TestAPictureNamedInAnEdit:
    def test_it_is_attached_as_a_new_messages_is(self, plus, pictured, here):
        outcome, message = edit(plus, "look at @image.1 again", here=here)
        assert outcome["ok"], outcome
        assert message.text == "look at @image.1 again"
        assert numbers(outcome, message) == [1]
        assert "image_url" in str(pictured.requests[-1].messages[-1]["content"])

    def test_it_goes_after_the_messages_own_picture(self, plus, pictured, here):
        outcome, message = edit(plus, "like @image.1", at=-2, here=here)
        assert numbers(outcome, message) == [2, 1]

    def test_the_messages_own_is_never_attached_twice(self, plus, pictured, here):
        outcome, message = edit(plus, "@image.2 but better", at=-2, here=here)
        assert numbers(outcome, message) == [2]

    def test_one_the_new_words_no_longer_name_goes(self, plus, pictured, here):
        send(plus, "compare @image.1 and @image.2", "op-4")
        outcome, message = edit(plus, "just @image.2", here=here)
        assert numbers(outcome, message) == [2]

    def test_a_number_the_thread_has_not_given_is_refused_and_changes_nothing(
            self, plus, pictured, here):
        before = [message.text for message in current(plus).messages]
        outcome, _ = edit(plus, "look at @image.9", here=here)
        assert outcome["ok"] is False
        assert "@image.9" in outcome["error"]["message"]
        assert [message.text for message in current(plus).messages] == before

    def test_an_objects_words_go_with_the_edited_message(self, plus, pictured, here):
        outcome, message = edit(plus, "follow @object.manual.txt", here=here)
        assert [entry["name"] for entry in message.objects] == ["manual.txt"]
        assert "Step one: open the box." in str(pictured.requests[-1].messages[-1]["content"])

    def test_an_objects_picture_is_attached_and_numbered(self, plus, pictured, here):
        outcome, message = edit(plus, "like @object.cary.png", here=here)
        # Numbered before the reply's own prompt is built, which names it.
        assert "@image.3" in str(pictured.requests[-1].messages[-1]["content"])
        assert numbers(outcome, message) == [3]
        # Edited once more, the object no longer named: its picture goes with its name.
        if here:
            outcome, message = edit(plus, "never mind", operation_id="op-again")
            assert message.records == [] and message.objects == []


@pytest.mark.parametrize("here", [True, False])
def test_what_an_edit_adds_is_numbered_in_the_thread_it_ends_in(plus, pictured, monkeypatch, here):
    """Said outright, as Send does: a video has no other place that numbers it before the
    reply reads it."""
    told = []
    monkeypatch.setattr(ops, "_number_media", lambda key, record, video: told.append(
        (key.thread_id, record, video)))
    outcome, message = edit(plus, "like @object.cary.png", here=here)
    where = outcome["resulting_conversation"]["thread_id"]
    assert told == [(where, message.image_path, False)]
    assert (where == plus.identifier) is here


def test_the_settings_of_the_messages_own_picture_can_be_asked_for(plus, monkeypatch, forge):
    from test_plus_attached import INFOTEXT
    from test_plus_attached import png as made_png

    Model(monkeypatch)
    send(plus, "look", "op-1", attachment=made_png(INFOTEXT))
    outcome, message = edit(plus, "what made @object.info.attach.photo.png?")
    assert outcome["ok"], outcome
    (kept,) = message.objects
    assert kept["macro"] == "object.info.attach.photo.png"
    # Its own, once, with the settings it carried.
    assert kept["record"] == message.image_path and message.records == [message.image_path]
    assert [info["record"] for info in message.infos] == [message.image_path]


def test_an_unknown_object_is_refused_in_sends_words(plus, pictured):
    outcome, _ = edit(plus, "follow @object.missing.txt")
    assert outcome["ok"] is False and "missing.txt" in outcome["error"]["message"]


def test_a_plain_threads_edit_keeps_its_words_and_its_picture(thread, monkeypatch):
    Model(monkeypatch)
    send(thread, "one", "op-1", attachment=png())
    outcome, message = edit(thread, "see @image.1 and @object.manual.txt")
    assert outcome["ok"] and len(message.records) == 1 and message.objects == []


def test_the_lists_of_an_edit_read_the_thread_up_to_its_message():
    messages = ["a", "b", "c", "d"]
    assert api._up_to(messages, {"editing": 1}) == ["a", "b"]
    assert api._up_to(messages, {"editing": "0"}) == ["a"]
    assert api._up_to(messages, {}) == messages
    assert api._up_to(messages, {"editing": None}) == messages


def test_a_reply_saved_while_the_thread_is_read_is_in_the_snapshot_one_way_or_the_other(
        plus, monkeypatch):
    """The thread read just before the reply is written, and what is running asked just
    after it ended: the snapshot says the reply is being written, so no page takes its
    words off the screen."""
    import threading

    import mc_llm_sessions as sessions

    writing, go = threading.Event(), threading.Event()

    def conversation(request, cancel):
        yield sessions.Event(sessions.CHUNK, "Let me see.")
        writing.set()
        assert go.wait(10)
        yield sessions.Event(sessions.DONE, "Let me see.")

    monkeypatch.setattr(sessions, "conversation", conversation)
    from test_conversation_service import envelope

    service.submit(envelope("send", current(plus), payload={"text": "and now?"},
                            operation_id="op-race"))
    assert writing.wait(10)

    def ended_meanwhile(key):
        go.set()
        assert ops.drain(timeout=10)
        return None

    monkeypatch.setattr(service, "_context_of", ended_meanwhile)
    found = service.snapshot("Ada", plus.identifier)
    assert found["messages"][-1]["role"] == "user"
    assert found["operation"]["generated_text"] == "Let me see."
    # And the next one holds it, with nothing running.
    monkeypatch.setattr(service, "_context_of", lambda key: None)
    found = service.snapshot("Ada", plus.identifier)
    assert found["messages"][-1]["text"] == "Let me see." and found["operation"] is None
