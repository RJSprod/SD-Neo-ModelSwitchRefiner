"""The @ names of an edited message, and the snapshot taken as a reply is saved.

2026-12-25: "add the ability for me to call tools inside of the edit of a previous
message." An edit sent again reads its new words as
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


def edit(conversation, text, at=-1, operation_id="op-edit"):
    """Your message ``at`` of yours edited to ``text`` and sent again: the outcome, and
    the message as the thread it went to keeps it."""
    from test_conversation_service import envelope

    before = current(conversation)
    index = [place for place, message in enumerate(before.messages) if message.role == "user"][at]
    payload = {"text": text}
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


class TestAPictureNamedInAnEdit:
    def test_it_is_attached_as_a_new_messages_is(self, plus, pictured):
        outcome, message = edit(plus, "look at @image.1 again")
        assert outcome["ok"], outcome
        assert message.text == "look at @image.1 again"
        assert numbers(outcome, message) == [1]
        assert "image_url" in str(pictured.requests[-1].messages[-1]["content"])

    def test_it_goes_after_the_messages_own_picture(self, plus, pictured):
        outcome, message = edit(plus, "like @image.1", at=-2)
        assert numbers(outcome, message) == [2, 1]

    def test_the_messages_own_is_never_attached_twice(self, plus, pictured):
        outcome, message = edit(plus, "@image.2 but better", at=-2)
        assert numbers(outcome, message) == [2]

    def test_one_the_new_words_no_longer_name_goes(self, plus, pictured):
        send(plus, "compare @image.1 and @image.2", "op-4")
        outcome, message = edit(plus, "just @image.2")
        assert numbers(outcome, message) == [2]

    def test_a_number_the_thread_has_not_given_is_refused_and_changes_nothing(
            self, plus, pictured):
        before = [message.text for message in current(plus).messages]
        outcome, _ = edit(plus, "look at @image.9")
        assert outcome["ok"] is False
        assert "@image.9" in outcome["error"]["message"]
        assert [message.text for message in current(plus).messages] == before

    def test_an_objects_words_go_with_the_edited_message(self, plus, pictured):
        outcome, message = edit(plus, "follow @object.manual.txt")
        assert [entry["name"] for entry in message.objects] == ["manual.txt"]
        assert "Step one: open the box." in str(pictured.requests[-1].messages[-1]["content"])

    def test_an_objects_picture_is_attached_and_numbered(self, plus, pictured):
        outcome, message = edit(plus, "like @object.cary.png")
        # Numbered before the reply's own prompt is built, which names it.
        assert "@image.3" in str(pictured.requests[-1].messages[-1]["content"])
        assert numbers(outcome, message) == [3]
        # Edited once more, the object no longer named: its picture goes with its name.
        branch = ops.store_module.read(service.chats(), ops.Key(
            character="Ada", thread_id=outcome["resulting_conversation"]["thread_id"]))[0]
        outcome, message = edit(branch, "never mind", operation_id="op-again")
        assert message.records == [] and message.objects == []


def test_what_an_edit_adds_is_numbered_in_the_thread_it_ends_in(plus, pictured, monkeypatch):
    """Said outright, as Send does: a video has no other place that numbers it before the
    reply reads it."""
    told = []
    monkeypatch.setattr(ops, "_number_media", lambda key, record, video: told.append(
        (key.thread_id, record, video)))
    outcome, message = edit(plus, "like @object.cary.png")
    where = outcome["resulting_conversation"]["thread_id"]
    assert told == [(where, message.image_path, False)]
    assert where != plus.identifier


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

    def ended_meanwhile(key, *ahead):
        go.set()
        assert ops.drain(timeout=10)
        return None

    monkeypatch.setattr(service, "_context_of", ended_meanwhile)
    found = service.snapshot("Ada", plus.identifier)
    assert found["messages"][-1]["role"] == "user"
    assert found["operation"]["generated_text"] == "Let me see."
    # And the next one holds it, with nothing running.
    monkeypatch.setattr(service, "_context_of", lambda key, *ahead: None)
    found = service.snapshot("Ada", plus.identifier)
    assert found["messages"][-1]["text"] == "Let me see." and found["operation"] is None


# -- the pictures of an edited message (2026-12-26: "I want to see them all, and be able to
#    delete, or add more", docs/28 §117) ------------------------------------------------- #

def changed(conversation, text="and now?", *, keep=None, add=(), at=-1, operation_id="op-edit"):
    """``edit`` with the editor's strip: the places kept, and pictures uploaded in it."""
    from test_conversation_service import envelope

    import mc_llm_attachment_staging as staging

    before = current(conversation)
    index = [place for place, message in enumerate(before.messages) if message.role == "user"][at]
    payload = {"text": text}
    if keep is not None:
        payload["keep_pictures"] = keep
    if add:
        payload["attachment_tokens"] = [staging.stage(picture, name).token for name, picture in add]
    outcome = service.submit(envelope("resend_from_user", before, index=index, payload=payload,
                                      operation_id=operation_id))
    assert ops.drain(timeout=10)
    if not outcome["ok"]:
        return outcome, None
    found, _ = ops.store_module.read(service.chats(), ops.Key(
        character="Ada", thread_id=outcome["resulting_conversation"]["thread_id"]))
    return outcome, found.messages[index]


@pytest.fixture
def three(plus, monkeypatch):
    """A message of three pictures of yours: @image.1, 2 and 3."""
    from test_conversation_service import envelope

    import mc_llm_attachment_staging as staging

    model = Model(monkeypatch)
    tokens = [staging.stage(png(colour), f"{at}.png").token
              for at, colour in enumerate(((200, 0, 0), (0, 200, 0), (0, 0, 200)))]
    outcome = service.submit(envelope("send", current(plus), payload={"text": "these", "attachment_tokens": tokens}))
    assert outcome["ok"] and ops.drain(timeout=10)
    return model


class TestThePicturesOfAnEdit:
    def test_all_stay_until_told_otherwise(self, plus, three):
        outcome, message = changed(plus)
        assert numbers(outcome, message) == [1, 2, 3]

    def test_those_taken_off_go_and_the_thread_keeps_its_own(self, plus, three):
        outcome, message = changed(plus, keep=[0, 2])
        assert numbers(outcome, message) == [1, 3]
        assert [entry["name"] for entry in message.more_images] == ["2.png"]
        mine = [one for one in current(plus).messages if one.records]
        assert [len(one.records) for one in mine] == [3]

    def test_the_second_is_the_first_once_the_first_goes(self, plus, three):
        outcome, message = changed(plus, keep=[1])
        assert numbers(outcome, message) == [2] and message.image_name == "1.png"

    def test_one_added_goes_after_those_kept_with_the_next_number_and_the_model_sees_it(self, plus, three):
        outcome, message = changed(plus, keep=[0], add=[("new.png", png((9, 9, 9)))])
        assert numbers(outcome, message) == [1, 4]
        assert message.more_images[0]["name"] == "new.png"
        assert str(three.requests[-1].messages[-1]["content"]).count("image_url") >= 2
        # The thread it was edited in is given no number for it.
        assert len(mc_plus.state(key_of(plus))["pictures"]) == 3

    def test_words_alone_once_every_picture_goes_and_nothing_at_all_is_refused(self, plus, three):
        outcome, message = changed(plus, keep=[])
        assert message.records == [] and not message.attached
        outcome, _ = changed(plus, "", keep=[], operation_id="op-none")
        assert outcome["error"]["message"] == "Your message needs words or a picture."

    def test_an_upload_alone_is_a_message(self, plus, three):
        outcome, message = changed(plus, "", keep=[], add=[("new.png", png((9, 9, 9)))])
        assert outcome["ok"] and numbers(outcome, message) == [4]

    def test_more_than_eight_are_refused_and_nothing_is_written(self, plus, three):
        many = [(f"n{at}.png", png((at, 1, 1))) for at in range(6)]
        outcome, _ = changed(plus, add=many)
        assert outcome["error"]["message"] == "A message carries at most 8 pictures."

    def test_an_upload_that_has_gone_is_said_in_sends_words(self, plus, three):
        from test_conversation_service import envelope
        outcome = service.submit(envelope("resend_from_user", current(plus), index=0, operation_id="op-gone",
                                          payload={"text": "x", "attachment_tokens": ["nothing-there"]}))
        assert outcome["error"]["message"] == "Attach this image again."

    def test_the_upload_is_spent_and_its_settings_are_kept(self, plus, three, forge):
        import mc_llm_attachment_staging as staging
        from test_plus_attached import INFOTEXT
        from test_plus_attached import png as made_png

        outcome, message = changed(plus, keep=[0], add=[("made.png", made_png(INFOTEXT))])
        assert [info["record"] for info in message.infos] == [message.records[1]]
        assert all(one.image is None for one in staging._staged.values() if one.name == "made.png")

    def test_places_that_are_no_places_are_refused(self, plus, three):
        for at, wrong in enumerate(("0", [True], [-1], ["0"], [0.0], list(range(9)))):
            outcome, _ = changed(plus, keep=wrong, operation_id=f"op-wrong-{at}")
            assert "keep_pictures" in outcome["error"]["message"], wrong

    def test_one_added_is_numbered_in_the_branch_before_the_reply_reads_it(self, plus, three, monkeypatch):
        told = []
        monkeypatch.setattr(ops, "_number_media", lambda key, record, video: told.append(
            (key.thread_id, record, video)))
        outcome, message = changed(plus, keep=[0], add=[("new.png", png((9, 9, 9)))])
        assert told == [(outcome["resulting_conversation"]["thread_id"], message.records[1], False)]

    def test_a_clip_is_not_added_in_an_edit(self, plus, three, monkeypatch):
        from types import SimpleNamespace
        monkeypatch.setattr(ops, "_staged_uploads", lambda tokens: [SimpleNamespace(video=object())])
        outcome, _ = changed(plus, keep=[])
        assert outcome["error"]["message"] == "A video goes alone in its message: send it in a new one."

    def test_a_model_that_sees_no_pictures_is_refused_one_added(self, plus, three, monkeypatch):
        monkeypatch.setattr(ops, "_sees", lambda: False)
        outcome, _ = changed(plus, keep=[], add=[("new.png", png((9, 9, 9)))])
        assert "the pictures you added" in outcome["error"]["message"]

    def test_an_old_chats_own_picture_can_be_taken_off(self, plus, monkeypatch):
        Model(monkeypatch)
        send(plus, "look", "op-1", attachment=png())
        store_ = service.chats()

        def inline(conversation):
            mine = [one for one in conversation.messages if one.image_path][0]
            mine.image_path = ""
            mine.image = "data:image/png;base64,AA"
            return True
        ops.store_module.transaction(store_, key_of(plus), current(plus).revision, inline)
        # Kept, it is the message's one picture and takes none beside it.
        outcome, _ = changed(plus, add=[("new.png", png((9, 9, 9)))], operation_id="op-beside")
        assert "older conversation" in outcome["error"]["message"]
        outcome, message = changed(plus, keep=[], add=[("new.png", png((9, 9, 9)))])
        assert outcome["ok"], outcome
        assert not message.image and len(message.records) == 1
        outcome, message = changed(plus, "words alone", keep=[], operation_id="op-words")
        assert outcome["ok"] and not message.attached
