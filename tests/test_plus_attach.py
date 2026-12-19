"""A picture or video of the thread's attached to your next message, and the prompt a
macro made it from going with it (docs/28 §21).

2026-12-10: "long press, or right click an image or video should attach it to my reply,
make it highlighted" -- the page sends the attached one as ``media``, ``{kind, number}``,
which the server resolves as it resolves a name typed into the message -- and "when an
image is attached, so should be its prompt llm used to create it (not the literals)":
a picture or video a macro made is sent with the prompt the model wrote for it, kept
with the message (``Message.made_from``) so every prompt the thread builds says the same.

The real conversation service, store and prompt builder, as ``test_plus_conversation``
runs them; a finished job is written into the job store by hand, its picture beside it.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import logging
import time

import pytest

import mc_llm_attachments
import mc_llm_conversation_ops as ops

import mc_llm_conversation_service as service
import mc_plus
import mc_plus_jobs as jobs
from prompt_master.chat.history import Message
from test_plus_conversation import (Model, chats, current, key_of, plus, png, run, send,  # noqa: F401
                                    snapshot, store, thread)

PROMPT = "a ginger cat asleep on a sunlit windowsill"
LITERALS = {"positive": "TRIGGERWORD", "negative": "__animals__"}


def made_picture(conversation, prompt=PROMPT, name="krea.cat", colour=(30, 30, 200),
                 literals=None):
    """A job of the thread's that made one picture, as the job runner leaves it: the
    picture in the outputs folder, its record numbered in the thread. ``(job id, n)``."""
    from PIL import Image

    key = key_of(conversation)
    job_id = jobs.new_id()
    root = jobs.outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), colour).save(root / f"{job_id}-1.png")
    record = f"{jobs.OUTPUT_PREFIX}{job_id}:1"
    number = mc_plus.number_pictures(key, [record])[record]
    jobs._load()
    with jobs._lock:
        jobs._jobs[job_id] = {
            "id": job_id, "macro": name, "state": jobs.DONE, "prompt": prompt,
            "draft": "a cat", "literals": literals or dict(LITERALS),
            "character": key.character, "thread_id": key.thread_id, "created": time.time(),
            "outputs": [{"kind": "image", "number": number, "width": 32, "height": 24,
                         "file": f"{job_id}-1.png"}]}
    return job_id, number


def last_message(conversation):
    return current(conversation).messages[-2]


def refused(conversation, payload, operation_id="op-r"):
    from test_conversation_service import envelope

    outcome = service.submit(envelope("send", current(conversation), payload=payload,
                                      operation_id=operation_id))
    assert outcome["ok"] is False, outcome
    return outcome["error"]


def has_picture(request) -> bool:
    message = [item for item in request.messages if item["role"] == "user"][-1]
    content = message["content"]
    return isinstance(content, list) and any(part.get("type") != "text" for part in content)


class TestAttachedByAPress:
    def test_the_page_attaches_one_of_the_threads_own_pictures_by_its_number(self, plus,
                                                                            monkeypatch):
        model = Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, "what do you make of this?", media={"kind": "image", "number": number})
        kept = last_message(plus)
        assert kept.text == "what do you make of this?"
        assert kept.image_path and kept.image_name == f"@image.{number}"
        assert has_picture(model.requests[-1])

    def test_a_message_of_nothing_but_the_picture_is_sent(self, plus, monkeypatch):
        model = Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, "", media={"kind": "image", "number": number})
        assert last_message(plus).image_path
        assert has_picture(model.requests[-1])

    def test_it_is_the_one_attached_and_not_one_the_words_name(self, plus, monkeypatch):
        Model(monkeypatch)
        _, first = made_picture(plus, prompt="the first")
        _, second = made_picture(plus, prompt="the second", colour=(9, 9, 9))
        send(plus, f"compare it with @image.{first}", media={"kind": "image", "number": second})
        assert last_message(plus).made_from["prompt"] == "the second"

    def test_one_with_a_picture_of_its_own_carries_both(self, plus, monkeypatch):
        """2026-12-10: several pictures in one message -- the one uploaded first, the
        one held after it, each with what made it."""
        import mc_llm_attachment_staging as staging

        model = Model(monkeypatch)
        _, number = made_picture(plus)
        staged = staging.stage(png(), "photo.png")
        send(plus, "both", attachment_token=staged.token,
             media={"kind": "image", "number": number})
        kept = last_message(plus)
        assert kept.image_name == "photo.png" and kept.made_from is None
        assert [entry["name"] for entry in kept.more_images] == [f"@image.{number}"]
        assert kept.more_images[0]["made_from"]["prompt"] == PROMPT
        message = [item for item in model.requests[-1].messages if item["role"] == "user"][-1]
        assert sum(1 for part in message["content"] if part.get("type") == "image_url") == 2

    def test_a_number_the_thread_has_not_given_is_refused(self, plus, monkeypatch):
        Model(monkeypatch)
        found = refused(plus, {"text": "this", "media": {"kind": "image", "number": 99}})
        assert "There is no @image.99 in this conversation" in found["message"]

    @pytest.mark.parametrize("media", [
        {"kind": "audio", "number": 1}, {"kind": "image", "number": "1"},
        {"kind": "image", "number": True}, {"kind": "image", "number": 0},
        {"kind": "image", "number": 10000}, {"kind": "image"}, ["image", 1], "@image.1"])
    def test_anything_else_is_refused(self, plus, monkeypatch, media):
        Model(monkeypatch)
        made_picture(plus)
        found = refused(plus, {"text": "this", "media": media})
        assert found["code"] == service.INVALID_INPUT
        assert found["message"] == "That picture or video cannot be attached."


class TestWhatTheServiceHandsOn:
    """The page's ``media`` as the service checked it, shaped as mc_llm_media.resolve
    takes it: a video is watched again only when the page says so."""

    def test_a_picture_and_a_video_as_resolve_takes_them(self):
        assert ops._attached_media({"kind": "image", "number": 3, "again": False}) == \
            {"kind": "image", "number": 3, "again": False, "word": "@image.3"}
        assert ops._attached_media({"kind": "video", "number": 2, "again": False})["again"] is False
        assert ops._attached_media({"kind": "video", "number": 2, "again": True}) == \
            {"kind": "video", "number": 2, "again": True, "word": "@video.2"}

    @pytest.mark.parametrize("value", [None, "image.3", 3, ["image", 3]])
    def test_nothing_attached_is_none(self, value):
        assert ops._attached_media(value) is None


class TestThePromptItWasMadeFrom:
    def test_it_goes_with_the_picture_and_the_literals_do_not(self, plus, monkeypatch):
        model = Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, "make it night", media={"kind": "image", "number": number})
        said = model.last_user()
        line = f"[@image.{number} was made by @krea.cat from this prompt: {PROMPT}]"
        assert line in said
        assert said.index(line) < said.index("make it night")
        assert "TRIGGERWORD" not in said and "__animals__" not in said
        assert last_message(plus).made_from == {"word": f"@image.{number}", "macro": "krea.cat",
                                                "prompt": PROMPT}

    def test_a_name_typed_into_the_message_brings_it_too(self, plus, monkeypatch):
        model = Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, f"redo @image.{number} at dusk")
        assert f"from this prompt: {PROMPT}]" in model.last_user()
        assert last_message(plus).made_from["macro"] == "krea.cat"

    def test_your_own_picture_brings_nothing(self, plus, monkeypatch):
        model = Model(monkeypatch)
        send(plus, "mine", "op-1", attachment=png())
        send(plus, "this again", "op-2", media={"kind": "image", "number": 1})
        assert last_message(plus).image_path
        assert last_message(plus).made_from is None
        assert "was made by" not in model.last_user()

    def test_a_job_no_longer_kept_brings_nothing(self, plus, monkeypatch):
        model = Model(monkeypatch)
        job_id, number = made_picture(plus)
        with jobs._lock:
            jobs._jobs.pop(job_id)
        # Its picture is still on disk, and still goes.
        send(plus, "this", media={"kind": "image", "number": number})
        assert last_message(plus).made_from is None
        assert has_picture(model.requests[-1]) and "was made by" not in model.last_user()

    @pytest.mark.pictures_as_shipped
    def test_a_later_prompt_has_it_by_its_number_and_in_play_whole(self, plus, monkeypatch):
        # 2026-12-19: "I don't want every note from the conversation to be in the cache. I
        # want the reference to the note ... the last attachments that I gave are always
        # there in full": the message that named it is its number in a later prompt, and
        # while it is your last attachment its prompt goes with the message being answered.
        model = Model(monkeypatch)
        _, number = made_picture(plus)
        # The replies' requests: a picture's note is asked after each (its own fields).
        def replies():
            return [request for request in model.requests if not request.fields]

        send(plus, "first", "op-1", media={"kind": "image", "number": number})
        first = replies()[-1].messages
        send(plus, "and now?", "op-2")
        later = replies()[-1].messages
        sent = [item for item in first if item["role"] == "user"][-1]
        again, answered = [item for item in later if item["role"] == "user"][-2:]

        def words(message):
            content = message["content"]
            return content if isinstance(content, str) else "\n".join(
                part.get("text", "") for part in content if part.get("type") == "text")

        assert "from this prompt: " + PROMPT in words(sent)
        assert "from this prompt" not in words(again)
        assert f"[@image.{number} was shown here]" in words(again)
        assert "from this prompt: " + PROMPT in words(answered)
        assert words(answered).endswith("and now?")

    def test_the_snapshot_draws_it_on_the_message(self, plus, monkeypatch):
        Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, "this", media={"kind": "image", "number": number})
        rows = snapshot(plus)["messages"]
        mine = [row for row in rows if row["role"] == "user"][-1]
        assert mine["made"] == {"word": f"@image.{number}", "macro": "krea.cat", "prompt": PROMPT}
        assert "made" not in rows[0]

    def test_an_edit_that_takes_the_picture_off_takes_its_prompt_too(self, plus, monkeypatch):
        Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, "this", "op-1", media={"kind": "image", "number": number})
        at = len(current(plus).messages) - 2
        run("edit_message", current(plus), index=at, payload={"text": "words alone"},
            operation_id="op-2")
        assert current(plus).messages[at].made_from is not None, "an edit of the words keeps it"
        run("edit_message", current(plus), index=at, payload={"text": "no picture",
                                                              "image_action": "remove"},
            operation_id="op-3")
        assert current(plus).messages[at].made_from is None

    def test_a_branch_carries_it(self, plus, monkeypatch):
        Model(monkeypatch)
        _, number = made_picture(plus)
        send(plus, "this", media={"kind": "image", "number": number})
        found = current(plus)
        branched = found.branch(len(found.messages) - 1, "t-branch")
        assert branched.messages[-2].made_from["prompt"] == PROMPT

    def test_the_log_names_the_macro_and_never_the_prompt(self, plus, monkeypatch, caplog):
        Model(monkeypatch)
        _, number = made_picture(plus)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "this", media={"kind": "image", "number": number})
        lines = [record.getMessage() for record in caplog.records]
        assert any(f"a message is sent with @image.{number}, attached to it" in line for line in lines)
        assert any(f"@image.{number} goes with the prompt @{TAG('krea.cat')} made it from" in line
                   for line in lines)
        assert not any(PROMPT in line or "TRIGGERWORD" in line for line in lines)


class TestAMessageKeepsIt:
    def test_it_is_written_only_when_there_is_one(self):
        made = {"word": "@image.2", "macro": "krea.cat", "prompt": "a cat"}
        message = Message(role="user", versions=["a"], image_path="x", made_from=made)
        assert message.to_dict()["made_from"] == made
        assert Message.from_dict(message.to_dict()).made_from == made
        assert "made_from" not in Message(role="user", versions=["a"]).to_dict()

    @pytest.mark.parametrize("value", [None, "a cat", ["a cat"], {"prompt": ""},
                                       {"prompt": "   "}, {"prompt": 3}, {"word": "@image.1"}])
    def test_anything_but_a_prompt_is_none(self, value):
        assert Message.from_dict({"role": "user", "versions": ["a"],
                                  "made_from": value}).made_from is None

    def test_what_it_keeps_is_trimmed_and_bounded(self):
        from prompt_master.chat.history import MADE_FROM_PROMPT, made_from_of

        kept = made_from_of({"word": 7, "macro": ["x"], "prompt": "  " + "w" * 7000 + " "})
        assert kept == {"word": "", "macro": "", "prompt": "w" * MADE_FROM_PROMPT}
        assert made_from_of({"word": "@image.1" * 9, "macro": "m" * 99, "prompt": "p"}) == {
            "word": ("@image.1" * 9)[:24], "macro": "m" * 64, "prompt": "p"}


class TestAttachedFromAnotherThread:
    """2026-12-14: "whenever I upload an attachment or have the LLM generate a new image
    or video, it should be stored on my host machine, So it should be recallable by any
    thread that needs that content." A hold in the Gallery on another thread's picture
    sends its number and that thread: nothing is uploaded again."""

    def other(self, chats):
        from prompt_master.chat.history import ASSISTANT, USER

        found = chats.new("Ada")
        found.append(USER, "make one")
        found.append(ASSISTANT, "made")
        chats.save(found)
        mc_plus.set_state(key_of(found), on=True)
        return found

    def test_one_of_yours_is_the_same_file_numbered_here(self, plus, chats, monkeypatch):
        model = Model(monkeypatch)
        other = self.other(chats)
        record = mc_llm_attachments.store(png(), "Ada")
        number = mc_plus.number_pictures(key_of(other), [record])[record]
        send(plus, "this one", media={"kind": "image", "number": number,
                                      "thread": other.identifier})
        kept = last_message(plus)
        assert kept.image_path == record
        assert kept.image_name == "A picture from another thread"
        assert record in mc_plus.state(key_of(plus))["pictures"]
        assert has_picture(model.requests[-1])

    def test_one_a_macro_made_shares_its_number_with_what_made_it(self, plus, chats, monkeypatch):
        Model(monkeypatch)
        other = self.other(chats)
        job_id, number = made_picture(other)
        send(plus, "this one", media={"kind": "image", "number": number,
                                      "thread": other.identifier})
        kept = last_message(plus)
        numbers = mc_plus.state(key_of(plus))["pictures"]
        assert numbers[kept.image_path] == numbers[f"{jobs.OUTPUT_PREFIX}{job_id}:1"]
        assert kept.made_from["prompt"] == PROMPT

    def test_a_number_that_thread_has_not_given_is_refused_in_its_words(self, plus, chats,
                                                                         monkeypatch):
        Model(monkeypatch)
        other = self.other(chats)
        found = refused(plus, {"text": "this", "media": {"kind": "image", "number": 9,
                                                         "thread": other.identifier}})
        assert "in that thread" in found["message"]
