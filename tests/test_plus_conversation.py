"""Conversation+ in the conversation itself: what the model is sent, what a reply leaves.

The real conversation service, store and prompt builder; ``mc_llm_sessions.conversation``
is the only thing replaced, by a list of events that records the request it was handed.
The jobs' lanes are not started: what a reply makes is read off the jobs it left.
"""

from __future__ import annotations

import io

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_conversation_feed as feed
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_emotions
import mc_llm_paths
import mc_llm_sessions as sessions
import mc_llm_vision
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros

SETTINGS = {"tab": "txt2img", "frozen": {"values": [], "descriptors": []}, "checkpoint": "k"}


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(ops, "_context_size", lambda: 8192)
    monkeypatch.setattr(ops, "_sees", lambda: True)
    monkeypatch.setattr(mc_llm_vision, "every_picture", lambda: False)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    for reset in (service.reset, store_module.registry.reset, ops.reset, feed.reset,
                  staging.reset, jobs.reset):
        reset()
    from prompt_master.chat.characters import Character, CharacterStore

    CharacterStore(tmp_path / "characters").save(Character(name="Ada", context="a painter"))
    yield tmp_path
    for reset in (ops.reset, service.reset, store_module.registry.reset, feed.reset,
                  staging.reset, jobs.reset):
        reset()


@pytest.fixture
def chats(store):
    from prompt_master.chat.history import ChatStore

    return ChatStore(store / "chats")


def key_of(conversation):
    return store_module.Key(character=conversation.character, thread_id=conversation.identifier)


@pytest.fixture
def thread(chats):
    from prompt_master.chat.history import ASSISTANT, USER

    found = chats.new("Ada")
    found.append(USER, "hello")
    found.append(ASSISTANT, "hello to you")
    chats.save(found)
    return found


@pytest.fixture
def plus(thread):
    mc_plus.set_state(key_of(thread), on=True)
    return thread


def macro(name, target="txt2img", family="krea2", kind="image", **fields):
    return macros.create(target=target, family=family, kind=kind, name=name,
                         settings=dict(SETTINGS, tab=target), **fields)


class Model:
    """The model: what it is asked, and the reply it gives."""

    def __init__(self, monkeypatch, reply="A reply."):
        self.requests = []
        self.reply = reply
        monkeypatch.setattr(sessions, "conversation", self.conversation)

    def conversation(self, request, cancel):
        self.requests.append(request)
        yield sessions.Event(sessions.CHUNK, self.reply)
        yield sessions.Event(sessions.DONE, self.reply)

    @property
    def system(self):
        return self.requests[-1].messages[0]["content"]

    def last_user(self):
        message = [item for item in self.requests[-1].messages if item["role"] == "user"][-1]
        content = message["content"]
        if isinstance(content, list):
            return "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
        return content


def current(conversation):
    found, _ = store_module.read(service.chats(), key_of(conversation))
    return found


def png(colour=(200, 30, 30), size=(320, 200)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


def send(conversation, text, operation_id="op-1", attachment: bytes = b"", **extra):
    from test_conversation_service import envelope

    payload = dict({"text": text}, **extra)
    if attachment:
        staged = staging.stage(attachment, "photo.png")
        assert staged.ready, staged.reason
        payload["attachment_token"] = staged.token
    outcome = service.submit(envelope("send", current(conversation), payload=payload,
                                      operation_id=operation_id))
    assert outcome["ok"], outcome
    assert ops.drain(timeout=10), "a reply did not finish on its own thread"
    return outcome


def snapshot(conversation):
    return service.snapshot(conversation.character, conversation.identifier)


class TestWhatTheModelIsTold:
    def test_a_plain_thread_is_not_told_about_macros(self, thread, monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat")
        send(thread, "draw me a cat")
        assert "[Pictures and videos]" not in model.system
        assert "How to prompt" not in model.last_user()
        assert snapshot(thread)["plus"] == {"on": False, "kept_off": False}

    def test_a_conversation_plus_thread_ends_its_system_prompt_with_the_macros(self, plus,
                                                                              monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat", label="Cats", guide="SECRET GUIDE")
        mc_llm_emotions.add("Curious")
        mc_llm_emotions.choose("Ada", plus.identifier, "Curious")
        send(plus, "hi")
        system = model.system
        assert "- new image: @krea.cat (Krea 2: Cats)" in system
        assert "SECRET GUIDE" not in system
        # Before the emotion: the list, then what changes from message to message.
        assert system.index("[Pictures and videos]") < system.index("Curious")

    def test_the_system_prompt_is_the_same_from_one_message_to_the_next(self, plus, monkeypatch):
        model = Model(monkeypatch)
        record = macro("krea.cat", guide="One guide.")
        send(plus, "@krea.cat a cat", "op-1")
        first = model.system
        macros.update(record["id"], {"guide": "Another guide entirely."})
        send(plus, "@krea.cat another", "op-2")
        assert model.system == first

    def test_a_named_macros_guide_goes_with_that_message_alone(self, plus, chats, monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat", guide="Describe the fur.")
        send(plus, "@krea.cat a ginger cat", "op-1")
        assert model.last_user().startswith("@krea.cat a ginger cat\n\n[How to prompt @krea.cat")
        assert "Describe the fur." in model.last_user()
        send(plus, "thanks", "op-2")
        assert "Describe the fur." not in str(model.requests[-1].messages)
        kept = chats.load("Ada", plus.identifier)
        assert [message.text for message in kept.messages if message.role == "user"][-2:] == \
            ["@krea.cat a ginger cat", "thanks"]

    def test_your_pictures_are_numbered_and_kept_whole(self, plus, chats, monkeypatch, store):
        model = Model(monkeypatch)
        send(plus, "look", "op-1", attachment=png(size=(1600, 1000)))
        assert model.last_user() == "[@image.1] look"
        kept = chats.load("Ada", plus.identifier)
        record = kept.messages[-2].image_path
        assert kept.messages[-2].text == "look"
        assert mc_plus.state(key_of(plus))["pictures"] == {record: 1}
        from PIL import Image

        with Image.open(mc_plus.picture_file(record)) as whole:
            assert whole.size == (1600, 1000)
        assert snapshot(plus)["messages"][-2]["plus_picture"] == 1


class TestWhatAReplyLeaves:
    def test_its_calls_become_jobs_kept_with_it(self, plus, monkeypatch):
        macro("krea.cat")
        Model(monkeypatch, reply='Here.\n<macro name="krea.cat">a grey cat</macro>')
        send(plus, "@krea.cat a grey cat")
        found = snapshot(plus)
        (job_id,) = found["messages"][-1]["plus_jobs"]
        job = found["plus"]["jobs"][job_id]
        assert (job["macro"], job["state"], job["refine"], job["draft"]) == \
            ("krea.cat", "queued", False, "a grey cat")
        assert found["plus"]["busy"] is True and found["plus"]["on"] is True

    def test_what_the_model_chose_itself_waits_for_run_under_ask_first(self, plus, monkeypatch):
        macro("krea.cat")
        mc_plus.set_state(key_of(plus), ask_first=True)
        Model(monkeypatch, reply='<macro name="krea.cat">a cat</macro>')
        send(plus, "draw me a cat")
        found = snapshot(plus)
        (job_id,) = found["messages"][-1]["plus_jobs"]
        assert found["plus"]["jobs"][job_id]["state"] == "proposed"
        assert found["plus"]["ask_first"] is True

    def test_a_fixed_prompt_named_is_answered_without_the_model(self, plus, monkeypatch, chats):
        model = Model(monkeypatch)
        macro("moss.night", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "make it night"})
        send(plus, "@moss.night", attachment=png())
        assert model.requests == []
        kept = chats.load("Ada", plus.identifier)
        assert kept.messages[-1].text == '<macro name="moss.night" picture="@image.1"/>'
        found = snapshot(plus)
        (job_id,) = found["messages"][-1]["plus_jobs"]
        job = found["plus"]["jobs"][job_id]
        assert (job["state"], job["fixed"], job["prompt"]) == ("queued", True, "make it night")
        assert job["inputs"] == {"picture": "@image.1"} and job["given"] == "@image.1"

    def test_a_reply_does_not_read_its_calls_aloud(self, plus, monkeypatch):
        heard = []

        class Turn:
            id = "turn-1"

            def add_text(self, text):
                heard.append(text)

            def complete(self, whole=None):
                heard.append(("end", whole))

            def cancel(self, reason="user"):
                heard.append(("cancel", reason))

        import mc_voice_ui

        monkeypatch.setattr(mc_voice_ui, "begin_speech", lambda **kwargs: Turn())
        macro("krea.cat")
        Model(monkeypatch, reply='Sure. <macro name="krea.cat">a cat</macro> Enjoy.')
        from test_conversation_service import envelope

        outcome = service.submit(envelope("send", current(plus), payload={"text": "@krea.cat"}))
        assert ops.drain(timeout=10)
        assert outcome["speech_turn_id"] == "turn-1"
        assert "".join(item for item in heard if isinstance(item, str)) == "Sure.  Enjoy."
        assert ("end", "Sure.  Enjoy.") in heard

    def test_a_deleted_thread_forgets_its_switches_and_its_jobs(self, plus, monkeypatch):
        macro("krea.cat")
        Model(monkeypatch, reply='<macro name="krea.cat">a cat</macro>')
        send(plus, "@krea.cat")
        key = key_of(plus)
        assert jobs.for_thread(key)
        from test_conversation_service import envelope

        outcome = service.submit(envelope("delete_thread", current(plus), operation_id="op-del"))
        assert outcome["ok"], outcome
        assert mc_plus.state(key)["on"] is False and jobs.for_thread(key) == []

    def test_a_branch_is_a_conversation_plus_thread_too(self, plus, monkeypatch):
        from test_conversation_service import envelope

        mc_plus.number_pictures(key_of(plus), ["a.jpg"])
        outcome = service.submit(envelope("branch", current(plus), index=0, operation_id="op-b"))
        assert outcome["ok"], outcome
        made = store_module.Key(character="Ada",
                                thread_id=outcome["resulting_conversation"]["thread_id"])
        assert mc_plus.state(made)["on"] is True
        assert mc_plus.state(made)["pictures"] == {"a.jpg": 1}


class TestANamedMacroRunsAnywhere:
    """2026-12-09: a macro named in a thread whose switch was off made nothing, and a
    reply that did not call the macro its message named made nothing, and neither
    said so anywhere."""

    @staticmethod
    def lines(caplog) -> list:
        """What the conversation said about the reply: not a macro's saving."""
        return [line for line in (record.getMessage().split("]: ", 1)[-1]
                                  for record in caplog.records)
                if line.startswith(("Conversation+ on", "Conversation+:", "Conversation+ reply"))]

    def test_naming_a_macro_makes_a_plain_thread_conversation_plus(self, thread, monkeypatch):
        model = Model(monkeypatch, reply='Here.\n<macro name="krea.cat">a grey cat</macro>')
        macro("krea.cat", guide="Describe the fur.")
        send(thread, "@krea.cat a grey cat")
        assert "[Pictures and videos]" in model.system
        assert "Describe the fur." in model.last_user()
        found = snapshot(thread)
        assert found["plus"]["on"] is True
        (job_id,) = found["messages"][-1]["plus_jobs"]
        assert found["plus"]["jobs"][job_id]["state"] == "queued"

    def test_a_message_sent_from_conversation_plus_turns_its_thread_on(self, thread, monkeypatch):
        model = Model(monkeypatch)
        macro("krea.cat")
        send(thread, "draw me a cat", plus=True)
        assert "[Pictures and videos]" in model.system
        assert snapshot(thread)["plus"]["on"] is True

    def test_but_not_one_turned_off_by_hand(self, thread, monkeypatch):
        model = Model(monkeypatch)
        mc_plus.set_state(key_of(thread), on=False)
        send(thread, "draw me a cat", plus=True)
        assert "[Pictures and videos]" not in model.system
        assert snapshot(thread)["plus"] == {"on": False, "kept_off": True}

    def test_a_reply_written_again_to_a_message_naming_a_macro(self, chats, monkeypatch):
        # A message sent before its macro was made: Regenerate makes the macro run.
        from prompt_master.chat.history import ASSISTANT, USER
        from test_conversation_service import envelope

        older = chats.new("Ada")
        older.append(USER, "@krea.cat a cat")
        older.append(ASSISTANT, "I cannot draw.")
        chats.save(older)
        macro("krea.cat")
        model = Model(monkeypatch, reply='<macro name="krea.cat">a cat</macro>')
        outcome = service.submit(envelope("regenerate", current(older), index=1))
        assert outcome["ok"], outcome
        assert ops.drain(timeout=10)
        assert "[Pictures and videos]" in model.system
        assert snapshot(older)["plus"]["on"] is True

    def test_a_picture_sent_with_it_is_kept_whole_for_the_macro(self, thread, monkeypatch):
        Model(monkeypatch, reply='<macro name="moss.edit" picture="@image.1">darker</macro>')
        macro("moss.edit", target="img2img", family="moss", kind="edit")
        send(thread, "@moss.edit darker", attachment=png(size=(1600, 1000)))
        record = current(thread).messages[-2].image_path
        assert mc_plus.state(key_of(thread))["pictures"] == {record: 1}
        from PIL import Image

        with Image.open(mc_plus.picture_file(record)) as whole:
            assert whole.size == (1600, 1000)

    def test_the_rooms_word_is_true_or_false(self, thread):
        from test_conversation_service import envelope

        outcome = service.submit(envelope("send", current(thread),
                                          payload={"text": "x", "plus": "yes"}))
        assert outcome["ok"] is False and "plus must be true or false" in str(outcome)

    def test_a_reply_that_does_not_call_the_named_macro_calls_it_with_your_words(
            self, thread, monkeypatch, chats, caplog):
        import logging

        macro("krea.cat")
        Model(monkeypatch, reply="Here is a lovely cat for you!")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(thread, "@krea.cat a ginger cat on a mat")
        kept = chats.load("Ada", thread.identifier)
        assert kept.messages[-1].text == ('Here is a lovely cat for you!\n\n'
                                          '<macro name="krea.cat">a ginger cat on a mat</macro>')
        found = snapshot(thread)
        (job_id,) = found["messages"][-1]["plus_jobs"]
        job = found["plus"]["jobs"][job_id]
        assert (job["state"], job["refine"], job["draft"]) == ("queued", True,
                                                                "a ginger cat on a mat")
        assert job["note"].startswith("The reply did not call it")
        assert self.lines(caplog) == [
            "Conversation+ on for a thread: its message names @krea.cat",
            "Conversation+: the reply did not call @krea.cat, which your message named; it was "
            "called with your words as its draft",
            "Conversation+ reply called @krea.cat (queued)"]

    def test_a_call_written_as_a_tool_call_is_saved_as_asked(self, plus, monkeypatch, chats):
        macro("krea.cat")
        Model(monkeypatch, reply='<tool_call>{"name": "krea.cat", "arguments": '
                                 '{"prompt": "a cat"}}</tool_call>')
        send(plus, "draw a cat")
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            '<macro name="krea.cat">a cat</macro>'
        assert snapshot(plus)["messages"][-1]["plus_jobs"]

    def test_a_reply_that_calls_nothing_says_so_in_the_log(self, plus, monkeypatch, caplog):
        import logging

        Model(monkeypatch, reply="Hello!")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "hi")
        assert self.lines(caplog) == ["Conversation+ reply called no macro"]

    def test_an_ordinary_reply_is_saved_as_it_was_written(self, thread, monkeypatch, chats):
        Model(monkeypatch, reply="<macro name='x'>y")
        send(thread, "hi")
        assert chats.load("Ada", thread.identifier).messages[-1].text == "<macro name='x'>y"
        assert mc_plus.state(key_of(thread))["on"] is False


class TestTheRefineRequest:
    def test_the_thread_as_it_stands_and_one_question_never_saved(self, plus, chats, monkeypatch):
        macro("krea.cat")
        request = ops.plus_request(key_of(plus), "Write the final prompt.", 700)
        assert request.messages[-1] == {"role": "user", "content": "Write the final prompt."}
        assert request.messages[-2]["content"] == "hello to you"
        assert "[Pictures and videos]" in request.messages[0]["content"]
        # Prefilled, which is what keeps its slot from being saved over the conversation's.
        assert request.prefilled is True
        assert [message.text for message in chats.load("Ada", plus.identifier).messages] == \
            ["hello", "hello to you"]

    def test_an_empty_thread_is_no_request(self, chats):
        empty = chats.new("Ada")
        chats.save(empty)
        assert ops.plus_request(key_of(empty), "x", 10) is None
