"""Conversation+ in the conversation itself: what the model is sent, what a reply leaves.

The real conversation service, store and prompt builder; ``mc_llm_sessions.conversation``
is the only thing replaced, by a list of events that records the request it was handed.
The jobs' lanes are not started: what a reply makes is read off the jobs it left.
"""

from __future__ import annotations

from mc_plus import logged as TAG  # a macro as a log line names it

import io
import re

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


def reference_macro():
    """A macro of MiniMax H3's Ref2VA model, which works from a reference picture."""
    return macros.create(target="wangp", family="minimax_h3", kind="ref_video", name="mini.ref",
                         settings={"target": "ref2va", "snapshot": {"settings": {"prompt": "x"}}})


def last_job(conversation):
    found = snapshot(conversation)
    return found["plus"]["jobs"][found["messages"][-1]["plus_jobs"][-1]]


NOTE_ASKED = "Write down what you saw in "


def _text_of(message) -> str:
    content = message.get("content") if isinstance(message, dict) else ""
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content
                         if isinstance(part, dict) and part.get("type") == "text")
    return str(content or "")


class Model:
    """The model: what it is asked, and the reply it gives. The check Conversation+
    asks after a reply that called nothing (``mc_plus.check_question``) is answered
    with ``check`` and kept apart, in ``checks``; the note question asked after a reply
    to a message with pictures (``mc_llm_picture_notes.note_question``, every
    Conversation+ thread since 2026-12-19) is answered with the reply and kept apart,
    in ``notes``: ``requests`` are the replies."""

    def __init__(self, monkeypatch, reply="A reply.", check='{"make": false}'):
        self.requests = []
        self.checks = []
        self.notes = []
        self.reply = reply
        self.check = check
        monkeypatch.setattr(sessions, "conversation", self.conversation)

    def conversation(self, request, cancel):
        last = request.messages[-1] if request.messages else {}
        asked = last.get("role") == "user" and str(last.get("content") or "").startswith(
            mc_plus.CHECK_MARK)
        noted = (not asked and last.get("role") == "user"
                 and _text_of(last).startswith(NOTE_ASKED))
        (self.checks if asked else self.notes if noted else self.requests).append(request)
        if asked and callable(self.check):
            # A check that fails, stalls or waits: the test's own events.
            yield from self.check(request, cancel)
            return
        answer = self.check if asked else self.reply
        if not asked and not noted and getattr(request, "prefilled", False) \
                and last.get("role") == "assistant":
            # Written on from its own words, as llama-server writes on from a prefill: a
            # reply stopped where a chosen macro's call opened goes on after the guide.
            answer = rest_of(answer, str(last.get("content") or ""))
        yield sessions.Event(sessions.CHUNK, answer)
        yield sessions.Event(sessions.DONE, answer)

    @property
    def system(self):
        return self.requests[-1].messages[0]["content"]

    def last_user(self):
        message = [item for item in self.requests[-1].messages if item["role"] == "user"][-1]
        content = message["content"]
        if isinstance(content, list):
            return "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
        return content


GUIDE_ON_WIRE = re.compile(r'<guide of="@[^"\n]*">\n' + re.escape(mc_plus.GUIDE_SAID)
                           + r'[\s\S]*?</guide>\n\n(?=<macro)')
"""A chosen macro's guide as a reply's wire has it, before its call
(``mc_llm_conversation_ops._with_lookups``)."""


def rest_of(reply: str, written: str) -> str:
    """What of ``reply`` comes after ``written``, the reply so far on its wire: its words,
    with the guide of each macro it chose before that macro's call, which the model reads
    and never wrote; the whole reply when nothing of it is written."""
    words, at = "", 0
    for match in GUIDE_ON_WIRE.finditer(written):
        words += written[at:match.start()]
        # The line a guide was put on after words that did not end one.
        if not reply.startswith(words) and words.endswith("\n") and reply.startswith(words[:-1]):
            words = words[:-1]
        at = match.end()
    words += written[at:]
    if words and reply.startswith(words):
        return reply[len(words):]
    for size in range(len(reply), 0, -1):
        if written.endswith(reply[:size]):
            return reply[size:]
    return reply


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


def run(action, conversation, *, index=None, payload=None, operation_id="op-1"):
    from test_conversation_service import envelope

    outcome = service.submit(envelope(action, conversation, index=index,
                                      payload=payload, operation_id=operation_id))
    assert outcome["ok"], outcome
    assert ops.drain(timeout=10), "a reply did not finish on its own thread"
    return outcome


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
        assert '- @krea.cat: new image, Krea 2, "Cats"' in system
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

    def test_every_call_a_reply_writes_becomes_a_job(self, plus, monkeypatch):
        # 2026-12-11: "I told the LLM to create me 5 images of a dog in different
        # environments, but it ran the image creation only for 4?" Every call runs.
        macro("krea.dog")
        places = ["a beach", "a forest", "a city at night", "the snow", "a desert", "a kitchen"]
        Model(monkeypatch, reply="Here they are.\n" + "\n".join(
            f'<macro name="krea.dog">a dog on {place}</macro>' for place in places))
        send(plus, "Make me 6 images of a dog in different environments")
        found = snapshot(plus)
        made = found["messages"][-1]["plus_jobs"]
        assert [found["plus"]["jobs"][job]["draft"] for job in made] == [
            f"a dog on {place}" for place in places]

    def test_a_reply_written_again_runs_its_macros_again(self, plus, monkeypatch):
        # Retry (2026-12-11: "retry an LLM message"): the newest reply is written again
        # in place, the one it replaced kept as a version with its own cards.
        macro("krea.cat")
        model = Model(monkeypatch, reply='Here.\n<macro name="krea.cat">a grey cat</macro>')
        send(plus, "@krea.cat a grey cat")
        (first,) = snapshot(plus)["messages"][-1]["plus_jobs"]
        model.reply = 'Again.\n<macro name="krea.cat">a black cat</macro>'

        run("regenerate", current(plus), index=len(current(plus).messages) - 1,
            operation_id="op-again")

        found = snapshot(plus)
        reply = found["messages"][-1]
        assert reply["active"] == 1 and len(reply["versions"]) == 2
        (second,) = reply["plus_jobs"]
        assert second != first
        assert found["plus"]["jobs"][second]["draft"] == "a black cat"
        kept = mc_plus.kept_jobs(current(plus))
        assert kept[mc_plus.digest(reply["versions"][0])] == [first]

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

    def test_three_edits_of_your_picture_run_as_written_and_all_edit_it(self, plus, monkeypatch):
        # 2026-12-14: "I asked the model to create 3 images from one input image ... only
        # the image i provided in the prompt should be input image for all 3 generations",
        # and no pass of the model between them.
        macro("krea.fokima", target="img2img", family="krea2", kind="edit")
        Model(monkeypatch, reply=('<macro name="krea.fokima" picture="@image.1">in snow</macro>\n'
                                  '<macro name="krea.fokima" picture="@output.last">at sea</macro>\n'
                                  '<macro name="krea.fokima" picture="@step.2">in a city</macro>'))
        send(plus, "three variants of this", attachment=png())
        found = snapshot(plus)
        ids = found["messages"][-1]["plus_jobs"]
        jobs = [found["plus"]["jobs"][job_id] for job_id in ids]
        assert [job["inputs"] for job in jobs] == [{"picture": "@image.1"}] * 3
        assert [job["refine"] for job in jobs] == [False, False, False]
        assert [job["draft"] for job in jobs] == ["in snow", "at sea", "in a city"]

    def test_a_video_of_a_reference_picture_takes_a_frame_only_when_you_ask(self, plus, monkeypatch):
        """2026-12-23: "if i just pass one image and don't declare ... the model should know
        to choose the most relevant single image as a reference. BUT ... make image 2 the
        last image"."""
        reference_macro()
        Model(monkeypatch, reply='<macro name="mini.ref" first="@image.1">she dances</macro>')
        send(plus, "make a video of her", attachment=png())
        # The model gave it a place you never spoke of: saved, and run, as the reference.
        assert last_job(plus)["inputs"] == {"picture": "@image.1"}
        assert snapshot(plus)["messages"][-1]["text"].startswith('<macro name="mini.ref" picture="@image.1">')
        Model(monkeypatch, reply='<macro name="mini.ref" picture="@image.1" last="@image.2">she '
                                 'dances</macro>')
        send(plus, "use her as the reference and end on this one", operation_id="op-2",
             attachment=png((20, 30, 200)))
        assert last_job(plus)["inputs"]["last"] == "@image.2"

    def test_a_size_you_named_no_shape_for_is_only_a_reference_to_videos_pixels(self, plus, monkeypatch):
        """2026-12-26: "i want our reference macro to use first reference image as output
        dimensions": a size the model writes by itself makes no square of it."""
        import mc_plus_jobs

        macros.create(target="wangp", family="minimax_h3", kind="ref_video", name="mini.ref",
                      settings={"target": "ref2va", "snapshot": {"settings": {"resolution": "832x480"}}},
                      sheet=macros.wangp_sheet({"resolution": "832x480"}))
        Model(monkeypatch, reply='<macro name="mini.ref" picture="@image.1" size="640x640">she '
                                 'dances</macro>')
        send(plus, "make a video of her", attachment=png())
        assert mc_plus_jobs._jobs[last_job(plus)["id"]]["size_area"] is True
        send(plus, "now a square one", operation_id="op-2")
        assert mc_plus_jobs._jobs[last_job(plus)["id"]]["size_area"] is False

    def test_the_pictures_a_reply_answers_are_its_messages_first_to_last(self, plus):
        from prompt_master.chat.history import Message

        key = key_of(plus)
        older = Message(role="user", image_path="kept/a.png")
        mine = Message(role="user", image_path="kept/b.png")
        mine.more_images = [{"path": "kept/c.png", "name": "c.png"}]
        found = ops._your_pictures(key, [older, Message(role="assistant"), mine])
        numbers = mc_plus.number_pictures(key, ["kept/b.png", "kept/c.png"])
        assert found == ["@image.%d" % numbers["kept/b.png"], "@image.%d" % numbers["kept/c.png"]]
        # A message with no picture of its own gives none, whatever came before it.
        assert ops._your_pictures(key, [mine, Message(role="user")]) == []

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

    def test_naming_a_macro_in_a_plain_thread_runs_nothing(self, thread, monkeypatch):
        """Until 2026-12-15 naming a macro made a plain thread Conversation+; since then
        @ names are Conversation+'s alone ("That @ symbol to open up a tool is intended to
        only be used in the conversation+ mode"): the name is a word."""
        model = Model(monkeypatch, reply="A grey cat, then.")
        macro("krea.cat", guide="Describe the fur.")
        send(thread, "@krea.cat a grey cat")
        assert "[Pictures and videos]" not in model.system
        assert "Describe the fur." not in model.last_user()
        found = snapshot(thread)
        assert found["plus"]["on"] is False
        assert not found["messages"][-1].get("plus_jobs")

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
        mc_plus.set_state(key_of(older), on=True)  # a Conversation+ thread (2026-12-15)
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
            send(thread, "@krea.cat a ginger cat on a mat", plus=True)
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
            "Conversation+ on for a thread: its message was sent from Conversation+",
            f"Conversation+: the reply did not call @{TAG('krea.cat')}, which your message named; it was "
            "called with your words as its draft",
            f"Conversation+ reply called @{TAG('krea.cat')} (queued)"]

    def test_a_call_written_as_a_tool_call_is_saved_as_asked(self, plus, monkeypatch, chats):
        macro("krea.cat")
        Model(monkeypatch, reply='<tool_call>{"name": "krea.cat", "arguments": '
                                 '{"prompt": "a cat"}}</tool_call>')
        send(plus, "draw a cat")
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            '<macro name="krea.cat">a cat</macro>'
        assert snapshot(plus)["messages"][-1]["plus_jobs"]

    def test_a_setting_the_model_sets_on_its_own_runs_as_the_macro_has_it(self, plus, monkeypatch,
                                                                         chats, caplog):
        # 2026-12-09: a MOSS macro's call ran at 20 steps where its snapshot said 12, and
        # the user had ticked nothing: "it should not be changing these values".
        import logging

        macro("moss.image", family="moss",
              sheet=[{"key": "steps", "name": "Steps", "value": 12, "type": "int", "at": 2}])
        model = Model(monkeypatch, reply='Here.\n<macro name="moss.image" steps="20">a fox</macro>')
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "@moss.image a fox in the snow")
        # Told nothing of settings, the model is told a call carries a setting only where
        # the macro's reference says it may.
        assert "steps=" not in model.system and "a call carries its name, its prompt and its " \
            "pictures, and a setting only where the macro's reference says you may change it" \
            in model.system
        # The reply is kept without it, so the model never reads back a change that did not run.
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Here.\n<macro name="moss.image">a fox</macro>'
        found = snapshot(plus)
        (job_id,) = found["messages"][-1]["plus_jobs"]
        job = found["plus"]["jobs"][job_id]
        assert job["changes"] == {}
        assert job["note"] == "@moss.image does not let the model change steps: it ran as the macro has it."
        assert self.lines(caplog)[-2:] == [
            f"Conversation+: the call of @{TAG('moss.image')} set steps, which the macro does not let the "
            "model change: left out, it runs as the macro has it",
            f"Conversation+ reply called @{TAG('moss.image')} (queued)"]

    def test_a_reply_that_calls_nothing_says_so_in_the_log(self, plus, monkeypatch, caplog):
        import logging

        Model(monkeypatch, reply="Hello!")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "hi")
        assert self.lines(caplog) == [
            "Conversation+ reply called no macro",
            "Conversation+: the model is asked whether your message asked for something to "
            "be made",
            "Conversation+: asked again, the model said your message asks for nothing to be "
            "made"]

    def test_an_ordinary_reply_is_saved_as_it_was_written(self, thread, monkeypatch, chats):
        Model(monkeypatch, reply="<macro name='x'>y")
        send(thread, "hi")
        assert chats.load("Ada", thread.identifier).messages[-1].text == "<macro name='x'>y"
        assert mc_plus.state(key_of(thread))["on"] is False


CHOSEN = '{"make": true, "macro": "moss.image", "prompt": "a mossy stone garden"}'


def waits_for_stop(asked=None):
    """A check that answers nothing until it is cancelled."""
    import time

    def check(request, cancel):
        if asked is not None:
            asked.set()
        while not cancel.is_set():
            time.sleep(0.01)
        yield sessions.Event(sessions.CANCELLED, "")

    return check


class TestTheCheck:
    """2026-12-09, the user's second run: asked in plain words for a picture, the model
    said twice that it was making one and wrote no call, and nothing was made and nothing
    said why. A reply that calls nothing, where the choice was the model's, is followed
    by one question of its own (``mc_plus.check_question``)."""

    lines = staticmethod(TestANamedMacroRunsAnywhere.lines)

    def test_the_macro_the_model_chooses_when_asked_is_called_at_the_replys_end(
            self, plus, monkeypatch, chats, caplog):
        import logging

        macro("moss.image", family="moss")
        model = Model(monkeypatch, reply="Creating a mossy garden for you now!", check=CHOSEN)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "make me a picture of a garden with moss")
        assert chats.load("Ada", plus.identifier).messages[-1].text == (
            'Creating a mossy garden for you now!\n\n'
            '<macro name="moss.image">a mossy stone garden</macro>')
        found = snapshot(plus)
        (job_id,) = found["messages"][-1]["plus_jobs"]
        job = found["plus"]["jobs"][job_id]
        assert (job["macro"], job["state"], job["refine"], job["chosen"], job["draft"]) == \
            ("moss.image", "queued", True, True, "a mossy stone garden")
        assert job["note"] == "The reply called no macro, so the model was asked again and chose it."
        assert "plus_note" not in found["messages"][-1]
        assert self.lines(caplog) == [
            "Conversation+ reply called no macro",
            "Conversation+: the model is asked whether your message asked for something to "
            "be made",
            f"Conversation+: asked again, the model chose @{TAG('moss.image')}; its call was added to "
            "the reply",
            f"Conversation+ reply called @{TAG('moss.image')} (queued)"]
        assert (len(model.requests), len(model.checks)) == (1, 1)

    def test_under_ask_first_the_models_choice_waits_for_run(self, plus, monkeypatch):
        macro("moss.image", family="moss")
        mc_plus.set_state(key_of(plus), ask_first=True)
        Model(monkeypatch, reply="On it!", check=CHOSEN)
        send(plus, "a garden with moss")
        found = snapshot(plus)
        (job_id,) = found["messages"][-1]["plus_jobs"]
        assert found["plus"]["jobs"][job_id]["state"] == "proposed"

    def test_the_question_goes_after_the_reply_on_the_wire_it_was_written_from(
            self, plus, monkeypatch):
        macro("moss.image", family="moss")
        model = Model(monkeypatch, reply="A garden, coming up.")
        send(plus, "a garden with moss")
        (reply,), (asked,) = model.requests, model.checks
        assert asked.messages[:-2] == reply.messages
        assert asked.messages[-2:] == [
            {"role": "assistant", "content": "A garden, coming up."},
            {"role": "user", "content": mc_plus.check_question()}]
        assert asked.fields == mc_plus.check_format()
        schema = asked.fields["response_format"]["json_schema"]["schema"]
        assert schema["anyOf"][1]["properties"]["macro"]["enum"] == ["moss.image"]
        # Read from the conversation's cache and never saved over it; no thinking,
        # and nothing of the thread's sampling.
        assert asked.conversation and asked.conversation == reply.conversation
        assert (asked.prefilled, asked.thinking, asked.sampling, asked.injection) == \
            (True, {}, {}, ())
        assert (asked.max_tokens, asked.temperature) == (mc_plus.CHECK_TOKENS,
                                                         ops.CHECK_TEMPERATURE)
        assert [message.text for message in current(plus).messages][-1] == "A garden, coming up."

    def test_a_reply_begun_on_the_wire_is_asked_after_whole(self, plus, monkeypatch):
        import mc_llm_start_with

        mc_llm_start_with.write("Ada", plus.identifier, "The garden is")
        model = Model(monkeypatch, reply=" ready.")
        send(plus, "a garden")
        (reply,), (asked,) = model.requests, model.checks
        assert reply.messages[-1]["role"] == "assistant"
        assert asked.messages[:-2] == reply.messages[:-1]
        assert asked.messages[-2] == {"role": "assistant", "content": "The garden is ready."}

    def test_a_message_that_asks_for_nothing_is_left_as_it_was(self, plus, monkeypatch, chats):
        macro("moss.image", family="moss")
        Model(monkeypatch, reply="Hello to you!", check='{"make": false}')
        send(plus, "how are you?")
        assert chats.load("Ada", plus.identifier).messages[-1].text == "Hello to you!"
        last = snapshot(plus)["messages"][-1]
        assert "plus_jobs" not in last and "plus_note" not in last

    def test_something_no_macro_makes_is_said_where_its_card_would_be(
            self, plus, monkeypatch, chats, caplog):
        import logging

        macro("moss.image", family="moss")
        Model(monkeypatch, reply="Here is your video!", check='{"make": true, "fits": false}')
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "a video of a waterfall")
        assert chats.load("Ada", plus.identifier).messages[-1].text == "Here is your video!"
        last = snapshot(plus)["messages"][-1]
        assert last["plus_note"] == ops.NONE_FITS and "plus_jobs" not in last
        assert self.lines(caplog)[-1] == ("Conversation+: asked again, the model said none of "
                                          "your macros makes what your message asks for")

    def test_its_words_are_the_draft_when_the_answer_gives_none(self, plus, monkeypatch, chats):
        macro("moss.image", family="moss")
        Model(monkeypatch, reply="Sure!", check='{"make": true, "macro": "moss.image"}')
        send(plus, "a garden with moss")
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Sure!\n\n<macro name="moss.image">a garden with moss</macro>'

    def test_a_picture_the_answer_names_goes_to_the_macro(self, plus, monkeypatch, chats):
        macro("moss.edit", target="img2img", family="moss", kind="edit")
        macro("ltx.go", target="wangp", family="ltx23", kind="frame_video")
        Model(monkeypatch, reply="Darker it is.",
              check='{"make": true, "macro": "moss.edit", "prompt": "darker", '
                    '"picture": "@image.1"}')
        send(plus, "make this darker", attachment=png())
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Darker it is.\n\n<macro name="moss.edit" picture="@image.1">darker</macro>'
        Model(monkeypatch, reply="Rolling.",
              check='{"make": true, "macro": "ltx.go", "prompt": "it moves", '
                    '"picture": "@image.1"}')
        send(plus, "now animate it", operation_id="op-2")
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Rolling.\n\n<macro name="ltx.go" first="@image.1">it moves</macro>'
        # A macro that makes a new picture takes none.
        macro("moss.image", family="moss")
        Model(monkeypatch, reply="Fresh.",
              check='{"make": true, "macro": "moss.image", "prompt": "a fox", '
                    '"picture": "@image.1"}')
        send(plus, "a new one", operation_id="op-3")
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Fresh.\n\n<macro name="moss.image">a fox</macro>'

    def test_a_frame_the_answer_names_goes_to_a_reference_to_video(self, plus, monkeypatch, chats):
        reference_macro()
        answer = ('{"make": true, "macro": "mini.ref", "prompt": "she dances", '
                  '"picture": "@image.1", "last": "@image.1"}')
        Model(monkeypatch, reply="Rolling.", check=answer)
        send(plus, "a video of her that ends on this", attachment=png())
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Rolling.\n\n<macro name="mini.ref" picture="@image.1" last="@image.1">she dances</macro>'

    def test_and_not_when_you_spoke_of_none(self, plus, monkeypatch, chats):
        reference_macro()
        Model(monkeypatch, reply="Rolling.",
              check='{"make": true, "macro": "mini.ref", "prompt": "she dances", '
                    '"picture": "@image.1", "last": "@image.1"}')
        send(plus, "a video of her", attachment=png())
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Rolling.\n\n<macro name="mini.ref" picture="@image.1">she dances</macro>'

    def test_a_fixed_prompt_chosen_is_called_with_its_own(self, plus, monkeypatch, chats):
        macro("moss.night", target="img2img", family="moss", kind="edit",
              prompt={"mode": "fixed", "text": "make it night"})
        Model(monkeypatch, reply="Night falls.",
              check='{"make": true, "macro": "moss.night", "prompt": "night please", '
                    '"picture": "@image.1"}')
        send(plus, "make it night", attachment=png())
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Night falls.\n\n<macro name="moss.night" picture="@image.1"/>'

    def test_the_check_may_choose_no_reference(self, plus, monkeypatch, chats):
        # 2026-12-23: "tell the model there is no image, or prompt only so it knows".
        reference_macro()
        Model(monkeypatch, "Making it now.",
              '{"make": true, "macro": "mini.ref", "prompt": "a dog runs", "picture": "none"}')
        send(plus, "a video of a dog running, prompt only")
        assert last_job(plus)["inputs"] == {"picture": "none"}

    def test_a_stopped_reply_is_not_followed_by_the_check(self, plus, monkeypatch, chats):
        asked = []

        def conversation(request, cancel):
            asked.append(request)
            yield sessions.Event(sessions.CHUNK, "Making a")
            yield sessions.Event(sessions.CANCELLED, "Making a")

        monkeypatch.setattr(sessions, "conversation", conversation)
        macro("moss.image", family="moss")
        send(plus, "a fox")
        assert len(asked) == 1
        assert chats.load("Ada", plus.identifier).messages[-1].text == "Making a"

    def test_an_answer_that_cannot_be_read_says_so(self, plus, monkeypatch, chats, caplog):
        import logging

        Model(monkeypatch, reply="Done!", check="Yes, I made it.")
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "a fox")
        assert chats.load("Ada", plus.identifier).messages[-1].text == "Done!"
        assert snapshot(plus)["messages"][-1]["plus_note"] == (
            "Nothing was made: the reply called no macro, and the model's answer to whether "
            "it should have could not be read.")
        assert [record.levelname for record in caplog.records
                if "could not be read" in record.getMessage()] == ["WARNING"]

    def test_a_server_that_refuses_the_schema_is_asked_again_without_it(
            self, plus, monkeypatch, chats, caplog):
        import logging

        macro("moss.image", family="moss")

        def refuses_the_schema(request, cancel):
            if request.fields:
                yield sessions.Event(sessions.FAILED, "Server error '400 Bad Request'")
                return
            yield sessions.Event(sessions.DONE, CHOSEN)

        model = Model(monkeypatch, reply="On it!", check=refuses_the_schema)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "a garden with moss")
        assert [bool(asked.fields) for asked in model.checks] == [True, False]
        assert chats.load("Ada", plus.identifier).messages[-1].text.endswith(
            '<macro name="moss.image">a mossy stone garden</macro>')
        assert ("Conversation+: the check was refused with its schema (Server error '400 Bad "
                "Request'); it is asked again without one") in self.lines(caplog)

    def test_a_check_that_fails_twice_says_so(self, plus, monkeypatch, chats, caplog):
        import logging

        def fails(request, cancel):
            yield sessions.Event(sessions.FAILED, "the server went away")

        model = Model(monkeypatch, reply="On it!", check=fails)
        with caplog.at_level(logging.INFO, logger="model_chain"):
            send(plus, "a fox")
        assert len(model.checks) == 2
        assert chats.load("Ada", plus.identifier).messages[-1].text == "On it!"
        assert snapshot(plus)["messages"][-1]["plus_note"] == (
            "Nothing was made: the reply called no macro, and asking the model whether it "
            "should have did not work (the model failed).")
        assert [record.getMessage().split("]: ", 1)[-1] for record in caplog.records
                if record.levelname == "WARNING"] == [
            "Conversation+ could not ask the model whether your message asked for something "
            "to be made (the server went away); nothing was made"]

    def test_a_check_that_takes_too_long_is_given_up_and_said(self, plus, monkeypatch, chats):
        monkeypatch.setattr(ops, "CHECK_LIMIT_SECONDS", 0.3)
        model = Model(monkeypatch, reply="On it!", check=waits_for_stop())
        send(plus, "a fox")
        assert len(model.checks) == 1
        assert chats.load("Ada", plus.identifier).messages[-1].text == "On it!"
        assert snapshot(plus)["messages"][-1]["plus_note"] == (
            "Nothing was made: the reply called no macro, and asking the model whether it "
            "should have did not work (it took too long).")

    def test_stop_ends_the_check_and_the_reply_is_saved_as_it_was(self, plus, monkeypatch, chats):
        import threading

        from test_conversation_service import envelope

        asked = threading.Event()
        model = Model(monkeypatch, reply="On it!", check=waits_for_stop(asked))
        outcome = service.submit(envelope("send", current(plus), payload={"text": "a fox"}))
        assert outcome["ok"], outcome
        assert asked.wait(5), "the check was never asked"
        assert ops.stop(outcome["operation_id"]) is True
        assert ops.drain(timeout=10)
        assert len(model.checks) == 1
        assert chats.load("Ada", plus.identifier).messages[-1].text == "On it!"
        last = snapshot(plus)["messages"][-1]
        assert "plus_note" not in last and "plus_jobs" not in last

    def test_the_status_line_says_what_is_waited_for(self, plus, monkeypatch):
        said = []
        advance = ops._advance

        def told(operation, phase, *rest, **named):
            said.append((phase, named.get("status", rest[0] if rest else "")))
            return advance(operation, phase, *rest, **named)

        monkeypatch.setattr(ops, "_advance", told)
        Model(monkeypatch, reply="Hello!")
        send(plus, "hello")
        assert (ops.SAVING, "Checking whether to make something…") in said

    def test_no_question_where_the_choice_was_not_the_models(self, plus, monkeypatch, chats):
        macro("moss.image", family="moss")
        model = Model(monkeypatch, reply="Sure!", check=CHOSEN)
        send(plus, "@moss.image a fox")  # named: called with your words
        send(plus, "another", operation_id="op-2")
        assert len(model.checks) == 1  # plain words: asked
        model.reply = '<macro name="moss.image">a cat</macro>'
        send(plus, "a cat", operation_id="op-3")  # called: nothing to ask
        mc_plus.set_state(key_of(plus), pin="moss.image")
        model.reply = "Sure!"
        send(plus, "a dog", operation_id="op-4")  # pinned: called with your words
        assert len(model.checks) == 1
        assert chats.load("Ada", plus.identifier).messages[-1].text == \
            'Sure!\n\n<macro name="moss.image">a dog</macro>'

    def test_nor_for_a_continued_reply_or_a_thread_that_is_not_conversation_plus(
            self, plus, thread, chats, monkeypatch):
        model = Model(monkeypatch, reply=" and more.")
        run("continue", current(plus), index=1)
        assert len(model.requests) == 1 and model.checks == []
        other = chats.new("Ada")
        chats.save(other)
        send(other, "a fox", operation_id="op-2")
        assert len(model.requests) == 2 and model.checks == []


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
