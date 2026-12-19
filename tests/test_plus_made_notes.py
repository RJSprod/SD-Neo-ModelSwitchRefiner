"""Note what macros make (docs/28 §83, 2026-12-19).

The user, after the in-play notes: "yes build it behind the switch, default off". With
the switch on in Conversation+'s ⚙ Settings, once the last of a reply's results is in, the
character looks at the newest run of each of the reply's calls -- at most eight pictures,
one of each call in turn, no video, none it has a note of -- and writes a note of each,
asked as the thread's own next prompt with one message of pictures, never saved; the next
message carries the notes, since what the last reply made is in play. A reply that begins
stops it. Off, nothing of it runs and the read-ahead after the results is as it was.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_media
import mc_llm_picture_notes as notes
import mc_llm_sessions as sessions
import mc_plus
import mc_plus_api
import mc_plus_jobs as jobs
import mc_plus_made_notes as made
from prompt_master.chat.history import ASSISTANT, USER
from test_plus_conversation import (chats, current, key_of, plus, png, send,  # noqa: F401
                                    store, thread)

pytestmark = pytest.mark.pictures_as_shipped


@pytest.fixture(autouse=True)
def fresh():
    made.reset()
    yield
    made.reset()


def made_job(conversation, pictures=1, *, call="", finished=None, state=jobs.DONE,
             video=False, character="", thread_id=""):
    """A job as the runner leaves it: its pictures in the outputs folder, numbered in the
    thread. ``call``: the first run's id, for a run of Again. ``(job id, [numbers])``."""
    from PIL import Image

    found = key_of(conversation)
    job_id = jobs.new_id()
    root = jobs.outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(1, pictures + 1):
        Image.new("RGB", (32, 24), (index * 20, 40, 90)).save(root / f"{job_id}-{index}.png")
        records.append(f"{jobs.OUTPUT_PREFIX}{job_id}:{index}")
    numbers = mc_plus.number_pictures(found, records)
    outputs = [{"kind": "image", "number": numbers[record], "width": 32, "height": 24,
                "file": f"{job_id}-{index}.png"}
               for index, record in enumerate(records, start=1)]
    if video:
        outputs.append({"kind": "video", "number": 1, "file": f"{job_id}-v.mp4"})
    now = time.time() if finished is None else finished
    jobs._load()
    with jobs._lock:
        jobs._jobs[job_id] = {
            "id": job_id, "macro": "krea.cat", "state": state, "prompt": "a cat",
            "character": character or found.character,
            "thread_id": thread_id or found.thread_id, "created": now, "finished": now,
            "step": 1, "siblings": [call] if call else None, "outputs": outputs,
            "written": True}
    return job_id, [numbers[record] for record in records]


def replied(chats, conversation, text, calls):
    """The thread with a message of yours and a reply that called ``calls``."""
    found = chats.load("Ada", conversation.identifier)
    found.append(USER, "make me cats")
    found.append(ASSISTANT, text)
    found.extra[mc_plus.JOBS_KEY] = {mc_plus.digest(text): list(calls)}
    chats.save(found)
    return found


def lines(numbers) -> str:
    return "\n".join(f"[@image.{number} made by @krea.cat]" for number in numbers)


class Model:
    """The language model: notes for every picture it is asked about, and a reply."""

    def __init__(self, monkeypatch, answer=None, fail_first=False):
        self.asked = []
        self.answer = answer
        self.fail_first = fail_first
        monkeypatch.setattr(sessions, "conversation", self.conversation)

    def conversation(self, request, cancel):
        self.asked.append(request)
        if self.fail_first and len(self.asked) == 1:
            return iter([sessions.Event(sessions.FAILED, "response_format is not supported")])
        content = request.messages[-1].get("content")
        count = sum(1 for part in content if part.get("type") == "image_url") \
            if isinstance(content, list) else 1
        text = self.answer if self.answer is not None else json.dumps(
            {"notes": [f"note {index + 1}" for index in range(count)]})
        return iter([sessions.Event(sessions.CHUNK, text), sessions.Event(sessions.DONE, text)])


def switched_on():
    made.set_enabled(True)


class TestTheSwitch:
    def test_is_off_as_it_ships(self, plus):
        assert made.enabled() is False
        assert made.start(key_of(plus)) is False
        assert not made.running(key_of(plus))

    def test_is_one_for_every_thread_and_kept(self, plus):
        made.set_enabled(True)
        assert made.enabled() is True
        made.set_enabled(False)
        assert made.enabled() is False

    def test_its_route_answers_and_sets_it(self, plus):
        assert mc_plus_api.MADE_NOTES_ROUTE == "/model-chain/conversation/v2/plus/made-notes"
        assert mc_plus_api.MADE_NOTES_ROUTE in mc_plus_api.ROUTES
        assert mc_plus_api.made_notes() == (200, {"ok": True, "on": False, "most": 8})
        status, body = mc_plus_api.made_notes_set({"on": True})
        assert (status, body["on"]) == (200, True)
        assert made.enabled() is True
        status, body = mc_plus_api.made_notes_set({"on": "yes"})
        assert status == 400 and body["ok"] is False

    def test_turned_off_it_stops_a_pass_under_way(self, plus):
        switched_on()
        held = made._Pass(key_of(plus), None)
        made._running[("Ada", plus.identifier)] = held
        made.set_enabled(False)
        assert held.stop.is_set() and held.gave_way is False


class TestWhichPictures:
    def test_one_of_each_call_in_turn_up_to_the_most_then_in_the_thread_s_order(self):
        runs = [[("a1", 1), ("a2", 2), ("a3", 3)], [("b1", 4)], [("c1", 5), ("c2", 6)]]
        assert made.in_turn(runs, most=4) == [("a1", 1), ("a2", 2), ("b1", 4), ("c1", 5)]
        assert [number for _, number in made.in_turn(runs)] == [1, 2, 3, 4, 5, 6]

    def test_the_newest_run_of_each_call_and_no_video(self, plus):
        first, older = made_job(plus, 2, finished=100.0)
        again, newer = made_job(plus, 1, call=first, finished=200.0, video=True)
        other, theirs = made_job(plus, 1, finished=150.0)
        made_job(plus, 1, call=first, finished=300.0, state=jobs.FAILED)
        found = jobs.newest_pictures(key_of(plus), [first, other, "jffffffffffffffff"])
        assert found == [[(f"plus:{again}:1", newer[0])], [(f"plus:{other}:1", theirs[0])], []]

    def test_another_thread_s_runs_are_not_this_one_s(self, plus):
        first, _ = made_job(plus, 1, finished=100.0)
        made_job(plus, 1, call=first, finished=200.0, thread_id="elsewhere")
        found = jobs.newest_pictures(key_of(plus), [first])
        assert found == [[(f"plus:{first}:1", 1)]]

    def test_the_last_reply_s_pictures_without_those_noted_or_gone(self, plus, chats):
        first, numbers = made_job(plus, 3)
        replied(chats, plus, "Here.\n" + lines(numbers), [first])
        notes.save_note(f"plus:{first}:1", "Ada", "a cat already noted")
        (jobs.outputs_root() / f"{first}-3.png").unlink()
        assert made.to_note(key_of(plus)) == [(f"plus:{first}:2", numbers[1])]

    def test_a_picture_kept_with_findings_alone_is_still_noted(self, plus, chats):
        first, numbers = made_job(plus, 1)
        replied(chats, plus, "Here.\n" + lines(numbers), [first])
        assert notes.add_finding(f"plus:{first}:1", "Ada", "a finding", tool="deepvision",
                                 reply="r", word=f"@image.{numbers[0]}") is not None
        assert made.to_note(key_of(plus)) == [(f"plus:{first}:1", numbers[0])]

    def test_none_once_the_thread_has_gone_on(self, plus, chats):
        first, numbers = made_job(plus, 1)
        found = replied(chats, plus, "Here.\n" + lines(numbers), [first])
        found.append(USER, "and now?")
        chats.save(found)
        assert made.to_note(key_of(plus)) == []

    def test_at_most_eight(self, plus, chats):
        calls = [made_job(plus, 3)[0] for _ in range(4)]
        replied(chats, plus, "Here.", calls)
        assert len(made.to_note(key_of(plus))) == made.MAX_PICTURES == 8


class TestTheQuestion:
    def test_names_the_picture_and_asks_where_it_differs(self):
        asked = made.question(["@image.7"])
        assert asked.startswith("This is @image.7, the picture your macros made for your "
                                "last reply.")
        assert "where it differs from what its prompt asked for" in asked
        assert '{"notes": ["…"]}' in asked

    def test_names_several_in_order(self):
        asked = made.question(["@image.7", "@image.8", "@image.9"])
        assert asked.startswith("These are @image.7, @image.8 and @image.9, in that order: the "
                                "3 pictures your macros made")


class TestThePass:
    def test_the_thread_as_it_stands_and_one_message_of_pictures_never_saved(
            self, plus, chats, monkeypatch):
        first, numbers = made_job(plus, 2)
        text = "Two cats.\n" + lines(numbers)
        replied(chats, plus, text, [first])
        model = Model(monkeypatch)
        stop = sessions.Cancellation()

        assert made.note(key_of(plus), stop) == 2

        request = model.asked[-1]
        assert request.prefilled is True
        assert request.messages[-2] == {"role": "assistant", "content": text}
        content = request.messages[-1]["content"]
        assert [part["type"] for part in content] == ["image_url", "image_url", "text"]
        assert all(part["image_url"]["url"].startswith("data:image/") for part in content[:2])
        assert content[2]["text"] == made.question([f"@image.{n}" for n in numbers])
        schema = request.fields["response_format"]["json_schema"]
        assert schema["name"] == "picture_notes"
        assert schema["schema"]["properties"]["notes"]["minItems"] == 2
        assert request.temperature == ops.NOTE_TEMPERATURE
        assert notes.find(f"plus:{first}:1", "Ada")["note"] == "note 1"
        assert notes.find(f"plus:{first}:2", "Ada")["note"] == "note 2"
        # The question is never part of the thread.
        assert [message.text for message in current(plus).messages][-1] == text

    def test_the_next_message_carries_the_notes(self, plus, chats, monkeypatch):
        first, numbers = made_job(plus, 1)
        text = "A cat.\n" + lines(numbers)
        found = replied(chats, plus, text, [first])
        Model(monkeypatch)
        made.note(key_of(plus), sessions.Cancellation())
        found.append(USER, "is it ginger?")
        sent = notes.as_sent(key_of(plus), list(found.messages))
        # After the line offering what the last reply made (mc_plus_refer): it names none.
        assert sent[-1].text.startswith("[No picture is named.")
        assert f"]\n[What you noted of @image.{numbers[0]}:\nnote 1]\nis it ginger?" in sent[-1].text

    def test_asked_again_without_the_schema_when_the_server_refuses_it(
            self, plus, chats, monkeypatch):
        first, numbers = made_job(plus, 1)
        replied(chats, plus, "A cat.\n" + lines(numbers), [first])
        model = Model(monkeypatch, fail_first=True)
        assert made.note(key_of(plus), sessions.Cancellation()) == 1
        assert model.asked[0].fields and model.asked[1].fields == {}

    def test_nothing_while_a_reply_is_being_written(self, plus, chats, monkeypatch):
        first, numbers = made_job(plus, 1)
        replied(chats, plus, "A cat.\n" + lines(numbers), [first])
        model = Model(monkeypatch)
        monkeypatch.setattr(ops, "for_conversation", lambda key: object())
        assert made.note(key_of(plus), sessions.Cancellation()) == 0
        assert model.asked == []

    def test_an_answer_it_cannot_read_keeps_nothing(self, plus, chats, monkeypatch):
        first, numbers = made_job(plus, 1)
        replied(chats, plus, "A cat.\n" + lines(numbers), [first])
        Model(monkeypatch, answer='{"notes": [""]}')
        assert made.note(key_of(plus), sessions.Cancellation()) == 0
        assert notes.find(f"plus:{first}:1", "Ada") is None


class TestItGivesWay:
    def test_a_reply_that_begins_stops_it_and_nothing_is_kept(self, plus, chats, monkeypatch):
        switched_on()
        first, numbers = made_job(plus, 1)
        replied(chats, plus, "A cat.\n" + lines(numbers), [first])
        asked = threading.Event()
        after = []

        def slow(request, cancel):
            asked.set()
            while not cancel.is_set():
                time.sleep(0.01)
            yield sessions.Event(sessions.CANCELLED, "")

        monkeypatch.setattr(sessions, "conversation", slow)
        assert made.start(key_of(plus), then=lambda: after.append("read ahead")) is True
        assert asked.wait(5)
        made.give_way()
        deadline = time.monotonic() + 5
        while made.running(key_of(plus)) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not made.running(key_of(plus))
        assert notes.find(f"plus:{first}:1", "Ada") is None
        # The message that made it give way reads the thread itself.
        assert after == []

    def test_a_reply_accepted_asks_it_to(self, plus, monkeypatch):
        gave = []
        monkeypatch.setattr(made, "give_way", lambda: gave.append(True))
        monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter(
            [sessions.Event(sessions.CHUNK, "Hi."), sessions.Event(sessions.DONE, "Hi.")]))
        send(plus, "hello again")
        assert gave == [True]

    def test_finished_it_reads_the_thread_ahead(self, plus, chats, monkeypatch):
        switched_on()
        first, numbers = made_job(plus, 1)
        replied(chats, plus, "A cat.\n" + lines(numbers), [first])
        Model(monkeypatch)
        after = threading.Event()
        assert made.start(key_of(plus), then=after.set) is True
        assert after.wait(5)
        assert notes.find(f"plus:{first}:1", "Ada")["note"] == "note 1"

    def test_results_that_come_while_it_runs_are_looked_at_by_it(self, plus):
        switched_on()
        held = made._Pass(key_of(plus), None)
        made._running[("Ada", plus.identifier)] = held
        later = []
        assert made.start(key_of(plus), then=lambda: later.append(1)) is True
        assert held.again is True and held.then is not None


class TestAfterTheResults:
    def test_off_the_thread_is_read_ahead_at_once(self, plus, monkeypatch):
        read = []
        monkeypatch.setattr(jobs, "_read_ahead", lambda key: read.append(key))
        jobs._after_results(key_of(plus))
        assert read == [key_of(plus)]

    def test_on_the_notes_come_first_and_the_read_ahead_after_them(self, plus, monkeypatch):
        switched_on()
        started = []
        read = []
        monkeypatch.setattr(jobs, "_read_ahead", lambda key: read.append(key))
        monkeypatch.setattr(made, "start", lambda key, then=None: started.append(then) or True)
        jobs._after_results(key_of(plus))
        assert read == [] and len(started) == 1
        started[0]()
        assert read == [key_of(plus)]


def test_a_made_picture_is_read_at_setup_s_detail(plus, monkeypatch):
    import mc_llm_vision

    first, _ = made_job(plus, 1)
    asked = []
    monkeypatch.setattr(mc_llm_vision, "picture_detail", lambda: asked.append(1) or "high")
    url = made.picture_url(f"plus:{first}:1")
    assert url.startswith("data:image/") and asked
    assert made.picture_url("plus:jffffffffffffffff:1") == ""


def test_records_of_a_number_find_the_note_under_its_output(plus, chats, monkeypatch):
    """The note is kept under the output's record; a later message names the picture by
    its number, and its records are where the note is looked for."""
    first, numbers = made_job(plus, 1)
    replied(chats, plus, "A cat.\n" + lines(numbers), [first])
    Model(monkeypatch)
    made.note(key_of(plus), sessions.Cancellation())
    records = mc_llm_media.records_of(key_of(plus), mc_llm_media.IMAGE, numbers[0])
    assert notes.entry_of(records, "Ada")["note"] == "note 1"
