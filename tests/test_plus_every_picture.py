"""The strip over Conversation+'s composer and the Gallery hold every picture of a thread
and its branches, and Go to message goes to the branch one was made in (docs/28 §124).

The user, 2026-12-29: "The gallery strip and gallery in conversation+ need to contain every
image created in that thread, regardless if it was internally branched through retry / send
again"; "jump me straight to the thread it was created in even if sub branched"; "in a long
conversation, the last image in a reply is not in the gallery strip as the last image".

The real conversation service, store and jobs; the model and Forge are stand-ins.
"""

from __future__ import annotations

import itertools

import pytest

import mc_llm_conversation_service as service
import mc_llm_media as media
import mc_plus
import mc_plus_api
import mc_plus_jobs as jobs
from test_conversation_service import envelope
from test_plus_conversation import Model, chats, macro, plus, send, store, thread  # noqa: F401
from test_plus_tree import command, edited, key, read


@pytest.fixture
def talked(plus, monkeypatch):  # noqa: F811
    """A thread every reply of which calls a macro once."""
    macro("krea.cat")
    number = itertools.count(1)

    class Many(Model):
        def conversation(self, request, cancel):
            self.reply = f'Reply {next(number)}.\n<macro name="krea.cat">a cat, {next(number)}</macro>'
            yield from Model.conversation(self, request, cancel)

    Many(monkeypatch)
    return plus.identifier


clock = itertools.count(1)


def made(job, count=1):
    """What ``job`` made, as a lane keeps it."""
    records = [f"plus:{job['id']}:{index}" for index in range(1, count + 1)]
    numbers = mc_plus.number_pictures(key(job["thread_id"]), records)
    job["outputs"] = [{"kind": "image", "number": numbers[record], "file": record.replace(":", "-") + ".png"}
                      for record in records]
    job["created"] = float(next(clock))
    with jobs._lock:
        jobs._end_locked(job, jobs.DONE)


def finish(count=1):
    """Every job not over made ``count`` pictures; the ids, in the order made."""
    ended = [job for job in jobs._jobs.values() if job["state"] not in jobs.OVER]
    for job in ended:
        made(job, count)
    return [job["id"] for job in ended]


def said(thread_id, words, operation):
    return send(type("T", (), {"character": "Ada", "identifier": thread_id}), words, operation)


def strip(thread_id):
    return [(item["url"].split("/")[-2], item) for group in media.strip(key(thread_id))
            for item in group["items"]]


def ids(thread_id):
    return [job_id for job_id, _ in strip(thread_id)]


def gallery():
    return {item["url"].split("/")[-2]: item for group in media.gallery("Ada") for item in group["items"]}


def shown_last(thread_id):
    """The job of the last picture of the last reply on screen."""
    conversation = read(thread_id)
    reply = conversation.messages[-1]
    return mc_plus.reply_jobs(conversation)[mc_plus.digest(reply.text)][-1]


class TestEveryPicture:
    def test_a_retry_a_resend_and_an_earlier_retry_all_show_from_every_branch(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat one", "op-1")
        send(plus, "@krea.cat two", "op-2")
        everything = finish()
        end = len(read(talked).messages) - 1
        command("regenerate", talked, end)
        everything += finish()
        again = edited(talked, end - 1, "@krea.cat two, bigger")
        everything += finish()
        earlier = edited(again, 2, "@krea.cat one, bigger")
        everything += finish()
        retried = command("regenerate", talked, 3)
        everything += finish()
        assert len({talked, again, earlier, retried}) == 4 and len(everything) == 6
        for thread_id in (talked, again, earlier, retried):
            assert sorted(ids(thread_id)) == sorted(everything)
            assert ids(thread_id)[-1] == shown_last(thread_id)
        assert set(gallery()) == set(everything)

    def test_there_is_no_most(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat many", "op-1")
        (first,) = finish(700)
        send(plus, "@krea.cat one more", "op-2")
        (last,) = finish()
        assert len(ids(talked)) == 701 and ids(talked)[-1] == last
        (group,) = media.gallery("Ada")
        assert len(group["items"]) == 701

    def test_the_last_picture_on_screen_is_last_though_a_branch_made_a_newer_one(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat one", "op-1")
        finish()
        other = edited(talked, 2, "@krea.cat one, bigger")
        finish()
        said(other, "@krea.cat and another", "op-o")
        finish()
        # The branch is the longer and the newer; the thread on screen still ends the strip.
        assert ids(talked)[-1] == shown_last(talked)
        assert ids(other)[-1] == shown_last(other)

    def test_the_version_on_screen_ends_its_replys_pictures(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat one", "op-1")
        (first,) = finish()
        end = len(read(talked).messages) - 1
        command("regenerate", talked, end)
        (second,) = finish()
        assert ids(talked) == [first, second]
        outcome = service.submit(envelope("select_version", read(talked), index=end, version=0,
                                          operation_id="op-v"))
        assert outcome["ok"], outcome
        assert ids(talked) == [second, first]

    def test_what_a_stopped_reply_had_made_is_with_the_message_it_answered(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat one", "op-1")
        (kept,) = finish()
        # As jobs.drop_early leaves it: no reply's, made for the one at `at`.
        stray = dict(jobs._jobs[kept], id=jobs.new_id(), state=jobs.QUEUED, outputs=[], at=4, dropped=True)
        jobs._jobs[stray["id"]] = stray
        made(stray)
        send(plus, "@krea.cat two", "op-2")
        (last,) = finish()
        found = dict(strip(talked))
        assert list(found) == [kept, stray["id"], last]
        # At 4 is the next message now: the one the stopped reply answered is before it.
        assert found[stray["id"]]["index"] == 3 and gallery()[stray["id"]]["index"] == 3
        # One that ended after everything is still with its own message.
        late = dict(jobs._jobs[kept], id=jobs.new_id(), state=jobs.QUEUED, outputs=[], at=3, dropped=True)
        jobs._jobs[late["id"]] = late
        made(late)
        assert dict(strip(talked))[late["id"]]["index"] == 3 and ids(talked)[-1] == last


class TestWhereOneIs:
    def test_in_the_thread_on_screen_when_it_is_there_else_where_it_was_made(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat one", "op-1")
        (shared,) = finish()
        one = edited(talked, 2, "@krea.cat one, bigger")
        (made_in_one,) = finish()
        # A branch of the branch, which copies what `one` made.
        said(one, "@krea.cat then", "op-then")
        finish()
        two = edited(one, 4, "@krea.cat then, bigger")
        (made_in_two,) = finish()

        found = dict(strip(talked))
        assert found[shared]["thread"] == talked
        assert found[made_in_one]["thread"] == one
        assert found[made_in_two]["thread"] == two
        # On the branch of the branch, what it copied is here.
        assert dict(strip(two))[made_in_one]["thread"] == two
        for thread_id in (talked, two):
            for job_id, item in strip(thread_id):
                message = read(item["thread"]).messages[item["index"]]
                text = message.versions[item["version"]]
                assert job_id in mc_plus.reply_jobs(read(item["thread"]))[mc_plus.digest(text)]
        for job_id, item in gallery().items():
            message = read(item["thread"]).messages[item["index"]]
            assert job_id in mc_plus.reply_jobs(read(item["thread"]))[
                mc_plus.digest(message.versions[item["version"]])]

    def test_a_replys_other_version_is_said(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat one", "op-1")
        (first,) = finish()
        command("regenerate", talked, 3)
        (second,) = finish()
        assert {job_id: item["version"] for job_id, item in strip(talked)} == {first: 0, second: 1}
        assert gallery()[second]["version"] == 1


class TestStillMaking:
    def test_a_branchs_are_counted_until_they_end(self, talked, plus):  # noqa: F811
        send(plus, "@krea.cat one", "op-1")
        finish()
        other = edited(talked, 2, "@krea.cat one, bigger")
        answer = mc_plus_api.strip({"character": "Ada", "thread": talked})[1]
        assert answer["pending"] == 1 and len(answer["groups"]) == 1
        # Held until it is opened again, or waiting for Run: nothing to look again for.
        jobs._held.add(("Ada", other))
        assert media.pending(key(talked)) == 0
        jobs._held.clear()
        job = next(job for job in jobs._jobs.values() if job["state"] not in jobs.OVER)
        state, job["state"] = job["state"], jobs.PROPOSED
        assert media.pending(key(talked)) == 0
        job["state"] = state
        finish()
        answer = mc_plus_api.strip({"character": "Ada", "thread": talked})[1]
        assert answer["pending"] == 0 and len(answer["groups"]) == 2
