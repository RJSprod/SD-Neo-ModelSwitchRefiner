"""A family of Conversation+ threads drawn as one, by where their lines part (docs/28 §74).

The user, 2026-12-17: "set it to 3, and i get back the three replies, and i respond to two
of them. Like, those response could exist as branches in the same conversation view. Even
though they are really different threads, i am navigating them in one page."

A branch keeps where it came from; a thread's snapshot says, at each message where a
thread of its family parts from it, which thread goes on from each of that message's
versions and which part with words of their own.
"""

from __future__ import annotations

import mc_llm_conversation_service as service
import mc_plus
from test_conversation_service import envelope
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    snapshot, store, thread)


def branch(conversation, index, version=None, operation_id="op-b"):
    payload = {"version": version} if version is not None else {}
    outcome = service.submit(envelope("branch", current(conversation), index=index,
                                      payload=payload, operation_id=operation_id))
    assert outcome["ok"], outcome
    thread_id = outcome["resulting_conversation"]["thread_id"]
    return thread_id


def counted(plus, monkeypatch, count=3):
    mc_plus.set_state(key_of(plus), batch_count=count)
    replies = iter([f"Reply number {n}." for n in range(1, 10)])

    class Many(Model):
        def conversation(self, request, cancel):
            self.reply = next(replies)
            yield from Model.conversation(self, request, cancel)

    Many(monkeypatch)
    send(plus, "Tell me something")
    return current(plus)


class TestABranchKeepsItsPlace:
    def test_a_branch_of_one_version_keeps_that_version_alone(self, plus, monkeypatch):
        shown = counted(plus, monkeypatch)
        index = len(shown.messages) - 1
        made = branch(plus, index, version=1)
        found, _ = service.store_module.read(service.chats(), service.Key(character=plus.character,
                                                                 thread_id=made))
        assert found.messages[-1].versions == [shown.messages[-1].versions[1]]
        assert len(shown.messages[-1].versions) == 3

    def test_the_family_is_every_thread_branched_from_it(self, plus, monkeypatch):
        shown = counted(plus, monkeypatch)
        index = len(shown.messages) - 1
        one = branch(plus, index, version=1, operation_id="op-b1")
        two = branch(plus, index, version=2, operation_id="op-b2")
        found = mc_plus.family(key_of(plus))
        assert found[0] == plus.identifier and set(found[1:]) == {one, two}

    def test_the_snapshot_says_which_thread_goes_on_from_each_version(self, plus, monkeypatch):
        shown = counted(plus, monkeypatch)
        index = len(shown.messages) - 1
        one = branch(plus, index, version=1, operation_id="op-b1")
        forks = snapshot(plus)["plus"]["forks"]
        assert forks == {str(index): {"versions": {"1": one}, "others": []}}

    def test_from_the_branch_the_thread_it_came_from_parts_at_the_same_reply(self, plus,
                                                                            monkeypatch):
        shown = counted(plus, monkeypatch)
        index = len(shown.messages) - 1
        one = branch(plus, index, version=1, operation_id="op-b1")
        found = mc_plus.forks(service.Key(character=plus.character, thread_id=one))
        assert found == {index: [plus.identifier]}

    def test_a_branch_through_a_message_parts_after_it(self, plus, monkeypatch):
        counted(plus, monkeypatch, count=1)
        made = branch(plus, 0)
        assert mc_plus.forks(key_of(plus)) == {1: [made]}

    def test_a_plain_thread_has_no_family(self, thread, monkeypatch):
        mc_plus.set_state(key_of(thread), on=False)
        made = branch(thread, 0)
        assert mc_plus.forks(key_of(thread)) == {}
        assert "branch_of" not in (mc_plus._read()["threads"].get(
            mc_plus.thread_key(thread.character, made)) or {})
