"""A Conversation+ thread and its branches read as one tree (docs/28 §116).

The user, 2026-12-25: "When I choose to send again by editing my message, I don't want the
conversation that took place after to disapear, instead, treat it the same as if I told the
LLM to 'retry'. So I should see that ability to switch between the different versions of the
message I sent, with the same control ... Also need a way to navigate all of these internal
to thread branches ... I can tap at once each node to see what message that branch spawned
from".

The real conversation service and store; the model is a stand-in.
"""

from __future__ import annotations

import pytest

import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_tree as tree
from test_conversation_service import envelope
from test_plus_conversation import (Model, chats, current, key_of, macro, plus, send,  # noqa: F401
                                    snapshot, store, thread)


def key(thread_id):
    return service.Key(character="Ada", thread_id=thread_id)


def read(thread_id):
    return service.store_module.read(service.chats(), key(thread_id))[0]


def texts(thread_id):
    return [message.text for message in read(thread_id).messages]


def command(action, thread_id, index=None, payload=None, version=None):
    command.made += 1
    outcome = service.submit(envelope(action, read(thread_id), index=index, payload=payload or {},
                                      operation_id=f"op-t{command.made}"))
    assert outcome["ok"], outcome
    assert ops.drain(timeout=10)
    return outcome["resulting_conversation"]["thread_id"]


command.made = 0


def edited(thread_id, index, words, **more):
    return command("resend_from_user", thread_id, index, {"text": words, **more})


def shown(thread_id):
    return service.snapshot("Ada", thread_id)["plus"]


@pytest.fixture
def talked(plus, monkeypatch):
    """hello / hello to you / one / Reply 1. / two / Reply 2."""
    replies = iter(f"Reply {number}." for number in range(1, 50))

    class Many(Model):
        def conversation(self, request, cancel):
            last = request.messages[-1]
            if not str(last.get("content") or "").startswith(mc_plus.CHECK_MARK):
                self.reply = next(replies)
            yield from Model.conversation(self, request, cancel)

    Many(monkeypatch)
    send(plus, "one", "op-1")
    send(plus, "two", "op-2")
    assert texts(plus.identifier) == ["hello", "hello to you", "one", "Reply 1.", "two", "Reply 2."]
    return plus.identifier


class TestYourMessageSentAgain:
    def test_what_was_there_is_kept_and_both_say_where_the_other_is(self, talked):
        made = edited(talked, 2, "one, bigger")

        assert texts(made) == ["hello", "hello to you", "one, bigger", "Reply 3."]
        assert texts(talked) == ["hello", "hello to you", "one", "Reply 1.", "two", "Reply 2."]
        assert shown(talked)["ways"] == {"2": [{"own": 0, "here": True}, {"thread": made}]}
        assert shown(made)["ways"] == {"2": [{"thread": talked}, {"own": 0, "here": True}]}
        assert shown(made)["branches"] == 2

    def test_send_here_of_a_page_from_before_deletes_nothing_either(self, talked):
        made = edited(talked, 2, "one, bigger", in_place=True)

        assert made != talked
        assert len(texts(talked)) == 6

    def test_a_third_is_beside_the_other_two_in_the_same_order_everywhere(self, talked):
        second = edited(talked, 2, "one, bigger")
        third = edited(second, 2, "one, smaller")

        order = lambda thread_id: [way.get("thread", thread_id) for way in shown(thread_id)["ways"]["2"]]
        assert order(talked) == order(second) == order(third) == [talked, second, third]

    def test_a_branch_is_the_same_conversation_under_the_same_title(self, talked):
        made = edited(talked, 2, "one, bigger")

        assert read(made).title == read(talked).title

    def test_a_plain_threads_branch_is_named_as_one(self, thread, monkeypatch):
        mc_plus.set_state(key_of(thread), on=False)
        made = command("branch", thread.identifier, 1)

        assert read(made).title.endswith("(branch)")

    def test_the_first_message_edited_parts_at_the_start(self, talked):
        made = edited(talked, 0, "good evening")

        assert shown(made)["ways"] == {"0": [{"thread": talked}, {"own": 0, "here": True}]}
        rows = tree.tree(key(made))["rows"]
        assert [(row["depth"], row["parent"], row["text"]) for row in rows] == [
            (0, "", "hello"), (0, "", "good evening")]
        assert "from" not in rows[1]


class TestAReplysWays:
    def test_versions_nothing_goes_on_from_stay_versions(self, talked):
        command("regenerate", talked, 5)

        assert shown(talked)["ways"] == {"5": [{"own": 0}, {"own": 1, "here": True}]}

    def test_a_version_another_branch_shows_is_reached_from_a_third(self, talked):
        """From a branch of one version, the versions it does not have are in the thread it
        came from: gone to there, at that version."""
        command("regenerate", talked, 5)
        command("regenerate", talked, 5)
        made = command("branch", talked, 5, {"version": 0})

        assert shown(talked)["ways"]["5"] == [{"own": 0, "thread": made}, {"own": 1},
                                              {"own": 2, "here": True}]
        assert shown(made)["ways"]["5"] == [{"own": 0, "here": True}, {"thread": talked, "version": 1},
                                            {"thread": talked}]

    def test_an_earlier_reply_written_again_keeps_what_came_after(self, talked):
        made = command("regenerate", talked, 3)

        assert len(texts(talked)) == 6
        assert shown(made)["ways"] == {"3": [{"thread": talked}, {"own": 0, "here": True}]}

    def test_a_line_saying_what_a_macro_made_parts_nothing(self, talked):
        """It is written into a reply after a branch copied it."""
        made = edited(talked, 4, "two, bigger")
        conversation = read(talked)
        conversation.messages[3].versions[0] += "\n[@image.7 made by @krea.cat]"
        service.chats().save(conversation)

        assert list(shown(made)["ways"]) == ["4"] and list(shown(talked)["ways"]) == ["4"]

    def test_a_call_written_again_since_parts_nothing_in_what_was_copied(self, talked):
        conversation = read(talked)
        conversation.messages[3].versions[0] = 'Here. <macro name="krea.cat">a cat</macro>'
        service.chats().save(conversation)
        made = edited(talked, 4, "two, bigger")
        conversation = read(talked)
        conversation.messages[3].versions[0] = 'Here. <macro name="krea.cat">a grey cat, asleep</macro>'
        service.chats().save(conversation)

        assert list(shown(made)["ways"]) == ["4"]

    def test_two_replies_of_the_same_words_with_other_calls_are_two(self, talked):
        conversation = read(talked)
        conversation.messages[5].versions = ['Here. <macro name="krea.cat">a cat</macro>',
                                             'Here. <macro name="krea.cat">a dog</macro>']
        service.chats().save(conversation)

        assert len(shown(talked)["ways"]["5"]) == 2


class TestTheTree:
    def test_a_row_a_stretch_and_each_says_what_it_branches_from(self, talked):
        first = edited(talked, 2, "one, bigger")
        second = edited(talked, 4, "two, bigger")
        found = tree.tree(key(second))
        rows = found["rows"]

        assert [(row["depth"], row["text"], row["count"], row["children"]) for row in rows] == [
            (0, "hello", 2, 2), (1, "one", 2, 2), (2, "two", 2, 0), (2, "two, bigger", 2, 0),
            (1, "one, bigger", 2, 0)]
        assert [row["parent"] for row in rows] == ["", "n0", "n1", "n1", "n0"]
        assert rows[3]["from"] == {"role": "assistant", "text": "Reply 1.", "index": 3}
        assert rows[4]["from"] == {"role": "assistant", "text": "hello to you", "index": 1}
        # The branch on screen, and where it is.
        assert [row["here"] for row in rows] == [True, True, False, True, False]
        assert [row["now"] for row in rows] == [False, False, False, True, False]
        # Where each is gone to: the thread on screen wherever it reads the same.
        assert [row["thread"] for row in rows] == [second, second, talked, second, first]
        assert set(found["threads"]) == {talked, first, second}
        assert [row["thread"] for row in tree.tree(key(talked))["rows"]] == [
            talked, talked, talked, second, first]

    def test_only_a_branch_of_its_own_can_be_deleted_and_where_to_then(self, talked):
        first = edited(talked, 2, "one, bigger")
        second = edited(talked, 4, "two, bigger")
        rows = tree.tree(key(second))["rows"]

        assert [(row.get("only"), row.get("instead")) for row in rows] == [
            (None, None), (None, None), (talked, second), (second, talked), (first, second)]

    def test_a_version_nothing_goes_on_from_is_a_row_with_where_it_is(self, talked):
        command("regenerate", talked, 5)
        rows = tree.tree(key(talked))["rows"]

        assert [(row["text"], row.get("version"), row["here"]) for row in rows[1:]] == [
            ("Reply 2.", 0, False), ("Reply 3.", None, True)]
        assert rows[1]["thread"] == talked and "only" not in rows[1]

    def test_a_branch_nothing_is_written_in_yet_has_a_row_of_its_own(self, talked):
        made = command("branch", talked, 3)
        rows = tree.tree(key(made))["rows"]

        assert [(row["text"], row["now"], row["index"]) for row in rows] == [
            ("hello", False, 0), (tree.NOTHING_YET, True, 3), ("two", False, 4)]
        assert shown(made)["ways"] == {} and shown(made)["branches"] == 2

    def test_a_copy_of_the_whole_thread_is_a_branch_beside_it(self, talked):
        made = command("branch", talked, 5)

        assert shown(talked)["branches"] == 2
        assert {row["thread"] for row in tree.tree(key(made))["rows"][1:]} == {talked, made}

    def test_a_thread_of_its_own_is_one_row(self, talked):
        rows = tree.tree(key(talked))["rows"]

        assert len(rows) == 1 and rows[0]["count"] == 6 and "only" not in rows[0]
        assert shown(talked)["branches"] == 1

    def test_the_route(self, talked):
        import mc_plus_api

        status, body = mc_plus_api.tree({"character": "Ada", "thread": talked})
        assert status == 200 and body["ok"] and len(body["rows"]) == 1
        status, body = mc_plus_api.tree({"character": "Ada"})
        assert status != 200 and not body["ok"]


class TestABranchDeleted:
    def test_the_rest_stay_one_family_when_the_one_between_them_goes(self, talked):
        second = edited(talked, 4, "two, bigger")
        third = edited(second, 2, "one, smaller")
        fourth = edited(second, 4, "two, smaller")
        fifth = command("branch", second, 5)
        gone = read(second)
        assert service.submit(envelope("delete_thread", gone, payload={"confirm_title": gone.title},
                                       operation_id="op-gone"))["ok"]

        assert set(mc_plus.family(key(third))) == {talked, third, fourth, fifth}
        # Each as far as it reads as the thread the deleted one came from.
        assert mc_plus.copied_through("Ada") == {third: 1, fourth: 3, fifth: 3}
        assert len(shown(talked)["ways"]["2"]) == 2 and len(shown(talked)["ways"]["4"]) == 3

    def test_a_first_thread_that_goes_leaves_its_branches_together(self, talked):
        second = edited(talked, 2, "one, bigger")
        third = edited(talked, 2, "one, smaller")
        gone = read(talked)
        assert service.submit(envelope("delete_thread", gone, payload={"confirm_title": gone.title},
                                       operation_id="op-gone"))["ok"]

        assert shown(second)["ways"]["2"] == [{"own": 0, "here": True}, {"thread": third}]


class TestABranchsRuns:
    """An edit goes to a branch, so what the thread's macros ran with goes with it."""

    def job(self, thread_id, **more):
        return {"id": "j" + "1" * 16, "character": "Ada", "thread_id": thread_id, "macro_id": "m1",
                "macro": "krea.cat", "state": jobs.DONE, "created": 5.0, "started": 6.0, "finished": 7.0,
                "step": 1, "ran": {"seed": 77}, "ran_loras": [],
                "seed": 77,
                "outputs": [{"number": 1, "kind": "image", "seed": 77}], **more}

    def test_update_and_the_newest_seed_read_the_runs_it_shows(self, talked, monkeypatch):
        made = edited(talked, 4, "two, bigger")
        jobs._load()
        monkeypatch.setitem(jobs._jobs, "j" + "1" * 16, self.job(talked))
        monkeypatch.setattr(jobs, "_shown_in", lambda found: {"j" + "1" * 16} if found.thread_id == made else set())

        assert jobs.last_run(key(made), "m1")["seed"] == 77
        assert jobs.newest_made(key(made))["macro"] == "krea.cat"
        # seed="same" in the reply to the edited message.
        assert jobs._last_seed(self.job(made, id="j" + "2" * 16)) == 77
        monkeypatch.setattr(jobs, "_shown_in", lambda found: set())
        assert jobs.last_run(key(made), "m1") is None and jobs.newest_made(key(made)) is None


def test_the_gallery_has_a_thread_and_its_branches_in_one_group(talked, monkeypatch):
    import mc_llm_media

    made = edited(talked, 2, "one, bigger")
    monkeypatch.setattr(mc_llm_media, "listing", lambda found, most=0, identities=False, urls=None: [
        {"number": 1, "kind": "image", "same": found.thread_id}])

    (group,) = mc_llm_media.gallery("Ada")

    assert group["thread_id"] == made
    assert [item["thread"] for item in group["items"]] == sorted([talked, made])
