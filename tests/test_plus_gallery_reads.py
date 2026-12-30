"""The Gallery's answer for one conversation: every branch of it, each file once, and the
others named for the page to ask for (docs/28 §131).

The real conversation service, store and jobs; the model and Forge are stand-ins.
"""

from __future__ import annotations

import mc_llm_media as media
import mc_plus_api
import mc_plus_jobs as jobs
from test_plus_conversation import chats, plus, send, store, thread  # noqa: F401
from test_plus_every_picture import finish, said, talked  # noqa: F401
from test_plus_tree import command, edited, key, read


def ids(group):
    return [item["url"].split("/")[-2] for item in group["items"]] if group else []


def other(words, operation):
    """A second conversation of the character's with one picture."""
    import mc_plus
    from prompt_master.chat.history import ChatStore
    import mc_llm_conversation_service as service

    store_ = ChatStore(service.chats().directory)
    found = store_.new("Ada")
    store_.save(found)
    mc_plus.set_state(key(found.identifier), on=True)
    said(found.identifier, words, operation)
    return found.identifier, finish()


def test_the_conversation_asked_for_is_whole_and_the_others_are_named(talked, plus):  # noqa: F811
    send(plus, "@krea.cat one", "op-1")
    everything = finish()
    command("regenerate", talked, len(read(talked).messages) - 1)
    everything += finish()
    send(plus, "@krea.cat two", "op-2")
    everything += finish()
    # Its copies of the first exchange are the same files: once each.
    branch = edited(talked, 4, "@krea.cat two, bigger")
    everything += finish()
    elsewhere, theirs = other("@krea.cat another", "op-9")
    for thread_id in (talked, branch):
        status, found = mc_plus_api.gallery({"character": "Ada", "thread": thread_id})
        assert status == 200 and found["rest"] == [elsewhere]
        (group,) = found["groups"]
        assert sorted(ids(group)) == sorted(everything)
    status, found = mc_plus_api.gallery({"character": "Ada", "family": elsewhere})
    assert ids(found["groups"][0]) == theirs and "rest" not in found
    # A page from before asks for them all.
    assert [ids(group) for group in mc_plus_api.gallery({"character": "Ada"})[1]["groups"]] \
        == [theirs, ids(media.gallery_of("Ada", talked))]


def test_with_no_thread_every_conversation_is_named(talked, plus):  # noqa: F811
    send(plus, "@krea.cat one", "op-1")
    finish()
    status, found = mc_plus_api.gallery({"character": "Ada", "thread": ""})
    assert (status, found["groups"], found["rest"]) == (200, [], [talked])
    assert mc_plus_api.gallery({"character": "Ada", "family": "gone"}) == (200, {"ok": True, "groups": []})


def test_what_another_conversation_made_is_in_that_one_and_on_screen_here_too(talked, plus):  # noqa: F811
    send(plus, "@krea.cat one", "op-1")
    (first,) = finish()
    elsewhere, theirs = other("@krea.cat another", "op-9")
    # A thread that shows a reply another made: a copy from before branches were known.
    from mc_llm_conversation_store import Key
    import mc_llm_conversation_service as service
    from prompt_master.chat.history import ChatStore

    jobs._jobs[first]["outputs"][0]["number"] = 7
    store_ = ChatStore(service.chats().directory)
    copy = store_.load("Ada", elsewhere)
    source = store_.load("Ada", talked)
    copy.messages.extend(source.messages)
    import mc_plus
    mc_plus.carry_replies(source, copy)
    copy.extra[mc_plus.JOBS_KEY].update(mc_plus.kept_jobs(store_.load("Ada", elsewhere)))
    store_.save(copy)
    assert sorted(ids(media.gallery_of("Ada", elsewhere, whole=True))) == sorted(theirs + [first])
    assert ids(media.gallery_of("Ada", elsewhere)) == theirs
    assert ids(media.gallery_of("Ada", talked)) == [first]
    # The conversation it was made in gone, it is shown where it still is.
    store_.path_for("Ada", talked).unlink()
    assert sorted(ids(media.gallery_of("Ada", elsewhere))) == sorted(theirs + [first])


def test_an_output_says_whose_it_is(talked, plus):  # noqa: F811
    send(plus, "@krea.cat one", "op-1")
    (first,) = finish()
    assert jobs.maker_of(f"plus:{first}:1") == talked
    assert jobs.maker_of("plus:j0000000000000000:1") == ""
    assert jobs.maker_of("Ada/picture.png") is None


def test_no_name_of_a_file_goes_to_the_page(talked, plus, monkeypatch):  # noqa: F811
    listed = [{"name": "image.1", "same": "Ada/holiday.png", "number": 1}]
    monkeypatch.setattr(media, "listing", lambda *a, **k: [dict(item) for item in listed])
    (item,) = media.gallery_of("Ada", talked)["items"]
    assert "holiday" not in str(item) and len(item["same"]) == 16
