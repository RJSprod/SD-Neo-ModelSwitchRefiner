"""Conversation+'s media, 2026-12-14: Again and Re-roll prompt edit the picture your
message carried; a branch shows what the replies it copied made; a thread deleted
leaves what a branch of it still shows; and a picture's ticket outlives a big Gallery.

The user: "when I retry a previously run generation ... I feel like the retry is not
using my input image, but the images that were created by the LLM"; "when I load a
thread on a different browser or start a new thread in the same session, not all of
the media loads"; "it should be recallable by any thread that needs that content"."""

from __future__ import annotations

import types

import pytest

import mc_llm_attachments
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_paths
import mc_plus
import mc_plus_jobs as jobs
import mc_plus_macros as macros
from mc_llm_conversation_store import Key

SETTINGS = {"tab": "txt2img", "values": [], "scripts": [], "alwayson": [], "width": 1024,
            "height": 1024, "seed": 7, "prompt": "", "negative": "", "options": {}}


@pytest.fixture(autouse=True)
def data(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    monkeypatch.setattr(jobs, "_ensure_threads", lambda: None)
    service.reset()
    store_module.registry.reset()
    jobs.reset()
    mc_plus.forget_inherited()
    mc_llm_attachments.forget_tickets()
    yield tmp_path
    jobs.reset()
    mc_plus.forget_inherited()
    service.reset()
    store_module.registry.reset()


def still(colour=(200, 30, 30)) -> str:
    from PIL import Image

    return mc_llm_attachments.store(Image.new("RGB", (24, 18), colour), "Ada")


def thread(data, picture: str, text: str):
    """A Conversation+ thread: your message (with ``picture``), then a reply calling an
    edit that names the newest picture a macro made, its job made as before
    2026-12-14 -- with no pictures of yours given -- and run."""
    from prompt_master.chat.history import ASSISTANT, USER, ChatStore

    chats = ChatStore(data / "chats")
    found = chats.new("Ada")
    found.append(USER, "make three of this at night", image_path=picture)
    found.append(ASSISTANT, text)
    key = Key(character="Ada", thread_id=found.identifier)
    mc_plus.set_state(key, on=True)
    if macros.get("krea.fix") is None:
        macros.create(target="txt2img", family="krea2", kind="edit", name="krea.fix",
                      settings=dict(SETTINGS), stitch=True)
    ids = [jobs.new_id()]
    mc_plus.keep_jobs(found, text, ids)
    chats.save(found)
    jobs.create(key, mc_plus.calls(text), ids, named=["krea.fix"])
    with jobs._lock:
        jobs._end_locked(jobs._jobs[ids[0]], jobs.DONE)
    return types.SimpleNamespace(chats=chats, key=key, ids=ids, text=text, thread=found)


CALL = 'Here.\n<macro name="krea.fix" picture="@output.last">at night</macro>'


class TestAgainEditsYourPicture:
    def test_again_edits_the_picture_your_message_carried(self, data):
        made = thread(data, still(), CALL)
        assert jobs._jobs[made.ids[0]]["inputs"] == {"picture": "@output.last"}
        fresh = jobs.again(made.ids[0])
        assert fresh["inputs"] == {"picture": "@image.1"}

    def test_re_roll_prompt_edits_it_too(self, data):
        made = thread(data, still(), CALL)
        fresh = jobs.again(made.ids[0], reroll=True)
        assert fresh["inputs"] == {"picture": "@image.1"}

    def test_a_message_with_no_picture_leaves_what_the_call_named(self, data):
        made = thread(data, "", CALL)
        fresh = jobs.again(made.ids[0])
        assert fresh["inputs"] == {"picture": "@output.last"}


class TestABranchShowsWhatItsRepliesMade:
    def test_a_branch_carries_its_replies_cards(self, data):
        made = thread(data, still(), CALL)
        copy = made.thread.branch(1, "branch-1")
        mc_plus.carry_replies(made.thread, copy)
        assert mc_plus.kept_jobs(copy) == {mc_plus.digest(made.text): made.ids}

    def test_branching_keeps_them_in_the_branch(self, data):
        made = thread(data, still(), CALL)
        committed = service._branch_from(service.chats(), made.key, store_module.UNCHECKED, 1, "op-branch",
                                         "2026-12-14T12:00:00Z", "digest")
        branched = made.chats.load("Ada", committed.conversation.identifier)
        assert mc_plus.kept_jobs(branched) == {mc_plus.digest(made.text): made.ids}

    def test_a_branch_of_before_finds_them_where_they_were_kept(self, data):
        made = thread(data, still(), CALL)
        copy = made.chats.branch(made.thread, 1)
        assert mc_plus.kept_jobs(copy) == {}
        assert mc_plus.reply_jobs(copy) == {mc_plus.digest(made.text): made.ids}
        listed = jobs.for_thread(Key(character="Ada", thread_id=copy.identifier))
        assert [one["id"] for one in listed] == made.ids

    def test_again_in_a_branch_is_the_branchs(self, data):
        made = thread(data, still(), CALL)
        copy = made.chats.branch(made.thread, 1)
        branch = Key(character="Ada", thread_id=copy.identifier)
        mc_plus.carry(made.key, branch)
        fresh = jobs.again(made.ids[0], thread=copy.identifier)
        assert jobs._jobs[fresh["id"]]["thread_id"] == copy.identifier
        kept = mc_plus.kept_jobs(made.chats.load("Ada", copy.identifier))
        assert kept[mc_plus.digest(made.text)] == made.ids + [fresh["id"]]
        # The thread it came from is left as it was.
        assert mc_plus.kept_jobs(made.chats.load("Ada", made.thread.identifier)) == {
            mc_plus.digest(made.text): made.ids}

    def test_a_thread_deleted_leaves_what_a_branch_still_shows(self, data):
        made = thread(data, still(), CALL)
        copy = made.chats.branch(made.thread, 1)
        output = jobs.outputs_root() / f"{made.ids[0]}-1.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"png")
        with jobs._lock:
            jobs._jobs[made.ids[0]]["outputs"] = [{"kind": "image", "file": output.name, "number": 2}]
        # As a delete does it: what its replies showed read first, then the file gone.
        shown = service._jobs_kept_by(service.chats(), made.key)
        made.chats.delete("Ada", made.thread.identifier)
        service._forget_plus(made.key, shown)
        assert made.ids[0] in jobs._jobs and output.is_file()
        assert jobs._jobs[made.ids[0]]["thread_id"] == copy.identifier

    def test_a_thread_deleted_that_nothing_else_shows_takes_its_jobs(self, data):
        made = thread(data, still(), CALL)
        jobs.forget(made.key)
        assert made.ids[0] not in jobs._jobs


class TestAttachingFromAnotherThread:
    def test_a_hold_names_its_thread(self):
        assert service._media({"kind": "image", "number": 3, "thread": "20261214-120000-abcdef"}) == {
            "kind": "image", "number": 3, "again": False, "thread": "20261214-120000-abcdef"}

    @pytest.mark.parametrize("thread", ["../x", "", 4, "a b"])
    def test_a_thread_that_is_no_id_is_refused(self, thread):
        with pytest.raises(service.Refused):
            service._media({"kind": "image", "number": 3, "thread": thread})


class TestTickets:
    def test_a_files_ticket_is_kept_past_four_thousand_others(self, data):
        first = still()
        url = mc_llm_attachments.serving_url(first)
        folder = mc_llm_attachments.folder("Ada")
        for index in range(4200):
            (folder / f"x{index}.jpg").write_bytes(b"x")
            mc_llm_attachments.serving_url(f"Ada/x{index}.jpg")
        assert mc_llm_attachments.serving_url(first) == url
        assert mc_llm_attachments.serving_path(url.rsplit("/", 1)[1]) is not None

