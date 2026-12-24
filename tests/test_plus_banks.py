"""Conversation+'s threads as a bank of their own, and an ImageStitch macro said as one.

2026-12-10: "What I don't want to carry over is the threads that exist in normal
conversation mode. The Conversation+ threads should be a separate bank." A thread
started in the room is one of Conversation+'s from the start; LLM Studio's lists,
Favourites and the thread it opens on leave Conversation+'s out, and the room's list
(``mc_plus_api.threads``) is its own alone. And "I should be able to see that I set a
macro that is already set up with an image stitch": an edit made through ImageStitch is
*Reference to image*, said with ImageStitch and the model's own reference setting it
keeps (docs/28 §19).
"""

from __future__ import annotations

import logging
import os
import time

import pytest

import mc_llm_chat_panel
import mc_llm_conversation_feed as feed
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_paths
import mc_plus
import mc_plus_api as api
import mc_plus_jobs
import mc_plus_macros as macros
from prompt_master.chat import history


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch, host):
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    for module in (service, store_module.registry, ops, feed):
        module.reset()
    yield tmp_path
    for module in (service, store_module.registry, ops, feed):
        module.reset()


def threads(store, who="Ada", titles=("harbour at night", "a desert road", "the last train")):
    """Three threads of ``who``'s, the last the newest."""
    from prompt_master.chat.history import ChatStore

    chats = ChatStore(store / "chats")
    made = []
    for title in titles:
        conversation = chats.new(who)
        conversation.title = title
        chats.save(conversation)
        made.append(conversation)
    return chats, made


def aged(chats, conversation):
    """A thread last written an hour ago: a listing keeps what it read of it."""
    where = chats.path_for(conversation.character, conversation.identifier)
    then = time.time() - 3600
    os.utime(where, (then, then))


def plus(who, conversation):
    mc_plus.set_state(store_module.Key(character=who, thread_id=conversation.identifier), on=True)


def create(payload):
    return service.submit({"protocol_version": service.PROTOCOL_VERSION,
                           "server_epoch": service.SERVER_EPOCH, "operation_id": "op-new",
                           "action": "create_thread",
                           "conversation": {"character": "Ada", "thread_id": ""},
                           "expected_revision": None, "payload": payload})


# -- a thread is one bank's or the other's ------------------------------------------- #


class TestANewThread:
    def test_one_started_in_the_room_is_conversation_pluss_from_the_start(self):
        outcome = create({"plus": True})
        assert outcome["ok"] is True
        made = outcome["resulting_conversation"]["thread_id"]
        assert mc_plus.threads_of("Ada") == [made]
        assert [thread["plus"] for thread in service.threads("Ada")] == [True]

    @pytest.mark.parametrize("payload", [{}, {"plus": False}])
    def test_one_started_anywhere_else_is_an_ordinary_conversations(self, payload):
        assert create(payload)["ok"] is True
        assert mc_plus.threads_of("Ada") == []
        assert [thread["plus"] for thread in service.threads("Ada")] == [False]

    @pytest.mark.parametrize("payload", [{"plus": "yes"}, {"plus": 1}])
    def test_a_room_that_is_not_said_true_or_false_makes_nothing(self, payload):
        outcome = create(payload)
        assert outcome["error"]["code"] == service.INVALID_INPUT
        assert service.threads("Ada") == [] and mc_plus.threads_of("Ada") == []

    def test_a_thread_that_could_not_be_marked_is_still_made_and_the_log_says_so(self, monkeypatch,
                                                                                 caplog):
        def broken(*args, **kwargs):
            raise OSError("no room")

        monkeypatch.setattr(mc_plus, "set_state", broken)
        with caplog.at_level(logging.WARNING, logger="model_chain"):
            outcome = create({"plus": True})
        assert outcome["ok"] is True
        assert any("could not be made one of its threads" in record.getMessage()
                   for record in caplog.records)


class TestTheTwoBanks:
    def test_a_threads_listing_says_which_are_conversation_pluss(self, store):
        _chats, made = threads(store)
        plus("Ada", made[1])
        listed = {thread["thread_id"]: thread["plus"] for thread in service.threads("Ada")}
        assert listed == {made[0].identifier: False, made[1].identifier: True,
                          made[2].identifier: False}

    def test_llm_studios_lists_leave_conversation_pluss_out(self, store):
        _chats, made = threads(store)
        plus("Ada", made[2])
        assert [info.identifier for info in mc_llm_chat_panel._threads("Ada")] == [
            made[1].identifier, made[0].identifier]
        drawn = mc_llm_chat_panel._thread_rows("Ada", "")
        assert "a desert road" in drawn and "the last train" not in drawn
        # The search too.
        assert mc_llm_chat_panel._threads("Ada", "train") == []

    def test_favourites_leave_a_starred_conversation_plus_thread_out(self, store):
        from prompt_master.chat.characters import Character

        (store / "characters").mkdir(parents=True, exist_ok=True)
        held = mc_llm_chat_panel._characters()
        for name in ("Ada", "Bob"):
            held.save(Character(name=name, context="someone"))
        chats, ada = threads(store)
        _, bob = threads(store, "Bob", ("owls",))
        for who, conversation in (("Ada", ada[0]), ("Ada", ada[2]), ("Bob", bob[0])):
            chats.set_pinned(who, conversation.identifier, True)
        plus("Ada", ada[2])
        found = [(who, info.identifier) for who, info in mc_llm_chat_panel._favourites_of_everyone()]
        assert sorted(found) == sorted([("Ada", ada[0].identifier), ("Bob", bob[0].identifier)])

    def test_the_tab_never_opens_on_a_conversation_plus_thread_remembered(self, store):
        import mc_llm_state

        _chats, made = threads(store)
        plus("Ada", made[2])
        mc_llm_state.remember(character="Ada", thread=made[2].identifier)

        switched = mc_llm_chat_panel._select_character("Ada", "")

        assert switched[1] == made[1].identifier

    def test_a_page_built_on_one_moves_the_tab_and_what_it_remembers_off_it(self, store):
        import mc_llm_state

        _chats, made = threads(store)
        plus("Ada", made[2])
        mc_llm_state.remember(character="Ada", thread=made[2].identifier)

        mc_llm_chat_panel.build()

        assert mc_llm_state.preferences().get("thread") == made[1].identifier

    def test_one_remembered_that_is_ordinary_is_left_where_it_is(self, store):
        import mc_llm_state

        _chats, made = threads(store)
        plus("Ada", made[2])
        mc_llm_state.remember(character="Ada", thread=made[0].identifier)

        mc_llm_chat_panel.build()

        assert mc_llm_state.preferences().get("thread") == made[0].identifier
        assert mc_llm_chat_panel._select_character("Ada", "")[1] == made[0].identifier

    def test_the_rooms_list_is_its_own_bank_with_titles(self, store):
        _chats, made = threads(store)
        plus("Ada", made[0])
        plus("Ada", made[2])
        status, answer = api.threads({"character": "Ada"})
        assert status == 200
        assert sorted(answer["threads"]) == sorted([made[0].identifier, made[2].identifier])
        assert [(thread["thread_id"], thread["title"]) for thread in answer["listed"]] == [
            (made[2].identifier, "the last train"), (made[0].identifier, "harbour at night")]
        # And its family's first thread, which the room lists a family under once
        # (round 137): a thread branched from nothing is its own.
        assert all(set(thread) == {"thread_id", "title", "updated", "pinned", "revision", "family",
                                   "pictures"}
                   and thread["family"] == thread["thread_id"] for thread in answer["listed"])
        # What the Threads sheet renames or deletes a thread against (docs/28 §35): what it
        # compares as now, read fresh.
        chats = service.chats()
        assert [thread["revision"] for thread in answer["listed"]] == [
            store_module.token(chats, store_module.Key(character="Ada", thread_id=made[n].identifier))
            for n in (2, 0)]

    def test_the_threads_sheet_renames_and_deletes_against_the_revision_it_lists(self, store):
        chats, made = threads(store)
        plus("Ada", made[0])
        plus("Ada", made[2])
        listed = {thread["thread_id"]: thread for thread in api.threads({"character": "Ada"})[1]["listed"]}

        def command(action, conversation, revision, payload, operation_id):
            token = listed[conversation.identifier]["revision"] if revision is None else revision
            expected = ({"kind": "revision", "value": token} if isinstance(token, int)
                        else {"kind": "legacy", "fingerprint": token})
            return service.submit({"protocol_version": service.PROTOCOL_VERSION,
                                   "server_epoch": service.SERVER_EPOCH, "operation_id": operation_id,
                                   "action": action,
                                   "conversation": {"character": "Ada", "thread_id": conversation.identifier},
                                   "expected_revision": expected, "payload": payload})

        renamed = command("rename_thread", made[2], None, {"title": "the night train"}, "op-rename")
        assert renamed["ok"] is True
        # The list read again says the new title, at the revision the rename made.
        again = {thread["thread_id"]: thread for thread in api.threads({"character": "Ada"})[1]["listed"]}
        assert again[made[2].identifier]["title"] == "the night train"
        assert again[made[2].identifier]["revision"] == renamed["revision"] != listed[made[2].identifier]["revision"]
        # A delete against what the list said before the rename is refused, and nothing goes.
        stale = command("delete_thread", made[2], None, {"confirm_title": "the last train"}, "op-stale")
        assert stale["error"]["code"] == service.STALE_REVISION
        assert chats.path_for("Ada", made[2].identifier).exists()
        gone = command("delete_thread", made[2], again[made[2].identifier]["revision"],
                       {"confirm_title": "the night train"}, "op-delete")
        assert gone["ok"] is True
        assert [thread["thread_id"] for thread in api.threads({"character": "Ada"})[1]["listed"]] == [
            made[0].identifier]

    def test_a_thread_that_cannot_be_read_lists_no_revision(self, store, monkeypatch):
        _chats, made = threads(store)
        plus("Ada", made[0])
        monkeypatch.setattr(store_module, "token_of", lambda *_: (_ for _ in ()).throw(OSError("gone")))
        listed = api.threads({"character": "Ada"})[1]["listed"]
        assert [(thread["thread_id"], thread["revision"]) for thread in listed] == [(made[0].identifier, None)]

    def test_a_listing_reads_a_thread_again_only_when_its_file_has_changed(self, store, monkeypatch):
        chats, made = threads(store)
        for conversation in made:
            plus("Ada", conversation)
            aged(chats, conversation)
        first = api.threads({"character": "Ada"})[1]["listed"]
        read = []
        own_read, own_json = store_module.read, history.read_json
        monkeypatch.setattr(store_module, "read", lambda store, key: read.append(key.thread_id) or own_read(store, key))
        monkeypatch.setattr(history, "read_json", lambda path, *rest: read.append(path.stem) or own_json(path, *rest))
        assert api.threads({"character": "Ada"})[1]["listed"] == first
        assert [name for name in read if not name.startswith(".")] == []
        # One of them written: it alone is read, and what the list says of it is new.
        made[1].title = "a longer road"
        chats.save(made[1])
        again = {row["thread_id"]: row for row in api.threads({"character": "Ada"})[1]["listed"]}
        assert again[made[1].identifier]["title"] == "a longer road"
        assert again[made[1].identifier]["revision"] != {row["thread_id"]: row for row in first}[
            made[1].identifier]["revision"]
        assert {name for name in read if not name.startswith(".")} == {made[1].identifier}

    def test_a_file_written_this_moment_is_never_answered_from_before(self, tmp_path):
        memo, where = history.FileMemo(), tmp_path / "one.json"
        where.write_text("1")
        stamp = os.stat(where)
        assert memo.get(where, where.read_text) == "1"
        # The same size at the same time, as two writes on a coarse clock are.
        where.write_text("2")
        os.utime(where, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert memo.get(where, where.read_text) == "2"
        where.unlink()
        with pytest.raises(FileNotFoundError):
            memo.get(where, where.read_text)


class TestAThreadsPictures:
    """2026-12-23: "the last 2 messages, first image on each of the replies"; "Don't do any
    of my attached images, just the replies"."""

    @pytest.fixture(autouse=True)
    def jobs(self, store):
        mc_plus_jobs.reset()
        yield
        mc_plus_jobs.reset()

    def replied(self, store, *replies, kind="image", on_disk=True):
        """A thread whose replies each made as many pictures as the number given."""
        chats, made = threads(store, titles=("harbour at night",))
        conversation = made[0]
        plus("Ada", conversation)
        for at, count in enumerate(replies):
            conversation.append("user", f"ask {at}", image_path="ab/mine.jpg")
            conversation.append("assistant", f"reply {at}")
            job_id = "j%016x" % at
            mc_plus.keep_jobs(conversation, f"reply {at}", [job_id])
            mc_plus_jobs._load()
            mc_plus_jobs._jobs[job_id] = {
                "id": job_id, "character": "Ada", "thread_id": conversation.identifier, "state": "done",
                "created": at, "step": 1, "outputs": [{"kind": kind, "number": n + 1} for n in range(count)]}
            for n in range(count if on_disk else 0):
                where = mc_plus_jobs.outputs_root() / f"{job_id}-{n + 1}.png"
                where.parent.mkdir(parents=True, exist_ok=True)
                where.write_bytes(b"png")
        chats.save(conversation)
        aged(chats, conversation)
        return chats, conversation

    def shown(self):
        return [one["url"].split("/output/")[1] for one in api.threads({"character": "Ada"})[1]["listed"][0]["pictures"]]

    def test_the_first_of_each_of_the_two_newest_replies_that_made_any(self, store):
        self.replied(store, 1, 3, 0, 4, 0)
        assert self.shown() == ["j%016x/1?small=1" % 3, "j%016x/1?small=1" % 1]

    def test_one_reply_of_several_shows_its_next_as_well(self, store):
        self.replied(store, 0, 3)
        assert self.shown() == ["j%016x/1?small=1" % 1, "j%016x/2?small=1" % 1]

    def test_what_there_is_when_there_are_not_two(self, store):
        self.replied(store, 0, 1)
        assert self.shown() == ["j%016x/1?small=1" % 1]

    def test_your_own_pictures_are_none_of_them(self, store):
        self.replied(store, 0, 0)
        assert self.shown() == []

    def test_a_picture_whose_file_is_gone_gives_way_to_the_one_before(self, store):
        self.replied(store, 1, 1, 2)
        (mc_plus_jobs.outputs_root() / ("j%016x-1.png" % 2)).unlink()
        assert self.shown() == ["j%016x/2?small=1" % 2, "j%016x/1?small=1" % 1]

    def test_a_video_is_one_of_them_and_says_so(self, store):
        self.replied(store, 1, kind="video", on_disk=False)
        assert api.threads({"character": "Ada"})[1]["listed"][0]["pictures"] == [
            {"kind": "video", "number": 1, "url": mc_plus_jobs.output_url("j%016x" % 0, 1) + "?small=1"}]

    def test_the_version_a_reply_shows_is_the_one_read(self, store):
        chats, conversation = self.replied(store, 1, 1)
        conversation.messages[-1].add_version("said another way")
        chats.save(conversation)
        assert self.shown() == ["j%016x/1?small=1" % 0]

    def test_two_replies_of_the_same_words_show_a_picture_once(self, store):
        chats, conversation = self.replied(store, 1)
        conversation.append("user", "again")
        conversation.append("assistant", "reply 0")
        chats.save(conversation)
        assert self.shown() == ["j%016x/1?small=1" % 0]

    def test_an_old_threads_are_found_with_no_record_of_their_jobs(self, store):
        """2026-12-24: "my very old threads don't have an image"."""
        self.replied(store, 1, 3)
        mc_plus_jobs._jobs.clear()          # what MAX_KEPT does to the oldest
        assert self.shown() == ["j%016x/1?small=1" % 1, "j%016x/1?small=1" % 0]
        (mc_plus_jobs.outputs_root() / ("j%016x-1.png" % 0)).unlink()
        assert self.shown() == ["j%016x/1?small=1" % 1, "j%016x/2?small=1" % 1]

    def test_an_old_picture_is_served_with_no_record(self, store):
        from PIL import Image

        self.replied(store, 1)
        mc_plus_jobs._jobs.clear()
        where = mc_plus_jobs.outputs_root() / ("j%016x-1.png" % 0)
        Image.new("RGB", (900, 600), "red").save(where)
        found, kind = api.output("j%016x" % 0, 1, small=True)
        assert kind == "image/jpeg" and Image.open(found).size[0] < 900
        assert api.output("j%016x" % 0, 2, small=True) is None
        (mc_plus_jobs.outputs_root().parent / "other.1.first.jpg").write_bytes(b"not a job's")
        assert api.output("../other", 1, small=True) is None

    def test_an_old_video_shows_the_first_frame_kept_of_it(self, store):
        self.replied(store, 1, kind="video", on_disk=False)
        job_id = "j%016x" % 0
        first = mc_plus_jobs.outputs_root() / mc_plus_jobs.first_name(job_id, 1)
        first.parent.mkdir(parents=True, exist_ok=True)
        first.write_bytes(b"jpeg")
        mc_plus_jobs._jobs.clear()
        assert api.threads({"character": "Ada"})[1]["listed"][0]["pictures"] == [
            {"kind": "video", "number": 0, "url": mc_plus_jobs.output_url(job_id, 1) + "?small=1"}]
        assert api.output(job_id, 1, small=True) == (first, "image/jpeg")

    def test_replies_with_nothing_left_give_way_to_what_the_thread_ever_made(self, store):
        """A reply said another way since, or its message taken out."""
        chats, conversation = self.replied(store, 1, 1, 1)
        key = store_module.Key(character="Ada", thread_id=conversation.identifier)
        mc_plus.number_pictures(key, ["ab/mine.jpg", *("plus:j%016x:1" % at for at in range(3))])
        assert self.shown() == ["j%016x/1?small=1" % 2, "j%016x/1?small=1" % 1]
        for at in (0, 1):
            (mc_plus_jobs.outputs_root() / f"j{at:016x}-1.png").rename(
                mc_plus_jobs.outputs_root() / f"j{at:016x}-2.png")
        mc_plus.number_pictures(key, ["plus:j%016x:2" % at for at in (0, 1)])
        # One reply still has its picture: the thread's others are not put beside it.
        assert self.shown() == ["j%016x/1?small=1" % 2]
        for at in (0, 1):
            (mc_plus_jobs.outputs_root() / f"j{at:016x}-2.png").rename(
                mc_plus_jobs.outputs_root() / f"j{at:016x}-1.png")
        conversation.extra.pop(mc_plus.JOBS_KEY)
        chats.save(conversation)
        assert self.shown() == ["j%016x/1?small=1" % 2, "j%016x/1?small=1" % 1]
        mc_plus_jobs._jobs.clear()
        (mc_plus_jobs.outputs_root() / ("j%016x-1.png" % 2)).unlink()
        assert self.shown() == ["j%016x/1?small=1" % 1, "j%016x/1?small=1" % 0]

    def test_the_threads_numbers_are_read_once_for_a_whole_list(self, store, monkeypatch):
        _chats, made = threads(store, titles=("one", "two", "three"))
        for conversation in made:
            plus("Ada", conversation)
        read, own = [], mc_plus._read
        monkeypatch.setattr(mc_plus, "_read", lambda: read.append(1) or own())
        mc_plus.threads_of("Ada")
        others = len(read)
        numbered = {}
        for conversation in made:
            mc_plus.made_in(store_module.Key(character="Ada", thread_id=conversation.identifier),
                            numbered)
        assert len(read) == others + 1

    def test_a_picture_made_since_the_thread_was_read_is_there_at_once(self, store):
        """What a job made reaches no conversation's file: the list is not behind it."""
        self.replied(store, 1, 0)
        assert self.shown() == ["j%016x/1?small=1" % 0]
        job_id = "j%016x" % 1
        (mc_plus_jobs.outputs_root() / f"{job_id}-1.png").write_bytes(b"png")
        mc_plus_jobs._jobs[job_id]["outputs"] = [{"kind": "image", "number": 2}]
        assert self.shown() == [f"{job_id}/1?small=1", "j%016x/1?small=1" % 0]


# -- an ImageStitch macro, said as one ------------------------------------------------ #


SETTINGS = {"tab": "txt2img", "checkpoint": "moss.safetensors", "modules": [],
            "frozen": {"values": ["a cat"], "descriptors": [{"fixed": 1, "type": "Textbox"}]}}

METHOD = {"key": "moss_do_reference", "name": "[MOSS] Reference Method", "type": "choice",
          "value": "Moss-Image-Edit", "choices": ["Disable", "ai-toolkit", "Moss-Image-Edit"],
          "option": True, "default": "Disable", "setting": "moss_do_reference"}


def stitched(name="moss.ref", family="moss", sheet=(METHOD,)):
    return macros.create(target="txt2img", family=family, kind="edit", name=name,
                         settings=dict(SETTINGS), stitch=True, sheet=[dict(row) for row in sheet])


class TestAnImageStitchMacro:
    def test_an_edit_through_imagestitch_is_a_reference_to_image(self):
        assert macros.kind_label("edit", True) == macros.STITCH_LABEL == "Reference to image"
        assert macros.kind_label("edit") == macros.KIND_LABELS["edit"]
        assert macros.kind_label("image", True) == macros.KIND_LABELS["image"]

    def test_every_list_of_macros_says_so_with_the_models_reference_setting(self):
        shown = macros.public(stitched())
        assert shown["kind_label"] == "Reference to image"
        assert shown["via"] == "ImageStitch"
        assert shown["reference"] == "Reference: Moss-Image-Edit"
        assert macros.public(macros.create(target="txt2img", family="moss", kind="image",
                                           name="moss.cat", settings=dict(SETTINGS)))["via"] == ""

    @pytest.mark.parametrize("value, said", [(True, "Reference on"), (False, "Reference off")])
    def test_krea_2s_enable_reference_is_said_on_or_off(self, value, said):
        row = dict(METHOD, key="krea2_do_reference", name="[Krea 2] Enable Reference", type="bool",
                   value=value, setting="krea2_do_reference")
        row.pop("choices")
        assert macros.reference_of(stitched("krea.ref", "krea2", [row])) == said

    def test_only_a_reference_setting_is_said_and_a_long_value_is_cut(self):
        size = {"key": "reference_max_side", "name": "Reference size", "type": "int", "value": 1024,
                "option": True, "default": 1024, "setting": "reference_max_side"}
        assert macros.reference_of(stitched(sheet=[size])) == ""
        assert macros.reference_of({"sheet": [dict(METHOD, value="m" * 60)], "stitch": True}) \
            == "Reference: " + "m" * 40
        assert macros.reference_of({}) == ""

    def test_a_new_images_macro_says_no_reference_though_its_sheet_lists_it(self):
        plain = macros.create(target="txt2img", family="moss", kind="image", name="moss.cat",
                              settings=dict(SETTINGS), sheet=[dict(METHOD, value="Disable")])
        assert plain["sheet"][0]["setting"] == "moss_do_reference"
        assert macros.reference_of(plain) == "" and macros.public(plain)["reference"] == ""

    def test_an_img2img_macro_says_it_too_the_setting_decides_its_edit(self):
        # "enable Edit ; disable img2img": with it off, Img2Img denoises its picture.
        edit = macros.create(target="img2img", family="moss", kind="edit", name="moss.fix",
                             settings=dict(SETTINGS, tab="img2img"), sheet=[dict(METHOD, value="Disable")])
        shown = macros.public(edit)
        assert (shown["kind_label"], shown["via"], shown["reference"]) == (
            macros.KIND_LABELS["edit"], "", "Reference: Disable")

    @pytest.mark.parametrize("setting, kept", [
        ("moss_do_reference", True), ("Moss_do_reference", False), ("../x", False),
        ("a" * 41, False), ("", False), ("reference max side", False),
    ])
    def test_a_rows_setting_is_kept_only_as_a_settings_key(self, setting, kept):
        record = stitched(sheet=[dict(METHOD, setting=setting)])
        (row,) = record["sheet"]
        assert ("setting" in row) is kept
        if kept:
            assert row["setting"] == setting
