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

import pytest

import mc_llm_chat_panel
import mc_llm_conversation_feed as feed
import mc_llm_conversation_ops as ops
import mc_llm_conversation_service as service
import mc_llm_conversation_store as store_module
import mc_llm_paths
import mc_plus
import mc_plus_api as api
import mc_plus_macros as macros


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
        assert all(set(thread) == {"thread_id", "title", "updated", "pinned", "revision", "family"}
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
        monkeypatch.setattr(store_module, "token", lambda store, key: (_ for _ in ()).throw(OSError("gone")))
        listed = api.threads({"character": "Ada"})[1]["listed"]
        assert [(thread["thread_id"], thread["revision"]) for thread in listed] == [(made[0].identifier, None)]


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
