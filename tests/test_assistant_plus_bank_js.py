"""Conversation+'s own store: its threads a bank apart from the conversation's (docs/28 §19).

2026-12-10: "What I don't want to carry over is the threads that exist in normal
conversation mode. The Conversation+ threads should be a separate bank." The room
draws from a store of its own (``NS.plusStore()``, ``forge_assistant_store.js``):
it starts on LLM Studio's character and no thread -- which of its own threads to
open is the room's to say -- follows the tab to another character and never to one
of the tab's threads, keeps what is typed apart from the panel's, and makes a new
thread Conversation+'s from the start. The page's one store is as it was.
"""

from __future__ import annotations

import pytest

from test_assistant_js import PICKER, run

BOOTSTRAP = """
globalThis.fetch = (url) => Promise.resolve({
    ok: true,
    json: () => Promise.resolve(String(url).indexOf("/bootstrap") >= 0
        ? {server_epoch: "e", page_id: "p", characters: ["Ada", "Bob"],
           selection: {character: "Ada", thread_id: "t-42"}}
        : {}),
});
"""


class TestWhereItStarts:
    def test_the_rooms_store_starts_on_the_tabs_character_and_no_thread(self):
        found = run(BOOTSTRAP + """
            const plus = new NS.Store({bank: "plus"});
            const page = new NS.Store();
            [plus, page].forEach((store) => { store.connect = () => Promise.resolve(); });
            Promise.all([plus.start(), page.start()]).then(() => {
                console.log(JSON.stringify({plus: [plus.selection.character, plus.selection.thread],
                                            page: [page.selection.character, page.selection.thread],
                                            ready: plus.ready}));
            });
        """, sources=("store",))

        # The tab's thread is an ordinary conversation's: not the room's to open.
        assert found["plus"] == ["Ada", ""]
        assert found["page"] == ["Ada", "t-42"]
        assert found["ready"] is True

    def test_a_room_already_on_a_thread_of_its_own_keeps_it(self):
        found = run(BOOTSTRAP + """
            const plus = new NS.Store({bank: "plus"});
            plus.selection = {character: "Ada", thread: "t-7", epoch: "x"};
            plus.connect = () => Promise.resolve();
            plus.start().then(() => {
                console.log(JSON.stringify([plus.selection.character, plus.selection.thread]));
            });
        """, sources=("store",))

        assert found == ["Ada", "t-7"]

    def test_the_rooms_store_is_one_and_never_the_pages(self):
        found = run("""
            console.log(JSON.stringify({one: NS.plusStore() === NS.plusStore(),
                                        apart: NS.plusStore() !== NS.store(),
                                        bank: NS.plusStore().bank, page: NS.store().bank}));
        """, sources=("store",))

        assert found == {"one": True, "apart": True, "bank": "plus", "page": ""}


class TestFollowingTheTab:
    def test_it_follows_the_tab_to_another_character_and_opens_none_of_its_threads(self):
        found = run("""
            const plus = new NS.Store({bank: "plus"});
            plus.serverEpoch = "e";
            plus.selection = {character: "Ada", thread: "t-5", epoch: "x"};
            plus.refresh = () => Promise.resolve(null);
            plus.apply({protocol_version: 2, server_epoch: "e", stream_cursor: 1,
                        kind: "character_changed", payload: {character: "Bob", thread_id: "t-2"}});
            console.log(JSON.stringify([plus.selection.character, plus.selection.thread]));
        """, sources=("store",))

        assert found == ["Bob", ""]

    def test_a_move_of_the_tab_among_its_own_threads_leaves_the_room_where_it_is(self):
        found = run("""
            const plus = new NS.Store({bank: "plus"});
            plus.serverEpoch = "e";
            plus.selection = {character: "Ada", thread: "t-5", epoch: "keep-me"};
            let asked = 0;
            plus.refresh = () => { asked += 1; return Promise.resolve(null); };
            plus.follow({character: "Ada", thread_id: "t-9"});
            console.log(JSON.stringify({at: [plus.selection.character, plus.selection.thread],
                                        epoch: plus.selection.epoch, asked,
                                        move: plus.moveFor({character: "Ada", thread_id: "t-9"})}));
        """, sources=("store",))

        assert found == {"at": ["Ada", "t-5"], "epoch": "keep-me", "asked": 0, "move": None}

    def test_a_look_that_finds_the_tab_moved_reads_the_rooms_own_thread_again(self):
        found = run("""
            globalThis.fetch = (url) => Promise.resolve({ok: true, json: () => Promise.resolve(
                {characters: ["Ada"], selection: {character: "Ada", thread_id: "t-9"}})});
            const plus = new NS.Store({bank: "plus"});
            plus.ready = true;
            plus.selection = {character: "Ada", thread: "t-5", epoch: "x"};
            plus.tabSelection = {character: "Ada", thread: "t-1"};
            const asked = [];
            plus.refresh = () => { asked.push(plus.selection.thread); return Promise.resolve(null); };
            plus.check().then(() => {
                console.log(JSON.stringify({at: plus.selection.thread, asked}));
            });
        """, sources=("store",))

        assert found == {"at": "t-5", "asked": ["t-5"]}

    def test_a_look_that_finds_the_tab_on_another_character_takes_the_room_there_and_to_no_thread(self):
        found = run("""
            globalThis.fetch = (url) => Promise.resolve({ok: true, json: () => Promise.resolve(
                {characters: ["Ada", "Bob"], selection: {character: "Bob", thread_id: "b-1"}})});
            const plus = new NS.Store({bank: "plus"});
            plus.ready = true;
            plus.serverEpoch = "e";
            plus.selection = {character: "Ada", thread: "t-5", epoch: "x"};
            plus.tabSelection = {character: "Ada", thread: "t-1"};
            plus.refresh = () => Promise.resolve(null);
            plus.check().then(() => {
                console.log(JSON.stringify([plus.selection.character, plus.selection.thread]));
            });
        """, sources=("store",))

        # Bob's thread is an ordinary conversation's: which of his own to open is the room's.
        assert found == ["Bob", ""]


    def test_the_pages_store_still_follows_the_tab_to_its_thread(self):
        found = run("""
            const page = new NS.Store();
            page.serverEpoch = "e";
            page.selection = {character: "Ada", thread: "t-1", epoch: "x"};
            page.refresh = () => Promise.resolve(null);
            page.follow({character: "Ada", thread_id: "t-2"});
            console.log(JSON.stringify([page.selection.character, page.selection.thread]));
        """, sources=("store",))

        assert found == ["Ada", "t-2"]


class TestWhatIsTypedAndMade:
    def test_what_is_typed_in_the_room_is_kept_apart_from_the_panels(self):
        found = run("""
            const plus = new NS.Store({bank: "plus"});
            const page = new NS.Store();
            plus.selection = {character: "Ada", thread: "t-5", epoch: "x"};
            page.selection = {character: "Ada", thread: "t-5", epoch: "y"};
            plus.setDraftText("for the room");
            plus.flushDrafts();
            page.setDraftText("for the panel");
            page.flushDrafts();
            const restoredPage = new NS.Store();
            restoredPage.selection = {character: "Ada", thread: "t-5", epoch: "z"};
            restoredPage._restoreDrafts();
            const restoredPlus = new NS.Store({bank: "plus"});
            restoredPlus.selection = {character: "Ada", thread: "t-5", epoch: "w"};
            restoredPlus._restoreDrafts();
            console.log(JSON.stringify({keys: Object.keys(sessionStorage.store).sort(),
                                        page: restoredPage.draft().text,
                                        plus: restoredPlus.draft().text}));
        """, sources=("store",))

        assert found["keys"] == ["forge-assistant:/:drafts:v5", "forge-assistant:/:plus-drafts:v5"]
        assert found["page"] == "for the panel"
        assert found["plus"] == "for the room"

    @pytest.mark.parametrize("options, payload", [("{plus: true}", {"plus": True}), ("undefined", {}),
                                                  ("{plus: 'yes'}", {})])
    def test_a_new_thread_is_conversation_pluss_only_when_asked_for(self, options, payload):
        found = run(f"""
            const store = new NS.Store({{bank: "plus"}});
            store.serverEpoch = "e";
            store.selection = {{character: "Ada", thread: "", epoch: "x"}};
            const sent = [];
            store.send = (envelope) => {{ sent.push(envelope); return Promise.resolve(
                {{ok: true, resulting_conversation: {{character: "Ada", thread_id: "t-new"}}}}); }};
            store.refresh = () => Promise.resolve(null);
            store.createThread("Ada", {options}).then(() => {{
                console.log(JSON.stringify({{action: sent[0].action, payload: sent[0].payload,
                                            at: store.selection.thread}}));
            }});
        """, sources=("store",))

        assert found == {"action": "create_thread", "payload": payload, "at": "t-new"}


class TestTheConversationsMenusLeaveTheBankOut:
    """The panel's Threads menu lists the conversation's threads, Conversation+'s
    being its room's -- but the one the panel is on, whatever it is."""

    THREADS = """[{thread_id: "t1", title: "harbour"}, {thread_id: "t2", title: "birds", plus: true},
                  {thread_id: "t3", title: "road"}]"""

    def test_the_threads_menu_lists_conversation_pluss_threads_only_where_the_panel_is_on_one(self):
        found = run(PICKER + """
            const shell = picker();
            shell.backItem = () => ({});
            shell.groupLabel = () => ({});
            const listed = (thread) => {
                shell.store = {snapshot: () => ({selection: {character: "Ada", thread},
                                                 conversation: {threads: __THREADS__}})};
                return shell.threadItems().slice(2).map((item) => item.textContent);
            };
            console.log(JSON.stringify({ordinary: listed("t1"), plus: listed("t2")}));
        """.replace("__THREADS__", self.THREADS), sources=("shell",))

        assert found == {"ordinary": ["harbour", "road"], "plus": ["harbour", "birds", "road"]}

    def test_the_threads_entry_says_there_are_none_when_every_thread_is_conversation_pluss(self):
        found = run(PICKER + """
            const shell = picker();
            shell.store = {snapshot: () => ({selection: {character: "Ada", thread: "t1"},
                conversation: {threads: [{thread_id: "t2", title: "birds", plus: true}]}})};
            const item = shell.threadsItem();
            console.log(JSON.stringify({title: item.title, disabled: !!item.disabled}));
        """, sources=("shell",))

        assert found == {"title": "No threads yet", "disabled": False}


ROOM = """
const roomDraft = {text: "", attachment: null};
const room = {
    draft: (key) => roomDraft,
    snapshot: () => ({selection: {character: "Ada", thread: "p1"}}),
    setAttachment: (attachment, key) => {
        calls.push(["room-set", attachment && attachment.state, attachment && attachment.token, key || null]);
        roomDraft.attachment = attachment;
    },
    // A picture is one more for the next message, and its upload's end puts it in
    // its own place (several pictures go with one message).
    addAttachment: (attachment, key) => {
        calls.push(["room-add", attachment.state, attachment.token || null, key || null]);
        roomDraft.attachment = attachment;
        return true;
    },
    updateAttachment: (localId, attachment, key) => {
        calls.push(["room-update", attachment.state, attachment.token || null, key || null]);
        if (!roomDraft.attachment || roomDraft.attachment.localId !== localId) return false;
        roomDraft.attachment = attachment;
        return true;
    },
    headers: () => ({"x-mc-conversation-key": "room"}),
    upload: (file) => { calls.push(["room-upload", file.name]); return Promise.resolve({token: "pic-1", name: file.name}); },
};
shell.store.upload = (file) => { calls.push(["panel-upload", file.name]); return Promise.resolve({token: "x"}); };
URL.createObjectURL = () => "blob:local";
const settled = async () => { for (let turn = 0; turn < 8; turn += 1) await null; };
"""


class TestTheRoomsPaperclip:
    """The room hands the panel's paperclip and ✕ its own store: a picture chosen in
    Conversation+ goes with Conversation+'s next message, never the panel's."""

    def scene(self, body):
        from test_assistant_video_js import SHELL

        return run(SHELL + ROOM + body, sources=("store", "shell"))

    def test_a_picture_chosen_in_the_room_goes_on_the_rooms_draft(self):
        found = self.scene("""
            shell.picked({name: "cat.png", type: "image/png"}, room);
            settled().then(() => console.log(JSON.stringify({calls, room: roomDraft.attachment,
                                                             panel: draft.attachment,
                                                             KEY: NS.conversationKey("Ada", "p1")})));
        """)
        # For the room's own thread, whichever is on screen when its upload ends.
        assert [call for call in found["calls"] if call[0] != "open"] == [
            ["room-add", "uploading", None, found["KEY"]], ["room-upload", "cat.png"],
            ["room-update", "ready", "pic-1", found["KEY"]]]
        assert found["room"]["token"] == "pic-1" and found["panel"] is None

    def test_a_video_chosen_in_the_room_is_cut_for_the_rooms_thread(self):
        found = self.scene("""
            shell.picked({name: "beach.mp4", type: "video/mp4"}, room);
            settled().then(() => console.log(JSON.stringify({calls, KEY: NS.conversationKey("Ada", "p1"),
                                                             panel: draft.attachment})));
        """)
        assert found["calls"][-1] == ["room-set", "ready", "clip-1", found["KEY"]]
        assert found["panel"] is None

    def test_the_rooms_cross_takes_its_own_attachment_off(self):
        found = self.scene("""
            roomDraft.attachment = {token: "pic-1", state: "ready"};
            draft.attachment = {token: "panel-1", state: "ready"};
            shell.dropAttachment("k", room);
            console.log(JSON.stringify({calls, room: roomDraft.attachment, panel: draft.attachment}));
        """)
        deleted = [call for call in found["calls"] if call[0] == "fetch"]
        assert len(deleted) == 1 and deleted[0][1].endswith("/attachments/pic-1")
        assert deleted[0][3] == {"x-mc-conversation-key": "room"}
        assert found["room"] is None and found["panel"] == {"token": "panel-1", "state": "ready"}
