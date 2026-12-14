"""Several pictures in one message: the store and the panel, executed under node.

2026-12-10: the user asked for several pictures in one message -- picked together
from the paperclip, pasted together, or picked from the @image list -- where a
message had carried one, and a second picture took the first one's place. A draft
keeps the first as its ``attachment``, the shape every view has always read, and the
rest after it in ``more`` (``javascript/forge_assistant_store.js``); the server takes
at most eight in a message, and a video goes alone in its message.

The store's draft and what Send sends of it are held here, and the panel's half
(``javascript/forge_assistant.js``): the paperclip and a paste take several files,
the chip draws every picture with a ✕ of its own, Send waits for every one, and a
message of several is drawn with every picture. The studio's and Conversation+'s
halves, which draw what the store keeps, are ``tests/test_several_pictures_page.py``'s.
"""

from __future__ import annotations

from test_assistant_js import run
from test_assistant_sticks_js import scenario

# A store on Ada's thread t1, and the addresses the page made and let go of.
STORE = """
const made = [];
const revoked = [];
URL.createObjectURL = (file) => { const address = "blob:" + (file.name || "nameless"); made.push(address);
    return address; };
URL.revokeObjectURL = (address) => revoked.push(address);
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
const KEY = NS.conversationKey("Ada", "t1");
const picture = (id, more) => Object.assign({localId: id, state: "ready", token: "tok-" + id, name: id + ".png",
                                             preview: "blob:" + id}, more || {});
const held = (key) => { const draft = store.draft(key);
    return [draft.attachment].concat(draft.more || []).filter(Boolean).map((one) => one.localId); };
let announced = 0;
store.subscribeState(() => { announced += 1; });
"""


def store_scene(body: str):
    return run(STORE + body, sources=("store",))


class TestTheDraftKeepsEveryPicture:
    def test_a_draft_with_nothing_in_it_has_the_shape_every_view_reads(self):
        """The first as ``attachment`` and the rest as ``more``, a list from the start,
        in the draft a view asks the store for and in the one a snapshot hands it."""
        found = store_scene("""
            const shown = store.snapshot().draft;
            const asked = store.draft(NS.conversationKey("Ada", "t5"));
            console.log(JSON.stringify({shown, asked}));
        """)

        empty = {"text": "", "attachment": None, "more": [], "draftVersion": 0, "pendingTranscripts": [],
                 "editBuffer": None}
        assert found == {"shown": empty, "asked": empty}

    def test_pictures_are_added_after_the_first_in_the_order_they_came(self):
        found = store_scene("""
            const before = announced;
            const answers = ["a", "b", "c"].map((id) => store.addAttachment(picture(id)));
            const view = store.snapshot().draft;
            console.log(JSON.stringify({answers, held: held(), first: view.attachment.localId,
                                        more: view.more.map((one) => one.localId), told: announced - before,
                                        revoked}));
        """)

        # Every view is told of each.
        assert found == {"answers": [True, True, True], "held": ["a", "b", "c"], "first": "a",
                         "more": ["b", "c"], "told": 3, "revoked": []}

    def test_a_ninth_is_refused_and_nothing_changes(self):
        found = store_scene("""
            for (let n = 1; n <= 8; n += 1) store.addAttachment(picture("p" + n));
            const before = announced;
            const ninth = store.addAttachment(picture("p9"));
            const after = {ninth, held: held(), told: announced - before, revoked: revoked.slice()};
            // A video takes the place of all eight: it goes alone, and is never refused.
            const video = store.addAttachment(picture("clip", {kind: "video"}));
            console.log(JSON.stringify(Object.assign(after, {video, alone: held()})));
        """)

        assert found["ninth"] is False
        assert found["held"] == ["p" + str(n) for n in range(1, 9)]
        assert found["told"] == 0 and found["revoked"] == []
        assert found["video"] is True and found["alone"] == ["clip"]

    def test_one_that_failed_gives_way_and_is_not_counted(self):
        found = store_scene("""
            store.addAttachment(picture("a"));
            store.addAttachment(picture("b", {state: "failed", reason: "Too large."}));
            store.addAttachment(picture("c"));
            const first = held();
            // Seven ready and one failed: an eighth takes the failed one's place.
            store.clearAttachments();
            for (let n = 1; n <= 7; n += 1) store.addAttachment(picture("p" + n));
            store.addAttachment(picture("bad", {state: "failed"}));
            const eighth = store.addAttachment(picture("p8"));
            console.log(JSON.stringify({first, eighth, held: held(), revoked}));
        """)

        assert found["first"] == ["a", "c"]
        assert found["eighth"] is True
        assert found["held"] == ["p" + str(n) for n in range(1, 9)]
        # The failed ones' pictures are let go of as they give way.
        assert "blob:b" in found["revoked"] and "blob:bad" in found["revoked"]

    def test_a_video_goes_alone_and_a_picture_takes_a_videos_place(self):
        found = store_scene("""
            store.addAttachment(picture("a"));
            store.addAttachment(picture("b"));
            store.addAttachment(picture("clip", {kind: "video"}));
            const video = held();
            const pictures = revoked.slice();
            store.addAttachment(picture("c"));
            console.log(JSON.stringify({video, pictures, after: held(), revoked}));
        """)

        assert found["video"] == ["clip"]
        assert found["pictures"] == ["blob:a", "blob:b"]
        assert found["after"] == ["c"]
        assert found["revoked"] == ["blob:a", "blob:b", "blob:clip"]

    def test_a_picture_of_the_threads_own_keeps_its_copy(self):
        """One attached by a hold (``ref``) carries a copy of what a card shows: never
        let go of, as it is taken off or given way."""
        found = store_scene("""
            store.addAttachment(picture("mine", {ref: {kind: "image", number: 3}, token: undefined,
                                                 preview: "blob:shown-on-the-card"}));
            store.addAttachment(picture("a"));
            store.removeAttachment("mine");
            store.addAttachment(picture("held", {ref: {kind: "image", number: 4}, token: undefined,
                                                 preview: "blob:also-shown"}));
            store.clearAttachments();
            console.log(JSON.stringify(revoked));
        """)

        assert found == ["blob:a"]

    def test_an_attachment_with_no_picture_lets_go_of_nothing(self):
        found = store_scene("""
            store.addAttachment(picture("a", {preview: ""}));
            store.removeAttachment("a");
            console.log(JSON.stringify(revoked));
        """)

        assert found == []


class TestOneIsChangedOrTakenOffByItsIdentity:
    def test_an_upload_that_ends_is_put_in_its_own_place(self):
        found = store_scene("""
            store.addAttachment(picture("a", {state: "uploading", token: undefined}));
            store.addAttachment(picture("b", {state: "uploading", token: undefined}));
            const before = announced;
            const second = store.updateAttachment("b", picture("b"));
            const told = announced - before;
            const gone = store.updateAttachment("nobody", picture("nobody"));
            const draft = store.draft();
            console.log(JSON.stringify({second, gone, told, quiet: announced - before - told, held: held(),
                                        states: [draft.attachment.state, draft.more[0].state],
                                        token: draft.more[0].token, revoked}));
        """)

        assert found["second"] is True and found["gone"] is False
        assert found["told"] == 1 and found["quiet"] == 0
        assert found["held"] == ["a", "b"]
        assert found["states"] == ["uploading", "ready"]
        assert found["token"] == "tok-b"
        # The same picture, so nothing is let go of.
        assert found["revoked"] == []

    def test_a_change_of_picture_lets_go_of_the_old_one(self):
        found = store_scene("""
            store.addAttachment(picture("a"));
            store.updateAttachment("a", picture("a", {preview: "blob:new"}));
            console.log(JSON.stringify({revoked, preview: store.draft().attachment.preview}));
        """)

        assert found == {"revoked": ["blob:a"], "preview": "blob:new"}

    def test_taking_one_off_leaves_the_others_and_the_next_is_first(self):
        found = store_scene("""
            ["a", "b", "c"].forEach((id) => store.addAttachment(picture(id)));
            const first = store.removeAttachment("a");
            const afterFirst = held();
            const last = store.removeAttachment("c");
            const before = announced;
            const nobody = store.removeAttachment("a");
            console.log(JSON.stringify({first: first.localId, afterFirst, last: last.localId, nobody,
                                        quiet: announced - before, held: held(), revoked}));
        """)

        assert found == {"first": "a", "afterFirst": ["b", "c"], "last": "c", "nobody": None, "quiet": 0,
                         "held": ["b"], "revoked": ["blob:a", "blob:c"]}

    def test_the_first_set_in_place_keeps_the_rest_and_taken_off_the_next_is_first(self):
        """``setAttachment``, the one every caller before several pictures knew: the
        first put in place of the one there, and ``null`` taking it off."""
        found = store_scene("""
            ["a", "b", "c"].forEach((id) => store.addAttachment(picture(id)));
            store.setAttachment(picture("z"));
            const replaced = held();
            store.setAttachment(null);
            const promoted = held();
            store.setAttachment(picture("clip", {kind: "video"}));
            console.log(JSON.stringify({replaced, promoted, video: held(), revoked}));
        """)

        assert found["replaced"] == ["z", "b", "c"]
        assert found["promoted"] == ["b", "c"]
        assert found["video"] == ["clip"]
        assert found["revoked"] == ["blob:a", "blob:z", "blob:b", "blob:c"]

    def test_clearing_takes_everything_off_and_says_what_was_there(self):
        found = store_scene("""
            ["a", "b"].forEach((id) => store.addAttachment(picture(id)));
            const before = announced;
            const gone = store.clearAttachments().map((one) => one.localId);
            const draft = store.draft();
            console.log(JSON.stringify({gone, held: held(), told: announced - before, revoked,
                                        first: draft.attachment, more: draft.more}));
        """)

        assert found == {"gone": ["a", "b"], "held": [], "told": 1, "revoked": ["blob:a", "blob:b"],
                         "first": None, "more": []}

    def test_each_conversation_keeps_its_own(self):
        found = store_scene("""
            const other = NS.conversationKey("Ada", "t2");
            store.addAttachment(picture("a"), other);
            store.addAttachment(picture("b"));
            console.log(JSON.stringify({here: held(), there: held(other)}));
        """)

        assert found == {"here": ["b"], "there": ["a"]}


# What Send sends: one of a kind as a message always sent it, several as a list
# (mc_llm_conversation_ops).
SEND = """
store.refresh(); await answer(0, before);
const sendWith = async (attachments, words) => {
    attachments.forEach((one) => store.addAttachment(one));
    if (words !== undefined) store.setDraftText(words);
    const sending = store.submit(); await settle();
    const payload = asked[asked.length - 1].body.payload;
    return {payload, sending};
};
const upload = (id) => ({localId: id, state: "ready", token: "tok-" + id, name: id + ".png",
                         preview: "data:image/png;base64," + id});
const hold = (id, number, kind) => ({localId: id, state: "ready", ref: {kind: kind || "image", number},
                                     kind: kind === "video" ? "video" : "", name: "@image." + number,
                                     preview: "data:image/jpeg;base64," + id});
// What goes with the words: the payload's other keys (the voice, say) are not this test's.
const keys = (payload) => Object.keys(payload).filter((name) =>
    ["attachment_token", "attachment_tokens", "media"].indexOf(name) !== -1).sort();
"""


class TestSendCarriesThemAll:
    def test_one_upload_goes_by_its_token_as_it_always_did(self):
        found = scenario(SEND + """
            const {payload} = await sendWith([upload("a")], "one");
            console.log(JSON.stringify({keys: keys(payload), token: payload.attachment_token}));
        """)

        assert found == {"keys": ["attachment_token"], "token": "tok-a"}

    def test_several_uploads_go_as_a_list_in_the_order_they_were_added(self):
        found = scenario(SEND + """
            const {payload} = await sendWith([upload("a"), upload("b"), upload("c")], "three");
            console.log(JSON.stringify({keys: keys(payload), tokens: payload.attachment_tokens}));
        """)

        assert found == {"keys": ["attachment_tokens"], "tokens": ["tok-a", "tok-b", "tok-c"]}

    def test_several_held_go_as_a_list_of_numbers(self):
        found = scenario(SEND + """
            const {payload} = await sendWith([hold("h1", 3), hold("h2", "5")]);
            console.log(JSON.stringify({keys: keys(payload), media: payload.media}));
        """)

        assert found == {"keys": ["media"],
                         "media": [{"kind": "image", "number": 3}, {"kind": "image", "number": 5}]}

    def test_an_upload_and_a_held_one_each_go_in_their_own_shape(self):
        found = scenario(SEND + """
            const {payload} = await sendWith([hold("h1", 3), upload("a")], "both");
            console.log(JSON.stringify({keys: keys(payload), token: payload.attachment_token,
                                        media: payload.media}));
        """)

        assert found == {"keys": ["attachment_token", "media"], "token": "tok-a",
                         "media": {"kind": "image", "number": 3}}

    def test_a_held_video_goes_as_a_video(self):
        found = scenario(SEND + """
            const {payload} = await sendWith([hold("v", 2, "video")]);
            console.log(JSON.stringify(payload.media));
        """)

        assert found == {"kind": "video", "number": 2}

    def test_one_of_another_threads_names_that_thread(self):
        # 2026-12-14: a hold in the Gallery on another thread's picture sends its number
        # and its thread; the server attaches the file it keeps.
        found = scenario(SEND + """
            const other = hold("g", 4); other.ref.thread = "20261214-120000-abcdef";
            const {payload} = await sendWith([hold("h1", 3), other]);
            console.log(JSON.stringify(payload.media));
        """)

        assert found == [{"kind": "image", "number": 3},
                         {"kind": "image", "number": 4, "thread": "20261214-120000-abcdef"}]

    def test_only_what_is_ready_goes_and_what_is_not_waits_for_the_next(self):
        found = scenario(SEND + """
            const {payload, sending} = await sendWith(
                [upload("a"), {localId: "b", state: "uploading", name: "b.png", preview: "blob:b"}], "words");
            await answer(asked.length - 1, accepted); await sending;
            const draft = store.draft(key);
            console.log(JSON.stringify({keys: keys(payload), left: draft.attachment && draft.attachment.localId,
                                        more: draft.more.length}));
        """)

        assert found == {"keys": ["attachment_token"], "left": "b", "more": 0}

    def test_once_accepted_what_was_sent_is_taken_off_even_with_words_typed_meanwhile(self):
        """The words typed while Send was on its way are the next message's; the
        pictures it carried went with it and are not sent twice -- but a picture added
        meanwhile is the next message's too, and so are two, each in its place."""
        found = scenario(SEND + """
            const {sending} = await sendWith([upload("a"), upload("b")], "first");
            store.setDraftText("typed while it was in flight");
            store.addAttachment(upload("c"));
            store.addAttachment(upload("d"));
            await answer(asked.length - 1, accepted); await sending;
            const draft = store.draft(key);
            console.log(JSON.stringify({text: draft.text,
                                        held: [draft.attachment].concat(draft.more).filter(Boolean)
                                            .map((one) => one.localId)}));
        """)

        assert found == {"text": "typed while it was in flight", "held": ["c", "d"]}

    def test_your_message_is_drawn_with_every_picture_you_saw_uploads_first(self):
        found = scenario(SEND + """
            const {sending} = await sendWith([hold("h1", 3), upload("a"), upload("b")], "These");
            await answer(asked.length - 1, accepted); await sending;
            const row = store.snapshot().conversation.messages[2];
            console.log(JSON.stringify(row.attachment));
        """)

        # The order the server puts them on the message: uploads, then holds.
        assert found == {"url": "data:image/png;base64,a", "available": True, "name": "",
                         "more": [{"url": "data:image/png;base64,b", "available": True, "name": ""},
                                  {"url": "data:image/jpeg;base64,h1", "available": True, "name": ""}]}

    def test_a_message_of_one_picture_is_drawn_as_it_always_was(self):
        found = scenario(SEND + """
            const {sending} = await sendWith([upload("a")], "This");
            await answer(asked.length - 1, accepted); await sending;
            console.log(JSON.stringify(store.snapshot().conversation.messages[2].attachment));
        """)

        assert found == {"url": "data:image/png;base64,a", "available": True, "name": ""}

    def test_pictures_alone_are_a_message_too(self):
        found = scenario(SEND + """
            store.keepSent(key, accepted, "", ["data:image/png;base64,a", "", "data:image/png;base64,b"]);
            const row = store.snapshot().conversation.messages[2];
            console.log(JSON.stringify({text: row.text, url: row.attachment.url,
                                        more: row.attachment.more.map((one) => one.url)}));
        """)

        assert found == {"text": "", "url": "data:image/png;base64,a", "more": ["data:image/png;base64,b"]}


# The panel's half: a shell on the real store, its uploads, the page's requests
# and what it says, kept.
PANEL = STORE + """
const calls = [];
globalThis.confirmAnswer = true;
globalThis.confirm = (text) => { calls.push(["confirm", text]); return globalThis.confirmAnswer; };
globalThis.fetch = (url, init) => { calls.push(["fetch", url, init.method]); return Promise.resolve({ok: true}); };
store.headers = () => ({"x-mc-conversation-key": "k"});
let uploaded = 0;
globalThis.uploadAnswer = (file) => Promise.resolve({token: "tok-" + file.name, name: "server-" + file.name});
store.upload = (file) => { uploaded += 1; calls.push(["upload", file.name]); return globalThis.uploadAnswer(file); };
const shell = Object.create(NS.Shell.prototype);
shell.store = store;
shell.tell = (text, kind) => calls.push(["tell", text, kind]);
globalThis.mcVideoTrimmer = {
    open: (what) => { calls.push(["trim", what.name]);
        return Promise.resolve({token: "clip-1", name: what.name, video: {seconds: 5, frames: 10, tokens: 900}}); },
    isVideo: (file) => String(file.type || "").startsWith("video/"),
};
const file = (name, type) => ({name, type: type || "image/png"});
const settled = async () => { for (let turn = 0; turn < 12; turn += 1) await null; };
const states = () => { const draft = store.draft(KEY);
    return [draft.attachment].concat(draft.more || []).filter(Boolean)
        .map((one) => [one.name, one.state, one.token || null]); };
"""


def panel_scene(body: str):
    return run(PANEL + "(async () => {\n" + body + "\n})();", sources=("store", "shell"))


class TestThePaperclipTakesSeveral:
    def test_every_picture_picked_is_added_and_uploaded_in_order(self):
        found = panel_scene("""
            shell.pickFiles([file("a.png"), file("b.png"), file("c.png")]);
            const uploading = states();
            await settled();
            console.log(JSON.stringify({uploading, ready: states(), calls}));
        """)

        assert found["uploading"] == [["a.png", "uploading", None], ["b.png", "uploading", None],
                                      ["c.png", "uploading", None]]
        # Each by the name the server gave it, and its token.
        assert found["ready"] == [["server-a.png", "ready", "tok-a.png"], ["server-b.png", "ready", "tok-b.png"],
                                  ["server-c.png", "ready", "tok-c.png"]]
        assert [call for call in found["calls"] if call[0] == "tell"] == []

    def test_a_picture_with_no_name_is_called_image_and_keeps_its_name_where_the_server_gives_none(self):
        found = panel_scene("""
            globalThis.uploadAnswer = () => Promise.resolve({token: "t"});
            shell.pickFiles([{type: "image/png"}, file("b.png")]);
            await settled();
            console.log(JSON.stringify(states()));
        """)

        assert found == [["Image", "ready", "t"], ["b.png", "ready", "t"]]

    def test_a_video_picked_with_pictures_goes_alone_and_says_so(self):
        found = panel_scene("""
            shell.pickFiles([file("a.png"), file("beach.mp4", "video/mp4"), file("b.png")]);
            await settled();
            const draft = store.draft(KEY);
            console.log(JSON.stringify({calls, held: states(), kind: draft.attachment.kind}));
        """)

        assert ["tell", "A video goes alone in its message, so only the video was taken.", "info"] in found["calls"]
        assert ["trim", "beach.mp4"] in found["calls"]
        assert not any(call[0] == "upload" for call in found["calls"])
        assert found["held"] == [["beach.mp4", "ready", "clip-1"]] and found["kind"] == "video"

    def test_a_video_is_known_by_the_trimmers_own_rule(self):
        """A file the trimmer reads as a video is one, whatever type the browser gave
        it -- a .mkv picked on a system that names no type, say."""
        found = panel_scene("""
            globalThis.mcVideoTrimmer.isVideo = (one) => /\\.mkv$/.test(one.name);
            shell.pickFiles([file("clip.mkv", "")]);
            await settled();
            console.log(JSON.stringify(calls.filter((call) => call[0] === "trim" || call[0] === "upload")));
        """)

        assert found == [["trim", "clip.mkv"]]

    def test_a_video_alone_says_nothing_of_others(self):
        found = panel_scene("""
            shell.pickFiles([file("beach.mp4", "video/mp4")]);
            await settled();
            console.log(JSON.stringify(calls.filter((call) => call[0] === "tell")));
        """)

        assert found == []

    def test_past_eight_it_says_so_once_and_lets_go_of_what_it_made_for_the_refused(self):
        found = panel_scene("""
            for (let n = 1; n <= 7; n += 1) store.addAttachment(picture("p" + n));
            shell.pickFiles([file("x.png"), file("y.png"), file("z.png")]);
            await settled();
            console.log(JSON.stringify({held: held(), told: calls.filter((call) => call[0] === "tell"),
                                        uploads: calls.filter((call) => call[0] === "upload").map((c) => c[1]),
                                        made, revoked}));
        """)

        assert found["held"][-1] != "p7" and len(found["held"]) == 8
        assert found["uploads"] == ["x.png"]
        assert found["told"] == [["tell", "A message carries at most 8 pictures.", "info"]]
        # The picture made for the refused one is let go of; the third is never read.
        assert found["made"] == ["blob:x.png", "blob:y.png"]
        assert found["revoked"] == ["blob:y.png"]

    def test_a_video_attached_is_replaced_once_you_say_so_and_given_up(self):
        found = panel_scene("""
            store.addAttachment(picture("clip", {kind: "video"}));
            globalThis.confirmAnswer = false;
            shell.pickFiles([file("a.png"), file("b.png")]);
            await settled();
            const kept = held();
            globalThis.confirmAnswer = true;
            shell.pickFiles([file("a.png"), file("b.png")]);
            await settled();
            console.log(JSON.stringify({kept, after: states(), calls}));
        """)

        assert found["kept"] == ["clip"]
        assert [call for call in found["calls"] if call[0] == "confirm"] == [
            ["confirm", "Replace the video already attached to this message?"]] * 2
        assert [call for call in found["calls"] if call[0] == "fetch"] == [
            ["fetch", "/model-chain/conversation/v2/attachments/tok-clip", "DELETE"]]
        assert found["after"] == [["server-a.png", "ready", "tok-a.png"], ["server-b.png", "ready", "tok-b.png"]]

    def test_a_video_that_failed_is_replaced_without_asking(self):
        found = panel_scene("""
            store.addAttachment(picture("clip", {kind: "video", state: "failed"}));
            shell.pickFiles([file("a.png")]);
            await settled();
            console.log(JSON.stringify({confirms: calls.filter((call) => call[0] === "confirm"), held: states()}));
        """)

        assert found == {"confirms": [], "held": [["server-a.png", "ready", "tok-a.png"]]}

    def test_an_upload_taken_off_on_its_way_is_given_up_when_it_lands(self):
        found = panel_scene("""
            let land = null;
            globalThis.uploadAnswer = (one) => new Promise((resolve) => { land = () => resolve({token: "late"}); });
            shell.pickFiles([file("a.png")]);
            store.removeAttachment(store.draft(KEY).attachment.localId);
            land(); await settled();
            console.log(JSON.stringify({held: held(), fetched: calls.filter((call) => call[0] === "fetch")}));
        """)

        assert found == {"held": [], "fetched": [["fetch", "/model-chain/conversation/v2/attachments/late",
                                                   "DELETE"]]}

    def test_an_upload_that_lands_is_not_given_up(self):
        found = panel_scene("""
            shell.pickFiles([file("a.png")]);
            await settled();
            console.log(JSON.stringify(calls.filter((call) => call[0] === "fetch")));
        """)

        assert found == []

    def test_an_upload_that_fails_says_why_on_its_own_and_leaves_the_others(self):
        found = panel_scene("""
            globalThis.uploadAnswer = (one) => one.name === "b.png" ? Promise.reject(new Error("Too large."))
                : one.name === "c.png" ? Promise.reject(null) : Promise.resolve({token: "t"});
            shell.pickFiles([file("a.png"), file("b.png"), file("c.png")]);
            await settled();
            const draft = store.draft(KEY);
            console.log(JSON.stringify({held: states(), reasons: draft.more.map((one) => one.reason)}));
        """)

        assert found["held"] == [["a.png", "ready", "t"], ["b.png", "failed", None], ["c.png", "failed", None]]
        assert found["reasons"] == ["Too large.", "That picture could not be used."]

    def test_an_upload_lands_in_the_conversation_it_was_picked_for(self):
        found = panel_scene("""
            let land = null;
            globalThis.uploadAnswer = () => new Promise((resolve) => { land = () => resolve({token: "t"}); });
            shell.pickFiles([file("a.png")]);
            store.selection = {character: "Ada", thread: "t2", epoch: "y"};
            land(); await settled();
            console.log(JSON.stringify({there: states(), here: held(NS.conversationKey("Ada", "t2"))}));
        """)

        assert found == {"there": [["a.png", "ready", "t"]], "here": []}

    def test_a_paste_of_several_pictures_adds_them_all_and_leaves_the_words(self):
        found = panel_scene("""
            let stopped = 0;
            const item = (kind, type, name) => ({kind, type, getAsFile: () => (name ? file(name, type) : null)});
            shell.paste({preventDefault: () => { stopped += 1; }, clipboardData: {items: [
                item("string", "text/plain"), item("file", "image/png", "a.png"),
                item("file", "image/jpeg", "b.jpg"), item("file", "image/png", null)]}});
            await settled();
            console.log(JSON.stringify({stopped, held: states().map((one) => one[0])}));
        """)

        assert found == {"stopped": 1, "held": ["server-a.png", "server-b.jpg"]}

    def test_the_room_hears_what_happened_on_its_own_line(self):
        found = panel_scene("""
            const said = [];
            const tell = (text, kind) => said.push([text, kind]);
            for (let n = 1; n <= 8; n += 1) store.addAttachment(picture("p" + n));
            shell.picked(file("x.png"), undefined, tell);
            await settled();
            // And what the trimmer's way says of a video, there too.
            globalThis.mcVideoTrimmer = undefined;
            shell.pickFiles([file("beach.mp4", "video/mp4"), file("y.png")], undefined, tell);
            await settled();
            console.log(JSON.stringify({said, panel: calls.filter((call) => call[0] === "tell")}));
        """)

        assert found == {"said": [["A message carries at most 8 pictures.", "info"],
                                  ["A video goes alone in its message, so only the video was taken.", "info"],
                                  ["The video trimmer did not load. Reload the page.", "warn"]],
                         "panel": []}


class TestAVideoGoesAlone:
    def test_a_video_replaces_every_picture_once_you_say_so_and_gives_each_up(self):
        found = panel_scene("""
            store.addAttachment(picture("a"));
            store.addAttachment(picture("held", {ref: {kind: "image", number: 3}, token: undefined}));
            store.addAttachment(picture("b"));
            const attached = await shell.stageVideo({file: file("beach.mp4", "video/mp4"), name: "beach.mp4"});
            console.log(JSON.stringify({held: states(), calls, token: attached.token}));
        """)

        assert [call for call in found["calls"] if call[0] == "confirm"] == [
            ["confirm", "Replace what is already attached to this message?"]]
        # Every upload it replaces is given up; the held picture had nothing staged.
        assert [call[1] for call in found["calls"] if call[0] == "fetch"] == [
            "/model-chain/conversation/v2/attachments/tok-a", "/model-chain/conversation/v2/attachments/tok-b"]
        assert found["held"] == [["beach.mp4", "ready", "clip-1"]]


    def test_a_picture_whose_upload_failed_gives_way_to_a_video_without_asking(self):
        found = panel_scene("""
            store.addAttachment(picture("a", {state: "failed", token: undefined, reason: "Too large."}));
            const attached = await shell.stageVideo({file: file("beach.mp4", "video/mp4"), name: "beach.mp4"});
            console.log(JSON.stringify({asked: calls.filter((call) => call[0] === "confirm" || call[0] === "fetch"),
                                        held: states(), token: attached.token}));
        """)

        assert found == {"asked": [], "held": [["beach.mp4", "ready", "clip-1"]], "token": "clip-1"}


class TestTheCrossesTakeOffOneEach:
    def test_one_taken_off_by_its_identity_is_given_up_and_the_others_stay(self):
        found = panel_scene("""
            ["a", "b", "c"].forEach((id) => store.addAttachment(picture(id)));
            shell.dropAttachment(undefined, undefined, "b");
            const middle = held();
            shell.dropAttachment();
            console.log(JSON.stringify({middle, first: held(), fetched: calls.filter((c) => c[0] === "fetch")}));
        """)

        assert found["middle"] == ["a", "c"]
        assert found["first"] == ["c"]
        assert found["fetched"] == [["fetch", "/model-chain/conversation/v2/attachments/tok-b", "DELETE"],
                                    ["fetch", "/model-chain/conversation/v2/attachments/tok-a", "DELETE"]]

    def test_one_no_longer_there_takes_nothing_off(self):
        found = panel_scene("""
            ["a", "b"].forEach((id) => store.addAttachment(picture(id)));
            shell.dropAttachment(undefined, undefined, "gone");
            console.log(JSON.stringify({held: held(), fetched: calls.filter((c) => c[0] === "fetch")}));
        """)

        assert found == {"held": ["a", "b"], "fetched": []}


class TestSendWaitsForEveryPicture:
    def test_every_picture_has_to_be_ready(self):
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            const view = (attachment, more, text) => ({ready: true, conversation: {}, operation: null,
                                                       draft: {text: text || "", attachment, more}});
            const ready = {state: "ready"};
            console.log(JSON.stringify([
                shell.canSend(view(ready, [ready, ready])),
                shell.canSend(view(ready, [{state: "uploading"}], "words")),
                shell.canSend(view(ready, [ready, {state: "failed"}], "words")),
                shell.canSend(view(null, [])),
                shell.canSend(view(null, [], "words")),
                shell.canSend(view(ready)),
            ]));
        """)

        assert found == [True, False, False, False, True, True]


# The chip, as the panel draws it from a draft.
CHIP = """
const shell = Object.create(NS.Shell.prototype);
const dropped = [];
shell.dropAttachment = (key, into, localId) => dropped.push([key === undefined ? null : key,
                                                              into === undefined ? null : into,
                                                              localId === undefined ? null : localId]);
shell.nodes = {chip: document.createElement("div")};
const first = {localId: "a", state: "ready", token: "t-a", name: "a.png", preview: "blob:a"};
const others = [{localId: "b", state: "ready", token: "t-b", name: "b.png", preview: "blob:b"},
                {localId: "c", state: "uploading", name: "c.png", preview: "blob:c"},
                {localId: "d", state: "failed", name: "d.png", preview: "", reason: "Too large."}];
const byClass = (node, name) => node.children.find((child) => child.className === name);
const press = (node) => (node.handlers.click || []).forEach((fn) => fn({}));
const drawn = (chip) => { const row = byClass(chip, "forge-assistant-chip-more");
    return row ? row.children.map((item) => {
        const image = byClass(item, "forge-assistant-chip-extra-thumb");
        const words = byClass(item, "forge-assistant-chip-extra-name");
        const cross = byClass(item, "forge-assistant-chip-extra-remove");
        return {state: item.dataset.state, title: item.title, image: image ? [image.src, image.alt] : null,
                words: words ? words.textContent : null, cross: cross.textContent,
                type: cross.type, label: cross.getAttribute("aria-label")};
    }) : null; };
"""


class TestTheChip:
    def test_the_first_is_drawn_as_it_always_was_and_the_others_after_it(self):
        found = run(CHIP + """
            shell.renderChip(first, others);
            const chip = shell.nodes.chip;
            console.log(JSON.stringify({
                order: chip.children.map((child) => child.className),
                said: byClass(chip, "forge-assistant-chip-state").textContent,
                others: drawn(chip)}));
        """)

        assert found["order"] == ["forge-assistant-thumb", "forge-assistant-chip-state",
                                  "forge-assistant-icon-button", "forge-assistant-chip-more"]
        assert found["said"] == "Ready"
        assert found["others"] == [
            {"state": "ready", "title": "b.png", "image": ["blob:b", "b.png"], "words": None, "cross": "✕",
             "type": "button", "label": "Remove attached image 2"},
            {"state": "uploading", "title": "c.png · Uploading…", "image": ["blob:c", "c.png"], "words": None,
             "cross": "✕", "type": "button", "label": "Remove attached image 3 (Uploading…)"},
            {"state": "failed", "title": "d.png · Too large.", "image": None, "words": "d.png", "cross": "✕",
             "type": "button", "label": "Remove attached image 4 (Too large.)"}]

    def test_each_cross_takes_off_its_own(self):
        found = run(CHIP + """
            shell.renderChip(first, others);
            const chip = shell.nodes.chip;
            press(byClass(chip, "forge-assistant-icon-button"));
            byClass(chip, "forge-assistant-chip-more").children.forEach((item) =>
                press(byClass(item, "forge-assistant-chip-extra-remove")));
            console.log(JSON.stringify(dropped));
        """)

        assert found == [[None, None, None], [None, None, "b"], [None, None, "c"], [None, None, "d"]]

    def test_one_picture_alone_has_no_row_of_others(self):
        found = run(CHIP + """
            shell.renderChip(first, []);
            const alone = shell.nodes.chip.children.map((child) => child.className);
            // A view handed none at all, as one before several pictures was.
            shell.nodes.chip = document.createElement("div");
            shell.renderChip(first);
            console.log(JSON.stringify({alone, without: shell.nodes.chip.children.map((child) => child.className)}));
        """)

        assert found["alone"] == ["forge-assistant-thumb", "forge-assistant-chip-state",
                                  "forge-assistant-icon-button"]
        assert found["without"] == found["alone"]

    def test_it_is_drawn_again_only_when_one_of_them_changed(self):
        found = run(CHIP + """
            // The harness's innerHTML empties nothing, so every drawing adds its own:
            // how many children there are says how many times it was drawn.
            const chip = shell.nodes.chip;
            const drawings = [];
            const render = (one, more) => { shell.renderChip(one, more); drawings.push(chip.children.length); };
            render(first, others);
            render(Object.assign({}, first), others.map((one) => Object.assign({}, one)));
            render(first, [others[0], Object.assign({}, others[1], {state: "ready"}), others[2]]);
            render(first, [others[0], others[1]]);
            render(first, [others[0], others[1]]);
            console.log(JSON.stringify(drawings));
        """)

        # Drawn, the same again, an upload that ended, one taken off, the same again.
        assert found == [4, 4, 8, 12, 12]


class TestAMessageOfSeveral:
    def test_every_picture_is_drawn_in_a_row_each_fetched_for_itself(self):
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            const asked = [];
            shell.store = {picture: (url) => { asked.push(url); return Promise.resolve("blob:" + url); }};
            const several = shell.messagePictures({url: "/a", available: true, name: "",
                more: [{url: "/b", available: true, name: ""}, {url: "", available: false, name: ""}]});
            const one = shell.messagePictures({url: "/a", available: true, name: ""});
            Promise.resolve().then(() => Promise.resolve()).then(() => {
                console.log(JSON.stringify({
                    row: several.className,
                    figures: several.children.map((figure) => [figure.tagName, figure.className]),
                    one: [one.tagName, one.className], asked}));
            });
        """)

        assert found["row"] == "forge-assistant-attachments"
        assert found["figures"] == [["FIGURE", "forge-assistant-attachment"],
                                    ["FIGURE", "forge-assistant-attachment"],
                                    ["FIGURE", "forge-assistant-attachment"]]
        # A message of one picture is its one figure, as it always was.
        assert found["one"] == ["FIGURE", "forge-assistant-attachment"]
        assert found["asked"] == ["/a", "/b", "/a"]
