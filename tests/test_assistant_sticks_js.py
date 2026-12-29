"""Your message and the reply's words never leave the screen once shown (the store).

2026-12-10: "immediate after submit a reply, i often see my message disappear as
the LLM goes through its generating states. I want to make sure my reply sticks
when send it, and continue to see LLM reply in realtime building on page. Nothing
should disappear once shown. Most recent is always expected."

The page's store (``forge_assistant_store.js``) hands the Forge Assistant's panel,
the WanGP studio and Conversation+'s room the thread they draw. Three things took
words off the screen:

* the composer was emptied as Send was accepted, and the thread the store held
  until the next snapshot landed had no such message -- a reply streaming meanwhile
  was drawn in its place;
* a snapshot asked for earlier (an idle look, or one slowed by the server) could
  land after a newer one and replace it, and one asked before Send was accepted
  also ended the reply it never saw, so the reply vanished with your message;
* a reply that ended was gone until the snapshot with it saved arrived.

The view (``Store.snapshot().conversation``) now draws your message from the moment
Send is accepted until a snapshot holds it, a written reply until a snapshot
carries it, and only snapshots that are newer than what it shows. Each scenario
answers the store's requests itself, in the order the test says.
"""

from __future__ import annotations

import json

import pytest

from test_assistant_js import run

# A store on Ada's thread t1, its requests held until the scenario answers them.
SETUP = """
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
const key = NS.conversationKey("Ada", "t1");
const asked = [];
store.request = (path, options) => new Promise((resolve, reject) => {
    asked.push({path, body: options && options.body ? JSON.parse(options.body) : null, resolve, reject});
});
// The harness's setTimeout never runs (test_assistant_js): the scenarios settle on
// the engine's own queue, and wait out a clock with setImmediate.
const settle = () => new Promise((done) => setImmediate(done));
const wait = (ms) => new Promise((done) => { const end = Date.now() + ms;
    const tick = () => (Date.now() >= end ? done() : setImmediate(tick)); tick(); });
const message = (index, role, text) => ({index, role, text, active: 0, versions: [text]});
const thread = (revision, texts, operation) => ({
    conversation: {character: "Ada", thread_id: "t1", revision},
    messages: texts.map((text, index) => message(index, index % 2 ? "assistant" : "user", text)),
    operation: operation || null, failure: null});
const answer = (at, value) => { asked[at].resolve(value); return settle(); };
const drawn = () => { const view = store.snapshot();
    const conversation = view.conversation;
    return {rows: conversation ? conversation.messages.map((row) => [row.index, row.role, row.text,
                                                                     !!row.sending, !!row.provisional])
                               : null,
            revision: conversation && conversation.conversation && conversation.conversation.revision,
            live: !!view.operation, target: view.operation && view.operation.targetIndex,
            text: view.operation && view.operation.text, draft: view.draft.text, error: view.error}; };
const accepted = {ok: true, operation_id: "op1", phase: "accepted", revision: 5,
                  resulting_conversation: {character: "Ada", thread_id: "t1"},
                  target: {index: 3, kind: "append", version: 0}, speech_turn_id: ""};
let cursor = 0;
// As the server sends one: the revision beside the payload, never in it
// (mc_llm_conversation_feed; TestTheServersOwnEvents holds the two together).
const event = (kind, said, id) => { const {revision, ...payload} = said;
    return store.apply({protocol_version: 2, server_epoch: "e",
        stream_cursor: ++cursor, kind, operation_id: id || "op1", operation_seq: cursor,
        conversation_revision: revision === undefined ? null : revision,
        conversation: {character: "Ada", thread_id: "t1"}, payload}); };
// Ada's thread at revision 4: your first message and its reply.
const before = thread(4, ["Hi", "Hello"]);
const after = thread(5, ["Hi", "Hello", "And now?"],
                     {operation_id: "op1", phase: "generating", target_index: 3, result_revision: 5});
"""


def scenario(body: str) -> dict:
    return run(SETUP + "(async () => {\n" + body + "\n})();", sources=("store",))


class TestYourMessageStays:
    def test_it_is_drawn_from_the_moment_send_is_accepted_until_the_thread_holds_it(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            // The snapshot after Send (asked[2]) has not landed.
            const waiting = drawn();
            await answer(2, after);
            console.log(JSON.stringify({waiting, landed: drawn(), asked: asked.map((a) => a.path),
                                        kept: store.sent.size}));
        """)

        # The composer is emptied, and your message is where it goes, with no actions.
        assert found["waiting"]["draft"] == ""
        assert found["waiting"]["rows"] == [[0, "user", "Hi", False, False],
                                            [1, "assistant", "Hello", False, False],
                                            [2, "user", "And now?", True, False]]
        # Once the thread holds it, it is the thread's own.
        assert found["landed"]["rows"][-1] == [2, "user", "And now?", False, False]
        assert found["landed"]["revision"] == 5
        assert found["asked"][1] == "/commands"
        # Nothing of it is kept apart any longer.
        assert found["kept"] == 0

    def test_the_reply_being_written_goes_after_it_and_never_over_it(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            event("reply_patch", {text: "Let me", target_index: 3, phase: "generating"});
            console.log(JSON.stringify(drawn()));
        """)

        # Three rows, the third yours; the reply is drawn at its own place, the fourth.
        assert [row[2] for row in found["rows"]] == ["Hi", "Hello", "And now?"]
        assert found["live"] is True and found["target"] == 3 and found["text"] == "Let me"

    def test_a_send_refused_keeps_nothing_and_the_composer_keeps_your_words(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, {ok: false, error: {code: "INVALID_INPUT", message: "No."}}); await sent;
            console.log(JSON.stringify(drawn()));
        """)

        assert len(found["rows"]) == 2
        assert found["draft"] == "And now?"

    def test_only_a_message_added_at_the_threads_end_is_kept(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.keepSent(key, Object.assign({}, accepted, {target: {index: 1, kind: "version"}}), "x", "");
            const version = drawn().rows.length;
            store.keepSent(key, Object.assign({}, accepted, {target: {index: 0, kind: "append"}}), "x", "");
            const first = drawn().rows.length;
            store.keepSent(key, accepted, "", "");
            const empty = drawn().rows.length;
            // A snapshot that already holds it keeps nothing apart.
            store.keepSent(key, Object.assign({}, accepted, {revision: 4, target: {index: 2, kind: "append"}}), "x", "");
            const held = drawn().rows.length;
            console.log(JSON.stringify({version, first, empty, held, kept: store.sent.size}));
        """)

        assert found == {"version": 2, "first": 2, "empty": 2, "held": 2, "kept": 0}

    def test_a_thread_with_no_revision_to_compare_holds_it_once_it_reaches_its_place(self):
        found = scenario("""
            store.refresh(); await answer(0, Object.assign(thread(4, ["Hi", "Hello"]),
                {conversation: {character: "Ada", thread_id: "t1", revision: "f-1"}}));
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            const waiting = drawn().rows.length;
            await answer(2, Object.assign(thread(5, ["Hi", "Hello", "And now?"]),
                {conversation: {character: "Ada", thread_id: "t1", revision: "f-2"}}));
            console.log(JSON.stringify({waiting, landed: drawn().rows}));
        """)

        assert found["waiting"] == 3
        assert found["landed"][-1] == [2, "user", "And now?", False, False]

    def test_a_preview_the_page_does_not_hold_is_not_drawn_with_it(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("This one");
            store.setAttachment({localId: "a", state: "ready", token: "tok", preview: "https://elsewhere/p.jpg"});
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            console.log(JSON.stringify({attachment: store.snapshot().conversation.messages[2].attachment || null}));
        """)

        assert found["attachment"] is None

    def test_the_picture_you_sent_is_drawn_with_it_as_you_saw_it(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("This one");
            store.setAttachment({localId: "a", state: "ready", token: "tok", preview: "data:image/jpeg;base64,AAAA"});
            const sent = store.submit(); await settle();
            const command = asked[1].body;
            await answer(1, accepted); await sent;
            const row = store.snapshot().conversation.messages[2];
            const picture = await store.picture(row.attachment.url);
            console.log(JSON.stringify({token: command.payload.attachment_token, attachment: row.attachment,
                                        picture, fetched: asked.length}));
        """)

        assert found["token"] == "tok"
        assert found["attachment"] == {"url": "data:image/jpeg;base64,AAAA", "available": True, "name": ""}
        # The page's own picture is drawn as it is: nothing is fetched for it.
        assert found["picture"] == "data:image/jpeg;base64,AAAA"
        assert found["fetched"] == 3


class TestSnapshotsLandInOrder:
    def test_an_answer_asked_before_send_that_lands_after_the_newer_one_is_not_drawn(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.refresh();                       // asked[1]: an idle look, slow to answer
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(2, accepted); await sent;  // asked[3]: the snapshot after Send
            event("reply_patch", {text: "Let me", target_index: 3, phase: "generating"});
            await answer(3, after);
            await answer(1, thread(4, ["Hi", "Hello"]));
            console.log(JSON.stringify(drawn()));
        """)

        assert [row[2] for row in found["rows"]] == ["Hi", "Hello", "And now?"]
        assert found["revision"] == 5
        # Nor did it end the reply it never saw.
        assert found["live"] is True and found["text"] == "Let me"

    def test_an_answer_asked_before_send_that_lands_first_is_not_drawn_either(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.refresh();                       // asked[1], read before Send was accepted
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(2, accepted); await sent;
            event("reply_patch", {text: "Let me", target_index: 3, phase: "generating"});
            await answer(1, thread(4, ["Hi", "Hello"]));
            console.log(JSON.stringify(drawn()));
        """)

        assert [row[2] for row in found["rows"]] == ["Hi", "Hello", "And now?"]
        assert found["rows"][-1][3] is True
        assert found["live"] is True and found["text"] == "Let me"

    def test_an_older_answer_with_the_same_revision_is_not_drawn_over_a_newer_one(self):
        found = scenario("""
            store.refresh(); store.refresh();
            await answer(1, Object.assign(thread(4, ["Hi", "Hello"]), {failure: {operation_id: "f", status: "newer"}}));
            await answer(0, thread(4, ["Hi", "Hello"]));
            console.log(JSON.stringify({failure: store.snapshot().conversation.failure}));
        """)

        assert found["failure"] == {"operation_id": "f", "status": "newer"}

    def test_an_answer_asked_earlier_that_read_a_newer_revision_is_drawn(self):
        found = scenario("""
            store.refresh(); store.refresh();
            await answer(1, thread(4, ["Hi", "Hello"]));
            await answer(0, thread(6, ["Hi", "Hello", "More", "Sure"]));
            console.log(JSON.stringify(drawn()));
        """)

        assert found["revision"] == 6 and len(found["rows"]) == 4

    def test_a_file_gone_back_is_drawn_when_asked_after_the_newer_one_landed_and_only_then(self):
        found = scenario("""
            store.refresh(); store.refresh();
            await answer(0, thread(6, ["Hi", "Hello", "More", "Sure"]));
            // Asked before the revision-6 answer landed: both were on their way.
            await answer(1, thread(4, ["Hi", "Hello"]));
            const racing = drawn().revision;
            // Asked after it landed: the file itself went back.
            store.refresh(); await answer(2, thread(4, ["Hi", "Hello"]));
            console.log(JSON.stringify({racing, after: drawn().revision}));
        """)

        assert found == {"racing": 6, "after": 4}

    def test_a_thread_that_could_not_be_read_once_keeps_its_words_and_says_why(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.refresh();
            await answer(1, {conversation: null, messages: [],
                             error: {code: "SAVE_FAILED", message: "Could not read this conversation"}});
            const once = drawn();
            // A thread that was deleted is gone.
            store.refresh();
            await answer(2, {conversation: null, messages: [],
                             error: {code: "NOT_FOUND", message: "This conversation was deleted."}});
            console.log(JSON.stringify({once, deleted: drawn()}));
        """)

        assert len(found["once"]["rows"]) == 2
        assert found["once"]["error"] == "Could not read this conversation"
        assert found["deleted"]["rows"] == []
        assert found["deleted"]["error"] == "This conversation was deleted."

    def test_a_snapshot_asked_before_send_never_ends_the_reply_even_when_it_read_the_new_file(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.refresh();                       // asked[1]
            await wait(5);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(2, accepted); await sent;
            // It read the file after your message was written, before the reply
            // was running: a thread at revision 5 with nothing running.
            await answer(1, thread(5, ["Hi", "Hello", "And now?"]));
            console.log(JSON.stringify(drawn()));
        """)

        assert found["revision"] == 5
        assert found["live"] is True

    def test_a_snapshot_asked_after_a_reply_was_heard_of_still_ends_it(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            await answer(2, after);
            // Asked once the reply was known: it is over when the thread shows none running.
            await wait(5);
            store.refresh(); await answer(3, thread(5, ["Hi", "Hello", "And now?"]));
            console.log(JSON.stringify(drawn()));
        """)

        assert found["live"] is False


class TestTheReplysWordsStay:
    def test_a_reply_that_ended_written_is_drawn_until_a_snapshot_carries_it(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            await answer(2, after);
            event("operation_accepted", {phase: "accepted", revision: 5, target_index: 3});
            event("reply_patch", {text: "Let me see.", target_index: 3, phase: "generating"});
            // Saved, and still at work after it (the character describing a video):
            // where it began is still revision 5.
            event("operation_phase", {phase: "saving", status: "Describing the video…", revision: 6});
            event("operation_terminal", {phase: "completed", text: "Let me see.", revision: 6});
            // The snapshot asked on the end (asked[3]) has not landed.
            const ended = drawn();
            const writer = store.snapshot().conversation.messages[3].operation;
            await answer(3, thread(6, ["Hi", "Hello", "And now?", "Let me see."]));
            console.log(JSON.stringify({ended, writer, landed: drawn()}));
        """)

        assert found["ended"]["live"] is False
        # Which reply it is, so its gallery's frames are its own pictures alone.
        assert found["writer"] == "op1"
        # Drawn as it was while it was written: provisional, at its place.
        assert found["ended"]["rows"][-1] == [3, "assistant", "Let me see.", False, True]
        assert found["landed"]["rows"][-1] == [3, "assistant", "Let me see.", False, False]
        assert len(found["landed"]["rows"]) == 4

    def test_a_reply_that_ended_unwritten_is_not_kept(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            // The snapshot after Send (asked[2]) has not landed: the page shows
            // revision 4, older than where the reply began.
            event("reply_patch", {text: "Let me", target_index: 3, phase: "generating"});
            // Saving failed: it ends where it began, at the Send's own revision.
            event("operation_terminal", {phase: "save_failed", text: "Let me", revision: 5});
            console.log(JSON.stringify(drawn()));
        """)

        assert [row[2] for row in found["rows"]] == ["Hi", "Hello", "And now?"]

    def test_a_message_sent_right_after_a_reply_ended_goes_after_that_reply(self):
        found = scenario("""
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            let sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            await answer(2, after);
            event("operation_accepted", {phase: "accepted", revision: 5, target_index: 3});
            event("reply_patch", {text: "Let me see.", target_index: 3, phase: "generating"});
            event("operation_terminal", {phase: "completed", text: "Let me see.", revision: 6});
            // Before the snapshot asked on that end (asked[3]) lands, another message.
            store.setDraftText("Next");
            sent = store.submit(); await settle();
            await answer(4, Object.assign({}, accepted, {operation_id: "op2", revision: 7,
                                                         target: {index: 5, kind: "append", version: 0}}));
            await sent;
            console.log(JSON.stringify(drawn()));
        """)

        assert found["rows"][2:] == [[2, "user", "And now?", False, False],
                                     [3, "assistant", "Let me see.", False, True],
                                     [4, "user", "Next", True, False]]
        assert found["live"] is True and found["target"] == 5

    def test_two_replies_and_your_message_between_them_each_keep_their_place(self):
        found = scenario("""
            store.refresh(); await answer(0, after);
            event("operation_accepted", {phase: "accepted", revision: 5, target_index: 3});
            event("operation_terminal", {phase: "completed", text: "Let me see.", revision: 6});
            // The second message is accepted, and its reply written, before any
            // snapshot lands; the second reply was heard of before the first ended.
            store.setDraftText("Next");
            const sent = store.submit(); await settle();
            await answer(2, Object.assign({}, accepted, {operation_id: "op2", revision: 7,
                                                         target: {index: 5, kind: "append", version: 0}}));
            await sent;
            event("operation_terminal", {phase: "completed", text: "Done.", revision: 8}, "op2");
            console.log(JSON.stringify(drawn()));
        """)

        assert [row[2] for row in found["rows"]] == ["Hi", "Hello", "And now?", "Let me see.", "Next", "Done."]
        assert [row[0] for row in found["rows"]] == [0, 1, 2, 3, 4, 5]

    def test_a_reply_written_again_is_drawn_in_its_place_not_after_it(self):
        found = scenario("""
            store.refresh(); await answer(0, thread(5, ["Hi", "Hello", "And now?", "Let me see."]));
            // Regenerate: a new version of the reply at 3, written at revision 6.
            event("operation_accepted", {phase: "accepted", revision: 5, target_index: 3});
            event("reply_patch", {text: "Another try.", target_index: 3, phase: "generating"});
            event("operation_terminal", {phase: "completed", text: "Another try.", revision: 6});
            console.log(JSON.stringify(drawn()));
        """)

        assert found["rows"][3:] == [[3, "assistant", "Another try.", False, True]]

    def test_a_patch_with_no_words_or_place_leaves_what_was_shown(self):
        found = scenario("""
            store.refresh(); await answer(0, after);
            event("reply_patch", {text: "Let me", target_index: 3, phase: "generating"});
            event("reply_patch", {phase: "generating"});
            console.log(JSON.stringify(drawn()));
        """)

        assert found["text"] == "Let me" and found["target"] == 3


class TestTheServersOwnEvents:
    """2026-12-25: "the reply component shows up and disappears and shows up again when
    I'm waiting for a reply." The page read a reply's revision off the event's payload,
    where these tests' stand-in put it; the server says it beside the payload, so on a real
    page every reply left the screen as it ended, until the next snapshot landed, and the
    line said "Your last message has no reply." These are the server's own events."""

    @staticmethod
    def served(tmp_path, monkeypatch):
        """A reply's life as the real service publishes it, one page's feed read to its
        end, with the send's answer and the threads before and after."""
        import mc_llm_conversation_feed as feed
        import mc_llm_conversation_ops as ops
        import mc_llm_conversation_service as service
        import mc_llm_conversation_store as store_module
        import mc_llm_paths
        import mc_llm_sessions as sessions
        from prompt_master.chat.characters import Character, CharacterStore
        from prompt_master.chat.history import ASSISTANT, USER, ChatStore
        from test_conversation_service import envelope

        monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
        monkeypatch.setattr(ops, "_context_size", lambda: 8192)
        for reset in (service.reset, store_module.registry.reset, ops.reset, feed.reset):
            reset()
        CharacterStore(tmp_path / "characters").save(Character(name="Ada", context="a painter"))
        chats = ChatStore(tmp_path / "chats")
        thread = chats.new("Ada")
        thread.append(USER, "Hi")
        thread.append(ASSISTANT, "Hello")
        chats.save(thread)
        monkeypatch.setattr(sessions, "conversation", lambda request, cancel: iter(
            [sessions.Event(sessions.CHUNK, "Let me see."), sessions.Event(sessions.DONE, "Let me see.")]))
        page = feed.subscribe("page")
        try:
            before = service.snapshot("Ada", thread.identifier)
            accepted = service.submit(envelope("send", thread, payload={"text": "And now?"}))
            assert ops.drain(timeout=10)
            events = [event if isinstance(event, dict) else event.describe() for event in page.poll()]
            return before, accepted, events, service.snapshot("Ada", thread.identifier)
        finally:
            for reset in (ops.reset, service.reset, store_module.registry.reset, feed.reset):
                reset()

    def test_the_reply_is_drawn_from_its_end_until_the_saved_one_lands(self, tmp_path, monkeypatch):
        before, accepted, events, saved = self.served(tmp_path, monkeypatch)
        assert events[-2]["kind"] == "operation_terminal"
        found = run(SETUP.replace('"e";', json.dumps(events[0]["server_epoch"]) + ";", 1) + """
(async () => {
            const [before, accepted, events, saved] = %s;
            const at = before.conversation;
            store.selection = {character: at.character, thread: at.thread_id, epoch: "x"};
            store.refresh(); await answer(0, before);
            store.setDraftText("And now?");
            const sent = store.submit(); await settle();
            await answer(1, accepted); await sent;
            const shown = [];
            // The feed was opened after what it says already: its cursor is where it began.
            store.cursor = events[0].stream_cursor - 1;
            events.forEach((event) => { store.apply(event);
                const view = store.snapshot();
                const rows = view.conversation.messages;
                const live = view.operation && view.operation.text;
                shown.push([event.kind, live || rows[rows.length - 1].text, !!view.unanswered]); });
            asked.slice(2).forEach((one) => one.resolve(saved)); await settle();
            console.log(JSON.stringify({shown, landed: drawn().rows.slice(-1)[0]}));
})();
""" % json.dumps([before, accepted, events, saved]), sources=("store",))

        words = [entry for entry in found["shown"] if entry[1] == "Let me see."]
        # From its first word on, whatever the server says next, its words are drawn, and
        # your message is never said to have no answer.
        assert found["shown"][-len(words):] == words and len(words) >= 3
        assert not any(entry[2] for entry in words)
        assert found["landed"] == [3, "assistant", "Let me see.", False, False]

    def test_your_message_is_not_unanswered_while_the_reply_that_ended_is_drawn(self):
        found = scenario("""
            store.refresh(); await answer(0, after);
            event("operation_terminal", {phase: "completed", text: "Let me see.", revision: 6, target_index: 3});
            const ended = store.snapshot().unanswered;
            // One that failed with nothing written leaves it unanswered, as before.
            store.operations.clear();
            console.log(JSON.stringify({ended, failed: store.snapshot().unanswered}));
        """)
        assert found == {"ended": None, "failed": {"index": 2, "version": 0}}

    def test_a_reply_only_asked_after_keeps_its_words_too(self):
        """A page whose feed was closed as the reply began hears of it by asking: where it
        began is what the answer says it was accepted at."""
        found = scenario("""
            store.refresh(); await answer(0, thread(5, ["Hi", "Hello", "And now?", "First."]));
            store.noteProgress({operation_id: "op2", operation_seq: 3, phase: "generating", target_index: 3,
                                generated_text: "Another", accepted_revision: 5, result_revision: null}, key, false);
            store.noteProgress({operation_id: "op2", operation_seq: 9, phase: "completed", target_index: 3,
                                generated_text: "Another try.", accepted_revision: 5, result_revision: 6}, key, true);
            console.log(JSON.stringify(drawn()));
        """)
        assert found["rows"][3:] == [[3, "assistant", "Another try.", False, True]]


class TestMovingToAnotherBranch:
    """2026-12-25: an edited message is sent again in a branch, a thread the page has not
    read, and the conversation was gone from the screen until it had: "seems like what was
    previously below the message disappears"."""

    HERE = """
        store.refresh(); await answer(0, before);
        const seen = [];
        store.subscribeState(() => { const now = store.snapshot();
            seen.push([now.selection.thread, now.conversation ? now.conversation.messages.length : null]); });
        const other = Object.assign({}, thread(9, ["Hi", "Hello", "Bigger", "Done"]), {
            conversation: {character: "Ada", thread_id: "t2", revision: 9}});
    """

    def test_a_thread_not_read_yet_is_read_before_it_is_moved_to(self):
        found = scenario(self.HERE + """
            store.moveTo("Ada", "t2"); await settle();
            const waiting = [store.selection.thread, drawn().rows.length];
            await answer(1, other); await settle();
            console.log(JSON.stringify({waiting, path: asked[1].path.split("&")[1], seen,
                now: [store.selection.thread, drawn().rows.length]}));
        """)
        assert found["waiting"] == ["t1", 2] and found["path"] == "thread=t2"
        assert found["now"] == ["t2", 4]
        assert None not in [count for _, count in found["seen"]]

    def test_one_read_before_is_moved_to_at_once(self):
        found = scenario(self.HERE + """
            store.moveTo("Ada", "t2"); await settle(); await answer(1, other); await settle();
            store.moveTo("Ada", "t1");
            console.log(JSON.stringify([store.selection.thread, drawn().rows.length]));
        """)
        assert found == ["t1", 2]

    def test_a_reader_who_moved_elsewhere_meanwhile_stays_there(self):
        found = scenario(self.HERE + """
            store.moveTo("Ada", "t2"); await settle();
            store.select("Ada", "t3"); await answer(1, other); await settle();
            console.log(JSON.stringify(store.selection.thread));
        """)
        assert found == "t3"

    def test_a_stand_in_is_drawn_until_the_thread_is_read_and_never_after(self):
        found = scenario(self.HERE + """
            store.moveTo("Ada", "t2", Object.assign({}, thread(null, ["Hi", "Hello", "Bigger"])));
            const first = [store.selection.thread, drawn().rows.map((row) => row[2])];
            await answer(1, other); await settle();
            console.log(JSON.stringify({first, then: drawn().rows.map((row) => row[2]), seen}));
        """)
        assert found["first"] == ["t2", ["Hi", "Hello", "Bigger"]]
        assert found["then"] == ["Hi", "Hello", "Bigger", "Done"]
        assert None not in [count for _, count in found["seen"]]

    def test_a_thread_moved_to_is_asked_for_once(self):
        """2026-12-29: "switching between sub threads ( from retries and send again ) is
        very slow": it was read, and then the whole of it read again as it was shown."""
        found = scenario(self.HERE + """
            store.moveTo("Ada", "t2"); await settle(); await answer(1, other); await settle();
            console.log(JSON.stringify({asked: asked.length, now: [store.selection.thread, drawn().rows.length]}));
        """)
        assert found == {"asked": 2, "now": ["t2", 4]}


class TestReadAhead:
    """The branches a turn away are read before they are looked at."""

    HERE = TestMovingToAnotherBranch.HERE + """
        store.ready = true; store.plusShown = true;
        const paths = () => asked.slice(1).map((one) => one.path.match(/thread=([^&]*)/)[1]
            + (one.path.indexOf("&ahead=1") > 0 ? "+" : ""));
    """

    def test_they_are_read_one_at_a_time_and_a_turn_shows_one_at_once(self):
        found = scenario(self.HERE + """
            store.readAhead("Ada", ["t2", "t1", "t3"]); await settle();
            const first = paths();
            await answer(1, other); await settle();
            const second = paths();
            store.moveTo("Ada", "t2");
            console.log(JSON.stringify({first, second, at: [store.selection.thread, drawn().rows.length]}));
        """)
        # The thread on screen is not read for this.
        assert found == {"first": ["t2+"], "second": ["t2+", "t3+"], "at": ["t2", 4]}

    def test_one_read_lately_is_not_read_again(self):
        found = scenario(self.HERE + """
            store.readAhead("Ada", ["t2"]); await settle(); await answer(1, other); await settle();
            store.readAhead("Ada", ["t2"]); await settle();
            console.log(JSON.stringify(paths()));
        """)
        assert found == ["t2+"]

    @pytest.mark.parametrize("why", ["store.plusShown = false;", "store.asleep = true;",
                                     "store.needsFeed = () => true;"])
    def test_none_is_read_out_of_sight_or_while_a_reply_is_on_its_way(self, why):
        found = scenario(self.HERE + why + """
            store.readAhead("Ada", ["t2"]); await settle();
            console.log(JSON.stringify(paths()));
        """)
        assert found == []

    def test_a_reading_ahead_never_changes_what_is_on_screen(self):
        found = scenario(self.HERE + """
            store.readAhead("Ada", ["t2"]); await settle(); await answer(1, other); await settle();
            console.log(JSON.stringify([store.selection.thread, drawn().rows.length, store.error]));
        """)
        assert found == ["t1", 2, ""]
