"""LLM Studio follows the thread the Forge Assistant writes to: the page's half, under node.

2026-12-08: "I expect to see content reflected in both LLM studio, flyout, and
the super focus mode to be in sync. I don't want live connection though." The
server's half (``tests/test_llm_studio_follow.py``) draws LLM Studio's thread as
it is now when its refresh bridge is pressed. Here, who presses it and when,
with nothing held open: the store says a thread moved when a command of this
page's is accepted and when the operation it started is heard to end, however
that is heard -- the feed, an answer to a question about it, a snapshot, a
server with no record of it -- and never for another page's
(``onThreadMoved``, ``threadMoved``, ``endedHere``); the shell gathers the
presses of one moment into one (``followInStudio``), writes both boxes as
typing and presses the button (``pressStudioRefresh``), and presses it when
LLM Studio's tab is shown again, the first showing in a page carrying the
conversation's thread (``studioShown``, ``noteReady``). The real store and
shell on a page in Chromium, the tab switched and the window focused, are
``tests/test_llm_studio_follow_layout.py``.
"""

from __future__ import annotations

from test_assistant_js import run

STORE = """
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
const key = NS.conversationKey("Ada", "t1");
store.request = () => new Promise(() => {});
store.review = () => {};
store.refresh = () => Promise.resolve(null);
const moved = [];
store.onThreadMoved((thread, character) => moved.push([character, thread]));
const accepted = (id, thread, phase) => ({ok: true, operation_id: id,
    phase: phase || "accepted",
    resulting_conversation: {character: "Ada", thread_id: thread || "t1"}});
let cursor = 0;
const event = (kind, payload, extra) => store.apply(Object.assign({protocol_version: 2,
    server_epoch: "e", stream_cursor: ++cursor, kind,
    conversation: {character: "Ada", thread_id: "t1"}, payload}, extra || {}));
"""


def store(scenario: str) -> dict:
    return run(STORE + scenario, sources=("store",))


class TestTheStoreSaysWhichThreadMoved:
    def test_a_command_accepted_moves_its_thread(self):
        found = store("""
            store.after(accepted("op-1"));
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == [["Ada", "t1"]]

    def test_a_command_refused_moves_nothing(self):
        found = store("""
            store.after({ok: false, error: {code: "STALE_REVISION", message: "x"}});
            store.after(null);
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == []

    def test_an_answer_naming_no_thread_moves_nothing(self):
        found = store("""
            store.after({ok: true, operation_id: "op-1", phase: "accepted",
                         resulting_conversation: {character: "Ada"}});
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == []

    def test_the_thread_a_command_landed_in_is_the_one_said(self):
        """A branch lands in a thread of its own: that one moved."""
        found = store("""
            store.after(accepted("op-1", "a-branch", "completed"));
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == [["Ada", "a-branch"]]

    def test_its_reply_ending_on_the_feed_moves_it_again(self):
        found = store("""
            store.after(accepted("op-1"));
            event("operation_phase", {phase: "generating", status: "Writing…"},
                  {operation_id: "op-1", operation_seq: 1});
            const during = moved.length;
            event("operation_terminal", {phase: "completed", status: "Done."},
                  {operation_id: "op-1", operation_seq: 2});
            console.log(JSON.stringify({during, moved}));
        """)

        assert found["during"] == 1, "a reply being written is no move"
        assert found["moved"] == [["Ada", "t1"], ["Ada", "t1"]]

    def test_its_end_heard_by_asking_after_it_moves_it_again(self):
        found = store("""
            store.after(accepted("op-1"));
            store.noteProgress({operation_id: "op-1", operation_seq: 3, phase: "failed",
                                status: "The reply failed: x.", error: "x"}, key, true);
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == [["Ada", "t1"], ["Ada", "t1"]]

    def test_its_end_seen_in_a_snapshot_moves_it_again(self):
        """A snapshot that no longer lists the reply running."""
        found = store("""
            store.after(accepted("op-1"));
            store.noteOperation(key, {conversation: {character: "Ada", thread_id: "t1"},
                                      messages: [], operation: null});
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == [["Ada", "t1"], ["Ada", "t1"]]

    def test_a_server_with_no_record_of_it_moves_it_again(self):
        found = run(STORE + """
            store.ready = true;
            store.asleep = false;
            store.after(accepted("op-1"));
            store.request = () => Promise.reject({status: 404});
            store.pollOperation().then(() => {
                console.log(JSON.stringify({moved}));
            });
        """, sources=("store",))

        assert found["moved"] == [["Ada", "t1"], ["Ada", "t1"]]

    def test_an_answer_with_no_operation_in_it_moves_it_again(self):
        found = run(STORE + """
            store.ready = true;
            store.asleep = false;
            store.after(accepted("op-1"));
            store.request = () => Promise.resolve({operation: null});
            store.pollOperation().then(() => {
                console.log(JSON.stringify({moved}));
            });
        """, sources=("store",))

        assert found["moved"] == [["Ada", "t1"], ["Ada", "t1"]]

    def test_an_end_heard_twice_is_said_once(self):
        found = store("""
            store.after(accepted("op-1"));
            event("operation_terminal", {phase: "completed", status: "Done."},
                  {operation_id: "op-1", operation_seq: 2});
            store.noteProgress({operation_id: "op-1", operation_seq: 2, phase: "completed",
                                status: "Done."}, key, true);
            store.noteOperation(key, {conversation: {character: "Ada", thread_id: "t1"},
                                      messages: [], operation: null});
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == [["Ada", "t1"], ["Ada", "t1"]]

    def test_another_page_s_reply_ending_says_nothing(self):
        """LLM Studio's own follower draws its own replies, and a reply some
        other page asked for is that page's to follow."""
        found = store("""
            event("operation_phase", {phase: "generating", status: "Writing…"},
                  {operation_id: "op-elsewhere", operation_seq: 1});
            event("operation_terminal", {phase: "completed", status: "Done."},
                  {operation_id: "op-elsewhere", operation_seq: 2});
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == []

    def test_a_command_that_finished_as_it_was_accepted_is_said_once(self):
        """An edit, a delete: completed in its answer, nothing to wait for."""
        found = store("""
            store.after(accepted("op-1", "t1", "completed"));
            event("operation_terminal", {phase: "completed", status: "Done."},
                  {operation_id: "op-1", operation_seq: 2});
            console.log(JSON.stringify({moved}));
        """)

        assert found["moved"] == [["Ada", "t1"]]

    def test_a_follower_that_throws_stops_no_other(self):
        found = store("""
            const warned = [];
            console.warn = (...parts) => warned.push(String(parts[0]));
            store.onThreadMoved(() => { throw new Error("broken"); });
            const after = [];
            store.onThreadMoved((thread) => after.push(thread));
            store.after(accepted("op-1"));
            console.log(JSON.stringify({moved, after, warned: warned.length}));
        """)

        assert found["moved"] == [["Ada", "t1"]]
        assert found["after"] == ["t1"]
        assert found["warned"] == 1

    def test_a_follower_can_stop_following(self):
        found = store("""
            const heard = [];
            const stop = store.onThreadMoved((thread) => heard.push(thread));
            store.after(accepted("op-1"));
            const stopped = stop();
            store.after(accepted("op-2"));
            console.log(JSON.stringify({heard, stopped, none: store.onThreadMoved(null)()}));
        """)

        assert found["heard"] == ["t1"]
        assert found["stopped"] is True
        assert found["none"] is False

    def test_dispose_forgets_both(self):
        found = store("""
            store.after(accepted("op-1"));
            store.dispose();
            const kept = [store.threadListeners.size, store._mine.size];
            console.log(JSON.stringify({kept}));
        """)

        assert found["kept"] == [0, 0]


SHELL = """
const timers = [];
const cleared = [];
globalThis.setTimeout = (fn, ms) => { timers.push({fn, ms}); return timers.length; };
globalThis.clearTimeout = (id) => { cleared.push(id); };
const page = {};
const box = (id) => {
    const area = {tagName: "TEXTAREA", value: "", heard: [],
                  dispatchEvent(event) { area.heard.push([event.type, area.value]); return true; }};
    page[id] = {tagName: "DIV", querySelector: (s) => (s === "textarea" ? area : null)};
    return area;
};
const refreshAt = box("mc-llm-chat-refresh-at");
const followAt = box("mc-llm-chat-follow-at");
const pressed = [];
page["mc-llm-chat-refresh-now"] = {tagName: "BUTTON", click() {
    pressed.push({thread: refreshAt.value, follow: followAt.value,
                  heard: [refreshAt.heard.length, followAt.heard.length]});
}};
document.getElementById = (id) => page[id] || null;
const shell = Object.create(NS.Shell.prototype);
shell.store = {ready: true, selection: {character: "Ada", thread: "t2"}};
shell.activeWorkspace = "tab_llm_studio";
shell.host = {getActiveWorkspace: () => shell.activeWorkspace};
const flush = () => { const due = timers.splice(0); due.forEach((t) => t.fn()); return due; };
"""


def shell(scenario: str) -> dict:
    return run(SHELL + scenario, sources=("shell",))


class TestTheShellPressesTheBridge:
    def test_one_press_a_moment_after_the_last_thing_said(self):
        found = shell("""
            shell.followInStudio("t1", "");
            shell.followInStudio("t1", "");
            const waited = timers.map((t) => t.ms);
            const before = pressed.length;
            flush();
            console.log(JSON.stringify({waited, before, pressed}));
        """)

        assert found["waited"] == [250], "one timer for the moment"
        assert found["before"] == 0
        assert found["pressed"] == [{"thread": "t1", "follow": "", "heard": [1, 1]}]

    def test_two_threads_in_one_moment_are_whatever_the_tab_shows(self):
        found = shell("""
            shell.followInStudio("t1", "");
            shell.followInStudio("t2", "");
            flush();
            console.log(JSON.stringify({pressed}));
        """)

        assert [press["thread"] for press in found["pressed"]] == [""]

    def test_a_thread_to_follow_is_kept_through_the_moment(self):
        """Given first or last: a reply ended and the tab chosen in one moment."""
        found = shell("""
            shell.followInStudio("", "t2");
            shell.followInStudio("t1", "");
            flush();
            shell.followInStudio("t1", "");
            shell.followInStudio("", "t2");
            flush();
            console.log(JSON.stringify({pressed}));
        """)

        assert [[press["thread"], press["follow"]] for press in found["pressed"]] == [
            ["", "t2"], ["", "t2"]]

    def test_the_next_moment_presses_again(self):
        found = shell("""
            shell.followInStudio("t1", "");
            flush();
            shell.followInStudio("t1", "");
            flush();
            console.log(JSON.stringify({pressed: pressed.length}));
        """)

        assert found["pressed"] == 2

    def test_both_boxes_are_written_as_typing_before_the_press(self):
        """Gradio reads a box's value from its input event; a value set
        without one is a value Gradio never heard."""
        found = shell("""
            shell.pressStudioRefresh("t1", "t2");
            console.log(JSON.stringify({pressed, refresh: refreshAt.heard,
                                        follow: followAt.heard}));
        """)

        assert found["pressed"] == [{"thread": "t1", "follow": "t2", "heard": [1, 1]}]
        assert found["refresh"] == [["input", "t1"]]
        assert found["follow"] == [["input", "t2"]]

    def test_the_follow_box_is_emptied_by_every_press_after(self):
        """A thread left in it from the first showing would move the tab at
        every press after."""
        found = shell("""
            shell.pressStudioRefresh("", "t2");
            shell.pressStudioRefresh("t1", "");
            console.log(JSON.stringify({pressed}));
        """)

        assert [press["follow"] for press in found["pressed"]] == ["t2", ""]

    def test_a_page_without_llm_studio_presses_nothing(self):
        found = shell("""
            delete page["mc-llm-chat-refresh-now"];
            const without = shell.pressStudioRefresh("t1", "");
            shell.followInStudio("t1", "");
            flush();
            console.log(JSON.stringify({without, written: refreshAt.heard.length}));
        """)

        assert found == {"without": False, "written": 0}

    def test_dispose_drops_a_press_still_waiting(self):
        found = shell("""
            shell.disposers = [];
            shell.stopMemory = () => {};
            shell.unlockScroll = () => {};
            shell.followInStudio("t1", "");
            try { shell.dispose(); } catch (error) { /* the rest of the panel is not here */ }
            console.log(JSON.stringify({cleared, pending: shell._studioFollow}));
        """)

        assert found["cleared"][:1] == [1]
        assert found["pending"] is None


class TestTheTabShownAgainIsPressed:
    def test_its_first_showing_carries_the_conversation_s_thread_once(self):
        found = shell("""
            shell.studioShown();
            flush();
            shell.studioShown();
            flush();
            console.log(JSON.stringify({pressed}));
        """)

        assert [press["follow"] for press in found["pressed"]] == ["t2", ""]

    def test_shown_before_the_conversation_is_ready_it_is_given_the_thread_once_ready(self):
        found = shell("""
            shell.store.ready = false;
            shell.studioShown();
            flush();
            shell.store.ready = true;
            shell.noteReady({ready: true});
            flush();
            shell.noteReady({ready: true});
            flush();
            console.log(JSON.stringify({pressed}));
        """)

        assert [press["follow"] for press in found["pressed"]] == ["", "t2"]

    def test_a_page_loaded_onto_the_tab_is_given_the_thread_when_ready(self):
        """No switch to hear: the conversation's readiness is the moment."""
        found = shell("""
            shell.noteReady({ready: false});
            flush();
            shell.noteReady({ready: true});
            flush();
            console.log(JSON.stringify({pressed}));
        """)

        assert [press["follow"] for press in found["pressed"]] == ["t2"]

    def test_ready_on_another_tab_waits_for_the_tab(self):
        found = shell("""
            shell.activeWorkspace = "tab_txt2img";
            shell.noteReady({ready: true});
            flush();
            console.log(JSON.stringify({pressed: pressed.length,
                                        followed: !!shell._studioFollowed}));
        """)

        assert found == {"pressed": 0, "followed": False}

    def test_choosing_the_tab_presses_and_staying_on_it_does_not(self):
        found = shell("""
            ["applyGenerate", "watchFrames", "applyDock", "applyPrompt", "applySuppression",
             "renderWorkspaces", "resumeStudio"].forEach((name) => { shell[name] = () => {}; });
            shell.state = {focusEnabled: false};
            shell.studio = null;
            shell.activeWorkspace = "tab_txt2img";
            shell.navigated("tab_llm_studio");
            flush();
            shell.navigated("tab_llm_studio");
            flush();
            shell.navigated("tab_txt2img");
            flush();
            const away = pressed.length;
            shell.navigated("tab_llm_studio");
            flush();
            console.log(JSON.stringify({pressed, away}));
        """)

        assert found["away"] == 1
        assert [press["follow"] for press in found["pressed"]] == ["t2", ""]
