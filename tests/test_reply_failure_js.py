"""A reply that failed is said, with Send again: the page's half, under node.

2026-12-08: "I was trying to chat in the new superfocus mode. I submitted a
prompt and nothing happened." The panel and the studio show a reply only while
it runs, so a reply that failed ended in "Ready." -- or, in the studio, in
nothing -- with the reason in the log alone. The server's half
(``tests/test_reply_failure.py``) makes a failure's status say why and puts the
thread's newest reply, when it failed, in the snapshot. Here: the store keeps
how the thread's newest reply ended from the later of its two witnesses -- the
end as this page heard it, and the thread's snapshot (``failureFor``); it names
the message of yours nothing is answering (``unanswered``) and sends it again
once a press (``sendAgain``); and the panel's status line says the failure in
amber with Send again beside it. The studio's line, drawn and pressed, is
``tests/test_assistant_studio_layout.py``'s.
"""

from __future__ import annotations

import json

from test_assistant_js import run

SAID = "The reply failed: The server would not start."

STORE = """
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
const key = NS.conversationKey("Ada", "t1");
const sent = [];
store.request = (path, options) => {
    sent.push([path, options && options.method, options && options.body
        ? JSON.parse(options.body) : null]);
    return new Promise(() => {});      // never answered unless a scenario says so
};
store.review = () => {};
store.refresh = () => Promise.resolve(null);
const thread = (last, extra) => Object.assign({
    conversation: {character: "Ada", thread_id: "t1", revision: 7},
    messages: [{index: 0, role: "user", text: "first", active: 0},
               {index: 1, role: "assistant", text: "an answer", active: 0},
               {index: 2, role: last, text: "a question", active: 1}],
    failure: null,
}, extra || {});
let cursor = 0;
const event = (kind, payload, extra) => store.apply(Object.assign({protocol_version: 2,
    server_epoch: "e", stream_cursor: ++cursor, kind,
    conversation: {character: "Ada", thread_id: "t1"}, payload}, extra || {}));
const SAID = __SAID__;
const seen = () => {
    const view = store.snapshot();
    return {failure: view.failure, unanswered: view.unanswered};
};
"""


def store(scenario: str) -> dict:
    return run(STORE.replace("__SAID__", json.dumps(SAID)) + scenario, sources=("store",))


class TestTheStoreKeepsHowTheThreadsReplyEnded:
    def test_a_failure_heard_from_its_end_is_said_with_its_line(self):
        found = store("""
            store.remember(key, thread("user"), Date.now() - 1000);
            event("operation_phase", {phase: "preparing", status: "Preparing model…"},
                  {operation_id: "op-1", operation_seq: 1});
            const during = seen();
            event("operation_terminal", {phase: "failed", status: SAID,
                                         error: "the server would not start"},
                  {operation_id: "op-1", operation_seq: 2});
            console.log(JSON.stringify({during, after: seen()}));
        """)

        assert found["during"] == {"failure": None, "unanswered": None}
        assert found["after"] == {"failure": {"id": "op-1", "line": SAID},
                                  "unanswered": {"index": 2, "version": 1}}

    def test_a_failure_heard_by_asking_after_the_reply_is_said_too(self):
        """A reply that fails before its first word is followed by asking."""
        found = store("""
            store.remember(key, thread("user"), Date.now() - 1000);
            store.noteProgress({operation_id: "op-1", operation_seq: 4, phase: "failed",
                                status: SAID, error: "x"}, key, true);
            console.log(JSON.stringify(seen()));
        """)

        assert found["failure"] == {"id": "op-1", "line": SAID}

    def test_after_a_reload_the_thread_says_it(self):
        """Nothing heard on this page at all: the snapshot is the word."""
        found = store("""
            store.remember(key, thread("user", {failure: {operation_id: "op-9", status: SAID}}));
            console.log(JSON.stringify(seen()));
        """)

        assert found == {"failure": {"id": "op-9", "line": SAID},
                         "unanswered": {"index": 2, "version": 1}}

    def test_a_reply_seen_end_only_as_no_longer_running_is_the_threads_to_say(self):
        """A snapshot that no longer lists a reply marks it ended without
        saying how: the same snapshot's `failure` says how."""
        found = store("""
            event("operation_phase", {phase: "preparing", status: "Preparing model…"},
                  {operation_id: "op-1", operation_seq: 1});
            const answered = thread("user", {failure: {operation_id: "op-1", status: SAID}});
            store.remember(key, answered);
            store.noteOperation(key, answered);
            console.log(JSON.stringify(seen()));
        """)

        assert found["failure"] == {"id": "op-1", "line": SAID}

    def test_a_thread_read_since_the_end_decides_and_it_has_moved_on(self):
        """An edit, a delete or a reply in another window since: the server no
        longer says the failure, and a snapshot asked after the end is believed."""
        found = store("""
            store.remember(key, thread("user"), Date.now() - 1000);
            event("operation_terminal", {phase: "failed", status: SAID},
                  {operation_id: "op-1", operation_seq: 2});
            const before = seen().failure;
            store.remember(key, thread("user"), Date.now() + 1000);
            console.log(JSON.stringify({before, after: seen().failure}));
        """)

        assert found == {"before": {"id": "op-1", "line": SAID}, "after": None}

    def test_a_thread_read_before_the_end_does_not_take_it_back(self):
        """A late answer to a question asked before the reply ended knows
        nothing of how it ended."""
        found = store("""
            const asked = Date.now() - 5000;
            event("operation_terminal", {phase: "failed", status: SAID},
                  {operation_id: "op-1", operation_seq: 2});
            store.remember(key, thread("user"), asked);
            console.log(JSON.stringify(seen().failure));
        """)

        assert found == {"id": "op-1", "line": SAID}

    def test_a_reply_that_came_after_it_takes_it_away(self):
        found = store("""
            store.remember(key, thread("assistant"), Date.now() - 1000);
            event("operation_terminal", {phase: "failed", status: SAID},
                  {operation_id: "op-1", operation_seq: 2});
            event("operation_accepted", {phase: "accepted", status: "Starting…"},
                  {operation_id: "op-2", operation_seq: 1});
            const running = seen();
            event("operation_terminal", {phase: "completed", status: "Reply complete."},
                  {operation_id: "op-2", operation_seq: 3});
            console.log(JSON.stringify({running, after: seen()}));
        """)

        assert found["running"] == {"failure": None, "unanswered": None}
        assert found["after"] == {"failure": None, "unanswered": None}

    def test_a_failure_with_no_line_of_the_servers_says_the_page_s(self):
        found = store("""
            store.remember(key, thread("user"), Date.now() - 1000);
            event("operation_terminal", {phase: "failed"}, {operation_id: "op-1",
                                                           operation_seq: 2});
            console.log(JSON.stringify(seen().failure));
        """)

        assert found == {"id": "op-1", "line": "The reply failed."}

    def test_an_old_failure_in_the_thread_read_before_is_not_said_over_a_reply_on_its_way(self):
        """The thread read before Send again still carries the failure it
        answers; the reply now on its way is what is said, not that."""
        found = store("""
            store.remember(key, thread("user", {failure: {operation_id: "op-1", status: SAID}}),
                           Date.now() + 1000);
            event("operation_accepted", {phase: "accepted", status: "Starting…"},
                  {operation_id: "op-2", operation_seq: 1});
            console.log(JSON.stringify(seen().failure));
        """)

        assert found is None

    def test_the_time_a_thread_is_kept_with_is_when_it_was_asked_for(self):
        """Asked before the reply ended and answered after it: what it says of
        the reply is older than its end, and the end is believed."""
        found = store("""
            let now = 1000;
            Date.now = () => now;
            delete store.refresh;
            const answers = [];
            store.request = () => new Promise((resolve) => { answers.push(resolve); });
            const reading = store.refresh();
            now = 2000;
            // Its end, and the refresh that follows it, still unanswered.
            event("operation_terminal", {phase: "failed", status: SAID},
                  {operation_id: "op-1", operation_seq: 2});
            now = 3000;
            answers[0](thread("user"));
            reading.then(() => {
                console.log(JSON.stringify({asked: store.askedAt.get(key),
                                            failure: seen().failure}));
            });
        """)

        assert found == {"asked": 1000, "failure": {"id": "op-1", "line": SAID}}

    def test_another_threads_failure_is_not_this_ones(self):
        found = store("""
            store.remember(key, thread("assistant"));
            store.apply({protocol_version: 2, server_epoch: "e", stream_cursor: ++cursor,
                         kind: "operation_terminal", operation_id: "op-7", operation_seq: 2,
                         conversation: {character: "Ada", thread_id: "t2"},
                         payload: {phase: "failed", status: SAID}});
            console.log(JSON.stringify(seen()));
        """)

        assert found == {"failure": None, "unanswered": None}


class TestTheUnansweredMessage:
    def test_a_thread_ending_with_your_message_and_nothing_answering_it(self):
        found = store("""
            store.remember(key, thread("user"));
            const yours = seen().unanswered;
            store.remember(key, thread("assistant"));
            const answered = seen().unanswered;
            store.snapshots.set(key, {conversation: {}, messages: []});
            console.log(JSON.stringify({yours, answered, empty: seen().unanswered}));
        """)

        assert found == {"yours": {"index": 2, "version": 1}, "answered": None, "empty": None}

    def test_nothing_is_unanswered_while_a_reply_is_on_its_way(self):
        found = store("""
            store.remember(key, thread("user"));
            store._expecting = 1;
            const sending = seen().unanswered;
            store._expecting = 0;
            event("operation_phase", {phase: "generating", status: "Generating…"},
                  {operation_id: "op-1", operation_seq: 1});
            console.log(JSON.stringify({sending, writing: seen().unanswered}));
        """)

        assert found == {"sending": None, "writing": None}


class TestSendAgain:
    def test_it_sends_your_last_message_again_at_the_thread_you_saw(self):
        found = store("""
            store.remember(key, thread("user"));
            store.sendAgain();
            const [path, method, body] = sent[0];
            console.log(JSON.stringify({count: sent.length, path, method,
                action: body.action, target: body.target,
                expected: body.expected_revision, payload: body.payload,
                conversation: body.conversation, unanswered: seen().unanswered}));
        """)

        assert found["count"] == 1
        assert found["path"] == "/commands" and found["method"] == "POST"
        assert found["action"] == "resend_from_user"
        assert found["target"] == {"index": 2, "version": 1}
        assert found["expected"] == {"kind": "revision", "value": 7}
        assert set(found["payload"]) <= {"voice"}, "the message is the thread's, not retyped"
        assert found["conversation"] == {"character": "Ada", "thread_id": "t1"}
        assert found["unanswered"] is None, "nothing to send again while it is on its way"

    def test_a_second_press_while_the_first_is_on_its_way_is_the_first(self):
        found = store("""
            store.remember(key, thread("user"));
            const first = store.sendAgain();
            const second = store.sendAgain();
            console.log(JSON.stringify({count: sent.length, same: first === second}));
        """)

        assert found == {"count": 1, "same": True}

    def test_with_nothing_unanswered_nothing_is_sent_and_it_says_why(self):
        found = store("""
            store.remember(key, thread("assistant"));
            store.sendAgain().then((outcome) => {
                console.log(JSON.stringify({count: sent.length, outcome}));
            });
        """)

        assert found["count"] == 0
        assert found["outcome"]["ok"] is False
        assert found["outcome"]["error"]["message"] == \
            "There is no unanswered message of yours to send again."

    def test_once_it_is_answered_it_can_be_pressed_again(self):
        found = store("""
            store.remember(key, thread("user"));
            let answer;
            store.request = (path, options) => {
                sent.push(JSON.parse(options.body).action);
                return new Promise((resolve) => { answer = resolve; });
            };
            const first = store.sendAgain();
            answer({ok: false, error: {code: "THREAD_BUSY", message: "Busy."}});
            first.then(() => {
                const second = store.sendAgain();
                console.log(JSON.stringify({sent, fresh: second !== first}));
            });
        """)

        assert found == {"sent": ["resend_from_user", "resend_from_user"], "fresh": True}


STATUS = """
const shell = Object.create(NS.Shell.prototype);
const status = document.createElement("p");
const retry = document.createElement("button");
retry.hidden = true;
shell.nodes = {status, retry};
const said = (extra) => {
    shell.renderStatus(Object.assign({ready: true, connected: true, everConnected: true,
                                      error: "", selection: {character: "Ada", thread: "t1"},
                                      characters: ["Ada"], operation: null, writing: false,
                                      failure: null, unanswered: null},
                                     extra || {}));
    return {text: status.textContent, kind: status.dataset.kind, retry: !retry.hidden};
};
const SAID = __SAID__;
"""


def status(scenario: str) -> dict:
    return run(STATUS.replace("__SAID__", json.dumps(SAID)) + scenario, sources=("shell",))


class TestThePanelsStatusLine:
    def test_a_failure_is_said_in_amber_with_send_again_beside_it(self):
        found = status("""
            console.log(JSON.stringify(said({failure: {id: "op-1", line: SAID},
                                             unanswered: {index: 2, version: 0}})));
        """)

        assert found == {"text": SAID, "kind": "warn", "retry": True}

    def test_a_failure_of_a_regenerated_reply_offers_nothing_to_send_again(self):
        found = status("""
            console.log(JSON.stringify(said({failure: {id: "op-1", line: SAID}})));
        """)

        assert found == {"text": SAID, "kind": "warn", "retry": False}

    def test_a_message_with_no_reply_says_so_with_send_again(self):
        found = status("""
            console.log(JSON.stringify(said({unanswered: {index: 2, version: 0}})));
        """)

        assert found == {"text": "Your last message has no reply.", "kind": "info",
                         "retry": True}

    def test_once_the_thread_moves_on_it_is_ready_again(self):
        found = status("""
            said({failure: {id: "op-1", line: SAID}, unanswered: {index: 2, version: 0}});
            console.log(JSON.stringify(said({})));
        """)

        assert found == {"text": "Ready.", "kind": "info", "retry": False}

    def test_a_reply_on_its_way_is_said_rather_than_the_failure_before_it(self):
        found = status("""
            console.log(JSON.stringify(said({operation: {terminal: false,
                status: "Preparing model…", since: Date.now()}})));
        """)

        assert found == {"text": "Preparing model…", "kind": "info", "retry": False}

    def test_a_connection_problem_offers_nothing_to_send(self):
        found = status("""
            console.log(JSON.stringify(said({error: "This conversation was deleted.",
                                             unanswered: {index: 2, version: 0}})));
        """)

        assert found == {"text": "This conversation was deleted.", "kind": "warn",
                         "retry": False}

    def test_the_failure_goes_to_the_log(self):
        """Every amber line has a line in the log (mc_shown.js)."""
        found = status("""
            const logged = [];
            window.mcShown = {say: (text, kind, where) => logged.push([text, kind, where])};
            said({failure: {id: "op-1", line: SAID}});
            console.log(JSON.stringify(logged));
        """)

        assert found == [[SAID, "warn", "the Forge Assistant"]]

    def test_a_press_sends_again_and_says_why_when_it_could_not(self):
        found = status("""
            const told = [];
            shell.tell = (text, kind) => told.push([text, kind]);
            let pressed = 0;
            shell.store = {sendAgain: () => {
                pressed += 1;
                return Promise.resolve({ok: false, error: {message: "Busy."}});
            }};
            retry.hidden = false;
            shell.sendAgain().then(() => {
                console.log(JSON.stringify({pressed, told, hidden: retry.hidden}));
            });
        """)

        assert found == {"pressed": 1, "told": [["Busy.", "warn"]], "hidden": True}

    def test_in_llm_studio_s_own_workspace_send_again_is_put_away_with_the_line(self):
        """The panel stands aside while LLM Studio shows the conversation, and
        Send again with it: LLM Studio's own message row has it there."""
        found = status("""
            const suppressed = document.createElement("div");
            shell.nodes = Object.assign(shell.nodes, {suppressed, selector: null,
                transcript: null, composer: null, context: null});
            shell.state = {showAnyway: false};
            shell.activeWorkspace = "tab_llm_studio";
            shell.store = {snapshot: () => ({mode: "chat"})};
            retry.hidden = false;
            shell.applySuppression();
            const away = retry.hidden;
            shell.state.showAnyway = true;
            retry.hidden = false;
            shell.applySuppression();
            console.log(JSON.stringify({away, anyway: retry.hidden}));
        """)

        assert found == {"away": True, "anyway": False}
