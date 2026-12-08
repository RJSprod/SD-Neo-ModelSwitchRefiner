"""The Forge Assistant's half of saying how far a prompt has been read.

The server's half is ``tests/test_llm_reading.py``: llama-server reports how
far it has read a prompt (mc_llm_reading), and a reply waiting on a reading --
its own, or the cache update's -- says so with the share read. Here, under
node: the store keeps the share with the status it came with and drops it with
the next move; it keeps the cache update's reading and its line while the
update runs; and the status line says the line and fills a thin bar along its
foot to the share (``say``'s third argument), with no minutes-and-seconds count
beside a reading that says how long is left. How the bar is drawn is
``tests/test_llm_reading_layout.py``.
"""

from __future__ import annotations

import json

from test_assistant_js import run

VIEW = {"share": 0.45, "read": 11700, "of": 26000, "left": 12.2}
SAID = "Waiting for the cache update… 45% of 26,000 tokens, about 12 s left"
LINE = "Updating cache… 45% of 26,000 tokens, about 12 s left"

STORE = """
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
const key = NS.conversationKey("Ada", "t1");
store.snapshots.set(key, {conversation: {cache_update: false}});
store.review = () => {};
store.refresh = () => Promise.resolve(null);
let cursor = 0;
const event = (kind, payload, extra) => store.apply(Object.assign({protocol_version: 2,
    server_epoch: "e", stream_cursor: ++cursor, kind,
    conversation: {character: "Ada", thread_id: "t1"}, payload}, extra || {}));
const VIEW = __VIEW__;
"""


def store(scenario: str) -> dict:
    return run(STORE.replace("__VIEW__", json.dumps(VIEW)) + scenario, sources=("store",))


class TestTheStoreKeepsAReplysReading:
    def test_a_phase_carries_the_share_and_the_next_one_drops_it(self):
        found = store(f"""
            event("operation_phase", {{phase: "preparing", status: {json.dumps(SAID)},
                                       progress: VIEW}}, {{operation_id: "op-1", operation_seq: 1}});
            const during = store.snapshot().operation;
            event("operation_phase", {{phase: "generating", status: "Generating…"}},
                  {{operation_id: "op-1", operation_seq: 2}});
            const after = store.snapshot().operation;
            console.log(JSON.stringify({{during: [during.status, during.progress],
                                         after: [after.status, after.progress]}}));
        """)

        assert found == {"during": [SAID, VIEW], "after": ["Generating…", None]}

    def test_an_answer_about_the_reply_carries_it_too(self):
        """The page asks after a reply that has no words yet; the answer is the
        operation's own description, whose ``progress`` goes with its status."""
        found = store(f"""
            store.noteProgress({{operation_id: "op-1", operation_seq: 3, phase: "preparing",
                                 status: {json.dumps(SAID)}, progress: VIEW}}, key, false);
            const during = store.snapshot().operation.progress;
            store.noteProgress({{operation_id: "op-1", operation_seq: 4, phase: "generating",
                                 status: "Generating…", progress: null}}, key, false);
            console.log(JSON.stringify({{during, after: store.snapshot().operation.progress}}));
        """)

        assert found == {"during": VIEW, "after": None}

    def test_a_share_is_held_between_none_and_all_and_anything_else_is_none(self):
        found = store("""
            console.log(JSON.stringify([
                NS.readingOf({share: 1.7, read: 5, of: 4, left: null}),
                NS.readingOf({share: -0.5, read: "x", of: 9, left: "soon"}),
                NS.readingOf({share: "half"}), NS.readingOf(null), NS.readingOf(0.5)]));
        """)

        assert found == [{"share": 1, "read": 5, "of": 4, "left": None},
                         {"share": 0, "read": 0, "of": 9, "left": None}, None, None, None]


class TestTheStoreKeepsTheUpdatesReading:
    def test_while_it_reads_its_share_and_line_are_kept_and_its_end_drops_them(self):
        """And the next update starts from nothing, not from the last's end."""
        found = store(f"""
            event("cache_update", {{updating: true}});
            const before = store.snapshot().cacheReading;
            event("cache_update", {{updating: true, progress: VIEW, line: {json.dumps(LINE)}}});
            const during = store.snapshot().cacheReading;
            event("cache_update", {{updating: false}});
            const after = store.snapshot().cacheReading, updating = store.snapshot().cacheUpdate;
            event("cache_update", {{updating: true}});
            console.log(JSON.stringify({{before, during, after, updating,
                                         next: store.snapshot().cacheReading}}));
        """)

        assert found == {"before": None, "during": dict(VIEW, line=LINE), "after": None,
                         "updating": False, "next": None}

    def test_a_snapshot_that_says_it_is_read_as_the_feed_is(self):
        """A page opened while the update reads is told by its snapshot."""
        found = store(f"""
            store.snapshots.set(key, {{conversation: {{cache_update: true,
                cache_reading: Object.assign({{}}, VIEW, {{line: {json.dumps(LINE)}}})}}}});
            console.log(JSON.stringify(store.cacheReading()));
        """)

        assert found == dict(VIEW, line=LINE)

    def test_another_thread_s_reading_is_not_this_one_s(self):
        found = store(f"""
            store.snapshots.set(NS.conversationKey("Ada", "t2"), {{conversation: {{}}}});
            store.apply({{protocol_version: 2, server_epoch: "e", stream_cursor: ++cursor,
                          kind: "cache_update", conversation: {{character: "Ada", thread_id: "t2"}},
                          payload: {{updating: true, progress: VIEW, line: {json.dumps(LINE)}}}}});
            console.log(JSON.stringify({{mine: store.cacheReading()}}));
        """)

        assert found == {"mine": None}


STATUS = """
const shell = Object.create(NS.Shell.prototype);
const status = document.createElement("p");
shell.nodes = {status};
const said = (extra) => {
    shell.renderStatus(Object.assign({ready: true, connected: true, everConnected: true,
                                      error: "", selection: {character: "Ada", thread: "t1"},
                                      characters: ["Ada"], operation: null, writing: false},
                                     extra || {}));
    return {text: status.textContent, kind: status.dataset.kind,
            reading: status.dataset.reading || null,
            width: status.style.getPropertyValue("--forge-assistant-reading") || null};
};
const VIEW = __VIEW__;
"""


def status(scenario: str) -> dict:
    return run(STATUS.replace("__VIEW__", json.dumps(VIEW)) + scenario, sources=("shell",))


class TestTheStatusLine:
    def test_a_reply_waiting_on_a_reading_says_it_and_its_bar_fills(self):
        found = status(f"""
            console.log(JSON.stringify(said({{operation: {{terminal: false,
                status: {json.dumps(SAID)}, since: Date.now() - 60000, progress: VIEW}}}})));
        """)

        assert found == {"text": SAID, "kind": "info", "reading": "1", "width": "45.0%"}

    def test_a_reading_says_how_long_is_left_so_no_count_is_kept_beside_it(self):
        """A minute's wait with no words says ``1:00`` beside its phase; one that
        says how far it has read says how long is left instead."""
        found = status(f"""
            const counted = said({{operation: {{terminal: false, status: "Replying…",
                                                since: Date.now() - 60000}}}});
            const reading = said({{operation: {{terminal: false, status: {json.dumps(SAID)},
                                                since: Date.now() - 60000, progress: VIEW}}}});
            console.log(JSON.stringify({{counted: counted.text, reading: reading.text}}));
        """)

        assert found == {"counted": "Replying… 1:00", "reading": SAID}

    def test_the_next_line_takes_the_bar_away(self):
        found = status(f"""
            said({{operation: {{terminal: false, status: {json.dumps(SAID)}, since: Date.now(),
                                progress: VIEW}}}});
            console.log(JSON.stringify(said({{operation: {{terminal: false,
                status: "Generating…", since: Date.now()}}}})));
        """)

        assert found == {"text": "Generating…", "kind": "info", "reading": None,
                         "width": None}

    def test_the_cache_update_says_how_far_quietly_and_fills(self):
        found = status(f"""
            console.log(JSON.stringify(said({{cacheUpdate: true,
                cacheReading: Object.assign({{}}, VIEW, {{line: {json.dumps(LINE)}}})}})));
        """)

        assert found == {"text": LINE, "kind": "updating", "reading": "1", "width": "45.0%"}

    def test_before_it_has_said_the_update_s_line_is_as_it_was(self):
        found = status("console.log(JSON.stringify(said({cacheUpdate: true, "
                       "cacheReading: null})));")

        assert found == {"text": "Updating cache…", "kind": "updating", "reading": None,
                         "width": None}

    def test_ready_after_it_draws_no_bar(self):
        found = status(f"""
            said({{cacheUpdate: true,
                   cacheReading: Object.assign({{}}, VIEW, {{line: {json.dumps(LINE)}}})}});
            console.log(JSON.stringify(said({{cacheUpdate: false}})));
        """)

        assert found == {"text": "Ready.", "kind": "info", "reading": None, "width": None}

    def test_say_holds_a_share_between_none_and_all(self):
        found = status("""
            const widths = [1.6, -1, 0.123].map((share) => {
                shell.say("Reading…", "info", share);
                return status.style.getPropertyValue("--forge-assistant-reading");
            });
            shell.say("Reading…", "info", NaN);
            console.log(JSON.stringify({widths, after: status.dataset.reading || null}));
        """)

        assert found == {"widths": ["100.0%", "0.0%", "12.3%"], "after": None}
