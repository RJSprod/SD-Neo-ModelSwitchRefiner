"""The status line while the conversation comes back after a re-roll (docs/07 §71), in
the Forge Assistant's store and panel, under node -- the harness of
``tests/test_assistant_reading_js.py``.

The update after a re-rolled prompt says what it is for from its start, before
llama-server says how far: the store keeps that line with no bar, the panel says it, and
how far follows it once said.
"""

from __future__ import annotations

import json

from test_assistant_reading_js import STORE, VIEW, status

RESTORE = "Bringing the conversation back after the re-roll…"
FAR = RESTORE + " 45% of 26,000 tokens, about 12 s left"


def store(scenario: str) -> dict:
    from test_assistant_js import run

    return run(STORE.replace("__VIEW__", json.dumps(VIEW)) + scenario, sources=("store",))


class TestTheStore:
    def test_a_reading_that_says_what_it_is_for_keeps_the_line_before_how_far(self):
        found = store(f"""
            event("cache_update", {{updating: true, line: {json.dumps(RESTORE)}}});
            const before = store.snapshot().cacheReading;
            event("cache_update", {{updating: true, progress: VIEW, line: {json.dumps(FAR)}}});
            const during = store.snapshot().cacheReading;
            event("cache_update", {{updating: false}});
            console.log(JSON.stringify({{before, during, after: store.snapshot().cacheReading}}));
        """)

        assert found == {"before": {"line": RESTORE}, "during": dict(VIEW, line=FAR),
                         "after": None}

    def test_a_plain_update_keeps_nothing_before_llama_server_says(self):
        found = store("""
            event("cache_update", {updating: true});
            console.log(JSON.stringify(store.snapshot().cacheReading));
        """)

        assert found is None

    def test_a_page_opened_meanwhile_is_told_by_its_snapshot(self):
        found = store(f"""
            store.snapshots.set(key, {{conversation: {{cache_update: true,
                cache_reading: {{line: {json.dumps(RESTORE)}}}}}}});
            console.log(JSON.stringify(store.cacheReading()));
        """)

        assert found == {"line": RESTORE}


class TestThePanel:
    def test_it_says_the_line_with_no_bar_and_then_how_far(self):
        found = status(f"""
            const first = said({{cacheUpdate: true, cacheReading: {{line: {json.dumps(RESTORE)}}}}});
            const then = said({{cacheUpdate: true,
                cacheReading: Object.assign({{}}, VIEW, {{line: {json.dumps(FAR)}}})}});
            console.log(JSON.stringify({{first, then}}));
        """)

        assert found["first"] == {"text": RESTORE, "kind": "updating", "reading": None,
                                  "width": None}
        assert found["then"] == {"text": FAR, "kind": "updating", "reading": "1",
                                 "width": "45.0%"}
