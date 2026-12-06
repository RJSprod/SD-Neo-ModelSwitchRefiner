"""What a page script draws in red or amber reaches ``model_chain.log``.

``javascript/mc_shown.js`` is the page's half of "i need all errors in logs. it
flashes some red text but you don't see it in logs?" (the user, 2026-12-06):
every red or amber line a script draws on its own is posted, once, to the
Forge Assistant's journal as a ``shown`` entry (the server's half is
``tests/test_assistant_journal.py``), and so is an error a script of this
extension's did not catch. These run it in node against a stand-in of the
assistant's store, whose ``request`` adds the page's key and a deadline in the
real page.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "javascript" / "mc_shown.js"

FOLDER = "https://forge.example:7860/file=C:/Users/someone/sd/extensions/SD-Neo-ModelSwitchRefiner/javascript/"
"""Where Forge serves this extension's scripts from: ``file=`` and the absolute
path on the machine, which no log line may carry."""

ELSEWHERE = "https://forge.example:7860/file=C:/Users/someone/sd/extensions/another/javascript/"

HARNESS = """
let now = 1000000;
Date.now = () => now;
const timers = [];
const listeners = {};
const posted = [];
let key = __KEY__;
let failing = __FAILING__;
const store = {
    key: () => key,
    request(path, init) {
        if (failing === "throw") throw new Error("the store is gone");
        posted.push({path: path, method: init.method, headers: init.headers,
                     deadline: init.deadline, entry: JSON.parse(init.body)});
        if (failing === "reject") return Promise.reject(new Error("401"));
        return Promise.resolve({ok: true, file: "model_chain.log"});
    },
};
globalThis.document = {currentScript: __CURRENT__};
globalThis.window = {
    setTimeout(fn, ms) { timers.push({fn: fn, ms: ms}); return timers.length; },
    clearTimeout(id) { if (timers[id - 1]) timers[id - 1].fn = null; },
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
};
if (__STORE__) window.forgeAssistant = {store: () => store};

function load() {
    SOURCE
}
load();
const S = window.mcShown;
function tick() {
    const due = timers.splice(0);
    for (const timer of due) if (timer.fn) timer.fn();
    return due.filter((timer) => timer.fn).map((timer) => timer.ms);
}
function fire(type, event) { for (const fn of listeners[type] || []) fn(event); }
const FOLDER = __FOLDER__;
const ELSEWHERE = __ELSEWHERE__;
const out = {};
__SCENARIO__
await new Promise((resolve) => setImmediate(resolve));
out.posted = posted;
out.pending = S._pending.length;
console.log(JSON.stringify(out));
"""


def run(scenario: str, *, store: bool = True, key: str = "k", failing: str = "",
        current: bool = True) -> dict:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    script = {"src": FOLDER + "mc_shown.js?1733400000.123"} if current else None
    harness = (HARNESS.replace("__KEY__", json.dumps(key))
               .replace("__CURRENT__", json.dumps(script))
               .replace("__FAILING__", json.dumps(failing))
               .replace("__STORE__", json.dumps(store))
               .replace("__FOLDER__", json.dumps(FOLDER))
               .replace("__ELSEWHERE__", json.dumps(ELSEWHERE))
               .replace("__SCENARIO__", scenario)
               .replace("SOURCE", SCRIPT.read_text(encoding="utf-8")))
    result = subprocess.run(["node", "--input-type=module"], input=harness, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def entries(out: dict) -> list[dict]:
    return [post["entry"] for post in out["posted"]]


class TestALine:
    def test_a_red_line_is_posted_to_the_journal_as_a_shown_entry(self):
        out = run("out.said = S.say('Could not reach the server.', 'error', 'the Forge Assistant');")

        assert out["said"] is True
        [post] = out["posted"]
        assert post["path"] == "/journal" and post["method"] == "POST"
        assert post["headers"] == {"Content-Type": "application/json"}
        assert post["deadline"] == 8000, "a request without a deadline is a bug on this page"
        assert post["entry"] == {"kind": "shown", "where": "the Forge Assistant", "level": "error",
                                 "text": "Could not reach the server."}

    def test_amber_is_a_warning_and_nothing_else_is_sent(self):
        out = run("""
            out.said = [S.say('No microphone is allowed.', 'warn', 'Voice Chat'),
                        S.say('Ready.', 'info', 'Voice Chat'), S.say('Saved.', 'ok', 'Voice Chat'),
                        S.say('Listening.', '', 'Voice Chat'), S.say('', 'error', 'Voice Chat'),
                        S.say('  ', 'error', 'Voice Chat')];
        """)

        assert out["said"] == [True, False, False, False, False, False]
        assert [(entry["level"], entry["text"]) for entry in entries(out)] == [
            ("warn", "No microphone is allowed.")]

    def test_a_line_drawn_again_is_sent_again_only_after_it_has_been_away(self):
        """The window slides with every sighting: a status line redrawn on
        every beat is one entry until it has been off the screen five minutes."""
        out = run("""
            out.said = [];
            for (const at of [0, 200, 450, 450 + 299, 450 + 299 + 300]) {
                now = 1000000 + at * 1000;
                out.said.push(S.say('Could not reach the server.', 'error', 'the Forge Assistant'));
            }
        """)

        assert out["said"] == [True, False, False, False, True]

    def test_the_same_words_elsewhere_are_a_line_of_their_own(self):
        out = run("""
            out.said = [S.say('Refused.', 'warn', 'the Voice Box'), S.say('Refused.', 'warn', 'Voice Chat'),
                        S.say('Refused.', 'error', 'Voice Chat'), S.say('Refused.', 'warn', 'Voice Chat')];
        """)

        assert out["said"] == [True, True, True, False]

    def test_what_a_line_quotes_is_left_out_and_its_words_folded_and_capped(self):
        out = run("""
            S.say('Speaker 1\\'s sample "My Voice 3" is no longer in the library.', 'warn', 'the Voice Box');
            S.say('The take \\u201cdraft two\\u201d\\n  could   not be saved.', 'error', 'the Voice Box');
            S.say('word '.repeat(400), 'error', 'the Voice Box');
        """)

        said = [entry["text"] for entry in entries(out)]
        assert said[0] == "Speaker 1's sample \"\u2026\" is no longer in the library."
        assert said[1] == "The take \u201c\u2026\u201d could not be saved."
        assert len(said[2]) == 1000 and said[2].endswith("\u2026")

    def test_no_more_than_twenty_a_minute(self):
        out = run("""
            out.first = [];
            for (let n = 0; n < 25; n += 1) out.first.push(S.say('Refusal ' + n + '.', 'warn', 'the page'));
            now += 60000;
            out.later = S.say('Refusal 25.', 'warn', 'the page');
        """)

        assert out["first"] == [True] * 20 + [False] * 5
        assert out["later"] is True
        assert len(out["posted"]) == 21


class TestTheJournalsDoor:
    def test_a_line_waits_for_the_store_and_its_key_and_is_sent_once_both_are_there(self):
        out = run("""
            out.said = S.say('Could not reach the server.', 'error', 'the Forge Assistant');
            out.before = posted.length;
            out.retry = tick();
            out.still = posted.length;
            window.forgeAssistant = {store: () => store};
            tick();
            out.left = timers.length;
        """, store=False)

        assert out["said"] is True and out["before"] == 0 and out["still"] == 0
        assert out["retry"] == [5000], "asked again five seconds later"
        assert len(out["posted"]) == 1 and out["pending"] == 0
        assert out["left"] == 0, "nothing more is asked once it is sent"

    def test_a_page_without_its_key_is_not_asked_to_find_one_for_a_log_line(self):
        """A request without the key is refused, and a refusal sets the store
        renewing its key; a line waits for a key rather than start that."""
        out = run("""
            S.say('Could not reach the server.', 'error', 'the Forge Assistant');
            out.before = posted.length;
            tick();
            key = 'k2';
            tick();
        """, key="")

        assert out["before"] == 0 and len(out["posted"]) == 1

    def test_a_line_that_finds_no_journal_for_a_minute_is_dropped(self):
        out = run("""
            S.say('Could not reach the server.', 'error', 'the Forge Assistant');
            out.waits = [];
            for (let n = 0; n < 14; n += 1) out.waits.push(tick().length);
            out.dropped = S._pending.length;
            window.forgeAssistant = {store: () => store};
            S.say('The model could not start.', 'error', 'the Forge Assistant');
        """, store=False)

        assert out["waits"] == [1] * 12 + [0, 0], "twelve more tries, five seconds apart"
        assert out["dropped"] == 0
        assert [entry["text"] for entry in entries(out)] == ["The model could not start."]

    @pytest.mark.parametrize("failing", ["throw", "reject"])
    def test_a_journal_that_fails_is_nothing_at_all(self, failing):
        """A refused post leaves no unhandled rejection: node ends a script on one."""
        out = run("out.said = S.say('Could not reach the server.', 'error', 'the Forge Assistant');",
                  failing=failing)

        assert out["said"] is True

    def test_loading_it_twice_keeps_one(self):
        out = run("""
            const first = window.mcShown;
            load();
            out.same = window.mcShown === first;
            out.listening = [(listeners.error || []).length, (listeners.unhandledrejection || []).length];
        """)

        assert out["same"] is True and out["listening"] == [1, 1]


class TestAnErrorNobodyCaught:
    def test_the_folder_is_this_scripts_own(self):
        out = run("out.folder = S.state.folder;")

        assert out["folder"] == FOLDER

    def test_a_script_that_cannot_say_where_it_came_from_takes_no_error_for_its_own(self):
        out = run("""
            out.folder = S.state.folder;
            out.ours = [S.ours(FOLDER + 'voice_box.js'), S.ours('anything at all')];
            fire('error', {message: 'Uncaught TypeError: x', filename: FOLDER + 'voice_box.js', lineno: 2,
                           error: null});
        """, current=False)

        assert out["folder"] == "" and out["ours"] == [False, False]
        assert out["posted"] == []

    def test_every_address_is_cut_to_its_files_name_with_its_line(self):
        out = run("""
            out.cut = [
                S.cut('at Shell.say (' + FOLDER + 'forge_assistant.js?1733400000.5:812:9)'),
                S.cut('Shell.prototype.say@' + FOLDER + 'forge_assistant.js?1733400000.5:812:9'),
                S.cut('Failed to fetch ' + FOLDER + 'chunk.js?1#top and gave up'),
                S.cut('Could not reach https://forge.example:7860 at all'),
                S.cut('Could not reach https://forge.example:7860/ at all'),
                S.cut('at file:///C:/Users/someone/page.js:3:4'),
                S.cut('nothing to cut: 12:30'),
            ];
        """)

        assert out["cut"] == [
            "at Shell.say (forge_assistant.js:812:9)",
            "Shell.prototype.say@forge_assistant.js:812:9",
            "Failed to fetch chunk.js and gave up",
            "Could not reach the page at all",
            "Could not reach the page at all",
            "at page.js:3:4",
            "nothing to cut: 12:30",
        ]

    def test_an_error_in_our_script_is_sent_with_its_stack_and_no_address(self):
        out = run("""
            fire('error', {message: 'Uncaught TypeError: node is null',
                           filename: FOLDER + 'forge_assistant.js?1733400000.5', lineno: 812,
                           error: {name: 'TypeError', message: 'node is null',
                                   stack: 'TypeError: node is null\\n    at Shell.say (' + FOLDER +
                                          'forge_assistant.js?1733400000.5:812:9)\\n    at ' +
                                          'https://forge.example:7860/assets/Index-x1.js:4:10'}});
        """)

        [entry] = entries(out)
        assert entry == {
            "kind": "shown", "where": "a page script", "level": "error",
            "text": "Uncaught TypeError: node is null (forge_assistant.js:812)",
            "detail": "TypeError: node is null\nat Shell.say (forge_assistant.js:812:9)\nat Index-x1.js:4:10",
        }
        assert "Users" not in json.dumps(out["posted"]) and "forge.example" not in json.dumps(out["posted"])

    def test_an_error_elsewhere_is_left_alone(self):
        out = run("""
            fire('error', {message: 'Uncaught ReferenceError: x is not defined',
                           filename: ELSEWHERE + 'theirs.js', lineno: 3,
                           error: {name: 'ReferenceError', message: 'x is not defined',
                                   stack: 'ReferenceError: x is not defined\\n    at ' + ELSEWHERE + 'theirs.js:3:1'}});
            fire('error', {message: 'Script error.', filename: '', lineno: 0, error: null});
        """)

        assert out["posted"] == []

    def test_an_error_elsewhere_that_passed_through_ours_is_ours(self):
        out = run("""
            fire('error', {message: 'Uncaught RangeError: too deep', filename: ELSEWHERE + 'theirs.js',
                           lineno: 3, error: {name: 'RangeError', message: 'too deep',
                                              stack: 'RangeError: too deep\\n    at ' + ELSEWHERE +
                                                     'theirs.js:3:1\\n    at ' + FOLDER + 'voice_box.js:90:2'}});
        """)

        assert [entry["text"] for entry in entries(out)] == ["Uncaught RangeError: too deep (theirs.js:3)"]

    def test_an_address_in_the_message_is_cut_to_its_file(self):
        out = run("""
            fire('error', {message: 'Uncaught TypeError: Failed to fetch dynamically imported module: '
                                    + FOLDER + 'chunk.js?1', filename: FOLDER + 'llm_studio.js', lineno: 1,
                           error: null});
        """)

        assert [entry["text"] for entry in entries(out)] == [
            "Uncaught TypeError: Failed to fetch dynamically imported module: chunk.js (llm_studio.js:1)"]

    def test_a_promise_of_ours_rejected_and_never_caught(self):
        out = run("""
            fire('unhandledrejection', {reason: {name: 'TypeError', message: 'store is undefined',
                                                 stack: 'TypeError: store is undefined\\n    at send (' + FOLDER + 'forge_assistant_store.js:40:3)'}});
            fire('unhandledrejection', {reason: {name: 'Error', message: 'not ours',
                                                 stack: 'Error: not ours\\n    at ' + ELSEWHERE + 'theirs.js:1:1'}});
            fire('unhandledrejection', {reason: 'a bare string'});
        """)

        assert entries(out) == [{
            "kind": "shown", "where": "a page script", "level": "error",
            "text": "A promise was rejected and nothing caught it: TypeError: store is undefined",
            "detail": "TypeError: store is undefined\nat send (forge_assistant_store.js:40:3)",
        }]

    def test_an_error_a_helper_caught_is_sent_with_what_it_could_not_do(self):
        out = run("""
            out.said = S.caught('LLM Studio could not draw the row', {name: 'TypeError', message: 'row is null',
                                stack: 'TypeError: row is null\\n    at draw (' + FOLDER + 'llm_studio.js:7:7)'},
                                'LLM Studio');
            S.caught('The theme could not fit the header', 'a sentence', 'the Model Chain theme');
        """)

        assert out["said"] is True
        assert entries(out) == [
            {"kind": "shown", "where": "LLM Studio", "level": "error",
             "text": "LLM Studio could not draw the row: TypeError: row is null",
             "detail": "TypeError: row is null\nat draw (llm_studio.js:7:7)"},
            {"kind": "shown", "where": "the Model Chain theme", "level": "error",
             "text": "The theme could not fit the header: a sentence"},
        ]
