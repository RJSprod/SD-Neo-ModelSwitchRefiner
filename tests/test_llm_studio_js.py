"""The LLM Studio polish script, executed rather than read.

One thing in that file is arithmetic, and arithmetic is worth running.

It measures how much room the conversation workspace has and publishes it as a
custom property, and the first version of it measured from
``getBoundingClientRect().top`` alone. That falls as the page scrolls, so
``innerHeight - top`` *grows* as the page scrolls -- and since the number is
then used to set the height of an element on that page, a taller element means
more page to scroll, which means a larger measurement next time. What that
looks like from the outside is a panel that grows a little on every click, with
blank space under the messages, and it is not a thing any amount of reading the
file makes obvious.

So the property is asserted to be **scroll-invariant**: the same element, in the
same place in the document, measured at two scroll positions, has to publish the
same height. That is the whole bug, stated as a test.

The transcript's anchoring is here for the same reason and has the same shape of
bug behind it. Whether to follow a reply is a question about where the reader
*was*, and the first version asked it from inside a MutationObserver -- which
runs after the new content is in the DOM, so a reply longer than the slack made
the answer "no" for somebody who had been at the bottom a millisecond earlier.
The observer's own callback is captured and driven here, against a scroller
whose numbers a test can set, which is the only way to ask "and what did it do
about it?" without a browser.

These run under node, which is not a Forge dependency, so they skip without it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "javascript" / "llm_studio.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


HARNESS = """
// A workspace WORKSPACE_TOP pixels down a document, in a WINDOW_HEIGHT window,
// looked at with the page scrolled by SCROLLED. The tab around it is offered
// too, higher up the page, so that a version of the script which measures the
// wrong element is measured rather than skipped.
const STUDIO_TOP = WORKSPACE_TOP - 60;

function element(id, top) {
    const style = {
        values: {},
        setProperty(name, value) { style.values[name] = value; },
        removeProperty(name) { delete style.values[name]; },
        getPropertyValue(name) { return style.values[name] || ""; },
    };
    return {
        id,
        style,
        top,
        // Not null: null is how this script recognises an element in a tab
        // that is not open, and skips it.
        offsetParent: {},
        dataset: {},
        tagName: "DIV",
        scrollHeight: 2000,
        clientHeight: 400,
        scrollTop: 0,
        querySelector: () => null,
        querySelectorAll: () => [],
        addEventListener() {},
        getBoundingClientRect() {
            // The viewport-relative top falls by exactly the scroll offset,
            // which is the whole of what a scrolled page changes.
            return {top: top - SCROLLED, height: 400, bottom: 0, left: 0, right: 0};
        },
    };
}

const elements = {
    "mc-llm-studio": element("mc-llm-studio", STUDIO_TOP),
    "mc-llm-chat": element("mc-llm-chat", WORKSPACE_TOP),
};

// The page, as tall as whatever the workspace was given plus whatever sits
// under it -- the container's own bottom padding, and anything the host puts
// after the tab. TRAILING is that strip, and it is what makes the page scroll
// when the workspace has been sized only against the window.
const page = {
    scrollTop: SCROLLED,
    clientHeight: WINDOW_HEIGHT,
    get scrollHeight() {
        const published = elements["mc-llm-chat"].style.getPropertyValue("--mc-llm-available");
        const height = published ? parseInt(published, 10) : 400;
        return WORKSPACE_TOP + height + TRAILING;
    },
    getAttribute: () => null,
    setAttribute() {},
    removeAttribute() {},
};

globalThis.document = {
    documentElement: page,
    querySelector: (selector) => elements[selector.replace("#", "")] || null,
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = WINDOW_HEIGHT;
globalThis.scrollY = SCROLLED;
globalThis.addEventListener = () => {};
globalThis.setTimeout = (fn) => { fn(); return 0; };
// Swallowed rather than run: a real interval keeps node alive after the
// harness has printed its answer, and neither harness is about the clock.
globalThis.setInterval = () => 0;
globalThis.MutationObserver = function () { this.observe = () => {}; };
globalThis.gradioApp = () => globalThis.document;

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());

const read = (id) => elements[id].style.getPropertyValue("--mc-llm-available");
console.log(JSON.stringify({
    chat: read("mc-llm-chat"),
    studio: read("mc-llm-studio"),
    // Whichever element the script chose to publish on, so a measurement made
    // against the wrong one is still measured rather than skipped.
    available: read("mc-llm-chat") || read("mc-llm-studio"),
}));
"""


def published(top: int = 240, window: int = 900, scrolled: int = 0,
              trailing: int = 0) -> dict:
    harness = (
        HARNESS.replace("SOURCE", SCRIPT.read_text())
        .replace("WORKSPACE_TOP", json.dumps(top))
        .replace("WINDOW_HEIGHT", json.dumps(window))
        .replace("TRAILING", json.dumps(trailing))
        .replace("SCROLLED", json.dumps(scrolled))
    )
    # On standard input, not as `-e`: Linux takes no single argument over
    # 128 KiB (MAX_ARG_STRLEN), and the script with a harness round it is more.
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def measure(top: int = 240, window: int = 900, scrolled: int = 0,
            trailing: int = 0) -> str:
    """What the script published, wherever it published it."""
    return published(top, window, scrolled, trailing)["available"]


def pixels(value: str) -> int:
    assert value.endswith("px"), value
    return int(value[:-2])


class TestFittingTheWorkspace:
    def test_it_publishes_the_room_below_where_the_workspace_starts(self):
        """Not below where the *tab* starts. The mode selector, the model
        chooser and the status line sit in between, and measuring from the top
        of the tab handed the workspace their height as well -- which is exactly
        how far below the fold the composer ended up."""
        found = published(top=240, window=900)

        assert found["chat"], "the workspace was not measured"
        assert 860 - 240 <= pixels(found["chat"]) <= 900 - 240

    def test_the_measurement_does_not_move_when_the_page_is_scrolled(self):
        """The regression this file exists for. A measurement that grew with
        the scroll offset fed the height it set, and the panel grew on every
        click until it was twice the window with blank space under it."""
        unscrolled = measure(top=240, window=900, scrolled=0)

        for offset in (120, 400, 900, 2000):
            assert measure(top=240, window=900, scrolled=offset) == unscrolled

    def test_it_is_never_taller_than_the_window(self):
        """A measurement that has somehow gone wrong should cost a workspace
        that is a little short, never one that cannot be scrolled back out of."""
        for window in (700, 900, 1400):
            assert pixels(measure(top=0, window=window)) <= window

    def test_it_does_not_give_back_room_for_overflow_that_is_not_its_own(self):
        """There was a pass here that read the page's scrollHeight and shrank
        the workspace by whatever still hung below the fold, to find a strip
        left behind by a hidden footer without naming it.

        It found the wrong thing. The page's overflow is not all this
        extension's -- the host's layout has its own -- so what the workspace
        gave back was somebody else's, and what appeared was a band of empty
        space *above* the strip, with the page still scrolling. Reported as
        "your fix added space instead of removed it". A footer is a thing that
        can be named, and style.css names it."""
        for trailing in (0, 48, 5000):
            assert pixels(measure(top=240, window=900, trailing=trailing)) == 900 - 240 - 16

    def test_a_window_too_short_to_lay_out_in_publishes_nothing(self):
        """Below that, style.css hands the page its scroll bar back rather than
        squeezing the transcript into nothing."""
        assert measure(top=240, window=420) == ""


# --------------------------------------------------------------------------- #
# The transcript's anchoring
# --------------------------------------------------------------------------- #


ANCHOR = """
// A transcript holder with one scrolling child, and a captured
// MutationObserver so a test can say "and then content arrived".
const mutations = [];
const scrollListeners = [];
const listeners = {};

const bubbles = {
    tagName: "DIV",
    dataset: {},
    style: {setProperty() {}, removeProperty() {}, getPropertyValue: () => ""},
    scrollHeight: 1000,
    clientHeight: 400,
    scrollTop: START_SCROLL_TOP,
    querySelectorAll: () => [],
    querySelector: () => null,
    addEventListener: (kind, fn) => {
        if (kind === "scroll") scrollListeners.push(fn);
        (listeners[kind] = listeners[kind] || []).push(fn);
    },
};

const holder = {
    tagName: "DIV",
    dataset: {},
    offsetParent: {},
    style: {setProperty() {}, removeProperty() {}, getPropertyValue: () => ""},
    // The holder itself does not overflow; the child does. That is the shape
    // Gradio actually renders, and finding the right child is part of what is
    // being tested.
    scrollHeight: 400,
    clientHeight: 400,
    scrollTop: 0,
    querySelectorAll: () => [bubbles],
    querySelector: () => null,
    addEventListener() {},
    getBoundingClientRect: () => ({top: 240, height: 400, bottom: 0, left: 0, right: 0}),
};

globalThis.document = {
    documentElement: {scrollTop: 0, getAttribute: () => null,
                      setAttribute() {}, removeAttribute() {}},
    querySelector: (selector) =>
        (selector === "#mc-llm-chat-transcript" ? holder : null),
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = () => {};
globalThis.setTimeout = (fn) => { fn(); return 0; };
// Swallowed rather than run: a real interval keeps node alive after the
// harness has printed its answer, and neither harness is about the clock.
globalThis.setInterval = () => 0;
// The clock the reader's hand is timed by, moved only by a {wait} step.
let now = 1000;
globalThis.performance = {now: () => now};
globalThis.MutationObserver = function (callback) {
    mutations.push(callback);
    this.observe = () => {};
};
globalThis.gradioApp = () => globalThis.document;

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());

// What the reader did, if anything, in order: a number is a scroll to that
// position, reported the way a browser reports it; {wheel: dy} is a wheel
// turned, which a browser reports before it scrolls anything; {wait: ms} is
// time passing; {box: px} is the box made that tall by the layout, which
// fires no scroll when the position needs no clamping.
const steps = READER_SCROLL_TOP === null ? []
    : (Array.isArray(READER_SCROLL_TOP) ? READER_SCROLL_TOP : [READER_SCROLL_TOP]);
for (const step of steps) {
    if (typeof step === "number") {
        bubbles.scrollTop = step;
        scrollListeners.forEach((fn) => fn());
    } else if (step && typeof step.wheel === "number") {
        (listeners.wheel || []).forEach((fn) => fn({deltaY: step.wheel, deltaMode: 0}));
    } else if (step && typeof step.wait === "number") {
        now += step.wait;
    } else if (step && typeof step.box === "number") {
        bubbles.clientHeight = step.box;
    }
}

// And then a reply arrives: taller content, and — when COLLAPSE is true — the
// scrollTop a re-render leaves behind when the list is empty for an instant.
bubbles.scrollHeight = GROWN_HEIGHT;
if (COLLAPSE) bubbles.scrollTop = 0;
mutations.forEach((fn) => fn());

console.log(JSON.stringify({scrollTop: bubbles.scrollTop, watched: scrollListeners.length}));
"""


def arrival(start: int = 600, reader=None, grown: int = 1600, collapse: bool = False) -> dict:
    """Open a transcript, optionally scroll it, then let a reply land."""
    harness = (
        ANCHOR.replace("SOURCE", SCRIPT.read_text())
        .replace("START_SCROLL_TOP", json.dumps(start))
        .replace("READER_SCROLL_TOP", json.dumps(reader))
        .replace("GROWN_HEIGHT", json.dumps(grown))
        .replace("COLLAPSE", "true" if collapse else "false")
    )
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestAnchoringTheTranscript:
    """At the end, stay at the end. Away from it, stay where you are."""

    def test_it_watches_the_child_that_scrolls_not_the_holder(self):
        """Gradio's transcript does not overflow; the list inside it does."""
        assert arrival()["watched"] == 1

    def test_a_reader_at_the_end_is_carried_to_the_new_end(self):
        """The regression. The reply is 600px taller than the slack, which is
        exactly the case the old check got wrong: it asked whether we were near
        the bottom *after* the reply landed, and the answer was no."""
        landed = arrival(start=600, reader=600, grown=1600)

        assert landed["scrollTop"] == 1600

    def test_a_little_away_from_the_end_is_away_from_it(self):
        """The rule as asked for: "if i scroll away from the bottom even just a
        little bit, i become undocked". There is no slack any more -- the old
        100 px agreed with Gradio's own Chatbot, and both put a reader who had
        scrolled up less than that back at the end with every chunk."""
        assert arrival(start=600, reader=[{"wheel": -50}, 550, {"wait": 400}],
                       grown=1600)["scrollTop"] == 550

    def test_a_scroll_with_no_hand_heard_is_the_layouts(self):
        """2026-12-06: "it should not be any other event but me touching the
        screen, dpad, or scroll wheel. No other event should un dock it." The
        same scroll with nothing of the reader's heard -- the composer fitting
        itself, the browser keeping the scroll in range -- and a reply is
        followed to the end."""
        assert arrival(start=600, reader=550, grown=1600)["scrollTop"] == 1600

    def test_a_chunk_that_lands_between_the_wheel_and_its_scroll_waits_for_it(self):
        """A chunk can land between the wheel and the scroll it causes: the
        wheel is the reader's hand on the transcript, and nothing is followed
        out from under it."""
        assert arrival(start=600, reader=[{"wheel": -3}], grown=1600)["scrollTop"] == 600

    def test_a_wheel_upward_that_scrolls_nothing_leaves_the_reader_docked(self):
        """2026-12-06: "make it so it always shows the last reply unless I
        explicitly scroll". A wheel is not a scroll -- a brush of a touchpad,
        a zoom -- and once the hand has let go, a reader it never moved is
        still at the end and follows the next reply."""
        landed = arrival(start=600, reader=[{"wheel": -3}, {"wait": 400}], grown=1600)

        assert landed["scrollTop"] == 1600

    def test_a_wheel_downward_does_not_undock(self):
        assert arrival(start=600, reader=[{"wheel": 100}], grown=1600)["scrollTop"] == 1600

    def test_reaching_the_end_again_docks_again(self):
        landed = arrival(start=600, reader=[{"wheel": -100}, 300, 590, 600, {"wait": 400}],
                         grown=1600)

        assert landed["scrollTop"] == 1600

    def test_while_the_hand_is_still_on_it_a_reply_waits(self):
        landed = arrival(start=600, reader=[{"wheel": -100}, 300, 590, 600], grown=1600)

        assert landed["scrollTop"] == 600

    def test_most_of_the_way_down_is_not_the_end(self):
        assert arrival(start=600, reader=[{"wheel": -300}, 300, 590, {"wait": 400}],
                       grown=1600)["scrollTop"] == 590

    def test_a_wheel_downward_at_the_end_docks_without_a_scroll(self):
        """At the very end nothing can scroll, so no scroll event comes. The
        reader is undocked and at the end once the box has grown to meet them
        (a composer that shrank), which moves nothing and fires nothing."""
        landed = arrival(start=600, reader=[{"wheel": -10}, 590, {"wait": 400}, {"box": 410},
                                            {"wheel": 100}], grown=1600)

        assert landed["scrollTop"] == 1600

    def test_undocked_at_the_end_it_stays_undocked_until_the_reader_pushes(self):
        landed = arrival(start=600, reader=[{"wheel": -10}, 590, {"wait": 400}, {"box": 410}],
                         grown=1600)

        assert landed["scrollTop"] == 590

    def test_a_reader_who_has_scrolled_away_is_left_where_they_are(self):
        landed = arrival(start=600, reader=[{"wheel": -480}, 120, {"wait": 400}], grown=1600)

        assert landed["scrollTop"] == 120

    def test_a_re_render_does_not_throw_them_to_the_top(self):
        """A full re-render empties the list for an instant, and scrollTop is
        clamped to a scrollHeight that was briefly zero. Nobody scrolled."""
        landed = arrival(start=600, reader=[{"wheel": -480}, 120, {"wait": 400}], grown=1600,
                         collapse=True)

        assert landed["scrollTop"] == 120

    def test_a_thread_just_opened_shows_its_newest_message(self):
        """No scroll event has happened yet, so there is nothing recorded to
        hold — and the newest message is what somebody opening a chat wants."""
        landed = arrival(start=0, reader=None, grown=1600)

        assert landed["scrollTop"] == 1600


# --------------------------------------------------------------------------- #
# The elapsed-time readout
# --------------------------------------------------------------------------- #
#
# The rule worth executing is not the formatting, it is *where the clock is
# kept*. A run's status line is replaced wholesale every time the run says
# something new -- "Starting…", "Replying…" are three separate elements, not
# one element with three texts -- so a start time stored on the line itself
# resets at each of them, and a reply that took ninety seconds reads as having
# taken five. It is kept on the component instead, which survives the run, and
# is cleared when the run stops being busy. That is what these drive.

CLOCK = """
// A status component whose notice can be replaced under it, as Gradio replaces
// it: a fresh object with the same class, exactly as a repaint produces.
function notice(measured) {
    const children = [];
    return {
        className: "mc-llm-notice mc-llm-busy" + (measured ? " mc-llm-measured" : ""),
        querySelector(selector) {
            return children.find((child) => "." + child.className === selector) || null;
        },
        appendChild(child) { children.push(child); },
    };
}

const status = {
    dataset: {},
    current: notice(),
    querySelector(selector) {
        return selector === ".mc-llm-busy" ? status.current : null;
    },
};

const now = {value: 0};
globalThis.Date = {now: () => now.value};
globalThis.document = {
    documentElement: {scrollTop: 0, getAttribute: () => null,
                      setAttribute() {}, removeAttribute() {}},
    querySelector: (selector) => (selector === "#mc-llm-chat-status" ? status : null),
    createElement: () => ({className: "", textContent: ""}),
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = () => {};
globalThis.setTimeout = (fn) => { fn(); return 0; };
globalThis.MutationObserver = function () { this.observe = () => {}; };
globalThis.gradioApp = () => globalThis.document;

let tick = () => {};
globalThis.setInterval = (fn) => { tick = fn; return 0; };

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());

function readout() {
    // null is the answer for a status line with no busy notice in it at all,
    // which is what "the run has finished" looks like from here.
    if (!status.current) return null;
    const found = status.current.querySelector(".mc-llm-busy-elapsed");
    return found ? found.textContent : null;
}

const written = [];
STEPS.forEach((step) => {
    now.value = step.at;
    if (step.repaint) status.current = notice();
    if (step.idle) status.current = null;
    if (step.busy) status.current = notice();
    if (step.measured) status.current = notice(true);
    tick();
    written.push(readout());
});
console.log(JSON.stringify(written));
"""


def clock(steps: list[dict]) -> list:
    """What the readout said at each step, driving the script's own timer."""
    harness = (CLOCK.replace("SOURCE", SCRIPT.read_text())
               .replace("STEPS", json.dumps(steps)))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestTheElapsedReadout:
    def test_a_reply_that_arrives_at_once_is_never_counted_at_all(self):
        """Every request is "starting" for a moment. A readout that flickers
        0s and vanishes is noise where the point was reassurance."""
        assert clock([{"at": 0}, {"at": 1200}]) == ["", ""]

    def test_it_counts_from_the_first_busy_line(self):
        assert clock([{"at": 0}, {"at": 5000}]) == ["", "5s"]

    def test_a_repainted_status_does_not_restart_the_clock(self):
        """The whole bug this is shaped around: "Starting…", "Replying…" and
        every progress line are separate elements, and the run is one run."""
        written = clock([{"at": 0}, {"at": 40000, "repaint": True}])

        assert written[-1] == "40s"

    def test_minutes_are_read_as_minutes(self):
        assert clock([{"at": 0}, {"at": 94500}])[-1] == "1m 34s"

    def test_a_finished_run_stops_the_clock_and_the_next_one_starts_over(self):
        written = clock([
            {"at": 0},
            {"at": 30000},
            {"at": 31000, "idle": True},
            {"at": 90000, "busy": True},
            {"at": 95000},
        ])

        assert written == ["", "30s", None, "", "5s"]

    def test_a_line_that_says_how_long_is_left_is_not_counted_and_the_clock_runs_on(self):
        """A reading's line (mc_llm_reading) says how long is left and its bar
        fills: no count beside it, as the panel keeps none. The run is still one
        run: the line after it counts from the first."""
        written = clock([{"at": 0}, {"at": 30000, "measured": True},
                         {"at": 45000, "repaint": True}])

        assert written == ["", "", "45s"]


# --------------------------------------------------------------------------- #
# Keeping an opened section in view
# --------------------------------------------------------------------------- #
#
# Conversation's pop-up is a fixed-height scrolling sheet. Open a section near
# the bottom of it — Generation, You — and what you opened is below the fold,
# which is a thing browsers do not fix for you, because the click landed on the
# heading and the heading was already visible. The rule is arithmetic, so it is
# run rather than read: the smallest move that brings the opened section into
# view, and no move at all when it is already there. On the Conversation
# pop-up, whose children are screens since 2026-12-05, the section is the block
# in its screen -- the screen itself would be brought in at its top. + New and
# Edit, which brought the character editor into view while it was part of the
# one long sheet, step into a screen of their own now, which starts at its top
# (``tests/test_llm_studio_screens_js.py``).
#
# And nothing else moves it (2026-11-09: "interacting with the options in the
# conversation menu often makes the menu scroll without me taking action"):
# the first build moved the sheet after *every* press in it, read as the
# opening of the section pressed in, so with Generation open -- taller than
# the sheet -- every slider and box in it sent the sheet back to Generation's
# heading. Only a section's own heading (Gradio 4.40's `button.label-wrap`,
# `open` once it has opened) and + New and Edit move it now.

SHEET = """
function section(top, height, parent) {
    const node = {offsetTop: top, offsetHeight: height, parentElement: null};
    node.parentElement = parent || sheet;
    return node;
}

const sheet = {
    id: "mc-llm-chat-conversation",
    dataset: {},
    offsetTop: 0,
    clientHeight: VIEW,
    scrollTop: SCROLLED,
    handler: null,
    addEventListener(kind, fn) { if (kind === "click") sheet.handler = fn; },
    querySelector: () => null,
    querySelectorAll: () => [],
};

globalThis.document = {
    documentElement: {scrollTop: 0, getAttribute: () => null,
                      setAttribute() {}, removeAttribute() {}},
    querySelector: (selector) => (selector === "#mc-llm-chat-conversation" ? sheet : null),
    createElement: () => ({className: "", textContent: ""}),
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = () => {};
globalThis.setTimeout = (fn) => { fn(); return 0; };
globalThis.setInterval = () => 0;
globalThis.MutationObserver = function () { this.observe = () => {}; };
globalThis.gradioApp = () => globalThis.document;

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());

// What was pressed, inside a section of the sheet: the section's own heading
// (Gradio 4.40's `button.label-wrap`, `open` once the section has opened, or
// not when the press closed it), or a control in it -- a slider, a box, a
// switch. NESTED puts the heading in a section inside the section, and
// SCREENED puts the section on one of the Conversation pop-up's screens, a
// screen as tall as three sheets.
const screen = SCREENED ? {offsetTop: 0, offsetHeight: 3 * VIEW, parentElement: sheet,
                           classList: {contains: (name) => name === "mc-llm-screen"}} : null;
const opened = section(TOP, HEIGHT, screen);
const holder = NESTED ? {parentElement: opened, classList: {contains: () => false}} : opened;
const heading = {parentElement: holder,
                 classList: {contains: (name) => name === "label-wrap" || (name === "open" && OPENS)}};
// A press lands on the heading's words, the <span> inside Gradio's button.
const target = PRESSED_KIND === "heading" ? heading
    : (PRESSED_KIND === "heading-words"
        ? {parentElement: heading, classList: {contains: () => false}}
        : {parentElement: holder, classList: {contains: () => false}});
sheet.handler({target});
console.log(JSON.stringify({scrollTop: sheet.scrollTop, wired: sheet.dataset.mcLlmInView}));
"""


def opened(top: int, height: int, view: int = 400, scrolled: int = 0,
           kind: str = "heading", opens: bool = True, nested: bool = False,
           screened: bool = False) -> dict:
    """Where the sheet ended up after a section at ``top`` was opened by its
    heading. ``kind="control"`` presses something inside the section instead,
    ``opens=False`` is a heading whose press closed it, and ``screened`` puts
    the section on a screen of the Conversation pop-up."""
    harness = (SHEET.replace("SOURCE", SCRIPT.read_text())
               .replace("PRESSED_KIND", json.dumps(kind))
               .replace("OPENS", json.dumps(opens))
               .replace("NESTED", json.dumps(nested))
               .replace("SCREENED", json.dumps(screened))
               .replace("TOP", json.dumps(top))
               .replace("HEIGHT", json.dumps(height))
               .replace("VIEW", json.dumps(view))
               .replace("SCROLLED", json.dumps(scrolled)))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestKeepingAnOpenedSectionInView:
    def test_a_section_already_in_view_is_left_alone(self):
        """Nothing is worse than a panel that jumps when you touch it."""
        assert opened(top=0, height=200, view=400, scrolled=0)["scrollTop"] == 0

    def test_a_section_that_opened_below_the_fold_is_brought_up(self):
        """It is 320 tall starting at 300, so its end is at 620 and the sheet
        shows 400: the smallest move that shows the end of it is 220."""
        assert opened(top=300, height=320, view=400, scrolled=0)["scrollTop"] == 220

    def test_a_section_taller_than_the_sheet_shows_its_beginning(self):
        """Which is where the control you just pressed is."""
        assert opened(top=300, height=900, view=400, scrolled=0)["scrollTop"] == 300

    def test_a_section_scrolled_off_the_top_is_brought_back_down(self):
        assert opened(top=0, height=200, view=400, scrolled=350)["scrollTop"] == 0

    def test_the_sheet_is_wired_once(self):
        assert opened(top=0, height=100)["wired"] == "1"

    def test_a_section_on_a_screen_is_brought_up_not_the_screen(self):
        """The Conversation pop-up's children are screens since 2026-12-05:
        the character's Voice opened at the foot of its screen is what has to
        be shown, where the screen -- three sheets tall -- would be brought in
        at its top. (+ New and Edit step into the editor's screen at its top:
        ``tests/test_llm_studio_screens_js.py``.)"""
        assert opened(top=300, height=320, view=400, scrolled=0, screened=True)["scrollTop"] == 220
        assert opened(top=900, height=200, view=400, scrolled=850,
                      screened=True)["scrollTop"] == 850

    def test_a_heading_in_a_section_inside_a_section_brings_the_outer_one(self):
        """What opened is the whole of the outer section, so that is what is
        shown, on the sheet or on a screen."""
        assert opened(top=300, height=320, view=400, scrolled=0, nested=True)["scrollTop"] == 220
        assert opened(top=300, height=320, view=400, scrolled=0, nested=True,
                      screened=True)["scrollTop"] == 220

    def test_a_press_on_the_heading_s_words_is_the_heading_s(self):
        """Gradio 4.40 draws the label as a <span> in the button, which is
        where a press on it lands."""
        assert opened(top=300, height=320, view=400, scrolled=0,
                      kind="heading-words")["scrollTop"] == 220


class TestAPressOnAnOptionLeavesTheSheetWhereItIs:
    """The user's report, 2026-11-09. Each of these moved the sheet in the first
    build; on a real Gradio 4.40 page (``tests/live/llm_studio_conversation_live.py``)
    the DRY box and the last slider sent it from 1189 and 1639 back to 353."""

    def test_a_control_deep_in_a_section_taller_than_the_sheet(self):
        """Generation open, the reader at its DRY controls, one of them pressed."""
        assert opened(top=353, height=1700, view=866, scrolled=1189,
                      kind="control")["scrollTop"] == 1189

    def test_a_control_in_a_section_that_runs_below_the_fold(self):
        assert opened(top=300, height=320, view=400, scrolled=0,
                      kind="control")["scrollTop"] == 0

    def test_a_control_in_a_section_scrolled_part_way_off_the_top(self):
        assert opened(top=0, height=200, view=400, scrolled=150,
                      kind="control")["scrollTop"] == 150

    def test_a_heading_that_closed_its_section(self):
        assert opened(top=300, height=320, view=400, scrolled=0,
                      opens=False)["scrollTop"] == 0


# --------------------------------------------------------------------------- #
# The row of actions in every bubble
# --------------------------------------------------------------------------- #
#
# The one feature in this file that reaches into the host's own DOM, because a
# Gradio 4.40 Chatbot draws its own bubbles and there is nowhere in one to put a
# component. What it must do is worth running rather than reading: draw one row
# per message and no more than one, show it on a tap and put it away on the
# next, say *which* message a button is on at the moment of the press, and put
# the rows away entirely rather than guess when the bubbles are a shape it does
# not recognise. Copy, Send to Voice Box and Play never reach Python, so they
# are driven here against a clipboard and a Voice Box that record what they
# were asked.
#
# The ordinal is the part with a real bug behind it. Captured when the row is
# drawn, it names the wrong message the moment anything above it is deleted --
# and for a delete button, naming the wrong message means deleting a message
# the reader did not point at. So it is read from the live transcript when the
# button is pressed, and that is asserted by moving the bubbles underneath it.

ROW = """
// A small DOM with the parts the row reads and writes: classes, attributes,
// datasets, a tree, selectors of the shapes the script uses, cloneNode for the
// copy, closest for the tap, and events that bubble.
function matches(node, selector) {
    return selector.split(",").some((part) => {
        const piece = part.trim();
        if (!piece) return false;
        let rest = piece;
        if (rest.startsWith(":scope")) rest = rest.slice(6).trim();
        const tag = (rest.match(/^[a-z]+/i) || [""])[0];
        if (tag && node.tagName.toLowerCase() !== tag.toLowerCase()) return false;
        rest = rest.slice(tag.length);
        const classes = rest.match(/\\.[\\w-]+/g) || [];
        if (!classes.every((c) => node.classList.contains(c.slice(1)))) return false;
        const attrs = rest.match(/\\[[^\\]]+\\]/g) || [];
        return attrs.every((a) => {
            const [, name, value] = a.match(/^\\[([\\w-]+)(?:="([^"]*)")?\\]$/) || [];
            if (!name) return false;
            const held = node.getAttribute(name);
            return value === undefined ? held !== null : held === value;
        });
    });
}

class El {
    constructor(tag) {
        this.tagName = tag.toUpperCase();
        this.attributes = {};
        this.dataset = {};
        this.children = [];
        this.parentNode = null;
        this.handlers = {};
        this.style = {};
        this.hidden = false;
        this.disabled = false;
        this.paused = true;
        this._text = "";
        this.classList = {
            contains: (c) => this.classes().includes(c),
            add: (c) => { if (!this.classes().includes(c)) this.className = this.classes().concat(c).join(" "); },
            remove: (c) => { this.className = this.classes().filter((x) => x !== c).join(" "); },
            toggle: (c, on) => { if (on) this.classList.add(c); else this.classList.remove(c); },
        };
        this.className = "";
    }
    classes() { return this.className.split(/\\s+/).filter(Boolean); }
    get textContent() {
        return this.children.length ? this.children.map((c) => c.textContent).join("") : this._text;
    }
    set textContent(value) { this._text = String(value); this.children = []; }
    get innerText() { return this.textContent; }
    set innerHTML(value) { this._text = ""; this.children = []; this.html = value; }
    get innerHTML() { return this.html || this.textContent; }
    getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; }
    setAttribute(name, value) { this.attributes[name] = String(value); }
    removeAttribute(name) { delete this.attributes[name]; }
    hasAttribute(name) { return name in this.attributes; }
    appendChild(child) {
        if (child.parentNode) child.parentNode.removeChild(child);
        child.parentNode = this;
        this.children.push(child);
        return child;
    }
    removeChild(child) {
        this.children = this.children.filter((c) => c !== child);
        child.parentNode = null;
        return child;
    }
    contains(node) {
        for (let at = node; at; at = at.parentNode) if (at === this) return true;
        return false;
    }
    closest(selector) {
        for (let at = this; at; at = at.parentNode) if (at.tagName && matches(at, selector)) return at;
        return null;
    }
    all() { return this.children.flatMap((c) => [c].concat(c.all())); }
    querySelectorAll(selector) { return this.all().filter((n) => matches(n, selector)); }
    querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
    cloneNode(deep) {
        const copy = new El(this.tagName);
        copy.className = this.className;
        copy.attributes = Object.assign({}, this.attributes);
        copy.dataset = Object.assign({}, this.dataset);
        copy._text = this._text;
        if (deep) this.children.forEach((c) => copy.appendChild(c.cloneNode(true)));
        return copy;
    }
    addEventListener(kind, fn) { (this.handlers[kind] = this.handlers[kind] || []).push(fn); }
    dispatchEvent(event) {
        event.target = event.target || this;
        if (!event.stopPropagation) event.stopPropagation = () => { event.stopped = true; };
        if (!event.preventDefault) event.preventDefault = () => { event.defaulted = true; };
        for (let at = this; at && !event.stopped; at = at.parentNode) {
            (at.handlers[event.type] || []).forEach((fn) => fn.call(at, event));
            if (!event.bubbles) break;
        }
        return true;
    }
    click() {
        this.clicks = (this.clicks || 0) + 1;
        this.dispatchEvent({type: "click", bubbles: true, preventDefault() {}, stopPropagation() {}});
    }
    focus() {}
    select() {}
    play() { this.paused = false; this.played = (this.played || 0) + 1; this.dispatchEvent({type: "play"}); return Promise.resolve(); }
    pause() { this.paused = true; this.dispatchEvent({type: "pause"}); }
    getBoundingClientRect() { return {top: 0, bottom: 0, height: 0, left: 0, right: 0}; }
}

const byId = {};
function element(tag, id) {
    const node = new El(tag);
    if (id) { node.setAttribute("id", id); byId[id] = node; }
    return node;
}

// The transcript, each message with the marker Python puts first in it. Two
// shapes: "flat" is one div with the testid, the simplest thing a theme could
// draw; "gradio" is what Gradio 4.40's Chatbot really draws (its
// ChatBot.svelte): `div.message-row.bot-row > div.flex-wrap.bot >
// div.message.bot > button[data-testid="bot"]`, the words inside the button,
// which selects the message on click and on Enter. `bubbles[i]` is the bubble
// the script should treat as the message: the div in both shapes.
const SHAPE = __SHAPE__;
const holder = element("div", "mc-llm-chat-transcript");
holder.scrollHeight = 0; holder.clientHeight = 0; holder.scrollTop = 0;
const bubbles = [];
const hostButtons = [];
const selects = [];
function bubble(role, text, meta) {
    const kind = role === "user" ? "user" : "bot";
    const marker = new El("span");
    marker.className = "mc-llm-meta";
    marker.setAttribute("data-mc-role", role);
    marker.setAttribute("data-mc-versions", String((meta && meta.versions) || 1));
    marker.setAttribute("data-mc-active", String((meta && meta.active) || 0));
    marker.setAttribute("data-mc-key", (meta && meta.key) || ("thread-1:" + text.replace(/\\W/g, "")));
    marker.setAttribute("hidden", "");
    const words = new El("p");
    words.textContent = text;
    if (SHAPE === "gradio") {
        const row = new El("div");
        row.className = "message-row bubble " + kind + "-row";
        const flex = new El("div");
        flex.className = "flex-wrap " + kind;
        const node = new El("div");
        node.className = "message " + kind;
        const button = new El("button");
        button.setAttribute("data-testid", kind);
        button.addEventListener("click", () => selects.push(kind));   // Gradio's handle_select
        button.appendChild(marker);
        button.appendChild(words);
        node.appendChild(button);
        flex.appendChild(node);
        row.appendChild(flex);
        holder.appendChild(row);
        bubbles.push(node);
        hostButtons.push(button);
        return node;
    }
    // "button": a theme that kept Gradio's button and dropped its wrapper, so
    // the bubble is the button itself and the row has to live inside it.
    const node = new El(SHAPE === "button" ? "button" : "div");
    node.setAttribute("data-testid", kind);
    node.className = "message " + kind;
    node.appendChild(marker);
    node.appendChild(words);
    holder.appendChild(node);
    bubbles.push(node);
    if (SHAPE === "button") hostButtons.push(node);
    return node;
}
__BUBBLES__

// The hidden box and buttons Python builds.
const box = element("div", "mc-llm-chat-action-at");
const field = new El("textarea");
field.value = "";
field.events = [];
field.dispatchEvent = (event) => { field.events.push(event.type); return true; };
box.appendChild(field);
const presses = [];
["regenerate", "edit", "continue", "resend", "branch", "delete", "delete-from", "back",
 "forward", "drop"].forEach((name) => {
    const button = element("button", "mc-llm-chat-" + name + "-now");
    button.click = () => presses.push([name, field.value]);
});

const clipboard = [];
Object.defineProperty(globalThis, "navigator", {
    value: {clipboard: {writeText(text) { clipboard.push(text); return Promise.resolve(); }}},
    configurable: true,
});

// The Voice Box's bridge, as the scenario sets it.
const voiceBox = {
    asked: [], urls: [], jobs: {}, outputs: [],
    canRender(text) { return voiceBox.refusal || ""; },
    renderText(text, options) {
        voiceBox.asked.push({text, options});
        if (voiceBox.refuseSend) return Promise.reject(new Error(voiceBox.refuseSend));
        const id = "j" + voiceBox.asked.length;
        voiceBox.jobs[id] = {id, phase: "queued", live: true, output_id: ""};
        return Promise.resolve(voiceBox.jobs[id]);
    },
    jobById(id) { return voiceBox.jobs[id] || null; },
    outputsFor(prefix) {
        voiceBox.prefixes = (voiceBox.prefixes || []).concat(prefix);
        return Promise.resolve(voiceBox.outputs.filter((o) => o.render.origin.key.startsWith(prefix)));
    },
    outputAudioUrl(id) { voiceBox.urls.push(id); return Promise.resolve("blob:test-" + id); },
};
globalThis.mcVoiceBox = __VOICE_BOX__ ? voiceBox : undefined;

const focusEvents = [];
const documentListeners = {};
globalThis.Event = function (kind, init) { this.type = kind; this.bubbles = !!(init && init.bubbles); };
globalThis.CustomEvent = function (kind, init) { this.type = kind; this.detail = init && init.detail; };
const html = {scrollTop: 0, getAttribute: () => null, setAttribute() {}, removeAttribute() {}};
globalThis.document = {
    documentElement: html,
    body: new El("body"),
    querySelector: (selector) => byId[selector.replace("#", "")] || null,
    createElement: (tag) => new El(tag),
    addEventListener(kind, fn) { (documentListeners[kind] = documentListeners[kind] || []).push(fn); },
    dispatchEvent(event) {
        if (event.type === "mc:audio-focus") focusEvents.push(event.detail);
        (documentListeners[event.type] || []).forEach((fn) => fn(event));
        return true;
    },
    execCommand: () => false,
    readyState: "complete",
};
globalThis.window = globalThis;
const windowListeners = {};
globalThis.addEventListener = (kind, fn) => { (windowListeners[kind] = windowListeners[kind] || []).push(fn); };
globalThis.getSelection = () => ({isCollapsed: true});
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
// A timer with no delay runs at once (the nomination's next tick); one with
// a delay waits for the scenario to fire it, so a note can be read before it
// goes away.
const timeouts = [];
globalThis.setTimeout = (fn, ms) => {
    if (!ms) { fn(); return 0; }
    timeouts.push({fn, ms});
    return timeouts.length;
};
globalThis.clearTimeout = (id) => { if (timeouts[id - 1]) timeouts[id - 1].cleared = true; };
const intervals = [];
globalThis.setInterval = (fn, ms) => { intervals.push({fn, ms}); return intervals.length; };
globalThis.clearInterval = (id) => { if (intervals[id - 1]) intervals[id - 1].cleared = true; };
globalThis.MutationObserver = function () { this.observe = () => {}; };
globalThis.gradioApp = () => globalThis.document;

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

// What the page holds before the script first runs.
__SETUP__

loaded.forEach((fn) => fn());

// The scenario's hands.
function rowOf(node) { return node.children.filter((c) => c.classList.contains("mc-llm-message-actions"))[0] || null; }
function buttons(node) { return rowOf(node) ? rowOf(node).querySelectorAll("button") : []; }
function actionsOf(node) { return buttons(node).map((b) => b.getAttribute("data-action")); }
function buttonOf(node, action) { return buttons(node).filter((b) => b.getAttribute("data-action") === action)[0]; }
function tap(node) {
    const words = node.querySelector("p") || node;
    words.dispatchEvent({type: "click", bubbles: true, target: words, preventDefault() {}, stopPropagation() {}});
}
function pressDown(node) {
    (windowListeners.pointerdown || []).forEach((fn) => fn({target: node}));
}
function pressAction(node, action) {
    const button = buttonOf(node, action);
    button.dispatchEvent({type: "click", bubbles: true, target: button});
}
function clickOn(target) {
    target.dispatchEvent({type: "click", bubbles: true, target});
}
function noteOf(node) { const n = rowOf(node).querySelector(".mc-llm-message-actions-note"); return n && !n.hidden ? n.textContent : ""; }
async function settle() { await new Promise((r) => process.nextTick(r)); await new Promise((r) => process.nextTick(r)); }
function look() { intervals.filter((i) => !i.cleared).forEach((i) => i.fn()); }
function fire() { timeouts.splice(0).filter((t) => !t.cleared).forEach((t) => t.fn()); }
function rewire() { loaded.forEach((fn) => fn()); }
function state(node) {
    return {open: rowOf(node) ? !rowOf(node).hidden : null, revealed: node.classList.contains("mc-llm-revealed"),
            expanded: node.getAttribute("aria-expanded"), vibe: node.getAttribute("data-mc-vibe"),
            play: buttonOf(node, "play") ? {disabled: buttonOf(node, "play").disabled, glyph: buttonOf(node, "play").textContent} : null,
            send: buttonOf(node, "vibe") ? {disabled: buttonOf(node, "vibe").disabled, title: buttonOf(node, "vibe").title} : null};
}

const out = {};
await (async function () {
__REHEARSAL__
})();

console.log(JSON.stringify(Object.assign({
    rows: bubbles.map((b) => node_actions(b)),
    presses,
    events: field.events,
    clipboard,
    asked: voiceBox.asked,
    urls: voiceBox.urls,
    prefixes: voiceBox.prefixes || [],
    focus: focusEvents,
    selects,
}, out)));
function node_actions(b) { return actionsOf(b); }
"""


def row(bubbles=(("assistant", "reply 0"),), rehearsal: str = "", voice_box: bool = True,
        setup: str = "", shape: str = "flat"):
    """Run the script against a transcript of ``bubbles``: ``(role, text[, meta])``.
    ``setup`` runs before the script first wires the page; ``rehearsal`` after.
    ``shape`` is "flat" (a div with the testid), "gradio" (Gradio 4.40's own
    markup, the words inside a button) or "button" (the testid on a bare button)."""
    made = []
    for one in bubbles:
        role, text = one[0], one[1]
        meta = json.dumps(one[2] if len(one) > 2 else {})
        made.append(f"bubble({json.dumps(role)}, {json.dumps(text)}, {meta});")
    harness = (ROW.replace("SOURCE", SCRIPT.read_text())
               .replace("__BUBBLES__", "\n".join(made))
               .replace("__REHEARSAL__", rehearsal)
               .replace("__SETUP__", setup)
               .replace("__SHAPE__", json.dumps(shape))
               .replace("__VOICE_BOX__", "true" if voice_box else "false"))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


REPLY_ROW = ["edit", "regenerate", "continue", "branch", "copy", "vibe", "play", "delete",
             "delete_from"]
PROMPT_ROW = ["edit", "resend", "branch", "copy", "vibe", "play", "delete", "delete_from"]


class TestTheActionRow:
    def test_every_message_gets_one_row_in_the_order_that_reads(self):
        """Edit and the ways of asking again, then Branch; Copy and the two
        Voice Box buttons; the two that lose something last. A prompt of yours
        has Send again where a reply has Regenerate and Continue."""
        found = row([("assistant", "reply 0"), ("user", "ask 1"), ("assistant", "reply 1")])

        assert found["rows"] == [REPLY_ROW, PROMPT_ROW, REPLY_ROW]

    def test_wiring_twice_does_not_draw_it_twice(self):
        """This runs after every update the host makes, and a transcript that
        grew a second row on every streamed chunk would be unreadable within a
        sentence."""
        found = row([("assistant", "reply 0"), ("user", "ask 1")], "rewire(); rewire();"
                    "out.rows_each = bubbles.map((b) => b.children.filter((c) => c.classList.contains('mc-llm-message-actions')).length);")

        assert found["rows_each"] == [1, 1]

    def test_the_row_is_hidden_until_the_message_is_tapped_and_the_next_tap_puts_it_away(self):
        found = row([("assistant", "reply 0"), ("user", "ask 1")], """
            out.before = state(bubbles[0]);
            tap(bubbles[0]);
            out.opened = state(bubbles[0]);
            tap(bubbles[0]);
            out.closed = state(bubbles[0]);
        """)

        assert found["before"]["open"] is False and found["before"]["expanded"] == "false"
        assert found["opened"]["open"] is True and found["opened"]["revealed"] is True
        assert found["opened"]["expanded"] == "true"
        assert found["closed"]["open"] is False and found["closed"]["revealed"] is False

    def test_tapping_another_message_moves_the_row_and_a_press_elsewhere_puts_it_away(self):
        found = row([("assistant", "reply 0"), ("user", "ask 1")], """
            tap(bubbles[0]);
            tap(bubbles[1]);
            out.moved = [state(bubbles[0]).open, state(bubbles[1]).open];
            pressDown(bubbles[1].querySelector("p"));
            out.inside = state(bubbles[1]).open;
            pressDown(holder);
            out.outside = state(bubbles[1]).open;
        """)

        assert found["moved"] == [False, True]
        assert found["inside"] is True, "a press on the open message itself is the tap's to handle"
        assert found["outside"] is False

    def test_the_row_survives_a_redraw_while_it_is_open(self):
        """A reply arriving token by token redraws the transcript once a
        frame; a row that closed whenever a word arrived could not be used,
        and a row *rebuilt* on every word would lose what it was saying."""
        found = row([("assistant", "reply 0")], """
            tap(bubbles[0]);
            pressAction(bubbles[0], "vibe");
            const bar = rowOf(bubbles[0]);
            rewire();
            out.after = state(bubbles[0]);
            out.note = noteOf(bubbles[0]);
            out.same = rowOf(bubbles[0]) === bar;
        """)

        assert found["after"]["open"] is True
        assert found["note"] == "Sent to the Voice Box…" and found["same"] is True

    def test_a_row_is_drawn_again_when_the_marker_under_it_changes(self):
        """A version paged, a reply still arriving: the row reads the marker
        when it is built, so a changed marker is a rebuilt row -- once."""
        found = row([("assistant", "reply 0")], """
            const marker = bubbles[0].querySelector(".mc-llm-meta");
            marker.setAttribute("data-mc-versions", "3");
            marker.setAttribute("data-mc-active", "1");
            rewire();
            out.pager = rowOf(bubbles[0]).querySelector(".mc-llm-message-actions-pager").textContent;
            out.rows = bubbles[0].children.filter((c) => c.classList.contains("mc-llm-message-actions")).length;
        """)

        assert found["pager"] == "2/3" and found["rows"] == 1

    def test_escape_puts_it_away_from_anywhere(self):
        found = row([("assistant", "reply 0")], """
            tap(bubbles[0]);
            (windowListeners.keydown || []).forEach((fn) => fn({key: "Escape", target: holder}));
            out.after = state(bubbles[0]).open;
        """)

        assert found["after"] is False

    def test_the_keyboard_opens_it_too(self):
        found = row([("assistant", "reply 0")], """
            out.tabindex = bubbles[0].getAttribute("tabindex");
            bubbles[0].dispatchEvent({type: "keydown", key: "Enter", bubbles: true, target: bubbles[0], preventDefault() {}});
            out.opened = state(bubbles[0]).open;
            bubbles[0].dispatchEvent({type: "keydown", key: " ", bubbles: true, target: bubbles[0], preventDefault() {}});
            out.closed = state(bubbles[0]).open;
        """)

        assert found["tabindex"] == "0"
        assert found["opened"] is True and found["closed"] is False

    def test_a_press_names_the_message_and_presses_the_actions_button(self):
        """Written *and* announced: Gradio learns a value from the event, and a
        box written to without one is a box the server still reads as empty."""
        found = row([("assistant", "reply 0"), ("user", "ask 1"), ("assistant", "reply 1")], """
            pressAction(bubbles[2], "regenerate");
            pressAction(bubbles[1], "resend");
            pressAction(bubbles[2], "delete_from");
            pressAction(bubbles[0], "edit");
        """)

        assert found["presses"] == [["regenerate", "assistant:1"], ["resend", "user:0"],
                                    ["delete-from", "assistant:1"], ["edit", "assistant:0"]]
        assert found["events"] == ["input"] * 4

    def test_a_pressed_row_goes_away(self):
        """Pressed is chosen: the transcript that comes back is drawn afresh."""
        found = row([("assistant", "reply 0")], """
            tap(bubbles[0]);
            pressAction(bubbles[0], "branch");
            out.after = state(bubbles[0]).open;
        """)

        assert found["after"] is False

    def test_which_message_it_is_is_read_when_it_is_pressed(self):
        """The bug this is here for: an ordinal captured when the row was
        drawn names the wrong message as soon as anything above it goes, and
        for a delete button that means deleting a message nobody pointed at."""
        found = row([("assistant", "reply 0"), ("assistant", "reply 1"), ("assistant", "reply 2")], """
            holder.removeChild(bubbles[0]);
            pressAction(bubbles[2], "delete");
        """)

        assert found["presses"] == [["delete", "assistant:1"]]

    def test_the_version_pager_appears_once_there_is_more_than_one(self):
        found = row([("assistant", "reply 0", {"versions": 3, "active": 2}),
                     ("assistant", "reply 1")], """
            const cluster = rowOf(bubbles[0]).querySelector(".mc-llm-message-actions-versions");
            out.pager = cluster.querySelector(".mc-llm-message-actions-pager").textContent;
            out.cluster = cluster.querySelectorAll("button").map((b) => [b.getAttribute("data-action"), b.disabled]);
            out.plain = !!rowOf(bubbles[1]).querySelector(".mc-llm-message-actions-versions");
            pressAction(bubbles[0], "back");
            pressAction(bubbles[0], "drop");
        """)

        assert found["pager"] == "3/3"
        assert found["cluster"] == [["back", False], ["forward", True], ["drop", False]]
        assert found["plain"] is False
        assert found["presses"] == [["back", "assistant:0"], ["drop", "assistant:0"]]

    def test_every_button_has_a_name_a_screen_reader_can_say(self):
        found = row([("assistant", "reply 0", {"versions": 2})], """
            out.names = buttons(bubbles[0]).map((b) => [b.getAttribute("aria-label"), b.title]);
        """)

        for label, title in found["names"]:
            assert label and label == title

    def test_bubbles_it_cannot_recognise_cost_the_row_and_nothing_else(self):
        """A theme that replaces Gradio's DOM wholesale. The right behaviour is
        to draw nothing and carry on, not to guess at an element."""
        found = row([("assistant", "reply 0")], """
            bubbles[0].removeAttribute("data-testid");
            bubbles[0].className = "something-a-theme-invented";
            bubbles[0].children = bubbles[0].children.filter((c) => !c.classList.contains("mc-llm-message-actions"));
            delete bubbles[0].dataset.mcLlmActions;
            rewire();
            out.drawn = bubbles[0].children.filter((c) => c.classList.contains("mc-llm-message-actions")).length;
        """)

        assert found["drawn"] == 0


class TestGradiosOwnBubble:
    """Gradio 4.40 draws a message as `div.message > button[data-testid]`, the
    words inside the button (its ChatBot.svelte). The first build read the
    button as the bubble and refused every tap "inside a button", so on the
    real page a tap did nothing at all, while the flat stand-in passed. These
    run the script against that shape."""

    def test_the_row_sits_beside_the_hosts_button_inside_the_bubble(self):
        found = row([("assistant", "reply 0"), ("user", "ask 1")], """
            out.in_button = hostButtons.map((b) => b.querySelectorAll(".mc-llm-message-actions").length);
            out.in_bubble = bubbles.map((b) => b.children.filter((c) => c.classList.contains("mc-llm-message-actions")).length);
            out.tabindex = bubbles.map((b) => b.getAttribute("tabindex"));
            out.role = bubbles.map((b) => b.getAttribute("data-mc-role"));
        """, shape="gradio")

        assert found["rows"] == [REPLY_ROW, PROMPT_ROW]
        assert found["in_button"] == [0, 0], "a button inside a button presses both"
        assert found["in_bubble"] == [1, 1]
        assert found["tabindex"] == [None, None], "the host's button is the tab stop"
        assert found["role"] == ["assistant", "user"]

    def test_a_tap_on_the_words_inside_the_hosts_button_opens_the_row(self):
        found = row([("assistant", "reply 0"), ("user", "ask 1")], """
            tap(bubbles[0]);
            out.opened = state(bubbles[0]).open;
            clickOn(hostButtons[0]);
            out.closed = state(bubbles[0]).open;
            clickOn(hostButtons[1]);
            out.other = [state(bubbles[0]).open, state(bubbles[1]).open];
        """, shape="gradio")

        assert found["opened"] is True
        assert found["closed"] is False, "the button itself is the message too"
        assert found["other"] == [False, True]
        assert found["selects"] == ["bot", "bot", "user"], "Gradio's own select still fires; nothing is bound to it"

    def test_a_link_in_the_words_is_the_links(self):
        found = row([("assistant", "reply 0")], """
            const link = new El("a");
            link.setAttribute("href", "https://example.test/");
            bubbles[0].querySelector("p").appendChild(link);
            clickOn(link);
            out.open = state(bubbles[0]).open;
        """, shape="gradio")

        assert found["open"] is False

    def test_pressing_a_row_button_does_not_press_the_host_or_toggle(self):
        found = row([("assistant", "Hello there.")], """
            tap(bubbles[0]);
            const before = selects.length;
            pressAction(bubbles[0], "copy");
            await settle();
            out.selected_more = selects.length - before;
            out.open = state(bubbles[0]).open;
        """, shape="gradio")

        assert found["clipboard"] == ["Hello there."]
        assert found["selected_more"] == 0
        assert found["open"] is True, "a local action leaves the row where it is"

    def test_enter_on_the_hosts_button_is_left_to_the_click_it_becomes(self):
        found = row([("assistant", "reply 0")], """
            hostButtons[0].dispatchEvent({type: "keydown", key: "Enter", bubbles: true, target: hostButtons[0]});
            out.after_key = state(bubbles[0]).open;
            clickOn(hostButtons[0]);   // what the browser fires for that Enter
            out.after_click = state(bubbles[0]).open;
        """, shape="gradio")

        assert found["after_key"] is False, "toggling on the key and again on its click would open and close"
        assert found["after_click"] is True

    def test_a_bubble_that_is_itself_a_button_still_opens_once_per_press(self):
        """A theme that kept the button and dropped its wrapper: the row lives
        inside the button, a tap on it opens, Enter is left to the click the
        browser makes of it, and the button needs no tabindex of ours."""
        found = row([("assistant", "reply 0")], """
            out.inside = bubbles[0].children.filter((c) => c.classList.contains("mc-llm-message-actions")).length;
            out.tabindex = bubbles[0].getAttribute("tabindex");
            tap(bubbles[0]);
            out.opened = state(bubbles[0]).open;
            bubbles[0].dispatchEvent({type: "keydown", key: "Enter", bubbles: true, target: bubbles[0]});
            out.after_key = state(bubbles[0]).open;
            clickOn(bubbles[0]);
            out.after_click = state(bubbles[0]).open;
        """, shape="button")

        assert found["inside"] == 1 and found["tabindex"] is None
        assert found["opened"] is True
        assert found["after_key"] is True, "the key alone changes nothing; its click does"
        assert found["after_click"] is False

    def test_which_message_it_is_counts_bubbles_and_moves_with_them(self):
        found = row([("assistant", "reply 0"), ("assistant", "reply 1"), ("assistant", "reply 2")], """
            holder.removeChild(bubbles[0].parentNode.parentNode);   // the whole message-row
            pressAction(bubbles[2], "delete");
        """, shape="gradio")

        assert found["presses"] == [["delete", "assistant:1"]]

    def test_a_pressed_action_names_the_message_from_inside_its_row(self):
        found = row([("assistant", "reply 0"), ("user", "ask 1"), ("assistant", "reply 1")], """
            pressAction(bubbles[2], "regenerate");
            pressAction(bubbles[1], "resend");
        """, shape="gradio")

        assert found["presses"] == [["regenerate", "assistant:1"], ["resend", "user:0"]]


class TestCopyAndTheVoiceBox:
    def test_copy_puts_the_words_on_the_clipboard_without_the_row_or_the_marker(self):
        found = row([("assistant", "Hello there, friend.")], """
            pressAction(bubbles[0], "copy");
            await settle();
            out.glyph = buttonOf(bubbles[0], "copy").textContent;
            fire();
            out.later = buttonOf(bubbles[0], "copy").textContent;
        """)

        assert found["clipboard"] == ["Hello there, friend."]
        assert found["glyph"] == "✓", "the button says it did it"
        assert found["later"] == "⧉", "and goes back to being Copy"

    def test_copy_gives_a_typeset_formula_back_as_its_tex(self):
        """KaTeX draws a formula twice -- a hidden MathML copy beside the
        drawing -- so the words of a typeset message read "→\\rightarrow→".
        Copy, and the Voice Box with it, get the TeX between dollars, as
        KaTeX's own copy-tex gives it, and the bubble on screen is untouched."""
        found = row([("assistant", "placeholder")], setup=r"""
            function math(tex, drawn) {
                const katex = new El("span"); katex.className = "katex";
                const mathml = new El("span"); mathml.className = "katex-mathml";
                const shown = new El("mo"); shown.textContent = drawn;
                const note = new El("annotation");
                note.setAttribute("encoding", "application/x-tex");
                note.textContent = tex;
                mathml.appendChild(shown); mathml.appendChild(note);
                const drawing = new El("span"); drawing.className = "katex-html";
                drawing.textContent = drawn;
                katex.appendChild(mathml); katex.appendChild(drawing);
                return katex;
            }
            const part = (text) => { const node = new El("span"); node.textContent = text; return node; };
            const words = bubbles[0].querySelector("p");
            words.textContent = "";
            words.appendChild(part("Then "));
            words.appendChild(math("\\rightarrow", "→"));
            words.appendChild(part(" and "));
            const display = new El("span"); display.className = "katex-display";
            display.appendChild(math("E=mc^2", "E=mc2"));
            words.appendChild(display);
            words.appendChild(part(" go"));
        """, rehearsal="""
            pressAction(bubbles[0], "copy");
            await settle();
            out.onScreen = bubbles[0].querySelectorAll(".katex").length;
        """)

        assert found["clipboard"] == ["Then $\\rightarrow$ and $$E=mc^2$$ go"]
        assert found["onScreen"] == 2

    def test_copy_leaves_a_replys_thinking_out(self):
        """Qwen4's Thinking mode (mc_llm_thinking): a reply's thinking is folded
        above its answer in the bubble (mc_llm_chat_panel's `_folded_thinking`);
        what is copied -- and sent to the Voice Box, through the same words --
        is the answer, and the fold on screen is untouched."""
        found = row([("assistant", "placeholder")], setup=r"""
            const words = bubbles[0].querySelector("p");
            const around = words.parentNode;
            around.removeChild(words);
            const fold = new El("details"); fold.className = "mc-llm-thinking";
            const head = new El("summary"); head.textContent = "Thinking";
            const said = new El("div"); said.className = "mc-llm-thinking-text";
            said.textContent = "I should greet them.";
            fold.appendChild(head); fold.appendChild(said);
            around.appendChild(fold);
            around.appendChild(words);
            words.textContent = "Hello there.";
        """, rehearsal="""
            pressAction(bubbles[0], "copy");
            await settle();
            out.onScreen = bubbles[0].querySelectorAll(".mc-llm-thinking").length;
        """)

        assert found["clipboard"] == ["Hello there."]
        assert found["onScreen"] == 1

    def test_copy_leaves_what_the_character_saw_out(self):
        """The box under a reply that watched a video (mc_media.js) is the library's,
        not the reply's words: Copy and the Voice Box take the reply alone."""
        found = row([("assistant", "placeholder")], setup=r"""
            const words = bubbles[0].querySelector("p");
            words.textContent = "It slides.";
            const saw = new El("details"); saw.className = "mc-llm-saw";
            const head = new El("summary"); head.textContent = "What Ada saw";
            const said = new El("div"); said.className = "mc-llm-saw-text";
            said.textContent = "0:00 a grey field";
            saw.appendChild(head); saw.appendChild(said);
            words.parentNode.appendChild(saw);
        """, rehearsal="""
            pressAction(bubbles[0], "copy");
            await settle();
            out.onScreen = bubbles[0].querySelectorAll(".mc-llm-saw").length;
        """)

        assert found["clipboard"] == ["It slides."]
        assert found["onScreen"] == 1

    def test_send_renders_the_words_with_the_pages_voice_box_under_the_messages_key(self):
        found = row([("assistant", "Hello there.", {"key": "thread-1:abc123"})], """
            pressAction(bubbles[0], "vibe");
            out.sent = state(bubbles[0]);
            await settle();
            out.pending = state(bubbles[0]);
        """)

        assert len(found["asked"]) == 1
        assert found["asked"][0]["text"] == "Hello there."
        assert found["asked"][0]["options"]["origin"] == {"kind": "llm", "key": "thread-1:abc123",
                                                           "label": "LLM Studio"}
        assert found["asked"][0]["options"]["name"].startswith("LLM Studio")
        assert found["sent"]["vibe"] == "rendering"
        assert found["pending"]["play"]["disabled"] is True

    def test_play_comes_alive_when_the_render_is_done_and_the_message_blinks_until_played(self):
        found = row([("assistant", "Hello there.", {"key": "thread-1:abc123"})], """
            pressAction(bubbles[0], "vibe");
            await settle();
            look();
            out.live = state(bubbles[0]);
            voiceBox.jobs.j1 = {id: "j1", phase: "done", live: false, output_id: "o9"};
            look();
            out.done = state(bubbles[0]);
            pressAction(bubbles[0], "play");
            await settle();
            out.playing = state(bubbles[0]);
            out.src = bubbles[0].querySelector("audio") ? "inside" : "shared";
        """)

        assert found["live"]["play"]["disabled"] is True and found["live"]["vibe"] == "rendering"
        assert found["done"]["play"]["disabled"] is False and found["done"]["vibe"] == "ready"
        assert found["urls"] == ["o9"]
        assert found["playing"]["vibe"] == "played"
        assert found["playing"]["play"]["glyph"] == "‖"
        assert found["focus"] == [{"owner": "llm-studio", "kind": "playback"}]

    def test_a_second_send_is_one_to_one_with_the_last_press(self):
        """The first render's completion is not this message's audio any more:
        Play waits for the second and offers only it."""
        found = row([("assistant", "Hello there.", {"key": "thread-1:abc123"})], """
            pressAction(bubbles[0], "vibe");
            await settle();
            pressAction(bubbles[0], "vibe");
            await settle();
            voiceBox.jobs.j1 = {id: "j1", phase: "done", live: false, output_id: "o1"};
            look();
            out.first = state(bubbles[0]);
            voiceBox.jobs.j2 = {id: "j2", phase: "done", live: false, output_id: "o2"};
            look();
            out.second = state(bubbles[0]);
            pressAction(bubbles[0], "play");
            await settle();
        """)

        assert len(found["asked"]) == 2
        assert found["first"]["play"]["disabled"] is True and found["first"]["vibe"] == "rendering"
        assert found["second"]["play"]["disabled"] is False
        assert found["urls"] == ["o2"]

    def test_a_render_that_fails_says_so_and_play_stays_dark(self):
        found = row([("assistant", "Hello there.")], """
            pressAction(bubbles[0], "vibe");
            await settle();
            voiceBox.jobs.j1 = {id: "j1", phase: "failed", live: false, output_id: "", warning: "The card could not be made ready."};
            look();
            out.failed = state(bubbles[0]);
            out.note = noteOf(bubbles[0]);
        """)

        assert found["failed"]["play"]["disabled"] is True and found["failed"]["vibe"] is None
        assert found["note"] == "The card could not be made ready."

    def test_what_the_voice_box_refuses_is_said_in_the_row(self):
        found = row([("assistant", "Hello there.")], """
            voiceBox.refusal = "Speaker 1 has no sample.";
            pressAction(bubbles[0], "vibe");
            out.note = noteOf(bubbles[0]);
            out.state = state(bubbles[0]);
        """)

        assert found["asked"] == []
        assert found["note"] == "Speaker 1 has no sample."
        assert found["state"]["vibe"] is None

    def test_without_a_voice_box_on_the_page_the_send_button_says_so_and_is_dark(self):
        found = row([("assistant", "Hello there.")], """
            out.state = state(bubbles[0]);
            pressAction(bubbles[0], "play");
            out.note = noteOf(bubbles[0]);
        """, voice_box=False)

        assert found["state"]["send"]["disabled"] is True
        assert "Voice Box is not on this page" in found["state"]["send"]["title"]
        assert found["note"] == "Send this message to the Voice Box first."

    def test_the_two_buttons_name_the_voice_box_and_never_an_engine(self):
        """The Voice Box renders with whichever engine it is set to, so the two
        buttons -- and everything they say on the way -- name the Voice Box."""
        found = row([("assistant", "Hello there.", {"key": "thread-1:abc123"})], """
            const names = (action) => [buttonOf(bubbles[0], action).getAttribute("aria-label"),
                                       buttonOf(bubbles[0], action).title];
            out.idle = {send: names("vibe"), play: names("play")};
            pressAction(bubbles[0], "vibe");
            out.sent = noteOf(bubbles[0]);
            await settle();
            out.pending = names("vibe");
            pressAction(bubbles[0], "play");
            out.early = noteOf(bubbles[0]);
            voiceBox.jobs.j1 = {id: "j1", phase: "done", live: false, output_id: "o1"};
            look();
            pressAction(bubbles[0], "play");
            await settle();
            out.playing = names("play");
        """)

        assert found["idle"] == {"send": ["Send to Voice Box", "Send to Voice Box"],
                                 "play": ["Play Voice Box", "Play Voice Box"]}
        assert found["sent"] == "Sent to the Voice Box…"
        assert found["pending"] == ["Rendering in the Voice Box…", "Rendering in the Voice Box…"]
        assert found["early"] == "The Voice Box is still rendering this message."
        assert found["playing"] == ["Pause Voice Box", "Pause Voice Box"]

    def test_a_reload_finds_the_renders_already_made_for_the_thread(self):
        """Read once per thread from the Voice Box's outputs by their origin
        keys, newest first; found again, a render is steady rather than
        blinking, because it is not news."""
        found = row([("assistant", "reply 0", {"key": "thread-1:aaa"}),
                     ("user", "ask 1", {"key": "thread-1:bbb"})], """
            await settle();
            out.first = state(bubbles[0]);
            out.second = state(bubbles[1]);
            pressAction(bubbles[0], "play");
            await settle();
            rewire();
            rewire();
        """, setup="""
            voiceBox.outputs = [
                {id: "o5", render: {origin: {kind: "llm", key: "thread-1:aaa"}}},
                {id: "o4", render: {origin: {kind: "llm", key: "thread-1:aaa"}}},
                {id: "o3", render: {origin: {kind: "llm", key: "thread-2:aaa"}}},
            ];
        """)

        assert found["prefixes"] == ["thread-1:"], "asked once, not on every redraw"
        assert found["first"]["vibe"] == "played" and found["first"]["play"]["disabled"] is False
        assert found["second"]["vibe"] is None and found["second"]["play"]["disabled"] is True
        assert found["urls"] == ["o5"]

    def test_somebody_else_claiming_the_speaker_pauses_the_render(self):
        found = row([("assistant", "Hello there.", {"key": "k"})], """
            pressAction(bubbles[0], "vibe");
            await settle();
            voiceBox.jobs.j1 = {id: "j1", phase: "done", live: false, output_id: "o1"};
            look();
            pressAction(bubbles[0], "play");
            await settle();
            out.playing = state(bubbles[0]).play.glyph;
            document.dispatchEvent(new CustomEvent("mc:audio-focus", {detail: {owner: "voice-chat", kind: "speech"}}));
            out.after = state(bubbles[0]).play.glyph;
            document.dispatchEvent(new CustomEvent("mc:audio-focus", {detail: {owner: "llm-studio", kind: "playback"}}));
        """)

        assert found["playing"] == "‖" and found["after"] == "▶︎"

    def test_nothing_in_the_row_is_what_lobes_icon_swap_replaces(self):
        """Lobe's SVG icon option (its ``replaceIcon``) swaps the whole content
        of any button, span or link whose text *contains* one of its strings
        (CLAUDE.md: the Voice Box lost three actions to it). The row's glyphs
        are compared with that list, not with a guess at what an emoji is: the
        waveform is a picture inside a button with no text, and ↪ is not ↩."""
        found = row([("assistant", "reply 0", {"versions": 2})], """
            const bar = rowOf(bubbles[0]);
            out.texts = buttons(bubbles[0]).map((b) => b.textContent)
                .concat(bar.querySelectorAll("span, a").map((s) => s.textContent));
        """)

        assert len(found["texts"]) >= len(REPLY_ROW) + 3
        for text in found["texts"]:
            for swapped in LOBE_SWAPS:
                assert swapped not in text, (text, swapped)


# What LobeTheme's `replaceIcon` looks for, by `textContent.includes`, in
# every button (16 px icons), span and link (36 px) of the page -- read from
# lobehub/sd-webui-lobe-theme, src/scripts/replaceIcon.ts, 2026-10-08.
LOBE_SWAPS = (
    # buttons
    "🖌️", "🗃️", "🖼️", "🎨️", "📂", "🔄", "🔁", "♻️", "↙️", "⤴", "↕️", "🗑️", "📋", "💾", "🎲️",
    "🪄", "⚙️", "➡️", "⇅", "⇄", "🎴", "🌀", "💥", "📷", "📝", "📐", "⬇️", "↩", "📒", "📎",
    "📦", "💞", "✨",
    # spans
    "⤡", "⊞", "🖫", "×",
    # links
    "❮", "❯",
)


# --------------------------------------------------------------------------- #
# The WebUI's footer
# --------------------------------------------------------------------------- #
#
# The conversation workspace is built to fit the window -- the page does not
# scroll, the transcript does -- and the footer defeats that from outside
# anything this extension lays out: it sits below the fold and takes real space,
# so the page scrolls by exactly the height of a row of links. Nothing is
# removed and no style is written on the element; an attribute goes on the root
# and style.css does the hiding, which is what makes turning the setting off put
# the footer straight back rather than at the next reload.

FOOTER = """
const html = {
    attributes: {},
    writes: 0,
    getAttribute: (name) => (name in html.attributes ? html.attributes[name] : null),
    setAttribute(name, value) { html.attributes[name] = value; html.writes += 1; },
    removeAttribute(name) { delete html.attributes[name]; html.writes += 1; },
};

globalThis.document = {
    documentElement: html,
    querySelector: () => null,
    createElement: () => ({className: "", textContent: "", setAttribute() {},
                          addEventListener() {}}),
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = () => {};
globalThis.setTimeout = (fn) => { fn(); return 0; };
globalThis.setInterval = () => 0;
globalThis.MutationObserver = function () { this.observe = () => {}; };
globalThis.gradioApp = () => globalThis.document;
__OPTS__

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());
const first = html.getAttribute("data-mc-footer");
const settled = html.writes;
__AFTER__

console.log(JSON.stringify({
    first,
    footer: html.getAttribute("data-mc-footer"),
    writes: html.writes,
    settled,
}));
"""


def footer(options="{}", after=""):
    """What the script put on the root, given a settings object."""
    declared = "globalThis.opts = OPTIONS;" if options is not None else ""
    harness = (FOOTER.replace("SOURCE", SCRIPT.read_text())
               .replace("__OPTS__", declared.replace("OPTIONS", options or "{}"))
               .replace("__AFTER__", after))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestHidingTheFooter:
    def test_it_is_hidden_by_default(self):
        """The setting defaults on, and the fallback here has to match it or the
        footer flickers back for the moment before the options load."""
        assert footer('{"model_chain_hide_footer": true}')["footer"] == "hidden"

    def test_the_setting_turning_it_off_puts_the_footer_back(self):
        assert footer('{"model_chain_hide_footer": false}')["footer"] is None

    def test_no_settings_at_all_still_hides_it(self):
        """``opts`` does not exist until the host has loaded the settings, and
        an exception reading it would take the rest of this file's wiring down
        with it."""
        assert footer(None)["footer"] == "hidden"
        assert footer("{}")["footer"] == "hidden"

    def test_it_writes_the_attribute_once_and_not_on_every_update(self):
        """This runs after every update the host makes, and setting an attribute
        invalidates style whether or not the value moved."""
        settled = footer('{"model_chain_hide_footer": true}',
                         after="loaded.forEach((fn) => fn());"
                               "loaded.forEach((fn) => fn());")

        assert settled["settled"] == 1
        assert settled["writes"] == 1

    def test_turning_it_off_while_the_page_is_open_takes_effect(self):
        """No reload: the rule is CSS keyed on this attribute, and the value is
        read live rather than baked in at startup."""
        changed = footer('{"model_chain_hide_footer": true}',
                         after='opts.model_chain_hide_footer = false;'
                               'loaded.forEach((fn) => fn());')

        assert changed["first"] == "hidden"
        assert changed["footer"] is None


# --------------------------------------------------------------------------- #
# The paperclip opens the browser's own file picker
# --------------------------------------------------------------------------- #

# Conversation's picture chip is a Gradio Image, which is an upload area with a
# file input inside it. Tapping the area opens the picker; the paperclip beside
# it forwards a press to that same input, so there is one way in and it is the
# ordinary one. What used to be there instead was a full-width drop target above
# the composer -- a panel's worth of empty dashed border to say "no picture yet",
# on the one surface that must never grow.

PICKER = """
const opened = [];

// A chip's file input is there from the start unless LATE_INPUT names the
// chip: then Python's answer draws it, after the first look.
const LATE_INPUT = __LATE__;
const looked = {};

function chip(id) {
    const input = {type: "file", click() { opened.push(id); }};
    const attrs = {};
    return {
        id,
        tagName: "DIV",
        dataset: {},
        attrs,
        getAttribute: (name) => (name in attrs ? attrs[name] : null),
        setAttribute: (name, value) => { attrs[name] = String(value); },
        querySelector: (selector) => {
            if (selector.indexOf("file") < 0) return null;
            looked[id] = (looked[id] || 0) + 1;
            return id === LATE_INPUT && looked[id] === 1 ? null : input;
        },
        querySelectorAll: () => [],
        addEventListener() {},
    };
}

function paperclip(id) {
    const node = {
        id,
        tagName: "BUTTON",
        dataset: {},
        handlers: {},
        addEventListener(kind, fn) { node.handlers[kind] = fn; },
        querySelector: () => null,
        querySelectorAll: () => [],
    };
    return node;
}

const elements = {
    "mc-llm-chat-attach": paperclip("mc-llm-chat-attach"),
    "mc-llm-chat-image": chip("mc-llm-chat-image"),
    "mc-llm-chat-edit-attach": paperclip("mc-llm-chat-edit-attach"),
    "mc-llm-chat-edit-image": chip("mc-llm-chat-edit-image"),
};

const html = {scrollTop: 0, scrollHeight: 0, clientHeight: 0,
              getAttribute: () => null, setAttribute() {}, removeAttribute() {}};
globalThis.document = {
    documentElement: html,
    querySelector: (selector) => elements[selector.replace("#", "")] || null,
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = () => {};
// Run when the scenario says (`later`), so a click made inside the press can
// be told from one made after it: a browser opens a picker only for a press it
// can still tie to a person's.
const timers = [];
globalThis.setTimeout = (fn) => { timers.push(fn); return timers.length; };
globalThis.clearTimeout = () => {};
const later = () => { for (let round = 0; round < 5; round += 1) timers.splice(0).forEach((fn) => fn()); };
globalThis.setInterval = () => 0;
globalThis.MutationObserver = function () { this.observe = () => {}; };
globalThis.gradioApp = () => globalThis.document;

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());
later();
__PRESS__
console.log(JSON.stringify({opened, wired: Object.keys(elements["mc-llm-chat-attach"].handlers),
                            marked: ["mc-llm-chat-image", "mc-llm-chat-edit-image"]
                                .map((id) => elements[id].attrs["data-mc-llm-chip"] || null)}));
"""


def picker(press: str = "", late: str = "") -> dict:
    harness = (PICKER.replace("SOURCE", SCRIPT.read_text()).replace("__PRESS__", press)
               .replace("__LATE__", json.dumps(late)))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestThePaperclipOpensThePicker:
    def test_pressing_it_clicks_the_chip_s_own_file_input(self):
        found = picker('elements["mc-llm-chat-attach"].handlers.click();')

        assert found["opened"] == ["mc-llm-chat-image"]

    def test_the_editor_has_one_of_its_own(self):
        """A message that was sent with a picture is edited as a whole, so the
        picture has to be changeable there and not only where it was first
        attached."""
        found = picker('elements["mc-llm-chat-edit-attach"].handlers.click();')

        assert found["opened"] == ["mc-llm-chat-edit-image"]

    def test_nothing_is_opened_until_it_is_pressed(self):
        assert picker()["opened"] == []

    def test_wiring_twice_does_not_press_twice(self):
        """The tab is rebuilt on some updates, so the wiring is re-applied. A
        listener added on every pass would open one picker per rebuild."""
        found = picker('loaded.forEach((fn) => fn());'
                       'elements["mc-llm-chat-attach"].handlers.click();')

        assert found["opened"] == ["mc-llm-chat-image"]

    def test_the_input_is_clicked_once_inside_the_press(self):
        """Not after it: a browser opens a picker only for a press it can
        still tie to a person's. A chip holding a picture keeps its input, so
        a new picture takes the place of the one there."""
        found = picker('elements["mc-llm-chat-attach"].handlers.click();'
                       'const inside = opened.length; later();'
                       'opened.push("inside:" + inside);')

        assert found["opened"] == ["mc-llm-chat-image", "inside:1"]

    def test_a_chip_without_its_input_yet_is_pressed_once_python_draws_it(self):
        """Where the chip has no input yet, the one Python's answer draws --
        and only once."""
        found = picker('elements["mc-llm-chat-attach"].handlers.click();'
                       'const inside = opened.length; later();'
                       'opened.push("inside:" + inside);',
                       late="mc-llm-chat-image")

        assert found["opened"] == ["mc-llm-chat-image", "inside:0"]

    def test_both_chips_are_marked_as_wired(self):
        """The stylesheet goes by what a marked chip holds rather than by the
        visibility Python wrote (2026-12-07: "i want the currently attached
        image to always show"); a chip the script never wired keeps Python's."""
        assert picker()["marked"] == ["1", "1"]


# --------------------------------------------------------------------------- #
# Editing in the send box's place
# --------------------------------------------------------------------------- #
#
# Edit puts the row under the transcript in the send box's place, and that row
# is the editor (2026-12-07: "lets remove that edit pop up ... edits take place
# in the normal prompt input field, and when done editing, whatever was in
# there before gets returned"). Until then the script opened the message
# editor's dialog over it ("a simple pop up ... For both LLM studio
# conversation and our flyout menu"); the Forge Assistant's panel still opens
# that dialog, having no such row. What the script does now: the box takes the
# keyboard when the row appears, the caret at the end of the words; and an edit
# ended from the box's own keys gives the keyboard back to the send box when
# the row goes. The send box's words are the server's to keep
# (tests/test_llm_studio_edit_in_place.py), and the keys themselves are
# tests/test_llm_studio_enter_js.py's.

IN_PLACE = """
const windowListeners = [];
function control(id, tag) {
    const node = {
        id, tagName: tag, dataset: {}, handlers: {}, disabled: false, children: [],
        addEventListener(kind, fn) { (node.handlers[kind] ||= []).push(fn); },
        querySelector: () => null,
        querySelectorAll: () => [],
        contains(other) { return other === node || node.children.includes(other); },
        click() { pressed.push(id); },
    };
    return node;
}
const pressed = [];
const focused = [];
function field(name, value, inside) {
    const node = {
        tagName: "TEXTAREA", name, value, scrollTop: 0, scrollHeight: 640,
        selection: null, offsetParent: {}, handlers: {},
        getAttribute: (attribute) => attribute === "rows" ? "1" : null,
        addEventListener(kind, fn) { (node.handlers[kind] ||= []).push(fn); },
        focus() { focused.push(name); globalThis.document.activeElement = node; },
        setSelectionRange(a, b) { node.selection = [a, b]; },
        dispatchEvent() { return true; },
    };
    inside.children.push(node);
    return node;
}
const row = control("mc-llm-chat-edit", "DIV");
row.offsetParent = ROW_SHOWING ? {} : null;
const editHolder = control("mc-llm-chat-editor", "DIV");
row.children.push(editHolder);
const editBox = field("edit", "make it top down view", editHolder);
editHolder.querySelector = (selector) => selector === "textarea" ? editBox : null;
editHolder.contains = (other) => other === editHolder || other === editBox;
row.contains = (other) => other === row || editHolder.contains(other);
const sendHolder = control("mc-llm-chat-message", "DIV");
const sendBox = field("send", "half a draft", sendHolder);
sendHolder.querySelector = (selector) => selector === "textarea" ? sendBox : null;
const elsewhere = {tagName: "BUTTON", focus() { focused.push("elsewhere");
                                                globalThis.document.activeElement = elsewhere; }};
const elements = {
    "mc-llm-chat-edit": row,
    "mc-llm-chat-editor": editHolder,
    "mc-llm-chat-message": sendHolder,
    "mc-llm-chat-edit-save": control("mc-llm-chat-edit-save", "BUTTON"),
    "mc-llm-chat-edit-cancel": control("mc-llm-chat-edit-cancel", "BUTTON"),
};
const opened = [];
globalThis.mcMessageEditor = {open(options) { opened.push(options); return true; },
                              isOpen() { return opened.length > 0; }};
const observers = [];
globalThis.MutationObserver = function (callback) {
    this.callback = callback;
    this.observe = (node, options) => { observers.push({node: node.id, options, fire: callback}); };
    this.disconnect = () => {};
};
const frames = [];
globalThis.requestAnimationFrame = (fn) => { frames.push(fn); return frames.length; };
const flush = () => { while (frames.length) frames.shift()(); };
const html = {scrollTop: 0, scrollHeight: 0, clientHeight: 0,
              getAttribute: () => null, setAttribute() {}, removeAttribute() {}};
const body = {tagName: "BODY"};
globalThis.document = {
    documentElement: html,
    body,
    activeElement: body,
    querySelector: (selector) => elements[selector.replace("#", "")] || null,
    querySelectorAll: () => [],
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = (type, fn, options) => windowListeners.push(
    {type, fn, capture: options === true || !!(options && options.capture)});
globalThis.removeEventListener = () => {};
globalThis.setTimeout = (fn) => { fn(); return 0; };
globalThis.clearTimeout = () => {};
globalThis.setInterval = () => 0;
globalThis.gradioApp = () => globalThis.document;

const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());
flush();
const show = () => { row.offsetParent = {}; observers.forEach((o) => o.fire()); flush(); };
const hide = () => { row.offsetParent = null; observers.forEach((o) => o.fire()); flush(); };
// A key as the window's capture phase hears it, before the box's own.
function key(target, init) {
    const event = Object.assign({target, defaultPrevented: false,
                                 preventDefault() { this.defaultPrevented = true; },
                                 stopPropagation() {}, stopImmediatePropagation() {}},
                                {type: "keydown"}, init);
    windowListeners.filter((l) => l.type === "keydown" && l.capture)
        .forEach((l) => l.fn(event));
    (target.handlers.keydown || []).forEach((fn) => fn(event));
    return event;
}
function pointer(target) {
    windowListeners.filter((l) => l.type === "pointerdown" && l.capture)
        .forEach((l) => l.fn({type: "pointerdown", target}));
}
__SCENARIO__
console.log(JSON.stringify({
    opened: opened.length,
    observed: observers.map((o) => [o.node, o.options.attributeFilter]),
    focused, pressed, active: (document.activeElement || {}).name || null,
    edit: {selection: editBox.selection, scrollTop: editBox.scrollTop},
    send: {selection: sendBox.selection, value: sendBox.value},
    __EXTRA__
}));
"""


def in_place(scenario: str = "", extra: str = "", showing: bool = False) -> dict:
    harness = (IN_PLACE.replace("SOURCE", SCRIPT.read_text())
               .replace("__SCENARIO__", scenario)
               .replace("__EXTRA__", extra)
               .replace("ROW_SHOWING", "true" if showing else "false"))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestEditingInTheSendBoxsPlace:
    def test_the_row_is_watched_and_nothing_is_done_until_it_shows(self):
        found = in_place()

        assert found["observed"] == [["mc-llm-chat-edit", ["class", "style"]]]
        assert found["focused"] == [] and found["opened"] == 0

    def test_no_dialog_opens_and_the_box_takes_the_keyboard(self):
        """The dialog's script is on the page -- the panel still uses it -- and
        Edit here opens nothing over the row."""
        found = in_place("show();")

        assert found["opened"] == 0
        assert found["focused"] == ["edit"]
        assert found["edit"]["selection"] == [21, 21], "the caret at the end of the words"
        assert found["edit"]["scrollTop"] == 640, "a long message shows its end"
        assert found["pressed"] == []

    def test_it_waits_a_frame_for_the_words(self):
        """The row and the words in its box arrive in one update, and the
        observer may run on the first of them."""
        found = in_place("""
            row.offsetParent = {};
            observers.forEach((o) => o.fire());
            const early = focused.slice();
            flush();
        """, extra="early,")

        assert found["early"] == [] and found["focused"] == ["edit"]

    def test_a_row_already_showing_when_the_page_is_wired_takes_it_at_once(self):
        found = in_place(showing=True)

        assert found["focused"] == ["edit"]

    def test_a_row_that_stays_showing_is_not_started_again(self):
        """The observer fires on every attribute change; only the change from
        hidden to showing is an Edit."""
        found = in_place("show(); show(); hide(); show();")

        assert found["focused"] == ["edit", "edit"]

    @pytest.mark.parametrize("init", [{"key": "Enter"}, {"key": "Enter", "ctrlKey": True},
                                      {"key": "Escape"}])
    def test_an_edit_ended_by_its_keys_gives_the_send_box_the_keyboard(self, init):
        """Enter is Save, Ctrl/Cmd+Enter too, Escape is Cancel: the row goes
        with the server's answer, and what was left in the send box can be gone
        on with at once -- on a phone, the keyboard stays up."""
        found = in_place(f"show(); key(editBox, {json.dumps(init)}); hide();")

        assert found["focused"] == ["edit", "send"]
        assert found["active"] == "send"
        assert found["send"]["selection"] == [12, 12], "the caret at the end of the draft"
        assert found["send"]["value"] == "half a draft", "nothing written into it"

    def test_an_edit_ended_by_a_press_leaves_the_keyboard_where_the_press_left_it(self):
        found = in_place("show(); key(editBox, {key: 'Enter'}); pointer(elements['mc-llm-chat-edit-save']); hide();")

        assert found["focused"] == ["edit"]

    def test_a_row_put_away_with_no_key_takes_nothing(self):
        """Another window's change, a refresh, the thread changing under it."""
        found = in_place("show(); hide();")

        assert found["focused"] == ["edit"]

    def test_a_new_line_or_another_key_after_the_last_ending_key_takes_nothing(self):
        """A refused Save leaves the row; the next key is the person going on."""
        found = in_place("""
            show();
            key(editBox, {key: "Enter"});
            key(editBox, {key: "Enter", shiftKey: true});
            hide();
            show();
            key(editBox, {key: "Escape"});
            key(editBox, {key: "a"});
            hide();
        """)

        assert found["focused"] == ["edit", "edit"]

    def test_a_key_that_ends_a_composition_is_not_the_edit_s_end(self):
        found = in_place("""
            show();
            key(editBox, {key: "Enter", isComposing: true});
            hide();
            show();
            key(editBox, {key: "Escape", keyCode: 229});
            hide();
        """)

        assert found["focused"] == ["edit", "edit"]

    def test_a_key_in_another_box_is_not_the_edit_s(self):
        found = in_place("show(); key(sendBox, {key: 'Enter'}); hide();")

        assert found["focused"] == ["edit"]

    def test_the_keyboard_gone_somewhere_else_meanwhile_is_left_there(self):
        """Only from the edit box, or from nothing: a slow answer is not a
        reason to take the keyboard back from wherever it went."""
        found = in_place("show(); key(editBox, {key: 'Enter'}); elsewhere.focus(); hide();")

        assert found["focused"] == ["edit", "elsewhere"]

    def test_from_nothing_it_is_given_too(self):
        """Hiding the box can blur it before the row is heard to go."""
        found = in_place("""
            show();
            key(editBox, {key: "Escape"});
            document.activeElement = document.body;
            hide();
        """)

        assert found["focused"] == ["edit", "send"]

    def test_wiring_twice_watches_once(self):
        found = in_place("loaded.forEach((fn) => fn()); show();")

        assert len(found["observed"]) == 1
        assert found["focused"] == ["edit"]

    def test_the_ids_are_the_panel_s(self):
        """Two halves in two languages with nothing between them but these
        strings, so they are compared rather than trusted."""
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import mc_llm_ui as ui

        script = SCRIPT.read_text(encoding="utf-8")
        for name in ("edit", "editor", "edit-save", "edit-cancel"):
            assert f'"{ui.ident("chat", name)}"' in script, name


# -- the rows of the Conversation pop-up -------------------------------------- #
#
# The Emotion section's rows and the rows of Favourites and Threads, all drawn
# by Python and pressed here: a press names what it is on and what to do, into
# one hidden box, and presses one hidden button. The Emotion and Start with
# chips and their pickers under the bar went on 2026-11-06 ("make these all just
# one "Conversation" button"), and with them everything the script did to open
# and put them away.

ROWS_PAGE = """
const section = new El("div");
function emotionRow(where, line, deletable) {
    const choice = new El("button");
    choice.className = "mc-llm-emotion-choice";
    choice.setAttribute("data-emotion", line);
    const words = new El("span");
    words.textContent = line || "Off";
    choice.appendChild(words);
    where.appendChild(choice);
    if (!deletable) return {choice, words};
    const remove = new El("button");
    remove.className = "mc-llm-emotion-delete";
    remove.setAttribute("data-emotion", line);
    where.appendChild(remove);
    return {choice, words, remove};
}
const off = emotionRow(section, "", false);
const happy = emotionRow(section, "*I am so happy*", true);
function hiddenBox(id) {
    const box = element("div", id);
    const field = new El("textarea");
    field.value = "";
    field.events = [];
    field.dispatchEvent = (event) => { field.events.push(event.type); return true; };
    box.appendChild(field);
    return field;
}
const emotionField = hiddenBox("mc-llm-chat-emotion-at");
const emotionPresses = [];
element("button", "mc-llm-chat-emotion-now").click = () => emotionPresses.push(emotionField.value);
const threadField = hiddenBox("mc-llm-chat-thread-at");
const threadPresses = [];
element("button", "mc-llm-chat-thread-now").click = () => threadPresses.push(threadField.value);
function threadRow(where, who, thread, title) {
    const row = new El("div");
    row.className = "mc-llm-thread-row";
    const open = new El("button");
    open.className = "mc-llm-thread-open";
    open.setAttribute("data-character", who);
    open.setAttribute("data-thread", thread);
    const words = new El("span");
    words.className = "mc-llm-thread-title";
    words.textContent = title;
    open.appendChild(words);
    const star = new El("button");
    star.className = "mc-llm-thread-star";
    star.setAttribute("data-character", who);
    star.setAttribute("data-thread", thread);
    const drawn = new El("svg");
    const shape = new El("polygon");
    drawn.appendChild(shape);
    star.appendChild(drawn);
    row.appendChild(open);
    row.appendChild(star);
    where.appendChild(row);
    return {open, words, star, shape};
}
const threadList = new El("div");
const harbour = threadRow(threadList, "Ada", "t-harbour", "harbour at night");
const favourites = new El("div");
const road = threadRow(favourites, "Bob", "t-road", "a desert road");
function onDocument(kind, target, extra) {
    (documentListeners[kind] || []).forEach((fn) => fn(Object.assign({target}, extra || {})));
}
"""


def rows(rehearsal: str) -> dict:
    return row([("assistant", "reply 0")], rehearsal + """
        out.emotions = emotionPresses.map((v) => JSON.parse(v));
        out.threads = threadPresses.map((v) => JSON.parse(v));
        out.fieldEvents = emotionField.events.concat(threadField.events);
    """, setup=ROWS_PAGE)


class TestTheEmotionRows:
    def test_a_row_names_its_line_and_what_to_do_and_presses_the_button(self):
        """By its words: a list changed in the other window meanwhile cannot
        turn a press on one line into an answer about another."""
        found = rows("""
            onDocument("click", happy.words);
            onDocument("click", off.choice);
            onDocument("click", happy.remove);
        """)

        assert found["emotions"] == [{"do": "choose", "line": "*I am so happy*"},
                                     {"do": "choose", "line": ""},
                                     {"do": "delete", "line": "*I am so happy*"}]
        assert found["fieldEvents"] == ["input"] * 3
        assert found["threads"] == []

    def test_the_way_it_steers_is_nominated_by_its_name(self):
        found = rows("""
            const ways = new El("div");
            ways.className = "mc-llm-emotion-modes";
            const prefill = new El("button");
            prefill.className = "mc-llm-emotion-mode";
            prefill.setAttribute("data-emotion-mode", "prefill");
            ways.appendChild(prefill);
            section.appendChild(ways);
            onDocument("click", prefill);
        """)

        assert found["emotions"] == [{"do": "mode", "line": "prefill"}]

    def test_a_disabled_row_presses_nothing(self):
        found = rows("""
            happy.choice.disabled = true;
            onDocument("click", happy.words);
        """)

        assert found["emotions"] == []


class TestTheThreadRows:
    """"make it easy to favorite an existing thread i have with one of my
    characters ... I need a star or a pin or something to keep it at top"
    (2026-11-06)."""

    def test_a_row_opens_its_thread_by_name_and_whose_it_is(self):
        found = rows("""
            onDocument("click", harbour.words);
            onDocument("click", road.open);
        """)

        assert found["threads"] == [{"do": "open", "character": "Ada", "thread": "t-harbour"},
                                    {"do": "open", "character": "Bob", "thread": "t-road"}]
        assert found["emotions"] == []

    def test_its_star_stars_it_even_pressed_on_the_drawing(self):
        found = rows("""
            onDocument("click", harbour.shape);
            onDocument("click", road.star);
        """)

        assert found["threads"] == [{"do": "star", "character": "Ada", "thread": "t-harbour"},
                                    {"do": "star", "character": "Bob", "thread": "t-road"}]

    def test_a_disabled_row_and_a_press_beside_the_rows_press_nothing(self):
        found = rows("""
            harbour.open.disabled = true;
            onDocument("click", harbour.words);
            onDocument("click", threadList);
        """)

        assert found["threads"] == []

    def test_wiring_again_listens_once(self):
        found = rows("""
            rewire(); rewire();
            onDocument("click", harbour.open);
            onDocument("click", happy.choice);
        """)

        assert len(found["threads"]) == 1 and len(found["emotions"]) == 1


class TestThePickersAreGone:
    def test_the_ids_are_the_panel_s_and_the_chips_are_not_looked_for(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import mc_llm_ui as ui

        script = SCRIPT.read_text(encoding="utf-8")
        for name in ("emotion-at", "emotion-now", "thread-at", "thread-now",
                     "new-character", "edit-character", "conversation", "conversation-back",
                     "conversation-title", "conversation-nav", "screen-now", "system-now",
                     "character-at", "character-now", "character-texts"):
            assert f'"{ui.ident("chat", name)}"' in script, name
        # The editor is a screen since 2026-12-05, which a step shows; nothing
        # brings the old block into view.
        for gone in ("to-emotion", "to-start", "to-threads", "to-character", "to-persona",
                     "character-editor"):
            assert ui.ident("chat", gone) not in script, gone
        assert "mc-llm-emotion-open" not in script and "mc-llm-start-open" not in script


# --------------------------------------------------------------------------- #
# Jump to latest, a thread opened, and the transcript drawn again
# --------------------------------------------------------------------------- #

JUMP = r"""
const mutations = [];
const resizes = [];
const listeners = {};

function made(tag) {
    const node = {tagName: tag.toUpperCase(), hidden: false, attributes: {}, handlers: {},
                  classList: {names: new Set(), contains(n) { return this.names.has(n); }},
                  setAttribute(k, v) { this.attributes[k] = String(v); },
                  getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; },
                  addEventListener(kind, fn) { (this.handlers[kind] = this.handlers[kind] || []).push(fn); }};
    Object.defineProperty(node, "className", {set(v) { v.split(/\s+/).forEach((n) => node.classList.names.add(n)); }});
    return node;
}

// A box as a browser keeps one: a scroll clamped to what there is to scroll,
// nothing at all while it is not drawn, and its offset kept for when it is.
const box = {height: 2000, client: 400, top: 1600, hidden: false};
const bubbles = {
    tagName: "DIV", dataset: {},
    style: {setProperty() {}, removeProperty() {}, getPropertyValue: () => ""},
    querySelectorAll: () => [], querySelector: () => null,
    addEventListener: (kind, fn) => { (listeners[kind] = listeners[kind] || []).push(fn); },
};
Object.defineProperties(bubbles, {
    scrollHeight: {get: () => (box.hidden ? 0 : box.height)},
    clientHeight: {get: () => (box.hidden ? 0 : box.client)},
    scrollTop: {get: () => (box.hidden ? 0 : box.top),
                set: (v) => { if (!box.hidden) box.top = Math.max(0, Math.min(v, box.height - box.client)); }},
});

let thread = "thread-a";
const marker = {getAttribute: (k) => (k === "data-mc-key" ? thread + ":0123456789ab" : null)};
const holder = {
    tagName: "DIV", dataset: {}, offsetParent: {}, children: [],
    style: {setProperty() {}, removeProperty() {}, getPropertyValue: () => ""},
    scrollHeight: 400, clientHeight: 400, scrollTop: 0,
    querySelectorAll: () => [bubbles],
    querySelector: (selector) => (selector === ".mc-llm-meta" && thread ? marker : null),
    appendChild(child) { this.children.push(child); return child; },
    addEventListener() {},
    getBoundingClientRect: () => ({top: 240, height: 400, bottom: 0, left: 0, right: 0}),
};

globalThis.document = {
    documentElement: {scrollTop: 0, getAttribute: () => null, setAttribute() {}, removeAttribute() {}},
    querySelector: (selector) => (selector === "#mc-llm-chat-transcript" ? holder : null),
    createElement: (tag) => made(tag),
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
globalThis.addEventListener = () => {};
globalThis.setTimeout = (fn) => { fn(); return 0; };
globalThis.setInterval = () => 0;
globalThis.MutationObserver = function (callback) { mutations.push(callback); this.observe = () => {}; };
globalThis.ResizeObserver = function (callback) { resizes.push(callback); this.observe = () => {}; };
globalThis.gradioApp = () => globalThis.document;
const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

loaded.forEach((fn) => fn());

const jump = () => holder.children.find((c) => c.classList.contains("mc-llm-jump")) || null;
const scrollTo = (top) => { bubbles.scrollTop = top; (listeners.scroll || []).forEach((fn) => fn()); };
const wheel = (dy) => (listeners.wheel || []).forEach((fn) => fn({deltaY: dy, deltaMode: 0}));
const arrive = (height) => { box.height = height; mutations.forEach((fn) => fn([])); };
const resize = () => resizes.forEach((fn) => fn([]));
const press = () => (jump().handlers.click || []).forEach((fn) => fn({}));
const seen = () => ({top: bubbles.scrollTop, hidden: jump() ? jump().hidden : null});

SCENARIO
"""


def jumping(scenario: str) -> dict:
    harness = JUMP.replace("SOURCE", SCRIPT.read_text()).replace("SCENARIO", scenario)
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestJumpToLatest:
    """"if i am scrolled away from the most recent message, i should see a
    option to scroll back and scroll locks to the bottom ... a button that
    does not appear when i am at the bottom already"."""

    def test_it_shows_away_from_the_end_and_never_at_it(self):
        found = jumping("""
            const out = {start: seen()};
            // A wheel turned up at the end undocks before it scrolls; one that
            // scrolls nothing leaves the reader at the end, and no button.
            wheel(-120);
            out.turned = seen();
            scrollTo(900);
            out.away = seen();
            scrollTo(1600);
            out.back = seen();
            console.log(JSON.stringify(out));
        """)

        assert found["start"] == {"top": 1600, "hidden": True}
        assert found["turned"] == {"top": 1600, "hidden": True}
        assert found["away"] == {"top": 900, "hidden": False}
        assert found["back"] == {"top": 1600, "hidden": True}, "scrolled back to the end, it goes"

    def test_pressed_it_goes_to_the_end_and_follows_again(self):
        found = jumping("""
            wheel(-120); scrollTo(300);
            press();
            const pressed = seen();
            arrive(2600);
            console.log(JSON.stringify({pressed, arrived: seen()}));
        """)

        assert found["pressed"] == {"top": 1600, "hidden": True}
        assert found["arrived"] == {"top": 2200, "hidden": True}, "docked: the next reply is followed"

    def test_a_thread_opened_lands_at_its_latest_message(self):
        """Gradio keeps one scroller for every thread, so a reader who had
        scrolled up in one stayed undocked in the next."""
        found = jumping("""
            wheel(-120); scrollTo(500);
            arrive(2000);
            const same = seen();
            thread = "thread-b";
            arrive(3200);
            console.log(JSON.stringify({same, opened: seen()}));
        """)

        assert found["same"] == {"top": 500, "hidden": False}, "the same thread: the reader's place"
        assert found["opened"] == {"top": 2800, "hidden": True}

    def test_drawn_again_it_is_put_at_the_end_while_docked(self):
        """A reply that landed while the tab was hidden could not be followed
        into a box with no height; the transcript's box coming back is heard."""
        found = jumping("""
            box.hidden = true;
            arrive(2900);
            box.hidden = false;
            const before = seen();
            resize();
            console.log(JSON.stringify({before, shown: seen()}));
        """)

        assert found["before"]["top"] == 1600, "the reply could not be followed while hidden"
        assert found["shown"] == {"top": 2500, "hidden": True}


# --------------------------------------------------------------------------- #
# Docked until the reader scrolls (2026-12-06)
# --------------------------------------------------------------------------- #
#
# "make it so it always shows the last reply unless I explicitly scroll. It
# seems like a screen resize or window resize or some other actions cause it
# to lose the dock. I need to dock the stick until I explicitly start
# scrolling the page." A browser's box this time, with the things the old
# rule read as the reader leaving: a scroll the layout made (a window turned,
# a page zoomed), a wheel with Ctrl held, a finger that trembled, two fingers,
# a key -- and a clock, so the reader's hand can be let go.

DOCK = r"""
const mutations = [];
const resizes = [];
const observed = new Set();
const listeners = {};

function made(tag) {
    const node = {tagName: tag.toUpperCase(), hidden: false, attributes: {}, handlers: {},
                  classList: {names: new Set(), contains(n) { return this.names.has(n); }},
                  setAttribute(k, v) { this.attributes[k] = String(v); },
                  getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; },
                  addEventListener(kind, fn) { (this.handlers[kind] = this.handlers[kind] || []).push(fn); }};
    Object.defineProperty(node, "className", {set(v) { v.split(/\s+/).forEach((n) => node.classList.names.add(n)); }});
    return node;
}

const box = {height: 2000, client: 400, top: 1600};
const content = {tagName: "DIV", name: "the messages"};
const bubbles = {
    tagName: "DIV", dataset: {}, style: {}, children: [content],
    querySelectorAll: () => [], querySelector: () => null,
    addEventListener: (kind, fn) => { (listeners[kind] = listeners[kind] || []).push(fn); },
};
Object.defineProperties(bubbles, {
    scrollHeight: {get: () => box.height},
    clientHeight: {get: () => box.client},
    scrollTop: {get: () => box.top,
                set: (v) => { box.top = Math.max(0, Math.min(v, box.height - box.client)); }},
});

const marker = {getAttribute: (k) => (k === "data-mc-key" ? "thread-a:0123456789ab" : null)};
const holder = {
    tagName: "DIV", dataset: {}, offsetParent: {}, children: [],
    style: {setProperty() {}, removeProperty() {}, getPropertyValue: () => ""},
    scrollHeight: 400, clientHeight: 400, scrollTop: 0,
    querySelectorAll: () => [bubbles],
    querySelector: (selector) => (selector === ".mc-llm-meta" ? marker : null),
    appendChild(child) { this.children.push(child); return child; },
    addEventListener() {},
    getBoundingClientRect: () => ({top: 240, height: 400, bottom: 0, left: 0, right: 0}),
};

globalThis.document = {
    documentElement: {scrollTop: 0, getAttribute: () => null, setAttribute() {}, removeAttribute() {}},
    querySelector: (selector) => (selector === "#mc-llm-chat-transcript" ? holder : null),
    createElement: (tag) => made(tag),
    addEventListener() {},
    readyState: "complete",
};
globalThis.window = globalThis;
globalThis.innerHeight = 900;
globalThis.scrollY = 0;
// The page's own listeners -- a release anywhere, a key with nothing focused --
// kept so a scenario can fire them (`page`).
const pageListeners = {};
globalThis.addEventListener = (kind, fn) => { (pageListeners[kind] = pageListeners[kind] || []).push(fn); };
// A clock that moves only when a scenario waits, and timers that run then.
let now = 1000;
const timers = [];
globalThis.performance = {now: () => now};
globalThis.setTimeout = (fn, ms) => { timers.push({at: now + (Number(ms) || 0), fn}); return timers.length; };
globalThis.clearTimeout = () => {};
globalThis.setInterval = () => 0;
globalThis.MutationObserver = function (callback) { mutations.push(callback); this.observe = () => {}; };
globalThis.ResizeObserver = function (callback) {
    resizes.push(callback);
    this.observe = (node) => observed.add(node);
    this.unobserve = (node) => observed.delete(node);
};
globalThis.gradioApp = () => globalThis.document;
const loaded = [];
globalThis.onUiLoaded = (fn) => loaded.push(fn);
globalThis.onAfterUiUpdate = () => {};

SOURCE

SETUP

loaded.forEach((fn) => fn());

const fire = (kind, event) => (listeners[kind] || []).forEach((fn) => fn(event || {}));
const page = (kind, event) => (pageListeners[kind] || []).forEach((fn) => fn(event || {}));
const jump = () => holder.children.find((c) => c.classList.contains("mc-llm-jump")) || null;
// The reader's scroll, or the layout's: a new position, and -- when the
// layout moved it -- the box and content it moved with.
const scrollTo = (top) => { bubbles.scrollTop = top; fire("scroll"); };
const layout = (change) => {
    if (typeof change.height === "number") box.height = change.height;
    if (typeof change.client === "number") box.client = change.client;
    if (typeof change.top === "number") bubbles.scrollTop = change.top;
    fire("scroll");
};
const wheel = (dy, keys) => fire("wheel", Object.assign({deltaY: dy, deltaMode: 0}, keys || {}));
const touch = (kind, ys) => fire(kind, {touches: (ys || []).map((y) => ({clientY: y}))});
const key = (name, target, keys) => fire("keydown", Object.assign({key: name, target: target || bubbles}, keys || {}));
const arrive = (height) => { box.height = height; mutations.forEach((fn) => fn([])); };
const resize = () => resizes.forEach((fn) => fn([]));
const wait = (ms) => {
    const until = now + ms;
    for (;;) {
        timers.sort((a, b) => a.at - b.at);
        const next = timers[0];
        if (!next || next.at > until) break;
        timers.shift();
        now = Math.max(now, next.at);
        next.fn();
    }
    now = until;
};
const end = () => box.height - box.client;
const seen = () => ({top: bubbles.scrollTop, end: end(), docked: !!(bubbles.mcLlmAnchor || {}).pinned,
                     hidden: jump() ? jump().hidden : null, anchoring: bubbles.style.overflowAnchor || ""});

SCENARIO
"""


def docking(scenario: str, setup: str = "") -> dict:
    """Run ``scenario`` on the stand-in transcript; ``setup`` runs before the script wires it."""
    harness = (DOCK.replace("SOURCE", SCRIPT.read_text()).replace("SETUP", setup)
               .replace("SCENARIO", scenario))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestDockedUntilTheReaderScrolls:
    """Only a scroll the reader makes undocks; the rest keeps the latest reply
    on screen."""

    def test_a_box_the_reader_cannot_scroll_is_never_the_scroller(self):
        """While a reply is pending Gradio 4.40 draws a line for screen readers
        after the messages, absolutely placed against the wrapper around the
        scroller, and the wrapper and the transcript's own box -- overflow:
        hidden -- overflow by the whole thread. Taking the first box that
        overflowed, the script scrolled the transcript's own box: the whole
        transcript went up out of its frame, and a second dock state on it
        fought the first over Jump to latest (seen on a real Gradio 4.40 page,
        tests/live/llm_studio_dock_live.py). Only a box the browser lets the
        reader scroll is the scroller."""
        found = docking("""
            arrive(2600);
            console.log(JSON.stringify({holder: holder.scrollTop, wrapper: wrapper.scrollTop,
                                        holderWatched: !!holder.mcLlmAnchor,
                                        wrapperWatched: !!wrapper.mcLlmAnchor, seen: seen()}));
        """, setup="""
            holder.scrollHeight = 6000;
            const wrapper = {tagName: "DIV", dataset: {}, style: {}, children: [bubbles],
                             scrollHeight: 6000, clientHeight: 400, scrollTop: 0,
                             querySelectorAll: () => [], querySelector: () => null,
                             addEventListener() {}};
            holder.querySelectorAll = () => [wrapper, bubbles];
            const overflowOf = new Map([[holder, "hidden"], [wrapper, "visible"], [bubbles, "auto"]]);
            globalThis.getComputedStyle = (node) => ({overflowY: overflowOf.get(node) || "visible"});
        """)

        assert found["holder"] == 0 and found["wrapper"] == 0
        assert found["holderWatched"] is False and found["wrapperWatched"] is False
        assert found["seen"]["docked"] is True
        assert found["seen"]["top"] == found["seen"]["end"] == 2200

    def test_a_scroll_the_layout_made_is_not_the_reader_leaving(self):
        """A phone turned: the box shorter, the messages shorter for the wider
        line, and the browser's scroll moved upward with them -- the move the
        old rule read as the reader scrolling away. It goes back to the end."""
        found = docking("""
            const before = seen();
            layout({height: 1700, client: 260, top: 1200});
            console.log(JSON.stringify({before, turned: seen()}));
        """)

        assert found["before"]["docked"] is True
        assert found["turned"]["docked"] is True
        assert found["turned"]["top"] == found["turned"]["end"] == 1440
        assert found["turned"]["hidden"] is True

    def test_a_scroll_with_no_hand_heard_is_never_the_readers(self):
        """The first build of this rule took a scroll that came with the box
        and its content as they were for the reader's -- a scroll bar in a
        browser that tells the page nothing of the press. The user, after it:
        "it should not be any other event but me touching the screen, dpad,
        or scroll wheel. No other event should un dock it." No hand heard, and
        it is the layout's, however little else changed."""
        found = docking("""
            scrollTo(900);
            const scrolled = seen();
            arrive(2600);
            console.log(JSON.stringify({scrolled, after: seen()}));
        """)

        assert found["scrolled"] == {"top": 1600, "end": 1600, "docked": True, "hidden": True,
                                     "anchoring": "none"}
        assert found["after"]["top"] == 2200 and found["after"]["docked"] is True

    def test_the_composer_fitting_itself_is_not_the_reader_leaving(self):
        """What undocked the user's transcript as they typed (2026-12-06):
        Gradio's Textbox fits itself on every key by setting its height to one
        pixel, reading its scroll height and setting it back, all in one go.
        In between the transcript is taller by the composer and the browser
        pulls its scroll into range; then the composer is back, and the
        transcript is its own size again, a few pixels short of its end. Seen
        on a real Gradio 4.40 page: six pixels a key."""
        found = docking("""
            box.client = 406;                // the composer at one pixel
            bubbles.scrollTop = box.top;     // the browser keeps the scroll in range
            box.client = 400;                // and the composer back
            const fitted = {top: box.top, end: end()};
            fire("scroll");
            const after = seen();
            arrive(2600);
            console.log(JSON.stringify({fitted, after, followed: seen()}));
        """)

        assert found["fitted"] == {"top": 1594, "end": 1600}, "the scroll the old rule read"
        assert found["after"] == {"top": 1600, "end": 1600, "docked": True, "hidden": True,
                                  "anchoring": "none"}
        assert found["followed"]["top"] == 2200

    def test_a_press_holds_for_as_long_as_it_is_down(self):
        """A press on the scroll bar's thumb can rest there longer than a
        hold before it drags; the drag is still the reader's. Let go, and the
        reply that landed meanwhile is followed a moment later."""
        found = docking("""
            fire("pointerdown", {pointerType: "mouse"});
            wait(1000);
            arrive(2600);
            const resting = seen();
            scrollTo(1200);                  // the drag, after the rest
            const dragged = seen();
            page("pointerup", {pointerType: "mouse"});
            wait(400);
            arrive(3000);
            console.log(JSON.stringify({resting, dragged, after: seen()}));
        """)

        assert found["resting"]["top"] == 1600 and found["resting"]["docked"] is True
        assert found["dragged"]["docked"] is False and found["dragged"]["top"] == 1200
        assert found["after"]["top"] == 1200, "reading, nothing follows"

    def test_letting_go_of_a_press_puts_the_latest_on_screen(self):
        found = docking("""
            fire("pointerdown", {pointerType: "mouse"});
            arrive(2600);
            wait(1000);
            const held = seen().top;
            page("pointerup", {pointerType: "mouse"});
            const released = seen().top;
            wait(400);
            console.log(JSON.stringify({held, released, after: seen()}));
        """)

        assert found["held"] == 1600 and found["released"] == 1600
        assert found["after"]["top"] == 2200 and found["after"]["docked"] is True

    def test_a_release_the_page_was_not_told_of_is_the_next_move_with_no_button(self):
        """A scroll bar can keep the mouse to itself, a button can be let go
        outside the window: the press must not hold the transcript for ever."""
        found = docking("""
            fire("pointerdown", {pointerType: "mouse"});
            page("pointermove", {pointerType: "mouse", buttons: 1});
            wait(400);
            arrive(2600);
            const stillDown = seen().top;
            page("pointermove", {pointerType: "mouse", buttons: 0});
            wait(400);
            const moved = seen().top;
            fire("pointerdown", {pointerType: "pen"});
            page("blur", {});
            wait(400);
            arrive(3000);
            const blurred = seen().top;
            fire("pointerdown", {pointerType: "mouse"});
            page("pointercancel", {pointerType: "mouse"});
            wait(400);
            arrive(3400);
            console.log(JSON.stringify({stillDown, moved, blurred, cancelled: seen().top}));
        """)

        assert found == {"stillDown": 1600, "moved": 2200, "blurred": 2600, "cancelled": 3000}

    def test_jump_to_latest_and_another_thread_drop_a_press_still_down(self):
        """A press the page never heard let go of must not hold the transcript
        past the reader asking for the latest, or past another thread."""
        found = docking("""
            fire("pointerdown", {pointerType: "mouse"});
            (jump().handlers.click || []).forEach((fn) => fn({}));
            arrive(2600);
            const jumped = seen().top;
            fire("pointerdown", {pointerType: "mouse"});
            thread = "thread-b";
            arrive(3000);
            console.log(JSON.stringify({jumped, opened: seen().top}));
        """, setup="""
            let thread = "thread-a";
            marker.getAttribute = (k) => (k === "data-mc-key" ? thread + ":0123456789ab" : null);
        """)

        assert found == {"jumped": 2200, "opened": 2600}

    def test_a_finger_holds_only_while_it_is_heard(self):
        """A finger's press is no mouse's: its scroll comes as a stream of
        moves, each heard again, and a finger resting on the glass does not
        keep the latest reply off the screen."""
        found = docking("""
            fire("pointerdown", {pointerType: "touch"});
            touch("touchstart", [300]);
            wait(400);
            arrive(2600);
            console.log(JSON.stringify(seen()));
        """)

        assert found["top"] == 2200 and found["docked"] is True

    def test_a_key_that_reads_back_with_nothing_focused_holds_it(self):
        """With nothing focused the browser scrolls the box last pressed, and
        the key goes to the page rather than to the transcript: a keyboard's
        or a remote's d-pad."""
        found = docking("""
            page("keydown", {key: "ArrowUp", target: undefined});
            arrive(2600);
            const held = seen();
            scrollTo(1000);
            const read = seen();
            wait(400);
            toLatest();
            page("keydown", {key: "ArrowUp", target: {tagName: "TEXTAREA"}});
            page("keydown", {key: "PageUp", target: bubbles});
            arrive(3000);
            console.log(JSON.stringify({held, read, typed: seen()}));
        """, setup="""
            const toLatest = () => (jump().handlers.click || []).forEach((fn) => fn({}));
        """)

        assert found["held"]["top"] == 1600
        assert found["read"]["docked"] is False and found["read"]["top"] == 1000
        assert found["typed"]["top"] == 2600, "typed, or pressed on the transcript itself"

    def test_a_scroll_down_to_the_end_docks_whoever_made_it(self):
        """A scroll bar in a browser that tells the page nothing of the press,
        a search that went to the last word: there is nothing to lose by
        following from the end."""
        found = docking("""
            wheel(-120);
            scrollTo(900);
            wait(400);
            const reading = seen().docked;
            scrollTo(1300);
            const lower = seen().docked;
            scrollTo(1600);
            const there = seen();
            arrive(2600);
            console.log(JSON.stringify({reading, lower, there, after: seen().top}));
        """)

        assert found["reading"] is False and found["lower"] is False
        assert found["there"]["docked"] is True and found["there"]["hidden"] is True
        assert found["after"] == 2200

    def test_ctrl_and_the_wheel_zoom_and_hold_nothing(self):
        """A touchpad's pinch arrives as a wheel with Ctrl held: the page
        zooms, the transcript does not scroll, and the next reply is followed
        at once."""
        found = docking("""
            wheel(-120, {ctrlKey: true});
            arrive(2600);
            const zoomed = seen();
            wheel(-120, {metaKey: true});
            arrive(3000);
            console.log(JSON.stringify({zoomed, again: seen()}));
        """)

        assert found["zoomed"]["docked"] is True and found["zoomed"]["top"] == 2200
        assert found["again"]["top"] == 2600

    def test_a_tap_that_trembles_is_not_a_scroll(self):
        """A finger trembles a few pixels in a tap; the old rule took four of
        them down the glass for leaving, and the reader was undocked by a tap
        on a message."""
        found = docking("""
            touch("touchstart", [300]);
            touch("touchmove", [306]);
            touch("touchmove", [309]);
            touch("touchend", []);
            const tapped = seen();
            arrive(2600);
            const during = seen();
            wait(400);
            console.log(JSON.stringify({tapped, during, after: seen()}));
        """)

        assert found["tapped"]["docked"] is True and found["tapped"]["hidden"] is True
        assert found["during"]["top"] == 1600, "nothing is followed while the hand is on it"
        assert found["after"] == {"top": 2200, "end": 2200, "docked": True, "hidden": True,
                                  "anchoring": "none"}

    def test_two_fingers_are_a_pinch(self):
        found = docking("""
            touch("touchstart", [300, 500]);
            touch("touchmove", [340, 460]);
            touch("touchmove", [380, 420]);
            touch("touchend", []);
            wait(400);
            arrive(2600);
            console.log(JSON.stringify(seen()));
        """)

        assert found["docked"] is True and found["top"] == 2200

    def test_a_finger_that_scrolls_undocks_and_a_reply_meanwhile_waits(self):
        found = docking("""
            touch("touchstart", [300]);
            touch("touchmove", [340]);
            arrive(2600);                    // before the scroll the finger makes
            const before = seen();
            scrollTo(1560);
            touch("touchend", []);
            wait(400);
            arrive(3000);
            console.log(JSON.stringify({before, after: seen()}));
        """)

        assert found["before"]["top"] == 1600 and found["before"]["docked"] is True
        assert found["after"]["docked"] is False
        assert found["after"]["top"] == 1560
        assert found["after"]["hidden"] is False

    def test_the_hand_let_go_puts_the_latest_on_screen_by_itself(self):
        """A reply that landed while the hand was on the transcript, and no
        other after it: the end is caught up with when the hand lets go, not
        at the next reply."""
        found = docking("""
            wheel(-3);
            arrive(2600);
            const held = seen();
            wait(350);
            console.log(JSON.stringify({held, settled: seen()}));
        """)

        assert found["held"]["top"] == 1600
        assert found["settled"]["top"] == 2200 and found["settled"]["docked"] is True

    def test_scrolls_the_hand_makes_keep_it_held(self):
        found = docking("""
            wheel(-120);
            wait(200);
            scrollTo(1500);
            wait(200);
            scrollTo(1600);                  // back down to the end: docked again
            wait(200);
            arrive(2600);
            const still = seen();
            wait(200);
            console.log(JSON.stringify({still, after: seen()}));
        """)

        assert found["still"]["top"] == 1600, "the hand was heard 200 ms ago"
        assert found["after"]["top"] == 2200

    def test_a_press_on_the_transcript_holds_it(self):
        """A press on its scroll bar comes before the drag."""
        found = docking("""
            fire("pointerdown", {});
            arrive(2600);
            const pressed = seen();
            scrollTo(1200);
            console.log(JSON.stringify({pressed, dragged: seen()}));
        """)

        assert found["pressed"]["top"] == 1600
        assert found["dragged"]["docked"] is False

    def test_a_key_that_reads_back_holds_it_and_typing_does_not(self):
        found = docking("""
            const field = {tagName: "TEXTAREA"};
            key("ArrowUp", field);
            arrive(2600);
            const typed = seen();
            key("ArrowUp", undefined, {ctrlKey: true});
            arrive(2800);
            const chord = seen();
            key("PageUp");
            arrive(3000);
            console.log(JSON.stringify({typed, chord, read: seen()}));
        """)

        assert found["typed"]["top"] == 2200
        assert found["chord"]["top"] == 2400
        assert found["read"]["top"] == 2400, "held for the scroll the key makes"

    def test_every_change_of_size_puts_a_docked_reader_at_the_end(self):
        """Not only the holder's: the scroller's own box, and what it holds --
        a picture or a formula that grows changes no node the MutationObserver
        hears."""
        found = docking("""
            const watched = [observed.has(holder), observed.has(bubbles), observed.has(content)];
            box.height = 2300;               // a picture arrived in a message
            resize();
            const grown = seen();
            box.client = 300;                // the composer grew a line
            resize();
            console.log(JSON.stringify({watched, grown, shrunk: seen()}));
        """)

        assert found["watched"] == [True, True, True]
        assert found["grown"]["top"] == 1900
        assert found["shrunk"]["top"] == 2000

    def test_no_scroll_anchoring_while_docked(self):
        """The browser's anchoring moves the scroll when content above the fold
        changes -- the move that read as the reader leaving. Docked it is off;
        reading it is the browser's again."""
        found = docking("""
            const docked = seen().anchoring;
            wheel(-120);
            scrollTo(900);
            const reading = seen().anchoring;
            scrollTo(1600);
            console.log(JSON.stringify({docked, reading, back: seen().anchoring}));
        """)

        assert found == {"docked": "none", "reading": "", "back": "none"}

    def test_jump_to_latest_is_not_held_back_by_the_hand(self):
        found = docking("""
            wheel(-120);
            scrollTo(900);
            (jump().handlers.click || []).forEach((fn) => fn({}));
            arrive(2600);
            console.log(JSON.stringify(seen()));
        """)

        assert found["top"] == 2200 and found["docked"] is True

    def test_a_finger_set_down_holds_before_it_moves(self):
        found = docking("""
            touch("touchstart", [300]);
            arrive(2600);
            console.log(JSON.stringify(seen()));
        """)

        assert found["top"] == 1600

    def test_a_finger_that_keeps_moving_keeps_holding(self):
        """A slow drag: each move is the hand heard again."""
        found = docking("""
            touch("touchstart", [300]);
            wait(250);
            touch("touchmove", [302]);
            wait(250);
            arrive(2600);
            console.log(JSON.stringify(seen()));
        """)

        assert found["top"] == 1600

    def test_a_finger_pushing_up_at_the_end_docks_and_a_second_finger_does_not(self):
        """Undocked and at the end once the box grew to meet the reader. A
        move that lists a second finger -- one set down outside the
        transcript, its touches in no order -- is no push."""
        found = docking("""
            wheel(-10);
            scrollTo(1590);
            wait(400);
            box.client = 410;                // the end comes to the reader
            const undocked = seen().docked;
            touch("touchstart", [300]);
            touch("touchmove", [280, 600]);
            const two = seen().docked;
            touch("touchmove", [290]);
            console.log(JSON.stringify({undocked, two, pushed: seen().docked}));
        """)

        assert found == {"undocked": False, "two": False, "pushed": True}

    def test_a_re_render_that_collapses_it_under_the_hand_is_still_put_back(self):
        """A full re-render empties the list for an instant and the scroll is
        clamped to the top; with the hand on the transcript nothing is
        followed, but that is not the reader's doing either."""
        found = docking("""
            wheel(-3);
            box.top = 0;
            arrive(2000);
            console.log(JSON.stringify(seen()));
        """)

        assert found["top"] == 1600

    def test_after_a_reply_is_followed_the_readers_next_scroll_is_theirs(self):
        """The follow writes down the content it moved in, so the reader's next
        scroll is read against where it was put."""
        found = docking("""
            arrive(2600);
            wheel(-120);
            scrollTo(900);
            console.log(JSON.stringify(seen()));
        """)

        assert found["docked"] is False and found["top"] == 900

    def test_a_hand_heard_again_while_waiting_is_let_go_of_when_it_last_stopped(self):
        """The hold's one timer runs out while the hand is still being heard:
        it waits again for what is left, rather than forgetting the end."""
        found = docking("""
            wheel(-120);                     // the hand, and its timer
            wait(200);
            fire("pointerdown", {pointerType: "touch"});   // heard again while the timer waits
            wait(150);                       // the first timer runs out
            arrive(2600);
            const held = seen().top;
            wait(200);
            console.log(JSON.stringify({held, after: seen().top}));
        """)

        assert found == {"held": 1600, "after": 2200}

    def test_messages_drawn_again_are_observed_again(self):
        """Gradio can draw the scroller's contents anew: the new box is the one
        whose size says where the end is."""
        found = docking("""
            const again = {tagName: "DIV", name: "the messages, drawn again"};
            bubbles.children = [again];
            arrive(2600);
            console.log(JSON.stringify({again: observed.has(again), old: observed.has(content)}));
        """)

        assert found == {"again": True, "old": False}
