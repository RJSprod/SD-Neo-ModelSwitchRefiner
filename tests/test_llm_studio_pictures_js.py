"""LLM Studio's line about the pictures the next message carries, executed under node.

Python says in a few quiet words in the composer's tools row which of the
thread's earlier pictures go with the next message
(``mc_llm_chat_panel._pictures_strip``), where a strip of their thumbnails with
a cross stood over the composer (2026-12-07: "Images that are previous in the
conversation dont need that wide strip line. Maybe a very subtle hint somewhere
that says "All previous images included""). The line is outside the
Conversation pop-up, so ``javascript/llm_studio.js`` hears a press on it on the
document and opens the pop-up at its top, the pictures' card in view -- where
the choice is, and Stop showing -- and does nothing else. The card is kept in
view while Gradio draws the screen's cards and answers the press, which pushed
a card scrolled to once back out of view on a real Gradio 4.40 page: for six
seconds, before the browser paints whenever the screen changes size, unless the
reader takes the pop-up's scroll or it closes.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from test_llm_studio_context_js import PAGE, SCRIPT

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")

# The document's listeners recorded, before the script wires them.
RECORDING = """
const documentListeners = {};
document.addEventListener = (type, fn) => (documentListeners[type] ||= []).push(fn);
globalThis.window = globalThis;
"""

# The line as Gradio draws Python's HTML: the block, the prose inside it, and
# the hint's button with its glyph, its words and its count; the pop-up's
# pictures card; the hidden button the pop-up's Stop showing presses; and a
# button elsewhere on the page naming that same hidden button.
LINE = """
const line = page.appendChild(make("div", "mc-llm-chat-pictures"));
const prose = line.appendChild(make("div"));
const hint = prose.appendChild(make("button"));
hint.className = "mc-llm-pictures-hint";
const glyph = hint.appendChild(make("svg"));
const words = hint.appendChild(make("span"));
words.className = "mc-llm-pictures-words";
const count = hint.appendChild(make("span"));
count.className = "mc-llm-pictures-count";
const card = page.appendChild(make("div", "mc-llm-chat-pictures-choice"));
let looks = 0;
const rects = card.getClientRects.bind(card);
card.getClientRects = () => { looks += 1; return rects(); };
// The pop-up 400 pixels tall at y 100, its content 1200; the card 120 tall,
// 900 pixels down that content, so its foot meets the pop-up's at 620.
const geometry = {cardAt: 900, cardHeight: 120};
let scroll = 0;
Object.defineProperty(sheet, "scrollTop", {configurable: true, get: () => scroll,
                                           set: (value) => { scroll = value; }});
sheet.clientHeight = 400;
sheet.scrollHeight = 1200;
sheet.getBoundingClientRect = () => ({top: 100, bottom: 500, height: 400});
card.getBoundingClientRect = () => {
    const top = 100 + geometry.cardAt - scroll;
    return {top, bottom: top + geometry.cardHeight, height: geometry.cardHeight};
};
// Generation's controls drawn above the card: it and the content move down.
const drawnAbove = (pixels) => { geometry.cardAt += pixels; sheet.scrollHeight += pixels; };
const take = (type) => (sheet.listeners[type] || []).forEach((fn) => fn({type}));
sheet.removeEventListener = (type, fn) => {
    sheet.listeners[type] = (sheet.listeners[type] || []).filter((one) => one !== fn);
};
const listening = () => ["wheel", "touchstart", "pointerdown", "keydown"]
    .filter((type) => (sheet.listeners[type] || []).length);
// The pop-up's top screen, and a ResizeObserver whose callbacks run when a
// scenario says the screen changed size -- before the next look, as a real one
// runs before the browser paints.
const topScreen = sheet.appendChild(make("div", "mc-llm-chat-screen-top"));
const resizeWatchers = [];
globalThis.ResizeObserver = function (callback) {
    const watcher = {callback, targets: [], live: true};
    this.observe = (target) => watcher.targets.push(target);
    this.disconnect = () => { watcher.live = false; };
    resizeWatchers.push(watcher);
};
const resized = () => resizeWatchers
    .filter((watcher) => watcher.live && watcher.targets.includes(topScreen))
    .forEach((watcher) => watcher.callback([{target: topScreen}]));
const rounds = (count) => { for (let round = 0; round < count; round += 1) flush(); };
const unseeHolder = page.appendChild(make("div", "mc-llm-chat-pictures-unsee"));
const unsee = unseeHolder.appendChild(make("button"));
const elsewhere = page.appendChild(make("button"));
elsewhere.setAttribute("data-mc-press", "mc-llm-chat-pictures-unsee");
const parts = {line, prose, hint, glyph, words, count, elsewhere};
for (const node of Object.values(parts)) {
    node.closest = (selector) => {
        let at = node;
        while (at) {
            if (selector === "button" && at.tagName === "BUTTON") return at;
            if (selector === "[data-mc-press]" && at.hasAttribute("data-mc-press")) return at;
            at = at.parentElement;
        }
        return null;
    };
}
const tap = (target) => {
    let prevented = 0;
    (documentListeners.click || []).forEach((fn) => fn({target,
                                                         preventDefault() { prevented += 1; }}));
    return prevented;
};
const settled = () => { for (let round = 0; round < 3; round += 1) flush(); };
"""


def page(scenario: str):
    harness = (PAGE.replace("globalThis.window = globalThis;", RECORDING, 1)
               .replace("SOURCE", SCRIPT.read_text())
               .replace("READING_TEXT", json.dumps("4,401 / 8,192"))
               .replace("READING_STATE", json.dumps("ok"))
               .replace("SCENARIO", LINE + scenario))
    result = subprocess.run(["node", "--input-type=module"], input=harness,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


class TestAPressOnTheHint:
    def test_opens_the_pop_up_at_its_top_and_presses_nothing_else(self):
        found = page("""
            flush();
            const prevented = tap(hint);
            settled();
            console.log(JSON.stringify(Object.assign(
                {chip: chip.clicks, unsee: unsee.clicks, prevented}, where())));
        """)

        assert found == {"chip": 1, "unsee": 0, "prevented": 1, "screen": "top",
                         "title": "Conversation", "back": "‹ Chat"}

    @pytest.mark.parametrize("part", ["glyph", "words", "count"])
    def test_a_press_on_what_is_inside_it_is_its_press(self, part):
        found = page(f"""
            flush();
            tap(parts[{json.dumps(part)}]);
            settled();
            console.log(JSON.stringify({{chip: chip.clicks, screen: where().screen}}));
        """)

        assert found == {"chip": 1, "screen": "top"}

    def test_with_the_pop_up_open_it_only_steps_back_to_the_top(self):
        """Opened at its Context screen by the meter, the pop-up is stepped to
        its top; its chip is not pressed again, which would close it."""
        found = page("""
            flush();
            shown().click();
            settled();
            const before = Object.assign({chip: chip.clicks}, where());
            tap(hint);
            settled();
            console.log(JSON.stringify({before: before.screen, chip: chip.clicks - before.chip,
                                        screen: where().screen, back: where().back}));
        """)

        assert found == {"before": "context", "chip": 0, "screen": "top", "back": "‹ Chat"}

    def test_the_pictures_card_is_brought_into_view_by_the_smallest_move(self):
        found = page("""
            flush();
            tap(hint);
            rounds(8);
            console.log(JSON.stringify({scroll: sheet.scrollTop}));
        """)

        assert found == {"scroll": 620}

    def test_a_card_not_drawn_yet_is_waited_for(self):
        """Gradio draws the pop-up's screen after the press; the card is
        looked for again until it is there."""
        found = page("""
            flush();
            card.shown = false;
            tap(hint);
            settled();
            const early = sheet.scrollTop;
            card.shown = true;
            rounds(8);
            console.log(JSON.stringify({early, late: sheet.scrollTop}));
        """)

        assert found == {"early": 0, "late": 620}

    def test_a_card_that_never_shows_is_given_up(self):
        found = page("""
            flush();
            card.shown = false;
            tap(hint);
            rounds(60);
            const after = looks;
            rounds(60);
            console.log(JSON.stringify({scroll: sheet.scrollTop, looked: after > 1,
                                        again: looks - after}));
        """)

        assert found == {"scroll": 0, "looked": True, "again": 0}


class TestTheCardIsKeptInViewWhileThePopUpIsDrawn:
    def test_a_card_pushed_out_by_what_is_drawn_above_it_is_brought_back(self):
        """What the live check saw: the card shown, then Generation's controls
        drawn above it and the card under the pop-up's foot."""
        found = page("""
            flush();
            tap(hint);
            rounds(2);
            const first = sheet.scrollTop;
            drawnAbove(400);
            rounds(8);
            console.log(JSON.stringify({first, then: sheet.scrollTop}));
        """)

        assert found == {"first": 620, "then": 1020}

    def test_an_answer_that_lands_seconds_later_is_still_followed(self):
        """The live check's failure: the screen drawn shorter by an answer
        that came after the pop-up had kept its size for a while, the scroll
        clamped under the card. Quiet is no sign the pop-up is drawn."""
        found = page("""
            flush();
            tap(hint);
            rounds(30);
            drawnAbove(-60);
            scroll = 336;
            rounds(3);
            console.log(JSON.stringify({scroll: sheet.scrollTop}));
        """)

        assert found == {"scroll": 560}

    def test_it_watches_six_seconds_of_looks_and_no_longer(self):
        found = page("""
            flush();
            tap(hint);
            rounds(80);
            const looked = looks;
            drawnAbove(400);
            rounds(20);
            console.log(JSON.stringify({looked, again: looks - looked, scroll: sheet.scrollTop}));
        """)

        assert found == {"looked": 60, "again": 0, "scroll": 620}

    def test_a_change_of_the_screens_size_is_followed_before_the_next_look(self):
        """A ResizeObserver's callback runs before the browser paints, so the
        card is never drawn out of view between two looks."""
        found = page("""
            flush();
            tap(hint);
            flush();
            const first = sheet.scrollTop;
            drawnAbove(400);
            resized();
            const before = sheet.scrollTop;
            console.log(JSON.stringify({first, before}));
        """)

        assert found == {"first": 620, "before": 1020}

    def test_a_pop_up_that_opens_late_is_waited_for_not_taken_as_closed(self):
        """Gradio may draw the pop-up a round trip after the chip's press: a
        pop-up not open yet is not one that was closed."""
        found = page("""
            flush();
            tap(hint);
            sheet.shown = false;
            rounds(3);
            const early = sheet.scrollTop;
            sheet.shown = true;
            rounds(3);
            console.log(JSON.stringify({early, late: sheet.scrollTop, listening: listening()}));
        """)

        assert found == {"early": 0, "late": 620,
                         "listening": ["wheel", "touchstart", "pointerdown", "keydown"]}

    @pytest.mark.parametrize("gone", ["closed", "another screen"])
    def test_a_pop_up_closed_or_moved_on_ends_the_watch(self, gone):
        """Closed, or taken to another screen -- here by the meter, which is
        outside the pop-up and so no reader's press in it."""
        found = page(f"""
            flush();
            tap(hint);
            rounds(2);
            if ({json.dumps(gone)} === "closed") sheet.shown = false;
            else shown().click();
            flush();
            const left = {{scroll: sheet.scrollTop, screen: where().screen}};
            sheet.shown = true;
            drawnAbove(400);
            resized();
            rounds(8);
            console.log(JSON.stringify({{left, scroll: sheet.scrollTop, listening: listening()}}));
        """)

        assert found["left"]["screen"] == ("top" if gone == "closed" else "context")
        assert found["scroll"] == found["left"]["scroll"]
        assert found["listening"] == []

    def test_a_pop_up_still_growing_is_followed_until_it_stops(self):
        found = page("""
            flush();
            tap(hint);
            const seen = [];
            for (let round = 0; round < 5; round += 1) {
                flush();
                seen.push(sheet.scrollTop);
                drawnAbove(50);
            }
            rounds(8);
            console.log(JSON.stringify({seen, last: sheet.scrollTop}));
        """)

        assert found == {"seen": [620, 670, 720, 770, 820], "last": 870}

    @pytest.mark.parametrize("taken", ["wheel", "touchstart", "pointerdown", "keydown"])
    def test_the_scroll_is_the_readers_once_they_take_it(self, taken):
        found = page(f"""
            flush();
            tap(hint);
            flush();
            take({json.dumps(taken)});
            const after = looks;
            drawnAbove(400);
            rounds(8);
            console.log(JSON.stringify({{scroll: sheet.scrollTop, again: looks - after}}));
        """)

        assert found == {"scroll": 620, "again": 0}

    def test_a_pop_up_still_drawn_below_the_card_is_watched_until_it_stops(self):
        """The card in view the whole time, the pop-up growing under it: not
        drawn yet, so a card pushed out after that is still brought back."""
        found = page("""
            flush();
            tap(hint);
            flush();
            for (let round = 0; round < 4; round += 1) {
                sheet.scrollHeight += 100;
                flush();
            }
            drawnAbove(400);
            rounds(8);
            console.log(JSON.stringify({scroll: sheet.scrollTop}));
        """)

        assert found == {"scroll": 1020}

    @pytest.mark.parametrize("ending", ["its time", "given up", "taken", "closed"])
    def test_once_it_stops_looking_it_stops_listening(self, ending):
        found = page(f"""
            flush();
            if ({json.dumps(ending)} === "given up") card.shown = false;
            tap(hint);
            const during = listening();
            flush();
            if ({json.dumps(ending)} === "taken") take("wheel");
            if ({json.dumps(ending)} === "closed") sheet.shown = false;
            rounds(70);
            drawnAbove(400);
            sheet.shown = true;
            resized();
            console.log(JSON.stringify({{during, after: listening(),
                                         watched: resizeWatchers.filter((w) => w.live).length}}));
        """)

        assert found == {"during": ["wheel", "touchstart", "pointerdown", "keydown"],
                         "after": [], "watched": 0}

    def test_a_second_press_ends_the_first_look(self):
        """Pressed twice, one look follows the pop-up, not two."""
        found = page("""
            flush();
            tap(hint);
            tap(hint);
            const before = looks;
            flush();
            console.log(JSON.stringify({looks: looks - before}));
        """)

        assert found == {"looks": 1}


class TestWhatIsNotTheHints:
    def test_a_press_on_the_line_beside_its_button_does_nothing(self):
        found = page("""
            flush();
            const prevented = tap(prose);
            settled();
            console.log(JSON.stringify({chip: chip.clicks, prevented, scroll: sheet.scrollTop}));
        """)

        assert found == {"chip": 0, "prevented": 0, "scroll": 0}

    def test_a_press_outside_the_line_is_not_the_line_s(self):
        """A `data-mc-press` elsewhere on the page is the pop-up's to hear, not this."""
        found = page("""
            flush();
            tap(elsewhere);
            settled();
            console.log(JSON.stringify({chip: chip.clicks, unsee: unsee.clicks,
                                        scroll: sheet.scrollTop}));
        """)

        assert found == {"chip": 0, "unsee": 0, "scroll": 0}

    def test_it_is_heard_once_however_often_the_tab_is_wired(self):
        """Counted by what each hearing does to the press, which every hearing
        takes: a second hearing finds the pop-up already open and would press
        nothing a count of the chip could show, and its look would end the
        first."""
        found = page("""
            loaded.forEach((fn) => fn());
            loaded.forEach((fn) => fn());
            flush();
            const prevented = tap(hint);
            settled();
            console.log(JSON.stringify({chip: chip.clicks, prevented}));
        """)

        assert found == {"chip": 1, "prevented": 1}
