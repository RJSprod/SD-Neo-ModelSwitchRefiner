"""A picture shows before anything is asked of the browser (docs/28 §130).

2026-12-29, the user's log: a picture the page had already took 3.1 to 3.6 s to show, all of
it in the page, where asking for the browser's full screen stood between the press and the
picture. It shows over the page at once now; ⛶ asks for the browser's, and is remembered.
"""
from __future__ import annotations

import pytest

from test_plus_fast_switch_page import REST
from test_plus_page import browser, page  # noqa: F401
from test_plus_versions_page import VIEWER, centre_of, double_tap, run, shown

WHOLE = f"{VIEWER}.shadowRoot.querySelector('.whole')"
KEPT = "Object.entries(localStorage).filter(([name]) => /plus-viewer-whole/.test(name)).map((one) => one[1])"


@pytest.fixture()
def room(page):
    page.evaluate("localStorage.clear()")
    page.evaluate("""() => { window.asks = []; let frames = 0; let shownAt = null;
        const beat = () => { frames += 1; requestAnimationFrame(beat); };
        requestAnimationFrame(beat);
        new MutationObserver(() => { shownAt = document.querySelector('.mc-plus-viewer') ? frames : null; })
            .observe(document.body, {childList: true});
        const own = Element.prototype.requestFullscreen;
        Element.prototype.requestFullscreen = function (options) {
            const media = this.shadowRoot && this.shadowRoot.querySelector('.media');
            // With its picture in it, and a frame drawn since it came.
            asks.push(!!(media && media.getAttribute('src')) && shownAt !== null && frames > shownAt);
            if (window.refuse) return Promise.reject(new Error("refused"));
            return own.call(this, options); }; }""")
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.wait_for_function("!!$('.job-out img[src]')")
    yield page
    page.evaluate("localStorage.clear()")


def opened(page):
    spot = centre_of(page, ".job-frame")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && !!{VIEWER}.shadowRoot.querySelector('.media[src]')")


def press(page):
    spot = page.evaluate(f"""() => {{ const r = {WHOLE}.getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}""")
    page.mouse.click(spot["x"], spot["y"])


def left(page):
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER} && !document.fullscreenElement")


def test_a_picture_covers_the_window_with_nothing_asked_of_the_browser_or_done_to_the_page(room):
    before = room.evaluate(REST)
    opened(room)
    room.wait_for_timeout(300)
    assert room.evaluate("asks") == []
    assert room.evaluate(f"""() => {{ const r = {VIEWER}.getBoundingClientRect();
        return r.width === innerWidth && r.height === innerHeight; }}""") is True
    assert [row for row in room.evaluate(REST) if row[0]] == [row for row in before if row[0]]
    left(room)


def test_the_corners_press_takes_the_whole_screen_and_gives_it_back_with_the_picture_still_there(room):
    opened(room)
    assert room.evaluate(f"[{WHOLE}.hidden, {WHOLE}.getAttribute('aria-pressed')]") == [False, "false"]
    press(room)
    room.wait_for_function(f"document.fullscreenElement === {VIEWER} && {WHOLE}.getAttribute('aria-pressed') === 'true'")
    assert room.evaluate(KEPT) == ["on"]
    press(room)
    room.wait_for_function(f"!document.fullscreenElement && {WHOLE}.getAttribute('aria-pressed') === 'false'")
    room.wait_for_timeout(400)
    assert room.evaluate(f"!!{VIEWER}") is True, "it stays, in the window"
    assert room.evaluate(KEPT) == ["off"]
    assert not any("content-visibility" in row[2] for row in room.evaluate(REST)), "the page rests no longer"
    # And the browser's again: its Escape then leaves the view, as it did.
    press(room)
    room.wait_for_function(f"document.fullscreenElement === {VIEWER} && {WHOLE}.getAttribute('aria-pressed') === 'true'")
    room.evaluate("document.exitFullscreen()")
    room.wait_for_function(f"!{VIEWER}")


def test_the_choice_is_kept_and_the_picture_is_drawn_first(room):
    opened(room)
    press(room)
    room.wait_for_function(f"document.fullscreenElement === {VIEWER}")
    left(room)
    room.wait_for_timeout(100)
    room.evaluate("asks.length = 0")
    opened(room)
    room.wait_for_function(f"document.fullscreenElement === {VIEWER}")
    assert room.evaluate("asks") == [True], "asked once, with the picture there already"
    left(room)


def test_a_full_screen_the_browser_refuses_leaves_the_page_as_it_was(room):
    room.evaluate("window.refuse = true")
    opened(room)
    press(room)
    room.wait_for_timeout(200)
    assert room.evaluate("asks.length") == 1
    assert not any("content-visibility" in row[2] for row in room.evaluate(REST))
    assert room.evaluate(f"!!{VIEWER}") is True


def test_the_pages_own_full_screen_ending_ends_the_view_over_it(room):
    """Escape in focus mode: the browser's, so the view hears of it only as the page's full
    screen going."""
    room.evaluate("""() => { const press = document.createElement('button'); press.id = 'whole';
        press.style.cssText = 'position: fixed; left: 0; bottom: 0; width: 60px; height: 30px;';
        press.addEventListener('click', () => document.documentElement.requestFullscreen());
        document.body.appendChild(press); }""")
    room.click("#whole")
    room.wait_for_function("document.fullscreenElement === document.documentElement")
    opened(room)
    room.evaluate("document.exitFullscreen()")
    room.wait_for_function(f"!{VIEWER}")
