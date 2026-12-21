"""The full-screen view's five zones over a picture, as the Gallery Quadrant's over Forge's
gallery (docs/28 §92).

The user, 2026-12-21: "when I'm in full screen media view of images and video from
gallery, I want the gallery buttons there, so bottom row are activation area for navigate
left and right through gallery. Our two save buttons on top, with the middle top row should
return to conversation view. Basically the same transparent button overlay as text to
image tab!"; then "don't apply the gallery tap areas to videos. Ohh, and swipe should still
work, swiper left and right on a gallery, I would like that gesture to not trigger the
buttons"; and later the same day "do not render those semi transparent overlay when I tap
a tap area in full screen gallery" and "give the conversation + full screen gallery some
scroll wheel zoom support when in full screen" (docs/28 §92.1, §92.2); and "every time I'm
in full screen, the button should be in full screen. There should be no ability to drag a
smaller touch area" (docs/28 §95); and "add the tap and drag to zoom in and out to the full
screen media gallery. So single tap and follow by a drag up or down. the length of drag is
the zoom amount. Down is zoom in, up is zoom out" (docs/28 §100).

The room is drawn as ``test_plus_page`` draws it, with Forge's settings as
``test_plus_versions_page`` declares them.
"""
from __future__ import annotations

import math
from pathlib import Path

from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import CLIP, OUT, VIEWER, double_tap, run, with_forge

TEXT = ('<macro name="krea.cat">A cat</macro><macro name="krea.cat">A dog</macro>'
        '<macro name="ltx.move">It runs</macro>')
VIDEO = {"kind": "video", "number": 3, "type": "webm", "width": 160, "height": 120, "url": OUT.format("j6")}


def rows():
    found = reply_with(TEXT, ["j1", "j5", "j6"])
    found[0] = dict(found[0], plus_picture=7, attachment={"url": "/pic/7", "available": True, "name": "@image.7"})
    return found


def drawn(page, destination="Your browser's downloads", video=True):
    with_forge(page, destination)
    page.add_script_tag(content=CLIP)
    if video:
        page.evaluate("makeClip(1500)")
        page.evaluate("""() => { const own = fake.picture;
            fake.picture = (address) => address.indexOf('/output/j6/') !== -1
                ? (calls.push(['picture', address]), Promise.resolve(window.clip)) : own(address); }""")
    jobs = {"j1": run("j1", 1), "j5": run("j5", 2, call="j5")}
    if video:
        jobs["j6"] = job(id="j6", call="j6", macro="ltx.move", kind="video", seq=3, outputs=[VIDEO])
    page.evaluate("openPlus()")
    # Short enough for three across: every tile there to be opened (docs/28 §97).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": jobs}, rows()])
    settle(page, 200)
    page.wait_for_function("$$('.strip-item img[src]').length >= 2")


def open_on(page, run_id):
    spot = page.evaluate("""(id) => { const r = $(`.strip-item[data-run="${id}"] img`).getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""", run_id)
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 60)


def state(page):
    return page.evaluate(f"""() => {{ const host = {VIEWER}; if (!host) return null;
        const root = host.shadowRoot; const zones = root.querySelector('.zones');
        const shows = (node) => !!node && getComputedStyle(node).display !== 'none' && !node.hidden;
        return {{count: root.querySelector('.count').textContent,
                kind: root.querySelector('.viewer').dataset.kind,
                zones: shows(zones), hint: zones.classList.contains('hint'),
                extra: [...zones.children].filter((node) => !node.classList.contains('zone')).length,
                words: [...root.querySelectorAll('.zone')].map((cell) => cell.textContent),
                painted: [...root.querySelectorAll('.zone')].filter((cell) =>
                    getComputedStyle(cell).backgroundColor !== 'rgba(0, 0, 0, 0)'
                    || [...cell.classList].some((name) => name !== 'zone' && !name.startsWith('z-')))
                    .map((cell) => cell.dataset.zone),
                moves: shows(root.querySelector('.move.next')), close: shows(root.querySelector('.close')),
                toast: (root.querySelector('.toast:not([hidden])') || {{}}).textContent || ''}}; }}""")


def zone_spot(page, zone):
    """The middle of a zone: the top half in thirds, the bottom in halves, of the view."""
    return page.evaluate(f"""(zone) => {{ const root = {VIEWER}.shadowRoot;
        const r = root.querySelector('.z-' + zone).getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}""", zone)


# How long a single tap waits for a second before it is its zone's (DOUBLE_TAP_MS, 300),
# and a little more.
PAST_DOUBLE_MS = 400


def tap_zone(page, zone):
    """One tap on a zone, then past the double-tap window, so it has acted."""
    spot = zone_spot(page, zone)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_timeout(PAST_DOUBLE_MS)
    settle(page, 60)


def test_a_picture_shows_the_five_zones_their_words_for_a_moment_and_no_buttons_of_its_own(page):
    drawn(page)
    open_on(page, "j1")
    found = state(page)
    assert (found["kind"], found["zones"], found["hint"]) == ("image", True, True)
    assert found["words"] == ["⬇ Download", "✕ Back", "💾 Save", "◀ Previous", "Next ▶"]
    # The zones stand in for ‹ › and the ✕; where it is among them still shows.
    assert (found["moves"], found["close"], found["count"]) == (False, False, "2 of 4")
    page.wait_for_timeout(600)
    assert state(page)["hint"] is False


def test_the_bottom_zones_move_and_stop_at_either_end(page):
    drawn(page)
    open_on(page, "j1")
    tap_zone(page, "br")
    found = state(page)
    assert (found["count"], found["painted"]) == ("3 of 4", [])
    tap_zone(page, "bl")
    tap_zone(page, "bl")
    assert state(page)["count"] == "1 of 4"
    # Past the first, nothing: no move, and nothing drawn over the zone.
    tap_zone(page, "bl")
    found = state(page)
    assert (found["count"], found["painted"], found["toast"]) == ("1 of 4", [], "")


def test_a_zone_waits_for_a_pause_and_a_double_tap_leaves(page):
    # 2026-12-21: "double tap action should be short enough that if I tap once and wait,
    # than a single tap goes through to gallery buttons, but a double tap exits back to
    # Conversation view".
    drawn(page)
    open_on(page, "j1")
    spot = zone_spot(page, "br")
    page.mouse.click(spot["x"], spot["y"])
    # Not yet: a second tap may still come.
    page.wait_for_timeout(120)
    assert state(page)["count"] == "2 of 4"
    page.wait_for_timeout(PAST_DOUBLE_MS)
    assert state(page)["count"] == "3 of 4"
    # Two quick taps, on Next or anywhere over the picture: back to the conversation, and
    # neither tap moved.
    page.mouse.click(spot["x"], spot["y"])
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!{VIEWER}")
    page.wait_for_timeout(PAST_DOUBLE_MS)
    assert page.evaluate(f"!!{VIEWER}") is False
    assert page.evaluate("calls.filter((c) => c[0] === 'downloaded')") == []


def test_a_double_tap_on_a_save_zone_leaves_and_saves_nothing(page):
    drawn(page)
    open_on(page, "j1")
    spot = zone_spot(page, "tr")
    page.mouse.click(spot["x"], spot["y"])
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!{VIEWER}")
    page.wait_for_timeout(PAST_DOUBLE_MS)
    assert page.evaluate("requests('POST', '/plus/output/')") == []


def test_the_middle_top_zone_goes_back_to_the_conversation(page):
    drawn(page)
    open_on(page, "j1")
    tap_zone(page, "tm")
    page.wait_for_function(f"!{VIEWER}")


def test_a_swipe_moves_and_presses_no_zone(page):
    drawn(page)
    open_on(page, "j1")
    # Begun over 💾 Save and ended over ⬇ Download: a swipe to the left, the next one.
    start = zone_spot(page, "tr")
    page.mouse.move(start["x"], start["y"])
    page.mouse.down()
    page.mouse.move(start["x"] - 500, start["y"] + 10, steps=8)
    page.mouse.up()
    settle(page, 120)
    found = state(page)
    assert found["count"] == "3 of 4"
    assert found["painted"] == []
    saved = page.evaluate("calls.filter((c) => c[0] === 'request' && /\\/save$/.test(c[2]) "
                          "|| c[0] === 'downloaded')")
    assert saved == []
    # And back, begun over the middle: still open.
    start = zone_spot(page, "tm")
    page.mouse.move(start["x"], start["y"])
    page.mouse.down()
    page.mouse.move(start["x"] + 400, start["y"], steps=8)
    page.mouse.up()
    settle(page, 120)
    assert state(page)["count"] == "2 of 4"


def test_the_top_corners_save_what_a_macro_made(page):
    drawn(page)
    open_on(page, "j1")
    tap_zone(page, "tr")
    page.wait_for_function("requests('POST', '/plus/output/').length >= 1")
    assert page.evaluate("requests('POST', '/plus/output/').map((c) => [c[2], c[3]])") == [
        ["/plus/output/j1/1/save", {"to": "forge"}]]
    tap_zone(page, "tl")
    page.wait_for_function("calls.some((c) => c[0] === 'downloaded')")
    downloaded = page.evaluate("calls.filter((c) => c[0] === 'downloaded').map((c) => c[1])")
    assert downloaded == ["krea.cat-j1-1.png"]
    assert state(page)["painted"] == []


def test_with_the_gallery_saving_to_a_folder_the_top_left_zone_saves_there(page):
    drawn(page, destination="A folder on this machine")
    open_on(page, "j5")
    assert state(page)["words"][0] == "⬇ Folder"
    tap_zone(page, "tl")
    page.wait_for_function("requests('POST', '/plus/output/').length >= 1")
    assert page.evaluate("requests('POST', '/plus/output/').map((c) => [c[2], c[3]])") == [
        ["/plus/output/j5/1/save", {"to": "folder"}]]


def test_a_picture_of_yours_downloads_and_forges_save_says_why_not(page):
    drawn(page)
    open_on(page, "j1")
    tap_zone(page, "bl")
    assert state(page)["count"] == "1 of 4"
    tap_zone(page, "tr")
    found = state(page)
    # Said in words over the view; nothing drawn over the zone.
    assert found["painted"] == []
    assert "Forge's Save keeps what a macro made" in found["toast"]
    assert page.evaluate("requests('POST', '/plus/output/')") == []
    tap_zone(page, "tl")
    page.wait_for_function("calls.some((c) => c[0] === 'downloaded')")
    assert page.evaluate("calls.filter((c) => c[0] === 'downloaded').map((c) => c[1])") == ["picture.png"]


def test_a_video_has_no_zones_and_a_tap_pauses_it(page):
    drawn(page)
    open_on(page, "j5")
    tap_zone(page, "br")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').getAttribute('src') === window.clip")
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    found = state(page)
    assert (found["kind"], found["zones"], found["moves"], found["close"]) == ("video", False, True, True)
    # Where 💾 Save is over a picture, a tap on a video is a tap: it pauses, once no second
    # tap has come.
    x, y = page.viewport_size["width"] - 120, 140
    page.mouse.click(x, y)
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').paused", timeout=2000)
    assert page.evaluate("requests('POST', '/plus/output/')") == []
    # A double tap still leaves a video.
    double_tap(page, x, y)
    page.wait_for_function(f"!{VIEWER}")


def test_on_a_wide_window_with_a_mouse_the_zones_are_still_the_whole_view(page):
    """No pad at one side and no grip to drag it by (docs/28 §95), whatever the Gallery
    Quadrant's old pad setting and side were left as."""
    page.set_viewport_size({"width": 1400, "height": 760})
    drawn(page, video=False)
    page.evaluate("localStorage.setItem('mc-gallery-quadrant:pad-side', 'left')")
    page.evaluate("opts = Object.assign({}, opts, {model_chain_gallery_quadrant_pad: true})")
    open_on(page, "j1")
    found = state(page)
    assert (found["zones"], found["extra"]) == (True, 0), "the five zones, and nothing to drag"
    zones = page.evaluate(f"""() => {{ const root = {VIEWER}.shadowRoot;
        const z = root.querySelector('.zones').getBoundingClientRect();
        const v = root.querySelector('.viewer').getBoundingClientRect();
        return {{zones: [z.left, z.top, z.width, z.height], view: [v.left, v.top, v.width, v.height]}}; }}""")
    assert zones["zones"] == zones["view"], zones
    # Next is the bottom right half of the window, Previous the bottom left half.
    page.mouse.click(1100, 600)
    page.wait_for_timeout(PAST_DOUBLE_MS)
    assert state(page)["count"] == "3 of 3"
    page.mouse.click(300, 600)
    page.wait_for_timeout(PAST_DOUBLE_MS)
    assert state(page)["count"] == "2 of 3"
    # A double tap anywhere still leaves.
    double_tap(page, 700, 400)
    page.wait_for_function(f"!{VIEWER}")


def test_the_viewer_has_no_pad_left_in_it():
    source = (Path(__file__).resolve().parent.parent / "javascript" / "forge_assistant_plus.js").read_text(
        encoding="utf-8")
    for gone in ("model_chain_gallery_quadrant_pad", "pad-side", "wireGrip", ".zones.pad", "PAD_FROM_PX"):
        assert gone not in source, gone


# -- nothing drawn over a zone (docs/28 §92.1) ---------------------------------------- #


def watch_zones(page):
    """Every change of a zone's classes or style from now on, recorded."""
    page.evaluate(f"""() => {{ const root = {VIEWER}.shadowRoot; window.zoneChanges = [];
        const seen = new MutationObserver((changes) => changes.forEach((change) =>
            window.zoneChanges.push([change.target.dataset.zone, change.attributeName,
                                     change.target.getAttribute(change.attributeName)])));
        root.querySelectorAll('.zone').forEach((cell) =>
            seen.observe(cell, {{attributes: true, attributeFilter: ['class', 'style']}})); }}""")


def test_neither_a_tap_nor_the_mouse_coming_in_draws_anything_over_a_zone(page):
    drawn(page)
    open_on(page, "j1")
    page.wait_for_timeout(600)
    watch_zones(page)
    # The mouse comes into every zone, as a remote's tap does before it presses.
    for zone in ("tl", "tm", "tr", "bl", "br"):
        spot = zone_spot(page, zone)
        page.mouse.move(spot["x"], spot["y"], steps=4)
        assert state(page)["painted"] == []
    spot = zone_spot(page, "br")
    page.mouse.click(spot["x"], spot["y"])
    assert state(page)["painted"] == []
    page.wait_for_timeout(PAST_DOUBLE_MS)
    found = state(page)
    assert (found["count"], found["painted"]) == ("3 of 4", [])
    assert page.evaluate("window.zoneChanges") == []


# -- the wheel's zoom (docs/28 §92.2) -------------------------------------------------- #


def zoom(page):
    """How the shown picture or video is zoomed: its scale and where it is moved to,
    from its transform; scale 1 and no move when it has none."""
    return page.evaluate(f"""() => {{ const root = {VIEWER}.shadowRoot;
        const media = root.querySelector('.media'); const text = media.style.transform || '';
        const found = /translate\\(([-\\d.]+)px, ([-\\d.]+)px\\) scale\\(([\\d.]+)\\)/.exec(text);
        return {{zoomed: root.querySelector('.viewer').dataset.zoomed === 'true', transform: text,
                scale: found ? Number(found[3]) : 1, x: found ? Number(found[1]) : 0,
                y: found ? Number(found[2]) : 0}}; }}""")


def wheel_at(page, x, y, notches):
    page.mouse.move(x, y)
    for _ in range(abs(notches)):
        page.mouse.wheel(0, -100 if notches > 0 else 100)
        page.wait_for_timeout(30)
    settle(page, 40)


# Past a gesture of the wheel's (ZOOM_GESTURE_MS, 250): the next turn begins another.
GESTURE_OVER_MS = 300
# Past the quiet after the wheel (ZOOM_QUIET_MS, 600), when a tap is a zone's again.
QUIET_OVER_MS = 700


def under(found, x, y):
    """The point of the picture's own box at the screen's `x`, `y`."""
    return ((x - found["x"]) / found["scale"], (y - found["y"]) / found["scale"])


def test_the_wheel_zooms_a_picture_around_the_pointer_and_back_out(page):
    drawn(page)
    open_on(page, "j1")
    before = page.evaluate("scrollY")
    # The view is 1000 by 760 and the picture a square: 760 across, 120 from the left.
    wheel_at(page, 500, 380, 5)
    found = zoom(page)
    assert found["zoomed"] and 2.0 < found["scale"] < 2.2
    assert all(abs(a - b) < 0.5 for a, b in zip(under(found, 500, 380), (500, 380)))
    # Once larger than the view, another notch -- a gesture of its own, after a pause --
    # keeps the point under the pointer.
    point = under(found, 300, 200)
    page.wait_for_timeout(GESTURE_OVER_MS)
    wheel_at(page, 300, 200, 1)
    again = zoom(page)
    assert again["scale"] > found["scale"]
    assert all(abs(a - b) < 0.5 for a, b in zip(under(again, 300, 200), point))
    # Never past eight times.
    wheel_at(page, 300, 200, 30)
    assert abs(zoom(page)["scale"] - 8) < 0.01
    # Out again, back to its own size, its transform gone; the page behind never scrolled.
    wheel_at(page, 300, 200, -40)
    found = zoom(page)
    assert (found["zoomed"], found["transform"], found["scale"]) == (False, "", 1)
    assert page.evaluate("scrollY") == before
    assert state(page)["count"] == "2 of 4"


def test_zoomed_in_a_drag_moves_the_picture_within_its_edges_and_moves_to_no_other(page):
    drawn(page)
    open_on(page, "j1")
    wheel_at(page, 500, 380, 5)
    found = zoom(page)
    page.mouse.move(500, 380)
    page.mouse.down()
    page.mouse.move(600, 430, steps=6)
    # Held still before it is let go: no glide.
    page.wait_for_timeout(150)
    page.mouse.up()
    settle(page, 80)
    moved = zoom(page)
    assert abs(moved["x"] - (found["x"] + 100)) < 0.5 and abs(moved["y"] - (found["y"] + 50)) < 0.5
    assert moved["scale"] == found["scale"]
    # Not a swipe and not a tap: still the same one, still open.
    found = state(page)
    assert (found["count"], found["painted"]) == ("2 of 4", [])
    # As far as its edges: its left edge (120 of its own box in) and its top stop at the view's.
    page.mouse.move(500, 380)
    page.mouse.down()
    page.mouse.move(2400, 2400, steps=10)
    page.mouse.up()
    settle(page, 300)
    edge = zoom(page)
    assert abs(edge["x"] + 120 * edge["scale"]) < 0.5 and abs(edge["y"]) < 0.5
    assert state(page)["count"] == "2 of 4"


def test_a_gesture_zooms_into_where_it_began_and_holds_when_it_ends(page):
    """2026-12-21: "It should simply zoom into the area of the screen I'm scrolling. When
    release it should stay there. Right now it jumps and resets alot ... on touch screen
    remote desktop, scrolling is two fingers on the screen dragging". A remote moves the
    pointer with the fingers: the gesture keeps the point it began at."""
    drawn(page)
    open_on(page, "j1")
    wheel_at(page, 500, 380, 6)
    found = zoom(page)
    point = under(found, 500, 380)
    # The fingers drift as they scroll on: the same gesture, the same point.
    for x, y in ((540, 400), (600, 430), (660, 470)):
        page.mouse.move(x, y)
        page.mouse.wheel(0, -100)
        page.wait_for_timeout(30)
    settle(page, 40)
    again = zoom(page)
    assert again["scale"] > found["scale"]
    assert all(abs(a - b) < 0.5 for a, b in zip(under(again, 500, 380), point))
    # Let go of, it stays exactly where it is.
    page.wait_for_timeout(QUIET_OVER_MS)
    assert zoom(page) == again
    assert state(page)["count"] == "2 of 4"


def test_a_small_turn_back_within_a_gesture_is_none(page):
    """Fingers settling or lifting send a little of the other way: it zooms nothing out."""
    drawn(page)
    open_on(page, "j1")
    wheel_at(page, 500, 380, 5)
    found = zoom(page)
    page.mouse.wheel(0, 12)
    page.wait_for_timeout(30)
    page.mouse.wheel(0, 12)
    settle(page, 40)
    assert zoom(page) == found
    # A real turn back is one.
    page.mouse.wheel(0, 100)
    settle(page, 40)
    assert zoom(page)["scale"] < found["scale"]


def test_a_press_the_wheel_turns_under_is_no_swipe_tap_or_hold(page):
    """A remote's two fingers come as a press and the wheel: it moves to no other picture,
    attaches nothing, and the zoom is not undone when it is let go."""
    drawn(page)
    open_on(page, "j1")
    spot = zone_spot(page, "br")
    page.mouse.move(spot["x"], spot["y"])
    page.mouse.down()
    for _ in range(4):
        page.mouse.wheel(0, -100)
        page.wait_for_timeout(30)
    page.mouse.move(spot["x"] - 300, spot["y"], steps=6)
    page.wait_for_timeout(700)
    page.mouse.up()
    page.wait_for_timeout(PAST_DOUBLE_MS)
    found = zoom(page)
    assert found["zoomed"] and found["scale"] > 1.5
    assert found["transform"].startswith("translate(")
    assert (state(page)["count"], state(page)["toast"]) == ("2 of 4", "")


def test_a_tap_just_after_the_wheel_presses_no_zone(page):
    drawn(page)
    open_on(page, "j1")
    wheel_at(page, 500, 380, 3)
    tap_zone(page, "br")
    assert state(page)["count"] == "2 of 4" and zoom(page)["zoomed"]
    page.wait_for_timeout(QUIET_OVER_MS)
    tap_zone(page, "br")
    assert state(page)["count"] == "3 of 4"


def test_zoomed_in_a_flick_glides_on_slows_and_stops(page):
    """2026-12-21: "some momentum so I can flick drag the full screen image when zoomed in"."""
    drawn(page)
    open_on(page, "j1")
    wheel_at(page, 500, 380, 8)
    found = zoom(page)
    page.mouse.move(500, 380)
    page.mouse.down()
    page.mouse.move(530, 380, steps=2)
    page.mouse.move(560, 380, steps=2)
    page.mouse.up()
    page.wait_for_timeout(1500)
    glided = zoom(page)
    page.wait_for_timeout(150)
    assert zoom(page) == glided, "it has stopped"
    assert glided["x"] > found["x"] + 60 + 20, "on past where it was let go"
    assert abs(glided["y"] - found["y"]) < 0.5 and glided["scale"] == found["scale"]
    assert state(page)["count"] == "2 of 4"


def test_the_next_one_shows_whole_and_a_swipe_moves_again_at_its_own_size(page):
    drawn(page)
    open_on(page, "j1")
    wheel_at(page, 500, 380, 4)
    assert zoom(page)["zoomed"]
    page.keyboard.press("ArrowRight")
    settle(page, 60)
    found = zoom(page)
    assert (state(page)["count"], found["zoomed"], found["transform"]) == ("3 of 4", False, "")
    start = zone_spot(page, "tr")
    page.mouse.move(start["x"], start["y"])
    page.mouse.down()
    page.mouse.move(start["x"] + 400, start["y"], steps=8)
    page.mouse.up()
    settle(page, 120)
    assert state(page)["count"] == "2 of 4"


def test_a_video_zooms_too_but_not_from_its_bar(page):
    drawn(page)
    open_on(page, "j5")
    tap_zone(page, "br")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').getAttribute('src') === window.clip")
    bar = page.evaluate(f"""() => {{ const r = {VIEWER}.shadowRoot.querySelector('.bar').getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2, shown: r.height > 0}}; }}""")
    assert bar["shown"]
    wheel_at(page, bar["x"], bar["y"], 3)
    assert zoom(page)["zoomed"] is False
    wheel_at(page, 500, 300, 3)
    assert zoom(page)["zoomed"] is True


# -- a tap, then a drag down or up (docs/28 §100) --------------------------------------- #


def tap_then_press(page, x, y):
    """A tap, and straight after it a press at the same place, still down."""
    page.mouse.click(x, y)
    page.mouse.move(x, y)
    page.mouse.down()


def open_now(page):
    return page.evaluate(f"!!{VIEWER}")


def test_a_tap_then_a_drag_down_zooms_in_by_its_length_and_up_zooms_out(page):
    """2026-12-21: "single tap and follow by a drag up or down. the length of drag is the
    zoom amount. Down is zoom in, up is zoom out"."""
    drawn(page)
    open_on(page, "j1")
    # Where ▶ is: the tap before the drag moves to no other.
    tap_then_press(page, 500, 400)
    # Nothing within its first 10 px; from 415 on, 65 px down.
    page.mouse.move(500, 480, steps=16)
    first = zoom(page)
    assert first["zoomed"] and 1.8 < first["scale"] < 2.3
    # Around the point it was pressed at.
    assert all(abs(a - b) < 0.5 for a, b in zip(under(first, 500, 400), (500, 400)))
    # The longer the drag, the more: 80 px more is e^0.8 times.
    page.mouse.move(500, 560, steps=16)
    second = zoom(page)
    assert abs(math.log(second["scale"] / first["scale"]) - 0.8) < 0.02
    assert all(abs(a - b) < 0.5 for a, b in zip(under(second, 500, 400), (500, 400)))
    # Up again, out: past where it began, back to its own size.
    page.mouse.move(500, 520, steps=8)
    assert first["scale"] < zoom(page)["scale"] < second["scale"]
    page.mouse.move(500, 330, steps=16)
    found = zoom(page)
    assert (found["zoomed"], found["transform"]) == (False, "")
    # Down once more, and let go: held where it is, no zone pressed, the view still open.
    page.mouse.move(500, 420, steps=8)
    held = zoom(page)
    page.mouse.up()
    page.wait_for_timeout(PAST_DOUBLE_MS)
    settle(page, 60)
    assert held["zoomed"] and zoom(page) == held
    assert open_now(page)
    assert (state(page)["count"], state(page)["toast"]) == ("2 of 4", "")


def test_zoomed_in_a_tap_then_a_drag_up_zooms_out_from_where_it_is(page):
    drawn(page)
    open_on(page, "j1")
    wheel_at(page, 500, 380, 8)
    page.wait_for_timeout(QUIET_OVER_MS)
    found = zoom(page)
    point = under(found, 600, 300)
    tap_then_press(page, 600, 300)
    page.mouse.move(600, 230, steps=14)
    page.mouse.up()
    settle(page, 60)
    out = zoom(page)
    # Not moved as a drag would: out, around the point it was pressed at.
    assert out["zoomed"] and out["scale"] < found["scale"] / 1.5
    assert all(abs(a - b) < 0.5 for a, b in zip(under(out, 600, 300), point))
    # A drag on its own still moves it.
    page.mouse.move(500, 380)
    page.mouse.down()
    page.mouse.move(540, 380, steps=4)
    page.wait_for_timeout(150)
    page.mouse.up()
    settle(page, 60)
    moved = zoom(page)
    assert moved["scale"] == out["scale"] and abs(moved["x"] - (out["x"] + 40)) < 0.5
    assert state(page)["count"] == "2 of 4"


def test_a_drag_down_that_follows_no_tap_zooms_nothing(page):
    drawn(page)
    open_on(page, "j1")
    page.mouse.move(500, 300)
    page.mouse.down()
    page.mouse.move(500, 500, steps=10)
    page.mouse.up()
    page.wait_for_timeout(PAST_DOUBLE_MS)
    assert zoom(page)["zoomed"] is False
    assert (open_now(page), state(page)["count"]) == (True, "2 of 4")


def test_a_tap_then_a_drag_along_is_a_swipe_and_the_tap_presses_no_zone(page):
    drawn(page)
    open_on(page, "j1")
    tap_then_press(page, 700, 400)
    page.mouse.move(400, 410, steps=10)
    page.mouse.up()
    page.wait_for_timeout(PAST_DOUBLE_MS)
    settle(page, 60)
    # One on, by the swipe alone: ▶ under the tap would have been a second.
    assert (state(page)["count"], zoom(page)["zoomed"]) == ("3 of 4", False)


def test_a_drag_after_a_tap_brought_back_to_where_it_began_is_no_double_tap(page):
    """Its release lands where the press did, inside the double tap's time: still the
    zoom's, so the view stays."""
    drawn(page)
    open_on(page, "j1")
    tap_then_press(page, 500, 400)
    page.mouse.move(500, 470, steps=4)
    page.mouse.move(500, 400, steps=4)
    page.mouse.up()
    page.wait_for_timeout(PAST_DOUBLE_MS)
    settle(page, 60)
    assert open_now(page)
    assert (state(page)["count"], zoom(page)["zoomed"]) == ("2 of 4", False)
    # A double tap still leaves.
    double_tap(page, 500, 400)
    page.wait_for_function(f"!{VIEWER}")


def test_a_tap_then_a_drag_down_zooms_a_video_and_the_tap_does_not_pause_it(page):
    drawn(page)
    open_on(page, "j5")
    tap_zone(page, "br")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').getAttribute('src') === window.clip")
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    tap_then_press(page, 500, 300)
    page.mouse.move(500, 400, steps=10)
    page.mouse.up()
    page.wait_for_timeout(PAST_DOUBLE_MS)
    assert zoom(page)["zoomed"] is True
    assert page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.media').paused") is False
