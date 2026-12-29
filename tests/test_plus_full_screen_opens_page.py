"""Full screen opens on a lighter copy, asked for as the first tap lands (docs/28 §127).

2026-12-29: "I'm able to full screen image very fast, but opening takes way too long" -- it
waited for a PNG of several megabytes, asked for behind everything else, from the second tap.
"""
from __future__ import annotations

import pytest

from test_plus_gallery_page import TILES, gallery, serve_gallery, tile
from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_versions_page import OUT, VIEWER, viewer_centre
from test_plus_viewer_moves_page import drawn

J1, J5 = OUT.format("j1"), OUT.format("j5")

# Each address answers a picture that says which it is, and a held one when it is let go.
FETCHES = """() => { window.letGo = {};
    fake.fetchPicture = (address, soon) => { calls.push(["fetched", address, !!soon]);
        if (window.failing) return Promise.reject(new Error("gone"));
        const made = window.GIF + "#" + address;
        return window.holdFetch ? new Promise((resolve) => { window.letGo[address] = () => resolve(made); })
            : Promise.resolve(made); };
    fake.letPictureGo = (made) => calls.push(["let go", made]);
    const own = fake.picture;
    fake.picture = (address) => own(address).then((made) => made === window.GIF ? made + "#" + address : made); }"""

SRC = f"((({VIEWER} && {VIEWER}.shadowRoot.querySelector('.media').getAttribute('src')) || '').split('#')[1] || '')"


def fetched(page, soon=None):
    return [one[1] for one in page.evaluate("calls.filter((c) => c[0] === 'fetched')")
            if soon is None or one[2] is soon]


def asked(page, url):
    return page.evaluate("(url) => calls.filter((c) => c[0] === 'picture' && c[1] === url).length", url)


@pytest.fixture()
def room(page):
    # What is asked for ahead in a quiet moment is a test of its own.
    page.evaluate("() => { window.realTimeout = window.setTimeout; window.setTimeout = (run, ms, ...rest) => "
                  "ms === 1200 && !window.quiet ? 0 : window.realTimeout(run, ms, ...rest); }")
    page.evaluate(FETCHES)
    drawn(page)
    page.evaluate("$('.transcript').scrollTop = 0")
    settle(page, 80)
    return page


def spot(page, run_id):
    page.evaluate("(id) => $(`.strip-item[data-run='${id}']`).scrollIntoView({block: 'center'})", run_id)
    settle(page, 80)
    return page.evaluate("""(id) => { const r = $(`.strip-item[data-run='${id}'] .job-frame`).getBoundingClientRect();
        return [r.left + r.width / 2, r.top + r.height / 2]; }""", run_id)


def test_the_first_tap_asks_for_the_copy_and_full_screen_opens_on_it(room):
    x, y = spot(room, "j1")
    room.evaluate("window.holdFetch = true")
    room.mouse.move(x, y)
    room.mouse.down()
    # Before the tap is over, let alone the second one; and ahead of everything else.
    assert fetched(room, soon=True) == [J1 + "?view=1"]
    room.mouse.up()
    room.mouse.down()
    room.mouse.up()
    room.wait_for_function(f"!!{VIEWER}")
    # Its small copy at once, then the lighter one; the PNG itself is never asked for.
    assert room.evaluate(SRC) == J1 + "?small=1"
    room.evaluate("(url) => window.letGo[url]()", J1 + "?view=1")
    room.wait_for_function(f"{SRC} === '{J1}?view=1'")
    assert fetched(room).count(J1 + "?view=1") == 1 and asked(room, J1) == 0


def open_j1(page):
    x, y = spot(page, "j1")
    page.mouse.dblclick(x, y)
    page.wait_for_function(f"{SRC} === '{J1}?view=1'")


def test_the_ones_either_side_are_there_before_they_are_moved_to(room):
    open_j1(room)
    settle(room, 60)
    assert J5 + "?view=1" in fetched(room) and "/pic/7?view=1" in fetched(room)
    room.evaluate("window.holdFetch = true")
    room.keyboard.press("ArrowRight")
    room.wait_for_function(f"{SRC} === '{J5}?view=1'")
    assert asked(room, J5) == 0
    assert not [one for one in fetched(room) if "j6" in one], "a video is no picture to have ahead"


def test_one_moved_to_that_is_still_on_its_way_shows_its_small_copy(room):
    room.evaluate("window.holdFetch = true")
    x, y = spot(room, "j1")
    room.mouse.dblclick(x, y)
    room.wait_for_function(f"!!{VIEWER}")
    room.keyboard.press("ArrowRight")
    room.wait_for_function(f"{SRC} === '{J5}?small=1'")
    room.evaluate("(url) => window.letGo[url]()", J5 + "?view=1")
    room.wait_for_function(f"{SRC} === '{J5}?view=1'")


def test_zooming_in_brings_the_original_once(room):
    open_j1(room)
    x, y = viewer_centre(room)
    room.mouse.move(x, y)
    room.mouse.wheel(0, -200)
    room.wait_for_function(f"{SRC} === '{J1}'")
    room.mouse.wheel(0, -200)
    settle(room, 60)
    assert asked(room, J1) == 1
    assert room.evaluate(f"{VIEWER}.shadowRoot.querySelector('.media').style.transform").startswith("translate")


def test_a_copy_that_cannot_be_had_leaves_the_small_one_and_is_asked_for_again(room):
    room.evaluate("window.failing = true")
    x, y = spot(room, "j1")
    room.mouse.dblclick(x, y)
    room.wait_for_function(f"!!{VIEWER}")
    settle(room, 80)
    assert room.evaluate(SRC) == J1 + "?small=1"
    assert room.evaluate(f"!{VIEWER}.shadowRoot.querySelector('.missing')")
    before = len(fetched(room))
    room.evaluate("window.failing = false")
    room.keyboard.press("ArrowRight")
    room.keyboard.press("ArrowLeft")
    room.wait_for_function(f"{SRC} === '{J1}?view=1'")
    assert len(fetched(room)) > before


def test_what_is_on_screen_is_had_in_a_quiet_moment_and_kept_to_a_bound(page):
    page.evaluate(FETCHES)
    drawn(page)
    settle(page, 200)
    assert fetched(page) == [], "nothing until the page has been quiet"
    page.wait_for_function("calls.filter((c) => c[0] === 'fetched').length === 2", timeout=5000)
    assert sorted(fetched(page, soon=False)) == [J1 + "?view=1", J5 + "?view=1"]


def test_a_tap_on_a_gallery_picture_opens_at_once_and_a_second_one_is_not_the_views(page):
    serve_gallery(page)
    page.evaluate(FETCHES)
    gallery(page)
    # One with others on both sides, so that a tap taken for the view's would move on.
    at = tile(page, 2)
    page.mouse.move(at["x"], at["y"])
    page.mouse.down()
    page.mouse.up()
    assert page.evaluate(f"!!{VIEWER}"), "no wait for a second tap that would do the same"
    # The pair's second lands on the view: it neither leaves nor moves on.
    page.mouse.down()
    page.mouse.up()
    settle(page, 420)
    assert page.evaluate(f"!!{VIEWER}")
    assert page.evaluate(SRC) == OUT.format("j3") + "?view=1"
    # A video still plays in its tile on one tap, once no second has come.
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER}")
    at = tile(page, 1)
    page.mouse.click(at["x"], at["y"])
    assert not page.evaluate(f"!!{VIEWER} || !!{TILES}[1].querySelector('video')")
    settle(page, 420)
    assert page.evaluate(f"!!{TILES}[1].querySelector('video') && !{VIEWER}")
