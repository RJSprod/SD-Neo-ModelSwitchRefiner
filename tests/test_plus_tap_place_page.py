"""Conversation+'s room under taps and scrolling while pictures are being made, in
Chromium.

2026-12-13, after the full-screen view kept its place (handoff 120): "when I double
tap an image sometimes to expand it, usually during multiple images being created, I
still get a jump in the scroll"; "single tap shows / hides a status line such as
status "it's prompt was re-rolled....". That show / hide makes the content shift";
and "Simple scrolling while generation are actively coming in causes unexpected
scroll jumps! Tapping an image cause unexpected scroll jumps."

What moved, each found on the scripts before this:

- the row of runs slid to a run that started between the two taps of a double tap,
  so the second landed elsewhere, and the row made again for a run that ended was
  new elements, which did not count the first tap: no full screen;
- a card drawn for another of its runs -- the one tapped, the next of a count -- is
  as tall as that run's lines: 22 px shorter without a re-rolled note, so a docked
  room moved with every tap, and every run moved a room scrolled under it;
- a reader's own scroll was never helped: what moved above them meanwhile stayed
  moved.

The room of ``tests/test_plus_page.py`` with the count of
``tests/test_plus_full_view_place_page.py``.
"""

from __future__ import annotations

import base64
import struct
import zlib

from test_plus_full_view_place_page import SPOT, count, draw, opened, thread
from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_versions_page import VIEWER

REROLLED = "Its prompt was re-rolled: written again with a new seed."

TOP = """(row) => { const t = $('.transcript');
    const node = [...t.children].find((child) => child.dataset.row === String(row));
    return node.getBoundingClientRect().top - t.getBoundingClientRect().top; }"""


def png(width=320, height=240):
    """A picture as the page's store hands one over: PNG bytes, as a blob address."""
    rows = b"".join(b"\x00" + b"\x33\x66\xcc" * width for _ in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")).decode()


def noted(done, now, plain=()):
    """The count of six, each run after the first saying its prompt was re-rolled, as
    mc_plus_jobs says it -- but those in ``plain``."""
    jobs = count(done, now)
    for at in range(2, 7):
        if at not in plain:
            jobs[f"j{at}"]["note"] = REROLLED
    return jobs


def centre_of_media(page, media):
    return page.evaluate("""(media) => { const figure = $$('figure[data-media="' + media + '"]')
            .find((f) => f.getClientRects().length);
        const r = figure.getBoundingClientRect(); return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""",
                         media)


def test_a_double_tap_while_the_next_run_starts_opens_the_picture_and_the_row_stays(page):
    opened(page, count(done=2, now=3), thread(after=0))
    before = page.evaluate(SPOT, "image.2")
    spot = centre_of_media(page, "image.2")

    page.mouse.click(spot["x"], spot["y"])
    # The run being made ends and the next starts between the two taps.
    draw(page, count(done=3, now=4), thread(after=0))
    settle(page, 60)
    between = page.evaluate(SPOT, "image.2")
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}", timeout=2000)

    assert (between["left"], between["row"]) == (before["left"], before["row"])


def test_a_double_tap_counts_across_a_run_that_ends(page):
    """A run that ended between the two taps made the row again -- new elements for
    every picture -- and the second tap, on the new one, still had to open the picture.
    Since 2026-12-21 the gallery's tiles are only added and filled in place, never made
    again (docs/28 §91.4): the picture tapped is the same element, and the second tap
    opens it."""
    opened(page, count(done=2, now=3), thread(after=0))
    spot = centre_of_media(page, "image.2")
    first = page.evaluate("$$('figure[data-media=\"image.2\"]').find((f) => f.getClientRects().length)"
                          " .getAttribute('data-media')")
    page.evaluate("window.tile = $$('figure[data-media=\"image.2\"]').find((f) => f.getClientRects().length)")

    page.mouse.click(spot["x"], spot["y"])
    draw(page, count(done=3, now=0), thread(after=0))
    settle(page, 60)
    # Kept, where it was; the run that ended filled in its own tile.
    assert page.evaluate("tile.isConnected") is True
    assert page.evaluate("!!$('.strip-item[data-run=\"j3\"] figure[data-media=\"image.3\"]')") is True
    page.mouse.click(spot["x"], spot["y"])

    page.wait_for_function(f"!!{VIEWER}", timeout=2000)
    assert first == "image.2"


def test_a_press_let_go_of_leaves_the_row_where_it_is(page):
    """The row went to the run that had started once the press was over; since 2026-12-30
    nothing that starts or comes moves it (docs/28 §131)."""
    opened(page, count(done=2, now=3), thread(after=0))
    before = page.evaluate(SPOT, "image.2")
    spot = centre_of_media(page, "image.2")

    page.mouse.move(spot["x"], spot["y"])
    page.mouse.down()
    draw(page, count(done=3, now=4), thread(after=0))
    settle(page, 120)
    held = page.evaluate(SPOT, "image.2")
    # Let go of off the picture, over the words of a message: no tap, and over.
    # Straight up, or it would be a drag of the row.
    top = page.evaluate("$('.transcript').getBoundingClientRect().top")
    page.mouse.move(spot["x"], top + 20, steps=4)
    page.mouse.up()
    settle(page, 500)

    assert held["row"] == before["row"]
    assert page.evaluate(SPOT, "image.2")["row"] == before["row"]
    assert page.evaluate(f"!{VIEWER}") is True


def test_a_single_tap_on_a_run_leaves_a_docked_room_where_it_is(page):
    """Run 4's prompt was not re-rolled: its card has a line fewer than the run shown,
    and the room docked at its end moved down by it."""
    # Three across, as In view's 3 drew it before the height slider (docs/28 §97).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    opened(page, noted(6, 0, plain=(4,)), thread(after=0))
    before = page.evaluate(SPOT, "image.5")
    assert before["end"] == 0

    spot = centre_of_media(page, "image.4")
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 500)

    # Its run is the card's now.
    assert page.evaluate("$('.strip-item.current').dataset.run") == "j4"
    after = page.evaluate(SPOT, "image.5")
    assert (after["top"], after["left"]) == (before["top"], before["left"])
    assert after["end"] == 0


def test_a_docked_room_stays_still_as_runs_start_and_end(page):
    """A run that ends shows its seed over its pictures; the next started has no seed
    yet, and run 4's prompt was not re-rolled: the card's lines came and went over
    and under the row with every run."""
    opened(page, noted(2, 3), thread(after=0))
    tops = []
    for done, now in [(3, 0), (3, 4), (4, 0), (4, 5)]:
        draw(page, noted(done, now, plain=(4,)), thread(after=0))
        settle(page, 200)
        tops.append(page.evaluate(SPOT, "image.2")["top"])
    assert len(set(tops[1:])) == 1


def test_a_readers_scroll_moves_the_room_by_their_scroll_alone_while_runs_come(page):
    opened(page, noted(2, 3), thread(after=10))
    box = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect();"
                        " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }")
    page.mouse.move(box["x"], box["y"])
    # The reply and its card above the view: the reader reads on below it.
    for _ in range(40):
        top = page.evaluate(TOP, 11)
        if 0 < top < 120:
            break
        page.mouse.wheel(0, -50 if top < 0 else 50)
        settle(page, 30)
    settle(page, 600)

    moves = []
    for done, now in [(3, 0), (3, 4), (4, 0), (4, 5)]:
        before = page.evaluate(TOP, 11)
        page.mouse.wheel(0, 30)
        settle(page, 16)
        # While their wheel still scrolls, a run ends or the next starts.
        draw(page, noted(done, now), thread(after=10))
        settle(page, 60)
        moves.append(before - page.evaluate(TOP, 11))
    assert all(abs(move - 30) <= 2 for move in moves), moves


def test_a_run_waiting_its_turn_is_drawn_where_its_tap_lands(page):
    """A tap on a run not yet made still makes it the card's (docs/28 §32)."""
    opened(page, count(done=2, now=3), thread(after=0))
    empty = page.evaluate("""() => { const item = $$('.strip-item.empty').find((i) => i.dataset.run === 'j5');
        const row = item.closest('.strip-row'); row.scrollLeft = item.offsetLeft;
        return true; }""")
    assert empty
    settle(page, 500)
    spot = page.evaluate("""() => { const r = $$('.strip-item.empty').find((i) => i.dataset.run === 'j5')
        .getBoundingClientRect(); return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 500)
    assert page.evaluate("$('.strip-item.current').dataset.run") == "j5"


def test_a_double_tap_on_your_own_picture_counts_across_its_message_drawn_again(page):
    """Your message drawn again, your picture with it: a new element,
    without a size for a moment, which pulled the docked room's scroll in under the
    first tap's hand -- the room undocked and the picture moved down from under the
    second tap."""
    rows = thread(after=1)
    rows[9]["attachment"] = {"url": "/model-chain/conversation/v2/picture/a9", "available": True}
    # The page's store hands a picture it has fetched over at once, by its blob address.
    page.evaluate("""(b64) => { const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
        const url = URL.createObjectURL(new Blob([bytes], {type: 'image/png'}));
        const own = window.fake.picture;
        window.fake.picture = (address) => address.indexOf('/picture/') !== -1
            ? Promise.resolve(url) : own(address); }""", png())
    opened(page, count(done=2, now=3), rows)
    spot = page.evaluate("""() => { const node = [...$('.transcript').children].find((c) => c.dataset.row === '9');
        const r = node.querySelector('figure').getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")

    page.mouse.click(spot["x"], spot["y"])
    page.evaluate("window.message = [...$('.transcript').children].find((c) => c.dataset.row === '9')")
    # Only a message that changed is drawn again (docs/28 §135): this one's words did.
    rows[9]["text"] += " Please."
    draw(page, count(done=3, now=0), rows)
    settle(page, 60)
    assert page.evaluate("!message.isConnected") is True
    assert page.evaluate(SPOT, "image.2")["end"] == 0
    page.mouse.click(spot["x"], spot["y"])

    page.wait_for_function(f"!!{VIEWER}", timeout=2000)
    # Once there, the picture is as tall as it is again, whatever it was before.
    assert page.evaluate("""() => [...$('.transcript').children].find((c) => c.dataset.row === '9')
        .querySelector('figure').style.minHeight""") == ""
