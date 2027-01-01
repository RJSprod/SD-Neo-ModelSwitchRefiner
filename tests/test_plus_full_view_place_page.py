"""Conversation+'s room keeps the reader's place, in Chromium.

2026-12-13, of the full-screen view: "I often generate with multiple size or count.
While the images are still generating, i might open one, and when exit it doesnt
always return to the expectd position ... exiting the full media view should always
return me aback to the place i was at. Its possible the view has grown since i
opened because new content coming in ... Double click to open, double click again to
return (even if i swipe through the media, just return to the original position)";
and of the room as a whole: "If i am not scroll locked to the bottom, nothing should
auto scroll or force the position to jump. Only user action should! ... Sometimes,
just submitting a reply causing a scroll jump! ... It should either stay docked or
move when i move it!"

Since 2026-12-21 the view over a picture is left by its ✕ Back zone, not a second
double tap: a tap there is its zone's at once (docs/28 §91.5).

The room of ``tests/test_plus_page.py``, fitted to the window as LLM Studio fits it,
so the browser's full screen -- a window grown, then given back -- reaches it.
"""

from __future__ import annotations

import base64

from test_plus_page import browser, job, page, settle  # noqa: F401
from test_plus_versions_page import VIEWER, counted, double_tap, run

# LLM Studio fits the room to the window (llm_studio.js, `fitOne`): the full screen's
# window is a taller room.
FITTED = "#mc-plus-room { height: calc(100vh - 120px) !important; }"

LATE = "data:image/svg+xml;base64," + base64.b64encode(
    b"<svg xmlns='http://www.w3.org/2000/svg' width='320' height='240'>"
    b"<rect width='320' height='240' fill='#36c'/></svg>").decode()

# A message's own picture arrives a moment after it is asked for, as the page's store
# hands one over once fetched; a card's arrives at once.
LATE_OWN = """(late) => { const own = window.fake.picture;
    window.fake.picture = (address) => address.indexOf('/picture/') !== -1
        ? (calls.push(['picture', address]), new Promise((resolve) => setTimeout(() => resolve(late), 250)))
        : own(address); }"""

# Where a picture of the room is: its top from the transcript's, its left from its
# row's when it is in one, the row's scroll, and whether the room is docked.
SPOT = """(media) => { const t = $('.transcript');
    const figure = $$('figure[data-media="' + media + '"]').find((f) => f.getClientRects().length);
    const strip = figure && figure.closest('.strip-row');
    const box = t.getBoundingClientRect();
    return {top: figure ? Math.round(figure.getBoundingClientRect().top - box.top) : null,
            left: strip ? Math.round(figure.getBoundingClientRect().left - strip.getBoundingClientRect().left) : null,
            row: strip ? Math.round(strip.scrollLeft) : null,
            end: Math.round(t.scrollHeight - t.scrollTop - t.clientHeight),
            jump: !$('.jump').hidden}; }"""

IDS = [f"j{at}" for at in range(1, 7)]
WORDS = " ".join(["Words to scroll past."] * 14)


def making(identifier, at):
    """Run ``at`` of the count whose first is j1, being made by Forge now (as
    ``test_plus_row_first_page`` makes one)."""
    return job(id=identifier, call="j1", seq=at, count_of="j1", run=at, state="running",
               state_text="Running…", over=False, outputs=[], started=100.0 + at,
               task=f"task(plus-{identifier})")


def count(done, now):
    """A count of six on one card: the first ``done`` made, ``now`` being made, the
    rest waiting."""
    jobs = {"j1": run("j1", 1, count_of="j1", run=1, started=100.0)}
    for at in range(2, 7):
        identifier = f"j{at}"
        jobs[identifier] = making(identifier, at) if at == now else counted(identifier, at, at <= done)
    return jobs


def thread(after=6, own=False, ids=IDS, reply=""):
    """Words, a reply making a count of cats -- its own ``reply`` words before its
    call -- and ``after`` messages more."""
    rows = [{"index": 0, "role": "user", "text": "Hello."}]
    if own:
        rows[0]["attachment"] = {"url": "/model-chain/conversation/v2/picture/a1", "available": True}
    for at in range(1, 7):
        rows.append({"index": at, "role": "assistant" if at % 2 else "user", "text": WORDS})
    rows.append({"index": 7, "role": "user", "text": "Make me six cats."})
    rows.append({"index": 8, "role": "assistant", "text": reply + '<macro name="krea.cat">A cat</macro>',
                 "plus_jobs": ids})
    for at in range(9, 9 + after):
        rows.append({"index": at, "role": "user" if at % 2 else "assistant", "text": WORDS})
    return rows


def draw(page, jobs, rows):
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": jobs}, rows])


def opened(page, jobs, rows, own=False):
    page.add_style_tag(content=FITTED)
    if own:
        page.evaluate(LATE_OWN, LATE)
    page.evaluate("openPlus()")
    draw(page, jobs, rows)
    settle(page, 400)
    page.wait_for_function("$$('.strip-item figure[data-media=\"image.2\"] img[src]').length >= 1")


def wheel_to(page, media):
    """The reader's own wheel brings the picture to the middle of the room."""
    box = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect(); "
                        "return {x: r.left + r.width / 2, y: r.top + r.height / 2, top: r.top, bottom: r.bottom}; }")
    for _ in range(40):
        found = page.evaluate(SPOT, media)
        middle = found["top"] + box["top"]
        if box["top"] + 60 < middle < box["bottom"] - 160:
            break
        page.mouse.move(box["x"], box["y"])
        page.mouse.wheel(0, -100 if middle < box["top"] + 60 else 100)
        settle(page, 60)
    # The wheel's own scroll and its hand let go of.
    settle(page, 450)


def double_tap_on(page, media):
    centre = page.evaluate("""(media) => { const figure = $$('figure[data-media="' + media + '"]')
            .find((f) => f.getClientRects().length);
        const r = figure.getBoundingClientRect(); return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""",
                           media)
    double_tap(page, centre["x"], centre["y"])
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 150)


def leave_by_back(page):
    """Out of the view over a picture: its ✕ Back, the top middle zone. Since
    2026-12-21 a tap over a picture is its zone's at once, never the first of a double
    tap ("the middle top row should return to conversation view", docs/28 §91.5)."""
    spot = page.evaluate(f"""() => {{ const r = {VIEWER}.shadowRoot.querySelector('.z-tm').getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}""")
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!{VIEWER}")


def test_a_count_still_making_comes_back_to_the_picture_it_was_opened_on(page):
    jobs = count(done=2, now=3)
    opened(page, jobs, thread())
    wheel_to(page, "image.2")
    before = page.evaluate(SPOT, "image.2")
    assert before["jump"] is True and before["end"] > 200

    double_tap_on(page, "image.2")
    # Through the view's others; the count goes on and lists a run more, the reply
    # after it grows and two messages come; the browser's full screen is a taller
    # window.
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    jobs = count(done=4, now=5)
    jobs["j7"] = counted("j7", 7, False)
    rows = thread(after=8, ids=IDS + ["j7"], reply=WORDS + " ")
    rows[9]["text"] += " " + WORDS
    draw(page, jobs, rows)
    settle(page, 200)
    page.set_viewport_size({"width": 1000, "height": 920})
    settle(page, 200)
    page.keyboard.press("ArrowLeft")
    leave_by_back(page)
    page.set_viewport_size({"width": 1000, "height": 760})
    settle(page, 900)

    after = page.evaluate(SPOT, "image.2")
    assert (after["top"], after["left"], after["row"]) == (before["top"], before["left"], before["row"])
    assert after["jump"] is True
    # Made while it showed, and in the room.
    assert page.evaluate("$$('.strip-item figure[data-media=\"image.4\"]').length") == 1


def test_a_room_docked_at_its_end_comes_back_to_the_picture_when_more_came(page):
    jobs = count(done=2, now=3)
    opened(page, jobs, thread(after=0))
    assert page.evaluate(SPOT, "image.2")["end"] == 0
    before = page.evaluate(SPOT, "image.2")

    double_tap_on(page, "image.2")
    jobs = count(done=3, now=4)
    draw(page, jobs, thread(after=3))
    settle(page, 300)
    leave_by_back(page)
    settle(page, 900)

    after = page.evaluate(SPOT, "image.2")
    assert after["top"] == before["top"]
    # Not at the end any more: what came is below, and Jump to latest says so.
    assert after["end"] > 100 and after["jump"] is True


def test_the_window_grown_as_the_view_opens_is_not_the_readers_scroll(page):
    """The browser's full screen grows the window within a moment of the tap that
    opened the view, while that tap's hand is still counted: the room it makes
    taller is the layout's, and docks nothing."""
    opened(page, count(done=2, now=3), thread(after=0))
    before = page.evaluate(SPOT, "image.2")
    centre = page.evaluate("""() => { const figure = $$('figure[data-media="image.2"]')
            .find((f) => f.getClientRects().length);
        const r = figure.getBoundingClientRect(); return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    double_tap(page, centre["x"], centre["y"])
    page.set_viewport_size({"width": 1000, "height": 980})
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 100)
    rows = thread(after=0)
    rows.append({"index": 9, "role": "user", "text": "One more."})
    draw(page, count(done=3, now=4), rows)
    settle(page, 300)
    leave_by_back(page)
    # The browser gives the window back a moment after its full screen has gone.
    settle(page, 150)
    page.set_viewport_size({"width": 1000, "height": 760})
    settle(page, 900)

    after = page.evaluate(SPOT, "image.2")
    assert after["top"] == before["top"] and after["jump"] is True and after["end"] > 0


def test_a_window_grown_under_a_reader_near_the_end_does_not_dock_them(page):
    """A phone's bar going, a window made taller: the room grows, and a reader a
    little above the end is put at it by the browser -- which is not theirs, so
    what comes after does not take them along."""
    opened(page, count(done=2, now=3), thread(after=2))
    box = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect(); "
                        "return [r.left + r.width / 2, r.top + r.height / 2]; }")
    page.mouse.move(*box)
    page.mouse.wheel(0, -60)
    settle(page, 500)
    assert 20 < page.evaluate(SPOT, "image.2")["end"] < 120

    page.set_viewport_size({"width": 1000, "height": 960})
    settle(page, 300)
    page.set_viewport_size({"width": 1000, "height": 760})
    settle(page, 200)
    held = page.evaluate(SPOT, "image.2")
    draw(page, count(done=3, now=4), thread(after=5))
    settle(page, 400)
    after = page.evaluate(SPOT, "image.2")

    assert after["top"] == held["top"] and after["jump"] is True and after["end"] > 200


def test_a_room_docked_at_its_end_stays_docked_when_nothing_came(page):
    opened(page, count(done=2, now=3), thread(after=0))
    double_tap_on(page, "image.2")
    leave_by_back(page)
    settle(page, 900)
    assert page.evaluate(SPOT, "image.2")["end"] == 0
    assert page.evaluate(SPOT, "image.2")["jump"] is False

    # And it follows what comes next.
    draw(page, count(done=3, now=4), thread(after=2))
    settle(page, 400)
    assert page.evaluate(SPOT, "image.2")["end"] == 0


def test_away_from_the_end_a_redraw_with_a_picture_arriving_late_above_moves_nothing(page):
    jobs = count(done=2, now=3)
    opened(page, jobs, thread(own=True), own=True)
    settle(page, 400)
    wheel_to(page, "image.2")
    before = page.evaluate(SPOT, "image.2")

    # The first message, above the reader, is drawn again -- its words changed -- and its
    # picture comes a moment later. Looked at while it is on its way and after.
    page.evaluate("""() => { fake.view.conversation.conversation.revision = 'r2';
        fake.view.conversation.messages[0].text = 'Hallo.'; fake.announce(); }""")
    settle(page, 120)
    while_late = page.evaluate(SPOT, "image.2")
    settle(page, 500)
    after = page.evaluate(SPOT, "image.2")

    assert page.evaluate("calls.filter((c) => c[0] === 'picture' && c[1].indexOf('/picture/') !== -1).length") >= 2
    assert while_late["top"] == before["top"]
    assert after["top"] == before["top"] and after["jump"] is True


def test_a_reader_inside_a_tall_reply_keeps_its_picture_where_it_is(page):
    """The top of the view in a reply taller than it: the picture in view is the
    place, so words added to the reply above it -- carried on, drawn again -- leave
    it where it is."""
    opened(page, count(done=2, now=3), thread(after=4, reply=WORDS + " " + WORDS + " "))
    box = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect(); "
                        "return {x: r.left + r.width / 2, y: r.top + r.height / 2, top: r.top}; }")
    page.mouse.move(box["x"], box["y"])
    for _ in range(40):
        found = page.evaluate(SPOT, "image.2")
        if 0 < found["top"] < 80:
            break
        page.mouse.wheel(0, -40 if found["top"] < 0 else 40)
        settle(page, 60)
    settle(page, 450)
    before = page.evaluate(SPOT, "image.2")
    assert 0 < before["top"] < 80
    assert page.evaluate("""() => { const t = $('.transcript').getBoundingClientRect().top;
        const reply = $$('.transcript > *').find((row) => row.dataset.row === '8');
        return reply.getBoundingClientRect().top < t; }""")

    draw(page, count(done=2, now=3), thread(after=4, reply=WORDS + " " + WORDS + " " + WORDS + " "))
    settle(page, 400)
    after = page.evaluate(SPOT, "image.2")
    assert after["top"] == before["top"] and after["jump"] is True


def test_sending_away_from_the_end_stays_and_sending_docked_stays_docked(page):
    opened(page, count(done=2, now=3), thread())
    wheel_to(page, "image.2")
    before = page.evaluate(SPOT, "image.2")
    box = page.locator("#mc-plus-room .input")
    box.click()
    box.type("another one")
    page.keyboard.press("Enter")
    settle(page, 300)
    assert page.evaluate("calls.filter((c) => c[0] === 'submit').length") == 1
    after = page.evaluate(SPOT, "image.2")
    assert after["top"] == before["top"] and after["jump"] is True

    # The reader's own wheel to the end docks it; a message sent then stays docked.
    box_at = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect(); "
                           "return [r.left + r.width / 2, r.top + r.height / 2]; }")
    page.mouse.move(*box_at)
    for _ in range(20):
        if page.evaluate(SPOT, "image.2")["end"] == 0:
            break
        page.mouse.wheel(0, 400)
        settle(page, 120)
    settle(page, 400)
    assert page.evaluate(SPOT, "image.2")["end"] == 0
    box.click()
    box.type("and one more")
    page.keyboard.press("Enter")
    settle(page, 200)
    draw(page, count(done=3, now=4), thread(after=8))
    settle(page, 400)
    assert page.evaluate(SPOT, "image.2")["end"] == 0
    assert page.evaluate(SPOT, "image.2")["jump"] is False
