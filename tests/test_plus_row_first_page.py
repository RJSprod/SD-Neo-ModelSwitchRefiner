"""Conversation+'s cards show their runs in one row from the first, in Chromium
(docs/28 §32).

2026-12-11: "lets make the gallery of reponse media in conversation default to
gallery view. right now it defaults to single and i dont like that." A card whose
call has run more than once -- Again, a count -- lays every run out in its row
with nothing pressed, and ▦ turns it to one run at a time. What one run at a time
gave on its own is kept in the row: it opens on the card's run, it keeps the run
being made in view until the reader moves the row by hand, and the run being
made shows Forge's live preview in its own place.

The room of ``tests/test_plus_page.py`` and the cards of
``tests/test_plus_versions_page.py``.
"""

from __future__ import annotations

import base64
import json

import pytest

from test_plus_attach_page import at_start, press_gallery, runs
from test_plus_batch_page import batch, with_pictures
from test_plus_page import browser, job, page, settle  # noqa: F401
from test_plus_versions_page import counted, press_turn, run, shown

# A card's row as it stands: its runs, the card's own, where it is scrolled to, and
# whether the card's run is in view -- every picture of it, within a pixel.
ROW = """(at) => { const card = $$('.job')[at || 0]; const strip = card.querySelector('.job-strip');
    if (!strip) return null;
    const row = strip.querySelector('.strip-row');
    const items = [...row.querySelectorAll('.strip-item')];
    const current = items.filter((item) => item.classList.contains('current'));
    const first = current[0];
    const last = current[current.length - 1];
    const right = last ? last.offsetLeft + last.offsetWidth : 0;
    return {runs: items.map((item) => item.dataset.run),
            current: current.map((item) => item.dataset.run),
            scroll: Math.round(row.scrollLeft), room: row.scrollWidth - row.clientWidth,
            seen: !!first && first.offsetLeft >= row.scrollLeft - 1 && right <= row.scrollLeft + row.clientWidth + 1,
            edge: Math.max(0, Math.round(right - row.clientWidth)),
            mark: !strip.querySelector('.strip-mark').hidden,
            notes: items.map((item) => (item.querySelector('.strip-note') || {}).textContent || ''),
            media: !card.querySelector('.job-media').hidden,
            pressed: card.querySelector('.job-gallery').getAttribute('aria-pressed')}; }"""


# A picture twice as wide as it is tall: Forge's preview of a wide picture.
WIDE = "data:image/svg+xml;base64," + base64.b64encode(
    b"<svg xmlns='http://www.w3.org/2000/svg' width='40' height='20'>"
    b"<rect width='40' height='20' fill='#c33'/></svg>").decode()


def making(identifier, at):
    """Run ``at`` of the count whose first is j1, being made by Forge now."""
    return job(id=identifier, call="j1", seq=at, count_of="j1", run=at, state="running",
               state_text="Running…", over=False, outputs=[], started=100.0 + at,
               task=f"task(plus-{identifier})")


def count_of(page, made, now=None, size=6, busy=False, ended=()):
    """A count of ``size``: its first ``made`` runs done, those ``ended`` over with nothing
    made, ``now`` being made, the rest waiting."""
    jobs = {"j1": run("j1", 1, started=100.0)}
    for at in range(2, size + 1):
        identifier = f"j{at}"
        if at in ended:
            jobs[identifier] = dict(making(identifier, at), state="failed", state_text="Failed", over=True)
        else:
            jobs[identifier] = (making(identifier, at) if at == now
                                else counted(identifier, at, at <= made))
    ids = [f"j{at}" for at in range(1, size + 1)]
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": jobs, "busy": busy},
        [{"index": 0, "role": "user", "text": "Make a cat."},
         {"index": 1, "role": "assistant", "text": '<macro name="krea.cat">A cat</macro>', "plus_jobs": ids}]])
    settle(page, 150)


def jobs_now(page, **changed):
    """Some runs as the server says they are now: the card drawn again with them."""
    page.evaluate("""(changed) => { const plus = fake.view.conversation.plus;
        Object.assign(plus.jobs, changed); setPlus(plus); }""", changed)
    settle(page, 150)


HANDS = ["wheel", "rail", "scrubber held", "flick", "finger held"]


def by_hand(page, how):
    """The row moved back to its start by the reader's own hand: a wheel turned over
    it; a press on its scrubber's rail, let go at once; its handle dragged and held
    still before it is let go; a finger's flick, whose scroll comes after it lifts;
    a finger held on it longer than a moment, scrolling while it is down."""
    if how == "wheel":
        box = page.evaluate("""() => { const r = $('.strip-row').getBoundingClientRect();
            return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
        page.mouse.move(box["x"], box["y"])
        page.mouse.wheel(0, -4000)
    elif how == "rail":
        bar = page.evaluate("""() => { const r = $('.strip-scrubber').getBoundingClientRect();
            return {x: r.left + 2, y: r.top + r.height / 2}; }""")
        page.mouse.click(bar["x"], bar["y"])
    elif how == "scrubber held":
        handle = page.evaluate("""() => { const r = $('.strip-handle').getBoundingClientRect();
            const bar = $('.strip-scrubber').getBoundingClientRect();
            return {x: r.left + r.width / 2, y: bar.top + bar.height / 2, start: bar.left}; }""")
        page.mouse.move(handle["x"], handle["y"])
        page.mouse.down()
        page.mouse.move(handle["start"] - 40, handle["y"], steps=6)
        page.wait_for_timeout(700)
        page.mouse.up()
    elif how == "flick":
        page.evaluate("""() => { const row = $('.strip-row');
            row.dispatchEvent(new Event('touchstart', {bubbles: true}));
            row.scrollLeft = 0;
            row.dispatchEvent(new Event('touchend', {bubbles: true})); }""")
    else:
        page.evaluate("""() => { const row = $('.strip-row');
            row.dispatchEvent(new Event('touchstart', {bubbles: true})); row.scrollLeft = 0; }""")
        page.wait_for_timeout(700)
        page.evaluate("$('.strip-row').dispatchEvent(new Event('touchend', {bubbles: true}))")
    settle(page, 120)


# -- the row from the first ------------------------------------------------------- #


def test_again_lays_a_card_out_as_its_row_at_once(page):
    shown(page, ["j1"], {"j1": run("j1", 1)})
    # A call that ran once has nothing to lay out.
    assert page.evaluate("$('.job-strip')") is None
    page.evaluate("""() => { answers.act = {ok: true, job: {id: "j7", call: "j1", macro: "krea.cat",
        family: "krea2", kind: "image", state: "queued", state_text: "Queued", seq: 1, over: false,
        outputs: []}}; }""")
    page.evaluate("$('[data-job-act=again]').click()")
    settle(page, 150)
    found = page.evaluate(ROW, 0)
    assert found["runs"] == ["j1", "j7"] and found["current"] == ["j7"]
    assert found["notes"] == ["", "Not yet made"]
    assert found["media"] is False and found["pressed"] == "true"


def test_the_row_opens_on_the_cards_run(page):
    runs(page, 6)
    found = page.evaluate(ROW, 0)
    # The newest is the card's, at the row's far end: it opens there.
    assert found["current"] == ["j6"] and found["seen"]
    assert found["room"] > 0 and found["scroll"] == found["room"]
    assert found["mark"] is False


def test_a_row_whose_card_shows_its_first_run_opens_at_its_start(page):
    count_of(page, made=1)
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j1"] and found["scroll"] == 0 and found["seen"]


def test_each_run_of_a_count_that_starts_is_brought_into_view_by_as_little_as_it_takes(page):
    count_of(page, made=1)
    # The second and third start where the row shows them: it stays where it is.
    jobs_now(page, j2=counted("j2", 2, True), j3=making("j3", 3))
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j3"] and found["scroll"] == 0
    # A script's scroll is no hand of the reader's.
    at_start(page)
    # The fourth starts out of view: the row moves until it is in view, and no further.
    jobs_now(page, j3=counted("j3", 3, True), j4=making("j4", 4))
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j4"] and found["seen"] and found["mark"] is False
    assert found["scroll"] == found["edge"] > 0


@pytest.mark.parametrize("how", HANDS)
def test_a_row_moved_by_hand_stays_where_the_reader_put_it_until_the_mark(page, how):
    count_of(page, made=3, now=4)
    assert page.evaluate(ROW, 0)["current"] == ["j4"]
    by_hand(page, how)
    assert page.evaluate(ROW, 0)["scroll"] == 0
    # The fifth starts out of view: the row stays where the reader put it, and its
    # mark says where the card's run is.
    jobs_now(page, j4=counted("j4", 4, True), j5=making("j5", 5))
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j5"] and found["scroll"] == 0 and found["mark"] is True
    # The mark brings it into view, and the row follows the card's run again.
    page.evaluate("""() => $('.strip-mark').dispatchEvent(new PointerEvent('pointerdown', {bubbles: true,
        composed: true, pointerId: 1, pointerType: 'mouse', button: 0}))""")
    settle(page, 120)
    assert page.evaluate(ROW, 0)["seen"] is True
    at_start(page)
    jobs_now(page, j5=counted("j5", 5, True), j6=making("j6", 6))
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j6"] and found["seen"] and found["scroll"] == found["room"]


def test_a_turn_brings_its_run_into_view_wherever_the_hand_left_the_row(page):
    runs(page, 6)
    by_hand(page, "wheel")
    assert page.evaluate(ROW, 0)["scroll"] == 0
    press_turn(page, "-1")
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j5"] and found["seen"] and found["scroll"] == found["edge"] > 0


def test_a_turn_made_in_the_hands_moment_keeps_its_run_in_view_through_a_redraw(page):
    runs(page, 6)
    by_hand(page, "wheel")
    settle(page, 100)
    assert page.evaluate(ROW, 0)["scroll"] == 0
    # The reader's hand on the row, a turn, and the reply drawn again for a new
    # revision, with no frame between: the row the turn moved, moved in the page,
    # goes back to where the turn put it -- the turn ended the hand's moment.
    page.evaluate("""() => { const row = $('.strip-row');
        row.dispatchEvent(new WheelEvent('wheel', {deltaX: 1, bubbles: true}));
        $('.job-pager .job-turn[data-turn="-1"]').click();
        setPlus(fake.view.conversation.plus); }""")
    settle(page, 150)
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j5"] and found["seen"] and found["scroll"] == found["edge"] > 0


def test_a_turn_to_a_run_before_the_view_brings_it_in_from_the_left(page):
    runs(page, 6)
    found = page.evaluate(ROW, 0)
    assert found["scroll"] == found["room"] > 0
    # The runs in view at the far end need no move; the one before them does.
    turns = []
    for _ in range(3):
        press_turn(page, "-1")
        turns.append(page.evaluate(ROW, 0))
    assert [turn["current"] for turn in turns] == [["j5"], ["j4"], ["j3"]]
    assert turns[0]["scroll"] == turns[1]["scroll"] == found["room"]
    left = page.evaluate("$$('.strip-item').find((item) => item.dataset.run === 'j3').offsetLeft")
    assert turns[2]["seen"] and turns[2]["scroll"] == left < found["room"]


# -- the run being made ------------------------------------------------------------ #


def live_preview(page):
    """Forge's progress for the run being made, halfway, with a live preview."""
    page.route("**/internal/progress", lambda route: route.fulfill(content_type="application/json",
                                                                   body=json.dumps({
        "active": True, "queued": False, "completed": False, "progress": 0.5, "eta": 3.2,
        "live_preview": WIDE, "id_live_preview": 7, "textinfo": ""})))


def test_the_run_being_made_shows_forges_live_preview_in_its_place(page):
    live_preview(page)
    # The second ended with nothing: the third, being made, is not the first empty place.
    count_of(page, made=1, now=3, size=4, busy=True, ended=(2,))
    page.wait_for_function("$$('.job-preview').length === 1", timeout=8000)
    found = page.evaluate("""() => { const tile = $$('.strip-item').find((item) => item.dataset.run === 'j3');
        const shot = tile.querySelector('.job-preview');
        return {src: shot ? shot.getAttribute('src') : null,
                note: getComputedStyle(tile.querySelector('.strip-note')).display,
                inMedia: !!$('.job-media .job-preview'),
                tall: shot ? Math.round(shot.getBoundingClientRect().height) : 0,
                wide: Math.round(tile.getBoundingClientRect().width)}; }""")
    assert found["src"] == WIDE and found["inMedia"] is False
    # The words under it give way, and it fills its run's place, wide as it is; the
    # place holds it -- and nothing else, its run said by its title (docs/28 §35).
    assert found["note"] == "none" and abs(found["tall"] - found["wide"]) <= 2
    assert page.evaluate("""() => { const tile = $$('.strip-item').find((item) => item.dataset.run === 'j3');
        return [tile.querySelector('.job-preview').getBoundingClientRect().bottom
                    <= tile.getBoundingClientRect().bottom + 1,
                !tile.querySelector('.strip-label'), tile.title]; }""") == [True, True, "Run 3 · Not yet made"]
    # One run at a time, it is the card's own picture again -- and back in the row.
    press_gallery(page)
    assert page.evaluate("$('.job-media .job-preview').getAttribute('src')") == WIDE
    press_gallery(page)
    assert page.evaluate("""() => $$('.strip-item').find((item) => item.dataset.run === 'j3')
        .querySelector('.job-preview').getAttribute('src')""") == WIDE
    assert page.evaluate("$$('.job-preview').length") == 1
    # It made its picture: the picture takes its place, and the preview is gone.
    jobs_now(page, j3=counted("j3", 3, True))
    found = page.evaluate(ROW, 0)
    assert page.evaluate("$$('.job-preview').length") == 0
    assert found["notes"] == ["", "Nothing made", "", "Not yet made"]


def test_a_preview_that_came_while_one_run_at_a_time_showed_goes_into_the_row(page):
    count_of(page, made=1, now=3, size=4, ended=(2,))
    # One run at a time before Forge has shown anything: the preview is the card's own.
    press_gallery(page)
    assert page.evaluate(ROW, 0) is None
    live_preview(page)
    page.wait_for_function("!!$('.job-media .job-preview')", timeout=8000)
    # The row again: the preview leaves the card's hidden picture for its run's place.
    press_gallery(page)
    assert page.evaluate("""() => {
        const tile = $$('.strip-item').find((item) => item.dataset.run === 'j3');
        const shot = tile.querySelector('.job-preview');
        return [shot ? shot.getAttribute('src') : null, !!$('.job-media .job-preview'),
                $$('.job-preview').length]; }""") == [WIDE, False, 1]


def test_a_run_that_ends_with_nothing_says_so_in_the_row(page):
    count_of(page, made=1, now=2, size=3)
    assert page.evaluate(ROW, 0)["notes"] == ["", "Not yet made", "Not yet made"]
    jobs_now(page, j2=dict(making("j2", 2), state="failed", state_text="Failed", over=True))
    assert page.evaluate(ROW, 0)["notes"] == ["", "Nothing made", "Not yet made"]
    # A run with nothing to show keeps a place as tall as a picture's -- the picture and
    # the 5 px its bar is drawn in, no more, so the row is no taller than its pictures --
    # and says which run it is by its title, to a pointer and to a screen reader alike
    # (docs/28 §35).
    tiles = page.evaluate("""() => { const card = $$('.job')[0];
        const frame = card.querySelector('.strip-item:not(.empty) .job-frame').getBoundingClientRect().height;
        return [...card.querySelectorAll('.strip-item')].map((item) =>
            [item.getBoundingClientRect().height - frame, item.title, item.getAttribute('aria-label')]); }""")
    assert all(4 <= tile[0] <= 6 for tile in tiles), tiles
    assert [tile[1:] for tile in tiles[1:]] == [["Run 2 · Nothing made", "Run 2 · Nothing made"],
                                                ["Run 3 · Not yet made", "Run 3 · Not yet made"]]


# -- one run at a time ------------------------------------------------------------- #


def test_one_run_at_a_time_is_kept_for_that_card_alone(page):
    shown(page, ["j1", "j2", "j5", "j6"],
          {"j1": run("j1", 1), "j2": run("j2", 2), "j5": run("j5", 3, call="j5"), "j6": run("j6", 4, call="j5")},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')
    assert [page.evaluate(ROW, at)["current"] for at in (0, 1)] == [["j2"], ["j6"]]
    page.evaluate("$$('.job-gallery')[0].click()")
    settle(page, 150)
    assert page.evaluate(ROW, 0) is None
    assert page.evaluate("[!$$('.job')[0].querySelector('.job-media').hidden, "
                         "$$('.job-gallery')[0].getAttribute('aria-pressed')]") == [True, "false"]
    assert page.evaluate(ROW, 1)["current"] == ["j6"]
    # Another run of that card's call: still one at a time, showing the new run.
    page.evaluate("""() => { answers.act = {ok: true, job: {id: "j7", call: "j1", macro: "krea.cat",
        family: "krea2", kind: "image", state: "queued", state_text: "Queued", seq: 1, over: false,
        outputs: []}}; }""")
    page.evaluate("$$('[data-job-act=again]')[0].click()")
    settle(page, 150)
    assert page.evaluate(ROW, 0) is None
    assert page.evaluate("[$$('.job')[0].dataset.job, $$('.job')[0].querySelector('.job-run').textContent]") \
        == ["j7", "Run 3 of 3"]
    assert page.evaluate(ROW, 1)["current"] == ["j6"]


def test_a_run_that_starts_while_the_row_is_out_of_sight_is_in_view_once_it_shows(page):
    count_of(page, made=3, now=4)
    assert page.evaluate(ROW, 0)["seen"] is True
    # Out of sight -- the room put away -- the fifth starts.
    page.evaluate("document.getElementById('mc-plus-room').style.display = 'none'")
    jobs_now(page, j5=making("j5", 5))
    page.evaluate("document.getElementById('mc-plus-room').style.display = ''")
    jobs_now(page)
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j5"] and found["seen"] and found["scroll"] == found["edge"] > 0
    # A new revision draws its reply again: the row stays where it was put.
    jobs_now(page)
    assert page.evaluate(ROW, 0)["scroll"] == found["scroll"]


def test_a_new_revision_keeps_the_row_where_the_reader_left_it(page):
    """The room draws a reply again for each revision, and a row moved in the page
    loses its scroll without a word: the reader's place is put back."""
    count_of(page, made=3, now=4)
    placed = page.evaluate(ROW, 0)
    assert placed["scroll"] == placed["edge"] > 100
    box = page.evaluate("""() => { const r = $('.strip-row').getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    page.mouse.move(box["x"], box["y"])
    page.mouse.wheel(0, -60)
    page.wait_for_timeout(600)
    left = page.evaluate(ROW, 0)["scroll"]
    assert left == placed["scroll"] - 60
    jobs_now(page)
    jobs_now(page)
    assert page.evaluate(ROW, 0)["scroll"] == left


def test_a_runs_whole_batch_is_brought_into_view(page):
    with_pictures(page)
    shown(page, ["j1", "j2"], {"j1": batch("j1", 3, size=(3, 1)),
                               "j2": batch("j2", 3, seq=2, first=4, size=(3, 1))})
    found = page.evaluate(ROW, 0)
    # The card's run is the second, all three of its pictures: in view together.
    assert found["current"] == ["j2", "j2", "j2"] and found["seen"]
    assert found["scroll"] == found["room"] > 0


def test_where_the_row_is_moved_to_holds_through_a_redraw_in_the_same_moment(page):
    count_of(page, made=3, now=4)
    # The fifth starts and a new revision draws the reply again, with no frame between.
    page.evaluate("""(j5) => { const plus = fake.view.conversation.plus; plus.jobs.j5 = j5;
        setPlus(plus); setPlus(plus); }""", making("j5", 5))
    settle(page, 150)
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j5"] and found["seen"] and found["scroll"] == found["edge"]
    # The same for the mark's: moved by hand, the sixth started, then the mark and a revision.
    by_hand(page, "wheel")
    jobs_now(page, j6=making("j6", 6))
    assert page.evaluate(ROW, 0)["mark"] is True
    page.evaluate("""() => { $('.strip-mark').dispatchEvent(new PointerEvent('pointerdown', {bubbles: true,
        composed: true, pointerId: 1, pointerType: 'mouse', button: 0})); setPlus(fake.view.conversation.plus); }""")
    settle(page, 150)
    assert page.evaluate(ROW, 0)["seen"] is True


def test_a_row_in_the_readers_hand_is_left_to_it_when_the_cards_are_drawn(page):
    count_of(page, made=3, now=4)
    placed = page.evaluate(ROW, 0)["scroll"]
    # A finger on the row has moved it, and the cards are drawn before its scroll is heard.
    page.evaluate("""() => { const row = $('.strip-row');
        row.dispatchEvent(new Event('touchstart', {bubbles: true}));
        row.scrollLeft = 40; fake.announce(); }""")
    settle(page, 120)
    assert page.evaluate(ROW, 0)["scroll"] == 40 != placed
    # The finger gone and its moment over, the reply drawn again for a new revision
    # moves the row in the page: it goes back to where the finger left it.
    page.evaluate("$('.strip-row').dispatchEvent(new Event('touchend', {bubbles: true}))")
    page.wait_for_timeout(500)
    page.evaluate("setPlus(fake.view.conversation.plus)")
    settle(page, 80)
    assert page.evaluate(ROW, 0)["scroll"] == 40


def test_a_fling_that_outlasts_the_hands_moment_is_never_cut(page):
    count_of(page, made=3, now=4)
    # The finger lifts, and the row goes on moving by itself, each frame from where the
    # last one left it, for most of a second -- the cards drawn twice while it does, the
    # second time well past the hand's own moment, each before that frame's scroll has
    # been heard. A fling put back by even one frame's move would end short.
    moved = page.evaluate("""() => new Promise((done) => { const row = $('.strip-row');
        row.dispatchEvent(new Event('touchstart', {bubbles: true}));
        row.dispatchEvent(new Event('touchend', {bubbles: true}));
        const from = row.scrollLeft; const began = performance.now(); let step = 0; let late = false;
        const go = () => { step += 1; row.scrollLeft -= 3;
            if (step === 10) fake.announce();
            if (!late && performance.now() - began > 650) { late = true; fake.announce(); }
            if (step < 50 || !late) requestAnimationFrame(go);
            else setTimeout(() => done([from, row.scrollLeft, step]), 50); };
        requestAnimationFrame(go); })""")
    assert moved[0] >= 3 * moved[2] and moved[1] == moved[0] - 3 * moved[2]
