"""Conversation+'s cards show their runs in one row from the first, in Chromium
(docs/28 §32).

2026-12-11: "lets make the gallery of reponse media in conversation default to
gallery view. right now it defaults to single and i dont like that." A card whose
call has run more than once -- Again, a count -- lays every run out in its row
with nothing pressed. What one run at a time gave on its own is kept in the row: it
opens on the card's run, it keeps the run being made in view until the reader moves
the row by hand, and the run being made shows Forge's live preview in its own place.

Since 2026-12-21 the row is the reply's one gallery (docs/28 §91.4): every picture
of every run of every call, always shown, the card under it the run selected -- the
one tapped, else the one being made, followed as each starts, else the newest made.
The ▦ that turned a card to one run at a time is gone, and with it the pager's
turns: a tap on a tile is the reader's way to another run.

The room of ``tests/test_plus_page.py`` and the cards of
``tests/test_plus_versions_page.py``.
"""

from __future__ import annotations

import base64
import json

import pytest

from test_plus_attach_page import at_start, runs
from test_plus_batch_page import batch, with_pictures
from test_plus_page import browser, job, page, settle  # noqa: F401
from test_plus_versions_page import counted, run, shown, tap_run

# A card's row as it stands: its runs, the card's own, where it is scrolled to, and
# whether the card's run is in view -- every picture of it, within a pixel. A tile
# with nothing to show says why: waiting for its picture, or nothing made.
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
            notes: items.map((item) => (item.querySelector('.strip-note, .strip-wait-words') || {})
                .textContent || ''),
            media: !card.querySelector('.job-media').hidden}; }"""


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
    """The row moved back to its start by the reader's own hand: a sideways wheel
    over it (an upright one is the conversation's, docs/28 §97); a press on its scrubber's rail, let go at once; its handle dragged and held
    still before it is let go; a finger's flick, whose scroll comes after it lifts;
    a finger held on it longer than a moment, scrolling while it is down."""
    if how == "wheel":
        box = page.evaluate("""() => { const r = $('.strip-row').getBoundingClientRect();
            return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
        page.mouse.move(box["x"], box["y"])
        page.mouse.wheel(-4000, 0)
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


def test_again_lays_its_run_out_in_the_row_at_once(page):
    shown(page, ["j1"], {"j1": run("j1", 1)})
    # A call that ran once is its gallery's one picture: the row from the first, the
    # card's own picture hidden under it (docs/28 §91.4).
    found = page.evaluate(ROW, 0)
    assert (found["runs"], found["current"], found["media"]) == (["j1"], ["j1"], False)
    page.evaluate("""() => { answers.act = {ok: true, job: {id: "j7", call: "j1", macro: "krea.cat",
        family: "krea2", kind: "image", state: "queued", state_text: "Queued", seq: 1, over: false,
        outputs: []}}; }""")
    page.evaluate("$('[data-job-act=again]').click()")
    settle(page, 150)
    found = page.evaluate(ROW, 0)
    assert found["runs"] == ["j1", "j7"]
    assert found["notes"] == ["", "Waiting for image"]
    assert found["media"] is False
    # Once it is being made, the card follows it.
    page.evaluate("""(j7) => { const plus = fake.view.conversation.plus; plus.jobs.j7 = j7;
        const rows = fake.view.conversation.messages; rows[1].plus_jobs = ["j1", "j7"];
        setPlus(plus, rows); }""", job(id="j7", call="j1", seq=7, state="running", state_text="Running",
                                       over=False, outputs=[]))
    settle(page, 150)
    found = page.evaluate(ROW, 0)
    assert found["runs"] == ["j1", "j7"] and found["current"] == ["j7"] and found["seen"]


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
    # Three across and not four: square cells (docs/28 §105).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(160)")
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


def cut_spot(page, run_id):
    """The middle of the part of a run's tile the row shows: a tile its edge cuts."""
    return page.evaluate("""(id) => { const row = $('.strip-row').getBoundingClientRect();
        const r = $$('.strip-item').find((item) => item.dataset.run === id)
            .querySelector('.job-frame').getBoundingClientRect();
        const left = Math.max(r.left, row.left); const right = Math.min(r.right, row.right);
        return {x: (left + right) / 2, y: r.top + r.height / 2, shown: right - left}; }""", run_id)


def test_a_tap_on_a_run_the_row_cuts_brings_it_in_by_as_little_as_it_takes(page):
    """Was a turn of the pager to a run before the view, which brought it in from the
    left: a tap on a tile is how the reader turns the card now (docs/28 §91.4), and a
    tile the row's edge cuts is brought into view as a turn's run was."""
    runs(page, 6)
    found = page.evaluate(ROW, 0)
    assert found["scroll"] == found["room"] > 0
    # Put, as a script does, so the row's left edge cuts the third through its middle.
    left = page.evaluate("$$('.strip-item').find((item) => item.dataset.run === 'j3').offsetLeft")
    wide = page.evaluate("$$('.strip-item').find((item) => item.dataset.run === 'j3').offsetWidth")
    page.evaluate("(to) => { $('.strip-row').scrollLeft = to; }", left + wide // 2)
    settle(page, 80)
    placed = page.evaluate(ROW, 0)["scroll"]
    assert placed == left + wide // 2
    # A run in view needs no move.
    tap_run(page, "j4")
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j4"] and found["scroll"] == placed
    # The cut one comes in from the left, and no further.
    spot = cut_spot(page, "j3")
    assert spot["shown"] > 20
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 450)
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j3"] and found["seen"] and found["scroll"] == left


# -- the run being made ------------------------------------------------------------ #


def live_preview(page):
    """Forge's progress for the run being made, halfway, with a live preview it sends
    whether asked or not."""
    page.route("**/internal/progress", lambda route: route.fulfill(content_type="application/json",
                                                                   body=json.dumps({
        "active": True, "queued": False, "completed": False, "progress": 0.5, "eta": 3.2,
        "live_preview": WIDE, "id_live_preview": 7, "textinfo": ""})))


def test_the_run_being_made_keeps_its_frame_and_shows_no_live_preview(page):
    """A tile is empty until its own picture comes (2026-12-21: "the media should all be
    empty until real content arrives"): Forge's live preview, which for an edit looks like
    the picture it starts from, is drawn nowhere -- the frame stays, saying it waits."""
    live_preview(page)
    # The second ended with nothing: the third is being made.
    count_of(page, made=1, now=3, size=4, busy=True, ended=(2,))
    page.wait_for_function("$('.job-fill') && $('.job-fill').style.width === '50%'", timeout=8000)
    found = page.evaluate("""() => { const tile = $$('.strip-item').find((item) => item.dataset.run === 'j3');
        return {previews: $$('.job-preview').length, pictures: tile.querySelectorAll('img').length,
                frame: getComputedStyle(tile.querySelector('.strip-wait')).display,
                title: tile.title}; }""")
    assert found == {"previews": 0, "pictures": 0, "frame": "flex",
                     "title": "Picture 3 · Waiting for image"}
    # It made its picture: the picture takes its place.
    jobs_now(page, j3=counted("j3", 3, True))
    found = page.evaluate(ROW, 0)
    assert page.evaluate("$$('.job-preview').length") == 0
    assert found["notes"] == ["", "Nothing made", "", "Waiting for image"]


def test_a_run_that_ends_with_nothing_says_so_in_the_row(page):
    count_of(page, made=1, now=2, size=3)
    assert page.evaluate(ROW, 0)["notes"] == ["", "Waiting for image", "Waiting for image"]
    jobs_now(page, j2=dict(making("j2", 2), state="failed", state_text="Failed", over=True))
    assert page.evaluate(ROW, 0)["notes"] == ["", "Nothing made", "Waiting for image"]
    # A run with nothing to show keeps a place as tall as a picture's -- the picture and
    # the 5 px its bar is drawn in, no more, so the row is no taller than its pictures --
    # and says which run it is by its title, to a pointer and to a screen reader alike
    # (docs/28 §35).
    tiles = page.evaluate("""() => { const card = $$('.job')[0];
        const frame = card.querySelector('.strip-item:not(.empty) .job-frame').getBoundingClientRect().height;
        return [...card.querySelectorAll('.strip-item')].map((item) =>
            [item.getBoundingClientRect().height - frame, item.title, item.getAttribute('aria-label')]); }""")
    assert all(4 <= tile[0] <= 6 for tile in tiles), tiles
    assert [tile[1:] for tile in tiles[1:]] == [["Picture 2 · Nothing made", "Picture 2 · Nothing made"],
                                                ["Picture 3 · Waiting for image", "Picture 3 · Waiting for image"]]


def test_a_run_that_made_nothing_says_why_in_its_frame(page):
    """2026-12-24: "the last image didnt even render!" The reason was in the card under the
    gallery, which was not open."""
    why = ("The conversation filled the model's context (16,384 tokens) before this call was "
           "finished, so it was not run. Raise the context in LLM Studio \u2192 Setup, then "
           "Retry the reply.")
    count_of(page, made=1, now=2, size=3)
    jobs_now(page, j2=dict(making("j2", 2), state="not_started", state_text="Not started",
                           over=True, error=why))
    look = """() => { const tile = $$('.strip-item').find((item) => item.dataset.run === 'j2');
        const frame = tile.querySelector('.strip-wait'), said = tile.querySelector('.strip-why');
        const box = frame.getBoundingClientRect(), text = said.getBoundingClientRect();
        return {words: said.textContent, title: tile.title, shown: text.height > 0,
                inside: text.top >= box.top && text.bottom <= box.bottom && text.width <= box.width,
                square: Math.abs(box.width - box.height) <= 1}; }"""
    found = page.evaluate(look)
    assert found == {"words": why, "title": "Picture 2 \u00b7 Nothing made: " + why,
                     "shown": True, "inside": True, "square": True}
    # In a tile too small for a sentence its title alone says it.
    page.evaluate("""() => $$('.job-strip').forEach((strip) =>
        strip.style.setProperty('--strip-tile', '100px'))""")
    settle(page, 100)
    assert page.evaluate(look)["shown"] is False


# -- the row in the page ----------------------------------------------------------- #


def test_a_run_that_starts_while_the_row_is_out_of_sight_is_in_view_once_it_shows(page):
    count_of(page, made=3, now=4)
    assert page.evaluate(ROW, 0)["seen"] is True
    # Out of sight -- the room put away -- the fourth ends and the fifth starts (one
    # lane: one run of a count is made at a time, and the card follows it).
    page.evaluate("document.getElementById('mc-plus-room').style.display = 'none'")
    jobs_now(page, j4=counted("j4", 4, True), j5=making("j5", 5))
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
    page.mouse.wheel(-60, 0)
    page.wait_for_timeout(600)
    left = page.evaluate(ROW, 0)["scroll"]
    assert left == placed["scroll"] - 60
    jobs_now(page)
    jobs_now(page)
    assert page.evaluate(ROW, 0)["scroll"] == left


def test_a_runs_whole_batch_is_brought_into_view(page):
    # A run of three across, and not the two runs together (§97).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    with_pictures(page)
    shown(page, ["j1", "j2"], {"j1": batch("j1", 3, size=(3, 1)),
                               "j2": batch("j2", 3, seq=2, first=4, size=(3, 1))})
    found = page.evaluate(ROW, 0)
    # The card's run is the second, all three of its pictures: in view together.
    assert found["current"] == ["j2", "j2", "j2"] and found["seen"]
    assert found["scroll"] == found["room"] > 0


def test_where_the_row_is_moved_to_holds_through_a_redraw_in_the_same_moment(page):
    count_of(page, made=3, now=4)
    # The fourth ends, the fifth starts and a new revision draws the reply again, with no
    # frame between.
    page.evaluate("""([j4, j5]) => { const plus = fake.view.conversation.plus; plus.jobs.j4 = j4;
        plus.jobs.j5 = j5; setPlus(plus); setPlus(plus); }""", [counted("j4", 4, True), making("j5", 5)])
    settle(page, 150)
    found = page.evaluate(ROW, 0)
    assert found["current"] == ["j5"] and found["seen"] and found["scroll"] == found["edge"]
    # The same for the mark's: moved by hand, the sixth started, then the mark and a revision.
    by_hand(page, "wheel")
    jobs_now(page, j5=counted("j5", 5, True), j6=making("j6", 6))
    assert page.evaluate(ROW, 0)["current"] == ["j6"]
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
