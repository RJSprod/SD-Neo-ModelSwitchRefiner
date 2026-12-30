"""Conversation+ while pictures are being made: full screen hears what comes, a reply's
gallery stays where the reader has it, in one row or two, and the Gallery is read a
conversation at a time (docs/28 §131).

The user, 2026-12-30: "if I'm in full screen while new images are being generated for a
reply, I can't get to the newest image. I have to exit and then return"; "I want to see the
content populated in place, I should not be scrolled when new content arrives. Stay in
view"; "I also keep getting signal is aborted without reason when I try to open gallery";
"I'd like a "row" button that toggle two rows of gallery so I can see more content. The
scale scrubber should work on both as one control."

The room is drawn as ``test_plus_page`` draws it, in Chromium.
"""

from __future__ import annotations

import pytest

from test_plus_family_page import TestTheStrip as Strip
from test_plus_gallery_page import GROUPS, LAYER, gallery, serve_gallery
from test_plus_page import browser, job, page, reply_with, settle, show_details  # noqa: F401
from test_plus_row_first_page import ROW, by_hand, count_of, jobs_now, making
from test_plus_versions_page import OUT, VIEWER, counted, run
from test_plus_viewer_moves_page import drawn, open_on, where

FRESH = f"(() => {{ const n = {VIEWER}.shadowRoot.querySelector('.fresh'); return n.hidden ? '' : n.textContent; }})()"


def reply_now(page, ids, **jobs):
    """The thread's reply as a new revision has it: ``ids`` its jobs."""
    page.evaluate("""([ids, jobs]) => { const plus = fake.view.conversation.plus; Object.assign(plus.jobs, jobs);
        const rows = fake.view.conversation.messages;
        rows[1] = Object.assign({}, rows[1], {plus_jobs: ids}); setPlus(plus, rows); }""", [ids, jobs])
    settle(page, 200)


# -- full screen while pictures come ----------------------------------------------- #


def test_what_comes_while_it_shows_is_said_and_a_press_goes_to_the_newest(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j1'] .job-frame")
    assert page.evaluate(FRESH) == ""
    reply_now(page, ["j1", "j5", "j6", "j8", "j9"], j8=run("j8", 4, call="j8"),
              j9=job(**making("j9", 9), ) | {"call": "j9"})
    # One made, the other still being made: only what is there counts.
    assert page.evaluate(FRESH) == "1 new ›" and where(page)["count"] == "2 of 5"
    jobs_now(page, j9=run("j9", 9, call="j9"))
    assert page.evaluate(FRESH) == "2 new ›" and where(page)["count"] == "2 of 6"
    page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.fresh').click()")
    settle(page, 80)
    found = where(page)
    assert found["count"] == "6 of 6" and page.evaluate(FRESH) == ""
    assert ["picture", OUT.format("j9")] in page.evaluate("calls")


def test_one_moved_to_is_no_longer_new(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j6'] .job-tap")
    reply_now(page, ["j1", "j5", "j6", "j8", "j9"], j8=run("j8", 4, call="j8"), j9=run("j9", 5, call="j9"))
    assert page.evaluate(FRESH) == "2 new ›"
    page.keyboard.press("ArrowRight")
    settle(page, 60)
    assert where(page)["count"] == "5 of 6" and page.evaluate(FRESH) == "1 new ›"
    page.keyboard.press("ArrowRight")
    settle(page, 60)
    assert page.evaluate(FRESH) == ""


def test_a_picture_of_yours_that_comes_is_moved_to_and_is_no_news(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j1'] .job-frame")
    page.evaluate("""() => { const rows = fake.view.conversation.messages; setPlus(fake.view.conversation.plus,
        rows.concat([{index: 2, role: 'user', text: 'And this.', plus_picture: 9,
                      attachment: {url: '/pic/9', available: true, name: '@image.9'}}])); }""")
    settle(page, 150)
    assert where(page)["count"] == "2 of 5" and page.evaluate(FRESH) == ""


def test_a_new_version_of_the_reply_it_was_opened_in_is_next(page):
    """The Count's next reply, or Retry: the reply on screen is another, with other pictures,
    and the one shown is not among them any more. It was left alone, with no way on."""
    drawn(page)
    open_on(page, ".strip-item[data-run='j5'] .job-frame")
    assert where(page)["count"] == "3 of 4"
    reply_now(page, ["k1", "k2"], k1=run("k1", 11, call="k1"), k2=run("k2", 12, call="k2"))
    found = where(page)
    # Your picture, the one shown in its place, then the two that came instead.
    assert (found["count"], found["next"], found["src"] is not None) == ("2 of 4", False, True)
    assert page.evaluate(FRESH) == "2 new ›"
    page.keyboard.press("ArrowRight")
    settle(page, 80)
    # Left, it is gone: the conversation is what is on screen.
    assert where(page)["count"] == "2 of 3"
    assert ["picture", OUT.format("k1")] in page.evaluate("calls")
    page.keyboard.press("ArrowLeft")
    settle(page, 60)
    assert where(page)["count"] == "1 of 3"


def test_opened_from_the_strip_it_moves_through_the_strip_as_it_is_now(page):
    page.evaluate(Strip.GROUPS)
    page.evaluate("answers.strip.pending = 1; openPlus()")
    settle(page, 120)
    page.evaluate("$('.strip-toggle').click()")
    settle(page, 250)
    box = page.evaluate("""() => { const box = $$('.strip .strip-tile')[1].getBoundingClientRect();
        return {x: box.left + box.width / 2, y: box.top + box.height / 2}; }""")
    page.mouse.click(box["x"], box["y"])
    page.wait_for_function(f"!!{VIEWER}")
    page.evaluate("""() => { const items = answers.strip.groups[0].items;
        answers.strip = {ok: true, pending: 0, groups: [Object.assign({}, answers.strip.groups[0],
            {items: items.concat([Object.assign({}, items[1], {number: 4, url: "/out/c", tile: "/out/c"})])})]}; }""")
    page.wait_for_function(f"{FRESH} === '1 new ›'", timeout=9000)
    assert where(page)["count"] == "2 of 3"
    page.keyboard.press("ArrowRight")
    settle(page, 60)
    assert where(page)["count"] == "3 of 3"


# -- the row is the reader's ------------------------------------------------------- #


def test_the_row_stays_where_it_is_as_its_pictures_come(page):
    page.evaluate("forgeAssistant.plus.setGalleryHeight(160)")
    count_of(page, made=0, now=1)
    assert page.evaluate(ROW, 0)["scroll"] == 0
    for at in range(1, 6):
        jobs_now(page, **{f"j{at}": counted(f"j{at}", at, True), f"j{at + 1}": making(f"j{at + 1}", at + 1)})
        found = page.evaluate(ROW, 0)
        # The card follows the run being made; the row does not.
        assert found["current"] == [f"j{at + 1}"] and found["scroll"] == 0
    assert found["seen"] is False and found["mark"] is True


@pytest.mark.parametrize("place", [0, 130])
def test_the_row_stays_through_the_reply_being_saved(page, place):
    page.evaluate("openPlus()")
    page.evaluate("forgeAssistant.plus.setGalleryHeight(240)")
    calls = "".join(f'<macro name="krea.cat">Cat {n}</macro>' for n in range(6))
    early = {f"j{at}": run(f"j{at}", at, call=f"j{at}", early=True, step=at, for_reply="op") for at in (1, 2)}
    page.evaluate("""([calls, jobs]) => { fake.view.conversation.messages = [{index: 0, role: 'user', text: 'Six cats.'}];
        fake.view.operation = {id: 'op', terminal: false, targetIndex: 1, thinking: '', text: 'Six. ' + calls};
        setPlus({on: true, jobs}); }""", [calls, early])
    settle(page, 200)
    box = page.evaluate("""() => { const r = $('.strip-row').getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    page.mouse.move(box["x"], box["y"])
    if place:
        page.mouse.wheel(place, 0)
    page.wait_for_timeout(500)
    assert page.evaluate(ROW, 0)["scroll"] == place
    ids = [f"j{at}" for at in range(1, 7)]
    saved = {f"j{at}": (run(f"j{at}", at, call=f"j{at}") if at < 4 else making(f"j{at}", at) | {"call": f"j{at}"})
             for at in range(1, 7)}
    page.evaluate("""([calls, ids, jobs]) => { fake.view.operation = null;
        setPlus({on: true, jobs}, [{index: 0, role: 'user', text: 'Six cats.'},
            {index: 1, role: 'assistant', text: 'Six. ' + calls, plus_jobs: ids}]); }""", [calls, ids, saved])
    settle(page, 200)
    assert page.evaluate(ROW, 0)["runs"] == ids and page.evaluate(ROW, 0)["scroll"] == place
    jobs_now(page, **{f"j{at}": run(f"j{at}", at, call=f"j{at}") for at in range(4, 7)})
    assert page.evaluate(ROW, 0)["scroll"] == place


# -- two rows ---------------------------------------------------------------------- #

LAID = """() => { const strip = $('.job-strip'); const row = strip.querySelector('.strip-row');
    const items = [...row.querySelectorAll('.strip-item')];
    return {places: items.map((i) => [Math.round(i.offsetLeft), Math.round(i.offsetTop)]),
            sizes: [...new Set(items.map((i) => Math.round(i.offsetWidth)))],
            tall: Math.round(row.getBoundingClientRect().height), scroll: Math.round(row.scrollLeft),
            max: Number(strip.querySelector('.strip-size-input').max),
            scrubbers: strip.querySelectorAll('.strip-scrubber').length,
            card: Math.round($('.job').getBoundingClientRect().height)}; }"""
ROWS = "$('.actions .act.rows')"


def test_two_rows_and_one_again_from_the_message_s_buttons(page):
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    count_of(page, made=5, size=5)
    page.evaluate("$('.strip-row').scrollLeft = 0")
    settle(page, 60)
    assert page.evaluate(f"!{ROWS}")
    show_details(page)
    assert page.evaluate(f"{ROWS}.textContent") == "Two rows"
    one = page.evaluate(LAID)
    assert len({top for _, top in one["places"]}) == 1
    page.evaluate(f"{ROWS}.click()")
    settle(page, 150)
    two = page.evaluate(LAID)
    lefts, tops = [p[0] for p in two["places"]], [p[1] for p in two["places"]]
    # Down each column and then along: the last alone in the third.
    assert lefts[0] == lefts[1] < lefts[2] == lefts[3] < lefts[4]
    assert tops[0] == tops[2] == tops[4] < tops[1] == tops[3]
    assert two["sizes"] == one["sizes"] == [120] and two["tall"] > 1.9 * one["tall"]
    assert page.evaluate(f"{ROWS}.textContent") == "One row"
    assert "forge-assistant:/:plus-gallery-rows" in page.evaluate("Object.keys(localStorage)")
    # One slider for both rows, and two rows together no taller than one may be.
    page.evaluate("""() => { const s = $('.strip-size-input'); s.value = '90';
        s.dispatchEvent(new Event('input', {bubbles: true})); }""")
    settle(page, 60)
    assert page.evaluate(LAID)["sizes"] == [90] and two["scrubbers"] == 1
    assert abs(two["max"] - one["max"] / 2) <= 1
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    page.evaluate(f"{ROWS}.click()")
    settle(page, 150)
    # As it was, the card no taller than it was: no room kept for the row that went.
    assert page.evaluate(LAID) == one


def test_in_two_rows_what_comes_moves_nothing_and_the_scrubber_moves_both(page):
    page.evaluate("forgeAssistant.plus.setGalleryRows(2); forgeAssistant.plus.setGalleryHeight(200)")
    count_of(page, made=0, now=1, size=9)
    before = page.evaluate(LAID)["places"]
    for at in range(1, 9):
        jobs_now(page, **{f"j{at}": counted(f"j{at}", at, True), f"j{at + 1}": making(f"j{at + 1}", at + 1)})
    found = page.evaluate(LAID)
    assert found["places"] == before and found["scroll"] == 0
    bar = page.evaluate("""() => { const r = $('.strip-scrubber').getBoundingClientRect();
        return {x: r.right - 2, y: r.top + r.height / 2}; }""")
    page.mouse.click(bar["x"], bar["y"])
    settle(page, 80)
    assert page.evaluate(LAID)["scroll"] > 0
    # One row again while more is being made: no room is left where the second was.
    tall = page.evaluate(LAID)["card"]
    page.evaluate("forgeAssistant.plus.setGalleryRows(1)")
    settle(page, 100)
    assert page.evaluate(LAID)["card"] < tall - 180


def test_turned_to_two_rows_the_picture_at_the_left_edge_stays_there(page):
    page.evaluate("forgeAssistant.plus.setGalleryHeight(200)")
    count_of(page, made=20, size=20)
    by_hand(page, "wheel")
    page.evaluate("$('.strip-row').scrollLeft = $$('.strip-item')[6].offsetLeft")
    settle(page, 60)
    page.evaluate("forgeAssistant.plus.setGalleryRows(2)")
    settle(page, 100)
    found = page.evaluate(LAID)
    assert found["scroll"] == found["places"][6][0] > 0
    page.evaluate("forgeAssistant.plus.setGalleryRows(1)")
    settle(page, 100)
    found = page.evaluate(LAID)
    assert found["scroll"] == found["places"][6][0]


def test_a_gallery_of_one_picture_has_no_second_row(page):
    page.evaluate("forgeAssistant.plus.setGalleryRows(2)")
    count_of(page, made=1, size=1)
    assert page.evaluate("$('.job-strip').classList.contains('two-rows')") is False
    # A message with no gallery has no button for its rows.
    page.evaluate("setPlus({on: true, jobs: {}}, [{index: 0, role: 'user', text: 'Hi.'},"
                  " {index: 1, role: 'assistant', text: 'Hello.'}])")
    settle(page, 80)
    page.evaluate("$('.bubble.reply').click()")
    settle(page, 400)
    assert page.evaluate("[!!$('.actions .act.copy'), !!$('.actions .act.rows')]") == [True, False]


# -- the Gallery, a conversation at a time ----------------------------------------- #

ROOM = "[...document.querySelectorAll('.mc-plus-gallery-group')].map((g) => g.querySelector('b').textContent)"
SAID = f"{LAYER}.querySelector('.mc-plus-gallery-more')"


def serve_each(page):
    """The route as it answers for one conversation at a time; each held until it is let go."""
    serve_gallery(page)
    page.evaluate("""(groups) => { const serve = window.serve; window.refused = new Set();
        window.serve = (m, p, b) => p.indexOf("/plus/gallery") !== 0 ? serve(m, p, b)
            : p.indexOf("&family=t3") !== -1
                ? (refused.has("t3") ? new Error("The server did not answer in time.") : {ok: true, groups: [groups[1]]})
            : p.indexOf("&family=t5") !== -1 ? {ok: true, groups: []}
            : {ok: true, groups: [groups[0]], rest: ["t5", "t3"]}; }""", GROUPS)


def test_the_conversation_on_screen_comes_first_then_the_others(page):
    serve_each(page)
    gallery(page)
    page.wait_for_function(f"{ROOM}.length === 2")
    assert page.evaluate(ROOM) == ["Cats", "Untitled thread"]
    asked = page.evaluate("requests('GET', '/plus/gallery').map((call) => call[2].split('character=Ada')[1])")
    assert asked == ["&thread=t1", "&family=t5", "&family=t3"]
    page.wait_for_function(f"!{SAID}")


def test_one_that_cannot_be_read_leaves_the_rest_and_is_asked_again(page):
    serve_each(page)
    page.evaluate("refused.add('t3')")
    gallery(page)
    page.wait_for_function(f"{SAID} && !{SAID}.querySelector('button').hidden")
    assert page.evaluate(ROOM) == ["Cats"]
    assert "1 conversation could not be read." in page.evaluate(f"{LAYER}.textContent")
    page.evaluate(f"refused.clear(); {SAID}.querySelector('button').click()")
    page.wait_for_function(f"{ROOM}.length === 2")
    page.wait_for_function(f"!{SAID}")
    assert "could not be read" not in page.evaluate(f"{LAYER}.textContent")


def test_the_first_that_cannot_be_read_can_be_asked_again(page):
    serve_each(page)
    page.evaluate("window.galleryFails = 'The server did not answer in time.'")
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) =>
        window.galleryFails && p.indexOf('/plus/gallery') === 0 ? new Error(window.galleryFails) : serve(m, p, b); }""")
    gallery(page)
    page.wait_for_function(f"{SAID} && !{SAID}.querySelector('button').hidden")
    assert "The server did not answer in time." in page.evaluate(f"{LAYER}.textContent")
    page.evaluate(f"window.galleryFails = ''; {SAID}.querySelector('button').click()")
    page.wait_for_function(f"{ROOM}.length === 2")


def test_a_picture_of_yours_sent_in_two_conversations_is_shown_once(page):
    serve_each(page)
    groups = [dict(GROUPS[0], items=[dict(GROUPS[0]["items"][0], same="aa")]),
              dict(GROUPS[1], items=[dict(GROUPS[1]["items"][1], same="aa"), GROUPS[1]["items"][0]])]
    page.evaluate("""(groups) => { window.serve = ((serve) => (m, p, b) => p.indexOf('/plus/gallery') !== 0 ? serve(m, p, b)
        : p.indexOf('&family') !== -1 ? {ok: true, groups: [groups[1]]}
        : {ok: true, groups: [groups[0]], rest: ['t3']})(window.serve); }""", groups)
    gallery(page)
    page.wait_for_function(f"{ROOM}.length === 2")
    counts = page.evaluate("[...document.querySelectorAll('.mc-plus-gallery-count')].map((n) => n.textContent)")
    assert counts == ["1 picture", "1 video"]


def test_full_screen_from_the_gallery_grows_with_it_and_says_nothing_is_new(page):
    serve_each(page)
    page.evaluate("""() => { const own = fake.request.bind(fake);
        fake.request = (path, options) => path.indexOf('&family=t5') !== -1
            ? new Promise((go) => { window.letGo = () => go({ok: true, groups: []}); }) : own(path, options); }""")
    gallery(page)
    page.wait_for_function(f"{ROOM}.length === 1 && !!window.letGo")
    assert "Loading your other conversations… 0 of 2" in page.evaluate(f"{SAID}.textContent")
    spot = page.evaluate("""() => { const r = document.querySelector('.mc-plus-gallery-tile').getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    page.mouse.dblclick(spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    assert where(page)["count"] == "1 of 3"
    page.evaluate("letGo()")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.count').textContent === '1 of 5'")
    assert page.evaluate(FRESH) == ""
