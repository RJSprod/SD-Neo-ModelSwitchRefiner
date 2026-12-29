"""Full screen moves through a conversation's pictures and videos (docs/28 §28).

The user, 2026-12-11: full screen goes from one picture or video to the next -- a swipe,
the ← and → keys or a remote's D-pad, and ‹ › on the screen -- through every one the
conversation holds, in its order; on a video Shift with an arrow seeks, and the
scrubber still works.

The room is drawn as ``test_plus_page`` draws it; a message's picture of yours and the
pictures and a video of the reply's gallery (one card a reply, docs/28 §91.4) are what
the view moves through, opened from the gallery's tiles. Over a picture ‹ › give way
to the gallery's zones, ◀ Previous and Next ▶ along the bottom (docs/28 §91.5); over a
video they stay.
"""
from __future__ import annotations

from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import CLIP, OUT, VIEWER, double_tap, run, viewer_centre, zone_centre

TEXT = '<macro name="krea.cat">A cat</macro><macro name="krea.cat">A dog</macro><macro name="ltx.move">It runs</macro>'
VIDEO = {"kind": "video", "number": 1, "type": "webm", "width": 160, "height": 120, "url": OUT.format("j6")}


def rows(extra=None):
    found = reply_with(TEXT, ["j1", "j5", "j6"], extra=extra)
    found[0] = dict(found[0], plus_picture=7, attachment={"url": "/pic/7", "available": True, "name": "@image.7"})
    return found


def jobs():
    return {"j1": run("j1", 1), "j5": run("j5", 2, call="j5"),
            "j6": job(id="j6", call="j6", macro="ltx.move", kind="video", seq=3, outputs=[VIDEO])}


def drawn(page, with_jobs=None, messages=None):
    page.add_script_tag(content=CLIP)
    page.evaluate("makeClip(1500)")
    page.evaluate("""() => { const own = fake.picture;
        fake.picture = (address) => address.indexOf('/output/j6/') !== -1
            ? (calls.push(['picture', address]), Promise.resolve(window.clip)) : own(address); }""")
    page.evaluate("openPlus()")
    # Short enough for three across: the reply's whole gallery in view at once (docs/28
    # §91.4, §97), each of its pictures and its video there to be opened.
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": with_jobs or jobs()}, messages or rows()])
    settle(page, 150)
    page.wait_for_function("$$('.job-out img[src]').length >= 1")


def open_on(page, selector):
    # The conversation is docked at its end: the reader's own wheel brings it up.
    box = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect(); "
                        "return {x: r.left + r.width / 2, y: r.top + r.height / 2, top: r.top, bottom: r.bottom}; }")
    for _ in range(20):
        # Below the room's top bar while it shows over the conversation (docs/28 §70).
        box["top"] = page.evaluate("""(top) => { const bar = $('.topbar');
            return bar && bar.dataset.open === '1' ? Math.max(top, bar.getBoundingClientRect().bottom) : top; }""",
                                   box["top"])
        spot = page.evaluate("""(selector) => { const r = $(selector).getBoundingClientRect();
            return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""", selector)
        if box["top"] + 20 < spot["y"] < box["bottom"] - 20:
            break
        page.mouse.move(box["x"], box["y"])
        page.mouse.wheel(0, -120 if spot["y"] < box["top"] + 20 else 120)
        settle(page, 60)
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 60)


def where(page):
    return page.evaluate(f"""() => {{ const root = {VIEWER}.shadowRoot;
        return {{count: root.querySelector('.count').textContent,
                kind: root.querySelector('.viewer').dataset.kind,
                src: root.querySelector('.media').getAttribute('src'),
                back: root.querySelector('.move.back').disabled,
                next: root.querySelector('.move.next').disabled,
                shown: !root.querySelector('.count').hidden && !root.querySelector('.move.back').hidden,
                bar: !!root.querySelector('.bar')}}; }}""")


def swipe(page, dx, dy=0):
    x, y = viewer_centre(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=6)
    page.mouse.up()
    settle(page, 80)


def test_the_arrows_move_through_the_conversations_pictures_and_videos_in_order(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j1'] .job-frame")
    found = where(page)
    # A picture of yours comes first: its message is the conversation's first.
    assert (found["count"], found["kind"], found["shown"]) == ("2 of 4", "image", True)
    page.keyboard.press("ArrowLeft")
    found = where(page)
    assert (found["count"], found["back"], found["next"]) == ("1 of 4", True, False)
    assert ["picture", "/pic/7"] in page.evaluate("calls")
    # Past the first, nothing.
    page.keyboard.press("ArrowLeft")
    assert where(page)["count"] == "1 of 4"
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    assert where(page)["count"] == "3 of 4"
    assert ["picture", OUT.format("j5")] in page.evaluate("calls")
    # A remote's D-pad says Right.
    page.evaluate(f"""() => {VIEWER}.dispatchEvent(new KeyboardEvent('keydown',
        {{key: 'Right', bubbles: true, composed: true}}))""")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').getAttribute('src') === window.clip")
    found = where(page)
    assert (found["count"], found["kind"], found["bar"], found["next"]) == ("4 of 4", "video", True, True)
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    # Past the last, nothing; and back to a picture: the video's bar goes with it.
    page.keyboard.press("ArrowRight")
    assert where(page)["count"] == "4 of 4"
    page.keyboard.press("ArrowLeft")
    found = where(page)
    assert (found["count"], found["kind"], found["bar"]) == ("3 of 4", "image", False)


def press(page, spot):
    """One press, then past the double-tap window, so a zone's tap has acted (docs/28 §93)."""
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_timeout(400)
    settle(page, 60)


def test_the_buttons_move_and_stop_at_either_end(page):
    drawn(page)
    # Over the video, the last, ‹ › show and the next one has nowhere to go.
    open_on(page, ".strip-item[data-run='j6'] .job-tap")
    found = where(page)
    assert (found["count"], found["kind"], found["next"]) == ("4 of 4", "video", True)
    back = page.evaluate(f"""() => {{ const r = {VIEWER}.shadowRoot.querySelector('.move.back')
        .getBoundingClientRect(); return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}""")
    press(page, back)
    assert where(page)["count"] == "3 of 4"
    # Over a picture they give way to the zones: ◀ Previous moves, and stops at the first.
    assert page.evaluate(f"""() => getComputedStyle({VIEWER}.shadowRoot.querySelector('.move.back'))
        .display""") == "none"
    press(page, zone_centre(page, "bl"))
    assert where(page)["count"] == "2 of 4"
    press(page, zone_centre(page, "bl"))
    assert where(page)["count"] == "1 of 4"
    assert where(page)["back"] is True
    press(page, zone_centre(page, "bl"))
    assert where(page)["count"] == "1 of 4"


def test_a_swipe_moves_and_one_short_or_up_and_down_does_not(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j1'] .job-frame")
    swipe(page, -90)
    assert where(page)["count"] == "3 of 4"
    swipe(page, -30)
    assert where(page)["count"] == "3 of 4"
    swipe(page, -60, 140)
    assert where(page)["count"] == "3 of 4"
    swipe(page, 90)
    assert where(page)["count"] == "2 of 4"
    # What it shows follows the finger, and is put back when let go.
    x, y = viewer_centre(page)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - 40, y, steps=3)
    moved = page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.media').style.transform")
    page.mouse.up()
    settle(page, 60)
    assert moved == "translateX(-40px)"
    assert page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.media').style.transform") == ""


def test_shift_with_an_arrow_does_not_move_a_picture(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j1'] .job-frame")
    # Each on its own: two that moved would cancel out.
    page.keyboard.press("Shift+ArrowRight")
    settle(page, 60)
    assert where(page)["count"] == "2 of 4"
    page.keyboard.press("Shift+ArrowLeft")
    settle(page, 60)
    assert where(page)["count"] == "2 of 4"


def test_the_scrubber_keeps_its_own_arrows(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j6'] .job-tap")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').tagName === 'VIDEO'")
    page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.scrub').focus()")
    page.keyboard.press("ArrowLeft")
    settle(page, 60)
    assert where(page)["count"] == "4 of 4"


def test_alone_it_has_no_moves_and_no_count(page):
    drawn(page, with_jobs={"j1": run("j1", 1)},
          messages=reply_with('<macro name="krea.cat">A cat</macro>', ["j1"]))
    open_on(page, ".strip-item[data-run='j1'] .job-frame")
    found = where(page)
    assert (found["count"], found["shown"]) == ("1 of 1", False)
    page.keyboard.press("ArrowRight")
    assert where(page)["count"] == "1 of 1"


def test_a_run_that_comes_while_it_shows_is_counted_at_once(page):
    drawn(page)
    open_on(page, ".strip-item[data-run='j1'] .job-frame")
    page.evaluate("""(j9) => { const plus = fake.view.conversation.plus; plus.jobs.j9 = j9;
        const rows = fake.view.conversation.messages; rows[1].plus_jobs = rows[1].plus_jobs.concat(["j9"]);
        setPlus(plus, rows); }""", run("j9", 4, call="j9"))
    settle(page, 200)
    found = where(page)
    assert (found["count"], found["next"]) == ("2 of 5", False)


def shared_twice():
    """Your picture, a reply that made two and a video, the same picture sent again beside
    another, a reply that made one more, and a run of another branch the thread knows of."""
    found = rows()
    again = {"url": "/pic/7", "available": True, "name": "@image.7",
             "more": [{"url": "/pic/8", "available": True, "name": "b"}]}
    later = dict(found[1], index=3, plus_jobs=["j9"], text='<macro name="krea.cat">A bird</macro>',
                 versions=['<macro name="krea.cat">A bird</macro>'])
    return found + [dict(found[0], index=2, attachment=again, plus_picture=7, plus_more=[8]), later]


def test_a_picture_shared_again_is_passed_and_never_a_way_back(page):
    known = dict(jobs(), j9=run("j9", 9, call="j9"), j7=run("j7", 8, call="j7"))
    drawn(page, known, shared_twice())
    names = [("image", 1), ("image", 2), ("image", 3), ("video", 4), ("image", 5), ("image", 6), ("image", 7)]
    open_on(page, "[data-row='0'] figure.picture img")
    seen = [where(page)]
    for _ in range(9):
        page.keyboard.press("ArrowRight")
        settle(page, 60)
        seen.append(where(page))
    # Seven, each once, and the last stays the last: not the other branch's.
    assert [(one["kind"], one["count"]) for one in seen[:7]] == [(kind, f"{at} of 7") for kind, at in names]
    assert [one["count"] for one in seen[7:]] == ["7 of 7"] * 3
    for at in range(6, 0, -1):
        page.keyboard.press("ArrowLeft")
        settle(page, 60)
        assert where(page)["count"] == f"{at} of 7"


def test_the_second_place_it_was_shared_is_where_it_opens(page):
    drawn(page, dict(jobs(), j9=run("j9", 9, call="j9")), shared_twice())
    open_on(page, "[data-row='2'] figure.picture img")
    assert where(page)["count"] == "5 of 7"
    page.keyboard.press("ArrowLeft")
    settle(page, 60)
    assert (where(page)["kind"], where(page)["count"]) == ("video", "4 of 7")
