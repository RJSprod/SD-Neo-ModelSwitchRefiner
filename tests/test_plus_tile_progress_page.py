"""How far a picture or video has got, on its waiting tile (docs/28 §99).

The user, 2026-12-21: "I want the media content placeholder to properly contain progress.
A progress bar right on that media would be good. started at 0% up to 100% when the media
is done being generated. 100% technically shouldnt be seen, but maybe makes sense as we
wait for the media to arrive on the page."

The room is drawn as ``test_plus_page`` draws it.
"""
from __future__ import annotations

import json

from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401
from test_plus_reply_gallery_page import jobs_are, writing
from test_plus_versions_page import run

# Each tile's bar: its number, what it tells a screen reader, how far it is filled, and
# whether it only moves.
BARS = """() => $$('.strip-item').map((item) => { const bar = item.querySelector('.strip-progress');
    if (!bar) return {run: item.dataset.run, bar: false};
    return {run: item.dataset.run, words: (item.querySelector('.strip-percent') || {}).textContent,
            now: bar.getAttribute('aria-valuenow'), width: bar.firstChild.style.width,
            moving: bar.classList.contains('moving')}; })"""

TASK = "task(plus-0123456789abcdef)"


def bar(run_id, share, moving=False):
    if moving:
        return {"run": run_id, "words": "", "now": None, "width": "", "moving": True}
    percent = int(share * 100)
    return {"run": run_id, "words": "%d%%" % percent, "now": str(percent),
            "width": ("%g%%" % (round(share * 1000) / 10)), "moving": False}


def forge_says(page, said):
    """Forge's progress route, answering what ``said["share"]`` holds when it is asked."""
    asked = []

    def answer(route):
        asked.append(json.loads(route.request.post_data))
        route.fulfill(content_type="application/json", body=json.dumps({
            "active": True, "queued": False, "completed": False, "progress": said["share"],
            "eta": 2.0, "textinfo": ""}))

    page.route("**/internal/progress", answer)
    return asked


def forge_running(page, run_id="j8", size=1, **fields):
    page.evaluate("openPlus()")
    running = job(id=run_id, call=run_id, state="running", state_text="Running…", task=TASK, over=False,
                  batch={"size": size, "count": 1}, **fields)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {run_id: running}, "busy": True},
        reply_with('<macro name="krea.cat">x</macro>', [run_id])])
    return running


def test_a_tile_waiting_its_turn_says_0_percent(page):
    writing(page, 'One. <macro name="krea.cat">A cat</macro>')
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=1, state="queued", state_text="Waiting", over=False,
                              early=True, step=1, for_reply="op")})
    assert page.evaluate(BARS) == [bar("j1", 0)]
    # Its words stay: the number is under them, the bar along the frame's foot.
    found = page.evaluate("""() => { const frame = $('.strip-wait').getBoundingClientRect();
        const line = $('.strip-wait-line').getBoundingClientRect();
        const number = $('.strip-percent').getBoundingClientRect();
        const track = $('.strip-progress').getBoundingClientRect();
        return {words: $('.strip-wait-words').textContent, under: number.top >= line.bottom - 1,
                foot: Math.round(frame.bottom - track.bottom), inside: track.left > frame.left
                    && track.right < frame.right, tall: Math.round(track.height)}; }""")
    # 8 px over the frame's foot, inside its 1 px edge.
    assert found == {"words": "Waiting for image", "under": True, "foot": 9, "inside": True, "tall": 4}


def test_a_stand_in_frame_before_its_run_says_0_percent(page):
    writing(page, 'One. <macro name="krea.cat">A ca')
    assert page.evaluate(BARS) == [bar("slot:0", 0)]


def test_a_forge_run_fills_every_tile_of_its_batch_from_forges_progress(page):
    said = {"share": 0.42}
    asked = forge_says(page, said)
    forge_running(page, size=3)
    page.wait_for_function("$$('.strip-percent').every((n) => n.textContent === '42%')", timeout=4000)
    assert page.evaluate(BARS) == [bar("j8", 0.42)] * 3
    assert asked and asked[0]["id_task"] == TASK
    # The card's own meter says the same.
    assert page.evaluate("$('.job-fill').style.width") == "42%"


def test_a_tiles_bar_never_goes_back_while_its_run_is_made(page):
    """Forge's share starts again for a Hires fix pass; the tile only fills."""
    said = {"share": 0.6}
    forge_says(page, said)
    forge_running(page)
    page.wait_for_function("$('.strip-percent').textContent === '60%'", timeout=4000)
    said["share"] = 0.1
    page.wait_for_timeout(1900)
    assert page.evaluate(BARS) == [bar("j8", 0.6)]
    said["share"] = 0.75
    page.wait_for_function("$('.strip-percent').textContent === '75%'", timeout=4000)


def test_a_run_almost_made_says_99_never_100(page):
    said = {"share": 0.996}
    forge_says(page, said)
    forge_running(page)
    page.wait_for_function("$('.strip-percent').textContent === '99%'", timeout=4000)
    assert page.evaluate("$('.strip-progress').getAttribute('aria-valuenow')") == "99"


def test_forge_still_queueing_it_is_0_percent(page):
    page.route("**/internal/progress", lambda route: route.fulfill(content_type="application/json", body=json.dumps({
        "active": False, "queued": True, "completed": False, "progress": 0.5, "eta": None,
        "textinfo": "In queue: 2 ahead"})))
    forge_running(page)
    page.wait_for_timeout(1900)
    assert page.evaluate(BARS) == [bar("j8", 0)]


VIDEO = dict(id="j6", call="j6", macro="ltx.move", kind="video", lane="wangp", state="running",
             state_text="Running", over=False, outputs=[], early=True, step=1, for_reply="op")


def test_a_wangp_run_fills_from_its_own_progress_and_moves_while_only_its_time_is_known(page):
    writing(page, 'A clip. <macro name="ltx.move">It runs</macro>')
    jobs_are(page, {"j6": job(**dict(VIDEO, seq=2, status="WanGP is making it…"))})
    # Begun, and nothing said of how far: 0%.
    assert page.evaluate(BARS) == [bar("j6", 0)]
    jobs_are(page, {"j6": job(**dict(VIDEO, seq=3, progress={"elapsed": 4}))})
    assert page.evaluate(BARS) == [bar("j6", 0, moving=True)]
    jobs_are(page, {"j6": job(**dict(VIDEO, seq=4, progress={"fraction": 0.25, "step": 5, "steps": 20}))})
    assert page.evaluate(BARS) == [bar("j6", 0.25)]
    assert page.evaluate("$('.strip-progress').getAttribute('aria-label')") == "How far the video has got"


def test_a_prompt_being_written_is_not_the_pictures_progress(page):
    """A re-rolled prompt's reading has a progress of its own: the picture is still at 0%."""
    writing(page, 'One. <macro name="krea.cat">A cat</macro>')
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=1, state="writing", over=False, early=True, step=1,
                              for_reply="op", status="Reading…", progress={"fraction": 0.7})})
    assert page.evaluate(BARS) == [bar("j1", 0)]


def test_a_made_picture_says_100_percent_while_it_comes_then_shows(page):
    page.evaluate("""() => { fake.picture = (address) => new Promise((resolve) => {
        window.letPicture = () => resolve(window.GIF); }); }""")
    writing(page, 'One. <macro name="krea.cat">A cat</macro>')
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=1, state="running", state_text="Running", over=False,
                              early=True, step=1, for_reply="op", progress={"fraction": 0.4})})
    assert page.evaluate(BARS) == [bar("j1", 0.4)]
    jobs_are(page, {"j1": run("j1", 5, call="j1", early=True, step=1, for_reply="op")})
    page.wait_for_function("typeof window.letPicture === 'function'")
    assert page.evaluate("$('.strip-item').classList.contains('arriving')")
    assert page.evaluate(BARS) == [bar("j1", 1)]
    page.evaluate("letPicture()")
    page.wait_for_function("!$('.strip-item').classList.contains('arriving')")
    assert page.evaluate("$$('.strip-progress').length") == 0


def test_every_run_of_a_reply_fills_whichever_the_card_shows(page):
    """The card shows one run; each run's tiles say their own run's progress."""
    page.evaluate("openPlus()")
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    jobs = {"j1": run("j1", 1), "j5": job(id="j5", call="j5", state="queued", over=False),
            "j6": job(**dict(VIDEO, seq=2, progress={"fraction": 0.5}))}
    text = ('Here. <macro name="krea.cat">A cat</macro><macro name="krea.cat">A dog</macro>'
            '<macro name="ltx.move">It runs</macro>')
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": jobs},
                                                           reply_with(text, ["j1", "j5", "j6"])])
    settle(page, 200)
    assert page.evaluate(BARS) == [{"run": "j1", "bar": False}, bar("j5", 0), bar("j6", 0.5)]
