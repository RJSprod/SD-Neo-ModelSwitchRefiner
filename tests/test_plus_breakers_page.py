"""Conversation+'s breakers, on the page: Stop and Stop & send on Send, Stop all images and
Stop all videos on the media being made, and the soft tile a stopped run leaves (docs/28 §46).

2026-12-12: "Sometimes it's possible to throw the LLM into an infinite loop, so I need
the ability to pull the breaker. And if there's a bunch of image or video requests
sitting in the pipeline, it's going to stop me from doing something that I might want to
do immediately. So I can see the queue breaker being right on the media being generated,
and then for LLM covering the send button. basically stop and send nothing, or stop and
send something if there is text inside of the user input field." Then: "if i stop a
queue so media is abandoned, those media placheholder should have a simple soft graphic
for cancelled".

The room is drawn as ``test_plus_page`` draws it.
"""

from __future__ import annotations

import pytest

from test_plus_page import browser, job, page, pick_run, reply_with, settle  # noqa: F401

SEND = """() => { const send = $('.send');
    return {text: send.textContent, stop: send.dataset.stop, disabled: send.disabled, title: send.title}; }"""


def replying(page, running=True):
    """The thread's reply being written (``running``), or over."""
    page.evaluate("""(running) => { fake.view.operation = {id: "op-7", terminal: !running};
        fake.announce(); }""", running)
    settle(page, 60)


def typed(page, words):
    page.evaluate("""(words) => { const box = $('.input'); box.value = words;
        box.dispatchEvent(new Event('input', {bubbles: true})); }""", words)
    settle(page, 40)


def told(page):
    return page.evaluate("$('.line').textContent")


def opened(page):
    assert page.evaluate("openPlus()")
    settle(page)


# ------------------------------------------------------------------ Send's breaker --


def test_send_is_stop_while_the_reply_is_written(page):
    opened(page)
    assert page.evaluate(SEND)["text"] == "Send"

    replying(page)

    shown = page.evaluate(SEND)
    assert (shown["text"], shown["stop"], shown["disabled"]) == ("Stop", "1", False)
    assert shown["title"].startswith("Stop the model")


def test_with_words_in_the_box_it_is_stop_and_send(page):
    opened(page)
    replying(page)

    typed(page, "Make a dog instead.")

    shown = page.evaluate(SEND)
    assert (shown["text"], shown["disabled"]) == ("Stop & send", False)
    assert shown["title"] == "Stop the model, then send what is in the box"
    typed(page, "   ")
    assert page.evaluate(SEND)["text"] == "Stop"


def test_a_picture_attached_is_something_to_send_too(page):
    opened(page)
    replying(page)

    page.evaluate("""() => { fake.view.draft = {text: "", draftVersion: 2,
        attachment: {state: "ready", kind: "picture", name: "cat.png", localId: "a1"}};
        fake.announce(); }""")
    settle(page, 60)

    assert page.evaluate(SEND)["text"] == "Stop & send"


def test_stop_and_send_stops_the_reply_then_sends_the_words_once_it_has(page):
    opened(page)
    replying(page)
    typed(page, "Make a dog instead.")

    page.evaluate("$('.send').click()")
    settle(page, 60)

    assert page.evaluate("calls.filter((c) => c[0] === 'stop')") == [["stop", "op-7"]]
    shown = page.evaluate(SEND)
    assert (shown["text"], shown["disabled"]) == ("Stopping…", True)
    assert shown["title"] == "Your message goes as soon as the model has stopped"
    assert page.evaluate("calls.filter((c) => c[0] === 'submit')") == []
    # A second press while it stops adds nothing.
    page.evaluate("$('.send').disabled = false; $('.send').click()")
    settle(page, 40)
    assert len(page.evaluate("calls.filter((c) => c[0] === 'stop')")) == 1
    # More of the reply arrives before it stops: the message still waits, and nothing is said.
    replying(page)
    settle(page, 60)
    assert page.evaluate(SEND)["text"] == "Stopping…"
    assert "box" not in told(page)

    replying(page, running=False)
    settle(page, 80)

    assert page.evaluate("calls.filter((c) => c[0] === 'submit')") == [["submit", "Make a dog instead."]]


def test_stop_with_an_empty_box_stops_and_sends_nothing(page):
    opened(page)
    replying(page)

    page.evaluate("$('.send').click()")
    settle(page, 60)
    assert page.evaluate(SEND)["title"] == "Waiting for the model to stop"

    replying(page, running=False)
    settle(page, 80)

    assert page.evaluate("calls.filter((c) => c[0] === 'stop')") == [["stop", "op-7"]]
    assert page.evaluate("calls.filter((c) => c[0] === 'submit')") == []
    assert page.evaluate(SEND)["text"] == "Send"
    # Nothing was waiting to go, so nothing is said about a message.
    assert "box" not in told(page)


WRITING = {"on": True, "jobs": {"j9": job(id="j9", state="writing", state_text="Writing its prompt…",
                                          status="Writing its prompt…", over=False)}}


def test_a_card_whose_prompt_the_model_writes_makes_send_the_breaker_too(page):
    opened(page)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [WRITING, reply_with('<macro name="krea.cat">x</macro>', ["j9"])])
    settle(page, 120)
    assert page.evaluate(SEND)["text"] == "Stop"

    page.evaluate("$('.send').click()")
    settle(page, 80)

    assert page.evaluate("requests('POST', '/plus/jobs/j9/cancel').length") == 1
    # No reply is being written, so none is stopped.
    assert page.evaluate("calls.filter((c) => c[0] === 'stop')") == []


def test_a_model_that_does_not_stop_in_time_gives_the_button_back(page):
    page.clock.install()
    opened(page)
    replying(page)
    typed(page, "Make a dog instead.")
    page.evaluate("$('.send').click()")
    page.clock.run_for(19_000)
    assert page.evaluate(SEND)["text"] == "Stopping…"

    page.clock.run_for(1_500)

    assert page.evaluate(SEND)["text"] == "Stop & send"
    said = "The model has not stopped yet, so your message is still in the box. Press Stop & send again."
    assert told(page) == said
    assert page.evaluate("$('.input').value") == "Make a dog instead."
    assert ["logged", said, "warn"] in page.evaluate("calls.map((c) => c.slice(0, 3))")
    assert page.evaluate("calls.filter((c) => c[0] === 'submit')") == []


def test_enter_never_stops_the_reply(page):
    opened(page)
    replying(page)
    typed(page, "Hello")

    page.evaluate("""$('.input').dispatchEvent(new KeyboardEvent('keydown',
        {key: 'Enter', bubbles: true, cancelable: true}))""")
    settle(page, 60)

    assert page.evaluate("calls.filter((c) => c[0] === 'stop' || c[0] === 'submit')") == []
    assert page.evaluate(SEND)["text"] == "Stop & send"


# ------------------------------------------------------------------ the queues --


def lanes(page, answers):
    """``POST /plus/lanes/<queue>/stop`` answered with ``answers[queue]``: a count, or
    the words of a refusal."""
    page.evaluate("""(answers) => { const serve = window.serve; window.serve = (m, p, b) => {
        const found = /^\\/plus\\/lanes\\/([a-z]+)\\/stop$/.exec(p);
        if (!found || m !== "POST") return serve(m, p, b);
        const answer = answers[found[1]];
        return typeof answer === "string" ? new Error(answer)
            : {ok: true, lane: found[1] === "video" ? "wangp" : "forge", stopped: answer};
    }; }""", answers)


QUEUES = {"on": True, "busy": True, "jobs": {
    "j4": job(id="j4", state="running", state_text="Running…", status="Running in Forge…", over=False),
    "j5": job(id="j5", state="queued", state_text="Queued", over=False),
    "j6": job(id="j6", macro="ltx.move", family="ltx23", kind="frame_video", lane="wangp",
              state="queued", state_text="Queued", over=False),
    "j7": job(id="j7", state="done", state_text="Done")}}
CALLS = [("krea.cat", "a", "j4"), ("krea.cat", "b", "j5"), ("ltx.move", "c", "j6"), ("krea.cat", "d", "j7")]
LANES = """$$('.job').map((card) => [card.dataset.job || card.querySelector('[data-job]')
    && card.querySelector('[data-job]').dataset.job,
    [...card.querySelectorAll('.job-act.lane')].map((b) => [b.textContent, b.dataset.lane])])"""


def queues(page):
    """Each call a reply of its own: one card a reply (2026-12-21, docs/28 §91.4), so
    every run here has a card of its own on screen at once."""
    opened(page)
    rows = []
    for at, (macro, words, run) in enumerate(CALLS):
        rows.append({"index": 2 * at, "role": "user", "text": "Make one."})
        rows.append({"index": 2 * at + 1, "role": "assistant", "text": f'<macro name="{macro}">{words}</macro>',
                     "plus_jobs": [run]})
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [QUEUES, rows])
    settle(page, 150)


def test_each_card_being_made_offers_its_queues_breaker(page):
    queues(page)

    found = page.evaluate(LANES)

    assert [lane for _, lane in found] == [[["Stop all images", "image"]], [["Stop all images", "image"]],
                                           [["Stop all videos", "video"]], []]
    title = page.evaluate("$$('.job-act.lane')[0].title")
    assert title == ("Stop the image queue: every picture Conversation+ is making or has waiting, in "
                     "every thread, is cancelled")


def test_a_replys_card_keeps_its_breaker_while_any_of_its_runs_is_to_be_made(page):
    """The four calls in one reply: its card shows the run tapped in its gallery, and its
    breaker stays while any run of the reply is still to be made, the finished run's too
    (2026-12-21: "Stop all images stays for the whole reply"), a queue's each."""
    opened(page)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [QUEUES, reply_with(" ".join(f'<macro name="{macro}">{words}</macro>' for macro, words, _ in CALLS),
                                      [run for _, _, run in CALLS])])
    settle(page, 150)
    found = []
    for _, _, run in CALLS:
        pick_run(page, run)
        found.extend(page.evaluate(LANES))

    # Pictures and a video still to be made: both queues' Stop, the selected run's own first,
    # whichever run is selected -- a finished picture selected hid the video's Stop.
    both = [["Stop all images", "image"], ["Stop all videos", "video"]]
    assert found == [["j4", both], ["j5", both], ["j6", both[::-1]], ["j7", both]]


def test_stop_all_images_stops_the_image_queue_and_says_how_many(page):
    # The page's own clock held still: the only ask after the jobs is the stop's own.
    page.clock.install()
    queues(page)
    lanes(page, {"image": 2})
    page.evaluate("window.hold = '/plus/lanes/image/stop'")

    page.evaluate("$$('.job-act.lane[data-lane=\"image\"]')[1].click()")
    settle(page, 60)

    # While it is asked, every Stop all images of the room is held; the video's is not.
    held = page.evaluate("$$('.job-act.lane').map((b) => [b.dataset.lane, b.disabled])")
    assert held == [["image", True], ["image", True], ["video", False]]
    asked = page.evaluate("requests('GET', '/plus/jobs?').length")
    page.evaluate("release()")
    settle(page, 80)

    assert page.evaluate("requests('POST', '/plus/lanes/')") == [
        ["request", "POST", "/plus/lanes/image/stop", {}]]
    assert told(page) == "Stopped 2 images."
    # The queue is asked after at once, as after a card's own Cancel.
    assert page.evaluate("requests('GET', '/plus/jobs?').length") == asked + 1


def test_stop_all_videos_with_nothing_waiting_says_so(page):
    queues(page)
    lanes(page, {"video": 0})

    page.evaluate("$('.job-act.lane[data-lane=\"video\"]').click()")
    settle(page, 100)

    assert page.evaluate("requests('POST', '/plus/lanes/').map((c) => c[2])") == ["/plus/lanes/video/stop"]
    assert told(page) == "Nothing was waiting in the video queue."


def test_one_stopped_picture_is_said_as_one(page):
    queues(page)
    lanes(page, {"image": 1})

    page.evaluate("$('.job-act.lane[data-lane=\"image\"]').click()")
    settle(page, 100)

    assert told(page) == "Stopped 1 image."


def test_a_refused_stop_says_why_and_gives_the_buttons_back(page):
    queues(page)
    lanes(page, {"image": "A queue is images or videos."})

    page.evaluate("$('.job-act.lane[data-lane=\"image\"]').click()")
    settle(page, 100)

    assert told(page) == "A queue is images or videos."
    assert ["logged", "A queue is images or videos.", "warn"] in page.evaluate("calls.map((c) => c.slice(0, 3))")
    assert page.evaluate("$$('.job-act.lane').map((b) => b.disabled)") == [False, False, False]


# ------------------------------------------------------------ a stopped run's tile --


# A run's tile in its reply's gallery, while it is a stopped run's soft mark; null otherwise.
TILE = """(run) => { const tile = $(`.strip-item[data-run="${run}"]`);
    if (!tile || !tile.classList.contains('cancelled')) return null;
    const box = tile.getBoundingClientRect();
    const strip = tile.closest('.job-strip');
    return {label: tile.getAttribute('aria-label'), title: tile.title, words: tile.textContent,
            mark: !!tile.querySelector('svg.job-stopped-mark'),
            width: Math.round(box.width), height: Math.round(box.height),
            tile: Math.round(parseFloat(strip.style.getPropertyValue('--strip-tile')))}; }"""
# A run's tile while it waits: its frame at the shape it is to make, and the tile's box.
WAITING = """(run) => { const tile = $(`.strip-item[data-run="${run}"]`);
    const frame = tile.querySelector('.strip-wait').getBoundingClientRect();
    const box = tile.getBoundingClientRect();
    return {ratio: Math.round(frame.width / frame.height * 100) / 100,
            width: Math.round(box.width), height: Math.round(box.height)}; }"""


def stopped(page, jobs, text):
    opened(page)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": jobs}, reply_with(text, list(jobs))])
    settle(page, 200)


def test_a_run_stopped_before_it_made_anything_leaves_a_soft_tile(page):
    """Its place in its reply's gallery (one gallery a reply, docs/28 §91.4): the soft
    mark, as big as a picture of the gallery, with no words but its title."""
    stopped(page, {"j1": job(id="j1", state="cancelled", state_text="Cancelled", outputs=[],
                             size={"width": 1024, "height": 512})},
            '<macro name="krea.cat">a</macro>')

    found = page.evaluate(TILE, "j1")

    assert found["label"] == found["title"] == "Picture 1 · Cancelled"
    assert found["words"] == "" and found["mark"] is True
    # A picture's tile is the gallery's height tall, at the shape it was to make (two
    # by one), with the room under it for the bar that marks the card's run (§97).
    assert abs(found["width"] - 2 * found["tile"]) <= 1, "as wide as its picture would be"
    assert abs(found["height"] - (found["tile"] + 5)) <= 1, "as tall as a picture of its gallery"


def test_a_stopped_runs_tile_keeps_the_room_its_frame_had(page):
    """While a run waits its frame is the shape it is to make -- its own size, else
    square -- and once its run is stopped the soft mark takes the same room in the
    gallery, so nothing under it moves (2026-12-21, the always-keep rule; docs/28 §91.4).
    The card's own lone tile the shape of its picture is gone with the card's picture:
    the gallery took its place. The reply has words enough to fill a reply's width, as
    a reply with words does: one with no words is only as wide as its card's buttons."""
    stopped(page, {"j1": job(id="j1", state="queued", state_text="Queued", outputs=[], over=False,
                             size={"width": 1024, "height": 512}),
                   "j2": job(id="j2", macro="ltx.move", family="ltx23", kind="frame_video",
                             lane="wangp", state="queued", state_text="Queued", outputs=[], over=False)},
            'Here are both of them: the grey cat asleep on the sill in the morning light, and the '
            'dog running through the long grass down by the river. <macro name="krea.cat">a</macro> '
            '<macro name="ltx.move">b</macro>')
    waiting = [page.evaluate(WAITING, run) for run in ("j1", "j2")]
    # 1024 by 512; ltx.move keeps no size.
    assert [one["ratio"] for one in waiting] == [2.0, 1.0]

    page.evaluate("""() => { const plus = fake.view.conversation.plus;
        ['j1', 'j2'].forEach((id) => { plus.jobs[id] = Object.assign({}, plus.jobs[id],
            {state: 'cancelled', state_text: 'Cancelled', over: true}); });
        setPlus(plus); }""")
    settle(page, 200)

    now = [page.evaluate(TILE, run) for run in ("j1", "j2")]
    assert all(one and one["mark"] for one in now)
    assert [(one["width"], one["height"]) for one in now] == [(one["width"], one["height"]) for one in waiting]


def test_a_run_that_failed_or_is_done_leaves_no_such_tile(page):
    stopped(page, {"j1": job(id="j1", state="failed", state_text="Failed", error="No.", outputs=[]),
                   "j2": job(id="j2", state="queued", state_text="Queued", outputs=[], over=False)},
            '<macro name="krea.cat">a</macro> <macro name="krea.cat">b</macro>')

    assert page.evaluate("$$('.strip-item').map((tile) => tile.dataset.run)") == ["j1", "j2"]
    assert page.evaluate(TILE, "j1") is None and page.evaluate(TILE, "j2") is None


def test_in_a_row_of_runs_a_stopped_run_is_the_same_soft_mark(page):
    out = "/model-chain/conversation/v2/plus/output/{}/1"
    first = job(id="j1", call="j1", seq=1, outputs=[{"kind": "image", "number": 1, "width": 160,
                                                       "height": 120, "url": out.format("j1")}])
    stopped(page, {"j1": first,
                   "j2": job(id="j2", call="j1", seq=2, state="cancelled", state_text="Cancelled", outputs=[]),
                   "j3": job(id="j3", call="j1", seq=3, state="failed", state_text="Failed", outputs=[])},
            '<macro name="krea.cat">a</macro>')

    found = page.evaluate("""$$('.strip-item.empty').map((item) => ({run: item.dataset.run,
        title: item.title, label: item.getAttribute('aria-label'),
        cancelled: item.classList.contains('cancelled'),
        mark: !!item.querySelector('svg.job-stopped-mark'),
        note: (item.querySelector('.strip-note') || {}).textContent || ''}))""")

    assert found == [
        {"run": "j2", "title": "Picture 2 · Cancelled", "label": "Picture 2 · Cancelled", "cancelled": True,
         "mark": True, "note": ""},
        {"run": "j3", "title": "Picture 3 · Nothing made", "label": "Picture 3 · Nothing made",
         "cancelled": False, "mark": False, "note": "Nothing made"}]


@pytest.mark.parametrize("state", ["cancelled"])
def test_the_mark_is_drawn_in_the_text_colour_softly(page, state):
    stopped(page, {"j1": job(id="j1", state=state, state_text="Cancelled", outputs=[])},
            '<macro name="krea.cat">a</macro>')

    found = page.evaluate("""() => { const mark = $('.strip-item.cancelled svg.job-stopped-mark');
        const style = getComputedStyle(mark);
        return {opacity: style.opacity, ring: mark.querySelector('circle').getAttribute('stroke'),
                square: mark.querySelector('rect').getAttribute('fill')}; }""")

    assert found == {"opacity": "0.5", "ring": "currentColor", "square": "currentColor"}
