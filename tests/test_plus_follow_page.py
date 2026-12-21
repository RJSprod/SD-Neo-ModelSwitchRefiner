"""Conversation+'s room stays at its end while what it draws grows, in Chromium.

2026-12-13: "I noticed that if a request multiple media, each time one is finished
and draws into our chat, the scroll jumps. I am no longer stuck to bottom ...
whenever a new event, new reply, new media, etc is drawn, the scroll position stays
locked to bottom of the page, unless user has travelled away." The room (and the
WanGP studio it is built on) followed the end only when the transcript's own box
changed size or a card was put in: a picture that arrived after it -- a card's, or
a message's own, fetched again for every bubble a new revision makes -- grew its
bubble below the reader and nothing followed it. Every bubble is watched now, as
the Forge Assistant's panel watches its rows (docs/22 §3.62).

The room of ``tests/test_plus_page.py``.
"""

from __future__ import annotations

import base64

from test_plus_page import browser, job, page, settle  # noqa: F401

OUT = "/model-chain/conversation/v2/plus/output/{}/1"

# A picture of a real size, handed over by the store a moment after it is asked for,
# as the page's own store hands one over once it has fetched it.
LATE = "data:image/svg+xml;base64," + base64.b64encode(
    b"<svg xmlns='http://www.w3.org/2000/svg' width='320' height='240'>"
    b"<rect width='320' height='240' fill='#36c'/></svg>").decode()

SLOW_PICTURES = """(late) => { window.fake.picture = (address) => {
    calls.push(["picture", address]);
    return new Promise((resolve) => setTimeout(() => resolve(late), 250)); }; }"""

# How far the transcript is from its end, and whether Jump to latest shows.
DOCK = """() => { const t = $('.transcript');
    return {end: Math.round(t.scrollHeight - t.scrollTop - t.clientHeight),
            jump: !$('.jump').hidden}; }"""


ON_SCREEN = "Math.round($('.transcript').firstElementChild.getBoundingClientRect().top)"


def making(identifier):
    return job(id=identifier, call=identifier, seq=1, state="running", state_text="Running…",
               over=False, outputs=[], started=100.0)


def made(identifier, number):
    """Done, a later copy of the job than the one being made (a copy is taken only
    when its ``seq`` is not lower)."""
    outputs = [{"kind": "image", "number": number, "width": 320, "height": 240,
                "url": OUT.format(identifier)}]
    return job(id=identifier, call=identifier, seq=2, outputs=outputs)


def thread(jobs):
    """A thread long enough to scroll: a message with its own picture, words, and a
    reply whose three calls are being made."""
    rows = [{"index": 0, "role": "user", "text": "Here is my cat.",
             "attachment": {"url": "/model-chain/conversation/v2/picture/a1", "available": True}}]
    for at in range(1, 13):
        rows.append({"index": at, "role": "assistant" if at % 2 else "user",
                     "text": " ".join(["Words to scroll past."] * 12)})
    rows.append({"index": 13, "role": "user", "text": "Make me three cats."})
    rows.append({"index": 14, "role": "assistant", "text": "Three cats, coming up.",
                 "plus_jobs": ["j1", "j2", "j3"]})
    return [{"on": True, "jobs": jobs}, rows]


def opened(page):
    page.evaluate(SLOW_PICTURES, LATE)
    page.evaluate("openPlus()")
    jobs = {name: making(name) for name in ("j1", "j2", "j3")}
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", thread(jobs))
    settle(page, 600)
    return jobs


def test_each_picture_drawn_keeps_the_room_at_its_end(page):
    jobs = opened(page)
    assert page.evaluate(DOCK) == {"end": 0, "jump": False}

    seen = []
    for number, name in enumerate(("j1", "j2", "j3"), start=1):
        jobs[name] = made(name, number)
        page.evaluate("([plus, rows]) => setPlus(plus, rows)", thread(jobs))
        # Drawn at once, and again once its picture -- and the message's own,
        # fetched again for the bubble the new revision made -- has arrived.
        settle(page, 600)
        seen.append(page.evaluate(DOCK))

    # Each in its tile of the reply's gallery (one gallery a reply, docs/28 §91.4).
    assert page.evaluate("$$('.job .strip-item img[src^=\"data:image/svg\"]').length") == 3
    assert seen == [{"end": 0, "jump": False}] * 3


def test_a_reader_who_scrolled_away_is_left_where_they_are(page):
    jobs = opened(page)
    box = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect();"
                        " return [r.left + r.width / 2, r.top + r.height / 2]; }")
    page.mouse.move(*box)
    page.mouse.wheel(0, -400)
    settle(page, 400)
    # Where the first message is on the screen: the Last line coming over the room
    # with the first picture moves the room's box, and the reader is left where they
    # were on the screen, not at the same scroll.
    top = page.evaluate(ON_SCREEN)
    left = page.evaluate(DOCK)

    jobs["j1"] = made("j1", 1)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", thread(jobs))
    settle(page, 600)

    assert left["end"] > 100 and left["jump"] is True
    assert page.evaluate(ON_SCREEN) == top
    assert page.evaluate(DOCK)["jump"] is True

    # Jump to latest docks it again, and the next picture keeps it there.
    page.evaluate("$('.jump').click()")
    settle(page, 100)
    jobs["j2"] = made("j2", 2)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", thread(jobs))
    settle(page, 600)
    assert page.evaluate(DOCK) == {"end": 0, "jump": False}
