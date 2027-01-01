"""A reader who is not docked is not moved by what shrinks under them, in Chromium.

2026-12-19: "the card redraw a lot and I get scrolled to different locations when am waiting
on reply to finish, or media, or requesting re roll or again. Can you please work to reduce
unwanted jumping while also respecting our sticky to bottom rules?"

A reply cleared for Retry, or a card drawn again as Again or a re-roll starts, made the
conversation shorter under a reader near its end; the browser moved them up to keep its end
in view, the room could not put their place back past the end, and a press of theirs on the
transcript as it happened -- the tap on Again itself -- made that scroll theirs, and docked
them. Room is kept under the end instead (``holdRoom``), taken in as the conversation grows
into it or the reader scrolls up from it (``trimRoom``), and gone once they are docked.

The room of ``tests/test_plus_page.py``.
"""

from __future__ import annotations

from test_plus_page import browser, page, settle  # noqa: F401

LONG = " ".join(["Words to scroll past."] * 60)

STATE = """() => { const t = $('.transcript');
    const row = t.querySelector('[data-row="13"]');
    return {end: Math.round(t.scrollHeight - t.scrollTop - t.clientHeight),
            jump: !$('.jump').hidden,
            top: Math.round(row.getBoundingClientRect().top),
            room: t.style.paddingBottom}; }"""


def rows(last: str):
    found = []
    for at in range(0, 13):
        found.append({"index": at, "role": "assistant" if at % 2 else "user",
                      "text": " ".join(["Words to scroll past."] * 12)})
    found.append({"index": 13, "role": "user", "text": "Tell me more."})
    found.append({"index": 14, "role": "assistant", "text": last})
    return found


def draw(page, last: str):
    page.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", rows(last))
    settle(page, 300)


def middle(page):
    return page.evaluate("() => { const r = $('.transcript').getBoundingClientRect();"
                         " return [r.left + r.width / 2, r.top + r.height / 2]; }")


def opened(page):
    page.evaluate("openPlus()")
    draw(page, LONG)
    page.mouse.move(*middle(page))
    # Near the end, by the reader's own wheel: not docked.
    page.mouse.wheel(0, -120)
    settle(page, 500)
    state = page.evaluate(STATE)
    assert state["jump"] is True and 60 < state["end"] < 400
    return state


def test_a_reply_cleared_under_the_reader_leaves_them_where_they_are(page):
    before = opened(page)

    draw(page, "…")
    after = page.evaluate(STATE)

    assert after["top"] == before["top"]
    assert after["jump"] is True
    assert after["room"].startswith("calc(")

    # The reply written again grows into the room, and the room goes.
    draw(page, LONG)
    grown = page.evaluate(STATE)
    assert grown["top"] == before["top"]
    assert grown["room"] == ""


def test_a_press_on_the_transcript_as_it_shrinks_does_not_dock_them(page):
    before = opened(page)
    # Beside the messages: a press on one is a tap of it as it ends, since it stays the same
    # element (docs/28 §135), and shows its actions.
    spot = page.evaluate("""() => { const r = $('.transcript [data-row="13"]').getBoundingClientRect();
        return [$('.transcript').getBoundingClientRect().left + 6, r.top + r.height / 2]; }""")
    page.mouse.move(*spot)
    page.mouse.down()
    draw(page, "…")
    settle(page, 520)
    page.mouse.up()
    settle(page, 500)

    after = page.evaluate(STATE)
    assert after["top"] == before["top"]
    assert after["jump"] is True

    # What comes next does not take them to the end.
    draw(page, LONG + " " + LONG)
    assert page.evaluate(STATE)["top"] == before["top"]


def test_the_readers_wheel_to_the_conversations_end_docks_them_without_room(page):
    opened(page)
    draw(page, "…")
    for _ in range(12):
        page.mouse.wheel(0, 200)
        settle(page, 60)
    settle(page, 400)

    state = page.evaluate(STATE)
    assert state["jump"] is False
    assert state["end"] == 0
    assert state["room"] == ""

    # Docked, it follows the end as ever.
    draw(page, LONG)
    assert page.evaluate(STATE)["end"] == 0
