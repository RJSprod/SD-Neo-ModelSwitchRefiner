"""Conversation+'s room laid out again, in Chromium (2026-12-15).

"We dont really need the conversation+ controls to always be there ... a top bar that
only shows up when you drag / scroll down on the view ... Scrolling to see the most
recent content would make it hide again"; "we should be able to combine the header in
general, with the LLM studio settings ... I want the conversation thread and the reply
area to be the full view"; "Don't forget, i still need the status bar for the
conversation"; Jump to latest "shouldn't take a whole row, i expected it to be a
floating button on the conversation canvas"; "it would be nice if the chat bubbles did
not abruptly cut off"; and "I get some weird wasted blank spacing after i submit a
retry sometimes".

The room of ``tests/test_plus_page.py``, put inside a stand-in of LLM Studio's column
with its own bar, ☰ and model chip.
"""

from __future__ import annotations

from test_plus_full_view_place_page import count, draw
from test_plus_full_view_place_page import thread as count_thread
from test_plus_page import browser, page, settle  # noqa: F401

WORDS = " ".join(["Words to scroll past."] * 14)

STUDIO = """() => {
    const studio = document.createElement('div');
    studio.id = 'mc-llm-studio';
    studio.innerHTML = '<div id="mc-llm-shellbar"><button id="mc-llm-menu">☰</button>'
        + '<button id="mc-llm-runtime">● Loaded</button></div>';
    const holder = document.getElementById('mc-plus-holder');
    holder.parentNode.insertBefore(studio, holder);
    studio.appendChild(holder);
    const style = document.createElement('style');
    style.textContent = '#mc-llm-studio[data-mc-plus-full] #mc-llm-shellbar { display: none !important; }';
    document.head.appendChild(style);
    window.pressed = [];
    ['mc-llm-menu', 'mc-llm-runtime'].forEach((id) => document.getElementById(id)
        .addEventListener('click', () => window.pressed.push(id)));
    window.fitted = 0;
    window.mcLlmFit = () => { window.fitted += 1; };
}"""

BAR = """() => { const bar = $('.topbar'); const t = $('.transcript');
    return {open: bar.dataset.open, visible: getComputedStyle(bar).visibility,
            end: Math.round(t.scrollHeight - t.scrollTop - t.clientHeight),
            top: Math.round(t.scrollTop)}; }"""


def rows(many):
    found = [{"index": 0, "role": "user", "text": "Hello."}]
    for at in range(1, many):
        found.append({"index": at, "role": "assistant" if at % 2 else "user", "text": WORDS})
    return found


def opened(page, many=14):
    page.evaluate(STUDIO)
    page.evaluate("openPlus()")
    page.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", rows(many))
    settle(page, 600)


def wheel_up(page, by=300):
    box = page.evaluate("() => { const r = $('.transcript').getBoundingClientRect();"
                        " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }")
    page.mouse.move(box["x"], box["y"])
    page.mouse.wheel(0, -by)
    settle(page, 400)


def test_at_the_end_the_bar_is_put_away_and_comes_back_when_scrolled_up(page):
    opened(page)
    shown = page.evaluate(BAR)
    assert shown["end"] <= 2 and shown["open"] == "0" and shown["visible"] == "hidden"

    wheel_up(page)
    shown = page.evaluate(BAR)
    assert shown["open"] == "1" and shown["visible"] == "visible" and shown["end"] > 100

    # Back to the newest: put away again.
    page.evaluate("$('.jump').click()")
    settle(page, 400)
    assert page.evaluate(BAR)["open"] == "0"


def test_a_conversation_with_nothing_to_scroll_keeps_the_bar(page):
    opened(page, many=2)
    assert page.evaluate(BAR)["open"] == "1"


def test_the_first_message_is_never_under_the_bar(page):
    opened(page)
    wheel_up(page, 40000)
    clear = page.evaluate("""() => { const bar = $('.topbar').getBoundingClientRect();
        const first = $('.transcript').firstElementChild.getBoundingClientRect();
        return first.top >= bar.bottom - 1; }""")
    assert clear is True


def test_llm_studio_s_bar_is_hidden_and_its_buttons_are_in_the_room(page):
    opened(page)
    assert page.evaluate("document.getElementById('mc-llm-studio').hasAttribute('data-mc-plus-full')")
    assert page.evaluate("getComputedStyle(document.getElementById('mc-llm-shellbar')).display") == "none"
    assert page.evaluate("window.fitted") >= 1
    wheel_up(page)
    assert page.evaluate("$('.llm-chip').textContent") == "● Loaded"
    page.evaluate("$('.llm-menu').click(); $('.llm-chip').click()")
    assert page.evaluate("window.pressed") == ["mc-llm-menu", "mc-llm-runtime"]
    assert page.evaluate("$('.topbar').hasAttribute('data-mc-llm-bar')") is True


def test_the_room_put_away_gives_llm_studio_its_bar_back(page):
    opened(page)
    page.evaluate("document.getElementById('mc-plus-holder').style.display = 'none'")
    settle(page, 300)
    assert not page.evaluate("document.getElementById('mc-llm-studio').hasAttribute('data-mc-plus-full')")


def test_the_status_and_last_lines_stay_by_the_reply_box(page):
    opened(page)
    placed = page.evaluate("""() => ({
        lastBeforeStatus: $('.lastrow').nextElementSibling === $('.status'),
        statusInBar: $('.topbar').contains($('.status')),
        lastInBar: $('.topbar').contains($('.lastrow'))})""")
    assert placed == {"lastBeforeStatus": True, "statusInBar": False, "lastInBar": False}


def test_jump_to_latest_floats_over_the_conversation(page):
    opened(page)
    tall = page.evaluate("$('.transcript').clientHeight")
    wheel_up(page)
    found = page.evaluate("""() => { const j = $('.jump'); const t = $('.transcript');
        const a = j.getBoundingClientRect(); const b = t.getBoundingClientRect();
        return {hidden: j.hidden, position: getComputedStyle(j).position, tall: t.clientHeight,
                inside: a.top >= b.top && a.bottom <= b.bottom}; }""")
    assert found == {"hidden": False, "position": "absolute", "tall": tall, "inside": True}


def test_the_conversation_fades_at_its_edges(page):
    opened(page)
    mask = page.evaluate("getComputedStyle($('.transcript')).maskImage || "
                         "getComputedStyle($('.transcript')).webkitMaskImage")
    assert "linear-gradient" in mask and "transparent" in mask.replace("rgba(0, 0, 0, 0)", "transparent")


CARD_HEIGHT = """() => { const card = $$('.job').find((one) => one.getClientRects().length);
    return {min: card.style.minHeight, height: card.offsetHeight}; }"""


def test_a_card_is_its_own_height_once_nothing_is_being_made(page):
    page.evaluate(STUDIO)
    page.evaluate("openPlus()")
    draw(page, count(2, 3), count_thread(after=0))
    settle(page, 400)
    draw(page, count(3, 4), count_thread(after=0))
    settle(page, 400)
    draw(page, count(6, 0), count_thread(after=0))
    settle(page, 400)
    assert page.evaluate(CARD_HEIGHT)["min"] == ""


def test_a_key_that_scrolls_up_shows_the_bar_too(page):
    opened(page)
    page.evaluate("$('.transcript').focus()")
    page.keyboard.press("PageUp")
    settle(page, 400)
    assert page.evaluate(BAR)["open"] == "1"


def test_the_bar_stays_while_something_in_it_has_the_keyboard(page):
    opened(page)
    wheel_up(page)
    page.evaluate("$('.pinned').focus()")
    page.evaluate("() => { const t = $('.transcript'); t.scrollTop = t.scrollHeight; }")
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "1"
    page.evaluate("$('.pinned').blur()")
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "0"


def test_the_chip_says_what_llm_studio_s_says_when_the_bar_shows(page):
    opened(page)
    page.evaluate("document.getElementById('mc-llm-runtime').textContent = '○ Unloaded'")
    wheel_up(page)
    assert page.evaluate("$('.llm-chip').textContent") == "○ Unloaded"
