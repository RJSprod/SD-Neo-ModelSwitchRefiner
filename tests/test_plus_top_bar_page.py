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


def middle(page):
    return page.evaluate("() => { const r = $('.transcript').getBoundingClientRect();"
                         " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }")


def wheel_up(page, by=300, steps=7):
    """The wheel kept turning back for over half a second and less than one, which is what
    shows the bar (2026-12-24: "require only 0.5s, 1s is too long!"; a second before)."""
    box = middle(page)
    page.mouse.move(box["x"], box["y"])
    for _ in range(steps):
        page.mouse.wheel(0, -by / steps)
        settle(page, 110)
    settle(page, 300)


def finger(page):
    cdp = page.context.new_cdp_session(page)
    cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 1})
    box = middle(page)

    def touch(kind, y):
        points = [] if kind == "touchEnd" else [{"x": box["x"], "y": y}]
        cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})
    return box, touch


def test_at_the_end_the_bar_is_put_away_and_comes_back_when_scrolled_back_and_held(page):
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


def test_the_conversation_fades_at_its_foot_and_not_at_its_top(page):
    """2026-12-27: "remove the entire top gradient shadow that we have fading in from the top
    of the conversation+"."""
    opened(page)
    mask = page.evaluate("getComputedStyle($('.transcript')).maskImage || "
                         "getComputedStyle($('.transcript')).webkitMaskImage")
    clear = "rgba(0, 0, 0, 0)"
    assert mask.startswith("linear-gradient(to top, " + clear) and mask.count(clear) == 1
    assert page.evaluate("getComputedStyle($('.topbar')).boxShadow") == "none"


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
    page.evaluate("$('.batch-select').focus()")
    page.evaluate("() => { const t = $('.transcript'); t.scrollTop = t.scrollHeight; }")
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "1"
    page.evaluate("$('.batch-select').blur()")
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "0"


def test_the_chip_says_what_llm_studio_s_says_when_the_bar_shows(page):
    opened(page)
    page.evaluate("document.getElementById('mc-llm-runtime').textContent = '○ Unloaded'")
    wheel_up(page)
    assert page.evaluate("$('.llm-chip').textContent") == "○ Unloaded"


# -- shown by a pull held for half a second, put away by anything forward (2026-12-17) ------ #

def test_one_quick_turn_of_the_wheel_back_does_not_show_the_bar(page):
    opened(page)
    box = middle(page)
    page.mouse.move(box["x"], box["y"])
    for _ in range(4):
        page.mouse.wheel(0, -80)
        settle(page, 100)
    settle(page, 500)
    shown = page.evaluate(BAR)
    assert shown["end"] > 100 and shown["open"] == "0"


def test_a_finger_dragged_down_and_held_shows_the_bar_after_half_a_second(page):
    opened(page)
    box, touch = finger(page)
    touch("touchStart", box["y"])
    touch("touchMove", box["y"] + 10)
    touch("touchMove", box["y"] + 40)
    settle(page, 250)
    assert page.evaluate(BAR)["open"] == "0"
    settle(page, 400)
    assert page.evaluate(BAR)["open"] == "1"
    touch("touchEnd", 0)


def test_a_pull_let_go_before_the_half_second_shows_nothing(page):
    opened(page)
    box, touch = finger(page)
    touch("touchStart", box["y"])
    touch("touchMove", box["y"] + 60)
    settle(page, 300)
    touch("touchEnd", 0)
    settle(page, 1200)
    assert page.evaluate(BAR)["open"] == "0"


def test_a_pull_at_the_very_top_shows_the_bar_too(page):
    opened(page)
    page.evaluate("() => { const t = $('.transcript'); t.scrollTop = 0; }")
    settle(page, 200)
    page.evaluate("$('.topbar').dataset.open = '0'")
    box, touch = finger(page)
    touch("touchStart", box["y"])
    touch("touchMove", box["y"] + 30)
    settle(page, 1200)
    assert page.evaluate(BAR)["open"] == "1"
    touch("touchEnd", 0)


def test_a_finger_dragged_up_puts_the_bar_away(page):
    opened(page)
    wheel_up(page, 900)
    assert page.evaluate(BAR)["open"] == "1"
    box, touch = finger(page)
    touch("touchStart", box["y"])
    touch("touchMove", box["y"] - 30)
    settle(page, 200)
    touch("touchEnd", 0)
    shown = page.evaluate(BAR)
    assert shown["open"] == "0" and shown["end"] > 100


def test_the_wheel_turned_forward_puts_the_bar_away_far_from_the_end(page):
    opened(page)
    wheel_up(page, 2000)
    assert page.evaluate(BAR)["open"] == "1"
    page.mouse.wheel(0, 120)
    settle(page, 300)
    shown = page.evaluate(BAR)
    assert shown["open"] == "0" and shown["end"] > 100


def test_the_layout_moving_the_place_forward_leaves_the_bar(page):
    opened(page)
    wheel_up(page, 2000)
    assert page.evaluate(BAR)["open"] == "1"
    settle(page, 600)
    page.evaluate("() => { const t = $('.transcript'); t.scrollTop += 120; }")
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "1"


def test_a_pull_turned_back_up_before_the_half_second_shows_nothing(page):
    opened(page)
    box, touch = finger(page)
    touch("touchStart", box["y"])
    touch("touchMove", box["y"] + 40)
    settle(page, 400)
    touch("touchMove", box["y"] - 20)
    settle(page, 900)
    assert page.evaluate(BAR)["open"] == "0"
    touch("touchEnd", 0)


# -- a scroll held for half a second shows it too, forward included (2026-12-21) ------------ #

def wheel_down(page, by=300, steps=7):
    """The wheel kept turning forward for over half a second (2026-12-21: "lets also add
    scrolling down"; 2026-12-24: "require only 0.5s")."""
    box = middle(page)
    page.mouse.move(box["x"], box["y"])
    for _ in range(steps):
        page.mouse.wheel(0, by / steps)
        settle(page, 110)
    settle(page, 300)


def test_the_wheel_kept_turning_forward_at_the_end_shows_the_bar(page):
    opened(page)
    assert page.evaluate(BAR)["open"] == "0"
    wheel_down(page)
    shown = page.evaluate(BAR)
    assert shown["open"] == "1" and shown["visible"] == "visible" and shown["end"] <= 2


def test_one_quick_turn_of_the_wheel_forward_shows_nothing(page):
    opened(page)
    box = middle(page)
    page.mouse.move(box["x"], box["y"])
    for _ in range(4):
        page.mouse.wheel(0, 80)
        settle(page, 100)
    settle(page, 500)
    assert page.evaluate(BAR)["open"] == "0"


def test_a_bar_asked_for_at_the_end_stays_as_the_reply_grows_and_goes_with_the_next_turn(page):
    opened(page)
    wheel_down(page)
    assert page.evaluate(BAR)["open"] == "1"
    # The layout keeping the reader docked as a reply is written: forward, at the end.
    page.evaluate("""() => { const t = $('.transcript'); const more = document.createElement('div');
        more.style.height = '300px'; t.appendChild(more); t.scrollTop = t.scrollHeight; }""")
    settle(page, 300)
    shown = page.evaluate(BAR)
    assert shown["open"] == "1" and shown["end"] <= 2
    # The reader's next turn forward puts it away.
    page.mouse.wheel(0, 120)
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "0"


def test_the_wheel_kept_turning_forward_far_from_the_end_shows_the_bar_after_hiding_it(page):
    opened(page, many=30)
    wheel_up(page, 6000)
    assert page.evaluate(BAR)["open"] == "1"
    box = middle(page)
    page.mouse.move(box["x"], box["y"])
    page.mouse.wheel(0, 30)
    settle(page, 150)
    assert page.evaluate(BAR)["open"] == "0"
    for _ in range(10):
        page.mouse.wheel(0, 30)
        settle(page, 110)
    shown = page.evaluate(BAR)
    assert shown["open"] == "1" and shown["end"] > 100


def test_a_sideways_wheel_never_counts(page):
    opened(page)
    box = middle(page)
    page.mouse.move(box["x"], box["y"])
    for _ in range(12):
        page.mouse.wheel(120, 0)
        settle(page, 110)
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "0"


def test_a_key_held_down_shows_the_bar_after_half_a_second(page):
    opened(page)
    page.evaluate("$('.transcript').focus()")
    page.keyboard.down("ArrowDown")
    settle(page, 400)
    assert page.evaluate(BAR)["open"] == "0"
    for _ in range(12):
        page.keyboard.down("ArrowDown")
        settle(page, 60)
    page.keyboard.up("ArrowDown")
    settle(page, 200)
    assert page.evaluate(BAR)["open"] == "1"
    # A new press of a key that goes forward puts it away.
    settle(page, 400)
    page.keyboard.press("ArrowDown")
    settle(page, 200)
    assert page.evaluate(BAR)["open"] == "0"


# -- what is on the bar, and behind ⋯ (2026-12-26, docs/28 §117) ---------------------------- #

PLACED = """() => { const at = (one) => $(one).getBoundingClientRect();
    const seen = (one) => { const box = at(one); return box.width > 0 && box.height > 0; };
    const bar = at('.topbar');
    const parts = ['.llm-menu', '.manage-threads', '.head .fresh', '.batch', '.bar-loras', '.head .plus-settings', '.more'];
    return {tall: bar.height, seen: parts.every(seen), list: at('.manage-threads').width,
            inside: parts.every((one) => at(one).left >= bar.left - 0.5 && at(one).right <= bar.right + 0.5),
            lines: new Set(parts.map((one) => Math.round((at(one).top + at(one).bottom) / 6))).size,
            word: getComputedStyle($('.fresh-word')).display !== 'none', label: $('.head .fresh').getAttribute('aria-label')}; }"""

LORAS = {"on": True, "jobs": {}, "loras": {"count": 12, "macro": "moss.image", "macro_id": "m1"}}


def compared(page, plus=LORAS):
    """The room with the LoRAs button's script loaded before it."""
    from test_plus_page import ROOT
    page.add_script_tag(content=(ROOT / "javascript" / "forge_assistant_compare.js").read_text(encoding="utf-8"))
    page.evaluate("openPlus()")
    page.evaluate("(plus) => setPlus(plus)", plus)
    settle(page, 200)


def width(page, many):
    page.evaluate(f"document.getElementById('mc-plus-room').style.width = '{many}px'")
    settle(page, 200)
    return page.evaluate(PLACED)


def test_the_bar_is_one_line_and_two_on_a_phone_with_everything_asked_for_on_it(page):
    compared(page)
    wide = width(page, 820)
    assert wide["seen"] and wide["inside"] and wide["lines"] == 1 and wide["tall"] < 50, wide
    assert wide["word"]
    for narrow in (400, 360):
        found = width(page, narrow)
        assert found["seen"] and found["inside"] and found["lines"] == 2 and found["tall"] < 92, found
        # New thread is a + there, and still says what it is.
        assert not found["word"] and found["label"] == "New thread"
        assert found["list"] >= 140


def test_more_holds_the_rest_and_a_press_outside_or_escape_puts_it_away(page):
    opened(page, many=2)
    shown = "!$('.more-menu').hidden"
    assert page.evaluate(shown) is False
    page.locator(".more").click()
    assert page.evaluate(shown) and page.evaluate("$('.more').getAttribute('aria-expanded')") == "true"
    assert page.evaluate("[...$('.more-menu').querySelectorAll('button')].filter((n) => !n.hidden)"
                         ".map((n) => n.textContent)") == ["Gallery", "Macros…", "Learn", "● Loaded"]
    # A switch in it leaves it open; a press on the conversation does not.
    page.evaluate("$('.more-set .switch-input').click()")
    settle(page, 150)
    assert page.evaluate(shown)
    box = middle(page)
    page.mouse.click(box["x"] - 200, box["y"] + 100)
    assert page.evaluate(shown) is False
    page.locator(".more").click()
    page.keyboard.press("Escape")
    assert page.evaluate(shown) is False and page.evaluate("root().activeElement === $('.more')")
    # What opens something puts it away.
    page.locator(".more").click()
    page.locator(".more-menu .macros").click()
    assert page.evaluate(shown) is False
    assert page.evaluate("!!document.querySelector('.mc-sheet')")


def test_more_fits_under_the_bar_and_keeps_it(page):
    opened(page)
    page.evaluate("document.getElementById('mc-plus-room').style.height = '360px'")
    wheel_up(page)
    page.locator(".more").click()
    fits = page.evaluate("""() => { const menu = $('.more-menu'); const stage = $('.stage').getBoundingClientRect();
        return {inside: menu.getBoundingClientRect().bottom <= stage.bottom, scrolls: menu.scrollHeight > menu.clientHeight}; }""")
    assert fits == {"inside": True, "scrolls": True}
    # Open, it keeps the bar at the end with nothing in it focused, as a finger leaves it;
    # put away, the bar goes with it.
    page.evaluate("() => { $('.more').blur(); const t = $('.transcript'); t.scrollTop = t.scrollHeight; }")
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "1"
    page.evaluate("document.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}))")
    settle(page, 300)
    assert page.evaluate(BAR)["open"] == "0" and page.evaluate("$('.more-menu').hidden")


def test_more_says_what_it_holds_that_changes_a_message(page):
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, jobs: {}, bbox: true, pin: 'krea.cat'})")
    settle(page, 150)
    assert page.evaluate("[$('.more').classList.contains('set'), $('.more').title.split('Now: ')[1]]") == [
        True, "BBox is on, pinned to @krea.cat"]
    page.evaluate("setPlus({on: true, jobs: {}})")
    settle(page, 150)
    assert page.evaluate("[$('.more').classList.contains('set'), $('.more').title.includes('Now')]") == [False, False]


def test_ask_first_is_in_settings_and_is_the_conversations_own(page):
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, jobs: {}, ask_first: false})")
    settle(page, 150)
    page.evaluate("$('.head .plus-settings').click()")
    settle(page, 150)
    state = "document.querySelector('.mc-plus-ask-switch').getAttribute('aria-checked')"
    assert page.evaluate(state) == "false"
    page.evaluate("document.querySelector('.mc-plus-ask-switch').click()")
    settle(page, 150)
    saved = page.evaluate("requests('POST', '/plus/thread').map((c) => c[3])")
    assert saved == [{"character": "Ada", "thread": "t1", "ask_first": True}]
    assert page.evaluate(state) == "true"
    # Refused: drawn back as it was, and said.
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) =>
        p === '/plus/thread' ? new Error('No.') : serve(m, p, b); }""")
    page.evaluate("document.querySelector('.mc-plus-ask-switch').click()")
    settle(page, 200)
    assert page.evaluate(state) == "true"
    assert page.evaluate("document.querySelector('.mc-sheet-message').textContent") == "That could not be changed."


def test_the_conversation_fades_by_half_what_the_studio_does(page):
    opened(page)
    assert page.evaluate("getComputedStyle($('.transcript')).paddingBottom") == "9px"
    mask = page.evaluate("getComputedStyle($('.transcript')).webkitMaskImage")
    assert "9px" in mask and "18px" not in mask


def test_the_strips_message_numbers_stand_in_the_strip(page):
    """2026-12-26: "there is an artifact that appears above the conversation": the numbers
    had the class of a reply gallery's scrubber mark, a white block placed absolutely."""
    opened(page)
    page.evaluate("""() => { const room = forgeAssistant.plus.current(); $('.strip').hidden = false;
        room.drawStrip([{text: 'Fish', items: [{kind: 'image', number: 1, url: '/a', thread: 't1', index: 1}]},
                        {text: 'More', items: [{kind: 'image', number: 2, url: '/b', thread: 't1', index: 3}]}]); }""")
    settle(page, 100)
    found = page.evaluate("""() => { const strip = $('.strip').getBoundingClientRect();
        return [...$('.strip').querySelectorAll('.strip-turn')].map((one) => { const box = one.getBoundingClientRect();
            const style = getComputedStyle(one); return [one.textContent, style.position,
                style.backgroundColor, box.top >= strip.top && box.bottom <= strip.bottom]; }); }""")
    assert found == [["1", "static", "rgba(0, 0, 0, 0)", True], ["2", "static", "rgba(0, 0, 0, 0)", True]]
    assert page.evaluate("$('.strip').querySelectorAll('.strip-mark').length") == 0
