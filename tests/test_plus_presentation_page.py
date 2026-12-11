"""Conversation+ in the Conversation tab's column, with the Settings page's
presentation and an Aa of its own, in Chromium (docs/28 §29).

The round's approved list (2026-12-11): "Conversation+ as wide as the normal
conversation"; "Presentation settings apply to Conversation+: column width, bubble
width, text size and density"; and "Aa text sliders in Conversation+: Messages and
Typing, 12 to 40 px".

The room of ``tests/test_plus_page.py``, with the Settings page's custom properties
on the page's root -- which cross the room's shadow root, where the stylesheet's
rules do not -- and ``javascript/mc_text_size.js``, which draws the sliders. The
Conversation tab's and the panel's half is ``tests/test_assistant_density.py``.
"""

from __future__ import annotations

from pathlib import Path

from test_plus_page import browser, page, settle  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
SIZES = (ROOT / "javascript" / "mc_text_size.js").read_text(encoding="utf-8")

# The room's host is 760 pixels wide (tests/test_plus_page.py's PAGE).
ROOM = 760


def opened(page, root=""):
    """The Settings page's variables on the root, the sliders' script, the room."""
    if root:
        page.add_style_tag(content=":root{" + root + "}")
    page.add_script_tag(content=SIZES)
    page.evaluate("openPlus()")
    settle(page, 150)


LOOK = """() => {
    const shell = $('.studio.plus'), box = shell.getBoundingClientRect();
    const host = document.getElementById('mc-plus-room').getBoundingClientRect();
    const bubble = $('.bubble'), transcript = $('.transcript'), input = $('.input');
    const style = (node) => getComputedStyle(node);
    return {left: box.left - host.left, width: box.width,
            bubbleMax: style(bubble).maxWidth, bubbleFont: style(bubble).fontSize,
            bubblePadding: style(bubble).padding, gap: style(transcript).rowGap,
            transcriptFont: parseFloat(style(transcript).fontSize),
            inputFont: style(input).fontSize,
            message: shell.style.getPropertyValue('--mc-plus-message-size'),
            typing: shell.style.getPropertyValue('--mc-plus-typing-size')};
}"""


def ems(value, em):
    return [round(float(part.rstrip("px")) / em, 3) for part in value.split()]


# -- the column, the bubbles, the text and the density ------------------------------- #


def test_the_room_is_as_wide_as_the_conversations_column_and_centred(page):
    opened(page, "--mc-llm-column: 600px;")
    found = page.evaluate(LOOK)

    assert found["width"] == 600
    assert found["left"] == (ROOM - 600) / 2


def test_with_no_setting_the_room_keeps_the_tabs_own_820_pixels(page):
    page.set_viewport_size({"width": 1400, "height": 760})
    page.evaluate("document.getElementById('mc-plus-room').style.width = '1200px'")
    opened(page)
    found = page.evaluate(LOOK)

    assert found["width"] == 820
    assert found["left"] == (1200 - 820) / 2


def test_full_lets_the_room_take_all_it_has(page):
    opened(page, "--mc-llm-column: none;")

    assert page.evaluate(LOOK)["width"] == ROOM


def test_a_message_takes_the_settings_bubble_width_and_text_size(page):
    opened(page, "--forge-assistant-bubble: 60%; --forge-assistant-text: 21px;")
    found = page.evaluate(LOOK)

    assert found["bubbleMax"] == "60%"
    assert found["bubbleFont"] == "21px"
    assert found["inputFont"] == "21px", "what you type, at the Settings page's size"


def test_without_a_size_a_box_is_never_under_16_pixels(page):
    opened(page)
    found = page.evaluate(LOOK)

    assert found["bubbleMax"] == "75%"
    assert found["inputFont"] == "16px", "a phone zooms the page for a smaller box"


def test_compact_density_tightens_the_room_as_it_does_the_tab_and_the_panel(page):
    opened(page, "--forge-assistant-message-gap: 0.25em; --forge-assistant-bubble-padding: 0.3em 0.7em;")
    found = page.evaluate(LOOK)
    em = float(found["bubbleFont"].rstrip("px"))

    assert ems(found["gap"], found["transcriptFont"]) == [0.25]
    assert ems(found["bubblePadding"], em) == [0.3, 0.7]


def test_comfortable_keeps_the_rooms_own_spacing(page):
    opened(page)
    found = page.evaluate(LOOK)
    em = float(found["bubbleFont"].rstrip("px"))

    assert found["gap"] == "8px"
    assert ems(found["bubblePadding"], em) == [0.5, 0.85]


# -- Aa: the room's own two sizes ---------------------------------------------------- #


AA = """() => { const aa = $('.text-size'), box = $('.text-sizes');
    return {label: aa ? aa.textContent : null, before: aa && aa.previousElementSibling
                ? aa.previousElementSibling.className : null,
            expanded: aa ? aa.getAttribute('aria-expanded') : null, open: !!box,
            rows: box ? [...box.querySelectorAll('.mc-text-size-row')].map((row) => row.dataset.kind) : [],
            beforeComposer: !!box && box.nextElementSibling === $('.input').parentNode}; }"""

SLIDE = """([kind, size]) => { const range = $('.mc-text-size-row[data-kind="' + kind + '"] input');
    range.value = String(size); range.dispatchEvent(new Event('input', {bubbles: true})); }"""


def test_aa_sits_after_the_paperclip_and_shows_the_two_sliders_above_the_composer(page):
    opened(page)
    assert page.evaluate(AA) == {"label": "Aa", "before": "clip", "expanded": "false", "open": False,
                                 "rows": [], "beforeComposer": False}

    page.evaluate("$('.text-size').click()")
    settle(page)

    assert page.evaluate(AA) == {"label": "Aa", "before": "clip", "expanded": "true", "open": True,
                                 "rows": ["messages", "typing"], "beforeComposer": True}


def test_the_sliders_size_the_messages_and_the_box_and_this_browser_keeps_them(page):
    opened(page)
    page.evaluate("$('.text-size').click()")
    page.evaluate(SLIDE, ["messages", 24])
    page.evaluate(SLIDE, ["typing", 30])
    found = page.evaluate(LOOK)

    assert found["bubbleFont"] == "24px" and found["message"] == "24px"
    assert found["inputFont"] == "30px" and found["typing"] == "30px"
    assert page.evaluate("""() => [localStorage.getItem('mc-text-size:plus:messages'),
                                    localStorage.getItem('mc-text-size:plus:typing')]""") == ["24", "30"]


def test_with_nothing_kept_the_sliders_start_at_the_size_on_screen(page):
    opened(page, "--forge-assistant-text: 21px;")
    page.evaluate("$('.text-size').click()")
    found = page.evaluate("""() => [...$$('.mc-text-size-row')].map((row) => [row.dataset.kind,
        row.querySelector('input').value, row.querySelector('.mc-text-size-value').textContent])""")

    assert found == [["messages", "21", "Default"], ["typing", "21", "Default"]]


def test_the_box_is_fitted_again_to_its_words_at_a_new_typing_size(page):
    opened(page)
    page.evaluate("""() => { const box = $('.input'); box.value = 'One\\nTwo';
        box.dispatchEvent(new Event('input', {bubbles: true})); }""")
    settle(page)
    before = page.evaluate("$('.input').getBoundingClientRect().height")
    page.evaluate("$('.text-size').click()")
    page.evaluate(SLIDE, ["typing", 34])
    after = page.evaluate("$('.input').getBoundingClientRect().height")

    assert after > before * 1.6, (before, after)


def test_a_size_chosen_wins_over_the_settings_page(page):
    opened(page, "--forge-assistant-text: 21px;")
    page.evaluate("$('.text-size').click()")
    page.evaluate(SLIDE, ["messages", 28])

    assert page.evaluate(LOOK)["bubbleFont"] == "28px"


def test_the_sizes_kept_are_on_the_room_when_it_is_built_and_only_the_rooms(page):
    page.evaluate("""() => { localStorage.setItem('mc-text-size:plus:messages', '26');
        localStorage.setItem('mc-text-size:panel:typing', '33'); }""")
    opened(page)
    found = page.evaluate(LOOK)

    assert found["bubbleFont"] == "26px"
    assert found["typing"] == "" and found["inputFont"] == "16px", "another view's size is not the room's"


def test_reset_gives_both_back_to_the_page(page):
    opened(page, "--forge-assistant-text: 21px;")
    page.evaluate("$('.text-size').click()")
    page.evaluate(SLIDE, ["messages", 24])
    page.evaluate("$('.mc-text-size-reset').click()")
    found = page.evaluate(LOOK)

    assert found["message"] == "" and found["bubbleFont"] == "21px"
    assert page.evaluate("localStorage.getItem('mc-text-size:plus:messages')") is None


def test_aa_again_puts_the_sliders_away(page):
    opened(page)
    page.evaluate("$('.text-size').click()")
    page.evaluate("$('.text-size').click()")

    found = page.evaluate(AA)
    assert found["open"] is False and found["expanded"] == "false"


def test_escape_puts_them_away_and_the_keyboard_back_on_aa(page):
    opened(page)
    page.evaluate("$('.text-size').click()")
    settle(page)
    assert page.evaluate("root().activeElement && root().activeElement.className") == "mc-text-size-range"

    page.keyboard.press("Escape")
    settle(page)

    assert page.evaluate(AA)["open"] is False
    assert page.evaluate("root().activeElement && root().activeElement.className") == "text-size"


def test_a_press_anywhere_else_puts_them_away(page):
    opened(page)
    page.evaluate("$('.text-size').click()")
    settle(page)
    # A press on the sliders themselves keeps them.
    box = page.evaluate("(() => { const r = $('.mc-text-size-name').getBoundingClientRect(); "
                        "return [r.left + 4, r.top + 4]; })()")
    page.mouse.click(*box)
    settle(page)
    assert page.evaluate(AA)["open"] is True

    page.mouse.click(20, 20)
    settle(page)

    assert page.evaluate(AA)["open"] is False
