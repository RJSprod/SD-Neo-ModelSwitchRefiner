"""An accordion's title row on Txt2Img and Img2Img under the Model Chain theme, in Chromium.

"you would think the entire area in the boarder of a accordion title activates that one,
but it doesnt! ... two toggles on each button row for the accordion title 1. Open / close
accordion 2. On the left, toggle on off if applicable" (2026-12-29).

The page is ``test_settings_manager_js``'s, Gradio 4.40's own rules at their weight, with
the theme on and Forge's accordion rules and InputAccordion script's behaviour stood in
for: until its checkbox is pressed, opening a section switches it on and closing it
switches it off, and its checkbox opens and closes it. The same rows were checked on a real
Gradio 4.40 page with Forge Neo's own script, in Chromium and in a Gecko build.
"""

from __future__ import annotations

import pytest

import test_settings_manager_js as column
from test_settings_manager_js import browser  # noqa: F401 -- the fixture

FORGE_CSS = """
div.block.gradio-accordion { border: 1px solid var(--block-border-color) !important;
    border-radius: 8px !important; margin: 2px 0; padding: 8px 8px; }
input[type="checkbox"].input-accordion-checkbox { vertical-align: sub; margin-right: 0.5em; }
div.accordions>div.gradio-accordion .label-wrap span { white-space: nowrap; margin-right: 0.25em; }
"""

# What Forge Neo's inputAccordion.js does to each InputAccordion.
FORGE_JS = """
window.writes = {};
document.querySelectorAll('.input-accordion').forEach((accordion) => {
    const label = accordion.querySelector('.label-wrap');
    const box = label.querySelector('input');
    const isOpen = () => label.classList.contains('open');
    let linked = true;
    accordion.visibleCheckbox = box;
    box.checked = isOpen();
    window.writes[accordion.id] = [];
    accordion.onVisibleCheckboxChange = () => {
        if (linked && isOpen() !== box.checked) label.click();
        window.writes[accordion.id].push(box.checked);
    };
    new MutationObserver(() => {
        if (linked) { box.checked = isOpen(); accordion.onVisibleCheckboxChange(); }
    }).observe(label, {attributes: true, attributeFilter: ['class']});
    box.addEventListener('click', (event) => { linked = false; event.stopPropagation(); });
    box.addEventListener('input', accordion.onVisibleCheckboxChange);
});
window.pasted = (id, checked) => {
    const accordion = document.getElementById(id);
    accordion.visibleCheckbox.checked = checked;
    accordion.onVisibleCheckboxChange();
};
"""

HIRES = "txt2img_hr"
STITCH = "input-accordion-3"


def open_page(browser, *, theme=True, manager=True, touch=False, width=420):  # noqa: F811
    html = column.page_html(option=manager)
    html = html.replace("</style>\n", FORGE_CSS + "</style>\n", 1)
    html = html.replace("var opts = {", "var opts = {model_chain_theme: %s, " % ("true" if theme else "false"), 1)
    html = html.replace("<script>hooks.loaded",
                        f'<script src="/javascript/model_chain_theme.js"></script><script>{FORGE_JS}</script>'
                        "<script>hooks.loaded", 1)
    context = browser.new_context(viewport={"width": width, "height": 900}, has_touch=touch)
    page = context.new_page()
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    page.route(column.ORIGIN + "/**", column.Served(html))
    page.goto(column.ORIGIN + "/")
    page.wait_for_function("!!window.mcTheme")
    return page


def state(page, id_):
    return tuple(page.evaluate("""(id) => { const a = document.getElementById(id);
        return [a.querySelector('.label-wrap').classList.contains('open'), a.visibleCheckbox.checked]; }""", id_))


def press(page, id_, x, y, *, touch=False):
    """A press ``x`` and ``y`` pixels inside the accordion's border; a negative one is
    counted from the right or the bottom."""
    box = page.evaluate("""(id) => { const a = document.getElementById(id);
        a.scrollIntoView({block: 'center'});
        const r = a.getBoundingClientRect();
        const h = a.querySelector('.label-wrap').classList.contains('open')
            ? a.querySelector('.label-wrap').getBoundingClientRect().bottom - r.top : r.height;
        return [r.left + 1, r.top + 1, r.width - 2, h - 2]; }""", id_)
    at = (box[0] + (x if x >= 0 else box[2] + x), box[1] + (y if y >= 0 else box[3] + y))
    (page.touchscreen.tap if touch else page.mouse.click)(*at)
    page.evaluate("() => new Promise((done) => setTimeout(done, 0))")


# The border's corners are round, so its last pixels there are outside it; and Chromium gives a
# finger near a small control to that control, so the title's own left end is asked 16 px in.
CORNERS = [(90, 2), (90, -2), (-4, 4), (-4, -4), (-2, 24), (80, 24)]
SWITCH = [(4, 4), (4, -4), (60, 2), (60, -2), (32, 24)]


@pytest.mark.parametrize("touch", [False, True])
@pytest.mark.parametrize("id_", [HIRES, STITCH])
def test_everywhere_in_the_border_opens_and_closes_the_section_and_never_switches_it(browser, id_, touch):  # noqa: F811
    page = open_page(browser, touch=touch)
    is_open = False
    for x, y in CORNERS:
        press(page, id_, x, y, touch=touch)
        is_open = not is_open
        assert state(page, id_) == (is_open, False), (x, y)
    assert page.evaluate("(id) => window.writes[id]", id_) == []
    assert not page.errors


@pytest.mark.parametrize("touch", [False, True])
def test_the_rows_whole_left_end_switches_the_section_and_never_opens_it(browser, touch):  # noqa: F811
    page = open_page(browser, touch=touch)
    on = False
    for x, y in SWITCH:
        press(page, HIRES, x, y, touch=touch)
        on = not on
        assert state(page, HIRES) == (False, on), (x, y)
    assert page.evaluate("(id) => window.writes[id]", HIRES) == [True, False, True, False, True]
    # Open, the switch still only switches.
    press(page, HIRES, 90, 24, touch=touch)
    press(page, HIRES, 30, 24, touch=touch)
    assert state(page, HIRES) == (True, False)


def test_a_section_without_a_switch_opens_from_its_left_end_too(browser):  # noqa: F811
    page = open_page(browser)
    is_open = "document.querySelector('#controlnet > .label-wrap').classList.contains('open')"
    for x, y in [(4, 4), (30, -2), (-4, -4)]:
        before = page.evaluate(is_open)
        press(page, "controlnet", x, y)
        assert page.evaluate(is_open) is not before, (x, y)
    seed = "#mc-sm-list-txt2img [data-mc-sm-key=seed] > .mc-sm-acc"
    gaps = page.evaluate("""(s) => { const a = document.querySelector(s).getBoundingClientRect();
        const b = document.querySelector(s + ' > .label-wrap').getBoundingClientRect();
        return [b.left - a.left, b.top - a.top, a.right - b.right]; }""", seed)
    assert gaps == [1, 1, 1]


def test_every_row_is_48_px_and_within_its_border(browser):  # noqa: F811
    page = open_page(browser, width=360)
    rows = page.evaluate("""() => Array.from(document.querySelectorAll(
            '#txt2img_settings .gradio-accordion, #img2img_settings .gradio-accordion'))
        .filter((a) => a.getClientRects().length).map((a) => {
            const wrap = a.querySelector(':scope > .label-wrap');
            const r = a.getBoundingClientRect(), w = wrap.getBoundingClientRect();
            return {name: wrap.textContent, height: w.height, left: w.left - r.left, right: r.right - w.right,
                    open: wrap.classList.contains('open'), row: r.height}; })""")
    assert len(rows) > 10
    for row in rows:
        assert row["height"] == 48 and (row["left"], row["right"]) == (1, 1), row
        assert row["open"] or row["row"] == 50, row


def test_the_opened_section_starts_under_its_title(browser):  # noqa: F811
    page = open_page(browser)
    press(page, HIRES, 90, 24)
    assert page.evaluate("""(id) => { const a = document.getElementById(id);
        const w = a.querySelector('.label-wrap');
        return w.nextElementSibling.getBoundingClientRect().top >= w.getBoundingClientRect().bottom; }""", HIRES)


def test_a_pasted_picture_sets_the_switch_and_leaves_the_section_as_it_was(browser):  # noqa: F811
    page = open_page(browser)
    page.evaluate("(id) => pasted(id, true)", HIRES)
    assert state(page, HIRES) == (False, True)
    page.evaluate("(id) => pasted(id, false)", HIRES)
    assert state(page, HIRES) == (False, False)
    assert page.evaluate("(id) => window.writes[id]", HIRES) == [True, False]


def test_the_switch_is_drawn_on_and_off_and_named(browser):  # noqa: F811
    page = open_page(browser)
    look = """(id) => { const s = getComputedStyle(document.getElementById(id).visibleCheckbox);
        return [s.maskImage, s.backgroundColor, s.opacity]; }"""
    off = page.evaluate(look, HIRES)
    press(page, HIRES, 30, 24)
    on = page.evaluate(look, HIRES)
    assert off[0].startswith("url(") and on[0].startswith("url(") and off[0] != on[0]
    assert on[1] == "rgb(249, 115, 22)" != off[1] and on[2] == "1" and float(off[2]) < 1
    assert page.evaluate("(id) => document.getElementById(id).visibleCheckbox.getAttribute('aria-label')",
                         HIRES) == "Use Hires. fix"


def test_the_keyboard_works_the_two_apart(browser):  # noqa: F811
    page = open_page(browser)
    page.focus(f"#{HIRES}-visible-checkbox")
    page.keyboard.press("Space")
    assert state(page, HIRES) == (False, True)
    page.focus(f"#{HIRES} > .label-wrap")
    page.keyboard.press("Space")
    assert state(page, HIRES) == (True, True)


def test_applied_again_it_switches_nothing_and_changes_no_child(browser):  # noqa: F811
    page = open_page(browser)
    press(page, HIRES, 30, 24)
    page.evaluate("""() => { window.heard = 0; new MutationObserver((r) => { window.heard += r.length; })
        .observe(document.getElementById('txt2img_settings'), {childList: true, subtree: true});
        for (let i = 0; i < 3; i += 1) window.mcTheme.apply(); }""")
    page.wait_for_timeout(100)
    assert page.evaluate("window.heard") == 0 and state(page, HIRES) == (False, True)


def test_without_the_settings_manager_the_rows_are_the_same(browser):  # noqa: F811
    page = open_page(browser, manager=False)
    assert page.evaluate("!document.querySelector('.mc-sm-list')")
    press(page, HIRES, -4, -4)
    assert state(page, HIRES) == (True, False)
    press(page, HIRES, 4, 4)
    assert state(page, HIRES) == (True, True)


def test_the_theme_off_leaves_forges_accordions_alone(browser):  # noqa: F811
    page = open_page(browser, theme=False)
    page.click(f"#{HIRES} > .label-wrap .icon")
    page.wait_for_timeout(50)
    assert state(page, HIRES) == (True, True)
    assert page.evaluate("(id) => getComputedStyle(document.querySelector('#' + id + ' > .label-wrap')).marginLeft",
                         HIRES) == "0px"


def test_img2img_has_the_same_two(browser):  # noqa: F811
    page = open_page(browser)
    found = page.evaluate("""async () => {
        const a = document.querySelector('#img2img_settings .input-accordion');
        const label = a.querySelector('.label-wrap');
        const step = async (node) => { node.click(); await new Promise((done) => setTimeout(done, 0));
            return [label.classList.contains('open'), a.visibleCheckbox.checked]; };
        return [await step(label), await step(a.visibleCheckbox), await step(label),
                label.getBoundingClientRect().height]; }""")
    assert found == [[True, False], [True, True], [False, True], 48]
