"""A WanGP LoRA's strengths edited by phase and by step in a macro's form, and a macro saved
over another, in Chromium (docs/28 §109).

The user, 2026-12-24: "I want to be able to edit the schedule the same way I do in our lora
plugin in wan2gp, directly editing strength, phase, schedule for LTX and minimax lora."
"""

from __future__ import annotations

from pathlib import Path

import pytest

import test_plus_page
from test_plus_page import MACROS, SNAPSHOT, browser, settle  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
RUN = {"phases": 2, "capacity": 2, "steps": [8, 3], "match": [6, 7, 8]}


@pytest.fixture()
def page(browser):
    made = browser.new_page(viewport={"width": 1000, "height": 900})
    made.route("http://plus.test/**", lambda route: route.fulfill(body=test_plus_page.PAGE,
                                                                  content_type="text/html"))
    made.goto("http://plus.test/")
    made.add_style_tag(path=str(ROOT / "style.css"))
    for script in [ROOT / "javascript" / "forge_assistant_strengths.js"] + test_plus_page.SCRIPTS:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=test_plus_page.FAKES)
    yield made
    made.close()


SHEET = ".mc-sheet-layer:last-of-type "


def edit(page, *tokens, run=RUN):
    """The editor of the WanGP macro, with a LoRA a token."""
    page.evaluate("([loras, run]) => Object.assign(window.MACROS[1], {loras, lora_run: run})",
                  [[{"name": f"l{at}", "weight": 1, "multiplier": token} for at, token in enumerate(tokens)], run])
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)


def box(page, at=0):
    return page.locator(".mc-plus-lora-schedule").nth(at).input_value()


def chips(page, at=0):
    return page.locator(".mc-plus-strengths").nth(at).locator(".mc-plus-phase").all_inner_texts()


def flat(texts):
    return [" ".join(text.split()) for text in texts]


def chip(page, name, at=0):
    page.locator(".mc-plus-strengths").nth(at).locator(".mc-plus-phase", has_text=name).click()


def saved(page):
    page.locator(".mc-sheet-save").last.click()
    settle(page, 200)
    return page.evaluate("requests('POST', '/plus/macros/').map((c) => c[3]).pop()")["loras"]


def test_each_phase_says_its_strength_and_looking_changes_nothing(page):
    edit(page, "0.8", "1,0.5;0.25")
    assert flat(chips(page)) == ["Phase 1 0.8", "Phase 2 0.8"]
    assert flat(chips(page, 1)) == ["Phase 1 ∿ Per step", "Phase 2 0.25"]
    chip(page, "Phase 1", 1)
    # A list of two over eight steps, as WanGP spreads it.
    assert page.locator(".mc-plus-bar-value").all_inner_texts() == ["1"] * 4 + ["0.5"] * 4
    chip(page, "Phase 2", 1)
    assert [box(page), box(page, 1)] == ["0.8", "1,0.5;0.25"]
    # And nothing was changed, so nothing is asked on the way out.
    page.locator(".mc-plus-cancel").last.click()
    settle(page, 100)
    assert page.locator(".mc-plus-lora").count() == 0


def test_one_strength_a_phase(page):
    edit(page, "0.8")
    chip(page, "Phase 2")
    page.locator(".mc-plus-weight-number").fill("-1.5")
    assert box(page) == "0.8;-1.5" and flat(chips(page)) == ["Phase 1 0.8", "Phase 2 −1.5"]
    assert "past the slider" in page.locator(".mc-plus-weight-past").inner_text()
    page.locator(".mc-plus-nudge").nth(1).click()
    assert box(page) == "0.8;-1.49"
    # Out of range, it is not taken, and the box says what is.
    page.locator(".mc-plus-weight-number").fill("11")
    page.locator(".mc-plus-weight-number").blur()
    assert box(page) == "0.8;-1.49" and page.locator(".mc-plus-weight-number").input_value() == "-1.49"
    page.locator(".mc-plus-weight-number").fill("10")
    page.locator(".mc-plus-nudge").nth(1).click()
    assert box(page) == "0.8;10"
    # What is being typed is left as it is typed: "0.0" is on its way to 0.05.
    page.locator(".mc-plus-weight-number").fill("")
    page.locator(".mc-plus-weight-number").press_sequentially("0.05")
    assert box(page) == "0.8;0.05"
    page.locator(".mc-plus-weight-range").fill("0.35")
    assert box(page) == "0.8;0.35"
    chip(page, "Phase 1")
    page.locator(".mc-plus-weight-range").fill("0.35")
    assert box(page) == "0.35", "the same in both phases is one strength"
    assert saved(page) == [{"name": "l0", "weight": 0.35, "multiplier": "0.35"}]


def test_a_strength_a_step(page):
    edit(page, "0.8")
    chip(page, "Phase 1")
    page.get_by_role("radio", name="Per step").click()
    assert box(page) == ",".join(["0.8"] * 8) + ";0.8"
    page.locator(".mc-plus-bar").nth(5).click()
    assert page.locator(".mc-plus-step-said").inner_text() == "Step 6 of 8"
    page.locator(".mc-plus-weight-number").fill("0.2")
    assert box(page) == "0.8,0.8,0.8,0.8,0.8,0.2,0.8,0.8;0.8"
    page.locator(".mc-plus-bar").nth(5).press("ArrowRight")
    page.locator(".mc-plus-bar").nth(6).press("Shift+ArrowDown")
    assert box(page) == "0.8,0.8,0.8,0.8,0.8,0.2,0.7,0.8;0.8"
    # One strength puts the steps aside, and Per step brings them back.
    page.get_by_role("radio", name="One strength").click()
    assert box(page) == "0.8"
    page.get_by_role("radio", name="Per step").click()
    assert box(page) == "0.8,0.8,0.8,0.8,0.8,0.2,0.7,0.8;0.8"
    assert saved(page)[0]["multiplier"] == "0.8,0.8,0.8,0.8,0.8,0.2,0.7,0.8;0.8"


def drag(page, at, by):
    held = page.locator(".mc-plus-bar").nth(at).locator(".mc-plus-bar-up")
    held.evaluate("(node) => node.scrollIntoView({block: 'center'})")
    bar = held.bounding_box()
    x, y = bar["x"] + bar["width"] / 2, bar["y"] + bar["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y - 5)
    page.mouse.move(x, y - 5 - by * bar["height"], steps=4)
    page.mouse.up()


def test_a_bar_dragged_moves_the_others_by_how_much_they_follow(page):
    edit(page, "0.5,0.5,0.5;1")
    chip(page, "Phase 1")
    drag(page, 3, 0.4)
    assert box(page) == "0.5,0.5,0.5;1", "in Tap a drag sets nothing"
    page.get_by_role("radio", name="Drag").click()
    drag(page, 3, 0.4)
    values = [float(value) for value in box(page).split(";")[0].split(",")]
    assert values[3] == pytest.approx(0.9, abs=0.02)
    assert values[2] == values[4] == pytest.approx(0.7, abs=0.02)
    assert values[0] == pytest.approx(0.55, abs=0.02)
    page.locator(".mc-plus-follow input").fill("0")
    before = box(page).split(";")[0].split(",")
    drag(page, 0, 0.2)
    after = box(page).split(";")[0].split(",")
    assert after[1:] == before[1:] and float(after[0]) > float(before[0])


def test_phase_two_goes_on_from_the_end_of_phase_one(page):
    edit(page, "1,1,1,1,0.8,0.6,0.4,0.2;0")
    chip(page, "Phase 2")
    page.locator(".mc-plus-carry").click()
    assert box(page) == "1,1,1,1,0.8,0.6,0.4,0.2;0.6,0.4,0.2"


def test_and_from_its_last_strength_where_the_steps_do_not_match(page):
    edit(page, "1,0.5;0", run={"phases": 2, "capacity": 2, "steps": [2, 3], "match": []})
    chip(page, "Phase 2")
    page.locator(".mc-plus-carry").click()
    assert box(page) == "1,0.5;0.5,0.5,0.5"


def test_a_list_for_both_phases_keeps_the_other_as_it_plays(page):
    edit(page, "1,0.5")
    chip(page, "Phase 2")
    assert page.locator(".mc-plus-bar-value").all_inner_texts() == ["1", "1", "0.5"]
    page.get_by_role("radio", name="One strength").click()
    assert box(page) == "1,0.5;1"


def test_a_phase_this_run_leaves_out_is_kept(page):
    edit(page, "1;0.3", run={"phases": 1, "capacity": 2, "steps": [20], "match": []})
    assert flat(chips(page)) == ["Strength 1"]
    chip(page, "Strength")
    page.locator(".mc-plus-weight-range").fill("0.5")
    assert box(page) == "0.5;0.3"


def test_what_only_the_box_can_edit_is_said(page):
    edit(page, "0.5:0.9", "1;0.5", run={"phases": 1, "capacity": 1, "steps": [8], "match": []})
    assert "branches" in page.locator(".mc-plus-odd").nth(0).inner_text()
    assert "2 phases and this macro runs 1" in page.locator(".mc-plus-odd").nth(1).inner_text()
    # The box typed in is drawn at once.
    page.locator(".mc-plus-lora-schedule").nth(0).fill("0.4")
    assert flat(chips(page)) == ["Strength 0.4"]


def test_one_is_open_at_a_time_and_copy_gives_another_the_same(page):
    edit(page, "1,0;0.5", "1")
    chip(page, "Phase 1")
    page.locator(".mc-plus-copy").click()
    chip(page, "Phase 2", 1)
    assert page.locator(".mc-plus-strength").count() == 1
    page.locator(".mc-plus-paste").click()
    assert box(page, 1) == "1,0;0.5"


def test_a_lora_added_has_its_own_and_one_removed_takes_it(page):
    edit(page, "1")
    page.locator(".mc-plus-lora-add").click()
    assert page.locator(".mc-plus-strengths").count() == 2
    page.locator(".mc-plus-lora-drop").last.click()
    assert page.locator(".mc-plus-strengths").count() == 1


def test_a_forge_macro_keeps_its_one_weight(page):
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    assert page.locator(".mc-plus-lora-weight").count() == 1
    assert page.locator(".mc-plus-strengths").count() == 0


def test_nothing_is_wider_than_the_sheet_on_a_phone(page):
    page.set_viewport_size({"width": 360, "height": 740})
    edit(page, "0.8")
    chip(page, "Phase 1")
    page.get_by_role("radio", name="Per step").click()
    page.get_by_role("radio", name="Drag").click()
    assert page.evaluate("""() => { const body = [...document.querySelectorAll('.mc-sheet-body')].pop();
        return body.scrollWidth - body.clientWidth; }""") <= 0


CONTRAST = """() => {
    const ctx = document.createElement('canvas').getContext('2d', {willReadFrequently: true});
    const rgba = (colour) => { ctx.clearRect(0, 0, 1, 1); ctx.fillStyle = colour; ctx.fillRect(0, 0, 1, 1);
        return [...ctx.getImageData(0, 0, 1, 1).data]; };
    const light = (c) => c.slice(0, 3).map((v) => v / 255)
        .map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
        .reduce((sum, v, at) => sum + v * [0.2126, 0.7152, 0.0722][at], 0);
    const ground = (node) => { for (; node; node = node.parentElement) {
        const found = rgba(getComputedStyle(node).backgroundColor);
        if (found[3] > 250) return found; } return [255, 255, 255, 255]; };
    const ratio = (one, other) => { const [a, b] = [light(one), light(other)].sort((x, y) => y - x);
        return (a + 0.05) / (b + 0.05); };
    const found = [];
    document.querySelectorAll('.mc-plus-strengths *').forEach((node) => {
        if (!node.checkVisibility()) return;
        const words = node.tagName === 'INPUT' && node.type === 'number' ? node.value
            : [...node.childNodes].filter((one) => one.nodeType === 3).map((one) => one.data).join('').trim();
        const style = getComputedStyle(node);
        if (words) found.push([words, ratio(rgba(style.color), ground(node))]);
        if (node.tagName === 'I') found.push(['a bar', ratio(rgba(style.backgroundColor), ground(node.parentElement))]);
        if (node.getAttribute('aria-checked') === 'true') found.push(['the choice on: ' + words,
            ratio(rgba(style.borderTopColor), ground(node.parentElement))]);
    });
    return found; }"""


@pytest.mark.parametrize("accent", ["", "geekblue"])
@pytest.mark.parametrize("night", [True, False])
def test_every_word_and_bar_can_be_read_by_day_and_by_night(page, night, accent):
    """In the Model Chain theme's own colours (2026-12-24: "You contrast in the screenshots is
    bad"): 4.5 to 1 for words, 3 to 1 for a bar and for the edge of the choice that is on."""
    import mc_theme

    every = mc_theme.palette(accent)
    colours = {name.removesuffix("_dark"): value for name, value in every.items()
               if name.endswith("_dark") == night and name != "color_accent"}
    colours["color_accent"] = mc_theme.accents(accent)[1 if night else 0]
    page.add_style_tag(content="body { %s }" % " ".join(
        f"--{name.replace('_', '-')}: {value};" for name, value in colours.items()))
    edit(page, "0.8,0.8,0.9,1,1,2,0.25,-0.5;0.5", "0.75")
    chip(page, "Phase 1")
    page.locator(".mc-plus-copy").click()
    found = page.evaluate(CONTRAST)
    assert len(found) > 30
    faint = [(what, round(ratio, 2)) for what, ratio in found
             if ratio < (3 if what.startswith(("a bar", "the choice on")) else 4.5)]
    assert faint == []


# -- a macro saved over the one that has its name ------------------------------------------ #

TAKEN = """(path) => { const serve = window.serve;
    window.serve = (method, at, body) => {
        if (method === 'POST' && at.indexOf(path) === 0 && !body.replace) {
            return Object.assign(new Error('There is already a macro called @' + body.name + '.'), {code: 'taken'});
        }
        return serve(method, at, body);
    }; }"""


def asked(page):
    return page.evaluate("""() => { const bar = [...document.querySelectorAll('.mc-sheet-confirm')].pop();
        return bar.hidden ? null : {text: bar.querySelector('.mc-sheet-confirm-text').textContent,
            buttons: [...bar.querySelectorAll('button')].map((one) => one.textContent)}; }""")


def snapshot(page):
    page.evaluate("(answer) => { answers.snapshot = answer; }", SNAPSHOT)
    page.evaluate(TAKEN, "/plus/macros")
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)


def test_a_snapshot_under_a_taken_name_asks_and_replaces(page):
    snapshot(page)
    page.locator(".mc-plus-name input").last.fill("krea.cat")
    page.locator(".mc-sheet-save").last.click()
    settle(page, 150)
    found = asked(page)
    assert found["text"].startswith("There is already a macro called @krea.cat. Replace it?")
    assert found["buttons"] == ["Keep editing", "Replace"]
    page.get_by_role("button", name="Replace").click()
    settle(page, 200)
    sent = page.evaluate("requests('POST', '/plus/macros').map((c) => c[3])")
    assert [one.get("replace") for one in sent] == [None, True]
    # Its how-to-prompt was not touched, so the one it replaces keeps its own.
    assert "guide" in sent[0] and "guide" not in sent[1]
    assert page.locator(".mc-sheet-plus").count() == 0


def test_a_guide_changed_in_the_form_goes_with_it(page):
    snapshot(page)
    page.locator(".mc-plus-guide").last.fill("My words.")
    page.locator(".mc-sheet-save").last.click()
    settle(page, 150)
    page.get_by_role("button", name="Replace").click()
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/macros').pop()[3].guide") == "My words."


def test_keep_editing_saves_nothing(page):
    snapshot(page)
    page.locator(".mc-sheet-save").last.click()
    settle(page, 150)
    page.get_by_role("button", name="Keep editing").click()
    settle(page, 100)
    assert asked(page) is None and page.locator(".mc-plus-form").count() == 1
    assert page.evaluate("requests('POST', '/plus/macros').length") == 1


def test_an_edit_renamed_onto_another_asks_and_replaces(page):
    page.evaluate(TAKEN, "/plus/macros/")
    edit(page, "1")
    page.locator(".mc-plus-name input").last.fill("krea.cat")
    page.locator(".mc-sheet-save").last.click()
    settle(page, 150)
    assert "The other @krea.cat is deleted" in asked(page)["text"]
    page.get_by_role("button", name="Replace").click()
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/macros/').map((c) => !!c[3].replace)") == [False, True]
