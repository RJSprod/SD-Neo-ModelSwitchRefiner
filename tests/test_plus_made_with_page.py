"""The prompt a macro was made with, in its editor (docs/28 §64).

The user, 2026-12-13: "i would like the prompt that that macro was created with to be in
the macro." It is shown read-only after Prompt and a Forge macro's two literals, which go
round the prompt that runs and stay together -- shut to one line, open to the whole of it as
written -- drawn again when the snapshot is taken again, shown on a new snapshot's form, and
not there for a macro that holds none; the form never sends it back.

The room is drawn as ``test_plus_page`` draws it.
"""

from __future__ import annotations

import pathlib

from test_plus_page import MACROS, SNAPSHOT, browser, page, settle  # noqa: F401

STYLE = pathlib.Path(__file__).resolve().parents[1] / "style.css"

MADE = """() => { const sheet = [...document.querySelectorAll('.mc-sheet-plus')].pop();
    const row = [...sheet.querySelectorAll('.mc-plus-field')].find((field) =>
        field.querySelector('.mc-plus-field-label').textContent === 'Made with');
    if (!row) return null;
    const glance = row.querySelector('.mc-plus-made-with-glance');
    const text = row.querySelector('.mc-plus-made-with-text');
    const labels = [...sheet.querySelectorAll('.mc-plus-field-label')].map((label) => label.textContent);
    return {shown: !row.hidden && row.checkVisibility(),
            open: row.querySelector('.mc-plus-made-with').open,
            glance: glance.textContent, glanceShown: glance.checkVisibility(),
            text: text.textContent, textShown: text.checkVisibility(),
            hint: row.querySelector('.mc-plus-hint').textContent,
            after: labels[labels.indexOf('Made with') - 1],
            editable: !!row.querySelector('input, textarea, select, [contenteditable="true"]')}; }"""

LONG = ("a woman walks through rain at night, neon reflections in the puddles, slow dolly in, "
        "her red coat the one colour in the frame\nthen she turns")


def styled(page):
    """The page with this extension's own stylesheet, whose rules shut the fold to its line."""
    page.add_style_tag(path=str(STYLE))


def open_editor(page, made_with, at=0):
    """The editor of ``MACROS[at]``: 0 is a Forge macro (``krea.cat``), 1 a WanGP one."""
    styled(page)
    page.evaluate("([made, at]) => { Object.assign(window.MACROS[at], {made_with: made}); }",
                  [made_with, at])
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(at).click()
    settle(page, 150)


def test_the_editor_shows_it_after_the_prompt_and_its_literals_shut_to_a_line(page):
    # A Forge macro's two literals go round the prompt that runs, so they stay with Prompt
    # and Made with follows them.
    open_editor(page, LONG)
    found = page.evaluate(MADE)
    assert found["shown"] and not found["open"] and not found["editable"]
    assert found["after"] == "Negative Literal"
    assert found["glance"] == LONG.replace("\n", " ")[:80].rstrip() + "…"
    assert found["glanceShown"] and not found["textShown"]
    assert found["hint"] == ("The prompt its snapshot was taken with. The model sees it only when you "
                             "ask it to look at this macro or to edit it.")


def test_a_wangp_macro_with_no_literals_has_it_under_its_prompt(page):
    open_editor(page, "a hand opens slowly", at=1)
    found = page.evaluate(MADE)
    assert found["shown"] and found["glance"] == "a hand opens slowly"
    assert found["after"] == "Prompt"


def test_opened_it_shows_the_whole_of_it_as_written(page):
    open_editor(page, LONG)
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-made-with-head").click()
    found = page.evaluate(MADE)
    assert found["open"] and found["textShown"] and not found["glanceShown"]
    assert found["text"] == LONG


def test_a_short_one_is_whole_on_its_line(page):
    open_editor(page, "a red cat")
    assert page.evaluate(MADE)["glance"] == "a red cat"


def test_a_macro_made_with_no_prompt_shows_no_fold(page):
    open_editor(page, "")
    assert page.evaluate(MADE)["shown"] is False


def test_saving_the_form_sends_nothing_of_it(page):
    open_editor(page, LONG)
    page.locator(".mc-sheet-plus").last.locator(".mc-sheet-save").click()
    settle(page, 200)
    sent = page.evaluate("requests('POST', '/plus/macros/').map((c) => c[3])")
    assert sent and all("made_with" not in body for body in sent)


def test_a_retake_draws_the_new_one(page):
    retaken = dict(MACROS[0], made_with="a dog runs on a beach")
    page.evaluate("(answer) => { answers.snapshot = answer; }", {"ok": True, "macro": retaken})
    open_editor(page, "")
    assert page.evaluate(MADE)["shown"] is False
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-retake").click()
    settle(page, 250)
    found = page.evaluate(MADE)
    assert found["shown"] and found["glance"] == "a dog runs on a beach"


def test_a_new_snapshots_form_shows_what_it_was_taken_with(page):
    styled(page)
    page.evaluate("(answer) => { answers.snapshot = answer; }", dict(SNAPSHOT, made_with="a cat on a roof"))
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)
    found = page.evaluate(MADE)
    assert found["shown"] and found["glance"] == "a cat on a roof"
