"""A macro's How to prompt it, and your default for its model and kind, in its form
(docs/28 §69).

2026-12-15: a system default for each macro variant, a default of yours over it that new
macros inherit and that can be set back to the system's, and a macro's own guide seen by
no other; "After a macro is created, its content should only be explicitly updated".

The room is drawn as ``test_plus_page`` draws it, with this extension's stylesheet.
"""

from __future__ import annotations

import copy
import pathlib

from test_plus_page import SNAPSHOT, browser, page, settle  # noqa: F401

STYLE = pathlib.Path(__file__).resolve().parents[1] / "style.css"

FORM = """() => { const sheet = [...document.querySelectorAll('.mc-sheet-plus')].pop();
    const shown = (selector) => { const node = sheet.querySelector(selector);
        return !!node && node.checkVisibility(); };
    return {guide: sheet.querySelector('.mc-plus-guide').value,
            system: shown('.mc-plus-guide-reset'), yours: shown('.mc-plus-guide-yours'),
            save: shown('.mc-plus-guide-save'), clear: shown('.mc-plus-guide-clear'),
            clearText: sheet.querySelector('.mc-plus-guide-clear').textContent,
            note: sheet.querySelector('.mc-plus-guide-note').textContent}; }"""

DEFAULTS_SERVE = """() => {
    const before = window.serve;
    window.serve = (method, path, body) => {
        if (path === '/plus/guide-defaults') {
            const text = body.text ? String(body.text).trim() : null;
            return {ok: true, family: body.family, kind: body.kind, stitch: body.stitch,
                    yours: text, system: "Krea's guide."};
        }
        return before(method, path, body);
    }; }"""


def open_editor(page, your_guides=None):
    page.add_style_tag(path=str(STYLE))
    page.evaluate(DEFAULTS_SERVE)
    page.evaluate("(yours) => { window.MACROS[0].your_guides = yours; }", your_guides or {})
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)


def press(page, selector):
    page.locator(".mc-sheet-plus").last.locator(selector).click()
    settle(page, 100)


def defaults_asked(page):
    return page.evaluate("requests('POST', '/plus/guide-defaults').map((c) => c[3])")


def test_a_macro_keeps_its_own_guide_and_offers_the_system_one(page):
    open_editor(page)
    found = page.evaluate(FORM)
    assert found["guide"] == "Describe the cat."
    assert found["system"] and found["save"]
    # With no default of yours: neither Use my default nor Clear my default.
    assert not found["yours"] and not found["clear"]
    assert found["note"] == "New Krea 2 · New picture macros start with the system default."
    press(page, ".mc-plus-guide-reset")
    assert page.evaluate(FORM)["guide"] == "Krea's guide."
    # Only the box changes: nothing is sent until the macro is saved.
    assert defaults_asked(page) == []


def test_use_my_default_puts_yours_in_the_box(page):
    open_editor(page, {"image": "My Krea tips."})
    found = page.evaluate(FORM)
    assert found["yours"] and found["clear"]
    assert found["note"] == "Your default for Krea 2 · New picture is set. Macros made before keep theirs."
    assert found["guide"] == "Describe the cat."
    press(page, ".mc-plus-guide-yours")
    assert page.evaluate(FORM)["guide"] == "My Krea tips."


def test_save_as_my_default_sends_the_box_for_this_model_and_kind(page):
    open_editor(page)
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-guide").fill("Cats, always cats.")
    press(page, ".mc-plus-guide-save")
    assert defaults_asked(page) == [{"family": "krea2", "kind": "image", "stitch": False,
                                     "text": "Cats, always cats."}]
    found = page.evaluate(FORM)
    assert found["yours"] and found["clear"]
    assert "is set" in found["note"]
    # Saving your default leaves the macro's own box as it is, unsaved.
    assert found["guide"] == "Cats, always cats."
    assert page.evaluate("requests('POST', '/plus/macros/')") == []


def test_a_reference_to_images_default_is_its_own(page):
    # A Txt2Img edit through ImageStitch: its default is kept apart from Img2Img's edits.
    page.evaluate("""() => { Object.assign(window.MACROS[0], {kind: "edit", stitch: true,
        kinds: ["edit"], default_guides: {edit: "Krea's reference guide."}}); }""")
    open_editor(page)
    press(page, ".mc-plus-guide-save")
    assert defaults_asked(page) == [{"family": "krea2", "kind": "edit", "stitch": True,
                                     "text": "Describe the cat."}]


def test_an_empty_box_is_not_saved_as_your_default(page):
    open_editor(page)
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-guide").fill("   ")
    press(page, ".mc-plus-guide-save")
    assert defaults_asked(page) == []
    assert page.evaluate(FORM)["note"] == "Write something in the box first."


def test_clear_my_default_asks_once_more_then_clears_it(page):
    open_editor(page, {"image": "My Krea tips."})
    press(page, ".mc-plus-guide-clear")
    found = page.evaluate(FORM)
    assert found["clearText"] == "Clear it? Press again" and defaults_asked(page) == []
    press(page, ".mc-plus-guide-clear")
    assert defaults_asked(page) == [{"family": "krea2", "kind": "image", "stitch": False,
                                     "text": None}]
    found = page.evaluate(FORM)
    assert not found["yours"] and not found["clear"]
    assert found["note"] == "New Krea 2 · New picture macros start with the system default."
    # The macro's own guide is still its own.
    assert found["guide"] == "Describe the cat."


def test_a_new_snapshot_starts_with_your_default_and_offers_both(page):
    answer = copy.deepcopy(SNAPSHOT)
    answer.update({"guides": {"image": "My Krea tips."}, "default_guides": {"image": "Krea's guide."},
                   "your_guides": {"image": "My Krea tips."}})
    page.add_style_tag(path=str(STYLE))
    page.evaluate(DEFAULTS_SERVE)
    page.evaluate("(answer) => { answers.snapshot = answer; }", answer)
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)
    found = page.evaluate(FORM)
    assert found["guide"] == "My Krea tips."
    assert found["yours"] and found["save"]
    press(page, ".mc-plus-guide-reset")
    assert page.evaluate(FORM)["guide"] == "Krea's guide."
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-guide").fill("Just this one.")
    press(page, ".mc-plus-guide-save")
    # The snapshot's own model and variant, from its answer.
    assert defaults_asked(page) == [{"family": "krea2", "kind": "image", "stitch": False,
                                     "text": "Just this one."}]


def test_the_buttons_hide_under_a_theme_that_shows_every_button(page):
    page.add_style_tag(content="button { display: inline-flex !important; }")
    open_editor(page)
    found = page.evaluate(FORM)
    assert not found["yours"] and not found["clear"]

