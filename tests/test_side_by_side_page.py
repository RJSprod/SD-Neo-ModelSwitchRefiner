"""Switch or Side by side, in Conversation+'s ⚙ Settings (docs/07 §96).

2026-12-24: "build side by side as an option in the conversation+ settings. so when on
3090, we can set to switch or side by side".
"""

from __future__ import annotations

from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_settings_page import LAYER, opened, serve_settings, settings

PART = LAYER + " .mc-plus-card"
SIDE = PART + ' .mc-plus-card-choice[data-mode="side"]'

SERVE = """(found) => {
    window.card = Object.assign({ok: true, mode: "turns", shared: true, where: "",
        choices: [{value: "turns", label: "Switch"}, {value: "side", label: "Side by side"}]}, found);
    const serve = window.serve;
    window.serve = (m, p, b) => {
        if (p !== "/plus/card") return serve(m, p, b);
        if (window.card.fails && m === window.card.fails) return new Error("The file is locked.");
        if (m === "POST") window.card.mode = b.mode;
        return Object.assign({}, window.card);
    };
}"""

SHOWN = """() => {
    const part = document.querySelector('%s');
    const where = part.querySelector('.mc-plus-card-where');
    return {head: part.querySelector('.mc-plus-settings-head').textContent,
            choices: [...part.querySelectorAll('.mc-plus-card-choice')].map((b) =>
                [b.textContent, b.getAttribute('aria-checked'), b.tabIndex]),
            words: part.querySelector('.mc-plus-card-words').textContent,
            where: where.hidden ? null : where.textContent};
}""" % PART


def shown(page, **found):
    opened(page)
    serve_settings(page)
    page.evaluate(SERVE, found)
    settings(page)
    page.wait_for_selector(PART)
    settle(page, 100)
    return page.evaluate(SHOWN)


def posted(page):
    return page.evaluate("requests('POST', '/plus/card').map((c) => c[3])")


def test_both_are_there_and_the_one_in_force_is_said(page):
    found = shown(page)
    assert found["head"] == "The LLM and pictures on one card"
    assert found["choices"] == [["Switch", "true", 0], ["Side by side", "false", -1]]
    assert "leaves the card for the pictures" in found["words"] and found["where"] is None


def test_a_press_keeps_the_other(page):
    shown(page)
    page.click(SIDE)
    settle(page, 100)
    found = page.evaluate(SHOWN)
    assert posted(page) == [{"mode": "side"}]
    assert [one[1] for one in found["choices"]] == ["false", "true"]
    assert "work at the same time" in found["words"]
    page.click(SIDE)
    settle(page, 50)
    assert len(posted(page)) == 1


def test_the_arrow_keys_choose(page):
    shown(page)
    page.focus(PART + ' .mc-plus-card-choice[data-mode="turns"]')
    page.keyboard.press("ArrowRight")
    settle(page, 100)
    assert posted(page) == [{"mode": "side"}]
    assert page.evaluate("document.activeElement.getAttribute('data-mode')") == "side"


def test_one_that_could_not_be_kept_goes_back(page):
    shown(page, fails="POST")
    page.click(SIDE)
    settle(page, 100)
    assert [one[1] for one in page.evaluate(SHOWN)["choices"]] == ["true", "false"]
    assert "The file is locked." in page.evaluate(
        "document.querySelector('%s').textContent" % LAYER)


def test_a_model_on_another_card_is_said(page):
    found = shown(page, shared=False, where="Intel(R) Arc(TM) Graphics")
    assert "runs on the Intel(R) Arc(TM) Graphics now" in found["where"]
    assert "changes nothing" in found["where"]


def test_one_that_cannot_be_read_leaves_the_rest(page):
    found = shown(page, fails="GET")
    assert found["choices"] == [] and "The file is locked." in found["words"]
    assert page.query_selector(LAYER + " .mc-plus-made-notes") is not None
