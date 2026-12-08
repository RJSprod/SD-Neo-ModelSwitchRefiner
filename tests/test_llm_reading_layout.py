"""How far a prompt has been read, drawn: LLM Studio's two lines, in Chromium.

2026-12-08: "I would like to have seen some sort of progress dialogue for that
waiting." While llama-server reads a prompt a reply waits on, its share
(mc_llm_reading) is drawn as a bar along the foot of the status line that
fills rather than sweeps: the busy line's own bar, held still at the share
(``mc-llm-measured`` and ``--mc-llm-reading``, written by ``mc_llm_ui``), and
under the cache update's quiet line a bar of the same kind. Measured here
against the real stylesheet: the bar's width is the share of the line's, it
does not move -- reduced motion or not -- and it takes no room of its own; a
line without a share is drawn as it always was. The panel's bar is measured on
the real panel in ``tests/test_assistant_layout.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import mc_llm_ui as ui

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<style>body {{ margin: 0; font: 15px sans-serif; --color-accent: rgb(37, 99, 235); }}
#line {{ width: 600px; }}</style>
<style>{style}</style></head><body>
<div id="mc-llm-studio"><div class="mc-llm-chat-status"><div id="line">{line}</div></div></div>
</body></html>"""

MEASURE = """() => {
    const line = document.querySelector('#line > div');
    const bar = line.querySelector('.mc-llm-busy-bar');
    const box = line.getBoundingClientRect();
    if (!bar) return {line: {height: box.height}, bar: null};
    const drawn = bar.getBoundingClientRect(), style = getComputedStyle(bar);
    // The bar is placed in the line's padding box: inside its border.
    const edge = getComputedStyle(line);
    return {line: {left: box.left + parseFloat(edge.borderLeftWidth), width: line.clientWidth,
                   bottom: box.bottom - parseFloat(edge.borderBottomWidth),
                   height: box.height},
            bar: {left: drawn.left, width: drawn.width, bottom: drawn.bottom,
                  height: drawn.height, animation: style.animationName,
                  image: style.backgroundImage, colour: style.backgroundColor,
                  opacity: style.opacity}};
}"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


def drawn(browser, line: str, reduced: bool = False) -> dict:
    page = browser.new_page(viewport={"width": 800, "height": 300})
    try:
        if reduced:
            page.emulate_media(reduced_motion="reduce")
        style = (ROOT / "style.css").read_text(encoding="utf-8")
        page.set_content(PAGE.format(style=style, line=line))
        return page.evaluate(MEASURE)
    finally:
        page.close()


@pytest.mark.parametrize("reduced", [False, True])
def test_a_reply_waiting_on_a_reading_fills_its_bar_to_the_share(browser, reduced):
    found = drawn(browser, ui.working("Waiting for the cache update… 45% of 26,000 tokens",
                                      progress=0.45), reduced)

    line, bar = found["line"], found["bar"]
    assert bar["width"] == pytest.approx(line["width"] * 0.45, abs=1), found
    assert bar["left"] == pytest.approx(line["left"], abs=0.5), found
    assert bar["bottom"] == pytest.approx(line["bottom"], abs=0.5), found
    assert bar["animation"] == "none" and bar["image"] == "none", found
    assert bar["colour"] == "rgb(37, 99, 235)" and bar["opacity"] == "1", found


def test_a_line_with_no_share_sweeps_as_it_always_did(browser):
    found = drawn(browser, ui.working("Replying…"))

    assert found["bar"]["animation"] == "mc-llm-busy-sweep", found
    assert found["bar"]["width"] == pytest.approx(found["line"]["width"] * 0.4, abs=1), found
    assert "linear-gradient" in found["bar"]["image"], found


def test_and_under_reduced_motion_it_is_still_drawn_whole(browser):
    found = drawn(browser, ui.working("Replying…"), reduced=True)

    assert found["bar"]["animation"] == "none", found
    assert found["bar"]["width"] == pytest.approx(found["line"]["width"], abs=1), found


def test_the_cache_update_s_quiet_line_gains_a_bar_at_its_foot_that_takes_no_room(browser):
    plain = drawn(browser, ui.updating("Updating cache…"))
    found = drawn(browser, ui.updating("Updating cache… 45% of 26,000 tokens", progress=0.45))

    line, bar = found["line"], found["bar"]
    assert plain["bar"] is None
    assert line["height"] == pytest.approx(plain["line"]["height"], abs=0.5), (plain, found)
    assert bar["width"] == pytest.approx(line["width"] * 0.45, abs=1), found
    assert bar["bottom"] == pytest.approx(line["bottom"], abs=0.5), found
    assert bar["height"] == pytest.approx(2, abs=0.01) and bar["animation"] == "none", found
