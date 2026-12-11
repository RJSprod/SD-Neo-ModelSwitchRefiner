"""The Settings page's presentation in every conversation: the Conversation tab's
column, and the density in the tab and the panel, as ``mc_assistant_settings``
writes them on the page's root, under the real stylesheet in Chromium (docs/28 §29).

The round's approved list (2026-12-11): "Conversation+ as wide as the normal
conversation" and "Presentation settings apply to Conversation+: column width, bubble
width, text size and density". Two things were found on the way. The Conversation
tab's stage declared ``--mc-llm-column`` itself, at 820 pixels, and the nearer
declaration is the one a descendant inherits, so the tab was 820 wide whatever the
setting said. And the density was stored and offered and drawn by nothing: *Compact*
now writes two variables, and *Comfortable* writes none, so each view keeps the
spacing it was drawn with. Conversation+'s half is ``tests/test_plus_presentation_page.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import mc_assistant_settings as settings
import mc_broker

ROOT = Path(__file__).resolve().parent.parent


def written(monkeypatch, **chosen):
    """``style()`` with the Settings page saying ``chosen``, by the options' own names."""
    names = {"density": settings.OPT_DENSITY, "column": settings.OPT_COLUMN,
             "size": settings.OPT_TEXT_SIZE, "bubble": settings.OPT_BUBBLE}
    options = {names[key]: value for key, value in chosen.items()}
    monkeypatch.setattr(mc_broker, "option", lambda name, default=None: options.get(name, default))
    return settings.style()


class TestWhatTheSettingsWrite:
    def test_compact_writes_the_room_between_messages_and_inside_a_bubble(self, monkeypatch):
        css = written(monkeypatch, density="compact")

        assert css.startswith(":root{")
        assert "--forge-assistant-message-gap: 0.25em;" in css
        assert "--forge-assistant-bubble-padding: 0.3em 0.7em;" in css

    def test_comfortable_writes_neither_so_each_view_keeps_its_own(self, monkeypatch):
        for chosen in ({"density": "comfortable"}, {}, {"density": "roomy"}):
            css = written(monkeypatch, **chosen)
            assert "--forge-assistant-message-gap" not in css, chosen
            assert "--forge-assistant-bubble-padding" not in css, chosen

    def test_spacing_only(self):
        """No touch target gets smaller: the two variables are spacing, nothing else."""
        assert set(settings.DENSITIES) == {"comfortable", "compact"}
        assert [name for name, _ in settings.DENSITY_SPACING["compact"]] == [
            "--forge-assistant-message-gap", "--forge-assistant-bubble-padding"]
        assert set(settings.DENSITY_SPACING) == {"compact"}


# -- in Chromium, under the real stylesheet ------------------------------------------- #

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402

# The Conversation tab's transcript as Gradio 4.40's Chatbot draws it, and the panel's,
# each with one message of each side.
BODY = """<div id="mc-llm-studio" style="width: 1300px"><div class="mc-llm-chat-stage">
  <div class="mc-llm-transcript" id="tab"><div class="message-wrap" id="tab-wrap">
    <div class="message-row bubble user-row"><div class="flex-wrap"><div class="message"><button>Hi</button></div></div></div>
    <div class="message-row bubble bot-row" id="tab-bot"><div class="flex-wrap" id="tab-bubble"><div class="message"><button>Hello</button></div></div></div>
  </div></div>
  <div class="mc-llm-composer" id="composer"><textarea></textarea></div>
</div></div>
<div class="forge-assistant-transcript" id="panel">
  <div class="forge-assistant-bubble" id="panel-user">Hi</div>
  <div class="forge-assistant-bubble" id="panel-bot">Hello</div>
</div>"""

MEASURE = """() => {
    const style = (id) => getComputedStyle(document.getElementById(id));
    const box = (id) => document.getElementById(id).getBoundingClientRect();
    return {tabWidth: box("tab").width, composerWidth: box("composer").width,
            tabLeft: box("tab").left,
            tabGap: style("tab-wrap").rowGap, tabPadding: style("tab-bubble").padding,
            tabFont: parseFloat(style("tab-bubble").fontSize),
            panelGap: style("panel").rowGap, panelPadding: style("panel-bot").padding,
            panelFont: parseFloat(style("panel-bot").fontSize)};
}"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


def measured(browser, root_css):
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<style>body {{ margin: 0; font: 14px sans-serif; }}</style>
<style>{(ROOT / "style.css").read_text(encoding="utf-8")}</style>
<style>{root_css}</style></head><body>{BODY}</body></html>"""
    tab = browser.new_page(viewport={"width": 1400, "height": 800})
    try:
        tab.set_content(html)
        return tab.evaluate(MEASURE)
    finally:
        tab.close()


def pixels(value, em):
    """A computed padding of two lengths, in ems of ``em`` pixels."""
    return [round(float(part.rstrip("px")) / em, 3) for part in value.split()]


class TestTheConversationTab:
    @pytest.mark.parametrize("column,width", [("narrow", 640), ("medium", 820), ("wide", 1040)])
    def test_the_tab_is_as_wide_as_the_setting_says(self, browser, monkeypatch, column, width):
        found = measured(browser, written(monkeypatch, column=column))

        assert found["tabWidth"] == width
        assert found["composerWidth"] == width, "the composer shares the transcript's edge"
        assert found["tabLeft"] == (1300 - width) / 2, "centred"

    def test_full_has_no_limit(self, browser, monkeypatch):
        found = measured(browser, written(monkeypatch, column="full"))

        assert found["tabWidth"] == 1300


class TestTheDensity:
    def test_comfortable_keeps_each_views_own_spacing(self, browser, monkeypatch):
        found = measured(browser, written(monkeypatch, density="comfortable"))

        assert pixels(found["tabGap"], found["tabFont"]) == [0.55]
        assert pixels(found["tabPadding"], found["tabFont"]) == [0.5, 0.85]
        assert pixels(found["panelGap"], 14) == [0.5]
        assert pixels(found["panelPadding"], found["panelFont"]) == [0.5, 0.85]

    def test_compact_tightens_the_tab_and_the_panel_alike(self, browser, monkeypatch):
        found = measured(browser, written(monkeypatch, density="compact"))

        assert pixels(found["tabGap"], found["tabFont"]) == [0.25]
        assert pixels(found["tabPadding"], found["tabFont"]) == [0.3, 0.7]
        assert pixels(found["panelGap"], 14) == [0.25]
        assert pixels(found["panelPadding"], found["panelFont"]) == [0.3, 0.7]
