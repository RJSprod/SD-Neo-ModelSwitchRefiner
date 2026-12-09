"""The generation tabs' layout, measured by a real browser.

Two asks, both about Txt2Img's two columns:

    "The gallery need to fill its area, only bounded by the screen border,
    generate / interrupt / cancel, progress bar (when in progress), and gallery
    buttons. Everything else should be off page. The image should scale up to
    fill the maximum allowed space. The padding above generate and below
    gallery buttons should be the same, giving view of gallery in perfect
    center ... All other content below should still be rendered, but off page
    and below the view, thus requiring a scroll to see it."

    "a third state for the flyout menu, that removes the left column from the
    text to image tab, and makes it scrollable in the flyout menu."

Node has no layout, so neither can be answered there. This renders Txt2Img the
way Forge Neo frames it under the Lobe theme -- Gradio's column rules (every
column a wrapping flex column), a resize-handle grid row, Lobe's 64 px header
and its sticky results column at 80 px, Lobe's split previewer's Generate box
inside the gallery's container -- with the person's own user.css loaded last,
as Forge loads it, and the real assistant scripts and stylesheet. Then it
measures:

    at rest       one space -- the gap between the gallery and its buttons --
                  above the panel that holds Generate (under the tab buttons
                  laid out above the column, or under the header), Generate
                  inside the panel with its own padding, one space between
                  Generate and the gallery, and from the buttons to the
                  window's bottom, and what follows the buttons starts below
                  the window; without the
                  fill's mark the user.css height is what is drawn (so the page
                  is not passing for want of the rule it beats);
    focused       the same, inside focus mode's root;
    an infotext   arriving after the buttons takes nothing from the gallery,
                  and stays below the view until the page is scrolled to it;
    progress      a progress bar above Generate takes its room from the
                  gallery, and the buttons stay where they were;
    resized       the gallery follows the window;
    lifted        a column drawn lower than one space under what is above it
                  is brought up to it, and never over the tab buttons;
    grid          the grid view reaches the gallery's bottom edge, its rows are
                  whole and fill it exactly, and it scrolls a row at a time;
    docked        the settings column is drawn exactly over the panel's
                  placeholder, scrolls inside itself with none of its blocks
                  squeezed, takes a press, and the gallery has the row's width;
                  with focus on as well; and undocked, it is back in its row.

It was checked once against real Gradio 4.40 markup (a Forge-shaped Blocks app
with Lobe's rules and this user.css) while it was written; this page keeps only
what decides the geometry. Needs the ``playwright`` package and a Chromium, and
skips without either.
"""

from __future__ import annotations

import glob
import json
import os
import re
import urllib.parse
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parent.parent
JAVASCRIPT = ROOT / "javascript"
STYLE = ROOT / "style.css"
ORIGIN = "http://forge-layout.test"

# The person's user.css, as they sent it: a gallery sized against the window.
USER_CSS = """
.token-counter { pointer-events: none; }
.thumbnail-item { aspect-ratio: auto !important; }
#txt2img_gallery, #img2img_gallery { min-height: 80vh; }
#txt2img_gallery_container, #img2img_gallery_container { height: 85vh !important; }
#txt2img_gallery > .grid-wrap, #txt2img_gallery > .preview,
#img2img_gallery > .grid-wrap, #img2img_gallery > .preview { max-height: 80vh; }
"""

# What Gradio 4.40 and Lobe do to these columns, and no more.
HOST_CSS = """
*, ::before, ::after { box-sizing: border-box; }
body { margin: 0; background: #0b0f19; color: #eee; font: 14px sans-serif;
       --background-fill-primary: #0b0f19; --border-color-primary: #374151; }
.row { display: flex; flex-wrap: wrap; gap: 16px; }
.unequal-height { align-items: flex-start; }
.column { display: flex; flex-direction: column; flex-wrap: wrap; gap: 16px;
          min-width: min(320px, 100%); flex-grow: 1; }
.gr-group, .styler { display: flex; flex-direction: column; overflow: hidden; }
#txt2img_gallery_container { gap: 24px; }
#txt2img_gallery { border: 2px solid #777; box-sizing: border-box; }
.block { position: relative; }
.grid-wrap { position: relative; padding: 8px; overflow-y: scroll; }
.grid-container { display: grid; position: relative; gap: 16px;
                  grid-template-columns: repeat(var(--grid-cols), minmax(0, 1fr));
                  grid-auto-rows: minmax(100px, 1fr); }
.thumbnail-item { position: relative; width: 100%; height: 100%; padding: 0;
                  aspect-ratio: 1; border: 1px solid #374151; overflow: clip; }
.thumbnail-lg > img { display: block; width: 100%; height: 100%; object-fit: contain; }
.fixed-height { min-height: 320px; max-height: 55vh; }
.resize-handle { grid-column: 2 / 3; min-width: 16px; max-width: 16px; }
.tab-nav { display: flex; height: 40px; }
#lobe-header { position: sticky; top: 0; height: 64px; z-index: 999; background: #000; }
#txt2img_results, #img2img_results { position: sticky; top: 80px !important; }
.panel { margin: 0 !important; padding: 16px !important; }
/* Forge's divider drag: nothing on the page takes a press, or a hit-test. */
body.resizing * { pointer-events: none !important; }
body.resizing .resize-handle { pointer-events: initial !important; }
[id$='_gallery_container'] { min-height: 470px; }
[id$='_gallery_container'] > div:not([id$='_generate_box']) { flex-grow: 1; }
[id$='img_settings'] { display: flex !important; flex-direction: column !important; }
#txt2img_settings .block { height: 90px; background: #1f2937; }
/* A fraction of a pixel, as a theme's sizes in rem give: the gallery's height
   is a whole number of pixels, and what follows the buttons must still start
   at the view's bottom, not a fraction above it. */
#txt2img_generate { height: 40.4px; width: 100%; }
.progressDiv { position: relative !important; top: 0 !important; height: 20px; }
#image_buttons_txt2img button { flex: 1 1 100px; height: 32px; }
.infotext p { margin: 0; line-height: 24px; }
"""

SETTINGS_BLOCKS = 24

# Forge Neo's own extensions-builtin/mobile/javascript/mobile.js, as it is:
# on every window resize it takes a results column at offsetLeft 0 for a
# phone's stacked layout and moves Generate's box into that column, and back
# into the toprow's actions column once the column is off the edge again. The
# docked row put the column on the edge, and the browser's full screen
# resized the window on the way out of focus and on the way back in.
MOBILE_JS = """
(function () {
    let isSetupForMobile = false;
    function isMobile() {
        for (const tab of ["txt2img", "img2img"]) {
            const imageTab = gradioApp().getElementById(tab + "_results");
            if (imageTab && imageTab.offsetParent && imageTab.offsetLeft === 0) return true;
        }
        return false;
    }
    function reportWindowSize() {
        if (gradioApp().querySelector(".toprow-compact-tools")) return;
        const currentlyMobile = isMobile();
        if (currentlyMobile === isSetupForMobile) return;
        isSetupForMobile = currentlyMobile;
        for (const tab of ["txt2img", "img2img"]) {
            const button = gradioApp().getElementById(tab + "_generate_box");
            const target = gradioApp().getElementById(currentlyMobile ? tab + "_results" : tab + "_actions_column");
            if (!button || !target) continue;
            target.insertBefore(button, target.firstElementChild);
            gradioApp().getElementById(tab + "_results").classList.toggle("mobile", currentlyMobile);
        }
    }
    window.addEventListener("resize", reportWindowSize);
    onUiLoaded(reportWindowSize);
})();
"""


# Img2Img, when a test asks for it: the same row as Txt2Img's, with Forge's
# image canvas (ForgeCanvas, `.forge-container`) at the top of the settings --
# a stand-in that does what the real one does with a press: `touch-action:
# none`, the wheel taken (zoom) and every press counted, as a pan or a stroke.
IMG2IMG_CSS = """
#img2img_settings > .block[id^='i2i_setting_'] { height: 90px; background: #1f2937; }
#img2img_gallery_container { gap: 24px; }
.forge-container { width: 100%; height: 512px; position: relative; overflow: hidden;
                   touch-action: none; background: #ccc; }
"""

CANVAS_JS = """
(function () {
    const canvas = document.getElementById("container_img2img");
    window.canvasHeard = {pointerdown: 0, wheel: 0, dragover: 0};
    canvas.addEventListener("pointerdown", () => { window.canvasHeard.pointerdown += 1; });
    canvas.addEventListener("wheel", (event) => { event.preventDefault();
                                                  window.canvasHeard.wheel += 1; },
                            {passive: false});
    canvas.addEventListener("dragover", (event) => { event.preventDefault();
                                                     window.canvasHeard.dragover += 1; });
    window.generated = {txt2img: 0, img2img: 0};
    for (const tab of ["txt2img", "img2img"]) {
        const button = document.getElementById(tab + "_generate");
        if (button) button.addEventListener("click", () => { window.generated[tab] += 1; });
    }
})();
"""


def img2img_html(buttons: str) -> str:
    blocks = "".join(f'<div class="block" id="i2i_setting_{n}">Setting {n}</div>'
                     for n in range(SETTINGS_BLOCKS))
    return f"""
  <div id="tab_img2img" class="tabitem" role="tabpanel" style="display: none">
    <div class="row resize-handle-row unequal-height"
         style="display: grid; gap: 0; grid-template-columns: 1fr 16px 1fr">
      <div id="img2img_settings" class="column" style="min-width: min(320px, 100%)">
        <div id="img2img_toprow" class="row">
          <div class="block" id="img2img_prompt"><textarea aria-label="Prompt"></textarea></div>
          <div id="img2img_actions_column" class="column">
            <div id="img2img_tools" class="row"><button>paste</button></div>
          </div>
        </div>
        <div class="block" id="img2img_image">
          <div class="forge-container" id="container_img2img">
            <canvas width="300" height="300"></canvas>
            <div class="forge-toolbar"><input type="range" id="brush_img2img" min="1" max="100"></div>
          </div>
        </div>
        {blocks}
      </div>
      <div class="resize-handle"></div>
      <div id="img2img_results" class="column">
        <div id="img2img_results_panel" class="column panel">
          <div id="img2img_gallery_container" class="gr-group">
            <div id="img2img_generate_box" class="row"><button id="img2img_generate">Generate</button></div>
            <div class="styler">
              <div id="img2img_gallery" class="block gradio-gallery">
                <div class="grid-wrap fixed-height"><div class="grid-container" style="--grid-cols: 4"></div></div>
              </div>
            </div>
          </div>
          <div id="image_buttons_img2img" class="row image-buttons">{buttons}</div>
        </div>
      </div>
    </div>
  </div>"""


def page_html(img2img: bool = False) -> str:
    blocks = "".join(f'<div class="block" id="setting_{n}">Setting {n}</div>'
                     for n in range(SETTINGS_BLOCKS))
    buttons = "".join(f"<button>{n}</button>" for n in range(8))
    scripts = "".join(f'<script src="/{path.name}"></script>'
                      for path in sorted(JAVASCRIPT.glob("forge_assistant*.js")))
    return f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{HOST_CSS}{IMG2IMG_CSS if img2img else ""}</style>
<link rel="stylesheet" href="/style.css">
<style id="user-css">{USER_CSS}</style>
</head><body class="dark">
<gradio-app><div class="gradio-container">
<div id="lobe-header"></div>
<div id="tabs" class="tabs">
  <div class="tab-nav" role="tablist">
    <button role="tab" id="tab_txt2img-button" aria-controls="tab_txt2img"
            aria-selected="true" class="selected">Txt2img</button>
    <button role="tab" id="tab_img2img-button" aria-controls="tab_img2img"
            aria-selected="false">Img2img</button>
  </div>
  <div id="tab_txt2img" class="tabitem" role="tabpanel" style="display: block">
    <div class="row resize-handle-row unequal-height"
         style="display: grid; gap: 0; grid-template-columns: 1fr 16px 1fr">
      <div id="txt2img_settings" class="column" style="min-width: min(320px, 100%)">
        <div id="txt2img_toprow" class="row">
          <div class="block" id="txt2img_prompt"><textarea aria-label="Prompt"></textarea></div>
          <div id="txt2img_actions_column" class="column">
            <div id="txt2img_tools" class="row"><button>paste</button></div>
          </div>
        </div>
        {blocks}
      </div>
      <div class="resize-handle"></div>
      <div id="txt2img_results" class="column">
        <div id="txt2img_results_panel" class="column panel">
          <div id="txt2img_gallery_container" class="gr-group">
            <div id="txt2img_generate_box" class="row"><button id="txt2img_generate">Generate</button></div>
            <div class="styler">
              <div id="txt2img_gallery" class="block gradio-gallery">
                <div class="grid-wrap fixed-height"><div class="grid-container" style="--grid-cols: 4"></div></div>
              </div>
            </div>
          </div>
          <div id="image_buttons_txt2img" class="row image-buttons">{buttons}</div>
          <div class="gr-group">
            <div id="html_info_txt2img" class="block infotext"><p>food</p><p>Steps: 8, Sampler: Res Multistep, CFG scale: 1, Seed: 2771589119</p></div>
            <div id="html_log_txt2img" class="block"><p>Time taken: 8.1 sec.</p></div>
          </div>
        </div>
      </div>
    </div>
  </div>
  {img2img_html(buttons) if img2img else
   '<div id="tab_img2img" class="tabitem" role="tabpanel" style="display: none"></div>'}
</div>
</div></gradio-app>
<script>
function gradioApp() {{
    // As Forge's script.js has it: the element, given getElementById.
    const elem = document.querySelector("gradio-app");
    elem.getElementById = function (id) {{ return document.getElementById(id); }};
    return elem;
}}
const uiLoaded = [];
function onUiLoaded(fn) {{ uiLoaded.push(fn); }}
// Forge's after-update hook, collected: a test that wants a run calls them.
const afterUpdate = [];
function onAfterUiUpdate(fn) {{ afterUpdate.push(fn); }}
</script>
<script>{MOBILE_JS}</script>
{"<script>" + CANVAS_JS + "</script>" if img2img else ""}
{scripts}
<script>uiLoaded.forEach((fn) => fn());</script>
</body></html>"""


def _answer(route, html: str) -> None:
    path = urllib.parse.urlsplit(route.request.url).path
    if path == "/":
        route.fulfill(status=200, content_type="text/html", body=html)
    elif path == "/style.css":
        route.fulfill(status=200, content_type="text/css", body=STYLE.read_text(encoding="utf-8"))
    elif path.endswith(".js") and (JAVASCRIPT / path.lstrip("/")).is_file():
        route.fulfill(status=200, content_type="text/javascript",
                      body=(JAVASCRIPT / path.lstrip("/")).read_text(encoding="utf-8"))
    else:
        # The assistant's store asks the server about conversations; there is
        # none here, and a refusal is what it already copes with.
        route.fulfill(status=404, body="")


def _launch(playwright):
    """Chromium: Playwright's own build, or the one found where browsers are kept."""
    try:
        return playwright.chromium.launch()
    except Exception:
        pass
    base = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or "/opt/pw-browsers"
    for pattern in ("chromium-*/chrome-linux/chrome", "chromium-*/chrome-linux64/chrome"):
        for executable in sorted(glob.glob(str(Path(base) / pattern)), reverse=True):
            try:
                return playwright.chromium.launch(executable_path=executable)
            except Exception:
                continue
    return None


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


def settle(page, frames: int = 3) -> None:
    """A few frames: the fill measures in one, and its write is laid out by the next."""
    page.evaluate("(n) => new Promise((done) => { const step = (k) => k ? "
                  "requestAnimationFrame(() => step(k - 1)) : done(); step(n); })", frames)


def open_page(browser, width: int = 1600, height: int = 1000, img2img: bool = False):
    page = browser.new_page(viewport={"width": width, "height": height})
    html = page_html(img2img)
    page.route(ORIGIN + "/**", lambda route: _answer(route, html))
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell)")
    settle(page)
    return page


MEASURE = """() => {
    const q = (selector) => document.querySelector(selector);
    const box = (node) => { const r = node.getBoundingClientRect();
                            return {top: r.top, bottom: r.bottom, height: r.height}; };
    // The view: focus mode's root, inside its border; or the window under the
    // header held over it.
    const root = q(".forge-assistant-focus-root");
    let view;
    if (root) {
        const r = root.getBoundingClientRect();
        const top = r.top + root.clientTop;
        view = {top, bottom: top + root.clientHeight};
    } else {
        const header = q("#lobe-header");
        view = {top: header ? header.getBoundingClientRect().bottom : 0, bottom: innerHeight};
    }
    const results = q("#txt2img_results");
    // The first thing kept in view: Generate's box, or a progress bar in the
    // column's flow above it.
    const kept = [q("#txt2img_generate_box"), ...results.querySelectorAll(".progressDiv")]
        .filter((node) => node && getComputedStyle(node).position !== "absolute")
        .map((node) => node.getBoundingClientRect().top);
    // What the first thing kept in view may come up to: the view's top, or
    // the tab buttons laid out above the column.
    let ceiling = view.top;
    const nav = q(".tab-nav");
    if (!root && nav && nav.getBoundingClientRect().height > 0) {
        ceiling = Math.max(ceiling, nav.getBoundingClientRect().bottom);
    }
    // The kept things, in the order they are drawn.
    const leaves = [q("#txt2img_generate_box"), ...results.querySelectorAll(".progressDiv"),
                    q("#txt2img_gallery"), q("#image_buttons_txt2img")]
        .filter((node) => node && getComputedStyle(node).position !== "absolute")
        .map((node) => { const r = node.getBoundingClientRect();
                         return {id: node.id, top: r.top, bottom: r.bottom}; })
        .sort((a, b) => a.top - b.top);
    // The frame around the first kept thing: the results panel, with its
    // padding, which Generate must stay inside.
    const panel = q("#txt2img_results_panel");
    const panelStyle = getComputedStyle(panel);
    const frame = {top: panel.getBoundingClientRect().top,
                   inner: panel.getBoundingClientRect().top + parseFloat(panelStyle.borderTopWidth)
                          + parseFloat(panelStyle.paddingTop)};
    // The gallery and the clipping box Gradio wraps it in: a gallery drawn
    // above its wrapper's top has no top edge, and its picture's top is cut.
    const galleryNode = q("#txt2img_gallery");
    const wrapper = {top: galleryNode.parentElement.getBoundingClientRect().top,
                     generateBottom: q("#txt2img_generate_box").getBoundingClientRect().bottom};
    return {view, ceiling, leaves, frame, wrapper, first: Math.min(...kept), inner: innerHeight,
            buttons: box(q("#image_buttons_txt2img")),
            gallery: box(q("#txt2img_gallery")),
            container: box(q("#txt2img_gallery_container")),
            // What follows the buttons: the infotext and the log.
            next: q("#html_info_txt2img").parentElement.getBoundingClientRect().top,
            marked: results.hasAttribute("data-forge-assistant-fill")};
}"""


def measure(page) -> dict:
    return page.evaluate(MEASURE)


def assert_spaced(found) -> None:
    """One space -- the gap between the gallery and its buttons -- above the
    panel that holds the first thing kept in view, that thing inside the
    panel's padding, one space between each kept thing and the next, and
    under the buttons; nothing after the buttons inside the view."""
    space = found["buttons"]["top"] - found["gallery"]["bottom"]
    assert space > 0, found
    assert abs(found["frame"]["top"] - found["ceiling"] - space) <= 1, found
    # Inside the panel: at its padding edge, never above it. Asked for after
    # the first build lifted Generate out through the top of the gray box:
    # "I would prefer the generate button still render inside the gray box so
    # that all things in the right appear within its boundary."
    assert abs(found["first"] - found["frame"]["inner"]) <= 1, found
    # The gallery's frame is whole: its top edge is inside the box Gradio
    # wraps it in, which clips. Asked for after the next build: "the light
    # gray stroke that appears around the image gallery ... appears on the
    # left, bottom, and right... But not the top. In fact, depending how I
    # size the column, a little bit of the top edge of the image gets cut
    # off." The gap between Generate and the gallery is the space all the
    # same, so the wrapper is what moved.
    assert found["gallery"]["top"] >= found["wrapper"]["top"] - 0.5, found
    assert abs(found["gallery"]["top"] - found["wrapper"]["generateBottom"] - space) <= 1, found
    leaves = found["leaves"]
    for before, after in zip(leaves, leaves[1:]):
        assert abs(after["top"] - before["bottom"] - space) <= 1, (before, after, found)
    assert abs(found["view"]["bottom"] - found["buttons"]["bottom"] - space) <= 1, found
    assert found["next"] >= found["view"]["bottom"], found


def test_the_gallery_fills_the_view_between_generate_and_its_buttons(browser):
    page = open_page(browser)
    try:
        found = measure(page)
        assert found["marked"] is True
        assert found["view"]["top"] == 64, "measured from under the header"
        assert_spaced(found)

        # The assistant's own panel, put at the top over the column -- right
        # under the header, where the page is asked what holds the top of the
        # window -- is not a header: the gallery is measured as before.
        page.evaluate("""() => {
            const shell = forgeAssistant.shell;
            shell.state.panelAnchor = "top-right";
            shell.state.panelWidth = 640;
            shell.open();
        }""")
        settle(page)
        covers = page.evaluate("""() => {
            const results = document.getElementById("txt2img_results").getBoundingClientRect();
            const panel = document.getElementById("forge-assistant-panel").getBoundingClientRect();
            const x = results.left + results.width / 2;
            return panel.left <= x && x <= panel.right && panel.top <= 65 && 65 <= panel.bottom;
        }""")
        assert covers is True, "the panel is where the page is asked"
        settle(page)
        page.evaluate("forgeAssistant.fill.now()")
        settle(page)
        under = measure(page)
        assert abs(under["gallery"]["height"] - found["gallery"]["height"]) <= 1, under

        # The user.css is in force on this page: without the fill's mark its
        # 85vh is what the container is drawn at. Read in the same turn as the
        # mark comes off: the column's resize has the fill put it back at the
        # next frame.
        bare = page.evaluate("() => { document.getElementById('txt2img_results')"
                             ".removeAttribute('data-forge-assistant-fill');"
                             " return (" + MEASURE + ")(); }")
        assert abs(bare["container"]["height"] - 0.85 * bare["inner"]) <= 1, bare
    finally:
        page.close()


def test_focus_mode_spaces_the_gallery_in_its_own_view(browser):
    """The workspace's own tab bar is kept along the window's top by default,
    and the view starts under it; with the bar hidden (the ⋯ menu's Tab Bar in
    Focus off) the view is the window. Spaced alike either way."""
    page = open_page(browser)
    try:
        entered = page.evaluate("forgeAssistant.focus.enter('tab_txt2img', "
                                "forgeAssistant.shell.host)")
        assert entered["ok"] is True
        settle(page)
        found = measure(page)
        bar = page.evaluate("document.querySelector('.tab-nav').getBoundingClientRect().bottom")
        assert bar == 40 and found["view"]["top"] == bar, (bar, found["view"])
        assert_spaced(found)
        assert found["first"] <= bar + 80, "the header's reservation is gone"

        page.evaluate("forgeAssistant.focus.setBar('hidden')")
        settle(page)
        found = measure(page)
        assert found["view"]["top"] == 0
        assert_spaced(found)
        assert found["first"] <= 80, "the header's reservation is gone"
        page.evaluate("forgeAssistant.focus.setBar('shown')")

        page.evaluate("forgeAssistant.focus.exit()")
        settle(page)
        assert_spaced(measure(page))
    finally:
        page.close()


def test_what_follows_the_buttons_takes_nothing_from_the_gallery(browser):
    """The first build fitted the whole column into the window, and every
    infotext took its height out of the gallery. Now the infotext is below the
    view, and the page scrolls to it."""
    page = open_page(browser)
    try:
        before = measure(page)
        page.evaluate("document.getElementById('html_info_txt2img').innerHTML += "
                      "'<p>Model: kroma-v0.3, Module 1: Qwen2D_VAE</p>'.repeat(12)")
        settle(page, 4)
        after = measure(page)
        assert abs(after["gallery"]["height"] - before["gallery"]["height"]) <= 1, after
        assert_spaced(after)

        # Rendered, and reached by scrolling.
        page.evaluate("document.getElementById('html_log_txt2img')"
                      ".scrollIntoView({block: 'end'})")
        settle(page)
        shown = page.evaluate("document.getElementById('html_info_txt2img')"
                              ".getBoundingClientRect().top < innerHeight")
        assert shown is True
    finally:
        page.close()


PROGRESS = """(position) => {
    const container = document.getElementById("txt2img_gallery_container");
    const bar = document.createElement("div");
    bar.className = "progressDiv";
    bar.id = "progress-under-test";
    // Forge's own rule for the bar, when it is laid over the gallery.
    if (position) {
        bar.style.setProperty("position", position, "important");
        bar.style.setProperty("top", "-14px", "important");
        bar.style.setProperty("left", "0px");
        bar.style.setProperty("width", "100%");
    }
    const fill = document.createElement("div");
    fill.className = "progress";
    bar.appendChild(fill);
    container.parentNode.insertBefore(bar, container);
}"""


def test_a_progress_bar_takes_its_room_from_the_gallery(browser):
    """Forge puts its progress bar just before the gallery's container, and
    Lobe puts it in the column's flow: while a generation runs, Generate and
    the gallery move down by its height, and the buttons must not."""
    page = open_page(browser)
    try:
        before = measure(page)
        page.evaluate(PROGRESS, "")
        settle(page, 4)
        running = measure(page)
        assert abs(running["buttons"]["bottom"] - before["buttons"]["bottom"]) <= 1, running
        assert running["gallery"]["height"] < before["gallery"]["height"] - 19
        assert_spaced(running)

        page.evaluate("document.getElementById('progress-under-test').remove()")
        settle(page, 4)
        done = measure(page)
        assert abs(done["gallery"]["height"] - before["gallery"]["height"]) <= 1, done

        # Forge's own bar, laid over the gallery, moves nothing -- also when
        # something else has the gallery measured while it is up.
        page.evaluate(PROGRESS, "absolute")
        settle(page)
        page.evaluate("forgeAssistant.fill.now()")
        settle(page)
        overlaid = measure(page)
        assert abs(overlaid["gallery"]["height"] - before["gallery"]["height"]) <= 1, overlaid
    finally:
        page.close()


# A bar that paints above itself, as the progress bar's ooze does: a box of its
# own, absolutely placed, 34 px over the bar (model_chain_progress.js,
# `.mc-ooze-overlay`). `after` puts the bar after Generate, inside the gallery's
# container, rather than first in the panel.
DECORATED = """(after) => {
    const container = document.getElementById("txt2img_gallery_container");
    const bar = document.createElement("div");
    bar.className = "progressDiv";
    bar.id = "progress-under-test";
    const fill = document.createElement("div");
    fill.className = "progress";
    bar.appendChild(fill);
    const overlay = document.createElement("div");
    overlay.id = "decoration-under-test";
    overlay.style.cssText = "position: absolute; top: -34px; bottom: 0; left: 0; right: 0; pointer-events: none";
    bar.appendChild(overlay);
    if (after) {
        const generate = document.getElementById("txt2img_generate_box");
        generate.parentNode.insertBefore(bar, generate.nextSibling);
    } else {
        container.parentNode.insertBefore(bar, container);
    }
}"""

DECORATION = """() => {
    const r = (id) => document.getElementById(id).getBoundingClientRect();
    return {bar: {top: r("progress-under-test").top, bottom: r("progress-under-test").bottom},
            decoration: {top: r("decoration-under-test").top},
            generate: {bottom: r("txt2img_generate_box").bottom},
            gallery: {top: r("txt2img_gallery").top}};
}"""


def test_a_bar_that_paints_above_itself_has_that_room_clear_under_the_ceiling(browser):
    """Asked for: "I cannot see the full animation for my progress bar. I have
    it set to ooze so the animation should be above." The ooze rises in a box
    34 px over the bar, and a header over that box hid it. The room overlaps
    the space and the panel's padding above the bar, which are empty: the
    first thing kept is its reach under the ceiling, and no lower than the
    frame's one space and padding put it anyway."""
    page = open_page(browser)
    try:
        before = measure(page)
        page.evaluate(DECORATED, False)
        settle(page, 4)
        found = measure(page)
        drawn = page.evaluate(DECORATION)
        space = found["buttons"]["top"] - found["gallery"]["bottom"]
        inset = found["frame"]["inner"] - found["frame"]["top"]
        assert 34 > space + inset, "the room this test is about is more than the space and padding"

        assert abs(drawn["decoration"]["top"] - found["ceiling"]) <= 1, (drawn, found)
        assert abs(drawn["bar"]["top"] - (found["ceiling"] + 34)) <= 1, (drawn, found)
        # The frame stays at least one space under the ceiling; the rest as
        # ever: one space between each kept thing and the next (Generate, on
        # this page, then the gallery), the buttons where they were.
        assert found["frame"]["top"] >= found["ceiling"] + space - 1, found
        leaves = found["leaves"]
        assert leaves[0]["id"] == "progress-under-test", leaves
        for above, below in zip(leaves, leaves[1:]):
            assert abs(below["top"] - above["bottom"] - space) <= 1, (above, below, found)
        assert abs(found["buttons"]["bottom"] - before["buttons"]["bottom"]) <= 1, (before, found)
        assert abs(found["view"]["bottom"] - found["buttons"]["bottom"] - space) <= 1, found
    finally:
        page.close()


def test_a_bar_after_another_kept_thing_has_its_reach_clear_of_that_thing(browser):
    """The same room under the thing before it, when the bar is not first."""
    page = open_page(browser)
    try:
        page.evaluate(DECORATED, True)
        settle(page, 4)
        found = measure(page)
        drawn = page.evaluate(DECORATION)
        space = found["buttons"]["top"] - found["gallery"]["bottom"]

        assert abs(drawn["bar"]["top"] - drawn["generate"]["bottom"] - max(space, 34)) <= 1, (drawn, found)
        assert drawn["decoration"]["top"] >= drawn["generate"]["bottom"] - 1, drawn
        assert abs(drawn["gallery"]["top"] - drawn["bar"]["bottom"] - space) <= 1, (drawn, found)
        assert abs(found["view"]["bottom"] - found["buttons"]["bottom"] - space) <= 1, found
    finally:
        page.close()


GENERATE_BOX = """() => {
    const box = document.getElementById("txt2img_generate_box");
    const results = document.getElementById("txt2img_results");
    return {parent: box.parentElement.id, offsetLeft: results.offsetLeft,
            beside: results.classList.contains("forge-assistant-docked-beside"),
            docked: forgeAssistant.dock.isDocked()};
}"""


def resize(page, width: int, height: int) -> None:
    """The window resized -- Forge's mobile script listens for it."""
    page.set_viewport_size({"width": width, "height": height})
    settle(page, 4)


def test_docked_the_results_column_never_reads_as_a_phone_to_forges_mobile_script(browser):
    """Reported: with Lobe's split previewer, focus on, the column docked,
    focus off, the column undocked and focus on again left Generate in the
    left column. The mover was Forge's own mobile script: the docked row put
    the results column on its left edge, which that script takes for a phone,
    and the browser's full screen resized the window on each toggle of focus.
    Docked beside the settings, the column keeps a pixel off the edge."""
    page = open_page(browser)
    try:
        assert page.evaluate(GENERATE_BOX)["parent"] == "txt2img_gallery_container"
        page.evaluate("forgeAssistant.shell.open(); forgeAssistant.shell.toggleDock()")
        settle(page)
        docked = page.evaluate(GENERATE_BOX)
        assert docked["docked"] is True and docked["beside"] is True, docked
        assert docked["offsetLeft"] > 0, docked

        # Focus off (the full screen gone): a resize, with the column docked.
        resize(page, 1600, 940)
        assert page.evaluate(GENERATE_BOX)["parent"] == "txt2img_gallery_container"

        # Undocked, then focus on again: another resize.
        page.evaluate("forgeAssistant.shell.toggleDock()")
        settle(page)
        resize(page, 1600, 1000)
        found = page.evaluate(GENERATE_BOX)
        assert found["parent"] == "txt2img_gallery_container", found
        assert found["beside"] is False and found["docked"] is False, found
    finally:
        page.close()


def test_a_column_under_the_settings_keeps_what_the_mobile_script_decided(browser):
    """A phone's stacked layout is on the edge before the dock, and stays so:
    the dock must not turn a phone into a desktop for that script, or Generate
    would leave the results column for the toprow in the panel."""
    page = open_page(browser)
    try:
        # Stacked, as Forge's resize handle lays a narrow window out, and a
        # resize for the mobile script to notice: Generate above the gallery.
        page.evaluate("""() => { const row = document.getElementById("txt2img_results").parentElement;
            row.style.display = "flex"; row.style.flexDirection = "column"; }""")
        resize(page, 1600, 940)
        stacked = page.evaluate(GENERATE_BOX)
        assert stacked["offsetLeft"] == 0 and stacked["parent"] == "txt2img_results", stacked

        page.evaluate("forgeAssistant.shell.open(); forgeAssistant.shell.toggleDock()")
        settle(page)
        docked = page.evaluate(GENERATE_BOX)
        assert docked["docked"] is True and docked["beside"] is False, docked
        assert docked["offsetLeft"] == 0, docked
        resize(page, 1600, 1000)
        assert page.evaluate(GENERATE_BOX)["parent"] == "txt2img_results"
    finally:
        page.close()


def test_a_divider_drag_does_not_put_the_column_under_the_header(browser):
    """Reported: "When i move the column divider to adjust column widths,
    sometimes the generation button appears to fall under the tab bar."
    Forge's drag gives every element pointer-events: none, so the page's
    hit-test finds no header at the top of the window, and with the tab
    buttons inside the theme's header (Lobe's) nothing else holds the
    column down: a measure during the drag put the panel at the window's
    top, where it stayed. Under the drag the fill keeps what it wrote, and
    measures again when the drag ends."""
    page = open_page(browser)
    try:
        page.evaluate("document.querySelector('.tab-nav').style.display = 'none'")
        page.evaluate("forgeAssistant.fill.now()")
        settle(page, 4)
        before = measure(page)
        assert before["ceiling"] == 64, "the header alone holds the column down"
        assert_spaced(before)

        # The drag: Forge's class on the body, then the divider moved -- the
        # column resized, which is what asks the fill to measure.
        page.evaluate("""() => {
            document.body.classList.add("resizing");
            const row = document.getElementById("txt2img_results").parentElement;
            row.style.gridTemplateColumns = "420px 16px 1fr";
        }""")
        settle(page, 6)
        during = measure(page)
        assert abs(during["frame"]["top"] - before["frame"]["top"]) <= 1, during
        assert_spaced(during)

        page.evaluate("document.body.classList.remove('resizing')")
        settle(page, 6)
        after = measure(page)
        assert_spaced(after)
        assert after["ceiling"] == 64
    finally:
        page.close()


def test_an_overlay_over_the_window_is_not_a_header(browser):
    """A lightbox or a dialog fixed over the whole window is found at the top
    of it too, and is not a ceiling: the column under it keeps its height."""
    page = open_page(browser)
    try:
        before = measure(page)
        page.evaluate("""() => {
            const overlay = document.createElement("div");
            overlay.id = "lightbox-under-test";
            overlay.style.cssText = "position: fixed; inset: 0; z-index: 1001; background: rgba(0,0,0,.6)";
            document.body.appendChild(overlay);
        }""")
        page.evaluate("forgeAssistant.fill.now()")
        settle(page, 4)
        found = measure(page)
        assert found["marked"] is True, found
        assert abs(found["gallery"]["height"] - before["gallery"]["height"]) <= 1, found
        assert abs(found["frame"]["top"] - before["frame"]["top"]) <= 1, found
    finally:
        page.close()


def test_the_gallery_follows_the_window(browser):
    page = open_page(browser)
    try:
        page.set_viewport_size({"width": 1400, "height": 820})
        settle(page, 4)
        found = measure(page)
        assert found["inner"] == 820
        assert_spaced(found)
    finally:
        page.close()


def test_a_column_drawn_low_is_brought_up_to_one_space_under_what_is_above(browser):
    """Asked for: "The amount of space between the bottom of the gallery to the
    top of the gallery buttons should be the minimum padding we use for
    spacing. Make the space above the generation button, between generate
    button and gallery, between gallery and gallery buttons, and gallery
    buttons of the view." A theme's padding over the column is taken back up
    to one space -- under the tab buttons while they are laid out above it,
    under the header when they are not -- and never over them."""
    page = open_page(browser)
    try:
        # Padding over the column -- outside the panel: what is inside the
        # panel is the panel's own and stays, see assert_spaced.
        # Padding on the column changes no content box, so nothing the fill
        # watches says so; a theme's padding is there from the first measure.
        page.evaluate("document.getElementById('txt2img_results')"
                      ".style.setProperty('padding-top', '72px', 'important')")
        page.evaluate("forgeAssistant.fill.now()")
        settle(page, 4)
        found = measure(page)
        assert found["ceiling"] == 104, "under the tab buttons"
        assert_spaced(found)

        # Moved, not resized: nothing the fill watches says so, a resize would.
        page.evaluate("document.querySelector('.tab-nav').style.display = 'none'")
        page.evaluate("forgeAssistant.fill.now()")
        settle(page, 4)
        found = measure(page)
        assert found["ceiling"] == 64, "under the header"
        assert_spaced(found)
        assert found["first"] < 64 + 72, "brought up over the theme's padding"
    finally:
        page.close()


# A thumbnail of a portrait picture, the shape of a 640 x 960 render.
PICTURE = ("data:image/svg+xml," + urllib.parse.quote(
    '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="960">'
    '<rect width="640" height="960" fill="#c33"/></svg>'))

GRID = """(picture) => {
    // Wrapped once more, the way a theme or another Gradio build may: a share
    // of a height-less parent is no height, the measured pixels are.
    const wrap = document.querySelector("#txt2img_gallery .grid-wrap");
    const outer = document.createElement("div");
    wrap.parentNode.insertBefore(outer, wrap);
    outer.appendChild(wrap);
    const container = wrap.querySelector(".grid-container");
    for (let n = 0; n < 30; n += 1) {
        const item = document.createElement("button");
        item.className = "thumbnail-item thumbnail-lg";
        const img = document.createElement("img");
        img.src = picture;
        item.appendChild(img);
        container.appendChild(item);
    }
    return Promise.all([...container.querySelectorAll("img")].map((img) =>
        img.complete ? null : new Promise((done) => { img.onload = done; })));
}"""

GRID_BOX = """() => {
    const gallery = document.getElementById("txt2img_gallery");
    const wrap = gallery.querySelector(".grid-wrap");
    const style = getComputedStyle(wrap);
    const items = [...wrap.querySelectorAll(".thumbnail-item")];
    const heights = items.map((item) => item.getBoundingClientRect().height);
    const tops = [...new Set(items.map((item) => Math.round(item.getBoundingClientRect().top)))];
    const g = gallery.getBoundingClientRect();
    const w = wrap.getBoundingClientRect();
    // The scroller fills the gallery to the inside of its frame.
    const frame = parseFloat(getComputedStyle(gallery).borderBottomWidth) || 0;
    return {gallery: [g.top, g.bottom - frame], wrap: [w.top, w.bottom], centre: (w.left + w.right) / 2,
            client: wrap.clientHeight, scroll: wrap.scrollTop,
            pad: [parseFloat(style.paddingTop), parseFloat(style.paddingBottom)],
            gap: parseFloat(getComputedStyle(wrap.firstElementChild).rowGap),
            width: items[0].getBoundingClientRect().width,
            heights: [Math.min(...heights), Math.max(...heights)],
            rows: tops.length,
            shown: items.filter((item) => { const r = item.getBoundingClientRect();
                                            return r.bottom > w.top && r.top < w.bottom; })
                .map((item) => { const r = item.getBoundingClientRect();
                                 return [r.top - w.top, r.bottom - w.top]; })};
}"""


def test_the_grid_view_fills_the_gallery_with_whole_rows(browser):
    """Asked for, of the gallery with no picture open: "There is empty space in
    the gallery, enough to see the semi checkered background. Can you fix the
    sizing so that view which scrolls images fills the gallery window with no
    cut off?" The grid's scroller reaches the gallery's bottom whatever caps it
    (a theme's rule here), its rows are as near the pictures' shape as a whole
    number of rows allows, and they fill it exactly, a row at a time."""
    page = open_page(browser)
    try:
        page.add_style_tag(content=".grid-wrap { max-height: 300px !important; }")
        page.evaluate(GRID, PICTURE)
        settle(page, 4)
        found = page.evaluate(GRID_BOX)
        assert abs(found["wrap"][1] - found["gallery"][1]) <= 1, found
        low, high = found["heights"]
        assert high - low <= 0.5, found
        row = high
        rows = round((found["client"] - sum(found["pad"]) + found["gap"]) / (row + found["gap"]))
        assert rows >= 1
        assert abs(sum(found["pad"]) + rows * row + (rows - 1) * found["gap"]
                   - found["client"]) <= 1, found
        # Nearer the picture's own shape than one row more or one fewer.
        natural = found["width"] * 1.5
        room = found["client"] - sum(found["pad"])
        for other in (rows - 1, rows + 1):
            if other >= 1:
                worse = (room - (other - 1) * found["gap"]) / other
                assert abs(row - natural) <= abs(worse - natural), found
        # Every thumbnail in view is whole.
        for top, bottom in found["shown"]:
            assert top >= -0.5 and bottom <= found["client"] + 0.5, found

        # Scrolled, it stops a row at a time, and the rows in view are whole.
        page.mouse.move(found["centre"], (found["wrap"][0] + found["wrap"][1]) / 2)
        page.mouse.wheel(0, row * 0.7)
        page.wait_for_timeout(800)
        settle(page)
        scrolled = page.evaluate(GRID_BOX)
        step = row + found["gap"]
        assert scrolled["scroll"] > 0, scrolled
        assert abs(scrolled["scroll"] / step - round(scrolled["scroll"] / step)) * step <= 1, scrolled
        for top, bottom in scrolled["shown"]:
            assert top >= -0.5 and bottom <= scrolled["client"] + 0.5, scrolled
    finally:
        page.close()


DOCKED = """() => {
    const column = document.getElementById("txt2img_settings");
    const slot = document.querySelector(".forge-assistant-dock");
    const box = (node) => { const r = node.getBoundingClientRect();
                            return [Math.round(r.left), Math.round(r.top),
                                    Math.round(r.width), Math.round(r.height)]; };
    const prompt = column.querySelector("textarea");
    prompt.scrollIntoView({block: "nearest"});
    const p = prompt.getBoundingClientRect();
    const hit = document.elementFromPoint(p.left + p.width / 2, p.top + p.height / 2);
    // Docked, the text box itself takes no press until a tap engages it (the
    // guard); the press still has to land on its block in the column, and
    // not on the panel drawn over it.
    const block = prompt.closest(".block");
    const row = column.parentElement;
    const results = document.getElementById("txt2img_results");
    return {column: box(column), slot: box(slot),
            scroll: [column.scrollHeight, column.clientHeight],
            squeezed: [...column.querySelectorAll(".block[id^='setting_']")]
                .filter((node) => Math.round(node.getBoundingClientRect().height) !== 90).length,
            pressed: !!hit && (hit === prompt || block.contains(hit)),
            results: results.getBoundingClientRect().width, row: row.getBoundingClientRect().width,
            pressedButton: document.querySelector(".forge-assistant-settings")
                .getAttribute("aria-pressed")};
}"""


def test_the_settings_column_docks_in_the_panel_and_scrolls_there(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.click(".forge-assistant-settings")
        settle(page)
        found = page.evaluate(DOCKED)
        assert found["pressedButton"] == "true"
        assert found["column"] == found["slot"], found
        assert found["scroll"][0] > found["scroll"][1] + 500, "the column scrolls inside itself"
        assert found["squeezed"] == 0, "no block is squeezed to fit"
        assert found["pressed"] is True, "a press over the panel reaches the column"
        assert abs(found["results"] - found["row"]) <= 1, "the gallery has the row's width"
        assert_spaced(measure(page))

        # Focus as well: the column is inside focus's own layer now, and is
        # still drawn over the panel's placeholder and still takes a press.
        page.evaluate("forgeAssistant.focus.enter('tab_txt2img', forgeAssistant.shell.host)")
        settle(page)
        focused = page.evaluate(DOCKED)
        assert focused["column"] == focused["slot"] and focused["pressed"] is True, focused

        page.evaluate("forgeAssistant.focus.exit()")
        page.click(".forge-assistant-settings")
        settle(page)
        back = page.evaluate("""() => {
            const column = document.getElementById("txt2img_settings");
            const results = document.getElementById("txt2img_results");
            return {docked: column.classList.contains("forge-assistant-docked-column"),
                    position: getComputedStyle(column).position,
                    beside: column.getBoundingClientRect().right
                        <= results.getBoundingClientRect().left,
                    inline: column.getAttribute("style")};
        }""")
        assert back == {"docked": False, "position": "static", "beside": True,
                        "inline": "min-width: min(320px, 100%);"}, back
    finally:
        page.close()


SWITCH = """(to) => {
    for (const id of ["tab_txt2img", "tab_img2img"]) {
        const on = id === to;
        document.getElementById(id).style.display = on ? "block" : "none";
        const button = document.getElementById(id + "-button");
        button.classList.toggle("selected", on);
        button.setAttribute("aria-selected", String(on));
    }
}"""

WHERE = """() => {
    const column = document.getElementById("txt2img_settings");
    const slot = document.querySelector(".forge-assistant-dock");
    const box = (node) => { const r = node.getBoundingClientRect();
                            return [Math.round(r.left), Math.round(r.top)]; };
    return {docked: column.classList.contains("forge-assistant-docked-column"),
            shown: getComputedStyle(column).visibility === "visible",
            button: !document.querySelector(".forge-assistant-settings").hidden,
            column: box(column), slot: box(slot)};
}"""


def test_the_docked_column_follows_the_panel_and_the_workspace(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.click(".forge-assistant-settings")
        settle(page)

        # Dragged by its header, the panel carries the column with it, frame
        # by frame and not only where it is let go.
        grip = page.evaluate("(() => { const r = document.querySelector('.forge-assistant-grip')"
                             ".getBoundingClientRect(); return [r.left + r.width / 2,"
                             " r.top + r.height / 2]; })()")
        start = page.evaluate(WHERE)
        page.mouse.move(*grip)
        page.mouse.down()
        page.mouse.move(grip[0] - 500, grip[1] + 30, steps=6)
        moving = page.evaluate(WHERE)
        page.mouse.up()
        settle(page)
        assert moving["column"] == moving["slot"], moving
        assert moving["column"][0] < start["column"][0] - 400

        # Another workspace: the button goes and the column is held out of
        # sight -- not given back to its page; back on Txt2Img, it shows in
        # the panel again.
        page.evaluate(SWITCH, "tab_img2img")
        page.wait_for_function("document.querySelector('.forge-assistant-settings').hidden")
        settle(page)
        away = page.evaluate(WHERE)
        assert away["docked"] is True and away["shown"] is False, away
        page.evaluate(SWITCH, "tab_txt2img")
        page.wait_for_function("!document.querySelector('.forge-assistant-settings').hidden")
        settle(page)
        back = page.evaluate(WHERE)
        assert back["shown"] is True and back["column"] == back["slot"], back
    finally:
        page.close()


def test_a_drag_moves_the_panel_by_transform_and_the_docked_column_with_it(browser):
    """A box moved by `left` and `top` is laid out and painted again on every
    move -- in Gecko the whole panel, every frame. Dragged, the panel is moved
    by a transform on a layer of its own, the docked column by the same one
    (`Dock.shift`), and where the panel is let go both are placed once, as
    positions, with nothing of the drag left on either."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.click(".forge-assistant-settings")
        settle(page)
        grip = page.evaluate("(() => { const r = document.querySelector('.forge-assistant-grip')"
                             ".getBoundingClientRect(); return [r.left + r.width / 2,"
                             " r.top + r.height / 2]; })()")
        inline = """() => {
            const panel = document.getElementById("forge-assistant-panel");
            const column = document.getElementById("txt2img_settings");
            return {panel: [panel.style.transform, panel.style.willChange, panel.style.left, panel.style.top],
                    column: [column.style.transform, column.style.getPropertyPriority("transform"),
                             column.style.willChange]};
        }"""
        rest = page.evaluate(inline)
        start = page.evaluate(WHERE)
        page.mouse.move(*grip)
        page.mouse.down()
        # Up and to the left, inside the window: a move past an edge cuts the
        # panel and places the column instead (the intelligent drag, below).
        page.mouse.move(grip[0] - 300, grip[1] - 40, steps=6)
        moving = page.evaluate(inline)
        where = page.evaluate(WHERE)
        page.mouse.up()
        settle(page)
        after = page.evaluate(inline)
        landed = page.evaluate(WHERE)

        assert moving["panel"][0] == "translate(-300px, -40px)" and moving["panel"][1] == "transform", moving
        assert moving["panel"][2:] == rest["panel"][2:], "the position is not written under a drag"
        assert moving["column"] == ["translate(-300px, -40px)", "important", "transform"], moving
        assert where["column"] == where["slot"], where
        assert where["column"][0] == start["column"][0] - 300 and where["column"][1] == start["column"][1] - 40
        assert after["panel"][:2] == ["", ""] and after["column"] == ["", "", ""], after
        assert after["panel"][2:] != rest["panel"][2:], "let go, the position is written once"
        assert landed["column"] == landed["slot"] and landed["column"][0] < start["column"][0] - 250, landed
    finally:
        page.close()


# -- the dock's cost ---------------------------------------------------------- #

ADD_BOXES = """(n) => {
    const column = document.getElementById("txt2img_settings");
    for (let i = 0; i < n; i += 1) {
        const block = document.createElement("div");
        block.className = "block";
        const area = document.createElement("textarea");
        area.value = "line\\nline\\nline";
        block.appendChild(area);
        column.appendChild(block);
    }
}"""

COUNT_FITS = """() => {
    const guard = forgeAssistant.dock.guard;
    window.fits = 0;
    const real = guard.fitAll;
    guard.fitAll = function () { window.fits += 1; return real.apply(this, arguments); };
}"""


def docked_with_boxes(browser, boxes: int = 24):
    """Txt2Img with `boxes` text boxes in its settings column, the panel open
    and the column docked in it."""
    page = open_page(browser, 1600, 900)
    page.evaluate(ADD_BOXES, boxes)
    page.evaluate("forgeAssistant.shell.open()")
    settle(page)
    page.click(".forge-assistant-settings")
    settle(page)
    return page


def layouts(cdp) -> int:
    return int(next(metric["value"] for metric in cdp.send("Performance.getMetrics")["metrics"]
                    if metric["name"] == "LayoutCount"))


def test_moving_the_docked_panel_measures_no_text_box_and_lays_nothing_out(browser):
    """Measured on the user's Txt2Img before this: 85 layouts for one move of
    the docked panel, about 30 ms a frame, because every move placed the
    column again and its guard -- which refits every text box when Gradio
    restyles one -- took the dock's own writes for Gradio's. A move now
    shifts the column by a transform the guard is told to forget: no box is
    measured, and nothing is laid out."""
    page = docked_with_boxes(browser)
    try:
        page.evaluate(COUNT_FITS)
        cdp = page.context.new_cdp_session(page)
        cdp.send("Performance.enable")
        grip = page.evaluate("(() => { const r = document.querySelector('.forge-assistant-grip')"
                             ".getBoundingClientRect(); return [r.left + r.width / 2,"
                             " r.top + r.height / 2]; })()")
        page.mouse.move(*grip)
        page.mouse.down()
        page.mouse.move(grip[0] - 6, grip[1] - 6)
        settle(page, 2)
        before = layouts(cdp)
        # Inside the window: up and to the left (a move past an edge cuts the
        # panel, which is a layout by design: the intelligent drag, below).
        for step in range(1, 31):
            page.mouse.move(grip[0] - 6 - 8 * step, grip[1] - 6 - 3 * step)
            page.wait_for_timeout(16)
        settle(page, 2)
        during = layouts(cdp) - before
        page.mouse.up()
        settle(page)
        cdp.detach()

        assert page.evaluate("window.fits") == 0, "no text box measured for a move"
        assert during <= 2, during
    finally:
        page.close()


def test_placing_the_docked_column_again_measures_no_text_box_until_its_width_changes(browser):
    """`place` is also what every placement of the panel calls -- a resize, a
    menu, a view -- and the guard hears none of those either. A narrower or
    wider slot rewraps every box, and that one refits, once."""
    page = docked_with_boxes(browser)
    try:
        frame = ("await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));")
        page.evaluate("async () => { forgeAssistant.dock.place({left: 100, top: 60, width: 340, height: 600}); "
                      + frame + " }")
        page.evaluate(COUNT_FITS)
        page.evaluate("async () => { for (let i = 0; i < 12; i += 1) { forgeAssistant.dock.place("
                      "{left: 100 + i, top: 60 + i, width: 340, height: 600}); " + frame + " } }")
        assert page.evaluate("window.fits") == 0, "twelve placements, nothing measured"
        page.evaluate("async () => { forgeAssistant.dock.place({left: 100, top: 60, width: 300, height: 600}); "
                      + frame + " }")
        assert page.evaluate("window.fits") == 1, "a new width refits, once"
        heights = page.evaluate("[...document.querySelectorAll('#txt2img_settings textarea')]"
                                ".map((area) => area.style.height)")
        assert heights and all(height.endswith("px") for height in heights), heights
    finally:
        page.close()


def test_fitting_every_box_lays_the_column_out_a_few_times_not_once_per_box(browser):
    """Fitted one by one, each box's measure came after the box before it was
    written, and the column was laid out again for every box. Fitted at once
    -- all set to measure, all measured, all written -- it is laid out a
    handful of times however many boxes there are."""
    page = docked_with_boxes(browser, 24)
    try:
        cdp = page.context.new_cdp_session(page)
        cdp.send("Performance.enable")
        page.evaluate("document.querySelectorAll('#txt2img_settings textarea')"
                      ".forEach((area) => { area.value += '\\nmore'; })")
        before = layouts(cdp)
        page.evaluate("forgeAssistant.dock.guard.fitAll()")
        cost = layouts(cdp) - before
        cdp.detach()
        heights = page.evaluate("[...document.querySelectorAll('#txt2img_settings textarea')]"
                                ".map((area) => [area.style.height, area.scrollHeight, area.clientHeight])")

        assert cost <= 6, cost
        assert len(heights) == 25 and all(entry[1] <= entry[2] + 1 for entry in heights), heights
    finally:
        page.close()


def test_a_page_that_keeps_updating_while_idle_is_written_to_the_journal_once(browser):
    """The quiet-page watch, on a page with Forge's after-update hook: a
    child list inside the app element changed on every run -- what the
    theme's header and the spatial canvas each did -- is counted by the
    node it changed, and once the runs go on with nothing pressed, one
    account goes to the journal naming it. Once: the next runs write
    nothing."""
    page = open_page(browser)
    journalled = []

    def take(route):
        journalled.append(json.loads(route.request.post_data))
        route.fulfill(status=200, content_type="application/json", body='{"ok": true}')
    page.route(JOURNAL, take)
    try:
        assert page.evaluate("!!forgeAssistant.shell.churn") is True
        bursts = """async (n) => {
            const column = document.getElementById("txt2img_settings");
            for (let i = 0; i < n; i += 1) {
                const node = document.createElement("div");
                column.appendChild(node);
                column.removeChild(node);
                await new Promise((done) => setTimeout(done, 0));
                afterUpdate.forEach((fn) => fn());
            }
        }"""
        page.evaluate("forgeAssistant.shell.churn.lastInput = Date.now() - 5000")
        page.evaluate(bursts, 25)
        page.wait_for_function("forgeAssistant.shell.churn.reported === true")
        settle(page)
        page.evaluate(bursts, 10)
        settle(page)

        assert len(journalled) == 1, journalled
        entry = journalled[0]
        assert entry["kind"] == "churn" and entry["runs"] >= 20, entry
        assert entry["targets"][0]["node"] == "div#txt2img_settings.column", entry
        assert entry["targets"][0]["count"] >= 40, "an append and a removal, each burst"
        assert entry["quiet"] >= 5
    finally:
        page.close()


def press_three_times(page, selector) -> None:
    """Three presses, and the window after them: with focus on, three turn it
    off only once the window has passed, since a fourth would mean Super
    Focused (docs/22 §3.40)."""
    box = page.evaluate("(s) => { const r = document.querySelector(s).getBoundingClientRect();"
                        " return [r.left + r.width / 2, r.top + r.height / 2]; }", selector)
    for _ in range(3):
        page.mouse.click(*box)
        page.wait_for_timeout(60)
    page.wait_for_timeout(400)
    settle(page, 4)


ROW = """() => {
    const column = document.getElementById("txt2img_settings");
    const results = document.getElementById("txt2img_results");
    return {docked: column.classList.contains("forge-assistant-docked-column"),
            shown: getComputedStyle(column).visibility === "visible",
            full: Math.abs(results.getBoundingClientRect().width
                           - results.parentElement.getBoundingClientRect().width) <= 1,
            beside: column.getBoundingClientRect().right
                <= results.getBoundingClientRect().left + 1,
            focus: forgeAssistant.focus.isActive(),
            open: forgeAssistant.shell.state.panelOpen};
}"""


def test_the_docked_column_stays_out_of_the_page_until_chat_or_the_tab_bar(browser):
    """Reported: the gallery "returns to the left column when i exit focus
    mode. if i exit focus mode with the column enabled inside the flyout menu,
    it should remain hidden when focus mode exit. the only way to get it back
    is open the fly out and switch to conversation or tab mode"."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.click(".forge-assistant-settings")
        settle(page)
        # Focus, from the header; the panel put away for the whole gallery;
        # focus ended from the launcher.
        press_three_times(page, ".forge-assistant-grip")
        assert page.evaluate(ROW)["focus"] is True
        # Put away by one tap on the header's space (the ✕ is gone while a tap
        # outside closes it), once the window for a second tap has passed.
        page.mouse.click(*centre_of(page, ".forge-assistant-grip"))
        page.wait_for_timeout(400)
        settle(page)
        closed = page.evaluate(ROW)
        assert closed["docked"] is True and closed["shown"] is False, closed
        assert closed["full"] is True, "the gallery keeps the row"
        press_three_times(page, ".forge-assistant-launcher")
        left = page.evaluate(ROW)
        assert left["focus"] is False and left["open"] is False, left
        assert left["docked"] is True and left["shown"] is False, left
        assert left["full"] is True, left
        assert_spaced(measure(page))

        # Opened, it is in the panel again.
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        opened = page.evaluate(WHERE)
        assert opened["shown"] is True and opened["column"] == opened["slot"], opened

        # Chat is a way back: the column is in its page beside the gallery.
        page.click(".forge-assistant-chat")
        settle(page)
        back = page.evaluate(ROW)
        assert back["docked"] is False and back["beside"] is True and back["full"] is False, back
    finally:
        page.close()


# -- the docked view's height ------------------------------------------------- #

def test_the_docked_view_is_as_tall_as_the_conversation_at_its_fullest(browser):
    """Asked for: "maintain the same height restriction as the fly out menu in
    conversation mode. It should not go to the top and bottom of the page ...
    the entire column's worth of content should be available still. Just need
    to scroll it." """
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        # The conversation at its fullest: the transcript as tall as the
        # stylesheet lets it be.
        chat = page.evaluate("""() => {
            const transcript = document.querySelector(".forge-assistant-transcript");
            transcript.style.height = getComputedStyle(transcript).maxHeight;
            const height = document.getElementById("forge-assistant-panel").offsetHeight;
            transcript.style.height = "";
            return height;
        }""")
        page.click(".forge-assistant-settings")
        settle(page)
        docked = page.evaluate("""() => {
            const panel = document.getElementById("forge-assistant-panel");
            const column = document.getElementById("txt2img_settings");
            const slot = document.querySelector(".forge-assistant-dock");
            const box = (node) => { const r = node.getBoundingClientRect();
                                    return [Math.round(r.left), Math.round(r.top),
                                            Math.round(r.width), Math.round(r.height)]; };
            column.scrollTop = column.scrollHeight;
            return {panel: panel.offsetHeight, column: box(column), slot: box(slot),
                    scroll: [column.scrollHeight, column.clientHeight],
                    reached: Math.round(column.scrollTop + column.clientHeight)
                        >= column.scrollHeight - 1,
                    last: column.lastElementChild.getBoundingClientRect().bottom
                        <= column.getBoundingClientRect().bottom + 1};
        }""")
        assert abs(docked["panel"] - chat) <= 1, (docked, chat)
        assert docked["panel"] < 900 / 2, "not the window's height"
        assert docked["column"] == docked["slot"], docked
        assert docked["scroll"][0] > docked["scroll"][1] * 3, "the column scrolls"
        assert docked["reached"] and docked["last"], "all of it can be scrolled to"
    finally:
        page.close()


# -- a phone ------------------------------------------------------------------- #

PHONE = {"width": 390, "height": 844}


def open_phone(browser, free_float: bool):
    context = browser.new_context(viewport=PHONE, is_mobile=True, has_touch=True,
                                  device_scale_factor=2)
    page = context.new_page()
    html = page_html()
    page.route(ORIGIN + "/**", lambda route: _answer(route, html))
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell)")
    page.evaluate("(on) => forgeAssistant.shell.setFreeFloat(on)", free_float)
    page.evaluate("forgeAssistant.shell.open()")
    settle(page)
    return context, page


def touch_drag(page, start, end, steps: int = 8) -> None:
    """A finger, through the browser's own touch input rather than a mouse
    standing in for one, at a hand's pace: a frame between moves and a rest
    before it lifts. Moves sent all at once are a flick to the browser, and
    the tap after a flick is the one that stops it, which the browser keeps
    for itself -- a test's artefact, not a page's behaviour."""
    cdp = page.context.new_cdp_session(page)
    cdp.send("Input.dispatchTouchEvent",
             {"type": "touchStart", "touchPoints": [{"x": start[0], "y": start[1]}]})
    for step in range(1, steps + 1):
        x = start[0] + (end[0] - start[0]) * step / steps
        y = start[1] + (end[1] - start[1]) * step / steps
        page.wait_for_timeout(16)
        cdp.send("Input.dispatchTouchEvent",
                 {"type": "touchMove", "touchPoints": [{"x": x, "y": y}]})
    page.wait_for_timeout(120)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    cdp.detach()


PANEL_BOX = """() => {
    const panel = document.getElementById("forge-assistant-panel");
    const r = panel.getBoundingClientRect();
    const grip = document.querySelector(".forge-assistant-grip").getBoundingClientRect();
    return {left: r.left, top: r.top, right: r.right, bottom: r.bottom, height: r.height,
            sheet: panel.classList.contains("forge-assistant-sheet"),
            modal: panel.getAttribute("aria-modal"), role: panel.getAttribute("role"),
            grip: [grip.left + grip.width / 2, grip.top + grip.height / 2],
            at: forgeAssistant.shell.state.panelAt,
            inner: [innerWidth, innerHeight]};
}"""


def test_on_a_phone_free_float_floats_and_stays_where_it_is_put(browser):
    """Reported: "on mobile, the fly-out menu is docking instead of being able
    to move anywhere in free float"."""
    context, page = open_phone(browser, free_float=True)
    try:
        before = page.evaluate(PANEL_BOX)
        assert before["sheet"] is False and before["modal"] is None, before
        assert before["role"] == "complementary"
        assert before["left"] >= 16 - 1 and before["right"] <= PHONE["width"] - 16 + 1, before

        # Up the screen by a finger on the header, and let go.
        grip = before["grip"]
        touch_drag(page, grip, (grip[0], grip[1] - 300))
        settle(page)
        after = page.evaluate(PANEL_BOX)
        assert after["sheet"] is False, after
        assert abs(after["top"] - (before["top"] - 300)) <= 1, (before, after)
        assert after["at"] is not None

        # And down again, part way: where it is let go is where it stays.
        grip = after["grip"]
        touch_drag(page, grip, (grip[0], grip[1] + 120))
        settle(page)
        again = page.evaluate(PANEL_BOX)
        assert abs(again["top"] - (after["top"] + 120)) <= 1, (after, again)

        # Reopened, it comes back where it was put.
        page.evaluate("forgeAssistant.shell.close()")
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        reopened = page.evaluate(PANEL_BOX)
        assert abs(reopened["top"] - again["top"]) <= 1, (again, reopened)
    finally:
        context.close()


def keyboard(page, scale: float) -> None:
    """Less of the page showing than the layout has: what the keyboard coming
    up does on a phone, where only the visible viewport shrinks and the
    stylesheet's `100vh` stays the whole screen. Pinch zoom is the same shrink
    of the visible viewport, and the one a browser can be asked for."""
    cdp = page.context.new_cdp_session(page)
    cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": scale})
    cdp.detach()
    settle(page, 4)


VISIBLE = """() => {
    const view = window.visualViewport;
    const box = (selector) => { const r = document.querySelector(selector).getBoundingClientRect();
                                return {top: r.top, bottom: r.bottom}; };
    return {top: view.offsetTop, bottom: view.offsetTop + view.height,
            panel: box("#forge-assistant-panel"), composer: box(".forge-assistant-composer")};
}"""


def test_zoomed_out_the_fill_is_no_taller_than_the_window(browser):
    """A phone's browser lets a page wider than the window be zoomed out to
    the page, and the visible viewport is then taller than the window in CSS
    pixels. The fill followed it: a gallery filled to the zoomed-out glass
    was taller than the screen once the zoom came back, and the Model Chain
    theme's one scroller grew its row to match (the user's phone, 2026-10-17).
    The visible viewport is what the fill measures -- a keyboard shrinks it
    -- but never more of it than the window holds at rest."""
    context = browser.new_context(viewport={"width": 720, "height": 870}, is_mobile=True,
                                  has_touch=True, device_scale_factor=2)
    page = context.new_page()
    html = page_html()
    page.route(ORIGIN + "/**", lambda route: _answer(route, html))
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell)")
    settle(page, 8)
    # A stray wide box of somebody's widens the page, and with it the layout
    # viewport: the page can be zoomed out to it.
    page.evaluate("() => { const stray = document.createElement('div'); "
                  "stray.style.cssText = 'position: absolute; left: 0; top: 0; width: 1500px; height: 1px'; "
                  "document.body.appendChild(stray); }")
    settle(page, 8)
    rest = page.evaluate("forgeAssistant.fill.explain()[0]")
    assert rest["reason"] == "" and rest["height"] > 0, rest
    cdp = context.new_cdp_session(page)
    cdp.send("Emulation.setPageScaleFactor", {"pageScaleFactor": 0.5})
    cdp.detach()
    settle(page, 8)
    assert page.evaluate("window.visualViewport.height") > 870, "the zoomed-out glass, taller than the window"
    zoomed = page.evaluate("forgeAssistant.fill.explain()[0]")
    assert zoomed["height"] == rest["height"], (rest, zoomed)
    page.close()
    context.close()


def test_on_a_phone_a_floating_panel_fits_what_shows(browser):
    """The keyboard coming up leaves less of the window showing; a floating
    panel taller than that ran under the keyboard, composer and all."""
    context, page = open_phone(browser, free_float=True)
    try:
        grip = page.evaluate(PANEL_BOX)["grip"]
        # Low on the window and whole: a panel let go past the bottom is kept
        # cut (docs/22 §3.43), and the send box's rounded field of 2026-12-07
        # is four pixels taller, which put this panel's bottom past the margin
        # by a drag to 700.
        touch_drag(page, grip, (grip[0], 690))
        settle(page)
        assert page.evaluate("forgeAssistant.shell.state.fitHeight") is None, "let go whole"
        keyboard(page, 2.2)
        found = page.evaluate(VISIBLE)
        assert found["bottom"] - found["top"] < 400, found
        assert found["panel"]["top"] >= found["top"] + 16 - 1, found
        assert found["panel"]["bottom"] <= found["bottom"] - 16 + 1, found
        assert found["composer"]["bottom"] > found["composer"]["top"], "the composer is drawn"
        assert found["composer"]["bottom"] <= found["bottom"] - 16 + 1, found

        # Docked, the column's height is what gives way, and the column is
        # still drawn over the panel's placeholder, inside what shows.
        page.evaluate("forgeAssistant.shell.toggleDock()")
        settle(page, 4)
        docked = page.evaluate(VISIBLE)
        where = page.evaluate(WHERE)
        column = page.evaluate("document.getElementById('txt2img_settings')"
                               ".getBoundingClientRect().bottom")
        assert docked["panel"]["bottom"] <= docked["bottom"] - 16 + 1, docked
        assert where["column"] == where["slot"], where
        assert column <= docked["bottom"] - 16 + 1, (column, docked)
    finally:
        context.close()


def test_on_a_phone_without_free_float_the_panel_is_still_a_sheet(browser):
    context, page = open_phone(browser, free_float=False)
    try:
        found = page.evaluate(PANEL_BOX)
        assert found["sheet"] is True and found["modal"] == "true", found
        assert found["left"] == 0 and found["right"] == PHONE["width"]
    finally:
        context.close()


def test_on_a_phone_the_settings_column_docks_in_a_floating_panel(browser):
    context, page = open_phone(browser, free_float=True)
    try:
        # Put mid-screen first: docking makes the panel taller, and its header
        # -- with the button just pressed in it -- stays where it was put.
        grip = page.evaluate(PANEL_BOX)["grip"]
        touch_drag(page, grip, (grip[0], 200))
        settle(page)
        put = page.evaluate(PANEL_BOX)
        page.tap(".forge-assistant-settings")
        settle(page)
        docked = page.evaluate(PANEL_BOX)
        assert docked["height"] > put["height"] + 100, (put, docked)
        assert abs(docked["top"] - put["top"]) <= 1, (put, docked)
        page.tap(".forge-assistant-chat")
        settle(page)
        back = page.evaluate(PANEL_BOX)
        assert abs(back["top"] - put["top"]) <= 1, (put, back)
        page.tap(".forge-assistant-settings")
        settle(page)
        found = page.evaluate(DOCKED)
        assert found["pressedButton"] == "true"
        assert found["column"] == found["slot"], found
        assert found["scroll"][0] > found["scroll"][1], "the column scrolls"
        assert found["pressed"] is True
        grip = page.evaluate(PANEL_BOX)["grip"]
        touch_drag(page, grip, (grip[0], grip[1] + 150))
        settle(page)
        moved = page.evaluate(WHERE)
        assert moved["column"] == moved["slot"], moved
    finally:
        context.close()


# The guard: docked, a field takes a drag only once a tap has engaged it.

FIELDS = """() => {
    const column = document.getElementById("txt2img_settings");
    const html = `
      <div class="block gradio-slider" id="t_slider" style="height: auto">
        <label for="t_number">Steps</label>
        <input id="t_number" type="number" value="20">
        <input id="t_range" type="range" min="0" max="100" value="20"
               style="display: block; width: 90%">
      </div>
      <div class="block gradio-dropdown" id="t_drop" style="height: auto">
        <input id="t_choice" value="Euler">
      </div>
      <div class="block gradio-textbox" id="t_text" style="height: auto">
        <label>Literal</label>
        <textarea id="t_area" rows="3">${"line\\n".repeat(40)}</textarea>
      </div>`;
    column.insertAdjacentHTML("afterbegin", html);
    column.scrollTop = 0;
}"""

HIT = """(id) => {
    // The middle of what shows of it: a docked text box is as tall as its
    // text, and may run past the column's bottom.
    const node = document.getElementById(id);
    const r = node.getBoundingClientRect();
    const column = document.getElementById("txt2img_settings").getBoundingClientRect();
    const top = Math.max(r.top, column.top, 0);
    const bottom = Math.min(r.bottom, column.bottom, innerHeight);
    const x = r.left + r.width / 2, y = (top + bottom) / 2;
    const hit = document.elementFromPoint(x, y);
    return {self: hit === node, inBlock: !!hit && !!node.closest(".block").contains(hit),
            centre: [x, y]};
}"""

STATE = """() => {
    const engaged = [...document.querySelectorAll(".forge-assistant-engaged")].map((n) => n.id);
    const column = document.getElementById("txt2img_settings");
    const slider = document.getElementById("t_slider");
    return {engaged, active: document.activeElement && document.activeElement.id,
            guarded: column.classList.contains("forge-assistant-guarded"),
            range: document.getElementById("t_range").value,
            area: document.getElementById("t_area").scrollTop,
            column: column.scrollTop,
            outline: getComputedStyle(slider).outlineStyle + " "
                + getComputedStyle(slider).outlineWidth};
}"""


FULL = """() => {
    const area = document.getElementById("t_area");
    return {scrollHeight: area.scrollHeight, clientHeight: area.clientHeight};
}"""

# Which line the caret is on, and which line is under (x, y).
CARET = """([x, y]) => {
    const area = document.getElementById("t_area");
    const r = area.getBoundingClientRect();
    const cs = getComputedStyle(area);
    const lines = area.value.split("\\n").length;
    const inner = area.scrollHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    const lineHeight = inner / lines;
    const under = Math.floor((y - r.top - parseFloat(cs.borderTopWidth)
                              - parseFloat(cs.paddingTop)) / lineHeight);
    const line = area.value.slice(0, area.selectionStart).split("\\n").length - 1;
    return {line, under, selection: area.selectionStart};
}"""


def docked_with_fields(page):
    page.evaluate("forgeAssistant.shell.open()")
    settle(page)
    page.click(".forge-assistant-settings")
    settle(page)
    page.evaluate(FIELDS)
    settle(page)


def test_a_docked_field_takes_no_press_until_a_tap_engages_it(browser):
    page = open_page(browser, 1600, 900)
    try:
        docked_with_fields(page)
        state = page.evaluate(STATE)
        assert state["guarded"] is True and state["engaged"] == [], state

        # Nothing engaged: the slider, its number and the text box give their
        # presses to their blocks; a dropdown keeps its own.
        for name in ("t_range", "t_number", "t_area"):
            hit = page.evaluate(HIT, name)
            assert hit["self"] is False and hit["inBlock"] is True, (name, hit)
        assert page.evaluate(HIT, "t_choice")["self"] is True

        # A drag across the slider moves nothing.
        x, y = page.evaluate(HIT, "t_range")["centre"]
        page.mouse.move(x - 100, y)
        page.mouse.down()
        page.mouse.move(x + 150, y, steps=6)
        page.mouse.up()
        assert page.evaluate(STATE)["range"] == "20"

        # The text box shows all of its text: nothing in it to scroll.
        full = page.evaluate(FULL)
        assert full["scrollHeight"] <= full["clientHeight"] + 1, full
        assert full["clientHeight"] > 400, full

        # The wheel over the text box scrolls the column, not the text.
        x, y = page.evaluate(HIT, "t_area")["centre"]
        page.mouse.move(x, y)
        page.mouse.wheel(0, 120)
        settle(page, 6)
        page.wait_for_timeout(200)
        scrolled = page.evaluate(STATE)
        assert scrolled["area"] == 0 and scrolled["column"] > 0, scrolled
        page.evaluate("document.getElementById('txt2img_settings').scrollTop = 0")
        settle(page)

        # A tap engages the slider: outlined, its presses back, and a drag
        # now slides it. No keyboard: the track was tapped, not the number.
        x, y = page.evaluate(HIT, "t_range")["centre"]
        page.mouse.click(x, y)
        engaged = page.evaluate(STATE)
        assert engaged["engaged"] == ["t_slider"], engaged
        assert engaged["outline"] == "solid 2px", engaged
        assert engaged["active"] != "t_number", engaged
        assert page.evaluate(HIT, "t_range")["self"] is True
        page.mouse.move(x - 100, y)
        page.mouse.down()
        page.mouse.move(x + 150, y, steps=6)
        page.mouse.up()
        assert page.evaluate(STATE)["range"] != "20"

        # A tap on the text box moves the engagement there and focuses it with
        # the caret on the line that was tapped -- and the column stays where
        # it was, so what was on screen is still on screen.
        page.evaluate("document.getElementById('txt2img_settings').scrollTop = 120")
        settle(page)
        x, y = page.evaluate(HIT, "t_area")["centre"]
        page.mouse.click(x, y)
        typed = page.evaluate(STATE)
        assert typed["engaged"] == ["t_text"] and typed["active"] == "t_area", typed
        assert typed["column"] == 120, "engaging a text box does not scroll the column"
        caret = page.evaluate(CARET, [x, y])
        assert caret["line"] > 0 and abs(caret["line"] - caret["under"]) <= 1, caret
        page.keyboard.type("!")
        settle(page)
        after = page.evaluate(STATE)
        assert after["column"] == 120, "typing does not scroll the column either"

        # More lines grow the box rather than scrolling inside it.
        page.keyboard.type("\n\n\n\n\n")
        settle(page)
        grown = page.evaluate(FULL)
        assert grown["clientHeight"] > full["clientHeight"], (full, grown)
        assert grown["scrollHeight"] <= grown["clientHeight"] + 1, grown

        # Nothing but the reader lets it go: a script pressing a button
        # elsewhere on the page, and the panel being placed again with its
        # slot empty for a moment, leave it engaged and focused.
        page.evaluate("""() => {
            const button = document.createElement("button");
            document.body.appendChild(button);
            button.click();
            forgeAssistant.dock.place({left: 0, top: 0, width: 0, height: 0});
        }""")
        page.evaluate("forgeAssistant.shell.syncDock()")
        settle(page)
        kept = page.evaluate(STATE)
        assert kept["engaged"] == ["t_text"] and kept["active"] == "t_area", kept

        # A tap outside it lets go, and takes the keyboard with it.
        page.mouse.click(*page.evaluate(HIT, "setting_3")["centre"])
        released = page.evaluate(STATE)
        assert released["engaged"] == [] and released["active"] != "t_area", released

        # Escape lets go too.
        page.mouse.click(*page.evaluate(HIT, "t_area")["centre"])
        assert page.evaluate(STATE)["engaged"] == ["t_text"]
        page.keyboard.press("Escape")
        assert page.evaluate(STATE)["engaged"] == []

        # Back in the page, the fields are ordinary fields, with the heights
        # they had.
        page.click(".forge-assistant-settings")
        settle(page)
        back = page.evaluate(STATE)
        assert back["guarded"] is False, back
        assert page.evaluate(HIT, "t_range")["self"] is True
        assert page.evaluate("document.getElementById('t_area').style.height") == ""
    finally:
        page.close()


def test_on_a_phone_a_drag_on_a_docked_text_box_scrolls_the_column(browser):
    context, page = open_phone(browser, free_float=False)
    try:
        page.tap(".forge-assistant-settings")
        settle(page)
        page.evaluate(FIELDS)
        settle(page)
        x, y = page.evaluate(HIT, "t_area")["centre"]
        touch_drag(page, (x, y), (x, y - 120))
        settle(page, 4)
        dragged = page.evaluate(STATE)
        assert dragged["area"] == 0 and dragged["column"] > 40, dragged

        page.evaluate("document.getElementById('txt2img_settings').scrollTop = 0")
        settle(page)
        x, y = page.evaluate(HIT, "t_area")["centre"]
        page.touchscreen.tap(x, y)
        settle(page)
        tapped = page.evaluate(STATE)
        assert tapped["engaged"] == ["t_text"] and tapped["active"] == "t_area", tapped
    finally:
        context.close()


# -- a drag takes only the handle --------------------------------------------- #
#
# Reported: "sometimes when I drag it, it drags the whole page instead of just
# dragging the fly out menu button or the fly out menu itself ... If I drag the
# fly out menu or its button, only that should move." Left to the browser, a
# press on the header's text begins a selection that grows across the page as
# the hand moves; a press inside a selection that already holds the handle
# begins a native drag of it, the whole page as a ghost under the cursor with
# the panel going nowhere; and a finger on a handle whose `touch-action` a
# host's stylesheet took pans the page. `startDrag` cancels the press, the
# handles are nothing the browser may select or drag, and `blockPan` cancels
# the page's pan on every move of a live drag.

HANDLES = """() => {
    const style = (node) => getComputedStyle(node);
    const launcher = document.getElementById("forge-assistant-launcher");
    const header = document.querySelector(".forge-assistant-header");
    const selection = document.getSelection();
    const grip = document.querySelector(".forge-assistant-grip").getBoundingClientRect();
    const panel = document.getElementById("forge-assistant-panel").getBoundingClientRect();
    const box = launcher.getBoundingClientRect();
    return {select: [style(launcher).userSelect, style(header).userSelect],
            drag: [style(launcher).webkitUserDrag, style(header).webkitUserDrag],
            touch: [style(launcher).touchAction, style(header).touchAction],
            selected: selection ? selection.toString() : null,
            grip: [grip.left + grip.width / 2, grip.top + grip.height / 2],
            panel: [panel.left, panel.top],
            launcher: {centre: [box.left + box.width / 2, box.top + box.height / 2],
                       left: box.left, top: box.top},
            scrollY: window.scrollY, page: document.documentElement.scrollHeight,
            inner: innerHeight, at: forgeAssistant.shell.state.floatAt,
            open: forgeAssistant.shell.state.panelOpen};
}"""


def mouse_drag(page, start, end, steps: int = 10) -> None:
    """A hand's drag, the button still down at the end: what is measured is
    measured during the drag, before anything is let go or snaps."""
    page.mouse.move(*start)
    page.mouse.down()
    for step in range(1, steps + 1):
        page.mouse.move(start[0] + (end[0] - start[0]) * step / steps,
                        start[1] + (end[1] - start[1]) * step / steps)
        page.wait_for_timeout(16)


def moved_by(before, during):
    return [round(during["panel"][0] - before["panel"][0]),
            round(during["panel"][1] - before["panel"][1])]


JOURNAL = ORIGIN + "/model-chain/conversation/v2/journal"


def scripts_writing(written):
    """A console listener that keeps what the page's scripts write. The
    browser's own line for a request the stand-in server answers with a 404
    is not the page writing anything."""
    def heard(message):
        if not message.text.startswith("Failed to load resource"):
            written.append(message.text)
    return heard


def test_a_mouse_drag_by_the_header_moves_the_panel_and_selects_nothing(browser):
    page = open_page(browser)
    # What a drag used to write -- its account on the console, a post to the
    # journal for model_chain.log, a warning on the status line when the page
    # moved under it -- and must not now: "i should not see those drag events
    # anymore".
    written = []
    page.on("console", scripts_writing(written))
    journalled = []

    def take(route):
        journalled.append(json.loads(route.request.post_data))
        route.fulfill(status=200, content_type="application/json", body='{"ok": true}')
    page.route(JOURNAL, take)
    try:
        page.evaluate("forgeAssistant.shell.setFreeFloat(true)")
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        before = page.evaluate(HANDLES)
        # Nothing the browser may select or drag for itself.
        assert before["select"] == ["none", "none"], before
        assert before["drag"] == ["none", "none"], before

        mouse_drag(page, before["grip"], (before["grip"][0] - 400, before["grip"][1] - 300))
        during = page.evaluate(HANDLES)
        page.mouse.up()
        settle(page)
        assert moved_by(before, during) == [-400, -300], (before, during)
        assert during["selected"] == "", during
        after = page.evaluate(HANDLES)
        assert after["selected"] == "" and after["scrollY"] == 0, after

        # A selection that already holds the page is not dragged in the
        # panel's place: the panel moves, and the selection stays what it was.
        page.evaluate("() => { const range = document.createRange(); "
                      "range.selectNodeContents(document.body); "
                      "const selection = getSelection(); "
                      "selection.removeAllRanges(); selection.addRange(range); }")
        held = page.evaluate(HANDLES)
        assert held["selected"], "the page's text is selected"
        mouse_drag(page, held["grip"], (held["grip"][0] + 200, held["grip"][1] - 250))
        moved = page.evaluate(HANDLES)
        page.mouse.up()
        settle(page)
        assert moved_by(held, moved) == [200, -250], (held, moved)

        # A drag the browser would start on a handle of its own accord is
        # refused where it begins.
        started = page.evaluate("() => [document.getElementById('forge-assistant-launcher'), "
                                "document.querySelector('.forge-assistant-header')]"
                                ".map((node) => node.dispatchEvent("
                                "new Event('dragstart', {bubbles: true, cancelable: true})))")
        assert started == [False, False], started

        # A third drag, with the page scrolled under it: the drag that used
        # to put a warning on the status line.
        grip = page.evaluate(HANDLES)["grip"]
        mouse_drag(page, grip, (grip[0] - 100, grip[1] - 100))
        page.evaluate("window.scrollTo(0, 240)")
        page.mouse.up()
        settle(page)
        assert moved_by(moved, page.evaluate(HANDLES)) == [-100, -100]

        # Three drags, and not a word about any of them anywhere.
        page.wait_for_timeout(100)
        assert written == [], "nothing on the console"
        assert journalled == [], "nothing posted for model_chain.log"
        assert page.evaluate("forgeAssistant.shell.told") is None, "nothing on the status line"
        status = page.evaluate("document.querySelector('.forge-assistant-status').textContent")
        assert "drag" not in status.lower(), status
        assert page.evaluate("'lastDrag' in forgeAssistant.shell") is False, "and no account kept"
    finally:
        page.close()


def finger_on_the_launcher(browser, host_rule: str = "", written=None):
    """A phone, the panel closed, the page well taller than the window; a
    finger takes the launcher 200 px up the screen. With `written`, whatever
    the drag writes to the console or posts to the journal is kept there."""
    context, page = open_phone(browser, free_float=True)
    page.evaluate("forgeAssistant.shell.close()")
    settle(page)
    if host_rule:
        page.add_style_tag(content=host_rule)
        settle(page)
    before = page.evaluate(HANDLES)
    assert before["open"] is False and before["page"] > before["inner"] + 400, before
    centre = before["launcher"]["centre"]
    if written is not None:
        page.on("console", scripts_writing(written))

        def take(route):
            written.append("journal: " + (route.request.post_data or ""))
            route.fulfill(status=200, content_type="application/json", body='{"ok": true}')
        page.route(JOURNAL, take)
    touch_drag(page, centre, (centre[0], centre[1] - 200))
    settle(page)
    return context, page, before, page.evaluate(HANDLES)


def test_a_finger_on_the_launcher_moves_it_and_pans_nothing(browser):
    written = []
    context, page, before, after = finger_on_the_launcher(browser, written=written)
    try:
        assert before["touch"] == ["none", "none"], before
        assert abs(after["launcher"]["top"] - (before["launcher"]["top"] - 200)) <= 1, (before, after)
        assert after["at"] is not None, "the drag was the launcher's"
        assert after["scrollY"] == 0, after
        assert written == [], "a finger's drag writes nothing anywhere either"
        assert page.evaluate("'lastDrag' in forgeAssistant.shell") is False
        # The page could have scrolled: a finger on its text does.
        touch_drag(page, (60, 500), (60, 300))
        settle(page)
        assert page.evaluate("window.scrollY") > 100
    finally:
        context.close()


def test_three_taps_on_the_header_still_turn_focus_on(browser):
    """The one time the drag cancelled every press, Chromium delivered a
    finger's click with `detail` 0 -- a keyboard activation to `headerClick`
    -- and the header's taps stopped toggling focus. A finger's press begins
    the drag uncancelled. Three taps, as before the mode cycle of docs/22
    §3.39 made it two, and again since §3.40."""
    context, page = open_phone(browser, free_float=False)
    try:
        assert page.evaluate("forgeAssistant.shell.state.focusEnabled") is False
        grip = page.evaluate(PANEL_BOX)["grip"]
        for _ in range(3):
            page.touchscreen.tap(*grip)
            page.wait_for_timeout(80)
        settle(page)
        assert page.evaluate("forgeAssistant.shell.state.focusEnabled") is True
    finally:
        context.close()


def test_a_finger_on_a_handle_holds_the_pages_scroll_once_it_moves_and_until_it_lifts(browser):
    """From the user's log: a Gecko browser panned the page by the finger's
    travel under every drag, with `touch-action: none` on the handle and every
    touchmove cancelled -- nothing the page says about a touch reaches that
    pan in time. Held at the press, the hold cost the whole visible tab a
    layout when the finger landed and another when it lifted, on every drag,
    in browsers that never pan at all. So the hold waits for the pan: while
    the page stays still under the finger nothing is held; the first scroll
    of the page under the drag holds it -- the scrolling element
    `overflow: hidden` (its gutter kept), the page put back where the press
    found it -- and the page scrolls again the moment the finger lifts."""
    context, page = open_phone(browser, free_float=True)
    try:
        page.evaluate("forgeAssistant.shell.close()")
        settle(page)
        scroller = """() => { const s = getComputedStyle(document.scrollingElement);
                              return [s.overflow, s.scrollbarGutter]; }"""
        assert page.evaluate(scroller)[0] != "hidden"
        centre = page.evaluate(HANDLES)["launcher"]["centre"]
        cdp = page.context.new_cdp_session(page)
        cdp.send("Input.dispatchTouchEvent",
                 {"type": "touchStart", "touchPoints": [{"x": centre[0], "y": centre[1]}]})
        for step in range(1, 5):
            page.wait_for_timeout(16)
            cdp.send("Input.dispatchTouchEvent",
                     {"type": "touchMove", "touchPoints": [{"x": centre[0], "y": centre[1] - 30 * step}]})
        settle(page)
        assert page.evaluate(scroller)[0] != "hidden", "nothing held while the page stays still"
        assert page.evaluate("forgeAssistant.shell.scrollLock") is None

        # The page moves under the finger -- what that compositor does on
        # its own -- and the hold engages at the first scroll.
        page.evaluate("window.scrollBy(0, 48)")
        settle(page, 4)
        held = page.evaluate(scroller)
        assert held == ["hidden", "stable"], held
        assert page.evaluate("window.scrollY") == 0, "put back where the press found it"
        assert page.evaluate("forgeAssistant.shell.scrollLock.map((was) => was.node.nodeName)") == ["HTML"]
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        cdp.detach()
        settle(page)
        assert page.evaluate(scroller)[0] != "hidden"
        assert page.evaluate("forgeAssistant.shell.scrollLock") is None

        # The page scrolls again.
        touch_drag(page, (60, 500), (60, 300))
        settle(page)
        assert page.evaluate("window.scrollY") > 100

        # A drag the page stays still under holds nothing at any point: the
        # root's inline style is watched through the whole of it.
        page.evaluate("""() => {
            window.styled = [];
            new MutationObserver((records) => records.forEach((record) => window.styled.push(
                [record.oldValue || "", document.documentElement.style.overflow])))
                .observe(document.documentElement, {attributes: true, attributeFilter: ["style"],
                                                    attributeOldValue: true});
        }""")
        centre = page.evaluate(HANDLES)["launcher"]["centre"]
        touch_drag(page, centre, (centre[0], centre[1] - 100))
        settle(page)
        assert not any("hidden" in old or "hidden" in now for old, now in page.evaluate("window.styled")), (
            page.evaluate("window.styled"))
    finally:
        context.close()


def test_the_page_stays_still_where_a_host_rule_took_the_handles_touch_action(browser):
    """`touch-action: none` is the browser's own word on it; a reset's
    `button { touch-action: manipulation }`, or anything stronger, takes it
    away. The drag's own move then says it (`blockPan`)."""
    rule = ".forge-assistant-launcher, .forge-assistant-header { touch-action: auto !important }"
    context, page, before, after = finger_on_the_launcher(browser, rule)
    try:
        assert before["touch"] == ["auto", "auto"], before
        assert after["scrollY"] == 0, after
        assert abs(after["launcher"]["top"] - (before["launcher"]["top"] - 200)) <= 1, (before, after)
    finally:
        context.close()


# -- Img2Img's column, the canvas in it, the ▶ and the corner ------------------ #
#
# Asked for: "Let's add the same ability for the image to image tab. I want all
# of the settings from the left panel to appear in the flyout menu, and only the
# generation content from the right panel should remain"; "the conversation view
# to be within a resizable flyout window so that I can resize it"; and "in both
# the text to image and image to image, I would like to have a play button,
# just like I do for WAN2GP, and its function should be to initiate generate".

def switch_to(page, workspace: str, shown: bool) -> None:
    """Show `workspace` as Gradio does, and wait for the panel to hear it:
    the settings button shown or hidden as `shown` says."""
    page.evaluate(SWITCH, workspace)
    page.wait_for_function("(shown) => document.querySelector('.forge-assistant-settings')"
                           ".hidden === !shown", arg=shown)
    settle(page)


DOCKED_IMG2IMG = """() => {
    const box = (node) => { const r = node.getBoundingClientRect();
                            return [Math.round(r.left), Math.round(r.top),
                                    Math.round(r.width), Math.round(r.height)]; };
    const column = document.getElementById("img2img_settings");
    const other = document.getElementById("txt2img_settings");
    const slot = document.querySelector(".forge-assistant-dock");
    const results = document.getElementById("img2img_results");
    return {column: box(column), slot: box(slot),
            docked: column.classList.contains("forge-assistant-docked-column"),
            shown: getComputedStyle(column).visibility === "visible",
            scroll: [column.scrollHeight, column.clientHeight],
            full: Math.abs(results.getBoundingClientRect().width
                           - results.parentElement.getBoundingClientRect().width) <= 1,
            beside: column.getBoundingClientRect().right <= results.getBoundingClientRect().left + 1,
            other: other.classList.contains("forge-assistant-docked-column"),
            pressed: document.querySelector(".forge-assistant-settings").getAttribute("aria-pressed"),
            conversation: !document.getElementById("forge-assistant-conversation").hidden};
}"""


def test_img2imgs_settings_column_docks_in_the_panel_like_txt2imgs(browser):
    page = open_page(browser, 1600, 900, img2img=True)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        switch_to(page, "tab_img2img", True)
        before = page.evaluate(DOCKED_IMG2IMG)
        assert before["docked"] is False and before["beside"] is True, before
        page.click(".forge-assistant-settings")
        settle(page)
        docked = page.evaluate(DOCKED_IMG2IMG)
        assert docked["column"] == docked["slot"], docked
        assert docked["shown"] is True and docked["pressed"] == "true"
        assert docked["scroll"][0] > docked["scroll"][1] + 500, "the column scrolls inside itself"
        assert docked["full"] is True, "the gallery has the row's width"
        assert docked["other"] is False, "Txt2Img's column is its own"

        # On Txt2Img the panel is the conversation -- that tab's state -- and
        # Img2Img's column stays out of its page, out of sight.
        switch_to(page, "tab_txt2img", True)
        away = page.evaluate(DOCKED_IMG2IMG)
        assert away["docked"] is True and away["shown"] is False, away
        assert away["pressed"] == "false" and away["conversation"] is True, away

        # Back on Img2Img it is in the panel again; Chat gives it back.
        switch_to(page, "tab_img2img", True)
        back = page.evaluate(DOCKED_IMG2IMG)
        assert back["shown"] is True and back["column"] == back["slot"], back
        page.click(".forge-assistant-chat")
        settle(page)
        given = page.evaluate(DOCKED_IMG2IMG)
        assert given["docked"] is False and given["beside"] is True and given["full"] is False, given
    finally:
        page.close()


CANVAS_AT = """() => {
    const r = document.getElementById("container_img2img").getBoundingClientRect();
    const column = document.getElementById("img2img_settings");
    return {x: r.left + r.width / 2, y: Math.max(r.top, column.getBoundingClientRect().top) + 60,
            scroll: column.scrollTop, heard: Object.assign({}, window.canvasHeard),
            engaged: document.getElementById("container_img2img")
                .classList.contains("forge-assistant-engaged")};
}"""


def test_a_docked_canvas_lets_the_column_scroll_until_a_tap_engages_it(browser):
    """Forge's canvas takes every drag and the wheel for itself. Docked, a
    wheel over it scrolls the column and the canvas hears nothing; a tap
    engages it (the outline), and from then on it is the canvas's."""
    page = open_page(browser, 1600, 900, img2img=True)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        switch_to(page, "tab_img2img", True)
        page.click(".forge-assistant-settings")
        settle(page)
        at = page.evaluate(CANVAS_AT)
        page.mouse.move(at["x"], at["y"])
        page.mouse.wheel(0, 120)
        settle(page, 6)
        scrolled = page.evaluate(CANVAS_AT)
        assert scrolled["scroll"] > at["scroll"], "the column scrolled"
        assert scrolled["heard"] == {"pointerdown": 0, "wheel": 0, "dragover": 0}, scrolled

        page.mouse.click(scrolled["x"], scrolled["y"])
        settle(page)
        engaged = page.evaluate(CANVAS_AT)
        assert engaged["engaged"] is True, engaged
        page.mouse.move(engaged["x"], engaged["y"])
        page.mouse.wheel(0, 120)
        page.mouse.down()
        page.mouse.up()
        settle(page, 4)
        heard = page.evaluate(CANVAS_AT)
        assert heard["heard"]["wheel"] >= 1 and heard["heard"]["pointerdown"] >= 1, heard
        assert heard["scroll"] == engaged["scroll"], "the engaged canvas's wheel is its own"

        # The compact spatial canvas is engaged by the same rule: guarded it
        # takes no presses, engaged it takes them, and so does what is in it.
        frames = page.evaluate("""() => {
            const column = document.getElementById("img2img_settings");
            const frame = document.createElement("div");
            frame.className = "mc-krea-spatial-compact-frame";
            const inner = document.createElement("div");
            frame.appendChild(inner);
            column.appendChild(frame);
            const read = () => [getComputedStyle(frame).pointerEvents,
                                getComputedStyle(inner).pointerEvents];
            const guarded = read();
            frame.classList.add("forge-assistant-engaged");
            const engaged = read();
            frame.remove();
            return {guarded, engaged};
        }""")
        assert frames == {"guarded": ["none", "none"], "engaged": ["auto", "auto"]}, frames
    finally:
        page.close()


def test_a_picture_dragged_from_the_gallery_lands_on_the_docked_canvas(browser):
    """A guarded canvas takes no presses, and a drop is hit-tested the same
    way; the drag carried over it engages it, so a picture dragged from the
    gallery beside it is dropped on the canvas and not on the block."""
    page = open_page(browser, 1600, 900, img2img=True)
    try:
        page.evaluate("""() => {
            const thumb = document.createElement("img");
            thumb.id = "thumb";
            thumb.draggable = true;
            thumb.width = 80;
            thumb.height = 80;
            thumb.src = "data:image/svg+xml," + encodeURIComponent(
                '<svg xmlns="http://www.w3.org/2000/svg" width="80" height="80">'
                + '<rect width="80" height="80" fill="red"/></svg>');
            document.querySelector("#img2img_gallery .grid-container").appendChild(thumb);
        }""")
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        switch_to(page, "tab_img2img", True)
        page.click(".forge-assistant-settings")
        settle(page)
        start = page.evaluate("(() => { const r = document.getElementById('thumb')"
                              ".getBoundingClientRect(); return [r.left + 40, r.top + 40]; })()")
        at = page.evaluate(CANVAS_AT)
        page.mouse.move(*start)
        page.mouse.down()
        page.mouse.move(start[0] - 50, start[1], steps=4)
        page.mouse.move(at["x"], at["y"], steps=12)
        page.mouse.move(at["x"] + 5, at["y"] + 5, steps=4)
        page.mouse.up()
        settle(page, 4)
        heard = page.evaluate(CANVAS_AT)
        assert heard["engaged"] is True, heard
        assert heard["heard"]["dragover"] >= 1, heard
    finally:
        page.close()


GENERATE = """() => {
    const button = document.querySelector(".forge-assistant-generate");
    return {hidden: button.hidden, label: button.getAttribute("aria-label"),
            generated: Object.assign({}, window.generated)};
}"""


def test_the_play_button_presses_the_tabs_own_generate(browser):
    page = open_page(browser, 1600, 900, img2img=True)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        here = page.evaluate(GENERATE)
        assert here["hidden"] is False and here["label"] == "Generate in Txt2img", here
        page.click(".forge-assistant-generate")
        settle(page)
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 1, "img2img": 0}

        # Img2Img, with its column docked: the ▶ is beside it in the header.
        switch_to(page, "tab_img2img", True)
        page.click(".forge-assistant-settings")
        settle(page)
        there = page.evaluate(GENERATE)
        assert there["hidden"] is False and there["label"] == "Generate in Img2img", there
        page.click(".forge-assistant-generate")
        settle(page)
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 1, "img2img": 1}
    finally:
        page.close()


def test_a_right_click_on_the_put_away_launcher_is_the_play_button(browser):
    """"when fly out menu is in button state minimized, then a right click
    should invoke generate": the launcher's context menu presses the tab's
    Generate, the browser's own menu is not shown, the panel stays away, and a
    left press still opens it."""
    page = open_page(browser, 1600, 900, img2img=True)
    try:
        page.evaluate("""() => { window.menus = [];
            window.addEventListener("contextmenu", (e) => window.menus.push(e.defaultPrevented)); }""")
        settle(page)
        assert page.evaluate("forgeAssistant.shell.state.panelOpen") is False
        page.click(".forge-assistant-launcher", button="right")
        settle(page)
        found = page.evaluate("""() => ({menus: window.menus, open: forgeAssistant.shell.state.panelOpen,
            said: document.querySelector('.forge-assistant-launcher').getAttribute('data-generated'),
            outline: getComputedStyle(document.querySelector('.forge-assistant-launcher')).outlineStyle})""")
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 1, "img2img": 0}
        assert found == {"menus": [True], "open": False, "said": "done", "outline": "solid"}
        page.click(".forge-assistant-launcher")
        page.wait_for_function("forgeAssistant.shell.state.panelOpen === true", timeout=3000)
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 1, "img2img": 0}, "a left press opens"
    finally:
        page.close()


LAUNCHER_AT = """() => { const r = document.querySelector('.forge-assistant-launcher')
    .getBoundingClientRect(); return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }"""

HOLDING = """() => { const launcher = document.querySelector('.forge-assistant-launcher');
    const style = getComputedStyle(launcher);
    return {holding: launcher.hasAttribute('data-holding'), animation: style.animationName,
            duration: style.animationDuration, delay: style.animationDelay,
            generated: launcher.getAttribute('data-generated')}; }"""

# The browser's own menu for a long press: what Chromium on a phone sends while
# the finger is still down, and Windows on the release. Dispatched by hand,
# because a headless browser's long press is its own to time.
MENU = """() => document.querySelector('.forge-assistant-launcher')
    .dispatchEvent(new MouseEvent('contextmenu', {bubbles: true, cancelable: true}))"""


def watch_phone(page) -> None:
    page.evaluate("forgeAssistant.shell.close()")
    page.evaluate("""() => { window.pressed = 0; window.menus = [];
        document.getElementById('txt2img_generate').addEventListener('click', () => { window.pressed += 1; });
        window.addEventListener('contextmenu', (e) => window.menus.push(e.defaultPrevented)); }""")
    settle(page)


def test_a_fingers_long_press_on_the_launcher_is_the_play_button(browser):
    """"On remote, that right click is a long press. So I need it to be
    correctly interpreted": a finger held on the put-away launcher presses
    Generate once, a ring closing in while it is held, and neither the
    browser's long-press menu nor the finger's lifting does anything more."""
    context, page = open_phone(browser, free_float=False)
    try:
        watch_phone(page)
        at = page.evaluate(LAUNCHER_AT)
        cdp = page.context.new_cdp_session(page)
        cdp.send("Input.dispatchTouchEvent",
                 {"type": "touchStart", "touchPoints": [{"x": at["x"], "y": at["y"]}]})
        page.wait_for_timeout(250)
        held = page.evaluate(HOLDING)
        early = page.evaluate("window.pressed")
        page.wait_for_timeout(650)
        taken = page.evaluate(HOLDING)
        pressed = page.evaluate("window.pressed")
        page.evaluate(MENU)
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        cdp.detach()
        settle(page, 6)
        assert held["holding"] is True and held["animation"] == "forge-assistant-hold", held
        assert early == 0, "not before its time"
        assert taken["holding"] is False and taken["generated"] in ("busy", "done"), taken
        assert pressed == 1
        assert page.evaluate("window.pressed") == 1, "the menu after it is the same press"
        menus = page.evaluate("window.menus")
        assert menus and all(menus), "no browser menu: %r" % menus
        assert page.evaluate("forgeAssistant.shell.state.panelOpen") is False, "lifting opens nothing"
        assert page.get_attribute(".forge-assistant-launcher", "data-generated") == "done"
    finally:
        context.close()


def test_a_finger_that_moves_first_drags_the_launcher_and_generates_nothing(browser):
    context, page = open_phone(browser, free_float=False)
    try:
        watch_phone(page)
        at = page.evaluate(LAUNCHER_AT)
        cdp = page.context.new_cdp_session(page)
        cdp.send("Input.dispatchTouchEvent",
                 {"type": "touchStart", "touchPoints": [{"x": at["x"], "y": at["y"]}]})
        page.wait_for_timeout(100)
        for step in range(1, 9):
            page.wait_for_timeout(16)
            cdp.send("Input.dispatchTouchEvent",
                     {"type": "touchMove", "touchPoints": [{"x": at["x"] - 8 * step, "y": at["y"] - 12 * step}]})
        page.wait_for_timeout(800)
        page.evaluate(MENU)
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        cdp.detach()
        settle(page, 6)
        after = page.evaluate(LAUNCHER_AT)
        assert page.evaluate("window.pressed") == 0
        assert page.evaluate(HOLDING)["holding"] is False
        assert all(page.evaluate("window.menus")), "a drag's menu is not the browser's either"
        assert abs(after["y"] - at["y"]) > 40 or abs(after["x"] - at["x"]) > 40, (at, after)
    finally:
        context.close()


def test_a_mouse_held_on_the_launcher_is_the_play_button_and_opens_nothing(browser):
    """"if I long hold on desktop, then it's the same function as generate":
    the left button held still on the put-away launcher. Its release opens
    nothing, a move once it is taken drags nothing, and the next press opens
    the panel as ever."""
    page = open_page(browser, 1600, 900, img2img=True)
    try:
        page.evaluate("forgeAssistant.shell.setFreeFloat(true)")
        settle(page)
        assert page.evaluate("forgeAssistant.shell.state.panelOpen") is False
        at = page.evaluate(LAUNCHER_AT)
        page.mouse.move(at["x"], at["y"])
        page.mouse.down()
        page.wait_for_timeout(700)
        page.mouse.up()
        settle(page, 6)
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 1, "img2img": 0}
        assert page.evaluate("forgeAssistant.shell.state.panelOpen") is False, "its release opens nothing"
        assert page.get_attribute(".forge-assistant-launcher", "data-generated") == "done"

        # Taken, the press is spent: moving now drags nothing, where a press
        # that moves first would carry the launcher with it.
        page.mouse.down()
        page.wait_for_timeout(700)
        page.mouse.move(at["x"] - 160, at["y"] - 120, steps=6)
        page.mouse.up()
        settle(page, 6)
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 2, "img2img": 0}
        assert page.evaluate(LAUNCHER_AT) == at, "the hold's press moved the launcher"
        page.mouse.move(at["x"], at["y"])
        page.mouse.down()
        page.mouse.move(at["x"] - 160, at["y"] - 120, steps=6)
        page.mouse.up()
        settle(page, 6)
        moved = page.evaluate(LAUNCHER_AT)
        assert abs(moved["x"] - (at["x"] - 160)) < 4 and abs(moved["y"] - (at["y"] - 120)) < 4, moved
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 2, "img2img": 0}

        page.click(".forge-assistant-launcher")
        page.wait_for_function("forgeAssistant.shell.state.panelOpen === true", timeout=3000)
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 2, "img2img": 0}
    finally:
        page.close()


def test_the_rings_time_is_the_holds_time(browser):
    """The ring shows once a press has lasted longer than a tap, and closes in
    over exactly the rest of the hold's time. A tap shows none and generates
    nothing; under reduced motion, which stops the assistant's animations,
    the ring is simply there."""
    source = (ROOT / "javascript" / "forge_assistant.js").read_text(encoding="utf-8")
    hold_ms = int(re.search(r"const HOLD_MS = (\d+);", source).group(1))
    ring_ms = int(re.search(r"const HOLD_RING_MS = (\d+);", source).group(1))
    page = open_page(browser, 1600, 900, img2img=True)
    try:
        settle(page)
        page.evaluate("""() => { window.rings = 0; new MutationObserver((records) => {
            records.forEach((r) => { if (r.target.hasAttribute('data-holding')) window.rings += 1; });
        }).observe(document.querySelector('.forge-assistant-launcher'),
                   {attributes: true, attributeFilter: ['data-holding']}); }""")
        # A press a tap long -- slower than any click a test makes.
        at = page.evaluate(LAUNCHER_AT)
        page.mouse.move(at["x"], at["y"])
        page.mouse.down()
        page.wait_for_timeout(60)
        page.mouse.up()
        page.wait_for_function("forgeAssistant.shell.state.panelOpen === true", timeout=3000)
        assert page.evaluate("window.rings") == 0, "a tap shows no ring"
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 0, "img2img": 0}
        page.evaluate("forgeAssistant.shell.close()")
        settle(page)
        at = page.evaluate(LAUNCHER_AT)
        page.mouse.move(at["x"], at["y"])
        page.mouse.down()
        page.wait_for_timeout(ring_ms + 80)
        held = page.evaluate(HOLDING)
        page.mouse.move(at["x"] + 60, at["y"] - 60, steps=6)
        page.mouse.up()
        settle(page)
        seconds = lambda value: float(value.rstrip("s"))
        assert held["holding"] is True and held["animation"] == "forge-assistant-hold", held
        assert round(seconds(held["duration"]) * 1000) + ring_ms == hold_ms, held
        assert seconds(held["delay"]) == 0, held
        page.emulate_media(reduced_motion="reduce")
        settle(page)
        at = page.evaluate(LAUNCHER_AT)
        page.mouse.move(at["x"], at["y"])
        page.mouse.down()
        page.wait_for_timeout(ring_ms + 80)
        still = page.evaluate("""() => { const style = getComputedStyle(
            document.querySelector('.forge-assistant-launcher'));
            return {animation: style.animationName, line: style.outlineStyle,
                    colour: style.outlineColor}; }""")
        page.mouse.move(at["x"] + 60, at["y"] + 60, steps=6)
        page.mouse.up()
        settle(page)
        assert still["animation"] == "none" and still["line"] == "solid", still
        assert still["colour"] not in ("rgba(0, 0, 0, 0)", "transparent"), still
        assert page.evaluate(GENERATE)["generated"] == {"txt2img": 0, "img2img": 0}, "both were drags"
    finally:
        page.close()


CORNER_BOX = """() => {
    const r = document.getElementById("forge-assistant-panel").getBoundingClientRect();
    const c = document.querySelector(".forge-assistant-corner").getBoundingClientRect();
    const panel = document.getElementById("forge-assistant-panel");
    return {left: Math.round(r.left), top: Math.round(r.top), right: Math.round(r.right),
            bottom: Math.round(r.bottom), width: Math.round(r.width), height: Math.round(r.height),
            corner: [Math.round(c.left), Math.round(c.top), Math.round(c.width)],
            where: panel.getAttribute("data-corner"),
            transcript: Math.round(document.querySelector(".forge-assistant-transcript")
                .getBoundingClientRect().height),
            cursor: getComputedStyle(document.querySelector(".forge-assistant-corner")).cursor};
}"""


def drag_corner(page, dx: int, dy: int) -> None:
    box = page.evaluate(CORNER_BOX)
    x, y = box["corner"][0] + 3, box["corner"][1] + 3
    if box["where"].endswith("right"):
        x = box["corner"][0] + box["corner"][2] - 3
    if box["where"].startswith("bottom"):
        y = box["corner"][1] + box["corner"][2] - 3
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=6)
    page.mouse.up()
    settle(page, 4)


def test_the_corner_resizes_the_panel_and_its_conversation(browser):
    """Along the bottom right, the corner is the top-left one, drawn there;
    dragged up and to the left by (100, 120) the panel is that much wider and
    taller with its right and bottom edges where they were, all of the height
    the conversation's. The docked column's view is the conversation's height,
    so it follows; a double press puts the panel's own size back."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        start = page.evaluate(CORNER_BOX)
        assert start["where"] == "top-left" and start["cursor"] == "nwse-resize", start
        # Inside the panel's one-pixel border, at that corner.
        assert [start["corner"][0] - start["left"], start["corner"][1] - start["top"]] == [1, 1], start
        drag_corner(page, -100, -120)
        grown = page.evaluate(CORNER_BOX)
        assert grown["width"] == start["width"] + 100, (start, grown)
        assert abs(grown["height"] - (start["height"] + 120)) <= 1, (start, grown)
        assert (grown["right"], grown["bottom"]) == (start["right"], start["bottom"])
        assert abs(grown["transcript"] - (start["transcript"] + 120)) <= 1

        # Docked, the panel is as tall as the conversation is now.
        page.click(".forge-assistant-settings")
        settle(page)
        docked = page.evaluate(CORNER_BOX)
        column = page.evaluate("""() => { const r = document.getElementById('txt2img_settings')
                                  .getBoundingClientRect(); return [Math.round(r.width),
                                  Math.round(r.bottom)]; }""")
        assert abs(docked["height"] - grown["height"]) <= 1, (docked, grown)
        assert column[0] == docked["width"] - 2 and abs(column[1] - (docked["bottom"] - 1)) <= 1, column
        # And its corner sizes it the same way.
        drag_corner(page, 0, -50)
        taller = page.evaluate(CORNER_BOX)
        assert abs(taller["height"] - (docked["height"] + 50)) <= 1, (docked, taller)
        page.click(".forge-assistant-chat")
        settle(page)
        # The tab bar has no conversation to size: no corner.
        page.click(".forge-assistant-chat")
        settle(page)
        assert page.evaluate("getComputedStyle(document.querySelector('.forge-assistant-corner'))"
                             ".display") == "none"
        page.click(".forge-assistant-chat")
        settle(page)

        page.dblclick(".forge-assistant-corner", position={"x": 3, "y": 3})
        settle(page, 4)
        back = page.evaluate(CORNER_BOX)
        assert (back["width"], back["height"]) == (start["width"], start["height"]), (start, back)
    finally:
        page.close()


def test_a_floating_panel_resized_by_its_corner_keeps_its_other_edges(browser):
    """Floating, the panel's place is a fraction of the room around it, which
    would move every edge as it grew; the corner holds the edges it is not
    moving, so the corner stays under the hand."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.setFreeFloat(true);
                                 shell.state.panelAt = {x: 0.8, y: 0.8}; shell.placeNow(); }""")
        settle(page, 4)
        start = page.evaluate(CORNER_BOX)
        assert start["where"] == "top-left", start
        drag_corner(page, -120, -90)
        grown = page.evaluate(CORNER_BOX)
        assert (grown["right"], grown["bottom"]) == (start["right"], start["bottom"]), (start, grown)
        assert grown["width"] == start["width"] + 120 and abs(grown["height"] - start["height"] - 90) <= 1
        saved = page.evaluate("forgeAssistant.shell.state.panelAt")
        assert saved["x"] < 0.8 and saved["y"] < 0.8, saved
    finally:
        page.close()


def test_on_a_phones_sheet_the_corner_is_a_grabber_that_sizes_the_height(browser):
    """The sheet is the screen's width; only its free edge moves. Along the
    bottom that is its top, where the corner is a grabber in the middle, and
    a finger drawing it up 80 px makes the conversation, and the sheet, that
    much taller."""
    context, page = open_phone(browser, free_float=False)
    try:
        start = page.evaluate(CORNER_BOX)
        assert start["where"] == "top" and start["cursor"] == "ns-resize", start
        grab = page.evaluate("(() => { const r = document.querySelector('.forge-assistant-corner')"
                             ".getBoundingClientRect(); return [r.left + r.width / 2,"
                             " r.top + r.height / 2, r.left + r.width / 2 - innerWidth / 2]; })()")
        assert abs(grab[2]) <= 1, "in the middle of the edge"
        touch_drag(page, grab[:2], (grab[0], grab[1] - 80))
        settle(page, 4)
        grown = page.evaluate(CORNER_BOX)
        assert grown["width"] == start["width"], (start, grown)
        assert abs(grown["height"] - (start["height"] + 80)) <= 1, (start, grown)
        assert grown["bottom"] == start["bottom"], (start, grown)
    finally:
        context.close()


# -- a tap outside the open panel ---------------------------------------------- #
#
# Asked for: "if the flyout menu is open, tapping anywhere outside of it will
# close it. It should close back to the button state ... the location of the
# flyout button when I tap out to close should be the closest docked location
# ... Dragging or scrolling outside of the open fly out should have no impact,
# only tapping / clicking outside of it should make it minimize to the flyout
# button. Make the new tap to close function enabled / disabled via a new "..."
# menu entry".

IS_OPEN = "forgeAssistant.shell.state.panelOpen"

# A box with a scroll bar that takes room (a styled one: headless Chromium's
# own are overlays), and a counter on a button of the page.
OUTSIDE_SETUP = """() => {
    const style = document.createElement("style");
    style.textContent = "#scroller::-webkit-scrollbar { width: 16px; }"
        + "#scroller::-webkit-scrollbar-thumb { background: #888; }"
        + "#scroller { position: fixed; left: 300px; top: 120px; width: 200px; height: 150px;"
        + " overflow-y: scroll; background: #333; z-index: 5; }";
    document.head.appendChild(style);
    const scroller = document.createElement("div");
    scroller.id = "scroller";
    scroller.innerHTML = "<div style='height: 900px'>tall</div>";
    document.querySelector("gradio-app").appendChild(scroller);
    window.pasted = 0;
    document.querySelector("#txt2img_tools button").addEventListener("click", () => {
        window.pasted += 1; });
}"""


def centre_of(page, selector):
    return page.evaluate("(s) => { const r = document.querySelector(s).getBoundingClientRect();"
                         " return [r.left + r.width / 2, r.top + r.height / 2]; }", selector)


# What the page heard of a press, on the document -- after the window's
# capture, where the panel takes a tap outside.
PAGE_HEARS = """() => {
    window.pageHeard = [];
    for (const type of ["pointerdown", "mousedown", "pointerup", "mouseup", "click",
                        "touchstart", "touchend"]) {
        document.addEventListener(type, (event) => window.pageHeard.push(type), true);
    }
}"""


def test_the_first_tap_outside_only_puts_the_panel_away(browser):
    """Asked for: "I want the first tap outside of an open flyout menu to do
    nothing except close the flyout menu ... This means I have to tap twice
    to do something outside of an open flyout menu." A mouse's tap on a page
    button closes the panel and presses nothing, and nothing on the page
    hears it; a tap on a text box closes it and the box is not given the
    keyboard -- the launcher is, the focus having been in the panel. The
    second tap is the page's."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate(OUTSIDE_SETUP)
        page.evaluate(PAGE_HEARS)
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.click("#txt2img_tools button")
        settle(page)
        assert page.evaluate(IS_OPEN) is False
        assert page.evaluate("window.pasted") == 0, "the first tap pressed nothing"
        assert page.evaluate("window.pageHeard") == [], "nothing on the page heard it"
        assert page.evaluate("!document.querySelector('.forge-assistant-launcher').hidden")
        page.click("#txt2img_tools button")
        settle(page)
        assert page.evaluate("window.pasted") == 1, "the second tap is the page's"

        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.focus(".forge-assistant-input")
        page.click("#txt2img_prompt textarea")
        settle(page)
        assert page.evaluate(IS_OPEN) is False
        assert page.evaluate("document.activeElement.getAttribute('aria-label')") != "Prompt"
        assert page.evaluate("document.activeElement.classList.contains('forge-assistant-launcher')")
        page.click("#txt2img_prompt textarea")
        settle(page)
        assert page.evaluate("document.activeElement.getAttribute('aria-label')") == "Prompt"
    finally:
        page.close()


def test_a_drag_a_wheel_a_scroll_bar_or_the_pages_own_click_leaves_it_open(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate(OUTSIDE_SETUP)
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        # A drag across the page, let go.
        mouse_drag(page, (400, 400), (400, 470))
        page.mouse.up()
        settle(page)
        assert page.evaluate(IS_OPEN) is True, "a drag"
        # The wheel, which still scrolls what it is over.
        page.mouse.move(400, 190)
        page.mouse.wheel(0, 300)
        settle(page, 4)
        assert page.evaluate(IS_OPEN) is True, "the wheel"
        assert page.evaluate("document.getElementById('scroller').scrollTop") > 0, "it scrolled"
        # The page's own click on a button.
        page.evaluate("document.querySelector('#txt2img_tools button').click()")
        settle(page)
        assert page.evaluate(IS_OPEN) is True, "a script's click"
        # A press in the panel let go outside it.
        start = centre_of(page, ".forge-assistant-transcript")
        mouse_drag(page, start, (400, 400))
        page.mouse.up()
        settle(page)
        assert page.evaluate(IS_OPEN) is True, "a press that began in the panel"
    finally:
        page.close()


def with_scroll_bars(browser):
    """A Chromium that draws scroll bars that take room: Playwright starts it
    with `--hide-scrollbars`, under which no press can land on one."""
    try:
        return browser.browser_type.launch(ignore_default_args=["--hide-scrollbars"])
    except Exception:
        pass
    base = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or "/opt/pw-browsers"
    for pattern in ("chromium-*/chrome-linux/chrome", "chromium-*/chrome-linux64/chrome"):
        for executable in sorted(glob.glob(str(Path(base) / pattern)), reverse=True):
            try:
                return browser.browser_type.launch(executable_path=executable,
                                                   ignore_default_args=["--hide-scrollbars"])
            except Exception:
                continue
    pytest.skip("no Chromium that draws scroll bars")


def test_a_press_on_a_scroll_bar_is_a_scroll_and_leaves_it_open(browser):
    """Pressed, a scroll bar scrolls its box, and Chromium sends the press and
    a click to the box: a scroll, not a tap."""
    drawn = with_scroll_bars(browser)
    page = drawn.new_page(viewport={"width": 1600, "height": 900})
    try:
        html = page_html()
        page.route(ORIGIN + "/**", lambda route: _answer(route, html))
        page.goto(ORIGIN + "/")
        page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell)")
        settle(page)
        page.evaluate(OUTSIDE_SETUP)
        page.evaluate("""() => { window.heard = [];
            for (const type of ["pointerdown", "click"]) window.addEventListener(type,
                (event) => window.heard.push(type), true); }""")
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        box = page.evaluate("(() => { const s = document.getElementById('scroller');"
                            " const r = s.getBoundingClientRect(); return [r.right - 8, r.bottom - 30,"
                            " s.offsetWidth - s.clientWidth]; })()")
        assert box[2] >= 12, "a scroll bar that takes room"
        page.mouse.move(box[0], box[1])
        page.mouse.down()
        # The press is a scroll from the moment it lands: no tap is waiting
        # for a click (Chromium sends none after it; another browser may).
        assert page.evaluate("forgeAssistant.shell.outsidePress") is None
        page.mouse.up()
        settle(page, 4)
        assert page.evaluate("document.getElementById('scroller').scrollTop") > 0, "it scrolled"
        assert "pointerdown" in page.evaluate("window.heard")
        assert page.evaluate(IS_OPEN) is True, "a scroll bar is a scroll"
        page.mouse.click(400, 400)
        settle(page)
        assert page.evaluate(IS_OPEN) is False, "and a tap beside it is a tap"
    finally:
        page.close()
        drawn.close()


def test_on_a_phone_a_finger_scroll_leaves_it_open_and_a_finger_tap_puts_it_away(browser):
    context, page = open_phone(browser, free_float=True)
    try:
        assert page.evaluate(IS_OPEN) is True
        before = page.evaluate("scrollY")
        touch_drag(page, (200, 120), (200, 40))
        settle(page, 6)
        assert page.evaluate("scrollY") != before, "the page scrolled under the finger"
        assert page.evaluate(IS_OPEN) is True, "a scroll is no tap"
        # A finger's tap on a page button: the panel put away, the button not
        # pressed, nothing on the page hearing a press, a click or the
        # emulated mouse events; the next tap presses it.
        page.evaluate(OUTSIDE_SETUP)
        page.evaluate(PAGE_HEARS)
        button = page.evaluate("(() => { const r = document.querySelector('#txt2img_tools button')"
                               ".getBoundingClientRect(); return [r.left + r.width / 2,"
                               " r.top + r.height / 2]; })()")
        page.touchscreen.tap(*button)
        settle(page)
        assert page.evaluate(IS_OPEN) is False
        assert page.evaluate("window.pasted") == 0, "the first tap pressed nothing"
        heard = page.evaluate("window.pageHeard")
        assert not set(heard) & {"pointerdown", "mousedown", "pointerup", "mouseup", "click",
                                 "touchend"}, heard
        page.touchscreen.tap(*button)
        settle(page)
        assert page.evaluate("window.pasted") == 1, "the second tap is the page's"
        # A text box tapped with the panel open is not given the keyboard.
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        box = page.evaluate("(() => { const r = document.querySelector('#txt2img_prompt textarea')"
                            ".getBoundingClientRect(); return [r.left + 20, r.top + 10]; })()")
        page.touchscreen.tap(*box)
        settle(page)
        assert page.evaluate(IS_OPEN) is False
        assert page.evaluate("document.activeElement.getAttribute('aria-label')") != "Prompt"
    finally:
        context.close()


def test_the_docked_column_and_a_dialog_are_not_outside(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.click(".forge-assistant-settings")
        settle(page)
        # A block of the docked column, drawn over the panel's body.
        block = page.evaluate("(() => { const r = document.getElementById('setting_1')"
                              ".getBoundingClientRect(); return [r.left + 20, r.top + 20]; })()")
        page.mouse.click(*block)
        settle(page)
        assert page.evaluate(IS_OPEN) is True, "the docked column is the panel's"
        page.evaluate("""() => {
            const dialog = document.createElement("dialog");
            dialog.id = "someones";
            dialog.innerHTML = "<button id='inside-dialog'>OK</button>";
            document.body.appendChild(dialog);
            dialog.showModal();
        }""")
        page.click("#inside-dialog")
        settle(page)
        assert page.evaluate(IS_OPEN) is True, "a dialog is where the hand is meant to be"
    finally:
        page.close()


PLACES = """() => {
    const box = (node) => { const r = node.getBoundingClientRect();
                            return [Math.round(r.left), Math.round(r.top),
                                    Math.round(r.right), Math.round(r.bottom)]; };
    const launcher = document.querySelector(".forge-assistant-launcher");
    const panel = document.getElementById("forge-assistant-panel");
    return {open: forgeAssistant.shell.state.panelOpen,
            launcher: launcher.hidden ? null : box(launcher),
            panel: forgeAssistant.shell.state.panelOpen ? box(panel) : null};
}"""


def drag_by_hand(page, start, end) -> None:
    mouse_drag(page, start, end, steps=10)
    page.mouse.up()
    settle(page, 4)


def test_the_launcher_and_the_panel_each_keep_their_own_place(browser):
    """Asked for: "if I have the button in the upper right, and I have the
    open state in the lower left, closing returns the button in the upper
    right. So it should keep the same position separately, independently."

    Both put there by hand -- the launcher dragged to the top right, opened,
    the panel dragged to the bottom left -- with Free Float off and on; then
    every way of closing (a tap outside, one tap on the header, Escape, and
    the ✕ with the switch off) shows the launcher where it was put, and every
    opening the panel where it was put."""
    for free in (False, True):
        page = open_page(browser, 1600, 900)
        try:
            page.evaluate("(on) => forgeAssistant.shell.setFreeFloat(on)", free)
            settle(page)
            launcher = centre_of(page, ".forge-assistant-launcher")
            drag_by_hand(page, launcher, (1450, 60))
            page.evaluate("forgeAssistant.shell.open()")
            settle(page, 4)
            drag_by_hand(page, grip_point(page), (250, 800))
            placed = page.evaluate(PLACES)
            assert placed["panel"][0] < 400 and placed["panel"][3] > 600, (free, placed)

            def closed_by(how):
                if how == "outside":
                    page.mouse.click(1000, 300)
                elif how == "header":
                    page.mouse.click(*grip_point(page))
                    page.wait_for_timeout(400)
                elif how == "escape":
                    page.focus(".forge-assistant-input")
                    page.keyboard.press("Escape")
                else:
                    page.evaluate("forgeAssistant.shell.setTapToClose(false)")
                    settle(page)
                    page.click("[aria-label='Minimize the assistant']")
                settle(page, 4)
                return page.evaluate(PLACES)

            first = None
            for how in ("outside", "header", "escape", "cross"):
                closed = closed_by(how)
                assert closed["open"] is False, (free, how)
                left, top, right, bottom = closed["launcher"]
                assert right > 1300 and top < 120, (free, how, closed)
                first = first or closed["launcher"]
                assert closed["launcher"] == first, (free, how, "the launcher stays put", closed)
                # One press opens once the window for a second has passed.
                page.click(".forge-assistant-launcher")
                page.wait_for_timeout(400)
                settle(page, 4)
                opened = page.evaluate(PLACES)
                assert opened["panel"] == placed["panel"], (free, how, "the panel stays put", opened)
        finally:
            page.close()


def test_the_menus_switch_turns_it_off(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.click(".forge-assistant-utilities")
        settle(page)
        page.click(".forge-assistant-tap-close")
        settle(page)
        assert page.evaluate("forgeAssistant.shell.state.tapToClose") is False
        page.mouse.click(400, 400)
        settle(page)
        assert page.evaluate(IS_OPEN) is True
        page.click(".forge-assistant-utilities")
        settle(page)
        assert page.evaluate("document.querySelector('.forge-assistant-tap-close')"
                             ".getAttribute('aria-checked')") == "false"
        page.click(".forge-assistant-tap-close")
        settle(page)
        page.mouse.click(400, 400)
        settle(page)
        assert page.evaluate(IS_OPEN) is False
    finally:
        page.close()


FRAME = """() => new Promise((done) => {
    const frame = document.createElement("iframe");
    frame.id = "a-frame";
    frame.style.cssText = "position: fixed; left: 40px; top: 300px; width: 400px; height: 300px;"
        + " z-index: 5; border: 0; background: white";
    frame.srcdoc = "<body style='margin:0;height:600px'><button id='b'"
        + " style='width:300px;height:200px'>in the frame</button></body>";
    frame.addEventListener("load", () => done(), {once: true});
    document.querySelector("gradio-app").appendChild(frame);
})"""

RELOAD_FRAME = """() => new Promise((done) => {
    const frame = document.getElementById("a-frame");
    frame.addEventListener("load", () => done(), {once: true});
    frame.srcdoc = frame.srcdoc + " ";
})"""


def test_a_tap_in_a_frame_on_the_page_puts_it_away(browser):
    """Mini Paint NEO's WanGP tab is a frame on Forge's own origin, and a tap
    in a frame never reaches the page's document: the panel hears the frame's
    own, a drag in it is no tap, a tap in it is the panel's alone -- the
    frame's button is not pressed -- and a frame that loads again is heard
    again."""
    page = open_page(browser, 1600, 900)
    try:
        # No beat: what is heard is heard from the panel opening, and from the
        # frame loading again while it is open.
        page.evaluate("forgeAssistant.shell.readMemory = () => undefined")
        page.evaluate(FRAME)
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        mouse_drag(page, (100, 350), (100, 430))
        page.mouse.up()
        settle(page)
        assert page.evaluate(IS_OPEN) is True, "a drag in the frame"
        pressed = """() => { const doc = document.getElementById("a-frame").contentDocument;
                             return doc.defaultView.pressed || 0; }"""
        page.evaluate("""() => { const doc = document.getElementById("a-frame").contentDocument;
                                 doc.getElementById("b").addEventListener("click", () => {
                                     doc.defaultView.pressed = (doc.defaultView.pressed || 0) + 1; }); }""")
        page.mouse.click(150, 400)
        settle(page)
        assert page.evaluate(IS_OPEN) is False, "a tap in the frame"
        assert page.evaluate(pressed) == 0, "the frame's button is not pressed by the first tap"
        page.mouse.click(150, 400)
        settle(page)
        assert page.evaluate(pressed) == 1, "the second tap is the frame's"
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.evaluate(RELOAD_FRAME)
        settle(page)
        page.mouse.click(150, 400)
        settle(page)
        assert page.evaluate(IS_OPEN) is False, "a tap in the frame loaded again while open"
    finally:
        page.close()


# -- the intelligent drag, one tap on the header, no ✕ --------------------------- #
#
# Asked for: "I want intelligent drag when the flyout menu is open ... if I drag
# to the edge of the screen and the flyout menu is now off screen, then it
# should resize so the edge that was going to be off screen is now in screen
# ... This should fix annoying bounce reset back to position I get when I drag
# it to the edge. Also, make the drag handle hit are larger"; "single tap of the
# drag handle perform the minimize"; and the ✕ gone while a tap outside closes.

PANEL_RECT = """() => {
    const r = document.getElementById("forge-assistant-panel").getBoundingClientRect();
    return {left: Math.round(r.left), top: Math.round(r.top), right: Math.round(r.right),
            bottom: Math.round(r.bottom), width: Math.round(r.width), height: Math.round(r.height)};
}"""


def floating_page(browser, width_px: int = 500):
    page = open_page(browser, 1600, 900)
    page.evaluate("""(w) => { const shell = forgeAssistant.shell; shell.state.panelWidth = w;
                              shell.open(); shell.setFreeFloat(true);
                              shell.state.panelAt = {x: 0.5, y: 0.3}; shell.placeNow(); }""", width_px)
    settle(page, 4)
    return page


def grip_point(page):
    return centre_of(page, ".forge-assistant-grip")


def test_a_floating_panel_dragged_past_an_edge_is_drawn_cut_and_let_go_without_a_bounce(browser):
    page = floating_page(browser)
    try:
        start = page.evaluate(PANEL_RECT)
        grip = grip_point(page)
        mouse_drag(page, grip, (grip[0] + 700, grip[1]), steps=12)
        right = page.evaluate(PANEL_RECT)
        # Held at the window's edge (1600 - 24), cut on that side, the grip
        # still under the hand.
        assert right["right"] == 1576 and right["width"] < start["width"], (start, right)
        assert right["left"] == start["left"] + (1576 - start["right"]) + (start["width"] - right["width"])
        mouse_drag_more(page, (grip[0] + 700, grip[1]), (grip[0] + 700, grip[1] + 600))
        corner = page.evaluate(PANEL_RECT)
        assert corner["bottom"] <= 876 and corner["height"] < start["height"], corner
        assert corner["right"] == 1576
        page.mouse.up()
        settle(page, 6)
        landed = page.evaluate(PANEL_RECT)
        assert landed == corner, ("no bounce", corner, landed)

        # Taken again where it lies, cut: it is still drawn inside the window
        # -- its own height is read again for the drag, not taken to be the
        # height it was cut to.
        grip = grip_point(page)
        mouse_drag(page, grip, (grip[0] - 30, grip[1] + 5), steps=4)
        again = page.evaluate(PANEL_RECT)
        page.mouse.up()
        settle(page, 4)
        assert again["bottom"] <= 876 and again["height"] == corner["height"], (corner, again)

        # Taken back in, it is its own size again as it is drawn back -- under
        # the hand, before it is let go.
        grip = grip_point(page)
        mouse_drag(page, grip, (grip[0] - 600, grip[1] - 500), steps=12)
        back = page.evaluate(PANEL_RECT)
        page.mouse.up()
        settle(page, 6)
        assert back["width"] == start["width"] and back["height"] == start["height"], (start, back)
        assert page.evaluate(PANEL_RECT) == back, "and stays so"
    finally:
        page.close()


def mouse_drag_more(page, start, end, steps: int = 10) -> None:
    """The same drag, on from where the hand is, the button still down."""
    for step in range(1, steps + 1):
        page.mouse.move(start[0] + (end[0] - start[0]) * step / steps,
                        start[1] + (end[1] - start[1]) * step / steps)
        page.wait_for_timeout(16)


def test_past_the_left_its_right_follows_the_hand_and_past_the_top_it_stops(browser):
    page = floating_page(browser)
    try:
        start = page.evaluate(PANEL_RECT)
        grip = grip_point(page)
        mouse_drag(page, grip, (grip[0] - start["left"] - 100, grip[1]), steps=12)
        left = page.evaluate(PANEL_RECT)
        assert left["left"] == 24 and left["width"] < start["width"], left
        assert abs(left["right"] - (start["right"] - start["left"] - 100)) <= 1, (start, left)
        mouse_drag_more(page, (grip[0] - start["left"] - 100, grip[1]),
                        (grip[0] - start["left"] - 100, grip[1] - start["top"] - 200))
        top = page.evaluate(PANEL_RECT)
        assert top["top"] == 24, top
        assert top["height"] == start["height"], "the top is never cut"
        page.mouse.up()
        settle(page, 6)
        assert page.evaluate(PANEL_RECT) == top, "no bounce"
    finally:
        page.close()


def test_anchored_a_drag_stays_on_the_window_and_snaps_to_its_corner(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.state.panelWidth = 500; forgeAssistant.shell.open()")
        settle(page, 4)
        start = page.evaluate(PANEL_RECT)
        grip = grip_point(page)
        mouse_drag(page, grip, (grip[0] + 400, grip[1] + 400), steps=12)
        moving = page.evaluate(PANEL_RECT)
        assert moving["right"] <= 1576 and moving["bottom"] <= 876, moving
        page.mouse.up()
        settle(page, 6)
        assert page.evaluate(PANEL_RECT) == start, "back at its corner, its own size"
    finally:
        page.close()


def test_cut_at_the_bottom_the_docked_column_stays_over_its_slot(browser):
    page = floating_page(browser, 420)
    try:
        page.click(".forge-assistant-settings")
        settle(page, 4)
        grip = grip_point(page)
        mouse_drag(page, grip, (grip[0], grip[1] + 500), steps=12)
        where = page.evaluate(WHERE)
        panel = page.evaluate(PANEL_RECT)
        page.mouse.up()
        settle(page, 4)
        assert panel["bottom"] <= 876, panel
        assert where["column"] == where["slot"], where
        column = page.evaluate("(() => { const r = document.getElementById('txt2img_settings')"
                               ".getBoundingClientRect(); return Math.round(r.bottom); })()")
        assert column <= 876, column
    finally:
        page.close()


def test_a_drag_may_start_on_a_header_button_and_a_tap_stays_the_buttons(browser):
    page = floating_page(browser)
    try:
        start = page.evaluate(PANEL_RECT)
        expanded = page.evaluate("document.querySelector('.forge-assistant-chat')"
                                 ".getAttribute('aria-expanded')")
        chat = centre_of(page, ".forge-assistant-chat")
        mouse_drag(page, chat, (chat[0] - 120, chat[1] + 60), steps=8)
        page.mouse.up()
        settle(page, 4)
        moved = page.evaluate(PANEL_RECT)
        assert (moved["left"], moved["top"]) == (start["left"] - 120, start["top"] + 60), (start, moved)
        assert page.evaluate("document.querySelector('.forge-assistant-chat')"
                             ".getAttribute('aria-expanded')") == expanded, "the drag pressed nothing"
        page.click(".forge-assistant-chat")
        settle(page)
        assert page.evaluate("document.querySelector('.forge-assistant-chat')"
                             ".getAttribute('aria-expanded')") != expanded, "a tap is the button's"
    finally:
        page.close()


def test_one_tap_on_the_header_puts_it_away_and_escape_does_without_a_cross(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        assert page.evaluate("document.querySelector(\"[aria-label='Minimize the assistant']\")"
                             ".hidden") is True, "no ✕ while a tap outside closes"
        page.mouse.click(*grip_point(page))
        assert page.evaluate(IS_OPEN) is True, "not before the window for a second tap"
        page.wait_for_timeout(400)
        settle(page)
        assert page.evaluate(IS_OPEN) is False
        assert page.evaluate("document.activeElement.classList.contains('forge-assistant-launcher')")

        page.evaluate("forgeAssistant.shell.open()")
        settle(page)
        page.focus(".forge-assistant-input")
        page.keyboard.press("Escape")
        settle(page)
        assert page.evaluate(IS_OPEN) is False, "Escape in the panel, with no ✕"

        page.evaluate("forgeAssistant.shell.setTapToClose(false); forgeAssistant.shell.open()")
        settle(page)
        assert page.evaluate("document.querySelector(\"[aria-label='Minimize the assistant']\")"
                             ".hidden") is False
        page.focus(".forge-assistant-input")
        page.keyboard.press("Escape")
        settle(page)
        assert page.evaluate(IS_OPEN) is True, "with the ✕ there, Escape is the page's"
    finally:
        page.close()


def test_the_handle_is_a_fingers_width_at_least(browser):
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.state.panelWidth = 320;
                                 shell.open(); shell.setTapToClose(false); }""")
        settle(page, 4)
        found = page.evaluate("""() => {
            const grip = document.querySelector(".forge-assistant-grip");
            const size = parseFloat(getComputedStyle(grip).fontSize);
            const header = document.querySelector(".forge-assistant-header");
            const rows = new Set([...header.querySelectorAll("button")]
                .filter((b) => !b.hidden).map((b) => Math.round(b.getBoundingClientRect().top)));
            return {width: grip.getBoundingClientRect().width, em: size, rows: rows.size,
                    least: parseFloat(getComputedStyle(grip).minWidth)};
        }""")
        # However full the row: never under a finger's width.
        assert found["least"] >= 3.5 * found["em"] - 0.5, found
        assert found["width"] >= found["least"] - 0.5, found
        assert found["rows"] == 1, "every button still on one row, the ✕ shown"
    finally:
        page.close()


def test_on_a_phone_a_finger_drags_the_panel_down_past_the_bottom_without_a_bounce(browser):
    """The user's phone, floating: drawn cut at the bottom while the finger
    goes on, as wide as before though the finger drifts, and where it was
    let go once it has been."""
    context, page = open_phone(browser, free_float=True)
    try:
        start = page.evaluate(PANEL_RECT)
        grip = grip_point(page)
        cdp = page.context.new_cdp_session(page)
        cdp.send("Input.dispatchTouchEvent",
                 {"type": "touchStart", "touchPoints": [{"x": grip[0], "y": grip[1]}]})
        for step in range(1, 13):
            page.wait_for_timeout(16)
            cdp.send("Input.dispatchTouchEvent",
                     {"type": "touchMove", "touchPoints": [{"x": grip[0] + step,
                                                            "y": grip[1] + 75 * step}]})
        page.wait_for_timeout(120)
        drawn = page.evaluate(PANEL_RECT)
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        cdp.detach()
        settle(page, 6)
        landed = page.evaluate(PANEL_RECT)
        assert drawn["bottom"] <= 844 - 16, drawn
        assert drawn["width"] == start["width"] and drawn["left"] == start["left"], (start, drawn)
        assert drawn["top"] > start["top"] and drawn["height"] < start["height"], (start, drawn)
        assert landed == drawn, ("no bounce", drawn, landed)
    finally:
        context.close()


TRANSCRIPT_END = """() => { const t = document.querySelector('.forge-assistant-transcript');
    return {gap: Math.round(t.scrollHeight - t.scrollTop - t.clientHeight), height: t.clientHeight,
            scrolls: t.scrollHeight > t.clientHeight + 1000,
            following: forgeAssistant.shell.following,
            jump: document.querySelector('.forge-assistant-jump').hidden}; }"""

GROW = """(px) => { const t = document.querySelector('.forge-assistant-transcript');
    // A reply's height of its own: the transcript is a flex column, and a
    // block left to shrink would make nothing to scroll.
    const block = document.createElement('div'); block.style.flex = '0 0 auto';
    block.style.height = px + 'px'; block.textContent = 'reply';
    t.appendChild(block); }"""


def test_the_conversation_is_at_its_latest_message_whenever_it_shows(browser):
    """"sometimes when i open conversation mode it is not at the most recent
    message by default": a reply that lands while the conversation has no box
    -- here behind the ⋯ menu, which takes its place -- could not be followed,
    and the transcript came back short of it. Drawn again it is put at the
    end while it follows. Away from it, Jump to latest shows, and takes the
    reader back. (Opening the panel lands on the latest message too: the node
    tests hold it, since this page's store draws its own conversation on
    open.)"""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.open();
            shell.state.conversationExpanded = true; shell.applyChat(); }""")
        page.evaluate(GROW, 3000)
        page.evaluate("forgeAssistant.shell.toLatest()")
        settle(page, 4)
        first = page.evaluate(TRANSCRIPT_END)
        assert first["scrolls"] is True and first["gap"] <= 2, first

        page.evaluate("forgeAssistant.shell.toggleMenu('utilities')")
        settle(page, 3)
        assert page.evaluate(TRANSCRIPT_END)["height"] == 0, "the menu has the conversation's place"
        page.evaluate(GROW, 2000)
        page.evaluate("forgeAssistant.shell.closeMenu()")
        settle(page, 4)
        back = page.evaluate(TRANSCRIPT_END)
        assert back["height"] > 0 and back["scrolls"] is True and back["gap"] <= 2, back

        # The reader scrolls up, puts the panel away and opens it again.
        box = page.evaluate("""() => { const r = document.querySelector('.forge-assistant-transcript')
            .getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }""")
        page.mouse.move(*box)
        page.mouse.wheel(0, -1500)
        settle(page, 6)
        page.wait_for_timeout(200)
        away = page.evaluate(TRANSCRIPT_END)
        assert away["following"] is False and away["gap"] > 1000 and away["jump"] is False, away
        # Away from the end, Jump to latest shows; pressed, it is the end again.
        page.click(".forge-assistant-jump")
        settle(page, 4)
        jumped = page.evaluate(TRANSCRIPT_END)
        assert jumped["following"] is True and jumped["gap"] <= 2 and jumped["jump"] is True, jumped
    finally:
        page.close()


DOCK_STATE = """() => { const t = document.querySelector('.forge-assistant-transcript');
    return {gap: Math.round(t.scrollHeight - t.scrollTop - t.clientHeight), top: Math.round(t.scrollTop),
            height: t.clientHeight, following: forgeAssistant.shell.following,
            anchoring: getComputedStyle(t).overflowAnchor,
            shown: !document.querySelector('.forge-assistant-jump').hidden}; }"""

# What the panel does after it draws a reply (`renderTranscript`'s tail): the
# new messages observed, and the latest followed while docked.
DRAWN = "() => { const shell = forgeAssistant.shell; shell.observeRows(); shell.followNow(); }"


def test_the_conversation_stays_docked_until_the_reader_scrolls(browser):
    """2026-12-06: "the chat conversation view keep undocking from bottom ...
    It seems like a screen resize or window resize or some other actions cause
    it to lose the dock. I need to dock the stick until I explicitly start
    scrolling the page." On a real page: the window resized, a message that
    grows with no node added, a wheel that scrolls nothing (Ctrl's zoom, a
    pinch, a notch at rest) and a press on the transcript all leave it docked
    at the latest; a wheel that scrolls it up is the reader, and undocks."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.open();
            shell.state.conversationExpanded = true; shell.applyChat(); }""")
        for _ in range(10):
            page.evaluate(GROW, 300)
        page.evaluate("() => { forgeAssistant.shell.observeRows(); forgeAssistant.shell.toLatest(); }")
        settle(page, 4)
        page.wait_for_timeout(100)

        def docked(state) -> bool:
            return (state["following"] is True and state["gap"] <= 2 and state["shown"] is False
                    and state["anchoring"] == "none")

        start = page.evaluate(DOCK_STATE)
        assert docked(start), start

        # The window resized: the conversation's box with it.
        heights = set()
        for width, height in ((1100, 600), (700, 500), (1600, 900)):
            page.set_viewport_size({"width": width, "height": height})
            settle(page, 6)
            page.wait_for_timeout(150)
            state = page.evaluate(DOCK_STATE)
            heights.add(state["height"])
            assert docked(state), ((width, height), state)
        assert len(heights) >= 2, heights

        # A message above the view grows, as a picture or a formula does, and
        # shrinks back: no node added, only its size heard.
        for size in ("900px", "300px"):
            page.evaluate("""(size) => { document.querySelector('.forge-assistant-transcript')
                .children[2].style.height = size; }""", size)
            settle(page, 6)
            page.wait_for_timeout(100)
            state = page.evaluate(DOCK_STATE)
            assert docked(state), (size, state)

        # A wheel turned up that scrolls nothing: with Ctrl (a zoom, a
        # touchpad's pinch), and a notch the transcript did not move for.
        page.evaluate("""() => { const t = document.querySelector('.forge-assistant-transcript');
            for (const ctrlKey of [true, false]) {
                t.dispatchEvent(new WheelEvent('wheel', {deltaY: -300, ctrlKey, bubbles: true,
                                                          cancelable: true}));
            } }""")
        page.evaluate(GROW, 400)
        page.evaluate(DRAWN)
        page.wait_for_timeout(450)
        settle(page, 4)
        state = page.evaluate(DOCK_STATE)
        assert docked(state), state

        # A press on the transcript holds it; a reply drawn meanwhile is
        # followed once the hand lets go.
        box = page.evaluate("""() => { const r = document.querySelector('.forge-assistant-transcript')
            .getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }""")
        page.mouse.move(*box)
        page.mouse.down()
        page.evaluate(GROW, 500)
        page.evaluate(DRAWN)
        held = page.evaluate(DOCK_STATE)
        assert held["following"] is True and held["gap"] >= 400, held
        page.mouse.up()
        page.wait_for_timeout(450)
        settle(page, 4)
        state = page.evaluate(DOCK_STATE)
        assert docked(state), state

        # A wheel that scrolls it up is the reader: undocked, the browser's
        # anchoring back, Jump to latest shown, and a reply that lands then
        # moves nothing -- nor does the window resized.
        page.mouse.move(*box)
        page.mouse.wheel(0, -900)
        page.wait_for_timeout(450)
        settle(page, 4)
        away = page.evaluate(DOCK_STATE)
        assert away["following"] is False and away["gap"] > 300 and away["shown"] is True, away
        assert away["anchoring"] == "auto", away
        page.evaluate(GROW, 400)
        page.evaluate(DRAWN)
        settle(page, 4)
        still = page.evaluate(DOCK_STATE)
        assert still["following"] is False and abs(still["top"] - away["top"]) <= 2, (away, still)
        page.set_viewport_size({"width": 1100, "height": 600})
        settle(page, 6)
        page.wait_for_timeout(150)
        reading = page.evaluate(DOCK_STATE)
        assert reading["following"] is False and reading["shown"] is True, reading

        page.click(".forge-assistant-jump")
        settle(page, 4)
        assert docked(page.evaluate(DOCK_STATE))
    finally:
        page.close()


# A conversation the store holds, long enough to scroll, drawn by the panel the
# way a reply is: the panel redraws its transcript from the store whenever the
# draft changes, so a conversation laid into the transcript by hand would be
# drawn away by the first key.
STORED = """(count) => { const store = forgeAssistant.shell.store;
    const words = 'The light comes in low across the water and the far bank goes from grey to gold. ';
    const messages = [];
    for (let i = 0; i < count; i += 1) messages.push({index: i, role: i % 2 ? 'assistant' : 'user',
        text: i % 2 ? words.repeat(4) : 'Question ' + i, versions: ['m' + i], active: 0});
    store.snapshots.set(forgeAssistant.conversationKey(store.selection.character,
                                                       store.selection.thread),
                        {messages, revision: count});
    store.announce(); }"""


# A thread of one question and a reply that thinks, as the store hands it to
# the panel: being written (the operation's progress) or written (the reply
# saved in the conversation, the operation over).
THINKS = """(step) => { const store = forgeAssistant.shell.store;
    const key = forgeAssistant.conversationKey(store.selection.character, store.selection.thread);
    const messages = [{index: 0, role: 'user', text: 'Which matters more, the river or the mill?',
                       versions: ['Which matters more, the river or the mill?'], active: 0}];
    if (step.done) messages.push({index: 1, role: 'assistant', text: step.text, thinking: step.thought,
                                  versions: [step.text], active: 0});
    store.snapshots.set(key, {messages, revision: step.done ? 2 : 1});
    store.noteProgress({operation_id: 'op-think', operation_seq: step.seq,
                        phase: step.done ? 'completed' : 'generating', generated_text: step.text,
                        generated_thinking: step.thought, target_index: 1}, key, !!step.done);
    store.announce(); }"""

FOLD = """() => { const fold = document.querySelector('.forge-assistant-transcript details.forge-assistant-thinking');
    if (!fold) return null;
    const head = fold.querySelector('summary').getBoundingClientRect(), box = fold.getBoundingClientRect();
    return {open: fold.open, live: fold.getAttribute('data-thinking'),
            label: fold.querySelector('.forge-assistant-thinking-label').textContent,
            head: {top: head.top, left: head.left, right: head.right, height: head.height},
            box: {left: box.left, right: box.right},
            revealed: !!forgeAssistant.shell.revealed,
            wanted: localStorage.getItem('forge-assistant:thinking-open')}; }"""


def test_a_replys_thinking_box_is_easy_to_press_and_stays_as_the_reader_left_it(browser):
    """2026-12-08: "Its too hard to tap it. Make it easier tap, and also, it
    should stay open when I open it. The box closes while an active reply is
    being written." The panel makes a reply's bubble again when the reply is
    saved, and the box was made shut each time; its header was one line of
    text. On a real page: a header a button's height across the box, a press
    at its far end that opens it and shows no actions of the message, and the
    box open through more thinking, the answer and the reply saved."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("""() => { localStorage.removeItem('forge-assistant:thinking-open');
            const shell = forgeAssistant.shell; shell.open();
            shell.state.conversationExpanded = true; shell.applyChat(); }""")
        thought = "Let me weigh the river against the mill. "
        page.evaluate(THINKS, {"thought": thought, "text": "", "seq": 2})
        settle(page, 3)
        first = page.evaluate(FOLD)
        assert first is not None and first["open"] is False and first["live"] == "live", first
        assert first["label"] == "Thinking\u2026", first
        assert first["head"]["height"] >= 43.5, first
        assert first["head"]["left"] - first["box"]["left"] <= 2, first
        assert first["box"]["right"] - first["head"]["right"] <= 2, first

        page.mouse.click(first["head"]["right"] - 8, first["head"]["top"] + first["head"]["height"] / 2)
        settle(page, 2)
        pressed = page.evaluate(FOLD)
        assert pressed["open"] is True and pressed["revealed"] is False, pressed
        assert pressed["wanted"] == "open", pressed

        page.evaluate(THINKS, {"thought": thought * 6, "text": "", "seq": 3})
        settle(page, 2)
        page.evaluate(THINKS, {"thought": thought * 6, "text": "The mill", "seq": 4})
        settle(page, 2)
        answering = page.evaluate(FOLD)
        page.evaluate(THINKS, {"thought": thought * 6, "text": "The mill, all year.", "seq": 5,
                               "done": True})
        settle(page, 3)
        written = page.evaluate(FOLD)
        assert answering["open"] is True and answering["label"] == "Thinking", answering
        assert written["open"] is True and written["live"] == "done", written

        page.mouse.click(written["head"]["left"] + 16, written["head"]["top"] + written["head"]["height"] / 2)
        settle(page, 2)
        shut = page.evaluate(FOLD)
        assert shut["open"] is False and shut["wanted"] == "shut", shut
    finally:
        page.close()


def test_a_reading_fills_a_bar_along_the_status_line_and_takes_no_room(browser):
    """2026-12-08: "I would like to have seen some sort of progress dialogue for
    that waiting." On the real panel: while the cache update -- or a reading a
    reply waits on -- says how far it has got (mc_llm_reading), a two-pixel bar
    along the status line's foot is that share of its width; the line is as tall
    with it as without, and the next line takes it away."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.open();
            shell.state.conversationExpanded = true; shell.applyChat(); }""")
        settle(page, 2)
        found = page.evaluate("""() => {
            const shell = forgeAssistant.shell, status = shell.nodes.status;
            const look = () => { const style = getComputedStyle(status);
                return {height: status.getBoundingClientRect().height,
                        image: style.backgroundImage, size: style.backgroundSize,
                        position: style.backgroundPosition, repeat: style.backgroundRepeat}; };
            shell.say('Updating cache…', 'updating');
            const plain = look();
            shell.say('Updating cache… 45% of 26,000 tokens, about 12 s left', 'updating', 0.45);
            const reading = look();
            shell.say('Ready.', 'info');
            return {plain, reading, after: look()}; }""")
        plain, reading, after = found["plain"], found["reading"], found["after"]
        assert plain["image"] == "none" and after["image"] == "none", found
        assert "linear-gradient" in reading["image"], found
        assert reading["size"] == "45% 2px" and reading["repeat"] == "no-repeat", found
        assert reading["position"] == "0% 100%", found
        assert reading["height"] == plain["height"], found
    finally:
        page.close()


def test_typing_and_the_readers_own_presses_and_keys_are_the_only_hands(browser):
    """2026-12-06, after the first build of the rule: "simply entering the
    input field of the send box, it causes the "jump to latest" button to show
    ... it should not be any other event but me touching the screen, dpad, or
    scroll wheel. No other event should un dock it." A text box that fits
    itself to what is typed shrinks for an instant and grows back; with the
    panel as tall as the window lets it be -- a phone with its keyboard up --
    the transcript took that instant's room and kept the scroll the browser
    gave it, a line's height short of the end, and the old rule read that as
    the reader leaving. Typed now, line after line, it stays docked. A press
    held still holds the transcript for as long as it is down, and a key that
    reads back with nothing focused is the reader's hand too."""
    page = open_page(browser, 1200, 330)
    try:
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.open();
            shell.state.conversationExpanded = true; shell.applyChat(); }""")
        page.evaluate(STORED, 24)
        page.evaluate("forgeAssistant.shell.toLatest()")
        settle(page, 6)
        page.wait_for_timeout(100)

        def docked(state) -> bool:
            return state["following"] is True and state["gap"] <= 2 and state["shown"] is False

        assert docked(page.evaluate(DOCK_STATE)), page.evaluate(DOCK_STATE)
        page.click(".forge-assistant-input")
        page.keyboard.type("first line")
        heights = set()
        for line in ("second line", "third line", "fourth", "fifth"):
            page.keyboard.down("Shift")
            page.keyboard.press("Enter")
            page.keyboard.up("Shift")
            page.keyboard.type(line)
            settle(page, 3)
            state = page.evaluate(DOCK_STATE)
            heights.add(state["height"])
            assert docked(state), (line, state)
        assert len(heights) >= 2, ("the box's lines took the transcript's room", heights)
        page.keyboard.type(" and more")
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        settle(page, 4)
        assert docked(page.evaluate(DOCK_STATE)), page.evaluate(DOCK_STATE)

        # A press held still past a hold: a reply drawn meanwhile waits for the
        # press to be let go, and then it is on screen.
        box = page.evaluate("""() => { const r = document.querySelector('.forge-assistant-transcript')
            .getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }""")
        page.mouse.move(*box)
        page.mouse.down()
        page.wait_for_timeout(600)
        page.evaluate(STORED, 26)
        settle(page, 4)
        pressed = page.evaluate(DOCK_STATE)
        assert pressed["following"] is True and pressed["gap"] > 2, pressed
        page.mouse.up()
        page.wait_for_timeout(450)
        settle(page, 4)
        assert docked(page.evaluate(DOCK_STATE)), page.evaluate(DOCK_STATE)

        # A release the page was not told of -- the next move with no button
        # down, a cancelled pointer, the window losing focus -- lets go too.
        count = 26
        for release in ("new PointerEvent('pointermove', {buttons: 0, pointerType: 'mouse'})",
                        "new PointerEvent('pointercancel', {pointerType: 'mouse'})",
                        "new FocusEvent('blur')"):
            page.evaluate("forgeAssistant.shell.pressTranscript({pointerType: 'mouse'})")
            page.evaluate(f"() => window.dispatchEvent({release})")
            page.wait_for_timeout(450)
            count += 2
            page.evaluate(STORED, count)
            settle(page, 4)
            assert docked(page.evaluate(DOCK_STATE)), (release, page.evaluate(DOCK_STATE))

        # A key that reads back with nothing focused scrolls the box last
        # pressed, and goes to the page: the reader's hand all the same.
        page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")
        assert page.evaluate("document.activeElement === document.body")
        page.keyboard.press("PageUp")
        page.wait_for_timeout(450)
        settle(page, 4)
        read = page.evaluate(DOCK_STATE)
        assert read["following"] is False and read["gap"] > 30 and read["shown"] is True, read
    finally:
        page.close()


# The panel's conversation as LLM Studio's draws its own (2026-12-07: "i want
# updated UI for the fly out that matches the new conversation view, and
# ability to resize conversation and input field"): rounded bubbles with the
# speaker's corner tucked in, yours filled a step towards the ink with the
# accent in its edge, the send box a rounded field, the composer's buttons
# pills; and the Aa in the composer's row, whose sliders sit in the
# conversation between its messages and the send box, so both follow them as
# they move.
LOOK_VIEW = {"conversation": {"conversation": {"revision": "r1"}, "messages": [
    {"index": 0, "role": "user", "active": 0, "versions": ["a"],
     "text": "Good morning. Tell me about the harbour."},
    {"index": 1, "role": "assistant", "active": 0, "versions": ["b"],
     "text": "The water goes from grey to gold, and a boat pulls out past the wall."},
    {"index": 2, "role": "user", "active": 0, "versions": ["c"], "text": "And the boats?"},
    {"index": 3, "role": "assistant", "active": 0, "versions": ["d"],
     "text": "Three of them, red and blue, tied to the old wall."},
]}, "selection": {"epoch": "e1"}, "unread": 0, "operation": None}

ACCENT = "rgb(249, 115, 22)"

LOOK = """() => {
    const q = (s) => document.querySelector(s);
    const cs = (n) => getComputedStyle(n);
    const px = (v) => parseFloat(v);
    const rect = (n) => { const r = n.getBoundingClientRect();
        return {top: r.top, bottom: r.bottom, height: r.height}; };
    const mine = q('.forge-assistant-mine'), reply = q('.forge-assistant-reply');
    const input = q('.forge-assistant-input'), send = q('.forge-assistant-send');
    const box = q('.forge-assistant-text-size-box');
    const aa = q('.forge-assistant-text-size');
    return {
        mine: [px(cs(mine).borderBottomLeftRadius), px(cs(mine).borderBottomRightRadius)],
        reply: [px(cs(reply).borderBottomLeftRadius), px(cs(reply).borderBottomRightRadius)],
        fills: [cs(mine).backgroundColor, cs(reply).backgroundColor],
        edges: [cs(mine).borderTopColor, cs(reply).borderTopColor],
        field: px(cs(input).borderTopLeftRadius), typing: px(cs(input).fontSize),
        messages: px(cs(reply).fontSize), leading: px(cs(reply).lineHeight) / px(cs(reply).fontSize),
        pill: px(cs(send).borderTopLeftRadius) >= send.getBoundingClientRect().height / 2,
        box: box ? rect(box) : null, transcript: rect(q('.forge-assistant-transcript')),
        input: rect(input), panel: !q('.forge-assistant-panel').hidden,
        rows: new Set([...q('.forge-assistant-header').querySelectorAll('button')]
            .filter((b) => !b.hidden).map((b) => Math.round(b.getBoundingClientRect().top))).size,
        aa: aa.getBoundingClientRect().width > 0, expanded: aa.getAttribute('aria-expanded'),
        lit: cs(aa).borderTopColor, weight: cs(aa).fontWeight,
        focused: (document.activeElement && document.activeElement.className) || "",
    };
}"""


def test_the_conversation_is_drawn_as_llm_studios_and_aa_sizes_it_in_view(browser):
    page = open_page(browser, 1600, 900)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        # Gradio's own names for the colours, as a theme gives them.
        page.evaluate("""() => { const style = document.body.style;
            style.setProperty('--color-accent', '#f97316');
            style.setProperty('--body-text-color', '#f3f4f6');
            style.setProperty('--background-fill-secondary', '#1f2937'); }""")
        page.add_script_tag(content=(JAVASCRIPT / "mc_text_size.js").read_text(encoding="utf-8"))
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.open();
            shell.state.conversationExpanded = true; shell.applyChat(); }""")
        # The panel draws what its store has once it opens -- nothing, on this
        # page -- and the conversation is drawn after that.
        settle(page, 6)
        page.wait_for_timeout(200)
        page.evaluate("(view) => forgeAssistant.shell.renderTranscript(view)", LOOK_VIEW)
        settle(page, 4)
        drawn = page.evaluate(LOOK)
        assert drawn["mine"][1] < drawn["mine"][0] and drawn["mine"][0] >= 16, drawn
        assert drawn["reply"][0] < drawn["reply"][1] and drawn["reply"][1] >= 16, drawn
        assert drawn["fills"][0] != drawn["fills"][1], "yours and the reply told apart by fill"
        assert drawn["edges"][0] != drawn["edges"][1], "the accent in your edge"
        assert drawn["edges"][0] != ACCENT, "mixed with the border's colour, not the accent itself"
        assert abs(drawn["leading"] - 1.45) < 0.01, drawn
        assert drawn["field"] >= 16 and drawn["typing"] >= 16, drawn
        assert drawn["pill"] is True and drawn["aa"] is True, drawn
        assert drawn["box"] is None and drawn["expanded"] == "false", drawn
        assert drawn["lit"] != ACCENT and drawn["weight"] == "600", drawn
        assert drawn["rows"] == 1, "the header's buttons still on one row"

        # A message tapped for its actions: ringed in the accent, as LLM
        # Studio's is, where an edge alone turning to it was too little to see
        # on your own bubble.
        ring = page.evaluate("""() => { const mine = document.querySelector('.forge-assistant-mine');
            const before = getComputedStyle(mine).boxShadow;
            mine.classList.add('forge-assistant-revealed');
            const after = getComputedStyle(mine).boxShadow;
            mine.classList.remove('forge-assistant-revealed');
            return [before, after]; }""")
        assert ring[0] == "none" and ACCENT in ring[1], ring

        # The status line is quiet unless a reply is on its way.
        quiet = page.evaluate("""() => { const shell = forgeAssistant.shell;
            document.body.style.setProperty('--body-text-color-subdued', '#9ca3af');
            const status = document.querySelector('.forge-assistant-status');
            const panel = getComputedStyle(document.querySelector('.forge-assistant-conversation')).color;
            shell.say('Ready.', 'info');
            const idle = getComputedStyle(status).color;
            shell.nodes.stop.hidden = false;
            const replying = getComputedStyle(status).color;
            shell.say('Not sent.', 'warn');
            const warned = getComputedStyle(status).color;
            shell.nodes.stop.hidden = true;
            return {panel, idle, replying, warned}; }""")
        assert quiet["idle"] == "rgb(156, 163, 175)", quiet
        assert quiet["replying"] == quiet["panel"], quiet
        assert quiet["warned"] == ACCENT, quiet

        page.click(".forge-assistant-text-size")
        settle(page, 3)
        opened = page.evaluate(LOOK)
        assert opened["box"] is not None and opened["expanded"] == "true", opened
        assert opened["lit"] == ACCENT, "Aa lit while its sliders are up"
        assert opened["transcript"]["bottom"] <= opened["box"]["top"], (
            "under the messages, covering none of them", opened)
        assert opened["box"]["bottom"] <= opened["input"]["top"], (
            "over the send box, covering none of it", opened)
        assert opened["transcript"]["height"] > 40 and opened["input"]["height"] > 0, opened
        assert "mc-text-size-range" in opened["focused"], opened

        # The keyboard on the Messages slider, then on Typing's: each size
        # follows on screen while the sliders are up.
        for _ in range(6):
            page.keyboard.press("ArrowRight")
        page.keyboard.press("Tab")
        for _ in range(4):
            page.keyboard.press("ArrowRight")
        settle(page, 3)
        moved = page.evaluate(LOOK)
        assert moved["box"] is not None, moved
        assert moved["messages"] == round(drawn["messages"]) + 6, (drawn, moved)
        assert moved["typing"] == round(drawn["typing"]) + 4, (drawn, moved)

        page.keyboard.press("Escape")
        settle(page, 2)
        escaped = page.evaluate(LOOK)
        assert escaped["box"] is None and escaped["expanded"] == "false", escaped
        assert "forge-assistant-text-size" in escaped["focused"], escaped
        assert escaped["panel"] is True, "Escape was the sliders', not the panel's"

        page.click(".forge-assistant-text-size")
        settle(page, 2)
        middle = page.evaluate("""() => { const r = document.querySelector(
            '.forge-assistant-transcript').getBoundingClientRect();
            return [r.left + r.width / 2, r.top + r.height / 2]; }""")
        page.mouse.click(*middle)
        settle(page, 2)
        pressed = page.evaluate(LOOK)
        assert pressed["box"] is None and pressed["panel"] is True, pressed
        assert pressed["messages"] == moved["messages"], "the sizes stay as they were left"
        assert errors == []
    finally:
        page.close()


def test_a_failed_reply_is_said_in_amber_with_send_again_that_sends_it(browser):
    """2026-12-08: "I submitted a prompt and nothing happened." The reply had
    failed and the panel went back to "Ready." On the real panel and store: the
    line says why, in amber; Send again stands at the line's end, the theme's
    `min-width` on every button taken off it, beside the context meter; a press
    sends the thread's last message again, once, and the button goes."""
    page = open_page(browser, 1600, 900)
    try:
        page.evaluate("""() => { const shell = forgeAssistant.shell; shell.open();
            shell.state.conversationExpanded = true; shell.applyChat(); }""")
        settle(page, 2)
        page.evaluate("""() => {
            const store = forgeAssistant.shell.store;
            window.sent = [];
            // A store that has met its server, which this page has none of.
            store.start = () => Promise.resolve();
            store.look = () => Promise.resolve(null);
            store.refresh = () => Promise.resolve(null);
            store.request = (path, options) => {
                if (path === '/commands') window.sent.push(JSON.parse(options.body));
                return new Promise(() => {});
            };
            Object.assign(store, {ready: true, error: '', connected: false, sleeping: true,
                                  everConnected: true, serverEpoch: 'e'});
            store.selection = Object.assign({}, store.selection, {character: 'Ada', thread: 't1'});
            const messages = [
                {index: 0, role: 'user', text: 'Which matters more?', versions: ['a'], active: 0},
                {index: 1, role: 'assistant', text: 'The river.', versions: ['b'], active: 0},
                {index: 2, role: 'user', text: 'And the mill?', versions: ['c'], active: 0}];
            store.remember(forgeAssistant.conversationKey('Ada', 't1'),
                           {conversation: {revision: 3}, messages,
                            failure: {operation_id: 'op-1',
                                      status: 'The reply failed: The server would not start.'}});
            store.announce(); }""")
        settle(page, 3)
        found = page.evaluate("""() => {
            const shell = forgeAssistant.shell;
            const status = shell.nodes.status, retry = shell.nodes.retry;
            const box = (node) => node.getBoundingClientRect();
            const before = {text: status.textContent, kind: status.dataset.kind,
                            shown: !retry.hidden && box(retry).width > 0,
                            sameRow: Math.abs(box(retry).top - box(status).top) < box(status).height,
                            narrow: box(retry).width < 140,
                            minWidth: getComputedStyle(retry).minWidth};
            retry.click();
            retry.click();
            return {before, sent: window.sent.map((body) => [body.action, body.target]),
                    after: {hidden: retry.hidden}}; }""")
        before = found["before"]
        assert before["text"] == "The reply failed: The server would not start."
        assert before["kind"] == "warn"
        assert before["shown"] and before["sameRow"] and before["narrow"], before
        assert before["minWidth"] in ("0px", "0"), before
        assert found["sent"] == [["resend_from_user", {"index": 2, "version": 0}]]
        assert found["after"]["hidden"] is True
    finally:
        page.close()
