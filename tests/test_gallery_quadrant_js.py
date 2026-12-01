"""Gallery Quadrant's script (javascript/model_chain_gallery_quadrant.js), run
for real in Chromium on a gallery in Gradio 4.40's shape.

The standalone extension's behaviour, carried in: five zones over the preview
(download, leave the preview, Forge's Save, previous, next), an overlay of
five cells drawn once, Gradio's own icon buttons hidden, nothing taken from a
thumbnail or from Gradio's own controls, nothing at all with the setting off
or the lightbox on. And the one change: the top-left zone's destination, a
folder on this machine, posts the picture's URL to the extension's route and
shows the answer in the zone.

Gradio builds the preview as a button inside a button, which the HTML parser
would never allow, so the page builds its gallery through the DOM. Forge's
`saveImage` and `modalImageSwitch` are recorders here; the browser's download
is read off the anchor the script clicks.
"""

from __future__ import annotations

import glob
import json
import os
import urllib.parse
from pathlib import Path

import pytest

import mc_gallery_quadrant as quadrant

sync_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "javascript" / "model_chain_gallery_quadrant.js"
STYLE = ROOT / "style.css"
ORIGIN = "http://forge-quadrant.test"
IMAGE = "/file=/data/outputs/txt2img-images/2026-10-17/00001-42.png"

def host_css(width: int = 600, height: int = 400) -> str:
    """The gallery's preview: a picture ``width`` by ``height`` with a 60 px
    strip of thumbnails under it, as Gradio 4.40 draws it."""
    return f"""
*, ::before, ::after {{ box-sizing: border-box; }}
body {{ margin: 0; background: #111; color: #eee; font: 14px sans-serif; }}
.gradio-gallery {{ position: relative; width: {width + 40}px; margin: 20px; }}
.gradio-gallery > button.preview {{ display: block; width: {width}px; padding: 0; border: 0; background: #222; }}
.gradio-gallery .image-button {{ display: block; width: {width}px; height: {height}px; padding: 0; border: 0; background: #333; }}
.gradio-gallery .image-button img {{ display: block; width: {width}px; height: {height}px; }}
.gradio-gallery .icon-buttons {{ position: absolute; top: 4px; right: 4px; z-index: 30; }}
.gradio-gallery .thumbnails {{ display: flex; height: 60px; }}
.gradio-gallery .thumbnail-item {{ width: 60px; height: 60px; }}
"""


HOST_CSS = host_css()

# The gallery in Gradio 4.40's preview shape: button.preview > (.icon-buttons,
# button.image-button > img, .thumbnails). Built through the DOM, because
# the parser closes a button at the next button.
BUILD_GALLERY = """
function buildGallery(id, preview) {
    const gallery = document.createElement("div");
    gallery.id = id;
    gallery.className = "block gradio-gallery";
    if (preview) {
        const button = document.createElement("button");
        button.className = "preview";
        const icons = document.createElement("div");
        icons.className = "icon-buttons";
        ["Download", "Clear"].forEach((label) => {
            const icon = document.createElement("button");
            icon.setAttribute("aria-label", label);
            icon.textContent = label[0];
            icon.addEventListener("click", () => { window.iconClicks.push(label); });
            icons.appendChild(icon);
        });
        const image = document.createElement("button");
        image.className = "image-button";
        const img = document.createElement("img");
        img.src = %(image)s;
        img.alt = "";
        image.appendChild(img);
        const thumbs = document.createElement("div");
        thumbs.className = "thumbnails";
        [1, 2].forEach((n) => {
            const thumb = document.createElement("button");
            thumb.className = "thumbnail-item";
            thumb.textContent = String(n);
            thumb.addEventListener("click", () => { window.thumbClicks.push(n); });
            thumbs.appendChild(thumb);
        });
        button.appendChild(icons);
        button.appendChild(image);
        button.appendChild(thumbs);
        gallery.appendChild(button);
    } else {
        const grid = document.createElement("div");
        grid.className = "grid-wrap";
        const thumb = document.createElement("button");
        thumb.className = "thumbnail-item";
        thumb.textContent = "g";
        grid.appendChild(thumb);
        gallery.appendChild(grid);
    }
    document.body.appendChild(gallery);
}
"""


def page_html(opts: dict, css: str = HOST_CSS) -> str:
    build = BUILD_GALLERY % {"image": json.dumps(ORIGIN + IMAGE)}
    return f"""<!doctype html><html><head><meta charset="utf-8">
<style>{css}</style>
<link rel="stylesheet" href="/style.css">
</head><body>
<script>
function gradioApp() {{ return document; }}
var opts = {json.dumps(opts)};
const hooks = {{after: []}};
function onAfterUiUpdate(fn) {{ hooks.after.push(fn); }}
window.calls = []; window.downloads = []; window.documentClicks = 0;
window.iconClicks = []; window.thumbClicks = [];
function saveImage() {{ window.calls.push("saveImage"); }}
function modalImageSwitch(n) {{ window.calls.push("modalImageSwitch:" + n); }}
HTMLAnchorElement.prototype.click = function () {{ window.downloads.push(this.download); }};
document.addEventListener("click", (event) => {{
    // Only a click on the picture: the script's own press of Gradio's Clear
    // is a click that bubbles here too.
    if (event.target.closest && event.target.closest(".image-button")) window.documentClicks += 1;
}});
{build}
buildGallery("txt2img_gallery", true);
buildGallery("img2img_gallery", false);
</script>
<script src="/javascript/model_chain_gallery_quadrant.js"></script>
</body></html>"""


ON = {quadrant.OPT_ENABLED: True, quadrant.OPT_DESTINATION: quadrant.DESTINATION_BROWSER,
      quadrant.OPT_FOLDER: "", "js_modal_lightbox": False}

# A tiny PNG, for the browser download's fetch.
PNG = (b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)


def _launch(playwright):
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


class Served:
    """The page, the stylesheet, the script, the picture, and the route --
    the route answering as the test plans, and keeping what was posted."""

    def __init__(self, html: str):
        self.html = html
        self.answer = {"status": 200, "body": {"ok": True, "name": "00001-42.png", "path": "/keep/00001-42.png"}}
        self.posted = []

    def __call__(self, route):
        request = route.request
        path = urllib.parse.urlsplit(request.url).path
        if path == "/":
            route.fulfill(status=200, content_type="text/html", body=self.html)
        elif path == "/style.css":
            route.fulfill(status=200, content_type="text/css", body=STYLE.read_text(encoding="utf-8"))
        elif path.startswith("/javascript/") and (ROOT / path[1:]).is_file():
            route.fulfill(status=200, content_type="text/javascript",
                          body=(ROOT / path[1:]).read_text(encoding="utf-8"))
        elif path.startswith("/file="):
            route.fulfill(status=200, content_type="image/png", body=PNG)
        elif path == quadrant.ROUTE:
            self.posted.append({"method": request.method, "body": request.post_data,
                                "type": request.headers.get("content-type", "")})
            route.fulfill(status=self.answer["status"], content_type="application/json",
                          body=json.dumps(self.answer["body"]))
        else:
            route.fulfill(status=404, body="")


def open_page(browser, opts=None, css=HOST_CSS, viewport=None, **context):
    page = browser.new_page(viewport=viewport or {"width": 900, "height": 700}, **context)
    served = Served(page_html(dict(ON, **(opts or {})), css))
    page.route(ORIGIN + "/**", served)
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!window.mcGalleryQuadrant")
    update(page)
    return page, served


def update(page, times: int = 1):
    for _ in range(times):
        page.evaluate("hooks.after.forEach((fn) => fn())")


STATE = """() => {
    const gallery = document.querySelector("#txt2img_gallery");
    const preview = gallery.querySelector("button.preview");
    const overlays = [...document.querySelectorAll(".gqa-overlay")];
    const cells = overlays.length ? [...overlays[0].querySelectorAll(".gqa-cell")] : [];
    const icons = gallery.querySelector(".icon-buttons");
    return {
        overlays: overlays.length,
        cells: cells.map((cell) => ({cls: cell.className, text: cell.textContent})),
        attached: gallery.dataset.gqaAttached || "", marked: preview.dataset.gqaOverlay || "",
        iconsDisplay: getComputedStyle(icons).display,
        overlayPointer: overlays.length ? getComputedStyle(overlays[0]).pointerEvents : "",
        calls: window.calls, downloads: window.downloads, documentClicks: window.documentClicks,
        iconClicks: window.iconClicks, thumbClicks: window.thumbClicks,
    };
}"""

ZONES = """() => {
    const image = document.querySelector("#txt2img_gallery .image-button").getBoundingClientRect();
    const preview = document.querySelector("#txt2img_gallery button.preview").getBoundingClientRect();
    const overlay = document.querySelector(".gqa-overlay").getBoundingClientRect();
    const cells = [...document.querySelector(".gqa-overlay").querySelectorAll(".gqa-cell")].map((cell) => {
        const r = cell.getBoundingClientRect();
        return {cls: cell.className.split(" ")[1], left: r.left - preview.left, top: r.top - preview.top,
                right: r.right - preview.left, bottom: r.bottom - preview.top,
                zone: window.mcGalleryQuadrant.zoneAt((r.left + r.right) / 2 - image.left,
                                                      (r.top + r.bottom) / 2 - image.top,
                                                      image.width, image.height)};
    });
    return {width: preview.width, height: preview.height, image: {width: image.width, height: image.height},
            overlay: {left: overlay.left - preview.left, top: overlay.top - preview.top,
                      width: overlay.width, height: overlay.height}, cells};
}"""


def click_image(page, x, y):
    page.click("#txt2img_gallery .image-button", position={"x": x, "y": y})


class TestTheOverlay:
    def test_drawn_once_with_the_five_zones_in_order_and_gradios_icons_hidden(self, browser):
        page, _ = open_page(browser)
        update(page, 2)
        found = page.evaluate(STATE)

        assert found["overlays"] == 1, "one overlay, however many updates"
        assert [cell["cls"] for cell in found["cells"]] == [
            "gqa-cell gqa-tl", "gqa-cell gqa-tm", "gqa-cell gqa-tr", "gqa-cell gqa-bl", "gqa-cell gqa-br"]
        assert [cell["text"] for cell in found["cells"]] == [
            "⬇ Download", "✕ Unfocus", "💾 Save", "◀ Prev", "Next ▶"]
        assert found["attached"] == "true" and found["marked"] == "true"
        assert found["iconsDisplay"] == "none", "Gradio's own Download and Clear, hidden"
        assert found["overlayPointer"] == "none", "the overlay takes no pointer; the clicks reach the preview"
        page.close()

    def test_the_cells_cover_the_zones_the_clicks_are_read_by(self, browser):
        """The overlay is the preview button's grid, as the standalone drew it:
        thirds and halves of the preview's width, two rows of its height --
        which, with the thumbnail strip inside the preview under the picture,
        is a little more than the picture's. The clicks are read against the
        picture; each cell's centre lands in its own zone."""
        page, _ = open_page(browser)
        found = page.evaluate(ZONES)
        w, h = found["width"], found["height"]
        assert (w, h) == (600, 460) and found["image"] == {"width": 600, "height": 400}
        assert found["overlay"] == {"left": 0, "top": 0, "width": w, "height": h}, "the whole preview"
        boxes = {cell["cls"]: cell for cell in found["cells"]}
        expected = {"gqa-tl": (0, 0, w / 3, h / 2), "gqa-tm": (w / 3, 0, 2 * w / 3, h / 2),
                    "gqa-tr": (2 * w / 3, 0, w, h / 2), "gqa-bl": (0, h / 2, w / 2, h),
                    "gqa-br": (w / 2, h / 2, w, h)}
        for cls, (left, top, right, bottom) in expected.items():
            box = boxes[cls]
            assert abs(box["left"] - left) <= 1 and abs(box["top"] - top) <= 1, (cls, box)
            assert abs(box["right"] - right) <= 1 and abs(box["bottom"] - bottom) <= 1, (cls, box)
        assert [cell["zone"] for cell in found["cells"]] == [0, 1, 2, 3, 4], "each cell's centre is its zone"
        page.close()


class TestTheZones:
    def test_each_zone_does_its_action_and_the_click_goes_no_further(self, browser):
        page, _ = open_page(browser)
        click_image(page, 100, 100)                       # top-left: the browser download
        page.wait_for_function("window.downloads.length === 1")
        click_image(page, 300, 100)                       # top-middle: leave the preview
        click_image(page, 500, 100)                       # top-right: Forge's Save
        click_image(page, 150, 300)                       # bottom-left: previous
        click_image(page, 450, 300)                       # bottom-right: next
        found = page.evaluate(STATE)

        assert found["downloads"] == ["00001-42.png"]
        assert found["iconClicks"] == ["Clear"], "the preview left through Gradio's own Clear"
        assert found["calls"] == ["saveImage", "modalImageSwitch:-1", "modalImageSwitch:1"]
        assert found["documentClicks"] == 0, "a click in a zone reaches nothing behind the gallery"
        page.close()

    def test_a_thumbnail_and_the_grid_are_left_to_gradio(self, browser):
        page, _ = open_page(browser)
        page.click("#txt2img_gallery .thumbnail-item >> nth=1")
        page.click("#img2img_gallery .thumbnail-item")
        found = page.evaluate(STATE)

        assert found["thumbClicks"] == [2]
        assert found["calls"] == [] and found["downloads"] == []
        assert page.evaluate("window.thumbClicks.length") == 1 and found["documentClicks"] == 0
        page.close()

    def test_off_or_with_the_lightbox_nothing_is_drawn_or_taken(self, browser):
        for opts in ({quadrant.OPT_ENABLED: False}, {"js_modal_lightbox": True}):
            page, _ = open_page(browser, opts)
            update(page, 2)
            click_image(page, 100, 100)
            found = page.evaluate(STATE)

            assert found["overlays"] == 0 and found["marked"] == "", opts
            assert found["calls"] == [] and found["downloads"] == [], opts
            assert found["documentClicks"] == 1, "the click went on to the page"
            page.close()


class TestTheFolderDestination:
    FOLDER = {quadrant.OPT_DESTINATION: quadrant.DESTINATION_FOLDER, quadrant.OPT_FOLDER: "keep"}

    def test_the_top_left_zone_posts_the_picture_and_shows_only_the_taps_flash(self, browser):
        """"I don't want there to be any dialogue when I tap, I just want the
        transparent tap indication": the save shows nothing but the zone's own
        highlight, like the top-right zone's Save; the title never changes."""
        page, served = open_page(browser, self.FOLDER)
        assert page.evaluate(STATE)["cells"][0]["text"] == "⬇ Folder", "the zone says where it saves"
        page.evaluate("""() => {
            window.texts = new Set();
            const cell = document.querySelector('.gqa-tl');
            new MutationObserver(() => window.texts.add(cell.textContent)).observe(cell, {childList: true, characterData: true, subtree: true});
        }""")

        click_image(page, 100, 100)
        for _ in range(50):
            if served.posted:
                break
            page.wait_for_timeout(100)
        page.wait_for_timeout(1600)

        assert served.posted and served.posted[0]["method"] == "POST"
        assert json.loads(served.posted[0]["body"]) == {"src": ORIGIN + IMAGE}
        assert served.posted[0]["type"].startswith("application/json")
        assert page.evaluate("document.querySelector('.gqa-tl').textContent") == "⬇ Folder"
        assert page.evaluate("[...window.texts]") == [], "no words were ever written into the zone"
        assert page.evaluate("document.querySelector('.gqa-tl').className") == "gqa-cell gqa-tl", "no result class lingers"
        assert page.evaluate("window.downloads") == [], "no browser download"
        page.close()

    def test_a_refusal_tints_the_zone_for_a_moment_and_says_why_on_the_console(self, browser):
        page, served = open_page(browser, self.FOLDER)
        served.answer = {"status": 400, "body": {"ok": False, "error": "No folder is set."}}
        errors = []
        page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)

        click_image(page, 100, 100)
        page.wait_for_function("document.querySelector('.gqa-tl').classList.contains('gqa-refused-visible')")

        assert page.evaluate("document.querySelector('.gqa-tl').textContent") == "⬇ Folder", "no words in the zone"
        page.wait_for_timeout(250)  # the cell's 0.12 s background transition
        assert page.evaluate("getComputedStyle(document.querySelector('.gqa-tl')).backgroundColor") == "rgba(170, 30, 30, 0.55)"
        page.wait_for_function("!document.querySelector('.gqa-tl').classList.contains('gqa-refused-visible')", timeout=3000)
        assert any("No folder is set." in text for text in errors), errors
        page.close()

    def test_the_title_follows_the_setting_without_a_reload(self, browser):
        page, _ = open_page(browser)
        assert page.evaluate(STATE)["cells"][0]["text"] == "⬇ Download"
        page.evaluate("(name) => { opts[name] = %s; }" % json.dumps(quadrant.DESTINATION_FOLDER),
                      quadrant.OPT_DESTINATION)
        update(page)
        assert page.evaluate(STATE)["cells"][0]["text"] == "⬇ Folder"
        page.evaluate("(name) => { opts[name] = %s; }" % json.dumps(quadrant.DESTINATION_BROWSER),
                      quadrant.OPT_DESTINATION)
        update(page)
        assert page.evaluate(STATE)["cells"][0]["text"] == "⬇ Download"
        page.close()


class TestBesideTheStandalone:
    def test_a_second_copy_of_the_script_skips_a_gallery_already_marked(self, browser):
        """The standalone extension, still enabled, loads the same script under
        its own name: whichever reaches a gallery first marks it, and the
        other skips it, so one overlay is drawn and one action taken."""
        page, _ = open_page(browser)
        page.add_script_tag(content=SCRIPT.read_text(encoding="utf-8"))
        page.wait_for_function("hooks.after.length === 2")
        update(page)
        click_image(page, 500, 100)
        found = page.evaluate(STATE)

        assert found["overlays"] == 1
        assert found["calls"] == ["saveImage"], "one action, not two"
        page.close()


class TestTheContract:
    def test_the_script_and_python_name_the_same_options_and_route(self, browser):
        page, _ = open_page(browser)
        names = page.evaluate("window.mcGalleryQuadrant")

        assert names["OPT_ENABLED"] == quadrant.OPT_ENABLED
        assert names["OPT_DESTINATION"] == quadrant.OPT_DESTINATION
        assert names["DESTINATION_FOLDER"] == quadrant.DESTINATION_FOLDER
        assert names["ROUTE"] == quadrant.ROUTE
        assert names["OPT_PAD"] == quadrant.OPT_PAD
        page.close()

    def test_the_stylesheet_carries_the_standalones_section(self):
        css = STYLE.read_text(encoding="utf-8")
        start = css.index("Model Chain -- Gallery Quadrant")
        section = css[start:]
        for cls in (".gqa-overlay", ".gqa-tl", ".gqa-tm", ".gqa-tr", ".gqa-bl", ".gqa-br", ".gqa-cell",
                    ".gqa-titles-visible", ".gqa-highlight-visible", ".gqa-refused-visible",
                    ".gqa-pad", ".gqa-grip"):
            assert cls in section, cls
        assert ".gqa-result-visible" not in section, "a save's result is no longer written into the zone"
        assert ".gradio-gallery > button.preview .icon-buttons" in section


# --------------------------------------------------------------------------- #
# The pad
# --------------------------------------------------------------------------- #

#: A wide preview: the gallery alone across the window, as it is with the
#: settings column in the Forge Assistant's panel -- 1200 by 560 with its
#: thumbnails, more than half again as wide as it is tall.
WIDE = host_css(1200, 500)
WIDE_VIEW = {"width": 1300, "height": 800}

PAD = """() => {
    const preview = document.querySelector("#txt2img_gallery button.preview").getBoundingClientRect();
    const image = document.querySelector("#txt2img_gallery .image-button").getBoundingClientRect();
    const overlay = document.querySelector(".gqa-overlay");
    const box = overlay.getBoundingClientRect();
    const grip = overlay.querySelector(".gqa-grip");
    const g = grip.getBoundingClientRect();
    const cells = {};
    overlay.querySelectorAll(".gqa-cell").forEach((cell) => {
        const r = cell.getBoundingClientRect();
        cells[cell.className.split(" ")[1]] = {x: (r.left + r.right) / 2, y: (r.top + r.bottom) / 2,
                                                color: getComputedStyle(cell).color,
                                                lit: cell.classList.contains("gqa-highlight-visible")};
    });
    return {pad: overlay.classList.contains("gqa-pad"), side: overlay.dataset.side || "",
            pointer: getComputedStyle(overlay).pointerEvents, transform: overlay.style.transform,
            left: box.left - preview.left, right: preview.right - box.right, width: box.width,
            top: box.top - image.top, bottom: image.bottom - box.bottom,
            gripShown: getComputedStyle(grip).display !== "none", grip: {x: (g.left + g.right) / 2, y: (g.top + g.bottom) / 2,
                                                                        height: g.height},
            image: {x: (image.left + image.right) / 2, y: (image.top + image.bottom) / 2},
            preview: {left: preview.left, right: preview.right, width: preview.width},
            cells, kept: localStorage.getItem("mc-gallery-quadrant:pad-side")};
}"""


def open_wide(browser, opts=None, **context):
    return open_page(browser, opts, css=WIDE, viewport=WIDE_VIEW, **context)


def pad(page):
    return page.evaluate(PAD)


def drag_grip(page, by, steps=8, hold_ms=0):
    found = pad(page)
    page.mouse.move(found["grip"]["x"], found["grip"]["y"])
    page.mouse.down()
    page.mouse.move(found["grip"]["x"] + by, found["grip"]["y"], steps=steps)
    middle = pad(page)
    if hold_ms:
        page.wait_for_timeout(hold_ms)
    page.mouse.up()
    page.wait_for_timeout(100)
    return middle


class TestThePad:
    """Asked for on 2026-12-01, with the settings column in the Forge
    Assistant's panel and the gallery the width of the window: "the gallery
    buttons overlay ... was never meant for that wide of a page ... allow the
    user to drag the section of buttons that lives as the overlay from side
    left or right side, it doesnt need to be full width"."""

    def test_a_wide_preview_with_a_mouse_has_the_zones_as_a_pad_at_the_right(self, browser):
        page, _ = open_wide(browser)
        page.wait_for_timeout(300)  # the cells' 0.12 s colour transition
        found = pad(page)

        assert found["pad"] and found["side"] == "right", found
        assert found["width"] == 240 and found["right"] == 8, "a column 240 px wide, 8 px in from the right"
        assert found["top"] == 8 and found["bottom"] == 8, "over the picture's part of the preview, the thumbnails clear"
        assert found["gripShown"] and found["grip"]["height"] == 18
        assert found["pointer"] == "auto", "the pad takes the pointer; the rest of the preview is Gradio's"
        for cls in ("gqa-tl", "gqa-tm", "gqa-tr", "gqa-bl", "gqa-br"):
            assert found["cells"][cls]["color"] == "rgba(255, 255, 255, 0.85)", "always drawn, so it can be found"
        # The same five zones in the same places, within the pad.
        cells = found["cells"]
        assert cells["gqa-tl"]["x"] < cells["gqa-tm"]["x"] < cells["gqa-tr"]["x"]
        assert cells["gqa-bl"]["x"] < cells["gqa-br"]["x"] and cells["gqa-tl"]["y"] < cells["gqa-bl"]["y"]
        page.close()

    def test_each_zone_in_the_pad_does_its_action_and_the_click_goes_no_further(self, browser):
        page, _ = open_wide(browser)
        cells = pad(page)["cells"]
        page.mouse.click(cells["gqa-tl"]["x"], cells["gqa-tl"]["y"])
        page.wait_for_function("window.downloads.length === 1")
        for cls in ("gqa-tm", "gqa-tr", "gqa-bl", "gqa-br"):
            page.mouse.click(cells[cls]["x"], cells[cls]["y"])
        found = page.evaluate(STATE)

        assert found["downloads"] == ["00001-42.png"]
        assert found["iconClicks"] == ["Clear"]
        assert found["calls"] == ["saveImage", "modalImageSwitch:-1", "modalImageSwitch:1"]
        assert found["documentClicks"] == 0
        page.close()

    def test_the_rest_of_the_picture_does_nothing(self, browser):
        """Taken, so it never leaves the preview by surprise as Gradio's own
        click on the picture would, and nothing else is done."""
        page, _ = open_wide(browser)
        found = pad(page)
        page.mouse.click(found["image"]["x"], found["image"]["y"])           # the middle
        page.mouse.click(found["preview"]["left"] + 100, found["image"]["y"])  # the far side
        state = page.evaluate(STATE)

        assert state["calls"] == [] and state["downloads"] == [] and state["iconClicks"] == []
        assert state["documentClicks"] == 0
        page.close()

    def test_the_thumbnails_are_still_gradios(self, browser):
        page, _ = open_wide(browser)
        page.click("#txt2img_gallery .thumbnail-item >> nth=1")

        assert page.evaluate("window.thumbClicks") == [2]
        assert page.evaluate("window.calls") == []
        page.close()

    def test_the_grip_drags_the_pad_and_it_goes_to_the_nearer_side(self, browser):
        page, _ = open_wide(browser)
        middle = drag_grip(page, -300)
        assert middle["transform"] == "translateX(-300px)", "the pad follows the drag"
        stayed = pad(page)
        assert stayed["side"] == "right" and stayed["right"] == 8 and stayed["transform"] == "", \
            "let go nearer its own side, it goes back there"

        drag_grip(page, -800)
        moved = pad(page)
        assert moved["side"] == "left" and moved["left"] == 8 and moved["transform"] == "", moved
        assert moved["kept"] == "left", "the side is kept for the browser"
        state = page.evaluate(STATE)
        assert state["calls"] == [] and state["iconClicks"] == [] and state["downloads"] == [], \
            "a drag is no zone's press"

        drag_grip(page, 2000)
        back = pad(page)
        assert back["side"] == "right" and back["right"] == 8, "and back, held inside the preview on the way"
        page.close()

    def test_a_drag_let_go_over_where_the_grip_lands_is_no_click_on_it(self, browser):
        """The click a drag ends with is the drag's: let go just where the
        left pad's grip will be, it is not a click that sends it back."""
        page, _ = open_wide(browser)
        found = pad(page)
        target = found["preview"]["left"] + 8 + 120
        drag_grip(page, target - found["grip"]["x"])
        page.wait_for_timeout(300)

        assert pad(page)["side"] == "left" and pad(page)["left"] == 8
        page.close()

    def test_a_drag_never_leaves_the_preview(self, browser):
        page, _ = open_wide(browser)
        middle = drag_grip(page, 3000)
        assert middle["transform"] == "translateX(0px)", "already at the right: nowhere further to go"
        middle = drag_grip(page, -3000)
        assert middle["left"] == 8, "held 8 px inside the preview's left edge"
        page.close()

    def test_a_click_on_the_grip_sends_the_pad_to_the_other_side(self, browser):
        page, _ = open_wide(browser)
        found = pad(page)
        page.mouse.click(found["grip"]["x"], found["grip"]["y"])
        assert pad(page)["side"] == "left" and pad(page)["left"] == 8
        found = pad(page)
        page.mouse.click(found["grip"]["x"], found["grip"]["y"])
        assert pad(page)["side"] == "right" and pad(page)["kept"] == "right"
        assert page.evaluate("window.calls") == [] and page.evaluate("window.iconClicks") == []
        page.close()

    def test_the_side_is_kept_for_the_next_page(self, browser):
        page, _ = open_wide(browser)
        found = pad(page)
        page.mouse.click(found["grip"]["x"], found["grip"]["y"])
        page.reload()
        page.wait_for_function("!!window.mcGalleryQuadrant")
        update(page)

        assert pad(page)["side"] == "left" and pad(page)["left"] == 8
        page.close()

    def test_a_zone_is_lit_only_inside_the_pad_and_by_the_pads_own_cells(self, browser):
        """Read where the two disagree: the picture's top left, which is the
        whole preview's top-left zone, lights nothing; the pad's top-left
        cell, at the whole preview's top right, lights its own cell."""
        page, _ = open_wide(browser)
        found = pad(page)
        page.mouse.move(found["preview"]["left"] + 200, found["image"]["y"] - 150, steps=4)
        assert not any(cell["lit"] for cell in pad(page)["cells"].values()), "the picture outside the pad lights nothing"
        page.mouse.move(found["cells"]["gqa-tl"]["x"], found["cells"]["gqa-tl"]["y"], steps=4)
        lit = pad(page)["cells"]
        assert lit["gqa-tl"]["lit"] and not lit["gqa-tr"]["lit"], lit
        page.close()

    def test_a_narrow_preview_keeps_the_whole_preview(self, browser):
        page, _ = open_page(browser)
        found = page.evaluate(ZONES)

        assert not page.evaluate("document.querySelector('.gqa-overlay').classList.contains('gqa-pad')")
        assert found["overlay"]["width"] == found["width"]
        page.close()

    @pytest.mark.parametrize("width, height", [(1000, 840), (800, 400)])
    def test_a_preview_too_tall_or_too_narrow_keeps_the_whole_preview(self, browser, width, height):
        """1000 by 900 is the split view's column on a large screen, wide
        but no wider than it is tall; 800 by 460 is wide for its height but
        narrow."""
        page, _ = open_page(browser, css=host_css(width, height), viewport=WIDE_VIEW)

        assert not pad(page)["pad"]
        page.close()

    def test_a_gallery_the_standalone_listens_to_keeps_the_whole_preview(self, browser):
        """Its listener reads the whole preview, so a pad there would show
        zones its clicks are not read by."""
        page, _ = open_wide(browser)
        assert pad(page)["pad"]
        page.evaluate("delete document.querySelector('#txt2img_gallery').dataset.gqaPads")
        update(page)

        assert not pad(page)["pad"]
        page.close()

    def test_the_setting_off_keeps_the_whole_preview(self, browser):
        page, _ = open_wide(browser, {quadrant.OPT_PAD: False})
        found = page.evaluate(ZONES)

        assert not pad(page)["pad"] and found["overlay"]["width"] == found["width"]
        assert pad(page)["pointer"] == "none"
        page.close()

    def test_a_touch_screen_keeps_the_whole_preview(self, browser):
        page, _ = open_wide(browser, has_touch=True, is_mobile=True)

        assert page.evaluate("matchMedia('(hover: hover) and (pointer: fine)').matches") is False
        assert not pad(page)["pad"]
        page.close()

    def test_the_pad_follows_the_preview_s_width(self, browser):
        page, _ = open_wide(browser)
        page.evaluate("document.querySelector('#txt2img_gallery > button.preview').style.width = '600px'")
        page.wait_for_function("!document.querySelector('.gqa-overlay').classList.contains('gqa-pad')")
        page.evaluate("document.querySelector('#txt2img_gallery > button.preview').style.width = ''")
        page.wait_for_function("document.querySelector('.gqa-overlay').classList.contains('gqa-pad')")
        page.close()

    def test_an_update_on_a_settled_page_changes_nothing(self, browser):
        """Forge runs every after-update callback a quarter second after any
        change to the page, so one that writes on every run is a loop
        (CLAUDE.md's trap)."""
        page, _ = open_wide(browser)
        update(page)
        page.evaluate("""() => {
            window.changes = [];
            new MutationObserver((records) => window.changes.push(...records.map((r) => r.type + ":" + r.attributeName)))
                .observe(document.body, {childList: true, subtree: true, attributes: true});
        }""")
        update(page, 3)
        page.wait_for_timeout(100)

        assert page.evaluate("window.changes") == []
        page.close()
