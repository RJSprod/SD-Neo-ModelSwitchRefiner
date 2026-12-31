"""MOSS Ref Fast's page script (javascript/mc_moss_ref.js), in Chromium: its download on the
Settings page -- asked only once the row is seen, asked again only while it downloads, its
progress, Cancel, and a failure said and handed to the log -- and its accordion's Last image,
with Conversation+'s own full-screen view."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

sync_api = pytest.importorskip("playwright.sync_api")

import mc_moss_ref_setup as setup  # noqa: E402
from test_llm_studio_sheet_taps_js import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
:root { --body-text-color: #222; --color-accent: rgb(255, 124, 0); --border-color-primary: #ccc;
        --color-red-500: rgb(239, 68, 68); }
.gradio-container-4-40-0 button { padding: 0; }
#settings .settings-info { max-width: 48em; border: 1px dotted #777; padding: 1em; }
</style><script>
window.shown = []; window.mcShown = {say: (text, kind, where) => shown.push([text, kind, where])};
</script></head><body><div class="gradio-container-4-40-0"><div id="settings">
<div id="tab" style="display: %s"><div id="setting_model_chain_moss_ref_setup" class="settings-info">%s</div></div>
</div></div><script src="/s.js"></script><link rel="stylesheet" href="/style.css"></body></html>"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture
def opened(browser):
    pages = []

    def opener(answers, display="block"):
        """A page whose server gives ``answers`` in turn, the last again and again."""
        page = browser.new_page()
        pages.append(page)
        page.asked = []

        def serve(route):
            path = route.request.url.split("test", 1)[1]
            if path == "/":
                return route.fulfill(content_type="text/html", body=PAGE % (display, setup.markup()))
            if path == "/s.js":
                return route.fulfill(content_type="text/javascript",
                                     body=(ROOT / "javascript" / "mc_moss_ref.js").read_text(encoding="utf-8"))
            if path == "/style.css":
                return route.fulfill(content_type="text/css", body=(ROOT / "style.css").read_text(encoding="utf-8"))
            if not path.startswith(setup.PREFIX):
                return route.fulfill(status=404)
            page.asked.append((route.request.method, path[len(setup.PREFIX):]))
            answer = answers.pop(0) if len(answers) > 1 else answers[0]
            status = answer.pop("status", 200) if isinstance(answer, dict) and "status" in answer else 200
            return route.fulfill(status=status, content_type="application/json", body=json.dumps(answer))

        page.route("**/*", serve)
        page.goto("http://test/")
        return page

    yield opener
    for page in pages:
        page.close()


def said(state="idle", **more):
    return dict({"ok": True, "installed": False, "adapters": [], "total": 429612104, "done": 0, "sharpener": True, "masks": True,
                 "source": setup.SOURCE, "state": state, "message": ""}, **more)


def line(page):
    return page.locator(".mc-moss-ref-line")


def test_it_asks_only_once_the_row_is_seen(opened):
    page = opened([said()], display="none")
    page.wait_for_timeout(300)
    assert page.asked == []
    page.evaluate("document.getElementById('tab').style.display = 'block'")
    sync_api.expect(line(page)).to_have_text("Not downloaded yet.")
    page.wait_for_timeout(1300)
    assert page.asked == [("GET", "")]  # and not again while nothing downloads


def test_a_download_shows_how_far_it_is_and_ends_ready(opened):
    page = opened([said(), said("running"), said("running", done=214806052),
                   said(installed=True, adapters=["a.safetensors"])])
    press, stop = page.locator(".mc-moss-ref-download"), page.locator(".mc-moss-ref-cancel")
    sync_api.expect(press).to_be_visible()
    sync_api.expect(stop).to_be_hidden()
    assert page.evaluate("getComputedStyle(document.querySelector('.mc-moss-ref-download')).paddingLeft") == "16px"
    press.click()
    sync_api.expect(stop).to_be_visible()
    sync_api.expect(line(page)).to_have_text("Downloading… 215 of 430 MB")
    assert page.evaluate("document.querySelector('.mc-moss-ref-fill').style.width") == "50%"
    sync_api.expect(line(page)).to_contain_text("Ready: turn on MOSS Ref Fast on Txt2Img")
    sync_api.expect(press).to_be_hidden()
    sync_api.expect(stop).to_be_hidden()
    assert page.asked == [("GET", ""), ("POST", "/download"), ("GET", ""), ("GET", "")]
    assert page.evaluate("shown") == []


def test_an_older_adapter_is_offered_the_newer_one(opened):
    page = opened([said(installed=True, newest=False, adapters=["old.safetensors"]),
                   said(installed=True, newest=True, adapters=["new.safetensors", "old.safetensors"])])
    press = page.locator(".mc-moss-ref-download")
    sync_api.expect(line(page)).to_contain_text("You have an older adapter.")
    sync_api.expect(press).to_have_text("Download the newer one (430 MB)")
    press.click()
    sync_api.expect(line(page)).to_contain_text("press ↻ beside Adapter")
    sync_api.expect(press).to_be_hidden()


def test_the_sharpener_alone_is_offered_beside_an_adapter(opened):
    page = opened([said(installed=True, newest=True, sharpener=False, total=2912986478, adapters=["a.safetensors"]),
                   said(installed=True, newest=True, adapters=["a.safetensors"], total=0)])
    press = page.locator(".mc-moss-ref-download")
    sync_api.expect(line(page)).to_have_text("Ready to download: SeedVR2 sharpens the reference picture and is what "
                                             "@upscale runs. Everything else is here.")
    sync_api.expect(press).to_have_text("Download (2913 MB)")
    press.click()
    sync_api.expect(line(page)).to_contain_text("Ready: turn on MOSS Ref Fast")
    sync_api.expect(press).to_be_hidden()


def test_what_mask_needs_alone_is_offered_too(opened):
    page = opened([said(installed=True, newest=True, masks=False, total=897897416, adapters=["a.safetensors"])])
    sync_api.expect(line(page)).to_have_text("Ready to download: SAM2 outlines what @mask finds. Everything else is here.")
    sync_api.expect(page.locator(".mc-moss-ref-download")).to_have_text("Download (898 MB)")


def test_cancel_stops_it_and_download_is_there_again(opened):
    page = opened([said("running", done=5000000), said(message="Stopped. Download goes on from where it was.")])
    page.locator(".mc-moss-ref-cancel").click()
    sync_api.expect(line(page)).to_have_text("Stopped. Download goes on from where it was.")
    assert ("POST", "/cancel") in page.asked
    sync_api.expect(page.locator(".mc-moss-ref-download")).to_be_enabled()


def test_a_failure_is_red_and_goes_to_the_log_once(opened):
    page = opened([said(), dict(said(), status=507, error="There is not enough room.")])
    page.locator(".mc-moss-ref-download").click()
    sync_api.expect(line(page)).to_have_text("There is not enough room.")
    assert page.evaluate("getComputedStyle(document.querySelector('.mc-moss-ref-line')).color") == "rgb(239, 68, 68)"
    assert page.evaluate("shown") == [["There is not enough room.", "warn", "MOSS Ref Fast's download"]]
    sync_api.expect(page.locator(".mc-moss-ref-download")).to_be_visible()


LAST_PAGE = """<!doctype html><html><head><meta charset="utf-8"><script>
window.updates = []; window.onAfterUiUpdate = (each) => updates.push(each);
</script></head><body>
<div id="accordion" style="display: none; width: 500px">%s</div>
<script src="/plus.js"></script><script src="/s.js"></script>
<link rel="stylesheet" href="/style.css"></body></html>"""


def png(width, height, colour):
    held = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(held, "PNG")
    return held.getvalue()


@pytest.fixture
def last(browser):
    """Txt2Img's accordion, shut, and a server whose last image is ``page.last``."""
    page = browser.new_page(viewport={"width": 1000, "height": 700})
    page.asked, page.last, page.wrong = [], None, []
    page.on("pageerror", lambda error: page.wrong.append(str(error)))

    def serve(route):
        path = route.request.url.split("test", 1)[1]
        script = {"/plus.js": "forge_assistant_plus.js", "/s.js": "mc_moss_ref.js"}.get(path)
        if path == "/":
            return route.fulfill(content_type="text/html", body=LAST_PAGE % setup.last_markup())
        if script:
            return route.fulfill(content_type="text/javascript",
                                 body=(ROOT / "javascript" / script).read_text(encoding="utf-8"))
        if path == "/style.css":
            return route.fulfill(content_type="text/css", body=(ROOT / "style.css").read_text(encoding="utf-8"))
        page.asked.append(path[len(setup.PREFIX):])
        if path == setup.PREFIX + "/last":
            return route.fulfill(content_type="application/json", body=json.dumps({"ok": True, "last": page.last}))
        if path.startswith(setup.PREFIX + "/picture/"):
            return route.fulfill(content_type="image/png", body=png(320, 400, "red"))
        return route.fulfill(status=404)

    page.route("**/*", serve)
    page.goto("http://test/")
    yield page
    page.close()


def shown(page):
    page.evaluate("document.getElementById('accordion').style.display = 'block'")


READ = {"name": "a" * 32 + "-sharp", "width": 320, "height": 400, "sharpened": True}


def test_the_last_image_is_asked_for_once_seen_and_follows_the_page(last):
    last.evaluate("updates.forEach((each) => each())")
    last.wait_for_timeout(2300)
    assert last.asked == []  # the accordion is shut
    shown(last)
    words, press = last.locator(".mc-moss-ref-last-words"), last.locator(".mc-moss-ref-last-open")
    sync_api.expect(words).to_contain_text("shows here after your first picture")
    sync_api.expect(press).to_be_hidden()
    # A generation: the page changes again and again, and it is asked for once in a while.
    last.last = READ
    last.evaluate("for (let at = 0; at < 20; at++) updates.forEach((each) => each())")
    sync_api.expect(words).to_have_text("Sharpened, then resized to 320 x 400. Press it for full screen.")
    sync_api.expect(press).to_be_visible()
    assert last.asked == ["/last", "/last", "/picture/" + READ["name"]]
    # The same one again is not fetched, or drawn, again: a page changed at every look would
    # be looked at for ever (Forge's after-update).
    last.evaluate("new MutationObserver((all) => { window.changed = all.length; }).observe("
                  "document.querySelector('.mc-moss-ref-last'), {childList: true, subtree: true, attributes: true})")
    last.evaluate("updates.forEach((each) => each())")
    last.wait_for_timeout(2300)
    assert last.asked[3:] == ["/last"] and last.evaluate("window.changed") is None
    last.last = dict(READ, name="b" * 32 + "-plain", sharpened=False)
    last.evaluate("updates.forEach((each) => each())")
    sync_api.expect(words).to_contain_text("Resized to 320 x 400")
    assert last.wrong == []


def test_a_press_shows_it_full_screen_with_a_way_out(last):
    last.last = READ
    shown(last)
    press = last.locator(".mc-moss-ref-last-open")
    sync_api.expect(press).to_be_visible()
    last.wait_for_function("document.querySelector('.mc-moss-ref-last-open img').naturalWidth === 320")
    view = "document.querySelector('.mc-plus-viewer')"
    outer = []
    last.expose_function("heard", lambda key: outer.append(key))
    last.evaluate("document.addEventListener('keydown', (event) => heard(event.key))")
    for leave in ("cross", "escape", "twice"):
        press.click()
        last.wait_for_function(f"{view} && {view}.shadowRoot.querySelector('.media').naturalWidth === 320")
        box = last.evaluate(f"(() => {{ const r = {view}.getBoundingClientRect(); return [r.width, r.height]; }})()")
        assert box == last.evaluate("[innerWidth, innerHeight]")
        # None of a conversation's zones over it, and the ✕ there to press.
        assert last.evaluate(f"getComputedStyle({view}.shadowRoot.querySelector('.zones')).display") == "none"
        cross = last.locator(".mc-plus-viewer .close")
        sync_api.expect(cross).to_be_visible()
        # One tap where a conversation's ✕ or ◀ would be does nothing.
        last.mouse.click(400, 60)
        last.wait_for_timeout(450)
        assert last.evaluate(f"!!{view}")
        if leave == "cross":
            cross.click()
        elif leave == "escape":
            last.keyboard.press("Escape")
        else:
            last.mouse.dblclick(400, 300)
        last.wait_for_function(f"!{view}")
    assert "Escape" not in outer  # Forge's Escape stops a generation
    assert last.wrong == []
