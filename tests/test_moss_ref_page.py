"""MOSS Ref Fast's download on the Settings page (javascript/mc_moss_ref.js), in Chromium:
asked only once the row is seen, asked again only while it downloads, its progress, Cancel,
and a failure said and handed to the log."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    return dict({"ok": True, "installed": False, "adapters": [], "total": 429612104, "done": 0, "sharpener": True,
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
    page = opened([said(installed=True, newest=True, sharpener=False, total=40866972, adapters=["a.safetensors"]),
                   said(installed=True, newest=True, adapters=["a.safetensors"], total=0)])
    press = page.locator(".mc-moss-ref-download")
    sync_api.expect(line(page)).to_contain_text("it sharpens a small reference picture")
    sync_api.expect(press).to_have_text("Download (41 MB)")
    press.click()
    sync_api.expect(line(page)).to_contain_text("Ready: turn on MOSS Ref Fast")
    sync_api.expect(press).to_be_hidden()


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
