"""A picture note's Spatial view, for real in Chromium (docs/30-spatial.md §11).

"Only in LLM studio picture notes library" (2026-12-18, of the inspector). The picture
notes library (``mcMedia.notesLibrary``) gains a Spatial button on each row of a picture
of the user's own; it opens ``mcMedia.spatialView``: the active pose drawn over the
picture, the active depth as a grey picture, its map as the SVG the model is described,
the 3D skeleton turned by a drag, every candidate with Make active and Compare, retries
at other settings asked for one at a time with Cancel, and the raw numbers. Every
request is answered by this extension's own Python (``mc_spatial_api`` and
``mc_llm_media_api``) over a sidecar written by ``Session.prepare`` with the worker
stood in for, so what is listed, made active and retried is real.
"""

from __future__ import annotations

import io
import json
import urllib.parse
from pathlib import Path

import pytest

import mc_llm_attachments
import mc_llm_media_api as media_api
import mc_llm_paths
import mc_llm_picture_notes as notes
import mc_spatial_api as api
import mc_spatial_runtime
import mc_spatial_store as store
import mc_spatial_tools as tools

sync_api = pytest.importorskip("playwright.sync_api")
from test_sheet_layout import _launch  # noqa: E402
from test_spatial_tools import RECORD, Runtime, session  # noqa: E402

pytestmark = pytest.mark.pictures_as_shipped

ROOT = Path(__file__).resolve().parent.parent
ORIGIN = "http://forge-spatial.test"
KEY = "the-page-key"

PAGE = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{ --background-fill-primary: #0b0f19; --background-fill-secondary: #111827;
        --border-color-primary: #374151; --body-text-color: #e5e7eb;
        --color-accent: #ff7c00; }}
*, ::before, ::after {{ box-sizing: border-box; }}
body {{ margin: 0; background: #0b0f19; color: #e5e7eb; font: 14px sans-serif; }}
.hidden {{ display: none; }}
</style>
<link rel="stylesheet" href="/style.css">
</head><body class="dark">
<div id="mc-llm-chat-conversation-key" class="hidden"><textarea>{KEY}</textarea></div>
<script>window.mcShown = {{say: () => null}};</script>
<script src="/javascript/mc_sheet.js"></script>
<script src="/javascript/mc_media.js"></script>
</body></html>"""


def png(width=640, height=480) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (90, 110, 140)).save(buffer, format="PNG")
    return buffer.getvalue()


class Served:
    """The page, its files, and the note and spatial routes answered by their own
    Python. ``hold_retries`` keeps every retry unanswered in ``held`` until the test
    answers it."""

    def __init__(self):
        self.asked: list = []
        self.hold_retries = False
        self.held: list = []
        self.thumb = png()

    def __call__(self, request_route):
        request = request_route.request
        parts = urllib.parse.urlsplit(request.url)
        path = parts.path
        if path == "/":
            return request_route.fulfill(status=200, content_type="text/html", body=PAGE)
        if path == "/style.css":
            return request_route.fulfill(status=200, content_type="text/css",
                                         body=(ROOT / "style.css").read_text(encoding="utf-8"))
        if path.startswith("/javascript/") and (ROOT / path[1:]).is_file():
            return request_route.fulfill(status=200, content_type="text/javascript",
                                         body=(ROOT / path[1:]).read_text(encoding="utf-8"))
        if path.startswith(api.PREFIX):
            return self.routes(request_route, request, path, urllib.parse.parse_qs(parts.query))
        return request_route.fulfill(status=404, body="")

    @staticmethod
    def answer(request_route, status, payload):
        request_route.fulfill(status=status, content_type="application/json",
                              body=json.dumps(payload))

    def routes(self, request_route, request, path, query):
        body = json.loads(request.post_data or "{}") if request.method in ("POST", "PUT") else {}
        self.asked.append((request.method, path[len(api.PREFIX):], body))
        if request.headers.get("x-mc-conversation-key") != KEY:
            return self.answer(request_route, 401, {"ok": False})
        rest = urllib.parse.unquote(path[len(api.PREFIX):])
        if rest == "/picture-notes":
            return self.answer(request_route, *media_api.picture_notes(None))
        entry, _, tail = rest[len("/picture-notes/"):].partition("/")
        if tail == "thumb":
            return request_route.fulfill(status=200, content_type="image/png", body=self.thumb)
        if tail == "spatial":
            if request.method == "POST":
                if self.hold_retries and body.get("action") == "retry":
                    self.held.append((request_route, entry, body))
                    return None
                return self.answer(request_route, *api.act(entry, body))
            return self.answer(request_route, *api.inspected(entry))
        if tail.startswith("spatial/depth/"):
            made = api.depth_picture(entry, tail[len("spatial/depth/"):])
            return request_route.fulfill(status=200 if made else 404, content_type="image/png",
                                         body=made or b"")
        if tail.startswith("spatial/svg/"):
            made = api.map_svg(entry, tail[len("spatial/svg/"):])
            return request_route.fulfill(status=200 if made else 404,
                                         content_type="image/svg+xml", body=made or "")
        return self.answer(request_route, 404, {"ok": False})

    def release(self):
        """Answer the retries held, in order."""
        held, self.held = self.held, []
        for request_route, entry, body in held:
            self.answer(request_route, *api.act(entry, body))
        return len(held)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture
def kept(tmp_path, monkeypatch):
    """Ada's note of a picture @deepvision has posed and mapped."""
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path)
    store.reset()
    notes.reset()
    stood_in = Runtime()
    monkeypatch.setattr(mc_spatial_runtime, "pose", stood_in.pose)
    monkeypatch.setattr(mc_spatial_runtime, "depth", stood_in.depth)
    monkeypatch.setattr(mc_spatial_runtime, "stop", lambda why="": None)
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"stood in")
    monkeypatch.setattr(mc_llm_attachments, "shown_file", lambda record: picture)
    entry = notes.save_note(RECORD, "Ada", "a woman waving")
    session(tmp_path).prepare()
    yield entry
    store.reset()
    notes.reset()


@pytest.fixture
def page(browser, kept):
    context = browser.new_context(viewport={"width": 1000, "height": 800}, accept_downloads=True)
    opened = context.new_page()
    served = Served()
    opened.route(ORIGIN + "/**", served)
    opened.goto(ORIGIN + "/")
    opened.wait_for_function("!!(window.mcSheet && window.mcMedia && window.mcMedia.spatialView)")
    yield opened, served, kept
    context.close()


def open_view(page_, entry):
    page_.evaluate("(entry) => { window.view = mcMedia.spatialView(entry, "
                   "{changed: () => { window.changed = (window.changed || 0) + 1; }}); }",
                   {"id": entry["id"], "name": "picture.png", "character": "Ada"})
    page_.wait_for_selector(".mc-spatial-figures")


def lit_pixels(page_, selector):
    """How many pixels of a canvas are drawn on."""
    return page_.evaluate("""(selector) => {
        const canvas = document.querySelector(selector);
        const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
        let lit = 0;
        for (let i = 3; i < data.length; i += 4) if (data[i] > 0) lit += 1;
        return lit;
    }""", selector)


class TestTheLibrary:
    def test_a_row_of_a_picture_of_your_own_opens_its_spatial_view(self, page):
        page_, served, entry = page
        page_.evaluate("mcMedia.notesLibrary({character: 'Ada'})")
        page_.wait_for_selector(".mc-media-entry-spatial")
        page_.click(".mc-media-entry-spatial")
        page_.wait_for_selector(".mc-spatial-figures figure")
        assert ("GET", f"/picture-notes/{entry['id']}/spatial", {}) in served.asked

    def test_a_made_picture_has_no_spatial_button(self, page):
        page_, _served, _entry = page
        notes.save_note("plus:j1:1", "Ada", "a picture Conversation+ made")
        page_.evaluate("mcMedia.notesLibrary({character: 'Ada'})")
        page_.wait_for_function("document.querySelectorAll('.mc-media-entry').length === 2")
        assert page_.locator(".mc-media-entry-spatial").count() == 1

    def test_a_spatial_finding_is_one_line_with_its_state(self, page):
        page_, _served, entry = page
        tools.set_enabled(True)
        api.act(entry["id"], {"action": "retry", "kind": "pose"})
        api.act(entry["id"], {"action": "choose", "id": "p2"})
        page_.evaluate("mcMedia.notesLibrary({character: 'Ada'})")
        page_.wait_for_selector(".mc-media-finding-spatial")
        line = page_.locator(".mc-media-finding-spatial").first
        assert "\n" not in line.inner_text().strip().split("Take out")[0].strip()
        assert line.locator(".mc-media-finding-tag").inner_text() == "waiting"


class TestWhatIsShown:
    def test_the_pose_over_the_picture_the_depth_and_the_map(self, page):
        page_, _served, entry = page
        open_view(page_, entry)
        captions = page_.locator(".mc-spatial-figures figcaption").all_inner_texts()
        assert captions[0].startswith("Pose p1 · 1 person")
        assert captions[1].startswith("Depth d1")
        assert captions[2].startswith("Map m1 · compact")
        page_.wait_for_function("""() => {
            const image = document.querySelector('.mc-spatial-figures img');
            return image && image.complete && image.naturalWidth === 640;
        }""")
        assert page_.evaluate("document.querySelector('.mc-spatial-overlay').width") == 640
        assert lit_pixels(page_, ".mc-spatial-overlay") > 500
        page_.wait_for_function("""() => Array.from(document.querySelectorAll(
            '.mc-spatial-figures img')).every((image) => image.complete && image.naturalWidth > 0)""")

    def test_off_it_shows_what_is_kept_and_changes_nothing(self, page):
        page_, served, entry = page
        open_view(page_, entry)
        assert "Enhanced deep vision is off" in page_.inner_text(".mc-spatial-said")
        enabled = page_.evaluate("""() => Array.from(document.querySelectorAll(
            '.mc-spatial-retries button, .mc-spatial-choose, .mc-spatial button[title^="Lift"]'))
            .filter((button) => !button.disabled && !button.hidden).length""")
        assert enabled == 0
        assert not [asked for asked in served.asked if asked[0] == "POST"]

    def test_the_raw_numbers_are_the_note_and_the_map(self, page):
        page_, _served, entry = page
        open_view(page_, entry)
        page_.click(".mc-spatial-raw summary")
        raw = page_.inner_text(".mc-spatial-raw pre")
        assert raw.startswith("Pose p1\nPerson 1")
        assert "Source: d1 → m1 (quality: compact)" in raw

    def test_export_saves_the_map_as_svg(self, page):
        page_, _served, entry = page
        open_view(page_, entry)
        with page_.expect_download() as waiting:
            page_.click("text=Export SVG")
        download = waiting.value
        assert download.suggested_filename == "depth-map-m1.svg"
        assert Path(download.path()).read_text(encoding="utf-8").startswith("<svg")


class TestTheSkeleton:
    def test_refresh_lifts_the_active_pose_and_a_drag_turns_it(self, page):
        page_, served, entry = page
        tools.set_enabled(True)
        open_view(page_, entry)
        assert "No skeleton yet" in page_.inner_text(".mc-spatial-section .mc-spatial-note")
        page_.click("text=Refresh from the active pose")
        page_.wait_for_function("document.querySelector('.mc-spatial-skeleton') && "
                                "document.querySelector('.mc-spatial-skeleton').value === 's1'")
        assert ("POST", f"/picture-notes/{entry['id']}/spatial", {"action": "lift"}) in served.asked
        page_.wait_for_function("document.querySelector('.mc-spatial-turn').width > 0")
        assert lit_pixels(page_, ".mc-spatial-turn") > 300
        before = page_.evaluate("""() => {
            const canvas = document.querySelector('.mc-spatial-turn');
            return canvas.toDataURL();
        }""")
        box = page_.locator(".mc-spatial-turn").bounding_box()
        page_.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page_.mouse.down()
        page_.mouse.move(box["x"] + box["width"] / 2 + 80, box["y"] + box["height"] / 2, steps=4)
        page_.mouse.up()
        turned = page_.evaluate("window.view.spatial.turned()")
        assert turned["yaw"] == pytest.approx(80 * 0.012, abs=0.01)
        assert page_.evaluate("document.querySelector('.mc-spatial-turn').toDataURL()") != before
        page_.focus(".mc-spatial-turn")
        page_.keyboard.press("Home")
        assert page_.evaluate("window.view.spatial.turned()") == {"yaw": 0, "pitch": 0}


class TestCandidates:
    def test_retries_come_one_at_a_time_and_none_is_made_active(self, page):
        page_, served, entry = page
        tools.set_enabled(True)
        open_view(page_, entry)
        page_.click(".mc-spatial-retries button[data-kind='pose']:has-text('×5')")
        page_.wait_for_function("document.querySelectorAll("
                                "'.mc-spatial-item[data-id^=\"p\"]').length === 6 && "
                                "document.querySelector('.mc-spatial-cancel').hidden",
                                timeout=15000)
        retries = [asked[2] for asked in served.asked
                   if asked[0] == "POST" and asked[2].get("action") == "retry"]
        assert retries == [{"action": "retry", "kind": "pose"}] * 5
        assert store.active(RECORD, "pose") == "p1"
        assert "5 tries of the pose kept." in page_.inner_text(".mc-sheet-message")
        assert page_.locator(".mc-spatial-item.active[data-id='p1']").count() == 1
        # Five of ten tried: ×10 is more than is left.
        assert page_.is_disabled(".mc-spatial-retries button[data-kind='pose']:has-text('×10')")
        assert page_.is_enabled(".mc-spatial-retries button[data-kind='pose']:has-text('×5')")

    def test_cancel_stops_after_the_try_being_made(self, page):
        page_, served, entry = page
        tools.set_enabled(True)
        served.hold_retries = True
        open_view(page_, entry)
        page_.click(".mc-spatial-retries button[data-kind='pose']:has-text('×10')")
        page_.wait_for_function("document.querySelector('.mc-spatial-cancel') && "
                                "!document.querySelector('.mc-spatial-cancel').hidden")
        assert "1 of 10" in page_.inner_text(".mc-spatial-progress")
        page_.click(".mc-spatial-cancel")
        assert page_.inner_text(".mc-spatial-progress") == "Stopping after this try…"
        assert served.release() == 1
        page_.wait_for_function("document.querySelector('.mc-spatial-cancel').hidden")
        assert "1 try of the pose kept, then stopped." in page_.inner_text(".mc-sheet-message")
        assert not served.held
        assert len([entry_ for entry_ in store.items(RECORD) if entry_["kind"] == store.POSE]) == 2

    def test_make_active_says_where_the_note_gets_it(self, page):
        page_, _served, entry = page
        tools.set_enabled(True)
        api.act(entry["id"], {"action": "retry", "kind": "pose"})
        open_view(page_, entry)
        page_.click(".mc-spatial-item[data-id='p2'] .mc-spatial-choose")
        page_.wait_for_selector(".mc-spatial-item.active[data-id='p2']")
        said = page_.inner_text(".mc-sheet-message")
        assert said.startswith("p2 is active. Ada's note gets it with the next reply")
        assert store.active(RECORD, "pose") == "p2"
        page_.click(".mc-sheet-use")
        assert page_.evaluate("window.changed") == 1

    def test_compare_shows_two_of_one_kind_side_by_side(self, page):
        page_, _served, entry = page
        tools.set_enabled(True)
        api.act(entry["id"], {"action": "retry", "kind": "pose"})
        api.act(entry["id"], {"action": "retry", "kind": "depth"})
        open_view(page_, entry)
        assert page_.is_hidden(".mc-spatial-compare")
        page_.check(".mc-spatial-item[data-id='p1'] input[type=checkbox]")
        page_.check(".mc-spatial-item[data-id='p2'] input[type=checkbox]")
        page_.wait_for_function("!document.querySelector('.mc-spatial-compare').hidden")
        captions = page_.locator(".mc-spatial-compare figcaption").all_inner_texts()
        assert [caption.split(" · ")[0] for caption in captions] == ["p1", "p2"]
        assert "retry 1 · flipped" in captions[1]
        # A depth ticked starts a comparison of depths.
        page_.check(".mc-spatial-item[data-id='d2'] input[type=checkbox]")
        page_.wait_for_function("document.querySelector('.mc-spatial-compare').hidden")
        page_.check(".mc-spatial-item[data-id='d1'] input[type=checkbox]")
        page_.wait_for_function("!document.querySelector('.mc-spatial-compare').hidden")
        captions = page_.locator(".mc-spatial-compare figcaption").all_inner_texts()
        assert [caption.split(" · ")[0] for caption in captions] == ["d2", "d1"]
