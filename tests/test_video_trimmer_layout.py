"""The video trimmer (javascript/mc_video_trimmer.js), for real in Chromium.

"enhance conversation mode with the ability to attach video or reasonable
length (maybe need a quick trimmer option)" (2026-12-09). The trimmer is drawn
on the pop-over (mc_sheet.js), plays the picked video from this device while
it is sent up beside it, starts at twenty seconds or the whole of a shorter
video, says what the part costs before it is cut, and has the server cut it.

The page is the pop-over, the trimmer and this extension's stylesheet; the
five video routes are answered by their own Python (``mc_llm_video_api``'s
handlers and ``mc_llm_video``) against a real WebM written here with PyAV, so
what is uploaded, cut and staged is real -- only whether the model reads video
is stood in.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pytest

import mc_llm_attachment_staging as staging
import mc_llm_video as video
import mc_llm_video_api as api

sync_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("av")
from test_llm_video import make_video  # noqa: E402  (after the skip: it imports PyAV)
from test_sheet_layout import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ORIGIN = "http://forge-video.test"
KEY = "the-page-key"
SECONDS = 6.0

HOST_CSS = """
:root { --background-fill-primary: #0b0f19; --background-fill-secondary: #111827;
        --border-color-primary: #374151; --body-text-color: #e5e7eb; --body-text-color-subdued: #9ca3af;
        --input-background-fill: #1f2937; --button-secondary-background-fill: #1f2937;
        --color-accent: #ff7c00; }
*, ::before, ::after { box-sizing: border-box; }
html, body { margin: 0; }
body { background: #0b0f19; color: #e5e7eb; font: 14px sans-serif; }
.hidden { display: none; }
"""

PAGE = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>{HOST_CSS}</style>
<link rel="stylesheet" href="/style.css">
</head><body class="dark">
<gradio-app><div class="gradio-container app">
<div id="mc-llm-chat-conversation-key" class="hidden"><textarea>{KEY}</textarea></div>
</div></gradio-app>
<script>
window.shown = [];
window.mcShown = {{say: (text, kind, where) => window.shown.push([text, kind, where])}};
window.answer = undefined;
window.pick = async (name) => {{
    const blob = await (await fetch('/media/' + name)).blob();
    return new File([blob], name, {{type: 'video/webm'}});
}};
window.trim = (options) => {{
    window.answer = undefined;
    mcVideoTrimmer.open(options).then((found) => {{ window.answer = found === null ? 'null' : found; }});
}};
</script>
<script src="/javascript/mc_sheet.js"></script>
<script src="/javascript/mc_video_trimmer.js"></script>
</body></html>"""


class Served:
    """The page, its files, and the video routes answered by their own Python."""

    def __init__(self, media: dict):
        self.media = media
        self.asked: list = []
        self.uploads: list = []
        self.cuts: list = []
        self.refuse_upload = ""
        self.capability = None
        self.hold: set = set()
        self.held: list = []
        self.described: list = []
        self.hold_described = False

    def __call__(self, request_route):
        request = request_route.request
        path = urllib.parse.urlsplit(request.url).path
        if path in self.hold or (self.hold_described and path.endswith("/described")):
            self.held.append(request_route)
            return None
        if path == "/":
            return request_route.fulfill(status=200, content_type="text/html", body=PAGE)
        if path == "/style.css":
            return request_route.fulfill(status=200, content_type="text/css",
                                         body=(ROOT / "style.css").read_text(encoding="utf-8"))
        if path.startswith("/javascript/") and (ROOT / path[1:]).is_file():
            return request_route.fulfill(status=200, content_type="text/javascript",
                                         body=(ROOT / path[1:]).read_text(encoding="utf-8"))
        if path.startswith("/media/") and path[len("/media/"):] in self.media:
            return request_route.fulfill(status=200, content_type="video/webm",
                                         body=self.media[path[len("/media/"):]])
        if path.startswith(api.PREFIX):
            return self.video(request_route, request, path)
        return request_route.fulfill(status=404, body="")

    def answer(self, request_route, status, payload):
        request_route.fulfill(status=status, content_type="application/json",
                              body=json.dumps(payload))

    def video(self, request_route, request, path):
        self.asked.append((request.method, path, request.headers.get("x-mc-conversation-key")))
        if request.headers.get("x-mc-conversation-key") != KEY:
            return self.answer(request_route, 401, {"ok": False, "error": {
                "code": "auth_required", "message": "Reload the page.", "retryable": False}})
        rest = path[len(api.PREFIX):]
        if request.method == "GET" and rest == "/capability":
            status, payload = api.capability()
            if self.capability is not None:
                payload = dict(payload, **self.capability)
            return self.answer(request_route, status, payload)
        if request.method == "POST" and rest == "":
            body = request.post_data_buffer or b""
            self.uploads.append({"bytes": body, "type": request.headers.get("content-type"),
                                 "name": urllib.parse.unquote(
                                     request.headers.get(api.NAME_HEADER) or "")})
            if self.refuse_upload:
                return self.answer(request_route, 422, {"ok": False, "error": {
                    "code": "invalid_input", "message": self.refuse_upload, "retryable": False}})
            found = video.receive([body], api.SCOPE).describe()
            return self.answer(request_route, 200, dict(found, ok=True))
        if request.method == "POST" and rest == "/wangp":
            status, payload = api.adopt_wangp(json.loads(request.post_data or "{}"))
            return self.answer(request_route, status, payload)
        if request.method == "POST" and rest.endswith("/described"):
            body = json.loads(request.post_data or "{}")
            self.described.append(body)
            status, payload = api.described(urllib.parse.unquote(rest[1:-len("/described")]),
                                            body)
            return self.answer(request_route, status, payload)
        if request.method == "POST" and rest.endswith("/cut"):
            body = json.loads(request.post_data or "{}")
            self.cuts.append(body)
            status, payload = api.cut(urllib.parse.unquote(rest[1:-len("/cut")]), body)
            return self.answer(request_route, status, payload)
        if request.method == "DELETE":
            gone = video.discard_source(urllib.parse.unquote(rest[1:]))
            return self.answer(request_route, 200, {"ok": bool(gone)})
        return self.answer(request_route, 404, {"ok": False})


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture(scope="module")
def clip_bytes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("media")
    return make_video(folder / "beach.webm", width=320, height=240, fps=25, seconds=SECONDS,
                      codec="libvpx").read_bytes()


@pytest.fixture(autouse=True)
def places(tmp_path, monkeypatch, host):
    import mc_llm_paths

    monkeypatch.setattr(video, "staging_root", lambda: tmp_path / "staging")
    monkeypatch.setattr(mc_llm_paths, "data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(video, "refusal", lambda configuration=None: "")
    video.reset()
    staging.reset()
    yield
    video.reset()
    staging.reset()


@pytest.fixture
def page(browser, clip_bytes):
    context = browser.new_context(viewport={"width": 1100, "height": 760})
    opened = context.new_page()
    served = Served({"beach.webm": clip_bytes})
    opened.route(ORIGIN + "/**", served)
    opened.goto(ORIGIN + "/")
    opened.wait_for_function("!!(window.mcSheet && window.mcVideoTrimmer)")
    yield opened, served
    context.close()


def open_file(page_):
    page_.evaluate("async () => window.trim({file: await window.pick('beach.webm')})")
    page_.wait_for_function("() => { const v = document.querySelector('.mc-video-player');"
                            " return v && v.readyState >= 1; }")
    page_.wait_for_function(USABLE)


USABLE = "() => { const use = document.querySelector('.mc-sheet-video .mc-video-use');" \
         " return !!use && !use.disabled; }"


def state(page_):
    return page_.evaluate("""() => {
        const q = (s) => document.querySelector(s);
        const handle = (s) => Number(q(s).getAttribute('aria-valuenow'));
        return {from: q('.mc-video-from').textContent, to: q('.mc-video-to').textContent,
                length: q('.mc-video-length').textContent, cost: q('.mc-video-cost').textContent,
                use: q('.mc-video-use').textContent, disabled: q('.mc-video-use').disabled,
                start: handle('.mc-video-handle-start'), end: handle('.mc-video-handle-end'),
                message: (q('.mc-sheet-video .mc-sheet-message') || {}).textContent || '',
                why: q('.mc-video-why').textContent, whyShown: !q('.mc-video-why').hidden
                    && getComputedStyle(q('.mc-video-why')).display !== 'none',
                sheets: mcSheet.state().open};
    }""")


def cost_line(seconds: float, width: int = 320, height: int = 240, how: str = video.VIDEO) -> str:
    found = video.estimate(width, height, seconds, how=how)
    shown = f"{round(seconds)} s" if seconds >= 10 else f"{round(seconds * 10) / 10:g} s"
    frames = (f"{found['pictures']} frames as pictures" if how == video.FRAMES
              else f"{found['frames']} frames")
    return f"{shown} · {frames} · about {found['tokens']:,} tokens of the conversation"


class TestTheTrimmer:
    def test_a_picked_video_plays_here_and_is_sent_up_beside_it(self, page, clip_bytes):
        page_, served = page
        open_file(page_)
        shown = state(page_)
        assert shown["sheets"] == ["video"]
        # Shorter than twenty seconds: the whole of it to start with.
        assert (shown["from"], shown["to"], shown["use"]) == ("0:00.0", "0:06.0", "Use 6 s")
        assert shown["cost"] == cost_line(SECONDS)
        assert shown["whyShown"] is False, "a clip sent as a video needs no reason"
        page_.wait_for_function("() => window.mcVideoTrimmer && "
                                "document.querySelector('.mc-video-sending').hidden")
        upload, = served.uploads
        assert upload["bytes"] == clip_bytes and upload["name"] == "beach.webm"
        assert upload["type"] == "application/octet-stream"
        assert all(key == KEY for _method, _path, key in served.asked)

    def test_the_handles_move_by_their_keys_and_the_cost_follows(self, page):
        page_, _served = page
        open_file(page_)
        start = page_.locator(".mc-video-handle-start")
        start.focus()
        start.press("ArrowRight")
        start.press("ArrowRight")
        end = page_.locator(".mc-video-handle-end")
        end.focus()
        end.press("ArrowLeft")
        shown = state(page_)
        assert (shown["start"], shown["end"]) == (1.0, 5.5)
        assert shown["cost"] == cost_line(4.5) and shown["use"] == "Use 4.5 s"
        end.press("Shift+ArrowLeft")
        shown = state(page_)
        assert (shown["start"], shown["end"]) == (0.0, 1.0), "a part is a second at least"
        start.focus()
        start.press("End")
        shown = state(page_)
        assert (shown["start"], shown["end"]) == (5.0, 6.0)
        start.press("Home")
        shown = state(page_)
        assert (shown["start"], shown["end"]) == (0.0, 6.0), "Home is the video's start"

    def test_a_handle_is_dragged_along_the_track(self, page):
        page_, _served = page
        open_file(page_)
        box = page_.locator(".mc-video-track").bounding_box()
        handle = page_.locator(".mc-video-handle-end").bounding_box()
        page_.mouse.move(handle["x"] + handle["width"] / 2, handle["y"] + handle["height"] / 2)
        page_.mouse.down()
        page_.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=6)
        page_.mouse.up()
        shown = state(page_)
        assert shown["start"] == 0.0 and abs(shown["end"] - SECONDS / 2) < 0.15

    def test_use_has_the_part_cut_and_answers_the_staged_clip(self, page):
        page_, served = page
        open_file(page_)
        start = page_.locator(".mc-video-handle-start")
        start.focus()
        start.press("ArrowRight")
        start.press("ArrowRight")
        page_.locator(".mc-video-use").click()
        page_.wait_for_function("window.answer !== undefined", timeout=30000)
        answer = page_.evaluate("window.answer")
        # Since 2026-12-09 a cut says whether the part is watched again (mc_llm_media).
        assert served.cuts == [{"start": 1, "end": 6, "name": "beach.webm", "look": False}]
        assert answer["kind"] == "VIDEO" and answer["name"] == "beach.webm"
        assert answer["video"]["frames"] == 10 and answer["video"]["tokens"] == video.estimate(
            320, 240, 5)["tokens"]
        assert staging.resolve(answer["token"]).ready
        assert page_.evaluate("mcSheet.state().open") == []
        assert video._sources == {}, "the whole video is let go once its clip is cut"

    def test_cancel_gives_the_video_up(self, page):
        page_, served = page
        open_file(page_)
        page_.wait_for_function("() => document.querySelector('.mc-video-sending').hidden")
        source = next(iter(video._sources))
        page_.locator(".mc-sheet-video .mc-sheet-cancel").click()
        page_.wait_for_function("window.answer !== undefined")
        assert page_.evaluate("window.answer") == "null"
        for _ in range(50):
            if video.source(source) is None:
                break
            page_.wait_for_timeout(20)
        assert video.source(source) is None
        assert ("DELETE", f"{api.PREFIX}/{source}", KEY) in served.asked

    def test_a_model_sent_the_frames_is_told_how_many_go_and_why(self, page):
        """Since 2026-12-10 a model that reads pictures but not video is sent a
        clip's frames (mc_llm_video.way): the trimmer prices the frames that go,
        and says why they go that way."""
        page_, served = page
        reason = "The model running reads pictures but not video, so a clip goes as its frames."
        served.capability = {"way": "frames", "frames_reason": reason}
        open_file(page_)
        shown = state(page_)
        assert shown["cost"] == cost_line(SECONDS, how=video.FRAMES)
        assert "12 frames as pictures" in shown["cost"]
        assert (shown["why"], shown["whyShown"]) == (reason, True)

    def test_a_model_that_cannot_read_video_opens_nothing_and_says_why(self, page):
        page_, served = page
        served.capability = {"readable": False, "reason": "Video needs ffmpeg."}
        page_.evaluate("async () => window.trim({file: await window.pick('beach.webm')})")
        page_.wait_for_function("window.answer !== undefined")
        assert page_.evaluate("window.answer") == {"refused": "Video needs ffmpeg."}
        assert page_.evaluate("mcSheet.state().open") == []
        assert page_.evaluate("window.shown") == [["Video needs ffmpeg.", "warn",
                                                   "the video trimmer"]]
        assert served.uploads == []

    def test_an_upload_the_server_refuses_is_said_and_use_stays_off(self, page):
        page_, served = page
        served.refuse_upload = "That video is larger than 1 GB."
        page_.evaluate("async () => window.trim({file: await window.pick('beach.webm')})")
        page_.wait_for_function("() => (document.querySelector('.mc-sheet-video .mc-sheet-message')"
                                " || {}).textContent === 'That video is larger than 1 GB.'")
        assert state(page_)["disabled"] is True

    def test_wangps_video_starts_at_twenty_seconds_by_the_length_its_gallery_said(self, page):
        """WanGP's gallery says how long its video is, so the part is chosen
        at once -- twenty seconds of a longer video -- before the server or
        the player has said anything."""
        page_, served = page
        served.hold = {api.PREFIX + "/wangp"}
        page_.evaluate("window.trim({wangp: {src: '/media/long.webm?file=outputs/long.webm',"
                       " seconds: 42.5}, name: 'long.webm'})")
        try:
            page_.wait_for_function("() => !!document.querySelector('.mc-sheet-video .mc-video-use')")
            for _ in range(100):
                if served.held:
                    break
                page_.wait_for_timeout(20)
            assert served.held, "the server is asked for WanGP's video"
            shown = state(page_)
            assert (shown["start"], shown["end"]) == (0.0, 20.0)
            assert (shown["to"], shown["use"]) == ("0:20.0", "Use 20 s")
            assert page_.locator(".mc-video-handle-end").get_attribute("aria-valuemax") == "42.5"
        finally:
            for held in served.held:
                held.fulfill(status=404, content_type="application/json", body="{}")
            served.held.clear()

    def test_wangps_video_is_found_by_its_address_and_cut(self, page, tmp_path, clip_bytes):
        import mc_wangp

        page_, served = page
        made = tmp_path / "outputs" / "made.webm"
        made.parent.mkdir()
        made.write_bytes(clip_bytes)

        class Studio:
            def video_file(self, src):
                return made if src.endswith("file=outputs/made.webm") else None

        mc_wangp.use_studio(Studio())
        try:
            page_.evaluate("window.trim({wangp: {src: '/media/beach.webm?file=outputs/made.webm',"
                           " seconds: 6}, name: 'made.webm', label: \"WanGP's video · made.webm\"})")
            page_.wait_for_function(USABLE)
            subtitle = page_.locator(".mc-sheet-video .mc-sheet-sub").text_content()
            assert subtitle == "WanGP's video · made.webm"
            page_.locator(".mc-video-use").click()
            page_.wait_for_function("window.answer !== undefined", timeout=30000)
        finally:
            mc_wangp.use_studio(None)
        answer = page_.evaluate("window.answer")
        assert answer["name"] == "made.webm" and answer["video"]["frames"] == 12
        assert served.uploads == [] and made.is_file(), "WanGP's file is read, never moved"


class TestAPartWatchedBefore:
    """2026-12-09: a part of a video the character has written down what it saw in
    is sent as what was written (mc_llm_media). The trimmer says so, with a switch to
    have it watched again instead -- "some sort of operation ... that says reanalyze
    this rather than using the existing description"."""

    def described_already(self, clip_bytes, character="Ada", start=0.0, seconds=SECONDS):
        import hashlib

        import mc_llm_video_descriptions as library

        whole = {"source": hashlib.sha256(clip_bytes).hexdigest(), "start": start,
                 "frames": video.frames_for(seconds)}
        return library.save(video.identity("", whole), character, "0:00 a grey field")

    def open_for(self, page_, **whose):
        page_.evaluate("async (whose) => window.trim(Object.assign("
                       "{file: await window.pick('beach.webm')}, whose))", whose)
        page_.wait_for_function(USABLE)

    def shown(self, page_):
        return page_.evaluate("""() => {
            const row = document.querySelector('.mc-video-described');
            const again = row.querySelector('.mc-video-again');
            return {hidden: row.hidden, visible: row.getClientRects().length > 0,
                    text: row.querySelector('.mc-video-described-text').textContent,
                    checked: again.getAttribute('aria-checked'),
                    role: again.getAttribute('role')};
        }""")

    def test_it_says_so_and_watch_it_again_goes_with_the_cut(self, page, clip_bytes):
        page_, served = page
        self.described_already(clip_bytes)
        self.open_for(page_, character="Ada")
        page_.wait_for_function("() => !document.querySelector('.mc-video-described').hidden")
        assert served.described[0] == {"start": 0, "end": SECONDS, "character": "Ada"}
        shown = self.shown(page_)
        assert shown["visible"] and shown["role"] == "switch" and shown["checked"] == "false"
        assert shown["text"] == ("Already described by Ada: what was written down is sent in "
                                 "the video's place.")
        page_.locator(".mc-video-again").click()
        page_.locator(".mc-video-again").click()
        assert self.shown(page_)["checked"] == "false", "a switch: a second press undoes it"
        page_.locator(".mc-video-again").click()
        shown = self.shown(page_)
        assert shown["checked"] == "true"
        assert shown["text"] == ("Ada watches this part again, and writes down what it sees "
                                 "over what was written.")
        page_.locator(".mc-video-use").click()
        page_.wait_for_function("window.answer !== undefined", timeout=30000)
        assert served.cuts[-1]["look"] is True
        assert staging.resolve(page_.evaluate("window.answer.token")).look is True

    def test_a_part_nobody_described_says_nothing_and_is_not_watched_again(self, page,
                                                                          clip_bytes):
        page_, served = page
        self.described_already(clip_bytes, character="Bea")
        self.open_for(page_, thread="t-ada")
        page_.wait_for_function("() => document.querySelector('.mc-video-described') && "
                                "window.mcVideoTrimmer")
        for _ in range(40):
            if served.described:
                break
            page_.wait_for_timeout(50)
        assert served.described == [{"start": 0, "end": SECONDS, "thread": "t-ada"}]
        assert self.shown(page_)["hidden"] is True
        page_.locator(".mc-video-use").click()
        page_.wait_for_function("window.answer !== undefined", timeout=30000)
        assert served.cuts[-1]["look"] is False

    def test_it_asks_again_once_the_part_has_stopped_moving(self, page, clip_bytes):
        page_, served = page
        self.described_already(clip_bytes)
        self.open_for(page_, character="Ada")
        page_.wait_for_function("() => !document.querySelector('.mc-video-described').hidden")
        end = page_.locator(".mc-video-handle-end")
        end.focus()
        for _ in range(4):
            end.press("ArrowLeft")
        page_.wait_for_function("() => document.querySelector('.mc-video-described').hidden",
                                timeout=5000)
        assert len(served.described) == 2, "one question for the four presses"
        assert served.described[-1]["end"] == SECONDS - 2
        # A press that moves nothing asks nothing: the answer is for this part.
        start = page_.locator(".mc-video-handle-start")
        start.focus()
        start.press("ArrowLeft")
        page_.wait_for_timeout(800)
        assert len(served.described) == 2

    def test_an_answer_for_a_part_left_behind_is_not_drawn(self, page, clip_bytes):
        page_, served = page
        self.described_already(clip_bytes)
        served.hold_described = True
        self.open_for(page_, character="Ada")
        for _ in range(40):
            if served.held:
                break
            page_.wait_for_timeout(50)
        assert len(served.held) == 1, "the whole part's question, held"
        served.hold_described = False
        end = page_.locator(".mc-video-handle-end")
        end.focus()
        for _ in range(4):
            end.press("ArrowLeft")
        for _ in range(40):
            if served.described:
                break
            page_.wait_for_timeout(50)
        assert served.described[-1]["end"] == SECONDS - 2
        page_.wait_for_timeout(300)
        served(served.held.pop())
        page_.wait_for_timeout(500)
        assert self.shown(page_)["hidden"] is True, \
            "the answer about the whole video came after the part moved"

