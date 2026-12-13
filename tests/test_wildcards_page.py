"""The wildcards manager in the browser (javascript/mc_wildcards.js), run in Chromium.

The page is shaped like Forge Neo's Settings page holding the manager's row: the row
as Forge draws an HTML setting (a block and a ``.prose`` inside it, both
``settings-info``), Gradio 4.40's rules that reach what an HTML block holds, Forge's
rules about the Settings page, a theme's rule about every button, the real pop-over
(mc_sheet.js) and the real stylesheet linked last, as Forge links it. The page is
served over HTTP by a small server in this process, and every request it makes is
answered by the real operations of mc_wildcards_api, through ``handle`` as the routes
call it, against a folder of the test's own -- so what the page shows is what the
server answers and what lands on disk is what a save wrote. A real server and not
Playwright's interception, because Chromium leaves a file's bytes out of an
intercepted request's body, and an upload is only a test of its bytes.

What is held: the row is drawn when it is on the page and its list read the first
time it is seen, never polled; a file is read, edited, saved (Ctrl+Enter too, kept
from Forge's Generate), made, renamed and deleted (a second press); a change is not
left without being asked; files are uploaded and imported; Try draws what a batch
draws; a request the server never answers ends at its deadline and is said and
logged; the same manager opens on the pop-over; and the layout holds under Forge's,
Gradio's and a theme's rules.
"""

from __future__ import annotations

import email.parser
import email.policy
import http.server
import json
import re
import threading
import urllib.parse
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

import mc_wildcards  # noqa: E402
import mc_wildcards_api as api  # noqa: E402
from test_llm_studio_sheet_taps_js import _launch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "javascript" / "mc_wildcards.js"
SHEET = ROOT / "javascript" / "mc_sheet.js"
STYLE = ROOT / "style.css"

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --body-text-color: rgb(20, 20, 20); --body-text-color-subdued: rgb(110, 110, 110);
        --error-text-color: rgb(200, 30, 30); --color-accent: rgb(255, 124, 0);
        --border-color-primary: rgb(200, 200, 200); --background-fill-primary: rgb(255, 255, 255);
        --background-fill-secondary: rgb(240, 240, 240); --input-background-fill: rgb(250, 250, 250);
        --button-secondary-background-fill: rgb(235, 235, 235); --spacing-sm: 6px; }
* { box-sizing: border-box; }
body { margin: 0; font: 14px sans-serif; color: var(--body-text-color); }
/* Gradio 4.40's own rules that reach what an HTML block holds. */
.gradio-container-4-40-0 button { padding: 0; }
.gradio-container-4-40-0 .prose * { color: var(--body-text-color); }
.gradio-container-4-40-0 .prose button, .gradio-container-4-40-0 .prose input,
.gradio-container-4-40-0 .prose textarea { margin-bottom: var(--spacing-sm); }
/* Forge Neo's Settings page. */
#settings { display: grid; grid-template-columns: 15em minmax(0, 1fr); align-items: start; }
#settings > div { border: none; padding: 0 12px; grid-column: 2; }
#settings > div.tab-nav { grid-column: 1; grid-row: 1 / span 4; }
#settings span { color: var(--body-text-color); }
#settings .settings-info { max-width: 48em; border: 1px dotted #777; margin: 0; padding: 1em; }
/* A theme's rule about every button, and one about the manager's own boxes. */
button { min-width: fit-content !important; }
html.hostile .mc-wildcards-status, html.hostile .mc-wildcards-file { display: flex; }
</style>
<script>
window.uiLoaded = []; window.afterUpdate = [];
function onUiLoaded(callback) { window.uiLoaded.push(callback); }
function onAfterUiUpdate(callback) { window.afterUpdate.push(callback); }
window.shown = [];
window.mcShown = { say: function (text, kind, where) { window.shown.push({text: text, kind: kind, where: where}); } };
// Forge's script.js: Ctrl+Enter on the document is Generate.
window.generated = 0;
document.addEventListener("keydown", function (event) {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { window.generated += 1; }
});
window.runAfterUpdate = function () { window.afterUpdate.forEach(function (callback) { callback(); }); };
</script>
</head><body>
<gradio-app><div class="gradio-container gradio-container-4-40-0">
<div id="settings">
  <div class="tab-nav"><button id="settings-tab">Model Chain: Wildcards</button></div>
  <div id="settings_model_chain_wildcards" class="tabitem" style="display: __DISPLAY__">
    <div id="column_settings_model_chain_wildcards">
      <div id="setting_model_chain_wildcards_manager" class="block settings-info">
        <div class="prose settings-info">__MARKUP__</div>
      </div>
    </div>
  </div>
</div>
</div></gradio-app>
<script src="/javascript/mc_sheet.js"></script>
<script src="/javascript/mc_wildcards.js"></script>
<link rel="stylesheet" href="/style.css">
</body></html>"""

ROW = "#mc-wildcards-settings"
STATE = "window.mcWildcards.state()"


def page_html(display="block", row=True) -> str:
    """The page, its Settings row shown or out of sight (``display``), or with no row at
    all (``row`` false): a page on which the Settings page was never built."""
    return PAGE.replace("__DISPLAY__", display).replace("__MARKUP__", api.manager_markup() if row else "")


def multipart(kind: str, body: bytes) -> tuple:
    """``([(file name, bytes)], replace)`` from a multipart body, as FastAPI reads it."""
    message = email.parser.BytesParser(policy=email.policy.default).parsebytes(
        b"Content-Type: " + kind.encode("latin-1") + b"\r\n\r\n" + body)
    files, replace = [], False
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name == "files":
            files.append((part.get_filename() or "", part.get_payload(decode=True) or b""))
        elif name == "replace":
            replace = api._flag(part.get_payload(decode=True).decode("utf-8"))
    return files, replace


class Served:
    """One test's page, and its record of what the page asked: the page, its scripts
    and stylesheet, and the routes, answered by the real operations (``api.handle``)
    against the test's folder. A route named in ``hold`` is answered only once
    ``release`` is set, long after the page has given up on it; one named in ``raw``
    is answered with that ``(status, type, bytes)`` instead, as a proxy or FastAPI
    itself would answer it."""

    def __init__(self, html: str):
        self.html = html
        self.asked: list = []
        self.hold: set = set()
        self.raw: dict = {}
        self.release = threading.Event()
        self.headers: list = []

    def serve(self, request) -> None:
        parts = urllib.parse.urlsplit(request.path)
        path = parts.path
        length = int(request.headers.get("Content-Length") or 0)
        body = request.rfile.read(length) if length else b""
        if path == "/":
            return send(request, 200, "text/html", self.html.encode("utf-8"))
        if path == "/style.css":
            return send(request, 200, "text/css", STYLE.read_bytes())
        if path.startswith("/javascript/"):
            return send(request, 200, "application/javascript", (ROOT / path.lstrip("/")).read_bytes())
        if not path.startswith(api.PREFIX):
            return send(request, 404, "text/plain", b"")
        operation = path[len(api.PREFIX):]
        self.asked.append((request.command, operation))
        if operation in self.hold:
            self.release.wait(60)
        if operation in self.raw:
            return send(request, *self.raw[operation])
        headers = {key.lower(): value for key, value in request.headers.items()}
        self.headers.append(headers)
        status, answer = self.answer(operation, parts, body, headers)
        send(request, status, "application/json", json.dumps(answer).encode("utf-8"))

    @staticmethod
    def answer(operation, parts, body, headers):
        if operation == "/list":
            return api.handle(api.listing, check_origin=False)
        if operation == "/file":
            name = urllib.parse.parse_qs(parts.query).get("name", [""])[0]
            return api.handle(api.read, check_origin=False, name=name)
        if operation == "/upload":
            files, replace = multipart(headers.get("content-type", ""), body)
            return api.handle(api.upload, headers, files=files, replace=replace)
        if operation == "/refresh":
            return api.handle(api.refresh, headers)
        if operation == "/import":
            return api.handle(api.import_dynamic_prompts, headers)
        payload = json.loads(body) if body else None
        work = {"/write": api.write, "/delete": api.delete, "/rename": api.rename,
                "/try": api.try_out}[operation]
        return api.handle(work, headers, payload=payload)


def send(request, status: int, kind: str, data: bytes) -> None:
    try:
        request.send_response(status)
        request.send_header("Content-Type", kind)
        request.send_header("Content-Length", str(len(data)))
        request.send_header("Cache-Control", "no-store")
        request.end_headers()
        request.wfile.write(data)
    except OSError:
        pass  # the page gave up on it (a deadline) or went away


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):  # noqa: N802 - the standard library's name
        self.server.current.serve(self)

    do_POST = do_GET


@pytest.fixture(scope="module")
def server():
    made = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    made.daemon_threads = True
    made.current = Served("")
    thread = threading.Thread(target=made.serve_forever, daemon=True)
    thread.start()
    yield made
    made.shutdown()
    made.server_close()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture
def root(tmp_path, monkeypatch):
    folder = tmp_path / "wildcards"
    folder.mkdir()
    monkeypatch.setattr(mc_wildcards, "FOLDER", folder)
    mc_wildcards.refresh()
    yield folder
    mc_wildcards.refresh()


def put(root: Path, name: str, data) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


@pytest.fixture
def open_page(browser, server, root):
    """``open_page(width, height, display, clock)``: a page of the server's, and its
    record; every page it opened is closed when the test ends."""
    opened = []

    def opener(width=1200, height=900, display="block", clock=False, hold=(), row=True):
        context = browser.new_context(viewport={"width": width, "height": height})
        page = context.new_page()
        if clock:
            page.clock.install()
        served = server.current = Served(page_html(display, row))
        served.hold.update(hold)
        page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
        page.wait_for_function("!!window.mcWildcards")
        opened.append((page, served))
        return page, served

    yield opener
    for page, served in opened:
        served.release.set()
        page.context.close()


@pytest.fixture
def opened(open_page):
    page, served = open_page()
    loaded(page)
    return page, served


def loaded(page, view="settings"):
    page.wait_for_function(f"{STATE}.managers.some((m) => m.view === '{view}' && m.loaded)")


def names(page, scope=ROW):
    return page.evaluate(f"""() => [...document.querySelectorAll('{scope} .mc-wildcards-item')]
        .map((item) => [item.dataset.name, item.querySelector('.mc-wildcards-item-lines').textContent])""")


def status(page, scope=ROW):
    return page.evaluate(f"""() => {{ const node = document.querySelector('{scope} .mc-wildcards-status');
        return node.hidden ? null : {{text: node.querySelector('.mc-wildcards-status-text').textContent,
                                     kind: node.dataset.kind || ''}}; }}""")


def choose(page, name, scope=ROW):
    page.click(f"{scope} .mc-wildcards-item[data-name=\"{name}\"]")
    page.wait_for_function(f"""() => {{ const head = document.querySelector('{scope} .mc-wildcards-file-name');
        const file = document.querySelector('{scope} .mc-wildcards-file');
        return file && !file.hidden && head.textContent === '__{name}__'; }}""")


def text_of(page, scope=ROW):
    return page.input_value(f"{scope} .mc-wildcards-text")


def quiet(page, served, ms=150):
    """Wait for the page to have made every request it is going to make."""
    before = -1
    while before != len(served.asked):
        before = len(served.asked)
        page.wait_for_timeout(ms)


# --------------------------------------------------------------------------- #
# The row on the Settings page
# --------------------------------------------------------------------------- #


class TestTheRow:
    def test_the_row_is_drawn_and_its_list_read_once_it_is_seen(self, open_page, root):
        put(root, "color.txt", "red\nblue\n")
        page, served = open_page(display="none")
        page.wait_for_selector(f"{ROW} .mc-wildcards", state="attached")
        quiet(page, served)
        assert served.asked == [], "a row out of sight is drawn and reads nothing"
        assert page.evaluate(f"document.querySelector('{ROW}').dataset.mcWildcardsDrawn") == "true"
        page.evaluate("document.getElementById('settings_model_chain_wildcards').style.display = 'block'")
        loaded(page)
        quiet(page, served)
        assert served.asked == [("GET", "/list")]
        assert names(page) == [["color", "2 lines"]]

    def test_nothing_polls(self, open_page, root):
        put(root, "color.txt", "red\n")
        page, served = open_page(clock=True)
        loaded(page)
        asked = len(served.asked)
        page.clock.run_for(10 * 60 * 1000)
        quiet(page, served)
        assert len(served.asked) == asked == 1

    def test_a_row_drawn_again_by_the_page_is_drawn_again_and_the_old_manager_let_go(self, opened):
        page, served = opened
        page.evaluate(f"""() => {{ const prose = document.querySelector('#setting_model_chain_wildcards_manager .prose');
            prose.innerHTML = {json.dumps(api.manager_markup())}; window.runAfterUpdate(); }}""")
        loaded(page)
        state = page.evaluate(STATE)
        assert [(m["view"], m["drawn"]) for m in state["managers"]] == [("settings", True)]
        assert page.locator(f"{ROW} .mc-wildcards").count() == 1

    def test_an_update_of_a_settled_page_changes_nothing(self, opened):
        page, _served = opened
        changed = page.evaluate("""() => new Promise((resolve) => {
            let count = 0;
            const watch = new MutationObserver((records) => { count += records.length; });
            watch.observe(document.body, {childList: true, subtree: true, attributes: true});
            window.runAfterUpdate(); window.runAfterUpdate(); window.runAfterUpdate();
            setTimeout(() => { watch.disconnect(); resolve(count); }, 100);
        })""")
        assert changed == 0

    def test_the_row_is_the_width_of_its_column_under_forges_settings_rules(self, opened):
        page, _served = opened
        widths = page.evaluate(f"""() => ({{
            column: document.getElementById('column_settings_model_chain_wildcards').getBoundingClientRect().width,
            row: document.getElementById('setting_model_chain_wildcards_manager').getBoundingClientRect().width,
            manager: document.querySelector('{ROW} .mc-wildcards').getBoundingClientRect().width,
            border: getComputedStyle(document.querySelector('#setting_model_chain_wildcards_manager .prose')).borderTopStyle,
        }})""")
        assert widths["row"] == pytest.approx(widths["column"], abs=1)
        assert widths["manager"] == pytest.approx(widths["column"], abs=1)
        assert widths["manager"] > 48 * 14 + 50, "wider than Forge's 48 em for an HTML row"
        assert widths["border"] == "none"


# --------------------------------------------------------------------------- #
# The list and a file
# --------------------------------------------------------------------------- #


class TestTheListAndAFile:
    def test_the_list_counts_lines_as_the_engine_does_and_search_narrows_it(self, open_page, root):
        put(root, "color.txt", "# colours\nred\n\nblue\nred\n")
        put(root, "people/names.txt", "Ada\nGrace\nAlan\n")
        put(root, "weather.txt", "sun\n")
        page, served = open_page()
        loaded(page)
        assert names(page) == [["color", "3 lines"], ["people/names", "3 lines"], ["weather", "1 line"]]
        assert [entry["lines"] for entry in api.listing()["files"]] == [3, 3, 1]
        assert page.text_content(f"{ROW} .mc-wildcards-count") == "3 files"
        page.fill(f"{ROW} .mc-wildcards-search", "PLE/NA")
        assert names(page) == [["people/names", "3 lines"]], "anywhere in the name, any case"
        assert page.text_content(f"{ROW} .mc-wildcards-count") == "1 of 3 files"
        page.fill(f"{ROW} .mc-wildcards-search", "zzz")
        assert names(page) == []
        assert page.text_content(f"{ROW} .mc-wildcards-none") == "No file's name holds that."

    def test_an_empty_folder_says_what_to_do(self, opened):
        page, _served = opened
        assert page.text_content(f"{ROW} .mc-wildcards-none").startswith("No wildcard files yet.")
        assert page.text_content(f"{ROW} .mc-wildcards-count") == "0 files"

    def test_a_file_shows_its_lines_counts_and_what_is_left_as_written(self, open_page, root):
        put(root, "color.txt", "red\n{a|b}\nred\n__nothing_here__ x\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        assert text_of(page) == "red\n{a|b}\nred\n__nothing_here__ x\n"
        assert page.text_content(f"{ROW} .mc-wildcards-file-counts") == "4 lines, 3 different"
        notes = page.evaluate(f"""() => [...document.querySelectorAll('{ROW} .mc-wildcards-note')]
            .map((n) => [n.dataset.kind || '', n.textContent,
                         [...n.querySelectorAll('.mc-wildcards-line')].map((b) => b.dataset.line)])""")
        assert notes[0][0] == "" and notes[0][1].startswith("1 line is written more than once.")
        warned = {text.split(" Line")[0]: lines for kind, text, lines in notes[1:] if kind == "warn"}
        assert any("{a|b}" in text for text in warned) and ["2"] in warned.values()
        assert ["4"] in warned.values(), "a line calling a wildcard with no lines"
        assert page.get_attribute(f"{ROW} .mc-wildcards-item[data-name='color']", "aria-selected") == "true"
        assert page.input_value(f"{ROW} .mc-wildcards-try-prompt") == "__color__"

    def test_a_lines_number_puts_the_caret_on_that_line(self, open_page, root):
        put(root, "color.txt", "red\nblue\n{a|b}\ngreen\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.click(f"{ROW} .mc-wildcards-note .mc-wildcards-line[data-line='3']")
        chosen = page.evaluate(f"""() => {{ const box = document.querySelector('{ROW} .mc-wildcards-text');
            return [document.activeElement === box, box.value.slice(box.selectionStart, box.selectionEnd)]; }}""")
        assert chosen == [True, "{a|b}"]

    def test_a_file_written_with_crlf_is_not_changed_by_being_shown(self, open_page, root):
        put(root, "shade.txt", b"light\r\ndark\r\n")
        page, served = open_page()
        loaded(page)
        choose(page, "shade")
        assert page.evaluate(f"document.querySelector('{ROW} .mc-wildcards').dataset.dirty") == "false"
        assert page.text_content(f"{ROW} .mc-wildcards-save") == "Save"

    def test_a_file_that_is_not_utf8_says_so(self, open_page, root):
        put(root, "bad.txt", b"ok\n\xff\xfe broken\n")
        page, served = open_page()
        loaded(page)
        choose(page, "bad")
        notes = page.locator(f"{ROW} .mc-wildcards-note").all_text_contents()
        assert any("not UTF-8" in note for note in notes)


# --------------------------------------------------------------------------- #
# Saving, making, renaming, deleting
# --------------------------------------------------------------------------- #


class TestChangingFiles:
    def test_a_save_writes_the_file_and_the_engine_draws_from_it(self, open_page, root):
        path = put(root, "color.txt", "red\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.fill(f"{ROW} .mc-wildcards-text", "red\nblue\ngreen\n")
        assert page.text_content(f"{ROW} .mc-wildcards-save") == "Save *"
        page.click(f"{ROW} .mc-wildcards-save")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards').dataset.dirty === 'false'")
        assert path.read_bytes() == b"red\nblue\ngreen\n"
        assert names(page) == [["color", "3 lines"]]
        assert status(page) == {"text": "Saved __color__.", "kind": ""}
        assert sorted(mc_wildcards.values("color")) == ["blue", "green", "red"]

    def test_ctrl_enter_in_the_text_saves_and_is_not_forges_generate(self, open_page, root):
        path = put(root, "color.txt", "red\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.fill(f"{ROW} .mc-wildcards-text", "red\nteal\n")
        page.press(f"{ROW} .mc-wildcards-text", "Control+Enter")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards').dataset.dirty === 'false'")
        assert path.read_bytes() == b"red\nteal\n"
        assert page.evaluate("window.generated") == 0
        # Elsewhere on the page Ctrl+Enter is still Forge's.
        page.press("#settings-tab", "Control+Enter")
        assert page.evaluate("window.generated") == 1

    def test_a_file_changed_on_disk_is_not_saved_over_until_asked(self, open_page, root):
        path = put(root, "color.txt", "red\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.fill(f"{ROW} .mc-wildcards-text", "mine\n")
        import os
        stat = path.stat()
        path.write_bytes(b"theirs\n")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        page.click(f"{ROW} .mc-wildcards-save")
        page.wait_for_selector(f"{ROW} .mc-wildcards-save-anyway")
        assert status(page)["kind"] == "warn"
        assert path.read_bytes() == b"theirs\n"
        assert page.evaluate("window.shown") == [], "the server logged its own refusal"
        page.click(f"{ROW} .mc-wildcards-save-anyway")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards').dataset.dirty === 'false'")
        assert path.read_bytes() == b"mine\n"

    def test_new_makes_a_file_and_opens_it(self, opened, root):
        page, _served = opened
        page.click(f"{ROW} .mc-wildcards-new")
        assert page.evaluate(f"document.activeElement === document.querySelector('{ROW} .mc-wildcards-naming-input')")
        page.fill(f"{ROW} .mc-wildcards-naming-input", "hair/style")
        page.press(f"{ROW} .mc-wildcards-naming-input", "Enter")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards-file-name').textContent === '__hair/style__'")
        assert (root / "hair" / "style.txt").read_bytes() == b""
        assert names(page) == [["hair/style", "0 lines"]]
        assert page.is_hidden(f"{ROW} .mc-wildcards-naming")

    def test_a_name_the_server_refuses_is_said_in_its_words(self, opened, root):
        page, _served = opened
        page.click(f"{ROW} .mc-wildcards-new")
        page.fill(f"{ROW} .mc-wildcards-naming-input", "a..b")
        page.click(f"{ROW} .mc-wildcards-naming-ok")
        page.wait_for_selector(f"{ROW} .mc-wildcards-status:not([hidden])")
        said = status(page)
        assert said["kind"] == "warn"
        with pytest.raises(api.Refused) as refusal:
            api.check_name("a..b")
        assert said["text"] == refusal.value.message
        assert list(root.iterdir()) == []
        assert page.evaluate("window.shown") == [], "the server logged its own refusal"

    def test_an_empty_name_is_refused_here_and_logged_from_here(self, opened):
        page, served = opened
        page.click(f"{ROW} .mc-wildcards-new")
        page.click(f"{ROW} .mc-wildcards-naming-ok")
        assert status(page) == {"text": "A wildcard needs a name.", "kind": "warn"}
        assert page.evaluate("window.shown") == [
            {"text": "A wildcard needs a name.", "kind": "warn", "where": "the wildcards manager"}]
        assert served.asked == [("GET", "/list")]

    def test_escape_in_the_name_box_puts_it_away(self, opened):
        page, _served = opened
        page.click(f"{ROW} .mc-wildcards-new")
        page.press(f"{ROW} .mc-wildcards-naming-input", "Escape")
        assert page.is_hidden(f"{ROW} .mc-wildcards-naming")

    def test_rename_moves_the_file_and_the_try_prompt_follows(self, open_page, root):
        put(root, "color.txt", "red\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.click(f"{ROW} .mc-wildcards-rename")
        assert page.input_value(f"{ROW} .mc-wildcards-naming-input") == "color"
        page.fill(f"{ROW} .mc-wildcards-naming-input", "palette/color")
        page.click(f"{ROW} .mc-wildcards-naming-ok")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards-file-name').textContent === '__palette/color__'")
        assert (root / "palette" / "color.txt").read_bytes() == b"red\n"
        assert not (root / "color.txt").exists()
        assert names(page) == [["palette/color", "1 line"]]
        assert page.input_value(f"{ROW} .mc-wildcards-try-prompt") == "__palette/color__"
        assert status(page) == {"text": "Renamed to __palette/color__.", "kind": ""}

    def test_delete_takes_a_second_press_and_the_first_lapses(self, open_page, root):
        put(root, "color.txt", "red\n")
        page, served = open_page(clock=True)
        loaded(page)
        choose(page, "color")
        page.click(f"{ROW} .mc-wildcards-delete")
        assert page.text_content(f"{ROW} .mc-wildcards-delete") == "Press again to delete"
        page.clock.run_for(4100)
        assert page.text_content(f"{ROW} .mc-wildcards-delete") == "Delete"
        assert ("POST", "/delete") not in served.asked
        page.click(f"{ROW} .mc-wildcards-delete")
        page.click(f"{ROW} .mc-wildcards-delete")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards-file').hidden")
        assert not (root / "color.txt").exists()
        assert names(page) == []
        assert status(page) == {"text": "Deleted __color__.", "kind": ""}


# --------------------------------------------------------------------------- #
# Leaving a file with changes
# --------------------------------------------------------------------------- #


class TestLeavingAChangedFile:
    @pytest.fixture
    def two(self, open_page, root):
        put(root, "color.txt", "red\n")
        put(root, "weather.txt", "sun\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.fill(f"{ROW} .mc-wildcards-text", "red\npink\n")
        page.click(f"{ROW} .mc-wildcards-item[data-name='weather']")
        page.wait_for_selector(f"{ROW} .mc-wildcards-leave:not([hidden])")
        return page, served

    def test_keep_editing_stays(self, two, root):
        page, _served = two
        assert page.text_content(f"{ROW} .mc-wildcards-leave-text") == "Your changes to __color__ are not saved."
        page.click(f"{ROW} .mc-wildcards-leave-keep")
        assert page.is_hidden(f"{ROW} .mc-wildcards-leave")
        assert page.text_content(f"{ROW} .mc-wildcards-file-name") == "__color__"
        assert text_of(page) == "red\npink\n"
        assert (root / "color.txt").read_bytes() == b"red\n"

    def test_discard_goes_and_writes_nothing(self, two, root):
        page, _served = two
        page.click(f"{ROW} .mc-wildcards-leave-discard")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards-file-name').textContent === '__weather__'")
        assert (root / "color.txt").read_bytes() == b"red\n"

    def test_save_saves_and_goes(self, two, root):
        page, _served = two
        page.click(f"{ROW} .mc-wildcards-leave-save")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards-file-name').textContent === '__weather__'")
        assert (root / "color.txt").read_bytes() == b"red\npink\n"

    def test_escape_is_keep_editing(self, two):
        page, _served = two
        page.keyboard.press("Escape")
        assert page.is_hidden(f"{ROW} .mc-wildcards-leave")
        assert page.text_content(f"{ROW} .mc-wildcards-file-name") == "__color__"


# --------------------------------------------------------------------------- #
# Upload, import, refresh
# --------------------------------------------------------------------------- #


class TestBringingFilesIn:
    def test_upload_adds_files_byte_for_byte_and_offers_to_replace(self, opened, root, tmp_path):
        page, served = opened
        sent = tmp_path / "sent"
        sent.mkdir()
        (sent / "color.txt").write_bytes(b"red\r\nblue\r\n")
        (sent / "weather.txt").write_bytes(b"\xef\xbb\xbfsun\nrain\n")
        (sent / "notes.md").write_bytes(b"# not a wildcard\n")
        page.set_input_files(f"{ROW} .mc-wildcards-picker",
                             [str(sent / "color.txt"), str(sent / "weather.txt"), str(sent / "notes.md")])
        page.wait_for_function(f"document.querySelectorAll('{ROW} .mc-wildcards-item').length === 2")
        assert (root / "color.txt").read_bytes() == b"red\r\nblue\r\n"
        assert (root / "weather.txt").read_bytes() == b"\xef\xbb\xbfsun\nrain\n"
        said = status(page)
        assert said["kind"] == "warn"
        assert said["text"].startswith("Added 2 files. 1 file was not added: notes.md: ")
        # The log is told how many were refused, never which.
        assert page.evaluate("window.shown") == [
            {"text": "1 uploaded file was not added.", "kind": "warn", "where": "the wildcards manager"}]

        (sent / "color.txt").write_bytes(b"green\n")
        page.set_input_files(f"{ROW} .mc-wildcards-picker", [str(sent / "color.txt")])
        page.wait_for_selector(f"{ROW} .mc-wildcards-replace")
        assert status(page)["text"].startswith("1 file is there already.")
        assert (root / "color.txt").read_bytes() == b"red\r\nblue\r\n"
        page.click(f"{ROW} .mc-wildcards-replace")
        page.wait_for_function(f"document.querySelector('{ROW} .mc-wildcards-status-text').textContent === 'Replaced 1 file.'")
        assert (root / "color.txt").read_bytes() == b"green\n"
        uploads = [entry for entry in served.asked if entry[1] == "/upload"]
        assert len(uploads) == 3

    def test_import_copies_dynamic_prompts_files_and_says_what_it_did(self, opened, root, tmp_path, monkeypatch):
        page, _served = opened
        theirs = tmp_path / "dp"
        put(theirs, "color.txt", "red\n")
        put(theirs, "people/names.txt", "Ada\n")
        put(theirs, "styles.yaml", "a: b\n")
        put(root, "people/names.txt", "Grace\n")
        monkeypatch.setattr(api, "dynamic_prompts_folder", lambda opts=None: theirs)
        page.click(f"{ROW} .mc-wildcards-import")
        page.wait_for_function(f"document.querySelectorAll('{ROW} .mc-wildcards-item').length === 2")
        assert (root / "color.txt").read_bytes() == b"red\n"
        assert (root / "people" / "names.txt").read_bytes() == b"Grace\n"
        assert status(page) == {"kind": "", "text": (
            "Copied 1 file from Dynamic Prompts' folder. 1 was left: another file of that name is "
            "here. 1 JSON or YAML file was not copied: only .txt files are wildcard files here.")}

    def test_import_with_no_folder_says_where_to_put_files(self, opened, monkeypatch):
        page, _served = opened
        monkeypatch.setattr(api, "dynamic_prompts_folder", lambda opts=None: None)
        page.click(f"{ROW} .mc-wildcards-import")
        # The page says it is copying as it asks, and the server's answer takes that
        # line's place: wait for the answer, not for the status to show -- read as it
        # showed, this was the copying line whenever the answer came a moment later.
        page.wait_for_function(f"""() => {{
            const node = document.querySelector('{ROW} .mc-wildcards-status-text');
            return !!node && !node.textContent.startsWith("Copying from"); }}""")
        assert status(page)["text"].startswith("Dynamic Prompts' wildcards folder was not found")

    def test_refresh_reads_the_folder_again(self, opened, root):
        page, served = opened
        put(root, "late.txt", "a\nb\n")
        page.click(f"{ROW} .mc-wildcards-refresh")
        page.wait_for_function(f"document.querySelectorAll('{ROW} .mc-wildcards-item').length === 1")
        assert names(page) == [["late", "2 lines"]]
        assert status(page) == {"text": "Read the folder again: 1 file.", "kind": ""}
        assert ("POST", "/refresh") in served.asked


# --------------------------------------------------------------------------- #
# Try
# --------------------------------------------------------------------------- #


class TestTry:
    def test_try_draws_what_a_batch_draws(self, open_page, root):
        put(root, "color.txt", "red\nblue\ngreen\nteal\n")
        put(root, "animal.txt", "cat\ndog\nfox\n")
        page, served = open_page()
        loaded(page)
        page.fill(f"{ROW} .mc-wildcards-try-prompt", "a __color__ __animal__")
        page.fill(f"{ROW} .mc-wildcards-try-seed", "1234")
        page.fill(f"{ROW} .mc-wildcards-try-count", "5")
        page.click(f"{ROW} .mc-wildcards-try-go")
        page.wait_for_function(f"document.querySelectorAll('{ROW} .mc-wildcards-tried-item').length === 5")
        drawn = page.evaluate(f"""() => [...document.querySelectorAll('{ROW} .mc-wildcards-tried-item')]
            .map((row) => [row.querySelector('.mc-wildcards-tried-seed').textContent,
                           row.querySelector('.mc-wildcards-tried-text').textContent])""")
        seeds = [1234 + index for index in range(5)]
        expected = mc_wildcards.Library().fill(["a __color__ __animal__"] * 5, seeds)
        assert drawn == [[str(seed), text] for seed, text in zip(seeds, expected)]
        assert page.is_hidden(f"{ROW} .mc-wildcards-try-note")

    def test_without_a_seed_the_seed_drawn_is_said_and_missing_names_are_named(self, opened):
        page, _served = opened
        page.fill(f"{ROW} .mc-wildcards-try-prompt", "__nowhere__ sky")
        page.press(f"{ROW} .mc-wildcards-try-prompt", "Enter")
        page.wait_for_function(f"!document.querySelector('{ROW} .mc-wildcards-try-note').hidden")
        note = page.text_content(f"{ROW} .mc-wildcards-try-note")
        assert re.match(r"A random seed: \d+\. No file has lines for __nowhere__; it stays", note)
        assert page.evaluate("window.generated") == 0

    def test_try_draws_from_the_saved_file_and_says_so_while_it_has_changes(self, open_page, root):
        put(root, "color.txt", "red\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.fill(f"{ROW} .mc-wildcards-text", "blue\n")
        page.fill(f"{ROW} .mc-wildcards-try-seed", "7")
        page.click(f"{ROW} .mc-wildcards-try-go")
        page.wait_for_function(f"!document.querySelector('{ROW} .mc-wildcards-try-note').hidden")
        assert page.text_content(f"{ROW} .mc-wildcards-tried-text") == "red"
        assert "changes not saved yet" in page.text_content(f"{ROW} .mc-wildcards-try-note")


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #


class TestRequests:
    def test_a_request_never_answered_ends_at_its_deadline_and_is_logged(self, open_page, root):
        page, served = open_page(clock=True, hold={"/list"})
        page.wait_for_function(f"{STATE}.requests === 1")
        page.wait_for_timeout(300)
        assert served.asked == [("GET", "/list")] and status(page) is None
        page.clock.run_for(20_100)
        page.wait_for_selector(f"{ROW} .mc-wildcards-status:not([hidden])")
        said = status(page)
        assert said["kind"] == "warn" and "did not answer in time" in said["text"]
        assert page.evaluate("window.shown") == [
            {"text": said["text"], "kind": "warn", "where": "the wildcards manager"}]
        assert page.evaluate(f"{STATE}.last.ok") is False

    @pytest.mark.parametrize("answer", [
        (502, "text/html", b"<html><body>Bad gateway</body></html>"),
        (422, "application/json", b'{"detail": [{"loc": ["query", "name"], "msg": "Field required"}]}'),
    ], ids=["a proxy's page", "FastAPI's own refusal"])
    def test_a_refusal_the_server_never_worded_is_said_and_logged_here(self, open_page, root,
                                                                         answer):
        """The server logs the refusals it words; one it never got to word -- a proxy's
        page, a request FastAPI would not read -- reaches the log from the page."""
        put(root, "color.txt", "red\n")
        page, served = open_page()
        loaded(page)
        served.raw["/file"] = answer
        page.click(f"{ROW} .mc-wildcards-item[data-name=\"color\"]")
        page.wait_for_selector(f"{ROW} .mc-wildcards-status[data-kind=warn]")
        said = status(page)
        assert said == {"text": f"The WebUI refused that request ({answer[0]}).", "kind": "warn"}
        assert page.evaluate("window.shown") == [
            {"text": said["text"], "kind": "warn", "where": "the wildcards manager"}]
        assert page.evaluate(f"document.querySelector('{ROW} .mc-wildcards-file').hidden")

    def test_every_request_is_one_fetch_with_a_deadline(self):
        source = SCRIPT.read_text(encoding="utf-8")
        assert source.count("fetch(") == 1, "every request goes through ask()"
        assert "AbortController" in source and "controller.abort()" in source
        for word in ("setInterval", "EventSource", "WebSocket", "requestAnimationFrame"):
            assert word not in source, word

    def test_a_post_carries_the_pages_origin_for_the_servers_check(self, opened, root):
        page, served = opened
        put(root, "color.txt", "red\n")
        page.click(f"{ROW} .mc-wildcards-refresh")
        page.wait_for_function(f"document.querySelectorAll('{ROW} .mc-wildcards-item').length === 1")
        posted = served.headers[-1]
        assert posted.get("origin") == page.evaluate("location.origin")
        assert api.mc_gallery_quadrant.same_origin(posted)


# --------------------------------------------------------------------------- #
# On the pop-over
# --------------------------------------------------------------------------- #


SHEET_SCOPE = ".mc-sheet-layer[data-sheet=wildcards]"


class TestOnThePopOver:
    def test_open_draws_the_manager_on_the_pop_over_and_reads_its_list(self, opened, root):
        page, served = opened
        put(root, "color.txt", "red\nblue\n")
        assert page.evaluate("!!window.mcWildcards.open()") is True
        loaded(page, "sheet")
        assert names(page, SHEET_SCOPE) == [["color", "2 lines"]]
        assert page.text_content(f"{SHEET_SCOPE} .mc-sheet-title") == "Wildcards"
        assert page.evaluate("!!window.mcWildcards.open()") is True, "a second open is the same sheet"
        assert page.locator(".mc-sheet-layer").count() == 1

    @pytest.mark.parametrize("row, display", [(False, "block"), (True, "none")],
                             ids=["no settings row", "settings row never seen"])
    def test_open_works_whether_or_not_the_settings_page_was_opened(self, open_page, root, row, display):
        """Conversation+'s @ list opens the manager from LLM Studio's tab, on a page
        whose Settings page may never have been built or looked at."""
        put(root, "color.txt", "red\n")
        page, served = open_page(row=row, display=display)
        quiet(page, served)
        assert served.asked == []
        assert page.evaluate("!!window.mcWildcards.open()") is True
        loaded(page, "sheet")
        assert names(page, SHEET_SCOPE) == [["color", "1 line"]]
        quiet(page, served)
        assert served.asked == [("GET", "/list")], "the sheet reads the list; the unseen row does not"

    def test_open_with_a_name_opens_that_file(self, opened, root):
        page, _served = opened
        put(root, "people/names.txt", "Ada\n")
        page.evaluate("window.mcWildcards.open({name: 'people/names'})")
        page.wait_for_function(f"(document.querySelector(\"{SHEET_SCOPE} .mc-wildcards-file-name\") || {{}}).textContent === '__people/names__'")
        assert text_of(page, SHEET_SCOPE) == "Ada\n"

    def test_escape_and_close_put_it_away(self, opened):
        page, _served = opened
        page.evaluate("window.mcWildcards.open()")
        loaded(page, "sheet")
        page.keyboard.press("Escape")
        page.wait_for_function("!document.querySelector('.mc-sheet-layer')")
        assert [m["view"] for m in page.evaluate(STATE)["managers"]] == ["settings"]
        page.evaluate("window.mcWildcards.open()")
        loaded(page, "sheet")
        page.click(f"{SHEET_SCOPE} .mc-wildcards-close")
        page.wait_for_function("!document.querySelector('.mc-sheet-layer')")

    def test_escape_in_the_name_box_puts_the_box_away_and_not_the_sheet(self, opened):
        page, _served = opened
        page.evaluate("window.mcWildcards.open()")
        loaded(page, "sheet")
        page.click(f"{SHEET_SCOPE} .mc-wildcards-new")
        page.keyboard.press("Escape")
        assert page.is_hidden(f"{SHEET_SCOPE} .mc-wildcards-naming")
        assert page.locator(".mc-sheet-layer").count() == 1
        page.keyboard.press("Escape")
        page.wait_for_function("!document.querySelector('.mc-sheet-layer')")

    def test_a_change_is_asked_about_before_the_sheet_goes_and_ctrl_enter_saves(self, opened, root):
        page, _served = opened
        path = put(root, "color.txt", "red\n")
        page.evaluate("window.mcWildcards.open({name: 'color'})")
        page.wait_for_function(f"(document.querySelector(\"{SHEET_SCOPE} .mc-wildcards-file-name\") || {{}}).textContent === '__color__'")
        page.fill(f"{SHEET_SCOPE} .mc-wildcards-text", "red\ngold\n")
        page.keyboard.press("Escape")
        page.wait_for_selector(f"{SHEET_SCOPE} .mc-sheet-confirm:not([hidden])")
        assert "Your changes to __color__ are not saved." in page.text_content(f"{SHEET_SCOPE} .mc-sheet-confirm")
        page.keyboard.press("Escape")
        assert page.locator(".mc-sheet-layer").count() == 1, "Escape while it asks is keep editing"
        page.focus(f"{SHEET_SCOPE} .mc-wildcards-text")
        page.keyboard.press("Control+Enter")
        page.wait_for_function(f"document.querySelector(\"{SHEET_SCOPE} .mc-wildcards\").dataset.dirty === 'false'")
        assert path.read_bytes() == b"red\ngold\n"
        assert page.evaluate("window.generated") == 0
        page.fill(f"{SHEET_SCOPE} .mc-wildcards-text", "red\ngold\nsilver\n")
        page.click(f"{SHEET_SCOPE} .mc-sheet-close")
        page.wait_for_selector(f"{SHEET_SCOPE} .mc-sheet-confirm:not([hidden])")
        page.click(f"{SHEET_SCOPE} .mc-sheet-discard")
        page.wait_for_function("!document.querySelector('.mc-sheet-layer')")
        assert path.read_bytes() == b"red\ngold\n"


# --------------------------------------------------------------------------- #
# Layout under the host's rules
# --------------------------------------------------------------------------- #


class TestLayout:
    def test_the_hosts_rules_do_not_reach_the_managers_colours_and_spacing(self, open_page, root):
        put(root, "color.txt", "red\n{a|b}\n")
        page, served = open_page()
        loaded(page)
        choose(page, "color")
        page.click(f"{ROW} .mc-wildcards-new")
        page.click(f"{ROW} .mc-wildcards-naming-ok")
        found = page.evaluate(f"""() => {{
            const css = (selector, property) => getComputedStyle(document.querySelector('{ROW} ' + selector))[property];
            return {{
                lines: css('.mc-wildcards-item-lines', 'color'),
                name: css('.mc-wildcards-item-name', 'color'),
                counts: css('.mc-wildcards-file-counts', 'color'),
                warn: css('.mc-wildcards-status-text', 'color'),
                padding: css('.mc-wildcards-save', 'paddingLeft'),
                margin: css('.mc-wildcards-save', 'marginBottom'),
                boxMargin: css('.mc-wildcards-text', 'marginBottom'),
                wrap: css('.mc-wildcards-text', 'whiteSpace'),
            }}; }}""")
        assert found["lines"] == "rgb(110, 110, 110)" == found["counts"]
        assert found["name"] == "rgb(20, 20, 20)"
        assert found["warn"] == "rgb(200, 30, 30)"
        assert found["padding"] == "12px"
        assert found["margin"] == "0px" == found["boxMargin"]
        assert found["wrap"] == "pre", "a line is never wrapped into two"

    def test_hidden_stays_hidden_under_a_themes_display_rule(self, opened):
        page, _served = opened
        page.evaluate("document.documentElement.classList.add('hostile')")
        shown = page.evaluate(f"""() => ['.mc-wildcards-status', '.mc-wildcards-file']
            .map((selector) => getComputedStyle(document.querySelector('{ROW} ' + selector)).display)""")
        assert shown == ["none", "none"]

    def test_the_list_is_beside_the_file_and_above_it_when_narrow(self, open_page, root):
        put(root, "color.txt", "red\n")
        for width, beside in ((1200, True), (560, False)):
            page, served = open_page(width=width)
            loaded(page)
            choose(page, "color")
            boxes = page.evaluate(f"""() => {{
                const box = (s) => document.querySelector('{ROW} ' + s).getBoundingClientRect();
                const side = box('.mc-wildcards-side'), pane = box('.mc-wildcards-pane');
                return {{sideRight: side.right, paneLeft: pane.left, sideBottom: side.bottom, paneTop: pane.top}}; }}""")
            if beside:
                assert boxes["sideRight"] <= boxes["paneLeft"]
            else:
                assert boxes["sideBottom"] <= boxes["paneTop"]

    def test_its_section_of_the_stylesheet_states_no_colour_of_its_own(self):
        text = STYLE.read_text(encoding="utf-8")
        start = text.index("/* ==========================================================================\n   Wildcards\n")
        end = text.index("/* ==========================================================================\n   Voice Box\n")
        assert start < end
        section = re.sub(r"/\*.*?\*/", "", text[start:end], flags=re.S)
        for part in section.split("}"):
            if "{" not in part:
                continue
            selector, body = part.rsplit("{", 1)
            if selector.strip().startswith("@"):
                continue
            for declaration in body.split(";"):
                if ":" not in declaration or declaration.strip().startswith("--mc-wildcards"):
                    continue
                value = declaration.split(":", 1)[1]
                assert not re.search(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(", value), declaration
            assert ".svelte" not in selector
