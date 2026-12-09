"""LLM Studio's Conversation pop-up on a real Gradio 4.40 page, driven by a real browser.

The pop-up as screens, one step at a time (2026-12-05: "the views are hard to
navigate ... top layer to nest: new thread, system prompt, character,
generation settings that are simple not the complicated ones like repeat and
penalty"). The node harness and the stand-in Gradio in ``tests/conftest.py``
hold the pieces; only a real Gradio says whether its event graph does what the
pieces assume: that a screen the page shows is the one Python drew, that a row
redrawn by one handler is pressed by the script and answered by another, that
‹ steps back on a screen below the top and closes from the top, that a hidden
text box the shared sheet writes is heard by Gradio, that a hidden channel
moves the pop-up once a handler is done -- and above all that a favourite with
another character, remembered, then that character chosen, lands on the
thread starred, which rests on the drop-down's own ``change`` running after
the press that set it.

This builds the panel itself (``mc_llm_chat_panel.build()``) inside
``#mc-llm-studio`` with the real ``javascript/llm_studio.js``,
``javascript/mc_sheet.js`` and ``style.css``, on the host the tests stand in
(``tests/conftest.py``'s modules), over a data folder of its own with two
characters and their threads, and a model that thinks (a Qwen4 GGUF header
written into that folder, as Setup would name it), and drives it in Chromium.
The full-window system prompt editor is the Forge Assistant's and is not on
this page: a stand-in records whom it was opened for.

It needs Gradio 4.40.0 (with the pins Mini Paint NEO's ``tests/requirements.txt``
names), Playwright and pytest (``tests/conftest.py`` imports it), which the
suite's own interpreter does not have, so
``tests/test_llm_studio_conversation_live.py`` runs it in the interpreter
``MC_GRADIO_PYTHON`` names and skips without one. Run by hand::

    <venv>/bin/python tests/live/llm_studio_conversation_live.py

It prints one JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import json
import re
import socket
import struct
import sys
import tempfile
import traceback
from pathlib import Path

import forge_bundle

ROOT = Path(__file__).resolve().parents[2]

# Forge's script.js, as far as this extension leans on it (as in
# llm_studio_row_live.py): gradioApp(), and the two callback lists. Then the
# Forge Assistant's full-window system prompt editor, as far as LLM Studio
# opens it: a stand-in that records whom it was opened for.
HEAD = """
<script>
window.gradioApp = function () {
    const app = document.getElementsByTagName("gradio-app")[0];
    return app && app.shadowRoot ? app.shadowRoot : document;
};
const __uiLoaded = [], __afterUpdate = [];
let __loaded = false, __queued = false;
window.onUiLoaded = (fn) => __uiLoaded.push(fn);
window.onAfterUiUpdate = (fn) => __afterUpdate.push(fn);
window.onUiUpdate = () => {};
new MutationObserver(() => {
    if (__queued) return;
    __queued = true;
    requestAnimationFrame(() => {
        __queued = false;
        if (!__loaded && document.querySelector("#mc-llm-chat-transcript")) {
            __loaded = true;
            __uiLoaded.forEach((fn) => { try { fn(); } catch (e) { console.error(e); } });
        }
        if (__loaded) __afterUpdate.forEach((fn) => { try { fn(); } catch (e) { console.error(e); } });
    });
}).observe(document.documentElement, {childList: true, subtree: true, attributes: true, characterData: true});
window.forgeAssistant = window.forgeAssistant || {};
window.forgeAssistant.systemEditor = {
    open(who) { (window.__opened = window.__opened || []).push(who); },
};
</script>
<script>
%(sheet)s
</script>
<script>
%(script)s
</script>
"""

QWEN4 = "Qwen4-27B-UD-Q4_K_XL.gguf"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def a_gguf(path: Path, architecture: str, name: str) -> Path:
    """A GGUF header naming its architecture and its own name, and nothing it
    would be loaded by: enough for LLM Studio to know the model (mc_gguf)."""
    import mc_gguf

    def text(value: str) -> bytes:
        data = value.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    pairs = [text("general.architecture") + struct.pack("<I", mc_gguf.STRING) + text(architecture),
             text("general.name") + struct.pack("<I", mc_gguf.STRING) + text(name)]
    header = mc_gguf.MAGIC + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(pairs))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"".join(pairs) + b"\0" * 64)
    return path


class Configuration:
    """What Setup says LLM Studio runs, as far as the generation settings read it."""

    def __init__(self, model):
        self.model = str(model)
        self.profile = None


def host(data: Path):
    """The host the tests stand in, with the real Gradio, over ``data``, and
    Qwen4 as the model Setup runs."""
    import inspect

    import gradio  # first, so conftest's stand-in is not installed

    # Stock 4.40.0's Chatbot takes no ``autoscroll``, which the panel passes;
    # the user's Forge Neo builds it on a 4.40-lineage Gradio of its own that
    # does (CLAUDE.md, "Gradio's chat bubble is a button").
    if "autoscroll" not in inspect.signature(gradio.Chatbot.__init__).parameters:
        chatbot = gradio.Chatbot

        def without_autoscroll(*args, autoscroll=None, **kwargs):
            return chatbot(*args, **kwargs)

        gradio.Chatbot = without_autoscroll

    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(ROOT))
    import conftest  # noqa: F401  -- installs the host's modules

    import mc_llm_generation
    import mc_llm_paths

    mc_llm_paths.data_root = lambda: data
    model = a_gguf(data / "models" / QWEN4, "qwen4exp", "Qwen4 27B")
    mc_llm_generation._configuration = lambda: Configuration(model)


def threads(data: Path) -> dict:
    """Ada with three threads, Bob with two -- Bob's oldest starred."""
    import mc_llm_chat_panel
    import mc_llm_state
    from prompt_master.chat.characters import Character
    from prompt_master.chat.history import ASSISTANT, USER, ChatStore

    held = mc_llm_chat_panel._characters()
    for name in ("Ada", "Bob"):
        held.save(Character(name=name, context=f"{name}, who answers briefly."))
    chats = ChatStore.from_paths(mc_llm_paths_app())
    made = {}
    for who, titles in (("Ada", ("harbour at night", "a desert road", "the last train")),
                        ("Bob", ("bob's first walk", "bob's market day"))):
        for title in titles:
            conversation = chats.new(who)
            conversation.title = title
            conversation.append(USER, f"Tell me about {title}.")
            conversation.append(ASSISTANT, f"{title}, briefly.")
            chats.save(conversation)
            made[title] = conversation.identifier
    chats.set_pinned("Bob", made["bob's first walk"], True)
    mc_llm_state.remember(character="Ada", thread=made["the last train"])
    return made


def mc_llm_paths_app():
    import mc_llm_paths

    return mc_llm_paths.app_paths()


def build():
    import gradio as gr

    import mc_llm_chat_panel

    # The faces beside the messages are files in LLM Studio's data folder,
    # served by Gradio's own ``/file=`` route as the WebUI serves its data
    # folder (``allowed_paths`` at the launch). Until 2026-12-06 this page drew
    # none: each face's address had lost its slash
    # (mc_llm_attachments.file_data), Gradio's file-url threw "Invalid URL"
    # for each, and that was taken for the stand-in's failing -- it was the
    # user's "bc", a face's alternative text cut to its circle.
    script = (ROOT / "javascript" / "llm_studio.js").read_text(encoding="utf-8")
    sheet = (ROOT / "javascript" / "mc_sheet.js").read_text(encoding="utf-8")
    css = (ROOT / "style.css").read_text(encoding="utf-8")
    with gr.Blocks(head=HEAD % {"script": script, "sheet": sheet}, css=css,
                   analytics_enabled=False) as demo:
        with gr.Column(elem_id="mc-llm-studio", elem_classes=["mc-llm-studio"]):
            mc_llm_chat_panel.build()
    return demo


def launch_browser(playwright):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from llm_studio_row_live import launch_browser as launch

    return launch(playwright)


SHEET = "#mc-llm-chat-conversation"
CHIP = "#mc-llm-chat-to-conversation"
BACK = "#mc-llm-chat-conversation-back"
HEADING = "() => document.querySelector('#mc-llm-chat-title .mc-llm-heading').textContent"
# Where the pop-up is: open or not, the screen it says, the screens drawn, its
# title and what ‹ says.
PLACE = """() => { const sheet = document.querySelector('#mc-llm-chat-conversation');
    const open = !!sheet && getComputedStyle(sheet).display !== 'none';
    const shown = sheet ? [...sheet.querySelectorAll('.mc-llm-screen')]
        .filter((n) => n.getClientRects().length > 0)
        .map((n) => n.id.replace('mc-llm-chat-screen-', '')) : [];
    const title = document.querySelector('#mc-llm-chat-conversation-title');
    const back = document.querySelector('#mc-llm-chat-conversation-back');
    return {open, screen: sheet ? sheet.getAttribute('data-mc-screen') : null, shown,
            title: title ? title.textContent.trim() : null,
            back: back ? back.textContent.trim() : null,
            scroll: sheet ? sheet.scrollTop : 0}; }"""
ON_SCREEN = """(name) => { const sheet = document.querySelector('#mc-llm-chat-conversation');
    return !!sheet && getComputedStyle(sheet).display !== 'none'
        && sheet.getAttribute('data-mc-screen') === name
        && document.querySelector('#mc-llm-chat-screen-' + name).getClientRects().length > 0; }"""
OPEN = "() => getComputedStyle(document.querySelector('#mc-llm-chat-conversation')).display !== 'none'"
LISTED = """(id) => [...document.querySelectorAll('#' + id + ' .mc-llm-thread-open')].map((b) => ({
    who: b.getAttribute('data-character'), title: b.querySelector('.mc-llm-thread-title').textContent,
    current: b.getAttribute('aria-current') === 'true',
    starred: b.parentElement.getAttribute('data-pinned') === 'true'}))"""
CARD = """() => { const card = document.querySelector('#mc-llm-chat-thread-card');
    const label = card && card.querySelector('.mc-llm-thread-now .mc-llm-go-label');
    const status = card && card.querySelector('.mc-llm-thread-now .mc-llm-go-status');
    return {title: label ? label.textContent : null, status: status ? status.textContent : null}; }"""
SHOWN = "(selector) => { const n = document.querySelector(selector); return !!n && n.getClientRects().length > 0; }"
TEXT = "(selector) => { const n = document.querySelector(selector); return n ? n.textContent.trim() : null; }"
VALUE = "(selector) => { const n = document.querySelector(selector); return n ? n.value : null; }"
# The thread's generation card as drawn: the thinking choice (shown or not, and
# which), the numbers, reply length, where the values come from, and the bar.
GENERATION = """(which) => { const at = (id) => document.querySelector('#mc-llm-chat-' + which + '-' + id);
    const number = (id) => { const box = at(id) && at(id).querySelector('input[type=number]');
        return box ? Number(box.value) : null; };
    const thinking = at('thinking');
    const checked = thinking ? [...thinking.querySelectorAll('label')]
        .filter((l) => (l.querySelector('input') || {}).checked).map((l) => l.textContent.trim()) : [];
    const reply = at('reply-tokens') && at('reply-tokens').querySelector('input');
    const reset = document.querySelector(which === 'generation' ? '#mc-llm-chat-generation-reset'
                                                                : '#mc-llm-chat-defaults-reset');
    const bar = reset && reset.closest('.mc-llm-generation-bar');
    const line = document.querySelector('#mc-llm-chat-generation-head .mc-llm-card-line');
    return {thinking_shown: !!thinking && thinking.getClientRects().length > 0, thinking: checked,
            temperature: number('temperature'), top_p: number('top-p'), top_k: number('top-k'),
            min_p: number('min-p'), reply: reply ? reply.value : null,
            following: line ? line.textContent.trim() : null,
            bar: !!bar && bar.getClientRects().length > 0,
            bar_line: bar && bar.querySelector('.mc-llm-bar-text')
                ? bar.querySelector('.mc-llm-bar-text').textContent.trim() : ''}; }"""
GO_STATUS = """(where) => { const row = document.querySelector('#mc-llm-chat-conversation [data-mc-go="' + where + '"]');
    const status = row && row.querySelector('.mc-llm-go-status');
    const lit = row && row.querySelector('.mc-llm-go-on');
    return row ? {status: status ? status.textContent : null,
                  on: status ? status.getAttribute('data-on') : null,
                  lit: lit ? lit.textContent : null} : null; }"""
SECTION = """(id) => { const value = document.querySelector('#' + id + ' .mc-llm-section-value');
    return value ? {text: value.textContent, on: value.getAttribute('data-on')} : null; }"""
# The pop-up's own scroll, and where something in it is: the pop-up put so
# that `selector` stands at `share` of its height, and read back as the
# pop-up's scroll and the thing's distance from the pop-up's top edge.
PUT = """([selector, share]) => { const sheet = document.querySelector('#mc-llm-chat-conversation');
    const it = document.querySelector(selector).getBoundingClientRect();
    sheet.scrollTop = Math.max(0, sheet.scrollTop + it.top - sheet.getBoundingClientRect().top
                               - sheet.clientHeight * share); }"""
WHERE = """(selector) => { const sheet = document.querySelector('#mc-llm-chat-conversation');
    return {top: sheet.scrollTop, at: Math.round(document.querySelector(selector).getBoundingClientRect().top
                                                 - sheet.getBoundingClientRect().top)}; }"""
SCROLLS = """() => { const sheet = document.querySelector('#mc-llm-chat-conversation');
    return sheet.scrollHeight > sheet.clientHeight + 20; }"""
SIZE = """() => { const sheet = document.querySelector('#mc-llm-chat-conversation');
    return {client: sheet.clientHeight, height: sheet.scrollHeight}; }"""
# Gradio 4.40's address for an event that skips the queue: a press of the
# pop-up's is answered there.
ANSWERED = lambda url: "/run/predict" in url or "/api/predict" in url  # noqa: E731
# Marks the `n`th shown match of `selector` (from the end when negative) so
# it can be named; a row a redraw replaces is named by its screen instead. A
# match that is drawn nowhere (XTC's threshold while XTC is off) is skipped.
MARK = """([selector, n]) => { const all = [...document.querySelectorAll(selector)]
        .filter((one) => one.getClientRects().length);
    all[n < 0 ? all.length + n : n].setAttribute('data-probe', 'pressed'); }"""


def _same(record, scrolled: bool = True) -> bool:
    """Whether the pop-up and the thing in it were where they had been put --
    put, with ``scrolled``, somewhere the pop-up had been scrolled to."""
    return bool(record) and record.get("before") == record.get("after") \
        and (not scrolled or record.get("before", {}).get("top", 0) > 0)


def main() -> int:  # noqa: C901 -- one walk through the pop-up, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-conversation-live-"))
    host(data)
    made = threads(data)
    demo = build()
    port = free_port()
    app, _url, _share = demo.launch(server_name="127.0.0.1", server_port=port,
                                    prevent_thread_lock=True, quiet=True, show_api=False,
                                    share=False, allowed_paths=[str(data)])
    bundle = forge_bundle.install(app)
    url = f"http://127.0.0.1:{port}/"
    found: dict = {}
    errors: list = []

    import mc_llm_chat_panel
    import mc_llm_generation
    import mc_llm_injection
    from prompt_master.chat.characters import Character  # noqa: F401

    def generation_kept(title: str) -> dict:
        return mc_llm_generation.for_thread("Ada", made[title])

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            page = browser.new_context(viewport={"width": 1200, "height": 900}).new_page()
            page.on("pageerror", lambda error: errors.append(
                f"pageerror: {error} | {(getattr(error, 'stack', '') or '').splitlines()[:4]}"))
            page.on("console", lambda message: errors.append(f"console.{message.type}: {message.text}")
                    if message.type == "error" and "Failed to load resource" not in message.text else None)

            def place():
                return page.evaluate(PLACE)

            def on(screen: str, timeout: int = 10000):
                page.wait_for_function(ON_SCREEN, arg=screen, timeout=timeout)

            def go(where: str):
                page.click(f'{SHEET} [data-mc-go="{where}"]')
                on(where)

            def heading_has(text: str, timeout: int = 15000):
                page.wait_for_function("(t) => document.querySelector('#mc-llm-chat-title .mc-llm-heading')"
                                       ".textContent.includes(t)", arg=text, timeout=timeout)

            def open_pop_up():
                page.click(CHIP)
                on("top")

            def to_threads():
                # "All threads ›": a Gradio button the page steps in on.
                page.click("#mc-llm-chat-go-threads")
                on("threads")

            def open_thread(title: str, section: str = "threads"):
                to_threads()
                page.click(f"#mc-llm-chat-{section} .mc-llm-thread-row:has-text(\"{title}\") "
                           ".mc-llm-thread-open")
                heading_has(title)
                on("top")

            def fill_number(selector: str, value: str):
                page.click(selector)
                page.keyboard.press("Control+A")
                page.keyboard.type(value)
                page.evaluate("() => document.activeElement && document.activeElement.blur()")

            def in_sheet(text: str):
                """The shared sheet's large box: typed into, then Done."""
                page.wait_for_selector(".mc-sheet-text", state="visible", timeout=10000)
                said = {"title": page.evaluate(TEXT, ".mc-sheet-title"),
                        "sub": page.evaluate(TEXT, ".mc-sheet-sub")}
                page.fill(".mc-sheet-text", text)
                page.click(".mc-sheet-done")
                page.wait_for_selector(".mc-sheet-text", state="detached", timeout=10000)
                return said

            page.goto(url)
            page.wait_for_selector(CHIP, timeout=30000)
            if bundle == "forge":
                found["forge_bundle_served"] = forge_bundle.served(page)

            found["chips"] = page.evaluate("""() => [...document.querySelectorAll(
                '.mc-llm-chat-header button')].map((b) => b.textContent.trim()).filter(Boolean)""")

            # -- the top: this thread, the system prompt, who, Generation, More --
            open_pop_up()
            page.wait_for_function("() => (document.querySelector('#mc-llm-chat-thread-card') || {})"
                                   ".textContent.includes('the last train')", timeout=10000)
            page.wait_for_function("() => { const t = document.querySelector('#mc-llm-chat-generation-thinking');"
                                   " return !!t && t.getClientRects().length > 0; }", timeout=10000)
            found["top"] = {
                "place": place(), "card": page.evaluate(CARD),
                "who": page.evaluate(TEXT, "#mc-llm-chat-character-card .mc-llm-go-label"),
                "edit": page.evaluate(TEXT, "#mc-llm-chat-edit-character"),
                "system": page.evaluate(TEXT, "#mc-llm-chat-system-card .mc-llm-card-line"),
                "generation": page.evaluate(GENERATION, "generation"),
                "more": page.evaluate(GO_STATUS, "more"),
                "talking_to_hidden": not page.evaluate(SHOWN, "#mc-llm-chat-who"),
                "nav_hidden": not page.evaluate(SHOWN, "#mc-llm-chat-conversation-nav"),
            }

            # -- every thread, a step in -------------------------------------------
            page.click("#mc-llm-chat-go-threads")
            on("threads")
            page.wait_for_function("document.querySelectorAll('#mc-llm-chat-threads .mc-llm-thread-open')"
                                   ".length === 3", timeout=10000)
            found["threads"] = {"place": place(),
                                "favourites": page.evaluate(LISTED, "mc-llm-chat-favourites"),
                                "threads": page.evaluate(LISTED, "mc-llm-chat-threads")}

            # Star Ada's "harbour at night": it goes first and into Favourites,
            # and the pop-up stays where it is.
            page.click("#mc-llm-chat-threads .mc-llm-thread-row:has-text('harbour at night') "
                       ".mc-llm-thread-star")
            page.wait_for_function("""() => [...document.querySelectorAll(
                '#mc-llm-chat-favourites .mc-llm-thread-open')].length === 2""", timeout=10000)
            page.wait_for_function("""() => { const first = document.querySelector(
                '#mc-llm-chat-threads .mc-llm-thread-title');
                return first && first.textContent === 'harbour at night'; }""", timeout=10000)
            found["starred"] = {"place": place(),
                                "favourites": page.evaluate(LISTED, "mc-llm-chat-favourites"),
                                "threads": page.evaluate(LISTED, "mc-llm-chat-threads")}

            # ‹, pressed by a person below the top: a step back, the pop-up open;
            # the top drawn again, so the star shows on the thread's card.
            page.click(BACK)
            on("top")
            page.wait_for_timeout(500)
            found["stepped_back"] = {"place": place()}

            # A thread opened from Threads: the top shows it, the pop-up stays.
            open_thread("a desert road")
            page.wait_for_function("() => (document.querySelector('#mc-llm-chat-thread-card') || {})"
                                   ".textContent.includes('a desert road')", timeout=10000)
            found["opened_thread"] = {"place": place(), "card": page.evaluate(CARD),
                                      "heading": page.evaluate(HEADING)}

            # -- Generation, in "a desert road" ---------------------------------
            # A number moved is the thread's own, the bar says so.
            fill_number("#mc-llm-chat-generation-temperature input[type=number]", "0.9")
            page.wait_for_function("(s) => { const n = document.querySelector(s);"
                                   " return !!n && n.getClientRects().length > 0; }",
                                   arg="#mc-llm-chat-generation-reset", timeout=10000)
            page.wait_for_timeout(400)      # the release after the last input
            found["temperature"] = {"kept": generation_kept("a desert road"),
                                    "drawn": page.evaluate(GENERATION, "generation")}
            # Thinking High: kept, and the values follow the set with thinking.
            page.click("#mc-llm-chat-generation-thinking span:text-is('High')")
            page.wait_for_function("() => (document.querySelector('#mc-llm-chat-generation-head') || {})"
                                   ".textContent.includes('with thinking')", timeout=10000)
            page.wait_for_timeout(300)
            found["thinking"] = {"kept": generation_kept("a desert road"),
                                 "drawn": page.evaluate(GENERATION, "generation"),
                                 "more_row": page.evaluate(GO_STATUS, "generation-more")}
            # More settings, a step in: thinking's length and its keeping, DRY.
            go("generation-more")
            found["more_settings"] = {
                "place": place(),
                "length": page.evaluate(SHOWN, "#mc-llm-chat-generation-thinking-length"),
                "keep": page.evaluate(SHOWN, "#mc-llm-chat-generation-keep-thinking"),
                "dry_before": page.evaluate(SHOWN, "#mc-llm-chat-generation-dry-multiplier"),
            }
            page.click("#mc-llm-chat-generation-dry input[type=checkbox]")
            dry = "#mc-llm-chat-generation-dry-multiplier input[type=number]"
            page.wait_for_selector(dry, state="visible", timeout=10000)
            fill_number(dry, "0.8")
            page.wait_for_function("() => { const n = document.querySelector("
                                   "'#mc-llm-chat-generation-dry-multiplier input[type=number]');"
                                   " return n && Number(n.value) === 0.8; }", timeout=10000)
            page.wait_for_timeout(500)
            found["dry"] = {"kept": generation_kept("a desert road")}

            # The pop-up holds where it is put while an option in it is used
            # (2026-11-09: "interacting with the options in the conversation
            # menu often makes the menu scroll without me taking action"), on a
            # window short enough for More settings to scroll.
            page.set_viewport_size({"width": 1200, "height": 520})
            page.wait_for_timeout(400)
            held = {"scrolls": page.evaluate(SCROLLS)}

            def used(name, selector, act, measured=None):
                page.evaluate(PUT, [selector, 0.5])
                before = page.evaluate(WHERE, measured or selector)
                act()
                page.wait_for_timeout(900)      # the server's answer, drawn
                held[name] = {"before": before, "after": page.evaluate(WHERE, measured or selector)}

            used("dry box", dry, lambda: fill_number(dry, "0.6"))
            held["dry kept"] = generation_kept("a desert road").get("dry_multiplier")
            page.evaluate(MARK, ["#mc-llm-chat-screen-generation-more input[type=range]", -1])
            slider = "input[type=range][data-probe=pressed]"
            used("slider pressed", slider, lambda: page.click(slider))
            used("slider moved by a key", slider, lambda: page.keyboard.press("ArrowRight"))

            # The top, scrolled to its foot; a step into More starts at More's
            # top, and a step back finds the top where it was left.
            page.click(BACK)
            on("top")
            page.wait_for_timeout(400)
            page.evaluate("() => document.querySelector('#mc-llm-chat-more-row').scrollIntoView({block: 'end'})")
            page.wait_for_timeout(200)
            left_at = place()["scroll"]
            go("more")
            stepped_in = place()["scroll"]
            page.click(BACK)
            on("top")
            page.wait_for_timeout(300)
            held["steps"] = {"left at": left_at, "stepped in": stepped_in,
                             "back at": place()["scroll"]}
            found["held"] = held
            page.set_viewport_size({"width": 1200, "height": 900})
            page.wait_for_timeout(300)

            # -- the pop-up closed and opened again ------------------------------
            # ‹ at the top closes; a tap outside (a script's press of ‹) closes
            # from a screen below; the chip opens at the top, whatever showed
            # last, drawn from what is kept -- changed meanwhile behind the page,
            # as another window would change it.
            page.click(BACK)
            page.wait_for_function(f"!({OPEN})()", timeout=10000)
            closed_at_top = not page.evaluate(OPEN)
            open_pop_up()
            go("generation-more")
            page.evaluate("() => document.querySelector('#mc-llm-chat-conversation-back').click()")
            page.wait_for_function(f"!({OPEN})()", timeout=10000)
            closed_below = not page.evaluate(OPEN)
            mc_llm_generation.choose("Ada", made["a desert road"], "dry_multiplier", 1.25)
            open_pop_up()
            reopened_at = place()
            go("generation-more")
            page.wait_for_function("(s) => { const n = document.querySelector(s); return n && n.value === '1.25'; }",
                                   arg=dry, timeout=10000)
            found["reopened"] = {"closed at the top": closed_at_top, "closed below": closed_below,
                                 "opened at": reopened_at, "dry": page.evaluate(VALUE, dry)}
            page.click(BACK)
            on("top")

            # Another of Ada's threads: its own settings, which are none.
            open_thread("harbour at night")
            page.wait_for_function("() => (document.querySelector('#mc-llm-chat-thread-card') || {})"
                                   ".textContent.includes('harbour at night')", timeout=10000)
            page.wait_for_timeout(500)
            found["other_thread"] = {"drawn": page.evaluate(GENERATION, "generation"),
                                     "kept": generation_kept("harbour at night")}

            # "It should be default until I override for a thread": + New thread
            # pressed in the tuned thread starts at the defaults, on the top.
            open_thread("a desert road")
            page.wait_for_function("() => { const n = document.querySelector("
                                   "'#mc-llm-chat-generation-temperature input[type=number]');"
                                   " return n && Number(n.value) === 0.9; }", timeout=10000)
            page.click("#mc-llm-chat-new-thread")
            page.wait_for_function("() => !document.querySelector('#mc-llm-chat-title .mc-llm-heading')"
                                   ".textContent.includes('a desert road')", timeout=15000)
            page.wait_for_timeout(600)
            found["new_thread"] = {"place": place(), "card": page.evaluate(CARD),
                                   "drawn": page.evaluate(GENERATION, "generation"),
                                   "heading": page.evaluate(HEADING)}

            # "... and then kept for that thread through sessions": the page
            # loaded again, the tuned thread opened, its settings still there.
            page.reload()
            page.wait_for_selector(CHIP, timeout=30000)
            open_pop_up()
            open_thread("a desert road")
            page.wait_for_function("() => { const n = document.querySelector("
                                   "'#mc-llm-chat-generation-temperature input[type=number]');"
                                   " return n && Number(n.value) === 0.9; }", timeout=10000)
            next_session = {"drawn": page.evaluate(GENERATION, "generation")}
            go("generation-more")
            page.wait_for_function("(s) => { const n = document.querySelector(s); return n && n.value === '1.25'; }",
                                   arg=dry, timeout=10000)
            next_session["dry"] = page.evaluate(VALUE, dry)
            found["next_session"] = next_session
            page.click(BACK)
            on("top")

            # The model's defaults, a step in from Generation's Defaults….
            go("defaults")
            page.wait_for_function("() => { const t = document.querySelector('#mc-llm-chat-defaults-thinking');"
                                   " return !!t && t.getClientRects().length > 0; }", timeout=10000)
            found["defaults"] = {"place": place(),
                                 "drawn": page.evaluate(GENERATION, "defaults")}
            page.click(BACK)
            on("top")

            # -- the character -----------------------------------------------------
            # Edit Ada: a screen of its own, its long texts as rows. Greeting in
            # the shared sheet's large box, written into the hidden box Gradio
            # hears; the system prompt row opens the full-window editor.
            page.click("#mc-llm-chat-edit-character")
            on("character")
            page.wait_for_function("() => (document.querySelector('#mc-llm-chat-character-texts') || {})"
                                   ".textContent.includes('System prompt')", timeout=10000)
            editor = {"place": place(),
                      "rows": page.evaluate("""() => [...document.querySelectorAll(
                          '#mc-llm-chat-character-texts .mc-llm-go-label')].map((n) => n.textContent)""")}
            page.click('#mc-llm-chat-character-texts [data-mc-long="mc-llm-chat-greeting"]')
            editor["sheet"] = in_sheet("Hello there, traveller.")
            page.wait_for_function("() => document.querySelector('#mc-llm-chat-greeting textarea')"
                                   ".value === 'Hello there, traveller.'", timeout=10000)
            page.wait_for_function("() => (document.querySelector('#mc-llm-chat-character-texts') || {})"
                                   ".textContent.includes('Hello there, traveller.')", timeout=10000)
            editor["greeting row"] = page.evaluate(
                TEXT, '#mc-llm-chat-character-texts [data-mc-long="mc-llm-chat-greeting"] .mc-llm-go-status')
            page.click('#mc-llm-chat-character-texts [data-mc-system]')
            page.wait_for_timeout(200)
            page.click("#mc-llm-chat-save-character")
            on("top")
            page.wait_for_timeout(500)
            editor["after save"] = place()
            editor["saved greeting"] = mc_llm_chat_panel._characters().load("Ada").greeting
            found["editor"] = editor

            # The system prompt card's Edit… opens the same editor; once it says
            # it saved, the card is drawn again from what is on disk.
            page.click("#mc-llm-chat-system-open")
            page.wait_for_timeout(300)
            loaded = mc_llm_chat_panel._characters().load("Ada")
            loaded.system = "Answer in one line."
            mc_llm_chat_panel._characters().save(loaded)
            page.evaluate("""() => document.dispatchEvent(new CustomEvent('mc:system-prompt-saved',
                {detail: {character: 'Ada', source: 'editor'}}))""")
            page.wait_for_selector('#mc-llm-chat-system-card [data-own="true"]', timeout=10000)
            found["system"] = {"opened for": page.evaluate("() => window.__opened || []"),
                               "card": page.evaluate(TEXT, "#mc-llm-chat-system-card .mc-llm-card-line")}

            # + New character: a screen titled so, Create, and Cancel a step back.
            page.click("#mc-llm-chat-new-character")
            on("character")
            page.wait_for_timeout(300)
            found["new_character"] = {"place": place(),
                                      "save": page.evaluate(TEXT, "#mc-llm-chat-save-character")}
            page.click("#mc-llm-chat-editor-cancel")
            on("top")
            found["new_character"]["cancelled"] = place()

            # -- a delete asks first -------------------------------------------------
            to_threads()
            page.click("#mc-llm-chat-thread-danger .mc-llm-danger-ask")
            page.wait_for_selector("#mc-llm-chat-thread-keep", state="visible", timeout=10000)
            asked = {"asking": page.evaluate(f"() => document.querySelector('{SHEET}').getAttribute('data-mc-asking')"),
                     "question": page.evaluate(TEXT, "#mc-llm-chat-thread-danger .mc-llm-danger-question")}
            page.click("#mc-llm-chat-thread-keep")
            page.wait_for_timeout(300)
            asked["after keep"] = page.evaluate(f"() => document.querySelector('{SHEET}').getAttribute('data-mc-asking')")
            asked["confirm hidden"] = not page.evaluate(SHOWN, "#mc-llm-chat-thread-keep")
            asked["still there"] = mc_llm_chat_panel._chats().path_for(
                "Ada", made["a desert road"]).is_file()
            found["danger"] = asked
            page.click(BACK)
            on("top")

            # -- every character, a step in: Bob chosen ----------------------------
            go("characters")
            characters = {"place": place(),
                          "rows": page.evaluate("""() => [...document.querySelectorAll(
                              '#mc-llm-chat-characters .mc-llm-character-row')].map((r) => ({
                              who: r.getAttribute('data-character'),
                              current: r.getAttribute('aria-current') === 'true'}))""")}
            page.click("#mc-llm-chat-characters .mc-llm-character-row[data-character='Bob']")
            heading_has("Bob")
            on("top")
            page.wait_for_timeout(600)
            characters["heading"] = page.evaluate(HEADING)
            characters["card"] = page.evaluate(CARD)
            characters["who"] = page.evaluate(TEXT, "#mc-llm-chat-character-card .mc-llm-go-label")
            found["characters"] = characters

            # A favourite with another character, from Bob: Ada's starred thread,
            # not Ada's newest.
            to_threads()
            page.click("#mc-llm-chat-favourites .mc-llm-thread-row:has-text('harbour at night') "
                       ".mc-llm-thread-open")
            heading_has("harbour at night")
            page.wait_for_timeout(600)      # anything chained after the change has run
            found["favourite"] = {
                "heading": page.evaluate(HEADING), "place": place(),
                "transcript": page.evaluate("""() => document.querySelector('#mc-llm-chat-transcript')
                    .textContent.includes('Tell me about harbour at night.')"""),
            }

            # -- More: an emotion -----------------------------------------------------
            go("more")
            go("emotion")
            emotion = {"place": place()}
            page.wait_for_selector("#mc-llm-chat-screen-emotion .mc-llm-emotion-choice >> nth=1",
                                   state="visible", timeout=10000)
            page.click("#mc-llm-chat-screen-emotion .mc-llm-emotion-choice >> nth=1")
            page.wait_for_selector('#mc-llm-chat-emotion .mc-llm-section-value[data-on="true"]',
                                   timeout=10000)
            emotion["section"] = page.evaluate(SECTION, "mc-llm-chat-emotion")
            emotion["heading_on"] = page.evaluate("""() => document.querySelector(
                '#mc-llm-chat-title .mc-llm-heading').getAttribute('data-emotion')""")
            emotion["dot"] = page.evaluate(f"""() => getComputedStyle(document.querySelector(
                '{CHIP}'), '::before').content""")
            page.click(BACK)
            on("more")
            page.wait_for_function("""() => { const s = document.querySelector(
                '#mc-llm-chat-more-rows [data-mc-go="emotion"] .mc-llm-go-status');
                return s && s.getAttribute('data-on') === 'true'; }""", timeout=10000)
            emotion["more row"] = page.evaluate(GO_STATUS, "emotion")
            page.click(BACK)
            on("top")
            page.wait_for_function("""() => { const s = document.querySelector(
                '#mc-llm-chat-more-row .mc-llm-go-on'); return !!s; }""", timeout=10000)
            emotion["top row"] = page.evaluate(GO_STATUS, "more")
            emotion["system adds"] = page.evaluate(TEXT, "#mc-llm-chat-system-card .mc-llm-system-adds")
            # Chosen near the foot of the screen, on a window short enough for
            # the screen to scroll: the pop-up holds while the list is drawn again.
            page.set_viewport_size({"width": 1200, "height": 420})
            go("more")
            go("emotion")
            page.wait_for_timeout(300)
            page.evaluate(MARK, ["#mc-llm-chat-screen-emotion .mc-llm-emotion-choice", -1])
            choice = ".mc-llm-emotion-choice[data-probe=pressed]"
            page.evaluate(PUT, [choice, 0.85])
            screen_box = "#mc-llm-chat-screen-emotion"
            before = page.evaluate(WHERE, screen_box)
            size_before = page.evaluate(SIZE)
            # Its answer held half a second, as a remote connection holds it:
            # Gradio makes a block waiting for its answer 96 px tall, which grew
            # the pop-up and left it a few pixels off once the answer came.
            answers = []

            def holding(route):
                answers.append(route)

            page.route(ANSWERED, holding)
            page.click(choice)
            page.wait_for_timeout(500)
            waiting = {"where": page.evaluate(WHERE, screen_box), "size": page.evaluate(SIZE),
                       "held": len(answers)}
            for route in answers:
                route.continue_()
            page.unroute(ANSWERED, holding)
            page.wait_for_timeout(900)
            emotion["held"] = {"scrolls": page.evaluate(SCROLLS), "before": before,
                               "after": page.evaluate(WHERE, screen_box)}
            emotion["waiting"] = dict(waiting, before={"where": before, "size": size_before})
            emotion["chosen last"] = page.evaluate(SECTION, "mc-llm-chat-emotion")
            found["emotion"] = emotion
            page.set_viewport_size({"width": 1200, "height": 900})
            page.click(BACK)
            on("more")
            page.click(BACK)
            on("top")

            # -- How full the context is: the meter, a press, Trim -------------------
            meter = "#mc-llm-chat-status .mc-llm-context-shown"
            page.click(BACK)
            page.wait_for_function(f"!({OPEN})()", timeout=10000)
            page.wait_for_selector(meter, state="visible", timeout=10000)
            context = {"meter": page.evaluate(f"() => document.querySelector('{meter}').textContent"),
                       "inside the line": page.evaluate(f"""() => {{
                           const line = document.querySelector('#mc-llm-chat-status').getBoundingClientRect();
                           const m = document.querySelector('{meter}').getBoundingClientRect();
                           return m.top >= line.top - 1 && m.bottom <= line.bottom + 1
                               && m.right <= line.right + 1 && m.right > line.right - 40; }}""")}
            page.click(meter)
            on("context")
            context["place"] = place()
            context["section"] = page.evaluate(SECTION, "mc-llm-chat-context-section")
            fill_number("#mc-llm-chat-context-keep input[type=number]", "0")
            page.click("#mc-llm-chat-context-trim")
            page.wait_for_function("""() => (document.querySelector('#mc-llm-chat-status')
                .textContent || '').includes('Sending the latest')""", timeout=10000)
            context["trimmed"] = page.evaluate(TEXT, "#mc-llm-chat-status .mc-llm-notice")
            page.wait_for_timeout(900)
            context["meter after"] = page.evaluate(
                f"() => (document.querySelector('{meter}') || {{}}).textContent || null")
            page.click(BACK)
            on("more")
            context["back to"] = place()
            found["context"] = context

            # -- Injection: the words in the shared sheet, Save, Tell the model -------
            go("injection")
            injection = {"place": place()}
            page.click('#mc-llm-chat-injection-words-row [data-mc-long]')
            injection["sheet"] = in_sheet("rain +2\ndelve ban")
            page.wait_for_function("() => document.querySelector('#mc-llm-chat-injection-words textarea')"
                                   ".value === 'rain +2\\ndelve ban'", timeout=10000)
            page.click("#mc-llm-chat-injection-save")
            page.wait_for_function("""() => { const v = document.querySelector(
                '#mc-llm-chat-injection .mc-llm-section-value');
                return v && v.textContent === '2 words · odds'; }""", timeout=10000)
            injection["saved"] = page.evaluate(SECTION, "mc-llm-chat-injection")
            injection["read rows"] = page.evaluate("""() => [...document.querySelectorAll(
                '#mc-llm-chat-injection-read .mc-llm-injection-read > li')].map((li) =>
                li.textContent.trim())""")
            injection["said"] = page.evaluate(TEXT, "#mc-llm-chat-status .mc-llm-notice")
            page.click("#mc-llm-chat-injection-prompt input[type=checkbox]")
            page.wait_for_function("""() => { const v = document.querySelector(
                '#mc-llm-chat-injection .mc-llm-section-value');
                return v && v.textContent.includes('odds and prompt'); }""", timeout=10000)
            injection["told"] = page.evaluate(SECTION, "mc-llm-chat-injection")
            injection["box kept"] = page.evaluate(VALUE, "#mc-llm-chat-injection-words textarea")
            injection["words row"] = page.evaluate(
                TEXT, "#mc-llm-chat-injection-words-row .mc-llm-go-status")
            injection["vector state"] = page.evaluate(TEXT, "#mc-llm-chat-vector-state")
            injection["vector controls"] = page.evaluate("""() => ['vector-choice',
                'vector-strength', 'vector-first', 'vector-last', 'vector-add',
                'vector-apply'].map((id) => !!document.querySelector('#mc-llm-chat-' + id))""")
            injection["kept"] = [record.to_dict() for record in mc_llm_injection._read().values()]
            found["injection"] = injection
            page.click(BACK)
            on("more")
            page.click(BACK)
            on("top")
            page.click(BACK)
            page.wait_for_function(f"!({OPEN})()", timeout=10000)
            browser.close()
    except Exception as error:      # a walk that stopped: said, and every check after it fails
        errors.append(f"stopped: {type(error).__name__}: {str(error)[:600]}")
        errors.append(traceback.format_exc()[-1500:])
    finally:
        demo.close()

    top = found.get("top", {})
    threads_seen = found.get("threads", {})
    starred = found.get("starred", {})
    held = found.get("held", {})
    emotion = found.get("emotion", {})
    context = found.get("context", {})
    injection = found.get("injection", {})

    def at(record, screen, title=None, back=None) -> bool:
        place = (record or {}).get("place", record) or {}
        return (place.get("open") is True and place.get("screen") == screen
                and place.get("shown") == [screen]
                and (title is None or place.get("title") == title)
                and (back is None or place.get("back") == back))

    checks = {
        "one Conversation chip, none of the six": (
            "Conversation" in found.get("chips", [])
            and not ({"Threads", "Character", "Emotion", "Start with", "You", "Voice"}
                     & set(found.get("chips", [])))),
        "the chip opens the top alone, titled, ‹ saying Chat": at(
            top, "top", "Conversation", "‹ Chat"),
        "the top shows this thread, who and the system prompt in force": (
            top.get("card", {}).get("title") == "the last train"
            and (top.get("card", {}).get("status") or "").startswith("2 messages")
            and top.get("who") == "Ada" and top.get("edit") == "Edit Ada"
            and (top.get("system") or "").startswith("Default, built from Ada")),
        "Talking to's drop-down and the channel are not drawn": (
            top.get("talking_to_hidden") is True and top.get("nav_hidden") is True),
        "Generation on top: Qwen4 thinks, Off, at its recommended values and length": (
            top.get("generation", {}).get("thinking_shown") is True
            and top.get("generation", {}).get("thinking") == ["Off"]
            and top.get("generation", {}).get("temperature") == 0.7
            and top.get("generation", {}).get("top_p") == 0.8
            and "131,072" in (top.get("generation", {}).get("reply") or "")
            and "Qwen4 27B without thinking" in (top.get("generation", {}).get("following") or "")
            and top.get("generation", {}).get("bar") is False),
        "More says what is in it": (
            "Emotion" in ((top.get("more") or {}).get("status") or "")
            and not (top.get("more") or {}).get("lit")),
        "All threads steps in, ‹ saying Conversation": at(
            threads_seen, "threads", "Threads", "‹ Conversation"),
        "Favourites lists the starred thread, whose it is": threads_seen.get("favourites") == [
            {"who": "Bob", "title": "bob's first walk", "current": False, "starred": True}],
        "Threads lists Ada's, the one open marked": (
            [row["title"] for row in threads_seen.get("threads", [])]
            == ["the last train", "a desert road", "harbour at night"]
            and [row["current"] for row in threads_seen.get("threads", [])] == [True, False, False]),
        "a star puts the thread first and in Favourites, on the same screen": (
            at(starred, "threads")
            and [row["title"] for row in starred.get("threads", [])][:1] == ["harbour at night"]
            and starred.get("threads", [{}])[0].get("starred") is True
            and {row["title"] for row in starred.get("favourites", [])}
            == {"harbour at night", "bob's first walk"}),
        "‹ below the top steps back, the pop-up open": at(
            found.get("stepped_back"), "top", "Conversation", "‹ Chat"),
        "a thread opened from Threads: the top shows it, the pop-up open": (
            at(found.get("opened_thread"), "top")
            and found.get("opened_thread", {}).get("card", {}).get("title") == "a desert road"
            and "a desert road" in (found.get("opened_thread", {}).get("heading") or "")),
        "a number moved is the thread's own, and the bar says so": (
            found.get("temperature", {}).get("kept") == {"temperature": 0.9}
            and found.get("temperature", {}).get("drawn", {}).get("bar") is True
            and "Temperature" in (found.get("temperature", {}).get("drawn", {}).get("bar_line") or "")),
        "Thinking High is kept, the values follow the set with thinking": (
            found.get("thinking", {}).get("kept") == {"temperature": 0.9, "thinking": "high"}
            and found.get("thinking", {}).get("drawn", {}).get("thinking") == ["High"]
            and found.get("thinking", {}).get("drawn", {}).get("temperature") == 0.9
            and found.get("thinking", {}).get("drawn", {}).get("top_p") == 0.95
            and "Thinking" in ((found.get("thinking", {}).get("more_row") or {}).get("status") or "")),
        "More settings steps in, with thinking's length and keeping": (
            at(found.get("more_settings"), "generation-more", "More generation settings",
               "‹ Conversation")
            and found.get("more_settings", {}).get("length") is True
            and found.get("more_settings", {}).get("keep") is True
            and found.get("more_settings", {}).get("dry_before") is False),
        "DRY switched on and moved is kept with the thread": (
            found.get("dry", {}).get("kept", {}).get("dry_multiplier") == 0.8),
        "the pop-up holds while the DRY box is typed into": (
            held.get("scrolls") is True and _same(held.get("dry box"))
            and held.get("dry kept") == 0.6),
        "the pop-up holds while a slider is pressed and moved by a key": (
            _same(held.get("slider pressed")) and _same(held.get("slider moved by a key"))),
        "a step in starts at the screen's top, a step back where it was left": (
            (held.get("steps", {}).get("left at") or 0) > 0
            and held.get("steps", {}).get("stepped in") == 0
            and held.get("steps", {}).get("back at") == held.get("steps", {}).get("left at")),
        "‹ at the top closes; a tap outside closes from below; the chip opens the top": (
            found.get("reopened", {}).get("closed at the top") is True
            and found.get("reopened", {}).get("closed below") is True
            and at(found.get("reopened", {}).get("opened at"), "top", "Conversation", "‹ Chat")),
        "the pop-up again: settings drawn from what is kept": (
            float(found.get("reopened", {}).get("dry") or -1) == 1.25),
        "another thread has its own settings, which are none": (
            found.get("other_thread", {}).get("kept") == {}
            and found.get("other_thread", {}).get("drawn", {}).get("temperature") == 0.7
            and found.get("other_thread", {}).get("drawn", {}).get("thinking") == ["Off"]
            and found.get("other_thread", {}).get("drawn", {}).get("bar") is False),
        "+ New thread from a tuned thread starts at the defaults, on the top": (
            at(found.get("new_thread"), "top")
            and found.get("new_thread", {}).get("drawn", {}).get("temperature") == 0.7
            and found.get("new_thread", {}).get("drawn", {}).get("thinking") == ["Off"]
            and found.get("new_thread", {}).get("drawn", {}).get("bar") is False
            and found.get("new_thread", {}).get("card", {}).get("status") == "No messages yet"
            and "a desert road" not in (found.get("new_thread", {}).get("heading") or "")),
        "the tuned thread keeps its settings in the next session": (
            found.get("next_session", {}).get("drawn", {}).get("temperature") == 0.9
            and found.get("next_session", {}).get("drawn", {}).get("thinking") == ["High"]
            and float(found.get("next_session", {}).get("dry") or -1) == 1.25),
        "Defaults… steps into the model's defaults": (
            at(found.get("defaults"), "defaults", "Generation defaults", "‹ Conversation")
            and found.get("defaults", {}).get("drawn", {}).get("thinking_shown") is True
            and found.get("defaults", {}).get("drawn", {}).get("thinking") == ["Off"]),
        "Edit Ada: a screen titled so, its long texts as rows": (
            at(found.get("editor"), "character", "Edit Ada", "‹ Conversation")
            and found.get("editor", {}).get("rows") == ["Greeting", "Context", "System prompt"]),
        "Greeting in the shared sheet, written into the box, saved, a step back": (
            found.get("editor", {}).get("sheet") == {"title": "Greeting", "sub": "Ada"}
            and found.get("editor", {}).get("greeting row") == "Hello there, traveller."
            and found.get("editor", {}).get("saved greeting") == "Hello there, traveller."
            and at(found.get("editor", {}).get("after save"), "top")),
        "both doors open the full-window system prompt editor for Ada": (
            found.get("system", {}).get("opened for") == ["Ada", "Ada"]),
        "the system card is drawn again once the editor says it saved": (
            found.get("system", {}).get("card") == "Override saved for Ada"),
        "+ New character: titled so, Create, Cancel a step back": (
            at(found.get("new_character"), "character", "New character", "‹ Conversation")
            and found.get("new_character", {}).get("save") == "Create character"
            and at(found.get("new_character", {}).get("cancelled"), "top")),
        "a delete asks first, and Keep keeps": (
            found.get("danger", {}).get("asking") == "thread"
            and "Delete this thread" in (found.get("danger", {}).get("question") or "")
            and found.get("danger", {}).get("after keep") is None
            and found.get("danger", {}).get("confirm hidden") is True
            and found.get("danger", {}).get("still there") is True),
        "every character a step in, and a row chosen talks to it": (
            at(found.get("characters"), "characters", "Talking to", "‹ Conversation")
            and found.get("characters", {}).get("rows")
            == [{"who": "Ada", "current": True}, {"who": "Bob", "current": False}]
            and "Bob" in (found.get("characters", {}).get("heading") or "")
            and found.get("characters", {}).get("who") == "Bob"
            # His first thread as listed: the starred one comes first.
            and found.get("characters", {}).get("card", {}).get("title") == "bob's first walk"),
        "a favourite with another character opens that thread": (
            "Ada" in (found.get("favourite", {}).get("heading") or "")
            and "harbour at night" in (found.get("favourite", {}).get("heading") or "")
            and at(found.get("favourite"), "top")
            and found.get("favourite", {}).get("transcript") is True),
        "an emotion chosen: its screen, its status, the heading and the chip": (
            at(emotion, "emotion", "Emotion", "‹ More")
            and (emotion.get("section") or {}).get("on") == "true"
            and ((emotion.get("section") or {}).get("text") or "").startswith("*")
            and emotion.get("heading_on") == "on"
            and emotion.get("dot") not in ("none", "normal", None)),
        "a step back draws More and the top again with the emotion on": (
            (emotion.get("more row") or {}).get("on") == "true"
            and ((emotion.get("more row") or {}).get("status") or "").startswith("*")
            and ((emotion.get("top row") or {}).get("lit") or "").startswith("On: Emotion (")
            and "Emotion (" in (emotion.get("system adds") or "")),
        "the pop-up holds while an emotion is chosen near its foot": (
            (emotion.get("held") or {}).get("scrolls") is True
            and _same(emotion.get("held"))
            and (emotion.get("chosen last") or {}).get("on") == "true"),
        "the pop-up keeps its size and place while the answer is on its way": (
            (emotion.get("waiting") or {}).get("held", 0) >= 1
            and (emotion.get("waiting") or {}).get("where")
            == ((emotion.get("waiting") or {}).get("before") or {}).get("where")
            and (emotion.get("waiting") or {}).get("size")
            == ((emotion.get("waiting") or {}).get("before") or {}).get("size")),
        "the context meter is at the end of the status line": (
            bool(re.fullmatch(r"≈?[\d,]+ / [\d,]+", context.get("meter") or ""))
            and context.get("inside the line") is True),
        "a press on the meter opens the Context window, a step below More": (
            at(context, "context", "Context window", "‹ More")),
        "Trim says what it kept, and the meter is drawn again": (
            (context.get("trimmed") or "").startswith("Sending the latest 2 of")
            and bool(re.fullmatch(r"≈?[\d,]+ / [\d,]+", context.get("meter after") or ""))
            and at(context.get("back to"), "more", "More", "‹ Conversation")),
        "Injection's words in the shared sheet, kept with the thread on Save": (
            at(injection, "injection", "Injection", "‹ More")
            and (injection.get("sheet") or {}).get("title") == "Injection words"
            and injection.get("saved") == {"text": "2 words · odds", "on": "true"}
            and [row.split()[0] for row in injection.get("read rows", [])] == ["rain", "delve"]
            and (injection.get("said") or "").startswith("2 words kept, weighing the odds")),
        "Tell the model keeps the box with it": (
            (injection.get("told") or {}).get("text") == "2 words · odds and prompt"
            and injection.get("box kept") == "rain +2\ndelve ban"
            and injection.get("words row") == "rain +2 delve ban"
            and injection.get("kept") == [
                {"words": "rain +2\ndelve ban", "odds": True, "prompt": True}]),
        "the control vector's part is there and says where vectors come from": (
            all(injection.get("vector controls") or [False])
            and "llama-cvector-generator" in (injection.get("vector state") or "")),
        "no script errors": not errors,
    }
    if bundle == "forge":
        checks["Forge's patched Gradio bundle is the page's"] = bool(found.get("forge_bundle_served"))
    print(json.dumps({"checks": checks, "found": found, "errors": errors, "made": made}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
