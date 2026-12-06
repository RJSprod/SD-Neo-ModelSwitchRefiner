"""LLM Studio's Conversation tab as a messaging app draws one, on a real Gradio 4.40 page.

The ask (2026-12-06): "this page needs to work more like imessage / other
mobile message apps. I shoudl be able to not only resize the text in the
conversation, but resize the text in the input field i use to send. If i type
something that is long the input field should grow as it wraps text ... I
noticed the chat sender and replier profile image bubble is often cut off the
letter it inserts by default ... Also need to add the attached image to the
edit pop up when i edit a message i previously sent with an image ... make sure
the image attachment is always there visible so it does not get mistakenly
attached."

The node harnesses hold the pieces; only a real page says whether they add up,
because every one of them rests on something Gradio or the browser decides:

* a message's size is Gradio's own ``--chatbot-body-text-size``, which its
  Chatbot writes on the body, so the transcript's declaration has to be the
  nearer one; the send box's size has to outrank the Settings page's, which
  arrives later in the page at the same weight;
* the send box grows by Gradio's own fitting, to Gradio's own ceiling of
  ``max_lines`` lines of 21 pixels, and stops at the stylesheet's share of the
  workspace -- a ``max-height`` against a height Gradio writes inline;
* a face is a file Gradio serves through ``/file=``, with the page's root put in
  front of the address Python gave it: without a slash of its own the address
  was ``http://host:portfile=...``, the picture never loaded, and the browser
  drew Gradio's alternative text, "bot avatar", cut to the circle;
* the edit pop-up's picture is the one Gradio draws in the edit row's chip,
  which arrives with the row;
* the strip of pictures over the composer is hidden by a ``:has()`` rule while
  a picture waits in the composer;
* the send box has a line of its own, the composer's whole width, and the
  paperclip, the picture, the microphone and Send a row under it (the user's
  word: "the message in out field should not share horizontal space") -- a
  Gradio column whose share Gradio writes inline, buttons whose widths Gradio
  writes inline, and on a phone 360 pixels wide a row that has to give way
  somewhere: the picture's chip does, never Send. The edit row behind the
  edit pop-up is laid out the same way, with Save where Send is.

This builds the panel itself (``mc_llm_chat_panel.build()``) inside
``#mc-llm-studio`` with the real ``javascript/llm_studio.js``,
``javascript/mc_message_editor.js``, ``javascript/mc_text_size.js`` and
``style.css``, in Forge's order, on the host the tests stand in
(``tests/conftest.py``), over a data folder of its own -- served by Gradio as
the WebUI's data folder is -- with a thread whose second message carries a
picture, and the Settings page's Conversation text size set to 18 pixels.

Run by ``tests/test_llm_studio_text_size_live.py`` in the interpreter
``MC_GRADIO_PYTHON`` names; by hand::

    <venv>/bin/python tests/live/llm_studio_text_size_live.py

With ``MC_LIVE_SHOTS`` naming a folder, it leaves screenshots there to look at:
the tab at rest, with the sizes chosen, the sliders open, a long message, the
edit pop-up, a picture picked, the dark theme and two phones -- empty, typed
into, editing and with a picture picked. It prints one JSON object and exits 0
only when every check held.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

import forge_bundle
from llm_studio_conversation_live import free_port, host, launch_browser

ROOT = Path(__file__).resolve().parents[2]

SETTINGS_SIZE = 18
"""The Settings page's Conversation text size on this page."""

MESSAGES = 24
TYPING = 22
TYPING_AGAIN = 28
"""What the sliders are moved to: the words of every message, the words typed,
and the typing size again with words in the box."""

# Forge's script.js, as far as this extension leans on it (as in
# llm_studio_row_live.py), then the extension's scripts in Forge's order.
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
</script>
<script>
%(studio)s
</script>
<script>
%(editor)s
</script>
<script>
%(sizes)s
</script>
"""

REPLY = ("The harbour wakes slowly: the water goes from grey to gold, a boat pulls out "
         "past the wall with the gulls behind it, and the first café puts its chairs "
         "out on the stones. ") * 3

LONG = ("I would like to write a longer message this time, the kind that wraps across "
        "several lines of the box, to see the box grow with it the way a messaging "
        "application's does, line by line, until it reaches its share of the screen "
        "and then scrolls inside itself while the conversation above it gives way. ") * 3


def thread(data: Path) -> str:
    """Ada, with a thread whose second message of yours carries a picture."""
    from PIL import Image, ImageDraw

    import mc_llm_attachments
    import mc_llm_chat_panel
    import mc_llm_paths
    import mc_llm_state
    from prompt_master.chat.characters import Character
    from prompt_master.chat.history import ASSISTANT, USER, ChatStore

    mc_llm_chat_panel._characters().save(Character(name="Ada", context="Ada, who answers briefly."))
    picture = Image.new("RGB", (640, 420), (36, 84, 150))
    ImageDraw.Draw(picture).ellipse((220, 90, 420, 290), fill=(242, 196, 64))
    recorded = mc_llm_attachments.store(picture, "Ada")
    chats = ChatStore.from_paths(mc_llm_paths.app_paths())
    conversation = chats.new("Ada")
    conversation.title = "the harbour"
    conversation.append(USER, "Good morning. Tell me about the harbour.")
    conversation.append(ASSISTANT, REPLY)
    conversation.append(USER, "What is in this picture?", image_path=recorded)
    conversation.append(ASSISTANT, "A yellow sun low over a blue sea, and nothing else.")
    chats.save(conversation)
    mc_llm_state.remember(character="Ada", thread=conversation.identifier)
    upload = data / "upload.png"
    Image.new("RGB", (320, 240), (180, 40, 60)).save(upload)
    return conversation.identifier


def forge_stylesheet(data: Path) -> None:
    """``style.css`` on the page the way Forge Neo puts it there: a ``<link>``
    written in front of ``</body>`` by its patch of Gradio's page template
    (``modules/ui_gradio_extensions.py``, ``reload_javascript``), so it comes
    after everything Gradio draws -- the Settings page's ``<style>`` included.

    Not Gradio's own ``css=``: Gradio 4.40 mounts that through ``prefix_css``,
    which keeps each rule and adds a copy under ``gradio-app .gradio-container
    .gradio-container-4-40-0 .contain`` -- heavier than any rule of the page's
    own -- and keeps no ``@supports`` block at all. A cascade checked that way
    is one Forge never has. The file is served from the data folder, which the
    page is allowed to read, as Forge serves it from the extension's.
    """
    import shutil

    import gradio.routes

    sheet = data / "style.css"
    shutil.copy(ROOT / "style.css", sheet)
    link = f'<link rel="stylesheet" property="stylesheet" href="file={sheet.as_posix()}">'
    original = gradio.routes.templates.TemplateResponse

    def template_response(*args, **kwargs):
        response = original(*args, **kwargs)
        response.body = response.body.replace(b"</body>", f"{link}</body>".encode("utf8"))
        response.init_headers()
        return response

    gradio.routes.templates.TemplateResponse = template_response


def build():
    import gradio as gr

    import mc_llm_chat_panel

    studio = (ROOT / "javascript" / "llm_studio.js").read_text(encoding="utf-8")
    editor = (ROOT / "javascript" / "mc_message_editor.js").read_text(encoding="utf-8")
    sizes = (ROOT / "javascript" / "mc_text_size.js").read_text(encoding="utf-8")
    with gr.Blocks(head=HEAD % {"studio": studio, "editor": editor, "sizes": sizes},
                   analytics_enabled=False) as demo:
        with gr.Column(elem_id="mc-llm-studio", elem_classes=["mc-llm-studio"]):
            mc_llm_chat_panel.build()
    return demo


# -- what the page is asked ------------------------------------------------- #

# A colour as four numbers, whatever syntax the browser computed it in.
COLOUR = """
const colour = (value) => {
    const text = String(value || "").trim();
    let m = text.match(/^rgba?\\(([^)]*)\\)$/);
    if (m) {
        const parts = m[1].split(/[\\s,\\/]+/).filter(Boolean).map(Number);
        return [parts[0], parts[1], parts[2], parts.length > 3 ? parts[3] : 1];
    }
    m = text.match(/^color\\(srgb\\s+([^)]*)\\)$/);
    if (m) {
        const parts = m[1].split(/[\\s\\/]+/).filter(Boolean).map(Number);
        return [parts[0] * 255, parts[1] * 255, parts[2] * 255, parts.length > 3 ? parts[3] : 1];
    }
    return text === "transparent" ? [0, 0, 0, 0] : null;
};
const over = (top, bottom) => {
    const a = top[3] + bottom[3] * (1 - top[3]);
    if (!a) return [0, 0, 0, 0];
    return [0, 1, 2].map((i) => (top[i] * top[3] + bottom[i] * bottom[3] * (1 - top[3])) / a)
        .concat([a]);
};
const ground = (node) => {
    let paint = [0, 0, 0, 0];
    for (let at = node; at && at.nodeType === 1; at = at.parentElement) {
        const found = colour(getComputedStyle(at).backgroundColor) || [0, 0, 0, 0];
        paint = over(paint, found);
        if (paint[3] >= 0.999) return paint;
    }
    return over(paint, [255, 255, 255, 1]);
};
const luminance = (c) => {
    const [r, g, b] = c.slice(0, 3).map((v) => {
        const s = v / 255;
        return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const contrast = (a, b) => {
    const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
    return (x + 0.05) / (y + 0.05);
};
"""

# The faces beside the messages: loaded, and the letter whole inside its disc.
FACES = """() => [...document.querySelectorAll('#mc-llm-chat-transcript .avatar-container img')].map((img) => {
    const box = img.getBoundingClientRect();
    const ring = img.parentElement.getBoundingClientRect();
    const out = {src: img.getAttribute('src') || '', alt: img.alt,
                 loaded: img.complete && img.naturalWidth > 0, natural: img.naturalWidth,
                 shown: [Math.round(box.width), Math.round(box.height)],
                 ring: [Math.round(ring.width), Math.round(ring.height)],
                 padding: getComputedStyle(img).paddingTop};
    if (!out.loaded) return out;
    const w = img.naturalWidth, h = img.naturalHeight;
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const g = canvas.getContext('2d');
    g.drawImage(img, 0, 0);
    const d = g.getImageData(0, 0, w, h).data;
    let ink = 0, worst = 0, left = w, right = -1, top = h, bottom = -1;
    for (let y = 0; y < h; y += 1) for (let x = 0; x < w; x += 1) {
        const i = (y * w + x) * 4;
        if (d[i + 3] > 200 && d[i] > 225 && d[i + 1] > 225 && d[i + 2] > 225) {
            ink += 1;
            left = Math.min(left, x); right = Math.max(right, x);
            top = Math.min(top, y); bottom = Math.max(bottom, y);
            worst = Math.max(worst, Math.hypot(x + 0.5 - w / 2, y + 0.5 - h / 2) / (w / 2));
        }
    }
    return Object.assign(out, {ink, worst: Math.round(worst * 100) / 100,
                               tall: (bottom - top + 1) / h, width: w});
})"""

# Sizes as the reader sees them: a reply's words, one of yours, the send box,
# and what the tab's root says is chosen.
SIZES = """() => {
    const words = (role) => {
        const node = document.querySelector('#mc-llm-chat-transcript button[data-testid="' + role + '"] p');
        return node ? parseFloat(getComputedStyle(node).fontSize) : null;
    };
    const box = document.querySelector('#mc-llm-chat-message textarea');
    const studio = document.getElementById('mc-llm-studio');
    return {reply: words('bot'), yours: words('user'),
            typing: box ? parseFloat(getComputedStyle(box).fontSize) : null,
            marks: [studio.getAttribute('data-mc-message-size'),
                    studio.getAttribute('data-mc-typing-size')]};
}"""

# The bubbles: their corners, and each one's words against its own fill.
BUBBLES = """() => {""" + COLOUR + """
    const of = (role) => {
        const row = document.querySelector('#mc-llm-chat-transcript .message-row.' + role + '-row');
        const bubble = row && row.querySelector(':scope > .flex-wrap');
        const words = bubble && bubble.querySelector('p');
        if (!bubble || !words) return null;
        const style = getComputedStyle(bubble);
        const fill = ground(bubble);
        const ink = colour(getComputedStyle(words).color);
        const inner = getComputedStyle(bubble.querySelector('.message'));
        return {radius: [style.borderTopLeftRadius, style.borderTopRightRadius,
                         style.borderBottomRightRadius, style.borderBottomLeftRadius]
                    .map((v) => parseFloat(v)),
                fill: fill.map(Math.round), contrast: Math.round(contrast(fill, over(ink, fill)) * 100) / 100,
                shadow: style.boxShadow, inner: [inner.backgroundColor, inner.borderTopWidth]};
    };
    const probe = document.createElement('span');
    probe.style.color = 'var(--color-accent)';
    document.getElementById('mc-llm-studio').appendChild(probe);
    const accent = colour(getComputedStyle(probe).color);
    probe.remove();
    return {yours: of('user'), reply: of('bot'), accent: accent && accent.map(Math.round)};
}"""

# The strip of pictures over the composer.
STRIP = """() => {
    const strip = document.getElementById('mc-llm-chat-pictures');
    const composer = document.getElementById('mc-llm-chat-composer');
    if (!strip || !composer) return null;
    const box = strip.getBoundingClientRect(), under = composer.getBoundingClientRect();
    const thumb = strip.querySelector('img.mc-llm-pictures-thumb');
    const words = strip.querySelector('.mc-llm-pictures-words');
    return {shown: strip.getClientRects().length > 0 && getComputedStyle(strip).display !== 'none',
            above: Math.round(under.top - box.bottom),
            thumb: !!thumb && thumb.complete && thumb.naturalWidth > 0,
            words: words ? words.textContent.trim() : null,
            cross: !!strip.querySelector('.mc-llm-pictures-unsee svg'),
            choice: (strip.querySelector('.mc-llm-pictures') || {dataset: {}}).dataset.choice || null};
}"""

# The two sliders under the header.
SLIDERS = """() => {""" + COLOUR + """
    const panel = document.getElementById('mc-llm-chat-text-sizes');
    const aa = document.getElementById('mc-llm-chat-text-size');
    if (!panel) return {open: false, expanded: aa && aa.getAttribute('aria-expanded'),
                        focused: document.activeElement === aa};
    const header = document.querySelector('#mc-llm-chat-stage .mc-llm-chat-header');
    const stage = document.getElementById('mc-llm-chat-stage');
    const p = panel.getBoundingClientRect(), h = header.getBoundingClientRect(),
          s = stage.getBoundingClientRect();
    const middle = document.elementFromPoint(p.left + p.width / 2, p.top + p.height / 2);
    const ranges = [...panel.querySelectorAll('input[type=range]')];
    return {open: true, expanded: aa.getAttribute('aria-expanded'),
            under: Math.round(p.top - h.bottom), inside: p.left >= s.left - 1 && p.right <= s.right + 1
                && p.right <= innerWidth && p.bottom <= innerHeight,
            on_top: panel.contains(middle), opaque: ground(panel)[3] >= 0.999
                && (colour(getComputedStyle(panel).backgroundColor) || [0, 0, 0, 0])[3] >= 0.999,
            kinds: [...panel.querySelectorAll('.mc-text-size-row')].map((r) => r.dataset.kind),
            values: ranges.map((r) => Number(r.value)),
            said: [...panel.querySelectorAll('.mc-text-size-value')].map((n) => n.textContent),
            focused: ranges.indexOf(document.activeElement),
            reset: (() => { const r = panel.querySelector('.mc-text-size-reset');
                            const b = r.getBoundingClientRect();
                            return [parseFloat(getComputedStyle(r).paddingLeft),
                                    Math.round(b.width), Math.round(b.height)]; })()};
}"""

# The send box and what is around it.
BOX = """() => {
    const box = document.querySelector('#mc-llm-chat-message textarea');
    const composer = document.getElementById('mc-llm-chat-composer');
    const transcript = document.getElementById('mc-llm-chat-transcript');
    const workspace = document.getElementById('mc-llm-chat');
    const available = parseFloat(getComputedStyle(workspace).getPropertyValue('--mc-llm-available'));
    const style = getComputedStyle(box);
    return {height: Math.round(box.getBoundingClientRect().height), client: box.clientHeight,
            scroll: box.scrollHeight, inline: box.style.height, font: parseFloat(style.fontSize),
            line: parseFloat(style.lineHeight), max: style.maxHeight, available,
            composer_bottom: Math.round(composer.getBoundingClientRect().bottom),
            transcript: Math.round(transcript.getBoundingClientRect().height),
            window: innerHeight};
}"""

# The message editor's pop-up.
EDITOR = """() => {
    const dialog = document.querySelector('dialog.mc-message-editor');
    if (!dialog || !dialog.open) return {open: false};
    const figure = dialog.querySelector('.mc-message-editor-figure');
    const picture = dialog.querySelector('.mc-message-editor-picture');
    const text = dialog.querySelector('.mc-message-editor-text');
    const f = figure.getBoundingClientRect(), t = text.getBoundingClientRect();
    return {open: true, figure: !figure.hidden && figure.getClientRects().length > 0,
            loaded: picture.complete && picture.naturalWidth > 0,
            src: picture.getAttribute('src') || '',
            picture: [Math.round(picture.getBoundingClientRect().width),
                      Math.round(picture.getBoundingClientRect().height)],
            above: f.bottom <= t.top + 1, missing: figure.classList.contains('mc-message-editor-figure-missing'),
            font: parseFloat(getComputedStyle(text).fontSize), words: text.value,
            fits: dialog.getBoundingClientRect().bottom <= innerHeight + 1};
}"""

# The composer: the box and the tools row under it, where each control is, and
# whether the row fits its width.
LAYOUT = """() => {
    const at = (id) => {
        const node = document.getElementById(id);
        if (!node || !node.getClientRects().length) return null;
        const b = node.getBoundingClientRect();
        return [Math.round(b.left), Math.round(b.top), Math.round(b.right), Math.round(b.bottom)];
    };
    const tools = document.getElementById('mc-llm-chat-composer-tools');
    const box = document.querySelector('#mc-llm-chat-message textarea');
    const b = box.getBoundingClientRect();
    const style = getComputedStyle(box);
    return {window: innerWidth, composer: at('mc-llm-chat-composer'), tools: at('mc-llm-chat-composer-tools'),
            box: [Math.round(b.left), Math.round(b.top), Math.round(b.right), Math.round(b.bottom)],
            height: Math.round(b.height), overflow: tools.scrollWidth - tools.clientWidth,
            attach: at('mc-llm-chat-attach'), image: at('mc-llm-chat-image'),
            track: at('mc-llm-chat-voice-track'), send: at('mc-llm-chat-send'),
            word: document.getElementById('mc-llm-chat-send').textContent.trim(),
            line: parseFloat(style.lineHeight),
            padding: parseFloat(style.paddingTop) + parseFloat(style.paddingBottom),
            resize: style.resize};
}"""

# The edit row behind the message editor's dialog: laid out as the composer
# is, what the row is said over its box.
EDIT_LAYOUT = """() => {
    const at = (node) => {
        if (typeof node === 'string') node = document.getElementById(node);
        if (!node || !node.getClientRects().length) return null;
        const b = node.getBoundingClientRect();
        return [Math.round(b.left), Math.round(b.top), Math.round(b.right), Math.round(b.bottom)];
    };
    const tools = document.getElementById('mc-llm-chat-edit-tools');
    const box = document.querySelector('#mc-llm-chat-editor textarea');
    const label = document.querySelector('#mc-llm-chat-edit > .mc-llm-editing');
    if (!tools || !box) return null;
    const style = getComputedStyle(box);
    const words = label && (label.querySelector('div.mc-llm-editing') || label);
    return {window: innerWidth, row: at('mc-llm-chat-edit'), tools: at(tools), box: at(box),
            label: at(label), said: label ? label.textContent.trim() : null,
            label_font: words ? parseFloat(getComputedStyle(words).fontSize) : null,
            overflow: tools.scrollWidth - tools.clientWidth,
            attach: at('mc-llm-chat-edit-attach'), image: at('mc-llm-chat-edit-image'),
            cancel: at('mc-llm-chat-edit-cancel'), save: at('mc-llm-chat-edit-save'),
            radius: parseFloat(style.borderTopLeftRadius), font: parseFloat(style.fontSize)};
}"""

# The conversation's header: how much of the bar the character's name has.
HEADER = """() => {
    const header = document.querySelector('#mc-llm-chat-stage .mc-llm-chat-header');
    const title = document.getElementById('mc-llm-chat-title');
    const who = title && title.querySelector('.mc-llm-heading-who');
    if (!header || !title) return null;
    return {title: Math.round(title.getBoundingClientRect().width),
            who: who ? who.textContent.trim() : null,
            cut: who ? who.scrollWidth > who.clientWidth + 1 : null,
            overflow: header.scrollWidth - header.clientWidth};
}"""

ROW_OPEN = ('[...document.querySelectorAll("#mc-llm-chat-transcript .mc-llm-message-actions")]'
            '.some((r) => getComputedStyle(r).display !== "none")')

FRAMES = ("(n) => new Promise((done) => { const step = (k) => k ? requestAnimationFrame(() => "
          "step(k - 1)) : done(); step(n); })")


def main() -> int:  # noqa: C901 -- one walk through the tab, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-text-size-live-"))
    host(data)
    import mc_assistant_settings

    mc_assistant_settings.text_size = lambda: SETTINGS_SIZE
    thread(data)
    forge_stylesheet(data)
    demo = build()
    port = free_port()
    # The data folder served as the WebUI's is: Forge launches with its data
    # directory on Gradio's allow-list (mc_llm_attachments.allow).
    app, _url, _share = demo.launch(server_name="127.0.0.1", server_port=port,
                                    prevent_thread_lock=True, quiet=True, show_api=False,
                                    share=False, allowed_paths=[str(data)])
    bundle = forge_bundle.install(app)
    url = f"http://127.0.0.1:{port}/"
    shots = os.environ.get("MC_LIVE_SHOTS", "").strip()
    found: dict = {}
    errors: list = []

    def shoot(page, name: str) -> None:
        if shots:
            Path(shots).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(shots) / f"{bundle}-{name}.png"))

    def watch(page) -> None:
        page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
        page.on("console", lambda message: errors.append(f"console.{message.type}: {message.text}")
                if message.type == "error" and "Failed to load resource" not in message.text
                else None)

    def ready(page) -> None:
        page.wait_for_selector('#mc-llm-chat-transcript button[data-testid="bot"]', timeout=30000)
        page.wait_for_function("() => [...document.styleSheets].some((sheet) => (sheet.href || '')"
                               ".includes('style.css') && sheet.cssRules.length > 100)", timeout=15000)
        page.wait_for_function(
            "() => [...document.querySelectorAll('#mc-llm-chat-transcript .avatar-container img')]"
            ".every((img) => img.complete)", timeout=15000)
        page.evaluate(FRAMES, 4)

    def slide(page, index: int, target: int) -> None:
        """Move the ``index``-th slider to ``target`` with the arrow keys."""
        range_ = page.locator("#mc-llm-chat-text-sizes input[type=range]").nth(index)
        range_.focus()
        now = int(range_.input_value())
        for _ in range(abs(target - now)):
            page.keyboard.press("ArrowRight" if target > now else "ArrowLeft")

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            context = browser.new_context(viewport={"width": 1000, "height": 860})
            page = context.new_page()
            watch(page)
            page.goto(url)
            ready(page)
            if bundle == "forge":
                found["forge_bundle_served"] = forge_bundle.served(page)

            # The faces, drawn and served.
            found["faces"] = page.evaluate(FACES)
            found["origin"] = page.evaluate("location.origin")

            # The page's own sizes, the Settings page's off; then on.
            page.evaluate("document.querySelector('#mc-llm-chat-presentation style').disabled = true")
            page.evaluate(FRAMES, 2)
            found["own_sizes"] = page.evaluate(SIZES)
            page.evaluate("document.querySelector('#mc-llm-chat-presentation style').disabled = false")
            page.evaluate(FRAMES, 2)
            found["settings_sizes"] = page.evaluate(SIZES)

            found["bubbles"] = page.evaluate(BUBBLES)
            page.wait_for_function("() => { const s = document.getElementById('mc-llm-chat-pictures');"
                                   " return s && s.getClientRects().length > 0; }", timeout=15000)
            page.wait_for_function("() => { const t = document.querySelector("
                                   "'#mc-llm-chat-pictures img.mc-llm-pictures-thumb');"
                                   " return t && t.complete; }", timeout=10000)
            found["strip"] = page.evaluate(STRIP)
            found["layout_desktop"] = page.evaluate(LAYOUT)
            shoot(page, "1-at-rest")

            # Aa: the two sliders under the header.
            page.click("#mc-llm-chat-text-size")
            page.wait_for_selector("#mc-llm-chat-text-sizes", timeout=5000)
            found["sliders_open"] = page.evaluate(SLIDERS)
            slide(page, 0, MESSAGES)
            slide(page, 1, TYPING)
            page.evaluate(FRAMES, 2)
            found["sliders_moved"] = page.evaluate(SLIDERS)
            found["chosen_sizes"] = page.evaluate(SIZES)
            shoot(page, "2-sliders")
            page.keyboard.press("Escape")
            page.evaluate(FRAMES, 2)
            found["sliders_escaped"] = page.evaluate(SLIDERS)
            page.click("#mc-llm-chat-text-size")
            page.wait_for_selector("#mc-llm-chat-text-sizes", timeout=5000)
            page.mouse.click(40, 400)
            page.evaluate(FRAMES, 2)
            found["sliders_outside"] = page.evaluate(SLIDERS)
            shoot(page, "3-sizes-chosen")

            # Words in the box, then a new typing size: the box fits them again
            # without a key.
            page.click("#mc-llm-chat-message textarea")
            page.keyboard.type("Hello there")
            page.evaluate(FRAMES, 3)
            found["box_short"] = page.evaluate(BOX)
            page.click("#mc-llm-chat-text-size")
            page.wait_for_selector("#mc-llm-chat-text-sizes", timeout=5000)
            slide(page, 1, TYPING_AGAIN)
            page.keyboard.press("Escape")
            page.wait_for_timeout(150)
            page.evaluate(FRAMES, 3)
            found["box_refit"] = page.evaluate(BOX)

            # A long message: the box grows as the words wrap, to its share of
            # the workspace, and scrolls inside past it.
            page.click("#mc-llm-chat-message textarea")
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            heights = []
            for word in LONG.split(" ")[:70]:
                page.keyboard.type(word + " ")
                page.evaluate(FRAMES, 1)
                heights.append(page.evaluate(BOX)["height"])
            found["box_heights"] = heights
            page.keyboard.type(" ".join(LONG.split(" ")[70:]))
            page.evaluate(FRAMES, 3)
            found["box_long"] = page.evaluate(BOX)
            found["box_desktop"] = page.evaluate(LAYOUT)
            shoot(page, "4-long-message")
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            page.evaluate(FRAMES, 3)
            found["box_emptied"] = page.evaluate(BOX)
            page.evaluate("() => document.activeElement && document.activeElement.blur()")

            # Edit the message that carries the picture: the pop-up shows it.
            page.click('#mc-llm-chat-transcript button[data-testid="user"] >> nth=1 '
                       '>> text=What is in this picture?')
            page.wait_for_function(ROW_OPEN, timeout=5000)
            page.click('#mc-llm-chat-transcript .mc-llm-message-actions:not([hidden]) '
                       'button[data-action="edit"]')
            page.wait_for_selector("dialog.mc-message-editor[open]", timeout=10000)
            page.wait_for_function(
                "() => { const p = document.querySelector('dialog.mc-message-editor .mc-message-editor-picture');"
                " return p && p.complete && p.naturalWidth > 0; }", timeout=10000)
            page.evaluate(FRAMES, 2)
            found["editor"] = page.evaluate(EDITOR)
            found["edit_row"] = page.evaluate(EDIT_LAYOUT)
            shoot(page, "5-edit-pop-up")
            page.click("dialog.mc-message-editor .mc-message-editor-cancel")
            page.wait_for_function("() => !document.querySelector('dialog.mc-message-editor[open]')",
                                   timeout=5000)
            page.wait_for_function("() => { const r = document.getElementById('mc-llm-chat-edit');"
                                   " return !r || !r.offsetParent; }", timeout=10000)
            found["editor_closed"] = True

            # A picture put in the composer: the strip has nothing true to say
            # under "the last one" until it is sent, and goes.
            with page.expect_file_chooser(timeout=10000) as chooser:
                page.click("#mc-llm-chat-attach")
            chooser.value.set_files(str(data / "upload.png"))
            page.wait_for_function("() => { const i = document.querySelector('#mc-llm-chat-image img');"
                                   " return i && i.complete && i.naturalWidth > 0; }", timeout=15000)
            page.evaluate(FRAMES, 2)
            found["strip_with_waiting"] = page.evaluate(STRIP)
            found["layout_with_picture"] = page.evaluate(LAYOUT)
            shoot(page, "6-picture-attached")

            # A reload: the sizes are this browser's, kept.
            page.reload()
            ready(page)
            found["after_reload"] = page.evaluate(SIZES)

            # The dark theme: the words still read on both fills.
            page.goto(url + "?__theme=dark")
            ready(page)
            found["dark_bubbles"] = page.evaluate(BUBBLES)
            found["dark_faces"] = page.evaluate(FACES)
            shoot(page, "7-dark")
            context.close()

            # A phone, at two widths: the composer fits, the empty box is one
            # line, and it grows as the words wrap there too.
            found["phones"] = {}
            for width in (412, 360):
                phone = browser.new_context(viewport={"width": width, "height": 860},
                                            has_touch=True, is_mobile=True)
                phone.add_init_script(
                    "localStorage.setItem('mc-text-size:llm-studio:messages', '19');"
                    "localStorage.setItem('mc-text-size:llm-studio:typing', '20');")
                small = phone.new_page()
                watch(small)
                small.goto(url + "?__theme=dark")
                ready(small)
                seen = {"empty": small.evaluate(LAYOUT), "header": small.evaluate(HEADER)}
                shoot(small, f"8-phone-{width}")
                small.tap("#mc-llm-chat-message textarea")
                small.keyboard.type(LONG[:260])
                small.evaluate(FRAMES, 3)
                seen["typed"] = small.evaluate(LAYOUT)
                seen["box"] = small.evaluate(BOX)
                shoot(small, f"9-phone-typing-{width}")
                small.evaluate("() => document.activeElement && document.activeElement.blur()")
                small.tap('#mc-llm-chat-transcript button[data-testid="user"] >> nth=1 '
                          '>> text=What is in this picture?')
                small.wait_for_function(ROW_OPEN, timeout=5000)
                small.tap('#mc-llm-chat-transcript .mc-llm-message-actions:not([hidden]) '
                          'button[data-action="edit"]')
                small.wait_for_selector("dialog.mc-message-editor[open]", timeout=10000)
                small.wait_for_function("() => { const i = document.querySelector("
                                        "'#mc-llm-chat-edit-image img');"
                                        " return i && i.complete && i.naturalWidth > 0; }",
                                        timeout=10000)
                small.evaluate(FRAMES, 2)
                seen["edit_row"] = small.evaluate(EDIT_LAYOUT)
                shoot(small, f"10-phone-edit-{width}")
                small.tap("dialog.mc-message-editor .mc-message-editor-cancel")
                small.wait_for_function("() => { const r = document.getElementById('mc-llm-chat-edit');"
                                        " return !r || !r.offsetParent; }", timeout=10000)
                with small.expect_file_chooser(timeout=10000) as chooser:
                    small.tap("#mc-llm-chat-attach")
                chooser.value.set_files(str(data / "upload.png"))
                small.wait_for_function("() => { const i = document.querySelector("
                                        "'#mc-llm-chat-image img');"
                                        " return i && i.complete && i.naturalWidth > 0; }",
                                        timeout=15000)
                small.evaluate(FRAMES, 2)
                seen["picture"] = small.evaluate(LAYOUT)
                shoot(small, f"11-phone-picture-{width}")
                found["phones"][width] = seen
                phone.close()
            browser.close()
    except Exception:
        errors.append("driver: " + traceback.format_exc(limit=6))
    finally:
        demo.close()

    def near(value, wanted) -> bool:
        return value is not None and abs(value - wanted) < 0.6

    faces = found.get("faces") or []
    dark_faces = found.get("dark_faces") or []
    bubbles = found.get("bubbles") or {}
    dark = found.get("dark_bubbles") or {}
    own = found.get("own_sizes") or {}
    settings = found.get("settings_sizes") or {}
    chosen = found.get("chosen_sizes") or {}
    opened = found.get("sliders_open") or {}
    moved = found.get("sliders_moved") or {}
    short, refit = found.get("box_short") or {}, found.get("box_refit") or {}
    long_ = found.get("box_long") or {}
    heights = found.get("box_heights") or []
    editor = found.get("editor") or {}
    strip = found.get("strip") or {}

    def faces_whole(listed) -> bool:
        return len(listed) >= 4 and all(
            face.get("loaded") and face["src"].startswith(found.get("origin", "") + "/file=")
            and face["ink"] > 50 and face["worst"] < 0.9 and face["tall"] > 0.3
            and min(face["shown"]) >= 20 and face["padding"] == "0px"
            and face["shown"][0] >= face["ring"][0] - 2 for face in listed)

    def one_line(seen) -> bool:
        return bool(seen) and seen["height"] <= seen["line"] + 0.5 * seen["font"] * 2 + 4 \
            if "font" in seen else bool(seen) and seen["box"][1] <= seen["line"] + seen["padding"] + 4

    def steps(listed, line) -> list:
        return [after - before for before, after in zip(listed, listed[1:]) if after != before]

    def laid_out(seen, empty: bool = True) -> bool:
        """The box the composer's whole width -- the tools row's -- the tools
        under it and nothing beside it, the composer no taller than the two,
        the paperclip at the row's left end and Send at its right, the
        microphone before Send, and the row inside its width."""
        if not seen or not seen.get("tools") or not seen.get("attach") or not seen.get("send"):
            return False
        box, tools, composer = seen["box"], seen["tools"], seen["composer"]
        attach, track, send = seen["attach"], seen["track"], seen["send"]
        held = (abs(box[0] - tools[0]) <= 2 and abs(box[2] - tools[2]) <= 2
                and box[2] - box[0] >= 0.95 * (composer[2] - composer[0])
                and composer[3] - tools[3] <= 12
                and tools[1] >= box[3] and abs(attach[0] - tools[0]) <= 2
                and abs(send[2] - tools[2]) <= 2 and attach[2] < track[0] and track[2] <= send[0]
                and seen["overflow"] <= 1 and send[2] <= seen["window"] and seen["word"] == "Send")
        if empty:
            held = held and seen["height"] <= seen["line"] + seen["padding"] + 4
        return held

    def edit_laid_out(seen, typing) -> bool:
        """The edit row as the composer: what it is said over its box, the box
        the row's whole width on a line of its own, at the typing size and
        rounded as the send box is, under it the paperclip and the message's
        picture at the left, Cancel and then Save at the right, inside its
        width."""
        if not seen or not seen.get("tools") or not seen.get("save") or not seen.get("label"):
            return False
        box, tools, row, label = seen["box"], seen["tools"], seen["row"], seen["label"]
        attach, image, cancel, save = seen["attach"], seen["image"], seen["cancel"], seen["save"]
        return (seen["said"] == "\u270e Editing" and label[3] <= box[1] + 1
                and (seen.get("label_font") or 0) >= 12
                and abs(box[0] - tools[0]) <= 2 and abs(box[2] - tools[2]) <= 2
                and box[2] - box[0] >= 0.95 * (row[2] - row[0]) and tools[1] >= box[3]
                and abs(attach[0] - tools[0]) <= 2 and image is not None
                and image[0] >= attach[2] and image[2] <= cancel[0]
                and cancel[2] <= save[0] and abs(save[2] - tools[2]) <= 2
                and seen["overflow"] <= 1 and save[2] <= seen["window"]
                and seen["radius"] > 4 and near(seen["font"], typing))

    def bubbles_hold(seen) -> bool:
        yours, reply = seen.get("yours") or {}, seen.get("reply") or {}
        if not yours or not reply:
            return False
        return (yours["radius"][2] < yours["radius"][1] and reply["radius"][3] < reply["radius"][0]
                and yours["fill"][:3] != reply["fill"][:3]
                and yours["contrast"] >= 4.5 and reply["contrast"] >= 4.5
                and seen.get("accent") is not None
                and yours["fill"][:3] != seen["accent"][:3])

    cap = max(4.4 * (long_.get("font") or 0), 0.35 * (long_.get("available") or 0))
    checks = {
        "every face beside the messages loads from the page's own /file= address, "
        "its letter whole inside its disc": faces_whole(faces) and faces_whole(dark_faces),
        "with nothing chosen, the send box is never under 16 pixels":
            (own.get("typing") or 0) >= 16 and own.get("marks") == [None, None],
        "the Settings page's Conversation text size reaches the messages and the send box":
            near(settings.get("reply"), SETTINGS_SIZE) and near(settings.get("yours"), SETTINGS_SIZE)
            and near(settings.get("typing"), SETTINGS_SIZE),
        "Aa opens two sliders just under the header, inside the tab, over the transcript, "
        "the first one focused, starting at the sizes shown":
            opened.get("open") is True and opened.get("expanded") == "true"
            and 0 <= opened.get("under", -9) <= 12 and opened.get("inside") is True
            and opened.get("on_top") is True and opened.get("opaque") is True
            and opened.get("kinds") == ["messages", "typing"] and opened.get("focused") == 0
            and opened.get("values") == [SETTINGS_SIZE, SETTINGS_SIZE]
            and (opened.get("reset") or [0])[0] >= 8,
        "the sliders move the words of every message and the send box's, over the Settings page's":
            moved.get("values") == [MESSAGES, TYPING] and moved.get("said") == [f"{MESSAGES} px",
                                                                               f"{TYPING} px"]
            and near(chosen.get("reply"), MESSAGES) and near(chosen.get("yours"), MESSAGES)
            and near(chosen.get("typing"), TYPING)
            and chosen.get("marks") == [str(MESSAGES), str(TYPING)],
        "Escape closes the sliders and gives Aa the focus; a press outside closes them":
            found.get("sliders_escaped", {}).get("open") is False
            and found["sliders_escaped"].get("focused") is True
            and found["sliders_escaped"].get("expanded") == "false"
            and found.get("sliders_outside", {}).get("open") is False,
        "a new typing size fits the words already in the box again, without a key":
            near(short.get("font"), TYPING) and near(refit.get("font"), TYPING_AGAIN)
            and refit.get("height", 0) > short.get("height", 0)
            and refit.get("scroll", 99) <= refit.get("client", 0) + 1,
        "the send box grows a line at a time as the words wrap, from one line":
            len(heights) >= 4 and heights == sorted(heights) and len(set(heights)) >= 5
            and one_line({"height": heights[0], "line": long_.get("line", 0),
                          "font": long_.get("font", 0)})
            and all(abs(step - long_.get("line", 0)) <= 2
                    for step in steps(heights, long_.get("line", 0))[:-1]),
        "past Gradio's old ceiling of six lines, it stops at its share of the workspace "
        "and scrolls inside":
            long_.get("height", 0) > 147 and long_.get("height", 0) <= cap + 1
            and long_.get("scroll", 0) > long_.get("client", 0) + 20,
        "the composer stays on screen and the conversation keeps room above it":
            long_.get("composer_bottom", 9999) <= long_.get("window", 0)
            and long_.get("transcript", 0) >= 200,
        "emptied, the box is one line again, its placeholder too":
            one_line(found.get("box_emptied") or {}),
        "the box has the composer's whole width and a line of its own, one line tall empty; "
        "under it the paperclip at the left, the microphone and Send at the right":
            laid_out(found.get("layout_desktop")) and laid_out(found.get("box_desktop"), empty=False),
        "the box has no grip of its own": (found.get("box_desktop") or {}).get("resize") == "none",
        "a picture picked sits in the row beside the paperclip, the box still alone on its line":
            laid_out(found.get("layout_with_picture"))
            and (found.get("layout_with_picture") or {}).get("image") is not None
            and found["layout_with_picture"]["image"][0] >= found["layout_with_picture"]["attach"][2]
            and found["layout_with_picture"]["image"][2] <= found["layout_with_picture"]["track"][0]
            and found["layout_with_picture"]["image"][1] >= found["layout_with_picture"]["box"][3],
        "on a phone too, at 412 and 360 pixels: the row fits, Send whole at its end, "
        "the box the full width, one line empty and growing as it is typed into":
            set(found.get("phones") or {}) == {412, 360}
            and all(laid_out(seen.get("empty")) and laid_out(seen.get("typed"), empty=False)
                    and seen["typed"]["height"] > seen["empty"]["height"] + 40
                    and (seen.get("box") or {}).get("composer_bottom", 9999)
                    <= (seen.get("box") or {}).get("window", 0)
                    for seen in found["phones"].values()),
        "on a phone the header keeps the character's name whole beside Aa and the chips":
            set(found.get("phones") or {}) == {412, 360}
            and all((seen.get("header") or {}).get("cut") is False
                    and (seen.get("header") or {}).get("overflow", 99) <= 1
                    for seen in found["phones"].values()),
        "on a phone, a picture picked still leaves the row inside its width, Send whole":
            set(found.get("phones") or {}) == {412, 360}
            and all(laid_out(seen.get("picture"), empty=False)
                    and (seen.get("picture") or {}).get("image") is not None
                    for seen in found["phones"].values()),
        "the edit row is laid out as the composer, Save where Send is, on a desktop and a phone":
            edit_laid_out(found.get("edit_row"), TYPING_AGAIN)
            and set(found.get("phones") or {}) == {412, 360}
            and all(edit_laid_out(seen.get("edit_row"), 20) for seen in found["phones"].values()),
        "the bubbles are rounded with the tail at the speaker's side, told apart by their fills, "
        "neither the accent, and the words read on both, light and dark":
            bubbles_hold(bubbles) and bubbles_hold(dark),
        "the pictures the next message carries are shown over the composer, with a cross":
            strip.get("shown") is True and 0 <= strip.get("above", -9) <= 24
            and strip.get("thumb") is True and strip.get("cross") is True
            and strip.get("words") == "Goes with your next message too"
            and strip.get("choice") == "last",
        "a picture waiting in the composer takes the strip's place under the last one":
            (found.get("strip_with_waiting") or {}).get("shown") is False,
        "Edit shows the message's picture in the pop-up, above its words, at the typing size":
            editor.get("open") is True and editor.get("figure") is True
            and editor.get("loaded") is True and editor.get("missing") is False
            and editor.get("above") is True and min(editor.get("picture") or [0]) >= 40
            and near(editor.get("font"), TYPING_AGAIN)
            and editor.get("words") == "What is in this picture?" and editor.get("fits") is True,
        "Cancel puts the pop-up and the edit row away": found.get("editor_closed") is True,
        "the sizes are this browser's, kept across a reload":
            near((found.get("after_reload") or {}).get("reply"), MESSAGES)
            and near((found.get("after_reload") or {}).get("typing"), TYPING_AGAIN),
        "no page errors": not errors,
    }
    if bundle == "forge":
        checks["Forge's patched Gradio bundle is the page's"] = bool(found.get("forge_bundle_served"))
    found["checks"] = checks
    found["errors"] = errors
    print(json.dumps(found, indent=1, default=str))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
