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
* Edit opens no pop-up: the edit row in the send box's place is the editor
  since 2026-12-07 ("lets remove that edit pop up ... edits take place in the
  normal prompt input field, and when done editing, whatever was in there
  before gets returned"), and the message editor's script is on the page as
  Forge puts it there, so a pop-up that still opened would be seen; the
  message's words are in the row's box at the typing size with the keyboard at
  their end, its picture is the one Gradio draws in the row's chip, which
  arrives with the row, and Cancel gives the send box back with the words typed
  into it before -- the composer only put out of sight while the row shows;
* the thread's earlier pictures are said in a few quiet words in the tools row
  -- no thumbnails, and the words whole or the count alone, by the room a
  container query finds -- and hidden by a ``:has()`` rule while a picture
  waits in the composer under "the last one"; a press on them opens the
  Conversation pop-up at its pictures and keeps them in view while the pop-up
  is drawn -- an answer to the press drew the screen shorter after an
  earlier build had stopped watching, and the clamped scroll left the card under the
  pop-up's foot (2026-12-07: "Images that are previous in the conversation dont
  need that wide strip line. Maybe a very subtle hint somewhere");
* a picture picked shows in the row at once, as tall as its buttons, with no
  press of the paperclip to reveal it, and an empty chip is drawn out of sight
  -- against the visibility Gradio writes -- so its file input opens inside the
  paperclip's press (2026-12-07: "i want the currently attached image to always
  show ... the buttons and the image to have the same height");
* a Send pressed while its picture still uploads waits for it, because Gradio's
  chip holds nothing until the upload lands: the message goes with the picture
  and the next carries none -- which also holds the server's clear to every
  message: one kept at module level emptied the chip for the first message
  after a start only, Gradio having taken ``value`` out of it (2026-12-07:
  "after an image is attached and sent, it should not stay attached");
* the send box has a line of its own, the composer's whole width, and the
  paperclip, the picture, the microphone and Send a row under it (the user's
  word: "the message in out field should not share horizontal space") -- a
  Gradio column whose share Gradio writes inline, buttons whose widths Gradio
  writes inline, and on a phone 360 pixels wide a row that has to give way
  somewhere: the words about the earlier pictures do, never Send or the
  picture. The edit row, in the send box's place, is laid out the same way,
  with Save where Send is.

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
the tab at rest, with the sizes chosen, the sliders open, a long message, a
message being edited, a picture picked, sent, a Send held while its picture
uploads, the dark theme and two phones -- empty, typed into, editing and with a
picture picked. It prints one JSON object and exits 0 only when every check held.

The model is a stand-in that sees pictures, answers "I see it." and counts the
pictures each request carried; nothing else of the extension is.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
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

DRAFT = "A new message, half written when Edit is pressed"
"""Words in the send box when a message is edited, there again after."""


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


ANSWER = "I see it."


def model() -> list:
    """A model that sees pictures and answers every message with ``ANSWER``,
    a word at a time: for each request that reached it, how many pictures it
    carried. Everything between the page and this is the extension's own."""
    import mc_llm_conversation_ops
    import mc_llm_runtime
    import mc_llm_sessions as sessions

    configured = mc_llm_runtime.config

    class Seeing:
        def __init__(self, inner):
            self._inner = inner
            self.sees = True

        def __getattr__(self, name):
            return getattr(self._inner, name)

    mc_llm_runtime.config = lambda *args, **kwargs: Seeing(configured(*args, **kwargs))
    mc_llm_conversation_ops._sees = lambda: True
    asked: list = []

    def answer(request, cancel):
        asked.append(sum(1 for message in request.messages
                         if isinstance(message.get("content"), list)
                         for part in message["content"]
                         if isinstance(part, dict) and part.get("type") == "image_url"))

        def reply():
            for piece in ANSWER.split(" "):
                time.sleep(0.15)
                yield sessions.Event(sessions.CHUNK, piece + " ")
            yield sessions.Event(sessions.DONE, ANSWER)
        return reply()

    sessions.conversation = answer
    return asked


def saved(identifier: str) -> list:
    """Your messages in the thread as it was kept: the words, and whether each
    carries a picture."""
    import mc_llm_paths
    from prompt_master.chat.history import USER, ChatStore

    kept = ChatStore.from_paths(mc_llm_paths.app_paths()).load("Ada", identifier)
    return [[message.text, bool(message.image_path or message.image)]
            for message in kept.messages if message.role == USER]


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

# A box as [left, top, right, bottom], or null for one not drawn.
AT = """
const at = (node) => {
    if (typeof node === 'string') node = document.getElementById(node);
    if (!node || !node.getClientRects().length) return null;
    const b = node.getBoundingClientRect();
    return [Math.round(b.left), Math.round(b.top), Math.round(b.right), Math.round(b.bottom)];
};
const drawn = (node) => !!node && node.getClientRects().length > 0
    && getComputedStyle(node).display !== 'none' && getComputedStyle(node).visibility !== 'hidden';
"""

# The line about the thread's earlier pictures, in the tools row: what it says
# -- the words, or the count alone -- where it is, how quiet, whether its words
# are whole, and that it draws no picture.
HINT = """() => {""" + AT + """
    const line = document.getElementById('mc-llm-chat-pictures');
    const hint = line && line.querySelector('.mc-llm-pictures-hint');
    if (!drawn(hint)) return {shown: false};
    const words = hint.querySelector('.mc-llm-pictures-words');
    const count = hint.querySelector('.mc-llm-pictures-count');
    const box = document.querySelector('#mc-llm-chat-message textarea');
    return {shown: true, hint: at(hint), tools: at('mc-llm-chat-composer-tools'),
            attach: at('mc-llm-chat-attach'), track: at('mc-llm-chat-voice-track'),
            words: drawn(words) ? words.textContent.trim() : null,
            count: drawn(count) ? count.textContent.trim() : null,
            whole: drawn(words) ? words.scrollWidth <= words.clientWidth + 1 : null,
            pictures: line.querySelectorAll('img').length,
            font: parseFloat(getComputedStyle(hint).fontSize),
            typing: parseFloat(getComputedStyle(box).fontSize),
            opacity: parseFloat(getComputedStyle(hint).opacity),
            choice: hint.dataset.choice || null};
}"""

# The picture's chip: where it is against the row's buttons, the picture in it,
# its ✕, whether it takes a press, and whether Send waits for it.
CHIP = """() => {""" + AT + """
    const chip = document.getElementById('mc-llm-chat-image');
    const img = chip && chip.querySelector('img');
    const clear = chip && chip.querySelector('button[aria-label="Remove Image"]');
    const style = chip && getComputedStyle(chip);
    const send = document.getElementById('mc-llm-chat-send');
    const button = send && (send.tagName === 'BUTTON' ? send : send.querySelector('button'));
    return {chip: at(chip), img: img && img.getClientRects().length ? at(img) : null,
            loaded: !!img && img.complete && img.naturalWidth > 0, clear: at(clear),
            attach: at('mc-llm-chat-attach'), send: at('mc-llm-chat-send'),
            tools: at('mc-llm-chat-composer-tools'),
            opacity: style ? parseFloat(style.opacity) : null,
            pressable: style ? style.pointerEvents !== 'none' : null,
            input: !!(chip && chip.querySelector('input[type=file]')),
            uploading: !!(chip && chip.querySelector('.uploading')),
            waiting: button ? button.getAttribute('data-mc-waiting') : null};
}"""

# The Conversation pop-up: open or not, its screen, and whether the pictures'
# card is inside what the pop-up shows.
PICTURES_CARD = """() => {
    const sheet = document.getElementById('mc-llm-chat-conversation');
    const open = !!sheet && getComputedStyle(sheet).display !== 'none';
    const card = document.getElementById('mc-llm-chat-pictures-choice');
    if (!open || !card || !card.getClientRects().length) return {open, card: false};
    const s = sheet.getBoundingClientRect(), c = card.getBoundingClientRect();
    const checked = card.querySelector('input[type=radio]:checked');
    return {open, screen: sheet.getAttribute('data-mc-screen'), card: true,
            in_view: c.top >= s.top - 1 && c.bottom <= s.bottom + 1 && c.bottom <= innerHeight,
            checked: checked ? checked.value : null,
            numbers: {sheet: [Math.round(s.top), Math.round(s.bottom)], card: [Math.round(c.top), Math.round(c.bottom)],
                      client: sheet.clientHeight, scroll: Math.round(sheet.scrollTop), content: sheet.scrollHeight,
                      window: innerHeight}};
}"""

# How many replies the transcript shows, and whether Send is back.
REPLIES = """() => ({replies: document.querySelectorAll('#mc-llm-chat-transcript button[data-testid="bot"]').length,
                    idle: (() => { const s = document.getElementById('mc-llm-chat-send');
                                   return !!s && s.getClientRects().length > 0; })()})"""

# The two sliders under the header.
SLIDERS = """() => {""" + COLOUR + """
    const panel = document.getElementById('mc-llm-text-sizes');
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

# Editing in the send box's place: whether a pop-up opened, which of the edit
# row and the composer shows, the row's box -- its words, the keyboard and the
# caret, its size -- the message's picture in the row's chip, and the send
# box's words, kept while the row shows.
EDITING = """() => {
    const shown = (node) => !!node && node.getClientRects().length > 0;
    const row = document.getElementById('mc-llm-chat-edit');
    const box = document.querySelector('#mc-llm-chat-editor textarea');
    const send = document.querySelector('#mc-llm-chat-message textarea');
    const picture = document.querySelector('#mc-llm-chat-edit-image img');
    const p = shown(picture) ? picture.getBoundingClientRect() : null;
    return {dialog: !!document.querySelector('dialog.mc-message-editor[open]'),
            row: shown(row), composer: shown(document.getElementById('mc-llm-chat-composer')),
            words: box ? box.value : null, focused: !!box && document.activeElement === box,
            caret: box ? [box.selectionStart, box.selectionEnd] : null,
            font: box ? parseFloat(getComputedStyle(box).fontSize) : null,
            loaded: !!picture && picture.complete && picture.naturalWidth > 0,
            picture: p ? [Math.round(p.width), Math.round(p.height)] : null,
            fits: shown(row) && row.getBoundingClientRect().bottom <= innerHeight + 1,
            draft: send ? send.value : null};
}"""

# The row is drawn and the message's picture is in its chip.
EDIT_PICTURE = ("() => { const i = document.querySelector('#mc-llm-chat-edit-image img');"
                " return !!i && i.complete && i.naturalWidth > 0; }")

# The row is put away.
EDIT_GONE = ("() => { const r = document.getElementById('mc-llm-chat-edit');"
             " return !r || !r.offsetParent; }")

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

# The edit row, in the send box's place: laid out as the composer is, what the
# row is said over its box.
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

# A reply after ``before`` of them has arrived whole, and Send is back.
ANSWERED = """(before) => {
    const bots = document.querySelectorAll('#mc-llm-chat-transcript button[data-testid="bot"]');
    const send = document.getElementById('mc-llm-chat-send');
    return bots.length > before && bots[bots.length - 1].textContent.includes('%s')
        && !!send && send.getClientRects().length > 0;
}""" % ANSWER

CARD_SHOWN = "() => { const card = " + PICTURES_CARD + "; const r = card(); return r.open && r.card && r.in_view; }"

FRAMES = ("(n) => new Promise((done) => { const step = (k) => k ? requestAnimationFrame(() => "
          "step(k - 1)) : done(); step(n); })")


def main() -> int:  # noqa: C901 -- one walk through the tab, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-text-size-live-"))
    host(data)
    import mc_assistant_settings

    mc_assistant_settings.text_size = lambda: SETTINGS_SIZE
    identifier = thread(data)
    asked = model()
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

    def send(page, words: str) -> int:
        """Words in the box and Send pressed: how many replies there were."""
        before = page.evaluate(REPLIES)["replies"]
        page.fill("#mc-llm-chat-message textarea", words)
        page.click("#mc-llm-chat-send")
        return before

    def answered(page, before: int) -> None:
        page.wait_for_function(ANSWERED, arg=before, timeout=30000)
        page.evaluate(FRAMES, 3)

    def slide(page, index: int, target: int) -> None:
        """Move the ``index``-th slider to ``target`` with the arrow keys."""
        range_ = page.locator("#mc-llm-text-sizes input[type=range]").nth(index)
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
            page.wait_for_function("() => { const h = document.querySelector("
                                   "'#mc-llm-chat-pictures .mc-llm-pictures-hint');"
                                   " return h && h.getClientRects().length > 0; }", timeout=15000)
            found["hint"] = page.evaluate(HINT)
            found["chip_empty"] = page.evaluate(CHIP)
            found["layout_desktop"] = page.evaluate(LAYOUT)
            shoot(page, "1-at-rest")

            # Aa: the two sliders under the header.
            page.click("#mc-llm-chat-text-size")
            page.wait_for_selector("#mc-llm-text-sizes", timeout=5000)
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
            page.wait_for_selector("#mc-llm-text-sizes", timeout=5000)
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
            page.wait_for_selector("#mc-llm-text-sizes", timeout=5000)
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

            # Edit the message that carries the picture, with a new one half
            # written in the send box: no pop-up -- the row in the send box's
            # place holds the message's words, the keyboard and its picture --
            # and Cancel gives the send box back with the words in it.
            page.fill("#mc-llm-chat-message textarea", DRAFT)
            page.evaluate("() => document.activeElement && document.activeElement.blur()")
            page.click('#mc-llm-chat-transcript button[data-testid="user"] >> nth=1 '
                       '>> text=What is in this picture?')
            page.wait_for_function(ROW_OPEN, timeout=5000)
            page.click('#mc-llm-chat-transcript .mc-llm-message-actions:not([hidden]) '
                       'button[data-action="edit"]')
            page.wait_for_function(EDIT_PICTURE, timeout=10000)
            page.evaluate(FRAMES, 2)
            found["editor"] = page.evaluate(EDITING)
            found["edit_row"] = page.evaluate(EDIT_LAYOUT)
            shoot(page, "5-editing")
            page.click("#mc-llm-chat-edit-cancel")
            page.wait_for_function(EDIT_GONE, timeout=10000)
            page.evaluate(FRAMES, 2)
            found["editor_closed"] = page.evaluate(EDITING)
            page.fill("#mc-llm-chat-message textarea", "")
            page.evaluate("() => document.activeElement && document.activeElement.blur()")

            # A picture picked: in the row at once, as tall as its buttons; the
            # line has nothing true to say under "the last one" until it is
            # sent, and goes.
            with page.expect_file_chooser(timeout=10000) as chooser:
                page.click("#mc-llm-chat-attach")
            chooser.value.set_files(str(data / "upload.png"))
            page.wait_for_function("() => { const i = document.querySelector('#mc-llm-chat-image img');"
                                   " return i && i.complete && i.naturalWidth > 0; }", timeout=15000)
            page.evaluate(FRAMES, 2)
            found["hint_with_waiting"] = page.evaluate(HINT)
            found["chip_picked"] = page.evaluate(CHIP)
            found["layout_with_picture"] = page.evaluate(LAYOUT)
            shoot(page, "6-picture-attached")

            # Sent: the message carries it, and the chip lets go of it.
            answered(page, send(page, "And what about this one?"))
            found["chip_after_send"] = page.evaluate(CHIP)
            found["hint_after_send"] = page.evaluate(HINT)
            shoot(page, "6b-sent")

            # A press on the line: the pop-up at its top, the pictures in view;
            # Every one chosen there, and the line says all of them.
            page.click("#mc-llm-chat-pictures .mc-llm-pictures-hint")
            page.wait_for_function(CARD_SHOWN, timeout=10000)
            page.evaluate(FRAMES, 2)
            found["pictures_opened"] = page.evaluate(PICTURES_CARD)
            shoot(page, "6c-pictures-in-the-pop-up")
            page.click("#mc-llm-chat-pictures-choice label:has-text('Every one')")
            page.wait_for_function("() => { const w = document.querySelector("
                                   "'#mc-llm-chat-pictures .mc-llm-pictures-words');"
                                   " return !!w && w.textContent.includes('All 2'); }", timeout=10000)
            found["pictures_chosen"] = page.evaluate(PICTURES_CARD)
            page.click("#mc-llm-chat-conversation-back")
            page.wait_for_function("() => getComputedStyle(document.getElementById("
                                   "'mc-llm-chat-conversation')).display === 'none'", timeout=10000)
            page.evaluate(FRAMES, 2)
            found["hint_every"] = page.evaluate(HINT)

            # A Send pressed while its picture still uploads: held until the
            # picture is in -- nothing asked of the model meanwhile -- then
            # sent with it; the next message carries none.
            uploads = []
            page.route("**/upload*", lambda route: uploads.append(route))
            with page.expect_file_chooser(timeout=10000) as chooser:
                page.click("#mc-llm-chat-attach")
            chooser.value.set_files(str(data / "upload.png"))
            page.wait_for_function("() => !!document.querySelector('#mc-llm-chat-image .uploading')",
                                   timeout=10000)
            reached = len(asked)
            before = send(page, "Sent while it uploads")
            page.wait_for_timeout(800)
            found["race_held"] = dict(page.evaluate(CHIP), asked=len(asked) - reached,
                                      routes=len(uploads))
            shoot(page, "6d-send-waits-for-the-picture")
            for route in uploads:
                route.continue_()
            page.unroute("**/upload*")
            answered(page, before)
            found["race_sent"] = page.evaluate(CHIP)
            answered(page, send(page, "And now only words."))
            found["race_after"] = page.evaluate(CHIP)
            shoot(page, "6e-words-only")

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
                small.wait_for_function("() => { const h = document.querySelector("
                                        "'#mc-llm-chat-pictures .mc-llm-pictures-hint');"
                                        " return h && h.getClientRects().length > 0; }",
                                        timeout=15000)
                seen = {"empty": small.evaluate(LAYOUT), "header": small.evaluate(HEADER),
                        "hint": small.evaluate(HINT)}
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
                small.wait_for_function(EDIT_PICTURE, timeout=10000)
                small.evaluate(FRAMES, 2)
                seen["edit_row"] = small.evaluate(EDIT_LAYOUT)
                seen["editing"] = small.evaluate(EDITING)
                shoot(small, f"10-phone-edit-{width}")
                small.tap("#mc-llm-chat-edit-cancel")
                small.wait_for_function(EDIT_GONE, timeout=10000)
                small.evaluate(FRAMES, 2)
                seen["cancelled"] = small.evaluate(EDITING)
                with small.expect_file_chooser(timeout=10000) as chooser:
                    small.tap("#mc-llm-chat-attach")
                chooser.value.set_files(str(data / "upload.png"))
                small.wait_for_function("() => { const i = document.querySelector("
                                        "'#mc-llm-chat-image img');"
                                        " return i && i.complete && i.naturalWidth > 0; }",
                                        timeout=15000)
                small.evaluate(FRAMES, 2)
                seen["picture"] = small.evaluate(LAYOUT)
                seen["hint_picture"] = small.evaluate(HINT)
                seen["chip"] = small.evaluate(CHIP)
                shoot(small, f"11-phone-picture-{width}")
                found["phones"][width] = seen
                phone.close()
            browser.close()
    except Exception:
        errors.append("driver: " + traceback.format_exc(limit=6))
    finally:
        demo.close()
    found["asked"] = list(asked)
    found["saved"] = saved(identifier)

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
    hint = found.get("hint") or {}
    empty_chip, picked = found.get("chip_empty") or {}, found.get("chip_picked") or {}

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

    def edited_in_place(seen, typing, draft) -> bool:
        """Edit opened no pop-up: the row in the send box's place and the send
        box out of sight with its words still in it, the message's words in
        the row's box with the keyboard at their end, at the typing size, its
        picture in the row's chip, and the row inside the window."""
        seen = seen or {}
        words = "What is in this picture?"
        return (seen.get("dialog") is False and seen.get("row") is True
                and seen.get("composer") is False and seen.get("draft") == draft
                and seen.get("words") == words and seen.get("focused") is True
                and seen.get("caret") == [len(words), len(words)]
                and near(seen.get("font"), typing) and seen.get("loaded") is True
                and min(seen.get("picture") or [0]) >= 16 and seen.get("fits") is True)

    def given_back(seen, draft) -> bool:
        """Cancel: the row away, and the send box back with what was in it."""
        seen = seen or {}
        return (seen.get("dialog") is False and seen.get("row") is False
                and seen.get("composer") is True and seen.get("draft") == draft)

    def inside(inner, outer, slack: int = 1) -> bool:
        return bool(inner) and bool(outer) and inner[0] >= outer[0] - slack \
            and inner[1] >= outer[1] - slack and inner[2] <= outer[2] + slack \
            and inner[3] <= outer[3] + slack

    def in_the_row(seen) -> bool:
        """The picture's chip shown in the row, as tall as the paperclip and
        level with it, the picture whole inside it and its ✕ a small mark in
        its corner."""
        chip, attach, clear = seen.get("chip"), seen.get("attach"), seen.get("clear")
        return (bool(chip) and bool(attach) and seen.get("opacity") == 1
                and seen.get("pressable") is True and seen.get("loaded") is True
                and abs((chip[3] - chip[1]) - (attach[3] - attach[1])) <= 2
                and abs(chip[1] - attach[1]) <= 2 and inside(seen.get("img"), chip)
                and inside(clear, chip) and (clear[3] - clear[1]) <= 0.6 * (chip[3] - chip[1]))

    def out_of_sight(seen) -> bool:
        """An empty chip: drawn, so its file input opens inside the paperclip's
        press, but taking no room and no press."""
        chip = seen.get("chip")
        return (seen.get("img") is None and seen.get("opacity") == 0
                and seen.get("pressable") is False and seen.get("input") is True
                and (chip is None or (chip[2] - chip[0] <= 2 and chip[3] - chip[1] <= 2)))

    def between_the_buttons(seen) -> bool:
        """Inside the tools row, after the paperclip and before the microphone."""
        box, attach, track, tools = (seen.get(name) for name in ("hint", "attach", "track",
                                                                  "tools"))
        return all((box, attach, track, tools)) \
            and inside(box, [attach[2], tools[1], track[0], tools[3]])

    def said_whole(seen) -> bool:
        """The line's words whole, or the count alone, or nothing: never a
        word cut short."""
        if not seen.get("shown"):
            return True
        if seen.get("words") is not None:
            return seen.get("whole") is True and seen.get("count") is None
        return (seen.get("count") or "").isdigit()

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
        "the thread's earlier pictures are said in a few quiet words in the tools row, "
        "between the paperclip and the microphone, and no picture of them is drawn":
            hint.get("shown") is True and hint.get("words") == "Last picture included"
            and hint.get("choice") == "last" and hint.get("pictures") == 0
            and said_whole(hint) and hint.get("count") is None and between_the_buttons(hint)
            and hint.get("font", 99) < hint.get("typing", 0) and hint.get("opacity", 1) < 1,
        "with nothing in it, the picture's chip takes no room and no press in the row":
            out_of_sight(empty_chip)
            and hint.get("hint", [999])[0] - (empty_chip.get("attach") or [0, 0, 0])[2] <= 12,
        "a picture picked shows in the row at once, as tall as the buttons, whole inside its "
        "chip with its ✕ small in a corner, and the row is no taller for it":
            in_the_row(picked) and bool(picked.get("tools")) and bool(empty_chip.get("tools"))
            and abs((picked["tools"][3] - picked["tools"][1])
                    - (empty_chip["tools"][3] - empty_chip["tools"][1])) <= 1,
        "a picture waiting in the composer takes the line's place under the last one":
            (found.get("hint_with_waiting") or {}).get("shown") is False,
        "sent, the message carries its picture and the chip lets go of it":
            out_of_sight(found.get("chip_after_send") or {})
            and (found.get("hint_after_send") or {}).get("words") == "Last picture included",
        "a press on the line opens the Conversation pop-up at its top with the pictures in "
        "view, and Every one chosen there is said in the line":
            (found.get("pictures_opened") or {}).get("screen") == "top"
            and (found.get("pictures_opened") or {}).get("in_view") is True
            and (found.get("pictures_opened") or {}).get("checked") == "last"
            and (found.get("pictures_chosen") or {}).get("checked") == "every"
            and (found.get("hint_every") or {}).get("words") == "All 2 previous pictures included"
            and (found.get("hint_every") or {}).get("choice") == "every"
            and said_whole(found.get("hint_every") or {}),
        "a Send pressed while its picture uploads waits for it, asking the model nothing, "
        "and goes with it once it is in; the next message carries none":
            (found.get("race_held") or {}).get("waiting") == "upload"
            and (found.get("race_held") or {}).get("uploading") is True
            and (found.get("race_held") or {}).get("asked") == 0
            and (found.get("race_held") or {}).get("routes", 0) >= 1
            and out_of_sight(found.get("race_sent") or {})
            and (found.get("race_sent") or {}).get("waiting") is None
            and out_of_sight(found.get("race_after") or {})
            and found.get("saved") == [["Good morning. Tell me about the harbour.", False],
                                       ["What is in this picture?", True],
                                       ["And what about this one?", True],
                                       ["Sent while it uploads", True],
                                       ["And now only words.", False]]
            and found.get("asked") == [1, 3, 3],
        "on a phone the line says the count alone where its words have no room, never a word "
        "cut short, and a picture picked shows in the row as tall as the buttons":
            set(found.get("phones") or {}) == {412, 360}
            and all((seen.get("hint") or {}).get("shown") is True
                    and said_whole(seen.get("hint") or {})
                    and said_whole(seen.get("hint_picture") or {})
                    and in_the_row(seen.get("chip") or {})
                    for seen in found["phones"].values()),
        "Edit opens no pop-up: the message's words are in the box in the send box's place, "
        "the keyboard at their end, at the typing size, and its picture in the row's chip":
            edited_in_place(found.get("editor"), TYPING_AGAIN, DRAFT),
        "Cancel puts the edit row away and gives the send box back with what was in it":
            given_back(found.get("editor_closed"), DRAFT),
        "on a phone too, Edit opens no pop-up, and Cancel gives back the words typed before it":
            set(found.get("phones") or {}) == {412, 360}
            and all(edited_in_place(seen.get("editing"), 20, LONG[:260])
                    and given_back(seen.get("cancelled"), LONG[:260])
                    for seen in found["phones"].values()),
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
