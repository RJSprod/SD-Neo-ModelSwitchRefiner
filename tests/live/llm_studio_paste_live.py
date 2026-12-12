"""A picture or a video pasted into LLM Studio's send box, on a real Gradio 4.40 page.

The ask (2026-12-11): "i need the ability to copy and paste files into the reply
box if they have accepted file types".

``javascript/llm_studio.js`` hears a paste on the window's capture phase, before
Gradio's own text box does, and asks the Forge Assistant's ``pastedFiles``
(``javascript/forge_assistant.js``, which reads every reply box's paste) what it
carries: a picture goes into the send box's chip by Gradio's own file input -- set,
and its change sent, which Gradio's upload hears -- a video to the trimmer, and the
words pasted beside them back into the box. Only a real page says whether Gradio's
upload takes a file handed to it that way, and whether the words land once: the node
harness stands in for both. This walks the panel itself (``mc_llm_chat_panel.build()``,
the page ``llm_studio_text_size_live.py`` builds) with the Forge Assistant's script on
it as Forge loads it on every page, its panel left unmounted, and Chromium's own
clipboard -- a picture written to it and pasted with Ctrl+V, which Chromium names
``image.png`` as every pasted picture is named:

* words alone pasted are the box's, as they always were;
* a picture pasted with words: the picture in the chip, under the time it came
  (``pasted-HHMMSS.png``), the words once, at the caret; sent, the message keeps
  both, and the model is shown the picture;
* a video pasted: the trimmer is opened with it, and the chip never hears of it;
* two pictures pasted at once: the first in the chip, and the status line says so;
* in the edit row's box, a picture pasted goes into the row's chip; a video pasted
  there is left alone.

Run by ``tests/test_llm_studio_paste_live.py`` in the interpreter ``MC_GRADIO_PYTHON``
names; by hand::

    <venv>/bin/python tests/live/llm_studio_paste_live.py

It prints one JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path

import forge_bundle
from llm_studio_conversation_live import free_port, host, launch_browser
from llm_studio_enter_live import edit_last, ended
from llm_studio_text_size_live import (ANSWERED, EDITING, FRAMES, HEAD, REPLIES, forge_stylesheet, model,
                                       saved, thread)

ROOT = Path(__file__).resolve().parents[2]

# The Forge Assistant's script as Forge loads it on every page, after the head's
# stand-in of Forge's hooks: its panel is left unmounted -- the hook it mounts by is
# a no-op while it loads -- since only `forgeAssistant.pastedFiles` is asked of it.
ASSISTANT = """
<script>window.__onUiLoaded = window.onUiLoaded; window.onUiLoaded = () => {};</script>
<script>
%(assistant)s
</script>
<script>window.onUiLoaded = window.__onUiLoaded;</script>
"""

# The trimmer, standing in for mc_video_trimmer.js: what it was opened with.
TRIMMER = """() => {
    window.__trimmed = [];
    window.mcVideoTrimmer = {
        open(what) { window.__trimmed.push(what.file ? what.file.name : what.name); return Promise.resolve(null); },
        isVideo: (file) => /^video\\//.test(String(file.type || "")),
    };
}"""

# A picture, and words beside it if any, on Chromium's own clipboard.
CLIPBOARD = """async (words) => {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 48;
    const g = canvas.getContext('2d');
    g.fillStyle = '#2a6f4e';
    g.fillRect(0, 0, 64, 48);
    const blob = await new Promise((done) => canvas.toBlob(done, 'image/png'));
    const parts = {'image/png': blob};
    if (words) parts['text/plain'] = new Blob([words], {type: 'text/plain'});
    await navigator.clipboard.write([new ClipboardItem(parts)]);
}"""

# A paste of files the clipboard cannot hold here -- a video, two pictures -- as a
# file manager's would come: answers whether the page took it from the box.
PASTE_FILES = """async ({selector, files}) => {
    const box = document.querySelector(selector);
    const transfer = new DataTransfer();
    for (const one of files) {
        let blob;
        if (one.type.startsWith('image/')) {
            const canvas = document.createElement('canvas');
            canvas.width = 40;
            canvas.height = 30;
            canvas.getContext('2d').fillRect(0, 0, 40, 30);
            blob = await new Promise((done) => canvas.toBlob(done, 'image/png'));
        } else {
            blob = new Blob([new Uint8Array(256)], {type: one.type});
        }
        transfer.items.add(new File([blob], one.name, {type: one.type}));
    }
    box.focus();
    const event = new ClipboardEvent('paste', {clipboardData: transfer, bubbles: true, cancelable: true});
    return {taken: !box.dispatchEvent(event), value: box.value};
}"""

# A chip: whether it is uploading, and the picture it shows -- loaded, and the name
# of the file Gradio keeps it under.
CHIP = """(id) => {
    const chip = document.getElementById(id);
    const picture = chip && chip.querySelector('img');
    const src = picture ? picture.getAttribute('src') || '' : '';
    return {uploading: !!(chip && chip.querySelector('.uploading')),
            loaded: !!picture && picture.complete && picture.naturalWidth > 0,
            name: src ? decodeURIComponent(src.split('/').pop().split('?')[0]) : null};
}"""

LOADED = ("(id) => { const p = document.querySelector('#' + id + ' img');"
          " return !!p && p.complete && p.naturalWidth > 0; }")

NOTICE = """() => { const line = document.querySelector('#mc-llm-chat-status .mc-llm-notice');
    return line ? {text: line.textContent.trim(), kind: line.className} : null; }"""

SEND_BOX = "#mc-llm-chat-message textarea"
EDIT_BOX = "#mc-llm-chat-editor textarea"
PASTED = re.compile(r"^pasted-\d{6}\.png$")


def build():
    import gradio as gr

    import mc_llm_chat_panel

    studio = (ROOT / "javascript" / "llm_studio.js").read_text(encoding="utf-8")
    editor = (ROOT / "javascript" / "mc_message_editor.js").read_text(encoding="utf-8")
    sizes = (ROOT / "javascript" / "mc_text_size.js").read_text(encoding="utf-8")
    assistant = (ROOT / "javascript" / "forge_assistant.js").read_text(encoding="utf-8")
    head = (HEAD % {"studio": studio, "editor": editor, "sizes": sizes}
            + ASSISTANT % {"assistant": assistant})
    with gr.Blocks(head=head, analytics_enabled=False) as demo:
        with gr.Column(elem_id="mc-llm-studio", elem_classes=["mc-llm-studio"]):
            mc_llm_chat_panel.build()
    return demo


def main() -> int:  # noqa: C901 -- one walk through the tab, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-paste-live-"))
    host(data)
    identifier = thread(data)
    asked = model()
    forge_stylesheet(data)
    demo = build()
    port = free_port()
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
            page.screenshot(path=str(Path(shots) / f"{bundle}-paste-{name}.png"))

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            context = browser.new_context(viewport={"width": 1000, "height": 860},
                                          permissions=["clipboard-read", "clipboard-write"])
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
            page.on("console", lambda message: errors.append(f"console.{message.type}: {message.text}")
                    if message.type == "error" and "Failed to load resource" not in message.text
                    else None)
            page.goto(url)
            page.wait_for_selector('#mc-llm-chat-transcript button[data-testid="bot"]',
                                   timeout=30000)
            page.wait_for_function("() => [...document.styleSheets].some((sheet) => (sheet.href "
                                   "|| '').includes('style.css') && sheet.cssRules.length > 100)",
                                   timeout=15000)
            page.evaluate(FRAMES, 4)
            if bundle == "forge":
                found["forge_bundle_served"] = forge_bundle.served(page)
            found["assistant"] = page.evaluate(
                "() => !!(window.forgeAssistant && typeof window.forgeAssistant.pastedFiles === 'function'"
                " && !document.getElementById('forge-assistant-root'))")
            page.evaluate(TRIMMER)

            # Words alone: the box's, as they always were.
            page.evaluate("(words) => navigator.clipboard.writeText(words)", "just words")
            page.click(SEND_BOX)
            page.keyboard.press("Control+V")
            page.wait_for_timeout(400)
            found["words"] = {"value": page.input_value(SEND_BOX),
                              "chip": page.evaluate(CHIP, "mc-llm-chat-image")}
            page.fill(SEND_BOX, "")

            # A picture with words: the picture in the chip under the time it came, the
            # words once, at the caret.
            page.evaluate(CLIPBOARD, "a harbour at dawn")
            page.click(SEND_BOX)
            page.keyboard.type("Look: ")
            page.keyboard.press("Control+V")
            page.wait_for_function(LOADED, arg="mc-llm-chat-image", timeout=20000)
            page.wait_for_timeout(300)
            found["picture"] = {"value": page.input_value(SEND_BOX),
                                "chip": page.evaluate(CHIP, "mc-llm-chat-image")}
            shoot(page, "1-pasted")

            # Sent: the message keeps both, and the model is shown the picture.
            replies = page.evaluate(REPLIES)["replies"]
            reached = len(asked)
            page.click(SEND_BOX)
            page.keyboard.press("Enter")
            page.wait_for_function(ANSWERED, arg=replies, timeout=30000)
            page.evaluate(FRAMES, 3)
            found["sent"] = {"kept": saved(identifier)[-1], "shown": asked[reached:],
                             "value": page.input_value(SEND_BOX),
                             "chip": page.evaluate(CHIP, "mc-llm-chat-image")}
            shoot(page, "2-sent")

            # A video: the trimmer, and the chip never hears of it.
            found["video"] = dict(page.evaluate(PASTE_FILES, {
                "selector": SEND_BOX, "files": [{"name": "beach.mp4", "type": "video/mp4"}]}))
            page.wait_for_timeout(400)
            found["video"].update(trimmed=page.evaluate("window.__trimmed.slice()"),
                                  chip=page.evaluate(CHIP, "mc-llm-chat-image"))

            # Two pictures at once: the first in the chip, and the status line says so.
            found["two"] = dict(page.evaluate(PASTE_FILES, {
                "selector": SEND_BOX, "files": [{"name": "first.png", "type": "image/png"},
                                                {"name": "second.png", "type": "image/png"}]}))
            page.wait_for_function(LOADED, arg="mc-llm-chat-image", timeout=20000)
            page.wait_for_timeout(300)
            found["two"].update(chip=page.evaluate(CHIP, "mc-llm-chat-image"),
                                notice=page.evaluate(NOTICE))
            shoot(page, "3-two")

            # The edit row's box: a picture goes into the row's chip; a video is left alone.
            edit_last(page)
            page.evaluate(CLIPBOARD, "")
            page.click(EDIT_BOX)
            page.keyboard.press("End")
            page.keyboard.press("Control+V")
            page.wait_for_function(LOADED, arg="mc-llm-chat-edit-image", timeout=20000)
            page.wait_for_timeout(300)
            found["edit_picture"] = dict(page.evaluate(EDITING),
                                         chip=page.evaluate(CHIP, "mc-llm-chat-edit-image"))
            before = page.evaluate("window.__trimmed.length")
            found["edit_video"] = dict(page.evaluate(PASTE_FILES, {
                "selector": EDIT_BOX, "files": [{"name": "beach.mp4", "type": "video/mp4"}]}))
            page.wait_for_timeout(300)
            found["edit_video"]["trimmed"] = page.evaluate("window.__trimmed.length") - before
            shoot(page, "4-edit")
            page.keyboard.press("Escape")
            ended(page)
            context.close()
            browser.close()
    except Exception:
        errors.append("driver: " + traceback.format_exc(limit=6))
    finally:
        demo.close()

    def step(name: str) -> dict:
        return found.get(name) or {}

    words, picture, sent = step("words"), step("picture"), step("sent")
    video, two = step("video"), step("two")
    edit_picture, edit_video = step("edit_picture"), step("edit_video")
    checks = {
        "the Forge Assistant's script is on the page, its panel unmounted": found.get("assistant") is True,
        "words alone pasted are the box's, and the chip is untouched":
            words.get("value") == "just words" and (words.get("chip") or {}).get("name") is None,
        "a picture pasted with words is in the chip, under the time it came, and the words are "
        "in the box once, at the caret":
            (picture.get("chip") or {}).get("loaded") is True
            and bool(PASTED.match((picture.get("chip") or {}).get("name") or ""))
            and picture.get("value") == "Look: a harbour at dawn",
        "sent, the message keeps the words and the picture, the model is shown it, and the box "
        "and the chip are emptied":
            sent.get("kept") == ["Look: a harbour at dawn", True] and sent.get("shown") == [1]
            and sent.get("value") == "" and (sent.get("chip") or {}).get("name") is None,
        "a video pasted goes to the trimmer, taken from the box, and the chip never hears of it":
            video.get("taken") is True and video.get("trimmed") == ["beach.mp4"]
            and (video.get("chip") or {}).get("uploading") is False
            and (video.get("chip") or {}).get("name") is None,
        "two pictures pasted at once: the first is in the chip, and the status line says so":
            two.get("taken") is True and (two.get("chip") or {}).get("name") == "first.png"
            and (two.get("notice") or {}).get("text")
            == "A message here takes one picture: the first one you pasted is attached."
            and "mc-llm-notice-info" in ((two.get("notice") or {}).get("kind") or ""),
        "in the edit row's box a picture pasted goes into the row's chip":
            edit_picture.get("row") is True and (edit_picture.get("chip") or {}).get("loaded") is True
            and bool(PASTED.match((edit_picture.get("chip") or {}).get("name") or "")),
        "in the edit row's box a video pasted is left alone":
            edit_video.get("taken") is False and edit_video.get("trimmed") == 0,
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
