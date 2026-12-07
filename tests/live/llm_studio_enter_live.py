"""Enter is a new line in LLM Studio's Conversation, on a real Gradio 4.40 page.

The ask (2026-12-07): "for the input fields for the conversation view in llm
studio, please make it so enter is new line. i never want to send by pressing
enter on this page. the flyout menu can stay how it is."

The node harnesses stand in for Gradio's key handler; only a real page says
whether a real key reaches it. Gradio 4.40's Textbox listens for ``keypress``
on the text area itself and, in a box declared one line tall, cancels Enter and
submits -- after an ``await``, which a real key's microtask checkpoint still
lets cancel. ``javascript/llm_studio.js`` stops that keypress on the window's
capture phase for the boxes words are written in, so the browser breaks the
line; Ctrl/Cmd+Enter presses the box's button. This walks the panel itself
(``mc_llm_chat_panel.build()``, the page ``llm_studio_text_size_live.py``
builds) with Playwright's keyboard:

* the send box: Enter and Shift+Enter break the line, the box grows with the
  lines, and nothing is asked of the model; Ctrl+Enter sends the words with
  their line breaks, and Forge's own Ctrl+Enter (Generate, from the document)
  never hears it;
* Edit's pop-up: Enter breaks the line and the pop-up stays; the line under the
  box says so; Ctrl+Enter is Done, and the thread keeps the new words;
* Start reply with, in the Conversation pop-up: Enter breaks the line and sets
  nothing; Ctrl+Enter sets the words.

Run by ``tests/test_llm_studio_enter_live.py`` in the interpreter
``MC_GRADIO_PYTHON`` names; by hand::

    <venv>/bin/python tests/live/llm_studio_enter_live.py

It prints one JSON object and exits 0 only when every check held.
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
from llm_studio_text_size_live import (ANSWERED, FRAMES, REPLIES, build, forge_stylesheet,
                                       model, saved, thread)

# Forge's script.js presses the tab's Generate on Ctrl+Enter from the
# document; the stand-in counts what reaches it.
FORGE_CTRL_ENTER = """() => {
    window.__forgeCtrlEnter = 0;
    document.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) window.__forgeCtrlEnter += 1;
    });
}"""

BOX = """(selector) => {
    const box = document.querySelector(selector);
    return {value: box.value, height: Math.round(box.getBoundingClientRect().height),
            focused: document.activeElement === box};
}"""

DIALOG = """() => {
    const dialog = document.querySelector('dialog.mc-message-editor');
    if (!dialog || !dialog.open) return {open: false};
    return {open: true, words: dialog.querySelector('.mc-message-editor-text').value,
            hint: dialog.querySelector('.mc-message-editor-hint').textContent};
}"""

def kept_start(who: str, identifier: str) -> str:
    """The words the thread's next reply starts with, as the server keeps them."""
    import mc_llm_start_with

    return mc_llm_start_with.for_thread(who, identifier)


def main() -> int:  # noqa: C901 -- one walk through the tab, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-enter-live-"))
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
            page.screenshot(path=str(Path(shots) / f"{bundle}-enter-{name}.png"))

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            context = browser.new_context(viewport={"width": 1000, "height": 860})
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
            page.evaluate(FORGE_CTRL_ENTER)

            # The send box: three lines by Enter and Shift+Enter, nothing sent.
            box = "#mc-llm-chat-message textarea"
            page.click(box)
            found["one_line"] = page.evaluate(BOX, box)
            replies = page.evaluate(REPLIES)["replies"]
            reached = len(asked)
            page.keyboard.type("A first line")
            page.keyboard.press("Enter")
            page.keyboard.type("a second")
            page.keyboard.press("Shift+Enter")
            page.keyboard.type("a third")
            page.wait_for_timeout(900)
            page.evaluate(FRAMES, 3)
            found["typed"] = dict(page.evaluate(BOX, box), asked=len(asked) - reached,
                                  replies=page.evaluate(REPLIES)["replies"] - replies,
                                  idle=page.evaluate(REPLIES)["idle"])
            shoot(page, "1-three-lines")

            # Ctrl+Enter sends them, line breaks and all; Forge hears nothing.
            page.keyboard.press("Control+Enter")
            page.wait_for_function(ANSWERED, arg=replies, timeout=30000)
            page.evaluate(FRAMES, 3)
            found["sent"] = dict(page.evaluate(BOX, box), asked=len(asked) - reached,
                                 forge=page.evaluate("window.__forgeCtrlEnter"))
            shoot(page, "2-sent")

            # Edit's pop-up on that message: Enter breaks the line, Ctrl+Enter
            # is Done.
            page.click('#mc-llm-chat-transcript button[data-testid="user"] >> nth=-1')
            page.wait_for_function('[...document.querySelectorAll("#mc-llm-chat-transcript '
                                   '.mc-llm-message-actions")].some((r) => '
                                   'getComputedStyle(r).display !== "none")', timeout=5000)
            page.click('#mc-llm-chat-transcript .mc-llm-message-actions:not([hidden]) '
                       'button[data-action="edit"]')
            page.wait_for_selector("dialog.mc-message-editor[open]", timeout=10000)
            page.evaluate(FRAMES, 2)
            page.keyboard.press("Control+End")
            page.keyboard.press("Enter")
            page.keyboard.type("and a fourth")
            page.wait_for_timeout(300)
            found["editing"] = page.evaluate(DIALOG)
            shoot(page, "3-edit-pop-up")
            page.keyboard.press("Control+Enter")
            page.wait_for_function("() => !document.querySelector('dialog.mc-message-editor[open]')",
                                   timeout=10000)
            page.wait_for_function("() => { const r = document.getElementById('mc-llm-chat-edit');"
                                   " return !r || !r.offsetParent; }", timeout=10000)
            page.wait_for_timeout(500)
            found["edited"] = {"dialog": page.evaluate(DIALOG),
                               "forge": page.evaluate("window.__forgeCtrlEnter")}

            # Start reply with, in the Conversation pop-up: More, then its row.
            page.click("#mc-llm-chat-to-conversation")
            page.wait_for_selector('#mc-llm-chat-conversation [data-mc-go="more"]',
                                   state="visible", timeout=10000)
            page.click('#mc-llm-chat-conversation [data-mc-go="more"]')
            page.wait_for_selector('#mc-llm-chat-conversation [data-mc-go="start"]',
                                   state="visible", timeout=10000)
            page.click('#mc-llm-chat-conversation [data-mc-go="start"]')
            start = "#mc-llm-chat-start-text textarea"
            page.wait_for_selector(start, state="visible", timeout=10000)
            page.click(start)
            page.keyboard.type("The colour")
            page.keyboard.press("Enter")
            page.keyboard.type("is blue")
            page.wait_for_timeout(700)
            found["start_typed"] = dict(page.evaluate(BOX, start), kept=kept_start("Ada", identifier))
            shoot(page, "4-start-reply-with")
            page.keyboard.press("Control+Enter")
            page.wait_for_timeout(1200)
            found["start_set"] = {"kept": kept_start("Ada", identifier),
                                  "forge": page.evaluate("window.__forgeCtrlEnter")}
            context.close()
            browser.close()
    except Exception:
        errors.append("driver: " + traceback.format_exc(limit=6))
    finally:
        demo.close()
    found["asked"] = list(asked)
    found["saved"] = saved(identifier)

    typed = found.get("typed") or {}
    sent = found.get("sent") or {}
    editing = found.get("editing") or {}
    edited = found.get("edited") or {}
    start_typed = found.get("start_typed") or {}
    start_set = found.get("start_set") or {}
    three = "A first line\na second\na third"
    checks = {
        "Enter and Shift+Enter break the line in the send box, which grows with the lines":
            typed.get("value") == three and typed.get("focused") is True
            and typed.get("height", 0) > (found.get("one_line") or {}).get("height", 999),
        "nothing is asked of the model, no reply comes, and Send is still Send":
            typed.get("asked") == 0 and typed.get("replies") == 0 and typed.get("idle") is True,
        "Ctrl+Enter sends the words with their line breaks, and the box is emptied":
            sent.get("asked") == 1 and sent.get("value") == ""
            and (found.get("saved") or [[None]])[2:3] == [[three + "\nand a fourth", False]],
        "Edit's pop-up: Enter breaks the line, the pop-up stays, and the line under the box "
        "says so":
            editing.get("open") is True and editing.get("words") == three + "\nand a fourth"
            and editing.get("hint") == "Enter starts a new line. Ctrl+Enter is Done.",
        "Ctrl+Enter is the pop-up's Done, and the thread keeps the new words":
            (edited.get("dialog") or {}).get("open") is False
            and [message[0] for message in found.get("saved") or []].count(three + "\nand a fourth") == 1,
        "Start reply with: Enter breaks the line and sets nothing; Ctrl+Enter sets the words":
            start_typed.get("value") == "The colour\nis blue" and not start_typed.get("kept")
            and start_set.get("kept") == "The colour\nis blue",
        "Forge's own Ctrl+Enter never hears one of them":
            sent.get("forge") == 0 and edited.get("forge") == 0 and start_set.get("forge") == 0,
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
