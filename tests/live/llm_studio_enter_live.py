"""Enter sends in LLM Studio's Conversation, and a message is edited in the send box's place, on a real Gradio 4.40 page.

The asks (2026-12-07): "Actually, let's restore pressing enter to send. I want
to undo that change" -- Enter had been a new line in the Conversation's boxes
for the day before -- and "lets remove that edit pop up. I noticed that the
editable text shows up in the input field anyways, so lets make it so, edits
take place in the normal prompt input field, and when done editing, whatever
was in there before gets returned."

The node harnesses stand in for Gradio's key handler and for the row Gradio
shows and hides; only a real page says whether a real key reaches Gradio and
what the page does when the row comes and goes. Gradio 4.40's Textbox listens
for ``keypress`` on the text area itself and, in a box declared one line tall,
cancels Enter and submits -- after an ``await``, which a real key's microtask
checkpoint still lets cancel -- while Shift+Enter is the browser's line break.
``javascript/llm_studio.js`` adds Ctrl/Cmd+Enter, the box's button, and
Escape, Cancel in the edit row's box; it gives the keyboard to the edit row's
box when the row shows, and back to the send box when an edit ended from the
keys. This walks the panel itself (``mc_llm_chat_panel.build()``, the page
``llm_studio_text_size_live.py`` builds, with the message editor's script on it
as Forge puts it there, so a pop-up that still opened would be seen) with
Playwright's keyboard:

* the send box: Shift+Enter breaks the line and sends nothing; Enter sends the
  words with their line break and empties the box; Ctrl+Enter sends too, and
  Forge's own Ctrl+Enter (Generate, from the document) never hears it;
* Edit, with a new message half written in the send box: no pop-up, the
  message's words in the edit row's box in the send box's place with the
  keyboard at their end, the half-written message kept out of sight;
  Shift+Enter breaks the line, Enter saves, and the send box is back with the
  half-written message and the keyboard; Ctrl+Enter saves the same way, and
  Escape cancels, the message as it was -- and none of it asks the model
  anything;
* Start reply with, in the Conversation pop-up: Shift+Enter breaks the line and
  sets nothing; Enter sets the words.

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
from llm_studio_text_size_live import (ANSWERED, EDIT_GONE, EDITING, FRAMES, REPLIES, build,
                                       forge_stylesheet, model, saved, thread)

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
            focused: document.activeElement === box,
            caret: [box.selectionStart, box.selectionEnd]};
}"""

# The edit row is drawn.
EDIT_SHOWN = ("() => { const r = document.getElementById('mc-llm-chat-edit');"
              " return !!r && !!r.offsetParent; }")

SEND_BOX = "#mc-llm-chat-message textarea"

TWO_LINES = "A first line\na second"
BY_CTRL = "Sent with Ctrl+Enter"
DRAFT = "A new message, half written"
EDITED = BY_CTRL + "\nand one line more"


def kept_start(who: str, identifier: str) -> str:
    """The words the thread's next reply starts with, as the server keeps them."""
    import mc_llm_start_with

    return mc_llm_start_with.for_thread(who, identifier)


def edit_last(page) -> None:
    """Edit on the last message of yours: its action row -- opened by a press
    on the message unless it is open already -- then Edit, and the edit row
    drawn."""
    mine = page.locator('#mc-llm-chat-transcript button[data-testid="user"]').last
    edit = mine.locator("xpath=..").locator('.mc-llm-message-actions button[data-action="edit"]')
    if not edit.is_visible():
        mine.click()
    edit.wait_for(state="visible", timeout=5000)
    edit.click()
    page.wait_for_function(EDIT_SHOWN, timeout=10000)
    page.evaluate(FRAMES, 3)


def ended(page) -> None:
    """The edit row put away, and the page given a moment to settle."""
    page.wait_for_function(EDIT_GONE, timeout=10000)
    page.wait_for_timeout(300)
    page.evaluate(FRAMES, 3)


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

    def state(page, **more) -> dict:
        """The edit row, the send box and the thread as kept, after a step."""
        return dict(page.evaluate(EDITING), sent=page.evaluate(BOX, SEND_BOX),
                    saved=saved(identifier), asked=len(asked) - reached,
                    forge=page.evaluate("window.__forgeCtrlEnter"), **more)

    reached = 0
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

            # The send box: Shift+Enter breaks the line, and nothing is sent.
            page.click(SEND_BOX)
            found["one_line"] = page.evaluate(BOX, SEND_BOX)
            replies = page.evaluate(REPLIES)["replies"]
            reached = len(asked)
            page.keyboard.type("A first line")
            page.keyboard.press("Shift+Enter")
            page.keyboard.type("a second")
            page.wait_for_timeout(700)
            page.evaluate(FRAMES, 3)
            found["typed"] = dict(page.evaluate(BOX, SEND_BOX), asked=len(asked) - reached,
                                  replies=page.evaluate(REPLIES)["replies"] - replies)
            shoot(page, "1-two-lines")

            # Enter sends them, the line break with them, and empties the box.
            page.keyboard.press("Enter")
            page.wait_for_function(ANSWERED, arg=replies, timeout=30000)
            page.evaluate(FRAMES, 3)
            found["entered"] = state(page)
            shoot(page, "2-sent-with-enter")

            # Ctrl+Enter sends too; Forge's own Ctrl+Enter hears nothing.
            replies = page.evaluate(REPLIES)["replies"]
            page.click(SEND_BOX)
            page.keyboard.type(BY_CTRL)
            page.keyboard.press("Control+Enter")
            page.wait_for_function(ANSWERED, arg=replies, timeout=30000)
            page.evaluate(FRAMES, 3)
            found["by_ctrl"] = state(page)

            # Edit the last message with a new one half written in the send
            # box: no pop-up, the message's words in the row's box with the
            # keyboard at their end, the half-written one kept out of sight.
            page.click(SEND_BOX)
            page.keyboard.type(DRAFT)
            edit_last(page)
            found["editing"] = state(page)
            shoot(page, "3-editing")
            page.keyboard.press("Shift+Enter")
            page.keyboard.type("and one line more")
            page.wait_for_timeout(400)
            found["edit_typed"] = state(page)

            # Enter saves it, and the send box is back with the half-written
            # message and the keyboard.
            page.keyboard.press("Enter")
            ended(page)
            found["saved_with_enter"] = state(page)
            shoot(page, "4-saved-with-enter")

            # Ctrl+Enter saves the same way.
            edit_last(page)
            page.keyboard.type(" again")
            page.keyboard.press("Control+Enter")
            ended(page)
            found["saved_with_ctrl"] = state(page)

            # Escape cancels: the message as it was, the send box back.
            edit_last(page)
            page.keyboard.type(" and words never kept")
            page.wait_for_timeout(200)
            page.keyboard.press("Escape")
            ended(page)
            found["escaped"] = state(page)
            shoot(page, "5-escaped")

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
            page.keyboard.press("Shift+Enter")
            page.keyboard.type("is blue")
            page.wait_for_timeout(700)
            found["start_typed"] = dict(page.evaluate(BOX, start), kept=kept_start("Ada", identifier))
            shoot(page, "6-start-reply-with")
            page.keyboard.press("Enter")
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

    def step(name: str) -> dict:
        return found.get(name) or {}

    def last_of_mine(name: str):
        kept = step(name).get("saved") or []
        return kept[-1][0] if kept else None

    def back(name: str) -> bool:
        """The edit row away, no pop-up, and the send box back with the
        half-written message and the keyboard at its end."""
        seen = step(name)
        sent = seen.get("sent") or {}
        return (seen.get("row") is False and seen.get("composer") is True
                and seen.get("dialog") is False and sent.get("value") == DRAFT
                and sent.get("focused") is True and sent.get("caret") == [len(DRAFT)] * 2)

    typed, entered, by_ctrl = step("typed"), step("entered"), step("by_ctrl")
    editing, edit_typed = step("editing"), step("edit_typed")
    start_typed, start_set = step("start_typed"), step("start_set")
    checks = {
        "Shift+Enter breaks the line in the send box, which grows with it, and sends nothing":
            typed.get("value") == TWO_LINES and typed.get("focused") is True
            and typed.get("height", 0) > (found.get("one_line") or {}).get("height", 999)
            and typed.get("asked") == 0 and typed.get("replies") == 0,
        "Enter sends the words with their line break, and the box is emptied":
            entered.get("asked") == 1 and (entered.get("sent") or {}).get("value") == ""
            and last_of_mine("entered") == TWO_LINES,
        "Ctrl+Enter sends too, and Forge's own Ctrl+Enter never hears it":
            by_ctrl.get("asked") == 2 and (by_ctrl.get("sent") or {}).get("value") == ""
            and last_of_mine("by_ctrl") == BY_CTRL and by_ctrl.get("forge") == 0,
        "Edit opens no pop-up: the message's words are in the box in the send box's place, "
        "with the keyboard at their end, and the half-written message is kept out of sight":
            editing.get("dialog") is False and editing.get("row") is True
            and editing.get("composer") is False and editing.get("words") == BY_CTRL
            and editing.get("focused") is True and editing.get("caret") == [len(BY_CTRL)] * 2
            and editing.get("draft") == DRAFT,
        "in the edit row's box Shift+Enter breaks the line and saves nothing":
            edit_typed.get("words") == EDITED and edit_typed.get("row") is True
            and edit_typed.get("focused") is True and last_of_mine("edit_typed") == BY_CTRL,
        "Enter saves the edit, and the send box is back with the half-written message and "
        "the keyboard at its end":
            last_of_mine("saved_with_enter") == EDITED and back("saved_with_enter"),
        "Ctrl+Enter saves an edit too, and Forge's own Ctrl+Enter never hears it":
            last_of_mine("saved_with_ctrl") == EDITED + " again" and back("saved_with_ctrl")
            and step("saved_with_ctrl").get("forge") == 0,
        "Escape cancels an edit: the message as it was, and the send box back":
            last_of_mine("escaped") == EDITED + " again" and back("escaped"),
        "editing asks the model nothing":
            all(step(name).get("asked") == 2
                for name in ("editing", "saved_with_enter", "saved_with_ctrl", "escaped")),
        "Start reply with: Shift+Enter breaks the line and sets nothing; Enter sets the words":
            start_typed.get("value") == "The colour\nis blue" and not start_typed.get("kept")
            and start_set.get("kept") == "The colour\nis blue",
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
