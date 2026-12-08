"""How far a prompt has been read, in LLM Studio's Conversation tab, on a real Gradio 4.40 page.

The ask (2026-12-08): "I was in the middle of a conversation and switched to
thinking mode, the highest setting, and it took a while because I saw a message
that said waiting for the cache update. I would like to have seen some sort of
progress dialogue for that waiting."

What only a real page decides:

* the status line is a ``gr.HTML`` that Gradio draws with ``{@html}``, and the
  share a bar fills to travels as a custom property in the line's own
  ``style`` attribute (``mc_llm_ui``): it has to reach the page through
  Gradio's queue and its HTML block, and be drawn by the stylesheet linked
  after everything Gradio draws, as Forge links it;
* the tab's own script counts seconds beside a busy line (``tickStatus`` in
  ``llm_studio.js``); beside a line that already says how long is left it
  counts nothing;
* the cache update's quiet line is drawn by an event of its own chained after
  the reply (``_cache_status``), which says how far the update has read as it
  goes and *Ready.* when it is done.

This builds the panel (``mc_llm_chat_panel.build()``) inside ``#mc-llm-studio``
with the real scripts and ``style.css`` in Forge's order, as
``tests/live/llm_studio_thinking_live.py`` does, with a thread of one exchange.
The model is a stand-in whose reply waits on a cache update's reading: it says
how far that has got (the events ``mc_llm_cache_update.wait`` yields), held at
45% until the page has drawn it and at 92% likewise, then answers; as it ends,
an update of the conversation starts reading, held at 30% until the page has
drawn its quiet line, then ends. Everything between the stand-in and the page
is the extension's own.

Run by ``tests/test_llm_studio_reading_live.py`` in the interpreter
``MC_GRADIO_PYTHON`` names; by hand::

    <venv>/bin/python tests/live/llm_studio_reading_live.py

With ``MC_LIVE_SHOTS`` naming a folder it leaves screenshots there. It prints
one JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import forge_bundle
from llm_studio_conversation_live import free_port, host, launch_browser
from llm_studio_text_size_live import FRAMES, build, forge_stylesheet
from llm_studio_thinking_live import thread

ANSWER = "The mill, because the river keeps turning it all year."


def report(processed: int, time_ms: int) -> dict:
    """llama-server's report of a conversation of 26,113 tokens, 113 of them cached."""
    return {"total": 26113, "cache": 113, "processed": processed, "time_ms": time_ms}


HALFWAY = report(11813, 10000)
FURTHER = report(24113, 20000)
THIRTY = report(7913, 6000)
WHOLE = report(26113, 20000)

WAITING_HALFWAY = "Waiting for the cache update… 45% of 26,000 tokens, about 12 s left"
WAITING_FURTHER = "Waiting for the cache update… 92% of 26,000 tokens, about 2 s left"
UPDATING = "Updating cache… 30% of 26,000 tokens, about 14 s left"

# The status line as the page shows it: what it says, the count beside it, and
# its bar against the line's inner width.
STATUS = """() => {
    const line = document.querySelector('#mc-llm-chat-status .mc-llm-notice');
    if (!line) return null;
    const words = line.querySelector('.mc-llm-busy-text, .mc-llm-updating-text');
    const bar = line.querySelector('.mc-llm-busy-bar');
    const count = line.querySelector('.mc-llm-busy-elapsed');
    const drawn = bar ? bar.getBoundingClientRect() : null;
    return {text: (words || line).textContent, count: count ? count.textContent : null,
            classes: line.className, inner: line.clientWidth,
            bar: drawn ? {width: drawn.width, height: drawn.height,
                          animation: getComputedStyle(bar).animationName} : null};
}"""

SAYS = """(words) => { const line = document.querySelector('#mc-llm-chat-status');
    return !!line && line.textContent.includes(words); }"""


def model(identifier: str, held: list) -> dict:
    """A reply that waits on a cache update's reading, and an update after it."""
    import mc_llm_cache_update as cache_update
    import mc_llm_conversation_service as service
    import mc_llm_reading
    import mc_llm_sessions as sessions
    from mc_llm_conversation_store import Key

    key = Key(character="Ada", thread_id=identifier)
    name = service.conversation_name(key)
    kept: dict = {"asked": 0}

    def waiting(found: dict):
        found = mc_llm_reading.reading(found)
        return sessions.Event(sessions.STATUS, mc_llm_reading.said(cache_update.WAITING, found),
                              data={"progress": mc_llm_reading.view(found)})

    def answer(request, cancel):
        kept["asked"] += 1

        def reply():
            yield sessions.Event(sessions.STATUS, "Replying…")
            yield waiting(HALFWAY)
            held[0].wait(60)
            yield waiting(FURTHER)
            held[1].wait(60)
            # As the reply ends, the conversation is read again in the
            # background, as it is after a change of emotion or thinking.
            update = cache_update._Update()
            update.reading = True
            update.key = key
            with cache_update._guard:
                cache_update._pending[name] = update
            cache_update._heard(update)(THIRTY)
            kept["update"] = update
            for piece in ANSWER.split(" "):
                time.sleep(0.05)
                yield sessions.Event(sessions.CHUNK, piece + " ")
            yield sessions.Event(sessions.DONE, ANSWER)
        return reply()

    def finish() -> None:
        held[2].wait(120)
        update = kept.get("update")
        if update is None:
            return
        cache_update._heard(update)(WHOLE)
        with cache_update._guard:
            if cache_update._pending.get(name) is update:
                del cache_update._pending[name]
        update.done.set()
        service.publish(service.CACHE_UPDATE, key, updating=False)

    sessions.conversation = answer
    threading.Thread(target=finish, daemon=True).start()
    return kept


def main() -> int:  # noqa: C901 -- one walk through one reply and one update, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-reading-live-"))
    host(data)
    identifier = thread()
    held = [threading.Event() for _ in range(3)]
    kept = model(identifier, held)
    forge_stylesheet(data)
    demo = build()
    port = free_port()
    app, _url, _share = demo.launch(server_name="127.0.0.1", server_port=port,
                                    prevent_thread_lock=True, quiet=True, show_api=False,
                                    share=False, allowed_paths=[str(data)])
    bundle = forge_bundle.install(app)
    url = f"http://127.0.0.1:{port}/"
    shots = os.environ.get("MC_LIVE_SHOTS", "").strip()
    found: dict = {"bundle": bundle}
    errors: list = []

    def shoot(page, name: str) -> None:
        if shots:
            Path(shots).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(shots) / f"reading-{bundle}-{name}.png"))

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            context = browser.new_context(viewport={"width": 900, "height": 900})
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

            page.fill("#mc-llm-chat-message textarea", "Which matters more, the river or the mill?")
            page.click("#mc-llm-chat-send")

            # Held at 45% for long enough that the tab's count of seconds
            # would be showing beside any other busy line.
            page.wait_for_function(SAYS, arg="45% of 26,000 tokens", timeout=30000)
            page.wait_for_timeout(3500)
            page.evaluate(FRAMES, 2)
            found["halfway"] = page.evaluate(STATUS)
            shoot(page, "1-waiting-45")
            held[0].set()

            page.wait_for_function(SAYS, arg="92% of 26,000 tokens", timeout=30000)
            page.evaluate(FRAMES, 2)
            found["further"] = page.evaluate(STATUS)
            held[1].set()

            # The reply written, the update after it reads, quietly.
            page.wait_for_function(SAYS, arg="Updating cache… 30%", timeout=60000)
            page.evaluate(FRAMES, 2)
            found["updating"] = page.evaluate(STATUS)
            found["answered"] = page.evaluate(
                """(words) => [...document.querySelectorAll('#mc-llm-chat-transcript '
                     + 'button[data-testid="bot"]')].some((b) => b.textContent.includes(words))""",
                ANSWER)
            shoot(page, "2-updating-30")
            held[2].set()

            page.wait_for_function(SAYS, arg="Ready.", timeout=30000)
            page.evaluate(FRAMES, 2)
            found["ready"] = page.evaluate(STATUS)
            browser.close()
    except Exception:
        errors.append(traceback.format_exc())

    found["asked"] = kept["asked"]

    def fills(line, share: float) -> bool:
        bar = (line or {}).get("bar") or {}
        return (abs(bar.get("width", -99) - share * (line or {}).get("inner", 0)) <= 1.5
                and bar.get("animation") == "none")

    halfway = found.get("halfway") or {}
    further = found.get("further") or {}
    updating = found.get("updating") or {}
    ready = found.get("ready") or {}
    checks = {
        "a reply waiting on the cache update says how far it has read, of how much and "
        "how long is left":
            halfway.get("text") == WAITING_HALFWAY,
        "its bar fills to the share, still": "mc-llm-measured" in halfway.get("classes", "")
            and fills(halfway, 0.45),
        "no count of seconds beside a line that says how long is left":
            halfway.get("count") in (None, ""),
        "the line and its bar move on as the reading does":
            further.get("text") == WAITING_FURTHER and fills(further, 24000 / 26000),
        "the reply is written": found.get("answered") is True,
        "the update after it says how far quietly, with a bar of its own":
            updating.get("text") == UPDATING and "mc-llm-updating" in updating.get("classes", "")
            and "mc-llm-busy " not in updating.get("classes", "") + " "
            and fills(updating, 0.3) and ((updating.get("bar") or {}).get("height") == 2),
        "Ready once it is done, with no bar": ready.get("text") == "Ready."
            and ready.get("bar") is None and "mc-llm-measured" not in ready.get("classes", ""),
        "the model was asked once": found.get("asked") == 1,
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
