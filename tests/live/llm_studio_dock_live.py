"""LLM Studio's transcript stays at the latest reply until the reader scrolls, on a real Gradio 4.40 page.

The ask (2026-12-06): "the chat conversation view keep undocking from bottom,
so i have to keep tapping jump to last reply to see whats new ... It seems like
a screen resize or window resize or some other actions cause it to lose the
dock. I need to dock the stick until I explicitly start scrolling the page."

The node harness in ``tests/test_llm_studio_js.py`` drives the script's rule
against stand-in scrollers, which have no layout and no scroll anchoring --
and scroll anchoring is one of the two things that undocked a reader on a real
page: a window turned or resized moved the scroll upward by itself, which read
as the reader leaving the end. This script builds the panel's own layout on a
real Gradio 4.40 page -- the workspace ``#mc-llm-chat`` the script measures to
the window, its stage, the Chatbot with its id and class, a composer -- with
the real ``javascript/llm_studio.js`` and ``style.css``, and in Chromium:
resizes the window, grows a message without adding a node, streams a reply,
presses on the transcript, zooms with Ctrl and the wheel, and scrolls up with
the wheel, which is the one thing that undocks.

Run by ``tests/test_llm_studio_dock_live.py`` in the interpreter
``MC_GRADIO_PYTHON`` names; by hand::

    <venv>/bin/python tests/live/llm_studio_dock_live.py

It prints one JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import forge_bundle
from llm_studio_row_live import HEAD, free_port, launch_browser, meta

ROOT = Path(__file__).resolve().parents[2]

WORDS = ("The light comes in low across the water and the far bank goes from grey to "
         "gold before the town wakes up; a boat pulls out, its wake folding back on "
         "itself, and the gulls follow it out past the harbour wall.")


def reply(paragraphs: int) -> str:
    return "\n\n".join(WORDS for _ in range(paragraphs))


def exchange(index: int, paragraphs: int = 2) -> list:
    return [meta("user", f"t1:u{index}") + f"\n\nQuestion {index}: and then?",
            meta("assistant", f"t1:a{index}") + "\n\n" + reply(paragraphs)]


ROWS = [exchange(index) for index in range(16)]


def build():
    import gradio as gr

    script = (ROOT / "javascript" / "llm_studio.js").read_text(encoding="utf-8")
    css = (ROOT / "style.css").read_text(encoding="utf-8")

    def add(history):
        return (history or []) + [exchange(len(history or []))]

    def stream(history):
        history = (history or []) + [[meta("user", f"t1:u{len(history or [])}") + "\n\nGo on.",
                                      meta("assistant", f"t1:a{len(history or [])}") + "\n\n"]]
        yield history
        for step in range(1, 11):
            time.sleep(0.12)
            history[-1][1] = (meta("assistant", f"t1:a{len(history) - 1}") + "\n\n"
                              + reply(1 + step // 3) + " " + "more " * step)
            yield history

    with gr.Blocks(head=HEAD % {"script": script}, css=css, analytics_enabled=False) as demo:
        with gr.Column(elem_id="mc-llm-studio", elem_classes=["mc-llm-studio"]):
            # The panel's own layout (mc_llm_chat_panel): the workspace the
            # script measures to the window, its stage, the transcript that
            # takes what is left, and the composer under it.
            with gr.Column(elem_id="mc-llm-chat",
                           elem_classes=["mc-llm-workspace", "mc-llm-chat-workspace"]):
                with gr.Column(elem_id="mc-llm-chat-stage", elem_classes=["mc-llm-chat-stage"]):
                    import inspect
                    extra = ({"autoscroll": False}
                             if "autoscroll" in inspect.signature(gr.Chatbot.__init__).parameters
                             else {})
                    chat = gr.Chatbot(label=None, show_label=False, show_copy_button=False,
                                      render_markdown=True, value=ROWS,
                                      elem_id="mc-llm-chat-transcript",
                                      elem_classes=["mc-llm-transcript"], **extra)
                    gr.Textbox(show_label=False, lines=2, elem_id="mc-llm-chat-composer",
                               placeholder="Message")
            add_now = gr.Button("add", visible=False, elem_id="dock-add")
            stream_now = gr.Button("stream", visible=False, elem_id="dock-stream")
            add_now.click(fn=add, inputs=[chat], outputs=[chat], queue=False)
            stream_now.click(fn=stream, inputs=[chat], outputs=[chat])
    return demo


# Where the transcript is, as the reader sees it and as the script holds it.
STATE = """() => {
    const holder = document.getElementById("mc-llm-chat-transcript");
    const target = [...holder.querySelectorAll("div")].find((node) => node.mcLlmAnchor);
    if (!target) return null;
    const jump = holder.querySelector(".mc-llm-jump");
    return {gap: Math.round(target.scrollHeight - target.scrollTop - target.clientHeight),
            top: Math.round(target.scrollTop), height: target.clientHeight,
            content: target.scrollHeight, pinned: target.mcLlmAnchor.pinned,
            anchoring: getComputedStyle(target).overflowAnchor,
            jump: jump ? !jump.hidden : null,
            messages: holder.querySelectorAll('[data-testid="bot"]').length,
            anchors: [...holder.querySelectorAll("div")].filter((node) => node.mcLlmAnchor)
                .map((node) => `${node.className} ${node.scrollHeight}/${node.clientHeight} ${node.mcLlmAnchor.pinned}`),
            jumps: [...holder.querySelectorAll(".mc-llm-jump")].map((node) => node.hidden)};
}"""

CENTRE = """() => {
    const holder = document.getElementById("mc-llm-chat-transcript");
    const target = [...holder.querySelectorAll("div")].find((node) => node.mcLlmAnchor);
    const box = target.getBoundingClientRect();
    return [box.left + box.width / 2, box.top + box.height / 2];
}"""

FRAMES = "(n) => new Promise((done) => { const step = (k) => k ? requestAnimationFrame(() => step(k - 1)) : done(); step(n); })"

# Every frame while a reply streams: whether the reader was ever undocked, and
# how far from the end the transcript was drawn.
WATCH = """() => {
    const holder = document.getElementById("mc-llm-chat-transcript");
    const target = [...holder.querySelectorAll("div")].find((node) => node.mcLlmAnchor);
    const seen = window.__dockSeen = {frames: 0, undocked: 0, far: 0, worst: 0, moved: 0, stop: false};
    const read = () => {
        if (seen.stop) return;
        const gap = target.scrollHeight - target.scrollTop - target.clientHeight;
        seen.frames += 1;
        if (!target.mcLlmAnchor.pinned) seen.undocked += 1;
        if (gap > 2) seen.far += 1;
        seen.worst = Math.max(seen.worst, Math.round(gap));
        // The transcript's own box is never scrolled: it is overflow: hidden.
        if (holder.scrollTop !== 0) seen.moved += 1;
        requestAnimationFrame(step);
    };
    // After the frame is drawn, in a task of its own: what the reader saw.
    const step = () => setTimeout(read, 0);
    requestAnimationFrame(step);
}"""


def main() -> int:
    from playwright.sync_api import sync_playwright

    demo = build()
    port = free_port()
    app, _url, _share = demo.launch(server_name="127.0.0.1", server_port=port,
                                    prevent_thread_lock=True, quiet=True, show_api=False,
                                    share=False)
    bundle = forge_bundle.install(app)
    url = f"http://127.0.0.1:{port}/"
    found: dict = {}
    errors: list = []

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            page = browser.new_page(viewport={"width": 720, "height": 900})
            page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
            page.on("console", lambda message: errors.append(f"console.{message.type}: {message.text}")
                    if message.type == "error" and "Failed to load resource" not in message.text else None)
            page.goto(url)
            page.wait_for_selector('#mc-llm-chat-transcript button[data-testid="bot"]', timeout=30000)
            if bundle == "forge":
                found["forge_bundle_served"] = forge_bundle.served(page)
            page.wait_for_function(
                '[...document.querySelectorAll("#mc-llm-chat-transcript div")].some((n) => n.mcLlmAnchor)',
                timeout=15000)

            def settle(frames: int = 4, ms: int = 0) -> dict:
                page.evaluate(FRAMES, frames)
                if ms:
                    page.wait_for_timeout(ms)
                    page.evaluate(FRAMES, 2)
                return page.evaluate(STATE)

            def add_one() -> None:
                before = page.evaluate(STATE)["messages"]
                page.evaluate('document.getElementById("dock-add").click()')
                page.wait_for_function(
                    f'document.querySelectorAll(\'#mc-llm-chat-transcript [data-testid="bot"]\').length > {before}',
                    timeout=10000)

            found["opened"] = settle(6, 150)

            # The window turned and resized, as a phone turned on its side and
            # back, and a desktop window dragged narrower: the box and every
            # message in it change size at once, which the browser's scroll
            # anchoring answered with a move up the thread.
            found["resized"] = []
            for width, height in ((1300, 560), (480, 900), (1000, 640), (720, 900)):
                page.set_viewport_size({"width": width, "height": height})
                found["resized"].append(settle(6, 200))

            # A message above the view grows with no node added -- a picture
            # arriving, a formula typeset -- and shrinks back.
            page.evaluate("""() => {
                const holder = document.getElementById("mc-llm-chat-transcript");
                holder.querySelectorAll('[data-testid="bot"]')[3].style.paddingBottom = "500px"; }""")
            found["grown_above"] = settle(6, 100)
            page.evaluate("""() => {
                const holder = document.getElementById("mc-llm-chat-transcript");
                holder.querySelectorAll('[data-testid="bot"]')[3].style.paddingBottom = ""; }""")
            found["shrunk_above"] = settle(6, 100)

            # A reply streams in, chunk by chunk, through Gradio's own queue.
            page.evaluate(WATCH)
            before = page.evaluate(STATE)["messages"]
            page.evaluate('document.getElementById("dock-stream").click()')
            page.wait_for_function(
                f'document.querySelectorAll(\'#mc-llm-chat-transcript [data-testid="bot"]\').length > {before}',
                timeout=10000)
            page.wait_for_function(
                '[...document.querySelectorAll(\'#mc-llm-chat-transcript [data-testid="bot"]\')].pop()'
                '.textContent.includes("more more more more more more more more more more")',
                timeout=15000)
            found["streamed"] = settle(6, 150)
            page.evaluate("window.__dockSeen.stop = true")
            found["stream_frames"] = page.evaluate("window.__dockSeen")

            # A wheel turned up that scrolls nothing: with Ctrl, a page zoomed
            # or a touchpad's pinch, which a desktop browser reports and then
            # zooms with (headless Chromium scrolls with it instead, so the
            # event is dispatched here as a desktop browser delivers it); and
            # a plain notch the transcript did not move for.
            page.evaluate("""() => {
                const holder = document.getElementById("mc-llm-chat-transcript");
                const target = [...holder.querySelectorAll("div")].find((node) => node.mcLlmAnchor);
                for (const ctrlKey of [true, false]) {
                    target.dispatchEvent(new WheelEvent("wheel", {deltaY: -300, ctrlKey,
                                                                  bubbles: true, cancelable: true}));
                }
            }""")
            found["ctrl_wheel"] = settle(6, 400)

            # A press on the transcript holds it while the hand is on it; a reply
            # that lands meanwhile is followed once the hand lets go.
            page.mouse.move(*page.evaluate(CENTRE))
            page.mouse.down()
            pressed = time.monotonic()
            add_one()
            found["press_landed_ms"] = round((time.monotonic() - pressed) * 1000)
            found["pressed"] = page.evaluate(STATE)
            page.mouse.up()
            found["let_go"] = settle(6, 450)

            # The reader scrolls up with the wheel: undocked, the browser's
            # anchoring back, Jump to latest shown.
            page.mouse.move(*page.evaluate(CENTRE))
            page.mouse.wheel(0, -900)
            found["read_back"] = settle(6, 450)
            # A reply lands while they read: they stay where they are.
            add_one()
            found["read_on"] = settle(6, 100)
            # The window resized while they read: still reading.
            page.set_viewport_size({"width": 1000, "height": 700})
            found["read_resized"] = settle(6, 200)
            page.set_viewport_size({"width": 720, "height": 900})
            settle(6, 200)

            # Jump to latest: docked again, at the end.
            page.click("#mc-llm-chat-transcript .mc-llm-jump")
            found["jumped"] = settle(6, 100)
            add_one()
            found["after_jump"] = settle(6, 150)
            browser.close()
    finally:
        demo.close()

    def docked(state) -> bool:
        return bool(state) and state["pinned"] is True and state["gap"] <= 2 \
            and state["jump"] is False and state["anchoring"] == "none"

    read = found["read_back"]
    checks = {
        "the thread opens at its newest message, docked, with the browser's anchoring off":
            docked(found["opened"]) and found["opened"]["content"] > found["opened"]["height"] + 600,
        "the window resized and turned leaves it docked at the end": all(map(docked, found["resized"])),
        "the resizes changed the transcript's box":
            len({state["height"] for state in found["resized"]}) >= 3,
        "a message above the view that grows and shrinks leaves it docked at the end":
            docked(found["grown_above"]) and docked(found["shrunk_above"]),
        "a streamed reply keeps it docked, and it ends at the end":
            docked(found["streamed"]) and found["stream_frames"]["undocked"] == 0
            and found["stream_frames"]["frames"] > 10,
        "the transcript's own box is never scrolled while a reply is pending or streams":
            found["stream_frames"]["moved"] == 0,
        "a wheel turned up that scrolls nothing undocks nothing": docked(found["ctrl_wheel"]),
        "a press holds the transcript while the hand is on it":
            found["press_landed_ms"] >= 250 or (found["pressed"]["pinned"] is True
                                                and found["pressed"]["gap"] > 2),
        "and the hand let go, the reply that landed is on screen": docked(found["let_go"]),
        "a wheel turned up undocks, shows Jump to latest and gives the browser its anchoring back":
            read["pinned"] is False and read["gap"] > 300 and read["jump"] is True
            and read["anchoring"] == "auto",
        "a reply that lands while reading moves nothing":
            found["read_on"]["pinned"] is False and abs(found["read_on"]["top"] - read["top"]) <= 2
            and found["read_on"]["jump"] is True,
        "a resize while reading keeps them reading":
            found["read_resized"]["pinned"] is False and found["read_resized"]["jump"] is True
            and found["read_resized"]["gap"] > 2,
        "Jump to latest docks again and the next reply is followed":
            docked(found["jumped"]) and docked(found["after_jump"]),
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
