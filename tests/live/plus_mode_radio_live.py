"""The page's own switch to Conversation+, on a real Gradio 4.40 page.

Run by ``tests/test_plus_mode_radio_live.py`` in the interpreter ``MC_GRADIO_PYTHON``
names. ``window.mcPlus.attach`` (``javascript/forge_assistant_plus.js``, docs/28 §63)
opens LLM Studio's tab and, when its workspace is not Conversation+, presses
Conversation+ on the workspace list itself: ``chooseRoomMode`` clicks the list's
``plus`` choice, and Gradio's own ``.change`` does the rest. That list is one Radio in a
sheet LLM Studio keeps hidden (``mc_llm_studio``: ``gr.Column(visible=False)``), so the
page presses a control nobody can see. The page checks of ``attach`` stand a radio of
their own in for Gradio's; this asks Gradio's.

The page is built as LLM Studio builds its workspaces -- the list in its hidden sheet
with ``mc_llm_studio``'s own choices (read from its source), each workspace a column,
Conversation+'s holding the room ``mc_plus_panel`` builds -- and the press is
``chooseRoomMode`` as the page script has it (read from its source and run on the
page). It checks that the press is made and Gradio runs the list's change with
Conversation+, that Conversation+'s workspace shows and the room is on screen as the
room's own IntersectionObserver judges it, and that the sheet stays shut. Prints one
JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import forge_bundle
from llm_studio_conversation_live import free_port, launch_browser

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import gradio as gr  # noqa: E402

import mc_llm_ui as ui  # noqa: E402
import mc_plus_panel  # noqa: E402

SCRIPT = ROOT / "javascript" / "forge_assistant_plus.js"
STUDIO = ROOT / "mc_llm_studio.py"
START = "chat"


def studio_modes() -> tuple:
    """``mc_llm_studio.MODES`` as written, without importing LLM Studio and its host."""
    tree = ast.parse(STUDIO.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "MODES" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("mc_llm_studio.py names no MODES")


def page_press() -> tuple:
    """The page script's list id, its room id and ``chooseRoomMode`` as it is written."""
    text = SCRIPT.read_text(encoding="utf-8")
    radio = re.search(r'const MODE_RADIO = "([^"]+)";', text)
    room = re.search(r'const ROOM_ID = "([^"]+)";', text)
    body = re.search(r"\n(    function chooseRoomMode\(\) \{\n.*?\n    \})\n", text, re.S)
    if not (radio and room and body):
        raise RuntimeError("forge_assistant_plus.js has no MODE_RADIO, ROOM_ID or chooseRoomMode")
    return radio.group(1), room.group(1), body.group(1)


heard: list = []


def build(modes: tuple):
    values = [value for _, value in modes]

    def switch(chosen):
        heard.append(chosen)
        return [gr.update(visible=(chosen == value)) for value in values]

    with gr.Blocks() as demo:
        # As mc_llm_studio builds the chooser: one Radio in a sheet that is hidden
        # until the menu opens it.
        with gr.Column(visible=False, elem_id=ui.ident("mode", "sheet"),
                       elem_classes=ui.classes("sheet", "sheet-shell")):
            gr.Markdown("#### Workspace")
            mode = gr.Radio(label=None, show_label=False, choices=list(modes), value=START,
                            container=False, elem_id=ui.ident("mode"), elem_classes=ui.classes("modes"))
        views = []
        for _, value in modes:
            with gr.Column(visible=(value == START), elem_id=ui.ident("view", value),
                           elem_classes=ui.classes("mode-view")) as view:
                if value == "plus":
                    mc_plus_panel.build()
                else:
                    gr.HTML(f"<p>{value}</p>")
            views.append(view)
        mode.change(fn=switch, inputs=[mode], outputs=views, queue=False)
    return demo


DISPLAY = "(id) => { const node = document.getElementById(id); return node ? getComputedStyle(node).display : null; }"


def main() -> int:
    from playwright.sync_api import sync_playwright

    modes = studio_modes()
    radio, room, press = page_press()
    demo = build(modes)
    port = free_port()
    app, _url, _share = demo.launch(server_name="127.0.0.1", server_port=port,
                                    prevent_thread_lock=True, quiet=True, show_api=False, share=False)
    bundle = forge_bundle.install(app)
    found: dict = {"bundle": bundle, "radio": radio, "room": room}
    errors: list = []
    sheet = ui.ident("mode", "sheet")
    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            page = browser.new_page(viewport={"width": 1000, "height": 800})
            page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
            page.goto(f"http://127.0.0.1:{port}/")
            page.wait_for_selector(f"#{radio} input[type=radio]", state="attached", timeout=30000)
            if bundle == "forge":
                found["forge_bundle_served"] = forge_bundle.served(page)
            found["choices"] = page.evaluate(
                "(id) => [...document.querySelectorAll('#' + id + ' input[type=radio]')].map((i) => i.value)", radio)
            found["sheet_before"] = page.evaluate(DISPLAY, sheet)
            found["plus_before"] = page.evaluate(DISPLAY, ui.ident("view", "plus"))
            # What the room itself goes by to know it is on screen (Plus.watchShown).
            page.evaluate("""(id) => {
                window.roomSeen = [];
                const watch = new IntersectionObserver((entries) => {
                    entries.forEach((entry) => window.roomSeen.push(entry.isIntersecting));
                });
                watch.observe(document.getElementById(id));
            }""", room)
            found["pressed"] = page.evaluate(
                "([radio, body]) => new Function('MODE_RADIO', body + '\\nreturn chooseRoomMode();')(radio)",
                [radio, press])
            try:
                page.wait_for_function(
                    "(id) => { const n = document.getElementById(id); return !!n && getComputedStyle(n).display !== 'none'; }",
                    arg=ui.ident("view", "plus"), timeout=15000)
                page.wait_for_function("() => window.roomSeen.length && window.roomSeen[window.roomSeen.length - 1]",
                                       timeout=5000)
            except Exception as error:  # the checks below say what did not happen
                errors.append(f"wait: {type(error).__name__}")
            found["heard"] = list(heard)
            found["checked"] = page.evaluate(
                "(id) => { const i = document.querySelector('#' + id + ' input[type=radio]:checked'); "
                "return i ? i.value : null; }", radio)
            found["views"] = {value: page.evaluate(DISPLAY, ui.ident("view", value)) for _, value in modes}
            found["room_seen"] = page.evaluate("() => window.roomSeen.slice()")
            found["sheet_after"] = page.evaluate(DISPLAY, sheet)
            browser.close()
    finally:
        demo.close()

    values = [value for _, value in modes]
    views = found.get("views") or {}
    checks = {
        "the page script looks for the room Conversation+'s workspace holds": room == mc_plus_panel.ROOM_ID,
        "the page script presses the list LLM Studio builds": radio == ui.ident("mode"),
        "the list on the page holds LLM Studio's workspaces, Conversation+ among them":
            found.get("choices") == values and "plus" in values,
        "the list's sheet is hidden, as LLM Studio draws it": found.get("sheet_before") == "none",
        "Conversation+'s workspace is hidden before the press": found.get("plus_before") == "none",
        "chooseRoomMode finds Conversation+ on the list and presses it": found.get("pressed") is True,
        "Gradio runs the list's change, once, with Conversation+": found.get("heard") == ["plus"],
        "the list reads Conversation+": found.get("checked") == "plus",
        "Conversation+'s workspace shows and no other": views.get("plus") not in (None, "none")
            and all(display == "none" for value, display in views.items() if value != "plus"),
        "the room is on screen as the room's own observer judges it":
            bool(found.get("room_seen")) and found["room_seen"][-1] is True,
        "the sheet stays shut": found.get("sheet_after") == "none",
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
