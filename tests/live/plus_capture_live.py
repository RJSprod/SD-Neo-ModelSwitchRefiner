"""Snapshot as macro's capture on a real Gradio 4.40 page.

Conversation+ takes a snapshot of Txt2Img or Img2Img by binding a hidden button of LLM
Studio's to the very inputs Forge binds Generate to (``mc_plus_forge.wire``), and the
Forge Assistant's ⋯ → Snapshot as macro writes a token into a hidden box and presses that
button (``captureForge`` in ``javascript/forge_assistant_plus.js``). The unit tests stand
in for Gradio's dependency graph; only a real Gradio says that a dependency made in one
Blocks takes another Blocks' components as its inputs once both are rendered into the
page, that the box and the button are on the page while another tab is on screen, that
what a press hands over is what the page shows, that a second press made while the first
is on its way is handed over too, and that Generate is neither run nor disturbed.

So this builds the page as Forge Neo does (``modules/ui.py``, ``modules/scripts.py``):
Txt2Img in a Blocks of its own, every component announced to the ``after_component``
callback as Forge's patched ``Component.__init__`` announces it, its Generate bound with a
script of its own to a dummy box, the prompt, sliders, a checkbox and a picture -- by a
function that is ``modules.txt2img.txt2img`` inside wrappers made with ``functools.wraps``,
as Forge's ``wrap_gradio_gpu_call`` keeps it, and after another extension's event bound
to the same click with more inputs, as on the user's Forge on 2026-12-09, so only the
function says which event is Generate's (``mc_plus_forge.choose``); Img2Img
in another, its Generate bound to nothing; then LLM Studio's Blocks with
:func:`mc_plus_panel.wire_capture`; then the page, each Blocks rendered in a tab. In
Chromium it types a prompt, moves a slider, ticks a box, puts a picture in and calls
``forgeAssistant.plus.snapshot('txt2img')`` with the pop-over and the store stood in for;
the values arrive in this process under the token the page wrote.

It needs Gradio 4.40.0 and Playwright, so ``tests/test_plus_capture_live.py`` runs it in
the interpreter ``MC_GRADIO_PYTHON`` names and skips without one. Run by hand::

    <venv>/bin/python tests/live/plus_capture_live.py

It prints one JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import functools
import json
import re
import logging
import sys
import tempfile
import time
import traceback
from pathlib import Path

import forge_bundle
from settings_manager_live import free_port, launch_browser

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PROMPT = "a lighthouse at dusk, waves\n<lora:fluffy:0.7>"
GENERATE_JS = "(...args) => { args[0] = 'task(live)'; return args; }"

# Forge's script.js, as far as the page script leans on it (gradioApp, updateInput), and
# the Forge Assistant's store and the pop-over stood in for: the store records what it
# is asked and never answers, so the snapshot waits as it would for the server.
HEAD = """
<script>
window.gradioApp = function () {
    const app = document.getElementsByTagName("gradio-app")[0];
    return app && app.shadowRoot ? app.shadowRoot : (app || document);
};
function updateInput(target) {
    let e = new Event("input", {bubbles: true});
    Object.defineProperty(e, "target", {value: target});
    target.dispatchEvent(e);
}
window.__asked = [];
window.forgeAssistant = {store() { return {request(path, settings) {
    window.__asked.push({path, body: settings && settings.body ? JSON.parse(settings.body) : null});
    return new Promise(() => {});
}}; }};
window.mcSheet = {open(spec) {
    const root = document.createElement("div");
    root.className = "live-sheet live-sheet-" + spec.name;
    const start = document.createElement("div"), body = document.createElement("div");
    const end = document.createElement("div"), message = document.createElement("p");
    message.className = "live-sheet-message";
    root.append(start, body, message, end);
    document.body.appendChild(root);
    const sheet = {spec, body, start, end, closed: false,
        say(text, kind) { message.textContent = text; message.setAttribute("data-kind", kind || ""); },
        request(reason) { sheet.close(reason); },
        ask() { return Promise.resolve("keep"); },
        close() { sheet.closed = true; root.remove(); }};
    return sheet;
}};
</script>
"""


def install_assets():
    """Forge's way (modules/ui_gradio_extensions.py): the script before </head>."""
    import gradio.routes

    script = ROOT / "javascript" / "forge_assistant_plus.js"
    head = HEAD + f'<script type="text/javascript" src="file={script}"></script>\n'
    original = gradio.routes.templates.TemplateResponse

    def template_response(*args, **kwargs):
        res = original(*args, **kwargs)
        res.body = res.body.replace(b"</head>", f"{head}</head>".encode("utf8"))
        res.init_headers()
        return res

    gradio.routes.templates.TemplateResponse = template_response


def forge_callbacks(gr, after_component):
    """Forge's patched ``Component.__init__`` (modules/scripts.py, ``IOComponent_init``):
    every component is announced, with its constructor's keywords, once it is made."""
    original = gr.components.Component.__init__

    def announced(self, *args, **kwargs):
        original(self, *args, **kwargs)
        after_component(self, **kwargs)

    gr.components.Component.__init__ = announced


def build(gr, calls):
    import mc_plus_panel

    with gr.Blocks(analytics_enabled=False) as txt2img:
        with gr.Row():
            with gr.Column(elem_id="txt2img_settings"):
                prompt = gr.Textbox(label="Prompt", elem_id="txt2img_prompt", lines=3)
                negative = gr.Textbox(label="Negative Prompt", elem_id="txt2img_neg_prompt", lines=2)
                steps = gr.Slider(minimum=1, maximum=150, step=1, value=20, label="Sampling Steps",
                                  elem_id="txt2img_steps")
                width = gr.Slider(minimum=64, maximum=4096, step=16, value=1024, label="Width",
                                  elem_id="txt2img_width")
                seed = gr.Number(label="Seed", value=-1, precision=0, elem_id="txt2img_seed")
                stitch = gr.Checkbox(label="ImageStitch", value=False, elem_id="live_stitch")
                picture = gr.Image(type="pil", label="Reference", elem_id="live_picture", height=160)
            with gr.Column(elem_id="txt2img_results"):
                generate = gr.Button("Generate", elem_id="txt2img_generate", variant="primary")
                result = gr.Textbox(label="Result", elem_id="live_result")
        dummy = gr.Textbox(visible=False)
        inputs = [dummy, prompt, negative, steps, width, seed, stitch, picture]

        def forge_txt2img(*values):
            calls["generate"].append(values)
            return f"generated {values[3]}"

        # Forge's own function, as modules.txt2img names it (the name ``txt2img`` is this
        # page's Blocks here).
        forge_txt2img.__module__ = "modules.txt2img"
        forge_txt2img.__name__ = forge_txt2img.__qualname__ = "txt2img"
        # As Forge's wrap_gradio_gpu_call keeps it: wrappers that keep its name.
        run = functools.wraps(forge_txt2img)(functools.wraps(forge_txt2img)(
            lambda *values: forge_txt2img(*values)))

        def extension_hook(*values):
            calls["extension"].append(len(values))

        # Another extension's event on Generate's click, bound before Forge's own: more
        # inputs than Generate's, the prompt among them, so its shape cannot tell them apart.
        generate.click(fn=extension_hook, inputs=[prompt, negative, steps, width, seed, stitch, picture,
                                                  result, dummy], outputs=[], show_progress=False)
        # As Forge binds it: Enter in the prompt and Generate, the same inputs, Generate's
        # script putting the task id in place of the dummy's value.
        args = dict(fn=run, js=GENERATE_JS, inputs=inputs, outputs=[result], show_progress=False)
        prompt.submit(**args)
        generate.click(**args)

    with gr.Blocks(analytics_enabled=False) as img2img:
        gr.Textbox(label="Prompt", elem_id="img2img_prompt")
        # A Generate bound to nothing: one an extension has changed, as far as the
        # capture can tell.
        gr.Button("Generate", elem_id="img2img_generate", variant="primary")

    with gr.Blocks(analytics_enabled=False) as studio:
        gr.HTML("<p>LLM Studio</p>")
        made = mc_plus_panel.wire_capture(gr)

    with gr.Blocks(analytics_enabled=False) as demo:
        with gr.Tabs(elem_id="tabs"):
            for interface, label, ifid in ((txt2img, "Txt2img", "txt2img"), (img2img, "Img2img", "img2img"),
                                           (studio, "LLM Studio", "llm_studio")):
                with gr.TabItem(label, id=ifid, elem_id=f"tab_{ifid}"):
                    interface.render()
    return demo, inputs, made


def a_picture(folder: Path) -> Path:
    from PIL import Image

    path = folder / "reference.png"
    Image.new("RGB", (48, 32), (200, 120, 40)).save(path)
    return path


def wait_for(page, check, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = check()
        if found:
            return found
        page.wait_for_timeout(100)
    return check()


def main() -> int:  # noqa: C901 -- one walk through the capture, in order
    from playwright.sync_api import sync_playwright

    import gradio as gr
    import mc_plus_forge

    calls = {"generate": [], "extension": []}
    said = []

    class Lines(logging.Handler):
        def emit(self, record):
            # The extension's logger heads every line "Model Chain: " or, in Forge's own
            # format, "Model Chain [time]: ".
            said.append(re.sub(r"^Model Chain(?: \[[^\]]*\])?: ", "", record.getMessage()))

    logging.getLogger("model_chain").addHandler(Lines())
    logging.getLogger("model_chain").setLevel(logging.INFO)
    forge_callbacks(gr, mc_plus_forge.on_after_component)
    install_assets()
    demo, inputs, made = build(gr, calls)
    checks: dict = {}
    found: dict = {}
    errors: list = []
    checks["Txt2Img's Generate was found and a capture made for it"] = mc_plus_forge.wired("txt2img") \
        and list(made) == ["txt2img"]
    found["said"] = said[:]
    checks["the log says what else Generate runs and which one a snapshot reads"] = (
        "Conversation+: txt2img's Generate runs 1 other event(s) too (__main__.build.<locals>."
        "extension_hook); a snapshot reads Forge's own, 8 values") in said
    checks["Img2Img's Generate, bound to nothing, has no capture"] = not mc_plus_forge.wired("img2img")
    if "txt2img" not in made:
        print(json.dumps({"checks": checks, "found": found, "errors": errors}, indent=1))
        return 1
    capture = next(fn for fn in demo.fns.values()
                   if any(target[0] == made["txt2img"]._id for target in fn.targets))
    held = {"slow": 0.0, "pressed": []}
    handed = capture.fn

    def slowed(*values):
        held["pressed"].append(str(values[0])[:4])
        if held["slow"]:
            time.sleep(held["slow"])
        return handed(*values)

    capture.fn = slowed
    checks["the capture takes Generate's own inputs after its token"] = (
        len(capture.inputs) == len(inputs) + 1 and all(a is b for a, b in zip(capture.inputs[1:], inputs))
        and capture.inputs[0].elem_id == "mc-plus-capture-token")
    checks["the capture has no outputs, no queue, and hands over every press"] = (
        list(capture.outputs) == [] and capture.queue is False and capture.trigger_mode == "multiple")

    port = free_port()
    app, _url, _share = demo.queue().launch(server_name="127.0.0.1", server_port=port,
                                            prevent_thread_lock=True, quiet=True,
                                            show_api=False, share=False,
                                            allowed_paths=[str(ROOT)])
    bundle = forge_bundle.install(app)
    folder = Path(tempfile.mkdtemp(prefix="mc-plus-capture-"))
    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{port}/")
            page.wait_for_selector("#txt2img_prompt textarea")
            page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.plus)")
            if bundle == "forge":
                checks["Forge's patched Gradio bundle is the page's"] = forge_bundle.served(page)

            placed = page.evaluate("""() => {
                const shown = (node) => !!node && node.getClientRects().length > 0;
                const box = document.getElementById('mc-plus-capture-token');
                const press = document.getElementById('mc-plus-capture-txt2img');
                return {box: !!box, press: !!press,
                        inStudio: !!(press && press.closest('#tab_llm_studio'))
                            && !!(box && box.closest('#tab_llm_studio')),
                        hidden: !shown(box) && !shown(press),
                        img2img: !!document.getElementById('mc-plus-capture-img2img'),
                        onScreen: shown(document.getElementById('txt2img_prompt'))};
            }""")
            found["placed"] = placed
            checks["the box and the button are on the page, hidden, in LLM Studio's tab"] = (
                placed["box"] and placed["press"] and placed["inStudio"] and placed["hidden"]
                and placed["onScreen"])
            checks["no capture for Img2Img on the page"] = not placed["img2img"]

            page.fill("#txt2img_prompt textarea", PROMPT)
            page.fill("#txt2img_steps input[type=number]", "31")
            page.press("#txt2img_steps input[type=number]", "Tab")
            page.click("#live_stitch input[type=checkbox]")
            page.set_input_files("#live_picture input[type=file]", str(a_picture(folder)))
            page.wait_for_selector("#live_picture img", timeout=15000)
            page.wait_for_timeout(400)

            page.evaluate("() => { forgeAssistant.plus.snapshot('txt2img'); }")
            page.wait_for_function("window.__asked.length >= 1", timeout=5000)
            asked = page.evaluate("window.__asked[0]")
            found["asked"] = {"path": asked["path"], "source": asked["body"]["source"],
                              "token": len(asked["body"]["token"])}
            token = asked["body"]["token"]
            checks["the page asks the snapshot route with the token it wrote"] = (
                asked["path"] == "/plus/snapshot" and asked["body"]["source"] == "txt2img"
                and len(token) == 32)
            captured = wait_for(page, lambda: mc_plus_forge.captured(token))
            checks["the values arrive under the page's token"] = captured is not None
            if captured is not None:
                values = captured["values"]
                found["values"] = [value if not isinstance(value, str) else value[:40] for value in values]
                found["elem_ids"] = [descriptor["elem_id"] for descriptor in captured["descriptors"]]
                checks["what was handed over is what the page shows"] = (
                    captured["tab"] == "txt2img" and len(values) == len(inputs)
                    and values[1] == PROMPT and values[2] == "" and values[3] == 31
                    and values[4] == 1024 and values[5] == -1 and values[6] is True)
                checks["the picture is never kept"] = values[7] == mc_plus_forge.SKIP
                checks["each value is kept beside its control's id"] = found["elem_ids"] == [
                    "", "txt2img_prompt", "txt2img_neg_prompt", "txt2img_steps", "txt2img_width",
                    "txt2img_seed", "live_stitch", "live_picture"]
                rebuilt = mc_plus_forge.rebuild("txt2img", captured)
                checks["a rebuild lays the values out again, the picture at its default"] = (
                    rebuilt[:7] == values[:7] and rebuilt[7] is None)
            checks["the capture runs nothing of Generate's and changes nothing on the page"] = (
                calls["generate"] == [] and page.input_value("#live_result textarea") == "")
            checks["a value is handed over once"] = mc_plus_forge.captured(token) is None

            # A second press while the first is on its way: Gradio 4.40's default would drop it.
            # Gradio reads a press's values after an await, so the second token is written
            # only once the first press has been read and sent.
            held["slow"] = 0.6
            page.evaluate("""async () => {
                const box = document.querySelector('#mc-plus-capture-token textarea');
                const press = document.getElementById('mc-plus-capture-txt2img');
                const pause = (ms) => new Promise((done) => setTimeout(done, ms));
                box.value = 'a'.repeat(32); updateInput(box); await pause(40); press.click();
                await pause(150);
                box.value = 'b'.repeat(32); updateInput(box); await pause(40); press.click();
            }""")
            first = wait_for(page, lambda: mc_plus_forge._captures.get("a" * 32), 6.0)
            second = wait_for(page, lambda: mc_plus_forge._captures.get("b" * 32), 6.0)
            held["slow"] = 0.0
            found["pressed"] = held["pressed"]
            checks["a press made while the last is on its way is handed over too"] = (
                first is not None and second is not None)
            mc_plus_forge.captured("a" * 32)
            mc_plus_forge.captured("b" * 32)

            page.click("#txt2img_generate")
            page.wait_for_function(
                "document.querySelector('#live_result textarea').value.startsWith('generated')", timeout=10000)
            ran = calls["generate"][0] if calls["generate"] else ()
            checks["Generate still runs, with its own script and the page's values"] = (
                len(calls["generate"]) == 1 and ran[0] == "task(live)" and ran[1] == PROMPT and ran[3] == 31)
            page.wait_for_timeout(300)
            checks["the other extension's event on Generate runs as it did"] = calls["extension"] == [9]
            checks["Generate hands nothing to the capture"] = not mc_plus_forge._captures

            page.evaluate("() => { forgeAssistant.plus.snapshot('img2img'); }")
            # The Txt2Img snapshot's sheet is still open, waiting on the store: the last is Img2Img's.
            last = "[...document.querySelectorAll('.live-sheet-message')].pop()"
            page.wait_for_function(f"({last} || {{}}).textContent", timeout=5000)
            said = page.evaluate(f"{last}.textContent")
            found["img2img"] = said
            checks["Img2Img's snapshot is refused on the sheet without asking"] = (
                said.startswith("Conversation+'s capture of Img2Img is not on this page.")
                and page.evaluate("window.__asked.filter((a) => a.body.source === 'img2img').length") == 0)
            browser.close()
    except Exception:
        errors.append(traceback.format_exc(limit=6))
        checks["the walk finished"] = False
    finally:
        for path in sorted(folder.glob("*")):
            path.unlink()
        folder.rmdir()
    checks["no page error"] = not errors
    print(json.dumps({"checks": checks, "found": found, "errors": errors[:5]}, indent=1, default=str))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
