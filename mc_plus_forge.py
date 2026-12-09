"""Conversation+ in Forge: a snapshot of Txt2Img or Img2Img, and a macro run as Generate runs.

**The snapshot** is the values Generate would be handed now. Forge binds its Generate
button to one Gradio dependency whose inputs are every control of the tab -- the prompt,
the size, the sampler, every script's controls (ImageStitch's switch and gallery among
them) -- in Forge's own order. When LLM Studio is built (after Txt2Img and Img2Img, which
``on_ui_tabs`` always is), :func:`wire` finds that dependency through the Generate button
it saw being made (``on_after_component``) and binds a hidden button of LLM Studio's to
the same inputs, with a token box in front. The Forge Assistant's ⋯ → Snapshot as macro
writes a token and presses it; :func:`captured` hands the values to the snapshot route.
Nothing of the tab is moved or pressed, and no other tab's component is in any outputs
list (Mini Paint NEO's trap: a silent, total failure).

Each value is kept beside what it was the value of -- its control's element id, a
script's title and its place among that script's controls, or its place among Forge's
own -- so a macro still runs after Forge or an extension has added a control or taken one
away: :func:`rebuild` lays the values out for the inputs Generate has now, by element id
where one names a single control on both sides, else by script and place, and a control
the snapshot did not know takes its default. A picture held in a control is never kept:
a macro's pictures come from the conversation.

**The run** is Forge's own: ``modules.txt2img.txt2img`` or ``modules.img2img.img2img``,
on Forge's main thread, under its queue lock and with a task id of the form the browser
gives Generate, so Forge's own progress route (``/internal/progress``) has its live
preview for the job's card -- what ``call_queue.wrap_gradio_gpu_call`` does, without the
wrapper that turns an exception into HTML. The checkpoint and the VAE/TE modules the
snapshot was taken with are given through Forge's own override settings (``Model:``,
``VAE/TE:``), so a macro runs on its model whatever is loaded; the prompt, the size, the
LoRAs (as ``<lora:name:weight>`` tags, one a line at the prompt's end, as this extension
saves them) and the picture -- ImageStitch's reference for a Txt2Img edit, the img2img
input for Img2Img's -- are put in; one picture a run, a new seed each.

Nothing here logs a prompt, a value or a path.
"""

from __future__ import annotations

import inspect
import logging
import re
import secrets
import threading
import time

logger = logging.getLogger("model_chain")

TABS = ("txt2img", "img2img")
GENERATE_IDS = {"txt2img": "txt2img_generate", "img2img": "img2img_generate"}
STITCH_TITLE = "ImageStitch Integrated"
SEED_IDS = {"txt2img": "txt2img_seed", "img2img": "img2img_seed"}
SELECTOR = "$selector"
SKIP = {"$": "skip"}
"""A value the snapshot did not keep: a picture, or anything that is not plain data."""

CAPTURE_TTL = 600.0
MAX_CAPTURES = 8
LORA_TAG = re.compile(r"<lora:([^:<>\n]+?)(?::(-?\d+(?:\.\d+)?))?(?::[^<>\n]*)?>", re.IGNORECASE)

_seen: dict = {}
"""Per tab, the Generate button and the Blocks it was made in."""
_wired: dict = {}
"""Per tab, the inputs Generate is bound to, as found when LLM Studio was built."""
_captures: dict = {}
_lock = threading.Lock()


# -------------------------------------------------------------------- the wiring --


def on_after_component(component, **kwargs) -> None:
    """``script_callbacks.on_after_component``: remember each Generate button."""
    elem_id = kwargs.get("elem_id") or getattr(component, "elem_id", None)
    for tab, wanted in GENERATE_IDS.items():
        if elem_id == wanted:
            try:
                from gradio.context import Context

                root = Context.root_block
            except Exception:
                root = None
            _seen[tab] = {"button": component, "root": root}


def generate_inputs(tab: str) -> list | None:
    """The inputs Forge's Generate on ``tab`` is bound to, or None."""
    seen = _seen.get(tab) or {}
    button, root = seen.get("button"), seen.get("root")
    if button is None or root is None:
        return None
    target = getattr(button, "_id", None)
    try:
        functions = root.fns.values() if isinstance(root.fns, dict) else list(root.fns)
    except Exception:
        return None
    for function in functions:
        targets = getattr(function, "targets", None) or []
        if any(isinstance(item, (tuple, list)) and item and item[0] == target and item[-1] == "click"
               for item in targets):
            inputs = list(getattr(function, "inputs", None) or [])
            if inputs:
                return inputs
    return None


def wire(gr) -> dict:
    """The hidden token box and one capture button a tab, bound to Generate's inputs.

    Called while LLM Studio is built. A tab whose Generate could not be found gets no
    button, and the snapshot of it says so. Every press is handed over
    (``trigger_mode="multiple"``): Gradio 4.40's default drops a press made while the
    last is on its way, and that snapshot would wait for a token that never comes.
    """
    made = {}
    token = gr.Textbox(value="", visible=False, container=False, elem_id="mc-plus-capture-token")
    for tab in TABS:
        inputs = generate_inputs(tab)
        if not inputs:
            logger.info("Model Chain: Conversation+ found no Generate on %s; it cannot be "
                        "snapshotted as a macro", tab)
            continue
        button = gr.Button(f"Snapshot {tab}", visible=False, elem_id=f"mc-plus-capture-{tab}")
        button.click(fn=_capture_for(tab), inputs=[token] + inputs, outputs=[], queue=False,
                     show_progress="hidden", trigger_mode="multiple")
        _wired[tab] = {"inputs": inputs}
        made[tab] = button
    return made


def wired(tab: str) -> bool:
    return bool((_wired.get(tab) or {}).get("inputs"))


def _capture_for(tab: str):
    def capture(token, *values):
        token = str(token or "")[:64]
        if not re.match(r"^[0-9a-f]{16,64}$", token):
            return
        kept = {"tab": tab, "values": [_plain(value) for value in values],
                "descriptors": describe(tab), "at": time.monotonic()}
        with _lock:
            _captures[token] = kept
            for stale in sorted(_captures, key=lambda key: _captures[key]["at"])[:-MAX_CAPTURES]:
                _captures.pop(stale, None)
    return capture


def captured(token: str) -> dict | None:
    """The values a capture button handed over under ``token``, once, while fresh."""
    with _lock:
        found = _captures.pop(str(token or ""), None)
    if found is None or time.monotonic() - found["at"] > CAPTURE_TTL:
        return None
    return found


def _plain(value, depth: int = 0):
    """``value`` as plain data, or :data:`SKIP`: a picture is never kept."""
    if depth > 6:
        return SKIP
    if value is None or isinstance(value, (bool, int, float, str)):
        return value[:20000] if isinstance(value, str) else value
    if isinstance(value, (list, tuple)):
        kept = [_plain(item, depth + 1) for item in list(value)[:256]]
        # A list holding a picture is the picture's control (a gallery, ImageStitch's
        # references): kept whole or not at all, never as a list with holes in it.
        return SKIP if any(_skipped(item) for item in kept) else kept
    if isinstance(value, dict):
        kept = {str(key)[:200]: _plain(item, depth + 1) for key, item in list(value.items())[:256]}
        return SKIP if any(_skipped(item) for item in kept.values()) else kept
    return SKIP


def _skipped(value) -> bool:
    return isinstance(value, dict) and value == SKIP


# ------------------------------------------------------------- what each input is --


def _runner(tab: str):
    try:
        from modules import scripts

        return scripts.scripts_txt2img if tab == "txt2img" else scripts.scripts_img2img
    except Exception:
        return None


def describe(tab: str, inputs: list | None = None) -> list:
    """What each of Generate's inputs is: Forge's own by place, a script's by its title
    and its place among that script's controls."""
    inputs = inputs if inputs is not None else (_wired.get(tab) or {}).get("inputs") or []
    runner = _runner(tab)
    custom = list(getattr(runner, "inputs", None) or []) if runner is not None else []
    start = len(inputs)
    if custom:
        first = custom[0]
        for at, component in enumerate(inputs):
            if component is first:
                start = at
                break
    owners = {}
    for script in list(getattr(runner, "scripts", None) or []) if runner is not None else []:
        begin, end = getattr(script, "args_from", None), getattr(script, "args_to", None)
        if begin is None or end is None:
            continue
        try:
            title = str(script.title())
        except Exception:
            continue
        for offset in range(int(begin), int(end)):
            owners.setdefault(offset, (title, offset - int(begin)))
    found = []
    for at, component in enumerate(inputs):
        descriptor = {"type": type(component).__name__,
                      "elem_id": str(getattr(component, "elem_id", None) or "")[:120],
                      "label": str(getattr(component, "label", None) or "")[:120]}
        if at < start:
            descriptor["fixed"] = at
        else:
            owner = owners.get(at - start)
            if owner is not None:
                descriptor["script"], descriptor["arg"] = owner
            elif at == start:
                descriptor["script"], descriptor["arg"] = SELECTOR, 0
            else:
                descriptor["custom"] = at - start
        found.append(descriptor)
    return found


def _key(descriptor: dict):
    if "script" in descriptor:
        return ("script", descriptor["script"], descriptor["arg"])
    if "fixed" in descriptor:
        return ("fixed", descriptor["fixed"], descriptor["type"])
    return ("custom", descriptor.get("custom"), descriptor["type"])


def _default(component):
    value = getattr(component, "value", None)
    if callable(value):
        return None
    try:
        return component.preprocess(value) if type(component).__name__ in (
            "Dropdown", "Radio", "Slider", "Number", "Checkbox", "CheckboxGroup", "Textbox") else value
    except Exception:
        return value


def rebuild(tab: str, frozen: dict) -> list:
    """The values for the inputs Generate has now, from a snapshot's ``frozen``."""
    inputs = (_wired.get(tab) or {}).get("inputs") or []
    if not inputs:
        raise RuntimeError("Generate on this tab could not be found")
    stored = {}
    by_elem: dict = {}
    for descriptor, value in zip(frozen.get("descriptors") or [], frozen.get("values") or []):
        if not isinstance(descriptor, dict):
            continue
        stored[_key(descriptor)] = (value, str(descriptor.get("elem_id") or ""))
        if descriptor.get("elem_id"):
            by_elem.setdefault(descriptor["elem_id"], []).append(value)
    current = describe(tab, inputs)
    counts: dict = {}
    for descriptor in current:
        if descriptor.get("elem_id"):
            counts[descriptor["elem_id"]] = counts.get(descriptor["elem_id"], 0) + 1
    args = []
    for component, descriptor in zip(inputs, current):
        elem = descriptor.get("elem_id")
        if elem and counts.get(elem) == 1 and len(by_elem.get(elem, [])) == 1:
            # One control by that id on both sides: Forge's own controls all have one,
            # and a control added before it moves its place, never its id.
            value = by_elem[elem][0]
        else:
            value, was = stored.get(_key(descriptor), (SKIP, ""))
            if elem and was and was != elem:
                # The same place held another control then: one Forge has added since.
                value = SKIP
        args.append(_default(component) if _skipped(value) else value)
    return args


# ----------------------------------------------------------------------- reading --


def positions(tab: str) -> dict:
    """Where Forge's own parameters sit among Generate's inputs, read from Forge's own
    functions' signatures: input 0 is the task id, Gradio's request is no input, so
    the parameter at place ``p`` from the third on is input ``p - 1``."""
    try:
        if tab == "txt2img":
            from modules import txt2img as forge

            parameters = inspect.signature(forge.txt2img_create_processing).parameters
        else:
            from modules import img2img as forge

            parameters = inspect.signature(forge.img2img_function).parameters
    except Exception:
        return {}
    found = {}
    for at, (name, parameter) in enumerate(parameters.items()):
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD,
                              inspect.Parameter.KEYWORD_ONLY):
            break
        if at >= 2:
            found[name] = at - 1
    return found


def read(tab: str, values: list, descriptors: list) -> dict:
    """What a snapshot shows the user: the prompt, the size, the LoRAs, ImageStitch."""
    place = positions(tab)

    def value(name, fallback=None):
        at = place.get(name)
        return values[at] if at is not None and 0 <= at < len(values) else fallback

    prompt = str(value("prompt", "") or "")
    loras = [{"name": name.strip(), "weight": float(weight) if weight else 1.0}
             for name, weight in LORA_TAG.findall(prompt)]
    text = LORA_TAG.sub("", prompt)
    text = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    try:
        width, height = int(value("width")), int(value("height"))
        size = {"width": width, "height": height}
    except (TypeError, ValueError):
        size = None
    stitch = False
    for descriptor, held in zip(descriptors, values):
        if descriptor.get("script") == STITCH_TITLE and descriptor.get("arg") == 0:
            stitch = bool(held) and held != SKIP
    return {"prompt": text, "loras": loras, "size": size, "stitch": stitch}


def model_now() -> dict:
    """The checkpoint and modules Forge runs now, and which family it is."""
    found = {"checkpoint": "", "modules": [], "family": "", "label": ""}
    try:
        from modules import shared

        found["checkpoint"] = str(getattr(shared.opts, "sd_model_checkpoint", "") or "")
        modules = getattr(shared.opts, "forge_additional_modules", None) or []
        found["modules"] = [str(item) for item in modules] if isinstance(modules, (list, tuple)) else []
    except Exception:
        pass
    try:
        import mc_arch

        arch = mc_arch.detect_loaded()
        found["family"] = getattr(arch, "key", "") or ""
        found["label"] = getattr(arch, "label", "") or getattr(arch, "name", "") or ""
    except Exception:
        logger.debug("Model Chain: the loaded checkpoint's architecture could not be read",
                     exc_info=True)
    return found


# ----------------------------------------------------------------------- running --


class _Request:
    """What Forge reads of Gradio's request: who is generating."""

    username = None
    client = None
    headers: dict = {}


def task_id() -> str:
    """A task id of the form the browser gives Generate, so Forge's progress route
    knows it (``progress.add_task_to_queue``)."""
    return "task(plus-" + secrets.token_hex(8) + ")"


def lora_tags(loras: list) -> str:
    return "\n".join(f"<lora:{item['name']}:{float(item['weight']):g}>" for item in loras or [])


def prepared(tab: str, frozen: dict, *, prompt: str, size: dict | None, loras: list,
             picture=None, checkpoint: str = "", modules: list | None = None) -> list:
    """Generate's values for one run: the snapshot's, with the run's own put in."""
    args = rebuild(tab, frozen)
    place = positions(tab)
    descriptors = describe(tab)

    def put(name, value):
        at = place.get(name)
        if at is not None and 0 <= at < len(args):
            args[at] = value

    words = str(prompt or "").strip()
    tags = lora_tags(loras)
    put("prompt", words + ("\n" + tags if tags else ""))
    put("n_iter", 1)
    put("batch_size", 1)
    if size:
        put("width", int(size["width"]))
        put("height", int(size["height"]))
    overrides = [item for item in (args[place["override_settings_texts"]]
                                   if place.get("override_settings_texts") is not None else []) or []
                 if isinstance(item, str) and not item.split(":", 1)[0].strip() in ("Model", "VAE/TE")]
    if checkpoint:
        overrides.append(f"Model: {checkpoint}")
    if modules is not None:
        overrides.append(f"VAE/TE: {list(modules)!r}")
    put("override_settings_texts", overrides)
    for at, descriptor in enumerate(descriptors):
        if descriptor.get("elem_id") == SEED_IDS.get(tab):
            args[at] = -1
        if descriptor.get("script") == STITCH_TITLE and tab == "txt2img":
            if descriptor.get("arg") == 0:
                args[at] = picture is not None
            elif descriptor.get("arg") == 1:
                args[at] = [(picture, None)] if picture is not None else []
    if tab == "img2img":
        put("mode", 0)
        put("init_img", picture)
        put("selected_scale_tab", 0)
    return args


class Stopped(RuntimeError):
    """The job was stopped before Forge began it."""


def run(tab: str, args: list, id_task: str, stop=None) -> list:
    """Generate on ``tab`` with ``args``, as the button would. Returns the pictures.

    ``stop`` (anything with ``is_set()``) is asked once Forge's queue is ours: a job
    stopped while it waited behind somebody's Generate is never begun. Raises with
    Forge's own sentence when the run failed.
    """
    from modules import call_queue, progress, shared
    from modules_forge import main_thread

    if tab == "txt2img":
        from modules import txt2img as forge

        function = forge.txt2img
    else:
        from modules import img2img as forge

        function = forge.img2img
    progress.add_task_to_queue(id_task)
    result = None
    with call_queue.queue_lock:
        if stop is not None and stop.is_set():
            # Forge forgets a waiting task only when it starts: started and finished
            # at once, under the lock, it leaves nothing listed as waiting.
            progress.start_task(id_task)
            progress.finish_task(id_task)
            raise Stopped("Stopped before Forge began it.")
        shared.state.begin(job=id_task)
        progress.start_task(id_task)
        try:
            # A stop that came between the question above and the job's name being
            # Forge's: :func:`interrupt` could not have known it was ours.
            if stop is not None and stop.is_set():
                shared.state.interrupt()
            result = function(id_task, _Request(), *args[1:])
            progress.record_results(id_task, result)
        finally:
            progress.finish_task(id_task)
            shared.state.end()
            # What ``call_queue.wrap_gradio_call`` puts back after Generate: an
            # interrupted run would otherwise leave the next one interrupted too.
            _settled(shared.state)
    if result is None:
        said = getattr(main_thread, "last_exception", None)
        raise RuntimeError(str(said or "Forge did not finish the picture."))
    gallery = result[0] if isinstance(result, (list, tuple)) and result else None
    images = gallery.get("value") if isinstance(gallery, dict) else None
    pictures = [image for image in (images or []) if hasattr(image, "size")]
    if not pictures:
        if getattr(shared.opts, "do_not_show_images", False):
            raise RuntimeError("Forge's setting Do not show any images in gallery is on, "
                               "so the picture never came back.")
        raise RuntimeError("Forge finished without a picture.")
    return pictures[:1]


def _settled(state) -> None:
    for name, value in (("skipped", False), ("interrupted", False),
                        ("stopping_generation", False), ("job_count", 0), ("job", "")):
        try:
            setattr(state, name, value)
        except Exception:
            pass


def interrupt(task: str = "") -> bool:
    """Stop the run Forge is making, as its Interrupt does -- only when it is ``task``:
    a macro stopped while somebody's own Generate runs never stops theirs."""
    try:
        from modules import shared

        if not task or str(getattr(shared.state, "job", "") or "") != task:
            return False
        shared.state.interrupt()
        return True
    except Exception:
        logger.debug("Model Chain: Forge's run could not be interrupted", exc_info=True)
        return False
