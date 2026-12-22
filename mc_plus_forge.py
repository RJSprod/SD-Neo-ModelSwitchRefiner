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

**Which event is Generate's.** A button's click can run several events: Forge's own,
and any an extension bound to the same button (on the user's Forge on 2026-12-09, one
with a handful of inputs came first, the snapshot took its values for Generate's, and
every run failed laying them out). So :func:`choose` takes Forge's own -- the event whose
function, unwrapped, is ``modules.txt2img.txt2img`` (``modules.img2img.img2img``), as
Forge's ``wrap_gradio_gpu_call`` keeps it -- else the one laid out as Forge's function
reads its inputs (:func:`shaped`), and :func:`covers` refuses a snapshot that does not
hold Generate's own values, so one taken before is asked to be taken again instead of
running at defaults.

Each value is kept beside what it was the value of -- its control's element id, a
script's title and its place among that script's controls, or its place among Forge's
own -- so a macro still runs after Forge or an extension has added a control or taken one
away: :func:`rebuild` lays the values out for the inputs Generate has now, by element id
where one names a single control on both sides, else by script and place, and a control
the snapshot did not know takes its default. A picture held in a control is never kept:
a macro's pictures come from the conversation.

**What PNG Info would show.** :func:`sheet_of` names the values as Forge's infotext
names them -- through Forge's own paste fields, what Send to txt2img writes into each
control -- so a macro shows its settings as PNG Info shows an image's, and the model may
be let change some of them by those names (``steps``, ``cfg_scale``, ``sampler``). The
settings Forge writes into infotext from its Settings page (Clip skip, RNG, MOSS-Image's
Skip Layer Guidance, every option with an infotext name) are not Generate's inputs, so a
snapshot keeps them too (:func:`options_now`) and a run hands them to Forge as override
settings, as a pasted infotext's would be: a macro runs at the settings it was taken
with, whatever the Settings page says later.

**An edit model's reference setting.** Forge Neo uses ImageStitch's picture -- and, on
Img2Img, the input picture -- as an edit's reference only while the model's own setting
on the Settings page says so: MOSS-Image's ``[Moss-Image] Reference Method``
(``moss_do_reference``: Disable, ai-toolkit or Moss-Image-Edit, and Forge loads MOSS's
vision tower only while it is not Disable) and Krea 2's ``[Krea2] Enable Reference``
(``krea2_do_reference``); ``Maximum Side Length for Reference Images``
(``reference_max_side``) sizes the picture. None has an infotext name, so none was kept,
and a MOSS-Image edit through ImageStitch ran without its picture whenever the Settings
page said Disable (2026-12-10: "I want to make sure we support MOSS edit"). A snapshot
keeps the ones the host registers (:func:`references_now`), shows them in its sheet by
their Settings labels, and refuses an ImageStitch snapshot whose model would not read the
picture (:func:`reference_refusal`); a run hands them to Forge as that run's own override
settings (:func:`before_process`, from the card turns script), which Forge applies before
it loads the model and puts back after it, as it does for every override.

**The run** is Forge's own: ``modules.txt2img.txt2img`` or ``modules.img2img.img2img``,
on Forge's main thread, under its queue lock and with a task id of the form the browser
gives Generate, so Forge's own progress route (``/internal/progress``) has its live
preview for the job's card -- what ``call_queue.wrap_gradio_gpu_call`` does, without the
wrapper that turns an exception into HTML. The checkpoint and the VAE/TE modules the
snapshot was taken with are given through Forge's own override settings (``Model:``,
``VAE/TE:``), so a macro runs on its model whatever is loaded; the prompt, the size, the
LoRAs (as ``<lora:name:weight>`` tags, one a line at the prompt's end, as this extension
saves them) and the picture -- ImageStitch's reference for a Txt2Img edit, the img2img
input for Img2Img's -- are put in, with the run's Batch size and count from the thread's bar,
and the seed Conversation+ chose for the run (``mc_plus_jobs._seed_for``): a new one each
run unless the call or the macro fixes one. The size is one Forge's Width and Height
sliders take (:func:`size_limits`, ``mc_plus_size``).

**Literals.** A macro's own Positive Literal goes in front of the prompt the model wrote
and its Negative Literal after it, each exactly as written: on Txt2Img in the places of
its two Literal Prompt boxes, which the Krea Creative hook puts round the prompt for any
model, out of every language model's reach; on Img2Img, which has no such boxes, round
the prompt itself. A snapshot starts them from what the boxes held, and a
``__wildcard__`` standing on its own in the tab's prompt goes to the Negative Literal
(:func:`take_wildcards`), so the wildcard extension still expands it at every run.

Nothing here logs a prompt, a value or a path.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import secrets
import threading
import time
import weakref

import mc_moss_ref

logger = logging.getLogger("model_chain")

TABS = ("txt2img", "img2img")
GENERATE_IDS = {"txt2img": "txt2img_generate", "img2img": "img2img_generate"}
FORGE_FUNCTIONS = {"txt2img": ("modules.txt2img", "txt2img"), "img2img": ("modules.img2img", "img2img")}
"""The function Forge's own Generate event runs on each tab, unwrapped: its module and name."""
STITCH_TITLE = "ImageStitch Integrated"
SEED_IDS = {"txt2img": "txt2img_seed", "img2img": "img2img_seed"}
SELECTOR = "$selector"
SKIP = {"$": "skip"}
"""A value the snapshot did not keep: a picture, or anything that is not plain data."""

REFERENCE_OPTIONS = {"moss": "moss_do_reference", "krea2": "krea2_do_reference",
                     "klein": "klein_do_reference", "qwen21": "qwen21_do_reference"}
"""Each edit model's own reference setting on Forge Neo's Settings page, by macro family.
Klein's is on until the user turns it off (``mc_arch``'s row for it)."""
REFERENCE_SIZE = "reference_max_side"
"""Forge's size for every reference picture (since its ``caaa2cca``)."""
REFERENCE_OFF = {"moss_do_reference": "Disable"}
"""The value that leaves the picture unread, for a setting that is not a switch."""
REFERENCE_NAMES = {"moss": "MOSS-Image's Reference Method", "krea2": "Krea 2's Enable Reference",
                   "klein": "Flux.2 Klein's reference setting",
                   "qwen21": "Qwen-Image 2.1's Enable Reference"}
RECORDED = "msr_"
"""A picture's own record of the reference settings it was made under, in its infotext: the
Settings page's key after ``msr_`` -- ``msr_krea2_do_reference: True``,
``msr_reference_max_side: 1024`` (:func:`record_references`). Forge writes neither setting
into a picture: they have no infotext name."""
MADE_WITH_REFERENCE = {"krea2": ("Krea2 Edit V2",)}
"""Infotext keys only a picture made with the family's reference setting on carries: Krea 2
Edit V2 (eduardoabreu81's krea2-edit-forge-neo) writes its own key only for a generation it
ran in, and it runs only while Krea 2's Enable Reference is on. What a picture made before
:func:`record_references` says of that setting."""

CAPTURE_TTL = 600.0
MAX_CAPTURES = 8
LORA_TAG = re.compile(r"<lora:([^:<>\n]+?)(?::(-?\d+(?:\.\d+)?))?(?::[^<>\n]*)?>", re.IGNORECASE)

LITERAL_IDS = {"positive": "mc-krea-creative-literal-positive",
               "negative": "mc-krea-creative-literal-negative"}
"""Txt2Img's two Literal Prompt boxes, by element id (``scripts/model_chain_krea_creative.py``):
where a macro's own literals go on Txt2Img."""
KREA_SWITCHES = ("mc-krea-creative-toggle", "mc-krea-creative-spatial-toggle",
                 "mc-krea-creative-neutralize")
"""The Krea hook's three stages by element id -- Creative Mode, Spatial Layout and Neutralize
(``scripts/model_chain_krea_creative.py``): off for a run whose prompt is a layout already,
which any of them would write over."""
CREATIVE_SWITCHES = KREA_SWITCHES[:2]
"""Creative Mode and Spatial Layout: Krea 2's alone. The Krea 2 checkpoint guard
(``mc_creative_krea.checkpoint_objection``) refuses every other recognised model under
either, so a macro of another family -- MOSS-Image, SDXL -- runs with both off whatever its
snapshot held. Neutralize is plain text and stays as the snapshot has it."""
COMMENTS_OPTION = "enable_prompt_comments"
"""Forge's *Remove Comments from Prompts* (``modules/processing_scripts/comments.py``): off for
a layout's run, whose JSON a ``#`` or ``//`` in a description would cut short."""
WILDCARD = re.compile(r"(?<!\w)__(?:[^\W_]|\*)(?:[\w\-./*]*?(?:[^\W_]|\*))??__(?!\w)")
"""A ``__wildcard__`` as the wildcard extensions write one: a name of letters, digits and
``_ - . / *`` between two pairs of underscores, the shortest that closes."""

_seen: dict = {}
"""Per tab, the Generate button and the Blocks it was made in."""
_wired: dict = {}
"""Per tab, the inputs Generate is bound to, as found when LLM Studio was built."""
_captures: dict = {}
_lock = threading.Lock()


# -------------------------------------------------------------------- the wiring --


def on_after_component(component, **kwargs) -> None:
    """``script_callbacks.on_after_component``: remember each tab's Generate button --
    the first made with Generate's id in its Blocks. Forge makes its own before any
    script's controls (its top row comes first), so a control an extension makes later
    with the same id is never taken for it; a UI built again is another Blocks, whose
    button replaces the last."""
    elem_id = kwargs.get("elem_id") or getattr(component, "elem_id", None)
    for tab, wanted in GENERATE_IDS.items():
        if elem_id == wanted:
            try:
                from gradio.context import Context

                root = Context.root_block
            except Exception:
                root = None
            held = _seen.get(tab)
            if held is not None and root is not None and held.get("root") is root:
                continue
            _seen[tab] = {"button": component, "root": root}


def bound(tab: str) -> list:
    """Every event bound to the click of ``tab``'s Generate, in the order bound."""
    seen = _seen.get(tab) or {}
    button, root = seen.get("button"), seen.get("root")
    if button is None or root is None:
        return []
    target = getattr(button, "_id", None)
    try:
        functions = root.fns.values() if isinstance(root.fns, dict) else list(root.fns)
    except Exception:
        return []
    return [function for function in functions
            if any(isinstance(item, (tuple, list)) and item and item[0] == target and item[-1] == "click"
                   for item in (getattr(function, "targets", None) or []))]


def _function_of(event):
    function = getattr(event, "fn", None)
    try:
        return inspect.unwrap(function) if callable(function) else function
    except Exception:  # a wrapper whose chain loops
        return function


def forges_own(tab: str, event) -> bool:
    """Whether ``event`` runs Forge's own Generate on ``tab``: its function, unwrapped
    through the ``__wrapped__`` Forge's ``wrap_gradio_gpu_call`` keeps, is Forge's."""
    module, name = FORGE_FUNCTIONS[tab]
    found = _function_of(event)
    return getattr(found, "__module__", None) == module and getattr(found, "__name__", None) == name


def shaped(tab: str, inputs) -> bool:
    """Whether ``inputs`` are laid out as Forge's Generate reads them: every parameter
    Forge's function takes by place, the tab's prompt where it reads the prompt. Where
    that function cannot be read (not on Forge), the tab's prompt among them."""
    inputs = list(inputs or [])
    prompt_id = f"{tab}_prompt"
    place = positions(tab)
    if not place:
        return any(str(getattr(item, "elem_id", "") or "") == prompt_id for item in inputs)
    at = place.get("prompt")
    return (at is not None and len(inputs) > max(place.values())
            and str(getattr(inputs[at], "elem_id", "") or "") == prompt_id)


def choose(tab: str, events: list):
    """Forge's own Generate among ``events``: the one running Forge's function, else the
    one laid out as Forge reads its inputs (the most of them), else None."""
    with_inputs = [event for event in events or [] if list(getattr(event, "inputs", None) or [])]
    own = [event for event in with_inputs if forges_own(tab, event)]
    if own:
        return own[0]
    laid_out = [event for event in with_inputs if shaped(tab, event.inputs)]
    if laid_out:
        return max(laid_out, key=lambda event: len(list(event.inputs)))
    return None


def _named(event) -> str:
    """What an event runs, for the log: its function's module and name, never a path."""
    found = _function_of(event)
    if found is None:
        return "a page script"
    module = str(getattr(found, "__module__", "") or "")
    name = str(getattr(found, "__qualname__", None) or getattr(found, "__name__", "") or "")
    said = ".".join(part for part in (module, name) if part) or "a function"
    return re.sub(r"[\\/]", "", said)[:80]


def generate_inputs(tab: str) -> list | None:
    """The inputs Forge's own Generate on ``tab`` is bound to, or None."""
    chosen = choose(tab, bound(tab))
    return list(chosen.inputs) if chosen is not None else None


def wire(gr) -> dict:
    """The hidden token box and one capture button a tab, bound to Generate's inputs.

    Called while LLM Studio is built. A tab whose Generate could not be found gets no
    button, and the snapshot of it says so. Every press is handed over
    (``trigger_mode="multiple"``): Gradio 4.40's default drops a press made while the
    last is on its way, and that snapshot would wait for a token that never comes.
    The log says when Generate runs other events too, and which one a snapshot reads.
    """
    made = {}
    token = gr.Textbox(value="", visible=False, container=False, elem_id="mc-plus-capture-token")
    for tab in TABS:
        events = bound(tab)
        chosen = choose(tab, events)
        if chosen is None:
            if events:
                logger.info("Model Chain: Conversation+ found %d event(s) on %s's Generate and none is "
                            "Forge's own (%s); it cannot be snapshotted as a macro", len(events), tab,
                            ", ".join(_named(event) for event in events[:3]))
            else:
                logger.info("Model Chain: Conversation+ found no Generate on %s; it cannot be "
                            "snapshotted as a macro", tab)
            continue
        inputs = list(chosen.inputs)
        others = [event for event in events if event is not chosen]
        if others:
            logger.info("Model Chain: Conversation+: %s's Generate runs %d other event(s) too (%s); "
                        "a snapshot reads Forge's own, %d values", tab, len(others),
                        ", ".join(_named(event) for event in others[:3]), len(inputs))
        button = gr.Button(f"Snapshot {tab}", visible=False, elem_id=f"mc-plus-capture-{tab}")
        button.click(fn=_capture_for(tab), inputs=[token] + inputs, outputs=[], queue=False,
                     show_progress="hidden", trigger_mode="multiple")
        _wired[tab] = {"inputs": inputs, "names": paste_names(tab, inputs)}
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


_COUNTED_ID = re.compile(r"^(?:component|input-accordion)-\d+(?:-checkbox)?$|^uuid_[0-9a-f]{32}$")
"""Ids that say when a control was made and not which it is: Forge counts its switches as it
draws them (``input-accordion-3-checkbox``), Gradio its components, and Forge Canvas makes a
new one up at every start."""


def _lasting_id(descriptor: dict) -> str:
    """The element id a control is known by from one start of Forge to the next, or "".

    Forge Neo 2.34 draws one switch more (Sparse Attention) ahead of ImageStitch's, so by
    its counted id a snapshot of 2.29 with ImageStitch on turned Sparse Attention on
    instead. Such a control is found by its script and its place there."""
    found = str(descriptor.get("elem_id") or "")
    return "" if _COUNTED_ID.match(found) else found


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


PREPROCESSED = ("Dropdown", "Radio", "Slider", "Number", "Checkbox", "CheckboxGroup", "Textbox")

AS_SENT_DEPTH = 8
"""How deep :func:`as_sent` reads into lists, tuples and dictionaries."""


def as_sent(value, depth: int = 0):
    """``value`` as a page hands it to Generate: a whole number held as a float --
    ``8.0`` -- comes as an int, ``8``.

    A page's values travel to Forge as JSON, and a browser writes the number 8.0 as
    ``8``, which Python reads back as an int: every whole number Generate is handed from
    its button is an int, and Forge counts on it -- its schedulers step through
    ``range(steps)`` and ``numpy.linspace(..., steps)``. Forge's own paste
    (``infotext_utils._parse_info``) gives every int control a float -- ``Steps: 8``
    becomes ``float("8")`` -- for the browser to send back whole, and Gradio 4.40's
    Slider hands its value on as it came. So a macro made of a picture's settings
    (:func:`frozen_from`, ``@object.info``) held ``8.0``, and Forge's run of it failed:
    "TypeError: 'float' object cannot be interpreted as an integer" (2026-12-12, the
    user's first run of one). Plain lists, tuples and dictionaries are read through;
    anything else -- a picture, a string, a bool -- is handed on as it is."""
    if isinstance(value, float):
        # Never true of inf or nan, which JSON has no number for.
        return int(value) if value.is_integer() else value
    if depth >= AS_SENT_DEPTH:
        return value
    if type(value) is list:
        return [as_sent(item, depth + 1) for item in value]
    if type(value) is tuple:
        return tuple(as_sent(item, depth + 1) for item in value)
    if type(value) is dict:
        return {key: as_sent(item, depth + 1) for key, item in value.items()}
    return value


def _pasted(component, key, params: dict):
    """What Send to txt2img puts in ``component`` for ``params`` -- Forge's own
    ``_parse_info`` where it has one, else the same conversion -- or :data:`SKIP` for a
    control it leaves alone."""
    try:
        from modules import infotext_utils

        parse = getattr(infotext_utils, "_parse_info", None)
    except Exception:
        parse = None
    if callable(parse):
        try:
            update = parse(component, key, params)
        except Exception:
            return SKIP
        if isinstance(update, dict) and "value" in update:
            return update["value"]
        return SKIP
    try:
        found = key(params) if callable(key) else params.get(key)
    except Exception:
        return SKIP
    if found is None:
        return SKIP
    if isinstance(found, dict):
        return found["value"] if "value" in found else SKIP
    current = getattr(component, "value", None)
    try:
        if isinstance(current, bool) and found == "False":
            return False
        if isinstance(current, int) and not isinstance(current, bool):
            return float(found)
        return type(current)(found) if current is not None and not callable(current) else found
    except Exception:
        return SKIP


def frozen_from(tab: str, params: dict) -> dict:
    """Generate's values on ``tab`` for a picture's infotext ``params``, as Send to
    txt2img fills them -- each control a paste field of Forge's reads from its key, the
    rest at their defaults -- in the shape a snapshot keeps (``{values, descriptors}``):
    what ``@object.info`` makes a macro of (:mod:`mc_plus_objects`)."""
    inputs = list((_wired.get(tab) or {}).get("inputs") or [])
    try:
        from modules import infotext_utils

        fields = list(((infotext_utils.paste_fields or {}).get(tab) or {}).get("fields") or [])
    except Exception:
        fields = []
    keys = {}
    for each in fields:
        try:
            keys.setdefault(id(each[0]), each[1])
        except (TypeError, IndexError, KeyError):
            continue
    values = []
    for component in inputs:
        # As the page would send it, so the macro runs as Send to txt2img and Generate
        # would have run it: whole numbers as ints (:func:`as_sent`).
        value = as_sent(_default(component))
        if id(component) in keys:
            pasted = _pasted(component, keys[id(component)], params)
            if pasted is not SKIP and not _skipped(pasted):
                pasted = as_sent(pasted)
                try:
                    value = component.preprocess(pasted) if type(component).__name__ in PREPROCESSED \
                        else pasted
                except Exception:
                    value = pasted
        values.append(_plain(value))
    return {"values": values, "descriptors": describe(tab, inputs)}


def rebuild(tab: str, frozen: dict) -> list:
    """The values for the inputs Generate has now, from a snapshot's ``frozen``."""
    return laid_out(tab, frozen)[0]


def laid_out(tab: str, frozen: dict) -> tuple:
    """``(values, where)``: :func:`rebuild`'s values, and for each place in the snapshot
    whose value was kept, the place it went to among Generate's inputs now."""
    inputs = (_wired.get(tab) or {}).get("inputs") or []
    if not inputs:
        raise RuntimeError("Generate on this tab could not be found")
    stored = {}
    by_elem: dict = {}
    for at, (descriptor, value) in enumerate(zip(frozen.get("descriptors") or [], frozen.get("values") or [])):
        if not isinstance(descriptor, dict):
            continue
        elem = _lasting_id(descriptor)
        stored[_key(descriptor)] = (value, elem, at)
        if elem:
            by_elem.setdefault(elem, []).append((value, at))
    current = describe(tab, inputs)
    counts: dict = {}
    for descriptor in current:
        elem = _lasting_id(descriptor)
        if elem:
            counts[elem] = counts.get(elem, 0) + 1
    args, where = [], {}
    for now, (component, descriptor) in enumerate(zip(inputs, current)):
        elem = _lasting_id(descriptor)
        if elem and counts.get(elem) == 1 and len(by_elem.get(elem, [])) == 1:
            # One control by that id on both sides: Forge's own controls all have one,
            # and a control added before it moves its place, never its id.
            value, was_at = by_elem[elem][0]
        else:
            value, was, was_at = stored.get(_key(descriptor), (SKIP, "", None))
            if elem and was and was != elem:
                # The same place held another control then: one Forge has added since.
                value, was_at = SKIP, None
        if was_at is not None and not _skipped(value):
            where[was_at] = now
        args.append(_default(component) if _skipped(value) else value)
    return args, where


def covers(tab: str, frozen: dict) -> bool:
    """Whether a snapshot holds Generate's own values: one for every parameter Forge's
    function reads by place, the tab's prompt where it reads the prompt. One taken before
    2026-12-09 could hold another event's handful -- an extension's, bound to the same
    button -- and laid out for Generate it would run at defaults, or not at all."""
    values = list((frozen or {}).get("values") or [])
    descriptors = list((frozen or {}).get("descriptors") or [])
    if not values or len(descriptors) != len(values):
        return False
    prompt_id = f"{tab}_prompt"
    place = positions(tab)
    if not place:
        return any(isinstance(item, dict) and item.get("elem_id") == prompt_id for item in descriptors)
    at = place.get("prompt")
    if at is None or len(values) <= max(place.values()):
        return False
    held = descriptors[at]
    return isinstance(held, dict) and held.get("elem_id") == prompt_id and held.get("fixed") == at


# ------------------------------------------------------------ what PNG Info shows --


KNOWN_KEYS = {"get_sampler_from_infotext": "Sampler", "get_scheduler_from_infotext": "Schedule type",
              "get_hr_sampler_from_infotext": "Hires sampler",
              "get_hr_scheduler_from_infotext": "Hires schedule type"}
"""Forge's paste fields that read infotext through a function, by its name: the infotext
name each reads (``modules/sd_samplers.py``)."""
HIRES_SWITCH = "Hires. fix"
LEFT_OUT = ("Prompt", "Batch size", "Styles array", "Size-1", "Size-2")
"""Infotext names a sheet leaves out: the prompt is the run's, one picture a run, and the
size is one row."""
OWN_KEYS = ("name", "prompt", "picture", "first", "last")
"""A call's own words, never a setting's key."""
MAX_OPTIONS = 120


def slug(name) -> str:
    """A setting's key as a call writes it: ``CFG scale`` is ``cfg_scale``."""
    found = re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")[:40]
    if found and not found[0].isalpha():
        found = "s_" + found
    if found in OWN_KEYS:
        found = "setting_" + found
    return found


def paste_names(tab: str, inputs) -> dict:
    """``{place among Generate's inputs: infotext name}``, from Forge's own paste fields --
    what Send to txt2img writes into each control: its key, or the name a known reader of
    Forge's reads. Hires. fix's switch, which Forge sets from other names, by its place."""
    inputs = list(inputs or [])
    try:
        from modules import infotext_utils

        fields = list(((infotext_utils.paste_fields or {}).get(tab) or {}).get("fields") or [])
    except Exception:
        fields = []
    where = {id(component): at for at, component in enumerate(inputs)}
    names = {}
    for field in fields:
        try:
            component, key = field[0], field[1]
        except (TypeError, IndexError, KeyError):
            continue
        at = where.get(id(component))
        if at is None or at in names:
            continue
        name = key if isinstance(key, str) else KNOWN_KEYS.get(getattr(key, "__name__", ""), "")
        if name:
            names[at] = name
    switch = positions(tab).get("enable_hr")
    if switch is not None and switch < len(inputs) and switch not in names:
        names[switch] = HIRES_SWITCH
    return names


def _choices(component) -> list:
    raw = getattr(component, "choices", None)
    if not isinstance(raw, (list, tuple)):
        return []
    found = []
    for item in list(raw)[:200]:
        value = item[1] if isinstance(item, (list, tuple)) and len(item) > 1 else item
        if isinstance(value, str) and value:
            found.append(value[:120])
    return found


def _kind(value, component=None) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        # A whole number on a slider that moves in tenths is a number with a point.
        step = getattr(component, "step", None)
        return "float" if isinstance(step, float) and not float(step).is_integer() else "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "text"
    return ""


def _row(name, value, component=None, at=None) -> dict | None:
    if value is None or _skipped(value):
        return None
    kind = _kind(value, component)
    if not kind:
        return None
    row = {"key": slug(name), "name": str(name)[:80],
           "value": value[:2000] if isinstance(value, str) else value, "type": kind}
    if at is not None:
        row["at"] = at
    for attribute, field in (("minimum", "min"), ("maximum", "max"), ("step", "step")):
        number = getattr(component, attribute, None)
        if isinstance(number, (int, float)) and not isinstance(number, bool):
            row[field] = number
    choices = _choices(component) if kind == "text" else []
    if choices:
        row["type"] = "choice"
        row["choices"] = choices
    return row


def options_now() -> dict:
    """The settings Forge writes into infotext from its Settings page -- every option
    with an infotext name -- as they are now: ``{infotext name: {"value", "default"}}``.
    Plain values only; the model and the VAE/TE are a macro's own."""
    try:
        from modules import shared

        labels = list(shared.opts.data_labels.items())
        data = dict(shared.opts.data)
    except Exception:
        return {}
    found = {}
    for key, info in labels:
        name = getattr(info, "infotext", None)
        if not isinstance(name, str) or not name.strip() or ":" in name or name in ("Model", "VAE/TE"):
            continue
        default = getattr(info, "default", None)
        value = data.get(key, default)
        if default is None or value is None or isinstance(value, (list, dict, tuple)):
            continue
        if not isinstance(value, (bool, int, float, str)) or not isinstance(default, (bool, int, float, str)):
            continue
        if isinstance(value, str) and ("\n" in value or len(value) > 500):
            continue
        found[name.strip()] = {"value": value, "default": default}
        if len(found) >= MAX_OPTIONS:
            break
    return found


def references_now(family: str) -> dict:
    """``family``'s reference setting and Forge's reference size as the Settings page has
    them now, for the ones the host registers: ``{key: {"value", "default", "name",
    "choices", "min", "max", "step"}}``. An older Forge without one keeps none of it: a run
    hands Forge no setting it does not know (the Klein trap: ``Options.set`` looks every
    key up)."""
    try:
        from modules import shared

        labels = dict(shared.opts.data_labels)
        data = dict(shared.opts.data)
    except Exception:
        return {}
    found = {}
    for key in (REFERENCE_OPTIONS.get(family), REFERENCE_SIZE):
        info = labels.get(key) if key else None
        if info is None:
            continue
        default = getattr(info, "default", None)
        value = data.get(key, default)
        if not isinstance(value, (bool, int, float, str)):
            continue
        held = {"value": value, "default": default,
                "name": str(getattr(info, "label", "") or key)[:80]}
        args = getattr(info, "component_args", None)
        if callable(args):
            try:
                args = args()
            except Exception:
                args = None
        if isinstance(args, dict):
            choices = args.get("choices")
            if isinstance(choices, (list, tuple)) and choices:
                held["choices"] = [str(choice) for choice in choices][:20]
            for field in ("minimum", "maximum", "step"):
                number = args.get(field)
                if isinstance(number, (int, float)) and not isinstance(number, bool):
                    held[{"minimum": "min", "maximum": "max", "step": "step"}[field]] = number
        found[key] = held
    return found


def reference_rows(references: dict) -> list:
    """The reference settings as a macro's sheet shows them: by their Settings labels, each
    marked ``setting`` with its key, which a run hands Forge by key rather than by an
    infotext name (they have none)."""
    rows = []
    for key, held in (references or {}).items():
        value = held.get("value") if isinstance(held, dict) else held
        if isinstance(value, bool):
            kind = "bool"
        elif isinstance(value, int):
            kind = "int"
        elif isinstance(value, float):
            kind = "float"
        else:
            kind = "choice" if isinstance(held, dict) and held.get("choices") else "text"
        row = {"key": key, "name": str((held or {}).get("name") or key)[:80] if isinstance(held, dict) else key,
               "value": value, "type": kind, "option": True, "setting": key}
        if isinstance(held, dict):
            row["default"] = held.get("default")
            for field in ("choices", "min", "max", "step"):
                if field in held:
                    row[field] = held[field]
        rows.append(row)
    return rows


def reference_off(family: str, references: dict) -> bool:
    """Whether ``family``'s own reference setting, as ``references`` hold it, leaves an
    edit's picture unread. A setting the host does not have says nothing."""
    key = REFERENCE_OPTIONS.get(family)
    if not key or key not in (references or {}):
        return False
    held = references[key]
    value = held.get("value") if isinstance(held, dict) else held
    if key in REFERENCE_OFF:
        return str(value) == REFERENCE_OFF[key]
    return not bool(value)


def reference_refusal(family: str, stitch: bool, references: dict) -> str:
    """Why an ImageStitch snapshot of ``family`` would make a picture without looking at
    the one it is given, in a sentence; ``""`` when it would look at it. SDXL reads no
    references at all: its edit is Img2Img's."""
    if stitch and family == "sdxl":
        return ("ImageStitch is on, but SDXL reads no ImageStitch pictures, so the picture would "
                "not be used. Turn ImageStitch off and take the snapshot again; an SDXL edit is "
                "made on Img2Img.")
    if not stitch or not reference_off(family, references):
        return ""
    if family == "moss":
        return ("ImageStitch is on, but MOSS-Image's Reference Method is Disable on the Settings "
                "page, so the picture would not be used. Set [Moss-Image] Reference Method to "
                "Moss-Image-Edit or ai-toolkit and take the snapshot again.")
    if family == "qwen21":
        return ("ImageStitch is on, but Qwen-Image 2.1's Enable Reference is off on the Settings "
                "page, so the picture would not be used. Turn on [Qwen 2.1] Enable Reference and "
                "take the snapshot again.")
    if family == "klein":
        return ("ImageStitch is on, but Flux.2 Klein's reference setting is off on the Settings "
                "page, so the picture would not be used. Turn Klein's reference setting back on "
                "and take the snapshot again.")
    return ("ImageStitch is on, but Krea 2's Enable Reference is off on the Settings page, so the "
            "picture would not be used. Turn on [Krea2] Enable Reference (it needs Krea 2's Edit "
            "LoRA) and take the snapshot again.")


def _with_references(p) -> bool:
    """Whether a generation reads pictures as references: Img2Img's picture, or
    ImageStitch's switched on with pictures in it, as ImageStitch itself asks."""
    if getattr(p, "init_images", None):
        return True
    if getattr(p, "_mc_moss_ref", None) is not None:
        # MOSS Ref Fast reads ImageStitch's picture its own way, not Forge's edit mode.
        return False
    import mc_references

    found = mc_references.stitch_arguments(p)
    return bool(found and found[0] and found[1])


def record_references(p) -> dict:
    """Write into ``p``'s infotext the reference settings its pictures are read under -- the
    loaded edit model's own (Krea 2's Enable Reference, MOSS-Image's Reference Method) and
    Forge's reference size -- as :data:`RECORDED` keys, for a generation that reads pictures
    (:func:`_with_references`) on a family a macro can be made of.

    Forge writes neither setting into a picture, and a macro made of the picture
    (``@object.info``, :mod:`mc_plus_objects`) runs under them: until 2026-12-13 it took them
    from the Settings page as it was when the macro was made, so a Krea 2 edit's picture read
    while Enable Reference was off ran as a plain img2img (2026-12-12: "if those aren't being
    set in the PNG info today, then I need it to be saved by our extension so it can be
    reloaded or fetched again for Conversation+"). Called from the card turns script's
    ``process``, after Forge has applied the run's override settings and loaded its model,
    so a macro's run records what it ran under. Answers what was written; never raises."""
    written = {}
    try:
        params = getattr(p, "extra_generation_params", None)
        if not isinstance(params, dict) or not _with_references(p):
            return written
        option = REFERENCE_OPTIONS.get(model_now()["family"])
        if not option:
            return written
        from modules import shared

        # As references_now reads them: a run's override settings are in ``data`` by now
        # (Forge's set_config writes them there), and one never saved is its default.
        labels, data = shared.opts.data_labels, shared.opts.data
        for key in (option, REFERENCE_SIZE):
            info = labels.get(key)
            if info is None:
                continue
            value = data.get(key, getattr(info, "default", None))
            if isinstance(value, (bool, int, float, str)):
                params.setdefault(RECORDED + key, value)
                written[RECORDED + key] = params[RECORDED + key]
    except Exception:
        logger.debug("Model Chain: the reference settings were not recorded", exc_info=True)
    return written


def _setting(text, now, choices=None):
    """An infotext value as the setting ``now`` is held -- a switch, a number, or one of its
    ``choices`` -- or None for a value no such setting could hold."""
    if isinstance(now, bool):
        word = str(text).strip().lower()
        if word in ("true", "1", "yes", "on"):
            return True
        if word in ("false", "0", "no", "off"):
            return False
        return None
    if isinstance(now, (int, float)):
        try:
            number = float(str(text).strip())
        except (TypeError, ValueError):
            return None
        return int(number) if isinstance(now, int) else number
    word = str(text).strip()
    if not word or (choices and word not in choices):
        return None
    return word


def picture_references(family: str, params: dict, references: dict) -> tuple:
    """``(references, taken)``: ``references`` -- :func:`references_now`'s, for a macro made
    of a picture -- with what the picture says it was made under, and the keys taken from it.

    Its own record (:data:`RECORDED`) of each setting the host still registers; else, for a
    picture made before that record, the family's reference setting on where the picture
    carries a key only such a picture has (:data:`MADE_WITH_REFERENCE`). A setting the
    picture says nothing of stays as the Settings page has it now, and a value no such
    setting could hold is not taken."""
    found = {key: dict(held) for key, held in (references or {}).items() if isinstance(held, dict)}
    params = params if isinstance(params, dict) else {}
    taken = []
    for key, held in found.items():
        if RECORDED + key not in params:
            continue
        value = _setting(params[RECORDED + key], held.get("value"), held.get("choices"))
        if value is not None:
            held["value"] = value
            taken.append(key)
    option = REFERENCE_OPTIONS.get(family)
    if option in found and option not in taken and isinstance(found[option].get("value"), bool) \
            and any(mark in params for mark in MADE_WITH_REFERENCE.get(family, ())):
        found[option]["value"] = True
        taken.append(option)
    return found, taken


_for_run: dict = {"task": "", "settings": {}}
"""The settings the run Forge is on now hands it by key: set by :func:`run` under Forge's
queue lock, for the one task it names, and read by :func:`before_process`."""


def before_process(p) -> None:
    """The card turns script's ``before_process``, on both tabs: a macro's reference
    settings as its run's own override settings. Forge reads a run's override settings
    right after this hook, applies them before it reloads the model -- a MOSS engine loaded
    without its vision tower is loaded again with it -- and puts them back after the run.
    Only for the task :func:`run` named, and only settings the host still registers."""
    held = _for_run
    task, settings = held.get("task") or "", dict(held.get("settings") or {})
    if not task or not settings:
        return
    try:
        from modules import shared

        if str(getattr(shared.state, "job", "") or "") != task:
            return
        known = shared.opts.data_labels
    except Exception:
        return
    overrides = getattr(p, "override_settings", None)
    if not isinstance(overrides, dict):
        return
    for key, value in settings.items():
        if key in known:
            overrides[key] = value


# ------------------------------------------------------------ the model kept loaded --

_MANAGE_MARK = "_mc_plus_keeps_the_loaded_model"
"""Set on the wrapper :func:`install` puts in place of Forge's
``processing.manage_model_and_prompt_cache``."""

_last_ran: dict = {"model": None, "hash": "", "online": None}
"""The model Forge last made a generation with, as :func:`_note_ran` read it after Forge's
``manage_model_and_prompt_cache``: a weak reference to it, the loading parameters it had
then (Forge's ``forge_hash``) and Forge's on-the-fly LoRA flag then."""

_said: dict = {"model": None}
"""The model :func:`keep_loaded_model` last said it kept, so the log says it once a model."""


def _this_run() -> bool:
    """True while the generation Forge is making is the one :func:`run` started."""
    task = _for_run.get("task") or ""
    if not task:
        return False
    try:
        from modules import shared

        return str(getattr(shared.state, "job", "") or "") == task
    except Exception:
        return False


def _online_lora():
    """Forge's on-the-fly LoRA flag (``dynamic_args.online_lora``), or None unread."""
    try:
        from backend.args import dynamic_args

        return bool(getattr(dynamic_args, "online_lora", False))
    except Exception:
        return None


def _reference(model):
    """A weak reference to ``model``, or None for one that takes none: it is then
    never kept, which is Forge's own behaviour."""
    try:
        return weakref.ref(model)
    except TypeError:
        return None


def _real(model) -> bool:
    return model is not None and type(model).__name__ != "FakeInitialModel"


def _model_name(model) -> str:
    """The checkpoint's name as Forge has it, for a log line."""
    info = getattr(model, "sd_checkpoint_info", None)
    return str(getattr(info, "model_name", "") or getattr(info, "name", "") or "the model")


def _note_ran() -> None:
    """Remember the model Forge holds once its ``manage_model_and_prompt_cache`` has
    run: what the next run is compared with. Never raises."""
    try:
        from modules.sd_models import model_data

        # Whatever is loaded, a placeholder or nothing included: keep_loaded_model never
        # keeps one of those, and a weak reference to None is no reference.
        _last_ran.update(model=_reference(getattr(model_data, "sd_model", None)),
                         hash=str(getattr(model_data, "forge_hash", "") or ""),
                         online=_online_lora())
    except Exception:
        _last_ran.update(model=None, hash="", online=None)


def keep_loaded_model() -> bool:
    """Lower Forge's ``need_global_unload`` before its ``manage_model_and_prompt_cache``
    reads it, when nothing about the model it holds has changed. True when it did.

    A macro runs on its own checkpoint and VAE/TE (``Model:`` and ``VAE/TE:`` among its
    override settings, :func:`prepared`). Forge applies them before it loads the model
    and puts the page's own back after the run, and each of the two raises the flag
    (``refresh_model_loading_parameters``) whenever they differ from the page's. So the
    next run found the very model it asks for loaded, with the very LoRAs it asks for
    merged, and Forge still obeyed the flag: ``unload_all_models`` moved every weight
    off the card and took its LoRAs out (``detach`` -> ``unpatch_model``), and the run
    moved them back and merged them again. From the user's log on 2026-12-12, three
    pictures of one macro on an unchanged checkpoint::

        Stage 1 has 13.1 GB of weights in system RAM and 42.0 GB free ...
        Stage 1 has 13.1 GB of weights in system RAM and 26.8 GB free ...
        Stage 1 has 13.1 GB of weights in system RAM and 26.8 GB free ...

    with about three and a half seconds before each pass (the user: "If the model that
    is currently loaded is the same, and the lora are the same values and strength,
    there should be no reload!"). The same settings generated from the tab took none,
    because no override put anything back.

    Lowered only during a run of :func:`run`'s, and only when Forge's own loader will
    not load anything (the model it holds was loaded with exactly the loading
    parameters this run asks for), and the model is the one the last generation was
    made with, under the same on-the-fly LoRA flag: everything the flag stands for is
    then as it was. Forge's LoRA loader puts a changed LoRA, strength or on-the-fly
    mode right by itself; its prompt cache is keyed on the loading parameters. Any
    other change -- another checkpoint or VAE/TE, a model loaded or dropped in between
    -- leaves the flag to Forge. This extension lowers it in two other places for the
    same reason (``mc_memory``'s warm swaps and the warm-up's own load)."""
    if not _this_run():
        return False
    try:
        from modules import processing
        from modules.sd_models import model_data
    except Exception:
        return False
    if not getattr(processing, "need_global_unload", False):
        return False
    model = getattr(model_data, "sd_model", None)
    if not _real(model):
        return False
    held = str(getattr(model_data, "forge_hash", "") or "")
    if not held or held != str(getattr(model_data, "forge_loading_parameters", None)):
        return False
    ref = _last_ran.get("model")
    if ref is None or ref() is not model or _last_ran.get("hash") != held:
        return False
    online = _online_lora()
    if online is None or _last_ran.get("online") != online:
        return False
    processing.need_global_unload = False
    said = _said.get("model")
    if said is None or said() is not model:
        _said["model"] = _reference(model)
        logger.info("Model Chain: Conversation+ kept %s on the card with its LoRAs — Forge "
                    "would have unloaded it only because the run's checkpoint or VAE/TE is "
                    "not the one selected on the page, which Forge puts back after each run",
                    _model_name(model))
    return True


def manage_function(module=None):
    """``(module, function)``: Forge's ``manage_model_and_prompt_cache``, or ``(None, None)``
    on a host without one."""
    if module is None:
        try:
            from modules import processing as module
        except Exception:
            return None, None
    found = getattr(module, "manage_model_and_prompt_cache", None)
    return (module, found) if callable(found) else (None, None)


def install(module=None) -> bool:
    """Wrap Forge's ``manage_model_and_prompt_cache``, once: :func:`keep_loaded_model`
    before it, :func:`_note_ran` after it. True when the wrapper is in place."""
    module, original = manage_function(module)
    if original is None:
        return False
    if getattr(original, _MANAGE_MARK, False):
        return True

    def wrapper(p, *args, **kwargs):
        try:
            keep_loaded_model()
        except Exception:
            logger.debug("Model Chain: could not tell whether Forge's model can stay loaded",
                         exc_info=True)
        try:
            return original(p, *args, **kwargs)
        finally:
            _note_ran()

    setattr(wrapper, _MANAGE_MARK, True)
    wrapper.__wrapped__ = original
    wrapper.__name__ = "manage_model_and_prompt_cache"
    wrapper.__doc__ = original.__doc__
    module.manage_model_and_prompt_cache = wrapper
    return True


def uninstall(module=None) -> bool:
    """Put Forge's own function back. True when there was a wrapper to take off."""
    if module is None:
        try:
            from modules import processing as module
        except Exception:
            return False
    current = getattr(module, "manage_model_and_prompt_cache", None)
    if not getattr(current, _MANAGE_MARK, False):
        return False
    module.manage_model_and_prompt_cache = current.__wrapped__
    _last_ran.update(model=None, hash="", online=None)
    _said["model"] = None
    return True


def on_app_started(_demo=None, _app=None) -> None:
    """Install the wrapper. Never raises. ``script_callbacks.on_app_started``'s signature."""
    try:
        if not install():
            logger.debug("Model Chain: Forge has no manage_model_and_prompt_cache to wrap; "
                         "a macro's run unloads the model as Forge decides")
    except Exception:
        logger.debug("Model Chain: could not wrap Forge's model manager", exc_info=True)


def pairs(texts) -> dict:
    """Generate's override settings, ``["Clip skip: 2"]``, as ``{"Clip skip": "2"}``."""
    found = {}
    for text in list(texts or []) if isinstance(texts, (list, tuple)) else []:
        if isinstance(text, str) and ":" in text:
            name, value = text.split(":", 1)
            if name.strip():
                found[name.strip()] = value.strip()
    return found


def sheet_of(tab: str, values: list, *, checkpoint: str = "", modules=None, options=None) -> list:
    """What a snapshot holds, as PNG Info would show it: one row a setting,
    ``{key, name, value, type, ...}`` -- Generate's controls by their infotext names
    (``at``: their place among the snapshot's values; ``min``, ``max``, ``step``,
    ``choices`` from the control), the size as one row, the model and its VAE/TE
    (``fixed``), and the Settings page's infotext settings (``option``, with their
    ``default``) -- what Generate's override box held over what the Settings page said."""
    held = _wired.get(tab) or {}
    inputs = list(held.get("inputs") or [])
    names = held.get("names")
    if names is None:
        names = paste_names(tab, inputs)
    values = list(values or [])
    rows, size, held_limits = [], {}, []
    for at in sorted(names):
        if at >= len(values):
            continue
        name = names[at]
        if name in ("Size-1", "Size-2"):
            size[name] = values[at]
            # What the slider takes, kept on the size row: the sizes a run may have
            # where Forge's sliders cannot be read (mc_plus_size.limits).
            held = _limits_of(inputs[at]) if at < len(inputs) else None
            if held is not None:
                held_limits.append(held)
            continue
        if name in LEFT_OUT:
            continue
        row = _row(name, values[at], inputs[at] if at < len(inputs) else None, at)
        if row is not None:
            rows.append(row)
    width, height = size.get("Size-1"), size.get("Size-2")
    if isinstance(width, (int, float)) and isinstance(height, (int, float)) and width and height:
        row = {"key": "size", "name": "Size", "value": f"{int(width)}x{int(height)}", "type": "size"}
        if len(held_limits) == 2:
            row.update(min=max(held["min"] for held in held_limits),
                       max=min(held["max"] for held in held_limits),
                       step=max(held["step"] for held in held_limits))
        rows.insert(0, row)
    if checkpoint:
        rows.append({"key": "model", "name": "Model", "value": str(checkpoint)[:300], "type": "fixed"})
    if modules:
        rows.append({"key": "vae_te", "name": "VAE/TE", "value": ", ".join(str(item) for item in modules)[:500],
                     "type": "fixed"})
    place = positions(tab).get("override_settings_texts")
    boxed = pairs(values[place]) if place is not None and place < len(values) else {}
    for name, held_option in (options or {}).items():
        value = held_option.get("value") if isinstance(held_option, dict) else held_option
        default = held_option.get("default") if isinstance(held_option, dict) else None
        if name in boxed:
            value = _like(boxed.pop(name), value)
        row = _row(name, value)
        if row is not None:
            row["option"] = True
            row["default"] = default
            rows.append(row)
    for name, value in boxed.items():
        if name in ("Model", "VAE/TE"):
            continue
        row = _row(name, value)
        if row is not None:
            row["option"] = True
            rows.append(row)
    seen, kept = set(), []
    for row in rows:
        if row["key"] and row["key"] not in seen:
            seen.add(row["key"])
            kept.append(row)
    return kept


def _like(text, model):
    """``text`` as the kind of value ``model`` is, or as it is."""
    try:
        if isinstance(model, bool):
            return str(text).strip().lower() in ("true", "1", "yes", "on")
        if isinstance(model, int):
            return int(float(text))
        if isinstance(model, float):
            return float(text)
    except (TypeError, ValueError):
        pass
    return str(text)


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
    """What a snapshot shows the user: the prompt, the size, the LoRAs, ImageStitch, and
    ``ref``, whether MOSS Ref Fast is on (:mod:`mc_moss_ref`)."""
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
    stitch = ref = False
    for descriptor, held in zip(descriptors, values):
        if descriptor.get("script") == STITCH_TITLE and descriptor.get("arg") == 0:
            stitch = bool(held) and held != SKIP
        elif descriptor.get("elem_id") == mc_moss_ref.SWITCH_ID:
            ref = held is True
    return {"prompt": text, "loras": loras, "size": size, "stitch": stitch, "ref": ref}


def ref_adapter(tab: str, args: list) -> str:
    """The adapter a run of ``args`` gives MOSS Ref Fast (:mod:`mc_moss_ref`)."""
    for descriptor, held in zip(describe(tab), args):
        if descriptor.get("elem_id") == mc_moss_ref.ADAPTER_ID:
            return str(held or "")
    return ""


# -------------------------------------------------------------------- literals --
#
# A Forge macro's own Positive Literal and Negative Literal (2026-12-10: "the macro should
# take positive prompt from the LLM, and before hitting forge neo to generate, the positive
# literal from the macro is placed upfront, or negative literal added to end. this will
# allow me to force in lora triggers or wild cards without being over written"): what
# Txt2Img's two Literal Prompt boxes are, kept on the macro. The Negative Literal is no
# negative prompt: it goes after the prompt, as the box of that name does.


_OPENING = "([{<"
_CLOSING = ")]}>"
_REPEATED_SEPARATORS = re.compile(r"\s*,(?:\s*,)+")
_RUNS_OF_SPACES = re.compile(r"[ \t]{2,}")
_TRAILING_SPACES = re.compile(r"[ \t]+$", re.MULTILINE)
_LEADING_COMMA = re.compile(r"^[ \t]*,[ \t]*", re.MULTILINE)
_BLANK_LINES = re.compile(r"\n{3,}")


def _depths(text: str) -> list:
    """The bracket depth at each character of ``text``: how many of ``( [ { <`` are open
    before it -- escaped or not, since a wildcard in ``\\(...\\)`` is still inside words."""
    depths, depth = [], 0
    for char in text:
        depths.append(depth)
        if char in _OPENING:
            depth += 1
        elif char in _CLOSING:
            depth = max(depth - 1, 0)
    return depths


def _closed(text: str) -> str:
    """``text`` with the gaps taken words left closed, by the rules the literal parser
    closes a lifted command's by (``prompt_master.krea.literals``), and a comma a line
    was left starting with taken too."""
    text = _REPEATED_SEPARATORS.sub(",", text)
    text = _RUNS_OF_SPACES.sub(" ", text)
    text = _TRAILING_SPACES.sub("", text)
    text = _LEADING_COMMA.sub("", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip().strip(",").strip()


def take_wildcards(text: str) -> tuple:
    """``(text, wildcards)``: the ``__wildcards__`` standing on their own in ``text`` --
    outside every bracket, so one in ``{a|__b__}``, ``(__b__:1.2)``, a tag or a
    ``[[literal]]`` keeps its place -- in order and each once, and the text without them.
    ``text`` as it was when it has none."""
    source = str(text or "")
    depths = _depths(source)
    spans, found = [], []
    for match in WILDCARD.finditer(source):
        if depths[match.start()]:
            continue
        spans.append(match.span())
        if match.group(0) not in found:
            found.append(match.group(0))
    if not spans:
        return source, []
    kept, at = [], 0
    for start, end in spans:
        kept.append(source[at:start])
        at = end
    kept.append(source[at:])
    return _closed("".join(kept)), found


def literals_held(frozen: dict) -> dict:
    """What Txt2Img's two Literal boxes held when ``frozen`` was taken, ``{"positive",
    "negative"}``: what a macro made before it had literals of its own puts round its
    prompt, since its runs hand the boxes what they held. Empty where it holds no box."""
    held = {"positive": "", "negative": ""}
    frozen = frozen if isinstance(frozen, dict) else {}
    for descriptor, value in zip(frozen.get("descriptors") or [], frozen.get("values") or []):
        if not isinstance(descriptor, dict) or not isinstance(value, str):
            continue
        for side, elem in LITERAL_IDS.items():
            if descriptor.get("elem_id") == elem:
                held[side] = value.strip()
    return held


def prompt_held(frozen: dict, tab: str) -> str:
    """What the tab's Prompt box held when ``frozen`` was taken, found by its id
    (``txt2img_prompt``, ``img2img_prompt``) as the literals are, so a Forge that has since
    moved Generate's inputs reads it all the same; its LoRA tags taken out, as the snapshot
    showed it (:func:`read`), the macro keeping its LoRAs apart. ``""`` where it holds none."""
    frozen = frozen if isinstance(frozen, dict) else {}
    wanted = f"{tab}_prompt"
    for descriptor, value in zip(frozen.get("descriptors") or [], frozen.get("values") or []):
        if isinstance(descriptor, dict) and descriptor.get("elem_id") == wanted and isinstance(value, str):
            text = LORA_TAG.sub("", value)
            return "\n".join(line.rstrip() for line in text.splitlines()).strip()
    return ""


def snapshot_literals(frozen: dict, wildcards: list) -> dict:
    """A new macro's literals: what Txt2Img's Literal boxes held, with each wildcard taken
    out of the prompt (:func:`take_wildcards`) after the Negative Literal's own words,
    unless they hold it already -- "if there is already a wildcard in the prompt being snap
    shot, it should automatically be treated as a negative literal"."""
    held = literals_held(frozen)
    negative = held["negative"]
    added = [wildcard for wildcard in wildcards or [] if wildcard not in negative]
    if added:
        negative = ", ".join(part for part in [negative.rstrip(", \t\n")] + added if part)
    return {"positive": held["positive"], "negative": negative}


def literal_places(descriptors: list) -> dict:
    """Where Txt2Img's two Literal boxes are among Generate's inputs, ``{"positive": at,
    "negative": at}``; ``{}`` unless both are there, once each."""
    places = {}
    for side, elem in LITERAL_IDS.items():
        found = [at for at, descriptor in enumerate(descriptors or [])
                 if isinstance(descriptor, dict) and descriptor.get("elem_id") == elem]
        if len(found) != 1:
            return {}
        places[side] = found[0]
    return places


def around(words: str, literals: dict | None) -> str:
    """``words`` with ``literals`` put round them as the Literal boxes put theirs: the
    positive in front and the negative after, each as written, joined by a space."""
    literals = literals if isinstance(literals, dict) else {}
    parts = (str(literals.get("positive") or "").strip(), str(words or "").strip(),
             str(literals.get("negative") or "").strip())
    return " ".join(part for part in parts if part)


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


class Stale(RuntimeError):
    """A snapshot that does not hold Generate's own values (:func:`covers`): it is taken
    again, never run at defaults."""


STALE = ("Its snapshot does not hold Generate's own settings: it was taken before Conversation+ "
         "could tell Forge's Generate from another extension's event on the same button. Take it "
         "again with the tab set up as you want it: Macros…, Edit, Retake snapshot.")


def _text(value) -> str:
    return str(value).replace("\n", " ").strip()


def prepared(tab: str, frozen: dict, *, prompt: str, size: dict | None, loras: list,
             picture=None, references: list | None = None, checkpoint: str = "",
             modules: list | None = None,
             options: dict | None = None, changes: dict | None = None,
             sheet: list | None = None, literals: dict | None = None,
             batch: dict | None = None, layout: bool = False, seed: int | None = None,
             family: str = "") -> list:
    """Generate's values for one run: the snapshot's, with the run's own put in.

    ``options``: the Settings page's infotext settings the snapshot kept, ``{name:
    value}``, handed to Forge as override settings beneath what Generate's own override
    box held. ``changes``: the settings a call changed, by their keys in ``sheet`` (the
    macro's rows): a control of Generate's, an option or the seed; a changed size is the
    run's ``size``, put on the model's grid by the caller. ``literals``: the macro's
    Positive and Negative Literal, ``{"positive", "negative"}``, put round the prompt as
    written -- on Txt2Img in its two Literal boxes' places, so the Krea Creative hook puts
    them there as it puts the page's, out of every model's reach and in the image's
    infotext; where there are no such boxes (Img2Img) round the prompt itself. None
    leaves the boxes as the snapshot held them. ``batch``: ``{size, count}``, Generate's
    Batch size and Batch count for this run -- the thread's (mc_plus.batch_for) -- one
    picture when None, whatever the snapshot's two sliders held. ``layout``: ``prompt``
    is a layout already (``mc_plus_layout``), so the Krea hook's stages are off for the
    run (:data:`KREA_SWITCHES`). ``seed``: Generate's Seed for the run, the one
    Conversation+ chose (``mc_plus_jobs._seed_for``); a ``seed`` among ``changes`` stands
    where it is None, and Forge draws one where neither says. ``picture`` and
    ``references``: the pictures a run is handed, in order -- on Txt2Img all of them in
    ImageStitch's gallery, on Img2Img the first as its picture and the rest in
    ImageStitch's, switched on for them: Forge Neo reads the Img2Img picture and then
    ImageStitch's as one list of references, in that order. Raises :class:`Stale` for a
    snapshot that does not hold Generate's own values. ``family``: the macro's; a macro of
    any family but Krea 2 runs with Creative Mode and Spatial Layout off
    (:data:`CREATIVE_SWITCHES`), which the Krea 2 checkpoint guard would refuse it for."""
    if not covers(tab, frozen):
        raise Stale(STALE)
    args, where = laid_out(tab, frozen)
    place = positions(tab)
    descriptors = describe(tab)
    rows = {row.get("key"): row for row in sheet or [] if isinstance(row, dict)}
    changes = {key: value for key, value in (changes or {}).items() if key in rows}

    def put(name, value):
        at = place.get(name)
        if at is not None and 0 <= at < len(args):
            args[at] = value

    # Every capital AND and OR in lower case, in the words and both Literal boxes, so Forge
    # reads one prompt where it would read several (mc_prompt_capitals).
    import mc_prompt_capitals

    words, lowered = mc_prompt_capitals.lowered_count(str(prompt or "").strip())
    if isinstance(literals, dict):
        boxes = literal_places(descriptors)
        if boxes:
            for side, at in boxes.items():
                args[at], found = mc_prompt_capitals.lowered_count(str(literals.get(side) or "").strip())
                lowered += found
        else:
            words, found = mc_prompt_capitals.lowered_count(around(words, literals))
            lowered += found
    elif literals is None:
        for at in literal_places(descriptors).values():
            if 0 <= at < len(args) and isinstance(args[at], str):
                args[at], found = mc_prompt_capitals.lowered_count(args[at])
                lowered += found
    if lowered:
        logger.info("Model Chain: Conversation+: %d capital AND or OR in a run's prompt were written "
                    "in lower case, so Forge reads it as one prompt", lowered)
    tags = lora_tags(loras)
    put("prompt", words + ("\n" + tags if tags else ""))
    batch = batch if isinstance(batch, dict) else {}
    put("n_iter", int(batch.get("count") or 1))
    put("batch_size", int(batch.get("size") or 1))
    was = (_held(args, place, "width"), _held(args, place, "height"))
    if size:
        put("width", int(size["width"]))
        put("height", int(size["height"]))
        now = (int(size["width"]), int(size["height"]))
    else:
        now = (int(_number(was[0])), int(_number(was[1])))
    hires = hires_for(args, place, was, now)
    if hires:
        before = (_held(args, place, "hr_resize_x"), _held(args, place, "hr_resize_y"))
        put("hr_resize_x", hires[0])
        put("hr_resize_y", hires[1])
        if (int(_number(was[0])), int(_number(was[1]))) == now:
            logger.info("Model Chain: Conversation+: Hires fix's resize moved from %sx%s to %dx%d, "
                        "the shape of the first pass at %dx%d, so Forge does not stretch the picture",
                        before[0], before[1], hires[0], hires[1], now[0], now[1])
        else:
            logger.info("Model Chain: Conversation+: Hires fix's resize moved from %sx%s to %dx%d, "
                        "the shape of a run at %dx%d where the macro's is %sx%s",
                        before[0], before[1], hires[0], hires[1], now[0], now[1], was[0], was[1])
    at = place.get("override_settings_texts")
    boxed = args[at] if at is not None and 0 <= at < len(args) else []
    settled = {name: value for name, value in (options or {}).items()}
    settled.update(pairs(boxed))
    for key, value in changes.items():
        if rows[key].get("option") and not rows[key].get("setting"):
            settled[rows[key]["name"]] = value
    overrides = [f"{name}: {_text(value)}" for name, value in settled.items()
                 if name not in ("Model", "VAE/TE")]
    if checkpoint:
        overrides.append(f"Model: {checkpoint}")
    if modules is not None:
        overrides.append(f"VAE/TE: {list(modules)!r}")
    put("override_settings_texts", overrides)
    chosen = -1 if seed is None else int(seed)
    extra = [each for each in references or () if each is not None]
    for key, value in changes.items():
        if key == "seed":
            if seed is None and isinstance(value, int) and not isinstance(value, bool):
                chosen = value
            continue
        # A control of Generate's, where it is now; an option, the size and the model
        # are no control (no ``at``) and went in above, or are the caller's.
        now = where.get(rows[key].get("at"))
        if now is not None and 0 <= now < len(args):
            args[now] = value
    for at, descriptor in enumerate(descriptors):
        if descriptor.get("elem_id") == SEED_IDS.get(tab):
            args[at] = chosen
        if layout and descriptor.get("elem_id") in KREA_SWITCHES:
            args[at] = False
        if family and family != "krea2" and descriptor.get("elem_id") in CREATIVE_SWITCHES:
            args[at] = False
        if descriptor.get("script") == STITCH_TITLE and tab == "txt2img":
            if descriptor.get("arg") == 0:
                args[at] = picture is not None
            elif descriptor.get("arg") == 1:
                args[at] = [(each, None) for each in [picture] + extra] if picture is not None else []
        elif descriptor.get("script") == STITCH_TITLE and tab == "img2img" and extra:
            if descriptor.get("arg") == 0:
                args[at] = True
            elif descriptor.get("arg") == 1:
                args[at] = [(each, None) for each in extra]
    if tab == "img2img":
        put("mode", 0)
        put("init_img", picture)
        put("selected_scale_tab", 0)
    return args


def _held(args: list, place: dict, name: str):
    at = place.get(name)
    return args[at] if at is not None and 0 <= at < len(args) else None


def _number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def shape_words(tab: str, args: list) -> str:
    """What a run of ``args`` makes, for the log (2026-12-14: "Any markers worth adding
    to logs that can confirm what i experienced?"): ``first pass 1344x768, Hires fix to
    2016x1152`` -- and where the two differ in shape, that Forge will squeeze it, since
    Forge Neo resizes to both of Hires fix's sides with no crop. "" when they cannot be
    read."""
    try:
        place = positions(tab)
        width, height = (int(_number(_held(args, place, side)) or 0) for side in ("width", "height"))
    except Exception:
        return ""
    if width <= 0 or height <= 0:
        return ""
    words = f"first pass {width}x{height}"
    if "enable_hr" not in place or not _held(args, place, "enable_hr"):
        return words + ", no Hires fix"
    resize_x = int(_number(_held(args, place, "hr_resize_x")) or 0)
    resize_y = int(_number(_held(args, place, "hr_resize_y")) or 0)
    if resize_x <= 0 and resize_y <= 0:
        return words + ", Hires fix by its scale"
    if resize_x <= 0 or resize_y <= 0:
        return words + f", Hires fix to {resize_x or '?'}x{resize_y or '?'} in that shape"
    words += f", Hires fix to {resize_x}x{resize_y}"
    if abs(resize_x / resize_y - width / height) > 0.02 * (width / height):
        words += " -- another shape, which Forge squeezes the picture into"
    return words


def hires_for(args: list, place: dict, was: tuple, now: tuple) -> tuple | None:
    """Hires fix's *Resize width to* and *height to* for a run at ``now`` of a snapshot
    taken at ``was``, or None to leave them as the snapshot holds them.

    Forge Neo upscales the first pass to exactly ``hr_resize_x`` by ``hr_resize_y`` when
    both are set -- no crop, whatever the first pass's shape (``calculate_target_resolution``)
    -- so a macro snapshotted in portrait with both set, asked for a widescreen picture,
    made one widescreen and squeezed it into the portrait (2026-12-14: "it looks like it
    was a widescreen image crammed into a portrait"). One of the two set alone is followed
    by the other in the first pass's shape, which stretches nothing, but fixes that side.
    So, at a run of another size, both are the new shape at the area the snapshot's own
    hires pass reached. And at the snapshot's own size, two sides of another shape than its
    first pass are moved into the first pass's shape at the same area (2026-12-19: a macro
    of 448x576 with Hires fix to 832x1024 stretched every picture 4.5% wider: "only
    increase the scale of the image proportionally"); a side set alone, or two already in
    that shape, are left for Forge. Hires off, or by its scale alone: nothing to change."""
    if not bool(_held(args, place, "enable_hr")):
        return None
    resize_x, resize_y = _number(_held(args, place, "hr_resize_x")), _number(_held(args, place, "hr_resize_y"))
    if resize_x <= 0 and resize_y <= 0:
        return None
    old_w, old_h = _number(was[0]), _number(was[1])
    new_w, new_h = int(now[0]), int(now[1])
    if old_w <= 0 or old_h <= 0 or new_w <= 0 or new_h <= 0:
        return None
    same = (int(old_w), int(old_h)) == (new_w, new_h)
    if same and (resize_x <= 0 or resize_y <= 0):
        return None
    if resize_y <= 0:
        resize_y = resize_x * old_h / old_w
    elif resize_x <= 0:
        resize_x = resize_y * old_w / old_h
    scale = math.sqrt((resize_x * resize_y) / (old_w * old_h))
    step = 8
    moved = (max(step, int(round(new_w * scale / step)) * step),
             max(step, int(round(new_h * scale / step)) * step))
    if same:
        # Already the first pass's shape, as near as the grid lets it be: Forge's own.
        if abs(resize_x / resize_y - new_w / new_h) <= abs(moved[0] / moved[1] - new_w / new_h):
            return None
        if moved == (int(resize_x), int(resize_y)):
            return None
    return moved


def run_size(tab: str, frozen: dict) -> dict | None:
    """The size a run of the snapshot ``frozen`` makes when nothing changes it: its own
    Width and Height, where they are among Generate's inputs now; None when they cannot
    be read."""
    try:
        args, _ = laid_out(tab, frozen)
        place = positions(tab)
        width, height = int(args[place["width"]]), int(args[place["height"]])
    except Exception:
        return None
    return {"width": width, "height": height} if width > 0 and height > 0 else None


SIZE_IDS = {"txt2img": ("txt2img_width", "txt2img_height"), "img2img": ("img2img_width", "img2img_height")}


def _limits_of(component) -> dict | None:
    """``{min, max, step}`` of a slider, or None for a control that says none."""
    held = [getattr(component, attribute, None) for attribute in ("minimum", "maximum", "step")]
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in held):
        return None
    low, high, step = (int(round(float(value))) for value in held)
    if low < 1 or high < low or step < 1:
        return None
    return {"min": low, "max": high, "step": step}


def size_limits(tab: str) -> dict | None:
    """What ``tab``'s Width and Height sliders take now, ``{min, max, step}`` -- the sizes
    the user could set in Forge themselves (2026-12-12: "for an image, the allowed settings
    are only those i could have set myself in forge neo"): Forge Neo's are 64 to 4096 a side
    on Txt2Img and 64 to 2048 on Img2Img, in steps of Settings -> Resolution Step. The two
    sliders' common ground where they differ; None when Generate was not wired."""
    inputs = list((_wired.get(tab) or {}).get("inputs") or [])
    found = []
    for elem_id in SIZE_IDS.get(tab, ()):
        component = next((item for item in inputs if getattr(item, "elem_id", None) == elem_id), None)
        held = _limits_of(component) if component is not None else None
        if held is None:
            return None
        found.append(held)
    if not found:
        return None
    low = max(held["min"] for held in found)
    high = min(held["max"] for held in found)
    step = max(held["step"] for held in found)
    return {"min": low, "max": high, "step": step} if high >= low else None


STITCH_SIDE = "Maximum Side Length"
"""ImageStitch's own size for its pictures, a slider of the script's until Forge Neo made it
the Settings page's :data:`REFERENCE_SIZE`."""


def stitch_side(frozen) -> dict:
    """``{REFERENCE_SIZE: side}`` for a snapshot with ImageStitch on that held the script's
    own size, taken before Forge moved it to the Settings page; else ``{}``."""
    side, on = None, False
    for descriptor, value in zip((frozen or {}).get("descriptors") or [], (frozen or {}).get("values") or []):
        if not isinstance(descriptor, dict) or descriptor.get("script") != STITCH_TITLE:
            continue
        if descriptor.get("arg") == 0:
            on = value is True
        elif descriptor.get("label") == STITCH_SIDE and type(value) in (int, float):
            side = int(value)
    return {REFERENCE_SIZE: side} if on and side is not None else {}


def run_settings(references, changes=None, sheet=None, frozen=None) -> dict:
    """The settings a run hands Forge by key (:func:`before_process`): the reference
    settings the snapshot kept, with a call's change to one the macro lets the model
    change. ``frozen``: the snapshot's values, for the size an older Forge kept there
    (:func:`stitch_side`)."""
    settled = stitch_side(frozen)
    for key, held in (references or {}).items():
        value = held.get("value") if isinstance(held, dict) else held
        if isinstance(value, (bool, int, float, str)):
            settled[str(key)] = value
    rows = {row.get("key"): row for row in sheet or [] if isinstance(row, dict)}
    for key, value in (changes or {}).items():
        row = rows.get(key)
        if row and row.get("setting"):
            settled[str(row["setting"])] = value
    return settled


class Stopped(RuntimeError):
    """The job was stopped before Forge began it."""


class Failed(RuntimeError):
    """A run Forge's own main thread did not finish: its words alone, as Forge keeps them
    (``modules_forge.main_thread.last_exception``, "TypeError: ..."). Forge printed the
    traceback to its own console, and keeps nothing more of it."""


def run(tab: str, args: list, id_task: str, stop=None, settings: dict | None = None,
        wanted: int = 1) -> list:
    """Generate on ``tab`` with ``args``, as the button would. Returns the pictures.

    ``stop`` (anything with ``is_set()``) is asked once Forge's queue is ours: a job
    stopped while it waited behind somebody's Generate is never begun. ``settings``: the
    ones handed to Forge by key for this run alone (:func:`run_settings`). ``wanted``:
    how many pictures ``args`` asks for (Batch size times Batch count): what Forge hands
    back past its grid (:func:`made_pictures`). Raises with Forge's own sentence when the
    run failed.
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
        _for_run.update(task=id_task, settings=dict(settings or {}))
        try:
            # A stop that came between the question above and the job's name being
            # Forge's: :func:`interrupt` could not have known it was ours.
            if stop is not None and stop.is_set():
                shared.state.interrupt()
            # As the button would hand them over (:func:`as_sent`): a macro kept before
            # its values were taken that way runs too.
            result = function(id_task, _Request(), *as_sent(list(args[1:])))
            progress.record_results(id_task, result)
        finally:
            _for_run.update(task="", settings={})
            progress.finish_task(id_task)
            shared.state.end()
            # What ``call_queue.wrap_gradio_call`` puts back after Generate: an
            # interrupted run would otherwise leave the next one interrupted too.
            _settled(shared.state)
    if result is None:
        said = getattr(main_thread, "last_exception", None)
        raise Failed(str(said or "Forge did not finish the picture."))
    pictures = made_pictures(result, wanted)
    if not pictures:
        if getattr(shared.opts, "do_not_show_images", False):
            raise RuntimeError("Forge's setting Do not show any images in gallery is on, "
                               "so the picture never came back.")
        raise RuntimeError("Forge finished without a picture.")
    return pictures


def made_pictures(result, wanted: int = 1) -> list:
    """The pictures a Generate ``result`` made, without the grid Forge puts in front of
    a batch's (its Settings' *Show grid in gallery*, ``index_of_first_image`` in the
    generation info it hands back) or what a script adds after them: at most ``wanted``.
    One picture, as before, when the info cannot be read."""
    if not isinstance(result, (list, tuple)) or not result:
        return []
    gallery = result[0]
    images = gallery.get("value") if isinstance(gallery, dict) else None
    pictures = [image for image in (images or []) if hasattr(image, "size")]
    first = 0
    for value in result[1:]:
        if not isinstance(value, str) or "index_of_first_image" not in value:
            continue
        try:
            first = int(json.loads(value).get("index_of_first_image") or 0)
        except (ValueError, TypeError, AttributeError):
            first = 0
        break
    first = min(max(first, 0), len(pictures))
    return pictures[first:first + max(int(wanted or 1), 1)]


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
