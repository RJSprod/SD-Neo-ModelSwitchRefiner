"""LLM Studio: one native Forge tab, five distinct workspaces (section 4.1).

This module is the shell. It builds the tab, switches between the modes, and
owns the two things all of them share -- the residency status that makes memory
decisions visible (section 14), and the one control every mode needs, which is
*which model is running*.

Both of those used to be a top bar: a mode selector, a model chooser, a rescan,
Load, Unload and a status line, above every workspace, at all times. That is six
controls' worth of configuration a reader has to look past to reach the thing
they opened the tab for, and on a narrow display it wrapped to four rows and
pushed the workspace under it off the bottom of the window. So the bar is now a
menu, a title and a state chip, and everything it used to carry lives in two
sheets that open over the tab and close again -- the workspace chooser and the
model sheet. Nothing is gone; it is one tap away instead of permanently on
screen, which is the difference between chrome and content.

Where setup went, and why
-------------------------
The model, the placement and the context budget used to be a "Models, hardware
and memory" accordion sitting under whichever workspace was open. Two things
were wrong with that. Everything in it that is a plain value -- the context
sizing, the cache types, the residency mode, the folders -- describes the
installation rather than anything a mode is doing, which is precisely the test
this extension already applies to decide that a control belongs on the WebUI's
Settings page; and everything in it that is *not* a plain value -- the file
dialogs, the runtime download, the estimator, the residency table -- is a panel
in its own right and had no business being a footnote to a chat window.

So the plain values are registered as Forge settings (see
``scripts/model_chain.py``, ``mc_llm_state.HOSTED`` and
``mc_llm_paths.OPT_MODELS``) and the panel is a mode of its own, **Setup**,
reached from the same selector as the other workspaces. What is left in the model
sheet is a chooser filled from the models folder, and Load and Unload -- start
the thing with what was chosen last, or give the VRAM back -- because that is
the whole of what switching models day to day actually needs.

What this module deliberately does not do is host the modes' logic. Prompt
Studio, Conversation, MiniMax and Krea 2 are built by four separate modules and
share no state beyond the preferences file, which is section 4.1's requirement that
the modes "may reuse shared panels" but "must not be collapsed into a single
generic chat workflow" enforced at the level of the source tree.

Failure is a first-class state here. Section 18 requires that a failure to
start or load the LLM must not poison image generation, and the way that is
guaranteed is that nothing below runs at import time and every entry point is
wrapped: if the vendored package will not import, if Pillow is missing, if the
data directory is unwritable, the tab renders an explanation and the rest of
the WebUI never knows.
"""

from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr

import mc_broker
import mc_llm_files
import mc_llm_roles
import mc_llm_paths
import mc_llm_overlays
import mc_llm_ui as ui
import mc_llm_vision

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

_GB = 1024**3

TAB_LABEL = "LLM Studio"
TAB_ID = "llm_studio"

OPT_ENABLE = "model_chain_llm_studio"

MODES = (
    ("Prompt Studio", "prompt"),
    ("Conversation", "chat"),
    ("MiniMax H3", "minimax"),
    ("Krea 2", "krea"),
    ("Setup", "setup"),
)
"""The workspaces, as Gradio choices -- ``(label, value)``.

Setup is one of them rather than an accordion under the others: it is where a
model, a runtime and a placement are chosen, and none of that is a footnote to
whichever mode happened to be open when it was needed.
"""


def enabled() -> bool:
    """Whether the tab should be built at all.

    A setting rather than an assumption: an installation that only wants the
    image half of this extension should not carry an LLM tab it will never
    open, and section 18 asks for ordinary generation to be unaffected when
    LLM Studio is never used.
    """
    return bool(mc_broker.option(OPT_ENABLE, True))


def on_ui_tabs():
    """The ``on_ui_tabs`` callback. Never raises into the host."""
    if not enabled():
        return []
    try:
        return [(_build(), TAB_LABEL, TAB_ID)]
    except Exception:
        logger.warning("Model Chain: LLM Studio could not be built", exc_info=True)
        try:
            return [(_unavailable(), TAB_LABEL, TAB_ID)]
        except Exception:
            # Two failures means the tab cannot be drawn at all. Returning
            # nothing costs the feature; raising would cost the WebUI its UI.
            return []


def _unavailable():
    with gr.Blocks(analytics_enabled=False) as block:
        gr.Markdown(
            "### LLM Studio could not start\n\n"
            "The panel failed to build. The console holds the traceback.\n\n"
            "Image generation and Model Chain are unaffected."
        )
    return block


def _build():
    import mc_llm_chat_panel
    import mc_llm_krea_panel
    import mc_llm_minimax_panel
    import mc_llm_prompt_panel

    initial = _initial_mode()

    # A UI reload builds a second set of components, and a handler writing into
    # the first set's would be writing into a page nobody is looking at.
    mc_llm_overlays.reset()

    with gr.Blocks(analytics_enabled=False) as block:
        with gr.Column(elem_id=ui.ident("studio"), elem_classes=ui.classes("studio")):

            # Which sheet is open, by name. A Column has no value a handler can
            # be given, so the one control that has to *know* -- the menu, which
            # closes what it opened -- reads it from here.
            sheet_state = gr.State("")

            # -- the shell bar: a menu, a title and a state ----------------- #
            #
            # Three controls, one line, and none of them is a model filename.
            # This bar used to carry the mode selector, the chooser, a rescan,
            # Load, Unload and a status line, which is six controls' worth of
            # configuration above every workspace at all times -- and on a
            # phone it wrapped to four rows and pushed the conversation off the
            # bottom of the window. What replaced it is what application
            # chrome is for: a way in to everything, and nothing else.
            #
            # It is hidden while Conversation is open, because Conversation
            # draws the same three affordances into its own header, where they
            # sit beside the character and the thread rather than above them.
            with gr.Row(visible=(initial != "chat"),
                        elem_id=ui.ident("shellbar"),
                        elem_classes=ui.classes("shellbar")) as shellbar:
                menu = gr.Button("\u2630", size="sm", scale=0, min_width=44,
                                 elem_id=ui.ident("menu"),
                                 elem_classes=ui.classes("icon-button"))
                title = gr.HTML(_mode_title(initial), elem_id=ui.ident("mode", "title"),
                                elem_classes=ui.classes("shell-title"))
                chip = gr.Button(_chip_label(), size="sm", scale=0, min_width=0,
                                 elem_id=ui.ident("runtime"),
                                 elem_classes=ui.classes("chip-button"))

            # -- the sheets ------------------------------------------------- #
            #
            # Both are absolutely positioned inside this column by style.css,
            # so opening either costs the workspace under it nothing: no mode
            # is re-laid-out, no composer moves, and closing one puts back
            # exactly what was there. Only one is ever open, which is what
            # every handler below returns rather than toggles.

            with gr.Column(visible=False, elem_id=ui.ident("mode", "sheet"),
                           elem_classes=ui.classes("sheet", "sheet-shell")) as mode_sheet:
                with gr.Row(elem_classes=ui.classes("sheet-head")):
                    gr.Markdown("#### Workspace")
                    close_modes = gr.Button("\u2715", size="sm", scale=0, min_width=44,
                                            elem_classes=ui.classes("icon-button"))
                # The selector is still one Radio over one list of modes -- the
                # same control, in a sheet instead of a bar. Which mode is open
                # is a thing a radio says by construction, and four buttons
                # would have had to be told.
                mode = gr.Radio(
                    label=None, show_label=False, choices=list(MODES), value=initial,
                    container=False,
                    elem_id=ui.ident("mode"), elem_classes=ui.classes("modes"))
                model_from_modes = gr.Button("Model / Runtime", size="sm",
                                             elem_classes=ui.classes("nav-entry"))

            with gr.Column(visible=False, elem_id=ui.ident("model", "sheet"),
                           elem_classes=ui.classes("sheet", "sheet-shell")) as model_sheet:
                with gr.Row(elem_classes=ui.classes("sheet-head")):
                    gr.Markdown("#### Model and runtime")
                    close_model = gr.Button("\u2715", size="sm", scale=0, min_width=44,
                                            elem_classes=ui.classes("icon-button"))
                runtime_status = gr.HTML(_runtime_line(), elem_id=ui.ident("runtime", "status"),
                                         elem_classes=ui.classes("runtime-state"))
                chooser = gr.Dropdown(
                    label="Model", choices=_model_choices(),
                    value=_current_model(),
                    elem_id=ui.ident("model"),
                    elem_classes=ui.classes("model-choice"))
                with gr.Row():
                    rescan = gr.Button("\u21bb Rescan", size="sm",
                                       elem_id=ui.ident("model", "rescan"))
                    load = gr.Button("Load", variant="primary", size="sm",
                                     elem_id=ui.ident("load"))
                    unload = gr.Button("Unload", variant="stop", size="sm",
                                       elem_id=ui.ident("unload"))
                # The route out of the sheet and into the panel that has the
                # runtime, the residency and the estimator in full. A model
                # chooser can say which model; only Setup can say why it did
                # not fit.
                to_setup = gr.Button("Open Setup", size="sm",
                                     elem_classes=ui.classes("nav-entry"))

            # Registered before the panels are built, because Conversation's
            # own handlers have to be able to close these and are wired inside
            # its ``build()``.
            mc_llm_overlays.register("mode", mode_sheet)
            mc_llm_overlays.register("model", model_sheet)
            mc_llm_overlays.register_state(OVERLAY_OWNER, sheet_state)

            # Keyed by mode rather than zipped against MODES: a mode added to
            # the selector without a panel behind it should fail here, where
            # on_ui_tabs turns it into the "could not start" tab, rather than
            # silently render an empty column.
            builders = {"prompt": mc_llm_prompt_panel.build,
                        "chat": mc_llm_chat_panel.build,
                        "minimax": mc_llm_minimax_panel.build,
                        "krea": mc_llm_krea_panel.build,
                        "setup": _setup_panel}
            views, settings, conversation, minimax = [], None, None, None
            for _, value in MODES:
                # visible= comes from the stored mode rather than being
                # hard-coded. It used to be hard-coded to Prompt Studio while
                # the selector was restored from preferences, so a tab left on
                # Conversation opened with the selector reading Conversation
                # and Prompt Studio's panel underneath it -- two controls
                # telling the truth about different things, which reads as the
                # mode selector not working.
                with gr.Column(visible=(value == initial),
                               elem_id=ui.ident("view", value),
                               elem_classes=ui.classes("mode-view")) as view:
                    built = builders[value]()
                    if value == "setup":
                        settings = built
                    if value == "chat":
                        conversation = built
                    if value == "minimax":
                        minimax = built
                views.append(view)

        # -- wiring ------------------------------------------------------- #

        # The State first, then one visibility per sheet: the order
        # :func:`_sheet` answers in.
        sheets = _sheet_outputs(sheet_state)
        # Both state controls say the same thing and are updated together: the
        # one in this bar, and the one Conversation draws in its own header.
        chips = [chip, conversation["chip"]]

        mode.change(fn=_switch, inputs=[mode],
                    outputs=views + [runtime_status, shellbar, title] + sheets + chips,
                    queue=False)
        # A second handler on the same event rather than three more values out
        # of _switch. MiniMax's gate has a component count that depends on
        # whether the host's Gradio has a Timer, and threading a variable-length
        # tail through a function that returns a fixed list is how a mode switch
        # comes to write the runtime line into a banner.
        mode.change(fn=minimax["on_mode"], inputs=[mode], outputs=minimax["gate"],
                    queue=False)
        # A third handler, writing nothing. The Forge Assistant hides its
        # conversation section while this tab is showing Conversation -- the
        # same conversation, twice on one screen, is two places to type into
        # and one of them is wrong -- and the only way it can know is to be
        # told. Published rather than polled, and it fails open: an event that
        # cannot be sent leaves the panel showing a conversation it did not
        # need to, which is a duplicate rather than a defect.
        mode.change(fn=_publish_mode, inputs=[mode], outputs=[], queue=False)

        # Toggles, not openers. A menu that can only open is a menu you cannot
        # dismiss from the button you opened it with, and on a desktop that
        # button is not even covered by what it opened -- so pressing it again
        # looked like a dead control.
        menu.click(fn=_toggle_sheet("mode"), inputs=[sheet_state], outputs=sheets,
                   queue=False)
        close_modes.click(fn=_sheet, outputs=sheets, queue=False)
        close_model.click(fn=_sheet, outputs=sheets, queue=False)
        # Conversation's own way in to the same two sheets. The panel has
        # already closed its own surfaces by the time this runs; all that is
        # left is to open the shell's.
        for control in conversation["model"] + [chip, model_from_modes]:
            control.click(fn=_toggle_sheet("model"), inputs=[sheet_state], outputs=sheets,
                          queue=False)
        # Conversation's own menu button, doing what this bar's does. One
        # control in the top-left corner of every workspace, opening the same
        # chooser -- it used to open a menu of Conversation's own, which is how
        # the same button came to mean two things.
        conversation["modes"].click(fn=_toggle_sheet("mode"), inputs=[sheet_state],
                                    outputs=sheets, queue=False)
        # Setup is a workspace, so getting to it is a mode switch: the radio is
        # moved, which is what redraws the views and the bar through _switch.
        to_setup.click(fn=lambda: (gr.update(value="setup"),) + tuple(_sheet("")),
                       outputs=[mode] + sheets, queue=False)

        rescanning = rescan.click(fn=_rescan_models, outputs=[chooser, runtime_status],
                                  queue=False)
        # ``input`` and not ``change``: this code refills the chooser on load
        # and on every rescan, and ``change`` fires on the refill -- which
        # would re-record the model, and stop the running server, every time
        # the tab was opened.
        chosen = _picked(chooser)(fn=_choose_model, inputs=[chooser],
                                  outputs=[runtime_status, settings["model"],
                                           settings["estimator"], settings["notice"]],
                                  queue=False)
        loading = load.click(
            fn=_load_model,
            outputs=[runtime_status, settings["residency"], settings["estimator"]])
        # Said before the load rather than after it: reading twenty gigabytes
        # off a disk is long enough that a control which looks inert gets
        # pressed twice, and the chip is the only thing on screen that can say
        # the press landed.
        load.click(fn=lambda: _chips(LOADING), outputs=chips, queue=False)
        unloading = unload.click(fn=_unload_model,
                                 outputs=[runtime_status, settings["residency"]], queue=False)

        # The state chips are refreshed after anything that can have changed
        # the runtime's state, rather than by every one of those handlers
        # returning two more values: what they each return is the *detail*,
        # and the chip is one word read back off the runtime itself.
        opened = block.load(fn=_on_load,
                            outputs=[runtime_status, settings["residency"], chooser],
                            queue=False)
        # The tab reopens on whichever workspace it was left on, so MiniMax's
        # gate has to be read on load and not only on a switch: a page refreshed
        # while an external request is running would otherwise come back with an
        # enabled Enhance over a queue that is busy.
        block.load(fn=minimax["on_mode"], inputs=[mode], outputs=minimax["gate"],
                   queue=False)
        # Applying a managed backbone is in this list for the same reason Load
        # is: it starts a server, so the state chip in the bar and the one in
        # Conversation's header are both stale until they are told.
        for dependency in (chosen, loading, unloading, opened, rescanning,
                           settings["managed_applied"]):
            dependency.then(fn=_chips, outputs=chips, queue=False)
        # The model sheet's chooser is refilled too: a managed backbone that has
        # just been downloaded is a new .gguf under the models folder, and a
        # chooser still listing what was there before would not have it.
        settings["managed_applied"].then(
            fn=lambda: gr.update(choices=_model_choices(), value=_current_model()),
            outputs=[chooser], queue=False)

    return block


def _publish_mode(chosen) -> None:
    """Tell every open page which workspace LLM Studio is showing."""
    try:
        import mc_llm_conversation_service as service

        service.publish(service.MODE_CHANGED, None, mode=str(chosen or ""))
    except Exception:
        logger.debug("Model Chain: could not publish the mode change", exc_info=True)


def _sheet(name: str = "") -> list:
    """Which sheet is open, and one visibility per sheet.

    The name comes back first because it is what the ``sheet`` State holds, and
    that State is what makes ``\u2630`` a toggle rather than a control that can
    only ever open something -- a Column has no value a handler can be given,
    so the open sheet has to be remembered somewhere a handler can read.

    The answer runs past this shell's own two sheets now. Conversation's four
    screens and its message action sheet are pop surfaces over the same
    workspace, and they used to be a separate idea of "only one at a time" that
    this one had never heard of -- so opening the workspace chooser left the
    character editor underneath it. :mod:`mc_llm_overlays` decides for all
    seven; the extra values land in the components it registered, and callers
    that only read the first three see exactly what they always did.
    """
    wanted = name if name in SHEETS else ""
    return ([wanted] + mc_llm_overlays.updates(wanted, SHEETS)
            + mc_llm_overlays.foreign(SHEETS, OVERLAY_OWNER)[1])


OVERLAY_OWNER = "shell"
"""What this shell's open-sheet State is called in the overlay registry."""


def _sheet_outputs(sheet_state) -> list:
    """The components :func:`_sheet`'s answer lands in, in its order."""
    return ([sheet_state] + mc_llm_overlays.components(SHEETS)
            + mc_llm_overlays.foreign(SHEETS, OVERLAY_OWNER)[0])


def _toggle_sheet(name: str):
    """A control that opens ``name``, or closes it if it is already open."""
    def toggle(open_now):
        return _sheet("" if open_now == name else name)

    return toggle


SHEETS = ("mode", "model")
"""The shell's overlay sheets, in the order :func:`_sheet` answers in."""


def _mode_title(chosen: str) -> str:
    """Which workspace is open, for the shell bar.

    The selector's own label, looked up rather than restated: a title that has
    its own copy of the mode names is a title that can disagree with the
    control that set it.
    """
    named = dict((value, label) for label, value in MODES).get(chosen, "LLM Studio")
    return (f'<div class="{ui.PREFIX}-heading">'
            f'<span class="{ui.PREFIX}-heading-who">{ui.escape(named)}</span>'
            f'</div>')


def _chip_label(label: str | None = None) -> str:
    """The runtime's state as a button label: a mark and one word.

    The same words the status chip carries, and a mark rather than a colour in
    front of them: a button's label is text, and text is the one thing a theme
    cannot restyle into invisibility. What the mark cannot say -- loaded as
    what, on which device, at what context -- is a tap away in the model sheet,
    which is also the only place anything can be done about it.
    """
    try:
        return _chip_words(label)
    except Exception:
        logger.debug("Model Chain: could not read the runtime state", exc_info=True)
        return "\u25cc Unavailable"


def _chip_words(label: str | None = None) -> str:
    import mc_llm_runtime

    if label:
        return f"\u25cc {label}"
    state = mc_llm_runtime.runtime.status()
    if not state["configured"]:
        return "\u26a0 Not set up"
    return "\u25cf Loaded" if state["running"] else "\u25cb Unloaded"


def _chips(label: str | None = None) -> tuple:
    """The same label for every state chip on the tab."""
    return tuple(gr.update(value=_chip_label(label)) for _ in range(2))


def _picked(component):
    """The event that fires when a *user* picks, not when this code refills.

    The same helper ``mc_llm_browse`` needs and for the same reason, restated
    rather than imported: this module builds the tab and must not import the
    picker to do it.
    """
    return getattr(component, "input", None) or component.change


def _on_load():
    """What the tab shows the moment it is opened, rather than at build time."""
    return (_runtime_line(), _residency_html(),
            gr.update(choices=_model_choices(), value=_current_model()))


def _initial_mode() -> str:
    import mc_llm_state

    stored = mc_llm_state.preferences().get("mode", "prompt")
    return stored if stored in [value for _, value in MODES] else "prompt"


def _switch(chosen):
    """Show one workspace. The others are hidden, not rebuilt.

    Rebuilding would lose whatever was on screen -- a half-read reply, a prompt
    someone is editing -- every time the selector moved, which is the one thing
    a mode switch must not do.

    Everything after the views is the chrome the switch decides: the runtime
    line, whether the shell bar is drawn at all (Conversation carries its own),
    which workspace the title names, and the sheets, which close -- a mode
    chooser that stayed open over the mode it had just chosen would be asking
    the question again.
    """
    import mc_llm_state

    mc_llm_state.remember(mode=chosen)
    return ([gr.update(visible=(chosen == value)) for _, value in MODES]
            + [_runtime_line(), gr.update(visible=(chosen != "chat")), _mode_title(chosen)]
            + _sheet("") + list(_chips()))


# --------------------------------------------------------------------------- #
# The model chooser, Load and Unload
# --------------------------------------------------------------------------- #


def _library():
    """Every model under the models folder. Never raises into a panel."""
    try:
        return mc_llm_files.library(mc_llm_paths.models_root())
    except Exception:
        logger.debug("Model Chain: could not scan the models folder", exc_info=True)
        return mc_llm_files.Library(mc_llm_paths.data_root())


def _model_choices() -> list[tuple[str, str]]:
    """The chooser's choices: what is in the models folder, plus what is running.

    The second half matters more than it looks. A model may be recorded from
    anywhere on the machine -- that is the whole point of section 6b's path
    boxes -- so a chooser filled only from the scan would show *nothing
    selected* on an installation that is working perfectly, which reads as the
    model having been lost.
    """
    found = _library()
    root = found.folder
    choices: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(path, label=None):
        key = str(path)
        if key in seen:
            return
        seen.add(key)
        choices.append((label or _model_label(path, root), key))

    for path in found.models:
        add(path)

    current = _current_model()
    if current and str(current) not in seen:
        add(current, f"{Path(current).name} · {Path(current).parent}")
    return choices


def _model_label(path, root) -> str:
    """A model's name in the chooser: enough of its path to tell two apart."""
    try:
        relative = Path(path).relative_to(root)
    except (ValueError, TypeError):
        return Path(path).name
    return relative.as_posix()


def _current_model() -> str | None:
    import mc_llm_runtime

    try:
        model = mc_llm_runtime.config().model
    except Exception:
        logger.debug("Model Chain: could not read the configured model", exc_info=True)
        return None
    return str(model) if model else None


def _rescan_models():
    """Walk the models folder again, and say what came back.

    What it found goes to the console and to the chooser's own tooltip rather
    than to the state chip: "6 models under D:/models" is news for a moment and
    the chip has one job, which is to say whether the model is up.
    """
    found = _library()
    if not found.models:
        logger.info("Model Chain: LLM Studio — no .gguf files found in the models folder")
        return (gr.update(choices=_model_choices(), value=_current_model()),
                ui.state("No models", "warn",
                         f"No .gguf files under {found.folder}. Set the Model Chain LLM "
                         f"models folder setting, or choose a model by path in Setup."))
    counted = f"{len(found.models)} model{'s' if len(found.models) != 1 else ''}"
    limited = (f" — the scan stopped at {mc_llm_files.MAX_LIBRARY_ENTRIES}"
               if found.truncated else "")
    logger.info("Model Chain: LLM Studio — %s found in the models folder%s", counted, limited)
    return (gr.update(choices=_model_choices(), value=_current_model()), _runtime_line())


def _choose_model(path):
    """Record the chosen model. Loading it is a separate press.

    Separate because they cost differently: recording is a line in a file and
    switching back is free, while loading spends the time to read twenty
    gigabytes off a disk. A dropdown that started a load on every change would
    make scrolling through the list an expensive mistake.

    The projector is deliberately *not* carried over or inferred. A projector
    has to match the model it was made for and a file name does not prove that
    it does -- so one sitting beside the new model is mentioned and left for
    Setup to apply, which is the rule the rest of this extension already keeps.
    """
    import mc_llm_runtime
    from prompt_master.inference import model_choice

    unchanged = (gr.update(), gr.update(), gr.update())
    if not path:
        return (_runtime_line(),) + unchanged

    configuration = mc_llm_runtime.config()
    if configuration.model is not None and str(configuration.model) == str(path):
        return (_runtime_line(),) + unchanged
    if configuration.runtime is None:
        return (ui.state("Not set up", "warn",
                         "There is no llama.cpp runtime yet, so there is nothing to run a "
                         "model with. Set one up in Setup first."),
                gr.update(),
                gr.update(),
                ui.notice("There is no llama.cpp runtime yet, so there is nothing to run a "
                          "model with. Set one up in Setup first.", "warn"))

    try:
        chosen = mc_llm_files.resolve_model(path)
        model_choice.choose(mc_llm_paths.app_paths(), chosen.path, None)
        _follow_managed(chosen.path)
    except mc_llm_files.PathError as exc:
        return (ui.state("Not set up", "warn", str(exc)), gr.update(), gr.update(),
                ui.notice(str(exc), "warn"))
    except Exception as exc:
        return (ui.state("Failed", "error", ui.failure(exc)), gr.update(), gr.update(),
                ui.notice(ui.failure(exc), "error"))

    # The running server holds the weights it was started with.
    mc_llm_runtime.runtime.stop()
    logger.info("Model Chain: LLM Studio — model set to %s", chosen.path.name)
    notes = list(chosen.notes) + _projector_hint(chosen.path)
    updated = mc_llm_runtime.config()
    return (_runtime_line(), str(chosen.path), _estimator_html(),
            _model_line(updated, notes))


def _load_model(progress=gr.Progress()):
    """Start llama-server on what is recorded, and report where it landed.

    A generator, so the chip can say Loading before the load and Loaded after
    it. Gradio streams a handler's yields, which is the only way a control can
    describe a state it is still in.

    The one press that makes the tab usable again after an Unload, and the one
    that answers "is it ready?" without sending a message to find out. It asks
    the runtime for a client and throws the client away: starting the server is
    the whole of the work, and every placement decision, every reduction and
    every note comes back on the report either way.
    """
    import mc_llm_runtime

    logger.info("Model Chain: LLM Studio — Load pressed")
    # Yielded before the work rather than after it: reading twenty gigabytes off
    # a disk is the one press here long enough that a button which looks like it
    # did nothing gets pressed again.
    yield _runtime_line(LOADING), gr.update(), gr.update()
    try:
        # The same caption the backbone switch uses, for the same reason: an
        # Intel GPU start compiles llama.cpp's kernels first, and minutes of
        # "Starting llama-server…" at nothing reads as a hang.
        progress(0, desc=(_update_caption()
                          or f"Starting llama-server…{_compiling_suffix()}"))
        mc_llm_runtime.runtime.client()
    except Exception as exc:
        logger.warning("Model Chain: llama-server could not be started: %s", ui.failure(exc))
        logger.debug("Model Chain: the llama-server start failed", exc_info=True)
        yield (ui.state("Failed", "error", ui.failure(exc)),
               _residency_html(), _estimator_html())
        return
    yield _runtime_line(), _residency_html(), _estimator_html()


def _update_caption() -> str:
    """The one-time llama.cpp update's caption, when Load will make it first."""
    try:
        import mc_llm_runtime
        import mc_llm_setup

        return mc_llm_setup.update_caption(mc_llm_runtime.runtime.configuration().runtime)
    except Exception:
        logger.debug("Model Chain: could not read the update caption", exc_info=True)
        return ""


def _compiling_suffix() -> str:
    """``" compiling kernels…"`` for an Intel GPU start, and ``""`` otherwise."""
    try:
        import mc_llm_managed_models

        note = mc_llm_managed_models._compiling_note()
        return f" {note}" if note else ""
    except Exception:
        logger.debug("Model Chain: could not read the start caption", exc_info=True)
        return ""


def _unload_model():
    """Stop llama-server, releasing every byte of VRAM it held.

    And then stop anything else of ours still holding some. "Unload" is a
    request for the card back, and until now it could only reach the one server
    this WebUI has a handle to -- so a server that had outlived its parent went
    on holding fifteen gigabytes while this button correctly reported there was
    nothing to stop. See :func:`mc_llm_runtime.strays`. It is done here, from a
    press, rather than at startup, because two WebUIs sharing a card would each
    see the other's server as a stray.
    """
    import mc_llm_runtime

    logger.info("Model Chain: LLM Studio — Unload pressed")
    failed = ""
    # Every runtime, not just the shared one. Unload is a request for the card
    # back, and with a role configured separately there is more than one server
    # holding part of it -- the ones this button used to leave running were then
    # counted as strays by the sweep below and killed anyway, which got to the
    # right end state by calling live servers lost.
    for found in mc_llm_runtime.registry.all():
        if not found.running():
            continue
        try:
            found.stop()
        except Exception:
            logger.warning("Model Chain: llama-server could not be stopped", exc_info=True)
            failed = "llama-server could not be stopped — see the console."

    stopped, freed = _release_strays()
    if failed:
        return ui.notice(failed, "error"), _residency_html()
    if stopped:
        return _stray_notice(stopped, freed), _residency_html()
    return _runtime_line(), _residency_html()


def _release_strays() -> tuple[int, int]:
    """Stop stray servers. A failure here never costs the Unload its answer."""
    import mc_llm_runtime

    try:
        return mc_llm_runtime.release_strays()
    except Exception:
        logger.warning("Model Chain: could not look for stray llama-server processes",
                       exc_info=True)
        return 0, 0


def _stray_notice(stopped: int, freed: int) -> str:
    """What Unload says when it found something the runtime had lost track of.

    Said out loud rather than done quietly: a process this WebUI did not know
    about was holding the card, and somebody who has just spent an afternoon
    wondering where their VRAM went is owed the sentence.
    """
    servers = "server" if stopped == 1 else "servers"
    amount = f", releasing {freed / _GB:.1f} GB" if freed else ""
    return ui.state("Unloaded", "idle",
                    f"Also stopped {stopped} stray llama-server {servers} left running by an "
                    f"earlier session{amount}.")


# --------------------------------------------------------------------------- #
# Status (section 14)
# --------------------------------------------------------------------------- #


LOADING = "Loading…"
"""What the chip says between pressing Load and the server answering."""


def _runtime_line(label: str | None = None) -> str:
    """The runtime's state, in one word.

    ``label`` overrides what it says without changing what it knows, which is
    how Load shows :data:`LOADING` while it is still loading -- the state a
    status can only report by being told, because nothing has changed yet.
    """
    try:
        return _runtime_state(label)
    except Exception:
        logger.warning("Model Chain: the LLM status line could not be drawn", exc_info=True)
        return ui.state("Unavailable", "error", "See the console for the traceback.")


def _runtime_state(label: str | None = None) -> str:
    import mc_llm_runtime

    state = mc_llm_runtime.runtime.status()
    detail = _runtime_detail(state)

    if label:
        # "busy" and not "info": the only thing that overrides the chip is a
        # state it was told about because nothing has happened yet, and every
        # one of them is a state something is happening *in*.
        return ui.state(label, "busy", detail)
    if not state["configured"]:
        # Which of the two is missing decides what to do about it, so the
        # tooltip says which -- the chip only has room to say that neither is
        # the reason the model is not running.
        missing = ("a llama.cpp runtime and a model" if not state["has_runtime"]
                   else "a model")
        return ui.state("Not set up", "warn",
                        f"LLM Studio needs {missing}. Open Setup.")
    return ui.state("Loaded" if state["running"] else "Unloaded",
                    "info" if state["running"] else "idle", detail)


def _device_detail(state) -> str:
    """The recorded device, and what it was chosen to do with the weights.

    Naming the card alone reads the same in all three modes, and the mode is
    the thing somebody watching their VRAM fill up needs to see: a mixed-mode
    install that is holding twenty gigabytes is a bug, and one that says
    "gpu" beside the same card is doing what it was told.
    """
    from prompt_master.core.models import CPU_MODE, MIXED_MODE

    name = state["device"] or "unknown"
    mode = str(state.get("mode", "")).strip().casefold()
    if state.get("backend") == "sycl":
        # Never "VRAM": the memory behind an Intel GPU is the system's.
        return f"{name} — Intel GPU (SYCL), model in shared system memory"
    if mode == MIXED_MODE:
        return f"{name} — mixed, weights in system RAM"
    if mode == CPU_MODE:
        return f"{name} — CPU, no card used"
    return name


def _runtime_detail(state=None) -> str:
    """Everything the chip used to say, for its tooltip and for Setup.

    Kept whole rather than trimmed: it is the answer to "loaded as what?", and
    the only reason it is not on screen is that it is not the question anybody
    asks of a status bar forty times an hour.
    """
    import mc_llm_runtime

    state = state if state is not None else mc_llm_runtime.runtime.status()
    if not state["configured"]:
        missing = ("a llama.cpp runtime and a model" if not state["has_runtime"]
                   else "a model")
        return f"LLM Studio needs {missing}. Open Setup."

    parts = [f"Model: {state['quantization'] or state['model'] or 'unknown'}",
             f"Device: {_device_detail(state)}",
             "Server: running" if state["running"] else "Server: stopped"]
    if state["running"] and state["resident_bytes"]:
        parts.append(f"VRAM: {ui.gigabytes(state['resident_bytes'])}")
    report = state["report"]
    reported = (getattr(getattr(report, "offload", None), "footprint_bytes", 0)
                if report is not None else 0)
    if state["running"] and state.get("backend") == "sycl" and reported > 0:
        # What llama.cpp itemised in its own log, which is what this placement's
        # next start is priced at. See ``mc_llm_runtime._calibrate_shared_memory``.
        parts.append(f"Shared system memory: {ui.gigabytes(reported)}, "
                     f"as llama.cpp reported it")
    elif (state["running"] and state.get("backend") == "sycl" and report is not None
            and report.estimate is not None):
        # The figure a CUDA placement prints as VRAM, in the words this memory
        # deserves: an estimate, because nothing outside the process can
        # measure how much of the shared pool a SYCL server took.
        parts.append(f"Shared system memory: about "
                     f"{ui.gigabytes(report.estimate.resident_bytes)} (estimated)")
    if report is not None and report.placement is not None:
        parts.append(f"Context: {ui.tokens(report.placement.context)}")
    # Which mechanism produced the tokens, named rather than implied. Section 9
    # Which mechanism produced the tokens, named rather than implied: a preset
    # is what was asked for and not an answer, and a Fast request that ended up
    # on ordinary decoding has to read as ordinary decoding here.
    if state.get("running") and state.get("accelerator") not in (None, "", "none"):
        parts.append(f"Accelerator: {state['accelerator']}")
    # What llama.cpp said, not what it was asked for. The two agreeing is the
    # answer to "is it really all on the GPU?", and that question is only ever
    # asked by somebody whose replies are slower than they should be.
    if report is not None and report.offload.known:
        parts.append(f"llama.cpp: {report.offload.describe()}")
    # Three answers rather than two, because there are three states (section
    # 4). A backbone with no projector says so; one that has a projector and
    # has not needed it yet says that the cost has not been paid; one that has
    # loaded it says so, which is the line that explains where a gigabyte and a
    # third of the card went.
    if not state["sees"]:
        parts.append("No vision projector")
    elif state.get("vision_loaded"):
        parts.append("Vision loaded")
    elif state.get("running"):
        parts.append("Vision on first image")
    return " · ".join(parts)


def _measured_speed() -> str:
    """What llama.cpp timed for the most recent request, or ""."""
    import mc_llm_runtime

    try:
        return mc_llm_runtime.runtime.speed_note()
    except Exception:
        logger.debug("Model Chain: could not read llama.cpp's timings", exc_info=True)
        return ""


def _log_path() -> str:
    """Where llama-server writes. Asked for by name often enough to be a function."""
    try:
        return str(mc_llm_paths.app_paths().logs / "llama-server.log")
    except Exception:
        logger.debug("Model Chain: could not work out the LLM log path", exc_info=True)
        return "unknown"


def _wangp_line() -> tuple:
    """WanGP's line for the residency panel, or nothing. See :func:`mc_wangp.describe`."""
    try:
        import mc_wangp

        said = mc_wangp.describe()
    except Exception:
        logger.debug("Model Chain: could not describe WanGP for the panel", exc_info=True)
        return ()
    return (f"<li>{ui.escape(said)}</li>",) if said else ()


def _where(card: int | None) -> str:
    """A physical card as a display name, or ``""`` when there is nothing to name.

    Empty rather than "the card" on purpose: on the ordinary single-GPU
    installation there is one card and naming it adds nothing, so the lines
    below read exactly as they always did. On a two-card machine the name is
    the most important word in the sentence.
    """
    return f"GPU {card}" if card is not None else ""


def _activity_text(status) -> str:
    """Everything running, as one sentence naming each processor.

    "Image generation on GPU 0; a conversation reply on GPU 1" -- which is the
    state the target machine was assembled to produce, and which the panel
    could not previously say, because there was one active workload and it was
    whichever of the two happened to hold the broker's lock.
    """
    running = status.activities or ((status.active,) if status.active else ())
    if not running:
        return "nothing"
    return "; ".join(entry.describe() for entry in running)


def _armed_text() -> str:
    """Whether the next generation would have to load anything. See :mod:`mc_arm`."""
    try:
        import mc_arm

        return mc_arm.readiness().describe()
    except Exception:
        logger.debug("Model Chain: could not read the pipeline's readiness", exc_info=True)
        return "unknown"


def _residency_html() -> str:
    """The detailed residency view (section 14), kept out of the main UI."""
    try:
        return _residency_table()
    except Exception:
        logger.warning("Model Chain: the residency view could not be drawn", exc_info=True)
        return ui.notice("Residency information unavailable — see the console.", "warn")


def _residency_table() -> str:
    import mc_llm_runtime

    status = mc_broker.status()
    state = mc_llm_runtime.runtime.status()

    rows = []
    for entry in status.residencies:
        rows.append(
            f"<tr><td>{ui.escape(entry.label)}</td>"
            f"<td>{ui.escape(entry.family)}</td>"
            f"<td>{ui.escape(_where(entry.card) or '—')}</td>"
            f"<td>{ui.gigabytes(entry.bytes)}</td>"
            f"<td>{ui.escape(mc_broker.RANK_LABELS.get(entry.effective_rank, '?'))}</td></tr>")
    if not rows:
        rows.append('<tr><td colspan="5">Nothing is registered as VRAM-resident.</td></tr>')

    owners = ", ".join(status.owners) or "nothing"
    named = _where(status.card)
    # Shown only when there is one, because on a single-card machine the line
    # would be a permanent "0.0 GB elsewhere" about a card that does not exist.
    elsewhere = ((f"<li>LLM VRAM on other cards: "
                  f"{ui.gigabytes(status.llm_bytes_elsewhere)} — not part of this card's "
                  f"budget and not a candidate for its reclaim</li>",)
                 if status.llm_bytes_elsewhere > 0 else ())
    warm = (f"; {ui.gigabytes(status.image_warm_ram)} held as warm image cache"
            if status.image_warm_ram > 0 else "")
    # The other card's owner, when there is one. Said only when Mini Paint's
    # WanGP integration is in this process, because on every other installation
    # the line would be a permanent sentence about a program that is not there.
    wangp = _wangp_line()
    summary = [
        # First, and spelled out: the top bar's chip says "Loaded" and this is
        # where "loaded as what?" is answered. The chip's tooltip carries the
        # same sentence, but a tooltip is not somewhere anybody reads carefully.
        f"<li>LLM runtime: {ui.escape(_runtime_detail(state))}</li>",
        f"<li>Mode: <b>{ui.escape(mc_broker.label_for(mc_broker.MODES, status.mode))}</b></li>",
        # Stated rather than configured, because it is no longer a choice: the
        # LLM is never the reason a checkpoint leaves the card.
        "<li>Placement rule: <b>the image model keeps its VRAM; the LLM uses what is "
        "spare</b></li>",
        # Named, because on a two-card machine an unlabelled "VRAM: 4.2 GB
        # free" beside "LLM: 19 GB" describes a card that is over-subscribed by
        # fifteen gigabytes and a machine where neither card is short of
        # anything (section 21.1). Every physical-memory figure here says which
        # pool it is about.
        f"<li>{ui.escape(f'{named} ' if named else '')}VRAM: "
        f"{ui.gigabytes(status.free_vram)} free of {ui.gigabytes(status.total_vram)}, "
        f"{ui.gigabytes(status.reserve)} reserved</li>",
        f"<li>VRAM owners{ui.escape(f' on {named}' if named else '')}: "
        f"{ui.escape(owners)}</li>",
        *elsewhere,
        *wangp,
        f"<li>Host RAM: {ui.gigabytes(status.free_ram)} available, "
        f"{ui.gigabytes(status.ram_reserve)} reserved{warm}</li>",
        # A list, because two things really can be running at once now: an
        # image generation on one card and a conversation on another. A single
        # "Active workload" line could not say that, and saying it is part of
        # the requirement rather than a nicety (section 14.1).
        f"<li>Active: {ui.escape(_activity_text(status))}</li>",
        f"<li>Pipeline: {ui.escape(_armed_text())}</li>",
        # Where the file is, always, whether or not anything has gone wrong
        # with it. It is the one thing in this panel that a user has to be
        # able to find on a day when the panel itself is not enough.
        f"<li>llama-server log: <code>{ui.escape(_log_path())}</code></li>",
    ]
    # The measurement, not the plan. Everything above this line is what was
    # decided; this is what it produced, and the two have differed by a factor
    # of forty while every line of the plan read "all layers on the GPU".
    measured = _measured_speed()
    if measured:
        summary.append(f"<li>Last reply: <b>{ui.escape(measured)}</b></li>")
    # The image card's, matching the free/total figures above it. Asking about
    # the machine and printing the answer under one card's heading is exactly
    # the mix-up section 21.1 asks the panel to stop making.
    scope = status.card if status.card is not None else mc_broker.ANY_CARD
    stray = mc_broker.unaccounted_bytes(card=scope)
    if stray > 0:
        # Named here as well as in the console, because this is the panel
        # somebody opens when a placement makes no sense, and VRAM held by
        # another process is the explanation that no row in the table below
        # can ever show.
        summary.append(f"<li><b>{ui.gigabytes(stray)}</b> "
                       f"{ui.escape(mc_broker.stray_explanation(scope))}.</li>")
    if state.get("running") and state.get("backend") == "sycl":
        # Section 11.4 of the Intel design intent: a status view has to tell
        # unified memory apart from VRAM, because the table below has no row
        # for it -- an Intel GPU's model memory is host RAM and is registered
        # nowhere as VRAM, which is exactly what keeps it off every card's
        # budget and out of every reclaim.
        summary.append("<li>Memory domain: <b>shared system memory</b> — the Intel GPU's "
                       "model memory is charged as host RAM, never as VRAM on any card</li>")
    report = state.get("report")
    if report is not None and report.placement is not None:
        summary.append(
            f"<li>LLM placement: {ui.escape(report.placement.describe())}, "
            f"{ui.tokens(report.placement.context)} token context"
            f"{' each' if report.placement.slots > 1 else ''}</li>")
    for text in (report.notes if report is not None else ()):
        summary.append(f"<li>Reported change: {ui.escape(text)}</li>")

    decisions = "".join(f"<li>{ui.escape(entry.text)}</li>"
                        for entry in reversed(mc_broker.decisions(8)))
    return (
        f'<div class="{ui.PREFIX}-residency">'
        f'<ul>{"".join(summary)}</ul>'
        f'<table class="{ui.PREFIX}-table"><thead><tr><th>Resident</th><th>Family</th>'
        f'<th>Device</th><th>VRAM</th><th>Rank</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'<h4>Recent decisions</h4><ul>{decisions or "<li>No decisions yet.</li>"}</ul>'
        f'</div>'
    )


# --------------------------------------------------------------------------- #
# Setup mode
# --------------------------------------------------------------------------- #


def _setup_panel() -> dict:
    """Setup mode: the runtime, the model, what fits, and what is resident.

    Only the things that are not plain values. Context sizing, the cache types,
    the residency mode and the release behaviour were all controls
    here once and are now Forge settings, because every one of them describes
    the installation rather than the click being made -- the same test that put
    the VRAM reserve and the progress theme on the Settings page. What is left
    is the four things a Settings page cannot draw: a file dialog, a download,
    an estimate and a table.
    """
    import mc_llm_browse
    import mc_llm_runtime
    import mc_llm_setup

    configuration = mc_llm_runtime.config()

    with gr.Row(elem_classes=ui.classes("workspace")):
        with gr.Column(scale=2, min_width=320):
            # The runtime comes first because it is first: a model cannot be
            # chosen until there is something to run it with, and the panel
            # used to offer the second step without the first.
            gr.Markdown("#### llama.cpp runtime")
            # Asked once and reused: each call stats the state file and walks
            # the runtime directory, and the panel wants three answers from it.
            found = _runtime_status()
            choices = _device_choices()
            # Which configuration the controls below are editing. First rather
            # than last because everything under it means something different
            # depending on the answer, and a control that changes what the
            # controls beneath it are about belongs above them.
            role = gr.Radio(
                label="Configure for", choices=_role_choices(), value=mc_llm_roles.SHARED,
                elem_id=ui.ident("settings", "role"))
            role_notice = gr.HTML(_role_line(mc_llm_roles.SHARED),
                                  elem_id=ui.ident("settings", "role-line"))
            runtime_notice = gr.HTML(_runtime_setup_line(found))
            runtime_path = gr.Textbox(
                label="llama-server", value=str(found.recorded or found.found or ""),
                placeholder="Path to llama-server, or to the folder holding it",
                elem_id=ui.ident("settings", "runtime"))
            mc_llm_browse.attach(runtime_path, suffixes=(), key="runtime",
                                 allow_folders=True, title="Choose llama-server",
                                 folder_title="Choose an unpacked llama.cpp release",
                                 fallback=_folder(mc_llm_setup.RUNTIME_DIRNAME))
            device = gr.Dropdown(
                label="Device", choices=choices, value=_current_device(choices),
                elem_id=ui.ident("settings", "device"))
            with gr.Row():
                use_runtime = gr.Button("Use this runtime", variant="primary", size="sm")
                detect_runtime = gr.Button("Detect", size="sm")
                fetch_runtime = gr.Button("Download the pinned build", size="sm",
                                          interactive=found.downloadable)
                follow_shared = gr.Button("Follow the installation", size="sm")

            # The catalogue sits between the runtime and the path boxes because
            # that is the order somebody new goes through them in: get a
            # llama.cpp, get a model, and only then -- if ever -- go looking for
            # one of their own. Putting it after the boxes would have made the
            # curated route the fallback for people who had already read the
            # harder one.
            gr.Markdown("#### Managed backbones")
            gr.Markdown(
                "A short list of models this extension was tested against. Each one downloads "
                "its exact weights and its matching vision projector into "
                f"{_managed_folder()}, verifies every byte against a checksum stored in the "
                "extension, and runs at settings chosen for it — so choosing one is the whole "
                "of the decision. Anything already downloaded is used from disk rather than "
                "fetched again. Your own GGUFs are never moved or deleted, and the boxes "
                "below still take one.",
                elem_classes=ui.classes("hint"))
            catalogue = gr.Dropdown(
                label="Backbone", choices=_managed_choices(), value=_managed_current(),
                elem_id=ui.ident("settings", "managed"))
            managed_notice = gr.HTML(_managed_line(_managed_current()),
                                     elem_id=ui.ident("settings", "managed", "state"))
            with gr.Row():
                managed_use = gr.Button(_managed_action(_managed_current()), variant="primary",
                                        size="sm", elem_id=ui.ident("settings", "managed", "use"))
                managed_refresh = gr.Button("↻ Refresh", size="sm")

            gr.Markdown("#### Which model runs")
            gr.Markdown(
                "A model can live anywhere on the machine — it is read, not started, so it "
                "does not have to be copied in. Press Browse for a file dialog, or paste a "
                "path; a folder is as good as a file when it holds one model. Anything under "
                f"the models folder ({_models_folder()}) is also offered in the chooser in the "
                "model sheet, so it can be switched to without coming back here.",
                elem_classes=ui.classes("hint"))
            model_path = gr.Textbox(
                label="GGUF model", value=str(configuration.model or ""),
                placeholder="Path to a .gguf file, or to the folder holding it",
                elem_id=ui.ident("settings", "model"))
            mc_llm_browse.attach(model_path, key="model", title="Choose a GGUF model",
                                 fallback=_folder("models"))
            mmproj_path = gr.Textbox(
                label="Vision projector (optional)", value=str(configuration.mmproj or ""),
                placeholder="Path to an mmproj .gguf, or empty for a text-only model",
                elem_id=ui.ident("settings", "mmproj"))
            mc_llm_browse.attach(mmproj_path, key="mmproj", fallback=_folder("models"),
                                 title="Choose a vision projector")
            with gr.Row():
                apply_model = gr.Button("Use this model", variant="primary", size="sm")
                suggest = gr.Button("Find the projector beside it", size="sm")
            model_notice = gr.HTML(_model_line(configuration))

            # Performance sits under the model rather than beside the runtime,
            # because it is a question about *this backbone*: which
            # accelerators exist at all is a property of the catalogue entry.
            gr.Markdown("#### Performance")
            gr.Markdown(
                "How the language model decodes, and who owns the card while it does — two "
                "settings rather than one. A preset writes both; the controls under "
                "**Advanced** are what actually runs, so MTP with cooperative memory is "
                "reachable there, and it is the combination that gets the faster decoder "
                "without giving the language model priority over the image side.",
                elem_classes=ui.classes("hint"))
            preset = gr.Radio(
                label="Performance", choices=_preset_choices(),
                value=_performance_preset(), elem_id=ui.ident("settings", "preset"))
            performance_notice = gr.HTML(
                _performance_line(), elem_id=ui.ident("settings", "performance"))
            with gr.Accordion("Advanced", open=False,
                              elem_id=ui.ident("settings", "performance", "advanced")):
                accelerator = gr.Dropdown(
                    label="Acceleration", choices=_accelerator_choices(),
                    value=_performance_axes()[0],
                    elem_id=ui.ident("settings", "accelerator"))
                memory_priority = gr.Dropdown(
                    label="Memory priority", choices=_priority_choices(),
                    value=_performance_axes()[1],
                    elem_id=ui.ident("settings", "priority"))
        with gr.Column(scale=3, min_width=360):
            gr.Markdown("#### What fits")
            estimator = gr.HTML(_estimator_html(), elem_id=ui.ident("settings", "estimator"))
            estimate_now = gr.Button("Re-estimate", size="sm")

            gr.Markdown("#### Residency")
            residency = gr.HTML(_residency_html(), elem_id=ui.ident("settings", "residency"))
            refresh_residency = gr.Button("Refresh", size="sm")

            gr.Markdown("#### Everything else")
            gr.Markdown(_settings_pointer(), elem_classes=ui.classes("hint"))

    # -- wiring ----------------------------------------------------------- #

    use_runtime.click(fn=_apply_runtime, inputs=[runtime_path, device, role],
                      outputs=[runtime_notice, runtime_path, model_notice, role_notice],
                      queue=False)
    detect_runtime.click(fn=_detect_runtime, inputs=[role],
                         outputs=[runtime_notice, runtime_path], queue=False)
    fetch_runtime.click(fn=_download_runtime, inputs=[device, role],
                        outputs=[runtime_notice, runtime_path])
    role.change(fn=_switch_role, inputs=[role],
                outputs=[role_notice, runtime_path, device, model_path, mmproj_path],
                queue=False)
    follow_shared.click(fn=_follow_shared, inputs=[role],
                        outputs=[role_notice, runtime_path, device, model_path,
                                 mmproj_path], queue=False)

    apply_model.click(fn=_apply_model, inputs=[model_path, mmproj_path, role],
                      outputs=[model_notice, estimator, model_path, mmproj_path],
                      queue=False)
    suggest.click(fn=_suggest_projector, inputs=[model_path],
                  outputs=[mmproj_path, model_notice], queue=False)

    # ``input`` rather than ``change``, for the reason the model chooser uses
    # it: this code refills the dropdown after a download, and ``change`` fires
    # on the refill -- which would redraw the state line for whatever the
    # refill happened to select.
    _picked(catalogue)(fn=_managed_line_and_action, inputs=[catalogue],
                       outputs=[managed_notice, managed_use], queue=False)
    managed_refresh.click(fn=_refresh_managed, inputs=[catalogue],
                          outputs=[catalogue, managed_notice, managed_use], queue=False)
    # Queued, and the only handler here that is: this one downloads eight
    # gigabytes and then restarts llama-server, and it yields as it goes.
    applied = managed_use.click(
        fn=_use_managed, inputs=[catalogue],
        outputs=[managed_notice, managed_use, model_path, mmproj_path, model_notice,
                 estimator, residency])

    preset.change(fn=_apply_preset, inputs=[preset, role],
                  outputs=[performance_notice, accelerator, memory_priority], queue=False)
    for control in (accelerator, memory_priority):
        _picked(control)(fn=_apply_axes, inputs=[accelerator, memory_priority, role],
                         outputs=[performance_notice, preset], queue=False)
    # Changing which configuration is being edited moves the performance
    # controls with everything else: a Creative Writer on a 3090 and a Spatial
    # Composer on a 5090 can hold different answers here, and a panel that kept
    # showing the installation's would be editing one and displaying the other.
    role.change(fn=_switch_performance, inputs=[role],
                outputs=[preset, accelerator, memory_priority, performance_notice],
                queue=False)

    estimate_now.click(fn=lambda: _estimator_html(), outputs=[estimator], queue=False)
    refresh_residency.click(fn=_residency_html, outputs=[residency], queue=False)

    return {"residency": residency, "estimator": estimator, "model": model_path,
            "mmproj": mmproj_path, "notice": model_notice, "runtime": runtime_path,
            "managed": catalogue, "managed_applied": applied,
            "preset": preset, "accelerator": accelerator, "priority": memory_priority}


# --------------------------------------------------------------------------- #
# Performance: one preset, and the two settings it stands for
# --------------------------------------------------------------------------- #
#
# The presets are on top because they are what somebody actually wants to say --
# "as fast as this machine can go" is a sentence, and "MTP with LLM priority"
# is a configuration. The two controls under them are the same choices spelled
# out, and they are *authoritative*: a preset writes them and then has no
# further existence, so the combination no preset offers -- MTP with
# cooperative memory, the faster decoder without giving the language model
# priority over the image side -- is reachable by moving one dropdown.


def _switch_performance(role):
    """Show the performance settings of whichever configuration is being edited."""
    import mc_llm_accel

    chosen = mc_llm_roles.named(role)
    found = mc_llm_accel.settings(chosen)
    selected = found.preset if found.preset != mc_llm_accel.PRESET_CUSTOM else None
    return (gr.update(value=selected), gr.update(value=found.accelerator),
            gr.update(value=found.memory_priority), _performance_line(chosen))


def _performance_preset(role: str = "") -> str:
    import mc_llm_accel

    return mc_llm_accel.settings(role).preset


def _performance_axes(role: str = "") -> tuple[str, str]:
    import mc_llm_accel

    found = mc_llm_accel.settings(role)
    return found.accelerator, found.memory_priority


def _preset_choices() -> list[tuple[str, str]]:
    import mc_llm_accel

    return [(label, value) for value, label in mc_llm_accel.PRESETS]


def _accelerator_choices() -> list[tuple[str, str]]:
    """Auto, None and MTP, with the one this backbone lacks marked.

    Marked rather than hidden. An entry missing from the list is
    indistinguishable from a build that never had one, and somebody who has
    read the release notes and cannot find the control has no way to tell which
    of the two happened -- so it is offered, it says what is missing, and
    choosing it reports what ran rather than saying nothing.
    """
    import mc_llm_accel

    advertised = _advertised()
    offered = []
    for value, label in mc_llm_accel.ACCELERATORS:
        if value == mc_llm_accel.ACCEL_MTP and not getattr(advertised, "mtp", None):
            label = f"{label} — not in this backbone"
        offered.append((label, value))
    return offered


def _priority_choices() -> list[tuple[str, str]]:
    import mc_llm_accel

    return [(label, value) for value, label in mc_llm_accel.PRIORITIES]


def _advertised():
    """What the configured backbone says it can be accelerated with, or ``None``."""
    import mc_llm_runtime

    try:
        return mc_llm_runtime._advertised_accelerators(mc_llm_runtime.config())
    except Exception:
        logger.debug("Model Chain: could not read the backbone's accelerators", exc_info=True)
        return None


def _performance_line(role: str = "") -> str:
    """What the current settings will do, and what stands in the way.

    Three sentences at most: what the preset means, what is missing before it
    can mean it, and what the last run actually did. The middle one is the
    reason this is computed rather than written down -- "Fast LLM" is a promise
    about a backbone's own heads, and a panel that made it without checking
    whether this backbone has any would be making it falsely.
    """
    try:
        import mc_llm_accel
        import mc_llm_runtime

        configuration = mc_llm_runtime.config(role)
        found = mc_llm_accel.settings(role)
        said = [mc_llm_accel.PRESET_DETAIL.get(
            found.preset, f"{found.describe()}.")]

        chosen = mc_llm_runtime.accelerator_choice(configuration)
        kind = "info"
        if chosen.refused:
            said.append(chosen.refusal)
            kind = "warn"
        elif chosen.accelerator != found.accelerator and found.forced:
            said.extend(chosen.notes)
            kind = "warn"
        elif found.accelerator == mc_llm_accel.ACCEL_AUTO:
            said.append(f"Auto would use {mc_llm_accel.short_label(chosen.accelerator)} "
                        f"for this backbone right now.")
        ran = _accelerator_ran()
        if ran:
            said.append(ran)
        return ui.notice(" ".join(part for part in said if part), kind)
    except Exception:
        logger.warning("Model Chain: the performance line could not be drawn", exc_info=True)
        return ui.notice("Performance settings unavailable — see the console.", "warn")


def _accelerator_ran() -> str:
    """What the running server is actually doing, measured rather than promised.

    Section 14 forbids hard-coded sample speeds, so there are none: this line
    is empty until llama.cpp has timed a request, and what it then shows is
    that timing and the acceptance rate beside it. An accelerated run whose
    drafted tokens are mostly rejected is slower than ordinary decoding, and
    this is the only place that is visible.
    """
    import mc_llm_runtime

    state = mc_llm_runtime.runtime.status()
    if not state.get("running"):
        return ""
    plan = state["report"].plan
    parts = [f"Running: {plan.describe()}"]
    prompt, reply = mc_llm_runtime.runtime.speed()
    if reply > 0:
        parts.append(f"measured {reply:.1f} tokens/s")
    accepted = mc_llm_runtime.runtime.speculation().describe()
    if accepted:
        parts.append(accepted)
    return " · ".join(parts) + "."


def _apply_preset(preset, role=""):
    """Write a preset, and show the two controls it moved."""
    import mc_llm_accel

    found = mc_llm_accel.remember(role=role, preset=preset)
    return (_performance_line(role), gr.update(value=found.accelerator),
            gr.update(value=found.memory_priority))


def _apply_axes(accelerator, memory_priority, role=""):
    """Write the advanced controls, and show which preset they now name."""
    import mc_llm_accel

    found = mc_llm_accel.remember(role=role, accelerator=accelerator,
                                  memory_priority=memory_priority)
    # ``custom`` is not one of the radio's choices, so a combination no preset
    # names clears the selection rather than lighting up a preset that would
    # apply different values if pressed.
    selected = (found.preset if found.preset != mc_llm_accel.PRESET_CUSTOM else None)
    return _performance_line(role), gr.update(value=selected)


def _models_folder() -> str:
    try:
        return str(mc_llm_paths.models_root())
    except Exception:
        logger.debug("Model Chain: could not read the models folder", exc_info=True)
        return "the models folder"


# --------------------------------------------------------------------------- #
# Managed backbones
# --------------------------------------------------------------------------- #


DOWNLOAD_AND_USE = "Download & Use"
USE = "Use"


def _managed_folder() -> str:
    try:
        return str(mc_llm_paths.managed_models_root())
    except Exception:
        logger.debug("Model Chain: could not read the managed models folder", exc_info=True)
        return "the managed models folder"


def _managed_choices() -> list[tuple[str, str]]:
    """The catalogue as Gradio choices, grouped in the label.

    Gradio 4's Dropdown has no optgroup, so the catalogue's grouping survives
    as a prefix -- the convention :func:`mc_llm_ui.grouped_choices` already
    established for the style lists. The rest of each entry (the size, the
    family, whether it is downloaded) is on the line under the box rather than
    in it: six entries whose labels all run to eighty characters is a list
    nobody can scan.
    """
    try:
        import mc_llm_managed_models as managed

        return [(f"{model.group} · {model.label}" if model.group else model.label,
                 model.identifier)
                for model in managed.catalogue()]
    except Exception:
        # Section 18: a failure in the LLM half must not cost the tab. An empty
        # catalogue draws an explanation and the path boxes below it still work.
        logger.warning("Model Chain: the managed backbone catalogue is unavailable",
                       exc_info=True)
        return []


def _managed_current() -> str | None:
    """The entry to open the dropdown on: the active backbone, or the first.

    Never nothing, when there is a catalogue. A dropdown that opens empty
    reads as a list that failed to load, and the first entry is the
    recommended one by construction.
    """
    try:
        import mc_llm_managed_models as managed

        chosen = managed.selection()
        entries = managed.catalogue()
        if chosen.managed and any(model.identifier == chosen.identifier for model in entries):
            return chosen.identifier
        return entries[0].identifier if entries else None
    except Exception:
        logger.debug("Model Chain: could not read the managed backbone selection",
                     exc_info=True)
        return None


def _managed_status(identifier):
    """One catalogue entry's status, or ``None`` when there is no such entry."""
    import mc_llm_managed_models as managed

    if not identifier:
        return None
    try:
        return managed.status(managed.entry(str(identifier)))
    except managed.ManagedError:
        return None
    except Exception:
        logger.debug("Model Chain: could not read the managed backbone status", exc_info=True)
        return None


def _managed_line(identifier) -> str:
    """The line under the dropdown: what this backbone is, and where it stands.

    Deliberately the four things a choice turns on -- role, size, family, and
    whether it is already on disk -- plus a link to the model card. Nothing
    about temperature, top-k, min-p, cache types or templates appears here or
    anywhere else in Setup: those are the profile's, they were decided when the
    entry was written, and putting them on screen would turn a choice of
    backbone back into the settings page this replaces.
    """
    if not _managed_available():
        return ui.notice(
            "The managed model catalogue could not be read, so only the boxes below are "
            "available. This extension's files may be incomplete — the console has the "
            "detail.", "warn")
    import mc_llm_managed_models as managed

    found = _managed_status(identifier)
    if found is None:
        return ui.notice("Choose a backbone to see what it is and whether it is downloaded.")

    kind = "info"
    if found.state in (managed.SUPERSEDED, managed.PARTIAL):
        kind = "warn"
    line = f"{found.model.describe()} · {found.state}"
    if found.detail:
        line = f"{line} — {found.detail}"
    return ui.notice(line, kind) + _managed_source(found.model)


def _managed_source(model) -> str:
    """The model card, as a link.

    Required rather than decorative: these are somebody else's weights under
    somebody else's licence, and a catalogue that downloads eight gigabytes
    without saying whose they are is not one to ship.
    """
    if not model.source_url:
        return ""
    return (f'<div class="{ui.PREFIX}-hint">Source: '
            f'<a href="{ui.escape(model.source_url)}" target="_blank" rel="noopener">'
            f'{ui.escape(model.source_url)}</a></div>')


def _managed_available() -> bool:
    return bool(_managed_choices())


def _managed_action(identifier) -> str:
    """What the button says: one press, and the label tells you what it costs."""
    found = _managed_status(identifier)
    return USE if found is not None and found.ready else DOWNLOAD_AND_USE


def _managed_line_and_action(identifier):
    return _managed_line(identifier), gr.update(value=_managed_action(identifier))


def _refresh_managed(identifier):
    """Re-read the registry and the folder, without downloading anything.

    For the case the catalogue cannot cover on its own: files deleted by hand,
    a bundle moved in from another install, an extension updated while the tab
    was open.
    """
    import mc_llm_managed_models as managed

    try:
        managed.registry(refresh=True)
    except managed.ManagedError:
        logger.warning("Model Chain: the managed model registry could not be re-read",
                       exc_info=True)
    choices = _managed_choices()
    value = identifier if any(value == identifier for _, value in choices) else _managed_current()
    return (gr.update(choices=choices, value=value),) + _managed_line_and_action(value)


def _use_managed(identifier, progress=gr.Progress()):
    """Download the chosen backbone if it is not here, then make it the one in use.

    A generator, because this is the longest press in the extension: it can be
    twenty minutes of transfer, a minute of hashing and a restart of
    llama-server, and a button that looks inert for any of that gets pressed
    again. Every yield is a real state -- Downloading, Verifying, Installing,
    Starting -- rather than a spinner.

    The two halves are separate transactions on purpose. A download that fails
    changes nothing at all: the model that was running is still running, still
    selected, and the bytes that did arrive are kept so pressing again carries
    on from there. Only a fully verified bundle is ever applied, and only then
    is the resident model touched.
    """
    import mc_llm_managed_models as managed

    unchanged = (gr.update(),) * 5
    if not identifier:
        yield (ui.notice("Choose a backbone first.", "warn"), gr.update()) + unchanged
        return

    try:
        model = managed.entry(str(identifier))
    except managed.ManagedError as exc:
        yield (ui.notice(ui.failure(exc), "error"), gr.update()) + unchanged
        return

    found = managed.status(model)
    if not found.ready:
        yield (ui.working(f"Downloading {model.label} — {model.describe()}"),
               gr.update(interactive=False)) + unchanged
        try:
            managed.download(
                model.identifier,
                on_status=lambda text: progress(0, desc=text),
                on_progress=lambda fraction: progress(fraction))
        except managed.ManagedError as exc:
            logger.warning("Model Chain: %s could not be downloaded: %s", model.label,
                           ui.failure(exc))
            yield (ui.notice(ui.failure(exc), "error"),
                   gr.update(value=_managed_action(identifier), interactive=True)) + unchanged
            return
        except Exception as exc:
            logger.warning("Model Chain: the managed download failed", exc_info=True)
            yield (ui.notice(f"{model.label} could not be downloaded ({ui.failure(exc)}). "
                             f"Your current model is unchanged.", "error"),
                   gr.update(value=_managed_action(identifier), interactive=True)) + unchanged
            return

    yield (ui.working(f"Starting {model.label}…"), gr.update(interactive=False)) + unchanged
    try:
        managed.use(model.identifier, on_status=lambda text: progress(0, desc=text))
    except managed.Busy as exc:
        yield (ui.notice(ui.failure(exc), "warn"),
               gr.update(value=_managed_action(identifier), interactive=True)) + unchanged
        return
    except Exception as exc:
        logger.warning("Model Chain: %s could not be applied", model.label, exc_info=True)
        yield ((ui.notice(ui.failure(exc), "error"),
                gr.update(value=_managed_action(identifier), interactive=True))
               + _managed_boxes())
        return

    logger.info("Model Chain: LLM Studio — managed backbone %s is now in use", model.identifier)
    yield ((_managed_line(identifier), gr.update(value=USE, interactive=True))
           + _managed_boxes())


def _managed_boxes():
    """The manual half of the panel, refreshed after a switch.

    The path boxes are not decoration here: a user who has just applied a
    managed backbone and then looks at "GGUF model" should see the file that is
    actually running, not the one that was there before they pressed the
    button. Two controls disagreeing about which model is loaded is how a
    working switch reads as a broken one.
    """
    import mc_llm_runtime

    configuration = mc_llm_runtime.config()
    return (str(configuration.model or ""), str(configuration.mmproj or ""),
            _model_line(configuration), _estimator_html(), _residency_html())


def _settings_pointer() -> str:
    """Where the plain values went, named so nobody has to go looking.

    Written out rather than left implicit: a control that used to be on this
    panel and is not any more is indistinguishable, from the reader's side,
    from a control that was removed.
    """
    return (
        "Context sizing and buffer, the key/value cache types, the VRAM residency mode, what "
        "happens when the LLM and an image model do not both fit, what the image side gets "
        "back, the LLM data directory and the models folder are all on the WebUI's "
        "**Settings** page, under **Model Chain**. They describe this installation rather "
        "than this click, so the host stores them with the rest of its configuration and "
        "they survive a restart."
    )


def _model_line(configuration, notes=()) -> str:
    """What is set up to run, and anything that was decided on the way there.

    ``notes`` carries what :mod:`mc_llm_files` had to work out from what was
    typed — a folder resolved to the one model in it, a shard corrected to the
    first, a name matched case-insensitively. None of those is an error and all
    of them are things somebody should be told happened, because the path now
    recorded is not the path they entered.
    """
    if configuration.runtime is None:
        return ui.notice("Set up a llama.cpp runtime above before choosing a model.", "warn")
    if configuration.model is None:
        return ui.notice("No model chosen yet. Enter the path to a .gguf file, or press "
                         "Browse.", "warn")
    # "Available", not "loaded". The two are different facts and saying the
    # second about the first is what the old line did: a projector this
    # installation knows about is not a projector any llama-server has read.
    # Which of them is resident is a question about a running process, and the
    # status chip beside the Load button is where that is answered.
    line = (f"{_model_name(configuration)} · "
            f"{'vision available' if configuration.sees else 'text only'}")
    return ui.notice(" ".join([line] + [str(note) for note in notes]))


def _model_name(configuration) -> str:
    """What to call the model that is set up, in one phrase.

    A managed bundle's file on disk is called ``model.gguf`` -- fixed, because
    a publisher's filename is not a thing to join onto a path -- so the
    filename alone would tell a reader nothing at all here. The catalogue's own
    label is what they chose and what they should see; a hand-picked file keeps
    its filename, which is what they chose in that case.
    """
    name = configuration.model.name
    if not getattr(configuration, "managed_id", ""):
        return name
    try:
        import mc_llm_managed_models

        return f"{mc_llm_managed_models.entry(configuration.managed_id).label} (managed)"
    except Exception:
        logger.debug("Model Chain: could not name the managed backbone", exc_info=True)
        return name


# --------------------------------------------------------------------------- #
# Runtime setup
# --------------------------------------------------------------------------- #


def _folder(name: str):
    """A folder under the install root, for a picker to open at.

    Best-effort: the pickers fall back to the first of
    :func:`mc_llm_files.places` when the root cannot be read, which is the
    right answer on an installation that has not been set up yet.
    """
    try:
        return mc_llm_paths.data_root() / name
    except Exception:
        logger.debug("Model Chain: could not read the LLM data directory", exc_info=True)
        return None


def _runtime_status():
    import mc_llm_setup

    try:
        return mc_llm_setup.status()
    except Exception:
        logger.debug("Model Chain: could not read the runtime status", exc_info=True)
        return mc_llm_setup.RuntimeStatus(None, None, False, "")


def _runtime_setup_line(found=None) -> str:
    """What is missing, and which of the three routes will fix it."""
    found = found if found is not None else _runtime_status()
    if found.ready:
        return ui.notice(f"Runtime: {found.recorded}")
    if found.adoptable:
        return ui.notice(
            f"A llama.cpp build is already in place at {found.found} but is not recorded. "
            f"Press Detect to use it.", "warn")

    root = mc_llm_paths.data_root()
    routes = [
        f"LLM Studio keeps its runtime and models in {root}.",
        "Point the box below at a llama.cpp release you already have and press "
        "Use this runtime — it will be copied in.",
    ]
    if found.downloadable:
        routes.append("Or press Download the pinned build to fetch and verify one.")
    else:
        routes.append(found.detail)
    routes.append(
        "Already have a Prompt Master install? Set the Model Chain LLM data directory "
        "setting (or PROMPT_MASTER_ROOT) to its root and reuse it whole."
    )
    return ui.notice(" ".join(routes), "warn")


def _device_choices() -> list[tuple[str, str]]:
    """Every device the install can be pinned to, labelled and keyed.

    Keyed by :func:`device_token` rather than by the card's index, because a
    CUDA card is offered twice — once holding the weights, once in mixed mode —
    and two options sharing one value are one option as far as a dropdown is
    concerned. That is not cosmetic: it is what made choosing mixed mode record
    a full offload of the same card, so the setting that exists to keep VRAM
    free filled it instead.
    """
    import mc_llm_setup

    try:
        return [(mc_llm_setup.describe_device(found), mc_llm_setup.device_token(found))
                for found in mc_llm_setup.devices()]
    except Exception:
        logger.debug("Model Chain: could not list devices", exc_info=True)
        return []


def _role_choices() -> list[tuple[str, str]]:
    """What the Configure-for selector offers.

    The installation first, because it is what every mode that is not one of
    the roles runs on and what an unsplit role inherits -- somebody who never
    opens this selector is configuring the thing they have always configured.
    The roles follow in :data:`mc_llm_roles.ROLES` order, which is pipeline
    order, so the menu reads the way the Image Pipeline does.
    """
    return [("Installation (shared)", mc_llm_roles.SHARED),
            *((mc_llm_roles.LABELS[role], role) for role in mc_llm_roles.ROLES)]


def _role_line(role: str) -> str:
    """Whether ``role`` is split, and what that currently costs or buys.

    The one place the shared-runtime tradeoff is stated in the UI. Section 10.2
    asks for it to be visible rather than hidden behind invented scheduling:
    roles on one server switch system prompts, and switching system prompts
    re-reads the prefix.

    Written for however many roles there are. The sentences used to name
    Creative and Spatial by hand and to speak of "the other role", which stopped
    having a referent the day a third one arrived; what a role shares with, and
    with whom it competes, is asked of the registry instead.
    """
    import mc_llm_runtime

    chosen = mc_llm_roles.named(role)
    try:
        shared = mc_llm_runtime.registry.shared()
        where = mc_llm_runtime.registry.contending()
        partners = mc_llm_runtime.registry.partners(chosen) if chosen else ()
    except Exception:
        logger.debug("Model Chain: could not describe the role runtimes", exc_info=True)
        return ""

    everyone = mc_llm_roles.describe(mc_llm_roles.ROLES)
    if not chosen:
        if shared:
            return ui.notice(f"{everyone} all follow this configuration, so they share "
                             "one llama-server. Switching between them re-reads the "
                             "system prompt — configure one of them separately to stop "
                             "that, or give them a server each in Settings → Model Chain "
                             "without changing anything else.")
        return ui.notice("At least one role is configured separately. Changes here "
                         "still apply to Prompt Studio, Conversation and MiniMax.")

    label = mc_llm_roles.LABELS[chosen]
    if not _role_is_split(chosen):
        return ui.notice(f"{label} follows the installation. Record a runtime here to give "
                         f"it hardware of its own; it keeps its own prompt cache only once "
                         f"something differs.")
    if partners:
        return ui.notice(f"{label} is configured separately but resolves to the same "
                         f"runtime as {mc_llm_roles.describe(partners)}, so they still "
                         f"share one llama-server. Settings → Model Chain can give them "
                         f"one each instead.")
    if where:
        policy = mc_llm_runtime.resolved_sharing(where)
        wording = ("take turns — one stops before another starts"
                   if policy == mc_llm_runtime.SHARE_TAKE_TURNS
                   else "coexist — every server stays up and they compete")
        pool = "system RAM" if where == mc_llm_runtime.POOL_SYSTEM_RAM else where.upper()
        return ui.notice(f"{label} has its own runtime. More than one role's server is in "
                         f"{pool}, so they {wording}. Change that in Settings → Model "
                         f"Chain.")
    return ui.notice(f"{label} has its own runtime and its own prompt cache, in different "
                     f"memory from the other roles.")


def _role_is_split(role: str) -> bool:
    from prompt_master.core.config import read_json

    try:
        state = read_json(mc_llm_paths.app_paths().state_file)
    except (OSError, ValueError):
        state = {}
    return mc_llm_roles.split(role, state)


def _switch_role(role):
    """Re-point the runtime controls at ``role``'s configuration."""
    import mc_llm_runtime

    chosen = mc_llm_roles.named(role)
    configuration = mc_llm_runtime.config(chosen)
    choices = _device_choices()
    return (_role_line(chosen),
            gr.update(value=str(configuration.runtime or "")),
            gr.update(choices=choices, value=_current_device(choices, chosen)),
            gr.update(value=str(configuration.model or "")),
            gr.update(value=str(configuration.mmproj or "")))


def _follow_shared(role):
    """Clear ``role``'s overrides so it inherits the installation again."""
    import mc_llm_setup

    chosen = mc_llm_roles.named(role)
    if not chosen:
        return (ui.notice("The installation is what the roles follow; there is nothing to "
                          "reset here. Choose a role first.", "warn"),
                gr.update(), gr.update(), gr.update(), gr.update())
    try:
        mc_llm_setup.forget_role(chosen)
    except Exception as exc:
        return (ui.notice(ui.failure(exc), "error"),
                gr.update(), gr.update(), gr.update(), gr.update())
    return _switch_role(chosen)


def _current_device(choices=None, role: str = "") -> str | None:
    """The dropdown value for the device the install is recorded as using."""
    import mc_llm_runtime

    configuration = mc_llm_runtime.config(mc_llm_roles.named(role))
    choices = _device_choices() if choices is None else choices
    values = [value for _, value in choices]
    token = _recorded_token(configuration)
    if token in values:
        return token
    return values[0] if values else None


def _recorded_token(configuration) -> str:
    """The menu value the recorded device answers to.

    The backend first: an Intel device records ``gpu`` as its mode like any
    full offload, and ``gpu:0`` names whichever CUDA card is numbered zero.
    Then Mixed Minimum, which shares Aggressive's mode and is told apart by one
    field -- the same recovery ``mc_llm_setup.configured_device`` makes, and
    without it the dropdown showed a Minimum installation as Aggressive.
    """
    import mc_llm_setup
    import mc_llm_sycl

    if getattr(configuration, "uses_sycl_compute", False):
        return f"{mc_llm_sycl.TOKEN_PREFIX}:{configuration.gpu_index}"
    if getattr(configuration, "expert_minimum", False) and getattr(
            configuration, "uses_cuda_compute", False):
        return f"{mc_llm_setup.MINIMUM_PREFIX}:{configuration.gpu_index}"
    return f"{_recorded_mode(configuration)}:{configuration.gpu_index}"


def _recorded_mode(configuration) -> str:
    """Which of the three ways the recorded device is being used."""
    from prompt_master.inference.device_detection import recorded_mode

    return recorded_mode(configuration.mode, configuration.device, configuration.gpu_layers)


def _device_for(value):
    """The detected device the dropdown's value refers to."""
    import mc_llm_setup

    found = mc_llm_setup.device_for_token(value, mc_llm_setup.devices())
    return found if found is not None else mc_llm_setup.preferred_device()


def _apply_runtime(path, device_value, role=""):
    """Adopt the build at ``path`` and record it, with the device beside it.

    The panel's first step, and also the only way to change the device -- so an
    empty box is not a missing answer when there is already a runtime in place.
    It means "this one", and the button is then doing the other half of its
    job: recording which device the model runs on. Making somebody re-enter a
    path to switch to mixed mode is how a device change turned into a runtime
    replacement, and a runtime replacement is the operation that can fail.
    """
    import mc_llm_runtime
    import mc_llm_setup

    source = mc_llm_files.to_path(path)
    if source is None:
        source = mc_llm_setup.recorded_runtime() or mc_llm_setup.detect()
        if source is None:
            return (ui.notice("Enter the path to llama-server, or to the folder holding it, "
                              "or press Browse to find it.", "warn"),
                    gr.update(), gr.update(), gr.update())
    else:
        try:
            source = mc_llm_files.resolve_runtime(source).path
        except mc_llm_files.PathError as exc:
            # Not an error in the sense the panel colours red: nothing was
            # attempted and the sentence says what to do instead.
            return ui.notice(str(exc), "warn"), gr.update(), gr.update(), gr.update()

    # Stopped *before* the copy, not after it, and only when there is a copy.
    # The running server holds the build it was started with -- on Windows it
    # holds every DLL beside it open, and adopting a build from elsewhere
    # replaces that whole folder, so a server still up made the copy fail with
    # "[WinError 5] Access is denied: ...\\runtime\\cublas64_12.dll". A build
    # already in place is not copied at all, and unloading a model to record a
    # device beside it would cost a reload for nothing.
    chosen = mc_llm_roles.named(role)
    if not mc_llm_setup.in_place(source):
        # Every runtime, not just the shared one: adopting a build copies files
        # that a running server on any role may be holding open.
        for found in mc_llm_runtime.registry.all():
            found.stop()
    try:
        executable, note = mc_llm_setup.adopt(source)
        mc_llm_setup.record(executable, _device_for(device_value), role=chosen)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error"), gr.update(), gr.update(), gr.update()

    where = f" for {mc_llm_roles.LABELS[chosen]}" if chosen else ""
    return (ui.notice(f"{note} Runtime recorded{where}."), str(executable),
            _model_line(mc_llm_runtime.config(chosen)), _role_line(chosen))


def _detect_runtime(role=""):
    """Record a build already sitting under the install root."""
    import mc_llm_setup

    found = mc_llm_setup.detect()
    if found is None:
        return (ui.notice(f"No llama-server found under "
                          f"{mc_llm_paths.data_root() / mc_llm_setup.RUNTIME_DIRNAME}.",
                          "warn"),
                gr.update())
    try:
        mc_llm_setup.record(found, role=mc_llm_roles.named(role))
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error"), gr.update()
    return ui.notice(f"Found and recorded {found}."), str(found)


def _download_runtime(device_value, role="", progress=gr.Progress()):
    """Fetch the pinned build. Weights are not downloaded here."""
    import mc_llm_runtime
    import mc_llm_setup

    # Before the download rather than after it, for the reason ``_apply_runtime``
    # stops first: extracting the pinned build replaces a runtime folder, and a
    # running server holds the files in it open. Every runtime, because the
    # family being installed may be the one another role is running.
    for found in mc_llm_runtime.registry.all():
        found.stop()
    try:
        chosen = _device_for(device_value)
        executable = mc_llm_setup.download(
            chosen,
            on_status=lambda text: progress(0, desc=text),
            on_progress=lambda fraction: progress(fraction))
        mc_llm_setup.record(executable, chosen, role=mc_llm_roles.named(role))
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error"), gr.update()

    return ui.notice(f"Downloaded and recorded {executable}."), str(executable)


def _apply_model(model, mmproj, role=""):
    """Point the install at a different GGUF, without re-provisioning anything.

    Four outputs rather than two: the two path boxes are written back with what
    was actually recorded. A user who pasted a folder, or a quoted path, or the
    third shard of a split model has just had it turned into something else,
    and the box they typed into is where they will look to find out what.
    """
    import mc_llm_runtime
    from prompt_master.inference import model_choice

    chosen_role = mc_llm_roles.named(role)
    unchanged = (gr.update(), gr.update(), gr.update())
    if mc_llm_runtime.config(chosen_role).runtime is None:
        # Checked here so the answer names something in this tab. Upstream's own
        # refusal ends "Run Models and Hardware setup first", which is a Qt
        # wizard this extension does not have -- a dead end rather than an
        # instruction.
        return (ui.notice("There is no llama.cpp runtime yet, so there is nothing to run a "
                          "model with. Set one up under llama.cpp runtime above first.",
                          "warn"),) + unchanged

    try:
        chosen = mc_llm_files.resolve_model(model)
        projector = mc_llm_files.resolve_projector(mmproj, chosen.path)
    except mc_llm_files.PathError as exc:
        return (ui.notice(str(exc), "warn"),) + unchanged
    except Exception as exc:
        return (ui.notice(ui.failure(exc), "error"),) + unchanged

    # A managed bundle picked out of these boxes keeps the projector the
    # catalogue declares for it, and only when the boxes named none. Not a
    # filename guess -- see mc_llm_vision.projector_for_model and invariant I-8:
    # it is the exact artifact the bundle was downloaded and hash-verified with,
    # and losing it here is what left the installation knowing a multimodal
    # backbone was selected while reporting that it had no eyes.
    trusted = mc_llm_vision.projector_for_model(chosen.path) if projector is None else None

    try:
        if chosen_role:
            import mc_llm_setup

            mc_llm_setup.record_model(
                chosen.path, projector.path if projector is not None else trusted,
                role=chosen_role)
        else:
            model_choice.choose(mc_llm_paths.app_paths(), chosen.path,
                                projector.path if projector is not None else None)
            _follow_managed(chosen.path)
    except Exception as exc:
        return (ui.notice(ui.failure(exc), "error"),) + unchanged

    # The running server holds the weights it was started with, so it is
    # stopped rather than left to answer as the previous model. The role's own
    # server when a role was named, and every one of them otherwise: the
    # installation's model is what an unsplit role is running too.
    if chosen_role:
        mc_llm_runtime.registry.for_role(chosen_role).stop()
    else:
        for found in mc_llm_runtime.registry.all():
            found.stop()
    notes = list(chosen.notes) + list(projector.notes if projector is not None else ())
    if projector is None and trusted is not None:
        notes.append(f"{trusted.name} is this backbone's own vision projector and stays "
                     f"associated with it. It is loaded the first time a request actually "
                     f"carries an image, not before.")
    elif projector is None:
        notes.extend(_projector_hint(chosen.path))
    updated = mc_llm_runtime.config(chosen_role)
    return (_model_line(updated, notes), _estimator_html(),
            str(chosen.path), str(updated.mmproj or ""))


def _follow_managed(path) -> None:
    """Make the recorded source agree with the path just recorded. Never raises.

    Called by both manual routes -- the chooser in the model sheet and the boxes
    in Setup -- because both of them can land on either kind of file. A managed
    bundle sits under the folder the chooser scans, so picking one there is
    ordinary rather than exotic, and it has to keep its profile; anything else
    has to lose it. See :func:`mc_llm_managed_models.follow_path`.

    Best-effort: a catalogue that will not load must not stop somebody choosing
    a model. The cost of failing quietly here is the previous source staying
    recorded, which the panel then reports.
    """
    try:
        import mc_llm_managed_models

        mc_llm_managed_models.follow_path(path)
    except Exception:
        logger.debug("Model Chain: could not update the managed backbone selection",
                     exc_info=True)


def _projector_hint(model) -> list[str]:
    """Mention a projector sitting beside a model chosen without one.

    Mentioned and not used: a projector has to match the model it was made for
    and a file name does not prove that it does, which is the vendored module's
    own reasoning for asking rather than inferring. What is unhelpful is saying
    nothing at all, because "text only" on a vision model reads as a bug.
    """
    from prompt_master.inference import model_choice

    try:
        found = model_choice.projector_beside(model)
    except Exception:
        logger.debug("Model Chain: could not look for a projector", exc_info=True)
        return []
    if found is None:
        return []
    return [f"{found.name} sits beside it and may be its vision projector — press Find the "
            f"projector beside it to use it."]


def _suggest_projector(model):
    from prompt_master.inference import model_choice

    try:
        chosen = mc_llm_files.resolve_model(model)
    except mc_llm_files.PathError as exc:
        return gr.update(), ui.notice(str(exc), "warn")
    found = model_choice.projector_beside(chosen.path)
    if found is None:
        return gr.update(), ui.notice(
            f"No projector was found beside that model. {chosen.path.parent} holds nothing "
            f"named mmproj or projector — a text-only model simply has none.", "warn")
    return str(found), ui.notice(f"Suggested {found.name} — check it belongs to this model, "
                                 f"then press Use this model.")


# --------------------------------------------------------------------------- #
# The estimator panel (section 12)
# --------------------------------------------------------------------------- #


def _estimator_html() -> str:
    """Section 12's table, plus the two hybrid answers it asks for.

    Everything shown is per model. When the header cannot be read the panel
    says so rather than filling the table with a constant.

    Wrapped, and the wrapper is the point. This is an output of *Use this
    model*, so anything it raises takes the whole handler down with it: the
    model is recorded, nothing on screen changes, and the only thing the user
    is told is the word "Error" in a toast. A panel that cannot draw a table
    has to say which panel and why, and let the rest of the click stand.
    """
    try:
        return _estimate_html()
    except Exception as exc:
        logger.warning("Model Chain: the context estimator could not be drawn", exc_info=True)
        return ui.notice(f"What fits could not be estimated: {ui.failure(exc)}", "error")


def _attention(described) -> str:
    """The shape the cache cost comes from, in one clause.

    Worth spelling out when it varies: a hybrid model's cache is a fraction of
    what its block count suggests, and a reader who sees "62 blocks" beside a
    small number has no other way to know why.
    """
    if described.uniform_attention:
        return f"{described.block_count} blocks × {described.head_count_kv} KV heads"
    return (f"{described.attending_blocks} of {described.block_count} blocks keep a cache, "
            f"up to {described.head_count_kv} KV heads each")


def _estimate_html() -> str:
    import mc_gguf
    import mc_llm_context
    import mc_llm_runtime

    configuration = mc_llm_runtime.config()
    if not configuration.model:
        return ui.notice("Choose a GGUF to see what context fits.", "warn")

    described = mc_gguf.describe(configuration.model)
    if described is None or not described.usable:
        return ui.notice(
            f"{configuration.model.name} does not describe its attention shape in its GGUF "
            f"header, so context capacity cannot be estimated for it. The context size you set "
            f"is still used.", "warn")

    # VRAM the running server is holding. It belongs on the free side of every
    # figure below, for the reason it belongs there in the negotiation itself:
    # a re-placement stops that server first, so its own footprint is not a
    # constraint on where it can go. A table drawn without this term reads a
    # loaded model as a card with no room on it, and reports that the model
    # currently answering at 7,168 tokens could not be given a context at all.
    ours = mc_llm_runtime.runtime.resident_bytes()
    if getattr(configuration, "uses_sycl_compute", False):
        # Unified memory: what the running server holds is host RAM a
        # re-placement gives back first, and it is what the table adds back.
        ours = max(int(mc_llm_runtime.runtime.host_ram_bytes() or 0), 0)

    try:
        # reclaim=False: this panel is drawn when the tab is built and whenever
        # the accordion opens, and drawing a table is not a reason to evict
        # anybody's checkpoint.
        negotiated = mc_llm_runtime.negotiate(configuration, described, reclaim=False,
                                              already_ours=ours)
    except Exception as exc:
        return ui.notice(ui.failure(exc), "error")

    placement = negotiated.placement
    estimate = negotiated.estimate
    per_token = estimate.kv_bytes_per_token
    reserve = mc_broker.safety_margin_bytes()
    free = mc_broker.device_free_vram_bytes() + ours
    image_resident = mc_broker.resident_bytes(mc_broker.FAMILY_IMAGE)
    uma = bool(getattr(configuration, "uses_sycl_compute", False))
    shared = None
    if uma:
        # The table is about shared system memory here, not about any card:
        # what is safe after the host reserve, plus what this server already
        # holds (a re-placement stops it first), and no image checkpoint to
        # compare against, because an Intel placement never displaces one.
        import mc_llm_sycl

        shared = mc_llm_sycl.budget(excluding=mc_llm_runtime.runtime)
        free = shared.safe + ours
        image_resident = 0

    rows = []
    for found in mc_llm_context.table(configuration.model, placement):
        capped = " (model ceiling)" if found.limited_by_model else ""
        rows.append(
            f"<tr><td>{ui.gigabytes(found.budget_bytes)}</td>"
            f"<td>{ui.tokens(found.theoretical)}</td>"
            f"<td>{ui.tokens(found.usable)}{capped}</td></tr>")

    # The two questions section 12 asks the same estimator to answer.
    keeping = mc_llm_context.automatic_buffer_bytes(free, estimate.weights_bytes,
                                                    reserve + estimate.compute_bytes)
    moving = mc_llm_context.automatic_buffer_bytes(free + image_resident, estimate.weights_bytes,
                                                   reserve + estimate.compute_bytes)
    with_image = mc_llm_context.capacity(configuration.model, placement, keeping, gguf=described)
    without_image = mc_llm_context.capacity(configuration.model, placement, moving, gguf=described)

    if uma:
        residency = [
            f"<li>Safe shared system memory now buys: <b>{ui.tokens(with_image.usable)}</b> "
            f"tokens</li>",
            *(f"<li>{ui.escape(line)}</li>" for line in mc_llm_sycl.detail_lines(found=shared)),
        ]
    else:
        residency = [
            f"<li>Keeping the current image model resident: "
            f"<b>{ui.tokens(with_image.usable)}</b> tokens</li>",
            # Not "if it were demoted": nothing here will ever demote it for
            # the LLM. It is what the card would give a language model on a
            # day when no checkpoint is loaded, which is a real state and a
            # fair comparison.
            f"<li>With no image model on the card: "
            f"<b>{ui.tokens(without_image.usable)}</b> tokens</li>",
        ]
    facts = [
        f"<li>Model ceiling: <b>{ui.tokens(described.context_length)}</b> tokens</li>",
        f"<li>Current context: <b>{ui.tokens(placement.context)}</b> tokens "
        f"({ui.gigabytes(estimate.kv_bytes)} of key/value cache)</li>",
        f"<li>Cost per token: {per_token:,.0f} bytes ({_attention(described)})</li>",
        f"<li>Weights on {'the Intel GPU, in shared system memory' if uma else 'the GPU'}: "
        f"{ui.gigabytes(estimate.weights_bytes)} "
        f"({ui.escape(placement.describe(described.block_count))})</li>",
        f"<li>Runtime reserve: {ui.megabytes(estimate.compute_bytes)} — "
        f"<b>{'calibrated from a real load' if estimate.calibrated else 'estimated'}</b></li>",
        *residency,
    ]
    if estimate.capped:
        facts.append(f"<li>Context is limited by the model's own ceiling, not by "
                     f"{'shared system memory' if uma else 'VRAM'}.</li>")
    if estimate.detail:
        facts.append(f"<li>{ui.escape(estimate.detail)}</li>")
    for text in negotiated.notes:
        facts.append(f"<li>Would be changed to fit: {ui.escape(text)}</li>")

    return (
        f'<div class="{ui.PREFIX}-estimator">'
        f'<ul>{"".join(facts)}</ul>'
        f'<table class="{ui.PREFIX}-table"><thead><tr><th>Context buffer</th>'
        f'<th>Theoretical tokens</th><th>Recommended</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        f'</div>'
    )
