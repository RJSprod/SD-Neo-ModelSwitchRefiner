"""Shared helpers for the LLM Studio panels.

Small on purpose. The three modes are separate products (section 4) and are
built by separate modules; what they genuinely have in common is the handful of
conversions below, plus one rule about element identifiers that section 5 turns
into a compatibility requirement.

:func:`seed_box` is the one thing here that builds a control rather than
converting a value, and it is shared for a reason the panels cannot each solve
for themselves: the host restores seed boxes over what the panel asked for, and
in this tab it restores all of them from one entry. Its docstring has the
mechanism.

Element identifiers and theming
-------------------------------
Section 5 asks for stable, extension-owned ids and classes, extension-scoped
CSS, and no selectors that depend on Gradio's generated DOM. :func:`ident` and
:func:`classes` are how that is kept honest: every id this extension puts in
the page starts with ``mc-llm-``, every class does too, and ``style.css``
scopes all of it under ``#mc-llm-studio``. A theme that restyles Gradio's own
containers -- Lobe restyles a great many of them -- changes how these panels
look and cannot change what they *are*, because nothing here is selected by
what Gradio happened to call it.

Colours are the other half of that. Nothing below, and nothing in the CSS,
hard-codes a palette: the panels inherit ``var(--body-text-color)``,
``var(--background-fill-primary)``, ``var(--border-color-primary)`` and the
rest of Gradio's own custom properties, which is what makes a theme switch --
or a light/dark toggle -- flow through without this extension being told.
"""

from __future__ import annotations

import logging
from pathlib import Path

import mc_log_shown

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

PREFIX = "mc-llm"

CHOSEN_TRIGGER = "always_last"
"""How a control's keeping event is sent while the last one is still on its
way, in every LLM Studio panel. Gradio 4.40's own default for ``input``,
``submit`` and ``release`` is ``once``: every event fired while one is pending
is dropped, so a number typed into a slider's box -- one ``input`` a key --
kept its first digit ("0" of "0.9"), and a second choice made on a slow
connection never reached the server while the screen showed it.
``always_last`` sends the latest once the pending one answers, one at a time,
so the value kept is the last one the person left. An action that must not
run twice (a switch, a download, a move) keeps ``once``."""

_GB = 1024**3
_MB = 1024**2


def _changes_nothing(answer) -> bool:
    """Whether ``answer`` is an update that says nothing: ``gr.update()``."""
    return isinstance(answer, dict) and not (set(answer) - {"__type__"})


def together(event, *steps, **options):
    """One event of Gradio's for several parts of the page drawn from one press.

    ``steps`` are ``(fn, inputs, outputs)``, run in turn and answered at once. Every
    event costs the whole page, not the parts it writes: Gradio 4.40 goes over every
    component there is as an event goes out and again as it lands, about 90 ms each
    time on a page of 3,900 components, which is what Forge's is with this extension
    in it. The Conversation pop-up drew itself with eleven events a press and a change
    of workspace with four (2026-12-24: "the UI chugs in this tab"; docs/07 §95.6), so
    parts drawn from the same press go through here.

    A step that fails leaves its own parts as they were and says so in the log; the
    others are drawn. A part two steps write takes the later one's answer, unless that
    changes nothing.
    """
    inputs, outputs, placed = [], [], []

    def place(held: list, part) -> int:
        for position, one in enumerate(held):
            if one is part:
                return position
        held.append(part)
        return len(held) - 1

    for fn, reads, writes in steps:
        placed.append((fn, [place(inputs, one) for one in reads],
                       [place(outputs, one) for one in writes]))

    def drawn(*values):
        import gradio as gr

        answers = [gr.update() for _ in outputs]
        for fn, reads, writes in placed:
            try:
                answer = fn(*(values[position] for position in reads))
                found = [answer] if len(writes) == 1 else list(answer) if writes else []
                if len(found) != len(writes):
                    raise ValueError(f"{len(found)} parts answered for {len(writes)}")
            except Exception:
                logger.error("Model Chain: a part of LLM Studio could not be drawn (%s)",
                             getattr(fn, "__name__", "a view"), exc_info=True)
                continue
            for position, one in zip(writes, found):
                if not _changes_nothing(one):
                    answers[position] = one
        return answers[0] if len(answers) == 1 else tuple(answers) if answers else None

    drawn.steps = tuple(steps)
    drawn.__name__ = "together_" + "_".join(
        getattr(fn, "__name__", "view").strip("_<>") for fn, _, _ in steps)
    options.setdefault("queue", False)
    return event(fn=drawn, inputs=inputs, outputs=outputs, **options)


def ident(*parts: str) -> str:
    """A stable, extension-owned element id: ``mc-llm-<part>-<part>``."""
    return "-".join((PREFIX,) + tuple(str(part).strip("-") for part in parts if part))


def classes(*names: str) -> list[str]:
    """Extension-owned class names, for CSS that a theme cannot accidentally match."""
    return [f"{PREFIX}-{name}" for name in names]


def seed_box(*, info: str, value=None, label: str = "Seed", **kwargs):
    """A seed control that opens on the value the panel asked for.

    That second clause is the whole reason this exists rather than five loose
    ``gr.Number`` calls, and it is not a Gradio matter. Forge keeps a
    ``ui-config.json`` of every labelled component a script builds and writes
    the stored value back over the one the script asked for. That is right for
    a slider somebody has tuned and wrong for a seed, whose default *is* "draw
    a fresh one" -- a restored seed is a generator that repeats itself until
    the user notices the box and changes it.

    It went wrong here in a way worth naming, because the key is
    ``<path>/<label>/value`` and ``modules/ui_loadsave.py`` grows that path at
    Tabs and not at Columns or Rows. LLM Studio builds its four panels as
    sibling columns inside one tab, so every control labelled "Seed" in it
    collapses onto *one* entry: a single number, written once by an older
    build, pinned Prompt Studio, Conversation, MiniMax H3 and Krea together.
    Each panel's own resolver was correct and simply never reached -- the box
    handed it a real number, so the sentinel that means "draw one" never
    arrived, and the box sat there contradicting its own hint.

    ``do_not_save_to_config`` is the host's own opt-out, and it suppresses the
    *restore* rather than only the save: ``apply_field`` returns on the flag
    before it reads the stored value at all, so an entry already in the file
    goes inert the moment the control carries this. Nothing has to be found,
    edited or deleted -- which matters, because txt2img has its own controls
    labelled "Seed", the key format is the host's private detail, and the host
    rewrites that file itself.
    """
    import gradio as gr

    from prompt_master.core.models import RANDOM_SEED

    box = gr.Number(value=RANDOM_SEED if value is None else value, label=label,
                    precision=0, info=info, **kwargs)
    # An attribute rather than an argument: it is Forge's, not Gradio's, and a
    # host that does not have it simply does not read it.
    box.do_not_save_to_config = True
    return box


def choices(options) -> list[tuple[str, str]]:
    """``prompt_engine.options`` pairs as Gradio choices.

    The two libraries order the pair oppositely -- upstream keeps
    ``(value, label)`` because the value is the engine's key and the label is
    display text, and Gradio takes ``(label, value)``. Converting here rather
    than restating the lists is section 5 of the port brief carried over: the
    UI must not carry its own copies of the engine's option lists.
    """
    return [(label, value) for value, label in options]


def grouped_choices(groups) -> list[tuple[str, str]]:
    """Grouped style options flattened, with the group name kept in the label.

    Gradio 4's Dropdown has no optgroup, so upstream's grouping survives as a
    prefix rather than as structure. Losing the heading entirely would lose
    real information -- several style keys only make sense read under their
    group -- and inventing a nested control to keep it would be a worse trade.
    """
    flattened: list[tuple[str, str]] = []
    for group, options in groups:
        for value, label in options:
            flattened.append((f"{group} · {label}" if group else label, value))
    return flattened


ATTACHED = "attached image"
"""What a picture with no filename is called, in a transcript and in a history.

Gradio's image component decodes an upload and hands back the picture itself;
the name it was uploaded under is consumed inside that decode and is not part
of what a handler receives. So there is a name for the case, rather than an
empty string that would make the attachment marker vanish from the transcript
and leave nothing on screen to say a picture was ever attached.
"""


def data_url(picked) -> str | None:
    """A picked image as the data URL the prompt engine wants, or ``None``.

    Takes either shape Gradio can hand over: a decoded picture, which is what
    these panels ask for, or a path, which is what an API caller or an older
    component produces. The vendored preprocessor does the EXIF transpose, the
    RGB conversion, the 768px thumbnail and the JPEG encoding -- all of which
    the engine's vision policy depends on, and none of which is re-implemented
    here.
    """
    if picked is None or (isinstance(picked, (str, Path)) and not str(picked)):
        return None
    from prompt_master.imaging.preprocess import encode, image_data_url

    if isinstance(picked, (str, Path)):
        return image_data_url(Path(picked))
    return encode(picked)


def picked_name(picked) -> str:
    """What to call a picked image in a transcript, a history or a log line.

    Never the path. A full path is somebody's home directory, their username
    and often the name of the project they are working on, and none of that
    belongs in a saved history -- so a file contributes its basename and
    nothing else, and a decoded picture, which arrives with no name at all,
    contributes :data:`ATTACHED`.
    """
    if picked is None:
        return ""
    if isinstance(picked, (str, Path)):
        return Path(picked).name if str(picked) else ""
    return ATTACHED


def gigabytes(value: int | float) -> str:
    return f"{(value or 0) / _GB:.1f} GB"


def megabytes(value: int | float) -> str:
    return f"{(value or 0) / _MB:.0f} MB"


def tokens(value: int) -> str:
    return f"{int(value or 0):,}"


def escape(text: str) -> str:
    """HTML-escape text that is about to go into a status panel.

    Everything the panels put in HTML is either written by this extension or
    read out of a model file's metadata, and the second kind is somebody else's
    bytes. A GGUF's ``general.name`` is a free-text field.
    """
    import html

    return html.escape(str(text or ""))


def notice(text: str, kind: str = "info") -> str:
    """One line of status, as scoped HTML.

    ``kind`` is one of ``info``, ``warn`` or ``error`` and picks a class, never
    a colour: the colours live in ``style.css`` and are expressed against the
    host's own custom properties so a theme decides what "warn" looks like.

    A ``warn`` or ``error`` line is written to the log as well, once
    (:func:`mc_log_shown.shown`), named for the screen whose module asked for
    it -- the user's word: "it flashes some red text but you don't see it in
    logs?"
    """
    if kind in ("warn", "error"):
        mc_log_shown.shown(text, kind, where=mc_log_shown.surface_of(2, "LLM Studio"))
    return (f'<div class="{PREFIX}-notice {PREFIX}-notice-{kind}">'
            f'{escape(text)}</div>')


def _measured(progress) -> tuple[str, str]:
    """The class and the inline style of a line whose bar fills: a share from 0
    to 1, as far as llama-server has read a prompt (mc_llm_reading); nothing
    for anything else."""
    try:
        share = float(progress)
    except (TypeError, ValueError):
        return "", ""
    if share != share:
        return "", ""
    share = min(max(share, 0.0), 1.0)
    return f" {PREFIX}-measured", f' style="--{PREFIX}-reading: {share * 100:.1f}%"'


def working(text: str, kind: str = "info", progress=None) -> str:
    """A status line for something that is still happening.

    The same line :func:`notice` draws, plus one class. Everything the class
    turns on is drawn by ``style.css`` in space the line already occupies -- a
    two-pixel bar along its bottom edge -- because the one thing a progress
    indicator in a chat window must not do is push the conversation down every
    time a reply starts. It is deliberately indeterminate: nothing here knows
    how many tokens a reply will be, and a bar that fills to a number somebody
    invented is a worse answer than one that only claims the request is alive.

    Which lines get it is a decision about *truth*, not about decoration: a
    busy line is one a run is still working behind. "Reply complete." and
    "Cancelled." are not, and neither is an error -- a bar still sweeping under
    a finished run says the opposite of what the sentence beside it says.

    The text is wrapped rather than left bare so that the elapsed-time readout
    ``llm_studio.js`` adds has somewhere to sit that is not inside the
    sentence. Without that file the line reads exactly as it does here.

    The bar is an element rather than a ``::after`` on the line, for the reason
    the stylesheet gives about the host's own progress bar and its tests then
    hold the whole file to: a pseudo-element is somewhere a theme may already
    be drawing, and an element this extension created is somewhere no theme
    has ever heard of.

    ``progress``, a share from 0 to 1, is the one exception to the bar's
    indeterminacy, because it is not invented: llama-server reports how far it
    has read a prompt (mc_llm_reading), and while a reply waits on such a
    reading the bar fills to it rather than sweeps (2026-12-08: "I would like
    to have seen some sort of progress dialogue for that waiting").
    """
    measured, style = _measured(progress)
    return (f'<div class="{PREFIX}-notice {PREFIX}-notice-{kind} {PREFIX}-busy{measured}" '
            f'role="status"{style}>'
            f'<span class="{PREFIX}-busy-text">{escape(text)}</span>'
            f'<span class="{PREFIX}-busy-bar" aria-hidden="true"></span></div>')


def updating(text: str, progress=None) -> str:
    """A quiet line for work going on behind a finished one.

    The cache update after a change of emotion: nothing waits on it,
    so it is not :func:`working`'s busy line with its sweeping bar -- the info
    line, with a slow dot in front that the stylesheet pulses. Once llama-server
    has said how far it has read (``progress``, a share from 0 to 1), a thin bar
    along the line's foot fills to it.
    """
    measured, style = _measured(progress)
    bar = (f'<span class="{PREFIX}-busy-bar" aria-hidden="true"></span>' if measured else "")
    return (f'<div class="{PREFIX}-notice {PREFIX}-notice-info {PREFIX}-updating{measured}" '
            f'role="status"{style}><span class="{PREFIX}-updating-dot" aria-hidden="true"></span>'
            f'<span class="{PREFIX}-updating-text">{escape(text)}</span>{bar}</div>')


def state(label: str, kind: str = "info", detail: str = "") -> str:
    """The runtime's state as one word, with the detail on hover.

    A chip rather than a sentence. This sits in the model sheet above the
    chooser, and it is also what the state control in the shell bar and in
    Conversation's header say in one word; the sentence it replaced --
    "Model: Q4_K_M · Device: NVIDIA GeForce RTX 3090 (24575 MiB, 23304 MiB
    free) · Server: stopped" -- had to be read to learn one thing anybody
    glances at it for, which is whether the model is up. Worse, it was long
    enough to wrap the whole bar into ten lines and push the conversation off
    the bottom of the window.

    The detail is not thrown away, it is moved: ``title`` puts it a hover away,
    Setup's residency view has all of it, and the console has every state
    change with a timestamp.
    """
    tooltip = f' title="{escape(detail)}"' if detail else ""
    return (f'<div class="{PREFIX}-state {PREFIX}-state-{kind}"{tooltip}>'
            f'<span class="{PREFIX}-state-dot"></span>{escape(label)}</div>')


def failure(exc: BaseException) -> str:
    """An exception as something a user can act on.

    Deliberately not a traceback. The vendored layers raise sentences -- "this
    request carries an image and the model running has no vision projector",
    "configured model is missing: ..." -- and those sentences are the useful
    output. The traceback goes to the log, at WARNING, once
    (:func:`mc_log_shown.failed`): it used to be written at DEBUG, which the
    logger drops, so the red line was on the screen and nowhere else. A
    refusal or a lost connection is its sentence alone; the notice that then
    shows the words adds no second line.
    """
    text = str(exc).strip() or exc.__class__.__name__
    mc_log_shown.failed(text, exc, where=mc_log_shown.surface_of(2, "LLM Studio"))
    return text
