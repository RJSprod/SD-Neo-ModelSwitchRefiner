"""The four boxes as typed, written into every picture and read back on a paste.

Added on 2026-12-11 at the user's word: "I want sv_prompt as a fallback. From now
on, when user creates an image, our extension should add its own field ... maybe
better yet msr_prompt_positive, msr_prompt_negative, and two more for literals!"

A picture's ``Prompt:`` line is the prompt the model was given: every
``__wildcard__`` drawn, the Literal boxes merged in. Pasting it back makes the same
picture only by luck, and never a new one of the same kind. So every generation
records the four boxes exactly as they were typed (:func:`record`):

* ``msr_prompt_positive`` -- the Prompt box;
* ``msr_prompt_negative`` -- the Negative Prompt box;
* ``msr_literal_positive`` -- the Literal box put in front of the prompt;
* ``msr_literal_negative`` -- the Literal box put after it.

Each is written only when its box held something, so an ordinary picture says
nothing of a box it left empty; a picture that has any of the four is one of ours,
and a box it does not name was empty. A paste (:func:`on_paste`, from
:func:`mc_saved_prompt.on_infotext_pasted`, after every other extension's hook) puts
each back in its own box, so the same seed draws the same lines again. A picture
whose prompt Creative Mode, Spatial Layout or Neutralize Prompt wrote keeps the rule
it always had (:mod:`mc_infotext`): its finished prompt is restored and the feature
switched off, because writing it again would not write the same words.

Img2Img has no Literal boxes (they are the Krea panel's, on Txt2Img alone), so a paste
there puts the literals where Txt2Img's hook put them, round the prompt as typed, and
its own ``[[...]]`` commands resolved as that hook resolved them
(:func:`prompt_without_boxes`, from :mod:`mc_saved_prompt`'s wrapper of Forge's
``connect_paste``): Send to img2img gives the words the picture was made with, as it
always did, with its wildcards to be drawn again.

A picture made before this round has none of the four. Its prompt as typed is read
from what other tools wrote, in this order (:func:`read`): Style Variables'
``sv_prompt`` and ``sv_negative`` (its extension writes the prompt it was handed,
which our engine, since this round, has not drawn yet: :mod:`mc_script_order`), then
Dynamic Prompts' ``Template`` and ``Negative Template``; else the recorded prompt.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("model_chain")

POSITIVE = "msr_prompt_positive"
NEGATIVE = "msr_prompt_negative"
LITERAL_POSITIVE = "msr_literal_positive"
LITERAL_NEGATIVE = "msr_literal_negative"
FIELDS = (POSITIVE, NEGATIVE, LITERAL_POSITIVE, LITERAL_NEGATIVE)
"""Every key this module writes, in the order the boxes stand."""

STYLE_VARS_PROMPT = "sv_prompt"
STYLE_VARS_NEGATIVE = "sv_negative"
"""Style Variables' keys (SirVeggie's extension-style-vars): the prompt it was handed."""

TEMPLATE = "Template"
NEGATIVE_TEMPLATE = "Negative Template"
"""Dynamic Prompts' keys for the prompt as typed, which it wrote for a picture whose
prompt held a wildcard."""

MSR = "msr"
STYLE_VARS = "sv_prompt"
DYNAMIC_PROMPTS = "template"
RECORDED = "prompt"
SOURCES = (MSR, STYLE_VARS, DYNAMIC_PROMPTS, RECORDED)
"""Where :func:`read` found the prompt as typed."""


def _text(value) -> str | None:
    """A prompt as Forge holds it: a string, or the first of a list (a batch that
    gave each picture its own); ``None`` for anything else."""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], str):
        return value[0]
    return None


def record(p, literal_positive=None, literal_negative=None) -> None:
    """Write the boxes as typed into ``p``'s infotext, each that held something.

    Called before anything changes the prompt: the Krea script's ``before_process``
    on Txt2Img, which holds the Literal boxes, and the wildcards script's on both
    tabs. The first write of a key wins, so the second call -- the wildcards
    script's, after the Krea script merged the literals in -- changes nothing it
    already wrote. Never raises."""
    try:
        params = getattr(p, "extra_generation_params", None)
        if not isinstance(params, dict):
            return
        values = ((POSITIVE, _text(getattr(p, "prompt", None))),
                  (NEGATIVE, _text(getattr(p, "negative_prompt", None))),
                  (LITERAL_POSITIVE, _text(literal_positive)),
                  (LITERAL_NEGATIVE, _text(literal_negative)))
        for key, value in values:
            if value and value.strip():
                params.setdefault(key, value)
    except Exception:
        logger.debug("Model Chain: the prompt as typed was not recorded", exc_info=True)


def _value(params, key: str) -> str | None:
    """``params[key]`` as text. Forge reads a value that looks like ``WxH`` as two
    keys (``key-1``, ``key-2``), so a prompt typed as ``512x768`` comes back so."""
    if key in params and params[key] is not None:
        return str(params[key])
    first, second = params.get(f"{key}-1"), params.get(f"{key}-2")
    if first is not None and second is not None:
        return f"{first}x{second}"
    return None


def transformed(params) -> bool:
    """Whether a picture's prompt was written by Creative Mode, Spatial Layout or
    Neutralize Prompt: restored as recorded, never as typed (:mod:`mc_infotext`)."""
    import mc_infotext

    return any(key in params for key in (mc_infotext.CREATIVE_MODE, mc_infotext.SPATIAL_MODE,
                                         mc_infotext.NEUTRALIZE_MODE))


def recorded(params) -> bool:
    """Whether a picture holds the boxes as typed: any of the four keys."""
    return any(_value(params, key) is not None for key in FIELDS)


def restores(params) -> bool:
    """Whether a paste puts the four boxes back as typed."""
    return isinstance(params, dict) and recorded(params) and not transformed(params)


def read(params) -> dict:
    """A picture's prompt as typed: ``{positive, negative, literal_positive,
    literal_negative, source}``.

    ``source`` says where it was found (:data:`SOURCES`); only ``msr`` keeps the
    Literal boxes apart -- before this round they were merged into what every other
    source recorded, and the literals here are empty."""
    params = params if isinstance(params, dict) else {}
    recorded_prompt = _value(params, "Prompt") or ""
    recorded_negative = _value(params, "Negative prompt") or ""
    if restores(params):
        return {"positive": _value(params, POSITIVE) or "",
                "negative": _value(params, NEGATIVE) or "",
                "literal_positive": _value(params, LITERAL_POSITIVE) or "",
                "literal_negative": _value(params, LITERAL_NEGATIVE) or "",
                "source": MSR}
    found = {"positive": recorded_prompt, "negative": recorded_negative,
             "literal_positive": "", "literal_negative": "", "source": RECORDED}
    if transformed(params):
        return found
    if _value(params, STYLE_VARS_PROMPT) is not None:
        found.update(positive=_value(params, STYLE_VARS_PROMPT), source=STYLE_VARS)
        if _value(params, STYLE_VARS_NEGATIVE) is not None:
            found["negative"] = _value(params, STYLE_VARS_NEGATIVE)
        return found
    if _value(params, TEMPLATE) is not None:
        found.update(positive=_value(params, TEMPLATE), source=DYNAMIC_PROMPTS)
        if _value(params, NEGATIVE_TEMPLATE) is not None:
            found["negative"] = _value(params, NEGATIVE_TEMPLATE)
    return found


def on_paste(params) -> str:
    """Put a picture's prompt as typed into the paste's Prompt and Negative prompt
    (:func:`read`); the two Literal boxes read :func:`pasted_literal`. Answers the
    source it used, or ``""`` when it left the paste as it was. Never raises."""
    try:
        if not isinstance(params, dict):
            return ""
        # A transformed picture reads as recorded (read), and is left as it was.
        found = read(params)
        if found["source"] == RECORDED:
            return ""
        changed = (params.get("Prompt") != found["positive"]
                   or params.get("Negative prompt", "") != found["negative"])
        params["Prompt"] = found["positive"]
        params["Negative prompt"] = found["negative"]
        if changed:
            # Once a paste, unless another extension's hook wrote the prompt again
            # in between: this runs once more after every hook (mc_saved_prompt).
            logger.info("Model Chain: a pasted picture's prompt was put back as it was typed "
                        "(%s)", {MSR: "its own record", STYLE_VARS: "Style Variables' record",
                                 DYNAMIC_PROMPTS: "Dynamic Prompts' record"}[found["source"]])
        return found["source"]
    except Exception:
        logger.debug("Model Chain: a pasted picture's prompt as typed was not read",
                     exc_info=True)
        return ""


def pasted_literal(params, which: str) -> str | None:
    """What a paste puts in a Literal box: the box as typed, ``""`` for one the
    picture left empty, when the picture holds the boxes as typed; ``None`` (left to
    the older rule) when it does not."""
    if not restores(params):
        return None
    key = LITERAL_POSITIVE if which == "positive" else LITERAL_NEGATIVE
    return _value(params, key) or ""


def prompt_without_boxes(params):
    """What a paste puts in the Prompt box of a tab with no Literal boxes (Img2Img):
    the prompt as typed, with the picture's Literal boxes and its ``[[...]]`` commands
    put where the Krea hook put them on Txt2Img (``prompt_master.krea.literals``), when
    it used either; else ``params["Prompt"]`` as the paste left it. Never raises."""
    prompt = params.get("Prompt") if isinstance(params, dict) else None
    try:
        if not restores(params) or not isinstance(prompt, str):
            return prompt
        import mc_infotext

        before = _value(params, LITERAL_POSITIVE) or ""
        after = _value(params, LITERAL_NEGATIVE) or ""
        if not (before.strip() or after.strip() or mc_infotext.LITERAL_COUNT in params):
            return prompt
        from prompt_master.krea import literals

        # The prompt as typed, not as the paste moved its LoRA tags: the hook merged
        # the boxes round what was typed (the caller moves the tags again after).
        typed = _value(params, POSITIVE) or ""
        parsed = literals.merge(literals.parse(typed), before, after)
        return literals.restore(parsed.clean_text, parsed)
    except Exception:
        logger.debug("Model Chain: a pasted prompt's literals were left as typed", exc_info=True)
        return prompt
