"""Wildcards drawn into a generation: each picture's ``__name__`` from its own seed.

What the sd-dynamic-prompts extension's ``process`` did for the user, without the
rest of it (:mod:`mc_wildcards` is how a name is drawn). Called from the ``process``
hook of ``scripts/model_chain_wildcards.py`` -- after Forge has built every
picture's prompt, styles applied, and every picture's seed, and before anything is
encoded or Forge's own *Remove Comments from Prompts* runs (Forge's built-in scripts
run after every extension's) -- and first thing in Model Chain's own ``process`` on a
chained generation, so the Stage 2 prompt it records is read from the drawn prompts.
The second call in a run returns at once (:data:`MARK`).

What is drawn, as Dynamic Prompts 2.x drew it, with one library a run:

* picture ``i``'s prompt (``p.all_prompts[i]``) from ``random.Random(seed_i)``, where
  ``seed_i`` is ``p.all_seeds[i]`` -- the seed its infotext records -- or ``p.seed +
  i`` where there is none. Each picture's own prompt is filled, where Dynamic Prompts
  filled the first picture's for every one;
* picture ``i``'s negative prompt from a ``random.Random(seed_i)`` of its own;
* with Hires. fix on, a picture's hires prompt is its drawn prompt when, as typed,
  the two were the same, and otherwise is left as it is (Dynamic Prompts'
  ``_get_hr_fix_prompts``); the hires negative prompt likewise.

Seeds are never changed, a prompt with no wildcard is never touched, and with the
Template setting on (:data:`mc_wildcards_api.OPT_TEMPLATE`) the prompts as typed go
into the infotext under Dynamic Prompts' keys, ``Template`` and ``Negative
Template``, for the pictures whose prompt held a wildcard. A wildcard with no lines
stays as written, and the result's comments say which (the comment, under the
picture, is the user's own page; the log line is counts only). Nothing raises out of
:func:`fill`: a failure is one line in the log, and the generation goes on with its
prompts as Forge built them.
"""

from __future__ import annotations

import logging
import random

import mc_wildcards
import mc_wildcards_api

logger = logging.getLogger("model_chain")

MARK = "_mc_wildcards_drawn"
"""Set on the generation to the prompt list this run's drawing left there: a second
call sees the same list and returns. A run of its own (a loopback's next pass) builds
a new list, and is drawn again."""

TEMPLATE = "Template"
NEGATIVE_TEMPLATE = "Negative Template"
"""Dynamic Prompts' own infotext keys for the prompts as typed."""


def _list(p, name: str):
    found = getattr(p, name, None)
    return found if isinstance(found, list) else None


def seed_of(p, index: int) -> int:
    """Picture ``index``'s seed: what Forge set for it, else the generation's seed
    plus the picture's place, the way Forge counts a batch's seeds."""
    seeds = getattr(p, "all_seeds", None)
    if isinstance(seeds, (list, tuple)) and index < len(seeds):
        try:
            return int(seeds[index])
        except (TypeError, ValueError):
            pass
    try:
        base = int(getattr(p, "seed", 0))
    except (TypeError, ValueError):
        base = 0
    return base + index


def _per_picture(values: list):
    """An infotext value: one string where every picture has the same, a list by
    picture where they differ (Forge reads a list by the picture's index), None where
    no picture has one."""
    if not any(value is not None for value in values):
        return None
    if all(value is not None for value in values) and len(set(values)) == 1:
        return values[0]
    return list(values)


def fill(p, opts=None, root=None):
    """Draw every picture's wildcards. Answers what was done -- ``{pictures, drawn,
    missing}`` -- or None when nothing was; never raises."""
    try:
        return _fill(p, opts if opts is not None else mc_wildcards_api._opts(), root)
    except Exception as error:
        logger.warning("Model Chain: wildcards were not drawn for this generation (%s); its "
                       "prompts are as Forge built them", type(error).__name__)
        return None


def _spans(texts) -> list:
    return [mc_wildcards.spans(text) if isinstance(text, str) else [] for text in texts or []]


def _fill(p, opts, root):
    if not mc_wildcards_api.enabled(opts):
        return None
    prompts = _list(p, "all_prompts")
    if not prompts:
        return None
    if getattr(p, MARK, None) is prompts:
        return None
    negatives = _list(p, "all_negative_prompts")
    positive = _spans(prompts)
    negative = _spans(negatives)
    if not any(positive) and not any(negative):
        setattr(p, MARK, prompts)
        return None

    library = mc_wildcards.Library(root)
    count = max(len(prompts), len(negatives or []))
    seeds = [seed_of(p, index) for index in range(count)]

    drawn_prompts = list(prompts)
    for index, text in enumerate(prompts):
        if positive[index]:
            drawn_prompts[index] = library.expand(text, random.Random(seeds[index]))
    drawn_negatives = None
    if negatives is not None and any(negative):
        drawn_negatives = list(negatives)
        for index, text in enumerate(negatives):
            if negative[index]:
                drawn_negatives[index] = library.expand(text, random.Random(seeds[index]))

    hires_on = bool(getattr(p, "enable_hr", False))
    drawn_hires = _hires(_list(p, "all_hr_prompts"), prompts, drawn_prompts, positive) \
        if hires_on else None
    drawn_hires_negatives = None
    if hires_on and drawn_negatives is not None:
        drawn_hires_negatives = _hires(_list(p, "all_hr_negative_prompts"), negatives,
                                       drawn_negatives, negative)

    if mc_wildcards_api.writes_template(opts):
        params = getattr(p, "extra_generation_params", None)
        if isinstance(params, dict):
            typed = _per_picture([text if positive[index] else None
                                  for index, text in enumerate(prompts)])
            if typed is not None:
                params[TEMPLATE] = typed
            if negatives is not None:
                typed = _per_picture([text if negative[index] else None
                                      for index, text in enumerate(negatives)])
                if typed is not None:
                    params[NEGATIVE_TEMPLATE] = typed

    names = []
    for found in positive + negative:
        names.extend(name for _start, _end, name in found)
    missing = [name for name in dict.fromkeys(names) if not library.values(name)]

    # Everything is worked out; nothing below can fail halfway.
    if any(positive):
        p.all_prompts = drawn_prompts
    if drawn_negatives is not None:
        p.all_negative_prompts = drawn_negatives
    if drawn_hires is not None:
        p.all_hr_prompts = drawn_hires
    if drawn_hires_negatives is not None:
        p.all_hr_negative_prompts = drawn_hires_negatives
    setattr(p, MARK, p.all_prompts)

    if missing:
        comment = getattr(p, "comment", None)
        if callable(comment):
            try:
                comment("No wildcard file has lines for " + ", ".join(
                    f"{mc_wildcards.WRAP}{name}{mc_wildcards.WRAP}" for name in missing)
                    + "; it stays in the prompt as written.")
            except Exception:
                pass

    pictures = sum(1 for index in range(count)
                   if (index < len(positive) and positive[index])
                   or (index < len(negative) and negative[index]))
    if missing:
        logger.info("Model Chain: wildcards drawn for %d of %d pictures; %d named a wildcard "
                    "with no lines, left as written", pictures, count, len(missing))
    else:
        logger.info("Model Chain: wildcards drawn for %d of %d pictures", pictures, count)
    return {"pictures": count, "drawn": pictures, "missing": missing}


def _hires(hires, typed: list, drawn: list, spans: list):
    """The hires prompts after a draw: a picture's is its drawn prompt where, as
    typed, the two were the same; any other is left as it was. None to leave the list
    alone."""
    if hires is None:
        return None
    result = list(hires)
    changed = False
    for index in range(min(len(hires), len(typed))):
        if spans[index] and hires[index] == typed[index]:
            result[index] = drawn[index]
            changed = True
    return result if changed else None
