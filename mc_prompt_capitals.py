"""A prompt's capital AND and OR written in lower case before a generator reads it.

Forge reads ``AND`` in capitals, a word of its own, as the end of one prompt and the
start of another (``modules/prompt_parser.py``: ``re_AND = re.compile(r"\\bAND\\b")``):
each piece is a prompt of its own, and every step blends what each piece makes. A
layout the model wrote with an ``AND`` in it was so read as two prompts, or five, of
very different lengths -- the pictures came out with wrong colours and burnt, and
slow, every piece run at the longest one's length (2026-12-19: "the word AND appears
... we need to explicitly ensure that the model does not use capital AND or capital
OR, because they mean different things that will break the image. And that's for
every image and media we create"; "I think this can be done deterministically, not by
the LLM. like a simple filter on the prompt before it gets sent to the generator").

So every prompt this extension makes a picture or a video from is passed through
:func:`lowered` where it is handed to the generator: a Conversation+ run's to Forge's
Generate (:func:`mc_plus_forge.prepared`, its words and both Literal boxes) and to
WanGP (``mc_plus_jobs._run_wangp``), and Creative Mode's written prompt
(``scripts/model_chain_krea_creative.py``). A prompt you type into Forge and generate
yourself is never touched: there ``AND`` is Forge's to read as you meant it.

A word in capitals alone, as Forge finds one: ``AND`` and ``OR``, not ``ANDROID``,
``ORANGE`` or ``And``. What is inside ``<...>`` (a LoRA's or another extra network's
tag) and a ``__wildcard__``'s name are left as written, since they name files.
"""

from __future__ import annotations

import re

WORDS = re.compile(r"\b(AND|OR)\b")
"""The words, as Forge's own ``re_AND`` finds ``AND``: in capitals, a word of its own."""

KEPT = re.compile(r"<[^<>\n]*>|__[^\s_][^\s]*?__")
"""What is left as written: an extra network's tag and a wildcard's name."""


def lowered_count(text) -> tuple:
    """``(text, count)``: ``text`` with each capital AND and OR in lower case, and how many."""
    if not isinstance(text, str) or not text:
        return text, 0
    if "AND" not in text and "OR" not in text:
        return text, 0
    parts = []
    count = 0
    at = 0
    for kept in KEPT.finditer(text):
        piece, found = WORDS.subn(lambda match: match.group(1).lower(), text[at:kept.start()])
        parts += [piece, kept.group(0)]
        count += found
        at = kept.end()
    piece, found = WORDS.subn(lambda match: match.group(1).lower(), text[at:])
    parts.append(piece)
    return "".join(parts), count + found


def lowered(text):
    """``text`` with each capital AND and OR in lower case (:func:`lowered_count`)."""
    return lowered_count(text)[0]
