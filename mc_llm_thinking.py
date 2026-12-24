"""Whether the model thinks before it answers, and how a request says so.

Every request this extension sends a llama-server asks the model not to think:
LLM Studio, the prompt writers and the panel all want the answer itself, at
once. Until llama.cpp b13007 that was one fixed pair of fields on every body,
``"reasoning_effort": "none"`` and ``enable_thinking: false`` in the template's
arguments, and it is still the pair here -- with two things a newer server and
a newer model changed.

**The effort's word is the template's own.** b12971's server passes a
``reasoning_effort`` of ``none`` or ``off`` on to the chat template only when
the template lists that word among its levels, and erases it otherwise. Gemma 4
and Qwen 3.5/3.8 list none of them, so ``none`` is erased and
``enable_thinking: false`` does the work, exactly as before. Qwen4's template
lists ``xhigh``, ``high``, ``low`` and ``off``, writes the effort into the
first line of every prompt (``Reasoning effort is set to off.``), and refuses
``enable_thinking: false`` beside any effort but ``off``. ``none`` would be
erased and the template would still arrive at ``off`` from the switch -- but a
request that names the template's own word is a request that cannot be read
two ways, so a Qwen4 model is asked for ``off`` (:func:`off_effort`).

**The opening of a continued reply.** A request whose last message is the
assistant's -- Start reply with's words, the emotion's line under *Starts the
reply* -- is a continuation, and b10621's server sent that opening back at the
front of the reply, which ``mc_llm_emotions.Unechoed`` takes off again. b12971
stopped sending it unless the request says ``"echo": true``; without it, a
reply whose own first words happened to repeat the opening would have lost
them to the strip. So every chat request says ``echo`` (:func:`request_fields`),
and the server behaves exactly as the strip was written against. A request that
continues nothing is unaffected: the field acts only on a continuation, and
llama-server's ``/apply-template`` ignores it (:func:`template_fields` leaves
it off anyway).
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

OFF = "none"
"""The OpenAI word for "do not reason", and what every model without a word of its
own here is asked."""

TEMPLATE_OFF = "off"
"""Qwen4's template's own word for it."""

TEMPLATE_OFF_ARCHITECTURES = frozenset({"qwen4exp"})
"""Architectures whose chat template names ``off`` among its reasoning levels.

Read from the model file's ``general.architecture``. Qwen4's GGUFs are written
as ``qwen4exp`` (llama.cpp's name for the architecture, b12971 onwards).
"""


LEAST_ARCHITECTURES = frozenset({"muse-glimmer"})
"""Architectures whose template has no word for off, asked for their least instead.

Muse Glimmer 1.5's template takes ``low``, ``medium``, ``high`` and ``xhigh``, writes
the level into every prompt as a strength from 8 to 512, and defaults to 512. The
server drops ``none`` before the template sees it, so asking for that told the model
to think its hardest in the same request that cut its thinking to nothing. ``low``
says 8; the thinking itself is ended by the server's budget of 0
(``--reasoning-budget``), which is why llama.cpp b13586 or later is needed."""

LEAST = "low"


def architecture(model) -> str:
    """The model file's ``general.architecture``, or ``""`` when it cannot be read."""
    if model is None:
        return ""
    try:
        import mc_gguf

        described = mc_gguf.describe(Path(model))
    except Exception:
        logger.debug("Model Chain: could not read the model's architecture", exc_info=True)
        return ""
    if described is None:
        return ""
    return str(getattr(described, "architecture", "") or "").strip().casefold()


def off_effort(model) -> str:
    """The ``reasoning_effort`` that turns this model's thinking off."""
    found = architecture(model)
    if found in LEAST_ARCHITECTURES:
        return LEAST
    return TEMPLATE_OFF if found in TEMPLATE_OFF_ARCHITECTURES else OFF


def template_fields(model) -> dict:
    """What a request's body says about thinking, for ``model``: off, in its own words.

    For ``/apply-template`` as much as for a reply. The rendered prompt is what
    the token counter and the cache update compare against the real request,
    and Qwen4's prompt names its effort on its first line.
    """
    return {"reasoning_effort": off_effort(model),
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}


def request_fields(model) -> dict:
    """:func:`template_fields`, plus ``"echo": true`` for a chat completion. See the module."""
    fields = template_fields(model)
    fields["echo"] = True
    return fields


def fields_of(client, thread: dict | None = None) -> dict:
    """The thinking fields a client's requests carry, for a request built beside it.

    A client made by the runtime carries them (``request_fields``); anything
    else -- a test's stand-in, a client from before this existed -- answers the
    pair every request carried before Qwen4.

    ``thread``: a thread's own thinking fields (:func:`thread_fields`), laid
    over the client's, so a rendering that stands for one of its replies -- the
    token counter's, the cache update's -- renders the prompt that reply sends.
    Empty or ``None`` is the client's alone, as before.
    """
    found = getattr(client, "request_fields", None)
    if isinstance(found, dict) and found:
        fields = {key: value for key, value in found.items() if key != "echo"}
    else:
        fields = {"reasoning_effort": OFF,
                  "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    if thread:
        fields.update({key: value for key, value in thread.items() if key != "echo"})
    return fields


# --------------------------------------------------------------------------- #
# A thread's thinking (Qwen4 only)
# --------------------------------------------------------------------------- #
#
# "add it specificcally for qwen 4. there should be a new 'thinking mode'" and
# "keep off as default" (2026-12-05). Qwen4's own reasoning efforts, kept per
# thread (mc_llm_generation): Off, Low, High, Extra high. Read against Qwen4's
# chat template and llama.cpp b13007's tools/server/server-common.cpp: the
# request's ``reasoning_effort`` reaches the template as its own kwarg (any
# level but "none"/"off"), ``chat_template_kwargs.enable_thinking`` true
# overrides the server's ``--reasoning off``, and ``reasoning_budget_tokens``
# (-1 is the server's ``--reasoning-budget``, which the launcher sets to 0:
# end the thinking at once) is what lets it think at all -- so a thinking
# request always names its length. The template writes "Reasoning effort is
# set to <effort>." on the prompt's first line, so a change of level is a new
# front for every later prompt; and ``preserve_thinking`` false keeps a past
# reply's reasoning only after the last message of yours.

LEVELS = ("off", "low", "high", "xhigh")
"""A thread's thinking, in Qwen4's own words: ``off`` is no thinking."""

THINKING = ("low", "high", "xhigh")

LEVEL_NAMES = {"off": "Off", "low": "Low", "high": "High", "xhigh": "Extra high"}

DEFAULT_LEVEL = "off"
"""New threads, and Qwen4's defaults, start Off at the user's word ("keep off
as default"); Qwen4's own card defaults to High."""

LENGTHS = (4096, 16384, 32768, 65536, 131072, 262144)
"""The thinking lengths offered: the most it may think before the answer."""

DEFAULT_LENGTH = 262144
"""Qwen4's card: "Reasoning Content: Set the maximum output length to 262,144"."""

THINKING_ARCHITECTURES = frozenset({"qwen4exp"})
"""The models a thread may think on, by GGUF ``general.architecture``."""

REASONING_KEY = "thinking"
"""Where a conversation keeps its replies' reasoning: its ``v2`` namespace
(``Conversation.extra``), by a digest of the answer it came before. Written in
the same write as the reply, so it is no revision of its own."""

THINKING_CLASS = "mc-llm-thinking"
"""The folded thinking above an answer, in LLM Studio's transcript; every copy
of a message's words (Copy, Send to Voice Box) leaves it out."""


def level_of(value) -> str:
    """``value`` as a level, Off for anything that is not one."""
    found = str(value or "").strip().casefold()
    return found if found in LEVELS else DEFAULT_LEVEL


def thinks(level) -> bool:
    return level_of(level) in THINKING


def supports(model) -> bool:
    """Whether a thread on ``model`` (a path) may think."""
    return architecture(model) in THINKING_ARCHITECTURES


def architecture_fields(arch: str, level, length=DEFAULT_LENGTH, keep: bool = True) -> dict:
    """The thinking fields of one request on a model of architecture ``arch``:
    the thread's level when it thinks there, else ``{}`` -- the client's own
    off fields stand."""
    if str(arch or "").strip().casefold() not in THINKING_ARCHITECTURES or not thinks(level):
        return {}
    try:
        budget = int(length)
    except (TypeError, ValueError):
        budget = DEFAULT_LENGTH
    return {"reasoning_effort": level_of(level),
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": bool(keep)},
            "reasoning_budget_tokens": max(1, budget)}


LEAST_THINKING = 256
"""Under this many tokens a thought is only cut off: the reply starts at once instead."""


def share(room: int, asked: int, answer: int, kept: int = 0) -> int:
    """How long a reply may think: what is left of ``room`` -- the context after its
    prompt -- once its answer has its own, never more than the ``asked`` length.

    The thinking, the answer and the prompt are one context, and llama-server only
    counts: on 2026-12-24 a reply at 16,384 tokens, let think for 262,144, thought
    through 6,800 of the 7,378 its prompt had left and was cut off inside its first
    picture's call. The answer keeps ``kept``, what the window set aside for the
    thread's replies (``mc_llm_window.reserve``), or half the room where that is more,
    and never more than its own length, ``answer``."""
    room = max(int(room), 0)
    own = min(max(int(answer), 1), max(int(kept), room // 2))
    found = min(max(int(asked), 0), max(room - own, 0))
    return found if found >= LEAST_THINKING else 0


def silent(fields: dict | None) -> dict:
    """A thread's thinking ``fields`` for a question that is not to think: a picture's
    note after a reply. The effort stays, because it is on the prompt's first line and
    another would have llama-server read the conversation again from its first token;
    the thinking itself is ended as it starts (a budget of 0). ``{}`` for a thread that
    does not think."""
    return dict(fields, reasoning_budget_tokens=0) if fields else {}


def thread_fields(model, level, length=DEFAULT_LENGTH, keep: bool = True) -> dict:
    """:func:`architecture_fields` for a model file."""
    if not thinks(level):
        return {}
    return architecture_fields(architecture(model), level, length, keep)


def digest(text) -> str:
    """The key a reply's reasoning is kept under: its answer, as saved."""
    import hashlib

    return hashlib.sha1(str(text or "").strip().encode("utf-8")).hexdigest()[:16]


def kept(conversation) -> dict:
    """Every reasoning a conversation keeps, by :func:`digest` of its answer."""
    extra = getattr(conversation, "extra", None)
    found = extra.get(REASONING_KEY) if isinstance(extra, dict) else None
    return {key: value for key, value in found.items()
            if isinstance(key, str) and isinstance(value, str) and value.strip()} \
        if isinstance(found, dict) else {}


def reasoning_for(conversation, text) -> str:
    """The reasoning kept with the reply ``text``, or ``""``."""
    return kept(conversation).get(digest(text), "") if str(text or "").strip() else ""


def keep(conversation, text, reasoning) -> None:
    """Keep ``reasoning`` with the reply ``text``, in the write that saves it,
    and drop what no reply of the conversation has any more (a deleted reply, a
    version edited into other words)."""
    extra = getattr(conversation, "extra", None)
    if not isinstance(extra, dict):
        return
    found = kept(conversation)
    if str(reasoning or "").strip() and str(text or "").strip():
        found[digest(text)] = str(reasoning).strip()
    live = set()
    for message in getattr(conversation, "messages", None) or ():
        if getattr(message, "role", "") != "assistant":
            continue
        for version in getattr(message, "versions", None) or ():
            live.add(digest(version))
    found = {key: value for key, value in found.items() if key in live}
    if found:
        extra[REASONING_KEY] = found
    else:
        extra.pop(REASONING_KEY, None)


def with_reasoning(wire, conversation) -> list:
    """``wire`` with every past reply's reasoning beside it, as
    ``reasoning_content`` -- what a thread that thinks and keeps earlier
    thinking sends, so the next prompt renders as llama-server's cache holds
    it. A reply with none is sent as it was. ``conversation`` may be the
    conversation or what it keeps (:func:`kept`)."""
    found = conversation if isinstance(conversation, dict) else kept(conversation)
    if not found:
        return list(wire)
    sent = []
    for message in wire:
        if isinstance(message, dict) and message.get("role") == "assistant" \
                and isinstance(message.get("content"), str):
            reasoning = found.get(digest(message["content"]))
            if reasoning:
                message = dict(message, reasoning_content=reasoning)
        sent.append(message)
    return sent


__all__ = ["DEFAULT_LENGTH", "DEFAULT_LEVEL", "LENGTHS", "LEVELS", "LEVEL_NAMES", "OFF",
           "REASONING_KEY", "TEMPLATE_OFF", "TEMPLATE_OFF_ARCHITECTURES", "THINKING",
           "THINKING_ARCHITECTURES", "THINKING_CLASS", "architecture", "architecture_fields",
           "digest", "fields_of", "keep", "kept", "level_of", "off_effort", "reasoning_for",
           "request_fields", "supports", "template_fields", "thinks", "thread_fields",
           "with_reasoning"]
