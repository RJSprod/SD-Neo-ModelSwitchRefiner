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
"""The OpenAI word for "do not reason", and what every model but Qwen4 is asked."""

TEMPLATE_OFF = "off"
"""Qwen4's template's own word for it."""

TEMPLATE_OFF_ARCHITECTURES = frozenset({"qwen4exp"})
"""Architectures whose chat template names ``off`` among its reasoning levels.

Read from the model file's ``general.architecture``. Qwen4's GGUFs are written
as ``qwen4exp`` (llama.cpp's name for the architecture, b12971 onwards).
"""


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
    return TEMPLATE_OFF if architecture(model) in TEMPLATE_OFF_ARCHITECTURES else OFF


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


def fields_of(client) -> dict:
    """The thinking fields a client's requests carry, for a request built beside it.

    A client made by the runtime carries them (``request_fields``); anything
    else -- a test's stand-in, a client from before this existed -- answers the
    pair every request carried before Qwen4.
    """
    found = getattr(client, "request_fields", None)
    if isinstance(found, dict) and found:
        return {key: value for key, value in found.items() if key != "echo"}
    return {"reasoning_effort": OFF,
            "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}


__all__ = ["OFF", "TEMPLATE_OFF", "TEMPLATE_OFF_ARCHITECTURES", "architecture", "fields_of",
           "off_effort", "request_fields", "template_fields"]
