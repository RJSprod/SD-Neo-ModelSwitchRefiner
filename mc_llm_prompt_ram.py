"""llama-server's copies of conversations in system RAM: sized for a long context, and said.

Asked for (2026-12-12), of leaving a thread for Learn's conversation and coming back:
"rather than writing to disk, can we just go to system RAM? If I understand correctly,
Qwen4 cache is less than 1 GB, and I have plenty on my system RAM."

llama.cpp b13007 keeps such copies already, and nothing here makes it do so. When a
request starts on a slot holding a conversation it would mostly lose, the server copies
that conversation's state -- its cache, its draft's, its checkpoints -- into system RAM
(its prompt cache, ``--cache-ram``, 8192 MiB unless told otherwise) and brings back the
copy the new request extends. So a conversation the user comes back to finds its state
in RAM rather than reads its whole prompt again. What this module adds around it:

SIZED. One conversation at a whole long context is larger than 8 GiB -- Qwen4's cache
alone is 13.3 GB at a million tokens (docs/07 §54.2), and a copy carries its draft's
cache and its checkpoints too -- and llama.cpp skips a copy larger than its limit. A
start of a long required context (:data:`mc_llm_model_settings.SIDE_CACHE_FROM` and up)
is given room for one conversation at its whole context (:func:`flags`), never less than
llama.cpp's own 8192 MiB and never more than :data:`MOST_SHARE` of the machine's RAM.
Every other start keeps llama.cpp's default and is given no flag. The limit is a ceiling
the copies grow to, not memory taken.

NOT LEARN'S. Until 2026-12-12 Learn's conversation (``mc_plus_learn``) ran on the model's
own server and its copy was kept here beside the user's thread. Since then it runs on a
start of its own, at its own context ("the token limit for that chat is different than
the token limit for my normal conversation"), which is given no flag and is stopped when
Learn closes, so nothing of it is kept ("let's not keep the cache around after it
closes"): the model's own copies are sized for the user's own conversations alone.

SAID. After every reply the log says how much of its prompt llama-server had already
(``mc_llm_sessions._say_cached``) and, from the server's own log at the verbosity
``mc_llm_runtime.verbosity_flags`` asks for, how much its copies take now
(:func:`held_bytes`); LLM Studio's Setup shows the same beside what is loaded.

Counted only where it is said: what a start or a stop decides is unchanged. A server
whose weights are on the card is never stopped for its copies -- llama-server lets the
oldest go itself when its limit is reached -- and the free RAM every decision reads is
the operating system's, which has the copies in it.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger("model_chain")

FLAG = "--cache-ram"
LLAMA_DEFAULT_MIB = 8192
"""llama.cpp b13007's own limit (``common_params.cache_ram_mib``)."""
MOST_SHARE = 1 / 6
"""The most of the machine's RAM the copies may be given room for."""
STATE_MARGIN = 1.25
"""A conversation's copy is more than its cache: its draft's cache and its
checkpoints go with it (``server_prompt_cache::alloc``)."""

_MIB = 1024 * 1024
_STATE = re.compile(r"cache state:\s*(\d+)\s+prompts?,\s*([\d.]+)\s*MiB", re.IGNORECASE)


def wanted_mib(per_token_bytes: float, context: int, total_ram_bytes: int) -> int:
    """The limit a long context's copies are given, in MiB: one conversation at the
    whole ``context``, held between llama.cpp's default and :data:`MOST_SHARE` of
    ``total_ram_bytes``; llama.cpp's default when either is unknown."""
    try:
        per_token = float(per_token_bytes)
        tokens = int(context)
        total = int(total_ram_bytes)
    except (TypeError, ValueError):
        return LLAMA_DEFAULT_MIB
    if per_token <= 0 or tokens <= 0:
        return LLAMA_DEFAULT_MIB
    wanted = per_token * STATE_MARGIN * tokens / _MIB
    most = total * MOST_SHARE / _MIB
    return int(max(LLAMA_DEFAULT_MIB, min(wanted, most)))


def flags(configuration, placement) -> list[str]:
    """``--cache-ram N`` for a long required context on a build that takes it; nothing
    for any other start, which keeps llama.cpp's own limit -- Learn's own start among
    them (``asked_context``), whose copies go with it when Learn closes."""
    if getattr(configuration, "asked_context", 0):
        return []
    try:
        import mc_llm_model_settings

        context = int(getattr(placement, "context", 0) or 0)
        if context < mc_llm_model_settings.SIDE_CACHE_FROM:
            return []
        import mc_llm_runtime

        if not mc_llm_runtime.runtime_supports(FLAG, configuration):
            return []
        import mc_broker
        import mc_gguf
        import mc_llm_context

        described = mc_gguf.describe(configuration.model)
        per_token = mc_llm_context.kv_bytes_per_token(described, placement)
        mib = wanted_mib(per_token, context, mc_broker.total_ram_bytes())
    except Exception:
        logger.debug("Model Chain: could not size llama-server's prompt cache", exc_info=True)
        return []
    if mib <= LLAMA_DEFAULT_MIB:
        return []
    logger.info("Model Chain: llama-server may keep up to %.1f GB of conversations in system RAM "
                "(%s tokens of context)", mib * _MIB / 1e9, f"{context:,}")
    return [FLAG, str(mib)]


def held_bytes(text: str):
    """What llama-server's copies take, as its log last said (``cache state: N prompts,
    X MiB``), in bytes; ``None`` when the log does not say."""
    found = None
    for found in _STATE.finditer(str(text or "")):
        pass
    if found is None:
        return None
    try:
        return int(float(found.group(2)) * _MIB)
    except ValueError:
        return None


def said(held) -> str:
    """The copies' size as the log and the Setup say it, or ``""`` for none known."""
    if held is None or int(held) <= 0:
        return ""
    return f"{int(held) / 1e9:.1f} GB of conversations in system RAM"


__all__ = ["FLAG", "LLAMA_DEFAULT_MIB", "MOST_SHARE", "STATE_MARGIN", "flags",
           "held_bytes", "said", "wanted_mib"]
