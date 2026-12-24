from __future__ import annotations

from collections.abc import Callable
import re
import threading
import httpx

from prompt_master.models.managed_profiles import SAMPLER_FIELDS

from .local_only import check_base_url, check_messages
from .sse import assistant_chunks


REQUEST_SAMPLER_FIELDS = ("min_p", "top_k", "dynatemp_range", "xtc_probability",
                          "xtc_threshold", "repeat_penalty", "presence_penalty",
                          "frequency_penalty", "repeat_last_n", "dry_multiplier", "dry_base",
                          "dry_allowed_length", "dry_penalty_last_n")
"""The sampler keys one request may carry beyond temperature and top_p.

A conversation thread's own choices (``mc_llm_generation`` in the extension
around this package), applied after the profile's fixed fields so a thread's
choice wins. A whitelist for the profile's reason: whatever reaches here ends up
in a JSON body, and "whatever the caller passed" is not a thing to put in one.
Every name is llama-server's own (``tools/server/server-schema.cpp``).
"""


def request_sampling(sampling: dict | None) -> dict:
    """``sampling`` filtered to :data:`REQUEST_SAMPLER_FIELDS`, numbers only."""
    if not sampling:
        return {}
    return {key: sampling[key] for key in REQUEST_SAMPLER_FIELDS
            if key in sampling and isinstance(sampling[key], (int, float))
            and not isinstance(sampling[key], bool)}


def request_bias(logit_bias) -> dict:
    """``{"logit_bias": [...]}`` for a request, or ``{}``.

    llama-server's own field: ``[token, strength]`` pairs, the token an id or a
    text the server reads itself, the strength a number or ``False`` for never.
    Anything else in the list is left out, for the reason the sampler fields are
    a whitelist. A thread's injected words (``mc_llm_injection`` in the
    extension around this package) are the only caller.
    """
    found = []
    for pair in logit_bias or ():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        token, strength = pair
        if isinstance(token, bool) or not isinstance(token, (int, str)):
            continue
        if isinstance(token, str) and not token:
            continue
        if strength is False or (isinstance(strength, (int, float))
                                 and not isinstance(strength, bool)
                                 and strength == strength and abs(strength) < float("inf")):
            found.append([token, strength])
    return {"logit_bias": found} if found else {}


LENGTH_FINISH = "length"
"""llama-server's ``finish_reason`` for a reply its ``max_tokens`` ended (b13007's
``STOP_TYPE_LIMIT``), where ``"stop"`` is one the model ended itself."""


class PromptRefused(RuntimeError):
    """llama-server refused a prompt longer than its context: ``tokens`` of ``context``.
    A sentence for the card or the status line that shows it (the extension's; the
    status code alone sent the user to a page about HTTP, 2026-12-24)."""

    def __init__(self, tokens: int, context: int):
        self.tokens, self.context = int(tokens or 0), int(context or 0)
        said = (f"this conversation is {self.tokens:,} tokens and the model's context is "
                f"{self.context:,}" if self.tokens and self.context
                else "this conversation is longer than the model's context")
        super().__init__(f"{said}; raise the context in LLM Studio \u2192 Setup")


def _refusal(response) -> tuple:
    """``(words, error)`` of an error llama-server answered: its own message, and the
    record it is in (``{"error": {"message", "type", "n_prompt_tokens", "n_ctx"}}``)."""
    import json

    try:
        response.read()
        found = json.loads(response.text)
    except Exception:
        return "", {}
    error = found.get("error") if isinstance(found, dict) else None
    if isinstance(error, str):
        return " ".join(error.split())[:300], {}
    if not isinstance(error, dict):
        return "", {}
    return " ".join(str(error.get("message") or "").split())[:300], error


def answered(response) -> None:
    """``response.raise_for_status()``, saying what llama-server said: a prompt over its
    context as :class:`PromptRefused`, anything else in its own words."""
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as failed:
        words, error = _refusal(response)
        counts = re.search(r"\((\d+) tokens\) exceeds the available context size \((\d+)", words)
        if counts or error.get("type") == "exceed_context_size_error":
            raise PromptRefused(*((counts.group(1), counts.group(2)) if counts else
                                  (error.get("n_prompt_tokens"), error.get("n_ctx")))) from None
        if not words:
            raise
        raise httpx.HTTPStatusError(f"llama-server answered {response.status_code}: {words}",
                                    request=failed.request, response=response) from None


def finish_reason_of(line) -> str:
    """Why a streamed reply ended, from one of its lines: llama-server's
    ``finish_reason`` in the chunk that ends it -- ``"stop"``, ``"length"`` -- or
    ``""`` for a line that says nothing of it."""
    import json

    text = str(line or "").strip()
    if not text.startswith("data:") or "finish_reason" not in text:
        return ""
    try:
        payload = json.loads(text[5:].strip())
    except ValueError:
        return ""
    choices = payload.get("choices") if isinstance(payload, dict) else None
    first = choices[0] if isinstance(choices, list) and choices else None
    reason = first.get("finish_reason") if isinstance(first, dict) else None
    return reason if isinstance(reason, str) else ""


def finishing(lines, on_finish):
    """``lines``, unchanged, telling ``on_finish`` why the reply ended once a line
    says so (:func:`finish_reason_of`). The extension's Conversation+ reads it: a call
    a reply's limit cut off is never run."""
    for line in lines:
        reason = finish_reason_of(line)
        if reason:
            on_finish(reason)
        yield line


def assistant_parts(lines, progress=False):
    """``("content" | "reasoning", text)`` for every piece of a streamed reply.

    :func:`assistant_chunks` (sse.py) yields the answer's pieces alone; a
    request that thinks streams its thinking beside them as
    ``delta.reasoning_content`` (llama-server's own field). Only for a caller
    that asks for the thinking (``stream_chat``'s ``on_reasoning``): every
    other request reads the stream exactly as upstream does.

    ``progress``: ``("progress", report)`` too, for each report of how far the
    prompt has been read -- llama-server's ``prompt_progress``, in a chunk of
    its own, for a request that asked with ``return_progress`` (the extension's
    mc_llm_reading).
    """
    import json

    for line in lines:
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        if progress and isinstance(payload, dict) and isinstance(payload.get("prompt_progress"), dict):
            yield "progress", payload["prompt_progress"]
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            yield "reasoning", reasoning
        content = delta.get("content")
        if isinstance(content, str):
            yield "content", content


class LlamaClient:
    """A client for the local llama-server, and for nothing else.

    The endpoint is llama.cpp's OpenAI-compatible chat API, which describes the
    shape of the JSON below and no more than that: every request this class
    makes goes to a llama-server this application started on the loopback
    interface. It is checked rather than documented -- see
    :mod:`prompt_master.inference.local_only` -- because a base URL is a string,
    and the constructor is the last place a prompt has not yet been attached to
    one. There is no hosted fallback in this class or beneath it: a local
    failure is raised locally.
    """

    def __init__(self, base_url: str, api_key: str, sampling: dict | None = None, request_fields: dict | None = None):
        # sampling is the managed backbone profile's fixed sampler fields, or
        # nothing at all on a manual install. It is filtered here rather than
        # trusted, and filtered against the same whitelist the profiles are
        # written against: everything in it ends up in a JSON body, and
        # "whatever the caller passed" is not a thing to put in one. temperature
        # and top_p are deliberately not on that list — they arrive per request
        # from Creative Mode's 0-10 curve, and a profile that set them would be
        # overriding the user's own Creativity setting from a checked-in file.
        self.base_url, self.api_key = check_base_url(base_url), api_key
        self.sampling = {key: sampling[key] for key in SAMPLER_FIELDS
                         if sampling and key in sampling and sampling[key] is not None}
        # request_fields is the extension's, and empty unless it passes some:
        # what this model's requests say about thinking, in its own template's
        # words, and the "echo" a llama.cpp from b12971 on needs to send a
        # continued reply's opening back (mc_llm_thinking). Laid over the fixed
        # fields below, so an empty one is exactly upstream's body.
        self.request_fields = dict(request_fields or {})

    def stream_chat(self, messages: list[dict], max_tokens: int, seed: int, on_text: Callable[[str], None], cancel: threading.Event | None = None, temperature: float = 0.85, top_p: float = 0.95, sampling: dict | None = None, logit_bias: list | None = None, fields: dict | None = None, on_reasoning: Callable[[str], None] | None = None, on_progress: Callable[[dict], None] | None = None, on_finish: Callable[[str], None] | None = None) -> str:
        # Before the body is built, so an image llama-server would have had to
        # fetch never reaches a request at all. See local_only.check_messages.
        check_messages(messages)
        # Writer defaults match upstream backend.chat_stream (0.85 / 0.95); the
        # smart-negative pass overrides them with upstream's cooler 0.3 / 0.9.
        payload = {"model":"prompt-master","messages":messages,"temperature":temperature,"top_p":top_p,"max_tokens":max_tokens,"seed":seed,"stream":True,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":False,"thinking":False}}
        payload.update(self.request_fields)
        payload.update(self.sampling)
        # A request's own sampler fields after the profile's: a conversation
        # thread's choice of top-k beats the catalogue's (REQUEST_SAMPLER_FIELDS).
        payload.update(request_sampling(sampling))
        payload.update(request_bias(logit_bias))
        # This request's own thinking fields (a conversation thread's, from the
        # extension's mc_llm_thinking), laid over the client's: empty is the
        # body above exactly.
        payload.update(fields or {})
        # Asked how far the prompt has been read (the extension's
        # mc_llm_reading) only by a caller that shows it: every other body is
        # the one above exactly.
        if on_progress is not None:
            payload["return_progress"] = True
        pieces = []
        with httpx.Client(timeout=httpx.Timeout(600, connect=10), headers={"Authorization":f"Bearer {self.api_key}"}) as client:
            with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as response:
                answered(response)
                lines = response.iter_lines()
                # Why the reply ended, told to a caller that asks (the extension's
                # Conversation+): the lines are read exactly as they would be anyway.
                if on_finish is not None:
                    lines = finishing(lines, on_finish)
                if on_reasoning is None and on_progress is None:
                    for chunk in assistant_chunks(lines):
                        if cancel and cancel.is_set(): return "".join(pieces)
                        pieces.append(chunk); on_text(chunk)
                    return "".join(pieces)
                # Asked for the thinking: it goes to on_reasoning, never into
                # the answer's text or on_text; and for the reading's reports,
                # which go to on_progress.
                for part, chunk in assistant_parts(lines, progress=on_progress is not None):
                    if cancel and cancel.is_set(): return "".join(pieces)
                    if part == "progress":
                        on_progress(chunk)
                    elif part == "reasoning":
                        if on_reasoning is not None: on_reasoning(chunk)
                    else:
                        pieces.append(chunk); on_text(chunk)
        return "".join(pieces)
