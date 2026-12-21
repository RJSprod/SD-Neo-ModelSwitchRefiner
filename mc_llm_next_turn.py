"""The next message's start, read ahead.

A Conversation+ message carries the notes of the pictures in play before its words
(:func:`mc_llm_picture_notes._with_in_play`): your last attachments', the last reply's
results', every finding of theirs. The cache update after a reply
(:mod:`mc_llm_cache_update`) reads the conversation to the end of the reply, and a model
that cannot roll its cache back freely -- Qwen4, a hybrid -- keeps a checkpoint where the
next message begins; the notes after that point were read again by every Send, a second
or two a picture on the 5090 and much more with experts in system RAM (2026-12-19: "It
should always be ready for me to hit the button").

This reads them as well, on the same turn of the card, once the update has read the
conversation: the request the next message will be sent as, its words a mark
(``mc_llm_conversation_ops.NEXT_MARK``), rendered by llama-server (``/apply-template``,
with the thread's own thinking fields), cut where the mark begins, tokenized as a chat
request tokenizes its prompt (``/tokenize``, special tokens added and parsed), and the
tokens the cut shares with the whole rendering sent to ``/completion`` with one token asked
for and thrown away, to the conversation's own slot. llama-server keeps a checkpoint four
tokens before the end of every prompt it reads (b13007's ``checkpoint_offsets``), so the
next message resumes there and reads its own words alone.

A new thread has nothing to read again, and its first message begins with the system
prompt -- the macros and how to call them, some ten thousand tokens: that is read ahead
alone, the same way, once the thread is opened (2026-12-21).

Nothing it reads is kept on disk: its slot is not saved. A message that names other
pictures parts from it earlier and reads from there, as it would have anyway.

**How it is known to work** (2026-12-19: "set logs so we know if this is effective ...
No prompts or names"): one line when it reads -- tokens and seconds -- and, with the reply
that follows, whether that reply's prompt found it in the cache (:func:`verdict`), in
counts alone. Nothing of the prompt, the notes or a name is logged.
"""

from __future__ import annotations

import json
import logging
import threading
import time

logger = logging.getLogger("model_chain")

LINE = "Reading ahead the notes your next message carries…"
"""What the pages' quiet line says while it reads."""

FIRST_LINE = "Reading ahead how this conversation begins…"
"""And while it reads a new thread's system prompt, for its first message."""

TOKENIZE_TIMEOUT = 15.0
READ_TIMEOUT = 600.0

SLACK_TOKENS = 8
"""A reply whose prompt found all but this many of the read-ahead's tokens in the cache
counts as having found it: the cut's last tokens and a message's first can join
differently."""

READY_LINE = "Ready: your next message starts at once."
"""What the pages' status line says while nothing else is said and the thread's next
message has been read ahead (:func:`ready`)."""

_guard = threading.Lock()
_ready: dict[str, list] = {}
"""Each conversation's last read-ahead: ``[tokens, when it ended, taken]``, for the line the
next reply says (:func:`verdict`) and the pages' Ready (:func:`ready`, until a message
takes it). Counts only."""


def read(client, ahead: dict, conversation: str, cancel=None, on_progress=None) -> str:
    """Read ``ahead`` -- ``{"messages", "thinking", "mark"}`` -- into llama-server's cache up
    to the mark; the console line saying what was done, or why not. ``cancel``: an event
    whose setting stops it between two reports. Never raises."""
    began = time.monotonic()
    try:
        messages = list(ahead.get("messages") or ())
        mark = str(ahead.get("mark") or "")
        thinking = dict(ahead.get("thinking") or {})
    except Exception:
        return ""
    if not messages or not mark:
        return ""
    import mc_llm_cache_update

    rendered = (mc_llm_cache_update._render(client, messages, thinking) if thinking
                else mc_llm_cache_update._render(client, messages))
    if not rendered:
        return "the next message's start was not read ahead: llama-server could not render it"
    if rendered.count(mark) != 1:
        return ("the next message's start was not read ahead: its place was found "
                f"{rendered.count(mark)} times in the rendering")
    cut = rendered[:rendered.index(mark)]
    try:
        whole = _tokens(client, rendered)
        before = _tokens(client, cut)
    except Exception as exc:
        return f"the next message's start was not read ahead: llama-server could not count it ({_why(exc)})"
    shared = _common(before, whole)
    if shared <= 0:
        return "the next message's start was not read ahead: nothing of it was shared"
    prompt = whole[:shared]
    server = getattr(client, "saved_caches", None)
    slot = None
    if server is not None:
        try:
            found = server.clean_slot(conversation)
            slot = found[0] if found else None
        except Exception:
            slot = None
    body = {"prompt": prompt, "n_predict": 1, "cache_prompt": True, "stream": True,
            "temperature": 0.0}
    if slot is not None:
        body["id_slot"] = int(slot)
    if on_progress is not None:
        import mc_llm_reading

        body.update(mc_llm_reading.FIELDS)
    finished: dict = {}
    try:
        stopped = _stream(client, body, finished, cancel, on_progress)
    except Exception as exc:
        return f"the next message's start was not read ahead: llama-server refused it ({_why(exc)})"
    used = finished.get("id_slot", slot)
    if server is not None:
        try:
            import mc_llm_slot_cache

            server.note(conversation, used,
                        mc_llm_slot_cache.STIRRED if stopped else mc_llm_slot_cache.KEPT)
        except Exception:
            logger.debug("Model Chain: could not note the read-ahead's slot", exc_info=True)
    if stopped:
        return (f"the next message's start was read ahead in part: it was stopped "
                f"{time.monotonic() - began:.1f}s in")
    timings = finished.get("timings") if isinstance(finished.get("timings"), dict) else {}
    fresh = _int(timings.get("prompt_n"))
    seconds = _int(timings.get("prompt_ms")) / 1000.0
    with _guard:
        _ready[str(conversation or "")] = [len(prompt), time.monotonic(), False]
    cut_short = len(before) - shared
    rate = f" ({fresh / seconds:,.0f} a second)" if fresh and seconds >= 0.05 else ""
    return (f"read ahead the next message's start -- {len(prompt):,} tokens, "
            f"{fresh:,} of them new, read in {seconds:.1f}s{rate}"
            + (f", {cut_short} token(s) short of its words" if cut_short > 0 else "")
            + f"; {time.monotonic() - began:.1f}s in all; the next message reads its own "
              "words alone")


def verdict(conversation: str, cached: int) -> str:
    """What a reply's line adds about the read-ahead of its conversation, once: whether its
    prompt found it in the cache -- *the read-ahead's 3,412 were ready, 41 s before* -- or
    parted before its end; ``""`` when none was read. Counts and seconds only."""
    with _guard:
        found = _ready.pop(str(conversation or ""), None)
    if found is None:
        return ""
    tokens, when = found[0], found[1]
    since = time.monotonic() - when
    if int(cached) + SLACK_TOKENS >= tokens:
        return f"; the read-ahead's {tokens:,} were ready, read {since:.0f}s before"
    return (f"; the read-ahead's {tokens:,} were not all used: the prompt parted from them "
            f"at token {int(cached):,}")


def ready(conversation: str) -> bool:
    """Whether this conversation's next message has been read ahead and no message has
    been sent since: the pages' Ready."""
    with _guard:
        found = _ready.get(str(conversation or ""))
        return bool(found) and not found[2]


def taken(conversation: str) -> None:
    """A message of this conversation's has begun: Ready no longer holds, and the reply's
    line still says whether its prompt found the read-ahead (:func:`verdict`)."""
    with _guard:
        found = _ready.get(str(conversation or ""))
        if found:
            found[2] = True


def forget(conversation: str) -> None:
    """Drop what is known of a conversation's read-ahead: its slot was used otherwise."""
    with _guard:
        _ready.pop(str(conversation or ""), None)


def reset() -> None:
    """For the tests."""
    with _guard:
        _ready.clear()


def _tokens(client, text: str) -> list:
    import httpx

    with httpx.Client(timeout=httpx.Timeout(TOKENIZE_TIMEOUT, connect=5),
                      headers={"Authorization": f"Bearer {client.api_key}"}) as http:
        response = http.post(f"{client.base_url}/tokenize",
                             json={"content": text, "add_special": True, "parse_special": True})
        response.raise_for_status()
        found = response.json()
    tokens = found.get("tokens") if isinstance(found, dict) else None
    if not isinstance(tokens, list):
        raise ValueError("no tokens")
    return [token for token in tokens if isinstance(token, int)]


def _stream(client, body: dict, finished: dict, cancel, on_progress) -> bool:
    """Send ``body`` to ``/completion`` and read its stream to the end; True when ``cancel``
    stopped it first. The last chunk's fields go into ``finished``."""
    import httpx

    with httpx.Client(timeout=httpx.Timeout(READ_TIMEOUT, connect=10),
                      headers={"Authorization": f"Bearer {client.api_key}"}) as http:
        with http.stream("POST", f"{client.base_url}/completion", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if cancel is not None and cancel.is_set():
                    return True
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    chunk = json.loads(payload)
                except ValueError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                report = chunk.get("prompt_progress")
                if report is not None and on_progress is not None:
                    try:
                        on_progress(report)
                    except Exception:
                        logger.debug("Model Chain: the read-ahead's progress went unheard",
                                     exc_info=True)
                if chunk.get("stop"):
                    finished.update(chunk)
    return bool(cancel is not None and cancel.is_set())


def _common(first: list, second: list) -> int:
    shared = 0
    for one, other in zip(first, second):
        if one != other:
            break
        shared += 1
    return shared


def _int(value) -> int:
    try:
        return max(int(float(value)), 0)
    except (TypeError, ValueError):
        return 0


def _why(exc: Exception) -> str:
    """A reason with no address or path in it: the exception's kind, and an HTTP status."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"{type(exc).__name__}" + (f" {status}" if status else "")


__all__ = ["FIRST_LINE", "LINE", "READY_LINE", "SLACK_TOKENS", "forget", "read", "ready", "reset", "taken",
           "verdict"]
