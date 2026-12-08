"""How far llama-server has read a prompt, and how that is said on the page.

llama-server reads a prompt before it writes a word of the answer -- from where
the prompt parts from its cache to its end -- and a conversation read again
whole (the cache update after a change of the thread's thinking or emotion, a
reply on a server that lost its cache) is minutes on a slow card. The user,
2026-12-08, after a long *Waiting for the cache update…*: "I would like to have
seen some sort of progress dialogue for that waiting."

Asked with ``return_progress`` (:data:`FIELDS`; llama.cpp b13007, and a build
that does not know the field ignores it and reports nothing), a streamed request
reports as it reads, in chunks of their own with no ``choices``:
``prompt_progress`` -- ``total`` tokens in the prompt, ``cache`` of them the
cache already held, ``processed`` read so far with the cached ones counted, and
``time_ms`` since the reading began; one report once the cache is matched and
one for each batch read after it. :func:`reading` takes one in, and the rest
say it: the share of what this request has to read (never of what the cache
already held, which would start a long reading at 90%), the tokens, and the time
left at the speed so far.

Nothing here asks a question of the server or keeps any state: a report is
what the stream said, and a page is shown the last one.
"""

from __future__ import annotations

FIELDS = {"return_progress": True}
"""What a streamed request adds to its body to be told how far its prompt has
been read. Asked only by a caller that shows it."""

SETTLED_MS = 1000
"""A reading reported for less than this long has no speed worth a time left,
and a reply's own reading that ends within it is never shown: a short message
read on a warm cache would only flash a bar."""


def reading(report) -> dict | None:
    """One ``prompt_progress`` report as ``{total, cache, processed, ms}``, or
    None for anything that is not one."""
    if not isinstance(report, dict):
        return None
    try:
        total = int(report.get("total"))
        cache = int(report.get("cache") or 0)
        processed = int(report.get("processed"))
        ms = int(report.get("time_ms") or 0)
    except (TypeError, ValueError):
        return None
    if total <= 0 or processed < 0:
        return None
    cache = min(max(cache, 0), total)
    processed = min(max(processed, cache), total)
    return {"total": total, "cache": cache, "processed": processed, "ms": max(ms, 0)}


def to_read(found: dict) -> int:
    """The tokens this request reads: the prompt less what the cache held."""
    return max(found["total"] - found["cache"], 0)


def read(found: dict) -> int:
    """The tokens this request has read so far."""
    return max(found["processed"] - found["cache"], 0)


def share(found: dict) -> float:
    """What this request has read of what it has to read, 0 to 1."""
    whole = to_read(found)
    return 1.0 if whole <= 0 else min(read(found) / whole, 1.0)


def done(found: dict) -> bool:
    return found["processed"] >= found["total"]


def left(found: dict) -> float | None:
    """Seconds left at the speed so far; None until there is a speed to go by."""
    if found["ms"] < SETTLED_MS or read(found) <= 0 or done(found):
        return None
    rate = read(found) / (found["ms"] / 1000.0)
    return (to_read(found) - read(found)) / rate if rate > 0 else None


def rate(found: dict) -> float | None:
    """Tokens a second, once the reading has gone on long enough to say."""
    if found["ms"] < SETTLED_MS or read(found) <= 0:
        return None
    return read(found) / (found["ms"] / 1000.0)


def worth_showing(found: dict) -> bool:
    """A reply's own reading, shown once it has taken long enough to be waited
    for, and only while it lasts."""
    return found["ms"] >= SETTLED_MS and not done(found)


def time_left(seconds: float | None) -> str:
    if seconds is None:
        return ""
    if seconds < 1.5:
        return "a moment left"
    if seconds < 90:
        return f"about {round(seconds)} s left"
    return f"about {round(seconds / 60)} min left"


def said(lead: str, found: dict | None) -> str:
    """The line a page shows: ``lead``, then how far, of how much, and how long
    is left -- "Waiting for the cache update… 45% of 26,113 tokens, about 20 s
    left"."""
    if not found:
        return lead
    parts = [f"{int(share(found) * 100)}% of {to_read(found):,} tokens"]
    rest = time_left(left(found))
    if rest:
        parts.append(rest)
    return f"{lead} " + ", ".join(parts)


def view(found: dict | None) -> dict | None:
    """What a page is handed beside the line, to draw a bar that fills: the
    share read, the tokens and the seconds left."""
    if not found:
        return None
    seconds = left(found)
    return {"share": round(share(found), 4), "read": read(found), "of": to_read(found),
            "left": None if seconds is None else round(seconds, 1)}


__all__ = ["FIELDS", "SETTLED_MS", "done", "left", "rate", "read", "reading", "said", "share",
           "time_left", "to_read", "view", "worth_showing"]
