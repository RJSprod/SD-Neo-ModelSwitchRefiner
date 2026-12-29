"""The Forge Assistant's journal: what the page saw, in the extension's own log.

What the page writes here goes into the log the user already shares:

    <WebUI data directory>/model_chain_llm/logs/model_chain.log

one line per entry, through the ``model_chain`` logger like every other line
(:mod:`mc_logfile` writes that logger to the file; the console gets it too),
so an entry sits between the lines of whatever else was going on. The route
(``POST /model-chain/conversation/v2/journal``, behind the same key as every
conversation route) takes the entry as the page sends it. Nothing of it is
read into anything here, on purpose: the point is what the browser said, not
what the server made of it.

Three kinds are kept. ``churn``, from the quiet-page watch (``watchChurn`` in
``javascript/forge_assistant.js``) -- a page that kept updating while nobody
was doing anything, with the nodes whose child lists changed most. And
``shown`` (2026-12-06), at the user's word: "i need all errors in logs. it
flashes some red text but you don't see it in logs?" -- a red or amber line a
page script drew on its own, with no server behind it to log it: the Forge
Assistant's status line, Voice Chat's and the Voice Box's, a sheet's message,
an editor's note, and an error a script of this extension's did not catch
(``javascript/mc_shown.js`` sends them, once each). An entry is
``{kind, where, level, text}`` and, for an uncaught error, ``detail``, its
stack with every address cut to its file's name; it is written as the
server's own red and amber lines are, through :func:`mc_log_shown.shown`:
``Model Chain: <where> showed: <text>`` at WARNING or ERROR, once a window,
with what it quotes left out. And ``slow`` (:func:`slow`), a picture that kept
the reader waiting for full screen, in numbers alone.

The journal was built for another, ``drag``: every drag of the flyout wrote
an account of itself here (handoff 43, docs/22 §3.34), and that account is
how a Gecko browser was found panning the page under a finger whatever the
page said about the touch. The question answered and the hold built, the
user asked for those lines to go: "remove those flyout movement logs from all
logs, i should not see those drag events anymore". The page sends none now,
and one from a page loaded before the update -- until that page is reloaded
-- is answered and not written (:data:`RETIRED`).
"""

from __future__ import annotations

import json
import logging

import mc_log_shown
import mc_logfile

logger = logging.getLogger("model_chain")

FILE = mc_logfile.FILENAME
"""Where an entry lands: the extension's log, ``model_chain.log``."""

MAX_ENTRY = 64 * 1024
"""One entry, serialised. The page's run to a kilobyte or two; a bigger one
is not one of its entries."""

KINDS = ("churn", "shown", "slow")
"""What the journal keeps: ``churn``, the quiet-page watch's line, ``shown``, a
red or amber line a page script drew, and ``slow``, a picture that took a second
or more to open full screen, with where the time went (2026-12-29: "it all took
about 5 seconds each to open")."""

SLOW_KEYS = ("total", "page", "line", "server", "made", "download", "kb",
             "heard", "made_view", "pause")
"""What a ``slow`` entry says, each a whole number: milliseconds from the press
until the picture was drawn, and of them the page's own work, the wait behind
other pictures, the wait for the server's answer, the server making its copy and
the download; the copy's size in kilobytes; and of the page's own work, the time
before it heard the press, making the view, and the longest the browser then drew
nothing."""
MAX_SLOW = 3_600_000

SHOWN_KEYS = frozenset({"kind", "where", "level", "text", "detail"})
SHOWN_LEVELS = ("warn", "error")
MAX_WHERE = 80
MAX_TEXT = 2000
MAX_DETAIL = 8000
"""A ``shown`` entry's limits, in characters. The page cuts its own to less;
more than this is not one of its entries."""

REFUSED_KIND = "The journal keeps three kinds of entry: churn, shown and slow."

RETIRED = ("drag",)
"""What it no longer keeps: ``drag``, the flyout's account of each drag,
removed at the user's word. Answered, so a page loaded before the update has
nothing to complain of, and never written."""


def summary(entry: dict) -> str:
    """``24 after-update runs in 7.3 s, nothing pressed for 12 s; most
    changed: div#txt2img_settings 40, div.progress 12``: the page's
    after-update runs while it was idle, and the nodes whose child lists
    changed most -- where to look for the callback that keeps the page
    updating. One clause, so the line reads before its JSON does."""
    runs = entry.get("runs")
    seconds = entry.get("seconds")
    quiet = entry.get("quiet")
    head = f"{runs if isinstance(runs, (int, float)) else '?'} after-update runs"
    if isinstance(seconds, (int, float)):
        head += f" in {seconds:g} s"
    if isinstance(quiet, (int, float)):
        head += f", nothing pressed for {quiet:g} s"
    targets = entry.get("targets")
    if isinstance(targets, list) and targets:
        named = [f"{item.get('node')} {item.get('count')}" for item in targets if isinstance(item, dict)]
        if named:
            head += "; most changed: " + ", ".join(named)
    return head


def shown(entry: dict) -> tuple[str, str, str, str]:
    """``(where, level, text, detail)`` of a ``shown`` entry. Raises
    ValueError for one that is not: a key it does not have, a level that is
    neither warn nor error, a place or a text empty or longer than the page
    ever sends."""
    if not isinstance(entry, dict) or entry.get("kind") != "shown":
        raise ValueError("That is not a shown entry.")
    if set(entry) - SHOWN_KEYS:
        raise ValueError("A shown entry has a place, a level, a text and a detail, and no more.")
    where, level, text = entry.get("where"), entry.get("level"), entry.get("text")
    detail = entry.get("detail", "")
    if level not in SHOWN_LEVELS:
        raise ValueError("A shown entry's level is warn or error.")
    if not isinstance(where, str) or not where.strip() or len(where) > MAX_WHERE:
        raise ValueError("A shown entry names where it was shown, briefly.")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        raise ValueError("A shown entry's text is a line, not empty and not a page.")
    if detail is None:
        detail = ""
    if not isinstance(detail, str) or len(detail) > MAX_DETAIL:
        raise ValueError("A shown entry's detail is a stack, not a page.")
    return where, level, text, detail


def slow(entry: dict) -> str:
    """The line of a ``slow`` entry. Raises ValueError for one that is not: numbers alone,
    so nothing of the user's can be in it."""
    if set(entry) != {"kind", *SLOW_KEYS}:
        raise ValueError("A slow entry says " + ", ".join(SLOW_KEYS) + ", and no more.")
    said = {}
    for key in SLOW_KEYS:
        value = entry[key]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_SLOW:
            raise ValueError("A slow entry's numbers are whole ones.")
        said[key] = value if key == "kb" else f"{value / 1000:.1f} s"
    return (f"Model Chain: a picture took {said['total']} to open full screen: {said['line']} "
            f"behind other pictures, {said['server']} for the server to answer (its copy took "
            f"{said['made']} to make), {said['download']} to download {said['kb']} KB, "
            f"{said['page']} in the page itself ({said['heard']} before it heard the press, "
            f"{said['made_view']} to make the view, then at most {said['pause']} with nothing drawn)")


def line(entry: dict) -> str:
    """The log line for one entry. Raises ValueError for what is not one.

    A ``shown`` entry's line is its first: the place and the words, as
    :func:`mc_log_shown.shown` writes them."""
    if not isinstance(entry, dict):
        raise ValueError("An entry is an object.")
    kind = entry.get("kind")
    if kind not in KINDS:
        raise ValueError(REFUSED_KIND)
    if kind == "slow":
        return slow(entry)
    if kind == "shown":
        where, _level, text, _detail = shown(entry)
        return (f"Model Chain: {mc_log_shown.plain(where)[:mc_log_shown.MAX_WHERE]} "
                f"showed: {mc_log_shown.plain(text)}")
    try:
        serialised = json.dumps({key: value for key, value in entry.items() if key != "kind"},
                                ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    except (TypeError, ValueError):
        raise ValueError("An entry is JSON.")
    if len(serialised.encode("utf-8")) > MAX_ENTRY:
        raise ValueError("That entry is too large to be one.")
    return f"Model Chain: Forge Assistant {kind} ({summary(entry)}): {serialised}"


def record(entry: dict) -> str | None:
    """Write one entry to the log. Returns the file's name, or None for a
    retired kind, which is answered and not written. Raises ValueError for
    what is not an entry; never for the log itself, which is the console's
    as well and cannot fail to be the console's.

    A ``shown`` entry is written by :func:`mc_log_shown.shown`, at its level
    and once a window like the server's own red and amber lines, so the same
    line from two tabs is one line, and a failure the server has written with
    its cause (:func:`mc_log_shown.explained`) is not written again when a page
    shows its words; the file's name is the answer whether or not this one was
    new."""
    if isinstance(entry, dict) and entry.get("kind") in RETIRED:
        return None
    if isinstance(entry, dict) and entry.get("kind") == "shown":
        where, level, text, detail = shown(entry)
        mc_log_shown.shown(text, level, where=where, detail=detail)
        return FILE
    written = line(entry)
    logger.info(written)
    return FILE
