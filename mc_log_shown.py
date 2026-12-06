"""Every error the page shows has a line in the log.

The user's word, 2026-12-06: "i need all errors in logs. it flashes some red
text but you don't see it in logs?" Until then a red or amber line on the
page reached ``model_chain.log`` only when the code behind it happened to log
the same thing as well, and much of it did not: :func:`mc_llm_ui.failure`
wrote its traceback at DEBUG, which the logger (at INFO) drops before the file
or the console sees it; a Gradio handler that raised was printed by Gradio to
the console alone; and everything a page script wrote on its own -- the Forge
Assistant's status line, Voice Chat's and the Voice Box's, a sheet's message,
an editor's note -- lived and died in the browser.

So every place that draws a red or amber line hands its words here as well,
and :func:`shown` writes them once, through the ``model_chain`` logger like
every other line (``mc_logfile`` puts that logger in ``model_chain.log``; the
console has it too): ``Model Chain: LLM Studio's Setup showed: <the words>``,
at WARNING for amber and ERROR for red. Three rules make that a log and not a
transcript of the screen:

* **Once.** A status line is drawn again on every poll and every beat, so a
  message is one line however often it is drawn, and another only after it
  has been off the screen for :data:`WINDOW_SECONDS` (the window slides with
  every sighting). A failure already written with its cause --
  :func:`failed`, or a run's own failure line through :func:`explained` -- is
  not written a second time by the notice that shows it.
* **Words only.** Markup is taken out and entities read, whitespace folded,
  and the line capped at :data:`MAX_TEXT` characters.
* **No name of the user's.** The privacy rule (CLAUDE.md's standing
  conventions) is that no line carries a path, a file or folder the user made
  or chose, or anything the user wrote. Absolute paths are the
  ``NoPaths`` filter's to replace, as for every line. What the page *quotes* is
  this module's: a message names a thing of the user's -- a sample, a render, a
  library file -- between quotation marks, so everything between double
  quotation marks (straight, curly or angled) is left out and an ellipsis put
  in its place. A helper whose message names a user's file outside quotes says
  so with a sentence of its own for the log (``mc_lora_render.notice``'s
  ``logged``).

Nothing here may raise: a log line that cannot be written is never the reason
a screen did not draw.
"""

from __future__ import annotations

import collections
import html
import http.client
import logging
import re
import sys
import threading
import time
import urllib.error

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory; the file, by mc_logfile."""

WINDOW_SECONDS = 300.0
"""How long a message must have been off the screen before it is written
again. Five minutes: long enough that a status line redrawn every second is
one line, short enough that the same failure an hour later is a line of its
own, between the lines of whatever was going on then."""

MAX_TEXT = 500
"""Characters of a message kept on its line. A status line is a sentence or
two; anything longer is cut with an ellipsis."""

MAX_WHERE = 80
"""Characters of the place a message was shown, which a page names."""

MAX_DETAIL = 4000
"""Characters of the lines that follow a page's uncaught error: its stack."""

MAX_DETAIL_LINES = 24

MAX_KEYS = 256
"""Distinct messages remembered for :data:`WINDOW_SECONDS`; the oldest goes
first when there are more."""

MAX_EXPLAINED = 64

MIN_EXPLAINED = 12
"""A failure's words shorter than this never stand for another message: a
bare "Failed." inside a longer sentence is not the same failure."""

LEVELS = {"warn": logging.WARNING, "warning": logging.WARNING, "error": logging.ERROR}
"""The kinds that are written, and at what level. ``info``, ``ok`` and the rest
are what the page says while things go right, and are not."""

SURFACES = (
    ("mc_llm_setup_panel", "LLM Studio's Setup"),
    ("mc_llm_chat_panel", "LLM Studio's Conversation"),
    ("mc_llm_minimax_panel", "LLM Studio's MiniMax workspace"),
    ("mc_llm_krea_panel", "LLM Studio's Krea workspace"),
    ("mc_llm_prompt_panel", "LLM Studio's Prompt Studio"),
    ("mc_llm_", "LLM Studio"),
    ("mc_voice_box", "the Voice Box"),
    ("mc_voice_", "Voice Chat"),
    ("mc_lora_mix", "LoRA Details' Mix"),
    ("mc_lora_details", "the LoRA dialog"),
    ("mc_lora_", "LoRA Details"),
    ("mc_extra_networks", "LoRA Details"),
    ("model_chain_krea_creative", "Creative Mode"),
)
"""Which screen a module draws, by the start of its name: the first that
matches. A module Forge loads from ``scripts/`` is named after its file,
``.py`` and all, which the prefixes match as well."""

SENTENCE_TYPES = frozenset({
    "NotConfigured", "Unavailable", "VisionUnavailable", "NotLocal", "RevisionMismatch",
    "StreamAborted", "SourceMismatch",
})
"""Exceptions this extension raises on purpose with a sentence for the screen,
beside every one whose name ends ``Refused``, ``Refusal`` or ``Rejected``. Their
traceback says where the sentence was written, which nobody needs."""

SENTENCE_PREFIXES = ("LLM error:", "LLM HTTP ", "LLM connection failed:")
"""How the vendored llama-server client words what the server answered or
that it could not be reached: the server's sentence, not this extension's
code, so no traceback goes with it."""

_SENTENCE_CLASSES = (ConnectionError, TimeoutError, http.client.HTTPException,
                     urllib.error.URLError)

_BREAK = re.compile(r"<\s*br\s*/?\s*>|</\s*(?:p|div|li|tr|h[1-6])\s*>", re.IGNORECASE)
_TAG = re.compile(r"<[^<>]*>")
_QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|«[^»\n]*»')
_SPACE = re.compile(r"\s+")

_lock = threading.Lock()
_seen: "collections.OrderedDict[tuple, float]" = collections.OrderedDict()
_explained: "collections.OrderedDict[str, float]" = collections.OrderedDict()


def _unnamed(found: re.Match) -> str:
    quoted = found.group(0)
    return quoted[0] + "…" + quoted[-1]


def plain(text) -> str:
    """What a line says of a shown message: its words, without markup.

    Tags out (a line break as a space), entities read, every double-quoted
    span left out (the module's docstring says why), whitespace folded, and
    no more than :data:`MAX_TEXT` characters.
    """
    if text is None:
        return ""
    words = str(text)
    words = _BREAK.sub(" ", words)
    words = _TAG.sub("", words)
    words = html.unescape(words)
    words = _QUOTED.sub(_unnamed, words)
    words = _SPACE.sub(" ", words).strip()
    if len(words) > MAX_TEXT:
        words = words[:MAX_TEXT - 1].rstrip() + "…"
    return words


def surface(module: str, default: str = "the page") -> str:
    """The screen a module draws, from its name (:data:`SURFACES`)."""
    name = str(module or "")
    for prefix, label in SURFACES:
        if name.startswith(prefix):
            return label
    return default


def surface_of(depth: int = 2, default: str = "the page") -> str:
    """The screen drawn by whoever called the helper that calls this.

    ``depth`` counts frames from this function: 1 is the helper (a ``notice``),
    2 its caller, whose module says which screen the line is on.
    """
    try:
        frame = sys._getframe(depth)
        name = frame.f_globals.get("__name__", "")
    except Exception:
        name = ""
    return surface(name, default)


def first(key, now: float | None = None) -> bool:
    """Whether ``key`` is news: not seen within :data:`WINDOW_SECONDS`.

    Every call is a sighting and moves the window, so a message that is drawn
    again and again is news once, and again only after it has been away for
    the whole window. Bounded by :data:`MAX_KEYS`, the oldest forgotten first.
    """
    moment = time.monotonic() if now is None else now
    with _lock:
        last = _seen.pop(key, None)
        _seen[key] = moment
        while len(_seen) > MAX_KEYS:
            _seen.popitem(last=False)
    return last is None or moment - last >= WINDOW_SECONDS


def explained(text) -> None:
    """Say that a failure's words are in the log already, with their cause.

    A notice that then shows them -- on its own or inside a longer sentence,
    on this screen or another, from the server or from a page -- adds no line
    of its own while it keeps being shown.
    """
    try:
        words = plain(text)
        if len(words) < MIN_EXPLAINED:
            return
        with _lock:
            _explained.pop(words, None)
            _explained[words] = time.monotonic()
            while len(_explained) > MAX_EXPLAINED:
                _explained.popitem(last=False)
    except Exception:
        pass


def _is_explained(words: str, now: float) -> bool:
    with _lock:
        for said, when in list(_explained.items()):
            if now - when >= WINDOW_SECONDS:
                del _explained[said]
                continue
            if said in words:
                _explained.move_to_end(said)
                _explained[said] = now
                return True
    return False


def _detail(detail) -> str:
    if not detail:
        return ""
    lines = []
    for raw in str(detail).splitlines():
        line = _SPACE.sub(" ", _QUOTED.sub(_unnamed, raw)).strip()
        if line:
            lines.append("    " + line[:MAX_TEXT])
        if len(lines) >= MAX_DETAIL_LINES:
            break
    return "\n".join(lines)[:MAX_DETAIL]


def shown(text, kind: str = "error", where: str = "the page", detail: str = "") -> bool:
    """Write one line for a message the page showed in red or amber.

    ``kind`` is the notice's: ``error`` is written at ERROR, ``warn`` at
    WARNING, anything else not at all. ``where`` names the screen.
    ``detail`` is lines to go under it -- a page script's stack -- each folded
    and the whole capped. Returns whether a line was written; never raises.
    """
    try:
        level = LEVELS.get(str(kind or "").lower())
        if level is None:
            return False
        words = plain(text)
        if not words:
            return False
        place = plain(where)[:MAX_WHERE] or "the page"
        now = time.monotonic()
        if _is_explained(words, now):
            return False
        if not first(("shown", place, level, words), now):
            return False
        extra = _detail(detail)
        if extra:
            logger.log(level, "Model Chain: %s showed: %s\n%s", place, words, extra)
        else:
            logger.log(level, "Model Chain: %s showed: %s", place, words)
        return True
    except Exception:
        return False


def sentence_only(error: BaseException | None) -> bool:
    """Whether a failure is a sentence and nothing more: no traceback with it.

    A refusal this extension raises on purpose (:data:`SENTENCE_TYPES`, and
    every ``…Refused``, ``…Refusal`` or ``…Rejected``), a connection that went
    or never came -- ``[WinError 10054]`` is one -- or what llama-server said
    (:data:`SENTENCE_PREFIXES`). Its cause counts too: the client words a lost
    connection as its own ``RuntimeError`` raised from the socket's error.
    """
    if error is None:
        return True
    current, steps = error, 0
    while current is not None and steps < 8:
        if isinstance(current, _SENTENCE_CLASSES):
            return True
        name = type(current).__name__
        if name in SENTENCE_TYPES or name.endswith(("Refused", "Refusal", "Rejected")):
            return True
        current, steps = current.__cause__, steps + 1
    try:
        return str(error).startswith(SENTENCE_PREFIXES)
    except Exception:
        return False


def trace(error: BaseException | None):
    """``exc_info`` for a log call: the error's traceback, or None for one
    that is a sentence only (:func:`sentence_only`) or has no traceback."""
    if error is None or sentence_only(error):
        return None
    if getattr(error, "__traceback__", None) is None:
        return None
    return (type(error), error, error.__traceback__)


def failed(text, error: BaseException | None, where: str = "LLM Studio") -> bool:
    """Write one line for a failure about to be shown, with its cause.

    ``Model Chain: <where> failed: <Type>: <words>`` at WARNING, with the
    traceback unless the error is a sentence only. The words are then
    :func:`explained`, so the notice that shows them adds no second line.
    Once a window per place, type and words, like :func:`shown`; never raises.
    """
    try:
        words = plain(text)
        kind = type(error).__name__ if error is not None else "Error"
        if not words:
            words = kind
        place = plain(where)[:MAX_WHERE] or "the page"
        explained(words)
        if not first(("failed", place, kind, words)):
            return False
        logger.warning("Model Chain: %s failed: %s: %s", place, kind, words,
                       exc_info=trace(error))
        return True
    except Exception:
        return False


def forget() -> None:
    """Forget every message seen. For tests, and nothing else."""
    with _lock:
        _seen.clear()
        _explained.clear()
