"""Where Forge is waiting when its start stalls.

2026-12-18, from the user: "after i installed extension and rebooted, forge wont
start!" The console stopped after the theme's line, while the page was being
made, and nothing said what Forge was waiting for. Model Chain's own log file
is opened only once Forge has started (``mc_logfile.attach``), so a start that
never finishes leaves nothing in it either.

So, from the moment this extension's script is loaded until Forge has started,
Python's ``faulthandler`` is set to write every thread's stack to the console
if :data:`STALL_SECONDS` go by, and again each time as long again goes by
(``Timeout (0:02:00)!`` and then each thread, most recent call first). It is
the console's alone -- no file, no path of the user's added by this module --
and it is cancelled when Forge's ``app_started`` comes, and when the script is
unloaded. A start that finishes in time prints nothing.
"""

from __future__ import annotations

import faulthandler
import logging
import sys

logger = logging.getLogger("model_chain")

STALL_SECONDS = 120
"""Seconds from this extension's script being loaded to Forge having started
before the console is shown where every thread is."""

_armed = False


def arm(seconds: float = STALL_SECONDS) -> bool:
    """Write every thread's stack to the console if Forge has not started in
    ``seconds``, and again every ``seconds`` until :func:`disarm`. Answers whether
    it is set. Never raises: a console it cannot write to sets nothing."""
    global _armed
    stream = getattr(sys, "__stderr__", None)
    try:
        stream.fileno()
    except Exception:
        return False
    try:
        faulthandler.dump_traceback_later(seconds, repeat=True, file=stream)
    except Exception:
        logger.debug("Model Chain: the start's stall report could not be set", exc_info=True)
        return False
    _armed = True
    return True


def disarm(*_args, **_kwargs) -> None:
    """Forge has started, or the script is going: nothing more is written. Takes
    whatever ``app_started`` hands it."""
    global _armed
    if not _armed:
        return
    try:
        faulthandler.cancel_dump_traceback_later()
    except Exception:
        logger.debug("Model Chain: the start's stall report could not be cancelled",
                     exc_info=True)
    _armed = False


def armed() -> bool:
    return _armed
