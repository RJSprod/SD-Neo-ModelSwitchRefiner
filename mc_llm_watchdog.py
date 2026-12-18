"""A watch on llama-server while a reply is being written: one that stops answering
is ended, so the card is given back and the next request starts it again.

2026-12-18, from the user's logs ("the second set of images for both never loaded
... the second time i ran it got no response"): a reply's prompt cache was being saved
when a re-roll's backup asked llama-server about its slots. Its work loop never turned
again -- no line in its log after that moment -- and the re-roll, holding the card's
turn, waited on it until the user gave up: every picture queued after it and the next
``@deepvision`` waited behind it.

The watch hears every piece a reply brings -- its words, its thinking, how far the
prompt has been read, *Restoring...* -- and only a reply that has been quiet for
:data:`QUIET_SECONDS` is looked into: llama-server is asked about its slots, a question
its work loop answers between two batches, so an answer of any kind is a loop that
turns. A reply quiet for :data:`STALL_SECONDS` whose last question also went
unanswered for :data:`PROBE_TIMEOUT` is a loop that has stopped, and the server is
ended (:meth:`mc_llm_runtime.Runtime.end_stuck`). Two minutes, because the longest
single step a healthy server takes without a word -- one batch of a long prompt on a
slow card, a slot file read or written -- is seconds to tens of seconds; a watch that
ended a working server would cost a model load.

It writes no path, no word of the conversation and nothing of the user's.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger("model_chain")

QUIET_SECONDS = 30.0
"""How long a reply may bring nothing before llama-server is asked whether it is there."""

PROBE_SECONDS = 15.0
"""How often a quiet reply's server is asked again."""

PROBE_TIMEOUT = 10.0
"""How long one question waits for its answer (as ``mc_llm_slot_cache.SLOTS_TIMEOUT``)."""

STALL_SECONDS = 120.0
"""How long a server may go without a sign of life -- a piece of the reply or an answer
to a question -- before it is ended."""

STUCK = ("llama-server stopped answering for {minutes} — not a word of the reply and no "
         "answer to a question in that time — so it was stopped to give the card back. It "
         "starts again with the next request.")
"""The sentence a reply fails with, on the status line and in the log."""


class Stuck(RuntimeError):
    """A reply whose server this watch ended. Its text is :data:`STUCK`'s sentence."""


def _minutes(seconds: float) -> str:
    whole = max(int(round(seconds / 60.0)), 1)
    if seconds < 90:
        return f"{int(round(seconds))} seconds"
    return f"{whole} minutes"


def stuck_sentence(seconds: float = STALL_SECONDS) -> str:
    return STUCK.format(minutes=_minutes(seconds))


def _answered(base_url: str, api_key: str, timeout: float) -> bool:
    """Whether llama-server answered a question about its slots in ``timeout``. Any
    answer counts -- an error is a loop that turned -- and only a time out does not.
    A connection refused is a server that is gone, which its own request will find."""
    import httpx

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with httpx.Client(timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
                          headers=headers) as client:
            client.get(f"{base_url.rstrip('/')}/slots")
        return True
    except httpx.TimeoutException:
        return False
    except Exception:
        return True


class Watch:
    """One reply's watch. :meth:`heard` with every piece; :meth:`start` before the
    reply and :meth:`stop` once it has returned, however it returned.

    ``on_stuck(sentence)`` ends the server; it is called once, on the watch's thread.
    ``ask`` answers whether the server answered (a seam for tests)."""

    def __init__(self, base_url: str, api_key: str, on_stuck, ask=None,
                 stall: float | None = None, quiet: float | None = None,
                 every: float | None = None, timeout: float | None = None):
        self.base_url = str(base_url or "")
        self.api_key = str(api_key or "")
        self._on_stuck = on_stuck
        self._ask = ask or _answered
        self.stall = STALL_SECONDS if stall is None else float(stall)
        self.quiet = QUIET_SECONDS if quiet is None else float(quiet)
        self.every = PROBE_SECONDS if every is None else float(every)
        self.timeout = PROBE_TIMEOUT if timeout is None else float(timeout)
        self._alive_at = time.monotonic()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self.stuck = ""
        """The sentence, once this watch has ended the server."""

    def heard(self) -> None:
        self._alive_at = time.monotonic()

    def start(self) -> "Watch":
        self._alive_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="model-chain-llm-watch",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._done.set()

    def _run(self) -> None:
        while not self._done.wait(min(self.every, self.quiet)):
            quiet = time.monotonic() - self._alive_at
            if quiet < self.quiet:
                continue
            try:
                answered = self._ask(self.base_url, self.api_key, self.timeout)
            except Exception:
                answered = True
            if self._done.is_set():
                return
            if answered:
                self._alive_at = time.monotonic()
                continue
            silent = time.monotonic() - self._alive_at
            if silent < self.stall:
                continue
            self.stuck = stuck_sentence(silent)
            logger.warning("Model Chain: %s", self.stuck)
            try:
                self._on_stuck(self.stuck)
            except Exception:
                logger.warning("Model Chain: could not stop a llama-server that stopped "
                               "answering", exc_info=True)
            return


def for_reply(runtime, client) -> Watch | None:
    """A watch on ``client``'s server, ended through ``runtime``, or None where there is
    nothing to watch or end: a test double, a client with no address, a runtime from
    before :meth:`~mc_llm_runtime.Runtime.end_stuck`."""
    base_url = getattr(client, "base_url", None)
    end = getattr(runtime, "end_stuck", None)
    if not isinstance(base_url, str) or not base_url or not callable(end):
        return None
    return Watch(base_url, getattr(client, "api_key", "") or "", end)


__all__ = ["PROBE_SECONDS", "PROBE_TIMEOUT", "QUIET_SECONDS", "STALL_SECONDS", "STUCK",
           "Stuck", "Watch", "for_reply", "stuck_sentence"]
