"""The RAM disk check's route (mc_ram_disk_check, docs/07 §88).

``GET /model-chain/llm/ram-disk`` answers the reading, asking the folder again when the
last answer is more than a few seconds old: every conversation view asks as it opens.
``POST`` with ``{"action": ...}``:

- ``"check"``: ask the folder now (the dialog's **Check again**);
- ``"acknowledge"`` with ``episode``: *I understand, continue without caches*, for the
  failure on the screen;
- ``"open_settings"``: open AIM's RAM disk settings program on this computer.

Behind the page's own origin and key, as every conversation route
(:func:`mc_llm_conversation_api.checked`). :func:`install` also asks the folder once,
in the background, as Forge finishes starting.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("model_chain")

try:  # pragma: no cover - the WebUI provides FastAPI
    from fastapi import Request  # type: ignore
    from fastapi.responses import JSONResponse  # type: ignore
except Exception:  # pragma: no cover - tests without FastAPI
    Request = None  # type: ignore
    JSONResponse = None  # type: ignore

ROUTE = "/model-chain/llm/ram-disk"

ACTIONS = ("check", "acknowledge", "open_settings")


def answer(method: str, body=None) -> tuple[int, dict]:
    """``(status, payload)`` for a request to :data:`ROUTE`."""
    import mc_ram_disk_check as check

    try:
        if method == "GET":
            return 200, dict(check.check_if_old("view"), ok=True)
        body = body if isinstance(body, dict) else {}
        action = str(body.get("action") or "")
        if action == "check":
            return 200, dict(check.check("again"), ok=True)
        if action == "acknowledge":
            return 200, dict(check.acknowledge(body.get("episode")), ok=True)
        if action == "open_settings":
            opened, words = check.open_settings()
            return 200, dict(check.reading(), ok=opened, message=words)
    except Exception:
        logger.warning("Model Chain: a RAM disk request failed", exc_info=True)
        return 500, {"ok": False, "message": "The RAM disk could not be checked; the log says why."}
    return 400, {"ok": False, "message": "That is not something the RAM disk route does."}


def _offload(call, *args):
    """The check off the event loop: it waits on the drive, a few seconds at most."""
    try:
        from starlette.concurrency import run_in_threadpool

        return run_in_threadpool(call, *args)
    except ImportError:                              # pragma: no cover - tests
        async def here():
            return call(*args)

        return here()


def install(_demo=None, app=None) -> bool:
    """Register :data:`ROUTE` on the WebUI's FastAPI app and ask the folder once in the
    background. Never fatal, and idempotent: a UI reload calls it again."""
    import mc_ram_disk_check as check

    check.check_later("start")
    if app is None or not hasattr(app, "add_api_route"):
        return False
    for existing in getattr(app, "routes", []):
        if getattr(existing, "path", None) == ROUTE:
            return True
    if Request is None or JSONResponse is None:
        logger.debug("Model Chain: no FastAPI to register the RAM disk route on")
        return False

    async def ram_disk(request: Request):  # type: ignore[valid-type]
        import mc_llm_conversation_api as conversation

        try:
            conversation.checked(request)
        except conversation.Refused as refusal:
            return JSONResponse({"ok": False, "message": refusal.reason},
                                status_code=refusal.status, headers={"Cache-Control": "no-store"})
        body = {}
        if request.method == "POST":
            try:
                body = await request.json()
            except Exception:
                body = {}
        status, payload = await _offload(answer, request.method, body)
        return JSONResponse(payload, status_code=status, headers={"Cache-Control": "no-store"})

    try:
        app.add_api_route(ROUTE, ram_disk, methods=["GET", "POST"])
    except Exception:
        logger.debug("Model Chain: could not register the RAM disk route", exc_info=True)
        return False
    return True


__all__ = ["ACTIONS", "ROUTE", "answer", "install"]
