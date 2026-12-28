"""MOSS Ref Fast's one-time download, on the Settings page.

Asked for on 2026-12-22: "please also make it so the lora can be downloaded in a setup
step in the settings menu." The section *Model Chain: MOSS Ref Fast* is one row the page
draws (``javascript/mc_moss_ref.js``): whether the adapter is here, and **Download**, with
its progress and **Cancel**.

The file is the author's own, from their page on Hugging Face at the revision it was read
at, by the downloader every llama.cpp build is fetched with: its size and SHA-256 are
below, and a download cut short goes on from what it has. This repository carries nothing
of it: neither the author's repository nor that page names a licence, so it is the user's
to fetch. It goes into ``models/moss_ref``, where the accordion looks
(:func:`mc_moss_ref.adapters`).

Nothing here logs a path.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading

import mc_gallery_quadrant
import mc_moss_ref

logger = logging.getLogger("model_chain")

# Module globals, for FastAPI under postponed annotations (the Gallery Quadrant's trap).
try:
    from fastapi import Request  # type: ignore
    from fastapi.responses import JSONResponse  # type: ignore
except Exception:  # pragma: no cover - a host without FastAPI
    Request = None  # type: ignore
    JSONResponse = None  # type: ignore

SECTION = ("model_chain_moss_ref", "Model Chain: MOSS Ref Fast")
OPT_SETUP = "model_chain_moss_ref_setup"
PREFIX = "/model-chain/moss-ref"
SOURCE = "https://huggingface.co/dawn6666/ComfyUI-MOSS-Ref-Fast"
REVISION = "be25ed41fd3c617076ed3c50d17200984de4889c"
FILE = "moss_ref_fast_v2_r64_ep11_best_step044810_loss43050.safetensors"
SIZE = 429_612_112
SHA256 = "34e758b28cbdb4389b3ac50d31ff9f14f21133fd0193a3a9ba1c17b7acf1ef4c"
"""The newest adapter on the author's page on 2026-12-28. Until then this was their first,
of 6,500 training steps; this one has 44,810."""
SPARE = 256 * 1024 * 1024

IDLE, RUNNING, FAILED = "idle", "running", "failed"


class _Cancelled(Exception):
    """The user pressed Cancel; what is downloaded so far is kept."""


_lock = threading.Lock()
_now: dict = {"state": IDLE, "done": 0, "message": "", "cancel": None}


def markup() -> str:
    return ('<div class="mc-moss-ref-host" data-mc-moss-ref="settings">'
            "<p>The download draws here once the page's scripts have loaded.</p></div>")


def settings(shared) -> dict:
    """The section's one row, as the wildcards manager's is made: never a stored value."""
    import mc_wildcards_api

    return {OPT_SETUP: mc_wildcards_api.drawn_row(shared, markup())}


def component():
    from prompt_master.provisioning.manifest import Component

    return Component(component_id="moss-ref-fast", url=f"{SOURCE}/resolve/{REVISION}/lora/{FILE}",
                     destination=FILE, size=SIZE, sha256=SHA256, version="v2")


def status() -> dict:
    """What the row shows. ``newest`` is whether the file it downloads is among those found: an
    older one is no reason to stop offering it."""
    try:
        found = list(mc_moss_ref.adapters())
    except Exception:
        logger.debug("Model Chain: MOSS Ref Fast's adapters could not be listed", exc_info=True)
        found = []
    with _lock:
        now = {key: _now[key] for key in ("state", "done", "message")}
    return {"ok": True, "installed": bool(found), "newest": FILE in found, "adapters": found, "total": SIZE,
            "source": SOURCE, **now}


def start() -> tuple:
    """Begin the download on a thread of its own; a second press while one runs changes
    nothing."""
    from pathlib import Path

    with _lock:
        if _now["state"] == RUNNING:
            return 200, None
        try:
            folder = Path(mc_moss_ref.own_folder())
            folder.mkdir(parents=True, exist_ok=True)
            part = folder / (FILE + ".part")
            held = part.stat().st_size if part.is_file() else 0
            if shutil.disk_usage(folder).free < SIZE - held + SPARE:
                return 507, "There is not enough room on the models folder's drive for it: 430 MB."
        except Exception as error:
            logger.warning("Model Chain: MOSS Ref Fast's folder could not be made (%s)",
                           type(error).__name__)
            return 500, "Its folder, models/moss_ref, could not be made."
        cancel = threading.Event()
        _now.update(state=RUNNING, done=held, message="", cancel=cancel)
    threading.Thread(target=_work, args=(folder / FILE, cancel), name="moss-ref-download",
                     daemon=True).start()
    return 200, None


def cancel() -> None:
    with _lock:
        event = _now["cancel"] if _now["state"] == RUNNING else None
    if event is not None:
        event.set()


def _work(destination, stop) -> None:
    def tick(done, _total):
        if stop.is_set():
            raise _Cancelled()
        with _lock:
            _now["done"] = int(done)

    state, message = IDLE, ""
    try:
        from prompt_master.provisioning.downloader import download

        logger.info("Model Chain: MOSS Ref Fast's adapter is being downloaded (%d MB)",
                    SIZE // 1_000_000)
        download(component(), destination, tick)
        if mc_moss_ref.describe(str(destination)) is None:
            raise ValueError("not an adapter")
        logger.info("Model Chain: MOSS Ref Fast's adapter is downloaded and checked")
    except _Cancelled:
        message = "Stopped. Download goes on from where it was."
        logger.info("Model Chain: MOSS Ref Fast's download was stopped")
    except Exception as error:
        state = FAILED
        message = ("The file that came was not the one expected, so it was not kept."
                   if isinstance(error, ValueError) else
                   "The download did not finish. Check the connection and press Download again; it "
                   "goes on from what it has.")
        logger.warning("Model Chain: MOSS Ref Fast's download failed (%s)", type(error).__name__)
    with _lock:
        _now.update(state=state, message=message, cancel=None)


# ------------------------------------------------------------------ the routes --


def handle_status():
    return JSONResponse(status())


def handle_download(request: Request):
    if not mc_gallery_quadrant.same_origin(request.headers):
        return JSONResponse({"ok": False, "error": "Only this WebUI's own page may ask for that."},
                            status_code=403)
    code, said = start()
    if said:
        return JSONResponse({**status(), "ok": False, "error": said}, status_code=code)
    return JSONResponse(status())


def handle_cancel(request: Request):
    if not mc_gallery_quadrant.same_origin(request.headers):
        return JSONResponse({"ok": False, "error": "Only this WebUI's own page may ask for that."},
                            status_code=403)
    cancel()
    return JSONResponse(status())


def install(_demo=None, app=None) -> bool:
    """Register the routes, once a UI. Never fatal."""
    if app is None or not hasattr(app, "add_api_route") or Request is None or JSONResponse is None:
        return False
    present = {getattr(route, "path", None) for route in getattr(app, "routes", [])}
    for path, method, handler in ((PREFIX, "GET", handle_status),
                                  (PREFIX + "/download", "POST", handle_download),
                                  (PREFIX + "/cancel", "POST", handle_cancel)):
        if path not in present:
            app.add_api_route(path, handler, methods=[method])
    return True
