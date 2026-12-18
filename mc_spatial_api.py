"""Enhanced deep vision over HTTP: its switch in Conversation+'s Settings, and the
Spatial view of a picture note in the library (docs/30-spatial.md §9.1, §11).

Beside the conversation's own routes, behind the same gate
(:func:`mc_llm_conversation_api.checked`: the page's own origin and the key Python
wrote into it), each a request and its answer -- nothing is held open:

    GET    {PREFIX}/plus/spatial
        the switch, the depth map's detail and the runtime's state
        (:func:`mc_spatial_runtime.status`): what the room's ⚙ Settings draws
    POST   {PREFIX}/plus/spatial
        ``{"setup": true}``: the one-click Set up -- the runtime and its models
        installed on a thread of their own (the state says how far it is), then the
        tools turned on; ``{"on": true}`` is the same while nothing is installed, and
        turns them on at once once it is; ``{"on": false}``, ``{"quality":
        "compact"}``, ``{"install": true}`` (install again, the switch as it is) or
        ``{"uninstall": true}`` (removed, and so off)
    GET    {PREFIX}/picture-notes/{entry}/spatial
        what is kept of the note's picture (:func:`mc_spatial_tools.inspect`), and
        whether the switch is on: off, the view is read-only
    POST   {PREFIX}/picture-notes/{entry}/spatial
        ``{"action": "retry", "kind": "pose"|"depth"}``: one retry, at the setting
        after the last one kept (``"attempt": n`` for the n-th) -- the page asks for 1,
        5 or 10 one after another, showing each as it comes, and stops asking to cancel; ``{"action": "choose", "id"}``:
        Make active, a pending finding in the note; ``{"action": "lift"}``: Refresh
        from the active pose
    GET    {PREFIX}/picture-notes/{entry}/spatial/depth/{item}
        a depth as a grey picture, white nearest
    GET    {PREFIX}/picture-notes/{entry}/spatial/svg/{item}
        a map's full SVG; ``?download=1`` to save it

The record a note is of never leaves the server. Nothing here logs a picture, a path or
a note's words.
"""

from __future__ import annotations

import io
import json
import logging

logger = logging.getLogger("model_chain")

# Module globals: FastAPI reads a handler's annotations against them (CLAUDE.md).
try:                                                 # pragma: no cover - host only
    from fastapi import Request  # type: ignore
    from fastapi.responses import JSONResponse, Response  # type: ignore
except Exception:                                    # pragma: no cover - tests
    Request = None  # type: ignore
    JSONResponse = None  # type: ignore
    Response = None  # type: ignore

PREFIX = "/model-chain/conversation/v2"
STATE_ROUTE = f"{PREFIX}/plus/spatial"
INSPECT_ROUTE = f"{PREFIX}/picture-notes/{{entry}}/spatial"
DEPTH_ROUTE = f"{PREFIX}/picture-notes/{{entry}}/spatial/depth/{{item}}"
SVG_ROUTE = f"{PREFIX}/picture-notes/{{entry}}/spatial/svg/{{item}}"
ROUTES = (STATE_ROUTE, INSPECT_ROUTE, DEPTH_ROUTE, SVG_ROUTE)

MAX_JSON = 16 * 1024
QUALITY_LABELS = {"compact": "Compact (about 400 tokens)",
                  "standard": "Standard (about 1,100 tokens)",
                  "detailed": "Detailed (about 3,400 tokens)"}
OFF = ("Enhanced deep vision is off. Turn it on in Conversation+'s ⚙ Settings to change "
       "what is kept here.")


def _refused(message: str, status: int = 400, code: str = "invalid_input") -> tuple:
    return status, {"ok": False, "error": {"code": code, "message": message,
                                           "retryable": status >= 500}}


# ---------------------------------------------------------------- the switch --

# Set up asked for the tools to be on once the install has finished; Off while it runs
# takes that back.
_on_when_ready = {"wanted": False}


def state() -> tuple:
    """The switch, the depth map's detail and the runtime, for the room's Settings."""
    import mc_spatial_depth as depth
    import mc_spatial_runtime as runtime
    import mc_spatial_tools as tools

    found = runtime.status()
    setting_up = bool((found.get("progress") or {}).get("running"))
    return 200, {"ok": True, "on": tools.enabled(), "quality": tools.default_quality(),
                 "qualities": [{"value": name, "label": QUALITY_LABELS.get(name, name)}
                               for name in depth.QUALITIES],
                 "ready": bool(found.get("ready")), "setting_up": setting_up,
                 "on_when_ready": setting_up and _on_when_ready["wanted"],
                 "runtime": found}


def _turn_on_once_ready() -> None:
    import mc_spatial_runtime as runtime
    import mc_spatial_tools as tools

    if _on_when_ready["wanted"] and runtime.ready():
        tools.set_enabled(True)
    _on_when_ready["wanted"] = False


def setup() -> None:
    """One click: install what is missing, then turn the tools on. Installed already,
    they are turned on at once. A machine with no runtime to install is refused in
    its own sentence."""
    import mc_spatial_runtime as runtime
    import mc_spatial_tools as tools

    if runtime.ready():
        tools.set_enabled(True)
        return
    found = runtime.status()
    if not found.get("supported"):
        raise runtime.SpatialRuntimeError(str(found.get("message") or
                                              "There is no runtime for this machine."))
    _on_when_ready["wanted"] = True
    runtime.install_in_background(after=_turn_on_once_ready)


def state_set(body: dict) -> tuple:
    """Set up, turn it on or off, choose the map's detail, or install again or remove
    the runtime."""
    import mc_spatial_runtime as runtime
    import mc_spatial_tools as tools

    body = body if isinstance(body, dict) else {}
    try:
        if body.get("setup") or body.get("on") is True:
            setup()
        elif "on" in body:
            _on_when_ready["wanted"] = False
            tools.set_enabled(False)
        if "quality" in body:
            tools.set_quality(str(body["quality"] or ""))
        if body.get("install"):
            runtime.install_in_background()
        if body.get("uninstall"):
            _on_when_ready["wanted"] = False
            tools.set_enabled(False)
            runtime.stop("its runtime is being removed")
            runtime.uninstall()
    except tools.SpatialError as refusal:
        return _refused(str(refusal), 400)
    except runtime.SpatialRuntimeError as refusal:
        return _refused(str(refusal), 409, "refused")
    return state()


# ---------------------------------------------------------- the Spatial view --

def _note(entry: str):
    """``(note, record)`` for a note that can have spatial data, else ``(None, "")``."""
    import mc_llm_picture_notes as notes

    found = notes.get(entry)
    if found is None:
        return None, ""
    record = str(found.get("picture") or "")
    if not record or record.startswith("plus:"):
        return found, ""
    return found, record


def inspected(entry: str) -> tuple:
    """What is kept of a note's picture, for its Spatial view."""
    import mc_spatial_tools as tools

    found, record = _note(entry)
    if found is None:
        return _refused("That note is not kept any more.", 404, "not_found")
    on = tools.enabled()
    if not record:
        return 200, {"ok": True, "on": on, "kept": False,
                     "said": "A made picture has no spatial data of its own."}
    import mc_spatial_store as store

    if not store.exists(record):
        return 200, {"ok": True, "on": on, "kept": False,
                     "said": "Nothing spatial is kept of this picture yet: ask "
                             "@deepvision about it in Conversation+."
                     if on else OFF}
    return 200, {"ok": True, "on": on, "kept": True, "said": "" if on else OFF,
                 "spatial": tools.inspect(record)}


def act(entry: str, body: dict) -> tuple:
    """A retry, Make active, or Refresh from the active pose. Only while it is on."""
    import mc_llm_attachments
    import mc_spatial_runtime as runtime
    import mc_spatial_tools as tools

    found, record = _note(entry)
    if found is None:
        return _refused("That note is not kept any more.", 404, "not_found")
    if not record:
        return _refused("A made picture has no spatial data of its own.")
    if not tools.enabled():
        return _refused(OFF, 409, "off")
    body = body if isinstance(body, dict) else {}
    action = str(body.get("action") or "")
    try:
        if action == "retry":
            source = mc_llm_attachments.shown_file(record)
            if source is None:
                return _refused("The picture is not kept any more.", 404, "not_found")
            kind = str(body.get("kind") or "")
            attempt = body.get("attempt")
            attempt = tools.next_attempt(record, kind) if attempt is None else int(attempt)
            made = tools.retry(record, source, kind, attempt)
            logger.info("Model Chain: spatial — a retry was kept (%s)", made["id"])
            return 200, dict(inspected(entry)[1], made=made)
        if action == "choose":
            chosen = tools.choose(record, str(body.get("id") or ""),
                                  str(found.get("character") or ""))
            return 200, dict(inspected(entry)[1], chosen=chosen)
        if action == "lift":
            made = tools.lift_active(record, int(body.get("person") or 1))
            return 200, dict(inspected(entry)[1], made={"id": made})
    except tools.SpatialError as refusal:
        return _refused(str(refusal), 400)
    except runtime.SpatialRuntimeError as refusal:
        return _refused(str(refusal), 409, "refused")
    except (TypeError, ValueError) as refusal:
        return _refused(str(refusal) or "That could not be done.")
    return _refused("Retry, choose or lift?")


def depth_picture(entry: str, item: str) -> bytes | None:
    """A kept depth as a grey PNG, white nearest; ``None`` for none."""
    import numpy
    from PIL import Image

    import mc_spatial_store as store

    _found, record = _note(entry)
    if not record or not store.valid_id(item):
        return None
    array = store.load_depth(record, item)
    if array is None:
        return None
    values = numpy.nan_to_num(numpy.asarray(array, dtype=numpy.float32), nan=0.0)
    grey = (numpy.clip(values, 0.0, 1.0) * 255.0 + 0.5).astype(numpy.uint8)
    buffer = io.BytesIO()
    Image.fromarray(grey, "L").save(buffer, format="PNG")
    return buffer.getvalue()


def map_svg(entry: str, item: str) -> str | None:
    """A kept map's full SVG (§6.4), or ``None``."""
    import mc_spatial_depth as depth
    import mc_spatial_store as store

    _found, record = _note(entry)
    if not record or not store.valid_id(item):
        return None
    made = store.load_map(record, item)
    return depth.svg(made) if made else None


# ------------------------------------------------------------------ routes --

def _offload(call, *args):
    try:
        from starlette.concurrency import run_in_threadpool

        return run_in_threadpool(call, *args)
    except ImportError:                              # pragma: no cover - tests
        async def here():
            return call(*args)

        return here()


def install(_demo=None, app=None) -> bool:
    """Register :data:`ROUTES` on the WebUI's FastAPI app. Idempotent, never fatal."""
    if app is None or not hasattr(app, "add_api_route"):
        return False
    existing = {getattr(route, "path", None) for route in getattr(app, "routes", [])}
    if all(path in existing for path in ROUTES):
        return True
    if Request is None or JSONResponse is None:
        return False

    import mc_llm_conversation_api as conversation

    def answer(payload: dict, status: int = 200):
        return JSONResponse(payload, status_code=status, headers={"Cache-Control": "no-store"})

    def gate(request):
        try:
            conversation.checked(request)
        except conversation.Refused as refusal:
            return answer({"ok": False, "error": {
                "code": "forbidden" if refusal.status == 403 else "auth_required",
                "message": refusal.reason, "retryable": False}}, refusal.status)
        return None

    async def body_of(request) -> dict:
        raw = await request.body()
        if len(raw) > MAX_JSON:
            return {}
        try:
            found = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            return {}
        return found if isinstance(found, dict) else {}

    async def run(call, *args):
        try:
            status, payload = await _offload(call, *args)
        except Exception:
            logger.warning("Model Chain: an Enhanced deep vision request failed", exc_info=True)
            status, payload = _refused("That could not be done; the log says why.", 500,
                                       "failed")
        return answer(payload, status)

    async def state_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        if request.method == "POST":
            return await run(state_set, await body_of(request))
        return await run(state)

    async def inspect_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        entry = request.path_params.get("entry", "")
        if request.method == "POST":
            return await run(act, entry, await body_of(request))
        return await run(inspected, entry)

    async def depth_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        made = await _offload(depth_picture, request.path_params.get("entry", ""),
                              request.path_params.get("item", ""))
        if made is None:
            status, payload = _refused("That depth is not kept.", 404, "not_found")
            return answer(payload, status)
        return Response(made, media_type="image/png",
                        headers={"Cache-Control": "private, max-age=300"})

    async def svg_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        item = request.path_params.get("item", "")
        made = await _offload(map_svg, request.path_params.get("entry", ""), item)
        if made is None:
            status, payload = _refused("That map is not kept.", 404, "not_found")
            return answer(payload, status)
        headers = {"Cache-Control": "no-store"}
        if request.query_params.get("download"):
            headers["Content-Disposition"] = f'attachment; filename="depth-map-{item}.svg"'
        return Response(made, media_type="image/svg+xml", headers=headers)

    try:
        for path, handler, methods in ((STATE_ROUTE, state_route, ["GET", "POST"]),
                                       (INSPECT_ROUTE, inspect_route, ["GET", "POST"]),
                                       (DEPTH_ROUTE, depth_route, ["GET"]),
                                       (SVG_ROUTE, svg_route, ["GET"])):
            if path not in existing:
                app.add_api_route(path, handler, methods=methods)
    except Exception:
        logger.debug("Model Chain: could not register the spatial routes", exc_info=True)
        return False
    return True


__all__ = ["DEPTH_ROUTE", "INSPECT_ROUTE", "ROUTES", "STATE_ROUTE", "SVG_ROUTE", "act",
           "depth_picture", "inspected", "install", "map_svg", "setup", "state", "state_set"]
