"""Videos for a conversation over HTTP: a source sent up, a clip cut from it.

Six routes beside the conversation's own, behind the same gate
(:func:`mc_llm_conversation_api.checked`: the page's own origin and the key
Python wrote into it), each a request and its answer -- nothing is held open:

    GET    {PREFIX}/videos/capability
        whether a video can be sent to the model as it is set up, why not, and
        the numbers the trimmer estimates a clip's cost with
        (:func:`mc_llm_video.capability`)
    POST   {PREFIX}/videos
        the video's bytes as the request's body -- not a form, so nothing is
        written twice -- streamed to disk as they arrive; its name, if any, in
        ``x-mc-video-name``. Answers a *source*: its token, length and size
    POST   {PREFIX}/videos/wangp
        ``{"src": ...}``: the video WanGP's gallery shows, as a source -- found
        in WanGP's outputs folder by Mini Paint NEO, never read from a path a
        page names (:func:`wangp_file`)
    POST   {PREFIX}/videos/{source}/described
        ``{"start", "end", "character" | "thread"}``: whether the character has
        written down what it saw in that part of that video already -- its
        description would be sent in the video's place (:mod:`mc_llm_media`)
    POST   {PREFIX}/videos/{source}/cut
        ``{"start", "end", "name", "look"}``: the clip cut, staged as a message's
        attachment (:func:`mc_llm_attachment_staging.stage_video`) and answered
        as a staged picture is, with the clip's numbers and its contact sheet.
        ``look``: watched again, over a description there is. The source is let go
    DELETE {PREFIX}/videos/{source}
        the source given up: the trimmer closed without a clip

What is decoded is decoded off the event loop: a blocking read in a coroutine
holds up every other request this server is answering (Mini Paint NEO's
CLAUDE.md). Nothing here logs a file's name, a path or anything a video shows.
"""

from __future__ import annotations

import json
import logging
from urllib.parse import unquote

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

# Module globals, not imported inside :func:`install`: FastAPI reads a
# handler's annotations against the module's globals, and under postponed
# annotations a name imported locally resolves to nothing (the Gallery
# Quadrant's HTTP 422, CLAUDE.md).
try:                                                 # pragma: no cover - host only
    from fastapi import Request  # type: ignore
    from fastapi.responses import JSONResponse  # type: ignore
except Exception:                                    # pragma: no cover - tests
    Request = None  # type: ignore
    JSONResponse = None  # type: ignore

PREFIX = "/model-chain/conversation/v2/videos"
CAPABILITY_ROUTE = f"{PREFIX}/capability"
UPLOAD_ROUTE = PREFIX
WANGP_ROUTE = f"{PREFIX}/wangp"
CUT_ROUTE = f"{PREFIX}/{{source}}/cut"
DESCRIBED_ROUTE = f"{PREFIX}/{{source}}/described"
SOURCE_ROUTE = f"{PREFIX}/{{source}}"
ROUTES = (CAPABILITY_ROUTE, UPLOAD_ROUTE, WANGP_ROUTE, CUT_ROUTE, DESCRIBED_ROUTE,
          SOURCE_ROUTE)

NAME_HEADER = "x-mc-video-name"
"""Where an upload's file name travels, URL-encoded. A label for the composer's
chip and nothing else: never a path, never logged."""

MAX_JSON = 16 * 1024
"""The largest body the cut and WanGP routes read."""

SCOPE = "local"
"""Every page of this WebUI shares one scope, as staged pictures do."""


def _answer(payload: dict, status: int = 200):
    return JSONResponse(payload, status_code=status, headers={"Cache-Control": "no-store"})


def _refused(message: str, status: int = 400, code: str = "invalid_input") -> tuple:
    return status, {"ok": False, "error": {"code": code, "message": message,
                                           "retryable": status >= 500}}


def capability() -> tuple:
    import mc_llm_video

    found = mc_llm_video.capability()
    found["ok"] = True
    return 200, found


def _source_answer(source) -> dict:
    found = source.describe()
    found["ok"] = True
    return found


def wangp_file(src: str):
    """The file WanGP's gallery shows at ``src``, found by Mini Paint NEO in
    WanGP's outputs folder, or ``None``.

    Asked of Mini Paint by name, as its presence report is (mc_wangp): the
    page hands over the address its gallery plays, and Mini Paint answers only
    with a video inside WanGP's own outputs -- the address names a file at
    most, it never chooses one (``minipaint_neo.wangp.studio.video_file``).
    """
    try:
        import mc_wangp

        return mc_wangp.studio_video_file(src)
    except Exception:
        logger.debug("Model Chain: Mini Paint could not find WanGP's video", exc_info=True)
        return None


def adopt_wangp(body: dict) -> tuple:
    import mc_llm_video

    src = str((body or {}).get("src") or "")
    if not src:
        return _refused("Which video?")
    found = wangp_file(src)
    if found is None:
        return _refused("That video is not one of WanGP's outputs this can read. Update Mini "
                        "Paint NEO if WanGP's gallery shows it.", 404, "not_found")
    try:
        return 200, _source_answer(mc_llm_video.adopt_file(found, SCOPE))
    except mc_llm_video.VideoError as error:
        return _refused(str(error), 422)


def cut(token: str, body: dict) -> tuple:
    """Cut the chosen stretch of a source and stage it. ``(status, payload)``."""
    import mc_llm_attachment_staging as staging
    import mc_llm_video

    source = mc_llm_video.source(token)
    if source is None:
        return _refused("That video is no longer here. Choose it again.", 404, "expired")
    said = mc_llm_video.refusal()
    if said:
        return _refused(said, 409, "video_unavailable")
    body = body if isinstance(body, dict) else {}
    try:
        import mc_llm_runtime

        factor = mc_llm_video.factor_of(mc_llm_runtime.config().mmproj)
    except Exception:
        factor = mc_llm_video.FACTOR
    try:
        clip = mc_llm_video.cut(source, body.get("start"), body.get("end"), factor)
    except mc_llm_video.VideoError as error:
        return _refused(str(error), 422)
    staged = staging.stage_video(clip, str(body.get("name") or "Video"), SCOPE,
                                 look=bool(body.get("look")), info=_settings_of(source))
    # A source is a whole video: let go of it as soon as its clip is cut.
    mc_llm_video.discard_source(token)
    logger.info("Model Chain: LLM conversation — a video clip was cut: %.1f s, %d frames at "
                "%dx%d, about %s tokens", clip.seconds, clip.frames, clip.width, clip.height,
                f"{clip.tokens:,}")
    found = staged.describe()
    found["ok"] = True
    return 200, found


def _settings_of(source):
    """The settings WanGP wrote into the whole video, read before it is let go of
    (``mc_plus_attached``: ``@object.info.attach``, ``@video.N.info``), or None; and the
    pictures it embeds kept beside them. Never raises."""
    try:
        import mc_plus_attached

        found = mc_plus_attached.settings_of_video(source.path)
        if found is not None:
            # The pictures WanGP embedded (its first frame, its references): kept beside
            # its settings, since the clip keeps neither (@video.N.info).
            mc_plus_attached.keep_embedded(found[0], found[1],
                                           mc_plus_attached.embedded_pictures(source.path))
        return found
    except Exception:
        logger.debug("Model Chain: could not read the settings a video carried", exc_info=True)
        return None


def described(token: str, body: dict) -> tuple:
    """Whether the character has a description of the part of a source the trimmer
    has chosen. ``(status, payload)``: ``described`` is the description's entry
    without its words, or ``None``."""
    import mc_llm_media
    import mc_llm_video
    import mc_llm_video_descriptions as library

    source = mc_llm_video.source(token)
    if source is None:
        return _refused("That video is no longer here. Choose it again.", 404, "expired")
    body = body if isinstance(body, dict) else {}
    character = str(body.get("character") or "").strip()
    if not character and body.get("thread"):
        character = mc_llm_media.character_of(str(body.get("thread")))
    if not character and not body.get("thread"):
        # LLM Studio's tab in a thread with nothing in it yet: the character it
        # was last left on, which is the tab's (mc_llm_state).
        import mc_llm_conversation_service as service

        character = service.remembered_selection().get("character") or ""
    if not character:
        return 200, {"ok": True, "described": None}
    video = mc_llm_video.planned_identity(source, body.get("start"), body.get("end"))
    found = library.find(video, character) if video else None
    if found is not None:
        found = {key: found.get(key) for key in ("id", "character", "written", "changed",
                                                  "edited", "words", "span", "model")}
    return 200, {"ok": True, "described": found}


def _offload(call, *args):
    """Blocking work off the event loop."""
    try:
        from starlette.concurrency import run_in_threadpool

        return run_in_threadpool(call, *args)
    except ImportError:                              # pragma: no cover - tests
        async def here():
            return call(*args)

        return here()


async def _json_body(request) -> dict:
    raw = await request.body()
    if len(raw) > MAX_JSON:
        return {}
    try:
        found = json.loads(raw.decode("utf-8") or "{}")
    except (ValueError, UnicodeDecodeError):
        return {}
    return found if isinstance(found, dict) else {}


def install(_demo=None, app=None) -> bool:
    """Register :data:`ROUTES` on the WebUI's FastAPI app. Idempotent, never fatal."""
    if app is None or not hasattr(app, "add_api_route"):
        return False
    existing = {getattr(route, "path", None) for route in getattr(app, "routes", [])}
    if all(path in existing for path in ROUTES):
        return True
    if Request is None or JSONResponse is None:
        logger.debug("Model Chain: no FastAPI to register the video routes on")
        return False

    import mc_llm_conversation_api as conversation

    def gate(request):
        try:
            conversation.checked(request)
        except conversation.Refused as refusal:
            return _answer({"ok": False, "error": {
                "code": "forbidden" if refusal.status == 403 else "auth_required",
                "message": refusal.reason, "retryable": False}}, refusal.status)
        return None

    async def capability_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        status, payload = await _offload(capability)
        return _answer(payload, status)

    async def upload_route(request: Request):  # type: ignore[valid-type]
        import mc_llm_video

        refused = gate(request)
        if refused is not None:
            return refused
        try:
            declared = int(request.headers.get("content-length") or 0)
        except ValueError:
            declared = 0
        if declared > mc_llm_video.MAX_SOURCE_BYTES:
            status, payload = _refused("That video is larger than 1 GB. Choose a shorter one, "
                                       "or a smaller copy of it.", 413)
            return _answer(payload, status)
        upload = None
        try:
            upload = await _offload(mc_llm_video.Upload, SCOPE)
            async for chunk in request.stream():
                await _offload(upload.write, chunk)
            source = await _offload(upload.finish)
        except mc_llm_video.VideoError as error:
            if upload is not None:
                await _offload(upload.abandon)
            status, payload = _refused(str(error), 422)
            return _answer(payload, status)
        except Exception:
            if upload is not None:
                await _offload(upload.abandon)
            logger.warning("Model Chain: a video upload failed", exc_info=True)
            status, payload = _refused("That video could not be received.", 500, "failed")
            return _answer(payload, status)
        found = _source_answer(source)
        found["name"] = _label(request.headers.get(NAME_HEADER))
        return _answer(found)

    async def wangp_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        status, payload = await _offload(adopt_wangp, body)
        return _answer(payload, status)

    async def cut_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        try:
            status, payload = await _offload(cut, request.path_params.get("source", ""), body)
        except Exception:
            logger.warning("Model Chain: a video clip could not be cut", exc_info=True)
            status, payload = _refused("That clip could not be cut.", 500, "failed")
        return _answer(payload, status)

    async def described_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        body = await _json_body(request)
        try:
            status, payload = await _offload(described, request.path_params.get("source", ""),
                                             body)
        except Exception:
            logger.warning("Model Chain: the video description library could not be asked",
                           exc_info=True)
            status, payload = 200, {"ok": True, "described": None}
        return _answer(payload, status)

    async def source_route(request: Request):  # type: ignore[valid-type]
        import mc_llm_video

        refused = gate(request)
        if refused is not None:
            return refused
        gone = await _offload(mc_llm_video.discard_source, request.path_params.get("source", ""))
        return _answer({"ok": bool(gone)})

    try:
        for path, handler, methods in ((CAPABILITY_ROUTE, capability_route, ["GET"]),
                                       (UPLOAD_ROUTE, upload_route, ["POST"]),
                                       (WANGP_ROUTE, wangp_route, ["POST"]),
                                       (CUT_ROUTE, cut_route, ["POST"]),
                                       (DESCRIBED_ROUTE, described_route, ["POST"]),
                                       (SOURCE_ROUTE, source_route, ["DELETE"])):
            if path not in existing:
                app.add_api_route(path, handler, methods=methods)
    except Exception:
        logger.debug("Model Chain: could not register the video routes", exc_info=True)
        return False
    return True


def _label(raw) -> str:
    """An upload's name as a label: decoded, its folders taken off, bounded."""
    try:
        text = unquote(str(raw or ""))
    except Exception:
        text = ""
    text = text.replace("\\", "/").rsplit("/", 1)[-1]
    text = "".join(character for character in text if character.isprintable())
    return text.strip()[:120]


__all__ = ["CAPABILITY_ROUTE", "CUT_ROUTE", "DESCRIBED_ROUTE", "NAME_HEADER", "ROUTES",
           "SOURCE_ROUTE", "UPLOAD_ROUTE", "WANGP_ROUTE", "adopt_wangp", "capability", "cut",
           "described", "install", "wangp_file"]
