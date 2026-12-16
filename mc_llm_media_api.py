"""A conversation's pictures and videos, and the video description library, over HTTP.

Beside the conversation's own routes, behind the same gate
(:func:`mc_llm_conversation_api.checked`: the page's own origin and the key Python
wrote into it), each a request and its answer -- nothing is held open:

    GET    {PREFIX}/media?character=&thread=
        the thread's pictures and videos as ``@media``, ``@image`` and ``@video``
        list them, newest first (:func:`mc_llm_media.listing`)
    GET    {PREFIX}/video-descriptions?character=
        the library: every description, or one character's, newest first, with
        the start of its words (:func:`mc_llm_video_descriptions.listing`)
    GET    {PREFIX}/video-descriptions/{entry}
        one description with its words
    PUT    {PREFIX}/video-descriptions/{entry}
        ``{"text": ...}``: its words changed by hand
    DELETE {PREFIX}/video-descriptions/{entry}
        deleted: the next time its video is attached, it is watched again
    GET    {PREFIX}/video-descriptions/{entry}/thumb
        its picture, the clip's contact sheet
    GET    {PREFIX}/picture-notes?character=
        what each character noted of the pictures it was shown, and found in them with
        ``@deepvision`` (:mod:`mc_llm_picture_notes`), newest first
    GET    {PREFIX}/picture-notes/{entry}
        one note, its first words and its findings
    PUT    {PREFIX}/picture-notes/{entry}
        ``{"text": ...}``: its first words changed by hand; ``{"drop_finding": n}``: one
        finding taken out
    DELETE {PREFIX}/picture-notes/{entry}
        deleted, findings and all
    GET    {PREFIX}/picture-notes/{entry}/thumb
        the small copy of its picture

What is read is read off the event loop. Nothing here logs a description's words,
a video's name or a path.
"""

from __future__ import annotations

import json
import logging

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

# Module globals, not imported inside :func:`install`: FastAPI reads a handler's
# annotations against the module's globals (the Gallery Quadrant's HTTP 422,
# CLAUDE.md).
try:                                                 # pragma: no cover - host only
    from fastapi import Request  # type: ignore
    from fastapi.responses import FileResponse, JSONResponse  # type: ignore
except Exception:                                    # pragma: no cover - tests
    Request = None  # type: ignore
    FileResponse = None  # type: ignore
    JSONResponse = None  # type: ignore

PREFIX = "/model-chain/conversation/v2"
MEDIA_ROUTE = f"{PREFIX}/media"
DESCRIPTIONS_ROUTE = f"{PREFIX}/video-descriptions"
DESCRIPTION_ROUTE = f"{PREFIX}/video-descriptions/{{entry}}"
THUMB_ROUTE = f"{PREFIX}/video-descriptions/{{entry}}/thumb"
NOTES_ROUTE = f"{PREFIX}/picture-notes"
NOTE_ROUTE = f"{PREFIX}/picture-notes/{{entry}}"
NOTE_THUMB_ROUTE = f"{PREFIX}/picture-notes/{{entry}}/thumb"
ROUTES = (MEDIA_ROUTE, DESCRIPTIONS_ROUTE, DESCRIPTION_ROUTE, THUMB_ROUTE, NOTES_ROUTE,
          NOTE_ROUTE, NOTE_THUMB_ROUTE)

MAX_JSON = 64 * 1024
"""The largest body an edit reads: a description is at most twelve thousand
characters (:data:`mc_llm_video_descriptions.MAX_CHARS`)."""


def _refused(message: str, status: int = 400, code: str = "invalid_input") -> tuple:
    return status, {"ok": False, "error": {"code": code, "message": message,
                                           "retryable": status >= 500}}


def media(character: str, thread: str) -> tuple:
    """The thread's pictures and videos. ``(status, payload)``. A page that knows
    the thread and not its character (LLM Studio's send box) names the thread
    alone, and its character is found by its id (:func:`mc_llm_media.character_of`)."""
    import mc_llm_conversation_store as store_module
    import mc_llm_media

    character = str(character or "").strip()
    if not character and thread:
        character = mc_llm_media.character_of(str(thread))
    key = store_module.Key(character=character, thread_id=str(thread or ""))
    if not key.valid:
        return _refused("Which conversation?")
    try:
        items = mc_llm_media.listing(key)
    except store_module.ConversationMissing:
        return _refused("That conversation is not here any more.", 404, "not_found")
    except store_module.StoreRefusal as refusal:
        return _refused(str(refusal), 400)
    _ranked(key, items)
    return 200, {"ok": True, "items": items, "words": list(mc_llm_media.LIST_WORDS)}


def _ranked(key, items) -> None:
    """Each item's ``rank`` in the thread's @ history (:mod:`mc_plus_history`): how often
    the thread's last messages named it, the most recent breaking a tie; 0 for none. The
    @ list puts the highest nearest the box (2026-12-15: "If I have @i, It should pull
    whichever image in that thread I've been using the most")."""
    try:
        import mc_plus_history

        found = mc_plus_history.ranks(key)["media"]
    except Exception:
        found = {}
    for item in items:
        item["rank"] = int(found.get(str(item.get("name") or ""), 0))


def descriptions(character: str | None = None) -> tuple:
    import mc_llm_video_descriptions as library

    return 200, {"ok": True, "entries": library.listing(character or None)}


def description(entry: str) -> tuple:
    import mc_llm_video_descriptions as library

    found = library.get(entry)
    if found is None:
        return _refused("That description is not in the library any more.", 404, "not_found")
    return 200, {"ok": True, "entry": found}


def edit(entry: str, body: dict) -> tuple:
    import mc_llm_video_descriptions as library

    text = (body or {}).get("text") if isinstance(body, dict) else None
    if not isinstance(text, str):
        return _refused("What should it say?")
    try:
        return 200, {"ok": True, "entry": library.edit(entry, text)}
    except library.DescriptionError as refusal:
        return _refused(str(refusal), 404 if "not in the library" in str(refusal) else 400)


def delete(entry: str) -> tuple:
    import mc_llm_video_descriptions as library

    if not library.delete(entry):
        return _refused("That description is not in the library any more.", 404, "not_found")
    return 200, {"ok": True}


def picture_notes(character: str | None = None) -> tuple:
    """What each character noted of the pictures it was shown (mc_llm_picture_notes)."""
    import mc_llm_picture_notes as notes

    return 200, {"ok": True, "entries": notes.listing(character or None)}


def picture_note(entry: str) -> tuple:
    import mc_llm_picture_notes as notes

    found = notes.get(entry)
    if found is None:
        return _refused("That note is not kept any more.", 404, "not_found")
    return 200, {"ok": True, "entry": notes.public(found)}


def edit_note(entry: str, body: dict) -> tuple:
    """A note's first words written over (``text``), or one finding taken out
    (``drop_finding``, its place)."""
    import mc_llm_picture_notes as notes

    body = body if isinstance(body, dict) else {}
    try:
        if "drop_finding" in body:
            return 200, {"ok": True, "entry": notes.delete_finding(entry,
                                                                   int(body["drop_finding"]))}
        text = body.get("text")
        if not isinstance(text, str):
            return _refused("What should it say?")
        return 200, {"ok": True, "entry": notes.edit(entry, text)}
    except (TypeError, ValueError) as refusal:
        missing = "no longer kept" in str(refusal) or "no longer there" in str(refusal)
        return _refused(str(refusal) or "That could not be changed.", 404 if missing else 400)


def delete_note(entry: str) -> tuple:
    import mc_llm_picture_notes as notes

    try:
        if not notes.delete(entry):
            return _refused("That note is not kept any more.", 404, "not_found")
    except notes.NoteError as refusal:
        return _refused(str(refusal), 500, "failed")
    return 200, {"ok": True}


def note_thumb(entry: str):
    """The small copy of the picture a note is of, or None."""
    import mc_llm_attachments
    import mc_llm_picture_notes as notes

    record = notes.picture_of(entry)
    if not record or record.startswith("plus:"):
        return None
    return mc_llm_attachments.locate(record)


def _offload(call, *args):
    """Blocking work off the event loop."""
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
        logger.debug("Model Chain: no FastAPI to register the media routes on")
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
            logger.warning("Model Chain: a conversation media request failed", exc_info=True)
            status, payload = _refused("That could not be done.", 500, "failed")
        return answer(payload, status)

    async def media_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        query = request.query_params
        return await run(media, query.get("character") or "", query.get("thread") or "")

    async def descriptions_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return await run(descriptions, request.query_params.get("character") or None)

    async def description_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        entry = request.path_params.get("entry", "")
        if request.method == "PUT":
            return await run(edit, entry, await body_of(request))
        if request.method == "DELETE":
            return await run(delete, entry)
        return await run(description, entry)

    async def thumb_route(request: Request):  # type: ignore[valid-type]
        import mc_llm_video_descriptions as library

        refused = gate(request)
        if refused is not None:
            return refused
        found = await _offload(library.thumb, request.path_params.get("entry", ""))
        if found is None or FileResponse is None:
            status, payload = _refused("That description has no picture.", 404, "not_found")
            return answer(payload, status)
        return FileResponse(str(found), media_type="image/jpeg",
                            headers={"Cache-Control": "private, max-age=300"})

    async def notes_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        return await run(picture_notes, request.query_params.get("character") or None)

    async def note_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        entry = request.path_params.get("entry", "")
        if request.method == "PUT":
            return await run(edit_note, entry, await body_of(request))
        if request.method == "DELETE":
            return await run(delete_note, entry)
        return await run(picture_note, entry)

    async def note_thumb_route(request: Request):  # type: ignore[valid-type]
        refused = gate(request)
        if refused is not None:
            return refused
        found = await _offload(note_thumb, request.path_params.get("entry", ""))
        if found is None or FileResponse is None:
            status, payload = _refused("That note has no picture.", 404, "not_found")
            return answer(payload, status)
        return FileResponse(str(found), media_type="image/jpeg",
                            headers={"Cache-Control": "private, max-age=300"})

    try:
        for path, handler, methods in ((MEDIA_ROUTE, media_route, ["GET"]),
                                       (NOTES_ROUTE, notes_route, ["GET"]),
                                       (NOTE_ROUTE, note_route, ["GET", "PUT", "DELETE"]),
                                       (NOTE_THUMB_ROUTE, note_thumb_route, ["GET"]),
                                       (DESCRIPTIONS_ROUTE, descriptions_route, ["GET"]),
                                       (DESCRIPTION_ROUTE, description_route,
                                        ["GET", "PUT", "DELETE"]),
                                       (THUMB_ROUTE, thumb_route, ["GET"])):
            if path not in existing:
                app.add_api_route(path, handler, methods=methods)
    except Exception:
        logger.debug("Model Chain: could not register the media routes", exc_info=True)
        return False
    return True


__all__ = ["DESCRIPTIONS_ROUTE", "DESCRIPTION_ROUTE", "MEDIA_ROUTE", "NOTES_ROUTE", "NOTE_ROUTE",
           "NOTE_THUMB_ROUTE", "ROUTES", "THUMB_ROUTE", "delete", "delete_note", "description",
           "descriptions", "edit", "edit_note", "install", "media", "note_thumb",
           "picture_note", "picture_notes"]
