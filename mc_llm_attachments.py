"""Where a conversation's pictures live, and how a transcript shows them.

A chat used to carry its attachments inside itself: the JPEG the model was
shown, base64-encoded, in the same JSON file as the words. That is durable and
it is honest -- what the file holds is exactly what was sent -- and it is wrong
in three ways that only appear once somebody actually uses it.

*It cannot be shown.* The transcript is streamed to the browser on every token,
so a picture inside a message is re-sent on every token: a hundred and fifty
kilobytes per chunk, per image, for the length of a reply. What that buys is a
line of italic text saying a picture was attached, because embedding the thing
itself was never affordable.

*It cannot be found.* A picture inside a JSON file is not a picture on a disk.
There is no folder to open, nothing to look through, and no way to delete one
without editing a conversation by hand.

*It cannot be shared between turns.* The same picture attached twice is stored
twice, and a thread branched five times is six copies.

So the bytes go on disk, under a folder this extension owns and a person can
open, and the conversation keeps a short relative path to them. The transcript
then shows the picture itself through the host's own ``file=`` route, which
costs a path per token instead of a photograph.

    <LLM data root>/chat-images/<character>/<content hash>.jpg

Content-addressed inside the character's folder: the same picture attached
twice is one file, a branch shares its parent's pictures rather than copying
them, and an edit that re-attaches the same photograph writes nothing. Filed by
character so the folder can be browsed by somebody looking for "the pictures I
sent to this character", which is the way anybody would go looking.

Nothing here deletes. A picture may be reachable from several threads and from
several branches of one thread, so no thread can know whether it is the last
one holding it -- and a "tidy up" that guessed wrong would take away part of a
conversation. The folder is the user's; the request was to be able to find and
delete these by hand, and that is exactly what it is for.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import threading
from pathlib import Path
from urllib.parse import quote

import mc_llm_paths

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

DIRNAME = "chat-images"
"""The folder, under the LLM data root, beside ``chats`` and ``characters``."""

SUFFIX = ".jpg"
"""What is written. One format because there is one encoder: every picture that
reaches here goes through the vendored preprocessor, which produces the sized
JPEG that inference is sent -- a decoded picture through :func:`jpeg_bytes`,
bytes that arrive already encoded through :func:`fit_bytes`."""

VISION_MAX_SIDE = 640
"""The longest side a picture may have when it reaches the model.

640, down from 768, for what the pictures are used for -- a pose, an outfit
on a subject, never a face to identify -- and for what the two model families
in the catalogue do with the pixels. Qwen 3.5's encoder spends one token per
32 by 32 pixels, so a 768-pixel square is 576 tokens and a 640-pixel one 400;
llama.cpp sizes a Gemma 4 picture to the nearest multiple of 48 pixels and
spends a token per 48-pixel patch, so 768 is 256 tokens and 640 about 190.
Either way a third of the picture's share of the prompt goes, and on the Intel
card, where a prompt is read at a few tens of tokens a second, that is
seconds off every pictured turn. 512 would take half off again but starts to
lose the small things on a full-length figure -- a print, a buckle, a piece
of jewellery -- that outfit sampling is about.

The preprocessor's own :data:`prompt_master.imaging.preprocess.MAX_SIDE`, named
here because this module is where the promise is kept: :func:`store` sizes
what it writes, :func:`adopt` sizes what it moves in from an old chat, and
:func:`data_url` sizes what it reads back -- so a picture kept before the cap
existed, or written by hand into the folder, is still shown to the model at
no more than this. Aspect ratio is kept; nothing is ever enlarged.
"""

NAME_LENGTH = 32
"""How much of the SHA-256 names the file. Long enough that a collision is not
a thing to reason about, short enough that the folder is readable."""

MISSING = "*[the picture for this message is no longer on disk]*"
"""What a transcript says where a picture used to be.

Said rather than skipped. A message that was sent with a picture is not the
same message without one, and a transcript that quietly drops it is a
transcript that misrepresents the conversation -- particularly this one, where
the reply underneath is about a picture the reader can no longer see.
"""


def root() -> Path:
    """The folder every conversation's pictures live under. Creates nothing."""
    return mc_llm_paths.data_root() / DIRNAME


def folder(character: str) -> Path:
    """Where ``character``'s pictures live.

    Through the chat store's own name-safety rule rather than a second one:
    these folders sit beside the ones the chats are filed in, and two different
    answers to "what is this character's folder called" is how a rename comes
    to lose half of itself.
    """
    from prompt_master.chat.characters import safe_stem

    return root() / safe_stem(character or "unnamed")


def store(picture, character: str) -> str:
    """Write a picked picture into ``character``'s folder. Returns the record.

    The record is relative to :func:`root`, so an installation that is moved to
    another drive keeps its conversations whole -- the same reason the state
    file records a model relatively.

    Idempotent by construction: the name is the hash of the bytes, so storing
    the same picture again finds the file already there and writes nothing.
    """
    from prompt_master.imaging.preprocess import fit_bytes, jpeg_bytes

    raw = (fit_bytes(bytes(picture)) if isinstance(picture, (bytes, bytearray))
           else jpeg_bytes(picture))
    record = _write(bytes(raw), character)
    # The picture as it was attached, kept beside the record: what you are shown,
    # and what the model's copy is made from (2026-12-15: "LLM does work with
    # resized, but user always sees the original").
    keep_original(record, picture)
    return record


def store_upload(picture, character: str, held=(), scope: str = "") -> str:
    """:func:`store` for a picture uploaded into a conversation: its record.

    A picture's notes are kept by its record, and a record was its bytes' alone, so a
    picture uploaded into one conversation had the notes written of it in another. One
    whose record is on disk already and not ``held`` by this conversation -- the records it
    and its branches show -- is kept under a record of its own, ``scope`` (the family's
    first thread) in its name, with no note yet (2026-12-29: "if I upload an image to a
    different thread, it should have no notes from the previous activities"). Uploaded into
    the same conversation again it is the same picture, notes and all."""
    from prompt_master.imaging.preprocess import fit_bytes, jpeg_bytes

    raw = bytes(fit_bytes(bytes(picture)) if isinstance(picture, (bytes, bytearray))
                else jpeg_bytes(picture))
    known = _place(raw, character)
    own = "" if _record(known) in set(held) or not known.is_file() else str(scope or "")
    record = _write(raw, character, own)
    keep_original(record, picture)
    return record


ORIGINALS_DIRNAME = ".originals"
"""Where each picture is kept as it was attached, beside the copies the folders hold:
a PNG named by its record (:func:`original_path`), upright and without what its file
carried besides the picture (``mc_llm_attachment_staging`` rebuilds every upload).

The record -- ``<character>/<hash>.jpg``, at most 640 pixels on the longer side -- is
what a conversation names and what was kept before 2026-12-15; this is what the page
shows of it (:func:`shown_file`) and what the model's copy is made from at the detail
Setup chooses (:func:`data_url`, ``mc_llm_vision.for_model``). A record kept before
has none, and is shown and sent as it is."""


def original_path(recorded: str) -> Path:
    """Where the original of ``recorded`` is kept, whether or not it is."""
    name = hashlib.sha256(str(recorded or "").encode("utf-8")).hexdigest()[:NAME_LENGTH]
    return root() / ORIGINALS_DIRNAME / f"{name}.png"


def keep_original(recorded: str, picture) -> bool:
    """Keep ``picture`` -- an image or a file's bytes -- as the original of ``recorded``.
    Whether one is kept now. Never raises: a picture kept only as its record is still
    the picture, and the message is never refused for it."""
    if not recorded or picture is None:
        return False
    destination = original_path(recorded)
    if destination.is_file():
        return True
    try:
        import io

        from PIL import Image, ImageOps

        image = picture
        if isinstance(picture, (bytes, bytearray)):
            image = Image.open(io.BytesIO(bytes(picture)))
            image.load()
            image = ImageOps.exif_transpose(image)
        if getattr(image, "mode", "RGB") not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "A" in str(getattr(image, "mode", "")) else "RGB")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".part")
        image.save(partial, "PNG")
        partial.replace(destination)
        import mc_screen_copy

        mc_screen_copy.ahead(destination)
        return True
    except Exception:
        logger.warning("Model Chain: a picture could not be kept as it was attached; it is "
                       "shown and sent at 640 pixels")
        return False


def original(recorded: str) -> Path | None:
    """The original kept of ``recorded``, or ``None``: this folder's, else the one a
    Conversation+ thread kept before 2026-12-15 (``mc_plus.ORIGINALS_DIRNAME``)."""
    if not recorded:
        return None
    candidates = [original_path(recorded)]
    try:
        import mc_plus

        candidates.append(mc_plus._original_path(recorded))
    except Exception:
        pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def shown_file(recorded: str) -> Path | None:
    """The file ``recorded`` is shown and sent from: its original, else its record.
    ``None`` once the record is gone, whatever original is left: the record is the
    picture a conversation names, and a picture taken off its thread is gone."""
    found = locate(recorded)
    if found is None:
        return None
    return original(recorded) or found


def _bases() -> list:
    """The folders a served picture may be in: this one, and Conversation+'s originals."""
    bases = [root()]
    try:
        import mc_plus

        bases.append(mc_plus.originals_root())
    except Exception:
        pass
    return bases


def _place(raw: bytes, character: str, scope: str = "") -> Path:
    """Where ``raw`` is kept: named by its bytes, and by ``scope`` for a conversation's own
    copy (:func:`store_upload`)."""
    named = hashlib.sha256(raw)
    if scope:
        named.update(f"\n{scope}".encode("utf-8"))
    return folder(character) / f"{named.hexdigest()[:NAME_LENGTH]}{SUFFIX}"


def _write(raw: bytes, character: str, scope: str = "") -> str:
    destination = _place(raw, character, scope)
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Written beside and renamed, so a crash mid-write cannot leave a
        # truncated file under a name that says what its contents hash to.
        partial = destination.with_name(destination.name + ".part")
        partial.write_bytes(raw)
        partial.replace(destination)
        logger.debug("Model Chain: kept a conversation attachment at %s", destination)
    return _record(destination)


def _record(path: Path) -> str:
    """``<character>/<hash>.jpg``, or the absolute path if it escaped the folder."""
    try:
        return path.resolve().relative_to(root().resolve()).as_posix()
    except (OSError, ValueError):
        return str(path)


def locate(recorded: str) -> Path | None:
    """The file a record names, or ``None`` when it is not there any more.

    Contained rather than merely joined. A record comes out of a JSON file, and
    a JSON file is a thing somebody can edit: ``../../`` in it must resolve to
    nothing rather than to somewhere else on the disk.
    """
    if not recorded:
        return None
    try:
        base = root().resolve()
        candidate = Path(recorded)
        found = (candidate if candidate.is_absolute() else base / candidate).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_absolute() and base not in found.parents:
        return None
    return found if found.is_file() else None


ATTACHMENT_ROUTE = "/model-chain/conversation/v2/attachment"
"""Where the assistant asks for one stored picture. See :func:`serving_url`."""

_tickets: dict = {}
_ticket_of: dict = {}
_tickets_lock = threading.Lock()

MAX_TICKETS = 200000
"""How many picture tickets are remembered. Oldest dropped first.

A ticket is a file's for as long as this process runs, and a browser that is handed
one can hold it for as long as the page is open. Four thousand had been the limit:
a Gallery of every thread's pictures and their first frames passes that, and the
oldest tickets were dropped while pages still showed them -- a picture that would
not load in another browser or a new thread (2026-12-14). Two hundred thousand is a
few tens of megabytes at most, and more pictures than a machine keeps.
"""


def serving_url(recorded: str, whole: bool = True) -> str:
    """A URL for one stored picture that is not a path. Empty if there is none.

    The flyout renders a transcript of its own, so it needs to be able to ask
    for a message's picture -- and specification 6.6 is explicit that no
    filesystem path leaves the server. The tab's existing ``file=`` markup is
    the host's own route and stays exactly as it is; this is the second reader,
    and it gets an opaque ticket instead.

    A ticket is a random name for a record this process has already resolved
    and contained, so a browser cannot ask for a different file by editing it:
    there is nothing in it to edit. It is minted only for a record that
    :func:`locate` accepted, which is the same containment check the ``file=``
    path relies on.

    ``whole``: the picture as it was attached (:func:`shown_file`), what the page
    shows; else the record itself, at most 640 pixels -- a gallery's tile.
    """
    found = shown_file(recorded) if whole else locate(recorded)
    if found is None:
        return ""
    with _tickets_lock:
        ticket = _ticket_of.get(str(found))
        if ticket and _tickets.get(ticket) == str(found):
            return f"{ATTACHMENT_ROUTE}/{ticket}"
        ticket = secrets.token_urlsafe(18)
        _tickets[ticket] = str(found)
        _ticket_of[str(found)] = ticket
        while len(_tickets) > MAX_TICKETS:
            oldest = next(iter(_tickets))
            _ticket_of.pop(_tickets.pop(oldest, None), None)
    return f"{ATTACHMENT_ROUTE}/{ticket}"


def serving_path(ticket: str) -> Path | None:
    """The file one ticket names, re-checked. ``None`` when it is not there."""
    with _tickets_lock:
        held = _tickets.get(str(ticket or ""))
    if not held:
        return None
    candidate = Path(held)
    # Re-contained rather than trusted, even though this process minted it: the
    # file may have been replaced by a link since, and the check costs a stat.
    try:
        bases = [base.resolve() for base in _bases()]
        found = candidate.resolve()
    except (OSError, ValueError):
        return None
    if not any(base in found.parents for base in bases):
        return None
    return found if found.is_file() else None


def forget_tickets() -> None:
    """Drop every picture ticket. For the tests, and for a UI reload."""
    with _tickets_lock:
        _tickets.clear()
        _ticket_of.clear()


def data_url(recorded: str) -> str:
    """A stored picture as the embedded URL a local inference request carries.

    Read back at the moment the request is built rather than held in the
    conversation, which is the whole point of the folder: the words live in the
    chat file and the pictures live beside it, and only what is actually being
    sent is ever encoded.
    """
    found = shown_file(recorded)
    if found is None:
        return ""
    try:
        import mc_llm_vision
        from prompt_master.imaging.preprocess import as_data_url

        detail = mc_llm_vision.picture_detail()
        stamp = found.stat()
        key = (str(found), stamp.st_mtime_ns, stamp.st_size, detail)
        with _fitted_guard:
            cached = _fitted.get(key)
        if cached is not None:
            return cached
        # Sized on the way out, whatever is on disk: the cap is a promise about
        # what the model is shown, not about what was written when -- made from the
        # picture as it was attached, at Setup's detail (mc_llm_vision.for_model).
        url = as_data_url(mc_llm_vision.for_model(found.read_bytes(), detail))
        with _fitted_guard:
            if len(_fitted) >= FITTED_KEPT:
                _fitted.pop(next(iter(_fitted)))
            _fitted[key] = url
        return url
    except OSError:
        logger.warning("Model Chain: could not read an attachment", exc_info=True)
        return ""


FITTED_KEPT = 16
"""How many read-back pictures are remembered, encoded and sized.

Only the newest picture of a conversation is read for each request -- the newest
message's, which can be up to eight (``MAX_PICTURES``) -- and the same ones on
every turn until the next picture arrives; without this, a picture kept before
the cap would be decoded and re-encoded on every turn. Keyed on the file's path,
modification time and size, so a replaced file is read again.
"""
_fitted: dict = {}
_fitted_guard = threading.Lock()


def markup(recorded: str, alt: str = "", css_class: str = "mc-llm-attached") -> str:
    """One stored picture, as the transcript should show it.

    An ``<img>`` through the host's own ``file=`` route and never a ``data:``
    URL, and the reason is the streaming: the whole transcript is re-sent to
    the browser on every token of a reply, so a picture embedded in it is
    re-sent on every token too. A path is a hundred bytes and a photograph is a
    hundred and fifty thousand.

    The URL is relative so that it resolves against wherever the application is
    served from, which is not always the root of the host.
    """
    found = shown_file(recorded)
    if found is None:
        return MISSING
    allow(found)
    source = quote(found.as_posix(), safe="/:")
    label = _escape(alt or "attached image")
    return f'<img src="file={source}" alt="{label}" class="{_escape(css_class)}">'


_allowed: set = set()
"""Which files the host has already been asked to serve.

Not an optimisation for its own sake. :func:`markup` runs once per message
every time the transcript is rendered, and the transcript is rendered on every
token of a reply -- so without this, a thread with three pictures in it asks
the host to allow three files twenty times a second, and the host's own answer
to that question rebuilds a set each time.
"""


AVATARS_DIRNAME = "avatars"
"""Where the drawn stand-in faces are kept, beside the pictures.

Only the *generated* ones. A character's own picture lives beside the character
file, where oobabooga puts it and where importing a card already writes it, and
yours lives beside the persona it belongs to. These are the discs drawn for
whoever has not chosen one, and they are here because they are files this
extension made rather than files anybody gave it.
"""

AVATAR_SIZE = 128
"""How large a drawn face is. Twice the size it is ever shown at, so it stays
crisp on a display that doubles everything."""

AVATAR_DRAWING = "v2"
"""Which drawing a face's file holds, in its name. A face is drawn once and kept,
so a better drawing needs a name of its own or the old files are shown for
ever: ``v2`` is the letter drawn at its size rather than a small bitmap scaled
up (2026-12-06)."""


def avatar_root() -> Path:
    return mc_llm_paths.data_root() / AVATARS_DIRNAME


def file_data(path) -> dict | None:
    """One local file in the shape Gradio hands its own components.

    ``avatar_images`` is resolved through ``Blocks.serve_static_file``, which
    passes a dict straight through and, for a bare path, *copies the file into
    Gradio's cache* first. The dict form is used for both reasons: there is one
    code path for the initial build and for a later change of face, and nothing
    is copied -- the file is served where it already is, which is the folder the
    user can go and edit.

    The URL starts with a slash, as Gradio's own do. Gradio puts the page's root
    in front of every file URL in what it sends the browser
    (``processing_utils.add_root_url``: the root, then the URL, nothing between)
    and the root has no slash at its end, so ``file=...`` became
    ``https://host:7860file=...`` -- a picture that never loads, and in its place
    the browser drew the image's alternative text, Gradio's "bot avatar", cut
    to the circle: the "bc" the user saw beside every reply (2026-12-06).
    """
    if path is None:
        return None
    found = Path(path)
    if not found.is_file():
        return None
    allow(found)
    return {"path": str(found), "url": f"/file={quote(found.as_posix(), safe='/:')}",
            "orig_name": found.name, "mime_type": None, "size": None,
            "is_stream": False, "meta": {"_type": "gradio.FileData"}}


OPPOSITE = 180
"""The hue the other side of a conversation is drawn at.

Two faces are on screen at once and they are always the same two -- yours and
the character's -- so their colours are made to differ by construction rather
than by luck. Name-derived hues are well spread over three hundred and sixty
degrees and still land next to each other often enough to matter when there are
only two of them: "Ada" and "Chatbot" come out three degrees apart, which on a
dark theme is the same red twice.
"""


def default_avatar(label: str, shift: int = 0) -> Path | None:
    """A drawn stand-in for whoever has not chosen a picture. Never raises.

    A letter on a coloured disc, and the colour comes from the name, so two
    characters are told apart at a glance rather than sharing one grey circle.
    Deterministic, so the same name is the same face in every thread and the
    file is written once.

    ``shift`` turns the hue: :data:`OPPOSITE` for the other side of the
    conversation, so the two faces on screen cannot come out the same colour
    whatever the two names happen to hash to.

    Drawn rather than shipped. A checked-in PNG is a binary in a repository of
    text, and one that would have to be two -- a light and a dark -- to sit
    honestly on either theme. A disc with a letter on it needs neither.
    """
    initial = _initial(label)
    tint = _tint(label, shift)
    destination = avatar_root() / f"{initial.lower()}-{tint:06x}-{AVATAR_DRAWING}.png"
    if destination.is_file():
        return destination
    try:
        _draw(destination, initial, tint)
    except Exception:
        logger.debug("Model Chain: could not draw a stand-in avatar for %r", label,
                     exc_info=True)
        return None
    return destination


def _initial(label: str) -> str:
    for character in str(label or "").strip():
        if character.isalnum():
            return character.upper()
    return "?"


def _tint(label: str, shift: int = 0) -> int:
    """A colour for this name: fixed hue, fixed saturation, chosen lightness.

    Out of the hash rather than a palette lookup, so a name this extension has
    never seen still gets a colour of its own -- and out of *hue* alone, so
    every one of them is the same weight against a dark theme. A palette that
    varied lightness would give one character a face that glowed and another one
    that vanished.
    """
    import colorsys

    hue = (int(hashlib.sha256(str(label or "").encode("utf-8")).hexdigest()[:8], 16)
           + int(shift)) % 360
    red, green, blue = colorsys.hls_to_rgb(hue / 360.0, 0.42, 0.55)
    return (int(red * 255) << 16) | (int(green * 255) << 8) | int(blue * 255)


def _draw(destination: Path, initial: str, tint: int) -> None:
    from PIL import Image, ImageDraw

    size = AVATAR_SIZE
    face = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas = ImageDraw.Draw(face)
    canvas.ellipse((0, 0, size - 1, size - 1),
                   fill=((tint >> 16) & 0xFF, (tint >> 8) & 0xFF, tint & 0xFF, 255))
    glyph = _glyph(initial, int(size * 0.46))
    if glyph is not None:
        face.paste(glyph, ((size - glyph.width) // 2, (size - glyph.height) // 2), glyph)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    face.save(partial, "PNG")
    partial.replace(destination)


def _glyph(initial: str, wanted: int):
    """One letter, ``wanted`` pixels at its largest, cut to its own ink.

    Drawn at its size from Pillow's own font where Pillow can size it (10.1 and
    later carry a scalable default), which is a letter as crisp as the disc;
    else from the one-size bitmap Pillow always has, drawn small and scaled,
    which works on every Pillow and costs a soft edge. Either way it is cut to
    the box its ink fills and scaled to fit ``wanted``, so :func:`_draw` centres
    the letter itself and not the font's line, and no part of it can fall
    outside the disc.
    """
    from PIL import Image, ImageDraw, ImageFont

    font, tile = None, 64
    try:
        font, tile = ImageFont.load_default(size=wanted * 2), wanted * 4
    except TypeError:
        pass
    except Exception:
        logger.debug("Model Chain: the scalable font could not be read", exc_info=True)
    if font is None:
        try:
            font = ImageFont.load_default()
        except Exception:
            return None
    canvas = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((tile // 2, tile // 2), initial, font=font, anchor="mm",
                                fill=(255, 255, 255, 235))
    box = canvas.getbbox()
    if box is None:
        return None
    cropped = canvas.crop(box)
    scale = wanted / max(cropped.width, cropped.height)
    return cropped.resize((max(1, int(cropped.width * scale)),
                           max(1, int(cropped.height * scale))),
                          Image.Resampling.LANCZOS)


def allow(path: Path) -> None:
    """Ask the host to serve this file. Best-effort, and never raises.

    Gradio will not serve a path it was not told about. The WebUI's own gallery
    has the same problem and solves it with ``modules.ui_tempdir``, so that is
    what is called rather than a second mechanism: it is the host's answer to
    this question, it is what the host's own images go through, and it keeps
    this extension out of Gradio's internals.

    Most installations need none of it -- the WebUI launches with its data
    directory already on Gradio's allow-list, and the LLM data root is inside
    it -- so a failure here is usually a picture that was going to be served
    anyway. It is never a reason to fail rendering a transcript.
    """
    named = str(path)
    if named in _allowed:
        return
    try:
        from modules import shared, ui_tempdir

        ui_tempdir.register_tmp_file(shared.demo, named)
        _allowed.add(named)
    except Exception:
        logger.debug("Model Chain: could not register %s with the host's file route", path,
                     exc_info=True)


def adopt(conversation, character: str = "") -> bool:
    """Move a conversation's inline pictures onto disk. Returns whether any moved.

    The migration for every chat written before there was a folder to put them
    in. It runs when such a chat is opened, once, and what it produces is a
    conversation that is smaller, that shows its pictures, and whose
    attachments are files somebody can look at.

    Total: a picture that cannot be decoded or cannot be written is left
    exactly where it is, still inside the message, still sent to the model.
    Losing an attachment to a tidying-up would be a far worse outcome than a
    chat that keeps carrying one.
    """
    import base64

    from prompt_master.imaging.preprocess import fit_bytes

    moved = False
    who = character or getattr(conversation, "character", "") or ""
    for message in getattr(conversation, "messages", None) or ():
        inline = getattr(message, "image", "")
        if not inline or getattr(message, "image_path", ""):
            continue
        _, _, encoded = str(inline).partition(",")
        try:
            message.image_path = _write(fit_bytes(base64.b64decode(encoded, validate=True)),
                                        who)
        except Exception:
            logger.warning("Model Chain: could not move an attachment out of a conversation "
                           "and onto disk; it stays inside the chat file", exc_info=True)
            continue
        message.image = ""
        moved = True
    return moved


def _escape(text: str) -> str:
    import html

    return html.escape(str(text or ""), quote=True)


__all__ = ["AVATARS_DIRNAME", "DIRNAME", "MISSING", "OPPOSITE", "adopt", "allow", "avatar_root",
           "data_url", "default_avatar", "file_data", "folder", "locate", "markup",
           "root", "store", "store_upload"]
