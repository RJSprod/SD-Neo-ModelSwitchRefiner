"""``@object.info.attach``: a picture or video attached in a Conversation+ thread, with
the settings it was made with.

Asked for on 2026-12-11: "If i attach an image that has png info, or content for
wan2gp, it should be treated like an object. @object.info.attach should be a way
reference my attachments which have info. This should not cause any of the information
to be attached twice! the @object.info.attach becomes the only copy. So i should be able
to say "show me the prompt from @object.info.attach.someimage.png"", and of which
attachments: "This is only for attachments from the conversation. SO anything i
attached in that message thread shows up."

* **What is kept.** A picture you attach is rebuilt before anything keeps it
  (:mod:`mc_llm_attachment_staging`: "nothing of the original container -- its
  metadata ... travels any further"), so the settings it carries are read from its bytes
  as it arrives (:func:`settings_of_picture`) -- Forge's infotext, or the settings WanGP
  writes -- and a video's as it is cut (:func:`settings_of_video`). The settings alone are
  kept, by their digest (:func:`keep`): Forge's infotext as text, WanGP's in a picture of
  one pixel that WanGP's own reader reads (``get_settings_from_file``). Never the picture
  or the video as it was attached: the model is shown the copy every attachment is, and
  the settings as words.
* **Which.** The pictures and videos of this thread's messages of yours, and of the
  message you are writing (:func:`candidates`): its own first, then the newest.
* **Once.** ``@object.info.attach.NAME`` hands the model the settings the attachment was
  made with, as ``@object.info`` hands a file's, and a macro of them for the thread
  (``mc_plus_objects.info_macro``). The picture is not sent again: one attached to this
  message goes with it once, where the name stands; one attached earlier is named by its
  number.

A file that holds no settings is refused at Send, as is one whose settings name a
checkpoint or a LoRA that is not here. Nothing here logs a name of a file of yours, a
path or a setting's value.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("model_chain")

STORE_DIRNAME = "plus-attached"
FORGE = "forge"
WANGP = "wangp"
SETTINGS = (FORGE, WANGP)
IMAGE = "image"
VIDEO = "video"
FILE = re.compile(r"[0-9a-f]{32}\.(?:txt|png)")
MAX_TEXT = 512 * 1024
"""The most of a file's settings kept, as text: WanGP reserves 50 KiB for them."""

WORD = "info.attach"
AT = re.compile(r"(?<![\w@./-])@object\.info\.attach(?![\w-])", re.IGNORECASE)
_BOUNDARY = re.compile(r"(?:$|[\s,;:!?)\]}'\"`*]|\.(?![\w-]))")
_TOKEN = re.compile(r"[^\s<>\"'`*()\[\]{},;!?]+")
_QUOTED = re.compile(r'"([^"\n]{1,200})"(\.[A-Za-z0-9]{1,16}(?![\w]))?')
_STEPS = re.compile(r"(?:^|\n|,\s*)Steps:\s*\d")

OK = "ok"
UNFINISHED = "unfinished"
UNKNOWN = "unknown"


# ------------------------------------------------------------- reading settings --


def _wangp(text) -> str:
    """``text`` when it is the settings WanGP writes -- a JSON object whose ``type`` says
    WanGP -- else ``""``."""
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", "ignore")
    payload = str(text or "").replace("﻿", "").rstrip("\0").strip()
    if not payload.startswith("{"):
        return ""
    try:
        found = json.loads(payload)
    except ValueError:
        return ""
    if isinstance(found, dict) and isinstance(found.get("type"), str) and "WanGP" in found["type"]:
        return payload
    return ""


def _forge(text) -> str:
    """``text`` when it reads as a Forge infotext -- a parameter line with its steps --
    else ``""``."""
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", "ignore")
    text = str(text or "").replace("\0", "").strip()
    return text if text and _STEPS.search(text) else ""


def _user_comment(raw) -> str:
    """An EXIF UserComment's words: ``ASCII`` or ``UNICODE`` after its eight-byte mark --
    UTF-16 in the order its bytes show (Forge writes it big-endian, WanGP little) -- or
    the bytes as UTF-8."""
    if isinstance(raw, str):
        return raw
    try:
        raw = bytes(raw)
    except Exception:
        return ""
    if raw.startswith(b"ASCII\0\0\0"):
        return raw[8:].decode("ascii", "ignore")
    if raw.startswith(b"UNICODE\0"):
        body = raw[8:]
        sample = body[:64]
        big = sum(1 for at in range(0, len(sample), 2) if sample[at] == 0)
        little = sum(1 for at in range(1, len(sample), 2) if sample[at] == 0)
        return body.decode("utf-16-be" if big > little else "utf-16-le", "ignore")
    return raw.decode("utf-8", "ignore")


def settings_of_picture(raw: bytes):
    """``(settings, text)`` of a picture's own bytes -- ``("forge", infotext)`` or
    ``("wangp", JSON)`` -- or None for a picture that carries neither. Read where Forge's
    PNG Info and WanGP's own reader look: a PNG's ``parameters`` and ``comment``, a
    JPEG's or WebP's EXIF UserComment, a JPEG's comment. Never raises."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as picture:
            info = dict(picture.info or {})
            comment = None
            try:
                exif = picture.getexif()
                comment = exif.get_ifd(0x8769).get(0x9286) if exif else None
            except Exception:
                comment = None
    except Exception:
        return None
    found = []
    if info.get("parameters") is not None:
        found.append(info.get("parameters"))
    if comment:
        found.append(_user_comment(comment))
    if info.get("comment") is not None:
        found.append(info.get("comment"))
    for text in found:
        wangp = _wangp(text)
        if wangp:
            return WANGP, wangp[:MAX_TEXT]
        forge = _forge(text)
        if forge:
            return FORGE, forge[:MAX_TEXT]
    return None


def settings_of_video(path):
    """``("wangp", JSON)`` of the settings WanGP writes into a video it made -- its
    container's comment -- or None. Never raises."""
    try:
        import mc_llm_video

        # Read past metadata that is not text: WanGP's embedded source pictures
        # sit beside the settings in an MP4's tags (mc_llm_video.open_to_read).
        with mc_llm_video.open_to_read(path) as container:
            tags = dict(container.metadata or {})
    except Exception as error:
        try:
            import mc_llm_video

            logger.info("Model Chain: Conversation+ — a video's settings could not be read: %s",
                        mc_llm_video.why(error))
        except Exception:
            pass
        return None
    for name in ("comment", "COMMENT", "description", "DESCRIPTION"):
        wangp = _wangp(tags.get(name))
        if wangp:
            return WANGP, wangp[:MAX_TEXT]
    return None


# ------------------------------------------------------ embedded pictures --

EMBEDDED_TAGS = ("image_start", "image_end", "image_refs")
"""What WanGP embeds, by its own names (Wan2GP's ``wgp.py``, ``image_names_list``): the
first frame, the last frame and the references a video was made from."""
EMBEDDED_WORDS = {"image_start": "first frame", "image_end": "last frame",
                  "image_refs": "reference"}
MAX_EMBEDDED = 8
MAX_MOOV = 128 * 1024 * 1024
"""The most of an MP4's ``moov`` box read for its tags: the embedded pictures are in it."""
_CONTAINERS = (b"moov", b"udta", b"meta", b"ilst")


def _boxes(data: bytes, start: int, end: int):
    """``(type, body start, body end)`` of each box in ``data[start:end]``."""
    at = start
    while at + 8 <= end:
        size = int.from_bytes(data[at:at + 4], "big")
        kind = data[at + 4:at + 8]
        head = 8
        if size == 1:
            if at + 16 > end:
                return
            size, head = int.from_bytes(data[at + 8:at + 16], "big"), 16
        elif size == 0:
            size = end - at
        if size < head or at + size > end:
            return
        yield kind, at + head, at + size
        at += size


def _moov(path) -> bytes:
    """An MP4's ``moov`` box, whole, or ``b""``: read by seeking past every other box."""
    with open(path, "rb") as handle:
        handle.seek(0, 2)
        total = handle.tell()
        at = 0
        while at + 8 <= total:
            handle.seek(at)
            head = handle.read(16)
            if len(head) < 8:
                return b""
            size = int.from_bytes(head[:4], "big")
            kind = head[4:8]
            if size == 1 and len(head) >= 16:
                size = int.from_bytes(head[8:16], "big")
            elif size == 0:
                size = total - at
            if size < 8:
                return b""
            if kind == b"moov":
                if size > MAX_MOOV:
                    return b""
                handle.seek(at)
                return handle.read(size)
            at += size
    return b""


def _freeform(moov: bytes) -> dict:
    """``{name: [payload, ...]}`` of an MP4's freeform tags (``----``), as mutagen writes
    them: each a ``mean``, a ``name`` and one ``data`` box a value."""
    found = {}

    def walk(start, end, depth):
        for kind, body, stop in _boxes(moov, start, end):
            if kind == b"meta":
                # A full box: four bytes of version and flags before its children.
                walk(body + 4, stop, depth + 1)
            elif kind in _CONTAINERS and depth < 6:
                walk(body, stop, depth + 1)
            elif kind == b"----":
                name, values = "", []
                for part, inner, close in _boxes(moov, body, stop):
                    if part == b"name":
                        name = moov[inner + 4:close].decode("utf-8", "ignore")
                    elif part == b"data":
                        values.append(moov[inner + 8:close])
                if name:
                    found.setdefault(name, []).extend(values)

    for kind, body, stop in _boxes(moov, 0, len(moov)):
        if kind == b"moov":
            walk(body, stop, 1)
    return found


def _picture_kind(raw: bytes) -> bool:
    return raw.startswith(b"\x89PNG") or raw.startswith(b"\xff\xd8")


def embedded_pictures(path) -> list:
    """``[(tag, bytes)]``: the pictures WanGP embedded in a video it made with *Embed
    Source Images* on, in its order -- an MP4's ``EMBEDDED_IMAGES`` tag, named by its
    ``IMAGE_METADATA``, or an MKV's attachments, ``tag__name.ext`` -- at most
    :data:`MAX_EMBEDDED`. ``tag`` is one of :data:`EMBEDDED_TAGS`, else ``""``. Never
    raises: a video with none, or that cannot be read, has none."""
    found = []
    try:
        moov = _moov(path)
        if moov:
            tags = _freeform(moov)
            pictures = [raw for raw in tags.get("EMBEDDED_IMAGES") or [] if _picture_kind(raw)]
            names = {}
            for raw in tags.get("IMAGE_METADATA") or []:
                try:
                    said = json.loads(bytes(raw).decode("utf-8"))
                except ValueError:
                    continue
                for tag, entries in (said.items() if isinstance(said, dict) else ()):
                    for entry in entries if isinstance(entries, list) else ():
                        index = entry.get("index") if isinstance(entry, dict) else None
                        if isinstance(index, int) and not isinstance(index, bool):
                            names[index] = str(tag)
            for index, raw in enumerate(pictures):
                tag = names.get(index, "")
                found.append((tag if tag in EMBEDDED_TAGS else "", bytes(raw)))
        else:
            import mc_llm_video

            with mc_llm_video.open_to_read(path) as container:
                for stream in container.streams:
                    if getattr(stream, "type", "") != "attachment":
                        continue
                    raw = bytes(getattr(stream, "data", b"") or b"")
                    if not _picture_kind(raw):
                        continue
                    name = str(getattr(stream, "name", "") or "")
                    tag = name.split("__", 1)[0] if "__" in name else ""
                    found.append((tag if tag in EMBEDDED_TAGS else "", raw))
    except Exception as error:
        try:
            import mc_llm_video

            logger.info("Model Chain: Conversation+ — the pictures a video embeds could not be "
                        "read: %s", mc_llm_video.why(error))
        except Exception:
            pass
        return []
    return found[:MAX_EMBEDDED]


def _embedded_root(file) -> Path | None:
    found = str(file or "")
    if not FILE.fullmatch(found):
        return None
    return store_root() / (found.split(".", 1)[0] + ".embedded")


def keep_embedded(settings: str, text: str, pictures) -> int:
    """Keep the pictures a video embeds beside the settings it carried (:func:`keep`), so
    a clip of it -- which keeps neither -- still has them: ``@video.N.info``. How many were
    kept. Never raises."""
    pictures = [(str(tag or ""), bytes(raw)) for tag, raw in pictures or () if raw]
    if not pictures:
        return 0
    try:
        root = _embedded_root(keep(settings, text))
        if root is None:
            return 0
        if (root / "index.json").is_file():
            return len(embedded_kept(root.name.split(".", 1)[0] + (".txt" if settings == FORGE
                                                                     else ".png")))
        root.mkdir(parents=True, exist_ok=True)
        index = []
        for at, (tag, raw) in enumerate(pictures[:MAX_EMBEDDED]):
            name = f"{at}.png" if raw.startswith(b"\x89PNG") else f"{at}.jpg"
            (root / name).write_bytes(raw)
            index.append({"tag": tag, "file": name})
        partial = root / "index.json.part"
        partial.write_text(json.dumps(index), encoding="utf-8")
        partial.replace(root / "index.json")
        return len(index)
    except Exception:
        logger.warning("Model Chain: the pictures a video embeds could not be kept", exc_info=True)
        return 0


def embedded_kept(file) -> list:
    """``[(tag, Path)]`` of the pictures kept beside the settings file ``file``
    (:func:`keep_embedded`); none for none. Never raises."""
    root = _embedded_root(file)
    if root is None:
        return []
    try:
        index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    found = []
    for entry in index if isinstance(index, list) else ():
        name = str((entry or {}).get("file") or "") if isinstance(entry, dict) else ""
        if not re.fullmatch(r"\d{1,2}\.(?:png|jpg)", name):
            continue
        path = root / name
        if path.is_file():
            tag = str(entry.get("tag") or "")
            found.append((tag if tag in EMBEDDED_TAGS else "", path))
    return found


# ------------------------------------------------------------------- kept --


def store_root() -> Path:
    import mc_plus

    return mc_plus.path().parent / STORE_DIRNAME


def keep(settings: str, text: str) -> str:
    """Keep ``text`` -- ``settings``' own -- by its digest, once; the kept file's name.
    Forge's infotext as text; WanGP's in a picture of one pixel, in the comment WanGP
    writes, so its own reader reads it as it reads a picture it made."""
    if settings not in SETTINGS or not text:
        raise ValueError("no settings")
    digest = hashlib.sha256(f"{settings}\n{text}".encode("utf-8")).hexdigest()[:32]
    name = f"{digest}.txt" if settings == FORGE else f"{digest}.png"
    target = store_root() / name
    if target.is_file():
        return name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if settings == FORGE:
        partial.write_text(text, encoding="utf-8")
    else:
        from PIL import Image, PngImagePlugin

        meta = PngImagePlugin.PngInfo()
        meta.add_itxt("comment", text)
        Image.new("RGB", (1, 1), (0, 0, 0)).save(partial, "PNG", pnginfo=meta)
    partial.replace(target)
    return name


def path_of(file) -> Path | None:
    """The kept file ``file`` names, or None: only a name of the store's own shape."""
    name = str(file or "")
    if not FILE.fullmatch(name):
        return None
    found = store_root() / name
    return found if found.is_file() else None


def text_of(file) -> str | None:
    """A kept Forge infotext's words, or None."""
    found = path_of(file)
    if found is None or found.suffix != ".txt":
        return None
    try:
        return found.read_text(encoding="utf-8")
    except OSError:
        return None


def seed_of_kept(settings, file) -> int | None:
    """The seed the settings kept as ``file`` say their picture or video was made with --
    Forge's infotext's ``Seed``, WanGP's own ``seed`` -- or None: none said, a new one
    (-1), or a file that cannot be read (2026-12-12: seed="@image.N" of a picture of
    yours that carried its settings). Never raises."""
    found = path_of(file)
    if found is None:
        return None
    try:
        if settings == FORGE and found.suffix == ".txt":
            import mc_plus_jobs

            return mc_plus_jobs.seed_in(found.read_text(encoding="utf-8"))
        if settings == WANGP and found.suffix == ".png":
            from PIL import Image

            with Image.open(found) as picture:
                said = picture.info.get("comment")
            data = json.loads(said) if isinstance(said, str) else None
            seed = data.get("seed") if isinstance(data, dict) else None
            if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
                return seed
    except Exception:
        logger.debug("Model Chain: a kept attachment's seed could not be read", exc_info=True)
    return None


def prompt_of_kept(settings, file) -> str | None:
    """The prompt the settings kept as ``file`` say their picture or video was made from --
    Forge's infotext's prompt, WanGP's own ``prompt`` -- or None: none said, or a file that
    cannot be read (2026-12-17: "how many tokens is the prompt for this image"). Never
    raises."""
    found = path_of(file)
    if found is None:
        return None
    try:
        if settings == FORGE and found.suffix == ".txt":
            import mc_plus_jobs

            return mc_plus_jobs.prompt_in(found.read_text(encoding="utf-8")) or None
        if settings == WANGP and found.suffix == ".png":
            from PIL import Image

            with Image.open(found) as picture:
                said = picture.info.get("comment")
            data = json.loads(said) if isinstance(said, str) else None
            prompt = data.get("prompt") if isinstance(data, dict) else None
            if isinstance(prompt, str) and prompt.strip():
                return prompt.strip()
    except Exception:
        logger.debug("Model Chain: a kept attachment's prompt could not be read", exc_info=True)
    return None


def size_of_kept(settings, file) -> tuple | None:
    """``(width, height)`` the settings kept as ``file`` say their picture or video was
    made at -- Forge's infotext's ``Size``, WanGP's own ``resolution`` -- or None: none
    said, or a file that cannot be read. Never raises."""
    found = path_of(file)
    if found is None:
        return None
    try:
        if settings == FORGE and found.suffix == ".txt":
            import mc_plus_jobs

            return mc_plus_jobs.size_in(found.read_text(encoding="utf-8"))
        if settings == WANGP and found.suffix == ".png":
            import mc_plus_size
            from PIL import Image

            with Image.open(found) as picture:
                said = picture.info.get("comment")
            data = json.loads(said) if isinstance(said, str) else None
            return mc_plus_size.parse(data.get("resolution")) if isinstance(data, dict) else None
    except Exception:
        logger.debug("Model Chain: a kept attachment's size could not be read", exc_info=True)
    return None


# ------------------------------------------------------------- which --


@dataclass
class Candidate:
    """A picture or video of the thread's, as ``@object.info.attach`` reaches it."""

    name: str
    kind: str = IMAGE
    settings: str = ""
    text: str = ""
    """Forge's infotext or WanGP's JSON, for one on the message being written."""
    file: str = ""
    """The kept file of its settings, for one attached earlier."""
    record: str = ""
    """Where the thread keeps it, for one attached earlier."""
    token: str = ""
    """Its upload's token, for one on the message being written."""
    here: bool = False


def candidates(uploads=(), history=()) -> list:
    """Every picture and video ``@object.info.attach`` can name: the message's own
    uploads first, then the earlier messages' of yours, newest first."""
    found = []
    for upload in uploads or ():
        name = str(getattr(upload, "name", "") or "").strip()
        if not name:
            continue
        found.append(Candidate(name=name, kind=VIDEO if getattr(upload, "video", None) is not None
                               else IMAGE, settings=str(getattr(upload, "info", "") or ""),
                               text=str(getattr(upload, "info_text", "") or ""),
                               token=str(getattr(upload, "token", "") or ""), here=True))
    for message in reversed(list(history or ())):
        if getattr(message, "role", "") != "user":
            continue
        infos = {entry.get("record"): entry for entry in getattr(message, "infos", None) or ()
                 if isinstance(entry, dict)}
        pictures = []
        if getattr(message, "image_path", ""):
            pictures.append((message.image_path, getattr(message, "image_name", "") or ""))
        for more in getattr(message, "more_images", None) or ():
            if isinstance(more, dict) and more.get("path"):
                pictures.append((more["path"], more.get("name") or ""))
        for record, name in pictures:
            name = str(name or "").strip()
            if not name:
                continue
            entry = infos.get(record) or {}
            found.append(Candidate(name=name, kind=entry.get("kind") or _kind_of(record),
                                   settings=str(entry.get("settings") or ""),
                                   file=str(entry.get("file") or ""), record=str(record)))
    return found


def _kind_of(record: str) -> str:
    try:
        import mc_plus

        return VIDEO if mc_plus._is_video_record(record) else IMAGE
    except Exception:
        return IMAGE


# ------------------------------------------------------------- reading names --


@dataclass
class Ref:
    """One ``@object.info.attach`` in a message: where it stands, as written, and the
    attachment it names, by name. ``new``: written with ``.new`` after the name, which
    saves a new macro of it (:mod:`mc_plus_new`), and ``new_name`` the name after that."""

    start: int
    end: int
    written: str
    name: str = ""
    status: str = OK
    new: bool = False
    new_name: str = ""


def names_in(text) -> bool:
    return "@object.info.attach" in str(text or "").lower()


def _match(rest: str, names) -> str:
    """The longest of ``names`` ``rest`` begins with, ignoring case, that ends where a
    name can end -- or goes on with ``.new`` (:func:`mc_plus_new.tail_at`)."""
    import mc_plus_new

    folded = rest.lower()
    best = ""
    for name in names or ():
        if len(name) <= len(best) or not folded.startswith(name.lower()):
            continue
        if _BOUNDARY.match(rest, len(name)) or mc_plus_new.tail_at(rest, len(name)):
            best = name
    return best


def references(text, names=()) -> list:
    """Every ``@object.info.attach`` in ``text``, in order (:class:`Ref`): the longest of
    ``names`` its words begin with, ignoring case; a name in quotes; ``unknown`` for a
    name that is none of them, ``unfinished`` for none at all."""
    import mc_plus_new

    text = str(text or "")
    names = [str(name) for name in names or () if str(name or "").strip()]
    found = []

    def made(start, end, name, status=OK):
        # A name with ``.new`` after it saves a new macro of it (mc_plus_new).
        tail = mc_plus_new.tail_at(text, end) if name else None
        if tail is None:
            return Ref(start, end, text[start:end], name=name, status=status)
        end, new_name = tail
        return Ref(start, end, text[start:end], name=name, status=status, new=True,
                   new_name=new_name)

    for match in AT.finditer(text):
        start, after = match.start(), match.end()
        if after >= len(text) or text[after] != ".":
            found.append(Ref(start, after, match.group(0), status=UNFINISHED))
            continue
        rest = text[after + 1:]
        quoted = _QUOTED.match(rest)
        if quoted:
            name = quoted.group(1).strip() + (quoted.group(2) or "")
            end = after + 1 + quoted.end()
            held = next((each for each in names if each.lower() == name.lower()), "")
            found.append(made(start, end, held or name, OK if held else UNKNOWN))
            continue
        name = _match(rest, names)
        if name:
            found.append(made(start, after + 1 + len(name), name))
            continue
        token = _TOKEN.match(rest)
        word = token.group(0).rstrip(".:") if token else ""
        split = mc_plus_new.split_tail(word) if word else None
        if split is not None and split[0]:
            # A name none of the thread's has, saved as a new macro: refused with it.
            end = after + 1 + len(word)
            found.append(Ref(start, end, text[start:end], name=split[0], status=UNKNOWN,
                             new=True, new_name=split[1]))
            continue
        end = after + 1 + len(word)
        found.append(Ref(start, end, text[start:end], name=word,
                         status=UNKNOWN if word else UNFINISHED))
    return found


def macro_word(name: str) -> str:
    """What follows ``object.info.`` in the name of the macro an attachment makes."""
    return "attach." + str(name or "")


# ------------------------------------------------------------- the page's list --


def listing(key, history) -> list:
    """The thread's pictures and videos of yours, newest first, for the page's
    ``@object.info.attach.`` list: ``{name, kind, info, url}`` each -- ``info`` the
    settings it carries (``forge``, ``wangp``, ``""`` for none) and ``url`` a small copy.
    The message being written adds its own on the page."""
    import mc_llm_attachments

    rows, seen = [], set()
    for candidate in candidates((), history):
        if candidate.name.lower() in seen:
            continue
        seen.add(candidate.name.lower())
        served = mc_llm_attachments.serving_url(candidate.record) if candidate.record else ""
        if served and candidate.kind == VIDEO:
            served += "?first=1"
        rows.append({"name": candidate.name, "kind": candidate.kind,
                     "info": candidate.settings if candidate.settings in SETTINGS and
                     path_of(candidate.file) is not None else "",
                     "url": served})
    return rows[:500]
