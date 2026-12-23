"""``@object``: a file of the user's objects folder, named in a Conversation+ message.

Asked for on 2026-12-11: "let's create a new @object And this should basically be to
a folder directory on my computer ... I'm not just attaching something, I'm actually
referencing something. So its placement within my prompt matters." Settled with the
user over that day's messages:

* **A full file name, always** ("We need the real name and extension for objects"):
  ``@object.manual.txt``, ``@object.cary.png``, ``@object.cars/cary.png`` for one in a
  folder of the objects folder. A name with spaces or dots is matched against the files
  that are there, ignoring case, the longest that fits (:func:`references`).
* **Text, pictures and videos** ("No, just text, picture, and videos"), each kind a
  switch on Settings -> Model Chain: Objects (:data:`SECTION`); a video is read as its
  first twenty seconds, as a video a macro made is when it is named.
* **Read for the reply to the message that names it, and only that one** ("objects
  should always require the extra time when i put them in my prompt. Following messages
  should not waste round with my previous prompts objects"): the message is sent with
  the object's words, picture or video, and every later prompt carries one line saying
  it was shown (:func:`as_sent`). The model cannot list, search or read one again ("No,
  the model should not search!"): the user names it again.
* **A size limit** ("if it is bigger than a comfortable amount ... just give me a slide
  in settings ... it should fail gracefully with messaging"): a message's objects
  together may take at most a share of the model's context window
  (:data:`OPT_SHARE`, 25% until changed); more is refused at Send, with each object's
  size and the limit, and the message stays in the box.
* ``@object.info.FILE``: the picture or video, and the settings it was made with as a
  macro for this thread alone (:func:`info_macro`), run with a new seed each time --
  "My goal is not to recreate the exact image or video, but to get something like it".
  A picture's settings are its Forge infotext, the prompt as typed included
  (:mod:`mc_raw_prompt`); a video's are WanGP's, read by Mini Paint NEO
  (``minipaint_neo.wangp.macros.snapshot_of_file``). One that names a checkpoint, a
  VAE/TE module or a LoRA that is not here is refused at Send and fails a run: "If a
  macro from an object tries to recall a LoRa or a model checkpoint that doesn't exist,
  I should get an error."
* ``@object.wildcard.FILE.txt`` is a line of the Wildcards folder's file
  ("Object.wildcard should read from wildcard folder"), drawn as ``@wildcard.NAME`` is
  (:func:`mc_plus.wildcard_refs`).
* A bare ``@object``, or ``@object.info`` with no file after it, is no reference ("it
  should do nothing and mean nothing. Maybe indicate to the LLM that the user forgot to
  finish referencing an object"): sent as written, with a line saying so.

Conversation+ alone, as ``@wildcard`` is: in any other thread a message is sent as it
was typed. Nothing is read from the folder but a file a message names, and a name is
only ever one the folder listing holds -- a message's words never make a path.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("model_chain")

# ------------------------------------------------------------------ settings --

SECTION = ("model_chain_objects", "Model Chain: Objects")
OPT_FOLDER = "model_chain_objects_folder"
OPT_TEXT = "model_chain_objects_text"
OPT_PICTURES = "model_chain_objects_pictures"
OPT_VIDEOS = "model_chain_objects_videos"
OPT_SHARE = "model_chain_objects_share"
DEFAULT_SHARE = 25
SHARE_MIN, SHARE_MAX, SHARE_STEP = 5, 90, 5

EXTENSION_DIR = Path(__file__).resolve().parent
FOLDER_NAME = "objects"
DEFAULT_FOLDER = EXTENSION_DIR / FOLDER_NAME
"""The objects folder when the setting names none: one in this extension's own folder,
as the Wildcards folder is (its README is the repository's one file there)."""

TEXT = "text"
IMAGE = "image"
VIDEO = "video"
KINDS = (TEXT, IMAGE, VIDEO)
KIND_WORDS = {TEXT: "a text file", IMAGE: "a picture", VIDEO: "a video"}

TEXT_SUFFIXES = (
    ".txt", ".md", ".markdown", ".rst", ".json", ".jsonl", ".csv", ".tsv", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".conf", ".xml", ".html", ".htm", ".css", ".js", ".mjs", ".ts",
    ".tsx", ".jsx", ".py", ".java", ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".go", ".rs",
    ".rb", ".php", ".sh", ".bat", ".ps1", ".sql", ".lua", ".kt", ".swift", ".r", ".log",
    ".srt", ".vtt", ".glsl", ".hlsl", ".obj", ".mtl", ".gltf",
)
"""Plain text the model reads as words: notes, data, code and the like. Never a PDF or
any other file that is not text ("just text, picture, and videos")."""

PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
VIDEO_SUFFIXES = (".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v", ".gif")

MAX_PER_MESSAGE = 8
MAX_TEXT_BYTES = 8 * 1024 * 1024
MAX_LISTED = 5000
MAX_DEPTH = 8
LISTING_TTL = 2.0

STORE_DIRNAME = "plus-objects"
"""Where a text object's words are kept as they were sent, by their digest: every later
prompt of the thread is built from the message as it went, whatever the file says now."""
MACROS_FILE = "plus-object-macros.json"

INFO = "info"
WILDCARD = "wildcard"
MACRO_PREFIX = "object.info."
MEDIA = "media"
"""An item's ``attach`` for ``@image.N.info`` and ``@video.N.info``: a picture or video of
the conversation, by its number, whose settings alone go (:mod:`mc_llm_media`)."""
ATTACHED = ("here", "earlier")
OK, UNKNOWN, UNFINISHED = "ok", "unknown", "unfinished"


class ObjectRefused(ValueError):
    """A message refused at Send for an object it names, with the page's sentence."""


def settings(shared) -> dict:
    """The options of the Settings section, in the order they are drawn."""
    import gradio as gr

    OptionInfo = shared.OptionInfo
    return {
        OPT_FOLDER: OptionInfo(
            "", "Objects folder", gr.Textbox,
        ).info(
            "the folder @object reads from; empty is the objects folder in the Model Chain "
            "extension's own folder. A message names a file in it by its full name, such as "
            "@object.manual.txt or @object.cars/cary.png"
        ),
        OPT_TEXT: OptionInfo(True, "Text files").info(
            "plain text the model reads as words: .txt, .md, .json, .csv, code and the like"),
        OPT_PICTURES: OptionInfo(True, "Pictures").info(
            "shown to a model that sees pictures: .png, .jpg, .webp"),
        OPT_VIDEOS: OptionInfo(True, "Videos").info(
            "their first 20 seconds, shown to a model that sees pictures"),
        OPT_SHARE: OptionInfo(
            DEFAULT_SHARE, "Most of the context window one message's objects may take (%)",
            gr.Slider, {"minimum": SHARE_MIN, "maximum": SHARE_MAX, "step": SHARE_STEP},
        ).info(
            "a message whose objects come to more is refused at Send, with each object's "
            "size, and stays in its box"
        ),
    }


def _opts():
    try:
        from modules import shared

        return shared.opts
    except Exception:
        return None


def _opt(name: str, fallback):
    opts = _opts()
    if opts is None:
        return fallback
    try:
        value = getattr(opts, name, fallback)
    except Exception:
        return fallback
    return fallback if value is None else value


def switched_on(kind: str) -> bool:
    """Whether objects of ``kind`` may be read: on unless the Settings page says not."""
    name = {TEXT: OPT_TEXT, IMAGE: OPT_PICTURES, VIDEO: OPT_VIDEOS}[kind]
    return bool(_opt(name, True))


def share() -> int:
    """The share of the context window a message's objects may take, in percent."""
    try:
        value = int(round(float(_opt(OPT_SHARE, DEFAULT_SHARE))))
    except (TypeError, ValueError):
        value = DEFAULT_SHARE
    return min(max(value, SHARE_MIN), SHARE_MAX)


def folder() -> Path:
    """The objects folder the Settings page names, else :data:`DEFAULT_FOLDER`."""
    named = str(_opt(OPT_FOLDER, "") or "").strip().strip('"')
    if not named:
        return DEFAULT_FOLDER
    path = Path(os.path.expandvars(os.path.expanduser(named)))
    return path if path.is_absolute() else EXTENSION_DIR / path


def kind_of(name: str) -> str:
    """``text``, ``image`` or ``video`` by a file's extension, ``""`` for any other."""
    suffix = os.path.splitext(str(name))[1].lower()
    if suffix in TEXT_SUFFIXES:
        return TEXT
    if suffix in PICTURE_SUFFIXES:
        return IMAGE
    if suffix in VIDEO_SUFFIXES:
        return VIDEO
    return ""


# ------------------------------------------------------------------ listing --

_listing_lock = threading.Lock()
_listing: dict = {"root": None, "at": 0.0, "names": []}


def listing(root: Path | None = None, fresh: bool = False) -> list:
    """Every file under the objects folder, by its path in it with ``/`` between
    folders, in order: hidden files and folders left out, at most :data:`MAX_LISTED`,
    :data:`MAX_DEPTH` folders deep. The default folder is made when it is not there;
    a folder the Settings page names that is not there lists nothing."""
    root = Path(root) if root is not None else folder()
    now = time.monotonic()
    with _listing_lock:
        if (not fresh and _listing["root"] == str(root)
                and now - _listing["at"] < LISTING_TTL):
            return list(_listing["names"])
    if root == DEFAULT_FOLDER and not root.exists():
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    names = []

    def walk(directory: Path, prefix: str, depth: int) -> None:
        if depth > MAX_DEPTH or len(names) >= MAX_LISTED:
            return
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith(".") or len(names) >= MAX_LISTED:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    walk(Path(entry.path), f"{prefix}{entry.name}/", depth + 1)
                elif entry.is_file():
                    if not (prefix == "" and entry.name.lower() == "readme.md"
                            and root == DEFAULT_FOLDER):
                        names.append(prefix + entry.name)
            except OSError:
                continue

    if root.is_dir():
        walk(root, "", 0)
    with _listing_lock:
        _listing.update(root=str(root), at=now, names=list(names))
    return names


def path_of(name: str, root: Path | None = None) -> Path | None:
    """The file ``name`` -- a name :func:`listing` holds, exactly -- is, inside the
    objects folder; None for any other."""
    root = Path(root) if root is not None else folder()
    if name not in listing(root):
        return None
    path = (root / name).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None
    return path if path.is_file() else None


# --------------------------------------------------------------- references --

AT = re.compile(r"(?<![\w@./-])@object(?![\w-])", re.IGNORECASE)
# Where a name can end: a space, a stop or a mark after it -- Markdown's ` and * too, so
# a name written as code or in bold is the file's -- or a full stop that ends a sentence.
_BOUNDARY = re.compile(r"(?:$|[\s,;:!?)\]}'\"`*]|\.(?![\w-]))")
_TOKEN = re.compile(r"[^\s<>\"'`*()\[\]{},;!?]+")


@dataclass
class Ref:
    """One ``@object`` in a message: where it stands, as written, and what it names.
    ``new``: an ``@object.info`` written with ``.new`` after the file's name, which saves a
    new macro of its settings (:mod:`mc_plus_new`), and ``new_name`` the name after that."""

    start: int
    end: int
    written: str
    name: str = ""
    info: bool = False
    status: str = OK
    new: bool = False
    new_name: str = ""


def _match(rest: str, names: list, new: bool = False) -> str:
    """The longest of ``names`` ``rest`` begins with, ignoring case, that ends where a
    name can end -- or, with ``new``, goes on with ``.new`` (:func:`mc_plus_new.tail_at`);
    ``""`` for none."""
    import mc_plus_new

    folded = rest.lower()
    best = ""
    for name in names:
        if len(name) <= len(best) or not folded.startswith(name.lower()):
            continue
        if _BOUNDARY.match(rest, len(name)) or (new and mc_plus_new.tail_at(rest, len(name))):
            best = name
    return best


def references(text, names=None) -> list:
    """Every ``@object`` in ``text``, in order (:class:`Ref`): a file of ``names`` (the
    folder's listing, read when needed), ``unknown`` for a name the folder does not
    hold, ``unfinished`` for one with no file named. ``@object.wildcard.`` is a wildcard
    and is left to :func:`mc_plus.wildcard_refs`."""
    import mc_plus_new

    text = str(text or "")
    found = []
    for match in AT.finditer(text):
        start, after = match.start(), match.end()
        if after >= len(text) or text[after] != ".":
            found.append(Ref(start, after, match.group(0), status=UNFINISHED))
            continue
        rest = text[after + 1:]
        if rest.lower().startswith(WILDCARD + "."):
            continue
        if re.match(r"info\.attach(?![\w-])", rest, re.IGNORECASE):
            # A picture or video attached in the thread (mc_plus_attached).
            continue
        if names is None:
            names = listing()
        info = False
        body = rest
        if rest.lower().startswith(INFO + "."):
            named = _match(rest[len(INFO) + 1:], names, new=True)
            if named:
                info, body = True, rest[len(INFO) + 1:]
        name = _match(body, names, new=info)
        if name:
            end = after + 1 + (len(INFO) + 1 if info else 0) + len(name)
            # "@object.info.FILE.new": a new macro of the file's settings (mc_plus_new). Only
            # an @object.info's name is matched going on with ".new".
            tail = mc_plus_new.tail_at(text, end)
            if tail is not None:
                found.append(Ref(start, tail[0], text[start:tail[0]], name=name, info=True,
                                 new=True, new_name=tail[1]))
                continue
            found.append(Ref(start, end, text[start:end], name=name, info=info))
            continue
        token = _TOKEN.match(rest)
        word = token.group(0).rstrip(".:") if token else ""
        if word.lower().startswith(INFO + "."):
            split = mc_plus_new.split_tail(word[len(INFO) + 1:])
            if split is not None and split[0]:
                # A file the folder does not hold, saved as a new macro: refused with it.
                end = after + 1 + len(word)
                found.append(Ref(start, end, text[start:end], name=split[0], info=True,
                                 status=UNKNOWN, new=True, new_name=split[1]))
                continue
        if not word or word.lower() == INFO:
            # "@object." and "@object.info" with nothing after them.
            end = after + 1 + len(word)
            found.append(Ref(start, end, text[start:end], status=UNFINISHED))
            continue
        end = after + 1 + len(word)
        found.append(Ref(start, end, text[start:end], name=word, status=UNKNOWN))
    return found


def names_in(text) -> bool:
    """Whether ``text`` has an ``@object``, an ``@image.N.info`` or a ``@video.N.info`` in
    it at all (cheap)."""
    if "@object" in str(text or "").lower():
        return True
    import mc_llm_media

    return mc_llm_media.names_info(text)


# ------------------------------------------------------------- what is read --


@dataclass
class Item:
    """One object a message is sent with."""

    kind: str
    name: str
    written: str
    info: bool = False
    path: Path | None = None
    text: str = ""
    digest: str = ""
    tokens: int = 0
    picture: bytes | None = None
    clip: object = None
    meta: dict | None = None
    macro: dict | None = None
    about: str = ""
    record: str = ""
    """The record the message keeps its picture or video under, once kept."""
    attach: str = ""
    """For ``@object.info.attach`` (:mod:`mc_plus_attached`): ``here`` -- attached to this
    message, which carries it once -- or ``earlier``, attached to an earlier one. Its
    picture is never sent again: only its settings."""
    infotext: str = ""
    """An attachment's Forge infotext, kept as it arrived."""
    token: str = ""
    """The upload an attachment of this message arrived as."""
    embedded: list = field(default_factory=list)
    """For ``@video.N.info``: ``[(tag, bytes)]``, the pictures WanGP embedded in the video
    (:func:`mc_plus_attached.embedded_pictures`), numbered as the thread's as it is sent."""


@dataclass
class Planned:
    """What a message's objects are, read at Send (:func:`plan`)."""

    items: list = field(default_factory=list)
    unfinished: int = 0

    @property
    def media(self) -> list:
        return [item for item in self.items if item.kind in (IMAGE, VIDEO)]

    def entries(self) -> list:
        """The message's :attr:`Message.objects`, once its pictures are kept."""
        return [{"kind": item.kind, "name": item.name, "written": item.written,
                 "info": item.info, "digest": item.digest, "tokens": item.tokens,
                 "record": item.record,
                 "macro": (item.macro or {}).get("name", "") if item.macro else "",
                 "about": item.about, "attach": item.attach} for item in self.items]


def _quoted(name: str) -> str:
    return f'"{name}"'


def _read_text(path: Path, name: str) -> str:
    """A text object's words: UTF-8, with its mark or without; UTF-16 with its mark,
    which is what Windows' Notepad saves as "Unicode"; else Windows' own code page. A
    file with a NUL in its first 8 KiB and no UTF-16 mark is not text."""
    try:
        size = path.stat().st_size
    except OSError:
        raise ObjectRefused(f"{_quoted(name)} could not be read.")
    if size > MAX_TEXT_BYTES:
        raise ObjectRefused(f"{_quoted(name)} is {size / 1024 / 1024:.1f} MB, more than the "
                            f"{MAX_TEXT_BYTES // 1024 // 1024} MB a text object may be.")
    try:
        raw = path.read_bytes()
    except OSError:
        raise ObjectRefused(f"{_quoted(name)} could not be read.")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError:
            raise ObjectRefused(f"{_quoted(name)} is not plain text, so it cannot be read as words.")
    if b"\x00" in raw[:8192]:
        raise ObjectRefused(f"{_quoted(name)} is not plain text, so it cannot be read as words.")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def _text_tokens(text: str, counter=None) -> int:
    if counter is not None:
        try:
            return int(counter.text(text)) + 24
        except Exception:
            pass
    import mc_llm_tokens

    return int(mc_llm_tokens.estimate(text)) + 24


def _picture_bytes(path: Path, name: str) -> bytes:
    try:
        raw = path.read_bytes()
    except OSError:
        raise ObjectRefused(f"{_quoted(name)} could not be read.")
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(raw)) as picture:
            picture.verify()
    except Exception:
        raise ObjectRefused(f"{_quoted(name)} is not a picture this machine can open.")
    return raw


def _image_tokens() -> int:
    try:
        from prompt_master.chat.prompt import IMAGE_TOKENS

        return int(IMAGE_TOKENS)
    except Exception:
        return 1100


def _video_estimate(path: Path, name: str) -> tuple:
    """``(tokens, probed)`` for a video's first twenty seconds."""
    import mc_llm_video

    try:
        probed = mc_llm_video.probe(path)
    except Exception as error:
        raise ObjectRefused(f"{_quoted(name)} is not a video this machine can read"
                            + (f" ({error})" if isinstance(error, mc_llm_video.VideoError) else "")
                            + ".")
    seconds = min(float(probed.get("seconds") or 0.0), float(mc_llm_video.DEFAULT_SECONDS))
    try:
        how = mc_llm_video.way()
    except Exception:
        how = mc_llm_video.VIDEO
    try:
        factor = _factor()
        found = mc_llm_video.estimate(probed["width"], probed["height"], max(seconds, 1.0), factor,
                                      how)
        return int(found["tokens"]), probed
    except Exception:
        return 0, probed


def _factor() -> int:
    import mc_llm_video

    try:
        import mc_llm_runtime

        return mc_llm_video.factor_of(mc_llm_runtime.config().mmproj)
    except Exception:
        return mc_llm_video.FACTOR


def _cut(path: Path, name: str):
    """The first twenty seconds of a video object, cut as a clip a message carries."""
    import mc_llm_video

    try:
        source = mc_llm_video.adopt_file(path, "object")
    except Exception as error:
        raise ObjectRefused(f"{_quoted(name)} could not be read ({error}).")
    try:
        return mc_llm_video.cut(source, 0.0, mc_llm_video.DEFAULT_SECONDS, _factor())
    except Exception as error:
        raise ObjectRefused(f"{_quoted(name)} could not be cut into a clip ({error}).")
    finally:
        try:
            mc_llm_video.discard_source(source.token)
        except Exception:
            pass


def _tokens_words(count: int) -> str:
    return f"{count:,}"


def plan(key, text, *, sees: bool = True, context: int = 0, counter=None,
         root: Path | None = None, attached=None) -> Planned | None:
    """What a message's objects are, read now: ``None`` for a message that names none.
    Raises :class:`ObjectRefused` with the page's sentence for one that cannot go --
    a name the folder does not hold, a kind switched off, ``info`` of a text file or of
    a picture or video that holds no settings, a checkpoint, module or LoRA the
    settings name that is not here, a picture or video for a model that sees none, or
    objects that together take more than their share of the context window.

    ``attached``: the pictures and videos ``@object.info.attach`` can name -- this
    message's uploads and the thread's earlier ones (:func:`mc_plus_attached.candidates`)."""
    if not names_in(text):
        return None
    import mc_plus_attached

    import mc_llm_media

    root = Path(root) if root is not None else folder()
    refs = references(text, listing(root, fresh=True)) if _folder_named(text) else []
    attached = list(attached or ())
    attach_refs = mc_plus_attached.references(text, [one.name for one in attached]) \
        if mc_plus_attached.names_in(text) else []
    media_refs = mc_llm_media.info_references(text)
    if not refs and not attach_refs and not media_refs:
        return None
    planned = Planned(unfinished=sum(1 for ref in refs if ref.status == UNFINISHED))
    _attach_items(planned, attach_refs, attached)
    _media_items(key, planned, media_refs, attached)
    taken = {}
    for ref in refs:
        if ref.status == UNFINISHED:
            continue
        if ref.status == UNKNOWN:
            if not root.is_dir():
                raise ObjectRefused("The objects folder is not there: choose it in Settings -> "
                                    "Model Chain: Objects.")
            raise ObjectRefused(f"There is no object named {_quoted(ref.name)} in the objects "
                                "folder. Type @object. to choose one.")
        kind = kind_of(ref.name)
        if not kind:
            raise ObjectRefused(f"{_quoted(ref.name)} is not a text file, a picture or a video, "
                                "which are what an object can be.")
        if not switched_on(kind):
            words = {TEXT: "Text files", IMAGE: "Pictures", VIDEO: "Videos"}[kind]
            raise ObjectRefused(f"{words} are switched off for objects, so {_quoted(ref.name)} "
                                "cannot be read. Settings -> Model Chain: Objects.")
        if ref.info and kind == TEXT:
            raise ObjectRefused(f"@object.info reads the settings a picture or a video was made "
                                f"with, and {_quoted(ref.name)} is a text file.")
        if kind in (IMAGE, VIDEO) and not sees:
            raise ObjectRefused(f"The model running sees no pictures, so {_quoted(ref.name)} "
                                "cannot be shown to it. Choose one with a vision projector in "
                                "Setup, or name a text object.")
        seen = taken.get(ref.name)
        if seen is not None:
            seen.info = seen.info or ref.info
            continue
        if len(planned.items) >= MAX_PER_MESSAGE:
            raise ObjectRefused(f"A message names at most {MAX_PER_MESSAGE} objects.")
        path = path_of(ref.name, root)
        if path is None:
            raise ObjectRefused(f"There is no object named {_quoted(ref.name)} in the objects "
                                "folder. Type @object. to choose one.")
        item = Item(kind=kind, name=ref.name, written=ref.written, info=ref.info, path=path)
        taken[ref.name] = item
        planned.items.append(item)
    for item in planned.items:
        if item.attach:
            continue
        if item.kind == TEXT:
            item.text = _read_text(item.path, item.name)
            item.digest = hashlib.sha256(item.text.encode("utf-8")).hexdigest()
            item.tokens = _text_tokens(item.text, counter)
        elif item.kind == IMAGE:
            item.picture = _picture_bytes(item.path, item.name)
            item.tokens = _image_tokens()
        else:
            item.tokens, _probed = _video_estimate(item.path, item.name)
    total = sum(item.tokens for item in planned.items)
    if context > 0 and planned.items:
        allowed = context * share() // 100
        if total > allowed:
            sizes = ", ".join(f"{_quoted(item.name)} about {_tokens_words(item.tokens)}"
                              for item in planned.items)
            raise ObjectRefused(
                f"These objects come to about {_tokens_words(total)} tokens, more than the "
                f"{share()}% of the context window ({_tokens_words(allowed)} of "
                f"{_tokens_words(context)} tokens) one message's objects may take: {sizes}. "
                "Raise the share in Settings -> Model Chain: Objects, or name fewer.")
    for item in planned.items:
        if item.info:
            item.macro, item.about = info_macro(key, item)
            if item.embedded:
                _number_embedded(key, item)
    for item in planned.items:
        if item.kind == VIDEO and not item.attach:
            item.clip = _cut(item.path, item.name)
            item.meta = item.clip.meta()
            item.tokens = int(getattr(item.clip, "tokens", 0) or item.tokens)
    logger.info("Model Chain: Conversation+ message sent with %d object(s): %s", len(planned.items),
                ", ".join(f"{item.kind}{' and its settings' if item.info else ''}"
                          f"{' (attached)' if item.attach else ''}"
                          for item in planned.items) or "none")
    return planned


def _folder_named(text) -> bool:
    """Whether ``text`` names an object of the folder, or leaves one unfinished: any
    ``@object`` but ``@object.info.attach`` and ``@object.wildcard``."""
    text = str(text or "")
    for match in AT.finditer(text):
        after = match.end()
        rest = text[after + 1:] if text[after:after + 1] == "." else ""
        if not re.match(r"(?:info\.attach(?![\w-])|wildcard\.)", rest, re.IGNORECASE):
            return True
    return False


def _media_items(key, planned: Planned, refs: list, attached: list) -> None:
    """The pictures and videos of the conversation ``refs`` (``@image.N.info``,
    ``@video.N.info``) name, as the message's items: the settings each was made with, the
    picture or video itself not sent. Raises :class:`ObjectRefused` for a number the
    thread has not given, one whose file is gone and one with no settings."""
    taken = set()
    for ref in refs:
        word = f"@{ref['kind']}.{int(ref['number'])}"
        if word in taken:
            continue
        if len(planned.items) >= MAX_PER_MESSAGE:
            raise ObjectRefused(f"A message names at most {MAX_PER_MESSAGE} objects.")
        taken.add(word)
        planned.items.append(media_item(key, ref["kind"], int(ref["number"]), attached,
                                        written=ref.get("word") or word + ".info"))


def media_item(key, kind: str, number: int, attached=(), written: str = "") -> Item:
    """The item ``@kind.number.info`` makes: where the settings of that picture or video of
    the thread are read from -- what a macro made, from its file (a Forge picture's
    infotext, the settings WanGP wrote into a video); one of yours, from what it carried
    when you attached it, kept with your message (:mod:`mc_plus_attached`). ``attached``:
    the thread's attachments (:func:`mc_plus_attached.candidates`). Raises
    :class:`ObjectRefused` in Send's words."""
    import mc_llm_media
    import mc_plus_attached
    import mc_plus_jobs

    word = f"@{kind}.{int(number)}"
    records = mc_llm_media.records_of(key, kind, number)
    if not records:
        mc_llm_media._number_thread(key)
        records = mc_llm_media.records_of(key, kind, number)
    if not records:
        raise ObjectRefused(f"There is no {word} in this conversation. Type @{kind} to "
                            "choose one.")
    video = kind == mc_llm_media.VIDEO
    item = Item(kind=VIDEO if video else IMAGE, name=word, written=written or word + ".info",
                info=True, attach=MEDIA)
    on_disk = False
    for record in records:
        match = mc_plus_jobs.OUTPUT_RECORD.match(str(record or ""))
        if match:
            if video:
                served = mc_plus_jobs.served(match.group(1), int(match.group(2)))
                if served is None:
                    continue
                on_disk = True
                path = Path(served[0])
                if mc_plus_attached.settings_of_video(path) is not None:
                    item.path = path
                    item.embedded = mc_plus_attached.embedded_pictures(path)
                    return item
                continue
            path = mc_plus_jobs.output_file(record)
            if path is None:
                continue
            on_disk = True
            try:
                found = mc_plus_attached.settings_of_picture(path.read_bytes())
            except OSError:
                found = None
            if found is not None:
                settings, text = found
                if settings == mc_plus_attached.FORGE:
                    item.infotext = text
                    return item
                item.path = mc_plus_attached.path_of(mc_plus_attached.keep(settings, text))
                if item.path is not None:
                    return item
            continue
        one = next((each for each in attached or () if each.record == record), None)
        on_disk = on_disk or one is not None or mc_llm_media._located(record)
        if one is None:
            continue
        if one.settings == mc_plus_attached.FORGE:
            text = mc_plus_attached.text_of(one.file) or ""
            if text:
                item.infotext = text
                return item
        elif one.settings == mc_plus_attached.WANGP:
            carrier = mc_plus_attached.path_of(one.file)
            if carrier is not None:
                item.path = carrier
                if video:
                    item.embedded = _read_embedded(one.file)
                return item
    if not on_disk:
        raise ObjectRefused(f"{word} is no longer on disk.")
    thing = "video" if video else "picture"
    raise ObjectRefused(f"{word} holds no settings it was made with, so {word}.info cannot "
                        f"read any: only a {thing} Forge or WanGP made says how it was made.")


def _read_embedded(file) -> list:
    import mc_plus_attached

    found = []
    for tag, path in mc_plus_attached.embedded_kept(file):
        try:
            found.append((tag, path.read_bytes()))
        except OSError:
            continue
    return found


def _number_embedded(key, item: Item) -> None:
    """The pictures a video embeds, kept as the thread's own and numbered: what its macro
    is told it can name (2026-12-14: "would like @video to be able to access that embedded
    image"). Never shown to the model by this; never fails the message."""
    import io

    import mc_llm_attachments
    import mc_plus
    import mc_plus_attached

    named = []
    for tag, raw in item.embedded:
        try:
            record = mc_llm_attachments.store(raw, key.character)
            try:
                from PIL import Image

                with Image.open(io.BytesIO(raw)) as picture:
                    picture.load()
                    mc_plus.keep_original(record, picture.copy())
            except Exception:
                pass
            number = mc_plus.number_pictures(key, [record]).get(record)
        except Exception:
            logger.warning("Model Chain: a picture a video embeds could not be kept",
                           exc_info=True)
            continue
        if number:
            named.append((mc_plus_attached.EMBEDDED_WORDS.get(tag, "picture"), f"@image.{number}"))
    if not named:
        return
    parts = []
    for words in ("first frame", "last frame", "reference", "picture"):
        mine = [number for said, number in named if said == words]
        if not mine:
            continue
        plural = {"first frame": "first frame", "last frame": "last frame",
                  "reference": "references" if len(mine) > 1 else "reference",
                  "picture": "pictures" if len(mine) > 1 else "picture"}[words]
        parts.append(f"its {plural} {', '.join(mine)}")
    item.about = (item.about.rstrip() + "\nThe pictures it was made from, kept with this "
                  "conversation's own: " + "; ".join(parts) + ". Name one in a call -- "
                  'first="@image.N" for a first frame, picture="@image.N" for a reference -- to '
                  'make it again from that picture; '
                  "you are not shown them unless the user names them.")
    logger.info("Model Chain: Conversation+ numbered %d picture(s) a video embeds", len(named))


def _attach_items(planned: Planned, refs: list, attached: list) -> None:
    """The attachments ``refs`` name, as the message's items: the settings each was made
    with, its picture not sent again. Raises :class:`ObjectRefused` for one with no name,
    one the thread has not, and one with no settings."""
    import mc_plus_attached

    taken = set()
    for ref in refs:
        if ref.status == mc_plus_attached.UNFINISHED:
            raise ObjectRefused("Name the attachment after @object.info.attach. -- type "
                                "@object.info.attach. to list this thread's.")
        found = next((one for one in attached if one.name.lower() == ref.name.lower()), None)
        if ref.status == mc_plus_attached.UNKNOWN or found is None:
            raise ObjectRefused(f"Nothing named {_quoted(ref.name[:120])} is attached in this "
                                "thread. Type @object.info.attach. to choose one.")
        if found.name.lower() in taken:
            continue
        settings = found.settings if found.settings in mc_plus_attached.SETTINGS else ""
        text = found.text if found.here else (mc_plus_attached.text_of(found.file) or "")
        carrier = None
        if settings == mc_plus_attached.WANGP:
            carrier = (mc_plus_attached.path_of(mc_plus_attached.keep(settings, found.text))
                       if found.here and found.text else mc_plus_attached.path_of(found.file))
        if not settings or (settings == mc_plus_attached.FORGE and not text) or (
                settings == mc_plus_attached.WANGP and carrier is None):
            raise ObjectRefused(f"{_quoted(found.name)} holds no settings it was made with, so "
                                "@object.info.attach cannot read any.")
        if len(planned.items) >= MAX_PER_MESSAGE:
            raise ObjectRefused(f"A message names at most {MAX_PER_MESSAGE} objects.")
        taken.add(found.name.lower())
        planned.items.append(Item(
            kind=VIDEO if found.kind == VIDEO else IMAGE, name=found.name, written=ref.written,
            info=True, path=carrier, attach="here" if found.here else "earlier",
            infotext=text if settings == mc_plus_attached.FORGE else "",
            record="" if found.here else found.record, token=found.token))


def release(planned: Planned | None) -> None:
    """Remove the clips a refused message's videos were cut into."""
    if planned is None:
        return
    for item in planned.items:
        if item.clip is not None:
            try:
                import mc_llm_video

                mc_llm_video.forget_clip(item.clip)
            except Exception:
                logger.debug("Model Chain: could not remove an object's clip", exc_info=True)


def found_of(planned: Planned) -> list:
    """The pictures and videos a message's objects bring, as the message's own
    (:class:`mc_llm_media.Found`): numbered as they are kept, a video looked at."""
    import mc_llm_media

    found = []
    for item in planned.media:
        if item.picture is None and item.clip is None:
            # An attachment's: the message's own picture, or an earlier one's.
            continue
        entry = mc_llm_media.Found(
            kind=mc_llm_media.VIDEO if item.kind == VIDEO else mc_llm_media.IMAGE,
            number=0, word=item.written, again=item.kind == VIDEO,
            picture=item.picture, clip=item.clip, meta=item.meta)
        entry.object_item = item
        found.append(entry)
    return found


# ----------------------------------------------------------- text, kept --


def store_root() -> Path:
    import mc_plus

    return mc_plus.path().parent / STORE_DIRNAME


def keep_text(item: Item) -> None:
    """Keep a text object's words as they were sent, under their digest."""
    if item.kind != TEXT or not item.digest:
        return
    target = store_root() / f"{item.digest}.txt"
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_text(item.text, encoding="utf-8")
    partial.replace(target)


def kept_text(digest: str) -> str | None:
    if not re.fullmatch(r"[0-9a-f]{64}", str(digest or "")):
        return None
    try:
        return (store_root() / f"{digest}.txt").read_text(encoding="utf-8")
    except OSError:
        return None


# ------------------------------------------------------- as every prompt sends --

UNFINISHED_WORDS = ("[@object with no file named: the user may have left this reference "
                    "unfinished]")


def _last_user(history) -> int | None:
    for index in range(len(history) - 1, -1, -1):
        if getattr(history[index], "role", "") == "user":
            return index
    return None


def _number(key, entry: dict) -> str:
    record = entry.get("record") or ""
    if not record:
        return ""
    try:
        import mc_plus

        if entry["kind"] == VIDEO:
            return "@video.%d" % mc_plus.number_videos(key, [record])[record]
        return "@image.%d" % mc_plus.number_pictures(key, [record])[record]
    except Exception:
        return ""


def _label(key, entry: dict, at: int, going: bool) -> str:
    name, kind = entry["name"], entry["kind"]
    number = _number(key, entry)
    macro = entry.get("macro") or ""
    attach = entry.get("attach") or ""
    if attach == MEDIA:
        thing = "picture" if kind == IMAGE else "video"
        if going:
            return (f"[object {at}: {name}.info, the settings the {thing} {name} of this "
                    f"conversation was made with, not the {thing} itself"
                    + (f"; they are the macro {macro}, below]" if macro else "]"))
        return (f"[object {name}.info: the settings of the {thing} {name}"
                + (f"; its macro {macro} can still be called" if macro else "")
                + "; to read them again the user names it again]")
    if attach:
        thing = "picture" if kind == IMAGE else "video"
        where = (f"the {thing} {number} attached to this message" if attach == "here" and number
                 else f"the {thing} attached to this message" if attach == "here"
                 else f"the {thing} {number} the user attached earlier" if number
                 else f"a {thing} the user attached earlier")
        if going:
            return (f"[object {at}: {name}, {where}"
                    + (f"; its settings are the macro {macro}, below]" if macro else "]"))
        return (f"[object {name}: {where.replace('this message', 'a message')}"
                + (f"; its macro {macro} can still be called" if macro else "")
                + "; to read its settings again the user names it again]")
    if going:
        words = {TEXT: "a text file: its words follow this message",
                 IMAGE: f"the picture {number} with this message" if number else "a picture with this message",
                 VIDEO: (f"the video {number} with this message: its first 20 seconds" if number
                         else "a video with this message: its first 20 seconds")}[kind]
        if macro:
            words += f"; its settings are the macro {macro}, below"
        return f"[object {at}: {name}, {words}]"
    words = {TEXT: "a text file the user showed you earlier, read once",
             IMAGE: f"a picture the user showed you earlier ({number})" if number
             else "a picture the user showed you earlier",
             VIDEO: f"a video the user showed you earlier ({number})" if number
             else "a video the user showed you earlier"}[kind]
    if macro:
        words += f"; its macro {macro} can still be called"
    return f"[object {name}: {words}; to read it again the user names it again]"


def _blocks(entries: list) -> str:
    """What follows a message's own words when it goes: each text object's words and
    each object's macro, in the order they stand."""
    parts = []
    for at, entry in enumerate(entries, start=1):
        if entry["kind"] == TEXT:
            words = kept_text(entry.get("digest") or "")
            if words is None:
                parts.append(f"[object {at}: {entry['name']}: its words are no longer kept]")
            else:
                parts.append(f"[object {at}: {entry['name']}, for your reply to this message only]\n"
                             f"{words.rstrip()}\n[end of object {at}]")
        if entry.get("macro"):
            parts.append(f"[object {at}: {entry['name']}, the macro {entry['macro']}]\n"
                         f"{(entry.get('about') or '').strip()}\n[end of the macro]")
    return "\n\n".join(parts)


def _without_pictures(copied, records: set) -> None:
    """``copied`` without the pictures of ``records`` (an earlier message's objects)."""
    items = []
    if getattr(copied, "image_path", ""):
        items.append((copied.image_path, getattr(copied, "image_name", ""),
                      getattr(copied, "made_from", None)))
    for more in list(getattr(copied, "more_images", None) or []):
        if isinstance(more, dict) and more.get("path"):
            items.append((more["path"], more.get("name", ""), more.get("made_from")))
    kept = [item for item in items if item[0] not in records]
    if len(kept) == len(items):
        return
    first = kept[0] if kept else ("", "", None)
    copied.image_path, copied.image_name, copied.made_from = first
    copied.image = ""
    copied.more_images = [{"path": path, "name": name, "made_from": made}
                          for path, name, made in kept[1:]]


def words_for(key, text: str, entries: list, going: bool) -> str:
    """A message's words as a prompt sends them: each object it names in its place,
    and, when it goes, what each one is after its words."""
    text = str(text or "")
    out, last = [], 0
    spans = []
    position = 0
    for at, entry in enumerate(entries, start=1):
        written = entry.get("written") or ""
        if not written:
            continue
        found = text.find(written, position)
        if found < 0:
            found = text.lower().find(written.lower(), position)
        if found < 0:
            continue
        spans.append((found, found + len(written), _label(key, entry, at, going)))
        position = found + len(written)
    for ref in references(text, names=[entry["name"] for entry in entries]):
        if ref.status == UNFINISHED and not any(start <= ref.start < end for start, end, _ in spans):
            spans.append((ref.start, ref.end, UNFINISHED_WORDS))
    for start, end, words in sorted(spans):
        if start < last:
            continue
        out.append(text[last:start])
        out.append(words)
        last = end
    out.append(text[last:])
    words = "".join(out)
    if going and entries:
        blocks = _blocks(entries)
        if blocks:
            words = words.rstrip() + "\n\n" + blocks
    return words


def as_sent(key, history, spent: bool = False) -> list:
    """``history`` as every prompt of a Conversation+ thread sends it: your last
    message's objects read -- a text object's words after its words, its pictures and
    video with it -- and every earlier message's said in a line each, its pictures left
    out. ``spent`` treats the last message as an earlier one: the prompt the next
    message will begin with, read ahead after a reply. Copies: the thread's own messages
    are never changed. Never raises."""
    history = list(history or ())
    try:
        import mc_plus

        if not history or not mc_plus.is_plus(key):
            return history
    except Exception:
        return history
    going = None if spent else _last_user(history)
    shown = []
    for index, message in enumerate(history):
        entries = list(getattr(message, "objects", None) or [])
        text = str(getattr(message, "text", "") or "")
        if (getattr(message, "role", "") != "user" or getattr(message, "objects_shown", False)
                or (not entries and not names_in(text))):
            shown.append(message)
            continue
        try:
            copied = copy.copy(message)
            copied.versions = list(message.versions)
            copied.text = words_for(key, text, entries, index == going)
            if index != going:
                records = {entry.get("record") for entry in entries
                           if entry["kind"] == IMAGE and entry.get("record")
                           and not entry.get("attach")}
                if records:
                    _without_pictures(copied, records)
            copied.objects_shown = True
            shown.append(copied)
        except Exception:
            logger.debug("Model Chain: a message's objects were not put in their place",
                         exc_info=True)
            shown.append(message)
    return shown


NOTE = (
    "[Objects]\n"
    "The user can hand you a file from their objects folder by writing @object. and its "
    "full file name in a message, such as @object.manual.txt or @object.cars/cary.png. "
    "Where it stands in the message says what it is for. A text object's words, a "
    "picture, or a video's first 20 seconds come with that one message, for your reply to "
    "it; every later message has only a line saying it was shown. You cannot list, search "
    "or open objects, or read one again: when you need one again, ask the user to name it "
    "again.\n"
    "@object.info.FILE also hands you the settings that picture or video was made with, as "
    "a macro named in that message, object.info.FILE, which you may call like any macro "
    "even though it is not listed: with a new prompt, with its own prompt (its wildcards "
    "are drawn again for you), or with a different picture the user gives you as "
    'picture="@image.N". You are told its prompt; it keeps every other setting itself, and '
    "you are told one only when the user asks about it. Called with no prompt, "
    '<macro name="object.info.FILE"/>, it makes another from its own prompt. It makes '
    "something like the original: each run draws a new seed unless a call fixes one, and "
    'seed="@image.N" fixes the seed that picture was made with.\n'
    "@object.info.attach.NAME is a picture or video the user attached in this conversation: "
    "its settings come as @object.info's do, as a macro named in that message, "
    "object.info.attach.NAME; the picture itself is the one attached, never sent twice.\n"
    "@image.N.info and @video.N.info hand you the settings that picture or video of this "
    "conversation was made with, as @object.info does, without the picture or video "
    "itself: a macro named in that message, object.info.image.N or object.info.video.N. "
    "The pictures a video was made from -- its first frame, its references -- when the "
    "video kept them, are numbered as pictures of this conversation, which a call can name.\n"
    "@object.wildcard.FILE.txt is a line drawn from the user's wildcard file, read as "
    "[wildcard NAME: ...] where it stands.\n"
    "A bare @object, or @object.info with no file after it, is a reference the user did "
    "not finish: say so and ask which file they meant."
)
"""What a Conversation+ thread's system prompt says about objects: the same in every
prompt, so llama-server's cache of one serves the next."""


# -------------------------------------------------------- the thread's macros --

_macros_lock = threading.RLock()


def macros_path() -> Path:
    import mc_plus

    return mc_plus.path().parent / MACROS_FILE


def _read_macros() -> dict:
    try:
        data = json.loads(macros_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"threads": {}}
    if not isinstance(data, dict) or not isinstance(data.get("threads"), dict):
        return {"threads": {}}
    return data


def _write_macros(data: dict) -> None:
    target = macros_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    partial.replace(target)


def _thread(key) -> str:
    import mc_plus

    return mc_plus.thread_key(key.character, key.thread_id)


def macro_name(name: str, attach: bool = False) -> str:
    """The macro ``@object.info.NAME`` makes: ``object.info.`` and the file's name in
    lower case, every character a macro's name does not take a ``-``; one an attachment
    makes (``@object.info.attach.NAME``) has ``attach.`` before the name."""
    slug = re.sub(r"[^a-z0-9._-]+", "-", str(name).lower()).strip("-.")
    slug = re.sub(r"-{2,}", "-", slug)[:80] or "file"
    return MACRO_PREFIX + ("attach." if attach else "") + slug


def _item_macro_name(item: Item) -> str:
    return macro_name(item.name, attach=item.attach in ATTACHED)


def keep_macro(key, record: dict) -> dict:
    """Keep a thread's macro of an object, under its name: one named again keeps its
    id, so a card's Again runs the settings read last."""
    with _macros_lock:
        data = _read_macros()
        mine = data["threads"].setdefault(_thread(key), {})
        old = mine.get(record["name"])
        if isinstance(old, dict) and old.get("id"):
            record = dict(record, id=old["id"])
        mine[record["name"]] = record
        _write_macros(data)
    return record


def temporaries(key) -> list:
    """A thread's macros of objects."""
    if key is None:
        return []
    with _macros_lock:
        mine = _read_macros()["threads"].get(_thread(key)) or {}
    return [record for record in mine.values() if isinstance(record, dict)]


def temporary(key, name) -> dict | None:
    """A thread's macro of an object by its name or id."""
    wanted = str(name or "").strip().lstrip("@").lower()
    for record in temporaries(key):
        if record.get("name") == wanted or record.get("id") == wanted:
            return record
    return None


def temporary_by_id(macro_id) -> dict | None:
    """Any thread's macro of an object by its id: a job's, whose thread is its own."""
    wanted = str(macro_id or "").strip()
    if not wanted.startswith("o"):
        return None
    with _macros_lock:
        threads = _read_macros()["threads"]
    for mine in threads.values():
        for record in (mine or {}).values():
            if isinstance(record, dict) and record.get("id") == wanted:
                return record
    return None


def forget(key) -> None:
    """A deleted thread's macros of objects go with it."""
    with _macros_lock:
        data = _read_macros()
        if data["threads"].pop(_thread(key), None) is not None:
            _write_macros(data)


def carry(source, target) -> None:
    """A branch keeps its thread's macros of objects."""
    with _macros_lock:
        data = _read_macros()
        mine = data["threads"].get(_thread(source))
        if not mine:
            return
        data["threads"][_thread(target)] = copy.deepcopy(mine)
        _write_macros(data)


def named_macros(text, objects=None) -> list:
    """The macros of objects a message names with ``@object.info.FILE`` and
    ``@object.info.attach.NAME``: what it asked for, so a call of one runs at once with the
    model's prompt (:func:`mc_plus.decide`). ``objects``: the message's own record of them
    (:attr:`Message.objects`), which names an attachment's macro whatever its name holds."""
    names = [str(entry.get("macro")) for entry in objects or ()
             if isinstance(entry, dict) and entry.get("macro")]
    if not names_in(text):
        return list(dict.fromkeys(names))
    import mc_llm_media

    for ref in mc_llm_media.info_references(text):
        name = macro_name(f"{ref['kind']}.{ref['number']}")
        if name not in names:
            names.append(name)
    if _folder_named(text):
        for ref in references(text):
            if ref.status == OK and ref.info:
                name = macro_name(ref.name)
                if name not in names:
                    names.append(name)
    import mc_plus_attached

    if not mc_plus_attached.names_in(text):
        return list(dict.fromkeys(names))
    for ref in mc_plus_attached.references(text):
        if ref.status != mc_plus_attached.UNFINISHED and ref.name:
            name = macro_name(ref.name, attach=True)
            if name not in names:
                names.append(name)
    return list(dict.fromkeys(names))


def planned_macros(key, text, history=(), uploads=(), root=None) -> list:
    """The macros of objects ``text`` names, as Send would have them, made of nothing and
    kept nowhere: ``{name, target, family}`` each -- the macro the thread keeps under that
    name, else what the object's settings say (a Forge picture's: its checkpoint's family;
    a WanGP picture's or video's: WanGP). What the ``@forge.lora.`` list asks of a message
    not sent yet (2026-12-12: "temp macro being planned"). One that cannot be read is left
    out: Send says why. ``uploads``: the message's own, as staged
    (:func:`mc_plus_attached.candidates`)."""
    if not names_in(text):
        return []
    import mc_plus_attached

    found, seen = [], set()

    def add(record):
        if record and record.get("name") and record["name"] not in seen:
            seen.add(record["name"])
            found.append(record)

    if _folder_named(text):
        root = Path(root) if root is not None else folder()
        for ref in references(text, listing(root)):
            if ref.status != OK or not ref.info:
                continue
            name = macro_name(ref.name)
            add(temporary(key, name) or _peeked(name, ref.name, kind_of(ref.name),
                                                path=path_of(ref.name, root)))
    import mc_llm_media

    for ref in mc_llm_media.info_references(text):
        name = macro_name(f"{ref['kind']}.{ref['number']}")
        kept = temporary(key, name)
        if kept is not None:
            add(kept)
            continue
        try:
            item = media_item(key, ref["kind"], int(ref["number"]),
                              mc_plus_attached.candidates(uploads, history))
        except ObjectRefused:
            continue
        if item.kind == VIDEO or (item.path is not None and not item.infotext):
            add({"name": name, "target": "wangp", "family": ""})
        else:
            add(_peeked(name, item.name, IMAGE, infotext=item.infotext))
    if mc_plus_attached.names_in(text):
        attached = mc_plus_attached.candidates(uploads, history)
        for ref in mc_plus_attached.references(text, [one.name for one in attached]):
            if ref.status == mc_plus_attached.UNFINISHED or not ref.name:
                continue
            name = macro_name(ref.name, attach=True)
            kept = temporary(key, name)
            one = next((each for each in attached if each.name.lower() == ref.name.lower()), None)
            if kept is not None or one is None:
                add(kept)
            elif one.settings == mc_plus_attached.WANGP:
                add(_peeked(name, one.name, VIDEO))
            elif one.settings == mc_plus_attached.FORGE:
                add(_peeked(name, one.name, IMAGE, infotext=one.text if one.here else (
                    mc_plus_attached.text_of(one.file) or "")))
    return found


def _peeked(macro, name, kind, path=None, infotext="") -> dict | None:
    """``{name, target, family}`` of the macro ``@object.info`` would make of an object,
    read and kept nowhere, or None for one that makes no macro. ``infotext``: an
    attachment's Forge settings as it arrived; else the picture at ``path`` is read."""
    import mc_plus_macros as macros

    if kind == VIDEO:
        return {"name": macro, "target": macros.WANGP, "family": ""}
    if kind != IMAGE:
        return None
    item = Item(kind=IMAGE, name=str(name), written="", info=True, path=path,
                attach="here" if infotext else "", infotext=infotext)
    if path is None and not infotext:
        return None
    found = _forge_infotext(item)
    if found is None:
        return {"name": macro, "target": macros.WANGP, "family": ""}
    try:
        title, info = _checkpoint(found[1], str(name))
    except ObjectRefused:
        return None
    family = family_of(info, title)
    return {"name": macro, "target": macros.TXT2IMG, "family": family} if family else None


# ------------------------------------------------- @object.info: the settings --

HIRES_KEYS = ("Hires upscale", "Hires resize-1", "Hires steps", "Hires upscaler")


def info_macro(key, item: Item, keep: bool = True) -> tuple:
    """``(record, about)``: the macro ``@object.info`` makes of ``item``, kept for the
    thread, and what the model is told of it. Raises :class:`ObjectRefused`. ``keep``
    false: made and kept nowhere, for a ``.new`` of a picture the thread never had
    (:func:`macro_of`)."""
    if item.kind == IMAGE:
        found = _forge_infotext(item)
        if found is not None:
            record, about = _forge_macro(item, *found)
        else:
            record, about = _wangp_macro(item, picture=True)
    else:
        record, about = _wangp_macro(item, picture=False)
    if not keep:
        return record, about
    record = keep_macro(key, record)
    logger.info("Model Chain: Conversation+ made a macro of an object's settings (%s, %s)",
                record["target"], record["family"])
    return record, about


def macro_of(key, name: str, *, attach: bool, attached=None, root: Path | None = None) -> tuple:
    """``(record, token)``: the macro of a picture's or a video's settings that ``.new``
    saves a new macro of (:mod:`mc_plus_new`) -- an attachment of the thread's by its name
    (``attach``) or a file of the objects folder. The thread's own macro of it, which has
    run and been given LoRAs there, when it has one; one made of its settings now, kept
    nowhere, for an upload of the message being written -- whose ``token`` it answers --
    and for one the thread never named. Raises :class:`ObjectRefused` in Send's words."""
    attached = list(attached or ())
    wanted = str(name or "").lower()
    fresh = attach and any(one.here and one.name.lower() == wanted for one in attached)
    if not fresh:
        kept = temporary(key, macro_name(name, attach=attach))
        if kept is not None:
            return kept, ""
    planned = Planned()
    if attach:
        import mc_plus_attached

        _attach_items(planned, [mc_plus_attached.Ref(0, 0, "", name=name)], attached)
    else:
        root = Path(root) if root is not None else folder()
        if not root.is_dir():
            raise ObjectRefused("The objects folder is not there: choose it in Settings -> "
                                "Model Chain: Objects.")
        path = path_of(name, root)
        if path is None:
            raise ObjectRefused(f"There is no object named {_quoted(name)} in the objects "
                                "folder. Type @object. to choose one.")
        kind = kind_of(name)
        if kind not in (IMAGE, VIDEO):
            raise ObjectRefused(f"@object.info reads the settings a picture or a video was made "
                                f"with, and {_quoted(name)} is not one.")
        if not switched_on(kind):
            words = {IMAGE: "Pictures", VIDEO: "Videos"}[kind]
            raise ObjectRefused(f"{words} are switched off for objects, so {_quoted(name)} "
                                "cannot be read. Settings -> Model Chain: Objects.")
        planned.items.append(Item(kind=kind, name=name, written="", info=True, path=path))
    item = planned.items[0]
    record, _about = info_macro(key, item, keep=False)
    # Only an upload of this message has a token.
    return record, item.token or ""


def _forge_infotext(item: Item):
    """``(text, params, raw)`` of a picture's Forge infotext, or None for none: an
    attachment's as it was kept when it arrived (:mod:`mc_plus_attached`), a file's read
    from it."""
    if item.attach:
        text = item.infotext
    else:
        try:
            import io

            from PIL import Image

            from modules import images

            with Image.open(io.BytesIO(item.picture or item.path.read_bytes())) as picture:
                picture.load()
                text, _items = images.read_info_from_image(picture)
        except Exception:
            logger.debug("Model Chain: an object's infotext could not be read", exc_info=True)
            return None
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        from modules import infotext_utils, script_callbacks

        raw = raw_pairs(text)
        params = infotext_utils.parse_generation_parameters(text)
        # As Send to txt2img reads it: every extension's paste hook, this one's last
        # (mc_saved_prompt), which puts the prompt back as it was typed (mc_raw_prompt).
        script_callbacks.infotext_pasted_callback(text, params)
    except Exception:
        logger.debug("Model Chain: an object's infotext could not be parsed", exc_info=True)
        return None
    if not isinstance(params, dict) or "Steps" not in params:
        return None
    return text, params, raw


def raw_pairs(text: str) -> dict:
    """The last line of an infotext as written, before Forge's reading drops a module it
    does not have: ``{key: value}``."""
    lines = str(text or "").strip().split("\n")
    last = lines[-1] if lines else ""
    try:
        from modules import infotext_utils

        pattern, unquote = infotext_utils.re_param, infotext_utils.unquote
    except Exception:
        pattern = re.compile(r'\s*([\w\s\-\/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)')

        def unquote(value):
            if value.startswith('"') and value.endswith('"'):
                try:
                    return json.loads(value)
                except ValueError:
                    return value
            return value
    return {name.strip(): unquote(value.strip()) for name, value in pattern.findall(last)}


def _checkpoint(params: dict, name: str):
    """The checkpoint a picture names, as Forge has it: ``(title, info)``. Refused when
    it names none or one this Forge does not have."""
    model = str(params.get("Model") or "").strip()
    digest = str(params.get("Model hash") or "").strip()
    if not model and not digest:
        raise ObjectRefused(f"{_quoted(name)} does not say which checkpoint made it, so its "
                            "settings cannot be run.")
    try:
        from modules import sd_models
    except Exception:
        raise ObjectRefused("Forge's checkpoints could not be read.")
    info = None
    for wanted in (model, digest):
        if wanted:
            try:
                info = sd_models.get_closet_checkpoint_match(wanted)
            except Exception:
                info = None
            if info is not None:
                break
    if info is None:
        raise ObjectRefused(f"{_quoted(name)} was made with the checkpoint "
                            f"{_quoted(model or digest)}, which this Forge does not have.")
    return str(getattr(info, "title", "") or model), info


def _modules(raw: dict, name: str) -> list:
    """The VAE/TE modules a picture names, as Forge has them (full paths): refused for
    one this Forge does not have."""
    wanted = [str(value).strip() for key, value in sorted(raw.items())
              if re.fullmatch(r"Module \d+", key) and str(value).strip()]
    if not wanted:
        return []
    try:
        from modules_forge import main_entry

        known = {os.path.splitext(found)[0]: path for found, path in main_entry.module_list.items()}
    except Exception:
        raise ObjectRefused("Forge's VAE/TE modules could not be read.")
    paths = []
    for module in wanted:
        path = known.get(module) or known.get(os.path.splitext(module)[0])
        if path is None:
            raise ObjectRefused(f"{_quoted(name)} was made with the VAE/TE module "
                                f"{_quoted(module)}, which this Forge does not have.")
        paths.append(str(path))
    return paths


def missing_loras(names) -> list:
    """The LoRAs of ``names`` Forge's LoRA folders do not hold, after one rescan; none
    when Forge's LoRA list cannot be read."""
    names = [str(name).strip() for name in names or () if str(name).strip()]
    if not names:
        return []
    try:
        import mc_lora_viewer

        networks = mc_lora_viewer.forge_networks()
        if networks is None:
            return []
        found = mc_lora_viewer.resolve(names, networks)
    except Exception:
        logger.debug("Model Chain: the LoRAs an object names could not be looked up",
                     exc_info=True)
        return []
    return [name for name in names if found.get(name) is None]


def _lora_refusal(name: str, missing: list, now: bool = False) -> str:
    """Why the LoRAs of ``missing`` stop ``name``'s settings: at Send, or ``now``, at a
    run, for a LoRA gone since its macro was made."""
    when = " now" if now else ""
    if len(missing) == 1:
        return (f"{_quoted(name)} was made with the LoRA {_quoted(missing[0])}, which this "
                f"Forge does not have{when}.")
    more = f" and {len(missing) - 4} more" if len(missing) > 4 else ""
    return (f"{_quoted(name)} was made with LoRAs this Forge does not have{when}: "
            + ", ".join(_quoted(each) for each in missing[:4]) + more + ".")


def _option_value(value, now):
    """An infotext value as a setting holds it: as the setting's own kind."""
    if isinstance(now, bool):
        return str(value).strip().lower() in ("true", "1", "yes", "on")
    if isinstance(now, int) and not isinstance(now, bool):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return now
    if isinstance(now, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return now
    return str(value)


FAMILY_WORDS = ((("krea",), "krea2"), (("moss",), "moss"), (("sdxl",), "sdxl"),
                (("klein", "9b"), "klein"), (("qwen", "21"), "qwen21"))
"""A checkpoint's family by a word in its file's name, for a file whose own header cannot
say (a GGUF): the last of :func:`family_of`'s three ways. Every word must be in the name:
a Klein checkpoint is a macro's only when it says 9B, since a 4B one runs no 9B LoRA, and a
Qwen-Image one only when it says 2.1, since the 20B Qwen-Image before it is another model. The
words are looked for in the name with every mark taken out, so "Qwen-Image-2.1" says "21"."""

ARCH_FAMILY = {"krea2": "krea2", "moss": "moss", "sdxl": "sdxl", "flux2_9b": "klein",
               "qwen21": "qwen21"}
"""``mc_arch``'s key for each architecture macros are made of, as the macro family."""


def family_of(info, title: str) -> str | None:
    """The macro family of the checkpoint ``info`` (Forge's record of it, ``title`` its
    name): read from the file's own header (:func:`mc_arch.detect_from_file`); for one
    whose header says nothing (a GGUF), the loaded model's when this checkpoint is the
    one loaded, else a word in its file's name. None for any other architecture."""
    import mc_arch

    filename = str(getattr(info, "filename", "") or "")
    found = getattr(mc_arch.detect_from_file(filename), "key", "") or "unknown"
    if found != "unknown":
        return ARCH_FAMILY.get(found)
    try:
        from modules import shared

        loaded = str(getattr(shared.opts, "sd_model_checkpoint", "") or "")
    except Exception:
        loaded = ""
    if loaded and loaded in (title, getattr(info, "title", ""), getattr(info, "name", "")):
        try:
            found = getattr(mc_arch.detect_loaded(), "key", "") or ""
        except Exception:
            found = ""
        if found and found != "unknown":
            return ARCH_FAMILY.get(found)
    named = re.sub(r"[^a-z0-9]", "", os.path.basename(filename or title).lower())
    for words, family in FAMILY_WORDS:
        if all(word in named for word in words):
            return family
    return None


def _forge_macro(item: Item, text: str, params: dict, raw: dict) -> tuple:
    import mc_plus_forge as forge
    import mc_plus_macros as macros

    hires = any(key in params for key in HIRES_KEYS)
    tab = macros.IMG2IMG if ("Denoising strength" in params and not hires) else macros.TXT2IMG
    if not forge.wired(tab):
        raise ObjectRefused(f"Generate on {macros.TARGET_LABELS[tab]} was not found when LLM "
                            "Studio was built, so a picture's settings cannot be run. Restart "
                            "Forge.")
    title, info = _checkpoint(params, item.name)
    modules = _modules(raw, item.name)
    family = family_of(info, title)
    if family is None:
        raise ObjectRefused(f"Macros are made of MOSS-Image, Krea 2, SDXL, Flux.2 Klein 9B or "
                            f"Qwen-Image 2.1, and "
                            f"{_quoted(item.name)} was made with none of them.")
    frozen = forge.frozen_from(tab, params)
    read = forge.read(tab, frozen["values"], frozen["descriptors"])
    missing = missing_loras([lora["name"] for lora in read["loras"]])
    if missing:
        raise ObjectRefused(_lora_refusal(item.name, missing))
    # The reference settings it was made under, where the picture says (its own record, or
    # a key only a picture made with them carries); the Settings page's as it is now where
    # it does not. Forge writes neither into a picture (mc_plus_forge.record_references).
    # A picture made with MOSS Ref Fast is a MOSS Ref macro, which reads its picture its own
    # way (mc_moss_ref): Forge's reference settings are none of its.
    ref = family == macros.MOSS and tab == macros.TXT2IMG and bool(read.get("ref"))
    references, taken = forge.picture_references(family, params,
                                                 {} if ref else forge.references_now(family))
    if taken:
        logger.info("Model Chain: a macro of a picture's settings runs under the reference "
                    "settings the picture was made with: %s",
                    "; ".join(f"{references[key].get('name') or key} {references[key]['value']}"
                              for key in taken))
    options = forge.options_now()
    held = {name: found["value"] for name, found in options.items()}
    for name in held:
        if name in params:
            held[name] = _option_value(params[name], held[name])
    sheet = forge.sheet_of(tab, frozen["values"], checkpoint=title, modules=modules,
                           options={name: {"value": value, "default": options[name]["default"]}
                                    for name, value in held.items()})
    sheet.extend(forge.reference_rows(references))
    prompt, wildcards = forge.take_wildcards(read["prompt"])
    literals = forge.snapshot_literals(frozen, wildcards)
    kind = macros.REF if ref else macros.EDIT if tab == macros.IMG2IMG else macros.IMAGE
    settings = {"tab": tab, "checkpoint": title, "modules": modules, "frozen": frozen,
                "options": held, "references": {key: found["value"] for key, found in references.items()}}
    record = macros.temporary(
        target=tab, family=family, kind=kind, name=_item_macro_name(item), settings=settings,
        label=f"the settings of {item.name}", size=read["size"], loras=read["loras"],
        sheet=sheet, literals=literals,
        # SDXL reads no ImageStitch picture: its Txt2Img settings make pictures of words.
        optional_picture=tab == macros.TXT2IMG and family != macros.SDXL and not ref, stitch=ref,
        source=item.name, own_prompt=prompt)
    return record, _forge_about(record, prompt, wildcards, tab)


def _forge_about(record: dict, prompt: str, wildcards: list, tab: str) -> str:
    """What the model is told of a picture's settings made a macro: what it makes, its
    prompt -- without its LoRA tags and the wildcards it puts after the prompt -- and how
    to call it. Nothing else of its settings (2026-12-12: "A prompt, text, raw, should be
    seen ... But that's the only thing that gets seen by default"): the rest goes with a
    message that asks about it (``mc_plus.settings_lines``)."""
    import mc_plus_macros as macros

    lines = [f"Made on {macros.TARGET_LABELS[tab]} with {macros.FAMILIES[record['family']]}."]
    if prompt.strip():
        lines.append(f"Its prompt: {prompt.strip()}")
    if wildcards:
        lines.append("Its wildcards, drawn anew for every picture, are put after the prompt "
                     "you write: " + " ".join(wildcards))
    call = record["name"]
    if record["kind"] == macros.REF:
        lines.append("It makes a new picture of the character in a reference picture, which this "
                     f'picture does not carry: call it as <macro name="{call}" picture="@image.N">'
                     "the prompt</macro>, naming the reference.")
        lines.append(_again_words(call, prompt, ' picture="@image.N"'))
        return "\n".join(line for line in lines if line)
    if tab == macros.IMG2IMG:
        lines.append(f'It changes a picture: call it as <macro name="{call}" picture="@image.N">'
                     "the prompt</macro>; without a picture named it changes the newest of the "
                     "user's.")
    else:
        lines.append(f'Call it as <macro name="{call}">the prompt</macro>. Given a picture as '
                     'picture="@image.N", it uses it as a reference.')
    lines.append(_again_words(call, prompt))
    return "\n".join(line for line in lines if line)


def _again_words(call: str, prompt: str, given: str = "") -> str:
    """How a macro of an object makes another from its own prompt (``mc_plus_jobs.create``),
    or ``""`` for one that has none; ``given``: the picture such a call still names."""
    if not prompt.strip():
        return ""
    return (f'Called with no prompt, as <macro name="{call}"{given}/>, it makes another from '
            "its own prompt.")


def _wangp_macro(item: Item, picture: bool) -> tuple:
    import mc_plus_macros as macros
    import mc_wangp

    mini = mc_wangp.macros_module()
    reader = getattr(mini, "snapshot_of_file", None) if mini is not None else None
    if not callable(reader):
        if picture:
            raise ObjectRefused(f"{_quoted(item.name)} holds no settings it was made with, so "
                                "@object.info cannot make a macro of it.")
        raise ObjectRefused("A video's settings are read by Mini Paint NEO with WanGP, updated "
                            "to read them; it is not here, or it is older.")
    try:
        found = reader(str(item.path))
    except Exception:
        logger.warning("Model Chain: Mini Paint could not read an object's settings", exc_info=True)
        raise ObjectRefused(f"The settings of {_quoted(item.name)} could not be read.")
    if not isinstance(found, dict) or not found.get("ok"):
        said = str((found or {}).get("message") or "") if isinstance(found, dict) else ""
        logger.info("Model Chain: Mini Paint read no settings of an object (%s)",
                    str((found or {}).get("code") or "no code")[:40] if isinstance(found, dict)
                    else "no answer")
        if not said:
            said = (f"{_quoted(item.name)} holds no settings it was made with, so @object.info "
                    "cannot make a macro of it.")
        raise ObjectRefused(said)
    family = found.get("family")
    if family not in macros.WANGP_FAMILIES:
        raise ObjectRefused(f"Macros are made of MiniMax H3, LTX 2.3 or LTX 2.5 in WanGP, and "
                            f"{_quoted(item.name)} was made with another model.")
    frozen = found.get("snapshot") if isinstance(found.get("snapshot"), dict) else {}
    fields = [str(each) for each in found.get("fields") or []]
    settings = {"target": found.get("target"), "model": found.get("model"),
                "snapshot": found.get("snapshot")}
    kind = (macros.REF_VIDEO if macros.reads_reference(macros.WANGP, settings)
            else macros.FRAME_VIDEO if "start" in fields else macros.VIDEO)
    record = macros.temporary(
        target=macros.WANGP, family=family, kind=kind, name=_item_macro_name(item),
        settings=settings,
        label=f"the settings of {item.name}", size=found.get("size"),
        loras=found.get("loras") or [], sheet=macros.wangp_sheet(frozen.get("settings")),
        source=item.name, resolutions=found.get("resolutions"),
        own_prompt=str(found.get("prompt") or ""))
    # As a picture's (_forge_about): what it makes, its prompt and how to call it -- its
    # model's own name, LoRAs, seed and every other setting only for a message that asks.
    lines = [f"Made in WanGP with {macros.FAMILIES[family]}."]
    prompt = str(found.get("prompt") or "").strip()
    if prompt:
        lines.append(f"Its prompt: {prompt[:4000]}")
    call = record["name"]
    given = {macros.FRAME_VIDEO: ' first="@image.N"', macros.REF_VIDEO: ' picture="@image.N"'}.get(kind, "")
    if kind == macros.REF_VIDEO:
        import mc_plus

        # Its rules but their last line, how to call it, said here as every object's is.
        lines += mc_plus.reference_rules(record)[:-1]
        lines.append(f'Call it as <macro name="{call}"{given}>the prompt</macro>.')
    elif kind == macros.FRAME_VIDEO:
        lines.append(f'It makes a video from a first frame: call it as <macro name="{call}" '
                     'first="@image.N">the prompt</macro>.')
    else:
        lines.append(f'Call it as <macro name="{call}">the prompt</macro>.')
    lines.append(_again_words(call, prompt, given))
    return record, "\n".join(line for line in lines if line)


def run_refusal(record: dict) -> str:
    """Why a macro of an object cannot run now, or ``""``: its checkpoint, a VAE/TE
    module or a LoRA it names gone since it was made. Forge's macros alone: a WanGP
    one is checked by WanGP when it is handed over."""
    if not record or not record.get("temporary") or record.get("target") == "wangp":
        return ""
    settings = record.get("settings") or {}
    name = str(record.get("source") or record.get("name") or "")
    try:
        from modules import sd_models

        if settings.get("checkpoint") and sd_models.get_closet_checkpoint_match(
                settings["checkpoint"]) is None:
            return (f"{_quoted(name)} was made with the checkpoint "
                    f"{_quoted(settings['checkpoint'])}, which this Forge does not have now.")
    except Exception:
        pass
    for path in settings.get("modules") or []:
        if not os.path.isfile(str(path)):
            return (f"{_quoted(name)} was made with the VAE/TE module "
                    f"{_quoted(os.path.basename(str(path)))}, which this Forge does not have now.")
    missing = missing_loras([lora.get("name") for lora in record.get("loras") or []])
    if missing:
        return _lora_refusal(name, missing, now=True)
    return ""
