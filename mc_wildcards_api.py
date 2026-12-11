"""Wildcards: the Settings section, the folder's manager, and its routes.

The engine is :mod:`mc_wildcards` (how ``__name__`` is drawn) and the generation's
hook :mod:`mc_wildcards_fill`. This is what the user touches around them:

* **the section** *Model Chain: Wildcards* (:data:`SECTION`): the switch that fills
  wildcards (:data:`OPT_ENABLED`, on), the one that writes the prompt as typed into
  the infotext under Dynamic Prompts' own keys (:data:`OPT_TEMPLATE`, off), and a row
  the page draws the manager into (:data:`OPT_MANAGER`, ``javascript/mc_wildcards.js``);
* **the folder's operations** -- list, read, write, upload, delete, rename, refresh,
  import from Dynamic Prompts, try -- each a plain function that answers a dict or
  raises :class:`Refused` with the status and a sentence;
* **the routes** under :data:`PREFIX`, every handler a plain ``def``: Starlette runs
  it in its threadpool, so a large file read or written never holds the event loop
  the rest of the page's requests ride. Every POST is refused unless it came from
  this WebUI's own page (:func:`mc_gallery_quadrant.same_origin`).

**Names.** A wildcard's name is its path under the folder without ``.txt``, ``/``
between folders: ``people/names`` is ``wildcards/people/names.txt`` and
``__people/names__`` in a prompt. A name the page makes (New, Upload, Rename) is
letters, digits, spaces and ``- _ . ( )``, with ``/`` between folders; it never holds
``..`` or ``__``, never starts or ends with a space or a ``/``, never ends with ``_``
(a prompt could not call it: ``__name___`` reads as ``__name__`` and a ``_``), no part
of it starts with a dot (a folder whose name starts with a dot is not read) or ends
with a dot or a space, and none is a name Windows keeps for a device. ``.txt`` is
added. A name that the folder already holds is found as the engine finds it
(:func:`mc_wildcards.tree`), and a change is made only to a file that resolves
inside the folder: a folder linked in from elsewhere is read, never written through.

**Nothing in a log line names a file or quotes a line**: the user's file names and
their words are theirs (mc_log_privacy). Every line here is counts.
"""

from __future__ import annotations

import filecmp
import logging
import os
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Mapping

import mc_gallery_quadrant
import mc_log_shown
import mc_wildcards

logger = logging.getLogger("model_chain")

# FastAPI reads a handler's annotations by name from the handler's module
# globals, and under ``from __future__ import annotations`` every annotation is a
# string: ``Request`` and ``UploadFile`` have to be module globals, or a request
# parameter is read as a required query string and every call answers 422 (the
# Gallery Quadrant's trap). Guarded, so a host without FastAPI -- the tests'
# stand-in -- still imports this module. The upload's ``File`` and ``Form`` are
# apart: without python-multipart FastAPI refuses a route that takes them, and
# every other route still goes in.
try:
    from fastapi import Request  # type: ignore
    from fastapi.responses import JSONResponse  # type: ignore
except Exception:  # pragma: no cover - a host without FastAPI
    Request = None  # type: ignore
    JSONResponse = None  # type: ignore
try:
    from fastapi import File, Form, UploadFile  # type: ignore
except Exception:  # pragma: no cover - a host without FastAPI
    File = None  # type: ignore
    Form = None  # type: ignore
    UploadFile = None  # type: ignore

SECTION = ("model_chain_wildcards", "Model Chain: Wildcards")

OPT_ENABLED = "model_chain_wildcards"
OPT_TEMPLATE = "model_chain_wildcards_template"
OPT_MANAGER = "model_chain_wildcards_manager"

MANAGER_ID = "mc-wildcards-settings"
"""The element in the Settings row the page script draws the manager into."""

PREFIX = "/model-chain/wildcards"

FOLDER_WORDS = "the wildcards folder in the Model Chain extension's own folder"
"""Where the files are, in words: an answer never carries a path."""

MAX_FILE_BYTES = 2 * 1024 * 1024
"""The most a file written or uploaded from the page may hold."""

MAX_UPLOAD_BYTES = 16 * 1024 * 1024
"""The most one upload may carry, every file together."""

MAX_UPLOAD_FILES = 200
MAX_NAME = 200
MAX_PART = 100
MAX_PARTS = 8
MAX_TRY = 10
MAX_TEMPLATE = 20000
MAX_SHOWN_LINES = 20
"""Line numbers a warning lists; the count says how many there are."""
MAX_REPEATED = 50

DYNAMIC_PROMPTS = "dynamic-prompts"
"""What the folder name of the sd-dynamic-prompts extension holds, however it was
cloned (``sd-dynamic-prompts``, ``sd-dynamic-prompts-main``, ...)."""

_PART = re.compile(r"[\w .()\-]+")
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(1, 10)),
             *(f"lpt{n}" for n in range(1, 10))}
_NEWLINE = re.compile(r"\r\n|\r|\n")

_SYNTAX = (
    ("variable", re.compile(r"\$\{"),
     "${...} is Dynamic Prompts' variable; here it stays in the prompt as written."),
    ("wrap", re.compile(r"%\{"),
     "%{...} is Dynamic Prompts' wrap; here it stays in the prompt as written."),
    ("choice", re.compile(r"\{[^{}]*\|[^{}]*\}"),
     "{a|b} was a choice in Dynamic Prompts; here it stays in the prompt as written."),
    ("braces", re.compile(r"[{}]"),
     "Braces stay in the prompt as written; Dynamic Prompts read them as a choice."),
)
"""Dynamic Prompts' own syntax in a line, which this engine leaves as written: the
first kind a line matches is the one it is listed under."""


class Refused(Exception):
    """An operation the folder will not do, with the status its answer carries and
    a sentence for the page. ``code`` is a word the page can act on."""

    def __init__(self, status: int, message: str, code: str = ""):
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.code = str(code or "")


# --------------------------------------------------------------------------- #
# The settings
# --------------------------------------------------------------------------- #


def manager_markup() -> str:
    """The Settings row: an element the page script draws the manager into, with a
    sentence for a page where the script never ran."""
    return (f'<div id="{MANAGER_ID}" class="mc-wildcards-host" data-mc-wildcards="settings">'
            "<p class=\"mc-wildcards-waiting\">The wildcards manager draws here once the "
            "page's scripts have loaded.</p></div>")


def _manager_option(shared):
    """The manager's row, as a component Forge draws: ``OptionHTML`` where the host
    has it, else a read-only HTML option, never saved (as Voice Chat's rows are)."""
    markup = manager_markup()
    html_option = getattr(shared, "OptionHTML", None)
    if html_option is not None:
        try:
            return html_option(markup)
        except Exception:
            logger.debug("Model Chain: the wildcards manager's row fell back to plain HTML",
                         exc_info=True)
    import gradio as gr  # noqa: F811 -- the host's, for the component class

    option = shared.OptionInfo(markup, "", gr.HTML)
    # Not a value anybody stores: without this the markup would be written into
    # the settings file, and a backup restored over a newer build's row.
    option.do_not_save = True
    return option


def settings(shared) -> dict:
    """The options of the Settings section, in the order they are drawn."""
    OptionInfo = shared.OptionInfo
    return {
        OPT_ENABLED: OptionInfo(
            True,
            "Fill __wildcards__ in prompts",
        ).info(
            "each picture's __name__ becomes a line of wildcards/name.txt, drawn from the "
            "picture's own seed the way Dynamic Prompts drew: the same prompt and seed pick "
            "the same line. Only __name__ is read; {a|b} and the rest stay as written"
        ),
        OPT_TEMPLATE: OptionInfo(
            False,
            "Write the prompt as typed into the infotext",
        ).info(
            "as Template and Negative Template, the keys Dynamic Prompts wrote, for a "
            "picture whose prompt held a wildcard"
        ),
        OPT_MANAGER: _manager_option(shared),
    }


def enabled(opts) -> bool:
    """Whether wildcards are filled: on unless the setting says otherwise."""
    if opts is None:
        return True
    try:
        return bool(getattr(opts, OPT_ENABLED, True))
    except Exception:
        return True


def writes_template(opts) -> bool:
    """Whether the prompt as typed goes into the infotext: off unless chosen."""
    if opts is None:
        return False
    try:
        return bool(getattr(opts, OPT_TEMPLATE, False))
    except Exception:
        return False


def _opts():
    try:
        from modules import shared  # type: ignore

        return shared.opts
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Names and places
# --------------------------------------------------------------------------- #


def _root(root=None) -> Path:
    return Path(root) if root is not None else mc_wildcards.folder()


def _strip_suffix(text: str) -> str:
    return text[:-len(mc_wildcards.SUFFIX)] if text.lower().endswith(mc_wildcards.SUFFIX) else text


def check_name(name) -> str:
    """A name for a new file, as the page typed it: checked, ``\\`` read as ``/``,
    ``.txt`` taken off. Raises :class:`Refused` with a sentence saying what is wrong."""
    text = _strip_suffix(str(name or "").replace("\\", "/"))
    if not text.strip():
        raise Refused(400, "A wildcard needs a name.", "name")
    if len(text) > MAX_NAME:
        raise Refused(400, f"A name may be {MAX_NAME} characters long at most.", "name")
    if text != text.strip():
        raise Refused(400, "A name may not start or end with a space.", "name")
    if text.startswith("/") or text.endswith("/"):
        raise Refused(400, "A name may not start or end with a /.", "name")
    if ".." in text:
        raise Refused(400, "A name may not hold two dots in a row.", "name")
    if "__" in text:
        raise Refused(400, "A name may not hold __: a prompt could not call it.", "name")
    if text.endswith("_"):
        raise Refused(400, "A name may not end with _: a prompt could not call it.", "name")
    parts = text.split("/")
    if len(parts) > MAX_PARTS:
        raise Refused(400, f"A name may go {MAX_PARTS - 1} folders deep at most.", "name")
    for part in parts:
        if not part:
            raise Refused(400, "A name may not hold //.", "name")
        if not _PART.fullmatch(part):
            raise Refused(400, "A name may hold letters, digits, spaces and - _ . ( ) only, "
                               "with / between folders.", "name")
        if part != part.strip():
            raise Refused(400, "A folder's or a file's name may not start or end with a space.",
                          "name")
        if part.startswith("."):
            raise Refused(400, "A folder's or a file's name may not start with a dot: a folder "
                               "that does is never read.", "name")
        if part.endswith("."):
            raise Refused(400, "A folder's or a file's name may not end with a dot.", "name")
        if part.split(".", 1)[0].lower() in _RESERVED:
            raise Refused(400, "Windows keeps that name for a device; choose another.", "name")
        if len(part) > MAX_PART:
            raise Refused(400, f"A folder's or a file's name may be {MAX_PART} characters "
                               "long at most.", "name")
    return text


def callable_name(name: str) -> bool:
    """Whether ``__name__`` in a prompt reaches the file: a name holding ``(`` is
    reached only by a pattern (``__name*__``), as in Dynamic Prompts, whose
    ``__name(var=value)__`` the bracket begins."""
    return "(" not in str(name)


def _inside(path: Path, root: Path) -> None:
    """Refuse a path that does not resolve inside ``root``: a change is made in the
    folder and nowhere else, whatever links lead out of it."""
    try:
        real = os.path.realpath(str(path))
        base = os.path.realpath(str(root))
        if os.path.commonpath([real, base]) == base:
            return
    except (OSError, ValueError):
        pass
    raise Refused(403, "That file is outside the wildcards folder, through a link; change "
                       "it where it is.", "outside")


def path_for(name: str, root: Path) -> Path:
    """Where a checked name's file goes, inside ``root``."""
    parts = name.split("/")
    target = Path(root).joinpath(*parts[:-1], parts[-1] + mc_wildcards.SUFFIX)
    _inside(target, root)
    return target


def _existing(name, root: Path) -> tuple:
    """``(name, path)`` of a file the folder holds, as the engine finds it."""
    text = str(name or "").replace("\\", "/").strip("/")
    found = mc_wildcards.tree(root)
    for key in (text, _strip_suffix(text)):
        if key and key in found:
            return key, found[key]
    raise Refused(404, "There is no wildcard file of that name; Refresh shows what the "
                       "folder holds now.", "missing")


def _version(stat) -> str:
    return str(stat.st_mtime_ns)


def _lines_of(text: str) -> list:
    """``(number, line)`` for every line of ``text`` the engine reads -- stripped, not
    empty, not a ``#`` line -- numbered as an editor numbers them (from 1)."""
    found = []
    for number, line in enumerate(_NEWLINE.split(text), 1):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            found.append((number, stripped))
    return found


def _describe(name: str, path: Path, stat=None) -> dict:
    """What the list shows of a file: its lines counted as the engine reads them."""
    stat = stat if stat is not None else path.stat()
    lines = mc_wildcards._lines(path)
    return {
        "name": name,
        "lines": len(lines),
        "distinct": len(dict.fromkeys(lines)),
        "size": int(stat.st_size),
        "modified": float(stat.st_mtime),
        "version": _version(stat),
        "callable": callable_name(name),
    }


def examine(text: str, root: Path | None = None) -> dict:
    """What the page shows under a file's text: its lines counted, the ones written
    more than once, and the lines holding something the engine leaves as written --
    Dynamic Prompts' own syntax, or a wildcard that has no lines."""
    lines = _lines_of(text)
    counts = Counter(line for _number, line in lines)
    repeated = [{"text": line[:200], "count": count}
                for line, count in counts.most_common() if count > 1]
    warnings: dict = {}
    library = mc_wildcards.Library(root) if root is not None else None
    for number, line in lines:
        kind = None
        for name, pattern, _message in _SYNTAX:
            if pattern.search(line):
                kind = name
                break
        if kind is None and library is not None:
            if any(not library.values(called) for called in mc_wildcards.names_in(line)):
                kind = "nothing"
        if kind is not None:
            warnings.setdefault(kind, []).append(number)
    messages = {name: message for name, _pattern, message in _SYNTAX}
    messages["nothing"] = ("These lines call a wildcard that has no lines; it stays in the "
                           "prompt as written.")
    order = [name for name, _pattern, _message in _SYNTAX] + ["nothing"]
    return {
        "lines": len(lines),
        "distinct": len(counts),
        "repeated": repeated[:MAX_REPEATED],
        "repeated_total": sum(1 for count in counts.values() if count > 1),
        "warnings": [{"kind": kind, "message": messages[kind],
                      "lines": warnings[kind][:MAX_SHOWN_LINES], "count": len(warnings[kind])}
                     for kind in order if kind in warnings],
    }


def _normalized(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` as ``target`` in one step: into a file beside it that the engine
    never reads (``.tmp``), then over it, so a draw never meets half a file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=str(target.parent), prefix=".mc-wildcard-",
                                         suffix=".tmp", delete=False)
    try:
        with handle:
            handle.write(data)
        os.replace(handle.name, str(target))
    except BaseException:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise


def _prune(folder: Path, root: Path) -> None:
    """Take away the folders a delete or a move left empty, up to the root."""
    try:
        base = os.path.realpath(str(root))
        folder = Path(folder)
        while os.path.realpath(str(folder)) != base:
            real = os.path.realpath(str(folder))
            if os.path.commonpath([real, base]) != base or not folder.is_dir():
                return
            if any(folder.iterdir()):
                return
            folder.rmdir()
            folder = folder.parent
    except (OSError, ValueError):
        return


# --------------------------------------------------------------------------- #
# The operations
# --------------------------------------------------------------------------- #


def listing(root=None) -> dict:
    """Every wildcard file, sorted by name as a person sorts them."""
    root = _root(root)
    files = []
    for name, path in mc_wildcards.tree(root).items():
        try:
            files.append(_describe(name, path))
        except OSError:
            continue
    files.sort(key=lambda entry: (entry["name"].casefold(), entry["name"]))
    return {"ok": True, "folder": FOLDER_WORDS, "found": root.is_dir(), "files": files,
            "count": len(files)}


def read(name, root=None) -> dict:
    """One file: its text as the engine decodes it, its counts and its warnings. A file
    over :data:`MAX_FILE_BYTES` is described and not sent."""
    root = _root(root)
    name, path = _existing(name, root)
    stat = path.stat()
    file = _describe(name, path, stat)
    if stat.st_size > MAX_FILE_BYTES:
        file.update(text=None, too_large=True, undecodable=False, repeated=[],
                    repeated_total=0, warnings=[])
        return {"ok": True, "file": file}
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
        undecodable = False
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="ignore")
        undecodable = True
    found = examine(text, root)
    file.update(text=text, too_large=False, undecodable=undecodable,
                repeated=found["repeated"], repeated_total=found["repeated_total"],
                warnings=found["warnings"])
    # The page's counts are the engine's own, read from the same bytes.
    file["lines"] = found["lines"]
    file["distinct"] = found["distinct"]
    try:
        file["inside"] = True
        _inside(path, root)
    except Refused:
        file["inside"] = False
    return {"ok": True, "file": file}


def write(payload, root=None) -> dict:
    """Make a file (``create``) or save one the folder holds, from the page's text:
    UTF-8, every line break a ``\\n``. ``version`` -- what the page read -- refuses a
    save over a file that changed on disk since (``changed``)."""
    root = _root(root)
    if not isinstance(payload, Mapping):
        raise Refused(400, "That is not a wildcard file to save.", "request")
    text = payload.get("text", "")
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise Refused(400, "That is not a wildcard file to save.", "request")
    data = _normalized(text).encode("utf-8")
    if len(data) > MAX_FILE_BYTES:
        raise Refused(413, "That is more than 2 MB; a file that large is put in the folder "
                           "by hand.", "large")
    create = bool(payload.get("create"))
    if create:
        name = check_name(payload.get("name"))
        target = path_for(name, root)
        if target.exists() or name in mc_wildcards.tree(root):
            raise Refused(409, "A wildcard of that name is there already.", "exists")
    else:
        name, target = _existing(payload.get("name"), root)
        _inside(target, root)
        expected = payload.get("version")
        if expected not in (None, "") and str(expected) != _version(target.stat()):
            raise Refused(409, "This file changed on disk after it was opened here.", "changed")
    root.mkdir(parents=True, exist_ok=True)
    _write_bytes(target, data)
    mc_wildcards.refresh()
    found = examine(data.decode("utf-8"), root)
    logger.info("Model Chain: a wildcard file was %s (%d lines)",
                "made" if create else "saved", found["lines"])
    file = _describe(name, target)
    file.update(text=data.decode("utf-8"), too_large=False, undecodable=False,
                repeated=found["repeated"], repeated_total=found["repeated_total"],
                warnings=found["warnings"], inside=True)
    return {"ok": True, "file": file, "created": create}


def delete(payload, root=None) -> dict:
    """Delete a file the folder holds, and any folder that leaves empty."""
    root = _root(root)
    if not isinstance(payload, Mapping):
        raise Refused(400, "That is not a wildcard file to delete.", "request")
    _name, path = _existing(payload.get("name"), root)
    _inside(path, root)
    path.unlink()
    _prune(path.parent, root)
    mc_wildcards.refresh()
    logger.info("Model Chain: a wildcard file was deleted")
    return {"ok": True}


def rename(payload, root=None) -> dict:
    """Give a file another name, which may put it in another folder (made as needed),
    and take away a folder that leaves empty. Never over another file."""
    root = _root(root)
    if not isinstance(payload, Mapping):
        raise Refused(400, "That is not a wildcard file to rename.", "request")
    name, source = _existing(payload.get("name"), root)
    _inside(source, root)
    new = check_name(payload.get("to"))
    if new == name:
        return {"ok": True, "name": name, "file": _describe(name, source)}
    target = path_for(new, root)
    if target.exists():
        # Only the same file under another case of its name (Windows): a rename that
        # changes the case alone.
        try:
            same = os.path.samefile(str(source), str(target))
        except OSError:
            same = False
        if not same:
            raise Refused(409, "A wildcard of that name is there already.", "exists")
    elif new in mc_wildcards.tree(root):
        raise Refused(409, "A wildcard of that name is there already.", "exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    os.rename(str(source), str(target))
    _prune(source.parent, root)
    mc_wildcards.refresh()
    logger.info("Model Chain: a wildcard file was renamed")
    return {"ok": True, "name": new, "file": _describe(new, target)}


def upload(files, replace: bool = False, root=None) -> dict:
    """Put uploaded files in the folder, at its top: ``files`` is ``[(file name,
    bytes)]`` as the browser sent them, kept byte for byte so they draw as they drew
    where they came from. A name the folder holds is left unless ``replace``; each
    file's answer says what became of it."""
    root = _root(root)
    files = list(files or [])
    if not files:
        raise Refused(400, "No files were sent.", "request")
    if len(files) > MAX_UPLOAD_FILES:
        raise Refused(413, f"One upload may carry {MAX_UPLOAD_FILES} files at most.", "large")
    if sum(len(data or b"") for _sent, data in files) > MAX_UPLOAD_BYTES:
        raise Refused(413, "That upload is more than 16 MB; send the files in smaller groups.",
                      "large")
    held = mc_wildcards.tree(root)
    results, seen, writes = [], set(), []
    for sent, data in files:
        sent = str(sent or "")
        base = sent.replace("\\", "/").rsplit("/", 1)[-1]
        entry = {"file": base, "name": "", "result": "refused", "reason": ""}
        results.append(entry)
        if not base.lower().endswith(mc_wildcards.SUFFIX):
            entry["reason"] = "Only a .txt file is a wildcard file."
            continue
        try:
            name = check_name(base)
            target = path_for(name, root)
        except Refused as refusal:
            entry["reason"] = refusal.message
            continue
        entry["name"] = name
        if name.casefold() in seen:
            entry["reason"] = "Another file of this upload has that name."
            continue
        seen.add(name.casefold())
        if len(data or b"") > MAX_FILE_BYTES:
            entry["reason"] = "That file is more than 2 MB; put it in the folder by hand."
            continue
        if target.exists() or name in held:
            if not replace:
                entry["result"] = "exists"
                entry["reason"] = "A wildcard of that name is there already."
                continue
            entry["result"] = "replaced"
        else:
            entry["result"] = "added"
        writes.append((target, bytes(data or b""), entry))
    if writes:
        root.mkdir(parents=True, exist_ok=True)
    for target, data, entry in writes:
        try:
            _write_bytes(target, data)
        except OSError:
            entry["result"] = "refused"
            entry["reason"] = "That file could not be written."
    mc_wildcards.refresh()
    tally = Counter(entry["result"] for entry in results)
    logger.info("Model Chain: wildcard files uploaded: %d added, %d replaced, %d already "
                "there, %d refused", tally["added"], tally["replaced"], tally["exists"],
                tally["refused"])
    return {"ok": True, "files": results, "added": tally["added"],
            "replaced": tally["replaced"], "exists": tally["exists"],
            "refused": tally["refused"]}


def refresh(root=None) -> dict:
    """Forget every file the engine has read, and list the folder again."""
    mc_wildcards.refresh()
    answer = listing(root)
    logger.info("Model Chain: the wildcard files were read again (%d files)", answer["count"])
    return answer


def try_out(payload, root=None) -> dict:
    """What a prompt draws for a few pictures: picture ``i`` from ``seed + i``, the
    way a batch's pictures are seeded. ``template`` is the prompt; a ``name`` alone
    tries ``__name__``. A seed that is missing or -1 is drawn, as Forge draws one."""
    root = _root(root)
    if not isinstance(payload, Mapping):
        raise Refused(400, "That is not something to try.", "request")
    template = payload.get("template")
    if not (isinstance(template, str) and template.strip()):
        name = payload.get("name")
        if isinstance(name, str) and name.strip():
            template = f"{mc_wildcards.WRAP}{name.strip()}{mc_wildcards.WRAP}"
        else:
            raise Refused(400, "Type a prompt with a __wildcard__ in it, or open a file.",
                          "request")
    if len(template) > MAX_TEMPLATE:
        raise Refused(413, "That prompt is too long to try.", "large")
    try:
        count = int(payload.get("count") or 1)
    except (TypeError, ValueError):
        raise Refused(400, "How many pictures is a number from 1 to 10.", "request")
    count = max(1, min(MAX_TRY, count))
    seed = payload.get("seed")
    if seed in (None, ""):
        seed = -1
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        raise Refused(400, "A seed is a whole number; leave it empty for a random one.",
                      "request")
    if seed == -1:
        seed = int(random.randrange(4294967294))
    library = mc_wildcards.Library(root)
    seeds = [seed + index for index in range(count)]
    texts = library.fill([template] * count, seeds)
    names = list(dict.fromkeys(mc_wildcards.names_in(template)))
    missing = [name for name in names if not library.values(name)]
    return {"ok": True, "seed": seed, "template": template,
            "pictures": [{"seed": s, "text": t} for s, t in zip(seeds, texts)],
            "names": names, "missing": missing}


# --------------------------------------------------------------------------- #
# Dynamic Prompts
# --------------------------------------------------------------------------- #


def _dynamic_prompts_extensions(active: bool) -> list:
    """The sd-dynamic-prompts extensions Forge knows: the enabled ones, or every one."""
    try:
        from modules import extensions  # type: ignore
    except Exception:
        return []
    try:
        found = extensions.active() if active else list(getattr(extensions, "extensions", None) or [])
    except Exception:
        return []
    return [ext for ext in found if DYNAMIC_PROMPTS in str(getattr(ext, "name", "")).lower()]


def _extensions_folder():
    try:
        from modules import paths_internal  # type: ignore

        found = getattr(paths_internal, "extensions_dir", None)
        return Path(found) if found else None
    except Exception:
        return None


def dynamic_prompts_folder(opts=None):
    """Where Dynamic Prompts kept its wildcards, as it found them: its own setting's
    folder when one is stored, else the ``wildcards`` folder of the extension (enabled
    or not), else that of ``sd-dynamic-prompts`` in Forge's extensions folder. None
    when none of those is a folder."""
    opts = opts if opts is not None else _opts()
    candidates = []
    named = None
    try:
        named = getattr(opts, "wildcard_dir", None)
        if not named:
            data = getattr(opts, "data", None)
            named = data.get("wildcard_dir") if isinstance(data, dict) else None
    except Exception:
        named = None
    if isinstance(named, str) and named.strip():
        path = Path(os.path.expanduser(named.strip()))
        if not path.is_absolute():
            path = mc_gallery_quadrant.data_directory() / path
        candidates.append(path)
    for ext in _dynamic_prompts_extensions(active=False):
        where = getattr(ext, "path", None)
        if where:
            candidates.append(Path(where) / "wildcards")
    base = _extensions_folder()
    if base is not None:
        candidates.append(base / "sd-dynamic-prompts" / "wildcards")
    for candidate in candidates:
        try:
            if candidate.is_dir():
                return candidate
        except OSError:
            continue
    return None


_NOT_READ = (".json", ".yaml", ".yml")
"""Dynamic Prompts' structured wildcard files, which this engine does not read."""


def import_dynamic_prompts(root=None, source=None) -> dict:
    """Copy every wildcard file of Dynamic Prompts' folder into this one, keeping its
    folders and its name exactly (so the prompts that called it call it here), never
    over a file this folder holds. ``same`` counts the ones already here byte for
    byte, ``different`` the ones left because another file of that name is here, and
    ``others`` Dynamic Prompts' JSON and YAML files, which are not read here."""
    root = _root(root)
    source = Path(source) if source is not None else dynamic_prompts_folder()
    answer = {"ok": True, "found": False, "same_folder": False, "copied": 0, "same": 0,
              "different": 0, "failed": 0, "others": 0}
    if source is None or not source.is_dir():
        logger.info("Model Chain: no Dynamic Prompts wildcards folder was found to import from")
        return answer
    answer["found"] = True
    try:
        if os.path.realpath(str(source)) == os.path.realpath(str(root)):
            answer["same_folder"] = True
            return answer
    except OSError:
        pass
    theirs = mc_wildcards.tree(source)
    for name, path in sorted(theirs.items()):
        parts = name.split("/")
        target = root.joinpath(*parts[:-1], parts[-1] + mc_wildcards.SUFFIX)
        try:
            _inside(target, root)
        except Refused:
            answer["failed"] += 1
            continue
        try:
            if target.exists():
                if target.is_file() and filecmp.cmp(str(path), str(target), shallow=False):
                    answer["same"] += 1
                else:
                    answer["different"] += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(path), str(target))
            answer["copied"] += 1
        except OSError:
            answer["failed"] += 1
    for dirname, dirnames, filenames in os.walk(source, followlinks=True):
        dirnames[:] = [entry for entry in dirnames if not entry.startswith(".")]
        answer["others"] += sum(1 for entry in filenames
                                if os.path.splitext(entry)[1].lower() in _NOT_READ)
    mc_wildcards.refresh()
    logger.info("Model Chain: wildcards imported from Dynamic Prompts: %d copied, %d already "
                "here, %d left (another file of that name is here), %d not copied, %d JSON "
                "or YAML files not read", answer["copied"], answer["same"],
                answer["different"], answer["failed"], answer["others"])
    return answer


def dynamic_prompts_active() -> bool:
    """Whether the sd-dynamic-prompts extension is enabled in this WebUI."""
    return bool(_dynamic_prompts_extensions(active=True))


def note_dynamic_prompts(_demo=None, _app=None, opts=None) -> bool:
    """One line at the start when Dynamic Prompts is enabled as well as this filling:
    both fill ``__name__``, and a batch then draws what neither would alone."""
    try:
        if not enabled(opts if opts is not None else _opts()):
            return False
        if not dynamic_prompts_active():
            return False
        logger.warning("Model Chain: the Dynamic Prompts extension is enabled as well, and "
                       "both fill __wildcards__, so a batch may not draw what either would "
                       "alone. Turn one of them off: Dynamic Prompts in the Extensions tab, "
                       "or Settings → Model Chain: Wildcards")
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# The routes
# --------------------------------------------------------------------------- #


ROUTES = {
    "list": PREFIX + "/list",
    "file": PREFIX + "/file",
    "write": PREFIX + "/write",
    "upload": PREFIX + "/upload",
    "delete": PREFIX + "/delete",
    "rename": PREFIX + "/rename",
    "refresh": PREFIX + "/refresh",
    "import": PREFIX + "/import",
    "try": PREFIX + "/try",
}


def _refused(reason: str) -> None:
    """A refusal the page draws in amber, in the log as well, once
    (:func:`mc_log_shown.shown`). Its sentence names no file."""
    mc_log_shown.shown(reason, "warn", where="the wildcards manager")


def handle(operation, headers: Mapping | None = None, *, check_origin: bool = True,
           **kwargs) -> tuple:
    """``(status, body)`` for one request, every refusal a sentence and nothing
    raised: what each route answers with."""
    if check_origin and not mc_gallery_quadrant.same_origin(headers or {}):
        reason = "That request did not come from this WebUI."
        _refused(reason)
        return 403, {"ok": False, "error": reason, "code": "origin"}
    try:
        return 200, operation(**kwargs)
    except Refused as refusal:
        _refused(refusal.message)
        return refusal.status, {"ok": False, "error": refusal.message, "code": refusal.code}
    except Exception as error:
        # The kind of failure and the system's words for it (Permission denied),
        # never its message, which can carry a file's name.
        said = getattr(error, "strerror", None)
        logger.warning("Model Chain: the wildcards manager could not do that (%s%s)",
                       type(error).__name__, f": {said}" if said else "")
        return 500, {"ok": False, "error": "That did not work; the log says why.",
                     "code": "failed"}


def _respond(status: int, body: dict):
    return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})


def _flag(value) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def wildcards_list(request: Request):  # type: ignore[valid-type]
    return _respond(*handle(listing, check_origin=False))


def wildcards_file(request: Request):  # type: ignore[valid-type]
    return _respond(*handle(read, check_origin=False,
                            name=request.query_params.get("name", "")))


def wildcards_write(request: Request, payload: dict | None = None):  # type: ignore[valid-type]
    return _respond(*handle(write, request.headers, payload=payload))


def wildcards_delete(request: Request, payload: dict | None = None):  # type: ignore[valid-type]
    return _respond(*handle(delete, request.headers, payload=payload))


def wildcards_rename(request: Request, payload: dict | None = None):  # type: ignore[valid-type]
    return _respond(*handle(rename, request.headers, payload=payload))


def wildcards_refresh(request: Request):  # type: ignore[valid-type]
    return _respond(*handle(refresh, request.headers))


def wildcards_import(request: Request):  # type: ignore[valid-type]
    return _respond(*handle(import_dynamic_prompts, request.headers))


def wildcards_try(request: Request, payload: dict | None = None):  # type: ignore[valid-type]
    return _respond(*handle(try_out, request.headers, payload=payload))


def _read_upload(upload) -> tuple:
    """``(file name, bytes)`` of one uploaded file, read no further than a byte past
    the most a file may hold, so a file far too large is refused unread."""
    data = upload.file.read(MAX_FILE_BYTES + 1)
    return str(getattr(upload, "filename", "") or ""), data


def _upload_route():
    """The upload's handler, made only where FastAPI's ``File`` and ``Form`` are."""

    def wildcards_upload(request: Request,  # type: ignore[valid-type]
                         files: list[UploadFile] | None = File(None),  # type: ignore[valid-type]
                         replace: str = Form("")):
        sent = [_read_upload(entry) for entry in (files or [])]
        return _respond(*handle(upload, request.headers, files=sent, replace=_flag(replace)))

    return wildcards_upload


def routes() -> list:
    """``(path, methods, handler)`` for every route there is FastAPI for."""
    found = [
        (ROUTES["list"], ["GET"], wildcards_list),
        (ROUTES["file"], ["GET"], wildcards_file),
        (ROUTES["write"], ["POST"], wildcards_write),
        (ROUTES["delete"], ["POST"], wildcards_delete),
        (ROUTES["rename"], ["POST"], wildcards_rename),
        (ROUTES["refresh"], ["POST"], wildcards_refresh),
        (ROUTES["import"], ["POST"], wildcards_import),
        (ROUTES["try"], ["POST"], wildcards_try),
    ]
    if File is not None and Form is not None and UploadFile is not None:
        found.append((ROUTES["upload"], ["POST"], _upload_route()))
    return found


def install(_demo=None, app=None) -> bool:
    """Register the routes on the WebUI's FastAPI app. Never fatal, and idempotent: a
    UI reload calls it again. A route FastAPI will not take (the upload, without
    python-multipart) is left out and the rest go in."""
    if app is None or not hasattr(app, "add_api_route"):
        return False
    if Request is None or JSONResponse is None:
        logger.debug("Model Chain: the wildcards manager has no FastAPI to register its routes on")
        return False
    present = {getattr(existing, "path", None) for existing in getattr(app, "routes", [])}
    for path, methods, handler in routes():
        if path in present:
            continue
        try:
            app.add_api_route(path, handler, methods=methods)
        except Exception:
            logger.debug("Model Chain: a wildcards route could not be registered",
                         exc_info=True)
    return True
