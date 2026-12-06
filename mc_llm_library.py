"""The model library: the folders LLM Studio keeps its models in, and moving them.

Asked for on 2026-12-06: any number of model folders, one of them the default
for downloads, LLM Studio looking in every one of them, and models moved
between drives -- copied, checked, pointed at, and only then deleted. The
models folder LLM Studio has always scanned (:func:`mc_llm_paths.models_root`)
is *today's folder*: on the list for as long as it exists, and where every
model somebody has today keeps working where it is.

**A folder and its home.** A catalogue bundle lives directly in its folder, as
``<folder>/<id>/`` -- except in today's folder, where bundles have always lived
one level down (:func:`mc_llm_paths.managed_models_root`) and stay there.
:func:`home_of` says which. A download stages in its home and a move copies
into it, so the last step of either is a rename on one drive.

**Identity by content.** A bundle is what its ``installed.json`` says it is,
wherever it is (:func:`mc_llm_managed_models.identify_path`); a file of
somebody's own is the file it is. :func:`key_of` is the one answer, and what
anything kept per model is keyed by.

**Moves.** Copied into ``.moving`` on the drive moved to, every byte checked,
renamed into place, LLM Studio pointed at the copy -- a server running from the
original started again from the copy through the caller's ``restart`` -- and
only then the original deleted. A journal beside the copy says how far a move
got, so :func:`recover`, called at start-up, finishes or undoes one a restart
of the computer cut short: the original stays until LLM Studio names the copy,
and a half-made copy goes.

Nothing here logs a path, or the name of a file somebody chose.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib
import json
import logging
import os
import re
import shutil
import string
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mc_llm_managed_models as managed
import mc_llm_paths

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

VERSION = 1
"""The shape of ``library.json``."""

JOURNAL_VERSION = 1

TODAY_LABEL = "Today's folder"
SUGGESTED_DIRNAME = "Models"

MODELS_TTL_SECONDS = 30.0
"""How long :func:`models` answers from what it last found. Anything this module
changes on disk forgets it at once; this only bounds how long a file somebody
put in a folder by hand takes to appear."""

DELETE_RETRY_DELAYS = (0.25, 0.5, 1.0, 2.0)
"""The waits between tries at deleting a file a program still holds. Windows
refuses to delete an open file, and a server let go of a moment ago can take a
moment to close it."""

SMALL_CARD_SHARE = 0.9
"""How much of a card smaller than every card the catalogue recommends for a
model may hold, when :func:`recommended_tier` looks for the largest tier that
fits it."""

_GIB = 1024**3

Step = managed.Step
WAITING = managed.WAITING
RUNNING = managed.RUNNING
DONE = managed.DONE
FAILED = managed.FAILED
CANCELLED = managed.CANCELLED
LINKED = managed.LINKED
COPIED = managed.COPIED
LEFT = managed.LEFT

_SHARD = re.compile(r"^(?P<stem>.+?)-(?P<part>\d{5})-of-(?P<total>\d{5})$")
_LETTER = re.compile(r"^([A-Za-z]):")


# --------------------------------------------------------------------------- #
# Errors and records
# --------------------------------------------------------------------------- #


class LibraryError(RuntimeError):
    """Something that cannot be done, as a plain sentence for the screen.

    The sentence may name a folder -- it is shown to the person who chose it --
    and is never written to a log line.
    """


class Cancelled(LibraryError):
    """Stop was pressed. What was half made is gone and nothing else changed."""


@dataclass(frozen=True)
class Folder:
    """One model folder, as the Setup panel draws it."""

    path: Path
    label: str
    is_default: bool
    """The folder downloads go to."""
    is_today: bool
    """:func:`mc_llm_paths.models_root`, the folder LLM Studio has always scanned."""
    exists: bool
    writable: bool
    free_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class Drive:
    name: str
    path: Path
    free_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class LibraryModel:
    """One model in one of the folders."""

    key: str
    """``managed:<id>`` for a catalogue model, ``file:<its first file>`` otherwise."""
    label: str
    managed_id: str
    group: str
    tier: str
    folder: Path
    path: Path
    """The file llama.cpp is pointed at: the model, or a split model's first part."""
    files: tuple[Path, ...]
    projector: Path | None
    size_bytes: int
    """What it takes on disk. A file it shares with a model listed before it --
    a shared table, or a projector -- through a hard link is counted once."""


@dataclass(frozen=True)
class Tier:
    managed_id: str
    tier: str
    device_bytes: int
    """What goes on a device: the model's first part and the projector."""
    download_bytes: int
    shared_bytes: int
    installed: LibraryModel | None


@dataclass(frozen=True)
class ModelGroup:
    group: str
    label: str
    vision: bool
    tiers: tuple[Tier, ...]
    """Smallest on a device first."""


@dataclass(frozen=True)
class Target:
    """One folder a catalogue model could be downloaded into, and what that costs."""

    folder: Folder
    cost_bytes: int
    """What the download adds to that drive. A file already on the drive is
    linked rather than written again, so it costs nothing."""
    reuses_shared: bool
    fits: bool
    reason: str
    """Why it does not fit, as a sentence; empty when it does."""


# --------------------------------------------------------------------------- #
# The list of folders
# --------------------------------------------------------------------------- #


_lock = threading.RLock()
_document_cache: tuple | None = None
"""``(stamp, document)`` of ``library.json`` as last read."""


def _empty() -> dict:
    return {"folders": [], "default": None}


def _read() -> dict:
    """The saved list of folders, read again only when the file has changed."""
    global _document_cache
    path = mc_llm_paths.library_file()
    try:
        stat = path.stat()
        stamp = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        stamp = (str(path), None, None)
    with _lock:
        if _document_cache is not None and _document_cache[0] == stamp:
            return _copied(_document_cache[1])
        document = _parsed(path) if stamp[1] is not None else _empty()
        _document_cache = (stamp, document)
        return _copied(document)


def _parsed(path: Path) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Model Chain: the list of model folders could not be read; LLM Studio "
                       "looks in today's folder until the list is saved again")
        return _empty()
    if not isinstance(raw, dict):
        return _empty()
    folders: list[str] = []
    for value in raw.get("folders") or ():
        if not isinstance(value, str) or not value.strip() or not Path(value).is_absolute():
            continue
        if not any(_same(value, other) for other in folders):
            folders.append(value)
    chosen = raw.get("default")
    default = None
    if isinstance(chosen, dict):
        if chosen.get("kind") == "today":
            default = {"kind": "today"}
        elif chosen.get("kind") == "folder" and isinstance(chosen.get("path"), str):
            default = {"kind": "folder", "path": chosen["path"]}
    return {"folders": folders, "default": default}


def _copied(document: dict) -> dict:
    default = document.get("default")
    return {"folders": list(document.get("folders") or ()),
            "default": dict(default) if isinstance(default, dict) else None}


def _write(document: dict) -> None:
    global _document_cache
    from prompt_master.core.config import atomic_write_json

    payload = {"version": VERSION, "folders": list(document["folders"])}
    if document.get("default"):
        payload["default"] = document["default"]
    try:
        atomic_write_json(mc_llm_paths.library_file(), payload)
    except OSError as exc:
        raise LibraryError(f"The list of model folders could not be saved "
                           f"({_reason(exc)}).") from None
    finally:
        with _lock:
            _document_cache = None
        _changed()


def _key(path) -> str:
    return managed._path_key(path)


def _same(first, second) -> bool:
    return _key(first) == _key(second)


def _inside(path, folder) -> bool:
    """Whether ``path`` is ``folder`` or anything below it."""
    child, parent = _key(path), _key(folder)
    if child == parent:
        return True
    return child.startswith(parent.rstrip("\\/") + os.sep)


def _today() -> Path:
    return Path(mc_llm_paths.models_root())


def _reason(exc: BaseException) -> str:
    return str(getattr(exc, "strerror", "") or "") or type(exc).__name__


def _clean(path) -> Path:
    """A folder somebody chose, as a whole path. Raises :class:`LibraryError`."""
    if isinstance(path, Folder):
        path = path.path
    if isinstance(path, Path):
        value = path.expanduser()
    else:
        import mc_llm_files

        value = mc_llm_files.to_path(path)
    if value is None or not str(value).strip():
        raise LibraryError("Choose a folder first.")
    if not value.is_absolute():
        raise LibraryError(f"{value} is not a whole path. Choose the folder from its drive "
                           f"down.")
    try:
        return value.resolve()
    except (OSError, RuntimeError):
        return Path(os.path.abspath(value))


def _default_of(document: dict) -> Path | None:
    chosen = document.get("default")
    if not isinstance(chosen, dict):
        return None
    if chosen.get("kind") == "today":
        return _today()
    path = chosen.get("path")
    if chosen.get("kind") == "folder" and path:
        if _same(path, _today()):
            return _today()
        for listed in document["folders"]:
            if _same(listed, path):
                return Path(listed)
    return None


def _default_entry(path: Path) -> dict:
    if _same(path, _today()):
        return {"kind": "today"}
    return {"kind": "folder", "path": str(path)}


def _places(document: dict | None = None) -> list[tuple[Path, bool, bool]]:
    """``(folder, is_today, is_default)`` in the order they are shown.

    The default first, then today's folder, then the rest as they were added.
    Cheap: one stat of the list's file and one of today's folder.
    """
    document = _read() if document is None else document
    today = _today()
    default = _default_of(document)
    rows: list[tuple[Path, bool, bool]] = []

    def add(path) -> None:
        path = Path(path)
        if any(_same(path, row[0]) for row in rows):
            return
        rows.append((path, _same(path, today), default is not None and _same(path, default)))

    if default is not None:
        add(default)
    if today.is_dir() or (default is not None and _same(default, today)):
        add(today)
    for listed in document["folders"]:
        add(listed)
    return rows


def _usage(path) -> tuple[int, int]:
    try:
        usage = shutil.disk_usage(managed._existing_ancestor(path))
    except OSError:
        return 0, 0
    return int(usage.free), int(usage.total)


def _writable(path: Path) -> bool:
    probe = path if path.is_dir() else managed._existing_ancestor(path)
    return probe.is_dir() and os.access(probe, os.W_OK)


def _folder(path: Path, is_today: bool, is_default: bool) -> Folder:
    free, total = _usage(path)
    return Folder(path=path, label=TODAY_LABEL if is_today else str(path),
                  is_default=is_default, is_today=is_today, exists=path.is_dir(),
                  writable=_writable(path), free_bytes=free, total_bytes=total)


def folders() -> list[Folder]:
    """Every model folder: the default for downloads first, then today's, then the rest."""
    return [_folder(path, today, default) for path, today, default in _places()]


def designated() -> bool:
    """Whether somebody has chosen where downloads go. Until then a download asks."""
    return _default_of(_read()) is not None


def default_folder() -> Folder | None:
    """The folder downloads go to, or ``None`` until one has been chosen.

    Cheap enough for a status line: it reads the list and asks the drive for
    its free space, and writes nothing.
    """
    for path, today, default in _places():
        if default:
            return _folder(path, today, True)
    return None


def _found(path: Path) -> Folder:
    for place, today, default in _places():
        if _same(place, path):
            return _folder(place, today, default)
    return _folder(Path(path), _same(path, _today()), False)


def _known(folder: Path, document: dict) -> Path | None:
    if _same(folder, _today()):
        return _today()
    for listed in document["folders"]:
        if _same(listed, folder):
            return Path(listed)
    return None


def add_folder(path, make_default: bool = False) -> Folder:
    """Add ``path`` to the model folders, making it if it is not there yet.

    Refused, with a sentence: a file, a folder inside another model folder or
    holding one (its models would be found twice), a folder of this extension's
    own, and a folder nothing can be written to -- found by writing a file
    there and taking it away again, because a permission bit does not say what
    a network share or an antivirus will allow.
    """
    folder = _clean(path)
    if folder.exists() and not folder.is_dir():
        raise LibraryError(f"{folder} is a file. Choose a folder to keep models in, or name a "
                           f"new one.")
    with _lock:
        document = _read()
        known = _known(folder, document)
        added = known is None
        if added:
            _refuse_overlap(folder, document)
            known = folder
        if added or not known.is_dir():
            _make(known)
        if added:
            document["folders"].append(str(known))
        if make_default:
            document["default"] = _default_entry(known)
        if added or make_default:
            _write(document)
    if added:
        logger.info("Model Chain: a model folder was added%s",
                    " and made the default for downloads" if make_default else "")
    elif make_default:
        logger.info("Model Chain: the default folder for downloads was changed")
    return _found(known)


def _refuse_overlap(folder: Path, document: dict) -> None:
    for other in (_today(), *(Path(listed) for listed in document["folders"])):
        if _inside(folder, other):
            raise LibraryError(f"{folder} is inside {other}, which is already a model folder: "
                               f"its models are listed from there.")
        if _inside(other, folder):
            raise LibraryError(f"{folder} holds {other}, which is already a model folder. "
                               f"Choose a folder beside it instead.")
    if (_inside(folder, mc_llm_paths.managed_models_root())
            or any(part in mc_llm_paths.PRIVATE_DIRNAMES for part in folder.parts)):
        raise LibraryError(f"{folder} is where this extension keeps files of its own. Choose "
                           f"another folder.")


def _make(folder: Path) -> None:
    """Make ``folder`` and prove a file can be written there."""
    created = not folder.exists()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LibraryError(f"{folder} could not be made ({_reason(exc)}).") from None
    probe = folder / f".model-chain-probe-{os.getpid()}-{threading.get_ident()}"
    try:
        with open(probe, "wb") as handle:
            handle.write(b"model chain")
        probe.unlink()
    except OSError as exc:
        with contextlib.suppress(OSError):
            probe.unlink()
        if created:
            with contextlib.suppress(OSError):
                folder.rmdir()
        raise LibraryError(f"Nothing can be written to {folder} ({_reason(exc)}). Choose a "
                           f"folder this WebUI can write to.") from None


def remove_folder(path) -> None:
    """Stop looking in ``path``. Nothing in it is deleted.

    Refused for today's folder, which is where LLM Studio has always looked,
    and for the folder holding a model LLM Studio is set to use, which would
    leave it running something its own list no longer shows.
    """
    folder = _clean(path)
    with _lock:
        document = _read()
        if _same(folder, _today()):
            raise LibraryError("Today's folder is where LLM Studio has always looked for "
                               "models, so it stays on the list.")
        index = next((number for number, listed in enumerate(document["folders"])
                      if _same(listed, folder)), None)
        if index is None:
            raise LibraryError(f"{folder} is not one of the model folders.")
        listed = Path(document["folders"][index])
        if any(_inside(used, listed) for used in _in_use()):
            raise LibraryError(f"{listed} holds the model LLM Studio is set to use. Choose "
                               f"another model, or move this one, before taking the folder "
                               f"off the list.")
        del document["folders"][index]
        chosen = document.get("default")
        if (isinstance(chosen, dict) and chosen.get("kind") == "folder"
                and _same(chosen.get("path") or "", listed)):
            document["default"] = None
        _write(document)
    logger.info("Model Chain: a model folder was taken off the list; nothing in it was "
                "deleted")


def set_default(path) -> Folder:
    """Make ``path`` -- one of the folders -- the one downloads go to."""
    folder = _clean(path)
    with _lock:
        document = _read()
        known = _known(folder, document)
        if known is None:
            raise LibraryError(f"{folder} is not one of the model folders. Add it first.")
        document["default"] = _default_entry(known)
        _write(document)
    logger.info("Model Chain: the default folder for downloads was changed")
    return _found(known)


def _windows() -> bool:
    return os.name == "nt"


def _letter_exists(letter: str) -> bool:
    return os.path.exists(f"{letter}:\\")


def drives() -> list[Drive]:
    """The drives a folder could be made on: every drive letter there is on
    Windows; elsewhere the root and the drive the home folder is on."""
    found: list[Drive] = []
    if _windows():
        for letter in string.ascii_uppercase:
            if not _letter_exists(letter):
                continue
            root = Path(f"{letter}:\\")
            free, total = _usage(root)
            found.append(Drive(name=f"{letter}:", path=root, free_bytes=free,
                               total_bytes=total))
        return found
    roots = [Path("/")]
    home = _mount_of(Path.home())
    if home is not None and not _same(home, roots[0]):
        roots.append(home)
    for root in roots:
        free, total = _usage(root)
        found.append(Drive(name=str(root), path=root, free_bytes=free, total_bytes=total))
    return found


def _mount_of(path) -> Path | None:
    try:
        current = Path(path).resolve()
    except (OSError, RuntimeError):
        return None
    while not os.path.ismount(current) and current.parent != current:
        current = current.parent
    return current


def suggested_folder(drive) -> Path:
    """Where a model folder on ``drive`` would go: ``D:\\Models``, or ``~/Models``."""
    root = drive.path if isinstance(drive, Drive) else Path(str(drive))
    if _windows():
        letter = _LETTER.match(str(root))
        if letter:
            return Path(f"{letter.group(1).upper()}:\\{SUGGESTED_DIRNAME}")
        return root / SUGGESTED_DIRNAME
    home = Path.home()
    if _same(_mount_of(home) or home, root):
        return home / SUGGESTED_DIRNAME
    return root / SUGGESTED_DIRNAME


# --------------------------------------------------------------------------- #
# Where bundles live, and where to look
# --------------------------------------------------------------------------- #


def home_of(folder) -> Path:
    """Where ``folder``'s catalogue bundles live: today's in its ``managed`` folder,
    as they always have; every other folder's in the folder itself."""
    folder = Path(folder)
    legacy = mc_llm_paths.managed_models_root()
    if _same(folder, _today()) and _inside(legacy, folder):
        return legacy
    return folder


def homes() -> list[Path]:
    """Every folder's home, in the folders' order. Asked by the catalogue's own
    lookups, so it stats nothing it does not have to."""
    found: list[Path] = []
    for path, _today_, _default in _places():
        home = home_of(path)
        if not any(_same(home, other) for other in found):
            found.append(home)
    return found


def default_home() -> Path:
    """Where a download nobody chose a folder for goes: the default folder's
    home, or -- until one is chosen -- where every download has always gone."""
    default = _default_of(_read())
    return home_of(default) if default is not None else mc_llm_paths.managed_models_root()


def walk_roots() -> list[Path]:
    """The folders to scan for models, in order: every folder there is, and
    today's catalogue folder when it is not inside any of them."""
    roots = [path for path, _today_, _default in _places() if path.is_dir()]
    legacy = mc_llm_paths.managed_models_root()
    if legacy.is_dir() and not any(_inside(legacy, root) for root in roots):
        roots.append(legacy)
    return roots


def is_library_folder(path) -> bool:
    """Whether ``path`` is one of the model folders (today's whether or not it exists)."""
    if not path:
        return False
    try:
        return _same(path, _today()) or any(_same(path, place) for place, _t, _d in _places())
    except Exception:
        logger.debug("Model Chain: could not read the model folders", exc_info=True)
        return False


def folder_of(path) -> Path:
    """The model folder ``path`` is in: what a step names as "already in D:\\Models"."""
    for place, _today_, _default in _places():
        if _inside(path, place):
            return place
    legacy = mc_llm_paths.managed_models_root()
    if _inside(path, legacy):
        return _today() if _inside(legacy, _today()) else legacy
    path = Path(path)
    return path if path.is_dir() else path.parent


# --------------------------------------------------------------------------- #
# What is in them
# --------------------------------------------------------------------------- #


_models_lock = threading.Lock()
_models_cache: tuple | None = None
_generation = 0


def _changed() -> None:
    """Forget what :func:`models` found: something here has just changed it."""
    global _generation, _models_cache
    with _models_lock:
        _generation += 1
        _models_cache = None


def models(refresh: bool = False) -> list[LibraryModel]:
    """Every model in every folder: catalogue bundles, and files of somebody's own.

    One entry for each catalogue model -- the copy LLM Studio would run, when
    a second exists -- and one for each file of somebody's own, by the walk
    LLM Studio's chooser uses. A bundle missing part of its model is not
    listed: nothing could run it.
    """
    global _models_cache
    with _models_lock:
        cached, generation = _models_cache, _generation
    if (not refresh and cached is not None
            and time.monotonic() - cached[0] < MODELS_TTL_SECONDS):
        return list(cached[1])
    found = _scan()
    with _models_lock:
        if _generation == generation:
            _models_cache = (time.monotonic(), tuple(found))
    return found


def _scan() -> list[LibraryModel]:
    import mc_llm_files

    order = {_key(place): index for index, (place, _t, _d) in enumerate(_places())}
    roots: list[Path] = []
    for home in managed._homes():
        roots.extend(_children(home))
    found, _truncated = mc_llm_files.walk(walk_roots())
    files: list[Path] = []
    for path in found:
        bundle = managed._bundle_of(path)
        if bundle is not None:
            roots.append(bundle.root)
        else:
            files.append(path)

    identifiers: list[str] = []
    for root in roots:
        bundle = managed._read_bundle(root)
        if bundle is not None and bundle.identifier not in identifiers:
            identifiers.append(bundle.identifier)
    listed: list[LibraryModel] = []
    for identifier in identifiers:
        best = managed.installed(identifier)
        if best is not None:
            listed.append(_from_bundle(best))
    recorded = _recorded()
    for path in files:
        listed.append(_from_file(path, recorded))
    listed.sort(key=lambda model: (order.get(_key(model.folder), len(order)),
                                   model.label.casefold(), str(model.path)))
    return _sized(listed)


def _children(home: Path) -> list[Path]:
    try:
        entries = sorted(Path(home).iterdir(), key=lambda entry: entry.name.casefold())
    except OSError:
        return []
    return [entry for entry in entries
            if entry.name not in mc_llm_paths.PRIVATE_DIRNAMES
            and not entry.name.endswith(managed.BUNDLE_SUFFIX) and entry.is_dir()]


def _from_bundle(bundle: managed.Installed) -> LibraryModel:
    try:
        entry = managed.entry(bundle.identifier)
    except managed.ManagedError:
        entry = None
    return LibraryModel(
        key=f"managed:{bundle.identifier}",
        label=entry.label if entry is not None else (bundle.label or bundle.identifier),
        managed_id=bundle.identifier,
        group=entry.group_id if entry is not None else (bundle.group or bundle.identifier),
        tier=entry.tier_name if entry is not None else bundle.tier,
        folder=folder_of(bundle.root),
        path=bundle.model,
        files=bundle.files,
        projector=bundle.mmproj,
        size_bytes=0,
    )


def _from_file(path: Path, recorded) -> LibraryModel:
    """A file of somebody's own, with the rest of it if it is a split model.

    Its projector is the one LLM Studio is set to use with it, when that sits
    beside it: a projector is never inferred from a name.
    """
    parts = _parts(path)
    projector = None
    for model, mmproj in recorded:
        if (mmproj is not None and _same(model, path) and mmproj.is_file()
                and _same(mmproj.parent, path.parent)):
            projector = mmproj
            break
    files = parts if projector is None else (*parts, projector)
    return LibraryModel(key="file:" + _key(path), label=path.name, managed_id="", group="",
                        tier=_describe(path), folder=folder_of(path), path=path, files=files,
                        projector=projector, size_bytes=0)


def _parts(path: Path) -> tuple[Path, ...]:
    found = _SHARD.match(path.stem)
    if found is None or found.group("part") != "00001":
        return (path,)
    parts = [path]
    total = int(found.group("total"))
    for number in range(2, min(total, 99999) + 1):
        part = path.with_name(f"{found.group('stem')}-{number:05d}-of-"
                              f"{found.group('total')}{path.suffix}")
        if part.is_file():
            parts.append(part)
    return tuple(parts)


def _describe(path: Path) -> str:
    try:
        from prompt_master.inference import model_choice

        return model_choice.describe(path)
    except Exception:
        return ""


def _sized(found: list[LibraryModel]) -> list[LibraryModel]:
    """Each model's size on disk, a file it shares by a hard link with one
    listed before it counted there and not again."""
    seen: set = set()
    sized = []
    for model in found:
        total = 0
        for path in model.files:
            try:
                stat = Path(path).stat()
            except OSError:
                continue
            identity = (stat.st_dev, stat.st_ino) if stat.st_ino else ("path", _key(path))
            if identity in seen:
                continue
            seen.add(identity)
            total += stat.st_size
        sized.append(dataclasses.replace(model, size_bytes=total))
    return sized


def _recorded() -> list[tuple[Path, Path | None]]:
    """``(model, projector)`` for the installation and every role, as the setup
    state names them."""
    try:
        state = managed._read_state()
        paths = mc_llm_paths.app_paths()
    except Exception:
        logger.debug("Model Chain: could not read the setup state", exc_info=True)
        return []
    roles = state.get("roles")
    sections = [state, *(roles.values() if isinstance(roles, dict) else ())]
    found = []
    for section in sections:
        if not isinstance(section, dict) or not section.get("model"):
            continue
        try:
            model = paths.locate(str(section["model"]))
        except (OSError, ValueError):
            continue
        projector = None
        if section.get("mmproj"):
            with contextlib.suppress(OSError, ValueError):
                projector = paths.locate(str(section["mmproj"]))
        found.append((model, projector))
    return found


def _in_use() -> list[Path]:
    used: list[Path] = []
    for model, projector in _recorded():
        used.append(model)
        if projector is not None:
            used.append(projector)
    return used


def gguf_choices() -> list[Path]:
    """What LLM Studio's model chooser lists: by its walk's rules, every folder."""
    import mc_llm_files

    found, _truncated = mc_llm_files.walk(walk_roots())
    return list(found)


def key_of(path) -> str:
    """The identity anything kept per model is kept under. Never raises.

    ``managed:<id>`` for a file of a catalogue bundle, wherever the bundle is,
    and ``file:<its first file>`` for a file of somebody's own -- the first
    part of a split model whichever part was named.
    """
    if not path:
        return ""
    try:
        identifier = managed.identify_path(path)
    except Exception:
        identifier = None
    if identifier:
        return f"managed:{identifier}"
    first = Path(path)
    found = _SHARD.match(first.stem)
    if found is not None and found.group("part") != "00001":
        candidate = first.with_name(f"{found.group('stem')}-00001-of-{found.group('total')}"
                                    f"{first.suffix}")
        if candidate.is_file():
            first = candidate
    return "file:" + _key(first)


# --------------------------------------------------------------------------- #
# The catalogue as models and tiers
# --------------------------------------------------------------------------- #


def _catalogue() -> list[managed.ManagedModel]:
    try:
        return managed.catalogue()
    except managed.ManagedError as exc:
        raise LibraryError(str(exc)) from None


def _entry(managed_id: str) -> managed.ManagedModel:
    try:
        return managed.entry(str(managed_id or ""))
    except managed.ManagedError as exc:
        raise LibraryError(str(exc)) from None


def groups() -> list[ModelGroup]:
    """The catalogue as models, each with its tiers, smallest on a device first."""
    entries = _catalogue()
    there = {model.managed_id: model for model in models() if model.managed_id}
    members: dict[str, list[tuple[int, managed.ManagedModel]]] = {}
    for index, entry in enumerate(entries):
        members.setdefault(entry.group_id, []).append((index, entry))
    found = []
    for group, listed in members.items():
        ranked = sorted(listed, key=lambda item: (item[1].device_bytes, item[1].total_bytes,
                                                  item[0]))
        tiers = tuple(Tier(managed_id=entry.identifier, tier=entry.tier_name,
                           device_bytes=entry.device_bytes, download_bytes=entry.total_bytes,
                           shared_bytes=entry.shared_bytes,
                           installed=there.get(entry.identifier))
                      for _index, entry in ranked)
        first = listed[0][1]
        found.append(ModelGroup(group=group, label=first.group_label,
                                vision=any(entry.projector is not None for _i, entry in listed),
                                tiers=tiers))
    return found


def recommended_tier(group: str, *, vram_bytes: int | None = None,
                     system: bool = False) -> str:
    """The tier of ``group`` to offer first on a device, as a catalogue id.

    ``system`` for the Intel GPU and the processor, which use the machine's own
    memory; otherwise the card's ``vram_bytes``. A card at least as large as a
    card the catalogue recommends for gets that tier; a smaller one, the
    largest tier that fits in nine tenths of it, or the smallest there is. A
    model the catalogue recommends nothing for answers its first entry, which
    is what it offered before there were tiers.
    """
    entries = [entry for entry in _catalogue() if entry.group_id == group]
    if not entries:
        raise LibraryError(f"The catalogue has no model called {group!r}.")
    advice = managed.recommendations(group)
    if not advice:
        return entries[0].identifier
    by_tier = {entry.tier_name: entry for entry in entries}
    for_system = [item for item in advice if item.system and item.tier in by_tier]
    smallest = min(entries, key=lambda entry: entry.device_bytes)
    if not system and vram_bytes is not None:
        cards = sorted((item for item in advice if not item.system and item.tier in by_tier),
                       key=lambda item: item.min_vram_gb, reverse=True)
        for item in cards:
            if vram_bytes >= item.min_vram_gb * _GIB:
                return by_tier[item.tier].identifier
        fitting = [entry for entry in entries
                   if entry.device_bytes <= vram_bytes * SMALL_CARD_SHARE]
        if fitting:
            return max(fitting, key=lambda entry: entry.device_bytes).identifier
        return smallest.identifier
    if for_system:
        return by_tier[for_system[0].tier].identifier
    return smallest.identifier


# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #


def _listed(folder) -> Folder:
    path = _clean(folder)
    for place, today, default in _places():
        if _same(place, path):
            return _folder(place, today, default)
    raise LibraryError(f"{path} is not one of the model folders. Add it first.")


def targets(managed_id: str) -> list[Target]:
    """Every folder ``managed_id`` could be downloaded into, the default first."""
    model = _entry(managed_id)
    return [_target(model, folder) for folder in folders()]


def _target(model: managed.ManagedModel, folder: Folder) -> Target:
    try:
        cost, reuses, table = managed.download_cost(model.identifier, home_of(folder.path))
    except managed.ManagedError as exc:
        return Target(folder, 0, False, False, str(exc))
    if cost <= 0:
        return Target(folder, 0, reuses, True, "")
    if not folder.writable:
        reason = (f"{folder.label} cannot be written to." if folder.exists
                  else f"{folder.label} is not there. Is its drive connected?")
        return Target(folder, cost, reuses, False, reason)
    margin = managed.margin_for(cost)
    if folder.total_bytes <= 0 or folder.free_bytes >= cost + margin:
        # A drive that will not say how full it is is not refused here, as the
        # download's own check does not refuse it: the download fails with the
        # drive's own words if there is truly no room.
        return Target(folder, cost, reuses, True, "")
    what = _decimal(cost)
    if table:
        what += f" with its own copy of the {_table_label(model)}"
    reason = (f"Needs {what}, plus {_decimal(margin)} to spare: {folder.label} has "
              f"{_decimal(folder.free_bytes)} free. Not enough room.")
    return Target(folder, cost, reuses, False, reason)


def _table_label(model: managed.ManagedModel) -> str:
    for part in model.shards:
        if part.shared:
            return part.label or "shared table"
    return "shared table"


def _decimal(value: int) -> str:
    return managed._decimal_label(value)


def download(managed_id: str, folder, *, make_default: bool = False, on_status=None,
             on_progress=None, on_step=None, cancel=None) -> LibraryModel:
    """Download ``managed_id`` into ``folder``, one of the model folders.

    One call, as every download this extension makes is: ``on_status`` and
    ``on_progress`` as :func:`mc_llm_managed_models.download` has them, and
    ``cancel`` an event that stops it. ``on_step``, when given, is handed the
    whole list of :class:`Step` each time one changes; nothing has to be done
    with it. Staged on that drive, every file checked against its SHA-256, a
    file already on the drive linked rather than downloaded again, and renamed
    into place. ``make_default`` makes the folder the default for downloads
    first. A model already downloaded is returned where it is.

    Selects nothing and starts nothing. Raises :class:`LibraryError`.
    """
    model = _entry(managed_id)
    chosen = _listed(folder)
    present = any(bundle.complete and bundle.matches(model)
                  for bundle in managed.bundles(model.identifier))
    if not present:
        target = _target(model, chosen)
        if not target.fits:
            raise LibraryError(target.reason or f"{model.label} does not fit in "
                                                 f"{chosen.label}.")
    if make_default:
        set_default(chosen.path)
    try:
        bundle = managed.download(model.identifier, on_status=on_status,
                                  on_progress=on_progress, cancel=cancel,
                                  home=home_of(chosen.path), on_step=on_step)
    except managed.Cancelled as exc:
        raise Cancelled(str(exc)) from None
    except managed.ManagedError as exc:
        raise LibraryError(str(exc)) from None
    finally:
        _changed()
    return _sized([_from_bundle(bundle)])[0]


# --------------------------------------------------------------------------- #
# Moves
# --------------------------------------------------------------------------- #


_move_lock = threading.Lock()
_moving: set[str] = set()
"""The staging directories of moves under way, by :func:`_key`, which
:func:`recover` leaves be."""


@dataclass
class _Plan:
    model: LibraryModel
    target: Folder
    bundle: managed.Installed | None
    sources: list[Path]
    staged: list[Path]
    destinations: list[Path]
    staging: Path
    journal: Path
    placed: list[Path]
    """What a finished copy is, to take away if it must go: the bundle's folder,
    or each file."""
    originals: list[Path]
    """What to delete once the copy is in use, in the order to delete it."""
    mapping: dict
    """Each file LLM Studio could be pointed at, old place to new."""
    expected: dict
    """For a catalogue bundle, each file's recorded SHA-256 by its index."""
    linked: dict
    """A file already in the folder moved to with the same bytes -- a shared
    table, a projector -- by the index it stands for. Linked, not copied."""
    old_home: Path | None = None
    new_home: Path | None = None
    copy_bytes: int = 0


def move(model: LibraryModel, folder, *, restart=None, on_step=None, cancel=None,
         on_status=None, on_progress=None) -> LibraryModel:
    """Move ``model`` into ``folder``: copy, check, point at the copy, then delete.

    The copy goes into ``.moving`` on the drive moved to and is renamed into
    place once every file is checked: a catalogue file against the SHA-256 it
    was downloaded with, a file of somebody's own against the hash of the
    original read while copying. A file the folder already holds with the same
    bytes -- a shared table, a projector -- is linked rather than copied, and
    checked all the same. Then LLM Studio is pointed at the copy
    (:func:`repoint`).

    A server of ours running from the original is started again from the copy
    by ``restart(old_path, new_path)``, the caller's: called once, with the
    file llama.cpp was pointed at and its copy, after the setup state already
    names the copy, and expected to return once no server of ours holds the
    original's files. If it raises, no server of ours may be left running from
    the copy: the move then points LLM Studio back at the original and takes
    the copy away. Without ``restart`` a running model is refused.

    Only then is the original deleted; a file a program still holds is tried a
    few times and then left, said in the step, and deleted at the next start.
    Anything that fails before -- or Stop while the copy is being made -- leaves
    the original as it was and takes the copy away. ``on_status``,
    ``on_progress`` and ``on_step`` are as :func:`download` has them. Raises
    :class:`LibraryError`.
    """
    target = _listed(folder)
    if not _move_lock.acquire(blocking=False):
        raise LibraryError("Another model is being moved. Wait for it to finish, then move "
                           "this one.")
    try:
        with _guarded(model.key, "moved"):
            return _move(model, target, restart, on_step, cancel, on_status, on_progress)
    finally:
        _move_lock.release()


@contextlib.contextmanager
def _guarded(key: str, doing: str):
    try:
        guard = managed._operation(key, doing)
        guard.__enter__()
    except managed.ManagedError as exc:
        raise LibraryError(str(exc)) from None
    try:
        yield
    finally:
        guard.__exit__(None, None, None)


def _move(model: LibraryModel, target: Folder, restart, on_step, cancel, on_status,
          on_progress) -> LibraryModel:
    say = on_status or (lambda _text: None)
    tick = on_progress or (lambda _fraction: None)
    if not target.exists or not target.writable:
        raise LibraryError(f"{target.label} cannot be written to, so nothing can be moved "
                           f"there.")
    plan = _plan(model, target)
    servers = _servers_using(plan.mapping)
    if servers and restart is None:
        raise LibraryError(f"{model.label} is running, and moving it means starting it again "
                           f"from the copy. Unload it first, then move it.")
    _room_for(plan)

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled("The move was stopped. Nothing was changed: the model is where "
                            "it was.")

    steps = managed._Steps(on_step)
    copy_row = steps.add(f"Copy {_decimal(plan.copy_bytes)}")
    check_row = steps.add("Check SHA-256")
    point_row = steps.add(_point_label(servers))
    delete_row = steps.add("Delete the original")
    steps.emit()

    staging_key = _key(plan.staging)
    _moving.add(staging_key)
    try:
        try:
            _journal(plan, "copying")
            say(f"Copying {model.label}…")
            steps.update(copy_row, state=RUNNING, fraction=0.0)
            hashes = _copy(plan, steps, copy_row, tick, check)
            steps.update(copy_row, state=DONE, fraction=1.0)
            say(f"Checking {model.label}…")
            steps.update(check_row, state=RUNNING, fraction=0.0)
            _check(plan, hashes, steps, check_row, tick, check)
            steps.update(check_row, state=DONE, fraction=1.0)
            check()
            # A server started from the original while it was being copied.
            servers = _servers_using(plan.mapping)
            if servers and restart is None:
                raise LibraryError(f"{model.label} was started while it was being copied. "
                                   f"Nothing was moved: unload it, then move it again.")
            steps.update(point_row, label=_point_label(servers))
            # Written before the rename, so a restart of the computer between
            # the two still knows there may be a copy to take away.
            _journal(plan, "placed")
            _place(plan)
        except Cancelled:
            steps.stop(CANCELLED)
            _discard(plan)
            raise
        except BaseException as exc:
            steps.stop(FAILED)
            _discard(plan)
            if isinstance(exc, LibraryError):
                raise
            if isinstance(exc, OSError):
                raise LibraryError(f"{model.label} could not be copied to {target.label} "
                                   f"({_reason(exc)}). Nothing was moved: the model is where "
                                   f"it was.") from None
            raise

        steps.update(point_row, state=RUNNING)
        try:
            if plan.bundle is not None:
                managed._share_tables(plan.placed[0], plan.new_home)
            repoint(plan.mapping)
            if servers:
                say(f"Starting {model.label} again from the copy…")
                old, new = _model_pair(plan)
                restart(old, new)
        except BaseException as exc:
            steps.stop(FAILED)
            failed = (f"{model.label} could not be started again from the copy "
                      f"({_sentence(exc)})" if servers else
                      f"LLM Studio could not be pointed at the copy of {model.label} "
                      f"({_sentence(exc)})")
            if _undo(plan):
                raise LibraryError(f"{failed}. It is still where it was, and the copy was "
                                   f"taken away.") from None
            raise LibraryError(f"{failed}, and could not be pointed back at the original "
                               f"either. Both are kept for now: the move is finished the "
                               f"next time this WebUI starts.") from None
        with contextlib.suppress(LibraryError):
            # Without it the journal still says "placed", which the next start
            # reads the same way, LLM Studio naming the copy.
            _journal(plan, "pointed")
        steps.update(point_row, state=DONE, fraction=1.0)
        tick(0.97)

        steps.update(delete_row, state=RUNNING)
        left = _delete(plan.originals)
        _remove_empty(plan)
        if plan.old_home is not None:
            managed._tidy_shared(plan.old_home)
        if left:
            note = (f"A program still has {len(left)} of the original's files open, so they "
                    f"were left where they were. They are deleted the next time this WebUI "
                    f"starts.")
            steps.update(delete_row, state=LEFT, note=note)
            say(note)
            logger.info("Model Chain: a moved model's original could not be deleted yet; it "
                        "is deleted at the next start")
        else:
            steps.update(delete_row, state=DONE, fraction=1.0)
            with contextlib.suppress(OSError):
                plan.journal.unlink()
            _remove_empty_staging(plan.staging.parent)
    finally:
        _moving.discard(staging_key)
        _changed()
    tick(1.0)
    logger.info("Model Chain: %s was moved to another model folder",
                model.managed_id or "a model of your own")
    return _moved(plan)


def _point_label(servers) -> str:
    return "Restart from the copy" if servers else "Point LLM Studio at the copy"


def _model_pair(plan: _Plan) -> tuple[Path, Path]:
    """The file llama.cpp is pointed at -- a split model's first part -- and its copy."""
    for old, new in plan.mapping.items():
        if _same(old, plan.model.path):
            return old, new
    old = next(iter(plan.mapping))
    return old, plan.mapping[old]


def _sentence(exc: BaseException) -> str:
    text = str(exc).strip()
    return text or type(exc).__name__


def _plan(model: LibraryModel, target: Folder) -> _Plan:
    tag = hashlib.sha256(model.key.encode("utf-8")).hexdigest()[:16]
    if model.managed_id:
        return _plan_bundle(model, target, tag)
    return _plan_files(model, target, tag)


def _plan_bundle(model: LibraryModel, target: Folder, tag: str) -> _Plan:
    bundle = managed._bundle_of(model.path)
    if bundle is None or bundle.identifier != model.managed_id or not bundle.complete:
        raise LibraryError(f"{model.label} is not whole on disk any more, so it cannot be "
                           f"moved. Download it again first.")
    if _same(folder_of(bundle.root), target.path):
        raise LibraryError(f"{model.label} is already in {target.label}.")
    new_home = home_of(target.path)
    try:
        new_root = managed._contained(new_home, bundle.identifier)
    except managed.ManagedError as exc:
        raise LibraryError(str(exc)) from None
    if new_root.exists():
        raise LibraryError(f"{target.label} already has a folder for {model.label} "
                           f"({new_root}). Take it away first, or choose another folder.")
    names = [path.name for path in bundle.files] + [managed.INSTALLED_FILENAME]
    staging = new_home / mc_llm_paths.MOVING_DIRNAME / tag
    expected = {index: str(bundle.hashes[name]) for index, name in enumerate(names)
                if bundle.hashes.get(name)}
    drive = managed._device_of(new_home)
    linked = {}
    for index, sha in expected.items():
        kept = _already_there(new_home, sha, drive)
        if kept is not None:
            linked[index] = kept
    sources = [bundle.root / name for name in names]
    plan = _Plan(
        model=model, target=target, bundle=bundle, sources=sources,
        staged=[staging / name for name in names],
        destinations=[new_root / name for name in names],
        staging=staging, journal=staging.with_name(staging.name + ".json"),
        placed=[new_root],
        # The manifest first, so the original stops being a bundle the moment
        # its deletion starts, whatever a held file leaves behind.
        originals=[bundle.root / managed.INSTALLED_FILENAME,
                   *(bundle.root / name for name in names[:-1])],
        mapping={bundle.root / path.name: new_root / path.name for path in bundle.files},
        expected=expected, linked=linked, old_home=bundle.root.parent, new_home=new_home)
    plan.copy_bytes = sum(max(_size(path), 0) for index, path in enumerate(sources)
                          if index not in linked)
    return plan


def _already_there(home: Path, sha: str, drive) -> Path | None:
    """A file in ``home``, on ``drive``, recorded as exactly ``sha``'s bytes.

    The folder's own copy of a shared table first, then any bundle's file.
    What its record says is checked by hashing the link like every other file.
    """
    if not sha or drive is None:
        return None
    candidates = [home / mc_llm_paths.SHARED_DIRNAME / f"{sha}.gguf"]
    for child in _children(home):
        bundle = managed._read_bundle(child)
        if bundle is not None:
            candidates.extend(bundle.root / name for name, value in bundle.hashes.items()
                              if value == sha)
    for candidate in candidates:
        if candidate.is_file() and managed._device_of(candidate) == drive:
            return candidate
    return None


def _plan_files(model: LibraryModel, target: Folder, tag: str) -> _Plan:
    files = [Path(path) for path in model.files]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise LibraryError(f"{model.label} is not whole on disk any more, so it cannot be "
                           f"moved.")
    old_folder = folder_of(model.path)
    if _same(old_folder, target.path):
        raise LibraryError(f"{model.label} is already in {target.label}.")
    relatives = [_relative(path, old_folder) for path in files]
    destinations = [target.path / relative for relative in relatives]
    for destination in destinations:
        if destination.exists():
            raise LibraryError(f"{target.label} already has a file called {destination.name} "
                               f"there. Take it away first, or choose another folder.")
    staging = target.path / mc_llm_paths.MOVING_DIRNAME / tag
    plan = _Plan(
        model=model, target=target, bundle=None, sources=files,
        staged=[staging / relative for relative in relatives], destinations=destinations,
        staging=staging, journal=staging.with_name(staging.name + ".json"),
        placed=list(destinations), originals=list(files),
        mapping=dict(zip(files, destinations)), expected={}, linked={})
    plan.copy_bytes = sum(max(_size(path), 0) for path in files)
    return plan


def _relative(path: Path, folder: Path) -> Path:
    try:
        relative = Path(os.path.relpath(_resolved(path), _resolved(folder)))
    except ValueError:
        return Path(path.name)
    if relative.parts and relative.parts[0] == os.pardir:
        return Path(path.name)
    return relative


def _resolved(path) -> str:
    try:
        return str(Path(path).resolve())
    except (OSError, RuntimeError):
        return os.path.abspath(str(path))


def _size(path) -> int:
    """A file's size, ``-1`` when it is not there: never the size of a file that is."""
    try:
        return Path(path).stat().st_size
    except OSError:
        return -1


def _room_for(plan: _Plan) -> None:
    need = plan.copy_bytes
    margin = managed.margin_for(need)
    free = managed.free_bytes(plan.target.path)
    if free is None or free >= need + margin:
        return
    raise LibraryError(f"Moving {plan.model.label} needs {_decimal(need)}, plus "
                       f"{_decimal(margin)} to spare: {plan.target.label} has "
                       f"{_decimal(free)} free. Nothing was moved.")


def _runtimes() -> tuple:
    import mc_llm_runtime

    return tuple(mc_llm_runtime.registry.all())


def _servers_using(files) -> list:
    """The running servers of ours whose model or projector is one of ``files``."""
    keys = {_key(path) for path in files}
    try:
        runtimes = _runtimes()
    except Exception:
        logger.debug("Model Chain: could not list the running language models", exc_info=True)
        return []
    found = []
    for runtime in runtimes:
        try:
            if not runtime.running():
                continue
            configuration = runtime.configuration()
        except Exception:
            continue
        for value in (getattr(configuration, "model", None),
                      getattr(configuration, "mmproj", None)):
            if value and _key(value) in keys:
                found.append(runtime)
                break
    return found


def _journal(plan: _Plan, stage: str) -> None:
    """Write down how far the move has got, before the next thing it does."""
    document = {
        "version": JOURNAL_VERSION, "stage": stage, "key": plan.model.key,
        "placed": [str(path) for path in plan.placed],
        "originals": [str(path) for path in plan.originals],
        "original_root": str(plan.bundle.root) if plan.bundle is not None else "",
        "old_home": str(plan.old_home) if plan.old_home is not None else "",
        "new_home": str(plan.new_home) if plan.new_home is not None else "",
        "mapping": [[str(old), str(new)] for old, new in plan.mapping.items()],
    }
    try:
        managed._write_json(plan.journal, document)
    except managed.ManagedError as exc:
        raise LibraryError(f"The move could not be recorded in {plan.target.label} "
                           f"({exc}).") from None


def _copy(plan: _Plan, steps, row: int, tick, check) -> dict:
    """Copy every file into the staging directory. Returns each copied file's
    hash as it was read from the original, by index."""
    shutil.rmtree(plan.staging, ignore_errors=True)
    total = max(plan.copy_bytes, 1)
    done = 0
    hashes: dict[int, str] = {}

    def moved(count: int) -> None:
        nonlocal done
        done += count
        fraction = min(done / total, 1.0)
        steps.update(row, fraction=fraction, quiet=True)
        tick(0.5 * fraction)

    for index, (source, staged) in enumerate(zip(plan.sources, plan.staged)):
        check()
        staged.parent.mkdir(parents=True, exist_ok=True)
        kept = plan.linked.get(index)
        if kept is not None:
            try:
                os.link(kept, staged)
                continue
            except (OSError, AttributeError, NotImplementedError):
                plan.linked.pop(index, None)
        hashes[index] = managed._copy_file(source, staged, moved, check)
    return hashes


def _check(plan: _Plan, hashes: dict, steps, row: int, tick, check) -> None:
    """Read every copied file back and compare it with what it must be."""
    wanted = {}
    for index, path in enumerate(plan.staged):
        expected = plan.expected.get(index) or hashes.get(index)
        if expected and path.name != managed.INSTALLED_FILENAME:
            wanted[index] = expected
    total = max(sum(max(_size(plan.staged[index]), 0) for index in wanted), 1)
    done = 0

    def read(count: int) -> None:
        nonlocal done
        done += count
        fraction = min(done / total, 1.0)
        steps.update(row, fraction=fraction, quiet=True)
        tick(0.5 + 0.45 * fraction)

    for index, expected in wanted.items():
        if _digest(plan.staged[index], read, check) == expected:
            continue
        kept = plan.linked.pop(index, None)
        if kept is not None:
            # What the folder held is not what its record says. Copy the
            # original's instead, check that, and offer that name to nobody.
            plan.staged[index].unlink()
            if kept.parent.name == mc_llm_paths.SHARED_DIRNAME:
                with managed._shared_lock, contextlib.suppress(OSError):
                    kept.unlink()
            hashes[index] = managed._copy_file(plan.sources[index], plan.staged[index],
                                               None, check)
            if _digest(plan.staged[index], None, check) == expected:
                continue
        source_hash = hashes.get(index)
        if plan.bundle is not None and source_hash and source_hash != expected:
            raise LibraryError(f"{plan.model.label}'s files on disk no longer match the hashes "
                               f"they were downloaded with, so it was not moved. Download it "
                               f"again to repair it.")
        raise LibraryError(f"The copy of {plan.model.label} in {plan.target.label} did not "
                           f"read back the same as the original. Nothing was moved: the model "
                           f"is where it was.")


def _digest(path: Path, on_bytes=None, check=None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            if check is not None:
                check()
            block = handle.read(managed.COPY_BLOCK_BYTES)
            if not block:
                break
            digest.update(block)
            if on_bytes is not None:
                on_bytes(len(block))
    return digest.hexdigest()


def _rename(source: Path, destination: Path) -> None:
    """``os.rename``, tried again for a moment while Windows says a file is in use.

    A file written a moment ago can still be open in a virus scanner reading it,
    and Windows renames no directory with an open file in it.
    """
    for delay in (*DELETE_RETRY_DELAYS, None):
        try:
            os.rename(source, destination)
            return
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


def _place(plan: _Plan) -> None:
    """Rename the checked copy into place: one rename for a bundle."""
    if plan.bundle is not None:
        destination = plan.placed[0]
        if destination.exists():
            raise LibraryError(f"{plan.target.label} already has a folder for "
                               f"{plan.model.label}. Nothing was moved.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        _rename(plan.staging, destination)
        return
    done: list[tuple[Path, Path]] = []
    try:
        for staged, destination in zip(plan.staged, plan.destinations):
            if destination.exists():
                raise LibraryError(f"{plan.target.label} already has a file called "
                                   f"{destination.name}. Nothing was moved.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            _rename(staged, destination)
            done.append((staged, destination))
    except BaseException:
        for staged, destination in reversed(done):
            with contextlib.suppress(OSError):
                os.rename(destination, staged)
        raise
    shutil.rmtree(plan.staging, ignore_errors=True)


def _discard(plan: _Plan) -> None:
    """Take a copy that was never put in place away, and its journal."""
    shutil.rmtree(plan.staging, ignore_errors=True)
    with contextlib.suppress(OSError):
        plan.journal.unlink()
    _remove_empty_staging(plan.staging.parent)


def _undo(plan: _Plan) -> bool:
    """Point LLM Studio back at the original and take the copy away.

    ``False`` when LLM Studio could not be pointed back: it then still names
    the copy, so the copy stays, and :func:`recover` finishes the move at the
    next start, the journal still saying ``placed``.
    """
    try:
        repoint({new: old for old, new in plan.mapping.items()})
    except Exception:
        logger.warning("Model Chain: LLM Studio could not be pointed back at a model whose "
                       "move failed; the move is finished at the next start")
        return False
    gone = _take_copy_away(plan.placed, plan.model.key, plan.mapping)
    if plan.new_home is not None:
        managed._tidy_shared(plan.new_home)
    if gone:
        _discard(plan)
    else:
        # Something still holds part of the copy: the next start takes it away.
        shutil.rmtree(plan.staging, ignore_errors=True)
        with contextlib.suppress(LibraryError):
            _journal(plan, "undo")
    return True


def _take_copy_away(placed, key: str, mapping: dict) -> bool:
    """Take away a copy a move made, each part only once it is seen to be the
    copy's: a bundle folder whose manifest names the model, a file the size of
    the original it was copied from. Returns whether none of it is left."""
    identifier = key[len("managed:"):] if key.startswith("managed:") else ""
    originals = {_key(new): old for old, new in mapping.items()}
    for path in (Path(path) for path in placed):
        if path.is_dir():
            if identifier and _manifest_id(path) == identifier:
                _remove_bundle_folder(path)
        elif path.is_file():
            original = originals.get(_key(path))
            if original is not None and _size(original) == _size(path):
                with contextlib.suppress(OSError):
                    path.unlink()
    return not any(Path(path).exists() for path in placed)


def _manifest_id(folder: Path) -> str:
    """The model a bundle folder's manifest names, read whatever else it is missing."""
    try:
        document = json.loads((folder / managed.INSTALLED_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    return str(document.get("model_id") or "") if isinstance(document, dict) else ""


def _remove_bundle_folder(folder: Path) -> None:
    """Delete a copy's folder, its manifest last: a part left behind by a held
    file still says what it is, so the next start can finish the job."""
    manifest = folder / managed.INSTALLED_FILENAME
    try:
        entries = list(folder.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry == manifest:
            continue
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            _unlink_once(entry)
    try:
        if any(entry != manifest for entry in folder.iterdir()):
            return
        _unlink_once(manifest)
        folder.rmdir()
    except OSError:
        return


def _delete(paths) -> list[Path]:
    """Delete each of ``paths``; what a program still holds is returned."""
    left = []
    for path in paths:
        if not _unlink(Path(path)):
            left.append(Path(path))
    return left


def _unlink(path: Path) -> bool:
    for delay in (0.0, *DELETE_RETRY_DELAYS):
        if delay:
            time.sleep(delay)
        if _unlink_once(path):
            return True
    return False


def _unlink_once(path: Path) -> bool:
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _remove_empty(plan: _Plan) -> None:
    if plan.bundle is not None:
        with contextlib.suppress(OSError):
            plan.bundle.root.rmdir()


def _remove_empty_staging(folder: Path) -> None:
    with contextlib.suppress(OSError):
        folder.rmdir()


def _moved(plan: _Plan) -> LibraryModel:
    if plan.bundle is not None:
        bundle = managed._read_bundle(plan.placed[0])
        if bundle is not None:
            return _sized([_from_bundle(bundle)])[0]
    _old, first = _model_pair(plan)
    return _sized([_from_file(first, _recorded())])[0]


# --------------------------------------------------------------------------- #
# Pointing LLM Studio at a file's new place
# --------------------------------------------------------------------------- #


_state_lock = threading.Lock()


def repoint(mapping: dict) -> int:
    """Rewrite every recorded path naming one of ``mapping``'s old files.

    The setup state's -- the installation's and every role's model and
    projector, and any other ``.gguf`` it records -- each written the way the
    state writes a path (relative to the data folder when it is inside it), the
    control vector chosen for a file of somebody's own, which is kept under the
    file's place, and -- in a build that has one -- the table of the file each
    device runs (``mc_llm_device_files.repoint``). Returns how many of the
    setup state's paths were rewritten.
    """
    pairs = {_key(old): Path(new) for old, new in dict(mapping).items()}
    if not pairs:
        return 0
    paths = mc_llm_paths.app_paths()
    changed = 0

    def visit(value):
        nonlocal changed
        if isinstance(value, dict):
            return {key: visit(item) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item) for item in value]
        if isinstance(value, str) and value.casefold().endswith(".gguf"):
            try:
                located = paths.locate(value)
            except (OSError, ValueError):
                return value
            new = pairs.get(_key(located))
            if new is not None:
                changed += 1
                return paths.record(new)
        return value

    with _state_lock:
        state = managed._read_state()
        updated = visit(state)
        if changed:
            try:
                managed._write_state(updated)
            except OSError as exc:
                raise LibraryError(f"LLM Studio's setup could not be saved ({_reason(exc)}).") \
                    from None
    try:
        import mc_llm_control_vector

        mc_llm_control_vector.rekey(mapping)
    except Exception:
        logger.debug("Model Chain: could not carry a control vector to a moved model",
                     exc_info=True)
    devices = _device_files()
    if devices is not None:
        # Not a reason to undo the move: a device still naming the old place is
        # a device whose file Setup shows as missing, which a choice puts right,
        # where an undo that failed half-way would leave both copies.
        try:
            devices.repoint(dict(mapping))
        except Exception:
            logger.warning("Model Chain: the file each device runs could not be pointed at a "
                           "moved model; choose it again in Setup")
            logger.debug("Model Chain: the device file table's rewrite failed", exc_info=True)
    _changed()
    if changed:
        logger.info("Model Chain: %d recorded model path(s) now name the moved copy", changed)
    return changed


def _device_files():
    """The table of the file each device runs, in a build that has one."""
    try:
        return importlib.import_module("mc_llm_device_files")
    except ModuleNotFoundError as exc:
        if exc.name == "mc_llm_device_files":
            return None
    except Exception:
        pass
    logger.warning("Model Chain: the table of the file each device runs could not be read, "
                   "so a moved model is not pointed at there")
    return None


# --------------------------------------------------------------------------- #
# After a restart
# --------------------------------------------------------------------------- #


def recover() -> int:
    """Finish or undo what a restart cut short. Returns how many things it put right.

    A move's journal says how far it got. A copy not yet in place is taken
    away. One in place is kept only if LLM Studio already names it (the move
    then finishes: the original is deleted) or the original is no longer
    whole; otherwise the copy is taken away and the original stays, as it was.
    A finished download's staging directory goes, as does one for a model no
    longer in the catalogue or already on disk elsewhere, and a bundle set
    aside by an interrupted replacement is put back or removed. A download
    that is only paused stays, to carry on from where it stopped. Anything a
    download or a move in this process is doing is left alone, and nothing
    else in a model folder -- saved prompt caches included -- is touched.
    Called at start-up.
    """
    fixed = 0
    bases: list[Path] = []
    for place, _today_, _default in _places():
        for base in (place, home_of(place)):
            if not any(_same(base, other) for other in bases):
                bases.append(base)
    for home in managed._homes():
        if not any(_same(home, other) for other in bases):
            bases.append(home)
    for base in bases:
        fixed += _recover_moves(base / mc_llm_paths.MOVING_DIRNAME)
    try:
        managed.catalogue()
        catalogue_read = True
    except managed.ManagedError:
        catalogue_read = False
    for home in managed._homes():
        if catalogue_read:
            fixed += _recover_downloads(home)
        fixed += _recover_set_aside(home)
        fixed += managed._tidy_shared(home)
    _changed()
    if fixed:
        logger.info("Model Chain: put right %d thing(s) an interrupted download or move left "
                    "behind", fixed)
    return fixed


def _recover_moves(folder: Path) -> int:
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return 0
    fixed = 0
    handled: set[str] = set()
    for journal in entries:
        if journal.suffix != ".json" or not journal.is_file():
            continue
        staging = journal.with_suffix("")
        handled.add(staging.name)
        if _key(staging) in _moving:
            continue
        try:
            fixed += _finish(journal, staging)
        except Exception:
            # The journal stays, so the next start tries again; a start-up must
            # not be taken down by a setup that could not be saved this once.
            logger.warning("Model Chain: a move cut short could not be put right yet; the "
                           "next start tries again")
            logger.debug("Model Chain: putting a move right failed", exc_info=True)
    for entry in entries:
        if entry.is_dir() and entry.name not in handled and _key(entry) not in _moving:
            shutil.rmtree(entry, ignore_errors=True)
            fixed += 1
    with contextlib.suppress(OSError):
        folder.rmdir()
    return fixed


def _finish(journal: Path, staging: Path) -> int:
    """Finish or undo the move ``journal`` records. 1 when it is settled, 0 when
    a held file means the next start has to look again."""
    try:
        document = json.loads(journal.read_text(encoding="utf-8"))
        stage = str(document["stage"])
        key = str(document.get("key") or "")
        placed = [Path(path) for path in document.get("placed") or ()]
        originals = [Path(path) for path in document.get("originals") or ()]
        mapping = {Path(old): Path(new) for old, new in document.get("mapping") or ()}
        root = str(document.get("original_root") or "")
        old_home = str(document.get("old_home") or "")
        new_home = str(document.get("new_home") or "")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        shutil.rmtree(staging, ignore_errors=True)
        with contextlib.suppress(OSError):
            journal.unlink()
        return 1
    shutil.rmtree(staging, ignore_errors=True)
    if stage == "copying" or not mapping:
        # Nothing was put in place: the staging directory was all of it.
        with contextlib.suppress(OSError):
            journal.unlink()
        return 1

    copy_whole = all(new.is_file() for new in mapping.values())
    original_whole = all(old.is_file() for old in mapping)
    named = {_key(path) for path in _in_use()}
    copy_named = any(_key(new) in named for new in mapping.values())
    wanted = {"pointed": True, "undo": False}.get(stage, copy_named)

    if copy_whole and (wanted or not original_whole):
        # The move goes ahead: LLM Studio names the copy, and the original goes.
        if not copy_named:
            repoint(mapping)
        left = [path for path in originals if not _unlink_once(path)]
        if root:
            with contextlib.suppress(OSError):
                Path(root).rmdir()
        if old_home:
            managed._tidy_shared(Path(old_home))
        if left:
            with contextlib.suppress(Exception):
                managed._write_json(journal, {**document, "stage": "pointed"})
            return 0
        with contextlib.suppress(OSError):
            journal.unlink()
        return 1

    if original_whole:
        # The move is undone: LLM Studio names the original, and the copy goes.
        if copy_named:
            repoint({new: old for old, new in mapping.items()})
        gone = _take_copy_away(placed, key, mapping)
        if new_home:
            managed._tidy_shared(Path(new_home))
        if not gone:
            with contextlib.suppress(Exception):
                managed._write_json(journal, {**document, "stage": "undo"})
            return 0
        with contextlib.suppress(OSError):
            journal.unlink()
        return 1

    # Neither is whole any more. Nothing is deleted: what is left is somebody's
    # to look at, and guessing would only lose more of it.
    logger.warning("Model Chain: a move cut short left neither copy of a model whole; "
                   "nothing was deleted")
    with contextlib.suppress(OSError):
        journal.unlink()
    return 1


def _recover_downloads(home: Path) -> int:
    staging = home / mc_llm_paths.STAGING_DIRNAME
    try:
        entries = sorted(staging.iterdir())
    except OSError:
        return 0
    fixed = 0
    for entry in entries:
        if not entry.is_dir():
            continue
        name = entry.name
        if name == managed.REPAIR_DIRNAME:
            fixed += _recover_repairs(entry)
            continue
        if managed.busy(f"managed:{name}"):
            continue
        try:
            model = managed.entry(name)
        except managed.ManagedError:
            # No catalogue model's any more -- an old build's ``<id>~draft``
            # among them: nothing would ever carry it on.
            shutil.rmtree(entry, ignore_errors=True)
            fixed += 1
            continue
        # Finished: the model is on disk, here or in another folder, so this
        # download would never be carried on.
        if any(bundle.complete and bundle.matches(model)
               for bundle in managed.bundles(name)):
            shutil.rmtree(entry, ignore_errors=True)
            fixed += 1
    with contextlib.suppress(OSError):
        staging.rmdir()
    return fixed


def _recover_repairs(folder: Path) -> int:
    fixed = 0
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if not entry.is_dir() or managed.busy(f"managed:{entry.name}"):
            continue
        bundle = managed.installed(entry.name)
        if bundle is None or bundle.mmproj is not None:
            shutil.rmtree(entry, ignore_errors=True)
            fixed += 1
    with contextlib.suppress(OSError):
        folder.rmdir()
    return fixed


def _recover_set_aside(home: Path) -> int:
    try:
        entries = sorted(Path(home).iterdir())
    except OSError:
        return 0
    fixed = 0
    for entry in entries:
        if (not entry.name.endswith(managed.BUNDLE_SUFFIX) or not entry.is_dir()
                or not (entry / managed.INSTALLED_FILENAME).is_file()):
            continue
        original = entry.with_name(entry.name[:-len(managed.BUNDLE_SUFFIX)])
        if managed.busy(f"managed:{original.name}"):
            continue
        if managed._read_bundle(original) is not None:
            shutil.rmtree(entry, ignore_errors=True)
            fixed += 1
        elif not original.exists():
            try:
                entry.rename(original)
                fixed += 1
            except OSError:
                logger.debug("Model Chain: a bundle set aside could not be put back",
                             exc_info=True)
    return fixed


__all__ = [
    "CANCELLED", "COPIED", "Cancelled", "DONE", "Drive", "FAILED", "Folder", "LEFT", "LINKED",
    "LibraryError", "LibraryModel", "ModelGroup", "RUNNING", "Step", "Target", "Tier",
    "WAITING", "add_folder", "default_folder", "default_home", "designated", "download",
    "drives", "folder_of", "folders", "groups", "gguf_choices", "home_of", "homes",
    "is_library_folder", "key_of", "models", "move", "recommended_tier", "recover",
    "remove_folder", "repoint", "set_default", "suggested_folder", "targets", "walk_roots",
]
