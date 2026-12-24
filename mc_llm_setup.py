"""Getting a llama.cpp runtime in place, from inside Forge.

The vendored provisioning pipeline can install one, and its console front end
(``prompt_master/setup_cli.py``) still drives it. What was missing was a way to
do it from the tab -- which left the panel able to reach a state whose only
recovery instruction, inherited from the standalone application, was "Run
Models and Hardware setup first". There is no such thing in Forge, so that
sentence was a dead end. This module is the answer to it.

Three routes in, because installations differ:

1. **Detect.** A build already sitting under ``<root>/runtime/`` -- extracted
   there by hand, or left behind by a standalone install this extension was
   pointed at -- is found and recorded. Costs nothing and is tried first.
2. **Adopt.** A llama.cpp build already on the machine is placed under the
   install root and recorded. This is the route that works everywhere.
3. **Download.** The pinned build from ``release-manifest.json``, verified by
   SHA-256 and extracted atomically, exactly as the standalone installer does
   it. The manifest pins Windows x64 archives only, so this route is offered
   where it exists and explained where it does not.

Why adopting copies rather than linking
---------------------------------------
``AppPaths.contained`` requires the runtime to resolve to a path inside the
install root, and it is right to: the runtime is a *program this extension
starts*, unlike the weights, which are a file it reads. That is upstream's
distinction and this module keeps it. ``resolve()`` follows symlinks, so a
symlink into the root would resolve back outside it and be refused -- which
leaves copying as the only honest way to satisfy the rule.

What gets copied depends on what was pointed at. A llama.cpp release directory
holds the server *and* the shared libraries it loads, so the whole directory
comes across. A distribution-packaged ``llama-server`` on the system path finds
its libraries through the system loader and does not have a directory worth
copying, so only the executable does -- and the difference is reported, because
the second case works only as long as those system libraries stay installed.
"""

from __future__ import annotations

import threading
import dataclasses
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import mc_llm_files
import mc_llm_paths
from prompt_master.core.models import GpuInfo as _GpuInfo

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

_MB = 1024**2

SERVER_NAMES = ("llama-server.exe", "llama-server")
"""What llama.cpp calls its server, in the two spellings a release uses."""

RUNTIME_DIRNAME = "runtime"

RUNTIME_MARKER = ".runtime-id"
"""File inside a runtime directory naming which llama.cpp family it holds.

Written on install and read to decide where the *next* install goes. Without it
there is no way to ask a directory what is in it, and the only alternatives are
to trust the state file -- which describes one role and there may now be three --
or to overwrite, which is the failure this exists to prevent.
"""


RELEASE_MARKER = ".llama-release"
"""File inside a runtime directory naming the llama.cpp release it holds.

Written beside :data:`RUNTIME_MARKER` by :func:`download`, and read by
:func:`outdated`: a directory this extension downloaded, holding a release
other than the one pinned now, is replaced by the pinned build the next time
something starts from it. A build somebody adopted carries neither marker and
is never replaced -- it is theirs, whatever release it is.
"""

ADOPTED_MARKER = ".adopted"
"""File inside a runtime directory saying a build somebody chose is in it.

Written by :func:`adopt`. A directory copy carries no family marker anyway, but
a single executable is copied *into* the runtime directory, beside whatever a
download left there -- markers included -- and without this the next start
would take the directory for one of ours and replace the user's build with the
pinned one. :func:`outdated` answers ``""`` for any directory carrying it.
"""


def release_in(directory) -> str:
    """Which llama.cpp release ``directory`` holds, or ``""`` when it does not say.

    Empty for every directory downloaded before the marker existed -- which is
    every b10621 install -- and for every build somebody adopted.
    """
    try:
        return (Path(directory) / RELEASE_MARKER).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def outdated(executable) -> str:
    """The release an older build of ours holds, or ``""`` when there is nothing to update.

    Only a directory :func:`download` filled is ever considered: it carries the
    family marker, and so it holds exactly what this extension put there. Its
    release is the marker's, or "b10621" for a directory from before the
    release marker existed -- the release every download before this one was
    pinned to. An adopted build, a build outside the data directory, and the
    pinned release itself all answer ``""``.
    """
    import mc_llm_runtime_components as pinned

    path = mc_llm_files.to_path(executable)
    if path is None:
        return ""
    directory = path.parent
    if not family_in(directory) or (directory / ADOPTED_MARKER).exists():
        return ""
    held = release_in(directory) or PREVIOUS_RELEASE
    return "" if held == pinned.LLAMA_RELEASE else held


PREVIOUS_RELEASE = "b10621"
"""The release every download made before :data:`RELEASE_MARKER` existed holds."""


def update(executable, device, on_status=None, on_progress=None) -> Path:
    """Replace an older build of ours with the pinned one, in the same directory.

    The same download every first install makes, for the family the directory
    already holds, swapped in over it by :func:`download`'s own atomic
    replace -- so the path every state file records stays the path, and a
    failure leaves the older build exactly where it was. ``device`` is the
    device the build is for, which is what decides the family; the caller
    passes the one the start is for, and the family is the directory's own.
    """
    held = outdated(executable)
    if not held:
        return Path(executable)
    import mc_llm_runtime_components as pinned

    say = on_status or (lambda _text: None)
    directory = mc_llm_files.to_path(executable).parent
    family = family_in(directory)
    say(update_caption(executable))
    logger.info("Model Chain: updating llama.cpp from %s to %s (%s build)", held,
                pinned.LLAMA_RELEASE, family)
    return download(device, on_status=on_status, on_progress=on_progress, family=family,
                    into=directory)


def update_caption(executable) -> str:
    """What a start from ``executable`` says while an older build of ours is replaced.

    ``""`` when there is nothing to replace, so a caller can put it in front of
    its own sentence or leave its own sentence alone.
    """
    try:
        held = outdated(executable)
    except Exception:
        logger.debug("Model Chain: could not ask which llama.cpp release is installed",
                     exc_info=True)
        return ""
    if not held:
        return ""
    import mc_llm_runtime_components as pinned

    return (f"Updating llama.cpp from {held} to {pinned.LLAMA_RELEASE} — a one-time "
            f"download — then starting llama-server…")


def family_dirname(component_id: str) -> str:
    """Where a runtime family lives when it is not the installation's first.

    Section 14: a machine may legitimately need two llama.cpp builds installed
    at once -- a Creative role on a 5090 wants the CUDA 13 build and a Spatial
    role on a 3090 wants CUDA 12, and a role on the processor wants neither.
    They cannot share a directory, so the second one onwards gets its own.
    """
    cleaned = "".join(part for part in str(component_id or "") if part.isalnum() or part in "-_")
    return f"{RUNTIME_DIRNAME}-{cleaned}" if cleaned else RUNTIME_DIRNAME


def family_in(directory) -> str:
    """Which llama.cpp family ``directory`` holds, or ``""`` when it cannot say.

    An empty answer is not "none": it is an installation made before the marker
    existed, and it is treated as "whatever is being installed now" so that
    upgrading in place keeps working exactly as it did.
    """
    try:
        return (Path(directory) / RUNTIME_MARKER).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def runtime_directory(component_id: str, root=None):
    """Where to install ``component_id``, and where to find it afterwards.

    The plain ``runtime/`` for the first family installed, which is every
    installation that existed before roles did and every installation that only
    ever uses one card. A second family gets :func:`family_dirname` rather than
    replacing the first -- ``install_runtime`` swaps its destination directory
    wholesale, so without this, provisioning a Spatial role on the other card
    would take the Creative role's llama.cpp away with it.
    """
    base = Path(root) if root is not None else mc_llm_paths.data_root()
    default = base / RUNTIME_DIRNAME
    if not default.exists():
        return default
    holds = family_in(default)
    if not holds or holds == str(component_id or ""):
        return default
    return base / family_dirname(component_id)


def runtime_families(root=None) -> dict:
    """Every installed llama.cpp family, by component id.

    What the Setup panel offers a role when its device needs a build the
    installation's default directory does not hold.
    """
    base = Path(root) if root is not None else mc_llm_paths.data_root()
    found: dict = {}
    if not base.is_dir():
        return found
    for directory in sorted(base.glob(f"{RUNTIME_DIRNAME}*")):
        if not directory.is_dir() or directory.name.endswith((".previous", ".incoming")):
            continue
        server = _server_in(directory)
        if server is None:
            continue
        found.setdefault(family_in(directory) or directory.name, server)
    return found


"""Where a runtime lives under the install root. The vendored installer's own
choice, matched so a build placed by either route is found by both."""

MAX_ADOPT_BYTES = 6 * 1024**3
MAX_ADOPT_ENTRIES = 4000
"""Ceilings on a directory adopt.

A llama.cpp release with CUDA libraries runs to a couple of gigabytes and a few
hundred files. These are not that limit -- they are the guard against being
pointed at something that is not a release directory at all. Somebody whose
``llama-server`` lives in ``/usr/bin`` should get the single-file route and a
sentence about it, not a copy of ``/usr/bin``.
"""

# Files that mark a directory as a llama.cpp build rather than a system
# location that merely happens to contain the server. Matched case-insensitively
# against the whole name, as a prefix, so llama.dll, libllama.so, libllama.dylib
# and the sibling llama-cli all count.
BUILD_MARKERS = ("llama", "ggml")


@dataclasses.dataclass(frozen=True, slots=True)
class MinimumGpu(_GpuInfo):
    """A card chosen for Mixed Minimum. See :func:`minimum_device`."""

    minimum: bool = True


def is_minimum_device(device) -> bool:
    """Whether ``device`` is a card chosen for Mixed Minimum."""
    return bool(getattr(device, "minimum", False)) and not getattr(device, "is_cpu", True)


class SetupError(RuntimeError):
    """Something a user can act on, phrased as a sentence for the panel."""


# --------------------------------------------------------------------------- #
# What is present
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RuntimeStatus:
    """What this installation has, and what it can do about what it has not."""

    recorded: Path | None
    """The executable the state file names, if it exists and is contained."""
    found: Path | None
    """A server under ``<root>/runtime/``, recorded or not."""
    downloadable: bool
    """Whether the manifest pins a build for this platform."""
    detail: str = ""

    @property
    def ready(self) -> bool:
        return self.recorded is not None

    @property
    def adoptable(self) -> bool:
        """There is a build in place that is simply not recorded yet."""
        return self.recorded is None and self.found is not None


def status() -> RuntimeStatus:
    """What the runtime situation is. Never raises; the panel renders this."""
    can_download = downloadable()
    return RuntimeStatus(
        recorded=recorded_runtime(),
        found=detect(),
        downloadable=can_download,
        detail="" if can_download else _no_download_reason(),
    )


def recorded_runtime() -> Path | None:
    """The executable the state file names, if it resolves and still exists."""
    from prompt_master.core.config import read_json

    paths = mc_llm_paths.app_paths()
    try:
        recorded = str(read_json(paths.state_file).get("runtime") or "")
    except (OSError, ValueError):
        return None
    if not recorded:
        return None
    try:
        candidate = paths.contained(recorded)
    except ValueError:
        # A state file naming a runtime outside the root. Treated as absent
        # rather than repaired: it is the one path here that would start a
        # program from somewhere this extension does not own.
        logger.warning("Model Chain: the recorded llama.cpp runtime is outside the LLM data "
                       "directory and will not be used")
        return None
    return candidate if candidate.is_file() else None


def detect() -> Path | None:
    """A llama-server under ``<root>/runtime*/``, whether or not it is recorded.

    The default directory first and always, so an installation with one family
    finds exactly what it has always found. A second family is only reached when
    there is no first one -- this answers "is anything installed", and which of
    two builds a *role* should use is :func:`runtime_families`' question.
    """
    root = mc_llm_paths.data_root()
    directory = root / RUNTIME_DIRNAME
    if directory.is_dir():
        for name in SERVER_NAMES:
            matches = sorted(directory.rglob(name))
            if matches:
                return matches[0]
    families = runtime_families(root)
    return next(iter(families.values()), None)


def downloadable() -> bool:
    """Whether ``release-manifest.json`` pins a build this machine can run."""
    return sys.platform == "win32"


def _no_download_reason() -> str:
    return (
        "The bundled release manifest pins Windows x64 llama.cpp builds only, so there is "
        "nothing to download for this platform. Install or unpack a llama.cpp release "
        "yourself and point the box above at its llama-server binary — that route works "
        "everywhere and installs exactly the same thing."
    )


# --------------------------------------------------------------------------- #
# Adopting a build that is already on the machine
# --------------------------------------------------------------------------- #


def in_place(path: str | Path) -> bool:
    """Whether ``path`` is already under the install root.

    The question behind it is "will this replace any files?", which is what
    decides whether a running server has to be stopped first and whether a
    failure can cost somebody the build they had. Adopting something already in
    place copies nothing, so it does neither.
    """
    candidate = mc_llm_files.to_path(path)
    if candidate is None:
        return False
    try:
        root = mc_llm_paths.app_paths().root.resolve()
        resolved = candidate.resolve()
    except OSError:
        return False
    return root == resolved or root in resolved.parents


def adopt(source: str | Path) -> tuple[Path, str]:
    """Place an existing llama.cpp build under the install root.

    ``source`` may be the ``llama-server`` executable or the directory holding
    it. Returns the executable's new path and a sentence describing what was
    done, which the panel shows -- the single-file case in particular has a
    caveat worth reading.
    """
    # Cleaned rather than trusted: this is reached from a text box, and the
    # obvious way to get a path into one on Windows adds quotes around it. See
    # mc_llm_files.
    chosen = mc_llm_files.to_path(source)
    if chosen is None:
        raise SetupError("Enter the path to llama-server, or to the folder holding it.")
    if not chosen.exists():
        raise SetupError(f"There is nothing at {chosen}")

    executable = _server_in(chosen) if chosen.is_dir() else chosen
    if executable is None:
        raise SetupError(f"{chosen} contains no llama-server executable")
    if executable.name not in SERVER_NAMES:
        raise SetupError(
            f"{executable.name} is not a llama.cpp server. Point this at llama-server"
            f"{'.exe' if sys.platform == 'win32' else ''}, or at the folder holding it."
        )

    paths = mc_llm_paths.app_paths()
    resolved = executable.resolve()

    if in_place(resolved):
        # Already inside the install root -- nothing to copy, and copying would
        # duplicate a build the user deliberately put there.
        return resolved, f"Using the llama.cpp build already in place at {resolved}."

    destination = paths.root / RUNTIME_DIRNAME
    directory = resolved.parent
    if _is_build_directory(directory):
        _check_copyable(directory)
        placed = _copy_tree(directory, destination)
        _mark_adopted(placed)
        return (_server_in(placed) or placed / resolved.name,
                f"Copied the llama.cpp build from {directory} into {destination}.")

    destination.mkdir(parents=True, exist_ok=True)
    target = destination / resolved.name
    shutil.copy2(resolved, target)
    _make_executable(target)
    _mark_adopted(destination)
    return target, (
        f"Copied {resolved.name} into {destination}. Its folder did not look like a "
        f"llama.cpp release, so only the executable was taken — it will load its shared "
        f"libraries from the system, and will stop working if that package is removed."
    )


def _mark_adopted(directory: Path) -> None:
    """Say the build in ``directory`` is the user's, so no update replaces it."""
    try:
        (Path(directory) / ADOPTED_MARKER).write_text("adopted\n", encoding="utf-8")
    except OSError:
        logger.warning("Model Chain: could not mark the adopted llama.cpp build as the "
                       "user's own", exc_info=True)


def _server_in(directory: Path) -> Path | None:
    for name in SERVER_NAMES:
        matches = sorted(directory.rglob(name))
        if matches:
            return matches[0]
    return None


# The three helpers below are the same mechanism this module uses to place the
# ordinary runtime, named rather than private so that a second runtime family
# can be installed through them rather than beside them. There is not one
# today; there has been, and the property that mattered about it -- that a
# failure installing one cannot damage the other -- is easiest to guarantee
# when both go through one staged-then-swapped path with one set of checks.


def server_in(directory) -> Path | None:
    """The llama-server inside ``directory``, or ``None``."""
    candidate = Path(directory)
    return _server_in(candidate) if candidate.is_dir() else None


def stage_build(source, incoming) -> Path:
    """Copy a llama.cpp build directory to ``incoming``, refusing the absurd ones."""
    directory = Path(source)
    _check_copyable(directory)
    return _copy_tree(directory, Path(incoming))


def swap_in(prepared, destination) -> None:
    """Put a complete staged directory in place of ``destination``, atomically."""
    _replace_directory(Path(prepared), Path(destination))


def _is_build_directory(directory: Path) -> bool:
    """Whether ``directory`` looks like a llama.cpp release rather than /usr/bin.

    The test is for siblings that belong to the same build -- other ``llama-*``
    tools, ``libllama``/``llama.dll``, the ggml libraries. A system binary
    directory holds the server and nothing else that matches.
    """
    try:
        siblings = list(os.scandir(directory))
    except OSError:
        return False

    related = 0
    for entry in siblings:
        name = entry.name.casefold()
        if name in {n.casefold() for n in SERVER_NAMES}:
            continue
        stem = name[3:] if name.startswith("lib") else name
        if stem.startswith(BUILD_MARKERS):
            related += 1
    # More than one related file, and not a directory so large it cannot be a
    # release: a llama.cpp build ships the server beside its libraries and its
    # sibling tools, and /usr/bin ships thousands of unrelated things.
    return related >= 2 and len(siblings) <= MAX_ADOPT_ENTRIES


def _check_copyable(directory: Path) -> None:
    total = 0
    count = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            count += 1
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
            if total > MAX_ADOPT_BYTES or count > MAX_ADOPT_ENTRIES:
                raise SetupError(
                    f"{directory} is larger than a llama.cpp release should be "
                    f"({total / 1024**3:.1f} GB in {count}+ files). Point this at the "
                    f"release's own folder rather than at a folder containing it."
                )


def in_use_error(destination: Path, exc: BaseException) -> SetupError:
    """The sentence for a runtime folder that cannot be replaced.

    Windows will not let a file be renamed or deleted while a process has it
    open, and a running llama-server holds every DLL beside it -- so replacing
    the runtime under a server that is still up fails with "[WinError 5] Access
    is denied: ...\\cublas64_12.dll", which names a CUDA library and reads like
    a driver problem rather than like the file lock it is. Callers stop the
    server first; this is what is said when something else is holding it.
    """
    return SetupError(
        f"{destination} is in use and could not be replaced ({exc}). {_who_holds_it()} "
        f"Nothing was changed — the runtime that was there is still there."
    )


def _who_holds_it() -> str:
    """Who to go and stop, named when the process list will say.

    "Something still has the runtime open" is true and useless. A llama-server
    left over from a previous session is the usual answer and the invisible
    one: it was started in its own process group with no console window, so it
    outlives the WebUI that started it and shows up nowhere but Task Manager.
    Naming it turns the sentence into an instruction.
    """
    try:
        import mc_llm_runtime

        stray = mc_llm_runtime.strays()
    except Exception:
        logger.debug("Model Chain: could not look for stray llama-servers", exc_info=True)
        stray = []
    if stray:
        which = ", ".join(str(pid) for pid in stray)
        return (f"A llama-server from an earlier session is still running (PID {which}) and "
                f"holds the files in it open — press Unload in LLM Studio to stop it, then "
                f"try again.")
    return ("Something still has the runtime open — press Unload in LLM Studio, close any "
            "other copy of the WebUI, and try again.")


def _replace_directory(prepared: Path, destination: Path) -> None:
    """Swap ``prepared`` into place as ``destination``, or change nothing at all.

    The rule this exists to keep is that a replacement which cannot happen
    leaves the install exactly as it was. Deleting the destination first breaks
    it: ``rmtree`` walks a folder file by file, so a runtime whose
    ``cublas64_12.dll`` is held open by something is not left alone, it is left
    half-deleted -- and an install that had a working llama.cpp before the
    attempt has none after it. A rename fails whole or not at all, which is why
    the old directory is moved aside rather than removed, and put back if the
    new one cannot take its place.
    """
    previous = destination.with_name(destination.name + ".previous")
    shutil.rmtree(previous, ignore_errors=True)
    moved = False
    try:
        if destination.exists():
            destination.rename(previous)
            moved = True
        prepared.rename(destination)
    except OSError as exc:
        if moved and not destination.exists():
            try:
                previous.rename(destination)
            except OSError:
                logger.error("Model Chain: could not put %s back after a failed replacement; "
                             "it is at %s", destination, previous, exc_info=True)
        if isinstance(exc, PermissionError):
            raise in_use_error(destination, exc) from None
        raise SetupError(f"{destination} could not be replaced ({exc})") from None
    shutil.rmtree(previous, ignore_errors=True)


def _copy_tree(source: Path, destination: Path) -> Path:
    """Copy ``source`` into ``destination``, replacing what was there.

    Through a staging directory, so that a half-copied runtime a later launch
    finds and tries to start is never what is in place, and through
    :func:`_replace_directory`, so that a swap which cannot happen leaves the
    build that is there where it is.
    """
    import tempfile

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.",
                                    dir=str(destination.parent)))
    try:
        target = staging / "build"
        shutil.copytree(source, target)
        _replace_directory(target, destination)
    except PermissionError as exc:
        raise in_use_error(destination, exc) from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    for name in SERVER_NAMES:
        for found in destination.rglob(name):
            _make_executable(found)
    return destination


def _make_executable(path: Path) -> None:
    """Restore the executable bit, which a copy across filesystems can drop."""
    if sys.platform == "win32":
        return
    try:
        mode = path.stat().st_mode
        path.chmod(mode | 0o111)
    except OSError:
        logger.debug("Model Chain: could not mark %s executable", path, exc_info=True)


# --------------------------------------------------------------------------- #
# Downloading the pinned build
# --------------------------------------------------------------------------- #


def download(device=None, on_status=None, on_progress=None, family: str = "",
             into=None) -> Path:
    """Fetch and extract the pinned llama.cpp runtime. Weights are not touched.

    Deliberately not ``installer.provision``, which also downloads the pinned
    16-27 GiB model and its projector. Somebody who already has a GGUF wants the
    runtime and only the runtime, so this reuses the same verified download and
    the same atomic extract for the runtime components alone.

    ``family`` names the build outright, for :func:`update`: a directory being
    brought up to the pinned release gets the family it already holds, which
    is not always the one its device would choose -- the processor runs from
    whatever build is there, a CUDA one included. ``into`` is that directory:
    the one replaced is the one every state file records, never wherever
    :func:`runtime_directory` would put a fresh install today.
    """
    import mc_llm_runtime_components as pinned
    from prompt_master.provisioning.downloader import download as fetch
    from prompt_master.provisioning.extractor import extract_zips_atomic

    # Chosen by backend rather than by the vendored rule, which pairs every
    # non-CPU runtime with a cudart archive: true of every CUDA family, false
    # of the self-contained SYCL zip. See mc_llm_runtime_components.
    runtime_component_id = pinned.runtime_component_id
    runtime_component_ids = pinned.runtime_component_ids
    load_components = pinned.components

    if not downloadable():
        raise SetupError(_no_download_reason())

    say = on_status or (lambda _text: None)
    tick = on_progress or (lambda _fraction: None)
    # A named family needs no device to choose one, and asking for the
    # preferred device means asking nvidia-smi -- seconds, for nothing.
    gpu = device or (None if family else preferred_device())
    paths = mc_llm_paths.app_paths()
    paths.create_managed_dirs()

    components = load_components()
    wanted = str(family or "").strip() or runtime_component_id(gpu)
    ids = (_family_archives(wanted) if family else runtime_component_ids(gpu))
    missing = [key for key in ids if key not in components]
    if missing:
        raise SetupError(f"The release manifest has no {', '.join(missing)}")

    archives = []
    share = 1.0 / (len(ids) + 1)
    for number, key in enumerate(ids):
        component = components[key]
        say(f"Downloading {key}…")
        report = (lambda done, total, n=number: tick(share * (n + done / max(total, 1))))
        archives.append(fetch(component, paths.contained(component.destination), report))

    say("Extracting the runtime…")
    tick(share * len(ids))
    destination = Path(into) if into is not None else runtime_directory(wanted, paths.root)
    # Extracted beside the runtime and swapped in, rather than over it. The
    # vendored extractor clears its destination with ``rmtree`` before moving
    # the new build into place, and a runtime with a file held open is then
    # half-deleted rather than left alone: a download that failed took the
    # working llama.cpp with it. Nothing here touches the old directory until
    # there is a complete new one to put in its place.
    # Beside the destination, so the swap is a rename on one drive.
    incoming = destination.parent / f".{RUNTIME_DIRNAME}.incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    try:
        extract_zips_atomic(archives, incoming)
        if _server_in(incoming) is None:
            raise SetupError("The downloaded archives contain no llama-server executable")
        # Stamped before the swap, so a directory is never in place without the
        # marker that says which family it holds -- the next install reads that
        # to decide whether it may reuse this directory or needs its own.
        try:
            (incoming / RUNTIME_MARKER).write_text(wanted, encoding="utf-8")
            (incoming / RELEASE_MARKER).write_text(pinned.LLAMA_RELEASE, encoding="utf-8")
        except OSError:
            logger.warning("Model Chain: could not record which llama.cpp family was installed",
                           exc_info=True)
        _replace_directory(incoming, destination)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    executable = _server_in(destination)
    if executable is None:
        raise SetupError("The downloaded archives contain no llama-server executable")
    tick(1.0)
    return executable


def _family_archives(family: str) -> tuple[str, ...]:
    """The archives one family is installed from: a CUDA build and its cudart, or one zip."""
    import mc_llm_runtime_components as pinned

    if family in ("llama-runtime-cpu", pinned.SYCL_RUNTIME):
        return (family,)
    return (family, f"{family}-cudart")


# --------------------------------------------------------------------------- #
# Recording it
# --------------------------------------------------------------------------- #


_devices_cache: tuple[float, list] | None = None
DEVICE_CACHE_SECONDS = 60.0
"""How long a device list is reused before nvidia-smi is asked again.

Detection is a subprocess call with a fifteen-second timeout, and the panel
wants the list several times while it is being built -- for the dropdown, for
its current value, and again on every button press. Cached because the set of
cards in a machine does not change while a WebUI is running, and short-lived
because on the rare occasion it does, a minute is not long to wait.
"""


_devices_asking = threading.Lock()


def _ask_again() -> None:
    """:func:`devices` asked afresh in the background, one at a time."""
    if not _devices_asking.acquire(blocking=False):
        return

    def ask():
        try:
            devices(refresh=True)
        except Exception:
            logger.debug("Model Chain: the devices could not be listed again", exc_info=True)
        finally:
            _devices_asking.release()

    try:
        threading.Thread(target=ask, name="mc-llm-devices", daemon=True).start()
    except RuntimeError:
        _devices_asking.release()


def devices(refresh: bool = False) -> list:
    """Devices the LLM can run on, for the panel's dropdown. Never raises.

    A list past :data:`DEVICE_CACHE_SECONDS` is still the answer, and is asked for again
    in the background: the Setup opened after a minute elsewhere waited for nvidia-smi,
    the OS's adapters and a llama.cpp build to name the same cards again."""
    global _devices_cache

    import time

    from prompt_master.core.models import GpuInfo
    from prompt_master.inference.device_detection import detect_cpu, detect_devices

    if not refresh and _devices_cache is not None:
        cached_at, cached = _devices_cache
        if time.monotonic() - cached_at >= DEVICE_CACHE_SECONDS:
            _ask_again()
        return list(cached)

    try:
        found = list(detect_devices())
    except Exception:
        logger.debug("Model Chain: device detection failed", exc_info=True)
        found = []
    if not found:
        try:
            found = [detect_cpu()]
        except Exception:
            # Detection failed and so did the fallback. An entry describing the
            # processor is still a true statement about the machine, and it is
            # what lets the panel offer CPU execution rather than nothing.
            found = [GpuInfo(physical_index=-1, uuid="", name="CPU (system RAM)",
                             memory_total_mb=0, memory_free_mb=0, driver_version="")]

    found = _with_minimum(found)
    found = _with_sycl(found)
    _devices_cache = (time.monotonic(), list(found))
    return list(found)


def _with_sycl(found: list) -> list:
    """``found``, with every Intel GPU this machine offers through SYCL before the processor.

    One list feeds every "Configure for" scope -- the installation and each of
    the three roles -- so the Intel target is merged in here and nowhere else
    (design intent invariant I-2). After the CUDA cards and their variants,
    before the processor, so that the first entry is what it has always been
    and the processor is still last. Empty on a machine with no Intel graphics,
    which leaves the menu exactly as it was.
    """
    try:
        import mc_llm_sycl

        intel = mc_llm_sycl.devices()
    except Exception:
        logger.debug("Model Chain: could not list Intel SYCL devices", exc_info=True)
        return found
    if not intel:
        return found
    processors = [device for device in found if getattr(device, "is_cpu", False)]
    cards = [device for device in found if not getattr(device, "is_cpu", False)]
    return [*cards, *intel, *processors]


MINIMUM_PREFIX = "minimum"
"""The token spelling for Mixed Minimum. Not a vendored mode, so not its own
``PLACEMENT_MODES`` entry -- see :func:`minimum_device`."""


def _with_minimum(found: list) -> list:
    """``found``, with a Mixed Minimum entry after each card's Aggressive one.

    Beside the others rather than replacing anything: Aggressive and
    Conservative keep their meanings exactly, and a card is now offered four
    ways instead of three.

    Offered for every card rather than only where a mixture-of-experts backbone
    is selected, because the device list is built before anybody has chosen a
    model and a card may be pointed at several. A dense model in this mode is
    reported at placement time, where the model is actually known, rather than
    by an entry that appears and disappears from a menu.
    """
    output = []
    for device in found:
        output.append(device)
        try:
            if getattr(device, "is_mixed", False) and not getattr(device, "is_conservative",
                                                                  False):
                extra = minimum_device(device)
                if extra is not None:
                    output.append(extra)
        except Exception:
            logger.debug("Model Chain: could not offer Mixed Minimum for a device",
                         exc_info=True)
    return output


def forget_devices() -> None:
    """Drop the cached device lists. For tests, and for a rescan.

    Both of them: what the driver says the machine has, and what each
    llama.cpp build says it can offload to. A rescan that answered the second
    question out of a cache would be a rescan that cannot see the runtime
    somebody just replaced in order to fix it.
    """
    global _devices_cache

    _devices_cache = None
    _enumerated.clear()
    try:
        import mc_llm_sycl

        mc_llm_sycl.forget()
    except Exception:
        logger.debug("Model Chain: could not forget the Intel SYCL device list", exc_info=True)


def preferred_device():
    """The device to use when the user has not chosen one.

    The first card detected, or the processor when there is none. A default
    rather than a decision: the panel offers the list and this only fills it in.
    """
    import mc_llm_sycl

    found = devices()
    for device in found:
        # Never the Intel target by default (design intent section 17): a
        # machine with Intel graphics and no NVIDIA card keeps defaulting to
        # the processor, and chooses the Arc only when somebody chooses it.
        if not device.is_cpu and not device.is_mixed and not mc_llm_sycl.is_sycl_device(device):
            return device
    return next((device for device in found if device.is_cpu), found[0])


MIXED_TRUTH = ("Mixed Aggressive — as much of the model as fits in spare VRAM, the "
               "rest in system RAM; never takes room the image model needs")
"""What Mixed Aggressive does, in place of what the vendored describer claims.

The vendored line is "mixed: model in system RAM, card used for processing",
and for most of this extension's life that was false in the direction that
mattered: Mixed was recorded as ``--n-gpu-layers 0``, llama.cpp with no
offloaded layers runs every matrix multiply on the processor, and a machine with
a 3090 in it wrote prompts at four tokens a second with the card idle. Measured
there: CPU 4.2 tokens a second, Mixed 5.3 -- the same computation, twice.

It is true now, which is why this line says what it says. Mixed Aggressive fills
whatever is genuinely free after the image model's needs are set aside, moves a
mixture-of-experts model's experts out before it drops any blocks, and lands on
system RAM only when nothing at all is spare. The vendored file is left alone,
as ``prompt_master/VENDORED_FROM.txt`` requires.
"""

MINIMUM_TRUTH = ("Mixed Minimum — only the machinery the card needs to compute stays in "
                 "VRAM; every expert lives in system RAM. Mixture-of-experts models only")
"""What Mixed Minimum does, and the one sentence a menu has to carry.

The third way to use a card without giving it the model. Aggressive fills
whatever the image side leaves and Conservative keeps the model out of VRAM
entirely; this one asks the opposite question from Aggressive -- not "how much
fits" but "how little is enough" -- and answers it with the smallest resident
set that still does real work on the card.

For a mixture-of-experts model that set is well defined: the experts are most of
the weights and are read a few per token, so they go to system RAM
(``--cpu-moe``) and everything else -- attention, embeddings, norms, the KV
cache -- stays resident. For a dense model there is no such division, and the
mode says so rather than inventing one.
"""


def minimum_device(gpu):
    """The same card, chosen for Mixed Minimum instead of Aggressive.

    A ``GpuInfo`` subclass rather than a fourth vendored mode, and the reason is
    the whole design. ``prompt_master/`` is byte-identical to its upstream, so
    ``PLACEMENT_MODES`` cannot grow and ``normalise_mode`` answers ``""`` to
    anything not already in it -- a mode this repository invented would read as
    no mode at all to every lifecycle rule that asks.

    Inheriting solves that exactly. ``isinstance(device, GpuInfo)`` holds, and
    ``mode`` is inherited and still answers ``mixed_aggressive``, so residency
    accounting, the broker's pool, eviction when the image side wants the card,
    and the shortfall ladder all treat this as Aggressive -- which is what it
    is. The only difference is where the ladder *starts*: Aggressive starts from
    every layer and shrinks, Minimum starts already shrunk.

    That is also why the displacement rule needs no code of its own. An image
    generation that needs the card evicts a Minimum placement by the same path
    it evicts an Aggressive one, down through blocks and into system RAM,
    because as far as that path can tell there is nothing else here.
    """
    from prompt_master.inference.device_detection import mixed_device

    found = mixed_device(gpu)
    if found is None or getattr(found, "is_cpu", False):
        return None
    return MinimumGpu(**{**dataclasses.asdict(found), "minimum": True})


CONSERVATIVE_TRUTH = ("Mixed Conservative — no model layers in VRAM at all; weights and "
                      "cache stay in system RAM and the card only does arithmetic")
"""What Mixed Conservative does, and why it needs a line of its own.

Both mixed modes answer ``is_mixed``, so both used to be described by the
sentence above -- which meant the menu offered a card three times with two of
the entries reading identically. A dropdown cannot express a choice its labels
do not distinguish: somebody picking the second of two identical rows has no way
to know which they got, and a user who set out to configure Conservative
reported ending up somewhere else entirely.
"""


def describe_device(device) -> str:
    """One line naming a device and what it will do with the model.

    The three entries a card gets have to read differently from each other,
    because the label is the whole of what the menu communicates -- see
    :data:`CONSERVATIVE_TRUTH`.
    """
    import mc_llm_sycl
    from prompt_master.inference.device_detection import describe

    try:
        name = getattr(device, "name", "GPU")
        if mc_llm_sycl.is_sycl_device(device):
            return mc_llm_sycl.describe(device)
        if is_minimum_device(device):
            return f"{name} — {MINIMUM_TRUTH}"
        if getattr(device, "is_conservative", False):
            return f"{name} — {CONSERVATIVE_TRUTH}"
        if getattr(device, "is_mixed", False):
            return f"{name} — {MIXED_TRUTH}"
        if getattr(device, "is_cpu", False):
            return describe(device)
        return f"{name} — GPU / VRAM Only: the whole model resident on the card"
    except Exception:
        return getattr(device, "name", "unknown device")


def device_token(device) -> str:
    """A device's identity as one string — mode and index, not index alone.

    Mixed Minimum needs a spelling of its own here even though it shares
    Aggressive's ``mode``: the menu stores a token, and two entries that
    stringify identically are two entries a dropdown cannot tell apart.
    """
    import mc_llm_sycl
    from prompt_master.inference.device_detection import device_token as token

    if mc_llm_sycl.is_sycl_device(device):
        return mc_llm_sycl.token(device)
    if is_minimum_device(device):
        return f"{MINIMUM_PREFIX}:{int(device.physical_index)}"
    return token(device)


def device_for_token(value, offered=None):
    """The detected device ``value`` names, or None when nothing matches."""
    import mc_llm_sycl
    from prompt_master.inference.device_detection import device_for_token as resolve

    found = devices() if offered is None else offered
    text = str(value or "").strip().casefold()
    if mc_llm_sycl.parse_token(text) is not None:
        return mc_llm_sycl.device_for_token(text, found)
    # Every other token is answered from the devices that are not Intel. The
    # vendored resolver matches on the bare index and the mode, and an Intel
    # device carries ``0`` and ``gpu`` like the first CUDA card does -- so
    # ``gpu:0`` on a machine with no NVIDIA card would have quietly answered
    # with the Arc, which is the collision design intent invariant I-3 forbids.
    found = [device for device in found if not mc_llm_sycl.is_sycl_device(device)]
    if text.startswith(f"{MINIMUM_PREFIX}:"):
        try:
            wanted = int(text.split(":", 1)[1])
        except (TypeError, ValueError):
            return None
        for device in found:
            if is_minimum_device(device) and int(device.physical_index) == wanted:
                return device
        return None
    return resolve(text, found)


def configured_device():
    """The device the state file already names, if it is still in the machine.

    What ``record`` falls back to when the caller does not name a device.
    Recording a runtime is not a device decision -- pressing Detect answers
    "which llama-server", and answering "and put the weights back on the card"
    with it is how a mixed-mode install silently became a full offload.
    """
    # Deliberately not importing ``device_for_token`` from the vendored module
    # here: this module wraps it to understand Mixed Minimum's token, and a
    # local import of the vendored one shadows that wrapper inside this
    # function -- which reads a Minimum installation back as Aggressive.
    from prompt_master.core.config import read_json
    from prompt_master.inference.device_detection import recorded_mode

    paths = mc_llm_paths.app_paths()
    try:
        state = read_json(paths.state_file)
    except (OSError, ValueError):
        return None
    index = (state or {}).get("gpu_index")
    if index is None:
        return None

    mode = recorded_mode(state.get("mode", ""), state.get("gpu_device", ""),
                         state.get("gpu_layers", ""))
    # The backend before the mode: an Intel device records ``gpu`` as its mode
    # like any full offload, and ``gpu:0`` would read back as whichever CUDA
    # card is numbered zero.
    import mc_llm_sycl

    if mc_llm_sycl.backend_of_state(state) == mc_llm_sycl.BACKEND_SYCL:
        try:
            return device_for_token(f"{mc_llm_sycl.TOKEN_PREFIX}:{int(index)}", devices())
        except (TypeError, ValueError):
            return None
    # Recovered explicitly, because Minimum and Aggressive share a mode: without
    # this a restart would read the state back as Aggressive and quietly fill
    # the card somebody had asked to keep nearly empty.
    if state.get("expert_minimum"):
        try:
            found = device_for_token(f"{MINIMUM_PREFIX}:{int(index)}", devices())
        except (TypeError, ValueError):
            found = None
        if found is not None:
            return found
    try:
        return device_for_token(f"{mode}:{int(index)}", devices())
    except (TypeError, ValueError):
        return None


_ANY_DEVICE = re.compile(r"\b(?:CUDA|GPU|ROCM|HIP|SYCL|VULKAN|METAL)\d+\b", re.I)
"""One enumerated offload device in ``--list-devices`` output."""

_DEVICE_LISTING = re.compile(r"available\s+devices", re.I)
"""The heading llama.cpp prints before that list, empty or not.

Required before an empty list is read as "there is no card". Output this does
not recognise at all is not evidence of anything -- a future llama.cpp is
allowed to word its listing differently, and the answer to that must be "I
could not tell", never "you have no GPU".
"""

LIST_DEVICES_TIMEOUT = 30.0

_enumerated: dict[tuple, "bool | None"] = {}
"""``--list-devices`` answers, keyed by the build that gave them.

Keyed on size and modification time as well as path, so that adopting or
re-downloading a runtime -- which is exactly what somebody does to fix a build
with no CUDA backend in it -- is not answered out of the old build's cache.

**Only affirmative answers are kept.** "This build lists a device" is a fact
about the build and cannot stop being true while the file is unchanged. "It
listed none" is not the same kind of fact: this probe inherits the environment
on purpose, so the answer also depends on what the driver was willing to show
at that moment -- a card held by another process, a transient driver state, a
``CUDA_VISIBLE_DEVICES`` in whatever shell started the WebUI. Caching that
turns one unlucky probe into every language-model start for the rest of the
session running on the processor, which is a machine going from ninety tokens
a second to fourteen with nothing in the log to say why it did not recover.

The probe costs one short subprocess per server start, which is nothing beside
the model load that follows it, so re-asking is cheap and being wrong is not.
"""


def enumerates_a_device(executable) -> "bool | None":
    """Whether this llama.cpp build can see any offload device at all.

    Three answers, and the third is the one that matters::

        True   it listed one
        False  it printed its listing and the listing was empty
        None   it could not be asked, or said something unrecognisable

    ``None`` is not a negative and callers must not treat it as one. Refusing a
    card because a probe failed to run would be a worse bug than the one this
    exists to prevent.

    Deliberately not the vendored :func:`list_llama_devices`. That one sets
    ``CUDA_VISIBLE_DEVICES`` to a single physical index to learn what llama.cpp
    calls that card, and it raises the same exception for "no devices" as for
    "output I could not parse". This asks a different question -- what will the
    server see when it starts -- so it inherits the environment unchanged, and
    it separates those two cases because the right response to them is
    opposite.
    """
    try:
        stamp = Path(str(executable)).stat()
        key = (str(executable), stamp.st_mtime_ns, stamp.st_size)
    except OSError:
        return None
    if key in _enumerated:
        return _enumerated[key]
    try:
        found = subprocess.run(  # noqa: S603 - the runtime this extension starts
            [str(executable), "--list-devices"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=LIST_DEVICES_TIMEOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        logger.debug("Model Chain: could not ask %s which devices it sees", executable,
                     exc_info=True)
        return None
    if found.returncode != 0:
        # It ran and refused. That is not an answer about devices.
        return None
    text = "\n".join((found.stdout or "", found.stderr or ""))
    if _ANY_DEVICE.search(text):
        _enumerated[key] = True
        return True
    if not _DEVICE_LISTING.search(text):
        return None
    # Said out loud rather than returned quietly. This answer is what takes a
    # card off the command line, and somebody whose language model has just
    # dropped to processor speed is owed the reason where they are looking.
    logger.info(
        "Model Chain: %s listed no offload device this time. That is asked again on the "
        "next start rather than remembered, because it depends on what the driver would "
        "show at that moment as much as on the build",
        executable)
    return False


def _runtime_for_device(paths, path: Path, chosen) -> Path:
    """The llama.cpp build ``chosen`` can actually be selected on.

    Section 14 already allows a machine to hold more than one family at once --
    a 5090 wants the CUDA 13 build, a 3090 wants CUDA 12, and they cannot share
    a directory, so :func:`runtime_directory` gives the second one its own.
    What was missing is anybody *reading* that back: :func:`record` wrote down
    whichever executable it was handed beside whichever card was chosen, and a
    mismatched pair is not a slow language model, it is no language model.
    llama.cpp refuses ``--device CUDA0`` during argument parsing, before the
    model is opened, so every reply on every model and every engine dies the
    same way until somebody edits the state file.

    The rule is deliberately asymmetric, because the hardware is:

    * **A card** needs its own family. A CUDA 12 build cannot drive a card the
      manifest pins to CUDA 13, and neither can the processor's build.
    * **The processor** needs nothing in particular. ``--device none`` is a
      CUDA build's business as much as a CPU build's, and demanding a separate
      download to run on the processor would be a new refusal where there was
      never a problem.

    An unmarked directory is left alone. That is an installation made before
    the family marker existed, not a wrong one, and :func:`family_in` says so.
    """
    import mc_llm_runtime_components as pinned
    import mc_llm_sycl

    if chosen.is_cpu:
        return path
    wanted = pinned.runtime_component_id(chosen)
    holds = family_in(path.parent)
    if not holds or holds == wanted:
        return path

    installed = runtime_families(paths.root)
    server = installed.get(wanted)
    if server is None and mc_llm_sycl.is_sycl_device(chosen):
        # Section 13's first sentence: the hardware is here and the build for
        # it is not, and the button to press is named.
        raise SetupError(f"{mc_llm_sycl.HARDWARE_WITHOUT_RUNTIME} This installation's "
                         f"{path.parent.name} directory holds the {holds} build, which has "
                         f"no SYCL backend in it.")
    if server is None:
        raise SetupError(
            f"{chosen.name} needs the {wanted} build of llama.cpp and this installation "
            f"has {holds}. Press Download with {chosen.name} selected — it is fetched "
            f"into a directory of its own, so the build you already have is kept and "
            f"switching between them costs nothing after that."
        )
    found = Path(server).resolve()
    logger.info("Model Chain: %s needs %s, so the runtime recorded for it is that build "
                "rather than the %s build the installation holds", chosen.name, wanted, holds)
    return found


def record(executable: str | Path, device=None, role: str = "") -> dict:
    """Write ``executable`` into the state file as this install's runtime.

    ``role`` writes the same choices as that role's overrides instead of as the
    installation's, so Creative and Spatial can be pointed at different builds
    on different cards. An empty role -- every caller that existed before roles
    did -- writes exactly where it always wrote.

    Merges rather than replaces. A state file that already names a model and a
    projector keeps them: fixing a missing runtime must not cost somebody the
    model they had already chosen.

    The llama.cpp device token is probed by running the executable, exactly as
    ``installer.write_state`` does, because the mapping from a physical GPU
    index to llama.cpp's own ``CUDA0`` naming is not something to guess at. A
    probe that fails falls back to the conventional token and says so in the
    log rather than refusing to record a runtime that is otherwise fine.
    """
    import mc_llm_runtime_components as pinned
    import mc_llm_sycl
    from prompt_master.core.config import atomic_write_json, read_json
    from prompt_master.inference.device_detection import (CPU_DEVICE, NO_OFFLOAD,
                                                          list_llama_devices)
    from prompt_master.provisioning.installer import DEFAULT_CONTEXT_SIZE, FULL_OFFLOAD

    runtime_component_id = pinned.runtime_component_id
    paths = mc_llm_paths.app_paths()
    path = (mc_llm_files.to_path(executable) or Path("")).resolve()
    if not path.is_file():
        raise SetupError(f"There is no llama-server at {path}")
    try:
        relative = paths.contained(paths.record(path))
    except ValueError:
        raise SetupError(
            f"{path} is outside the LLM data directory ({paths.root}). The runtime is a "
            f"program this extension starts, so it has to live inside that directory — use "
            f"the button above to copy it in."
        ) from None
    if relative != path:
        raise SetupError(f"{path} could not be recorded relative to {paths.root}")

    chosen = device or configured_device() or preferred_device()
    # The build that will actually be started has to be one this card can be
    # selected on. Recording the pair without checking is what produced an
    # installation that could not generate at all: the processor's build was in
    # ``runtime/``, a card was chosen beside it, and every start after that
    # handed ``--device CUDA0`` to a llama-server with no CUDA backend in it.
    path = _runtime_for_device(paths, path, chosen)
    try:
        relative = paths.contained(paths.record(path))
    except ValueError:
        raise SetupError(
            f"{path} is outside the LLM data directory ({paths.root})."
        ) from None

    try:
        state = read_json(paths.state_file)
    except (OSError, ValueError):
        state = {}

    if chosen.is_cpu:
        token, token_name, layers = CPU_DEVICE, chosen.name, NO_OFFLOAD
    elif mc_llm_sycl.is_sycl_device(chosen):
        # Validated by running the build, never assumed from the hardware
        # being present (design intent section 7.4). A SYCL token recorded
        # beside a build that cannot see the device would refuse ``--device
        # SYCL0`` at every start, and a recording refused here leaves the
        # working placement in place with the cause in front of the person
        # who can fix it.
        try:
            token, token_name = mc_llm_sycl.validate_runtime(path, chosen)
        except mc_llm_sycl.SyclError as exc:
            raise SetupError(str(exc)) from None
        layers = FULL_OFFLOAD
    else:
        try:
            token, token_name = list_llama_devices(path, chosen.physical_index)
        except Exception:
            if enumerates_a_device(path) is False:
                # The probe ran, exited cleanly, and said there is no CUDA
                # device. That is an answer, not a failed question, and writing
                # ``CUDA0`` over it produces a state file that cannot start:
                # llama.cpp refuses the argument before it opens the model, so
                # every reply on every model and every engine dies at
                # ``invalid device: CUDA0`` until somebody edits the JSON. The
                # recording is refused instead, which leaves the working
                # placement in place and puts the cause in front of the person
                # who can fix it.
                raise SetupError(
                    f"{path.name} cannot see {chosen.name}. It started and reported no "
                    f"device to offload to, so recording that card would write a setting "
                    f"this runtime refuses at startup. That is a runtime build with no "
                    f"CUDA backend beside it, or a CUDA_VISIBLE_DEVICES in the "
                    f"environment hiding the card — use Download to fetch the build for "
                    f"this card, or choose the processor."
                ) from None
            token, token_name = "CUDA0", chosen.name
            logger.warning("Model Chain: could not ask llama-server which devices it sees; "
                           "assuming CUDA0", exc_info=True)
        layers = NO_OFFLOAD if chosen.is_mixed else FULL_OFFLOAD

    chosen_values = {
        "runtime": paths.record(path),
        "runtime_id": runtime_component_id(chosen),
        "mode": chosen.mode,
        "gpu_index": chosen.physical_index,
        "gpu_uuid": chosen.uuid,
        "gpu_name": chosen.name,
        "gpu_device": token,
        "gpu_device_name": token_name,
        "gpu_layers": str(layers),
        # Which backend the token above belongs to. ``SYCL0`` and ``CUDA0``
        # are different namespaces, and this is what tells a reader of the
        # state file which one it is looking at without parsing the token.
        "compute_backend": (mc_llm_sycl.BACKEND_CPU if chosen.is_cpu
                            else mc_llm_sycl.BACKEND_SYCL if mc_llm_sycl.is_sycl_device(chosen)
                            else mc_llm_sycl.BACKEND_CUDA),
        # Beside ``mode`` rather than inside it. The mode stays
        # ``mixed_aggressive`` so every lifecycle rule keeps treating this as
        # what it is -- see :func:`minimum_device` -- and this is the one bit
        # that says where the placement ladder starts.
        "expert_minimum": is_minimum_device(chosen),
    }

    import mc_llm_roles

    if mc_llm_roles.named(role):
        # The role's own hardware, left alongside the installation's rather than
        # replacing it: the shared configuration is still what every other mode
        # runs on, and is still what the *other* role inherits.
        mc_llm_roles.apply(state, role, chosen_values, keys=mc_llm_roles.STATE_FIELDS)
    else:
        state.update(chosen_values)
        state.setdefault("model", "")
        state.setdefault("mmproj", "")
        state.setdefault("context_size", DEFAULT_CONTEXT_SIZE)

    paths.data.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.state_file, state)
    return state


def record_model(model, projector=None, role: str = "") -> dict:
    """Point ``role`` at its own GGUF, leaving the installation's alone.

    The other half of a split, and the half the design intent's own example is
    about: a large backbone for the writer and a small instruction-follower for
    the Composer. Without it a role can be given its own card and its own
    placement and is still reading the installation's weights.

    ``source`` is written manual alongside the path, and that is not a detail.
    The managed selection lives in the same state file and a role that
    overrode only the path would still resolve the installation's managed
    profile -- so a hand-picked 4B GGUF would run with a 26B backbone's context
    and cache types, which is precisely the mismatch this feature exists to let
    somebody avoid.
    """
    import mc_llm_roles
    from prompt_master.core.config import atomic_write_json, read_json

    chosen = mc_llm_roles.named(role)
    if not chosen:
        raise SetupError("record_model is for a role; the installation's model is "
                         "recorded by prompt_master.inference.model_choice.")
    paths = mc_llm_paths.app_paths()
    try:
        state = read_json(paths.state_file)
    except (OSError, ValueError):
        state = {}
    mc_llm_roles.apply(state, chosen, {
        "model": paths.record(Path(model)),
        "mmproj": paths.record(Path(projector)) if projector is not None else None,
        "source": "manual",
        "managed_model_id": None,
        "managed_profile": None,
        "managed_profile_version": None,
    }, keys=mc_llm_roles.STATE_FIELDS)
    paths.data.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.state_file, state)
    return state


def forget_role(role: str) -> dict:
    """Drop ``role``'s hardware overrides so it follows the installation again.

    The way back from a split, and the state every role starts in. Nothing is
    stopped here: the registry notices at the next request that both roles
    resolve to one identity and hands back one server.
    """
    import mc_llm_roles
    from prompt_master.core.config import atomic_write_json, read_json

    paths = mc_llm_paths.app_paths()
    try:
        state = read_json(paths.state_file)
    except (OSError, ValueError):
        state = {}
    mc_llm_roles.clear(state, role)
    paths.data.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.state_file, state)
    return state
