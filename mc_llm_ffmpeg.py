"""ffmpeg and ffprobe for llama-server, so a conversation can carry a video.

llama.cpp b13007 reads a video sent in a chat request (``input_video``) by
running two programs beside itself: ``ffprobe`` for the video's size, rate and
length, and ``ffmpeg`` for its frames (``tools/mtmd/mtmd-helper-video-ffmpeg.cpp``).
It finds them on the ``PATH`` or in the folder ``--video-ffmpeg-dir`` names,
and the llama.cpp release archives this extension installs carry neither -- so
without this a video request is refused by the server with *Failed to load
image or audio file*, though ``/props`` says the model takes video.

On Windows the Setup installs one pinned build, once, the way it installs
llama.cpp itself: the archive's size and SHA-256 are below, the verified
downloader fetches it, and only ``ffmpeg.exe`` and ``ffprobe.exe`` (with the
build's licence and readme) are kept, in a folder of their own beside the
llama.cpp runtimes. Every llama-server start then names that folder. Elsewhere
nothing is downloaded: ffmpeg from the system's package manager is found on
the ``PATH``, which llama-server inherits.

The build is Gyan Doshi's *essentials* release of FFmpeg 8.1.2 for Windows x64
(``github.com/GyanD/codexffmpeg``, the builds ffmpeg.org links for Windows):
static executables, so the two files are the whole install. It is a download
the user starts from the Setup, never something this repository carries.
"""

from __future__ import annotations

import logging
import shutil
import sys
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

FFMPEG_RELEASE = "8.1.2"
"""The FFmpeg release the Setup installs. See the module docstring."""

COMPONENT_ID = "ffmpeg-windows"

ARCHIVE = f"ffmpeg-{FFMPEG_RELEASE}-essentials_build.zip"
URL = f"https://github.com/GyanD/codexffmpeg/releases/download/{FFMPEG_RELEASE}/{ARCHIVE}"
ARCHIVE_BYTES = 109_728_040
ARCHIVE_SHA256 = "db580001caa24ac104c8cb856cd113a87b0a443f7bdf47d8c12b1d740584a2ec"
"""The archive as it arrived when it was pinned (2026-12-09): the byte count
streamed and what those bytes hashed to. Inside it: ``ffmpeg.exe`` (101.9 MB),
``ffprobe.exe`` (101.7 MB) and ``ffplay.exe`` under ``bin``, ``LICENSE``,
``README.txt`` and the HTML docs -- of which only the first two programs and
the two texts are kept."""

DIRNAME = "runtime-ffmpeg"
"""The folder it is installed in, under the LLM data root beside the llama.cpp
runtimes (``runtime``, ``runtime-<family>``)."""

RELEASE_MARKER = ".ffmpeg-release"
"""A file in the folder naming the release it holds, written before the folder
is put in place. A folder without it is not one this module filled."""

PROGRAMS = ("ffmpeg", "ffprobe")
"""What llama-server runs, by the names it looks for."""

KEPT = ("LICENSE", "README.txt")
"""The build's own texts, kept beside the programs: the licence goes with them."""

VIDEO_DIR_FLAG = "--video-ffmpeg-dir"
"""llama-server's flag for the folder holding both programs (``common/arg.cpp``)."""

INSTALLED = "installed"
ON_PATH = "path"
MISSING = "missing"
UNAVAILABLE = "unavailable"


class FfmpegError(RuntimeError):
    """An install that could not be made, with the sentence to show for it."""


@dataclass(frozen=True)
class Found:
    """Where ffmpeg is for llama-server, if anywhere."""

    state: str
    directory: Path | None = None
    release: str = ""

    @property
    def ready(self) -> bool:
        return self.state in (INSTALLED, ON_PATH)


_lock = threading.Lock()
_installing = False


def _exe(name: str) -> str:
    return f"{name}.exe" if sys.platform == "win32" else name


def downloadable() -> bool:
    """Whether the pinned build runs here: Windows on x64, as the archive is."""
    import platform

    return sys.platform == "win32" and platform.machine().casefold() in ("amd64", "x86_64")


def component():
    """The pinned archive, in the shape the verified downloader takes."""
    from prompt_master.provisioning.manifest import Component

    return Component(component_id=COMPONENT_ID, url=URL,
                     destination=f"cache/downloads/{ARCHIVE}", size=ARCHIVE_BYTES,
                     sha256=ARCHIVE_SHA256, version=f"{FFMPEG_RELEASE}-essentials")


def directory() -> Path:
    """Where the Setup installs it. Creates nothing."""
    import mc_llm_paths

    return Path(mc_llm_paths.app_paths().root) / DIRNAME


def installed() -> Path | None:
    """The folder this module filled, when both programs are in it; else ``None``."""
    folder = directory()
    try:
        release = (folder / RELEASE_MARKER).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    if not release:
        return None
    for name in PROGRAMS:
        # The archive's names, and the bare ones a folder on another system has.
        if not any(_nonempty(folder / candidate) for candidate in (f"{name}.exe", name)):
            return None
    return folder


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def on_path() -> Path | None:
    """The folder on the ``PATH`` holding both programs, else ``None``.

    Both, from one folder: llama-server looks for each on its own, but a
    ``ffprobe`` from one install and an ``ffmpeg`` from another is a pair
    nobody chose, and one of them alone reads nothing.
    """
    found = [shutil.which(_exe(name)) or shutil.which(name) for name in PROGRAMS]
    if not all(found):
        return None
    folders = {Path(path).resolve().parent for path in found}
    return folders.pop() if len(folders) == 1 else None


def find() -> Found:
    """Where llama-server will find ffmpeg: the Setup's install first, then the PATH."""
    folder = installed()
    if folder is not None:
        try:
            release = (folder / RELEASE_MARKER).read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            release = ""
        return Found(INSTALLED, folder, release)
    folder = on_path()
    if folder is not None:
        return Found(ON_PATH, folder)
    return Found(MISSING if downloadable() else UNAVAILABLE)


def installing() -> bool:
    with _lock:
        return _installing


def launch_flags(capability_text: str = "") -> list[str]:
    """``--video-ffmpeg-dir <folder>`` for a start, when the Setup installed it.

    Only for a build whose help lists the flag, and only for the Setup's own
    folder: ffmpeg on the ``PATH`` is found by llama-server without being
    named, and a flag pointing at a ``PATH`` folder would be a path in the
    command line that says nothing new.
    """
    if VIDEO_DIR_FLAG not in str(capability_text or ""):
        return []
    folder = installed()
    return [VIDEO_DIR_FLAG, str(folder)] if folder is not None else []


def missing_sentence() -> str:
    """What a video press says while ffmpeg is not where llama-server looks."""
    if downloadable():
        return ("Video needs ffmpeg, which llama.cpp reads it with: install it under "
                "LLM Studio → Setup → Advanced → Video (a one-time download).")
    return ("Video needs ffmpeg and ffprobe on the PATH, which llama.cpp reads it with: "
            "install ffmpeg with this system's package manager.")


def status() -> dict:
    """The Setup's line for it, and the state behind it."""
    found = find()
    if found.state == INSTALLED:
        message = f"ffmpeg {found.release or FFMPEG_RELEASE} is installed for llama.cpp."
    elif found.state == ON_PATH:
        message = "ffmpeg is on the PATH, and llama.cpp uses it from there."
    elif found.state == MISSING:
        message = (f"Not installed. Videos in a conversation need it: one download of "
                   f"{ARCHIVE_BYTES / 1e6:.0f} MB, ffmpeg {FFMPEG_RELEASE} for Windows.")
    else:
        message = ("Not found. Install ffmpeg with this system's package manager; llama.cpp "
                   "finds it on the PATH.")
    return {"state": found.state, "release": found.release, "message": message,
            "installing": installing(), "offer_install": found.state == MISSING}


def install(on_status=None, on_progress=None) -> Path:
    """Download the pinned build, keep the two programs, and put them in place.

    The same verified download every llama.cpp build is fetched with (size and
    SHA-256 checked, resumed after a drop), then the two programs and the two
    texts out of the archive into a folder beside the destination, the release
    marker written, and the folder swapped in by the same rename the llama.cpp
    runtimes are -- so a failed install leaves whatever was there before. The
    archive is removed once the folder is in place: 110 MB nobody reads again.
    One install at a time; a second press while one runs is refused.
    """
    global _installing

    if not downloadable():
        raise FfmpegError("The pinned ffmpeg build is for Windows x64. Install ffmpeg with "
                          "this system's package manager instead; llama.cpp finds it on the "
                          "PATH.")
    with _lock:
        if _installing:
            raise FfmpegError("ffmpeg is already being installed.")
        _installing = True
    try:
        return _install(on_status or (lambda _text: None), on_progress or (lambda _f: None))
    finally:
        with _lock:
            _installing = False


def _install(say, tick) -> Path:
    import mc_llm_paths
    import mc_llm_setup
    from prompt_master.provisioning.downloader import download as fetch

    paths = mc_llm_paths.app_paths()
    paths.create_managed_dirs()
    pinned = component()
    say(f"Downloading ffmpeg {FFMPEG_RELEASE}…")
    archive = fetch(pinned, paths.contained(pinned.destination),
                    lambda done, total: tick(0.9 * done / max(total, 1)))
    say("Unpacking ffmpeg…")
    destination = directory()
    incoming = destination.parent / f".{DIRNAME}.incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    try:
        incoming.mkdir(parents=True)
        _unpack(Path(archive), incoming)
        (incoming / RELEASE_MARKER).write_text(FFMPEG_RELEASE, encoding="utf-8")
        mc_llm_setup._replace_directory(incoming, destination)
    except (OSError, zipfile.BadZipFile) as exc:
        raise FfmpegError(f"ffmpeg could not be unpacked ({exc.__class__.__name__}).") from None
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    try:
        Path(archive).unlink()
    except OSError:
        logger.debug("Model Chain: could not remove the ffmpeg archive", exc_info=True)
    if installed() is None:
        raise FfmpegError("The ffmpeg archive held no ffmpeg and ffprobe.")
    tick(1.0)
    logger.info("Model Chain: ffmpeg %s installed for llama.cpp's video input", FFMPEG_RELEASE)
    return destination


def _unpack(archive: Path, into: Path) -> None:
    """The two programs and the two texts, flat into ``into``. Nothing else."""
    wanted = {f"{name}.exe".casefold(): f"{name}.exe" for name in PROGRAMS}
    texts = {name.casefold(): name for name in KEPT}
    found = set()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir():
                continue
            parts = member.filename.replace("\\", "/").split("/")
            name = parts[-1].casefold()
            # The programs from the archive's bin folder, the texts from its top.
            if name in wanted and len(parts) >= 2 and parts[-2].casefold() == "bin":
                target = wanted[name]
            elif name in texts and len(parts) == 2:
                target = texts[name]
            else:
                continue
            with bundle.open(member) as source, (into / target).open("wb") as written:
                shutil.copyfileobj(source, written, 1024 * 1024)
            found.add(target)
    missing = [f"{name}.exe" for name in PROGRAMS if f"{name}.exe" not in found]
    if missing:
        raise FfmpegError(f"The ffmpeg archive has no {' or '.join(missing)}.")
