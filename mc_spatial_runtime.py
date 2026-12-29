"""Enhanced deep vision's worker: installed, started, placed and stopped here.

docs/30-spatial.md, section 10. The worker (``spatial_worker/worker.py``) runs
pose and depth through OpenVINO on an interpreter of its own: a venv of the
Python Forge runs on, with OpenVINO and NumPy unpacked into it from wheels this
repository names, sizes and hashes (``spatial_worker/manifest.json``). No
package manager, as every other runtime here: there is no index to resolve
against and nothing that can send an install somewhere else.

Where it runs, decided at each call
-----------------------------------
The language model on the Arc (``mc_llm_setup_panel.current_place()`` starting
``sycl:``) means the CPU. Otherwise the Arc, which the worker checks against the
CPU the first time each job runs there, keeping the CPU for a job that does not
compile or does not agree. A model moved onto the Arc later moves the next call
to the CPU, and the worker lets go of what it compiled there.

Memory
------
The Arc's allocations are system RAM, so the worker is admitted to the RAM side
of the broker (``mc_broker.admit_host_ram``) before it starts, at a planning
budget of 2 GB, never refused, and its measured peak is written to the log as it
grows. It is not started while Enhanced deep vision is off, and is stopped when
it is turned off.

The doors it is ended by are the other workers': the extension's unload, atexit,
chained SIGINT and SIGTERM, the pipe, and the OS (a Windows job object with
kill-on-close, ``PR_SET_PDEATHSIG`` on Linux), the last proved at this end.

Nothing it logs names a path, a picture or anything anybody wrote.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

logger = logging.getLogger("model_chain")
"""Handler is attached once, in mc_memory."""

KIND = "spatial"
LABEL = "Enhanced deep vision"

START_TIMEOUT = 180.0
"""Importing OpenVINO from a cold file cache. The models compile at their first job."""

JOB_TIMEOUT = 240.0
"""A first job on the Arc compiles there, compiles on the CPU and runs both."""

STOP_TIMEOUT = 10.0
INSTALL_TIMEOUT = 600.0

PLAN_BYTES = 2 * 1024 ** 3
"""docs/30 §10: the worker's planning budget in system RAM."""

PEAK_STEP = 128 * 1024 ** 2
"""The peak is logged again when it has grown by this much."""

CONTAINMENT = {"windows": "job", "linux": "pdeathsig"}
JOB_KILL_ON_CLOSE = 0x00002000
JOB_EXTENDED_LIMIT_INFORMATION = 9

USER_AGENT = "ModelChain-Spatial"
CHUNK = 1024 * 256
DOWNLOAD_TIMEOUT = 60.0
ONNX_FIRST_BYTE = b"\x08"
"""An ONNX file is a protobuf whose first field is ``ir_version``, a varint: 0x08."""

_lock = threading.RLock()
_process = None
_handshake = None
_job_handle = None
_installed_hooks = False
_peak = 0
_progress = {"running": False, "text": "", "fraction": 0.0, "error": ""}
_progress_lock = threading.Lock()


class SpatialRuntimeError(RuntimeError):
    """Enhanced deep vision's worker could not be used. Its message is a sentence
    that may be shown, and names no path."""


def _protocol():
    from spatial_worker import worker

    return worker


# --------------------------------------------------------------------------- #
# Where things are
# --------------------------------------------------------------------------- #


def extension_root() -> Path:
    return Path(__file__).resolve().parent


def root() -> Path:
    import mc_spatial_store

    return mc_spatial_store.root()


def runtime_root() -> Path:
    return root() / "runtime"


def environment_root() -> Path:
    return runtime_root() / "env"


def models_root() -> Path:
    return runtime_root() / "models"


def record_path() -> Path:
    return runtime_root() / "installed.json"


def pins_path() -> Path:
    """The models' digests as first fetched on this machine. Kept beside the
    runtime, not in it, so a reinstall is checked against them."""
    return root() / "runtime-pins.json"


def staging_root() -> Path:
    return root() / ".staging"


def downloads_root() -> Path:
    """Files that passed their check, kept until an install succeeds, so Set up
    pressed again after a failure fetches only what is missing."""
    return root() / ".downloads"


def cache_root() -> Path:
    """OpenVINO's compiled-model cache (docs/30 §10)."""
    return root() / ".ov-cache"


def worker_script() -> Path:
    return extension_root() / "spatial_worker" / "worker.py"


def manifest_path() -> Path:
    return extension_root() / "spatial_worker" / "manifest.json"


def interpreter_in(environment: Path) -> Path:
    return (environment / "Scripts" / "python.exe") if os.name == "nt" \
        else (environment / "bin" / "python")


# --------------------------------------------------------------------------- #
# The manifest and what is installed
# --------------------------------------------------------------------------- #


def manifest() -> dict:
    try:
        found = json.loads(manifest_path().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpatialRuntimeError(f"{LABEL}'s manifest could not be read "
                                  f"({exc.__class__.__name__}).") from None
    if not isinstance(found, dict) or int(found.get("schema") or 0) != 1:
        raise SpatialRuntimeError(f"{LABEL}'s manifest is a newer schema than this build "
                                  f"reads.")
    return found


def current_platform() -> tuple:
    import mc_voice_models

    return mc_voice_models.current_platform()


def platform_entry() -> "dict | None":
    """The wheels for this system and this Python, or None."""
    system, machine, python = current_platform()
    for entry in (manifest().get("runtime") or {}).get("platforms") or ():
        if (entry.get("system") == system and machine in (entry.get("machines") or ())
                and entry.get("python") == python):
            return entry
    return None


def closure_id(entry: dict) -> str:
    """A fingerprint of exactly which wheels and models an install holds, so a
    changed manifest reads as an install from an earlier build."""
    parts = [str(entry.get("id") or "")]
    parts += [f"{item['filename']}:{item['sha256']}" for item in entry.get("artifacts") or ()]
    for name, model in sorted((manifest().get("models") or {}).items()):
        if model.get("required"):
            # The file, not where it came from: a mirror of the same bytes is the
            # same install.
            what = model.get("sha256") or ",".join(sources(model))
            parts.append(f"{name}:{what}:{model.get('member')}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def installed() -> dict:
    try:
        found = json.loads(record_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def model_paths() -> dict:
    """The worker's model files by role, as installed."""
    found = {}
    for name, model in (manifest().get("models") or {}).items():
        path = models_root() / str(model.get("local_name") or "")
        if path.is_file():
            found[name] = path
    return found


def ready() -> bool:
    """Installed by this build, with every required model on disk."""
    try:
        entry = platform_entry()
        record = installed()
        if entry is None or not record or record.get("closure") != closure_id(entry):
            return False
        if not interpreter_in(environment_root()).exists():
            return False
        have = model_paths()
        return all(name in have for name, model in (manifest().get("models") or {}).items()
                   if model.get("required"))
    except Exception:
        logger.debug("Model Chain: could not read the spatial runtime", exc_info=True)
        return False


def download_bytes() -> int:
    entry = platform_entry() or {}
    total = sum(int(item.get("bytes") or 0) for item in entry.get("artifacts") or ())
    for model in (manifest().get("models") or {}).values():
        if model.get("required"):
            total += int(model.get("about_bytes") or 0)
    return total


def _bytes_label(value: int) -> str:
    import mc_voice_models

    return mc_voice_models._bytes_label(int(value))


def status() -> dict:
    """What the room's Settings draws. Reads files and starts nothing."""
    with _progress_lock:
        progress = dict(_progress)
    try:
        entry = platform_entry()
    except SpatialRuntimeError as exc:
        return {"supported": False, "ready": False, "message": str(exc),
                "progress": progress, "running": running()}
    if entry is None:
        system, machine, python = current_platform()
        return {"supported": False, "ready": False, "running": False, "progress": progress,
                "message": (f"{LABEL} has no runtime for Python {python} on {system} "
                            f"{machine}. It needs Python 3.11 to 3.14 on x86-64.")}
    record = installed()
    fresh = ready()
    if fresh:
        message = (f"Installed: OpenVINO {record.get('openvino') or '?'}, "
                   f"{len(model_paths())} models")
    elif record:
        message = "Installed by an earlier build, and needs installing again"
    else:
        message = f"Not installed: about {_bytes_label(download_bytes())} to download"
    with _lock:
        device = dict(_handshake or {})
    return {"supported": True, "ready": fresh, "message": message, "progress": progress,
            "running": running(), "bytes": download_bytes(),
            "devices": device.get("devices") or [], "gpu_name": device.get("gpu_name") or "",
            "openvino": record.get("openvino") or ""}


# --------------------------------------------------------------------------- #
# Installing
# --------------------------------------------------------------------------- #


def progress() -> dict:
    with _progress_lock:
        return dict(_progress)


def _say(text: str, fraction: "float | None" = None) -> None:
    with _progress_lock:
        _progress["text"] = text
        if fraction is not None:
            _progress["fraction"] = max(0.0, min(1.0, float(fraction)))
    logger.info("Model Chain: %s install — %s", LABEL, text)


def install_in_background(after=None) -> dict:
    """Start an install on a thread of its own and answer at once. A second press
    while one runs is answered with the one running. ``after()`` is called once the
    install has succeeded (Settings' one-click Set up turns the tools on with it)."""
    with _progress_lock:
        if _progress.get("running"):
            return dict(_progress)
        _progress.update(running=True, text="Starting…", fraction=0.0, error="")
    threading.Thread(target=_install_quietly, args=(after,), name="mc-spatial-install",
                     daemon=True).start()
    return progress()


def _install_quietly(after=None) -> None:
    try:
        install()
    except Exception:
        return
    if after is not None:
        try:
            after()
        except Exception:
            logger.debug("Model Chain: what follows the spatial install failed",
                         exc_info=True)


def install() -> dict:
    """Fetch, build, prove and promote. Nothing outside the staging folder is
    touched until every byte is checked and the runtime has run a model."""
    with _progress_lock:
        _progress.update(running=True, error="")
    staging = staging_root()
    try:
        entry = platform_entry()
        if entry is None:
            raise SpatialRuntimeError(status()["message"])
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        artifacts = list(entry.get("artifacts") or ())
        total = max(sum(int(item.get("bytes") or 0) for item in artifacts), 1)
        done = 0
        for index, item in enumerate(artifacts, start=1):
            _say(f"Downloading {index} of {len(artifacts)}: {item['filename']} "
                 f"({_bytes_label(int(item.get('bytes') or 0))})", 0.45 * done / total)
            base = done

            def report(received, base=base):
                _say_fraction(0.45 * (base + received) / total)

            fetch([str(item["url"])], item["filename"], item["sha256"],
                  int(item.get("bytes") or 0), report, label=item["filename"])
            done += int(item.get("bytes") or 0)

        _say("Building the runtime…", 0.47)
        _build_environment(staging, entry, downloads_root())

        digests = _fetch_models(staging)

        _say("Checking that OpenVINO runs on this machine…", 0.95)
        report = _selftest(interpreter_in(staging / "env"))

        _say("Finishing…", 0.98)
        stop("its runtime is being replaced")
        _promote(staging, entry, report, digests)
        shutil.rmtree(downloads_root(), ignore_errors=True)
        _say(f"{LABEL} is installed.", 1.0)
        logger.info("Model Chain: %s is installed — OpenVINO %s, NumPy %s, devices %s",
                    LABEL, report.get("openvino"), report.get("numpy"),
                    ", ".join(report.get("devices") or ()) or "none")
        return status()
    except Exception as exc:
        sentence = (str(exc) if isinstance(exc, SpatialRuntimeError)
                    else f"The install stopped ({exc.__class__.__name__}).")
        with _progress_lock:
            _progress["error"] = sentence
        logger.warning("Model Chain: %s could not be installed — %s", LABEL, sentence)
        raise SpatialRuntimeError(sentence) from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        with _progress_lock:
            _progress["running"] = False


def _say_fraction(fraction: float) -> None:
    with _progress_lock:
        _progress["fraction"] = max(0.0, min(1.0, float(fraction)))


def download(url: str, destination: Path, sha256: str, size: int, report=None) -> str:
    """One file, kept only when it is what was expected. Written to ``.part`` and
    renamed after the check. Returns the digest of what arrived."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    received = 0
    ceiling = (size * 2) if size else 2 * 1024 ** 3
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                                   "Accept-Encoding": "identity"})
    name = destination.name
    try:
        with contextlib.closing(urllib.request.urlopen(request,
                                                       timeout=DOWNLOAD_TIMEOUT)) as answer:
            with open(partial, "wb") as handle:
                while True:
                    block = answer.read(CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    digest.update(block)
                    received += len(block)
                    if received > ceiling:
                        raise SpatialRuntimeError(f"{name} is far larger than expected. "
                                                  f"Nothing was installed.")
                    if report is not None:
                        report(received)
    except SpatialRuntimeError:
        partial.unlink(missing_ok=True)
        raise
    except Exception as exc:
        partial.unlink(missing_ok=True)
        reason = _reason(exc)
        raise DownloadError(f"{name} could not be downloaded ({reason}). Nothing was "
                            f"installed.", reason, reachable=_reached(exc)) from None
    found = digest.hexdigest()
    if received == 0 or (size and received != size) or (sha256 and found != sha256.lower()):
        partial.unlink(missing_ok=True)
        raise DownloadError(f"{name} is not the file this extension expects. Nothing "
                            f"was installed.", "it sent a different file")
    os.replace(partial, destination)
    return found


class DownloadError(SpatialRuntimeError):
    """One source that did not give the file: ``reason`` in a few words, and whether
    the host was reached at all."""

    def __init__(self, message: str, reason: str, reachable: bool = True):
        super().__init__(message)
        self.reason = reason
        self.reachable = reachable


def _reason(exc: BaseException) -> str:
    """Why a download failed, in words (a class name says nothing to the person
    reading Settings: Set up on Windows once said only *URLError*)."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return f"HTTP {code}"
    reason = getattr(exc, "reason", None)
    found = reason if isinstance(reason, BaseException) else exc
    if isinstance(found, socket.gaierror):
        return "the address could not be found"
    if isinstance(found, TimeoutError):
        return "it timed out"
    if isinstance(found, ssl.SSLCertVerificationError):
        return "its certificate could not be checked"
    if isinstance(found, ssl.SSLError):
        return "the secure connection failed"
    if isinstance(found, ConnectionRefusedError):
        return "the connection was refused"
    if isinstance(found, (ConnectionResetError, ConnectionAbortedError)):
        return "the connection was cut off"
    if type(found).__name__ in ("RemoteDisconnected", "IncompleteRead"):
        return "the connection was cut off"
    if isinstance(found, OSError):
        return "the network could not be reached"
    if isinstance(reason, str) and reason and "/" not in reason and "\\" not in reason:
        return reason[:80]
    return type(found).__name__


def _reached(exc: BaseException) -> bool:
    """False when the host never answered: no address, no route, no connection, a
    certificate nothing here trusts."""
    if isinstance(getattr(exc, "code", None), int):
        return True
    reason = getattr(exc, "reason", None)
    found = reason if isinstance(reason, BaseException) else exc
    if isinstance(found, (ConnectionResetError, ConnectionAbortedError)):
        return True
    return not isinstance(found, OSError)


def sources(model: dict) -> list:
    """Where a model may be fetched, in the order they are tried: the manifest's
    ``urls``, else its ``url``. Every source is held to the same digest."""
    found = [str(url) for url in (model.get("urls") or ()) if url]
    if not found and model.get("url"):
        found = [str(model["url"])]
    return found


def host_of(url: str) -> str:
    return urllib.parse.urlsplit(url).hostname or "?"


def _digest_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK * 4), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(urls: list, name: str, sha256: str, size: int, report=None,
          label: str = "", announce=None) -> Path:
    """One file into :func:`downloads_root`, from the first source that gives exactly
    it. A file already there that matches its pinned digest is used as it is.

    ``announce(host)``: called before a source after the first is tried, so the
    progress line can say where it is fetching from now."""
    kept = downloads_root() / name
    if sha256 and kept.is_file() and (not size or kept.stat().st_size == size) \
            and _digest_of(kept) == sha256.lower():
        if report is not None:
            report(kept.stat().st_size)
        logger.info("Model Chain: %s install — %s was already downloaded and checked",
                    LABEL, label or name)
        return kept
    failures = []
    for index, url in enumerate(urls):
        host = host_of(url)
        if index and announce is not None:
            announce(host)
        try:
            download(url, kept, sha256, size, report)
            return kept
        except DownloadError as error:
            failures.append((host, error))
            logger.info("Model Chain: %s install — %s did not come from %s (%s)%s", LABEL,
                        label or name, host, error.reason,
                        "; trying the next source" if index + 1 < len(urls) else "")
            if report is not None:
                report(0)
    said = "; ".join(f"{host}: {error.reason}" for host, error in failures)
    hint = ""
    if failures and not any(error.reachable for _, error in failures):
        hint = (" This machine could not reach " + ("it" if len(failures) == 1 else "any of them")
                + ": a firewall, a proxy or a DNS filter may be blocking "
                + ("it." if len(failures) == 1 else "them."))
    raise SpatialRuntimeError(f"{label or name} could not be downloaded ({said}). Nothing was "
                              f"installed.{hint}")


def _build_environment(staging: Path, entry: dict, wheels: "Path | None" = None) -> None:
    """A venv of this Python, without pip, with each checked wheel (from ``wheels``,
    the downloads folder) unpacked into it."""
    import venv

    import mc_voice_models

    environment = staging / "env"
    try:
        venv.EnvBuilder(with_pip=False, clear=True,
                        symlinks=(os.name != "nt")).create(environment)
    except Exception as exc:
        raise SpatialRuntimeError(f"The runtime's interpreter could not be made "
                                  f"({exc.__class__.__name__}). Nothing was "
                                  f"installed.") from None
    if not interpreter_in(environment).exists():
        raise SpatialRuntimeError("The runtime was made without an interpreter. Nothing was "
                                  "installed.")
    target = mc_voice_models.site_packages(environment)
    target.mkdir(parents=True, exist_ok=True)
    for item in entry.get("artifacts") or ():
        mc_voice_models._unpack_wheel((wheels or staging / "wheels") / item["filename"],
                                      target)
    for name in ("openvino", "numpy"):
        if not (target / name).exists():
            raise SpatialRuntimeError(f"The runtime has no {name} in it. Nothing was "
                                      f"installed.")


def _pins() -> dict:
    try:
        found = json.loads(pins_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _fetch_models(staging: Path) -> dict:
    """The required models, each checked against the digest the manifest pins (read
    from the publisher's file on 2026-12-18), else the one recorded when this machine
    first fetched it, else recorded now. Returns the digests."""
    pins = _pins()
    wanted = [(name, model) for name, model in (manifest().get("models") or {}).items()
              if model.get("required")]
    folder = staging / "models"
    folder.mkdir(parents=True, exist_ok=True)
    digests = {}
    for index, (name, model) in enumerate(wanted, start=1):
        start = 0.5 + 0.43 * (index - 1) / len(wanted)
        label = str(model.get("label") or name)
        line = f"Downloading model {index} of {len(wanted)}: {label}"
        _say(line, start)
        about = max(int(model.get("about_bytes") or 0), 1)

        def report(received, start=start, about=about):
            _say_fraction(start + 0.43 / len(wanted) * min(received / about, 1.0))

        def announce(host, line=line, start=start):
            _say(f"{line}, from {host}", start)

        urls = sources(model)
        if not urls:
            raise SpatialRuntimeError(f"{label} has no address to download it from. "
                                      f"Nothing was installed.")
        url = urls[0]
        pin = ({"sha256": model["sha256"], "bytes": model.get("bytes") or 0}
               if model.get("sha256") else pins.get(url) or {})
        kept_as = f"{name}-{Path(urllib.parse.urlsplit(url).path).name or 'model'}"
        fetched = fetch(urls, kept_as, str(pin.get("sha256") or ""),
                        int(pin.get("bytes") or 0), report, label=label, announce=announce)
        digest = str(pin.get("sha256") or "").lower() or _digest_of(fetched)
        digests[url] = {"sha256": digest, "bytes": fetched.stat().st_size}
        target = folder / str(model["local_name"])
        if model.get("member"):
            _extract(fetched, str(model["member"]), target)
        else:
            shutil.copyfile(fetched, target)
        with open(target, "rb") as handle:
            if handle.read(1) != ONNX_FIRST_BYTE:
                raise SpatialRuntimeError(f"{label} is not an ONNX model. Nothing was "
                                          f"installed.")
        logger.info("Model Chain: %s fetched %s — digest %s", LABEL, name,
                    "matched the manifest's" if model.get("sha256")
                    else "matched the one recorded before" if pin else "recorded")
    return digests


def _extract(archive: Path, member: str, target: Path) -> None:
    """The one file of that name in a publisher's zip, written under our own name
    (so nothing in the archive chooses where anything goes)."""
    try:
        with zipfile.ZipFile(archive) as bundle:
            matches = [info for info in bundle.infolist()
                       if not info.is_dir() and info.filename.replace("\\", "/")
                       .rsplit("/", 1)[-1] == member]
            if len(matches) != 1:
                raise SpatialRuntimeError(f"The model archive holds {len(matches)} files "
                                          f"named {member}. Nothing was installed.")
            with bundle.open(matches[0]) as source, open(target, "wb") as handle:
                shutil.copyfileobj(source, handle, CHUNK)
    except zipfile.BadZipFile:
        raise SpatialRuntimeError("A model archive could not be read. Nothing was "
                                  "installed.") from None


def _environment() -> dict:
    """The worker's environment: no CUDA device, no user site, nothing that points
    its imports anywhere else."""
    environ = {key: value for key, value in os.environ.items()
               if key not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    environ["CUDA_VISIBLE_DEVICES"] = ""
    environ["PYTHONNOUSERSITE"] = "1"
    environ["PYTHONIOENCODING"] = "utf-8"
    return environ


def _selftest(interpreter: Path) -> dict:
    try:
        result = subprocess.run(  # noqa: S603 - an interpreter and a script this module chose
            [str(interpreter), "-I", str(worker_script()), "--selftest"],
            capture_output=True, text=True, timeout=INSTALL_TIMEOUT, env=_environment(),
            cwd=str(extension_root()))
    except subprocess.TimeoutExpired:
        raise SpatialRuntimeError("The runtime's self-test did not finish. Nothing was "
                                  "installed.") from None
    try:
        report = json.loads((result.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise SpatialRuntimeError("The runtime did not say what it is. Nothing was "
                                  "installed.") from None
    if not report.get("ok"):
        logger.warning("Model Chain: %s's self-test said %s", LABEL,
                       str(report.get("error") or "nothing").split(":")[0])
        raise SpatialRuntimeError("OpenVINO would not run a model on this machine's CPU. "
                                  "Nothing was installed.")
    return report


def _promote(staging: Path, entry: dict, report: dict, digests: dict) -> None:
    record = {"closure": closure_id(entry), "platform": entry.get("id"),
              "openvino": report.get("openvino"), "numpy": report.get("numpy"),
              "devices": report.get("devices") or [], "gpu": report.get("gpu") or "",
              "installed": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": digests}
    (staging / "installed.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    shutil.rmtree(staging / "wheels", ignore_errors=True)
    target = runtime_root()
    old = target.with_name(target.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        os.replace(target, old)
    os.replace(staging, target)
    shutil.rmtree(old, ignore_errors=True)
    pins = _pins()
    pins.update(digests)
    pins_path().write_text(json.dumps(pins, indent=1), encoding="utf-8")


def uninstall() -> None:
    """The runtime, its models and its compiled-model cache. The sidecar, which is
    the pictures' spatial data, is kept."""
    stop("it is being removed")
    for folder in (runtime_root(), cache_root(), staging_root(), downloads_root()):
        shutil.rmtree(folder, ignore_errors=True)
    logger.info("Model Chain: %s's runtime was removed", LABEL)


# --------------------------------------------------------------------------- #
# Where it runs
# --------------------------------------------------------------------------- #


def wanted_device() -> str:
    """``CPU`` while the language model is on the Arc (or where it is cannot be
    read), else ``GPU``: the Arc, if OpenVINO finds one."""
    try:
        import mc_llm_setup_panel

        place = str(mc_llm_setup_panel.current_place() or "")
    except Exception:
        logger.debug("Model Chain: could not read where the language model runs",
                     exc_info=True)
        return "CPU"
    return "CPU" if place.startswith(f"{mc_llm_setup_panel.SYCL}:") else "GPU"


# --------------------------------------------------------------------------- #
# Starting
# --------------------------------------------------------------------------- #


def worker_command() -> list:
    return [str(interpreter_in(environment_root())), "-I", str(worker_script()),
            _protocol().MARKER, "--parent-pid", str(os.getpid())]


def _admit() -> None:
    """The RAM side of the broker, at the planning budget. Never a refusal."""
    try:
        import mc_broker

        if mc_broker.host_ram_fits(PLAN_BYTES):
            return
        admission = mc_broker.admit_host_ram(PLAN_BYTES, reason=f"{LABEL}'s worker")
        if getattr(admission, "moved_anything", False):
            logger.info("Model Chain: %s before starting %s's worker", admission.describe(),
                        LABEL)
    except Exception:
        logger.debug("Model Chain: the broker was not asked about the spatial worker",
                     exc_info=True)


def ensure_started() -> dict:
    """Start the worker if it is not running, and prove its containment."""
    with _lock:
        if _process is not None and _process.poll() is None:
            return dict(_handshake or {})
        _discard("a previous spatial worker had already exited")
        if not ready():
            raise SpatialRuntimeError(f"{LABEL} is not installed. Install it from the room's "
                                      f"Settings.")
        system, _machine, _python = current_platform()
        if system not in CONTAINMENT:
            raise SpatialRuntimeError(f"{LABEL} has no tested way on this system to end its "
                                      f"worker with the WebUI, so it will not start one.")
        _admit()
        cache_root().mkdir(parents=True, exist_ok=True)
        started = None
        try:
            started = subprocess.Popen(  # noqa: S603 - a command this module built
                worker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, env=_environment(), cwd=str(extension_root()),
                bufsize=0, close_fds=True)
            _die_with_us(started)
            globals()["_process"] = started
            threading.Thread(target=_drain_stderr, args=(started,),
                             name="mc-spatial-stderr", daemon=True).start()
            globals()["_handshake"] = _handshake_with()
        except Exception:
            if started is not None:
                globals()["_process"] = started
                _discard("the spatial worker failed to start")
            globals()["_handshake"] = None
            raise
        _install_hooks()
        gpu = str(_handshake.get("gpu") or "")
        logger.info("Model Chain: %s's worker is running — OpenVINO %s, devices %s, %s, pid %s",
                    LABEL, _handshake.get("openvino"),
                    ", ".join(_handshake.get("devices") or ()) or "none",
                    (f"the Arc is {gpu} ({_handshake.get('gpu_name') or 'no name given'})"
                     if gpu else "no Intel GPU"), started.pid)
        return dict(_handshake)


def _die_with_us(started) -> None:
    """The job object on Windows, proved here against this job and this child."""
    global _job_handle

    if os.name != "nt":
        return
    handle = getattr(started, "_handle", None)
    if handle is None:
        raise SpatialRuntimeError(f"{LABEL}'s worker could not be tied to this process.")
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                               ctypes.c_void_p, wintypes.DWORD]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                      ctypes.POINTER(wintypes.BOOL)]
    kernel.IsProcessInJob.restype = wintypes.BOOL

    if _job_handle is None:
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())

        class _Limits(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                        ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                        ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class _Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", _Limits),
                        ("IoInfo", ctypes.c_byte * 48),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        information = _Extended()
        information.BasicLimitInformation.LimitFlags = JOB_KILL_ON_CLOSE
        if not kernel.SetInformationJobObject(job, JOB_EXTENDED_LIMIT_INFORMATION,
                                              ctypes.byref(information),
                                              ctypes.sizeof(information)):
            raise ctypes.WinError(ctypes.get_last_error())
        _job_handle = job

    if not kernel.AssignProcessToJobObject(_job_handle, wintypes.HANDLE(int(handle))):
        raise ctypes.WinError(ctypes.get_last_error())
    inside = wintypes.BOOL(0)
    if not kernel.IsProcessInJob(wintypes.HANDLE(int(handle)), _job_handle,
                                 ctypes.byref(inside)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not inside.value:
        raise SpatialRuntimeError(f"Windows did not put {LABEL}'s worker in this process's "
                                  f"job object, so it was not started.")


def _handshake_with() -> dict:
    # ``warm``: where the jobs are wanted now -- on the Arc, the worker begins compiling
    # there what the last session used, while nothing waits for it.
    reply, _payload = _request({"op": "start", "parent_pid": os.getpid(),
                                "models": {name: str(path)
                                           for name, path in model_paths().items()},
                                "cache": str(cache_root()), "warm": wanted_device()},
                               b"", START_TIMEOUT)
    protocol = _protocol()
    if int(reply.get("protocol_version") or 0) != protocol.PROTOCOL_VERSION:
        raise SpatialRuntimeError(f"{LABEL}'s worker speaks protocol "
                                  f"{reply.get('protocol_version')} and this extension "
                                  f"{protocol.PROTOCOL_VERSION}. Install it again.")
    if str(reply.get("backend") or "") != "openvino":
        raise SpatialRuntimeError(f"{LABEL}'s worker is not the OpenVINO worker, so it was "
                                  f"not used.")
    if reply.get("cuda_visible") not in ("", None):
        raise SpatialRuntimeError(f"{LABEL}'s worker could see a CUDA device, so it was not "
                                  f"used.")
    system, _machine, _python = current_platform()
    wanted = CONTAINMENT.get(system)
    if system != "windows" and wanted and reply.get("parent_death") != wanted:
        raise SpatialRuntimeError(f"{LABEL}'s worker could not be tied to this process's "
                                  f"lifetime, so it was not started.")
    return dict(reply)


# --------------------------------------------------------------------------- #
# Using it
# --------------------------------------------------------------------------- #


def _request(header: dict, payload: bytes, timeout: float):
    """One request, one reply, under this module's lock: one inference at a time."""
    protocol = _protocol()
    with _lock:
        started = _process
        if started is None or started.poll() is not None:
            raise SpatialRuntimeError(f"{LABEL}'s worker is not running.")
        header = dict(header, id=uuid.uuid4().hex[:12])
        answer = {}

        def run():
            try:
                protocol.write_frame(started.stdin, header, payload)
                answer["found"] = protocol.read_frame(started.stdout)
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                answer["error"] = exc

        thread = threading.Thread(target=run, name="mc-spatial-request", daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            _discard("the spatial worker stopped answering")
            raise SpatialRuntimeError(f"{LABEL}'s worker stopped answering and was ended.")
        if answer.get("error") is not None:
            _discard("the spatial worker could not be spoken to")
            raise SpatialRuntimeError(f"{LABEL}'s worker could not be spoken to "
                                      f"({answer['error'].__class__.__name__}).")
        found = answer.get("found")
        if found is None:
            _discard("the spatial worker closed its pipe")
            raise SpatialRuntimeError(f"{LABEL}'s worker stopped before it answered.")
        reply, body = found
        if not reply.get("ok"):
            raise SpatialRuntimeError(_without_paths(reply.get("error"))
                                      or f"{LABEL}'s worker could not do that.")
        _note_peak(reply)
        return reply, body


def _without_paths(text) -> str:
    """A worker's error as a sentence: its class and words up to anything that
    looks like a place on a disk."""
    text = str(text or "")
    found = _PATH.search(text)
    if found:
        text = text[:found.start()].rstrip(" ('\"")
    return text[:240]


_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|(?<![\w.])/\S|\\\\)")
"""Where a place on a disk starts: a drive, a slash after a space or quote, a share."""


def _note_peak(reply: dict) -> None:
    global _peak

    peak = int(reply.get("peak_bytes") or 0)
    if peak >= _peak + PEAK_STEP:
        _peak = peak
        logger.info("Model Chain: %s's worker has peaked at %.2f GB of RAM", LABEL,
                    peak / 1024 ** 3)


def load_picture(source):
    """A picture as the worker takes it: RGB bytes, upright by its EXIF, no larger
    than the worker's side. ``source`` is a path or a PIL image."""
    from PIL import Image, ImageOps

    protocol = _protocol()
    image = source if hasattr(source, "convert") else Image.open(source)
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass
    image = image.convert("RGB")
    if max(image.size) > protocol.MAX_SIDE:
        image = image.copy()
        image.thumbnail((protocol.MAX_SIDE, protocol.MAX_SIDE), Image.LANCZOS)
    return image


def pose(source, settings: "dict | None" = None) -> dict:
    """People in a picture: ``{"people": [{"box", "score", "points"}], "device",
    "elapsed_ms", "width", "height"}``, every coordinate on the 0--1000 grid."""
    image = load_picture(source)
    width, height = image.size
    ensure_started()
    reply, _body = _request({"op": "pose", "width": width, "height": height,
                             "device": wanted_device(), "settings": dict(settings or {})},
                            image.tobytes(), JOB_TIMEOUT)
    if reply.get("note"):
        logger.info("Model Chain: %s's pose runs on the CPU — %s", LABEL, reply["note"])

    def grid(x, y):
        return [round(float(x) * 1000.0 / width, 1), round(float(y) * 1000.0 / height, 1)]

    people = []
    for found in reply.get("people") or ():
        x1, y1, x2, y2 = found["box"]
        points = []
        for x, y, score in found["points"]:
            points.append(grid(x, y) + [round(float(score), 3)] if score > 0
                          else [0.0, 0.0, 0.0])
        people.append({"box": grid(x1, y1) + grid(x2, y2), "score": float(found["score"]),
                       "points": points})
    return {"people": people, "device": reply.get("device"),
            "elapsed_ms": int(reply.get("elapsed_ms") or 0), "width": width,
            "height": height}


def depth(source, settings: "dict | None" = None):
    """The picture's relative inverse depth, 0--1 with 1 nearest, as a float32
    array at the model's working size, and ``{"device", "elapsed_ms"}``."""
    import numpy

    image = load_picture(source)
    width, height = image.size
    ensure_started()
    reply, body = _request({"op": "depth", "width": width, "height": height,
                            "device": wanted_device(), "settings": dict(settings or {})},
                           image.tobytes(), JOB_TIMEOUT)
    if reply.get("note"):
        logger.info("Model Chain: %s's depth runs on the CPU — %s", LABEL, reply["note"])
    rows, columns = (int(value) for value in reply.get("shape") or (0, 0))
    if rows <= 0 or columns <= 0 or len(body) != rows * columns * 4:
        raise SpatialRuntimeError(f"{LABEL}'s worker answered with a depth map of the wrong "
                                  f"size.")
    array = numpy.frombuffer(body, dtype="<f4").reshape(rows, columns).astype(numpy.float32)
    return array, {"device": reply.get("device"),
                   "elapsed_ms": int(reply.get("elapsed_ms") or 0)}


# --------------------------------------------------------------------------- #
# Stopping
# --------------------------------------------------------------------------- #


def stop(why: str = "it was asked to stop") -> None:
    with _lock:
        _stop_locked(why)


def shutdown() -> None:
    """The unload callback, atexit and the signals. Idempotent; never raises."""
    try:
        stop("the WebUI is shutting down")
    except Exception:
        logger.debug("Model Chain: the spatial worker could not be stopped cleanly",
                     exc_info=True)


def _stop_locked(why: str) -> None:
    started = _process
    if started is None:
        return
    if started.poll() is None:
        try:
            _protocol().write_frame(started.stdin, {"id": "stop", "op": "stop"})
            started.wait(timeout=STOP_TIMEOUT)
        except Exception:
            logger.debug("Model Chain: the spatial worker did not stop when asked",
                         exc_info=True)
    _discard(why)


def _discard(why: str) -> None:
    global _process, _handshake

    started = _process
    _process = None
    _handshake = None
    if started is None:
        return
    try:
        if started.poll() is None:
            started.kill()
            started.wait(timeout=STOP_TIMEOUT)
    except Exception:
        logger.debug("Model Chain: the spatial worker could not be killed", exc_info=True)
    for stream in (started.stdin, started.stdout, started.stderr):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass
    logger.info("Model Chain: %s's worker stopped — %s", LABEL, why)


def _drain_stderr(started) -> None:
    try:
        for line in iter(started.stderr.readline, b""):
            text = line.decode("utf-8", "replace").strip()
            if text:
                logger.info("Model Chain: %s", _without_paths(text))
    except Exception:
        pass


def _install_hooks() -> None:
    global _installed_hooks

    if _installed_hooks:
        return
    _installed_hooks = True
    atexit.register(shutdown)
    for number in (signal.SIGINT, signal.SIGTERM):
        try:
            previous = signal.getsignal(number)
        except (ValueError, OSError):
            continue

        def chained(signum, frame, previous=previous):
            shutdown()
            if callable(previous):
                previous(signum, frame)
            elif previous == signal.SIG_DFL:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)

        try:
            signal.signal(number, chained)
        except (ValueError, OSError):
            logger.debug("Model Chain: could not chain signal %s for the spatial worker",
                         number)


def working() -> bool:
    """Whether the worker is answering this moment."""
    if _lock.acquire(blocking=False):
        _lock.release()
        return False
    return True


def running() -> bool:
    with _lock:
        return _process is not None and _process.poll() is None
