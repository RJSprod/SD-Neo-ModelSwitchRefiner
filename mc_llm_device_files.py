"""One model, and the file each device runs.

The user's approved Setup (2026-12-06): Qwen4 35B-A3B is one model with a file
per device, chosen on the fly -- UD-Q5_K_XL on the RTX 5090, UD-IQ4_XS on the
RTX 3090, UD-Q3_K_XL on the Intel GPU or the processor. This module keeps, for
each model and each device, which file that device runs: a catalogue id, or the
path of a file of the user's own (Setup -> Model -> Change..., or A file of your
own...). A device nobody has chosen for runs what the library recommends for its
memory (:func:`mc_llm_library.recommended_tier`).

Kept by the model's group and by the *place* a device token names -- a card by
its index, the Intel GPU by its SYCL ordinal, the processor as itself -- and not
by the whole token, which also says how a card holds its weights (``gpu:0``,
``mixed_aggressive:0``, ``minimum:0``): that is Advanced -> Weights on the card,
and a change of it is no change of file.

Stored atomically in ``<LLM data>/data/device-files.json``. A move of a model's
files (:func:`mc_llm_library.move`) is followed by :func:`repoint`, so a path kept
here names the copy.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

logger = logging.getLogger("model_chain")

STORE_NAME = "device-files.json"
SCHEMA = 1

CARD = "card"
SYCL = "sycl"
PROCESSOR = "cpu"
"""The three kinds of place: a CUDA card by index, the Intel GPU by SYCL ordinal,
and the processor. The last two use the machine's own memory, which is what
the library's recommendation asks."""

_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Places
# --------------------------------------------------------------------------- #


def place_of(token) -> str:
    """The device ``token`` names, without how it holds its weights; "" for none.

    ``gpu:0``, ``mixed_aggressive:0``, ``mixed_conservative:0``, ``minimum:0``,
    an older menu's ``mixed:0`` and a bare ``0`` are all ``card:0``; ``sycl:1`` is
    itself; ``cpu:-1``, a bare ``-1`` and ``cpu`` are the processor.
    """
    text = str(token or "").strip().casefold()
    if not text:
        return ""
    kind, _, index = text.partition(":")
    if not index:
        kind, index = "", kind
    if kind == SYCL:
        try:
            return f"{SYCL}:{int(index)}"
        except ValueError:
            return ""
    if kind == PROCESSOR or index == PROCESSOR:
        return PROCESSOR
    try:
        number = int(index)
    except ValueError:
        return ""
    return PROCESSOR if number < 0 else f"{CARD}:{number}"


def uses_system_memory(token) -> bool:
    """Whether the device runs from the machine's own memory (the Intel GPU and
    the processor), which is how the library's recommendation is asked."""
    place = place_of(token)
    return place == PROCESSOR or place.startswith(f"{SYCL}:")


def is_path(value) -> bool:
    """Whether a value kept here is a file of the user's own rather than a
    catalogue id: a GGUF's name, or anything with a folder in it."""
    text = str(value or "")
    return text.casefold().endswith(".gguf") or "/" in text or "\\" in text


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #


def _store_path() -> Path:
    import mc_llm_paths

    return mc_llm_paths.data_root() / "data" / STORE_NAME


def _read() -> dict:
    try:
        found = json.loads(_store_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    models = found.get("models") if isinstance(found, dict) else None
    if not isinstance(models, dict):
        return {}
    return {str(group): {str(place): str(value) for place, value in files.items()
                         if isinstance(value, str) and value.strip()}
            for group, files in models.items() if isinstance(files, dict)}


def _write(models: dict) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump({"version": SCHEMA, "models": models}, stream, indent=2, sort_keys=True)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- #
# Reading and choosing
# --------------------------------------------------------------------------- #


def chosen(group: str, token) -> str:
    """What was chosen for ``token``'s device and ``group``; "" when nothing was."""
    return _read().get(str(group or ""), {}).get(place_of(token), "")


def file_for(group: str, token) -> str:
    """The file ``token``'s device runs for ``group``: a catalogue id, or a path.

    What was chosen for that device, or else the tier the library recommends for
    its memory. "" when neither can say: no device by that token, or a library
    that cannot answer.
    """
    picked = chosen(group, token)
    if picked:
        return picked
    return recommended(group, token)


def recommended(group: str, token) -> str:
    """The catalogue id the library recommends for ``group`` on ``token``'s device."""
    place = place_of(token)
    if not group or not place:
        return ""
    try:
        library = importlib.import_module("mc_llm_library")
    except Exception:
        logger.debug("Model Chain: the model library could not be loaded", exc_info=True)
        return ""
    system = uses_system_memory(token)
    vram = None
    if not system:
        vram = _card_bytes(token)
        if vram is None:
            return ""
    try:
        return str(library.recommended_tier(group, vram_bytes=vram, system=system) or "")
    except Exception:
        logger.debug("Model Chain: no tier could be recommended for a device", exc_info=True)
        return ""


def _card_bytes(token) -> int | None:
    """The total memory of the card ``token`` names, or None when it is not here."""
    try:
        import mc_llm_setup

        device = mc_llm_setup.device_for_token(token)
    except Exception:
        logger.debug("Model Chain: could not find the device a file was asked for",
                     exc_info=True)
        return None
    total = getattr(device, "memory_total_mb", None) if device is not None else None
    if not total:
        return None
    return int(total) * 1024 * 1024


def set_file(group: str, token, value) -> None:
    """Record that ``token``'s device runs ``value`` for ``group``.

    ``value`` is a catalogue id or a file's path. Empty puts that device back on
    the library's recommendation.
    """
    group = str(group or "").strip()
    place = place_of(token)
    if not group or not place:
        raise ValueError("A device's file is kept for a model and a device.")
    text = str(value or "").strip()
    with _lock:
        models = _read()
        files = dict(models.get(group) or {})
        if text:
            files[place] = text
        else:
            files.pop(place, None)
        if files:
            models[group] = files
        else:
            models.pop(group, None)
        _write(models)


def table() -> dict:
    """Every choice kept, ``{group: {place: value}}``; a copy."""
    return _read()


# --------------------------------------------------------------------------- #
# After a move
# --------------------------------------------------------------------------- #


def _key(path) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve(strict=False)))


def repoint(mapping: dict) -> int:
    """Every kept path naming one of ``mapping``'s old files names its new one.

    ``mapping`` is what :func:`mc_llm_library.repoint` is given: each old file to
    the file it was moved to. Catalogue ids are left alone. Returns how many were
    rewritten.
    """
    pairs = {_key(old): str(Path(new)) for old, new in dict(mapping or {}).items()}
    if not pairs:
        return 0
    changed = 0
    with _lock:
        models = _read()
        for files in models.values():
            for place, value in list(files.items()):
                if not is_path(value):
                    continue
                new = pairs.get(_key(value))
                if new is not None and new != value:
                    files[place] = new
                    changed += 1
        if changed:
            _write(models)
    if changed:
        logger.info("Model Chain: %d device file(s) now name the moved copy", changed)
    return changed


def forget() -> None:
    """Every choice forgotten. For tests."""
    with _lock:
        try:
            _store_path().unlink()
        except OSError:
            pass
