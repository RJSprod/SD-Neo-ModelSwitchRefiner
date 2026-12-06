"""Each model's own settings: the context it must have, and its cache type.

LLM Studio's Setup keeps these **per model** (the user's word, 2026-12-06,
for Qwen4 35B-A3B: "this model is supposed to have a 1m token context. I
really need that ... please protect for it"), where they used to be two
installation-wide settings that every model shared and a catalogue profile
silently overrode.

* **Required context.** A number of tokens a start never runs with less of:
  room comes from moving experts to system RAM (and, for a short context, whole
  blocks), and when there is still not enough the start stops and says why,
  rather than quietly shrinking the context the way the placement ladder does
  for everything else. ``None`` is *Automatic: whatever fits*, which is the old
  behaviour exactly -- the context sized to the free memory and shrunk first
  when a card is short.
* **Cache type.** One choice for the keys and the values, passed to
  llama-server for every model. A catalogue profile's cache types are this
  model's default, no longer an override nobody can see.

Kept by **what the model is**, not where its file is: the architecture and the
name its header gives (``general.name``), so a model moved to another drive
keeps its settings and Qwen4's eight files share one set. A header that cannot
be read falls back to the file's name without its quantisation and shard.

A model nobody has set yet reads the defaults the installation already ran it
with, so nothing an existing model does changes until somebody changes it here:
a catalogue model its profile's context (8,192) and cache types, a model of the
user's own the old Settings page values (Automatic by default), and a model
whose native length is the point of it -- Qwen4 -- that length, in q8_0.

The one-time smaller start ("Start once at 690,176 tokens", offered when the
required context will not fit) lives here too, in memory only: the next start of
that model takes it and every start after asks for the required context again.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("model_chain")

AUTOMATIC = "auto"
"""The stored word for *Automatic: whatever fits*."""

CACHE_TYPES = ("q8_0", "f16", "q4_0")
"""The cache types the Setup offers, in its order. Any other value llama.cpp
takes is kept as it was found rather than refused, so a choice made some other
way survives being read."""

REQUIRED_CHOICES = (1_048_576, 524_288, 262_144, 131_072, 65_536, 32_768, 16_384, 8_192)
"""The required contexts the Setup offers, longest first. Only those no longer
than the model's own length are offered for it."""

NATIVE_CONTEXT_ARCHITECTURES = frozenset({"qwen4exp"})
"""Architectures whose native length is their default required context.

Qwen4's million tokens is the reason to run it; every other model's header
length is a ceiling, not a request, and it keeps the context it always had."""

NATIVE_CACHE_TYPE = "q8_0"
"""The cache type of a model in :data:`NATIVE_CONTEXT_ARCHITECTURES` until it is
set: a million tokens in f16 is 29 GB, in q8_0 15."""

SIDE_CACHE_TOKENS = 32_768
"""The writers' room beside a long required context (Setup → Context → Warm
caches: "One at 1M, plus a small one"): Prompt Studio, the Krea writer and Mini
Paint's Enhance read their prompts there, so they never push the conversation's
million tokens out of the cache."""

SIDE_CACHE_FROM = 131_072
"""The shortest required context that gets the writers' room beside it.

Below it the warm prompt caches are what they always were -- one cache per slot,
as many slots as the Warm caches setting asks -- because a short conversation
read again costs seconds, and a pool larger than the conversation it protects
is the wrong shape."""

STORE_NAME = "model-settings.json"

_lock = threading.Lock()
_once: dict[str, int] = {}


@dataclass(frozen=True)
class ModelSettings:
    """What a start of one model asks for."""

    key: str
    context: int | None
    """Required tokens, or ``None`` for Automatic."""
    cache_type_k: str
    cache_type_v: str
    chosen: bool
    """Whether somebody set this model's settings, or they are its defaults."""

    @property
    def required(self) -> bool:
        return self.context is not None

    @property
    def context_mode(self) -> str:
        return "fixed" if self.required else AUTOMATIC

    @property
    def cache_type(self) -> str:
        """The one cache type the Setup shows: the key's, which is the one that
        decides whether flash attention has to convert anything."""
        return self.cache_type_k


def required(configuration) -> bool:
    """Whether ``configuration``'s context is required: never shrunk to fit.

    Every fixed context is, since the Setup keeps one per model ("A start never
    runs with less"). Automatic is the one that grows into the free memory and
    shrinks first when a card is short, as every context did before. One
    definition, read by the runtime's ladder and by :mod:`mc_wangp`.
    """
    return str(getattr(configuration, "context_mode", "") or "") == "fixed"


# --------------------------------------------------------------------------- #
# Identity
# --------------------------------------------------------------------------- #

_SHARD = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_QUANT = re.compile(
    r"[-_.](?:UD[-_])?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|NVFP4)$",
    re.IGNORECASE)


def key_of(model) -> str:
    """The identity a model's settings are kept under, or "" for none.

    ``"<architecture>:<general.name>"`` from the header, lower-cased; else
    ``"file:<name>"`` from the file's name without its shard suffix and its
    quantisation, so two files of one model still agree.
    """
    if not model:
        return ""
    path = Path(model)
    try:
        import mc_gguf

        described = mc_gguf.describe(path.expanduser())
    except Exception:
        described = None
    if described is not None:
        name = str((described.metadata or {}).get("general.name") or "").strip()
        architecture = str(described.architecture or "").strip()
        if name and architecture:
            return f"{architecture}:{name}".casefold()
    stem = _SHARD.sub("", path.stem)
    while True:
        trimmed = _QUANT.sub("", stem)
        if trimmed == stem:
            break
        stem = trimmed
    if stem.casefold() in ("model", "") and path.parent.name:
        # A catalogue bundle names every file model.gguf; its folder is its id.
        stem = path.parent.name
    return f"file:{stem}".casefold()


def native_context(model) -> int:
    """The context the model's own header declares, or 0."""
    try:
        import mc_gguf

        described = mc_gguf.describe(Path(model).expanduser())
        return int(getattr(described, "context_length", 0) or 0) if described else 0
    except Exception:
        return 0


def _architecture(model) -> str:
    try:
        import mc_gguf

        described = mc_gguf.describe(Path(model).expanduser())
        return str(getattr(described, "architecture", "") or "") if described else ""
    except Exception:
        return ""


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
    return dict(models) if isinstance(models, dict) else {}


def _write(models: dict) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump({"version": 1, "models": models}, stream, indent=2, sort_keys=True)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def _context_value(raw) -> int | None | bool:
    """A stored context: an int, ``None`` for Automatic, ``False`` for unreadable."""
    if raw == AUTOMATIC:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return False
    return value if value > 0 else False


def defaults(model, *, profile=None, prefs: dict | None = None) -> ModelSettings:
    """What ``model`` runs with until somebody sets it: what it ran with before."""
    prefs = dict(prefs or {})
    key = key_of(model)
    if _architecture(model) in NATIVE_CONTEXT_ARCHITECTURES:
        native = native_context(model)
        return ModelSettings(key, native if native > 0 else None,
                             NATIVE_CACHE_TYPE, NATIVE_CACHE_TYPE, False)
    if profile is not None:
        return ModelSettings(key, int(profile.context), str(profile.kv_type_k),
                             str(profile.kv_type_v), False)
    if str(prefs.get("context_mode", AUTOMATIC)) == AUTOMATIC:
        context = None
    else:
        context = int(prefs.get("context_size") or 8192)
    # f16, not the old Settings page's cache types: those were never passed to
    # llama-server (they fed the estimate alone), so f16 -- llama.cpp's own
    # default -- is what every file of the user's own has really run with.
    return ModelSettings(key, context, "f16", "f16", False)


def settings_for(model, *, profile=None, prefs: dict | None = None) -> ModelSettings:
    """``model``'s settings: what was set for it, over its :func:`defaults`."""
    base = defaults(model, profile=profile, prefs=prefs)
    if not base.key:
        return base
    with _lock:
        stored = _read().get(base.key)
    if not isinstance(stored, dict):
        return base
    context = base.context
    chosen = False
    if "context" in stored:
        value = _context_value(stored.get("context"))
        if value is not False:
            context, chosen = value, True
    cache_k, cache_v = base.cache_type_k, base.cache_type_v
    if isinstance(stored.get("cache_type"), str) and stored["cache_type"].strip():
        cache_k = cache_v = stored["cache_type"].strip()
        chosen = True
    return ModelSettings(base.key, context, cache_k, cache_v, chosen)


def choices_for(model) -> list[int]:
    """The required contexts to offer ``model``: :data:`REQUIRED_CHOICES` no longer
    than its own length, its own length first when it is not one of them."""
    native = native_context(model)
    offered = [value for value in REQUIRED_CHOICES if not native or value <= native]
    if native and native not in offered and native <= REQUIRED_CHOICES[0]:
        offered.insert(0, native)
    return offered


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def set_context(model, context: int | None) -> ModelSettings:
    """Require ``context`` tokens of ``model``, or ``None`` for Automatic."""
    key = key_of(model)
    if not key:
        raise ValueError("No model to keep the setting for.")
    if context is not None:
        context = int(context)
        if context < 1024:
            raise ValueError("A required context is at least 1,024 tokens.")
        native = native_context(model)
        if native and context > native:
            raise ValueError(f"This model reads at most {native:,} tokens.")
    with _lock:
        models = _read()
        entry = dict(models.get(key) or {})
        entry["context"] = AUTOMATIC if context is None else context
        models[key] = entry
        _write(models)
    clear_once(model)
    return settings_for(model)


def set_cache_type(model, cache_type: str) -> ModelSettings:
    """Keep ``model``'s keys and values in ``cache_type``."""
    key = key_of(model)
    cache_type = str(cache_type or "").strip()
    if not key or not cache_type:
        raise ValueError("No model or cache type to keep.")
    with _lock:
        models = _read()
        entry = dict(models.get(key) or {})
        entry["cache_type"] = cache_type
        models[key] = entry
        _write(models)
    return settings_for(model)


# --------------------------------------------------------------------------- #
# The one-time smaller start
# --------------------------------------------------------------------------- #


def start_once(model, context: int) -> None:
    """Let the next start of ``model`` run at ``context`` tokens, once."""
    key = key_of(model)
    if key and int(context) > 0:
        with _lock:
            _once[key] = int(context)
        logger.info("Model Chain: the next start of this model runs once at %s tokens; "
                    "the one after asks for its required context again", f"{int(context):,}")


def once(model) -> int:
    """The one-time context waiting for ``model``'s next start, or 0."""
    key = key_of(model)
    with _lock:
        return int(_once.get(key, 0)) if key else 0


def clear_once(model) -> None:
    key = key_of(model)
    with _lock:
        _once.pop(key, None)


def forget() -> None:
    """Every one-time start forgotten. For tests."""
    with _lock:
        _once.clear()
