"""The names of LoRAs, out of the lines Forge itself writes on its console.

``mc_log_privacy`` holds the rule for this extension's lines. Forge's own named every
LoRA it merged (``[LORA] Loaded <file> for KModel-UNet with 228 keys ...``), and the
user, asked about them on 2026-12-30: "Mask Forge console too". Nothing of Forge's is
changed on disk. Three ways its lines come, read in Forge Neo's source on that day:

* **Its loggers** (:data:`LOGGERS`): ``lora``, which writes nearly all of them, and
  ``system``, through which Forge sends every plain ``print`` (``modules/logging_config``).
  A filter on each rewrites the record and never refuses one.
* **``modules.errors``**, which prints to stderr past any logger: a LoRA's file that
  cannot be read is named there, at the start and at a refresh.
* **``modules.hashes``**, which prints the file it is hashing.

The last two are given a ``print`` of their own, a name in the module found before the
builtin. ``preload.py`` puts all of it on before Forge reads the LoRA folders for the
first time; ``scripts/model_chain.py`` again, for what was not loaded by then.

A name becomes the tag this extension's log gives the same LoRA (``lora-3f2a``), so
the two can be read together. Only LoRAs: a path or a checkpoint in a line of Forge's is
Forge's to write. Not reached: a traceback Forge or Gradio prints with ``traceback.print_exc``.
"""

from __future__ import annotations

import builtins
import logging
import os
import re
import sys
from functools import lru_cache

import mc_log_privacy

LOGGERS = ("lora", "system", "loader", "model_patcher", "memory_management", "processing", "ui_models")

PRINTERS = ("modules.errors", "modules.hashes")

_EXTENSION = r"\.(?:safetensors?|pt|ckpt)(?!\w)"

_SHAPES = tuple(re.compile(pattern, re.MULTILINE) for pattern in (
    # The last " for " is Forge's: a name may hold one.
    r"(\[LORA\] (?:Loading|Loaded|Mismatch) )(.+)(?= for \S+ with \d)",
    r"(\[LORA\] LoRA mismatch for \S+: )(.+)$",
    r"(Failed to (?:load|read) LoRA: \")(.+)(?=\")",
    r"(Failed to load network )(.+)(?= from )",
    r"(Failed to load network .+ from )(.+)$",
    r"(reading metadata of \")(.+)(?=\")",
))
"""Where a line of ``sd_forge_lora`` names a LoRA, whatever the name is: one that could
be an ordinary word, or that Forge could not read and so has no record of."""

_SKIPPED = re.compile(r"(Skipped LoRAs: )(.+)", re.DOTALL)

_MARK = "_model_chain_masks_loras"


def _tagged(match: re.Match) -> str:
    return match.group(1) + mc_log_privacy.lora_tag(match.group(2))


def _skipped(match: re.Match) -> str:
    """``name (why), name (why)``. The names are read from Forge's own record of what
    failed, for either half may hold a comma or a bracket; anything left over that it does
    not explain is left out."""
    failed = getattr(sys.modules.get("networks"), "failed_networks", None)
    rest, tags = match.group(2), []
    for name, why in sorted(failed.items(), key=lambda pair: -len(pair[0])) if isinstance(failed, dict) else ():
        said = f"{name} ({why})"
        if said in rest:
            rest = rest.replace(said, "", 1)
            tags.append(f"{mc_log_privacy.lora_tag(name)} ({mc_log_privacy.redact(clean(str(why)))})")
    if rest.strip(", "):
        tags.append(mc_log_privacy.QUOTED)
    return match.group(1) + ", ".join(tags)


def _folders() -> tuple:
    """Forge's LoRA folders, once its arguments are read. Never imports: a line can be
    printed half way through Forge's own imports."""
    options = getattr(sys.modules.get("modules.shared_cmd_options"), "cmd_opts", None) \
        or getattr(sys.modules.get("modules.shared"), "cmd_opts", None)
    more = getattr(options, "lora_dirs", None)
    each = [getattr(options, "lora_dir", None), *(more if isinstance(more, (list, tuple)) else ())]
    found = {str(folder) for folder in each if folder}
    return tuple(sorted(found | {os.path.abspath(folder) for folder in found}, key=len, reverse=True))


@lru_cache(maxsize=8)
def _under(folders: tuple):
    """A LoRA's file under one of ``folders``, with either separator, doubled as a
    traceback writes a Windows path or not."""
    roots = ["[\\\\/]+".join(re.escape(part) for part in re.split(r"[\\/]+", folder.rstrip("\\/")))
             for folder in folders if folder.strip("\\/.")]
    if not roots:
        return None
    return re.compile(r"(?<![\w.-])(?:" + "|".join(roots) + r")[\\/]+([^\"<>|*?\n]*?" + _EXTENSION + ")",
                      re.IGNORECASE)


def clean(text: str) -> str:
    """``text`` with every LoRA's name in it, and the path of its file, replaced by its tag."""
    if not text:
        return text
    if "Skipped LoRAs: " in text:
        return _SKIPPED.sub(_skipped, text)
    if "[LORA]" in text or "LoRA" in text or "network" in text or "metadata" in text:
        for shape in _SHAPES:
            text = shape.sub(_tagged, text)
    under = _under(_folders())
    if under is not None:
        text = under.sub(lambda match: mc_log_privacy.lora_tag(match.group(1)), text)
    return mc_log_privacy.unlora(text)


class NoLoras(logging.Filter):
    """The filter on Forge's loggers. Never refuses a record; rewrites one that names a LoRA."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
            cleaned = clean(message)
            if cleaned != message:
                record.msg, record.args = cleaned, ()
            if record.exc_info and record.exc_info[0] is not None:
                trace = record.exc_text or mc_log_privacy._format_exception(record.exc_info)
                cleaned = clean(trace)
                if cleaned != trace:
                    record.exc_text = cleaned
        except Exception:
            # Forge's line is never the reason Forge's work stops.
            pass
        return True


setattr(NoLoras, _MARK, True)


def _print(*args, **kwargs) -> None:
    said = args
    try:
        said = [clean(each) if isinstance(each, str) else each for each in args]
    except Exception:
        pass
    # Looked up at every call: Forge puts its own in the builtin's place.
    builtins.print(*said, **kwargs)


setattr(_print, _MARK, True)


def install() -> None:
    """Put the mask on whatever of it is not on yet. Safe to call again; never raises."""
    try:
        for name in LOGGERS:
            logger = logging.getLogger(name)
            if not any(getattr(each, _MARK, False) for each in logger.filters):
                logger.addFilter(NoLoras())
        for name in PRINTERS:
            module = sys.modules.get(name)
            if module is not None and not getattr(vars(module).get("print"), _MARK, False):
                module.print = _print
    except Exception:
        pass
