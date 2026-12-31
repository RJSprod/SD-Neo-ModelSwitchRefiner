"""What a picture or video of a Conversation+ thread was made with, for the Gallery's filters.

Asked for on 2026-12-31: "we need a upscaled only filter for gallery. Maybe a few other filters as
well, like a way to turn off user submitted media, or only a particular model that was used".

* **Upscaled** is what ``@upscale`` made, and nothing made from that since.
* **The model** is said twice. The *family* (Krea 2, LTX 2.3) is the macro's, kept with its job. The
  *checkpoints* are what the picture's own infotext names: its ``Model``, and the one Model Chain
  finished it with. A video has no infotext, so its family is all there is.
* ``@upscale`` and ``@edit`` have no model of their own: theirs is that of the picture they were given,
  however many of them it went through. An ``@concatenate`` has those of every picture in it, and the
  family of the first that has one.

Nothing here logs a name, and a checkpoint's folder is never said.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache

logger = logging.getLogger("model_chain")

DEEPEST = 24
"""How many edits and upscales one after another are followed back."""
HASHED = re.compile(r"\s*\[[0-9a-fA-F]+\]\s*$")
ENDING = re.compile(r"\.(safetensors|ckpt|gguf|sft|pt|pth)$", re.IGNORECASE)


def about(record: str) -> dict:
    """``{"upscaled", "family", "models"}`` of the output ``record`` names (``plus:<job>:<n>``).
    Never raises: what cannot be read is not known."""
    try:
        return _about(str(record or ""), DEEPEST)
    except Exception:
        logger.debug("Model Chain: what a picture was made with could not be read", exc_info=True)
        return {"upscaled": False, "family": "", "models": []}


def _about(record: str, left: int) -> dict:
    import mc_plus_jobs as jobs
    import mc_plus_macros as macros

    job = jobs._known(record[len(jobs.OUTPUT_PREFIX):].split(":", 1)[0]) or {}
    target = str(job.get("target") or "")
    family = macros.FAMILIES.get(str(job.get("family") or ""), "")
    where = jobs.output_file(record)
    models = list(_named_in(str(where))) if where is not None else []
    if target in jobs.TOOL_TARGETS and left > 0:
        found = [_about(source, left - 1) for source in _given(job)]
        family = next((one["family"] for one in found if one["family"]), "")
        models = models or list(dict.fromkeys(name for one in found for name in one["models"]))
    return {"upscaled": target == jobs.UPSCALE, "family": family, "models": models}


def _given(job: dict) -> list:
    """The outputs ``job``, one of Conversation+'s tools, was given: none for a picture of yours."""
    import mc_llm_media as media
    import mc_plus
    import mc_plus_jobs as jobs

    found = []
    for ref in mc_plus.picture_refs(jobs.named_inputs(job).get("picture") or ""):
        records = media.records_of(jobs._key(job), media.IMAGE, int(ref.rsplit(".", 1)[1]))
        found += [record for record in records if record.startswith(jobs.OUTPUT_PREFIX)
                  and not record.startswith(f"{jobs.OUTPUT_PREFIX}{job.get('id')}:")][:1]
    return found


@lru_cache(maxsize=16384)
def _named_in(where: str) -> tuple:
    """The checkpoints the infotext of the picture at ``where`` names. Read once: what a macro made
    is never written again."""
    from PIL import Image

    import mc_infotext
    import mc_plus_objects

    try:
        with Image.open(where) as picture:
            said = str((picture.info or {}).get("parameters") or "")
    except Exception:
        return ()
    pairs = mc_plus_objects.raw_pairs(said) if said else {}
    return tuple(dict.fromkeys(filter(None, (checkpoint(pairs.get(key))
                                             for key in ("Model", mc_infotext.TARGET)))))


def checkpoint(name) -> str:
    """A checkpoint as an infotext writes it or as Forge titles it, by its own name alone."""
    bare = HASHED.sub("", str(name or "").strip())
    return ENDING.sub("", re.split(r"[\\/]", bare)[-1]).strip()
