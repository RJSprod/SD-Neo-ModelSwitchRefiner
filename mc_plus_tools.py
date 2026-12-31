"""Conversation+'s own tools that make or mark a picture: ``@upscale``, ``@edit``, ``@mask`` and
``@concatenate``.

Each is called as a macro is and is none of the user's: nothing lists them, and what looks a call's
macro up finds them here (:func:`record`). :mod:`mc_plus_upscale`, :mod:`mc_plus_edit`,
:mod:`mc_plus_mask` and :mod:`mc_plus_concatenate` are what they do; :mod:`mc_plus_chain` is a message that names them.
"""

from __future__ import annotations

NAMES = ("upscale", "edit", "mask", "concatenate")
WORDED = ("edit", "mask", "concatenate")
"""Those whose call has words of their own: steps, what to look for, or how to stand."""


def _module(name: str):
    import importlib

    return importlib.import_module(f"mc_plus_{name}")


def record(name) -> dict | None:
    """What stands for a tool wherever a call's macro is looked up, or None for another name."""
    name = str(name or "").strip().lstrip("@").lower()
    return _module(name).record() if name in NAMES else None


def records() -> list:
    return [record(name) for name in NAMES]


def is_one(found) -> bool:
    """Whether a macro's record, or a job, is one of them."""
    return isinstance(found, dict) and found.get("target") in NAMES


def masks_in(key) -> list:
    """``[(number, "@image.N")]`` for each mask the thread has. Never raises."""
    try:
        import mc_plus_jobs

        return [(number, one["of"]) for number, one in sorted(mc_plus_jobs.masks(key).items())]
    except Exception:
        return []


def words_of(name: str, draft) -> str:
    """The words a call of ``name`` runs with: its own, but for an upscale a size alone."""
    return _module(name).sized(draft) if name == "upscale" else str(draft or "")


def guide(name: str, key=None, refs=()) -> str:
    """What the model is told of a tool a message names."""
    if name == "mask":
        return _module(name).guide(refs, masks_in(key) if key is not None else ())
    return _module(name).guide(refs)


def before_upscale(text: str) -> str:
    """A reply whose ``@edit`` adds noise to the picture an ``@upscale`` of the same reply takes:
    brought down to the upscaler's megapixel before the noise, not after it, where it would be
    washed out (:func:`mc_plus_edit.before_upscale`)."""
    import mc_plus
    import mc_plus_edit

    if "upscale" not in text or "edit" not in text:
        return text
    found = mc_plus.calls(text)
    taken = {str((call.get("inputs") or {}).get("picture") or "").lower() for call in found
             if call["name"] == "upscale"}
    for place in reversed(range(len(found))):
        call = found[place]
        if call["name"] != "edit" or f"@step.{place + 1}" not in taken:
            continue
        steps = mc_plus_edit.before_upscale(call["prompt"])
        if steps != call["prompt"]:
            start, end = call["span"]
            text = text[:start] + mc_plus.written("edit", steps, call["inputs"]) + text[end:]
    return text


def joined_as_asked(text: str, message) -> str:
    """A reply whose ``@concatenate`` stands the pictures as ``message`` names it
    (:func:`mc_plus_concatenate.as_asked`)."""
    import mc_plus
    import mc_plus_concatenate

    if "concatenate" not in text or "@concatenate" not in str(message or "").lower():
        return text
    found = [call for call in mc_plus.calls(text) if call["name"] == "concatenate"]
    kept = mc_plus_concatenate.as_asked([call["prompt"] for call in found], message)
    for call, words in reversed(list(zip(found, kept))):
        if words != call["prompt"]:
            start, end = call["span"]
            text = text[:start] + mc_plus.written("concatenate", words, call["inputs"]) + text[end:]
    return text


__all__ = ["NAMES", "WORDED", "before_upscale", "guide", "is_one", "joined_as_asked", "masks_in", "record", "records", "words_of"]
