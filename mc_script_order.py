"""Style Variables runs before this extension draws a generation's wildcards.

Added on 2026-12-11. The user's older pictures were made with Style Variables
(SirVeggie's extension-style-vars: ``$name`` in a prompt becomes a saved text, and
the prompt it was handed is recorded as ``sv_prompt``) and Dynamic Prompts, which
drew the wildcards. Forge runs the extensions' ``process`` in the order of their
folders' names, so ``extension-style-vars`` ran before ``sd-dynamic-prompts``: a
``$name`` was put in first and any ``__wildcard__`` it held was drawn after, and
``sv_prompt`` kept the wildcards as written. This extension's folder sorts before
both (a capital letter comes first), so its draw (:mod:`mc_wildcards_fill`) ran
first: a wildcard inside a ``$name`` was never drawn, and ``sv_prompt`` held the
lines already drawn. The user's word: "i have older picture that use this feature
... i expect those old picture to be able to read to recreate exactly in forge."

So Forge's ordering of the ``process`` callbacks is wrapped (:func:`ordered`): where
Style Variables' would run after the first of this extension's two scripts that
draw (Model Chain's own ``process`` on a chained Txt2Img generation, and the
wildcards script's), it is moved to run just before it. Nothing else moves, and
nothing moves at all without Style Variables or when it already runs first; a
user's own order on Settings -> Callbacks is applied by Forge before this. Found by
the script's file name and class, never by an extension folder's name, which the
user may have cloned under another.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("model_chain")

CATEGORY = "script_process"
"""Forge's name for the ``process`` callbacks' list (``ScriptRunner``)."""

STYLE_VARS = ("style_vars.py", "StyleVars")
"""Style Variables' script: its file's name and its class's."""

OURS = ("model_chain.py", "model_chain_wildcards.py")
"""This extension's scripts that draw wildcards in ``process``."""

SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")

_MARK = "_mc_style_vars_first"


def _file(callback) -> str:
    return str(getattr(callback, "script", "") or "")


def _is_style_vars(callback) -> bool:
    script = getattr(callback, "callback", None)
    return (os.path.basename(_file(callback)) == STYLE_VARS[0]
            and type(script).__name__ == STYLE_VARS[1])


def _is_ours(callback) -> bool:
    path = _file(callback)
    if os.path.basename(path) not in OURS:
        return False
    try:
        return os.path.samefile(os.path.dirname(path), SCRIPTS)
    except OSError:
        return os.path.normcase(os.path.dirname(os.path.abspath(path))) == os.path.normcase(SCRIPTS)


def ordered(callbacks) -> list:
    """``callbacks`` with Style Variables' moved to just before this extension's
    first drawing script, when it came after it; else as they were."""
    found = list(callbacks or ())
    style = next((index for index, callback in enumerate(found) if _is_style_vars(callback)), None)
    ours = next((index for index, callback in enumerate(found) if _is_ours(callback)), None)
    if style is None or ours is None or style < ours:
        return found
    found.insert(ours, found.pop(style))
    return found


def install() -> bool:
    """Wrap Forge's ``script_callbacks.sort_callbacks`` once. Answers whether it is
    wrapped. Never raises."""
    try:
        from modules import script_callbacks
    except Exception:
        return False
    original = getattr(script_callbacks, "sort_callbacks", None)
    if not callable(original):
        logger.warning("Model Chain: this build of Forge has no sort_callbacks to wrap, so "
                       "Style Variables may run after the wildcards are drawn")
        return False
    if getattr(original, _MARK, False):
        return True

    def sort_callbacks(category, unordered_callbacks, *args, **kwargs):
        result = original(category, unordered_callbacks, *args, **kwargs)
        if category != CATEGORY:
            return result
        try:
            moved = ordered(result)
        except Exception:
            logger.debug("Model Chain: the process callbacks were left in Forge's order",
                         exc_info=True)
            return result
        if [id(entry) for entry in moved] != [id(entry) for entry in result]:
            logger.info("Model Chain: Style Variables runs before this extension draws a "
                        "generation's wildcards, as it did before Dynamic Prompts")
        return moved

    setattr(sort_callbacks, _MARK, True)
    sort_callbacks.__wrapped__ = original
    script_callbacks.sort_callbacks = sort_callbacks
    return True


def uninstall() -> None:
    """Put Forge's own function back (a script reload wraps it again)."""
    try:
        from modules import script_callbacks
    except Exception:
        return
    current = getattr(script_callbacks, "sort_callbacks", None)
    if getattr(current, _MARK, False):
        script_callbacks.sort_callbacks = current.__wrapped__
