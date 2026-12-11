"""Wildcards: each picture's ``__name__`` filled from a line of ``wildcards/name.txt``.

An always-on script on both tabs, with no controls and one hook, in the place of the
sd-dynamic-prompts extension for what it was used for. ``process`` runs after Forge
has built every picture's prompt and seed and before anything is encoded; Forge runs
its own built-in scripts after every extension's, so the wildcards are drawn before
its *Remove Comments from Prompts* takes the comments out -- and the engine never
draws a wildcard inside a comment, as Dynamic Prompts' parser never reached one.

The work is :func:`mc_wildcards_fill.fill`'s, which never raises; Model Chain's own
``process`` calls it first on a chained generation, and the second call returns at
once. The switch and the folder's manager are the Settings section *Model Chain:
Wildcards* (:mod:`mc_wildcards_api`).

Since 2026-12-11 Style Variables' ``process`` runs before either of them
(:mod:`mc_script_order`), as it ran before Dynamic Prompts, and ``before_process``
records the prompt boxes as typed on Img2Img, where the Krea script that records
them on Txt2Img is not (:mod:`mc_raw_prompt`).
"""

from __future__ import annotations

import logging

import mc_raw_prompt
import mc_script_order
import mc_wildcards_fill
from modules import script_callbacks, scripts

logger = logging.getLogger("model_chain")

mc_script_order.install()
script_callbacks.on_script_unloaded(mc_script_order.uninstall)


class ScriptModelChainWildcards(scripts.Script):
    def title(self):
        return "Model Chain wildcards"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        return []

    def before_process(self, p, *args):
        # The boxes as typed; the Krea script wrote them first on Txt2Img, with the
        # Literal boxes, and a key already written is kept (mc_raw_prompt.record).
        mc_raw_prompt.record(p)

    def process(self, p, *args):
        try:
            mc_wildcards_fill.fill(p)
        except Exception as error:
            # fill() says what went wrong itself; this is the net under it, in
            # counts and kinds only: a traceback could carry the prompt's words.
            logger.warning("Model Chain: wildcards were not drawn for this generation "
                           "(%s); generating with the prompts as Forge built them",
                           type(error).__name__)
