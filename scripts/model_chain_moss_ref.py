"""MOSS Ref Fast's accordion on Txt2Img, and its place in a generation.

The work is :mod:`mc_moss_ref`'s. Here are the controls -- an adapter, how hard it
steers the new picture, the size it is read at, how much of the run reads it, and whether
the negative prompt reads it too -- and Forge's three hooks. The reference itself is
ImageStitch's picture, in ImageStitch's own accordion.

Shown on Txt2Img alone: the adapter was made for new pictures of a reference, not for
changing one. ``sorting_priority`` puts it just before ImageStitch (529 there), so the two
accordions sit together and this one's ``process`` comes first where Forge keeps that
order; either order works (:func:`mc_moss_ref.take_picture`).
"""

from __future__ import annotations

import logging

import gradio as gr

import mc_moss_ref
import mc_moss_ref_setup
from modules import script_callbacks, scripts
from modules.ui_common import refresh_symbol
from modules.ui_components import InputAccordion, ToolButton

logger = logging.getLogger("model_chain")

script_callbacks.on_script_unloaded(mc_moss_ref.forget)


def _names() -> list:
    try:
        return list(mc_moss_ref.adapters())
    except Exception:
        logger.warning("Model Chain: MOSS Ref Fast's adapters could not be listed", exc_info=True)
        return []


class ScriptModelChainMossRef(scripts.Script):
    sorting_priority = 528

    def title(self):
        return "MOSS Ref Fast"

    def show(self, is_img2img):
        return False if is_img2img else scripts.AlwaysVisible

    def ui(self, is_img2img):
        names = _names()
        with InputAccordion(False, label=self.title(), elem_id=mc_moss_ref.ACCORDION_ID) as enabled:
            gr.HTML("Keeps the character of ImageStitch's first picture, which is always read in "
                    "full. MOSS-Image only.")
            with gr.Row():
                adapter = gr.Dropdown(
                    label="Adapter", choices=names, value=names[0] if names else "",
                    allow_custom_value=True, elem_id=mc_moss_ref.ADAPTER_ID)
                refresh = ToolButton(value=refresh_symbol, elem_id="mc-moss-ref-refresh",
                                     tooltip="MOSS Ref Fast's adapters: refresh")
            strength = gr.Slider(
                label="Adapter influence", info="Try 0.4 if the face is not kept. Very low can lose the person.",
                minimum=0.0, maximum=2.0, step=0.05,
                value=mc_moss_ref.STRENGTH, elem_id="mc-moss-ref-strength")
            size = gr.Slider(
                label="Reference size (megapixels)", minimum=0.15, maximum=1.5, step=0.05,
                value=mc_moss_ref.SIZE, elem_id="mc-moss-ref-size")
            end = gr.Slider(
                label="Stop reading it after (share of the steps)", minimum=0.0, maximum=1.0,
                step=0.05, value=mc_moss_ref.END, elem_id="mc-moss-ref-end")
            negative = gr.Checkbox(
                label="Negative prompt reads it too (CFG above 1)", value=False,
                elem_id="mc-moss-ref-negative")
            sharpen = gr.Checkbox(
                label="Sharpen the reference picture first", value=True,
                elem_id="mc-moss-ref-sharpen")
            gr.HTML(mc_moss_ref_setup.last_markup())

        # Forge writes a control's first value into its UI config and puts that back at every
        # start, so a newer adapter, or the size that suits it, would never be the one shown.
        for control in (adapter, strength, size):
            control.do_not_save_to_config = True

        def listed(now):
            found = _names()
            return gr.update(choices=found, value=now if now in found else (found[0] if found else ""))

        refresh.click(fn=listed, inputs=[adapter], outputs=[adapter], queue=False, show_progress=False)

        keys = mc_moss_ref.INFOTEXT
        # A picture made without it turns it off, as one made with it turns it on.
        self.infotext_fields = [
            (enabled, lambda params: keys["adapter"] in params),
            (adapter, keys["adapter"]), (strength, keys["strength"]), (size, keys["size"]),
            (end, keys["end"]), (negative, keys["negative"]), (sharpen, keys["sharpen"])]
        self.paste_field_names = list(keys.values())
        return [enabled, adapter, strength, size, end, negative, sharpen]

    def process(self, p, enabled=False, adapter="", strength=1.0, size=mc_moss_ref.SIZE, end=1.0, negative=False,
                sharpen=True, *args):
        mc_moss_ref.begin(p, enabled, adapter, strength, size, end, negative, sharpen)

    def process_before_every_sampling(self, p, *args, **kwargs):
        mc_moss_ref.before_sampling(p)

    def postprocess(self, p, processed, *args):
        mc_moss_ref.end(p)
