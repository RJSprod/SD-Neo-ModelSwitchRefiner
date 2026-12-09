"""Conversation+ in LLM Studio: the workspace's room, and the snapshot's hidden capture.

The workspace is one element, ``#mc-plus-room``, which ``javascript/forge_assistant_plus.js``
draws the conversation in -- the conversation the Forge Assistant's panel is on, as the
WanGP studio's is (``forge_assistant_studio.js``), with each reply's jobs as cards, the
``@`` list of macros in the composer, the thread's switches and the Macros manager.
Gradio draws nothing of it but the room, so nothing of it is redrawn by Gradio.

:func:`wire_capture` puts Conversation+'s hidden capture buttons in LLM Studio's tab
(:mod:`mc_plus_forge`): always in the page, outside every workspace, so the Forge
Assistant's ⋯ → Snapshot as macro can press them from Txt2Img or Img2Img.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("model_chain")

ROOM_ID = "mc-plus-room"
ROOM = (f'<div id="{ROOM_ID}" class="mc-plus-room" data-mc-plus="room">'
        '<p class="mc-plus-room-note">Conversation+ is drawn by its page script. If this '
        'stays, reload the page.</p></div>')


def build() -> dict:
    """The Conversation+ workspace: its room, and nothing Gradio redraws."""
    import gradio as gr

    room = gr.HTML(ROOM, elem_id="mc-plus-holder", elem_classes=["mc-plus-holder"])
    return {"room": room}


def wire_capture(gr) -> dict:
    """The snapshot's capture buttons, never failing LLM Studio."""
    try:
        import mc_plus_forge

        return mc_plus_forge.wire(gr)
    except Exception:
        logger.warning("Model Chain: Conversation+ could not be wired to Generate; Txt2Img and "
                       "Img2Img cannot be snapshotted as macros", exc_info=True)
        return {}
