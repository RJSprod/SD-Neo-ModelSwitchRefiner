"""LLM Studio's Send held while the RAM disk is off (javascript/llm_studio.js, docs/07 §88).

2026-12-18: Send locked in every conversation view until the RAM disk notice is
acknowledged; "Yes, lets build this." In LLM Studio's Conversation the hold is the upload
hold's: the window's capture phase, before Gradio's own listeners. Send and Enter in the
send box are held, with the notice opened once a press; a press that goes asks after the
RAM disk for the next one; the edit row's Save is not a send and is never held. The
notice itself is ``tests/test_ram_disk_notice_page.py``.

The harness is the upload hold's (``tests/test_llm_studio_upload_hold_js.py``), with a
stand-in for the notice's script.
"""

from __future__ import annotations

from test_llm_studio_upload_hold_js import page

NOTICE = """
const ramNotice = {blocked: false, holds: 0, refreshed: 0};
globalThis.mcRamDisk = {
    blocks: () => ramNotice.blocked,
    holds() { if (!ramNotice.blocked) return false; ramNotice.holds += 1; return true; },
    refresh() { ramNotice.refreshed += 1; return Promise.resolve(null); },
    opened() {}, chip: () => make("button"),
};
"""


def run(scenario: str):
    return page(NOTICE + scenario)


def test_send_is_held_while_the_ram_disk_is_off():
    found = run("""
        ramNotice.blocked = true;
        const press = dispatch(composer.button, {type: "click"});
        console.log(JSON.stringify({send: gradio.send, prevented: press.defaultPrevented,
                                    holds: ramNotice.holds}));
    """)
    assert found == {"send": 0, "prevented": True, "holds": 1}


def test_enter_in_the_send_box_is_held_and_opens_the_notice_once():
    found = run("""
        ramNotice.blocked = true;
        const typed = key(composer.box, {key: "Enter"}, true);
        console.log(JSON.stringify({enter: gradio.enter, heard: gradio.heard,
                                    down: typed.down.defaultPrevented, holds: ramNotice.holds}));
    """)
    assert found == {"enter": 0, "heard": 0, "down": True, "holds": 1}


def test_a_send_that_goes_asks_after_the_ram_disk():
    found = run("""
        dispatch(composer.button, {type: "click"});
        console.log(JSON.stringify({send: gradio.send, holds: ramNotice.holds,
                                    refreshed: ramNotice.refreshed}));
    """)
    assert found == {"send": 1, "holds": 0, "refreshed": 1}


def test_the_edit_rows_save_is_never_held_for_it():
    found = run("""
        ramNotice.blocked = true;
        dispatch(editor.button, {type: "click"});
        key(editor.box, {key: "Enter"});
        console.log(JSON.stringify({save: gradio.save, enter: gradio.enter, holds: ramNotice.holds}));
    """)
    assert found == {"save": 1, "enter": 1, "holds": 0}
