"""LLM Studio follows the thread the Forge Assistant writes to, on a real Gradio 4.40 page.

The ask (2026-12-08): "I submitted a prompt and nothing happened. I go over to
LLM studio conversation view and the message is not there ... I expect to see
content reflected in both LLM studio, flyout, and the super focus mode to be in
sync. I don't want live connection though." LLM Studio's tab is Gradio; the
Forge Assistant's panel and its conversation in WanGP's studio write through the
conversation service, and the page presses the tab's refresh bridge -- two
hidden boxes and a hidden button -- when a command of theirs is accepted, when
its reply has ended and when the tab is shown again
(``javascript/forge_assistant.js``, ``followInStudio``).

The node harnesses and the stand-in Gradio cannot say whether a box written in
the same breath as the button's press is the value Gradio sends, whether a State
reaches the handler, whether a press made while the last is on its way is
dropped, or what a press does to an edit the page has open; this page can. It
walks the panel itself (``mc_llm_chat_panel.build()``, the page
``llm_studio_text_size_live.py`` builds), the commands sent as the Forge
Assistant sends them -- through the service, with a page of their own -- and
the bridge pressed as the shell presses it:

* a message and its reply written from the Forge Assistant are drawn once the
  page presses, and the status says "Ready.";
* while that reply is being written, the message is drawn and the status says
  the Forge Assistant is writing it; once it has ended, the reply is drawn;
* a press about another thread draws nothing;
* a second press made while the first is still on its way is sent once the
  first has answered, and draws what changed between them;
* with an edit open, a press keeps the editor, its words and the transcript,
  and the status says the thread changed; Cancel draws the thread as it is now
  and keeps the message as it was;
* the first showing's press, carrying another thread of the character's, moves
  the tab onto it -- the list, the transcript, the thread remembered -- and the
  press after it stays there;
* no press opens a stream: each is one request, finished.

Run by ``tests/test_llm_studio_follow_live.py`` in the interpreter
``MC_GRADIO_PYTHON`` names; by hand::

    <venv>/bin/python tests/live/llm_studio_follow_live.py

It prints one JSON object and exits 0 only when every check held.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import traceback
from pathlib import Path

import forge_bundle
from llm_studio_conversation_live import free_port, host, launch_browser
from llm_studio_enter_live import edit_last
from llm_studio_text_size_live import (EDIT_GONE, EDITING, FRAMES, build, forge_stylesheet,
                                       model, saved, thread)

PANEL_PAGE = "page-of-the-forge-assistant"

# The bridge pressed the way the shell's `pressStudioRefresh` presses it: both
# boxes written as typing, then the button.
PRESS = """([thread, follow]) => {
    const write = (id, value) => {
        const box = document.querySelector('#' + id + ' textarea');
        box.value = value;
        box.dispatchEvent(new Event('input', {bubbles: true}));
    };
    write('mc-llm-chat-refresh-at', thread);
    write('mc-llm-chat-follow-at', follow);
    document.getElementById('mc-llm-chat-refresh-now').click();
}"""

SHOWS = ("(words) => (document.getElementById('mc-llm-chat-transcript').innerText || '')"
         ".includes(words)")
STATUS = "() => (document.getElementById('mc-llm-chat-status').innerText || '').trim()"
STATUS_IS = ("(words) => (document.getElementById('mc-llm-chat-status').innerText || '')"
             ".includes(words)")
CURRENT = ("() => { const row = document.querySelector('#mc-llm-chat-threads "
           "[data-current=\"true\"] [data-thread]'); return row ? row.dataset.thread : null; }")


def expected(identifier: str):
    """The revision a command about the thread claims, as the page's store sends it."""
    import mc_llm_conversation_service as service
    import mc_llm_conversation_store as guarded

    token = guarded.token(service.chats(), guarded.Key(character="Ada", thread_id=identifier))
    if token is None:
        return None
    if isinstance(token, int):
        return {"kind": "revision", "value": token}
    return {"kind": "legacy", "fingerprint": token}


def from_the_forge_assistant(identifier: str, text: str, operation_id: str) -> dict:
    """A message sent as the panel and the studio send one: through the
    conversation service, from a page of their own."""
    import mc_llm_conversation_service as service

    return service.submit({"protocol_version": service.PROTOCOL_VERSION,
                           "server_epoch": service.SERVER_EPOCH,
                           "operation_id": operation_id, "action": "send",
                           "page_id": PANEL_PAGE,
                           "conversation": {"character": "Ada", "thread_id": identifier},
                           "expected_revision": expected(identifier),
                           "payload": {"text": text}})


def ended() -> bool:
    import mc_llm_conversation_ops

    return mc_llm_conversation_ops.drain(timeout=20)


def another_thread() -> str:
    import mc_llm_paths
    from prompt_master.chat.history import ASSISTANT, USER, ChatStore

    chats = ChatStore.from_paths(mc_llm_paths.app_paths())
    made = chats.new("Ada")
    made.title = "the lighthouse"
    made.append(USER, "And the lighthouse?")
    made.append(ASSISTANT, "It still turns at night, for nobody in particular.")
    chats.save(made)
    return made.identifier


def remembered() -> str:
    import mc_llm_state

    return mc_llm_state.preferences().get("thread") or ""


def main() -> int:  # noqa: C901 -- one walk through the tab, in order
    from playwright.sync_api import sync_playwright

    data = Path(tempfile.mkdtemp(prefix="mc-follow-live-"))
    host(data)
    import mc_llm_chat_panel
    import mc_llm_sessions as sessions

    identifier = thread(data)
    model()
    # The model's answer held at a gate, so a reply can be caught being written.
    answering = sessions.conversation
    open_gate = threading.Event()
    open_gate.set()

    def gated(request, cancel):
        pieces = answering(request, cancel)

        def held():
            open_gate.wait(30)
            yield from pieces
        return held()

    sessions.conversation = gated
    # One press held on its way, after it has read the thread, so a second can
    # be made while it is.
    drawing = mc_llm_chat_panel._drawn_now
    hold = {"armed": False}
    entered, release = threading.Event(), threading.Event()

    def slow_once(*args, **kwargs):
        answer = drawing(*args, **kwargs)
        if hold["armed"]:
            hold["armed"] = False
            entered.set()
            release.wait(15)
        return answer

    mc_llm_chat_panel._drawn_now = slow_once
    forge_stylesheet(data)
    demo = build()
    port = free_port()
    app, _url, _share = demo.launch(server_name="127.0.0.1", server_port=port,
                                    prevent_thread_lock=True, quiet=True, show_api=False,
                                    share=False, allowed_paths=[str(data)])
    bundle = forge_bundle.install(app)
    url = f"http://127.0.0.1:{port}/"
    shots = os.environ.get("MC_LIVE_SHOTS", "").strip()
    found: dict = {}
    errors: list = []
    requests: list = []
    finished: list = []

    def shoot(page, name: str) -> None:
        if shots:
            Path(shots).mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(Path(shots) / f"{bundle}-follow-{name}.png"))

    def press(page, thread_id: str, follow: str = "") -> None:
        page.evaluate(PRESS, [thread_id, follow])

    def waits(page, script: str, arg, timeout: int = 10000) -> bool:
        try:
            page.wait_for_function(script, arg=arg, timeout=timeout)
            return True
        except Exception:
            return False

    try:
        with sync_playwright() as playwright:
            browser = launch_browser(playwright)
            context = browser.new_context(viewport={"width": 1000, "height": 860})
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(f"pageerror: {error}"))
            page.on("console", lambda message: errors.append(f"console.{message.type}: {message.text}")
                    if message.type == "error" and "Failed to load resource" not in message.text
                    else None)
            page.goto(url)
            page.wait_for_selector('#mc-llm-chat-transcript button[data-testid="bot"]',
                                   timeout=30000)
            page.evaluate(FRAMES, 4)
            if bundle == "forge":
                found["forge_bundle_served"] = forge_bundle.served(page)
            # A finish is counted only for a request seen to start: one the page began
            # before these listeners -- its load's -- can finish after them, and counted
            # by number it failed a page whose every press had finished (20 started, 21
            # finished), or could have hidden a press that had not.
            started: dict = {}

            def began(request) -> None:
                started[id(request)] = request
                requests.append([request.url, request.resource_type])

            page.on("request", began)
            page.on("requestfinished", lambda request: finished.append(request.url)
                    if id(request) in started else None)

            # A message and its reply from the Forge Assistant, then the press.
            found["sent"] = from_the_forge_assistant(identifier, "Asked in the studio",
                                                     "op-1").get("ok")
            found["first_ended"] = ended()
            before = page.evaluate(SHOWS, "Asked in the studio")
            press(page, identifier)
            found["drawn"] = {"before": before,
                              "message": waits(page, SHOWS, "Asked in the studio"),
                              "reply": waits(page, SHOWS, "I see it."),
                              "ready": waits(page, STATUS_IS, "Ready.")}
            shoot(page, "1-drawn")

            # While its reply is being written: the message, and who is writing.
            open_gate.clear()
            from_the_forge_assistant(identifier, "Asked while it writes", "op-2")
            press(page, identifier)
            found["writing"] = {
                "message": waits(page, SHOWS, "Asked while it writes"),
                "said": waits(page, STATUS_IS, mc_llm_chat_panel.ELSEWHERE_REPLY)}
            shoot(page, "2-writing")
            replies = page.evaluate("() => document.querySelectorAll("
                                    "'#mc-llm-chat-transcript button[data-testid=\"bot\"]').length")
            open_gate.set()
            found["second_ended"] = ended()
            press(page, identifier)
            found["written"] = {
                "reply": waits(page, "(n) => document.querySelectorAll('#mc-llm-chat-transcript "
                                     "button[data-testid=\"bot\"]').length > n", replies),
                "ready": waits(page, STATUS_IS, "Ready.")}

            # A press about another thread draws nothing.
            from_the_forge_assistant(identifier, "Not drawn by that press", "op-3")
            ended()
            press(page, "some-other-thread")
            page.wait_for_timeout(1200)
            found["elsewhere"] = {"drawn": page.evaluate(SHOWS, "Not drawn by that press")}
            press(page, identifier)
            found["elsewhere"]["then"] = waits(page, SHOWS, "Not drawn by that press")

            # A second press while the first is on its way: sent once it answers.
            hold["armed"] = True
            press(page, identifier)
            found["held"] = entered.wait(10)
            from_the_forge_assistant(identifier, "Written between two presses", "op-4")
            ended()
            press(page, identifier)
            page.wait_for_timeout(500)
            release.set()
            found["second_press"] = waits(page, SHOWS, "Written between two presses")
            shoot(page, "3-second-press")

            # An edit open: the press keeps it; Cancel draws the thread.
            edit_last(page)
            editing_before = page.evaluate(EDITING)
            page.keyboard.type(" plus words")
            page.wait_for_timeout(300)
            from_the_forge_assistant(identifier, "Written during the edit", "op-5")
            ended()
            press(page, identifier)
            said = waits(page, STATUS_IS, "This thread changed elsewhere")
            page.wait_for_timeout(600)
            found["edit_kept"] = dict(page.evaluate(EDITING), said=said,
                                      drawn=page.evaluate(SHOWS, "Written during the edit"),
                                      began_with=editing_before.get("words"))
            shoot(page, "4-edit-kept")
            page.keyboard.press("Escape")
            page.wait_for_function(EDIT_GONE, timeout=10000)
            found["cancelled"] = {"drawn": waits(page, SHOWS, "Written during the edit"),
                                  "ready": waits(page, STATUS_IS, "Ready."),
                                  "saved": saved(identifier)}
            shoot(page, "5-cancelled")

            # The first showing's press, carrying another thread: the tab moves.
            other = another_thread()
            press(page, "", other)
            found["followed"] = {
                "drawn": waits(page, SHOWS, "It still turns at night"),
                "gone": waits(page, "(words) => !document.getElementById("
                                    "'mc-llm-chat-transcript').innerText.includes(words)",
                              "Asked in the studio"),
                "current": None, "remembered": None}
            page.evaluate(FRAMES, 3)
            found["followed"]["current"] = page.evaluate(CURRENT)
            found["followed"]["remembered"] = remembered()
            press(page, "", "")
            page.wait_for_timeout(1200)
            found["stayed"] = page.evaluate(SHOWS, "It still turns at night")
            shoot(page, "6-followed")
            found["status_last"] = page.evaluate(STATUS)
            # Every request a press made is given time to finish, on a loaded machine
            # too: a stream never does.
            for _ in range(100):
                if len(finished) >= len(requests):
                    break
                page.wait_for_timeout(100)
            context.close()
            browser.close()
    except Exception:
        errors.append("driver: " + traceback.format_exc(limit=6))
    finally:
        release.set()
        open_gate.set()
        demo.close()
    found["other"] = locals().get("other")
    found["requests"] = requests
    found["finished"] = len(finished)

    def step(name: str) -> dict:
        return found.get(name) or {}

    kept, cancelled, followed = step("edit_kept"), step("cancelled"), step("followed")
    mine = [text for text, _ in cancelled.get("saved") or []]
    streams = [url for url, kind in requests if kind in ("eventsource", "websocket")]
    checks = {
        "a message and its reply written from the Forge Assistant are drawn once the page "
        "presses, and the status says Ready.":
            found.get("sent") is True and step("drawn").get("before") is False
            and all(step("drawn").get(name) for name in ("message", "reply", "ready")),
        "while its reply is being written the message is drawn and the status says the "
        "Forge Assistant is writing it; once it has ended the reply is drawn":
            all(step("writing").values()) and all(step("written").values()),
        "a press about another thread draws nothing":
            step("elsewhere").get("drawn") is False and step("elsewhere").get("then") is True,
        "a second press made while the first is on its way is sent once the first answers":
            found.get("held") is True and found.get("second_press") is True,
        "with an edit open a press keeps the editor, its words and the transcript, and says "
        "the thread changed":
            kept.get("row") is True and kept.get("composer") is False
            and kept.get("words") == (kept.get("began_with") or "") + " plus words"
            and kept.get("said") is True and kept.get("drawn") is False,
        "Cancel draws the thread as it is now and keeps the message as it was":
            cancelled.get("drawn") is True and cancelled.get("ready") is True
            and "Written during the edit" in mine
            and not any(text.endswith(" plus words") for text in mine),
        "the first showing's press moves the tab onto the Forge Assistant's thread, "
        "remembered, and the press after it stays there":
            followed.get("drawn") is True and followed.get("gone") is True
            and followed.get("current") == found.get("other")
            and followed.get("remembered") == found.get("other")
            and found.get("stayed") is True,
        "no press opens a stream: every request it made finished":
            not streams and len(requests) > 0 and found.get("finished") == len(requests),
        "no page errors": not errors,
    }
    if bundle == "forge":
        checks["Forge's patched Gradio bundle is the page's"] = bool(found.get("forge_bundle_served"))
    found["checks"] = checks
    found["errors"] = errors
    print(json.dumps(found, indent=1, default=str))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
