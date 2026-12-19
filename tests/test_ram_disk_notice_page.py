"""The RAM disk notice on the page (javascript/mc_ram_disk.js, docs/07 §88).

2026-12-18: a very large error when the RAM disk is off but believed on, to be
acknowledged before going on; "Yes, lets build this." Through Conversation+'s room, which
is drawn as ``test_plus_page`` draws it, with ``/model-chain/llm/ram-disk`` answered as
``mc_ram_disk_api.answer`` answers it (``tests/test_ram_disk_check.py`` holds that):

* a failure opens the notice as the room comes on screen: what it means, why, AIM's
  program and the free memory, and its three presses;
* Send sends nothing until *I understand, continue without caches*, and opens the notice
  again; the red chip stays in the head after it, and opens it;
* **Check again** that finds the RAM disk back puts the chip away and lets Send go;
* nothing is said while Conversation caches are off;
* a failure heard in a view's capabilities opens it too.
"""

from __future__ import annotations

import json
from pathlib import Path

from test_plus_learn_page import STYLE
from test_plus_page import browser, page, settle  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "javascript" / "mc_ram_disk.js").read_text(encoding="utf-8")

FAILED = {"ok": True, "state": "failed", "reason": "R: is not there", "drive": "R:",
          "episode": 1, "acknowledged": False, "blocks": True, "cause": "missing",
          "memory_free": int(11.2 * 1024 ** 3), "seconds": 0.1,
          "aim": {"windows": True, "running": False, "settings": True}}

LAYER = '.mc-sheet-layer[data-sheet="ram-disk"]'


def serve(page, answer=None):
    """The route, answering ``answer`` to a GET and as the server would to a POST;
    every request kept in ``window.ramAsked``."""
    held = {"answer": dict(answer or FAILED)}
    page.evaluate("window.ramAsked = []")

    def handle(route):
        request = route.request
        body = json.loads(request.post_data) if request.post_data else None
        page.evaluate("(entry) => window.ramAsked.push(entry)", [request.method, body])
        found = dict(held["answer"])
        if body and body.get("action") == "acknowledge" and body.get("episode") == found["episode"]:
            found.update(acknowledged=True, blocks=False)
            held["answer"] = dict(found)
        elif body and body.get("action") == "check" and held.get("next"):
            found = dict(held.pop("next"))
            held["answer"] = dict(found)
        elif body and body.get("action") == "open_settings":
            found.update(ok=True, message="AIM's RAM disk settings are opening on the computer Forge runs on.")
        route.fulfill(status=200, content_type="application/json", body=json.dumps(found))

    page.route("**/model-chain/llm/ram-disk", handle)
    return held


def load(page, answer=None):
    page.add_style_tag(content=STYLE)
    held = serve(page, answer)
    page.add_script_tag(content=SCRIPT)
    return held


def notice(page):
    return page.evaluate("""(layer) => { const l = document.querySelector(layer);
        if (!l) return null;
        const text = (s) => [...l.querySelectorAll(s)].map((n) => n.textContent);
        return {title: l.querySelector('.mc-sheet-title').textContent,
                lead: text('.mc-ram-disk-lead')[0] || '',
                meaning: text('.mc-ram-disk-meaning')[0] || '',
                why: text('.mc-ram-disk-why')[0] || '',
                facts: text('.mc-ram-disk-facts li'),
                lock: text('.mc-ram-disk-lock')[0] || '',
                buttons: text('.mc-sheet-foot-end button'),
                said: (l.querySelector('.mc-sheet-message') || {}).textContent || ''}; }""", LAYER)


def chip(page):
    return page.evaluate("""() => { const c = $('.mc-ram-disk-chip');
        return c ? {shown: getComputedStyle(c).display !== 'none', text: c.textContent} : null; }""")


def open_room(page):
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', bbox: false, jobs: {}})")
    settle(page, 250)


def type_and_send(page, words="draw me a fox"):
    box = page.locator("#mc-plus-room .input")
    box.click()
    box.type(words)
    page.keyboard.press("Enter")
    settle(page, 150)
    return page.evaluate("calls.filter((c) => c[0] === 'submit').length")


def close_notice(page):
    page.evaluate("(layer) => document.querySelector(layer + ' .mc-sheet-close').click()", LAYER)
    settle(page, 100)


def test_a_failure_opens_the_notice_as_the_room_comes_on_screen(page):
    load(page)
    open_room(page)
    found = notice(page)
    assert found["title"] == "Your RAM disk is off"
    assert found["lead"] == "Your RAM disk is off. Conversation caches are not being kept."
    assert found["meaning"].startswith("Everything still works, and nothing is written to your SSD")
    assert "every re-roll, reads the whole conversation again" in found["meaning"]
    assert found["why"] == "Why: R: is not there."
    assert found["facts"] == ["AIM's RAM disk program (RamDyn.exe): not running", "Free memory: 11.2 GB"]
    assert found["lock"].startswith("Send is locked in every conversation until you choose.")
    assert found["buttons"] == ["Open AIM's RAM disk settings", "Check again",
                                "I understand, continue without caches"]
    assert page.evaluate("window.ramAsked")[0] == ["GET", None]
    assert chip(page) == {"shown": True, "text": "RAM disk off"}


def test_send_sends_nothing_until_acknowledged_and_opens_the_notice_again(page):
    load(page)
    open_room(page)
    close_notice(page)
    assert notice(page) is None
    assert type_and_send(page) == 0
    assert notice(page) is not None
    page.click(LAYER + " .mc-ram-disk-go")
    settle(page, 200)
    assert ["POST", {"action": "acknowledge", "episode": 1}] in page.evaluate("window.ramAsked")
    assert notice(page) is None
    # The chip stays, and Send goes.
    assert chip(page)["shown"] is True
    assert page.evaluate("$('.input').value") == "draw me a fox"
    page.locator("#mc-plus-room .input").click()
    page.keyboard.press("Enter")
    settle(page, 150)
    assert page.evaluate("calls.filter((c) => c[0] === 'submit').length") == 1


def test_the_chip_opens_the_notice_after_it_was_acknowledged(page):
    load(page)
    open_room(page)
    page.click(LAYER + " .mc-ram-disk-go")
    settle(page, 200)
    page.evaluate("$('.mc-ram-disk-chip').click()")
    settle(page, 100)
    found = notice(page)
    assert found["lock"].startswith("You chose to go on without caches.")
    assert found["buttons"] == ["Open AIM's RAM disk settings", "Check again", "Close"]


def test_check_again_that_finds_it_back_puts_the_chip_away(page):
    held = load(page)
    open_room(page)
    held["next"] = {"ok": True, "state": "ok", "reason": "", "drive": "R:", "episode": 1,
                    "acknowledged": False, "blocks": False, "memory_free": int(11.2 * 1024 ** 3),
                    "aim": {"windows": True, "running": True, "settings": True}}
    page.click(LAYER + " .mc-ram-disk-again")
    settle(page, 200)
    found = notice(page)
    assert found["title"] == "RAM disk"
    assert found["lead"] == "Your RAM disk answers again. Conversation caches are kept."
    assert found["said"] == "Your RAM disk answers again."
    assert found["facts"][0] == "AIM's RAM disk program (RamDyn.exe): running"
    assert chip(page)["shown"] is False
    close_notice(page)
    assert type_and_send(page) == 1


def test_open_aims_settings_says_where_it_opens(page):
    load(page)
    open_room(page)
    page.click(LAYER + " .mc-ram-disk-settings")
    settle(page, 200)
    assert ["POST", {"action": "open_settings"}] in page.evaluate("window.ramAsked")
    assert notice(page)["said"] == "AIM's RAM disk settings are opening on the computer Forge runs on."


def test_nothing_is_said_while_caches_are_off(page):
    load(page, {"ok": True, "state": "off", "reason": "", "drive": "", "episode": 0,
                "acknowledged": False, "blocks": False, "aim": {}})
    open_room(page)
    assert notice(page) is None
    assert chip(page)["shown"] is False
    assert type_and_send(page) == 1


def test_a_failure_heard_in_the_views_capabilities_opens_it_too(page):
    held = load(page, {"ok": True, "state": "ok", "reason": "", "drive": "R:", "episode": 0,
                       "acknowledged": False, "blocks": False, "aim": {}})
    open_room(page)
    assert notice(page) is None
    # The server's next reading, which the view's capabilities carry and its route
    # answers alike.
    held["answer"] = dict(FAILED, reason="R: stopped answering", episode=2)
    page.evaluate("""() => { fake.view.capabilities = Object.assign({}, fake.view.capabilities,
        {ram_disk: {state: 'failed', reason: 'R: stopped answering', drive: 'R:', episode: 2,
                    acknowledged: false, blocks: true}});
        fake.announce(); }""")
    settle(page, 250)
    found = notice(page)
    assert found is not None and found["why"] == "Why: R: stopped answering."
    assert chip(page)["shown"] is True
    close_notice(page)
    assert type_and_send(page) == 0
    assert notice(page) is not None
