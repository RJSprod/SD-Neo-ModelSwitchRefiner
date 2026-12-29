"""@upscale in the room (docs/28 §123): its rows in the @ list, and its card."""

from __future__ import annotations

from test_plus_history_page import drawn, room, typed
from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import OUT


def test_the_list_offers_it_and_then_the_conversations_pictures(page):
    room(page)
    typed(page, "@upsc")
    assert drawn(page) == ["@upscale"]
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j1": job(id="j1", outputs=[{"kind": "image", "number": 12, "url": OUT.format("j1")}])}},
        reply_with('<macro name="krea.cat">A cat</macro>', ["j1"])])
    settle(page, 100)
    for query in ("@upscale.", "@upscale.image1", "@upscale.1"):
        typed(page, query)
        assert drawn(page) == ["@upscale.image.12"], query
    page.keyboard.press("Enter")
    settle(page, 80)
    assert page.locator("#mc-plus-room .input").input_value() == "@upscale.image.12 "
    typed(page, "@upscale.image.3")
    assert "@upscale.image.12" not in drawn(page)


def card(page, **said):
    found = job(id="u1", call="u1", macro="upscale", target="upscale", lane="upscale", kind="edit", family="upscale",
                fixed=True, prompt="", batch=None, **said)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"u1": found}}, reply_with('<macro name="upscale" picture="@image.2"/>', ["u1"])])
    settle(page, 150)
    return page.evaluate("$$('.job')[0].textContent")


def test_its_card_says_how_far_it_is_and_what_it_made(page):
    page.evaluate("openPlus()")
    said = card(page, state="running", outputs=[],
                progress={"fraction": 0.44, "text": "Upscaling", "elapsed": 20, "left": 25})
    for words in ("@upscale", "WinkyUpscaler 2", "Upscaling \u00b7 44%", "Cancel", "Stop all images"):
        assert words in said, words
    done = card(page, state="done", over=True, seq=3, progress=None,
                outputs=[{"kind": "image", "number": 3, "width": 4096, "height": 4096, "url": OUT.format("u1")}])
    assert "4096\u00d74096" in done
    # The same picture would only come out again, and it has no prompt and no LoRAs.
    for words in ("Again", "Re-roll", "LoRAs"):
        assert words not in done, words
    assert "Again" in card(page, state="failed", over=True, seq=4, outputs=[], error="It could not.")
