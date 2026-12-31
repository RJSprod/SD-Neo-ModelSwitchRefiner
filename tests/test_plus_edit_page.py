"""@edit and @mask in the room (docs/28 §132): their rows in the @ list, and their cards."""

from __future__ import annotations

from test_plus_history_page import drawn, room, typed
from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import OUT


def shown(page, **said):
    name = said["target"]
    found = job(**dict(dict(id="t1", call="t1", macro=name, lane="quick", kind="edit", family=name, fixed=True, batch=None,
                            state="done", over=True, progress=None, outputs=[]), **said))
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"t1": found}}, reply_with(f'<macro name="{name}" picture="@image.2">x</macro>', ["t1"])])
    settle(page, 150)
    return page.evaluate("$$('.job')[0].textContent")


MASK = {"number": 1, "of": "@image.2", "width": 200, "height": 100, "url": OUT.format("t1")}


def test_the_list_goes_from_the_word_to_its_tools(page):
    room(page)
    typed(page, "@edi")
    assert drawn(page) == ["@edit."]
    page.keyboard.press("Enter")
    settle(page, 80)
    # It goes on to the tools: no space after it.
    assert page.locator("#mc-plus-room .input").input_value() == "@edit."
    typed(page, "@edit.")
    assert {"@edit.scale", "@edit.crop", "@edit.noise", "@edit.grayscale"} <= set(drawn(page))
    typed(page, "@edit.fl")
    assert set(drawn(page)) == {"@edit.flip.horizontal", "@edit.flip.vertical"}
    typed(page, "@edit.sc")
    page.keyboard.press("Enter")
    settle(page, 80)
    assert page.locator("#mc-plus-room .input").input_value() == "@edit.scale "


def test_the_list_offers_the_conversations_masks(page):
    room(page)
    typed(page, "@mas")
    assert "@mask" in drawn(page) and "@mask.cutout" in drawn(page) and "@mask.1" not in drawn(page)
    shown(page, target="mask", prompt="the jacket", mask=MASK)
    typed(page, "@mask.1")
    assert drawn(page) == ["@mask.1"]


def test_the_list_offers_the_ways_to_join_pictures(page):
    room(page)
    typed(page, "@conca")
    assert drawn(page) == ["@concatenate."]
    typed(page, "@concatenate.")
    assert set(drawn(page)) == {"@concatenate.horizontal", "@concatenate.vertical", "@concatenate.upscale.horizontal",
                                "@concatenate.upscale.vertical"}
    typed(page, "@mask.cut")
    assert drawn(page) == ["@mask.cutout", "@mask.cutout.fit"]


def test_the_cards_of_a_sheet_and_of_an_upscale_to_a_size_say_what_was_asked(page):
    page.evaluate("openPlus()")
    said = shown(page, target="concatenate", prompt="horizontal; upscale",
                 outputs=[{"kind": "image", "number": 3, "width": 512, "height": 512, "url": OUT.format("t1")}])
    for words in ("@concatenate", "Joined pictures", "How they stand", "horizontal; upscale", "Again"):
        assert words in said, words
    said = shown(page, target="upscale", prompt="to 4mp", seq=9)
    assert "Its size" in said and "to 4mp" in said


def test_the_card_of_an_edit_says_its_steps(page):
    page.evaluate("openPlus()")
    said = shown(page, target="edit", prompt="scale 50%; noise 10%",
                 outputs=[{"kind": "image", "number": 3, "width": 512, "height": 512, "url": OUT.format("t1")}])
    for words in ("@edit", "Quick edit", "Its steps", "scale 50%; noise 10%", "Again"):
        assert words in said, words
    for words in ("fixed prompt", "Re-roll", "LoRAs"):
        assert words not in said, words


def test_the_card_of_a_mask_shows_it_and_offers_nothing_a_picture_has(page):
    page.evaluate("openPlus()")
    said = shown(page, target="mask", prompt="the jacket", mask=MASK)
    for words in ("@mask", "SAM2", "What it looked for", "the jacket"):
        assert words in said, words
    tiles = page.evaluate("$$('.job-out').map((one) => [one.title, one.dataset.media || '', "
                          "one.querySelectorAll('button').length, one.classList.contains('missing')])")
    assert len(tiles) == 1 and tiles[0][0].endswith("@mask.1") and tiles[0][1:3] == ["", 0]
    # With what it cut out, that picture first and the mask after it.
    shown(page, target="mask", prompt="the jacket; cutout white", mask=MASK, seq=9,
          outputs=[{"kind": "image", "number": 3, "width": 200, "height": 100, "url": OUT.format("t2")}])
    titles = page.evaluate("$$('.job-out').map((one) => one.title)")
    assert [title.split(" \u00b7 ")[-1] for title in titles] == ["@image.3", "@mask.1"]
    # Which of the two is the mask is said on it (2026-12-31: "what this second image is in the reply").
    assert page.evaluate("$$('.job-out').map((one) => (one.querySelector('.job-mask') || {}).textContent || '')") == [
        "", "Mask: @mask.1"]
