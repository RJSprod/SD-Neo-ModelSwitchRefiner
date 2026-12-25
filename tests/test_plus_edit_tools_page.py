"""The @ lists over the message editor's box, in Chromium (docs/28 §115).

2026-12-25: "add the ability for me to call tools inside of the edit of a previous
message. So if I type @f then that should start the drop down menu for @forge.lora."
Conversation+'s Edit opens a modal dialog, which puts the page behind it out of reach:
the room's own @ list and the conversation's pictures are drawn inside the dialog, over
its box. The room's real scripts and stylesheet against the stand-ins of
``test_plus_page.py`` and ``test_plus_loras_page.py``.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("playwright.sync_api")

from test_plus_loras_page import room  # noqa: E402,F401
from test_plus_edit_retry_page import editor, sent  # noqa: E402
from test_plus_page import ROOT, browser, page, settle, tap  # noqa: E402,F401

BOX = "dialog.mc-message-editor .mc-message-editor-text"
MEDIA = [{"name": "image.2", "kind": "image", "number": 2, "label": "Your picture"},
         {"name": "image.1", "kind": "image", "number": 1, "label": "Your picture"}]
CHOSEN = """() => document.querySelector('.mc-plus-edit-at').shadowRoot
    .querySelector('[aria-selected="true"] .at-name').textContent"""


@pytest.fixture()
def editing(room):  # noqa: F811
    """The room with your first message's editor open."""
    def media(route):
        route.fulfill(body=json.dumps({"ok": True, "media": MEDIA, "items": MEDIA}),
                      content_type="application/json")
    room.route("**/conversation/v2/media**", media)
    room.add_style_tag(content=(ROOT / "style.css").read_text(encoding="utf-8"))
    for name in ("mc_message_editor.js", "mc_media.js"):
        room.add_script_tag(content=(ROOT / "javascript" / name).read_text(encoding="utf-8"))
    open_edit(room)
    return room


def open_edit(room):  # noqa: F811
    tap(room, ".bubble.mine")
    settle(room, 80)
    room.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(room, 80)


def typed(page, text, wait=250):  # noqa: F811
    box = page.locator(BOX)
    box.press("Control+a")
    box.press("Backspace")
    box.type(text)
    settle(page, wait)
    return box


def rows(page):  # noqa: F811
    """The list's names, from the box up; [] while it is shut."""
    return page.evaluate("""() => { const host = document.querySelector('dialog .mc-plus-edit-at');
        const list = host && host.shadowRoot.querySelector('.atlist');
        return !list || list.hidden ? []
            : [...list.querySelectorAll('.at-name')].map((node) => node.textContent).reverse(); }""")


def value(page):  # noqa: F811
    return page.evaluate("(box) => document.querySelector(box).value", BOX)


def test_at_f_offers_forge_lora_and_goes_on_to_the_loras(editing):
    # A picture waiting in the composer is no part of the edit.
    editing.evaluate("""fake.view.draft.attachment = {state: 'ready', token: 'waiting', name: 'a.png'}""")
    box = typed(editing, "@krea.cat with @f")
    assert "@forge.lora." in rows(editing)
    for _ in rows(editing):
        if editing.evaluate(CHOSEN) == "@forge.lora.":
            break
        box.press("ArrowUp")
    box.press("Enter")
    settle(editing, 250)
    assert value(editing) == "@krea.cat with @forge.lora."
    assert "realism.safetensors" in rows(editing)
    # Asked with the edited words and its place in the thread, no upload among it.
    asked = [call[3] for call in editing.evaluate("requests('POST', '/plus/loras')")][-1]
    assert asked["text"].startswith("@krea.cat with @forge.lora") and asked["tokens"] == []
    assert asked["editing"] == 0
    box.type("realism")
    settle(editing, 250)
    box.press("Enter")
    assert value(editing).startswith("@krea.cat with @forge.lora.") and value(editing).endswith(" ")
    # Choosing sent nothing, and the editor is still open.
    assert sent(editing) == [] and editor(editing)["open"]


def test_a_tapped_row_is_chosen_and_the_words_go_with_send(editing):
    typed(editing, "@krea")
    assert "@krea.cat" in rows(editing)
    spot = editing.evaluate("""() => { const row = [...document.querySelector('.mc-plus-edit-at').shadowRoot
            .querySelectorAll('.at-row')].find((node) => node.textContent.indexOf('@krea.cat') === 0);
        const box = row.getBoundingClientRect(); return [box.left + 20, box.top + box.height / 2]; }""")
    # Held a while, as a finger does: the keyboard stays in the box, so the list does.
    editing.mouse.move(*spot)
    editing.mouse.down()
    settle(editing, 250)
    editing.mouse.up()
    settle(editing)
    assert value(editing) == "@krea.cat "
    assert editing.evaluate("(box) => document.activeElement === document.querySelector(box)", BOX)
    editing.locator(BOX).type("a dog")
    editing.locator(BOX).press("Enter")
    settle(editing, 150)
    assert [entry[0] for entry in sent(editing)] == ["resend_from_user"]
    assert sent(editing)[0][2]["text"] == "@krea.cat a dog"


def test_escape_puts_the_list_away_and_then_the_editor(editing):
    box = typed(editing, "@f")
    assert rows(editing)
    box.press("Escape")
    assert rows(editing) == [] and editor(editing)["open"]
    box.press("Escape")
    assert not editor(editing)["open"]
    assert editing.evaluate("document.querySelectorAll('.mc-plus-edit-at').length") == 0


def test_the_conversations_pictures_are_listed_in_the_dialog(editing):
    box = typed(editing, "like @image")
    shown = editing.evaluate("""() => { const list = document.querySelector('dialog .mc-media-list');
        return list && !list.hidden && [[...list.querySelectorAll('.mc-media-name')].map((n) => n.textContent),
                                        list.querySelector('.mc-media-foot').hidden]; }""")
    # Its libraries would open under the dialog: not offered here.
    assert shown == [["@image.1", "@image.2"], True]
    box.press("Enter")
    assert value(editing) == "like @image.2 "
    box.press("Escape")
    assert editor(editing)["open"]


def test_what_saves_a_macro_is_not_offered_in_an_edit(editing):
    typed(editing, "@krea.cat.")
    assert rows(editing) == []


def test_the_wildcards_manager_is_the_composers_alone(editing):
    editing.evaluate("""() => { window.mcWildcards = {open() {}};
        const serve = window.serve;
        window.serve = (method, path, body) => path.indexOf('/plus/wildcards') === 0
            ? {ok: true, names: ['hair']} : serve(method, path, body); }""")
    typed(editing, "@wildcard.")
    assert "@wildcard.hair" in rows(editing) and "Wildcards…" not in rows(editing)


def test_an_edit_opened_by_another_view_has_no_list(editing):
    """The Forge Assistant's panel edits a message in the same box, and gives it no tools."""
    editing.locator(BOX).press("Escape")
    editing.evaluate("mcMessageEditor.open({title: 'Edit', text: ''})")
    typed(editing, "@image")
    assert editing.evaluate("document.querySelectorAll('.mc-media-list:not([hidden])').length") == 0


@pytest.mark.parametrize("size", [(1000, 760), (390, 560)])
def test_the_list_is_over_the_box_and_on_the_glass(editing, size):
    editing.set_viewport_size({"width": size[0], "height": size[1]})
    typed(editing, "@")
    listed, box = editing.evaluate("""(box) => [document.querySelector('.mc-plus-edit-at').shadowRoot
        .querySelector('.atlist'), document.querySelector(box)].map((node) => {
            const found = node.getBoundingClientRect();
            return [found.left, found.top, found.right, found.bottom]; })""", BOX)
    assert listed[1] >= 0 and listed[3] <= box[1]
    assert abs(listed[0] - box[0]) < 1 and abs(listed[2] - box[2]) < 1
    # In front of the dialog, and pressed where it is drawn.
    assert editing.evaluate("([x, y]) => document.elementFromPoint(x, y).className",
                            [listed[0] + 30, listed[3] - 12]) == "mc-plus-edit-at"


def test_a_second_edit_has_its_lists_and_the_composer_keeps_its_own(editing):
    editing.locator(BOX).press("Escape")
    open_edit(editing)
    typed(editing, "@image")
    assert editing.evaluate("document.querySelectorAll('dialog .mc-media-list:not([hidden])').length") == 1
    box = typed(editing, "@f")
    assert editing.evaluate("document.querySelectorAll('.mc-plus-edit-at').length") == 1
    assert "@forge.lora." in rows(editing)
    box.press("Escape")
    box.press("Escape")
    composer = editing.locator("#mc-plus-room .input")
    composer.click()
    composer.type("@f")
    settle(editing, 250)
    assert "@forge.lora." in editing.evaluate("$$('.atlist .at-name').map((n) => n.textContent)")
