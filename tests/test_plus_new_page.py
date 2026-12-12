"""Conversation+'s room in Chromium: ``.new`` in the @ list and on Send (docs/28 §60).
The room of ``test_plus_loras_page`` -- its stand-in store's ``submitUpdates`` and the real
store's reading of a message (``NS.onlySaves``) -- with the objects folder served as
``mc_plus_api.objects`` lists it.

2026-12-12, the user: "I also need a way to create a macro from an attached image ...
please suggest a way to expand it for a create brand new"; then "what if I want to take a
macro from an uploaded attached image and add a lora all in the same prompt? Or I load a
macro from an image, and in another prompt, I add a LoRa, and I want to save that save the
current setup that's running as a brand new macro."
"""

from __future__ import annotations

import pytest

from test_plus_loras_page import attach_in_the_draft, details, room, rows, typed  # noqa: F401
from test_plus_page import browser, page, settle  # noqa: F401

NEW = "Save what it runs here as a new macro of yours, and send nothing"
PICTURE_NEW = "Save its settings as a new macro of yours, and send nothing"
OBJECTS = [
    {"name": "cars/cary.png", "kind": "image", "url": ""},
    {"name": "clip.mp4", "kind": "video", "url": ""},
    {"name": "manual.txt", "kind": "text"},
]

SERVE_OBJECTS = """(objects) => {
    const serve = window.serve;
    window.serve = (method, path, body) => {
        if (method === 'GET' && path === '/plus/objects') return {ok: true, objects};
        if (method === 'GET' && path === '/plus/wildcards') return {ok: true, names: []};
        return serve(method, path, body);
    };
}"""


def sent(room):
    return room.evaluate("calls.filter((c) => c[0] === 'submit').map((c) => c[1])")


def saves(room):
    return room.evaluate("calls.filter((c) => c[0] === 'update').map((c) => c[2])")


def press_send(room, box):
    box.press("Escape")
    box.press("Enter")
    settle(room, 250)


# -- the @ list ----------------------------------------------------------------------- #

def test_new_is_offered_after_every_macro_beside_update(room):
    typed(room, "@krea.cat.")
    assert rows(room)[:2] == ["@krea.cat.update", "@krea.cat.new"]
    assert details(room)[1] == NEW
    typed(room, "@ltx.move.n")
    assert rows(room) == ["@ltx.move.new"]


def test_new_is_offered_only_as_the_word_is_typed(room):
    typed(room, "@krea.cat.nz")
    assert "@krea.cat.new" not in rows(room)
    typed(room, "@krea.cat.ne")
    assert rows(room) == ["@krea.cat.new"]
    # Only after a macro there is.
    typed(room, "@krea.dog.n")
    assert "@krea.dog.new" not in rows(room)


def test_choosing_it_puts_it_in_whole(room):
    box = typed(room, "@krea.cat.n")
    room.keyboard.press("Enter")
    settle(room, 150)
    assert box.input_value() == "@krea.cat.new "
    assert not sent(room) and not saves(room)


def test_new_is_offered_after_a_picture_you_attached_that_holds_settings(room):
    attach_in_the_draft(room)
    typed(room, "@object.info.attach.beach.png.", 400)
    assert rows(room)[0] == "@object.info.attach.beach.png.new"
    assert details(room)[0] == PICTURE_NEW
    # The server's own pictures of the thread: portrait.png holds WanGP's settings.
    typed(room, "@object.info.attach.portrait.png.n", 400)
    assert rows(room)[0] == "@object.info.attach.portrait.png.new"
    # A name with a space is written in quotes, and .new goes after them.
    typed(room, '@object.info.attach."my photo".png.', 400)
    assert rows(room)[0] == '@object.info.attach."my photo".png.new'
    # Only once the name is followed by a dot, and only for the start of "new".
    typed(room, "@object.info.attach.beach.png", 400)
    assert "@object.info.attach.beach.png.new" not in rows(room)
    typed(room, "@object.info.attach.beach.png.x", 400)
    assert "@object.info.attach.beach.png.new" not in rows(room)


def test_new_is_not_offered_after_one_that_holds_no_settings_or_is_still_uploading(room):
    attach_in_the_draft(room)
    # scan.png is there and holds none; sunset.png is still on its way.
    typed(room, "@object.info.attach.scan.png.", 400)
    assert "@object.info.attach.scan.png.new" not in rows(room)
    typed(room, "@object.info.attach.sunset.png.", 400)
    assert "@object.info.attach.sunset.png.new" not in rows(room)


def test_new_is_offered_after_a_picture_or_a_video_of_your_objects_folder(room):
    room.evaluate(SERVE_OBJECTS, OBJECTS)
    typed(room, "@object.info.cars/cary.png.", 400)
    assert rows(room)[0] == "@object.info.cars/cary.png.new"
    assert details(room)[0] == PICTURE_NEW
    typed(room, "@object.info.clip.mp4.n", 400)
    assert rows(room)[0] == "@object.info.clip.mp4.new"
    typed(room, "@object.info.manual.txt.", 400)
    assert "@object.info.manual.txt.new" not in rows(room)


# -- Send ----------------------------------------------------------------------------- #

def test_a_new_alone_is_saved_said_on_the_status_line_and_nothing_is_sent(room):
    room.evaluate("""() => { window.answers.update = {saved: true, ok: true, kind: 'info',
        said: 'Saved @krea.cats, a new macro of @krea.cat.'}; }""")
    box = typed(room, "@krea.cat.new.krea.cats", 100)
    press_send(room, box)
    found = room.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind')})""")
    assert found == {"line": "Saved @krea.cats, a new macro of @krea.cat.", "kind": "info"}
    assert saves(room) == ["@krea.cat.new.krea.cats"]
    assert sent(room) == []
    assert box.input_value() == ""


def ready_in_the_draft(room):
    """A picture of this message, there and read, holding Forge's settings: nothing on
    its way, so Send may go."""
    room.evaluate("""(gif) => { window.fake.view.draft = {text: '', draftVersion: 1,
        attachment: {localId: 'a1', state: 'ready', token: 't1', name: 'beach.png', preview: gif, info: 'forge'},
        more: []};
        window.fake.announce(); }""", room.evaluate("GIF"))


def test_a_new_with_a_lora_and_a_picture_you_attached_is_saved_whole(room):
    # "take a macro from an uploaded attached image and add a lora all in the same prompt"
    ready_in_the_draft(room)
    text = "@object.info.attach.beach.png.new.krea.beach @forge.lora.realism.safetensors@0.6"
    box = typed(room, text, 400)
    press_send(room, box)
    assert saves(room) == [text]
    assert sent(room) == []


def test_an_update_with_a_lora_is_saved_too(room):
    text = "@krea.cat.update @forge.lora.realism.safetensors@0.6"
    box = typed(room, text, 400)
    press_send(room, box)
    assert saves(room) == [text]
    assert sent(room) == []


def test_a_refused_new_is_a_warning_and_the_words_stay(room):
    said = "There is already a macro called @krea.cats: @krea.cats.update saves into it, or give the new one another name."
    room.evaluate("(said) => { window.answers.update = {saved: true, ok: false, said, kind: 'warn'}; }", said)
    box = typed(room, "@krea.cat.new.krea.cats", 100)
    press_send(room, box)
    found = room.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind'),
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1])})""")
    assert found["line"] == said and found["kind"] == "warn" and said in found["logged"]
    assert sent(room) == []
    assert box.input_value() == "@krea.cat.new.krea.cats"


def test_one_that_saves_nothing_is_sent_as_words(room):
    room.evaluate("window.answers.update = null")
    box = typed(room, "@weather.new.season", 100)
    press_send(room, box)
    assert sent(room) == ["@weather.new.season"]


@pytest.mark.parametrize("text", ["make a cat @krea.cat.new", "@krea.cat.new.krea.cats now blue"])
def test_a_new_among_words_is_sent_for_the_server_to_refuse(room, text):
    # Send refuses it with a sentence (mc_llm_conversation_ops._new_refusal): the page
    # saves nothing of it.
    box = typed(room, text, 100)
    press_send(room, box)
    assert saves(room) == []
    assert sent(room) == [text]
