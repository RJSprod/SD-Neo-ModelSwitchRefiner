"""Conversation+'s room in Chromium: @forge.lora, @NAME.update, @object.info.attach and a
paste (docs/28 §38 to §41). The room's own page and stand-ins (``test_plus_page``), with
Forge's LoRAs served as ``mc_plus_api.loras`` lists them, the thread's attachments as
``mc_plus_api.attached`` does, and the store's reading of an update
(``javascript/forge_assistant_store.js``'s ``onlyUpdates``) on the page.

2026-12-11, the user's words: "I cannot stress enough, the real time search for lora
happens in line, and even if a lora is name exactly as i type, soon as i select it, it
will be inserted as the lora full correct name. Some lora have a " " space in the name, so
its okay to insert them into the notation in quotes as a string ... Also, teh lora search,
just like @image, should show the lora thumbnail next to its name in the pop up list."
"""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "javascript" / "forge_assistant_store.js"

PICTURE = "/model-chain/conversation/v2/plus/loras/picture?name="
LORAS = [
    {"name": "realism.safetensors", "folder": "", "weight": None, "family": "krea2",
     "url": PICTURE + "realism.safetensors"},
    {"name": "photo real.safetensors", "folder": "people", "weight": 0.8, "family": "krea2",
     "url": PICTURE + "photo%20real.safetensors"},
    {"name": "anime.safetensors", "folder": "real/styles", "weight": None, "family": "moss", "url": ""},
    {"name": "detail tweaker.safetensors", "folder": "", "weight": -1.5, "family": "", "url": ""},
]
FILE = "/model-chain/conversation/v2/file?name="
ATTACHED = [
    {"name": "portrait.png", "kind": "image", "info": "wangp", "url": FILE + "portrait.png"},
    {"name": "beach.png", "kind": "image", "info": "", "url": FILE + "beach.png"},
    {"name": "my photo.png", "kind": "image", "info": "forge", "url": FILE + "my%20photo.png"},
]
# A small PNG: the one LoRA whose picture is served.
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPj/HwADAgH/"
                       "kkn9rwAAAABJRU5ErkJggg==")

SERVE = """([loras, attached]) => {
    // The store's own reading of an update; the room's store stays the stand-in.
    const NS = window.forgeAssistant;
    NS.plusStore = undefined;
    NS.store = () => window.fake;
    // The panel's reading of a paste, as the shell offers it to every view.
    NS.shell.pastedFiles = (event, input, options) => NS.pastedFiles(event, input, options);
    const serve = window.serve;
    window.serve = (method, path, body) => {
        if (method === 'GET' && path === '/plus/loras') {
            return window.lorasAnswer || {ok: true, loras: window.loras || loras, default: 0.5};
        }
        if (method === 'GET' && path.indexOf('/plus/attached?') === 0) {
            return {ok: true, attached: window.attached || attached};
        }
        return serve(method, path, body);
    };
    // @NAME.update, as the store answers it: `window.answers.update` is what it says,
    // null for names that are no macro's.
    window.fake.submitUpdates = function (key) {
        calls.push(['update', key, this.view.draft.text]);
        const outcome = window.answers.update === undefined
            ? {saved: true, ok: true, said: '@krea.cat now has 2 LoRAs.', kind: 'info'} : window.answers.update;
        if (outcome && outcome.ok) this.view.draft = {text: '', attachment: null, draftVersion: 2};
        this.announce();
        return Promise.resolve(outcome);
    };
    window.fake.setDraftText = function (text, key) { calls.push(['draft', text, key || null]);
        this.view.draft.text = text; };
}"""


@pytest.fixture()
def room(page):
    def picture(route):
        if "realism.safetensors" in route.request.url and "photo" not in route.request.url:
            route.fulfill(body=PNG, content_type="image/png")
        else:
            route.fulfill(status=404, body="")
    page.route("**/plus/loras/picture**", picture)
    page.add_script_tag(content=STORE.read_text(encoding="utf-8"))
    page.evaluate(SERVE, [LORAS, ATTACHED])
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, ask_first: false, pin: '', bbox: false, jobs: {}})")
    settle(page, 150)
    return page


def typed(room, text, wait=250):
    box = room.locator("#mc-plus-room .input")
    box.click()
    box.press("Control+a")
    box.press("Backspace")
    box.type(text)
    settle(room, wait)
    return box


def rows(room):
    return room.evaluate("$$('.atlist .at-row .at-name').map((n) => n.textContent)")


def details(room):
    return room.evaluate("$$('.atlist .at-row').map((r) => (r.querySelector('.at-detail') || {}).textContent || '')")


def asked(room, prefix):
    return room.evaluate("(prefix) => requests('GET', prefix).length", prefix)


# -- @forge.lora --------------------------------------------------------------------- #

def test_the_word_is_offered_and_goes_on_to_forges_loras(room):
    box = typed(room, "a cat with @for")
    assert rows(room)[0] == "@forge.lora."
    assert details(room)[0] == "A Forge LoRA for a macro, at a strength you choose"
    room.keyboard.press("Enter")
    settle(room, 300)
    # No space after it, and the list stays, now with Forge's LoRAs by their file names.
    assert box.input_value() == "a cat with @forge.lora."
    assert rows(room) == ["realism.safetensors", "photo real.safetensors", "anime.safetensors",
                          "detail tweaker.safetensors"]
    # Its folder, the model it is for, and the strength it is added at.
    assert details(room) == ["Krea 2 · strength 0.5", "people/ · Krea 2 · strength 0.8",
                             "real/styles/ · MOSS-Image · strength 0.5", "strength -1.5"]
    assert not room.evaluate("calls.filter((c) => c[0] === 'submit')")


def test_typing_narrows_the_list_as_the_extra_networks_search_does(room):
    typed(room, "@forge.lora.real")
    # Names that start with it, then names that hold it, then those whose folder does.
    assert rows(room) == ["realism.safetensors", "photo real.safetensors", "anime.safetensors"]
    typed(room, "@forge.lora.REALI")
    assert rows(room) == ["realism.safetensors"]
    typed(room, "@forge.lora.people/")
    assert rows(room) == ["photo real.safetensors"]


def test_a_chosen_lora_is_put_in_by_its_full_name(room):
    box = typed(room, "@forge.lora.reali")
    room.keyboard.press("Enter")
    settle(room, 150)
    assert box.input_value() == "@forge.lora.realism.safetensors "
    assert room.evaluate("$('.atlist').hidden")


def test_a_name_with_a_space_is_put_in_quoted_before_its_extension(room):
    box = typed(room, "@forge.lora.photo")
    room.keyboard.press("Enter")
    settle(room, 150)
    assert box.input_value() == '@forge.lora."photo real".safetensors '


def test_a_name_typed_in_quotes_with_a_space_still_narrows(room):
    box = typed(room, 'try @forge.lora."photo r')
    assert rows(room) == ["photo real.safetensors"]
    room.keyboard.press("Tab")
    settle(room, 150)
    assert box.input_value() == 'try @forge.lora."photo real".safetensors '


def test_an_at_after_a_lora_offers_its_preferred_weight_or_the_default(room):
    box = typed(room, '@forge.lora."photo real".safetensors @', 350)
    assert rows(room)[0] == "@0.8"
    assert details(room)[0] == "Its card's Preferred weight — or type your own, from -10 to 10"
    room.keyboard.press("Enter")
    settle(room, 150)
    assert box.input_value() == '@forge.lora."photo real".safetensors @0.8 '
    typed(room, "@forge.lora.realism.safetensors @", 350)
    assert rows(room)[0] == "@0.5"
    assert details(room)[0] == "The default strength — or type your own, from -10 to 10"
    # Written without its extension, as the server reads it too.
    typed(room, '@forge.lora."photo real" @', 350)
    assert rows(room)[0] == "@0.8"


def test_a_strength_you_type_is_your_own(room):
    box = typed(room, '@forge.lora."photo real".safetensors @0.7', 350)
    assert "@0.8" not in rows(room)
    box.press("Enter")
    settle(room, 200)
    assert room.evaluate("calls.filter((c) => c[0] === 'submit').map((c) => c[1])") == [
        '@forge.lora."photo real".safetensors @0.7']


def test_no_strength_is_offered_after_a_lora_that_ended_a_sentence(room):
    typed(room, "use @forge.lora.realism.safetensors. @", 350)
    assert room.evaluate("$$('.atlist .at-row').filter((r) => /^@-?\\d/.test("
                         "r.querySelector('.at-name').textContent)).length") == 0


def test_a_lora_shows_its_picture_and_one_without_shows_its_initials(room):
    typed(room, "@forge.lora.", 600)
    shown = room.evaluate("""$$('.atlist .at-row').map((r) => {
        const img = r.querySelector('img.at-thumb');
        const letters = r.querySelector('.at-initials');
        return img ? ['picture', img.getAttribute('src').slice(0, 5)] : ['letters', letters.textContent]; })""")
    assert shown == [["picture", "blob:"], ["letters", "PR"], ["letters", "AN"], ["letters", "DT"]]
    # Drawn again at the next key, the picture is there at once and not asked again.
    fetched = room.evaluate("performance.getEntriesByType('resource').filter((e) => "
                            "e.name.indexOf('loras/picture') !== -1).length")
    # Drawn in the same moment as the key, before anything could be fetched.
    drawn = room.evaluate("""() => { const box = $('.input');
        box.value = '@forge.lora.re'; box.setSelectionRange(box.value.length, box.value.length);
        box.dispatchEvent(new Event('input', {bubbles: true}));
        const thumb = $('.atlist .at-row img.at-thumb');
        return thumb ? thumb.getAttribute('src').slice(0, 5) : null; }""")
    assert drawn == "blob:"
    typed(room, "@forge.lora.r", 0)
    assert room.evaluate("!!$('.atlist .at-row img.at-thumb')")
    settle(room, 300)
    assert room.evaluate("performance.getEntriesByType('resource').filter((e) => "
                         "e.name.indexOf('loras/picture') !== -1).length") == fetched


def test_the_list_is_asked_for_once_while_it_is_fresh(room):
    typed(room, "@forge.lora.r")
    typed(room, "@forge.lora.an")
    typed(room, "@forge.lora.")
    assert asked(room, "/plus/loras") == 1


def test_a_list_that_cannot_be_had_says_so_and_enter_sends_the_words(room):
    room.evaluate("window.lorasAnswer = new Error(\"Forge's LoRAs could not be listed.\")")
    box = typed(room, "@forge.lora.", 400)
    assert rows(room) == ["Forge's LoRAs could not be listed."]
    assert room.evaluate("$('.atlist .at-row').getAttribute('aria-disabled')") == "true"
    box.press("Enter")
    settle(room, 200)
    assert room.evaluate("$('.atlist').hidden")
    assert room.evaluate("calls.filter((c) => c[0] === 'submit').map((c) => c[1])") == ["@forge.lora."]


def test_forge_with_no_loras_or_no_match_says_so(room):
    room.evaluate("window.loras = []")
    typed(room, "@forge.lora.", 400)
    assert rows(room) == ["Forge has no LoRAs"]


def test_a_lora_no_name_holds_says_so(room):
    typed(room, "@forge.lora.zebra", 400)
    assert rows(room) == ["No LoRA's name holds that"]
    # A click on it chooses nothing and puts the list away.
    room.evaluate("$('.atlist .at-row').dispatchEvent(new MouseEvent('mousedown', {bubbles: true}))")
    room.evaluate("$('.atlist .at-row').click()")
    settle(room, 100)
    assert room.locator("#mc-plus-room .input").input_value() == "@forge.lora.zebra"


# -- @NAME.update -------------------------------------------------------------------- #

def test_update_is_offered_after_every_macro_a_wangp_one_too(room):
    # 2026-12-12: "all of the settings should be capable of being recorded as default by
    # .update" -- a WanGP macro's size, settings and seed are saved into it too.
    box = typed(room, "@krea.cat.u")
    assert rows(room)[0] == "@krea.cat.update"
    assert details(room)[0] == "Save its last run here into it, and send nothing"
    room.keyboard.press("Enter")
    settle(room, 150)
    assert box.input_value() == "@krea.cat.update "
    typed(room, "@ltx.move.u")
    assert rows(room)[0] == "@ltx.move.update"


def test_update_is_offered_only_as_the_word_is_typed(room):
    typed(room, "@krea.cat.zz")
    assert "@krea.cat.update" not in rows(room)
    typed(room, "@krea.cat.upd")
    assert rows(room)[0] == "@krea.cat.update"


def test_an_update_alone_is_saved_and_said_on_the_status_line_and_nothing_is_sent(room):
    box = typed(room, "@krea.cat.update", 100)
    box.press("Escape")
    box.press("Enter")
    settle(room, 250)
    found = room.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind'),
        updates: calls.filter((c) => c[0] === 'update').map((c) => c[2]),
        sent: calls.filter((c) => c[0] === 'submit').length})""")
    assert found == {"line": "@krea.cat now has 2 LoRAs.", "kind": "info", "updates": ["@krea.cat.update"],
                     "sent": 0}
    assert box.input_value() == ""


def test_a_refused_update_is_a_warning_in_the_log_and_the_words_stay(room):
    said = "@krea.cat has not run in this conversation yet."
    room.evaluate("(said) => { window.answers.update = {saved: true, ok: false, said, kind: 'warn'}; }", said)
    box = typed(room, "@krea.cat.update", 100)
    box.press("Escape")
    box.press("Enter")
    settle(room, 250)
    found = room.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind'),
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1]),
        sent: calls.filter((c) => c[0] === 'submit').length})""")
    assert found["line"] == said and found["kind"] == "warn" and said in found["logged"]
    assert found["sent"] == 0
    assert box.input_value() == "@krea.cat.update"


def test_an_update_a_script_put_in_the_box_is_saved_as_the_box_holds_it(room):
    # No input event: the draft has not heard of it, and the box is what is saved.
    room.evaluate("() => { $('.input').value = '@krea.cat.update'; }")
    room.locator("#mc-plus-room .input").press("Enter")
    settle(room, 250)
    found = room.evaluate("""() => ({updates: calls.filter((c) => c[0] === 'update').map((c) => c[2]),
        sent: calls.filter((c) => c[0] === 'submit').length})""")
    assert found == {"updates": ["@krea.cat.update"], "sent": 0}


def test_an_update_that_fails_on_its_way_is_said_and_the_next_press_works(room):
    room.evaluate("""() => { const was = window.fake.submitUpdates; let first = true;
        window.fake.submitUpdates = function (key) {
            if (!first) return was.call(this, key);
            first = false;
            calls.push(['update', key, 'lost']);
            return Promise.reject(new Error('The page lost its way.'));
        }; }""")
    box = typed(room, "@krea.cat.update", 100)
    box.press("Escape")
    box.press("Enter")
    settle(room, 250)
    found = room.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind'),
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1])})""")
    assert found["line"] == "The page lost its way." and found["kind"] == "warn"
    assert "The page lost its way." in found["logged"]
    assert box.input_value() == "@krea.cat.update"
    box.press("Enter")
    settle(room, 250)
    assert room.evaluate("calls.filter((c) => c[0] === 'update').map((c) => c[2])") == [
        "lost", "@krea.cat.update"]
    assert room.evaluate("$('.status .line').textContent") == "@krea.cat now has 2 LoRAs."
    assert box.input_value() == ""


def test_names_that_are_no_macro_are_sent_as_words(room):
    room.evaluate("window.answers.update = null")
    box = typed(room, "@weather.update", 100)
    box.press("Escape")
    box.press("Enter")
    settle(room, 250)
    assert room.evaluate("calls.filter((c) => c[0] === 'submit').map((c) => c[1])") == ["@weather.update"]


def test_a_message_with_words_besides_is_sent_and_saves_nothing(room):
    box = typed(room, "a cat @krea.cat.update now", 100)
    box.press("Escape")
    box.press("Enter")
    settle(room, 250)
    found = room.evaluate("""() => ({updates: calls.filter((c) => c[0] === 'update').length,
        sent: calls.filter((c) => c[0] === 'submit').map((c) => c[1])})""")
    assert found == {"updates": 0, "sent": ["a cat @krea.cat.update now"]}


def test_a_second_press_while_it_saves_does_nothing(room):
    room.evaluate("""() => { const was = window.fake.submitUpdates; window.fake.submitUpdates = function (key) {
        calls.push(['update', key, this.view.draft.text]);
        return new Promise((resolve) => { window.letGo = () => resolve(was.call({view: this.view,
            announce: () => this.announce()}, key)); }); }; }""")
    box = typed(room, "@krea.cat.update", 100)
    box.press("Escape")
    box.press("Enter")
    box.press("Enter")
    room.evaluate("$('.send').click()")
    settle(room, 100)
    assert room.evaluate("calls.filter((c) => c[0] === 'update').length") == 1
    room.evaluate("window.letGo()")
    settle(room, 200)
    assert room.evaluate("calls.filter((c) => c[0] === 'submit').length") == 0


# -- @object.info.attach ------------------------------------------------------------- #

def attach_in_the_draft(room):
    room.evaluate("""(gif) => { window.fake.view.draft = {text: '', draftVersion: 1,
        attachment: {localId: 'a1', state: 'ready', token: 't1', name: 'beach.png', preview: gif, info: 'forge'},
        more: [{localId: 'a2', state: 'uploading', name: 'sunset.png', preview: gif},
               {localId: 'a3', state: 'ready', token: 't3', name: 'scan.png', preview: gif, info: ''}]};
        window.fake.announce(); }""", room.evaluate("GIF"))


def test_info_goes_on_to_what_you_attached_in_this_thread(room):
    attach_in_the_draft(room)
    box = typed(room, "show me @object.info.", 400)
    assert rows(room)[0] == "@object.info.attach."
    assert details(room)[0] == "A picture or video you attached in this conversation, by its settings"
    room.keyboard.press("Enter")
    settle(room, 300)
    assert box.input_value() == "show me @object.info.attach."
    # The message being written's own first, then the thread's, a name once.
    assert rows(room) == ["beach.png", "sunset.png", "scan.png", "portrait.png", "my photo.png"]
    assert details(room) == ["Its Forge settings, as a macro for this conversation", "Still uploading",
                             "Holds no settings", "Its WanGP settings, as a macro for this conversation",
                             "Its Forge settings, as a macro for this conversation"]
    assert asked(room, "/plus/attached?character=Ada&thread=t1") == 1


def test_a_picture_held_from_the_thread_is_no_attachment_of_its_own(room):
    room.evaluate("""(gif) => { window.fake.view.draft = {text: '', draftVersion: 1,
        attachment: {localId: 'h1', state: 'ready', ref: {kind: 'image', number: 3}, kind: '',
                     name: '@image.3', preview: gif},
        more: [{localId: 'a1', state: 'ready', token: 't1', name: 'beach.png', preview: gif, info: 'forge'},
               {localId: 'a2', state: 'failed', name: 'broken.png', preview: gif}]};
        window.fake.announce(); }""", room.evaluate("GIF"))
    typed(room, "@object.info.attach.", 400)
    assert rows(room) == ["beach.png", "portrait.png", "my photo.png"]


def test_a_name_the_message_holds_twice_is_listed_once(room):
    room.evaluate("""(gif) => { window.fake.view.draft = {text: '', draftVersion: 1,
        attachment: {localId: 'a1', state: 'ready', token: 't1', name: 'beach.png', preview: gif, info: 'forge'},
        more: [{localId: 'a2', state: 'ready', token: 't2', name: 'Beach.png', preview: gif, info: ''}]};
        window.fake.announce(); }""", room.evaluate("GIF"))
    typed(room, "@object.info.attach.", 400)
    assert rows(room) == ["beach.png", "portrait.png", "my photo.png"]


def test_a_name_and_what_it_holds_are_a_line_each(room):
    # A file's name can be long: its name over what it is, for LoRAs and attachments.
    attach_in_the_draft(room)
    for text in ("@forge.lora.", "@object.info.attach."):
        typed(room, text, 400)
        stacked = room.evaluate("""() => $$('.atlist .at-row').map((row) => {
            const name = row.querySelector('.at-name').getBoundingClientRect();
            const detail = row.querySelector('.at-detail').getBoundingClientRect();
            return detail.top >= name.bottom - 1 && Math.abs(detail.left - name.left) < 1; })""")
        assert stacked and all(stacked), text


def test_an_attachment_shows_a_small_copy_of_itself(room):
    attach_in_the_draft(room)
    typed(room, "@object.info.attach.", 400)
    shown = room.evaluate("$$('.atlist .at-row').map((r) => { const t = r.querySelector('img.at-thumb');"
                          " return t ? t.getAttribute('src') : null; })")
    gif = room.evaluate("GIF")
    assert shown == [gif] * 5
    # The thread's are asked for with the conversation's key, as every picture of it is.
    pictures = room.evaluate("calls.filter((c) => c[0] === 'picture').map((c) => c[1])")
    assert FILE + "portrait.png" in pictures and FILE + "my%20photo.png" in pictures


def test_a_chosen_attachment_is_put_in_whole_in_quotes_where_it_has_a_space(room):
    box = typed(room, "show me the prompt from @object.info.attach.my", 400)
    assert rows(room) == ["my photo.png"]
    room.keyboard.press("Enter")
    settle(room, 150)
    assert box.input_value() == 'show me the prompt from @object.info.attach."my photo".png '
    box = typed(room, '@object.info.attach."my p', 300)
    assert rows(room) == ["my photo.png"]


def test_info_is_offered_for_attachments_when_the_folder_has_no_picture(room):
    room.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) =>
        m === 'GET' && p === '/plus/objects' ? {ok: true, objects: [{name: 'notes.txt', kind: 'text'}]}
        : serve(m, p, b); }""")
    typed(room, "@object.", 400)
    assert "@object.info." in rows(room)
    typed(room, "@object.in", 400)
    assert rows(room) == ["@object.info."]
    room.evaluate("window.attached = []")
    room.evaluate("""() => { window.fake.view.selection = {character: 'Ada', thread: 't7', epoch: 'e7'};
        window.fake.announce(); }""")
    typed(room, "@object.", 400)
    assert "@object.info." not in rows(room)
    typed(room, "@object.in", 400)
    assert rows(room) == []


def test_each_thread_is_asked_for_its_own_attachments(room):
    typed(room, "@object.info.attach.", 400)
    room.evaluate("""() => { window.fake.view.selection = {character: 'Ada', thread: 't7', epoch: 'e7'};
        window.attached = [{name: 'dog.png', kind: 'image', info: 'forge', url: ''}];
        window.fake.announce(); }""")
    typed(room, "@object.info.attach.", 400)
    assert rows(room) == ["dog.png"]
    assert asked(room, "/plus/attached?character=Ada&thread=t7") == 1


def test_another_threads_attachments_are_never_offered_while_this_ones_come(room):
    typed(room, "@object.info.attach.", 400)
    assert rows(room) == ["portrait.png", "beach.png", "my photo.png"]
    room.evaluate("""() => { window.hold = '/plus/attached?character=Ada&thread=t7';
        window.fake.view.selection = {character: 'Ada', thread: 't7', epoch: 'e7'};
        window.attached = [{name: 'dog.png', kind: 'image', info: 'forge', url: ''}];
        window.fake.announce(); }""")
    typed(room, "@object.info.attach.", 400)
    assert asked(room, "/plus/attached?character=Ada&thread=t7") == 1
    assert rows(room) == []
    room.evaluate("window.release()")
    settle(room, 300)
    assert rows(room) == ["dog.png"]


# -- the card ------------------------------------------------------------------------ #

def test_a_card_says_which_loras_the_conversation_added(room):
    room.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j20": job(id="j20", thread_loras=[
            {"file": "realism.safetensors", "name": "realism", "weight": -0.5},
            {"file": "photo real.safetensors", "name": "photo real", "weight": 0.8}]),
            "j21": job(id="j21")}},
        reply_with('<macro name="krea.cat">x</macro> <macro name="krea.cat">y</macro>', ["j20", "j21"])])
    settle(room, 150)
    lines = room.evaluate("$$('.job').map((c) => [...c.querySelectorAll('.job-loras')].map((n) => n.textContent))")
    assert lines == [["LoRAs from this conversation: realism.safetensors -0.5 · photo real.safetensors 0.8"], []]


# -- a paste ------------------------------------------------------------------------- #

PASTE = """([files, words]) => {
    const box = $('.input');
    box.focus();
    const transfer = new DataTransfer();
    files.forEach(([name, type]) => transfer.items.add(new File(['x'], name, {type})));
    if (words) transfer.setData('text/plain', words);
    const event = new ClipboardEvent('paste', {clipboardData: transfer, bubbles: true, cancelable: true,
                                               composed: true});
    return !box.dispatchEvent(event);
}"""


def test_a_pasted_picture_goes_with_the_message_into_this_rooms_draft(room):
    box = typed(room, "look ", 50)
    taken = room.evaluate(PASTE, [[["cat.png", "image/png"], ["clip.mp4", "video/mp4"]], "at these"])
    settle(room, 100)
    assert taken is True
    assert room.evaluate("calls.filter((c) => c[0] === 'picked').map((c) => c.slice(1))") == [
        ["cat.png,clip.mp4", True]]
    assert box.input_value() == "look at these"
    assert room.evaluate("$('.status .line').textContent") == "picked here"


def test_a_picture_pasted_from_the_clipboard_is_named_by_the_time_it_came(room):
    room.evaluate(PASTE, [[["image.png", "image/png"]], ""])
    settle(room, 100)
    picked = room.evaluate("calls.filter((c) => c[0] === 'picked').map((c) => c[1])")
    assert len(picked) == 1 and picked[0].startswith("pasted-") and picked[0].endswith(".png")


def test_a_paste_before_the_conversation_is_ready_is_said_and_nothing_is_picked(room):
    taken = room.evaluate("(args) => { window.forgeAssistant.plus.current().view = null; return ("
                          + PASTE + ")(args); }", [[["cat.png", "image/png"]], ""])
    settle(room, 50)
    assert taken is True
    assert room.evaluate("calls.filter((c) => c[0] === 'picked').length") == 0
    room.evaluate("window.fake.announce()")
    settle(room, 150)
    assert room.evaluate("[$('.status .line').textContent, $('.status').getAttribute('data-kind')]") == [
        "This conversation is not ready for a picture yet.", "warn"]


def test_words_alone_are_the_boxs_own(room):
    taken = room.evaluate(PASTE, [[], "just words"])
    settle(room, 100)
    assert taken is False
    assert room.evaluate("calls.filter((c) => c[0] === 'picked').length") == 0
