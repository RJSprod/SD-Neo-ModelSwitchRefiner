"""Conversation+'s Settings on the page, In view, and a lone picture's size (docs/28 §44).

2026-12-12: "Let's go ahead and start to work on that conversation plus settings menu. I
want this to be a very lightweight version of the conversation button we currently have
in the conversation mode ... Just the simple stuff like top K and temperature and
response token length." And: "when there's a single media response, that media size
needs to be configurable. It's too big right now. I want that size to be in sync with
the size of media that appears in the gallery view. Height-wise, with fixed aspect
ratio, just scale it. Remember, this is supposed to be compact. So if it's going to be
dynamic now, let's make it dynamic to that slider That's off page when not on gallery
view."

The room is drawn as ``test_plus_page`` draws it, with the real pop-over.
"""

from __future__ import annotations

from test_plus_learn_page import SMALL, serve_guide
from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401

LAYER = ".mc-sheet-layer[data-sheet=\"plus-settings\"]"
IN_VIEW_KEY = "forge-assistant:/:plus-gallery-in-view"

CONTROLS = [
    {"key": "temperature", "label": "Temperature", "kind": "number", "own": False, "value": 0.8,
     "min": 0.0, "max": 2.0, "step": 0.05, "info": "Higher is more varied"},
    {"key": "top_k", "label": "Top-k", "kind": "number", "own": True, "value": 12, "min": 0,
     "max": 200, "step": 1, "info": "0 = off"},
    {"key": "top_p", "label": "Top-p", "kind": "number", "own": False, "value": 0.95, "min": 0.0,
     "max": 1.0, "step": 0.01, "info": "1 = off"},
    {"key": "reply_tokens", "label": "Reply length", "kind": "choice", "own": False, "value": 8192,
     "choices": [{"value": n, "label": f"{n:,} tokens"} for n in (512, 1024, 2048, 4096, 8192, 16384)]},
]


def serve_settings(page, controls=CONTROLS, model="Qwen4 27B", refuse=""):
    """``/plus/settings`` answered as the route answers it: the controls, with a POST's
    value kept (``own``) or ``refuse``'s words, and a reset forgetting them all."""
    page.evaluate("""([controls, model, refuse]) => {
        window.held = JSON.parse(JSON.stringify(controls));
        const answer = () => ({ok: true, character: "Ada", model, controls: window.held,
                               own: window.held.filter((c) => c.own).length});
        const serve = window.serve;
        window.serve = (m, p, b) => {
            if (p.indexOf("/plus/settings") !== 0) return serve(m, p, b);
            if (m === "GET") return answer();
            if (refuse) return new Error(refuse);
            if (b.reset) window.held.forEach((c) => { c.own = false; });
            else window.held.forEach((c) => { if (c.key === b.key) { c.value = b.value; c.own = true; } });
            return answer();
        };
    }""", [controls, model, refuse])


def opened(page):
    assert page.evaluate("openPlus()")
    settle(page)


def settings(page):
    page.evaluate("$('.head .plus-settings').click()")
    settle(page, 150)


SHEET = """() => { const layer = document.querySelector('%s');
    if (!layer) return null;
    return {title: layer.querySelector('.mc-sheet-title').textContent,
            rows: [...layer.querySelectorAll('.mc-plus-settings-row')].map((row) =>
                [row.querySelector('.mc-plus-settings-label').textContent,
                 row.classList.contains('own'),
                 (row.querySelector('select, input') || {}).value,
                 (row.querySelector('.mc-plus-settings-value') || {}).textContent]),
            model: (layer.querySelector('.mc-plus-settings-model') || {}).textContent || '',
            reset: layer.querySelector('.mc-plus-settings-reset').disabled,
            said: (layer.querySelector('.mc-sheet-message') || {}).textContent || ''}; }""" % LAYER


def test_the_gear_beside_new_thread_opens_settings_for_the_character(page):
    opened(page)
    serve_settings(page)
    gear = page.evaluate("""() => { const gear = $('.head .plus-settings');
        return {text: gear.textContent, label: gear.getAttribute('aria-label'),
                after: gear.previousElementSibling.textContent}; }""")
    assert gear == {"text": "⚙", "label": "Settings", "after": "New thread"}

    settings(page)

    found = page.evaluate(SHEET)
    assert found["title"] == "Settings"
    assert found["rows"] == [["Temperature", False, "0.8", "0.80"], ["Top-k", True, "12", "12"],
                             ["Top-p", False, "0.95", "0.95"], ["Reply length", False, "8192", ""],
                             ["In view", False, "3", "3"]]
    assert found["model"] == "Unchanged ones are Qwen4 27B's own."
    assert found["reset"] is False, "one of them is Ada's own"
    assert page.evaluate("requests('GET', '/plus/settings').map((c) => c[2])") == [
        "/plus/settings?character=Ada"]


def test_a_change_is_kept_for_the_character_and_drawn_as_its_own(page):
    opened(page)
    serve_settings(page)
    settings(page)

    page.evaluate("""() => { const range = document.querySelector('%s [data-key="temperature"]');
        range.value = '1.25'; range.dispatchEvent(new Event('input'));
        range.dispatchEvent(new Event('change')); }""" % LAYER)
    settle(page, 100)

    assert page.evaluate("requests('POST', '/plus/settings').map((c) => c[3])") == [
        {"character": "Ada", "key": "temperature", "value": 1.25}]
    assert page.evaluate(SHEET)["rows"][0] == ["Temperature", True, "1.25", "1.25"]


def test_reply_length_is_sent_as_a_number(page):
    opened(page)
    serve_settings(page)
    settings(page)

    page.evaluate("""() => { const choice = document.querySelector('%s [data-key="reply_tokens"]');
        choice.value = '16384'; choice.dispatchEvent(new Event('change')); }""" % LAYER)
    settle(page, 100)

    assert page.evaluate("requests('POST', '/plus/settings').map((c) => c[3])") == [
        {"character": "Ada", "key": "reply_tokens", "value": 16384}]
    assert page.evaluate(SHEET)["rows"][3] == ["Reply length", True, "16384", ""]


def test_back_to_the_models_defaults_forgets_them_all(page):
    opened(page)
    serve_settings(page)
    settings(page)

    page.evaluate("document.querySelector('%s .mc-plus-settings-reset').click()" % LAYER)
    settle(page, 100)

    assert page.evaluate("requests('POST', '/plus/settings').map((c) => c[3])") == [
        {"character": "Ada", "reset": True}]
    found = page.evaluate(SHEET)
    assert [row[1] for row in found["rows"]] == [False] * 5
    assert found["reset"] is True and found["said"] == "Ada writes with the model's defaults again."
    assert not [c for c in page.evaluate("calls") if c[0] == "logged"]


def test_nothing_chosen_has_no_reset_to_press(page):
    opened(page)
    serve_settings(page, controls=[dict(control, own=False) for control in CONTROLS], model="")
    settings(page)

    found = page.evaluate(SHEET)
    assert found["reset"] is True and found["model"] == ""


def test_a_refused_change_is_put_back_and_said(page):
    opened(page)
    serve_settings(page, refuse="That is not one of Conversation+'s settings.")
    settings(page)

    page.evaluate("""() => { const range = document.querySelector('%s [data-key="top_p"]');
        range.value = '0.5'; range.dispatchEvent(new Event('input'));
        range.dispatchEvent(new Event('change')); }""" % LAYER)
    settle(page, 100)

    found = page.evaluate(SHEET)
    assert found["rows"][2] == ["Top-p", False, "0.95", "0.95"]
    assert found["said"] == "That is not one of Conversation+'s settings."
    assert page.evaluate("document.querySelector('%s [data-key=\"top_p\"]').disabled" % LAYER) is False
    assert ["logged", "That is not one of Conversation+'s settings.", "warn"] in page.evaluate(
        "calls.map((c) => c.slice(0, 3))")


def test_thinking_is_a_choice_for_a_model_that_thinks(page):
    opened(page)
    thinking = {"key": "thinking", "label": "Thinking", "kind": "choice", "own": False, "value": "off",
                "choices": [{"value": "off", "label": "Off"}, {"value": "high", "label": "High"}]}
    serve_settings(page, controls=[thinking] + CONTROLS)
    settings(page)

    page.evaluate("""() => { const choice = document.querySelector('%s [data-key="thinking"]');
        choice.value = 'high'; choice.dispatchEvent(new Event('change')); }""" % LAYER)
    settle(page, 100)

    assert page.evaluate("requests('POST', '/plus/settings').map((c) => c[3])") == [
        {"character": "Ada", "key": "thinking", "value": "high"}]


def test_a_second_press_of_the_gear_opens_nothing_more(page):
    opened(page)
    serve_settings(page)
    settings(page)
    settings(page)

    assert page.evaluate("document.querySelectorAll('%s').length" % LAYER) == 1


# ------------------------------------------------------------------ In view --

OUT = "/model-chain/conversation/v2/plus/output/{}/1"


def run(identifier, seq, call):
    return job(id=identifier, call=call, seq=seq,
               outputs=[{"kind": "image", "number": seq, "width": 160, "height": 120,
                         "url": OUT.format(identifier)}])


# Words enough to make a reply as wide as a reply is: one with no words is only as wide
# as its card's lines and buttons, and the two cards would be two widths.
WORDS = ("Here it is: the grey cat asleep on the sill in the morning light, curled up beside the "
         "window with the garden behind it. ")


def a_lone_picture_and_a_row(page):
    """Two replies, each one card with its gallery (one gallery a reply, docs/28 §91.4):
    one whose call ran once -- a lone picture -- and one whose call ran three times."""
    opened(page)
    jobs = {"j1": run("j1", 1, "j1"), "k1": run("k1", 2, "k1"), "k2": run("k2", 3, "k1"),
            "k3": run("k3", 4, "k1")}
    later = [{"index": 2, "role": "user", "text": "Again, three times."},
             {"index": 3, "role": "assistant", "text": WORDS + '<macro name="krea.cat">b</macro>',
              "plus_jobs": ["k1", "k2", "k3"]}]
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": jobs}, reply_with(WORDS + '<macro name="krea.cat">a</macro>', ["j1"], later)])
    settle(page, 250)


SIZES = """() => { const [lone, row] = $$('.job');
    const picture = lone.querySelector('.job-strip .strip-item img');
    const items = row.querySelectorAll('.strip-row .strip-item');
    return {lone: Math.round(picture.getBoundingClientRect().height),
            wide: Math.round(picture.getBoundingClientRect().width),
            tile: Math.round(items[0].getBoundingClientRect().width),
            count: row.querySelector('.strip-size-input').value,
            tiles: lone.querySelectorAll('.strip-item').length}; }"""


def test_a_lone_picture_is_as_tall_as_a_picture_of_a_row_of_runs(page):
    a_lone_picture_and_a_row(page)

    found = page.evaluate(SIZES)

    assert found["tiles"] == 1 and found["count"] == "3"
    assert abs(found["lone"] - found["tile"]) <= 1
    assert abs(found["wide"] - found["lone"]) <= 1, "a tile of its gallery: as wide as it is tall"


def test_in_view_in_settings_sizes_every_row_and_lone_picture_at_once(page):
    a_lone_picture_and_a_row(page)
    serve_settings(page)
    before = page.evaluate(SIZES)
    settings(page)

    page.evaluate("""() => { const range = document.querySelector('%s .mc-plus-settings-in-view input');
        range.value = '2'; range.dispatchEvent(new Event('input')); }""" % LAYER)
    settle(page, 150)

    found = page.evaluate(SIZES)
    assert page.evaluate("localStorage.getItem('%s')" % IN_VIEW_KEY) == "2"
    assert found["count"] == "2" and found["tile"] > before["tile"]
    assert abs(found["lone"] - found["tile"]) <= 1
    assert page.evaluate("document.querySelector('%s .mc-plus-settings-in-view .mc-plus-settings-value')"
                         ".textContent" % LAYER) == "2"


def test_more_in_view_than_fit_is_what_fits_for_a_lone_picture_as_for_a_row(page):
    a_lone_picture_and_a_row(page)
    page.evaluate("document.getElementById('mc-plus-room').style.width = '300px'")
    settle(page, 200)
    serve_settings(page)
    settings(page)
    most = page.evaluate("$$('.job')[1].querySelector('.strip-size-input').max")
    assert page.evaluate("document.querySelector('%s .mc-plus-settings-in-view input').max" % LAYER) == most

    page.evaluate("forgeAssistant.plus.setInView(8)")
    settle(page, 200)

    found = page.evaluate(SIZES)
    assert found["count"] == most and int(most) < 8
    assert abs(found["lone"] - found["tile"]) <= 1


def test_the_rows_own_slider_sizes_the_lone_picture_too(page):
    a_lone_picture_and_a_row(page)

    # At once, in the same moment as the row: never after a later resize happens to.
    before, at_once = page.evaluate("""() => { const [lone, row] = $$('.job');
        const gallery = lone.querySelector('.job-strip');
        const before = gallery.style.getPropertyValue('--strip-tile');
        const size = row.querySelector('.strip-size-input');
        size.value = '1'; size.dispatchEvent(new Event('input'));
        return [before, gallery.style.getPropertyValue('--strip-tile')]; }""")
    settle(page, 150)

    assert float(at_once[:-2]) > float(before[:-2])
    found = page.evaluate(SIZES)
    assert found["count"] == "1" and abs(found["lone"] - found["tile"]) <= 1


def test_a_card_is_drawn_at_its_size_from_its_first_frame(page):
    opened(page)

    # In the moment it is drawn, before any frame: never at a stand-in size first.
    tile = page.evaluate("""(made) => { setPlus({on: true, jobs: {j1: made}},
        [{index: 0, role: "user", text: "Make a cat."},
         {index: 1, role: "assistant", text: '<macro name="krea.cat">a</macro>', plus_jobs: ["j1"]}]);
        return $$('.job')[0].style.getPropertyValue('--job-tile'); }""", run("j1", 1, "j1"))

    assert tile.endswith("px") and float(tile[:-2]) > 0


def test_a_lone_picture_under_240_pixels_keeps_its_saves_to_glyphs(page):
    """A lone picture is a tile of its reply's gallery now (docs/28 §91.4), and keeps its
    saves to their glyphs as a tile does. The card's own picture, which showed their words
    from 240 pixels (`compact-media`), is gone with one gallery a reply."""
    a_lone_picture_and_a_row(page)
    found = page.evaluate("""() => { const card = $$('.job')[0];
        const save = card.querySelector('.job-strip .strip-item .job-save');
        return {tile: parseFloat(card.querySelector('.job-strip').style.getPropertyValue('--strip-tile')),
                size: getComputedStyle(save).fontSize,
                glyph: getComputedStyle(save, '::before').content}; }""")
    assert found["tile"] < 240
    assert found["size"] == "0px" and found["glyph"] not in ("none", "normal", "")


def test_a_narrower_card_is_sized_again_when_it_narrows(page):
    a_lone_picture_and_a_row(page)
    before = page.evaluate(SIZES)
    # A size written in the observer's own notification is a loop the browser reports.
    page.evaluate("""() => window.addEventListener('error', (event) => {
        if (/ResizeObserver/.test(String(event.message))) window.loopErrors = (window.loopErrors || 0) + 1; })""")

    page.evaluate("document.getElementById('mc-plus-room').style.width = '520px'")
    settle(page, 250)

    found = page.evaluate(SIZES)
    assert found["tile"] < before["tile"] and abs(found["lone"] - found["tile"]) <= 1
    assert page.evaluate("window.loopErrors || 0") == 0


# ------------------------------------------------------------------ Learn --

REASON = ("Learn runs only on the RTX 5090, so it never loads anywhere slower. LLM Studio's model is "
          "set to run on RTX 3090: move it there in Setup → Run on, then ask again.")


def test_learn_is_greyed_with_the_reason_where_it_cannot_run(page):
    opened(page)
    page.evaluate("""([text, reason]) => { const serve = window.serve; window.serve = (m, p, b) =>
        p === "/plus/guide" ? {ok: true, text, learn: {offered: false, reason}} : serve(m, p, b); }""",
                  [SMALL, REASON])

    page.evaluate("$('.head .learn').click()")
    settle(page, 150)

    found = page.evaluate("""() => { const layer = document.querySelector('.mc-sheet-layer[data-sheet="plus-learn"]');
        const ask = layer.querySelector('.mc-plus-learn-ask');
        return {off: ask.disabled, title: ask.title, said: layer.querySelector('.mc-sheet-message').textContent,
                failure: layer.querySelector('.mc-sheet-message').classList.contains('mc-sheet-message-failure'),
                guide: layer.querySelectorAll('.mc-plus-learn details').length}; }""")
    assert found == {"off": True, "title": REASON, "said": REASON, "failure": False, "guide": 4}
    assert not [c for c in page.evaluate("calls") if c[0] == "logged"]


def test_where_it_can_run_ask_about_this_is_offered(page):
    opened(page)
    serve_guide(page, SMALL)

    page.evaluate("$('.head .learn').click()")
    settle(page, 150)

    assert page.evaluate("document.querySelector('.mc-plus-learn-ask').disabled") is False


def test_settings_rows_take_the_sheets_width(page):
    """2026-12-17: "I thought it was wider." The macro editor's settings list shares
    ``.mc-plus-settings`` and starts its children at their own width; that had reached
    Settings' rows, so every slider was a few centimetres long."""
    from test_plus_learn_page import STYLE
    page.add_style_tag(content=STYLE)
    page.set_viewport_size({"width": 1200, "height": 900})
    opened(page)
    serve_settings(page)
    settings(page)
    settle(page, 300)
    found = page.evaluate("""() => { const l = document.querySelector('%s');
        const box = l.querySelector('.mc-plus-writes').getBoundingClientRect();
        const row = l.querySelector('.mc-plus-settings-row').getBoundingClientRect();
        const range = l.querySelector('.mc-plus-settings-range').getBoundingClientRect();
        return {row: Math.round(row.width) === Math.round(box.width), range: range.width > box.width / 2}; }""" % LAYER)
    assert found == {"row": True, "range": True}
