"""``@bbox`` in Conversation+'s room, drawn and pressed in Chromium: the editor under the
reply, the full view on the pop-over, moving, sizing, locking and grouping boxes, a new box
and its prompt, and what each press sends (docs/28).

2026-12-28, the user's words: "I can visualize and directly move around the box ! ... The UI
needs to also support our full view of up style the menus have, different colored our
highlighted boxes, easy to move and option to lock or group in the editor"; "I would like to
have to provide an input prompt for every new bbox I draw that the model will then create its
own replacement".

The room's own page and stand-ins (test_plus_page), with the editor's script and this
extension's stylesheet; the server's answers are those ``mc_plus_boxes`` gives.
"""

from __future__ import annotations

import base64
import copy
import io

import pytest

import mc_plus_boxes
from test_plus_compare_page import DARK, JS, ROOT
from test_plus_page import FAKES, PAGE, SCRIPTS, browser, settle  # noqa: F401

LAYOUT = {"caption": "A woman beside a red car on a wet street at night, film photo",
          "background": "neon shop fronts in the rain",
          "items": [
              {"label": "character", "person": 1, "caption": "a woman in a long green coat, wet hair, calm",
               "box": [100, 200, 400, 950]},
              {"label": "character", "person": 1, "part": "head", "caption": "short dark hair, looking left",
               "box": [200, 210, 300, 330]},
              {"label": "object", "caption": "a red saloon car, rain on its bonnet, headlights on",
               "box": [450, 500, 950, 900]},
              {"label": "text", "caption": "pink neon tubing", "text": "OPEN", "box": [600, 50, 800, 150]}]}
BOXES = {"id": "x0123456789ab", "word": "@image.7", "width": 1200, "height": 800, "macro": "@krea.photo",
         "label": "Krea 2", "most": 24, "pictures": [{"name": "@image.7", "url": "/pictures/one"}],
         "base": mc_plus_boxes.edit_of(LAYOUT), "edit": None, "rev": 0, "applied": False}
OFFERED = {"ok": True, "picture": False, "macro": False, "items": [
    {"name": "krea.photo", "kind": "macro", "url": "", "detail": "Run them with it, Krea 2"},
    {"name": "image.7", "kind": "picture", "url": "/pictures/one?small=1", "detail": "4 boxes, by @krea.photo"}]}

SERVE = """([offered, shown, picture]) => {
    const serve = window.serve;
    window.shown = shown;
    window.serve = (method, path, body) => {
        if (method !== 'POST' || path !== '/plus/boxes') return serve(method, path, body);
        const own = window.answers[body.do];
        if (own) return typeof own === 'function' ? own(body) : own;
        if (body.do === 'list') return offered;
        if (body.do === 'write') return {ok: true, token: 'w1'};
        if (body.do === 'written') return {ok: true, state: 'writing', items: null, said: ''};
        if (body.do === 'stop') return {ok: true};
        const kept = Object.assign({}, window.shown, {rev: window.shown.rev + 1, applied: body.do === 'apply',
                                                      edit: body.do === 'reset' ? null : body.edit});
        window.shown = kept;
        return {ok: true, said: 'done', boxes: kept};
    };
    window.asked = (act) => requests('POST', '/plus/boxes').map((one) => one[3]).filter((body) => body.do === act);
    window.pictures = [];
    forgeAssistant.store().picture = (url) => { pictures.push(url); return Promise.resolve(picture + '#' + url); };
    // The editor in the full view while it is open, else the one in the reply.
    window.fullRoot = () => { const host = document.querySelector('.mc-sheet-boxes-host'); return host ? host.shadowRoot : null; };
    window.bx = (selector) => (fullRoot() ? fullRoot().querySelector(selector) : $('.bx ' + selector));
    window.bxs = (selector) => Array.from(fullRoot() ? fullRoot().querySelectorAll(selector) : $$('.bx ' + selector));
    window.where = (selector) => { const r = bx(selector).getBoundingClientRect();
        return {x: r.x, y: r.y, width: r.width, height: r.height}; };
    window.chosen = () => bxs('.bx-box.on').map((node) => node.getAttribute('data-id'));
    window.tool = (label) => bxs('.bx-tool').find((node) => node.textContent === label
        || node.getAttribute('aria-label') === label);
    window.row = (name) => bxs('.bx-row').find((node) => node.querySelector('.bx-row-name').textContent === name);
    window.act = (label) => (fullRoot() ? Array.from(document.querySelectorAll('.mc-sheet-foot button')) : bxs('.bx-act'))
        .find((node) => node.textContent === label);
    window.state = () => (fullRoot() ? document.querySelector('.mc-sheet-foot .bx-state') : bx('.bx-state')).textContent;
}"""


def picture_url() -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1200, 800), (24, 27, 38))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 560, 1200, 800), fill=(38, 42, 56))
    draw.rounded_rectangle((540, 480, 1140, 700), 60, fill=(168, 38, 38))
    draw.rounded_rectangle((150, 270, 450, 750), 70, fill=(42, 96, 66))
    draw.ellipse((245, 170, 355, 280), fill=(222, 184, 160))
    draw.rectangle((740, 55, 940, 105), fill=(255, 110, 190))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode("ascii")


def messages(boxes=BOXES, text="Here are the 4 boxes @image.7 was made from.", ids=()):
    return [{"index": 0, "role": "user", "text": "@bbox @image.7", "boxes": copy.deepcopy(boxes)},
            {"index": 1, "role": "assistant", "text": text, "plus_jobs": list(ids)}]


def opened(browser, width=900, height=1000, css=DARK, **context):
    page = browser.new_page(viewport={"width": width, "height": height}, **context)
    page.route("http://plus.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    page.goto("http://plus.test/")
    page.add_style_tag(content=(ROOT / "style.css").read_text(encoding="utf-8"))
    page.add_style_tag(content=css)
    for script in [JS / "forge_assistant_compare.js", JS / "forge_assistant_boxes.js"] + SCRIPTS:
        page.add_script_tag(content=script.read_text(encoding="utf-8"))
    page.add_script_tag(content=FAKES)
    page.evaluate(SERVE, [OFFERED, BOXES, picture_url()])
    page.evaluate("openPlus()")
    page.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", messages())
    settle(page, 250)
    page.evaluate("bx('.bx-frame').scrollIntoView({block: 'center'})")
    settle(page, 60)
    return page


@pytest.fixture()
def room(browser):
    page = opened(browser)
    yield page
    page.close()


def redraw(page, **changes):
    boxes = dict(page.evaluate("window.shown"), **changes)
    page.evaluate("(shown) => { window.shown = shown; }", boxes)
    page.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", messages(boxes))
    settle(page, 80)


def spot(page, x, y):
    """A place on the picture, 0 to 1000 each way, on the screen."""
    at = page.evaluate("where('.bx-frame')")
    return at["x"] + at["width"] * x / 1000, at["y"] + at["height"] * y / 1000


def drag(page, start, end, steps=6):
    page.mouse.move(*spot(page, *start))
    page.mouse.down()
    page.mouse.move(*spot(page, *end), steps=steps)
    page.mouse.up()
    settle(page, 30)


def tap(page, x, y, *modifiers):
    for key in modifiers:
        page.keyboard.down(key)
    page.mouse.click(*spot(page, x, y))
    for key in modifiers:
        page.keyboard.up(key)
    settle(page, 30)


def press(page, script, wait=60):
    page.evaluate(script + ".click()")
    settle(page, wait)


def sent(page, act="apply"):
    """Every box as the press sends it, by its id."""
    press(page, "act('%s')" % {"apply": "Apply", "run": "Apply & generate"}[act], 100)
    return {item["id"]: item for item in page.evaluate("(act) => asked(act).pop().edit.items", act)}


def near(box, wanted, by=4):
    return all(abs(one - other) <= by for one, other in zip(box, wanted))


class TestTheEditorInTheReply:
    def test_every_box_lies_over_the_picture_a_person_and_their_parts_in_one_colour(self, room):
        found = room.evaluate("""() => ({
            boxes: bxs('.bx-box').map((node) => node.getAttribute('data-id')),
            colours: bxs('.bx-box').map((node) => node.style.getPropertyValue('--c')),
            tags: bxs('.bx-tag').map((node) => node.textContent), ratio: where('.bx-frame').width / where('.bx-frame').height,
            car: where('.bx-box[data-id="b3"]'), frame: where('.bx-frame'), image: bx('.bx-image').src.split('#')[1],
            about: bx('.bx-head').textContent})""")
        assert found["boxes"] == ["b1", "b2", "b3", "b4"]
        assert found["colours"][0] == found["colours"][1] and len(set(found["colours"])) == 3
        assert found["tags"] == ["Woman", "Head", "Red saloon car", "\u201cOPEN\u201d"]
        assert abs(found["ratio"] - 1.5) < 0.01 and found["image"] == "/pictures/one"
        car, frame = found["car"], found["frame"]
        assert abs((car["x"] - frame["x"]) / frame["width"] - 0.45) < 0.005
        assert abs(car["height"] / frame["height"] - 0.4) < 0.005
        assert "@krea.photo" in found["about"] and "Krea 2" in found["about"]

    def test_a_drag_moves_a_box_by_what_it_was_dragged_and_no_further_than_the_edge(self, room):
        drag(room, (700, 700), (600, 750))
        assert room.evaluate("chosen()") == ["b3"]
        drag(room, (600, 750), (999, 750))
        items = sent(room)
        assert near(items["b3"]["box"], [500, 550, 1000, 950])
        assert items["b4"]["box"] == [600, 50, 800, 150]

    def test_a_person_moves_with_their_parts_until_ungrouped(self, room):
        drag(room, (250, 800), (350, 780))
        assert room.evaluate("chosen()") == ["b1", "b2"]
        press(room, "tool('Ungroup')")
        tap(room, 990, 20)
        drag(room, (350, 270), (350, 370))
        items = sent(room)
        assert near(items["b1"]["box"], [200, 180, 500, 930])
        assert near(items["b2"]["box"], [300, 290, 400, 410])
        assert [items[name]["group"] for name in ("b1", "b2")] == ["", ""]

    def test_pressed_again_a_group_gives_the_box_under_the_press_alone(self, room):
        tap(room, 250, 270)
        assert room.evaluate("chosen()") == ["b1", "b2"]
        tap(room, 250, 270)
        assert room.evaluate("chosen()") == ["b2"]
        tap(room, 250, 270)
        assert room.evaluate("chosen()") == ["b1"]
        tap(room, 990, 990)
        assert room.evaluate("chosen()") == []

    def test_a_corner_sizes_it_and_the_other_corner_stays(self, room):
        tap(room, 700, 700)
        drag(room, (950, 900), (850, 800))
        assert near(sent(room)["b3"]["box"], [450, 500, 850, 800])

    def test_a_group_grows_as_one(self, room):
        tap(room, 250, 800)
        drag(room, (400, 950), (250, 575))
        items = sent(room)
        assert near(items["b1"]["box"], [100, 200, 250, 575])
        assert near(items["b2"]["box"], [150, 205, 200, 265])

    def test_a_side_pulled_past_the_other_keeps_a_box(self, room):
        tap(room, 700, 700)
        drag(room, (950, 700), (100, 700))
        box = sent(room)["b3"]["box"]
        assert box[0] == 450 and 8 <= box[2] - box[0] <= 16

    def test_a_locked_box_stays_and_lets_a_press_through(self, room):
        press(room, "row('Head').querySelector('.bx-row-lock')")
        drag(room, (250, 270), (300, 270))
        items = sent(room)
        assert near(items["b1"]["box"], [150, 200, 450, 950])
        assert items["b2"]["box"] == [200, 210, 300, 330] and items["b2"]["locked"] is True

    def test_several_are_chosen_and_grouped_and_then_move_together(self, room):
        tap(room, 700, 700)
        tap(room, 700, 100, "Shift")
        assert room.evaluate("chosen()") == ["b3", "b4"]
        press(room, "tool('Group')")
        drag(room, (700, 700), (680, 720))
        items = sent(room)
        assert items["b3"]["group"] == items["b4"]["group"] != ""
        assert near(items["b4"]["box"], [580, 70, 780, 170])

    def test_choose_several_adds_a_box_a_press_for_a_finger(self, room):
        press(room, "tool('Choose several: each press adds a box')")
        tap(room, 700, 700)
        tap(room, 700, 100)
        assert room.evaluate("chosen()") == ["b3", "b4"]
        tap(room, 700, 100)
        assert room.evaluate("chosen()") == ["b3"]

    def test_the_keys_move_it_remove_it_and_undo(self, room):
        tap(room, 700, 700)
        room.keyboard.press("ArrowLeft")
        room.keyboard.press("Shift+ArrowDown")
        assert room.evaluate("bx('.bx-box[data-id=\"b3\"]').style.left") == "44.5%"
        room.keyboard.press("Delete")
        assert room.evaluate("bxs('.bx-box').length") == 3
        room.keyboard.press("Control+z")
        assert sent(room)["b3"]["box"] == [445, 525, 945, 925]
        room.keyboard.press("Control+z")

    def test_removing_a_person_takes_their_parts_and_undo_and_redo_walk_it(self, room):
        press(room, "row('Woman').querySelector('.bx-row-name')")
        assert room.evaluate("chosen()") == ["b1"]
        press(room, "tool('Remove what is chosen')")
        assert room.evaluate("bxs('.bx-box').map((node) => node.dataset.id)") == ["b3", "b4"]
        press(room, "tool('Undo')")
        assert room.evaluate("bxs('.bx-row').length") == 4
        press(room, "tool('Redo')")
        assert room.evaluate("bxs('.bx-row').length") == 2
        assert room.evaluate("tool('Redo').disabled") is True

    def test_its_words_can_be_changed_and_the_whole_pictures(self, room):
        tap(room, 700, 700)
        room.locator(".bx-detail textarea").fill("a blue van")
        press(room, "bx('.bx-whole summary')")
        room.locator(".bx-whole textarea").first.fill("mine")
        press(room, "act('Apply')")
        edit = room.evaluate("asked('apply')[0].edit")
        assert edit["items"][2]["caption"] == "a blue van" and edit["caption"] == "mine"

    def test_the_boxes_hide_to_show_the_picture(self, room):
        press(room, "tool('Hide the boxes, to see the picture')")
        assert room.evaluate("getComputedStyle(bx('.bx-layer')).display") == "none"
        drag(room, (700, 700), (500, 700))
        press(room, "tool('Show the boxes')")
        assert room.evaluate("bx('.bx-box[data-id=\"b3\"]').style.left") == "45%"


class TestANewBox:
    def drawn(self, page, start=(20, 600), end=(90, 800)):
        press(page, "tool('New box')")
        drag(page, start, end)

    def test_it_asks_for_a_prompt_at_once_and_nothing_goes_without_one(self, room):
        self.drawn(room)
        found = room.evaluate("""() => ({typing: document.activeElement.shadowRoot
            ? document.activeElement.shadowRoot.activeElement.className : document.activeElement.className,
            apply: act('Apply').disabled, run: act('Apply & generate').disabled, state: state(),
            write: act('Write it').disabled, wants: bx('.bx-box.wants').dataset.id})""")
        assert "bx-prompt" in found["typing"]
        assert found["apply"] and found["run"] and found["write"] and found["wants"] == "n1"
        assert found["state"] == "The new box needs a prompt."
        room.keyboard.type("a black cat")
        assert room.evaluate("[act('Apply').disabled, act('Apply & generate').disabled]") == [False, False]

    def test_the_models_description_takes_the_place_of_your_words(self, room):
        room.evaluate("""() => { let polls = 0; window.answers.written = () => (polls += 1) < 2
            ? {ok: true, state: 'writing', items: null, said: ''}
            : {ok: true, state: 'done', said: '', items: asked('write')[0].edit.items.map((one) => (one.new
                ? Object.assign({}, one, {caption: 'a sleek black cat, rain on its fur'}) : one))}; }""")
        self.drawn(room)
        room.keyboard.type("a black cat")
        room.keyboard.press("Enter")
        settle(room, 60)
        assert "Writing its description" in room.evaluate("bx('.bx-detail').textContent")
        settle(room, 2300)
        found = room.evaluate("({words: bx('.bx-detail textarea').value, said: bx('.bx-detail').textContent})")
        assert found["words"] == "a sleek black cat, rain on its fur"
        assert "From your words: a black cat" in found["said"]
        asked = room.evaluate("asked('write')[0]")
        assert asked["id"] == BOXES["id"] and near(asked["edit"]["items"][-1]["box"], [20, 600, 90, 800])
        assert asked["edit"]["items"][-1]["words"] == "a black cat"

    def test_a_person_moved_while_they_are_written_keeps_their_parts_inside_them(self, room):
        room.evaluate("""() => { window.answers.written = () => ({ok: true, state: 'done', said: '',
            items: asked('write')[0].edit.items.map((one) => (one.new ? Object.assign({}, one, {caption: 'a tall man',
                person: 2, group: 'gn1'}) : one)).concat([{id: 'n1p1', label: 'character', caption: 'grey beard',
                text: '', person: 2, part: 'head', box: [0, 0, 100, 100], locked: false, group: 'gn1', new: false,
                words: ''}])}); }""")
        self.drawn(room, (0, 0), (100, 200))
        press(room, "bxs('.bx-kinds .bx-pill').find((one) => one.textContent === 'Person')")
        room.locator(".bx-prompt").fill("a man")
        press(room, "act('Write it')")
        drag(room, (50, 150), (450, 250))
        settle(room, 1300)
        items = sent(room)
        assert near(items["n1"]["box"], [400, 100, 500, 300])
        assert near(items["n1p1"]["box"], [400, 100, 500, 200])
        assert items["n1p1"]["group"] == items["n1"]["group"] != ""

    def test_a_description_that_fails_is_said_and_your_words_stay(self, room):
        room.evaluate("""() => { window.answers.written = {ok: true, state: 'failed', items: null,
            said: 'The model could not write it: no model.'}; }""")
        self.drawn(room)
        room.keyboard.type("a black cat")
        room.keyboard.press("Enter")
        settle(room, 1300)
        assert room.evaluate("bx('.bx-prompt').value") == "a black cat"
        assert room.evaluate("$('.status .line').textContent") == "The model could not write it: no model."

    def test_apply_has_it_described_first_and_generate_leaves_that_to_the_run(self, room):
        self.drawn(room)
        room.keyboard.type("a black cat")
        press(room, "act('Apply')", 1200)
        assert room.evaluate("[asked('write').length, asked('apply').length]") == [1, 0]
        room.evaluate("""() => { window.answers.written = () => ({ok: true, state: 'done', said: '',
            items: asked('write')[0].edit.items.map((one) => (one.new ? Object.assign({}, one, {caption: 'a cat'}) : one))}); }""")
        settle(room, 1300)
        assert room.evaluate("asked('apply')[0].edit.items.pop().caption") == "a cat"

    def test_generate_sends_your_words_and_stops_a_description_under_way(self, room):
        self.drawn(room)
        room.keyboard.type("a black cat")
        room.keyboard.press("Enter")
        settle(room, 60)
        press(room, "act('Apply & generate')")
        last = room.evaluate("asked('run')[0].edit.items.pop()")
        assert (last["words"], last["caption"], last["new"]) == ("a black cat", "", True)
        assert room.evaluate("asked('stop').length") == 1

    def test_words_in_the_picture_need_both(self, room):
        self.drawn(room)
        press(room, "bxs('.bx-kinds .bx-pill').find((one) => one.textContent === 'Text')")
        room.locator(".bx-prompt").fill("pink neon")
        assert room.evaluate("state()") == "A text box needs its words."
        room.locator(".bx-line").fill("CAFE")
        press(room, "act('Apply & generate')")
        last = room.evaluate("asked('run')[0].edit.items.pop()")
        assert (last["label"], last["text"], last["words"]) == ("text", "CAFE", "pink neon")

    def test_a_tap_puts_one_there_and_no_more_than_a_picture_takes(self, room):
        press(room, "tool('New box')")
        tap(room, 20, 980)
        assert room.evaluate("where('.bx-box[data-id=\"n1\"]').width / where('.bx-frame').width") > 0.2
        redraw(room, most=5)
        assert room.evaluate("tool('New box').disabled") is True


class TestKeptAndRun:
    def test_what_is_being_changed_outlives_a_redraw_and_what_was_kept_is_shown(self, room):
        tap(room, 700, 700)
        room.keyboard.press("ArrowLeft")
        redraw(room)
        assert room.evaluate("bx('.bx-box[data-id=\"b3\"]').style.left") == "44.5%"
        assert room.evaluate("state()") == "Changed, not applied yet."
        press(room, "act('Apply')", 100)
        assert room.evaluate("state()") == "Applied: your next message works from these."
        assert room.evaluate("act('Apply').disabled") is True

    def test_what_a_run_wrote_goes_into_the_boxes_as_they_are_now(self, room):
        TestANewBox().drawn(room)
        room.keyboard.type("a black cat")
        press(room, "act('Apply & generate')", 100)
        drag(room, (700, 700), (650, 700))
        edit = room.evaluate("window.shown.edit")
        edit["items"][-1]["caption"] = "a sleek black cat"
        edit["caption"] = "with a cat"
        redraw(room, edit=edit, rev=room.evaluate("window.shown.rev") + 1)
        items = sent(room)
        assert items["n1"]["caption"] == "a sleek black cat" and near(items["b3"]["box"], [400, 500, 900, 900])
        assert room.evaluate("asked('apply')[0].edit.caption") == "with a cat"

    def test_put_them_back_and_undo_that(self, room):
        tap(room, 700, 700)
        room.keyboard.press("ArrowLeft")
        press(room, "act('Put them back')", 100)
        assert room.evaluate("bx('.bx-box[data-id=\"b3\"]').style.left") == "45%"
        press(room, "tool('Undo')")
        assert room.evaluate("bx('.bx-box[data-id=\"b3\"]').style.left") == "44.5%"

    def test_the_newest_picture_is_under_the_boxes_and_the_original_a_press_away(self, room):
        assert room.evaluate("bx('.bx-which').hidden") is True
        redraw(room, pictures=[{"name": "@image.7", "url": "/pictures/one"}, {"name": "Newest", "url": "/pictures/two"}])
        assert room.evaluate("bx('.bx-image').src.split('#')[1]") == "/pictures/two"
        press(room, "bxs('.bx-which .bx-pill')[0]")
        assert room.evaluate("bx('.bx-image').src.split('#')[1]") == "/pictures/one"

    def test_a_refusal_is_said_and_nothing_is_lost(self, room):
        room.evaluate("window.answers.apply = new Error('That macro is gone.')")
        tap(room, 700, 700)
        room.keyboard.press("ArrowLeft")
        press(room, "act('Apply')", 100)
        assert room.evaluate("$('.status .line').textContent") == "That macro is gone."
        assert room.evaluate("state()") == "Changed, not applied yet."

    def test_with_its_macro_gone_nothing_can_be_run(self, room):
        redraw(room, macro="")
        assert room.evaluate("[act('Apply').disabled, act('Apply & generate').disabled]") == [True, True]


class TestTheFullView:
    def test_it_opens_on_the_pop_over_with_what_the_reply_shows_and_leaves_its_changes_there(self, room):
        tap(room, 700, 700)
        room.keyboard.press("ArrowLeft")
        press(room, "tool('Full view')", 120)
        found = room.evaluate("""() => { const sheet = document.querySelector('.mc-sheet-boxes').getBoundingClientRect();
            const frame = where('.bx-frame'); return {title: document.querySelector('.mc-sheet-title').textContent,
                left: bx('.bx-box[data-id="b3"]').style.left, chosen: chosen(), wide: sheet.width / innerWidth,
                fits: frame.y >= sheet.y && frame.y + frame.height <= sheet.bottom,
                ratio: frame.width / frame.height}; }""")
        assert found["title"] == "Boxes of @image.7" and found["left"] == "44.5%" and found["chosen"] == ["b3"]
        assert found["wide"] > 0.85 and found["fits"] and abs(found["ratio"] - 1.5) < 0.02
        drag(room, (700, 700), (650, 700))
        press(room, "document.querySelector('.mc-sheet-close')")
        assert room.evaluate("fullRoot()") is None
        assert abs(float(room.evaluate("bx('.bx-box[data-id=\"b3\"]').style.left")[:-1]) - 39.5) < 0.5

    def test_escape_lets_go_of_a_box_first_and_ctrl_enter_generates_and_closes(self, room):
        press(room, "tool('Full view')", 120)
        tap(room, 700, 700)
        room.keyboard.press("Escape")
        assert room.evaluate("[chosen().length, !!fullRoot()]") == [0, True]
        room.keyboard.press("Control+Enter")
        settle(room, 120)
        assert room.evaluate("[asked('run').length, fullRoot()]") == [1, None]
        press(room, "tool('Full view')", 120)
        room.keyboard.press("Escape")
        assert room.evaluate("fullRoot()") is None

    @pytest.mark.parametrize("width", [320, 390])
    def test_on_a_phone_nothing_runs_past_an_edge(self, browser, width):
        page = opened(browser, width=width, height=780)
        over = """() => bxs('button, .bx-frame, textarea').filter((node) => node.offsetParent).filter((node) => {
            const found = node.getBoundingClientRect(); const box = %s.getBoundingClientRect();
            return found.width && (found.left < box.left - 1 || found.right > box.right + 1); }).length"""
        assert page.evaluate(over % "bx('.bx-in')") == 0
        press(page, "tool('Full view')", 120)
        assert page.evaluate(over % "document.querySelector('.mc-sheet-boxes')") == 0
        page.close()


def touch(session, kind, page, x=0, y=0):
    points = [] if kind == "touchEnd" else [dict(zip("xy", spot(page, x, y)))]
    session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})
    settle(page, 20)


def test_a_finger_scrolls_the_reply_until_a_box_is_chosen_and_then_moves_it(browser):
    page = opened(browser, width=390, height=780, has_touch=True)
    session = page.context.new_cdp_session(page)
    touches = """() => ({on: getComputedStyle(bx('.bx-frame')).touchAction,
        held: getComputedStyle(bx('.bx-held'), '::before').touchAction, shown: !bx('.bx-held').hidden})"""
    assert page.evaluate(touches)["on"] == "pan-y pinch-zoom" and page.evaluate(touches)["shown"] is False
    touch(session, "touchStart", page, 700, 700)
    touch(session, "touchEnd", page)
    assert page.evaluate("chosen()") == ["b3"] and page.evaluate(touches)["held"] == "none"
    touch(session, "touchStart", page, 700, 700)
    for x in (680, 640, 600):
        touch(session, "touchMove", page, x, 700)
    touch(session, "touchEnd", page)
    assert near(sent(page)["b3"]["box"], [350, 500, 850, 900], by=8)
    page.close()


def test_the_list_offers_the_word_and_then_the_pictures_that_have_boxes(room):
    def typed(text):
        room.evaluate("""(text) => { const input = $('.input'); input.focus(); input.value = text;
            input.setSelectionRange(text.length, text.length); input.dispatchEvent(new Event('input', {bubbles: true})); }""",
                      text)
        settle(room, 200)
        return room.evaluate("$$('.at-row .at-name').map((node) => node.textContent)")

    assert "@bbox" in typed("@bb")
    assert set(typed("@bbox @")) == {"@image.7", "@krea.photo"}
    assert room.evaluate("asked('list').length") >= 1


def test_a_press_in_it_is_no_tap_on_the_message_and_its_bubble_is_wide(room):
    before = room.evaluate("$$('.actions:not([hidden]), .row-actions:not([hidden])').length")
    tap(room, 700, 700)
    tap(room, 990, 20)
    found = room.evaluate("""() => ({shown: $$('.actions:not([hidden]), .row-actions:not([hidden])').length,
        open: $$('.bubble.open, .bubble.tapped, .bubble[data-open]').length, wide: !!$('.bubble[data-compare]')})""")
    assert found["shown"] == before and found["open"] == 0 and found["wide"] is True


def test_a_box_never_loses_its_area_however_small_what_holds_it_becomes(room):
    found = room.evaluate("""() => [[[500, 500, 501, 501], [0, 0, 1000, 1000], [100, 100, 110, 110]],
        [[0, 0, 1, 1], [0, 0, 1000, 1000], [0, 0, 9, 9]], [[100, 100, 300, 300], [100, 100, 500, 500], [0, 0, 200, 200]]]
        .map((one) => forgeAssistant.boxEditor.mapped(...one))""")
    assert found[2] == [0, 0, 100, 100]
    assert all(box[2] > box[0] >= 0 and box[3] > box[1] >= 0 for box in found)


def test_a_name_stands_over_its_box_and_inside_it_only_at_the_top_edge(room):
    placed = """() => bxs('.bx-box').map((node) => node.classList.contains('inside'))"""
    assert room.evaluate(placed) == [False] * 4
    drag(room, (700, 700), (700, 100))
    assert room.evaluate(placed) == [False, False, True, False]
