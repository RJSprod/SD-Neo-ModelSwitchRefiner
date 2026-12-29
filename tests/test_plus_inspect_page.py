"""The notes ``@inspect`` shows, drawn in the reply, in Chromium (docs/28 §126).

2026-12-29: "I would like to see things like the actual depth map and the actual pose frames
and the actual B boxes, not just code ... So that can all go within the reply that I'm asking
for".

The room is ``tests/test_plus_page.py``'s, with the Picture notes' own drawing
(``javascript/mc_media.js``) beside it; the server's answer is of
``mc_plus_inspect.detail``'s shape (``tests/test_plus_inspect.py`` holds that).
"""

from __future__ import annotations

import pytest

from test_plus_boxes_page import LAYOUT, picture_url
from test_plus_compare_page import DARK, JS, ROOT
from test_plus_page import FAKES, PAGE, SCRIPTS, browser, settle  # noqa: F401

import mc_plus_inspect

POINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
          "l_hip", "r_hip", "l_kne", "r_kne", "l_ank", "r_ank"]
BONES = [["l_sho", "r_sho"], ["l_sho", "l_elb"], ["l_elb", "l_wri"], ["r_sho", "r_elb"], ["r_elb", "r_wri"],
         ["l_hip", "r_hip"], ["l_sho", "l_hip"], ["r_sho", "r_hip"], ["l_hip", "l_kne"], ["l_kne", "l_ank"],
         ["r_hip", "r_kne"], ["r_kne", "r_ank"]]
AT = {"nose": (250, 280), "l_eye": (260, 265), "r_eye": (240, 265), "l_ear": (275, 270), "r_ear": (225, 270),
      "l_sho": (320, 380), "r_sho": (180, 380), "l_elb": (380, 500), "r_elb": (130, 500), "l_wri": (420, 420),
      "r_wri": (110, 620), "l_hip": (290, 620), "r_hip": (210, 620), "l_kne": (300, 780), "r_kne": (200, 780),
      "l_ank": (305, 930), "r_ank": (195, 930)}
SPATIAL = {"bones": BONES, "points": POINTS, "no_person": False,
           "pose": {"id": "p1", "words": ["x"], "people": [
               {"box": [100, 200, 450, 950], "points": [[*AT[name], 0.9] for name in POINTS]}]},
           "depth": {"id": "d1", "url": "/notes/depth/d1"},
           "map": {"id": "m1", "regions": 12, "url": "/notes/svg/m1"},
           "skeleton": {"id": "s1", "inferred": [], "words": "", "camera": "",
                        "joints": {name: [(AT[name][0] - 250) / 300, (620 - AT[name][1]) / 300, 0.0]
                                   for name in POINTS}}}
NOTE = "A woman in a long green coat beside a red car.\nHer hair is wet. " + "It is raining. " * 40 + "The end."
ITEM = {"word": "@image.7", "kind": "image", "number": 7, "url": "/pictures/seven",
        "made": {"macro": "krea.photo", "prompt": '{"caption": "x"}', "layout": mc_plus_inspect._layout_view(LAYOUT)},
        "notes": [{"id": "n1", "text": NOTE, "edited": False, "updated": 1798500000, "spatial": SPATIAL,
                   "findings": [
                       {"at": 1798500100, "tool": "zoom", "text": "Her left hand is raised."},
                       {"at": 1798500200, "tool": "pose", "text": "Person 1: nose 250,280"},
                       {"at": 1798500300, "tool": "layout", "text": "Layout: {...}",
                        "layout": mc_plus_inspect._layout_view(dict(LAYOUT, items=LAYOUT["items"][:2]))}]}]}

SERVE = """([item, picture]) => {
    const serve = window.serve;
    window.shown = [item];
    window.serve = (method, path, body) => (path === '/plus/inspect' ? window.answers.inspect
        ? window.answers.inspect(body) : {ok: true, items: window.shown} : serve(method, path, body));
    window.pictures = [];
    forgeAssistant.store().picture = (url) => { pictures.push(url); return Promise.resolve(picture); };
    window.inspects = () => requests('POST', '/plus/inspect').map((one) => one[3]);
}"""


def rows(of=(("image", 7),), identity="1-aa"):
    return [{"index": 0, "role": "user", "text": "@inspect.image.7",
             "inspect": {"id": identity, "of": [list(one) for one in of]}},
            {"index": 1, "role": "assistant", "text": "Here is everything I noted of @image.7."}]


@pytest.fixture()
def room(browser):
    page = browser.new_page(viewport={"width": 1000, "height": 1400})
    page.route("http://plus.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    page.goto("http://plus.test/")
    page.add_style_tag(content=(ROOT / "style.css").read_text(encoding="utf-8"))
    page.add_style_tag(content=DARK + "#mc-plus-room { height: 1380px; width: 960px; }")
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    for script in [JS / "mc_media.js", JS / "forge_assistant_inspect.js"] + SCRIPTS:
        page.add_script_tag(content=script.read_text(encoding="utf-8"))
    page.add_script_tag(content=FAKES)
    page.evaluate(SERVE, [ITEM, picture_url()])
    page.evaluate("openPlus()")
    yield page
    assert page.problems == []
    page.close()


def draw(page, messages=None):
    page.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", messages or rows())
    settle(page, 300)


def captions(page):
    return page.evaluate("$$('.in-caption').map((node) => node.textContent)")


def test_the_pose_the_boxes_and_the_depth_are_pictures(room):
    draw(room)
    names = captions(room)
    assert [name.split(" · ")[0].split(" noted")[0] for name in names] == [
        "Pose", "Depth", "Depth map", "Made from", "Boxes", "In 3D"]
    assert names[0].endswith("1 person") and names[3].endswith("4 boxes") and names[2].endswith("12 regions")
    # The pose is drawn: its lines are on the canvas over the picture.
    painted = room.evaluate("""() => { const canvas = $('.in-over');
        const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
        let count = 0; for (let i = 3; i < data.length; i += 4) if (data[i]) count += 1; return count; }""")
    assert painted > 1000
    turned = room.evaluate("""() => { const canvas = $('.in-turn canvas');
        const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
        let count = 0; for (let i = 3; i < data.length; i += 4) if (data[i]) count += 1; return count; }""")
    assert turned > 300
    assert "/notes/depth/d1" in room.evaluate("pictures") and "/notes/svg/m1" in room.evaluate("pictures")


def test_a_box_lies_where_the_layout_says(room):
    draw(room)
    found = room.evaluate("""() => { const frame = $('.in-box').parentNode.getBoundingClientRect();
        return Array.from($('.in-box').parentNode.querySelectorAll('.in-box')).map((node) => {
            const r = node.getBoundingClientRect();
            return [r.left - frame.left, r.top - frame.top, r.right - frame.left, r.bottom - frame.top]
                .map((value, at) => Math.round(1000 * value / (at % 2 ? frame.height : frame.width))); }); }""")
    wanted = [item["box"] for item in LAYOUT["items"]]
    assert all(abs(one - other) <= 3 for box, want in zip(found, wanted) for one, other in zip(box, want))
    # Pressed in the list, one box alone stays lit.
    room.evaluate("$('.in-fold').open = true")
    room.evaluate("$('.in-box-row').click()")
    assert room.evaluate("""Array.from($('.in-box').parentNode.querySelectorAll('.in-box'))
        .map((node) => node.classList.contains('dim'))""") == [False, True, True, True]


def test_the_note_is_whole_and_what_is_drawn_is_folded_as_text(room):
    draw(room)
    text = room.evaluate("$$('.in-text > .in-words').map((node) => node.textContent)")
    assert NOTE in text and "Her left hand is raised." in text
    folds = room.evaluate("""$$('.in-fold').map((node) => [node.querySelector('summary').textContent, node.open])""")
    assert all(is_open is False for _name, is_open in folds)
    assert any(name.startswith("Pose") and name.endswith("as text") for name, _open in folds)
    assert not any("nose 250" in one or "Layout: {" in one for one in text)


def test_a_drawing_pressed_is_as_wide_as_the_reply_and_back(room):
    draw(room)
    width = "$('.in-figure').getBoundingClientRect().width"
    narrow = room.evaluate(width)
    room.evaluate("$('.in-wide').click()")
    assert room.evaluate(width) > narrow * 1.8
    room.evaluate("$('.in-wide').click()")
    assert room.evaluate(width) == narrow


def test_it_is_asked_for_once_and_kept_as_the_reply_is_drawn_again(room):
    draw(room)
    room.evaluate("$('.in').mark = 'same'")
    again = rows()
    again[1]["text"] += " And more."
    draw(room, again)
    assert room.evaluate("$('.in').mark") == "same" and len(room.evaluate("inspects()")) == 1
    assert room.evaluate("inspects()[0].of") == [["image", 7]]
    room.evaluate("$$('.in-act')[0].click()")
    settle(room, 150)
    assert len(room.evaluate("inspects()")) == 2


def test_a_picture_with_no_notes_shows_itself_and_says_so(room):
    room.evaluate("shown = [Object.assign({}, shown[0], {notes: [], made: null})]")
    draw(room)
    assert captions(room) == ["@image.7"]
    assert "No notes are kept of it yet" in room.evaluate("$('.in').textContent")


def test_one_that_could_not_be_read_can_be_asked_again(room):
    room.evaluate("() => { answers.inspect = () => ({ok: false, error: {code: 'x', message: 'The notes could not be read.'}}); }")
    draw(room)
    assert room.evaluate("$('.in .in-act').textContent") == "Try again"
    room.evaluate("() => { answers.inspect = null; $('.in .in-act').click(); }")
    settle(room, 200)
    assert len(captions(room)) == 6


def test_the_list_offers_it_and_then_the_pictures(room):
    names = """(query) => forgeAssistant.inspector.rows(query, [{name: 'image.12', detail: 'Your picture'},
        {name: 'video.1', detail: 'Your video'}, {name: 'image.2', detail: 'Made by @krea.cat'}])
        .map((row) => row.name)"""
    assert room.evaluate(names, "ins") == ["inspect"]
    assert room.evaluate(names, "inspect.") == ["inspect.image.12", "inspect.video.1", "inspect.image.2"]
    assert room.evaluate(names, "inspect.2") == ["inspect.image.2"]
    assert room.evaluate(names, "inspect.image1") == ["inspect.image.12"]
    assert room.evaluate(names, "image") == []


@pytest.mark.parametrize("width", [360, 960])
def test_it_never_makes_the_conversation_wider(room, width):
    room.add_style_tag(content=f"#mc-plus-room {{ width: {width}px !important; }}")
    draw(room)
    assert room.evaluate("$('.transcript').scrollWidth <= $('.transcript').clientWidth")
