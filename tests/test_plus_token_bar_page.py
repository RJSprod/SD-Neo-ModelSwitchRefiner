"""The token bar in Conversation+'s ⚙ Settings, on the page.

2026-12-18: "a token visualizer that i can access in conversation+ settings. I just want a
bar that shows how much of the conversation is taken up in text, or media ... Each media
should be represented uniquely on the bar." The section heads Settings while a thread is
open: a line saying how many tokens the prompt the next message is added to holds, the
bar -- a segment a kind, in one order, each picture or video a piece of its kind's -- a
line that says what is pointed at, the legend with each kind's tokens and share, and the
list of every picture and video, largest first.

The room is drawn as ``test_plus_page`` draws it; ``/plus/tokens`` is answered as
``mc_plus_api.tokens`` answers it (``tests/test_plus_token_bar.py`` holds that).
"""

from __future__ import annotations

from test_plus_learn_page import STYLE
from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_settings_page import LAYER, opened, serve_settings, settings

FOUND = {
    "ok": True, "used": 20000, "limit": 131072, "exact": True, "sent": 40, "messages": 40,
    "pictures": "message", "total": 20000, "media": 6000,
    "kinds": [
        {"kind": "instructions", "label": "Instructions", "tokens": 4000, "share": 0.2},
        {"kind": "text", "label": "Messages", "tokens": 10000, "share": 0.5},
        {"kind": "picture", "label": "Pictures it sees", "tokens": 1000, "share": 0.05},
        {"kind": "note", "label": "Picture notes", "tokens": 3000, "share": 0.15},
        {"kind": "finding", "label": "Deep vision findings", "tokens": 1500, "share": 0.075},
        {"kind": "video", "label": "Videos", "tokens": 500, "share": 0.025},
    ],
    "items": [
        {"word": "@image.1", "at": 2, "tokens": 1200, "by_kind": {"note": 1200}},
        {"word": "@image.2", "at": 6, "tokens": 2300, "by_kind": {"note": 800, "finding": 1500}},
        {"word": "@image.3", "at": 9, "tokens": 2000, "by_kind": {"picture": 1000, "note": 1000}},
        {"word": "@video.1", "at": 12, "tokens": 500, "by_kind": {"video": 500}},
    ],
}

PART = LAYER + " .mc-plus-tokens"


def serve_tokens(page, found=FOUND, refuse=""):
    page.evaluate("""([found, refuse]) => {
        const serve = window.serve;
        window.serve = (m, p, b) => {
            if (p.indexOf("/plus/tokens") !== 0) return serve(m, p, b);
            return refuse ? new Error(refuse) : JSON.parse(JSON.stringify(found));
        };
    }""", [found, refuse])


def open_settings(page, found=FOUND, refuse="", style=True):
    if style:
        page.add_style_tag(content=STYLE)
    opened(page)
    serve_settings(page)
    serve_tokens(page, found, refuse)
    settings(page)
    page.wait_for_selector(PART)
    settle(page, 150)


DRAWN = """() => {
    const part = document.querySelector('%s');
    const text = (selector) => (part.querySelector(selector) || {}).textContent || '';
    return {
        head: text('.mc-plus-settings-head'),
        lead: text('.mc-plus-tokens-lead'),
        bar: !part.querySelector('.mc-plus-tokens-bar').hidden,
        label: part.querySelector('.mc-plus-tokens-bar').getAttribute('aria-label'),
        kinds: [...part.querySelectorAll('.mc-plus-tokens-kind')].map((kind) =>
            [kind.getAttribute('data-kind'), kind.style.flexGrow,
             [...kind.querySelectorAll('.mc-plus-tokens-piece')].map((piece) =>
                 [piece.getAttribute('data-word') || '', piece.style.flexGrow,
                  piece.classList.contains('shade')])]),
        legend: [...part.querySelectorAll('.mc-plus-tokens-key')].map((row) =>
            [row.getAttribute('data-kind'),
             row.querySelector('.mc-plus-tokens-key-label').textContent,
             row.querySelector('.mc-plus-tokens-key-value').textContent]),
        list: part.querySelector('.mc-plus-tokens-list').hidden ? null :
            {head: text('.mc-plus-tokens-list-head'),
             rows: [...part.querySelectorAll('.mc-plus-tokens-row')].map((row) =>
                 [...row.children].map((cell) => cell.textContent))},
        readout: text('.mc-plus-tokens-readout'),
    };
}""" % PART


def test_it_heads_settings_and_asks_for_the_open_thread(page):
    open_settings(page)
    heads = page.evaluate("[...document.querySelectorAll('%s .mc-plus-settings-head')]"
                          ".map((h) => h.textContent)" % LAYER)
    assert heads[0] == "This conversation's prompt"
    asked = page.evaluate("requests('GET', '/plus/tokens').map((c) => c[2])")
    assert asked == ["/plus/tokens?character=Ada&thread=t1"]


def test_the_lead_says_the_prompt_against_the_models_context(page):
    open_settings(page)
    drawn = page.evaluate(DRAWN)
    assert drawn["lead"] == ("20,000 tokens in the prompt your next message is added to, of 131,072 "
                             "the model reads (15%). Media takes 30% of it. Pictures: Only with "
                             "its message.")
    assert drawn["label"] == ("Instructions 20%, Messages 50%, Pictures it sees 5%, Picture notes 15%, "
                              "Deep vision findings 8%, Videos 3%")


def test_an_estimate_says_about(page):
    open_settings(page, dict(FOUND, exact=False, pictures="last"))
    lead = page.evaluate(DRAWN)["lead"]
    assert lead.startswith("about 20,000 tokens")
    assert lead.endswith("Pictures: The last one.")


def test_a_segment_a_kind_in_one_order_and_a_piece_a_picture_or_video(page):
    open_settings(page)
    kinds = page.evaluate(DRAWN)["kinds"]
    assert [kind[0] for kind in kinds] == ["instructions", "text", "picture", "note", "finding", "video"]
    assert [kind[1] for kind in kinds] == ["4000", "10000", "1000", "3000", "1500", "500"]
    # Text and instructions are one piece; every media kind a piece for each item in it,
    # in the conversation's order, every other one shaded.
    assert kinds[0][2] == [["", "1", False]]
    assert kinds[1][2] == [["", "1", False]]
    assert kinds[2][2] == [["@image.3", "1000", False]]
    assert kinds[3][2] == [["@image.1", "1200", False], ["@image.2", "800", True],
                           ["@image.3", "1000", False]]
    assert kinds[4][2] == [["@image.2", "1500", False]]
    assert kinds[5][2] == [["@video.1", "500", False]]


def test_the_legend_says_each_kind_and_the_list_each_item_largest_first(page):
    open_settings(page)
    drawn = page.evaluate(DRAWN)
    assert [row[1:] for row in drawn["legend"]] == [
        ["Instructions", "4,000 · 20%"], ["Messages", "10,000 · 50%"],
        ["Pictures it sees", "1,000 · 5%"], ["Picture notes", "3,000 · 15%"],
        ["Deep vision findings", "1,500 · 8%"], ["Videos", "500 · 3%"]]
    assert drawn["list"]["head"] == "Each picture and video (4)"
    assert drawn["list"]["rows"] == [
        ["@image.2", "its note 800, deep vision findings 1,500", "2,300 · 12%"],
        ["@image.3", "seen as a picture 1,000, its note 1,000", "2,000 · 10%"],
        ["@image.1", "its note 1,200", "1,200 · 6%"],
        ["@video.1", "the video or what was written of it 500", "500 · 3%"]]


def test_pointing_at_a_piece_lights_every_piece_of_that_picture_and_says_it(page):
    open_settings(page)
    piece = PART + ' .mc-plus-tokens-kind[data-kind="note"] [data-word="@image.2"]'
    page.hover(piece)
    settle(page, 250)
    found = page.evaluate("""() => { const part = document.querySelector('%s');
        return {lit: [...part.querySelectorAll('.lit')].map((p) =>
                    p.parentNode.getAttribute('data-kind') + ' ' + p.getAttribute('data-word')),
                lighting: part.querySelector('.mc-plus-tokens-bar').classList.contains('lighting'),
                dim: getComputedStyle(part.querySelector('[data-kind="text"] .mc-plus-tokens-piece')).opacity}; }"""
                          % PART)
    assert found["lit"] == ["note @image.2", "finding @image.2"]
    assert found["lighting"] is True and found["dim"] == "0.3"
    assert page.evaluate(DRAWN)["readout"] == "@image.2: its note, 800 tokens (4%)"
    # Leaving the bar says how to use it again and lights nothing.
    page.mouse.move(5, 5)
    settle(page, 50)
    assert page.evaluate(DRAWN)["readout"] == "Point at the bar, or a row below, to see what each part is."
    assert page.evaluate("document.querySelectorAll('%s .lit').length" % PART) == 0


def test_pointing_at_a_row_of_the_list_lights_its_pieces(page):
    open_settings(page)
    page.click(PART + " .mc-plus-tokens-list-head")
    settle(page, 50)
    page.hover(PART + " .mc-plus-tokens-row:nth-of-type(3)")
    settle(page, 50)
    lit = page.evaluate("[...document.querySelectorAll('%s .lit')].map((p) => p.getAttribute('data-word'))"
                        % PART)
    assert lit == ["@image.3", "@image.3"]
    assert page.evaluate(DRAWN)["readout"] == ("@image.3: seen as a picture 1,000, its note 1,000 (10%)")


def test_kinds_are_parted_by_the_surface_and_colours_follow_the_mode(page):
    open_settings(page)
    look = """() => { const part = document.querySelector('%s');
        const kinds = [...part.querySelectorAll('.mc-plus-tokens-kind')];
        const one = kinds[0].getBoundingClientRect(), two = kinds[1].getBoundingClientRect();
        return {gap: Math.round(two.left - one.right),
                colours: kinds.map((k) => getComputedStyle(k.firstChild).backgroundColor),
                behind: getComputedStyle(kinds[1]).backgroundColor,
                swatch: getComputedStyle(part.querySelector('[data-kind="note"] .mc-plus-tokens-swatch')).backgroundColor,
                height: Math.round(one.height)}; }""" % PART
    light = page.evaluate(look)
    assert light["gap"] == 2 and light["height"] == 16
    assert light["colours"] == ["rgb(140, 140, 140)", "rgb(37, 125, 224)", "rgb(244, 114, 48)",
                                "rgb(0, 184, 148)", "rgb(242, 166, 0)", "rgb(238, 127, 172)"]
    assert light["swatch"] == "rgb(0, 184, 148)"
    # The segment paints nothing, so a faded piece shows the surface through it.
    assert light["behind"] == "rgba(0, 0, 0, 0)"
    page.evaluate("document.body.classList.add('dark')")
    dark = page.evaluate(look)
    assert dark["colours"] == ["rgb(125, 130, 140)", "rgb(51, 140, 237)", "rgb(231, 102, 36)",
                               "rgb(0, 168, 136)", "rgb(210, 142, 5)", "rgb(226, 77, 139)"]


def test_a_thread_with_nothing_yet_says_so(page):
    open_settings(page, refuse="This conversation has nothing to count yet.")
    drawn = page.evaluate(DRAWN)
    assert drawn["lead"] == "This conversation has nothing to count yet."
    assert drawn["bar"] is False and drawn["list"] is None and drawn["legend"] == []

