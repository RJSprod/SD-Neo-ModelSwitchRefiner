"""A thread's batch in Conversation+'s room, in Chromium (docs/28 §22).

2026-12-10: "add batch size and count to this menu as well, i want to be able to get
lots more results to choose from quickly" -- "batch size and count for forge image
only, up to a 10 x 10". The bar beside Ask first and Pin keeps the two numbers on
the thread; a card says what it ran with and lays a batch's pictures out as small
copies, each asked for as it comes near the view, the whole picture asked for full
screen and for a download. Since one gallery a reply (docs/28 §91.4) the small copies
are the gallery's tiles, one a picture, in its row; the card says the batch of the run
selected. The room is ``tests/test_plus_page.py``'s.
"""

from __future__ import annotations

from test_plus_page import browser, job, page, settle  # noqa: F401
from test_plus_versions_page import GALLERY, shown, tap_run, with_forge

GIF = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
WHOLE = GIF + "#whole"
ADDRESS = "/model-chain/conversation/v2/plus/output/{}/{}"

# A small copy and the whole picture told apart by what the store hands back.
PICTURES = r"""
fake.picture = (address) => { calls.push(["picture", address]);
    return Promise.resolve(address.indexOf("small=1") !== -1 ? GIF : GIF + "#whole"); };
window.asked = (kind) => calls.filter((c) => c[0] === "picture"
    && (kind === "small" ? c[1].indexOf("small=1") !== -1 : c[1].indexOf("small=1") === -1)).map((c) => c[1]);
"""


def batch(identifier, count, seq=1, call="j1", size=None, first=1, width=160, height=120):
    outputs = [{"kind": "image", "number": first + at, "width": width, "height": height,
                "url": ADDRESS.format(identifier, at + 1)} for at in range(count)]
    size = size or (count, 1)
    return job(id=identifier, call=call, seq=seq, outputs=outputs, batch={"size": size[0], "count": size[1]})


def with_pictures(page):
    page.add_script_tag(content=PICTURES)


# -- the bar ------------------------------------------------------------------------------- #


BAR = """() => { const node = $('.plusbar .batch');
    const [size, reroll, count] = node.querySelectorAll('select');
    return {words: node.textContent.replace(/\\d+/g, '').trim(), size: size.value, reroll: reroll.value,
            count: count.value, options: [...size.options].map((o) => o.value),
            rerollOptions: [...reroll.options].map((o) => o.value), many: node.classList.contains('many'),
            pictures: node.getAttribute('data-pictures'),
            disabled: [size.disabled, reroll.disabled, count.disabled]}; }"""


def test_the_bar_has_batch_size_reroll_and_count_from_one_to_ten(page):
    shown(page, [], {})
    found = page.evaluate(BAR)
    assert (found["size"], found["reroll"], found["count"], found["many"]) == ("1", "1", "1", False)
    assert found["options"] == found["rerollOptions"] == [str(n) for n in range(1, 11)]
    # Batch [size] × Reroll [n] × Count [n] (2026-12-17: "we would have both").
    assert found["words"].replace(" ", "") == "Batch×Reroll×Count"
    assert found["disabled"] == [False, False, False]
    # In the bar itself, the LoRAs after it (2026-12-26: "Things i need on top layer?").
    assert page.evaluate("[...$('.plusbar').children].map((n) => n.className.split(' ')[0])") == \
        ["batch", "bar-loras"]
    # The LoRAs button only once a macro has run here, or one is pinned (2026-12-22).
    assert page.evaluate("$('.plusbar .bar-loras').hidden")


def test_a_choice_is_the_threads_and_the_bar_shows_what_the_thread_keeps(page):
    shown(page, [], {})
    page.select_option(".plusbar .batch select >> nth=0", "4")
    settle(page, 120)
    page.select_option(".plusbar .batch select >> nth=1", "5")
    settle(page, 120)
    page.select_option(".plusbar .batch select >> nth=2", "3")
    settle(page, 120)
    sent = page.evaluate("requests('POST', '/plus/thread').map((c) => c[3])")
    assert sent == [{"character": "Ada", "thread": "t1", "batch_size": 4},
                    {"character": "Ada", "thread": "t1", "reroll": 5},
                    {"character": "Ada", "thread": "t1", "batch_count": 3}]
    # What the thread keeps is what the bar shows.
    page.evaluate("setPlus(Object.assign({}, fake.view.conversation.plus, "
                  "{batch_size: 7, reroll: 3, batch_count: 2}))")
    settle(page, 80)
    found = page.evaluate(BAR)
    assert (found["size"], found["reroll"], found["count"], found["many"]) == ("7", "3", "2", True)
    assert found["pictures"] == str(7 * 3 * 2)
    # Reroll alone is many too.
    page.evaluate("setPlus(Object.assign({}, fake.view.conversation.plus, "
                  "{batch_size: 1, reroll: 4, batch_count: 1}))")
    settle(page, 80)
    assert page.evaluate(BAR)["many"] is True


def test_no_thread_no_batch(page):
    page.evaluate("openPlus()")
    page.evaluate("() => { fake.view.selection = {character: 'Ada', thread: ''}; "
                  "fake.view.conversation = null; fake.announce(); }")
    settle(page, 80)
    assert page.evaluate(BAR)["disabled"] == [True, True, True]


# -- the cards ------------------------------------------------------------------------------ #


def test_a_card_says_the_batch_it_ran_with_and_one_picture_says_nothing(page):
    with_pictures(page)
    shown(page, ["j1", "j2"], {"j1": batch("j1", 8, size=(4, 2)), "j2": batch("j2", 1, call="j2", first=9)},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')
    found = page.evaluate("""() => $$('.job').map((card) => { const tag = card.querySelector('.job-batch');
        return tag ? [tag.textContent, tag.title] : null; })""")
    # One card a reply (docs/28 §91.4): the run selected says its batch -- the newest
    # made, one picture, nothing -- and the batch of eight once one of its is tapped.
    assert found == [None]
    tap_run(page, "j1", at=7)
    found = page.evaluate("""() => $$('.job').map((card) => { const tag = card.querySelector('.job-batch');
        return tag ? [tag.textContent, tag.title] : null; })""")
    assert found == [["4 × 2", "Batch size × batch count: 8 pictures"]]


def test_a_batch_is_small_copies_in_the_gallery_a_tile_each(page):
    """Was a grid of small copies in the card, beside a lone picture shown whole: the
    reply's gallery holds every picture as a small copy in one row, a tile each
    (docs/28 §91.4); the whole picture is full screen's and a save's (below)."""
    with_pictures(page)
    # Short, so the whole row is near the view once the wheel has brought its start (§97).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(80)")
    shown(page, ["j1", "j2"], {"j1": batch("j1", 8, size=(4, 2)), "j2": batch("j2", 1, call="j2", first=9)},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')
    # The row opens on the card's run, the newest, at its right end: the tiles near it
    # first, and the rest as the reader's sideways wheel over the row brings them near.
    page.wait_for_function("$$('.strip-item .job-out img[src]').length >= 3")
    box = page.evaluate("(() => { const r = $('.strip-row').getBoundingClientRect(); "
                        "return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()")
    page.mouse.move(box["x"], box["y"])
    page.mouse.wheel(-4000, 0)
    page.wait_for_function("$$('.strip-item .job-out img[src]').length === 9")
    found = page.evaluate("""() => { const tiles = [...$$('.strip-item .job-out')];
        const boxes = tiles.map((t) => t.getBoundingClientRect());
        return {runs: $$('.strip-item').map((item) => item.dataset.run),
                small: tiles.every((t) => t.classList.contains('small')),
                rows: new Set(boxes.map((b) => Math.round(b.top))).size,
                srcs: tiles.map((t) => t.querySelector('img').getAttribute('src')),
                glyphs: [...tiles[0].querySelectorAll('.job-save')]
                    .map((b) => getComputedStyle(b, '::before').content)}; }""")
    assert found["runs"] == ["j1"] * 8 + ["j2"]
    assert found["small"] is True and found["rows"] == 1
    assert set(found["srcs"]) == {GIF}
    # A tile's two saves are their glyphs.
    assert found["glyphs"] == ['"⬇"', '"\U0001f4be"']
    asked = page.evaluate("asked('small')")
    assert sorted(asked) == sorted([ADDRESS.format("j1", n) + "?small=1" for n in range(1, 9)]
                                   + [ADDRESS.format("j2", 1) + "?small=1"])


def test_a_tile_asks_for_its_copy_only_as_it_comes_near_the_view(page):
    with_pictures(page)
    shown(page, ["j1"], {"j1": batch("j1", 100, size=(10, 10), width=512, height=768)})
    page.wait_for_function("asked('small').length > 0")
    settle(page, 200)
    near = len(page.evaluate("asked('small')"))
    assert 0 < near < 100
    # Moved through the whole batch by the reader's sideways wheel over the gallery's row, every
    # one is asked for, once.
    box = page.evaluate("(() => { const r = $('.strip-row').getBoundingClientRect(); "
                        "return {x: r.left + r.width / 2, y: r.top + r.height / 2}; })()")
    page.mouse.move(box["x"], box["y"])
    for _ in range(60):
        page.mouse.wheel(400, 0)
        settle(page, 40)
    page.wait_for_function("asked('small').length === 100")
    assert len(set(page.evaluate("asked('small')"))) == 100
    assert page.evaluate("asked('whole')") == []


def test_full_screen_and_a_download_are_of_the_whole_picture(page):
    with_pictures(page)
    with_forge(page)
    shown(page, ["j1"], {"j1": batch("j1", 4, size=(2, 2))})
    page.wait_for_function("$$('.job-out img[src]').length === 4")
    page.evaluate("forgeAssistant.plus.fullScreen($$('.job-out img')[2])")
    viewer = "document.querySelector('.mc-plus-viewer').shadowRoot.querySelector('.media')"
    page.wait_for_function(f"{viewer}.getAttribute('src') === '{WHOLE}'")
    assert page.evaluate("asked('whole')") == [ADDRESS.format("j1", 3)]
    page.keyboard.press("Escape")
    settle(page, 120)
    page.evaluate("$$('.job-out')[1].querySelector('.job-save[data-save=left]').click()")
    settle(page, 120)
    got = page.evaluate("calls.filter((c) => c[0] === 'downloaded')")
    assert got == [["downloaded", "krea.cat-j1-2.png", WHOLE]]
    assert ADDRESS.format("j1", 2) in page.evaluate("asked('whole')")


def test_the_row_of_runs_shows_small_copies_of_every_runs_batch(page):
    with_pictures(page)
    shown(page, ["j1", "j2"], {"j1": batch("j1", 3, size=(3, 1)), "j2": batch("j2", 3, seq=2, first=4,
                                                                              size=(3, 1))})
    found = page.evaluate(GALLERY)[0]
    assert (found["job"], found["current"]) == ("j2", ["j2", "j2", "j2"])
    # The reply's gallery: every picture of every run, a small copy each, its place in the
    # gallery and its number said by its title.
    found = page.evaluate("""() => [...$('.job-strip').querySelectorAll('.strip-item')].map((item) =>
        [item.querySelector('.job-out').title, item.querySelector('.job-out').classList.contains('small')])""")
    assert found == [["Picture 1 · @image.1", True], ["Picture 2 · @image.2", True],
                     ["Picture 3 · @image.3", True], ["Picture 4 · @image.4", True],
                     ["Picture 5 · @image.5", True], ["Picture 6 · @image.6", True]]
    page.wait_for_function("asked('small').length >= 3")
    assert all("small=1" in address for address in page.evaluate("asked('small')"))
