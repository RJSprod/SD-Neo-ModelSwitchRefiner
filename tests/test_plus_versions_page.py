"""Conversation+'s cards: Again's runs as one card, the gallery's two saves and the
full-screen view, in Chromium (docs/28 §19).

2026-12-10: "if I keep pressing again over and over, right now it creates new
messages in a reply, but I actually want to be able to swipe left and right so I
can see that content of the again and again"; "some sort of save buttons that
match the gallery buttons that I have now for the 2 save buttons"; and "a simple
quick double tap an image or video for full screen. and double tap to exit that
view. videos would need a tap to pause in full screen and standard controls and
scrubber that have a show hide button so overlap them on the video or not".

The room of ``tests/test_plus_page.py`` -- its scripts and its stand-ins of the
store and of Conversation+'s routes -- with Forge's settings as Forge's
``script.js`` declares them: a ``let`` every classic script shares, never a
property of ``window``.

Since 2026-12-21 a reply has one card (docs/28 §91.4): "I have only one sub component
"in reply card" gallery. Just stack them all left to right, tapping one loads its prompt
... The content should reflect the selected card". Its gallery at the top holds every
picture of every run of every call; the card under it is the run selected -- the one
tapped, else the one being made, else the newest made. The pager, the ▦ and the swipe
on a card are gone with one run at a time (``one_at_a_time`` is kept for its callers,
and finds no ▦ to press), and over a picture full screen has the gallery's zones
(docs/28 §91.5).
"""

from __future__ import annotations

import pytest

from test_plus_page import browser, job, page, reply_with, settle, tap  # noqa: F401

OUT = "/model-chain/conversation/v2/plus/output/{}/1"


def run(identifier, seq, call="j1", **fields):
    outputs = [{"kind": "image", "number": seq, "width": 160, "height": 120, "url": OUT.format(identifier)}]
    return job(id=identifier, call=call, seq=seq, outputs=outputs, **fields)


def shown(page, ids, jobs, text='<macro name="krea.cat">A cat</macro>', one_at_a_time=False):
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": jobs}, reply_with(text, ids)])
    settle(page, 150)
    if one_at_a_time:
        # Every card whose runs show as the row, turned to one run at a time by its ▦:
        # none since the reply's one gallery (docs/28 §91.4), which has no ▦.
        page.evaluate("$$('.job-gallery[aria-pressed=\"true\"]').forEach((button) => button.click())")
        settle(page, 150)


def three_runs(page, one_at_a_time=False):
    shown(page, ["j1", "j2", "j3"], {"j1": run("j1", 1), "j2": run("j2", 2), "j3": run("j3", 3)},
          one_at_a_time=one_at_a_time)


CARDS = """() => $$('.job').map((card) => { const pager = card.querySelector('.job-pager');
    const turns = pager ? [...pager.querySelectorAll('.job-turn')] : [];
    return {job: card.dataset.job, pager: !!pager && !pager.hidden,
            run: pager && !pager.hidden ? pager.querySelector('.job-run').textContent : '',
            back: turns.length ? !turns[0].disabled : false,
            next: turns.length ? !turns[1].disabled : false,
            // Which picture shows: its number, said by its title (no words under it).
            picture: (card.querySelector('.job-media .job-out') || {}).title || '',
            caption: !!card.querySelector('.job-out figcaption')}; })"""

# The reply's one card and its gallery (docs/28 §91.4): the run the card under the
# gallery is, every tile's run in its order, the tile selected and its number -- said
# by its title, no words under it -- and the card's status.
GALLERY = """() => $$('.job').map((card) => {
    const tiles = [...card.querySelectorAll('.job-strip .strip-item')];
    const current = tiles.filter((tile) => tile.classList.contains('current'));
    const out = current.length ? current[0].querySelector('.job-out') : null;
    return {job: card.dataset.job, runs: tiles.map((tile) => tile.dataset.run),
            current: current.map((tile) => tile.dataset.run), picture: out ? out.title : '',
            state: (card.querySelector('.job-state') || {}).textContent || '',
            caption: !!card.querySelector('.job-out figcaption')}; })"""


def tile_spot(page, run_id, at=0):
    """The middle of what takes a tap on a run's tile in the gallery: its picture, a
    video's tap layer over its controls, or the frame it waits in."""
    return page.evaluate("""([id, at]) => { const tile = $$('.strip-item').filter((item) =>
            item.dataset.run === id)[at];
        const face = tile.querySelector('.job-tap') || tile.querySelector('.job-frame')
            || tile.querySelector('.strip-face') || tile;
        const r = face.getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""", [run_id, at])


def tap_run(page, run_id, at=0):
    """A tap on a run's tile: the run selected, once no second tap has followed."""
    spot = tile_spot(page, run_id, at)
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 450)


# -- a macro set up with ImageStitch, said on its cards ---------------------------- #


def labels(page):
    return page.evaluate("() => $$('.job .job-what').map((node) => node.textContent)")


def test_a_card_of_an_imagestitch_macro_says_it_is_a_reference_to_image_through_imagestitch(page):
    page.evaluate("""() => { window.MACROS.push(Object.assign({}, window.MACROS[0], {
        id: "m000000000003", name: "krea.fix", kind: "edit", stitch: true, kind_label: "Reference to image",
        via: "ImageStitch", reference: "Reference on", needs_picture: true, kinds: ["edit"]})); }""")
    shown(page, ["j1", "j2"], {"j1": run("j1", 1, macro="krea.fix", kind="edit"),
                               "j2": run("j2", 1, call="j2")},
          '<macro name="krea.fix">A hat</macro><macro name="krea.cat">A cat</macro>')
    # One card a reply (docs/28 §91.4): what the macro is, said for the run selected --
    # the newest made, then the one tapped.
    assert labels(page) == ["Krea 2 · New picture"]
    tap_run(page, "j1")
    assert labels(page) == ["Krea 2 · Reference to image · ImageStitch"]


# -- Again's runs, one card ------------------------------------------------------- #


def test_the_runs_of_one_call_are_one_card_showing_the_newest(page):
    three_runs(page)
    assert page.evaluate(GALLERY) == [{"job": "j3", "runs": ["j1", "j2", "j3"], "current": ["j3"],
                                       "picture": "Picture 3 · @image.3", "state": "Done",
                                       "caption": False}]
    # No pager and no ▦: the gallery is how the runs are seen.
    assert page.evaluate("$$('.job-pager, .job-gallery, .job-turn').length") == 0


def test_a_tap_turns_the_card_to_each_run(page):
    """Was the pager's ‹ ›, which stopped at either end: a tap on a run's tile in the
    gallery turns the card to it (docs/28 §91.4)."""
    # Short enough for three across: every tile there to be tapped (§97).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    three_runs(page)
    tap_run(page, "j2")
    assert page.evaluate(GALLERY)[0] == {"job": "j2", "runs": ["j1", "j2", "j3"], "current": ["j2"],
                                         "picture": "Picture 2 · @image.2", "state": "Done",
                                         "caption": False}
    tap_run(page, "j1")
    assert page.evaluate(GALLERY)[0]["job"] == "j1"
    tap_run(page, "j2")
    assert page.evaluate(GALLERY)[0]["job"] == "j2"
    # One card all along: the reply is not made longer by its runs.
    assert len(page.evaluate(GALLERY)) == 1


def test_a_run_tapped_is_kept_until_again_is_pressed(page):
    """A run the reader chose stays the card's until they press Again or Re-roll prompt
    (docs/28 §91.4); before, a new run that came took its place."""
    three_runs(page)
    tap_run(page, "j2")
    # Drawn again with nothing new: the run tapped stays.
    page.evaluate("setPlus(fake.view.conversation.plus)")
    settle(page, 120)
    assert page.evaluate(GALLERY)[0]["job"] == "j2"
    # A new run comes: at the gallery's right end, and the reader's choice stays.
    page.evaluate("""(j4) => { const plus = fake.view.conversation.plus; plus.jobs.j4 = j4;
        const rows = fake.view.conversation.messages; rows[1].plus_jobs = ["j1", "j2", "j3", "j4"];
        setPlus(plus, rows); }""", run("j4", 4))
    settle(page, 150)
    found = page.evaluate(GALLERY)[0]
    assert (found["job"], found["runs"], found["current"]) == ("j2", ["j1", "j2", "j3", "j4"], ["j2"])
    # Again pressed: the choice is let go, and the card follows the run Again made once
    # it is being made.
    page.evaluate("""() => { answers.act = {ok: true, job: {id: "j7", call: "j1", macro: "krea.cat",
        family: "krea2", kind: "image", state: "queued", state_text: "Queued", seq: 1, over: false,
        outputs: []}}; }""")
    page.evaluate("$('[data-job-act=again]').click()")
    settle(page, 150)
    assert page.evaluate(GALLERY)[0]["job"] != "j2"
    page.evaluate("""(j7) => { const plus = fake.view.conversation.plus; plus.jobs.j7 = j7;
        const rows = fake.view.conversation.messages; rows[1].plus_jobs = ["j1", "j2", "j3", "j4", "j7"];
        setPlus(plus, rows); }""", job(id="j7", call="j1", seq=7, state="running", state_text="Running",
                                       over=False, outputs=[]))
    settle(page, 150)
    found = page.evaluate(GALLERY)[0]
    assert (found["job"], found["current"], found["runs"][-1]) == ("j7", ["j7"], "j7")


def test_every_call_and_run_of_a_reply_is_one_gallery_in_the_order_written(page):
    """Was a card a call (docs/28 §19.1): one gallery a reply, its calls in the order
    the reply wrote them and a later run of a call -- Again's -- at the right end
    (docs/28 §91.4)."""
    shown(page, ["j1", "j5", "j3"], {"j1": run("j1", 1), "j5": run("j5", 2, call="j5"), "j3": run("j3", 3)},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')
    found = page.evaluate(GALLERY)
    assert [(card["job"], card["runs"], card["current"]) for card in found] == [
        ("j3", ["j1", "j5", "j3"], ["j3"])]
    # A call's first run is keyed by its place among the calls, a later run by its own.
    assert page.evaluate("$$('.strip-item').map((tile) => tile.dataset.key)") == ["c0:1", "c1:1", "r:j3:1"]


def test_again_shows_its_run_in_the_gallery_at_once(page):
    shown(page, ["j1"], {"j1": run("j1", 1)})
    assert page.evaluate(GALLERY)[0]["runs"] == ["j1"]
    page.evaluate("""() => { answers.act = {ok: true, job: {id: "j7", call: "j1", macro: "krea.cat",
        family: "krea2", kind: "image", state: "queued", state_text: "Queued", seq: 1, over: false,
        outputs: []}}; }""")
    page.evaluate("$('[data-job-act=again]').click()")
    settle(page, 150)
    found = page.evaluate(GALLERY)
    # Before the reply is read again with it: the new run, a frame waiting at the right
    # end of the same card's gallery.
    assert [card["runs"] for card in found] == [["j1", "j7"]]
    assert page.evaluate("""() => { const tile = $('.strip-item[data-run="j7"]');
        return [tile.classList.contains('waiting'), tile.querySelector('.strip-wait-words').textContent,
                tile.querySelector('.strip-percent').textContent]; }""") == [True, "Waiting for image", "0%"]
    # Its frame turns the card to it, queued.
    tap_run(page, "j7")
    assert page.evaluate(GALLERY)[0]["job"] == "j7"
    assert page.evaluate("$('.job-state').textContent") == "Queued"


def counted(identifier, at, started):
    """Run ``at`` of a count whose first is j1: started, or still waiting its turn."""
    if started:
        return run(identifier, at, count_of="j1", run=at, started=100.0 + at)
    return job(id=identifier, call="j1", seq=at, count_of="j1", run=at, state="queued",
               state_text="Queued", over=False, outputs=[], started=0.0)


def test_a_counts_card_shows_its_newest_run_that_has_started(page):
    # A count of four (docs/28 §27): every run in the one gallery, waiting ones tapped to.
    jobs = {"j1": run("j1", 1, started=100.0), "j2": counted("j2", 2, False),
            "j3": counted("j3", 3, False), "j4": counted("j4", 4, False)}
    # Short enough for four across: every tile there to be tapped (§97).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(100)")
    shown(page, ["j1", "j2", "j3", "j4"], jobs)
    assert [(card["job"], card["runs"]) for card in page.evaluate(GALLERY)] == [("j1", ["j1", "j2", "j3", "j4"])]
    # The second starts: the card shows it, the two after it still waiting.
    page.evaluate("""(j2) => { const plus = fake.view.conversation.plus; plus.jobs.j2 = j2;
        setPlus(plus); }""", counted("j2", 2, True))
    settle(page, 150)
    assert [(card["job"], card["current"]) for card in page.evaluate(GALLERY)] == [("j2", ["j2"])]
    # A waiting run is there to turn to.
    tap_run(page, "j3")
    assert page.evaluate(GALLERY)[0]["job"] == "j3"
    assert page.evaluate("$('.job-state').textContent") == "Queued"


def test_a_count_cancelled_before_its_runs_started_shows_the_one_that_ran(page):
    ended = dict(state="cancelled", state_text="Cancelled", over=True)
    jobs = {"j1": run("j1", 1, started=100.0),
            "j2": dict(counted("j2", 2, False), **ended), "j3": dict(counted("j3", 3, False), **ended)}
    shown(page, ["j1", "j2", "j3"], jobs)
    assert [(card["job"], card["current"]) for card in page.evaluate(GALLERY)] == [("j1", ["j1"])]
    # The two that never ran keep their places, marked as stopped.
    assert page.evaluate("$$('.strip-item').map((tile) => tile.classList.contains('cancelled'))") == [
        False, True, True]


DRAGGED = """() => { const event = new DragEvent('dragstart', {bubbles: true, cancelable: true,
    composed: true}); $('.job-out img').dispatchEvent(event); return event.defaultPrevented; }"""


def test_a_gallery_of_several_runs_leaves_its_pictures_to_the_browsers_drag(page):
    """A card with runs to turn kept a press on its picture for its swipe; the swipe on
    a card is gone with one run at a time (docs/28 §91.4), and a picture of the
    gallery is the browser's to drag, as a lone one's always was."""
    three_runs(page)
    assert page.evaluate(DRAGGED) is False


def test_a_card_of_one_run_leaves_its_picture_to_the_browsers_drag(page):
    shown(page, ["j1"], {"j1": run("j1", 1)})
    assert page.evaluate(DRAGGED) is False


# -- the gallery's two saves ------------------------------------------------------ #


FORGE_OPTS = """
let opts = {model_chain_gallery_quadrant_destination: "__DESTINATION__"};
window.setDestination = (value) => { opts = Object.assign({}, opts, {model_chain_gallery_quadrant_destination: value}); };
"""

SAVE_ROUTE = r"""
(() => { const serve = window.serve; window.serve = (method, path, body) => {
    const saved = /^\/plus\/output\/([^/]+)\/(\d+)\/save$/.exec(path);
    if (saved && method === "POST") return window.answers.saved || {ok: true, name: "krea.cat-j1-1.png"};
    return serve(method, path, body); };
  HTMLAnchorElement.prototype.click = function () {
    calls.push(["downloaded", this.download, this.getAttribute("href")]); };
})();
"""


def with_forge(page, destination="Your browser's downloads"):
    page.add_script_tag(content=FORGE_OPTS.replace("__DESTINATION__", destination))
    page.add_script_tag(content=SAVE_ROUTE)


def saves(page):
    """The saves over what the reply's gallery shows (its card's own picture is the
    gallery's tile now, and drawn hidden: docs/28 §91.4)."""
    return page.evaluate("$$('.strip-item .job-out .job-save').map((b) => b.textContent)")


def test_a_picture_has_the_gallerys_two_saves_and_a_video_the_first(page):
    with_forge(page)
    # The video's address never answers here, so it is never taken for a failed one.
    page.evaluate("""() => { fake.picture = (address) => address.indexOf('/j2/') !== -1
        ? new Promise(() => {}) : Promise.resolve(GIF); }""")
    shown(page, ["j1", "j2"], {"j1": run("j1", 1),
                               "j2": job(id="j2", call="j2", seq=2, outputs=[
                                   {"kind": "video", "number": 1, "type": "mp4", "url": OUT.format("j2")}])},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')
    # One card a reply: each picture of its gallery has its own saves.
    per_tile = page.evaluate("$$('.strip-item').map((t) => [...t.querySelectorAll('.job-save')]"
                             ".map((b) => b.textContent))")
    assert per_tile == [["⬇ Download", "💾 Save"], ["⬇ Download"]]


def test_download_takes_what_the_card_shows_under_the_macros_name(page):
    with_forge(page)
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.wait_for_function("!!$('.job-out img[src]')")
    page.evaluate("$('.job-save[data-save=left]').click()")
    settle(page, 60)
    found = page.evaluate("""() => ({got: calls.filter((c) => c[0] === 'downloaded'),
        said: $('.job-save[data-save=left]').textContent,
        asked: requests('POST', '/plus/output').length})""")
    assert found["got"] == [["downloaded", "krea.cat-j1-1.png", page.evaluate("GIF")]]
    assert found["said"] == "✓ Downloading"
    # The browser's own: nothing is asked of the server.
    assert found["asked"] == 0
    page.wait_for_timeout(1700)
    assert page.evaluate("$('.job-save[data-save=left]').textContent") == "⬇ Download"


def test_with_the_gallery_saving_to_a_folder_the_first_save_is_the_folder(page):
    with_forge(page, "A folder on this machine")
    shown(page, ["j1"], {"j1": run("j1", 1)})
    # Forge's settings are its script.js's `let`: never on window.
    assert page.evaluate("typeof window.opts") == "undefined"
    assert saves(page) == ["⬇ Folder", "💾 Save"]
    page.evaluate("$('.job-save[data-save=left]').click()")
    settle(page, 120)
    found = page.evaluate("""() => ({asked: requests('POST', '/plus/output').map((c) => [c[2], c[3]]),
        said: $('.job-save[data-save=left]').textContent, got: calls.filter((c) => c[0] === 'downloaded')})""")
    assert found["asked"] == [["/plus/output/j1/1/save", {"to": "folder"}]]
    assert found["said"] == "✓ Saved"
    assert found["got"] == []


def test_the_first_save_goes_where_the_settings_say_at_the_press(page):
    with_forge(page)
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.evaluate("setDestination('A folder on this machine')")
    page.evaluate("$('.job-save[data-save=left]').click()")
    settle(page, 120)
    assert page.evaluate("requests('POST', '/plus/output').map((c) => c[3])") == [{"to": "folder"}]


def test_save_is_forges_save_by_the_server(page):
    with_forge(page)
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.evaluate("$('.job-save[data-save=forge]').click()")
    settle(page, 120)
    found = page.evaluate("""() => ({asked: requests('POST', '/plus/output').map((c) => [c[2], c[3]]),
        said: $('.job-save[data-save=forge]').textContent})""")
    assert found["asked"] == [["/plus/output/j1/1/save", {"to": "forge"}]]
    assert found["said"] == "✓ Saved"


def test_a_refused_save_says_why_in_amber_and_in_the_log(page):
    with_forge(page)
    page.evaluate("""() => { const serve = window.serve; window.serve = (m, p, b) =>
        p.indexOf('/plus/output/') === 0 ? new Error("Forge's Save has no folder: Settings → Paths for saving names it.")
        : serve(m, p, b); }""")
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.evaluate("$('.job-save[data-save=forge]').click()")
    settle(page, 150)
    found = page.evaluate("""() => ({line: $('.status .line').textContent,
        kind: $('.status').getAttribute('data-kind'),
        logged: calls.filter((c) => c[0] === 'logged').map((c) => c[1]),
        button: [$('.job-save[data-save=forge]').textContent, $('.job-save[data-save=forge]').disabled]})""")
    assert found["line"] == "Forge's Save has no folder: Settings → Paths for saving names it."
    assert found["kind"] == "warn"
    assert found["logged"] == [found["line"]]
    # Pressable again at once.
    assert found["button"] == ["💾 Save", False]


# -- full screen -------------------------------------------------------------- #


VIEWER = "document.querySelector('.mc-plus-viewer')"


def centre_of(page, selector):
    return page.evaluate("""(selector) => { const r = $(selector).getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""", selector)


def double_tap(page, x, y):
    page.mouse.click(x, y)
    page.mouse.click(x, y)


def viewer_centre(page):
    size = page.viewport_size
    return size["width"] / 2, size["height"] / 2


def zone_centre(page, zone):
    """The middle of one of the five zones over a picture full screen (docs/28 §91.5):
    "tl" ⬇, "tm" ✕ Back, "tr" 💾, "bl" ◀ and "br" ▶."""
    return page.evaluate(f"""(zone) => {{ const r = {VIEWER}.shadowRoot.querySelector('.z-' + zone)
        .getBoundingClientRect(); return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}""", zone)


def test_a_double_tap_shows_a_picture_full_screen_and_its_back_zone_leaves(page):
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.wait_for_function("!!$('.job-out img[src]')")
    spot = centre_of(page, ".job-frame")
    # One tap is not two: it is the gallery's, and selects.
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_timeout(400)
    assert page.evaluate(VIEWER) is None
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && !document.fullscreenElement")
    found = page.evaluate(f"""() => {{ const root = {VIEWER}.shadowRoot;
        return {{kind: root.querySelector('.viewer').dataset.kind,
                src: root.querySelector('.media').getAttribute('src'),
                bar: !!root.querySelector('.bar'), role: {VIEWER}.getAttribute('role')}}; }}""")
    assert found == {"kind": "image", "src": page.evaluate("GIF"), "bar": False, "role": "dialog"}
    # Over a picture a tap is its zone's once no second tap comes (docs/28 §93): the top
    # middle's ✕ Back leaves.
    spot = zone_centre(page, "tm")
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!{VIEWER} && !document.fullscreenElement")
    # And a double tap anywhere over it leaves too.
    spot = centre_of(page, ".job-frame")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && !document.fullscreenElement")
    page.wait_for_timeout(400)
    x, y = viewer_centre(page)
    double_tap(page, x, y)
    page.wait_for_function(f"!{VIEWER} && !document.fullscreenElement")


def test_leaving_the_view_keeps_the_pages_own_full_screen(page):
    """The Forge Assistant's focus mode makes the whole page full screen: the view
    covers it, asks for none of its own, and leaves the page's."""
    page.evaluate("""() => { const press = document.createElement('button'); press.id = 'whole';
        press.textContent = 'Whole page'; press.style.cssText = 'position: fixed; left: 0; bottom: 0;';
        press.addEventListener('click', () => document.documentElement.requestFullscreen());
        document.body.appendChild(press); }""")
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.click("#whole")
    page.wait_for_function("document.fullscreenElement === document.documentElement")
    page.wait_for_function("!!$('.job-out img[src]')")
    spot = centre_of(page, ".job-frame")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    assert page.evaluate("document.fullscreenElement === document.documentElement")
    assert page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.whole').hidden") is True
    # Over a picture the ✕ gives way to the zones' ✕ Back (docs/28 §91.5).
    close = zone_centre(page, "tm")
    page.mouse.click(close["x"], close["y"])
    page.wait_for_function(f"!{VIEWER}")
    page.wait_for_timeout(200)
    assert page.evaluate("document.fullscreenElement === document.documentElement")


def test_escape_leaves_the_view(page):
    shown(page, ["j1"], {"j1": run("j1", 1)})
    page.wait_for_function("!!$('.job-out img[src]')")
    spot = centre_of(page, ".job-frame")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER} && !document.fullscreenElement")


CLIP = r"""
window.makeClip = async (ms) => {
    const canvas = document.createElement('canvas'); canvas.width = 64; canvas.height = 48;
    const context = canvas.getContext('2d');
    const stream = canvas.captureStream(25);
    const recorder = new MediaRecorder(stream, {mimeType: 'video/webm;codecs=vp8'});
    const parts = [];
    recorder.ondataavailable = (event) => { if (event.data.size) parts.push(event.data); };
    let frame = 0;
    const paint = () => { context.fillStyle = 'rgb(' + ((frame * 37) % 255) + ', 80, 160)';
        context.fillRect(0, 0, 64, 48); frame += 1; };
    paint();
    const timer = setInterval(paint, 40);
    recorder.start(100);
    await new Promise((resolve) => setTimeout(resolve, ms));
    const stopped = new Promise((resolve) => { recorder.onstop = resolve; });
    recorder.stop();
    await stopped;
    clearInterval(timer);
    window.clip = URL.createObjectURL(new Blob(parts, {type: 'video/webm'}));
    return window.clip;
};
"""


# A lone video as tall as the window allows (docs/28 §97): as wide as its row, so the
# test page's narrow card leaves the tap its room under the saves and over the video's
# own controls.
ONE_IN_VIEW = "localStorage.setItem('forge-assistant:/:plus-gallery-height', '720')"


def with_a_video(page, played=True):
    """A reply's one video: its first frame, and with `played` its own file here too, as
    a tap that played it and one that paused it leave it."""
    page.add_script_tag(content=CLIP)
    page.evaluate("makeClip(1500)")
    page.evaluate("""() => { window.asked = [];
        fake.picture = (address) => { asked.push(address);
            return Promise.resolve(address.indexOf('small=1') !== -1 ? GIF : window.clip); }; }""")
    page.evaluate(ONE_IN_VIEW)
    shown(page, ["j2"], {"j2": job(id="j2", call="j2", seq=2, outputs=[
        {"kind": "video", "number": 1, "type": "webm", "width": 160, "height": 120, "url": OUT.format("j2")}])})
    page.wait_for_function("!!$('.job-out.video img[src]')")
    if played:
        spot = centre_of(page, ".job-tap")
        page.mouse.click(spot["x"], spot["y"])
        page.wait_for_function("!!$('.job-out video[src]') && !$('.job-out video').paused")
        page.evaluate("$('.job-out video').pause()")
        settle(page, 400)


def in_view(page, expression):
    return page.evaluate(f"(() => {{ const root = {VIEWER}.shadowRoot; return {expression}; }})()")


def test_a_video_is_its_first_frame_until_a_tap_plays_it(page):
    """2026-12-24: "I would rather them actually use a cached thumbnail instead of trying
    to load the whole video into the reply thread". A tap had only selected its run, the
    video's own controls playing it; its first frame has none."""
    with_a_video(page, played=False)
    small = OUT.format("j2") + ("&" if "?" in OUT else "?") + "small=1"
    settle(page, 300)
    assert page.evaluate("asked") == [small], "the video is not asked for"
    assert page.evaluate("""() => { const tile = $('.strip-item');
        return [!!tile.querySelector('video'), tile.querySelector('.job-out').title,
                tile.querySelector('img').alt, $$('.job-out figcaption').length,
                getComputedStyle(tile.querySelector('.job-play')).display]; }""") == [
        False, "Picture 1 · @video.1", "@video.1", 0, "flex"]

    spot = centre_of(page, ".job-tap")
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function("!!$('.job-out video[src]') && !$('.job-out video').paused")
    assert page.evaluate("asked") == [small, OUT.format("j2")]
    found = page.evaluate("""() => { const tile = $('.strip-item'); const frame = tile.querySelector('.job-frame');
        return {controls: tile.querySelector('video').controls, current: tile.classList.contains('current'),
                label: tile.querySelector('video').getAttribute('aria-label'),
                mark: getComputedStyle(tile.querySelector('.job-play')).display,
                poster: tile.querySelector('video').poster === GIF,
                gap: frame.getBoundingClientRect().bottom
                     - frame.querySelector('.job-tap').getBoundingClientRect().bottom}; }""")
    # The video's own controls along its foot are left uncovered.
    assert found == {"controls": True, "current": True, "label": "@video.1", "mark": "none",
                     "poster": True, "gap": 48}

    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function("$('.job-out video').paused")
    settle(page, 400)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function("!$('.job-out video').paused")
    assert len(page.evaluate("asked")) == 2, "asked for once"


def test_a_tap_on_a_video_makes_its_run_the_cards_as_a_pictures_does(page):
    with_a_video(page, played=False)
    page.evaluate("forgeAssistant.plus.setGalleryHeight(200)")
    shown(page, ["j5", "j6"], {one: job(id=one, call=one, seq=at, outputs=[
        {"kind": "video", "number": at, "url": OUT.format(one)}]) for at, one in ((1, "j5"), (2, "j6"))})
    for one in ("j5", "j6", "j5"):
        tap_run(page, one)
        assert page.evaluate("$$('.strip-item.current').map((tile) => tile.dataset.run)") == [one]


def test_only_the_videos_near_the_view_ask_for_their_first_frame(page):
    page.evaluate("() => { window.asked = []; fake.picture = (address) => { asked.push(address); "
                  "return Promise.resolve(GIF); }; }")
    ids = [f"v{at}" for at in range(16)]
    shown(page, ids, {one: job(id=one, call=one, seq=at + 1, outputs=[
        {"kind": "video", "number": at + 1, "url": OUT.format(one)}]) for at, one in enumerate(ids)})
    settle(page, 400)
    asked = page.evaluate("asked")
    assert 0 < len(asked) < 16 and all("small=1" in one for one in asked)


def test_a_second_tap_while_a_video_comes_takes_the_first_back(page):
    with_a_video(page, played=False)
    page.evaluate("() => { fake.picture = () => new Promise((done) => { window.come = done; }); }")
    spot = centre_of(page, ".job-tap")
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function("$('.job-out').dataset.playing === 'loading'")
    settle(page, 400)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function("$('.job-out').dataset.playing === 'false'")
    page.evaluate("come(window.clip)")
    page.wait_for_function("$('.job-out video').readyState >= 2")
    assert page.evaluate("$('.job-out video').paused") is True


def test_full_screen_from_a_first_frame_fetches_the_video_and_plays_it_there_alone(page):
    with_a_video(page, played=False)
    spot = centre_of(page, ".job-tap")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && !!{VIEWER}.shadowRoot.querySelector('video.media[src]')")
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    assert page.evaluate("asked").count(OUT.format("j2")) == 1
    assert page.evaluate("!!$('.job-out video')") is False


def test_a_video_with_no_first_frame_still_plays_and_one_that_is_gone_says_so(page):
    with_a_video(page, played=False)
    page.evaluate("""() => { fake.picture = (address) => address.indexOf('small=1') !== -1
        ? Promise.reject(new Error('404')) : (address.indexOf('/j4/') !== -1
            ? Promise.reject(new Error('404')) : Promise.resolve(window.clip)); }""")
    for one, ends in (("j3", "!!$('.job-out video[src]') && !$('.job-out video').paused"),
                      ("j4", "!!$('.job-out.missing')")):
        shown(page, [one], {one: job(id=one, call=one, seq=3, outputs=[
            {"kind": "video", "number": 2, "url": OUT.format(one)}])})
        page.wait_for_function("!!$('.job-out.video.unseen')")
        assert page.evaluate("getComputedStyle($('.job-play')).display") == "flex"
        spot = centre_of(page, ".job-tap")
        if one == "j3":
            double_tap(page, spot["x"], spot["y"])
            page.wait_for_function(f"!!{VIEWER} && !!{VIEWER}.shadowRoot.querySelector('video.media[src]')")
            page.keyboard.press("Escape")
            page.wait_for_function(f"!{VIEWER}")
            settle(page, 400)
        page.mouse.click(spot["x"], spot["y"])
        page.wait_for_function(ends)
    assert page.evaluate("$('.job-out.missing').textContent") == "Video unavailable"


def test_a_video_is_played_by_the_keyboard_and_saved_whole(page):
    with_a_video(page, played=False)
    page.evaluate("""() => { window.saved = []; const own = HTMLAnchorElement.prototype.click;
        HTMLAnchorElement.prototype.click = function () { if (this.download) saved.push([this.href, this.download]);
            else own.call(this); }; }""")
    page.evaluate("$('.job-save[data-save=\"left\"]').click()")
    page.wait_for_function("saved.length === 1")
    assert page.evaluate("[saved[0][0] === window.clip, saved[0][1]]") == [True, "krea.cat-j2-1.webm"]
    assert page.evaluate("!!$('.job-out video')") is False
    page.evaluate("$('.job-tap').focus()")
    page.keyboard.press("Enter")
    page.wait_for_function("!!$('.job-out video[src]') && !$('.job-out video').paused")


def test_a_double_tap_shows_a_video_full_screen_playing_and_a_tap_pauses_it(page):
    with_a_video(page)
    spot = centre_of(page, ".job-tap")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && !document.fullscreenElement")
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    # The card's waits while it plays here.
    assert page.evaluate("$('.job-out video').paused") is True
    assert in_view(page, "[...root.querySelectorAll('.bar > *')].map((n) => n.className)") == [
        "play", "time", "scrub", "sound"]
    x, y = viewer_centre(page)
    page.mouse.click(x, y)
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').paused")
    assert in_view(page, "root.querySelector('.play').getAttribute('aria-label')") == "Play"
    page.mouse.click(x, y)
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    double_tap(page, x, y)
    page.wait_for_function(f"!{VIEWER} && !document.fullscreenElement")


def test_the_controls_show_and_hide_over_the_video_and_the_choice_is_kept(page):
    with_a_video(page)
    spot = centre_of(page, ".job-tap")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    assert in_view(page, "[root.querySelector('.viewer').dataset.bar, root.querySelector('.toggle').textContent]") == [
        "shown", "Hide controls"]
    in_view(page, "root.querySelector('.toggle').click()")
    found = in_view(page, """({bar: root.querySelector('.viewer').dataset.bar,
        shown: getComputedStyle(root.querySelector('.bar')).display,
        label: root.querySelector('.toggle').textContent})""")
    assert found == {"bar": "hidden", "shown": "none", "label": "Show controls"}
    assert page.evaluate("localStorage.getItem('forge-assistant:/:plus-viewer-bar')") == "hidden"
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER}")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    # Opened again as the reader left it.
    assert in_view(page, "root.querySelector('.viewer').dataset.bar") == "hidden"


def test_the_scrubber_seeks_near_while_held_and_exactly_where_let_go(page):
    with_a_video(page)
    spot = centre_of(page, ".job-tap")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    # A video of a known length, and a browser with fastSeek (Firefox has one,
    # Chromium has none): what each press asks of it, kept.
    in_view(page, """(() => { const media = root.querySelector('.media'); media.pause();
        let at = 0; window.sought = [];
        Object.defineProperty(media, 'duration', {configurable: true, get: () => 8});
        Object.defineProperty(media, 'currentTime', {configurable: true, get: () => at,
            set: (value) => { at = value; window.sought.push(['exact', value]); }});
        media.fastSeek = (value) => { at = value; window.sought.push(['near', value]); };
        const scrub = root.querySelector('.scrub');
        scrub.value = '250'; scrub.dispatchEvent(new Event('input'));
        scrub.value = '500'; scrub.dispatchEvent(new Event('input'));
        scrub.dispatchEvent(new Event('change')); return true; })()""")
    assert page.evaluate("window.sought") == [["near", 2], ["near", 4], ["exact", 4]]
    assert in_view(page, "root.querySelector('.time').textContent") == "0:04 / 0:08"
    # And the keys: Shift with the arrows five seconds, held to the video's length
    # (2026-12-11: the arrows alone move to the next or the one before).
    page.keyboard.press("Shift+ArrowRight")
    page.keyboard.press("Shift+ArrowLeft")
    page.keyboard.press("Shift+ArrowLeft")
    assert page.evaluate("window.sought.slice(3)") == [["exact", 8], ["exact", 3], ["exact", 0]]


SEEKS = """() => { const own = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'currentTime');
    window.seeks = [];
    Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', {configurable: true,
        get() { return own.get.call(this); },
        set(value) { window.seeks.push([this.className || 'card', Math.round(value * 10) / 10]);
                     own.set.call(this, value); }});
    const card = $('.job-out video');
    Object.defineProperty(card, 'currentTime', {configurable: true, get: () => 0.7,
        set(value) { window.seeks.push(['card', Math.round(value * 10) / 10]); }}); }"""


def test_the_view_goes_on_from_where_the_cards_video_was_and_hands_its_place_back(page):
    with_a_video(page)
    page.evaluate("() => { const video = $('.job-out video'); video.muted = true; return video.play(); }")
    page.wait_for_function("!$('.job-out video').paused")
    page.evaluate(SEEKS)
    spot = centre_of(page, ".job-tap")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && !{VIEWER}.shadowRoot.querySelector('.media').paused")
    # The card's waits while the view plays, from where the card's was.
    assert page.evaluate("$('.job-out video').paused") is True
    assert page.evaluate("seeks")[0] == ["media", 0.7]
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER}")
    assert page.evaluate("seeks.filter((seek) => seek[0] === 'card').length") == 1


def test_a_second_view_takes_the_place_of_the_first(page):
    shown(page, ["j1", "j2"], {"j1": run("j1", 1), "j2": run("j2", 1, call="j2")},
          '<macro name="krea.cat">A cat</macro><macro name="krea.cat">A dog</macro>')
    page.wait_for_function("$$('.strip-item .job-out img[src]').length === 2")
    page.evaluate("""() => { const pictures = $$('.strip-item .job-out img');
        forgeAssistant.plus.fullScreen(pictures[0]); forgeAssistant.plus.fullScreen(pictures[1]); }""")
    settle(page, 100)
    assert page.evaluate("document.querySelectorAll('.mc-plus-viewer').length") == 1

