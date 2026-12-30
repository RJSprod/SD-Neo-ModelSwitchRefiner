"""Conversation+'s Gallery: every picture and video of the character's threads (docs/28 §31).

The user, 2026-12-11: "a media gallery view for all the media grouped by its thread.
Gallery could be a button right next to new thread and macros ... a controller that
lets me see the number of images or video thumbs per row, just as the clipboard view
does. And I should see stills with some sort of indicator that it's a video ... if I
tap on one, I should see the video start playing. Otherwise, it's the first frame. And
then I can go into full view from those. And the full view lets me swipe left and right
and have the same playback controls as other video content I had. And the ability to
get out of that full view."

The room is drawn as ``test_plus_page`` draws it, with the real pop-over and the real
stylesheet; the Gallery's route is answered as ``mc_plus_api.gallery`` answers it, and
a video's file is a short WebM the page records itself (``test_plus_versions_page``'s).
"""
from __future__ import annotations

from pathlib import Path

from test_plus_page import browser, page, settle  # noqa: F401
from test_plus_versions_page import CLIP, VIEWER, centre_of, double_tap, viewer_centre

ROOT = Path(__file__).resolve().parent.parent
STYLE = (ROOT / "style.css").read_text(encoding="utf-8")

OUT = "/model-chain/conversation/v2/plus/output/{}/1"
MEDIA = "/model-chain/conversation/v2/media/{}?first=1"


def picture(name, job, label="Krea 2 · New picture"):
    # A macro's picture: its tile is its small copy, and full view asks for it whole.
    url = OUT.format(job)
    return {"kind": "image", "number": int(name.split(".")[1]), "name": name, "label": label,
            "url": url, "tile": url + "?small=1", "playable": False, "thumb": url + "?small=1",
            "made": True}


def video(name, job, label="LTX 2.3 · New video"):
    url = OUT.format(job)
    return {"kind": "video", "number": int(name.split(".")[1]), "name": name, "label": label,
            "url": url, "tile": url + "?small=1", "playable": True, "thumb": url + "?small=1", "made": True}


def clip(name, key):
    first = MEDIA.format(key)
    return {"kind": "video", "number": int(name.split(".")[1]), "name": name, "label": "Your video",
            "url": first, "tile": first, "playable": False, "thumb": first, "made": False}


# Newest thread first, and each thread's oldest first: as the route answers.
GROUPS = [
    {"thread_id": "t1", "title": "Cats", "updated": 2.0,
     "items": [picture("image.1", "j1"), video("video.1", "j2"), picture("image.2", "j3")]},
    {"thread_id": "t3", "title": "", "updated": 1.0,
     "items": [clip("video.1", "k1"), picture("image.1", "j7")]},
]
ORDER = [OUT.format("j1"), OUT.format("j2"), OUT.format("j3"), MEDIA.format("k1"), OUT.format("j7")]

LAYER = "document.querySelector('.mc-sheet-layer[data-sheet=\"plus-gallery\"]')"
TILES = "[...document.querySelectorAll('.mc-plus-gallery-tile')]"


def serve_gallery(page, groups=GROUPS):
    """The route's answer, or ``window.galleryFails``'s refusal; a video's file is the
    recorded clip, and anything else a picture."""
    page.add_style_tag(content=STYLE)
    page.add_script_tag(content=CLIP)
    page.evaluate("makeClip(1500)")
    page.evaluate("""(groups) => {
        const serve = window.serve;
        window.serve = (m, p, b) => p.indexOf("/plus/gallery") === 0
            ? (window.galleryFails ? new Error(window.galleryFails) : {ok: true, groups}) : serve(m, p, b);
        fake.picture = (address) => { calls.push(["picture", address]);
            return Promise.resolve(address.indexOf("/output/j2/") !== -1 && address.indexOf("small") === -1
                ? window.clip : window.GIF); };
    }""", groups)


def gallery(page):
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("$('.more-menu .gallery').click()")
    page.wait_for_function(f"!!{LAYER}")
    settle(page, 150)


def tile(page, index):
    """A tile's centre, scrolled into view first."""
    page.evaluate(f"{TILES}[{index}].scrollIntoView({{block: 'center'}})")
    settle(page, 60)
    return page.evaluate(f"""() => {{ const box = {TILES}[{index}].getBoundingClientRect();
        return {{x: box.left + box.width / 2, y: box.top + box.height / 2}}; }}""")


def in_view(page, expression):
    return page.evaluate(f"(() => {{ const root = {VIEWER}.shadowRoot; return {expression}; }})()")


def shown_url(page):
    return in_view(page, "root.querySelector('.media').getAttribute('src')")


def test_gallery_is_beside_macros_and_learn(page):
    serve_gallery(page)
    page.evaluate("openPlus()")
    settle(page)
    found = page.evaluate("""() => ({head: $$('.more-menu button').filter((node) => !node.classList.contains('branches'))
            .map((node) => node.textContent),
        title: $('.more-menu .gallery').title})""")
    # Branches is there only while the thread has some (test_plus_branches_page.py).
    assert found["head"] == ["Gallery", "Macros…", "Learn", ""]
    assert "a thread at a time" in found["title"]


def test_the_gallery_shows_each_threads_pictures_and_videos_a_thread_at_a_time(page):
    serve_gallery(page)
    gallery(page)
    found = page.evaluate(f"""() => ({{
        title: {LAYER}.querySelector('.mc-sheet-title').textContent,
        groups: [...document.querySelectorAll('.mc-plus-gallery-group')].map((group) => ({{
            title: group.querySelector('.mc-plus-gallery-title').textContent,
            count: group.querySelector('.mc-plus-gallery-count').textContent,
            open: group.querySelector('.mc-plus-gallery-open').textContent,
            tiles: [...group.querySelectorAll('.mc-plus-gallery-tile')].map((tile) => [
                tile.dataset.kind, tile.dataset.name,
                (tile.querySelector('.mc-plus-gallery-mark') || {{}}).textContent || ''])}})),
        asked: requests('GET', '/plus/gallery').map((call) => call[2])}})""")
    assert found["title"] == "Gallery"
    # The conversation on screen; what else there is, is named in its answer.
    assert found["asked"] == ["/plus/gallery?character=Ada&thread=t1"]
    assert found["groups"] == [
        {"title": "Cats", "count": "2 pictures, 1 video", "open": "Open thread",
         "tiles": [["image", "image.1", ""], ["video", "video.1", "▶"], ["image", "image.2", ""]]},
        # A clip of yours is kept for the model as frames no browser plays: its first frame.
        {"title": "Untitled thread", "count": "1 picture, 1 video", "open": "Open thread",
         "tiles": [["clip", "video.1", "Clip"], ["image", "image.1", ""]]},
    ]
    # Each tile shows its small copy -- a video's first frame -- and no file is played.
    page.wait_for_function(f"{TILES}.every((tile) => tile.querySelector('img').getAttribute('src'))")
    asked = page.evaluate("calls.filter((call) => call[0] === 'picture').map((call) => call[1])")
    assert OUT.format("j2") + "?small=1" in asked
    assert OUT.format("j2") not in asked
    assert page.evaluate("document.querySelectorAll('.mc-plus-gallery-tile video').length") == 0


def test_per_row_is_the_clipboards_control_kept_by_this_browser(page):
    serve_gallery(page)
    gallery(page)
    columns = """() => getComputedStyle(document.querySelector('.mc-plus-gallery-grid'))
        .gridTemplateColumns.split(' ').length"""
    assert page.evaluate("document.querySelector('.mc-plus-gallery-range').value") == "4"
    assert page.evaluate(columns) == 4
    page.evaluate("""() => { const range = document.querySelector('.mc-plus-gallery-range');
        range.value = '2'; range.dispatchEvent(new Event('input', {bubbles: true})); }""")
    assert page.evaluate(columns) == 2
    assert page.evaluate("document.querySelector('.mc-plus-gallery-value').textContent") == "2"
    assert page.evaluate("localStorage.getItem('forge-assistant:/:plus-gallery-per-row')") == "2"
    # As the tiles are as wide as a column, square.
    sizes = page.evaluate(f"""() => {TILES}.slice(0, 2).map((tile) => {{
        const box = tile.getBoundingClientRect(); return [Math.round(box.width), Math.round(box.height)]; }})""")
    assert sizes[0][0] == sizes[0][1] and sizes[0][0] > 200
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    page.wait_for_function(f"!{LAYER}")
    gallery(page)
    assert page.evaluate("document.querySelector('.mc-plus-gallery-range').value") == "2"
    assert page.evaluate(columns) == 2
    # A number kept out of the control's range is held to it.
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    page.wait_for_function(f"!{LAYER}")
    page.evaluate("localStorage.setItem('forge-assistant:/:plus-gallery-per-row', '40')")
    gallery(page)
    assert page.evaluate("document.querySelector('.mc-plus-gallery-range').value") == "10"
    assert page.evaluate(columns) == 10


def test_gallery_pressed_again_while_it_is_open_opens_no_second(page):
    serve_gallery(page)
    gallery(page)
    page.evaluate("$('.more-menu .gallery').click()")
    settle(page, 100)
    assert page.evaluate("document.querySelectorAll('.mc-sheet-layer[data-sheet=\"plus-gallery\"]').length") == 1
    assert page.evaluate("requests('GET', '/plus/gallery').length") == 1


def test_a_tap_plays_a_video_in_its_tile_and_another_pauses_it(page):
    serve_gallery(page)
    gallery(page)
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{TILES}[1].querySelector('video') && !{TILES}[1].querySelector('video').paused")
    found = page.evaluate(f"""() => {{ const tile = {TILES}[1]; const video = tile.querySelector('video');
        return {{src: video.getAttribute('src') === window.clip, playing: tile.dataset.playing,
                mark: getComputedStyle(tile.querySelector('.mc-plus-gallery-mark')).display,
                poster: video.poster === window.GIF}}; }}""")
    # Its file, playing in its tile from its first frame, the ▶ put away while it plays.
    assert found == {"src": True, "playing": "true", "mark": "none", "poster": True}
    assert page.evaluate(VIEWER) is None
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"{TILES}[1].querySelector('video').paused")
    assert page.evaluate(f"{TILES}[1].dataset.playing") == "false"
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!{TILES}[1].querySelector('video').paused")
    # Its file was asked for once.
    asked = page.evaluate("(url) => calls.filter((call) => call[0] === 'picture' && call[1] === url)",
                          OUT.format("j2"))
    assert len(asked) == 1


def test_a_video_the_browser_will_not_play_with_sound_plays_without(page):
    serve_gallery(page)
    page.evaluate("""() => { const own = HTMLMediaElement.prototype.play;
        HTMLMediaElement.prototype.play = function () {
            if (!this.muted) return Promise.reject(new DOMException('Not now', 'NotAllowedError'));
            return own.call(this); }; }""")
    gallery(page)
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{TILES}[1].querySelector('video') && !{TILES}[1].querySelector('video').paused")
    assert page.evaluate(f"{TILES}[1].querySelector('video').muted") is True


def test_a_second_tap_while_its_file_comes_takes_the_first_back(page):
    serve_gallery(page)
    page.evaluate("""() => { const own = fake.picture;
        fake.picture = (address) => address.indexOf('/output/j2/') !== -1 && address.indexOf('small') === -1
            ? new Promise((resolve) => { calls.push(['picture', address]); window.release = () => resolve(window.clip); })
            : own(address); }""")
    gallery(page)
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"{TILES}[1].dataset.playing === 'loading'")
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"{TILES}[1].dataset.playing === 'false'")
    page.evaluate("window.release()")
    page.wait_for_function(f"{TILES}[1].querySelector('video').getAttribute('src') === window.clip")
    settle(page, 300)
    assert page.evaluate(f"{TILES}[1].querySelector('video').paused") is True


def test_a_video_asked_for_and_then_shown_full_screen_never_plays_behind_it(page):
    serve_gallery(page)
    page.evaluate("""() => { const own = fake.picture; window.releases = [];
        fake.picture = (address) => address.indexOf('/output/j2/') !== -1 && address.indexOf('small') === -1
            ? new Promise((resolve) => { calls.push(['picture', address]); window.releases.push(() => resolve(window.clip)); })
            : own(address); }""")
    gallery(page)
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"{TILES}[1].dataset.playing === 'loading'")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    # Its first frame is no video's address: nothing is shown until its file is here.
    assert page.evaluate(f"{VIEWER}.shadowRoot.querySelector('video.media').getAttribute('src')") is None
    page.evaluate("window.releases.forEach((release) => release())")
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    settle(page, 300)
    # The view's alone plays: the tile's has its file, and waits.
    assert page.evaluate(f"{TILES}[1].querySelector('video').getAttribute('src') === window.clip") is True
    assert page.evaluate(f"{TILES}[1].querySelector('video').paused") is True


def test_a_tile_whose_file_cannot_be_had_says_so(page):
    serve_gallery(page)
    page.evaluate("""() => { const own = fake.picture;
        fake.picture = (address) => address.indexOf('/output/j3/') !== -1
                                    || (address.indexOf('/output/j2/') !== -1 && address.indexOf('small') === -1)
            ? Promise.reject(new Error('gone')) : own(address); }""")
    gallery(page)
    page.wait_for_function(f"{TILES}[2].classList.contains('missing')")
    assert page.evaluate(f"{TILES}[1].classList.contains('missing')") is False
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"{TILES}[1].classList.contains('missing')")
    assert page.evaluate(f"{TILES}[1].dataset.playing") == "failed"
    assert page.evaluate(f"getComputedStyle({TILES}[2], '::after').content") == '"Unavailable"'


def test_a_tap_on_a_picture_shows_it_full_screen_and_the_view_moves_through_the_whole_gallery(page):
    serve_gallery(page)
    gallery(page)
    spot = tile(page, 0)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    found = in_view(page, """({kind: root.querySelector('.viewer').dataset.kind,
        count: root.querySelector('.count').textContent,
        back: root.querySelector('.move.back').disabled, next: root.querySelector('.move.next').disabled})""")
    assert found == {"kind": "image", "count": "1 of 5", "back": True, "next": False}
    # → the next: the video, fetched whole and playing, with the bar every video has.
    page.keyboard.press("ArrowRight")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').getAttribute('src') === window.clip")
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    assert in_view(page, "[root.querySelector('.viewer').dataset.kind, root.querySelector('.count').textContent]") == [
        "video", "2 of 5"]
    assert in_view(page, "[...root.querySelectorAll('.bar > *')].map((n) => n.className)") == [
        "play", "time", "scrub", "sound"]
    # › and the swipe, past one thread into the next.
    in_view(page, "root.querySelector('.move.next').click()")
    in_view(page, "root.querySelector('.move.next').click()")
    settle(page, 80)
    # A clip of yours, shown as its first frame: a picture, not a video no browser plays.
    assert in_view(page, "[root.querySelector('.viewer').dataset.kind, root.querySelector('.count').textContent]") == [
        "image", "4 of 5"]
    x, y = viewer_centre(page)
    page.mouse.move(x + 120, y)
    page.mouse.down()
    page.mouse.move(x - 40, y, steps=6)
    page.mouse.up()
    settle(page, 80)
    assert in_view(page, "root.querySelector('.count').textContent") == "5 of 5"
    assert in_view(page, "root.querySelector('.move.next').disabled") is True
    # Every one of the Gallery was asked for whole, in its order.
    asked = page.evaluate("calls.filter((call) => call[0] === 'picture').map((call) => call[1])")
    assert [url for url in ORDER if url in asked] == ORDER
    page.keyboard.press("ArrowLeft")
    settle(page, 80)
    assert in_view(page, "root.querySelector('.count').textContent") == "4 of 5"


def test_a_double_tap_on_a_video_shows_it_full_screen_playing(page):
    serve_gallery(page)
    gallery(page)
    spot = tile(page, 1)
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && {VIEWER}.shadowRoot.querySelector('.media').tagName === 'VIDEO'")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').getAttribute('src') === window.clip")
    page.wait_for_function(f"!{VIEWER}.shadowRoot.querySelector('.media').paused")
    assert in_view(page, "root.querySelector('.count').textContent") == "2 of 5"
    # A tap pauses it, as on a card's.
    x, y = viewer_centre(page)
    page.mouse.click(x, y)
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').paused")


def test_a_video_played_in_its_tile_goes_on_full_screen_and_waits_in_its_tile(page):
    serve_gallery(page)
    gallery(page)
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{TILES}[1].querySelector('video') && !{TILES}[1].querySelector('video').paused")
    page.evaluate(f"""() => {{ const video = {TILES}[1].querySelector('video'); video.pause();
        video.currentTime = 0.8; window.seeks = [];
        const own = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'currentTime');
        Object.defineProperty(HTMLMediaElement.prototype, 'currentTime', {{configurable: true,
            get() {{ return own.get.call(this); }},
            set(value) {{ window.seeks.push([this.className, Math.round(value * 10) / 10]); own.set.call(this, value); }}}});
    }}""")
    page.wait_for_function(f"{TILES}[1].querySelector('video').paused")
    double_tap(page, spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER} && !{VIEWER}.shadowRoot.querySelector('.media').paused")
    assert page.evaluate(f"{TILES}[1].querySelector('video').paused") is True
    assert shown_url(page) == page.evaluate("window.clip")
    # From where its tile's was.
    assert ["media", 0.8] in page.evaluate("window.seeks")


def test_escape_leaves_the_full_view_and_the_gallery_stays_open_under_it(page):
    serve_gallery(page)
    gallery(page)
    spot = tile(page, 0)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{VIEWER} && !document.fullscreenElement")
    settle(page, 100)
    # The Gallery is where it was; a second Escape puts it away.
    assert page.evaluate(f"!!{LAYER}") is True
    page.keyboard.press("Escape")
    page.wait_for_function(f"!{LAYER}")


def zone(page, name):
    """The middle of one of the full view's zones over a picture (docs/28 §91.5)."""
    return in_view(page, f"""(() => {{ const r = root.querySelector('.z-{name}').getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }})()""")


def test_a_double_tap_leaves_the_full_view_too(page):
    """Over a picture a tap is its zone's at once, never the first of a double tap, and
    ✕ Back in the top middle leaves (2026-12-21: "the middle top row should return to
    conversation view"); over a video a double tap still leaves (docs/28 §91.5). The
    Gallery stays under it either way."""
    serve_gallery(page)
    gallery(page)
    spot = tile(page, 2)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    back = zone(page, "tm")
    page.mouse.click(back["x"], back["y"])
    page.wait_for_function(f"!{VIEWER}")
    assert page.evaluate(f"!!{LAYER}") is True
    # The video before it, full screen: a double tap.
    spot = tile(page, 2)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{VIEWER}")
    page.keyboard.press("ArrowLeft")
    page.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.viewer').dataset.kind === 'video'")
    x, y = viewer_centre(page)
    double_tap(page, x, y)
    page.wait_for_function(f"!{VIEWER}")
    assert page.evaluate(f"!!{LAYER}") is True


def test_open_thread_goes_to_its_thread_in_the_room(page):
    serve_gallery(page)
    gallery(page)
    page.evaluate("document.querySelectorAll('.mc-plus-gallery-open')[1].click()")
    page.wait_for_function(f"!{LAYER}")
    assert page.evaluate("calls.filter((call) => call[0] === 'select')") == [["select", "Ada", "t3"]]


def test_a_gallery_with_nothing_in_it_says_so(page):
    serve_gallery(page, groups=[])
    gallery(page)
    found = page.evaluate(f"{LAYER}.querySelector('.mc-plus-gallery').textContent")
    assert found.startswith("No pictures or videos yet.")
    assert page.evaluate(f"{TILES}.length") == 0


def test_a_gallery_that_cannot_be_read_says_why(page):
    serve_gallery(page)
    page.evaluate("window.galleryFails = 'The gallery route went away.'")
    gallery(page)
    found = page.evaluate(f"""() => ({{said: {LAYER}.querySelector('.mc-sheet-message').textContent,
        loading: {LAYER}.querySelector('.mc-plus-gallery').textContent}})""")
    assert "The gallery route went away." in found["said"]
    assert found["loading"] == "Try again"


def test_a_gallery_put_away_before_its_answer_says_nothing_of_it(page):
    serve_gallery(page)
    page.evaluate("""() => { const own = fake.request.bind(fake);
        fake.request = (path, options) => path.indexOf('/plus/gallery') === 0
            ? new Promise((resolve, reject) => { window.fail = () => reject(new Error('Gone away.')); })
            : own(path, options); }""")
    gallery(page)
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    page.wait_for_function(f"!{LAYER}")
    page.evaluate("window.fail()")
    settle(page, 100)
    assert page.evaluate("calls.filter((call) => call[0] === 'logged')") == []


def test_without_a_character_the_gallery_says_whom_first(page):
    serve_gallery(page)
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("fake.view.selection = {character: '', thread: '', epoch: 'e0'}; fake.announce()")
    settle(page)
    page.evaluate("forgeAssistant.plus.openGallery(forgeAssistant.plus.current())")
    settle(page, 100)
    assert page.evaluate(f"!!{LAYER}") is False
    assert page.evaluate("$('.status .line').textContent") == (
        "Choose who you are talking to in LLM Studio's Conversation first.")
    assert page.evaluate("requests('GET', '/plus/gallery').length") == 0


def test_a_modal_under_the_sheets_leaves_their_keys_to_them(page):
    """The pop-over's Escape is the full view's alone while the full view is over it;
    a modal under the sheets -- the Forge Assistant's panel on a phone -- leaves it to
    the sheet, as before."""
    serve_gallery(page)
    gallery(page)
    page.evaluate("""() => { const low = document.createElement('div'); low.setAttribute('aria-modal', 'true');
        low.style.cssText = 'position: fixed; z-index: 5; left: 0; top: 0;';
        const inside = document.createElement('button'); low.appendChild(inside); document.body.appendChild(low);
        inside.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape', bubbles: true, composed: true})); }""")
    page.wait_for_function(f"!{LAYER}")


PLAY_STUB = """(refusal) => {
    // Each play() a tile's video is asked for, and whether it was muted then; the
    // first answered with ``refusal``, as the browser answers it, and the rest played.
    const own = HTMLMediaElement.prototype.play;
    window.plays = [];
    HTMLMediaElement.prototype.play = function () {
        window.plays.push(this.muted);
        if (window.plays.length === 1) {
            return Promise.reject(new DOMException('refused', refusal));
        }
        return own.call(this);
    };
}"""


def test_a_play_cut_short_by_a_pause_stays_paused(page):
    """A tap that pauses a video while its play is still on its way is not answered by a
    play: the browser cuts that play short with an AbortError, which is not its refusal
    of sound (the race behind a tile that played again, muted, after it was paused)."""
    serve_gallery(page)
    gallery(page)
    page.evaluate(PLAY_STUB, "AbortError")
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"!!{TILES}[1].querySelector('video') && window.plays.length > 0")
    settle(page, 300)
    assert page.evaluate("window.plays") == [False]
    assert page.evaluate(f"{TILES}[1].querySelector('video').muted") is False


def test_a_video_the_browser_will_not_play_with_sound_plays_muted(page):
    serve_gallery(page)
    gallery(page)
    page.evaluate(PLAY_STUB, "NotAllowedError")
    spot = tile(page, 1)
    page.mouse.click(spot["x"], spot["y"])
    page.wait_for_function(f"window.plays.length > 1 && !{TILES}[1].querySelector('video').paused")
    assert page.evaluate("window.plays") == [False, True]
    assert page.evaluate(f"{TILES}[1].querySelector('video').muted") is True


def test_go_to_message_puts_the_gallery_away_and_goes_to_the_branch_that_made_it(page):
    groups = [dict(GROUPS[0], items=[
        dict(picture("image.1", "j1"), thread="t1", index=1, version=0),
        dict(picture("image.2", "j3"), thread="t8", index=1, version=0)])]
    serve_gallery(page, groups)
    gallery(page)
    at = tile(page, 1)
    page.mouse.click(at["x"], at["y"])
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 450)
    assert in_view(page, "root.querySelector('.goto').hidden") is False
    page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.goto').click()")
    settle(page, 300)
    assert page.evaluate(VIEWER) is None and page.evaluate(LAYER) is None
    assert page.evaluate("calls.filter((c) => c[0] === 'select').pop()") == ["select", "Ada", "t8"]
