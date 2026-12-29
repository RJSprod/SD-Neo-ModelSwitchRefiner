"""Conversation+: a hold in the Gallery's full view attaches what it shows, and only one
video plays at a time, in Chromium.

2026-12-13: "When i am looking at image / video full screen in the conversations+
gallery, i need a way of attaching that to my message. So lets make right click / long
press touch screen / etc the trigger to attach that media quickly. Also, please ensure
only one video can play in the conversation view at a time. If i try to play one while
one is playing, the other stops. Not pause, but stop so it has to start over."

The room and its Gallery as ``test_plus_gallery_page`` draws them; the draft's
attachments as ``test_plus_attach_page`` keeps them; a video's file is the clip the page
records itself (``test_plus_versions_page``).
"""

from __future__ import annotations

from test_plus_attach_page import hold, room  # noqa: F401
from test_plus_gallery_page import OUT, clip, gallery, picture, serve_gallery, tile, video
from test_plus_page import browser, job, page, settle  # noqa: F401
from test_plus_versions_page import ONE_IN_VIEW, VIEWER, shown

# The room is on t1, Cats; t3 is another of the character's threads.
GROUPS = [
    {"thread_id": "t1", "title": "Cats", "updated": 2.0,
     "items": [picture("image.1", "j1"), video("video.1", "j2"), picture("image.2", "j3")]},
    {"thread_id": "t3", "title": "", "updated": 1.0,
     "items": [clip("video.1", "k1"), picture("image.1", "j7"), video("video.2", "j9")]},
]

# A video's whole file is the recorded clip; every other file, and every small copy, a picture.
VIDEOS = """(names) => { fake.picture = (address) => { calls.push(["picture", address]);
    return Promise.resolve(address.indexOf("small") === -1 && names.some((name) =>
        address.indexOf("/output/" + name + "/") !== -1) ? window.clip : window.GIF); }; }"""

SHOWN = f"""() => {{ const root = {VIEWER} && {VIEWER}.shadowRoot;
    const toast = root && root.querySelector('.toast');
    return {{open: !!forgeAssistant.plus.viewing() && !forgeAssistant.plus.viewing().closed,
             toast: toast && !toast.hidden ? toast.textContent : '',
             ringed: !root ? null : (root.querySelector('.ring.off') ? 'off'
                 : (root.querySelector('.ring') ? 'on' : ''))}}; }}"""


def full_view(page, index):
    """The Gallery's tile ``index`` full screen: a picture's or a clip's by a tap."""
    at = tile(page, index)
    page.mouse.click(at["x"], at["y"])
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 200)


def hold_the_view(page):
    box = page.evaluate(f"""() => {{ const r = {VIEWER}.shadowRoot.querySelector('.tap').getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}""")
    hold(page, None, at=box)


def opened(page):
    serve_gallery(page, GROUPS)
    page.evaluate(VIDEOS, ["j2", "j9"])
    gallery(page)


def test_one_of_this_threads_is_attached_by_its_number_and_a_second_hold_takes_it_off(room):
    opened(room)
    full_view(room, 0)
    hold_the_view(room)

    assert room.evaluate(SHOWN) == {"open": True, "toast": "@image.1 is attached to your next message",
                                    "ringed": "on"}
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 1}]

    hold_the_view(room)
    assert room.evaluate("attachedAll()") == []
    assert room.evaluate(SHOWN) == {"open": True, "toast": "@image.1 is no longer attached", "ringed": "off"}


def test_another_threads_picture_and_clip_are_attached_by_reference_to_that_thread(room):
    # 2026-12-14: "it should be stored on my host machine, So it should be recallable by
    # any thread that needs that content": its number and its thread, never a second
    # upload of its file.
    room.evaluate("""() => { forgeAssistant.shell.pickFiles = () => { calls.push(["picked"]); }; }""")
    opened(room)
    full_view(room, 4)
    hold_the_view(room)
    settle(room, 100)

    assert room.evaluate(SHOWN) == {"open": True, "toast": "This picture is attached to your next message",
                                    "ringed": "on"}
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 1, "thread": "t3"}]

    hold_the_view(room)
    assert room.evaluate("attachedAll()") == []
    assert room.evaluate(SHOWN)["toast"] == "This picture is no longer attached"

    # The clip before it: attached the same way, its frames the server's own.
    room.keyboard.press("ArrowLeft")
    settle(room, 200)
    hold_the_view(room)
    assert room.evaluate(SHOWN)["toast"] == "This video is attached to your next message"
    assert room.evaluate("attachedAll()") == [{"kind": "video", "number": 1, "thread": "t3"}]
    assert room.evaluate("calls.filter((call) => call[0] === 'picked')") == []


def test_another_threads_video_is_attached_by_reference_and_the_view_stays(room):
    room.evaluate("""() => { forgeAssistant.shell.pickFiles = () => { calls.push(["picked"]); }; }""")
    opened(room)
    full_view(room, 4)
    room.keyboard.press("ArrowRight")
    room.wait_for_function(f"!!{VIEWER}.shadowRoot.querySelector('video.media')")
    hold_the_view(room)
    settle(room, 100)

    assert room.evaluate("attachedAll()") == [{"kind": "video", "number": 2, "thread": "t3"}]
    assert room.evaluate(SHOWN)["open"] is True
    assert room.evaluate("calls.filter((call) => call[0] === 'picked')") == []


# -- one video at a time --------------------------------------------------------------- #

def a_video(identifier, number):
    return job(id=identifier, call=identifier, seq=2, outputs=[
        {"kind": "video", "number": number, "type": "webm", "width": 160, "height": 120,
         "url": OUT.format(identifier)}])


PLAYING = "(videos) => videos.map((one) => [one.paused, Math.round(one.currentTime * 100) / 100])"

# The reply's videos as its gallery shows them (docs/28 §91.4): the card's own `.job-media`
# under it is always hidden, its copy of the selected run's video never played.
VIDEOS_SHOWN = "$$('.job-out video').filter((one) => one.getClientRects().length > 0)"


def start(page, index):
    """A video of the reply's gallery started from its first frame (docs/28 §107): made and
    fetched as it is played, by the key that does what a tap on it does."""
    page.wait_for_function("(index) => $$('.job-out.video .job-tap').length > index", arg=index)
    page.evaluate("(index) => $$('.job-out.video .job-tap')[index].focus()", index)
    page.keyboard.press("Enter")
    page.wait_for_function(f"(index) => {VIDEOS_SHOWN}.length === 1 && !!$$('.job-out.video .job-tap')[index]", arg=index)


def test_a_video_that_starts_stops_the_one_that_was_playing(page):
    serve_gallery(page, GROUPS)
    page.evaluate(VIDEOS, ["j4", "j5"])
    page.evaluate(ONE_IN_VIEW)
    shown(page, ["j4", "j5"], {"j4": a_video("j4", 1), "j5": a_video("j5", 2)})
    start(page, 0)
    page.wait_for_function(f"!{VIDEOS_SHOWN}[0].paused && {VIDEOS_SHOWN}[0].currentTime > 0.3")

    start(page, 1)
    page.wait_for_function(f"{VIDEOS_SHOWN}.length === 1 && !{VIDEOS_SHOWN}[0].paused")
    settle(page, 150)

    # Stopped, not paused: its first frame again, as before it was played (2026-12-29: "all
    # other videos are treated as thumbnails").
    assert [one[0] for one in page.evaluate(f"({PLAYING})({VIDEOS_SHOWN})")] == [False]


def test_the_gallerys_and_the_full_views_videos_stop_it_too(page):
    serve_gallery(page, GROUPS)
    page.evaluate(VIDEOS, ["j2", "j4"])
    page.evaluate(ONE_IN_VIEW)
    shown(page, ["j4"], {"j4": a_video("j4", 1)})
    start(page, 0)
    page.wait_for_function(f"!{VIDEOS_SHOWN}[0].paused && {VIDEOS_SHOWN}[0].currentTime > 0.3")

    # The Gallery's video, played in its tile.
    gallery(page)
    at = tile(page, 1)
    page.mouse.click(at["x"], at["y"])
    page.wait_for_function("(() => { const one = document.querySelector('.mc-plus-gallery-video');"
                           " return !!one && !one.paused && one.currentTime > 0.3; })()")
    settle(page, 150)
    assert page.evaluate(f"({PLAYING})({VIDEOS_SHOWN})") == []

    # The full view's: opened on the picture after it, then back to the video.
    full_view(page, 2)
    page.keyboard.press("ArrowLeft")
    page.wait_for_function(f"(() => {{ const one = {VIEWER}.shadowRoot.querySelector('video.media');"
                           " return !!one && !one.paused; })()")
    settle(page, 150)
    assert page.evaluate(f"({PLAYING})([document.querySelector('.mc-plus-gallery-video')])") == [[True, 0]]
