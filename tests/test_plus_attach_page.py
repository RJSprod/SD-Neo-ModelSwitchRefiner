"""A hold attaches, and Again's runs in one row, in Chromium (docs/28 §21).

2026-12-10: "long press, or right click an image or video should attach it to my
reply, make it highlighted. also, for all the "again", i want the ability to see it
as a gallery all in one view, with the scrubber that we have on clipboard, let me see
the row and be able to size it for number of images but transposed for left right
scroll instead of up down"; and "when an image is attached, so should be its prompt
llm used to create it (not the literals)".

The room of ``tests/test_plus_page.py`` -- its scripts and its stand-ins of the store
and of Conversation+'s routes -- with the store's attachments and the page's
``confirm`` stood in for. Since the same day a message carries several pictures (the
user asked for several pictures in one message): a draft's first is its
``attachment`` and the rest its ``more``, a hold on another adds it, and a video goes
alone (forge_assistant_store.js).
"""

from __future__ import annotations

import pytest

from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import OUT, run, shown, three_runs

ATTACH_FAKES = r"""
// The store's attachments, as forge_assistant_store.js keeps them: the first, then
// the rest; a video alone, and a picture in a video's place; at most eight.
window.fake.view.draft.more = [];
window.heldNow = () => [window.fake.view.draft.attachment].concat(window.fake.view.draft.more || [])
    .filter(Boolean);
const lay = (list) => {
    window.fake.view.draft.attachment = list[0] || null;
    window.fake.view.draft.more = list.slice(1);
    window.fake.announce();
};
window.fake.setAttachment = (attachment, key) => {
    calls.push(["attached", attachment ? (attachment.ref || attachment.token || null) : null]);
    const rest = window.heldNow().slice(1);
    lay(attachment ? [attachment].concat(attachment.kind === "video" ? [] : rest) : rest);
};
window.fake.addAttachment = (attachment, key) => {
    const now = window.heldNow();
    const video = attachment.kind === "video" || now.some((one) => one.kind === "video" && one.state !== "failed");
    if (!video && now.length >= 8) return false;
    calls.push(["added", attachment.ref || attachment.token || null]);
    lay(video ? [attachment] : now.concat([attachment]));
    return true;
};
window.fake.removeAttachment = (localId, key) => {
    const now = window.heldNow();
    const gone = now.find((one) => one.localId === localId) || null;
    if (gone) {
        calls.push(["removed", gone.ref || gone.token || null]);
        lay(now.filter((one) => one !== gone));
    }
    return gone;
};
window.confirmAnswer = true;
window.confirm = (text) => { calls.push(["confirm", text]); return window.confirmAnswer; };
window.attachedNow = () => {
    const found = window.fake.view.draft.attachment;
    return found ? {ref: found.ref || null, name: found.name || "", made: found.made || null,
                    copy: String(found.preview || "").slice(0, 11), token: found.token || ""} : null;
};
// Everything the next message carries, by its number or its upload's token.
window.attachedAll = () => window.heldNow().map((one) => one.ref || one.token || null);
// What is marked where the reader sees it. The card's own `.job-media` is still drawn
// under its gallery and always hidden (docs/28 §91.4): what it holds is marked too, out
// of sight, and is not counted.
window.marked = () => $$('[data-media].is-attached').filter((node) => node.getClientRects().length > 0)
    .map((node) => node.dataset.media);
window.played = 0;
HTMLMediaElement.prototype.play = function () { window.played += 1; return Promise.resolve(); };
HTMLMediaElement.prototype.pause = function () { window.played += 1; };
"""


@pytest.fixture()
def room(page):
    page.add_script_tag(content=ATTACH_FAKES)
    return page


def centre(page, selector, index=0):
    return page.evaluate("""([selector, index]) => { const r = $$(selector)[index].getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""", [selector, index])


def hold(page, selector, index=0, ms=650, move=0, at=None):
    where = at or centre(page, selector, index)
    page.mouse.move(where["x"], where["y"])
    page.mouse.down()
    if move:
        page.mouse.move(where["x"] + move, where["y"], steps=4)
    page.wait_for_timeout(ms)
    # Every timer already due has run -- the page's hold among them -- before the
    # press is let go of (a timer due now runs after them), however busy the machine.
    page.evaluate("() => new Promise((done) => setTimeout(done, 0))")
    page.mouse.up()
    settle(page, 80)


def on_the_video(page, index=0):
    """A spot on a shown video's tap that its saves are not over: in a tile of the
    gallery (docs/28 §91.4) a video's ⬇ Download takes its tap's top, and its own
    controls its foot."""
    return page.evaluate("""(index) => { const out = $$('.job-out.video').filter((node) =>
            node.getClientRects().length > 0)[index];
        const tap = out.querySelector('.job-tap').getBoundingClientRect();
        const saves = out.querySelector('.job-saves');
        const top = saves ? Math.max(tap.top, saves.getBoundingClientRect().bottom) : tap.top;
        return {x: tap.left + tap.width / 2, y: (top + tap.bottom) / 2}; }""", index)


def two_cards(page):
    """Two calls' pictures: since 2026-12-21 one card, its gallery's two tiles first among
    the `.job-frame`s (docs/28 §91.4)."""
    shown(page, ["j1", "j5"], {"j1": run("j1", 1), "j5": run("j5", 2, call="j5")},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')


# -- a hold attaches ------------------------------------------------------------------ #


def test_a_hold_on_a_cards_picture_attaches_it_with_the_prompt_it_was_made_from(room):
    shown(room, ["j1"], {"j1": run("j1", 1, prompt="A grey cat on a sill",
                                   literals={"positive": "TRIGGER", "negative": "__animals__"})})
    room.wait_for_function("!!$('.job-out img[src]')")
    hold(room, ".job-frame")
    found = room.evaluate("attachedNow()")
    assert found["ref"] == {"kind": "image", "number": 1}
    assert found["name"] == "@image.1"
    # The model's prompt, never the macro's literals.
    assert found["made"] == {"macro": "krea.cat", "prompt": "A grey cat on a sill"}
    # The chip's picture is a copy of its own.
    assert found["copy"] == "data:image/"
    assert room.evaluate("marked()") == ["image.1"]
    assert room.evaluate("getComputedStyle($('.job-attached')).display") == "block"
    # Said by its outline and its pill, never by words under it (docs/28 §35).
    assert "rgb(37, 99, 235)" in room.evaluate("getComputedStyle($('.job-out.is-attached .job-frame')).boxShadow")
    assert room.evaluate("$$('.job-out figcaption').length") == 0
    assert room.evaluate("[$('.status .line').textContent, $('.status').getAttribute('data-kind')]") == [
        "@image.1 is attached to your next message.", "info"]


def test_the_composer_says_what_is_attached_and_what_made_it(room):
    shown(room, ["j1"], {"j1": run("j1", 1, prompt="A grey cat on a sill")})
    hold(room, ".job-frame")
    found = room.evaluate("""() => { const row = $('.attached');
        return {shown: !row.hidden, words: row.querySelector('.words').textContent,
                made: row.querySelector('.made-from summary').textContent,
                prompt: row.querySelector('.made-from-prompt').textContent}; }""")
    assert found == {"shown": True, "words": "Attached: @image.1", "made": "Made by @krea.cat from",
                     "prompt": "A grey cat on a sill"}


def test_a_right_click_attaches_it_and_the_browsers_menu_never_shows(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    at = centre(room, ".job-frame")
    room.mouse.click(at["x"], at["y"], button="right")
    settle(room, 80)
    assert room.evaluate("attachedNow()")["ref"] == {"kind": "image", "number": 1}
    prevented = room.evaluate("""() => { const event = new MouseEvent('contextmenu', {bubbles: true,
        cancelable: true, composed: true}); return !$('.job-frame').dispatchEvent(event); }""")
    assert prevented is True


def test_a_second_hold_takes_it_off(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    hold(room, ".job-frame")
    hold(room, ".job-frame")
    assert room.evaluate("attachedNow()") is None
    assert room.evaluate("marked()") == []
    assert room.evaluate("$('.attached').hidden") is True


def test_a_press_that_moves_or_lets_go_early_attaches_nothing(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    hold(room, ".job-frame", move=30)
    hold(room, ".job-frame", ms=250)
    # Past the time a hold would have taken: letting go ended it.
    settle(room, 450)
    assert room.evaluate("attachedNow()") is None


def test_a_hold_is_never_a_tap(room):
    # The video's address never answers here, so it is never taken for a failed one.
    room.evaluate("() => { fake.picture = (address) => address.indexOf('/j2/') !== -1 ? new Promise(() => {})"
                  " : Promise.resolve(GIF); }")
    shown(room, ["j1", "j2"], {"j1": run("j1", 1),
                               "j2": job(id="j2", call="j2", seq=2, outputs=[
                                   {"kind": "video", "number": 1, "url": OUT.format("j2")}])},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')
    # A hold on a picture, and a tap straight after it, is no double tap; and the
    # click its release makes is the hold's, never the message's tap.
    hold(room, ".job-frame", 0)
    assert room.evaluate("$$('.actions').length") == 0
    at = centre(room, ".job-frame", 0)
    room.mouse.click(at["x"], at["y"])
    settle(room, 380)
    assert room.evaluate("forgeAssistant.plus.viewing()") is None
    # A hold on a video neither plays nor pauses it.
    room.evaluate("window.played = 0")
    hold(room, None, at=on_the_video(room))
    settle(room, 380)
    assert room.evaluate("played") == 0
    assert room.evaluate("attachedNow()")["ref"] == {"kind": "video", "number": 1}


def test_the_long_press_menu_after_a_hold_is_that_holds_own(room):
    """A touch screen sends its own context menu for a long press: after ours, it is
    the same press, and must not take off what the hold attached."""
    shown(room, ["j1"], {"j1": run("j1", 1)})
    at = centre(room, ".job-frame")
    room.mouse.move(at["x"], at["y"])
    room.mouse.down()
    room.wait_for_timeout(620)
    room.evaluate("() => new Promise((done) => setTimeout(done, 0))")
    room.evaluate("""() => $('.job-frame').dispatchEvent(new MouseEvent('contextmenu', {bubbles: true,
        cancelable: true, composed: true}))""")
    room.mouse.up()
    settle(room, 80)
    assert room.evaluate("attachedNow()")["ref"] == {"kind": "image", "number": 1}


def test_another_is_added_beside_it_and_both_are_marked(room):
    """2026-12-10, several pictures in one message: a hold on a second picture adds
    it to the next message, where it had taken the first one's place."""
    two_cards(room)
    hold(room, ".job-frame", 0)
    hold(room, ".job-frame", 1)
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 1}, {"kind": "image", "number": 2}]
    assert sorted(room.evaluate("marked()")) == ["image.1", "image.2"]
    # One of the thread's own goes beside another without a question.
    assert [c for c in room.evaluate("calls") if c[0] == "confirm"] == []
    # A second hold on the first takes that one off, and only it. (Brought into view
    # first: the composer's row of what is attached took room from the transcript.)
    room.evaluate("$$('.job-frame')[0].scrollIntoView({block: 'center'})")
    settle(room, 80)
    hold(room, ".job-frame", 0)
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 2}]
    assert room.evaluate("marked()") == ["image.2"]


def test_an_uploaded_picture_stays_and_the_held_one_goes_with_it(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    room.evaluate("""() => { fake.view.draft.attachment = {localId: "u1", state: "ready", token: "tok-1",
        name: "photo.png", preview: GIF}; fake.announce(); }""")
    hold(room, ".job-frame")
    assert room.evaluate("attachedAll()") == ["tok-1", {"kind": "image", "number": 1}]
    # The held one is marked beside an upload, which has no number to mark.
    assert room.evaluate("marked()") == ["image.1"]
    # Nothing is replaced, so nothing is asked and nothing given up.
    assert [c for c in room.evaluate("calls") if c[0] in ("confirm", "dropped")] == []


def test_an_uploaded_video_is_replaced_only_when_you_say_so(room):
    """A video goes alone in its message: a picture held takes its place, once you
    say so."""
    shown(room, ["j1"], {"j1": run("j1", 1)})
    room.evaluate("""() => { fake.view.draft.attachment = {localId: "u1", state: "ready", token: "clip-1",
        kind: "video", name: "beach.mp4", preview: GIF}; window.confirmAnswer = false; fake.announce(); }""")
    hold(room, ".job-frame")
    assert room.evaluate("attachedAll()") == ["clip-1"]
    room.evaluate("window.confirmAnswer = true")
    hold(room, ".job-frame")
    calls = room.evaluate("calls")
    assert [c[1] for c in calls if c[0] == "confirm"] == [
        "Replace the video already attached to this message?"] * 2
    # The upload is given up the shell's own way, then the picture attached.
    assert [c for c in calls if c[0] == "dropped"] == [["dropped", "Ada\u0000t1", True, "u1"]]
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 1}]


def test_a_video_takes_the_place_of_what_is_attached_only_when_you_say_so(room):
    room.evaluate("() => { fake.picture = (address) => address.indexOf('/j2/') !== -1 ? new Promise(() => {})"
                  " : Promise.resolve(GIF); }")
    shown(room, ["j1", "j2"], {"j1": run("j1", 1),
                               "j2": job(id="j2", call="j2", seq=2, outputs=[
                                   {"kind": "video", "number": 1, "url": OUT.format("j2")}])},
          '<macro name="krea.cat">A cat</macro> <macro name="krea.cat">A dog</macro>')
    # A picture of the thread's held, and a picture uploaded.
    hold(room, ".job-frame", 0)
    room.evaluate("""() => { fake.view.draft.more = fake.view.draft.more.concat([{localId: "u1",
        state: "ready", token: "tok-1", name: "photo.png", preview: GIF}]); window.confirmAnswer = false;
        fake.announce(); }""")
    # The upload's chip grows the composer, and the room keeps the conversation at its end
    # a frame later, 34 pixels up. A hold is made on what the page shows: the video is a
    # tile of the gallery (docs/28 §91.4), its tap a few pixels between its saves and its
    # controls, and a hold begun in that frame would end under it.
    settle(room, 80)
    hold(room, None, at=on_the_video(room))
    assert room.evaluate("attachedAll()") == [{"kind": "image", "number": 1}, "tok-1"]
    room.evaluate("window.confirmAnswer = true")
    hold(room, None, at=on_the_video(room))
    calls = room.evaluate("calls")
    assert [c[1] for c in calls if c[0] == "confirm"] == [
        "Replace what is already attached to this message?"] * 2
    # Only the upload is given up on the server: the held picture is the thread's own.
    assert [c for c in calls if c[0] == "dropped"] == [["dropped", "Ada\u0000t1", True, "u1"]]
    assert room.evaluate("attachedAll()") == [{"kind": "video", "number": 1}]
    assert room.evaluate("marked()") == ["video.1"]


def test_a_ninth_picture_is_refused_in_a_sentence(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    room.evaluate("""() => { fake.view.draft.attachment = {localId: "u0", state: "ready", token: "tok-0",
        name: "0.png", preview: GIF};
        fake.view.draft.more = [1, 2, 3, 4, 5, 6, 7].map((n) => ({localId: "u" + n, state: "ready",
            token: "tok-" + n, name: n + ".png", preview: GIF}));
        fake.announce(); }""")
    hold(room, ".job-frame")
    assert len(room.evaluate("attachedAll()")) == 8
    assert {"kind": "image", "number": 1} not in room.evaluate("attachedAll()")
    assert room.evaluate("marked()") == []
    assert room.evaluate("[$('.status .line').textContent, $('.status').getAttribute('data-kind')]") == [
        "A message carries at most 8 pictures.", "info"]


def test_full_screen_attaches_with_a_hold_too_and_says_so(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    room.wait_for_function("!!$('.job-out img[src]')")
    room.evaluate("forgeAssistant.plus.fullScreen($('.job-out img'))")
    settle(room, 120)
    viewer = "document.querySelector('.mc-plus-viewer').shadowRoot"
    box = room.evaluate(f"() => {{ const r = {viewer}.querySelector('.tap').getBoundingClientRect();"
                        " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }")
    hold(room, None, at=box)
    found = room.evaluate(f"""() => ({{toast: {viewer}.querySelector('.toast').textContent,
        ringed: !!{viewer}.querySelector('.ring'),
        open: !!forgeAssistant.plus.viewing() && !forgeAssistant.plus.viewing().closed}})""")
    assert found == {"toast": "@image.1 is attached to your next message", "ringed": True, "open": True}
    assert room.evaluate("marked()") == ["image.1"]
    # The ring goes by itself (2026-12-21); it is still attached.
    room.wait_for_function(f"!{viewer}.querySelector('.ring')", timeout=3000)
    assert room.evaluate("marked()") == ["image.1"]
    hold(room, None, at=box)
    assert room.evaluate("attachedNow()") is None
    # Taken off by the same hold: the subtle ring of a removal, gone by itself too.
    assert room.evaluate(f"!!{viewer}.querySelector('.ring.off')") is True
    room.wait_for_function(f"!{viewer}.querySelector('.ring')", timeout=3000)



def test_a_right_click_in_full_screen_attaches_nothing_and_shows_no_menu(room):
    """2026-12-21: "remove the ability to add as attachment from full screen gallery via
    right click mouse. This gesture collides with two finger drag to scroll, when remote!"
    The browser's menu stays away, nothing is attached, and a press held still still is."""
    shown(room, ["j1"], {"j1": run("j1", 1)})
    full_screen(room)
    at = view_centre(room)
    room.mouse.click(at["x"], at["y"], button="right")
    settle(room, 300)
    prevented = room.evaluate(f"""(at) => {{ const event = new MouseEvent('contextmenu', {{bubbles: true,
        cancelable: true, composed: true, button: 2, clientX: at.x, clientY: at.y}});
        {VIEWER_ROOT}.querySelector('.tap').dispatchEvent(event); return event.defaultPrevented; }}""", at)
    settle(room, 300)
    assert prevented is True
    assert room.evaluate("marked()") == [] and room.evaluate("attachedNow()") is None
    assert ring_of(room)["ring"] is None
    assert room.evaluate("!!forgeAssistant.plus.viewing() && !forgeAssistant.plus.viewing().closed") is True
    hold(room, None, at=at)
    assert room.evaluate("marked()") == ["image.1"]


# The ring of a picture attached in full screen (docs/28 §92.3; 2026-12-21: "If it's going
# to show up, it needs to go away on its own, or only show up when I perform an action that
# attaches that image"): only as it is attached, around the picture, gone by itself.

VIEWER_ROOT = "document.querySelector('.mc-plus-viewer').shadowRoot"


def full_screen(room):
    room.wait_for_function("!!$('.job-out img[src]')")
    room.evaluate("forgeAssistant.plus.fullScreen($('.job-out img'))")
    settle(room, 120)


def view_centre(room):
    return room.evaluate(f"() => {{ const r = {VIEWER_ROOT}.querySelector('.tap').getBoundingClientRect();"
                         " return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }")


def ring_of(room):
    """The ring's box, and whether anything else marks the view: the picture's outline,
    the view's old lasting mark."""
    return room.evaluate(f"""() => {{ const root = {VIEWER_ROOT}; const found = root.querySelector('.ring');
        const r = found ? found.getBoundingClientRect() : null;
        return {{ring: r ? [r.left, r.top, r.width, r.height].map(Math.round) : null,
                outline: getComputedStyle(root.querySelector('.media')).outlineStyle,
                marked: root.querySelector('.viewer').hasAttribute('data-attached')}}; }}""")


def ring_look(room):
    """How the ring is drawn: removal's or not, its width and its colour."""
    return room.evaluate(f"""() => {{ const found = {VIEWER_ROOT}.querySelector('.ring');
        if (!found) return null; const look = getComputedStyle(found);
        return {{off: found.classList.contains('off'), width: look.borderTopWidth,
                colour: look.borderTopColor}}; }}""")


def test_attached_in_full_screen_the_picture_itself_is_ringed_for_a_moment(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    full_screen(room)
    hold(room, None, at=view_centre(room))
    # The picture is a square as tall as the 760-pixel view, 120 from its left: the ring is
    # the picture's box, never the screen's edges.
    assert ring_of(room) == {"ring": [120, 0, 760, 760], "outline": "none", "marked": False}
    room.wait_for_function(f"!{VIEWER_ROOT}.querySelector('.ring')", timeout=3000)
    assert ring_of(room) == {"ring": None, "outline": "none", "marked": False}
    assert room.evaluate("marked()") == ["image.1"]


def test_a_picture_attached_already_opens_full_screen_with_nothing_around_it(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    hold(room, ".job-frame")
    assert room.evaluate("marked()") == ["image.1"]
    full_screen(room)
    room.wait_for_timeout(300)
    assert ring_of(room) == {"ring": None, "outline": "none", "marked": False}


def test_zoomed_in_the_ring_is_the_part_of_the_picture_in_view(room):
    shown(room, ["j1"], {"j1": run("j1", 1)})
    full_screen(room)
    centre = view_centre(room)
    room.mouse.move(centre["x"], centre["y"])
    for _ in range(5):
        room.mouse.wheel(0, -100)
        room.wait_for_timeout(30)
    hold(room, None, at=centre)
    assert ring_of(room)["ring"] == [0, 0, 1000, 760]
    # Taken off again: the removal's ring, over the same part.
    hold(room, None, at=centre)
    assert ring_of(room)["ring"] == [0, 0, 1000, 760]
    assert ring_look(room)["off"] is True


def test_taken_off_by_the_same_hold_the_ring_is_a_subtle_other_colour_and_goes(room):
    # 2026-12-21: "If I try to attach an item that's already attached, then it gets
    # detached. So how about a different color border for removing it by the same action?
    # Make it subtle."
    shown(room, ["j1"], {"j1": run("j1", 1)})
    full_screen(room)
    centre = view_centre(room)
    hold(room, None, at=centre)
    on = ring_look(room)
    assert (on["off"], on["width"]) == (False, "4px")
    hold(room, None, at=centre)
    assert room.evaluate("attachedNow()") is None
    off = ring_look(room)
    assert (off["off"], off["width"], off["colour"]) == (True, "2px", "rgba(248, 113, 113, 0.55)")
    assert ring_of(room)["ring"] == [120, 0, 760, 760]
    room.wait_for_function(f"!{VIEWER_ROOT}.querySelector('.ring')", timeout=3000)
    assert ring_of(room) == {"ring": None, "outline": "none", "marked": False}


def test_a_picture_of_yours_is_attached_by_its_number_and_says_what_made_it(room):
    rows = reply_with('<macro name="krea.cat">A cat</macro>', ["j1"], extra=[
        {"index": 2, "role": "user", "text": "make it night", "plus_picture": 4,
         "attachment": {"url": "/pic/4", "available": True, "name": "@image.4"},
         "made": {"word": "@image.4", "macro": "krea.cat", "prompt": "A grey cat on a sill"}},
        {"index": 3, "role": "assistant", "text": "Night it is."},
        # A second picture of yours, never held: it is not marked when the first is.
        {"index": 4, "role": "user", "text": "and this one", "plus_picture": 5,
         "attachment": {"url": "/pic/5", "available": True, "name": "@image.5"}}])
    room.evaluate("openPlus()")
    room.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": {"j1": run("j1", 1)}}, rows])
    settle(room, 150)
    made = room.evaluate("""() => { const fold = $('.bubble.mine .made') || $$('.made')[0];
        return fold ? [fold.querySelector('summary').textContent, fold.querySelector('.made-prompt').textContent]
                    : null; }""")
    assert made == ["Made by @krea.cat", "A grey cat on a sill"]
    figure = "$$('figure').find((f) => !f.classList.contains('job-out'))"
    hold(room, None, at=room.evaluate(f"""() => {{ const r = {figure}.getBoundingClientRect();
        return {{x: r.left + r.width / 2, y: r.top + r.height / 2}}; }}"""))
    found = room.evaluate("attachedNow()")
    assert found["ref"] == {"kind": "image", "number": 4}
    assert found["made"] == {"macro": "krea.cat", "prompt": "A grey cat on a sill"}
    assert room.evaluate(f"{figure}.getAttribute('data-attached')") == "true"
    assert "outline" in room.evaluate(f"{figure}.getAttribute('style')")
    other = "$$('figure').filter((f) => !f.classList.contains('job-out'))[1]"
    assert room.evaluate(f"{other}.getAttribute('data-attached')") is None
    assert "outline" not in (room.evaluate(f"{other}.getAttribute('style')") or "")


# -- the reply's gallery: every run in one row ---------------------------------------- #
#
# Since 2026-12-21 a reply has one card and one gallery: every picture of every run of
# every call in one row at the card's top, and the card under it the selected run's
# (docs/28 §91.4). The ▦ that turned a card to one run at a time, and the pager that said
# "Run 2 of 3", are gone.


STRIP = """(at) => { const strip = $$('.job-strip').at(at || 0); if (!strip) return null;
    const row = strip.querySelector('.strip-row');
    const items = [...row.querySelectorAll('.strip-item')];
    const size = strip.querySelector('.strip-size-input');
    // Which run a tile is, and its number: said where it takes no room (docs/28 §35).
    return {labels: items.map((item) => item.getAttribute('aria-label')),
            titles: items.map((item) => (item.querySelector('.job-out') || item).title),
            bare: items.every((item) => !item.querySelector('.strip-label, figcaption')),
            under: items.map((item) => Math.round(item.getBoundingClientRect().height
                - (item.querySelector('.job-frame') || item).getBoundingClientRect().height)),
            bars: items.map((item) => { const bar = getComputedStyle(item, '::after');
                return bar.content === 'none' ? '' : bar.backgroundColor; }),
            barWidths: items.map((item) => { const bar = getComputedStyle(item, '::after');
                return bar.content === 'none' ? 0 : Math.round(parseFloat(bar.width)); }),
            current: items.filter((item) => item.classList.contains('current')).map((item) => item.dataset.run),
            tile: items.length ? Math.round(items[0].getBoundingClientRect().width) : 0,
            tall: items.length ? Math.round((items[0].querySelector('.job-frame') || items[0])
                .getBoundingClientRect().height) : 0,
            width: row.clientWidth, scroll: Math.round(row.scrollLeft), room: row.scrollWidth - row.clientWidth,
            media: !strip.closest('.job').querySelector('.job-media').hidden,
            scrubber: !strip.querySelector('.strip-scrubber').hidden,
            mark: !strip.querySelector('.strip-mark').hidden,
            height: size.value, least: size.min, most: size.max}; }"""


KEPT = "Object.keys(localStorage).filter((k) => k.endsWith(':plus-gallery-height')).map((k) => localStorage.getItem(k))"


def runs(page, count, call="j1"):
    ids = [f"j{n}" for n in range(1, count + 1)]
    shown(page, ids, {identifier: run(identifier, n, call=call) for n, identifier in enumerate(ids, start=1)})


def card_run(page):
    """The run the card under the gallery is: the selected one."""
    return page.evaluate("$('.job').dataset.job")


def another_reply(page, first=11, count=2):
    """Another message and its reply, with a call of its own that ran `count` times: a
    gallery drawn now, from what this browser keeps."""
    ids = [f"j{n}" for n in range(first, first + count)]
    page.evaluate("""([ids, jobs]) => { const plus = fake.view.conversation.plus;
        Object.assign(plus.jobs, jobs);
        const rows = fake.view.conversation.messages.slice();
        rows.push({index: rows.length, role: "user", text: "Another."},
                  {index: rows.length + 1, role: "assistant", text: '<macro name="krea.cat">A dog</macro>',
                   plus_jobs: ids});
        setPlus(plus, rows); }""",
                  [ids, {identifier: run(identifier, n, call=ids[0]) for n, identifier in enumerate(ids, start=first)}])
    settle(page, 200)


def press_gallery(page):
    """The card's ▦: one run at a time, or every run in one row again."""
    page.evaluate("$('.job-gallery').click()")
    settle(page, 150)


def at_start(page):
    """The row put back at its start, as a script does: no hand of the reader's."""
    page.evaluate("$('.strip-row').scrollLeft = 0")
    settle(page, 60)


def test_a_call_that_ran_once_has_nothing_to_move_through(room):
    """A reply of one picture: its gallery is that picture, with no scrubber, which shows
    once it has more than one (docs/28 §91.4), and no pager; its height's slider is there
    for every gallery (§97)."""
    shown(room, ["j1"], {"j1": run("j1", 1)})
    found = room.evaluate("""() => ({tiles: $$('.strip-item').length,
        shown: ['.strip-size', '.strip-scrubber'].map((one) => getComputedStyle($(one)).display !== 'none'),
        pager: !!$('.job-pager')})""")
    assert found == {"tiles": 1, "shown": [True, False], "pager": False}


def test_the_gallery_lays_every_run_out_in_one_row(room):
    # Short enough for three across.
    room.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    three_runs(room)
    # From the first (2026-12-11): every run in one row, nothing pressed.
    found = room.evaluate(STRIP)
    assert found["labels"] == found["titles"] == [
        "Picture 1 · @image.1", "Picture 2 · @image.2", "Picture 3 · @image.3"]
    assert found["current"] == ["j3"]
    # No words under a tile: the room under each picture is the card's own run's bar alone,
    # drawn under that run only, in the accent.
    assert found["bare"] is True and all(3 <= under <= 6 for under in found["under"]), found["under"]
    assert found["bars"] == ["", "", "rgb(37, 99, 235)"]
    # The bar is its tile's, under the picture and narrower than it.
    assert 0 < found["barWidths"][2] < found["tile"] and found["barWidths"][:2] == [0, 0], found
    # The gallery is in the card's lone picture's place, always: there is no ▦ to put it away.
    assert found["media"] is False and room.evaluate("$('.job-gallery')") is None
    # Three across in a row that holds them: nothing to move through, so no scrubber.
    assert found["scrubber"] is False and found["room"] <= 2
    # The card under the gallery is the run its bar is under.
    assert card_run(room) == "j3"


def test_the_height_slider_sizes_the_row_and_this_browser_keeps_it(room):
    """2026-12-21: "a smooth size scrubber. It should keep the aspect ratios and grow /
    shrink the height of that gallery row ... There needs to be a reasonable minimum and
    max." (docs/28 §97)."""
    runs(room, 6)
    found = room.evaluate(STRIP)
    assert found["height"] == "240" and found["tall"] == 240
    # Each at its own shape: four by three.
    assert abs(found["tile"] - 320) <= 1
    room.evaluate("""() => { const size = $('.strip-size-input'); size.value = '150';
        size.dispatchEvent(new Event('input', {bubbles: true})); }""")
    settle(room, 80)
    found = room.evaluate(STRIP)
    assert found["tall"] == 150 and abs(found["tile"] - 200) <= 1
    assert room.evaluate(KEPT) == ["150"]
    # A gallery drawn after it is as tall.
    another_reply(room)
    assert room.evaluate(STRIP, -1)["height"] == "150"
    assert room.evaluate(STRIP, -1)["tall"] == 150
    # Never taller than four fifths of the window, nor shorter than 64 pixels.
    assert found["least"] == "64" and found["most"] == "608"
    room.evaluate("""() => Object.keys(localStorage).filter((k) => k.endsWith(':plus-gallery-height'))
        .forEach((k) => localStorage.setItem(k, '5000'))""")
    another_reply(room, first=21)
    held = room.evaluate(STRIP, -1)
    assert held["height"] == held["most"] == "608"


def test_the_row_moves_by_its_handle_and_keeps_its_place_as_it_grows(room):
    """Taller pictures are wider ones: the row's place along is kept in proportion, so
    what was in view stays in view as it grows."""
    runs(room, 6)
    room.evaluate("$('.strip-row').scrollLeft = 300")
    settle(room, 60)
    room.evaluate("""() => { const size = $('.strip-size-input'); size.value = '300';
        size.dispatchEvent(new Event('input', {bubbles: true})); }""")
    settle(room, 80)
    found = room.evaluate(STRIP)
    assert found["tall"] == 300 and abs(found["scroll"] - 375) <= 2


def test_the_scrubber_moves_the_row_and_says_where_it_is_while_held(room):
    runs(room, 6)
    at_start(room)
    found = room.evaluate(STRIP)
    assert found["scrubber"] is True and found["room"] > 0
    handle = room.evaluate("""() => { const r = $('.strip-handle').getBoundingClientRect();
        const bar = $('.strip-scrubber').getBoundingClientRect();
        return {x: r.left + r.width / 2, y: bar.top + bar.height / 2, end: bar.right}; }""")
    room.mouse.move(handle["x"], handle["y"])
    room.mouse.down()
    room.mouse.move(handle["end"] - 2, handle["y"], steps=6)
    held = room.evaluate("() => { const bubble = $('.strip-bubble'); return [bubble.hidden, bubble.textContent]; }")
    room.mouse.up()
    settle(room, 60)
    # Which picture is in the middle, counted along the gallery.
    assert held == [False, "Picture 6 of 6"]
    found = room.evaluate(STRIP)
    assert found["scroll"] >= found["room"] - 1
    assert room.evaluate("$('.strip-bubble').hidden") is True


def test_a_press_on_the_rail_jumps_there(room):
    runs(room, 6)
    at_start(room)
    bar = room.evaluate("""() => { const r = $('.strip-scrubber').getBoundingClientRect();
        return {x: r.right - 3, y: r.top + r.height / 2}; }""")
    room.mouse.click(bar["x"], bar["y"])
    settle(room, 60)
    found = room.evaluate(STRIP)
    assert found["scroll"] >= found["room"] - 1


def test_the_mark_says_where_the_cards_run_is_and_brings_it_back(room):
    runs(room, 6)
    at_start(room)
    # The newest run, the card's, is at the far end, out of view.
    assert room.evaluate(STRIP)["mark"] is True
    room.evaluate("""() => $('.strip-mark').dispatchEvent(new PointerEvent('pointerdown', {bubbles: true,
        composed: true, pointerId: 1, pointerType: 'mouse', button: 0}))""")
    settle(room, 60)
    found = room.evaluate(STRIP)
    assert found["mark"] is False and found["scroll"] > 0


def test_a_tap_in_the_row_makes_its_run_the_cards_and_the_row_stays_where_it_was(room):
    # Short enough that the tile tapped is whole in view, and nothing need move (§97).
    room.evaluate("forgeAssistant.plus.setGalleryHeight(150)")
    runs(room, 6)
    room.evaluate("$('.strip-row').scrollLeft = 120")
    settle(room, 60)
    item = room.evaluate("""() => { const r = $$('.strip-item')[1].querySelector('.job-frame').getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    room.mouse.click(item["x"], item["y"])
    settle(room, 420)
    found = room.evaluate(STRIP)
    assert found["current"] == ["j2"]
    assert card_run(room) == "j2"
    assert found["scroll"] == 120


def test_a_new_run_while_it_is_open_is_shown_at_the_end(room):
    runs(room, 6)
    at_start(room)
    room.evaluate("""(j7) => { const plus = fake.view.conversation.plus; plus.jobs.j7 = j7;
        const rows = fake.view.conversation.messages; rows[1].plus_jobs = rows[1].plus_jobs.concat(["j7"]);
        setPlus(plus, rows); }""", run("j7", 7))
    settle(room, 200)
    found = room.evaluate(STRIP)
    assert found["labels"][-1] == "Picture 7 · @image.7"
    assert found["current"] == ["j7"]
    assert found["scroll"] >= found["room"] - 1


def test_a_sideways_wheel_moves_the_row_along_and_an_upright_one_never_does(room):
    """2026-12-21: "I want the scroll to only accept left right scroll or drag actions.
    right now, it is scrolling left and right with up and down scroll events!" """
    runs(room, 6)
    at_start(room)
    at = centre(room, ".strip-row")
    room.mouse.move(at["x"], at["y"])
    room.mouse.wheel(0, 150)
    settle(room, 120)
    assert room.evaluate(STRIP)["scroll"] == 0
    room.mouse.wheel(150, 0)
    settle(room, 120)
    assert room.evaluate(STRIP)["scroll"] == 150


def test_a_hold_in_the_row_attaches_that_runs_picture(room):
    runs(room, 6)
    at_start(room)
    hold(room, ".strip-item .job-frame", 0)
    assert room.evaluate("attachedNow()")["ref"] == {"kind": "image", "number": 1}
    assert room.evaluate("marked()") == ["image.1"]


def test_a_finger_on_the_row_holds_the_browsers_back_swipe_and_gives_it_back(room):
    runs(room, 6)
    before = room.evaluate("""() => { document.documentElement.style.setProperty('overscroll-behavior-x', 'auto');
        $('.strip-row').dispatchEvent(new Event('touchstart', {bubbles: true}));
        return document.documentElement.style.getPropertyValue('overscroll-behavior-x'); }""")
    after = room.evaluate("""() => { $('.strip-row').dispatchEvent(new Event('touchend', {bubbles: true}));
        return document.documentElement.style.getPropertyValue('overscroll-behavior-x'); }""")
    assert (before, after) == ("none", "auto")
