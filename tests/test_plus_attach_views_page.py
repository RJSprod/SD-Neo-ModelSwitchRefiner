"""A hold attaches in the Forge Assistant's panel and the WanGP studio, in Chromium.

docs/28 §21: what a card made is attached to the next message by a hold or a right
click wherever Conversation+'s cards are drawn, and the composer of that place says
what is attached and the prompt a macro made it from. The pages are
``tests/test_plus_cards_page.py``'s.
"""

from __future__ import annotations

from test_plus_cards_page import OUTPUT, browser, panel, studio, studio_rows, view  # noqa: F401
from test_plus_cards_page import job as made_job

# What a card made is held where it shows: its tile in the reply's gallery, at the
# card's top (docs/28 §91.4); the card's own place for it is kept hidden.
TILE = ".job-strip .strip-item"

# Low in the picture, under the two saves along its top, as a finger would hold it.
PANEL_FRAME = """() => { const r = cardsOf(reply())[0].querySelector('__TILE__ .job-frame').getBoundingClientRect();
    return {x: Math.round(r.left + r.width / 2), y: Math.round(r.bottom - 12)}; }""".replace("__TILE__", TILE)


def job(**fields):
    return made_job(outputs=[{"kind": "image", "number": 1, "width": 320, "height": 240, "url": OUTPUT}],
                    **fields)


def steady(page, expression):
    """Where `expression` measures once the page has stopped moving it: the panel's
    transcript docks at its end as pictures arrive."""
    last = None
    for _ in range(40):
        now = page.evaluate(expression)
        if now == last:
            return now
        last = now
        page.wait_for_timeout(60)
    return last


# A timer due now runs after every timer already due, so once one has run the
# page's own hold has had its turn, however busy the machine is: a hold is let go
# of only after that, never before its timer fires.
TIMERS_DUE = "() => new Promise((done) => setTimeout(done, 0))"


def hold_at(page, at, ms=650):
    page.mouse.move(at["x"], at["y"])
    page.mouse.down()
    page.wait_for_timeout(ms)
    page.evaluate(TIMERS_DUE)
    page.mouse.up()
    page.wait_for_timeout(80)


# The store's own view drawn with the test's conversation, as the real store's is:
# the stand-in store has none, and its next frame would draw an empty transcript
# over the one the test drew.
PIN = """(drawn) => { const shell = forgeAssistant.shell;
    const transcript = shell.renderTranscript.bind(shell);
    shell.renderTranscript = () => transcript(drawn); }"""


def test_a_hold_in_the_panel_attaches_it_and_the_composer_says_what_made_it(panel):
    drawn = view({"on": True, "jobs": {"j1": job()}, "busy": False})
    panel.evaluate(PIN, drawn)
    panel.evaluate("(v) => draw(v)", drawn)
    panel.wait_for_function("cardsOf(reply()).length === 1 && "
                            "!!cardsOf(reply())[0].querySelector('%s .job-out img[src]')" % TILE)
    hold_at(panel, steady(panel, PANEL_FRAME))
    found = panel.evaluate("""() => { const shell = forgeAssistant.shell;
        const attachment = shell.store.draft(forgeAssistant.conversationKey('Ada', 't1')).attachment;
        shell.renderChip(attachment);
        const chip = shell.nodes.chip;
        return {ref: attachment.ref, made: attachment.made,
                state: chip.querySelector('.forge-assistant-chip-state').textContent,
                summary: chip.querySelector('.forge-assistant-chip-made summary').textContent,
                prompt: chip.querySelector('.forge-assistant-chip-made-prompt').textContent}; }""")
    assert found == {"ref": {"kind": "image", "number": 1},
                     "made": {"macro": "moss.image", "prompt": "A red fox asleep in snow"},
                     "state": "@image.1", "summary": "Made by @moss.image from",
                     "prompt": "A red fox asleep in snow"}
    attached = "cardsOf(reply())[0].querySelector('%s .job-out').classList.contains('is-attached')" % TILE
    panel.wait_for_function(attached)
    # The composer's ✕ takes it off, and the tile's mark with it.
    panel.evaluate("forgeAssistant.shell.store.setAttachment(null, forgeAssistant.conversationKey('Ada', 't1'))")
    panel.wait_for_function("!" + attached)


# The store's attachments, stood in for: a hold adds one to the next message
# (forge_assistant_store.js, `addAttachment`).
ATTACHES = """() => { fake.setAttachment = (attachment) => { fake.view.draft.attachment = attachment;
    fake.announce(); };
    fake.addAttachment = (attachment) => { fake.view.draft.attachment = attachment; fake.announce();
        return true; }; }"""


def test_a_hold_in_the_studio_attaches_it_and_its_row_says_what_made_it(studio):
    studio.evaluate(ATTACHES)
    studio.evaluate("openStudio()")
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": job()}, "busy": False}, studio_rows()])
    studio.wait_for_function("!!root().querySelector('.bubble.reply .job %s .job-out img[src]')" % TILE)
    at = steady(studio, """() => { const r = root().querySelector('.bubble.reply __TILE__ .job-frame')
        .getBoundingClientRect(); const f = document.getElementById('wangp').getBoundingClientRect();
        return {x: Math.round(f.left + r.left + r.width / 2), y: Math.round(f.top + r.bottom - 12)}; }"""
                .replace("__TILE__", TILE))
    hold_at(studio, at)
    found = studio.evaluate("""() => { const row = root().querySelector('.attached');
        const attachment = fake.view.draft.attachment;
        return {ref: attachment && attachment.ref, shown: !!row && !row.hidden,
                words: row && row.querySelector('.words').textContent,
                made: row && row.querySelector('.made-from summary') && row.querySelector('.made-from summary').textContent}; }""")
    assert found == {"ref": {"kind": "image", "number": 1}, "shown": True, "words": "Attached: @image.1",
                     "made": "Made by @moss.image from"}
    assert studio.evaluate("root().querySelector('.bubble.reply %s .job-out').classList.contains('is-attached')"
                           % TILE) is True


def test_a_video_held_in_the_studio_goes_by_its_name(studio):
    """A video of the thread's attached by a hold says its name, not a clip's
    seconds and size: it has neither until the server cuts it."""
    studio.evaluate(ATTACHES)
    # The video's address never answers, so it stays drawn as on its way.
    studio.evaluate("() => { fake.picture = () => new Promise(() => {}); }")
    # As tall as the window allows, so the gallery's tile is the row's width (docs/28
    # §97) and the hold lands on the video, under its saves along the top.
    studio.evaluate("forgeAssistant.plus.setGalleryHeight(720)")
    studio.evaluate("openStudio()")
    made = made_job(outputs=[{"kind": "video", "number": 1, "width": 320, "height": 240,
                              "url": OUTPUT}])
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": made}, "busy": False}, studio_rows()])
    tap = ".bubble.reply %s .job-out.video .job-tap" % TILE
    studio.wait_for_function("!!root().querySelector('%s')" % tap)
    # The gallery heads the card, so with the conversation at its end the tile's top
    # may be above the view: held low on it, over the video and above its controls
    # (the tap's own box ends where they begin), as on a picture.
    at = steady(studio, """() => { const r = root().querySelector('__TAP__').getBoundingClientRect();
        const f = document.getElementById('wangp').getBoundingClientRect();
        return {x: Math.round(f.left + r.left + r.width / 2), y: Math.round(f.top + r.bottom - 12)}; }"""
                .replace("__TAP__", tap))
    hold_at(studio, at)
    found = studio.evaluate("""() => { const row = root().querySelector('.attached');
        return {ref: fake.view.draft.attachment && fake.view.draft.attachment.ref,
                words: row && row.querySelector('.words').textContent}; }""")
    assert found == {"ref": {"kind": "video", "number": 1}, "words": "With your next message: @video.1"}



def test_a_picture_of_yours_held_in_the_panel_is_attached_and_opens_no_actions(panel):
    """A mouse's hold ends in a click on the picture. That click is the hold's: a
    tap on a message of yours in the panel opens its actions, and a hold must not."""
    mine = {"index": 2, "role": "user", "active": 0, "versions": ["e"], "text": "Edit this",
            "plus_picture": 2, "attachment": {"url": "/pic/2", "available": True}}
    drawn = view({"on": True, "jobs": {}, "busy": False}, ids=(), extra=[mine])
    # Every tap the panel takes for a message, and what it opened; the message is
    # still there when the hold is let go of (PIN).
    panel.evaluate("""() => { const shell = forgeAssistant.shell; const tap = shell.tapBubble.bind(shell);
        window.opened = []; shell.tapBubble = (event) => { const done = tap(event);
            if (done) opened.push(shell.revealed); return done; }; }""")
    panel.evaluate(PIN, drawn)
    panel.evaluate("(v) => draw(v)", drawn)
    figure = ("[...document.querySelectorAll('#forge-assistant-root .forge-assistant-mine')].pop()"
              ".querySelector('figure.forge-assistant-attachment')")
    panel.wait_for_function(f"!!{figure} && !!{figure}.querySelector('img[src]')")
    at = steady(panel, f"""() => {{ const r = {figure}.getBoundingClientRect();
        return {{x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)}}; }}""")
    hold_at(panel, at)
    found = panel.evaluate("""() => { const shell = forgeAssistant.shell;
        const attachment = shell.store.draft(forgeAssistant.conversationKey('Ada', 't1')).attachment;
        return {ref: attachment && attachment.ref, opened: window.opened.slice()}; }""")
    assert found == {"ref": {"kind": "image", "number": 2}, "opened": []}
    assert panel.evaluate(f"{figure}.getAttribute('data-attached')") == "true"
    # And a tap on it still opens them: the hold took only its own click.
    panel.mouse.click(at["x"], at["y"])
    panel.wait_for_timeout(80)
    assert len(panel.evaluate("window.opened")) == 1
