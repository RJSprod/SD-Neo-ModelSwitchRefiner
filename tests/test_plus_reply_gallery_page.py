"""One gallery a reply, drawn as soon as its calls are known and kept (docs/28 §91.4).

The user, 2026-12-21: "I have only one sub component "in reply card" gallery. Just stack
them all left to right, tapping one loads its prompt for drop down and buttons activate for
it, as well as status represent.. The content should reflect the selected card"; "as soon as
the structure of the reply is known, the UI should be painted on display and filled with
waiting state for missing content ... an always keep rule based on deterministic UI
components being drawn and filled with placeholder content".

And a paused thread opened again in a place that is not the room goes on (docs/28 §91.3):
"switching back to that thread should continue what was queued for generation, or text that
being written".

And, the same day: "The content under the image gallery (macro name, status, prompt, etc), i
would like it to be hidden by default, and only see it when reveal it by tapping on blank
space in that black gallery background area. Design it nice and compact." (docs/28 §97.1).

The room is drawn as ``test_plus_page`` draws it.
"""
from __future__ import annotations

from test_plus_page import browser, job, page, reply_with, settle, show_details  # noqa: F401
from test_plus_versions_page import OUT, run

TEXT = ('Here they are. <macro name="krea.cat">A cat</macro><macro name="krea.cat">A dog</macro>'
        '<macro name="ltx.move">It runs</macro>')
RUNNING_VIDEO = dict(id="j6", call="j6", macro="ltx.move", kind="video", lane="wangp", seq=3,
                     state="running", state_text="Running", over=False, outputs=[])
HELD_REPLY = "Paused: a message in another conversation goes first. It goes on when you open this one."
HELD_PICTURES = "Waiting: a message in another conversation goes first"


def three(page, jobs=None, ids=("j1", "j5", "j6")):
    page.evaluate("openPlus()")
    # Short enough for three across: every tile there to be tapped (docs/28 §97).
    page.evaluate("forgeAssistant.plus.setGalleryHeight(120)")
    jobs = jobs or {"j1": run("j1", 1), "j5": run("j5", 2, call="j5"), "j6": job(**RUNNING_VIDEO)}
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": jobs}, reply_with(TEXT, list(ids))])
    settle(page, 200)


def tiles(page):
    return page.evaluate("""() => $$('.strip-item').map((tile) => ({run: tile.dataset.run || '',
        key: tile.dataset.key, waiting: tile.classList.contains('waiting'),
        current: tile.classList.contains('current'), words: tile.textContent.trim()}))""")


def heading(page):
    return page.evaluate("($('.job .job-head .job-name') || $('.job .job-head') || {}).textContent || ''")


def tap_tile(page, run_id):
    spot = page.evaluate("""(id) => { const r = $(`.strip-item[data-run="${id}"]`).getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""", run_id)
    page.mouse.click(spot["x"], spot["y"])
    # A single tap is the tile's once no second follows.
    settle(page, 450)


def test_a_reply_is_one_card_its_gallery_every_call_in_the_order_written(page):
    three(page)
    assert page.evaluate("$$('.job').length") == 1
    found = tiles(page)
    assert [one["run"] for one in found] == ["j1", "j5", "j6"]
    # The video still being made waits in a frame at its shape, and is the one selected.
    assert [one["waiting"] for one in found] == [False, False, True]
    assert "Waiting for video" in found[2]["words"]
    assert [one["current"] for one in found] == [False, False, True]
    assert "ltx.move" in heading(page)
    # No pager, no ▦ and no card of a call any more.
    assert page.evaluate("$$('.job-pager, .job-gallery, .job-turn').length") == 0


def test_the_replys_words_do_not_name_its_calls(page):
    page.evaluate("openPlus()")
    found = page.evaluate("""() => { const shown = forgeAssistant.plus.shownText;
        return [shown('Here they are. <macro name="krea.cat">A cat</macro> And more.', false),
                shown('Sure. <macro name="krea.cat">A grey ca', true),
                shown('Sure. <macro name="kre', true)]; }""")
    assert all("@" not in text and "krea" not in text for text in found)
    assert found[0].startswith("Here they are.") and found[0].rstrip().endswith("And more.")
    assert found[1].strip().startswith("Sure.")


def test_a_tap_selects_a_picture_and_the_selection_stays_with_the_reader(page):
    three(page)
    tap_tile(page, "j1")
    assert [one["current"] for one in tiles(page)] == [True, False, False]
    assert "krea.cat" in heading(page)
    # The video ends and Again's run starts: the reader's choice stays.
    page.evaluate("""([j6, j9]) => { const plus = fake.view.conversation.plus;
        plus.jobs = Object.assign({}, plus.jobs, {j6: j6, j9: j9});
        fake.view.conversation.messages[1].plus_jobs = ['j1', 'j5', 'j6', 'j9'];
        fake.view.conversation.conversation.revision = 'r9'; fake.announce(); }""",
                  [dict(RUNNING_VIDEO, state="done", state_text="Done", over=True,
                        outputs=[{"kind": "video", "number": 3, "type": "webm", "width": 160, "height": 120,
                                  "url": OUT.format("j6")}]),
                   job(id="j9", call="j1", seq=9, state="running", state_text="Running", over=False)])
    settle(page, 200)
    found = tiles(page)
    # Again's run at the right end; the selection where the reader put it.
    assert [one["run"] for one in found] == ["j1", "j5", "j6", "j9"]
    assert [one["current"] for one in found] == [True, False, False, False]


def test_stop_all_stays_on_the_card_while_any_run_is_still_to_be_made(page):
    three(page)
    tap_tile(page, "j1")
    found = page.evaluate("""() => { const stop = $('.job [data-reply-lane]');
        return stop ? stop.textContent : ''; }""")
    assert found == "Stop all videos"


def test_a_reply_being_written_has_its_frames_at_once_and_keeps_them(page):
    page.evaluate("openPlus()")
    page.evaluate("""() => { fake.view.conversation.messages = [{index: 0, role: 'user', text: 'Two cats.'}];
        fake.view.operation = {id: 'op', terminal: false, targetIndex: 1, thinking: '',
            text: 'Two. <macro name="krea.cat">A cat</macro><macro name="krea.cat">A gre'};
        fake.view.conversation.conversation.revision = 'r2'; fake.announce(); }""")
    settle(page, 200)
    found = tiles(page)
    # Both calls are named: a frame each, waiting, before any job exists.
    assert len(found) == 2 and all(one["waiting"] for one in found)
    assert [one["key"] for one in found] == ["c0:1", "c1:1"]
    page.evaluate("window.kept = $$('.strip-item')")
    # The first call's job, started as it was written, made its picture: the same frame.
    page.evaluate("""(early) => { fake.view.conversation.plus = Object.assign({}, fake.view.conversation.plus,
            {jobs: {j1: early}});
        fake.view.operation = Object.assign({}, fake.view.operation,
            {text: fake.view.operation.text + 'y cat</macro>'});
        fake.announce(); }""", run("j1", 1, early=True, step=1, for_reply="op"))
    settle(page, 200)
    assert page.evaluate("$$('.strip-item').length") == 2
    assert page.evaluate("$$('.strip-item')[0] === kept[0] && $$('.strip-item')[1] === kept[1]")
    assert page.evaluate("!!kept[0].querySelector('img') && !kept[0].classList.contains('waiting')")
    # Saved: the reply's card takes the same frames over.
    page.evaluate("""(second) => { const plus = fake.view.conversation.plus;
        plus.jobs = Object.assign({}, plus.jobs, {j2: second});
        fake.view.operation = null;
        fake.view.conversation.messages = [{index: 0, role: 'user', text: 'Two cats.'},
            {index: 1, role: 'assistant', text: fake.view.conversation.messages[0] ? 'Two. <macro name="krea.cat">A cat</macro><macro name="krea.cat">A grey cat</macro>' : '',
             plus_jobs: ['j1', 'j2']}];
        fake.view.conversation.conversation.revision = 'r3'; fake.announce(); }""",
                  job(id="j2", call="j2", seq=2, state="queued", state_text="Waiting", over=False))
    settle(page, 250)
    assert page.evaluate("$$('.job').length") == 1
    assert page.evaluate("$$('.strip-item')[0] === kept[0] && $$('.strip-item')[1] === kept[1]")


def writing(page, text, plus=None, at=1, messages=None, op="op"):
    """A reply being written at ``at``, by operation ``op``, with the thread's ``plus``."""
    page.evaluate("openPlus()")
    page.evaluate("""([text, plus, at, messages, op]) => {
        fake.view.conversation.messages = messages || [{index: 0, role: 'user', text: 'A cat.'}];
        fake.view.conversation.plus = Object.assign({on: true}, plus || {});
        fake.view.operation = {id: op, terminal: false, targetIndex: at, thinking: '', text: text};
        fake.view.conversation.conversation.revision = 'r2'; fake.announce(); }""",
                  [text, plus or {}, at, messages, op])
    settle(page, 200)


def jobs_are(page, jobs):
    page.evaluate("""(jobs) => { fake.view.conversation.plus = Object.assign({}, fake.view.conversation.plus,
        {jobs: jobs}); fake.announce(); }""", jobs)
    settle(page, 200)


def test_a_reply_being_written_shows_its_own_pictures_alone(page):
    """2026-12-21: "sometimes I see an image that is not being created being populated ...
    ensure that only the images that I want to be created get put into the placeholder
    card". An earlier version's early picture, and one this reply started and then did
    not keep, are at the same place among the calls: neither fills the frame."""
    earlier = {"index": 1, "role": "assistant", "text": '<macro name="krea.cat">A dog</macro>',
               "plus_jobs": ["j0"], "versions": ["old", "older"], "active": 0}
    writing(page, 'Again. <macro name="krea.cat">A ca', at=1,
            messages=[{"index": 0, "role": "user", "text": "A cat."}, earlier])
    jobs_are(page, {
        "j0": run("j0", 1, call="j0"),
        # Regenerate's earlier version: started early by another reply, never saved here.
        "jOld": run("jOld", 2, call="jOld", early=True, step=1, for_reply="opOld"),
        # This reply's own, which it wrote again otherwise and stopped: it had finished.
        "jDrop": run("jDrop", 3, call="jDrop", early=True, step=1, for_reply="op", dropped=True),
    })
    found = tiles(page)
    assert len(found) == 1 and found[0]["waiting"] and found[0]["run"] == "slot:0"
    assert page.evaluate("$$('.strip-item img').length") == 0
    page.evaluate("window.kept = $('.strip-item')")
    # Its own call's job: the same frame, filled with what it made.
    jobs_are(page, {"j0": run("j0", 1, call="j0"),
                    "jOld": run("jOld", 2, call="jOld", early=True, step=1, for_reply="opOld"),
                    "j1": run("j1", 4, call="j1", early=True, step=1, for_reply="op")})
    found = tiles(page)
    assert [one["run"] for one in found] == ["j1"]
    assert page.evaluate("$('.strip-item') === kept")
    assert page.evaluate("$('.strip-item img').alt") == "@image.4"


def test_a_call_being_written_has_a_frame_for_each_picture_of_the_threads_batch(page):
    writing(page, 'Three. <macro name="krea.cat">A ca', plus={"batch_size": 3})
    found = tiles(page)
    assert [one["key"] for one in found] == ["c0:1", "c0:2", "c0:3"]
    assert all(one["waiting"] for one in found)
    page.evaluate("window.kept = $$('.strip-item')")
    # Its job, started as it was written, makes the same three: no frame added or redrawn.
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=1, state="running", state_text="Running", over=False,
                               early=True, step=1, for_reply="op", batch={"size": 3, "count": 1})})
    assert [one["run"] for one in tiles(page)] == ["j1", "j1", "j1"]
    assert page.evaluate("$$('.strip-item').every((item, at) => item === kept[at])")
    # That reply was stopped, not saved; the next one, at the same place, has its own row --
    # nothing of the first's -- and a video macro's call makes one video, whatever the batch.
    writing(page, 'A clip. <macro name="ltx.move">It ru', plus={"batch_size": 3}, op="op2")
    found = tiles(page)
    assert [one["key"] for one in found] == ["c0:1"] and found[0]["run"] == "slot:0"
    assert "Waiting for video" in found[0]["words"]
    assert page.evaluate("!kept.some((item) => item.isConnected)")


def test_a_waiting_frame_is_the_same_square_whatever_size_its_run_says(page):
    writing(page, 'One. <macro name="krea.cat">A cat</macro>')
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=1, state="queued", state_text="Waiting", over=False,
                               early=True, step=1, for_reply="op")})
    page.evaluate("window.kept = [$('.strip-item'), $('.strip-wait'), $('.strip-wait-words')]")
    # Its cell, which no size of a macro's or a run's changes (docs/28 §105).
    box = """(() => { const r = $('.strip-wait').getBoundingClientRect();
        return [Math.round(r.width), Math.round(r.height)]; })()"""
    before = page.evaluate(box)
    assert before[0] == before[1] > 0
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=2, state="running", state_text="Running", over=False,
                               early=True, step=1, for_reply="op", size={"width": 600, "height": 900})})
    found = page.evaluate("""() => ({same: $('.strip-item') === kept[0] && $('.strip-wait') === kept[1]
            && $('.strip-wait-words') === kept[2],
        state: $('.strip-item').dataset.state})""")
    assert found == {"same": True, "state": "wait|image"}
    assert page.evaluate(box) == before


# Pictures of three shapes, drawn as the page would be served them.
SHAPES = """() => { const drawn = (width, height) => { const canvas = document.createElement('canvas');
        canvas.width = width; canvas.height = height; const pen = canvas.getContext('2d');
        pen.fillStyle = '#2a9d8f'; pen.fillRect(0, 0, width, height);
        pen.strokeStyle = '#e76f51'; pen.lineWidth = 12; pen.strokeRect(6, 6, width - 12, height - 12);
        return canvas.toDataURL(); };
    const made = {j1: drawn(1050, 450), j2: drawn(450, 1050), j3: drawn(600, 600)};
    fake.picture = (address) => Promise.resolve(made[/output\\/(j\\d)/.exec(address)[1]]); }"""
CELLS = """() => $$('.strip-item').map((item) => { const cell = item.querySelector('.job-frame').getBoundingClientRect();
    const media = item.querySelector('.job-frame > img, .job-frame > video');
    const box = media.getBoundingClientRect();
    const scale = Math.min(box.width / media.naturalWidth, box.height / media.naturalHeight);
    return {cell: [Math.round(cell.width), Math.round(cell.height)], fit: getComputedStyle(media).objectFit,
            fills: Math.round(box.width) === Math.round(cell.width) && Math.round(box.height) === Math.round(cell.height),
            drawn: [Math.round(media.naturalWidth * scale), Math.round(media.naturalHeight * scale)]}; })"""


def three_shapes(page, height=120):
    page.evaluate("openPlus()")
    page.evaluate("forgeAssistant.plus.setGalleryHeight(%d)" % height)
    page.evaluate(SHAPES)
    sizes = {"j1": (2520, 1080), "j2": (1080, 2520), "j3": (1024, 1024)}
    jobs = {name: run(name, at, call=name) for at, name in enumerate(sizes, start=1)}
    for name, (width, height) in sizes.items():
        jobs[name]["outputs"][0].update(width=width, height=height)
    calls = " ".join('<macro name="krea.cat">a cat</macro>' for _ in jobs)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": jobs}, [{"index": 0, "role": "user", "text": "Three shapes."},
                                     {"index": 1, "role": "assistant", "text": "Here they are, all three. " + calls,
                                      "plus_jobs": list(jobs)}]])
    page.wait_for_function("$$('.strip-item img').length === 3 && $$('.strip-item img').every((one) => one.naturalWidth)")


def test_every_picture_is_whole_in_a_square_cell_whatever_its_shape(page):
    """2026-12-23: "an image that is 21:9 should be a very wide image in a square cell,
    leaving bars on the top and bottom" (docs/28 §105)."""
    three_shapes(page)
    found = page.evaluate(CELLS)
    assert [one["cell"] for one in found] == [[120, 120]] * 3
    assert all(one["fit"] == "contain" and one["fills"] for one in found)
    # The wide one has its bars over and under, the tall one at its sides, the square none.
    assert [one["drawn"] for one in found] == [[120, 51], [51, 120], [120, 120]]


def test_a_picture_that_came_keeps_its_frame_until_it_has_loaded(page):
    """2026-12-21: "it should never disappear": the frame stays in front of the picture
    until the picture can be seen, so the tile is never empty between them."""
    page.evaluate("""() => { fake.picture = (address) => new Promise((resolve) => {
        window.letPicture = () => resolve(window.GIF); }); }""")
    writing(page, 'One. <macro name="krea.cat">A cat</macro>')
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=1, state="running", state_text="Running", over=False,
                               early=True, step=1, for_reply="op")})
    before = page.evaluate("""() => { window.kept = $('.strip-item');
        return Math.round($('.strip-item').getBoundingClientRect().height); }""")
    jobs_are(page, {"j1": run("j1", 5, call="j1", early=True, step=1, for_reply="op")})
    page.wait_for_function("typeof window.letPicture === 'function'")
    held = page.evaluate("""() => { const item = $('.strip-item');
        return {same: item === kept, arriving: item.classList.contains('arriving'),
                frame: !!item.querySelector('.strip-face .strip-wait'),
                hidden: getComputedStyle(item.querySelector('.job-out')).opacity === '0',
                tall: Math.round(item.getBoundingClientRect().height)}; }""")
    assert held == {"same": True, "arriving": True, "frame": True, "hidden": True, "tall": before}
    page.evaluate("letPicture()")
    page.wait_for_function("!$('.strip-item').classList.contains('arriving')")
    shown = page.evaluate("""() => { const item = $('.strip-item');
        return {same: item === kept, frame: !!item.querySelector('.strip-face'),
                waiting: item.classList.contains('waiting'),
                seen: getComputedStyle(item.querySelector('.job-out')).opacity,
                tall: Math.round(item.getBoundingClientRect().height)}; }""")
    assert shown == {"same": True, "frame": False, "waiting": False, "seen": "1", "tall": before}


def test_a_picture_that_cannot_be_loaded_takes_its_frames_place_said_so(page):
    page.evaluate("""() => { fake.picture = () => Promise.reject(new Error('gone')); }""")
    writing(page, 'One. <macro name="krea.cat">A cat</macro>')
    jobs_are(page, {"j1": job(id="j1", call="j1", seq=1, state="running", state_text="Running", over=False,
                               early=True, step=1, for_reply="op")})
    jobs_are(page, {"j1": run("j1", 5, call="j1", early=True, step=1, for_reply="op")})
    found = page.evaluate("""() => { const item = $('.strip-item');
        return {arriving: item.classList.contains('arriving'), frame: !!item.querySelector('.strip-face'),
                note: (item.querySelector('.job-out.missing .note') || {}).textContent || ''}; }""")
    assert found == {"arriving": False, "frame": False, "note": "Picture unavailable"}


RESUME = r"""
(() => { const serve = window.serve; window.serve = (method, path, body) => {
    if (path === '/plus/resume' && method === 'POST') return {ok: true, resumed: true};
    if (path === '/plus/ready' && method === 'POST') return {ok: true, started: false, why: 'busy'};
    return serve(method, path, body); }; })();
"""


def test_a_paused_thread_opened_in_the_panel_or_the_studio_goes_on_once(page):
    page.add_script_tag(content=RESUME)
    page.evaluate("""(held) => { window.answers.jobs = {ok: true, jobs: [held], busy: false}; }""",
                  job(id="j1", state="queued", state_text="Waiting", over=False, held=True, status=HELD_PICTURES))
    page.evaluate("openPlus()")
    settle(page, 150)
    # The room asks /ready of an opening, never /resume.
    assert page.evaluate("requests('POST', '/plus/resume').length") == 0
    # A place that is not the room (`readies` off), opening a thread whose pictures wait.
    page.evaluate("""() => { const cards = forgeAssistant.plus.current().cards;
        cards.owner.readies = false; cards.opened = null; fake.announce(); }""")
    page.wait_for_function("requests('POST', '/plus/resume').length === 1")
    assert page.evaluate("requests('POST', '/plus/resume')[0][3]") == {"character": "Ada", "thread": "t1"}
    page.evaluate("fake.announce()")
    settle(page, 150)
    assert page.evaluate("requests('POST', '/plus/resume').length") == 1


def test_a_paused_reply_opened_goes_on_and_a_thread_left_on_screen_stays_held(page):
    page.add_script_tag(content=RESUME)
    page.evaluate("openPlus()")
    settle(page, 150)
    page.evaluate("""() => { const cards = forgeAssistant.plus.current().cards;
        cards.owner.readies = false; }""")
    settle(page, 150)
    # On screen when the message was sent elsewhere: its reply pauses, and nothing goes on.
    page.evaluate("""(status) => { fake.view.operation = {id: 'op', terminal: false, targetIndex: 2,
            text: 'Half a', thinking: '', status: status};
        fake.announce(); }""", HELD_REPLY)
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/resume').length") == 0
    # Opened again: it goes on.
    page.evaluate("""() => { forgeAssistant.plus.current().cards.opened = null; fake.announce(); }""")
    page.wait_for_function("requests('POST', '/plus/resume').length === 1")


# -- the details with the message's actions, on a tap of the message (docs/28 §98.1) -- #

DETAILS = """() => $$('.job').map((card) => {
    const seen = (node) => !!node && node.getClientRects().length > 0;
    return {shown: card.hasAttribute('data-details'), head: seen(card.querySelector('.job-head')),
            state: seen(card.querySelector('.job-state')),
            buttons: [...card.querySelectorAll('.job-act')].filter((b) => b.offsetParent !== null).length > 0,
            gallery: seen(card.querySelector('.job-strip'))}; })"""

HIDDEN = {"shown": False, "head": False, "state": False, "buttons": False, "gallery": True}
SHOWN = {"shown": True, "head": True, "state": True, "buttons": True, "gallery": True}

# Which messages show their actions, by their place in the thread.
ACTIONS = """() => $$('.bubble').filter((node) => [...node.children].some((child) =>
    child.classList.contains('actions'))).map((node) => Number(node.dataset.index))"""


def tap_words(page, index):
    spot = page.evaluate("""(index) => { const words = $(`.bubble[data-index="${index}"] .text`);
        words.scrollIntoView({block: 'nearest'});
        const r = words.getBoundingClientRect();
        return {x: r.left + 6, y: r.top + r.height / 2}; }""", index)
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 150)


def test_a_replys_details_show_and_hide_with_its_actions_on_a_tap_of_its_card(page):
    three(page)
    assert page.evaluate(DETAILS) == [HIDDEN]
    assert page.evaluate(ACTIONS) == []
    show_details(page)
    assert page.evaluate(DETAILS) == [SHOWN]
    assert page.evaluate(ACTIONS) == [1]
    # Kept through a redraw, and a run tapped.
    page.evaluate("setPlus(fake.view.conversation.plus)")
    settle(page, 150)
    assert page.evaluate(DETAILS) == [SHOWN]
    tap_tile(page, "j5")
    assert page.evaluate(DETAILS) == [SHOWN]
    assert page.evaluate(ACTIONS) == [1]
    # The next tap on the card puts both away.
    show_details(page)
    assert page.evaluate(DETAILS) == [HIDDEN]
    assert page.evaluate(ACTIONS) == []


def test_a_tap_on_the_replys_words_shows_its_actions_and_its_cards_details(page):
    """2026-12-21: "tapping anybody of the message causes the options to appear ... The reply
    and the message media gallery options should show / hide at the same time"."""
    three(page)
    tap_words(page, 1)
    assert page.evaluate(ACTIONS) == [1]
    assert page.evaluate(DETAILS) == [SHOWN]
    tap_words(page, 1)
    assert page.evaluate(ACTIONS) == []
    assert page.evaluate(DETAILS) == [HIDDEN]


def test_a_tap_on_a_cards_words_is_a_tap_on_its_message(page):
    three(page)
    show_details(page)
    settle(page, 300)
    spot = page.evaluate("""() => { const r = $('.job .job-state').getBoundingClientRect();
        return {x: r.left + 2, y: r.top + r.height / 2}; }""")
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 400)
    assert page.evaluate(DETAILS) == [HIDDEN]
    assert page.evaluate(ACTIONS) == []


def test_another_message_tapped_puts_the_replys_details_away(page):
    three(page)
    show_details(page)
    assert page.evaluate(ACTIONS) == [1]
    tap_words(page, 0)
    assert page.evaluate(ACTIONS) == [0]
    assert page.evaluate(DETAILS) == [HIDDEN]


def test_a_tap_on_a_tile_or_the_slider_is_theirs_alone(page):
    three(page)
    tap_tile(page, "j5")
    assert page.evaluate(DETAILS) == [HIDDEN]
    assert page.evaluate(ACTIONS) == []
    assert [one["current"] for one in tiles(page)] == [False, True, False]
    spot = page.evaluate("""() => { const r = $('.strip-size-input').getBoundingClientRect();
        return {x: r.left + r.width / 2, y: r.top + r.height / 2}; }""")
    page.mouse.click(spot["x"], spot["y"])
    settle(page, 400)
    assert page.evaluate(DETAILS) == [HIDDEN]
    assert page.evaluate(ACTIONS) == []


def test_a_double_tap_on_the_card_is_one_tap(page):
    three(page)
    spot = page.evaluate("""() => { const box = $('.job').getBoundingClientRect();
        return {x: box.left + 4, y: box.top + Math.min(box.height / 2, 60)}; }""")
    page.mouse.dblclick(spot["x"], spot["y"])
    settle(page, 400)
    assert page.evaluate(DETAILS) == [SHOWN]
    assert page.evaluate(ACTIONS) == [1]


def test_a_card_waiting_for_run_shows_its_details_always(page):
    three(page, jobs={"j1": job(id="j1", state="proposed", state_text="Waiting for Run", over=False)},
          ids=("j1",))
    found = page.evaluate(DETAILS)[0]
    assert found["head"] and found["state"] and found["buttons"]
    # Its message opened and put away: what it shows stays.
    show_details(page)
    assert page.evaluate(ACTIONS) == [1]
    assert {**page.evaluate(DETAILS)[0], "shown": False} == found
    settle(page, 300)
    show_details(page)
    assert page.evaluate(ACTIONS) == []
    assert page.evaluate(DETAILS)[0] == found
