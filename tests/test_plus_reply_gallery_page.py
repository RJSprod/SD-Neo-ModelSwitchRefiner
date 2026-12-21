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

The room is drawn as ``test_plus_page`` draws it.
"""
from __future__ import annotations

from test_plus_page import browser, job, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import OUT, run

TEXT = ('Here they are. <macro name="krea.cat">A cat</macro><macro name="krea.cat">A dog</macro>'
        '<macro name="ltx.move">It runs</macro>')
RUNNING_VIDEO = dict(id="j6", call="j6", macro="ltx.move", kind="video", lane="wangp", seq=3,
                     state="running", state_text="Running", over=False, outputs=[])
HELD_REPLY = "Paused: a message in another conversation goes first. It goes on when you open this one."
HELD_PICTURES = "Waiting: a message in another conversation goes first"


def three(page, jobs=None, ids=("j1", "j5", "j6")):
    page.evaluate("openPlus()")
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
        fake.announce(); }""", run("j1", 1, early=True, step=1))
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
