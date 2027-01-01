"""Conversation+'s room keeps up in a long thread, in Chromium (docs/28 §135).

2027-01-01, the user: "I am still getting very bad performance when opening the edit for any
particular image, or just scrolling around, or after I submit, the replies come in but the UI
draws slowly or locks up, so I can't actually do other actions before the reply is complete."
And: "while images are being generated the UI is slow, like hard to interact with, i ask for
10 images and while they draw, i get scrolled through the gallery to the first as they come
in, and other UI elements are slow".

What was slow was the room drawing everything for anything: every message again for each
revision of the thread, every card for each piece of a reply, the conversation laid out again
for every reply in it, and the whole page's style for the message editor. These hold what each
of those costs now, counted rather than timed.

The room is ``tests/test_plus_page.py``'s, its store handing the thread over as the page's own
does: the same objects until the thread is read again.
"""

from __future__ import annotations

import pytest

from test_plus_edit_retry_page import editor, page  # noqa: F401
from test_plus_edit_retry_page import browser  # noqa: F401
from test_plus_page import settle
from test_plus_row_first_page import ROW

LONG = r"""(turns) => {
    fake.snapshot = function () {
        return Object.assign({}, this.view, {selection: Object.assign({}, this.view.selection),
            draft: Object.assign({}, this.view.draft),
            operation: this.view.operation ? Object.assign({}, this.view.operation) : null});
    };
    const messages = [];
    const jobs = {};
    const one = (id, at, fields) => Object.assign({id, call: id, macro: 'krea.cat', family: 'krea2', kind: 'image',
        state: 'done', state_text: 'Done', status: '', error: '', seq: 3, lane: 'forge', task: '', prompt: 'A cat',
        over: true, started: at, finished: at, batch: {size: 1, count: 1},
        outputs: [{kind: 'image', number: at, url: '/out/' + id}]}, fields || {});
    window.one = one;
    for (let turn = 0; turn < turns; turn += 1) {
        messages.push({index: messages.length, role: 'user', text: 'Cats, ' + turn, active: 0});
        const ids = [0, 1, 2, 3].map((n) => 'j' + (turn * 4 + n));
        ids.forEach((id, n) => { jobs[id] = one(id, turn * 4 + n + 1); });
        messages.push({index: messages.length, role: 'assistant', text: 'Here are cats ' + turn + '.', active: 0,
                       versions: ['x'], plus_jobs: ids});
    }
    fake.view.conversation = Object.assign({}, fake.view.conversation, {messages,
        conversation: {character: 'Ada', thread_id: 't1', title: 'Cats', revision: 1},
        plus: {on: true, jobs, busy: false}});
    // The thread read again: new objects, which mostly say the same.
    window.read = (change) => {
        const next = JSON.parse(JSON.stringify(fake.view.conversation));
        next.conversation.revision += 1;
        if (change) change(next);
        fake.view.conversation = next;
        fake.announce();
    };
}"""


@pytest.fixture()
def room(page):
    page.evaluate(LONG, 12)
    page.evaluate("openPlus()")
    settle(page, 200)
    return page


def counter(page):
    """How many times the page has been laid out: counted from here, by one session held
    open -- each new one starts again from none."""
    session = page.context.new_cdp_session(page)
    session.send("Performance.enable")

    def layouts():
        return {one["name"]: one["value"] for one in session.send("Performance.getMetrics")["metrics"]}["LayoutCount"]

    return layouts


def test_a_new_revision_keeps_every_message_that_is_the_same(room):
    room.evaluate("$$('.bubble').forEach((node, at) => { node.mark = at; })")
    asked = room.evaluate("calls.filter((c) => c[0] === 'picture').length")
    # A picture came: its job, and the line its reply gains, which shows nowhere.
    room.evaluate("""() => read((next) => { next.messages[21].text += '\\n[@image.90 made by @krea.cat]';
        next.messages[21].plus_jobs.push('n1'); next.plus.jobs.n1 = one('n1', 90); })""")
    settle(room)
    found = room.evaluate("""() => ({marks: $$('.bubble').map((node) => node.mark),
        words: $$('.bubble .text')[21].textContent.trim(),
        tiles: $$('.bubble')[21].querySelectorAll('.strip-item').length})""")
    assert found["marks"] == list(range(24))
    assert found["words"] == "Here are cats 10." and found["tiles"] == 5
    assert room.evaluate("calls.filter((c) => c[0] === 'picture').length") - asked <= 1


@pytest.mark.parametrize("change, at", [
    ("next.messages[2].attachment = {url: '/pic/2', available: true}", 2),
    ("next.messages[3].text = 'Other words.'", 3),
    ("next.messages[3].active = 1", 3),
])
def test_a_message_that_is_another_is_drawn_again(room, change, at):
    room.evaluate("$$('.bubble').forEach((node, place) => { node.mark = place; })")
    room.evaluate("(change) => read(new Function('next', change))", change)
    settle(room)
    marks = room.evaluate("$$('.bubble').map((node) => node.mark === undefined ? null : node.mark)")
    assert marks == [None if place == at else place for place in range(24)]


def test_a_message_kept_says_how_many_versions_it_has_now(room):
    room.evaluate("$$('.bubble')[23].mark = 1")
    room.evaluate("read((next) => { next.messages[23].versions = ['x', 'y', 'z']; })")
    settle(room)
    assert room.evaluate("[$$('.bubble')[23].mark, $$('.bubble')[23].querySelector('.count').textContent]") == [1, "1/3"]


def test_the_actions_shown_are_the_thread_s_as_it_is_now(room):
    """Delete from here counts the messages after it: drawn for the revision it stands in."""
    room.evaluate("$('.bubble[data-row=\"20\"] .text').click()")
    room.evaluate("$('.bubble[data-row=\"20\"] .actions').mark = 1")
    room.evaluate("read((next) => next.messages.push({index: 24, role: 'user', text: 'More.', active: 0}))")
    settle(room)
    found = room.evaluate("""() => { const bar = $('.bubble[data-row="20"] .actions');
        bar.querySelector('.delete_from').click(); return [bar.mark || 0, bar.querySelector('.delete_from').textContent]; }""")
    assert found == [0, "Delete 5? Press again"]


@pytest.mark.parametrize("does", [
    "read((next) => next.messages.push({index: 24, role: 'user', text: 'More.', active: 0}))",
    "read((next) => { next.plus.jobs.j40 = one('j40', 40, {state: 'failed', error: 'No.', outputs: [], seq: 9}); })",
    "forgeAssistant.plus.setGalleryHeight(150)",
])
def test_what_changes_in_one_place_lays_the_conversation_out_a_few_times(room, does):
    layouts = counter(room)
    before = layouts()
    room.evaluate(does)
    room.evaluate("new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    # It was four times for every reply in the thread: 48 and more here.
    assert 0 < layouts() - before <= 6


def test_a_thread_is_opened_without_a_layout_a_reply(page):
    page.evaluate(LONG, 30)
    layouts = counter(page)
    before = layouts()
    page.evaluate("openPlus()")
    assert page.evaluate("$$('.job-strip').length") == 30
    assert 0 < layouts() - before <= 12


# -- a reply being written ----------------------------------------------------------- #


WRITE = """() => { fake.view.operation = {id: 'op', terminal: false, targetIndex: 24, targetKind: 'append', text: 'So',
    thinking: '', phase: 'generating', status: 'Writing…'}; fake.announce(); }"""


def test_pieces_that_come_faster_than_they_are_drawn_are_drawn_together(room):
    room.evaluate(WRITE)
    settle(room, 300)
    room.evaluate("""() => { window.drawn = 0; new MutationObserver(() => { window.drawn += 1; })
        .observe($('.bubble[data-row="24"] .text'), {childList: true}); }""")
    took = room.evaluate("""async () => { for (let n = 0; n < 40; n += 1) {
        fake.view.operation.text += ' and'; fake.announce(); await new Promise((next) => setTimeout(next, 1)); } }""")
    assert took is None
    settle(room, 400)
    found = room.evaluate("[window.drawn, $('.bubble[data-row=\"24\"] .text').textContent.trim()]")
    assert found[1] == "So" + " and" * 40
    assert 1 <= found[0] <= 15


def test_anything_but_more_words_is_drawn_at_once(room):
    room.evaluate(WRITE)
    found = room.evaluate("""() => { const before = [];
        fake.view.operation.text += ' far'; fake.announce();
        // Held: a piece a moment after the last. The reply's end is not.
        before.push($('.bubble[data-row="24"] .text').textContent.trim());
        const words = fake.view.operation.text;
        fake.view.operation = null;
        read((next) => next.messages.push({index: 24, role: 'assistant', text: words, active: 0, versions: [words]}));
        before.push($('.bubble[data-row="24"] .text').textContent.trim(), $('.send').textContent);
        return before; }""")
    assert found == ["So", "So far", "Send"]
    # And nothing held back then is drawn over it.
    settle(room, 300)
    assert room.evaluate("$$('.bubble.provisional').length") == 0


def test_a_piece_paints_no_card_of_another_message(room):
    room.evaluate(WRITE)
    settle(room, 100)
    room.evaluate("""() => { window.touched = 0; $$('.job').forEach((card) => new MutationObserver((seen) => {
        window.touched += seen.length; }).observe(card, {childList: true, subtree: true, attributes: true})); }""")
    room.evaluate("() => { fake.view.operation.text += ' far'; fake.announce(); }")
    settle(room, 300)
    assert room.evaluate("window.touched") == 0


# -- pictures that come --------------------------------------------------------------- #


TEN = """() => { const ids = Array.from({length: 10}, (_, n) => 'n' + n);
    read((next) => { ids.forEach((id, n) => { next.plus.jobs[id] = one(id, 100 + n, {over: false, outputs: [], finished: 0,
            state: n ? 'queued' : 'running', started: n ? 0 : 1, seq: 1}); });
        next.messages.push({index: 24, role: 'user', text: 'Ten.', active: 0},
            {index: 25, role: 'assistant', text: 'Ten cats.', active: 0, versions: ['x'], plus_jobs: ids}); });
    window.came = (n) => read((next) => { next.plus.jobs['n' + n] = one('n' + n, 100 + n, {seq: 5});
        const after = next.plus.jobs['n' + (n + 1)];
        if (after) Object.assign(after, {state: 'running', started: n + 2, seq: 2});
        next.messages[25].text += '\\n[@image.' + (100 + n) + ' made by @krea.cat]'; }); }"""


@pytest.mark.parametrize("tapped", [False, True])
def test_a_row_scrolled_as_pictures_come_stays_where_it_is_scrolled_to(room, tapped):
    """Ten pictures asked for, one tapped, the row moved along while the rest come: each that
    came took the row to its first."""
    room.evaluate("forgeAssistant.plus.setGalleryHeight(200)")
    room.evaluate(TEN)
    settle(room, 200)
    spot = room.evaluate("""() => { const r = $('.bubble[data-row="25"] .strip-row').getBoundingClientRect();
        return [r.left + r.width / 2, r.top + r.height / 2]; }""")
    room.mouse.move(*spot)
    if tapped:
        room.mouse.click(*spot)
        settle(room, 450)
        assert room.evaluate("forgeAssistant.plus && $$('.bubble[data-row=\"25\"] .strip-item.current').length") == 1
    seen = []
    for at in range(5):
        room.mouse.wheel(60, 0)
        settle(room, 120)
        seen.append(room.evaluate("$('.bubble[data-row=\"25\"] .strip-row').scrollLeft"))
        room.evaluate("(at) => came(at)", at)
        seen.append(room.evaluate("$('.bubble[data-row=\"25\"] .strip-row').scrollLeft"))
    settle(room, 400)
    assert seen == sorted(seen) and seen[0] > 0
    assert room.evaluate("$('.bubble[data-row=\"25\"] .strip-row').scrollLeft") >= seen[-1]


def test_the_gallery_is_never_taken_out_of_the_page_as_its_runs_go_on(room):
    room.evaluate(TEN)
    settle(room, 150)
    room.evaluate("""() => { const strip = $('.bubble[data-row="25"] .job-strip'); window.strip = strip; window.gone = 0;
        new MutationObserver((seen) => seen.forEach((one) => [...one.removedNodes].forEach((node) => {
            if (node === strip || (node.contains && node.contains(strip))) window.gone += 1; })))
            .observe($('.transcript'), {childList: true, subtree: true}); }""")
    for at in range(3):
        room.evaluate("(at) => came(at)", at)
        settle(room, 60)
    found = room.evaluate("""() => ({gone, same: $('.bubble[data-row="25"] .job-strip') === strip,
        card: $('.bubble[data-row="25"] .job').dataset.job, state: $('.bubble[data-row="25"] .job').dataset.state,
        pictures: $$('.bubble[data-row="25"] .strip-item .job-out').length,
        acts: $$('.bubble[data-row="25"] .job-act[data-job-act]').map((n) => [n.dataset.jobAct, n.dataset.job])})""")
    assert found["gone"] == 0 and found["same"] is True
    # The card under it is the run being made now, its buttons that run's.
    assert (found["card"], found["state"], found["pictures"]) == ("n3", "running", 3)
    assert found["acts"] == [["cancel", "n3"]]


def test_a_row_put_in_another_place_under_the_hand_goes_back_where_it_was(room):
    """Its message drawn again -- tapped -- while the row is still being scrolled."""
    room.evaluate("forgeAssistant.plus.setGalleryHeight(200)")
    room.evaluate(TEN)
    settle(room, 200)
    spot = room.evaluate("""() => { const r = $('.bubble[data-row="25"] .strip-row').getBoundingClientRect();
        return [r.left + r.width / 2, r.top + r.height / 2]; }""")
    room.mouse.move(*spot)
    room.mouse.wheel(300, 0)
    settle(room, 150)
    was = room.evaluate(ROW, 12)["scroll"]
    assert was > 0
    room.evaluate("$('.bubble[data-row=\"25\"] .text').click()")
    settle(room, 30)
    assert room.evaluate(ROW, 12)["scroll"] >= was


# -- what the page asks for ------------------------------------------------------------ #


def test_the_jobs_are_asked_for_since_the_last_answer(room):
    room.evaluate("""() => { calls.length = 0; answers.jobs = {ok: true, busy: true, at: 'p.7', jobs: Object.values(fake.view.conversation.plus.jobs)};
        read((next) => { next.plus.busy = true; }); }""")
    room.wait_for_function("requests('GET', '/plus/jobs?').length >= 1", timeout=5000)
    room.evaluate("() => { calls.length = 0; answers.jobs = {ok: true, busy: true, at: 'p.9', jobs: []}; }")
    room.wait_for_function("requests('GET', '/plus/jobs?').length >= 2", timeout=7000)
    asked = room.evaluate("requests('GET', '/plus/jobs?').map((c) => c[2].split('&since=')[1] || '')")
    assert asked[:2] == ["p.7", "p.9"]
    # What was not sent again is as it was.
    assert room.evaluate("$$('.job').every((card) => card.dataset.state === 'done')")
    # A reply names a job the page has not got: every one is asked for.
    room.evaluate("() => { calls.length = 0; read((next) => next.messages[23].plus_jobs.push('zz')); }")
    room.wait_for_function("requests('GET', '/plus/jobs?').length >= 1", timeout=5000)
    assert "since" not in room.evaluate("requests('GET', '/plus/jobs?')[0][2]")


# -- the message editor ------------------------------------------------------------------ #


STYLE = """() => { const style = document.createElement('style'); style.textContent = `.mc-message-editor-layer {
    position: fixed; inset: 0; width: auto; height: auto; max-width: none; max-height: none; margin: 0; padding: 0;
    border: 0; } .mc-message-editor { position: fixed; margin: 0; }`; document.head.appendChild(style);
    const other = document.createElement('button'); other.id = 'other'; other.textContent = 'Generate';
    other.style.cssText = 'position: fixed; left: 2px; bottom: 2px'; document.body.appendChild(other);
    other.addEventListener('click', () => { window.pressed = (window.pressed || 0) + 1; }); }"""
EDIT = """() => { $('.bubble[data-row="22"] .text').click(); $('.bubble[data-row="22"] .act.edit').click(); }"""


def test_the_editor_covers_the_page_and_makes_none_of_it_inert(room):
    room.evaluate(STYLE)
    room.evaluate("$('.input').focus()")
    room.evaluate(EDIT)
    settle(room)
    assert editor(room)["open"] is True
    found = room.evaluate("""() => { const dialog = document.querySelector('dialog.mc-message-editor');
        const box = document.querySelector('#other').getBoundingClientRect();
        return {modal: dialog.matches(':modal'), layer: dialog.parentNode.matches(':popover-open'),
                over: document.elementFromPoint(box.left + 4, box.top + 4).className,
                typed: document.activeElement.className}; }""")
    # A modal dialog works out the style of every element of Forge's page, twice.
    assert found == {"modal": False, "layer": True, "over": "mc-message-editor-layer",
                     "typed": "mc-message-editor-text"}
    box = room.evaluate("(() => { const r = document.querySelector('#other').getBoundingClientRect(); "
                        "return [r.left + 4, r.top + 4]; })()")
    room.mouse.click(*box)
    assert room.evaluate("window.pressed || 0") == 0
    assert room.evaluate("document.activeElement.className") == "mc-message-editor-text"
    # Tab goes round inside it, both ways.
    stops = []
    for key in ["Tab"] * 5 + ["Shift+Tab"] * 5:
        room.keyboard.press(key)
        stops.append(room.evaluate("document.activeElement.closest('dialog') ? document.activeElement.className : 'out'"))
    assert "out" not in stops and len(set(stops)) >= 3
    room.keyboard.press("Escape")
    settle(room)
    assert editor(room)["open"] is False
    # Put away, the page is the reader's, and the keyboard is where it was.
    assert room.evaluate("$('.input') === document.querySelector('#mc-plus-room').shadowRoot.activeElement")
    room.mouse.click(*box)
    assert room.evaluate("window.pressed") == 1


def test_without_popovers_the_editor_is_a_modal_dialog_as_before(room):
    room.evaluate("() => { delete HTMLElement.prototype.showPopover; }")
    room.evaluate(EDIT)
    settle(room)
    assert room.evaluate("document.querySelector('dialog.mc-message-editor').matches(':modal')") is True
    room.keyboard.press("Escape")
    settle(room)
    assert editor(room)["open"] is False
