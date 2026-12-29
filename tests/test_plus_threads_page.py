"""The thread switcher in Conversation+'s room: its threads on the pop-over (docs/28 §35).

The user, 2026-12-11: "I also need the ability to manage conversation+ threads in the
conversation+ view." The room is drawn as ``test_plus_page`` draws it, with the real
pop-over; the room's thread list is answered by a stand-in of ``/plus/threads`` -- the
character's Conversation+ threads alone, starred first and then the newest, each with
the revision it is at -- and its commands by a stand-in of the conversation service:
a star against no revision, a rename and a delete refused when the revision they are
sent against is not the thread's.
"""
from __future__ import annotations

import datetime
import time
from pathlib import Path

from test_plus_page import browser, page, settle  # noqa: F401

STYLE = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
NOW = time.time()
OLD = datetime.datetime(2020, 1, 5, 9, 30).timestamp()
DAYS = 86400

LAYER = "document.querySelector('.mc-sheet-layer[data-sheet=\"plus-threads\"]')"

SERVER = r"""(rows) => {
    // The service's side: the character's Conversation+ threads, and its commands.
    window.server = {rows};
    const listed = () => window.server.rows.slice().sort((a, b) =>
        (Number(b.pinned) - Number(a.pinned)) || (b.updated - a.updated));
    const serve = window.serve;
    window.serve = (method, path, body) => {
        if (path.indexOf("/plus/threads?") === 0) {
            if (window.threadsFail) return new Error(window.threadsFail);
            const rows = listed();
            return {ok: true, threads: rows.map((row) => row.thread_id),
                    listed: rows.map((row) => Object.assign({}, row))};
        }
        return serve(method, path, body);
    };
    window.answers.send = (envelope) => {
        const id = envelope.conversation.thread_id;
        const row = window.server.rows.find((one) => one.thread_id === id);
        const done = (extra) => Object.assign({ok: true, resulting_conversation:
            {character: envelope.conversation.character, thread_id: id}}, extra || {});
        if (window.refuse) return {ok: false, error: {code: "SAVE_FAILED", message: window.refuse}};
        if (window.lose) {
            return {ok: false, lost: true, envelope,
                    error: {code: "UNKNOWN", message: "Checking whether your message was sent…"}};
        }
        if (!row) return {ok: false, error: {code: "NOT_FOUND", message: "This conversation was deleted."}};
        if (envelope.action === "set_favourite") {
            row.pinned = !!envelope.payload.favourite;
            return done({favourite: row.pinned, revision: row.revision});
        }
        const expected = envelope.expected_revision || {};
        const legacy = typeof row.revision === "string";
        if (legacy ? expected.kind !== "legacy" || expected.fingerprint !== row.revision
            : expected.kind !== "revision" || expected.value !== row.revision) {
            return {ok: false, error: {code: "STALE_REVISION",
                                       message: "This conversation changed in another window. Your draft is safe."}};
        }
        if (envelope.action === "rename_thread") {
            row.title = envelope.payload.title;
            row.revision = legacy ? 1 : row.revision + 1;
            return done({revision: row.revision});
        }
        if (envelope.action === "delete_thread") {
            if (envelope.payload.confirm_title !== undefined && envelope.payload.confirm_title !== row.title) {
                return {ok: false, error: {code: "STALE_REVISION",
                                           message: "This thread was renamed. Look again before deleting it."}};
            }
            window.server.rows = window.server.rows.filter((one) => one !== row);
            return done({revision: 0});
        }
        return {ok: false, error: {code: "INVALID_INPUT", message: "Not a command here."}};
    };
    // Every request with its deadline; and a command's answer held while asked.
    const request = fake.request.bind(fake);
    fake.request = (path, options) => {
        calls.push(["deadline", path, options && options.deadline]);
        return request(path, options);
    };
    // As the store does with a command it accepts (its `after`): the room's thread read
    // again, and with it the character's threads, which the head draws.
    const fresh = () => listed().map((row) => ({thread_id: row.thread_id, title: row.title,
                                                pinned: !!row.pinned, plus: true}));
    const reread = (outcome) => {
        if (outcome && outcome.ok) {
            const threads = fresh();
            fake.view.conversation.threads = threads;
            Object.keys(window.threads || {}).forEach((id) => { window.threads[id].threads = threads; });
            fake.announce();
        }
        return outcome;
    };
    const send = fake.send.bind(fake);
    fake.send = (envelope) => {
        if (!window.holdSend) return send(envelope).then(reread);
        calls.push(["held", envelope.action]);
        return new Promise((resolve) => {
            window.releaseSend = () => resolve(send(envelope).then(reread));
        });
    };
    // The room on Cats, at the revision the service has it.
    fake.view.conversation.conversation.revision = 4;
    fake.view.conversation.threads = fresh();
    window.plusThreads = rows.map((row) => row.thread_id);
    // The threads the room can be moved to, as the store reads them.
    window.threads = {};
    rows.forEach((row) => {
        window.threads[row.thread_id] = {
            conversation: {character: "Ada", thread_id: row.thread_id, title: row.title, revision: row.revision},
            messages: [{index: 0, role: "user", text: row.title + "?"}],
            threads: fake.view.conversation.threads, plus: {on: true}};
    });
}"""


def rows(**changes):
    """Ada's Conversation+ threads as the service has them: Birds starred, Cats the room's."""
    found = [{"thread_id": "t1", "title": "Cats", "updated": NOW - 60, "pinned": False, "revision": 4},
             {"thread_id": "t3", "title": "Birds", "updated": NOW - DAYS, "pinned": True, "revision": 7},
             {"thread_id": "t5", "title": "Fish market", "updated": NOW - 3 * DAYS, "pinned": False,
              "revision": 2},
             {"thread_id": "t6", "title": "Fish soup", "updated": OLD, "pinned": False, "revision": 1}]
    for row in found:
        row.update(changes.get(row["thread_id"], {}))
    return [row for row in found if row["thread_id"] not in changes.get("gone", ())]


def opened(page, server=None):
    page.evaluate(SERVER, server if server is not None else rows())
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("$('.head .manage-threads').click()")
    page.wait_for_function(f"!!{LAYER} && {LAYER}.querySelectorAll('.mc-plus-thread').length > 0"
                           f" || !!({LAYER} && !{LAYER}.querySelector('.mc-plus-threads-note').hidden"
                           f" && {LAYER}.querySelector('.mc-plus-threads-note').textContent.indexOf('No') === 0)")


LIST = f"""() => {{ const layer = {LAYER}; if (!layer) return null;
    return [...layer.querySelectorAll('.mc-plus-thread')].filter((row) => !row.hidden).map((row) => {{
        const star = row.querySelector('.mc-plus-thread-star');
        const when = row.querySelector('.mc-plus-thread-when');
        const remove = row.querySelector('.mc-plus-thread-delete');
        return {{thread: row.dataset.thread, title: (row.querySelector('.mc-plus-thread-open') || {{}}).textContent,
                star: star.getAttribute('aria-pressed'), when: when ? when.textContent : '',
                here: row.getAttribute('aria-current') === 'true',
                remove: remove ? remove.textContent : null,
                busy: row.getAttribute('aria-busy') === 'true'}}; }}); }}"""


def titles(page):
    return [row["title"] for row in page.evaluate(LIST)]


def press(page, thread, act):
    page.evaluate(f"""([thread, act]) => {LAYER}.querySelector('.mc-plus-thread[data-thread="' + thread + '"] '
        + '[data-act="' + act + '"]').click()""", [thread, act])
    settle(page, 60)


def sent(page):
    return page.evaluate("calls.filter((c) => c[0] === 'send').map((c) => c.slice(1))")


def said(page):
    return page.evaluate(f"""() => {{ const line = {LAYER} && {LAYER}.querySelector('.mc-sheet-message');
        return line && !line.hidden ? line.textContent : ''; }}""")


def listings(page):
    return page.evaluate("calls.filter((c) => c[0] === 'request' && c[2].indexOf('/plus/threads?') === 0).length")


def when(stamp):
    """LLM Studio's way of saying when a thread changed (mc_llm_chat_panel._when)."""
    moment = datetime.datetime.fromtimestamp(stamp)
    today = datetime.date.today()
    if moment.date() == today:
        return f"today {moment:%H:%M}"
    if moment.date() == today - datetime.timedelta(days=1):
        return "yesterday"
    month = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")[moment.month - 1]
    return f"{moment.day} {month}" if moment.year == today.year else f"{moment.day} {month} {moment.year}"


# -- the list ------------------------------------------------------------------------- #


def test_threads_lists_the_rooms_own_threads_starred_first_then_the_newest(page):
    page.evaluate(SERVER, rows())
    page.evaluate("openPlus()")
    settle(page)
    before = listings(page)
    assert page.evaluate("$('.head .manage-threads').textContent") == "Cats"
    page.evaluate("$('.head .manage-threads').click()")
    page.wait_for_function(f"!!{LAYER} && {LAYER}.querySelectorAll('.mc-plus-thread').length === 4")
    found = page.evaluate(f"""() => {{ const layer = {LAYER};
        return {{title: layer.querySelector('.mc-sheet-title').textContent,
                sub: layer.querySelector('.mc-sheet-sub').textContent,
                note: layer.querySelector('.mc-plus-threads-note').hidden,
                find: layer.querySelector('.mc-plus-threads-find').placeholder}}; }}""")
    assert (found["title"], found["sub"]) == ("Threads", "Ada’s Conversation+ threads")
    assert found["note"] is True and found["find"] == "Find a thread by its title"
    listed = page.evaluate(LIST)
    assert [(row["thread"], row["title"], row["star"]) for row in listed] == [
        ("t3", "Birds", "true"), ("t1", "Cats", "false"), ("t5", "Fish market", "false"),
        ("t6", "Fish soup", "false")]
    # When each last changed, as LLM Studio says it; the room's own thread said and marked.
    assert [row["when"] for row in listed] == [
        "Changed yesterday", "Changed " + when(NOW - 60) + " · Open now",
        "Changed " + when(NOW - 3 * DAYS), "Changed 5 Jan 2020"]
    assert [row["here"] for row in listed] == [False, True, False, False]
    assert all(row["remove"] == "Delete" for row in listed)
    # The star is drawn, filled for a favourite and outlined otherwise: no words of its own.
    assert page.evaluate(f"[...{LAYER}.querySelectorAll('.mc-plus-thread-star')].map((star) => "
                         "[star.textContent, star.querySelector('polygon').getAttribute('fill')])") == [
        ["", "currentColor"], ["", "none"], ["", "none"], ["", "none"]]
    # Read once, when asked for, with a deadline: the list of the room's own bank.
    assert listings(page) == before + 1
    assert page.evaluate("calls.filter((c) => c[0] === 'deadline' && c[1].indexOf('/plus/threads') === 0)"
                         ".every((c) => c[2] > 0)") is True


def test_a_thread_with_no_time_says_none_and_no_thread_says_how_to_start_one(page):
    opened(page, rows(t5={"updated": 0}, gone=("t3", "t6")))
    assert [(row["title"], row["when"]) for row in page.evaluate(LIST)] == [
        ("Cats", "Changed " + when(NOW - 60) + " · Open now"), ("Fish market", "")]
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    settle(page)
    opened(page, [])
    assert page.evaluate(LIST) == []
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-threads-note').textContent") == (
        "No Conversation+ threads yet. New thread starts one.")
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-threads-none').hidden") is True


def test_a_time_today_is_said_to_the_minute_in_two_figures(page):
    five_past = datetime.datetime.now().replace(minute=5, second=0, microsecond=0).timestamp()
    opened(page, rows(t5={"updated": five_past}))
    assert [row["when"] for row in page.evaluate(LIST) if row["thread"] == "t5"] == [
        "Changed " + when(five_past)]
    assert when(five_past).endswith(":05")

def test_finding_keeps_the_threads_whose_title_holds_every_word(page):
    opened(page)

    def find(words):
        page.fill(".mc-plus-threads-find", words)
        settle(page, 40)
        return titles(page), page.evaluate(f"!{LAYER}.querySelector('.mc-plus-threads-none').hidden")

    assert find("fish") == (["Fish market", "Fish soup"], False)
    assert find("SOUP fish") == (["Fish soup"], False), "every word, in any order and case"
    assert find("fish birds") == ([], True)
    assert find("") == (["Birds", "Cats", "Fish market", "Fish soup"], False)


def test_what_is_found_stays_found_when_the_list_is_read_again(page):
    opened(page)
    page.fill(".mc-plus-threads-find", "fish")
    settle(page, 40)
    press(page, "t6", "star")
    settle(page, 80)
    assert titles(page) == ["Fish soup", "Fish market"]


def test_a_tap_on_a_title_opens_that_thread_in_the_room_and_puts_the_list_away(page):
    opened(page)
    press(page, "t3", "open")
    assert page.evaluate(f"!{LAYER}") is True
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))") == [["Ada", "t3"]]
    # The room is on it now; the room's own thread asks nothing of the store.
    page.evaluate("$('.head .manage-threads').click()")
    page.wait_for_function(f"!!{LAYER} && {LAYER}.querySelectorAll('.mc-plus-thread').length === 4")
    assert [row["here"] for row in page.evaluate(LIST)] == [True, False, False, False]
    press(page, "t3", "open")
    assert page.evaluate(f"!{LAYER}") is True
    assert len(page.evaluate("calls.filter((c) => c[0] === 'select')")) == 1


# -- the star --------------------------------------------------------------------------- #


def test_the_star_makes_a_thread_a_favourite_and_takes_it_off_again(page):
    opened(page)
    press(page, "t6", "star")
    settle(page, 80)
    assert sent(page) == [["set_favourite", None, {"favourite": True}, None]]
    # The starred come first, once the list is read again.
    assert [(row["title"], row["star"]) for row in page.evaluate(LIST)] == [
        ("Birds", "true"), ("Fish soup", "true"), ("Cats", "false"), ("Fish market", "false")]
    press(page, "t3", "star")
    settle(page, 80)
    assert sent(page)[-1] == ["set_favourite", None, {"favourite": False}, None]
    assert [(row["title"], row["star"]) for row in page.evaluate(LIST)] == [
        ("Fish soup", "true"), ("Cats", "false"), ("Birds", "false"), ("Fish market", "false")]
    # The room's head list is read again with it.
    assert page.evaluate("calls.filter((c) => c[0] === 'request' && c[2].indexOf('/plus/threads?') === 0)"
                         ".length") >= 5


def test_the_star_is_drawn_as_asked_while_its_answer_is_on_its_way(page):
    opened(page)
    page.evaluate("window.holdSend = true")
    press(page, "t5", "star")
    row = [one for one in page.evaluate(LIST) if one["thread"] == "t5"][0]
    assert (row["star"], row["busy"]) == ("true", True)
    # A second press while it is on its way sends nothing more, and the row keeps the keyboard.
    page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread[data-thread=\"t5\"] [data-act=\"star\"]').focus()")
    press(page, "t5", "star")
    assert page.evaluate("calls.filter((c) => c[0] === 'held')") == [["held", "set_favourite"]]
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread[data-thread=\"t5\"] [data-act=\"star\"]')"
                         ".getAttribute('aria-disabled')") == "true"
    # Nor do its row's other presses: its title opens nothing, Rename and Delete wait.
    press(page, "t5", "open")
    press(page, "t5", "rename")
    press(page, "t5", "delete")
    assert page.evaluate(f"!!{LAYER}") is True
    assert page.evaluate("calls.filter((c) => c[0] === 'select').length") == 0
    assert page.evaluate(f"{LAYER}.querySelectorAll('.mc-plus-thread-title').length") == 0
    assert [row["remove"] for row in page.evaluate(LIST) if row["thread"] == "t5"] == ["Delete"]
    page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread[data-thread=\"t5\"] [data-act=\"star\"]').focus()")
    page.evaluate("window.holdSend = false; window.releaseSend()")
    settle(page, 100)
    assert page.evaluate("document.activeElement.closest('.mc-plus-thread').dataset.thread") == "t5"
    assert page.evaluate("document.activeElement.dataset.act") == "star"
    row = [one for one in page.evaluate(LIST) if one["thread"] == "t5"][0]
    assert (row["star"], row["busy"]) == ("true", False)


def test_a_star_that_is_refused_is_drawn_back_and_said(page):
    opened(page)
    page.evaluate("window.refuse = 'The star could not be saved.'")
    # The list read again after the refusal is held on its way: the star is drawn back
    # at once, not by that reading.
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    press(page, "t5", "star")
    settle(page, 80)
    assert [row["star"] for row in page.evaluate(LIST) if row["thread"] == "t5"] == ["false"]
    assert said(page) == "The star could not be saved."
    assert page.evaluate("calls.filter((c) => c[0] === 'logged').map((c) => c.slice(1, 3))") == [
        ["The star could not be saved.", "warn"]]
    page.evaluate("() => { window.hold = ''; window.release(); }")
    settle(page, 80)
    assert [row["star"] for row in page.evaluate(LIST) if row["thread"] == "t5"] == ["false"]


# -- renaming --------------------------------------------------------------------------- #


def test_rename_changes_a_title_in_place(page):
    opened(page)
    press(page, "t5", "rename")
    found = page.evaluate("""() => { const box = document.activeElement;
        return {act: box.dataset.act, value: box.value, from: box.selectionStart, to: box.selectionEnd,
                row: box.closest('.mc-plus-thread').dataset.thread}; }""")
    assert found == {"act": "title", "value": "Fish market", "from": 0, "to": len("Fish market"), "row": "t5"}
    page.keyboard.type("Fish stalls")
    page.keyboard.press("Enter")
    settle(page, 100)
    assert sent(page) == [["rename_thread", None, {"title": "Fish stalls"}, {"kind": "revision", "value": 2}]]
    assert titles(page) == ["Birds", "Cats", "Fish stalls", "Fish soup"]
    assert page.evaluate(f"{LAYER}.querySelectorAll('.mc-plus-thread-title').length") == 0
    assert said(page) == "Renamed to “Fish stalls”."
    # The keyboard back on that row's Rename.
    assert page.evaluate("[document.activeElement.dataset.act, "
                         "document.activeElement.closest('.mc-plus-thread').dataset.thread]") == ["rename", "t5"]


def test_the_keyboard_goes_to_the_row_pressed_and_a_title_being_typed_keeps_its_caret(page):
    opened(page)
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    # Delete pressed on another row, by a press that moves no focus of its own (as Safari's
    # does): the keyboard goes to that Delete, never to a control of the row being renamed.
    press(page, "t6", "delete")
    assert page.evaluate("[document.activeElement.dataset.act, "
                         "document.activeElement.closest('.mc-plus-thread').dataset.thread]") == ["delete", "t6"]
    # Back in the title, the caret in its middle: the list drawn again under it (another
    # thread starred) keeps the box, its words and the caret where they were.
    page.evaluate(f"""() => {{ const box = {LAYER}.querySelector('.mc-plus-thread-title');
        box.focus(); box.setSelectionRange(3, 5); }}""")
    press(page, "t3", "star")
    settle(page, 80)
    assert page.evaluate("""() => { const box = document.activeElement;
        return [box.dataset.act, box.value, box.selectionStart, box.selectionEnd]; }""") == [
        "title", "Fish stalls", 3, 5]


def test_rename_on_another_row_starts_from_that_rows_own_title(page):
    opened(page)
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    # Rename pressed on another row with the first half typed: the first put back as it
    # was, and the other's box holding its own title, all of it chosen to be typed over.
    press(page, "t6", "rename")
    found = page.evaluate("""() => { const box = document.activeElement;
        return {act: box.dataset.act, value: box.value, from: box.selectionStart, to: box.selectionEnd,
                row: box.closest('.mc-plus-thread').dataset.thread,
                boxes: document.querySelectorAll('.mc-plus-thread-title').length}; }""")
    assert found == {"act": "title", "value": "Fish soup", "from": 0, "to": len("Fish soup"), "row": "t6",
                     "boxes": 1}
    assert [row["title"] for row in page.evaluate(LIST) if row["thread"] == "t5"] == ["Fish market"]
    assert sent(page) == []

def test_the_rooms_own_thread_is_renamed_against_the_rooms_newer_reading(page):
    opened(page)
    # A reply was written in the room under the sheet: the room read it at 6, the list at 4.
    page.evaluate("window.server.rows[0].revision = 6; fake.view.conversation.conversation.revision = 6;"
                  " fake.announce()")
    press(page, "t1", "rename")
    page.keyboard.type("Big cats")
    page.keyboard.press("Enter")
    settle(page, 100)
    assert sent(page) == [["rename_thread", None, {"title": "Big cats"}, {"kind": "revision", "value": 6}]]
    assert "Big cats" in titles(page)
    # Renamed again before the room has read it once more: the list's reading (7) is the newer.
    assert page.evaluate("fake.view.conversation.conversation.revision") == 6
    press(page, "t1", "rename")
    page.keyboard.type("Wild cats")
    page.keyboard.press("Enter")
    settle(page, 100)
    assert sent(page)[-1] == ["rename_thread", None, {"title": "Wild cats"}, {"kind": "revision", "value": 7}]
    assert "Wild cats" in titles(page)


def test_escape_and_cancel_put_a_rename_away_and_an_empty_or_same_title_sends_nothing(page):
    opened(page)
    press(page, "t5", "rename")
    page.keyboard.press("Backspace")
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread-save').disabled") is True
    page.keyboard.type("   ")
    page.keyboard.press("Enter")
    settle(page, 60)
    # Drawn again (another thread starred): what was typed stays, and still cannot be saved.
    press(page, "t3", "star")
    settle(page, 80)
    assert page.evaluate(f"[{LAYER}.querySelector('.mc-plus-thread-title').value, "
                         f"{LAYER}.querySelector('.mc-plus-thread-save').disabled]") == ["   ", True]
    page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread-title').focus()")
    # Escape puts the change away, and leaves the list open.
    page.keyboard.press("Escape")
    settle(page, 60)
    assert page.evaluate(f"!!{LAYER}") is True
    assert page.evaluate(f"{LAYER}.querySelectorAll('.mc-plus-thread-title').length") == 0
    assert page.evaluate("document.activeElement.dataset.act") == "rename"
    press(page, "t5", "rename")
    page.keyboard.type("Something else")
    press(page, "t5", "cancel")
    assert "Fish market" in titles(page)
    press(page, "t5", "rename")
    page.keyboard.press("Enter")
    settle(page, 60)
    assert page.evaluate(f"{LAYER}.querySelectorAll('.mc-plus-thread-title').length") == 0
    assert [one for one in sent(page) if one[0] == "rename_thread"] == []
    # And with nothing being renamed, Escape puts the list away.
    page.keyboard.press("Escape")
    settle(page, 60)
    assert page.evaluate(f"!{LAYER}") is True


def test_a_rename_refused_as_stale_is_said_and_the_list_read_again_for_another_press(page):
    opened(page)
    # Renamed elsewhere after the list was read.
    page.evaluate("window.server.rows[2].revision = 3; window.server.rows[2].title = 'Fish market at dawn'")
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    before = listings(page)
    page.keyboard.press("Enter")
    settle(page, 100)
    assert sent(page) == [["rename_thread", None, {"title": "Fish stalls"}, {"kind": "revision", "value": 2}]]
    assert said(page) == "This conversation changed in another window. Your draft is safe."
    assert page.evaluate("calls.filter((c) => c[0] === 'logged').map((c) => c[2])") == ["warn"]
    # Read again, never sent again by itself; the box keeps what was typed.
    assert listings(page) == before + 1 and len(sent(page)) == 1
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread-title').value") == "Fish stalls"
    page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread-save').click()")
    settle(page, 100)
    assert sent(page)[-1] == ["rename_thread", None, {"title": "Fish stalls"}, {"kind": "revision", "value": 3}]
    assert "Fish stalls" in titles(page)


# -- deleting --------------------------------------------------------------------------- #


def test_delete_asks_a_second_press_and_the_first_lapses(page):
    opened(page)
    press(page, "t6", "delete")
    found = [row for row in page.evaluate(LIST) if row["thread"] == "t6"][0]
    assert found["remove"] == "Delete? Press again" and sent(page) == []
    page.wait_for_timeout(1500)
    # Another thread's Delete is a first press of its own.
    press(page, "t5", "delete")
    assert [row["remove"] for row in page.evaluate(LIST)] == ["Delete", "Delete", "Delete? Press again", "Delete"]
    # Back to Fish soup: its three seconds start again from this press.
    press(page, "t6", "delete")
    page.wait_for_timeout(2000)
    assert [row["remove"] for row in page.evaluate(LIST)] == ["Delete", "Delete", "Delete", "Delete? Press again"]
    page.wait_for_timeout(1300)
    assert [row["remove"] for row in page.evaluate(LIST)] == ["Delete"] * 4
    press(page, "t6", "delete")
    press(page, "t6", "delete")
    settle(page, 100)
    assert sent(page) == [["delete_thread", None, {"confirm_title": "Fish soup"}, {"kind": "revision", "value": 1}]]
    assert titles(page) == ["Birds", "Cats", "Fish market"]
    assert said(page) == "“Fish soup” is deleted."
    # The keyboard, on the Delete of a row that has gone, goes to the row now in its place.
    assert page.evaluate("[document.activeElement.dataset.act, "
                         "document.activeElement.closest('.mc-plus-thread').dataset.thread]") == ["open", "t5"]
    # The room stays where it is.
    assert page.evaluate("calls.filter((c) => c[0] === 'select' || c[0] === 'create').length") == 0
    assert page.evaluate(f"!!{LAYER}") is True


def test_a_delete_against_a_title_renamed_since_is_refused_and_the_thread_kept(page):
    opened(page)
    page.evaluate("window.server.rows[3].title = 'Fish stew'")
    press(page, "t6", "delete")
    press(page, "t6", "delete")
    settle(page, 100)
    assert said(page) == "This thread was renamed. Look again before deleting it."
    assert titles(page) == ["Birds", "Cats", "Fish market", "Fish stew"]


def test_deleting_the_thread_the_room_is_on_moves_it_to_the_next_one(page):
    opened(page)
    press(page, "t1", "delete")
    press(page, "t1", "delete")
    settle(page, 150)
    assert sent(page) == [["delete_thread", None, {"confirm_title": "Cats"}, {"kind": "revision", "value": 4}]]
    # Cats was second: the room goes to the one after it, and remembers it.
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))") == [["Ada", "t5"]]
    assert page.evaluate("localStorage.getItem('forge-assistant:/:plus-room-thread:Ada')") == "t5"
    assert titles(page) == ["Birds", "Fish market", "Fish soup"]
    assert [row["here"] for row in page.evaluate(LIST)] == [False, True, False]
    # The last in the list goes to the one before it.
    page.evaluate("fake.select('Ada', 't6')")
    settle(page, 80)
    press(page, "t6", "delete")
    press(page, "t6", "delete")
    settle(page, 150)
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))")[-1] == ["Ada", "t5"]


def test_a_deleted_thread_leaves_the_list_at_once(page):
    opened(page)
    # The list's next reading is held on its way: the row has gone before it lands.
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    press(page, "t6", "delete")
    press(page, "t6", "delete")
    settle(page, 80)
    assert titles(page) == ["Birds", "Cats", "Fish market"]
    page.evaluate("window.hold = null; window.release()")
    settle(page, 80)
    assert titles(page) == ["Birds", "Cats", "Fish market"]


def test_the_bars_switcher_names_the_open_thread_and_its_press_brings_pictures_star_and_delete(page):
    """2026-12-29: "It's a list without any media and no options, just the ability to select"."""
    page.evaluate(FETCHING)
    page.evaluate(SERVER, pictured())
    page.evaluate("openPlus()")
    settle(page)
    switcher = page.locator(".head .manage-threads")
    assert switcher.inner_text().strip() == "Cats"
    assert "star, rename or delete" in switcher.get_attribute("aria-label")
    # The browser's own list, which can hold names alone, is never what is pressed.
    assert page.evaluate("[$('.head .threads').hidden, getComputedStyle($('.head .threads')).display]") == [
        True, "none"]
    assert page.evaluate("$$('.more-menu .manage-threads').length") == 0
    switcher.click()
    page.wait_for_function(f"({STILLS})().t3 && ({STILLS})().t3.length === 2 && ({STILLS})().t3[0][0]")
    drawn = page.evaluate(f"""() => [...{LAYER}.querySelectorAll('.mc-plus-thread')].map((row) =>
        ['.mc-plus-thread-star', '.mc-plus-thread-delete'].every((one) => {{
            const box = row.querySelector(one).getBoundingClientRect(); return box.width > 0 && box.height > 0; }}))""")
    assert drawn == [True] * 4
    assert [len(found) for found in page.evaluate(STILLS).values()] == [2, 2, 0, 0]
    # Another thread chosen there is the name on the bar.
    page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread[data-thread=\"t3\"] .mc-plus-thread-open').click()")
    settle(page, 100)
    assert switcher.inner_text().strip() == "Birds"


def test_the_heads_own_list_follows_a_rename_a_star_and_a_delete(page):
    head = "() => [...$$('.head .threads option')].map((option) => option.textContent)"
    opened(page)
    asked = listings(page)
    assert page.evaluate(head) == ["Birds", "Cats", "Fish market", "Fish soup"]
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    page.keyboard.press("Enter")
    settle(page, 100)
    assert page.evaluate(head) == ["Birds", "Cats", "Fish stalls", "Fish soup"]
    press(page, "t6", "star")
    settle(page, 100)
    assert page.evaluate(head) == ["Birds", "Fish soup", "Cats", "Fish stalls"]
    press(page, "t5", "delete")
    press(page, "t5", "delete")
    settle(page, 100)
    assert page.evaluate(head) == ["Birds", "Fish soup", "Cats"]
    # Drawn from the store's reading of the room's thread after each change: the head
    # asks for no list of its own, and the sheet's one reading a change is all.
    assert listings(page) - asked == 3

def test_a_room_moved_to_another_character_meanwhile_is_left_where_it_is(page):
    opened(page)
    page.evaluate("window.holdSend = true")
    press(page, "t1", "delete")
    press(page, "t1", "delete")
    # LLM Studio's tab moves the room to Bo while the delete is on its way.
    page.evaluate("fake.view.selection = {character: 'Bo', thread: 'b1', epoch: 'e-b1'}; fake.announce()")
    settle(page)
    page.evaluate("window.holdSend = false; window.releaseSend()")
    settle(page, 150)
    assert said(page) == "“Cats” is deleted."
    assert page.evaluate("calls.filter((c) => c[0] === 'select' || c[0] === 'create')") == []


def test_a_thread_kept_in_an_older_file_is_renamed_against_its_fingerprint(page):
    opened(page, rows(t5={"revision": "f00dfeed"}))
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    page.keyboard.press("Enter")
    settle(page, 100)
    assert sent(page) == [["rename_thread", None, {"title": "Fish stalls"},
                           {"kind": "legacy", "fingerprint": "f00dfeed"}]]
    assert "Fish stalls" in titles(page)


def test_deleting_the_last_thread_left_starts_a_new_one(page):
    opened(page, rows(gone=("t3", "t5", "t6")))
    # The service lists a new thread once it has made it: when the command's answer comes.
    page.evaluate("""() => { const create = fake.createThread.bind(fake);
        fake.createThread = (character, options) => create(character, options).then((outcome) => {
            window.server.rows.push({thread_id: "t9", title: "New", updated: Date.now() / 1000,
                                     pinned: false, revision: 1});
            return outcome;
        }); }""")
    press(page, "t1", "delete")
    press(page, "t1", "delete")
    settle(page, 200)
    assert page.evaluate("calls.filter((c) => c[0] === 'create').map((c) => c.slice(1))") == [
        ["Ada", {"plus": True}]]
    assert page.evaluate("fake.view.selection.thread") == "t9"
    # The list read again once the room is on it: the new thread is there, the room's.
    assert [(row["title"], row["here"]) for row in page.evaluate(LIST)] == [("New", True)]


# -- nothing held open ------------------------------------------------------------------ #


def test_nothing_is_asked_after_the_list_is_put_away(page):
    opened(page)
    asked = listings(page)
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    page.wait_for_timeout(3500)
    assert listings(page) == asked
    assert page.evaluate("calls.filter((c) => c[0] === 'deadline').every((c) => c[2] > 0)") is True


def test_a_list_that_cannot_be_read_says_so(page):
    page.evaluate(SERVER, rows())
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("window.threadsFail = 'Your threads could not be read.'")
    page.evaluate("$('.head .manage-threads').click()")
    settle(page, 120)
    assert said(page) == "Your threads could not be read."
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-threads-note').hidden") is True
    assert page.evaluate("calls.filter((c) => c[0] === 'logged').map((c) => c.slice(1, 3))") == [
        ["Your threads could not be read.", "warn"]]


# -- more of the list ------------------------------------------------------------------- #


def test_threads_again_brings_the_open_list_and_reads_it_afresh_once_shut(page):
    opened(page)
    asked = listings(page)
    page.evaluate("$('.head .manage-threads').click()")
    settle(page, 60)
    assert page.evaluate("document.querySelectorAll('.mc-sheet-layer[data-sheet=\"plus-threads\"]').length") == 1
    assert listings(page) == asked
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    settle(page, 60)
    page.evaluate("$('.head .manage-threads').click()")
    page.wait_for_function(f"!!{LAYER} && {LAYER}.querySelectorAll('.mc-plus-thread').length === 4")
    assert listings(page) == asked + 1


def test_the_list_says_it_is_loading_until_it_is_read(page):
    page.evaluate(SERVER, rows())
    # The room's own reading of its bank has not come either.
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("$('.head .manage-threads').click()")
    settle(page, 80)
    note = f"[{LAYER}.querySelector('.mc-plus-threads-note').hidden, " \
           f"{LAYER}.querySelector('.mc-plus-threads-note').textContent, " \
           f"{LAYER}.querySelectorAll('.mc-plus-thread').length]"
    assert page.evaluate(note) == [False, "Loading your threads…", 0]
    page.evaluate("window.hold = null; window.release()")
    page.wait_for_function(f"{LAYER}.querySelectorAll('.mc-plus-thread').length === 4")
    assert page.evaluate(note)[0] is True


def test_without_a_character_threads_says_whom_first(page):
    page.evaluate(SERVER, rows())
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("fake.view.selection = {character: '', thread: '', epoch: 'e0'}; fake.announce()")
    settle(page)
    asked = listings(page)
    page.evaluate("$('.head .manage-threads').click()")
    settle(page, 100)
    assert page.evaluate(f"!!{LAYER}") is False
    assert page.evaluate("$('.status .line').textContent") == (
        "Choose who you are talking to in LLM Studio's Conversation first.")
    assert listings(page) == asked


def test_an_earlier_reading_that_lands_after_a_later_one_is_not_drawn(page):
    opened(page)
    # The reading after Fish market's star is held on its way, as the room's own is.
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    press(page, "t5", "star")
    settle(page, 60)
    page.evaluate("window.first = window.release; window.hold = null")
    # Fish soup starred meanwhile, and its reading lands first.
    press(page, "t6", "star")
    settle(page, 80)
    now = [("Birds", "true"), ("Fish market", "true"), ("Fish soup", "true"), ("Cats", "false")]
    assert [(row["title"], row["star"]) for row in page.evaluate(LIST)] == now
    page.evaluate("window.first()")
    settle(page, 80)
    assert [(row["title"], row["star"]) for row in page.evaluate(LIST)] == now


def test_a_thread_of_another_character_is_not_opened_in_the_room(page):
    opened(page)
    # LLM Studio's tab moved the room to Bo while the list was open.
    page.evaluate("fake.view.selection = {character: 'Bo', thread: 'b1', epoch: 'e-b1'}; fake.announce()")
    settle(page)
    press(page, "t5", "open")
    assert page.evaluate(f"!{LAYER}") is True
    assert page.evaluate("calls.filter((c) => c[0] === 'select')") == []


# -- more of renaming ------------------------------------------------------------------- #


def test_ctrl_enter_saves_a_title_and_an_enter_ending_a_composition_does_not(page):
    opened(page)
    press(page, "t6", "rename")
    page.keyboard.type("Fish stew")
    # An Enter that ends an input method's composition is the composition's.
    page.evaluate("document.activeElement.dispatchEvent(new KeyboardEvent('keydown', "
                  "{key: 'Enter', isComposing: true, bubbles: true, cancelable: true}))")
    settle(page, 60)
    assert sent(page) == []
    page.keyboard.press("Control+Enter")
    settle(page, 100)
    assert sent(page) == [["rename_thread", None, {"title": "Fish stew"}, {"kind": "revision", "value": 1}]]
    assert "Fish stew" in titles(page)


def test_a_title_on_its_way_can_be_neither_typed_over_nor_put_away(page):
    opened(page)
    page.evaluate("window.holdSend = true")
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    page.keyboard.press("Enter")
    settle(page, 60)
    assert page.evaluate("calls.filter((c) => c[0] === 'held')") == [["held", "rename_thread"]]
    box = f"{LAYER}.querySelector('.mc-plus-thread-title')"
    assert page.evaluate(f"[{box}.readOnly, {box}.value, document.activeElement === {box}]") == [
        True, "Fish stalls", True]
    page.keyboard.type("!")
    press(page, "t5", "cancel")
    press(page, "t5", "save")
    assert page.evaluate(f"[{box}.readOnly, {box}.value]") == [True, "Fish stalls"]
    assert page.evaluate("calls.filter((c) => c[0] === 'held')") == [["held", "rename_thread"]]
    page.evaluate("window.holdSend = false; window.releaseSend()")
    settle(page, 100)
    assert titles(page)[2] == "Fish stalls" and said(page) == "Renamed to “Fish stalls”."


def test_a_thread_being_renamed_that_leaves_the_list_leaves_escape_to_the_list(page):
    opened(page)
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    # Deleted elsewhere: the list, read again after another star, no longer holds it.
    page.evaluate("window.server.rows = window.server.rows.filter((row) => row.thread_id !== 't5')")
    press(page, "t3", "star")
    settle(page, 80)
    assert titles(page) == ["Cats", "Birds", "Fish soup"]
    page.keyboard.press("Escape")
    settle(page, 60)
    assert page.evaluate(f"!{LAYER}") is True


def test_a_thread_whose_revision_could_not_be_read_is_neither_renamed_nor_deleted(page):
    opened(page, rows(t5={"revision": None}))
    press(page, "t5", "rename")
    page.keyboard.type("Fish stalls")
    page.keyboard.press("Enter")
    settle(page, 80)
    assert sent(page) == []
    assert said(page) == "That thread could not be read just now, so its title was not changed. Try again."
    press(page, "t5", "cancel")
    press(page, "t5", "delete")
    press(page, "t5", "delete")
    settle(page, 80)
    assert sent(page) == []
    assert said(page) == "That thread could not be read just now, so it was not deleted. Try again."
    assert "Fish market" in titles(page)
    assert page.evaluate("calls.filter((c) => c[0] === 'logged').map((c) => c[2])") == ["warn", "warn"]


# -- answers that do not come ----------------------------------------------------------- #


def test_a_change_whose_answer_was_lost_is_said_and_the_list_read_again(page):
    opened(page)
    page.evaluate("window.lose = true")
    before = listings(page)
    press(page, "t5", "star")
    settle(page, 80)
    assert said(page) == ("No answer came, so your threads are read again. Look at the list before you "
                          "press again.")
    assert listings(page) == before + 1
    assert [row["star"] for row in page.evaluate(LIST) if row["thread"] == "t5"] == ["false"]


def test_a_change_that_fails_on_its_way_is_said_and_its_row_let_go(page):
    opened(page)
    page.evaluate("() => { fake.send = () => Promise.reject(new Error('The connection went away.')); }")
    press(page, "t6", "rename")
    page.keyboard.type("Fish stew")
    page.keyboard.press("Enter")
    settle(page, 80)
    assert said(page) == "The connection went away."
    found = [row for row in page.evaluate(LIST) if row["thread"] == "t6"]
    assert found == [] or found[0]["busy"] is False
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread[data-thread=\"t6\"]').getAttribute('aria-busy')") is None
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread-title').value") == "Fish stew"


def test_a_reading_that_fails_after_the_list_is_put_away_says_nothing(page):
    page.evaluate(SERVER, rows())
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("""() => { const own = fake.request.bind(fake);
        fake.request = (path, options) => path.indexOf('/plus/threads?') === 0
            ? new Promise((resolve, reject) => { window.fail = () => reject(new Error('Gone away.')); })
            : own(path, options); }""")
    page.evaluate("$('.head .manage-threads').click()")
    settle(page, 60)
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    page.wait_for_function(f"!{LAYER}")
    page.evaluate("window.fail()")
    settle(page, 100)
    assert page.evaluate("calls.filter((c) => c[0] === 'logged')") == []


# -- shown at once, and each row's pictures (2026-12-23) ---------------------------------- #


def pictured(count=1):
    """Ada's threads, Birds and Cats with pictures, the others with none."""
    found = rows()
    for row in found:
        name = {"t1": "cat", "t3": "bird"}.get(row["thread_id"])
        row["pictures"] = [{"kind": "image", "number": n, "url": f"/out/{name}/{n}?small=1"}
                           for n in range(1, 3)] if name else []
    found[1]["pictures"][1]["kind"] = "video"
    return found


FETCHING = """() => { fake.fetchPicture = (address) => { calls.push(["fetched", address]);
    return window.noPicture === address ? Promise.reject(new Error("gone"))
        : new Promise((resolve) => setTimeout(() => resolve(window.GIF), window.slow || 0)); }; }"""
FETCHED = "calls.filter((c) => c[0] === 'fetched').map((c) => c[1])"
STILLS = f"""() => Object.fromEntries([...{LAYER}.querySelectorAll('.mc-plus-thread')].map((row) => [row.dataset.thread,
    [...row.querySelectorAll('.mc-plus-thread-still')].map((one) =>
        [!!one.querySelector('img').getAttribute('src'), one.textContent])]))"""


def test_the_list_is_there_at_once_with_its_pictures_before_it_is_read_again(page):
    page.evaluate(FETCHING)
    page.evaluate(SERVER, pictured())
    page.evaluate("openPlus()")
    page.wait_for_function(f"{FETCHED}.length === 4", timeout=5000)
    settle(page, 60)
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    # In the very press that opens it: nothing asked of the server has answered.
    found = page.evaluate(f"() => {{ $('.head .manage-threads').click(); return ({STILLS})(); }}")
    assert found == {"t3": [[True, ""], [True, "▶"]], "t1": [[True, ""], [True, ""]], "t5": [], "t6": []}
    assert page.evaluate(f"{LAYER}.querySelector('.mc-plus-threads-note').hidden") is True
    # The same list read again draws nothing again, and asks for no picture twice.
    page.evaluate(f"() => {{ window.first = {LAYER}.querySelector('.mc-plus-thread'); }}")
    page.evaluate("window.hold = null; window.release()")
    settle(page, 80)
    assert page.evaluate(f"window.first === {LAYER}.querySelector('.mc-plus-thread')") is True
    assert len(page.evaluate(FETCHED)) == 4


def test_what_changed_since_is_drawn_and_a_picture_there_already_is_not_made_again(page):
    page.evaluate(FETCHING)
    page.evaluate(SERVER, pictured())
    page.evaluate("openPlus()")
    page.wait_for_function(f"{FETCHED}.length === 4", timeout=5000)
    page.evaluate("""() => { const row = window.server.rows.find((one) => one.thread_id === 't5');
        row.pictures = [{kind: 'image', number: 9, url: '/out/fish/9?small=1'}]; }""")
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    page.evaluate("$('.head .manage-threads').click()")
    page.evaluate(f"() => {{ window.first = {LAYER}.querySelector('.mc-plus-thread-still img'); }}")
    page.evaluate("window.hold = null; window.release()")
    page.wait_for_function(f"({STILLS})().t5.length === 1 && ({STILLS})().t5[0][0]")
    assert page.evaluate(f"window.first === {LAYER}.querySelector('.mc-plus-thread-still img')") is True


def test_a_star_pressed_before_the_opens_reading_lands_is_not_drawn_back_by_it(page):
    page.evaluate(SERVER, rows())
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    page.evaluate("$('.head .manage-threads').click()")
    page.evaluate("window.hold = null; window.holdSend = true")
    press(page, "t5", "star")
    page.evaluate("window.release()")
    settle(page, 60)
    assert [row["star"] for row in page.evaluate(LIST) if row["thread"] == "t5"] == ["true"]


def test_a_picture_that_cannot_be_shown_leaves_no_gap_and_a_tap_on_one_opens_its_thread(page):
    page.evaluate(FETCHING)
    page.evaluate("window.noPicture = '/out/bird/1?small=1'")
    opened(page, pictured())
    page.wait_for_function(f"({STILLS})().t3.length === 1 && ({STILLS})().t3[0][0]")
    # A title being changed has the row's room to itself.
    press(page, "t3", "rename")
    assert page.evaluate(STILLS)["t3"] == []
    press(page, "t3", "cancel")
    assert page.evaluate(STILLS)["t3"] == [[True, "▶"]]
    page.evaluate(f"{LAYER}.querySelector('.mc-plus-thread[data-thread=\"t3\"] .mc-plus-thread-still').click()")
    settle(page, 60)
    assert page.evaluate(f"!{LAYER}") is True
    assert page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))") == [["Ada", "t3"]]


def test_the_first_threads_pictures_are_asked_for_ahead_and_a_few_at_a_time(page):
    page.evaluate(FETCHING)
    page.evaluate("window.slow = 400")
    many = [{"thread_id": "t1" if n == 0 else f"m{n}", "title": f"Thread {n}", "updated": NOW - n * 60,
             "pinned": False, "revision": 1,
             "pictures": [{"kind": "image", "number": 1, "url": f"/out/{n}/1?small=1"}]} for n in range(40)]
    page.evaluate(SERVER, many)
    page.evaluate("openPlus()")
    page.wait_for_function(f"{FETCHED}.length > 0", timeout=5000)
    assert page.evaluate(FETCHED) == [f"/out/{n}/1?small=1" for n in range(3)]
    page.evaluate("window.slow = 0")
    page.wait_for_function(f"{FETCHED}.length >= 24", timeout=5000)
    settle(page, 200)
    assert page.evaluate(FETCHED) == [f"/out/{n}/1?small=1" for n in range(24)]


# -- how it looks ----------------------------------------------------------------------- #


def test_the_find_box_stays_at_the_top_and_the_marks_are_in_the_accent(page):
    page.add_style_tag(content=STYLE)
    page.add_style_tag(content="body { --background-fill-primary: rgb(1, 2, 3); --color-accent: rgb(4, 5, 6); "
                               "--color-orange-600: rgb(7, 8, 9); }")
    many = [{"thread_id": f"m{n}", "title": f"Thread {n}", "updated": NOW - n * 60, "pinned": n == 0,
             "revision": 1} for n in range(30)]
    many[1]["thread_id"] = "t1"
    opened(page, many)
    found = page.evaluate(f"""() => {{
        const layer = {LAYER};
        const bar = layer.querySelector('.mc-plus-threads-bar');
        let scroller = bar.parentNode;
        while (scroller && !/(auto|scroll)/.test(getComputedStyle(scroller).overflowY)) scroller = scroller.parentNode;
        scroller.scrollTop = scroller.scrollHeight;
        const star = (n) => getComputedStyle(layer.querySelectorAll('.mc-plus-thread-star')[n]).color;
        const here = layer.querySelector('.mc-plus-thread[aria-current="true"]');
        return {{scrolled: scroller.scrollTop, ground: getComputedStyle(bar).backgroundColor,
                gap: bar.getBoundingClientRect().top - scroller.getBoundingClientRect().top,
                starred: star(0), unstarred: star(1), here: getComputedStyle(here).borderTopColor}}; }}""")
    press(page, "m2", "delete")
    armed = page.evaluate(f"""() => {{ const button = {LAYER}.querySelector('[data-armed="1"]');
        return [button.closest('.mc-plus-thread').dataset.thread, getComputedStyle(button).color]; }}""")
    assert armed == ["m2", "rgb(7, 8, 9)"], "a Delete waiting for its second press is the warning's colour"
    assert found["scrolled"] > 200
    assert abs(found["gap"]) <= 2, found
    assert found["ground"] == "rgb(1, 2, 3)", "what scrolls under it is hidden by the sheet's own ground"
    assert found["starred"] == "rgb(4, 5, 6)" != found["unstarred"]
    assert found["here"] == "rgb(4, 5, 6)", "the thread the room is on is marked in the accent"


# -- a thread and its branches, one row (docs/28 §116) ------------------------------------ #

def branched():
    """Cats has two branches, one of them starred and the one the room is on not the newest."""
    return rows(t1={"updated": NOW - 3 * DAYS}) + [
        {"thread_id": "t7", "title": "Cats", "updated": NOW - 30, "pinned": True, "revision": 9, "family": "t1"},
        {"thread_id": "t8", "title": "Cats (branch)", "updated": NOW - DAYS, "pinned": False, "revision": 3,
         "family": "t1"}]


def test_a_thread_with_its_branches_is_one_row_for_the_one_the_room_is_on(page):
    opened(page, branched())
    listed = page.evaluate(LIST)
    assert [(row["thread"], row["title"], row["star"]) for row in listed] == [
        ("t1", "Cats", "true"), ("t3", "Birds", "true"), ("t5", "Fish market", "false"),
        ("t6", "Fish soup", "false")]
    assert listed[0]["when"] == "Changed " + when(NOW - 30) + " · 3 branches · Open now"


def test_a_rename_a_star_off_and_a_delete_go_to_every_branch(page):
    opened(page, branched())
    press(page, "t1", "star")
    assert [entry[:1] + [entry[2]] for entry in sent(page)] == [["set_favourite", {"favourite": False}]]
    assert page.evaluate("server.rows.filter((row) => row.pinned).map((row) => row.thread_id)") == ["t3"]
    press(page, "t1", "rename")
    page.evaluate(f"""() => {{ const box = {LAYER}.querySelector('.mc-plus-thread-title');
        box.value = "Kittens"; box.dispatchEvent(new Event('input', {{bubbles: true}}));
        {LAYER}.querySelector('.mc-plus-thread-save').click(); }}""")
    settle(page, 200)
    assert page.evaluate("server.rows.filter((row) => row.title === 'Kittens').map((row) => row.thread_id).sort()") \
        == ["t1", "t7", "t8"]
    press(page, "t1", "delete")
    assert page.evaluate(LIST)[-1]["remove"] == "Delete"
    assert "Delete all 3 branches? Press again" in [row["remove"] for row in page.evaluate(LIST)]
    press(page, "t1", "delete")
    settle(page, 250)
    assert page.evaluate("server.rows.map((row) => row.thread_id).sort()") == ["t3", "t5", "t6"]
    assert "t1" not in [row["thread"] for row in page.evaluate(LIST)]
    # The room was on one of them: it goes on to a thread that is left.
    assert page.evaluate("fake.view.selection.thread") in ("t3", "t5", "t6")
