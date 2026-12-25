"""Conversation+'s Edit and Retry, and a reply's versions, in Chromium (docs/28 §30).

2026-12-11, the user: "For number 6, let's keep it simple. If I edit my message,
then I should see a pop-up or something that instructs me that this could cause a
branch. And if I agree, then a branch is created and I arrive at that new branch.
The old thread stays as is. The new thread takes place in a new branch." And a
reply retried: the newest written again where it is, the one it replaced kept
behind ‹ ›; an earlier one written again in a branch.

The room is drawn by its real scripts against the stand-in store of
``test_plus_page.py``, with the message editor (``mc_message_editor.js``) the
Forge Assistant's panel opens.
"""

from __future__ import annotations

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402
from test_plus_page import FAKES, PAGE, ROOT, SCRIPTS, settle, tap  # noqa: E402

EDITOR = ROOT / "javascript" / "mc_message_editor.js"
# 2026-12-14: Send here beside Branch and send, each said before anything is sent.
WARNING = ("Branch and send makes a new thread with everything before this message, "
           "your new words and a new reply; this thread stays as it is. Send here keeps "
           "this thread: the message after this one is deleted, and a new reply is written.")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture()
def page(browser):
    made = browser.new_page(viewport={"width": 1000, "height": 760})
    made.route("http://plus.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    made.goto("http://plus.test/")
    for script in SCRIPTS + [EDITOR]:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=FAKES)
    yield made
    made.close()


def sent(page):
    return page.evaluate("calls.filter((c) => c[0] === 'send').map((c) => c.slice(1, 4))")


def editor(page):
    return page.evaluate("""() => {
        const dialog = document.querySelector('dialog.mc-message-editor');
        if (!dialog) return null;
        const warning = dialog.querySelector('.mc-message-editor-warning');
        return {open: dialog.open, heading: dialog.querySelector('.mc-message-editor-heading').textContent,
                warning: warning.hidden ? null : warning.textContent,
                text: dialog.querySelector('.mc-message-editor-text').value,
                done: dialog.querySelector('.mc-message-editor-done').textContent,
                also: dialog.querySelector('.mc-message-editor-also').hidden ? null
                    : dialog.querySelector('.mc-message-editor-also').textContent,
                hint: dialog.querySelector('.mc-message-editor-hint').textContent,
                note: dialog.querySelector('.mc-message-editor-note').textContent};
    }""")


def type_and_press(page, words, which="done"):
    page.evaluate("""([words, which]) => {
        const dialog = document.querySelector('dialog.mc-message-editor');
        const box = dialog.querySelector('.mc-message-editor-text');
        if (words !== null) {
            box.value = words;
            box.dispatchEvent(new Event('input', {bubbles: true}));
        }
        dialog.querySelector('.mc-message-editor-' + which).click();
    }""", [words, which])


def branch_to(page, thread):
    page.evaluate("""(thread) => {
        window.threads = {[thread]: {conversation: {character: "Ada", thread_id: thread, title: "Cats (2)",
            revision: "r-" + thread}, messages: [{index: 0, role: "user", text: "Make a dog."}],
            threads: [{thread_id: "t1", title: "Cats", plus: true},
                      {thread_id: thread, title: "Cats (2)", plus: true}], plus: {on: true}}};
        answers.send = () => ({ok: true, resulting_conversation: {character: "Ada", thread_id: thread}});
    }""", thread)


# -- Edit -------------------------------------------------------------------------- #

def test_edit_says_it_makes_a_branch_before_anything_is_sent(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    assert editor(page) == {
        "open": True, "heading": "Edit your message", "warning": WARNING, "text": "Make a cat.",
        "done": "Branch and send", "also": "Send here",
        "hint": "Enter is Branch and send. Shift+Enter starts a new line. Type @ for your tools.",
        "note": ""}
    # Nothing is sent by opening it, and the message's actions are put away.
    assert sent(page) == []
    assert page.evaluate("$$('.actions').length") == 0


def test_branch_and_send_sends_the_new_words_and_the_room_goes_to_the_branch(page):
    branch_to(page, "t7")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    type_and_press(page, "  Make a dog.  ")
    settle(page, 200)
    assert sent(page) == [["resend_from_user", {"index": 0}, {"text": "Make a dog."}]]
    found = page.evaluate("""() => ({moves: calls.filter((c) => c[0] === 'select').map((c) => c.slice(1)),
        line: $('.status .line').textContent, on: $('.threads').value,
        kept: localStorage.getItem('forge-assistant:/:plus-room-thread:Ada'),
        open: document.querySelector('dialog.mc-message-editor').open})""")
    assert found == {"moves": [["Ada", "t7"]], "line": "Your edited message, in a branch of its own.",
                     "on": "t7", "kept": "t7", "open": False}


def test_send_here_sends_the_new_words_in_this_thread_and_the_room_stays(page):
    """2026-12-14: "I don't want to always branch ... delete all the messages after and
    resend the edited message in the same thread." """
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    type_and_press(page, "  Make a dog.  ", "also")
    settle(page, 200)
    assert sent(page) == [["resend_from_user", {"index": 0},
                           {"text": "Make a dog.", "in_place": True}]]
    found = page.evaluate("""() => ({moves: calls.filter((c) => c[0] === 'select').length,
        line: $('.status .line').textContent, on: $('.threads').value,
        open: document.querySelector('dialog.mc-message-editor').open})""")
    assert found == {"moves": 0, "line": "Your edited message, sent again in this thread.",
                     "on": "t1", "open": False}


def test_send_here_counts_the_messages_it_deletes(page):
    page.evaluate("""() => {
        fake.view.conversation.messages.push({index: 2, role: "user", text: "Bigger."},
                                             {index: 3, role: "assistant", text: "Bigger it is."});
    }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    warning = editor(page)["warning"]
    assert warning.endswith("the 3 messages after this one are deleted, and a new reply is written.")


def test_an_edit_that_changes_nothing_or_leaves_nothing_is_refused_in_the_dialog(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    type_and_press(page, "Make a cat. ")
    settle(page, 80)
    assert editor(page)["note"] == "These are the words it has. Change them, or press Cancel."
    assert editor(page)["open"] is True
    type_and_press(page, "   ")
    settle(page, 80)
    assert editor(page)["note"] == "Your message needs words or a picture."
    # Cancel: the dialog goes, and nothing was ever sent.
    type_and_press(page, None, which="cancel")
    settle(page, 80)
    assert editor(page)["open"] is False
    assert sent(page) == []


def test_a_message_with_a_picture_may_be_sent_without_words(page):
    branch_to(page, "t7")
    page.evaluate("""() => { fake.view.conversation.messages[0].attachment =
        {url: "/file/p.png", available: true}; }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 120)
    # Its picture over the words, as the panel's editor shows it.
    shown = page.evaluate("""() => {
        const figure = document.querySelector('.mc-message-editor-figure');
        return {shown: !figure.hidden, src: figure.querySelector('img').getAttribute('src')};
    }""")
    assert shown == {"shown": True, "src": page.evaluate("GIF")}
    type_and_press(page, "")
    settle(page, 200)
    assert sent(page) == [["resend_from_user", {"index": 0}, {"text": ""}]]


def test_a_picture_that_is_gone_shows_as_gone_and_the_words_are_typed_at_the_rooms_size(page):
    page.evaluate("""() => {
        fake.view.conversation.messages[0].attachment = {url: "/file/p.png", available: false};
        window.mcTextSize = {kept(view, kind) { return view === "plus" && kind === "typing" ? 22 : 0; }};
    }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    calls_before = page.evaluate("calls.filter((c) => c[0] === 'picture').length")
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 120)
    found = page.evaluate("""() => { const dialog = document.querySelector('dialog.mc-message-editor');
        return {missing: dialog.querySelector('.mc-message-editor-figure').classList
                    .contains('mc-message-editor-figure-missing'),
                size: dialog.style.getPropertyValue('--mc-message-editor-size'),
                fetched: calls.filter((c) => c[0] === 'picture').length}; }""")
    assert found == {"missing": True, "size": "22px", "fetched": calls_before}


def test_a_refused_edit_keeps_the_dialog_open_with_the_servers_words(page):
    page.evaluate("""() => { answers.send = () => ({ok: false,
        error: {message: "This conversation changed in another window. Your draft is safe."}}); }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    type_and_press(page, "Make a dog.")
    settle(page, 150)
    found = editor(page)
    assert found["open"] is True
    assert found["note"] == "This conversation changed in another window. Your draft is safe."
    assert page.evaluate("calls.filter((c) => c[0] === 'select').length") == 0


def test_an_edit_is_not_sent_to_a_thread_the_room_has_left(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    # Another page moves the room onto another thread while the dialog is open.
    page.evaluate("""() => { fake.view.selection = {character: "Ada", thread: "t2", epoch: "e-t2"};
        fake.announce(); }""")
    settle(page, 80)
    type_and_press(page, "Make a dog.")
    settle(page, 120)
    assert editor(page)["note"] == "That thread is not on screen any more."
    assert sent(page) == []


# -- Retry --------------------------------------------------------------------------- #

def test_retry_writes_the_newest_reply_again_where_it_is(page):
    page.evaluate("""() => { answers.send = () => ({ok: true,
        resulting_conversation: {character: "Ada", thread_id: "t1"}}); }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .retry').click()")
    settle(page, 150)
    assert sent(page) == [["regenerate", {"index": 1}, {}]]
    assert page.evaluate("calls.filter((c) => c[0] === 'select').length") == 0
    assert page.evaluate("$$('.actions').length") == 0


def test_retry_on_an_earlier_reply_goes_to_the_branch_it_is_written_in(page):
    page.evaluate("""() => {
        fake.view.conversation.messages = [
            {index: 0, role: "user", text: "Make a cat."}, {index: 1, role: "assistant", text: "Here it is."},
            {index: 2, role: "user", text: "And a dog."}, {index: 3, role: "assistant", text: "Here he is."}];
    }""")
    branch_to(page, "t8")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .actions .retry').click()")
    settle(page, 200)
    found = page.evaluate("""() => ({moves: calls.filter((c) => c[0] === 'select').map((c) => c.slice(1)),
        line: $('.status .line').textContent, on: $('.threads').value})""")
    assert sent(page) == [["regenerate", {"index": 1}, {}]]
    assert found == {"moves": [["Ada", "t8"]], "line": "Written again in a branch of its own.", "on": "t8"}


# -- a reply's versions -------------------------------------------------------------- #

def versions(page):
    return page.evaluate("""() => $$('.bubble').map((node) => {
        const pager = node.querySelector('.versions');
        if (!pager) return null;
        return {count: pager.querySelector('.count').textContent,
                back: !pager.querySelector('.back').disabled, next: !pager.querySelector('.next').disabled,
                label: pager.getAttribute('aria-label')};
    })""")


def test_a_reply_written_again_shows_which_version_it_is(page):
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "Here it is, again.", versions: ["Here it is.", "Here it is, again."], active: 1}; }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    assert versions(page) == [None, {"count": "2/2", "back": True, "next": False,
                                     "label": "Version 2 of 2"}]
    # Beside the reply, to its right, shown with nothing tapped (2026-12-17).
    assert beside(page) == {"right": True, "shown": True, "inside": True}


def beside(page, which=".bubble.reply"):
    return page.evaluate("""(which) => { const node = $(which); const rail = node.querySelector('.versions');
        const a = node.getBoundingClientRect(); const b = rail.getBoundingClientRect();
        const t = $('.transcript').getBoundingClientRect();
        return {right: b.left >= a.right, shown: b.width > 0 && getComputedStyle(rail).visibility === 'visible',
                inside: b.right <= t.right + 1}; }""", which)


def test_a_pager_that_comes_to_a_reply_already_drawn_sits_beside_it(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "Here it is.", versions: ["Here it is.", "Here it is, again."], active: 0};
        fake.view.conversation.conversation.revision = "r2"; fake.announce(); }""")
    settle(page, 120)
    assert beside(page) == {"right": True, "shown": True, "inside": True}


def test_a_turn_shows_the_version_before_and_leaves_the_actions_as_they_were(page):
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "Here it is, again.", versions: ["Here it is.", "Here it is, again."], active: 1}; }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.reply")
    settle(page, 80)
    page.evaluate("$('.bubble.reply .versions .back').click()")
    settle(page, 150)
    assert page.evaluate("""calls.filter((c) => c[0] === 'send').map((c) => c.slice(1))""") == [
        ["select_version", {"index": 1, "version": 0}, {}, {"kind": "legacy", "fingerprint": "r1"}]]
    # The row the reader opened stays open: a turn is not an action on the message.
    assert page.evaluate("$$('.bubble.reply .actions').length") == 1
    # The far end turns no further, and nothing is sent for it.
    page.evaluate("$('.bubble.reply .versions .next').click()")
    settle(page, 80)
    assert len(sent(page)) == 1
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "Here it is.", versions: ["Here it is.", "Here it is, again."], active: 0};
        fake.view.conversation.conversation.revision = "r2"; fake.announce(); }""")
    settle(page, 120)
    assert versions(page)[1] == {"count": "1/2", "back": False, "next": True, "label": "Version 1 of 2"}


def test_a_reply_of_one_version_or_being_written_has_no_pager(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    assert versions(page) == [None, None]
    # One version kept is one reply: nothing to turn to.
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "Here it is.", versions: ["Here it is."], active: 0};
        fake.view.conversation.conversation.revision = "r1b"; fake.announce(); }""")
    settle(page, 120)
    assert versions(page) == [None, None]
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "Here it is.", versions: ["Here it is.", "Here it is, again."], active: 0};
        fake.view.operation = {id: "op", terminal: false, targetIndex: 1, text: "Here it", thinking: ""};
        fake.view.conversation.conversation.revision = "r2"; fake.announce(); }""")
    settle(page, 120)
    assert page.evaluate("$$('.bubble.reply.provisional').length") == 1
    assert versions(page) == [None, None]


# -- the ways, always beside the message (2026-12-17: "something that is always present,
#    that does not require me to tap anything to see it ... to the left or right of the
#    reply message") ----------------------------------------------------------------- #

def test_a_replys_ways_are_shown_beside_it_with_nothing_tapped(page):
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "Here it is, again.", versions: ["Here it is.", "Here it is, again."], active: 1}; }""")
    page.evaluate("openPlus()")
    settle(page, 160)
    assert page.evaluate("$$('.actions').length") == 0
    assert beside(page) == {"right": True, "shown": True, "inside": True}
    assert page.evaluate("$('.bubble.reply').classList.contains('has-ways')") is True


def test_your_messages_ways_are_to_its_left(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    page.evaluate("""() => setPlus(Object.assign({}, fake.view.conversation.plus || {on: true, jobs: {}},
        {forks: {"0": {versions: {}, others: ["t9"]}}}))""")
    settle(page, 160)
    found = page.evaluate("""() => { const node = $('.bubble.mine'); const rail = node.querySelector('.versions');
        const a = node.getBoundingClientRect(); const b = rail.getBoundingClientRect();
        const t = $('.transcript').getBoundingClientRect();
        return {left: b.right <= a.left, inside: b.left >= t.left - 1, count: rail.querySelector('.count').textContent}; }""")
    assert found == {"left": True, "inside": True, "count": "1/2"}


def test_a_long_replys_ways_stay_in_view_as_it_is_read(page):
    long = " ".join(["A long line of the reply to read down through."] * 120)
    page.evaluate("""(long) => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: long, versions: ["Short.", long], active: 1}; }""", long)
    page.evaluate("openPlus()")
    settle(page, 160)
    found = page.evaluate("""() => { const t = $('.transcript'); const node = $('.bubble.reply');
        t.scrollTop = node.offsetTop + node.offsetHeight / 2 - t.clientHeight / 2;
        return new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => {
            const view = t.getBoundingClientRect(); const rail = node.querySelector('.versions').getBoundingClientRect();
            const box = node.getBoundingClientRect();
            done({tall: box.height > view.height, seen: rail.top >= view.top && rail.bottom <= view.bottom,
                  low: view.bottom - rail.bottom}); }))); }""")
    # At the view's foot, just clear of the transcript's 18 px fade.
    low = found.pop("low")
    assert found == {"tall": True, "seen": True}
    assert 18 <= low <= 30, low


def test_the_ways_stand_at_the_foot_of_their_message(page):
    # Where the thumb is (2026-12-17: "I want it to be lower on the screen").
    page.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
        text: "One line.\\n\\nTwo lines.\\n\\nThree.\\n\\nFour.\\n\\nFive.\\n\\nSix.",
        versions: ["Short.", "Long"], active: 1}; }""")
    page.evaluate("openPlus()")
    settle(page, 160)
    found = page.evaluate("""() => { const node = $('.bubble.reply'); const box = node.getBoundingClientRect();
        const rail = node.querySelector('.versions').getBoundingClientRect();
        return {taller: box.height > rail.height + 20, foot: Math.abs(box.bottom - rail.bottom) <= 6}; }""")
    assert found == {"taller": True, "foot": True}


def test_the_strip_toggle_is_drawn_as_the_paperclip_is(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    found = page.evaluate("""() => { const a = $('.strip-toggle'); const b = $('.clip');
        const sa = getComputedStyle(a); const sb = getComputedStyle(b);
        return {text: a.textContent.trim(), icon: !!a.querySelector('svg'),
                size: [a.offsetWidth, a.offsetHeight], clip: [b.offsetWidth, b.offsetHeight],
                round: sa.borderRadius === sb.borderRadius, fill: sa.backgroundColor === sb.backgroundColor}; }""")
    assert found["text"] == "" and found["icon"] is True
    assert found["size"] == found["clip"] and found["round"] and found["fill"]
