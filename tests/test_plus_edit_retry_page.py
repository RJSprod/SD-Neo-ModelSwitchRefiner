"""Conversation+'s Edit and Retry, and a reply's versions, in Chromium (docs/28 §30).

2026-12-11, the user: "For number 6, let's keep it simple. If I edit my message,
then I should see a pop-up or something that instructs me that this could cause a
branch. And if I agree, then a branch is created and I arrive at that new branch.
The old thread stays as is. The new thread takes place in a new branch." And, 2026-12-25:
"I don't want the conversation that took place after to disapear, instead, treat it the
same as if I told the LLM to 'retry'." And a reply retried: the newest written again where it is, the one it replaced kept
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
WARNING = ("Your message as it is now, and everything after it, is kept: ‹ › beside it switches "
           "between the two.")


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

def test_edit_says_what_was_there_is_kept_before_anything_is_sent(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    assert editor(page) == {
        "open": True, "heading": "Edit your message", "warning": WARNING, "text": "Make a cat.",
        "done": "Send again",
        "hint": "Enter is Send again. Shift+Enter starts a new line. Type @ for your tools.",
        "note": ""}
    # Nothing is sent by opening it, and the message's actions are put away.
    assert sent(page) == []
    assert page.evaluate("$$('.actions').length") == 0


def test_the_new_words_are_sent_and_the_room_goes_to_their_branch(page):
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
    assert found == {"moves": [["Ada", "t7"]], "line": "Sent again: ‹ › beside your message goes back to the one before.",
                     "on": "t7", "kept": "t7", "open": False}


def test_until_its_branch_is_read_the_room_shows_what_came_before_and_the_new_words(page):
    """2026-12-25: "seems like what was previously below the message disappears"."""
    branch_to(page, "t7")
    page.evaluate("""() => { fake.view.conversation.messages.unshift({index: 0, role: "user", text: "Hi."},
            {index: 1, role: "assistant", text: "Hello."});
        fake.view.conversation.messages.forEach((row, at) => { row.index = at; });
        fake.moveTo = (character, thread, standIn) => { window.stood = standIn; return Promise.resolve(null); }; }""")
    page.evaluate("openPlus()")
    settle(page, 120)
    page.evaluate("$$('.bubble.mine')[1].querySelector('.text').click()")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    type_and_press(page, "Make a dog.")
    settle(page, 150)
    found = page.evaluate("""() => ({thread: stood.conversation.thread_id, revision: stood.conversation.revision,
        rows: stood.messages.map((row) => [row.index, row.text, !!row.sending])})""")
    assert found == {"thread": "t7", "revision": None,
                     "rows": [[0, "Hi.", False], [1, "Hello.", False], [2, "Make a dog.", True]]}


def test_an_edit_that_changes_nothing_or_leaves_nothing_is_refused_in_the_dialog(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 80)
    type_and_press(page, "Make a cat. ")
    settle(page, 80)
    assert editor(page)["note"] == "Nothing is changed yet. Change its words or its pictures, or press Cancel."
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
    # Its picture over the words, in the strip.
    shown = page.evaluate("""() => {
        const strip = document.querySelector('.mc-message-editor-strip');
        return {shown: !strip.hidden, src: strip.querySelector('img').getAttribute('src')};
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
        return {missing: dialog.querySelector('.mc-message-editor-tile').classList
                    .contains('mc-message-editor-tile-missing'),
                size: dialog.style.getPropertyValue('--mc-message-editor-size'),
                fetched: calls.filter((c) => c[0] === 'picture').length}; }""")
    assert found == {"missing": True, "size": "22px", "fetched": calls_before}


def pictured(page, many=3, **more):
    """The room with your message carrying ``many`` pictures, and its editor open."""
    page.evaluate("""([many, more]) => { const one = (n) => ({url: "/file/" + n + ".png", available: true, name: n + ".png"});
        const row = Object.assign(fake.view.conversation.messages[0], more);
        row.attachment = Object.assign(one(1), {more: Array.from({length: many - 1}, (_, at) => one(at + 2))});
        fake.upload = (file) => { calls.push(["uploading", file.name]);
            return new Promise((done, fail) => { window.uploaded = done; window.unusable = fail; }); };
        forgeAssistant.shell = Object.assign(forgeAssistant.shell || {}, {
            giveUp: (store, gone) => calls.push(["given up", store === fake, gone.map((one) => one.token)])}); }""",
                  [many, more])
    page.evaluate("openPlus()")
    settle(page, 120)
    tap(page, ".bubble.mine")
    settle(page, 80)
    page.evaluate("$('.bubble.mine .actions .edit').click()")
    settle(page, 120)


def strip(page):
    return page.evaluate("""() => { const strip = document.querySelector('.mc-message-editor-strip');
        return {tiles: [...strip.querySelectorAll('.mc-message-editor-tile')].map((tile) => [tile.title,
                    ...[...tile.classList].slice(1).map((one) => one.replace('mc-message-editor-tile-', ''))]),
                add: !strip.querySelector('.mc-message-editor-add').hidden, shown: !strip.hidden}; }""")


def add(page, *names, kind="image/png"):
    page.locator(".mc-message-editor-file").set_input_files(
        [{"name": name, "mimeType": kind, "buffer": b"x"} for name in names])
    settle(page, 80)


def test_every_picture_of_the_message_is_shown_and_each_can_be_taken_off(page):
    """2026-12-26: "I want to see them all, and be able to delete, or add more"."""
    branch_to(page, "t7")
    pictured(page)
    assert strip(page) == {"tiles": [["1.png"], ["2.png"], ["3.png"]], "add": True, "shown": True}
    page.locator(".mc-message-editor-drop").nth(1).click()
    assert strip(page)["tiles"] == [["1.png"], ["3.png"]]
    # The words are as they were: the pictures are the change.
    type_and_press(page, None)
    settle(page, 200)
    assert sent(page) == [["resend_from_user", {"index": 0}, {"text": "Make a cat.", "keep_pictures": [0, 2]}]]
    assert editor(page)["open"] is False


def test_a_picture_added_is_uploaded_and_done_waits_for_it(page):
    branch_to(page, "t7")
    pictured(page, 1)
    add(page, "new.png")
    assert strip(page)["tiles"] == [["1.png"], ["new.png", "uploading"]]
    type_and_press(page, "Like this one.")
    settle(page, 80)
    assert sent(page) == [] and editor(page)["note"] == "Waiting for your picture…"
    page.evaluate("uploaded({token: 'tok-1'})")
    settle(page, 200)
    assert sent(page) == [["resend_from_user", {"index": 0},
                           {"text": "Like this one.", "keep_pictures": [0], "attachment_tokens": ["tok-1"]}]]
    # The message's now: never given up as the editor goes.
    assert page.evaluate("calls.filter((c) => c[0] === 'given up')") == []


def test_a_picture_that_will_not_be_sent_is_given_up(page):
    pictured(page, 1)
    add(page, "one.png")
    page.evaluate("uploaded({token: 'tok-1'})")
    settle(page, 80)
    page.locator(".mc-message-editor-drop").nth(1).click()
    # Taken off while it uploads: given up once it lands.
    add(page, "two.png")
    page.locator(".mc-message-editor-drop").nth(1).click()
    page.evaluate("uploaded({token: 'tok-2'})")
    settle(page, 80)
    # And with Cancel, what was added goes.
    add(page, "three.png")
    page.evaluate("uploaded({token: 'tok-3'})")
    settle(page, 80)
    type_and_press(page, None, which="cancel")
    settle(page, 80)
    assert page.evaluate("calls.filter((c) => c[0] === 'given up')") == [
        ["given up", True, ["tok-1"]], ["given up", True, ["tok-2"]], ["given up", True, ["tok-3"]]]
    assert sent(page) == []


def test_a_picture_that_cannot_be_used_says_so_and_holds_the_edit(page):
    pictured(page, 1)
    add(page, "bad.png")
    page.evaluate("unusable(new Error('That picture is too large.'))")
    settle(page, 80)
    assert strip(page)["tiles"][1] == ["bad.png", "missing"]
    assert editor(page)["note"] == "That picture is too large."
    type_and_press(page, "Words.")
    settle(page, 80)
    assert editor(page)["note"] == "That picture could not be used. Take it off first." and sent(page) == []


def test_no_more_than_eight_and_a_video_goes_alone(page):
    pictured(page, 7)
    add(page, "8.png", "9.png")
    found = strip(page)
    assert len(found["tiles"]) == 8 and found["add"] is False
    assert editor(page)["note"] == "A message carries at most 8 pictures."
    page.locator(".mc-message-editor-drop").nth(0).click()
    add(page, "clip.mp4", kind="video/mp4")
    assert editor(page)["note"] == "A video goes alone in its message: send it in a new one."


def test_a_message_of_a_video_shows_it_marked_and_takes_no_picture_beside_it(page):
    pictured(page, 1, plus_video=1)
    assert strip(page)["tiles"] == [["1.png", "video"]]
    add(page, "one.png")
    assert editor(page)["note"] == "A video goes alone in its message: take it off to add a picture."


def test_with_every_picture_and_word_gone_there_is_nothing_to_send(page):
    pictured(page, 1)
    page.locator(".mc-message-editor-drop").nth(0).click()
    type_and_press(page, "")
    settle(page, 80)
    assert editor(page)["note"] == "Your message needs words or a picture." and sent(page) == []


def test_a_picture_pasted_into_the_edit_is_added(page):
    pictured(page, 1)
    page.evaluate("""() => { forgeAssistant.shell.pastedFiles = (event) => { event.preventDefault();
            return [new File(["x"], "pasted.png", {type: "image/png"})]; };
        document.querySelector('.mc-message-editor-text').dispatchEvent(new Event('paste', {cancelable: true})); }""")
    settle(page, 80)
    assert strip(page)["tiles"][1] == ["pasted.png", "uploading"]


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
    assert found == {"moves": [["Ada", "t8"]], "line": "Written again: ‹ › beside the reply goes back to the one before.", "on": "t8"}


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


def test_a_reply_of_one_version_has_no_pager_and_one_being_written_again_is_the_last_of_them(page):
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
    # The ones before it are a turn away (2026-12-28, tests/test_plus_while_writing_page.py).
    assert page.evaluate("$('.bubble.reply .versions .count').textContent") == "3/3"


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
        {ways: {"0": [{own: 0, here: true}, {thread: "t9"}]}}))""")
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
    # At the view's foot, just clear of the transcript's 9 px fade.
    low = found.pop("low")
    assert found == {"tall": True, "seen": True}
    assert 9 <= low <= 20, low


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
