"""Conversation+'s room while a reply is being written, in Chromium (docs/28 §122).

2026-12-28, the user: "when LLM is replying I can't navigate the threads branch or see
actions by tapping the reply component. I know it's live, but I need it to still work in
all scenario". Every message's words were drawn again with every piece of the reply, so
what a finger was on had gone before its tap ended.

The room is drawn by its real scripts against the stand-in store of ``test_plus_page.py``,
and pressed with a real mouse and real touches while the words change under them.
"""

from __future__ import annotations

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402
from test_plus_edit_retry_page import EDITOR, branch_to, editor, sent, type_and_press  # noqa: E402
from test_plus_page import FAKES, PAGE, SCRIPTS, settle  # noqa: E402

WRITING = r"""
window.reply = (index, kind) => {
    fake.view.operation = {id: "op1", terminal: false, targetIndex: index, targetKind: kind, text: "So far",
                           thinking: "", phase: "generating", status: "Writing…"};
    fake.announce();
};
window.piece = () => { if (fake.view.operation) { fake.view.operation.text += " and more"; fake.announce(); } };
window.stream = () => { window.streaming = setInterval(window.piece, 15); };
// As the server does: the reply ends a moment after Stop, what it wrote kept.
fake.stop = (id) => {
    calls.push(["stop", id]);
    setTimeout(() => window.ended(window.keeps !== false), 60);
    return Promise.resolve({ok: true});
};
window.ended = (kept) => {
    const done = fake.view.operation;
    clearInterval(window.streaming);
    fake.view.operation = null;
    if (done && kept) {
        const rows = fake.view.conversation.messages;
        const row = rows[done.targetIndex];
        if (row) { row.versions = (row.versions || [row.text]).concat([done.text]);
                   row.active = row.versions.length - 1; row.text = done.text; }
        else rows.push({index: done.targetIndex, role: "assistant", text: done.text});
        fake.view.conversation.conversation.revision = "after";
    }
    fake.announce();
};
fake.sendAgain = () => { calls.push(["again"]); return Promise.resolve({ok: true}); };
window.acts = (index) => $$('.bubble[data-row="' + index + '"] .actions .act').map((node) => node.dataset.act);
window.press = (index, name) => $('.bubble[data-row="' + index + '"] .actions .' + name).click();
window.words = (index) => $('.bubble[data-row="' + index + '"] .text').textContent.trim();
window.count = (index) => { const node = $('.bubble[data-row="' + index + '"] .versions .count');
                            return node ? node.textContent : ""; };
window.turn = (index, way) => $('.bubble[data-row="' + index + '"] .versions .' + way).click();
"""


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


def drawn(browser, **options):
    made = browser.new_page(viewport={"width": 1000, "height": 760}, **options)
    made.route("http://plus.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    made.goto("http://plus.test/")
    for script in SCRIPTS + [EDITOR]:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=FAKES)
    made.add_script_tag(content=WRITING)
    made.evaluate("""() => { fake.view.conversation.messages = [
        {index: 0, role: "user", text: "Make a cat."}, {index: 1, role: "assistant", text: "Here it is."},
        {index: 2, role: "user", text: "And a dog."}]; openPlus(); }""")
    settle(made, 120)
    return made


@pytest.fixture()
def page(browser):
    made = drawn(browser)
    yield made
    made.close()


def middle(page, index):
    found = page.evaluate("""(index) => { const words = $('.bubble[data-row="' + index + '"] .text p')
        .getBoundingClientRect(); return [words.left + 20, words.top + 8]; }""", index)
    return found


def pressed(page, index):
    """A real press on a message's first words, as long as a finger's, while pieces come."""
    page.mouse.move(*middle(page, index))
    page.mouse.down()
    settle(page, 90)
    page.mouse.up()
    settle(page, 90)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_every_message_shows_its_actions_on_a_press_while_words_keep_coming(page, index):
    page.evaluate("() => { reply(3, 'append'); stream(); }")
    settle(page, 60)
    pressed(page, index)
    found = page.evaluate("acts(%d)" % index)
    assert "copy" in found and "new" in found and "branch" in found
    assert (index == 0 or index == 2) == ("edit" in found)
    assert ("continue" in found) == (index == 1)
    # Still there after more of it has come, and put away by a second press.
    settle(page, 120)
    assert page.evaluate("acts(%d)" % index) == found
    settle(page, 300)
    pressed(page, index)
    assert page.evaluate("acts(%d)" % index) == []


def test_a_finger_on_the_reply_being_written_opens_its_actions_once(browser):
    page = drawn(browser, has_touch=True)
    session = page.context.new_cdp_session(page)
    page.evaluate("() => { reply(3, 'append'); stream(); }")
    settle(page, 60)
    x, y = middle(page, 3)
    session.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
    settle(page, 90)
    session.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    settle(page, 500)
    assert "retry" in page.evaluate("acts(3)")
    page.close()


def test_a_drag_over_the_reply_being_written_is_no_tap(page):
    page.evaluate("() => { reply(3, 'append'); stream(); }")
    settle(page, 60)
    x, y = middle(page, 3)
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + 4, y + 40, steps=4)
    page.mouse.up()
    settle(page, 90)
    assert page.evaluate("acts(3)") == []


def test_the_words_of_the_other_messages_stay_the_ones_drawn(page):
    page.evaluate("() => { window.kept = $('.bubble[data-row=\"1\"] .text p'); reply(3, 'append'); piece(); piece(); }")
    assert page.evaluate("kept.isConnected") is True
    assert page.evaluate("words(3)") == "So far and more and more"


def test_another_thread_and_a_new_one_are_a_press_away(page):
    page.evaluate("""() => { fake.view.conversation.threads.push({thread_id: "t3", title: "Birds", plus: true});
        reply(3, 'append'); }""")
    assert page.evaluate("[$('.threads').disabled, $('.new').disabled]") == [False, False]
    page.evaluate("() => { $('.threads').value = 't3'; $('.threads').dispatchEvent(new Event('change')); }")
    settle(page)
    assert page.evaluate("calls.filter((c) => c[0] === 'select').pop()") == ["select", "Ada", "t3"]
    assert page.evaluate("calls.some((c) => c[0] === 'stop')") is False


def test_a_branch_of_an_earlier_message_stops_nothing(page):
    branch_to(page, "t7")
    page.evaluate("() => { reply(3, 'append'); $('.bubble[data-row=\"1\"] .text').click(); press(1, 'branch'); }")
    settle(page, 150)
    assert sent(page) == [["branch", {"index": 1}, {}]]
    assert page.evaluate("[calls.some((c) => c[0] === 'stop'), $('.threads').value]") == [False, "t7"]


def test_retry_on_the_reply_being_written_stops_it_and_then_writes_it_again(page):
    page.evaluate("() => { reply(3, 'append'); $('.bubble[data-row=\"3\"] .text').click(); press(3, 'retry'); }")
    assert sent(page) == []
    settle(page, 400)
    assert page.evaluate("calls.filter((c) => c[0] === 'stop').length") == 1
    assert page.evaluate("calls.filter((c) => c[0] === 'send').map((c) => [c[1], c[2], c[4]])") == [
        ["regenerate", {"index": 3}, {"kind": "legacy", "fingerprint": "after"}]]


def test_stopped_before_a_word_retry_sends_your_message_again(page):
    page.evaluate("() => { keeps = false; reply(3, 'append'); $('.bubble[data-row=\"3\"] .text').click(); "
                  "press(3, 'retry'); }")
    settle(page, 400)
    assert sent(page) == [] and page.evaluate("calls.filter((c) => c[0] === 'again').length") == 1


def test_delete_from_here_counts_the_reply_it_stopped(page):
    page.evaluate("() => { reply(3, 'append'); $('.bubble[data-row=\"2\"] .text').click(); press(2, 'delete_from'); }")
    assert page.evaluate("$('.act.delete_from').textContent") == "Delete 2? Press again"
    page.evaluate("press(2, 'delete_from')")
    settle(page, 400)
    assert sent(page) == [["delete_from", {"index": 2}, {"confirm_count": 2}]]


def test_delete_from_here_counts_only_what_is_there_when_nothing_was_written(page):
    page.evaluate("() => { keeps = false; reply(3, 'append'); $('.bubble[data-row=\"2\"] .text').click(); "
                  "press(2, 'delete_from'); press(2, 'delete_from'); }")
    settle(page, 400)
    assert sent(page) == [["delete_from", {"index": 2}, {"confirm_count": 1}]]


def test_a_command_refused_while_the_stopped_reply_is_put_away_goes_again(page):
    page.evaluate("""() => { let tries = 0; answers.send = () => (tries += 1) < 3
            ? {ok: false, error: {code: "THREAD_BUSY", message: "Reply in progress."}} : {ok: true};
        reply(3, 'append'); $('.bubble[data-row="3"] .text').click(); press(3, 'delete'); press(3, 'delete'); }""")
    settle(page, 1200)
    assert [one[0] for one in sent(page)] == ["delete_message"] * 3
    assert page.evaluate("$('.status .line').textContent") == "Deleted."


def test_your_message_edited_meanwhile_stops_the_reply_and_goes(page):
    branch_to(page, "t7")
    page.evaluate("() => { reply(3, 'append'); $('.bubble[data-row=\"2\"] .text').click(); press(2, 'edit'); }")
    settle(page, 80)
    assert editor(page)["open"] is True and page.evaluate("calls.some((c) => c[0] === 'stop')") is False
    type_and_press(page, "And two dogs.")
    settle(page, 500)
    assert sent(page) == [["resend_from_user", {"index": 2}, {"text": "And two dogs."}]]
    assert page.evaluate("calls.map((c) => c[0]).filter((name) => name === 'stop' || name === 'send')") == [
        "stop", "send"]
    assert editor(page)["open"] is False


class TestAReplyWrittenAgain:
    @pytest.fixture()
    def again(self, page):
        page.evaluate("""() => { fake.view.conversation.messages.push({index: 3, role: "assistant", text: "Dog two.",
            versions: ["Dog one.", "Dog two."], active: 1, plus_jobs: ["j2"], version_jobs: [["j1"], ["j2"]]});
            reply(3, 'version'); }""")
        settle(page)
        return page

    def test_the_ones_before_it_are_a_turn_away_and_nothing_is_sent(self, again):
        assert again.evaluate("[count(3), words(3)]") == ["3/3", "So far"]
        again.evaluate("turn(3, 'back')")
        assert again.evaluate("[count(3), words(3)]") == ["2/3", "Dog two."]
        again.evaluate("turn(3, 'back')")
        again.evaluate("piece()")
        assert again.evaluate("[count(3), words(3)]") == ["1/3", "Dog one."]
        assert again.evaluate("root().host.isConnected && $('.bubble[data-row=\"3\"]').classList.contains('provisional')") is False
        again.evaluate("() => { turn(3, 'next'); turn(3, 'next'); }")
        assert again.evaluate("[count(3), words(3)]") == ["3/3", "So far and more"]
        assert sent(again) == []

    def test_a_version_turned_to_shows_its_own_pictures(self, again):
        again.evaluate("""() => { const made = (id) => ({id, macro: "krea.cat", family: "krea2", kind: "image",
                state: "done", seq: 3, lane: "forge", prompt: "for " + id, outputs: [], over: true});
            fake.view.conversation.plus.jobs = {j1: made("j1"), j2: made("j2")}; piece(); }""")
        shown = "$$('.bubble[data-row=\"3\"] .jobs').map((node) => node.textContent).join(' ')"
        again.evaluate("turn(3, 'back')")
        settle(again)
        assert "for j2" in again.evaluate(shown) and "for j1" not in again.evaluate(shown)
        again.evaluate("turn(3, 'back')")
        settle(again)
        assert "for j1" in again.evaluate(shown) and "for j2" not in again.evaluate(shown)

    def test_the_one_being_read_stays_as_the_reply_ends_and_is_then_the_threads(self, again):
        again.evaluate("""() => { answers.send = () => { const row = fake.view.conversation.messages[3];
            row.active = 1; row.text = row.versions[1]; setTimeout(() => fake.announce(), 0); return {ok: true}; };
            turn(3, 'back'); ended(true); }""")
        settle(again, 200)
        assert again.evaluate("[count(3), words(3)]") == ["2/3", "Dog two."] and sent(again) == []
        settle(again, 2700)
        assert again.evaluate("calls.filter((c) => c[0] === 'send').map((c) => [c[1], c[2]])") == [
            ["select_version", {"index": 3, "version": 1}]]
        assert again.evaluate("[count(3), words(3)]") == ["2/3", "Dog two."]

    def test_a_counts_next_reply_starts_and_the_one_being_read_stays(self, again):
        again.evaluate("turn(3, 'back')")
        settle(again, 2300)
        # The wait for it is counted from the reply's end, not from the turn.
        again.evaluate("ended(true)")
        settle(again, 500)
        assert sent(again) == []
        again.evaluate("reply(3, 'version')")
        settle(again, 2700)
        assert again.evaluate("[count(3), words(3)]") == ["2/4", "Dog two."] and sent(again) == []

    def test_a_branch_of_a_version_turned_to_stops_nothing(self, again):
        branch_to(again, "t7")
        again.evaluate("() => { turn(3, 'back'); $('.bubble[data-row=\"3\"] .text').click(); press(3, 'branch'); }")
        settle(again, 150)
        assert sent(again) == [["branch", {"index": 3, "version": 1}, {"version": 1}]]
        assert again.evaluate("calls.some((c) => c[0] === 'stop')") is False

    def test_one_carried_on_in_place_is_no_version_more(self, again):
        again.evaluate("reply(3, 'in_place')")
        assert again.evaluate("[count(3), words(3)]") == ["2/2", "So far"]
        again.evaluate("turn(3, 'back')")
        assert again.evaluate("[count(3), words(3)]") == ["1/2", "Dog one."]
        again.evaluate("turn(3, 'next')")
        assert again.evaluate("[count(3), words(3)]") == ["2/2", "So far"]


def test_another_branch_is_a_turn_away_beside_a_message(page):
    page.evaluate("""() => { fake.view.conversation.plus.ways = {"0": [{thread: "t4", version: 0}, {here: true, own: 0, version: 0}]};
        window.threads = {t4: {conversation: {character: "Ada", thread_id: "t4", title: "Cats", revision: "r4"},
            messages: [{index: 0, role: "user", text: "Make a fox."}], threads: [{thread_id: "t4", title: "Cats", plus: true}],
            plus: {on: true}}};
        reply(3, 'append'); }""")
    settle(page)
    assert page.evaluate("count(0)") == "2/2"
    page.evaluate("turn(0, 'back')")
    settle(page, 150)
    assert page.evaluate("$('.threads').value") == "t4" and sent(page) == []
