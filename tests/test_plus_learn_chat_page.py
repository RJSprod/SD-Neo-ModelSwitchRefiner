"""Learn's conversation in Conversation+'s room: Ask about this, Back, Start over (docs/28 §43).

The user, 2026-12-11 and 2026-12-12: "the learn guide should have a special mode where its
content is loaded by the LLM so i can talk with the LLM about it", and "The learn chat
should be in the character from the conversation that is currently set".

The room is drawn as ``test_plus_page`` draws it, with the real pop-over and Learn's
sheet; the store and the routes are its stand-ins, and Learn's conversation is the
thread ``.learn`` the store reads.
"""

from __future__ import annotations

from test_plus_learn_page import SMALL, serve_guide
from test_plus_page import browser, page, settle  # noqa: F401

ASK = ".mc-sheet-layer[data-sheet=\"plus-learn\"] .mc-plus-learn-ask"

LEARN = {"conversation": {"character": "Ada", "thread_id": ".learn", "title": "Learn", "revision": "rl"},
         "messages": [],
         "threads": [{"thread_id": "t1", "title": "Cats", "plus": True}],
         "plus": {"on": False}}

CATS = {"conversation": {"character": "Ada", "thread_id": "t1", "title": "Cats", "revision": "r1"},
        "messages": [{"index": 0, "role": "user", "text": "Make a cat."},
                     {"index": 1, "role": "assistant", "text": "Here it is."}],
        "threads": [{"thread_id": "t1", "title": "Cats", "plus": True}],
        "plus": {"on": True}}

ASKED = [{"index": 0, "role": "user", "text": "What is a macro?"},
         {"index": 1, "role": "assistant", "text": "A tab's settings, kept under a name."},
         {"index": 2, "role": "user", "text": "And Ask first?"},
         {"index": 3, "role": "assistant", "text": "It waits for Run."}]


def serve_learn(page, refusal="", context=0, model_context=0):
    """``POST /plus/learn`` answered as the route answers it, or refused with ``refusal``;
    ``POST /plus/learn/close`` as it answers with nothing being written; and the two
    threads the store reads. Each close is counted in ``calls`` with whether it was sent
    to outlive the page (``keepalive``)."""
    page.evaluate("""([learn, cats, refusal, context, modelContext]) => {
        window.threads = Object.assign({}, window.threads, {".learn": learn, t1: cats});
        const serve = window.serve;
        window.serve = (method, path, body) => {
            if (path === "/plus/learn" && method === "POST") {
                return refusal ? new Error(refusal)
                    : {ok: true, character: body.character, thread_id: ".learn", title: "Learn",
                       created: true, context: context, model_context: modelContext};
            }
            if (path === "/plus/learn/close" && method === "POST") {
                return {ok: true, stopped: true, when: "now"};
            }
            return serve(method, path, body);
        };
        if (!window.fake.closesCounted) {
            const request = window.fake.request.bind(window.fake);
            window.fake.request = (path, options) => {
                if (path === "/plus/learn/close") {
                    calls.push(["close", !!(options && options.keepalive)]);
                }
                return request(path, options);
            };
            window.fake.closesCounted = true;
        }
    }""", [LEARN, CATS, refusal, context, model_context])


def closes(page):
    """Each close of Learn the page sent: whether it was sent to outlive the page."""
    return page.evaluate("calls.filter((c) => c[0] === 'close').map((c) => c[1])")


def ask(page):
    """Learn's sheet opened from the room's head, and Ask about this pressed."""
    page.evaluate("$('.head .learn').click()")
    settle(page, 150)
    page.click(ASK)
    settle(page, 150)


def in_learn(page, messages=None, **contexts):
    serve_guide(page, SMALL)
    serve_learn(page, **contexts)
    if messages is not None:
        page.evaluate("(rows) => { window.threads['.learn'].messages = rows; }", messages)
    page.evaluate("openPlus()")
    settle(page)
    ask(page)


def drawn(page):
    return page.evaluate("""() => ({
        learnbar: !$('.learnbar').hidden,
        text: $('.learn-text').textContent,
        back: $('.learn-back').textContent,
        start: $('.learn-start').textContent,
        startOff: $('.learn-start').disabled,
        plusbar: !$('.plusbar').hidden,
        banner: !$('.banner').hidden,
        threads: !$('.threads').hidden,
        fresh: !$('.head .new:not(.macros):not(.learn):not(.gallery):not(.manage-threads)').hidden,
        clip: !$('.composer .clip').hidden,
        placeholder: $('.input').placeholder,
        line: $('.status .line').textContent,
        learning: $('.studio').classList.contains('learning')})""")


def selects(page):
    return page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))")


# ------------------------------------------------------------ Ask about this --


def test_learns_sheet_offers_ask_about_this_with_the_character(page):
    serve_guide(page, SMALL)
    serve_learn(page)
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("$('.head .learn').click()")
    settle(page, 150)

    found = page.evaluate(f"""() => {{ const button = document.querySelector('{ASK}');
        return button && {{text: button.textContent, title: button.title, off: button.disabled,
                          start: button.parentNode.classList.contains('mc-sheet-foot-start')}}; }}""")

    assert found == {"text": "Ask about this", "off": False, "start": True,
                     "title": "Talk with Ada about Conversation+: they answer from its detailed guide"}
    assert page.evaluate("requests('POST', '/plus/learn').length") == 0, "nothing is opened until asked"


def test_ask_about_this_opens_the_characters_learn_conversation(page):
    in_learn(page)

    assert page.evaluate("requests('POST', '/plus/learn').map((c) => c[3])") == [{"character": "Ada"}]
    assert selects(page) == [["Ada", ".learn"]]
    assert page.evaluate("!document.querySelector('.mc-sheet-layer[data-sheet=\"plus-learn\"]')"), \
        "the sheet is put away"
    found = drawn(page)
    assert found["learnbar"] and found["learning"]
    assert found["text"] == "Ada answers from Conversation+'s detailed guide. Nothing is made here."
    assert found["back"] == "‹ Back to Cats"
    assert found["start"] == "Start over" and found["startOff"] is True, "nothing to start over yet"
    assert not found["plusbar"] and not found["banner"]
    assert not found["threads"] and not found["fresh"], "Learn's is no thread of the bank"
    assert not found["clip"], "words only"
    assert found["placeholder"] == "Ask Ada about Conversation+…"
    assert found["line"] == "Ask Ada anything about Conversation+."
    assert page.evaluate("root().activeElement === $('.input')"), "the box has the keyboard"


def test_the_room_stays_on_it_once_its_bank_is_read(page):
    in_learn(page)
    page.evaluate("forgeAssistant.plus.current().loadPlusThreads(true)")
    settle(page, 150)
    page.evaluate("fake.announce()")
    settle(page, 150)

    assert selects(page) == [["Ada", ".learn"]]


def test_a_refusal_is_said_and_logged_and_nothing_moves(page):
    serve_guide(page, SMALL)
    serve_learn(page, refusal="Choose who you are talking to in LLM Studio's Conversation first.")
    page.evaluate("openPlus()")
    settle(page)
    ask(page)

    assert selects(page) == []
    assert page.evaluate("$('.status .line').textContent") == (
        "Choose who you are talking to in LLM Studio's Conversation first.")
    assert page.evaluate("calls.filter((c) => c[0] === 'logged').map((c) => [c[1], c[2]])") == [
        ["Choose who you are talking to in LLM Studio's Conversation first.", "warn"]]
    assert drawn(page)["learnbar"] is False


def test_from_learns_conversation_the_sheet_offers_no_second_ask(page):
    in_learn(page)
    page.evaluate("$('.head .learn').click()")
    settle(page, 150)

    assert page.evaluate(f"!document.querySelector('{ASK}')")
    assert page.evaluate("!!document.querySelector('.mc-sheet-layer[data-sheet=\"plus-learn\"]')")


# ------------------------------------------------------------------- Back --


def test_back_puts_the_room_on_the_thread_it_asked_from(page):
    in_learn(page)
    page.click("#mc-plus-room >> .learn-back")
    settle(page, 150)

    assert selects(page) == [["Ada", ".learn"], ["Ada", "t1"]]
    found = drawn(page)
    assert not found["learnbar"] and not found["learning"]
    assert found["plusbar"] and found["threads"] and found["fresh"] and found["clip"]
    assert found["placeholder"] == "Message…  @ for a macro"


def test_with_nothing_remembered_back_leaves_it_to_the_room(page):
    """After a reload the room may be on Learn's conversation with no thread to go
    back to: Back then asks for none, and the room goes to the thread it keeps."""
    serve_learn(page)
    page.evaluate("""() => {
        fake.view.selection = {character: 'Ada', thread: '.learn', epoch: 'el'};
        fake.view.conversation = JSON.parse(JSON.stringify(window.threads['.learn']));
    }""")
    page.evaluate("openPlus()")
    settle(page, 150)
    assert drawn(page)["back"] == "‹ Back to your thread"

    page.click("#mc-plus-room >> .learn-back")
    settle(page, 200)

    assert selects(page)[:2] == [["Ada", ""], ["Ada", "t1"]]
    assert drawn(page)["learnbar"] is False


# ------------------------------------------------------------ closing Learn --
# 2026-12-12: "we can keep the history of the text (thread) that was put into the learn
# conversation, but let's not keep the cache around after it closes". However the room
# leaves Learn's conversation, the page says so once (POST /plus/learn/close), and the
# server stops the model's start of its own for it (mc_plus_learn.close).


def test_back_closes_it_on_the_server_once(page):
    in_learn(page)
    assert closes(page) == []

    page.click("#mc-plus-room >> .learn-back")
    settle(page, 150)
    page.evaluate("fake.announce()")
    settle(page, 100)

    assert closes(page) == [True]


def test_another_thread_closes_it_too(page):
    in_learn(page)

    page.evaluate("fake.select('Ada', 't1')")
    settle(page, 150)

    assert closes(page) == [True]


def test_a_page_put_away_on_it_closes_it(page):
    in_learn(page)

    page.evaluate("window.dispatchEvent(new Event('pagehide'))")
    settle(page, 50)

    assert closes(page) == [True]


def test_a_page_put_away_anywhere_else_closes_nothing(page):
    serve_learn(page)
    page.evaluate("openPlus()")
    settle(page)

    page.evaluate("window.dispatchEvent(new Event('pagehide'))")
    settle(page, 50)

    assert closes(page) == []


def test_opened_again_and_left_again_it_is_closed_again(page):
    in_learn(page)
    page.click("#mc-plus-room >> .learn-back")
    settle(page, 150)
    ask(page)
    assert drawn(page)["learning"]

    page.click("#mc-plus-room >> .learn-back")
    settle(page, 150)

    assert closes(page) == [True, True]


def test_the_bar_says_learns_limit_and_the_threads(page):
    """Two numbers, at the user's word: "they should have different values"."""
    in_learn(page, context=65_536, model_context=8_192)

    assert drawn(page)["text"] == ("Ada answers from Conversation+'s detailed guide. Nothing is "
                                   "made here. Learn runs the model at 65,536 tokens; your "
                                   "threads keep 8,192.")


def test_the_bar_says_what_it_knows(page):
    in_learn(page, context=65_536)

    assert drawn(page)["text"].endswith(" Learn runs the model at 65,536 tokens.")


def test_without_the_numbers_it_says_neither(page):
    in_learn(page, model_context=8_192)

    assert drawn(page)["text"] == ("Ada answers from Conversation+'s detailed guide. Nothing is "
                                   "made here.")


# --------------------------------------------------------------- words only --


def test_a_message_from_it_is_words_with_nothing_of_conversation_plus(page):
    in_learn(page)
    page.evaluate("""() => {
        const submit = fake.submit;
        fake.submit = function (extra) {
            calls.push(['extra', extra === undefined ? null : extra]);
            return submit.call(this);
        };
        fake.submitUpdates = () => { calls.push(['updates']); return Promise.resolve(null); };
        // As the store reads it: the message is a macro's update and nothing else.
        NS.onlyUpdates = (text) => String(text).trim() === '@krea.cat.update' ? ['krea.cat'] : null;
    }""")
    page.fill("#mc-plus-room >> .input", "@krea.cat.update")
    page.press("#mc-plus-room >> .input", "Enter")
    settle(page, 150)

    assert page.evaluate("calls.filter((c) => c[0] === 'extra').map((c) => c[1])") == [None]
    assert page.evaluate("calls.filter((c) => c[0] === 'updates').length") == 0, \
        "a macro's update is a question here, never a save"


def test_no_banner_stands_over_it(page):
    """With no macros yet the room's banner says so over a thread of the bank; Learn's
    conversation is no such thread, and the Learn bar is all that stands over it."""
    page.evaluate("window.MACROS = []")
    in_learn(page)

    found = drawn(page)
    assert found["learnbar"] and not found["banner"]


def test_but_from_a_thread_of_the_bank_it_turns_the_thread_on(page):
    page.evaluate("""() => {
        const submit = fake.submit;
        fake.submit = function (extra) {
            calls.push(['extra', extra === undefined ? null : extra]);
            return submit.call(this);
        };
    }""")
    page.evaluate("openPlus()")
    settle(page)
    page.fill("#mc-plus-room >> .input", "a cat please")
    page.press("#mc-plus-room >> .input", "Enter")
    settle(page, 150)

    assert page.evaluate("calls.filter((c) => c[0] === 'extra').map((c) => c[1])") == [
        {"payload": {"plus": True}}]


def test_its_at_list_stays_shut(page):
    in_learn(page)
    page.fill("#mc-plus-room >> .input", "what does @kre")
    page.evaluate("$('.input').dispatchEvent(new Event('input'))")
    settle(page, 150)

    assert page.evaluate("$('.atlist').hidden")


def test_a_pasted_picture_is_refused_in_a_sentence(page):
    in_learn(page)
    page.evaluate("""() => {
        NS.shell.pastedFiles = () => { calls.push(['pasted']); return [{name: 'a.png'}]; };
        $('.input').dispatchEvent(new Event('paste', {bubbles: true, cancelable: true}));
    }""")
    settle(page, 100)

    assert page.evaluate("calls.filter((c) => c[0] === 'picked').length") == 0
    assert page.evaluate("$('.status .line').textContent") == (
        "Learn's conversation takes words only. Ask in words, or go back to your thread to send a "
        "picture or a video.")


def test_but_a_thread_of_the_bank_takes_it(page):
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("""() => {
        NS.shell.pastedFiles = () => [{name: 'a.png'}];
        $('.input').dispatchEvent(new Event('paste', {bubbles: true, cancelable: true}));
    }""")
    settle(page, 100)

    assert page.evaluate("calls.filter((c) => c[0] === 'picked').map((c) => c[1])") == ["a.png"]


# ------------------------------------------------------------ its messages --


def actions_of(page, index):
    page.evaluate(f"$$('.bubble').find((b) => b.dataset.index === '{index}').click()")
    settle(page, 80)
    return page.evaluate("$$('.actions .act').map((b) => b.textContent)")


def test_a_tapped_message_offers_nothing_that_branches(page):
    in_learn(page, ASKED)

    assert actions_of(page, 3) == ["Retry", "Continue", "Copy", "Delete", "Delete from here"]
    assert actions_of(page, 1) == ["Copy", "Delete", "Delete from here"], \
        "an earlier reply is written again only in a branch, which Learn's never makes"
    assert actions_of(page, 2) == ["Copy", "Delete", "Delete from here"], "no Edit: an edit is a branch"


def test_start_over_asks_twice_then_empties_it(page):
    in_learn(page, ASKED)
    assert drawn(page)["startOff"] is False

    page.click("#mc-plus-room >> .learn-start")
    settle(page, 50)
    assert page.evaluate("$('.learn-start').textContent") == "Start over? Press again"
    assert page.evaluate("calls.filter((c) => c[0] === 'send').length") == 0

    page.click("#mc-plus-room >> .learn-start")
    settle(page, 100)
    sent = page.evaluate("calls.filter((c) => c[0] === 'send').map((c) => c.slice(1))")
    assert len(sent) == 1
    action, target, payload, revision = sent[0]
    assert action == "delete_from"
    assert target["index"] == 0
    assert payload == {"confirm_count": 4}
    assert revision == {"kind": "legacy", "fingerprint": "rl"}
    assert page.evaluate("$('.learn-start').textContent") == "Start over"
    assert page.evaluate("$('.status .line').textContent") == "Started over."


def test_an_unpressed_start_over_comes_back(page):
    in_learn(page, ASKED)
    page.click("#mc-plus-room >> .learn-start")
    page.wait_for_timeout(3300)

    assert page.evaluate("$('.learn-start').textContent") == "Start over"
    assert page.evaluate("$('.learn-start').getAttribute('data-armed')") is None
