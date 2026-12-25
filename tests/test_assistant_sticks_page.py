"""Your message and the reply's words stay on screen in the panel, in Chromium.

2026-12-10: "immediate after submit a reply, i often see my message disappear as
the LLM goes through its generating states. I want to make sure my reply sticks
when send it, and continue to see LLM reply in realtime building on page. Nothing
should disappear once shown. Most recent is always expected."

The Forge Assistant's panel with its real store (``forge_assistant_store.js``),
whose requests are held here and answered in the order a slow server answers them:
an idle look asked just before Send lands after the snapshot that holds your
message, and the snapshot asked as the reply ends lands after the end. Every frame
the browser draws is read for your message and the reply's words; once either has
been drawn, no frame is without it. ``tests/test_assistant_sticks_js.py`` holds the
store's rules one by one.
"""

from __future__ import annotations

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_assistant_layout import ORIGIN, _answer, _launch, page_html, settle  # noqa: E402

HELD = r"""
(() => {
const store = forgeAssistant.shell.store;
store.serverEpoch = "e";
store.ready = true;
// Nothing here opens a feed or asks after a reply: the test says what happens.
store.review = () => {};
store.connect = () => Promise.resolve();
store.ensureFeed = () => Promise.resolve();
window.asked = [];
store.request = (path, options) => new Promise((resolve, reject) => {
    asked.push({path, resolve, reject, body: options && options.body ? JSON.parse(options.body) : null});
});
window.answer = (at, value) => asked[at].resolve(value);
const message = (index, role, text) => ({index, role, text, active: 0, versions: [text]});
window.thread = (revision, texts, operation) => ({
    conversation: {character: "Ada", thread_id: "t1", revision},
    messages: texts.map((text, index) => message(index, index % 2 ? "assistant" : "user", text)),
    operation: operation || null, failure: null, characters: ["Ada"]});
let cursor = 0;
window.event = (kind, said) => { const {revision, ...payload} = said;
    return store.apply({protocol_version: 2, server_epoch: "e",
        stream_cursor: ++cursor, kind, operation_id: "op1", operation_seq: cursor,
        conversation_revision: revision === undefined ? null : revision,
        conversation: {character: "Ada", thread_id: "t1"}, payload}); };
window.bubbles = () => [...document.querySelectorAll("#forge-assistant-root .forge-assistant-bubble")]
    .map((node) => ({mine: node.classList.contains("forge-assistant-mine"),
                     text: node.querySelector(".forge-assistant-text").textContent.trim(),
                     provisional: node.classList.contains("forge-assistant-provisional"),
                     actions: !!node.dataset.actions}));
// What every frame showed: once your message or the reply's words are drawn,
// a frame without them is a frame they disappeared in.
window.gone = [];
window.seen = {mine: false, reply: false};
const look = () => {
    const texts = bubbles().map((bubble) => bubble.text);
    const mine = texts.indexOf("And now?") >= 0;
    const reply = texts.some((text) => text.indexOf("Let me") === 0);
    if (seen.mine && !mine) gone.push(["mine", texts]);
    if (seen.reply && !reply) gone.push(["reply", texts]);
    seen.mine = seen.mine || mine;
    seen.reply = seen.reply || reply;
    requestAnimationFrame(look);
};
requestAnimationFrame(look);
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
store.refresh();
})();
"""

ACCEPTED = {"ok": True, "operation_id": "op1", "phase": "accepted", "revision": 5,
            "resulting_conversation": {"character": "Ada", "thread_id": "t1"},
            "target": {"index": 3, "kind": "append", "version": 0}, "speech_turn_id": ""}


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        found = _launch(playwright)
        if found is None:
            pytest.skip("no Chromium to render with")
        yield found
        found.close()


@pytest.fixture()
def panel(browser):
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.set_default_timeout(10000)
    html = page_html()
    page.route(ORIGIN + "/**", lambda route: _answer(route, html))
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell)")
    page.click(".forge-assistant-launcher")
    page.wait_for_function("forgeAssistant.shell.state.panelOpen === true", timeout=3000)
    settle(page)
    page.add_script_tag(content=HELD)
    page.evaluate("answer(0, thread(4, ['Hi', 'Hello']))")
    page.wait_for_function("bubbles().length === 2")
    yield page
    page.close()


def frames(page, count=3):
    """Let the browser draw `count` frames."""
    page.evaluate("(count) => new Promise((done) => { const step = (left) => left ? "
                  "requestAnimationFrame(() => step(left - 1)) : done(); step(count); })", count)


def send(page):
    """Your message typed and sent; the idle look asked just before it is held."""
    # asked[1]: slow to answer. Not waited on here: it is held until the test answers it.
    page.evaluate("() => { forgeAssistant.shell.store.refresh(); }")
    page.fill(".forge-assistant-input", "And now?")
    page.evaluate("forgeAssistant.shell.store.setDraftText('And now?')")
    page.click(".forge-assistant-send")
    page.wait_for_function("asked.length === 3 && asked[2].path === '/commands'")
    page.evaluate("(accepted) => answer(2, accepted)", ACCEPTED)   # asked[3]: the snapshot after Send
    page.wait_for_function("asked.length === 4")
    frames(page)


def test_your_message_is_drawn_as_send_is_accepted_and_stays(panel):
    send(panel)
    drawn = panel.evaluate("bubbles()")
    assert [bubble["text"] for bubble in drawn] == ["Hi", "Hello", "And now?"]
    # Yours, with nothing to offer until the thread holds it.
    assert drawn[-1]["mine"] is True and drawn[-1]["actions"] is False
    # The reply starts; the idle look from before Send lands last.
    panel.evaluate("event('reply_patch', {text: 'Let me', target_index: 3, phase: 'generating'})")
    frames(panel)
    panel.evaluate("answer(3, thread(5, ['Hi', 'Hello', 'And now?'], "
                   "{operation_id: 'op1', phase: 'generating', target_index: 3, result_revision: 5}))")
    frames(panel)
    panel.evaluate("answer(1, thread(4, ['Hi', 'Hello']))")
    frames(panel, 5)
    drawn = panel.evaluate("bubbles()")
    assert [bubble["text"] for bubble in drawn] == ["Hi", "Hello", "And now?", "Let me"]
    # The thread holds yours now: its actions are there.
    assert drawn[2]["actions"] is True
    assert drawn[3]["provisional"] is True
    assert panel.evaluate("gone") == []


def test_the_replys_words_stay_from_their_end_until_the_saved_reply_lands(panel):
    send(panel)
    panel.evaluate("answer(3, thread(5, ['Hi', 'Hello', 'And now?'], "
                   "{operation_id: 'op1', phase: 'generating', target_index: 3, result_revision: 5}))")
    panel.evaluate("event('operation_accepted', {phase: 'accepted', revision: 5, target_index: 3})")
    for words in ("Let me", "Let me see", "Let me see what"):
        panel.evaluate("(words) => event('reply_patch', {text: words, target_index: 3, "
                       "phase: 'generating'})", words)
        frames(panel, 2)
    panel.evaluate("event('operation_terminal', {phase: 'completed', text: 'Let me see what we have.', "
                   "revision: 6})")
    # The end asks for the thread again (asked[4]); until it lands, the words stay.
    panel.wait_for_function("asked.length === 5")
    frames(panel, 5)
    drawn = panel.evaluate("bubbles()")
    assert drawn[-1]["text"] == "Let me see what we have."
    panel.evaluate("answer(4, thread(6, ['Hi', 'Hello', 'And now?', 'Let me see what we have.']))")
    frames(panel, 5)
    drawn = panel.evaluate("bubbles()")
    assert [bubble["text"] for bubble in drawn][-2:] == ["And now?", "Let me see what we have."]
    assert drawn[-1]["provisional"] is False
    assert panel.evaluate("gone") == []
    assert panel.evaluate("seen") == {"mine": True, "reply": True}
