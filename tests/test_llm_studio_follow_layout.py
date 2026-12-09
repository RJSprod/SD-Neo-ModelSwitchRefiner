"""LLM Studio follows the thread the Forge Assistant writes to: the real page, in Chromium.

The node tests (``tests/test_llm_studio_follow_js.py``) hold each decision; here
the real store and shell run on a Forge-shaped page with LLM Studio's tab and its
refresh bridge, and nothing between them is stood in for: a message sent from the
panel presses the bridge once it is accepted and again once its reply has ended,
while LLM Studio's tab is not even shown; choosing the tab presses it with the
conversation's thread, the first time; the window or the page coming back with
the tab showing presses it, once for the moment; and nothing is pressed for a
window that comes back on another tab. The tab is switched the way Gradio 4.40
switches one -- the buttons' selection and the panels' inline display -- so the
host's own watch hears it.
"""

from __future__ import annotations

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_assistant_layout import browser, open_page, settle  # noqa: E402,F401

SETTLE_MS = 450
"""Past the shell's 250 ms gathering of one moment's presses."""

BRIDGE = """() => {
    const nav = document.querySelector('#tabs .tab-nav');
    const button = document.createElement('button');
    button.setAttribute('role', 'tab');
    button.id = 'tab_llm_studio-button';
    button.setAttribute('aria-controls', 'tab_llm_studio');
    button.setAttribute('aria-selected', 'false');
    button.textContent = 'LLM Studio';
    nav.appendChild(button);
    const panel = document.createElement('div');
    panel.id = 'tab_llm_studio';
    panel.className = 'tabitem';
    panel.setAttribute('role', 'tabpanel');
    panel.style.display = 'none';
    // As mc_llm_chat_panel.py builds them: two hidden boxes and a hidden button.
    panel.innerHTML =
        '<div id="mc-llm-chat-refresh-at" class="block hidden"><textarea></textarea></div>'
        + '<div id="mc-llm-chat-follow-at" class="block hidden"><textarea></textarea></div>'
        + '<button id="mc-llm-chat-refresh-now" class="hidden">Refresh this conversation</button>';
    document.querySelector('#tabs').appendChild(panel);
    const at = panel.querySelector('#mc-llm-chat-refresh-at textarea');
    const follow = panel.querySelector('#mc-llm-chat-follow-at textarea');
    window.heard = [];
    [at, follow].forEach((area) => area.addEventListener('input',
        () => window.heard.push(area.value)));
    window.pressed = [];
    panel.querySelector('#mc-llm-chat-refresh-now').addEventListener('click',
        () => window.pressed.push({thread: at.value, follow: follow.value}));
    // Gradio's own switch: the buttons' selection and each panel's inline display.
    window.choose = (id) => {
        document.querySelectorAll('#tabs .tab-nav button').forEach((each) => {
            const on = each.getAttribute('aria-controls') === id;
            each.setAttribute('aria-selected', on ? 'true' : 'false');
            each.classList.toggle('selected', on);
        });
        document.querySelectorAll('#tabs > .tabitem').forEach((each) => {
            each.style.display = each.id === id ? 'block' : 'none';
        });
    };
    // A store that has met its server, which this page has none of.
    const store = forgeAssistant.shell.store;
    store.start = () => Promise.resolve();
    store.look = () => Promise.resolve(null);
    store.check = () => Promise.resolve(null);
    store.refresh = () => Promise.resolve(null);
    store.review = () => {};
    window.sent = [];
    store.request = (path, options) => {
        if (path === '/commands') {
            window.sent.push(JSON.parse(options.body).action);
            return Promise.resolve({ok: true, operation_id: 'op-1', phase: 'accepted',
                resulting_conversation: {character: 'Ada', thread_id: 't1'}});
        }
        return new Promise(() => {});
    };
    Object.assign(store, {ready: true, error: '', serverEpoch: 'e'});
    store.selection = Object.assign({}, store.selection, {character: 'Ada', thread: 't1'});
}"""

ENDED = """() => forgeAssistant.shell.store.apply({protocol_version: 2, server_epoch: 'e',
    stream_cursor: 1, kind: 'operation_terminal', operation_id: 'op-1', operation_seq: 2,
    conversation: {character: 'Ada', thread_id: 't1'},
    payload: {phase: 'completed', status: 'Done.'}})"""


def presses(page) -> list:
    return page.evaluate("() => window.pressed.slice()")


def test_llm_studio_is_pressed_when_the_thread_moves_and_when_it_is_shown(browser):
    page = open_page(browser, 1400, 900)
    try:
        page.evaluate(BRIDGE)
        settle(page, 2)

        # A message sent from the panel: pressed once accepted, the tab unseen.
        page.evaluate("""() => { const store = forgeAssistant.shell.store;
            return store.send(store.envelope('send', {payload: {text: 'from the panel'}})); }""")
        page.wait_for_timeout(SETTLE_MS)
        accepted = presses(page)
        # Its reply ended, heard on the feed: pressed again.
        page.evaluate(ENDED)
        page.wait_for_timeout(SETTLE_MS)
        ended = presses(page)

        # The tab chosen: pressed with the conversation's thread, this once.
        page.evaluate("() => window.choose('tab_llm_studio')")
        page.wait_for_timeout(SETTLE_MS)
        shown = presses(page)
        workspace = page.evaluate("() => forgeAssistant.shell.activeWorkspace")

        # The window coming back with the tab showing: a press; the page
        # coming back: a press; both in one moment, as they come: one press.
        page.evaluate("() => window.dispatchEvent(new Event('focus'))")
        page.wait_for_timeout(SETTLE_MS)
        focused = presses(page)
        page.evaluate("() => document.dispatchEvent(new Event('visibilitychange'))")
        page.wait_for_timeout(SETTLE_MS)
        visible = presses(page)
        page.evaluate("""() => { window.dispatchEvent(new Event('focus'));
            document.dispatchEvent(new Event('visibilitychange')); }""")
        page.wait_for_timeout(SETTLE_MS)
        returned = presses(page)

        # Another tab, and the window coming back to it: nothing.
        page.evaluate("() => window.choose('tab_txt2img')")
        page.wait_for_timeout(SETTLE_MS)
        page.evaluate("() => window.dispatchEvent(new Event('focus'))")
        page.wait_for_timeout(SETTLE_MS)
        away = presses(page)

        # Chosen again: a look, with no thread to follow this time.
        page.evaluate("() => window.choose('tab_llm_studio')")
        page.wait_for_timeout(SETTLE_MS)
        again = presses(page)
        heard = page.evaluate("() => window.heard.slice()")
        sent = page.evaluate("() => window.sent.slice()")
    finally:
        page.close()

    assert sent == ["send"]
    assert accepted == [{"thread": "t1", "follow": ""}]
    assert ended[1:] == [{"thread": "t1", "follow": ""}]
    assert workspace == "tab_llm_studio"
    assert shown[2:] == [{"thread": "", "follow": "t1"}]
    assert focused[3:] == [{"thread": "", "follow": ""}], "the window come back"
    assert visible[4:] == [{"thread": "", "follow": ""}], "the page come back"
    assert returned[5:] == [{"thread": "", "follow": ""}], "the moment's two signs, one press"
    assert away == returned, "nothing for a window that comes back on another tab"
    assert again[6:] == [{"thread": "", "follow": ""}]
    assert len(heard) == 2 * len(again), "both boxes written as typing for every press"
