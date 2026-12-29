"""Conversation+'s cards in the Forge Assistant's panel and the WanGP studio, in Chromium.

2026-12-09: "I just created a macro and tried to create an image with moss, the
model but it did not generate an image or return one inline". Conversation+'s
cards -- what a macro is doing, what it made, Cancel and Again, Run when the
thread asks first -- were drawn by its own room alone: the panel and the studio,
the same conversation, showed a reply's call as markup and nothing of what it
made. Now each keeps a ``Cards`` of its own (``javascript/forge_assistant_plus.js``)
and says where they go: the panel in a shadow root of each bubble's own, the
studio in its room's.

The panel is the Forge-shaped page ``tests/test_assistant_layout.py`` builds,
with every ``forge_assistant*.js`` script and the stylesheet, and its store's
requests answered here. The studio is ``tests/test_assistant_studio_layout.py``'s
frame and stand-ins, with Conversation+'s script loaded before the studio's as
Forge loads them.
"""

from __future__ import annotations

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

import test_assistant_studio_layout as studio_page  # noqa: E402
from test_assistant_layout import ORIGIN, _answer, _launch, page_html, settle  # noqa: E402

GIF = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
OUTPUT = "/model-chain/conversation/v2/plus/output/j1/1"
REPLY = ('Here is your fox.\n\n<macro name="moss.image">A red fox asleep in snow</macro>\n'
         '[@image.1 made by @moss.image]')


def job(**fields):
    shown = {"id": "j1", "macro": "moss.image", "family": "moss", "kind": "image", "state": "done",
             "state_text": "Done", "status": "", "error": "", "seq": 3, "lane": "forge", "task": "",
             "prompt": "A red fox asleep in snow", "draft": "a fox", "fixed": False, "refine": False,
             "outputs": [{"kind": "image", "number": 1, "width": 64, "height": 48, "url": OUTPUT}],
             "over": True}
    shown.update(fields)
    return shown


def view(plus, text=REPLY, ids=("j1",), extra=None):
    rows = [{"index": 0, "role": "user", "active": 0, "versions": ["q"],
             "text": "@moss.image a fox asleep in snow"},
            {"index": 1, "role": "assistant", "active": 0, "versions": ["a"], "text": text,
             "plus_jobs": list(ids)}]
    if extra:
        rows.extend(extra)
    return {"conversation": {"conversation": {"character": "Ada", "thread_id": "t1", "revision": 4},
                             "messages": rows, "plus": plus},
            "selection": {"character": "Ada", "thread": "t1", "epoch": "e1"}, "unread": 0,
            "operation": None}


# The panel's store, as Conversation+ asks it: its requests and its pictures
# answered here, every one kept.
PANEL_FAKES = r"""
window.calls = [];
window.answers = {};
const store = window.forgeAssistant.shell.store;
store.picture = (address) => { calls.push(["picture", address]); return Promise.resolve("__GIF__"); };
store.fetchPicture = (address) => store.picture(address);
store.refresh = () => { calls.push(["refresh"]); return Promise.resolve(null); };
store.request = (path, options) => {
    const settings = options || {};
    const method = settings.method || "GET";
    const body = settings.body ? JSON.parse(settings.body) : null;
    calls.push(["request", method, path, body]);
    if (path.indexOf("/plus/jobs?") === 0) return Promise.resolve(answers.jobs || {ok: true, jobs: [], busy: false});
    const acted = /^\/plus\/jobs\/([^/]+)\/([a-z]+)$/.exec(path);
    if (acted) return Promise.resolve({ok: true, job: {id: acted[1], state: "queued", seq: 99, outputs: []}});
    if (path === "/plus/macros") return Promise.resolve({ok: true, macros: [], kinds: {image: "New picture"},
                                                         families: {moss: "MOSS-Image"}, targets: {}, can: {}});
    if (path === "/plus/thread") return Promise.resolve({ok: true, on: !!body.on});
    return Promise.reject(new Error("no such route: " + path));
};
window.requests = (method, prefix) => calls.filter((c) => c[0] === "request" && c[1] === method
                                                      && c[2].indexOf(prefix) === 0);
window.draw = (view) => forgeAssistant.shell.renderTranscript(view);
window.reply = () => [...document.querySelectorAll("#forge-assistant-root .forge-assistant-reply")].pop();
window.cardsOf = (bubble) => {
    const host = bubble.querySelector(":scope > .forge-assistant-plus");
    return host ? [...host.shadowRoot.querySelectorAll(".job")] : [];
};
""".replace("__GIF__", GIF)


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
    html = page_html()
    page.route(ORIGIN + "/**", lambda route: _answer(route, html))
    page.goto(ORIGIN + "/")
    page.wait_for_function("!!(window.forgeAssistant && window.forgeAssistant.shell && window.forgeAssistant.plus)")
    page.click(".forge-assistant-launcher")
    page.wait_for_function("forgeAssistant.shell.state.panelOpen === true", timeout=3000)
    page.add_script_tag(content=PANEL_FAKES)
    settle(page)
    yield page
    page.close()


# The picture a card shows is its tile in the reply's gallery, at the card's top
# (docs/28 §91.4): the card's own place for a picture is kept, hidden.
TILE = ".job-strip .strip-item .job-out"


def test_the_panel_shows_a_replys_card_with_what_it_made_and_its_call_by_name_on_it(panel):
    """2026-12-21: "I have only one sub component "in reply card" gallery". The call
    goes by its name on the card alone: the reply's words name it no more."""
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1 && "
                            "!!cardsOf(reply())[0].querySelector('%s img[src]')" % TILE)
    found = panel.evaluate("""(tile) => { const bubble = reply(); const card = cardsOf(bubble)[0];
        const host = bubble.querySelector(':scope > .forge-assistant-plus');
        const shown = card.querySelector(tile);
        return {html: bubble.querySelector('.forge-assistant-text').innerHTML,
                words: bubble.querySelector('.forge-assistant-text').textContent,
                name: card.querySelector('.job-name').textContent,
                state: card.querySelector('.job-state').textContent,
                tiles: card.querySelectorAll('.strip-item').length,
                src: shown.querySelector('img').getAttribute('src'),
                caption: !!card.querySelector('.job-out figcaption, .strip-item figcaption'),
                title: shown.title,
                alt: shown.querySelector('img').alt,
                own: card.querySelector('.job-media').hidden,
                acts: [...card.querySelectorAll('.job-act')].map((b) => b.textContent),
                // After the words and before the actions.
                after: host.previousElementSibling.className,
                before: host.nextElementSibling && host.nextElementSibling.className,
                asked: calls.filter((c) => c[0] === 'picture').map((c) => c[1])}; }""", TILE)

    assert "<macro" not in found["html"] and "&lt;macro" not in found["html"]
    # The words are the reply's alone: no "@moss.image" line, no result line.
    assert "Here is your fox." in found["words"]
    assert "@moss.image" not in found["words"] and "[@image.1" not in found["words"]
    assert found["name"] == "@moss.image"
    assert found["state"] == "Done"
    # One tile, the picture; the card's own place for it hidden.
    assert found["tiles"] == 1 and found["own"] is True
    # No words under the picture in the panel either: its number is its title and alt.
    assert found["src"] == GIF and found["caption"] is False
    assert found["alt"] == "@image.1" and found["title"] == "Picture 1 \u00b7 @image.1"
    # A finished card whose prompt the model wrote can re-roll it (docs/28 §24).
    assert found["acts"] == ["Again", "Re-roll prompt", "LoRAs"]
    assert "forge-assistant-text" in found["after"]
    assert found["before"] and "forge-assistant-actions" in found["before"]
    # A reply's lone picture is asked for once, in full screen's lighter copy (docs/28
    # §127) -- the card's own hidden place for it asks for nothing.
    assert found["asked"] == [OUTPUT + "?view=1"]
    asked = len(found["asked"])
    # What the macro is comes with the macros' list, after the card: written in
    # place, the picture not made again.
    panel.wait_for_function("(cardsOf(reply())[0].querySelector('.job-what') || {}).textContent"
                            " === 'MOSS-Image \u00b7 New picture'")
    assert panel.evaluate("calls.filter((c) => c[0] === 'picture').length") == asked


def test_the_page_and_the_panel_rules_reach_no_card(panel):
    """The cards are in a shadow root of each bubble's own: a theme's rule about
    every button and image on the page takes nothing from them."""
    panel.add_style_tag(content="button { background: rgb(255, 0, 0) !important; display: none; } "
                                "img { display: none; }")
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1")
    settle(panel)
    found = panel.evaluate("""(tile) => { const card = cardsOf(reply())[0];
        const again = card.querySelector('.job-act'); const picture = card.querySelector(tile + ' img');
        return {display: getComputedStyle(again).display, background: getComputedStyle(again).backgroundColor,
                shown: picture.getBoundingClientRect().height > 0}; }""", TILE)

    assert found["display"] != "none"
    assert found["background"] != "rgb(255, 0, 0)"
    assert found["shown"]


def test_a_reply_in_a_plain_thread_is_shown_as_written(panel):
    """A call in a thread Conversation+ is off for is only words the model wrote:
    shown as written, no card, nothing asked."""
    panel.evaluate("(v) => draw(v)", view({"on": False, "kept_off": False}, ids=()))
    settle(panel)
    found = panel.evaluate("""() => ({words: reply().querySelector('.forge-assistant-text').textContent,
        cards: cardsOf(reply()).length, host: !!reply().querySelector('.forge-assistant-plus'),
        asked: requests('GET', '/plus/jobs?').length})""")

    assert '<macro name="moss.image">' in found["words"]
    assert found["cards"] == 0 and not found["host"]
    assert found["asked"] == 0


# The reply's actions shown, and its card's details (docs/28 §98.1).
OPENED = """() => ({open: reply().classList.contains('forge-assistant-revealed'),
                   bar: !reply().querySelector('.forge-assistant-actions').hidden,
                   details: cardsOf(reply())[0].hasAttribute('data-details')})"""


def test_a_tap_on_a_card_is_a_tap_on_its_message_and_its_buttons_act(panel):
    """2026-12-21: "tapping anybody of the message causes the options to appear ... The reply
    and the message media gallery options should show / hide at the same time"."""
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1")
    assert panel.evaluate(OPENED) == {"open": False, "bar": False, "details": False}
    # A tap on the card's words opens the reply's actions, and the card's details with them.
    panel.evaluate("cardsOf(reply())[0].querySelector('.job-name').click()")
    settle(panel)
    assert panel.evaluate(OPENED) == {"open": True, "bar": True, "details": True}
    # A button on it is its own: it acts, and nothing opens or closes.
    panel.evaluate("cardsOf(reply())[0].querySelector('[data-job-act=again]').click()")
    panel.wait_for_function("requests('POST', '/plus/jobs/j1/again').length === 1")
    settle(panel)
    assert panel.evaluate(OPENED) == {"open": True, "bar": True, "details": True}
    # The reply's own words put both away, and show both again.
    panel.evaluate("reply().querySelector('.forge-assistant-text').click()")
    settle(panel)
    assert panel.evaluate(OPENED) == {"open": False, "bar": False, "details": False}
    panel.evaluate("reply().querySelector('.forge-assistant-text').click()")
    settle(panel)
    assert panel.evaluate(OPENED) == {"open": True, "bar": True, "details": True}


def test_a_press_elsewhere_in_the_panel_puts_the_actions_and_the_details_away(panel):
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1")
    panel.evaluate("reply().querySelector('.forge-assistant-text').click()")
    settle(panel)
    assert panel.evaluate(OPENED)["details"] is True
    spot = panel.evaluate("""() => { const mine = document.querySelector(
            '#forge-assistant-root .forge-assistant-mine .forge-assistant-text');
        const r = mine.getBoundingClientRect();
        return {x: r.left + 4, y: r.top + r.height / 2}; }""")
    panel.mouse.click(spot["x"], spot["y"])
    settle(panel)
    found = panel.evaluate(OPENED)
    assert found["open"] is False and found["details"] is False


def test_a_running_job_is_asked_after_only_while_the_panel_is_open(panel):
    panel.evaluate("""(v) => { answers.jobs = {ok: true, busy: true, jobs: [Object.assign({},
        v.conversation.plus.jobs.j1)]}; draw(v); }""",
                   view({"on": True, "jobs": {"j1": job(state="running", state_text="Running…",
                                                        over=False, outputs=[])}, "busy": True}))
    panel.wait_for_function("requests('GET', '/plus/jobs?').length >= 1", timeout=4000)
    assert panel.evaluate("requests('GET', '/plus/jobs?')[0][2]") == "/plus/jobs?character=Ada&thread=t1"
    panel.evaluate("""() => { answers.jobs = {ok: true, busy: false, jobs: [{id: "j1", macro: "moss.image",
        family: "moss", kind: "image", state: "done", state_text: "Done", seq: 9, over: true,
        outputs: [{kind: "image", number: 1, url: "__OUTPUT__"}]}]}; }""".replace("__OUTPUT__", OUTPUT))
    panel.wait_for_function("cardsOf(reply())[0].dataset.state === 'done'", timeout=4000)
    # Ended while watched: the reply its result line went into is read again.
    panel.wait_for_function("calls.filter((c) => c[0] === 'refresh').length >= 1", timeout=3000)
    # Running again, and the panel put away: nothing more is asked.
    panel.evaluate("""() => { answers.jobs = {ok: true, busy: true, jobs: []};
        const v = JSON.parse(JSON.stringify(forgeAssistant.shell.transcriptView));
        v.conversation.plus.busy = true; draw(v); }""")
    panel.evaluate("forgeAssistant.shell.showOpen(false)")
    asked = panel.evaluate("requests('GET', '/plus/jobs?').length")
    panel.wait_for_timeout(2600)
    assert panel.evaluate("requests('GET', '/plus/jobs?').length") == asked


# Two ways the cards leave the screen: the panel put away (it is then `hidden`, so
# its transcript is laid out nowhere), and the page hidden with the panel open (the
# transcript still laid out, so only the page's own word says it is not seen).
AWAY = {
    "panel": "forgeAssistant.shell.showOpen(false)",
    "page": """() => {
        Object.defineProperty(document, "visibilityState", {configurable: true, get: () => "hidden"});
        Object.defineProperty(document, "hidden", {configurable: true, get: () => true});
        document.dispatchEvent(new Event("visibilitychange")); }""",
}


@pytest.mark.parametrize("away", sorted(AWAY))
def test_an_answer_on_its_way_when_the_cards_leave_the_screen_is_the_last_asked(panel, away):
    # The server is still answering when the cards go: its answer is taken in, and
    # nothing more is asked while they are away.
    panel.evaluate("""(v) => { answers.jobs = new Promise((resolve) => { window.release = resolve; });
        draw(v); }""",
                   view({"on": True, "jobs": {"j1": job(state="running", state_text="Running…",
                                                        over=False, outputs=[])}, "busy": True}))
    panel.wait_for_function("requests('GET', '/plus/jobs?').length >= 1", timeout=4000)
    panel.evaluate(AWAY[away])
    asked = panel.evaluate("requests('GET', '/plus/jobs?').length")
    panel.evaluate("""() => release({ok: true, busy: true, jobs: [{id: "j1", macro: "moss.image",
        family: "moss", kind: "image", state: "running", state_text: "Running…", seq: 5,
        over: false, outputs: []}]})""")
    panel.wait_for_function("cardsOf(reply())[0].dataset.state === 'running'", timeout=3000)
    panel.wait_for_timeout(2600)
    assert panel.evaluate("requests('GET', '/plus/jobs?').length") == asked


def test_ask_first_runs_with_what_was_typed_and_ctrl_enter_never_reaches_forge(panel):
    panel.evaluate("""() => { window.forgePressed = 0;
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) window.forgePressed += 1; }); }""")
    panel.evaluate("(v) => draw(v)", view({"on": True, "ask_first": True,
                                           "jobs": {"j1": job(state="proposed", state_text="Waiting for Run",
                                                              prompt="", over=False, outputs=[])},
                                           "busy": False},
                                          text='<macro name="moss.image">a fox</macro>'))
    panel.wait_for_function("!!(cardsOf(reply())[0] && cardsOf(reply())[0].querySelector('.job-prompt'))")
    box = panel.locator("#forge-assistant-root .forge-assistant-plus .job-prompt")
    assert box.input_value() == "a fox"
    box.fill("a red fox asleep in fresh snow")
    # Drawn again -- the thread moved and the job's card was made again -- what
    # was typed is still there.
    panel.evaluate("""() => { const v = JSON.parse(JSON.stringify(forgeAssistant.shell.transcriptView));
        v.conversation.conversation.revision = 5;
        v.conversation.plus.jobs.j1.seq = 7; v.conversation.plus.jobs.j1.state_text = "Waiting for you";
        draw(v); }""")
    assert panel.evaluate("cardsOf(reply())[0].querySelector('.job-state').textContent") == "Waiting for you"
    assert box.input_value() == "a red fox asleep in fresh snow"
    box.press("Control+Enter")
    panel.wait_for_function("requests('POST', '/plus/jobs/j1/run').length === 1")
    assert panel.evaluate("requests('POST', '/plus/jobs/j1/run')[0][3]") == {
        "prompt": "a red fox asleep in fresh snow"}
    assert panel.evaluate("window.forgePressed") == 0


def test_send_to_prompt_hands_over_the_reply_without_its_calls(panel):
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1")
    panel.evaluate("""() => { const shell = forgeAssistant.shell; const node = reply();
        shell.reveal(node.dataset.key);
        node.querySelector('[data-action=send_prompt]').click(); }""")
    settle(panel)
    written = panel.evaluate("document.querySelector('#txt2img_prompt textarea').value")

    assert "Here is your fox." in written
    assert "<macro" not in written and "[@image" not in written


def test_the_menu_turns_conversation_plus_on_for_the_thread(panel):
    panel.evaluate("""() => { const store = forgeAssistant.shell.store; const real = store.snapshot.bind(store);
        store.snapshot = () => Object.assign(real(), {
            selection: {character: "Ada", thread: "t1", epoch: "e1"},
            conversation: {conversation: {character: "Ada", thread_id: "t1"}, messages: [],
                           plus: {on: false, kept_off: true}}}); }""")
    panel.evaluate("forgeAssistant.shell.showMenu('utilities')")
    item = panel.evaluate("""() => { const item = forgeAssistant.shell.nodes.menu.querySelector('.forge-assistant-plus-switch');
        const chat = [...forgeAssistant.shell.nodes.menu.children].map((n) => n.textContent);
        return item && {text: item.textContent, role: item.getAttribute('role'),
                        checked: item.getAttribute('aria-checked'), at: chat.indexOf(item.textContent),
                        more: chat.findIndex((t) => t.indexOf('More') === 0)}; }""")

    assert item and item["text"] == "Conversation+" and item["role"] == "menuitemcheckbox"
    assert item["checked"] == "false"
    # In the Chat group, before More.
    assert 0 < item["at"] < item["more"]
    panel.evaluate("forgeAssistant.shell.nodes.menu.querySelector('.forge-assistant-plus-switch').click()")
    panel.wait_for_function("requests('POST', '/plus/thread').length === 1")
    assert panel.evaluate("requests('POST', '/plus/thread')[0][3]") == {
        "character": "Ada", "thread": "t1", "on": True}
    panel.wait_for_function("calls.some((c) => c[0] === 'refresh')")


def test_a_picture_of_yours_carries_its_number_in_the_panel(panel):
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {}, "busy": False}, ids=(),
                                          extra=[{"index": 2, "role": "user", "active": 0, "versions": ["e"],
                                                  "text": "Edit this", "plus_picture": 2}]))
    settle(panel)
    found = panel.evaluate("""() => { const mine = [...document.querySelectorAll('#forge-assistant-root .forge-assistant-mine')].pop();
        const host = mine.querySelector(':scope > .forge-assistant-plus');
        return host && host.shadowRoot.querySelector('.badge').textContent; }""")
    assert found == "@image.2"


# -- the WanGP studio ------------------------------------------------------------- #

STUDIO_SCRIPTS = [studio_page.ROOT / "javascript" / name for name in
                  ("forge_assistant_markdown.js", "forge_assistant.js", "forge_assistant_plus.js",
                   "forge_assistant_studio.js")]

# The studio's stand-in store, with what Conversation+ asks of it.
STUDIO_FAKES = r"""
window.answers = {};
fake.request = (path, options) => {
    const settings = options || {};
    const method = settings.method || "GET";
    const body = settings.body ? JSON.parse(settings.body) : null;
    calls.push(["request", method, path, body]);
    if (path.indexOf("/plus/jobs?") === 0) return Promise.resolve(answers.jobs || {ok: true, jobs: [], busy: false});
    const acted = /^\/plus\/jobs\/([^/]+)\/([a-z]+)$/.exec(path);
    if (acted) return Promise.resolve({ok: true, job: {id: acted[1], state: "queued", seq: 99, outputs: []}});
    if (path === "/plus/macros") return Promise.resolve({ok: true, macros: [], kinds: {image: "New picture"},
                                                         families: {moss: "MOSS-Image"}, targets: {}, can: {}});
    return Promise.reject(new Error("no such route: " + path));
};
fake.refresh = () => { calls.push(["refresh"]); fake.announce(); return Promise.resolve(null); };
const submitted = fake.submit.bind(fake);
fake.submit = (extra) => { calls.push(["extra", extra === undefined ? null : extra]); return submitted(); };
window.requests = (method, prefix) => calls.filter((c) => c[0] === "request" && c[1] === method
                                                      && c[2].indexOf(prefix) === 0);
window.setPlus = (plus, messages) => {
    fake.view.conversation.plus = plus;
    if (messages) fake.view.conversation.messages = messages;
    fake.view.conversation.conversation.revision = "r" + Math.random();
    fake.announce();
};
"""


@pytest.fixture()
def studio(browser):
    page = browser.new_page(viewport={"width": 1000, "height": 760})
    page.route("http://studio.test/**",
               lambda route: route.fulfill(body=studio_page.PAGE, content_type="text/html"))
    page.goto("http://studio.test/")
    page.evaluate("""(frame) => new Promise((resolve) => {
        const iframe = document.getElementById("wangp");
        iframe.addEventListener("load", () => resolve(true), {once: true});
        iframe.srcdoc = frame;
    })""", studio_page.FRAME)
    for script in STUDIO_SCRIPTS:
        page.add_script_tag(content=script.read_text(encoding="utf-8"))
    page.add_script_tag(content=studio_page.FAKES)
    page.add_script_tag(content=STUDIO_FAKES)
    yield page
    page.close()


def studio_rows(text=REPLY, ids=("j1",)):
    return [{"index": 0, "role": "user", "text": "@moss.image a fox asleep in snow"},
            {"index": 1, "role": "assistant", "text": text, "plus_jobs": list(ids)}]


def test_the_studio_shows_a_replys_card_with_what_it_made_and_its_call_by_name_on_it(studio):
    studio.evaluate("openStudio()")
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": job()}, "busy": False}, studio_rows()])
    studio.wait_for_function("!!root().querySelector('.bubble.reply .job %s img[src]')" % TILE)
    found = studio.evaluate("""(tile) => { const reply = root().querySelector('.bubble.reply');
        const card = reply.querySelector('.job'); const w = room().ownerDocument.defaultView;
        return {html: reply.querySelector('.text').innerHTML, words: reply.querySelector('.text').textContent,
                name: card.querySelector('.job-name').textContent,
                src: card.querySelector(tile + ' img').getAttribute('src'),
                own: card.querySelector('.job-media').hidden,
                // WanGP's page paints every button red; the card's is its own.
                background: w.getComputedStyle(card.querySelector('.job-act')).backgroundColor,
                order: [...reply.children].map((n) => n.className.split(' ')[0])}; }""", TILE)

    assert "<macro" not in found["html"] and "&lt;macro" not in found["html"]
    # The words are the reply's alone; the card names the call.
    assert "Here is your fox." in found["words"]
    assert "@moss.image" not in found["words"] and "[@image.1" not in found["words"]
    assert found["name"] == "@moss.image"
    assert found["src"] == GIF and found["own"] is True
    assert found["background"] != "rgb(255, 0, 0)"
    assert found["order"].index("jobs") < found["order"].index("actions")


def test_in_the_studio_a_replys_card_shows_its_details_while_its_actions_show(studio):
    """The studio's newest reply shows its actions always, and so its card its details; an
    older reply's card shows them once a tap opens it (docs/28 §98.1)."""
    studio.evaluate("openStudio()")
    rows = studio_rows() + [{"index": 2, "role": "user", "text": "And a hare"},
                            {"index": 3, "role": "assistant", "text": "Just words."}]
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": job()}, "busy": False}, rows])
    studio.wait_for_function("!!root().querySelector('.bubble.reply .job')")
    shown = """() => { const reply = root().querySelector('.bubble.reply[data-index="1"]');
        return {acts: !!reply.querySelector(':scope > .actions'),
                details: reply.querySelector('.job').hasAttribute('data-details')}; }"""
    assert studio.evaluate(shown) == {"acts": False, "details": False}
    studio.evaluate("""() => { const card = root().querySelector('.bubble.reply[data-index="1"] .job');
        card.querySelector('.job-name').click(); }""")
    studio.wait_for_function("root().querySelector('.bubble.reply[data-index=\"1\"] .job')"
                             ".hasAttribute('data-details')")
    assert studio.evaluate(shown) == {"acts": True, "details": True}
    # The newest reply: its actions, and the card's details, always.
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": job()}, "busy": False}, studio_rows()])
    studio.wait_for_function("!root().querySelector('.bubble.reply[data-index=\"3\"]')")
    settle(studio)
    assert studio.evaluate(shown) == {"acts": True, "details": True}


def test_use_in_the_studio_leaves_the_calls_out_of_wangps_prompt(studio):
    studio.evaluate("openStudio()")
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": job()}, "busy": False}, studio_rows()])
    studio.wait_for_function("!!root().querySelector('.bubble.reply .act.use')")
    studio.evaluate("root().querySelector('.bubble.reply .act.use').click()")
    studio.wait_for_function("calls.some((c) => c[0] === 'setPrompt')")
    written = studio.evaluate("calls.filter((c) => c[0] === 'setPrompt').pop()[1]")

    assert "Here is your fox." in written
    assert "<macro" not in written and "[@image" not in written


def test_a_message_sent_from_the_studio_does_not_say_it_came_from_conversation_plus(studio):
    studio.evaluate("openStudio()")
    studio.evaluate("""() => { const input = root().querySelector('.input'); input.value = 'hello';
        input.dispatchEvent(new Event('input', {bubbles: true})); root().querySelector('.send').click(); }""")
    studio.wait_for_function("calls.some((c) => c[0] === 'extra')")
    assert studio.evaluate("calls.filter((c) => c[0] === 'extra')") == [["extra", None]]


def test_the_studio_asks_after_a_running_job_and_stops_when_it_ends(studio):
    studio.evaluate("openStudio()")
    studio.evaluate("""() => { answers.jobs = {ok: true, busy: false, jobs: [{id: "j1", macro: "moss.image",
        family: "moss", kind: "image", state: "done", state_text: "Done", seq: 9, over: true,
        outputs: [{kind: "image", number: 1, url: "__OUTPUT__"}]}]}; }""".replace("__OUTPUT__", OUTPUT))
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": job(state="running", state_text="Running…", over=False,
                                                     outputs=[])}, "busy": True}, studio_rows()])
    studio.wait_for_function("root().querySelector('.bubble.reply .job').dataset.state === 'done'",
                             timeout=4000)
    asked = studio.evaluate("requests('GET', '/plus/jobs?').length")
    studio.wait_for_timeout(2600)
    assert asked >= 1
    assert studio.evaluate("requests('GET', '/plus/jobs?').length") == asked


def test_the_studio_takes_its_cards_with_it_when_it_ends(studio):
    studio.evaluate("openStudio()")
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {"j1": job(state="running", state_text="Running…", over=False,
                                                     outputs=[])}, "busy": True}, studio_rows()])
    studio.wait_for_function("!!root().querySelector('.bubble.reply .job')")
    studio.evaluate("""() => document.dispatchEvent(new CustomEvent("minipaint:wangp-studio",
                                                                    {detail: {open: false}}))""")
    asked = studio.evaluate("requests('GET', '/plus/jobs?').length")
    studio.wait_for_timeout(2600)
    assert studio.evaluate("requests('GET', '/plus/jobs?').length") == asked
    assert studio.evaluate("root().children.length") == 0



def test_a_jobs_new_state_in_the_snapshot_reaches_its_card_with_the_words_unchanged(panel):
    """A snapshot whose messages did not change draws no bubble again; what it
    says of a job still reaches the job's card."""
    running = view({"on": True, "jobs": {"j1": job(state="running", state_text="Running…", over=False,
                                                   outputs=[])}, "busy": True})
    panel.evaluate("(v) => draw(v)", running)
    panel.wait_for_function("cardsOf(reply())[0].dataset.state === 'running'")
    done = view({"on": True, "jobs": {"j1": job(seq=9)}, "busy": False})
    panel.evaluate("(v) => draw(v)", done)
    assert panel.evaluate("cardsOf(reply())[0].dataset.state") == "done"


def test_turning_conversation_plus_on_takes_the_calls_out_of_the_words_at_once(panel):
    """Turning it on moves no revision of the thread: the panel draws the words
    again all the same, the calls out of them (their cards name them)."""
    panel.evaluate("(v) => draw(v)", view({"on": False, "kept_off": False}, ids=()))
    settle(panel)
    assert '<macro name="moss.image">' in panel.evaluate("reply().querySelector('.forge-assistant-text').textContent")
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {}, "busy": False}, ids=()))
    words = panel.evaluate("reply().querySelector('.forge-assistant-text').textContent")
    assert "<macro" not in words and "@moss.image" not in words
    assert "Here is your fox." in words


def test_the_cards_are_drawn_in_their_own_style(panel):
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1")
    found = panel.evaluate("""() => { const card = cardsOf(reply())[0];
        return {radius: getComputedStyle(card).borderTopLeftRadius, display: getComputedStyle(card).display,
                act: getComputedStyle(card.querySelector('.job-act')).borderTopLeftRadius}; }""")
    assert found == {"radius": "12px", "display": "flex", "act": "999px"}


def test_send_to_generate_hands_over_the_reply_without_its_calls(panel):
    panel.evaluate("""() => { window.pressed = 0;
        document.getElementById('txt2img_generate').addEventListener('click', () => { window.pressed += 1; }); }""")
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1")
    panel.evaluate("""() => { const shell = forgeAssistant.shell; shell.state.sendToGenerate = true;
        const node = reply(); shell.reveal(node.dataset.key);
        node.querySelector('[data-action=send_prompt]').click(); }""")
    panel.wait_for_function("window.pressed === 1", timeout=3000)
    written = panel.evaluate("document.querySelector('#txt2img_prompt textarea').value")
    assert "Here is your fox." in written
    assert "<macro" not in written and "[@image" not in written


def test_the_cards_ask_again_as_soon_as_the_panel_is_back(panel):
    panel.evaluate("(v) => draw(v)", view({"on": True, "jobs": {"j1": job()}, "busy": False}))
    panel.wait_for_function("cardsOf(reply()).length === 1")
    panel.evaluate("forgeAssistant.shell.showOpen(false)")
    asked = panel.evaluate("requests('GET', '/plus/jobs?').length")
    panel.evaluate("forgeAssistant.shell.showOpen(true)")
    panel.wait_for_function("requests('GET', '/plus/jobs?').length === %d" % (asked + 1), timeout=1500)


def test_the_studio_draws_the_words_again_when_conversation_plus_turns_on(studio):
    studio.evaluate("openStudio()")
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": False, "kept_off": False}, studio_rows(ids=())])
    settle_ms = 80
    studio.wait_for_timeout(settle_ms)
    assert '<macro name="moss.image">' in studio.evaluate("root().querySelector('.bubble.reply .text').textContent")
    # The same revision: turning it on is the thread's setting, not its file.
    studio.evaluate("() => { fake.view.conversation.plus = {on: true, jobs: {}, busy: false}; fake.announce(); }")
    words = studio.evaluate("root().querySelector('.bubble.reply .text').textContent")
    # The calls out of the words, not named in them either: their cards name them.
    assert "<macro" not in words and "@moss.image" not in words
    assert "Here is your fox." in words


MADE_NOTHING = "Nothing was made: none of your macros makes what was asked."


def test_a_reply_that_made_nothing_says_why_where_its_cards_would_be(panel):
    # 2026-12-09: "no image appeared ... i see no image in line, no failures".
    shown = view({"on": True, "jobs": {}, "busy": False}, text="Here is your video!", ids=())
    shown["conversation"]["messages"][1]["plus_note"] = MADE_NOTHING
    panel.evaluate("(v) => draw(v)", shown)
    panel.wait_for_function("!!reply().querySelector(':scope > .forge-assistant-plus')")
    found = panel.evaluate("""() => { const host = reply().querySelector(':scope > .forge-assistant-plus');
        const note = host.shadowRoot.querySelector('.made-nothing');
        const style = note && getComputedStyle(note);
        return {text: note && note.textContent, cards: cardsOf(reply()).length,
                shown: !!note && note.getClientRects().length > 0,
                rule: style && style.borderLeftStyle,
                after: host.previousElementSibling.className}; }""")
    assert found["text"] == MADE_NOTHING and found["cards"] == 0
    assert found["shown"] is True and found["rule"] == "solid"
    assert "forge-assistant-text" in found["after"]
    # Drawn again saying the same, it is the same line: nothing drawn twice.
    panel.evaluate("""() => { reply().querySelector(':scope > .forge-assistant-plus')
        .shadowRoot.querySelector('.made-nothing').kept = true; }""")
    shown["conversation"]["messages"][1]["text"] = "Here is your video!"
    panel.evaluate("(v) => draw(v)", shown)
    assert panel.evaluate("""() => reply().querySelector(':scope > .forge-assistant-plus')
        .shadowRoot.querySelector('.made-nothing').kept === true""")

    # Beside a card, after it; and gone with the reply it was about.
    both = view({"on": True, "jobs": {"j1": job()}, "busy": False})
    both["conversation"]["messages"][1]["plus_note"] = MADE_NOTHING
    both["conversation"]["conversation"]["revision"] = 5
    panel.evaluate("(v) => draw(v)", both)
    panel.wait_for_function("cardsOf(reply()).length === 1")
    # Each by its own class: a card says more of itself in others (`compact-media`).
    order = panel.evaluate("""() => [...reply().querySelector(':scope > .forge-assistant-plus')
        .shadowRoot.querySelector('.jobs').children].map((node) => node.classList[0])""")
    assert order == ["job", "made-nothing"]
    again = view({"on": True, "jobs": {}, "busy": False}, text="Written again.", ids=())
    again["conversation"]["conversation"]["revision"] = 6
    panel.evaluate("(v) => draw(v)", again)
    panel.wait_for_function("!reply().querySelector(':scope > .forge-assistant-plus')")


def test_the_studio_says_why_a_reply_made_nothing(studio):
    studio.evaluate("openStudio()")
    rows = studio_rows(text="Here is your video!", ids=())
    rows[1]["plus_note"] = MADE_NOTHING
    studio.evaluate("([plus, rows]) => setPlus(plus, rows)",
                    [{"on": True, "jobs": {}, "busy": False}, rows])
    studio.wait_for_function("!!root().querySelector('.bubble.reply .made-nothing')")
    found = studio.evaluate("""() => { const reply = root().querySelector('.bubble.reply');
        return {text: reply.querySelector('.made-nothing').textContent,
                cards: reply.querySelectorAll('.job').length}; }""")
    assert found == {"text": MADE_NOTHING, "cards": 0}


def studio_threads(studio):
    return studio.evaluate("[...root().querySelectorAll('.threads option')].map((o) => o.textContent)")


def test_the_studios_thread_list_leaves_conversation_pluss_threads_to_its_room(studio):
    """2026-12-10: "The Conversation+ threads should be a separate bank": listed in
    Conversation+'s room, and here only while the studio is on one."""
    studio.evaluate("""() => { fake.view.conversation.threads = [{thread_id: "t1", title: "Foxes"},
        {thread_id: "t2", title: "Hares", plus: true}, {thread_id: "t3", title: "Owls"}]; }""")
    studio.evaluate("openStudio()")
    settle(studio)
    assert studio_threads(studio) == ["Foxes", "Owls"]
    studio.evaluate("""() => { fake.view.selection = {character: "Ada", thread: "t2", epoch: "e2"};
        fake.view.conversation.conversation = {character: "Ada", thread_id: "t2", title: "Hares",
                                               revision: "r2"};
        fake.announce(); }""")
    settle(studio)
    assert studio_threads(studio) == ["Foxes", "Hares", "Owls"]


PICTURE = ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='120' height='90'>"
           "<rect width='120' height='90' fill='teal'/></svg>")


def test_a_double_tap_on_a_messages_picture_in_the_studio_shows_it_whole(studio):
    studio.evaluate("(picture) => { fake.picture = () => Promise.resolve(picture); }", PICTURE)
    studio.evaluate("openStudio()")
    studio.evaluate("""() => { fake.view.conversation.messages = [
        {index: 0, role: 'user', text: 'Look at this', attachment: {url: '/p/1', available: true}},
        {index: 1, role: 'assistant', text: 'A teal square.'}];
        fake.view.conversation.conversation.revision = 'r9'; fake.announce(); }""")
    studio.wait_for_function("!!root().querySelector('.picture img[src]')")
    spot = studio.evaluate("""() => { const r = root().querySelector('.picture img').getBoundingClientRect();
        const f = document.getElementById('wangp').getBoundingClientRect();
        return {x: f.left + r.left + r.width / 2, y: f.top + r.top + r.height / 2}; }""")
    shown = "room().ownerDocument.querySelector('.mc-plus-viewer')"
    studio.mouse.click(spot["x"], spot["y"])
    studio.wait_for_timeout(400)
    assert studio.evaluate(f"!!{shown}") is False
    studio.mouse.click(spot["x"], spot["y"])
    studio.mouse.click(spot["x"], spot["y"])
    # In WanGP's own document, over the whole of it: a frame of Mini Paint's allows
    # full screen (`allow="fullscreen"`), this one does not, and the view stands in.
    studio.wait_for_function(f"!!{shown}")
    found = studio.evaluate(f"""() => {{ const host = {shown}; const box = host.getBoundingClientRect();
        const win = host.ownerDocument.defaultView;
        return {{src: host.shadowRoot.querySelector('.media').getAttribute('src'),
                whole: box.width === win.innerWidth && box.height === win.innerHeight}}; }}""")
    assert found["src"] == PICTURE
    assert found["whole"] is True
    studio.mouse.click(400, 300)
    studio.mouse.click(400, 300)
    studio.wait_for_function(f"!{shown}")


# -- a reply being written ---------------------------------------------------------- #
#
# 2026-12-21: "as soon as the structure of the reply is known, the UI should be painted
# on display and filled with waiting state for missing content". The panel and the
# studio draw the reply being written as its row (`drawnRows`), so its gallery has a
# frame for each call it has opened at once, and the saved reply's card takes those
# same frames over (docs/28 §91.4, Cards' `provisional` and `takeOver`).

BEING_WRITTEN = 'Two. <macro name="moss.image">A fox</macro><macro name="moss.image">A grey fo'
WRITTEN = 'Two. <macro name="moss.image">A fox</macro><macro name="moss.image">A grey fox</macro>'
WAITING = job(id="j2", state="queued", state_text="Waiting", over=False, outputs=[], seq=4)


def frames_of(page, tiles):
    return page.evaluate(f"""() => [...{tiles}].map((tile) => ({{key: tile.dataset.key,
        waiting: tile.classList.contains('waiting'), filled: !!tile.querySelector('img')}}))""")


def test_a_reply_being_written_has_its_frames_in_the_panel_and_its_card_keeps_them(panel):
    tiles = "cardsOf(reply()).flatMap((card) => [...card.querySelectorAll('.strip-item')])"
    writing = view({"on": True, "jobs": {}, "busy": True}, ids=())
    writing["conversation"]["messages"] = writing["conversation"]["messages"][:1]
    writing["operation"] = {"id": "op", "terminal": False, "targetIndex": 1, "text": BEING_WRITTEN,
                            "thinking": ""}
    panel.evaluate("(v) => draw(v)", writing)
    panel.wait_for_function(f"{tiles}.length === 2")
    # A frame for each call named, waiting, before any job exists.
    assert frames_of(panel, tiles) == [{"key": "c0:1", "waiting": True, "filled": False},
                                       {"key": "c1:1", "waiting": True, "filled": False}]
    panel.evaluate(f"window.kept = {tiles}")
    saved = view({"on": True, "jobs": {"j1": job(), "j2": WAITING}, "busy": True}, text=WRITTEN,
                 ids=("j1", "j2"))
    saved["conversation"]["conversation"]["revision"] = 5
    panel.evaluate("(v) => draw(v)", saved)
    # In view once it has loaded: its frame until then (`fillTile`).
    panel.wait_for_function(f"{tiles}.length === 2 && !!{tiles}[0].querySelector('img')"
                            f" && !{tiles}[0].classList.contains('arriving')")
    # One card, the same two tiles: the first filled with its picture, the second waiting.
    assert panel.evaluate("cardsOf(reply()).length") == 1
    assert panel.evaluate(f"{tiles}.every((tile, at) => tile === kept[at])") is True
    assert frames_of(panel, tiles) == [{"key": "c0:1", "waiting": False, "filled": True},
                                       {"key": "c1:1", "waiting": True, "filled": False}]


def test_a_reply_being_written_has_its_frames_in_the_studio_and_its_card_keeps_them(studio):
    tiles = "root().querySelectorAll('.bubble.reply .strip-item')"
    studio.evaluate("openStudio()")
    studio.evaluate("""(text) => { fake.view.conversation.plus = {on: true, jobs: {}, busy: true};
        fake.view.conversation.messages = [{index: 0, role: 'user', text: '@moss.image two foxes'}];
        fake.view.operation = {id: 'op', terminal: false, status: 'Writing…', text: text, thinking: '',
                               targetIndex: 1, since: Date.now()};
        fake.view.conversation.conversation.revision = 'r2'; fake.announce(); }""", BEING_WRITTEN)
    studio.wait_for_function(f"{tiles}.length === 2")
    assert frames_of(studio, tiles) == [{"key": "c0:1", "waiting": True, "filled": False},
                                        {"key": "c1:1", "waiting": True, "filled": False}]
    studio.evaluate(f"window.kept = [...{tiles}]")
    # Another reply's early picture at the same place among the calls -- an earlier
    # version's -- is none of this one's (2026-12-21: "only the images that I want to be
    # created get put into the placeholder card").
    studio.evaluate("""(old) => { fake.view.conversation.plus = Object.assign({}, fake.view.conversation.plus,
        {jobs: {jOld: old}}); fake.announce(); }""",
                    job(id="jOld", call="jOld", early=True, step=1, for_reply="op-before"))
    settle(studio, 20)
    assert frames_of(studio, tiles) == [{"key": "c0:1", "waiting": True, "filled": False},
                                        {"key": "c1:1", "waiting": True, "filled": False}]
    studio.evaluate("""([plus, rows]) => { fake.view.operation = null; setPlus(plus, rows); }""",
                    [{"on": True, "jobs": {"j1": job(), "j2": WAITING}, "busy": True},
                     studio_rows(text=WRITTEN, ids=("j1", "j2"))])
    studio.wait_for_function(f"{tiles}.length === 2 && !!{tiles}[0].querySelector('img')"
                             f" && !{tiles}[0].classList.contains('arriving')")
    assert studio.evaluate("root().querySelectorAll('.bubble.reply .job').length") == 1
    assert studio.evaluate(f"[...{tiles}].every((tile, at) => tile === kept[at])") is True
    assert frames_of(studio, tiles) == [{"key": "c0:1", "waiting": False, "filled": True},
                                        {"key": "c1:1", "waiting": True, "filled": False}]
