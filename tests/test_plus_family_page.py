"""Conversation+'s family of threads in one room, and the strip over its composer, in Chromium
(docs/28 §74 and §75, round 137).

The user, 2026-12-17: "a swipe gesture, that swipes the message and all message after it in
the same branch ... set it to 3, and i get back the three replies, and i respond to two of
them ... i am navigating them in one page"; and the strip, "above the composer below the
'jump to latest' ... Near my thumb, so i can flick scroll ... make it compact, make it
hidden when not needed, and make it able to show media in full screen like the current
gallery, and make it possible to go straight from gallery to the message it appeared in".

The room is drawn by its real scripts against the stand-in store of ``test_plus_page.py``.
"""

from __future__ import annotations

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from test_llm_studio_sheet_taps_js import _launch  # noqa: E402
from test_plus_edit_retry_page import versions  # noqa: E402
from test_plus_page import FAKES, PAGE, SCRIPTS, settle  # noqa: E402
from test_plus_versions_page import VIEWER  # noqa: E402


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
    made = browser.new_page(viewport={"width": 1000, "height": 760}, has_touch=True)
    made.route("http://plus.test/**", lambda route: route.fulfill(body=PAGE, content_type="text/html"))
    made.goto("http://plus.test/")
    for script in SCRIPTS:
        made.add_script_tag(content=script.read_text(encoding="utf-8"))
    made.add_script_tag(content=FAKES)
    yield made
    made.close()


THREE = """() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant",
    text: "One.", versions: ["One.", "Two.", "Three."], active: 0}; }"""


def sent(page):
    return page.evaluate("calls.filter((c) => c[0] === 'send').map((c) => c.slice(1, 4))")


def selected(page):
    return page.evaluate("calls.filter((c) => c[0] === 'select').map((c) => c.slice(1))")


def swipe(page, dx):
    page.evaluate("""(dx) => {
        const words = $('.bubble.reply .text');
        const box = words.getBoundingClientRect();
        const x = box.left + box.width / 2, y = box.top + box.height / 2;
        const fire = (type, cx) => words.dispatchEvent(new PointerEvent(type, {bubbles: true, cancelable: true,
            pointerId: 7, isPrimary: true, button: 0, clientX: cx, clientY: y, pointerType: "touch"}));
        fire('pointerdown', x);
        for (let step = 1; step <= 6; step += 1) fire('pointermove', x + dx * step / 6);
        fire('pointerup', x + dx);
    }""", dx)


class TestTheFamilyPager:
    def test_a_counts_three_replies_turn_by_a_swipe(self, page):
        page.evaluate(THREE)
        page.evaluate("openPlus()")
        settle(page, 120)
        assert versions(page)[1]["count"] == "1/3"
        swipe(page, -400)
        settle(page, 200)
        assert sent(page) == [["select_version", {"index": 1, "version": 1}, {}]]

    def test_a_short_swipe_comes_back_and_turns_nothing(self, page):
        page.evaluate(THREE)
        page.evaluate("openPlus()")
        settle(page, 120)
        swipe(page, -20)
        settle(page, 200)
        assert sent(page) == []
        assert page.evaluate("$('.bubble.reply .text').style.transform") in ("", "none")

    def test_up_and_down_is_the_pages(self, page):
        page.evaluate(THREE)
        page.evaluate("openPlus()")
        settle(page, 120)
        assert page.evaluate("getComputedStyle($('.bubble.reply .text')).touchAction") == "pan-y"

    def test_a_version_with_a_thread_of_its_own_opens_that_thread(self, page):
        page.evaluate(THREE)
        page.evaluate("""() => { fake.view.conversation.plus.ways = {"1": [{own: 0, here: true},
            {own: 1, thread: "t8"}, {own: 2}, {thread: "t9"}]}; }""")
        page.evaluate("openPlus()")
        settle(page, 120)
        assert versions(page)[1] == {"count": "1/4", "back": False, "next": True, "label": "Way 1 of 4"}
        page.evaluate("$('.bubble.reply .versions .next').click()")
        settle(page, 200)
        assert selected(page)[-1] == ["Ada", "t8"]
        assert sent(page) == []

    def test_a_version_only_another_branch_has_is_turned_to_there(self, page):
        """2026-12-25: every branch lists the same ways, so one can be a version of another
        thread's reply that the thread does not show."""
        page.evaluate("""() => { fake.view.conversation.plus.ways = {"1": [{thread: "t8", version: 0},
            {own: 0, here: true}]};
            window.threads = {t8: {conversation: {character: "Ada", thread_id: "t8", title: "Cats", revision: 3},
                messages: [{index: 0, role: "user", text: "Make a cat."},
                           {index: 1, role: "assistant", text: "Two.", versions: ["One.", "Two."], active: 1}],
                threads: [], plus: {on: true, ways: {"1": [{own: 0}, {own: 1, here: true}]}}}}; }""")
        page.evaluate("openPlus()")
        settle(page, 120)
        page.evaluate("$('.bubble.reply .versions .back').click()")
        settle(page, 350)
        assert selected(page)[-1] == ["Ada", "t8"]
        assert sent(page) == [["select_version", {"index": 1, "version": 0}, {}]]

    def test_your_message_turns_as_a_reply_does_its_ways_beside_it_in_a_row(self, page):
        """2026-12-25: "with the same control to switch between them that the replies have,
        but instead for the message I sent"."""
        page.evaluate("""() => { fake.view.conversation.plus.ways = {"0": [{thread: "t8"}, {own: 0, here: true}]}; }""")
        page.evaluate("openPlus()")
        settle(page, 120)
        assert versions(page)[0] == {"count": "2/2", "back": True, "next": False, "label": "Way 2 of 2"}
        box = page.evaluate("""() => { const node = $('.bubble.mine').getBoundingClientRect();
            const rail = $('.bubble.mine .versions').getBoundingClientRect();
            const t = $('.transcript').getBoundingClientRect();
            return {left: rail.right <= node.left, tall: rail.height <= 34, inside: rail.left >= t.left}; }""")
        assert box == {"left": True, "tall": True, "inside": True}
        page.evaluate("$('.bubble.mine .versions .back').click()")
        settle(page, 200)
        assert selected(page)[-1] == ["Ada", "t8"]

    def test_a_branch_made_elsewhere_shows_with_no_new_revision(self, page):
        page.evaluate("openPlus()")
        settle(page, 120)
        assert versions(page) == [None, None]
        page.evaluate("""() => { fake.view.conversation.plus = {on: true, branches: 2,
            ways: {"0": [{thread: "t8"}, {own: 0, here: true}]}}; fake.announce(); }""")
        settle(page, 80)
        assert versions(page)[0]["count"] == "2/2"
        page.evaluate("() => { fake.view.conversation.plus = {on: true, branches: 1, ways: {}}; fake.announce(); }")
        settle(page, 80)
        assert versions(page) == [None, None]

    def test_a_version_later_messages_do_not_follow_is_made_a_branch(self, page):
        page.evaluate(THREE)
        page.evaluate("""() => { fake.view.conversation.messages.push({index: 2, role: "user",
            text: "And then?", versions: ["And then?"], active: 0}); }""")
        page.evaluate("openPlus()")
        settle(page, 120)
        page.evaluate("$$('.bubble.reply')[0].querySelector('.versions .next').click()")
        settle(page, 200)
        assert sent(page) == [["branch", {"index": 1, "version": 0}, {"version": 1}]]


class TestTheStrip:
    GROUPS = """() => { answers.strip = {ok: true, groups: [
        {index: 0, text: "Make a cat.", thread: "t1", items: [
            {thread: "t1", number: 2, kind: "image", url: "/out/a", tile: "/out/a", playable: false,
             label: "Made by @krea.cat", index: 1, version: 0},
            {thread: "t8", number: 3, kind: "image", url: "/out/b", tile: "/out/b", playable: false,
             label: "Made by @krea.cat", index: 1, version: 1}]}]};
        const serve = window.serve;
        window.serve = (method, path, body) => path.indexOf("/plus/strip") === 0 ? answers.strip
            : serve(method, path, body); }"""

    def test_hidden_until_its_toggle_then_kept_shown(self, page):
        page.evaluate(self.GROUPS)
        page.evaluate("openPlus()")
        settle(page, 120)
        assert page.evaluate("$('.strip').hidden") is True
        page.evaluate("$('.strip-toggle').click()")
        settle(page, 200)
        assert page.evaluate("$('.strip').hidden") is False
        assert page.evaluate("$$('.strip .strip-tile').length") == 2
        assert page.evaluate("$$('.strip .strip-turn').map((m) => m.title)") == ["Make a cat."]
        assert page.evaluate("localStorage.length > 0 && Object.keys(localStorage)"
                             ".some((k) => k.endsWith(':plus-strip') && localStorage[k] === '1')")

    def test_it_sits_over_the_composer_and_under_the_conversation(self, page):
        page.evaluate(self.GROUPS)
        page.evaluate("openPlus()")
        settle(page, 120)
        page.evaluate("$('.strip-toggle').click()")
        settle(page, 200)
        order = page.evaluate("""() => { const shell = $('.strip').parentNode;
            return Array.from(shell.children).map((node) => node.className.split(' ')[0]); }""")
        assert order.index("stage") < order.index("strip") < order.index("composer")

    def test_go_to_message_opens_the_thread_it_appeared_in(self, page):
        page.evaluate(self.GROUPS)
        page.evaluate("openPlus()")
        settle(page, 120)
        page.evaluate("$('.strip-toggle').click()")
        settle(page, 250)
        box = page.evaluate("""() => { const box = $$('.strip .strip-tile')[1].getBoundingClientRect();
            return {x: box.left + box.width / 2, y: box.top + box.height / 2}; }""")
        page.mouse.click(box["x"], box["y"])
        page.wait_for_function(f"!!{VIEWER}")
        settle(page, 450)
        assert page.evaluate(f"!{VIEWER}.shadowRoot.querySelector('.goto').hidden") is True
        assert page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.count').textContent") == "2 of 2"
        page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.goto').click()")
        settle(page, 300)
        assert page.evaluate(VIEWER) is None
        assert selected(page)[-1] == ["Ada", "t8"]

    def test_it_looks_again_while_a_branch_is_making_something_and_stays_where_it_is(self, page):
        page.evaluate(self.GROUPS)
        page.evaluate("answers.strip.pending = 1; openPlus()")
        settle(page, 120)
        page.evaluate("$('.strip-toggle').click()")
        settle(page, 250)
        asked = "calls.filter((c) => String(c[2] || '').indexOf('/plus/strip') === 0).length"
        before = page.evaluate(asked)
        page.evaluate("""() => { const items = answers.strip.groups[0].items;
            window.firstTile = $('.strip .strip-tile');
            answers.strip = {ok: true, pending: 1, groups: [Object.assign({}, answers.strip.groups[0],
                {items: items.concat([Object.assign({}, items[1], {number: 4, url: "/out/c", tile: "/out/c"})])})]}; }""")
        page.wait_for_function("$$('.strip .strip-tile').length === 3", timeout=9000)
        assert page.evaluate(asked) > before
        # Nothing new: not drawn again.
        page.evaluate("window.firstTile = $('.strip .strip-tile'); answers.strip.pending = 0;")
        count = page.evaluate(asked)
        page.wait_for_function(f"{asked} > {count}", timeout=9000)
        settle(page, 100)
        assert page.evaluate("$('.strip .strip-tile') === window.firstTile") is True
        # Nothing is on its way: not asked again.
        count = page.evaluate(asked)
        page.wait_for_timeout(4600)
        assert page.evaluate(asked) == count

    def test_a_strip_scrolled_back_stays_there_and_one_at_its_end_follows(self, page):
        page.evaluate("""() => { const item = (n) => ({thread: "t1", number: n, kind: "image", url: "/out/" + n,
                tile: "/out/" + n, playable: false, label: "", index: 1, version: 0});
            window.many = (n) => [{index: 0, text: "Go", thread: "t1", items: Array.from({length: n}, (_, i) => item(i + 1))}];
            answers.strip = {ok: true, groups: many(60)};
            const serve = window.serve;
            window.serve = (m, path, b) => path.indexOf("/plus/strip") === 0 ? answers.strip : serve(m, path, b); }""")
        page.evaluate("openPlus()")
        settle(page, 120)
        page.evaluate("$('.strip-toggle').click()")
        settle(page, 250)
        gap = "(() => { const s = $('.strip'); return s.scrollWidth - s.clientWidth - s.scrollLeft; })()"
        again = """(n) => { answers.strip = {ok: true, groups: many(n)};
            fake.view.conversation.conversation.revision = "r" + n; fake.announce(); }"""
        assert page.evaluate("$('.strip').scrollWidth > 2 * $('.strip').clientWidth") and page.evaluate(gap) <= 1
        page.evaluate(again, 61)
        page.wait_for_function("$$('.strip .strip-tile').length === 61")
        assert page.evaluate(gap) <= 1
        page.evaluate("$('.strip').scrollLeft = 100")
        page.evaluate(again, 62)
        page.wait_for_function("$$('.strip .strip-tile').length === 62")
        assert page.evaluate("$('.strip').scrollLeft") == 100

    def test_go_to_message_waits_for_a_thread_slow_to_come(self, page):
        page.evaluate(self.GROUPS)
        page.evaluate("openPlus()")
        settle(page, 120)
        page.evaluate("$('.strip-toggle').click()")
        settle(page, 250)
        # The other thread's messages come two seconds after it is chosen.
        page.evaluate("""() => {
            window.shownRows = [];
            const scroll = Element.prototype.scrollIntoView;
            Element.prototype.scrollIntoView = function (o) {
                if (this.dataset && this.dataset.row !== undefined && this.closest('.transcript')) {
                    shownRows.push([fake.view.selection.thread, this.dataset.row]); }
                return scroll.call(this, o); };
            const select = fake.select;
            fake.select = function (c, t) {
                const whole = fake.view.conversation.messages;
                fake.view.conversation.messages = [];
                setTimeout(() => { fake.view.conversation.messages = whole;
                    fake.view.conversation.conversation.revision = "late"; fake.announce(); }, 2000);
                return select.call(this, c, t); }; }""")
        box = page.evaluate("""() => { const box = $$('.strip .strip-tile')[1].getBoundingClientRect();
            return {x: box.left + box.width / 2, y: box.top + box.height / 2}; }""")
        page.mouse.click(box["x"], box["y"])
        page.wait_for_function(f"!!{VIEWER}")
        settle(page, 450)
        page.evaluate(f"{VIEWER}.shadowRoot.querySelector('.goto').click()")
        settle(page, 600)
        assert page.evaluate("shownRows") == []
        page.wait_for_function("shownRows.length > 0", timeout=6000)
        assert page.evaluate("shownRows[0]") == ["t8", "1"]
