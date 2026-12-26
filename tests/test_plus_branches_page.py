"""Branches in Conversation+'s room: a conversation as a tree on the pop-over (docs/28 §116).

The user, 2026-12-25: "need a way to navigate all of these internal to thread branches. I
can think of there being a special tree / branch layout I can trigger to see all the
branches and I can tap at once each node to see what message that branch spawned from".

The room is drawn by its real scripts against the stand-in store of ``test_plus_page.py``,
with the real pop-over and stylesheet; ``/plus/tree`` answers as ``mc_plus_tree.tree`` does
(``test_plus_tree.py`` holds that).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from test_plus_page import browser, page, settle  # noqa: F401

STYLE = (Path(__file__).resolve().parent.parent / "style.css").read_text(encoding="utf-8")
LAYER = "document.querySelector('.mc-sheet-layer[data-sheet=\"plus-branches\"]')"

TREE = r"""() => {
    const row = (id, parent, depth, more) => Object.assign({id, parent, depth, index: 0, role: "user", text: id,
        count: 2, children: 0, thread: "t1", here: false, now: false, updated: 0, pictures: []}, more);
    window.tree = {ok: true, threads: {t1: {title: "Cats", updated: 1, revision: 4},
                                       t8: {title: "Cats", updated: 2, revision: 7}}, rows: [
        row("n0", "", 0, {text: "Make a cat.", children: 3, here: true}),
        row("n1", "n0", 1, {index: 2, text: "Bigger.", here: true, now: true, only: "t1", instead: "t8",
            from: {role: "assistant", text: "Here it is.", index: 1}}),
        row("n2", "n0", 1, {index: 2, text: "Smaller, " + "and asleep in a basket by the fire ".repeat(4),
            thread: "t8", only: "t8", instead: "t1", count: 6,
            from: {role: "assistant", text: "Here it is.", index: 1}}),
        row("n3", "n0", 1, {index: 1, role: "assistant", text: "Another cat.", version: 0, count: 1,
            from: {role: "user", text: "Make a cat.", index: 0}})]};
    const serve = window.serve;
    window.serve = (method, path, body) => path.indexOf("/plus/tree?") === 0
        ? (window.treeFails ? new Error("no") : window.tree) : serve(method, path, body);
    fake.view.conversation.plus = {on: true, branches: 3, ways: {"0": [{thread: "t8"}, {own: 0, here: true}]}};
    fake.view.conversation.messages.push({index: 2, role: "user", text: "Bigger."});
    window.threads = {t8: {conversation: {character: "Ada", thread_id: "t8", title: "Cats", revision: 7},
        messages: [{index: 0, role: "user", text: "Make a cat."}, {index: 1, role: "assistant", text: "Here it is."},
                   {index: 2, role: "user", text: "Smaller."}],
        threads: [], plus: {on: true, branches: 3, ways: {}}}};
}"""


@pytest.fixture()
def branches(page):
    page.add_style_tag(content=STYLE)
    page.evaluate(TREE)
    page.evaluate("openPlus()")
    settle(page, 120)
    return page


def opened(page):
    page.evaluate("$('.more-menu .branches').click()")
    page.wait_for_function(f"!!{LAYER} && {LAYER}.querySelectorAll('.mc-plus-branch').length > 0")
    return shown(page)


def shown(page):
    return page.evaluate(f"""() => {{ const layer = {LAYER}; if (!layer) return null;
        return [...layer.querySelectorAll('.mc-plus-branch')].map((row) => ({{
            id: row.dataset.row, text: row.querySelector('.mc-plus-branch-text').textContent,
            meta: (row.querySelector('.mc-plus-branch-meta') || {{}}).textContent || '',
            here: row.classList.contains('here'), source: row.classList.contains('source'),
            now: row.getAttribute('aria-current') === 'true',
            open: row.querySelector('.mc-plus-branch-head').getAttribute('aria-expanded') === 'true',
            more: (row.querySelector('.mc-plus-branch-more') || {{}}).innerText || ''}})); }}""")


def press(page, row, what="head"):
    page.evaluate(f"""([row, what]) => {LAYER}.querySelector('[data-row="' + row + '"] .mc-plus-branch-' + what).click()""",
                  [row, what])
    settle(page, 80)


def sent(page):
    return page.evaluate("calls.filter((c) => c[0] === 'send').map((c) => [c[1], c[3], c[4]])")


def test_the_button_is_there_only_while_there_are_branches(page):
    page.evaluate("openPlus()")
    settle(page, 120)
    assert page.evaluate("$('.more-menu .branches').hidden") is True
    page.evaluate("() => { fake.view.conversation.plus = {on: true, branches: 1, ways: {}}; fake.announce(); }")
    settle(page)
    assert page.evaluate("$('.more-menu .branches').hidden") is True
    page.evaluate("() => { fake.view.conversation.plus = {on: true, branches: 4, ways: {}}; fake.announce(); }")
    settle(page)
    assert page.evaluate("[$('.more-menu .branches').hidden, $('.more-menu .branches').textContent]") == [False, "Branches 4"]


def test_the_tree_says_each_branch_and_where_you_are(branches):
    rows = opened(branches)
    assert [(row["id"], row["here"], row["now"], row["open"]) for row in rows] == [
        ("n0", True, False, False), ("n1", True, True, False), ("n2", False, False, False),
        ("n3", False, False, False)]
    assert rows[0]["text"] == "You: Make a cat." and rows[0]["meta"] == "2 messages · splits into 3"
    assert rows[1]["meta"] == "You are here · 2 messages"
    assert rows[3]["text"] == "Ada: Another cat." and rows[3]["meta"] == "nothing written after it"


def test_a_tap_says_the_message_it_branches_from_and_marks_it_in_the_tree(branches):
    opened(branches)
    press(branches, "n2")
    rows = shown(branches)
    assert [row["open"] for row in rows] == [False, False, True, False]
    assert [row["source"] for row in rows] == [True, False, False, False]
    assert "Branches from\nAda: Here it is." in rows[2]["more"]
    # Its words in full, which the row could not show.
    assert rows[2]["more"].count("asleep in a basket") == 4
    press(branches, "n0")
    rows = shown(branches)
    assert [row["open"] for row in rows] == [True, False, False, False]
    assert "The start of the conversation" in rows[0]["more"] and "Delete" not in rows[0]["more"]
    press(branches, "n0")
    assert not any(row["open"] for row in shown(branches))


def test_go_opens_the_branch_at_that_message(branches):
    opened(branches)
    press(branches, "n2")
    press(branches, "n2", "go")
    settle(branches, 300)
    assert branches.evaluate(f"!{LAYER}")
    assert branches.evaluate("calls.filter((c) => c[0] === 'select').slice(-1)[0].slice(1)") == ["Ada", "t8"]
    assert branches.evaluate("$$('.bubble').slice(-1)[0].textContent").startswith("Smaller.")
    assert sent(branches) == []


def test_go_leaves_a_reply_at_the_version_its_branch_shows(branches):
    branches.evaluate("""() => { fake.view.conversation.messages[1] = {index: 1, role: "assistant", text: "Two.",
        versions: ["One.", "Two."], active: 1};
        fake.view.conversation.plus.ways["1"] = [{thread: "t8"}, {own: 0}, {own: 1, here: true}];
        Object.assign(tree.rows[1], {index: 1, role: "assistant", text: "Two."}); fake.announce(); }""")
    opened(branches)
    press(branches, "n1")
    press(branches, "n1", "go")
    settle(branches, 300)
    assert sent(branches) == [] and branches.evaluate("fake.view.selection.thread") == "t1"


def test_the_count_beside_a_message_opens_the_tree_on_it(branches):
    branches.evaluate("$('.bubble.mine .versions .count').click()")
    settle(branches, 200)
    assert [row["open"] for row in shown(branches)] == [True, False, False, False]


def test_the_branch_on_screen_is_drawn_in_the_accent_to_its_dot(branches):
    opened(branches)
    found = branches.evaluate(f"""() => {{ const at = (row, what) => {{
            const node = {LAYER}.querySelector('[data-row="' + row + '"] ' + what);
            return node && node.getBoundingClientRect(); }};
        const paint = (row, what) => getComputedStyle({LAYER}.querySelector('[data-row="' + row + '"] ' + what))
            .backgroundColor;
        const down = at('n0', '.down'), up = at('n1', '.up'), across = at('n1', '.across'), dot = at('n1', '.mc-plus-branch-dot');
        return {{joined: Math.abs(down.bottom - up.top) < 1 && Math.abs(down.left - up.left) < 1,
                 reaches: across.right >= dot.left && Math.abs(across.top + 1 - (dot.top + dot.bottom) / 2) <= 1,
                 clear: dot.right <= at('n1', '.mc-plus-branch-body').left,
                 here: paint('n1', '.across'), other: paint('n2', '.across'), down: paint('n0', '.down'),
                 on: paint('n1', '.on'), last: !{LAYER}.querySelector('[data-row="n3"] .on')}}; }}""")
    assert found["joined"] and found["reaches"] and found["clear"] and found["last"]
    assert found["here"] == found["down"] == "rgb(37, 99, 235)"
    assert found["other"] == found["on"] == "rgb(200, 200, 200)"


def test_a_deep_tree_keeps_two_thirds_of_a_phone_for_its_words(branches):
    branches.set_viewport_size({"width": 360, "height": 740})
    branches.evaluate("""() => { const first = tree.rows[0]; tree.rows = [first];
        for (let depth = 1; depth <= 14; depth += 1) tree.rows.push(Object.assign({}, first, {id: "d" + depth,
            parent: depth === 1 ? "n0" : "d" + (depth - 1), depth, children: depth < 14 ? 2 : 0})); }""")
    opened(branches)
    found = branches.evaluate(f"""() => {{ const list = {LAYER}.querySelector('.mc-plus-branches').getBoundingClientRect();
        const last = {LAYER}.querySelector('[data-row="d14"] .mc-plus-branch-body').getBoundingClientRect();
        return {{share: last.width / list.width, inside: last.right <= list.right + 1}}; }}""")
    assert found["share"] > 0.5 and found["inside"]


def test_a_branch_is_deleted_on_a_second_press_and_the_room_goes_to_the_one_beside_it(branches):
    opened(branches)
    press(branches, "n1")
    press(branches, "n1", "delete")
    assert sent(branches) == []
    assert "Delete? Press again" in shown(branches)[1]["more"]
    press(branches, "n1", "delete")
    settle(branches, 200)
    assert sent(branches) == [["delete_thread", {"confirm_title": "Cats"}, {"kind": "revision", "value": 4}]]
    assert branches.evaluate("fake.view.selection.thread") == "t8"
    assert branches.evaluate("calls.filter((c) => c[0] === 'request' && c[2].indexOf('/plus/tree') === 0).length") == 2


def test_a_delete_that_is_refused_says_why_and_moves_nothing(branches):
    branches.evaluate("""() => { answers.send = () => ({ok: false, error: {message: "Reply in progress."}}); }""")
    opened(branches)
    press(branches, "n2")
    press(branches, "n2", "delete")
    press(branches, "n2", "delete")
    settle(branches, 150)
    assert branches.evaluate(f"{LAYER}.querySelector('.mc-sheet-message').textContent") == "Reply in progress."
    assert branches.evaluate("fake.view.selection.thread") == "t1"


def test_a_tree_that_cannot_be_read_says_so(branches):
    branches.evaluate("() => { window.treeFails = true; }")
    branches.evaluate("$('.more-menu .branches').click()")
    settle(branches, 150)
    assert shown(branches) == []
    assert branches.evaluate(f"{LAYER}.querySelector('.mc-sheet-message').textContent")
