"""Learn in Conversation+'s room: the guide on the pop-over (docs/28 §26).

The user, 2026-12-10: "create a FAQ/tutorial/wiki type section for Conversation Plus
... I'm thinking about just having a button somewhere that says learn or something like
that, and it can be exactly where we have the same section as that new thread button".

The room is drawn as ``test_plus_page`` draws it, with the real pop-over; the guide is
served as the route serves it, the real one where what is checked is the guide's own
shape, and a small one where what is checked is how the page reads and finds in it.
"""
from __future__ import annotations

from pathlib import Path

from test_plus_page import browser, page, settle  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
GUIDE = (ROOT / "guides" / "conversation-plus.md").read_text(encoding="utf-8")
STYLE = (ROOT / "style.css").read_text(encoding="utf-8")
HEADINGS = [line[3:].strip() for line in GUIDE.splitlines() if line.startswith("## ")]

SMALL = """# A small guide

Its first words, broken
over two lines.

## Macros

A macro keeps a tab's settings.

## Cards

Again runs it once more. Re-roll writes a new prompt.

## Waiting

After a re-roll, the memory is read again.

## Videos

A trimmer opens.
"""

LAYER = "document.querySelector('.mc-sheet-layer[data-sheet=\"plus-learn\"]')"


def serve_guide(page, text=GUIDE):
    """The route's answer: the guide as written, or ``window.guideFails``'s refusal."""
    page.evaluate("""(text) => { const serve = window.serve; window.serve = (m, p, b) =>
        p === "/plus/guide" ? (window.guideFails ? new Error(window.guideFails) : {ok: true, text})
                            : serve(m, p, b); }""", text)


def learn(page):
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("$('.head .learn').click()")
    settle(page, 150)


def sections(page):
    return page.evaluate("""() => [...document.querySelectorAll('.mc-plus-learn-section')].map((s) => ({
        title: s.querySelector('summary').textContent, open: s.open, shown: !s.hidden,
        html: s.querySelector('.mc-plus-learn-body').innerHTML}))""")


def find(page, words):
    page.fill(".mc-plus-learn-find", words)
    settle(page, 50)
    found = sections(page)
    return {"shown": [s["title"] for s in found if s["shown"]],
            "open": [s["open"] for s in found if s["shown"]],
            "intro": page.evaluate("!document.querySelector('.mc-plus-learn-intro').hidden"),
            "none": page.evaluate("!document.querySelector('.mc-plus-learn-none').hidden")}


def test_learn_is_beside_new_thread_and_opens_the_guide(page):
    serve_guide(page)
    page.evaluate("openPlus()")
    settle(page)
    # Threads… (docs/28 §35) and the Gallery (docs/28 §31) are in the head too, before Macros…,
    # and Settings, the gear, beside New thread (docs/28 §44).
    assert page.evaluate("[...$('.head').querySelectorAll('button:not(.branches)')].map((b) => b.textContent)") == [
        "☰", "New thread", "⚙", "Threads…", "Gallery", "Macros…", "Learn", ""]
    assert page.evaluate("requests('GET', '/plus/guide').length") == 0, "nothing is read until it is asked for"
    page.evaluate("$('.head .learn').click()")
    settle(page, 150)
    found = page.evaluate(f"""() => {{ const layer = {LAYER};
        return {{asked: requests('GET', '/plus/guide').length,
                title: layer.querySelector('.mc-sheet-title').textContent,
                sub: layer.querySelector('.mc-sheet-sub').textContent,
                intro: layer.querySelector('.mc-plus-learn-intro').textContent,
                find: !layer.querySelector('.mc-plus-learn-find').disabled,
                loading: layer.textContent.indexOf('Loading the guide') !== -1}}; }}""")
    assert found["asked"] == 1
    assert (found["title"], found["sub"]) == ("Learn Conversation+", "How everything works, in short")
    assert found["intro"].startswith("Conversation+ is a chat that makes pictures and videos.")
    assert found["find"] is True and found["loading"] is False
    drawn = sections(page)
    assert [s["title"] for s in drawn] == HEADINGS and len(HEADINGS) >= 10
    assert [s["open"] for s in drawn] == [True] + [False] * (len(HEADINGS) - 1)


def test_the_guides_own_title_heads_the_sheet(page):
    serve_guide(page, SMALL)
    learn(page)
    assert page.evaluate(f"{LAYER}.querySelector('.mc-sheet-title').textContent") == "A small guide"
    assert [s["title"] for s in sections(page)] == ["Macros", "Cards", "Waiting", "Videos"]


def test_finding_keeps_the_sections_holding_every_word_and_gives_the_rest_back(page):
    serve_guide(page, SMALL)
    learn(page)
    # One opened by hand before anything is looked for.
    page.evaluate("document.querySelectorAll('.mc-plus-learn-section')[2].open = true")
    found = find(page, "Re-roll")
    assert found["shown"] == ["Cards", "Waiting"] and found["open"] == [True, True]
    assert found["intro"] is False and found["none"] is False
    assert find(page, "re-roll memory")["shown"] == ["Waiting"], "every word, not any"
    assert find(page, "videos")["shown"] == ["Videos"], "a section's title is looked in too"
    found = find(page, "zzzqqq")
    assert found["shown"] == [] and found["none"] is True
    found = find(page, "")
    assert found["shown"] == ["Macros", "Cards", "Waiting", "Videos"]
    assert found["open"] == [True, False, True, False], "open and shut as they were before"
    assert found["intro"] is True and found["none"] is False
    page.evaluate("document.querySelectorAll('.mc-plus-learn-section')[3].open = true")
    assert find(page, "trimmer")["shown"] == ["Videos"]
    assert find(page, "")["open"] == [True, False, True, True], "as before this finding, not the first"


def test_a_line_break_inside_a_paragraph_or_a_list_item_is_a_space(page):
    text = "\n".join([
        "# T", "", "One two", "three.", "", "Four.", "",
        "## A", "",
        "- item one", "  goes on", "- item two", "",
        "1. first", "   still first", "2. second", "",
        "| a | b |", "|---|---|", "| 1 | 2 |", "| 3 | 4 |", "",
        "```", "kept", "  as it is", "```", "",
        "Two spaces end  ", "a line.", "",
        "### Asked?", "The answer", "follows.", "",
        # Each block straight after a line of words, and words straight after a table.
        "Words before", "| c | d |", "|---|---|", "| 5 | 6 |", "After the table.", "",
        "Words", "> quoted", "", "Said", "#### Heading", "", "Above", "***", "Below",
    ])
    serve_guide(page, text)
    learn(page)
    found = page.evaluate("""() => { const body = document.querySelector('.mc-plus-learn-body');
        return {intro: document.querySelector('.mc-plus-learn-intro').innerHTML,
                items: [...body.querySelectorAll('li')].map((li) => li.textContent),
                rows: body.querySelector('table').querySelectorAll('tr').length,
                code: body.querySelector('pre') ? body.querySelector('pre').textContent : '',
                paragraphs: [...body.querySelectorAll('p')].map((p) => p.innerHTML),
                tables: [...body.querySelectorAll('table')].map((t) => t.textContent),
                quote: body.querySelector('blockquote') ? body.querySelector('blockquote').textContent : '',
                small: body.querySelector('h4') ? body.querySelector('h4').textContent : '',
                rule: !!body.querySelector('hr'),
                heading: body.querySelector('h3') ? body.querySelector('h3').textContent : ''}; }""")
    assert "<br" not in found["intro"]
    assert found["intro"].count("<p>") == 2 and "One two three." in found["intro"], "two paragraphs, each whole"
    assert found["items"] == ["item one goes on", "item two", "first still first", "second"]
    assert found["rows"] == 3, "a table's rows stay rows"
    assert found["code"].rstrip("\n") == "kept\n  as it is", "a fence is copied as it is"
    assert found["heading"] == "Asked?"
    assert any("<br" in html and html.startswith("Two spaces end") for html in found["paragraphs"]), found
    assert "The answer follows." in found["paragraphs"]
    assert found["tables"][1] == "cd56", "a table straight after words is a table"
    assert "After the table." in found["paragraphs"] and "Words before" in found["paragraphs"]
    assert found["quote"].strip() == "quoted" and "Words" in found["paragraphs"]
    assert found["small"] == "Heading" and "Said" in found["paragraphs"]
    assert found["rule"] and "Above" in found["paragraphs"] and "Below" in found["paragraphs"]


def test_a_heading_inside_a_block_of_code_is_a_line_of_it(page):
    parts = page.evaluate("""() => forgeAssistant.plus.guideParts(
        "# Title\\nBefore.\\n## One\\n```\\n## not a section\\n# nor a title\\n```\\n## Two\\nx\\n# Late")""")
    assert parts["title"] == "Title" and parts["intro"] == "Before."
    assert [s["title"] for s in parts["sections"]] == ["One", "Two"]
    assert "## not a section" in parts["sections"][0]["body"]
    assert parts["sections"][1]["body"] == "x\n# Late", "a title once the sections began is a line"
    bare = page.evaluate("() => forgeAssistant.plus.guideParts('## One\\n# Late\\n\\n\\n')")
    assert bare == {"title": "", "intro": "", "sections": [{"title": "One", "body": "# Late"}]}
    spaced = page.evaluate("() => forgeAssistant.plus.guideParts('# T\\n\\n\\n## A\\n\\nx\\n\\n')")
    assert spaced["intro"] == "" and spaced["sections"][0]["body"] == "x"


def test_a_guide_with_no_words_before_its_sections_draws_none(page):
    serve_guide(page, "# Only sections\n\n\n## One\n\nx\n")
    learn(page)
    assert page.evaluate("document.querySelector('.mc-plus-learn-intro').hidden") is True
    page.fill(".mc-plus-learn-find", "x")
    settle(page, 50)
    page.fill(".mc-plus-learn-find", "")
    settle(page, 50)
    assert page.evaluate("document.querySelector('.mc-plus-learn-intro').hidden") is True


def test_learn_again_brings_the_open_guide_and_reads_it_afresh_once_shut(page):
    serve_guide(page, SMALL)
    learn(page)
    page.evaluate("$('.head .learn').click()")
    settle(page, 100)
    count = "document.querySelectorAll('.mc-sheet-layer[data-sheet=\"plus-learn\"]').length"
    assert page.evaluate(count) == 1 and page.evaluate("requests('GET', '/plus/guide').length") == 1
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    settle(page, 100)
    assert page.evaluate(count) == 0
    page.evaluate("$('.head .learn').click()")
    settle(page, 150)
    assert page.evaluate(count) == 1 and page.evaluate("requests('GET', '/plus/guide').length") == 2
    assert [s["title"] for s in sections(page)] == ["Macros", "Cards", "Waiting", "Videos"]


def test_a_guide_that_cannot_be_read_says_why_and_the_log_has_it(page):
    serve_guide(page)
    page.evaluate("window.guideFails = 'The guide could not be read; the log says so.'")
    learn(page)
    found = page.evaluate(f"""() => {{ const layer = {LAYER};
        const message = layer.querySelector('.mc-sheet-message');
        return {{said: message.hidden ? '' : message.textContent,
                drawn: layer.querySelector('.mc-plus-learn').textContent,
                find: layer.querySelector('.mc-plus-learn-find').disabled,
                logged: calls.filter((c) => c[0] === 'logged').map((c) => [c[1], c[2]])}}; }}""")
    assert found["said"] == "The guide could not be read; the log says so."
    assert found["drawn"] == "", "the loading line goes with the answer"
    assert found["find"] is True, "nothing to find in"
    assert ["The guide could not be read; the log says so.", "warn"] in found["logged"]


def test_a_refusal_that_lands_after_the_sheet_is_shut_says_nothing(page):
    serve_guide(page)
    page.evaluate("window.guideFails = 'The guide could not be read; the log says so.'")
    page.evaluate("""() => { const request = fake.request.bind(fake); fake.request = (path, options) => {
        if (path !== '/plus/guide') return request(path, options);
        calls.push(['request', 'GET', path, null]);
        return new Promise((resolve, reject) => { window.refuse = () => reject(new Error(window.guideFails)); });
    }; }""")
    learn(page)
    page.evaluate(f"{LAYER}.querySelector('.mc-sheet-done').click()")
    page.evaluate("window.refuse()")
    settle(page, 100)
    assert page.evaluate("calls.filter((c) => c[0] === 'logged').length") == 0


def test_the_banner_offers_learn_and_it_opens_whatever_is_on_its_way(page):
    serve_guide(page, SMALL)
    page.evaluate("window.MACROS = []")
    page.evaluate("openPlus()")
    page.evaluate("setPlus({on: true, jobs: {}})")
    settle(page, 150)
    page.evaluate("fake.view.ready = false; fake.announce()")
    settle(page)
    found = page.evaluate("""() => $$('.banner .banner-act').filter((n) => !n.hidden)
        .map((n) => [n.textContent, n.disabled])""")
    assert found == [["Macros…", True], ["Learn", False]]
    page.evaluate("[...$$('.banner .banner-act')].find((n) => n.textContent === 'Learn').click()")
    settle(page, 150)
    assert [s["title"] for s in sections(page)] == ["Macros", "Cards", "Waiting", "Videos"]


def test_on_a_phone_macros_and_learn_go_under_the_thread_list(page):
    def head(width):
        page.evaluate(f"document.getElementById('mc-plus-room').style.width = '{width}px'")
        settle(page)
        return page.evaluate("""() => { const at = (n) => n.getBoundingClientRect();
            const box = at($('.head')), threads = at($('.threads')), fresh = at($('.head > .new'));
            const macros = at($('.head .macros')), learn = at($('.head .learn'));
            const manage = at($('.head .manage-threads')), gear = at($('.head .plus-settings'));
            return {right: box.right, threads: threads.width, top: threads.top, fresh: fresh.top,
                    macros: [macros.top, macros.right], learn: [learn.top, learn.left, learn.right],
                    manage: manage.top, gear: [gear.top, gear.right],
                    wide: $('.head').scrollWidth <= $('.head').clientWidth}; }""")
    page.evaluate("openPlus()")
    settle(page)
    assert head(380)["threads"] >= 140
    narrow = head(320)
    assert narrow["threads"] >= 140, "the thread list keeps its room"
    assert abs(narrow["fresh"] - narrow["top"]) < 8, "New thread stays beside it"
    # Settings, the gear, beside New thread at the end of that line (docs/28 §44).
    assert abs(narrow["gear"][0] - narrow["top"]) < 8 and abs(narrow["gear"][1] - narrow["right"]) <= 1
    assert narrow["learn"][0] > narrow["top"] + 20 and narrow["macros"][0] == narrow["learn"][0]
    # Threads… (docs/28 §35) on the same one line under it: the head is no taller for it.
    assert narrow["manage"] == narrow["learn"][0]
    assert abs(narrow["learn"][2] - narrow["right"]) <= 1, "at the end of their line"
    assert 5 <= narrow["learn"][1] - narrow["macros"][1] < 10 and narrow["wide"]
    wide = head(760)
    assert wide["learn"][0] == wide["macros"][0] == wide["manage"], "one line"
    assert abs(wide["learn"][0] - wide["top"]) < 8, "one line"
    # Narrower than the four on one line: their line wraps at its end, and nothing runs
    # out of the room (docs/28 §35).
    narrower = head(270)
    assert narrower["threads"] >= 140 and narrower["wide"], narrower
    assert narrower["learn"][2] <= narrower["right"] + 1 and narrower["macros"][1] <= narrower["right"] + 1


def test_the_find_box_stays_in_view_and_a_heading_says_whether_it_is_open(page):
    page.add_style_tag(content=STYLE)
    page.add_style_tag(content="body { --background-fill-primary: rgb(1, 2, 3); }")
    serve_guide(page)
    learn(page)
    found = page.evaluate("""() => {
        const bar = document.querySelector('.mc-plus-learn-bar');
        let scroller = bar.parentNode;
        while (scroller && !/(auto|scroll)/.test(getComputedStyle(scroller).overflowY)) scroller = scroller.parentNode;
        scroller.scrollTop = scroller.scrollHeight;
        const titles = [...document.querySelectorAll('.mc-plus-learn-title')];
        const mark = (n) => getComputedStyle(n, '::before');
        return {scrolled: scroller.scrollTop, ground: getComputedStyle(bar).backgroundColor,
                gap: bar.getBoundingClientRect().top - scroller.getBoundingClientRect().top,
                marks: [mark(titles[0]).content, mark(titles[1]).content],
                turned: [mark(titles[0]).transform, mark(titles[1]).transform]}; }""")
    assert found["scrolled"] > 200
    assert abs(found["gap"]) <= 2, found
    assert found["ground"] == "rgb(1, 2, 3)", "what scrolls under it is hidden by the sheet's own ground"
    assert found["marks"] == ['"›"', '"›"']
    assert found["turned"][0] != "none" and found["turned"][1] == "none", "open turns down, shut does not"
