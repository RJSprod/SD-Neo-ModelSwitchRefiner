"""Sizes and seeds on the page (docs/28 §49 to §52): the card's size and seed, the Last row
under the room's bar, the sizes a macro's model may choose on its form, and a seed as the
form shows it.

The user, 2026-12-12: "lets find a way to just have a last media resolution printed in the
learn menu, like an extra row in the top bar"; "the macro should have a "allowable
resolutions table" ... from that list of allowable, our LLM should be left to decide from
whast is recommmended... which is a subset table".

The room is drawn as ``test_plus_page`` draws it.
"""

from __future__ import annotations

from test_plus_page import MACROS, SHEET, SNAPSHOT, browser, job, page, reply_with, settle  # noqa: F401

TABLE = [{"value": "1024x1024", "width": 1024, "height": 1024, "label": "1:1", "group": "1 MP", "on": True},
         {"value": "1344x768", "width": 1344, "height": 768, "label": "16:9", "group": "1 MP", "on": True},
         {"value": "1920x1088", "width": 1920, "height": 1088, "label": "16:9", "group": "2 MP", "on": True}]
LIMITS = {"min": 64, "max": 4096, "step": 64}
ALLOWED = "What Forge's sliders take: 64 to 4096 a side, in steps of 64."

CARDS = """() => $$('.job').map((card) => {
    const specs = card.querySelector('.job-specs');
    return {specs: specs ? specs.textContent : null, title: specs ? specs.title : "",
            changed: [...card.querySelectorAll('.job-changes')].map((n) => n.textContent)}; })"""
LAST = """() => { const row = $('.lastrow');
    return {text: row.textContent, hidden: row.hidden,
            after: row.previousElementSibling && row.previousElementSibling.className}; }"""
SIZES = """() => { const sheet = [...document.querySelectorAll('.mc-sheet-plus')].pop();
    const field = [...sheet.querySelectorAll('.mc-plus-field')].find((row) =>
        row.querySelector('.mc-plus-field-label').textContent === 'Sizes it may choose');
    return {said: field.querySelector('.mc-plus-sizes-said').textContent,
            hint: field.querySelector('.mc-plus-hint').textContent,
            groups: [...field.querySelectorAll('.mc-plus-sizes-group')].map((group) => [
                group.querySelector('.mc-plus-sizes-area').textContent,
                [...group.querySelectorAll('.mc-plus-size-choice')].map((choice) => [
                    choice.querySelector('.mc-plus-size-value').textContent,
                    (choice.querySelector('.mc-plus-size-shape') || {}).textContent || "",
                    choice.querySelector('input').checked])]),
            step: sheet.querySelector('.mc-plus-size input[aria-label=Width]').step,
            max: sheet.querySelector('.mc-plus-size input[aria-label=Height]').max}; }"""


def done(**fields):
    shown = {"size": {"width": 1344, "height": 768, "shape": "16:9", "asked": "", "note": ""},
             "seed": 2210483, "seed_fixed": False, "seed_asked": "", "finished": 100,
             "outputs": [{"kind": "image", "number": 2, "width": 1344, "height": 768, "seed": 2210483,
                          "url": "/plus/output/j1/1"}]}
    shown.update(fields)
    return job(**shown)


def show(page, jobs, text='<macro name="krea.cat">x</macro>'):
    page.evaluate("openPlus()")
    settle(page)
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": jobs}, reply_with(text, list(jobs))])
    settle(page, 150)


# ------------------------------------------------------------------ the card --


def test_a_card_says_the_size_and_the_seed_it_ran_at(page):
    show(page, {"j1": done(changes={"steps": 40, "size": "1344x768", "seed": 7})})
    (card,) = page.evaluate(CARDS)
    assert card["specs"] == "1344×768 · 16:9 · seed 2210483"
    # Its size and its seed are said once, on their own line.
    assert card["changed"] == ["Changed: steps 40"]


def test_a_seed_it_kept_is_marked_and_says_why(page):
    show(page, {"j1": done(seed_fixed=True, seed_asked="same")})
    (card,) = page.evaluate(CARDS)
    assert card["specs"].endswith("seed 2210483 (fixed)")
    assert card["title"] == 'Its seed was fixed: the call asked for seed="same"'


def test_a_seed_the_conversation_fixed_says_so(page):
    # 2026-12-12: "lets give llm the ability to fix or set a seed instead if random": a seed
    # a call fixed is the seed of the macro's later runs in the thread.
    show(page, {"j1": done(seed_fixed=True, seed_here=True)})
    (card,) = page.evaluate(CARDS)
    assert card["specs"].endswith("seed 2210483 (fixed)")
    assert card["title"] == 'Its seed is fixed in this conversation, until a call asks for seed="new"'


def test_a_seed_the_macro_keeps_says_so(page):
    show(page, {"j1": done(seed_fixed=True)})
    (card,) = page.evaluate(CARDS)
    assert card["title"] == "Its seed was fixed: the macro keeps it"


def test_a_seed_the_conversation_draws_each_run_is_not_marked(page):
    show(page, {"j1": done(seed_fixed=False, seed_here=True)})
    (card,) = page.evaluate(CARDS)
    assert card["specs"] == "1344\u00d7768 \u00b7 16:9 \u00b7 seed 2210483" and card["title"] == ""


def test_a_batch_says_its_seeds_as_their_range(page):
    outputs = [{"kind": "image", "number": n, "width": 1024, "height": 1024, "seed": 10 + n,
                "url": f"/plus/output/j1/{n}"} for n in range(1, 5)]
    show(page, {"j1": done(outputs=outputs, size={"width": 1024, "height": 1024, "shape": "1:1"})})
    (card,) = page.evaluate(CARDS)
    assert card["specs"] == "1024×1024 · 1:1 · seeds 11–14"


def test_a_picture_another_size_than_the_run_is_said_as_it_is(page):
    # Hires. fix doubles it: the picture's own size, and no shape that is not its own.
    outputs = [{"kind": "image", "number": 2, "width": 2688, "height": 1536, "seed": 5, "url": "/plus/output/j1/1"}]
    show(page, {"j1": done(outputs=outputs)})
    assert page.evaluate(CARDS)[0]["specs"] == "2688×1536 · seed 5"


def test_before_it_runs_a_card_says_nothing_of_either(page):
    show(page, {"j1": job(id="j1", state="queued", state_text="Queued", over=False)})
    assert page.evaluate(CARDS)[0]["specs"] is None


def test_a_card_is_drawn_again_when_its_seed_arrives(page):
    running = job(id="j1", state="running", state_text="Running…", over=False, seq=4)
    show(page, {"j1": running})
    assert page.evaluate(CARDS)[0]["specs"] is None
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": {"j1": dict(running, seq=5, seed=77,
                                                    size={"width": 1344, "height": 768, "shape": "16:9"})}},
                   reply_with('<macro name="krea.cat">x</macro>', ["j1"])])
    settle(page, 150)
    assert page.evaluate(CARDS)[0]["specs"] == "1344×768 · 16:9 · seed 77"


# ---------------------------------------------------------------- the Last row --


def test_the_last_row_says_the_newest_picture_under_the_bar(page):
    page.evaluate("openPlus()")
    settle(page)
    assert page.evaluate(LAST)["hidden"] is True
    older = done(finished=100)
    newer = done(id="j2", macro="ltx.move", lane="wangp", finished=200, seed=7,
                 size={"width": 1280, "height": 720, "shape": "16:9"},
                 outputs=[{"kind": "video", "number": 1, "width": 1280, "height": 720, "seed": 7,
                           "url": "/plus/output/j2/1"}])
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": {"j1": older, "j2": newer}},
                   reply_with('<macro name="krea.cat">x</macro> <macro name="ltx.move">y</macro>', ["j1", "j2"])])
    settle(page, 150)
    found = page.evaluate(LAST)
    assert found == {"text": "Last: 1280×720 · 16:9 · seed 7 · @ltx.move", "hidden": False,
                     "after": "plusbar"}


def test_it_follows_each_picture_that_arrives(page):
    show(page, {"j1": done(finished=100)})
    assert page.evaluate(LAST)["text"] == "Last: 1344×768 · 16:9 · seed 2210483 · @krea.cat"
    fresh = done(id="j3", finished=300, seed=9, size={"width": 1024, "height": 1024, "shape": "1:1"},
                 outputs=[{"kind": "image", "number": 3, "width": 1024, "height": 1024, "seed": 9,
                           "url": "/plus/output/j3/1"}])
    page.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": {"j1": done(finished=100), "j3": fresh}},
                   reply_with('<macro name="krea.cat">x</macro> <macro name="krea.cat">y</macro>', ["j1", "j3"])])
    settle(page, 150)
    assert page.evaluate(LAST)["text"] == "Last: 1024×1024 · 1:1 · seed 9 · @krea.cat"


def test_a_run_that_made_nothing_is_not_the_last(page):
    show(page, {"j1": done(finished=100),
                "j2": job(id="j2", state="failed", state_text="Failed", error="OOM", finished=200)},
         text='<macro name="krea.cat">x</macro> <macro name="krea.cat">y</macro>')
    assert page.evaluate(LAST)["text"].startswith("Last: 1344×768")


# ---------------------------------------------------------- the macro's form --


def snapshot_form(page, **answer):
    page.evaluate("(answer) => { answers.snapshot = answer; }", dict(SNAPSHOT, **answer))
    page.evaluate("forgeAssistant.plus.snapshot('txt2img')")
    settle(page, 200)


def test_a_snapshot_offers_its_recommended_sizes_each_ticked(page):
    snapshot_form(page, size_table=TABLE, allowed_sizes=ALLOWED, size_limits=LIMITS)
    found = page.evaluate(SIZES)
    assert found["groups"] == [["1 MP", [["1024×1024", "1:1", True], ["1344×768", "16:9", True]]],
                               ["2 MP", [["1920×1088", "16:9", True]]]]
    assert found["said"] == "3 of 3 recommended sizes ticked"
    assert found["hint"] == ("When you ask for another size or shape, while Size is ticked under Settings. "
                             "Allowed: " + ALLOWED)
    # Its sides move in the sliders' steps, within their range.
    assert (found["step"], found["max"]) == ("64", "4096")


def test_one_unticked_is_saved_as_one_the_model_may_not_choose(page):
    snapshot_form(page, size_table=TABLE, allowed_sizes=ALLOWED, size_limits=LIMITS)
    sheet = page.locator(".mc-sheet-plus").last
    sheet.locator("[data-size='1344x768']").click()
    assert page.evaluate(SIZES)["said"] == "2 of 3 recommended sizes ticked"
    page.locator(".mc-sheet-plus .mc-plus-name input").fill("krea.portrait")
    sheet.locator(".mc-sheet-save").click()
    settle(page, 200)
    assert page.evaluate("requests('POST', '/plus/macros').filter((c) => c[2] === '/plus/macros')"
                         ".map((c) => c[3].sizes_off)") == [["1344x768"]]


def test_a_macro_keeps_what_it_unticked_and_one_its_table_no_longer_shows(page):
    table = [dict(row, on=row["value"] != "1344x768") for row in TABLE]
    page.evaluate("""([table, limits]) => { Object.assign(window.MACROS[0], {size_table: table,
        size_limits: limits, allowed_sizes: "", sizes_off: ["1344x768", "1368x768"]}); }""", [table, LIMITS])
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    found = page.evaluate(SIZES)
    assert found["groups"][0][1][1] == ["1344×768", "16:9", False]
    editor = page.locator(".mc-sheet-plus").last
    editor.locator("[data-size='1024x1024']").click()
    editor.locator(".mc-sheet-save").click()
    settle(page, 200)
    # A size from another Resolution Step is kept, for when the step comes back.
    assert page.evaluate("requests('POST', '/plus/macros/').map((c) => c[3].sizes_off)") == [
        ["1368x768", "1024x1024", "1344x768"]]


def test_a_macro_that_offers_no_size_says_so(page):
    snapshot_form(page, size_table=[], allowed_sizes="Not known yet: reinstall the bridge from the WanGP "
                  "tab, then Retake snapshot. Until then it runs at its own size.")
    found = page.evaluate(SIZES)
    assert found["said"] == "None: a call cannot change its size." and found["groups"] == []
    assert found["hint"].endswith("Not known yet: reinstall the bridge from the WanGP tab, then Retake "
                                  "snapshot. Until then it runs at its own size.")


def test_a_retake_draws_its_sizes_again(page):
    retaken = dict(MACROS[0], sheet=SHEET, editable=["size"], size_table=TABLE[:1])
    page.evaluate("""(answer) => { answers.snapshot = answer; }""", {"ok": True, "macro": retaken})
    page.evaluate("() => { Object.assign(window.MACROS[0], {size_table: []}); }")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    assert page.evaluate(SIZES)["groups"] == []
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-retake").click()
    settle(page, 250)
    assert page.evaluate(SIZES)["groups"] == [["1 MP", [["1024×1024", "1:1", True]]]]


SEEDS = """() => { const sheet = [...document.querySelectorAll('.mc-sheet-plus')].pop();
    return [...sheet.querySelectorAll('.mc-plus-setting')].map((row) => [
        row.querySelector('.mc-plus-setting-name').textContent,
        row.querySelector('.mc-plus-setting-value').textContent]); }"""


def test_a_seed_says_whether_it_is_kept_and_a_saved_value_says_so(page):
    sheet = [dict(row) for row in SHEET]
    for row in sheet:
        if row["key"] == "seed":
            row.update(value=777, saved=True)
        if row["key"] == "steps":
            row.update(value=40, saved=True)
    page.evaluate("(sheet) => { Object.assign(window.MACROS[0], {sheet: sheet, editable: ['seed']}); }", sheet)
    page.evaluate("""() => { Object.assign(window.MACROS[1], {sheet: [
        {key: 'seed', name: 'seed', value: 99, type: 'int'},
        {key: 'num_inference_steps', name: 'num_inference_steps', value: 8, type: 'int'}]}); }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    shown = dict(page.evaluate(SEEDS))
    assert shown["Seed"] == "777 (saved)" and shown["Steps"] == "40 (saved)" and shown["Sampler"] == "Euler"
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-cancel").click()
    settle(page, 150)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    shown = dict(page.evaluate(SEEDS))
    # A WanGP snapshot's own seed is kept by its runs; Forge's never was.
    assert shown["seed"] == "99 (fixed)" and shown["num_inference_steps"] == "8"


def test_a_seed_drawn_each_run_says_so(page):
    """A Forge macro's snapshot seed was never used by its runs, and a WanGP seed of -1 is
    WanGP's word for a new one: both read as a new one each run."""
    page.evaluate("(sheet) => { Object.assign(window.MACROS[0], {sheet: sheet, editable: ['seed']}); }", SHEET)
    page.evaluate("""() => { Object.assign(window.MACROS[1], {sheet: [
        {key: 'seed', name: 'seed', value: -1, type: 'int'}]}); }""")
    page.evaluate("forgeAssistant.plus.openManager()")
    settle(page, 200)
    page.locator(".mc-sheet-plus .mc-plus-edit").first.click()
    settle(page, 150)
    assert dict(page.evaluate(SEEDS))["Seed"] == "a new one each run"
    page.locator(".mc-sheet-plus").last.locator(".mc-plus-cancel").click()
    settle(page, 150)
    page.locator(".mc-sheet-plus .mc-plus-edit").nth(1).click()
    settle(page, 150)
    assert dict(page.evaluate(SEEDS))["seed"] == "a new one each run"


def test_the_last_row_follows_a_picture_the_cards_heard_of_first(page):
    """A job that ends is heard by the cards' own asking before the conversation is read
    again: the Last row follows the cards."""
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [
        {"on": True, "jobs": {"j6": job(id="j6", state="queued", state_text="Queued", seq=1, over=False)},
         "busy": True},
        reply_with('<macro name="krea.cat">x</macro>', ["j6"])])
    settle(page, 100)
    assert page.evaluate(LAST)["hidden"] is True
    ended = done(id="j6", seq=5, over=True)
    page.evaluate("(ended) => { answers.jobs = {ok: true, busy: false, jobs: [ended]}; }", ended)
    page.wait_for_timeout(2600)
    assert page.evaluate(LAST) == {"text": "Last: 1344×768 · 16:9 · seed 2210483 · @krea.cat",
                                   "hidden": False, "after": "plusbar"}


def test_another_threads_last_is_not_this_ones(page):
    show(page, {"j1": done()})
    assert page.evaluate(LAST)["hidden"] is False
    page.evaluate("""() => forgeAssistant.plus.current().renderLast(
        {selection: {character: "Ada", thread: "t2"}, conversation: {character: "Ada", thread_id: "t2"}})""")
    assert page.evaluate(LAST)["hidden"] is True


def test_learns_conversation_shows_no_last_row(page):
    from test_plus_learn_chat_page import ask, serve_learn
    from test_plus_learn_page import SMALL, serve_guide

    serve_guide(page, SMALL)
    serve_learn(page)
    show(page, {"j1": done()})
    assert page.evaluate(LAST)["hidden"] is False
    ask(page)
    assert page.evaluate("$('.learnbar').hidden") is False
    assert page.evaluate(LAST)["hidden"] is True
