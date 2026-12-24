"""``@lora.compare`` in Conversation+'s room, drawn and pressed in Chromium: its @ list,
the compare in the reply, what a press sends, and Txt2Img's own Lora Viewer opened on a
macro's LoRAs in the conversation (docs/28).

2026-12-22, the user's words: "I should see a component that comes back in the sub
component of the reply that lets me choose which to keep and apply to my current run. So I
might want to keep all the LoRa of the first macro and 2 of the LoRa from a image that
contains a macro"; "bring over the Laura viewer from the text to image page. so I can
directly edit or add LoRa while still in the conversation+ mode"; and of the mock, "Yes,
build it like the mock".

The room's own page and stand-ins (test_plus_page), with the compare's script, the Lora
Viewer's and this extension's stylesheet; the server's answers are those
``mc_plus_compare`` gives (tests/test_plus_compare.py holds them).
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import pytest

from test_plus_page import FAKES, PAGE, SCRIPTS, browser, job, settle  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
JS = ROOT / "javascript"
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPj/HwADAgH/"
                       "kkn9rwAAAABJRU5ErkJggg==")
PICTURE = "/model-chain/conversation/v2/plus/loras/picture?name="
DARK = """:root, body { --background-fill-primary: #0b0b0b; --background-fill-secondary: #171717;
  --body-text-color: #e8e8e8; --body-text-color-subdued: #a0a0a0; --border-color-primary: #2e2e2e;
  --input-background-fill: #1b1b1b; --button-secondary-background-fill: #1b1b1b; --color-accent: #e8e8e8;
  --body-background-fill: #0b0b0b; }
body { background: #0b0b0b; color: #e8e8e8; }
#mc-plus-room { width: 100%; height: 100vh; }"""


def lora(name, a=None, b=None, words=()):
    return {"name": name, "file": name + ".safetensors", "a": a, "b": b, "words": list(words),
            "url": PICTURE + name + ".safetensors"}


ROWS = [lora("moss_base_8step_dmd2", 1.0, 1.0), lora("detail_booster", 0.5, 0.8, ["crisp detail"]),
        lora("film_portrait", 0.7, None, ["film photo", "soft light"]), lora("neon_city", None, 0.65, ["neon glow"]),
        lora("wet_street", None, 0.4), lora("wide_lens", None, 0.55, ["wide angle"])]
COMPARE = {"id": "c0123456789ab", "family": "moss", "label": "MOSS-Image", "rows": ROWS, "chosen": None,
           "a": {"kind": "macro", "word": "@moss.photo", "macro": "moss.photo", "macro_id": "m1", "what": "New image",
                 "url": ""},
           "b": {"kind": "picture", "word": "@image.7", "macro": "moss.city", "macro_id": "m2",
                 "what": "By @moss.city", "url": "/model-chain/conversation/v2/plus/output/j7/1?small=1"},
           "targets": [{"macro_id": "m1", "macro": "moss.photo", "side": "a", "temporary": False,
                        "word": "@moss.photo", "runs": True},
                       {"macro_id": "m2", "macro": "moss.city", "side": "b", "temporary": False,
                        "word": "@moss.city", "runs": True}]}
ASKED = "@lora.compare @moss.photo @image.7 what should I keep?"
SAYS = "They share the speed LoRA. Yours adds the film look."
FITS = [{"name": name, "tag": name, "file": name + ".safetensors", "url": PICTURE + name}
        for name in ("film_portrait", "grain", "neon_city", "night_glow")]
OFFERED = {"ok": True, "with": "@moss.photo", "label": "MOSS-Image", "full": False, "attached": 0, "items": [
    {"name": "moss.ref", "kind": "macro", "family": "moss", "url": "", "detail": "MOSS Ref, 2 LoRAs"},
    {"name": "moss.city", "kind": "macro", "family": "moss", "url": "", "detail": "New image, 5 LoRAs"},
    {"name": "image.7", "kind": "picture", "family": "moss", "url": "/model-chain/x/7?small=1",
     "detail": "By @moss.city, 5 LoRAs"}]}

SERVE = """([offered, fits]) => {
    const serve = window.serve;
    window.fits = fits;
    window.serve = (method, path, body) => {
        if (method === 'POST' && path === '/plus/loras/compare') return window.answers.offered || offered;
        if (method === 'POST' && path === '/plus/loras/macro') return window.answers.macro || {
            ok: true, macro: 'moss.photo', macro_id: 'm1', family: 'moss', label: 'MOSS-Image', temporary: false,
            chosen: true, runs: true, default: 0.5, fits,
            loras: [{name: 'moss_base_8step_dmd2', file: 'moss_base_8step_dmd2.safetensors', weight: 1, from: 'macro', words: []},
                    {name: 'film_portrait', file: 'film_portrait.safetensors', weight: 0.7, from: 'macro', words: []},
                    {name: 'neon_city', file: 'neon_city.safetensors', weight: 0.65, from: 'added', words: []}]};
        if (method === 'POST' && path === '/plus/loras/use') {
            const answer = window.answers.use;
            return typeof answer === 'function' ? answer(body) : answer || {ok: true, ran: !!body.run,
                said: 'done', macro: 'moss.photo'};
        }
        return serve(method, path, body);
    };
    // What a press sent, in order.
    window.used = () => requests('POST', '/plus/loras/use').map((one) => one[3]);
    window.cmp = (selector) => $('.compare ' + selector);
    window.cmps = (selector) => $$('.compare ' + selector);
    // A row of the compare by its LoRA's name, as the reader sees it.
    window.rowOf = (name) => cmps('.cmp-row').find((row) => (row.querySelector('.cmp-lora-name') || {}).textContent === name);
    window.kept = () => cmps('.cmp-row.kept .cmp-lora-name').map((node) => node.textContent);
}"""


def messages(compare=COMPARE, text=SAYS, ids=()):
    return [{"index": 0, "role": "user", "text": ASKED, "lora_compare": copy.deepcopy(compare)},
            {"index": 1, "role": "assistant", "text": text, "plus_jobs": list(ids)}]


def opened(browser, width=412, height=1010, css=DARK, before=""):
    page = browser.new_page(viewport={"width": width, "height": height})
    details = {"loras": [{"name": row["name"], "found": True, "picture": "/pictures/" + row["name"] + ".png",
                          "triggers": row["words"], "title": "", "card": ""} for row in ROWS]
               + [{"name": "grain", "found": True, "picture": "", "triggers": ["grainy"], "title": "", "weight": 0.35}]}

    def answer(route):
        url = route.request.url
        if "/plus/loras/picture" in url or "/pictures/" in url:
            route.fulfill(body=PNG, content_type="image/png")
        elif "/lora-viewer/details" in url:
            wanted = url.split("?", 1)[1]
            found = [one for one in details["loras"] if "name=" + one["name"] in wanted.split("&")]
            route.fulfill(body=json.dumps({"loras": found}), content_type="application/json")
        else:
            route.fulfill(body=PAGE, content_type="text/html")

    page.route("http://plus.test/**", answer)
    page.goto("http://plus.test/")
    page.add_style_tag(content=(ROOT / "style.css").read_text(encoding="utf-8"))
    page.add_style_tag(content=css)
    scripts = [JS / "model_chain_lora_viewer.js", JS / "forge_assistant_compare.js"] + SCRIPTS
    for script in scripts:
        page.add_script_tag(content=script.read_text(encoding="utf-8"))
    page.add_script_tag(content=FAKES)
    page.evaluate(SERVE, [OFFERED, FITS])
    if before:
        page.evaluate(before)
    page.evaluate("openPlus()")
    return page


@pytest.fixture()
def room(browser):
    page = opened(browser)
    page.evaluate("(rows) => setPlus({on: true, jobs: {}, loras: {macro: 'moss.photo', macro_id: 'm1', "
                  "count: 3, chosen: false}}, rows)", messages())
    settle(page, 200)
    yield page
    page.close()


def typed(page, text, wait=250):
    box = page.locator("#mc-plus-room .input")
    box.click()
    box.press("Control+a")
    box.press("Backspace")
    box.type(text)
    settle(page, wait)
    return box


def listed(page):
    return page.evaluate("$$('.atlist .at-row .at-name').map((node) => node.textContent)")


def chosen(state="now", macro_id="m1", picks=None):
    found = copy.deepcopy(COMPARE)
    picks = picks if picks is not None else [("moss_base_8step_dmd2", 1.0, "a"), ("film_portrait", 0.7, "a"),
                                             ("neon_city", 0.65, "b"), ("grain", 0.35, "")]
    found["chosen"] = {"macro_id": macro_id, "state": state, "picks": [
        {"name": name, "file": name + ".safetensors", "weight": weight, "from": side} for name, weight, side in picks]}
    return found


def redraw(page, compare=COMPARE, plus=None, **more):
    page.evaluate("([plus, rows]) => setPlus(Object.assign({on: true, jobs: {}}, plus), rows)",
                  [plus or {}, messages(compare, **more)])
    settle(page, 120)


def press(page, script, wait=120):
    page.evaluate(script)
    settle(page, wait)


# -- asking for one -------------------------------------------------------------------- #

def test_the_word_is_in_the_list_and_what_follows_it_is_what_shares_a_model(room):
    typed(room, "@lora")
    assert listed(room) == ["@lora.compare"]
    room.keyboard.press("Enter")
    box = typed(room, "@lora.compare @moss.photo @")
    # Newest nearest the box, under what they are compared with.
    assert listed(room) == ["@moss.ref", "@moss.city", "@image.7"]
    assert room.evaluate("$$('.atlist .at-title span').map((n) => n.textContent)") == [
        "Compare @moss.photo with…", "MOSS-Image only"]
    assert room.evaluate("$$('.atlist .at-detail').map((n) => n.textContent)")[2] == "By @moss.city, 5 LoRAs"
    assert room.evaluate("$('.atlist [aria-selected=\"true\"] .at-name').textContent") == "@image.7"
    # Asked with what the message names, the word being typed left out.
    asked = room.evaluate("requests('POST', '/plus/loras/compare').pop()[3]")
    assert asked == {"character": "Ada", "thread": "t1", "text": "@lora.compare @moss.photo", "tokens": [],
                     "held": []}
    room.keyboard.press("Enter")
    assert box.input_value() == "@lora.compare @moss.photo @image.7 "


def test_a_letter_narrows_it_and_another_tools_word_is_still_offered(room):
    typed(room, "@lora.compare @moss.photo @mo")
    assert listed(room) == ["@moss.ref", "@moss.city"]
    typed(room, "@lora.compare @moss.photo @obj")
    assert "@object." in listed(room)


def test_the_conversations_own_list_of_pictures_stands_aside_for_it(room):
    room.evaluate("window.mcMedia = {query: (text, caret) => /@image\\S*$/.test(text.slice(0, caret)), "
                  "attach: () => null}")
    typed(room, "look at @image")
    assert listed(room) == []
    typed(room, "@lora.compare @moss.photo @image")
    assert listed(room) == ["@image.7"]


def test_the_other_list_is_told_to_stay_shut_while_one_is_written(browser):
    # mc_media.js opens its own list of pictures unless the box it is on says to be quiet.
    page = opened(browser, before="""window.mcMedia = {query: () => null, attach: (input, options) => {
        window.quiet = options.quiet; return null; }}""")
    try:
        page.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", messages())
        settle(page, 150)
        typed(page, "look at that")
        assert page.evaluate("window.quiet()") is False
        typed(page, "@lora.compare @moss.photo")
        assert page.evaluate("window.quiet()") is True
    finally:
        page.close()


def test_the_row_the_keys_are_on_is_in_view_under_the_title(room):
    many = dict(OFFERED, items=[{"name": f"moss.m{at:02}", "kind": "macro", "family": "moss", "url": "",
                                 "detail": "New image, 1 LoRA"} for at in range(40)])
    room.evaluate("(offered) => { window.answers.offered = offered; }", many)
    typed(room, "@lora.compare @moss.photo @")
    inside = """() => { const list = $('.atlist').getBoundingClientRect();
        const row = $('.atlist [aria-selected="true"]').getBoundingClientRect();
        return row.top >= list.top - 1 && row.bottom <= list.bottom + 1; }"""
    assert room.evaluate(inside)
    for _step in range(25):
        room.keyboard.press("ArrowUp")
        assert room.evaluate(inside)


def test_nothing_is_asked_for_the_word_itself_and_a_late_answer_is_not_shown(room):
    typed(room, "@lora.compare")
    assert room.evaluate("requests('POST', '/plus/loras/compare').length") == 0
    # Two asked, the first answering last: the list is the second's.
    room.evaluate("""(offered) => { window.held = []; const own = fake.request;
        fake.request = (path, options) => path !== '/plus/loras/compare' ? own.call(fake, path, options)
            : new Promise((resolve) => held.push((name) => resolve(Object.assign({}, offered,
                {items: [{name, kind: 'macro', detail: '', url: ''}]})))); }""", OFFERED)
    typed(room, "@lora.compare @", 60)
    typed(room, "@lora.compare @moss.photo @", 60)
    room.evaluate("held.pop()('moss.second')")
    settle(room, 60)
    room.evaluate("held.splice(0).forEach((answer) => answer('moss.first'))")
    settle(room, 120)
    assert listed(room) == ["@moss.second"]


def test_two_named_there_is_nothing_more_to_offer(room):
    room.evaluate("(offered) => { window.answers.offered = Object.assign({}, offered, {full: true}); }", OFFERED)
    typed(room, "@lora.compare @moss.photo @image.7 @")
    assert listed(room) == []


def test_nothing_of_its_model_and_a_list_that_cannot_be_read_are_said(room):
    room.evaluate("(offered) => { window.answers.offered = Object.assign({}, offered, {items: []}); }", OFFERED)
    typed(room, "@lora.compare @moss.photo @")
    assert listed(room) == ["Nothing else here is MOSS-Image."]
    room.evaluate("window.answers.offered = new Error('What can be compared could not be listed.')")
    typed(room, "@lora.compare @moss.city @")
    assert listed(room) == ["What can be compared could not be listed."]


# -- the compare in the reply ------------------------------------------------------------ #

def test_the_reply_holds_both_sides_with_all_of_the_first_kept(room):
    assert room.evaluate("""() => ({
        inReply: !!$('.bubble.reply > .jobs > .compare'), asked: !!$('.bubble.mine .compare'),
        title: cmp('.cmp-title').textContent, model: cmp('.cmp-head .cmp-quiet').textContent,
        sides: cmps('.cmp-side').map((n) => [n.querySelector('.cmp-side-name').textContent,
            n.querySelector('.cmp-quiet').textContent, n.querySelector('.cmp-side-all').textContent,
            n.getAttribute('aria-pressed')]),
        groups: cmps('.cmp-group').map((n) => n.textContent),
        kept: kept(), total: cmp('.cmp-total').textContent,
        goal: cmps('.cmp-pill').map((n) => [n.textContent, n.getAttribute('aria-pressed')])})""") == {
        "inReply": True, "asked": False, "title": "LoRA compare", "model": "MOSS-Image",
        "sides": [["@moss.photo", "New image", "All 3 kept", "true"],
                  ["@image.7", "By @moss.city", "Keep all 5", "false"]],
        "groups": ["In both", "Only in A", "Only in B"],
        "kept": ["moss_base_8step_dmd2", "detail_booster", "film_portrait"], "total": "Keep 3 LoRAs3 from A, 0 from B",
        "goal": [["@moss.photo", "true"], ["@moss.city", "false"]]}


def test_a_strength_pressed_keeps_it_and_pressed_again_leaves_it_out(room):
    press(room, "rowOf('neon_city').querySelector('.cmp-chip').click()")
    press(room, "rowOf('detail_booster').querySelectorAll('.cmp-chip')[1].click()")
    press(room, "rowOf('film_portrait').querySelector('.cmp-chip').click()")
    assert room.evaluate("kept()") == ["moss_base_8step_dmd2", "detail_booster", "neon_city"]
    assert room.evaluate("cmp('.cmp-total').textContent") == "Keep 3 LoRAs1 from A, 2 from B"
    assert room.evaluate("rowOf('detail_booster').querySelector('.cmp-lora-said').textContent") == "Kept from B"
    assert room.evaluate("rowOf('film_portrait').querySelector('.cmp-lora-said').textContent") == "Left out"


def test_keep_all_adds_what_is_missing_and_then_lets_its_own_go(room):
    second = "cmps('.cmp-side')[1].click()"
    press(room, second)
    # What was kept from A stays as A has it.
    assert room.evaluate("cmp('.cmp-total').textContent") == "Keep 6 LoRAs3 from A, 3 from B"
    assert room.evaluate("cmps('.cmp-side')[1].querySelector('.cmp-side-all').textContent") == "All 5 kept"
    press(room, second)
    assert room.evaluate("cmp('.cmp-total').textContent") == "Keep 3 LoRAs3 from A, 0 from B"
    press(room, "cmps('.cmp-side')[0].click()")
    assert room.evaluate("kept()") == [] and room.evaluate("cmp('.cmp-total strong').textContent") == "Keep no LoRAs"


def test_a_row_opens_to_a_slider_that_keeps_it_at_your_own(room):
    assert room.evaluate("getComputedStyle(rowOf('neon_city').querySelector('.cmp-slide')).display") == "none"
    press(room, "rowOf('neon_city').querySelector('.cmp-lora').click()")
    assert room.evaluate("getComputedStyle(rowOf('neon_city').querySelector('.cmp-slide')).display") == "flex"
    assert room.evaluate("rowOf('neon_city').querySelector('.cmp-value').value") == "off"
    found = room.evaluate("""() => { const row = rowOf('neon_city'); const range = row.querySelector('.cmp-range');
        range.value = '0.3'; range.dispatchEvent(new Event('input'));
        row.querySelectorAll('.cmp-step')[1].click();
        return [range === rowOf('neon_city').querySelector('.cmp-range'), range.value,
                row.querySelector('.cmp-value').value, row.querySelector('.cmp-lora-said').textContent,
                row.querySelector('.cmp-chip').getAttribute('aria-pressed')]; }""")
    assert found == [True, "0.35", "0.35", "Kept at your 0.35", "true"]
    box = room.locator("#mc-plus-room .cmp-row.open .cmp-value")
    box.fill("-6,5")
    box.press("Enter")
    assert box.input_value() == "-6.50"
    box.fill("nonsense")
    box.press("Enter")
    assert box.input_value() == "-6.50"
    box.fill("99")
    box.press("Enter")
    assert box.input_value() == "10.00"
    # Forge's keys are not for a strength being typed: Ctrl+Enter would press Generate.
    room.evaluate("window.heard = []; document.addEventListener('keydown', (e) => heard.push(e.key))")
    box.press("Control+Enter")
    assert "Enter" not in room.evaluate("heard")
    # The strength it has on its side is one press away.
    press(room, "rowOf('neon_city').querySelector('.cmp-chip').click()")
    assert box.input_value() == "0.65"
    # One both sides have stays the side's it was kept from.
    room.evaluate("""() => { const row = rowOf('detail_booster'); row.querySelector('.cmp-chip.b').click();
        row.querySelectorAll('.cmp-step')[0].click(); }""")
    assert room.evaluate("rowOf('detail_booster').querySelector('.cmp-lora-said').textContent") == "Kept at your 0.75"
    assert room.evaluate("cmp('.cmp-total').textContent") == "Keep 4 LoRAs2 from A, 2 from B"


def test_on_a_wide_screen_every_slider_is_beside_its_name(browser):
    page = opened(browser, 1000, 1000)
    try:
        redraw(page)
        found = page.evaluate("""() => { const row = rowOf('neon_city');
            const at = (one) => row.querySelector(one).getBoundingClientRect();
            return {shown: at('.cmp-range').width > 80, beside: at('.cmp-slide').left >= at('.cmp-chip').right,
                    line: Math.abs((at('.cmp-lora').top + at('.cmp-lora').bottom) - (at('.cmp-slide').top + at('.cmp-slide').bottom)) < 8,
                    heads: getComputedStyle(cmp('.cmp-heads')).display,
                    inside: cmps('*').every((node) => node.getBoundingClientRect().right <= $('.compare').getBoundingClientRect().right + 1)}; }""")
        assert found == {"shown": True, "beside": True, "line": True, "heads": "grid", "inside": True}
    finally:
        page.close()


@pytest.mark.parametrize("width", [320, 412])
def test_on_a_phone_nothing_of_it_runs_past_its_edge(browser, width):
    page = opened(browser, width)
    try:
        redraw(page)
        press(page, "rowOf('detail_booster').querySelector('.cmp-lora').click(); cmp('.cmp-more').click()")
        assert page.evaluate("cmps('*').filter((node) => node.getBoundingClientRect().right "
                             "> $('.compare').getBoundingClientRect().right + 1).length") == 0
        # Every one of its buttons is a finger's.
        assert page.evaluate("cmps('button').filter((node) => node.getClientRects().length && node.getBoundingClientRect().height < 40).length") == 0
    finally:
        page.close()


def test_what_is_being_chosen_stays_through_a_redraw_and_a_new_revision(room):
    press(room, "rowOf('neon_city').querySelector('.cmp-chip').click()")
    room.evaluate("window.was = $('.compare')")
    redraw(room, plus={"busy": True})
    assert room.evaluate("was === $('.compare')") and "neon_city" in room.evaluate("kept()")
    # The same compare, said otherwise by the server: a target can run now.
    other = copy.deepcopy(COMPARE)
    other["targets"][1]["runs"] = False
    redraw(room, other)
    assert "neon_city" in room.evaluate("kept()")


def test_a_message_that_asked_for_none_has_none(room):
    rows = messages()
    del rows[0]["lora_compare"]
    room.evaluate("(rows) => setPlus({on: true, jobs: {}}, rows)", rows)
    settle(room)
    assert not room.evaluate("!!$('.compare')") and not room.evaluate("!!$('.bubble.reply > .jobs')")
    assert not room.evaluate("!!$('.bubble[data-compare]')")


def test_it_is_above_the_card_of_what_it_ran_and_in_its_own_reply_alone(room):
    made = job(id="j9", macro="moss.photo", macro_id="m1", family="moss", thread_set=[], thread_loras=[])
    rows = messages(ids=["j9"]) + [{"index": 2, "role": "user", "text": "and now?"},
                                   {"index": 3, "role": "assistant", "text": "A cat."}]
    room.evaluate("([job, rows]) => setPlus({on: true, jobs: {j9: job}}, rows)", [made, rows])
    settle(room, 200)
    assert room.evaluate("$$('.compare').length") == 1 and room.evaluate("$$('.bubble[data-compare]').length") == 1
    assert room.evaluate("""() => { const places = [...$('.bubble[data-compare] > .jobs').children];
        return places.findIndex((n) => n.classList.contains('compare')) === 0 && places.length === 2; }""")
    # A choice of no LoRAs is said on the card it ran.
    assert room.evaluate("$('.job-loras-chosen').textContent") == "LoRAs chosen in this conversation: none"


# -- applying ----------------------------------------------------------------------------- #

def test_apply_and_run_sends_what_is_kept_and_folds_to_it(room):
    room.evaluate("(compare) => { window.answers.use = (body) => ({ok: true, ran: true, macro: 'moss.photo', "
                  "said: '@moss.photo uses 4 LoRAs in this conversation now.', compare, "
                  "job: {id: 'j9', state: 'queued', seq: 1, outputs: []}}); }", chosen())
    press(room, "rowOf('neon_city').querySelector('.cmp-chip').click()")
    press(room, "cmp('.cmp-run').click()", 200)
    (sent,) = room.evaluate("used()")
    assert sent == {"character": "Ada", "thread": "t1", "macro": "m1", "do": "apply", "run": True,
                    "compare": COMPARE["id"], "loras": [
                        {"name": "moss_base_8step_dmd2", "file": "moss_base_8step_dmd2.safetensors", "weight": 1,
                         "from": "a"},
                        {"name": "detail_booster", "file": "detail_booster.safetensors", "weight": 0.5, "from": "a"},
                        {"name": "film_portrait", "file": "film_portrait.safetensors", "weight": 0.7, "from": "a"},
                        {"name": "neon_city", "file": "neon_city.safetensors", "weight": 0.65, "from": "b"}]}
    # The snapshot asked for before the press is still the old one, and does not undo it.
    redraw(room)
    assert room.evaluate("cmp('.cmp-done').textContent") == "@moss.photo now uses 4 LoRAs"
    assert room.evaluate("cmps('.cmp-kept-one').map((n) => n.textContent)") == [
        "Amoss_base_8step_dmd21.00", "Afilm_portrait0.70", "Bneon_city0.65", "+grain0.35"]
    assert room.evaluate("cmps('.cmp-quiet').pop().textContent") == (
        "In this conversation, until you put its own back.")
    assert room.evaluate("$('.status').firstChild.textContent") == "@moss.photo uses 4 LoRAs in this conversation now."
    assert room.evaluate("calls.some((one) => one[0] === 'refresh')")
    # And one that says so is drawn as it says.
    redraw(room, chosen())
    redraw(room, chosen(state="before"))
    assert room.evaluate("cmp('.cmp-done').textContent") == "You chose 4 LoRAs for @moss.photo here"


def test_apply_alone_runs_nothing(room):
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Apply').click()")
    assert "run" not in room.evaluate("used()[0]") and room.evaluate("used()[0].do") == "apply"


def test_the_other_macro_can_be_the_one_that_changes(room):
    press(room, "cmps('.cmp-pill')[1].click()")
    press(room, "cmp('.cmp-run').click()")
    assert room.evaluate("used()[0].macro") == "m2"


def test_one_with_no_prompt_here_can_be_applied_and_not_run(room):
    other = copy.deepcopy(COMPARE)
    other["targets"][0]["runs"] = False
    redraw(room, other)
    assert room.evaluate("[cmp('.cmp-run').disabled, cmp('.cmp-run').title]") == [
        True, "It has nothing here to run again yet: Apply, then ask for a picture with it."]
    assert not room.evaluate("cmps('.cmp-act').find((n) => n.textContent === 'Apply').disabled")


def test_while_the_reply_is_written_it_is_there_and_not_run_yet(room):
    room.evaluate("""(rows) => { fake.view.operation = {id: 'op1', terminal: false, kind: 'send', index: 1,
        targetIndex: 1, text: 'They share', status: 'Writing…', expected: 'r1'}; setPlus({on: true, jobs: {}}, rows); }""",
                  messages()[:1])
    settle(room, 200)
    assert room.evaluate("[cmp('.cmp-run').disabled, cmp('.cmp-run').title]") == [
        True, "The reply is still being written."]
    room.evaluate("fake.view.operation = null")
    redraw(room)
    assert not room.evaluate("cmp('.cmp-run').disabled")


def test_a_refusal_is_said_in_amber_and_in_the_log_and_changes_nothing(room):
    room.evaluate("window.answers.use = new Error('Forge has no LoRA named \"x\".')")
    press(room, "cmp('.cmp-run').click()")
    assert room.evaluate("$('.status').firstChild.textContent") == 'Forge has no LoRA named "x".'
    assert room.evaluate("calls.filter((one) => one[0] === 'logged').map((one) => one[2])") == ["warn"]
    assert room.evaluate("kept().length") == 3 and not room.evaluate("cmp('.cmp-run').disabled")


def test_applied_and_not_run_is_said_in_amber(room):
    room.evaluate("(compare) => { window.answers.use = {ok: true, ran: false, compare, "
                  "said: 'Applied, and not run: a reply is being written.'}; }", chosen())
    press(room, "cmp('.cmp-run').click()")
    assert room.evaluate("calls.filter((one) => one[0] === 'logged').map((one) => one[1])") == [
        "Applied, and not run: a reply is being written."]
    assert room.evaluate("cmp('.cmp-done').textContent") == "@moss.photo now uses 4 LoRAs"


def test_change_opens_it_as_it_was_kept_and_put_its_own_back_opens_it_afresh(room):
    redraw(room, chosen())
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Change').click()")
    assert room.evaluate("cmp('.cmp-total').textContent") == "Keep 4 LoRAs2 from A, 1 from B, 1 added"
    assert room.evaluate("cmps('.cmp-group').pop().textContent") == "Added"
    room.evaluate("(compare) => { window.answers.use = {ok: true, ran: false, said: 'back', compare}; }", COMPARE)
    redraw(room, chosen())
    assert room.evaluate("!!cmp('.cmp-total')"), "being changed, it is not folded by the next snapshot"
    # Nor is what is being chosen taken back by one that says anything new.
    press(room, "rowOf('film_portrait').querySelector('.cmp-chip').click()")
    other = chosen()
    other["targets"][1]["runs"] = False
    redraw(room, other)
    assert room.evaluate("kept()") == ["moss_base_8step_dmd2", "neon_city", "grain"]
    room.evaluate("window.answers.use = undefined")
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Apply').click()")
    redraw(room, chosen(picks=[("film_portrait", 0.7, "a")]))
    assert room.evaluate("cmp('.cmp-done').textContent") == "@moss.photo now uses 1 LoRA"
    room.evaluate("(compare) => { window.answers.use = {ok: true, ran: false, said: 'back', compare}; }", COMPARE)
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Put its own back').click()")
    assert room.evaluate("used().pop().do") == "own" and room.evaluate("!!cmp('.cmp-total')")


def test_what_was_chosen_for_the_other_macro_says_so(room):
    redraw(room, chosen(macro_id="m2"))
    assert room.evaluate("cmp('.cmp-done').textContent") == "@moss.city now uses 4 LoRAs"
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Put its own back').click()")
    assert room.evaluate("used().pop().macro") == "m2"


def test_a_new_macro_saved_leaves_the_choosing_open_and_goes_once(room):
    redraw(room, chosen())
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Change').click()")
    press(room, "cmp('.cmp-more').click()")
    press(room, "cmps('.cmp-menu-item').pop().click()")
    # Enter pressed twice in its name's box.
    press(room, """(() => { const name = cmp('.cmp-name-input');
        for (let at = 0; at < 2; at += 1) name.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true})); })()""")
    assert room.evaluate("used().map((one) => one.do)") == ["new"]
    assert room.evaluate("!!cmp('.cmp-total')")


def test_an_earlier_choice_can_be_used_again(room):
    redraw(room, chosen(state="before"))
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Use them again').click()")
    sent = room.evaluate("used().pop()")
    assert sent["do"] == "apply" and [one["name"] for one in sent["loras"]] == [
        "moss_base_8step_dmd2", "film_portrait", "neon_city", "grain"]


def test_saved_into_the_macro_or_as_a_new_one(room):
    press(room, "cmp('.cmp-more').click()")
    assert room.evaluate("cmps('.cmp-menu-item').map((n) => n.textContent)") == [
        "Save into @moss.photo", "Save as a new macro…"]
    press(room, "cmps('.cmp-menu-item')[1].click()")
    name = room.locator("#mc-plus-room .cmp-name-input")
    assert room.evaluate("root().activeElement.className") == "cmp-name-input"
    name.type("moss.both")
    name.press("Enter")
    settle(room, 150)
    assert room.evaluate("[used()[0].do, used()[0].name]") == ["new", "moss.both"]
    # A new macro is beside the one it was made of: there is still something to choose.
    assert room.evaluate("!!cmp('.cmp-total')")
    press(room, "cmp('.cmp-more').click()")
    press(room, "cmps('.cmp-menu-item')[0].click()")
    assert room.evaluate("used()[1].do") == "save"


def test_a_name_that_is_taken_saved_again_replaces_that_macro(room):
    room.evaluate("""() => { const serve = window.serve; window.serve = (method, path, body) => {
        if (body && body.do === 'new' && !body.replace) return Object.assign(new Error('taken'), {code: 'taken'});
        return serve(method, path, body); }; }""")
    press(room, "cmp('.cmp-more').click()")
    press(room, "cmps('.cmp-menu-item')[1].click()")
    name = room.locator("#mc-plus-room .cmp-name-input")
    for text in ("moss.both", "moss.other"):
        name.fill(text)
        name.press("Enter")
        settle(room, 150)
    name.press("Enter")
    settle(room, 150)
    # Another name is asked about in its turn.
    assert room.evaluate("used().map((one) => [one.name, !!one.replace])") == [
        ["moss.both", False], ["moss.other", False], ["moss.other", True]]


def test_a_pictures_own_settings_are_the_conversations_alone(room):
    other = copy.deepcopy(COMPARE)
    other["targets"][1].update(temporary=True, word="@image.7's settings")
    redraw(room, other)
    press(room, "cmps('.cmp-pill')[1].click()")
    press(room, "cmp('.cmp-more').click()")
    assert room.evaluate("cmps('.cmp-menu-item').map((n) => n.textContent)") == ["Save as a new macro…"]


# -- the Lora Viewer, in the conversation ------------------------------------------------- #

VIEWER = "document.getElementById('mc-lora-viewer')"


def viewer_rows(page):
    return page.evaluate(VIEWER + " ? [..." + VIEWER + ".querySelectorAll('.mc-lv-row:not([data-removed])')].map((row) => "
                         "[row.querySelector('.mc-lv-name').textContent, row.querySelector('.mc-lv-weight').value, "
                         "row.querySelector('.mc-lv-box').textContent]) : []")


def test_add_another_opens_the_viewer_on_what_is_kept_and_done_brings_it_back(room):
    press(room, "rowOf('neon_city').querySelector('.cmp-chip').click()")
    press(room, "cmp('.cmp-add').click()", 250)
    assert viewer_rows(room) == [["moss_base_8step_dmd2", "1", "From A"], ["detail_booster", "0.5", "From A"],
                                 ["film_portrait", "0.7", "From A"], ["neon_city", "0.65", "From B"]]
    assert room.evaluate("[" + VIEWER + ".querySelector('.mc-lv-button-run').hidden, "
                         + VIEWER + ".querySelector('.mc-lv-button-apply').textContent]") == [True, "Done"]
    add = room.locator(".mc-lv-add-input")
    add.click()
    add.type("gr")
    settle(room, 250)
    assert room.evaluate("[...document.querySelectorAll('.mc-lv-option-name')].map((n) => n.textContent)") == ["grain"]
    add.press("Enter")
    settle(room, 250)
    room.evaluate("[...document.querySelectorAll('.mc-lv-row')][0].querySelector('.mc-lv-remove').click()")
    room.evaluate("(() => { const box = [...document.querySelectorAll('.mc-lv-row')][1].querySelector('.mc-lv-weight'); "
                  "box.focus(); box.value = '0.9'; box.dispatchEvent(new Event('input')); box.blur(); })()")
    room.click(".mc-lv-button-apply")
    settle(room)
    assert room.evaluate(VIEWER + ".hidden")
    # Nothing is sent until it is applied; the one added is a row of its own.
    assert room.evaluate("used()") == []
    assert room.evaluate("kept()") == ["detail_booster", "film_portrait", "neon_city", "grain"]
    assert room.evaluate("cmp('.cmp-total').textContent") == "Keep 4 LoRAs2 from A, 1 from B, 1 added"
    assert room.evaluate("rowOf('detail_booster').querySelector('.cmp-lora-said').textContent") == "Kept at your 0.90"
    press(room, "cmps('.cmp-act').find((n) => n.textContent === 'Apply').click()")
    assert room.evaluate("used()[0].loras.pop()") == {"name": "grain", "file": "grain.safetensors", "weight": 0.35,
                                                      "from": ""}


def with_card(page, **fields):
    made = job(id="j9", macro="moss.photo", macro_id="m1", family="moss", **fields)
    redraw(page, plus={"jobs": {"j9": made}, "loras": {"macro": "moss.photo", "macro_id": "m1", "count": 3,
                                                       "chosen": True}}, ids=["j9"])
    press(page, "$('.bubble.reply').click()", 200)


def test_a_cards_loras_open_in_the_viewer_and_run_that_card_again(room):
    with_card(room, thread_set=[{"name": "film_portrait", "file": "film_portrait.safetensors", "weight": 0.7}])
    assert room.evaluate("$('.job-loras').textContent") == (
        "LoRAs chosen in this conversation: film_portrait.safetensors 0.7")
    press(room, "$('.job-act-loras').click()", 300)
    assert viewer_rows(room) == [["moss_base_8step_dmd2", "1", "Macro"], ["film_portrait", "0.7", "Macro"],
                                 ["neon_city", "0.65", "Added"]]
    assert room.evaluate("""[document.querySelector('#mc-lora-viewer-title').textContent,
        document.querySelector('.mc-lv-count').textContent, document.querySelector('.mc-lv-source-text').textContent,
        document.querySelector('.mc-lv-add-input').placeholder]""") == [
        "Lora Viewer", "3 LoRAs", "@moss.photo in this conversation", "Add a MOSS-Image LoRA…"]
    # Its trigger words, to copy, as on Txt2Img.
    assert "neon glow" in room.evaluate("[...document.querySelectorAll('.mc-lv-pill-text')].map((n) => n.textContent)")
    room.evaluate("[...document.querySelectorAll('.mc-lv-row')][2].querySelector('.mc-lv-remove').click()")
    assert room.evaluate("[document.querySelector('.mc-lv-changed').textContent, "
                         "document.querySelector('.mc-lv-count').textContent]") == ["1 changed", "2 LoRAs"]
    room.click(".mc-lv-button-run")
    settle(room, 200)
    assert room.evaluate("used()[0]") == {
        "character": "Ada", "thread": "t1", "macro": "m1", "do": "apply", "run": True, "job": "j9",
        "loras": [{"name": "moss_base_8step_dmd2", "weight": 1}, {"name": "film_portrait", "weight": 0.7}]}
    assert room.evaluate(VIEWER + ".hidden")


def test_the_bar_says_how_many_and_opens_them(room):
    with_card(room)
    assert room.evaluate("[$('.bar-loras').textContent, $('.bar-loras').hidden, "
                         "$('.bar-loras').classList.contains('chosen')]") == ["LoRAs 3", False, True]
    press(room, "$('.bar-loras').click()", 300)
    assert len(viewer_rows(room)) == 3
    assert room.evaluate("requests('POST', '/plus/loras/macro').pop()[3].macro") == "m1"
    redraw(room)
    assert room.evaluate("$('.bar-loras').hidden")


def test_a_refusal_is_said_in_the_viewer_which_stays(room):
    with_card(room)
    press(room, "$('.job-act-loras').click()", 300)
    room.evaluate("window.answers.use = new Error('That macro is gone.')")
    room.click(".mc-lv-button-apply")
    settle(room, 150)
    assert not room.evaluate(VIEWER + ".hidden")
    assert room.evaluate("document.querySelector('.mc-lv-toast').textContent") == "That macro is gone."
    assert room.evaluate("calls.filter((one) => one[0] === 'logged')") == [
        ["logged", "That macro is gone.", "warn", "Lora Viewer"]]
    assert not room.evaluate("document.querySelector('.mc-lv-button-apply').disabled")


def test_the_viewers_menu_saves_and_puts_back(room):
    with_card(room)
    press(room, "$('.job-act-loras').click()", 300)
    room.click(".mc-lv-more-acts")
    assert room.evaluate("[...document.querySelectorAll('.mc-lv-menu-item')].map((n) => n.textContent)") == [
        "Save into @moss.photo", "Save as a new macro…", "Put its own back"]
    # Escape puts the menu away first, then the viewer, and reaches nothing else.
    room.evaluate("document.addEventListener('keydown', (event) => { if (event.key === 'Escape') calls.push(['forge']); })")
    room.keyboard.press("Escape")
    assert room.evaluate("[document.querySelector('.mc-lv-menu').hidden, " + VIEWER + ".hidden]") == [True, False]
    room.click(".mc-lv-more-acts")
    room.evaluate("document.querySelectorAll('.mc-lv-menu-item')[1].click()")
    room.keyboard.type("moss.mine")
    room.keyboard.press("Enter")
    settle(room, 150)
    assert room.evaluate("[used()[0].do, used()[0].name, used()[0].loras.length]") == ["new", "moss.mine", 3]
    press(room, "$('.job-act-loras').click()", 300)
    room.click(".mc-lv-more-acts")
    room.evaluate("document.querySelectorAll('.mc-lv-menu-item')[2].click()")
    settle(room, 150)
    assert room.evaluate("used()[1].do") == "own"
    press(room, "$('.job-act-loras').click()", 300)
    room.keyboard.press("Escape")
    assert room.evaluate(VIEWER + ".hidden")
    # Never Forge's, which stops a picture being made on Escape.
    assert not room.evaluate("calls.some((one) => one[0] === 'forge')")


def test_a_macro_with_its_own_loras_here_has_nothing_to_put_back(room):
    with_card(room)
    room.evaluate("""() => { window.answers.macro = {ok: true, macro: 'moss.photo', macro_id: 'm1', family: 'moss',
        label: 'MOSS-Image', temporary: false, chosen: false, runs: true, default: 0.5, fits, loras: []}; }""")
    press(room, "$('.job-act-loras').click()", 300)
    room.click(".mc-lv-more-acts")
    assert room.evaluate("[...document.querySelectorAll('.mc-lv-menu-item')].map((n) => n.textContent)") == [
        "Save into @moss.photo", "Save as a new macro…"]
    room.keyboard.press("Escape")
    room.keyboard.press("Escape")
    # A picture's settings are this conversation's: there is no macro to save them into.
    room.evaluate("window.answers.macro = Object.assign({}, window.answers.macro, {temporary: true})")
    press(room, "$('.job-act-loras').click()", 300)
    assert room.evaluate("document.querySelector('.mc-lv-source-text').textContent") == (
        "This picture's settings in this conversation")
    room.click(".mc-lv-more-acts")
    assert room.evaluate("[...document.querySelectorAll('.mc-lv-menu-item')].map((n) => n.textContent)") == [
        "Save as a new macro…"]


def test_it_leaves_the_assistants_panel_and_txt2imgs_prompt_alone(room):
    room.evaluate("""() => { window.overlays = [];
        document.addEventListener('minipaint:overlay', (event) => overlays.push(event.detail)); }""")
    with_card(room)
    press(room, "$('.job-act-loras').click()", 300)
    assert room.evaluate("overlays") == [{"name": "lora-viewer", "open": True, "modal": True, "sheet": True}]
    # Opened to look and change: the keyboard does not come up over half of it.
    assert room.evaluate("document.activeElement.id") == "mc-lora-viewer"
    assert room.evaluate("[document.querySelector('.mc-lv-button-cancel').hidden, "
                         "document.querySelector('.mc-lv-close').hidden]") == [True, False]
    room.click(".mc-lv-close")
    settle(room)
    assert room.evaluate(VIEWER + ".hidden") and room.evaluate("used()") == []


def test_a_wangp_card_and_one_still_running_have_no_loras_button(room):
    with_card(room, lane="wangp")
    assert room.evaluate("$$('.job-act-loras').length") == 0
    with_card(room, state="running", over=False, seq=9)
    assert room.evaluate("$$('.job-act-loras').length") == 0


# -- in the Forge Assistant's panel ----------------------------------------------------- #

from test_plus_cards_page import panel, view as panel_view  # noqa: E402,F401


def test_the_panels_reply_holds_it_too_and_a_press_on_it_is_not_a_tap_on_the_message(panel):
    shown = panel_view({"on": True, "jobs": {}, "busy": False}, text=SAYS, ids=())
    shown["conversation"]["messages"][0]["lora_compare"] = copy.deepcopy(COMPARE)
    panel.evaluate("(v) => draw(v)", shown)
    settle(panel, 300)
    panel.evaluate("""() => { const own = forgeAssistant.shell.store.request;
        forgeAssistant.shell.store.request = (path, options) => path === '/plus/loras/use'
            ? (calls.push(['request', 'POST', path, JSON.parse(options.body)]), Promise.resolve({ok: true, ran: false, said: 'done'}))
            : own(path, options);
        window.compare = () => reply().querySelector(':scope > .forge-assistant-plus').shadowRoot.querySelector('.compare'); }""")
    before = panel.evaluate("forgeAssistant.shell.revealed || ''")
    # Scrolled up by hand: a docked conversation goes back to its end on its own.
    middle = panel.evaluate("(() => { const box = document.querySelector('.forge-assistant-transcript')"
                            ".getBoundingClientRect(); return [box.left + 40, box.top + 60]; })()")
    panel.mouse.move(*middle)
    for _turn in range(12):
        if panel.evaluate("""() => { const chip = [...compare().querySelectorAll('.cmp-chip.b')].pop().getBoundingClientRect();
                const view = document.querySelector('.forge-assistant-transcript').getBoundingClientRect();
                return chip.top > view.top + 4 && chip.bottom < view.bottom - 4; }"""):
            break
        panel.mouse.wheel(0, -40)
        settle(panel, 80)
    settle(panel, 350)
    spot = panel.evaluate("""() => { const chip = [...compare().querySelectorAll('.cmp-chip.b')].pop();
        const box = chip.getBoundingClientRect(); return {x: box.left + box.width / 2, y: box.top + box.height / 2}; }""")
    panel.mouse.click(spot["x"], spot["y"])
    settle(panel, 200)
    assert panel.evaluate("compare().querySelector('.cmp-total').textContent") == "Keep 4 LoRAs3 from A, 1 from B"
    assert panel.evaluate("forgeAssistant.shell.revealed || ''") == before
    # Drawn with its own rules inside the bubble's own root, as wide as the bubble.
    assert panel.evaluate("""() => { const box = compare().getBoundingClientRect(); const bubble = reply().getBoundingClientRect();
        const view = reply().parentNode.getBoundingClientRect();
        return [box.right <= bubble.right + 1, bubble.width > view.width * 0.9,
                getComputedStyle(compare().querySelector('.cmp-sides')).display]; }""") == [True, True, "grid"]
    panel.evaluate("[...compare().querySelectorAll('.cmp-act')].find((n) => n.textContent === 'Apply').click()")
    settle(panel, 150)
    (sent,) = panel.evaluate("requests('POST', '/plus/loras/use').map((one) => one[3])")
    assert sent["macro"] == "m1" and len(sent["loras"]) == 4


def test_a_tap_beside_the_viewer_puts_the_viewer_away_and_not_the_panel_under_it(panel):
    assert panel.evaluate("forgeAssistant.shell.state.panelOpen") is True
    panel.evaluate("""() => { const scrim = document.createElement('div'); scrim.className = 'mc-lv-scrim';
        scrim.style.cssText = 'position: fixed; inset: 0; z-index: 2000;'; document.body.appendChild(scrim);
        window.tapped = 0; scrim.addEventListener('click', () => { tapped += 1; scrim.remove(); }); }""")
    panel.mouse.click(60, 400)
    settle(panel, 200)
    assert panel.evaluate("tapped") == 1, "the tap is the viewer's"
    assert panel.evaluate("forgeAssistant.shell.state.panelOpen") is True
    # With it gone, the same tap is outside the panel again.
    panel.mouse.click(60, 400)
    settle(panel, 300)
    assert panel.evaluate("forgeAssistant.shell.state.panelOpen") is False
