"""Pictures are fetched for what is on screen, and full screen for what is around it
(docs/28 §128).

2026-12-29: "I just tried to open an image in a previous thread. It takes about 4 seconds!"
A thread that was opened asked for every picture attached in it whole, and the one tapped
waited for all of them. "we should load about the content the user is currently viewing up to
a limit of 5 times what's on screen"; "load the next, and the previous, and continue to do that
up to ten. Only keep ten in memory"; "only one video can load at a time, all other videos are
treated as thumbnails"; "a spinning loading indicator ... As well as a percentage".

The page's own store asks here, of a server that answers when it is told to.
"""
from __future__ import annotations

import pytest

from test_plus_page import ROOT, browser, job, page, reply_with, settle  # noqa: F401
from test_plus_versions_page import CLIP, OUT, VIEWER, run

STORE = (ROOT / "javascript" / "forge_assistant_store.js").read_text(encoding="utf-8")

# `asked`: every address in the order the browser was asked for it; `answer(address, part)`
# lets one through, or that share of it. `free`: everything is answered at once.
SERVER = """() => {
    const [own, plus] = window.keptStores;
    forgeAssistant.store = own; forgeAssistant.plusStore = plus;
    const P = forgeAssistant.Store.prototype;
    ['fetchPicture', 'picture', 'video', 'pictureShare', 'hurryPicture', 'letPictureGo', 'sweepPictures',
     'sweepPicturesLater'].forEach((name) => { fake[name] = P[name]; });
    fake.pictures = new Map(); fake.lettingGo = new Set(); fake.headers = () => ({});
    const drawn = new TextEncoder().encode('<svg xmlns="http://www.w3.org/2000/svg" width="300" height="400">'
        + '<rect width="300" height="400" fill="teal"/></svg>');
    window.asked = []; window.going = {}; window.aborted = []; window.free = false; window.least = {now: 0, most: 0};
    window.fetch = (address, options) => new Promise((resolve, reject) => {
        asked.push(address);
        least.now += 1; least.most = Math.max(least.most, least.now);
        let out; const over = () => { least.now -= 1; delete going[address]; };
        const body = new ReadableStream({start(it) { out = it; }});
        const bytes = new Uint8Array(1000).fill(32); bytes.set(drawn);
        going[address] = {soon: options.priority, part(share) { out.enqueue(bytes.slice(0, share * 1000)); },
            end(from) { out.enqueue(bytes.slice((from || 0) * 1000)); out.close(); over(); },
            fail() { over(); out.error(new Error('gone')); }};
        if (options.signal) options.signal.addEventListener('abort', () => {
            if (!going[address]) return;
            aborted.push(address); over(); try { out.error(new Error('aborted')); } catch (e) {} reject(new Error('aborted')); });
        const type = address.indexOf('/output/v') !== -1 && address.indexOf('small') === -1 ? 'video/webm' : 'image/svg+xml';
        resolve(new Response(body, {headers: Object.assign({'content-type': type},
            window.noLength ? {} : {'content-length': '1000'})}));
        if (window.free) going[address].end();
    });
}"""

SHELL = "$('.stage > .loading')"
FULL = f"{VIEWER}.shadowRoot.querySelector('.loading')"


@pytest.fixture()
def room(page):
    page.evaluate("window.keptStores = [forgeAssistant.store, forgeAssistant.plusStore]")
    page.add_script_tag(content=STORE)
    page.evaluate(SERVER)
    return page


def ask(page, words):
    page.evaluate(words)
    settle(page, 30)
    return page.evaluate("asked")


# -- the line ------------------------------------------------------------------- #

def test_three_at_a_time_the_last_asked_for_first(room):
    assert ask(room, "() => { ['a','b','c','d','e'].forEach((one) => fake.picture('/' + one)); }") == ["/e", "/d", "/c"]
    assert ask(room, "going['/d'].end()") == ["/e", "/d", "/c", "/b"]
    room.evaluate("going['/e'].fail()")
    settle(room, 30)
    assert room.evaluate("asked").count("/a") == 1 and room.evaluate("least.most") == 3


def test_one_the_reader_waits_for_goes_at_once_and_holds_the_rest(room):
    ask(room, "() => { ['a','b','c','d'].forEach((one) => fake.picture('/' + one)); }")
    found = ask(room, "() => { window.waited = fake.fetchPicture('/now', true); }")
    assert found == ["/d", "/c", "/b", "/now"]
    assert room.evaluate("[going['/now'].soon, going['/d'].soon]") == ["high", "low"]
    assert ask(room, "() => { ['/d', '/c', '/b'].forEach((one) => going[one].end()); }")[-1] == "/now"
    assert ask(room, "going['/now'].end()")[-1] == "/a"
    assert room.evaluate("waited").startswith("blob:")


def test_one_in_line_is_hurried_and_one_for_later_waits_behind_the_rest(room):
    found = ask(room, """() => { ['a','b','c','d'].forEach((one) => fake.picture('/' + one));
        fake.fetchPicture('/later', false, {later: true}); }""")
    assert found == ["/d", "/c", "/b"]
    # What is only had in case is no part of what the page is waiting for.
    assert room.evaluate("forgeAssistant.picturesComing()") == {"asked": 4, "done": 0, "share": 0}
    assert ask(room, "going['/d'].end()")[-1] == "/a"
    assert ask(room, "fake.hurryPicture('/later')")[-1] == "/later"
    assert room.evaluate("forgeAssistant.picturesComing().asked") == 5


def test_how_much_is_here_is_said_and_nothing_once_all_of_it_is(room):
    ask(room, "() => { fake.picture('/a'); fake.picture('/b'); }")
    ask(room, "going['/a'].part(0.5)")
    assert room.evaluate("fake.pictureShare('/a')") == 0.5
    assert room.evaluate("forgeAssistant.picturesComing()") == {"asked": 2, "done": 0, "share": 0.25}
    ask(room, "going['/a'].end(0.5)")
    assert room.evaluate("forgeAssistant.picturesComing().share") == 0.5
    ask(room, "going['/b'].fail()")
    assert room.evaluate("[forgeAssistant.picturesComing(), fake.pictureShare('/a')]") == [None, None]


def test_one_whose_length_nobody_said_comes_all_the_same(room):
    room.evaluate("window.noLength = true")
    ask(room, "() => { window.got = fake.picture('/a'); }")
    assert room.evaluate("fake.pictureShare('/a')") is None
    room.evaluate("going['/a'].end()")
    assert room.evaluate("got").startswith("blob:")


def test_one_video_at_a_time_and_it_holds_no_picture_up(room):
    room.evaluate("""() => { window.let = []; fake.letPictureGo = (made) => window.let.push(made); }""")
    ask(room, "() => { fake.video('/v1').catch(() => 0); fake.video('/v1'); fake.picture('/a'); }")
    assert room.evaluate("asked") == ["/v1", "/a"]
    ask(room, "() => { window.two = fake.video('/v2'); }")
    assert room.evaluate("aborted") == ["/v1"]
    room.evaluate("going['/v2'].end()")
    made = room.evaluate("two")
    ask(room, "() => { fake.video('/v3'); }")
    assert room.evaluate("window.let") == [made] and room.evaluate("aborted") == ["/v1"]


# -- a thread ------------------------------------------------------------------- #

def long_thread(page, count=40):
    rows = []
    for n in range(count):
        rows.append({"index": 2 * n, "role": "user", "text": "Look.", "plus_picture": n + 1,
                     "attachment": {"url": f"/pic/{n}", "available": True, "name": f"@image.{n + 1}"}})
        rows.append({"index": 2 * n + 1, "role": "assistant", "text": "I see."})
    page.evaluate("openPlus()")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": {}}, rows])
    settle(page, 200)


def to_the_top(page):
    # The reader's own wheel: a scroll a script makes is put back while the room is docked.
    box = page.evaluate("(() => { const r = $('.transcript').getBoundingClientRect(); return [r.left + 60, r.top + 200]; })()")
    page.mouse.move(*box)
    for _ in range(12):
        page.mouse.wheel(0, -30000)
        settle(page, 60)
        if page.evaluate("$('.transcript').scrollTop") < 5:
            break
    settle(page, 250)


def test_a_thread_opened_asks_for_what_is_near_its_end_in_small_copies(room):
    room.evaluate("window.free = true")
    long_thread(room)
    asked = room.evaluate("asked")
    assert asked and all(one.endswith("?small=1") for one in asked), "never a whole picture for a bubble"
    numbers = [int(one.split("/")[2].split("?")[0]) for one in asked]
    # Five times what is on screen at most: two views either side of it, the last here.
    view = room.evaluate("$('.transcript').clientHeight / $('.bubble .picture').closest('.bubble').offsetHeight")
    assert numbers[0] >= 38 and min(numbers) >= 40 - 3 * view - 3, numbers
    assert len(numbers) == len(set(numbers))
    to_the_top(room)
    assert "/pic/0?small=1" in room.evaluate("asked") and "/pic/20?small=1" not in room.evaluate("asked")


def test_a_reply_far_up_asks_for_no_picture_of_its_row(room):
    room.evaluate("window.free = true")
    rows = reply_with('<macro name="krea.cat">A cat</macro><macro name="krea.cat">A dog</macro>', ["j1", "j5"])
    rows += [{"index": n, "role": "user" if n % 2 == 0 else "assistant", "text": "Word.\n\n" * 12}
             for n in range(2, 40)]
    room.evaluate("openPlus()")
    room.evaluate("([plus, rows]) => setPlus(plus, rows)",
                  [{"on": True, "jobs": {"j1": run("j1", 1), "j5": run("j5", 2, call="j5")}}, rows])
    settle(room, 250)
    assert room.evaluate("$('.transcript').scrollTop") > 3000
    assert [one for one in room.evaluate("asked") if "small" in one] == []
    to_the_top(room)
    assert len([one for one in room.evaluate("asked") if "small" in one]) == 2


def test_a_ring_and_a_percentage_at_the_top_left_while_they_come(room):
    long_thread(room, 4)
    room.wait_for_function(f"{SHELL} && !{SHELL}.hidden")
    assert room.evaluate(f"{SHELL}.textContent") == "0%"
    at = room.evaluate(f"""() => {{ const r = {SHELL}.getBoundingClientRect(), s = $('.stage').getBoundingClientRect();
        return [r.left - s.left, r.top - s.top]; }}""")
    assert 0 < at[0] < 30 and 0 < at[1] < 40
    room.evaluate("Object.values(going).forEach((one) => one.end())")
    room.wait_for_function(f"parseInt({SHELL}.textContent) >= 25 || {SHELL}.hidden")
    room.evaluate("() => { window.free = true; Object.values(going).forEach((one) => one.end()); }")
    room.wait_for_function(f"{SHELL}.hidden")


# -- full screen ---------------------------------------------------------------- #

def row_of(page, count=16, video=None):
    """A reply of `count` pictures; full screen opened on `page`'s choice of them."""
    jobs, ids = {}, []
    for n in range(1, count + 1):
        one = f"v{n}" if n == video or n == count else f"j{n}"
        ids.append(one)
        jobs[one] = run(one, n, call=one)
        if one[0] == "v":
            jobs[one].update(kind="video", macro="ltx.move")
            jobs[one]["outputs"][0].update(kind="video", type="webm")
    page.evaluate("window.free = true")
    page.evaluate("openPlus()")
    page.evaluate("forgeAssistant.plus.setGalleryHeight(64)")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": jobs}, reply_with(
        '<macro name="krea.cat">A cat</macro>' * count, ids)])
    settle(page, 300)
    page.evaluate("() => { window.free = false; asked.length = 0; }")


def opened(page, one):
    page.evaluate("(id) => $(`.strip-item[data-run='${id}']`).scrollIntoView({block: 'center', inline: 'center'})", one)
    settle(page, 80)
    spot = page.evaluate("""(id) => { const r = $(`.strip-item[data-run='${id}']`).getBoundingClientRect();
        return [r.left + r.width / 2, r.top + r.height / 2]; }""", one)
    page.evaluate("asked.length = 0")
    page.mouse.dblclick(*spot)
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 40)


def views(page):
    return [one.split("/output/")[1].split("/")[0] for one in page.evaluate("asked") if one.endswith("view=1")]


def test_the_one_opened_first_then_the_next_and_the_one_before_out_to_five(room):
    row_of(room)
    opened(room, "j8")
    assert views(room) == ["j8"], "nothing else until the one opened is here"
    expected = ["j8", "j9", "j7", "j10", "j6", "j11", "j5", "j12", "j4", "j13", "j3"]
    for n in range(1, len(expected)):
        room.evaluate("Object.keys(going).filter((one) => /view/.test(one)).forEach((one) => going[one].end())")
        settle(room, 30)
        assert views(room) == expected[:n + 1]
    room.evaluate("Object.keys(going).filter((one) => /view/.test(one)).forEach((one) => going[one].end())")
    settle(room, 60)
    assert views(room) == expected, "five each way and no more"


def test_only_the_ones_around_it_are_kept(room):
    room.evaluate("""() => { window.let = 0; const own = fake.letPictureGo;
        fake.letPictureGo = function (made) { window.let += 1; return own.call(fake, made); }; }""")
    row_of(room)
    room.evaluate("window.free = true")
    opened(room, "j8")
    settle(room, 150)
    before = room.evaluate("window.let")
    assert len(views(room)) == 11
    room.keyboard.press("ArrowRight")
    settle(room, 150)
    # One more on that side, and the farthest on the other let go.
    assert views(room)[11:] == ["j14"] and room.evaluate("window.let") == before + 1
    # Which is asked for again once it is among them, and nothing else is.
    room.keyboard.press("ArrowLeft")
    settle(room, 150)
    assert views(room)[12:] == ["j3"]


def test_moving_on_starts_again_from_there(room):
    row_of(room)
    opened(room, "j8")
    room.keyboard.press("ArrowRight")
    settle(room, 40)
    assert views(room) == ["j8", "j9"], "the one moved to at once, though the first is not here"
    room.evaluate("Object.keys(going).filter((one) => /j9.*view/.test(one)).forEach((one) => going[one].end())")
    settle(room, 40)
    assert views(room) == ["j8", "j9", "j10"]


def test_the_one_moved_to_is_not_kept_waiting_by_the_ones_around_the_last(room):
    row_of(room)
    opened(room, "j8")
    room.evaluate("Object.keys(going).filter((one) => /view/.test(one)).forEach((one) => going[one].end())")
    settle(room, 40)
    room.keyboard.press("ArrowRight")
    room.keyboard.press("ArrowRight")
    settle(room, 40)
    assert views(room) == ["j8", "j9", "j10"]
    room.evaluate("Object.keys(going).filter((one) => /j9.*view/.test(one)).forEach((one) => going[one].end())")
    settle(room, 40)
    assert views(room) == ["j8", "j9", "j10"], "nothing more while the one on screen is coming"


def test_your_own_picture_opens_on_its_small_copy_and_then_the_lighter_one(room):
    long_thread(room, 2)
    room.evaluate("Object.keys(going).forEach((one) => going[one].end())")
    settle(room, 80)
    spot = room.evaluate("""() => { const all = $$('.bubble .picture');
        const r = all[all.length - 1].getBoundingClientRect(); return [r.left + 60, r.top + 60]; }""")
    room.evaluate("asked.length = 0")
    # Asked for as the first tap lands, before anybody knows there is a second.
    room.mouse.move(*spot)
    room.mouse.down()
    assert room.evaluate("asked") == ["/pic/1?view=1"]
    room.mouse.up()
    room.mouse.down()
    room.mouse.up()
    room.wait_for_function(f"!!{VIEWER}")
    small = room.evaluate(f"{VIEWER}.shadowRoot.querySelector('.media').src")
    assert small.startswith("blob:") and room.evaluate("asked") == ["/pic/1?view=1"]
    room.evaluate("going['/pic/1?view=1'].end()")
    room.wait_for_function(f"{VIEWER}.shadowRoot.querySelector('.media').src !== '{small}'")


def test_full_screen_says_how_much_of_the_picture_is_here(room):
    row_of(room, 4)
    opened(room, "j2")
    room.wait_for_function(f"!{FULL}.hidden && {FULL}.textContent === '0%'")
    room.evaluate("going[asked.find((one) => /j2.*view/.test(one))].part(0.4)")
    room.wait_for_function(f"{FULL}.textContent === '40%'")
    assert not room.evaluate(f"{FULL}.classList.contains('quiet')")
    box = room.evaluate(f"(() => {{ const r = {FULL}.getBoundingClientRect(); return [r.left, r.top]; }})()")
    assert box[0] < 30 and box[1] < 30
    room.evaluate("going[asked.find((one) => /j2.*view/.test(one))].end(0.4)")
    # The ones around it, fainter: none of two yet.
    room.wait_for_function(f"{FULL}.classList.contains('quiet') && {FULL}.textContent === '0%'")
    room.evaluate("Object.keys(going).forEach((one) => going[one].end())")
    room.wait_for_function(f"{FULL}.textContent === '50%'")
    room.evaluate("Object.keys(going).forEach((one) => going[one].end())")
    room.wait_for_function(f"{FULL}.hidden")


def test_a_video_among_them_is_its_first_frame_until_it_is_moved_to(room):
    row_of(room, 6, video=3)
    opened(room, "j2")
    room.evaluate("window.free = true; Object.keys(going).forEach((one) => going[one].end())")
    settle(room, 150)
    assert not [one for one in room.evaluate("asked") if "/output/v" in one]
    room.evaluate("window.free = false")
    room.keyboard.press("ArrowRight")
    settle(room, 60)
    films = [one for one in room.evaluate("asked") if "/output/v" in one and "?" not in one]
    assert films == [OUT.format("v3")]
    assert room.evaluate(f"{VIEWER}.shadowRoot.querySelector('.media').poster").startswith("blob:")


def test_another_video_played_turns_the_first_back_into_its_first_frame(room):
    row_of(room, 3, video=2)
    for one in ("v2", "v3"):
        spot = room.evaluate("""(id) => { const r = $(`.strip-item[data-run='${id}']`).getBoundingClientRect();
            return [r.left + r.width / 2, r.top + r.height / 2]; }""", one)
        room.mouse.click(*spot)
        settle(room, 450)
        assert room.evaluate("$$('.strip-item video').length") == 1
    assert [OUT.format("v2")] == room.evaluate("aborted")
    assert room.evaluate("[!!$(\".strip-item[data-run='v2'] video\"), !!$(\".strip-item[data-run='v3'] video\")]") == [False, True]
    assert not room.evaluate("!!$(\".strip-item[data-run='v2'] [data-playing]\")")
