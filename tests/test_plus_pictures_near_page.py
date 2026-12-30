"""Pictures are fetched for what is on screen, and full screen for what is around it
(docs/28 §128).

2026-12-29: "I just tried to open an image in a previous thread. It takes about 4 seconds!"
A thread that was opened asked for every picture attached in it whole, and the one tapped
waited for all of them. "we should load about the content the user is currently viewing up to
a limit of 5 times what's on screen"; "load the next, and the previous"; "only one video can load at a time, all other videos are
treated as thumbnails"; "a spinning loading indicator ... As well as a percentage".

The same evening, on that build: "it all took about 5 seconds each to open". Full screen's
copies are had before they are asked for, the nearest to the reader first and outward, up to
500 megabytes ("Instead of capping at 50, let's cap it at 500 megabytes"; "Whatever fits"),
and another thread's are let go ("I only need the stuff fast of the thread I'm currently in").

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
     'sweepPicturesLater', 'pictureTimes', 'pictureBytes'].forEach((name) => { fake[name] = P[name]; });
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
    asked = [one for one in room.evaluate("asked") if "view=1" not in one]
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
    # None of full screen's had of the page's own accord (`near`) until it is opened.
    page.evaluate("() => { window.free = true; window.room = forgeAssistant.plus.VIEWS.bytes;"
                  " forgeAssistant.plus.VIEWS.bytes = 0; }")
    page.evaluate("openPlus()")
    page.evaluate("forgeAssistant.plus.setGalleryHeight(64)")
    page.evaluate("([plus, rows]) => setPlus(plus, rows)", [{"on": True, "jobs": jobs}, reply_with(
        '<macro name="krea.cat">A cat</macro>' * count, ids)])
    page.evaluate("() => { window.free = false; asked.length = 0; }")


def opened(page, one):
    page.evaluate("(id) => $(`.strip-item[data-run='${id}']`).scrollIntoView({block: 'center', inline: 'center'})", one)
    settle(page, 80)
    spot = page.evaluate("""(id) => { const r = $(`.strip-item[data-run='${id}']`).getBoundingClientRect();
        return [r.left + r.width / 2, r.top + r.height / 2]; }""", one)
    page.evaluate("asked.length = 0; if (window.room) forgeAssistant.plus.VIEWS.bytes = window.room")
    page.mouse.dblclick(*spot)
    page.wait_for_function(f"!!{VIEWER}")
    settle(page, 40)


def views(page):
    return [one.split("/output/")[1].split("/")[0] for one in page.evaluate("asked") if one.endswith("view=1")]


def test_the_one_opened_first_then_the_next_and_the_one_before_and_so_on_outward(room):
    row_of(room)
    opened(room, "j8")
    assert views(room) == ["j8"], "nothing else until the one opened is here"
    expected = ["j8", "j9", "j7", "j10", "j6", "j11", "j5", "j12", "j4", "j13", "j3", "j14", "j2", "j15", "j1"]
    for n in range(1, len(expected)):
        # The page's own small copies, which the farther ones wait behind.
        while room.evaluate("Object.keys(going).some((one) => /small/.test(one))"):
            room.evaluate("Object.keys(going).filter((one) => /small/.test(one)).forEach((one) => going[one].end())")
            settle(room, 20)
        room.evaluate("Object.keys(going).filter((one) => /view/.test(one)).forEach((one) => going[one].end())")
        settle(room, 30)
        assert views(room) == expected[:n + 1]
    room.evaluate("Object.keys(going).filter((one) => /view/.test(one)).forEach((one) => going[one].end())")
    settle(room, 60)
    assert views(room) == expected, "each once"


def test_only_as_many_as_fit_are_kept_the_nearest(room):
    room.evaluate("forgeAssistant.plus.VIEWS.bytes = 10500")   # each is a thousand here: eleven
    room.evaluate("""() => { window.let = 0; const own = fake.letPictureGo;
        fake.letPictureGo = function (made) { window.let += 1; return own.call(fake, made); }; }""")
    row_of(room)
    room.evaluate("window.free = true")
    opened(room, "j8")
    settle(room, 150)
    before = room.evaluate("window.let")
    assert len(views(room)) == 11, "as many as fit"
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


def test_one_made_while_full_screen_shows_is_had_before_it_is_moved_to(room):
    """2026-12-30: "I want the full screen view to know when new content is arrived"."""
    row_of(room, 3)
    room.evaluate("window.free = true")
    opened(room, "j2")
    room.wait_for_function("asked.filter((one) => one.endsWith('view=1')).length === 2")
    room.evaluate("""(j9) => { const plus = fake.view.conversation.plus; plus.jobs.j9 = j9;
        const rows = fake.view.conversation.messages; rows[1].plus_jobs = rows[1].plus_jobs.concat(['j9']);
        setPlus(plus, rows); }""", run("j9", 9, call="j9"))
    room.wait_for_function("asked.some((one) => one.indexOf('/output/j9/') !== -1 && one.endsWith('view=1'))")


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
    room.evaluate("forgeAssistant.plus.VIEWS.bytes = 0")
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
    # The ones around it, fainter: none of three yet.
    room.wait_for_function(f"{FULL}.classList.contains('quiet') && {FULL}.textContent === '0%'")
    room.evaluate("Object.keys(going).forEach((one) => going[one].end())")
    room.wait_for_function(f"{FULL}.textContent === '33%'")
    room.evaluate("Object.keys(going).forEach((one) => going[one].end())")
    room.wait_for_function(f"{FULL}.hidden")


def test_a_video_among_them_is_its_first_frame_until_it_is_moved_to(room):
    row_of(room, 6, video=3)
    opened(room, "j2")
    room.evaluate("window.free = true; Object.keys(going).forEach((one) => going[one].end())")
    settle(room, 150)
    assert not [one for one in room.evaluate("asked") if "/output/v" in one and "small" not in one]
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


# -- had before they are asked for ---------------------------------------------- #

def viewed(page):
    return [int(one.split("/")[2].split("?")[0]) for one in page.evaluate("asked") if one.endswith("view=1")]


def finish(page):
    """Everything the page asks for of its own accord, answered until it asks for no more."""
    page.evaluate("() => { window.free = true; Object.values(going).forEach((one) => one.end()); }")
    settle(page, 500)


def test_an_opened_threads_pictures_are_ready_for_full_screen_the_nearest_first(room):
    room.evaluate("window.free = true")
    long_thread(room)
    settle(room, 700)
    assert viewed(room) == list(range(39, -1, -1)), "from the end, where the reader is, back"
    asked = room.evaluate("asked")
    first = next(n for n, one in enumerate(asked) if "view=1" in one)
    assert "small=1" in asked[0] and first >= 3, "what is on screen before any of them"
    # So full screen opens on it, with nothing left to ask for.
    room.evaluate("asked.length = 0; window.free = false")
    spot = room.evaluate("""() => { const all = $$('.bubble .picture');
        const r = all[all.length - 1].getBoundingClientRect(); return [r.left + 60, r.top + 60]; }""")
    room.mouse.dblclick(*spot)
    room.wait_for_function(f"!!{VIEWER}")
    settle(room, 60)
    assert room.evaluate("asked") == [] and room.evaluate(f"{FULL}.hidden")


def test_they_are_had_from_where_the_reader_is(room):
    long_thread(room)
    room.evaluate("""() => { window.held = true; const own = window.fetch;
        window.fetch = (address, options) => { const found = own(address, options);
            if (!/view=1/.test(address)) going[address].end(); return found; };
        Object.keys(going).filter((one) => !/view=1/.test(one)).forEach((one) => going[one].end()); }""")
    settle(room, 400)
    assert viewed(room) == [39], "one at a time"
    to_the_top(room)
    settle(room, 1200)
    assert viewed(room) == [39], "not until the reader has been still for two seconds"
    settle(room, 1000)
    seen = viewed(room)
    assert len(seen) == 2 and seen[1] <= 4, "from the top now"
    room.evaluate("Object.keys(going).filter((one) => /view=1/.test(one)).forEach((one) => going[one].end())")
    settle(room, 60)
    assert viewed(room)[2] in (seen[1] - 1, seen[1] + 1)


def test_what_fits_and_no_more_the_farthest_let_go(room):
    room.evaluate("forgeAssistant.plus.VIEWS.bytes = 5000; window.free = true")
    long_thread(room)
    settle(room, 500)
    assert viewed(room) == [39, 38, 37, 36, 35]
    to_the_top(room)
    settle(room, 1000)
    room.mouse.wheel(0, 10)
    room.evaluate("fake.announce()")           # drawn again meanwhile, with nothing new
    settle(room, 1500)
    assert len(viewed(room)) == 5, "counted from the last scroll"
    settle(room, 1000)
    near = viewed(room)[5:]
    assert len(near) == 5 and set(near) == set(range(5)), near
    # The far ones went for them, not one of them for another: the first opens at once.
    spot = room.evaluate("""() => { const all = $$('.bubble .picture').map((one) => one.getBoundingClientRect())
        .filter((r) => r.top > $('.transcript').getBoundingClientRect().top);
        return [all[0].left + 60, all[0].top + 60]; }""")
    room.evaluate("asked.length = 0")
    room.mouse.move(*spot)
    room.mouse.down()
    room.mouse.up()
    assert room.evaluate("asked") == []


def test_another_threads_are_let_go_as_it_is_opened(room):
    room.evaluate("""() => { window.free = true; window.let = []; const own = fake.letPictureGo;
        fake.letPictureGo = function (made) { window.let.push(made); return own.call(fake, made); }; }""")
    long_thread(room, 6)
    settle(room, 500)
    assert sorted(viewed(room)) == list(range(6)) and room.evaluate("window.let.length") == 0
    room.evaluate("""() => { const other = fake.snapshot(); other.selection.thread = 't-other'; other.conversation.threads.push({thread_id: 't-other', title: 'Other', plus: true});
        other.conversation.messages = [{index: 0, role: 'user', text: 'Look.',
            attachment: {url: '/pic/77', available: true, name: '@image.1'}}];
        fake.view = other; fake.announce(); }""")
    settle(room, 600)
    assert viewed(room)[-1] == 77 and room.evaluate("window.let.length") == 6


def test_one_that_cannot_be_had_is_passed_over_and_a_server_gone_is_left_alone(room):
    long_thread(room, 12)
    room.evaluate("""() => { const own = window.fetch; window.fails = (address) => /\\/(11|9)\\?view/.test(address);
        window.fetch = (address, options) => { const found = own(address, options);
            if (fails(address)) going[address].fail(); else going[address].end(); return found; };
        Object.keys(going).forEach((one) => going[one].end()); }""")
    settle(room, 600)
    assert viewed(room) == list(range(11, -1, -1))
    room.evaluate("() => { asked.length = 0; window.fails = (address) => /view/.test(address); }")
    room.evaluate("""() => { const other = fake.snapshot(); other.selection.thread = 't-other'; other.conversation.threads.push({thread_id: 't-other', title: 'Other', plus: true});
        other.conversation.messages.forEach((row) => { if (row.attachment) row.attachment.url += 'x'; });
        fake.view = other; fake.announce(); }""")
    settle(room, 600)
    assert len([one for one in room.evaluate("asked") if "view" in one]) == 3


# -- an opening that took long -------------------------------------------------- #

def test_an_opening_that_took_long_is_said_with_where_the_time_went(room):
    room.evaluate("window.said = []; forgeAssistant.shell = {journal: (entry) => window.said.push(entry)}")
    row_of(room, 4)
    opened(room, "j2")
    settle(room, 700)
    room.evaluate("going[asked.find((one) => /j2.*view/.test(one))].part(0.4)")
    settle(room, 500)
    room.evaluate("going[asked.find((one) => /j2.*view/.test(one))].end(0.4)")
    room.wait_for_function("window.said.length === 1")
    said = room.evaluate("window.said[0]")
    assert set(said) == {"kind", "total", "line", "server", "made", "download", "kb", "page",
                         "heard", "made_view", "pause"}
    assert said["kind"] == "slow" and said["total"] >= 1100 and said["download"] >= 1000 and said["kb"] == 1
    assert all(0 <= said[key] < 400 for key in ("heard", "made_view", "pause"))
    assert said["page"] == said["total"] - said["line"] - said["server"] - said["download"] < 400
    # One that was ready is nothing to say.
    room.keyboard.press("Escape")
    settle(room, 200)
    opened(room, "j2")
    settle(room, 1200)
    assert room.evaluate("window.said.length") == 1


def test_a_picture_that_comes_is_ready_at_once_and_a_thread_drawn_again_asks_nothing(room):
    room.evaluate("window.free = true")
    long_thread(room, 4)
    settle(room, 500)
    assert viewed(room) == [3, 2, 1, 0]
    room.evaluate("() => { asked.length = 0; fake.announce(); fake.announce(); }")
    settle(room, 500)
    assert viewed(room) == []
    room.evaluate("""() => { const rows = fake.view.conversation.messages; rows.push({index: 8, role: 'user', text: 'Look.',
        attachment: {url: '/pic/50', available: true, name: '@image.5'}}); fake.announce(); }""")
    settle(room, 600)
    assert viewed(room) == [50]


def test_leaving_full_screen_goes_on_with_the_threads(room):
    row_of(room, 6)
    settle(room, 400)                          # past what opening the thread starts
    opened(room, "j2")
    assert views(room) == ["j2"]
    settle(room, 2500)                         # and what scrolling to it does
    room.keyboard.press("Escape")
    room.wait_for_function(f"!{VIEWER}")
    room.evaluate("window.free = true; Object.values(going).forEach((one) => one.end())")
    settle(room, 500)
    assert sorted(views(room)) == ["j1", "j2", "j3", "j4", "j5"]


def test_a_threads_small_copies_are_kept_beside_the_forty_eight_whole_ones(room):
    room.evaluate("""() => { window.free = true; window.let = 0; fake.letPictureGo = () => { window.let += 1; };
        for (let n = 0; n < 60; n += 1) fake.picture('/p/' + n + '?small=1'); }""")
    settle(room, 300)
    assert room.evaluate("[fake.pictures.size, window.let]") == [60, 0]
    room.evaluate("() => { for (let n = 0; n < 50; n += 1) fake.picture('/p/' + n); }")
    settle(room, 300)
    assert room.evaluate("[fake.pictures.size, window.let]") == [108, 2]
