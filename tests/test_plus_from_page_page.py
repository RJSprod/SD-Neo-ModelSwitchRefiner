"""A picture sent to Conversation+ from elsewhere on the page, in Chromium (docs/28 §63).

The user, 2026-12-13: "I want an option within clipboard to send to Conversation+, and in
that mode it should just attach whatever I wanted to send as a part of the sending message,
as if I attached it manually. So I could also delete it from the Conversation+ ui."

Mini Paint NEO's Clipboard calls ``window.mcPlus.attach(files, {from})``, which opens LLM
Studio's tab on Conversation+ and hands the files to the room's paperclip -- the Forge
Assistant's ``pickFiles``, into the room's own draft, where each is a chip with its ✕. The
room is drawn as ``test_plus_page`` draws it, with its stand-ins of the store, the shell and
Conversation+'s routes; here the shell's tab switch and LLM Studio's workspace radio are
stood in for too.
"""

from __future__ import annotations

from test_plus_learn_chat_page import CATS, in_learn
from test_plus_page import browser, page, settle  # noqa: F401

# LLM Studio's workspace radio, as Gradio 4.40 draws it (mc_llm_studio's `mode`), and the
# Forge Assistant's switch of tab: each counted in `calls`. A press on the radio shows the
# room the way Gradio's answer to it does when `window.roomHidden` hid it first.
STAND_INS = r"""
(() => {
    const radio = document.createElement("div");
    radio.id = "mc-llm-mode";
    radio.innerHTML = ['prompt', 'chat', 'plus'].map((value) =>
        '<label><input type="radio" name="mc-llm-mode" value="' + value + '"'
        + (value === 'chat' ? ' checked' : '') + '>' + value + '</label>').join('');
    document.body.appendChild(radio);
    radio.addEventListener("change", (event) => {
        calls.push(["mode", event.target.value]);
        if (window.roomHidden) {
            window.setTimeout(() => {
                document.getElementById("mc-plus-holder").style.display = "";
            }, 150);
        }
    });
    window.forgeAssistant.shell.switchWorkspace = (id) => {
        calls.push(["switch", id]);
        return Promise.resolve(window.switched === undefined ? id : window.switched);
    };
    window.picture = (name) => new File([new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])],
                                        name || "cat.png", {type: "image/png"});
    window.attach = (files, options) => window.mcPlus.attach(files, options)
        .then((answer) => { window.answer = answer; return answer; });
})();
"""


def ready(page):
    page.evaluate(STAND_INS)


def attach(page, names=("cat.png",), options=None, wait=500):
    page.evaluate("([names, options]) => { window.answer = null; "
                  "attach(names.map((name) => picture(name)), options); }",
                  [list(names), {"from": "the Clipboard"} if options is None else options])
    page.wait_for_function("window.answer !== null", timeout=wait + 30000)
    settle(page, wait)
    return page.evaluate("window.answer")


def picked(page):
    return page.evaluate("calls.filter((c) => c[0] === 'picked').map((c) => c.slice(1))")


def of(page, kind):
    return page.evaluate(f"calls.filter((c) => c[0] === '{kind}').map((c) => c.slice(1))")


def test_a_picture_is_attached_to_the_rooms_message_as_the_paperclip_attaches_it(page):
    ready(page)
    quiet_pick(page, ', typeof tell === "function"')
    answer = attach(page)

    assert answer == {"ok": True, "code": "attached",
                      "message": "Attached to the message you are writing in Conversation+."}
    # LLM Studio's tab, on Conversation+, the room's own draft: as its paperclip does.
    assert of(page, "switch") == [["tab_llm_studio"]]
    assert of(page, "mode") == [["plus"]]
    assert picked(page) == [["cat.png", True, True]]
    assert page.evaluate("document.querySelector('#mc-llm-mode input[value=plus]').checked") is True
    assert page.evaluate("$('.status .line').textContent") == "From the Clipboard: cat.png."


def quiet_pick(page, extra=""):
    """The shell's pickFiles, saying nothing, so the room's line is the room's; `extra` is
    what else it records at the moment it is handed the files."""
    page.evaluate("""() => { forgeAssistant.shell.pickFiles = (files, into, tell) => {
        calls.push(["picked", files.map((file) => file.name).join(","), into === window.fake"""
                  + extra + """]); }; }""")


def test_several_go_together_and_the_room_says_what_they_are(page):
    ready(page)
    quiet_pick(page)
    # A name of spaces is nobody's.
    answer = attach(page, names=("a.png", "b.png"), options={"from": "   "})
    assert answer["ok"] is True
    assert picked(page) == [["a.png,b.png", True]]
    assert page.evaluate("$('.status .line').textContent") == "Attached: a.png, b.png."


def test_where_they_came_from_is_said_in_a_few_words(page):
    ready(page)
    quiet_pick(page)
    attach(page, options={"from": "a very long name of somewhere else on this page, said whole"})
    # Forty characters of it.
    assert page.evaluate("$('.status .line').textContent") == (
        "From a very long name of somewhere else on th: cat.png.")


def test_what_the_paperclip_says_is_said_on_the_rooms_line(page):
    ready(page)
    # The harness's pickFiles tells "picked here" through the room's own line.
    attach(page)
    assert picked(page) == [["cat.png", True]]
    assert page.evaluate("$('.status .line').textContent") == "picked here"


def test_the_workspace_is_chosen_only_when_it_is_not_conversation_plus(page):
    ready(page)
    page.evaluate("document.querySelector('#mc-llm-mode input[value=plus]').checked = true")
    attach(page)
    assert of(page, "mode") == []
    assert picked(page) == [["cat.png", True]]


def test_a_room_not_on_screen_yet_is_waited_for(page):
    ready(page)
    quiet_pick(page, ", forgeAssistant.plus.current().shown")
    # The room hidden, as LLM Studio's other workspaces leave it, until the radio shows it.
    page.evaluate("""() => { window.roomHidden = true;
        document.getElementById('mc-plus-holder').style.display = 'none'; }""")
    page.evaluate("openPlus()")
    settle(page, 150)
    assert page.evaluate("forgeAssistant.plus.current().shown") is False
    answer = attach(page)
    assert answer["ok"] is True
    assert of(page, "mode") == [["plus"]]
    # Handed over once the room was on screen.
    assert picked(page) == [["cat.png", True, True]]


def test_a_store_still_reading_is_waited_for(page):
    ready(page)
    quiet_pick(page, ", fake.view.ready")
    page.evaluate("""() => { fake.view.ready = false;
        window.setTimeout(() => { fake.view.ready = true; fake.announce(); }, 400); }""")
    answer = attach(page, wait=800)
    assert answer["ok"] is True
    # Handed over once the room's store had read the conversation.
    assert picked(page) == [["cat.png", True, True]]


def test_a_thread_not_read_yet_is_waited_for(page):
    ready(page)
    quiet_pick(page, ", fake.view.conversation.conversation.thread_id")
    page.evaluate("(cats) => { window.threads = {t1: cats}; }", CATS)
    in_learn(page)
    # The thread Learn came from is read a moment after the room moves to it.
    page.evaluate("""() => { const select = fake.select.bind(fake);
        fake.select = (character, thread) => {
            if (thread !== "t1") return select(character, thread);
            calls.push(["select", character, thread]);
            fake.view.selection = {character, thread, epoch: "e-" + thread};
            fake.announce();
            window.setTimeout(() => {
                fake.view.conversation = JSON.parse(JSON.stringify(window.threads.t1));
                fake.announce(); }, 400);
            return Promise.resolve(null); }; }""")
    answer = attach(page, wait=800)
    assert answer["ok"] is True
    assert picked(page) == [["cat.png", True, "t1"]]


NO_THREADS = """() => { window.plusThreads = [];
    fake.view.conversation.threads = [{thread_id: "t1", title: "Cats"}];
    fake.view.conversation.plus = {on: false}; }"""


def test_with_no_conversation_plus_thread_one_is_started_and_takes_it(page):
    ready(page)
    quiet_pick(page, ", fake.view.selection.thread")
    page.evaluate(NO_THREADS)
    answer = attach(page, wait=800)
    assert answer["ok"] is True
    assert of(page, "create") == [["Ada", {"plus": True}]]
    # Into the new thread's draft: the room was on it when it was picked.
    assert picked(page) == [["cat.png", True, "t9"]]


def test_a_thread_being_started_is_started_once(page):
    ready(page)
    page.evaluate(NO_THREADS)
    # The server takes a moment to make it, as it does.
    page.evaluate("""() => { const create = fake.createThread.bind(fake);
        fake.createThread = (character, options) => new Promise((resolve) => {
            window.setTimeout(() => resolve(create(character, options)), 500); }); }""")
    answer = attach(page, wait=900)
    assert answer["ok"] is True
    assert of(page, "create") == [["Ada", {"plus": True}]]
    assert picked(page) == [["cat.png", True]]


def test_a_thread_that_could_not_be_started_is_said_at_once(page):
    ready(page)
    page.evaluate(NO_THREADS)
    page.evaluate("""() => { fake.createThread = (character, options) => {
        calls.push(["create", character, options || null]);
        return Promise.resolve({ok: false, error: {message: "No room for another thread."}}); }; }""")
    page.evaluate("() => { window.answer = null; attach([picture('cat.png')], {}); }")
    # At once, not after the wait for a thread runs out.
    page.wait_for_function("window.answer !== null", timeout=4000)
    assert page.evaluate("window.answer") == {
        "ok": False, "code": "no_thread",
        "message": "Conversation+ is on no thread it can write in. Start one with New thread, "
                   "then send it again."}
    assert page.evaluate("$('.status .line').textContent") == "No room for another thread."
    assert picked(page) == []


def test_a_thread_of_the_rooms_own_takes_it_whatever_its_switches_say(page):
    ready(page)
    page.evaluate("() => { fake.view.conversation.plus = {on: false}; }")
    answer = attach(page)
    assert answer["ok"] is True
    assert of(page, "create") == []
    assert picked(page) == [["cat.png", True]]


def test_a_room_left_on_no_thread_goes_back_to_one_of_its_own_rather_than_a_new_one(page):
    ready(page)
    page.evaluate("(cats) => { window.threads = {t1: cats}; }", CATS)
    page.evaluate("openPlus()")
    settle(page, 200)
    # Moved off its thread twice: the room asks for the same move once (`lastMove`), so the
    # second time it stays on none.
    page.evaluate("fake.select('Ada', '')")
    settle(page, 200)
    assert page.evaluate("fake.view.selection.thread") == "t1"
    page.evaluate("fake.select('Ada', '')")
    settle(page, 200)
    assert page.evaluate("fake.view.selection.thread") == ""
    answer = attach(page)
    assert answer["ok"] is True
    assert of(page, "create") == []
    assert page.evaluate("fake.view.selection.thread") == "t1"
    assert picked(page) == [["cat.png", True]]


def test_learns_conversation_is_left_for_the_thread_it_came_from(page):
    ready(page)
    in_learn(page)
    assert page.evaluate("fake.view.selection.thread") == ".learn"
    answer = attach(page)
    assert answer["ok"] is True
    assert page.evaluate("fake.view.selection.thread") == "t1"
    assert picked(page) == [["cat.png", True]]


# An ordinary conversation's thread, read: the room's store on it as it opens.
DOGS = """() => {
    fake.view.selection = {character: "Ada", thread: "t2", epoch: "e-t2"};
    fake.view.conversation = {conversation: {character: "Ada", thread_id: "t2", title: "Dogs",
                                             revision: "r2"},
                              messages: [], threads: [{thread_id: "t1", title: "Cats", plus: true},
                                                      {thread_id: "t2", title: "Dogs"}],
                              plus: {on: false}};
}"""


def test_an_ordinary_conversations_thread_never_takes_it(page):
    ready(page)
    quiet_pick(page, ", fake.view.selection.thread")
    page.evaluate("(cats) => { window.threads = {t1: cats}; }", CATS)
    # The room's bank read a moment after it opens, on an ordinary conversation's thread.
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    page.evaluate(DOGS)
    page.evaluate("() => { window.answer = null; attach([picture('cat.png')], {}); }")
    settle(page, 400)
    assert picked(page) == []
    page.evaluate("release()")
    page.wait_for_function("window.answer !== null", timeout=5000)
    assert page.evaluate("window.answer")["ok"] is True
    assert picked(page) == [["cat.png", True, "t1"]]


def test_no_thread_is_started_before_the_rooms_own_are_read(page):
    ready(page)
    page.evaluate("(cats) => { window.threads = {t1: cats}; }", CATS)
    page.evaluate("window.hold = '/plus/threads?character=Ada'")
    page.evaluate("() => { fake.view.selection = {character: 'Ada', thread: '', epoch: 'e0'}; "
                  "fake.view.conversation = null; }")
    page.evaluate("() => { window.answer = null; attach([picture('cat.png')], {}); }")
    settle(page, 400)
    page.evaluate("release()")
    page.wait_for_function("window.answer !== null", timeout=5000)
    assert page.evaluate("window.answer")["ok"] is True
    assert of(page, "create") == []
    assert page.evaluate("fake.view.selection.thread") == "t1"


def test_a_room_that_never_opens_says_so_in_time(page):
    ready(page)
    page.clock.install()
    page.evaluate("() => { document.getElementById('mc-plus-holder').style.display = 'none'; }")
    page.evaluate("() => { window.answer = null; attach([picture('cat.png')], {}); }")
    page.clock.run_for(19000)
    assert page.evaluate("window.answer") is None
    page.clock.run_for(1500)
    page.wait_for_function("window.answer !== null", timeout=5000)
    assert page.evaluate("window.answer") == {
        "ok": False, "code": "no_room",
        "message": "Conversation+ did not open in time. Open it, then send it again."}
    # Said where the sender now is: LLM Studio's tab, its room not on screen -- the Forge
    # Assistant's line.
    assert of(page, "told") == [["Conversation+ did not open in time. Open it, then send it again.", "warn"]]
    assert picked(page) == []


def test_a_room_that_never_finds_a_thread_says_so_on_its_line(page):
    ready(page)
    page.evaluate("openPlus()")
    settle(page, 150)
    page.clock.install()
    # On a thread it cannot read: the room waits for it, and so does the attach.
    page.evaluate("() => { fake.view.selection = {character: 'Ada', thread: 't5', epoch: 'e5'}; fake.announce(); }")
    page.evaluate("() => { window.answer = null; attach([picture('cat.png')], {}); }")
    page.clock.run_for(21000)
    page.wait_for_function("window.answer !== null", timeout=5000)
    message = ("Conversation+ is on no thread it can write in. Start one with New thread, "
               "then send it again.")
    assert page.evaluate("window.answer") == {"ok": False, "code": "no_thread", "message": message}
    assert page.evaluate("$('.status .line').textContent") == message
    assert [c[0] for c in of(page, "logged")] == [message]
    assert picked(page) == []


def test_with_nobody_chosen_it_says_so_and_attaches_nothing(page):
    ready(page)
    page.evaluate("() => { fake.view.selection = {character: '', thread: '', epoch: 'e0'}; "
                  "fake.view.conversation = null; }")
    answer = attach(page)
    message = "Choose who you are talking to in LLM Studio's Conversation, then send it again."
    assert answer == {"ok": False, "code": "no_character", "message": message}
    # On the room's line, where the sender now is, and so in the log.
    assert page.evaluate("$('.status .line').textContent") == message
    assert [c[0] for c in of(page, "logged")] == [message]
    assert picked(page) == []


def test_a_tab_that_does_not_open_says_so_and_attaches_nothing(page):
    ready(page)
    page.evaluate("window.switched = ''")
    answer = attach(page)
    assert answer == {"ok": False, "code": "no_tab",
                      "message": "LLM Studio's tab did not open, so Conversation+ could not take it."}
    assert of(page, "mode") == []
    # The sender says it, on the tab it is still on.
    assert of(page, "told") == []
    assert picked(page) == []


def test_a_page_without_conversation_plus_says_so(page):
    ready(page)
    page.evaluate("document.getElementById('mc-llm-mode').remove()")
    answer = attach(page)
    assert answer == {"ok": False, "code": "no_room",
                      "message": "LLM Studio has no Conversation+ on this page."}
    assert of(page, "told") == [["LLM Studio has no Conversation+ on this page.", "warn"]]
    assert picked(page) == []


def test_without_the_forge_assistant_nothing_is_asked_of_the_page(page):
    ready(page)
    for missing in ("pickFiles", "switchWorkspace"):
        page.evaluate(f"""() => {{ window.kept = forgeAssistant.shell.{missing};
            delete forgeAssistant.shell.{missing}; }}""")
        answer = attach(page)
        assert answer == {"ok": False, "code": "no_assistant",
                          "message": "The Forge Assistant did not load, so nothing can be attached "
                                     "in Conversation+."}, missing
        page.evaluate(f"() => {{ forgeAssistant.shell.{missing} = window.kept; }}")
    assert of(page, "switch") == []
    assert picked(page) == []


def test_a_sender_is_told_whether_the_room_is_on_the_page(page):
    assert page.evaluate("mcPlus.available()") is True
    page.evaluate("document.getElementById('mc-plus-room').remove()")
    assert page.evaluate("mcPlus.available()") is False


def test_a_failure_on_the_way_is_an_answer_never_a_wait(page):
    ready(page)
    page.evaluate("""() => { forgeAssistant.shell.pickFiles = () => {
        throw new Error("The draft is gone."); }; }""")
    answer = attach(page)
    assert answer == {"ok": False, "code": "failed",
                      "message": "It could not be attached in Conversation+: The draft is gone."}
    assert page.evaluate("$('.status .line').textContent") == answer["message"]


def test_a_room_caught_mid_redraw_is_looked_at_again(page):
    ready(page)
    page.evaluate("openPlus()")
    settle(page, 150)
    # The room's view unreadable at the first look.
    page.evaluate("""() => { const room = forgeAssistant.plus.current();
        let view = room.view, thrown = false;
        Object.defineProperty(room, "view", {configurable: true,
            get() { if (!thrown) { thrown = true; throw new Error("drawn again"); } return view; },
            set(value) { view = value; }}); }""")
    answer = attach(page)
    assert answer["ok"] is True
    assert picked(page) == [["cat.png", True]]


def test_nothing_given_is_nothing_attached(page):
    ready(page)
    for given in ("[]", "null", "['not a file']"):
        found = page.evaluate(f"mcPlus.attach({given}, {{}})")
        assert found == {"ok": False, "code": "nothing", "message": "Nothing was given to attach."}
    assert of(page, "switch") == []
    assert picked(page) == []


def test_the_way_in_is_named_and_versioned(page):
    assert page.evaluate("[typeof mcPlus.attach, typeof mcPlus.available, mcPlus.version]") == [
        "function", "function", 1]
