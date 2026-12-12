"""@NAME.update and a pasted file, in the store and the panel, executed under node.

2026-12-11, the user: "If i type "@krea.photo.update" that should update the macro to
the last run ... The confirmation message should just show up as a quick status where
other LLM status are in our chat at the bottom status area"; and "i need the ability to
copy and paste files into the reply box if they have accepted file types".

A message that is ``@NAME.update`` and nothing else is no message: the page saves each
macro it names (``mc_plus_api.lora_save``), says what each answered on the status line,
and sends nothing to the model. Its reading is the server's (``mc_plus_loras.UPDATE``),
which these tests hold the page's to. A name that is no macro's is words after all, and
is sent. The store's half -- ``saveUpdates``, ``submitUpdates`` -- is
``javascript/forge_assistant_store.js``'s, the panel's Send and paste are
``javascript/forge_assistant.js``'s; the room's and the studio's are
``tests/test_plus_loras_page.py``'s.
"""

from __future__ import annotations

import pytest

import mc_plus_loras
from test_assistant_js import run

# A store on Ada's thread t1, its save route answered by `answers` by macro: a status
# and a code for a refusal, else 200 with what the server says. Every request is in
# `asked`, and `events` says when each began and ended, so a save that began before the
# last one ended shows.
STORE = """
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
store.headers = () => ({"x-mc-conversation-key": "k"});
const KEY = NS.conversationKey("Ada", "t1");
const asked = [];
const events = [];
globalThis.answers = {};
globalThis.fetch = (url, init) => {
    const body = JSON.parse((init && init.body) || "{}");
    asked.push({url, method: init && init.method, body});
    events.push("start " + body.name);
    const answer = globalThis.answers[body.name] || {status: 200};
    return new Promise((resolve) => setImmediate(() => {
        events.push("end " + body.name);
        const ok = answer.status === 200;
        const json = ok ? {ok: true, said: answer.said || ("@" + body.name + " was saved with 2 LoRAs.")}
            : {ok: false, error: {code: answer.code || "invalid_input", message: answer.message || "No."}};
        resolve({ok, status: answer.status, json: () => Promise.resolve(json)});
    }));
};
const settled = async () => { for (let turn = 0; turn < 40; turn += 1) await new Promise(setImmediate); };
"""


def store_scene(body: str):
    return run(STORE + "(async () => {\n" + body + "\n})();", sources=("store",))


# How the page and the server read a message for its updates, side by side.
READINGS = [
    "@krea.photo.update",
    " @krea.photo.update, @moss.cat.update. ",
    "@Krea.Photo.update",
    "@krea.photo.update and the rest of a message",
    "please @krea.photo.update",
    "@krea.photo.updates",
    "@krea.photo.update.png",
    "mail@krea.photo.update",
    "@krea.photo.update@moss.cat.update",
    "@krea.photo.update\n@krea.photo.update",
    "@krea.photo.update; @moss.cat.update",
    "@a.update.update",
    "(@krea.photo.update)",
    "@krea.photo.update.",
    "@krea.photo.update-x",
    "",
    "@.update",
    "@forge.lora.realism.safetensors @-0.5 @krea.photo.update",
    "@krea.photo.update, , ;",
    "@krea_2-photo.update",
    # The mark before the name stays in what is left: a message, not an update alone.
    "(@krea.photo.update",
    "!@krea.photo.update",
]


class TestReadingAnUpdate:
    @pytest.mark.parametrize("text", READINGS)
    def test_the_page_reads_a_message_for_its_updates_as_the_server_does(self, text):
        found = run(f"""
            const text = {_js(text)};
            console.log(JSON.stringify({{names: NS.updateNames(text), only: NS.onlyUpdates(text)}}));
        """, sources=("store",))

        assert found["names"] == mc_plus_loras.update_names(text)
        # The server answers whether; the page answers which, or null.
        assert (found["only"] is not None) == mc_plus_loras.only_updates(text)
        if found["only"] is not None:
            assert found["only"] == found["names"]

    def test_each_macro_is_named_once_and_in_lower_case(self):
        found = run("""
            console.log(JSON.stringify(NS.onlyUpdates("@Krea.Photo.update @krea.photo.update, @MOSS.cat.update")));
        """, sources=("store",))

        assert found == ["krea.photo", "moss.cat"]

    def test_a_message_with_words_besides_is_not_only_updates(self):
        found = run("""
            console.log(JSON.stringify([NS.onlyUpdates("@krea.photo.update now"),
                                        NS.onlyUpdates("now @krea.photo.update"),
                                        NS.onlyUpdates("a picture of a cat"),
                                        NS.onlyUpdates(null)]));
        """, sources=("store",))

        assert found == [None, None, None, None]


class TestSavingFromThePage:
    def test_each_macro_is_saved_in_turn_and_the_line_says_what_each_answered(self):
        found = store_scene("""
            answers["krea.photo"] = {status: 200, said: "@krea.photo now has 4 LoRAs."};
            answers["moss.cat"] = {status: 200, said: "@moss.cat now has 1 LoRA."};
            const outcome = await store.saveUpdates(["krea.photo", "moss.cat"], KEY);
            console.log(JSON.stringify({outcome, asked, events}));
        """)

        assert found["outcome"] == {"ok": True, "said": "@krea.photo now has 4 LoRAs. @moss.cat now has 1 LoRA.",
                                    "kind": "info"}
        assert [one["url"] for one in found["asked"]] == ["/model-chain/conversation/v2/plus/loras/save"] * 2
        assert [one["method"] for one in found["asked"]] == ["POST", "POST"]
        assert [one["body"] for one in found["asked"]] == [
            {"character": "Ada", "thread": "t1", "name": "krea.photo"},
            {"character": "Ada", "thread": "t1", "name": "moss.cat"}]
        # One after another: the second asked only once the first had answered.
        assert found["events"] == ["start krea.photo", "end krea.photo", "start moss.cat", "end moss.cat"]

    def test_the_thread_is_the_one_the_key_names(self):
        found = store_scene("""
            await store.saveUpdates(["krea.photo"], NS.conversationKey("Bo", "t9"));
            console.log(JSON.stringify(asked.map((one) => one.body)));
        """)

        assert found == [{"character": "Bo", "thread": "t9", "name": "krea.photo"}]

    def test_a_refused_macro_says_why_as_a_warning(self):
        found = store_scene("""
            answers["krea.photo"] = {status: 409, message: "@krea.photo has not run in this conversation yet."};
            answers["moss.cat"] = {status: 200, said: "@moss.cat now has 1 LoRA."};
            console.log(JSON.stringify(await store.saveUpdates(["krea.photo", "moss.cat"], KEY)));
        """)

        assert found == {"ok": False, "kind": "warn",
                         "said": "@krea.photo has not run in this conversation yet. @moss.cat now has 1 LoRA."}

    def test_names_that_are_no_macro_are_words_after_all(self):
        found = store_scene("""
            answers["weather"] = {status: 404, code: "unknown_macro", message: "There is no macro called @weather."};
            console.log(JSON.stringify(await store.saveUpdates(["weather"], KEY)));
        """)

        assert found == {"ok": False, "unknown": True}

    def test_a_name_that_is_no_macro_beside_one_that_is_is_said(self):
        found = store_scene("""
            answers["weather"] = {status: 404, code: "unknown_macro", message: "There is no macro called @weather."};
            answers["krea.photo"] = {status: 200, said: "@krea.photo now has 4 LoRAs."};
            console.log(JSON.stringify(await store.saveUpdates(["weather", "krea.photo"], KEY)));
        """)

        assert found == {"ok": True, "kind": "info",
                         "said": "@krea.photo now has 4 LoRAs. The rest of what you typed names no macro."}

    def test_a_refusal_of_another_kind_is_never_read_as_no_macro(self):
        found = store_scene("""
            answers["krea.photo"] = {status: 404, code: "not_found", message: "Gone."};
            console.log(JSON.stringify(await store.saveUpdates(["krea.photo"], KEY)));
        """)

        assert found == {"ok": False, "kind": "warn", "said": "Gone."}


class TestTheDraft:
    def test_a_message_that_is_not_only_updates_is_left_to_be_sent(self):
        found = store_scene("""
            store.setDraftText("make @krea.photo.update a cat", KEY);
            const outcome = await store.submitUpdates(KEY);
            console.log(JSON.stringify({outcome, asked: asked.length, text: store.draft(KEY).text}));
        """)

        assert found == {"outcome": None, "asked": 0, "text": "make @krea.photo.update a cat"}

    def test_a_saved_update_empties_the_draft(self):
        found = store_scene("""
            store.setDraftText("@krea.photo.update", KEY);
            const before = store.draft(KEY).draftVersion;
            const outcome = await store.submitUpdates(KEY);
            const draft = store.draft(KEY);
            console.log(JSON.stringify({outcome, text: draft.text, moved: draft.draftVersion > before}));
        """)

        assert found == {"outcome": {"saved": True, "ok": True, "kind": "info",
                                     "said": "@krea.photo was saved with 2 LoRAs."},
                         "text": "", "moved": True}

    def test_a_refused_update_leaves_its_words_to_be_put_right(self):
        found = store_scene("""
            answers["krea.photo"] = {status: 409, message: "@krea.photo has not run in this conversation yet."};
            store.setDraftText("@krea.photo.update", KEY);
            const outcome = await store.submitUpdates(KEY);
            console.log(JSON.stringify({outcome, text: store.draft(KEY).text}));
        """)

        assert found["outcome"]["ok"] is False and found["outcome"]["saved"] is True
        assert found["text"] == "@krea.photo.update"

    def test_words_typed_while_it_saved_are_kept(self):
        found = store_scene("""
            store.setDraftText("@krea.photo.update", KEY);
            const saving = store.submitUpdates(KEY);
            store.setDraftText("@krea.photo.update and now a dog", KEY);
            await saving;
            console.log(JSON.stringify(store.draft(KEY).text));
        """)

        assert found == "@krea.photo.update and now a dog"

    def test_names_that_are_no_macro_leave_the_draft_to_be_sent(self):
        found = store_scene("""
            answers["weather"] = {status: 404, code: "unknown_macro", message: "There is no macro called @weather."};
            store.setDraftText("@weather.update", KEY);
            const outcome = await store.submitUpdates(KEY);
            console.log(JSON.stringify({outcome, text: store.draft(KEY).text}));
        """)

        assert found == {"outcome": None, "text": "@weather.update"}


# The panel on the same store, its Send pressed: the words sent are in `sent`.
PANEL = STORE + """
const shown = [];
globalThis.mcShown = {say: (text, kind, where) => shown.push([text, kind, where])};
const sent = [];
store.submit = () => { sent.push(store.draft(KEY).text); return Promise.resolve({ok: true}); };
const shell = Object.create(NS.Shell.prototype);
shell.store = store;
shell.nodes = {input: {value: ""}, status: {dataset: {}, textContent: "",
               style: {setProperty() {}, removeProperty() {}}}};
shell.canSend = () => true;
shell.grow = () => {};
// Auto Attach, asked only when words are sent: `autoAsked` counts it.
let autoAsked = 0;
shell.autoAttachable = () => { autoAsked += 1; return {}; };
const press = (text) => { shell.nodes.input.value = text; shell.send(); };
const line = () => [shell.nodes.status.textContent, shell.nodes.status.dataset.kind];
"""


def panel_scene(body: str):
    return run(PANEL + "(async () => {\n" + body + "\n})();", sources=("store", "shell"))


class TestThePanelsSend:
    def test_an_update_alone_is_saved_and_said_on_the_status_line_and_nothing_is_sent(self):
        found = panel_scene("""
            answers["krea.photo"] = {status: 200, said: "@krea.photo now has 4 LoRAs."};
            press("@krea.photo.update");
            await settled();
            console.log(JSON.stringify({line: line(), sent, box: shell.nodes.input.value,
                                        asked: asked.map((one) => one.body.name), autoAsked}));
        """)

        # Auto Attach is never asked: an update stages no picture.
        assert found == {"line": ["@krea.photo now has 4 LoRAs.", "info"], "sent": [], "box": "",
                         "asked": ["krea.photo"], "autoAsked": 0}

    def test_a_refused_update_is_a_warning_in_the_log_and_the_box_keeps_its_words(self):
        found = panel_scene("""
            answers["krea.photo"] = {status: 409, message: "@krea.photo has not run in this conversation yet."};
            press("@krea.photo.update");
            await settled();
            console.log(JSON.stringify({line: line(), sent, box: shell.nodes.input.value, shown}));
        """)

        assert found["line"] == ["@krea.photo has not run in this conversation yet.", "warn"]
        assert found["sent"] == [] and found["box"] == "@krea.photo.update"
        assert found["shown"] == [["@krea.photo has not run in this conversation yet.", "warn",
                                   "the Forge Assistant"]]

    def test_an_update_that_names_no_macro_is_sent_as_words(self):
        found = panel_scene("""
            answers["weather"] = {status: 404, code: "unknown_macro", message: "There is no macro called @weather."};
            press("@weather.update");
            await settled();
            console.log(JSON.stringify({sent, line: line()}));
        """)

        assert found == {"sent": ["@weather.update"], "line": ["", None]}

    def test_a_message_of_words_is_sent_without_asking_anything(self):
        found = panel_scene("""
            press("a cat, with @krea.photo.update");
            await settled();
            console.log(JSON.stringify({sent, asked: asked.length, autoAsked}));
        """)

        assert found == {"sent": ["a cat, with @krea.photo.update"], "asked": 0, "autoAsked": 1}

    def test_a_second_press_while_it_saves_does_nothing(self):
        found = panel_scene("""
            press("@krea.photo.update");
            press("@krea.photo.update");
            shell.send();
            await settled();
            const first = asked.length;
            press("@krea.photo.update");
            await settled();
            console.log(JSON.stringify({first, then: asked.length, sent}));
        """)

        # One save for three presses while it was on its way; the next press saves again.
        assert found == {"first": 1, "then": 2, "sent": []}

    def test_a_failure_of_the_page_itself_is_said_and_the_next_press_works(self):
        found = panel_scene("""
            store.submitUpdates = () => Promise.reject(new Error("The page lost its way."));
            press("@krea.photo.update");
            await settled();
            const said = line();
            store.submitUpdates = NS.Store.prototype.submitUpdates;
            press("@krea.photo.update");
            await settled();
            console.log(JSON.stringify({said, asked: asked.length}));
        """)

        assert found == {"said": ["The page lost its way.", "warn"], "asked": 1}


# A paste: `paste(items, words)` makes the event, with each file both an item and in
# the clipboard's files, and answers what `NS.pastedFiles` took and what the box holds.
PASTE = """
const box = {value: "Hello |world", selectionStart: 6, selectionEnd: 6, inputs: 0,
             setRangeText(text, start, end, mode) {
                 this.value = this.value.slice(0, start) + text + this.value.slice(end);
                 if (mode === "end") { this.selectionStart = start + text.length; this.selectionEnd = this.selectionStart; }
             },
             dispatchEvent(event) { if (event.type === "input") this.inputs += 1; return true; }};
function clipboard(files, words, onlyFiles) {
    return {items: onlyFiles ? [] : files.map((file) => ({kind: "file", type: file.type, getAsFile: () => file})),
            files, getData: (type) => (type === "text/plain" ? (words || "") : "")};
}
function paste(files, words, options, onlyFiles) {
    const event = {clipboardData: clipboard(files, words, onlyFiles), prevented: false,
                   preventDefault() { this.prevented = true; }};
    const taken = NS.pastedFiles(event, box, options);
    return {taken: taken.map((file) => [file.name, file.type, file.size]), prevented: event.prevented,
            box: box.value, inputs: box.inputs};
}
const picture = (name, type) => new File(["png!"], name, {type: type || "image/png"});
"""


def paste_scene(body: str):
    return run(PASTE + body, sources=("shell",))


class TestAPaste:
    def test_a_pasted_picture_is_taken_from_the_box(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("cat.png")], "")));
        """)

        assert found == {"taken": [["cat.png", "image/png", 4]], "prevented": True, "box": "Hello |world",
                         "inputs": 0}

    def test_words_pasted_with_a_picture_are_put_back_where_the_caret_was(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("cat.png")], "a cat ")));
        """)

        assert found["taken"] == [["cat.png", "image/png", 4]]
        assert found["box"] == "Hello a cat |world"
        # Heard as typing, so the draft keeps them.
        assert found["inputs"] == 1

    @pytest.mark.parametrize("words", [
        "cat.png",
        "/home/ada/Pictures/cat.png",
        "C:\\Users\\Ada\\Pictures\\cat.png",
        "file:///home/ada/My%20Pictures/cat.png\n",
        "  cat.png  \r\ndog.png",
    ])
    def test_a_files_own_name_or_path_pasted_with_it_is_not_put_back(self, words):
        found = paste_scene(f"""
            console.log(JSON.stringify(paste([picture("cat.png"), picture("dog.png")], {_js(words)})));
        """)

        assert found["box"] == "Hello |world" and found["inputs"] == 0
        assert [one[0] for one in found["taken"]] == ["cat.png", "dog.png"]

    def test_a_files_name_beside_words_of_your_own_is_put_back_with_them(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("cat.png")], "cat.png\\nlook at this")));
        """)

        assert found["box"] == "Hello cat.png\nlook at this|world" and found["inputs"] == 1

    def test_words_that_only_mention_the_file_are_put_back(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("cat.png")], "this is cat.png")));
        """)

        assert found["box"] == "Hello this is cat.png|world"

    def test_a_picture_with_the_name_every_pasted_picture_shares_is_named_by_the_time(self):
        found = paste_scene("""
            // Five past nine and seven seconds, on the page's clock.
            const RealDate = Date;
            globalThis.Date = class extends RealDate {
                constructor(...given) { if (given.length) super(...given); else super(2026, 11, 11, 9, 5, 7); }
            };
            const result = paste([picture("image.png"), picture("image.jpeg", "image/jpeg"),
                                  picture("Image.webp", "image/webp"), picture("", "image/png")], "");
            console.log(JSON.stringify(result.taken));
        """)

        assert found == [
            ["pasted-090507.png", "image/png", 4],
            ["pasted-090507-2.jpg", "image/jpeg", 4],
            ["pasted-090507-3.webp", "image/webp", 4],
            ["pasted-090507-4.png", "image/png", 4],
        ]

    def test_a_video_keeps_the_name_it_came_with_even_none(self):
        # A pasted picture with no name is named by the time it came; a video never
        # is: the trimmer names a nameless one itself, and never a ".png".
        found = paste_scene("""
            const clips = [new File(["mp4!"], "", {type: "video/mp4"}),
                           new File(["mp4!"], "image.png", {type: "video/mp4"})];
            console.log(JSON.stringify(paste(clips, "").taken));
        """)

        assert found == [["", "video/mp4", 4], ["image.png", "video/mp4", 4]]

    def test_a_picture_with_a_name_of_its_own_keeps_it(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("image-2.png"), picture("image.jpg.png"),
                                              picture("photo.jpeg", "image/jpeg")], "").taken));
        """)

        assert found == [["image-2.png", "image/png", 4], ["image.jpg.png", "image/png", 4],
                         ["photo.jpeg", "image/jpeg", 4]]

    def test_a_video_is_taken_where_videos_are_and_not_where_they_are_not(self):
        found = paste_scene("""
            const clip = new File(["mp4!"], "beach.mp4", {type: "video/mp4"});
            const anywhere = paste([clip], "").taken;
            const pictures = paste([clip], "", {videos: false});
            console.log(JSON.stringify({anywhere, pictures}));
        """)

        assert found["anywhere"] == [["beach.mp4", "video/mp4", 4]]
        # Left to the box, as words would be.
        assert found["pictures"] == {"taken": [], "prevented": False, "box": "Hello |world", "inputs": 0}

    def test_the_video_trimmer_says_what_a_video_is(self):
        found = paste_scene("""
            window.mcVideoTrimmer = {isVideo: (file) => file.name.endsWith(".mkv")};
            const clip = new File(["mkv!"], "beach.mkv", {type: ""});
            console.log(JSON.stringify(paste([clip], "").taken));
        """)

        assert found == [["beach.mkv", "", 4]]

    def test_a_kind_the_message_does_not_take_is_left_alone(self):
        found = paste_scene("""
            const gif = picture("moving.gif", "image/gif");
            const text = new File(["words"], "notes.txt", {type: "text/plain"});
            console.log(JSON.stringify({gif: paste([gif], "moving.gif"), text: paste([text], "")}));
        """)

        assert found["gif"] == {"taken": [], "prevented": False, "box": "Hello |world", "inputs": 0}
        assert found["text"]["taken"] == [] and found["text"]["prevented"] is False

    def test_words_alone_are_the_boxs(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([], "just words")));
        """)

        assert found == {"taken": [], "prevented": False, "box": "Hello |world", "inputs": 0}

    def test_only_what_the_message_takes_of_a_mixed_paste_is_taken(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("moving.gif", "image/gif"), picture("cat.png")], "").taken));
        """)

        assert found == [["cat.png", "image/png", 4]]

    def test_a_clipboard_whose_items_hold_no_file_is_read_by_its_files(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("cat.png")], "", undefined, true).taken));
        """)

        assert found == [["cat.png", "image/png", 4]]

    def test_the_panels_paste_hands_what_it_took_to_the_paperclip(self):
        found = paste_scene("""
            const shell = Object.create(NS.Shell.prototype);
            shell.nodes = {input: box};
            const picked = [];
            shell.pickFiles = (files) => picked.push(files.map((file) => file.name));
            const event = {clipboardData: clipboard([picture("cat.png")], "a cat"), preventDefault() {}};
            shell.paste(event);
            shell.paste({clipboardData: clipboard([], "words"), preventDefault() {}});
            console.log(JSON.stringify({picked, box: box.value}));
        """)

        assert found == {"picked": [["cat.png"]], "box": "Hello a cat|world"}


class TestWhatAnAttachmentCarried:
    """What the server read off a picture or a video as it arrived -- Forge's settings or
    WanGP's -- rides on the draft's attachment, where the room's @object.info.attach.
    list reads it before the message is sent."""

    def test_a_pictures_and_a_clips_settings_ride_on_the_drafts_attachment(self):
        found = run(STORE + """(async () => {
            const shell = Object.create(NS.Shell.prototype);
            shell.store = store;
            shell.tell = () => {};
            store.upload = (file) => Promise.resolve({token: "t1", name: file.name, info: "forge"});
            shell.stageFile(new File(["png!"], "cat.png", {type: "image/png"}));
            await settled();
            const picture = store.draft(KEY).attachment;
            window.confirm = () => true;
            window.mcVideoTrimmer = {open: () => Promise.resolve({
                token: "t2", name: "clip.mp4", info: "wangp", video: {seconds: 2, frames: 4, tokens: 100}})};
            await shell.stageVideo({}, () => {});
            const clip = store.draft(KEY).attachment;
            store.upload = (file) => Promise.resolve({token: "t3", name: file.name});
            shell.stageFile(new File(["png!"], "plain.png", {type: "image/png"}));
            await settled();
            const plain = store.draft(KEY).attachment;
            console.log(JSON.stringify([[picture.name, picture.state, picture.info],
                                        [clip.name, clip.kind, clip.info],
                                        [plain.name, plain.info]]));
        })();""", sources=("store", "shell"))

        assert found == [["cat.png", "ready", "forge"], ["clip.mp4", "video", "wangp"], ["plain.png", ""]]


class TestAPastedName:
    def test_a_files_name_as_a_link_writes_it_is_read_as_its_name(self):
        found = paste_scene("""
            console.log(JSON.stringify(paste([picture("my cat.png")], "file:///home/ada/my%20cat.png")));
        """)

        assert found["box"] == "Hello |world" and found["taken"] == [["my cat.png", "image/png", 4]]


def _js(text: str) -> str:
    """``text`` as a JavaScript string literal."""
    import json

    return json.dumps(text)
