"""``.new`` in the store, executed under node: a message that saves and sends nothing.

2026-12-12, the user: "I also need a way to create a macro from an attached image ...
suggest a way to expand it for a create brand new"; and "what if I want to take a macro
from an uploaded attached image and add a lora all in the same prompt?"

A message of ``.new``, ``@NAME.update`` and ``@forge.lora`` alone is no message: the page
hands it whole to the server (``mc_plus_api.save_message``), with the uploads it carries,
says what the server answered on the status line, and sends nothing to the model; an
``@NAME.update`` alone is saved as it always was (``tests/test_plus_loras_js.py``). The
page reads a message loosely (``NS.onlySaves``): everything the server would save alone
reaches it, and what the server finds saves nothing is words after all.
"""

from __future__ import annotations

import json

import pytest

import mc_plus_loras
import mc_plus_new
from test_assistant_js import run

# A store on Ada's thread t1. Its save routes answered by `answers` by route -- a status
# and a code for a refusal, else 200 with what the server says -- and every request in
# `asked`.
STORE = """
const store = new NS.Store();
store.serverEpoch = "e";
store.selection = {character: "Ada", thread: "t1", epoch: "x"};
store.headers = () => ({"x-mc-conversation-key": "k"});
const KEY = NS.conversationKey("Ada", "t1");
const asked = [];
globalThis.answers = {};
globalThis.fetch = (url, init) => {
    const body = JSON.parse((init && init.body) || "{}");
    asked.push({url, method: init && init.method, body});
    const route = url.slice(url.indexOf("/plus/"));
    const answer = globalThis.answers[route] || {status: 200};
    return new Promise((resolve) => setImmediate(() => {
        const ok = answer.status === 200;
        const json = ok ? Object.assign({ok: true, said: "Saved.", used: []}, answer.json || {})
            : {ok: false, error: {code: answer.code || "invalid_input", message: answer.message || "No."}};
        resolve({ok, status: answer.status, json: () => Promise.resolve(json)});
    }));
};
const picture = (localId, token, state) => ({localId, token, state: state || "ready", kind: "image",
                                             name: localId + ".png", preview: ""});
"""


def store_scene(body: str):
    return run(STORE + "(async () => {\n" + body + "\n})();", sources=("store",))


def _js(text: str) -> str:
    return json.dumps(text)


CATALOG = [{"name": "krea.photo", "id": "m000000000001"}, {"name": "moss.image", "id": "m000000000002"}]
ATTACHED = ["cat.png", "my cat.png"]
OBJECTS = ["cars/cary.png"]

# Messages the server saves alone: each must reach it.
SAVES = [
    "@krea.photo.new",
    "@krea.photo.new.krea.cats",
    " @krea.photo.new.a, @krea.photo.new.b. ",
    "@krea.photo.new.krea.cats @forge.lora.realism.safetensors@0.6",
    "@krea.photo.new @forge.lora.\"detail tweaker\".safetensors @-0.5",
    "@krea.photo.update @forge.lora.realism.safetensors@0.4",
    "@krea.photo.update @.realism.safetensors @.4",
    "@krea.photo.update @forge.lora.krea.realism.safetensors, @.moss.\"my skin\".safetensors @0.4",
    "@krea.photo.update; @krea.photo.new.krea.real",
    "@moss.new.moss.mine",
    "@object.info.attach.cat.png.new",
    "@object.info.attach.cat.png.new.krea.cats @forge.lora.realism.safetensors@0.6",
    '@object.info.attach."my cat".png.new.krea.mine',
    "@object.info.cars/cary.png.new.krea.car",
    "@krea.photo.new.krea.cats.",
]
# Messages that are no save alone: each is sent, and Send refuses or reads it.
SENT = [
    "@krea.photo.new and make a cat",
    "please @krea.photo.new",
    "@forge.lora.realism.safetensors@0.6",
    "@krea.photo.news",
    "@krea.photo.update @.",
    "mail@krea.photo.new",
    "a cat",
    "",
    "@krea.photo.new.krea.cats make it blue",
]


def server_saves_alone(text: str) -> bool:
    refs = mc_plus_new.references(text, attached_names=ATTACHED, object_names=OBJECTS,
                                  catalog=CATALOG)
    updates = [name for name in mc_plus_loras.update_names(text)
               if any(record["name"] == name for record in CATALOG)]
    return bool(refs or updates) and mc_plus_new.alone(text, refs, updates)


class TestReadingAMessageThatSaves:
    @pytest.mark.parametrize("text", SAVES)
    def test_every_message_the_server_saves_alone_reaches_it(self, text):
        assert server_saves_alone(text), text
        found = run(f"console.log(JSON.stringify(NS.onlySaves({_js(text)})));", sources=("store",))
        assert found is not None, text

    @pytest.mark.parametrize("text", SENT)
    def test_a_message_with_words_besides_is_sent(self, text):
        assert not server_saves_alone(text), text
        found = run(f"console.log(JSON.stringify(NS.onlySaves({_js(text)})));", sources=("store",))
        assert found is None, text

    def test_what_it_reads_of_each(self):
        found = run("""
            console.log(JSON.stringify([
                NS.onlySaves("@krea.photo.new.krea.cats @forge.lora.realism.safetensors@0.6"),
                NS.onlySaves("@krea.photo.update"),
                NS.onlySaves("@object.info.attach.cat.png.new, @krea.photo.new"),
                NS.newWords("@Krea.Photo.new.Krea.Cats and @krea.photo.new"),
                NS.newWords("save it as @krea.photo.new.krea.cats."),
                NS.newWords('@object.info.attach."my cat".png.new.krea.mine and @object.info.cars/cary.png.new')]));
        """, sources=("store",))
        assert found == [
            {"updates": [], "news": ["@krea.photo.new.krea.cats"], "loras": True},
            {"updates": ["krea.photo"], "news": [], "loras": False},
            {"updates": [], "news": ["@object.info.attach.cat.png.new", "@krea.photo.new"],
             "loras": False},
            ["@Krea.Photo.new.Krea.Cats", "@krea.photo.new"],
            # A full stop that ends a sentence is no part of the name (mc_plus_new._NAME).
            ["@krea.photo.new.krea.cats"],
            ['@object.info.attach."my cat".png.new.krea.mine', "@object.info.cars/cary.png.new"]]


class TestSavingIt:
    def test_a_new_is_handed_to_the_server_whole_and_the_draft_emptied(self):
        found = store_scene("""
            answers["/plus/save"] = {status: 200, json: {said: "Saved @krea.cats, a new macro of @krea.photo."}};
            store.setDraftText("@krea.photo.new.krea.cats", KEY);
            const outcome = await store.submitUpdates(KEY);
            console.log(JSON.stringify({outcome, asked, text: store.draft(KEY).text}));
        """)
        assert found["outcome"] == {"saved": True, "ok": True, "kind": "info", "used": [],
                                    "said": "Saved @krea.cats, a new macro of @krea.photo."}
        (request,) = found["asked"]
        assert request["url"] == "/model-chain/conversation/v2/plus/save"
        assert request["method"] == "POST"
        assert request["body"] == {"character": "Ada", "thread": "t1",
                                   "text": "@krea.photo.new.krea.cats", "tokens": []}
        assert found["text"] == ""

    def test_an_update_with_a_lora_goes_to_the_server_whole_too(self):
        found = store_scene("""
            store.setDraftText("@krea.photo.update @forge.lora.realism.safetensors@0.4", KEY);
            await store.submitUpdates(KEY);
            console.log(JSON.stringify(asked.map((one) => one.url)));
        """)
        assert found == ["/model-chain/conversation/v2/plus/save"]

    def test_an_update_alone_is_saved_as_it_always_was(self):
        found = store_scene("""
            store.setDraftText("@krea.photo.update", KEY);
            await store.submitUpdates(KEY);
            console.log(JSON.stringify(asked.map((one) => [one.url, one.body])));
        """)
        assert found == [["/model-chain/conversation/v2/plus/loras/save",
                          {"character": "Ada", "thread": "t1", "name": "krea.photo"}]]

    def test_the_uploads_it_carries_go_with_it_and_those_it_read_are_taken_off(self):
        found = store_scene("""
            answers["/plus/save"] = {status: 200, json: {said: "Saved @krea.cats.", used: ["t1"]}};
            store.addAttachment(picture("cat", "t1"), KEY);
            store.addAttachment(picture("dog", "t2"), KEY);
            store.addAttachment(picture("slow", "", "uploading"), KEY);
            store.addAttachment(picture("lost", "t9", "failed"), KEY);
            store.setDraftText("@object.info.attach.cat.png.new.krea.cats", KEY);
            await store.submitUpdates(KEY);
            const draft = store.draft(KEY);
            console.log(JSON.stringify({tokens: asked[0].body.tokens,
                                        kept: [draft.attachment].concat(draft.more).filter(Boolean)
                                            .map((one) => one.localId)}));
        """)
        # A picture still on its way, or one that failed, is no upload: the server could
        # not read it.
        assert found == {"tokens": ["t1", "t2"], "kept": ["dog", "slow", "lost"]}

    def test_one_that_saves_nothing_is_left_to_be_sent_as_words(self):
        found = store_scene("""
            answers["/plus/save"] = {status: 404, code: "unknown_macro", message: "Nothing in it names a macro to save."};
            store.addAttachment(picture("cat", "t1"), KEY);
            store.setDraftText("@weather.new.season", KEY);
            const outcome = await store.submitUpdates(KEY);
            const draft = store.draft(KEY);
            console.log(JSON.stringify({outcome, text: draft.text, kept: !!draft.attachment}));
        """)
        assert found == {"outcome": None, "text": "@weather.new.season", "kept": True}

    def test_a_refusal_is_said_as_a_warning_and_everything_kept_to_be_put_right(self):
        found = store_scene("""
            answers["/plus/save"] = {status: 409, message: "There is already a macro called @krea.cats."};
            store.addAttachment(picture("cat", "t1"), KEY);
            store.setDraftText("@object.info.attach.cat.png.new.krea.cats", KEY);
            const outcome = await store.submitUpdates(KEY);
            const draft = store.draft(KEY);
            console.log(JSON.stringify({outcome, text: draft.text, kept: !!draft.attachment}));
        """)
        assert found == {"outcome": {"saved": True, "ok": False, "kind": "warn", "used": [],
                                     "said": "There is already a macro called @krea.cats."},
                         "text": "@object.info.attach.cat.png.new.krea.cats", "kept": True}

    def test_the_same_message_sent_again_after_a_taken_name_replaces_it(self):
        found = store_scene("""
            answers["/plus/save"] = {status: 409, code: "taken", message: "There is already a macro called @krea.cats."};
            store.setDraftText("@krea.photo.new.krea.cats", KEY);
            await store.submitUpdates(KEY);
            store.setDraftText("@krea.photo.new.krea.dogs", KEY);
            await store.submitUpdates(KEY);
            await store.submitUpdates(KEY);
            console.log(JSON.stringify(asked.map((one) => one.body.replace || false)));
        """)
        # Other words are another name, asked about in its turn.
        assert found == [False, False, True]

    def test_words_typed_while_it_saved_are_kept(self):
        found = store_scene("""
            store.setDraftText("@krea.photo.new.krea.cats", KEY);
            const saving = store.submitUpdates(KEY);
            store.setDraftText("@krea.photo.new.krea.cats and a note", KEY);
            await saving;
            console.log(JSON.stringify(store.draft(KEY).text));
        """)
        assert found == "@krea.photo.new.krea.cats and a note"

    def test_a_message_of_words_asks_nothing(self):
        found = store_scene("""
            store.setDraftText("make @krea.photo.new a cat", KEY);
            const outcome = await store.submitUpdates(KEY);
            console.log(JSON.stringify({outcome, asked: asked.length}));
        """)
        assert found == {"outcome": None, "asked": 0}


# The Forge Assistant's panel on the same store, its Send pressed: the words sent are in
# `sent` (test_plus_loras_js's panel, with the save answered by route).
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
shell.autoAttachable = () => ({});
const press = (text) => { shell.nodes.input.value = text; shell.send(); };
const line = () => [shell.nodes.status.textContent, shell.nodes.status.dataset.kind];
const settled = async () => { for (let turn = 0; turn < 40; turn += 1) await new Promise(setImmediate); };
"""


def panel_scene(body: str):
    return run(PANEL + "(async () => {\n" + body + "\n})();", sources=("store", "shell"))


class TestThePanelsSend:
    def test_a_new_alone_is_saved_said_on_the_status_line_and_nothing_is_sent(self):
        found = panel_scene("""
            answers["/plus/save"] = {status: 200, json: {said: "Saved @krea.cats, a new macro of cat.png."}};
            press("@object.info.attach.cat.png.new.krea.cats @forge.lora.realism.safetensors@0.6");
            await settled();
            console.log(JSON.stringify({line: line(), sent, box: shell.nodes.input.value,
                                        asked: asked.map((one) => one.url)}));
        """)
        assert found == {"line": ["Saved @krea.cats, a new macro of cat.png.", "info"], "sent": [],
                         "box": "", "asked": ["/model-chain/conversation/v2/plus/save"]}

    def test_a_refusal_is_a_warning_and_the_box_keeps_its_words(self):
        found = panel_scene("""
            answers["/plus/save"] = {status: 409, message: "There is already a macro called @krea.cats."};
            press("@krea.photo.new.krea.cats");
            await settled();
            console.log(JSON.stringify({line: line(), sent, box: shell.nodes.input.value, shown}));
        """)
        assert found["line"] == ["There is already a macro called @krea.cats.", "warn"]
        assert found["sent"] == [] and found["box"] == "@krea.photo.new.krea.cats"
        assert found["shown"] == [["There is already a macro called @krea.cats.", "warn",
                                   "the Forge Assistant"]]

    def test_one_that_saves_nothing_is_sent_as_words(self):
        found = panel_scene("""
            answers["/plus/save"] = {status: 404, code: "unknown_macro", message: "Nothing in it names a macro to save."};
            press("@weather.new.season");
            await settled();
            console.log(JSON.stringify({sent, line: line()}));
        """)
        assert found == {"sent": ["@weather.new.season"], "line": ["", None]}

    def test_a_new_among_words_is_sent_without_asking_anything(self):
        found = panel_scene("""
            press("make @krea.photo.new a cat");
            await settled();
            console.log(JSON.stringify({sent, asked: asked.length}));
        """)
        assert found == {"sent": ["make @krea.photo.new a cat"], "asked": 0}
