"""The Forge Assistant's half of a video in a conversation, executed under node.

"Just enhance conversation mode with the ability to attach video or reasonable
length (maybe need a quick trimmer option)" (2026-12-09). The panel's paperclip
takes a video as well as a picture, and a video goes through the trimmer
(``javascript/mc_video_trimmer.js``): the part the model is shown is cut on the
server and attached to the draft as a picture is, by its token -- the chip
shows the clip's contact sheet and what it costs. The studio's Video… comes
through the same door (``stageVideo``) and takes it off through the same ✕
(``dropAttachment``).
"""

from __future__ import annotations

from test_assistant_js import run

SHELL = """
const calls = [];
globalThis.confirmAnswer = true;
globalThis.confirm = (text) => { calls.push(["confirm", text]); return globalThis.confirmAnswer; };
globalThis.fetch = (url, init) => {
    calls.push(["fetch", url, init.method, init.headers]);
    return Promise.resolve({ok: true});
};
const draft = {text: "", attachment: null};
const shell = Object.create(NS.Shell.prototype);
shell.tell = (text, kind) => calls.push(["tell", text, kind]);
shell.store = {
    draft: (key) => draft,
    snapshot: () => ({selection: {character: "Ada", thread: "t1"}}),
    setAttachment: (attachment, key) => { calls.push(["set", attachment, key]); draft.attachment = attachment; },
    headers: () => ({"x-mc-conversation-key": "k"}),
};
globalThis.trimmed = {token: "clip-1", name: "beach.mp4", kind: "VIDEO",
                      video: {seconds: 20, frames: 40, tokens: 4522, preview: "data:image/jpeg;base64,AA"}};
globalThis.mcVideoTrimmer = {
    open: (what) => { calls.push(["open", what]); return Promise.resolve(globalThis.trimmed); },
    isVideo: (file) => String(file.type || "").startsWith("video/"),
};
const KEY = NS.conversationKey("Ada", "t1");
"""


def scene(body: str):
    return run(SHELL + body, sources=("store", "shell"))


class TestThePaperclip:
    def test_a_video_goes_to_the_trimmer_and_a_picture_the_pictures_way(self):
        found = scene("""
            shell.stageFile = (file) => calls.push(["stageFile", file.name]);
            shell.picked({name: "beach.mp4", type: "video/mp4"});
            shell.picked({name: "photo.png", type: "image/png"});
            Promise.resolve().then(() => console.log(JSON.stringify(calls)));
        """)
        # The trimmer is told whose conversation it is, to say whether that character has
        # written down what it saw in the part chosen (mc_llm_media).
        assert found[0] == ["open", {"character": "Ada",
                                     "file": {"name": "beach.mp4", "type": "video/mp4"},
                                     "name": "beach.mp4"}]
        assert ["stageFile", "photo.png"] in found
        assert not any(call == ["stageFile", "beach.mp4"] for call in found)

    def test_a_video_picked_before_the_trimmer_loaded_says_to_reload(self):
        found = scene("""
            delete globalThis.mcVideoTrimmer;
            shell.stageFile = (file) => calls.push(["stageFile", file.name]);
            shell.picked({name: "beach.mp4", type: "video/mp4"});
            shell.picked({name: "photo.png", type: "image/png"});
            Promise.resolve().then(() => console.log(JSON.stringify(calls)));
        """)
        assert ["tell", "The video trimmer did not load. Reload the page.", "warn"] in found
        assert [call for call in found if call[0] == "stageFile"] == [["stageFile", "photo.png"]]


class TestStagingAVideo:
    def test_the_trimmers_clip_is_the_drafts_attachment_by_its_token(self):
        found = scene("""
            shell.stageVideo({file: {name: "beach.mp4"}, name: "beach.mp4"}).then((attached) => {
                console.log(JSON.stringify({attached, calls, KEY}));
            });
        """)
        attached = found["attached"]
        assert {key: attached[key] for key in ("state", "token", "kind", "name", "preview")} == {
            "state": "ready", "token": "clip-1", "kind": "video", "name": "beach.mp4",
            "preview": "data:image/jpeg;base64,AA"}
        assert attached["video"] == {"seconds": 20, "frames": 40, "tokens": 4522}
        assert found["calls"][0] == ["open", {"character": "Ada", "file": {"name": "beach.mp4"},
                                              "name": "beach.mp4"}]
        assert found["calls"][-1] == ["set", attached, found["KEY"]]

    def test_a_refusal_is_said_and_nothing_is_attached(self):
        found = scene("""
            globalThis.trimmed = {refused: "Video needs ffmpeg."};
            shell.stageVideo({file: {name: "a.mp4"}}).then((attached) => {
                console.log(JSON.stringify({attached, calls}));
            });
        """)
        assert found["attached"] is None
        assert ["tell", "Video needs ffmpeg.", "warn"] in found["calls"]
        assert not any(call[0] == "set" for call in found["calls"])

    def test_the_trimmer_closed_without_a_clip_attaches_nothing(self):
        found = scene("""
            globalThis.trimmed = null;
            shell.stageVideo({file: {name: "a.mp4"}}).then((attached) => {
                console.log(JSON.stringify({attached, calls}));
            });
        """)
        assert found["attached"] is None and not any(call[0] == "set" for call in found["calls"])

    def test_what_is_attached_already_is_replaced_only_when_asked(self):
        found = scene("""
            draft.attachment = {state: "ready", token: "picture-1"};
            globalThis.confirmAnswer = false;
            shell.stageVideo({file: {name: "a.mp4"}}).then((attached) => {
                console.log(JSON.stringify({attached, calls}));
            });
        """)
        assert found["attached"] is None
        assert found["calls"] == [["confirm", "Replace what is already attached to this message?"]]

    def test_an_attachment_that_failed_is_replaced_without_asking(self):
        """A picture whose upload failed is nothing to keep: the clip takes
        its place with no question asked."""
        found = scene("""
            draft.attachment = {state: "failed", token: "picture-1"};
            globalThis.confirmAnswer = false;
            shell.stageVideo({file: {name: "a.mp4"}}).then((attached) => {
                console.log(JSON.stringify({attached, calls, KEY}));
            });
        """)
        assert not any(call[0] == "confirm" for call in found["calls"])
        assert found["attached"]["token"] == "clip-1"
        assert found["calls"][-1] == ["set", found["attached"], found["KEY"]]

    def test_a_studio_says_its_own_lines(self):
        found = scene("""
            const said = [];
            globalThis.trimmed = {refused: "No video."};
            shell.stageVideo({wangp: {src: "/x"}}, (text, kind) => said.push([text, kind]))
                .then(() => console.log(JSON.stringify({said, calls})));
        """)
        assert found["said"] == [["No video.", "warn"]]
        assert not any(call[0] == "tell" for call in found["calls"])

    def test_without_the_trimmer_it_says_to_reload(self):
        found = scene("""
            delete globalThis.mcVideoTrimmer;
            shell.stageVideo({file: {name: "a.mp4"}}).then((attached) => {
                console.log(JSON.stringify({attached, calls}));
            });
        """)
        assert found["attached"] is None
        assert ["tell", "The video trimmer did not load. Reload the page.", "warn"] in found["calls"]


class TestTakingItOff:
    def test_the_cross_gives_the_staged_clip_up_on_the_server(self):
        found = scene("""
            draft.attachment = {state: "ready", token: "clip 1", kind: "video"};
            shell.dropAttachment(KEY);
            Promise.resolve().then(() => console.log(JSON.stringify({calls, KEY})));
        """)
        fetched = [call for call in found["calls"] if call[0] == "fetch"]
        assert fetched == [["fetch", "/model-chain/conversation/v2/attachments/clip%201", "DELETE",
                            {"x-mc-conversation-key": "k"}]]
        assert found["calls"][-1] == ["set", None, found["KEY"]]

    def test_nothing_staged_is_nothing_to_give_up(self):
        found = scene("""
            shell.dropAttachment();
            Promise.resolve().then(() => console.log(JSON.stringify(calls)));
        """)
        assert found == [["set", None, None]]


class TestTheChip:
    def test_a_clip_says_how_long_and_what_it_costs_and_its_cross_takes_it_off(self):
        found = scene("""
            shell.nodes = {chip: document.createElement("div")};
            shell.dropAttachment = (key) => calls.push(["drop", key === undefined ? null : key]);
            shell.renderChip({localId: "a", state: "ready", token: "clip-1", kind: "video",
                              name: "beach.mp4", preview: "data:image/jpeg;base64,AA",
                              video: {seconds: 20, frames: 40, tokens: 4522}});
            const chip = shell.nodes.chip;
            const said = chip.children.find((child) => child.className === "forge-assistant-chip-state");
            const image = chip.children.find((child) => child.className === "forge-assistant-thumb");
            const cross = chip.children.find((child) => child.className === "forge-assistant-icon-button");
            (cross.handlers.click || []).forEach((fn) => fn({}));
            console.log(JSON.stringify({kind: chip.dataset.kind, said: said.textContent, alt: image.alt,
                                        label: cross.getAttribute("aria-label"), calls}));
        """)
        assert found["kind"] == "video"
        assert found["said"] == "20 s video · about 4,522 tokens"
        assert found["alt"] == "beach.mp4"
        assert found["label"] == "Remove the attached video"
        assert found["calls"] == [["drop", None]]

    def test_a_short_clip_says_its_tenths(self):
        found = scene("""
            console.log(JSON.stringify([NS.videoWords({video: {seconds: 4.5, tokens: 906}}),
                                        NS.videoWords({video: {seconds: 12.25}}),
                                        NS.videoWords(null)]));
        """)
        assert found == ["4.5 s video · about 906 tokens", "12 s video", "0 s video"]

    def test_a_picture_is_still_a_picture(self):
        found = scene("""
            shell.nodes = {chip: document.createElement("div")};
            shell.renderChip({localId: "a", state: "ready", token: "p-1", name: "photo.png",
                              preview: "blob:x"});
            const chip = shell.nodes.chip;
            const said = chip.children.find((child) => child.className === "forge-assistant-chip-state");
            const cross = chip.children.find((child) => child.className === "forge-assistant-icon-button");
            console.log(JSON.stringify({kind: chip.dataset.kind, said: said.textContent,
                                        label: cross.getAttribute("aria-label")}));
        """)
        assert found == {"kind": "picture", "said": "Ready", "label": "Remove the attached image"}
