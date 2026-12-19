"""The Forge Assistant's half of which pictures the model sees, executed under node.

"Please for vision capable models, i need an option that lets the model see all
images in a thread, or just the last one ive shared. By default, it should be
just the last ... as well in the flyout menu "..." somewhere near the auto attach
image option" -- and "make sure the image attachment is always there visible so
it does not get mistakenly attached" (2026-12-06).

The ⋯ menu's Composer group gains Pictures, beside Auto Attach: the last one or
every one, the thread's own checked, and the pictures in view put out of it or
those out of view brought back, each through the store's ``set_pictures``. In
the toolbar, a few quiet words say which of the thread's earlier pictures go
with the next message -- "All 17 previous pictures included" -- and a press on
them opens ⋯ → Pictures; a chip of their thumbnails with a ✕ stood over the
draft until 2026-12-07 ("Images that are previous in the conversation dont need
that wide strip line. Maybe a very subtle hint somewhere"). Over the draft, a
chip shows what Auto Attach takes on Send, with a ✕ that leaves that picture
out.
"""

from __future__ import annotations

import json

from test_assistant_js import run
from test_assistant_v2_js import GALLERY

HARNESS = GALLERY + """
const made = (tag) => document.createElement(tag);
const clearing = (node) => {
    Object.defineProperty(node, "innerHTML", {get: () => "",
                                              set: (v) => { if (!v) node.children.length = 0; }});
    return node;
};
const shell = Object.create(NS.Shell.prototype);
shell.state = {autoAttach: false, panelOpen: true, conversationExpanded: true};
shell.autoSent = new Map();
shell.autoSkipped = new Map();
shell.autoPicture = null;
shell.disposers = [];
shell.host = {listUtilities: () => [], openOnly() {}, getActiveWorkspace: () => "tab_txt2img"};
let pictures = __PICTURES__;
const view = {selection: {character: "Ada", thread: "t1", epoch: "e1"},
              draft: {text: "", attachment: null}, capabilities: {vision: true},
              conversation: {conversation: {title: "Harbour"},
                             context: {used: 1, limit: 8192, exact: true, pictures},
                             messages: [{index: 0, role: "user",
                                         attachment: {url: "/p/a", available: true}},
                                        {index: 1, role: "assistant", attachment: null},
                                        {index: 2, role: "user",
                                         attachment: {url: "/p/c", available: true}},
                                        {index: 3, role: "assistant", attachment: null}]}};
const sent = [];
const fetched = [];
let answer = {ok: true};
shell.store = {
    snapshot: () => view,
    setPictures(values) { sent.push(values); return Promise.resolve(answer); },
    refresh() { sent.push("refresh"); return Promise.resolve(null); },
    picture(url) { fetched.push(url); return Promise.resolve("blob:" + url); },
};
const told = [];
shell.tell = (text, kind) => told.push([text, kind]);
const menu = made("div");
menu.hidden = true;
Object.defineProperty(menu, "innerHTML", {get: () => "", set: () => { menu.children = []; }});
menu.querySelectorAll = (selector) => menu.children
    .filter((c) => (c.className || "").indexOf("forge-assistant-picture-choice") >= 0);
shell.nodes = {menu, picker: made("button"), utilities: made("button"),
               seen: clearing(made("div")), autoChip: clearing(made("div"))};
shell.place = () => {};
shell.menuHandle = {};
const settle = async () => { for (let turn = 0; turn < 20; turn += 1) await Promise.resolve(); };
const press = (item) => (item.handlers.click || []).forEach((fn) => fn({}));
const labels = () => menu.children.map((c) => c.textContent);
const find = (cls) => menu.children.find((c) => (c.className || "").indexOf(cls) >= 0);
const describe = (node) => ({hidden: node.hidden,
                             said: node.children.map((c) => c.textContent).filter(Boolean),
                             thumbs: node.children.length
                                 ? (node.children[0].children || []).length : 0});
// The toolbar's line: what it says, what it tells a pointer and a screen
// reader, and whether it drew any picture.
const part = (node, name) => node.children.find((c) => c.className === name);
const line = (node) => ({hidden: node.hidden, choice: node.dataset.choice || null,
                         words: node.children.length
                             ? [(part(node, "forge-assistant-seen-words") || {}).textContent]
                             : [],
                         count: (part(node, "forge-assistant-seen-count") || {}).textContent
                             || null,
                         title: node.title || null, label: node.getAttribute("aria-label"),
                         pictures: node.children.filter((c) => c.tagName === "IMG").length});
"""

LAST = {"choice": "last", "chosen": False, "default": "last", "in_view": [2],
        "out_of_view": 0, "sight": 0}


def scene(scenario: str, pictures=None) -> dict:
    found = HARNESS.replace("__PICTURES__", json.dumps(LAST if pictures is None else pictures))
    return run(found + scenario, sources=("shell", "store"))


class TestTheMenuEntry:
    def test_it_sits_beside_auto_attach_and_says_the_choice(self):
        found = scene("""
            const all = shell.utilityItems().map((i) => i.textContent);
            const entry = shell.picturesItem();
            console.log(JSON.stringify({near: all.slice(all.indexOf("Auto Attach"),
                                                        all.indexOf("Auto Attach") + 2),
                                        sub: entry.children.map((c) => c.textContent),
                                        popup: entry.getAttribute("aria-haspopup"),
                                        disabled: entry.disabled}));
        """)

        assert found["near"] == ["Auto Attach", "Pictures"]
        assert found["sub"] == ["The last one"]
        assert found["popup"] == "menu" and found["disabled"] is False

    def test_it_says_every_one_and_how_many_are_out_of_view(self):
        found = scene("""
            console.log(JSON.stringify(shell.picturesItem().children.map((c) => c.textContent)));
        """, pictures=dict(LAST, choice="every", chosen=True, out_of_view=2))

        assert found == ["Every one · 2 out of view"]

    def test_without_a_conversation_there_is_nothing_to_choose_for(self):
        found = scene("""
            view.selection.thread = "";
            const entry = shell.picturesItem();
            console.log(JSON.stringify({disabled: entry.disabled, title: entry.title}));
        """)

        assert found == {"disabled": True, "title": "Choose a conversation first"}


class TestTheSubmenu:
    def test_it_offers_the_three_with_the_thread_s_checked_and_says_whose_it_is(self):
        found = scene("""
            press(shell.picturesItem());
            console.log(JSON.stringify({which: menu.dataset.which, listed: labels(),
                checked: menu.querySelectorAll().map((row) => [row.textContent,
                    row.getAttribute("aria-checked"), row.getAttribute("role")])}));
        """)

        assert found["which"] == "pictures"
        assert found["listed"][:2] == ["‹ Back", "Pictures the model sees"]
        assert found["checked"] == [["Only with its message", "false", "menuitemradio"],
                                    ["The last one", "true", "menuitemradio"],
                                    ["Every one", "false", "menuitemradio"]]
        assert "Setup’s default, until this conversation chooses." in found["listed"]
        assert "Stop showing the picture in view" in found["listed"]

    def test_a_choice_is_sent_checked_at_once_and_said(self):
        found = scene("""
            shell.showMenu("pictures");
            const every = menu.querySelectorAll()[2];
            press(every);
            const checkedAtOnce = every.getAttribute("aria-checked");
            await settle();
            console.log(JSON.stringify({sent, checkedAtOnce, told}));
        """)

        assert found["sent"] == [{"pictures": "every"}, "refresh"]
        assert found["checkedAtOnce"] == "true"
        assert found["told"] == [["The model sees every picture in this conversation.", "info"]]

    def test_the_pictures_in_view_go_out_of_it_and_those_out_come_back(self):
        found = scene("""
            shell.showMenu("pictures");
            press(find("forge-assistant-pictures-away"));
            await settle();
            shell.showMenu("pictures");
            press(find("forge-assistant-pictures-back"));
            await settle();
            console.log(JSON.stringify({sent, back: find("forge-assistant-pictures-back")
                                                       .textContent}));
        """, pictures=dict(LAST, out_of_view=2))

        assert found["sent"] == [{"sight": "now"}, "refresh", {"sight": "all"}, "refresh"]
        assert found["back"] == "Show again (2 out of view)"

    def test_a_thread_that_chose_is_not_told_it_follows_setup_and_none_in_view_offers_none(
            self):
        found = scene("""
            shell.showMenu("pictures");
            console.log(JSON.stringify(labels()));
        """, pictures=dict(LAST, chosen=True, in_view=[]))

        assert not any("default" in label for label in found)
        assert not any(label.startswith("Stop showing") for label in found)
        assert not any(label.startswith("Show again") for label in found)

    def test_in_a_conversation_plus_thread_the_choice_is_shown_fixed_and_says_why(self):
        """2026-12-19: Conversation+ shows a picture only with its message, whatever a
        thread chose; the choice is there, ticked, and nothing is sent on a press."""
        found = scene("""
            shell.showMenu("pictures");
            const rows = menu.querySelectorAll();
            press(rows[2]);
            await settle();
            console.log(JSON.stringify({listed: labels(), sent,
                checked: rows.map((row) => [row.textContent, row.getAttribute("aria-checked"),
                                            row.disabled === true,
                                            row.getAttribute("aria-disabled")])}));
        """, pictures=dict(LAST, choice="message", chosen=True, in_view=[], plus=True))

        assert found["checked"] == [["Only with its message", "true", True, "true"],
                                    ["The last one", "false", True, "true"],
                                    ["Every one", "false", True, "true"]]
        assert found["sent"] == []
        assert any(label.startswith("Conversation+ shows the model a picture only with its "
                                    "message") for label in found["listed"])
        assert not any("default" in label for label in found["listed"])

    def test_a_refusal_is_said(self):
        found = scene("""
            answer = {ok: false, error: {message: "pictures must be last or every."}};
            shell.choosePictures({pictures: "every"});
            await settle();
            console.log(JSON.stringify(told));
        """)

        assert found == [["pictures must be last or every.", "warn"]]


class TestTheLineInTheToolbar:
    def test_under_the_last_one_it_says_the_last_picture_is_included(self):
        found = scene("""
            shell.renderSeen(view);
            await settle();
            console.log(JSON.stringify(Object.assign(line(shell.nodes.seen), {fetched})));
        """)

        said = ("The model sees this conversation's last picture with your next message "
                "too. ⋯ → Pictures changes it.")
        assert found == {"hidden": False, "choice": "last", "words": ["Last picture included"],
                         "count": "1", "title": said, "label": said, "pictures": 0,
                         "fetched": []}

    def test_every_one_says_how_many_and_draws_none_of_them(self):
        found = scene("""
            shell.renderSeen(view);
            await settle();
            console.log(JSON.stringify(Object.assign(line(shell.nodes.seen), {fetched})));
        """, pictures=dict(LAST, choice="every", in_view=[0, 2]))

        assert found["words"] == ["All 2 previous pictures included"]
        # The count alone, for a toolbar with no room for the words (style.css).
        assert found["count"] == "2"
        assert found["choice"] == "every"
        assert found["title"].startswith("The model sees all 2 of this conversation's earlier "
                                         "pictures with your next message too.")
        assert found["pictures"] == 0 and found["fetched"] == []

    def test_one_earlier_picture_under_every_one(self):
        found = scene("""
            shell.renderSeen(view);
            console.log(JSON.stringify(line(shell.nodes.seen).words));
        """, pictures=dict(LAST, choice="every", in_view=[2]))

        assert found == ["Previous picture included"]

    def test_a_press_opens_the_pictures_submenu(self):
        """Where the choice is, and Stop showing puts them out of view."""
        found = scene("""
            const opened = [];
            shell.host.openOnly = (handle) => opened.push(handle === shell.menuHandle);
            shell.openPictures();
            console.log(JSON.stringify({which: menu.dataset.which, owner: menu.dataset.owner,
                expanded: shell.nodes.utilities.getAttribute("aria-expanded"), opened,
                listed: labels().slice(0, 2), sent}));
        """)

        assert found == {"which": "pictures", "owner": "utilities", "expanded": "true",
                         "opened": [True], "listed": ["‹ Back", "Pictures the model sees"],
                         "sent": []}

    def test_nothing_in_view_draws_nothing(self):
        found = scene("""
            shell.renderSeen(view);
            console.log(JSON.stringify(describe(shell.nodes.seen)));
        """, pictures=dict(LAST, in_view=[]))

        assert found["hidden"] is True and found["said"] == []

    def test_a_picture_in_the_draft_takes_the_last_one_s_place(self):
        """Under "the last one" the picture about to be sent is the newest, so
        the one in view goes; under "every one" both go, and the line stays."""
        found = scene("""
            view.draft.attachment = {localId: "x", state: "ready"};
            shell.renderSeen(view);
            const last = shell.nodes.seen.hidden;
            pictures.choice = "every";
            shell.renderSeen(view);
            console.log(JSON.stringify({last, every: shell.nodes.seen.hidden}));
        """)

        assert found == {"last": True, "every": False}

    def test_it_is_written_only_when_what_it_says_changed(self):
        """Every render calls it, a streamed reply once a frame."""
        found = scene("""
            const words = () => shell.nodes.seen.children
                .find((c) => c.className === "forge-assistant-seen-words");
            shell.renderSeen(view);
            const first = words();
            shell.renderSeen(view);
            const same = words() === first;
            pictures.in_view = [0, 2];
            pictures.choice = "every";
            shell.renderSeen(view);
            console.log(JSON.stringify({same, redrawn: words() !== first,
                                        now: words().textContent}));
        """)

        assert found == {"same": True, "redrawn": True,
                         "now": "All 2 previous pictures included"}

    def test_it_sits_in_the_toolbar_before_send_and_a_press_on_it_opens_pictures(self):
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            shell.settings = {label: "Forge Assistant", bubbleWidth: 80};
            shell.state = {conversationExpanded: false};
            shell.nodes = {root: {appendChild() {}}};
            shell.disposers = [];
            shell.host = {registerMenu: () => () => undefined,
                          getActiveWorkspace: () => "tab_txt2img", listWorkspaces: () => []};
            shell.place = () => undefined;
            shell.buildPanel();
            let opened = 0;
            shell.openPictures = () => { opened += 1; };
            const seen = shell.nodes.seen;
            (seen.handlers.click || []).forEach((fn) => fn({}));
            console.log(JSON.stringify({
                row: shell.nodes.toolbar.children.map((c) => c.className),
                composer: shell.nodes.composer.children.map((c) => c.className),
                line: shell.nodes.toolbar.children
                    .find((c) => c.className === "forge-assistant-seen-line")
                    .children.map((c) => c.className),
                tag: seen.tagName, type: seen.type, hidden: seen.hidden, opened}));
        """, sources=("shell",))

        row = found["row"]
        assert row.index("forge-assistant-seen-line") < next(
            index for index, name in enumerate(row) if "forge-assistant-send" in name)
        assert found["line"] == ["forge-assistant-seen"]
        # Not over the draft, where its chip stood.
        assert "forge-assistant-seen" not in " ".join(found["composer"])
        assert found["tag"] == "BUTTON" and found["type"] == "button"
        assert found["hidden"] is True and found["opened"] == 1


class TestAutoAttachIsShownBeforeSend:
    SETUP = """
        shell.state.autoAttach = true;
        const shownIn = {[SELECTED]: picture("/file=/out/7.png")};
        gallery("txt2img_gallery", shownIn);
    """

    def test_off_it_draws_nothing(self):
        found = scene(self.SETUP + """
            shell.state.autoAttach = false;
            shell.renderAutoChip(view);
            console.log(JSON.stringify(describe(shell.nodes.autoChip)));
        """)

        assert found["hidden"] is True

    def test_on_it_shows_the_picture_send_will_take_and_its_cross_leaves_it_out(self):
        found = scene(self.SETUP + """
            shell.renderAutoChip(view);
            const node = shell.nodes.autoChip;
            const before = {hidden: node.hidden, src: node.children[0].src,
                            said: node.children[1].textContent};
            press(node.children[2]);
            const after = {hidden: node.hidden, attaches: shell.autoAttachable(view)};
            console.log(JSON.stringify({before, after}));
        """)

        assert found["before"] == {"hidden": False, "src": "/file=/out/7.png",
                                   "said": "Auto Attach · from txt2img · goes with Send"}
        assert found["after"] == {"hidden": True, "attaches": {}}

    def test_another_picture_in_the_gallery_is_shown_again(self):
        found = scene(self.SETUP + """
            shell.renderAutoChip(view);
            press(shell.nodes.autoChip.children[2]);
            shownIn[SELECTED] = picture("/file=/out/8.png");
            shell.renderAutoChip(view);
            console.log(JSON.stringify({hidden: shell.nodes.autoChip.hidden,
                                        src: shell.nodes.autoChip.children[0].src}));
        """)

        assert found == {"hidden": False, "src": "/file=/out/8.png"}

    def test_while_it_will_attach_one_the_last_one_in_view_is_not_said(self):
        found = scene(self.SETUP + """
            shell.renderAutoChip(view);
            shell.renderSeen(view);
            console.log(JSON.stringify({auto: shell.nodes.autoChip.hidden,
                                        seen: shell.nodes.seen.hidden}));
        """)

        assert found == {"auto": False, "seen": True}

    def test_the_gallery_is_watched_once_and_redraws_the_chips(self):
        found = scene(self.SETUP + """
            const observed = [];
            let callback = null;
            globalThis.MutationObserver = function (fn) {
                callback = fn;
                return {observe(node, options) { observed.push(options.attributeFilter); },
                        disconnect() {}};
            };
            shell.renderAutoChip(view);
            shell.renderAutoChip(view);
            shownIn[SELECTED] = picture("/file=/out/9.png");
            callback([]);
            console.log(JSON.stringify({observed, src: shell.nodes.autoChip.children[0].src,
                                        disposers: shell.disposers.length}));
        """)

        assert found["observed"] == [["class", "src"]]
        assert found["src"] == "/file=/out/9.png"
        assert found["disposers"] == 1


class TestEveryRenderDrawsThem:
    def test_through_the_panel_s_own_render_and_auto_attach_s_first(self):
        """A chip drawn by a function nothing calls is no chip; and the chip of
        the pictures in view asks whether Auto Attach will take the last one's
        place, so Auto Attach's is drawn first in the same render."""
        found = scene(TestAutoAttachIsShownBeforeSend.SETUP + """
            const node = () => document.createElement("div");
            Object.assign(shell.nodes, {root: node(), unread: node(), input: node(),
                                        send: node(), stop: node()});
            ["renderChip", "renderAutoAttach", "renderReadAloud", "renderEmotion",
             "renderContext", "renderStart", "renderTranscript", "renderStatus",
             "applySuppression", "grow"].forEach((name) => { shell[name] = () => {}; });
            shell.canSend = () => false;
            Object.assign(view, {unreadTotal: 0, speech: {}, operation: null});
            shell.render(view);
            const first = {auto: shell.nodes.autoChip.hidden, seen: shell.nodes.seen.hidden};
            shell.state.autoAttach = false;
            shell.render(view);
            console.log(JSON.stringify({first, then: {auto: shell.nodes.autoChip.hidden,
                                                      seen: shell.nodes.seen.hidden}}));
        """)

        assert found == {"first": {"auto": False, "seen": True},
                         "then": {"auto": True, "seen": False}}


class TestTheStore:
    def test_it_sends_only_what_it_was_given_and_asks_for_no_revision(self):
        found = run("""
            const store = Object.create(NS.Store.prototype);
            store.envelope = (action, extra) => ({action, expected_revision:
                extra.expected_revision, payload: null});
            const sent = [];
            store.send = (envelope) => { sent.push(envelope); return Promise.resolve({ok: true}); };
            store.setPictures({pictures: "every"});
            store.setPictures({sight: "now"});
            store.setPictures({pictures: "some", sight: "later"});
            console.log(JSON.stringify(sent));
        """, sources=("store",))

        assert found == [
            {"action": "set_pictures", "expected_revision": None,
             "payload": {"pictures": "every"}},
            {"action": "set_pictures", "expected_revision": None, "payload": {"sight": "now"}},
            {"action": "set_pictures", "expected_revision": None, "payload": {}}]
