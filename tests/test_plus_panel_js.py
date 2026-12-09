"""Conversation+ in the Forge Assistant's own files: the ⋯ menu, the store and the panel.

``tests/test_plus_page.py`` runs Conversation+'s page script against a stand-in of the
store and the shell. These run the real shell and store in node (the harness of
``tests/test_assistant_js.py``) for the three things Conversation+ changed in them
(docs/22 §3.72): the ⋯ menu draws Conversation+'s Macros group after Composer, the
store looks while only Conversation+ shows the conversation, and the panel stands
aside over LLM Studio while Conversation+ is the tab's mode, as it does for
Conversation.
"""
from __future__ import annotations

from test_assistant_js import PICKER, pytestmark, run  # noqa: F401

MENU = PICKER + """
const shell = picker();
shell.state.freeFloat = false;
shell.host.listUtilities = () => [];
const labels = () => shell.utilityItems().map((i) => i.textContent);
const entry = (text) => { const node = document.createElement("button"); node.textContent = text; return node; };
"""


class TestTheMenu:
    def test_conversation_plus_draws_its_group_after_composer_for_the_tab_on_screen(self):
        found = run(MENU + """
            const asked = [];
            NS.plus = {menuItems(given, workspace) {
                asked.push([given === shell, workspace]);
                return [given.groupLabel("Macros"), entry("Snapshot as macro")];
            }};
            console.log(JSON.stringify({labels: labels(), asked}));
        """, sources=("shell",))

        assert found["labels"][:10] == ["Chat · Ada", "New thread", "Threads", "More",
                                        "Composer", "Auto Attach", "Pictures", "Send to Generate",
                                        "Macros", "Snapshot as macro"]
        assert found["labels"][10] == "Panel"
        assert found["asked"] == [[True, "tab_txt2img"]]

    def test_without_conversation_plus_the_menu_is_as_it_was(self):
        found = run(MENU + """
            delete NS.plus;
            console.log(JSON.stringify(labels()));
        """, sources=("shell",))

        assert "Macros" not in found
        assert found[7:9] == ["Send to Generate", "Panel"]

    def test_an_entry_that_throws_costs_the_group_and_nothing_else(self):
        found = run(MENU + """
            const warned = [];
            console.warn = (...args) => warned.push(String(args[0]));
            NS.plus = {menuItems() { throw new Error("broken"); }};
            console.log(JSON.stringify({labels: labels(), warned}));
        """, sources=("shell",))

        assert "Macros" not in found["labels"]
        assert found["labels"][7:9] == ["Send to Generate", "Panel"]
        assert found["warned"] == ["Forge Assistant: Conversation+'s menu entry could not be drawn"]


class TestTheStoreLooksWhileConversationPlusShows:
    def test_the_idle_look_goes_on_while_only_conversation_plus_shows_the_conversation(self):
        """The panel, the studio and Conversation+ each say whether they show the
        conversation, and none takes back another's word."""
        found = run("""
            const store = new NS.Store();
            store.ready = true;
            store.asleep = false;
            const seen = [];
            const note = (what) => seen.push([what, !!store._lookTimer, store.onScreen()]);
            store.setShown(false);
            note("panel away");
            store.setPlusShown(true);
            note("plus shows");
            store.setShown(false);
            store.setStudioShown(false);
            note("panel and studio away again");
            store.setPlusShown(false);
            note("plus gone");
            store.setStudioShown(true);
            note("studio shows");
            store.setPlusShown(false);
            note("plus gone again");
            console.log(JSON.stringify(seen));
        """, sources=("store",))

        assert found == [["panel away", False, False], ["plus shows", True, True],
                         ["panel and studio away again", True, True], ["plus gone", False, False],
                         ["studio shows", True, True], ["plus gone again", True, True]]


class TestThePanelStandsAside:
    def test_over_llm_studio_it_stands_aside_for_conversation_plus_as_for_conversation(self):
        found = run("""
            const shell = Object.create(NS.Shell.prototype);
            const suppressed = document.createElement("div");
            shell.nodes = {suppressed, selector: null, transcript: null, composer: null, context: null,
                           status: null, retry: null};
            const aside = (mode, workspace, anyway) => {
                shell.state = {showAnyway: !!anyway};
                shell.activeWorkspace = workspace;
                shell.store = {snapshot: () => ({mode})};
                shell.applySuppression();
                return !suppressed.hidden;
            };
            console.log(JSON.stringify({
                plus: aside("plus", "tab_llm_studio"),
                chat: aside("chat", "tab_llm_studio"),
                prompt: aside("prompt", "tab_llm_studio"),
                elsewhere: aside("plus", "tab_txt2img"),
                anyway: aside("plus", "tab_llm_studio", true),
            }));
        """, sources=("shell",))

        assert found == {"plus": True, "chat": True, "prompt": False, "elsewhere": False,
                         "anyway": False}
