"""The Forge Assistant's half of Qwen4's Thinking mode, executed under node.

A reply that thinks streams its thinking before its answer (mc_llm_thinking).
The panel draws it folded above the answer -- "Thinking…" while the answer has
not begun, "Thinking" after -- as text, never Markdown or HTML, and keeps the
fold where the reader left it, open or shut, while the reply streams on. The
store takes the thinking from the server's progress beside the answer's text.
"""

from __future__ import annotations

from test_assistant_js import TRANSCRIPT, run

FOLD = """
const reply = (fields) => Object.assign({index: 1, role: "assistant", text: "Yes.",
                                         versions: ["Yes."], active: 0}, fields);

function said(node) {
    return node ? {tag: node.tagName, cls: node.className,
                   head: node.children[0] && node.children[0].textContent,
                   words: node.children[1] && node.children[1].textContent,
                   html: node.children[1] && node.children[1].innerHTML} : null;
}

// Enough of a DOM under a bubble for updateBubble: a class or a tag found
// among the descendants, a child put before another, a child's parent known.
function dom(node) {
    node.querySelector = (selector) => {
        const wanted = selector.startsWith(".")
            ? (found) => String(found.className || "").split(" ").includes(selector.slice(1))
            : (found) => found.tagName === selector.toUpperCase();
        const walk = (from) => {
            for (const child of from.children || []) {
                if (wanted(child)) return child;
                const deeper = walk(child);
                if (deeper) return deeper;
            }
            return null;
        };
        return walk(node);
    };
    node.insertBefore = (child, before) => {
        const at = node.children.indexOf(before);
        child.parentNode = node;
        if (at < 0) node.children.push(child);
        else node.children.splice(at, 0, child);
        return child;
    };
    Object.defineProperty(node, "firstChild", {configurable: true,
                                               get: () => node.children[0] || null});
    for (const child of node.children || []) {
        child.parentNode = node;
        dom(child);
    }
    return node;
}

const shell = Object.create(NS.Shell.prototype);
shell.settings = {bubbleWidth: 80};
shell.actions = () => document.createElement("div");
const classes = (node) => node.children.map((child) => child.className);
"""


class TestTheFold:
    def test_a_replys_thinking_is_folded_above_its_answer_as_text(self):
        found = run(FOLD + """
            console.log(JSON.stringify(said(NS.thinkingFold(
                reply({thinking: "<b>first</b> I look"})))));
        """)

        assert found == {"tag": "DETAILS", "cls": "forge-assistant-thinking",
                         "head": "Thinking", "words": "<b>first</b> I look", "html": ""}

    def test_while_the_answer_has_not_begun_it_says_so(self):
        found = run(FOLD + """
            console.log(JSON.stringify([
                said(NS.thinkingFold(reply({text: "", thinking: "hm", provisional: true}))).head,
                said(NS.thinkingFold(reply({text: "Ye", thinking: "hm", provisional: true}))).head,
                said(NS.thinkingFold(reply({text: "", thinking: "hm"}))).head]));
        """)

        assert found == ["Thinking…", "Thinking", "Thinking"]

    def test_nothing_for_a_reply_without_it_or_for_a_message_of_yours(self):
        found = run(FOLD + """
            console.log(JSON.stringify([
                NS.thinkingFold(reply({})), NS.thinkingFold(reply({thinking: "  "})),
                NS.thinkingFold({index: 0, role: "user", text: "Why?", thinking: "hm"})]));
        """)

        assert found == [None, None, None]

    def test_the_bubble_draws_it_first_and_the_answer_after(self):
        found = run(FOLD + """
            console.log(JSON.stringify([
                classes(shell.bubble(reply({thinking: "Let me see."}), {})),
                classes(shell.bubble(reply({}), {}))]));
        """)

        assert found[0][:2] == ["forge-assistant-thinking", "forge-assistant-text"]
        assert "forge-assistant-thinking" not in found[1]


class TestAReplyStreaming:
    def test_the_fold_follows_the_reply_and_stays_as_the_reader_left_it(self):
        found = run(FOLD + """
            const node = dom(shell.bubble(reply({text: "", thinking: "Let me",
                                                 provisional: true}), {}));
            const fold = node.querySelector(".forge-assistant-thinking");
            fold.open = true;                       // the reader opened it
            shell.updateBubble(node, reply({text: "Yes", thinking: "Let me see.",
                                            provisional: true}));
            const kept = node.querySelector(".forge-assistant-thinking");
            console.log(JSON.stringify({same: kept === fold, open: kept.open,
                                        head: kept.children[0].textContent,
                                        words: kept.children[1].textContent,
                                        order: classes(node).slice(0, 2)}));
        """)

        assert found["same"] is True and found["open"] is True
        assert found["head"] == "Thinking" and found["words"] == "Let me see."
        assert found["order"] == ["forge-assistant-thinking", "forge-assistant-text"]

    def test_thinking_that_arrives_after_the_bubble_is_put_above_the_answer(self):
        found = run(FOLD + """
            const node = dom(shell.bubble(reply({text: "", provisional: true}), {}));
            shell.updateBubble(node, reply({text: "", thinking: "Let me", provisional: true}));
            console.log(JSON.stringify({order: classes(node).slice(0, 2),
                                        head: node.children[0].children[0].textContent}));
        """)

        assert found == {"order": ["forge-assistant-thinking", "forge-assistant-text"],
                         "head": "Thinking…"}

    def test_a_reply_written_again_in_its_place_shows_its_thinking(self):
        """Regenerate or Continue writes into a reply already in the thread:
        the row there carries what the reply has thought so far."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            const rows = [];
            shell.bubble = (row) => { rows.push([row.index, row.text, row.thinking || "",
                                                 !!row.provisional]);
                return {dataset: {index: String(row.index)},
                        getBoundingClientRect: () => ({top: 0})}; };
            shell.updateBubble = () => {};
            shell.renderTranscript({
                conversation: {conversation: {revision: 3},
                               messages: [{index: 0, role: "user", text: "Why?",
                                           active: 0, versions: ["Why?"]},
                                          {index: 1, role: "assistant", text: "Because.",
                                           active: 0, versions: ["Because."]}]},
                selection: {epoch: "e1"}, unread: 0,
                operation: {terminal: false, text: "", thinking: "Let me", targetIndex: 1}});
            console.log(JSON.stringify(rows));
        """)

        assert found == [[0, "Why?", "", False], [1, "", "Let me", True]]

    def test_a_saved_reply_without_thinking_has_no_fold(self):
        found = run(FOLD + """
            const node = dom(shell.bubble(reply({text: "", thinking: "Let me",
                                                 provisional: true}), {}));
            shell.updateBubble(node, reply({text: "Other words."}));
            console.log(JSON.stringify(classes(node)));
        """)

        assert "forge-assistant-thinking" not in found

    def test_a_reply_that_has_only_thought_so_far_is_drawn(self):
        """Before its first word a thinking reply has no text; it is drawn all
        the same, with its thinking, and every new piece of it is drawn."""
        found = run(TRANSCRIPT + """
            const transcript = fakeTranscript();
            const shell = shellWith(transcript);
            const rows = [];
            shell.bubble = (row) => { rows.push(["built", row.thinking || "", !!row.provisional]);
                return {dataset: {index: String(row.index)},
                        getBoundingClientRect: () => ({top: 0})}; };
            shell.updateBubble = (node, row) => rows.push(["updated", row.thinking || ""]);
            const view = (thinking) => ({
                conversation: {conversation: {revision: 3},
                               messages: [{index: 0, role: "user", text: "Why?",
                                           active: 0, versions: ["Why?"]}]},
                selection: {epoch: "e1"}, unread: 0,
                operation: {terminal: false, text: "", thinking}});
            shell.renderTranscript(view("Let me"));
            shell.renderTranscript(view("Let me see."));
            console.log(JSON.stringify(rows));
        """)

        assert found == [["built", "", False], ["built", "Let me", True],
                         ["updated", ""], ["updated", "Let me see."]]


class TestTheStore:
    def test_the_progress_carries_the_thinking_beside_the_answer(self):
        found = run("""
            const store = new NS.Store();
            const seen = [];
            const note = (fields) => {
                const known = store.noteProgress(Object.assign({operation_id: "op1"}, fields),
                                                 "Ada/t1");
                seen.push([known.thinking || "", known.text]);
            };
            note({operation_seq: 2, phase: "preparing", status: "Thinking…",
                  generated_text: "", generated_thinking: "Let me"});
            note({operation_seq: 3, phase: "generating", generated_text: "Yes",
                  generated_thinking: "Let me see."});
            note({operation_seq: 4, phase: "generating", generated_text: "Yes."});
            console.log(JSON.stringify({seen, view: store.operationFor("Ada/t1").thinking}));
        """, sources=("store",))

        assert found["seen"] == [["Let me", ""], ["Let me see.", "Yes"], ["Let me see.", "Yes."]]
        assert found["view"] == "Let me see."
