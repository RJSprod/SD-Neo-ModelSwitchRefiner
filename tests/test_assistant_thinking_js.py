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

// The header's part with a class: its mark, its label or its count of words.
function part(fold, name) {
    const head = fold && fold.children[0];
    const found = head ? (head.children || []).find((child) => child.className === name) : null;
    return found ? found.textContent : null;
}

function said(node) {
    return node ? {tag: node.tagName, cls: node.className,
                   head: part(node, "forge-assistant-thinking-label"),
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

    def test_its_header_is_a_row_of_its_own_counting_the_words_and_made_shut(self):
        """2026-12-08: "Its too hard to tap it": the header is the whole top
        row -- a mark drawn by an element, the label, the words it holds -- and
        the box is made shut, its open or shut being the reader's
        (`keepFolds`); whether its reply is still being written is said on it."""
        found = run(FOLD + """
            const made = NS.thinkingFold(reply({text: "", thinking: "one two\\nthree",
                                                provisional: true}));
            const head = made.children[0];
            console.log(JSON.stringify({
                head: [head.tagName, head.className],
                parts: head.children.map((c) => [c.className, c.textContent,
                                                 c.getAttribute("aria-hidden")]),
                open: !!made.open, live: made.getAttribute("data-thinking"),
                done: NS.thinkingFold(reply({thinking: "a"})).getAttribute("data-thinking"),
                sizes: [NS.thinkingSize(""), NS.thinkingSize("one"),
                        NS.thinkingSize("a ".repeat(1234))]}));
        """)

        assert found["head"] == ["SUMMARY", "forge-assistant-thinking-head"]
        assert found["parts"] == [["forge-assistant-thinking-mark", "", "true"],
                                  ["forge-assistant-thinking-label", "Thinking…", None],
                                  ["forge-assistant-thinking-size", "3 words", None]]
        assert found["open"] is False
        assert found["live"] == "live" and found["done"] == "done"
        assert found["sizes"] == ["", "1 word", "1,234 words"]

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
            const first = {live: kept.getAttribute("data-thinking"),
                           size: part(kept, "forge-assistant-thinking-size")};
            shell.updateBubble(node, reply({text: "Yes.", thinking: "Let me see it."}));
            console.log(JSON.stringify({same: kept === fold, open: kept.open,
                                        head: part(kept, "forge-assistant-thinking-label"),
                                        words: kept.children[1].textContent,
                                        order: classes(node).slice(0, 2), first,
                                        live: kept.getAttribute("data-thinking"),
                                        size: part(kept, "forge-assistant-thinking-size")}));
        """)

        assert found["same"] is True and found["open"] is True
        assert found["head"] == "Thinking" and found["words"] == "Let me see it."
        assert found["order"] == ["forge-assistant-thinking", "forge-assistant-text"]
        assert found["first"] == {"live": "live", "size": "3 words"}
        assert found["live"] == "done" and found["size"] == "4 words"

    def test_thinking_that_arrives_after_the_bubble_is_put_above_the_answer(self):
        found = run(FOLD + """
            const node = dom(shell.bubble(reply({text: "", provisional: true}), {}));
            shell.updateBubble(node, reply({text: "", thinking: "Let me", provisional: true}));
            console.log(JSON.stringify({order: classes(node).slice(0, 2),
                                        head: part(node.children[0],
                                                   "forge-assistant-thinking-label")}));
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


# Boxes in a transcript, as `keepFolds` and `pressFold` meet them: each in a
# bubble with its reply's index, its words in a box of their own that scrolls,
# its header where a press lands. Opening it moves its header up 40 px, as the
# words drawn below it push the transcript's content.
KEEP = """
globalThis.localStorage = {
    store: {},
    getItem(key) { return this.store[key] === undefined ? null : this.store[key]; },
    setItem(key, value) { this.store[key] = String(value); },
};

function box(index, words, live) {
    const text = {className: "forge-assistant-thinking-text", textContent: words,
                  scrollTop: 0, scrollHeight: 900, clientHeight: 300,
                  classList: {contains: (name) => name === "forge-assistant-thinking-text"}};
    const head = {tagName: "SUMMARY", top: 100,
                  closest: (selector) => (selector.split(",").map((s) => s.trim())
                      .includes("summary") ? head : null),
                  getBoundingClientRect: () => ({top: head.top})};
    const bubble = {dataset: {index: String(index)}};
    let open = false;
    const fold = {tagName: "DETAILS", head, text, bubble,
                  attrs: {"data-thinking": live ? "live" : "done"},
                  classList: {contains: (name) => name === "forge-assistant-thinking"},
                  getAttribute(name) {
                      return this.attrs[name] === undefined ? null : this.attrs[name]; },
                  querySelector: (selector) => (selector === ".forge-assistant-thinking-text"
                      ? text : null),
                  closest: (selector) => (selector === ".forge-assistant-bubble" ? bubble : null)};
    Object.defineProperty(fold, "open", {get: () => open,
                                         set: (value) => { open = !!value;
                                                           head.top = open ? 60 : 100; }});
    head.parentNode = fold;
    text.parentNode = fold;
    return fold;
}

const transcript = {scrollTop: 500, scrollHeight: 2000, clientHeight: 400, shown: [],
                    querySelectorAll(selector) {
                        return selector === "details.forge-assistant-thinking" ? this.shown : []; },
                    contains(node) { return this.shown.includes(node); }};
const shell = Object.create(NS.Shell.prototype);
shell.nodes = {transcript};
shell.foldThread = "Ada/t1";
shell.following = true;
let followed = 0;
shell.followNow = () => { followed += 1; };
shell.noteScroll = () => {};
shell.showJumpNow = () => {};

// The transcript drawn again with these boxes, as `renderTranscript` does.
function draw(...folds) {
    transcript.shown = folds;
    shell.keepFolds(transcript);
    return folds;
}

function press(fold) {
    const event = {target: fold.head, prevented: false, stopped: false,
                   preventDefault() { this.prevented = true; },
                   stopPropagation() { this.stopped = true; }};
    const taken = shell.pressFold(event);
    return {taken, prevented: event.prevented, stopped: event.stopped};
}
"""


class TestTheBoxAsTheReaderLeftIt:
    """2026-12-08: "it should stay open when I open it. The box closes while an
    active reply is being written." The panel makes a bubble again when its
    reply is saved and when the thread moves on, and every copy of the box was
    made shut."""

    def test_a_box_opened_stays_open_through_every_copy_of_its_reply(self):
        found = run(KEEP + """
            const [first] = draw(box(1, "Let me", true));
            const before = first.open;
            const pressed = press(first);
            const [second] = draw(box(1, "Let me see what", true));
            const [saved] = draw(box(1, "Let me see what they want.", false));
            const [later] = draw(box(1, "Let me see what they want.", false));
            console.log(JSON.stringify({before, pressed, wanted: localStorage.store,
                                        open: [first.open, second.open, saved.open, later.open]}));
        """)

        assert found["before"] is False, "no box was ever opened in this browser"
        assert found["pressed"] == {"taken": True, "prevented": True, "stopped": True}
        assert found["wanted"] == {"forge-assistant:thinking-open": "open"}
        assert found["open"] == [True, True, True, True]

    def test_a_new_reply_starts_as_the_reader_last_left_one(self):
        """Open since the last one was opened, so the thinking of every reply
        after it can be watched as it comes; shut once one is shut again. A
        reply already written when it is first drawn starts shut."""
        found = run(KEEP + """
            press(draw(box(1, "First thoughts", true))[0]);
            const [next, written] = draw(box(3, "Second thoughts", true),
                                         box(5, "Written long ago", false));
            const started = next.open;
            press(next);
            const [after] = draw(box(7, "Third thoughts", true));
            console.log(JSON.stringify({started, opened: next.open, written: written.open,
                                        after: after.open, wanted: localStorage.store}));
        """)

        assert found["started"] is True, "the last box was left open"
        assert found["written"] is False
        assert found["opened"] is False, "the press shut it"
        assert found["after"] is False
        assert found["wanted"] == {"forge-assistant:thinking-open": "shut"}

    def test_another_reply_at_the_same_place_starts_afresh(self):
        """A box at the same index with other words at its start is another
        reply's (a message deleted above it); one being written again after it
        was written (Regenerate, Continue) is a new reply, which starts as the
        reader last left one -- here shut."""
        found = run(KEEP + """
            press(draw(box(1, "Let me see what they want.", false))[0]);
            const [other] = draw(box(1, "Something else entirely.", false));
            press(draw(box(1, "Let me see what they want.", false))[0]);
            localStorage.setItem("forge-assistant:thinking-open", "shut");
            const [again] = draw(box(1, "Let me see what they want.", true));
            console.log(JSON.stringify({other: other.open, again: again.open}));
        """)

        assert found == {"other": False, "again": False}

    def test_a_box_belongs_to_its_thread(self):
        """A branch is another thread with the same replies at the same
        indexes: its boxes start as a written reply's does, shut, and the first
        thread's are as the reader left them when it is drawn again."""
        found = run(KEEP + """
            press(draw(box(1, "Long ago.", false))[0]);
            shell.foldThread = "Ada/t2";
            const [branch] = draw(box(1, "Long ago.", false));
            shell.foldThread = "Ada/t1";
            const [back] = draw(box(1, "Long ago.", false));
            console.log(JSON.stringify({branch: branch.open, back: back.open,
                                        wanted: localStorage.store}));
        """)

        assert found == {"branch": False, "back": True,
                         "wanted": {"forge-assistant:thinking-open": "open"}}

    def test_the_header_stays_under_the_finger_and_a_followed_reply_is_followed(self):
        """Opened, a box pushes what is below it; the header stays where it
        was under the finger -- the transcript moved by what the header moved
        -- unless it is a reply being written that the transcript follows,
        whose newest thinking stays in view."""
        found = run(KEEP + """
            const [written] = draw(box(1, "Long ago.", false));
            shell.following = false;
            const top = transcript.scrollTop;
            press(written);
            const kept = transcript.scrollTop - top;
            localStorage.setItem("forge-assistant:thinking-open", "shut");
            const [live] = draw(box(3, "Now.", true));
            shell.following = true;
            followed = 0;
            press(live);
            console.log(JSON.stringify({kept, followed, live: live.open}));
        """)

        assert found["kept"] == -40, "the header stays put: the content moved 40 px"
        assert found["followed"] == 1 and found["live"] is True

    def test_its_words_follow_the_newest_unless_the_reader_scrolled_them(self):
        found = run(KEEP + """
            const [first] = draw(box(1, "Let me", true));
            press(first);
            const following = first.text.scrollTop;
            first.text.scrollTop = 120;
            shell.scrolledFold({target: first.text});
            const [second] = draw(box(1, "Let me see", true));
            const held = second.text.scrollTop;
            second.text.scrollTop = 600;
            shell.scrolledFold({target: second.text});
            const [third] = draw(box(1, "Let me see it", true));
            console.log(JSON.stringify({following, held, again: third.text.scrollTop}));
        """)

        assert found == {"following": 900, "held": 120, "again": 900}

    def test_a_written_replys_thinking_opened_is_read_from_its_beginning(self):
        """Whether it was first drawn written, or written while its box was
        shut -- when its words were followed to their end."""
        found = run(KEEP + """
            const [written] = draw(box(1, "Long ago.", false));
            written.text.scrollTop = 400;
            press(written);
            localStorage.setItem("forge-assistant:thinking-open", "shut");
            draw(box(3, "Let me", true));
            const [watched] = draw(box(3, "Let me see it all.", false));
            const shut = watched.open;
            press(watched);
            console.log(JSON.stringify({written: written.text.scrollTop, shut,
                                        watched: [watched.open, watched.text.scrollTop]}));
        """)

        assert found == {"written": 0, "shut": False, "watched": [True, 0]}

    def test_a_press_on_the_header_is_no_tap_on_the_message(self):
        """The press is the box's: `tapBubble` leaves a press inside a header
        alone, as it does a press on a button."""
        found = run(KEEP + """
            const inside = {closest: (selector) => (selector.indexOf("summary") >= 0 ? {} : null)};
            console.log(JSON.stringify(shell.tapBubble({target: inside})));
        """)

        assert found is False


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
