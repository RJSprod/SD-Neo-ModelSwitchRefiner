/*
 * @bbox: a picture's boxes, drawn over it in a Conversation+ reply and moved by hand
 * (docs/28-conversation-plus.md).
 *
 * Asked for on 2026-12-28: "if that image was made with a box prompt, I can visualize and
 * directly move around the box ! It would them have an apply and generate button. The UI
 * needs to also support our full view of up style the menus have, different colored our
 * highlighted boxes, easy to move and option to lock or group in the editor"; "I can drop a
 * box prompt and the LLM has to come up with a box description that matches the detail and
 * style of others"; and "I would like to have to provide an input prompt for every new bbox
 * I draw that the model will then create its own replacement".
 *
 *   Panel   what the reply to a message with @bbox holds under its words: the boxes as they
 *           stand here, and up to two views of them -- the one in the reply, and the full
 *           view on the pop-over every large editor opens (mc_sheet.js). Both draw the same
 *           boxes, so the full view opens on what the reply shows and leaves its changes
 *           there. The server says what the picture was made from and what was kept
 *           (mc_plus_boxes.view); what is being changed is this page's until it is applied.
 *   View    the picture with its boxes, the tools, the list, and the box that is chosen.
 *
 * A box is [left, top, right, bottom] from 0 to 1000. A press takes the smallest box under
 * it, and with it its group; pressed again, that box alone. A locked box is passed over on
 * the picture and chosen from the list. In a reply a finger scrolls the page until a box is
 * chosen, and then moves that box; in the full view it always moves boxes.
 *
 * The cards of the room, the Forge Assistant's panel and the WanGP studio draw it
 * (forge_assistant_plus.js, `Cards`), each inside a shadow root with `STYLE` in it. Nothing
 * is held open: a request is one bounded POST, and a description being written is asked
 * after a second at a time.
 */
(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const SCALE = 1000;
    const LEAST = 12;
    const TAP = 4;
    // A box drawn smaller than this was a tap: it gets this size round the place.
    const DRAWN_LEAST = 20;
    const TAPPED = 240;
    // Under this many pixels a side, the eight handles would cover the box.
    const TINY = 64;
    const TAG_TALL = 20;
    const NUDGE = 5;
    const NUDGE_FAR = 25;
    const UNDO_KEPT = 60;
    const ASK_MS = 30000;
    const POLL_MS = 1000;
    const POLL_MISSES = 6;
    // One a person or a thing, read on a dark picture and on a light one.
    const COLOURS = ["#4cc9f0", "#ffb703", "#7ee787", "#ff5d8f", "#b794ff", "#ff8c42", "#2ee6c5", "#f4f06a",
                     "#ff7b72", "#8ab4ff"];
    const KINDS = [["object", "Thing"], ["character", "Person"], ["text", "Text"]];
    const SVG_NS = "http://www.w3.org/2000/svg";
    const ICONS = {
        add: ["M12 8v8M8 12h8", "M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"],
        undo: ["M9 14 4 9l5-5", "M4 9h10a6 6 0 0 1 0 12h-3"],
        redo: ["m15 14 5-5-5-5", "M20 9H10a6 6 0 0 0 0 12h3"],
        lock: ["M6 11h12v9H6z", "M8.5 11V7.5a3.5 3.5 0 0 1 7 0V11"],
        unlock: ["M6 11h12v9H6z", "M8.5 11V7.5a3.5 3.5 0 0 1 6.8-1.2"],
        group: ["M4 7V4h3M17 4h3v3M20 17v3h-3M7 20H4v-3", "M8 8h5v5H8zM11 13v3h5v-5h-3"],
        ungroup: ["M4 4h7v7H4zM13 13h7v7h-7z", "M14 7h3M7 14v3"],
        several: ["m4 7 2 2 3-4M4 16l2 2 3-4", "M13 7h7M13 17h7"],
        remove: ["M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"],
        shown: ["M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z", "M12 9.2a2.8 2.8 0 1 0 0 5.6 2.8 2.8 0 0 0 0-5.6z"],
        hidden: ["M4 4l16 16", "M9.5 5.9A9 9 0 0 1 12 5.5c6 0 9.5 6.5 9.5 6.5a16 16 0 0 1-3 3.7M6 7.6A16 16 0 0 0 2.5 12S6 18.5 12 18.5a9 9 0 0 0 4-.9"],
        full: ["M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"],
        pen: ["M4 20l1-4L16 5l3 3L8 19z"],
    };
    const ENDS = /^(in|on|at|of|with|and|or|by|to|from|under|over|behind|beside|near|wearing|holding|standing|sitting|looking|is|are|her|his|their)$/i;
    const NEEDS_PROMPT = "Say what goes in the new box first.";
    const WRITING_REPLY = "The reply is still being written.";
    const ADDING = "Drag on the picture where it goes.";

    function make(doc, tag, className, text) {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function icon(doc, name, size) {
        const svg = doc.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("width", String(size || 18));
        svg.setAttribute("height", String(size || 18));
        svg.setAttribute("aria-hidden", "true");
        (ICONS[name] || []).forEach((d) => {
            const path = doc.createElementNS(SVG_NS, "path");
            path.setAttribute("d", d);
            path.setAttribute("fill", "none");
            path.setAttribute("stroke", "currentColor");
            path.setAttribute("stroke-width", "2");
            path.setAttribute("stroke-linecap", "round");
            path.setAttribute("stroke-linejoin", "round");
            svg.appendChild(path);
        });
        return svg;
    }

    function button(doc, className, label, title, glyph) {
        const node = make(doc, "button", className);
        node.type = "button";
        if (glyph) node.appendChild(icon(doc, glyph));
        if (label) node.appendChild(make(doc, "span", "", label));
        if (title) {
            node.title = title;
            if (!label) node.setAttribute("aria-label", title);
        }
        return node;
    }

    function copy(value) {
        return JSON.parse(JSON.stringify(value));
    }

    function area(box) {
        return (box[2] - box[0]) * (box[3] - box[1]);
    }

    function union(items) {
        return items.reduce((found, item) => (found ? [Math.min(found[0], item.box[0]), Math.min(found[1], item.box[1]),
                                                       Math.max(found[2], item.box[2]), Math.max(found[3], item.box[3])]
            : item.box.slice()), null);
    }

    /** `box` taken from its place in `from` to the same place in `to`. */
    function mapped(box, from, to) {
        const wide = (to[2] - to[0]) / Math.max(from[2] - from[0], 1);
        const high = (to[3] - to[1]) / Math.max(from[3] - from[1], 1);
        const across = (value) => Math.max(0, Math.min(SCALE, Math.round(to[0] + (value - from[0]) * wide)));
        const down = (value) => Math.max(0, Math.min(SCALE, Math.round(to[1] + (value - from[1]) * high)));
        const found = [across(box[0]), down(box[1]), across(box[2]), down(box[3])];
        // Never a box with no area, however small what it is in becomes.
        if (found[2] <= found[0]) found[found[0] ? 0 : 2] += found[0] ? -1 : 1;
        if (found[3] <= found[1]) found[found[1] ? 1 : 3] += found[1] ? -1 : 1;
        return found;
    }

    /** What a box is called on the screen: its words' beginning, its part, its text. */
    function nameOf(item) {
        if (item.part) return item.part.charAt(0).toUpperCase() + item.part.slice(1);
        if (item.label === "text" && item.text) return "\u201c" + item.text + "\u201d";
        const words = String(item.caption || item.words || "").replace(/^(an?|the)\s+/i, "");
        if (!words) return "New box";
        // As far as what it is, before how or where it is: "woman in a long coat" is a woman.
        const all = words.split(/[,.;:]/)[0].split(/\s+/);
        const end = all.findIndex((word, at) => at > 0 && ENDS.test(word));
        const cut = all.slice(0, Math.min(end === -1 ? 4 : end, 4)).join(" ");
        return cut.charAt(0).toUpperCase() + cut.slice(1);
    }

    // -- the boxes of one reply ------------------------------------------------------- //

    /** `env` as the LoRA compare's (forge_assistant_plus.js, `Cards.compareEnv`). */
    function Panel(env) {
        this.env = env;
        this.data = null;
        this.edit = null;
        this.saved = "";
        this.sent = null;
        this.key = "";
        this.stale = "";
        this.picked = new Set();
        this.past = [];
        this.future = [];
        this.colours = new Map();
        this.adding = false;
        this.several = false;
        this.hidden = false;
        this.original = false;
        this.whole = false;
        this.busy = "";
        this.writing = false;
        this.writes = new Map();
        this.views = [];
        this.sheet = null;
        this.next = 1;
    }

    /** The boxes as the server says them now, and whether the reply is still being written;
     *  the node to draw. What is being changed here is kept through it. */
    Panel.prototype.update = function (data, writing) {
        const key = JSON.stringify(data);
        const doc = this.env.doc();
        this.writing = !!writing;
        if (key !== this.key && key !== this.stale) {
            this.stale = "";
            this.key = key;
            this.take(data);
        }
        if (!this.inline || this.inline.doc !== doc) {
            if (this.inline) this.views = this.views.filter((view) => view !== this.inline);
            this.inline = new View(this, doc, false);
            this.views.push(this.inline);
        }
        this.paint();
        return this.inline.node;
    };

    Panel.prototype.take = function (data) {
        const before = this.data;
        const theirs = copy(data.edit || data.base);
        this.data = data;
        if (!this.edit || !this.changed()) {
            this.edit = theirs;
            this.picked = new Set([...this.picked].filter((id) => this.item(id)));
        } else if (before && before.rev !== data.rev && this.sent) {
            // Written while you went on: what the model wrote, into the boxes as they are.
            this.merge(theirs.items, this.sent.items);
            if (this.edit.caption === this.sent.caption) this.edit.caption = theirs.caption;
        }
        this.saved = JSON.stringify(theirs);
        this.sent = null;
        this.edit.items.forEach((item) => this.colourOf(item));
    };

    Panel.prototype.changed = function () {
        return JSON.stringify(this.edit) !== this.saved;
    };

    Panel.prototype.item = function (id) {
        return this.edit.items.find((item) => item.id === id) || null;
    };

    /** A person's boxes share a colour; every other box has its own, for good. */
    Panel.prototype.colourOf = function (item) {
        const whose = item.person ? "p" + item.person : item.id;
        if (!this.colours.has(whose)) this.colours.set(whose, COLOURS[this.colours.size % COLOURS.length]);
        return this.colours.get(whose);
    };

    /** The boxes a press on `item` takes: its group, or itself. */
    Panel.prototype.unit = function (item) {
        return item.group ? this.edit.items.filter((one) => one.group === item.group) : [item];
    };

    Panel.prototype.chosen = function () {
        return this.edit.items.filter((item) => this.picked.has(item.id));
    };

    /** Of what is chosen, what can be moved. */
    Panel.prototype.free = function () {
        return this.chosen().filter((item) => !item.locked);
    };

    Panel.prototype.pick = function (items, more) {
        if (more) {
            const all = items.every((item) => this.picked.has(item.id));
            items.forEach((item) => (all ? this.picked.delete(item.id) : this.picked.add(item.id)));
        } else this.picked = new Set(items.map((item) => item.id));
        this.paint();
    };

    /** A change to the boxes, which Undo takes back. */
    Panel.prototype.change = function (act) {
        this.remember();
        act();
        this.paint();
    };

    Panel.prototype.remember = function () {
        const now = JSON.stringify(this.edit);
        if (this.past[this.past.length - 1] !== now) this.past.push(now);
        if (this.past.length > UNDO_KEPT) this.past.shift();
        this.future = [];
    };

    Panel.prototype.step = function (from, to) {
        const now = JSON.stringify(this.edit);
        let found = from.pop();
        while (found === now) found = from.pop();
        if (found === undefined) return;
        to.push(now);
        this.edit = JSON.parse(found);
        this.picked = new Set([...this.picked].filter((id) => this.item(id)));
        this.paint();
    };

    Panel.prototype.undo = function () { this.step(this.past, this.future); };
    Panel.prototype.redo = function () { this.step(this.future, this.past); };

    Panel.prototype.lock = function (items) {
        const all = items.every((item) => item.locked);
        this.change(() => items.forEach((item) => { item.locked = !all; }));
    };

    /** What is chosen made one group, or its groups taken apart. */
    Panel.prototype.group = function () {
        const chosen = this.chosen();
        const one = chosen[0] && chosen[0].group;
        const together = !!one && chosen.every((item) => item.group === one);
        if (!together && chosen.length < 2) return;
        this.change(() => {
            if (together) this.unit(chosen[0]).forEach((item) => { item.group = ""; });
            else {
                let at = 1;
                while (this.edit.items.some((item) => item.group === "u" + at)) at += 1;
                chosen.forEach((item) => { item.group = "u" + at; });
            }
            this.several = false;
        });
    };

    Panel.prototype.remove = function () {
        const gone = new Set(this.chosen().map((item) => item.id));
        // A person's parts go with them.
        this.chosen().filter((item) => item.person && !item.part).forEach((person) => this.edit.items
            .filter((item) => item.person === person.person).forEach((item) => gone.add(item.id)));
        if (!gone.size) return;
        this.change(() => {
            gone.forEach((id) => this.stopWriting(id));
            this.edit.items = this.edit.items.filter((item) => !gone.has(item.id));
            this.picked = new Set();
        });
    };

    /** What is chosen moved by `across` and `down`, as far as the picture's edge. */
    Panel.prototype.shift = function (items, from, across, down) {
        const whole = union(items.map((item) => ({box: from.get(item.id)})));
        const x = Math.round(Math.max(-whole[0], Math.min(SCALE - whole[2], across)));
        const y = Math.round(Math.max(-whole[1], Math.min(SCALE - whole[3], down)));
        items.forEach((item) => {
            const box = from.get(item.id);
            item.box = [box[0] + x, box[1] + y, box[2] + x, box[3] + y];
        });
    };

    Panel.prototype.nudge = function (x, y) {
        const free = this.free();
        if (!free.length) return;
        this.change(() => this.shift(free, new Map(free.map((item) => [item.id, item.box])), x, y));
    };

    Panel.prototype.add = function (box) {
        let id = "n" + this.next;
        while (this.item(id)) id = "n" + (this.next += 1);
        this.next += 1;
        const item = {id, label: "object", caption: "", text: "", person: 0, part: "", box, locked: false,
                      group: "", new: true, words: ""};
        this.adding = false;
        this.change(() => {
            this.edit.items.push(item);
            this.picked = new Set([id]);
        });
        return item;
    };

    /** The first new box with no prompt, or no words to show: neither can be used. */
    Panel.prototype.wanting = function () {
        return this.edit.items.find((item) => (item.new && !item.words.trim())
            || (item.label === "text" && !item.text.trim())) || null;
    };

    Panel.prototype.paint = function () {
        this.views.forEach((view) => view.paint());
        if (this.acts) this.paintActs(this.acts);
    };

    // -- asked of the server ---------------------------------------------------------- //

    Panel.prototype.ask = function (act, edit, more) {
        const where = this.env.selection();
        return this.env.api("/boxes", {deadline: ASK_MS, json: Object.assign({
            character: where.character, thread: where.thread, do: act, id: this.data.id, edit}, more || {})});
    };

    /** The model's description of a new box, in place of your words for it: started, then
     *  asked after until it has come. Resolves true once it is written. */
    Panel.prototype.write = function (item) {
        if (!item.words.trim() || this.writes.has(item.id)) return Promise.resolve(false);
        const held = {token: "", stopped: false};
        this.writes.set(item.id, held);
        if (item.caption) item.caption = "";
        // A new person written again brings their parts again.
        this.edit.items = this.edit.items.filter((one) => one.id.indexOf(item.id + "p") !== 0);
        this.paint();
        const sent = copy(this.edit);
        // The others you drew are written when you ask for each.
        sent.items = sent.items.filter((one) => one.id === item.id || !one.new || one.caption);
        const ended = (said) => {
            if (this.writes.get(item.id) === held) this.writes.delete(item.id);
            if (said && !held.stopped) this.env.tell(said, "warn");
            this.paint();
            return false;
        };
        let misses = 0;
        const later = () => new Promise((resolve) => window.setTimeout(resolve, POLL_MS)).then(() => {
            if (held.stopped) return false;
            return this.ask("written", undefined, {token: held.token}).then((found) => {
                misses = 0;
                if (held.stopped) return false;
                if (found.state === "writing") return later();
                if (found.state !== "done") return ended(found.said);
                this.writes.delete(item.id);
                this.remember();
                this.merge(found.items, sent.items, item.id);
                this.paint();
                return true;
            }, (error) => {
                misses += 1;
                return misses < POLL_MISSES ? later() : ended(error && error.message);
            });
        });
        return this.ask("write", sent).then((found) => {
            held.token = found.token;
            if (held.stopped) {
                this.ask("stop", undefined, {token: held.token}).catch(() => null);
                return false;
            }
            return later();
        }, (error) => ended((error && error.message) || "It could not be written."));
    };

    Panel.prototype.stopWriting = function (id) {
        const held = this.writes.get(id);
        if (!held) return;
        held.stopped = true;
        this.writes.delete(id);
        if (held.token) this.ask("stop", undefined, {token: held.token}).catch(() => null);
    };

    /** What the model wrote of the boxes `sent` put into the boxes as they are now: its
     *  words, and a new person's parts, where that person is now. `only`: one box's. */
    Panel.prototype.merge = function (written, sent, only) {
        written.filter((one) => one.new && one.caption && (!only || one.id === only)).forEach((one) => {
            const mine = this.item(one.id);
            const was = sent.find((item) => item.id === one.id);
            if (!mine || !was || mine.caption || mine.words !== was.words) return;
            mine.caption = one.caption;
            mine.person = one.person;
            mine.group = mine.group || one.group;
            const parts = written.filter((part) => part.part && part.person === one.person && !this.item(part.id)
                && !sent.some((item) => item.id === part.id));
            const at = this.edit.items.indexOf(mine) + 1;
            this.edit.items.splice(at, 0, ...parts.map((part) => Object.assign({}, part, {
                group: mine.group, box: mapped(part.box, was.box, mine.box)})));
            this.edit.items.forEach((item) => this.colourOf(item));
        });
    };

    /** Apply, or Apply & generate, or the boxes put back as the picture was made. */
    Panel.prototype.use = function (act) {
        if (this.busy) return Promise.resolve(false);
        if (act !== "reset" && this.wanting()) {
            this.pick([this.wanting()]);
            this.env.tell(NEEDS_PROMPT, "warn");
            return Promise.resolve(false);
        }
        this.busy = act;
        this.adding = false;
        this.paint();
        // Applied boxes are read by your next message, so each new one is described first; a
        // run describes them itself, with the whole picture, in one go.
        const undescribed = act === "apply" ? this.edit.items.filter((item) => item.new && !item.caption) : [];
        const ready = undescribed.reduce((before, item) => before.then((fine) => fine
            && (this.writes.has(item.id) ? this.settled(item.id) : this.write(item))), Promise.resolve(true));
        return ready.then((fine) => {
            if (!fine) {
                this.busy = "";
                this.paint();
                return false;
            }
            if (act === "run") [...this.writes.keys()].forEach((id) => this.stopWriting(id));
            const sent = act === "reset" ? null : copy(this.edit);
            return this.ask(act, sent || undefined).then((found) => {
                this.busy = "";
                this.env.tell(found.said, "info");
                if (act === "reset") {
                    [...this.writes.keys()].forEach((id) => this.stopWriting(id));
                    this.remember();
                    this.saved = JSON.stringify(this.edit);
                }
                if (sent) this.saved = JSON.stringify(sent);
                if (found.boxes) {
                    const key = JSON.stringify(found.boxes);
                    // A snapshot asked for before the press must not put the boxes back.
                    this.stale = key === this.key ? "" : this.key;
                    this.key = key;
                    this.sent = sent;
                    this.take(found.boxes);
                    if (act === "run") this.sent = sent;
                }
                if (act === "run" && this.sheet) this.sheet.close("run");
                this.paint();
                this.env.done(found);
                return true;
            });
        }).catch((error) => {
            this.busy = "";
            this.paint();
            this.env.tell((error && error.message) || "Those boxes could not be kept.", "warn");
            return false;
        });
    };

    /** A description on its way, waited for. */
    Panel.prototype.settled = function (id) {
        if (!this.writes.has(id)) return Promise.resolve(!!(this.item(id) && this.item(id).caption));
        return new Promise((resolve) => window.setTimeout(resolve, 200)).then(() => this.settled(id));
    };

    // -- the presses at its foot ------------------------------------------------------ //

    /** Put them back, Apply, Apply & generate, and a line saying where they stand: in the
     *  reply under the editor, in the full view on the pop-over's own foot. */
    Panel.prototype.buildActs = function (doc, start, end, sheet) {
        const said = make(doc, "span", "bx-state");
        said.setAttribute("role", "status");
        const back = button(doc, "bx-act bx-back", "Put them back", "The boxes the picture was made from again");
        back.addEventListener("click", () => this.use("reset"));
        const apply = button(doc, "bx-act bx-apply", "Apply", "Keep these boxes: your next message works from them, "
            + "and nothing is made now");
        apply.addEventListener("click", () => this.use("apply"));
        const run = button(doc, "bx-act bx-run primary" + (sheet ? " mc-sheet-done" : ""), "Apply & generate",
                           "Make the picture with these boxes, at the seed it was made at");
        run.addEventListener("click", () => this.use("run"));
        start.appendChild(back);
        start.appendChild(said);
        end.appendChild(apply);
        end.appendChild(run);
        return {said, back, apply, run};
    };

    Panel.prototype.paintActs = function (acts) {
        const wanting = this.wanting();
        const changed = this.changed();
        const gone = !this.data.macro;
        const why = gone ? "The macro that runs them is gone: send @bbox again and name another."
            : wanting ? (wanting.new && !wanting.words.trim() ? "The new box needs a prompt." : "A text box needs its words.")
                : !this.edit.items.length ? "There are no boxes left." : "";
        const now = this.busy === "run" ? "Starting\u2026" : this.busy === "apply" ? "Applying\u2026" : why
            || (changed ? "Changed, not applied yet." : this.data.applied ? "Applied: your next message works from these."
                : "");
        if (acts.said.textContent !== now) acts.said.textContent = now;
        acts.said.classList.toggle("wants", !!why);
        acts.back.disabled = !!this.busy || (!changed && !this.data.edit);
        acts.apply.disabled = !!this.busy || !!why || (!changed && this.data.applied);
        acts.run.disabled = !!this.busy || !!why || this.writing;
        acts.run.title = this.writing ? WRITING_REPLY : why || "Make the picture with these boxes, at the seed it was "
            + "made at";
    };

    // -- the full view ------------------------------------------------------------------ //

    Panel.prototype.openFull = function () {
        const sheets = window.mcSheet;
        if (this.sheet) return true;
        if (!sheets || typeof sheets.open !== "function") {
            this.env.tell("The full view did not load. Reload the page.", "warn");
            return false;
        }
        const sheet = sheets.open({
            name: "boxes", kind: "boxes", title: "Boxes of " + this.data.word,
            subtitle: [this.data.macro, this.data.label].filter(Boolean).join(" \u00b7 "),
            submit: () => this.use("run"),
            // Escape lets go of what is under way first; the cross and the edge close it.
            request: (reason) => {
                if (reason === "escape" && (this.adding || this.picked.size)) {
                    this.adding = false;
                    this.pick([]);
                    return false;
                }
                return sheet.close(reason);
            },
            closed: () => {
                this.views = this.views.filter((view) => view !== full);
                full.end();
                this.sheet = null;
                this.acts = null;
                this.adding = false;
                this.paint();
            },
        });
        const doc = sheet.body.ownerDocument;
        const host = make(doc, "div", "mc-sheet-boxes-host");
        const root = host.attachShadow({mode: "open"});
        root.appendChild(make(doc, "style", "", STYLE));
        const full = new View(this, doc, true);
        root.appendChild(full.node);
        sheet.body.appendChild(host);
        this.sheet = sheet;
        this.acts = this.buildActs(doc, sheet.start, sheet.end, true);
        this.views.push(full);
        this.paint();
        full.frame.focus({preventScroll: true});
        return true;
    };

    // -- one drawing of them ------------------------------------------------------------- //

    function View(panel, doc, full) {
        this.panel = panel;
        this.doc = doc;
        this.full = full;
        this.press = null;
        this.boxes = new Map();
        this.rows = new Map();
        this.shownPicture = "";
        this.shownDetail = "";
        this.build();
    }

    View.prototype.build = function () {
        const doc = this.doc;
        const panel = this.panel;
        const node = make(doc, "section", "bx" + (this.full ? " full" : ""));
        node.setAttribute("aria-label", "Boxes");
        this.node = node;
        const inner = make(doc, "div", "bx-in");
        node.appendChild(inner);
        if (!this.full) {
            const head = make(doc, "div", "bx-head");
            head.appendChild(make(doc, "h3", "bx-title", "Boxes"));
            this.about = make(doc, "span", "bx-quiet bx-cut");
            head.appendChild(this.about);
            const open = button(doc, "bx-tool bx-open", "Full view", "Open the editor over the page", "full");
            open.addEventListener("click", () => panel.openFull());
            head.appendChild(open);
            inner.appendChild(head);
        }
        inner.appendChild(this.buildTools());
        const main = make(doc, "div", "bx-main");
        const stage = make(doc, "div", "bx-stage");
        const frame = make(doc, "div", "bx-frame");
        frame.tabIndex = 0;
        frame.setAttribute("role", "group");
        frame.setAttribute("aria-label", "The picture and its boxes. Arrow keys move the chosen box, Delete removes it.");
        this.image = make(doc, "img", "bx-image");
        this.image.alt = "";
        this.image.draggable = false;
        this.image.addEventListener("load", () => {
            if (!panel.data.width && this.image.naturalWidth) {
                this.ratio(this.image.naturalWidth / this.image.naturalHeight);
            }
        });
        // Where a name fits, and which corners, go by its size on the screen, which it has
        // only once it is on the page, and again at another width.
        this.tall = 0;
        const Sizes = (doc.defaultView || window).ResizeObserver;
        if (Sizes) {
            this.sizes = new Sizes(() => {
                const tall = Math.round(frame.getBoundingClientRect().height);
                if (!tall || tall === this.tall) return;
                this.tall = tall;
                window.requestAnimationFrame(() => { if (panel.edit) this.paintBoxes(); });
            });
            this.sizes.observe(frame);
        }
        this.layer = make(doc, "div", "bx-layer");
        this.held = make(doc, "div", "bx-held");
        ["nw", "n", "ne", "e", "se", "s", "sw", "w"].forEach((side) => {
            const handle = make(doc, "span", "bx-handle " + side);
            handle.setAttribute("data-side", side);
            this.held.appendChild(handle);
        });
        this.band = make(doc, "div", "bx-band");
        this.band.hidden = true;
        this.hint = make(doc, "div", "bx-hint", ADDING);
        this.hint.hidden = true;
        frame.appendChild(this.image);
        frame.appendChild(this.layer);
        frame.appendChild(this.held);
        frame.appendChild(this.band);
        frame.appendChild(this.hint);
        stage.appendChild(frame);
        this.frame = frame;
        main.appendChild(stage);
        this.side = make(doc, "div", "bx-side");
        this.detail = make(doc, "div", "bx-detail");
        this.list = make(doc, "div", "bx-list");
        this.list.setAttribute("role", "group");
        this.list.setAttribute("aria-label", "Every box");
        this.side.appendChild(this.detail);
        this.side.appendChild(this.list);
        this.side.appendChild(this.buildWhole());
        main.appendChild(this.side);
        inner.appendChild(main);
        if (!this.full) {
            const foot = make(doc, "div", "bx-foot");
            const start = make(doc, "div", "bx-foot-start");
            const end = make(doc, "div", "bx-foot-end");
            foot.appendChild(start);
            foot.appendChild(end);
            inner.appendChild(foot);
            this.acts = panel.buildActs(doc, start, end, false);
        }
        this.wire();
    };

    View.prototype.buildTools = function () {
        const doc = this.doc;
        const panel = this.panel;
        const bar = make(doc, "div", "bx-tools");
        bar.setAttribute("role", "toolbar");
        bar.setAttribute("aria-label", "Box tools");
        const tool = (name, label, title, act) => {
            const node = button(doc, "bx-tool", label, title, name);
            node.addEventListener("click", act);
            bar.appendChild(node);
            return node;
        };
        this.tools = {
            add: tool("add", "New box", "Draw a new box, then say what goes in it", () => {
                panel.adding = !panel.adding;
                panel.several = false;
                if (panel.adding) panel.hidden = false;
                panel.paint();
            }),
            undo: tool("undo", "", "Undo", () => panel.undo()),
            redo: tool("redo", "", "Redo", () => panel.redo()),
            several: tool("several", "", "Choose several: each press adds a box", () => {
                panel.several = !panel.several;
                panel.adding = false;
                panel.paint();
            }),
            group: tool("group", "Group", "", () => panel.group()),
            lock: tool("lock", "Lock", "", () => panel.lock(panel.chosen())),
            remove: tool("remove", "", "Remove what is chosen", () => panel.remove()),
            eye: tool("shown", "", "", () => {
                panel.hidden = !panel.hidden;
                panel.paint();
            }),
        };
        this.which = make(doc, "div", "bx-which");
        this.which.setAttribute("role", "group");
        this.which.setAttribute("aria-label", "Which picture is under the boxes");
        bar.appendChild(this.which);
        return bar;
    };

    /** The whole picture's description and background, folded until opened. */
    View.prototype.buildWhole = function () {
        const doc = this.doc;
        const panel = this.panel;
        const fold = make(doc, "details", "bx-whole");
        fold.appendChild(make(doc, "summary", "", "The whole picture"));
        const field = (label, name) => {
            const line = make(doc, "label", "bx-field");
            line.appendChild(make(doc, "span", "bx-quiet", label));
            const box = make(doc, "textarea", "bx-text");
            box.rows = name === "caption" ? 4 : 2;
            this.typing(box, (value) => { panel.edit[name] = value; });
            line.appendChild(box);
            fold.appendChild(line);
            return box;
        };
        this.caption = field("Description", "caption");
        this.background = field("Background", "background");
        fold.appendChild(make(doc, "p", "bx-quiet", "The model writes the description again when you generate and "
            + "what is in the picture changed, unless you change it here."));
        this.whole = fold;
        return fold;
    };

    /** A text box whose words go into the boxes as they are typed, one step of Undo a visit,
     *  and whose keys are its own. */
    View.prototype.typing = function (input, act, enter) {
        let begun = false;
        input.addEventListener("focus", () => { begun = false; });
        input.addEventListener("input", () => {
            if (!begun) this.panel.remember();
            begun = true;
            act(input.value);
            this.panel.paint();
        });
        input.addEventListener("keydown", (event) => {
            if (enter && event.key === "Enter" && !event.shiftKey && !event.isComposing) {
                event.preventDefault();
                enter();
            }
            event.stopPropagation();
        });
    };

    View.prototype.ratio = function (value) {
        this.frame.style.setProperty("--ratio", String(Math.round(value * 10000) / 10000));
    };

    View.prototype.end = function () {
        this.press = null;
    };

    // -- the hand on it ------------------------------------------------------------------- //

    /** Where a press is on the picture, 0 to 1000 each way, held inside it. */
    View.prototype.at = function (event) {
        const found = this.frame.getBoundingClientRect();
        const held = (value) => Math.max(0, Math.min(SCALE, value));
        return [held((event.clientX - found.left) * SCALE / Math.max(found.width, 1)),
                held((event.clientY - found.top) * SCALE / Math.max(found.height, 1))];
    };

    /** The boxes under a place that a press can take, the smallest first. */
    View.prototype.under = function (at) {
        if (this.panel.hidden) return [];
        return this.panel.edit.items.filter((item) => !item.locked && at[0] >= item.box[0] && at[0] <= item.box[2]
            && at[1] >= item.box[1] && at[1] <= item.box[3]).sort((one, other) => area(one.box) - area(other.box));
    };

    View.prototype.wire = function () {
        const panel = this.panel;
        const frame = this.frame;
        frame.addEventListener("pointerdown", (event) => this.down(event));
        frame.addEventListener("pointermove", (event) => this.move(event));
        frame.addEventListener("pointerup", (event) => this.up(event));
        frame.addEventListener("pointercancel", () => this.cancel());
        frame.addEventListener("lostpointercapture", (event) => {
            if (event.target === frame && this.press && this.press.pointer === event.pointerId) this.cancel();
        });
        frame.addEventListener("dragstart", (event) => event.preventDefault());
        frame.addEventListener("contextmenu", (event) => event.preventDefault());
        frame.addEventListener("keydown", (event) => {
            const far = event.shiftKey ? NUDGE_FAR : NUDGE;
            const arrows = {ArrowLeft: [-far, 0], ArrowRight: [far, 0], ArrowUp: [0, -far], ArrowDown: [0, far]};
            const ctrl = event.ctrlKey || event.metaKey;
            if (arrows[event.key] && panel.free().length) panel.nudge(...arrows[event.key]);
            else if ((event.key === "Delete" || event.key === "Backspace") && panel.picked.size) panel.remove();
            else if (ctrl && event.key.toLowerCase() === "z") (event.shiftKey ? panel.redo() : panel.undo());
            else if (ctrl && event.key.toLowerCase() === "y") panel.redo();
            else if (event.key === "Escape" && !this.full && (panel.adding || panel.picked.size)) {
                panel.adding = false;
                panel.pick([]);
            } else return;
            event.preventDefault();
            event.stopPropagation();
        });
    };

    View.prototype.down = function (event) {
        const panel = this.panel;
        if (this.press || (event.pointerType === "mouse" && event.button !== 0) || panel.busy) return;
        const at = this.at(event);
        const press = {pointer: event.pointerId, x: event.clientX, y: event.clientY, at, moved: false,
                       more: panel.several || event.shiftKey || event.ctrlKey || event.metaKey};
        const side = event.target && event.target.getAttribute ? event.target.getAttribute("data-side") : "";
        const free = panel.free();
        const held = free.length ? union(free) : null;
        const inside = held && at[0] >= held[0] && at[0] <= held[2] && at[1] >= held[1] && at[1] <= held[3];
        if (panel.adding) press.kind = "draw";
        else if (side && free.length) Object.assign(press, {kind: "size", side, whole: held});
        else if (inside && !press.more) press.kind = "move";
        else {
            press.kind = "choose";
            // A finger in a reply scrolls the page until a box is chosen.
            press.takes = !press.more && (this.full || event.pointerType === "mouse");
        }
        press.from = new Map(free.map((item) => [item.id, item.box.slice()]));
        this.press = press;
        if (press.kind !== "choose" || press.takes) {
            try {
                this.frame.setPointerCapture(event.pointerId);
            } catch (error) { /* a pointer already gone */ }
        }
    };

    View.prototype.move = function (event) {
        const panel = this.panel;
        const press = this.press;
        if (!press || press.pointer !== event.pointerId) return;
        if (!press.moved) {
            if (Math.hypot(event.clientX - press.x, event.clientY - press.y) < TAP) return;
            press.moved = true;
            if (press.kind === "choose") {
                const found = press.takes ? this.under(press.at)[0] : null;
                if (!found) return;
                panel.pick(panel.unit(found));
                press.kind = "move";
                press.from = new Map(panel.free().map((item) => [item.id, item.box.slice()]));
            }
            if (press.kind !== "draw") panel.remember();
        }
        const at = this.at(event);
        if (press.kind === "draw") {
            press.box = [Math.min(at[0], press.at[0]), Math.min(at[1], press.at[1]),
                         Math.max(at[0], press.at[0]), Math.max(at[1], press.at[1])].map(Math.round);
            this.band.hidden = false;
            this.lay(this.band, press.box);
            return;
        }
        const free = panel.free().filter((item) => press.from.has(item.id));
        if (!free.length) return;
        if (press.kind === "move") {
            const found = this.frame.getBoundingClientRect();
            panel.shift(free, press.from, (event.clientX - press.x) * SCALE / Math.max(found.width, 1),
                        (event.clientY - press.y) * SCALE / Math.max(found.height, 1));
        } else if (press.kind === "size") {
            const to = press.whole.slice();
            if (press.side.indexOf("w") !== -1) to[0] = Math.min(at[0], to[2] - LEAST);
            if (press.side.indexOf("e") !== -1) to[2] = Math.max(at[0], to[0] + LEAST);
            if (press.side.indexOf("n") !== -1) to[1] = Math.min(at[1], to[3] - LEAST);
            if (press.side.indexOf("s") !== -1) to[3] = Math.max(at[1], to[1] + LEAST);
            free.forEach((item) => { item.box = mapped(press.from.get(item.id), press.whole, to); });
        }
        panel.paint();
    };

    View.prototype.up = function (event) {
        const panel = this.panel;
        const press = this.press;
        if (!press || press.pointer !== event.pointerId) return;
        this.press = null;
        this.band.hidden = true;
        if (press.kind === "draw") {
            let box = press.box;
            if (!box || box[2] - box[0] < DRAWN_LEAST || box[3] - box[1] < DRAWN_LEAST) {
                const left = Math.round(Math.max(0, Math.min(SCALE - TAPPED, press.at[0] - TAPPED / 2)));
                const top = Math.round(Math.max(0, Math.min(SCALE - TAPPED, press.at[1] - TAPPED / 2)));
                box = [left, top, left + TAPPED, top + TAPPED];
            }
            panel.add(box);
            this.askPrompt();
            return;
        }
        if (press.moved || press.kind === "size") {
            panel.paint();
            return;
        }
        this.frame.focus({preventScroll: true});
        this.tap(press);
    };

    /** A press that did not move: the smallest box there with its group; pressed again, that
     *  box alone; and again, the next box under it. On nothing, nothing is chosen. */
    View.prototype.tap = function (press) {
        const panel = this.panel;
        const under = this.under(press.at);
        if (!under.length) {
            if (!press.more) panel.pick([]);
            return;
        }
        const first = under[0];
        if (press.more) {
            panel.pick(panel.unit(first), true);
            return;
        }
        const unit = panel.unit(first);
        const chosen = panel.chosen();
        const same = unit.length > 1 && chosen.length === unit.length && unit.every((item) => panel.picked.has(item.id));
        const alone = chosen.length === 1 ? under.indexOf(chosen[0]) : -1;
        if (same) panel.pick([first]);
        else if (alone !== -1 && under.length > 1) panel.pick([under[(alone + 1) % under.length]]);
        else if (alone !== -1) panel.pick(unit);
        else panel.pick(unit);
    };

    View.prototype.cancel = function () {
        const press = this.press;
        this.press = null;
        this.band.hidden = true;
        if (!press || !press.moved || press.kind === "draw" || press.kind === "choose") return;
        press.from.forEach((box, id) => {
            const item = this.panel.item(id);
            if (item) item.box = box;
        });
        this.panel.paint();
    };

    View.prototype.askPrompt = function () {
        const input = this.detail.querySelector(".bx-prompt");
        if (!input) return;
        input.focus({preventScroll: true});
        if (typeof input.scrollIntoView === "function") input.scrollIntoView({block: "nearest"});
    };

    // -- painting ------------------------------------------------------------------------- //

    View.prototype.lay = function (node, box) {
        node.style.left = box[0] / 10 + "%";
        node.style.top = box[1] / 10 + "%";
        node.style.width = (box[2] - box[0]) / 10 + "%";
        node.style.height = (box[3] - box[1]) / 10 + "%";
    };

    View.prototype.paint = function () {
        const panel = this.panel;
        const data = panel.data;
        if (!this.full) {
            this.about.textContent = [data.word, data.macro, data.label].filter(Boolean).join(" \u00b7 ");
            panel.paintActs(this.acts);
        }
        if (data.width && data.height) this.ratio(data.width / data.height);
        this.paintPicture();
        this.paintTools();
        this.paintBoxes();
        this.paintDetail();
        this.paintList();
        [["caption", this.caption], ["background", this.background]].forEach(([name, input]) => {
            if (input.value !== panel.edit[name]) input.value = panel.edit[name];
        });
    };

    View.prototype.paintPicture = function () {
        const panel = this.panel;
        const pictures = panel.data.pictures;
        const two = pictures.length > 1;
        const shown = two && !panel.original ? pictures[1] : pictures[0];
        const url = shown ? shown.url : "";
        if (this.shownPicture !== url) {
            this.shownPicture = url;
            if (url) {
                Promise.resolve(panel.env.picture(url)).then((src) => {
                    if (src && this.shownPicture === url) this.image.src = src;
                }, () => null);
            }
        }
        const names = two ? pictures.map((one) => one.name).join("|") : "";
        if (this.which.getAttribute("data-names") !== names) {
            this.which.setAttribute("data-names", names);
            this.which.textContent = "";
            if (two) {
                ["Original", "Newest"].forEach((name, at) => {
                    const pill = button(this.doc, "bx-pill", name, at ? "The newest one made here with your boxes"
                        : pictures[0].name + ", as it was");
                    pill.addEventListener("click", () => {
                        panel.original = !at;
                        panel.paint();
                    });
                    this.which.appendChild(pill);
                });
            }
        }
        this.which.hidden = !two;
        Array.from(this.which.children).forEach((pill, at) => pill.setAttribute("aria-pressed",
                                                                              String(panel.original === !at)));
    };

    function relabel(doc, node, glyph, label, title) {
        const drawn = glyph + "|" + label;
        if (node.getAttribute("data-drawn") !== drawn) {
            node.setAttribute("data-drawn", drawn);
            node.textContent = "";
            node.appendChild(icon(doc, glyph));
            if (label) node.appendChild(make(doc, "span", "", label));
        }
        if (node.title !== title) node.title = title;
        if (!label) node.setAttribute("aria-label", title);
    }

    View.prototype.paintTools = function () {
        const panel = this.panel;
        const tools = this.tools;
        const chosen = panel.chosen();
        const together = chosen.length > 1 && !!chosen[0].group && chosen.every((item) => item.group === chosen[0].group);
        const apart = together || (chosen.length === 1 && !!chosen[0].group);
        const locked = chosen.length > 0 && chosen.every((item) => item.locked);
        const full = panel.edit.items.length >= panel.data.most;
        tools.add.setAttribute("aria-pressed", String(panel.adding));
        tools.add.disabled = full || !!panel.busy;
        tools.add.title = full ? "A picture takes at most " + panel.data.most + " boxes" : "Draw a new box, then say what "
            + "goes in it";
        tools.undo.disabled = !panel.past.length || !!panel.busy;
        tools.redo.disabled = !panel.future.length || !!panel.busy;
        tools.several.setAttribute("aria-pressed", String(panel.several));
        relabel(this.doc, tools.group, apart ? "ungroup" : "group", apart ? "Ungroup" : "Group", apart
            ? "Move them one by one again" : chosen.length > 1 ? "Move them together. The prompt stays as it is"
                : "Choose two or more boxes to group them");
        tools.group.disabled = !!panel.busy || (!apart && chosen.length < 2);
        relabel(this.doc, tools.lock, locked ? "unlock" : "lock", locked ? "Unlock" : "Lock", locked
            ? "Let it move again" : "Keep it where it is, and let presses through to the boxes under it");
        tools.lock.disabled = !!panel.busy || !chosen.length;
        tools.remove.disabled = !!panel.busy || !chosen.length;
        relabel(this.doc, tools.eye, panel.hidden ? "hidden" : "shown", "", panel.hidden ? "Show the boxes" : "Hide the "
            + "boxes, to see the picture");
        tools.eye.setAttribute("aria-pressed", String(panel.hidden));
        this.frame.classList.toggle("adding", panel.adding);
        this.hint.hidden = !panel.adding;
    };

    View.prototype.paintBoxes = function () {
        const panel = this.panel;
        const kept = new Set();
        const tall = this.tall;
        this.layer.hidden = panel.hidden;
        panel.edit.items.forEach((item) => {
            kept.add(item.id);
            let node = this.boxes.get(item.id);
            if (!node) {
                node = make(this.doc, "div", "bx-box");
                node.setAttribute("data-id", item.id);
                node.appendChild(make(this.doc, "span", "bx-tag"));
                this.boxes.set(item.id, node);
                this.layer.appendChild(node);
            }
            this.lay(node, item.box);
            node.style.setProperty("--c", panel.colourOf(item));
            // Small boxes over large ones, what is chosen over all.
            node.style.zIndex = String((panel.picked.has(item.id) ? 1000 : 0) + SCALE - Math.round(area(item.box) / SCALE));
            node.classList.toggle("part", !!item.part);
            node.classList.toggle("on", panel.picked.has(item.id));
            node.classList.toggle("only", panel.picked.has(item.id) && panel.picked.size === 1);
            node.classList.toggle("locked", item.locked);
            node.classList.toggle("wants", item.new && !item.words.trim());
            node.classList.toggle("writing", panel.writes.has(item.id));
            // Its name over it, or inside where the picture's edge leaves no room.
            node.classList.toggle("inside", item.box[1] * tall < TAG_TALL * SCALE);
            const tag = node.firstChild;
            const words = nameOf(item);
            const drawn = words + "|" + item.locked;
            if (tag.getAttribute("data-drawn") !== drawn) {
                tag.setAttribute("data-drawn", drawn);
                tag.textContent = "";
                if (item.locked) tag.appendChild(icon(this.doc, "lock", 11));
                tag.appendChild(make(this.doc, "span", "", words));
            }
        });
        this.boxes.forEach((node, id) => {
            if (kept.has(id)) return;
            node.remove();
            this.boxes.delete(id);
        });
        const free = panel.hidden || panel.adding ? [] : panel.free();
        this.held.hidden = !free.length;
        if (free.length) {
            const whole = union(free);
            const size = this.frame.getBoundingClientRect();
            this.lay(this.held, whole);
            // One corner to size a small box by, clear of the box so that it can be moved.
            this.held.classList.toggle("tiny", Math.min((whole[2] - whole[0]) * size.width,
                                                        (whole[3] - whole[1]) * size.height) < TINY * SCALE);
        }
        this.held.classList.toggle("many", free.length > 1);
    };

    /** What is chosen, said and changed: a new box's prompt, a box's description. */
    View.prototype.paintDetail = function () {
        const panel = this.panel;
        const chosen = panel.chosen();
        const one = chosen.length === 1 ? chosen[0]
            // A person chosen with their parts is the person.
            : chosen.length && chosen[0].group && chosen.every((item) => item.group === chosen[0].group
                && item.person && item.person === chosen[0].person) ? chosen.find((item) => !item.part) || null : null;
        const writes = one ? panel.writes.has(one.id) : false;
        const key = one ? [one.id, one.new, one.label, !!one.caption, writes, chosen.length > 1].join("|")
            : "many|" + chosen.length;
        if (this.shownDetail !== key) {
            this.shownDetail = key;
            const root = this.detail.getRootNode ? this.detail.getRootNode() : null;
            const within = root && root.activeElement && this.detail.contains(root.activeElement)
                ? root.activeElement.className : "";
            this.detail.textContent = "";
            this.fields = {};
            if (one) this.buildDetail(one, chosen.length > 1, writes);
            else {
                this.detail.appendChild(make(this.doc, "p", "bx-quiet", chosen.length
                    ? chosen.length + " boxes chosen. They move and grow together."
                    : panel.edit.items.length ? "Press a box to choose it, then drag it, or its corners."
                        : "Press New box to draw one."));
            }
            const again = within ? Array.from(this.detail.querySelectorAll("textarea, input"))
                .find((input) => input.className === within) : null;
            if (again) again.focus({preventScroll: true});
        }
        if (one) {
            Object.keys(this.fields).forEach((name) => {
                const input = this.fields[name];
                if (input.value !== one[name]) input.value = one[name];
            });
            if (this.writeIt) this.writeIt.disabled = !one.words.trim() || !!panel.busy;
        }
    };

    View.prototype.buildDetail = function (item, whole, writes) {
        const doc = this.doc;
        const panel = this.panel;
        const box = this.detail;
        const now = () => panel.item(item.id) || item;
        const field = (label, name, className, rows, hint, enter) => {
            const line = make(doc, "label", "bx-field");
            line.appendChild(make(doc, "span", "bx-quiet", label));
            const input = make(doc, rows ? "textarea" : "input", className);
            if (rows) input.rows = rows;
            else input.type = "text";
            if (hint) input.placeholder = hint;
            this.typing(input, (value) => { now()[name] = value; }, enter);
            line.appendChild(input);
            box.appendChild(line);
            this.fields[name] = input;
            return input;
        };
        const head = make(doc, "div", "bx-detail-head");
        const dot = make(doc, "span", "bx-dot");
        dot.style.setProperty("--c", panel.colourOf(item));
        head.appendChild(dot);
        head.appendChild(make(doc, "strong", "bx-cut", item.new && !item.caption ? "New box"
            : item.person ? "Person " + item.person + (item.part ? ", " + item.part : "") : item.label === "text" ? "Text"
                : "Thing"));
        if (whole) head.appendChild(make(doc, "span", "bx-quiet", "with their parts"));
        box.appendChild(head);
        this.writeIt = null;
        const write = () => {
            if (now().words.trim()) panel.write(now());
        };
        if (item.new && !item.caption) {
            const kinds = make(doc, "div", "bx-kinds");
            kinds.setAttribute("role", "group");
            kinds.setAttribute("aria-label", "What kind of box");
            KINDS.forEach(([label, name]) => {
                const pill = button(doc, "bx-pill", name);
                pill.setAttribute("aria-pressed", String(item.label === label));
                pill.disabled = writes;
                pill.addEventListener("click", () => panel.change(() => {
                    now().label = label;
                    if (label !== "character") now().person = 0;
                }));
                kinds.appendChild(pill);
            });
            box.appendChild(kinds);
            if (item.label === "text") field("The words it shows", "text", "bx-line", 0, "OPEN");
            const prompt = field("What goes here?", "words", "bx-text bx-prompt", 2, item.label === "text"
                ? "Pink neon, a little crooked" : item.label === "character" ? "A tall man in a grey suit"
                    : "A black cat asleep on the step", write);
            prompt.readOnly = writes;
            prompt.setAttribute("aria-required", "true");
            const line = make(doc, "div", "bx-write");
            if (writes) {
                line.appendChild(make(doc, "span", "bx-busy", "Writing its description\u2026"));
                const stop = button(doc, "bx-act", "Stop");
                stop.addEventListener("click", () => {
                    panel.stopWriting(item.id);
                    panel.paint();
                });
                line.appendChild(stop);
            } else {
                this.writeIt = button(doc, "bx-act primary", "Write it", "The model writes this box's description from "
                    + "your words, in the style of the others", "pen");
                this.writeIt.addEventListener("click", write);
                line.appendChild(this.writeIt);
            }
            box.appendChild(line);
            return;
        }
        if (item.label === "text") field("The words it shows", "text", "bx-line", 0);
        field("Description", "caption", "bx-text", 4);
        if (item.new) {
            const line = make(doc, "div", "bx-write");
            line.appendChild(make(doc, "span", "bx-quiet bx-cut", "From your words: " + item.words));
            const again = button(doc, "bx-act", "Change", "Say it in other words, and have it written again");
            again.addEventListener("click", () => {
                panel.change(() => {
                    now().caption = "";
                    panel.edit.items = panel.edit.items.filter((one) => one.id.indexOf(item.id + "p") !== 0);
                    panel.picked = new Set([item.id]);
                });
                this.askPrompt();
            });
            line.appendChild(again);
            box.appendChild(line);
        }
    };

    View.prototype.paintList = function () {
        const panel = this.panel;
        const kept = new Set();
        panel.edit.items.forEach((item, at) => {
            kept.add(item.id);
            let row = this.rows.get(item.id);
            if (!row) {
                const node = make(this.doc, "div", "bx-row");
                const name = button(this.doc, "bx-row-name");
                name.appendChild(make(this.doc, "span", "bx-dot"));
                name.appendChild(make(this.doc, "span", "bx-cut"));
                name.addEventListener("click", (event) => {
                    const mine = panel.item(item.id);
                    if (!mine) return;
                    panel.pick([mine], panel.several || event.shiftKey || event.ctrlKey || event.metaKey);
                });
                const lock = button(this.doc, "bx-row-lock");
                lock.addEventListener("click", () => {
                    if (panel.item(item.id)) panel.lock([panel.item(item.id)]);
                });
                node.appendChild(name);
                node.appendChild(lock);
                row = {node, name, lock};
                this.rows.set(item.id, row);
            }
            if (this.list.children[at] !== row.node) this.list.insertBefore(row.node, this.list.children[at] || null);
            const words = nameOf(item);
            row.name.firstChild.style.setProperty("--c", panel.colourOf(item));
            if (row.name.lastChild.textContent !== words) row.name.lastChild.textContent = words;
            row.name.setAttribute("aria-pressed", String(panel.picked.has(item.id)));
            row.node.classList.toggle("part", !!item.part);
            row.node.classList.toggle("on", panel.picked.has(item.id));
            row.node.classList.toggle("wants", item.new && !item.words.trim());
            relabel(this.doc, row.lock, item.locked ? "lock" : "unlock", "", (item.locked ? "Unlock " : "Lock ") + words);
            row.lock.setAttribute("aria-pressed", String(item.locked));
        });
        this.rows.forEach((row, id) => {
            if (kept.has(id)) return;
            row.node.remove();
            this.rows.delete(id);
        });
    };

    // -- the list after @bbox --------------------------------------------------------------- //

    const OPENING = /(^|[^\w@./-])@bbox(?![\w-]|\.\w)/i;

    /** Whether a message being written opens a picture's boxes. */
    function opening(text) {
        return OPENING.test(String(text || ""));
    }

    /** The @ list's row for it, for a query that starts it. */
    function wordRow(query) {
        const wanted = String(query || "").toLowerCase();
        return wanted && "bbox".indexOf(wanted) === 0
            ? [{name: "bbox", kind: "tool", detail: "A picture's boxes, to move, add to and run again"}] : [];
    }

    /** The list's rows from what the server offered (`mc_plus_boxes.offered`). */
    function offeredRows(query, found) {
        const wanted = String(query || "").toLowerCase();
        return ((found && found.items) || []).filter((one) => !wanted || one.name.indexOf(wanted) !== -1)
            .map((one) => ({name: one.name, kind: "compare", detail: one.detail, picture: one.url || ""}));
    }

    function offeredTitle(found) {
        return {text: found && found.picture ? "Run them with\u2026" : "Open the boxes of\u2026", side: ""};
    }

    const STYLE = [
        ".bx { width: 100vw; max-width: 100%; container-type: inline-size; line-height: 1.4; box-sizing: border-box;",
        "  --bx-line: var(--border-color-primary, rgba(127, 127, 127, 0.35));",
        "  --bx-field: var(--input-background-fill, transparent);",
        "  --bx-quiet: var(--body-text-color-subdued, inherit); --bx-accent: var(--color-accent, currentColor); }",
        ".bx *, .bx *::before { box-sizing: border-box; }",
        ".bx [hidden] { display: none !important; }",
        ".bx-in { display: flex; flex-direction: column; gap: 10px; padding: 12px 10px; border-radius: 12px;",
        "  border: 1px solid var(--bx-line); background: var(--background-fill-primary, transparent); }",
        ".bx button, .bx input, .bx textarea { font: inherit; color: inherit; margin: 0; }",
        ".bx button { cursor: pointer; }",
        ".bx button:disabled { cursor: default; opacity: 0.4; }",
        ".bx button:focus-visible, .bx input:focus-visible, .bx textarea:focus-visible, .bx summary:focus-visible {",
        "  outline: 2px solid var(--bx-accent); outline-offset: 1px; }",
        ".bx-frame:focus-visible { outline: 2px solid var(--bx-accent); outline-offset: 2px; }",
        ".bx-quiet { margin: 0; font-size: 0.86em; color: var(--bx-quiet); }",
        ".bx-cut { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }",
        ".bx-head { display: flex; align-items: center; gap: 10px; }",
        ".bx-title { flex: none; margin: 0; font-size: 1.05em; font-weight: 600; }",
        ".bx-head .bx-open { margin-left: auto; }",
        // The tools: one line that scrolls under a finger where it does not fit.
        ".bx-tools { flex: none; display: flex; align-items: center; gap: 6px; overflow-x: auto; scrollbar-width: none; padding: 1px; }",
        ".bx-tools::-webkit-scrollbar { display: none; }",
        ".bx-tool { flex: none; display: inline-flex; align-items: center; justify-content: center; gap: 6px; height: 38px;",
        "  min-width: 38px; padding: 0 9px; border-radius: 9px; border: 1px solid var(--bx-line); background: none;",
        "  font-size: 0.9em; }",
        ".bx-tool:not(:disabled):hover { background: var(--button-secondary-background-fill-hover, rgba(127, 127, 127, 0.18)); }",
        ".bx-tool[aria-pressed=\"true\"], .bx-pill[aria-pressed=\"true\"] { border-color: var(--bx-accent);",
        "  background: color-mix(in srgb, var(--bx-accent) 20%, transparent); }",
        ".bx-which { display: flex; flex: none; gap: 4px; margin-left: auto; }",
        ".bx-pill { height: 34px; padding: 0 12px; border-radius: 17px; border: 1px solid var(--bx-line); background: none;",
        "  font-size: 0.88em; }",
        ".bx-main { display: flex; flex-direction: column; gap: 12px; }",
        // The picture, and the boxes over it.
        ".bx-stage { display: grid; place-items: center; }",
        ".bx-frame { position: relative; width: min(100%, calc(70vh * var(--ratio, 1))); aspect-ratio: var(--ratio, 1);",
        "  border-radius: 8px; background: #141414; user-select: none; -webkit-user-select: none; -webkit-touch-callout: none;",
        "  touch-action: pan-y pinch-zoom; }",
        ".bx-image { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; border-radius: inherit;",
        "  pointer-events: none; }",
        ".bx-image:not([src]) { visibility: hidden; }",
        ".bx.full .bx-frame, .bx-frame.adding { touch-action: none; }",
        ".bx-frame.adding { cursor: crosshair; }",
        ".bx-layer { position: absolute; inset: 0; isolation: isolate; }",
        ".bx-box { position: absolute; border: 2px solid var(--c); border-radius: 4px; cursor: move;",
        "  background: color-mix(in srgb, var(--c) 12%, transparent); box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.55),",
        "  inset 0 0 0 1px rgba(0, 0, 0, 0.35); }",
        ".bx-box.part { border-width: 1.5px; border-style: dashed; background: none; }",
        ".bx-box:hover { background: color-mix(in srgb, var(--c) 22%, transparent); }",
        ".bx-box.on { background: color-mix(in srgb, var(--c) 30%, transparent); box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.7),",
        "  0 0 0 3px color-mix(in srgb, var(--c) 45%, transparent); }",
        ".bx-box.locked { pointer-events: none; opacity: 0.6; }",
        ".bx-frame.adding .bx-box { pointer-events: none; }",
        ".bx-box.wants { border-style: dashed; animation: bx-wants 1.4s ease-in-out infinite; }",
        ".bx-box.writing { animation: bx-wants 0.9s ease-in-out infinite; }",
        "@keyframes bx-wants { 50% { background: color-mix(in srgb, var(--c) 45%, transparent); } }",
        ".bx-tag { position: absolute; left: -2px; bottom: 100%; display: flex; align-items: center; gap: 3px;",
        "  max-width: max(100%, 96px); padding: 1px 6px; border-radius: 4px 4px 0 0; background: var(--c); color: #101010; font-size: 11px;",
        "  font-weight: 600; line-height: 16px; white-space: nowrap; overflow: hidden; pointer-events: none; }",
        ".bx-box.inside .bx-tag { bottom: auto; top: -2px; max-width: 100%; border-radius: 4px 0 4px 0; }",
        ".bx-tag span { overflow: hidden; text-overflow: ellipsis; }",
        ".bx-tag svg { flex: none; }",
        // A part says its name only while it is chosen or pointed at: a person has six.
        ".bx-box.part .bx-tag { display: none; }",
        ".bx-box.part:hover .bx-tag, .bx-box.part.only .bx-tag { display: flex; }",
        // What is chosen, with the corners and sides that size it.
        ".bx-held { position: absolute; z-index: 3; pointer-events: none; }",
        ".bx-held.many { outline: 2px dashed #ffffff; outline-offset: 2px; filter: drop-shadow(0 0 1px #000000); }",
        // What is chosen takes the finger, so dragging it never scrolls the page.
        ".bx-held::before { content: \"\"; position: absolute; inset: 0; pointer-events: auto; touch-action: none;",
        "  cursor: move; }",
        ".bx-held.tiny .bx-handle:not(.se) { display: none; }",
        ".bx-held.tiny .bx-handle.se { margin: -4px 0 0 -4px; }",
        ".bx-handle { position: absolute; width: 32px; height: 32px; margin: -16px 0 0 -16px; pointer-events: auto;",
        "  touch-action: none; display: grid; place-items: center; }",
        ".bx-handle::before { content: \"\"; width: 12px; height: 12px; border-radius: 3px; background: #ffffff;",
        "  box-shadow: 0 0 0 1.5px #101010; }",
        ".bx-handle.nw { left: 0; top: 0; cursor: nwse-resize; } .bx-handle.ne { left: 100%; top: 0; cursor: nesw-resize; }",
        ".bx-handle.se { left: 100%; top: 100%; cursor: nwse-resize; }",
        ".bx-handle.sw { left: 0; top: 100%; cursor: nesw-resize; }",
        ".bx-handle.n { left: 50%; top: 0; cursor: ns-resize; } .bx-handle.s { left: 50%; top: 100%; cursor: ns-resize; }",
        ".bx-handle.w { left: 0; top: 50%; cursor: ew-resize; } .bx-handle.e { left: 100%; top: 50%; cursor: ew-resize; }",
        ".bx-band { position: absolute; z-index: 4; border: 2px dashed #ffffff; background: rgba(255, 255, 255, 0.18);",
        "  box-shadow: 0 0 0 1px #000000; pointer-events: none; }",
        ".bx-hint { position: absolute; z-index: 5; left: 50%; top: 10px; transform: translateX(-50%); max-width: 92%;",
        "  padding: 6px 12px; border-radius: 16px; background: rgba(0, 0, 0, 0.78); color: #ffffff; font-size: 13px;",
        "  text-align: center; pointer-events: none; }",
        // What is chosen, and every box.
        ".bx-side { display: flex; flex-direction: column; gap: 12px; min-width: 0; }",
        ".bx-detail { display: flex; flex-direction: column; gap: 8px; }",
        ".bx-detail-head { display: flex; align-items: center; gap: 8px; }",
        ".bx-dot { flex: none; width: 12px; height: 12px; border-radius: 4px; background: var(--c); }",
        ".bx-field { display: flex; flex-direction: column; gap: 4px; }",
        ".bx-text, .bx-line { width: 100%; padding: 8px 10px; border-radius: 9px; border: 1px solid var(--bx-line);",
        "  background: var(--bx-field); resize: vertical; }",
        "@media (pointer: coarse) { .bx .bx-text, .bx .bx-line { font-size: max(16px, 1em); } }",
        ".bx-kinds { display: flex; gap: 6px; }",
        ".bx-write { display: flex; align-items: center; justify-content: space-between; gap: 10px; }",
        ".bx-busy { font-size: 0.9em; animation: bx-busy 1.2s ease-in-out infinite; }",
        "@keyframes bx-busy { 50% { opacity: 0.45; } }",
        ".bx-act { display: inline-flex; align-items: center; justify-content: center; gap: 6px; min-height: 40px;",
        "  padding: 0 14px; border-radius: 9px; border: 1px solid var(--bx-line); background: none; }",
        ".bx-act.primary { border-color: var(--bx-accent); font-weight: 600;",
        "  background: color-mix(in srgb, var(--bx-accent) 22%, transparent); }",
        // In a reply the list is chips; in the full view a row each, beside the picture.
        ".bx-list { display: flex; flex-wrap: wrap; gap: 6px; }",
        ".bx-row { display: flex; align-items: center; max-width: 100%; border-radius: 9px; border: 1px solid var(--bx-line); }",
        ".bx-row.on { border-color: var(--bx-accent); background: color-mix(in srgb, var(--bx-accent) 14%, transparent); }",
        ".bx-row.wants { border-style: dashed; }",
        ".bx-row-name { display: flex; align-items: center; gap: 7px; min-width: 0; min-height: 36px; padding: 0 2px 0 9px;",
        "  border: 0; background: none; font-size: 0.88em; text-align: left; }",
        ".bx-row.part .bx-dot { width: 8px; height: 8px; border-radius: 50%; }",
        ".bx-row-lock { flex: none; display: grid; place-items: center; width: 34px; height: 36px; padding: 0; border: 0;",
        "  background: none; opacity: 0.4; }",
        ".bx-row-lock[aria-pressed=\"true\"], .bx-row-lock:hover { opacity: 1; }",
        ".bx-whole summary { cursor: pointer; font-size: 0.92em; min-height: 32px; display: list-item; }",
        ".bx-whole .bx-field { margin: 6px 0; }",
        ".bx-foot { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 12px; }",
        ".bx-foot-start, .bx-foot-end { display: flex; align-items: center; gap: 8px; min-width: 0; }",
        ".bx-foot-end { margin-left: auto; }",
        ".bx-state { font-size: 0.86em; color: var(--bx-quiet); }",
        ".bx-state.wants { color: var(--body-text-color, inherit); }",
        "@container (max-width: 520px) {",
        "  .bx-tools { flex-wrap: wrap; }",
        "  .bx-foot-end { flex: 1 1 100%; } .bx-foot-end .bx-act { flex: 1 1 0; }",
        "  .bx-foot-end .bx-run { flex-grow: 1.6; }",
        "}",
        // The full view: the picture as large as it fits, everything else beside it, or under
        // it on a phone.
        ".bx.full { width: 100%; height: 100%; }",
        ".bx.full .bx-in { height: 100%; padding: 0; border: 0; border-radius: 0; background: none; }",
        ".bx.full .bx-main { flex: 1 1 auto; min-height: 0; }",
        ".bx.full .bx-stage { flex: none; padding: 9px; }",
        ".bx.full .bx-frame { width: min(100%, calc(42vh * var(--ratio, 1))); }",
        ".bx.full .bx-side { flex: 1 1 auto; min-height: 0; overflow-y: auto; overscroll-behavior: contain; padding: 2px; }",
        "@container (min-width: 760px) {",
        "  .bx.full .bx-main { flex-direction: row; gap: 18px; }",
        "  .bx.full .bx-stage { flex: 1 1 auto; min-width: 0; min-height: 0; padding: 0; container-type: size; }",
        "  .bx.full .bx-frame { width: min(calc(100cqw - 18px), calc((100cqh - 18px) * var(--ratio, 1))); }",
        "  .bx.full .bx-side { flex: 0 0 clamp(270px, 30%, 380px); }",
        "  .bx.full .bx-list { flex-direction: column; flex-wrap: nowrap; gap: 3px; }",
        "  .bx.full .bx-row { border-color: transparent; }",
        "  .bx.full .bx-row.on { border-color: var(--bx-accent); }",
        "  .bx.full .bx-row.part { margin-left: 16px; }",
        "  .bx.full .bx-row-name { flex: 1 1 auto; }",
        "}",
        "@media (prefers-reduced-motion: reduce) { .bx-box, .bx-busy { animation: none !important; } }",
    ].join("\n");

    NS.boxEditor = {Panel, opening, wordRow, offeredRows, offeredTitle, nameOf, mapped, STYLE};
})();
