/*
 * LoRA compare, in a Conversation+ reply; and the Lora Viewer of a macro in its
 * conversation (docs/28-conversation-plus.md).
 *
 * Asked for on 2026-12-22: "it should make the LLM reply with a brand new subcomponent ...
 * I should see a component that comes back in the sub component of the reply that lets me
 * choose which to keep and apply to my current run. So I might want to keep all the LoRa of
 * the first macro and 2 of the LoRa from a image that contains a macro"; and "a way in which
 * we need to bring over the Laura viewer from the text to image page. so I can directly edit
 * or add LoRa while still in the conversation+ mode". Drawn as the mock the user approved.
 *
 *   Panel      what the reply to a message with @lora.compare holds under its words: both
 *              sides' LoRAs, a strength of each on each side, the ones kept filled in;
 *              which of the two macros they go to; Apply & run, Apply, and, behind the
 *              dots, saving them into the macro or as a new one. Once applied it is folded
 *              to what was kept, with Change and Put its own back. The server says what is
 *              compared and what was chosen (mc_plus_compare.view); what is being chosen
 *              is this page's until it is applied.
 *   openMacro  the Lora Viewer (javascript/model_chain_lora_viewer.js, Txt2Img's own) on
 *              the LoRAs a Forge macro runs with in the conversation, opened from a
 *              card's LoRAs button and from the room's top bar.
 *
 * The cards of the room, the Forge Assistant's panel and the WanGP studio draw it
 * (forge_assistant_plus.js, `Cards`), each inside a shadow root with `STYLE` in it.
 * Nothing is held open: a request is one bounded POST.
 */
(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const MIN = -5;
    const MAX = 5;
    const STEP = 0.05;
    // What the server takes, which a box may hold past the slider's ends.
    const LOWEST = -10;
    const HIGHEST = 10;
    const USE_MS = 20000;
    const SVG_NS = "http://www.w3.org/2000/svg";
    const ICONS = {
        check: ["m5 12 5 5 9-10"],
        plus: ["M12 5v14M5 12h14"],
        dots: ["M5 12h.01M12 12h.01M19 12h.01"],
        back: ["M9 14 4 9l5-5", "M4 9h10a6 6 0 0 1 0 12h-3"],
        sliders: ["M4 7h10M18 7h2M4 17h4M12 17h8", "M18 7a2 2 0 1 1-4 0 2 2 0 0 1 4 0", "M12 17a2 2 0 1 1-4 0 2 2 0 0 1 4 0"],
    };
    const KEPT_HERE = "In this conversation, until you put its own back.";
    const WRITING = "The reply is still being written.";
    const NO_PROMPT = "It has nothing here to run again yet: Apply, then ask for a picture with it.";
    const RUN_TITLE = "Its last prompt again, at the same seed, with these LoRAs";
    const VIEWER_MISSING = "The Lora Viewer did not load. Reload the page.";

    function make(doc, tag, className, text) {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function button(doc, className, text, title) {
        const node = make(doc, "button", className, text);
        node.type = "button";
        if (title) node.title = title;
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
            path.setAttribute("stroke-width", name === "dots" ? "3" : "2");
            path.setAttribute("stroke-linecap", "round");
            path.setAttribute("stroke-linejoin", "round");
            svg.appendChild(path);
        });
        return svg;
    }

    function idOf(one) {
        return String((one && (one.file || one.name)) || "").toLowerCase();
    }

    /** A LoRA's name without its file's ending. */
    function shortName(one) {
        return String((one && (one.file || one.name)) || "").replace(/\.(safetensors|sft|ckpt|pt|bin)$/i, "");
    }

    function two(value) {
        return (Math.round(Number(value) * 100) / 100).toFixed(2);
    }

    function snapped(value) {
        return Math.max(MIN, Math.min(MAX, Number((Math.round(value / STEP) * STEP).toFixed(2))));
    }

    function count(many) {
        return many === 0 ? "no LoRAs" : many === 1 ? "1 LoRA" : many + " LoRAs";
    }

    function initials(name) {
        const parts = String(name).split(/[_\-\s.]+/).filter(Boolean);
        return (parts.length > 1 ? parts[0].charAt(0) + parts[1].charAt(0) : String(name).slice(0, 2)).toUpperCase();
    }

    // -- the panel ------------------------------------------------------------------ //

    /** `env`: `doc()` the document it is drawn in, `api(path, options)`, `picture(url)` and
     *  `loraPicture(url)` -- a promise of what an <img> can show -- `tell(text, kind)` the
     *  place's status line, `selection()` `{character, thread}`, `done(found)` after a press
     *  that changed something. */
    function Panel(env) {
        this.env = env;
        this.data = null;
        this.key = "";
        this.stale = "";
        this.node = null;
        this.changing = false;
        this.picks = new Map();
        this.extra = [];
        this.target = "";
        this.open = "";
        this.menu = "";
        this.busy = false;
        this.writing = false;
        this.rows = [];
    }

    /** The compare as the server says it now, and whether its reply is still being
     *  written; the node to draw. What is being chosen here is kept through it. */
    Panel.prototype.update = function (data, writing) {
        const key = JSON.stringify(data);
        const doc = this.env.doc();
        const writes = !!writing !== this.writing;
        this.writing = !!writing;
        // A snapshot asked for before the last press, which the press's own answer replaced.
        if (this.node && key === this.stale) {
            if (writes) this.paint();
            return this.node;
        }
        if (!this.node || this.node.ownerDocument !== doc || key !== this.key) {
            const first = !this.data;
            this.key = key;
            this.stale = "";
            this.take(data, first);
            this.build(doc);
        } else if (writes) this.paint();
        return this.node;
    };

    Panel.prototype.take = function (data, first) {
        const chosen = data.chosen;
        this.data = data;
        const known = (id) => data.targets.some((one) => one.macro_id === id);
        if (chosen && !this.changing) {
            this.picks = new Map();
            this.extra = [];
            chosen.picks.forEach((one) => this.keepOne(one, one.from, Number(one.weight)));
            if (known(chosen.macro_id)) this.target = chosen.macro_id;
        } else if (first) {
            data.rows.filter((row) => row.a !== null).forEach((row) => this.keepOne(row, "a", row.a));
        }
        if (!known(this.target)) this.target = data.targets.length ? data.targets[0].macro_id : "";
    };

    /** One LoRA kept: one of neither side is a row of its own. */
    Panel.prototype.keepOne = function (one, from, weight) {
        const id = idOf(one);
        this.picks.set(id, {from: from || "", weight});
        if (!this.data.rows.some((row) => idOf(row) === id) && !this.extra.some((row) => idOf(row) === id)) {
            this.extra.push({name: one.name, file: one.file || one.name, url: one.url || "",
                             words: one.words || [], a: null, b: null});
        }
    };

    Panel.prototype.targetOf = function () {
        return this.data.targets.find((one) => one.macro_id === this.target) || null;
    };

    /** The LoRAs kept, in the rows' order: `{name, file, weight, from, url}` each. */
    Panel.prototype.kept = function () {
        return this.data.rows.concat(this.extra).filter((row) => this.picks.has(idOf(row))).map((row) => {
            const pick = this.picks.get(idOf(row));
            return {name: row.name, file: row.file, weight: pick.weight, from: pick.from, url: row.url,
                    words: row.words || []};
        });
    };

    /** Folded to what was kept: applied, and not being changed. */
    Panel.prototype.folded = function () {
        return !!this.data.chosen && !this.changing;
    };

    Panel.prototype.build = function (doc) {
        const node = make(doc, "section", "compare");
        node.setAttribute("aria-label", "LoRA compare");
        const inner = make(doc, "div", "compare-in");
        node.appendChild(inner);
        this.rows = [];
        this.parts = {};
        if (this.folded()) this.buildKept(doc, inner);
        else this.buildChoosing(doc, inner);
        if (this.node && this.node.parentNode && this.node.ownerDocument === doc) {
            this.node.parentNode.replaceChild(node, this.node);
        }
        this.node = node;
        this.paint();
    };

    Panel.prototype.rebuild = function () {
        const inside = this.node && this.node.getRootNode ? this.node.getRootNode() : null;
        const focus = inside && inside.activeElement && this.node.contains(inside.activeElement)
            ? inside.activeElement.getAttribute("data-focus") : "";
        this.build(this.node.ownerDocument);
        const again = focus ? this.node.querySelector("[data-focus=\"" + focus + "\"]") : null;
        if (again) again.focus({preventScroll: true});
    };

    Panel.prototype.badge = function (doc, from) {
        return make(doc, "span", "cmp-badge" + (from ? " " + from : " more"), from ? from.toUpperCase() : "+");
    };

    Panel.prototype.thumb = function (doc, className, url, name, whose) {
        const holder = make(doc, "span", className);
        const letters = make(doc, "span", "cmp-initials", initials(name));
        letters.setAttribute("aria-hidden", "true");
        holder.appendChild(letters);
        if (url) {
            Promise.resolve(whose === "lora" ? this.env.loraPicture(url) : this.env.picture(url)).then((src) => {
                if (!src) return;
                const image = make(doc, "img");
                image.alt = "";
                image.draggable = false;
                image.addEventListener("load", () => letters.remove());
                image.addEventListener("error", () => image.remove());
                image.src = src;
                holder.appendChild(image);
            }, () => null);
        }
        return holder;
    };

    // -- choosing -------------------------------------------------------------------- //

    Panel.prototype.buildChoosing = function (doc, inner) {
        const data = this.data;
        const head = make(doc, "div", "cmp-head");
        head.appendChild(make(doc, "h3", "cmp-title", "LoRA compare"));
        head.appendChild(make(doc, "span", "cmp-quiet", data.label));
        inner.appendChild(head);
        const sides = make(doc, "div", "cmp-sides");
        this.parts.sides = {};
        ["a", "b"].forEach((side) => sides.appendChild(this.sideNode(doc, side)));
        inner.appendChild(sides);

        const list = make(doc, "div", "cmp-list");
        const heads = make(doc, "div", "cmp-row cmp-heads");
        ["", "A", "B", "Strength to use", ""].forEach((text) => heads.appendChild(make(doc, "span", "", text)));
        heads.setAttribute("aria-hidden", "true");
        list.appendChild(heads);
        [["In both", (row) => row.a !== null && row.b !== null],
         ["Only in A", (row) => row.a !== null && row.b === null],
         ["Only in B", (row) => row.a === null && row.b !== null],
         ["Added", (row) => row.a === null && row.b === null]].forEach(([title, belongs]) => {
            const mine = data.rows.concat(this.extra).filter(belongs);
            if (!mine.length) return;
            list.appendChild(make(doc, "h4", "cmp-group", title));
            mine.forEach((row) => list.appendChild(this.rowNode(doc, row)));
        });
        if (!data.rows.length && !this.extra.length) {
            list.appendChild(make(doc, "p", "cmp-quiet", "Neither has a LoRA."));
        }
        const add = button(doc, "cmp-add", undefined, "Find another LoRA for it in the Lora Viewer");
        add.appendChild(icon(doc, "plus"));
        add.appendChild(make(doc, "span", "", "Add another LoRA\u2026"));
        add.setAttribute("data-focus", "add");
        add.addEventListener("click", () => this.addAnother(add));
        this.parts.add = add;
        list.appendChild(add);
        inner.appendChild(list);
        inner.appendChild(this.footNode(doc));
    };

    Panel.prototype.sideNode = function (doc, letter) {
        const side = this.data[letter];
        const node = button(doc, "cmp-side");
        node.setAttribute("data-focus", "side-" + letter);
        const picture = make(doc, "span", "cmp-side-picture");
        picture.appendChild(this.thumb(doc, "cmp-side-thumb", side.url, side.macro || side.word, "picture"));
        picture.appendChild(this.badge(doc, letter));
        node.appendChild(picture);
        const words = make(doc, "span", "cmp-side-words");
        words.appendChild(make(doc, "span", "cmp-side-name", side.word));
        words.appendChild(make(doc, "span", "cmp-quiet cmp-cut", side.what));
        const all = make(doc, "span", "cmp-side-all");
        words.appendChild(all);
        node.appendChild(words);
        node.addEventListener("click", () => this.keepAll(letter));
        this.parts.sides[letter] = {node, all};
        return node;
    };

    Panel.prototype.rowNode = function (doc, row) {
        const id = idOf(row);
        const name = shortName(row);
        const node = make(doc, "div", "cmp-row");
        const lora = button(doc, "cmp-lora");
        lora.title = row.file || row.name;
        lora.setAttribute("data-focus", "lora-" + id);
        lora.appendChild(this.thumb(doc, "cmp-thumb", row.url, name, "lora"));
        const words = make(doc, "span", "cmp-lora-words");
        words.appendChild(make(doc, "span", "cmp-lora-name", name));
        const said = make(doc, "span", "cmp-lora-said");
        words.appendChild(said);
        if ((row.words || []).length) words.appendChild(make(doc, "span", "cmp-lora-triggers", row.words.join(", ")));
        lora.appendChild(words);
        lora.addEventListener("click", () => {
            this.open = this.open === id ? "" : id;
            this.paint();
        });
        node.appendChild(lora);
        const chips = {};
        ["a", "b"].forEach((side) => {
            if (row[side] === null) {
                const none = make(doc, "span", "cmp-none", "\u2013");
                none.setAttribute("aria-hidden", "true");
                node.appendChild(none);
                return;
            }
            const chip = button(doc, "cmp-chip " + side, two(row[side]), "Keep it at " + side.toUpperCase() + "'s strength");
            chip.setAttribute("aria-label", name + " from " + side.toUpperCase() + " at " + two(row[side]));
            chip.setAttribute("data-focus", side + "-" + id);
            chip.addEventListener("click", () => {
                const pick = this.picks.get(id);
                if (pick && pick.from === side && pick.weight === row[side]) this.picks.delete(id);
                else this.picks.set(id, {from: side, weight: row[side]});
                this.paint();
            });
            chips[side] = chip;
            node.appendChild(chip);
        });
        const slide = make(doc, "div", "cmp-slide");
        const less = button(doc, "cmp-step", "\u2212", "Weaker");
        less.setAttribute("aria-label", "Weaker: " + name);
        const range = make(doc, "input", "cmp-range");
        range.type = "range";
        range.min = String(MIN);
        range.max = String(MAX);
        range.step = String(STEP);
        range.setAttribute("aria-label", "Strength of " + name);
        const more = button(doc, "cmp-step", "+", "Stronger");
        more.setAttribute("aria-label", "Stronger: " + name);
        range.addEventListener("input", () => this.weigh(row, Number(range.value)));
        less.addEventListener("click", () => this.weigh(row, snapped(this.weightOf(row) - STEP)));
        more.addEventListener("click", () => this.weigh(row, snapped(this.weightOf(row) + STEP)));
        slide.appendChild(less);
        slide.appendChild(range);
        slide.appendChild(more);
        node.appendChild(slide);
        const value = make(doc, "input", "cmp-value");
        value.type = "text";
        value.inputMode = "decimal";
        value.autocomplete = "off";
        value.setAttribute("aria-label", "Strength of " + name + ", typed");
        const typed = () => {
            const wanted = Number(String(value.value).trim().replace(",", ".").replace("\u2212", "-"));
            if (String(value.value).trim() && isFinite(wanted)) {
                this.weigh(row, Math.max(LOWEST, Math.min(HIGHEST, Math.round(wanted * 1000) / 1000)));
            } else this.paint();
        };
        value.addEventListener("change", typed);
        value.addEventListener("keydown", (event) => {
            if (event.key === "Enter") {
                event.preventDefault();
                typed();
            }
            // Forge's keys -- Ctrl+Enter, Escape -- are not for a strength being typed.
            event.stopPropagation();
        });
        node.appendChild(value);
        this.rows.push({id, row, node, lora, said, chips, range, value});
        return node;
    };

    /** What a row's slider starts from: its kept strength, else its side's own. */
    Panel.prototype.weightOf = function (row) {
        const pick = this.picks.get(idOf(row));
        if (pick) return pick.weight;
        return row.a !== null ? row.a : row.b !== null ? row.b : 0.5;
    };

    /** A strength of the reader's own: the LoRA is kept at it, as its side's. */
    Panel.prototype.weigh = function (row, weight) {
        const pick = this.picks.get(idOf(row));
        const from = pick ? pick.from : row.a !== null ? "a" : row.b !== null ? "b" : "";
        this.picks.set(idOf(row), {from, weight});
        this.paint();
    };

    /** Every LoRA of a side kept, what is kept of them already as it is; pressed with all
     *  of them kept, those that came from it are left out again. */
    Panel.prototype.keepAll = function (side) {
        const mine = this.data.rows.filter((row) => row[side] !== null);
        const missing = mine.filter((row) => !this.picks.has(idOf(row)));
        const own = mine.filter((row) => (this.picks.get(idOf(row)) || {}).from === side);
        if (missing.length) missing.forEach((row) => this.picks.set(idOf(row), {from: side, weight: row[side]}));
        else if (own.length) own.forEach((row) => this.picks.delete(idOf(row)));
        else mine.forEach((row) => this.picks.set(idOf(row), {from: side, weight: row[side]}));
        this.paint();
    };

    Panel.prototype.footNode = function (doc) {
        const foot = make(doc, "div", "cmp-foot");
        const total = make(doc, "div", "cmp-total");
        this.parts.total = make(doc, "strong");
        this.parts.split = make(doc, "span", "cmp-quiet");
        total.appendChild(this.parts.total);
        total.appendChild(this.parts.split);
        foot.appendChild(total);
        const targets = this.data.targets;
        this.parts.targets = [];
        if (!targets.length) {
            foot.appendChild(make(doc, "p", "cmp-quiet", "The macros it compares are gone, so nothing can be "
                + "changed from here."));
            return foot;
        }
        const goal = make(doc, "div", "cmp-goal");
        goal.appendChild(make(doc, "span", "cmp-quiet", "Use them in"));
        const pills = make(doc, "div", "cmp-pills");
        pills.setAttribute("role", "group");
        pills.setAttribute("aria-label", "Which macro uses them");
        targets.forEach((target) => {
            const pill = button(doc, "cmp-pill", target.word, target.temporary
                ? "The settings " + target.word.replace(/'s settings$/, "") + " carries, in this conversation" : "");
            pill.setAttribute("data-focus", "goal-" + target.macro_id);
            pill.addEventListener("click", () => {
                this.target = target.macro_id;
                this.menu = "";
                this.rebuild();
            });
            pills.appendChild(pill);
            this.parts.targets.push({id: target.macro_id, node: pill});
        });
        goal.appendChild(pills);
        foot.appendChild(goal);
        const acts = make(doc, "div", "cmp-acts");
        const run = button(doc, "cmp-act cmp-run primary", "Apply & run", RUN_TITLE);
        run.setAttribute("data-focus", "run");
        run.addEventListener("click", () => this.use("apply", {run: true}));
        const apply = button(doc, "cmp-act", "Apply", "Use them for every run of it in this conversation, and run "
            + "nothing now");
        apply.setAttribute("data-focus", "apply");
        apply.addEventListener("click", () => this.use("apply"));
        const more = button(doc, "cmp-act cmp-more", undefined, "More: save them into a macro");
        more.setAttribute("aria-label", "More");
        more.setAttribute("aria-expanded", String(!!this.menu));
        more.setAttribute("data-focus", "more");
        more.appendChild(icon(doc, "dots"));
        more.addEventListener("click", () => {
            this.menu = this.menu ? "" : "open";
            this.rebuild();
        });
        acts.appendChild(run);
        acts.appendChild(apply);
        acts.appendChild(more);
        foot.appendChild(acts);
        this.parts.run = run;
        this.parts.acts = [apply, more];
        if (this.menu) foot.appendChild(this.menuNode(doc));
        return foot;
    };

    Panel.prototype.menuNode = function (doc) {
        const target = this.targetOf();
        const menu = make(doc, "div", "cmp-menu");
        if (target && !target.temporary) {
            const into = button(doc, "cmp-menu-item", "Save into " + target.word, "Its own LoRAs from now on, in every "
                + "conversation");
            into.setAttribute("data-focus", "into");
            into.addEventListener("click", () => this.use("save"));
            menu.appendChild(into);
            this.parts.acts.push(into);
        }
        if (this.menu === "name") {
            const form = make(doc, "div", "cmp-name");
            const name = make(doc, "input", "cmp-name-input");
            name.type = "text";
            name.placeholder = "A name, or leave it empty";
            name.autocomplete = "off";
            name.spellcheck = false;
            name.setAttribute("autocapitalize", "off");
            name.setAttribute("aria-label", "The new macro's name");
            name.setAttribute("data-focus", "name");
            const save = button(doc, "cmp-act", "Save");
            const done = () => this.use("new", {name: name.value.trim()});
            save.addEventListener("click", done);
            name.addEventListener("keydown", (event) => {
                event.stopPropagation();
                if (event.key === "Enter" && !event.isComposing) {
                    event.preventDefault();
                    done();
                }
            });
            form.appendChild(name);
            form.appendChild(save);
            menu.appendChild(form);
            this.parts.acts.push(save);
        } else {
            const fresh = button(doc, "cmp-menu-item", "Save as a new macro\u2026", "The macro with these LoRAs, beside "
                + "the one it is made of");
            fresh.setAttribute("data-focus", "fresh");
            fresh.addEventListener("click", () => {
                this.menu = "name";
                this.rebuild();
                const name = this.node.querySelector(".cmp-name-input");
                if (name) name.focus({preventScroll: true});
            });
            menu.appendChild(fresh);
            this.parts.acts.push(fresh);
        }
        return menu;
    };

    // -- kept ------------------------------------------------------------------------- //

    Panel.prototype.buildKept = function (doc, inner) {
        const target = this.targetOf();
        const kept = this.kept();
        const now = this.data.chosen.state === "now";
        const word = target && target.macro_id === this.data.chosen.macro_id ? target.word : "Its macro";
        const many = !!(target && target.temporary);
        const head = make(doc, "h3", "cmp-done");
        if (now) {
            const mark = make(doc, "span", "cmp-mark");
            mark.appendChild(icon(doc, "check", 16));
            head.appendChild(mark);
        }
        head.appendChild(make(doc, "span", "", now ? word + (many ? " now use " : " now uses ") + count(kept.length)
            : "You chose " + count(kept.length) + " for " + word + " here"));
        inner.appendChild(head);
        if (kept.length) {
            const chips = make(doc, "div", "cmp-kept");
            kept.forEach((one) => {
                const chip = make(doc, "span", "cmp-kept-one");
                chip.title = one.file || one.name;
                chip.appendChild(this.badge(doc, one.from));
                chip.appendChild(make(doc, "span", "cmp-cut", shortName(one)));
                chip.appendChild(make(doc, "span", "cmp-kept-weight", two(one.weight)));
                chips.appendChild(chip);
            });
            inner.appendChild(chips);
        }
        inner.appendChild(make(doc, "p", "cmp-quiet", now ? KEPT_HERE : "It runs with other LoRAs now."));
        if (!target) return;
        const acts = make(doc, "div", "cmp-acts");
        const change = button(doc, "cmp-act", "Change", "Choose again");
        change.setAttribute("data-focus", "change");
        change.addEventListener("click", () => {
            this.changing = true;
            this.menu = "";
            this.rebuild();
        });
        const back = button(doc, "cmp-act", undefined, now ? "The macro's own LoRAs again, in this conversation" : "");
        back.setAttribute("data-focus", "back");
        if (now) back.appendChild(icon(doc, "back"));
        back.appendChild(make(doc, "span", "", now ? "Put its own back" : "Use them again"));
        back.addEventListener("click", () => this.use(now ? "own" : "apply"));
        acts.appendChild(change);
        acts.appendChild(back);
        inner.appendChild(acts);
        this.parts.acts = [change, back];
    };

    // -- painting --------------------------------------------------------------------- //

    /** What the picks say, written into the nodes there are: a slider under a hand stays
     *  the same slider. */
    Panel.prototype.paint = function () {
        const parts = this.parts || {};
        (parts.acts || []).forEach((node) => { node.disabled = this.busy; });
        if (this.folded()) return;
        this.rows.forEach((one) => {
            const pick = this.picks.get(one.id);
            const row = one.row;
            const open = this.open === one.id;
            one.node.classList.toggle("kept", !!pick);
            one.node.classList.toggle("open", open);
            one.lora.setAttribute("aria-expanded", String(open));
            const side = pick && pick.from ? pick.from.toUpperCase() : "";
            one.said.textContent = !pick ? "Left out" : !side ? "Added at " + two(pick.weight)
                : pick.weight === row[pick.from] ? "Kept from " + side : "Kept at your " + two(pick.weight);
            ["a", "b"].forEach((letter) => {
                const chip = one.chips[letter];
                if (chip) chip.setAttribute("aria-pressed", String(!!pick && pick.from === letter));
            });
            const weight = String(this.weightOf(row));
            if (one.range.value !== weight) one.range.value = weight;
            const root = one.value.getRootNode ? one.value.getRootNode() : null;
            if (!root || root.activeElement !== one.value || pick) one.value.value = pick ? two(pick.weight) : "off";
        });
        ["a", "b"].forEach((side) => {
            const part = parts.sides && parts.sides[side];
            if (!part) return;
            const mine = this.data.rows.filter((row) => row[side] !== null);
            const full = mine.length > 0 && mine.every((row) => this.picks.has(idOf(row)));
            part.node.setAttribute("aria-pressed", String(full));
            part.node.disabled = !mine.length;
            part.all.textContent = "";
            if (full) part.all.appendChild(icon(part.all.ownerDocument, "check", 14));
            part.all.appendChild(make(part.all.ownerDocument, "span", full ? "" : "cmp-link",
                !mine.length ? "No LoRAs" : full ? (mine.length === 1 ? "Its one kept" : "All " + mine.length + " kept")
                    : mine.length === 1 ? "Keep its one" : "Keep all " + mine.length));
        });
        const kept = this.kept();
        const from = (side) => kept.filter((one) => one.from === side).length;
        parts.total.textContent = "Keep " + count(kept.length);
        parts.split.textContent = from("a") + " from A, " + from("b") + " from B"
            + (from("") ? ", " + from("") + " added" : "");
        (parts.targets || []).forEach((one) => one.node.setAttribute("aria-pressed", String(one.id === this.target)));
        const target = this.targetOf();
        if (parts.run) {
            const why = this.writing ? WRITING : target && !target.runs ? NO_PROMPT : "";
            parts.run.disabled = this.busy || !!why;
            parts.run.title = why || RUN_TITLE;
        }
        parts.add.disabled = this.busy || !target;
    };

    // -- pressed ---------------------------------------------------------------------- //

    /** What is kept, sent: applied (and run), saved, or the macro's own put back. */
    Panel.prototype.use = function (act, more) {
        const target = this.targetOf();
        if (this.busy || !target) return Promise.resolve(false);
        this.busy = true;
        this.paint();
        // A new macro's name that was taken, saved again, replaces the macro that has it.
        const name = act === "new" && more ? String(more.name || "") : "";
        if (name && this.taken === name) more = Object.assign({}, more, {replace: true});
        this.taken = "";
        const where = this.env.selection();
        const loras = this.kept().map((one) => ({name: one.name, file: one.file, weight: one.weight, from: one.from}));
        return this.env.api("/loras/use", {deadline: USE_MS, json: Object.assign({
            character: where.character, thread: where.thread, macro: target.macro_id, do: act, compare: this.data.id,
            loras}, more || {})}).then((found) => {
            this.busy = false;
            this.env.tell(found.said, more && more.run && !found.ran ? "warn" : "info");
            if (act !== "new") this.changing = false;
            this.menu = "";
            if (found.compare) {
                const key = JSON.stringify(found.compare);
                this.stale = key === this.key ? "" : this.key;
                this.key = key;
                this.take(found.compare, false);
            }
            this.rebuild();
            this.env.done(found);
            return true;
        }, (error) => {
            this.busy = false;
            if (error && error.code === "taken") this.taken = name;
            this.paint();
            this.env.tell((error && error.message) || "Those LoRAs could not be kept.", "warn");
            return false;
        });
    };

    /** Add another LoRA…: the Lora Viewer over what is kept, for the macro they go to;
     *  Done brings its list back here. */
    Panel.prototype.addAnother = function (opener) {
        const target = this.targetOf();
        if (this.busy || !target) return;
        this.busy = true;
        this.paint();
        const where = this.env.selection();
        this.env.api("/loras/macro", {deadline: USE_MS, json: {character: where.character, thread: where.thread,
                                                              macro: target.macro_id}}).then((found) => {
            this.busy = false;
            this.paint();
            const kept = this.kept();
            const names = found.fits || [];
            const opened = openViewer({
                line: "For " + target.word,
                loras: kept.map((one) => ({name: one.name, weight: one.weight,
                                           label: one.from ? "From " + one.from.toUpperCase() : "Added"})),
                names, weight: found.default, placeholder: "Add a " + found.label + " LoRA\u2026",
                empty: "No LoRAs kept.", applyLabel: "Done",
                apply: (chosen) => {
                    const before = new Map(kept.map((one) => [one.name.toLowerCase(), one]));
                    this.picks = new Map();
                    chosen.forEach((one) => {
                        const was = before.get(one.name.toLowerCase());
                        const fresh = names.find((entry) => entry.tag === one.name) || {};
                        this.keepOne(was || {name: one.name, file: fresh.file || one.name, url: fresh.url},
                                     was ? was.from : "", one.weight);
                    });
                    this.rebuild();
                },
            }, opener);
            if (!opened) this.env.tell(VIEWER_MISSING, "warn");
        }, (error) => {
            this.busy = false;
            this.paint();
            this.env.tell((error && error.message) || "Its LoRAs could not be read.", "warn");
        });
    };

    // -- the Lora Viewer of a macro in the conversation ------------------------------- //

    function openViewer(source, opener) {
        const viewer = window.mcLoraViewer;
        return !!(viewer && typeof viewer.openFor === "function" && viewer.openFor(source, opener));
    }

    /** The Lora Viewer on what a Forge macro runs with in this conversation. `env` as the
     *  Panel's; `macro` its id or name; `job` the card it was opened from, which Apply &
     *  run runs again, else its newest run is. */
    function openMacro(env, macro, job, opener) {
        const where = env.selection();
        if (opener) opener.disabled = true;
        const body = {character: where.character, thread: where.thread, macro};
        return env.api("/loras/macro", {deadline: USE_MS, json: body}).then((found) => {
            if (opener) opener.disabled = false;
            const word = found.temporary ? "This picture's settings" : "@" + found.macro;
            let taken = "";
            const use = (act, loras, more) => env.api("/loras/use", {deadline: USE_MS, json: Object.assign({
                character: where.character, thread: where.thread, macro: found.macro_id, do: act,
                loras: (loras || []).map((one) => ({name: one.name, weight: one.weight}))}, more || {})})
                .then((answer) => {
                    env.tell(answer.said, more && more.run && !answer.ran ? "warn" : "info");
                    env.done(answer);
                });
            const menu = [];
            if (!found.temporary) {
                menu.push({label: "Save into " + word, act: (loras) => use("save", loras)});
            }
            menu.push({label: "Save as a new macro\u2026", named: true, act: (loras, name) => {
                // As the Panel's: a taken name saved again replaces the macro that has it.
                const replace = !!name && taken === name;
                taken = "";
                return use("new", loras, replace ? {name, replace: true} : {name}).catch((error) => {
                    if (error && error.code === "taken") taken = name;
                    throw error;
                });
            }});
            if (found.chosen) menu.push({label: "Put its own back", act: () => use("own")});
            const opened = openViewer({
                line: word + " in this conversation",
                loras: found.loras.map((one) => ({name: one.name, weight: one.weight,
                                                  label: one.from === "macro" ? "Macro" : "Added"})),
                names: found.fits || [], weight: found.default, placeholder: "Add a " + found.label + " LoRA\u2026",
                empty: word + " has no LoRAs here.", applyLabel: "Apply", runLabel: "Apply & run",
                runs: !!(job || found.runs), runTitle: job || found.runs ? RUN_TITLE : NO_PROMPT,
                menu,
                apply: (loras, run) => use("apply", loras, run ? {run: true, job: job || ""} : {}),
            }, opener);
            if (!opened) env.tell(VIEWER_MISSING, "warn");
            return opened;
        }, (error) => {
            if (opener) opener.disabled = false;
            env.tell((error && error.message) || "Its LoRAs could not be read.", "warn");
            return false;
        });
    }

    // -- the list after @lora.compare ------------------------------------------------- //

    const COMPARE_WORD = "lora.compare";
    const COMPARING = /(^|[^\w@./-])@lora\.compare(?![\w-]|\.\w)/i;

    /** Whether a message being written asks for a compare. */
    function comparing(text) {
        return COMPARING.test(String(text || ""));
    }

    /** The @ list's row for it, for a query that starts it. */
    function wordRow(query) {
        const wanted = String(query || "").toLowerCase();
        return wanted && COMPARE_WORD.indexOf(wanted) === 0
            ? [{name: COMPARE_WORD, kind: "tool", detail: "Two macros' or pictures' LoRAs side by side, to choose from"}]
            : [];
    }

    /** The list's rows from what the server offered (`mc_plus_compare.offered`). */
    function offeredRows(query, found) {
        const wanted = String(query || "").toLowerCase();
        return ((found && found.items) || []).filter((one) => !wanted || one.name.indexOf(wanted) !== -1)
            .map((one) => ({name: one.name, kind: "compare", detail: one.detail, picture: one.url || ""}));
    }

    /** What the list says over its rows: what they are compared with. */
    function offeredTitle(found) {
        return found && found.with ? {text: "Compare " + found.with + " with\u2026", side: found.label + " only"}
            : {text: "Compare two of the same model", side: ""};
    }

    const STYLE = [
        // As wide as the bubble may be, whatever is in it (as the gallery's row is).
        ".compare { width: 100vw; max-width: 100%; container-type: inline-size; line-height: 1.4;",
        "  --cmp-a: #9cc4ff; --cmp-b: #ffb877; --cmp-ink: #101010;",
        "  --cmp-line: var(--border-color-primary, rgba(127, 127, 127, 0.35));",
        "  --cmp-field: var(--input-background-fill, transparent);",
        "  --cmp-quiet: var(--body-text-color-subdued, inherit); }",
        ".compare-in { display: flex; flex-direction: column; gap: 12px; padding: 12px 10px; border-radius: 12px;",
        "  border: 1px solid var(--cmp-line); background: var(--background-fill-primary, transparent); }",
        ".compare button, .compare input { font: inherit; color: inherit; margin: 0; }",
        ".compare button { cursor: pointer; }",
        ".compare button:disabled { cursor: default; opacity: 0.45; }",
        ".compare button:focus-visible, .compare input:focus-visible { outline: 2px solid var(--color-accent, currentColor);",
        "  outline-offset: 2px; }",
        ".cmp-head { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; }",
        ".cmp-title, .cmp-done { margin: 0; font-size: 1.05em; font-weight: 600; }",
        ".cmp-quiet { margin: 0; font-size: 0.85em; color: var(--cmp-quiet); }",
        ".cmp-cut { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }",
        ".cmp-badge { flex: none; display: grid; place-items: center; width: 20px; height: 20px; border-radius: 6px;",
        "  font-size: 12px; font-weight: 600; line-height: 1; color: var(--cmp-ink); background: var(--cmp-a); }",
        ".cmp-badge.b { background: var(--cmp-b); }",
        ".cmp-badge.more { color: inherit; background: none; box-shadow: inset 0 0 0 1px var(--cmp-line); }",
        ".cmp-sides { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }",
        ".cmp-side { display: flex; align-items: center; gap: 10px; min-width: 0; padding: 8px; text-align: left;",
        "  border-radius: 10px; border: 1px solid var(--cmp-line); background: var(--cmp-field); }",
        ".cmp-side-picture { position: relative; flex: none; width: 46px; height: 60px; }",
        ".cmp-side-picture .cmp-badge { position: absolute; left: -4px; top: -4px; }",
        ".cmp-side-thumb, .cmp-thumb { position: relative; display: grid; place-items: center; overflow: hidden;",
        "  background: var(--background-fill-secondary, rgba(127, 127, 127, 0.12)); }",
        ".cmp-side-thumb { width: 46px; height: 60px; border-radius: 7px; }",
        ".cmp-thumb { flex: none; width: 38px; height: 38px; border-radius: 8px; }",
        ".cmp-side-thumb img, .cmp-thumb img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }",
        ".cmp-initials { font-size: 12px; color: var(--cmp-quiet); }",
        ".cmp-side-words, .cmp-lora-words { display: flex; flex-direction: column; min-width: 0; gap: 1px; }",
        ".cmp-side-name { font-size: 0.93em; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }",
        ".cmp-side-all { display: flex; align-items: center; gap: 4px; font-size: 0.8em; }",
        ".cmp-link { text-decoration: underline; text-underline-offset: 3px; }",
        ".cmp-list { display: flex; flex-direction: column; }",
        ".cmp-group { margin: 0; padding: 8px 0 2px; font-size: 0.8em; font-weight: 400; color: var(--cmp-quiet); }",
        // On a phone: its name, A, B; and under them, once it is opened, the slider.
        ".cmp-row { display: grid; grid-template-columns: minmax(0, 1fr) 58px 58px; column-gap: 6px; align-items: center;",
        "  padding: 4px 0; border-bottom: 1px solid var(--cmp-line); }",
        ".cmp-heads { display: none; }",
        ".cmp-lora { display: flex; align-items: center; gap: 9px; min-width: 0; min-height: 44px; padding: 0; border: 0;",
        "  background: none; text-align: left; opacity: 0.68; }",
        ".cmp-row.kept .cmp-lora { opacity: 1; }",
        ".cmp-lora-name { font-size: 0.87em; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }",
        ".cmp-lora-said { font-size: 0.8em; color: var(--cmp-quiet); }",
        ".cmp-lora-triggers { display: none; font-size: 0.8em; color: var(--cmp-quiet); overflow: hidden;",
        "  text-overflow: ellipsis; white-space: nowrap; }",
        ".cmp-row.open .cmp-lora-triggers { display: block; white-space: normal; }",
        ".cmp-chip { width: 100%; height: 44px; padding: 0; border-radius: 9px; border: 1px solid var(--cmp-line);",
        "  background: none; font-size: 0.93em; font-variant-numeric: tabular-nums; }",
        ".cmp-chip[aria-pressed=\"true\"] { color: var(--cmp-ink); font-weight: 600; border-color: var(--cmp-a);",
        "  background: var(--cmp-a); }",
        ".cmp-chip.b[aria-pressed=\"true\"] { border-color: var(--cmp-b); background: var(--cmp-b); }",
        ".cmp-none { display: grid; place-items: center; height: 44px; color: var(--cmp-quiet); opacity: 0.6; }",
        ".cmp-slide, .cmp-row .cmp-value { display: none; }",
        ".cmp-row.open .cmp-slide { display: flex; grid-column: 1 / span 2; }",
        ".cmp-row.open .cmp-value { display: block; }",
        ".cmp-slide { align-items: center; min-width: 0; }",
        ".cmp-step { flex: none; width: 44px; height: 44px; padding: 0; border: 0; border-radius: 9px; background: none;",
        "  font-size: 20px; }",
        ".cmp-range { -webkit-appearance: none; appearance: none; flex: 1 1 auto; min-width: 0; height: 44px; padding: 0;",
        "  background: none; touch-action: pan-y; cursor: pointer; }",
        ".cmp-range::-webkit-slider-runnable-track { height: 3px; border-radius: 2px; background: var(--cmp-line); }",
        ".cmp-range::-moz-range-track { height: 3px; border-radius: 2px; background: var(--cmp-line); }",
        ".cmp-range::-webkit-slider-thumb { -webkit-appearance: none; width: 20px; height: 20px; margin-top: -8.5px;",
        "  border: 0; border-radius: 50%; background: var(--body-text-color, #e8e8e8); }",
        ".cmp-range::-moz-range-thumb { width: 20px; height: 20px; border: 0; border-radius: 50%;",
        "  background: var(--body-text-color, #e8e8e8); }",
        ".cmp-value { width: 100%; height: 36px; padding: 0 4px; text-align: center; border-radius: 8px;",
        "  border: 1px solid var(--cmp-line); background: var(--cmp-field); font-variant-numeric: tabular-nums; }",
        ".cmp-add { display: flex; align-items: center; gap: 8px; min-height: 44px; padding: 4px 8px 0; border: 0;",
        "  background: none; text-align: left; }",
        ".cmp-foot { display: flex; flex-direction: column; gap: 10px; }",
        ".cmp-total { display: flex; align-items: baseline; gap: 8px; }",
        ".cmp-goal { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; min-width: 0; }",
        ".cmp-goal > .cmp-quiet { flex: none; }",
        ".cmp-pills { display: flex; flex: 1 1 220px; min-width: 0; padding: 2px; border-radius: 999px;",
        "  border: 1px solid var(--cmp-line); }",
        ".cmp-pill { flex: 1 1 0; min-width: 0; min-height: 40px; padding: 0 8px; border: 0; border-radius: 999px;",
        "  background: none; font-size: 0.87em; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }",
        ".cmp-pill[aria-pressed=\"true\"] { font-weight: 600; background: var(--body-text-color, #e8e8e8);",
        "  color: var(--background-fill-primary, #101010); }",
        ".cmp-acts { display: flex; flex-wrap: wrap; gap: 8px; }",
        ".cmp-act { display: inline-flex; align-items: center; justify-content: center; gap: 8px; min-height: 44px;",
        "  padding: 0 16px; border-radius: 999px; border: 1px solid var(--cmp-line); white-space: nowrap;",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".cmp-run { flex: 1 1 auto; font-weight: 600; border-color: var(--body-text-color, currentColor);",
        "  background: var(--body-text-color, #e8e8e8); }",
        ".compare .cmp-run { color: var(--background-fill-primary, #101010); }",
        ".cmp-more { width: 44px; padding: 0; }",
        ".cmp-menu { display: flex; flex-direction: column; overflow: hidden; border-radius: 12px;",
        "  border: 1px solid var(--cmp-line); background: var(--cmp-field); }",
        ".cmp-menu-item { min-height: 44px; padding: 0 14px; border: 0; background: none; text-align: left; }",
        ".cmp-menu > * + * { border-top: 1px solid var(--cmp-line); }",
        ".cmp-name { display: flex; gap: 8px; padding: 8px; }",
        ".cmp-name-input { flex: 1 1 auto; min-width: 0; height: 44px; padding: 0 12px; border-radius: 10px;",
        "  border: 1px solid var(--cmp-line); background: none; font-size: max(1em, 16px) !important; }",
        ".cmp-done { display: flex; align-items: center; gap: 8px; }",
        ".cmp-mark { flex: none; display: grid; place-items: center; width: 22px; height: 22px; border-radius: 50%;",
        "  color: var(--background-fill-primary, #101010); background: var(--body-text-color, #e8e8e8); }",
        ".cmp-kept { display: flex; flex-wrap: wrap; gap: 6px; }",
        ".cmp-kept-one { display: inline-flex; align-items: center; gap: 6px; max-width: 100%; padding: 4px 10px 4px 5px;",
        "  font-size: 0.87em; border-radius: 8px; border: 1px solid var(--cmp-line); }",
        ".cmp-kept-one .cmp-badge { width: 18px; height: 18px; border-radius: 5px; font-size: 11px; }",
        ".cmp-kept-weight { font-variant-numeric: tabular-nums; }",
        "@container (max-width: 330px) { .cmp-act { padding: 0 12px; } .cmp-row { grid-template-columns:",
        "  minmax(0, 1fr) 50px 50px; } }",
        // On a wide bubble: a column each, every slider shown, the buttons on one line.
        "@container (min-width: 640px) {",
        "  .compare-in { padding: 14px; }",
        "  .cmp-row { grid-template-columns: minmax(0, 1fr) 64px 64px minmax(200px, 270px) 58px; column-gap: 8px; }",
        "  .cmp-heads { display: grid; padding: 0 0 2px; border: 0; font-size: 0.8em; text-align: center;",
        "    color: var(--cmp-quiet); }",
        "  .cmp-row .cmp-slide, .cmp-row.open .cmp-slide { display: flex; grid-column: auto; }",
        "  .cmp-row .cmp-value, .cmp-row.open .cmp-value { display: block; }",
        "  .cmp-row:not(.kept) .cmp-slide, .cmp-row:not(.kept) .cmp-value { opacity: 0.6; }",
        "  .cmp-lora-triggers { display: block; }",
        "  .cmp-foot { display: grid; grid-template-columns: minmax(0, 1fr) auto auto; align-items: center; gap: 10px 14px;",
        "    padding-top: 2px; }",
        "  .cmp-total { flex-direction: column; gap: 0; }",
        "  .cmp-pill { flex: 0 1 auto; padding: 0 12px; }",
        "  .cmp-acts { flex-wrap: nowrap; }",
        "  .cmp-foot .cmp-more { order: -2; }",
        "  .cmp-foot .cmp-act:not(.cmp-run):not(.cmp-more) { order: -1; }",
        "  .cmp-menu { grid-column: 1 / -1; }",
        "}",
    ].join("\n");

    NS.loraCompare = {Panel, openMacro, comparing, wordRow, offeredRows, offeredTitle, STYLE, icon};
})();
