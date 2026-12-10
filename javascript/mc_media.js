/**
 * Model Chain -- a conversation's pictures and videos by name, and what its
 * characters saw in its videos.
 *
 * Asked on 2026-12-09: "I need a new tool, something like @media where I can see
 * a list of media, that way I can choose to insert media from the current
 * conversation as apart of current reply", "I would like for the video
 * descriptions that get saved to be timestamped", "I should be able to see that
 * the description is written at the request of the LLM system prompt", and
 * "some way to manage that description and delete it".
 *
 *   window.mcMedia.attach(box, {whose})    typing @media, @image or @video in
 *                                          `box` lists the thread's pictures and
 *                                          videos; a choice puts its name there
 *   window.mcMedia.query(value, caret)     the @media word before the caret
 *   window.mcMedia.sawFold(doc, saw, opts) "What <character> saw", folded, with
 *                                          Edit and Delete
 *   window.mcMedia.editDescription(id, o)  the description on the pop-over
 *   window.mcMedia.deleteDescription(id)   deleted: watched again next time
 *   window.mcMedia.library({character})    every description, to read, edit or
 *                                          delete (mc_sheet.js)
 *
 * `whose()` answers `{character, thread}` -- the thread is enough, the server
 * finds its character. A name sent with a message attaches the picture or video
 * it names (mc_llm_media.py): `@image.3`, `@video.2`, and `@video.2.again` to
 * have a video watched again over what was written down about it.
 *
 * NOTHING IS HELD OPEN. Every request is one with a deadline; the list is asked
 * for when it is opened, and kept for a few seconds.
 */
window.mcMedia = window.mcMedia || (function () {
    "use strict";

    const VERSION = 1;
    const ROUTE = "/model-chain/conversation/v2";
    const KEY_FIELD = "mc-llm-chat-conversation-key";
    const HEADER = "x-mc-conversation-key";
    const LIST_DEADLINE = 10000;
    const PICTURE_DEADLINE = 15000;
    const EDIT_DEADLINE = 15000;
    const LIST_KEPT_MS = 4000;
    const PICTURES_KEPT = 120;
    const ROWS_MOST = 40;
    const CONFIRM_MS = 4000;
    const CLASS = "mc-media";

    /** The word being typed: `@media`, `@image` or `@video`, and the start of a
     *  number after it -- after a space, a bracket or a quote, or at the start. */
    const WORD = /(^|[\s(\[{"'“‘])@(media|image|video)(?:\.(\d{0,4}))?$/i;

    // -- the server --------------------------------------------------------- //

    function basePath() {
        const path = (window.location && window.location.pathname) || "/";
        const marker = path.indexOf("/model-chain/");
        if (marker > 0) return path.slice(0, marker);
        const trimmed = path.replace(/\/[^/]*$/, "");
        return trimmed === "/" ? "" : trimmed;
    }

    function key() {
        const field = document.getElementById(KEY_FIELD);
        if (!field) return "";
        const input = field.tagName === "TEXTAREA" || field.tagName === "INPUT"
            ? field : field.querySelector("textarea, input");
        return (input && input.value) || "";
    }

    function headers(extra) {
        const found = Object.assign({}, extra || {});
        const held = key();
        if (held) found[HEADER] = held;
        return found;
    }

    /** One request with a deadline, its answer read as JSON. */
    function ask(path, options, ms, why) {
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        const settings = Object.assign({credentials: "same-origin"}, options || {});
        settings.headers = headers(settings.headers);
        if (controller) settings.signal = controller.signal;
        let timer = null;
        const expired = new Promise((resolve, reject) => {
            timer = window.setTimeout(() => {
                if (controller) {
                    try { controller.abort(); } catch (error) { /* already gone */ }
                }
                const error = new Error(why || "The server did not answer in time.");
                error.timeout = true;
                reject(error);
            }, ms);
        });
        const asked = fetch(basePath() + ROUTE + path, settings).then((response) => response.json()
            .catch(() => ({})).then((body) => {
                if (!response.ok || (body && body.ok === false)) {
                    const said = body && body.error && body.error.message;
                    const error = new Error(said || ("The server answered " + response.status));
                    error.status = response.status;
                    throw error;
                }
                return body;
            }));
        return Promise.race([asked, expired]).then((value) => {
            window.clearTimeout(timer);
            return value;
        }, (error) => {
            window.clearTimeout(timer);
            throw error;
        });
    }

    const pictures = new Map();

    /** A picture a route serves behind the conversation's key, as an address
     *  any document of this origin can show. Kept, the newest few. */
    function picture(address) {
        const wanted = String(address || "");
        if (!wanted) return Promise.reject(new Error("There is no picture."));
        let found = pictures.get(wanted);
        if (found) {
            pictures.delete(wanted);
            pictures.set(wanted, found);
            return found;
        }
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        const timer = window.setTimeout(() => {
            if (controller) {
                try { controller.abort(); } catch (error) { /* gone */ }
            }
        }, PICTURE_DEADLINE);
        found = fetch(basePath() + wanted, {credentials: "same-origin", headers: headers(),
                                            signal: controller ? controller.signal : undefined})
            .then((response) => {
                window.clearTimeout(timer);
                if (!response.ok) throw new Error("The picture answered " + response.status);
                return response.blob();
            })
            .then((blob) => URL.createObjectURL(blob));
        found.catch(() => {
            window.clearTimeout(timer);
            if (pictures.get(wanted) === found) pictures.delete(wanted);
        });
        pictures.set(wanted, found);
        while (pictures.size > PICTURES_KEPT) {
            const oldest = pictures.keys().next().value;
            const gone = pictures.get(oldest);
            pictures.delete(oldest);
            gone.then((made) => {
                try { URL.revokeObjectURL(made); } catch (error) { /* fine */ }
            }, () => undefined);
        }
        return found;
    }

    const lists = new Map();

    /** The thread's pictures and videos, newest first; asked again after a few
     *  seconds, or at once when `fresh`. */
    function list(whose, fresh) {
        const thread = String((whose && whose.thread) || "");
        if (!thread) return Promise.resolve([]);
        const character = String((whose && whose.character) || "");
        const name = character + "\u0000" + thread;
        const held = lists.get(name);
        if (!fresh && held && Date.now() - held.at < LIST_KEPT_MS) return held.promise;
        const query = "?character=" + encodeURIComponent(character)
            + "&thread=" + encodeURIComponent(thread);
        const promise = ask("/media" + query, {method: "GET"}, LIST_DEADLINE,
                            "The conversation's pictures were not listed in time.")
            .then((found) => (found && Array.isArray(found.items) ? found.items : []));
        lists.set(name, {at: Date.now(), promise});
        promise.catch(() => {
            if (lists.get(name) && lists.get(name).promise === promise) lists.delete(name);
        });
        return promise;
    }

    function forget() {
        lists.clear();
    }

    // -- the word ------------------------------------------------------------ //

    /** The @media word before `caret`: `{word, number, start}`, or null. */
    function query(value, caret) {
        const text = String(value || "");
        const at = Math.max(0, Math.min(Number.isFinite(caret) ? caret : text.length, text.length));
        const found = WORD.exec(text.slice(0, at));
        if (!found) return null;
        const start = found.index + found[1].length;
        return {word: found[2].toLowerCase(), number: found[3] || "", start, end: at};
    }

    /** The items a word lists: both kinds for @media, one for @image or @video,
     *  and a number begun after the dot. */
    function matching(items, found) {
        if (!found) return [];
        return (items || []).filter((item) => {
            if (found.word === "image" && item.kind !== "image") return false;
            if (found.word === "video" && item.kind !== "video") return false;
            return !found.number || String(item.number).indexOf(found.number) === 0;
        }).slice(0, ROWS_MOST);
    }

    function length(seconds) {
        const value = Math.max(Number(seconds) || 0, 0);
        if (!value) return "";
        return (value >= 10 ? Math.round(value) : Math.round(value * 10) / 10) + " s";
    }

    /** What a row says under its name. */
    function detail(item) {
        const parts = [String(item.label || "")];
        if (item.kind === "video") {
            const said = [length(item.seconds), item.span].filter(Boolean).join(", ");
            if (said) parts.push(said);
            if (item.described) parts.push("described");
            else if (!item.cut) parts.push("not shown yet");
        }
        return parts.filter(Boolean).join(" · ");
    }

    // -- the list ------------------------------------------------------------- //

    const STYLE = [
        "." + CLASS + "-list { position: absolute; left: 0; right: 0; bottom: 100%; z-index: 30;",
        "  max-height: min(50vh, 22em); overflow-y: auto; margin: 0 0 4px; padding: 4px;",
        "  border-radius: 10px; border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: var(--background-fill-primary, Canvas); color: var(--body-text-color, CanvasText);",
        "  box-shadow: 0 6px 24px rgba(0,0,0,.28); font-size: 14px; box-sizing: border-box; }",
        "." + CLASS + "-list[hidden] { display: none; }",
        "." + CLASS + "-list." + CLASS + "-fixed { position: fixed; right: auto; bottom: auto;",
        "  z-index: 1050; margin: 0; }",
        "." + CLASS + "-row { display: flex; align-items: center; gap: 10px; padding: 4px 6px;",
        "  border-radius: 8px; cursor: pointer; min-height: 44px; }",
        "." + CLASS + "-row[aria-selected=\"true\"] { background: var(--background-fill-secondary,",
        "  rgba(127,127,127,.18)); outline: 1px solid var(--color-accent, currentColor); }",
        "." + CLASS + "-thumb { flex: 0 0 auto; width: 52px; height: 40px; border-radius: 6px;",
        "  object-fit: cover; background: var(--background-fill-secondary, rgba(127,127,127,.2)); }",
        "." + CLASS + "-thumb-none { display: flex; align-items: center; justify-content: center;",
        "  font-size: 18px; }",
        "." + CLASS + "-thumb-video { position: relative; flex: 0 0 auto; display: block; line-height: 0; }",
        "." + CLASS + "-thumb-play { position: absolute; right: 3px; bottom: 3px; font-size: 10px;",
        "  line-height: 1; padding: 2px 3px; border-radius: 4px; color: #fff;",
        "  background: rgba(0,0,0,.55); pointer-events: none; }",
        "." + CLASS + "-words { display: flex; flex-direction: column; min-width: 0; flex: 1 1 auto; }",
        "." + CLASS + "-name { font-weight: 600; }",
        "." + CLASS + "-detail { opacity: .75; font-size: 12px; white-space: nowrap; overflow: hidden;",
        "  text-overflow: ellipsis; }",
        "." + CLASS + "-again { flex: 0 0 auto; font: inherit; font-size: 12px; padding: 4px 8px;",
        "  border-radius: 6px; border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: transparent; color: inherit; cursor: pointer; min-width: 0; }",
        "." + CLASS + "-note, ." + CLASS + "-foot { padding: 6px 8px; opacity: .8; font-size: 13px; }",
        "." + CLASS + "-library { font: inherit; font-size: 13px; padding: 4px 8px; margin: 2px 4px 4px;",
        "  border-radius: 6px; border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: transparent; color: inherit; cursor: pointer; min-width: 0; }",
    ].join("\n");

    /** The list's rules, once in the document or shadow root `box` is in. */
    function styled(box) {
        const root = box.getRootNode ? box.getRootNode() : box.ownerDocument;
        const doc = box.ownerDocument || document;
        const holder = root && root.nodeType === 11 ? root : (doc.head || doc.documentElement);
        if (!holder || (holder.querySelector && holder.querySelector("style[data-mc-media]"))) return;
        const style = doc.createElement("style");
        style.setAttribute("data-mc-media", String(VERSION));
        style.textContent = STYLE;
        holder.appendChild(style);
    }

    function make(doc, tag, className, text) {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function caretOf(box) {
        const at = box.selectionStart;
        return at === undefined || at === null ? String(box.value || "").length : at;
    }

    /** The list under one box. See the file's comment. */
    function List(box, options) {
        this.box = box;
        this.options = options || {};
        this.doc = box.ownerDocument || document;
        this.node = null;
        this.found = null;
        this.rows = [];
        this.index = 0;
        this.asked = 0;
        this.listeners = [];
    }

    List.prototype.on = function (target, type, handler, settings) {
        target.addEventListener(type, handler, settings);
        this.listeners.push(() => target.removeEventListener(type, handler, settings));
    };

    List.prototype.whose = function () {
        try {
            return typeof this.options.whose === "function" ? this.options.whose() || {} : {};
        } catch (error) {
            return {};
        }
    };

    /** Where the list is drawn: beside the box, or -- `fixed`, for a box in a
     *  container that clips (Gradio writes `overflow: hidden` on a text box's
     *  block) -- on the page's body, placed over the box by its rect. */
    List.prototype.holder = function () {
        if (this.options.fixed) return this.doc.body || this.doc.documentElement;
        const given = typeof this.options.holder === "function" ? this.options.holder() : null;
        return given || this.box.parentNode;
    };

    /** A fixed list placed over its box, as wide as it, inside the window. */
    List.prototype.place = function () {
        if (!this.options.fixed || !this.node || this.node.hidden) return;
        const view = this.doc.defaultView || window;
        const rect = this.box.getBoundingClientRect();
        const width = Math.max(Math.min(rect.width, view.innerWidth - 16), 200);
        const left = Math.min(Math.max(rect.left, 8), Math.max(view.innerWidth - width - 8, 8));
        this.node.style.left = left + "px";
        this.node.style.width = width + "px";
        const room = Math.max(rect.top - 12, 120);
        this.node.style.maxHeight = Math.min(room, view.innerHeight * 0.5) + "px";
        this.node.style.top = Math.max(rect.top - 4 - Math.min(this.node.offsetHeight, room), 4) + "px";
    };

    List.prototype.wire = function () {
        const box = this.box;
        this.on(box, "input", () => this.update());
        this.on(box, "click", () => this.update());
        this.on(box, "keyup", (event) => {
            if (["ArrowLeft", "ArrowRight", "Home", "End"].indexOf(event.key) !== -1) this.update();
        });
        // Before the box's own keys: Enter sends a message, and here it chooses.
        this.on(box, "keydown", (event) => this.key(event), true);
        this.on(box, "blur", () => {
            window.setTimeout(() => {
                if (this.doc.activeElement !== box && !(this.node && this.node.contains(this.doc.activeElement))) {
                    this.close();
                }
            }, 150);
        });
    };

    List.prototype.make = function () {
        if (this.node && this.node.isConnected) return this.node;
        const holder = this.holder();
        if (!holder) return null;
        styled(this.box);
        const node = make(this.doc, "div", CLASS + "-list" + (this.options.fixed ? " " + CLASS + "-fixed" : ""));
        node.setAttribute("role", "listbox");
        node.setAttribute("aria-label", "Pictures and videos of this conversation");
        node.hidden = true;
        // A press in the list keeps the keyboard in the box.
        node.addEventListener("pointerdown", (event) => event.preventDefault());
        node.addEventListener("mousedown", (event) => event.preventDefault());
        node.addEventListener("click", (event) => this.pressed(event));
        if (!this.options.fixed) {
            try {
                const view = (holder.ownerDocument && holder.ownerDocument.defaultView) || window;
                if (view.getComputedStyle(holder).position === "static") holder.style.position = "relative";
            } catch (error) { /* fine */ }
        } else {
            const view = this.doc.defaultView || window;
            const follow = () => this.place();
            this.on(view, "resize", follow);
            this.on(view, "scroll", follow, true);
        }
        holder.appendChild(node);
        this.node = node;
        return node;
    };

    List.prototype.update = function () {
        const found = query(this.box.value, caretOf(this.box));
        if (!found) {
            this.close();
            return;
        }
        this.found = found;
        const asked = ++this.asked;
        const whose = this.whose();
        if (!whose.thread) {
            this.show([], "Pictures and videos are listed once this conversation has a message.");
            return;
        }
        list(whose).then((items) => {
            if (asked !== this.asked || !this.found) return;
            const rows = matching(items, this.found);
            const none = this.found.word === "video" ? "This conversation has no video yet."
                : this.found.word === "image" ? "This conversation has no picture yet."
                    : "This conversation has no picture or video yet.";
            this.show(rows, rows.length ? "" : (this.found.number ? "None with that number." : none));
        }, (error) => {
            if (asked !== this.asked) return;
            this.show([], (error && error.message) || "The conversation's pictures could not be listed.");
        });
    };

    List.prototype.show = function (rows, note) {
        const node = this.make();
        if (!node) return;
        this.rows = rows;
        this.index = Math.min(this.index, Math.max(rows.length - 1, 0));
        while (node.firstChild) node.removeChild(node.firstChild);
        rows.forEach((item, at) => node.appendChild(this.row(item, at)));
        if (note) node.appendChild(make(this.doc, "div", CLASS + "-note", note));
        if (this.found && this.found.word !== "image") {
            const foot = make(this.doc, "div", CLASS + "-foot");
            const library = make(this.doc, "button", CLASS + "-library", "Video descriptions…");
            library.type = "button";
            library.setAttribute("data-library", "");
            foot.appendChild(library);
            node.appendChild(foot);
        }
        node.hidden = false;
        this.place();
        this.mark();
    };

    List.prototype.row = function (item, at) {
        const doc = this.doc;
        const row = make(doc, "div", CLASS + "-row");
        row.setAttribute("role", "option");
        row.setAttribute("data-at", String(at));
        row.setAttribute("aria-selected", "false");
        if (item.thumb) {
            const image = make(doc, "img", CLASS + "-thumb");
            image.alt = "";
            if (item.kind === "video") {
                // A video's thumbnail is its first frame, marked as a video's.
                const frame = make(doc, "span", CLASS + "-thumb-video");
                frame.appendChild(image);
                const mark = make(doc, "span", CLASS + "-thumb-play", "\u25b6");
                mark.setAttribute("aria-hidden", "true");
                frame.appendChild(mark);
                row.appendChild(frame);
            } else {
                row.appendChild(image);
            }
            picture(item.thumb).then((made) => { image.src = made; },
                                     () => { image.style.visibility = "hidden"; });
        } else {
            const none = make(doc, "span", CLASS + "-thumb " + CLASS + "-thumb-none",
                              item.kind === "video" ? "▶" : "□");
            none.setAttribute("aria-hidden", "true");
            row.appendChild(none);
        }
        const words = make(doc, "span", CLASS + "-words");
        words.appendChild(make(doc, "span", CLASS + "-name", "@" + item.name));
        const said = detail(item);
        if (said) words.appendChild(make(doc, "span", CLASS + "-detail", said));
        row.appendChild(words);
        if (item.kind === "video" && item.described) {
            const again = make(doc, "button", CLASS + "-again", "Watch again");
            again.type = "button";
            again.title = "Show the model this video again, and write over what was written down about it";
            again.setAttribute("data-again", "");
            row.appendChild(again);
        }
        return row;
    };

    List.prototype.mark = function () {
        if (!this.node) return;
        Array.prototype.forEach.call(this.node.querySelectorAll("." + CLASS + "-row"), (row) => {
            const chosen = Number(row.getAttribute("data-at")) === this.index;
            row.setAttribute("aria-selected", chosen ? "true" : "false");
            if (chosen && typeof row.scrollIntoView === "function") {
                try { row.scrollIntoView({block: "nearest"}); } catch (error) { /* fine */ }
            }
        });
    };

    List.prototype.isOpen = function () {
        return !!(this.node && !this.node.hidden && this.found);
    };

    List.prototype.close = function () {
        this.found = null;
        this.rows = [];
        this.index = 0;
        this.asked += 1;
        if (this.node) {
            this.node.hidden = true;
            while (this.node.firstChild) this.node.removeChild(this.node.firstChild);
        }
    };

    List.prototype.key = function (event) {
        if (!this.isOpen() || event.isComposing) return;
        const take = () => {
            event.preventDefault();
            event.stopPropagation();
            if (typeof event.stopImmediatePropagation === "function") event.stopImmediatePropagation();
        };
        if (event.key === "Escape") {
            take();
            this.close();
            return;
        }
        if (!this.rows.length) return;
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            take();
            const step = event.key === "ArrowDown" ? 1 : -1;
            this.index = (this.index + step + this.rows.length) % this.rows.length;
            this.mark();
        } else if ((event.key === "Enter" && !event.shiftKey && !event.ctrlKey && !event.metaKey)
                   || event.key === "Tab") {
            take();
            this.choose(this.index, false);
        }
    };

    List.prototype.pressed = function (event) {
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        if (target.closest("[data-library]")) {
            const whose = this.whose();
            this.close();
            library({character: whose.character || "", thread: whose.thread || ""});
            return;
        }
        const row = target.closest("[data-at]");
        if (!row) return;
        this.choose(Number(row.getAttribute("data-at")), !!target.closest("[data-again]"));
    };

    /** Put the chosen name in place of the word, and say so to whoever reads the
     *  box: an `input` event, as a key would. */
    List.prototype.choose = function (at, again) {
        const item = this.rows[at];
        const found = this.found;
        const box = this.box;
        if (!item || !found) return;
        const value = String(box.value || "");
        const after = value.slice(found.end);
        const spaced = /^\s/.test(after);
        const word = "@" + item.name + (again ? ".again" : "") + (spaced ? "" : " ");
        box.value = value.slice(0, found.start) + word + after;
        // After the space that follows the name: a caret right after it would
        // be a word being typed again, and the list would open once more.
        const caret = found.start + word.length + (spaced ? 1 : 0);
        try { box.setSelectionRange(caret, caret); } catch (error) { /* fine */ }
        this.close();
        box.dispatchEvent(new Event("input", {bubbles: true}));
        try { box.focus({preventScroll: true}); } catch (error) { /* fine */ }
        if (typeof this.options.chosen === "function") {
            try { this.options.chosen(item, again); } catch (error) { /* fine */ }
        }
    };

    List.prototype.detach = function () {
        this.close();
        this.listeners.forEach((undo) => {
            try { undo(); } catch (error) { /* its document is gone */ }
        });
        this.listeners = [];
        if (this.node && this.node.parentNode) this.node.parentNode.removeChild(this.node);
        this.node = null;
    };

    const attached = new WeakMap();

    /** Wire `box` once: see the file's comment. Answers the list. */
    function attach(box, options) {
        if (!box || box.nodeType !== 1) return null;
        const held = attached.get(box);
        if (held) {
            held.options = Object.assign(held.options, options || {});
            return held;
        }
        const made = new List(box, options);
        made.wire();
        attached.set(box, made);
        return made;
    }

    // -- what a character saw -------------------------------------------------- //

    function said(text, kind) {
        try {
            if (window.mcShown && typeof window.mcShown.say === "function") {
                window.mcShown.say(text, kind || "warn", "the video descriptions");
            }
        } catch (error) { /* the log is never why this did not work */ }
    }

    function description(id) {
        return ask("/video-descriptions/" + encodeURIComponent(String(id || "")), {method: "GET"},
                   EDIT_DEADLINE, "The description was not read in time.")
            .then((found) => found.entry);
    }

    /** Edit a description on the pop-over. `options.after(entry)` once saved;
     *  `options.failed(sentence)` when it could not be. */
    function editDescription(id, options) {
        const o = options || {};
        const fail = (error) => {
            const text = (error && error.message) || "That description could not be changed.";
            said(text, "warn");
            if (typeof o.failed === "function") o.failed(text);
        };
        if (!window.mcSheet || typeof window.mcSheet.prompt !== "function") {
            fail(new Error("Editing a description needs the pop-over, which did not load. Reload the page."));
            return Promise.resolve(false);
        }
        return description(id).then((entry) => new Promise((resolve) => {
            window.mcSheet.prompt({
                name: "video-description",
                title: "What " + (entry.character || "the character") + " saw",
                subtitle: [entry.name, entry.span].filter(Boolean).join(" · "),
                text: entry.text || "",
                doneLabel: "Save",
                done: (text, info) => {
                    if (!(info && info.changed)) {
                        resolve(false);
                        return;
                    }
                    ask("/video-descriptions/" + encodeURIComponent(String(id)),
                        {method: "PUT", headers: {"content-type": "application/json"},
                         body: JSON.stringify({text})}, EDIT_DEADLINE,
                        "The description was not saved in time.").then((found) => {
                        forget();
                        if (typeof o.after === "function") o.after(found.entry);
                        resolve(true);
                    }, (error) => {
                        fail(error);
                        resolve(false);
                    });
                },
                cancel: () => resolve(false),
            });
        }), (error) => {
            fail(error);
            return false;
        });
    }

    /** Delete a description: the next time its video is attached, it is
     *  watched again. Answers whether it went. */
    function deleteDescription(id, options) {
        const o = options || {};
        return ask("/video-descriptions/" + encodeURIComponent(String(id || "")), {method: "DELETE"},
                   EDIT_DEADLINE, "The description was not deleted in time.").then(() => {
            forget();
            if (typeof o.after === "function") o.after();
            return true;
        }, (error) => {
            const text = (error && error.message) || "That description could not be deleted.";
            said(text, "warn");
            if (typeof o.failed === "function") o.failed(text);
            return false;
        });
    }

    /** A press that has to be made twice: the button says what a second press
     *  does, for a few seconds. */
    function twice(button, first, second, act) {
        let armed = 0;
        button.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            if (armed) {
                window.clearTimeout(armed);
                armed = 0;
                button.textContent = first;
                act();
                return;
            }
            button.textContent = second;
            armed = window.setTimeout(() => {
                armed = 0;
                button.textContent = first;
            }, CONFIRM_MS);
        });
    }

    /** "What <character> saw" under a reply: the description of the video the
     *  message it answers carried, folded shut, with Edit and Delete.
     *  `saw` is the snapshot's (`{id, character, span, text, edited}`);
     *  `options.prefix` names the classes, `options.changed()` follows an edit
     *  or a delete. */
    function sawFold(doc, saw, options) {
        if (!saw || !saw.id || !String(saw.text || "").trim()) return null;
        const o = options || {};
        const prefix = String(o.prefix || "forge-assistant");
        const fold = make(doc, "details", prefix + "-saw");
        fold.setAttribute("data-saw", String(saw.id));
        const head = make(doc, "summary", prefix + "-saw-head");
        const mark = make(doc, "span", prefix + "-saw-mark");
        mark.setAttribute("aria-hidden", "true");
        head.appendChild(mark);
        head.appendChild(make(doc, "span", prefix + "-saw-label",
                              "What " + (saw.character || "the character") + " saw"));
        const where = [saw.span, saw.edited ? "edited" : ""].filter(Boolean).join(" · ");
        head.appendChild(make(doc, "span", prefix + "-saw-span", where));
        fold.appendChild(head);
        fold.appendChild(make(doc, "div", prefix + "-saw-text", String(saw.text || "")));
        const actions = make(doc, "div", prefix + "-saw-actions");
        const edit = make(doc, "button", prefix + "-saw-edit", "Edit");
        edit.type = "button";
        edit.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            editDescription(saw.id, {after: o.changed, failed: o.failed});
        });
        const drop = make(doc, "button", prefix + "-saw-delete", "Delete");
        drop.type = "button";
        drop.title = "Delete what was written down: the next time this video is attached, it is watched again";
        twice(drop, "Delete", "Delete? Press again", () => {
            deleteDescription(saw.id, {after: o.changed, failed: o.failed});
        });
        actions.appendChild(edit);
        actions.appendChild(drop);
        fold.appendChild(actions);
        // A press inside the box is the box's: not the bubble's tap.
        fold.addEventListener("click", (event) => event.stopPropagation());
        return fold;
    }

    // -- the library ----------------------------------------------------------- //

    const LIBRARY_STYLE_ID = "mc-media-library-style";
    const LIBRARY_STYLE = [
        ".mc-media-library-filter { display: flex; align-items: center; gap: 8px; margin: 0 0 8px; }",
        ".mc-media-library-filter select { font: inherit; padding: 4px 6px; border-radius: 6px; }",
        ".mc-media-library-entries { display: flex; flex-direction: column; gap: 8px; }",
        ".mc-media-entry { display: flex; gap: 10px; align-items: flex-start; padding: 8px;",
        "  border-radius: 8px; border: 1px solid var(--border-color-primary, rgba(127,127,127,.35)); }",
        ".mc-media-entry-thumb { flex: 0 0 auto; width: 96px; height: 72px; border-radius: 6px;",
        "  object-fit: cover; background: var(--background-fill-secondary, rgba(127,127,127,.2)); }",
        ".mc-media-entry-words { flex: 1 1 auto; min-width: 0; display: flex; flex-direction: column; gap: 2px; }",
        ".mc-media-entry-name { font-weight: 600; overflow-wrap: anywhere; }",
        ".mc-media-entry-meta { opacity: .75; font-size: 12px; }",
        ".mc-media-entry-preview { font-size: 13px; opacity: .9; overflow-wrap: anywhere; }",
        ".mc-media-entry-actions { display: flex; gap: 6px; flex: 0 0 auto; flex-wrap: wrap;",
        "  justify-content: flex-end; }",
        ".mc-media-entry-actions button { font: inherit; font-size: 13px; padding: 4px 10px; min-width: 0;",
        "  border-radius: 6px; border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: transparent; color: inherit; cursor: pointer; }",
        ".mc-media-library-empty { opacity: .8; padding: 8px 0; }",
        "@media (max-width: 560px) { .mc-media-entry { flex-wrap: wrap; }",
        "  .mc-media-entry-actions { width: 100%; } }",
    ].join("\n");

    function libraryStyle() {
        if (document.getElementById(LIBRARY_STYLE_ID)) return;
        const style = document.createElement("style");
        style.id = LIBRARY_STYLE_ID;
        style.textContent = LIBRARY_STYLE;
        (document.head || document.documentElement).appendChild(style);
    }

    function when(seconds) {
        const value = Number(seconds) || 0;
        if (!value) return "";
        try {
            return new Date(value * 1000).toLocaleString(undefined, {dateStyle: "medium",
                                                                    timeStyle: "short"});
        } catch (error) {
            return new Date(value * 1000).toLocaleString();
        }
    }

    /** Every description, newest first: read, edited or deleted here
     *  (2026-12-09: "some way to manage that description and delete it"). */
    function library(options) {
        const o = options || {};
        if (!window.mcSheet || typeof window.mcSheet.open !== "function") {
            said("The video descriptions need the pop-over, which did not load. Reload the page.");
            return null;
        }
        libraryStyle();
        const sheet = window.mcSheet.open({name: "video-descriptions", kind: "media",
                                           title: "Video descriptions",
                                           subtitle: "What each character saw in the videos it was shown"});
        const filter = make(document, "label", "mc-media-library-filter");
        filter.appendChild(make(document, "span", "", "Character"));
        const choice = make(document, "select");
        filter.appendChild(choice);
        const entries = make(document, "div", "mc-media-library-entries");
        sheet.body.appendChild(filter);
        sheet.body.appendChild(entries);
        const close = make(document, "button", "mc-sheet-use", "Done");
        close.type = "button";
        close.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(close);
        let wanted = String(o.character || "");
        let all = [];

        const changed = () => {
            if (typeof o.changed === "function") {
                try { o.changed(); } catch (error) { /* fine */ }
            }
            load();
        };

        function draw() {
            const names = Array.from(new Set(all.map((entry) => String(entry.character || ""))))
                .filter(Boolean).sort((a, b) => a.localeCompare(b));
            if (wanted && names.indexOf(wanted) === -1) names.unshift(wanted);
            while (choice.firstChild) choice.removeChild(choice.firstChild);
            const every = make(document, "option", "", "All characters");
            every.value = "";
            choice.appendChild(every);
            names.forEach((name) => {
                const option = make(document, "option", "", name);
                option.value = name;
                choice.appendChild(option);
            });
            choice.value = wanted;
            while (entries.firstChild) entries.removeChild(entries.firstChild);
            const shown = all.filter((entry) => !wanted || entry.character === wanted);
            if (!shown.length) {
                entries.appendChild(make(document, "div", "mc-media-library-empty",
                                         wanted ? wanted + " has not described a video yet."
                                             : "No video has been described yet."));
                return;
            }
            shown.forEach((entry) => entries.appendChild(row(entry)));
        }

        function row(entry) {
            const node = make(document, "div", "mc-media-entry");
            if (entry.thumb) {
                const image = make(document, "img", "mc-media-entry-thumb");
                image.alt = "";
                node.appendChild(image);
                picture(ROUTE + "/video-descriptions/" + encodeURIComponent(entry.id) + "/thumb")
                    .then((made) => { image.src = made; }, () => { image.style.visibility = "hidden"; });
            }
            const words = make(document, "div", "mc-media-entry-words");
            words.appendChild(make(document, "span", "mc-media-entry-name", entry.name || "A video"));
            const meta = ["by " + (entry.character || "a character"), entry.span, when(entry.written),
                          entry.model, entry.edited ? "edited" : ""].filter(Boolean).join(" · ");
            words.appendChild(make(document, "span", "mc-media-entry-meta", meta));
            words.appendChild(make(document, "span", "mc-media-entry-preview", entry.preview || ""));
            node.appendChild(words);
            const actions = make(document, "div", "mc-media-entry-actions");
            const edit = make(document, "button", "", "Edit");
            edit.type = "button";
            edit.addEventListener("click", () => editDescription(entry.id, {
                after: changed, failed: (text) => sheet.say(text, "warn")}));
            const drop = make(document, "button", "", "Delete");
            drop.type = "button";
            twice(drop, "Delete", "Delete? Press again", () => deleteDescription(entry.id, {
                after: changed, failed: (text) => sheet.say(text, "warn")}));
            actions.appendChild(edit);
            actions.appendChild(drop);
            node.appendChild(actions);
            return node;
        }

        function load() {
            sheet.say("");
            return ask("/video-descriptions", {method: "GET"}, LIST_DEADLINE,
                       "The descriptions were not listed in time.").then((found) => {
                if (sheet.closed) return;
                all = (found && Array.isArray(found.entries)) ? found.entries : [];
                draw();
            }, (error) => {
                if (sheet.closed) return;
                sheet.say((error && error.message) || "The descriptions could not be listed.", "warn");
            });
        }

        choice.addEventListener("change", () => {
            wanted = choice.value;
            draw();
        });
        load();
        return sheet;
    }

    return {VERSION, attach, query, matching, list, forget, picture, detail, sawFold,
            editDescription, deleteDescription, library, List};
})();
