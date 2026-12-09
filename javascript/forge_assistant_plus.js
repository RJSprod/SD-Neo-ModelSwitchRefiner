/*
 * Conversation+ (docs/28-conversation-plus.md): LLM Studio's conversation with macros.
 *
 * The workspace is one element, #mc-plus-room (mc_plus_panel.py), and this draws the
 * conversation in a shadow root of it: the conversation the Forge Assistant's panel
 * and LLM Studio's Conversation are on, from the same store, drawn by the WanGP
 * studio's own class (NS.studio.Studio) with what Conversation+ adds --
 *
 *   - the thread's switches: Conversation+ on or off, Ask first, and a pinned macro;
 *   - a card in each reply for every macro it called: what it is doing, its prompt
 *     (to read, or to change and Run when the thread asks first), the picture or
 *     video it made, Cancel while it runs and Again once it is over -- a Forge
 *     run's progress and live preview from Forge's own progress route;
 *   - an @ list in the composer: the macros by name, and the conversation's
 *     pictures and videos by number;
 *   - a paperclip, which hands the file to the panel's own (a picture, or a video
 *     to the trimmer);
 *   - Macros…, the manager: every macro's name, label, kind, prompt, size, LoRAs
 *     and guide, edited or deleted, and a new one taken from Txt2Img, Img2Img or
 *     WanGP as they are now.
 *
 * And outside the room: the Forge Assistant's ⋯ menu on Txt2Img, Img2Img and WanGP
 * offers Snapshot as macro (`menuItems`), which reads the tab's settings -- Forge's
 * through a hidden button of LLM Studio's bound to what Generate is bound to
 * (mc_plus_forge), WanGP's through Mini Paint NEO -- and opens the same form to
 * name and save them; and its Chat group, Conversation+ on or off for the thread
 * (`threadItem`).
 *
 * The cards are not the room's alone (2026-12-09: a MOSS macro "did not generate an
 * image or return one inline"): the panel and the WanGP studio draw a reply's calls
 * by name and its cards too, each with a `Cards` of its own -- what it knows of the
 * thread's jobs, asked after only while it is on screen.
 *
 * Nothing is held open (the user's "No live connections!"): every request has a
 * deadline, and a job's card is asked after every two seconds only while a job of
 * the thread on screen runs and the room is on screen. Every amber line has a line
 * in the log (window.mcShown).
 */
(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const ROOM_ID = "mc-plus-room";
    const API = "/plus";
    const JOBS_EVERY_MS = 2000;
    const PROGRESS_EVERY_MS = 1500;
    const REQUEST_MS = 10000;
    const PROGRESS_MS = 4000;
    const SNAPSHOT_MS = 30000;
    const SAVE_FORM_MS = 4000;
    //: How long WanGP's page is given to say which model it is on, before a snapshot.
    const MODEL_MS = 4000;
    const AFTER_JOB_MS = [1200, 4000];
    const CATALOG_FRESH_MS = 15000;
    const AT_MOST = 8;
    const GONE_TRIES = 3;
    const WHERE = "Conversation+";
    const WORKSPACES = {tab_txt2img: "txt2img", tab_img2img: "img2img", tab_wangp: "wangp"};
    const SOURCE_LABELS = {txt2img: "Txt2Img", img2img: "Img2Img", wangp: "WanGP"};
    const OVER = ["done", "failed", "cancelled", "dismissed", "not_started", "gone"];
    const ACTIVE = ["queued", "writing", "running"];
    const PLUS_MARK = "＋ ";
    // A call as the server saves it (mc_plus.settle writes every call it reads this
    // way): a body never runs over another call's opening, and a name may be
    // quoted any way a model quotes it, or not at all, while a reply is written.
    const CALL = /<macro\b([^<>]*?)(?:\/>|>((?:(?!<macro\b)[\s\S])*?)<\/macro\s*>)/gi;
    const NAME_ATTR = /\bname\s*=\s*(?:"([^"]*)"|'([^']*)'|[\u201c\u201d]([^\u201c\u201d]*)[\u201c\u201d]|[\u2018\u2019]([^\u2018\u2019]*)[\u2018\u2019]|([^\s"'\u201c\u201d\u2018\u2019<>\/]+))/i;
    const TOOL_OPEN = /<tool_call>/i;
    const OPEN_TAG = /<macro\b([^<>]*?)\/?>/gi;
    const RESULT_LINE = /^[ \t]*\[(?:@image\.\d+|@video\.\d+|@[a-z0-9][a-z0-9._-]*)\b[^\]\n]{0,400}\][ \t]*$/gim;
    const AT_QUERY = /(^|[\s(["'“])@([a-z0-9._-]{0,48})$/i;
    const SVG_NS = "http://www.w3.org/2000/svg";
    const CLIP_PATH = "M21 12.5l-8.6 8.6a5.5 5.5 0 0 1-7.8-7.8l8.6-8.6a3.7 3.7 0 0 1 5.2 5.2l-8.6 8.6a1.8 1.8 0 0 1-2.6-2.6l7.9-7.9";

    // -- small helpers ---------------------------------------------------------- //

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

    function clipIcon(doc) {
        const svg = doc.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("width", "18");
        svg.setAttribute("height", "18");
        svg.setAttribute("aria-hidden", "true");
        const path = doc.createElementNS(SVG_NS, "path");
        path.setAttribute("d", CLIP_PATH);
        path.setAttribute("fill", "none");
        path.setAttribute("stroke", "currentColor");
        path.setAttribute("stroke-width", "2");
        path.setAttribute("stroke-linecap", "round");
        path.setAttribute("stroke-linejoin", "round");
        svg.appendChild(path);
        return svg;
    }

    function basePath() {
        const path = (window.location && window.location.pathname) || "/";
        const marker = path.indexOf("/model-chain/");
        if (marker > 0) return path.slice(0, marker);
        const trimmed = path.replace(/\/[^/]*$/, "");
        return trimmed === "/" ? "" : trimmed;
    }

    function theStore() {
        return typeof NS.store === "function" ? NS.store() : null;
    }

    /** Every amber or red line the page shows has a line in the log. */
    function logged(text, kind, where) {
        if (!text || (kind !== "warn" && kind !== "error")) return;
        if (window.mcShown && typeof window.mcShown.say === "function") {
            try {
                window.mcShown.say(String(text), kind, where || WHERE);
            } catch (error) { /* the log is never a second failure */ }
        }
    }

    function hex(bytes) {
        const values = new Uint8Array(bytes);
        if (window.crypto && typeof window.crypto.getRandomValues === "function") {
            window.crypto.getRandomValues(values);
        } else {
            for (let at = 0; at < values.length; at += 1) values[at] = Math.floor(Math.random() * 256);
        }
        return Array.prototype.map.call(values, (value) => (value < 16 ? "0" : "") + value.toString(16)).join("");
    }

    function sleep(ms) {
        return new Promise((resolve) => window.setTimeout(resolve, ms));
    }

    /** `promise`, or `fallback` once `ms` have passed. */
    function within(promise, ms, fallback) {
        return Promise.race([Promise.resolve(promise).catch(() => fallback), sleep(ms).then(() => fallback)]);
    }

    function isOver(job) {
        return !!job && OVER.indexOf(job.state) !== -1;
    }

    function isActive(job) {
        return !!job && ACTIVE.indexOf(job.state) !== -1;
    }

    function keyOf(character, thread) {
        return String(character || "") + "\u0000" + String(thread || "");
    }

    function viewKey(view) {
        const selection = (view && view.selection) || {};
        return keyOf(selection.character, selection.thread);
    }

    /** The name a call's attributes give, however it is quoted; "" when none.
     *  `open`: the tag has not ended yet, so a name with no quotes may still be
     *  arriving and is not taken. */
    function nameIn(attrs, open) {
        const found = NAME_ATTR.exec(String(attrs || ""));
        if (!found) return "";
        for (let at = 1; at < found.length; at += 1) {
            if (found[at] === undefined) continue;
            if (open && at === found.length - 1) return "";
            return found[at].trim().replace(/^@/, "");
        }
        return "";
    }

    /** What a reply says, as it is shown: each call as the macro's name, and the
     *  result lines left to the cards. A call left open shows its name and its
     *  words as they are -- the server closes it there once the reply is saved
     *  (mc_plus.settle) -- and while a reply is being written the last call, or
     *  tool call, is one still arriving, shown by its name alone, so markup never
     *  flickers through. */
    function shownText(text, provisional) {
        let shown = String(text || "").replace(CALL, (whole, attrs) => {
            const named = nameIn(attrs);
            return named ? "`@" + named + "`" : "";
        });
        shown = shown.replace(RESULT_LINE, "");
        if (provisional) {
            let open = -1;
            const found = /<macro\b/gi;
            for (let seen = found.exec(shown); seen; seen = found.exec(shown)) open = seen.index;
            const tool = shown.search(TOOL_OPEN);
            if (open !== -1 && open > tool) {
                const ends = shown.indexOf(">", open);
                const named = nameIn(ends === -1 ? shown.slice(open) : shown.slice(open, ends), ends === -1);
                shown = shown.slice(0, open) + (named ? "`@" + named + "`…" : "…");
            } else if (tool !== -1) {
                shown = shown.slice(0, tool) + "…";
            } else {
                const tail = /<(?:m(?:a(?:c(?:r(?:o)?)?)?)?|t(?:o(?:o(?:l(?:_(?:c(?:a(?:l(?:l)?)?)?)?)?)?)?)?)?$/i.exec(shown);
                if (tail) shown = shown.slice(0, tail.index);
            }
        }
        shown = shown.replace(OPEN_TAG, (whole, attrs) => {
            const named = nameIn(attrs);
            return named ? "`@" + named + "`" : "";
        }).replace(/<macro\b[^<>]*$/i, "");
        return shown.replace(/\n{3,}/g, "\n\n").replace(/[ \t]+\n/g, "\n").trim();
    }

    /** A reply's words with neither its calls nor its result lines: what a prompt
     *  box is handed from it (the panel's Send to prompt, the studio's Use). */
    function promptText(text) {
        return String(text || "").replace(CALL, "").replace(OPEN_TAG, "").replace(RESULT_LINE, "")
            .replace(/\n{3,}/g, "\n\n").replace(/[ \t]+\n/g, "\n").trim();
    }

    /** The macros a reply calls, in order: what the cards are drawn for. */
    function callNames(text) {
        const names = [];
        String(text || "").replace(CALL, (whole, attrs) => {
            const named = nameIn(attrs);
            if (named) names.push(named.toLowerCase());
            return whole;
        });
        return names;
    }

    /** Whether the thread on screen is a Conversation+ thread. */
    function plusOn(view) {
        const conversation = view && view.conversation;
        return !!(conversation && conversation.plus && conversation.plus.on);
    }

    /** Whether a message is shown with its calls by name: in a Conversation+
     *  thread, and any reply that ran a macro. Anywhere else a call is only
     *  words the model wrote, and shown as written. */
    function showsMacros(view, row) {
        if (plusOn(view)) return true;
        return !!(row && Array.isArray(row.plus_jobs) && row.plus_jobs.length);
    }

    /** A message's words as a view of the conversation shows them. */
    function wordsOf(view, row) {
        const text = String((row && row.text) || "");
        return showsMacros(view, row) ? shownText(text, !!(row && row.provisional)) : text;
    }

    /** A message's words as a prompt box takes them. */
    function promptOf(view, row) {
        const text = String((row && row.text) || "");
        return showsMacros(view, row) ? promptText(text) : text;
    }

    /** The @ word being typed before the caret: `{query, start}`, or null. */
    function atQuery(value, caret) {
        const before = String(value || "").slice(0, Math.max(0, caret));
        const found = AT_QUERY.exec(before);
        if (!found) return null;
        return {query: found[2].toLowerCase(), start: before.length - found[2].length - 1};
    }

    /** The @ list's rows for `query`: macros first (a name that starts with it before
     *  one that only holds it), then the conversation's pictures and videos. */
    function atMatches(query, macros, references) {
        const wanted = String(query || "").toLowerCase();
        const starts = [];
        const holds = [];
        (macros || []).forEach((macro) => {
            const name = String(macro.name || "");
            if (!wanted || name.indexOf(wanted) === 0) starts.push(macro);
            else if (name.indexOf(wanted) !== -1 || String(macro.label || "").toLowerCase().indexOf(wanted) !== -1) {
                holds.push(macro);
            }
        });
        const rows = starts.concat(holds).map((macro) => ({
            name: macro.name,
            kind: "macro",
            detail: [macro.label, [macro.family_label, macro.kind_label].filter(Boolean).join(" · ")]
                .filter(Boolean).join(" — "),
        }));
        (references || []).forEach((reference) => {
            if (!wanted || reference.name.indexOf(wanted) === 0) rows.push(reference);
        });
        return rows.slice(0, AT_MOST);
    }

    /** The conversation's pictures and videos by number, newest first. With the
     *  conversation's own list on the page (mc_media.js, @media), only
     *  @output.last: a picture or video is chosen there, with its picture. */
    function referencesOf(view, jobs) {
        const found = allReferences(view, jobs);
        const media = window.mcMedia;
        return media && typeof media.attach === "function"
            ? found.filter((reference) => reference.name === "output.last") : found;
    }

    function allReferences(view, jobs) {
        const found = [];
        const seen = new Set();
        const add = (name, detail) => {
            if (seen.has(name)) return;
            seen.add(name);
            found.push({name, kind: "reference", detail});
        };
        const messages = (view && view.conversation && view.conversation.messages) || [];
        const pictures = [];
        messages.forEach((row) => {
            if (row.plus_picture) pictures.push({number: Number(row.plus_picture), detail: "Your picture"});
            if (row.plus_video) pictures.push({number: Number(row.plus_video), video: true, detail: "Your video"});
            (row.plus_jobs || []).forEach((id) => {
                const job = jobs.get(id);
                ((job && job.outputs) || []).forEach((output) => {
                    pictures.push({number: Number(output.number), video: output.kind === "video",
                                   detail: "Made by @" + job.macro});
                });
            });
        });
        let last = null;
        pictures.sort((a, b) => b.number - a.number || (a.video ? 1 : -1));
        pictures.forEach((item) => {
            if (!item.number) return;
            if (!last && !item.video) last = item;
            add((item.video ? "video." : "image.") + item.number, item.detail);
        });
        if (last) found.unshift({name: "output.last", kind: "reference", detail: "The newest picture"});
        return found.slice(0, 12);
    }

    // -- the server ---------------------------------------------------------------- //

    function api(path, options) {
        const store = theStore();
        if (!store || typeof store.request !== "function") {
            return Promise.reject(new Error("The conversation is not connected yet."));
        }
        const settings = Object.assign({deadline: REQUEST_MS}, options || {});
        if (settings.json !== undefined) {
            settings.method = settings.method || "POST";
            settings.headers = Object.assign({"Content-Type": "application/json"}, settings.headers || {});
            settings.body = JSON.stringify(settings.json);
            delete settings.json;
        }
        return store.request(API + path, settings);
    }

    function failure(error, fallback) {
        return (error && error.message) || fallback || "That did not work.";
    }

    // -- the macros, shared by the @ list, the labels and the manager --------------- //

    const catalog = {macros: [], kinds: {}, families: {}, targets: {}, can: {}, at: 0, loading: null,
                     listeners: new Set()};

    function loadCatalog(force) {
        if (catalog.loading) return catalog.loading;
        if (!force && catalog.at && Date.now() - catalog.at < CATALOG_FRESH_MS) {
            return Promise.resolve(catalog);
        }
        catalog.loading = api("/macros").then((found) => {
            catalog.macros = Array.isArray(found.macros) ? found.macros : [];
            catalog.kinds = found.kinds || {};
            catalog.families = found.families || {};
            catalog.targets = found.targets || {};
            catalog.can = found.can || {};
            catalog.at = Date.now();
            catalog.listeners.forEach((listener) => {
                try {
                    listener(catalog);
                } catch (error) { /* a listener's own trouble */ }
            });
            return catalog;
        }).finally(() => {
            catalog.loading = null;
        });
        return catalog.loading;
    }

    function macroNamed(name) {
        const wanted = String(name || "").replace(/^@/, "").toLowerCase();
        for (let at = 0; at < catalog.macros.length; at += 1) {
            if (catalog.macros[at].name === wanted) return catalog.macros[at];
        }
        return null;
    }

    // -- a reply's cards, wherever the conversation is drawn ------------------------------- //
    //
    // The room, the Forge Assistant's panel and the WanGP studio each keep one of these for
    // the conversation they draw: a card in every reply for each macro it called -- what it
    // is doing, its prompt (to change and Run when the thread asks first), what it made,
    // Cancel while it runs and Again once it is over, a Forge run's progress and live
    // preview -- and the number a picture of yours goes by on your message. What each knows
    // of the thread's jobs is its own, asked after only while it is on screen and one of
    // them runs. Its place tells it the rest:
    //
    //   doc()               the document its nodes are made in
    //   store()             the conversation's store
    //   shown()             whether the place is on screen now
    //   bubbles()           every message drawn: [{node, row}], `row` null while it is written
    //   holder(node, make)  {box, host}: where a bubble's cards, or a picture's number, go,
    //                       made when `make`; `host` is what is taken out when nothing goes
    //   tell(text, kind)    the place's status line
    //   drawn()             the cards changed a bubble's size

    function Cards(owner) {
        this.owner = owner || {};
        this.jobs = new Map();
        this.idsByKey = new Map();
        this.busyByKey = new Map();
        this.live = new Map();
        this.edits = new Map();
        this.seenActive = new Set();
        this.goneTries = new Map();
        this.drawnCards = new Map();
        this.view = null;
        this.pollTimer = 0;
        this.progressTimer = 0;
        this.polling = false;
        this.progressing = false;
        this.refreshTimers = [];
        this.catalogAsked = false;
    }

    Cards.prototype.ask = function (name) {
        const hook = this.owner[name];
        if (typeof hook !== "function") return undefined;
        const rest = Array.prototype.slice.call(arguments, 1);
        try {
            return hook.apply(this.owner, rest);
        } catch (error) {
            console.warn("Conversation+: a view's " + name + " failed", error);
            return undefined;
        }
    };

    Cards.prototype.shown = function () {
        return !!this.ask("shown");
    };

    Cards.prototype.store = function () {
        return this.ask("store") || theStore();
    };

    Cards.prototype.tell = function (text, kind) {
        if (typeof this.owner.tell === "function") this.ask("tell", text, kind);
        else logged(text, kind);
    };

    /** The view the place drew: its jobs taken in, its cards drawn, and asked after
     *  while one of them runs. */
    Cards.prototype.draw = function (view) {
        if (!view) return;
        this.view = view;
        this.merge(view);
        this.paint();
        this.schedule();
    };

    /** On screen again: asked after once, for a Conversation+ thread or one whose
     *  replies ran macros, and then while a job runs. */
    Cards.prototype.wake = function () {
        const view = this.view;
        if (!view) return;
        if (plusOn(view) || this.idsOf().length) this.poll();
        else this.schedule();
    };

    /** Off screen: nothing is asked until it is back. */
    Cards.prototype.sleep = function () {
        if (this.pollTimer) window.clearTimeout(this.pollTimer);
        if (this.progressTimer) window.clearTimeout(this.progressTimer);
        this.pollTimer = 0;
        this.progressTimer = 0;
    };

    /** The place is gone: its cards with it. What is known of the jobs is kept. */
    Cards.prototype.reset = function () {
        this.sleep();
        this.refreshTimers.forEach((timer) => window.clearTimeout(timer));
        this.refreshTimers = [];
        this.drawnCards = new Map();
        this.live = new Map();
        this.view = null;
    };

    Cards.prototype.idsOf = function () {
        return this.view ? (this.idsByKey.get(viewKey(this.view)) || []) : [];
    };

    Cards.prototype.mergeJob = function (job) {
        if (!job || !job.id) return false;
        const had = this.jobs.get(job.id);
        if (had && job.state !== "gone" && (Number(had.seq) || 0) > (Number(job.seq) || 0)) return false;
        if (had && JSON.stringify(had) === JSON.stringify(job)) return false;
        this.jobs.set(job.id, job);
        if (isActive(job) || job.state === "proposed") this.seenActive.add(job.id);
        else if (isOver(job) && this.seenActive.has(job.id)) {
            this.seenActive.delete(job.id);
            this.live.delete(job.id);
            this.afterJob();
        }
        return true;
    };

    Cards.prototype.merge = function (view) {
        const plus = view.conversation && view.conversation.plus;
        const key = viewKey(view);
        const ids = new Set(this.idsByKey.get(key) || []);
        ((view.conversation && view.conversation.messages) || []).forEach((row) => {
            (row.plus_jobs || []).forEach((id) => ids.add(id));
        });
        this.idsByKey.set(key, Array.from(ids));
        if (plus && plus.jobs) {
            Object.keys(plus.jobs).forEach((id) => this.mergeJob(plus.jobs[id]));
        }
        if (plus && plus.busy !== undefined) this.busyByKey.set(key, !!plus.busy);
        // What a card says a macro is, from the macros' list: read once, and the
        // cards drawn again when it comes.
        if (ids.size && !catalog.at && !this.catalogAsked) {
            this.catalogAsked = true;
            loadCatalog(false).then(() => {
                if (this.view) this.paint();
            }).catch(() => {
                this.catalogAsked = false;
            });
        }
    };

    /** A job has just ended: the reply its result line went into is read again
     *  -- now, and a little later, as the writer may have had to wait. */
    Cards.prototype.afterJob = function () {
        const store = this.store();
        if (!store || typeof store.refresh !== "function") return;
        this.refreshTimers.forEach((timer) => window.clearTimeout(timer));
        this.refreshTimers = AFTER_JOB_MS.map((ms) => window.setTimeout(() => {
            try {
                const done = store.refresh();
                if (done && typeof done.catch === "function") done.catch(() => null);
            } catch (error) { /* the next look brings it */ }
        }, ms));
    };

    Cards.prototype.needsPoll = function () {
        if (!this.view) return false;
        if (this.busyByKey.get(viewKey(this.view))) return true;
        return this.idsOf().some((id) => isActive(this.jobs.get(id)) || this.starting(id));
    };

    /** A job a reply names that the server did not have when it was asked: one the
     *  reply's end has not made yet, asked after GONE_TRIES times before it is
     *  taken for one no longer kept. */
    Cards.prototype.starting = function (id) {
        const job = this.jobs.get(id);
        if (job && job.state !== "gone") return false;
        return (this.goneTries.get(id) || 0) < GONE_TRIES;
    };

    Cards.prototype.schedule = function () {
        if (!this.shown()) return;
        if (!this.pollTimer && !this.polling && this.needsPoll()) {
            this.pollTimer = window.setTimeout(() => {
                this.pollTimer = 0;
                this.poll();
            }, JOBS_EVERY_MS);
        }
        if (!this.progressTimer && !this.progressing && this.forgeRunning().length) {
            this.progressTimer = window.setTimeout(() => {
                this.progressTimer = 0;
                this.progress();
            }, PROGRESS_EVERY_MS);
        }
    };

    /** Ask after the thread's jobs once: what each is doing now. */
    Cards.prototype.poll = function () {
        const view = this.view;
        const selection = (view && view.selection) || {};
        if (!this.shown() || this.polling || !selection.character || !selection.thread) {
            return Promise.resolve(false);
        }
        const key = viewKey(view);
        this.polling = true;
        const path = "/jobs?character=" + encodeURIComponent(selection.character)
            + "&thread=" + encodeURIComponent(selection.thread);
        return api(path, {deadline: REQUEST_MS}).then((found) => {
            const ids = new Set(this.idsByKey.get(key) || []);
            let changed = false;
            (found.jobs || []).forEach((job) => {
                ids.add(job.id);
                if (this.mergeJob(job)) changed = true;
            });
            ids.forEach((id) => {
                const job = this.jobs.get(id);
                if (!job || job.state === "gone") {
                    this.goneTries.set(id, (this.goneTries.get(id) || 0) + 1);
                    if (!this.starting(id)) changed = true;
                }
            });
            this.idsByKey.set(key, Array.from(ids));
            this.busyByKey.set(key, !!found.busy);
            if (changed && this.view) this.paint();
            return true;
        }).catch(() => false).then((done) => {
            this.polling = false;
            this.schedule();
            return done;
        });
    };

    Cards.prototype.forgeRunning = function () {
        return this.idsOf().map((id) => this.jobs.get(id))
            .filter((job) => job && job.state === "running" && job.lane === "forge" && job.task);
    };

    /** Forge's own progress for a macro's run: how far, how long, and its live
     *  preview, from the route Forge's progress bar asks. */
    Cards.prototype.progress = function () {
        const running = this.forgeRunning();
        if (!this.shown() || this.progressing || !running.length) return Promise.resolve(false);
        this.progressing = true;
        const asked = running.map((job) => {
            const live = this.live.get(job.id) || {};
            const controller = typeof AbortController === "function" ? new AbortController() : null;
            const timer = window.setTimeout(() => {
                if (controller) controller.abort();
            }, PROGRESS_MS);
            return fetch(basePath() + "/internal/progress", {
                method: "POST",
                credentials: "same-origin",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({id_task: job.task, id_live_preview: live.idPreview === undefined
                    ? -1 : live.idPreview, live_preview: true}),
                signal: controller ? controller.signal : undefined,
            }).then((response) => (response.ok ? response.json() : null)).then((found) => {
                if (!found) return;
                const now = Object.assign({}, live, {
                    share: typeof found.progress === "number" ? found.progress : live.share,
                    eta: typeof found.eta === "number" ? found.eta : null,
                    text: found.queued ? String(found.textinfo || "Waiting for Forge…") : "",
                });
                if (found.live_preview) {
                    now.preview = found.live_preview;
                    now.idPreview = found.id_live_preview;
                } else if (typeof found.id_live_preview === "number" && found.id_live_preview >= 0) {
                    now.idPreview = found.id_live_preview;
                }
                this.live.set(job.id, now);
                this.paintLive(job.id);
            }).catch(() => null).then(() => window.clearTimeout(timer));
        });
        return Promise.all(asked).then(() => {
            this.progressing = false;
            this.schedule();
            return true;
        });
    };

    /** A card in every reply for each macro it called, and the number a picture of
     *  yours goes by on your message. A card is made again only when its job
     *  changed: a picture already shown stays as it is. */
    Cards.prototype.paint = function () {
        const view = this.view;
        const doc = this.ask("doc");
        if (!view || !doc) return;
        const bubbles = this.ask("bubbles") || [];
        const drawn = new Map();
        let moved = false;
        bubbles.forEach((entry) => {
            const node = entry && entry.node;
            const row = entry && entry.row;
            if (!node || !row) return;
            if (row.role === "user") {
                if (this.paintBadge(node, row, doc)) moved = true;
                return;
            }
            const ids = Array.isArray(row.plus_jobs) ? row.plus_jobs : [];
            const said = typeof row.plus_note === "string" ? row.plus_note : "";
            if (!ids.length && !said) {
                if (this.unhold(node)) moved = true;
                return;
            }
            const place = this.ask("holder", node, true);
            if (!place || !place.box) return;
            const box = place.box;
            const wanted = ids.map((id) => {
                const known = this.jobs.get(id) || {id, state: "gone", outputs: []};
                const job = known.state === "gone" && this.starting(id)
                    ? Object.assign({}, known, {starting: true}) : known;
                const key = cardKey(job);
                const kept = this.drawnCards.get(id);
                const card = kept && kept.key === key && kept.node.ownerDocument === doc
                    ? kept.node : this.card(job, doc);
                this.paintLabel(card, job, doc);
                drawn.set(id, {node: card, key});
                return card;
            });
            if (said) wanted.push(this.madeNothing(box, said, doc));
            Array.prototype.slice.call(box.children).forEach((child) => {
                if (wanted.indexOf(child) !== -1) return;
                box.removeChild(child);
                moved = true;
            });
            wanted.forEach((card, at) => {
                if (box.children[at] === card) return;
                box.insertBefore(card, box.children[at] || null);
                moved = true;
            });
        });
        this.drawnCards = drawn;
        drawn.forEach((entry, id) => this.paintLive(id));
        if (moved) this.ask("drawn");
    };

    /** Why a reply made nothing though something was asked of it -- a macro that
     *  needed a picture, none that makes what was asked, a check that failed
     *  (mc_plus.keep_note) -- where its cards would be. Kept while it says the same. */
    Cards.prototype.madeNothing = function (box, said, doc) {
        const kept = box.querySelector(".made-nothing");
        if (kept && kept.textContent === said) return kept;
        return make(doc, "p", "made-nothing", said);
    };

    /** Nothing of Conversation+'s in this bubble. */
    Cards.prototype.unhold = function (node) {
        const place = this.ask("holder", node, false);
        const host = place && place.host;
        if (!host || !host.parentNode) return false;
        host.parentNode.removeChild(host);
        return true;
    };

    /** Your picture's or video's name, as a message names it: @image.N, or @video.N
     *  for a video, counted on its own (mc_llm_media). */
    Cards.prototype.paintBadge = function (node, row, doc) {
        const video = Number(row.plus_video) || 0;
        const number = video || Number(row.plus_picture) || 0;
        if (!number) return this.unhold(node);
        const place = this.ask("holder", node, true);
        if (!place || !place.box) return false;
        const text = (video ? "@video." : "@image.") + number;
        let badge = place.box.querySelector(".badge");
        let moved = false;
        if (!badge) {
            badge = make(doc, "span", "badge");
            place.box.appendChild(badge);
            moved = true;
        }
        if (badge.textContent !== text) {
            badge.textContent = text;
            badge.title = "Name this " + (video ? "video" : "picture") + " in a message as " + text;
        }
        return moved;
    };

    Cards.prototype.card = function (job, doc) {
        const card = make(doc, "div", "job");
        card.dataset.job = cssId(job.id);
        card.dataset.state = job.state || "";
        const head = make(doc, "div", "job-head");
        head.appendChild(make(doc, "span", "job-name", job.macro ? "@" + job.macro : "A macro"));
        const state = make(doc, "span", "job-state", job.state === "gone"
            ? (job.starting ? "Starting…" : "No longer kept")
            : (job.status && !isOver(job) ? job.status : job.state_text || job.state));
        head.appendChild(state);
        card.appendChild(head);

        const prompt = String(job.prompt || job.draft || "");
        if (job.state === "proposed") {
            const box = make(doc, "textarea", "job-prompt");
            box.rows = 3;
            box.setAttribute("data-job-prompt", job.id);
            box.setAttribute("aria-label", "The prompt @" + job.macro + " will run");
            box.value = this.edits.has(job.id) ? this.edits.get(job.id) : prompt;
            box.disabled = !!job.fixed;
            if (job.refine && !this.edits.has(job.id)) {
                box.placeholder = "The model writes its prompt from this draft when you press Run";
            }
            box.addEventListener("input", () => this.edits.set(job.id, box.value));
            // Ctrl+Enter is Run here, and never Forge's Generate behind the
            // conversation (Forge's script.js presses it from the document).
            box.addEventListener("keydown", (event) => {
                if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey) || event.isComposing) return;
                event.preventDefault();
                event.stopPropagation();
                this.act(job.id, "run");
            });
            card.appendChild(box);
            if (job.fixed) card.appendChild(make(doc, "div", "job-note", "A fixed prompt: it runs as it is."));
            else if (job.refine) {
                card.appendChild(make(doc, "div", "job-note", "A draft: Run writes it out by the macro's "
                    + "guide first. Change it and Run runs your words as they are."));
            }
        } else if (prompt) {
            const words = make(doc, "details", "job-words");
            words.appendChild(make(doc, "summary", "", job.fixed ? "Its fixed prompt" : "Its prompt"));
            words.appendChild(make(doc, "div", "job-words-text", prompt));
            card.appendChild(words);
        }

        // What the call changed of the macro's settings, as you asked (mc_plus_macros.changes).
        const changes = job.changes && typeof job.changes === "object" ? Object.keys(job.changes) : [];
        if (changes.length) {
            card.appendChild(make(doc, "div", "job-changes", "Changed: " + changes.slice(0, 6)
                .map((key) => key + " " + String(job.changes[key])).join(" · ")));
        }

        const media = make(doc, "div", "job-media");
        (job.outputs || []).forEach((output) => media.appendChild(this.output(output, doc)));
        card.appendChild(media);
        const meter = make(doc, "div", "job-meter");
        meter.appendChild(make(doc, "span", "job-fill"));
        meter.hidden = true;
        card.appendChild(meter);
        if (job.error && (job.state === "failed" || job.state === "not_started")) {
            card.appendChild(make(doc, "div", "job-error", job.error));
        }
        // Why it ran as it did: a call the reply did not make, run from your
        // message, or a draft run as written when the macro's guide could not
        // be applied (mc_plus_jobs).
        if (job.note && job.state !== "proposed") card.appendChild(make(doc, "div", "job-note", job.note));

        const acts = make(doc, "div", "job-acts");
        const act = (name, text, title, primary) => {
            const node = button(doc, "job-act" + (primary ? " primary" : ""), text, title);
            node.setAttribute("data-job-act", name);
            node.setAttribute("data-job", job.id);
            node.addEventListener("click", () => {
                if (!node.disabled) this.act(job.id, name);
            });
            acts.appendChild(node);
        };
        if (job.state === "proposed") {
            act("run", "Run", "Run @" + job.macro + " with this prompt (Ctrl+Enter)", true);
            act("dismiss", "Not now", "Leave it unrun; the model is told so");
        } else if (isActive(job)) {
            act("cancel", "Cancel", "Stop it: one waiting is not run, one running is stopped");
        } else if (isOver(job) && job.state !== "gone" && !job.starting) {
            act("again", "Again", "Run it once more, with the prompt it ran");
        }
        if (acts.firstChild) card.appendChild(acts);
        return card;
    };

    /** What the macro is -- its model and its kind, from the macros' list --
     *  written into its card in place: the list may come after the card. */
    Cards.prototype.paintLabel = function (card, job, doc) {
        const what = jobLabel(job);
        let node = card.querySelector(".job-what");
        if (!what) {
            if (node) node.parentNode.removeChild(node);
            return;
        }
        if (!node) {
            const name = card.querySelector(".job-name");
            if (!name) return;
            node = make(doc, "span", "job-what");
            name.parentNode.insertBefore(node, name.nextSibling);
        }
        if (node.textContent !== what) node.textContent = what;
    };

    /** What a job made: a picture, or a video to play here. */
    Cards.prototype.output = function (output, doc) {
        const video = output.kind === "video";
        const figure = make(doc, "figure", "job-out" + (video ? " video" : ""));
        const caption = make(doc, "figcaption", "", "@" + (video ? "video." : "image.") + (output.number || "?"));
        const missing = () => {
            if (figure.classList.contains("missing")) return;
            figure.classList.add("missing");
            while (figure.firstChild) figure.removeChild(figure.firstChild);
            figure.appendChild(make(doc, "span", "note", video ? "Video unavailable" : "Picture unavailable"));
            figure.appendChild(caption);
        };
        const store = this.store();
        if (!output.url || !store || typeof store.picture !== "function") {
            missing();
            return figure;
        }
        const shown = make(doc, video ? "video" : "img");
        if (video) {
            shown.controls = true;
            shown.preload = "metadata";
            shown.playsInline = true;
            shown.loop = true;
        } else {
            shown.alt = "@image." + (output.number || "");
        }
        if (output.width && output.height) {
            shown.setAttribute("width", String(output.width));
            shown.setAttribute("height", String(output.height));
        }
        shown.addEventListener("error", missing);
        figure.appendChild(shown);
        figure.appendChild(caption);
        store.picture(output.url).then((made) => {
            if (shown.parentNode) shown.src = made;
        }, missing);
        return figure;
    };

    /** A Forge run's progress and live preview, painted into its card in place. */
    Cards.prototype.paintLive = function (id) {
        const entry = this.drawnCards.get(id);
        const card = entry && entry.node;
        if (!card) return;
        const live = this.live.get(id);
        const job = this.jobs.get(id);
        const running = !!job && job.state === "running";
        const meter = card.querySelector(".job-meter");
        const media = card.querySelector(".job-media");
        let preview = media && media.querySelector(".job-preview");
        if (!live || !running) {
            if (meter) meter.hidden = true;
            if (preview) preview.parentNode.removeChild(preview);
            return;
        }
        if (meter && typeof live.share === "number") {
            meter.hidden = false;
            meter.firstChild.style.width = Math.round(Math.min(Math.max(live.share, 0), 1) * 1000) / 10 + "%";
        }
        const state = card.querySelector(".job-state");
        if (state) {
            let text = live.text || "";
            if (!text && typeof live.share === "number") {
                text = Math.round(live.share * 100) + "%";
                if (typeof live.eta === "number" && live.eta > 0) text += " · about " + Math.ceil(live.eta) + " s left";
            }
            if (text && state.textContent !== text) state.textContent = text;
        }
        if (live.preview && media && !(job.outputs || []).length) {
            if (!preview) {
                preview = make(card.ownerDocument, "img", "job-preview");
                preview.alt = "Forge's live preview";
                media.appendChild(preview);
            }
            if (preview.getAttribute("src") !== live.preview) preview.setAttribute("src", live.preview);
        }
    };

    /** Run, Not now, Cancel or Again, pressed on a card. */
    Cards.prototype.act = function (id, action) {
        const job = this.jobs.get(id);
        if (!job || !action) return Promise.resolve(false);
        const entry = this.drawnCards.get(id);
        const card = entry && entry.node;
        const body = {};
        if (action === "run") {
            const box = card && card.querySelector(".job-prompt");
            const typed = box ? box.value : this.edits.get(id);
            const draft = String(job.prompt || job.draft || "");
            if (typeof typed === "string" && typed.trim() && typed !== draft) body.prompt = typed;
        }
        const acts = card ? Array.prototype.slice.call(card.querySelectorAll("[data-job-act]")) : [];
        acts.forEach((node) => { node.disabled = true; });
        return api("/jobs/" + encodeURIComponent(id) + "/" + action, {json: body}).then((found) => {
            if (action === "run") this.edits.delete(id);
            if (found && found.job) this.mergeJob(found.job);
            if (action === "again" || action === "dismiss") this.afterJob();
            this.paint();
            if ((action === "again" || action === "run") && this.view) {
                this.busyByKey.set(viewKey(this.view), true);
                this.schedule();
            }
            return true;
        }).catch((error) => {
            this.tell(failure(error, "That could not be done."), "warn");
            acts.forEach((node) => { node.disabled = false; });
            return false;
        });
    };

    function cssId(id) {
        return String(id || "").replace(/[^a-zA-Z0-9_-]/g, "");
    }

    /** What a card was drawn from: a card is made again when this changes. */
    function cardKey(job) {
        return JSON.stringify([job.state, !!job.starting, job.seq || 0, job.status || "", job.error || "",
                               job.prompt || "", job.note || "",
                               (job.outputs || []).map((output) => output.url || "")]);
    }

    function jobLabel(job) {
        const family = catalog.families[job.family] || "";
        const kind = catalog.kinds[job.kind] || "";
        return [family, kind].filter(Boolean).join(" · ");
    }

    // -- the room's view --------------------------------------------------------------- //

    let PlusClass = null;

    /** The WanGP studio's class, with what Conversation+ adds. Made when first
     *  wanted: this file is loaded before forge_assistant_studio.js. */
    function plusClass() {
        if (PlusClass) return PlusClass;
        const Base = NS.studio && NS.studio.Studio;
        if (typeof Base !== "function") return null;
        const base = Base.prototype;

        function Plus(source) {
            Base.call(this, source);
            this.plusThreads = new Set();
            this.plusCharacter = null;
            this.pending = null;
            this.shown = false;
            this.at = null;
            this.atRows = [];
            this.atIndex = 0;
            this.catalogListener = null;
        }
        Plus.prototype = Object.create(base);
        Plus.prototype.constructor = Plus;

        /** Draw Conversation+ in the room, once. Unlike the studio it says it is on
         *  screen only while the room is (LLM Studio's mode, the tab, the page). */
        Plus.prototype.open = function (room) {
            if (!room || room.nodeType !== 1) return false;
            if (this.room === room && this.root && room.isConnected !== false) return true;
            this.close();
            const store = this.store();
            if (!store || typeof store.subscribeState !== "function") return false;
            let root = null;
            try {
                root = room.shadowRoot || room.attachShadow({mode: "open"});
            } catch (error) {
                console.warn("Conversation+: its room took no conversation", error);
                return false;
            }
            this.room = room;
            this.doc = room.ownerDocument;
            this.root = root;
            this.shownEpoch = "";
            this.lastRendered = "";
            this.headKey = "";
            this.draftKey = null;
            this.following = true;
            this.build();
            this.catalogListener = () => {
                if (this.view) this.render(this.view);
            };
            catalog.listeners.add(this.catalogListener);
            this.unsubscribe = store.subscribeState((view) => this.render(view));
            this.watchShown();
            loadCatalog(false).catch(() => null);
            return true;
        };

        Plus.prototype.close = function () {
            if (this.cards) this.cards.reset();
            if (this.catalogListener) catalog.listeners.delete(this.catalogListener);
            this.catalogListener = null;
            if (this.unsubscribe) {
                try {
                    this.unsubscribe();
                } catch (error) { /* already gone */ }
            }
            this.unsubscribe = null;
            this.observers.forEach((observer) => {
                try {
                    observer.disconnect();
                } catch (error) { /* its document is gone */ }
            });
            this.observers = [];
            this.listeners.forEach((undo) => {
                try {
                    undo();
                } catch (error) { /* its document is gone */ }
            });
            this.listeners = [];
            const wasOpen = !!this.room;
            if (this.root) {
                try {
                    while (this.root.firstChild) this.root.removeChild(this.root.firstChild);
                } catch (error) { /* its document is gone */ }
            }
            if (this.shown) this.setShown(false);
            this.room = null;
            this.doc = null;
            this.root = null;
            this.nodes = {};
            this.view = null;
            return wasOpen;
        };

        /** On screen: the room laid out in the window, the page showing. */
        Plus.prototype.watchShown = function () {
            const room = this.room;
            const win = (this.doc && this.doc.defaultView) || window;
            let inView = false;
            const decide = () => {
                const hidden = this.doc && this.doc.visibilityState === "hidden";
                this.setShown(inView && !hidden);
            };
            const Watch = win.IntersectionObserver || window.IntersectionObserver;
            if (typeof Watch === "function") {
                const seen = new Watch((entries) => {
                    entries.forEach((entry) => {
                        inView = !!entry.isIntersecting;
                    });
                    decide();
                });
                seen.observe(room);
                this.observers.push(seen);
            } else {
                inView = true;
            }
            this.on(this.doc, "visibilitychange", decide);
            decide();
        };

        Plus.prototype.setShown = function (shown) {
            const now = !!shown;
            if (now === this.shown) return;
            this.shown = now;
            const store = this.store();
            if (store && typeof store.setPlusShown === "function") store.setPlusShown(now);
            const cards = this.plusCards();
            if (!now) {
                if (cards) cards.sleep();
                return;
            }
            if (store && typeof store.look === "function") {
                try {
                    const looked = store.look();
                    if (looked && typeof looked.catch === "function") looked.catch(() => null);
                } catch (error) { /* the next reply brings it */ }
            }
            loadCatalog(false).catch(() => null);
            this.loadPlusThreads(true);
            if (cards) cards.wake();
        };

        /** The cards' word for on screen: the room's own. */
        Plus.prototype.cardsShown = function () {
            return !!this.shown;
        };

        /** A message sent from the room turns its thread into a Conversation+
         *  thread, unless its switch was turned off by hand (mc_plus.adopt). */
        Plus.prototype.submitExtra = function () {
            return {payload: {plus: true}};
        };

        // -- building -------------------------------------------------------------- //

        Plus.prototype.build = function () {
            base.build.call(this);
            const doc = this.doc;
            const nodes = this.nodes;
            const style = make(doc, "style");
            style.textContent = ROOM_STYLE;
            this.root.appendChild(style);
            nodes.shell.setAttribute("aria-label", "Conversation+");
            nodes.shell.classList.add("plus");

            const head = nodes.who.parentNode;
            const macros = button(doc, "new macros", "Macros…", "Your macros: edit, delete or make one");
            head.appendChild(macros);

            const plusbar = make(doc, "div", "plusbar");
            const on = switchNode(doc, "Conversation+", "Let the model make pictures and videos in this "
                + "thread with your macros");
            const ask = switchNode(doc, "Ask first", "Show what a macro will do, and run it only when you "
                + "press Run");
            const pinLabel = make(doc, "label", "pin");
            pinLabel.appendChild(make(doc, "span", "", "Pin"));
            const pin = make(doc, "select", "pinned");
            pin.setAttribute("aria-label", "A macro every request in this thread goes to");
            pin.title = "A macro every request in this thread goes to, unless you name another";
            pinLabel.appendChild(pin);
            plusbar.appendChild(on.node);
            plusbar.appendChild(ask.node);
            plusbar.appendChild(pinLabel);

            const banner = make(doc, "div", "banner");
            banner.hidden = true;
            const bannerText = make(doc, "span", "banner-text");
            const turnOn = button(doc, "banner-act", "Turn on Conversation+");
            const freshPlus = button(doc, "banner-act", "New Conversation+ thread");
            const openMacros = button(doc, "banner-act", "Macros…");
            banner.appendChild(bannerText);
            banner.appendChild(turnOn);
            banner.appendChild(freshPlus);
            banner.appendChild(openMacros);

            head.parentNode.insertBefore(plusbar, head.nextSibling);
            head.parentNode.insertBefore(banner, plusbar.nextSibling);

            const list = make(doc, "div", "atlist");
            list.setAttribute("role", "listbox");
            list.setAttribute("aria-label", "Macros, pictures and videos");
            list.hidden = true;
            const composer = nodes.input.parentNode;
            composer.parentNode.insertBefore(list, composer);

            const clip = button(doc, "clip", undefined, "Attach a picture, or a video to cut a part of");
            clip.setAttribute("aria-label", "Attach a picture or a video");
            clip.appendChild(clipIcon(doc));
            const file = make(doc, "input", "file");
            file.type = "file";
            file.accept = "image/*,video/*";
            file.hidden = true;
            composer.insertBefore(clip, nodes.input);
            composer.appendChild(file);
            nodes.input.placeholder = "Message…  @ for a macro";

            Object.assign(nodes, {head, macros, plusbar, on: on.input, onNode: on.node, ask: ask.input, askNode: ask.node,
                                  pin, banner, bannerText, turnOn, freshPlus, openMacros, list, composer,
                                  clip, file});
            this.wirePlus();
        };

        Plus.prototype.wirePlus = function () {
            const nodes = this.nodes;
            this.on(nodes.macros, "click", () => openManager());
            this.on(nodes.openMacros, "click", () => openManager());
            this.on(nodes.on, "change", () => this.setThread({on: nodes.on.checked}));
            this.on(nodes.ask, "change", () => this.setThread({ask_first: nodes.ask.checked}));
            this.on(nodes.pin, "change", () => this.setThread({pin: nodes.pin.value}));
            this.on(nodes.turnOn, "click", () => this.setThread({on: true}));
            this.on(nodes.freshPlus, "click", () => this.newThread());
            this.on(nodes.clip, "click", () => {
                nodes.file.value = "";
                nodes.file.click();
            });
            this.on(nodes.file, "change", () => {
                const picked = nodes.file.files && nodes.file.files[0];
                nodes.file.value = "";
                if (!picked) return;
                const shell = NS.shell;
                if (!shell || typeof shell.picked !== "function") {
                    this.tell("The Forge Assistant did not load, so nothing can be attached here.", "warn");
                    return;
                }
                shell.picked(picked);
            });
            // The @ list: read on every key and every move of the caret, and its
            // keys taken before the composer's Enter, which would send.
            const input = nodes.input;
            this.on(input, "input", () => this.updateAt());
            this.on(input, "click", () => this.updateAt());
            this.on(input, "keyup", (event) => {
                if (["ArrowLeft", "ArrowRight", "Home", "End"].indexOf(event.key) !== -1) this.updateAt();
            });
            this.on(input, "blur", () => {
                window.setTimeout(() => {
                    if (this.root && this.root.activeElement !== input) this.closeAt();
                }, 150);
            });
            this.on(nodes.composer, "keydown", (event) => this.atKey(event), true);
            this.on(nodes.list, "mousedown", (event) => event.preventDefault());
            this.on(nodes.list, "click", (event) => {
                const row = event.target && typeof event.target.closest === "function"
                    ? event.target.closest("[data-at]") : null;
                if (row) this.chooseAt(Number(row.getAttribute("data-at")));
            });
        };

        function switchNode(doc, text, title) {
            const node = make(doc, "label", "switch");
            node.title = title;
            const input = make(doc, "input", "switch-input");
            input.type = "checkbox";
            input.setAttribute("role", "switch");
            const track = make(doc, "span", "switch-track");
            track.setAttribute("aria-hidden", "true");
            node.appendChild(input);
            node.appendChild(track);
            node.appendChild(make(doc, "span", "switch-text", text));
            return {node, input};
        }

        // -- rendering --------------------------------------------------------------- //

        Plus.prototype.render = function (view) {
            if (!this.root || !view) return;
            base.render.call(this, view);
            this.renderPlus(view);
        };

        /** Pictures from WanGP's page are the studio's, not Conversation+'s. */
        Plus.prototype.readPictures = function () {};

        Plus.prototype.renderHead = function (view) {
            base.renderHead.call(this, view);
            const character = String((view.selection && view.selection.character) || "");
            if (character !== this.plusCharacter) this.loadPlusThreads(false);
            const select = this.nodes.threads;
            const current = String((view.selection && view.selection.thread) || "");
            const plus = this.plusOf(view);
            Array.prototype.forEach.call(select.options, (option) => {
                const marked = this.plusThreads.has(option.value) || (option.value === current && plus.on);
                const text = option.textContent.indexOf(PLUS_MARK) === 0
                    ? option.textContent.slice(PLUS_MARK.length) : option.textContent;
                const wanted = marked ? PLUS_MARK + text : text;
                if (option.textContent !== wanted) option.textContent = wanted;
            });
        };

        Plus.prototype.plusOf = function (view) {
            const conversation = view && view.conversation;
            const plus = (conversation && conversation.plus) || {};
            const pending = this.pending && this.pending.key === viewKey(view) ? this.pending.changes : {};
            return Object.assign({on: false, ask_first: false, pin: "", jobs: {}, busy: false}, plus, pending);
        };

        Plus.prototype.renderPlus = function (view) {
            const nodes = this.nodes;
            const plus = this.plusOf(view);
            const thread = !!(view.selection && view.selection.thread && view.conversation);
            const busy = !!this.pending;
            if (nodes.on.checked !== !!plus.on) nodes.on.checked = !!plus.on;
            nodes.on.setAttribute("aria-checked", String(!!plus.on));
            nodes.on.disabled = !thread || busy;
            if (nodes.ask.checked !== !!plus.ask_first) nodes.ask.checked = !!plus.ask_first;
            nodes.ask.setAttribute("aria-checked", String(!!plus.ask_first));
            nodes.ask.disabled = !thread || busy || !plus.on;
            nodes.askNode.classList.toggle("off", !plus.on);
            this.renderPin(plus, thread && !busy && plus.on);
            this.renderBanner(view, plus, thread);
        };

        Plus.prototype.renderPin = function (plus, enabled) {
            const select = this.nodes.pin;
            const names = catalog.macros.map((macro) => macro.name);
            const pinned = String(plus.pin || "");
            if (pinned && names.indexOf(pinned) === -1) names.push(pinned);
            const key = JSON.stringify([names, pinned]);
            if (select.dataset.drawn !== key) {
                select.dataset.drawn = key;
                while (select.firstChild) select.removeChild(select.firstChild);
                const none = make(this.doc, "option", "", "None");
                none.value = "";
                select.appendChild(none);
                names.forEach((name) => {
                    const option = make(this.doc, "option", "", "@" + name);
                    option.value = name;
                    select.appendChild(option);
                });
            }
            if (select.value !== pinned) select.value = pinned;
            select.disabled = !enabled;
        };

        Plus.prototype.renderBanner = function (view, plus, thread) {
            const nodes = this.nodes;
            let text = "";
            let offer = [];
            if (thread && !plus.on && plus.kept_off) {
                text = "Conversation+ is off for this thread, so a message sent here is answered as an "
                    + "ordinary one. Naming one of your macros turns it on again.";
                offer = ["turnOn", "freshPlus"];
            } else if (thread && !plus.on) {
                text = "This thread is a plain conversation until you send a message here: Conversation+ "
                    + "turns on for it then, and the model can make pictures and videos with your macros.";
                offer = ["turnOn", "freshPlus"];
            } else if (thread && catalog.at && !catalog.macros.length) {
                text = "No macros yet. On Txt2Img, Img2Img or WanGP, open the Forge Assistant's ⋯ menu "
                    + "and choose Snapshot as macro, or make one from Macros…";
                offer = ["openMacros"];
            }
            nodes.banner.hidden = !text;
            if (nodes.bannerText.textContent !== text) nodes.bannerText.textContent = text;
            ["turnOn", "freshPlus", "openMacros"].forEach((name) => {
                nodes[name].hidden = offer.indexOf(name) === -1;
                nodes[name].disabled = !!this.pending || !view.ready;
            });
        };

        // -- a reply's words and its one action ------------------------------------------- //

        Plus.prototype.actions = function (row) {
            const doc = this.doc;
            const bar = make(doc, "div", "actions");
            const copy = button(doc, "act copy", "Copy", "Copy the reply");
            copy.dataset.act = "copy";
            copy.dataset.index = String(row.index);
            bar.appendChild(copy);
            return bar;
        };

        Plus.prototype.use = function () {
            return Promise.resolve(false);
        };

        // -- the thread's switches --------------------------------------------------------- //

        /** Conversation+ on or off, Ask first, the pin: the thread's own, saved by the
         *  server, and drawn as asked while the answer is on its way. */
        Plus.prototype.setThread = function (changes, chosen) {
            const view = this.view;
            const selection = chosen || (view && view.selection) || {};
            if (!selection.character || !selection.thread || this.pending) return Promise.resolve(false);
            const key = keyOf(selection.character, selection.thread);
            this.pending = {key, changes};
            if (view) this.render(view);
            const body = Object.assign({character: selection.character, thread: selection.thread}, changes);
            return api("/thread", {json: body}).then((found) => {
                if (found && found.on) this.plusThreads.add(String(selection.thread));
                else if (found && found.on === false) this.plusThreads.delete(String(selection.thread));
                this.pending = null;
                const store = this.store();
                return Promise.resolve(store && typeof store.refresh === "function" ? store.refresh() : null)
                    .catch(() => null).then(() => {
                        if (this.view) this.render(this.view);
                        if (changes.on === true) this.tell("Conversation+ is on for this thread.", "info");
                        return true;
                    });
            }).catch((error) => {
                this.pending = null;
                this.tell(failure(error, "That could not be changed."), "warn");
                if (this.view) this.render(this.view);
                return false;
            });
        };

        /** The character's Conversation+ threads, for the ＋ beside them. */
        Plus.prototype.loadPlusThreads = function (force) {
            const view = this.view;
            const character = String((view && view.selection && view.selection.character) || "");
            if (!character || (!force && character === this.plusCharacter)) return Promise.resolve(false);
            this.plusCharacter = character;
            return api("/threads?character=" + encodeURIComponent(character)).then((found) => {
                if (this.plusCharacter !== character) return false;
                this.plusThreads = new Set((found.threads || []).map(String));
                this.headKey = "";
                if (this.view) this.renderHead(this.view);
                return true;
            }).catch(() => false);
        };

        /** New thread, with Conversation+ on: what a new thread in this workspace is for. */
        Plus.prototype.newThread = function () {
            return Promise.resolve(base.newThread.call(this)).then((made) => {
                if (!made) return false;
                const store = this.store();
                const view = store ? store.snapshot() : null;
                if (!view || !view.selection || !view.selection.thread) return false;
                return this.setThread({on: true}, view.selection);
            });
        };

        // -- the @ list -------------------------------------------------------------------- //

        Plus.prototype.updateAt = function () {
            const input = this.nodes.input;
            if (!input) return;
            const caret = input.selectionStart === undefined || input.selectionStart === null
                ? input.value.length : input.selectionStart;
            // @media, @image and @video are the conversation's own list, with
            // its pictures (mc_media.js): this list stands aside for them.
            const media = window.mcMedia;
            if (media && typeof media.query === "function" && media.query(input.value, caret)) {
                this.closeAt();
                return;
            }
            const found = atQuery(input.value, caret);
            if (!found) {
                this.closeAt();
                return;
            }
            if (!catalog.at) loadCatalog(false).then(() => this.updateAt()).catch(() => null);
            const rows = atMatches(found.query, catalog.macros,
                                   referencesOf(this.view, this.cards ? this.cards.jobs : new Map()));
            if (!rows.length) {
                this.closeAt();
                return;
            }
            this.at = found;
            this.atRows = rows;
            this.atIndex = Math.min(this.atIndex, rows.length - 1);
            this.drawAt();
        };

        Plus.prototype.drawAt = function () {
            const list = this.nodes.list;
            const doc = this.doc;
            while (list.firstChild) list.removeChild(list.firstChild);
            this.atRows.forEach((row, at) => {
                const node = make(doc, "div", "at-row" + (row.kind === "reference" ? " reference" : ""));
                node.setAttribute("role", "option");
                node.setAttribute("data-at", String(at));
                node.setAttribute("aria-selected", String(at === this.atIndex));
                node.appendChild(make(doc, "span", "at-name", "@" + row.name));
                if (row.detail) node.appendChild(make(doc, "span", "at-detail", row.detail));
                list.appendChild(node);
            });
            list.hidden = false;
            const chosen = list.children[this.atIndex];
            if (chosen && typeof chosen.scrollIntoView === "function") {
                try {
                    chosen.scrollIntoView({block: "nearest"});
                } catch (error) { /* fine */ }
            }
        };

        Plus.prototype.closeAt = function () {
            this.at = null;
            this.atRows = [];
            this.atIndex = 0;
            const list = this.nodes.list;
            if (list && !list.hidden) {
                list.hidden = true;
                while (list.firstChild) list.removeChild(list.firstChild);
            }
        };

        /** The list's keys, on the composer's capture phase so they come before its
         *  Enter, which sends. */
        Plus.prototype.atKey = function (event) {
            if (!this.at || !this.atRows.length || event.isComposing) return;
            const take = () => {
                event.preventDefault();
                event.stopPropagation();
            };
            if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                take();
                const step = event.key === "ArrowDown" ? 1 : -1;
                this.atIndex = (this.atIndex + step + this.atRows.length) % this.atRows.length;
                this.drawAt();
            } else if ((event.key === "Enter" && !event.shiftKey) || event.key === "Tab") {
                take();
                this.chooseAt(this.atIndex);
            } else if (event.key === "Escape") {
                take();
                this.closeAt();
            }
        };

        Plus.prototype.chooseAt = function (index) {
            const row = this.atRows[index];
            const found = this.at;
            const input = this.nodes.input;
            if (!row || !found || !input) return;
            const caret = input.selectionStart === undefined || input.selectionStart === null
                ? input.value.length : input.selectionStart;
            const after = input.value.slice(caret);
            const word = "@" + row.name + (after.charAt(0) === " " ? "" : " ");
            input.value = input.value.slice(0, found.start) + word + after;
            const at = found.start + word.length;
            try {
                input.setSelectionRange(at, at);
            } catch (error) { /* fine */ }
            this.closeAt();
            input.dispatchEvent(new Event("input", {bubbles: true}));
            try {
                input.focus({preventScroll: true});
            } catch (error) { /* fine */ }
        };

        PlusClass = Plus;
        return Plus;
    }

    // -- the room's own style (in its shadow root, after the studio's and the cards') ------------- //

    const ROOM_STYLE = [
        ".studio.plus { gap: 6px; }",
        ".head .macros { height: 32px; }",
        ".plusbar { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; flex: 0 0 auto;",
        "  font-size: 0.9em; }",
        ".switch { display: inline-flex; align-items: center; gap: 6px; min-height: 30px; cursor: pointer;",
        "  user-select: none; }",
        ".switch.off { opacity: 0.55; }",
        ".switch-input { position: absolute; opacity: 0; width: 1px; height: 1px; margin: 0; }",
        ".switch-track { position: relative; flex: 0 0 auto; width: 32px; height: 18px; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-secondary, transparent); transition: background 0.15s ease; }",
        ".switch-track::after { content: \"\"; position: absolute; top: 2px; left: 2px; width: 12px; height: 12px;",
        "  border-radius: 999px; background: var(--body-text-color-subdued, currentColor);",
        "  transition: transform 0.15s ease; }",
        ".switch-input:checked + .switch-track { background: var(--color-accent, currentColor);",
        "  border-color: var(--color-accent, currentColor); }",
        ".switch-input:checked + .switch-track::after { transform: translateX(14px);",
        "  background: var(--background-fill-primary, Canvas); }",
        ".switch-input:focus-visible + .switch-track { outline: 2px solid var(--color-accent, currentColor);",
        "  outline-offset: 2px; }",
        ".switch-input:disabled + .switch-track { opacity: 0.5; }",
        "@media (prefers-reduced-motion: reduce) { .switch-track, .switch-track::after { transition: none; } }",
        ".pin { display: inline-flex; align-items: center; gap: 6px; }",
        ".pinned { height: 30px; max-width: 14em; padding: 0 8px; border-radius: 8px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--input-background-fill, transparent); }",
        ".banner { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; flex: 0 0 auto;",
        "  padding: 8px 10px; border-radius: 10px; font-size: 0.9em;",
        "  border: 1px dashed var(--border-color-primary, currentColor); }",
        ".banner-text { flex: 1 1 18em; min-width: 0; }",
        ".banner-act, .clip { cursor: pointer; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".banner-act { min-height: 30px; padding: 2px 12px; }",
        ".clip { flex: 0 0 auto; display: inline-flex; align-items: center; justify-content: center;",
        "  width: 38px; height: 38px; padding: 0; }",
        ".atlist { flex: 0 0 auto; max-height: min(18em, 40vh); overflow-y: auto; border-radius: 10px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-primary, Canvas); }",
        ".at-row { display: flex; align-items: baseline; gap: 8px; min-height: 34px; padding: 6px 10px;",
        "  cursor: pointer; }",
        ".at-row[aria-selected=\"true\"] { background: var(--background-fill-secondary, transparent);",
        "  box-shadow: inset 3px 0 0 var(--color-accent, currentColor); }",
        ".at-name { font-weight: 600; white-space: nowrap; }",
        ".at-row.reference .at-name { font-weight: 500; }",
        ".at-detail { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;",
        "  font-size: 0.85em; color: var(--body-text-color-subdued, inherit); }",
    ].join("\n");

    // -- the cards' style: in the room's shadow root, the studio's, and one of each
    //    panel bubble's own, so it says everything a card needs and nothing else ------------ //

    const CARD_STYLE = [
        ".jobs { display: flex; flex-direction: column; gap: 8px; margin-top: 0.6em; }",
        ".jobs, .jobs * { box-sizing: border-box; }",
        ".jobs[hidden], .jobs [hidden] { display: none !important; }",
        ".badge { align-self: flex-start; display: inline-block; padding: 1px 8px; border-radius: 999px;",
        "  font-size: 0.8em; border: 1px solid var(--border-color-primary, currentColor);",
        "  color: var(--body-text-color-subdued, inherit); }",
        ".job { display: flex; flex-direction: column; gap: 6px; padding: 8px 10px; border-radius: 12px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-primary, transparent); line-height: 1.4; }",
        ".job[data-state=\"failed\"], .job[data-state=\"not_started\"] {",
        "  border-color: var(--color-orange-600, currentColor); }",
        ".job-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 8px; }",
        ".job-name { font-weight: 600; }",
        ".job-what { font-size: 0.85em; color: var(--body-text-color-subdued, inherit); }",
        ".job-state { margin-left: auto; font-size: 0.85em; color: var(--body-text-color-subdued, inherit);",
        "  font-variant-numeric: tabular-nums; }",
        ".job[data-state=\"running\"] .job-state, .job[data-state=\"writing\"] .job-state {",
        "  color: var(--body-text-color, inherit); }",
        ".job-prompt { width: 100%; min-height: 4.5em; resize: vertical; padding: 6px 8px; line-height: 1.4;",
        "  border-radius: 8px; border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--input-background-fill, transparent); font: inherit; color: inherit; }",
        ".job-prompt:focus { outline: none; border-color: var(--color-accent, currentColor); }",
        ".job-note, .job-changes { font-size: 0.82em; color: var(--body-text-color-subdued, inherit); }",
        ".made-nothing { margin: 0; padding: 2px 0 2px 10px; font-size: 0.85em; line-height: 1.4;",
        "  color: var(--body-text-color-subdued, inherit);",
        "  border-left: 2px solid var(--border-color-primary, currentColor); }",
        ".job-words summary { cursor: pointer; font-size: 0.85em; color: var(--body-text-color-subdued, inherit); }",
        ".job-words-text { margin-top: 4px; white-space: pre-wrap; font-size: 0.9em; max-height: 12em;",
        "  overflow-y: auto; }",
        ".job-media { display: flex; flex-wrap: wrap; gap: 8px; }",
        ".job-media:empty { display: none; }",
        ".job-out { margin: 0; display: flex; flex-direction: column; gap: 2px; max-width: 100%; }",
        ".job-out img, .job-out video, .job-preview { display: block; max-width: 100%; height: auto;",
        "  max-height: 22em; border-radius: 8px; object-fit: contain; }",
        ".job-out figcaption { font-size: 0.8em; color: var(--body-text-color-subdued, inherit); }",
        ".job-out.missing .note { opacity: 0.7; font-size: 0.9em; }",
        ".job-preview { max-height: 14em; opacity: 0.9; }",
        ".job-meter { position: relative; height: 3px; border-radius: 3px; overflow: hidden;",
        "  background: var(--border-color-primary, transparent); }",
        ".job-fill { display: block; height: 100%; width: 0; background: var(--color-accent, currentColor); }",
        ".job-error { font-size: 0.88em; color: var(--color-orange-600, inherit); }",
        ".job-acts { display: flex; flex-wrap: wrap; gap: 6px; }",
        ".job-act { min-height: 30px; padding: 2px 14px; font: inherit; font-size: 0.9em; color: inherit;",
        "  cursor: pointer; border-radius: 999px; border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".job-act.primary { font-weight: 600; border-color: var(--color-accent, currentColor); }",
        ".job-act:disabled { cursor: default; opacity: 0.5; }",
    ].join("\n");

    // -- the macros manager ---------------------------------------------------------------- //

    function sheetApi() {
        const sheets = window.mcSheet;
        return sheets && typeof sheets.open === "function" ? sheets : null;
    }

    function docMake(tag, className, text) {
        return make(document, tag, className, text);
    }

    function docButton(className, text, title) {
        return button(document, className, text, title);
    }

    let manager = null;

    /** Macros…: every macro, Edit and Delete, and a new one from a tab as it is now. */
    function openManager() {
        const sheets = sheetApi();
        if (!sheets) {
            logged("The pop-over did not load, so the macros cannot be shown. Reload the page.", "warn");
            return null;
        }
        if (manager && !manager.closed) return manager;
        const sheet = sheets.open({name: "plus-macros", title: "Macros", subtitle: "Conversation+", kind: "plus",
                                   closed: () => { manager = null; }});
        manager = sheet;
        const list = docMake("div", "mc-plus-macros");
        list.appendChild(docMake("p", "mc-plus-note", "Loading your macros…"));
        sheet.body.appendChild(list);
        const makeFrom = docMake("div", "mc-plus-from");
        makeFrom.appendChild(docMake("span", "mc-plus-from-label", "New from"));
        Object.keys(SOURCE_LABELS).forEach((source) => {
            const node = docButton("mc-plus-from-" + source, SOURCE_LABELS[source],
                                   "Take " + SOURCE_LABELS[source] + "'s settings as they are now, and name them");
            node.setAttribute("data-source", source);
            node.addEventListener("click", () => snapshot(source));
            makeFrom.appendChild(node);
        });
        sheet.start.appendChild(makeFrom);
        const done = docButton("mc-sheet-done", "Done");
        done.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(done);
        const draw = () => drawManager(sheet, list, makeFrom);
        sheet.redraw = draw;
        loadCatalog(true).then(draw, (error) => {
            list.textContent = "";
            sheet.say(failure(error, "Your macros could not be read."), "warn");
        });
        return sheet;
    }

    function drawManager(sheet, list, makeFrom) {
        if (sheet.closed) return;
        while (list.firstChild) list.removeChild(list.firstChild);
        Array.prototype.forEach.call(makeFrom.querySelectorAll("[data-source]"), (node) => {
            const can = catalog.can[node.getAttribute("data-source")];
            node.disabled = can === false;
            if (can === false) {
                node.title = node.getAttribute("data-source") === "wangp"
                    ? "WanGP's macros need Mini Paint NEO with WanGP, updated for Conversation+"
                    : "Forge's Generate on this tab was not found when LLM Studio was built";
            }
        });
        if (!catalog.macros.length) {
            list.appendChild(docMake("p", "mc-plus-note", "No macros yet. A macro is a tab's settings -- the "
                + "model, sampler, steps, everything -- kept under a name the model calls with @name. Make one "
                + "with New from, or with Snapshot as macro in the Forge Assistant's ⋯ menu on the tab."));
            return;
        }
        catalog.macros.forEach((macro) => {
            const row = docMake("div", "mc-plus-macro");
            const words = docMake("div", "mc-plus-macro-words");
            words.appendChild(docMake("b", "mc-plus-macro-name", "@" + macro.name));
            const facts = [macro.family_label, macro.kind_label, macro.target_label].filter(Boolean).join(" · ");
            words.appendChild(docMake("span", "mc-plus-macro-facts", facts));
            if (macro.label) words.appendChild(docMake("span", "mc-plus-macro-label", macro.label));
            const extras = [];
            if (macro.prompt && macro.prompt.mode === "fixed") extras.push("Fixed prompt");
            if (macro.size) {
                extras.push(macro.size.mode === "picture" ? "Its picture's shape at " + macro.size.width
                    + "×" + macro.size.height + "'s area" : macro.size.width + "×" + macro.size.height);
            }
            if (macro.loras && macro.loras.length) extras.push(macro.loras.length + " LoRA" + (macro.loras.length === 1 ? "" : "s"));
            if (macro.editable && macro.editable.length) {
                extras.push("The model may change " + macro.editable.slice(0, 4).join(", ")
                    + (macro.editable.length > 4 ? "…" : ""));
            }
            if (extras.length) words.appendChild(docMake("span", "mc-plus-macro-extras", extras.join(" · ")));
            row.appendChild(words);
            const acts = docMake("div", "mc-plus-macro-acts");
            const edit = docButton("mc-plus-edit", "Edit", "Change @" + macro.name);
            edit.addEventListener("click", () => editMacro(macro, () => drawManager(sheet, list, makeFrom)));
            const remove = docButton("mc-plus-delete", "Delete", "Forget @" + macro.name);
            remove.addEventListener("click", () => {
                sheet.ask("Delete @" + macro.name + "? Replies that called it keep what it made.",
                          {keep: "Keep it", discard: "Delete", save: ""}).then((answer) => {
                    if (answer !== "discard") return;
                    api("/macros/" + encodeURIComponent(macro.id), {method: "DELETE"}).then(() => {
                        sheet.say("@" + macro.name + " is deleted.");
                        return loadCatalog(true);
                    }).then(() => drawManager(sheet, list, makeFrom)).catch((error) => {
                        sheet.say(failure(error, "It could not be deleted."), "warn");
                    });
                });
            });
            acts.appendChild(edit);
            acts.appendChild(remove);
            row.appendChild(acts);
            list.appendChild(row);
        });
    }

    /** A setting's value as the macro shows it: Forge's runs take a new seed each
     *  unless a call names one, and so do WanGP's at -1 (mc_plus.setting_value). */
    function settingShown(row, target) {
        const value = row.value;
        if (row.key === "seed" && (target !== "wangp" || Number(value) === -1)) return "a new one each run";
        if (value === true) return "on";
        if (value === false) return "off";
        const text = value === undefined || value === null ? "" : String(value);
        return text === "" ? "(empty)" : text;
    }

    /** A macro's settings as PNG Info -- WanGP: its Load Settings -- would show them,
     *  each with a tick for "the model may change it when you ask it to" (the macro's
     *  `sheet` and `editable`); the Settings page's settings still at their defaults
     *  folded away, and the macro's own model never ticked. With `retake`, a button
     *  that takes the snapshot again. Answers `{node, draw(sheet, editable, target),
     *  read()}`: what `read` answers is the keys ticked, in the sheet's order. */
    function settingsBlock(retake) {
        const node = docMake("div", "mc-plus-settings");
        const said = docMake("span", "mc-plus-settings-said");
        node.appendChild(said);
        const list = docMake("details", "mc-plus-settings-list");
        list.appendChild(docMake("summary", "", "Show them"));
        const rows = docMake("div", "mc-plus-settings-rows");
        list.appendChild(rows);
        node.appendChild(list);
        let sheet = [];
        let ticks = new Map();

        const read = () => sheet.filter((row) => ticks.has(row.key) && ticks.get(row.key).checked)
            .map((row) => row.key);
        const say = () => {
            if (!sheet.length) {
                said.textContent = "Saved before a macro kept its settings: take its snapshot again to "
                    + "see them, and to choose which the model may change.";
                list.hidden = true;
                return;
            }
            list.hidden = false;
            const chosen = read();
            said.textContent = sheet.length + (sheet.length === 1 ? " setting" : " settings")
                + " kept · the model may change " + (chosen.length ? chosen.join(", ") : "none of them");
        };
        const line = (row, holder, target, allowed) => {
            const item = docMake("label", "mc-plus-setting");
            if (row.type === "fixed") {
                item.classList.add("mc-plus-setting-fixed");
                item.title = "The macro's own: it never changes";
                item.appendChild(docMake("span", "mc-plus-setting-tick"));
            } else {
                const tick = docMake("input", "mc-plus-setting-tick");
                tick.type = "checkbox";
                tick.checked = allowed.has(row.key);
                tick.setAttribute("data-setting", row.key);
                tick.setAttribute("aria-label", "The model may change " + row.name);
                tick.addEventListener("change", say);
                ticks.set(row.key, tick);
                item.appendChild(tick);
            }
            item.appendChild(docMake("span", "mc-plus-setting-name", row.name + (row.hint ? " · " + row.hint : "")));
            const value = settingShown(row, target);
            const shown = docMake("span", "mc-plus-setting-value", value.length > 120 ? value.slice(0, 119) + "…" : value);
            if (value.length > 120) shown.title = value;
            item.appendChild(shown);
            holder.appendChild(item);
        };
        const draw = (given, editable, target) => {
            sheet = Array.isArray(given) ? given.filter((row) => row && row.key) : [];
            const allowed = new Set(Array.isArray(editable) ? editable : []);
            ticks = new Map();
            while (rows.firstChild) rows.removeChild(rows.firstChild);
            // The Settings page's settings at its defaults are what every picture has.
            const folded = sheet.filter((row) => row.option && row.value === row.default && !allowed.has(row.key));
            sheet.filter((row) => folded.indexOf(row) === -1).forEach((row) => line(row, rows, target, allowed));
            if (folded.length) {
                const more = docMake("details", "mc-plus-settings-more");
                more.appendChild(docMake("summary", "", folded.length + " more at the Settings page's defaults"));
                folded.forEach((row) => line(row, more, target, allowed));
                rows.appendChild(more);
            }
            say();
        };
        if (typeof retake === "function") {
            const again = docButton("mc-plus-retake", "Retake snapshot",
                                    "Take the tab's settings again, as it is set now: saved at once, and "
                                    + "the rest of the macro is kept");
            again.addEventListener("click", () => {
                if (again.disabled) return;
                again.disabled = true;
                Promise.resolve(retake()).catch(() => null).then(() => { again.disabled = false; });
            });
            node.appendChild(again);
        }
        return {node, draw, read};
    }

    /** One macro's form: name, label, kind, prompt, size, LoRAs, settings and guide.
     *  `model` is a macro, or a snapshot's answer; `options.retake`, a macro's own
     *  Retake snapshot. Answers `{node, read(), dirty(), setSettings(sheet, editable)}`. */
    function macroForm(model, facts, options) {
        const form = docMake("div", "mc-plus-form");
        let changed = false;
        const touched = () => { changed = true; };
        form.addEventListener("input", touched);
        form.addEventListener("change", touched);

        if (facts && facts.length) {
            const about = docMake("div", "mc-plus-facts");
            facts.forEach((fact) => about.appendChild(docMake("span", "mc-plus-fact", fact)));
            form.appendChild(about);
        }

        // A label, so a press on its words reaches its control; a field of several
        // controls is a div, since a label may hold no label and takes the first.
        const field = (labelText, control, hint, tag) => {
            const row = docMake(tag || "label", "mc-plus-field");
            row.appendChild(docMake("span", "mc-plus-field-label", labelText));
            row.appendChild(control);
            if (hint) row.appendChild(docMake("span", "mc-plus-hint", hint));
            form.appendChild(row);
            return row;
        };

        const nameWrap = docMake("span", "mc-plus-name");
        nameWrap.appendChild(docMake("span", "mc-plus-at", "@"));
        const name = docMake("input", "mc-plus-input");
        name.type = "text";
        name.maxLength = 48;
        name.autocomplete = "off";
        name.spellcheck = false;
        name.value = String(model.name || "");
        nameWrap.appendChild(name);
        field("Name", nameWrap, "What the model and you call it with: lower-case letters, digits, dots, dashes.");

        const label = docMake("input", "mc-plus-input");
        label.type = "text";
        label.maxLength = 120;
        label.value = String(model.label || "");
        label.placeholder = "What it is for, in a few words (the model reads this)";
        field("About", label);

        const kinds = (model.kinds || []).map((item) => (typeof item === "string"
            ? {value: item, label: catalog.kinds[item] || item} : item));
        const kind = docMake("select", "mc-plus-select");
        kinds.forEach((item) => {
            const option = docMake("option", "", item.label);
            option.value = item.value;
            kind.appendChild(option);
        });
        kind.value = String(model.kind || (kinds[0] && kinds[0].value) || "");
        kind.disabled = kinds.length < 2;
        field("Makes", kind);

        const prompt = model.prompt && typeof model.prompt === "object" ? model.prompt
            : {mode: "model", text: String(model.prompt || "")};
        const modes = docMake("div", "mc-plus-modes");
        const group = "mc-plus-mode-" + hex(4);
        const radio = (value, text) => {
            const wrap = docMake("label", "mc-plus-radio");
            const input = docMake("input");
            input.type = "radio";
            input.name = group;
            input.value = value;
            wrap.appendChild(input);
            wrap.appendChild(docMake("span", "", text));
            modes.appendChild(wrap);
            return input;
        };
        const writes = radio("model", "The model writes it, by the guide");
        const fixed = radio("fixed", "Always this prompt");
        const fixedText = docMake("textarea", "mc-plus-text");
        fixedText.rows = 3;
        fixedText.value = String(prompt.text || "");
        fixedText.placeholder = "The words it always runs; nothing the model writes is used";
        modes.appendChild(fixedText);
        (prompt.mode === "fixed" ? fixed : writes).checked = true;
        const showFixed = () => { fixedText.hidden = !fixed.checked; };
        writes.addEventListener("change", showFixed);
        fixed.addEventListener("change", showFixed);
        showFixed();
        field("Prompt", modes);

        const size = model.size || null;
        const sizes = docMake("div", "mc-plus-size");
        const keep = docMake("label", "mc-plus-radio");
        const sized = docMake("input");
        sized.type = "checkbox";
        sized.checked = !!size;
        keep.appendChild(sized);
        keep.appendChild(docMake("span", "", "Set a size"));
        const width = docMake("input", "mc-plus-number");
        width.type = "number";
        width.min = "64";
        width.max = "4096";
        width.step = "16";
        width.value = size ? String(size.width) : "1024";
        width.setAttribute("aria-label", "Width");
        const height = docMake("input", "mc-plus-number");
        height.type = "number";
        height.min = "64";
        height.max = "4096";
        height.step = "16";
        height.value = size ? String(size.height) : "1024";
        height.setAttribute("aria-label", "Height");
        const shape = docMake("label", "mc-plus-radio");
        const byPicture = docMake("input");
        byPicture.type = "checkbox";
        byPicture.checked = !!(size && size.mode === "picture");
        shape.appendChild(byPicture);
        shape.appendChild(docMake("span", "", "Take the picture's shape, at this area"));
        sizes.appendChild(keep);
        sizes.appendChild(width);
        sizes.appendChild(docMake("span", "mc-plus-by", "×"));
        sizes.appendChild(height);
        sizes.appendChild(shape);
        const showSize = () => {
            const picture = ["edit", "frame_video"].indexOf(kind.value) !== -1;
            width.disabled = !sized.checked;
            height.disabled = !sized.checked;
            shape.hidden = !picture;
            byPicture.disabled = !sized.checked || !picture;
        };
        sized.addEventListener("change", showSize);
        kind.addEventListener("change", showSize);
        showSize();
        field("Size", sizes, "Unset, it runs at the size the snapshot was taken with.");

        const loras = docMake("div", "mc-plus-loras");
        const addRow = (item) => {
            const row = docMake("div", "mc-plus-lora");
            const loraName = docMake("input", "mc-plus-input mc-plus-lora-name");
            loraName.type = "text";
            loraName.value = String((item && item.name) || "");
            loraName.placeholder = "LoRA name, as its tag writes it";
            loraName.setAttribute("aria-label", "LoRA name");
            const weight = docMake("input", "mc-plus-number mc-plus-lora-weight");
            weight.type = "number";
            weight.step = "0.05";
            weight.min = "-10";
            weight.max = "10";
            weight.value = String(item && item.weight !== undefined ? item.weight : 1);
            weight.setAttribute("aria-label", "Weight");
            const drop = docButton("mc-plus-lora-drop", "Remove", "Take this LoRA out");
            drop.addEventListener("click", () => {
                row.parentNode.removeChild(row);
                touched();
            });
            row.appendChild(loraName);
            row.appendChild(weight);
            row.appendChild(drop);
            loras.insertBefore(row, addLora);
        };
        const addLora = docButton("mc-plus-lora-add", "Add a LoRA");
        loras.appendChild(addLora);
        addLora.addEventListener("click", () => {
            addRow(null);
            touched();
        });
        (model.loras || []).forEach((item) => addRow(item));
        field("LoRAs", loras);

        const settings = settingsBlock(options && options.retake);
        settings.draw(model.sheet, model.editable, model.target);
        field("Settings", settings.node, "Tick what the model may change when you ask it to, as \"use 40 "
            + "steps\"; everything else runs as the snapshot has it.", "div");

        const guides = model.guides || model.default_guides || {};
        const guide = docMake("textarea", "mc-plus-text mc-plus-guide");
        guide.rows = 8;
        guide.value = String(model.guide !== undefined && model.guide !== null ? model.guide
            : guides[kind.value] || "");
        const reset = docButton("mc-plus-guide-reset", "Default guide",
                                "Put back the guide a macro of this model and kind starts with");
        reset.addEventListener("click", () => {
            guide.value = guides[kind.value] || "";
            touched();
        });
        const guideWrap = docMake("div", "mc-plus-guide-wrap");
        guideWrap.appendChild(guide);
        guideWrap.appendChild(reset);
        // A new macro's guide follows its kind until it is changed by hand.
        let guideTouched = model.guide !== undefined && model.guide !== null;
        guide.addEventListener("input", () => { guideTouched = true; });
        kind.addEventListener("change", () => {
            if (!guideTouched && guides[kind.value]) guide.value = guides[kind.value];
        });
        field("How to prompt it", guideWrap, "Sent to the model only with a request that uses this macro.");

        const read = () => {
            const items = [];
            Array.prototype.forEach.call(loras.querySelectorAll(".mc-plus-lora"), (row) => {
                const loraName = row.querySelector(".mc-plus-lora-name").value.trim();
                const weight = Number(row.querySelector(".mc-plus-lora-weight").value);
                if (loraName) items.push({name: loraName, weight: isFinite(weight) ? weight : 1});
            });
            return {
                name: name.value.trim().replace(/^@/, "").toLowerCase(),
                label: label.value.trim(),
                kind: kind.value,
                prompt: {mode: fixed.checked ? "fixed" : "model", text: fixedText.value},
                size: sized.checked ? {width: Number(width.value), height: Number(height.value),
                                       mode: byPicture.checked && !byPicture.disabled ? "picture" : "fixed"} : null,
                loras: items,
                editable: settings.read(),
                guide: guide.value,
            };
        };
        return {node: form, read, dirty: () => changed, focus: () => name.focus(),
                setSettings: (sheet, editable) => settings.draw(sheet, editable, model.target)};
    }

    /** Where a Forge tab's capture is not on the page, said as the page can be put right. */
    function notOnPage(label) {
        return new Error("Conversation+'s capture of " + label + " is not on this page. It comes with "
            + "LLM Studio's tab, which has to be shown; if it is, restart Forge. If it still says so, "
            + "the log says why.");
    }

    /** WanGP's model, in Mini Paint's four strings, or null. The server holds each short. */
    function modelOf(raw) {
        if (!raw || typeof raw !== "object" || typeof raw.type !== "string" || !raw.type) return null;
        const model = {};
        for (const key of ["type", "label", "family", "architecture"]) model[key] = String(raw[key] || "");
        return model;
    }

    /** The model WanGP's page is on, as a WanGP snapshot is asked for it: Mini Paint's
     *  tab asks the page (its ``capabilities()``, one bounded question, the one its
     *  Clipboard asks before every press), else what the tab last heard, else null --
     *  and the server then asks WanGP itself. Until 2026-12-09 no model was sent, and
     *  a WanGP sitting idle on LTX 2.3 Distilled was refused as "WanGP has not said
     *  which model it is on yet". Never rejects. */
    function wangpModel(wangp) {
        const heard = () => {
            try {
                const state = wangp && typeof wangp.state === "function" ? wangp.state() : null;
                return modelOf(state && state.model);
            } catch (error) {
                return null;
            }
        };
        if (!wangp || typeof wangp.capabilities !== "function") return Promise.resolve(heard());
        let asked;
        try {
            asked = wangp.capabilities();
        } catch (error) {
            return Promise.resolve(heard());
        }
        return within(asked, MODEL_MS, null).then((answer) => (answer && modelOf(answer.model)) || heard());
    }

    /** What a WanGP snapshot sends: WanGP's form saved first, so the settings read are
     *  the ones on screen, then the model its page is on. */
    function wangpAsked(extra) {
        const wangp = window.minipaintWanGP;
        const saved = wangp && typeof wangp.saveForSend === "function"
            ? within(wangp.saveForSend("snapshot as macro"), SAVE_FORM_MS, null) : Promise.resolve(null);
        return saved.then(() => wangpModel(wangp)).then((model) => api("/snapshot", {
            json: Object.assign({source: "wangp"}, extra || {}, model ? {model} : {}), deadline: SNAPSHOT_MS}));
    }

    /** Take a macro's snapshot again, from its own tab as it is set now: its settings
     *  and their sheet are replaced, the rest of it kept. Answers the macro. */
    function retakeSnapshot(macro) {
        const source = String(macro.target || "");
        const label = SOURCE_LABELS[source];
        if (!label) return Promise.reject(new Error("That macro's tab is not one a snapshot is taken of."));
        let asked;
        if (source === "wangp") {
            asked = wangpAsked({macro: macro.id});
        } else {
            const token = captureForge(source);
            asked = token ? api("/snapshot", {json: {source, token, macro: macro.id}, deadline: SNAPSHOT_MS})
                : Promise.reject(notOnPage(label));
        }
        return asked.then((answer) => (answer && answer.macro) || null);
    }

    /** Edit one macro, on a sheet over the list. */
    function editMacro(macro, after) {
        const sheets = sheetApi();
        if (!sheets) return null;
        const label = SOURCE_LABELS[macro.target] || macro.target_label || "its tab";
        const retake = () => retakeSnapshot(macro).then((changed) => {
            if (sheet.closed || !changed) return null;
            form.setSettings(changed.sheet, changed.editable);
            sheet.say("@" + macro.name + "'s settings were taken again from " + label + " as it is now.");
            return loadCatalog(true).then(() => {
                if (typeof after === "function") after();
                return changed;
            });
        }).catch((error) => {
            if (!sheet.closed) sheet.say(failure(error, "The snapshot could not be taken again."), "warn");
            return null;
        });
        const form = macroForm(macro, [macro.family_label, macro.target_label + (macro.stitch ? " with ImageStitch" : "")]
            .filter(Boolean), {retake});
        let saving = false;
        const save = () => {
            if (saving) return Promise.resolve(false);
            saving = true;
            const body = form.read();
            return api("/macros/" + encodeURIComponent(macro.id), {json: body}).then(() => {
                saving = false;
                sheet.close("done");
                return loadCatalog(true).then(() => {
                    if (typeof after === "function") after();
                    return true;
                });
            }).catch((error) => {
                saving = false;
                sheet.say(failure(error, "It could not be saved."), "warn");
                return false;
            });
        };
        const sheet = sheets.open({
            name: "plus-macro", title: "@" + macro.name, subtitle: "Edit the macro", kind: "plus",
            submit: save,
            request: (reason) => {
                if (!form.dirty()) return sheet.close(reason);
                sheet.ask("Save your changes to @" + macro.name + "?").then((answer) => {
                    if (answer === "save") save();
                    else if (answer === "discard") sheet.close(reason);
                });
                return false;
            },
        });
        sheet.body.appendChild(form.node);
        const cancel = docButton("mc-plus-cancel", "Cancel");
        cancel.addEventListener("click", () => sheet.request("cancel"));
        const saveButton = docButton("mc-sheet-save", "Save");
        saveButton.addEventListener("click", save);
        sheet.start.appendChild(cancel);
        sheet.end.appendChild(saveButton);
        return sheet;
    }

    // -- Snapshot as macro ------------------------------------------------------------------- //

    /** The ⋯ menu's entry on Txt2Img, Img2Img and WanGP. */
    function menuItems(shell, workspace) {
        const source = WORKSPACES[String(workspace || "")];
        if (!source || !shell) return [];
        const item = docButton("forge-assistant-menu-item", "Snapshot as macro");
        item.setAttribute("role", "menuitem");
        item.title = "Keep " + SOURCE_LABELS[source] + "'s settings as a macro Conversation+ can run";
        item.appendChild(docMake("span", "forge-assistant-menu-sub", "Conversation+ · "
            + SOURCE_LABELS[source] + " as it is now"));
        item.addEventListener("click", () => {
            if (typeof shell.closeMenu === "function") shell.closeMenu();
            snapshot(source);
        });
        const items = [];
        if (typeof shell.groupLabel === "function") items.push(shell.groupLabel("Macros"));
        items.push(item);
        return items;
    }

    /** The ⋯ menu's Chat group: Conversation+ on or off for the thread the panel is
     *  on -- naming a macro turns it on by itself, and this is how it is turned
     *  off again. Null while the panel is on no thread. */
    function threadItem(shell) {
        const store = theStore();
        const view = store && typeof store.snapshot === "function" ? store.snapshot() : null;
        const selection = (view && view.selection) || {};
        if (!shell || !view || !view.conversation || !selection.character || !selection.thread) return null;
        const on = plusOn(view);
        const item = docButton("forge-assistant-menu-item forge-assistant-plus-switch", "Conversation+");
        item.setAttribute("role", "menuitemcheckbox");
        item.setAttribute("aria-checked", String(on));
        item.title = on ? "Stop the model making pictures and videos in this thread"
            : "Let the model make pictures and videos in this thread with your macros";
        item.addEventListener("click", () => {
            if (typeof shell.closeMenu === "function") shell.closeMenu();
            setThreadPlus({character: selection.character, thread: selection.thread}, !on, shell);
        });
        return item;
    }

    /** A thread's switch, set from outside the room: saved, the conversation read
     *  again, and said on the panel's line. */
    function setThreadPlus(selection, on, shell) {
        const say = (words, kind) => {
            if (shell && typeof shell.tell === "function") shell.tell(words, kind);
            else logged(words, kind);
        };
        return api("/thread", {json: {character: selection.character, thread: selection.thread, on: !!on}})
            .then(() => {
                const store = theStore();
                return Promise.resolve(store && typeof store.refresh === "function" ? store.refresh() : null)
                    .catch(() => null).then(() => {
                        say(on ? "Conversation+ is on for this thread." : "Conversation+ is off for this thread.",
                            "info");
                        return true;
                    });
            }).catch((error) => {
                say(failure(error, "That could not be changed."), "warn");
                return false;
            });
    }

    function fieldOf(id) {
        const app = typeof gradioApp === "function" ? gradioApp() : document;
        const holder = (app && typeof app.querySelector === "function" ? app : document).querySelector("#" + id)
            || document.getElementById(id);
        if (!holder) return null;
        if (holder.tagName === "TEXTAREA" || holder.tagName === "INPUT") return holder;
        return holder.querySelector("textarea, input");
    }

    function pressable(id) {
        const app = typeof gradioApp === "function" ? gradioApp() : document;
        const holder = (app && typeof app.querySelector === "function" ? app : document).querySelector("#" + id)
            || document.getElementById(id);
        if (!holder) return null;
        return holder.tagName === "BUTTON" ? holder : holder.querySelector("button");
    }

    /** Forge's tab, as Generate would be handed it: a token written into the hidden
     *  box and the tab's capture button pressed, which sends the token and every
     *  value Generate is bound to; the server waits for them under the token. */
    function captureForge(tab) {
        const box = fieldOf("mc-plus-capture-token");
        const press = pressable("mc-plus-capture-" + tab);
        if (!box || !press) return null;
        const token = hex(16);
        box.value = token;
        if (typeof updateInput === "function") updateInput(box);
        else box.dispatchEvent(new Event("input", {bubbles: true}));
        window.setTimeout(() => press.click(), 30);
        return token;
    }

    /** Take a tab's settings and open the form to name and save them. */
    function snapshot(source) {
        const sheets = sheetApi();
        const label = SOURCE_LABELS[source];
        if (!label) return Promise.resolve(null);
        if (!sheets) {
            logged("The pop-over did not load, so no snapshot could be taken. Reload the page.", "warn");
            return Promise.resolve(null);
        }
        const sheet = sheets.open({name: "plus-snapshot", title: "Snapshot as macro", subtitle: label, kind: "plus"});
        const waiting = docMake("p", "mc-plus-note", "Reading " + label + "'s settings…");
        sheet.body.appendChild(waiting);
        const cancel = docButton("mc-plus-cancel", "Cancel");
        cancel.addEventListener("click", () => sheet.request("cancel"));
        sheet.start.appendChild(cancel);
        let asked;
        if (source === "wangp") {
            asked = wangpAsked();
        } else {
            const token = captureForge(source);
            asked = token ? api("/snapshot", {json: {source, token}, deadline: SNAPSHOT_MS})
                : Promise.reject(notOnPage(label));
        }
        return asked.then((found) => {
            if (sheet.closed) return null;
            if (sheet.body.contains(waiting)) sheet.body.removeChild(waiting);
            return saveSnapshot(sheet, found);
        }).catch((error) => {
            if (sheet.closed) return null;
            waiting.textContent = "";
            sheet.say(failure(error, "The snapshot could not be taken."), "warn");
            return null;
        });
    }

    function saveSnapshot(sheet, found) {
        const facts = [found.model_label, found.family_label,
                       found.target_label + (found.stitch ? " with ImageStitch: an edit" : "")].filter(Boolean);
        const form = macroForm({name: found.name, label: "", kinds: found.kinds, kind: found.kind,
                                prompt: {mode: "model", text: found.prompt || ""}, size: found.size
                                    ? {width: found.size.width, height: found.size.height, mode: "fixed"} : null,
                                loras: found.loras || [], guides: found.guides || {},
                                sheet: found.sheet || [], editable: found.editable || [],
                                target: found.target}, facts);
        sheet.body.appendChild(form.node);
        let saving = false;
        const save = () => {
            if (saving) return Promise.resolve(false);
            saving = true;
            const body = Object.assign({preview: found.preview}, form.read());
            return api("/macros", {json: body}).then((answer) => {
                saving = false;
                const made = answer && answer.macro;
                sheet.close("done");
                return loadCatalog(true).then(() => {
                    if (manager && !manager.closed && typeof manager.redraw === "function") manager.redraw();
                    const shell = NS.shell;
                    if (made && shell && typeof shell.tell === "function") {
                        shell.tell("@" + made.name + " is saved. Name it in a message and it runs; in a "
                            + "Conversation+ thread the model may choose it too.", "info");
                    }
                    return made;
                });
            }).catch((error) => {
                saving = false;
                sheet.say(failure(error, "It could not be saved."), "warn");
                return null;
            });
        };
        sheet.spec.submit = save;
        sheet.spec.request = (reason) => {
            if (reason === "done") return sheet.close(reason);
            sheet.ask("Leave without saving this snapshot?", {keep: "Keep editing", discard: "Leave",
                                                              save: "Save"}).then((answer) => {
                if (answer === "save") save();
                else if (answer === "discard") sheet.close(reason);
            });
            return false;
        };
        const saveButton = docButton("mc-sheet-save", "Save macro");
        saveButton.addEventListener("click", save);
        sheet.end.appendChild(saveButton);
        window.setTimeout(() => {
            try {
                form.focus();
            } catch (error) { /* fine */ }
        }, 0);
        return found;
    }

    // -- the room, wherever LLM Studio drew it ------------------------------------------------- //

    let plus = null;

    function current() {
        return plus;
    }

    /** Open the room once it is on the page, and again if Gradio drew it anew. */
    function look() {
        const room = document.getElementById(ROOM_ID)
            || (typeof gradioApp === "function" && gradioApp() && typeof gradioApp().querySelector === "function"
                ? gradioApp().querySelector("#" + ROOM_ID) : null);
        if (!room) {
            if (plus && plus.room && plus.room.isConnected === false) plus.close();
            return false;
        }
        if (plus && plus.room === room && plus.root) return true;
        const Plus = plusClass();
        if (!Plus) return false;
        if (!plus) plus = new Plus(null);
        try {
            return plus.open(room);
        } catch (error) {
            console.error("Conversation+: its conversation could not be drawn", error);
            return false;
        }
    }

    function boot() {
        look();
    }

    if (typeof onUiLoaded === "function") onUiLoaded(boot);
    else if (document.readyState !== "loading") window.setTimeout(boot, 0);
    else document.addEventListener("DOMContentLoaded", boot);
    if (typeof onAfterUiUpdate === "function") {
        onAfterUiUpdate(() => {
            const room = document.getElementById(ROOM_ID);
            if (room && (!plus || plus.room !== room)) look();
        });
    }

    NS.plus = {
        menuItems,
        threadItem,
        snapshot,
        openManager,
        current,
        look,
        Cards,
        CARD_STYLE,
        shownText,
        promptText,
        wordsOf,
        promptOf,
        plusOn,
        showsMacros,
        callNames,
        atQuery,
        atMatches,
        referencesOf,
        catalog,
        loadCatalog,
        macroNamed,
        ROOM_ID,
    };
})();
