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
 *                                          videos, the newest at the bottom, as
 *                                          rows or a grid; each one chosen puts
 *                                          its name there, several in one go;
 *                                          `quiet()` true keeps it shut: the
 *                                          words are only words there (Learn's
 *                                          conversation, mc_plus_learn.py)
 *   window.mcMedia.query(value, caret)     the @media word before the caret
 *   window.mcMedia.named(text)             the pictures and videos text names
 *   window.mcMedia.sawFold(doc, saw, opts) "What <character> saw", folded, with
 *                                          Edit and Delete
 *   window.mcMedia.editDescription(id, o)  the description on the pop-over
 *   window.mcMedia.deleteDescription(id)   deleted: watched again next time
 *   window.mcMedia.notesLibrary({character})  every picture note, to read, edit or
 *                                          delete (mc_llm_picture_notes)
 *   window.mcMedia.spatialView(entry, o)   a note's pose, depth and 3D skeleton:
 *                                          candidates, Make active, retries
 *                                          (mc_spatial_api, docs/30 §11)
 *   window.mcMedia.library({character})    every description, to read, edit or
 *                                          delete (mc_sheet.js)
 *
 * `whose()` answers `{character, thread}` -- the thread is enough, the server
 * finds its character. A name sent with a message attaches the picture or video
 * it names (mc_llm_media.py): `@image.3`, `@video.2`, and `@video.2.again` to
 * have a video watched again over what was written down about it. `@image.3.info`
 * and `@video.2.info` send its settings instead, the picture or video itself not
 * (mc_plus_objects.py): each row's Info button.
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
    // The list as rows, or as a grid of pictures with a scrubber down its side,
    // as this browser last chose.
    const VIEW_KEY = "mc-media:view";
    const LIST = "list";
    const GRID = "grid";
    const VIEWS = [
        {name: LIST, label: "List", title: "Show them as a list, with what each one is"},
        {name: GRID, label: "Grid", title: "Show them as pictures, with a scrubber down the side"},
    ];
    // The scrubber's least handle: a target, not a sliver (Mini Paint NEO's Clipboard's).
    const SCRUB_MIN_HANDLE = 32;

    /** The word being typed: `@media`, `@image` or `@video`, and the start of a
     *  number after it -- after a space, a bracket or a quote, or at the start. */
    const WORD = /(^|[\s(\[{"'“‘])@(media|image|video)(?:\.(\d{0,4}))?$/i;

    /** A picture or video named in a message, as the server reads one
     *  (mc_llm_media.REFERENCE and INFO_REFERENCE): `@image.3`, `@video.2`,
     *  `@video.2.again`, and `@image.3.info` for its settings alone, not inside a
     *  word or an address. */
    const NAMED = /(^|[^\w@.\/-])@(image|video)\.(\d{1,4})(\.again|\.info(?![\w-]))?(?!\w)/i;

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
     *  and a number begun after the dot -- the newest few, newest first, as the
     *  server sends them (the list draws them the other way up). */
    function matching(items, found) {
        if (!found) return [];
        const all = (items || []).filter((item) => {
            if (found.word === "image" && item.kind !== "image") return false;
            if (found.word === "video" && item.kind !== "video") return false;
            return !found.number || String(item.number).indexOf(found.number) === 0;
        });
        // The newest, and every one this thread's messages used lately however old.
        const kept = all.slice(0, ROWS_MOST);
        all.slice(ROWS_MOST).forEach((item) => {
            if (Number(item.rank) > 0) kept.push(item);
        });
        return kept;
    }

    /** `rows` (oldest first) with those this thread's last messages used moved to the
     *  end, the most used last: nearest the box, where the list opens (mc_plus_history;
     *  2026-12-15: "If I have @i, It should pull whichever image in that thread I've
     *  been using the most"). The rest keep their order. */
    function nearest(rows) {
        const plain = rows.filter((item) => !(Number(item.rank) > 0));
        const used = rows.map((item, at) => ({item, at})).filter((one) => Number(one.item.rank) > 0)
            .sort((one, other) => (Number(one.item.rank) - Number(other.item.rank)) || (one.at - other.at))
            .map((one) => one.item);
        return plain.concat(used);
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
    //
    // Oldest at the top and the newest at the bottom, next to the box, opened on
    // the newest; drawn as rows, or as a grid of pictures with Mini Paint NEO's
    // Clipboard's scrubber down its right side, as this browser last chose
    // (2026-12-10: "its should be newest on bottom, oldest on top. Also option to
    // not only list view, but gallery thumbs with scrubber style we talk
    // about."); and several chosen in one go -- each one chosen goes into the
    // box and is marked, and a second press takes it back out ("I can upload
    // multiple by attach, or @image to select from gallery").

    const STYLE = [
        "." + CLASS + "-list { position: absolute; left: 0; right: 0; bottom: 100%; z-index: 30;",
        "  display: flex; flex-direction: column; max-height: min(50vh, 22em); overflow: hidden;",
        "  margin: 0 0 4px; padding: 0; border-radius: 10px;",
        "  border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: var(--background-fill-primary, Canvas); color: var(--body-text-color, CanvasText);",
        "  box-shadow: 0 6px 24px rgba(0,0,0,.28); font-size: 14px; box-sizing: border-box; }",
        "." + CLASS + "-list[data-view=\"grid\"] { max-height: min(60vh, 28em); }",
        "." + CLASS + "-list[hidden] { display: none; }",
        "." + CLASS + "-list." + CLASS + "-fixed { position: fixed; right: auto; bottom: auto;",
        "  z-index: 1050; margin: 0; }",
        // The head: List or Grid.
        "." + CLASS + "-head { flex: 0 0 auto; display: flex; justify-content: flex-end; padding: 4px 6px 0; }",
        "." + CLASS + "-head[hidden] { display: none; }",
        "." + CLASS + "-views { display: inline-flex; gap: 2px; padding: 2px; border-radius: 8px;",
        "  background: var(--background-fill-secondary, rgba(127,127,127,.15)); }",
        "." + CLASS + "-view { font: inherit; font-size: 12px; line-height: 1.2; margin: 0; padding: 3px 10px;",
        "  min-width: 0; min-height: 0; border: 0; border-radius: 6px; background: transparent;",
        "  color: inherit; opacity: .7; cursor: pointer; }",
        "." + CLASS + "-view[aria-pressed=\"true\"] { opacity: 1; font-weight: 600;",
        "  background: var(--background-fill-primary, Canvas);",
        "  box-shadow: 0 0 0 1px var(--border-color-primary, rgba(127,127,127,.35)); }",
        // What scrolls -- the rows, or the grid with the scrubber over its right edge.
        "." + CLASS + "-body { position: relative; flex: 1 1 auto; min-height: 0; display: flex;",
        "  flex-direction: column; }",
        "." + CLASS + "-scroll { position: relative; flex: 1 1 auto; min-height: 0; overflow-y: auto;",
        "  overscroll-behavior: contain; padding: 4px; box-sizing: border-box; }",
        "." + CLASS + "-row { display: flex; align-items: center; gap: 10px; padding: 4px 6px;",
        "  border-radius: 8px; cursor: pointer; min-height: 44px; box-sizing: border-box; }",
        // The row the keys are on.
        "." + CLASS + "-row." + CLASS + "-active { background: var(--background-fill-secondary,",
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
        "." + CLASS + "-again, ." + CLASS + "-info { flex: 0 0 auto; font: inherit; font-size: 12px; padding: 4px 8px;",
        "  border-radius: 6px; border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: transparent; color: inherit; cursor: pointer; min-width: 0; }",
        // Its settings named: the Info button in the accent.
        "." + CLASS + "-info[aria-pressed=\"true\"] { color: var(--color-accent, inherit);",
        "  border-color: var(--color-accent, currentColor); }",
        // Added to the message: a tick, and its name in the accent.
        "." + CLASS + "-check { display: none; flex: 0 0 auto; font-weight: 700; line-height: 1;",
        "  color: var(--color-accent, currentColor); }",
        "." + CLASS + "-row[aria-selected=\"true\"] ." + CLASS + "-check { display: inline-flex;",
        "  align-items: center; justify-content: center; }",
        "." + CLASS + "-row[aria-selected=\"true\"] ." + CLASS + "-name { color: var(--color-accent, inherit); }",
        // The grid: as many columns as fit, each picture with its name under it.
        // Its rows as tall as their pictures: an `auto` row shares a grid's height.
        "." + CLASS + "-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr));",
        "  grid-auto-rows: max-content; gap: 6px; align-content: start; padding: 6px 20px 6px 6px;",
        "  scrollbar-width: none; }",
        "." + CLASS + "-grid::-webkit-scrollbar { display: none; width: 0; height: 0; }",
        "." + CLASS + "-grid ." + CLASS + "-row { position: relative; flex-direction: column;",
        "  align-items: stretch; gap: 3px; padding: 3px; min-height: 0; min-width: 0; }",
        "." + CLASS + "-grid ." + CLASS + "-thumb { display: block; width: 100%; height: auto;",
        "  aspect-ratio: 1 / 1; object-fit: contain; }",
        "." + CLASS + "-grid ." + CLASS + "-thumb-video { width: 100%; }",
        "." + CLASS + "-grid ." + CLASS + "-thumb-none { font-size: 26px; }",
        "." + CLASS + "-grid ." + CLASS + "-thumb-play { right: 5px; bottom: 5px; font-size: 12px; }",
        "." + CLASS + "-grid ." + CLASS + "-words { align-items: center; }",
        "." + CLASS + "-grid ." + CLASS + "-name { max-width: 100%; font-size: 12px; overflow: hidden;",
        "  white-space: nowrap; text-overflow: ellipsis; }",
        "." + CLASS + "-grid ." + CLASS + "-detail { display: none; }",
        "." + CLASS + "-grid ." + CLASS + "-again { position: absolute; top: 6px; left: 6px; padding: 2px 6px;",
        "  font-size: 11px; color: #fff; background: rgba(0,0,0,.6); border-color: rgba(255,255,255,.35); }",
        "." + CLASS + "-grid ." + CLASS + "-info { position: absolute; bottom: 26px; left: 6px; padding: 2px 6px;",
        "  font-size: 11px; color: #fff; background: rgba(0,0,0,.6); border-color: rgba(255,255,255,.35); }",
        "." + CLASS + "-grid ." + CLASS + "-check { position: absolute; top: 6px; right: 6px; width: 20px;",
        "  height: 20px; border-radius: 50%; font-size: 12px; color: #fff;",
        "  background: var(--color-accent, #2563eb); box-shadow: 0 0 0 2px rgba(0,0,0,.35); }",
        "." + CLASS + "-grid ." + CLASS + "-row[aria-selected=\"true\"] ." + CLASS + "-thumb {",
        "  box-shadow: 0 0 0 2px var(--color-accent, currentColor); }",
        "." + CLASS + "-grid ." + CLASS + "-note { grid-column: 1 / -1; }",
        // The scrubber, Mini Paint NEO's Clipboard's: a hairline rail, a handle as
        // tall as the share of the grid in view, and while it is held a label
        // beside the handle saying which pictures are in view.
        "." + CLASS + "-scrubber { position: absolute; top: 4px; bottom: 4px; right: 2px; width: 14px;",
        "  z-index: 2; touch-action: none; cursor: pointer; -webkit-user-select: none; user-select: none; }",
        "." + CLASS + "-scrubber[hidden] { display: none; }",
        "." + CLASS + "-scrub-rail { position: absolute; top: 0; bottom: 0; right: 6px; width: 2px;",
        "  border-radius: 1px; background: var(--border-color-primary, rgba(127,127,127,.35));",
        "  opacity: .7; pointer-events: none; }",
        "." + CLASS + "-scrub-handle { position: absolute; top: 0; right: 4px; width: 6px; height: "
            + SCRUB_MIN_HANDLE + "px;",
        "  border-radius: 3px; background: var(--body-text-color-subdued, rgba(127,127,127,.8));",
        "  opacity: .75; pointer-events: none; transition: width .12s ease, right .12s ease, opacity .12s ease; }",
        "." + CLASS + "-scrubber:hover ." + CLASS + "-scrub-handle, ." + CLASS + "-scrubbing ."
            + CLASS + "-scrub-handle {",
        "  right: 2px; width: 10px; opacity: 1; background: var(--color-accent, rgba(127,127,127,.9)); }",
        "." + CLASS + "-scrub-label { position: absolute; right: 18px; top: 0; padding: 3px 8px;",
        "  white-space: nowrap; font-size: 12px; line-height: 1.35; font-variant-numeric: tabular-nums;",
        "  pointer-events: none; border-radius: 6px;",
        "  border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: var(--background-fill-primary, Canvas); color: var(--body-text-color, CanvasText);",
        "  box-shadow: 0 2px 8px rgba(0,0,0,.25); }",
        "." + CLASS + "-scrub-label[hidden] { display: none; }",
        "@media (prefers-reduced-motion: reduce) { ." + CLASS + "-scrub-handle { transition: none; } }",
        "." + CLASS + "-note, ." + CLASS + "-foot { padding: 6px 8px; opacity: .8; font-size: 13px; }",
        "." + CLASS + "-foot { flex: 0 0 auto; padding: 0 4px; }",
        "." + CLASS + "-foot[hidden] { display: none; }",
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

    // What this page chose, whatever the browser's storage did with it: a browser
    // that keeps nothing (a private window, a full quota) still shows the view
    // chosen for as long as the page is open.
    let viewChosen = "";

    /** The view this browser keeps: the list, or the grid. */
    function viewOf() {
        if (viewChosen) return viewChosen;
        try {
            const found = window.localStorage.getItem(VIEW_KEY);
            if (found === LIST || found === GRID) return found;
        } catch (error) { /* a browser that keeps nothing */ }
        return LIST;
    }

    function keepView(view) {
        viewChosen = view === GRID ? GRID : LIST;
        try {
            window.localStorage.setItem(VIEW_KEY, viewChosen);
        } catch (error) { /* this page keeps it */ }
    }

    /** Every picture and video `text` names, as the server reads a name
     *  (mc_llm_media.REFERENCE): `[{name, again, info, start, end}]` -- `info` for
     *  `@image.3.info`, which sends its settings and not the picture. */
    function named(text) {
        const value = String(text || "");
        const pattern = new RegExp(NAMED.source, "gi");
        const found = [];
        let match = pattern.exec(value);
        while (match) {
            const tail = String(match[4] || "").toLowerCase();
            found.push({name: match[2].toLowerCase() + "." + Number(match[3]),
                        again: tail === ".again", info: tail === ".info",
                        start: match.index + match[1].length, end: match.index + match[0].length});
            match = pattern.exec(value);
        }
        return found;
    }

    function sameItems(one, other) {
        return one.length === other.length && one.every((item, at) => item.name === other[at].name);
    }

    /** What the rows are drawn from: drawn again only when it changes. */
    function drawKey(view, word, rows, note) {
        return JSON.stringify([view, word, note || "", rows.map((item) => [
            item.name, item.kind, item.thumb || "", detail(item), !!item.described])]);
    }

    /** The list under one box. See the file's comment. */
    function List(box, options) {
        this.box = box;
        this.options = options || {};
        this.doc = box.ownerDocument || document;
        this.node = null;
        this.head = null;
        this.scroller = null;
        this.bar = null;
        this.foot = null;
        this.found = null;
        // Oldest first, as they are drawn.
        this.rows = [];
        this.note = "";
        // The row the keys are on.
        this.index = 0;
        this.drawn = "";
        // The box as the list's last choice left it: while it is so, the list
        // stays open over it, though the word it was opened for has gone.
        this.held = null;
        // The scrubber while it is held.
        this.scrub = null;
        // A key the list took, whose keyup is not the box's.
        this.taken = "";
        this.asked = 0;
        this.listeners = [];
        this.watching = false;
    }

    List.prototype.on = function (target, type, handler, settings) {
        target.addEventListener(type, handler, settings);
        this.listeners.push(() => target.removeEventListener(type, handler, settings));
    };

    /** Whether the box's words are only words just now (`attach`'s `quiet`). */
    List.prototype.quiet = function () {
        try {
            return typeof this.options.quiet === "function" && !!this.options.quiet();
        } catch (error) {
            return false;
        }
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
     *  block) -- on the page's body, or in `holder` (a modal dialog, which has the rest of
     *  the page out of reach), placed over the box by its rect. */
    List.prototype.holder = function () {
        const given = typeof this.options.holder === "function" ? this.options.holder() : null;
        if (given) return given;
        return this.options.fixed ? this.doc.body || this.doc.documentElement : this.box.parentNode;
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
        // The grid takes a little more of the window than the rows: its pictures are larger.
        const share = this.grid() ? 0.6 : 0.5;
        this.node.style.maxHeight = Math.min(room, view.innerHeight * share) + "px";
        this.node.style.top = Math.max(rect.top - 4 - Math.min(this.node.offsetHeight, room), 4) + "px";
    };

    List.prototype.wire = function () {
        const box = this.box;
        this.on(box, "input", () => this.update());
        this.on(box, "click", () => this.update());
        this.on(box, "keyup", (event) => {
            // A key the list took moved nothing in the box.
            if (this.taken && this.taken === event.key) {
                this.taken = "";
                return;
            }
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
        const doc = this.doc;
        const node = make(doc, "div", CLASS + "-list" + (this.options.fixed ? " " + CLASS + "-fixed" : ""));
        node.hidden = true;
        const head = make(doc, "div", CLASS + "-head");
        const views = make(doc, "div", CLASS + "-views");
        views.setAttribute("role", "group");
        views.setAttribute("aria-label", "Show them as");
        VIEWS.forEach((view) => {
            const button = make(doc, "button", CLASS + "-view", view.label);
            button.type = "button";
            button.title = view.title;
            button.setAttribute("data-show", view.name);
            button.setAttribute("aria-pressed", "false");
            views.appendChild(button);
        });
        head.appendChild(views);
        const body = make(doc, "div", CLASS + "-body");
        const scroller = make(doc, "div", CLASS + "-scroll");
        scroller.setAttribute("role", "listbox");
        scroller.setAttribute("aria-multiselectable", "true");
        scroller.setAttribute("aria-label", "Pictures and videos of this conversation");
        scroller.addEventListener("scroll", () => this.drawScrubber(), {passive: true});
        body.appendChild(scroller);
        const bar = this.scrubber();
        body.appendChild(bar);
        const foot = make(doc, "div", CLASS + "-foot");
        foot.hidden = true;
        node.appendChild(head);
        node.appendChild(body);
        node.appendChild(foot);
        // A press in the list keeps the keyboard in the box.
        node.addEventListener("pointerdown", (event) => event.preventDefault());
        node.addEventListener("mousedown", (event) => event.preventDefault());
        node.addEventListener("click", (event) => this.pressed(event));
        if (!this.options.fixed) {
            try {
                const view = (holder.ownerDocument && holder.ownerDocument.defaultView) || window;
                if (view.getComputedStyle(holder).position === "static") holder.style.position = "relative";
            } catch (error) { /* fine */ }
        }
        if (!this.watching) {
            // Once for the box, whichever node draws its list.
            this.watching = true;
            const view = this.doc.defaultView || window;
            this.on(view, "resize", () => {
                this.place();
                this.drawScrubber();
            });
            if (this.options.fixed) this.on(view, "scroll", () => this.place(), true);
        }
        holder.appendChild(node);
        Object.assign(this, {node, head, scroller, bar, foot});
        this.drawn = "";
        return node;
    };

    List.prototype.update = function () {
        if (this.quiet()) {
            this.close();
            return;
        }
        const value = String(this.box.value || "");
        const caret = caretOf(this.box);
        if (this.held) {
            // As the list's last choice left the box -- its own input event, a
            // click that moved nothing -- the list stays as it is.
            if (this.isOpen() && this.held.value === value && this.held.caret === caret) {
                this.mark();
                return;
            }
            // Typed into, or the caret moved: the choosing is over, and the list
            // follows the word under the caret again.
            this.held = null;
        }
        const found = query(value, caret);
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
            // The server's order is newest first; drawn oldest first, the newest
            // at the bottom, next to the box -- under those used most lately.
            const rows = nearest(matching(items, this.found).reverse());
            const none = this.found.word === "video" ? "This conversation has no video yet."
                : this.found.word === "image" ? "This conversation has no picture yet."
                    : "This conversation has no picture or video yet.";
            this.show(rows, rows.length ? "" : (this.found.number ? "None with that number." : none));
        }, (error) => {
            if (asked !== this.asked) return;
            this.show([], (error && error.message) || "The conversation's pictures could not be listed.");
        });
    };

    /** Draw `rows` -- again only when they or the view changed -- opened on the
     *  newest, at the bottom, when they are new. */
    List.prototype.show = function (rows, note) {
        const node = this.make();
        if (!node) return;
        const view = viewOf();
        const fresh = !this.isOpen() || !sameItems(rows, this.rows);
        const key = drawKey(view, this.found ? this.found.word : "", rows, note);
        const redrawn = key !== this.drawn;
        this.rows = rows;
        this.note = note || "";
        this.index = fresh ? Math.max(rows.length - 1, 0) : Math.min(this.index, Math.max(rows.length - 1, 0));
        if (redrawn) {
            this.draw(rows, note, view);
            this.drawn = key;
        }
        node.hidden = false;
        this.place();
        this.mark();
        if (fresh) this.toEnd();
        else if (redrawn) this.reveal();
        this.drawScrubber();
    };

    List.prototype.draw = function (rows, note, view) {
        const doc = this.doc;
        const scroller = this.scroller;
        this.node.setAttribute("data-view", view);
        scroller.className = CLASS + "-scroll " + CLASS + (view === GRID ? "-grid" : "-rows");
        while (scroller.firstChild) scroller.removeChild(scroller.firstChild);
        rows.forEach((item, at) => scroller.appendChild(this.row(item, at, view)));
        if (note) scroller.appendChild(make(doc, "div", CLASS + "-note", note));
        this.head.hidden = !rows.length;
        Array.prototype.forEach.call(this.head.querySelectorAll("[data-show]"), (button) => {
            button.setAttribute("aria-pressed", button.getAttribute("data-show") === view ? "true" : "false");
        });
        const foot = this.foot;
        while (foot.firstChild) foot.removeChild(foot.firstChild);
        // `library: false`: their sheets would open under the dialog the box is in.
        const libraries = this.options.library !== false;
        if (libraries && this.found && this.found.word !== "image") {
            const library = make(doc, "button", CLASS + "-library", "Video descriptions…");
            library.type = "button";
            library.setAttribute("data-library", "");
            foot.appendChild(library);
        }
        if (libraries && this.found && this.found.word !== "video") {
            const notes = make(doc, "button", CLASS + "-library", "Picture notes…");
            notes.type = "button";
            notes.setAttribute("data-library", "notes");
            foot.appendChild(notes);
        }
        foot.hidden = !foot.firstChild;
    };

    List.prototype.row = function (item, at, view) {
        const doc = this.doc;
        const row = make(doc, "div", CLASS + "-row");
        row.setAttribute("role", "option");
        row.setAttribute("data-at", String(at));
        row.setAttribute("aria-selected", "false");
        const said = detail(item);
        // A picture in the grid says what it is when the pointer rests on it.
        if (view === GRID) row.title = ["@" + item.name, said].filter(Boolean).join(" · ");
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
        if (said) words.appendChild(make(doc, "span", CLASS + "-detail", said));
        row.appendChild(words);
        if (item.kind === "video" && item.described) {
            const again = make(doc, "button", CLASS + "-again", view === GRID ? "Again" : "Watch again");
            again.type = "button";
            again.title = "Show the model this video again, and write over what was written down about it";
            again.setAttribute("aria-label", "Watch again");
            again.setAttribute("data-again", "");
            row.appendChild(again);
        }
        // Its settings alone, the picture or video itself not sent: `@image.3.info`.
        const info = make(doc, "button", CLASS + "-info", "Info");
        info.type = "button";
        info.title = item.kind === "video"
            ? "Send the prompt and settings this video was made with, not the video"
            : "Send the prompt and settings this picture was made with, not the picture";
        info.setAttribute("aria-label", "Info: its prompt and settings");
        info.setAttribute("aria-pressed", "false");
        info.setAttribute("data-info", "");
        row.appendChild(info);
        const check = make(doc, "span", CLASS + "-check", "\u2713");
        check.setAttribute("aria-hidden", "true");
        row.appendChild(check);
        return row;
    };

    /** Each row as the box stands: added to the message or not, and the one the
     *  keys are on. */
    List.prototype.mark = function () {
        const scroller = this.scroller;
        if (!scroller) return;
        const names = named(this.box.value);
        const added = new Set(names.filter((one) => !one.info).map((one) => one.name));
        const infos = new Set(names.filter((one) => one.info).map((one) => one.name));
        Array.prototype.forEach.call(scroller.querySelectorAll("." + CLASS + "-row"), (row) => {
            const at = Number(row.getAttribute("data-at"));
            const item = this.rows[at];
            const on = item && added.has(item.name) ? "true" : "false";
            if (row.getAttribute("aria-selected") !== on) row.setAttribute("aria-selected", on);
            const button = row.querySelector("[data-info]");
            const pressed = item && infos.has(item.name) ? "true" : "false";
            if (button && button.getAttribute("aria-pressed") !== pressed) {
                button.setAttribute("aria-pressed", pressed);
            }
            row.classList.toggle(CLASS + "-active", at === this.index);
        });
    };

    /** The row the keys are on brought into the list's view; nothing else moves. */
    List.prototype.reveal = function () {
        const scroller = this.scroller;
        const row = scroller ? scroller.querySelector("." + CLASS + "-row[data-at=\"" + this.index + "\"]") : null;
        if (!row) return;
        const view = scroller.getBoundingClientRect();
        const box = row.getBoundingClientRect();
        if (box.top < view.top) scroller.scrollTop -= Math.ceil(view.top - box.top);
        else if (box.bottom > view.bottom) scroller.scrollTop += Math.ceil(box.bottom - view.bottom);
    };

    /** The list at its end: the newest in view. */
    List.prototype.toEnd = function () {
        if (this.scroller) this.scroller.scrollTop = this.scroller.scrollHeight;
    };

    List.prototype.grid = function () {
        return !!this.node && this.node.getAttribute("data-view") === GRID;
    };

    List.prototype.isOpen = function () {
        return !!(this.node && !this.node.hidden && this.found);
    };

    List.prototype.close = function () {
        this.found = null;
        this.rows = [];
        this.note = "";
        this.index = 0;
        this.held = null;
        this.asked += 1;
        if (this.scrub) this.scrubEnd();
        if (this.node) this.node.hidden = true;
        if (this.scroller) {
            while (this.scroller.firstChild) this.scroller.removeChild(this.scroller.firstChild);
        }
        this.drawn = "";
    };

    /** Where an arrow key takes the keys, or null for any other key: up is
     *  older and down newer; in the grid left and right are one picture, and up
     *  and down a row. */
    List.prototype.target = function (key) {
        const count = this.rows.length;
        const at = this.index;
        if (!this.grid()) {
            if (key === "ArrowUp") return (at - 1 + count) % count;
            if (key === "ArrowDown") return (at + 1) % count;
            return null;
        }
        if (key === "ArrowLeft") return Math.max(at - 1, 0);
        if (key === "ArrowRight") return Math.min(at + 1, count - 1);
        if (key !== "ArrowUp" && key !== "ArrowDown") return null;
        const columns = this.columns();
        if (key === "ArrowUp") return at - columns >= 0 ? at - columns : at;
        if (at + columns < count) return at + columns;
        // The last row is short of this place: its last picture.
        return Math.floor(at / columns) < Math.floor((count - 1) / columns) ? count - 1 : at;
    };

    /** How many pictures a row of the grid holds, as it is laid out. */
    List.prototype.columns = function () {
        const tiles = this.scroller ? this.scroller.querySelectorAll("." + CLASS + "-row") : [];
        if (!tiles.length) return 1;
        const top = tiles[0].getBoundingClientRect().top;
        let count = 0;
        while (count < tiles.length && Math.abs(tiles[count].getBoundingClientRect().top - top) <= 1) count += 1;
        return Math.max(count, 1);
    };

    List.prototype.key = function (event) {
        // Only the key this keydown is for: a keyup lost with the focus is no
        // reason to ignore the next one.
        this.taken = "";
        if (!this.isOpen() || event.isComposing) return;
        const take = () => {
            this.taken = event.key;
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
        const to = this.target(event.key);
        if (to !== null) {
            take();
            if (to !== this.index) {
                this.index = to;
                this.mark();
                this.reveal();
            }
            return;
        }
        const item = this.rows[this.index];
        if (event.key === "Enter" && !event.shiftKey && !event.ctrlKey && !event.metaKey) {
            take();
            // Enter adds the row the keys are on; on one already added, the
            // choosing is done -- so a second Enter never takes a name back out.
            if (item && this.isAdded(item)) this.close();
            else this.add(this.index, false);
        } else if (event.key === "Tab") {
            take();
            if (item && !this.isAdded(item)) this.add(this.index, false);
            this.close();
        }
    };

    List.prototype.pressed = function (event) {
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        const opener = target.closest("[data-library]");
        if (opener) {
            const whose = this.whose();
            this.close();
            (opener.getAttribute("data-library") === "notes" ? notesLibrary : library)(
                {character: whose.character || "", thread: whose.thread || ""});
            return;
        }
        const shown = target.closest("[data-show]");
        if (shown) {
            this.setView(shown.getAttribute("data-show"));
            return;
        }
        const row = target.closest("[data-at]");
        if (!row) return;
        const at = Number(row.getAttribute("data-at"));
        if (target.closest("[data-again]")) {
            this.again(at);
            return;
        }
        if (target.closest("[data-info]")) {
            this.info(at);
            return;
        }
        const item = this.rows[at];
        if (!item) return;
        // A second press on one already added takes it back out.
        if (this.isAdded(item)) this.remove(at);
        else this.add(at, false);
    };

    /** List or Grid, kept by this browser, the rows drawn again where they were. */
    List.prototype.setView = function (view) {
        keepView(view);
        if (this.isOpen()) this.show(this.rows, this.note);
    };

    List.prototype.isAdded = function (item) {
        return named(this.box.value).some((one) => one.name === item.name && !one.info);
    };

    /** Put the chosen name in the box -- in place of the word the list was
     *  opened for, the first time, and after the last one chosen since -- and
     *  keep the list open, that row marked. */
    List.prototype.add = function (at, again) {
        const item = this.rows[at];
        const box = this.box;
        if (!item || !this.found) return;
        const value = String(box.value || "");
        const caret = Math.min(this.held ? this.held.caret : caretOf(box), value.length);
        // In place of the word while it is there -- a name taken back out first
        // leaves it -- and after the last one chosen once it has gone.
        const word = query(value, caret);
        const start = word ? word.start : caret;
        const end = word ? word.end : caret;
        const after = value.slice(end);
        const spaced = /^\s/.test(after);
        const tail = again === "info" ? ".info" : (again ? ".again" : "");
        const name = "@" + item.name + tail + (spaced ? "" : " ");
        this.index = at;
        // After the space that follows the name: a caret right after it would be
        // a word being typed again.
        this.write(value.slice(0, start) + name + after, start + name.length + (spaced ? 1 : 0));
        if (typeof this.options.chosen === "function") {
            try { this.options.chosen(item, again === true); } catch (error) { /* fine */ }
        }
    };

    /** Take a chosen name back out of the box, with the space after it: where it
     *  is last before the caret, else where it is first after it. */
    List.prototype.remove = function (at, info) {
        const item = this.rows[at];
        if (!item) return;
        const value = String(this.box.value || "");
        const caret = Math.min(this.held ? this.held.caret : caretOf(this.box), value.length);
        const places = named(value).filter((one) => one.name === item.name && !!one.info === !!info);
        if (!places.length) return;
        const before = places.filter((one) => one.end <= caret);
        const place = before.length ? before[before.length - 1] : places[0];
        const end = place.end + (/[ \t]/.test(value.charAt(place.end)) ? 1 : 0);
        const moved = caret >= end ? caret - (end - place.start) : Math.min(caret, place.start);
        this.index = at;
        this.write(value.slice(0, place.start) + value.slice(end), moved);
    };

    /** Watch again: a video not named yet goes in to be watched again; named,
     *  it is to be watched again; named so already, it is taken back out. */
    List.prototype.again = function (at) {
        const item = this.rows[at];
        if (!item) return;
        const value = String(this.box.value || "");
        const places = named(value).filter((one) => one.name === item.name && !one.info);
        if (!places.length) {
            this.add(at, true);
            return;
        }
        const plain = places.filter((one) => !one.again);
        if (!plain.length) {
            this.remove(at);
            return;
        }
        const place = plain[plain.length - 1];
        const caret = Math.min(this.held ? this.held.caret : caretOf(this.box), value.length);
        this.index = at;
        this.write(value.slice(0, place.end) + ".again" + value.slice(place.end),
                   caret >= place.end ? caret + ".again".length : caret);
        if (typeof this.options.chosen === "function") {
            try { this.options.chosen(item, true); } catch (error) { /* fine */ }
        }
    };

    /** Info: its settings named -- `@image.3.info` -- or, named so already, taken
     *  back out. The picture or video itself is not sent for it. */
    List.prototype.info = function (at) {
        const item = this.rows[at];
        if (!item) return;
        if (named(this.box.value).some((one) => one.name === item.name && one.info)) {
            this.remove(at, true);
            return;
        }
        this.add(at, "info");
    };

    /** The box given what the list chose, said to whoever reads it as a key
     *  would -- an `input` event -- with the list kept open over it. */
    List.prototype.write = function (value, caret) {
        const box = this.box;
        box.value = value;
        try { box.setSelectionRange(caret, caret); } catch (error) { /* fine */ }
        this.held = {value, caret};
        box.dispatchEvent(new Event("input", {bubbles: true}));
        try { box.focus({preventScroll: true}); } catch (error) { /* fine */ }
        this.mark();
        // A box that grew a line with the name moves a list placed over it.
        this.place();
        const view = this.doc.defaultView || window;
        if (this.options.fixed && typeof view.requestAnimationFrame === "function") {
            view.requestAnimationFrame(() => this.place());
        }
    };

    // -- the scrubber -------------------------------------------------------- //

    List.prototype.scrubber = function () {
        const doc = this.doc;
        const bar = make(doc, "div", CLASS + "-scrubber");
        bar.hidden = true;
        bar.setAttribute("role", "scrollbar");
        bar.setAttribute("aria-orientation", "vertical");
        bar.setAttribute("aria-label", "Move through the pictures");
        bar.setAttribute("aria-valuemin", "0");
        bar.setAttribute("aria-valuemax", "100");
        bar.setAttribute("aria-valuenow", "0");
        bar.title = "Drag, or press anywhere on it, to move through the pictures";
        bar.appendChild(make(doc, "span", CLASS + "-scrub-rail"));
        bar.appendChild(make(doc, "span", CLASS + "-scrub-handle"));
        const label = make(doc, "span", CLASS + "-scrub-label");
        label.hidden = true;
        label.setAttribute("aria-live", "polite");
        bar.appendChild(label);
        bar.addEventListener("pointerdown", (event) => this.scrubDown(event));
        bar.addEventListener("pointermove", (event) => this.scrubMove(event));
        ["pointerup", "pointercancel", "lostpointercapture"].forEach((type) => {
            bar.addEventListener(type, (event) => this.scrubEnd(event));
        });
        // The bar is the drag's, never the page's pan under it.
        bar.addEventListener("touchmove", (event) => {
            if (this.scrub && event.cancelable) event.preventDefault();
        }, {passive: false});
        return bar;
    };

    /** The handle's size and place on the bar, as the grid stands. */
    List.prototype.handleBox = function () {
        const scroller = this.scroller;
        const height = this.bar.clientHeight || 0;
        const whole = scroller.scrollHeight || 0;
        const view = scroller.clientHeight || 0;
        const room = Math.max(0, whole - view);
        const size = Math.min(height, Math.max(SCRUB_MIN_HANDLE, whole ? height * view / whole : height));
        const travel = Math.max(0, height - size);
        const top = room ? travel * Math.min(1, Math.max(0, scroller.scrollTop / room)) : 0;
        return {height, size, travel, top, room};
    };

    /** Which pictures are in the grid's view, counted from the top: `[first,
     *  last]`, a picture being in view when its middle is. */
    List.prototype.inView = function () {
        const view = this.scroller.getBoundingClientRect();
        const middleOfView = (view.top + view.bottom) / 2;
        let first = 0;
        let last = 0;
        let nearest = 1;
        let away = Infinity;
        Array.prototype.forEach.call(this.scroller.querySelectorAll("." + CLASS + "-row"), (tile, at) => {
            const box = tile.getBoundingClientRect();
            const middle = (box.top + box.bottom) / 2;
            if (middle >= view.top && middle <= view.bottom) {
                if (!first) first = at + 1;
                last = at + 1;
            }
            if (Math.abs(middle - middleOfView) < away) {
                away = Math.abs(middle - middleOfView);
                nearest = at + 1;
            }
        });
        return first ? [first, last] : [nearest, nearest];
    };

    /** The scrubber as the grid stands: shown while the grid holds more than it
     *  shows, and its label while it is held. */
    List.prototype.drawScrubber = function () {
        const bar = this.bar;
        const scroller = this.scroller;
        if (!bar || !scroller) return;
        const shown = this.isOpen() && this.grid() && this.rows.length > 0 && scroller.clientHeight > 0
            && scroller.scrollHeight - scroller.clientHeight > 2;
        if (bar.hidden === shown) bar.hidden = !shown;
        if (!shown) {
            if (this.scrub) this.scrubEnd();
            return;
        }
        const box = this.handleBox();
        const handle = bar.querySelector("." + CLASS + "-scrub-handle");
        const top = Math.round(box.top) + "px";
        const size = Math.round(box.size) + "px";
        if (handle.style.top !== top) handle.style.top = top;
        if (handle.style.height !== size) handle.style.height = size;
        const now = String(box.room ? Math.round(100 * scroller.scrollTop / box.room) : 0);
        if (bar.getAttribute("aria-valuenow") !== now) bar.setAttribute("aria-valuenow", now);
        const label = bar.querySelector("." + CLASS + "-scrub-label");
        if (!this.scrub) {
            if (!label.hidden) label.hidden = true;
            return;
        }
        const seen = this.inView();
        const words = (seen[0] === seen[1] ? String(seen[0]) : seen[0] + "–" + seen[1])
            + " of " + this.rows.length;
        if (label.textContent !== words) label.textContent = words;
        label.hidden = false;
        // Level with the handle's middle, and kept on the bar.
        const tall = label.offsetHeight || 22;
        const middle = box.top + box.size / 2 - tall / 2;
        label.style.top = Math.round(Math.min(Math.max(0, box.height - tall), Math.max(0, middle))) + "px";
    };

    List.prototype.scrubDown = function (event) {
        if (event.pointerType === "mouse" && event.button !== 0) return;
        if (!this.bar || this.bar.hidden) return;
        event.preventDefault();
        event.stopPropagation();
        const box = this.handleBox();
        const y = event.clientY - this.bar.getBoundingClientRect().top;
        // On the handle it is held where it was taken; anywhere else on the rail
        // the handle's middle comes to the pointer.
        const onHandle = y >= box.top && y <= box.top + box.size;
        this.scrub = {pointer: event.pointerId, grab: onHandle ? y - box.top : box.size / 2};
        try {
            this.bar.setPointerCapture(event.pointerId);
        } catch (error) { /* the moves still come to the bar */ }
        this.bar.classList.add(CLASS + "-scrubbing");
        if (!onHandle) this.scrubTo(event.clientY);
        this.drawScrubber();
    };

    List.prototype.scrubTo = function (clientY) {
        const box = this.handleBox();
        const rect = this.bar.getBoundingClientRect();
        const share = box.travel > 0 ? (clientY - rect.top - this.scrub.grab) / box.travel : 0;
        this.scroller.scrollTop = Math.round(Math.min(1, Math.max(0, share)) * box.room);
    };

    List.prototype.scrubMove = function (event) {
        if (!this.scrub || event.pointerId !== this.scrub.pointer) return;
        event.preventDefault();
        this.scrubTo(event.clientY);
        this.drawScrubber();
    };

    List.prototype.scrubEnd = function (event) {
        if (!this.scrub || (event && event.pointerId !== undefined && event.pointerId !== this.scrub.pointer)) return;
        const pointer = this.scrub.pointer;
        this.scrub = null;
        if (this.bar) {
            try {
                this.bar.releasePointerCapture(pointer);
            } catch (error) { /* released already */ }
            this.bar.classList.remove(CLASS + "-scrubbing");
        }
        this.drawScrubber();
    };

    List.prototype.detach = function () {
        this.close();
        this.listeners.forEach((undo) => {
            try { undo(); } catch (error) { /* its document is gone */ }
        });
        this.listeners = [];
        if (this.node && this.node.parentNode) this.node.parentNode.removeChild(this.node);
        this.node = null;
        this.head = null;
        this.scroller = null;
        this.bar = null;
        this.foot = null;
        this.watching = false;
        // The box may be given a list again: the message editor's is one box for every edit.
        attached.delete(this.box);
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
        ".mc-media-finding-tag { display: inline-block; margin-left: 6px; padding: 0 7px; font-size: 11px;",
        "  border-radius: 999px; border: 1px solid currentColor; opacity: .8; vertical-align: 1px; }",
        // The Spatial view (docs/30 §11).
        ".mc-spatial { display: flex; flex-direction: column; gap: 14px; }",
        ".mc-spatial-said { padding: 8px 10px; border-radius: 8px;",
        "  background: var(--background-fill-secondary, rgba(127,127,127,.15)); }",
        ".mc-spatial-figures { display: grid; gap: 10px;",
        "  grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr)); }",
        ".mc-spatial-figure { margin: 0; display: flex; flex-direction: column; gap: 4px; min-width: 0; }",
        ".mc-spatial-frame { position: relative; border-radius: 8px; overflow: hidden;",
        "  background: var(--background-fill-secondary, rgba(127,127,127,.2)); }",
        ".mc-spatial-frame img { display: block; width: 100%; height: 100%; object-fit: contain; }",
        ".mc-spatial-map img { background: #fff; }",
        ".mc-spatial-overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }",
        ".mc-spatial-caption { font-size: 12px; opacity: .85; display: flex; gap: 8px; align-items: center;",
        "  flex-wrap: wrap; }",
        ".mc-spatial-section { display: flex; flex-direction: column; gap: 6px; }",
        ".mc-spatial-section h4 { margin: 0; font-size: 13px; font-weight: 600; }",
        ".mc-spatial-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }",
        ".mc-spatial button, .mc-spatial select { font: inherit; font-size: 13px; padding: 4px 10px; min-width: 0;",
        "  border-radius: 6px; border: 1px solid var(--border-color-primary, rgba(127,127,127,.35));",
        "  background: transparent; color: inherit; cursor: pointer; }",
        ".mc-spatial button:disabled { opacity: .45; cursor: default; }",
        ".mc-spatial .mc-spatial-small { padding: 1px 8px; font-size: 12px; }",
        ".mc-spatial-label { font-weight: 600; font-size: 13px; margin-left: 4px; }",
        ".mc-spatial-turn { display: block; width: min(100%, 420px); aspect-ratio: 1; border-radius: 8px;",
        "  touch-action: none; cursor: grab; background: var(--background-fill-secondary, rgba(127,127,127,.2)); }",
        ".mc-spatial-turn.turning { cursor: grabbing; }",
        ".mc-spatial-turn:focus-visible { outline: 2px solid var(--color-accent, #4ea1ff); outline-offset: 2px; }",
        ".mc-spatial-note { font-size: 13px; opacity: .85; overflow-wrap: anywhere; }",
        ".mc-spatial-items { display: flex; flex-direction: column; gap: 4px; }",
        ".mc-spatial-item { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; padding: 4px 8px;",
        "  border-radius: 6px; border: 1px solid transparent; }",
        ".mc-spatial-item.active { border-color: var(--color-accent, #4ea1ff); }",
        ".mc-spatial-item-words { flex: 1 1 14em; min-width: 0; font-size: 13px; opacity: .9; overflow-wrap: anywhere; }",
        ".mc-spatial-compare-tick { display: inline-flex; gap: 4px; align-items: center; font-size: 13px; }",
        ".mc-spatial-compare { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }",
        ".mc-spatial-compare[hidden] { display: none; }",
        ".mc-spatial-progress { font-size: 12px; opacity: .85; min-height: 1.2em; }",
        ".mc-spatial-raw pre { white-space: pre-wrap; font-size: 12px; max-height: 40vh; overflow: auto;",
        "  margin: 6px 0 0; }",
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

    /** What each character noted of the pictures it was shown, and what it found in them
     *  with @deepvision (mc_llm_picture_notes): read, edited, a finding taken out, or the
     *  note deleted here (2026-12-15: "those notes need to be living"). */
    function notesLibrary(options) {
        const o = options || {};
        if (!window.mcSheet || typeof window.mcSheet.open !== "function") {
            said("The picture notes need the pop-over, which did not load. Reload the page.");
            return null;
        }
        libraryStyle();
        const sheet = window.mcSheet.open({name: "picture-notes", kind: "media",
                                           title: "Picture notes",
                                           subtitle: "What each character noted of the pictures it was shown"});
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
        const failed = (error) => sheet.say((error && error.message) || "That could not be done.", "warn");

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
                                         wanted ? wanted + " has not noted a picture yet."
                                             : "No picture has been noted yet."));
                return;
            }
            shown.forEach((entry) => entries.appendChild(row(entry)));
        }

        function row(entry) {
            const node = make(document, "div", "mc-media-entry");
            const image = make(document, "img", "mc-media-entry-thumb");
            image.alt = "";
            node.appendChild(image);
            picture(ROUTE + "/picture-notes/" + encodeURIComponent(entry.id) + "/thumb")
                .then((made) => { image.src = made; }, () => { image.style.visibility = "hidden"; });
            const words = make(document, "div", "mc-media-entry-words");
            words.appendChild(make(document, "span", "mc-media-entry-name", entry.name || "A picture"));
            const found = (entry.findings || []).length;
            const meta = ["by " + (entry.character || "a character"), when(entry.updated),
                          found ? found + (found === 1 ? " finding" : " findings") : "",
                          entry.edited ? "edited" : ""].filter(Boolean).join(" · ");
            words.appendChild(make(document, "span", "mc-media-entry-meta", meta));
            words.appendChild(make(document, "span", "mc-media-entry-preview", entry.preview || ""));
            (entry.findings || []).forEach((finding, at) => {
                // A pose or a depth map is long: its first line says what it is, and the
                // Spatial view has the rest (docs/30 §11).
                const spatial = finding.spatial || null;
                const text = spatial ? String(finding.text || "").split("\n")[0]
                    : String(finding.text || "");
                const line = make(document, "span", "mc-media-entry-preview mc-media-finding",
                                  "Found " + when(finding.at) + ": " + text);
                if (spatial) {
                    line.classList.add("mc-media-finding-spatial");
                    if (finding.pending) {
                        const tag = make(document, "span", "mc-media-finding-tag", "waiting");
                        tag.title = "Made active in the Spatial view: it reaches the next reply "
                            + "saved in a thread that shows this picture";
                        line.appendChild(tag);
                    }
                    if (spatial.superseded) {
                        const tag = make(document, "span", "mc-media-finding-tag", "superseded");
                        tag.title = "A newer finding of the same kind replaces it";
                        line.appendChild(tag);
                    }
                }
                const drop = make(document, "button", "mc-media-finding-drop", "Take out");
                drop.type = "button";
                twice(drop, "Take out", "Take out? Press again", () => change(entry.id,
                    {drop_finding: at}));
                line.appendChild(drop);
                words.appendChild(line);
            });
            node.appendChild(words);
            const actions = make(document, "div", "mc-media-entry-actions");
            if (entry.own_picture !== false) {
                const view = make(document, "button", "mc-media-entry-spatial", "Spatial");
                view.type = "button";
                view.title = "The pose, depth and 3D skeleton kept of this picture";
                view.addEventListener("click", () => spatialView(entry, {changed: load}));
                actions.appendChild(view);
            }
            const edit = make(document, "button", "", "Edit");
            edit.type = "button";
            edit.addEventListener("click", () => {
                if (!window.mcSheet || typeof window.mcSheet.prompt !== "function") return;
                window.mcSheet.prompt({
                    name: "picture-note", title: "What " + (entry.character || "the character")
                        + " noted", subtitle: entry.name || "", text: entry.note || "",
                    doneLabel: "Save",
                    done: (text, info) => {
                        if (info && info.changed) change(entry.id, {text});
                    },
                });
            });
            const drop = make(document, "button", "", "Delete");
            drop.type = "button";
            twice(drop, "Delete", "Delete? Press again", () => {
                ask("/picture-notes/" + encodeURIComponent(entry.id), {method: "DELETE"},
                    EDIT_DEADLINE, "The note was not deleted in time.").then(load, failed);
            });
            actions.appendChild(edit);
            actions.appendChild(drop);
            node.appendChild(actions);
            return node;
        }

        function change(id, body) {
            return ask("/picture-notes/" + encodeURIComponent(String(id)),
                       {method: "PUT", headers: {"content-type": "application/json"},
                        body: JSON.stringify(body)}, EDIT_DEADLINE,
                       "The note was not saved in time.").then(load, failed);
        }

        function load() {
            sheet.say("");
            return ask("/picture-notes", {method: "GET"}, LIST_DEADLINE,
                       "The notes were not listed in time.").then((found) => {
                if (sheet.closed) return;
                all = (found && Array.isArray(found.entries)) ? found.entries : [];
                draw();
            }, (error) => {
                if (sheet.closed) return;
                failed(error);
            });
        }

        choice.addEventListener("change", () => {
            wanted = choice.value;
            draw();
        });
        load();
        return sheet;
    }


    // -- the Spatial view ------------------------------------------------------ //
    //
    // What @deepvision keeps of a picture's pose and depth, opened from a row of the
    // picture notes (docs/30-spatial.md §11; "Only in LLM studio picture notes
    // library", 2026-12-18): the active pose over the picture, the active depth as a
    // grey picture, its map as the SVG the model is described, the raw numbers, the
    // 3D skeleton turned by a drag, every candidate and version with Make active and
    // Compare, and retries at other settings. A model's work is the server's: this
    // only asks for it, one request at a time, and draws what comes back. Off, the
    // view shows what is kept and changes nothing.

    const SPATIAL_DEADLINE = 30000;
    // A retry may start the worker and load its model on the Intel GPU first.
    const RETRY_DEADLINE = 240000;
    const CHOOSE_DEADLINE = 120000;
    const SEEN_SCORE = 0.3;
    const SIDE_COLOURS = {left: "#4ea1ff", right: "#ff9f43", middle: "#e5e7eb"};
    const TURN_STEP = 0.15;
    const PITCH_LIMIT = 1.45;

    function sideOf(name) {
        const text = String(name || "");
        if (text.indexOf("l_") === 0) return "left";
        if (text.indexOf("r_") === 0) return "right";
        return "middle";
    }

    function boneColour(one, two) {
        const side = sideOf(one) === "middle" ? sideOf(two) : sideOf(one);
        return SIDE_COLOURS[side];
    }

    /** A person's named point on the 0-1000 grid, ``[x, y, score]``; the neck and
     *  the middle of the hips are made from two, as the server makes them. */
    function pointOf(person, names, name) {
        const points = (person && person.points) || [];
        const at = (wanted) => points[names.indexOf(wanted)] || [0, 0, 0];
        if (name === "neck" || name === "mid_hip") {
            const one = at(name === "neck" ? "l_sho" : "l_hip");
            const two = at(name === "neck" ? "r_sho" : "r_hip");
            return [(one[0] + two[0]) / 2, (one[1] + two[1]) / 2, Math.min(one[2], two[2])];
        }
        const index = names.indexOf(name);
        return index < 0 ? null : (points[index] || null);
    }

    /** A pose's people drawn on ``canvas``, sized as the picture under it. */
    function drawPose(canvas, people, names, bones) {
        const context = canvas.getContext && canvas.getContext("2d");
        if (!context) return;
        const width = canvas.width, height = canvas.height;
        context.clearRect(0, 0, width, height);
        const at = (x, y) => [x * width / 1000, y * height / 1000];
        const stroke = Math.max(2, Math.round(Math.min(width, height) / 150));
        (people || []).forEach((person, index) => {
            const box = person.box || [];
            if (box.length === 4) {
                const one = at(box[0], box[1]), two = at(box[2], box[3]);
                context.save();
                context.strokeStyle = "rgba(255,255,255,.7)";
                context.lineWidth = Math.max(1, stroke / 2);
                context.setLineDash([stroke * 2, stroke * 2]);
                context.strokeRect(one[0], one[1], two[0] - one[0], two[1] - one[1]);
                context.restore();
                const label = String(index + 1);
                context.font = "600 " + Math.max(11, stroke * 5) + "px sans-serif";
                const size = context.measureText(label).width + stroke * 3;
                context.fillStyle = "rgba(0,0,0,.7)";
                context.fillRect(one[0], one[1], size, Math.max(14, stroke * 7));
                context.fillStyle = "#fff";
                context.textBaseline = "top";
                context.fillText(label, one[0] + stroke * 1.5, one[1] + stroke);
            }
            context.lineCap = "round";
            (bones || []).forEach((bone) => {
                const one = pointOf(person, names, bone[0]), two = pointOf(person, names, bone[1]);
                if (!one || !two || one[2] < SEEN_SCORE || two[2] < SEEN_SCORE) return;
                const a = at(one[0], one[1]), b = at(two[0], two[1]);
                context.strokeStyle = "rgba(0,0,0,.55)";
                context.lineWidth = stroke + 2;
                context.beginPath(); context.moveTo(a[0], a[1]); context.lineTo(b[0], b[1]); context.stroke();
                context.strokeStyle = boneColour(bone[0], bone[1]);
                context.lineWidth = stroke;
                context.beginPath(); context.moveTo(a[0], a[1]); context.lineTo(b[0], b[1]); context.stroke();
            });
            (names || []).forEach((name) => {
                const found = pointOf(person, names, name);
                if (!found || found[2] < SEEN_SCORE) return;
                const a = at(found[0], found[1]);
                context.fillStyle = SIDE_COLOURS[sideOf(name)];
                context.strokeStyle = "rgba(0,0,0,.7)";
                context.lineWidth = 1;
                context.beginPath();
                context.arc(a[0], a[1], stroke * 1.1, 0, Math.PI * 2);
                context.fill();
                context.stroke();
            });
        });
    }

    // Each picture's shape, once seen, so a view drawn again keeps its height while the
    // picture comes back from the cache.
    const shapes = new Map();

    function framed(address, alt) {
        const frame = make(document, "div", "mc-spatial-frame");
        const image = make(document, "img");
        image.alt = alt || "";
        if (shapes.has(address)) frame.style.aspectRatio = shapes.get(address);
        image.addEventListener("load", () => {
            if (image.naturalWidth && image.naturalHeight) {
                shapes.set(address, image.naturalWidth + " / " + image.naturalHeight);
            }
        });
        frame.appendChild(image);
        picture(address).then((made) => { image.src = made; },
                              () => { image.alt = (alt ? alt + ": " : "") + "not kept"; });
        return {frame, image};
    }

    /** A picture with a pose drawn over it, once the picture has come. */
    function posedFigure(address, people, names, bones) {
        const made = framed(address, "");
        const frame = made.frame, image = made.image;
        const canvas = make(document, "canvas", "mc-spatial-overlay");
        canvas.setAttribute("aria-hidden", "true");
        frame.appendChild(canvas);
        const draw = () => {
            canvas.width = image.naturalWidth || 1000;
            canvas.height = image.naturalHeight || 1000;
            drawPose(canvas, people, names, bones);
        };
        image.addEventListener("load", draw);
        return frame;
    }

    /** A 3D skeleton, turned by a drag or the arrow keys: drawn as seen facing the
     *  person, their left on the right of the screen (screen x is +X, screen y -Y in
     *  the subject's frame, docs/30 §5). A canvas of our own: Three.js would be
     *  700 KB for a stick figure. */
    function turntable(bones, held) {
        const canvas = make(document, "canvas", "mc-spatial-turn");
        canvas.tabIndex = 0;
        canvas.setAttribute("role", "img");
        // ``held`` keeps the turn across the view being drawn again (a retry coming in).
        const angle = held || {yaw: 0, pitch: 0};
        let joints = {}, inferred = [], drag = null;

        function rotated(xyz) {
            const x = xyz[0], y = xyz[1], z = xyz[2];
            const cy = Math.cos(angle.yaw), sy = Math.sin(angle.yaw);
            const cp = Math.cos(angle.pitch), sp = Math.sin(angle.pitch);
            const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
            return [x1, y * cp - z1 * sp, y * sp + z1 * cp];
        }

        function draw() {
            const context = canvas.getContext && canvas.getContext("2d");
            if (!context) return;
            const ratio = window.devicePixelRatio || 1;
            const side = Math.max(160, Math.round(canvas.clientWidth || 320));
            if (canvas.width !== Math.round(side * ratio)) {
                canvas.width = Math.round(side * ratio);
                canvas.height = Math.round(side * ratio);
            }
            const size = canvas.width;
            context.clearRect(0, 0, size, size);
            const names = Object.keys(joints);
            canvas.setAttribute("aria-label", names.length
                ? "The 3D skeleton, turned " + Math.round(angle.yaw * 180 / Math.PI) + " degrees. "
                  + "Drag, or use the arrow keys, to turn it; Home faces it again."
                : "No skeleton is kept yet.");
            if (!names.length) return;
            const centre = [0, 0, 0];
            names.forEach((name) => { for (let i = 0; i < 3; i += 1) centre[i] += joints[name][i] / names.length; });
            let reach = 0.5;
            names.forEach((name) => {
                const d = joints[name].map((value, i) => value - centre[i]);
                reach = Math.max(reach, Math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]));
            });
            const scale = size * 0.42 / reach;
            const seen = {};
            names.forEach((name) => {
                const r = rotated(joints[name].map((value, i) => value - centre[i]));
                seen[name] = [size / 2 + r[0] * scale, size / 2 - r[1] * scale, r[2]];
            });
            const unit = size / 160;
            // Which way the chest faces: +Z from the neck, dashed.
            if (joints.neck) {
                const from = joints.neck.map((value, i) => value - centre[i]);
                const r0 = rotated(from), r1 = rotated([from[0], from[1], from[2] + 0.45]);
                context.save();
                context.strokeStyle = "rgba(255,255,255,.45)";
                context.setLineDash([unit * 3, unit * 3]);
                context.lineWidth = unit;
                context.beginPath();
                context.moveTo(size / 2 + r0[0] * scale, size / 2 - r0[1] * scale);
                context.lineTo(size / 2 + r1[0] * scale, size / 2 - r1[1] * scale);
                context.stroke();
                context.restore();
            }
            const drawn = (bones || []).filter((bone) => seen[bone[0]] && seen[bone[1]])
                .map((bone) => ({bone, z: (seen[bone[0]][2] + seen[bone[1]][2]) / 2}))
                .sort((one, two) => one.z - two.z);
            const near = (z) => 1 + Math.max(-0.4, Math.min(0.4, z / reach * 0.4));
            context.lineCap = "round";
            drawn.forEach((item) => {
                const a = seen[item.bone[0]], b = seen[item.bone[1]];
                context.strokeStyle = boneColour(item.bone[0], item.bone[1]);
                context.globalAlpha = 0.55 + 0.45 * (near(item.z) - 0.6) / 0.8;
                context.lineWidth = unit * 2.2 * near(item.z);
                context.beginPath(); context.moveTo(a[0], a[1]); context.lineTo(b[0], b[1]); context.stroke();
            });
            context.globalAlpha = 1;
            names.slice().sort((one, two) => seen[one][2] - seen[two][2]).forEach((name) => {
                const a = seen[name];
                context.beginPath();
                context.arc(a[0], a[1], unit * 2.2 * near(a[2]), 0, Math.PI * 2);
                if (inferred.indexOf(name) >= 0) {
                    context.strokeStyle = SIDE_COLOURS[sideOf(name)];
                    context.lineWidth = unit;
                    context.fillStyle = "rgba(0,0,0,.6)";
                    context.fill();
                    context.stroke();
                } else {
                    context.fillStyle = SIDE_COLOURS[sideOf(name)];
                    context.fill();
                }
            });
        }

        function turn(byYaw, byPitch) {
            const whole = Math.PI * 2;
            angle.yaw = ((angle.yaw + byYaw + Math.PI) % whole + whole) % whole - Math.PI;
            angle.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, angle.pitch + byPitch));
            draw();
        }

        function face() {
            angle.yaw = 0;
            angle.pitch = 0;
            draw();
        }

        canvas.addEventListener("pointerdown", (event) => {
            drag = {x: event.clientX, y: event.clientY, id: event.pointerId};
            try { canvas.setPointerCapture(event.pointerId); } catch (error) { /* fine */ }
            canvas.classList.add("turning");
            event.preventDefault();
        });
        canvas.addEventListener("pointermove", (event) => {
            if (!drag || drag.id !== event.pointerId) return;
            const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
            drag.x = event.clientX;
            drag.y = event.clientY;
            turn(dx * 0.012, dy * 0.012);
        });
        const release = (event) => {
            if (!drag || drag.id !== event.pointerId) return;
            drag = null;
            canvas.classList.remove("turning");
        };
        canvas.addEventListener("pointerup", release);
        canvas.addEventListener("pointercancel", release);
        canvas.addEventListener("keydown", (event) => {
            const moves = {ArrowLeft: [-TURN_STEP, 0], ArrowRight: [TURN_STEP, 0],
                           ArrowUp: [0, -TURN_STEP], ArrowDown: [0, TURN_STEP]};
            if (moves[event.key]) {
                turn(moves[event.key][0], moves[event.key][1]);
            } else if (event.key === "Home") {
                face();
            } else {
                return;
            }
            event.preventDefault();
            event.stopPropagation();
        });
        return {
            canvas,
            show(found) {
                joints = (found && found.joints) || {};
                inferred = (found && found.inferred) || [];
                draw();
            },
            face,
            angles() { return {yaw: angle.yaw, pitch: angle.pitch}; },
            draw,
        };
    }

    function settingsWords(settings) {
        return Object.keys(settings || {}).map((name) => {
            const value = settings[name];
            if (name === "flip") return value ? "flipped" : "";
            if (name === "input") return value + " px";
            return name + " " + value;
        }).filter(Boolean).join(", ");
    }

    function provenanceWords(item) {
        const made = item.provenance || {};
        return [made.retry ? "retry " + made.retry : "", settingsWords(made.settings),
                made.quality || "", made.method || "", made.device || "",
                made.ms ? Math.round(made.ms) + " ms" : "", when(item.at),
                item.state === "outdated" ? "outdated" : ""].filter(Boolean).join(" · ");
    }

    /** The Spatial view of one picture note. ``options.changed()`` follows a change
     *  that reaches the note (Make active adds a waiting finding). */
    function spatialView(entry, options) {
        const o = options || {};
        if (!window.mcSheet || typeof window.mcSheet.open !== "function") {
            said("The Spatial view needs the pop-over, which did not load. Reload the page.");
            return null;
        }
        libraryStyle();
        const base = "/picture-notes/" + encodeURIComponent(String(entry.id));
        let touched = false;
        const sheet = window.mcSheet.open({
            name: "picture-spatial", kind: "media", title: "Spatial view",
            subtitle: [entry.name || "A picture", entry.character ? "noted by " + entry.character : ""]
                .filter(Boolean).join(" · "),
            closed: () => {
                if (running) running.cancelled = true;
                if (touched && typeof o.changed === "function") {
                    try { o.changed(); } catch (error) { /* fine */ }
                }
            },
        });
        const root = make(document, "div", "mc-spatial");
        sheet.body.appendChild(root);
        const done = make(document, "button", "mc-sheet-use", "Done");
        done.type = "button";
        done.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(done);
        const failed = (error) => sheet.say((error && error.message) || "That could not be done.", "warn");
        let shown = null;         // the last answer
        let running = null;       // the retries being asked for
        let compared = [];        // ids ticked for Compare
        let skeletonId = "";
        const turned = {yaw: 0, pitch: 0};
        const table = {bones: [], names: []};

        function post(body, ms, why) {
            return ask(base + "/spatial", {method: "POST", headers: {"content-type": "application/json"},
                                           body: JSON.stringify(body)}, ms, why);
        }

        function section(title) {
            const node = make(document, "section", "mc-spatial-section");
            node.appendChild(make(document, "h4", "", title));
            return node;
        }

        function button(text, title, act) {
            const node = make(document, "button", "", text);
            node.type = "button";
            if (title) node.title = title;
            node.addEventListener("click", (event) => {
                event.preventDefault();
                act();
            });
            return node;
        }

        function figure(caption, content, extra) {
            const node = make(document, "figure", "mc-spatial-figure");
            node.appendChild(content);
            const words = make(document, "figcaption", "mc-spatial-caption");
            words.appendChild(make(document, "span", "", caption));
            (extra || []).forEach((item) => words.appendChild(item));
            node.appendChild(words);
            return node;
        }

        function depthImage(id) {
            return framed(ROUTE + base + "/spatial/depth/" + encodeURIComponent(id),
                          "Depth " + id + ", nearer is lighter").frame;
        }

        function exportMap(id) {
            picture(ROUTE + base + "/spatial/svg/" + encodeURIComponent(id)).then((made) => {
                const link = make(document, "a");
                link.href = made;
                link.download = "depth-map-" + id + ".svg";
                link.hidden = true;
                document.body.appendChild(link);
                link.click();
                link.remove();
            }, failed);
        }

        function find(list, id) {
            return (list || []).filter((item) => item.id === id)[0] || null;
        }

        function draw() {
            while (root.firstChild) root.removeChild(root.firstChild);
            const on = !!(shown && shown.on);
            if (shown && shown.said) root.appendChild(make(document, "div", "mc-spatial-said", shown.said));
            if (!shown || !shown.kept) return;
            const kept = shown.spatial || {};
            table.bones = kept.bones || [];
            table.names = kept.points || [];
            const active = kept.active || {};
            const pose = find(kept.poses, active.pose);
            const depth = find(kept.depths, active.depth);
            const map = find(kept.maps, active.map);

            // The picture, its depth and its map.
            const figures = make(document, "div", "mc-spatial-figures");
            const thumb = ROUTE + base + "/thumb";
            if (pose) {
                figures.appendChild(figure("Pose " + pose.id + " · " + pose.people.length
                    + (pose.people.length === 1 ? " person" : " people"),
                    posedFigure(thumb, pose.people, table.names, table.bones)));
            } else {
                figures.appendChild(figure(kept.no_person ? "No person was found" : "No pose yet",
                                           posedFigure(thumb, [], table.names, table.bones)));
            }
            if (depth) figures.appendChild(figure("Depth " + depth.id + " · nearer is lighter",
                                                  depthImage(depth.id)));
            if (map) {
                const frame = framed(ROUTE + base + "/spatial/svg/" + encodeURIComponent(map.id),
                                     "Map " + map.id + " as the model is told it").frame;
                frame.classList.add("mc-spatial-map");
                const save = button("Export SVG", "Save this map as an SVG file", () => exportMap(map.id));
                save.className = "mc-spatial-small";
                figures.appendChild(figure("Map " + map.id + " · " + (map.quality || "") + " · "
                    + map.regions + " regions", frame, [save]));
            }
            root.appendChild(figures);

            // The 3D skeleton.
            const skeletons = kept.skeletons || [];
            const turn = section("3D skeleton");
            const controls = make(document, "div", "mc-spatial-row");
            const choice = make(document, "select", "mc-spatial-skeleton");
            choice.setAttribute("aria-label", "Skeleton or version");
            skeletons.forEach((item) => {
                const option = make(document, "option", "",
                                    item.id + (item.kind === "view" ? " (version)" : "")
                                    + (item.active ? " · active" : "")
                                    + (item.state === "outdated" ? " · outdated" : ""));
                option.value = item.id;
                choice.appendChild(option);
            });
            if (!skeletonId || !find(skeletons, skeletonId)) {
                const preferred = skeletons.filter((item) => item.active)[0] || skeletons[skeletons.length - 1];
                skeletonId = preferred ? preferred.id : "";
            }
            choice.value = skeletonId;
            choice.hidden = !skeletons.length;
            controls.appendChild(choice);
            const lift = button("Refresh from the active pose",
                                "Lift the active pose into 3D again, with the active depth",
                                () => act({action: "lift"}, "The skeleton was not made in time."));
            lift.disabled = !on || !pose || !pose.people.length;
            controls.appendChild(lift);
            const table3 = turntable(table.bones, turned);
            const face = button("Face it", "Turn the skeleton to face you again", () => table3.face());
            face.hidden = !skeletons.length;
            controls.appendChild(face);
            turn.appendChild(controls);
            const words = make(document, "div", "mc-spatial-note");
            const shownSkeleton = () => {
                const item = find(skeletons, skeletonId);
                table3.show(item);
                words.textContent = item ? [item.words, item.camera].filter(Boolean).join(" ")
                    : "No skeleton yet: @deepvision.spatial lifts the pose into 3D, or Refresh "
                      + "from the active pose here.";
            };
            choice.addEventListener("change", () => { skeletonId = choice.value; shownSkeleton(); });
            turn.appendChild(table3.canvas);
            turn.appendChild(words);
            root.appendChild(turn);
            // Drawn once the canvas has its width on the page.
            window.requestAnimationFrame(shownSkeleton);

            // Every candidate and version.
            root.appendChild(candidates("Poses", kept.poses, on, (item) =>
                item.people.length + (item.people.length === 1 ? " person" : " people")));
            root.appendChild(candidates("Depths", kept.depths, on, (item) =>
                (item.shape || []).join(" × ")));
            if ((kept.maps || []).length) {
                root.appendChild(candidates("Maps", kept.maps, on, (item) =>
                    [item.quality, item.regions + " regions",
                     item.error === null || item.error === undefined ? "" : "error " + item.error]
                        .filter(Boolean).join(" · ")));
            }
            const versions = skeletons.filter((item) => item.kind === "view");
            if (versions.length) {
                root.appendChild(candidates("Versions", versions, on, (item) => item.words || ""));
            }
            root.appendChild(comparison(kept));

            // Retries.
            const retries = section("Try again at other settings");
            retries.appendChild(make(document, "div", "mc-spatial-note",
                "Each try changes a real setting and is kept beside the others; none is made "
                + "active until you choose it."));
            const row = make(document, "div", "mc-spatial-row mc-spatial-retries");
            const left = (kind) => {
                const next = (kept.next || {})[kind];
                return next === null || next === undefined ? 0 : (kept.retries || {})[kind] - next;
            };
            [["pose", [1, 5, 10]], ["depth", [1, 2]]].forEach((spec) => {
                const kind = spec[0];
                row.appendChild(make(document, "span", "mc-spatial-label",
                                     kind === "pose" ? "Pose" : "Depth"));
                spec[1].forEach((count) => {
                    const press = button("×" + count, count === 1 ? "One more try of the " + kind
                                         : count + " more tries of the " + kind,
                                         () => retry(kind, count));
                    press.setAttribute("data-kind", kind);
                    press.disabled = !on || !!running || left(kind) < count;
                    row.appendChild(press);
                });
            });
            const cancel = button("Cancel", "Stop after the try being made",
                                  () => { if (running) { running.cancelled = true; progress.textContent = "Stopping after this try…"; } });
            cancel.className = "mc-spatial-cancel";
            cancel.hidden = !running;
            row.appendChild(cancel);
            retries.appendChild(row);
            const progress = make(document, "div", "mc-spatial-progress");
            progress.setAttribute("aria-live", "polite");
            if (running) progress.textContent = running.words;
            retries.appendChild(progress);
            root.appendChild(retries);

            // The numbers themselves.
            const raw = make(document, "details", "mc-spatial-raw");
            raw.appendChild(make(document, "summary", "", "Raw numbers"));
            const text = [];
            if (pose) text.push("Pose " + pose.id + "\n" + (pose.words || []).join("\n"));
            if (map && map.text) text.push(map.text);
            const skeleton = find(skeletons, skeletonId);
            if (skeleton) {
                text.push("Skeleton " + skeleton.id + " (torso = 1.0; +Y up, +X the person's left, "
                          + "+Z out of the chest)\n" + Object.keys(skeleton.joints || {}).map((name) =>
                              name + ": " + skeleton.joints[name].join(", ")
                              + ((skeleton.inferred || []).indexOf(name) >= 0 ? " (inferred)" : ""))
                              .join("\n"));
            }
            raw.appendChild(make(document, "pre", "", text.join("\n\n") || "Nothing is kept yet."));
            root.appendChild(raw);
        }

        function candidates(title, list, on, words) {
            const node = section(title);
            const items = make(document, "div", "mc-spatial-items");
            (list || []).forEach((item) => {
                const line = make(document, "div", "mc-spatial-item" + (item.active ? " active" : ""));
                line.setAttribute("data-id", item.id);
                const name = make(document, "b", "mc-spatial-item-id", item.id);
                line.appendChild(name);
                const text = make(document, "span", "mc-spatial-item-words",
                                  [words(item), provenanceWords(item)].filter(Boolean).join(" · "));
                line.appendChild(text);
                if (item.active) {
                    line.appendChild(make(document, "span", "mc-media-finding-tag", "active"));
                } else {
                    const choose = button("Make active", "Use " + item.id + " from now on: the note gets it "
                                          + "with the next reply in a thread that shows this picture",
                                          () => act({action: "choose", id: item.id},
                                                    "It was not made active in time."));
                    choose.className = "mc-spatial-choose";
                    choose.disabled = !on || !!running;
                    line.appendChild(choose);
                }
                if (title === "Poses" || title === "Depths") {
                    const tick = make(document, "label", "mc-spatial-compare-tick");
                    const box = make(document, "input");
                    box.type = "checkbox";
                    box.checked = compared.indexOf(item.id) >= 0;
                    box.addEventListener("change", () => {
                        compared = compared.filter((id) => id !== item.id);
                        if (box.checked) {
                            // Two of one kind, side by side.
                            compared = compared.filter((id) => id[0] === item.id[0]).concat([item.id]).slice(-2);
                        }
                        draw();
                    });
                    tick.appendChild(box);
                    tick.appendChild(make(document, "span", "", "Compare"));
                    line.appendChild(tick);
                }
                items.appendChild(line);
            });
            if (!(list || []).length) items.appendChild(make(document, "div", "mc-spatial-note", "None yet."));
            node.appendChild(items);
            return node;
        }

        function comparison(kept) {
            const node = make(document, "div", "mc-spatial-compare");
            if (compared.length !== 2) {
                node.hidden = true;
                return node;
            }
            compared.forEach((id) => {
                const pose = find(kept.poses, id);
                if (pose) {
                    node.appendChild(figure(id + " · " + provenanceWords(pose),
                                            posedFigure(ROUTE + base + "/thumb", pose.people,
                                                        table.names, table.bones)));
                    return;
                }
                const depth = find(kept.depths, id);
                if (depth) node.appendChild(figure(id + " · " + provenanceWords(depth), depthImage(id)));
            });
            return node;
        }

        function take(found) {
            if (sheet.closed) return;
            shown = found || null;
            compared = compared.filter((id) => shown && shown.spatial
                && (find(shown.spatial.poses, id) || find(shown.spatial.depths, id)));
            draw();
        }

        function act(body, why) {
            sheet.say("");
            return post(body, body.action === "choose" ? CHOOSE_DEADLINE : SPATIAL_DEADLINE, why).then((found) => {
                if (body.action === "lift" && found.made) skeletonId = found.made.id;
                if (body.action === "choose") {
                    touched = true;
                    const chosen = found.chosen || {};
                    sheet.say(body.id + " is active."
                              + (chosen.noted ? " " + (entry.character || "The character")
                                 + "'s note gets it with the next reply in a thread that shows this picture." : "")
                              + ((chosen.outdated || []).length ? " Made from the one before, now outdated: "
                                 + chosen.outdated.join(", ") + "." : ""));
                }
                take(found);
            }, failed);
        }

        function retry(kind, count) {
            if (running || !shown || !shown.on) return;
            const run = {kind, count, done: 0, cancelled: false, words: ""};
            running = run;
            sheet.say("");
            const step = () => {
                if (sheet.closed) return;
                if (run.cancelled || run.done >= count) {
                    running = null;
                    draw();
                    sheet.say(run.done ? run.done + (run.done === 1 ? " try" : " tries") + " of the "
                              + kind + " kept" + (run.cancelled && run.done < count ? ", then stopped." : ".") : "");
                    return;
                }
                run.words = "Trying the " + kind + " again: " + (run.done + 1) + " of " + count + "…";
                draw();
                post({action: "retry", kind}, RETRY_DEADLINE, "The try was not made in time.").then((found) => {
                    run.done += 1;
                    if (sheet.closed) return;
                    shown = found;
                    step();
                }, (error) => {
                    running = null;
                    if (sheet.closed) return;
                    draw();
                    failed(error);
                });
            };
            step();
        }

        function load() {
            return ask(base + "/spatial", {method: "GET"}, SPATIAL_DEADLINE,
                       "What is kept was not read in time.").then(take, (error) => {
                if (sheet.closed) return;
                failed(error);
            });
        }

        root.appendChild(make(document, "div", "mc-spatial-note", "Reading what is kept…"));
        load();
        sheet.spatial = {load, shown: () => shown, turned: () => ({yaw: turned.yaw, pitch: turned.pitch})};
        return sheet;
    }

    return {VERSION, attach, query, named, matching, nearest, list, forget, picture, detail, sawFold,
            editDescription, deleteDescription, library, notesLibrary, spatialView, List,
            drawPose, turntable};
})();
