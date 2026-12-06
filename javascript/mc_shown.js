/*
 * Every red or amber line this extension's page scripts draw, in model_chain.log.
 *
 * The user's word (2026-12-06): "i need all errors in logs. it flashes some
 * red text but you don't see it in logs?" A line the server draws -- LLM
 * Studio's notices, LoRA Details', Creative Mode's -- is written to the log
 * where it is drawn (mc_log_shown). A line a page script draws on its own
 * had no server behind it: the Forge Assistant's status line, Voice Chat's,
 * the Voice Box's, a sheet's message, an editor's note. Each of those calls
 * `mcShown.say(text, kind, where)` as it draws a `warn` or `error` line, and
 * this posts it to the Forge Assistant's journal
 * (`POST /model-chain/conversation/v2/journal`, kind `shown`), which writes it
 * as the server writes its own: `Model Chain: <where> showed: <words>`, at
 * WARNING for amber and ERROR for red.
 *
 * An error a script of this extension's did not catch is one too: the
 * window's `error` and `unhandledrejection` are heard, and one that came from
 * a file in this script's own folder -- or passed through one -- is sent as
 * `a page script showed: <message>`, with its stack under it, every address
 * cut to its file's name. Nothing is prevented or stopped: the browser's
 * console still has it. A helper that catches an error and says so on the
 * console can hand it here as well (`caught`).
 *
 * Words only, and none of the user's: a status line is never what somebody
 * typed, and what a line quotes -- a sample's name, a render's -- is left out
 * here and again on the server. Once: a line drawn again and again is sent
 * once, and again only after five minutes off the screen; no more than twenty
 * a minute. Never in the way: without the Forge Assistant's store, or before
 * the page has its key, a line waits a minute for one and is then dropped,
 * and a journal that refuses or is not there is nothing at all.
 */
(function () {
    "use strict";

    if (window.mcShown && window.mcShown.version) return;

    const WINDOW_MS = 300000;
    const MAX_KEYS = 200;
    const PER_MINUTE = 20;
    const MAX_TEXT = 1000;
    const MAX_WHERE = 80;
    const MAX_DETAIL = 4000;
    const MAX_STACK_LINES = 12;
    const MAX_PENDING = 20;
    const RETRY_MS = 5000;
    const RETRIES = 12;
    const DEADLINE_MS = 8000;
    const LEVELS = {error: "error", warn: "warn", warning: "warn"};

    const seen = new Map();
    const sent = [];
    const pending = [];
    let retryTimer = 0;
    let retries = 0;
    let reporting = false;

    // The folder this script was served from: Forge serves every script of
    // this extension's from the same one, `.../javascript/`.
    function folderOf(src) {
        const bare = String(src || "").split(/[?#]/)[0];
        const slash = bare.lastIndexOf("/");
        return slash > 0 ? bare.slice(0, slash + 1) : "";
    }

    const current = typeof document !== "undefined" ? document.currentScript : null;
    const state = {folder: folderOf(current && current.src)};

    /** Whether an address or a stack is this extension's script. */
    function ours(text) {
        return !!state.folder && String(text || "").indexOf(state.folder) !== -1;
    }

    function unnamed(quoted) {
        return quoted[0] + "…" + quoted[quoted.length - 1];
    }

    /** A line's words: folded, what it quotes left out, no longer than the cap. */
    function plain(text) {
        let words = String(text === undefined || text === null ? "" : text);
        words = words.replace(/"[^"\n]*"|“[^”\n]*”|«[^»\n]*»/g, unnamed);
        words = words.replace(/\s+/g, " ").trim();
        if (words.length > MAX_TEXT) words = words.slice(0, MAX_TEXT - 1).trimEnd() + "…";
        return words;
    }

    // An address, as a script's error or its stack carries it: Forge serves
    // every script as `file=<the absolute path on the machine>?<mtime>`, and a
    // stack puts the line and the column after it.
    const ADDRESS = /(?:https?|file|blob):\/\/[^\s()]+/g;

    /** An address as its file's name, the line and column kept. */
    function fileOf(address) {
        const place = /(?::\d+){1,2}$/.exec(address);
        const at = place ? place[0] : "";
        const bare = address.slice(0, address.length - at.length);
        const host = /^[a-z][a-z0-9+.-]*:\/\/[^\/?#]*/i.exec(bare);
        const path = (host ? bare.slice(host[0].length) : bare).split(/[?#]/)[0];
        const parts = path.split("/").filter(Boolean);
        // No path at all: what looked like a line was the port.
        if (!parts.length) return "the page";
        return parts[parts.length - 1] + at;
    }

    /** Every address in a text cut to its file's name: the host, the port
     *  and the folder the WebUI is in are nobody's business in a log. */
    function cut(text) {
        return String(text === undefined || text === null ? "" : text).replace(ADDRESS, fileOf);
    }

    /** A stack, a line for each frame, every address cut. */
    function shortened(stack) {
        return String(stack || "").split("\n").slice(0, MAX_STACK_LINES).map(function (line) {
            return plain(cut(line));
        }).filter(Boolean).join("\n").slice(0, MAX_DETAIL);
    }

    function fresh(key, at) {
        const last = seen.get(key);
        seen.delete(key);
        seen.set(key, at);
        while (seen.size > MAX_KEYS) seen.delete(seen.keys().next().value);
        return last === undefined || at - last >= WINDOW_MS;
    }

    function allowed(at) {
        while (sent.length && at - sent[0] >= 60000) sent.shift();
        if (sent.length >= PER_MINUTE) return false;
        sent.push(at);
        return true;
    }

    function storeOf() {
        const NS = window.forgeAssistant;
        if (!NS || typeof NS.store !== "function") return null;
        let store = null;
        try {
            store = NS.store();
        } catch (error) {
            return null;
        }
        if (!store || typeof store.request !== "function") return null;
        // No key on the page yet (LLM Studio's tab builds the field): a
        // request without one is refused, and a refusal starts the store
        // renewing its key -- nothing to set going for a log line.
        if (typeof store.key === "function" && !store.key()) return null;
        return store;
    }

    function post(store, entry) {
        try {
            const sending = store.request("/journal", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify(entry),
                deadline: DEADLINE_MS,
            });
            if (sending && typeof sending.catch === "function") sending.catch(function () {});
        } catch (error) { /* a journal that is not there is no failure of the page's */ }
    }

    function flush() {
        retryTimer = 0;
        if (!pending.length) return;
        const store = storeOf();
        if (!store) {
            if (retries < RETRIES) {
                retries += 1;
                retryTimer = window.setTimeout(flush, RETRY_MS);
            } else {
                pending.length = 0;
                retries = 0;
            }
            return;
        }
        retries = 0;
        while (pending.length) post(store, pending.shift());
    }

    function send(entry) {
        if (pending.length >= MAX_PENDING) pending.shift();
        pending.push(entry);
        if (!retryTimer) flush();
    }

    /** A red (`error`) or amber (`warn`) line a page script drew. Anything
     *  else is not sent. Returns whether this one was. Never throws. */
    function say(text, kind, where, detail) {
        try {
            const level = LEVELS[String(kind || "").toLowerCase()];
            if (!level) return false;
            const words = plain(text);
            if (!words) return false;
            const place = String(where || "the page").replace(/\s+/g, " ").trim().slice(0, MAX_WHERE)
                || "the page";
            const at = Date.now();
            if (!fresh(place + "\u0001" + level + "\u0001" + words, at)) return false;
            if (!allowed(at)) return false;
            const entry = {kind: "shown", where: place, level: level, text: words};
            const extra = detail ? String(detail).slice(0, MAX_DETAIL) : "";
            if (extra) entry.detail = extra;
            send(entry);
            return true;
        } catch (error) {
            return false;
        }
    }

    function messageOf(error) {
        if (error === undefined || error === null) return "";
        if (typeof error === "string") return error;
        const name = error.name ? String(error.name) : "";
        const message = error.message !== undefined ? String(error.message) : String(error);
        return name && message.indexOf(name) !== 0 ? name + ": " + message : message;
    }

    /** An error a helper caught and put on the console: `what` says what
     *  could not be done, the error why. */
    function caught(what, error, where) {
        const why = cut(messageOf(error));
        return say(why ? what + ": " + why : what, "error", where || "a page script",
                   error && error.stack ? shortened(error.stack) : "");
    }

    function baseName(address) {
        const bare = String(address || "").split(/[?#]/)[0];
        return bare.slice(bare.lastIndexOf("/") + 1);
    }

    function uncaught(event) {
        if (reporting || !event) return;
        reporting = true;
        try {
            const error = event.error;
            const stack = error && error.stack ? String(error.stack) : "";
            if (!ours(event.filename) && !ours(stack)) return;
            let text = cut(event.message || messageOf(error) || "An error");
            if (event.filename) {
                text += " (" + baseName(event.filename) + ":" + (event.lineno || 0) + ")";
            }
            say(text, "error", "a page script", shortened(stack));
        } catch (ignored) {
            /* a report that cannot be made is not a second error */
        } finally {
            reporting = false;
        }
    }

    function rejected(event) {
        if (reporting || !event) return;
        reporting = true;
        try {
            const reason = event.reason;
            const stack = reason && reason.stack ? String(reason.stack) : "";
            if (!ours(stack)) return;
            say("A promise was rejected and nothing caught it: " + cut(messageOf(reason)), "error",
                "a page script", shortened(stack));
        } catch (ignored) {
            /* as above */
        } finally {
            reporting = false;
        }
    }

    if (typeof window.addEventListener === "function") {
        window.addEventListener("error", uncaught);
        window.addEventListener("unhandledrejection", rejected);
    }

    window.mcShown = {
        version: 1,
        say: say,
        caught: caught,
        ours: ours,
        plain: plain,
        cut: cut,
        shortened: shortened,
        uncaught: uncaught,
        rejected: rejected,
        state: state,
        WINDOW_MS: WINDOW_MS,
        PER_MINUTE: PER_MINUTE,
        _pending: pending,
        _forget: function () {
            seen.clear();
            sent.length = 0;
            pending.length = 0;
            retries = 0;
            if (retryTimer) window.clearTimeout(retryTimer);
            retryTimer = 0;
        },
    };
})();
