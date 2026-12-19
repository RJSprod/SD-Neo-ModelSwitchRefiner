/* The RAM disk notice (docs/07 §88): one for every conversation view.
 *
 * 2026-12-18, from the user: a very large error when the RAM disk is off but believed on,
 * to be acknowledged before going on; then, of the proposal, "Yes, lets build this."
 *
 * The server asks the RAM disk (mc_ram_disk_check) and says what it found in the
 * conversation's capabilities and on /model-chain/llm/ram-disk. This script keeps the
 * last reading for the page and gives the four conversation views -- LLM Studio's
 * Conversation, Conversation+, the Forge Assistant's panel and the WanGP studio -- three
 * things:
 *
 *   mcRamDisk.holds()       at Send: true, with the notice opened, while a failure is not
 *                           acknowledged, so the view sends nothing;
 *   mcRamDisk.chip()        a red "RAM disk off" chip for the view's header, shown while
 *                           the RAM disk is off, that opens the notice;
 *   mcRamDisk.opened()      a view coming on screen: the reading asked again, and the
 *                           notice opened once for a failure this page has not shown yet.
 *
 * The notice is a pop-over sheet (mcSheet): what it means, why in plain words, AIM's
 * RAM disk program and the free memory, and "I understand, continue without caches",
 * "Check again" and, where found, "Open AIM's RAM disk settings". Nothing is said while
 * Conversation caches are off. The server refuses a reply while the failure is not
 * acknowledged too (RAM_DISK_OFF), so a page that had not heard yet holds as well.
 */
(function () {
    "use strict";

    if (window.mcRamDisk) return;

    const ROUTE = "/model-chain/llm/ram-disk";
    const KEY_HEADER = "x-mc-conversation-key";
    const KEY_FIELD = "mc-llm-chat-conversation-key";
    const EVENT = "mc:ram-disk";
    const ASK_MS = 30000;
    const GB = 1024 * 1024 * 1024;

    const S = {reading: null, shown: 0, sheet: null, asking: null};

    function NS() { return window.forgeAssistant || {}; }

    function url() {
        const ns = NS();
        return (typeof ns.basePath === "function" ? ns.basePath() : "") + ROUTE;
    }

    function headers() {
        const found = {"Content-Type": "application/json"};
        try {
            const ns = NS();
            const store = typeof ns.store === "function" ? ns.store() : null;
            if (store && typeof store.headers === "function") return store.headers(found);
        } catch (e) { /* the key from the page below */ }
        const field = document.querySelector("#" + KEY_FIELD + " textarea, #" + KEY_FIELD + " input");
        if (field && field.value) found[KEY_HEADER] = field.value;
        return found;
    }

    /** One bounded request to the route, answered with an object whatever happened. */
    function ask(method, body) {
        let controller = null;
        try { controller = new AbortController(); } catch (e) { controller = null; }
        const cutoff = controller ? setTimeout(() => controller.abort(), ASK_MS) : 0;
        const init = {method, credentials: "same-origin", cache: "no-store", headers: headers()};
        if (body) init.body = JSON.stringify(body);
        if (controller) init.signal = controller.signal;
        return fetch(url(), init)
            .then((response) => response.json().catch(() => ({ok: false})))
            .catch(() => ({ok: false, message: "Forge is not answering."}))
            .then((found) => {
                if (cutoff) clearTimeout(cutoff);
                if (found && found.state) take(found);
                return found || {ok: false};
            });
    }

    function changed(before, after) {
        if (!before) return true;
        return ["state", "reason", "episode", "blocks", "acknowledged"].some((key) => before[key] !== after[key]);
    }

    /** A reading from the server -- the route's, or the `ram_disk` of a view's
     *  capabilities -- kept for the page. ``visible``: a conversation view is on screen,
     *  so a failure this page has not shown yet opens the notice. */
    function take(found, visible) {
        if (!found || typeof found !== "object" || !found.state) return S.reading;
        const before = S.reading;
        const after = Object.assign({}, before && before.episode === found.episode ? before : {}, found);
        S.reading = after;
        if (changed(before, after)) {
            try { window.dispatchEvent(new CustomEvent(EVENT, {detail: after})); } catch (e) { /* old browser */ }
            if (S.sheet && !S.sheet.closed) draw(S.sheet);
        }
        if (visible && after.blocks && after.episode !== S.shown) open();
        return after;
    }

    function reading() { return S.reading; }

    function blocks() { return !!(S.reading && S.reading.blocks); }

    function off() { return !!(S.reading && S.reading.state === "failed"); }

    /** Ask the route again (it asks the RAM disk when its reading is a few seconds old). */
    function refresh(visible) {
        if (!S.asking) {
            S.asking = ask("GET").then((found) => { S.asking = null; return found; });
        }
        return S.asking.then((found) => {
            if (visible && found && found.blocks && found.episode !== S.shown) open();
            return S.reading;
        });
    }

    /** A conversation view came on screen. */
    function opened() { return refresh(true); }

    /** At Send: true while the RAM disk is off and that is not acknowledged, with the
     *  notice open; the view then sends nothing. */
    function holds() {
        if (!blocks()) return false;
        open();
        return true;
    }

    function make(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function sentence(text) {
        const words = String(text || "").trim();
        if (!words) return "";
        return words.charAt(0).toUpperCase() + words.slice(1) + (/[.!?]$/.test(words) ? "" : ".");
    }

    function draw(sheet) {
        const found = S.reading || {};
        const body = sheet.body;
        while (body.firstChild) body.removeChild(body.firstChild);
        while (sheet.end.firstChild) sheet.end.removeChild(sheet.end.firstChild);
        const back = found.state !== "failed";
        if (typeof sheet.setTitle === "function") {
            sheet.setTitle(back ? "RAM disk" : "Your RAM disk is off", "Conversation caches");
        }
        const part = make("section", "mc-ram-disk-notice");
        part.setAttribute("data-state", String(found.state || ""));
        if (back) {
            part.appendChild(make("p", "mc-ram-disk-lead", found.state === "ok"
                ? "Your RAM disk answers again. Conversation caches are kept."
                : "Conversation caches are off, so there is nothing to keep on a RAM disk."));
        } else {
            part.appendChild(make("p", "mc-ram-disk-lead",
                                  "Your RAM disk is off. Conversation caches are not being kept."));
            part.appendChild(make("p", "mc-ram-disk-meaning",
                "Everything still works, and nothing is written to your SSD instead. But a reply after "
                + "the model reloads, and every re-roll, reads the whole conversation again before its "
                + "first word, which in a long conversation can take a minute."));
            if (found.reason) part.appendChild(make("p", "mc-ram-disk-why", "Why: " + sentence(found.reason)));
        }
        const aim = found.aim || {};
        const facts = make("ul", "mc-ram-disk-facts");
        if (aim.windows) {
            facts.appendChild(make("li", "", "AIM's RAM disk program (RamDyn.exe): "
                + (aim.running === true ? "running" : aim.running === false ? "not running" : "could not be read")));
        }
        if (typeof found.memory_free === "number" && found.memory_free > 0) {
            facts.appendChild(make("li", "", "Free memory: " + (found.memory_free / GB).toFixed(1) + " GB"));
        }
        if (facts.firstChild) part.appendChild(facts);
        if (!back) {
            part.appendChild(make("p", "mc-ram-disk-lock", found.blocks
                ? "Send is locked in every conversation until you choose. Start the RAM disk and "
                  + "press Check again, or go on without caches."
                : "You chose to go on without caches. This stays until Forge restarts, or until the "
                  + "RAM disk comes back and stops again."));
        }
        body.appendChild(part);
        if (aim.settings) {
            const settings = make("button", "mc-ram-disk-settings", "Open AIM's RAM disk settings");
            settings.type = "button";
            settings.title = "Opens on the computer Forge runs on. Windows asks first.";
            settings.addEventListener("click", () => {
                settings.disabled = true;
                ask("POST", {action: "open_settings"}).then((answer) => {
                    settings.disabled = false;
                    sheet.say(String(answer.message || ""), answer.ok === false);
                });
            });
            sheet.end.appendChild(settings);
        }
        const again = make("button", "mc-ram-disk-again", "Check again");
        again.type = "button";
        again.addEventListener("click", () => {
            again.disabled = true;
            sheet.say("Checking the RAM disk…");
            ask("POST", {action: "check"}).then((answer) => {
                if (sheet.closed) return;
                again.disabled = false;
                if (answer.state === "ok") sheet.say("Your RAM disk answers again.");
                else if (answer.state === "failed") sheet.say("It still does not answer: " + sentence(answer.reason), true);
                else if (answer.ok === false) sheet.say(String(answer.message || "The RAM disk could not be checked."), true);
                else sheet.say("");
            });
        });
        sheet.end.appendChild(again);
        if (!back && found.blocks) {
            const go = make("button", "mc-sheet-done mc-ram-disk-go", "I understand, continue without caches");
            go.type = "button";
            go.addEventListener("click", () => {
                go.disabled = true;
                ask("POST", {action: "acknowledge", episode: found.episode}).then((answer) => {
                    if (answer && answer.ok !== false && !answer.blocks) sheet.close("acknowledged");
                    else {
                        go.disabled = false;
                        sheet.say(String((answer && answer.message) || "That did not reach Forge. Try again."), true);
                    }
                });
            });
            sheet.end.appendChild(go);
        } else {
            const done = make("button", "mc-sheet-done", "Close");
            done.type = "button";
            done.addEventListener("click", () => sheet.close("done"));
            sheet.end.appendChild(done);
        }
    }

    /** The notice: drawn from the reading, filled in from the route if all the page has
     *  is a view's summary of it. */
    function open() {
        if (S.reading) S.shown = S.reading.episode;
        if (S.sheet && !S.sheet.closed) { draw(S.sheet); return S.sheet; }
        const sheets = window.mcSheet;
        if (!sheets || typeof sheets.open !== "function") return null;
        const sheet = sheets.open({name: "ram-disk", title: "Your RAM disk is off",
                                   subtitle: "Conversation caches", kind: "ram-disk",
                                   closed: () => { if (S.sheet === sheet) S.sheet = null; }});
        S.sheet = sheet;
        draw(sheet);
        if (!S.reading || !S.reading.aim) refresh(false).then(() => { if (!sheet.closed) draw(sheet); });
        return sheet;
    }

    /** A red "RAM disk off" chip for a view's header: shown while the RAM disk is off,
     *  a press opens the notice. Its look is its own (inline), so a shadow root needs no
     *  style for it. */
    function chip(doc) {
        const made = (doc || document).createElement("button");
        made.type = "button";
        made.className = "mc-ram-disk-chip";
        made.textContent = "RAM disk off";
        made.title = "Conversation caches are not being kept. Press for why.";
        made.setAttribute("aria-label", "RAM disk off: conversation caches are not being kept");
        Object.assign(made.style, {
            display: "none", alignItems: "center", flex: "0 0 auto", minHeight: "26px",
            padding: "0 10px", margin: "0 4px", borderRadius: "999px",
            border: "1px solid #b91c1c", background: "#dc2626", color: "#ffffff",
            font: "600 12px/1 system-ui, sans-serif", whiteSpace: "nowrap", cursor: "pointer",
        });
        const paint = () => { made.style.display = off() ? "inline-flex" : "none"; };
        made.addEventListener("click", (event) => {
            event.preventDefault();
            event.stopPropagation();
            open();
        });
        window.addEventListener(EVENT, paint);
        paint();
        return made;
    }

    window.mcRamDisk = {take, reading, blocks, off, refresh, opened, holds, open, chip, EVENT,
                        _state: S};
})();
