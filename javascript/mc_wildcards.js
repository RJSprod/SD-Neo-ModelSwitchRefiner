/*
 * Wildcards: the manager of the wildcards folder (mc_wildcards_api).
 *
 * Drawn into its row of Settings -> Model Chain: Wildcards -- an element with
 * data-mc-wildcards="settings", drawn by the server and found here when it is on
 * the page (Forge's onUiLoaded and onAfterUiUpdate; a Settings section may be out
 * of sight at the page's load, and its list is read the first time the row is
 * seen) -- and on the shared pop-over, window.mcWildcards.open(), which another
 * view can call.
 *
 * It holds: a search box over the files, the list (each file's name and its
 * number of lines), New, Upload (several .txt files at once), Import from Dynamic
 * Prompts and Refresh; a file chosen shows its lines in a text box with Save,
 * Rename and Delete (a second press deletes), what the engine will not read in it
 * as written, and Try: a seed, how many pictures, and the lines those pictures
 * would draw (picture i from seed + i, as a batch is seeded).
 *
 * Nothing is held open and nothing polls: every request is one fetch with a
 * deadline, aborted when the deadline passes, and a page that pressed nothing asks
 * nothing. A refusal is the server's sentence, which the server has already
 * written to the log; a request the server never answered is said here and sent
 * to the log through mcShown. A file's name and its lines never go to the log.
 *
 * Theme-proof as the extension's other pages are: the list's entries are not
 * buttons (a theme's rule about every button's width reaches them), nothing is
 * written as the multiplication sign, and [hidden] is held hidden in the
 * stylesheet.
 */
(function () {
    "use strict";

    if (window.mcWildcards && window.mcWildcards.version) { return; }

    const VERSION = 1;
    const PREFIX = "/model-chain/wildcards";
    const CLASS = "mc-wildcards";
    const HOST_SELECTOR = '[data-mc-wildcards="settings"]';
    const DEADLINE_MS = 20000;
    const LONG_DEADLINE_MS = 120000;
    const ARM_MS = 4000;
    const MAX_DRAWN = 500;
    const MAX_REASONS = 5;
    const WHERE = "the wildcards manager";
    const WRAP = "__";

    const S = {
        managers: [],
        requests: 0,
        last: null,
        sheet: null,
        sheetManager: null,
        notes: []
    };

    function note(text) {
        S.notes.push(String(text));
        if (S.notes.length > 40) { S.notes.shift(); }
    }

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) { node.className = className; }
        if (text !== undefined && text !== null) { node.textContent = String(text); }
        return node;
    }

    function button(className, text, title) {
        const node = el("button", CLASS + "-button " + className, text);
        node.type = "button";
        if (title) { node.title = title; }
        return node;
    }

    function plural(count, one, many) {
        return count + " " + (count === 1 ? one : many);
    }

    function called(name) {
        return WRAP + name + WRAP;
    }

    /** One line the server never saw, for the log (mcShown leaves quoted words out). */
    function logShown(text, kind) {
        try {
            if (window.mcShown && typeof window.mcShown.say === "function") {
                window.mcShown.say(text, kind || "warn", WHERE);
            }
        } catch (e) { /* the page says it either way */ }
    }

    /**
     * One request, with a deadline: answered with the server's body (``ok``,
     * ``error``, ``code``), or with ``unreached`` when the server could not be
     * reached or did not answer in time -- the request is aborted then.
     */
    function ask(path, options) {
        options = options || {};
        const deadline = options.deadline || DEADLINE_MS;
        const controller = typeof AbortController === "function" ? new AbortController() : null;
        const init = { method: options.method || "GET", credentials: "same-origin", cache: "no-store", headers: {} };
        if (controller) { init.signal = controller.signal; }
        if (options.json !== undefined) {
            init.headers["Content-Type"] = "application/json";
            init.body = JSON.stringify(options.json);
        } else if (options.form) {
            init.body = options.form;
        }
        S.requests += 1;
        const started = Date.now();
        return new Promise(function (resolve) {
            let settled = false;
            const finish = function (body) {
                if (settled) { return; }
                settled = true;
                clearTimeout(timer);
                S.last = { path: path, status: body.status || 0, ok: !!body.ok, ms: Date.now() - started };
                resolve(body);
            };
            const timer = setTimeout(function () {
                if (controller) { try { controller.abort(); } catch (e) { /* gone already */ } }
                finish({ ok: false, unreached: true, timedOut: true,
                         error: "The WebUI did not answer in time. Refresh shows where things are." });
            }, deadline);
            let sent;
            try {
                sent = fetch(PREFIX + path, init);
            } catch (e) {
                finish({ ok: false, unreached: true, error: "The WebUI could not be reached." });
                return;
            }
            sent.then(function (response) {
                return response.json().catch(function () { return null; }).then(function (body) {
                    if (!body || typeof body !== "object" || Array.isArray(body)) {
                        body = { ok: false };
                    }
                    body.status = response.status;
                    if (!response.ok) { body.ok = false; }
                    // A refusal the server did not word -- a proxy's page, a
                    // request FastAPI would not read -- is said and logged here.
                    if (!body.ok && typeof body.error !== "string") {
                        body.error = "The WebUI refused that request (" + response.status + ").";
                        body.unworded = true;
                    }
                    finish(body);
                });
            }).catch(function () {
                finish({ ok: false, unreached: true, error: "The WebUI could not be reached." });
            });
        });
    }

    /* ------------------------------------------------------------------ */
    /* One manager                                                         */
    /* ------------------------------------------------------------------ */

    function createManager(host, view, sheet) {
        const M = {
            host: host,
            view: view,
            sheet: sheet || null,
            files: [],
            loaded: false,
            loading: null,
            query: "",
            current: null,
            saving: null,
            armed: 0,
            naming: null,
            leaving: null,
            pending: [],
            observer: null,
            destroyed: false
        };

        const root = el("div", CLASS);
        root.dataset.view = view;

        // The bar: search, New, Upload, Import, Refresh.
        const bar = el("div", CLASS + "-bar");
        const search = document.createElement("input");
        search.type = "search";
        search.className = CLASS + "-search";
        search.placeholder = "Search the wildcards";
        search.setAttribute("aria-label", "Search the wildcard files by name");
        search.autocomplete = "off";
        search.spellcheck = false;
        const newButton = button(CLASS + "-new", "New", "Make a new, empty wildcard file");
        const uploadButton = button(CLASS + "-upload", "Upload", "Add .txt files from this device");
        const picker = document.createElement("input");
        picker.type = "file";
        picker.multiple = true;
        picker.accept = ".txt,text/plain";
        picker.hidden = true;
        picker.className = CLASS + "-picker";
        const importButton = button(CLASS + "-import", "Import from Dynamic Prompts",
            "Copy the wildcard files of the Dynamic Prompts extension into this folder, never over a file here");
        const refreshButton = button(CLASS + "-refresh", "Refresh", "Read the folder again");
        bar.appendChild(search);
        bar.appendChild(newButton);
        bar.appendChild(uploadButton);
        bar.appendChild(picker);
        bar.appendChild(importButton);
        bar.appendChild(refreshButton);
        root.appendChild(bar);

        const status = el("div", CLASS + "-status");
        status.setAttribute("role", "status");
        status.setAttribute("aria-live", "polite");
        status.hidden = true;
        root.appendChild(status);

        const body = el("div", CLASS + "-body");
        const side = el("div", CLASS + "-side");
        const count = el("div", CLASS + "-count");
        const list = el("div", CLASS + "-list");
        list.setAttribute("role", "listbox");
        list.setAttribute("aria-label", "Wildcard files");
        side.appendChild(count);
        side.appendChild(list);

        const pane = el("div", CLASS + "-pane");
        const empty = el("div", CLASS + "-pane-empty",
            "Choose a file to see its lines, or press New. __name__ in a prompt draws one line of name.txt.");

        const naming = el("div", CLASS + "-naming");
        naming.hidden = true;
        const namingLabel = el("label", CLASS + "-naming-label");
        const namingText = el("span", CLASS + "-naming-text", "Name");
        const namingInput = document.createElement("input");
        namingInput.type = "text";
        namingInput.className = CLASS + "-naming-input";
        namingInput.autocomplete = "off";
        namingInput.spellcheck = false;
        namingInput.placeholder = "folder/name";
        namingLabel.appendChild(namingText);
        namingLabel.appendChild(namingInput);
        const namingOk = button(CLASS + "-naming-ok", "Make it");
        const namingCancel = button(CLASS + "-naming-cancel", "Cancel");
        naming.appendChild(namingLabel);
        naming.appendChild(namingOk);
        naming.appendChild(namingCancel);

        const leave = el("div", CLASS + "-leave");
        leave.hidden = true;
        leave.setAttribute("role", "alertdialog");
        const leaveText = el("span", CLASS + "-leave-text");
        const leaveKeep = button(CLASS + "-leave-keep", "Keep editing");
        const leaveDiscard = button(CLASS + "-leave-discard", "Discard");
        const leaveSave = button(CLASS + "-leave-save", "Save");
        leave.appendChild(leaveText);
        leave.appendChild(leaveKeep);
        leave.appendChild(leaveDiscard);
        leave.appendChild(leaveSave);

        const file = el("div", CLASS + "-file");
        file.hidden = true;
        const fileHead = el("div", CLASS + "-file-head");
        const fileName = el("code", CLASS + "-file-name");
        const fileCounts = el("small", CLASS + "-file-counts");
        fileHead.appendChild(fileName);
        fileHead.appendChild(fileCounts);
        const text = document.createElement("textarea");
        text.className = CLASS + "-text";
        text.spellcheck = false;
        text.setAttribute("aria-label", "The file's lines, one choice a line");
        text.wrap = "off";
        const notes = el("div", CLASS + "-notes");
        const actions = el("div", CLASS + "-actions");
        const saveButton = button(CLASS + "-save", "Save", "Save this file (Ctrl+Enter)");
        const renameButton = button(CLASS + "-rename", "Rename", "Give this file another name, or move it into a folder");
        const deleteButton = button(CLASS + "-delete", "Delete", "Delete this file");
        actions.appendChild(saveButton);
        actions.appendChild(renameButton);
        actions.appendChild(deleteButton);
        file.appendChild(fileHead);
        file.appendChild(text);
        file.appendChild(notes);
        file.appendChild(actions);

        const tryBox = el("div", CLASS + "-try");
        const tryHead = el("div", CLASS + "-try-head", "Try");
        const tryRow = el("div", CLASS + "-try-row");
        const tryPrompt = document.createElement("input");
        tryPrompt.type = "text";
        tryPrompt.className = CLASS + "-try-prompt";
        tryPrompt.placeholder = "A prompt with a __wildcard__ in it";
        tryPrompt.setAttribute("aria-label", "The prompt to try");
        tryPrompt.spellcheck = false;
        const seedLabel = el("label", CLASS + "-try-seed-label");
        seedLabel.appendChild(el("span", "", "Seed"));
        const trySeed = document.createElement("input");
        trySeed.type = "number";
        trySeed.step = "1";
        trySeed.className = CLASS + "-try-seed";
        trySeed.placeholder = "Random";
        seedLabel.appendChild(trySeed);
        const countLabel = el("label", CLASS + "-try-count-label");
        countLabel.appendChild(el("span", "", "Pictures"));
        const tryCount = document.createElement("input");
        tryCount.type = "number";
        tryCount.min = "1";
        tryCount.max = "10";
        tryCount.step = "1";
        tryCount.value = "4";
        tryCount.className = CLASS + "-try-count";
        countLabel.appendChild(tryCount);
        const tryButton = button(CLASS + "-try-go", "Try", "Draw the prompt for this many pictures, picture i from seed + i");
        tryRow.appendChild(tryPrompt);
        tryRow.appendChild(seedLabel);
        tryRow.appendChild(countLabel);
        tryRow.appendChild(tryButton);
        const tryNote = el("div", CLASS + "-try-note");
        tryNote.hidden = true;
        const tried = el("div", CLASS + "-tried");
        tryBox.appendChild(tryHead);
        tryBox.appendChild(tryRow);
        tryBox.appendChild(tryNote);
        tryBox.appendChild(tried);

        pane.appendChild(empty);
        pane.appendChild(naming);
        pane.appendChild(leave);
        pane.appendChild(file);
        pane.appendChild(tryBox);
        body.appendChild(side);
        body.appendChild(pane);
        root.appendChild(body);

        host.textContent = "";
        host.appendChild(root);
        host.dataset.mcWildcardsDrawn = "true";

        /* -- what the manager says ------------------------------------- */

        // ``kind``: "" plain, "warn" amber; ``action``: a button after the words.
        function say(words, kind, action) {
            status.textContent = "";
            if (!words) { status.hidden = true; status.removeAttribute("data-kind"); return; }
            status.appendChild(el("div", CLASS + "-status-text", words));
            if (action) { status.appendChild(action); }
            if (kind) { status.dataset.kind = kind; } else { status.removeAttribute("data-kind"); }
            status.hidden = false;
        }

        // A refusal the server worded is in the log already, written there when
        // it refused; one it never got to word is written from here.
        function failed(answer) {
            say(answer.error || "That did not work.", "warn");
            if (answer.unreached || answer.unworded) { logShown(answer.error, "warn"); }
        }

        /** An amber line of the page's own: said, and written to the log. */
        function warnHere(words, action) {
            say(words, "warn", action);
            logShown(words, "warn");
        }

        /* -- the list -------------------------------------------------- */

        function shown() {
            const query = M.query.trim().toLowerCase();
            if (!query) { return M.files; }
            return M.files.filter(function (entry) { return entry.name.toLowerCase().indexOf(query) >= 0; });
        }

        function drawList() {
            const found = shown();
            list.textContent = "";
            const limit = Math.min(found.length, MAX_DRAWN);
            for (let index = 0; index < limit; index += 1) {
                const entry = found[index];
                const item = el("div", CLASS + "-item");
                item.setAttribute("role", "option");
                item.tabIndex = 0;
                item.dataset.name = entry.name;
                item.title = called(entry.name);
                const selected = !!(M.current && M.current.name === entry.name);
                item.setAttribute("aria-selected", selected ? "true" : "false");
                item.appendChild(el("span", CLASS + "-item-name", entry.name));
                item.appendChild(el("small", CLASS + "-item-lines", plural(entry.lines, "line", "lines")));
                list.appendChild(item);
            }
            if (found.length > limit) {
                list.appendChild(el("div", CLASS + "-more",
                    (found.length - limit) + " more: search to find them."));
            }
            if (!M.files.length) {
                list.appendChild(el("div", CLASS + "-none", M.loaded
                    ? "No wildcard files yet. Press New, Upload .txt files, or Import from Dynamic Prompts."
                    : "Reading the folder..."));
            } else if (!found.length) {
                list.appendChild(el("div", CLASS + "-none", "No file's name holds that."));
            }
            count.textContent = M.query.trim()
                ? found.length + " of " + plural(M.files.length, "file", "files")
                : plural(M.files.length, "file", "files");
        }

        function keepEntry(entry) {
            if (!entry || !entry.name) { return; }
            const at = M.files.findIndex(function (known) { return known.name === entry.name; });
            const kept = { name: entry.name, lines: entry.lines, distinct: entry.distinct,
                           size: entry.size, modified: entry.modified, version: entry.version,
                           callable: entry.callable };
            if (at >= 0) { M.files[at] = kept; } else { M.files.push(kept); }
            M.files.sort(function (a, b) {
                const left = a.name.toLowerCase();
                const right = b.name.toLowerCase();
                return left < right ? -1 : left > right ? 1 : (a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
            });
        }

        function load(answer) {
            const take = function (reply) {
                if (!reply.ok) { failed(reply); return false; }
                M.files = Array.isArray(reply.files) ? reply.files.slice() : [];
                M.loaded = true;
                drawList();
                return true;
            };
            if (answer) { return Promise.resolve(take(answer)); }
            if (M.loading) { return M.loading; }
            drawList();
            M.loading = ask("/list").then(function (reply) {
                M.loading = null;
                return take(reply);
            });
            return M.loading;
        }

        /* -- leaving a file with changes ------------------------------- */

        function isDirty() {
            return !!(M.current && !file.hidden && !text.readOnly && text.value !== M.current.baseline);
        }

        function markDirty() {
            root.dataset.dirty = isDirty() ? "true" : "false";
            saveButton.textContent = isDirty() ? "Save *" : "Save";
        }

        function answerLeave(choice) {
            if (!M.leaving) { return; }
            const resolve = M.leaving;
            M.leaving = null;
            leave.hidden = true;
            resolve(choice);
        }

        /** Whether the file on screen may be left: asked when it has changes. */
        function confirmLeave() {
            if (!isDirty()) { return Promise.resolve(true); }
            const question = "Your changes to " + called(M.current.name) + " are not saved.";
            let asked;
            if (M.sheet && typeof M.sheet.ask === "function") {
                asked = M.sheet.ask(question);
            } else {
                if (M.leaving) { answerLeave("keep"); }
                asked = new Promise(function (resolve) { M.leaving = resolve; });
                leaveText.textContent = question;
                leave.hidden = false;
                try { leaveKeep.focus(); } catch (e) { /* fine */ }
            }
            return asked.then(function (choice) {
                if (choice === "save") { return save(); }
                return choice === "discard";
            });
        }

        /* -- one file -------------------------------------------------- */

        function closeNaming() {
            M.naming = null;
            naming.hidden = true;
        }

        function showEmpty() {
            M.current = null;
            file.hidden = true;
            empty.hidden = false;
            closeNaming();
            markDirty();
            drawList();
        }

        /** One note under the text; ``lines`` are line numbers, each a press
         *  that puts the caret on that line. */
        function noteLine(words, kind, lines, total) {
            const line = el("div", CLASS + "-note", words);
            if (kind) { line.dataset.kind = kind; }
            if (lines && lines.length) {
                total = total || lines.length;
                line.appendChild(document.createTextNode(total === 1 ? " Line " : " Lines "));
                lines.forEach(function (number, index) {
                    if (index) { line.appendChild(document.createTextNode(", ")); }
                    const go = button(CLASS + "-line", String(number), "Show line " + number);
                    go.dataset.line = String(number);
                    line.appendChild(go);
                });
                if (total > lines.length) {
                    line.appendChild(document.createTextNode(" and " + (total - lines.length) + " more"));
                }
                line.appendChild(document.createTextNode("."));
            }
            notes.appendChild(line);
        }

        /** The caret on line ``number`` of the text (from 1), the line chosen. */
        function goToLine(number) {
            const lines = text.value.split("\n");
            if (!(number >= 1 && number <= lines.length)) { return false; }
            let start = 0;
            for (let index = 0; index < number - 1; index += 1) { start += lines[index].length + 1; }
            const end = start + lines[number - 1].length;
            try {
                text.focus({ preventScroll: true });
                text.setSelectionRange(start, end);
            } catch (e) { return false; }
            const height = parseFloat(getComputedStyle(text).lineHeight) || 18;
            text.scrollTop = Math.max(0, (number - 3) * height);
            return true;
        }

        function showFile(entry, keepText) {
            const previous = M.current ? called(M.current.name) : "";
            // A text box keeps every line break as \n, so the text it is compared
            // with does too: a file written with \r\n is not "changed" by showing it.
            const baseline = typeof entry.text === "string" ? entry.text.replace(/\r\n?/g, "\n") : "";
            M.current = { name: entry.name, baseline: baseline, version: entry.version, file: entry };
            disarm();
            closeNaming();
            empty.hidden = true;
            file.hidden = false;
            fileName.textContent = called(entry.name);
            const counts = [plural(entry.lines, "line", "lines")];
            if (entry.distinct !== entry.lines) { counts.push(entry.distinct + " different"); }
            fileCounts.textContent = counts.join(", ");
            if (!keepText) { text.value = M.current.baseline; }
            text.hidden = !!entry.too_large;
            const writable = !entry.too_large && entry.inside !== false;
            text.readOnly = !writable;
            saveButton.disabled = !writable;
            renameButton.disabled = entry.inside === false;
            deleteButton.disabled = entry.inside === false;
            notes.textContent = "";
            if (entry.too_large) {
                noteLine("This file is more than 2 MB, too large to show here; it is drawn from all the same.", "");
            }
            if (entry.inside === false) {
                noteLine("This file is in a folder linked in from elsewhere: it is drawn from, and changed where it is.", "");
            }
            if (entry.undecodable) {
                noteLine("Some bytes of this file are not UTF-8: they are left out, as Dynamic Prompts left them out. " +
                         "Saving here writes the file without them.", "warn");
            }
            if (entry.callable === false) {
                noteLine("A name holding ( is not reached by __name__ in a prompt; a pattern such as __" +
                         entry.name.split("(")[0] + "*__ reaches it.", "warn");
            }
            if (entry.repeated_total) {
                noteLine(plural(entry.repeated_total, "line is", "lines are") + " written more than once. Each is " +
                         "drawn as one line: repeating a line does not make it more likely.", "");
            }
            (entry.warnings || []).forEach(function (warning) {
                noteLine(warning.message, "warn", warning.lines || [], warning.count);
            });
            if (!tryPrompt.value || tryPrompt.value === previous) { tryPrompt.value = called(entry.name); }
            markDirty();
            drawList();
        }

        function openFile(name) {
            if (M.destroyed) { return Promise.resolve(false); }
            return confirmLeave().then(function (ok) {
                if (!ok) { return false; }
                return ask("/file?name=" + encodeURIComponent(name)).then(function (answer) {
                    if (!answer.ok) {
                        failed(answer);
                        if (answer.code === "missing") { load(); }
                        return false;
                    }
                    say("");
                    showFile(answer.file, false);
                    return true;
                });
            });
        }

        /** Save the file on screen; answers whether it was saved. A press while a
         *  save is out is that save. */
        function save(force) {
            if (!M.current || text.readOnly) { return Promise.resolve(false); }
            if (M.saving) { return M.saving; }
            const sent = text.value;
            const payload = { name: M.current.name, text: sent };
            if (!force) { payload.version = M.current.version; }
            M.saving = ask("/write", { method: "POST", json: payload }).then(function (answer) {
                M.saving = null;
                if (!answer.ok) {
                    if (answer.code === "changed") {
                        const anyway = button(CLASS + "-save-anyway", "Save anyway");
                        anyway.addEventListener("click", function () { save(true); });
                        say(answer.error, "warn", anyway);
                    } else {
                        failed(answer);
                    }
                    return false;
                }
                // What was typed while the save was out stays, and counts as a change.
                const typed = text.value !== sent;
                keepEntry(answer.file);
                showFile(answer.file, typed);
                say("Saved " + called(answer.file.name) + ".");
                return true;
            });
            return M.saving;
        }

        function disarm() {
            if (M.armed) { clearTimeout(M.armed); }
            M.armed = 0;
            deleteButton.removeAttribute("data-armed");
            deleteButton.textContent = "Delete";
        }

        function pressDelete() {
            if (!M.current) { return; }
            if (!M.armed) {
                deleteButton.dataset.armed = "true";
                deleteButton.textContent = "Press again to delete";
                M.armed = setTimeout(disarm, ARM_MS);
                return;
            }
            disarm();
            const name = M.current.name;
            ask("/delete", { method: "POST", json: { name: name } }).then(function (answer) {
                if (!answer.ok) { failed(answer); return; }
                M.files = M.files.filter(function (entry) { return entry.name !== name; });
                showEmpty();
                say("Deleted " + called(name) + ".");
            });
        }

        function openNaming(mode) {
            if (mode === "rename" && !M.current) { return; }
            M.naming = mode;
            naming.hidden = false;
            namingText.textContent = mode === "rename" ? "New name" : "Name";
            namingOk.textContent = mode === "rename" ? "Rename" : "Make it";
            namingInput.value = mode === "rename" ? M.current.name : "";
            try { namingInput.focus(); namingInput.select(); } catch (e) { /* fine */ }
        }

        function confirmNaming() {
            const mode = M.naming;
            const typed = namingInput.value.trim();
            if (!mode) { return Promise.resolve(false); }
            if (!typed) { warnHere("A wildcard needs a name."); return Promise.resolve(false); }
            if (mode === "rename") {
                const from = M.current.name;
                return ask("/rename", { method: "POST", json: { name: from, to: typed } }).then(function (answer) {
                    if (!answer.ok) { failed(answer); return false; }
                    M.files = M.files.filter(function (entry) { return entry.name !== from; });
                    keepEntry(answer.file);
                    // The file as it was read, under its new name; what is typed stays.
                    showFile(Object.assign({}, M.current.file, answer.file), true);
                    say("Renamed to " + called(answer.name) + ".");
                    return true;
                });
            }
            return confirmLeave().then(function (ok) {
                if (!ok) { return false; }
                return ask("/write", { method: "POST", json: { name: typed, text: "", create: true } }).then(function (answer) {
                    if (!answer.ok) { failed(answer); return false; }
                    keepEntry(answer.file);
                    showFile(answer.file, false);
                    say("Made " + called(answer.file.name) + ". Write one choice a line, then Save.");
                    try { text.focus(); } catch (e) { /* fine */ }
                    return true;
                });
            });
        }

        /* -- upload, import, refresh ----------------------------------- */

        function upload(files, replace) {
            if (!files || !files.length) { return Promise.resolve(false); }
            const form = new FormData();
            files.forEach(function (entry) { form.append("files", entry, entry.name); });
            if (replace) { form.append("replace", "1"); }
            say("Uploading " + plural(files.length, "file", "files") + "...");
            return ask("/upload", { method: "POST", form: form, deadline: LONG_DEADLINE_MS }).then(function (answer) {
                if (!answer.ok) { failed(answer); return false; }
                const results = Array.isArray(answer.files) ? answer.files : [];
                const there = [];
                results.forEach(function (entry, index) {
                    if (entry.result === "exists" && files[index]) { there.push(files[index]); }
                });
                M.pending = there;
                const parts = [];
                if (answer.added) { parts.push("Added " + plural(answer.added, "file", "files") + "."); }
                if (answer.replaced) { parts.push("Replaced " + plural(answer.replaced, "file", "files") + "."); }
                if (answer.exists) { parts.push(plural(answer.exists, "file is", "files are") + " there already."); }
                const refusedOnes = results.filter(function (entry) { return entry.result === "refused"; });
                if (refusedOnes.length) {
                    parts.push(plural(refusedOnes.length, "file was", "files were") + " not added: " +
                        refusedOnes.slice(0, MAX_REASONS).map(function (entry) {
                            return entry.file + ": " + entry.reason;
                        }).join(" ") + (refusedOnes.length > MAX_REASONS ? " ..." : ""));
                }
                let action = null;
                if (there.length) {
                    action = button(CLASS + "-replace", there.length === 1 ? "Replace it" : "Replace them");
                    action.addEventListener("click", function () {
                        const again = M.pending;
                        M.pending = [];
                        upload(again, true);
                    });
                }
                say(parts.join(" "), refusedOnes.length ? "warn" : "", action);
                // The log is told how many, never which: a file's name is the user's.
                if (refusedOnes.length) {
                    logShown(plural(refusedOnes.length, "uploaded file was", "uploaded files were") +
                             " not added.", "warn");
                }
                load();
                return true;
            });
        }

        function importFromDynamicPrompts() {
            say("Copying from Dynamic Prompts' folder...");
            return ask("/import", { method: "POST", deadline: LONG_DEADLINE_MS }).then(function (answer) {
                if (!answer.ok) { failed(answer); return false; }
                if (!answer.found) {
                    say("Dynamic Prompts' wildcards folder was not found: put its .txt files in this folder by hand, or Upload them.");
                    return true;
                }
                if (answer.same_folder) {
                    say("Dynamic Prompts' wildcards folder is this one: there is nothing to copy.");
                    return true;
                }
                const parts = ["Copied " + plural(answer.copied, "file", "files") + " from Dynamic Prompts' folder."];
                if (answer.same) { parts.push(plural(answer.same, "was", "were") + " here already."); }
                if (answer.different) {
                    parts.push(plural(answer.different, "was", "were") + " left: another file of that name is here.");
                }
                if (answer.failed) { parts.push(plural(answer.failed, "file", "files") + " could not be copied."); }
                if (answer.others) {
                    parts.push(plural(answer.others, "JSON or YAML file was", "JSON or YAML files were") +
                               " not copied: only .txt files are wildcard files here.");
                }
                if (answer.failed) { warnHere(parts.join(" ")); } else { say(parts.join(" ")); }
                load();
                return true;
            });
        }

        function refresh() {
            return ask("/refresh", { method: "POST" }).then(function (answer) {
                if (!answer.ok) { failed(answer); return false; }
                load(answer);
                say("Read the folder again: " + plural(answer.count || 0, "file", "files") + ".");
                if (M.current && !isDirty()) {
                    const name = M.current.name;
                    const still = M.files.some(function (entry) { return entry.name === name; });
                    if (still) { return openFile(name); }
                    showEmpty();
                }
                return true;
            });
        }

        /* -- try ------------------------------------------------------- */

        function tryOut() {
            const template = tryPrompt.value.trim() ? tryPrompt.value : (M.current ? called(M.current.name) : "");
            const payload = { template: template, count: Number(tryCount.value) || 1 };
            const seed = trySeed.value.trim();
            if (seed) { payload.seed = seed; }
            tryNote.hidden = true;
            return ask("/try", { method: "POST", json: payload }).then(function (answer) {
                if (!answer.ok) { failed(answer); return false; }
                tried.textContent = "";
                (answer.pictures || []).forEach(function (picture) {
                    const row = el("div", CLASS + "-tried-item");
                    row.appendChild(el("small", CLASS + "-tried-seed", String(picture.seed)));
                    row.appendChild(el("span", CLASS + "-tried-text", picture.text));
                    tried.appendChild(row);
                });
                const said = [];
                if (!seed) { said.push("A random seed: " + answer.seed + "."); }
                if (answer.missing && answer.missing.length) {
                    said.push("No file has lines for " + answer.missing.map(called).join(", ") +
                              "; it stays in the prompt as written.");
                }
                if (isDirty()) { said.push("Try draws from the saved file; this one has changes not saved yet."); }
                tryNote.textContent = said.join(" ");
                tryNote.hidden = !said.length;
                return true;
            });
        }

        /* -- the keyboard and the presses ------------------------------ */

        search.addEventListener("input", function () {
            M.query = search.value;
            drawList();
        });

        list.addEventListener("click", function (event) {
            const item = event.target && event.target.closest ? event.target.closest("." + CLASS + "-item") : null;
            if (item && list.contains(item)) { openFile(item.dataset.name); }
        });
        list.addEventListener("keydown", function (event) {
            const item = event.target && event.target.closest ? event.target.closest("." + CLASS + "-item") : null;
            if (!item) { return; }
            if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                openFile(item.dataset.name);
            } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                event.preventDefault();
                const next = event.key === "ArrowDown" ? item.nextElementSibling : item.previousElementSibling;
                if (next && next.classList.contains(CLASS + "-item")) { next.focus(); }
            }
        });

        newButton.addEventListener("click", function () { openNaming("new"); });
        renameButton.addEventListener("click", function () { openNaming("rename"); });
        deleteButton.addEventListener("click", pressDelete);
        saveButton.addEventListener("click", function () { save(false); });
        uploadButton.addEventListener("click", function () { picker.click(); });
        picker.addEventListener("change", function () {
            const files = Array.prototype.slice.call(picker.files || []);
            picker.value = "";
            upload(files, false);
        });
        importButton.addEventListener("click", importFromDynamicPrompts);
        refreshButton.addEventListener("click", refresh);
        tryButton.addEventListener("click", tryOut);
        namingOk.addEventListener("click", confirmNaming);
        namingCancel.addEventListener("click", closeNaming);
        leaveKeep.addEventListener("click", function () { answerLeave("keep"); });
        leaveDiscard.addEventListener("click", function () { answerLeave("discard"); });
        leaveSave.addEventListener("click", function () { answerLeave("save"); });
        text.addEventListener("input", markDirty);
        notes.addEventListener("click", function (event) {
            const go = event.target && event.target.closest ? event.target.closest("." + CLASS + "-line") : null;
            if (go && notes.contains(go)) { goToLine(Number(go.dataset.line)); }
        });

        // Ctrl+Enter saves, and is not passed on: on the page it is Forge's Generate.
        // On the pop-over the sheet hears it first and saves through submit().
        root.addEventListener("keydown", function (event) {
            const target = event.target;
            if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                if (M.sheet) { return; }
                event.preventDefault();
                event.stopPropagation();
                if (target === namingInput) { confirmNaming(); } else if (target === text) { save(false); }
                return;
            }
            if (target === namingInput && event.key === "Enter") {
                event.preventDefault();
                event.stopPropagation();
                confirmNaming();
            } else if (target === namingInput && event.key === "Escape" && !M.sheet) {
                event.preventDefault();
                event.stopPropagation();
                closeNaming();
            } else if (target === tryPrompt && event.key === "Enter") {
                event.preventDefault();
                event.stopPropagation();
                tryOut();
            } else if (event.key === "Escape" && !M.sheet && M.leaving) {
                event.preventDefault();
                event.stopPropagation();
                answerLeave("keep");
            }
        });

        /* -- the manager's own ------------------------------------------ */

        M.root = root;
        M.load = load;
        M.openFile = openFile;
        M.save = save;
        M.refresh = refresh;
        M.upload = upload;
        M.tryOut = tryOut;
        M.isDirty = isDirty;
        M.confirmLeave = confirmLeave;
        /** What Escape and Ctrl+Enter on the pop-over do first: close what is open
         *  inside the manager; answers whether it handled the key. */
        M.escape = function () {
            if (M.naming) { closeNaming(); return true; }
            if (M.leaving) { answerLeave("keep"); return true; }
            return false;
        };
        M.submit = function () {
            if (M.naming) { return confirmNaming(); }
            return save(false);
        };
        M.destroy = function () {
            M.destroyed = true;
            disarm();
            if (M.observer) { M.observer.disconnect(); M.observer = null; }
            const at = S.managers.indexOf(M);
            if (at >= 0) { S.managers.splice(at, 1); }
        };

        drawList();
        S.managers.push(M);
        return M;
    }

    /* ------------------------------------------------------------------ */
    /* Where a manager is drawn                                            */
    /* ------------------------------------------------------------------ */

    /** A manager drawn into ``host``: its list is read the first time it is seen. */
    function mount(host, view) {
        if (!host || host.dataset.mcWildcardsDrawn === "true") { return null; }
        const manager = createManager(host, view || "settings", null);
        if (typeof IntersectionObserver === "function") {
            manager.observer = new IntersectionObserver(function (entries) {
                if (!entries.some(function (entry) { return entry.isIntersecting; })) { return; }
                if (manager.observer) { manager.observer.disconnect(); manager.observer = null; }
                manager.load();
            });
            manager.observer.observe(host);
        } else {
            manager.load();
        }
        note("drawn in " + (view || "settings"));
        return manager;
    }

    /** Every Settings row on the page that has no manager yet gets one; a manager
     *  whose row the page has drawn again is let go. */
    function scan() {
        let drawn = 0;
        S.managers.slice().forEach(function (manager) {
            if (manager.view !== "sheet" && !manager.host.isConnected) { manager.destroy(); }
        });
        document.querySelectorAll(HOST_SELECTOR).forEach(function (host) {
            if (host.dataset.mcWildcardsDrawn === "true") { return; }
            if (mount(host, "settings")) { drawn += 1; }
        });
        return drawn;
    }

    /** The manager on the shared pop-over; ``options.name`` opens that file. */
    function open(options) {
        options = options || {};
        const sheets = window.mcSheet;
        if (!sheets || typeof sheets.open !== "function") {
            logShown("The wildcards manager could not open: the pop-over is not on this page.", "warn");
            return null;
        }
        if (S.sheet && !S.sheet.closed) {
            if (options.name) { S.sheetManager.openFile(options.name); }
            return S.sheet;
        }
        let manager = null;
        const sheet = sheets.open({
            name: "wildcards",
            kind: "wildcards",
            title: "Wildcards",
            subtitle: "__name__ in a prompt draws one line of name.txt",
            request: function (reason) {
                if (reason === "escape" && manager.escape()) { return false; }
                manager.confirmLeave().then(function (ok) { if (ok) { sheet.close(reason); } });
                return false;
            },
            submit: function () { manager.submit(); },
            closed: function () {
                manager.destroy();
                if (S.sheet === sheet) { S.sheet = null; S.sheetManager = null; }
            }
        });
        manager = createManager(sheet.body, "sheet", sheet);
        const close = el("button", CLASS + "-close", "Close");
        close.type = "button";
        close.title = "Close (Escape)";
        close.addEventListener("click", function () { sheet.request("close"); });
        sheet.end.appendChild(close);
        S.sheet = sheet;
        S.sheetManager = manager;
        manager.load().then(function () { if (options.name) { manager.openFile(options.name); } });
        note("opened on the pop-over");
        return sheet;
    }

    function state() {
        return {
            version: VERSION,
            managers: S.managers.map(function (manager) {
                return { view: manager.view, files: manager.files.length, loaded: manager.loaded,
                         current: manager.current ? manager.current.name : null, dirty: manager.isDirty(),
                         drawn: manager.host.isConnected };
            }),
            requests: S.requests,
            last: S.last ? Object.assign({}, S.last) : null,
            sheet: !!(S.sheet && !S.sheet.closed),
            notes: S.notes.slice()
        };
    }

    try {
        if (typeof onUiLoaded === "function") { onUiLoaded(scan); }
        if (typeof onAfterUiUpdate === "function") { onAfterUiUpdate(scan); }
    } catch (e) { /* a page without Forge's hooks asks scan() itself */ }
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", scan);
    } else {
        scan();
    }

    window.mcWildcards = {
        version: VERSION,
        open: open,
        mount: mount,
        scan: scan,
        state: state,
        debug: state
    };
})();
