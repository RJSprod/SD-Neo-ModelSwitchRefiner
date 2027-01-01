// Model Chain -- the message editor.
//
// One small dialog for editing a message, the Forge Assistant's panel's. Asked
// for in one sentence: "when i choose to edit, i want a simple pop up. It
// should have the current text in an input field, cancel, and a done button."
// So that is the whole of it -- a heading saying whose message, the words in a
// box, Cancel and Done -- and whoever opened it says what Done means. LLM
// Studio's Conversation opened it too, over its edit row, until 2026-12-07,
// when that row became the editor at the user's word ("now that we have a
// pretty good edit view thanks to text resize, lets remove that edit pop up
// ... edits take place in the normal prompt input field"): the row is in the
// send box's place, the send box's draft kept behind it. The panel has no
// such row, and keeps this.
//
// Why a dialog of our own and not the browser's
// ---------------------------------------------
// `window.prompt` is one line of the browser's chrome, with no room to read a
// long prompt and, on a phone, a modal over everything. Editing in the
// composer's own box, which the panel did next, displaced the draft, turned
// Send into Save and needed a strip to say which message the box held -- and
// LLM Studio's edit row did the same under its transcript. A native `<dialog>`
// in the top layer contains focus, takes Escape, and needs neither surface to
// change shape.
//
// Why it is not `showModal()`
// ---------------------------
// "I am still getting very bad performance when opening the edit" (2027-01-01).
// A modal dialog makes everything else on the page inert, and the browser works
// out the style of every element again to do it -- Forge's page has tens of
// thousands -- once as it opens and once as it closes: 0.4 s each on a page of
// that size with a slowed processor, the whole page standing still. The dialog
// is shown in a layer of its own instead (`layer`): a popover over the whole
// window, in the same top layer, that takes every press meant for the page, with
// the Tab key kept inside it (`keepInside`). A browser without popovers has
// `showModal()` as before.
//
// Why it is not full screen
// -------------------------
// "This new pop up should not be full screen, make it reasonable, and
// responsive to the browser available space so it also looks good on mobile."
// It is sized from the *visual* viewport -- the glass, not the layout viewport,
// which on a phone is wider than the screen and does not shrink for the
// keyboard -- no wider than MAX_WIDTH, MARGIN from every edge at most, and
// placed a third of the spare room from the top so the keyboard, which takes
// the bottom, leaves it alone. The box grows with the words up to what the
// glass leaves for it and scrolls past that.
//
// Keys: Enter is Done, Shift+Enter starts a new line, Escape is Cancel. A
// composition in progress (an IME) owns its own Enter. Ctrl/Cmd+Enter is Done
// too, and goes no further than the box: Forge's script.js presses the tab's
// Generate on it from the document, behind the dialog.
//
// The contract with whoever opens it
// ----------------------------------
//   window.mcMessageEditor.open({title, text, placeholder, done, cancel,
//                                picture, pictures, textSize, warning,
//                                doneLabel, doneTitle, hint, tools})
//
// `picture` is the message's picture, shown above the words (2026-12-06:
// "add the attached image to the edit pop up when i edit a message i
// previously sent with an image. I should see that message image in the edit
// pop up"): `{src}` -- an address the page can load as it is -- or `{load}`, a
// function answering the address or a promise of it, for a picture that has
// to be fetched first (the panel's, behind the page's key); `{missing: true}`
// for a message whose picture is gone, which the frame says without naming
// anything; and `alt`, if the opener has better words than "This message’s
// picture". Leave it out for a message without one. It is only shown: the
// picture stays the message's whatever Done or Cancel does.
//
// `pictures` is every picture the message carries, in a strip over the words,
// each with a ✕, and a + that adds more (Conversation+'s Edit, 2026-12-26: "I
// want to see them all, and be able to delete, or add more"):
// `{items, most, upload, release, pasted, refuse}`. `items` are `{key, name,
// video}` with a `picture`'s own `src`, `load` or `missing`; `most` how many a
// message carries; `upload(file)` a promise of `{token}`; `release(token)` gives
// one up that will not be sent; `pasted(event, box)` the picture files of a
// paste; `refuse(file, items)` why a file cannot be added, or nothing. Done is
// then `done(text, {keep, tokens, changed})`: the keys that stay, the uploads'
// tokens, and whether either differs from what was there. It waits for an
// upload still on its way.
//
// `warning` is a line over the words saying what Done will do when it is more
// than a change of words, and `doneLabel` and `doneTitle` name Done for it:
// Conversation+'s Edit sends the message again and keeps what was there
// (2026-12-25), and its Done is "Send again". The hint under the box names the
// same word. Left out, the dialog is as it always was.
//
// `tools(box, dialog)` is called once the dialog shows, with its text box and
// itself, and answers `{close}`, called as the dialog goes: Conversation+'s @
// lists over an edited message (2026-12-25: "add the ability for me to call
// tools inside of the edit of a previous message"). `hint` is a sentence more
// under the box, after the keys.
//
// `textSize` is the size, in pixels, the words are typed at -- the
// conversation's own typing size, so the box an edit is typed in is the box
// the message was typed in. Never under 16 (a phone zooms the page for a
// smaller box); left out, the page's own size.
//
// `done(text)` is called with the box's words and may answer at once or with
// a promise. An answer of `{ok: false, message}` keeps the dialog open with
// the message under the box -- the server refused the edit, say -- and any
// other answer closes it. `cancel()` is called when the edit is given up:
// Cancel, Escape, or a second `open` replacing this one. Nothing here knows
// what a message is; it holds words and hands them back.

(function () {
    "use strict";

    const HEADING_ID = "mc-message-editor-heading";
    // From the glass's edges, at most; and the dialog's width, at most.
    const MARGIN = 16;
    const MAX_WIDTH = 560;
    const MIN_WIDTH = 240;
    const MIN_HEIGHT = 160;
    // The box's floor: about four lines.
    const MIN_BOX = 96;
    // The picture's height, at most: a share of the room the glass gives the
    // dialog, between a thumbnail and a fair look at it, so the words always
    // keep their box under it.
    const PICTURE_SHARE = 0.3;
    const PICTURE_MIN = 64;
    const PICTURE_MAX = 280;
    // The typing size's floor: under 16 px a phone zooms the page when the box
    // is tapped.
    const TEXT_FLOOR = 16;
    const TEXT_CEILING = 48;
    const TOO_MANY = "A message carries at most ";
    const NOT_USED = "That picture could not be used.";

    function make(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function button(className, text, title) {
        const node = make("button", className, text);
        node.type = "button";
        if (title) node.title = title;
        return node;
    }

    /** The glass: what is actually on the screen. */
    function glass() {
        const view = window.visualViewport;
        if (view && view.width > 0 && view.height > 0) {
            return {left: view.offsetLeft || 0, top: view.offsetTop || 0,
                    width: view.width, height: view.height};
        }
        const root = document.documentElement || {};
        return {left: 0, top: 0,
                width: root.clientWidth || window.innerWidth || 360,
                height: root.clientHeight || window.innerHeight || 640};
    }

    /** What has the keyboard, a shadow root's own where it is in one. */
    function focused() {
        let found = document.activeElement || null;
        while (found && found.shadowRoot && found.shadowRoot.activeElement) found = found.shadowRoot.activeElement;
        return found && found !== document.body ? found : null;
    }

    function Editor() {
        this.dialog = null;
        // The popover the dialog is shown in, where the browser has them, and what had
        // the keyboard before it.
        this.layer = null;
        this.before = null;
        this.controls = {};
        // What the opener put over the box while it is open (`tools`).
        this.tools = null;
        // The edit open now: whoever asked, and what Done and Cancel mean.
        this.request = null;
        this.shown = false;
        this.busy = false;
        this.room = 0;
        // Which open the picture being fetched belongs to: a second open
        // while the first's picture is still on its way must not be shown
        // the first's.
        this.pictureTicket = 0;
        this.pictureMissing = null;
        // The strip's (`pictures`): what the opener gave, and a tile for each
        // picture there now -- `{key, node}` of the message's own, `{file, token,
        // ready, node}` of one added here.
        this.pictures = null;
        this.tiles = [];
    }

    Editor.prototype.isOpen = function () {
        return this.shown;
    };

    Editor.prototype.open = function (options) {
        options = options || {};
        if (!this.dialog) this.build();
        // A second request while one is open replaces it, and the first is
        // told it was given up -- its Done can no longer come.
        if (this.shown && this.request) this.giveUp();
        this.dropTools();
        this.request = {done: options.done, cancel: options.cancel};
        const c = this.controls;
        c.heading.textContent = options.title || "Edit message";
        c.text.value = String(options.text === undefined || options.text === null
            ? "" : options.text);
        c.text.placeholder = options.placeholder || "";
        // What Done does, when the opener says it is more than new words.
        const warning = String(options.warning || "");
        c.warning.textContent = warning;
        c.warning.hidden = !warning;
        const label = String(options.doneLabel || "Done");
        c.done.textContent = label;
        c.done.title = String(options.doneTitle || "Replace the message with these words");
        c.hint.textContent = "Enter is " + label + ". Shift+Enter starts a new line."
            + (options.hint ? " " + options.hint : "");
        this.setTextSize(options.textSize);
        this.showPicture(options.picture);
        this.showPictures(options.pictures);
        this.note("", "info");
        this.setBusy(false);
        this.show();
        this.fit();
        c.text.focus();
        try {
            const end = c.text.value.length;
            c.text.setSelectionRange(end, end);
        } catch (error) { /* a box that will not take a caret still takes the edit */ }
        if (typeof options.tools === "function") {
            try {
                this.tools = options.tools(c.text, this.dialog) || null;
            } catch (error) {
                // The words can still be typed.
                console.error("Model Chain: the edit's tools could not be shown", error);
            }
        }
        return true;
    };

    /** Take away what `tools` put over the box. */
    Editor.prototype.dropTools = function () {
        const tools = this.tools;
        this.tools = null;
        if (tools && typeof tools.close === "function") tools.close();
    };

    Editor.prototype.show = function () {
        const dialog = this.dialog;
        if (this.shown) return;
        this.shown = true;
        this.before = focused();
        if (this.layer) {
            try {
                dialog.setAttribute("open", "");
                this.layer.showPopover();
                this.follow(true);
                return;
            } catch (error) {
                // Not to be had after all: the dialog on the page's body, as a modal one.
                dialog.removeAttribute("open");
                document.body.appendChild(dialog);
                document.body.removeChild(this.layer);
                this.layer = null;
            }
        }
        try {
            if (typeof dialog.showModal === "function") dialog.showModal();
            else dialog.setAttribute("open", "");
        } catch (error) {
            dialog.setAttribute("open", "");
        }
        this.follow(true);
    };

    /** Put the dialog away. Says nothing to whoever opened it: `done` and
     *  `cancel` decide that first. */
    Editor.prototype.close = function () {
        if (!this.shown) return false;
        this.shown = false;
        this.follow(false);
        this.dropTools();
        this.showPictures(null);
        if (this.layer) {
            this.dialog.removeAttribute("open");
            this.layer.hidePopover();
        } else if (typeof this.dialog.close === "function") this.dialog.close();
        else this.dialog.removeAttribute("open");
        // The keyboard back where it was, as a modal dialog gives it back.
        const before = this.before;
        this.before = null;
        if (this.layer && before && before.isConnected && typeof before.focus === "function") {
            before.focus({preventScroll: true});
        }
        return true;
    };

    /** Done. The words go to whoever asked, and the dialog waits for the
     *  answer with Done greyed out: `{ok: false, message}` keeps it open and
     *  says why under the box; anything else closes it. */
    Editor.prototype.done = function () {
        if (!this.shown || this.busy) return Promise.resolve(false);
        const request = this.request;
        const text = this.controls.text.value;
        const finish = request && request.done;
        this.setBusy(true);
        this.note("", "info");
        const finished = () => {
            if (typeof finish !== "function") return {ok: true};
            return this.pictures ? finish(text, this.chosenPictures()) : finish(text);
        };
        let answer;
        try {
            const waiting = this.tiles.filter((tile) => tile.ready && !tile.token);
            if (waiting.length) {
                this.note("Waiting for your picture…", "info");
                answer = Promise.all(waiting.map((tile) => tile.ready)).then(() => {
                    // Given up, or replaced, while it uploaded: nothing is sent.
                    if (this.request !== request) return {ok: false};
                    if (this.tiles.some((tile) => tile.failed)) return {ok: false, message: NOT_USED + " Take it off first."};
                    this.note("", "info");
                    return finished();
                });
            } else {
                answer = finished();
            }
        } catch (error) {
            answer = {ok: false, message: (error && error.message)
                || "That edit could not be saved."};
        }
        return Promise.resolve(answer).then((outcome) => outcome, (error) => ({
            ok: false, message: (error && error.message) || "That edit could not be saved.",
        })).then((outcome) => {
            // Replaced or given up while the answer was on its way: whatever
            // it was, it is not this dialog's to show any more.
            if (this.request !== request) return false;
            this.setBusy(false);
            if (outcome && outcome.ok === false) {
                this.note(outcome.message || "That edit was refused.", "error");
                this.controls.text.focus();
                return false;
            }
            this.request = null;
            // What was added is the message's now: not given up as the strip goes.
            this.tiles.forEach((tile) => { tile.token = ""; });
            this.close();
            return true;
        });
    };

    /** Cancel, Escape: the edit is given up and the dialog goes. Allowed
     *  while a Done is still being answered -- a save that takes a minute is
     *  not a reason to be stuck in front of it -- and whoever asked is told,
     *  so a late answer lands on nothing. */
    Editor.prototype.cancel = function () {
        if (!this.shown) return false;
        this.giveUp();
        this.close();
        return true;
    };

    Editor.prototype.giveUp = function () {
        const request = this.request;
        this.request = null;
        this.setBusy(false);
        if (request && typeof request.cancel === "function") {
            try {
                request.cancel();
            } catch (error) {
                console.error("Model Chain: the edit's cancel failed", error);
            }
        }
    };

    /** The message's picture over the words, or no frame at all. A picture
     *  that cannot be shown -- gone, refused, not a picture -- leaves the
     *  frame saying so, never the file's name. */
    Editor.prototype.showPicture = function (picture) {
        const c = this.controls;
        const ticket = ++this.pictureTicket;
        const figure = c.figure;
        const image = c.picture;
        if (!figure || !image) return;
        image.removeAttribute("src");
        figure.classList.remove("mc-message-editor-figure-missing");
        this.pictureMissing = null;
        figure.hidden = !picture;
        if (!picture) return;
        image.alt = picture.alt || "This message’s picture";
        const missing = () => {
            if (ticket !== this.pictureTicket) return;
            image.removeAttribute("src");
            figure.classList.add("mc-message-editor-figure-missing");
            if (this.shown) this.fit();
        };
        this.pictureMissing = missing;
        if (picture.missing) {
            missing();
            return;
        }
        let source;
        try {
            source = typeof picture.load === "function" ? picture.load() : picture.src;
        } catch (error) {
            missing();
            return;
        }
        Promise.resolve(source).then((address) => {
            if (ticket !== this.pictureTicket) return;
            if (!address) {
                missing();
                return;
            }
            image.src = String(address);
        }, missing);
    };

    // -- the strip ---------------------------------------------------------------- //

    /** Every picture of the message in a row, each with its ✕, and + at its end; or, with
     *  nothing, the strip put away and whatever was added and not sent given up. */
    Editor.prototype.showPictures = function (pictures) {
        const c = this.controls;
        if (!c.strip) return;
        this.tiles.forEach((tile) => this.letGoOf(tile));
        this.tiles = [];
        this.pictures = pictures || null;
        c.strip.hidden = !pictures;
        c.tiles.textContent = "";
        if (!pictures) return;
        (pictures.items || []).forEach((item) => {
            const tile = {key: item.key, video: !!item.video};
            this.drawTile(tile, item.name || "Picture");
            this.fillTile(tile, item);
        });
        this.countPictures();
    };

    Editor.prototype.drawTile = function (tile, name) {
        const node = make("span", "mc-message-editor-tile");
        node.setAttribute("role", "listitem");
        node.title = name;
        const image = make("img", "mc-message-editor-thumb");
        image.alt = name;
        node.appendChild(image);
        const drop = button("mc-message-editor-drop", "\u2715", "Take it off this message");
        drop.setAttribute("aria-label", "Take " + name + " off this message");
        drop.addEventListener("click", () => {
            if (this.busy) return;
            this.tiles = this.tiles.filter((one) => one !== tile);
            this.letGoOf(tile);
            tile.gone = true;
            if (node.parentNode) node.parentNode.removeChild(node);
            this.countPictures();
            this.note("", "info");
            this.fit();
            this.controls.text.focus();
        });
        node.appendChild(drop);
        tile.node = node;
        tile.image = image;
        this.tiles.push(tile);
        this.controls.tiles.appendChild(node);
        return tile;
    };

    /** The message's own picture in its tile, or the tile saying it is gone. */
    Editor.prototype.fillTile = function (tile, item) {
        const missing = () => tile.node.classList.add("mc-message-editor-tile-missing");
        tile.image.addEventListener("error", missing);
        if (item.video) tile.node.classList.add("mc-message-editor-tile-video");
        if (item.missing) return missing();
        let source;
        try {
            source = typeof item.load === "function" ? item.load() : item.src;
        } catch (error) {
            return missing();
        }
        Promise.resolve(source).then((address) => {
            if (address) tile.image.src = String(address);
            else missing();
        }, missing);
        return undefined;
    };

    /** Picked or pasted: each a tile at once, uploaded behind it. */
    Editor.prototype.addPictures = function (files) {
        const pictures = this.pictures;
        if (!pictures || !this.shown || this.busy) return;
        const most = Number(pictures.most) || 0;
        for (const file of files) {
            const said = typeof pictures.refuse === "function" ? pictures.refuse(file, this.tiles) : "";
            if (said || (most && this.tiles.length >= most)) {
                this.note(said || TOO_MANY + most + " pictures.", "warn");
                break;
            }
            const tile = this.drawTile({file}, file.name || "Picture");
            tile.preview = URL.createObjectURL(file);
            tile.image.src = tile.preview;
            tile.node.classList.add("mc-message-editor-tile-uploading");
            tile.ready = Promise.resolve(pictures.upload(file)).then((found) => {
                tile.token = String((found && found.token) || "");
                if (!tile.token) throw new Error(NOT_USED);
                // Taken off, or the edit given up, while it uploaded.
                if (tile.gone && typeof pictures.release === "function") pictures.release(tile.token);
            }).catch((error) => {
                tile.failed = true;
                tile.node.classList.add("mc-message-editor-tile-missing");
                if (!tile.gone) this.note((error && error.message) || NOT_USED, "error");
            }).then(() => tile.node.classList.remove("mc-message-editor-tile-uploading"));
        }
        this.countPictures();
        this.fit();
    };

    /** + goes once the message is full. */
    Editor.prototype.countPictures = function () {
        const most = Number(this.pictures && this.pictures.most) || 0;
        this.controls.add.hidden = !this.pictures || typeof this.pictures.upload !== "function"
            || (most > 0 && this.tiles.length >= most);
    };

    Editor.prototype.letGoOf = function (tile) {
        tile.gone = true;
        if (tile.preview) URL.revokeObjectURL(tile.preview);
        tile.preview = "";
        const pictures = this.pictures;
        if (tile.token && pictures && typeof pictures.release === "function") pictures.release(tile.token);
        tile.token = "";
    };

    /** What Done is told: the message's own that stay, and what was added. */
    Editor.prototype.chosenPictures = function () {
        const keep = this.tiles.filter((tile) => !tile.file).map((tile) => tile.key);
        const tokens = this.tiles.map((tile) => tile.token).filter(Boolean);
        return {keep, tokens, changed: tokens.length > 0
            || keep.length !== ((this.pictures && this.pictures.items) || []).length};
    };

    /** The words at the opener's typing size, never under the floor. */
    Editor.prototype.setTextSize = function (size) {
        const style = this.dialog && this.dialog.style;
        if (!style || typeof style.setProperty !== "function") return;
        const pixels = Number(size);
        if (!size || !Number.isFinite(pixels) || pixels <= 0) {
            style.removeProperty("--mc-message-editor-size");
            return;
        }
        const held = Math.max(TEXT_FLOOR, Math.min(TEXT_CEILING, Math.round(pixels)));
        style.setProperty("--mc-message-editor-size", held + "px");
    };

    Editor.prototype.setBusy = function (on) {
        this.busy = !!on;
        const c = this.controls;
        if (c.done) c.done.disabled = this.busy;
        if (this.dialog) this.dialog.dataset.busy = String(this.busy);
    };

    Editor.prototype.note = function (text, kind) {
        const note = this.controls.note;
        if (!note) return;
        note.textContent = text || "";
        note.dataset.kind = kind || "info";
        // A red or amber note -- an edit refused -- is the extension's log's
        // as well (mc_shown.js: once, its words only; never the message).
        if (text && (kind === "warn" || kind === "error")) {
            try {
                const shown = window.mcShown;
                if (shown && typeof shown.say === "function") shown.say(text, kind, "the message editor");
            } catch (error) { /* the log is never why the note was not drawn */ }
        }
    };

    /** Where it goes and how big it is, from the glass.
     *
     * `position: fixed` -- the top layer's too -- is placed in the layout
     * viewport, and on a phone that is not the screen whenever the page is
     * wider than it is. The visual viewport is what is on the glass, and it
     * also shrinks when a phone's keyboard opens; the dialog is centred
     * across it, no wider than MAX_WIDTH, and placed a third of the spare
     * room down so the keyboard, which takes the bottom, leaves it alone.
     */
    Editor.prototype.fit = function () {
        const dialog = this.dialog;
        const style = dialog && dialog.style;
        if (!style) return;
        const box = glass();
        const wide = Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, box.width - 2 * MARGIN));
        this.room = Math.max(MIN_HEIGHT, box.height - 2 * MARGIN);
        style.left = Math.round(box.left + (box.width - wide) / 2) + "px";
        style.width = Math.round(wide) + "px";
        style.maxHeight = Math.round(this.room) + "px";
        style.right = "auto";
        style.bottom = "auto";
        style.margin = "0";
        // The picture's share of the room, before the box is given the rest.
        const picture = this.controls.picture;
        if (picture && picture.style) {
            const most = Math.max(PICTURE_MIN, Math.min(PICTURE_MAX, this.room * PICTURE_SHARE));
            picture.style.maxHeight = Math.round(most) + "px";
        }
        this.grow();
        // `tall` is at most the room, so the spare is at least two margins
        // and a third of it never reaches past the bottom one.
        const tall = Math.min(dialog.offsetHeight || 0, this.room);
        const spare = Math.max(0, box.height - tall);
        style.top = Math.round(box.top + Math.max(MARGIN, spare / 3)) + "px";
    };

    /** The box takes the words' height, up to what the glass leaves for it
     *  once the heading, the lines and the buttons have had theirs. */
    Editor.prototype.grow = function () {
        const dialog = this.dialog;
        const text = this.controls.text;
        if (!dialog || !text) return;
        text.style.height = "auto";
        const chrome = Math.max(0, (dialog.offsetHeight || 0) - (text.offsetHeight || 0));
        const most = Math.max(MIN_BOX, (this.room || 0) - chrome);
        const wanted = Math.max(MIN_BOX, text.scrollHeight || 0);
        text.style.height = Math.round(Math.min(wanted, most)) + "px";
        text.style.overflowY = wanted > most ? "auto" : "hidden";
    };

    /** Refit while open: a keyboard, a rotation, a pinch. */
    Editor.prototype.follow = function (on) {
        const view = window.visualViewport;
        if (!view || typeof view.addEventListener !== "function") return;
        if (!this._refit) this._refit = () => this.fit();
        const verb = on ? "addEventListener" : "removeEventListener";
        view[verb]("resize", this._refit);
        view[verb]("scroll", this._refit);
    };

    /** Tab goes round inside the dialog, as in a modal one. */
    Editor.prototype.keepInside = function (event) {
        if (event.key !== "Tab" || !this.layer || event.altKey || event.ctrlKey || event.metaKey) return;
        const stops = Array.prototype.filter.call(
            this.dialog.querySelectorAll("button, textarea, input, select, a[href]"),
            (node) => !node.disabled && node.tabIndex >= 0 && node.getClientRects().length > 0);
        if (!stops.length) return;
        const edge = event.shiftKey ? stops[0] : stops[stops.length - 1];
        if (document.activeElement !== edge && this.dialog.contains(document.activeElement)) return;
        event.preventDefault();
        (event.shiftKey ? stops[stops.length - 1] : stops[0]).focus();
    };

    Editor.prototype.keyed = function (event) {
        if (event.isComposing || event.keyCode === 229) return;   // IME
        if (event.key !== "Enter") return;
        if (event.ctrlKey || event.metaKey) {
            // Forge's script.js presses the tab's Generate on Ctrl+Enter from
            // the document: this one is the dialog's.
            event.stopPropagation();
        }
        // Shift+Enter is the browser's own new line. Enter, and Ctrl or Cmd
        // with it, is Done.
        if (event.shiftKey) return;
        event.preventDefault();
        this.done();
    };

    Editor.prototype.build = function () {
        const c = this.controls;
        const dialog = make("dialog", "mc-message-editor");
        // Said out loud rather than left implicit in the tag: the Forge
        // Assistant's focus mode hides what sits beside the focused workspace
        // unless it carries one of these.
        dialog.setAttribute("role", "dialog");
        dialog.setAttribute("aria-modal", "true");
        dialog.setAttribute("aria-labelledby", HEADING_ID);
        const sheet = make("div", "mc-message-editor-sheet");
        dialog.appendChild(sheet);

        const heading = make("h2", "mc-message-editor-heading", "Edit message");
        heading.id = HEADING_ID;
        sheet.appendChild(heading);

        // What Done will do, when the opener says it is more than new words
        // (`warning`): over the words, so it is read before them.
        const warning = make("p", "mc-message-editor-warning");
        warning.hidden = true;
        sheet.appendChild(warning);

        // The message's picture, when it has one: above the words, as it sits
        // above them in the bubble.
        const figure = make("figure", "mc-message-editor-figure");
        figure.hidden = true;
        const picture = make("img", "mc-message-editor-picture");
        picture.alt = "This message’s picture";
        // A picture arriving changes the dialog's height, and so where it
        // sits and what the box may take.
        picture.addEventListener("load", () => {
            if (this.shown) this.fit();
        });
        picture.addEventListener("error", () => {
            if (picture.getAttribute("src") && this.pictureMissing) this.pictureMissing();
        });
        figure.appendChild(picture);
        figure.appendChild(make("span", "mc-message-editor-picture-note",
                                "\u{1F5BC} Picture unavailable"));
        sheet.appendChild(figure);

        // Every picture of the message, when it is the opener's to change (`pictures`):
        // one row that scrolls sideways, + at its end.
        const strip = make("div", "mc-message-editor-strip");
        strip.hidden = true;
        const tiles = make("span", "mc-message-editor-tiles");
        tiles.setAttribute("role", "list");
        tiles.setAttribute("aria-label", "This message’s pictures");
        const add = button("mc-message-editor-add", "+", "Add pictures");
        add.setAttribute("aria-label", "Add pictures");
        const file = make("input", "mc-message-editor-file");
        file.type = "file";
        file.accept = "image/*";
        file.multiple = true;
        file.hidden = true;
        add.addEventListener("click", () => {
            file.value = "";
            file.click();
        });
        file.addEventListener("change", () => {
            this.addPictures(Array.prototype.slice.call(file.files || []));
            file.value = "";
        });
        strip.appendChild(tiles);
        strip.appendChild(add);
        strip.appendChild(file);
        sheet.appendChild(strip);

        const text = make("textarea", "mc-message-editor-text");
        text.setAttribute("aria-labelledby", HEADING_ID);
        text.rows = 4;
        text.spellcheck = true;
        text.addEventListener("input", () => this.grow());
        text.addEventListener("keydown", (event) => this.keyed(event));
        text.addEventListener("paste", (event) => {
            const pasted = this.pictures && this.pictures.pasted;
            const files = typeof pasted === "function" ? pasted(event, text) : null;
            if (files && files.length) this.addPictures(files);
        });
        sheet.appendChild(text);

        const hint = make("p", "mc-message-editor-hint",
                          "Enter is Done. Shift+Enter starts a new line.");
        sheet.appendChild(hint);
        const note = make("p", "mc-message-editor-note");
        note.setAttribute("role", "status");
        sheet.appendChild(note);

        const foot = make("div", "mc-message-editor-foot");
        const cancel = button("mc-message-editor-action mc-message-editor-cancel",
                              "Cancel", "Keep the message as it was");
        const done = button("mc-message-editor-action mc-message-editor-done",
                            "Done", "Replace the message with these words");
        cancel.addEventListener("click", () => this.cancel());
        done.addEventListener("click", () => this.done());
        foot.appendChild(cancel);
        foot.appendChild(done);
        sheet.appendChild(foot);

        // Escape is the browser's `cancel` on a modal dialog. Taken over so
        // whoever opened the edit hears it was given up; and read from the
        // key as well, for a dialog opened without `showModal`, where the
        // browser sends no `cancel`.
        dialog.addEventListener("cancel", (event) => {
            event.preventDefault();
            this.cancel();
        });
        dialog.addEventListener("keydown", (event) => {
            this.keepInside(event);
            if (event.key !== "Escape") return;
            event.preventDefault();
            event.stopPropagation();
            this.cancel();
        });

        Object.assign(c, {heading, warning, figure, picture, strip, tiles, add, file, text, hint, note, cancel, done});
        if (typeof dialog.showPopover === "function") {
            const layer = make("div", "mc-message-editor-layer");
            layer.setAttribute("popover", "manual");
            // Over the page like the dialog in it, to whatever asks (the Forge Assistant's
            // focus mode, its tap outside, the pop-over's Escape).
            layer.setAttribute("role", "presentation");
            layer.setAttribute("aria-modal", "true");
            // A press beside the dialog is nobody's, and leaves the keyboard in the words.
            layer.addEventListener("mousedown", (event) => {
                if (event.target === layer) event.preventDefault();
            });
            layer.appendChild(dialog);
            document.body.appendChild(layer);
            this.layer = layer;
        } else {
            document.body.appendChild(dialog);
        }
        this.dialog = dialog;
    };

    let editor = null;

    window.mcMessageEditor = {
        Editor,
        editor() {
            if (!editor) editor = new Editor();
            return editor;
        },
        open(options) {
            return window.mcMessageEditor.editor().open(options);
        },
        cancel() {
            return !!(editor && editor.cancel());
        },
        isOpen() {
            return !!(editor && editor.isOpen());
        },
    };
})();
