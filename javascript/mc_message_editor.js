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
// opened with `showModal()` is in the top layer, contains focus, takes Escape,
// and needs neither surface to change shape.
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
//                                picture, textSize, warning, doneLabel,
//                                doneTitle, also, hint, tools})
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
// `warning` is a line over the words saying what Done will do when it is more
// than a change of words, and `doneLabel` and `doneTitle` name Done for it:
// Conversation+'s Edit makes a branch (2026-12-11: "If I edit my message, then
// I should see a pop-up or something that instructs me that this could cause
// a branch. And if I agree, then a branch is created and I arrive at that new
// branch"), and its Done is "Branch and send". The hint under the box names
// the same word. Left out, the dialog is as it always was.
//
// `also` is a second way to finish, `{label, title, done(text)}`, drawn before
// Done and answered as Done is; Enter stays Done. Conversation+'s Edit offers
// Send here beside Branch and send (2026-12-14: "it should give me option to
// start a new branch, or delete all the messages after and resend the edited
// message in the same thread"). Left out, there is no second button.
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

    function Editor() {
        this.dialog = null;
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
        const also = options.also && typeof options.also.done === "function"
            ? options.also : null;
        this.request = {done: options.done, cancel: options.cancel,
                        also: also ? also.done : null};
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
        c.also.hidden = !also;
        c.also.textContent = also ? String(also.label || "") : "";
        c.also.title = also ? String(also.title || "") : "";
        this.setTextSize(options.textSize);
        this.showPicture(options.picture);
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
        if (typeof this.dialog.close === "function") this.dialog.close();
        else this.dialog.removeAttribute("open");
        return true;
    };

    /** Done. The words go to whoever asked, and the dialog waits for the
     *  answer with Done greyed out: `{ok: false, message}` keeps it open and
     *  says why under the box; anything else closes it. */
    Editor.prototype.done = function (also) {
        if (!this.shown || this.busy) return Promise.resolve(false);
        const request = this.request;
        const text = this.controls.text.value;
        // The second way to finish, when the opener gave one (`also`).
        const finish = request && (also ? request.also : request.done);
        if (also && typeof finish !== "function") return Promise.resolve(false);
        this.setBusy(true);
        this.note("", "info");
        let answer;
        try {
            answer = typeof finish === "function" ? finish(text) : {ok: true};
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
        if (c.also) c.also.disabled = this.busy;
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

        const text = make("textarea", "mc-message-editor-text");
        text.setAttribute("aria-labelledby", HEADING_ID);
        text.rows = 4;
        text.spellcheck = true;
        text.addEventListener("input", () => this.grow());
        text.addEventListener("keydown", (event) => this.keyed(event));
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
        // A second way to finish (`also`), between them; hidden unless asked for.
        const also = button("mc-message-editor-action mc-message-editor-also", "", "");
        also.hidden = true;
        cancel.addEventListener("click", () => this.cancel());
        also.addEventListener("click", () => this.done(true));
        done.addEventListener("click", () => this.done());
        foot.appendChild(cancel);
        foot.appendChild(also);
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
            if (event.key !== "Escape") return;
            event.preventDefault();
            event.stopPropagation();
            this.cancel();
        });

        Object.assign(c, {heading, warning, figure, picture, text, hint, note, cancel, also, done});
        document.body.appendChild(dialog);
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
