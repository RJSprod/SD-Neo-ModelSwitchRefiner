// Forge Assistant -- the conversation, drawn in WanGP's studio.
//
// Asked for (2026-12-08): "So we introduced a super focused mode for wan2gp.
// it works okay now, but i want to enhance it. I want a new view" -- WanGP's
// prompt, the conversation with the language model ("should have what the
// flyout has essentially"), the LoRAs, WanGP's gallery, its queue and its
// history and Generate, on one page -- and then, of its mockup: "I would like
// the ability, from this view, to set the first frame, last frame, or
// reference image. Additionally, the prompt should only take one image. I fi
// have first, last, and reference, than i should have option to select which
// (if any) are used in the prompt to LLM"; "you need to support thinking in
// case i turn that on for qwen4".
//
// Mini Paint NEO's bridge (1.20.0) lays WanGP's page out as that studio under
// Super Focused and keeps a room for the conversation in its left column, under
// WanGP's prompt: an element of WanGP's own document, inside Mini Paint's frame
// (on a phone, the whole of its Chat page). Mini
// Paint's tab says when there is one -- `minipaint:wangp-studio` on this
// document, `{open, room}`, and `minipaintWanGP.studio()` -- and lists the
// frames and references WanGP's page holds (`minipaintWanGP.studioImages()`).
// WanGP's own controls for those are in the studio's left column, so they are
// set where WanGP sets them; this file draws the conversation in the room:
//
// * the conversation the panel is on -- the same store, thread and draft --
//   with its thread chosen, or a new one started, at its head;
// * its messages as the panel draws them, a reply's thinking in its box above
//   the answer, kept open or shut as the reader left it, and its words
//   followed while it is written;
// * on a reply, Use: its words as WanGP's prompt, on one line -- WanGP reads
//   each line of its prompt as a prompt of its own, a video each -- after the
//   trigger words of the LoRAs that run which the prompt it replaces held;
//   Use & Generate, which then presses WanGP's Generate; and Copy. Shown on
//   the newest reply, and on an older one when it is tapped;
// * Show the model: None, or one of WanGP's frames and references. One
//   picture at most goes with a message, the one chosen; None until one is,
//   and the choice is kept in this browser. And Video…, while WanGP's gallery
//   shows a video (Mini Paint's bridge 1.21.0, `minipaintWanGP.studioVideo()`;
//   asked on 2026-12-09, "choose the video currently selected in gallery as
//   input for the LLM"): the part of it the model is shown chosen and cut in
//   the trimmer (mc_video_trimmer.js) and attached to the next message, shown
//   over the composer with a ✕ until it is sent;
// * a composer: Enter sends, Shift+Enter is a new line, and Send is Stop
//   while a reply is on its way.
//
// No quick asks: "seems like you are trying to create a quick prompt for me to
// send into LLM, i dont want that."
//
// Drawn in a shadow root of the room, so neither WanGP's stylesheet nor this
// one reaches the other; its colours are the WanGP page's own variables, which
// the bridge's theme hijack maps to the Forge page's. It holds nothing open:
// the store's own feed carries the replies, and the frames are read off the
// page now and then while the studio shows (`PICTURES_EVERY_MS`), never
// asked of a server.

(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const EVENT = "minipaint:wangp-studio";
    // Which of WanGP's pictures goes with a message: "none", or a picture's
    // kind and its place among the pictures of that kind ("first:0",
    // "reference:1"), which is what its label counts too.
    const CHOICE_KEY = "forge-assistant:studio-picture";
    // The panel's: a reply's thinking box starts the way the reader last left
    // one in this browser, in either view.
    const FOLD_OPEN = "forge-assistant:thinking-open";
    const PICTURES_EVERY_MS = 2000;
    // A scroll is the reader's only while their hand is on the transcript: a
    // wheel or a finger within this long, a press for as long as it lasts.
    const HAND_MS = 300;
    // And a fling it set going: its scroll keeps coming, a frame at a time, after
    // the finger has left. A gap this long ends it.
    const FLING_GAP_MS = 150;
    const FOLLOW_END_PX = 2;
    // How long after the full-screen view has gone the place it was opened from is
    // still held, while the window settles back from the browser's full screen.
    const PLACE_SETTLE_MS = 600;
    const TOLD_FOR = 6000;
    // More words of a reply drawn no sooner than this after the last, and at most this
    // long after (`renderSoon`).
    const DRAW_GAP_MS = 30;
    const DRAW_GAP_MOST_MS = 250;
    const COMPOSER_MAX_LINES = 8;
    const WHERE = "the WanGP studio's conversation";
    const KINDS = ["first", "last", "reference"];

    function wangp() {
        const found = window.minipaintWanGP;
        return found && typeof found === "object" ? found : null;
    }

    function make(doc, tag, className, text) {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function button(doc, className, text, title) {
        const node = make(doc, "button", className, text);
        node.type = "button";
        if (title) node.title = title;
        return node;
    }

    function stored(key, fallback) {
        try {
            const found = window.localStorage ? window.localStorage.getItem(key) : null;
            return found === null || found === undefined ? fallback : found;
        } catch (error) {
            return fallback;
        }
    }

    function store(key, value) {
        try {
            if (window.localStorage) window.localStorage.setItem(key, value);
        } catch (error) { /* a browser that keeps nothing keeps it for the page */ }
    }

    function conversationKey(view) {
        const selection = (view && view.selection) || {};
        return typeof NS.conversationKey === "function"
            ? NS.conversationKey(selection.character, selection.thread)
            : String(selection.character || "") + "\u0000" + String(selection.thread || "");
    }

    function drawWords(text) {
        if (typeof NS.renderMarkdown === "function") return NS.renderMarkdown(text);
        return "<p>" + String(text === undefined || text === null ? "" : text)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;").replace(/'/g, "&#39;").replace(/\n/g, "<br>") + "</p>";
    }

    // -- a reply, as WanGP's prompt ----------------------------------------- //

    /** A reply's words as WanGP's prompt: the answer alone (its thinking is
     *  never part of it), a reply that is one fenced block or one quotation
     *  taken out of it, and on one line, because WanGP reads each line of its
     *  prompt as a prompt of its own, a video each. */
    function promptOf(text) {
        let words = String(text || "").replace(/\r/g, "").trim();
        const fenced = /^```[^\n]*\n([\s\S]*?)\n?```$/.exec(words);
        if (fenced) words = fenced[1].trim();
        const quoted = /^["“]([\s\S]*)["”]$/.exec(words);
        if (quoted && !/["“”]/.test(quoted[1])) words = quoted[1].trim();
        return words.replace(/\s+/g, " ").trim();
    }

    function escapePattern(value) {
        return String(value).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }

    /** Whether a text holds the word as words of their own, whatever their
     *  case: "rain" is not in "rainslick". The LoRA panel's own rule. */
    function holds(text, word) {
        return new RegExp("(^|[^0-9A-Za-z_])" + escapePattern(word) + "(?=$|[^0-9A-Za-z_])", "i")
            .test(String(text || ""));
    }

    /** The trigger words the LoRA panel lists for the LoRAs that run (its
     *  Triggers bar, `.lb-triggers`, one `data-word` a chip), once each. */
    function triggerWords(doc) {
        const found = [];
        if (!doc || typeof doc.querySelectorAll !== "function") return found;
        Array.prototype.forEach.call(doc.querySelectorAll(".lb-triggers [data-word]"), (chip) => {
            const word = String(chip.getAttribute("data-word") || "").trim();
            if (word && found.indexOf(word) === -1) found.push(word);
        });
        return found;
    }

    /** The reply as WanGP's prompt, after the trigger words the prompt it
     *  replaces held: a trigger leads its prompt (the LoRA panel puts one at
     *  the start of it), and a reply written for the scene knows nothing of
     *  them. A word the reply has already is not said twice. */
    function withTriggers(prompt, before, words) {
        const kept = (words || []).filter((word) => holds(before, word) && !holds(prompt, word));
        return kept.length ? kept.join(", ") + ", " + prompt : prompt;
    }

    // -- the pictures WanGP's page holds ------------------------------------ //

    /** WanGP's frames and references as the tab lists them, each with the
     *  choice that names it: its kind and its place among that kind's. */
    function picturesFrom(list) {
        const counted = {};
        const found = [];
        (Array.isArray(list) ? list : []).forEach((item) => {
            if (!item || KINDS.indexOf(item.kind) === -1 || typeof item.src !== "string" || !item.src) return;
            const at = counted[item.kind] || 0;
            counted[item.kind] = at + 1;
            found.push({kind: item.kind, label: String(item.label || item.kind), src: item.src,
                        choice: item.kind + ":" + at});
        });
        return found;
    }

    /** The gallery's video as the tab answers it, kept to its shape. */
    function videoFrom(item) {
        if (!item || typeof item !== "object" || typeof item.src !== "string" || !item.src) return null;
        const seconds = Number(item.seconds);
        return {src: item.src, name: String(item.name || "").slice(0, 120),
                seconds: isFinite(seconds) && seconds > 0 ? seconds : 0};
    }

    /** A name for the picture's file, for the upload: the address's own when
     *  it names an image, else one that says what it was. */
    function pictureName(picture) {
        const path = String(picture.src || "").split(/[?#]/)[0];
        let last = path.slice(path.lastIndexOf("/") + 1).replace(/^file=/, "");
        try {
            last = decodeURIComponent(last);
        } catch (error) { /* left as it is */ }
        last = last.slice(Math.max(last.lastIndexOf("/"), last.lastIndexOf("\\")) + 1);
        if (/^[^\\/:*?"<>|]{1,120}\.(png|jpe?g|webp|gif|bmp)$/i.test(last)) return last;
        return "wangp-" + (picture.kind === "reference" ? "reference" : picture.kind + "-frame") + ".png";
    }

    // How tall each message picture was last drawn, by its address (`figure`): the
    // newest PICTURE_HEIGHTS of them.
    const PICTURE_HEIGHTS = 200;
    const pictureHeights = new Map();

    function keepPictureHeight(url, height) {
        pictureHeights.delete(url);
        pictureHeights.set(url, height);
        while (pictureHeights.size > PICTURE_HEIGHTS) pictureHeights.delete(pictureHeights.keys().next().value);
    }

    // -- the studio ----------------------------------------------------------- //

    function Studio(source) {
        this.source = source;
        this.room = null;
        this.doc = null;
        this.root = null;
        this.nodes = {};
        this.unsubscribe = null;
        this.view = null;
        this.following = true;
        this.handUntil = 0;
        this.flingUntil = 0;
        this.pressing = false;
        // Room kept under the conversation's end while the reader is not docked, so what
        // shrank under them never moves them (`holdRoom`), and how tall the conversation
        // was last seen, so a scroll the browser made for its shrinking is told (`scrolled`).
        this.roomBelow = 0;
        this.seenHeight = 0;
        // The place the room last scrolled the conversation to itself (`writeScroll`):
        // the scroll that says so is the layout's, whoever's hand is on it.
        this.wrote = null;
        // Where the reader is while the conversation is not docked at its end
        // (`notePlace`), and whether the full-screen view holds it (`holdPlace`).
        this.place = null;
        this.placeHeld = 0;
        this.heldDocked = false;
        this.pictures = [];
        this.picturesKey = "";
        // The video WanGP's gallery shows, `{src, name, seconds}`, or null.
        this.galleryVideo = null;
        this.timer = 0;
        this.choice = stored(CHOICE_KEY, "none");
        // What this view last sent with a message, per conversation: the
        // picture and how many messages of the thread held a picture then.
        this.sent = new Map();
        this.folds = new Map();
        this.told = null;
        this.shownEpoch = "";
        this.lastRendered = "";
        this.headKey = "";
        this.draftKey = null;
        this.opened = -1;
        this.sending = false;
        // What is drawn once the last drawing is a moment ago (`renderSoon`).
        this.drawTimer = 0;
        this.drawNext = null;
        this.observers = [];
        this.listeners = [];
        // Conversation+'s cards (forge_assistant_plus.js, `NS.plus.Cards`): made
        // when first wanted, since that file may be missing.
        this.cards = null;
    }

    Studio.prototype.store = function () {
        if (this.source) return this.source;
        return typeof NS.store === "function" ? NS.store() : null;
    };

    Studio.prototype.isOpen = function () {
        return !!this.room;
    };

    /** Draw the conversation in the studio's room, once. */
    /** The RAM disk notice (javascript/mc_ram_disk.js, docs/07 §88): true, with the
     *  notice open, while the RAM disk is off and that is not acknowledged; a send
     *  then sends nothing. The server refuses it then too (RAM_DISK_OFF). */
    function ramDiskHolds() {
        const notice = window.mcRamDisk;
        return !!(notice && typeof notice.holds === "function" && notice.holds());
    }

    /** What the RAM disk check last said (the view's capabilities), and its chip, made
     *  once the notice's script is there, where :meth:`ramDiskPlace` puts it. */
    Studio.prototype.paintRamDisk = function (view) {
        const notice = window.mcRamDisk;
        if (!notice || !this.nodes) return;
        notice.take(view && view.capabilities && view.capabilities.ram_disk, true);
        if (!this.nodes.ramDisk && typeof notice.chip === "function") {
            const chip = notice.chip(this.doc);
            if (this.ramDiskPlace(chip)) this.nodes.ramDisk = chip;
        }
    };

    /** The chip at the end of the head, after New thread. */
    Studio.prototype.ramDiskPlace = function (chip) {
        const head = this.nodes.who && this.nodes.who.parentNode;
        if (!head) return false;
        head.appendChild(chip);
        return true;
    };

    Studio.prototype.open = function (room) {
        if (!room || room.nodeType !== 1) return false;
        if (this.room === room && this.root && room.isConnected !== false) return true;
        this.close();
        const store = this.store();
        if (!store || typeof store.subscribeState !== "function") return false;
        const doc = room.ownerDocument;
        let root = null;
        try {
            root = room.shadowRoot || room.attachShadow({mode: "open"});
        } catch (error) {
            console.warn("Forge Assistant: the studio's room took no conversation", error);
            return false;
        }
        this.room = room;
        this.doc = doc;
        this.root = root;
        if (window.mcRamDisk) window.mcRamDisk.opened();
        this.shownEpoch = "";
        this.lastRendered = "";
        this.headKey = "";
        this.draftKey = null;
        this.picturesKey = "";
        this.following = true;
        this.build();
        this.unsubscribe = store.subscribeState((view) => this.renderSoon(view));
        if (typeof store.setStudioShown === "function") store.setStudioShown(true);
        // Fresh: the conversation may have moved in LLM Studio meanwhile.
        if (typeof store.look === "function") {
            try {
                const looked = store.look();
                if (looked && typeof looked.catch === "function") looked.catch(() => null);
            } catch (error) { /* the next reply brings it */ }
        }
        this.readPictures();
        this.timer = window.setInterval(() => this.readPictures(), PICTURES_EVERY_MS);
        return true;
    };

    /** Take the conversation out of the room: the studio has ended. */
    Studio.prototype.close = function () {
        if (this.timer) window.clearInterval(this.timer);
        this.timer = 0;
        this.restDrawing();
        if (this.cards) this.cards.reset();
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
        this.room = null;
        this.doc = null;
        this.root = null;
        this.nodes = {};
        this.view = null;
        if (wasOpen) {
            const store = this.store();
            if (store && typeof store.setStudioShown === "function") store.setStudioShown(false);
        }
        return wasOpen;
    };

    // What a press on is not a tap on its message, and how long, how still and how soon
    // after a tap taken without a click counts as that tap (`build`).
    const NO_TAP = "summary, a, button, img, figure, .jobs";
    const TAP_MS = 500;
    const TAP_PX = 10;
    const TAP_TAKEN_MS = 350;

    Studio.prototype.on = function (target, type, handler, options) {
        target.addEventListener(type, handler, options);
        this.listeners.push(() => target.removeEventListener(type, handler, options));
    };

    Studio.prototype.build = function () {
        const doc = this.doc;
        const root = this.root;
        while (root.firstChild) root.removeChild(root.firstChild);
        const style = make(doc, "style");
        style.textContent = STYLE;
        root.appendChild(style);
        // A reply's macro cards, as Conversation+ draws them (`renderCards`).
        if (NS.plus && typeof NS.plus.CARD_STYLE === "string") {
            const cards = make(doc, "style");
            cards.textContent = NS.plus.CARD_STYLE;
            root.appendChild(cards);
        }
        if (NS.plus && typeof NS.plus.LOADING_STYLE === "string") {
            const rings = make(doc, "style");
            rings.textContent = NS.plus.LOADING_STYLE + "\n.loading { top: 10px; }"
                + "\n.topbar[data-open=\"1\"] ~ .loading { top: calc(var(--topbar-h, 0px) + 8px); }";
            root.appendChild(rings);
        }

        const shell = make(doc, "section", "studio");
        shell.setAttribute("aria-label", "Conversation");

        const head = make(doc, "header", "head");
        const who = make(doc, "span", "who");
        const threads = make(doc, "select", "threads");
        threads.setAttribute("aria-label", "Thread");
        const fresh = button(doc, "new", "New thread", "Start a new thread with this character");
        head.appendChild(who);
        head.appendChild(threads);
        head.appendChild(fresh);

        const transcript = make(doc, "div", "transcript");
        transcript.setAttribute("role", "log");
        transcript.setAttribute("aria-live", "polite");
        transcript.tabIndex = 0;
        const jump = button(doc, "jump", "Jump to latest");
        jump.hidden = true;

        const status = make(doc, "div", "status");
        status.setAttribute("role", "status");
        const line = make(doc, "span", "line");
        const bar = make(doc, "span", "bar");
        const fill = make(doc, "span", "fill");
        bar.appendChild(fill);
        bar.hidden = true;
        // Send again, beside the line that says a reply failed and why, or that
        // your last message has no reply (2026-12-08: "I submitted a prompt and
        // nothing happened"): the panel's, here too.
        const retry = button(doc, "retry", "Send again", "Send your last message again");
        retry.hidden = true;
        status.appendChild(line);
        status.appendChild(retry);
        status.appendChild(bar);

        const pictures = make(doc, "div", "pictures");
        pictures.setAttribute("role", "radiogroup");
        pictures.setAttribute("aria-label", "The picture the model is shown with your message");
        pictures.hidden = true;

        // What the next message carries -- a clip cut from WanGP's video, or a
        // picture attached in the panel -- with its ✕.
        const attached = make(doc, "div", "attached");
        attached.setAttribute("role", "list");
        attached.setAttribute("aria-label", "What goes with your next message");
        attached.hidden = true;

        const composer = make(doc, "div", "composer");
        const input = make(doc, "textarea", "input");
        input.rows = 1;
        input.placeholder = "Message…";
        input.setAttribute("aria-label", "Message");
        const send = button(doc, "send", "Send", "Send (Enter); Shift+Enter is a new line");
        composer.appendChild(input);
        composer.appendChild(send);
        // @media, @image and @video list the thread's pictures and videos
        // (mc_media.js): the panel's list, here in the studio's own room.
        if (typeof NS.withMedia === "function") {
            NS.withMedia(input, {whose: () => this.whose(), holder: () => composer,
                                 quiet: () => this.quietMedia()});
        }

        // The conversation's stage: the transcript, and Jump to latest floating over its
        // foot, taking no room of its own (2026-12-15: "It shouldn't take a whole row, i
        // expected it to be a floating button on the conversation canvas").
        const stage = make(doc, "div", "stage");
        stage.appendChild(transcript);
        stage.appendChild(jump);
        // At its top left, how much of the pictures being fetched is here (2026-12-29).
        const loading = NS.plus && typeof NS.plus.ringNode === "function" ? NS.plus.ringNode(doc) : null;
        if (loading) stage.appendChild(loading);

        shell.appendChild(head);
        shell.appendChild(stage);
        shell.appendChild(status);
        shell.appendChild(pictures);
        shell.appendChild(attached);
        shell.appendChild(composer);
        root.appendChild(shell);

        this.nodes = {shell, who, threads, fresh, stage, transcript, jump, loading, status, line, retry, bar,
                      fill, pictures, attached, input, send};
        this.wire();
    };

    Studio.prototype.wire = function () {
        const nodes = this.nodes;
        const doc = this.doc;
        const win = doc.defaultView || window;
        this.on(nodes.threads, "change", () => this.chooseThread(nodes.threads.value));
        this.on(nodes.fresh, "click", () => this.newThread());
        if (nodes.loading && typeof NS.whenPicturesCome === "function") {
            this.listeners.push(NS.whenPicturesCome(() => this.paintLoading()));
            this.paintLoading();
        }
        this.on(nodes.jump, "click", () => {
            this.following = true;
            this.place = null;
            this.holdRoom(0);
            this.pressing = false;
            this.handUntil = 0;
            this.flingUntil = 0;
            this.pin();
            this.showJump();
        });
        this.on(nodes.send, "click", () => this.pressSend());
        this.on(nodes.retry, "click", () => this.sendAgain());
        this.on(nodes.input, "input", () => {
            const store = this.store();
            if (store && typeof store.setDraftText === "function") {
                store.setDraftText(nodes.input.value, this.view ? conversationKey(this.view) : undefined);
            }
            this.grow();
            this.paintSend(this.view);
        });
        // A picture or a video pasted into the box goes with the message, as one picked
        // with the paperclip does (2026-12-11: "i need the ability to copy and paste files
        // into the reply box if they have accepted file types").
        this.on(nodes.input, "paste", (event) => this.paste(event));
        this.on(nodes.input, "keydown", (event) => {
            if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.altKey) return;
            event.preventDefault();
            event.stopPropagation();
            // Enter sends, and never stops a reply on its way: Stop is the
            // button's alone.
            const store = this.store();
            if (store) this.send(store.snapshot());
        });
        this.on(nodes.pictures, "click", (event) => {
            const closest = (selector) => event.target && typeof event.target.closest === "function"
                ? event.target.closest(selector) : null;
            const video = closest("[data-video]");
            if (video) {
                if (!video.disabled) this.chooseVideo();
                return;
            }
            const chip = closest("[data-choice]");
            if (!chip || chip.disabled) return;
            this.choose(chip.getAttribute("data-choice"));
        });
        this.on(nodes.attached, "click", (event) => {
            const drop = event.target && typeof event.target.closest === "function"
                ? event.target.closest("[data-drop]") : null;
            if (!drop || !this.view) return;
            const shell = NS.shell;
            if (shell && typeof shell.dropAttachment === "function") {
                // The one its ✕ is on: the first, or one of the others by its identity.
                shell.dropAttachment(conversationKey(this.view), this.store(),
                                     drop.getAttribute("data-local-id"));
            }
        });
        // The transcript: a tap on a reply shows its actions; a press on an
        // action does it; a scroll is the reader's only under their hand.
        const transcript = nodes.transcript;
        this.on(transcript, "click", (event) => {
            this.pressed = null;
            // The browser's own click after a tap already taken below.
            if (this.tapTaken && Date.now() - this.tapTaken < TAP_TAKEN_MS) {
                this.tapTaken = 0;
                return;
            }
            this.tapTranscript(event);
        });
        // The words of a reply being written change under the press, and a browser sends no
        // click for a press whose place in the page has gone: that tap is taken as it ends.
        this.on(transcript, "pointerdown", (event) => {
            const target = event.target;
            const bubble = event.isPrimary && !event.button && target && typeof target.closest === "function"
                && !target.closest(NO_TAP + ", [data-act]") ? target.closest(this.tappable()) : null;
            this.pressed = bubble ? {target, index: bubble.dataset.index, x: event.clientX, y: event.clientY,
                                     at: Date.now(), id: event.pointerId} : null;
        });
        this.on(win, "pointerup", (event) => {
            const was = this.pressed;
            if (!was || was.id !== event.pointerId || was.target.isConnected || Date.now() - was.at > TAP_MS
                || Math.hypot(event.clientX - was.x, event.clientY - was.y) > TAP_PX) return;
            win.setTimeout(() => {
                if (this.pressed !== was) return;
                this.pressed = null;
                const bubble = Array.prototype.find.call(transcript.children, (node) =>
                    node.dataset.index === was.index && node.matches(this.tappable()));
                if (!bubble) return;
                this.tapTaken = Date.now();
                this.tapMessage(bubble);
            }, 30);
        }, true);
        // A finger's start, for which way it goes (`onward`).
        let fingerY = null;
        this.on(transcript, "wheel", (event) => {
            this.handUntil = Date.now() + HAND_MS;
            if (event.deltaY > 0 && !event.ctrlKey && !event.metaKey) this.onward();
        }, {passive: true});
        this.on(transcript, "touchstart", (event) => {
            this.handUntil = Date.now() + HAND_MS;
            fingerY = event.touches && event.touches.length === 1 ? event.touches[0].clientY : null;
        }, {passive: true});
        this.on(transcript, "touchmove", (event) => {
            this.handUntil = Date.now() + HAND_MS;
            const y = event.touches && event.touches.length === 1 ? event.touches[0].clientY : null;
            // A finger going up scrolls on toward the end.
            if (fingerY !== null && y !== null && fingerY - y > 4) this.onward();
        }, {passive: true});
        this.on(transcript, "pointerdown", (event) => {
            if (event.pointerType === "mouse" || event.pointerType === "pen") this.pressing = true;
        });
        this.on(transcript, "keydown", (event) => {
            if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].indexOf(event.key) !== -1) {
                this.handUntil = Date.now() + HAND_MS;
                if (["ArrowDown", "PageDown", "End", " "].indexOf(event.key) !== -1 && !event.shiftKey) {
                    this.onward();
                }
            }
        });
        const letGo = () => {
            if (!this.pressing) return;
            this.pressing = false;
            this.handUntil = Date.now() + HAND_MS;
        };
        this.on(win, "pointerup", letGo, true);
        this.on(win, "pointercancel", letGo, true);
        this.on(win, "blur", letGo);
        this.on(transcript, "scroll", () => this.scrolled(), {passive: true});
        // A thinking box opened or shut is the reader's, kept for its reply.
        this.on(transcript, "toggle", (event) => this.toggled(event), true);
        this.on(transcript, "scroll", (event) => this.scrolledFold(event), true);
        // The transcript and what is in it, sized again -- the room fitted to
        // the window, a picture loaded, the composer grown: followed while
        // docked at the end. Every message is watched too (`observeRows`): a
        // picture that arrives after its bubble was drawn -- a card's, or a
        // message's own, fetched again for every bubble a new revision makes --
        // grows the bubble and not the transcript's own box (2026-12-13: "each
        // time one is finished and draws into our chat, the scroll jumps").
        const Watch = win.ResizeObserver || window.ResizeObserver;
        this.observedRows = [];
        if (typeof Watch === "function") {
            const sized = new Watch(() => {
                if (this.following) this.pin();
                else this.keepPlace();
                this.seenHeight = transcript.scrollHeight;
            });
            sized.observe(transcript);
            this.observers.push(sized);
            this.sized = sized;
        }
    };

    /** Every message in the transcript watched for its size, as the Forge
     *  Assistant's panel watches its rows: once a bubble is drawn, and no
     *  longer once it is gone. */
    Studio.prototype.observeRows = function () {
        const sized = this.sized;
        const transcript = this.nodes && this.nodes.transcript;
        if (!sized || !transcript) return;
        const rows = Array.prototype.slice.call(transcript.children || []);
        const had = this.observedRows || [];
        if (had.length === rows.length && had.every((node, at) => node === rows[at])) return;
        const keep = new Set(rows);
        const old = new Set(had);
        had.forEach((node) => {
            if (!keep.has(node)) sized.unobserve(node);
        });
        rows.forEach((node) => {
            if (!old.has(node)) sized.observe(node);
        });
        this.observedRows = rows;
    };

    // -- rendering ------------------------------------------------------------ //

    /** Whether `view` is only more of the reply that `before` has: the same thread as it
     *  was read, the same reply still being written, the same draft. */
    function onlyMoreWords(before, view) {
        const was = before && before.operation;
        const now = view && view.operation;
        if (!was || !now || was.id !== now.id || was.terminal || now.terminal || was.phase !== now.phase) return false;
        if (!view.conversation || before.conversation !== view.conversation) return false;
        const one = before.selection || {};
        const other = view.selection || {};
        const typed = before.draft || {};
        const box = view.draft || {};
        return one.epoch === other.epoch && before.ready === view.ready && before.error === view.error
            && typed.text === box.text && typed.attachment === box.attachment && typed.more === box.more;
    }

    /** What the store said, drawn at once -- but more words of the reply being written no
     *  more often than the room can keep up with (2027-01-01: "the UI draws slowly or locks
     *  up, so I can't actually do other actions before the reply is complete"). A piece came
     *  many times a second and each drew the room; where that took longer than the pieces
     *  were apart, they queued, and a press waited behind all of them. The latest is drawn
     *  DRAW_GAP_MS after the last, or after twice the time the last took, up to
     *  DRAW_GAP_MOST_MS: a slow machine has most of its time for the reader's hand. */
    Studio.prototype.renderSoon = function (view) {
        if (!this.root || !view) return;
        if (this.drawTimer && onlyMoreWords(this.view, view)) {
            this.drawNext = view;
            return;
        }
        this.restDrawing();
        const began = Date.now();
        this.render(view);
        const gap = Math.min(DRAW_GAP_MOST_MS, Math.max(DRAW_GAP_MS, (Date.now() - began) * 2));
        this.drawTimer = window.setTimeout(() => {
            this.drawTimer = 0;
            const next = this.drawNext;
            this.drawNext = null;
            if (!next) return;
            try {
                this.renderSoon(next);
            } catch (error) {
                console.error("Forge Assistant: the conversation could not be drawn", error);
            }
        }, gap);
    };

    /** Nothing waiting to be drawn. */
    Studio.prototype.restDrawing = function () {
        if (this.drawTimer) window.clearTimeout(this.drawTimer);
        this.drawTimer = 0;
        this.drawNext = null;
    };

    Studio.prototype.render = function (view) {
        if (!this.root || !view) return;
        this.view = view;
        this.renderHead(view);
        this.paintRamDisk(view);
        this.renderTranscript(view);
        this.renderCards(view);
        // Docked at the end once the cards are in too: each look at where the end is lays
        // out everything drawn since the last.
        if (this.following) this.pin();
        this.showJump();
        this.renderStatus(view);
        this.renderAttached(view);
        this.renderComposer(view);
        this.renderPictures(view);
    };

    /** The threads the head lists: the character's own, Conversation+'s left out
     *  -- they are a bank of their own, listed in its room (2026-12-10: "The
     *  Conversation+ threads should be a separate bank") -- but the one this view
     *  is on, whatever it is. */
    Studio.prototype.threadList = function (view, selected) {
        const conversation = view.conversation || {};
        const threads = Array.isArray(conversation.threads) ? conversation.threads : [];
        return threads.filter((thread) => !thread.plus || String(thread.thread_id || "") === selected);
    };

    /** What the head's list says when it lists nothing. */
    Studio.prototype.noThreads = function () {
        return "No threads yet";
    };

    Studio.prototype.renderHead = function (view) {
        const conversation = view.conversation || {};
        const about = conversation.conversation || {};
        const character = String(about.character || (view.selection && view.selection.character) || "");
        const selected = String((view.selection && view.selection.thread) || "");
        const threads = this.threadList(view, selected);
        const key = JSON.stringify([character, selected,
                                    threads.map((thread) => [thread.thread_id, thread.title])]);
        const nodes = this.nodes;
        if (key !== this.headKey) {
            this.headKey = key;
            nodes.who.textContent = character || "No character";
            nodes.who.title = character;
            const select = nodes.threads;
            while (select.firstChild) select.removeChild(select.firstChild);
            const listed = threads.slice();
            if (selected && !listed.some((thread) => String(thread.thread_id) === selected)) {
                listed.unshift({thread_id: selected, title: about.title || "This thread"});
            }
            if (!listed.length) {
                const none = make(this.doc, "option", "", this.noThreads());
                none.value = "";
                select.appendChild(none);
            }
            listed.forEach((thread) => {
                const option = make(this.doc, "option", "", String(thread.title || "Untitled"));
                option.value = String(thread.thread_id || "");
                if (option.value === selected) option.selected = true;
                select.appendChild(option);
            });
            select.value = selected;
        }
        const busy = !!(view.operation && !view.operation.terminal);
        nodes.threads.disabled = busy || !threads.length;
        nodes.fresh.disabled = busy || !character || !view.ready;
    };

    Studio.prototype.renderTranscript = function (view) {
        const transcript = this.nodes.transcript;
        const conversation = view.conversation;
        const epoch = (view.selection && view.selection.epoch) || "";
        if (epoch !== this.shownEpoch) {
            this.shownEpoch = epoch;
            this.following = true;
            this.place = null;
            this.holdRoom(0);
            this.pressing = false;
            this.handUntil = 0;
            this.flingUntil = 0;
            this.lastRendered = "";
            this.opened = -1;
        }
        if (!conversation || !conversation.messages) {
            while (transcript.firstChild) transcript.removeChild(transcript.firstChild);
            this.lastRendered = "";
            this.observeRows();
            return;
        }
        let rows = conversation.messages.slice();
        const operation = view.operation;
        // A new reply has its bubble from the moment it is on its way, empty until its first
        // word (2027-01-02: "when i submit a message, i would like for the reply to be
        // populated ahead of time with placeholder"). One written over another leaves that
        // one until then.
        const coming = !!operation && !operation.terminal && Number.isInteger(operation.targetIndex)
            && operation.targetIndex === rows.length && rows.length > 0 && rows[rows.length - 1].role === "user";
        if (operation && !operation.terminal && (operation.text || operation.thinking || coming)) {
            const at = operation.targetIndex;
            const text = operation.text || "";
            const thinking = operation.thinking || "";
            // Which reply it is: its gallery's frames are its own pictures alone.
            const writing = String(operation.id || "");
            if (at !== undefined && at !== null && at < rows.length) {
                rows[at] = Object.assign({}, rows[at], {text, thinking, provisional: true, operation: writing});
            } else {
                rows.push({index: rows.length, role: "assistant", text, thinking, provisional: true,
                           operation: writing});
            }
        }
        rows = this.rowsShown(rows, view);
        // The rows as drawn, the reply being written among them, for its gallery's frames
        // (`cardBubbles`).
        this.drawnRows = rows;
        // The reply whose actions show: the newest finished reply, and an
        // older one the reader tapped.
        let newest = -1;
        rows.forEach((row) => {
            if (row.role === "assistant" && !row.provisional) newest = row.index;
        });
        const revision = conversation.conversation && conversation.conversation.revision;
        // Whether a reply's calls show by name (Conversation+) is part of what was drawn.
        const macros = !!(NS.plus && typeof NS.plus.plusOn === "function" && NS.plus.plusOn(view));
        // What it is drawn from: each row's own words (`rowMark`), compared one by one, so a
        // piece of a reply costs its own row and not the whole thread read over again.
        const drawing = [revision, newest, this.opened, macros].concat(rows.map(rowMark));
        const before = this.lastRendered;
        const changed = !before || before.length !== drawing.length
            || drawing.some((mark, at) => mark !== before[at]);
        if (changed) {
            this.lastRendered = drawing;
            const existing = new Map();
            // Another thread of the conversation holds most of its messages word for word:
            // each of those is the bubble that is there, its pictures and its cards in it
            // (2026-12-29: "switching between sub threads ... is very slow" -- every bubble
            // of both was made again, and each picture was asked for again with it).
            const same = new Map();
            const moved = epoch !== this.drawnEpoch;
            this.drawnEpoch = epoch;
            Array.prototype.forEach.call(transcript.children, (node) => {
                existing.set(node.dataset.key, node);
                if (moved && node.drawnFrom) same.set(drawnAs(node.drawnFrom), node);
            });
            const wanted = [];
            const touched = [];
            rows.forEach((row) => {
                const acts = this.showsActions(row, newest);
                // A message keeps its bubble from one revision of the thread to the next
                // while it is the same message (`sameMessage`): every one was made again for
                // each revision -- your message accepted, a reply saved, every picture that
                // came -- and a long thread stood still for it (2027-01-01). Its actions say
                // what they would do to the thread as it is, so a message that shows them is
                // drawn for its revision.
                const key = epoch + ":" + row.index + ":" + (row.active || 0) + ":"
                    + (row.provisional ? "p" + String(row.operation || revision) : "s") + ":"
                    + (acts ? "a" + revision : "-");
                const from = row.provisional ? null : {row, acts, macros};
                let node = existing.get(key);
                if (node && !row.provisional && !sameMessage(node.drawnFrom, from)) node = null;
                const there = !!node;
                if (!node && moved && !row.provisional) node = same.get(drawnAs(from)) || null;
                if (!node) node = this.bubble(row, acts);
                else if (there && (!from || rowMark(node.drawnFrom.row) !== rowMark(row))) this.updateBubble(node, row);
                if (!there || !from || node.drawnFrom.row !== row) touched.push(node);
                node.drawnFrom = from;
                node.dataset.key = key;
                node.dataset.row = String(row.index);
                wanted.push(node);
            });
            const keep = new Set(wanted);
            Array.prototype.slice.call(transcript.children).forEach((node) => {
                if (!keep.has(node)) transcript.removeChild(node);
            });
            wanted.forEach((node, at) => {
                if (transcript.children[at] !== node) {
                    transcript.insertBefore(node, transcript.children[at] || null);
                }
            });
            this.keepFolds(touched);
            this.typeset();
        }
        this.observeRows();
    };

    /** A row as one string, to tell one reading of the thread from the next. */
    function rowMark(row) {
        return NS.plus && typeof NS.plus.rowMark === "function" ? NS.plus.rowMark(row) : JSON.stringify(row);
    }

    /** Whether a bubble drawn from `was` is the one for `now`, another reading of the thread:
     *  the same message, by what only `bubble` draws -- who wrote it, its pictures, how its
     *  calls show -- and by its words as the thread has them, but for the lines that say what
     *  its macros made and the jobs they ran, which `updateBubble` and the cards bring up to
     *  date in place. */
    function sameMessage(was, now) {
        if (!was || was.acts !== now.acts || was.macros !== now.macros) return false;
        if (was.row === now.row || rowMark(was.row) === rowMark(now.row)) return true;
        return messageAs(was.row) === messageAs(now.row);
    }

    const messagesAs = new WeakMap();

    function messageAs(row) {
        const kept = messagesAs.get(row);
        if (kept !== undefined) return kept;
        const plus = NS.plus;
        const words = plus && typeof plus.withoutResults === "function" ? plus.withoutResults(row.text)
            : String(row.text || "");
        const said = JSON.stringify([row.index, row.role, row.active || 0, words, row.thinking || "",
                                     row.attachment || null]);
        messagesAs.set(row, said);
        return said;
    }

    /** What a bubble was drawn from, to tell whether another thread's message is the same:
     *  its place, its words and versions, its pictures, its cards and its actions. */
    function drawnAs(drawn) {
        return JSON.stringify([drawn.acts, drawn.macros, drawn.row]);
    }

    /** The conversation this view is on, as the server names it. */
    /** Whether the box's @ words are only words just now: no list of the thread's
     *  pictures and videos opens (Conversation+'s room in Learn's conversation). */
    /** The @ list stays shut on a thread that is not Conversation+'s: there @ names are
     *  words (2026-12-15: "I actually don't want any of these tools to be available to
     *  the normal conversation mode"). */
    Studio.prototype.quietMedia = function () {
        const store = this.store();
        const view = this.view || (store && typeof store.snapshot === "function" ? store.snapshot() : null);
        return typeof NS.plusThread === "function" ? !NS.plusThread(view) : false;
    };

    Studio.prototype.whose = function () {
        const store = this.store();
        const view = this.view || (store && typeof store.snapshot === "function" ? store.snapshot() : null);
        const selection = (view && view.selection) || {};
        return {character: selection.character || "", thread: selection.thread || ""};
    };

    /** What the character saw in the video the message a reply answers carried
     *  (mc_media.js), folded under the reply: the panel's box. */
    Studio.prototype.sawFold = function (row) {
        const media = window.mcMedia;
        if (!media || typeof media.sawFold !== "function" || !row || row.role !== "assistant"
            || !row.saw || row.provisional || !this.doc) return null;
        const made = media.sawFold(this.doc, row.saw, {
            prefix: "forge-assistant",
            changed: () => {
                const store = this.store();
                if (store && typeof store.look === "function") {
                    try {
                        const looked = store.look();
                        if (looked && typeof looked.catch === "function") looked.catch(() => null);
                    } catch (error) { /* the next look brings it */ }
                }
            },
            failed: (said) => this.tell(said, "warn"),
        });
        if (made && typeof NS.sawMark === "function") made.setAttribute("data-saw-mark", NS.sawMark(row.saw));
        if (made && typeof NS.keepSawOpen === "function") NS.keepSawOpen(this, made, row.saw.id);
        return made;
    };

    Studio.prototype.keepSaw = function (node, row, text) {
        const held = Array.prototype.find.call(node.children || [], (child) =>
            child.classList && child.classList.contains("forge-assistant-saw")) || null;
        const saw = row && row.role === "assistant" && !row.provisional ? row.saw : null;
        const mark = saw && typeof NS.sawMark === "function" ? NS.sawMark(saw) : "";
        if (held && held.getAttribute("data-saw-mark") === mark) return;
        const made = this.sawFold(row);
        if (held && made) {
            made.open = held.open;
            node.replaceChild(made, held);
        } else if (held) {
            node.removeChild(held);
        } else if (made) {
            node.insertBefore(made, text ? text.nextSibling : null);
        }
    };

    /** A message's words, drawn only when they are other words than it shows: drawn again
     *  with every piece of a reply being written, the word under a finger was gone before
     *  the tap ended, and no message's tap was heard while one was (2026-12-28: "when LLM
     *  is replying I can't ... see actions by tapping the reply component"). */
    function wordsInto(node, words) {
        if (node.drawnWords === words) return;
        node.drawnWords = words;
        node.innerHTML = drawWords(words);
    }

    /** The rows as this view shows them: Conversation+'s room turns the reply being
     *  written to a version it had before. */
    Studio.prototype.rowsShown = function (rows) {
        return rows;
    };

    Studio.prototype.bubble = function (row, acts) {
        const doc = this.doc;
        const node = make(doc, "article", "bubble " + (row.role === "assistant" ? "reply" : "mine"));
        node.dataset.index = String(row.index);
        if (row.role === "assistant") node.dataset.reply = "1";
        const fold = typeof NS.thinkingFold === "function" ? NS.thinkingFold(row) : null;
        if (fold) node.appendChild(fold);
        const text = make(doc, "div", "forge-assistant-text text");
        wordsInto(text, this.wordsOf(row));
        node.appendChild(text);
        const saw = this.sawFold(row);
        if (saw) node.appendChild(saw);
        if (row.provisional) node.classList.add("provisional");
        if (row.attachment) node.appendChild(this.messagePictures(row.attachment));
        if (acts) node.appendChild(this.actions(row));
        return node;
    };

    Studio.prototype.updateBubble = function (node, row) {
        const text = node.querySelector(".text");
        const fold = node.querySelector(".forge-assistant-thinking");
        const thinking = row.role === "assistant" ? String(row.thinking || "") : "";
        if (fold && !thinking && !row.provisional) {
            fold.parentNode.removeChild(fold);
        } else if (fold) {
            const label = fold.querySelector(".forge-assistant-thinking-label");
            const size = fold.querySelector(".forge-assistant-thinking-size");
            const words = fold.querySelector(".forge-assistant-thinking-text");
            const heading = row.provisional && !String(row.text || "").trim() ? "Thinking…" : "Thinking";
            const counted = typeof NS.thinkingSize === "function" ? NS.thinkingSize(thinking) : "";
            if (label && label.textContent !== heading) label.textContent = heading;
            if (size && size.textContent !== counted) size.textContent = counted;
            if (words && words.textContent !== thinking) words.textContent = thinking;
            const live = row.provisional ? "live" : "done";
            if (fold.getAttribute("data-thinking") !== live) fold.setAttribute("data-thinking", live);
        } else if (thinking && typeof NS.thinkingFold === "function") {
            const made = NS.thinkingFold(row);
            if (made) node.insertBefore(made, text || node.firstChild);
        }
        if (text) wordsInto(text, this.wordsOf(row));
        this.keepSaw(node, row, text);
        node.classList.toggle("provisional", !!row.provisional);
    };

    /** A message's words as they are shown: in a Conversation+ thread, and in a
     *  reply that ran a macro, its calls by name and its result lines left to
     *  the cards (forge_assistant_plus.js); anywhere else as written. */
    Studio.prototype.wordsOf = function (row) {
        const plus = NS.plus;
        if (plus && typeof plus.wordsOf === "function") return plus.wordsOf(this.view, row);
        return String((row && row.text) || "");
    };

    /** A message's words as WanGP's prompt takes them: no call, no result line. */
    Studio.prototype.promptWords = function (row) {
        const plus = NS.plus;
        if (plus && typeof plus.promptOf === "function") return plus.promptOf(this.view, row);
        return String((row && row.text) || "");
    };

    // -- Conversation+'s cards ------------------------------------------------- //
    //
    // A reply that ran a macro shows a card for it here as Conversation+'s own
    // room does (2026-12-09: a MOSS macro "did not generate an image or return
    // one inline"): what the macro is doing, what it made, Cancel and Again.
    // The cards are forge_assistant_plus.js's; this says where they go.

    Studio.prototype.plusCards = function () {
        if (this.cards) return this.cards;
        const plus = NS.plus;
        if (!plus || typeof plus.Cards !== "function") return null;
        this.cards = new plus.Cards({
            doc: () => this.doc,
            store: () => this.store(),
            shown: () => this.cardsShown(),
            bubbles: () => this.cardBubbles(),
            holder: (node, wanted) => this.cardHolder(node, wanted),
            tell: (text, kind) => this.tell(text, kind),
            drawn: () => {
                if (this.following) this.pin();
            },
            // The full-screen view opened on one of this conversation's pictures or
            // videos, and gone again (`holdPlace`, `letPlaceGo`).
            hold: (source) => this.holdPlace(source),
            letGo: () => this.letPlaceGo(),
            // A reply's cards show their details while it shows its actions, and a tap on
            // a card is a tap on its message (2026-12-21: "The reply and the message media
            // gallery options should show / hide at the same time").
            messageOpen: (node) => this.messageOpen(node),
            tapMessage: (node) => this.tapMessage(node),
        });
        return this.cards;
    };

    Studio.prototype.renderCards = function (view) {
        const cards = this.plusCards();
        if (!cards) return;
        try {
            cards.draw(view);
        } catch (error) {
            console.warn("Forge Assistant: Conversation+'s cards could not be drawn", error);
        }
    };

    /** On screen: the studio shows, and so does the page. */
    Studio.prototype.cardsShown = function () {
        return !!(this.root && this.doc && this.doc.visibilityState !== "hidden");
    };

    Studio.prototype.cardBubbles = function () {
        const transcript = this.nodes.transcript;
        if (!transcript) return [];
        const saved = this.rowsByPlace();
        // The reply being written is its row as drawn, `provisional`: its gallery's
        // frames are painted from its words while they come (Cards' `provisional`).
        const written = (index) => (this.drawnRows || []).find((row) =>
            row.provisional && row.index === index) || null;
        return Array.prototype.map.call(transcript.children, (node) => {
            const index = Number(node.dataset.index);
            return {node, row: node.classList.contains("provisional") ? written(index) : saved.get(index) || null};
        });
    };

    /** Every message by its place, as `rowAt` answers one: looked for through the thread for
     *  each bubble, a long one's were a walk a bubble, many times a second. */
    Studio.prototype.rowsByPlace = function () {
        const found = new Map();
        const conversation = this.view && this.view.conversation;
        ((conversation && conversation.messages) || []).forEach((row) => {
            if (!found.has(row.index)) found.set(row.index, row);
        });
        return found;
    };

    /** A bubble's box for its cards, after its words and before its actions. */
    Studio.prototype.cardHolder = function (node, wanted) {
        let box = Array.prototype.find.call(node.children, (child) => child.classList.contains("jobs")) || null;
        if (!box && wanted) {
            box = make(this.doc, "div", "jobs");
            const actions = Array.prototype.find.call(node.children, (child) => child.classList.contains("actions"));
            node.insertBefore(box, actions || null);
        }
        return box ? {box, host: box} : null;
    };

    /** A message's picture, fetched by the store with the page's key; a
     *  frame that says so where it cannot be shown, never the file's name. */
    Studio.prototype.figure = function (attachment) {
        const doc = this.doc;
        const figure = make(doc, "figure", "picture");
        const missing = () => {
            if (figure.classList.contains("missing")) return;
            while (figure.firstChild) figure.removeChild(figure.firstChild);
            figure.style.minHeight = "";
            figure.classList.remove("coming");
            figure.classList.add("missing");
            figure.appendChild(make(doc, "span", "note", "Picture unavailable"));
        };
        const store = this.store();
        if (!attachment.url || !attachment.available || !store || typeof store.picture !== "function") {
            missing();
            return figure;
        }
        const image = make(doc, "img");
        image.alt = "Attached picture";
        // Drawn again for a new revision, the picture is a new element, and without a size
        // until the browser has it again, a moment later: the conversation was shorter
        // for that moment, the browser pulled its scroll in, and a reader's tap or wheel
        // just before read it as theirs -- the room undocked and the picture moved under
        // their second tap (2026-12-13: "Tapping an image cause unexpected scroll
        // jumps"). It holds the height it was last drawn at until it is there.
        const held = pictureHeights.get(attachment.url);
        if (held) figure.style.minHeight = held + "px";
        image.addEventListener("load", () => {
            figure.style.minHeight = "";
            figure.classList.remove("coming");
            const height = image.getBoundingClientRect().height;
            if (height > 0) keepPictureHeight(attachment.url, height);
        });
        image.addEventListener("error", missing);
        figure.appendChild(image);
        // A double tap shows it full screen, as a macro's picture is
        // (forge_assistant_plus.js, `fullScreen`), and there it moves on through
        // the conversation's other pictures and videos (2026-12-11).
        const plus = NS.plus;
        if (plus && typeof plus.whenDoubleTapped === "function" && typeof plus.fullScreen === "function") {
            plus.whenDoubleTapped(figure, () => plus.fullScreen(image, {cards: this.plusCards(),
                                                                       url: attachment.url,
                                                                       key: typeof plus.ownKeyOf === "function"
                                                                           ? plus.ownKeyOf(figure) : ""}),
                                  attachment.url);
        }
        const shown = (made) => {
            if (image.parentNode) image.src = made;
        };
        // Its small copy, once it is near the view: every picture of the thread was asked
        // for whole as it was opened, and one tapped waited behind them (2026-12-29).
        if (plus && typeof plus.ownPicture === "function") {
            if (!held) figure.classList.add("coming");
            plus.ownPicture(figure, image, store, attachment.url, shown, missing);
        } else store.picture(attachment.url).then(shown, missing);
        return figure;
    };

    /** A message's pictures: its one as it always was, or, for a message of
     *  several (2026-12-10: the user asked for several pictures in one
     *  message), every one in a row, the first first (`attachment.more`). */
    Studio.prototype.messagePictures = function (attachment) {
        const more = attachment.more || [];
        if (!more.length) return this.figure(attachment);
        const row = make(this.doc, "div", "figures");
        [attachment].concat(more).forEach((one) => row.appendChild(this.figure(one)));
        return row;
    };

    /** Whether a message shows its actions: the newest finished reply, and an
     *  older one the reader tapped. */
    Studio.prototype.showsActions = function (row, newest) {
        return row.role === "assistant" && !row.provisional
            && (row.index === newest || row.index === this.opened);
    };

    /** What a tap opens the actions of: a reply. */
    Studio.prototype.tappable = function () {
        return ".bubble.reply";
    };

    /** An action pressed: Copy, Use or Use & Generate. */
    Studio.prototype.doAct = function (name, row) {
        if (name === "copy") return this.copy(row);
        return this.use(row, name === "go");
    };

    Studio.prototype.actions = function (row) {
        const doc = this.doc;
        const bar = make(doc, "div", "actions");
        const use = button(doc, "act use", "Use", "Make this reply WanGP's prompt");
        const go = button(doc, "act go", "Use & Generate",
                          "Make this reply WanGP's prompt and press WanGP's Generate");
        const copy = button(doc, "act copy", "Copy", "Copy the reply");
        use.dataset.act = "use";
        go.dataset.act = "go";
        copy.dataset.act = "copy";
        [use, go, copy].forEach((node) => {
            node.dataset.index = String(row.index);
            bar.appendChild(node);
        });
        return bar;
    };

    /** A tap in the transcript: an action pressed, or a message tapped to show
     *  its actions (and tapped again to put them away): a reply here, any
     *  message in Conversation+'s room (`tappable`). */
    Studio.prototype.tapTranscript = function (event) {
        const target = event.target;
        if (!target || typeof target.closest !== "function") return;
        const act = target.closest("[data-act]");
        if (act) {
            const index = Number(act.dataset.index);
            const row = this.rowAt(index);
            if (!row) return;
            this.doAct(act.dataset.act, row, act);
            return;
        }
        // A tap on a card is the card's to judge (Cards' `tapCard`).
        if (target.closest(NO_TAP)) return;
        const bubble = target.closest(this.tappable());
        if (!bubble) return;
        this.tapMessage(bubble);
    };

    /** A message tapped: its actions shown, or put away, and its cards' details with them. */
    Studio.prototype.tapMessage = function (node) {
        if (!node || typeof node.matches !== "function" || !node.matches(this.tappable())) return false;
        const index = Number(node.dataset.index);
        if (!Number.isFinite(index)) return false;
        this.opened = this.opened === index ? -1 : index;
        if (this.view) this.render(this.view);
        return true;
    };

    /** Whether a message shows its actions now (`showsActions`, drawn by `bubble`). */
    Studio.prototype.messageOpen = function (node) {
        return !!node && Array.prototype.some.call(node.children || [], (child) =>
            !!child.classList && child.classList.contains("actions"));
    };

    Studio.prototype.rowAt = function (index) {
        const conversation = this.view && this.view.conversation;
        const messages = (conversation && conversation.messages) || [];
        for (let at = 0; at < messages.length; at += 1) {
            if (messages[at].index === index) return messages[at];
        }
        return null;
    };

    // -- a reply's thinking, as the reader leaves it -------------------------- //

    Studio.prototype.foldKey = function (fold) {
        const bubble = typeof fold.closest === "function" ? fold.closest(".bubble") : null;
        return bubble ? conversationKey(this.view) + "#" + bubble.dataset.index : "";
    };

    /** Every box of the `bubbles` just drawn given what the reader left it as: a reply being written
     *  starts as the reader last left one in this browser, a written one shut;
     *  a box at that index whose words begin otherwise is another reply's. */
    Studio.prototype.keepFolds = function (bubbles) {
        const found = [];
        bubbles.forEach((node) => {
            Array.prototype.push.apply(found, Array.prototype.slice.call(
                node.querySelectorAll("details.forge-assistant-thinking")));
        });
        found.forEach((fold) => {
            const key = this.foldKey(fold);
            if (!key) return;
            const live = fold.getAttribute("data-thinking") === "live";
            const words = fold.querySelector(".forge-assistant-thinking-text");
            const head = String((words && words.textContent) || "").slice(0, 80);
            let kept = this.folds.get(key);
            if (kept && ((live && !kept.live) || !(kept.head.indexOf(head) === 0 || head.indexOf(kept.head) === 0))) {
                kept = null;
            }
            if (!kept) {
                kept = {open: live && stored(FOLD_OPEN, "shut") === "open", head, live, follow: true};
                this.folds.set(key, kept);
            }
            if (head.length > kept.head.length) kept.head = head;
            kept.live = live;
            fold.dataset.kept = key;
            if (!!fold.open !== kept.open) fold.open = kept.open;
            if (kept.open && words && kept.follow && live) words.scrollTop = words.scrollHeight;
        });
    };

    Studio.prototype.toggled = function (event) {
        const fold = event.target;
        if (!fold || fold.tagName !== "DETAILS" || !fold.dataset || !fold.dataset.kept) return;
        const kept = this.folds.get(fold.dataset.kept);
        if (!kept || kept.open === !!fold.open) return;
        kept.open = !!fold.open;
        store(FOLD_OPEN, kept.open ? "open" : "shut");
        if (kept.open && !kept.live) {
            kept.follow = false;
            const words = fold.querySelector(".forge-assistant-thinking-text");
            if (words) words.scrollTop = 0;
        }
        if (this.following) this.pin();
    };

    Studio.prototype.scrolledFold = function (event) {
        const words = event.target;
        if (!words || !words.classList || !words.classList.contains("forge-assistant-thinking-text")) return;
        const fold = words.parentNode;
        const kept = fold && fold.dataset ? this.folds.get(fold.dataset.kept) : null;
        if (!kept) return;
        kept.follow = words.scrollHeight - words.scrollTop - words.clientHeight <= FOLLOW_END_PX;
    };

    /** Formulas typeset once KaTeX is there; its stylesheet given to the
     *  shadow root, which the page's does not reach. */
    Studio.prototype.typeset = function () {
        const root = this.root;
        if (!root || typeof root.querySelector !== "function") return;
        const pending = root.querySelector(".forge-assistant-math[data-tex]");
        if (!pending) return;
        const sheet = document.querySelector("link[data-forge-assistant-katex]");
        if (sheet && !root.querySelector("link[data-forge-assistant-katex]")) {
            const copy = this.doc.createElement("link");
            copy.rel = "stylesheet";
            copy.href = sheet.href;
            copy.setAttribute("data-forge-assistant-katex", sheet.getAttribute("data-forge-assistant-katex") || "");
            root.insertBefore(copy, root.firstChild);
        }
        if (typeof NS.typesetMath === "function" && NS.typesetMath(root)) return;
        const loading = typeof NS.loadKatex === "function" ? NS.loadKatex() : null;
        if (loading && typeof loading.then === "function") {
            loading.then(() => {
                if (this.root === root) this.typeset();
            }, () => null);
        }
    };

    // -- following the conversation ------------------------------------------- //

    Studio.prototype.distanceToEnd = function () {
        const transcript = this.nodes.transcript;
        return transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight;
    };

    Studio.prototype.pin = function () {
        const transcript = this.nodes.transcript;
        if (!transcript) return;
        // Docked, the end is the conversation's own: no room is kept under it.
        if (this.roomBelow) this.holdRoom(0);
        const end = Math.max(0, transcript.scrollHeight - transcript.clientHeight);
        if (Math.abs(transcript.scrollTop - end) > 0.5) transcript.scrollTop = end;
    };

    /** Whether the reader is scrolling: their hand on the transcript, or a
     *  fling of theirs still going. */
    Studio.prototype.readerScrolling = function () {
        const now = Date.now();
        return this.pressing || now < this.handUntil || now < this.flingUntil;
    };

    /** A scroll: the reader's while their hand is on the transcript or their
     *  fling goes on, the layout's otherwise. Only the reader's docks the
     *  conversation at its end or leaves it where they put it; the layout's is put
     *  back at the end while docked (2026-12-13: "If i am not scroll locked to the
     *  bottom, nothing should auto scroll or force the position to jump. Only user
     *  action should! ... It should either stay docked or move when i move it!"):
     *  a window grown under a reader near the end no longer docks them. While the
     *  full-screen view holds the place, every scroll is the layout's -- the tap
     *  that opened it included. Away from the end, what moves the reader's place
     *  is put back where it moves it (`keepPlace`, from the size watcher), and
     *  nothing else is: the browser's own find in the page is the reader's. */
    Studio.prototype.scrolled = function () {
        const transcript = this.nodes.transcript;
        if (!transcript) return;
        // The conversation shorter than it was, and the view at its end: the browser
        // moved the reader up to keep the end in view, whoever's hand was on it -- the
        // tap on Again or Retry that made it shorter included. The layout's: their place
        // is put back, with room under the end (`keepPlace`), and nothing docks them.
        const height = transcript.scrollHeight;
        const shrank = this.seenHeight > 0 && height < this.seenHeight - 0.5;
        this.seenHeight = height;
        const ours = this.wrote !== null && Math.abs(transcript.scrollTop - this.wrote) < 1;
        this.wrote = null;
        if (ours) {
            if (this.following) this.pin();
            this.showJump();
            return;
        }
        if (shrank && !this.following && this.place && !this.placeHeld
                && this.distanceToEnd() <= FOLLOW_END_PX) {
            this.keepPlace();
            this.seenHeight = transcript.scrollHeight;
            this.showJump();
            return;
        }
        if (!this.placeHeld && this.readerScrolling()) {
            this.flingUntil = Date.now() + FLING_GAP_MS;
            // The conversation's own end, not the room kept under it (`holdRoom`).
            if (this.contentToEnd() <= FOLLOW_END_PX) {
                this.following = true;
                this.place = null;
                if (this.roomBelow) this.pin();
            } else {
                this.following = false;
                this.notePlace();
                this.trimRoom();
            }
        } else if (this.following) {
            this.pin();
        }
        this.showJump();
    };

    // -- the reader's place, while not docked ------------------------------------ //
    //
    // What is at the top of the view -- the first message whose foot is below the
    // view's top, by its place in the thread (a message drawn again for a new
    // revision is a new element), or inside a message taller than that the first
    // picture or video of it still in view -- and how far its top is from the
    // view's. The browser's own anchoring is off (`overflow-anchor: none`) and could
    // not follow a message drawn again; this puts it back wherever a message grows,
    // is drawn again or a picture arrives above it.

    Studio.prototype.placeOf = function (node, row) {
        const top = this.nodes.transcript.getBoundingClientRect().top;
        const media = node !== row && node.getAttribute ? node.getAttribute("data-media") || "" : "";
        return {node, row: (row && row.dataset && row.dataset.row) || "", media,
                offset: node.getBoundingClientRect().top - top,
                rowOffset: row ? row.getBoundingClientRect().top - top : 0};
    };

    Studio.prototype.notePlace = function () {
        const transcript = this.nodes.transcript;
        if (!transcript || this.following || this.placeHeld) return;
        const top = transcript.getBoundingClientRect().top;
        // The first whose foot is below the top, by halves: they stand one under another.
        const rows = transcript.children;
        let low = 0;
        let high = rows.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (rows[middle].getBoundingClientRect().bottom > top + 1) high = middle;
            else low = middle + 1;
        }
        const row = rows[low] || null;
        if (!row) {
            this.place = null;
            return;
        }
        let node = row;
        if (row.getBoundingClientRect().top < top) {
            const media = Array.prototype.find.call(row.querySelectorAll("figure[data-media]"),
                (figure) => figure.getClientRects().length > 0 && figure.getBoundingClientRect().bottom > top + 1);
            if (media) node = media;
        }
        this.place = this.placeOf(node, row);
    };

    /** The place's element now: itself, else the same message's -- and in it the
     *  same picture or video -- drawn again; with the offset it is to be at. */
    Studio.prototype.placeNow = function (place) {
        const transcript = this.nodes.transcript;
        if (place.node && place.node.isConnected && transcript.contains(place.node)) {
            return {node: place.node, offset: place.offset};
        }
        const row = place.row ? Array.prototype.find.call(transcript.children,
            (node) => node.dataset && node.dataset.row === place.row) : null;
        if (!row) return null;
        if (place.media) {
            const media = Array.prototype.find.call(row.querySelectorAll("figure[data-media]"),
                (figure) => figure.getAttribute("data-media") === place.media && figure.getClientRects().length > 0);
            if (media) {
                place.node = media;
                return {node: media, offset: place.offset};
            }
            return {node: row, offset: place.rowOffset};
        }
        place.node = row;
        return {node: row, offset: place.offset};
    };

    /** The reader's place put back, while they scroll too: their scroll notes the
     *  place as it goes (`scrolled`), so what moved it besides -- a card above drawn
     *  again taller or shorter as the pictures come -- is all that is put back
     *  (2026-12-13: "Simple scrolling while generation are actively coming in causes
     *  unexpected scroll jumps!"). Nothing is written while nothing moved it, so a
     *  fling of theirs goes on. */
    Studio.prototype.keepPlace = function () {
        const transcript = this.nodes.transcript;
        const place = this.place;
        if (!transcript || !place || this.following) return;
        const found = this.placeNow(place);
        if (!found) return;
        const moved = found.node.getBoundingClientRect().top - transcript.getBoundingClientRect().top - found.offset;
        if (Math.abs(moved) < 1) {
            this.trimRoom();
            return;
        }
        let end = Math.max(0, transcript.scrollHeight - transcript.clientHeight);
        const wanted = transcript.scrollTop + moved;
        // What shrank under the reader -- a reply cleared for Retry, a card drawn again
        // as Again or a re-roll starts -- left too little under them to stay where they
        // were, and the browser had moved them up: room is kept under the end instead
        // (2026-12-19: "I get scrolled to different locations when am waiting on reply
        // to finish, or media, or requesting re roll or again").
        if (wanted > end + 0.5) {
            this.holdRoom(this.roomBelow + (wanted - end));
            end = Math.max(0, transcript.scrollHeight - transcript.clientHeight);
        }
        const to = Math.max(0, Math.min(end, wanted));
        if (Math.abs(to - transcript.scrollTop) >= 0.5) this.writeScroll(to);
        this.trimRoom();
    };

    /** The conversation scrolled to `top` by the room itself, to keep the reader's
     *  place: noted, so the scroll it makes is not taken for theirs (`scrolled`). */
    Studio.prototype.writeScroll = function (top) {
        const transcript = this.nodes.transcript;
        transcript.scrollTop = top;
        this.wrote = transcript.scrollTop;
    };

    /** The reader's own hand going on toward the end -- a wheel turned down, a finger
     *  going up, ↓, Page Down, End or Space -- where nothing is left to scroll but the
     *  room kept under the conversation (`holdRoom`): they are at its end, and docked.
     *  No scroll would come to say so. */
    Studio.prototype.onward = function () {
        if (!this.roomBelow || this.following || this.placeHeld) return;
        if (this.distanceToEnd() > FOLLOW_END_PX) return;
        this.following = true;
        this.place = null;
        this.pin();
        this.showJump();
    };

    /** How far the view's foot is from the conversation's own end: the distance to the
     *  scroller's end less the room kept under it. */
    Studio.prototype.contentToEnd = function () {
        return this.distanceToEnd() - (this.roomBelow || 0);
    };

    /** Room of `px` under the conversation's end, as padding the scroller already has
     *  more of: a reader who is not docked is never moved by what shrinks under them
     *  -- the browser would have to move them up to keep its end in view -- and the room
     *  goes as the conversation grows into it or the reader scrolls up from it
     *  (`trimRoom`), and at once when they are docked (`pin`). Nothing of it shows while
     *  it is under the view. */
    Studio.prototype.holdRoom = function (px) {
        const transcript = this.nodes && this.nodes.transcript;
        const room = Math.max(0, Math.ceil(Number(px) || 0));
        if (!transcript || room === (this.roomBelow || 0)) return;
        this.roomBelow = room;
        transcript.style.paddingBottom = room ? "calc(var(--fade, 18px) + " + room + "px)" : "";
    };

    /** The room kept to what the view needs under the conversation's end now: no more
     *  than the view's foot is past it. Taken in only: what is under the view goes, so
     *  nothing in view moves. */
    Studio.prototype.trimRoom = function () {
        if (!this.roomBelow) return;
        const needed = Math.max(0, -this.contentToEnd());
        if (needed < this.roomBelow - 0.5) this.holdRoom(needed);
    };

    /** `change` made to what stands above the conversation -- a line come or gone
     *  there moves its box down or up -- and the reader who is not docked left where
     *  they were on the screen: the conversation scrolled by as much as its box moved
     *  (2026-12-13: "Simple scrolling while generation are actively coming in causes
     *  unexpected scroll jumps!"). Docked, its end is followed as ever. */
    Studio.prototype.keepAcross = function (change) {
        const transcript = this.nodes.transcript;
        if (!transcript || this.following || !transcript.isConnected) {
            change();
            return;
        }
        const top = transcript.getBoundingClientRect().top;
        change();
        const shift = transcript.getBoundingClientRect().top - top;
        if (Math.abs(shift) < 0.5) return;
        const was = transcript.scrollTop;
        this.writeScroll(was + shift);
        const scrolled = transcript.scrollTop - was;
        const place = this.place;
        if (place) {
            place.offset -= scrolled;
            place.rowOffset -= scrolled;
        }
    };

    /** The full-screen view opened on a picture or video of this conversation:
     *  the reader's place is that picture where it is now, held while the view
     *  shows and put back when it goes, whatever came in or was drawn again
     *  meanwhile (2026-12-13: "i just care about when i exit full media, i return
     *  to where i clicked to open ... even if i swipe through the media, just
     *  return to the original position"). */
    Studio.prototype.holdPlace = function (source) {
        const transcript = this.nodes.transcript;
        if (!transcript || !source || !transcript.contains(source)) return false;
        const node = (source.closest && source.closest("figure[data-media]")) || source;
        let row = node;
        while (row && row.parentNode !== transcript) row = row.parentNode;
        if (!row) return false;
        if (!this.placeHeld) this.heldDocked = this.following;
        this.placeHeld += 1;
        this.following = false;
        this.place = this.placeOf(node, row);
        this.showJump();
        return true;
    };

    /** The view gone: the place put back, and held a moment longer while the
     *  window settles from the browser's full screen. Docked again when it was
     *  docked and is at the end still. */
    Studio.prototype.letPlaceGo = function () {
        if (!this.placeHeld) return;
        const win = (this.doc && this.doc.defaultView) || window;
        win.setTimeout(() => {
            this.placeHeld = Math.max(0, this.placeHeld - 1);
            if (this.placeHeld || !this.nodes.transcript) return;
            this.keepPlace();
            if (this.heldDocked && this.contentToEnd() <= FOLLOW_END_PX) {
                this.following = true;
                this.place = null;
                if (this.roomBelow) this.pin();
            }
            this.heldDocked = false;
            this.showJump();
        }, PLACE_SETTLE_MS);
    };

    /** The ring at the conversation's top left, while pictures are on their way. */
    Studio.prototype.paintLoading = function () {
        const node = this.nodes.loading;
        if (this.loadingTimer) window.clearTimeout(this.loadingTimer);
        this.loadingTimer = 0;
        if (!node) return;
        const load = NS.picturesComing();
        NS.plus.paintRing(node, !!load, load && load.share, false);
        if (load) this.loadingTimer = window.setTimeout(() => this.paintLoading(), 120);
    };

    Studio.prototype.showJump = function () {
        const jump = this.nodes.jump;
        // Left as it is while the full-screen view holds the place: nothing under the
        // view changes while it shows.
        if (!jump || this.placeHeld) return;
        const hidden = !!this.following;
        if (jump.hidden !== hidden) jump.hidden = hidden;
    };

    // -- the status line -------------------------------------------------------- //

    Studio.prototype.tell = function (text, kind) {
        this.told = {text: String(text || ""), kind: kind || "info", at: Date.now()};
        if (this.view) this.renderStatus(this.view);
        window.setTimeout(() => {
            if (this.view && this.root) this.renderStatus(this.view);
        }, TOLD_FOR + 50);
    };

    Studio.prototype.say = function (text, kind, share) {
        const nodes = this.nodes;
        if (!nodes.line) return;
        const words = String(text || "");
        const shown = kind || "info";
        const changed = nodes.line.textContent !== words || nodes.status.getAttribute("data-kind") !== shown;
        if (nodes.line.textContent !== words) nodes.line.textContent = words;
        if (nodes.status.getAttribute("data-kind") !== shown) nodes.status.setAttribute("data-kind", shown);
        const measured = typeof share === "number" && isFinite(share);
        nodes.bar.hidden = !measured;
        if (measured) nodes.fill.style.width = Math.round(Math.min(Math.max(share, 0), 1) * 1000) / 10 + "%";
        // Every amber or red line the page shows has a line in the log.
        if (changed && (shown === "warn" || shown === "error") && words && window.mcShown
            && typeof window.mcShown.say === "function") {
            try {
                window.mcShown.say(words, shown, WHERE);
            } catch (error) { /* the log is never a second failure */ }
        }
    };

    /** Send the thread's unanswered message again -- the store's, as the
     *  panel's Send again is -- and say so when it could not be. */
    Studio.prototype.sendAgain = function () {
        const store = this.store();
        if (!store || typeof store.sendAgain !== "function") return Promise.resolve(null);
        if (ramDiskHolds()) return Promise.resolve(null);
        if (this.nodes.retry) this.nodes.retry.hidden = true;
        return Promise.resolve(store.sendAgain()).then((outcome) => {
            if (outcome && !outcome.ok) {
                this.tell((outcome.error && outcome.error.message) || "That could not be sent again.",
                          "warn");
            }
            return outcome;
        }).catch((error) => {
            this.tell((error && error.message) || "That could not be sent again.", "warn");
            return null;
        });
    };

    Studio.prototype.renderStatus = function (view) {
        // Send again stands beside whatever the line says, for as long as the
        // thread ends with a message of yours that nothing is answering.
        const retry = this.nodes.retry;
        const offered = !!(view.ready && !view.error && view.unanswered);
        if (retry && retry.hidden === offered) retry.hidden = !offered;
        if (!view.ready) {
            this.say(view.error || "Connecting…", view.error ? "warn" : "info");
            return;
        }
        if (view.error) {
            this.say(view.error, "warn");
            return;
        }
        const fresh = this.told && Date.now() - this.told.at < TOLD_FOR;
        if (fresh && this.told.kind !== "info") {
            this.say(this.told.text, this.told.kind);
            return;
        }
        const operation = view.operation;
        if (operation && !operation.terminal) {
            const line = typeof NS.progressLine === "function" ? NS.progressLine(view)
                : (operation.status || "Writing…");
            this.say(line, "info", operation.progress ? operation.progress.share : undefined);
            return;
        }
        if (fresh) {
            this.say(this.told.text, this.told.kind);
            return;
        }
        // The thread's newest reply failed: why, in amber, until the thread
        // moves on (the store's `failureFor`).
        if (view.failure) {
            this.say(view.failure.line, "warn");
            return;
        }
        if (view.cacheUpdate && view.selection && view.selection.thread) {
            const reading = view.cacheReading;
            this.say((reading && reading.line) || "Updating cache…", "info",
                     reading ? reading.share : undefined);
            return;
        }
        if (!view.selection || !view.selection.thread) {
            this.say(this.noThreadLine(view), "info");
            return;
        }
        if (!view.conversation) {
            this.say("Loading the conversation…", "info");
            return;
        }
        this.say(view.unanswered ? "Your last message has no reply."
            : (view.readyAhead ? (NS.READY_AHEAD || "Ready: your next message starts at once.") : ""),
            "info");
    };

    /** What the line says while no thread is open. */
    Studio.prototype.noThreadLine = function (view) {
        return view.characters && view.characters.length
            ? "Pick a conversation in LLM Studio, or start a new thread."
            : "No conversations yet. Start one in LLM Studio.";
    };

    // -- the composer ------------------------------------------------------------ //

    Studio.prototype.renderComposer = function (view) {
        const input = this.nodes.input;
        const key = conversationKey(view);
        const text = (view.draft && view.draft.text) || "";
        const doc = this.doc;
        const focused = !!doc && (typeof doc.hasFocus !== "function" || doc.hasFocus())
            && doc.activeElement === this.room && this.root.activeElement === input;
        // Never written under somebody's typing -- but a different thread's
        // draft is that thread's, whatever has the keyboard.
        if (key !== this.draftKey || (!focused && input.value !== text)) {
            if (input.value !== text) input.value = text;
            this.draftKey = key;
            this.grow();
        }
        this.paintSend(view);
    };

    Studio.prototype.paintSend = function (view) {
        const send = this.nodes.send;
        if (!send || !view) return;
        const running = !!(view.operation && !view.operation.terminal);
        const label = running ? "Stop" : "Send";
        if (send.textContent !== label) send.textContent = label;
        send.setAttribute("data-stop", running ? "1" : "0");
        send.title = running ? "Stop the reply" : "Send (Enter); Shift+Enter is a new line";
        send.disabled = this.sending || (!running && !this.canSend(view));
    };

    Studio.prototype.canSend = function (view) {
        if (!view || !view.ready || view.error || !view.conversation) return false;
        if (view.operation && !view.operation.terminal) return false;
        const draft = view.draft || {};
        // Every picture ready: one still uploading, or one that failed, holds
        // the message until it is there, or taken off.
        const held = attachedTo(draft);
        if (held.some((one) => one.state !== "ready")) return false;
        const typed = String(this.nodes.input ? this.nodes.input.value : draft.text || "").trim();
        return !!typed || held.length > 0 || !!this.chosenPicture();
    };

    /** Every picture, or the video, a draft carries, the first first
     *  (forge_assistant_store.js: `attachment`, then `more`). */
    function attachedTo(draft) {
        return [draft.attachment].concat(draft.more || []).filter(Boolean);
    }

    /** The box as tall as its words, to a few lines, then scrolling. */
    Studio.prototype.grow = function () {
        const input = this.nodes.input;
        if (!input) return;
        const win = (this.doc && this.doc.defaultView) || window;
        let line = 20;
        try {
            line = parseFloat(win.getComputedStyle(input).lineHeight) || 20;
        } catch (error) { /* the default */ }
        input.style.height = "auto";
        const most = Math.round(line * COMPOSER_MAX_LINES + 18);
        const wanted = Math.min(input.scrollHeight + 2, most);
        input.style.height = wanted + "px";
        input.style.overflowY = input.scrollHeight + 2 > most ? "auto" : "hidden";
    };

    Studio.prototype.pressSend = function () {
        const view = this.store() ? this.store().snapshot() : null;
        if (!view) return;
        if (view.operation && !view.operation.terminal) {
            this.stop(view);
            return;
        }
        this.send(view);
    };

    Studio.prototype.stop = function (view) {
        const store = this.store();
        if (store && view.operation) store.stop(view.operation.id);
        if (NS.speech && typeof NS.speech.stopPlayback === "function") {
            NS.speech.stopPlayback({origin: "any"});
        }
    };

    /** What goes with this message from WanGP's page: `{picture}` to attach
     *  the one chosen, and a `note` when it is left out for a reason worth
     *  saying. */
    Studio.prototype.pictureFor = function (view) {
        const chosen = this.chosenPicture();
        if (!chosen) return {};
        const label = chosen.label.charAt(0).toLowerCase() + chosen.label.slice(1);
        if (view.capabilities && view.capabilities.vision === false) {
            return {note: "The model running cannot see pictures, so the " + label + " was left out.",
                    kind: "warn"};
        }
        if (view.draft && view.draft.attachment) {
            const what = view.draft.attachment.kind === "video" ? "A video" : "A picture";
            return {note: what + " is already attached to this message, so the " + label
                + " was not added.", kind: "info"};
        }
        const key = conversationKey(view);
        const messages = (view.conversation && view.conversation.messages) || [];
        const pictured = messages.filter((message) => message.attachment).length;
        const last = this.sent.get(key);
        // The model keeps the newest picture of a thread in view; the same one
        // again, with none sent since, is context spent on nothing.
        if (last && last.src === chosen.src && last.pictured === pictured && pictured > 0) {
            return {note: "Same " + label + " as last time, so it was not sent again.", kind: "info",
                    same: true};
        }
        return {picture: {src: chosen.src, name: pictureName(chosen), label: "WanGP's " + label,
                          kind: chosen.kind}, pictured};
    };

    Studio.prototype.send = function (view) {
        if (this.sending || !this.canSend(view)) return Promise.resolve(false);
        if (ramDiskHolds()) return Promise.resolve(false);
        const store = this.store();
        const typed = String((this.nodes.input && this.nodes.input.value) || "");
        // `@krea.photo.update` alone saves the macro and sends nothing (2026-12-11: "The
        // confirmation message should just show up as a quick status where other LLM
        // status are in our chat at the bottom status area"): the store's submitUpdates.
        // So does a `.new`, with the LoRAs it is to have (NS.onlySaves, mc_plus_new).
        const updates = typeof NS.onlySaves === "function" ? NS.onlySaves(typed)
            : (typeof NS.onlyUpdates === "function" ? NS.onlyUpdates(typed) : null);
        if (!updates || typeof store.submitUpdates !== "function") return this.sendWords(view);
        const key = conversationKey(view);
        if (typeof store.setDraftText === "function") store.setDraftText(typed, key);
        this.sending = true;
        this.paintSend(view);
        return Promise.resolve(store.submitUpdates(key)).then((outcome) => {
            this.sending = false;
            // No macro of that name: the words go to the model as any message does.
            if (!outcome) return this.sendWords(this.store().snapshot());
            if (this.nodes.input && !(store.draft && store.draft(key).text)) {
                this.nodes.input.value = "";
                this.grow();
            }
            this.tell(outcome.said, outcome.kind);
            if (this.view) this.paintSend(this.store().snapshot());
            return !!outcome.ok;
        }, (error) => {
            this.sending = false;
            this.tell((error && error.message) || "That macro could not be saved.", "warn");
            if (this.view) this.paintSend(this.store().snapshot());
            return false;
        });
    };

    /** A message of words, and what goes with it, sent. */
    Studio.prototype.sendWords = function (view) {
        if (this.sending || !this.canSend(view)) return Promise.resolve(false);
        const store = this.store();
        const key = conversationKey(view);
        // What was typed is the store's draft before anything else happens.
        if (typeof store.setDraftText === "function" && this.nodes.input) {
            store.setDraftText(this.nodes.input.value, key);
        }
        const plan = this.pictureFor(view);
        const typed = String((this.nodes.input && this.nodes.input.value) || "").trim();
        if (!typed && !(view.draft && view.draft.attachment) && !plan.picture) {
            if (plan.note) this.tell(plan.note, plan.kind);
            return Promise.resolve(false);
        }
        const shell = NS.shell;
        let staged = Promise.resolve(true);
        if (plan.picture) {
            if (!shell || typeof shell.attachShowing !== "function") {
                this.tell("The " + plan.picture.label.replace(/^WanGP's /, "") + " could not be attached "
                    + "here, so nothing was sent.", "warn");
                return Promise.resolve(false);
            }
            staged = Promise.resolve(shell.attachShowing(plan.picture, key));
        }
        this.sending = true;
        this.paintSend(view);
        return staged.then((ready) => {
            if (!ready) {
                const why = shell && shell.attachFailure ? ": " + shell.attachFailure : "";
                this.tell("The " + plan.picture.label.replace(/^WanGP's /, "") + " could not be attached"
                    + why + ". Nothing was sent.", "warn");
                return false;
            }
            if (plan.note) this.tell(plan.note, plan.kind);
            return Promise.resolve(store.submit(this.submitExtra(view))).then((outcome) => {
                if (outcome && outcome.ok) {
                    if (plan.picture) this.sent.set(key, {src: plan.picture.src, pictured: plan.pictured + 1});
                    if (this.nodes.input && !(store.draft && store.draft(key).text)) {
                        this.nodes.input.value = "";
                        this.grow();
                    }
                    // Docked, it stays docked; away from the end, it stays where the
                    // reader is (2026-12-13: "just submitting a reply causing a scroll
                    // jump! ... It should either stay docked or move when i move it!").
                    if (this.following) this.pin();
                    else this.keepPlace();
                    return true;
                }
                if (outcome && outcome.lost) {
                    this.tell("Checking whether your message was sent…", "warn");
                    Promise.resolve(store.checkPending && store.checkPending()).then((found) => {
                        if (found && found.ok) {
                            if (typeof store.refresh === "function") store.refresh();
                        } else {
                            this.tell("Your message was not sent. Press Send to try again.", "warn");
                        }
                    });
                    return false;
                }
                this.tell((outcome && outcome.error && outcome.error.message) || "That could not be sent.",
                          "warn");
                return false;
            });
        }).catch((error) => {
            this.tell((error && error.message) || "That could not be sent.", "warn");
            return false;
        }).then((done) => {
            this.sending = false;
            if (this.view) this.paintSend(this.store().snapshot());
            return done;
        });
    };

    /** Files pasted into the box: pictures and videos of the kinds a message takes go
     *  with it (the panel's `pastedFiles` and `pickFiles`, into this view's draft), and any
     *  other paste is the box's own. */
    Studio.prototype.paste = function (event) {
        const shell = NS.shell;
        if (!shell || typeof shell.pastedFiles !== "function") return;
        const files = shell.pastedFiles(event, this.nodes.input);
        if (!files.length) return;
        if (!this.view) {
            this.tell("This conversation is not ready for a picture yet.", "warn");
            return;
        }
        shell.pickFiles(files, this.store(), (words, kind) => this.tell(words, kind));
    };

    /** What a message sent from here says besides its words: nothing here;
     *  Conversation+'s room says it was sent from there. */
    Studio.prototype.submitExtra = function () {
        return undefined;
    };

    // -- threads -------------------------------------------------------------------- //

    Studio.prototype.chooseThread = function (thread) {
        const store = this.store();
        const view = this.view;
        if (!store || !view || !thread || thread === (view.selection && view.selection.thread)) return;
        const character = (view.conversation && view.conversation.conversation
                           && view.conversation.conversation.character) || view.selection.character;
        store.select(character, thread);
        // And LLM Studio's tab with it: the two are one conversation.
        if (NS.shell && typeof NS.shell.openInStudio === "function") NS.shell.openInStudio(thread);
    };

    Studio.prototype.newThread = function () {
        const store = this.store();
        const view = this.view;
        if (!store || !view) return Promise.resolve(false);
        const character = (view.conversation && view.conversation.conversation
                           && view.conversation.conversation.character) || view.selection.character;
        if (!character) {
            this.tell("Choose a character in LLM Studio first.", "warn");
            return Promise.resolve(false);
        }
        this.tell("Starting a new thread with " + character + "…", "info");
        return Promise.resolve(store.createThread(character)).then((outcome) => {
            if (!outcome || !outcome.ok) {
                this.tell((outcome && outcome.error && outcome.error.message)
                    || "A new thread could not be started.", "warn");
                return false;
            }
            const made = outcome.resulting_conversation || {};
            if (NS.shell && typeof NS.shell.openInStudio === "function") NS.shell.openInStudio(made.thread_id || "");
            this.tell("New thread with " + character + ".", "info");
            if (this.nodes.input) this.nodes.input.focus();
            return true;
        });
    };

    // -- Use, Use & Generate, Copy -------------------------------------------------- //

    /** A reply as WanGP's prompt -- and, for Use & Generate, WanGP's Generate
     *  pressed once the prompt is written. */
    Studio.prototype.use = function (row, generate) {
        const api = wangp();
        if (!api || typeof api.setPrompt !== "function") {
            this.tell("WanGP's page is not ready to take a prompt.", "warn");
            return Promise.resolve(false);
        }
        const prompt = promptOf(this.promptWords(row));
        if (!prompt) {
            this.tell("That reply has no words to use.", "warn");
            return Promise.resolve(false);
        }
        const before = typeof api.prompt === "function"
            ? Promise.resolve(api.prompt()).catch(() => null) : Promise.resolve(null);
        return before.then((current) => {
            const was = current && current.ok ? String(current.prompt || "") : "";
            const words = triggerWords(this.doc);
            const value = withTriggers(prompt, was, words);
            const kept = value.length - prompt.length;
            return Promise.resolve(api.setPrompt(value)).then((answer) => {
                if (!answer || !answer.ok) {
                    this.tell("WanGP's prompt was not written"
                        + (answer && answer.message ? ": " + answer.message : "") + ".", "warn");
                    return false;
                }
                if (!generate) {
                    this.tell(kept ? "The reply is WanGP's prompt now, after its trigger words."
                        : "The reply is WanGP's prompt now.", "info");
                    return true;
                }
                if (typeof api.generate !== "function") {
                    this.tell("The reply is WanGP's prompt now; press Generate to start.", "warn");
                    return true;
                }
                return Promise.resolve(api.generate()).then((started) => {
                    if (started && started.ok) {
                        this.tell(started.message || "WanGP is generating.", "info");
                        return true;
                    }
                    this.tell("The reply is WanGP's prompt now, but WanGP did not start"
                        + (started && started.message ? ": " + started.message : "") + ".", "warn");
                    return false;
                });
            });
        }).catch((error) => {
            this.tell("WanGP's prompt was not written: " + ((error && error.message) || "no answer") + ".",
                      "warn");
            return false;
        });
    };

    /** A reply's answer -- never its thinking -- on the clipboard, by the
     *  frame's own navigator, whose document the press focused. */
    Studio.prototype.copy = function (row) {
        const text = this.wordsOf(row);
        const win = (this.doc && this.doc.defaultView) || window;
        const done = () => {
            this.tell("Copied.", "info");
            return true;
        };
        const fallback = () => {
            const doc = this.doc;
            const area = make(doc, "textarea");
            area.value = text;
            area.setAttribute("readonly", "");
            area.style.position = "fixed";
            area.style.opacity = "0";
            this.root.appendChild(area);
            area.select();
            let ok = false;
            try {
                ok = doc.execCommand("copy");
            } catch (error) {
                ok = false;
            }
            this.root.removeChild(area);
            if (ok) return done();
            this.tell("The reply could not be copied.", "warn");
            return false;
        };
        const clipboard = win.navigator && win.navigator.clipboard;
        if (clipboard && typeof clipboard.writeText === "function") {
            return clipboard.writeText(text).then(done, fallback);
        }
        return Promise.resolve(fallback());
    };

    // -- Show the model: one of WanGP's pictures ------------------------------------- //

    Studio.prototype.readPictures = function () {
        if (!this.root) return;
        const api = wangp();
        let list = [];
        try {
            list = api && typeof api.studioImages === "function" ? api.studioImages() : [];
        } catch (error) {
            list = [];
        }
        const found = picturesFrom(list);
        let video = null;
        try {
            video = videoFrom(api && typeof api.studioVideo === "function" ? api.studioVideo() : null);
        } catch (error) {
            video = null;
        }
        const key = JSON.stringify([found.map((picture) => [picture.choice, picture.label, picture.src]),
                                    video ? [video.src, video.seconds] : null]);
        if (key === this.picturesKey) return;
        this.picturesKey = key;
        this.pictures = found;
        this.galleryVideo = video;
        if (this.view) {
            this.renderPictures(this.view);
            this.paintSend(this.view);
        }
    };

    /** The picture chosen, if WanGP's page holds it now. */
    Studio.prototype.chosenPicture = function () {
        if (!this.choice || this.choice === "none") return null;
        for (let at = 0; at < this.pictures.length; at += 1) {
            if (this.pictures[at].choice === this.choice) return this.pictures[at];
        }
        return null;
    };

    Studio.prototype.choose = function (choice) {
        const wanted = choice && choice !== "none" ? String(choice) : "none";
        this.choice = wanted;
        store(CHOICE_KEY, wanted);
        if (this.view) {
            this.renderPictures(this.view);
            this.paintSend(this.view);
        }
    };

    Studio.prototype.renderPictures = function (view) {
        const row = this.nodes.pictures;
        if (!row) return;
        const blind = !!(view && view.capabilities && view.capabilities.vision === false);
        const chosen = this.chosenPicture();
        const key = JSON.stringify([this.picturesKey, chosen ? chosen.choice : "none", blind]);
        if (row.dataset.drawn === key) return;
        row.dataset.drawn = key;
        while (row.firstChild) row.removeChild(row.firstChild);
        const video = this.galleryVideo;
        row.hidden = !this.pictures.length && !video;
        if (row.hidden) return;
        const doc = this.doc;
        row.appendChild(make(doc, "span", "label", "Show the model"));
        const chip = (choice, label, picture) => {
            const node = button(doc, "chip", undefined, picture ? "Send WanGP's " + label.toLowerCase()
                + " with your message" : "Send no picture from WanGP's page");
            node.setAttribute("role", "radio");
            node.setAttribute("data-choice", choice);
            const on = (chosen ? chosen.choice : "none") === choice;
            node.setAttribute("aria-checked", String(on));
            node.disabled = blind && !!picture;
            if (picture) {
                const thumb = make(doc, "img", "thumb");
                thumb.alt = "";
                thumb.src = picture.src;
                node.appendChild(thumb);
            }
            node.appendChild(make(doc, "span", "", label));
            row.appendChild(node);
        };
        if (this.pictures.length) {
            chip("none", "None", null);
            this.pictures.forEach((picture) => chip(picture.choice, picture.label, picture));
        }
        if (video) {
            // Not one of the choices: a press opens the trimmer, and what it
            // cuts is attached to the next message (`chooseVideo`).
            const node = button(doc, "chip video", undefined, "Choose a part of the video WanGP's gallery "
                + "shows, to send with your next message");
            node.setAttribute("data-video", "1");
            node.disabled = blind;
            node.appendChild(make(doc, "span", "play", "\u25b6"));
            node.appendChild(make(doc, "span", "", "Video\u2026"));
            row.appendChild(node);
        }
        if (blind) row.appendChild(make(doc, "span", "note", "The model running cannot see pictures."));
    };

    /** Video…: the part of WanGP's video the model is shown, chosen and cut in
     *  the trimmer and attached to the next message (the panel's own
     *  `stageVideo`, so it is the draft's attachment the panel sends too). */
    Studio.prototype.chooseVideo = function () {
        const video = this.galleryVideo;
        const shell = NS.shell;
        if (!video) return Promise.resolve(null);
        if (!shell || typeof shell.stageVideo !== "function") {
            this.tell("WanGP's video could not be attached here.", "warn");
            return Promise.resolve(null);
        }
        // The trimmer's subtitle: the file's name where the tab gave one.
        const label = video.name ? "WanGP's video \u00b7 " + video.name : "WanGP's video";
        return Promise.resolve(shell.stageVideo({wangp: {src: video.src, seconds: video.seconds},
                                                 name: video.name || "WanGP's video", label},
                                                (text, kind) => this.tell(text, kind)))
            .then((attached) => {
                if (attached && this.nodes.input) {
                    try { this.nodes.input.focus({preventScroll: true}); } catch (error) { /* fine */ }
                }
                return attached;
            });
    };

    /** What the next message carries, over the composer: a thumb each in one row, with
     *  its ✕ in the corner and what it is in its title (2026-12-26: "I would be okay
     *  with a strip of thumbs and x buttons only") -- dimmed while it uploads, ringed
     *  when it failed. A clip cut from a video, which goes alone, is marked ▶. */
    Studio.prototype.renderAttached = function (view) {
        const row = this.nodes.attached;
        if (!row) return;
        const held = attachedTo(view.draft || {});
        const key = JSON.stringify(held.map((one) => [one.localId || one.token || "", one.state, one.kind || ""]));
        if (row.dataset.drawn === key) return;
        row.dataset.drawn = key;
        // A thumb has no words: why one could not be used is said on the status line, once.
        held.filter((one) => one.state === "failed" && this.failedSaid !== one.localId).forEach((one) => {
            this.failedSaid = one.localId;
            this.tell(one.reason || "That picture could not be used.", "warn");
        });
        const at = row.scrollLeft;
        const more = held.length > row.childNodes.length;
        while (row.firstChild) row.removeChild(row.firstChild);
        row.hidden = !held.length;
        row.setAttribute("data-kind", held.length && held[0].kind === "video" ? "video" : "picture");
        held.forEach((one, place) => row.appendChild(this.attachedTile(one, place)));
        row.scrollLeft = more ? row.scrollWidth : at;
    };

    Studio.prototype.attachedTile = function (one, at) {
        const doc = this.doc;
        const video = one.kind === "video";
        const item = make(doc, "span", "extra");
        item.setAttribute("data-state", one.state);
        item.setAttribute("role", "listitem");
        const name = one.name || (video ? "A video" : "A picture");
        const said = {uploading: "Attaching\u2026", failed: one.reason || "That picture could not be used."}[one.state]
            // One of the thread's own, attached by a hold, has no length until it is cut.
            || (video && !one.ref && typeof NS.videoWords === "function" ? NS.videoWords(one) : "");
        // What a macro made it from goes with it to the model.
        const made = one.made && typeof one.made.prompt === "string" ? one.made.prompt.trim() : "";
        item.title = name + (said ? " \u00b7 " + said : "")
            + (made ? "\nMade by " + (one.made.macro ? "@" + one.made.macro : "a macro") + " from: " + made : "");
        if (one.preview) {
            const thumb = make(doc, "img", "thumb");
            thumb.alt = name;
            thumb.src = one.preview;
            item.appendChild(thumb);
        } else {
            item.appendChild(make(doc, "span", "name", name));
        }
        if (video) item.appendChild(make(doc, "span", "play", "\u25b6"));
        const drop = button(doc, "drop", "\u2715", video ? "Take the video off this message"
            : "Take this picture off this message");
        drop.setAttribute("aria-label", video ? "Remove the attached video"
            : "Remove attached picture " + (at + 1) + (said ? " (" + said + ")" : ""));
        drop.setAttribute("data-drop", "1");
        if (one.localId) drop.setAttribute("data-local-id", one.localId);
        item.appendChild(drop);
        return item;
    };

    // -- styles ---------------------------------------------------------------------- //

    const STYLE = [
        ".studio { box-sizing: border-box; display: flex; flex-direction: column; flex: 1 1 auto;",
        "  min-height: 0; height: 100%; gap: 6px; padding: 6px 0 8px;",
        "  color: var(--body-text-color, inherit); font-size: var(--text-md, 14px); }",
        ".studio * { box-sizing: border-box; }",
        "[hidden] { display: none !important; }",
        "button, select, textarea { font: inherit; color: inherit; }",
        ".head { display: flex; align-items: center; gap: 6px; flex: 0 0 auto; min-width: 0; }",
        ".who { flex: 0 1 auto; max-width: 40%; overflow: hidden; text-overflow: ellipsis;",
        "  white-space: nowrap; font-weight: 600; }",
        ".threads { flex: 1 1 auto; min-width: 0; height: 32px; padding: 0 8px;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  border-radius: 8px; background: var(--input-background-fill, transparent); }",
        ".new, .jump, .act, .chip, .send, .retry { cursor: pointer; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".new { flex: 0 0 auto; height: 32px; padding: 0 12px; white-space: nowrap; }",
        "button:disabled { cursor: default; opacity: 0.5; }",
        ".stage { position: relative; flex: 1 1 auto; min-height: 0; display: flex;",
        "  flex-direction: column; }",
        // Messages fade out at the conversation's edges rather than stop at a hard line
        // (2026-12-15: "it would be nice if the chat bubbles did not abruptly cut off"):
        // the box's own mask, the padding as deep as the fade so its ends read clear.
        ".transcript { flex: 1 1 auto; min-height: 0; overflow-y: auto; overflow-anchor: none;",
        "  overscroll-behavior: contain; display: flex; flex-direction: column; gap: 8px;",
        "  padding: var(--fade, 18px) 2px; outline: none;",
        "  -webkit-mask-image: linear-gradient(to bottom, transparent 0, #000 var(--fade, 18px),",
        "    #000 calc(100% - var(--fade, 18px)), transparent 100%);",
        "  mask-image: linear-gradient(to bottom, transparent 0, #000 var(--fade, 18px),",
        "    #000 calc(100% - var(--fade, 18px)), transparent 100%); }",
        ".bubble { max-width: 88%; padding: 0.5em 0.85em; border-radius: 1.15em;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  background: var(--background-fill-secondary, transparent); line-height: 1.45;",
        "  overflow-wrap: anywhere; }",
        ".mine { align-self: flex-end; border-bottom-right-radius: 0.35em;",
        "  border-color: var(--color-accent, rgba(128, 128, 128, 0.6)); }",
        ".reply { align-self: flex-start; border-bottom-left-radius: 0.35em; }",
        ".provisional { opacity: 0.85; border-style: dashed; }",
        // A reply on its way, before its first word.
        ".provisional > .text:empty:first-child::before { content: \"\\2022\\2009\\2022\\2009\\2022\"; display: inline-block;",
        "  animation: breathe 1.4s ease-in-out infinite; }",
        "@supports (background: color-mix(in srgb, red 50%, blue)) {",
        "  .mine { border-color: color-mix(in srgb, var(--color-accent, currentColor) 55%,",
        "      var(--border-color-primary, transparent));",
        "    background: color-mix(in srgb, var(--body-text-color, currentColor) 10%,",
        "      var(--background-fill-primary, transparent)); }",
        "  .chip[aria-checked=\"true\"] { background: color-mix(in srgb,",
        "      var(--color-accent, currentColor) 16%, transparent); }",
        "  .forge-assistant-thinking { background: color-mix(in srgb, var(--color-accent, currentColor) 6%, transparent);",
        "    border-color: color-mix(in srgb, var(--color-accent, currentColor) 35%, var(--border-color-primary, transparent)); }",
        "}",
        ".text > :first-child { margin-top: 0; } .text > :last-child { margin-bottom: 0; }",
        ".text p { margin: 0.35em 0; } .text ul, .text ol { margin: 0.35em 0; padding-left: 1.4em; }",
        ".text blockquote { margin: 0.4em 0; padding-left: 0.7em;",
        "  border-left: 3px solid var(--border-color-primary, rgba(128, 128, 128, 0.4)); }",
        ".text code { font-family: var(--font-mono, monospace); font-size: 0.92em; }",
        ".text .forge-assistant-code { margin: 0.4em 0; padding: 0.5em 0.65em; overflow-x: auto;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4)); border-radius: 6px;",
        "  background: var(--background-fill-primary, transparent); white-space: pre; }",
        ".text table { margin: 0.4em 0; border-collapse: collapse; font-size: 0.95em; }",
        ".text th, .text td { padding: 0.2em 0.5em; text-align: start;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4)); }",
        ".text a { color: var(--link-text-color, var(--color-accent, inherit)); }",
        ".text .forge-assistant-quote { color: var(--color-accent, currentColor); }",
        ".text .forge-assistant-math { font-family: var(--font-mono, monospace); font-size: 0.92em;",
        "  white-space: pre-wrap; opacity: 0.85; }",
        ".text .forge-assistant-math-display { display: block; margin: 0.4em 0; }",
        ".text .katex-display { margin: 0.45em 0; overflow-x: auto; overflow-y: hidden; }",
        ".forge-assistant-thinking { display: block; margin: 0.1em 0 0.6em; min-width: min(14em, 100%);",
        "  overflow: hidden; border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  border-radius: 0.6em; font-size: 0.92em; color: var(--body-text-color-subdued, inherit); }",
        ".forge-assistant-thinking-head { display: flex; align-items: center; gap: 0.55em;",
        "  min-height: 2.5rem; padding: 0.35em 0.75em; cursor: pointer; list-style: none;",
        "  user-select: none; touch-action: manipulation; }",
        ".forge-assistant-thinking-head::-webkit-details-marker { display: none; }",
        ".forge-assistant-thinking-mark { flex: 0 0 auto; width: 0.5em; height: 0.5em; margin: 0 0.1em;",
        "  border-right: 0.14em solid currentColor; border-bottom: 0.14em solid currentColor;",
        "  transform: rotate(-45deg); transition: transform 0.15s ease; }",
        ".forge-assistant-thinking[open] .forge-assistant-thinking-mark { transform: rotate(45deg); }",
        ".forge-assistant-thinking-label { font-weight: 600; }",
        ".forge-assistant-thinking[data-thinking=\"live\"] .forge-assistant-thinking-label {",
        "  animation: breathe 1.6s ease-in-out infinite; }",
        "@keyframes breathe { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }",
        "@media (prefers-reduced-motion: reduce) {",
        "  .provisional > .text:empty:first-child::before { animation: none; }",
        "  .forge-assistant-thinking[data-thinking=\"live\"] .forge-assistant-thinking-label { animation: none; }",
        "  .forge-assistant-thinking-mark { transition: none; } }",
        ".forge-assistant-thinking-size { margin-left: auto; white-space: nowrap; opacity: 0.75;",
        "  font-size: 0.92em; font-variant-numeric: tabular-nums; }",
        ".forge-assistant-thinking-text { max-height: min(18em, 40vh); overflow-y: auto;",
        "  padding: 0.5em 0.75em 0.6em; white-space: pre-wrap; line-height: 1.5;",
        "  border-top: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4)); }",
        ".forge-assistant-saw { display: block; margin: 0.6em 0 0.1em; min-width: min(14em, 100%);",
        "  overflow: hidden; border: 1px dashed var(--border-color-primary, rgba(128, 128, 128, 0.5));",
        "  border-radius: 0.6em; font-size: 0.92em; color: var(--body-text-color-subdued, inherit); }",
        ".forge-assistant-saw-head { display: flex; align-items: center; gap: 0.55em;",
        "  min-height: 2.5rem; padding: 0.35em 0.75em; cursor: pointer; list-style: none;",
        "  user-select: none; touch-action: manipulation; }",
        ".forge-assistant-saw-head::-webkit-details-marker { display: none; }",
        ".forge-assistant-saw-mark { flex: 0 0 auto; width: 0.5em; height: 0.5em; margin: 0 0.1em;",
        "  border-right: 0.14em solid currentColor; border-bottom: 0.14em solid currentColor;",
        "  transform: rotate(-45deg); transition: transform 0.15s ease; }",
        ".forge-assistant-saw[open] .forge-assistant-saw-mark { transform: rotate(45deg); }",
        ".forge-assistant-saw-label { font-weight: 600; }",
        ".forge-assistant-saw-span { margin-left: auto; white-space: nowrap; opacity: 0.75;",
        "  font-size: 0.92em; font-variant-numeric: tabular-nums; }",
        ".forge-assistant-saw-text { max-height: min(18em, 40vh); overflow-y: auto;",
        "  padding: 0.5em 0.75em 0.4em; white-space: pre-wrap; line-height: 1.5;",
        "  border-top: 1px dashed var(--border-color-primary, rgba(128, 128, 128, 0.5)); }",
        ".forge-assistant-saw-actions { display: flex; gap: 4px; padding: 0 0.75em 0.55em; }",
        ".forge-assistant-saw-actions button { cursor: pointer; min-height: 28px; padding: 1px 12px;",
        "  font-size: 0.9em; border-radius: 999px; background: transparent;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4)); }",
        "@media (prefers-reduced-motion: reduce) { .forge-assistant-saw-mark { transition: none; } }",
        ".picture { margin: 0.4em 0 0; touch-action: manipulation; } .picture img { display: block; max-width: 100%;",
        "  max-height: 14em; border-radius: 0.6em; }",
        // One that has not come yet holds about the room it will take.
        ".picture.coming { min-height: 14em; min-width: 7em; } .figures > .picture.coming { min-height: 10em; }",
        ".picture.coming img { visibility: hidden; }",
        ".picture.missing .note { opacity: 0.7; font-size: 0.9em; }",
        // A message of several pictures: every one in a row, each smaller than a message's one.
        ".figures { display: flex; flex-wrap: wrap; gap: 0.4em; margin: 0.4em 0 0; }",
        ".figures > .picture { flex: 0 1 auto; max-width: calc(50% - 0.2em); margin: 0; }",
        ".figures > .picture img { max-height: 10em; }",
        ".actions { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 0.5em; }",
        ".act { min-height: 30px; padding: 2px 12px; font-size: 0.9em; }",
        ".act.go { border-color: var(--color-accent, currentColor); }",
        ".jump { position: absolute; z-index: 3; left: 50%; bottom: 10px; transform: translateX(-50%);",
        "  padding: 4px 14px; font-size: 0.85em; white-space: nowrap;",
        "  background: var(--background-fill-secondary, Canvas);",
        "  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.35); }",
        ".status { position: relative; flex: 0 0 auto; min-height: 1.3em; font-size: 0.85em;",
        "  color: var(--body-text-color-subdued, inherit); }",
        ".status[data-kind=\"warn\"] { color: var(--color-orange-600, #c2410c); }",
        ".status[data-kind=\"error\"] { color: var(--error-text-color, #dc2626); }",
        ".status .line:empty { display: none; }",
        ".status .retry { margin-left: 0.6em; min-height: 26px; padding: 1px 12px; font-size: inherit;",
        "  border-color: var(--color-accent, currentColor); }",
        ".bar { position: absolute; left: 0; right: 0; bottom: -2px; height: 2px;",
        "  background: var(--border-color-primary, rgba(128, 128, 128, 0.3)); overflow: hidden; }",
        ".bar .fill { display: block; height: 100%; width: 0; background: var(--color-accent, currentColor); }",
        ".pictures { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; flex: 0 0 auto; }",
        ".pictures .label { font-size: 0.85em; color: var(--body-text-color-subdued, inherit); margin-right: 2px; }",
        ".pictures .note { font-size: 0.85em; opacity: 0.75; }",
        ".chip { display: inline-flex; align-items: center; gap: 5px; min-height: 30px; padding: 2px 10px;",
        "  font-size: 0.85em; }",
        ".chip[aria-checked=\"true\"] { border-color: var(--color-accent, currentColor); font-weight: 600; }",
        ".chip .thumb { width: 22px; height: 22px; object-fit: cover; border-radius: 4px; margin-left: -4px; }",
        ".chip.video .play { font-size: 0.75em; }",
        ".attached { display: flex; align-items: center; gap: 6px; flex: 0 0 auto; min-width: 0;",
        "  overflow-x: auto; overscroll-behavior-x: contain; scrollbar-width: none; }",
        ".attached::-webkit-scrollbar { display: none; }",
        ".attached .extra { position: relative; flex: 0 0 auto; display: inline-flex; align-items: center;",
        "  justify-content: center; width: 44px; height: 44px; border-radius: 8px; overflow: hidden;",
        "  border: 1px solid var(--border-color-primary, rgba(127, 127, 127, 0.35)); }",
        ".attached .thumb { display: block; width: 100%; height: 100%; object-fit: cover; }",
        ".attached .extra[data-state=\"uploading\"] .thumb { opacity: 0.5; }",
        ".attached .extra[data-state=\"failed\"] { border: 2px solid var(--error-text-color, var(--color-accent, currentColor)); }",
        ".attached .name { max-width: 100%; padding: 0 2px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;",
        "  font-size: 0.7em; }",
        ".attached .play { position: absolute; left: 4px; bottom: 2px; font-size: 0.7em; color: #fff;",
        "  text-shadow: 0 0 3px #000; pointer-events: none; }",
        // A finger's target in the thumb's corner, the mark itself small.
        ".attached .drop { position: absolute; top: 0; right: 0; width: 28px; height: 28px; padding: 0 2px 6px 9px;",
        "  cursor: pointer; border: 0; color: #fff; font-size: 10px; line-height: 1;",
        "  background: radial-gradient(circle at calc(100% - 10px) 10px, rgba(0, 0, 0, 0.72) 8px, transparent 9px); }",
        ".composer { display: flex; align-items: flex-end; gap: 6px; flex: 0 0 auto; }",
        ".input { flex: 1 1 auto; min-width: 0; resize: none; overflow-y: hidden; line-height: 1.4;",
        "  padding: 8px 12px; border-radius: 14px; outline: none;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  background: var(--input-background-fill, transparent); }",
        ".input:focus { border-color: var(--color-accent, currentColor); }",
        ".send { flex: 0 0 auto; height: 38px; padding: 0 16px; font-weight: 600;",
        "  border-color: var(--button-primary-border-color, var(--color-accent, currentColor));",
        "  background: var(--button-primary-background-fill, var(--color-accent, transparent));",
        "  color: var(--button-primary-text-color, inherit); }",
        ".send[data-stop=\"1\"] { background: transparent; color: inherit; }",
    ].join("\n");

    // -- the room, as Mini Paint's tab says ------------------------------------------- //

    let studio = null;

    function theStudio() {
        if (!studio) studio = new Studio(null);
        return studio;
    }

    function hear(event) {
        const detail = (event && event.detail) || {};
        try {
            if (detail.open && detail.room) theStudio().open(detail.room);
            else if (studio) studio.close();
        } catch (error) {
            console.error("Forge Assistant: the studio's conversation could not be drawn", error);
        }
    }

    /** A room already there when this ran: Mini Paint's tab said so before. */
    function look() {
        const api = wangp();
        if (!api || typeof api.studio !== "function") return;
        let found = null;
        try {
            found = api.studio();
        } catch (error) {
            found = null;
        }
        if (found && found.open && found.room) hear({detail: found});
    }

    document.addEventListener(EVENT, hear);
    if (typeof onUiLoaded === "function") {
        onUiLoaded(look);
    } else if (document.readyState !== "loading") {
        look();
    } else {
        document.addEventListener("DOMContentLoaded", look);
    }

    NS.studio = {
        Studio,
        current: () => studio,
        promptOf,
        withTriggers,
        triggerWords,
        picturesFrom,
        pictureName,
        holds,
        EVENT,
        CHOICE_KEY,
    };
})();
