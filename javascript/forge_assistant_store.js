// Forge Assistant -- the page's copy of the conversation, and how it stays true.
//
// One store per page. It holds what the server has said, what this page has
// typed, and which requests are in flight; every view reads from it and no view
// writes to it. That separation is not tidiness -- it is what makes "an event
// for thread A cannot touch thread B's draft" a property of one file rather
// than a rule four files have to remember.
//
// Three things here are load-bearing and none of them is obvious.
//
// *Cursors, not callbacks.* A browser's connection always eventually drops: a
// laptop lid, a phone's radio, a proxy's idle timeout. With a callback the
// answer to "what did I miss" is "nobody knows". With a monotonic cursor it is
// "resume after 4,117", and the only case left -- 4,117 has been trimmed out of
// the server's ring -- is detectable and answered with a fresh snapshot rather
// than with a guess.
//
// *A latched operation id.* Send mints one id, once, before anything is sent.
// A duplicate click reuses it; a retry after a lost response reuses it; the
// server recognises it and returns the first attempt's outcome. The page never
// mints a second id for the same intention, because that is exactly how one
// message becomes two.
//
// *Drafts are keyed by conversation and never silently evicted.* What somebody
// typed is the one thing here that cannot be re-fetched.
//
// The transport is `fetch`, not `EventSource`, for one reason: `EventSource`
// cannot send a header, and the capability has to travel in one rather than in
// a URL that reaches the access log and every `Referer` the page sends
// afterwards.

(function () {
    "use strict";

    const NS = (window.forgeAssistant = window.forgeAssistant || {});

    const PROTOCOL_VERSION = 2;
    const PREFIX = "/model-chain/conversation/v2";
    const HEADER = "x-mc-conversation-key";
    const KEY_FIELD = "mc-llm-chat-conversation-key";

    // The reconnect ladder, in seconds, plus jitter. It stops climbing rather
    // than doubling for ever: a server that has been down for two minutes is
    // not more likely to be up in four, and a page that checks every fifteen
    // seconds costs nothing and comes back the moment it can.
    const BACKOFF = [1000, 2000, 4000, 8000, 15000];

    // How long without a single byte -- events or heartbeats -- before the view
    // says so. The server writes a comment every fifteen seconds, so silence
    // for three of those is the network rather than a quiet conversation.
    const SILENCE = 45000;

    // After this many consecutive stream failures the page stops trying to hold
    // one open and asks for snapshots instead. Polling is transport of last
    // resort, never truth: the cursor still decides what is new.
    const FAILURES_BEFORE_POLLING = 3;
    const POLL_ACTIVE = 2000;
    const POLL_IDLE = 10000;
    const RETRY_STREAM_AFTER = 30000;

    // EVERY REQUEST HAS A DEADLINE.
    //
    // Under HTTP/2 the page has one connection to Forge and a stalled one
    // stalls every request on it; a request with no deadline then waits for
    // ever and looks, from the panel, exactly like a reply that is taking its
    // time. So a plain request that has not answered in REQUEST_DEADLINE is
    // abandoned and said so; an upload gets longer; a stream that has not sent
    // its first byte in OPEN_DEADLINE is let go of. A request the deadline
    // ends is not the server refusing anything: a send keeps its operation id
    // and asks what happened rather than sending again.
    const REQUEST_DEADLINE = 20000;
    const UPLOAD_DEADLINE = 120000;
    const OPEN_DEADLINE = 20000;

    // WHILE A REPLY IS WAITED FOR, THE OPERATION IS ASKED, NOT LISTENED TO.
    //
    // A reply has two halves. First the server does things that produce no
    // words -- starts llama-server, waits for the card, reads the prompt,
    // which on a slow placement is minutes -- and then the words come. A live
    // connection held open through the first half is the connection that
    // came back half-dead in every incident that locked the page up: open as
    // far as the page could tell, silent, and with nothing to say for
    // minutes there is no way to tell it from a healthy one. So the first
    // half is followed by asking: one bounded request for the operation every
    // POLL_WAITING, each of which answers with the phase and how long it has
    // been going. The stream opens at the first word and closes at the last.
    const POLL_WAITING = 2000;
    // A server that says `waits` holds each question until there is something to say, two
    // seconds at most, so the next is asked at once: the first word is here as it is written
    // (2027-01-02: "the reply gallery should populate as soon as possible").
    const POLL_HELD = 60;
    const WRITING = ["generating", "saving"];
    // A thread's compaction while it runs (the server's mc_llm_compact): the
    // feed is held open for it, as for a reply.
    const COMPACTING = ["waiting", "preparing", "writing"];
    const TERMINAL = ["completed", "stopped", "failed", "save_failed", "interrupted"];
    // What a failed reply says when the server gave no line of its own: the
    // server's own begins the same way and says why (mc_llm_conversation_ops
    // failed_status). See `failureFor`.
    const FAILED_LINE = "The reply failed.";

    // WHILE THE PANEL IS OPEN AND NOTHING IS COMING, IT LOOKS NOW AND THEN.
    //
    // Nothing is pushed to a panel that is idle, so what LLM Studio does in
    // the tab -- another thread chosen, a message sent, a reply started --
    // reaches an open panel by its own look: when it opens, when the page
    // comes back, when the workspace changes, when the window is focused, and
    // every IDLE_LOOK in between. A closed panel looks when it opens.
    const IDLE_LOOK = 15000;
    const LOOK_COOLDOWN = 3000;

    // How often the open stream is asked whether it is still alive. `silent()`
    // could always tell a dead one from a quiet one; nothing ever asked it
    // except a returning tab, so a connection that died without closing -- a
    // laptop lid, a VPN reconnect, a remote-desktop session changing hands --
    // stayed "open" and delivered nothing until the page was reloaded.
    const WATCHDOG = 15000;

    // At a moment the network or the page has just come back, a stream that
    // has been quiet for longer than one heartbeat and some slack is presumed
    // dead rather than waited on for the full SILENCE.
    const STALE = 20000;

    // THE FEED IS OPEN ONLY WHILE WORDS ARE COMING.
    //
    // It used to be held for the life of the page, and then from the moment a
    // reply was asked for; both are a connection held open while it waits on
    // nothing, and that is the one that came back half-dead -- open as far as
    // the page could tell, and silent -- in every incident that locked the
    // page up. So it opens for a known boundary and closes at its end: a
    // reply being *written* (from its first word until its terminal event),
    // and its read-aloud while it plays. The wait before the first word is
    // followed by asking (above). Everything else -- which thread LLM Studio
    // is on, threads made or deleted elsewhere, unread counts -- is read when
    // the panel looks. See `review`.
    //
    // A page in the background that is still holding a reply keeps it until
    // the reply ends, or for this long at most.
    const HOLD_FOR_REPLY = 600000;

    // The four actions that end in a model being asked for words (the
    // server's GENERATING). Only these anticipate a reply, so only these are
    // watched for one after they are sent.
    const GENERATING = ["send", "regenerate", "continue", "resend_from_user"];

    // The Gradio component that carries this process's capability, and where
    // Gradio publishes every component's initial value. A restarted server
    // mints a new key; the page keeps the old one in the DOM for ever, and
    // every request it makes is refused. `/config` is behind Gradio's own
    // login check, so reading the new key from it is exactly as privileged as
    // loading the page was -- which is why this does not add an endpoint of
    // its own that would not be.
    const CONFIG = "/config";
    const RENEW_COOLDOWN = 10000;

    const DRAFT_DEBOUNCE = 250;
    // The thread on screen, the branches a turn away from it (`readAhead`) and the ones
    // looked at before.
    const MAX_CACHED_THREADS = 20;
    // How many branches a turn away are read ahead at one time, and how old a reading may
    // be before it is made again: a turn shows it at once and reads it afresh then.
    const AHEAD_MOST = 6;
    const AHEAD_AGAIN = 120000;

    function basePath() {
        // Forge can be served under a path by a reverse proxy. The one thing
        // on the page that certainly knows it is the document's own URL, so
        // the prefix is taken from there rather than from a setting somebody
        // has to keep in step.
        const path = (window.location && window.location.pathname) || "/";
        const marker = path.indexOf("/model-chain/");
        if (marker > 0) return path.slice(0, marker);
        const trimmed = path.replace(/\/[^/]*$/, "");
        return trimmed === "/" ? "" : trimmed;
    }

    function route(name) {
        return basePath() + PREFIX + name;
    }

    /** `start(signal)` with a deadline: the promise it returns, or a rejection
     * with `timeout` set once `ms` have passed. The request is aborted as
     * well where the browser can, so the connection is really let go of;
     * where it cannot, the page at least stops waiting. */
    function bounded(start, ms, why, controller) {
        const owned = controller || (typeof AbortController === "function"
            ? new AbortController() : null);
        let timer = null;
        const expired = new Promise((resolve, reject) => {
            timer = window.setTimeout(() => {
                // Said before the request is let go of: the first of the two to fail is what
                // the page shows, and the browser's own is "signal is aborted without reason"
                // (2026-12-30).
                const error = new Error(why || "The server did not answer in time.");
                error.code = "TIMEOUT";
                error.timeout = true;
                reject(error);
                if (owned) {
                    try {
                        owned.abort();
                    } catch (failed) { /* already gone */ }
                }
            }, ms);
        });
        const request = start(owned ? owned.signal : undefined);
        return Promise.race([request, expired]).finally(() => window.clearTimeout(timer));
    }

    function storageKey(name) {
        return "forge-assistant:" + (basePath() || "/") + ":" + name;
    }

    // Every storage access is wrapped. A private window, blocked site data, a
    // preview frame and a thumbnail capture all answer differently, and two of
    // them throw rather than returning nothing.
    function readStorage(name) {
        try {
            return window.sessionStorage.getItem(storageKey(name));
        } catch (error) {
            return null;
        }
    }

    function writeStorage(name, value) {
        try {
            window.sessionStorage.setItem(storageKey(name), value);
            return true;
        } catch (error) {
            return false;
        }
    }

    /** A snapshot's revision when it is a number (the server's own), else null:
     *  an older file's fingerprint says nothing about which is newer. */
    function revisionOf(snapshot) {
        const revision = snapshot && snapshot.conversation && snapshot.conversation.revision;
        return typeof revision === "number" && isFinite(revision) ? revision : null;
    }

    /** Whether `shown` holds the message `sent` records: it is at or past the
     *  revision the send was accepted at, or, with no revision to compare, it
     *  reaches the message's place. */
    function holdsSent(shown, sent) {
        const revision = revisionOf(shown);
        if (revision !== null && sent.revision > 0) return revision >= sent.revision;
        return ((shown && shown.messages) || []).length > sent.index;
    }

    /** The revision an operation is said to be at (its `result_revision`): the
     *  first heard while it runs is where it began -- your message written, for
     *  a Send -- and the one it ends at is past that only when its reply was
     *  written (a reply that could not be saved ends where it began). */
    function noteRevision(operation, said, terminal) {
        if (typeof said !== "number" || !isFinite(said)) return;
        if (terminal) operation.revision = said;
        else if (typeof operation.start !== "number") operation.start = said;
    }

    /** Your message as it is drawn until the thread holds it: no actions (the
     *  server has not numbered it for you yet), its pictures the ones you saw --
     *  the first as the message's `attachment` and the rest as its `more`, the
     *  shape the server's snapshot gives a message of several. */
    function sentRow(sent, index) {
        const row = {index, role: "user", text: sent.text, active: 0, versions: [sent.text],
                     sending: true};
        const pictures = sent.pictures;
        if (pictures.length) {
            row.attachment = {url: pictures[0], available: true, name: ""};
            if (pictures.length > 1) {
                row.attachment.more = pictures.slice(1).map((url) => ({url, available: true, name: ""}));
            }
        }
        return row;
    }

    /** The picture the composer showed for an attachment, when the page holds
     *  it itself (a data: or blob: address); "" otherwise. */
    function previewOf(attachment) {
        const preview = String(attachment.preview);
        return /^(data|blob):/.test(preview) ? preview : "";
    }

    // Several pictures go with one message (2026-12-10: the user asked for several
    // pictures in one message, attached by the paperclip, pasted, held, or named
    // from the @image list). A draft keeps the first as `attachment`, the shape
    // every view has always read, and the rest after it in `more`, in the order
    // they were added. The server takes at most this many in a message, and a
    // video goes alone in its message: a draft never holds a video beside
    // anything else.
    const MOST_PICTURES = 8;

    /** Every picture, or the video, a draft carries: the first, then the rest. */
    function attachmentsOf(draft) {
        return [draft.attachment].concat(draft.more || []).filter(Boolean);
    }

    /** A draft with nothing in it. */
    function emptyDraft(text) {
        return {text: String(text || ""), attachment: null, more: [], draftVersion: 0,
                pendingTranscripts: [], editBuffer: null};
    }

    /** `now` made what the draft carries, the first first, and the picture of
     *  each it carried that no longer shows let go of: the address the page
     *  made for it, never the copy one of the thread's own (`ref`) carries, nor
     *  one an attachment that takes its place shows too. */
    function lay(draft, now) {
        const showing = new Set(now.map((one) => one.preview));
        attachmentsOf(draft).forEach((gone) => {
            if (!gone.preview || gone.ref || showing.has(gone.preview)) return;
            URL.revokeObjectURL(gone.preview);
        });
        draft.attachment = now[0] || null;
        draft.more = now.slice(1);
    }

    function conversationKey(character, thread) {
        return String(character || "") + "\u0000" + String(thread || "");
    }

    // @NAME.update, alone in a message (2026-12-11: "If i type "@krea.photo.update" that
    // should update the macro to the last run ... The confirmation message should just
    // show up as a quick status where other LLM status are in our chat at the bottom
    // status area"): the server's own reading of it (mc_plus_loras.UPDATE and
    // only_updates), which saves a macro and sends nothing to the model.
    const UPDATE = /(^|[^\w@.\/-])@([a-z0-9][a-z0-9._-]{0,47}?)\.update(?![\w-]|\.\w)/gi;

    /** The macros `text` asks to save with `@NAME.update`, each once, in lower case. */
    function updateNames(text) {
        const found = [];
        const source = String(text || "");
        UPDATE.lastIndex = 0;
        let match = UPDATE.exec(source);
        while (match) {
            const name = match[2].toLowerCase();
            if (found.indexOf(name) === -1) found.push(name);
            match = UPDATE.exec(source);
        }
        UPDATE.lastIndex = 0;
        return found;
    }

    /** The macros a message saves, when it is `@NAME.update` and nothing else -- a
     *  comma or a full stop between two of them aside -- else null. */
    function onlyUpdates(text) {
        const names = updateNames(text);
        if (!names.length) return null;
        const rest = String(text || "").replace(UPDATE, "$1").replace(/[ \t\r\n,;.]+/g, "");
        UPDATE.lastIndex = 0;
        return rest ? null : names;
    }

    // `.new`: what a macro runs now, saved as a new macro of yours (mc_plus_new, 2026-12-12:
    // "I also need a way to create a macro from an attached image ... suggest a way to
    // expand it for a create brand new"; "take a macro from an uploaded attached image and
    // add a lora all in the same prompt"): @krea.photo.new.krea.photo2,
    // @object.info.attach.cat.png.new, @object.info.cars/cary.png.new.krea.car -- read here
    // loosely, to know that a message may save and send nothing. The server reads it as it
    // is (mc_plus_new.save_message), and says when it saves nothing: it is then words.
    const NEW_NAME = "[a-z0-9](?:[a-z0-9._-]{0,46}[a-z0-9_-])?";
    const ENDS = "(?=$|[\\s,;:!?)\\]}'\"`*]|\\.(?![\\w-]))";
    const NEW = new RegExp("(^|[^\\w@.\\/-])@((?:object\\.info\\.(?:attach\\.)?)"
        + "(?:\"[^\"\\n]{1,200}\"(?:\\.[A-Za-z0-9]{1,16})?|[^\\s@\"<>]+?)|[a-z0-9][a-z0-9._-]{0,120}?)"
        + "\\.new(?:\\." + NEW_NAME + ")?" + ENDS, "gi");
    // A Forge LoRA a message adds -- "@.NAME" is "@forge.lora.NAME" written short -- and
    // the strength after it (mc_plus_loras.references).
    const LORA = /(^|[^\w@./-])@(?:forge\.lora)?\.(?:(?:krea|moss)\.(?="))?(?:"[^"\n]{1,200}"(?:\.[A-Za-z0-9]{1,16})?|[^\s@"<>]+)(?:[ \t]*@[ \t]*[+-]?(?:\d+(?:\.\d*)?|\.\d+))?/gi;

    /** Every `.new` in `text`, as written, in order. */
    function newWords(text) {
        const found = [];
        const source = String(text || "");
        NEW.lastIndex = 0;
        let match = NEW.exec(source);
        while (match) {
            found.push("@" + match[2] + source.slice(match.index + match[1].length + 1 + match[2].length,
                                                     NEW.lastIndex));
            match = NEW.exec(source);
        }
        NEW.lastIndex = 0;
        return found;
    }

    /** What a message saves, when it is `.new`, `@NAME.update` and `@forge.lora` and
     *  nothing else -- the marks between them aside: `{updates, news, loras}`, else null.
     *  One of `.new` or `.update` at least: LoRAs alone are a message. */
    function onlySaves(text) {
        const source = String(text || "");
        const updates = updateNames(source);
        const news = newWords(source);
        if (!updates.length && !news.length) return null;
        LORA.lastIndex = 0;
        const loras = LORA.test(source);
        LORA.lastIndex = 0;
        const rest = source.replace(NEW, "$1").replace(UPDATE, "$1").replace(LORA, "$1")
            .replace(/[ \t\r\n,;.]+/g, "");
        NEW.lastIndex = 0;
        UPDATE.lastIndex = 0;
        LORA.lastIndex = 0;
        return rest ? null : {updates, news, loras};
    }

    function uuid() {
        const random = window.crypto && window.crypto.getRandomValues
            ? window.crypto.getRandomValues(new Uint8Array(16))
            : null;
        if (!random) {
            return "x" + Date.now().toString(16) + Math.random().toString(16).slice(2, 14);
        }
        let out = "";
        for (let i = 0; i < random.length; i += 1) {
            out += random[i].toString(16).padStart(2, "0");
        }
        return out;
    }

    /**
     * `options.bank` is "plus" for Conversation+'s own store: Conversation+'s
     * threads are a bank of their own (2026-12-10: "The Conversation+ threads
     * should be a separate bank"), so its room keeps a selection, drafts and
     * reads of its own, and follows LLM Studio's tab to another character
     * but never to one of its threads (`moveFor`). Every other store is the
     * page's one, `NS.store()`.
     */
    function Store(options) {
        this.bank = options && options.bank === "plus" ? "plus" : "";
        this.ready = false;
        this.serverEpoch = "";
        this.pageId = uuid();
        this.capabilities = {};
        this.feed = "";
        this.generation = "";
        this.cursor = 0;
        this.connected = false;
        // Whether a stream has ever been open. "Connecting…" and
        // "Reconnecting…" are different sentences and only one of them is true
        // at a time, and the panel said the second one from the moment it
        // mounted.
        this.everConnected = false;
        this.characters = [];
        this.storageAvailable = true;
        this.failures = 0;
        this.polling = false;
        this.lastTraffic = 0;
        this.selection = {character: "", thread: "", epoch: uuid()};
        // The conversation LLM Studio is on, as last heard -- from the
        // bootstrap's seed, the feed's character_changed, or a look. What a
        // look follows is a *move* of the tab since then, never the tab's
        // standing selection: this page owns its own, and a thread chosen
        // here or started with New chat stays until the tab moves again.
        this.tabSelection = {character: "", thread: ""};
        this.mode = "";
        this.activeWorkspace = "";
        this.snapshots = new Map();      // conversationKey -> snapshot
        this.askedAt = new Map();        // conversationKey -> when that snapshot was asked for
        // What keeps a thread drawn as this page has seen it (2026-12-10: "my
        // message disappear as the LLM goes through its generating states ...
        // Nothing should disappear once shown"; `drawnConversation`): which
        // question each snapshot shown answered and how many had been asked
        // when it landed, and your message from the moment Send is accepted
        // until a snapshot holds it.
        this.snapshotMeta = new WeakMap(); // snapshot shown -> {seq, landed}
        this.sent = new Map();           // conversationKey -> your message, sent
        this._asks = 0;                  // snapshots asked for so far
        this.order = [];                 // LRU of conversation keys
        this.drafts = new Map();         // conversationKey -> draft
        this.operations = new Map();     // operation id -> operation
        this.unread = new Map();         // conversationKey -> count
        this.pictures = new Map();       // picture address -> Promise of a blob URL
        this.lettingGo = new Set();      // blob URLs let out of `pictures`, revoked once unshown
        this.letGoTimer = null;
        this.listeners = new Set();
        // Who follows a thread this page wrote to -- LLM Studio's tab, pressed
        // by the shell (`onThreadMoved`) -- and the operations this page sent
        // that have not been heard to end (`endedHere`).
        this.threadListeners = new Set();
        this._mine = new Set();
        this.speech = {playing: false, owner: "", operation: ""};
        // Whether this page's speaker is reading a reply aloud, as Voice Chat
        // says (`hearSpeaker`), and the unsubscribe it handed back.
        this.speaking = false;
        this._speaker = null;
        // Whether replies are read aloud: Voice Chat's "Speak replies
        // automatically", as the server last said. `null` until it has said,
        // because "off" is a claim -- see `setReadAloud`.
        this.readAloud = null;
        this.error = "";
        this._pending = null;
        this._resending = null;
        this._draftTimer = null;
        this._reconnect = null;
        this._pollTimer = null;
        this._abort = null;
        this._watchdog = null;
        this._retryStream = null;
        this._renewing = null;
        this._renewedAt = 0;
        this._renewFutile = false;
        this._keyOverride = null;
        this._restarting = false;
        // `asleep` is the page being in the background. `sleeping` is the feed
        // closed on purpose -- which is its resting state: it starts closed
        // and opens only while something is coming. See `review`.
        this.asleep = false;
        this.sleeping = true;
        this._sleepTimer = null;
        this._heldTooLong = false;
        this._expecting = 0;
        this._connecting = null;
        // Whether the panel is on screen, as the shell reports it, and whether
        // the conversation is drawn in WanGP's studio (forge_assistant_studio.js,
        // which puts the panel away): the idle look happens only while one of
        // the two shows it (`onScreen`).
        this.shown = false;
        this.studioShown = false;
        this.plusShown = false;
        this._watchTimer = null;
        this._watchFailures = 0;
        this._lookTimer = null;
        this._looked = 0;
        this._restoreDrafts();
    }

    /** A view that threw, on the console and in the extension's log
     *  (mc_shown.js, once): a panel that did not draw says nothing itself. */
    function viewFailed(error) {
        console.error("Forge Assistant: a view failed to render", error);
        try {
            const shown = window.mcShown;
            if (shown && typeof shown.caught === "function") {
                shown.caught("A view of the Forge Assistant failed to render", error, "the Forge Assistant");
            }
        } catch (ignored) { /* the log is never a second failure */ }
    }

    Store.prototype.subscribeState = function (listener) {
        this.listeners.add(listener);
        try {
            listener(this.snapshot());
        } catch (error) {
            viewFailed(error);
        }
        return () => this.listeners.delete(listener);
    };

    Store.prototype.announce = function () {
        const view = this.snapshot();
        this.listeners.forEach((listener) => {
            try {
                listener(view);
            } catch (error) {
                viewFailed(error);
            }
        });
    };

    // An immutable-enough view: the arrays and maps views read are rebuilt, so
    // a view that keeps one cannot mutate the store by accident.
    Store.prototype.snapshot = function () {
        const key = conversationKey(this.selection.character, this.selection.thread);
        return {
            ready: this.ready,
            connected: this.connected,
            everConnected: this.everConnected,
            polling: this.polling,
            idle: this.sleeping,
            waiting: this.waiting(),
            writing: this.writing(),
            stalled: this._watchFailures >= 2,
            error: this.error,
            capabilities: Object.assign({}, this.capabilities),
            selection: Object.assign({}, this.selection),
            mode: this.mode,
            activeWorkspace: this.activeWorkspace,
            conversation: this.drawnConversation(key),
            characters: this.characters.slice(),
            draft: Object.assign(emptyDraft(), this.drafts.get(key) || {}),
            operation: this.operationFor(key),
            // How the thread's newest reply ended, when it failed, and the
            // message of yours nothing is answering -- what Send again sends.
            failure: this.failureFor(key),
            unanswered: this.unanswered(key),
            unread: this.unread.get(key) || 0,
            unreadTotal: Array.from(this.unread.values())
                .reduce((total, count) => total + count, 0),
            speech: Object.assign({}, this.speech),
            speaking: !!this.speaking,
            readAloud: this.readAloud,
            storageAvailable: this.storageAvailable,
            cacheUpdate: this.updatingCache(),
            cacheReading: this.cacheReading(),
            readyAhead: this.readyAhead(),
        };
    };

    Store.prototype.operationFor = function (key) {
        let found = null;
        this.operations.forEach((operation) => {
            if (operation.key === key && !operation.terminal) found = operation;
        });
        return found ? Object.assign({}, found) : null;
    };

    /** The thread as this page draws it: the server's snapshot, and what this
     *  page has seen that the snapshot does not hold yet -- your message, from
     *  the moment Send was accepted (`sent`), and a reply that ended written,
     *  until a snapshot carries it (`writtenFor`). 2026-12-10: "immediate after
     *  submit a reply, i often see my message disappear as the LLM goes through
     *  its generating states ... Nothing should disappear once shown." The
     *  composer is emptied as Send is accepted, and the thread the page held
     *  until the next snapshot landed had no such message: a reply streaming
     *  meanwhile was drawn in its place. A reply that ended was likewise gone
     *  until the snapshot with it saved arrived. */
    Store.prototype.drawnConversation = function (key) {
        const shown = this.snapshots.get(key)
            || (this.standIn && this.standIn.key === key ? this.standIn.conversation : null);
        if (!shown || !Array.isArray(shown.messages)) return shown;
        const sent = this.sent.get(key);
        const pending = sent && !holdsSent(shown, sent) ? sent : null;
        const written = this.writtenFor(key, shown);
        if (!pending && !written.length) return shown;
        const messages = shown.messages.slice();
        // Each in its place: a written reply drawn as it was while it was
        // written, until the saved one lands, and your message where it was sent.
        const items = written.map((operation) => ({at: operation.targetIndex, operation}));
        if (pending) items.push({at: pending.index, sent: pending});
        const place = (item) => (typeof item.at === "number" && item.at >= 0 ? item.at : Infinity);
        items.sort((a, b) => place(a) - place(b));
        items.forEach((item) => {
            if (item.sent) {
                messages.push(sentRow(item.sent, messages.length));
                return;
            }
            const at = item.at;
            const reply = {role: "assistant", text: String(item.operation.text || ""),
                           thinking: String(item.operation.thinking || ""), provisional: true,
                           operation: String(item.operation.id || "")};
            if (typeof at === "number" && at >= 0 && at < messages.length) {
                messages[at] = Object.assign({}, messages[at], reply);
            } else {
                messages.push(Object.assign({index: messages.length, active: 0,
                                             versions: [reply.text]}, reply));
            }
        });
        return Object.assign({}, shown, {messages});
    };

    /** The replies in `key`'s thread that ended written -- each one's text, where
     *  it goes and the revision it was written at -- that the snapshot shown is
     *  older than, in the order they were heard of. A reply that is running is
     *  none of them: the views draw that one themselves, after these. */
    Store.prototype.writtenFor = function (key, shown) {
        // A thread never written through the guarded store says its bytes' fingerprint
        // for its revision (mc_llm_conversation_store.token_of): older than any number.
        const said = shown && shown.conversation && shown.conversation.revision;
        const revision = typeof said === "string" ? 0 : revisionOf(shown);
        if (revision === null) return [];
        const found = [];
        this.operations.forEach((operation) => {
            if (operation && operation.key === key && operation.terminal
                && typeof operation.revision === "number" && typeof operation.start === "number"
                && operation.revision > operation.start && operation.revision > revision
                && String(operation.text || "")) {
                found.push(operation);
            }
        });
        return found;
    };

    /** The thread's newest reply, when it failed: `{id, line}`, the line the
     *  server's status for it -- "The reply failed:" and why -- or null.
     *
     *  2026-12-08: "I submitted a prompt and nothing happened." The reply had
     *  failed, and the panel and the studio, which show a reply only while it
     *  runs, went back to "Ready." the moment it ended. Two witnesses, and the
     *  later decides: the reply's own end as this page heard it (its terminal
     *  event, or the answer to asking after it), and the thread's snapshot,
     *  whose `failure` is the server's word on the thread's newest reply while
     *  nothing has changed the thread since (mc_llm_conversation_ops
     *  last_failure) -- which is also what says it after a reload, or for a
     *  reply this page saw end only as no longer running. */
    Store.prototype.failureFor = function (key) {
        if (this.operationFor(key)) return null;
        let latest = null;
        this.operations.forEach((operation) => {
            if (operation && operation.key === key) latest = operation;
        });
        if (latest && latest.terminal && Number(latest.ended || 0) >= (this.askedAt.get(key) || 0)) {
            return latest.phase === "failed"
                ? {id: String(latest.id), line: String(latest.status || FAILED_LINE)} : null;
        }
        const shown = this.snapshots.get(key);
        const said = shown && shown.failure;
        if (!said || !said.operation_id) return null;
        return {id: String(said.operation_id), line: String(said.status || FAILED_LINE)};
    };

    /** The thread's last message, when it is yours and nothing is answering it:
     *  `{index, version}`, what Send again sends, or null. The state a failed,
     *  stopped or interrupted reply leaves, and the server answers such a
     *  message in place (mc_llm_conversation_ops._plan_resend). */
    Store.prototype.unanswered = function (key) {
        if (this.operationFor(key) || this.waiting()) return null;
        const shown = this.snapshots.get(key);
        const messages = shown && shown.messages;
        if (!messages || !messages.length) return null;
        // Answered: the reply that just ended is on screen, its snapshot on the way.
        if (this.writtenFor(key, shown).length) return null;
        const last = messages[messages.length - 1];
        if (!last || last.role !== "user") return null;
        const index = typeof last.index === "number" ? last.index : messages.length - 1;
        return {index, version: Number(last.active) || 0};
    };

    /** Send the thread's unanswered message again (`unanswered`), once a
     *  press: a second press while the first is on its way is the first. */
    Store.prototype.sendAgain = function () {
        if (this._resending) return this._resending;
        const key = conversationKey(this.selection.character, this.selection.thread);
        const last = this.unanswered(key);
        if (!last) {
            return Promise.resolve({ok: false, error: {code: "NOTHING_TO_SEND",
                message: "There is no unanswered message of yours to send again."}});
        }
        const envelope = this.envelope("resend_from_user",
                                       {target: {index: last.index, version: last.version}});
        envelope.payload = {};
        const sending = this.send(envelope);
        this._resending = sending;
        const done = () => {
            if (this._resending === sending) this._resending = null;
        };
        sending.then(done, done);
        return sending;
    };

    // -- the capability -------------------------------------------------- //

    function keyInput() {
        const field = document.getElementById(KEY_FIELD);
        if (!field) return null;
        return field.tagName === "TEXTAREA" || field.tagName === "INPUT"
            ? field
            : field.querySelector("textarea, input");
    }

    Store.prototype.key = function () {
        const input = keyInput();
        const found = (input && input.value) || "";
        // A renewed key stands in for the one it replaced and nothing else. If
        // the field ever changes to something else, that is newer than both.
        const override = this._keyOverride;
        if (override && (found === override.stale || !found)) return override.fresh;
        return found;
    };

    /** Ask Gradio for this process's key, when the one on the page is refused.
     *
     * Resolves true when a different key was found and adopted. One request
     * at a time, and not more often than RENEW_COOLDOWN: a server that keeps
     * refusing a fresh key is refusing for a reason this cannot fix, and a
     * page that fetched the whole Gradio config in a loop would be a worse
     * problem than the one it was solving.
     */
    Store.prototype.renewKey = function () {
        if (this._renewing) return this._renewing;
        // Once per episode. A renewal that found the key the page already had
        // means the refusal is about something else, and asking again every
        // ten seconds would be a multi-megabyte config fetched for ever. Any
        // request that succeeds ends the episode.
        if (this._renewFutile) return Promise.resolve(false);
        if (Date.now() - this._renewedAt < RENEW_COOLDOWN) return Promise.resolve(false);
        this._renewedAt = Date.now();
        const stale = this.key();
        this._renewing = fetch(basePath() + CONFIG, {credentials: "same-origin"})
            .then((response) => (response.ok ? response.json() : null))
            .then((config) => {
                const components = (config && config.components) || [];
                const holder = components.find((item) => item && item.props
                    && item.props.elem_id === KEY_FIELD);
                const fresh = holder && typeof holder.props.value === "string"
                    ? holder.props.value : "";
                if (!fresh || fresh === stale) {
                    this._renewFutile = true;
                    return false;
                }
                this._keyOverride = {stale, fresh};
                // Into the field as well, so anything else that reads it is
                // current. No event is dispatched: nothing on the Python side
                // listens to this field, and a synthetic `input` would be a
                // Gradio change nobody asked for.
                const input = keyInput();
                if (input) input.value = fresh;
                return true;
            })
            .catch(() => false)
            .then((renewed) => {
                this._renewing = null;
                return renewed;
            });
        return this._renewing;
    };

    Store.prototype.headers = function (extra) {
        const headers = Object.assign({}, extra || {});
        const key = this.key();
        if (key) headers[HEADER] = key;
        return headers;
    };

    Store.prototype.request = function (path, options) {
        const settings = Object.assign({credentials: "same-origin"}, options || {});
        settings.headers = this.headers(settings.headers);
        const deadline = settings.deadline || REQUEST_DEADLINE;
        delete settings.deadline;
        return bounded((signal) => {
            if (signal) settings.signal = signal;
            return fetch(route(path), settings);
        }, deadline).then((response) => {
            if (!response.ok) {
                return response.json().catch(() => ({})).then((body) => {
                    const error = new Error((body.error && body.error.message)
                        || ("The server answered " + response.status));
                    error.status = response.status;
                    error.code = body.error && body.error.code;
                    error.body = body;
                    if (response.status === 401) this.refused();
                    throw error;
                });
            }
            this._renewFutile = false;
            return response.json();
        });
    };

    /** A request was refused for its key.
     *
     * That happens for one reason in practice: the server restarted, minted a
     * new key, and this page is still holding the old one. It used to be the
     * end of the conversation until a reload -- "Reload the page", every two
     * seconds, for as long as the tab stayed open. Now the key is renewed and,
     * because a new key means a new process, the session is started over.
     * The refused request still fails; everything it was part of is rebuilt.
     */
    Store.prototype.refused = function () {
        this.renewKey().then((renewed) => {
            if (renewed) this.restarted();
        });
    };

    // -- starting up ------------------------------------------------------ //

    Store.prototype.start = function () {
        if (this._starting) return this._starting;
        this._starting = this.request("/bootstrap?page=" + encodeURIComponent(this.pageId))
            .then((found) => {
                this.ready = true;
                this.serverEpoch = found.server_epoch || "";
                this.serverWaits = found.waits === true;
                this.capabilities = found.capabilities || {};
                this.characters = found.characters || [];
                this.mode = found.mode || this.mode;
                this.noteReadAloud(found);
                this.error = "";
                // WHICH CONVERSATION. Without this the panel opened on an empty
                // character and an empty thread, `refresh()` returned early
                // because there was nothing to ask about, and the transcript
                // was never going to be given anything to draw.
                //
                // A seed and not a source of truth: the preference it comes
                // from is installation-wide, so it says which conversation was
                // last opened on this machine. This page owns its selection
                // from here (two windows may deliberately differ).
                const seed = found.selection || {};
                this.noteTab(seed);
                if (this.bank === "plus") {
                    // Conversation+'s bank: the tab's character, and which of
                    // its threads is the room's to say (forge_assistant_plus.js).
                    if (!this.selection.character && seed.character) {
                        this.selection = {character: String(seed.character || ""), thread: "",
                                          epoch: uuid()};
                    }
                } else if (!this.selection.thread && seed.thread_id) {
                    this.selection = {character: String(seed.character || ""),
                                      thread: String(seed.thread_id || ""),
                                      epoch: uuid()};
                }
                this.announce();
                this.watch();
                // No feed: one is opened only if the snapshot shows a reply
                // on its way. See `review`.
                return this.refresh();
            })
            .catch((error) => {
                this.ready = false;
                // A refused bootstrap is a stale key, and `refused` is already
                // renewing it; saying the host cannot hold a conversation
                // would be wrong for the few hundred milliseconds that takes.
                if (error && error.status === 401) {
                    this.error = "";
                    this.announce();
                    return;
                }
                this.error = "Conversation unavailable on this host version.";
                console.warn("Forge Assistant: could not start a conversation session",
                             error);
                this.announce();
            });
        return this._starting;
    };

    Store.prototype.connect = function () {
        if (this.sleeping) return Promise.resolve();
        return this.request("/subscribe", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({page_id: this.pageId}),
        }).then((found) => {
            this.feed = found.feed || "";
            this.generation = found.subscription_generation || "";
            this.cursor = found.stream_cursor || 0;
            // Resolved here, on the subscription, not when the stream ends: a
            // send waits for this so that the reply it asks for lands on a
            // feed that already exists.
            // Both at once: a long thread's snapshot takes a while, and the reply's words
            // waited for it (2027-01-02). The stream goes on from the subscription's cursor
            // whichever is here first.
            Promise.resolve(this.refresh()).catch(() => null);
            this.stream();
        }).catch((error) => {
            console.warn("Forge Assistant: could not open the conversation feed", error);
            this.dropped();
        });
    };

    // -- the stream -------------------------------------------------------- //

    Store.prototype.stream = function () {
        if (!this.feed || this.polling || this.sleeping) return Promise.resolve();
        const controller = typeof AbortController === "function" ? new AbortController()
            : null;
        this._abort = controller;
        const path = "/events?feed=" + encodeURIComponent(this.feed)
            + "&cursor=" + encodeURIComponent(String(this.cursor));
        // The deadline covers the opening only: once the first byte is here
        // the silence watchdog takes over, and a reply's own quiet stretches
        // are bridged by the server's heartbeat.
        return bounded((signal) => fetch(route(path), {
            credentials: "same-origin",
            headers: this.headers(),
            signal,
        }), OPEN_DEADLINE, "The conversation feed did not open in time.", controller)
        .then((response) => {
            if (!response.ok || !response.body) throw new Error("no stream");
            this.connected = true;
            this.everConnected = true;
            this.failures = 0;
            this.lastTraffic = Date.now();
            this.error = "";
            this.announce();
            return this.readStream(response.body.getReader());
        }).catch((error) => {
            // An abort of our own -- restream, letGo -- is not a failure. One
            // the open deadline caused is, and it says so.
            if (error && error.name === "AbortError" && !(error && error.timeout)) return;
            console.warn("Forge Assistant: the conversation feed closed", error);
            this.dropped();
        });
    };

    Store.prototype.readStream = function (reader) {
        const decoder = new TextDecoder();
        let buffer = "";
        const pump = () => reader.read().then(({done, value}) => {
            if (done) {
                this.dropped();
                return;
            }
            this.lastTraffic = Date.now();
            buffer += decoder.decode(value, {stream: true});
            let split = buffer.indexOf("\n\n");
            while (split >= 0) {
                this.frame(buffer.slice(0, split));
                buffer = buffer.slice(split + 2);
                split = buffer.indexOf("\n\n");
            }
            return pump();
        });
        return pump();
    };

    Store.prototype.frame = function (raw) {
        const lines = String(raw || "").split("\n");
        let data = "";
        lines.forEach((line) => {
            if (line.indexOf("data:") === 0) data += line.slice(5).trim();
        });
        if (!data) return;                 // a comment: a heartbeat, deliberately
        let event = null;
        try {
            event = JSON.parse(data);
        } catch (error) {
            return;
        }
        this.apply(event);
    };

    Store.prototype.dropped = function () {
        // A feed let go on purpose is not a failure, and nothing climbs the
        // ladder for it: the return opens a new one.
        if (this.sleeping) return;
        if (!this.needsFeed()) {
            // Nothing is coming, so a feed that ended is not a failure to
            // recover from: it stays closed.
            this.letGo();
            this.announce();
            return;
        }
        this.connected = false;
        this.failures += 1;
        this.announce();
        if (this.failures >= FAILURES_BEFORE_POLLING) {
            this.startPolling();
            return;
        }
        const wait = BACKOFF[Math.min(this.failures - 1, BACKOFF.length - 1)]
            + Math.floor(Math.random() * 400);
        window.clearTimeout(this._reconnect);
        this._reconnect = window.setTimeout(() => this.connect(), wait);
    };

    Store.prototype.startPolling = function () {
        if (this.polling) return;
        this.polling = true;
        this.announce();
        const tick = () => {
            if (!this.polling) return;
            const hidden = document.hidden;
            if (hidden) {
                this._pollTimer = window.setTimeout(tick, POLL_IDLE);
                return;
            }
            this.refresh().finally(() => {
                this._pollTimer = window.setTimeout(tick, POLL_ACTIVE);
            });
        };
        this._pollTimer = window.setTimeout(tick, POLL_ACTIVE);
        window.clearTimeout(this._retryStream);
        this._retryStream = window.setTimeout(() => {
            // Try the stream again, without giving up the fallback until one
            // actually opens. A page that stopped polling to try a stream that
            // fails again is a page that showed nothing for thirty seconds.
            this.polling = false;
            this.failures = 0;
            window.clearTimeout(this._pollTimer);
            this.connect();
        }, RETRY_STREAM_AFTER);
    };

    Store.prototype.silent = function (limit) {
        return !!(this.connected && this.lastTraffic
            && Date.now() - this.lastTraffic > (limit || SILENCE));
    };

    /** Tear the current stream down and go through the reconnect ladder.
     *
     * The abort is what makes this different from `dropped` on its own: a
     * stream that died without closing is a `reader.read()` that will never
     * settle, and nothing short of aborting the fetch lets go of it. The
     * AbortError that follows is swallowed by `stream`, so the drop is counted
     * once, here.
     */
    Store.prototype.restream = function () {
        this.connected = false;
        if (this._abort) {
            try {
                this._abort.abort();
            } catch (error) { /* already gone */ }
            this._abort = null;
        }
        this.dropped();
    };

    // One timer, every fifteen seconds, doing one subtraction. It re-arms
    // itself for the life of the page; `dispose` is what stops it.
    Store.prototype.watch = function () {
        window.clearTimeout(this._watchdog);
        this._watchdog = window.setTimeout(() => {
            if (this.silent()) this.restream();
            this.watch();
        }, WATCHDOG);
    };

    /** The process behind this page is a different one now.
     *
     * Nothing the page holds about the old one means anything to the new one
     * -- not the feed, not the cursor, not an operation id -- and the old
     * answer to that was a sentence: "Reload the page to carry on". This is
     * the reload without the page: the session is started again from the
     * bootstrap. Drafts survive it, because they were never the server's.
     *
     * A send that was in flight is *not* retried. The old process may have
     * written it before it went, and a retry into a registry that has never
     * heard of it is how one message becomes two. Its text is still in the
     * draft, because a draft is only cleared by an acknowledged send, and the
     * conversation as it comes back shows whether it arrived.
     */
    Store.prototype.restarted = function () {
        if (this._restarting) return this._starting || Promise.resolve();
        this._restarting = true;
        window.clearTimeout(this._reconnect);
        window.clearTimeout(this._pollTimer);
        window.clearTimeout(this._retryStream);
        if (this._abort) {
            try {
                this._abort.abort();
            } catch (error) { /* already gone */ }
            this._abort = null;
        }
        this.serverEpoch = "";
        this.feed = "";
        this.generation = "";
        this.cursor = 0;
        this.connected = false;
        this.polling = false;
        this.failures = 0;
        this.operations.clear();
        this._pending = null;
        this.error = "";
        this._starting = null;
        this.announce();
        return this.start().finally(() => {
            this._restarting = false;
        });
    };

    // -- the reducer ------------------------------------------------------- //

    Store.prototype.apply = function (event) {
        if (!event || event.protocol_version !== PROTOCOL_VERSION) return false;
        if (this.serverEpoch && event.server_epoch !== this.serverEpoch) {
            // The process restarted. Nothing this page holds means anything to
            // it -- not cursors, not operation ids -- so none of it is
            // reconciled: the session is started again. See `restarted`.
            this.restarted();
            return false;
        }
        const cursor = Number(event.stream_cursor || 0);
        if (cursor && cursor <= this.cursor) return false;   // duplicate or older
        if (cursor && this.cursor && cursor > this.cursor + 1) {
            // A gap: something was trimmed out of the ring before this page
            // read it. Nothing is guessed -- the whole conversation is asked
            // for again.
            this.cursor = cursor;
            this.refresh();
            return true;
        }
        if (cursor) this.cursor = cursor;
        this.lastTraffic = Date.now();

        const where = event.conversation || {};
        const key = conversationKey(where.character, where.thread_id);
        const mine = key === conversationKey(this.selection.character,
                                             this.selection.thread);

        switch (event.kind) {
        case "mode_changed":
            this.mode = (event.payload && event.payload.mode) || "";
            break;
        case "character_changed":
            // The tab moved to another conversation. Following it is the whole
            // point of being a second window onto the same work -- a panel that
            // stayed on the thread it was seeded with would be a panel showing
            // a different conversation from the one behind it, with nothing on
            // screen to say so.
            this.noteTab(event.payload || {});
            this.follow(event.payload || {});
            break;
        case "reply_patch":
            this.patch(event, key, mine);
            break;
        case "operation_accepted":
        case "operation_phase":
            this.phase(event, key);
            break;
        case "operation_terminal":
            this.phase(event, key, true);
            if (!mine || !this.atBottom) this.mark(key);
            if (mine) this.refresh();
            break;
        case "result_conflict":
            this.phase(event, key, true);
            if (mine) this.refresh();
            break;
        case "thread_deleted":
            this.snapshots.delete(key);
            if (mine) this.error = "This conversation was deleted.";
            break;
        case "speech_state":
            this.speech = {
                playing: !!(event.payload && event.payload.playing),
                owner: (event.payload && event.payload.owner) || "",
                operation: event.operation_id || "",
            };
            break;
        case "conversation_changed":
        case "thread_created":
        case "capabilities_changed":
            if (mine) this.refresh();
            else this.snapshots.delete(key);
            break;
        case "reset_required":
            this.refresh();
            break;
        case "cache_update": {
            // Published before the reply's own end, so the feed is still open
            // for it, and held open by it until the update says it is done.
            // While it reads, how far it has got (mc_llm_reading) and the line
            // that says so, twice a second at most.
            const shown = this.snapshots.get(key);
            if (shown && shown.conversation) {
                const payload = event.payload || {};
                shown.conversation.cache_update = !!payload.updating;
                // The next message read ahead, notes and all (mc_llm_next_turn): the
                // status line's Ready until a message is sent.
                shown.conversation.ready_ahead = !payload.updating && !!payload.ready;
                const reading = readingOf(payload.progress);
                if (!payload.updating) {
                    shown.conversation.cache_reading = null;
                } else if (reading) {
                    shown.conversation.cache_reading = Object.assign(
                        reading, {line: String(payload.line || "")});
                } else if (payload.line) {
                    // A reading starting, and what it is for, before llama-server says
                    // how far (a re-roll's *Bringing the conversation back…*): the line
                    // alone, nothing of the last reading's bar.
                    shown.conversation.cache_reading = {line: String(payload.line)};
                }
                // Drawn while the model was loading, its counts estimated (the server's
                // mc_llm_tokens.for_view): drawn again once the reading is over, counted in
                // the model's own tokens.
                if (!payload.updating && mine && shown.context && shown.context.exact === false) {
                    this.refresh();
                }
            }
            break;
        }
        case "context": {
            // A compaction moving on, or ending: its progress on the meter and
            // the status line, and at its end the thread read again for its
            // new window.
            const shown = this.snapshots.get(key);
            const payload = event.payload || {};
            if (shown && shown.context) {
                shown.context.compacting = payload.compacting
                    || (payload.outcome ? {phase: payload.outcome, status: payload.message || ""}
                        : null);
            }
            if (payload.outcome && mine) this.refresh();
            break;
        }
        default:
            break;
        }
        this.announce();
        // A reply ending, its read-aloud stopping, or the cache update after
        // it ending, is the end of the boundary the feed was opened for.
        if (event.kind === "operation_terminal" || event.kind === "result_conflict"
            || event.kind === "speech_state" || event.kind === "cache_update"
            || event.kind === "context") {
            this.review();
        }
        return true;
    };

    Store.prototype.patch = function (event, key, mine) {
        const operation = this.operations.get(event.operation_id) || {
            id: event.operation_id, key, terminal: false, seq: -1,
        };
        const seq = Number(event.operation_seq || 0);
        if (seq && operation.seq && seq <= operation.seq) return;   // obsolete
        operation.seq = seq;
        // The words so far, which only grow: a patch that carries none, or no
        // place, leaves what was shown where it was.
        operation.text = (event.payload && event.payload.text) || operation.text || "";
        if (event.payload && event.payload.target_index !== undefined && event.payload.target_index !== null) {
            operation.targetIndex = event.payload.target_index;
        }
        if (event.payload && event.payload.target_kind) operation.targetKind = event.payload.target_kind;
        operation.phase = (event.payload && event.payload.phase) || "generating";
        operation.provisional = true;
        operation.since = operation.since || Date.now();
        operation.heard = operation.heard || Date.now();
        this.operations.set(event.operation_id, operation);
        if (!mine) this.mark(key, 0);    // a badge, never the other thread's view
    };

    Store.prototype.phase = function (event, key, terminal) {
        const operation = this.operations.get(event.operation_id) || {
            id: event.operation_id, key, seq: -1,
        };
        const seq = Number(event.operation_seq || 0);
        if (seq && operation.seq && seq < operation.seq) return;
        operation.seq = seq;
        operation.key = key;
        operation.phase = (event.payload && event.payload.phase) || operation.phase;
        operation.status = (event.payload && event.payload.status) || operation.status;
        // How far a reading the reply waits on has got (mc_llm_reading): it
        // goes with the status it was sent with, and any other phase clears it.
        operation.progress = readingOf(event.payload && event.payload.progress);
        operation.text = (event.payload && event.payload.text) || operation.text || "";
        operation.error = (event.payload && event.payload.error) || "";
        operation.terminal = !!terminal;
        operation.provisional = !terminal;
        operation.since = operation.since || Date.now();
        operation.heard = operation.heard || Date.now();
        // The revision it began at, and the one it ended at: past the first, its
        // reply was written, and is drawn until a snapshot that old arrives
        // (`writtenFor`). The server says it on the event itself, beside the payload
        // (mc_llm_conversation_feed.Event): read off the payload until 2026-12-25, it
        // was never there, and every reply left the screen as it ended.
        noteRevision(operation, event.conversation_revision, terminal);
        // When this page heard how it ended (`failureFor`).
        if (terminal) operation.ended = operation.ended || Date.now();
        this.operations.set(event.operation_id, operation);
        if (terminal && this._pending && this._pending.operationId === event.operation_id) {
            this._pending = null;
        }
        if (terminal) this.endedHere(event.operation_id, key);
    };

    Store.prototype.mark = function (key, by) {
        const count = this.unread.get(key) || 0;
        this.unread.set(key, count + (by === undefined ? 1 : by));
    };

    Store.prototype.clearUnread = function (key) {
        this.unread.delete(key || conversationKey(this.selection.character,
                                                  this.selection.thread));
        this.announce();
    };

    // -- snapshots --------------------------------------------------------- //

    Store.prototype.refresh = function () {
        return this.readThread(this.selection.character, this.selection.thread, this.selection.epoch);
    };

    /** One thread's snapshot asked for and kept: the selected one's with its `epoch`, or
     *  another's with none, which is drawn nowhere until it is selected (`moveTo`).
     *  `ahead`: read before anyone looks at it, after everything else the page asks for. */
    Store.prototype.readThread = function (character, thread, epoch, ahead) {
        if (!character || !thread) return Promise.resolve(null);
        const path = "/snapshot?character=" + encodeURIComponent(character)
            + "&thread=" + encodeURIComponent(thread)
            + "&selection_epoch=" + encodeURIComponent(epoch || "") + (ahead ? "&ahead=1" : "");
        // What the snapshot can know of is what had happened by the time it was
        // asked for, so that is the time it is kept with (`failureFor`).
        const asked = Date.now();
        // And which question it answers, in the order they were asked (`fresher`).
        this._asks += 1;
        const seq = this._asks;
        // Before the pictures waiting for one of the browser's few connections.
        return this.request(path, {priority: ahead ? "low" : "high"}).then((found) => {
            const key = conversationKey(character, thread);
            // An answer that lands after a newer one is older than what is drawn,
            // and an answer asked for before your message was accepted cannot
            // hold it: neither is drawn over what the page has seen, and neither
            // ends the reply that is being written (2026-12-10).
            if (!this.fresher(key, found, seq)) {
                this.review();
                return this.snapshots.get(key) || found;
            }
            // A thread that could not be read this once (a file held by
            // another program as it was written) is still the thread that was
            // shown: its words stay, and the line says why nothing is new.
            const shown = this.snapshots.get(key);
            if (found && found.error && !found.conversation && shown && shown.conversation
                && found.error.code !== "NOT_FOUND") {
                if (epoch === this.selection.epoch) {
                    this.error = String(found.error.message || "");
                    this.announce();
                }
                this.review();
                return shown;
            }
            // A late answer for a selection the reader has moved away from
            // updates the cache and nothing else. It must never redraw the
            // thread they are looking at now.
            this.remember(key, found, asked, seq);
            this.noteOperation(key, found, asked);
            if (epoch === this.selection.epoch) {
                this.error = (found.error && found.error.message) || "";
                this.announce();
            }
            this.review();
            return found;
        }).catch((error) => {
            console.warn("Forge Assistant: could not read the conversation", error);
            return null;
        });
    };

    /** Whether the answer to question `seq` about `key` is to be drawn: one
     *  asked after the shown one was asked, unless its revision is older than
     *  the shown one's and it was asked before that one landed (both were on
     *  their way, and this one read the file first); one asked earlier only
     *  when it read a newer revision. A revision older than the shown one,
     *  asked after it landed, is the file itself gone back, and is drawn. An
     *  answer asked before your message was accepted can still be drawn over an
     *  older one, which changes nothing on screen: your message is drawn after
     *  it (`sent`), and the reply it never saw is not ended by it (`noteOperation`). */
    Store.prototype.fresher = function (key, found, seq) {
        const revision = revisionOf(found);
        const shown = this.snapshots.get(key);
        const meta = shown && this.snapshotMeta.get(shown);
        if (!shown || !meta) return true;
        const shownRevision = revisionOf(shown);
        if (revision !== null && shownRevision !== null) {
            if (revision > shownRevision) return true;
            if (revision < shownRevision) return seq > meta.landed;
        }
        return seq > meta.seq;
    };

    Store.prototype.remember = function (key, snapshot, asked, seq) {
        this.snapshots.set(key, snapshot);
        this.askedAt.set(key, typeof asked === "number" ? asked : Date.now());
        if (snapshot && typeof snapshot === "object") {
            this.snapshotMeta.set(snapshot, {seq: typeof seq === "number" ? seq : this._asks,
                                             landed: this._asks});
        }
        // Your message is drawn from the thread itself once a snapshot holds it.
        const sent = this.sent.get(key);
        if (sent && snapshot && holdsSent(snapshot, sent)) this.sent.delete(key);
        this.order = this.order.filter((item) => item !== key);
        this.order.push(key);
        // A cache is allowed to forget a conversation. It is never allowed to
        // forget what somebody typed into one, so a thread with a draft is
        // skipped rather than evicted -- and skipped by *walking past it*
        // rather than by putting it back, which is the shape that spins for
        // ever the first time the oldest entry is one with a draft in it.
        let index = 0;
        while (this.order.length > MAX_CACHED_THREADS && index < this.order.length) {
            const oldest = this.order[index];
            if (this.drafts.has(oldest)) {
                index += 1;
                continue;
            }
            this.order.splice(index, 1);
            this.snapshots.delete(oldest);
        }
    };

    /** Where the tab is, noted; answers whether that is a move since the last
     *  note. The first note of a thread is a move too, so a page that starts
     *  after the tab has settled somewhere follows it there. */
    Store.prototype.noteTab = function (found) {
        const character = String((found && found.character) || "");
        const thread = String((found && found.thread_id) || "");
        const moved = !!thread && (character !== this.tabSelection.character
                                   || thread !== this.tabSelection.thread);
        this.tabSelection = {character, thread};
        return moved;
    };

    /** Where a move of LLM Studio's tab to `seed` takes this page:
     *  `{character, thread}`, or null when it takes it nowhere. The page's
     *  store goes where the tab went; Conversation+'s goes to the tab's
     *  character, never to a thread of the tab's (they are not its bank), and
     *  leaves which of its own to open to its room. */
    Store.prototype.moveFor = function (seed) {
        const character = String((seed && seed.character) || "");
        const thread = String((seed && seed.thread_id) || "");
        if (this.bank === "plus") {
            if (!character || character === this.selection.character) return null;
            return {character, thread: ""};
        }
        if (!thread) return null;
        if (character === this.selection.character && thread === this.selection.thread) return null;
        return {character, thread};
    };

    Store.prototype.follow = function (payload) {
        const move = this.moveFor(payload || {});
        if (!move) return Promise.resolve(null);
        return this.select(move.character, move.thread);
    };

    Store.prototype.select = function (character, thread) {
        this.choose(character, thread);
        return this.refresh();
    };

    /** The thread the page is on, shown as it is known. */
    Store.prototype.choose = function (character, thread) {
        this.flushDrafts();
        this.selection = {character: String(character || ""), thread: String(thread || ""),
                          epoch: uuid()};
        // Announces the change.
        this.clearUnread();
    };

    /** `select`, with the conversation never leaving the screen on the way (2026-12-25): a
     *  thread this page has not read shows `standIn` until it has -- a conversation as the
     *  caller knows it will be -- or, with none, is read first and moved to then, unless
     *  the reader has moved elsewhere meanwhile. */
    Store.prototype.moveTo = function (character, thread, standIn) {
        const key = conversationKey(String(character || ""), String(thread || ""));
        if (standIn && !this.snapshots.get(key)) this.standIn = {key, conversation: standIn};
        if (standIn || this.snapshots.get(key)) return this.select(character, thread);
        const from = this.selection.epoch;
        return this.readThread(String(character || ""), String(thread || ""), "").then((found) => {
            if (this.selection.epoch !== from) return found;
            const read = this.snapshots.get(key);
            if (!read || !read.conversation) return this.select(character, thread);
            // Just read: asked for once, not again as it is shown.
            this.choose(character, thread);
            this.error = "";
            this.review();
            return read;
        });
    };

    /** The branches a turn away from the thread on screen, nearest first, read before
     *  they are looked at -- one at a time, in the background, never while a reply is on
     *  its way or the page is out of sight -- so that a turn shows one at once
     *  (2026-12-29: "switching between sub threads ( from retries and send again ) is very
     *  slow"). Asked again, what is left of the last ones is dropped. */
    Store.prototype.readAhead = function (character, threads) {
        this._ahead = (threads || []).slice(0, AHEAD_MOST).map((thread) => ({
            character: String(character || ""), thread: String(thread || "")}));
        return this.readNextAhead();
    };

    Store.prototype.readNextAhead = function () {
        if (this._readingAhead) return this._readingAhead;
        const next = () => {
            if (!this.ready || this.asleep || !this.onScreen() || this.needsFeed() || this.waiting()) {
                this._ahead = [];
            }
            const one = (this._ahead || []).shift();
            if (!one) return Promise.resolve();
            const key = conversationKey(one.character, one.thread);
            const last = this.snapshots.has(key) ? this.askedAt.get(key) || 0 : 0;
            if (key === conversationKey(this.selection.character, this.selection.thread)
                || Date.now() - last < AHEAD_AGAIN) return next();
            return this.readThread(one.character, one.thread, "", true).then(next);
        };
        this._readingAhead = next().then(() => { this._readingAhead = null; });
        return this._readingAhead;
    };

    // -- drafts ------------------------------------------------------------ //

    Store.prototype.draft = function (key) {
        const wanted = key || conversationKey(this.selection.character,
                                              this.selection.thread);
        if (!this.drafts.has(wanted)) this.drafts.set(wanted, emptyDraft());
        return this.drafts.get(wanted);
    };

    Store.prototype.setDraftText = function (text, key) {
        const draft = this.draft(key);
        draft.text = String(text === undefined || text === null ? "" : text);
        draft.draftVersion += 1;
        this.scheduleDraftSave();
        this.announce();
        return draft;
    };

    /** The draft's first attachment, put in place of the one there: the one
     *  every caller before several pictures knew. Taken off (`null`), the next
     *  is the first now and the rest stay; a video set here goes alone. */
    Store.prototype.setAttachment = function (attachment, key) {
        const draft = this.draft(key);
        const rest = attachmentsOf(draft).slice(1);
        lay(draft, !attachment ? rest : [attachment].concat(attachment.kind === "video" ? [] : rest));
        this.announce();
        return draft;
    };

    /** One more for the next message, after the others. One that failed is
     *  nothing to keep, and gives way. A video takes the place of everything,
     *  and a picture the place of a video -- whoever adds one asks first. False,
     *  and nothing changed, past MOST_PICTURES. */
    Store.prototype.addAttachment = function (attachment, key) {
        const draft = this.draft(key);
        const kept = attachmentsOf(draft).filter((one) => one.state !== "failed");
        const alone = attachment.kind === "video" || kept.some((one) => one.kind === "video");
        if (!alone && kept.length >= MOST_PICTURES) return false;
        lay(draft, alone ? [attachment] : kept.concat([attachment]));
        this.announce();
        return true;
    };

    /** The attachment called `localId` put in place of itself -- an upload
     *  that finished, or failed. False when it is no longer there: taken off,
     *  or sent, while it was on its way. */
    Store.prototype.updateAttachment = function (localId, attachment, key) {
        const draft = this.draft(key);
        const now = attachmentsOf(draft);
        const at = now.findIndex((one) => one.localId === localId);
        if (at < 0) return false;
        now[at] = attachment;
        lay(draft, now);
        this.announce();
        return true;
    };

    /** The attachment called `localId` taken off, and only it: the first's
     *  place goes to the next. The one taken off, or null when it was not
     *  there. */
    Store.prototype.removeAttachment = function (localId, key) {
        const draft = this.draft(key);
        const held = attachmentsOf(draft);
        const gone = held.find((one) => one.localId === localId) || null;
        if (!gone) return null;
        lay(draft, held.filter((one) => one !== gone));
        this.announce();
        return gone;
    };

    /** Everything the next message carries taken off. What was there. */
    Store.prototype.clearAttachments = function (key) {
        const draft = this.draft(key);
        const gone = attachmentsOf(draft);
        lay(draft, []);
        this.announce();
        return gone;
    };

    Store.prototype.scheduleDraftSave = function () {
        window.clearTimeout(this._draftTimer);
        this._draftTimer = window.setTimeout(() => this.flushDrafts(), DRAFT_DEBOUNCE);
    };

    Store.prototype.flushDrafts = function () {
        window.clearTimeout(this._draftTimer);
        const out = {};
        this.drafts.forEach((draft, key) => {
            // Text only. An attachment is bytes, a transcript may be audio, and
            // neither belongs in storage a second page can read.
            if (draft.text) out[key] = draft.text;
        });
        this.storageAvailable = writeStorage(this.draftsName(), JSON.stringify(out));
    };

    /** Where this store keeps what was typed: Conversation+'s apart from the
     *  page's, so neither restores the other's drafts over its own. */
    Store.prototype.draftsName = function () {
        return this.bank === "plus" ? "plus-drafts:v5" : "drafts:v5";
    };

    Store.prototype._restoreDrafts = function () {
        const raw = readStorage(this.draftsName());
        if (!raw) return;
        try {
            const found = JSON.parse(raw);
            Object.keys(found || {}).forEach((key) => {
                this.drafts.set(key, emptyDraft(found[key]));
            });
        } catch (error) {
            // Malformed storage is ignored rather than cleared: it is somebody's
            // words, and a reader that cannot parse them should not delete them.
        }
    };

    // -- reading aloud ----------------------------------------------------- //
    //
    // One setting, Voice Chat's "Speak replies automatically", shared with the
    // tab. The flyout's switch used to be a button that started "off" whatever
    // that setting said, never asked, and changed it by pressing the tab's
    // checkbox from here -- so a first press often turned on something that
    // was already on, and replies went on being synthesised while the switch
    // said otherwise. Now the server says what it is (the bootstrap), and the
    // server is what is told (`setReadAloud`).

    /** Take the setting from a bootstrap, when it carries one. */
    Store.prototype.noteReadAloud = function (found) {
        if (found && typeof found.read_aloud === "boolean") {
            this.readAloud = found.read_aloud;
        }
    };

    /** Turn reading aloud on or off. Resolves with what the server stored.
     *
     * Drawn at once, because a switch that waits for a round trip before it
     * moves reads as a switch that did not hear the press -- and put back if
     * the server refuses, because a switch left showing a state the server
     * does not hold is the defect this replaces.
     */
    Store.prototype.setReadAloud = function (on) {
        const before = this.readAloud;
        this.readAloud = !!on;
        this.announce();
        return this.request("/read-aloud", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({read_aloud: !!on}),
        }).then((found) => {
            this.noteReadAloud(found);
            this.announce();
            return this.readAloud;
        }).catch((error) => {
            this.readAloud = before;
            this.announce();
            throw error;
        });
    };

    /** Say, on a command that asks for a reply, whether it may be spoken.
     *
     * Off is `voice: false`, and the server then starts no speech for that
     * reply at all -- no voice engine warmed, nothing synthesised -- whatever
     * the shared setting says. That is what makes the switch mean off even if
     * writing the setting failed.
     *
     * Written once per envelope and never rewritten: a retry sends the same
     * envelope, and a payload that changed between two sends of one operation
     * id is refused by the server as a different request.
     */
    Store.prototype.stampVoice = function (envelope) {
        const payload = envelope.payload || (envelope.payload = {});
        if (Object.prototype.hasOwnProperty.call(payload, "voice")) return;
        payload.voice = this.readAloud !== false;
    };

    // -- commands ---------------------------------------------------------- //

    Store.prototype.expected = function () {
        const conversation = this.snapshot().conversation;
        const revision = conversation && conversation.conversation
            && conversation.conversation.revision;
        if (revision === undefined || revision === null) return null;
        if (typeof revision === "number") return {kind: "revision", value: revision};
        return {kind: "legacy", fingerprint: String(revision)};
    };

    Store.prototype.envelope = function (action, extra) {
        return Object.assign({
            protocol_version: PROTOCOL_VERSION,
            server_epoch: this.serverEpoch,
            operation_id: uuid(),
            issued_at: new Date().toISOString(),
            page_id: this.pageId,
            conversation: {character: this.selection.character,
                           thread_id: this.selection.thread},
            expected_revision: this.expected(),
            selection_epoch: this.selection.epoch,
            payload: {},
        }, extra || {}, {action});
    };

    Store.prototype.send = function (envelope) {
        // A reply is being asked for: no feed opens for it. The command is
        // sent, and the operation it accepts is asked after until its first
        // word, which is when the feed opens. See `review`.
        const generating = !!envelope && GENERATING.indexOf(envelope.action) >= 0;
        if (generating) this.stampVoice(envelope);
        if (generating) this._expecting += 1;
        const settle = () => {
            if (!generating) return;
            this._expecting = Math.max(0, this._expecting - 1);
            this.review();
        };
        return this.request("/commands", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(envelope),
        }).then((outcome) => {
            this.after(outcome);
            if (generating) this.speak(outcome);
            settle();
            return outcome;
        }).catch((error) => {
            settle();
            if (error && error.body) {
                this.after(error.body);
                return error.body;
            }
            // The response was lost, not refused. The envelope is kept so the
            // same id can be retried, and the page asks what happened rather
            // than guessing -- guessing is how one message becomes two.
            return {ok: false, lost: true, envelope,
                    error: {code: "UNKNOWN",
                            message: "Checking whether your message was sent…",
                            retryable: true}};
        });
    };

    /** Hand a reply's speech turn to the page's one speaker, Voice Chat.
     *
     * The server makes a speech turn for every reply this panel asks for while
     * read-aloud is on, and starts synthesising it at once; the page that asked
     * has to open its audio stream, or the server drops it after thirty seconds
     * (`mc_voice_turn.CLIENT_WAIT`). LLM Studio's tab is handed the turn in its
     * reply's first frame; nothing handed it to this panel, so every reply sent
     * from here went unspoken -- "the voice chat TTS stops working and does not
     * recover" (2026-11-09) was the user chatting here, beside an image tab. The
     * answer to the command carries it (`speech_turn_id`), and this passes it on.
     * An answer to a command sent again after a lost one carries the same turn,
     * and is passed on too: it is the first this page has heard of it, and
     * Voice Chat follows a turn once however often it is handed over. A page
     * without Voice Chat's facade has nothing to play it with.
     */
    Store.prototype.speak = function (outcome) {
        const turn = outcome && outcome.ok && outcome.speech_turn_id;
        if (!turn) return false;
        const speech = NS.speech;
        if (!speech || typeof speech.followTurn !== "function") return false;
        this.hearSpeaker(speech);
        try {
            return !!speech.followTurn(String(turn));
        } catch (error) {
            return false;
        }
    };

    /** Whether the page's speaker is reading something aloud, from Voice Chat.
     * A reply is read for as long again after its last word is written, and the
     * panel's Stop has to be there for all of it. Heard from the first reply
     * this panel hands over, because Voice Chat's script loads after this one.
     */
    Store.prototype.hearSpeaker = function (speech) {
        if (this._speaker || typeof speech.subscribeSpeech !== "function") return;
        try {
            this._speaker = speech.subscribeSpeech((found) => {
                const playing = !!(found && found.playing);
                if (this.speaking === playing) return;
                this.speaking = playing;
                this.announce();
            });
        } catch (error) {
            this._speaker = null;
        }
    };

    Store.prototype.after = function (outcome) {
        if (!outcome || !outcome.ok) {
            this.announce();
            return;
        }
        const where = outcome.resulting_conversation || {};
        const key = conversationKey(where.character, where.thread_id);
        if (outcome.operation_id && outcome.phase && outcome.phase !== "completed") {
            this.operations.set(outcome.operation_id, {
                id: outcome.operation_id, key, phase: outcome.phase, seq: 0,
                status: "", text: "", terminal: false, provisional: true,
                targetIndex: outcome.target && outcome.target.index,
                targetKind: (outcome.target && outcome.target.kind) || "",
                since: Date.now(), heard: Date.now(),
                start: typeof outcome.revision === "number" ? outcome.revision : undefined,
            });
            // Followed until it ends, when the thread is said to have moved
            // again: the reply written into it, or none (`endedHere`).
            this._mine.add(String(outcome.operation_id));
        }
        // Accepted: the thread holds it now -- your message, an edit, a
        // delete -- and whoever follows the thread is told (`threadMoved`).
        this.threadMoved(key);
        this.refresh();
    };

    /** Follow the threads this page writes to: `listener(thread, character)`
     *  once a command of this page's is accepted, and again once a reply it
     *  asked for has ended. LLM Studio's tab is the one listening, through the
     *  shell, because it hears nothing on its own and nothing is held open to
     *  tell it (2026-12-08: "I expect to see content reflected in both LLM
     *  studio, flyout, and the super focus mode to be in sync. I don't want
     *  live connection though"). Returns the unsubscribe. */
    Store.prototype.onThreadMoved = function (listener) {
        if (typeof listener !== "function") return () => false;
        this.threadListeners.add(listener);
        return () => this.threadListeners.delete(listener);
    };

    /** Tell whoever follows threads that `key`'s thread moved. A listener that
     *  throws is said on the console and never stops the others. */
    Store.prototype.threadMoved = function (key) {
        const parts = String(key || "").split("\u0000");
        const character = parts[0] || "";
        const thread = parts.slice(1).join("\u0000");
        if (!thread) return;
        this.threadListeners.forEach((listener) => {
            try {
                listener(thread, character);
            } catch (error) {
                console.warn("Forge Assistant: a thread's follower failed", error);
            }
        });
    };

    /** An operation this page sent has been heard to end, however it was heard:
     *  the feed, an answer to a question about it, a snapshot that no longer
     *  holds it running, or a server with no record of it. Its thread moved --
     *  a reply written, or a failure leaving your message with no answer -- and
     *  is said to have once. Anyone else's ending says nothing here: LLM
     *  Studio's own follower draws its own replies. */
    Store.prototype.endedHere = function (id, key) {
        if (!id || !this._mine.delete(String(id))) return;
        this.threadMoved(key);
    };

    /** `@NAME.update`: each macro `names` names saved with the LoRAs of its last run
     *  in this thread (mc_plus_api.lora_save), one after another, and nothing sent to
     *  the model. Answers `{ok, said, kind}` -- the status line's words, a line a
     *  macro -- or `{ok: false, unknown: true}` when no name is a macro at all, which
     *  is then sent as words. Never rejects. */
    Store.prototype.saveUpdates = function (names, key) {
        const parts = String(key || conversationKey(this.selection.character, this.selection.thread))
            .split("\u0000");
        const character = parts[0] || "";
        const thread = parts.slice(1).join("\u0000");
        const said = [];
        let unknown = 0;
        let refused = 0;
        let chain = Promise.resolve();
        (names || []).forEach((name) => {
            chain = chain.then(() => this.request("/plus/loras/save", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({character, thread, name}),
            }).then((answer) => {
                said.push(String((answer && answer.said) || ("@" + name + " was saved.")));
            }, (error) => {
                if (error && error.code === "unknown_macro") {
                    unknown += 1;
                    return;
                }
                refused += 1;
                said.push((error && error.message) || ("@" + name + " could not be saved."));
            }));
        });
        return chain.then(() => {
            if (unknown && unknown === (names || []).length) return {ok: false, unknown: true};
            if (unknown) said.push("The rest of what you typed names no macro.");
            return {ok: !refused, said: said.join(" "), kind: refused ? "warn" : "info"};
        });
    };

    /** A message of `.new`, `@NAME.update` and `@forge.lora` alone, saved by the server
     *  (mc_plus_api.save_message) with the uploads it carries -- an
     *  `@object.info.attach.NAME.new` may name one -- and sent nowhere. Answers `{ok,
     *  said, kind, used}`, `used` the uploads it read; or `{ok: false, unknown: true}` when
     *  it saves nothing, which is then sent as words. Never rejects. */
    Store.prototype.saveMessage = function (draft, key) {
        const parts = String(key || conversationKey(this.selection.character, this.selection.thread))
            .split("\u0000");
        const tokens = attachmentsOf(draft).filter((one) => one.state === "ready" && one.token)
            .map((one) => one.token);
        // The same message sent again after a name was found taken replaces that macro.
        const asked = [parts.join("\u0000"), String(draft.text || ""), tokens.join()].join("\u0000");
        const replace = this.replaceAsked === asked;
        this.replaceAsked = "";
        return this.request("/plus/save", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(Object.assign({character: parts[0] || "", thread: parts.slice(1).join("\u0000"),
                                                text: String(draft.text || ""), tokens},
                                               replace ? {replace: true} : {})),
        }).then((answer) => ({ok: true, kind: "info", used: (answer && answer.used) || [],
                              said: String((answer && answer.said) || "Saved.")}),
        (error) => {
            if (error && error.code === "unknown_macro") return {ok: false, unknown: true};
            if (error && error.code === "taken") this.replaceAsked = asked;
            return {ok: false, kind: "warn", used: [],
                    said: (error && error.message) || "That macro could not be saved."};
        });
    };

    /** What the next message of `key` does when it saves and sends nothing:
     *  `@NAME.update` alone saved here (`saveUpdates`), one with `.new` or `@forge.lora`
     *  in it by the server at once (`saveMessage`); its words taken out of the draft once
     *  everything is saved, with the uploads it read -- left there, to be put right, when
     *  something was refused. Answers null for any other message, which is sent; and for
     *  one whose names are no macro's, which is sent as words. */
    Store.prototype.submitUpdates = function (key) {
        const at = key || conversationKey(this.selection.character, this.selection.thread);
        const draft = this.draft(at);
        const plan = onlySaves(draft.text);
        if (!plan) return Promise.resolve(null);
        const version = draft.draftVersion;
        const saving = !plan.news.length && !plan.loras
            ? this.saveUpdates(plan.updates, at) : this.saveMessage(draft, at);
        return saving.then((outcome) => {
            if (outcome.unknown) return null;
            const current = this.draft(at);
            // Only if nothing newer was typed while it was saved.
            if (outcome.ok && current.draftVersion === version) {
                current.text = "";
                current.draftVersion += 1;
                // A picture whose settings became a macro goes with no message after it.
                const used = outcome.used || [];
                if (used.length) {
                    lay(current, attachmentsOf(current).filter((one) => used.indexOf(one.token) === -1));
                }
                this.scheduleDraftSave();
            }
            this.announce();
            return Object.assign({saved: true}, outcome);
        });
    };

    // The one submission that has to be idempotent under a shaking hand: Send.
    // The id is latched with the text, so a second click, a second Enter, and a
    // retry after a lost response are all the same request.
    Store.prototype.submit = function (extra) {
        const key = conversationKey(this.selection.character, this.selection.thread);
        const draft = this.draft(key);
        if (this._pending && !this._pending.settled) {
            return Promise.resolve({ok: true, duplicate: true,
                                    operation_id: this._pending.operationId});
        }
        const envelope = this.envelope("send", extra);
        envelope.payload = Object.assign({text: draft.text}, envelope.payload || {},
                                         (extra && extra.payload) || {});
        // What goes with it: an uploaded picture or clip by its token, and one of the
        // thread's own, attached by a hold on it (forge_assistant_plus.js), by its
        // number, the server sending its own copy. One of a kind goes in the shape a
        // message always sent it, and several as a list (mc_llm_conversation_ops).
        const ready = attachmentsOf(draft).filter((one) => one.state === "ready");
        const uploads = ready.filter((one) => one.token);
        const held = ready.filter((one) => !one.token);
        if (uploads.length === 1) envelope.payload.attachment_token = uploads[0].token;
        else if (uploads.length > 1) envelope.payload.attachment_tokens = uploads.map((one) => one.token);
        // One of another thread's, held in the Gallery, names that thread: the server
        // attaches its own kept file, never a second upload of it.
        const numbers = held.map((one) => Object.assign(
            {kind: one.ref.kind === "video" ? "video" : "image", number: Number(one.ref.number)},
            one.ref.thread ? {thread: String(one.ref.thread)} : {}));
        if (numbers.length === 1) envelope.payload.media = numbers[0];
        else if (numbers.length > 1) envelope.payload.media = numbers;
        const latched = {operationId: envelope.operation_id, key,
                         draftVersion: draft.draftVersion, envelope, settled: false};
        this._pending = latched;
        // What the composer showed, kept on screen once Send is accepted (`keepSent`),
        // in the order the server puts them on the message: uploads, then holds.
        const said = String(envelope.payload.text || "").trim();
        const pictures = uploads.concat(held).map(previewOf);
        return this.send(envelope).then((outcome) => {
            latched.settled = !!(outcome && (outcome.ok || !outcome.lost));
            if (outcome && outcome.ok) {
                this.keepSent(key, outcome, said, pictures);
                const current = this.draft(key);
                // What was sent is taken off, and nothing else: a picture added while
                // this was in flight goes with the next message. Their pictures are
                // not let go of -- your message is drawn with them until the thread
                // holds it.
                const sent = new Set(ready);
                const kept = attachmentsOf(current).filter((one) => !sent.has(one));
                current.attachment = kept[0] || null;
                current.more = kept.slice(1);
                // Only if nothing newer was typed while this was in flight.
                if (current.draftVersion === latched.draftVersion) {
                    current.text = "";
                    current.draftVersion += 1;
                    this.scheduleDraftSave();
                }
                this._pending = null;
            }
            this.announce();
            return outcome;
        });
    };

    /** Your message, accepted: drawn after the thread (`drawnConversation`)
     *  until a snapshot holds it. Only a message added at the thread's end (an
     *  append); the message's place is the reply's less one, and the revision
     *  the send was accepted at is what a snapshot holding it is at least.
     *  `pictures` is what the composer showed of what went with it, one address
     *  or a list of them. */
    Store.prototype.keepSent = function (key, outcome, text, pictures) {
        const target = outcome && outcome.target;
        if (!target || typeof target.index !== "number" || (target.kind && target.kind !== "append")) return;
        const index = target.index - 1;
        const shownWith = [].concat(pictures).filter(Boolean);
        if (index < 0 || (!text && !shownWith.length)) return;
        const revision = typeof outcome.revision === "number" && isFinite(outcome.revision) ? outcome.revision : 0;
        const sent = {index, revision, text: String(text || ""), pictures: shownWith, at: Date.now()};
        const shown = this.snapshots.get(key);
        if (shown && holdsSent(shown, sent)) return;
        this.sent.set(key, sent);
    };

    Store.prototype.retryPending = function () {
        if (!this._pending) return Promise.resolve(null);
        // The SAME envelope, and therefore the same operation id. A new id here
        // would be a second message.
        return this.send(this._pending.envelope);
    };

    Store.prototype.checkPending = function () {
        if (!this._pending) return Promise.resolve(null);
        return this.request("/operations/" + encodeURIComponent(this._pending.operationId))
            .catch(() => null);
    };

    /** Start a fresh thread with a character, and move this page onto it.
     *
     * The service's own create_thread -- the one the tab's New thread sends --
     * so the thread is made, named and greeted exactly as it is from there.
     * Nothing is compared, because there is nothing yet to compare against.
     * This page moves to the new thread; the tab stays where it is, the same
     * way a thread chosen here does not move the tab. `options.plus` makes it
     * one of Conversation+'s threads.
     */
    Store.prototype.createThread = function (character, options) {
        const who = String(character || this.selection.character || "");
        if (!who) {
            return Promise.resolve({ok: false,
                                    error: {message: "Choose a conversation first."}});
        }
        const envelope = this.envelope("create_thread", {
            conversation: {character: who, thread_id: ""},
            expected_revision: null,
        });
        // A thread started in Conversation+'s room is one of its threads from
        // the start (mc_llm_conversation_service._create_thread).
        envelope.payload = options && options.plus === true ? {plus: true} : {};
        return this.send(envelope).then((outcome) => {
            const made = outcome && outcome.ok && outcome.resulting_conversation;
            if (!made || !made.thread_id) return outcome;
            return this.select(made.character || who, made.thread_id).then(() => outcome);
        });
    };

    /** A character's system prompt, as the full-page editor opens on it:
     *  `{character, text, source, default}`, where `source` is "override" or
     *  "default". Not a command -- nothing in the conversation changes, so
     *  there is no revision to compare and no operation id to latch. */
    Store.prototype.systemPrompt = function (character) {
        return this.request("/system-prompt?character="
                            + encodeURIComponent(String(character || "")));
    };

    /** Apply an override (`{text}`) or restore the default (`{restore: true}`).
     *  Answers with the same view as `systemPrompt`, plus the sentence saying
     *  what happened. */
    Store.prototype.saveSystemPrompt = function (character, change) {
        return this.request("/system-prompt", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(Object.assign({}, change || {},
                                               {character: String(character || "")})),
        });
    };

    // -- the thread's emotion ---------------------------------------------- //

    /** Choose the open thread's emotion: a line from the list, or "" for Off.
     *  A setting kept beside the thread, not a change to it, so nothing is
     *  compared and the thread's revision does not move. */
    Store.prototype.setEmotion = function (line) {
        const envelope = this.envelope("set_emotion", {expected_revision: null});
        envelope.payload = {emotion: String(line || "")};
        return this.send(envelope);
    };

    /** How every thread's emotion steers: "system" (the end of the thread's
     *  system prompt) or "prefill" (the start of the reply). Named against the
     *  open thread, which the server reads again when its front changed. */
    Store.prototype.setEmotionMode = function (mode) {
        const envelope = this.envelope("set_emotion_mode", {expected_revision: null});
        envelope.payload = {emotion_mode: String(mode || "")};
        return this.send(envelope);
    };

    /** The words the open thread's next reply starts with, or "" for none:
     *  kept beside the thread as the emotion is, so no revision is asked. */
    Store.prototype.setStartWith = function (text) {
        const envelope = this.envelope("set_start_with", {expected_revision: null});
        envelope.payload = {start_with: String(text || "")};
        return this.send(envelope);
    };

    /** The open thread's context window (the server's mc_llm_window): keep the
     *  latest `keep` tokens of messages and leave the older ones out. Kept
     *  beside the thread, so no revision is asked. */
    Store.prototype.setWindow = function (keep) {
        const envelope = this.envelope("set_window", {expected_revision: null});
        envelope.payload = {keep_tokens: Math.max(Math.round(Number(keep) || 0), 0)};
        return this.send(envelope);
    };

    /** Have the model summarize what goes before the latest `keep` tokens, in
     *  about `length` (mc_llm_compact). Answers at once; the feed carries the
     *  progress. */
    Store.prototype.compact = function (keep, length) {
        const envelope = this.envelope("compact", {expected_revision: null});
        envelope.payload = {keep_tokens: Math.max(Math.round(Number(keep) || 0), 0),
                            summary_tokens: Math.max(Math.round(Number(length) || 0), 0)};
        return this.send(envelope).then((outcome) => {
            if (outcome && outcome.ok) this.review();
            return outcome;
        });
    };

    /** Which of the open thread's pictures the model sees (the server's
     *  mc_llm_window): `pictures`, "message", "last" or "every", and `sight`, "now" to put
     *  every picture so far out of view or "all" to bring them back -- only
     *  what is given. Kept beside the thread, so no revision is asked. */
    Store.prototype.setPictures = function (values) {
        const given = values || {};
        const envelope = this.envelope("set_pictures", {expected_revision: null});
        const payload = {};
        if (given.pictures === "message" || given.pictures === "last"
                || given.pictures === "every") {
            payload.pictures = given.pictures;
        }
        if (given.sight === "now" || given.sight === "all") payload.sight = given.sight;
        envelope.payload = payload;
        return this.send(envelope);
    };

    /** No summary, and the newest messages that fit again. */
    Store.prototype.clearWindow = function () {
        return this.send(this.envelope("clear_window", {expected_revision: null}));
    };

    /** Stop the open thread's compaction. */
    Store.prototype.cancelCompact = function () {
        return this.send(this.envelope("cancel_compact", {expected_revision: null}));
    };

    /** The open thread's injected words (the server's mc_llm_injection): its
     *  list, and whether its replies weigh the odds of them and its system
     *  prompt tells the model them -- only what is given. Kept beside the
     *  thread, so no revision is asked. */
    Store.prototype.setInjection = function (values) {
        const given = values || {};
        const envelope = this.envelope("set_injection", {expected_revision: null});
        const payload = {};
        if (typeof given.words === "string") payload.words = given.words;
        if (typeof given.odds === "boolean") payload.odds = given.odds;
        if (typeof given.prompt === "boolean") payload.prompt = given.prompt;
        envelope.payload = payload;
        return this.send(envelope);
    };

    /** The language model's control vector (mc_llm_control_vector): a file's
     *  name, or "" for none, with its strength. The model's, not the thread's;
     *  named against the open thread, which asks for no revision. */
    Store.prototype.setControlVector = function (vector, strength) {
        const envelope = this.envelope("set_control_vector", {expected_revision: null});
        const payload = {vector: String(vector || "")};
        const number = Number(strength);
        if (strength !== undefined && strength !== null && isFinite(number)) {
            payload.strength = number;
        }
        envelope.payload = payload;
        return this.send(envelope);
    };

    /** Whether the open thread is being compacted: from the snapshot, and from
     *  the feed's `context` events while it lasts. */
    Store.prototype.compacting = function () {
        const key = conversationKey(this.selection.character, this.selection.thread);
        const shown = this.snapshots.get(key);
        const progress = shown && shown.context && shown.context.compacting;
        return !!(progress && COMPACTING.indexOf(progress.phase) >= 0);
    };

    /** Add a line to the shared list (`{add: line}`) or delete one
     *  (`{remove: line}`). Answers with the list as it now is. */
    Store.prototype.changeEmotions = function (change) {
        return this.request("/emotions", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify(change || {}),
        });
    };

    /** Whether the open thread is being read again: the cache update after
     *  a change of emotion or a reply started from your words. From the snapshot, and
     *  from the feed's `cache_update` while it lasts. */
    Store.prototype.updatingCache = function () {
        const key = conversationKey(this.selection.character, this.selection.thread);
        const shown = this.snapshots.get(key);
        return !!(shown && shown.conversation && shown.conversation.cache_update);
    };

    /** Whether the open thread's next message has been read ahead -- the notes it
     *  carries in the cache already -- and nothing has been sent since: from the
     *  snapshot's `ready_ahead` and the feed's last `cache_update`. */
    Store.prototype.readyAhead = function () {
        if (this.updatingCache()) return false;
        const key = conversationKey(this.selection.character, this.selection.thread);
        const shown = this.snapshots.get(key);
        return !!(shown && shown.conversation && shown.conversation.ready_ahead);
    };

    /** How far the open thread's cache update has read it, and the line that
     *  says so -- `{share, read, of, left, line}` -- or null before
     *  llama-server has said, and whenever no update is going. */
    Store.prototype.cacheReading = function () {
        if (!this.updatingCache()) return null;
        const key = conversationKey(this.selection.character, this.selection.thread);
        const shown = this.snapshots.get(key);
        const raw = shown && shown.conversation && shown.conversation.cache_reading;
        const line = raw && typeof raw === "object" ? String(raw.line || "") : "";
        const found = readingOf(raw);
        // Before llama-server has said how far, the line alone: what the reading is
        // for (the cache update after a re-roll), with no bar.
        if (!found) return line ? {line} : null;
        found.line = line;
        return found;
    };

    Store.prototype.stop = function (operationId) {
        const envelope = this.envelope("stop", {expected_revision: null});
        envelope.payload = {operation_id: operationId};
        return this.send(envelope);
    };

    Store.prototype.upload = function (file) {
        const form = new FormData();
        form.append("file", file, file.name || "pasted-image");
        return bounded((signal) => fetch(route("/attachments"), {
            method: "POST", credentials: "same-origin",
            headers: this.headers(), body: form, signal,
        }), UPLOAD_DEADLINE, "The picture did not upload in time.")
        .then((response) => response.json().then((body) => {
            if (!response.ok) throw Object.assign(new Error(body.reason
                || "That picture could not be used."), {body});
            return body;
        }));
    };

    // -- pictures in messages ----------------------------------------------- //
    //
    // A message's picture is served by ticket from a route behind the same
    // capability as every other route here, and the capability travels in a
    // header -- which an <img> cannot send. So the address was never loadable
    // as an image source: every picture in the flyout failed, and the browser
    // drew the <img>'s alternative text, the file's name, above a caption that
    // was the file's name as well. The picture is fetched with the header and
    // shown from a blob URL instead, once per picture per page.

    // How many pictures are kept, newest-used last. Past it the oldest blob URL
    // is let go; a bubble drawn again after that simply fetches it again.
    const PICTURES_KEPT = 48;
    // How long a URL let go waits before it is looked for on the page.
    const PICTURES_LET_GO_MS = 30000;

    /** Every blob URL a picture, video or source on the page shows, or null when the
     *  page cannot be read. */
    function shownSources() {
        if (typeof document === "undefined" || !document || typeof document.querySelectorAll !== "function") {
            return null;
        }
        const found = new Set();
        const seen = new Set();
        const walk = (root) => {
            if (!root || seen.has(root) || typeof root.querySelectorAll !== "function") return;
            seen.add(root);
            let all;
            try {
                all = root.querySelectorAll("*");
            } catch (error) {
                return;
            }
            Array.prototype.forEach.call(all, (node) => {
                const tag = String(node.tagName || "").toUpperCase();
                if (tag === "IMG" || tag === "VIDEO" || tag === "SOURCE") {
                    const src = node.currentSrc || node.src || "";
                    if (src) found.add(src);
                    const attribute = typeof node.getAttribute === "function" ? node.getAttribute("src") : "";
                    if (attribute) found.add(attribute);
                }
                if (node.shadowRoot) walk(node.shadowRoot);
                if (tag === "IFRAME") {
                    try {
                        walk(node.contentDocument);
                    } catch (error) { /* another origin's */ }
                }
            });
        };
        walk(document);
        return found;
    }

    // The pictures on their way, for the whole page: a browser opens six connections to one
    // server and holds the rest back in the order they were asked, so that one tapped waited
    // behind every picture of the thread it was in. A few at a time, the one asked for last
    // first -- what is in view (`whenNear` asks for the farthest first) -- and none while
    // one the reader waits for is coming.
    const PICTURES_AT_ONCE = 3;
    const line = [];                     // `{address, get, resolve, reject, soon, later}`
    const shares = new Map();            // address -> how much of it is here, 0 to 1; -1 unknown
    let coming = 0;
    let waitedFor = 0;
    let nextAsked = false;
    let videoNow = null;                 // `{key, control, store, asked}`
    // What has been asked for since nothing was: how much of it is here is a share of this.
    let batch = {asked: 0, done: 0, coming: new Set()};
    const lineHeard = new Set();

    function lineAsked(turn) {
        batch.asked += 1;
        batch.coming.add(turn);
        lineHeard.forEach((hear) => hear());
    }

    function lineDone(turn) {
        if (!batch.coming.delete(turn)) return;
        batch.done += 1;
        if (!batch.coming.size) batch = {asked: 0, done: 0, coming: new Set()};
        lineHeard.forEach((hear) => hear());
    }

    function begin(turn) {
        coming += 1;
        if (turn.soon) waitedFor += 1;
        const over = () => {
            coming -= 1;
            if (turn.soon) waitedFor -= 1;
            lineDone(turn);
            nextInLine();
        };
        let asked;
        try {
            asked = turn.get();
        } catch (error) {
            asked = Promise.reject(error);
        }
        asked.then((made) => {
            over();
            turn.resolve(made);
        }, (error) => {
            over();
            turn.reject(error);
        });
    }

    /** The next ones in line, once everything asked for in this moment is in it. */
    function nextInLine() {
        if (nextAsked) return;
        nextAsked = true;
        Promise.resolve().then(() => {
            nextAsked = false;
            while (line.length && !waitedFor && coming < PICTURES_AT_ONCE) begin(line.pop());
        });
    }

    /** `response`'s body as a blob, how much of it is here kept as it comes. */
    function bodyOf(response, address) {
        const headers = response.headers;
        const length = Number(headers && typeof headers.get === "function" && headers.get("content-length")) || 0;
        const packed = headers && typeof headers.get === "function" ? headers.get("content-encoding") : "";
        if (!length || (packed && packed !== "identity") || !response.body
                || typeof response.body.getReader !== "function") {
            shares.set(address, -1);
            return response.blob();
        }
        const reader = response.body.getReader();
        const parts = [];
        let had = 0;
        const more = () => reader.read().then((read) => {
            if (read.done) return new Blob(parts, {type: headers.get("content-type") || ""});
            parts.push(read.value);
            had += read.value.length;
            shares.set(address, Math.min(1, had / length));
            return more();
        });
        return more();
    }

    /** What the page's pictures have come to since none was on its way: `{asked, done,
     *  share}`, or null while none is. */
    NS.picturesComing = function () {
        if (!batch.coming.size) return null;
        let share = batch.done;
        batch.coming.forEach((turn) => {
            share += Math.max(0, shares.get(turn.address) || 0);
        });
        return {asked: batch.asked, done: batch.done, share: share / batch.asked};
    };

    /** `hear()` whenever one is asked for or here; answers what stops it. */
    NS.whenPicturesCome = function (hear) {
        lineHeard.add(hear);
        return () => lineHeard.delete(hear);
    };

    const SMALL_KEPT = 800;

    function isSmall(address) {
        return /[?&]small=1(&|$)/.test(address);
    }

    // When each picture was asked for, sent for, answered and here, by its address, for the
    // log's line about one that took long; and what each blob URL weighs.
    const TIMES_KEPT = 400;
    const times = new Map();
    const weights = new Map();

    /** `{asked, sent, answered, here, made, bytes}` of the last time `address` was fetched,
     *  in the page's own milliseconds (`made`, the server's own word for how long it took
     *  to make); null for one that was not. */
    Store.prototype.pictureTimes = function (address) {
        return times.get(String(address || "")) || null;
    };

    /** How many bytes the picture at `made`, a blob URL of this page's, takes. */
    Store.prototype.pictureBytes = function (made) {
        return weights.get(made) || 0;
    };

    Store.prototype.picture = function (address) {
        const key = String(address || "");
        if (!key) return Promise.reject(new Error("There is no picture to show."));
        // One the page already holds -- the picture your message showed as you
        // sent it (`sentRow`) -- is drawn as it is.
        if (/^(data|blob):/.test(key)) return Promise.resolve(key);
        let found = this.pictures.get(key);
        if (found) {
            this.pictures.delete(key);
            this.pictures.set(key, found);
            return found;
        }
        found = this.fetchPicture(key);
        // A failure is not remembered: the next time the bubble is drawn it
        // asks again, and a server that restarted in between has new tickets.
        found.catch(() => {
            if (this.pictures.get(key) === found) this.pictures.delete(key);
        });
        this.pictures.set(key, found);
        // The small copies are counted apart: a thread's worth of them weighs what a few
        // whole pictures do.
        const small = isSmall(key);
        const alike = Array.from(this.pictures.keys()).filter((one) => isSmall(one) === small);
        while (alike.length > (small ? SMALL_KEPT : PICTURES_KEPT)) {
            const oldest = alike.shift();
            const gone = this.pictures.get(oldest);
            this.pictures.delete(oldest);
            // Not revoked at once: a thread drawn with more pictures than are kept asks
            // for all of them in one go, and the first ones' URLs were revoked in the same
            // moment their <img> was handed them, before the browser had read them -- so
            // every picture past the 48 newest asked for said "Picture unavailable"
            // (2026-12-14: a branch of a long thread showed none of its pictures). A URL
            // let go is revoked once nothing on the page shows it.
            gone.then((made) => this.letPictureGo(made), () => undefined);
        }
        return found;
    };

    /** A picture asked for with the capability, as a blob URL that is the caller's to
     *  keep: none of the 48 above (the Threads sheet's rows, which outnumber them). */
    Store.prototype.fetchPicture = function (address, soon, options) {
        // After whatever the page asks for its words: a conversation waited behind the
        // pictures of the one before it. `soon`: one the reader is waiting for -- full
        // screen's -- goes at once instead, and nothing else starts until it is here.
        // `options`: `later`, one asked for in case, behind every other; `video`, which
        // takes no turn from the pictures, being long and only ever one; `signal`.
        const how = options || {};
        const headers = this.headers();
        const clock = () => (typeof performance === "undefined" ? 0 : performance.now());
        const took = {asked: clock(), sent: 0, answered: 0, here: 0, made: 0, bytes: 0};
        times.delete(address);
        times.set(address, took);
        if (times.size > TIMES_KEPT) times.delete(times.keys().next().value);
        const get = () => {
            shares.set(address, 0);
            took.sent = clock();
            return fetch(basePath() + address, Object.assign({credentials: "same-origin", headers,
                                                              priority: soon ? "high" : "low"},
                                                             how.signal ? {signal: how.signal} : {}))
                .then((response) => {
                    if (!response.ok) throw new Error("The picture answered " + response.status);
                    took.answered = clock();
                    took.made = Number(response.headers && typeof response.headers.get === "function"
                        && response.headers.get("x-model-chain-made")) || 0;
                    return bodyOf(response, address);
                })
                .then((blob) => {
                    took.here = clock();
                    took.bytes = Number(blob && blob.size) || 0;
                    const made = URL.createObjectURL(blob);
                    weights.set(made, took.bytes);
                    return made;
                })
                .finally(() => shares.delete(address));
        };
        if (how.video) return get();
        return new Promise((resolve, reject) => {
            const turn = {address, get, resolve, reject, soon: !!soon, later: !!how.later};
            if (!turn.later) lineAsked(turn);
            if (turn.soon) begin(turn);
            else {
                if (turn.later) line.unshift(turn);
                else line.push(turn);
                nextInLine();
            }
        });
    };

    /** How much of a picture or video on its way is here, 0 to 1; null for one that is not
     *  coming, or whose length nobody said. */
    Store.prototype.pictureShare = function (address) {
        const share = shares.get(String(address || ""));
        return share === undefined || share < 0 ? null : share;
    };

    /** A picture still in line that the reader now waits for: at once. */
    Store.prototype.hurryPicture = function (address) {
        const at = line.findIndex((one) => one.address === address);
        if (at === -1) return;
        const turn = line.splice(at, 1)[0];
        turn.soon = true;
        if (turn.later) {
            turn.later = false;
            lineAsked(turn);
        }
        begin(turn);
    };

    /** A video, whole, as a blob URL: one at a time, on its way or in memory (2026-12-29:
     *  "only one video can load at a time, all other videos are treated as thumbnails").
     *  Asked for another, the one before stops coming, and is let go. */
    Store.prototype.video = function (address) {
        const key = String(address || "");
        if (!key) return Promise.reject(new Error("There is no video to show."));
        if (/^(data|blob):/.test(key)) return Promise.resolve(key);
        if (videoNow && videoNow.key === key) return videoNow.asked;
        const was = videoNow;
        const control = typeof AbortController === "function" ? new AbortController() : null;
        const mine = {key, control, store: this,
                      asked: this.fetchPicture(key, true, {video: true, signal: control && control.signal})};
        videoNow = mine;
        if (was) {
            if (was.control) was.control.abort();
            was.asked.then((made) => was.store.letPictureGo(made), () => undefined);
        }
        mine.asked.catch(() => {
            if (videoNow === mine) videoNow = null;
        });
        return mine.asked;
    };

    /** A blob URL no longer kept, revoked by `sweepPictures` once nothing shows it. */
    Store.prototype.letPictureGo = function (made) {
        if (!/^blob:/.test(String(made || ""))) return;
        this.lettingGo.add(made);
        this.sweepPicturesLater();
    };

    /** Revoke every URL let go that no picture or video on the page -- in this
     *  document, its shadow roots and its same-origin frames (the WanGP studio's
     *  room) -- shows, and look again later for the rest. */
    Store.prototype.sweepPictures = function () {
        if (!this.lettingGo.size) return;
        const shown = shownSources();
        if (shown === null) return this.sweepPicturesLater();
        Array.from(this.lettingGo).forEach((made) => {
            if (shown.has(made)) return;
            this.lettingGo.delete(made);
            weights.delete(made);
            try {
                URL.revokeObjectURL(made);
            } catch (error) { /* already let go */ }
        });
        if (this.lettingGo.size) this.sweepPicturesLater();
    };

    Store.prototype.sweepPicturesLater = function () {
        if (this.letGoTimer || typeof setTimeout !== "function") return;
        this.letGoTimer = setTimeout(() => {
            this.letGoTimer = null;
            this.sweepPictures();
        }, PICTURES_LET_GO_MS);
    };

    Store.prototype.resolveResult = function (operationId, decision) {
        return this.request("/operations/" + encodeURIComponent(operationId) + "/resolve", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({decision}),
        });
    };

    /** Check the session at a moment something may have changed under it.
     *
     * `eager` is for the moments the network or the page has just come back
     * -- `online`, a page restored from the back-forward cache, a tab the
     * browser froze and resumed. The stream is presumed dead after one missed
     * heartbeat rather than three, because at those moments it usually is.
     */
    Store.prototype.reconcile = function (eager) {
        if (this.sleeping) return this.check();
        if (this.silent(eager ? STALE : SILENCE)) this.restream();
        return this.refresh();
    };

    /** Whether words are coming that the feed is for: a reply being written,
     * a reply being read aloud, or -- right after a reply written with an
     * emotion -- that reply being read again, which ends in a few seconds and
     * says so on the feed. */
    Store.prototype.needsFeed = function () {
        return this.writing() || !!(this.speech && this.speech.playing)
            || this.updatingCache() || this.compacting();
    };

    /** Whether a reply is being written right now: words are arriving, or
     * the last of them is being saved. */
    Store.prototype.writing = function () {
        let live = false;
        this.operations.forEach((operation) => {
            if (operation && !operation.terminal && WRITING.indexOf(operation.phase) >= 0) {
                live = true;
            }
        });
        return live;
    };

    /** Whether a reply is on its way that has no words yet: a command in
     * flight, a send whose answer was lost, or an operation the server has
     * accepted and is preparing for. That is what is asked after. */
    Store.prototype.waiting = function () {
        if (this._expecting > 0) return true;
        if (this._pending && !this._pending.settled) return true;
        return this.pendingOperation() !== null;
    };

    /** The operation to ask about: one known and not writing yet, or the
     * latched send whose acceptance never arrived. */
    Store.prototype.pendingOperation = function () {
        let found = null;
        this.operations.forEach((operation) => {
            if (found) return;
            if (operation && !operation.terminal && WRITING.indexOf(operation.phase) < 0) {
                found = operation;
            }
        });
        if (found) return found;
        if (this._pending && !this._pending.settled) {
            return {id: this._pending.operationId, key: this._pending.key, latched: true};
        }
        return null;
    };

    /** Open the feed if words are coming, ask after a reply that has none
     * yet, look now and then if nothing is coming and the panel is open --
     * and close what is not needed. Called after every moment that could
     * change the answer: a snapshot, a send, an answer about an operation, a
     * reply ending, speech stopping, the page going away or coming back, the
     * panel opening or closing. */
    Store.prototype.review = function () {
        if (!this.ready) return;
        if (this.needsFeed()) {
            this.stopWatching();
            this.stopLooking();
            // A page in the background that already held a reply for as long
            // as it may does not open another feed for it until it is back.
            if (this.asleep && this._heldTooLong) return;
            this.ensureFeed();
            return;
        }
        if (!this.sleeping) this.letGo();
        if (this.waiting()) {
            this.stopLooking();
            if (!this.asleep) this.watchOperation();
            return;
        }
        this.stopWatching();
        if (this.onScreen() && !this.asleep) this.lookLater();
        else this.stopLooking();
    };

    // -- asking after a reply that has no words yet ------------------------ //

    Store.prototype.watchOperation = function () {
        if (this._watchTimer || this.asleep) return;
        // Not answered last time: no quicker than an older server is asked.
        this._watchTimer = window.setTimeout(() => this.pollOperation(),
                                             this.serverWaits && !this._watchFailures ? POLL_HELD : POLL_WAITING);
    };

    Store.prototype.stopWatching = function () {
        window.clearTimeout(this._watchTimer);
        this._watchTimer = null;
        this._watchFailures = 0;
    };

    /** One question about the reply on its way. What comes back decides what
     * happens next, through `review`: words have started, so the feed opens;
     * it is still being prepared, so the question is asked again; it has
     * ended, so the conversation is read. */
    Store.prototype.pollOperation = function () {
        this._watchTimer = null;
        if (!this.ready || this.asleep) return Promise.resolve(null);
        const found = this.pendingOperation();
        if (!found) {
            // A command is in flight and has no id yet. Ask again shortly.
            if (this.waiting()) this.watchOperation();
            return Promise.resolve(null);
        }
        const asked = this.serverWaits ? "?seen=" + Math.max(0, Number(found.seq) || 0) : "";
        return this.request("/operations/" + encodeURIComponent(found.id) + asked).then((answer) => {
            this._watchFailures = 0;
            const operation = answer && answer.operation;
            if (operation && operation.operation_id) {
                this.noteProgress(operation, found.key, !!(answer && answer.outcome));
            } else if (!found.latched) {
                found.terminal = true;
                found.provisional = false;
                this.endedHere(found.id, found.key);
            }
            if (found.latched && this._pending && this._pending.operationId === found.id) {
                // The server has it: the send arrived, whatever happened to its
                // answer. Nothing is sent again.
                this._pending.settled = true;
            }
            this.error = "";
            this.announce();
            const known = this.operations.get(found.id) || found;
            if (known.terminal) return this.refresh().finally(() => this.review());
            this.review();
            return answer;
        }).catch((error) => {
            if (error && error.status === 404) {
                // No record of it. A latched send never arrived and is kept for
                // the retry the shell offers; anything else ended in a process
                // this page has since lost, and the conversation says how.
                if (found.latched && this._pending && this._pending.operationId === found.id) {
                    this._pending.settled = true;
                } else {
                    found.terminal = true;
                    found.provisional = false;
                    this.endedHere(found.id, found.key);
                }
                this.announce();
                return this.refresh().finally(() => this.review());
            }
            // Not answered, or not in time. The reply is not over because a
            // question about it was not answered; it is asked again.
            this._watchFailures += 1;
            this.announce();
            this.review();
            return null;
        });
    };

    /** What the server says about one operation, taken into the page's copy.
     * Older than what the feed already said is ignored; newer replaces it. */
    Store.prototype.noteProgress = function (found, key, ended) {
        if (!found || !found.operation_id) return null;
        const id = String(found.operation_id);
        const known = this.operations.get(id)
            || {id, key, seq: -1, terminal: false, provisional: true, text: ""};
        const seq = Number(found.operation_seq || 0);
        if (seq && known.seq > 0 && seq < known.seq) return known;
        known.seq = Math.max(Number(known.seq) || 0, seq);
        known.key = known.key || key;
        known.phase = found.phase || known.phase || "";
        known.status = found.status || known.status || "";
        known.progress = readingOf(found.progress);
        if (typeof found.generated_text === "string" && found.generated_text) {
            known.text = found.generated_text;
        }
        // A thinking model's working, streamed apart from the answer
        // (mc_llm_thinking): drawn folded above it, never read aloud.
        if (typeof found.generated_thinking === "string" && found.generated_thinking) {
            known.thinking = found.generated_thinking;
        }
        known.error = found.error || "";
        if (found.target_index !== undefined) known.targetIndex = found.target_index;
        if (found.target_kind) known.targetKind = found.target_kind;
        if (typeof found.elapsed === "number") {
            known.since = Date.now() - Math.max(0, found.elapsed) * 1000;
        }
        known.since = known.since || Date.now();
        known.heard = known.heard || Date.now();
        // Where it began, for a reply heard of only by asking (a count's next one, one
        // started elsewhere): no event says so to a page whose feed was closed.
        noteRevision(known, found.accepted_revision, false);
        noteRevision(known, found.result_revision, !!ended || TERMINAL.indexOf(known.phase) >= 0);
        known.terminal = !!ended || TERMINAL.indexOf(known.phase) >= 0;
        known.provisional = !known.terminal;
        // When this page heard how it ended (`failureFor`).
        if (known.terminal) known.ended = known.ended || Date.now();
        this.operations.set(id, known);
        if (known.terminal && this._pending && this._pending.operationId === id) {
            this._pending = null;
        }
        if (known.terminal) this.endedHere(id, known.key);
        return known;
    };

    // -- looking, while nothing is coming ---------------------------------- //

    /** The shell says whether the panel is on screen. */
    Store.prototype.setShown = function (shown) {
        this.shown = !!shown;
        this.review();
    };

    /** The studio says whether it draws the conversation: Super Focused on
     *  the WanGP tab puts the panel away and draws the conversation in
     *  WanGP's page instead, which is a conversation on screen all the same.
     *  Kept apart from the panel's word, so neither takes back the other's. */
    Store.prototype.setStudioShown = function (shown) {
        this.studioShown = !!shown;
        this.review();
    };

    /** LLM Studio's Conversation+ workspace is on screen, or no longer is. */
    Store.prototype.setPlusShown = function (shown) {
        this.plusShown = !!shown;
        this.review();
    };

    /** Whether the conversation is on screen anywhere: the panel, the studio or
     *  Conversation+. */
    Store.prototype.onScreen = function () {
        return !!(this.shown || this.studioShown || this.plusShown);
    };

    /** One look, not more often than LOOK_COOLDOWN: the panel opening, the
     * window focused, the workspace changed. */
    Store.prototype.look = function () {
        if (!this.ready || this.asleep) return Promise.resolve(null);
        const now = Date.now();
        if (now - this._looked < LOOK_COOLDOWN) return Promise.resolve(null);
        this._looked = now;
        return this.check();
    };

    Store.prototype.lookLater = function () {
        if (this._lookTimer || !this.onScreen() || this.asleep) return;
        this._lookTimer = window.setTimeout(() => {
            this._lookTimer = null;
            this.look().finally(() => this.review());
        }, IDLE_LOOK);
    };

    Store.prototype.stopLooking = function () {
        window.clearTimeout(this._lookTimer);
        this._lookTimer = null;
    };

    /** The feed, opened if it is closed. Resolves once the subscription
     * exists, which is what a send waits for. */
    Store.prototype.ensureFeed = function () {
        if (!this.sleeping) return this._connecting || Promise.resolve();
        this.sleeping = false;
        this._connecting = this.connect().then(() => { this._connecting = null; });
        return this._connecting;
    };

    /** What a snapshot says about the reply in this conversation. One in
     * flight that this page did not know about -- started in LLM Studio, or
     * in another window -- is taken in, so it is asked after or its feed
     * opened; one this page thought was still running but the server has
     * finished is marked finished, so a missed terminal event cannot hold
     * anything open -- but only one this page had heard of before it asked
     * for the snapshot (`asked`): a snapshot cannot speak of a reply that
     * started after it was asked for, and one asked just before Send was
     * accepted had ended the reply it never saw (2026-12-10). */
    Store.prototype.noteOperation = function (key, found, asked) {
        const running = found && found.operation;
        if (running && running.operation_id) {
            this.noteProgress(running, key, false);
            return;
        }
        if (!found || found.error) return;
        const before = typeof asked === "number" ? asked : Infinity;
        this.operations.forEach((operation) => {
            if (operation && operation.key === key && !operation.terminal
                && !(Number(operation.heard) >= before)
                && !(this._pending && this._pending.operationId === operation.id)) {
                operation.terminal = true;
                operation.provisional = false;
                this.endedHere(operation.id, key);
            }
        });
    };

    /** The page went to the background. Nothing is coming: the feed is
     * already closed. A reply is coming: it is held until it ends, or for
     * HOLD_FOR_REPLY at most. */
    Store.prototype.sleep = function () {
        this.asleep = true;
        this.stopWatching();
        this.stopLooking();
        if (this.sleeping) return;
        if (!this.needsFeed()) {
            this.letGo();
            return;
        }
        window.clearTimeout(this._sleepTimer);
        this._sleepTimer = window.setTimeout(() => {
            if (!this.asleep) return;
            this._heldTooLong = true;
            this.letGo();
        }, HOLD_FOR_REPLY);
    };

    /** Whether a reply is in flight: one this page sent, or one it is being
     * told about. */
    Store.prototype.replying = function () {
        if (this._pending) return true;
        let live = false;
        this.operations.forEach((operation) => {
            if (operation && !operation.terminal) live = true;
        });
        return live;
    };

    Store.prototype.letGo = function () {
        window.clearTimeout(this._sleepTimer);
        this._sleepTimer = null;
        this.sleeping = true;
        this.connected = false;
        this.failures = 0;
        this.polling = false;
        this._connecting = null;
        window.clearTimeout(this._reconnect);
        window.clearTimeout(this._pollTimer);
        window.clearTimeout(this._retryStream);
        if (this._abort) {
            try {
                this._abort.abort();
            } catch (error) { /* already gone */ }
            this._abort = null;
        }
    };

    /** Back on screen. A feed that is open is checked the way any return
     * checks it; with none open, the conversation is read, and a feed opened
     * only if the snapshot shows a reply on its way. */
    Store.prototype.wake = function () {
        this.asleep = false;
        this._heldTooLong = false;
        window.clearTimeout(this._sleepTimer);
        this._sleepTimer = null;
        if (!this.sleeping) return this.reconcile(false);
        return this.check().finally(() => this.review());
    };

    /** One look at what changed while nothing was open: whether LLM Studio
     * moved to another conversation (followed, as the feed's character_changed
     * is), the characters and capabilities, and the conversation itself --
     * whose snapshot decides whether a feed is needed. The moments for it are
     * the panel opening, the page coming back, the workspace changing and the
     * idle look.
     *
     * A move, and only a move. The first version followed the tab's selection
     * whenever it differed from this page's, which read as "the panel is
     * pulled back to the tab's thread": New chat from the ⋯ menu moved the
     * panel to the new thread, and the next look moved it straight back to
     * the thread the tab had never left. `noteTab` remembers where the tab
     * was last heard to be; the panel follows it only when that changes. */
    Store.prototype.check = function () {
        if (!this.ready || this.asleep) return Promise.resolve(null);
        return this.request("/bootstrap?page=" + encodeURIComponent(this.pageId))
            .then((found) => {
                this.capabilities = found.capabilities || this.capabilities;
                this.characters = found.characters || this.characters;
                this.mode = found.mode || this.mode;
                this.noteReadAloud(found);
                const seed = found.selection || {};
                const moved = this.noteTab(seed);
                if (moved && this.moveFor(seed)) return this.follow(seed);
                // Not moved, or moved to where this page already is: the
                // conversation is read either way.
                return this.refresh();
            })
            .catch(() => this.refresh());
    };

    Store.prototype.dispose = function () {
        window.clearTimeout(this._sleepTimer);
        window.clearTimeout(this._reconnect);
        window.clearTimeout(this._pollTimer);
        window.clearTimeout(this._watchTimer);
        window.clearTimeout(this._lookTimer);
        window.clearTimeout(this._draftTimer);
        window.clearTimeout(this._watchdog);
        window.clearTimeout(this._retryStream);
        this.flushDrafts();
        this.polling = false;
        if (this._abort) {
            try {
                this._abort.abort();
            } catch (error) { /* already gone */ }
        }
        if (typeof this._speaker === "function") {
            try {
                this._speaker();
            } catch (error) { /* already gone */ }
        }
        this._speaker = null;
        this.listeners.clear();
        this.threadListeners.clear();
        this._mine.clear();
    };

    NS.Store = Store;
    NS.bounded = bounded;
    NS.conversationKey = conversationKey;
    NS.updateNames = updateNames;
    NS.onlyUpdates = onlyUpdates;
    NS.newWords = newWords;
    NS.onlySaves = onlySaves;

    /** A reading's report as the server describes it (mc_llm_reading.view):
     *  `{share, read, of, left}` with the share from 0 to 1, or null for
     *  anything that is not one. */
    function readingOf(found) {
        if (!found || typeof found !== "object") return null;
        const share = Number(found.share);
        if (!isFinite(share)) return null;
        const left = Number(found.left);
        return {share: Math.min(Math.max(share, 0), 1), read: Number(found.read) || 0,
                of: Number(found.of) || 0,
                left: found.left === null || found.left === undefined || !isFinite(left)
                    ? null : left};
    }
    NS.readingOf = readingOf;
    NS.basePath = basePath;
    NS.route = route;
    NS.uuid = uuid;

    NS.store = function () {
        if (!NS._store) NS._store = new Store();
        return NS._store;
    };

    /** Conversation+'s own store: its room's bank of threads. Made when its room
     *  first wants it, and started by the room. */
    NS.plusStore = function () {
        if (!NS._plusStore) NS._plusStore = new Store({bank: "plus"});
        return NS._plusStore;
    };
})();
