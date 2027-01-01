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
 *     run's progress from Forge's own progress route (never its live preview);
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
    // The room's top bar (`wireBar`): the slack at the conversation's end, and the
    // attribute that hides LLM Studio's own bar.
    const BAR_SLACK_PX = 4;
    // The bar comes when the reader pulls the conversation back and holds it there for
    // half a second (2026-12-24: "make the scroll to make setting appear require only
    // 0.5s, 1s is too long"): a finger
    // moved down this far and still on the glass; or when they keep scrolling either way
    // for that long (2026-12-21: "lets also add scrolling down") -- a wheel, the scroll bar or a key held,
    // with no gap longer than this. A new scroll forward puts it away.
    const BAR_HOLD_MS = 500;
    const BAR_DRAG_PX = 12;
    const BAR_WHEEL_GAP_MS = 300;
    // Keys that take the conversation back show the bar at once; these go forward.
    const BAR_FORWARD_KEYS = ["ArrowDown", "PageDown", "End"];
    const FULL_ATTRIBUTE = "data-mc-plus-full";

    /** One of LLM Studio's own buttons, by its id. */
    function llmButton(id) {
        return document.getElementById(id)
            || (typeof gradioApp === "function" && gradioApp() && typeof gradioApp().querySelector === "function"
                ? gradioApp().querySelector("#" + id) : null);
    }

    /** Press one of LLM Studio's own buttons -- its ☰ or its model chip -- from the room's
     *  top bar: its handler opens the sheet it always has. */
    function pressLlm(id) {
        const found = llmButton(id);
        if (found && typeof found.click === "function") found.click();
    }
    const API = "/plus";
    const JOBS_EVERY_MS = 2000;
    const PROGRESS_EVERY_MS = 1500;
    const REQUEST_MS = 10000;
    // One conversation of the Gallery's, all its branches: read while a line says so.
    const GALLERY_MS = 60000;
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
    // A call as the server saves it (mc_plus.settle writes every call it reads this
    // way): a body never runs over another call's opening, and a name may be
    // quoted any way a model quotes it, or not at all, while a reply is written.
    const CALL = /<macro\b([^<>]*?)(?:\/>|>((?:(?!<macro\b)[\s\S])*?)<\/macro\s*>)/gi;
    const NAME_ATTR = /\bname\s*=\s*(?:"([^"]*)"|'([^']*)'|[\u201c\u201d]([^\u201c\u201d]*)[\u201c\u201d]|[\u2018\u2019]([^\u2018\u2019]*)[\u2018\u2019]|([^\s"'\u201c\u201d\u2018\u2019<>\/]+))/i;
    const TOOL_OPEN = /<tool_call>/i;
    const OPEN_TAG = /<macro\b([^<>]*?)\/?>/gi;
    const RESULT_LINE = /^[ \t]*\[(?:@image\.\d+|@video\.\d+|@[a-z0-9][a-z0-9._-]*)\b[^\]\n]{0,400}\][ \t]*$/gim;
    // A wildcard's name may hold a folder: @wildcard.camera/angles.
    const AT_QUERY = /(^|[\s(["'“])@([a-z0-9._\/-]{0,96})$/i;
    const WILDCARD_WORD = "wildcard";
    // A file of your objects folder (mc_plus_objects): @object.manual.txt, and its two
    // forms, @object.info.cary.png and @object.wildcard.colors.txt.
    const OBJECT_WORD = "object";
    const INFO_WORD = "info";
    // A picture or video attached in this thread, by its settings (mc_plus_attached):
    // @object.info.attach.photo.png, or in quotes where its name has a space -- and after
    // the quotes are closed, its extension and the start of ".new" (mc_plus_new).
    const ATTACH_WORD = "attach";
    const ATTACH_QUERY = new RegExp("(^|[\\s([\"'\u201c])@(object\\.info\\.attach\\.(?:\"[^\"\\n]{1,200}\""
        + "(?:\\.[A-Za-z0-9]{1,16})?\\.[a-z]{0,3}|\"[^\"\\n]{0,200}|[^\\s@\"<>]{0,200}))$", "i");
    // A Forge LoRA a message adds to a macro (mc_plus_loras, 2026-12-11: "So lets say i have
    // a macro @krea.realism I should be to specify lora for it by @forge.lora. That should
    // render a list of lora just like the othe drop down"): @forge.lora.realism.safetensors,
    // or in quotes where its name has a space, @forge.lora."this lora".safetensors -- so a
    // name typed after an opening quote may hold spaces. A strength follows it: @-0.5.
    const LORA_WORD = "forge.lora";
    // A macro saved with the LoRAs of its last run in the thread: @krea.photo.update.
    const UPDATE_WORD = "update";
    // What a macro runs now, saved as a new macro of yours (mc_plus_new, 2026-12-12: "I also
    // need a way to create a macro from an attached image"): @krea.photo.new,
    // @object.info.attach.cat.png.new, and the new one's name after it.
    const NEW_WORD = "new";
    const NEW_DETAIL = "Save what it runs here as a new macro of yours, and send nothing";
    const NEW_PICTURE_DETAIL = "Save its settings as a new macro of yours, and send nothing";
    // "@." is "@forge.lora." written short, and a model may be named before the LoRA
    // (mc_plus_loras.MODEL_WORDS, 2026-12-27: "I need to have another for something like
    // @forge.lora.moss or @forge.lora.krea"): its LoRAs, whatever macro you are on.
    const LORA_MODELS = {krea: "Krea 2", moss: "MOSS-Image"};
    const LORA_QUERY = /(^|[\s(["'“])@((?:forge\.lora)?\.((?:(?:krea|moss)\.)?(?:"[^"\n]{0,200}|[^\s@"<>]{0,200})))$/i;
    const LORA_OF_MODEL = /^forge\.lora\.(krea|moss)\./i;
    // The LoRA an "@" typed after it gives a strength to: the reference that ends the
    // words before it.
    const LORA_BEFORE = /@(?:forge\.lora)?\.(?!\d+\.?[ \t]*$)(?:(krea|moss)\.)?(?:"([^"\n]{1,200})"(\.[A-Za-z0-9]{1,16})?|([^\s@"<>]+))[ \t]*$/i;
    // How many LoRAs the list shows at once: it scrolls, and narrows as you type.
    const LORA_MOST = 24;
    const SVG_NS = "http://www.w3.org/2000/svg";
    // Again's runs of one call, one card a call, swiped through (2026-12-10: "I want
    // to be able to swipe left and right so I can see that content of the again and
    // again"): a swipe is SWIPE_PX along, and begins once a press has gone
    // SWIPE_START_PX more along than across.
    const SWIPE_PX = 48;
    const SWIPE_START_PX = 12;
    // A tap moves less than TAP_SLOP_PX; a second one within DOUBLE_TAP_MS and
    // DOUBLE_TAP_PX of the first is a double tap (2026-12-10: "a simple quick double
    // tap an image or video for full screen. and double tap to exit that view").
    const TAP_SLOP_PX = 10;
    const DOUBLE_TAP_MS = 300;
    // How long the room is still on a thread before the branches beside it are read.
    const AHEAD_AFTER_MS = 500;
    const DOUBLE_TAP_PX = 32;
    // A press longer than this is no tap whatever comes of it (`tapping`).
    const TAP_DOWN_MS = 5000;
    // How much of the prompt a macro was made with its editor's fold shows shut, on one line.
    const MADE_WITH_GLANCE = 80;
    // A press held still HOLD_MS -- a finger's, a pen's, a mouse's left button -- or the
    // browser's context menu however it comes (a right click, the menu key, a touch
    // screen's own long press) is a hold, which attaches a picture or video to your
    // next message (2026-12-10: "long press, or right click an image or video should
    // attach it to my reply, make it highlighted"): the Forge Assistant launcher's
    // numbers (forge_assistant.js). A context menu within HOLD_TAIL_MS of a hold is
    // that press's own -- a touch screen's long press after ours -- and does nothing more.
    // A thread's Batch size and Batch count, each 1 to this (mc_plus.MAX_BATCH).
    const MAX_BATCH = 10;

    function batchValue(value) {
        const found = Math.round(Number(value));
        return isFinite(found) ? Math.min(Math.max(found, 1), MAX_BATCH) : 1;
    }

    const HOLD_MS = 500;
    const HOLD_TAIL_MS = 1000;
    // The chip's copy of an attached picture: its longest side.
    const THUMB_SIDE = 160;
    // A reply's gallery, one row (2026-12-10: "for all the "again", i want the ability to
    // see it as a gallery all in one view, with the scrubber that we have on clipboard
    // ... transposed for left right scroll instead of up down"), as tall as one smooth
    // slider says (2026-12-21: "The scrubber that changes the size is no good for this
    // page. Lets just put a smooth size scrubber. It should keep the aspect ratios and grow
    // / shrink the height of that gallery row ... There needs to be a reasonable minimum
    // and max"): every row in every place at one height, kept by this browser. Each picture
    // is whole in a square cell that tall, with bars where its shape leaves room
    // (2026-12-23: "The media should all live in square cells and fit into them"). Never
    // taller than GALLERY_HEIGHT_WINDOW of the window, so a picture is seen whole. How many pictures
    // were in view before is read once, as the height they were drawn at
    // (`galleryHeight`). The gap between pictures; the scrubber's least handle, Mini
    // Paint NEO's Clipboard's.
    const GALLERY_HEIGHT_KEY = "plus-gallery-height";
    const GALLERY_IN_VIEW_KEY = "plus-gallery-in-view";
    const GALLERY_HEIGHT_DEFAULT = 240;
    const GALLERY_HEIGHT_MIN = 64;
    const GALLERY_HEIGHT_MAX = 720;
    const GALLERY_HEIGHT_WINDOW = 0.8;
    // How many rows a reply's gallery is laid out in, one or two, kept by this browser
    // (2026-12-30: "a toggle to enable two row mode ... so I can see more content. The scale
    // scrubber should work on both as one control").
    const GALLERY_ROWS_KEY = "plus-gallery-rows";
    const GALLERY_GAP = 6;
    const SCRUB_MIN_HANDLE = 32;
    // A card shows its runs in that row from the first (2026-12-11: "lets make the
    // gallery of reponse media in conversation default to gallery view. right now it
    // defaults to single and i dont like that"): ▦ turns a card to one run at a time,
    // and back, for as long as the page lives.
    const ROW_FIRST = true;
    // A card's lone picture or video -- and the tile a run stopped before it made anything
    // leaves -- as tall as a picture of the row (2026-12-12: "I want that size to be in
    // sync with the size of media that appears in the gallery view. Height-wise, with
    // fixed aspect ratio, just scale it"): every place's cards, the room's, the panel's
    // and the studio's, sized again together when the height changes, in a row or on
    // Settings (`setGalleryHeight`).
    const EVERY_CARDS = new Set();
    // Under this many pixels tall, a lone picture's two saves are their glyphs alone, as a
    // tile of the row's are: a pill's words would cover what is under them.
    const COMPACT_TILE = 240;
    // Stop & send (2026-12-12: "stop and send nothing, or stop and send something if there
    // is text inside of the user input field"): how long the room waits for the model to
    // stop before it gives the button back and leaves the message in its box.
    const STOP_SEND_MS = 20000;
    const TURN_KEPT_MS = 2500;
    // A scroll of the row this soon after the reader's hand was on it is the reader's own
    // -- and so is the next, so a fling stays theirs for as long as it goes on.
    const ROW_HAND_MS = 400;
    // A video's own controls along its foot: a press there is the browser's.
    const CONTROLS_STRIP_PX = 48;
    // The gallery's two save zones, on what a card made (2026-12-10: "save buttons
    // that match the gallery buttons that I have now for the 2 save buttons"):
    // model_chain_gallery_quadrant.js's words and its setting.
    const QUADRANT_DESTINATION = "model_chain_gallery_quadrant_destination";
    const QUADRANT_FOLDER = "A folder on this machine";
    const DOWNLOAD_LABEL = "\u2b07 Download";
    const FOLDER_LABEL = "\u2b07 Folder";
    const SAVE_LABEL = "\ud83d\udcbe Save";
    const SAVED_MS = 1600;
    // The full-screen viewer: whether its controls show, kept by this browser; its
    // layer where the browser's own full screen is refused (above the dialogs'
    // 2000 and every sheet on them); a step of the arrow keys, in seconds.
    const VIEWER_BAR_KEY = "plus-viewer-bar";
    // Whether full screen takes the browser's too, over its own bars: ⛶ in its corner.
    const VIEWER_WHOLE_KEY = "plus-viewer-whole";
    const WHOLE_PATHS = ["M4 9V4h5", "M20 9V4h-5", "M4 15v5h5", "M20 15v5h-5"];
    const VIEWER_LAYER = 2900;
    const SEEK_STEP_S = 5;
    // The full-screen view's five zones over a picture, as the Gallery Quadrant draws them
    // over Forge's gallery (2026-12-21: "I want the gallery buttons there ... Basically
    // the same transparent button overlay as text to image tab!"; "don't apply the gallery
    // tap areas to videos"): its words, and how long they show when a picture first does.
    // They are always the whole view, whatever its size (2026-12-21: "every time I'm in full
    // screen, the button should be in full screen. There should be no ability to drag a
    // smaller touch area"): no pad at one side. A zone is never darkened or reddened
    // by a tap or the mouse (2026-12-21: "do not render those semi transparent overlay when I
    // tap a tap area in full screen gallery"): a remote's tap is the mouse coming into the
    // zone and pressing, so neither lights it.
    const ZONES = [
        {zone: "tl", word: ""},
        {zone: "tm", word: "\u2715 Back"},
        {zone: "tr", word: SAVE_LABEL},
        {zone: "bl", word: "\u25c0 Previous"},
        {zone: "br", word: "Next \u25b6"},
    ];
    const ZONE_HINT_MS = 500;
    // The wheel zooms what the view shows (2026-12-21: "give the conversation + full screen
    // gallery some scroll wheel zoom support"), around the pointer, from its own size up to
    // ZOOM_MOST times it: a notch of the wheel (100 px) about 16%, a trackpad's pinch --
    // the wheel with Ctrl, as the browser sends it -- a step of PINCH_PER_PX a pixel.
    const ZOOM_MOST = 8;
    const ZOOM_PER_PX = 0.0015;
    const PINCH_PER_PX = 0.01;
    const WHEEL_LINE_PX = 16;
    const WHEEL_PAGE_PX = 800;
    // The wheel's turns that come with no gap over ZOOM_GESTURE_MS are one gesture, which
    // zooms around the point it began at, wherever the pointer drifts while it goes on -- a
    // remote desktop moves it with the two fingers that scroll -- and holds where it is
    // left. A turn the other way under ZOOM_TURN_PX within a gesture, fingers settling or
    // lifting, is no turn back. A tap within ZOOM_QUIET_MS of the wheel presses no zone,
    // and a press the wheel turned during is no tap, swipe, drag or hold (2026-12-21: "It
    // should simply zoom into the area of the screen I'm scrolling. When release it should
    // stay there. Right now it jumps and resets alot ... on touch screen remote desktop,
    // scrolling is two fingers on the screen dragging").
    const ZOOM_GESTURE_MS = 250;
    const ZOOM_TURN_PX = 40;
    const ZOOM_QUIET_MS = 600;
    // A tap and then a press dragged down or up zooms what the view shows in or out, as a
    // map does under one finger (2026-12-21: "single tap and follow by a drag up or down.
    // the length of drag is the zoom amount. Down is zoom in, up is zoom out"): the press
    // within DOUBLE_TAP_MS and DOUBLE_TAP_PX of the tap, its drag more down or up than
    // across once past TAP_SLOP_PX, the zoom times e to the pixels it has gone down times
    // ZOOM_DRAG_PER_PX -- 100 px down about 2.7 times, 100 px up back to about a third --
    // around the point it was pressed at, and held where it is let go.
    const ZOOM_DRAG_PER_PX = 0.01;
    // Zoomed in, a drag let go of while moving glides on and slows (2026-12-21: "some
    // momentum so I can flick drag the full screen image when zoomed in"): at the speed of
    // the drag's last PAN_SAMPLE_MS, PAN_MOST_SPEED at most -- none when it was held still
    // PAN_STALE_MS before it was let go, or went slower than PAN_FLICK_SPEED pixels a
    // millisecond -- losing PAN_FRICTION of it a millisecond, until under PAN_STOP_SPEED,
    // and at an edge that way: about a second from a fast flick.
    const PAN_SAMPLE_MS = 100;
    const PAN_STALE_MS = 80;
    const PAN_FLICK_SPEED = 0.15;
    const PAN_FRICTION = 0.004;
    const PAN_STOP_SPEED = 0.05;
    const PAN_MOST_SPEED = 5;
    // A picture or video attached to your next message from the full-screen view is ringed
    // for a moment around what it shows, and the ring goes by itself (2026-12-21: "If it's
    // going to show up, it needs to go away on its own, or only show up when I perform an
    // action that attaches that image"): one opened while attached already is drawn as any.
    const ATTACHED_RING_MS = 1200;
    const RING_FADE_MS = 300;
    // A Conversation+ thread whose work waits while another conversation's message goes
    // first (mc_llm_conversation_ops.HELD_TEXT, its reply's status) -- and its pictures'
    // (mc_plus_jobs.HELD_STATUS, `held` on each job): opened again, it goes on.
    const HELD_REPLY = "Paused: a message in another conversation goes first";
    // What a macro made, by its address (mc_plus_jobs.output_url): its job and its place.
    const OUTPUT_ADDRESS = /\/plus\/output\/([^/?#]+)\/(\d+)(?:[?#]|$)/;
    // The room's open thread, per character, kept by this browser (its bank).
    const ROOM_THREAD_KEY = "plus-room-thread:";
    // Whether this browser shows the strip over the room's composer.
    const STRIP_KEY = "plus-strip";
    // How often the strip is asked again while a branch of its conversation is still
    // making a picture or a video, or after it could not be read.
    const STRIP_AGAIN_MS = 4000;
    // How long Go to message waits for the thread it goes to to be drawn.
    const GO_WAIT_MS = 8000;
    // What the room says once a command has taken it to a branch of its own.
    /** A bank's threads as families -- a thread and its branches -- in the bank's order:
     *  `[{thread, members}]`, `thread` the one ``open`` where it is of that family, else
     *  the one that changed last. */
    function families(threads, open) {
        const found = new Map();
        (Array.isArray(threads) ? threads : []).forEach((thread) => {
            if (!thread) return;
            const family = String(thread.family || thread.thread_id || "");
            if (!found.has(family)) found.set(family, []);
            found.get(family).push(thread);
        });
        return Array.from(found.values()).map((members) => ({members,
            thread: members.find((one) => String(one.thread_id) === open)
                || members.reduce((best, one) =>
                    ((Number(one.updated) || 0) > (Number(best.updated) || 0) ? one : best))}));
    }

    /** Each family once (:func:`families`). */
    function onePerFamily(threads, open) {
        return families(threads, open).map((family) => family.thread);
    }

    const BRANCHED = {
        branch: "A branch of the thread, from that message.",
        continue: "Carried on in a branch: \u2039 \u203a beside the reply goes back.",
        regenerate: "Written again: \u2039 \u203a beside the reply goes back to the one before.",
        resend_from_user: "Sent again: \u2039 \u203a beside your message goes back to the one before.",
    };
    // What an edit of your message does, said before it is done (2026-12-25: "I don't want
    // the conversation that took place after to disapear, instead, treat it the same as if
    // I told the LLM to 'retry'").
    const EDIT_WARNING = "Your message as it is now, and everything after it, is kept: \u2039 \u203a beside it "
        + "switches between the two.";
    // The room's text sizes, as its Aa keeps them (mc_text_size.js).
    const TEXT_SIZE_VIEW = "plus";
    const STRIP_PATHS = ["M4 4h6.5v6.5H4z", "M13.5 4H20v6.5h-6.5z", "M4 13.5h6.5V20H4z",
                         "M13.5 13.5H20V20h-6.5z"];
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

    function strokeIcon(doc, paths) {
        const svg = doc.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("width", "18");
        svg.setAttribute("height", "18");
        svg.setAttribute("aria-hidden", "true");
        paths.forEach((d) => {
            const path = doc.createElementNS(SVG_NS, "path");
            path.setAttribute("d", d);
            path.setAttribute("fill", "none");
            path.setAttribute("stroke", "currentColor");
            path.setAttribute("stroke-width", "2");
            path.setAttribute("stroke-linecap", "round");
            path.setAttribute("stroke-linejoin", "round");
            svg.appendChild(path);
        });
        return svg;
    }

    /** The strip's toggle: four tiles, drawn as the paperclip is drawn. */
    function stripIcon(doc) {
        return strokeIcon(doc, STRIP_PATHS);
    }

    /** ‹ or › on a message's ways. */
    function turnIcon(doc, back) {
        return strokeIcon(doc, [back ? "M15 5l-7 7 7 7" : "M9 5l7 7-7 7"]);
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

    /** This browser's word for `name`, kept per WebUI address; `fallback` where
     *  storage refuses (a private window, blocked site data). */
    function stored(name, fallback) {
        try {
            const found = window.localStorage.getItem("forge-assistant:" + (basePath() || "/") + ":" + name);
            return found === null ? fallback : found;
        } catch (error) {
            return fallback;
        }
    }

    function keep(name, value) {
        try {
            window.localStorage.setItem("forge-assistant:" + (basePath() || "/") + ":" + name, String(value));
        } catch (error) { /* kept for this page only */ }
    }

    /** Whether the gallery's top-left zone saves into a folder on this machine, as
     *  the Settings page says now (Model Chain: Gallery Quadrant). Forge's settings
     *  are its script.js's `let opts`, which every classic script on the page
     *  shares and which is never a property of `window` -- read by its name, as
     *  the Gallery Quadrant's script reads it. */
    function savesToFolder() {
        return forgeSetting(QUADRANT_DESTINATION, "") === QUADRANT_FOLDER;
    }

    /** A setting of Forge's Settings page as the page has it now, `fallback` when it has
     *  none (see `savesToFolder`). */
    function forgeSetting(name, fallback) {
        let settings = null;
        try {
            // eslint-disable-next-line no-undef
            settings = typeof opts === "undefined" ? null : opts;
        } catch (error) {
            settings = null;
        }
        if (!settings || typeof settings !== "object") return fallback;
        const value = settings[name];
        return value === undefined || value === null ? fallback : value;
    }

    /** `{job, index}` of what a macro made, from the address it is shown by; null for
     *  anything else -- a picture of yours. */
    function outputOf(url) {
        const found = OUTPUT_ADDRESS.exec(String(url || ""));
        return found ? {job: decodeURIComponent(found[1]), index: Number(found[2])} : null;
    }

    /** A file for the browser's downloads, from an address of this page's. */
    function download(doc, href, name) {
        const link = make(doc, "a");
        link.href = href;
        link.download = name;
        link.rel = "noopener";
        link.style.display = "none";
        (doc.body || doc.documentElement).appendChild(link);
        try {
            link.click();
        } finally {
            if (link.parentNode) link.parentNode.removeChild(link);
        }
    }

    /** Whether a press on `event`'s target is a control's: a button, a field, a link. */
    function ownedPress(event) {
        const target = event.target;
        return !!(target && typeof target.closest === "function"
            && target.closest("button, a, input, textarea, select, summary"));
    }

    // A press that became a hold, by the node it was held on (`pressHolds`): never a
    // tap of `onTaps` on the same node as well.
    const heldPresses = new WeakMap();
    const holdsWired = new WeakSet();

    // The press that may still become a hold, or has: `{id, fired, stop}`. A drag that
    // takes the press for its own gives the hold up (`Cards.prototype.wireStrip`).
    let holding = null;

    // A tile's small copy, by its element: how to ask for the whole picture it is of --
    // full screen and a download show the whole one.
    const wholes = new WeakMap();

    /** The address of a small copy of what a card shows (mc_plus_api, ``?small=1``). */
    function smallAddress(url) {
        if (/^(data|blob):/.test(String(url))) return String(url);
        return String(url) + (String(url).indexOf("?") === -1 ? "?" : "&") + "small=1";
    }

    // Full screen's own copies (mc_screen_copy, ``?view=1``): the whole picture at its size,
    // in a fraction of its bytes, so that full screen opens on it rather than on a PNG of
    // several megabytes still on its way (2026-12-29: "opening takes way too long"). They
    // are had before they are asked for: the ones on screen first, then outward from where
    // the reader is in the thread, or from the one full screen shows, one at a time and
    // behind everything the page needs, for as many as VIEWS.bytes holds (2026-12-29: "It
    // just should be the ones near the ones I'm looking at"; "Instead of capping at 50,
    // let's cap it at 500 megabytes"; "Whatever fits"). Another thread's are let go when
    // one is opened ("I only need the stuff fast of the thread I'm currently in"). The
    // original is asked for when the reader zooms in, and for a download or a save.
    const VIEWS = {bytes: 500 * 1024 * 1024};
    const VIEWS_SOON_MS = 250;
    // After a scroll, once the reader has been still this long ("something like a 5-second
    // buffer ... if I scroll, then 5 seconds after, then only then"; then "Make that 2
    // seconds actually").
    const VIEWS_SCROLLED_MS = 2000;
    const VIEWS_REFUSED = 3;             // this many in a row that could not be had: no more
    const RING_EACH_WAY = 5;             // full screen's ring is these: the rest come quietly
    const SLOW_OPEN_MS = 1000;           // an opening that took this long is said in the log
    const FRAMES_WATCHED_MS = 20000;
    const views = new Map();             // address -> its promise of a blob URL
    const viewBytes = new Map();         // address -> how much it takes, once it is here
    let viewOrder = new Map();           // address -> how near the reader it is, 0 the nearest
    let viewsRun = 0;
    let viewsThread = "";

    /** `url`'s copy for full screen, `soon` when the reader is waiting for it; the picture
     *  itself where the page holds it already, or the store has no way to ask for a copy. */
    function viewOf(store, url, soon) {
        const address = String(url || "");
        const whole = store.pictures && typeof store.pictures.has === "function" && store.pictures.has(address);
        if (!address || whole || /^(data|blob):/.test(address) || typeof store.fetchPicture !== "function") {
            return store.picture(address);
        }
        let found = views.get(address);
        if (found) {
            views.delete(address);
            views.set(address, found);
            if (soon && typeof store.hurryPicture === "function") store.hurryPicture(viewAddress(address));
            return found;
        }
        found = soon ? store.fetchPicture(viewAddress(address), true)
            : store.fetchPicture(viewAddress(address), false, {later: true});
        views.set(address, found);
        found.then((made) => {
            if (views.get(address) !== found) return;
            viewBytes.set(address, typeof store.pictureBytes === "function" ? store.pictureBytes(made) : 0);
            keepViews(store, address);
        }, () => {
            if (views.get(address) === found) views.delete(address);
        });
        return found;
    }

    /** What is held brought back under VIEWS.bytes, the farthest from the reader first;
     *  never `latest`, which was asked for now. */
    function keepViews(store, latest) {
        let held = 0;
        viewBytes.forEach((bytes) => { held += bytes; });
        if (held <= VIEWS.bytes) return;
        const far = (address) => (viewOrder.has(address) ? viewOrder.get(address) : Infinity);
        Array.from(viewBytes.keys()).filter((address) => address !== latest)
            .sort((one, other) => (far(other) > far(one) ? 1 : (far(other) < far(one) ? -1 : 0)))
            .some((address) => {
                // The one that filled it stays (`loadViews`), or it came and went for ever.
                if (held - viewBytes.get(address) < VIEWS.bytes) return true;
                held -= viewBytes.get(address);
                letViewGo(store, address);
                return false;
            });
    }

    function viewAddress(url) {
        return url + (url.indexOf("?") === -1 ? "?" : "&") + "view=1";
    }

    function letViewGo(store, address) {
        const gone = views.get(address);
        views.delete(address);
        viewBytes.delete(address);
        if (gone) {
            gone.then((made) => {
                if (typeof store.letPictureGo === "function") store.letPictureGo(made);
            }, () => undefined);
        }
    }

    /** `url`'s video, whole: one at a time (the store's `video`). */
    function videoOf(store, url) {
        return typeof store.video === "function" ? store.video(url) : store.picture(url);
    }

    /** `items` -- `{kind, url}`, the nearest to the reader first -- had one by one until
     *  what is held is VIEWS.bytes: a picture's lighter copy, a video's first frame. Asked
     *  again from where the reader is now, it starts again there. `thread`, whose they are:
     *  another one's are let go. The first `soon` of them go before what the page under
     *  full screen still waits for. `heard(count, address)` as each is asked for and at
     *  the end, `address` "" then. */
    function loadViews(store, items, thread, soon, heard) {
        const mine = viewsRun += 1;
        if (!store || typeof store.fetchPicture !== "function") return;
        const order = [];
        viewOrder = new Map();
        items.forEach((item) => {
            if (!item || !item.url || viewOrder.has(item.url)) return;
            viewOrder.set(item.url, order.length);
            order.push(item);
        });
        if (thread && thread !== viewsThread) {
            viewsThread = thread;
            Array.from(views.keys()).forEach((address) => {
                if (!viewOrder.has(address)) letViewGo(store, address);
            });
        }
        let at = 0;
        let held = 0;
        let refused = 0;
        const next = () => {
            if (mine !== viewsRun) return;
            // Those here already take no turn.
            while (at < order.length && viewBytes.has(order[at].url)) {
                held += viewBytes.get(order[at].url);
                at += 1;
            }
            const item = held < VIEWS.bytes && refused < VIEWS_REFUSED && !document.hidden ? order[at] : null;
            if (heard) heard(at, item ? (item.kind === "video" ? smallAddress(item.url) : viewAddress(item.url)) : "");
            if (!item) return;
            const asked = item.kind === "video" ? store.picture(smallAddress(item.url)) : viewOf(store, item.url, at < soon);
            asked.then(() => {
                refused = 0;
                held += viewBytes.get(item.url) || 0;
            }, () => {
                refused += 1;
            }).then(() => {
                at += 1;
                next();
            });
        };
        next();
    }

    /** `items` from the one at `at` outward: it, the next, the one before, and so on. */
    function outward(items, at) {
        const found = [];
        for (let step = 0; step < items.length; step += 1) {
            if (items[at + step]) found.push(items[at + step]);
            if (step && items[at - step]) found.push(items[at - step]);
        }
        return found;
    }

    // A picture is asked for once it is within two views of being seen, on either side, in
    // the box that scrolls it -- five times what is on screen, the nearest first, and no
    // more (2026-12-29: "load about the content the user is currently viewing up to a limit
    // of 5 times what's on screen") -- and in a reply's row, once the row itself is that near
    // in the conversation: a row far up a long thread asked for its pictures as the thread
    // was opened. One watcher a scrolling box: a watcher of the window alone would see a
    // tile clipped by the conversation as far off however near it is.
    const NEAR_MARGIN = "200%";
    const watchers = new WeakMap();
    const loaders = new WeakMap();
    const scrollers = new WeakMap();
    const WAIT_FRAMES = 120;

    /** The nearest box that scrolls `node`, across shadow roots; null for the window. */
    function scrollerOf(node) {
        const holder = node.parentNode;
        if (holder && scrollers.has(holder)) return scrollers.get(holder);
        let at = holder;
        let found = null;
        while (at) {
            if (at.nodeType === 11) {
                at = at.host || null;
                continue;
            }
            if (at.nodeType !== 1) break;
            const win = (at.ownerDocument && at.ownerDocument.defaultView) || window;
            const style = win.getComputedStyle(at);
            if (/(auto|scroll|overlay)/.test(style.overflowY + " " + style.overflowX)) {
                found = at;
                break;
            }
            at = at.parentNode;
        }
        if (holder) scrollers.set(holder, found);
        return found;
    }

    function watcherFor(win, root) {
        const key = root || win;
        let watcher = watchers.get(key);
        if (!watcher) {
            watcher = new win.IntersectionObserver((entries) => {
                // The farthest first: of what is waiting, the last asked for comes first
                // (the store's line), so what is in view does.
                entries.filter((entry) => entry.isIntersecting)
                    .map((entry) => ({entry, far: farFrom(entry)}))
                    .sort((one, other) => other.far - one.far).forEach(({entry}) => {
                        watcher.unobserve(entry.target);
                        const pending = loaders.get(entry.target) || [];
                        loaders.delete(entry.target);
                        pending.forEach((load) => load());
                    });
            }, {root: root || null, rootMargin: NEAR_MARGIN});
            watchers.set(key, watcher);
        }
        return watcher;
    }

    /** How far what `entry` watches is from the middle of the box it is watched in. */
    function farFrom(entry) {
        const box = entry.boundingClientRect;
        const root = entry.rootBounds;
        if (!box || !root) return 0;
        return Math.hypot(box.left + box.width / 2 - root.left - root.width / 2,
                          box.top + box.height / 2 - root.top - root.height / 2);
    }

    function whenNear(node, load) {
        watchNear(node, () => {
            const row = scrollerOf(node);
            if (row && row.isConnected && scrollerOf(row)) watchNear(row, load);
            else load();
        });
    }

    function watchNear(node, load) {
        const win = (node && node.ownerDocument && node.ownerDocument.defaultView) || window;
        if (typeof win.IntersectionObserver !== "function") {
            load();
            return;
        }
        if (loaders.has(node)) {
            loaders.get(node).push(load);
            return;
        }
        loaders.set(node, [load]);
        let frames = 0;
        // Made before it is in the page: watched from the box it lands in.
        const start = () => {
            if (!loaders.has(node)) return;
            if (!node.isConnected) {
                frames += 1;
                if (frames < WAIT_FRAMES) win.requestAnimationFrame(start);
                else loaders.delete(node);
                return;
            }
            watcherFor(win, scrollerOf(node)).observe(node);
        };
        start();
    }

    /** A hold on `node` calls `hold(event)`: a press held still HOLD_MS, or a context
     *  menu, the browser's own menu never shown. Once a press: the context menu a
     *  touch screen sends for the same long press, and the click a mouse's release
     *  makes after it, are that press's. A press that moves first is a swipe or a
     *  scroll, and one on a button, a field or a link is the control's. With
     *  `menu: false` a context menu -- a mouse's right button, or what a remote sends
     *  for two fingers -- is no hold: the browser's menu is still never shown, and a
     *  press held still is the only way (2026-12-21, full screen: "This gesture
     *  collides with two finger drag to scroll, when remote!"). */
    function pressHolds(node, hold, options) {
        const byMenu = !(options && options.menu === false);
        if (!node || typeof hold !== "function" || holdsWired.has(node)) return;
        holdsWired.add(node);
        let down = null;
        let firedAt = 0;
        let swallow = false;
        const stop = () => {
            if (down && down.timer) window.clearTimeout(down.timer);
            down = null;
        };
        const fire = (event) => {
            firedAt = Date.now();
            swallow = true;
            if (down) heldPresses.set(node, down.id);
            if (down && holding && holding.id === down.id) holding.fired = true;
            try {
                hold(event);
            } catch (error) {
                console.warn("Conversation+: a hold could not be answered", error);
            }
        };
        node.addEventListener("pointerdown", (event) => {
            stop();
            swallow = false;
            heldPresses.delete(node);
            if ((event.button && event.button !== 0) || ownedPress(event)) return;
            const press = {id: event.pointerId, x: event.clientX, y: event.clientY, timer: 0};
            press.timer = window.setTimeout(() => {
                press.timer = 0;
                if (down === press) fire(event);
            }, HOLD_MS);
            down = press;
            holding = {id: press.id, fired: false, stop};
        });
        node.addEventListener("pointermove", (event) => {
            if (!down || event.pointerId !== down.id) return;
            if (Math.hypot(event.clientX - down.x, event.clientY - down.y) > TAP_SLOP_PX) stop();
        });
        node.addEventListener("pointerup", (event) => {
            if (down && event.pointerId === down.id) stop();
        });
        node.addEventListener("pointercancel", stop);
        // Nor is it a hold.
        node.addEventListener("wheel", stop, {passive: true});
        node.addEventListener("contextmenu", (event) => {
            if (ownedPress(event)) return;
            event.preventDefault();
            event.stopPropagation();
            // A touch screen's long press goes on to its own timer.
            if (!byMenu) return;
            if (Date.now() - firedAt < HOLD_TAIL_MS) return;
            if (down && down.timer) {
                window.clearTimeout(down.timer);
                down.timer = 0;
            }
            fire(event);
        });
        node.addEventListener("click", (event) => {
            if (!swallow) return;
            swallow = false;
            event.preventDefault();
            event.stopPropagation();
        }, true);
        // A finger held on a picture is ours, not the browser's callout or a selection.
        node.style.setProperty("-webkit-touch-callout", "none");
        node.style.setProperty("-webkit-user-select", "none");
        node.style.setProperty("user-select", "none");
    }

    // The press and the tap a double tap is counted from, for the whole page. While
    // pictures are being made, what a tap lands on can be drawn again between the press
    // and its release, or between the two taps of a double tap -- a run ended, its card
    // or the row of runs made again -- and the new element shows the same picture: a
    // press or a tap on one counts on the other when both say the same `key` (2026-12-13:
    // "when I double tap an image sometimes to expand it, usually during multiple images
    // being created, I still get a jump in the scroll").
    let tapDown = null;
    let tapLast = null;

    function sameTapped(was, node, key) {
        return was.node === node || (!!key && was.key === key);
    }

    /** Whether a tap is under way: a press not let go yet, or a tap a second may still
     *  follow. What is under it is left where it is meanwhile (`settleStrips`). */
    function tapping() {
        const now = Date.now();
        return !!(tapDown && now - tapDown.at <= TAP_DOWN_MS)
            || !!(tapLast && !tapLast.done && now - tapLast.at <= DOUBLE_TAP_MS);
    }

    // A press let go of anywhere -- dragged off the picture, say -- is over.
    const tapWindows = new WeakSet();

    function watchTapEnds(win) {
        if (!win || tapWindows.has(win)) return;
        tapWindows.add(win);
        const ended = (event) => {
            const was = tapDown;
            if (!was || was.id !== event.pointerId) return;
            // After the press's own element has heard it.
            win.setTimeout(() => {
                if (tapDown === was) tapDown = null;
            }, 0);
        };
        win.addEventListener("pointerup", ended, true);
        win.addEventListener("pointercancel", ended, true);
    }

    /** The tap on `node` that the press `event` follows -- within DOUBLE_TAP_MS of it and
     *  DOUBLE_TAP_PX of where it landed -- with that tap's own answer (`single`) given up:
     *  the press is its double tap, a drag, a hold or a tap of its own, never the first
     *  tap's as well. False when it follows none. */
    function tapFollowed(node, event) {
        const last = tapLast;
        if (!last || last.done || last.node !== node || Date.now() - last.at > DOUBLE_TAP_MS) return false;
        if (Math.hypot(event.clientX - last.x, event.clientY - last.y) > DOUBLE_TAP_PX) return false;
        window.clearTimeout(last.timer);
        last.timer = 0;
        return true;
    }

    /** One tap and two on `node`: `now(event)` first, when given -- a tap it answers
     *  (true) is that and nothing more -- else `single(event)` once no second has followed
     *  within DOUBLE_TAP_MS (only when given), `double(event)` on the second, and
     *  `hold(event)` on a hold (`pressHolds`), which is never a tap as well. A
     *  press that moves is a drag, never a tap; one on a button, a field or a link
     *  is the control's. The browser's own double click is never taken: it would
     *  be a video's full screen, or a selection of words. `key`, a string or a
     *  function, is what the node shows: a node drawn again in its place with the
     *  same key takes over its press and its taps (`tapDown`, `tapLast`). `ready()` is
     *  told as each press lands, before it is known what it will be. `quick`: a tap acts
     *  at once, where a second one would do the same. */
    function onTaps(node, handlers) {
        const keyOf = () => String((typeof handlers.key === "function" ? handlers.key() : handlers.key) || "");
        watchTapEnds(node.ownerDocument && node.ownerDocument.defaultView);
        node.addEventListener("pointerdown", (event) => {
            tapDown = (event.button && event.button !== 0) || ownedPress(event) ? null
                : {node, key: keyOf(), id: event.pointerId, x: event.clientX, y: event.clientY, at: Date.now()};
            if (tapDown && typeof handlers.ready === "function") handlers.ready();
        });
        node.addEventListener("pointercancel", () => {
            if (tapDown && tapDown.node === node) tapDown = null;
        });
        // A press the wheel turned under -- a remote's two fingers scrolling -- is no tap.
        node.addEventListener("wheel", () => {
            if (tapDown && tapDown.node === node) tapDown = null;
        }, {passive: true});
        node.addEventListener("pointerup", (event) => {
            const key = keyOf();
            const was = tapDown;
            if (!was || was.id !== event.pointerId || !sameTapped(was, node, key)) return;
            tapDown = null;
            if (heldPresses.get(was.node) === event.pointerId || heldPresses.get(node) === event.pointerId) {
                heldPresses.delete(was.node);
                heldPresses.delete(node);
                tapLast = null;
                return;
            }
            if (Math.hypot(event.clientX - was.x, event.clientY - was.y) > TAP_SLOP_PX) return;
            const now = Date.now();
            const last = tapLast;
            if (last && !last.done && sameTapped(last, node, key) && now - last.at <= DOUBLE_TAP_MS
                && Math.hypot(event.clientX - last.x, event.clientY - last.y) <= DOUBLE_TAP_PX) {
                last.done = true;
                window.clearTimeout(last.timer);
                tapLast = null;
                handlers.double(event);
                return;
            }
            // A tap too far from the one before on the same picture takes its place.
            if (last && !last.done && sameTapped(last, node, key)) {
                last.done = true;
                window.clearTimeout(last.timer);
            }
            const tapped = {node, key, at: now, x: event.clientX, y: event.clientY, timer: 0, done: false};
            tapLast = tapped;
            if (typeof handlers.single !== "function") return;
            if (handlers.quick) {
                tapped.done = true;
                tapLast = null;
                handlers.single(event);
                return;
            }
            tapped.timer = window.setTimeout(() => {
                if (tapped.done) return;
                tapped.done = true;
                if (tapLast === tapped) tapLast = null;
                handlers.single(event);
            }, DOUBLE_TAP_MS);
        });
        node.addEventListener("dblclick", (event) => {
            event.preventDefault();
            event.stopPropagation();
        });
        if (typeof handlers.hold === "function") pressHolds(node, handlers.hold, {menu: handlers.menu});
    }

    // What a hold on a picture or video does, by the element that shows it -- a card's,
    // or a message's -- so the full-screen view of it can do the same:
    // `{attach() -> "attached" | "taken off" | "", attached() -> bool, word}`.
    const attachers = new WeakMap();

    /** A small copy of what `media` shows, as a data address: the chip's picture, which
     *  no cache can take back. "" while there is nothing to draw yet. */
    function thumbOf(media) {
        try {
            const doc = media.ownerDocument;
            const video = media.tagName === "VIDEO";
            const width = video ? media.videoWidth : media.naturalWidth;
            const height = video ? media.videoHeight : media.naturalHeight;
            if (!width || !height || (video && media.readyState < 2)) return "";
            const scale = Math.min(1, THUMB_SIDE / Math.max(width, height));
            const canvas = doc.createElement("canvas");
            canvas.width = Math.max(1, Math.round(width * scale));
            canvas.height = Math.max(1, Math.round(height * scale));
            canvas.getContext("2d").drawImage(media, 0, 0, canvas.width, canvas.height);
            return canvas.toDataURL("image/jpeg", 0.82);
        } catch (error) {
            return "";
        }
    }

    function newId() {
        return typeof NS.uuid === "function" ? NS.uuid()
            : "attached-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2);
    }

    /** The draft key of the conversation `view` is on, as the store keys its drafts. */
    function draftKeyOf(view) {
        const selection = (view && view.selection) || {};
        return typeof NS.conversationKey === "function"
            ? NS.conversationKey(selection.character, selection.thread)
            : keyOf(selection.character, selection.thread);
    }

    /** Every picture, or the video, a draft carries, the first first
     *  (forge_assistant_store.js: `attachment`, then `more`). */
    function attachedTo(draft) {
        return [draft.attachment].concat(draft.more || []).filter(Boolean);
    }

    /** What is said when a message would carry more pictures than the server
     *  takes in one: the store refuses the ninth (2026-12-10, several pictures
     *  in one message). */
    const TOO_MANY_PICTURES = "A message carries at most 8 pictures.";

    /** "@image.3", "@video.2": what one of the thread's own is called. */
    function mediaWord(ref) {
        return "@" + (ref && ref.kind === "video" ? "video" : "image") + "." + (Number(ref && ref.number) || 0);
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

    /** What a reply says, as it is shown: its words, its calls and result lines left to
     *  its gallery. A call left open shows the words after its opening as they are --
     *  the server closes it there once the reply is saved (mc_plus.settle) -- and while a
     *  reply is being written the last call, or tool call, is one still arriving, and
     *  nothing of it is shown, so markup never flickers through. */
    function shownText(text, provisional) {
        // A call is its reply's gallery, never a line of the reply (2026-12-21: the bare
        // `@moss.image` lines are dropped).
        let shown = String(text || "").replace(CALL, "");
        shown = shown.replace(RESULT_LINE, "");
        if (provisional) {
            let open = -1;
            const found = /<macro\b/gi;
            for (let seen = found.exec(shown); seen; seen = found.exec(shown)) open = seen.index;
            const tool = shown.search(TOOL_OPEN);
            if (open !== -1 && open > tool) {
                shown = shown.slice(0, open);
            } else if (tool !== -1) {
                shown = shown.slice(0, tool) + "…";
            } else {
                const tail = /<(?:m(?:a(?:c(?:r(?:o)?)?)?)?|t(?:o(?:o(?:l(?:_(?:c(?:a(?:l(?:l)?)?)?)?)?)?)?)?)?$/i.exec(shown);
                if (tail) shown = shown.slice(0, tail.index);
            }
        }
        shown = shown.replace(OPEN_TAG, "").replace(/<macro\b[^<>]*$/i, "");
        return shown.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n").trim();
    }

    /** A reply's words with neither its calls nor its result lines: what a prompt
     *  box is handed from it (the panel's Send to prompt, the studio's Use). */
    function promptText(text) {
        return String(text || "").replace(CALL, "").replace(OPEN_TAG, "").replace(RESULT_LINE, "")
            .replace(/\n{3,}/g, "\n\n").replace(/[ \t]+\n/g, "\n").trim();
    }

    /** A message's words but for the lines that say what its macros made, which its thread
     *  gains one by one as they come (the room's `sameMessage`). */
    function withoutResults(text) {
        return String(text || "").replace(RESULT_LINE, "").replace(/\s+$/, "");
    }

    /** A row of a thread as one string, kept with the row: it is the same object until the
     *  thread is read again, and then mostly says the same. */
    const rowMarks = new WeakMap();

    function rowMark(row) {
        let mark = rowMarks.get(row);
        if (mark === undefined) {
            mark = JSON.stringify(row);
            rowMarks.set(row, mark);
        }
        return mark;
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
        // A LoRA's or an attachment's name holds what a macro's cannot: a space after
        // an opening quote, brackets, a plus.
        const lora = LORA_QUERY.exec(before);
        if (lora) {
            const start = before.length - lora[2].length - 1;
            // "@.5" right after a LoRA is its strength being typed.
            if (lora[2].charAt(0) === "." && /^\d+$/.test(lora[3]) && LORA_BEFORE.test(before.slice(0, start))) {
                return null;
            }
            return {query: (LORA_WORD + "." + lora[3]).toLowerCase(), start};
        }
        const named = ATTACH_QUERY.exec(before);
        if (named) return {query: named[2].toLowerCase(), start: before.length - named[2].length - 1};
        const found = AT_QUERY.exec(before);
        if (!found) return null;
        return {query: found[2].toLowerCase(), start: before.length - found[2].length - 1};
    }

    /** The @ list's rows for `query`: macros first (a name that starts with it before
     *  one that only holds it), then the conversation's pictures and videos. */
    function atMatches(query, macros, references, whole) {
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
        // "@krea.photo." goes on to ".update": what its last run in this thread used, saved
        // into it (2026-12-11: "If i type "@krea.photo.update" that should update the macro
        // to the last run"; 2026-12-12: "all of the settings should be capable of being
        // recorded as default by .update") -- its size, its LoRAs, the settings the call
        // changed and a seed it fixed. Every macro's, WanGP's too.
        const dot = wanted.lastIndexOf(".");
        if (dot > 0) {
            const base = wanted.slice(0, dot);
            const typed = wanted.slice(dot + 1);
            const macro = (macros || []).find((one) => String(one.name || "") === base);
            // ".new" after it saves what it runs here as a new macro of yours (mc_plus_new).
            if (macro && NEW_WORD.indexOf(typed) === 0) {
                rows.unshift({name: base + "." + NEW_WORD, kind: "macro-new", detail: NEW_DETAIL});
            }
            if (macro && UPDATE_WORD.indexOf(typed) === 0) {
                rows.unshift({name: base + "." + UPDATE_WORD, kind: "macro-update",
                              detail: "Save its last run here into it, and send nothing"});
            }
        }
        (references || []).forEach((reference) => {
            if (!wanted || reference.name.indexOf(wanted) === 0) rows.push(reference);
        });
        // `whole`: every row, ranked and cut by the list (`likeliest`).
        return whole ? rows : rows.slice(0, AT_MOST);
    }

    // @deepvision (mc_llm_deep_vision): the model looks closer at a picture before it
    // answers, choosing its own tools, or the one a message names.
    const DEEP_WORD = "deepvision";
    const DEEP_TOOLS = [
        ["", "Look closer at a picture before answering"],
        ["zoom", "Look closer by enlarging a part of the picture"],
        ["scan", "Look closer at every part of the picture"],
        ["compare", "Look at two pictures side by side"],
        ["colors", "Measure the colours of a picture or a part of it"],
        ["frame", "Look at one frame of a video"],
        ["check", "Look for what went wrong in a made picture"],
        ["layout", "Write a layout and a prompt that match the picture"],
    ];
    // Enhanced deep vision's own (docs/30-spatial.md §9): listed only while its switch
    // in ⚙ Settings is on, since off they do nothing but say so.
    const SPATIAL_TOOLS = [
        ["pose", "Work out each person's pose again and keep it in the picture's notes"],
        ["depth", "Work out the picture's depth again and keep its map in the notes"],
        ["spatial", "Pose, depth and each person in 3D, kept in the picture's notes"],
        ["rotate", "Turn the person or give them a new pose in 3D, for the answer or its prompt"],
    ];
    const SPATIAL_FRESH_MS = 60000;
    const spatialState = {on: false, at: 0, loading: null, listeners: new Set()};

    /** The switch as the server has it, asked again a minute after. */
    function loadSpatial(force) {
        if (spatialState.loading) return spatialState.loading;
        if (!force && spatialState.at && Date.now() - spatialState.at < SPATIAL_FRESH_MS) {
            return Promise.resolve(spatialState);
        }
        spatialState.loading = api("/spatial").then((found) => {
            noteSpatial(found);
            return spatialState;
        }, () => {
            // Not asked again on every key: a minute from now.
            spatialState.at = Date.now();
            return spatialState;
        }).finally(() => { spatialState.loading = null; });
        return spatialState.loading;
    }

    function noteSpatial(found) {
        if (!found) return;
        spatialState.on = !!found.on;
        spatialState.at = Date.now();
        spatialState.listeners.forEach((listener) => {
            try { listener(found); } catch (error) { /* a listener's trouble is its own */ }
        });
    }

    /** The @ list's rows for @deepvision and its tools, for a query that starts it. */
    function deepMatches(query) {
        const wanted = String(query || "").toLowerCase();
        if (!wanted) return [];
        const rows = [];
        DEEP_TOOLS.concat(spatialState.on ? SPATIAL_TOOLS : []).forEach(([tool, detail]) => {
            const name = DEEP_WORD + (tool ? "." + tool : "");
            if (name.indexOf(wanted) === 0) rows.push({name: name, kind: "deep", detail: detail});
        });
        return rows;
    }

    // @token (mc_plus.tokens_line): the prompts of the pictures and videos the message
    // names or carries, counted -- tokens, words, characters -- and given to the model
    // with the message. A message that asks about tokens without it is counted too.
    const TOKEN_WORD = "token";

    /** The @ list's row for @token, for a query that starts it. */
    function tokenMatches(query) {
        const wanted = String(query || "").toLowerCase();
        return wanted && TOKEN_WORD.indexOf(wanted) === 0
            ? [{name: TOKEN_WORD, kind: "tool", detail: "Count the tokens of a picture's or video's prompt"}]
            : [];
    }

    // @upscale (mc_plus_upscale.py): SeedVR2 on a picture of the conversation, the
    // model choosing it from what you say, or the one written after it.
    const UPSCALE_WORD = "upscale";

    /** The @ list's rows for @upscale: the word itself, and after its dot the
     *  conversation's pictures, newest first -- "@upscale.2" and "@upscale.image2" find
     *  @upscale.image.2. */
    function upscaleMatches(query, references) {
        const wanted = String(query || "").toLowerCase();
        const prefix = UPSCALE_WORD + ".";
        if (wanted.indexOf(prefix) !== 0) {
            return wanted && UPSCALE_WORD.indexOf(wanted) === 0
                ? [{name: UPSCALE_WORD, kind: "tool", detail: "Make a picture larger and sharper, or to 4mp; add . to pick one"}]
                : [];
        }
        const rest = wanted.slice(prefix.length).replace(/^image(?=\d)/, "image.").replace(/^(?=\d)/, "image.");
        return (references || []).filter((one) => /^image\.\d/.test(one.name) && one.name.indexOf(rest) === 0)
            .map((one) => ({name: prefix + one.name, kind: "tool", detail: "Make it larger \u00b7 " + one.detail}));
    }

    // @edit, @mask and @concatenate (mc_plus_edit.py, mc_plus_mask.py, mc_plus_concatenate.py):
    // exact changes to a picture, a part of one outlined for an edit or a macro to keep to or cut
    // out, and several joined into one.
    const EDIT_WORD = "edit";
    const MASK_WORD = "mask";
    const SHEET_WORD = "concatenate";
    const SHEET_TOOLS = [
        ["horizontal", "Join pictures side by side, at the first one's height"],
        ["vertical", "Stack pictures, at the first one's width"],
        ["upscale.horizontal", "Side by side, SeedVR2 making small ones larger"],
        ["upscale.vertical", "Stacked, SeedVR2 making small ones larger"]];
    const EDIT_TOOLS = [
        ["scale", "Smaller or larger: 50%, to 0.5mp, to 1024 wide"],
        ["crop", "Keep a part: to the face, 1:1, 10%, left half"],
        ["rotate", "Turn it: 90, 90 left, 5"],
        ["flip.horizontal", "Mirror it, left to right"],
        ["flip.vertical", "Turn it over, top to bottom"],
        ["pad", "Add room round it: 10%, 200 px, 16:9, white"],
        ["blur", "Blur it: 20%, or 20% outside @mask the jacket"],
        ["sharpen", "Sharpen it: 20%"],
        ["noise", "Add noise: 10%"],
        ["brightness", "Lighter or darker: 20%, -20%"],
        ["contrast", "More or less contrast: 20%, -20%"],
        ["saturation", "Stronger or weaker colours: 20%, -20%"],
        ["warmth", "Warmer or cooler: 20%, -20%"],
        ["grayscale", "Take its colours away"]];
    const MASK_TOOLS = [
        ["", "Outline a part of a picture: the jacket"],
        ["cutout.fit", "Cut something out and crop to it: the dog, on white or transparent"],
        ["cutout", "Cut something out, left where it was: the dog"],
        ["invert", "Everything but the mask: @mask.1"],
        ["grow", "Make a mask larger: 10 @mask.1"],
        ["shrink", "Make a mask smaller: 10 @mask.1"],
        ["soften", "Soften a mask's edge: 10 @mask.1"]];

    /** The @ list's rows for @edit, @mask and @concatenate: the word to go on from, then its tools, and a
     *  conversation's masks by number, newest first. */
    function editMatches(query, jobs) {
        const wanted = String(query || "").toLowerCase();
        if (!wanted) return [];
        if (EDIT_WORD.indexOf(wanted) === 0) {
            return [{name: EDIT_WORD + ".", kind: "tool-word", detail: "Scale, crop, blur, add noise and more, at once"}];
        }
        if (SHEET_WORD.indexOf(wanted) === 0) {
            return [{name: SHEET_WORD + ".", kind: "tool-word", detail: "Join pictures into one, side by side or stacked"}];
        }
        if (wanted.indexOf(SHEET_WORD + ".") === 0) {
            return SHEET_TOOLS.map(([tool, detail]) => ({name: SHEET_WORD + "." + tool, kind: "tool", detail: detail}))
                .filter((row) => row.name.indexOf(wanted) === 0);
        }
        if (MASK_WORD.indexOf(wanted) !== 0 && wanted.indexOf(MASK_WORD + ".") !== 0) {
            return EDIT_TOOLS.map(([tool, detail]) => ({name: EDIT_WORD + "." + tool, kind: "tool", detail: detail}))
                .filter((row) => row.name.indexOf(wanted) === 0);
        }
        const made = [];
        (jobs || new Map()).forEach((job) => {
            if (job && job.state === "done" && job.mask) made.push(job.mask);
        });
        const kept = made.sort((a, b) => b.number - a.number).slice(0, 4)
            .map((mask) => ({name: MASK_WORD + "." + mask.number, kind: "tool", detail: "The mask of " + (mask.of || "a picture")}));
        return MASK_TOOLS.map(([tool, detail]) => ({name: MASK_WORD + (tool ? "." + tool : ""), kind: "tool", detail: detail}))
            .concat(kept).filter((row) => row.name.indexOf(wanted) === 0);
    }

    /** What a job's tiles show: what it made, and after it its mask, which is none of the
     *  conversation's pictures (`mc_plus_jobs.describe`). */
    function shownOf(job) {
        const made = (job && job.outputs) || [];
        const mask = job && job.mask;
        return mask && mask.url ? made.concat([{kind: "mask", url: mask.url, number: mask.number,
                                                width: mask.width, height: mask.height}]) : made;
    }

    /** "@image.3", "@video.1" or "@mask.2": how a message names what a job made. */
    function wordOf(output) {
        const kind = output.kind === "video" || output.kind === "mask" ? output.kind : "image";
        return "@" + kind + "." + (output.number || "?");
    }

    /** The @ list's rows for your wildcards (2026-12-11: "@wildcard.kangles tells the LLM
     *  a wildcard is in play"): for "@", "@w" or "@wild", the word itself, to go on to a
     *  name; after "@wildcard." the names that start with what follows, then those that
     *  hold it, and for a name written in full its ``.before`` and ``.after`` after it. */
    function wildcardMatches(query, names) {
        const wanted = String(query || "").toLowerCase();
        const prefix = WILDCARD_WORD + ".";
        if (wanted.indexOf(prefix) !== 0) {
            return WILDCARD_WORD.indexOf(wanted) === 0
                ? [{name: prefix, kind: "wildcard-word", detail: "A line from your Wildcards folder"}] : [];
        }
        const rest = wanted.slice(prefix.length).replace(/\.$/, "");
        const starts = [];
        const holds = [];
        (names || []).forEach((name) => {
            const lower = String(name).toLowerCase();
            if (!rest || lower.indexOf(rest) === 0) starts.push(String(name));
            else if (lower.indexOf(rest) !== -1) holds.push(String(name));
        });
        const rows = [];
        starts.concat(holds).forEach((name) => {
            rows.push({name: prefix + name, kind: "wildcard", detail: "A line the model is given"});
            if (rest && name.toLowerCase() === rest) {
                rows.push({name: prefix + name + ".before", kind: "wildcard",
                           detail: "A line put in front of the prompt"});
                rows.push({name: prefix + name + ".after", kind: "wildcard",
                           detail: "A line put after the prompt"});
            }
        });
        return rows.slice(0, AT_MOST);
    }

    /** The Wildcards manager on this page (javascript/mc_wildcards.js), or null. */
    function wildcardManager() {
        const manager = window.mcWildcards;
        return manager && typeof manager.open === "function" ? manager : null;
    }

    /** The @ list's last row after "@wildcard." while the Wildcards manager is on the
     *  page: it opens the manager, where a file is added, seen and changed (2026-12-11:
     *  "A wildcard manager where i can upload, view, edit, and refresh"). */
    function wildcardManageRow(names) {
        return {name: "", kind: "wildcard-manage", label: "Wildcards…",
                detail: (names || []).length ? "See, add and change your wildcard files"
                    : "Your Wildcards folder has no files yet: add one"};
    }

    // What the @ list offers first (mc_plus_history; 2026-12-15: "if I type @d and I've
    // been using layout over and over, it should be the first result closest to the input
    // field in order"): how often your last 50 messages used each tool across every
    // conversation, and each picture and video in this thread, the latest breaking a tie.
    // Asked for with the list, again a while after, for another thread, and after a Send.
    const atHistory = {tools: {}, media: {}, key: null, at: 0, loading: null};

    function loadHistory(view) {
        const selection = (view && view.selection) || {};
        const key = keyOf(selection.character, selection.thread);
        if (atHistory.loading) return atHistory.loading;
        const query = "?character=" + encodeURIComponent(selection.character || "")
            + "&thread=" + encodeURIComponent(selection.thread || "");
        atHistory.loading = api("/history" + query).then((found) => {
            atHistory.tools = (found && found.tools) || {};
            atHistory.media = (found && found.media) || {};
        }).catch(() => null).finally(() => {
            atHistory.key = key;
            atHistory.at = Date.now();
            atHistory.loading = null;
        });
        return atHistory.loading;
    }

    function historyStale(view) {
        const selection = (view && view.selection) || {};
        return atHistory.key !== keyOf(selection.character, selection.thread)
            || Date.now() - atHistory.at >= CATALOG_FRESH_MS;
    }

    /** A row's rank in the history: 0 for one not used lately. */
    function rankOf(row) {
        // A LoRA counts as one however it is written (mc_plus_loras.long_form).
        const name = String((row && (row.used || row.name)) || "").toLowerCase();
        const kept = row && row.kind === "reference" ? atHistory.media : atHistory.tools;
        return Number(kept[name]) || 0;
    }

    /** `rows` most likely first: those used lately by their rank, then the rest as they
     *  came. */
    function likeliest(rows) {
        return rows.map((row, at) => ({row, at, rank: rankOf(row)}))
            .sort((one, other) => (other.rank - one.rank) || (one.at - other.at))
            .map((one) => one.row);
    }

    // The wildcards a message can name: asked for when the @ list needs them and has not
    // asked for a while, so a file added in the Wildcards manager is offered soon after.
    const wildcardNames = {names: [], at: 0, loading: null};

    function loadWildcards() {
        if (wildcardNames.loading) return wildcardNames.loading;
        wildcardNames.loading = api("/wildcards").then((found) => {
            wildcardNames.names = Array.isArray(found && found.names) ? found.names.map(String) : [];
            wildcardNames.at = Date.now();
            return wildcardNames;
        }).catch(() => {
            // Asked again a while after an answer that did not come.
            wildcardNames.at = Date.now();
            return wildcardNames;
        }).finally(() => {
            wildcardNames.loading = null;
        });
        return wildcardNames.loading;
    }

    /** Of `items`, those whose name (`nameOf`) starts with `wanted`, then those that hold
     *  it, ignoring case. */
    function byName(wanted, items, nameOf) {
        const starts = [];
        const holds = [];
        (items || []).forEach((item) => {
            const lower = String(nameOf ? nameOf(item) : item).toLowerCase();
            if (!wanted || lower.indexOf(wanted) === 0) starts.push(item);
            else if (lower.indexOf(wanted) !== -1) holds.push(item);
        });
        return starts.concat(holds);
    }

    /** Of `items`, those whose written name `typed` goes on from with a dot and the start
     *  of "new": "cat.png." and "cat.png.ne" offer "cat.png.new" (mc_plus_new). */
    function newRows(typed, items, nameOf) {
        const wanted = String(typed || "").toLowerCase();
        return (items || []).filter((item) => {
            const name = String(nameOf(item) || "").toLowerCase();
            return name && wanted.indexOf(name + ".") === 0
                && NEW_WORD.indexOf(wanted.slice(name.length + 1)) === 0;
        });
    }

    const OBJECT_DETAIL = {
        text: "Text, read for this reply",
        image: "A picture, shown for this reply",
        video: "A video's first 20 seconds, shown for this reply",
    };

    /** The @ list's rows for your objects folder (2026-12-11: "let's create a new @object
     *  ... to a folder directory on my computer ... I'm actually referencing something"):
     *  for "@", "@o" or "@obj", the word itself, to go on to a file. After "@object."
     *  the files of a kind switched on, by their full names, a picture and a video with
     *  a small copy of it; and the two words that go on, "info." to a picture's or a
     *  video's settings as a macro, "wildcard." to a line of a wildcard file. After
     *  "@object.info." the pictures and videos, and after "@object.wildcard." your
     *  wildcard files, each by its file's name. */
    function objectMatches(query, objects, wildcards, attached) {
        const wanted = String(query || "").toLowerCase();
        const prefix = OBJECT_WORD + ".";
        if (wanted.indexOf(prefix) !== 0) {
            return OBJECT_WORD.indexOf(wanted) === 0
                ? [{name: prefix, kind: "object-word", detail: "A file from your objects folder"}] : [];
        }
        const rest = wanted.slice(prefix.length);
        const info = INFO_WORD + ".";
        const attach = info + ATTACH_WORD + ".";
        const wild = WILDCARD_WORD + ".";
        const files = Array.isArray(objects) ? objects : [];
        const mine = Array.isArray(attached) ? attached : [];
        const rows = [];
        if (rest.indexOf(attach) === 0) {
            // After "@object.info.attach.", what you attached in this thread, its own name
            // in quotes where it holds a space.
            const typed = rest.slice(attach.length);
            // ".new" only after one whose settings were read: one holding none, or still
            // on its way and so read as none yet, has nothing to save.
            newRows(typed, mine.filter((one) => one.info), (one) => written(one.name)).forEach((one) => {
                rows.push({name: prefix + attach + written(one.name) + "." + NEW_WORD, kind: "macro-new",
                           detail: NEW_PICTURE_DETAIL});
            });
            byName(typed.replace(/"/g, "").trim(), mine, (one) => one.name)
                .forEach((one) => {
                    rows.push({name: prefix + attach + written(one.name), kind: "attached", label: one.name,
                               picture: one.url || "", preview: one.preview || "", detail: attachDetail(one)});
                });
            return rows.slice(0, AT_MOST);
        }
        if (rest.indexOf(wild) === 0) {
            byName(rest.slice(wild.length).replace(/\.txt$/, ""), wildcards).forEach((name) => {
                rows.push({name: prefix + wild + name + ".txt", kind: "object",
                           detail: "A line of your Wildcards folder's file, drawn where it stands"});
            });
            return rows.slice(0, AT_MOST);
        }
        const pictures = files.filter((file) => file.kind === "image" || file.kind === "video");
        if (rest.indexOf(info) === 0) {
            newRows(rest.slice(info.length), pictures, (file) => file.name).forEach((file) => {
                rows.push({name: prefix + info + file.name + "." + NEW_WORD, kind: "macro-new",
                           detail: NEW_PICTURE_DETAIL});
            });
            if (mine.length && ATTACH_WORD.indexOf(rest.slice(info.length)) === 0) {
                rows.push({name: prefix + attach, kind: "object-word", detail: ATTACH_WORD_DETAIL});
            }
            byName(rest.slice(info.length), pictures, (file) => file.name).forEach((file) => {
                rows.push({name: prefix + info + file.name, kind: "object", picture: file.url || "",
                           detail: "Its settings, as a macro for this conversation"});
            });
        } else {
            if ((pictures.length || mine.length) && rest && info.indexOf(rest) === 0) {
                rows.push({name: prefix + info, kind: "object-word",
                           detail: "A picture's or a video's settings, as a macro"});
            }
            if (rest && wild.indexOf(rest) === 0) {
                rows.push({name: prefix + wild, kind: "object-word", detail: "A line of a wildcard file"});
            }
        }
        byName(rest, files, (file) => file.name).forEach((file) => {
            rows.push({name: prefix + file.name, kind: "object", picture: file.url || "",
                       detail: OBJECT_DETAIL[file.kind] || ""});
        });
        if (!rest) {
            if (pictures.length || mine.length) {
                rows.push({name: prefix + info, kind: "object-word",
                           detail: "A picture's or a video's settings, as a macro"});
            }
            rows.push({name: prefix + wild, kind: "object-word", detail: "A line of a wildcard file"});
        }
        return rows.slice(0, AT_MOST);
    }

    // The files a message can name: asked for when the @ list needs them and has not
    // asked for a while, so a file put in the folder is offered soon after.
    const objectFiles = {objects: [], at: 0, loading: null};

    function loadObjects() {
        if (objectFiles.loading) return objectFiles.loading;
        objectFiles.loading = api("/objects").then((found) => {
            objectFiles.objects = (Array.isArray(found && found.objects) ? found.objects : [])
                .filter((one) => one && one.name)
                .map((one) => ({name: String(one.name), kind: String(one.kind || ""), url: String(one.url || "")}));
            objectFiles.at = Date.now();
            return objectFiles;
        }).catch(() => {
            objectFiles.at = Date.now();
            return objectFiles;
        }).finally(() => {
            objectFiles.loading = null;
        });
        return objectFiles.loading;
    }

    /** A name as a message writes it after "@forge.lora." or "@object.info.attach.": as
     *  it is, or in quotes before its extension where it holds a space -- "this
     *  lora".safetensors (2026-12-11: "Some lora have a " " space in the name, so its okay
     *  to insert them into the notation in quotes as a string ... the "" are not apart of
     *  the real name") -- which the server reads back as the name. A name with a quote
     *  of its own cannot be quoted, and goes as it is. */
    function written(name) {
        const text = String(name || "");
        return !/[\s@"<>]/.test(text) || text.indexOf('"') !== -1 ? text : quoted(text);
    }

    function quoted(name) {
        const text = String(name || "");
        const dot = text.lastIndexOf(".");
        const ext = dot > 0 ? text.slice(dot) : "";
        return /^\.[A-Za-z0-9]{1,16}$/.test(ext) ? '"' + text.slice(0, dot) + '"' + ext : '"' + text + '"';
    }

    /** A strength as a message writes it: 0.8, -0.5, 1. */
    function weightWords(value) {
        const number = Number(value);
        return isFinite(number) ? String(Math.round(number * 1000) / 1000) : "";
    }

    /** The two letters a LoRA with no picture shows in its place. */
    function initialsOf(name) {
        const words = String(name || "").replace(/\.[A-Za-z0-9]{1,16}$/, "")
            .split(/[\s._\-()[\]]+/).filter(Boolean);
        const first = words[0] || "?";
        return (words.length > 1 ? first.charAt(0) + words[1].charAt(0) : first.slice(0, 2)).toUpperCase();
    }

    const LORA_FAMILIES = {krea2: "Krea 2", moss: "MOSS-Image", sdxl: "SDXL", klein: "Flux.2 Klein 9B", qwen21: "Qwen-Image 2.1",
                           other: "Another model"};

    /** The @ list's rows for Forge's LoRAs (2026-12-11: "As i begin to type, it should work
     *  the same as the extra networks search, render the results list in real time"): for
     *  "@", "@f" or "@forge.l", the word itself, to go on to a name. After "@forge.lora."
     *  the LoRAs whose name holds what follows, or whose folder does, as the extra
     *  networks' search finds them -- those whose name starts with it first -- each with
     *  its picture, its folder, the model it is for and the strength it is added at
     *  unless you give one: its card's Preferred weight, else `fallback`. After a model's
     *  word, "@forge.lora.moss.", the same of that model's LoRAs, which keep the word. */
    function loraMatches(query, loras, fallback) {
        const wanted = String(query || "").toLowerCase();
        const model = LORA_OF_MODEL.exec(wanted);
        const prefix = model ? model[0] : LORA_WORD + ".";
        if (wanted.indexOf(prefix) !== 0) {
            return LORA_WORD.indexOf(wanted) === 0
                ? [{name: prefix, kind: "lora-word", detail: "A Forge LoRA for a macro, at a strength you choose"}]
                : [];
        }
        const rest = wanted.slice(prefix.length).replace(/"/g, "").trim();
        const starts = [];
        const holds = [];
        const folders = [];
        (loras || []).forEach((lora) => {
            const name = String(lora.name || "").toLowerCase();
            const path = (lora.folder ? String(lora.folder).toLowerCase() + "/" : "") + name;
            if (!rest || name.indexOf(rest) === 0) starts.push(lora);
            else if (name.indexOf(rest) !== -1) holds.push(lora);
            else if (path.indexOf(rest) !== -1) folders.push(lora);
        });
        return starts.concat(holds, folders).slice(0, LORA_MOST).map((lora) => {
            const own = lora.weight !== null && lora.weight !== undefined && isFinite(Number(lora.weight));
            const weight = own ? Number(lora.weight) : fallback;
            // A file whose own name begins with a model's word goes in quotes, or it would
            // read as that model's.
            const name = /^(?:krea|moss)\./i.test(lora.name) ? quoted(lora.name) : written(lora.name);
            return {name: prefix + name, kind: "lora", label: String(lora.name),
                    used: LORA_WORD + "." + written(lora.name),
                    picture: String(lora.url || ""), initials: initialsOf(lora.name), weight,
                    detail: [lora.folder ? lora.folder + "/" : "", LORA_FAMILIES[lora.family] || "",
                             "strength " + weightWords(weight)].filter(Boolean).join(" · ")};
        });
    }

    /** The rows that go on to one model's LoRAs, for "@forge.lora." and what is typed of a
     *  model's word after it; none once one is named. */
    function loraModelRows(query) {
        const rest = String(query || "").toLowerCase().slice(LORA_WORD.length + 1);
        return Object.keys(LORA_MODELS).filter((word) => word.indexOf(rest) === 0).map((word) => (
            {name: LORA_WORD + "." + word + ".", kind: "lora-word",
             detail: LORA_MODELS[word] + " LoRAs, whatever macro you are on"}));
    }

    /** The model named before the LoRA being typed, or before the one an "@" gives a
     *  strength to: "krea", "moss" or "". */
    function loraModelOf(query, before) {
        const found = LORA_OF_MODEL.exec(query);
        return String((found && found[1]) || (before && before[1]) || "").toLowerCase();
    }

    // Forge's LoRAs that the macros the message being written goes to can load (2026-12-12:
    // "I should only see lora for the model i am using via last macro, or last temp macro,
    // or temp macro being planned. The list should only populate compatible lora!"):
    // asked for with the message (mc_plus_loras.offered), again when the macros and objects
    // it names change (`key`), and a while after, so a LoRA put in Forge's folder is
    // offered soon after (the server looks again).
    const loraFiles = {loras: [], fallback: 0.5, at: 0, loading: null, failed: "",
                       key: null, asking: null, note: "", for: []};

    /** What decides which LoRAs are offered: the thread, the macros and objects the
     *  message names and the uploads it carries -- never the LoRA being typed or a
     *  strength. */
    function loraKeyOf(view, text, tokens, editing, model) {
        const selection = (view && view.selection) || {};
        const named = (String(text || "").match(/@[^\s@]+/g) || [])
            .filter((word) => !/^@(?:forge\.lora|\.)/i.test(word) && !/^@[+-]?\.?\d/.test(word))
            .join(" ").toLowerCase();
        return keyOf(selection.character, selection.thread) + "\u0000" + named + "\u0000"
            + (tokens || []).join(" ") + "\u0000" + editedAt(editing) + "\u0000" + (model || "");
    }

    /** The place in the thread of the message being edited, "" for one being written: the
     *  lists of an edit read the thread up to it (mc_plus_api._up_to). */
    function editedAt(editing) {
        return editing ? Number(editing.index) : "";
    }

    function loadLoras(view, text, tokens, editing, model) {
        const selection = (view && view.selection) || {};
        const key = loraKeyOf(view, text, tokens, editing, model);
        if (loraFiles.loading && loraFiles.asking === key) return loraFiles.loading;
        loraFiles.asking = key;
        const asked = api("/loras", {json: {character: selection.character || "",
                                            thread: selection.thread || "",
                                            text: String(text || ""), tokens: tokens || [],
                                            model: model || undefined,
                                            editing: editing ? editedAt(editing) : undefined},
                                     deadline: 30000}).then((found) => {
            if (loraFiles.asking !== key) return loraFiles;
            loraFiles.loras = (Array.isArray(found && found.loras) ? found.loras : [])
                .filter((one) => one && one.name)
                .map((one) => ({name: String(one.name), folder: String(one.folder || ""),
                                weight: one.weight === null || one.weight === undefined ? null : Number(one.weight),
                                family: String(one.family || ""), url: String(one.url || "")}));
            loraFiles.for = (Array.isArray(found && found.for) ? found.for : [])
                .filter((one) => one && one.name).map((one) => String(one.name));
            loraFiles.note = String((found && found.note) || "");
            const fallback = Number(found && found.default);
            if (isFinite(fallback)) loraFiles.fallback = fallback;
            loraFiles.failed = "";
            loraFiles.key = key;
            loraFiles.at = Date.now();
            return loraFiles;
        }).catch((error) => {
            if (loraFiles.asking === key) {
                loraFiles.failed = failure(error, "Forge's LoRAs could not be listed.");
                loraFiles.loras = [];
                loraFiles.key = key;
                loraFiles.at = Date.now();
            }
            return loraFiles;
        }).finally(() => {
            if (loraFiles.loading === asked) loraFiles.loading = null;
        });
        loraFiles.loading = asked;
        return asked;
    }

    /** The LoRAs offered for the message as it is now: none while they are asked for
     *  again for other macros. */
    function lorasFor(key) {
        return loraFiles.key === key ? loraFiles.loras : [];
    }

    /** What the list says when no LoRA is offered: it is still being asked for, it could
     *  not be, there is no Forge macro for one to go to, none of Forge's loads on the
     *  macros it goes to, or none holds what was typed. Nothing to choose. */
    function loraNote(key) {
        if (!loraFiles.at || loraFiles.key !== key) {
            return {name: "", kind: "note", label: "Listing Forge's LoRAs…"};
        }
        if (loraFiles.failed) return {name: "", kind: "note", label: loraFiles.failed};
        if (loraFiles.note) return {name: "", kind: "note", label: loraFiles.note};
        if (!loraFiles.loras.length) {
            const names = loraFiles.for.map((name) => "@" + name);
            return {name: "", kind: "note", label: names.length
                ? "Forge has no LoRA " + names.join(" or ") + " can load" : "Forge has no LoRAs"};
        }
        return {name: "", kind: "note", label: "No LoRA's name holds that"};
    }

    /** The row that gives the LoRA just before an "@" its strength (2026-12-11: "The lora
     *  format is to always be followed by an @ symbol to define strength"): the one it is
     *  added at unless you type another -- its card's Preferred weight, else the default
     *  ("Lets go with lora preferred"). `found` is LORA_BEFORE's match; null where the
     *  LoRA's name ended a sentence, which no strength follows. */
    function strengthRow(found, loras) {
        if (!found || (found[4] && /[.,;:!?)\]}'*`]$/.test(found[4]))) return null;
        const name = String(found[2] ? found[2] + (found[3] || "") : found[4]).toLowerCase();
        const lora = (loras || []).find((one) => one.name.toLowerCase() === name)
            || (loras || []).find((one) => one.name.toLowerCase().replace(/\.[A-Za-z0-9]{1,16}$/, "") === name)
            || null;
        const own = !!lora && lora.weight !== null && isFinite(lora.weight);
        const weight = own ? lora.weight : loraFiles.fallback;
        return {name: weightWords(weight), kind: "lora-weight", label: "@" + weightWords(weight),
                detail: (own ? "Its card's Preferred weight" : "The default strength")
                    + " — or type your own, from -10 to 10"};
    }

    // The LoRAs' small pictures: kept apart from the conversation's own, which a long list
    // of LoRAs would push out, and a LoRA with none not asked again while the page lives
    // (its row shows its initials). `loraShown` holds those already drawn, so a row drawn
    // again at the next key shows its picture at once.
    const loraPictures = new Map();
    const loraShown = new Map();
    const LORA_PICTURES_KEPT = 200;

    function loraPicture(address) {
        const key = String(address || "");
        if (!key) return Promise.reject(new Error("There is no picture."));
        const held = loraPictures.get(key);
        if (held) return held;
        const store = theStore();
        const headers = store && typeof store.headers === "function" ? store.headers() : {};
        const found = fetch((typeof NS.basePath === "function" ? NS.basePath() : "") + key,
                            {credentials: "same-origin", headers})
            .then((response) => {
                if (!response.ok) throw new Error("The picture answered " + response.status);
                return response.blob();
            })
            .then((blob) => {
                const made = URL.createObjectURL(blob);
                loraShown.set(key, made);
                return made;
            });
        found.catch(() => undefined);
        loraPictures.set(key, found);
        while (loraPictures.size > LORA_PICTURES_KEPT) {
            const oldest = loraPictures.keys().next().value;
            loraPictures.delete(oldest);
            const made = loraShown.get(oldest);
            loraShown.delete(oldest);
            if (made) {
                try {
                    URL.revokeObjectURL(made);
                } catch (error) { /* already let go */ }
            }
        }
        return found;
    }

    // -- @lora.compare: what a message can compare (forge_assistant_compare.js) ---------- //

    /** The LoRA compare's half of this page, or null where it did not load. */
    function loraCompare() {
        return NS.loraCompare && typeof NS.loraCompare.Panel === "function" ? NS.loraCompare : null;
    }

    /** The editor of a picture's boxes (forge_assistant_boxes.js), or null where it did not
     *  load. */
    function boxEditor() {
        return NS.boxEditor && typeof NS.boxEditor.Panel === "function" ? NS.boxEditor : null;
    }

    /** The inspector of a picture's notes (forge_assistant_inspect.js), or null where it did
     *  not load. */
    function inspector() {
        return NS.inspector && typeof NS.inspector.Panel === "function" ? NS.inspector : null;
    }

    // What the message being written can compare with what it names already: asked for once
    // a message, its uploads and the pictures held for it among what it names, and again a
    // while after. `asking` is the newest one asked: an older answer is dropped.
    const compareFiles = {key: "", found: null, error: "", at: 0, asking: "", loading: null};

    /** What the list of a compare is asked for: the thread, every other @ name of the
     *  message, and what is attached to it. */
    function compareKeyOf(view, text, start, tokens, held) {
        const rest = text.slice(0, start) + text.slice(start).replace(/^@[a-z0-9._-]*/i, "");
        return JSON.stringify([draftKeyOf(view), (rest.match(/@[a-z0-9][a-z0-9._-]*/gi) || []).join(" ").toLowerCase(),
                               tokens, held]);
    }

    /** `boxes`: what can go after @bbox (`mc_plus_boxes.offered`) in place of what can be
     *  compared; its key says so, so neither is shown for the other. */
    function loadCompare(view, key, tokens, held, boxes) {
        if (compareFiles.loading && compareFiles.asking === key) return compareFiles.loading;
        compareFiles.asking = key;
        const selection = (view && view.selection) || {};
        const asked = api(boxes ? "/boxes" : "/loras/compare", {json: Object.assign({
            character: selection.character || "", thread: selection.thread || "", text: JSON.parse(key)[1], tokens,
            held}, boxes ? {do: "list"} : {})})
            .then((found) => ({found, error: ""}), (error) => ({found: null, error: failure(error, boxes
                ? "The pictures with boxes could not be listed." : "What can be compared could not be listed.")})).then((answer) => {
                if (compareFiles.asking === key) Object.assign(compareFiles, answer, {key, at: Date.now()});
                return compareFiles;
            }).finally(() => {
                if (compareFiles.loading === asked) compareFiles.loading = null;
            });
        compareFiles.loading = asked;
        return asked;
    }

    // -- @object.info.attach: what you attached in this thread --------------------------- //

    const ATTACH_WORD_DETAIL = "A picture or video you attached in this conversation, by its settings";
    const ATTACH_DETAIL = {
        forge: "Its Forge settings, as a macro for this conversation",
        wangp: "Its WanGP settings, as a macro for this conversation",
    };

    function attachDetail(one) {
        if (one.uploading) return "Still uploading";
        return ATTACH_DETAIL[one.info] || "Holds no settings";
    }

    /** This thread's pictures and videos of yours (2026-12-11: "This is only for
     *  attachments from the conversation. SO anything i attached in that message thread
     *  shows up"): those on the message being written first (`draft`), then `earlier`
     *  -- the thread's, newest first, as the server lists them -- a name once. A picture
     *  held from the thread (`ref`) is the thread's own, named by its number. */
    function attachments(draft, earlier) {
        const rows = [];
        const seen = new Set();
        attachedTo(draft || {}).forEach((one) => {
            if (!one || one.ref || !one.name || one.state === "failed") return;
            const key = String(one.name).toLowerCase();
            if (seen.has(key)) return;
            seen.add(key);
            rows.push({name: String(one.name), kind: one.kind === "video" ? "video" : "image",
                       info: String(one.info || ""),
                       uploading: one.state !== "ready", preview: String(one.preview || "")});
        });
        (earlier || []).forEach((one) => {
            const key = String((one && one.name) || "").toLowerCase();
            if (!key || seen.has(key)) return;
            seen.add(key);
            rows.push({name: String(one.name), kind: String(one.kind || "image"), info: String(one.info || ""),
                       url: String(one.url || "")});
        });
        return rows;
    }

    // The thread's attachments: asked for when the list needs them for the thread on
    // screen and has not asked for it for a while, so one sent a moment ago is offered.
    const attachedFiles = {key: "", rows: [], at: 0, asking: "", loading: null};

    /** Whose attachments: the thread's, or those up to the message being edited. */
    function attachedKeyOf(view, editing) {
        return draftKeyOf(view) + (editing ? "\u0000" + editedAt(editing) : "");
    }

    /** The pictures a message of yours carries, by their numbers in the thread. */
    function pictureRefs(row) {
        return [row.plus_picture].concat(Array.isArray(row.plus_more) ? row.plus_more : [])
            .map(Number).filter(Boolean).map((number) => ({kind: "image", number}));
    }

    function loadAttached(view, editing) {
        const selection = (view && view.selection) || {};
        const key = attachedKeyOf(view, editing);
        if (attachedFiles.loading && attachedFiles.asking === key) return attachedFiles.loading;
        attachedFiles.asking = key;
        const asked = api("/attached?character=" + encodeURIComponent(selection.character || "")
                          + "&thread=" + encodeURIComponent(selection.thread || "")
                          + (editing ? "&editing=" + editedAt(editing) : "")).then((found) => {
            if (attachedFiles.asking !== key) return attachedFiles;
            attachedFiles.rows = (Array.isArray(found && found.attached) ? found.attached : [])
                .filter((one) => one && one.name);
            attachedFiles.key = key;
            attachedFiles.at = Date.now();
            return attachedFiles;
        }).catch(() => {
            if (attachedFiles.asking === key) {
                attachedFiles.rows = [];
                attachedFiles.key = key;
                attachedFiles.at = Date.now();
            }
            return attachedFiles;
        }).finally(() => {
            if (attachedFiles.loading === asked) attachedFiles.loading = null;
        });
        attachedFiles.loading = asked;
        return asked;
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
            // And the others of a message of several pictures, after the first.
            (Array.isArray(row.plus_more) ? row.plus_more : []).forEach((number) => {
                pictures.push({number: Number(number), detail: "Your picture"});
            });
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

    // -- a picture or a video, full screen --------------------------------------------------- //
    //
    // 2026-12-10: "a simple quick double tap an image or video for full screen. and double
    // tap to exit that view. videos would need a tap to pause in full screen and standard
    // controls and scrubber that have a show hide button so overlap them on the video or
    // not." One viewer at a time, on the body of the document the picture is in -- the
    // page's, or WanGP's frame for its studio -- in a shadow root of its own, so no theme
    // restyles or rewrites it. The browser's full screen for it, stacked over the page's
    // own where focus mode holds one; and where the browser refuses -- a frame not allowed
    // full screen, a browser without it -- the whole window as an overlay. Leaving it
    // leaves its own full screen and never the page's (CLAUDE.md, "`document.
    // fullscreenElement` is not necessarily yours"). To the Forge Assistant it is a
    // dialog, so a tap on it is never a tap outside the panel.
    //
    // 2026-12-11: "full-page image switching by swipe, D-pad or arrow buttons". The view
    // moves through every picture and video of the conversation it was opened in, in its
    // order (`Cards.mediaList`): a swipe to the left, → or › for the next, a swipe to the
    // right, ← or ‹ for the one before -- a TV remote's or a phone's D-pad sends the
    // arrows -- never past either end, and "3 of 17" beside its ✕. On a video, Shift with
    // the arrows is its five seconds. A hold attaches what it shows, whichever it is.

    let viewing = null;

    // One video plays at a time (2026-12-13: "please ensure only one video can play in
    // the conversation view at a time. If i try to play one while one is playing, the
    // other stops. Not pause, but stop so it has to start over"): the room's, its full
    // view's and its Gallery's, each heard as it starts (`onePlays`, on the room's and
    // the full view's shadow roots and on each Gallery tile's video). The one that was
    // playing is paused and put back to its start; one already paused is left as it is.
    let playingVideo = null;

    function onePlays(event) {
        const video = event && event.target;
        if (!video || video.tagName !== "VIDEO") return;
        const other = playingVideo;
        playingVideo = video;
        if (!other || other === video || other.paused) return;
        try {
            other.pause();
            other.currentTime = 0;
        } catch (error) { /* gone, or not seekable yet */ }
    }

    function fullscreenOf(doc) {
        return (doc && (doc.fullscreenElement || doc.webkitFullscreenElement)) || null;
    }

    /** "1:05", "1:02:03". */
    function clock(seconds) {
        const whole = Math.max(0, Math.floor(Number(seconds) || 0));
        const hours = Math.floor(whole / 3600);
        const minutes = Math.floor((whole % 3600) / 60);
        const rest = String(whole % 60).padStart(2, "0");
        return hours ? hours + ":" + String(minutes).padStart(2, "0") + ":" + rest : minutes + ":" + rest;
    }

    // What is still coming, at the top left of the conversation and of full screen: a ring
    // that turns, and a percentage (2026-12-29: "a spinning loading indicator animating on
    // the left most upper part of the canvas while all images are loaded. As well as a
    // percentage"). Not for what comes at once: it shows after LOADING_AFTER_MS.
    const LOADING_AFTER_MS = 250;
    const LOADING_LOOK_MS = 120;
    const LOADING_STYLE = [
        ".loading { position: absolute; z-index: 3; left: 10px; display: inline-flex; align-items: center; gap: 7px;",
        "  padding: 5px 10px 5px 7px; border-radius: 999px; font-size: 12px; line-height: 1.2; color: #fff;",
        "  background: rgba(0, 0, 0, 0.6); pointer-events: none; font-variant-numeric: tabular-nums;",
        "  opacity: 1; transition: opacity 0.2s ease; }",
        ".loading[hidden] { display: none; } .loading.quiet { opacity: 0.55; }",
        ".loading::before { content: \"\"; width: 14px; height: 14px; box-sizing: border-box; border-radius: 50%;",
        "  border: 2px solid rgba(255, 255, 255, 0.3); border-top-color: #fff;",
        "  animation: mc-plus-loading 0.8s linear infinite; }",
        "@keyframes mc-plus-loading { to { transform: rotate(360deg); } }",
        "@media (prefers-reduced-motion: reduce) { .loading::before { animation-duration: 4s; } }",
    ].join("\n");

    function ringNode(doc) {
        const node = make(doc, "div", "loading");
        node.setAttribute("role", "status");
        node.hidden = true;
        return node;
    }

    /** `node` shown while `on`, `share` of what is coming here (null: not known). */
    function paintRing(node, on, share, quiet) {
        if (!on) {
            node.hidden = true;
            node.since = 0;
            return;
        }
        if (!node.since) node.since = Date.now();
        node.hidden = Date.now() - node.since < LOADING_AFTER_MS;
        node.classList.toggle("quiet", !!quiet);
        const words = share === null || share === undefined ? "Loading"
            : Math.min(99, Math.floor(share * 100)) + "%";
        if (node.textContent !== words) node.textContent = words;
    }

    function Viewer(source, from) {
        this.source = source;
        this.doc = source.ownerDocument;
        this.video = from && from.kind ? from.kind === "video" : source.tagName === "VIDEO";
        // Where it was opened (`openViewer`): what it moves through -- the cards of the
        // conversation it is in, or the Gallery's own list -- how one of them is fetched,
        // and the address of the one it was opened on, shown first, from the element it
        // was opened from.
        this.cards = from && from.cards && typeof from.cards.mediaList === "function" ? from.cards : null;
        this.list = from && typeof from.list === "function" ? from.list
            : (this.cards ? () => this.cards.mediaList() : null);
        this.load = from && typeof from.load === "function" ? from.load
            : (this.cards ? (url) => this.cards.store().picture(url) : null);
        this.film = from && typeof from.film === "function" ? from.film
            : (this.cards ? (url) => videoOf(this.cards.store(), url) : this.load);
        this.store = (from && from.store) || (this.cards ? this.cards.store() : null);
        // A picture's lighter copy, which it opens with (`viewOf`).
        this.look = from && typeof from.look === "function" ? from.look
            : (this.cards ? (url) => viewOf(this.cards.store(), url, true) : null);
        // The place whose list it moves through is still growing (`refresh`): the cards of
        // a conversation, or the strip over its composer.
        this.place = this.cards || (from && from.place) || null;
        // What came since it opened that the reader has not been to, in the list's order: a
        // conversation's, never the Gallery's, whose older conversations come as it is read.
        this.counts = !!(this.cards || (from && from.counts));
        this.fresh = [];
        this.met = null;
        // One picture with nothing of a conversation's to do to it (MOSS Ref Fast's Last
        // image): no zones over it, and the ✕ shows.
        this.alone = !!(from && from.alone);
        this.first = {kind: this.video ? "video" : "image", url: (from && from.url) || "",
                      key: (from && from.key) || "", opened: true};
        this.items = [this.first];
        this.at = 0;
        this.item = null;
        // The sound as the view's own button left it: a video shown by moving keeps it.
        this.muted = this.video && !!source.muted;
        this.host = null;
        this.nodes = {};
        this.entered = false;
        // What had the browser's full screen as it opened (`screenChanged`).
        this.over = fullscreenOf(this.doc);
        this.staying = false;
        this.closed = false;
        this.scrubbing = false;
        this.before = null;
        this.undo = [];
        // The conversation it was opened from, holding the reader's place at it.
        this.holder = null;
        // The zones' words shown once, when a picture first shows.
        this.hinted = false;
        this.zoneTimers = {};
        // How far the wheel has zoomed what it shows, and where to: `scale` times its own
        // size, moved `x` and `y` pixels from the stage's corner (`zoomTo`).
        this.zoom = {scale: 1, x: 0, y: 0};
        // The wheel's gesture going on (`wheelZoom`), when the wheel last turned, how many
        // times it has (a press counts them as it goes down), and a glide's frame (`flick`).
        this.wheeling = null;
        this.openedAt = 0;
        this.quick = (from && from.quick) || null;
        this.wheeledAt = 0;
        this.wheels = 0;
        this.glide = 0;
    }

    Viewer.prototype.on = function (target, type, handler, options) {
        target.addEventListener(type, handler, options);
        this.undo.push(() => target.removeEventListener(type, handler, options));
    };

    /** Shown, from the picture or video a card or a message shows: the same
     *  address, a video from where it was and playing. False when it has none yet. */
    Viewer.prototype.open = function () {
        this.openedAt = Date.now();
        // When the reader pressed, by the event's own clock: a page that was busy is part
        // of what they waited.
        const pressed = window.event && Number(window.event.timeStamp);
        const clock = window.performance && window.performance.now();
        this.pressedAt = pressed > 0 && pressed <= clock ? pressed : clock;
        this.heardAt = clock;
        const doc = this.doc;
        const source = this.source;
        const src = source.currentSrc || source.getAttribute("src") || "";
        // A video's first frame that never came: the video itself is fetched (`load`).
        if ((!src && !(this.load && this.first.url)) || !doc || !(doc.body || doc.documentElement)) return false;
        const host = make(doc, "div", "mc-plus-viewer");
        host.setAttribute("role", "dialog");
        host.setAttribute("aria-modal", "true");
        host.tabIndex = -1;
        host.style.cssText = "position: fixed; inset: 0; z-index: " + VIEWER_LAYER + "; margin: 0; padding: 0;"
            + " border: 0; background: #000; touch-action: none;";
        const root = host.attachShadow({mode: "open"});
        this.on(root, "play", onePlays, true);
        const style = make(doc, "style");
        style.textContent = VIEWER_STYLE;
        root.appendChild(style);
        const viewer = make(doc, "div", "viewer");
        viewer.setAttribute("data-bar", stored(VIEWER_BAR_KEY, "shown") === "hidden" ? "hidden" : "shown");
        if (this.alone) viewer.setAttribute("data-alone", "");
        const stage = make(doc, "div", "stage");
        const tap = make(doc, "div", "tap");
        stage.appendChild(tap);
        viewer.appendChild(stage);
        // Over a picture, the Gallery Quadrant's five zones across the whole view: drawn,
        // never pressed -- a tap is the tap layer's, and the zone is where it landed
        // (`zoneAt`).
        const zones = make(doc, "div", "zones");
        zones.setAttribute("aria-hidden", "true");
        const cells = {};
        ZONES.forEach((one) => {
            const cell = make(doc, "div", "zone z-" + one.zone, one.word);
            cell.setAttribute("data-zone", one.zone);
            cells[one.zone] = cell;
            zones.appendChild(cell);
        });
        viewer.appendChild(zones);
        // The one before and the next, at the view's sides, half way down: clear of a
        // video's bar along its foot.
        const back = button(doc, "move back", "‹", "The one before (←, or swipe right)");
        back.setAttribute("aria-label", "The one before");
        const next = button(doc, "move next", "›", "The next one (→, or swipe left)");
        next.setAttribute("aria-label", "The next one");
        viewer.appendChild(back);
        viewer.appendChild(next);
        const corner = make(doc, "div", "corner");
        // Where it is among them, beside the ✕: "3 of 17".
        const count = make(doc, "span", "count");
        count.setAttribute("aria-live", "polite");
        corner.appendChild(count);
        // What came while it shows, and the way to the newest of it.
        const fresh = button(doc, "fresh", "", "Go to the newest, made since you opened this");
        fresh.hidden = true;
        fresh.setAttribute("aria-live", "polite");
        corner.insertBefore(fresh, count);
        // Go to message: from the strip over the composer, where it appeared (2026-12-17:
        // "make it possible to go straight from gallery to the message it appeared in").
        const whole = button(doc, "whole", "", "");
        whole.appendChild(strokeIcon(doc, WHOLE_PATHS));
        corner.appendChild(whole);
        const goto = button(doc, "goto", "Go to message", "Leave full screen and go to the message it appeared in");
        goto.hidden = true;
        corner.appendChild(goto);
        const close = button(doc, "close", "✕", "Leave full screen: a double tap does too, and Escape");
        close.setAttribute("aria-label", "Leave full screen");
        corner.appendChild(close);
        viewer.appendChild(corner);
        const loading = ringNode(doc);
        viewer.appendChild(loading);
        root.appendChild(viewer);
        this.host = host;
        this.nodes = {host, viewer, stage, tap, zones, cells, back, next, corner, count, close, goto, loading, whole, fresh};
        this.before = doc.activeElement;
        // Where it was opened from is where the reader comes back to, whatever came
        // in, was drawn again or moved meanwhile and whichever one the view moved on
        // to (2026-12-13: "i just care about when i exit full media, i return to
        // where i clicked to open"): the conversation holds its place at it
        // (`holdPlace`), and a row of runs it is in stays where it is, as it does
        // once the reader has moved it.
        const owner = this.cards && this.cards.owner;
        if (owner && typeof owner.hold === "function" && owner.hold(source)) this.holder = owner;
        if (this.cards && this.cards.strips) {
            this.cards.strips.forEach((kept) => {
                if (!kept.node || !kept.node.contains(source)) return;
                kept.moved = true;
                kept.reveal = false;
            });
        }
        (doc.body || doc.documentElement).appendChild(host);
        this.readList();
        this.wire();
        try {
            close.focus({preventScroll: true});
        } catch (error) { /* fine */ }
        this.paintWhole();
        this.show(this.items[this.at], true);
        this.madeAt = window.performance && window.performance.now();
        this.watchFrames();
        // The picture first, over the page, which is left alone; the browser's full screen
        // only once it is drawn, and only for a reader who asked for it (`pressWhole`):
        // asked for as it opened, it stood between the press and the picture for as long as
        // the browser, the display and the connection took over it (2026-12-29, the user's
        // log: 3.1 to 3.6 s, for a picture the page had already).
        if (stored(VIEWER_WHOLE_KEY, "") === "on" && this.canWhole()) {
            const frame = (next) => window.requestAnimationFrame(next);
            frame(() => frame(() => {
                if (!this.closed && !fullscreenOf(doc)) this.enter();
            }));
        }
        return true;
    };

    /** The longest the browser drew nothing, from the view being made until its picture is
     *  drawn (`timeOpening`). */
    Viewer.prototype.watchFrames = function () {
        let last = this.madeAt;
        this.pause = 0;
        this.watched = false;
        const beat = () => {
            const now = window.performance.now();
            this.pause = Math.max(this.pause, now - last);
            last = now;
            if (!this.watched && !this.closed && now - this.madeAt < FRAMES_WATCHED_MS) {
                window.requestAnimationFrame(beat);
            }
        };
        window.requestAnimationFrame(beat);
    };

    /** Whether the browser's full screen would add anything: not where it allows none, nor
     *  while the page has it already (focus mode), which this covers. */
    Viewer.prototype.canWhole = function () {
        const host = this.host;
        const held = fullscreenOf(this.doc);
        return typeof (host.requestFullscreen || host.webkitRequestFullscreen) === "function"
            && this.doc.fullscreenEnabled !== false && (!held || held === host);
    };

    Viewer.prototype.paintWhole = function () {
        const node = this.nodes.whole;
        const on = fullscreenOf(this.doc) === this.host;
        const words = on ? "Show the browser's bars again" : "Whole screen: over the browser's bars too";
        node.hidden = !this.canWhole();
        node.title = words;
        node.setAttribute("aria-label", words);
        node.setAttribute("aria-pressed", String(on));
    };

    /** ⛶: the browser's full screen, or back to its window; this browser keeps the choice
     *  for the next one opened. */
    Viewer.prototype.pressWhole = function () {
        const doc = this.doc;
        const on = fullscreenOf(doc) !== this.host;
        keep(VIEWER_WHOLE_KEY, on ? "on" : "off");
        if (on) {
            this.enter();
            return;
        }
        this.staying = true;
        const leave = doc.exitFullscreen || doc.webkitExitFullscreen;
        try {
            const left = leave.call(doc);
            if (left && typeof left.catch === "function") left.catch(() => null);
        } catch (error) { /* it stays as it is */ }
    };

    /** The keys stay the view's: what had them hidden -- the ✕ over a picture -- they go to
     *  the view itself, never to the page under it. */
    Viewer.prototype.keepFocus = function () {
        const host = this.nodes && this.nodes.host;
        if (!host || !host.isConnected) return;
        const inside = host.shadowRoot && host.shadowRoot.activeElement;
        if (inside && inside.getClientRects().length) return;
        try {
            host.focus({preventScroll: true});
        } catch (error) { /* fine */ }
    };

    /** The conversation's pictures and videos as its cards have them now, and where
     *  among them the view is: the one it shows, else the one it was opened on, found
     *  by its place in the conversation (`key`), else by its address. One that is not among them is shown alone. A picture you
     *  attached again is there each time it was shared, at one address: found by that
     *  alone, the view went back to the first of them and round again (2026-12-29: "i
     *  honestly cannot step through a thread and see all its media, i get weird
     *  loops"). */
    Viewer.prototype.readList = function () {
        const shown = this.item || this.first;
        const items = (this.list ? this.list() : []).map((item) => (item.url === this.first.url
            ? Object.assign({}, item, {opened: true}) : item));
        let at = placeOf(items, shown);
        if (at === -1 && this.found && items.length) {
            // It was one of them and is no longer: its reply gave way to a new version of
            // itself -- the Count's next reply, Retry -- while the reader looked at it. It
            // keeps its place, after what was before it and before what came instead; alone,
            // there was no way on to the new ones but to leave and come back (2026-12-30).
            at = 0;
            for (let back = this.at - 1; back >= 0; back -= 1) {
                const before = placeOf(items, this.items[back]);
                if (before === -1) continue;
                at = before + 1;
                break;
            }
            items.splice(at, 0, shown);
        } else if (at !== -1) {
            this.found = true;
        }
        this.items = at === -1 ? [shown] : items;
        this.at = Math.max(at, 0);
        this.noteFresh();
    };

    /** Where `one` is among `items`: by its place in the conversation, else its address. */
    function placeOf(items, one) {
        const at = one.key ? items.findIndex((item) => item.key === one.key && item.url === one.url) : -1;
        return at !== -1 ? at : items.findIndex((item) => item.url === one.url);
    }

    /** What came since it opened, in a conversation's list (`counts`): each until
     *  the reader has been to it (2026-12-30: "I want the full screen view to know when new
     *  content is arrived"). */
    Viewer.prototype.noteFresh = function () {
        const first = !this.met;
        if (first) this.met = new Set();
        const came = this.items.filter((item) => !this.met.has(item.url));
        came.forEach((item) => this.met.add(item.url));
        if (first || !this.counts) return;
        const waiting = new Set(this.fresh.concat(came.filter((item) => !item.own)).map((item) => item.url));
        const shown = this.items[this.at];
        this.fresh = this.items.filter((item) => waiting.has(item.url) && item !== shown);
    };

    /** The newest of what came since it opened. */
    Viewer.prototype.toFresh = function () {
        if (this.closed) return false;
        this.readList();
        const last = this.fresh[this.fresh.length - 1];
        if (!last) return false;
        this.fresh = [];
        this.item = last;
        this.readList();
        this.show(this.items[this.at], false);
        return true;
    };

    /** A run that came or went: ‹ ›, and where it is, as the conversation is now, and what
     *  came had before it is moved to. */
    Viewer.prototype.refresh = function () {
        if (this.closed) return;
        const was = this.items.map((item) => item.url).join("\n");
        this.readList();
        this.paint();
        if (!this.waiting && this.items.map((item) => item.url).join("\n") !== was) this.lookAhead();
    };

    /** The next of the conversation's pictures and videos (`step` 1), or the one
     *  before (-1); none past either end. True when it moved. */
    Viewer.prototype.move = function (step) {
        if (this.closed) return false;
        this.readList();
        const next = this.at + step;
        if (next < 0 || next >= this.items.length) return false;
        this.at = next;
        this.item = this.items[next];
        this.readList();                 // one no longer in the conversation goes as it is left
        this.show(this.items[this.at], false);
        return true;
    };

    /** Whether `media` is what the view shows now: never once it has moved on, or
     *  closed. */
    Viewer.prototype.showing = function (media) {
        return !this.closed && this.nodes.media === media;
    };

    /** `item` in the view -- its picture, or its video with the bar -- in place of
     *  what it showed, which is paused and lets its file go. `opening`: the one it
     *  was opened on, from the element it was opened from, a video from where that
     *  was; one shown by moving plays from its start, with the sound as it was. */
    Viewer.prototype.show = function (item, opening) {
        const doc = this.doc;
        const nodes = this.nodes;
        const video = item.kind === "video";
        // The one it was opened on, from the element it was opened from -- unless that
        // shows something else: a gallery's tile shows a video's first frame until it
        // is played, and the video is fetched.
        const fromSource = opening && (this.source.tagName === "VIDEO") === video;
        const was = nodes.media;
        if (was) {
            if (was.tagName === "VIDEO") {
                was.pause();
                was.removeAttribute("src");
                was.load();
            }
            was.parentNode.removeChild(was);
        }
        if (nodes.missing && nodes.missing.parentNode) nodes.missing.parentNode.removeChild(nodes.missing);
        this.item = item;
        this.video = video;
        // Each one shows whole, at its own size, whatever the one before was zoomed to, and
        // with no ring: one that is attached already shows as any other.
        this.unring();
        this.stopGlide();
        this.wheeling = null;
        this.zoom = {scale: 1, x: 0, y: 0};
        nodes.viewer.removeAttribute("data-zoomed");
        nodes.viewer.setAttribute("data-kind", video ? "video" : "image");
        nodes.host.setAttribute("aria-label", video ? "The video, full screen" : "The picture, full screen");
        const media = make(doc, video ? "video" : "img", "media");
        nodes.media = media;
        // Zoomed before its size was known, it is kept over the view once it is.
        media.addEventListener(video ? "loadedmetadata" : "load", () => {
            if (this.showing(media) && this.zoomed()) this.placeZoom();
        });
        if (video) {
            media.playsInline = true;
            media.loop = true;
            media.preload = "auto";
            media.muted = this.muted;
            media.autoplay = !fromSource;
            ["timeupdate", "play", "pause", "durationchange", "loadedmetadata", "volumechange", "ended"]
                .forEach((type) => media.addEventListener(type, () => this.paint()));
            media.addEventListener("volumechange", () => {
                if (this.showing(media)) this.muted = media.muted;
            });
            this.buildBar();
            if (nodes.toggle.parentNode !== nodes.corner) nodes.corner.insertBefore(nodes.toggle, nodes.count);
            if (nodes.bar.parentNode !== nodes.viewer) nodes.viewer.appendChild(nodes.bar);
        } else {
            media.alt = opening ? (this.source.getAttribute("alt") || "") : (item.ref ? mediaWord(item.ref) : "");
            [nodes.toggle, nodes.bar].forEach((node) => {
                if (node && node.parentNode) node.parentNode.removeChild(node);
            });
        }
        nodes.stage.insertBefore(media, nodes.tap);
        // The one it was opened on, at once, and a tile's whole picture once it is here;
        // any other as the conversation's store hands it over.
        const first = fromSource ? this.source.currentSrc || this.source.getAttribute("src") : "";
        if (first) media.src = first;
        const load = this.load;
        const film = this.film;
        const copied = !fromSource || wholes.has(this.source);
        const whole = !video && this.look && copied ? () => this.look(item.url)
            : (fromSource ? wholes.get(this.source)
                : (video ? (film ? () => film(item.url) : null) : (load ? () => load(item.url) : null)));
        // How the original is asked for, once it is zoomed into (`sharpen`).
        this.original = !video && this.look && copied && load ? () => load(item.url) : null;
        if (!first && this.look && load) {
            // One moved to: its tile's copy, which the page has or gets at once, meanwhile --
            // of a video, its first frame.
            load(smallAddress(item.url)).then((found) => {
                if (!this.showing(media) || !found || media.getAttribute("src")) return;
                if (video) media.poster = found;
                else media.src = found;
            }, () => undefined);
        }
        this.ahead = null;
        viewsRun += 1;                   // nothing more ahead until this one is here
        if (whole) {
            // The one shown first, with how much of it is here; then the ones around it.
            this.waiting = video || !this.look || !copied ? item.url : viewAddress(item.url);
            this.paintLoading();
            Promise.resolve().then(whole).then((found) => {
                if (!this.showing(media)) return;
                this.waiting = "";
                if (found && !media.hasAttribute("data-original") && media.getAttribute("src") !== found) {
                    media.src = found;
                }
                if (opening && !video) this.timeOpening(media, viewAddress(item.url));
                this.lookAhead();
            }, () => {
                if (!this.showing(media)) return;
                this.waiting = "";
                if (!first) this.missing();
                this.lookAhead();
            });
        } else {
            this.waiting = "";
            this.lookAhead();
        }
        if (video && fromSource) this.start();
        if (!video) {
            this.layoutZones();
            // Its zones' words for a moment, the first time a picture shows.
            if (!this.hinted) {
                this.hinted = true;
                this.hint();
            }
        }
        this.paint();
        this.keepFocus();
    };

    /** The ones around it, the next first, then the one before, and so on through the whole
     *  list, each once the one before it is here (`loadViews`): none while the reader waits
     *  for the one shown, and all over again from where they move to. */
    Viewer.prototype.lookAhead = function () {
        this.ahead = null;
        if (this.closed || !this.look || !this.list) return;
        const order = outward(this.items, this.at);
        const near = Math.min(order.length, 2 * RING_EACH_WAY + 1);
        const thread = this.cards ? this.cards.threadKey() : "";
        loadViews(this.store, order, thread, near, (count, address) => {
            if (this.closed) return;
            this.ahead = address && count > 0 && count < near
                ? {done: count - 1, of: near - 1, now: address} : null;
            this.paintLoading();
        });
    };

    /** An opening that kept the reader waiting, said in the extension's log with where the
     *  time went, in numbers alone (`mc_assistant_journal`, kind `slow`): from their press
     *  until the picture was drawn. */
    Viewer.prototype.timeOpening = function (media, address) {
        const clock = () => window.performance.now();
        const drawn = () => window.requestAnimationFrame(() => window.requestAnimationFrame(() => {
            this.watched = true;
            const total = clock() - this.pressedAt;
            if (!this.showing(media) || !(total >= SLOW_OPEN_MS)) return;
            const store = this.store;
            const found = (store && typeof store.pictureTimes === "function" && store.pictureTimes(address)) || {};
            const ms = (value) => Math.max(0, Math.round(Number(value) || 0));
            // What came before the press cost the reader nothing.
            const since = (from, to) => ms(Math.max(0, to - Math.max(from, this.pressedAt)));
            const entry = {kind: "slow", total: ms(total), line: since(found.asked, found.sent),
                           server: since(found.sent, found.answered), made: ms(found.made),
                           download: since(found.answered, found.here), kb: ms(found.bytes / 1024)};
            // The page's own part, in its steps: before it heard the press, making the view,
            // and the longest the browser drew nothing after that.
            entry.heard = ms(this.heardAt - this.pressedAt);
            entry.made_view = ms(this.madeAt - this.heardAt);
            entry.pause = ms(this.pause);
            entry.page = Math.max(0, entry.total - entry.line - entry.server - entry.download);
            if (NS.shell && typeof NS.shell.journal === "function") NS.shell.journal(entry);
        }));
        if (media.complete && media.naturalWidth) drawn();
        else media.addEventListener("load", drawn, {once: true});
    };

    /** The corner at the left: a turning ring while the picture is coming, with how much of
     *  it is here, and then, fainter, while the ones around it are. */
    Viewer.prototype.paintLoading = function () {
        window.clearTimeout(this.loadingTimer);
        const node = this.nodes.loading;
        if (!node) return;
        const ahead = this.ahead;
        const share = (address) => (this.store && typeof this.store.pictureShare === "function"
            ? this.store.pictureShare(address) : null);
        const on = !this.closed && !!(this.waiting || ahead);
        let part = null;
        if (this.waiting) part = share(this.waiting);
        else if (ahead) part = (ahead.done + (share(ahead.now) || 0)) / Math.max(1, ahead.of);
        paintRing(node, on, part, on && !this.waiting);
        if (on) this.loadingTimer = window.setTimeout(() => this.paintLoading(), LOADING_LOOK_MS);
    };

    /** Zoomed into: the original in place of its lighter copy, once it is here. */
    Viewer.prototype.sharpen = function () {
        const original = this.original;
        const media = this.nodes.media;
        if (!original || !media) return;
        this.original = null;
        Promise.resolve().then(original).then((found) => {
            if (!found || !this.showing(media)) return;
            media.setAttribute("data-original", "");
            if (media.getAttribute("src") !== found) media.src = found;
        }, () => undefined);
    };

    /** What it shows could not be had: said where it would be. */
    Viewer.prototype.missing = function () {
        const nodes = this.nodes;
        if (!nodes.missing) nodes.missing = make(this.doc, "div", "missing");
        nodes.missing.textContent = this.video ? "Video unavailable" : "Picture unavailable";
        nodes.stage.insertBefore(nodes.missing, nodes.tap);
    };

    /** A video's bar, and the button that puts it away: made the first time a video
     *  shows, and taken out while a picture does. */
    Viewer.prototype.buildBar = function () {
        const nodes = this.nodes;
        if (nodes.bar) return;
        const doc = this.doc;
        const toggle = button(doc, "toggle", "", "Show or hide the controls over the video");
        const bar = make(doc, "div", "bar");
        const play = button(doc, "play", "", "Play or pause (Space)");
        const time = make(doc, "span", "time", "0:00 / 0:00");
        const scrub = make(doc, "input", "scrub");
        scrub.type = "range";
        scrub.min = "0";
        scrub.max = "1000";
        scrub.step = "1";
        scrub.value = "0";
        scrub.setAttribute("aria-label", "Where in the video");
        const sound = button(doc, "sound", "", "Sound on or off (M)");
        [play, time, scrub, sound].forEach((node) => bar.appendChild(node));
        Object.assign(nodes, {toggle, bar, play, time, scrub, sound});
        toggle.addEventListener("click", () => this.toggleBar());
        play.addEventListener("click", () => this.playPause());
        sound.addEventListener("click", () => {
            nodes.media.muted = !nodes.media.muted;
        });
        scrub.addEventListener("pointerdown", () => {
            this.scrubbing = true;
        });
        // Near while it is held (a browser with fastSeek), exactly where it is let go.
        scrub.addEventListener("input", () => {
            this.scrubbing = true;
            this.seekTo(Number(scrub.value) / 1000, true);
        });
        scrub.addEventListener("change", () => {
            this.seekTo(Number(scrub.value) / 1000, false);
            this.scrubbing = false;
        });
    };

    Viewer.prototype.wire = function () {
        const nodes = this.nodes;
        const doc = this.doc;
        const win = doc.defaultView || window;
        // A double tap leaves, over a picture as over a video (2026-12-21: "add back the
        // double tap to exit full screen gallery, we can keep the gallery buttons by making
        // them delayed, wait for pause"): a tap is its zone's (`zoneTap`) -- or pauses or
        // plays a video -- once DOUBLE_TAP_MS have gone by with no second tap. A press held
        // still attaches what either shows to your next message; a right click does nothing
        // here (`menu: false`), since a remote sends one for a two-finger scroll. A press
        // that moves is a swipe or nothing, never a tap, so a swipe presses no zone; one
        // that follows a tap and goes down or up zooms (`dragZoom`), and the tap before it
        // presses no zone either.
        onTaps(nodes.tap, {single: (event) => this.tapped(event),
                           double: () => {
                               if (!this.justWheeled(0)) this.close();
                           },
                           hold: () => this.attach(), menu: false});
        this.on(win, "resize", () => {
            if (!this.video) this.layoutZones();
            this.placeZoom();
        });
        nodes.close.addEventListener("click", () => this.close());
        nodes.whole.addEventListener("click", () => this.pressWhole());
        nodes.fresh.addEventListener("click", () => this.toFresh());
        nodes.goto.addEventListener("click", () => {
            const go = this.item && typeof this.item.goTo === "function" ? this.item.goTo : null;
            this.close();
            if (go) go();
        });
        nodes.back.addEventListener("click", () => this.move(-1));
        nodes.next.addEventListener("click", () => this.move(1));
        this.wireSwipe();
        // Nothing behind it moves while it shows; the wheel zooms what it shows.
        nodes.host.addEventListener("wheel", (event) => {
            event.preventDefault();
            this.wheelZoom(event);
        }, {passive: false});
        this.on(win, "keydown", (event) => this.key(event), true);
        ["fullscreenchange", "webkitfullscreenchange"].forEach((type) => {
            this.on(doc, type, () => this.screenChanged());
        });
    };

    /** A tap that stayed one: a picture's zone's where it landed, and a video's play or
     *  pause. */
    Viewer.prototype.tapped = function (event) {
        if (this.closed) return;
        // One that came with the wheel -- a remote's fingers landing or lifting as they
        // scroll -- is none: it would move to another, or leave, under the zoom.
        if (this.justWheeled(DOUBLE_TAP_MS)) return;
        // The second tap of the pair whose first opened it (`quick`, where that landed): in
        // the same place, and said DOUBLE_TAP_MS after it landed. One anywhere else is its
        // zone's, however soon.
        if (this.quick && Date.now() - this.openedAt < 2 * DOUBLE_TAP_MS
            && Math.hypot(event.clientX - this.quick.x, event.clientY - this.quick.y) <= DOUBLE_TAP_PX) return;
        if (!this.video) {
            this.zoneTap(event);
            return;
        }
        this.playPause();
    };

    /** A swipe along the view moves: to the left the next, to the right the one
     *  before -- more along than across, SWIPE_PX or more. What it shows follows the
     *  finger while there is another to go to, and goes back when it is let go. Zoomed in,
     *  the same drag moves what it shows instead, and moves to no other (`panBy`). A press
     *  that follows a tap is neither until it has gone TAP_SLOP_PX, and down or up, the
     *  zoom's alone (`dragZoom`). */
    Viewer.prototype.wireSwipe = function () {
        const tap = this.nodes.tap;
        let start = null;
        // Never over a zoom: the transform is the zoom's then, and a swipe's would put it
        // back to the picture's own size under the reader.
        const follow = (dx) => {
            if (this.zoomed()) return;
            this.nodes.media.style.transform = dx ? "translateX(" + Math.round(dx) + "px)" : "";
        };
        const mine = (event) => !!start && event.pointerId === start.id;
        const when = (event) => (event && event.timeStamp > 0 ? event.timeStamp : performance.now());
        tap.addEventListener("pointerdown", (event) => {
            this.stopGlide();
            start = event.button ? null : {id: event.pointerId, x: event.clientX, y: event.clientY,
                                           wheels: this.wheels, samples: [],
                                           pan: this.zoomed() ? {x: this.zoom.x, y: this.zoom.y} : null,
                                           after: tapFollowed(tap, event), zooming: null};
            if (start && start.pan) this.nodes.viewer.setAttribute("data-panning", "true");
            // Let go anywhere -- over ‹ ›, off the window -- it is still the swipe's.
            try {
                tap.setPointerCapture(event.pointerId);
            } catch (error) { /* followed without it */ }
        });
        tap.addEventListener("pointermove", (event) => {
            if (!mine(event)) return;
            // The wheel turned while it was down: a remote's two fingers scrolling, not a
            // hand on the picture.
            if (start.wheels !== this.wheels) return;
            if (start.after && !this.dragZoom(start, event)) return;
            if (start.pan) {
                this.panTo(start.pan.x + event.clientX - start.x, start.pan.y + event.clientY - start.y);
                const at = when(event);
                start.samples.push({t: at, x: event.clientX, y: event.clientY});
                while (start.samples.length > 2 && at - start.samples[0].t > PAN_SAMPLE_MS) start.samples.shift();
            } else if (this.items.length > 1) {
                follow(event.clientX - start.x);
            }
        });
        tap.addEventListener("pointerup", (event) => {
            if (!mine(event)) return;
            const press = start;
            start = null;
            this.nodes.viewer.removeAttribute("data-panning");
            this.nodes.viewer.removeAttribute("data-zooming");
            // Zoomed by it: held where it was let go.
            if (press.zooming) return;
            if (press.wheels !== this.wheels) {
                follow(0);
                return;
            }
            if (press.pan) {
                this.flick(press.samples, when(event));
                return;
            }
            follow(0);
            // Zoomed while it was down: a swipe no more.
            if (this.zoomed()) return;
            const dx = event.clientX - press.x;
            const dy = event.clientY - press.y;
            if (Math.abs(dx) >= SWIPE_PX && Math.abs(dx) > Math.abs(dy)) this.move(dx < 0 ? 1 : -1);
        });
        tap.addEventListener("pointercancel", () => {
            start = null;
            this.nodes.viewer.removeAttribute("data-panning");
            this.nodes.viewer.removeAttribute("data-zooming");
            follow(0);
        });
    };

    /** A press that followed a tap, as it moves (`wireSwipe`): nothing yet within
     *  TAP_SLOP_PX; past it, more down or up than across, the zoom's -- in as it goes down,
     *  out as it goes up, by the pixels it has gone since (`ZOOM_DRAG_PER_PX`), around the
     *  point it was pressed at, its release no tap -- and otherwise a drag like any other.
     *  True for that drag, which `wireSwipe` follows or pans as any. */
    Viewer.prototype.dragZoom = function (press, event) {
        const nodes = this.nodes;
        if (!press.zooming) {
            const dx = event.clientX - press.x;
            const dy = event.clientY - press.y;
            if (Math.hypot(dx, dy) <= TAP_SLOP_PX) return false;
            if (Math.abs(dy) < Math.abs(dx) || this.closed || !nodes.stage || !nodes.media) {
                press.after = false;
                return true;
            }
            const box = nodes.stage.getBoundingClientRect();
            const ax = press.x - box.left;
            const ay = press.y - box.top;
            // The point of what it shows under the press, at its own size: it stays there,
            // as far as the edges allow, for the whole drag (`zoomAround`).
            press.zooming = {from: event.clientY, scale: this.zoom.scale, ax, ay,
                             px: (ax - this.zoom.x) / this.zoom.scale, py: (ay - this.zoom.y) / this.zoom.scale};
            // Its release is no tap -- no double tap that leaves (`onTaps`).
            heldPresses.set(nodes.tap, event.pointerId);
            nodes.viewer.removeAttribute("data-panning");
            nodes.viewer.setAttribute("data-zooming", "true");
        }
        const zooming = press.zooming;
        this.zoomAround(zooming.scale * Math.exp((event.clientY - zooming.from) * ZOOM_DRAG_PER_PX), zooming);
        return false;
    };

    /** Whether the wheel has zoomed in on what the view shows. */
    Viewer.prototype.zoomed = function () {
        return this.zoom.scale > 1;
    };

    /** Whether the wheel turned in the last ZOOM_QUIET_MS and `more`. */
    Viewer.prototype.justWheeled = function (more) {
        return !!this.wheeledAt && Date.now() - this.wheeledAt < ZOOM_QUIET_MS + (Number(more) || 0);
    };

    /** The wheel over the view: in or out, from its own size up to ZOOM_MOST times, around
     *  the point the gesture began at -- never over a video's bar or the corner's buttons,
     *  which are theirs. A gesture is the wheel's turns with no gap over ZOOM_GESTURE_MS;
     *  within one, a turn the other way counts once ZOOM_TURN_PX of it have come (a
     *  trackpad's pinch, the wheel with Ctrl, at once). */
    Viewer.prototype.wheelZoom = function (event) {
        const nodes = this.nodes;
        if (this.closed || !nodes.media || !nodes.stage) return;
        const path = typeof event.composedPath === "function" ? event.composedPath() : [];
        if ((nodes.bar && path.indexOf(nodes.bar) !== -1) || path.indexOf(nodes.corner) !== -1) return;
        const unit = event.deltaMode === 1 ? WHEEL_LINE_PX : (event.deltaMode === 2 ? WHEEL_PAGE_PX : 1);
        const delta = Number(event.deltaY || 0) * unit;
        if (!delta) return;
        this.stopGlide();
        this.wheels += 1;
        const now = Date.now();
        this.wheeledAt = now;
        const way = delta > 0 ? 1 : -1;
        let gesture = this.wheeling;
        if (!gesture || gesture.media !== nodes.media || now - gesture.last > ZOOM_GESTURE_MS) {
            const box = nodes.stage.getBoundingClientRect();
            const ax = event.clientX - box.left;
            const ay = event.clientY - box.top;
            // The point of what it shows under the pointer as the gesture begins, in its own
            // size: it stays there, as far as the edges allow, for the whole gesture.
            gesture = {media: nodes.media, last: now, way, against: 0, ax, ay,
                       px: (ax - this.zoom.x) / this.zoom.scale, py: (ay - this.zoom.y) / this.zoom.scale};
            this.wheeling = gesture;
        }
        gesture.last = now;
        if (way !== gesture.way && !event.ctrlKey) {
            gesture.against += Math.abs(delta);
            if (gesture.against < ZOOM_TURN_PX) return;
            gesture.way = way;
        }
        gesture.against = 0;
        const scale = this.zoom.scale * Math.exp(-delta * (event.ctrlKey ? PINCH_PER_PX : ZOOM_PER_PX));
        this.zoomAround(scale, gesture);
    };

    /** Zoomed to `scale`, the point `at.px`, `at.py` of what it shows at its own size kept
     *  at `at.ax`, `at.ay` of the stage, as far as its edges allow; back to its own size at 1
     *  or under. Worked out from the gesture's point each time, never from where the edges
     *  last held it, so nothing drifts. */
    Viewer.prototype.zoomAround = function (scale, at) {
        const next = Math.max(1, Math.min(ZOOM_MOST, Number(scale) || 1));
        if (next <= 1.001) {
            this.zoom = {scale: 1, x: 0, y: 0};
        } else {
            this.zoom = {scale: next, x: at.ax - at.px * next, y: at.ay - at.py * next};
        }
        this.placeZoom();
    };

    /** Zoomed to `scale`, the point at `cx`, `cy` of the stage staying under the pointer;
     *  back to its own size at 1 or under. */
    Viewer.prototype.zoomTo = function (scale, cx, cy) {
        const was = this.zoom;
        this.zoomAround(scale, {ax: cx, ay: cy, px: (cx - was.x) / was.scale, py: (cy - was.y) / was.scale});
    };

    /** A zoomed drag let go of while moving: what it shows glides on the way it went and
     *  slows, from the speed of its last `samples` (`{t, x, y}`); `at`, when it was let
     *  go. Stopped by a press, the wheel, another shown, the view put away, or an edge. */
    Viewer.prototype.flick = function (samples, at) {
        this.stopGlide();
        const last = samples[samples.length - 1];
        if (!last || !this.zoomed() || at - last.t > PAN_STALE_MS) return;
        const first = samples.find((sample) => last.t - sample.t <= PAN_SAMPLE_MS) || samples[0];
        const span = last.t - first.t;
        if (!(span > 0)) return;
        let vx = (last.x - first.x) / span;
        let vy = (last.y - first.y) / span;
        const speed = Math.hypot(vx, vy);
        if (speed < PAN_FLICK_SPEED) return;
        if (speed > PAN_MOST_SPEED) {
            vx *= PAN_MOST_SPEED / speed;
            vy *= PAN_MOST_SPEED / speed;
        }
        const win = this.doc.defaultView || window;
        let before = performance.now();
        const step = (now) => {
            this.glide = 0;
            if (this.closed || !this.zoomed()) return;
            const dt = Math.min(Math.max(now - before, 0), 50);
            before = now;
            const aimed = {x: this.zoom.x + vx * dt, y: this.zoom.y + vy * dt};
            this.panTo(aimed.x, aimed.y);
            // Held by an edge: that way it stops.
            if (Math.abs(this.zoom.x - aimed.x) > 0.5) vx = 0;
            if (Math.abs(this.zoom.y - aimed.y) > 0.5) vy = 0;
            const kept = Math.exp(-PAN_FRICTION * dt);
            vx *= kept;
            vy *= kept;
            if (Math.hypot(vx, vy) < PAN_STOP_SPEED) return;
            this.glide = win.requestAnimationFrame(step);
        };
        this.glide = win.requestAnimationFrame(step);
    };

    Viewer.prototype.stopGlide = function () {
        if (!this.glide) return;
        (this.doc.defaultView || window).cancelAnimationFrame(this.glide);
        this.glide = 0;
    };

    /** Zoomed in, what it shows moved to `x`, `y` from the stage's corner, as far as its
     *  edges allow. */
    Viewer.prototype.panTo = function (x, y) {
        if (!this.zoomed()) return;
        this.zoom = {scale: this.zoom.scale, x, y};
        this.placeZoom();
    };

    /** Where the picture or video itself is in the stage at its own size: the element fills
     *  the stage and shows it `object-fit: contain`, so this is the box the picture takes in
     *  it -- the whole stage while its size is not known. */
    Viewer.prototype.fittedBox = function () {
        const nodes = this.nodes;
        const media = nodes.media;
        const box = nodes.stage ? nodes.stage.getBoundingClientRect() : {width: 0, height: 0};
        const width = box.width;
        const height = box.height;
        const natural = !media ? {w: 0, h: 0} : (media.tagName === "VIDEO"
            ? {w: media.videoWidth, h: media.videoHeight} : {w: media.naturalWidth, h: media.naturalHeight});
        if (!(natural.w > 0 && natural.h > 0 && width > 0 && height > 0)) return {left: 0, top: 0, width, height};
        const fit = Math.min(width / natural.w, height / natural.h);
        const w = natural.w * fit;
        const h = natural.h * fit;
        return {left: (width - w) / 2, top: (height - h) / 2, width: w, height: h};
    };

    /** Where the picture or video is on the screen now, zoomed or not, as much of it as the
     *  view shows: the stage's own box from its corner. */
    Viewer.prototype.shownBox = function () {
        const fit = this.fittedBox();
        const box = this.nodes.stage ? this.nodes.stage.getBoundingClientRect() : {width: 0, height: 0};
        const scale = this.zoom.scale;
        const left = Math.max(0, this.zoom.x + fit.left * scale);
        const top = Math.max(0, this.zoom.y + fit.top * scale);
        const right = Math.min(box.width, this.zoom.x + (fit.left + fit.width) * scale);
        const bottom = Math.min(box.height, this.zoom.y + (fit.top + fit.height) * scale);
        return {left, top, width: Math.max(0, right - left), height: Math.max(0, bottom - top)};
    };

    /** The zoom drawn: what it shows kept over the view -- never an edge of it pulled in
     *  past the view's while it is larger than the view, and centred along a side where it
     *  is smaller -- by its own picture's box inside the element (`object-fit: contain`). */
    Viewer.prototype.placeZoom = function () {
        const nodes = this.nodes;
        const media = nodes.media;
        if (!media || !nodes.stage || !nodes.viewer) return;
        if (!this.zoomed()) {
            this.zoom = {scale: 1, x: 0, y: 0};
            nodes.viewer.removeAttribute("data-zoomed");
            media.style.transform = "";
            media.style.transformOrigin = "";
            return;
        }
        this.sharpen();
        const box = nodes.stage.getBoundingClientRect();
        const width = box.width;
        const height = box.height;
        const shown = this.fittedBox();
        const scale = this.zoom.scale;
        const along = (at, start, size, room) => {
            const drawn = size * scale;
            if (drawn <= room) return (room - drawn) / 2 - start * scale;
            return Math.min(-start * scale, Math.max(room - (start + size) * scale, at));
        };
        const x = along(this.zoom.x, shown.left, shown.width, width);
        const y = along(this.zoom.y, shown.top, shown.height, height);
        this.zoom = {scale, x, y};
        nodes.viewer.setAttribute("data-zoomed", "true");
        media.style.transformOrigin = "0 0";
        media.style.transform = "translate(" + x.toFixed(1) + "px, " + y.toFixed(1) + "px) scale("
            + scale.toFixed(4) + ")";
    };

    /** The zone of the picture's five at a point -- "tl", "tm", "tr", "bl", "br" -- or ""
     *  where there is none: over a video, or off the view. As the Gallery Quadrant splits
     *  its preview, over the whole view: the top half in thirds, the bottom in halves. */
    Viewer.prototype.zoneAt = function (x, y) {
        const nodes = this.nodes;
        if (this.video || this.alone || this.closed || !nodes.zones) return "";
        const area = nodes.viewer.getBoundingClientRect();
        if (x < area.left || x >= area.right || y < area.top || y >= area.bottom) return "";
        const width = area.right - area.left;
        const across = x - area.left;
        if (y - area.top < (area.bottom - area.top) / 2) {
            return across < width / 3 ? "tl" : (across < width * 2 / 3 ? "tm" : "tr");
        }
        return across < width / 2 ? "bl" : "br";
    };

    /** A tap on a picture that no second tap followed: its zone's, with nothing drawn over
     *  the picture -- ⬇ to the browser's downloads or the Gallery Quadrant's folder as its
     *  setting says, ✕ back to the conversation, 💾 Forge's Save, ◀ the one before, ▶ the
     *  next. False where no zone is -- a video -- and nothing is done. */
    Viewer.prototype.zoneTap = function (event) {
        const zone = this.zoneAt(event.clientX, event.clientY);
        if (!zone) return false;
        if (zone === "tm") {
            this.close();
        } else if (zone === "bl" || zone === "br") {
            if (!this.move(zone === "bl" ? -1 : 1)) this.refuse(zone);
        } else {
            this.saveShown(zone === "tr" ? "forge" : (savesToFolder() ? "folder" : "download"), zone);
        }
        return true;
    };

    /** A zone that could not do it: `words`, when there are any, said over the view; the
     *  zone itself drawn as it was (at either end, nothing happens). */
    Viewer.prototype.refuse = function (zone, words) {
        if (words) this.say(words);
    };

    /** The zones' words, for a moment. */
    Viewer.prototype.hint = function () {
        const zones = this.nodes.zones;
        if (!zones) return;
        zones.classList.add("hint");
        window.clearTimeout(this.zoneTimers.hint);
        this.zoneTimers.hint = window.setTimeout(() => zones.classList.remove("hint"), ZONE_HINT_MS);
    };

    /** The top-left zone's words as the settings say now: ⬇ Download or ⬇ Folder. The
     *  zones are the whole view, whatever its size. */
    Viewer.prototype.layoutZones = function () {
        const nodes = this.nodes;
        if (!nodes.zones || this.closed) return;
        const left = savesToFolder() ? FOLDER_LABEL : DOWNLOAD_LABEL;
        if (nodes.cells.tl.textContent !== left) nodes.cells.tl.textContent = left;
    };

    /** The picture shown, saved: `download` to the browser's downloads, the whole
     *  picture; `folder` into the Gallery Quadrant's folder and `forge` into Forge's Save
     *  folder, by the server, for what a macro made (mc_plus_jobs.save_output). A picture
     *  of yours goes to the downloads, and Forge's Save keeps only what a macro made. */
    Viewer.prototype.saveShown = function (to, zone) {
        const item = this.item;
        if (!item) return;
        const made = outputOf(item.url);
        if (!made && to === "forge") {
            this.refuse(zone, "Forge's Save keeps what a macro made: ⬇ downloads your own picture.");
            return;
        }
        if (to === "download" || !made) {
            const macro = String((item.made && item.made.macro) || (made ? "macro" : "picture"))
                .replace(/[^a-z0-9._-]/gi, "") || "picture";
            const name = macro + (made ? "-" + made.job + "-" + made.index : "") + ".png";
            const media = this.nodes.media;
            const shown = media && (media.currentSrc || media.getAttribute("src"));
            const whole = this.load && item.url ? () => this.load(item.url) : () => shown;
            if (to === "folder") this.say("Downloading: only what a macro made goes into the folder.");
            Promise.resolve().then(whole).then((href) => {
                if (!href) throw new Error("It has not loaded yet.");
                download(this.doc, href, name);
            }).catch((error) => this.refuse(zone, failure(error, "It could not be downloaded.")));
            return;
        }
        api("/output/" + encodeURIComponent(made.job) + "/" + made.index + "/save", {json: {to}})
            .catch((error) => this.refuse(zone, failure(error, "It could not be saved.")));
    };

    /** What a hold does to `item` (`attachers`): what the element it was opened on
     *  does; a message's picture's where it is drawn; and what a card made, by its
     *  number, whether or not its run is drawn on the page. Null when it does nothing. */
    Viewer.prototype.attacherOf = function (item) {
        // The Gallery's own: each of its pictures and videos says what a hold does to it.
        if (item.attacher) return item.attacher;
        if (item.opened) return attachers.get(this.source) || null;
        const cards = this.cards;
        if (item.own) {
            const drawn = cards.ownPicture(item.url);
            return (drawn && attachers.get(drawn)) || null;
        }
        const ref = item.ref;
        if (!ref) return null;
        return {
            word: mediaWord(ref),
            attach: () => cards.attach(ref, this.nodes.media, item.made),
            attached: () => cards.attachedRefs().some((one) => one.kind === ref.kind
                                                     && Number(one.number) === ref.number),
        };
    };

    /** A hold: what it shows attached to your next message, or taken off it, as a
     *  hold on its card does, and said over it for a moment. */
    Viewer.prototype.attach = function () {
        const attacher = this.attacherOf(this.item);
        if (!attacher || this.closed) return "";
        const done = attacher.attach(this);
        if (done) {
            this.say(done === "attached" ? attacher.word + " is attached to your next message"
                : attacher.word + " is no longer attached");
        }
        if (done === "attached") this.ringAttached(false);
        else if (done === "taken off") this.ringAttached(true);
        else this.unring();
        this.paint();
        return done;
    };

    /** Just attached -- or, `off`, just taken off by the same hold (2026-12-21: "a different
     *  color border for removing it by the same action ... Make it subtle"): a ring around
     *  what it shows, for ATTACHED_RING_MS, then faded out and gone; taken off, a thinner one
     *  in a soft red. Never drawn for one that was attached before the view showed it. */
    Viewer.prototype.ringAttached = function (off) {
        const nodes = this.nodes;
        if (this.closed || !nodes.viewer) return;
        this.unring();
        const box = this.shownBox();
        const ring = make(this.doc, "div", off ? "ring off" : "ring");
        ring.setAttribute("aria-hidden", "true");
        ring.style.left = box.left.toFixed(1) + "px";
        ring.style.top = box.top.toFixed(1) + "px";
        ring.style.width = box.width.toFixed(1) + "px";
        ring.style.height = box.height.toFixed(1) + "px";
        nodes.viewer.appendChild(ring);
        nodes.ring = ring;
        this.ringTimers = [
            window.setTimeout(() => ring.classList.add("fading"), ATTACHED_RING_MS),
            window.setTimeout(() => this.unring(), ATTACHED_RING_MS + RING_FADE_MS),
        ];
    };

    /** The ring, gone at once: moved on, closed, or another drawn in its place. */
    Viewer.prototype.unring = function () {
        (this.ringTimers || []).forEach((timer) => window.clearTimeout(timer));
        this.ringTimers = [];
        const ring = this.nodes && this.nodes.ring;
        if (ring && ring.parentNode) ring.parentNode.removeChild(ring);
        if (this.nodes) this.nodes.ring = null;
    };

    /** A line over the view for a moment. */
    Viewer.prototype.say = function (text) {
        const viewer = this.nodes.viewer;
        if (!viewer) return;
        let toast = this.nodes.toast;
        if (!toast) {
            toast = make(this.doc, "div", "toast");
            toast.setAttribute("role", "status");
            viewer.appendChild(toast);
            this.nodes.toast = toast;
        }
        toast.textContent = text;
        toast.hidden = false;
        window.clearTimeout(this.toastTimer);
        this.toastTimer = window.setTimeout(() => {
            toast.hidden = true;
        }, SAVED_MS);
    };

    /** The browser's full screen for it, where the browser allows one. */
    Viewer.prototype.enter = function () {
        const host = this.host;
        const ask = host.requestFullscreen || host.webkitRequestFullscreen;
        if (typeof ask !== "function" || this.doc.fullscreenEnabled === false) return;
        this.wakeNow();
        this.wakePage = restPage(this.doc, host);
        // Refused, the overlay stands in, and the page under it is as it was.
        const refused = () => this.wakeNow();
        try {
            const asked = ask.call(host, {navigationUI: "hide"});
            if (asked && typeof asked.catch === "function") asked.catch(refused);
        } catch (error) {
            refused();
        }
    };

    /** The page under it as it was, if it was put to rest (`restPage`). */
    Viewer.prototype.wakeNow = function () {
        const wake = this.wakePage;
        this.wakePage = null;
        if (wake) wake();
    };

    /** The page under `host`, which covers it all, left as it is laid out until the
     *  function this answers is called. The browser's full screen gives the window another
     *  size as it comes and as it goes, and restyles every element of the page for it: the
     *  whole of Forge's page and the conversation were laid out again twice for a view that
     *  hides them, half a second and more each way (2026-12-29: "It's also very slow to
     *  enter and exit the full screen image"). What the page holds is skipped by the browser
     *  meanwhile (`content-visibility`; one without it lays it out as before), each part
     *  keeping its width and its height, so that nothing scrolls and a script that fits the
     *  page to the window finds what it reads laid out already. */
    function restPage(doc, host) {
        const win = doc.defaultView || window;
        const rested = [];
        Array.prototype.slice.call((doc.body && doc.body.children) || []).forEach((part) => {
            if (part === host || !part.style || !part.getClientRects().length) return;
            const how = win.getComputedStyle(part);
            const px = (name) => parseFloat(how.getPropertyValue(name)) || 0;
            const box = part.getBoundingClientRect();
            const wide = box.width - px("padding-left") - px("padding-right")
                - px("border-left-width") - px("border-right-width");
            const tall = box.height - px("padding-top") - px("padding-bottom")
                - px("border-top-width") - px("border-bottom-width");
            const width = Math.max(0, how.boxSizing === "border-box" ? box.width : wide) + "px";
            rested.push([part, {width, "min-width": width, "max-width": width,
                                "contain-intrinsic-size": Math.max(0, wide) + "px " + Math.max(0, tall) + "px",
                                "content-visibility": "hidden"}]);
        });
        const undo = [];
        rested.forEach(([part, rules]) => {
            Object.keys(rules).forEach((name) => {
                const was = [part.style.getPropertyValue(name), part.style.getPropertyPriority(name)];
                part.style.setProperty(name, rules[name], "important");
                undo.push(() => {
                    if (was[0]) part.style.setProperty(name, was[0], was[1]);
                    else part.style.removeProperty(name);
                });
            });
        });
        return () => {
            undo.splice(0).forEach((one) => one());
        };
    }

    Viewer.prototype.screenChanged = function () {
        if (this.closed) return;
        const held = fullscreenOf(this.doc);
        const over = this.over;
        this.over = held;
        this.paintWhole();
        if (held === this.host) {
            this.entered = true;
            return;
        }
        // Its own ⛶ (`pressWhole`): it stays, in the browser's window.
        if (this.staying) {
            this.staying = false;
            this.entered = false;
            this.wakeNow();
            return;
        }
        // Ended by the browser: Escape, a back gesture, another tab -- its own, or the
        // page's (focus mode's), which it was shown over.
        if (this.entered || (over && !held)) this.close(true);
    };

    Viewer.prototype.key = function (event) {
        if (this.closed || event.isComposing) return;
        const take = () => {
            event.preventDefault();
            event.stopPropagation();
        };
        if (event.key === "Escape") {
            take();
            this.close();
            return;
        }
        if (event.ctrlKey || event.metaKey || event.altKey) return;
        const key = event.key;
        // ← and → move (2026-12-11) -- a TV remote's or a phone's D-pad sends them,
        // some as Left and Right -- and with Shift they are a video's five seconds.
        // The scrubber's own while it has the keyboard.
        const step = key === "ArrowLeft" || key === "Left" ? -1 : (key === "ArrowRight" || key === "Right" ? 1 : 0);
        if (step) {
            if (event.target === this.nodes.scrub || (this.host && this.host.shadowRoot
                && this.host.shadowRoot.activeElement === this.nodes.scrub)) return;
            if (!event.shiftKey) {
                take();
                this.move(step);
            } else if (this.video) {
                take();
                this.seekBy(step * SEEK_STEP_S);
            }
            return;
        }
        if (!this.video) return;
        if (key === " " || key === "k" || key === "K") {
            take();
            this.playPause();
        } else if (key === "m" || key === "M") {
            take();
            this.nodes.media.muted = !this.nodes.media.muted;
        }
    };

    /** A video starts where the one it came from was, and plays; that one waits. */
    Viewer.prototype.start = function () {
        const media = this.nodes.media;
        const source = this.source;
        const from = Number(source.currentTime) || 0;
        const begin = () => {
            if (this.closed) return;
            if (from > 0) {
                try {
                    media.currentTime = from;
                } catch (error) { /* from the start */ }
            }
            const played = media.play();
            if (played && typeof played.catch === "function") played.catch(() => this.paint());
        };
        if (media.readyState >= 1) begin();
        else media.addEventListener("loadedmetadata", begin, {once: true});
        try {
            source.pause();
        } catch (error) { /* fine */ }
    };

    Viewer.prototype.playPause = function () {
        const media = this.nodes.media;
        if (!this.video || !media || this.closed) return;
        if (media.paused || media.ended) {
            const played = media.play();
            if (played && typeof played.catch === "function") played.catch(() => this.paint());
        } else {
            media.pause();
        }
    };

    Viewer.prototype.seekTo = function (share, near) {
        const media = this.nodes.media;
        const length = Number(media.duration);
        if (!isFinite(length) || length <= 0) return;
        const at = Math.min(Math.max(share, 0), 1) * length;
        if (near && typeof media.fastSeek === "function") media.fastSeek(at);
        else media.currentTime = at;
        this.paint();
    };

    Viewer.prototype.seekBy = function (seconds) {
        const media = this.nodes.media;
        const length = Number(media.duration);
        if (!isFinite(length) || length <= 0) return;
        media.currentTime = Math.min(Math.max((Number(media.currentTime) || 0) + seconds, 0), length);
        this.paint();
    };

    /** The controls over the video, or none: the reader's, kept by this browser. */
    Viewer.prototype.toggleBar = function () {
        const viewer = this.nodes.viewer;
        const shown = viewer.getAttribute("data-bar") !== "shown";
        viewer.setAttribute("data-bar", shown ? "shown" : "hidden");
        keep(VIEWER_BAR_KEY, shown ? "shown" : "hidden");
        this.paint();
    };

    Viewer.prototype.paint = function () {
        if (this.closed) return;
        const nodes = this.nodes;
        // Where it is among the conversation's pictures and videos: ‹ › stop at either
        // end, and with nothing to move to neither they nor the count show.
        const count = this.items.length;
        const where = (this.at + 1) + " of " + count;
        if (nodes.count.textContent !== where) nodes.count.textContent = where;
        const came = this.fresh.length ? this.fresh.length + " new \u203a" : "";
        if (nodes.fresh.textContent !== came) nodes.fresh.textContent = came;
        nodes.fresh.hidden = !came;
        nodes.goto.hidden = !(this.item && typeof this.item.goTo === "function");
        [nodes.back, nodes.next, nodes.count].forEach((node) => {
            node.hidden = count < 2;
        });
        nodes.back.disabled = this.at === 0;
        nodes.next.disabled = this.at === count - 1;
        // Nothing lasting says it is attached to your next message: the chip over Send and
        // its card do; here only the ring for a moment as it is attached (`ringAttached`).
        if (!this.video) return;
        const media = nodes.media;
        const playing = !media.paused && !media.ended;
        const glyph = playing ? "❚❚" : "▶︎";
        if (nodes.play.textContent !== glyph) nodes.play.textContent = glyph;
        nodes.play.setAttribute("aria-label", playing ? "Pause" : "Play");
        const length = Number(media.duration);
        const at = Number(media.currentTime) || 0;
        const words = clock(at) + " / " + clock(isFinite(length) ? length : 0);
        if (nodes.time.textContent !== words) nodes.time.textContent = words;
        if (!this.scrubbing && isFinite(length) && length > 0) {
            const value = String(Math.round(Math.min(at / length, 1) * 1000));
            if (nodes.scrub.value !== value) nodes.scrub.value = value;
        }
        const silent = media.muted || media.volume === 0;
        const sound = silent ? "🔇" : "🔊";
        if (nodes.sound.textContent !== sound) nodes.sound.textContent = sound;
        nodes.sound.setAttribute("aria-label", silent ? "Sound on" : "Sound off");
        const shown = nodes.viewer.getAttribute("data-bar") === "shown";
        const label = shown ? "Hide controls" : "Show controls";
        if (nodes.toggle.textContent !== label) nodes.toggle.textContent = label;
        nodes.toggle.setAttribute("aria-pressed", String(shown));
    };

    /** Put away: its own full screen left -- never the page's -- and a video's
     *  place handed back to the one it came from, while that is the one shown.
     *  `byBrowser`: the browser has already left it. */
    Viewer.prototype.close = function (byBrowser) {
        if (this.closed) return;
        this.closed = true;
        if (viewing === this) viewing = null;
        this.stopGlide();
        window.clearTimeout(this.loadingTimer);
        this.ahead = null;
        viewsRun += 1;
        if (this.cards) this.cards.nearSoon();
        Object.keys(this.zoneTimers).forEach((name) => window.clearTimeout(this.zoneTimers[name]));
        this.unring();
        const doc = this.doc;
        const media = this.nodes.media;
        if (this.video && media) {
            const at = Number(media.currentTime);
            if (this.item.opened && isFinite(at) && this.source.isConnected) {
                try {
                    this.source.currentTime = at;
                } catch (error) { /* not seekable yet */ }
            }
            try {
                media.pause();
            } catch (error) { /* gone */ }
        }
        this.undo.forEach((undo) => {
            try {
                undo();
            } catch (error) { /* its document is gone */ }
        });
        this.undo = [];
        let done = false;
        const remove = () => {
            if (done) return;
            done = true;
            if (this.video && media) {
                try {
                    media.removeAttribute("src");
                    media.load();
                } catch (error) { /* gone */ }
            }
            if (this.host && this.host.parentNode) this.host.parentNode.removeChild(this.host);
            this.wakeNow();
            const before = this.before;
            if (before && before.isConnected && typeof before.focus === "function") {
                try {
                    before.focus({preventScroll: true});
                } catch (error) { /* fine */ }
            }
            const holder = this.holder;
            this.holder = null;
            if (holder && typeof holder.letGo === "function") holder.letGo();
        };
        if (byBrowser || fullscreenOf(doc) !== this.host) {
            remove();
            return;
        }
        // Taken out only once the browser has let it go: removed first, the exit
        // that follows would be the page's own full screen's.
        ["fullscreenchange", "webkitfullscreenchange"].forEach((type) => {
            doc.addEventListener(type, remove, {once: true});
        });
        window.setTimeout(remove, 1500);
        const leave = doc.exitFullscreen || doc.webkitExitFullscreen;
        try {
            const left = leave.call(doc);
            if (left && typeof left.then === "function") left.then(remove, remove);
        } catch (error) {
            remove();
        }
    };

    /** `media` -- a card's picture or video, a message's picture or a Gallery's tile --
     *  full screen. `from`: `{cards, url}`, the cards of the conversation it is in and
     *  its address, to move from it through the conversation's others; or `{list, load,
     *  url}`, the Gallery's -- what it moves through (`[{kind, url}]`), how one is
     *  fetched, and its address. `kind`, "video" or "image", when `media` is a video's
     *  first frame. `alone`: a picture of no conversation, with a ✕ and no zones.
     *  Without, it alone. */
    function openViewer(media, from) {
        if (!media || (media.tagName !== "IMG" && media.tagName !== "VIDEO")) return null;
        if (viewing && !viewing.closed) viewing.close();
        const made = new Viewer(media, from);
        if (!made.open()) return null;
        viewing = made;
        return made;
    }

    // -- a reply's cards, wherever the conversation is drawn ------------------------------- //
    //
    // The room, the Forge Assistant's panel and the WanGP studio each keep one of these for
    // the conversation they draw: a card in every reply for each macro it called -- what it
    // is doing, its prompt (to change and Run when the thread asks first), what it made,
    // Cancel while it runs and Again once it is over, a Forge run's progress -- and the
    // number a picture of yours goes by on your message. What each knows
    // of the thread's jobs is its own, asked after only while it is on screen and one of
    // them runs. Its place tells it the rest:
    //
    //   doc()               the document its nodes are made in
    //   store()             the conversation's store
    //   shown()             whether the place is on screen now
    //   bubbles()           every message drawn: [{node, row}], the reply being written
    //                       its row as drawn, `provisional`, with the words so far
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
        // What each bubble was last painted from (`paint`, `asPainted`), and what was last
        // taken in (`merge`).
        this.painted = new Map();
        this.merged = null;
        this.view = null;
        this.nearFor = "";
        this.pollTimer = 0;
        this.progressTimer = 0;
        this.polling = false;
        this.progressing = false;
        this.refreshTimers = [];
        this.catalogAsked = false;
        // Again's runs of a call, one card a call (`groupsOf`): the run the reader
        // turned to, by its call; how many runs each call had when last drawn, so
        // a new one is shown as it comes; and the runs an Again made that the reply
        // does not list yet.
        this.chosen = new Map();
        this.counts = new Map();
        this.added = new Map();
        // Again's runs in one row, by their call: whether the reader turned it to one
        // run at a time (`rowOpen`), and the row itself with what it was drawn from and
        // where it was scrolled to, moved from card to card as the run shown changes
        // (`paintGallery`).
        this.galleries = new Map();
        this.strips = new Map();
        // How far each run had got, by its id, as its tiles' bars last said: never less
        // while it is made (`tileShare`).
        this.tileShares = new Map();
        // The reply being written at each place in a thread (`p:<thread>:<index>`): the key
        // of its row, which names the reply (`provisional`), so another reply written there
        // after it was not saved starts a row of its own, and the reply saved takes its row
        // over (`takeOver`).
        this.writingAt = new Map();
        // Your pictures on your messages, as drawn: each figure's name, so the one
        // attached to the next message is marked (`markAttached`).
        this.figures = new Map();
        // The cards drawn, watched for a change of width: a card's lone picture is as
        // tall as a picture of its row of runs would be (`fitCardMedia`).
        this.mediaWatch = null;
        this.watched = new Set();
        // The LoRA compares of the thread's replies, by the compare's id
        // (forge_assistant_compare.js): each keeps its node, and what is being chosen on
        // it, through every redraw.
        this.compares = new Map();
        // The pictures' boxes of the thread's replies, the same way (forge_assistant_boxes.js).
        this.boxes = new Map();
        // And the notes the thread's replies show (forge_assistant_inspect.js).
        this.inspects = new Map();
        EVERY_CARDS.add(this);
    }

    /** What a LoRA compare and the Lora Viewer are given of this place. */
    Cards.prototype.compareEnv = function () {
        return {
            doc: () => this.ask("doc"),
            api,
            loraPicture,
            picture: (url) => {
                const store = this.store();
                return store && typeof store.picture === "function" ? store.picture(url)
                    : Promise.reject(new Error("There is no picture."));
            },
            tell: (text, kind) => this.tell(text, kind),
            selection: () => {
                const selection = (this.view && this.view.selection) || {};
                return {character: String(selection.character || ""), thread: String(selection.thread || "")};
            },
            // The reply read again with what it holds now, and a run of it asked after.
            done: (found) => {
                if (found && found.job) {
                    this.mergeJob(found.job);
                    if (this.view) this.busyByKey.set(viewKey(this.view), true);
                }
                // A macro saved, or a new one: the lists that show them read them again.
                loadCatalog(true).catch(() => null);
                const store = this.store();
                if (store && typeof store.refresh === "function") {
                    Promise.resolve(store.refresh()).catch(() => null);
                }
                this.afterJob();
                this.schedule();
            },
        };
    };

    /** A reply's LoRA compare: what the message before it asked for, drawn under its
     *  words -- while they are still being written too. */
    Cards.prototype.compareOf = function (data, writing) {
        const compare = loraCompare();
        if (!compare || !data || !data.id) return null;
        let panel = this.compares.get(data.id);
        if (!panel) {
            panel = new compare.Panel(this.compareEnv());
            this.compares.set(data.id, panel);
        }
        try {
            return panel.update(data, writing);
        } catch (error) {
            console.warn("Conversation+: a LoRA compare could not be drawn", error);
            return null;
        }
    };

    /** The editor of the boxes the message before a reply opened, drawn under its words. */
    Cards.prototype.boxesOf = function (data, writing) {
        const editor = boxEditor();
        if (!editor || !data || !data.id) return null;
        let panel = this.boxes.get(data.id);
        if (!panel) {
            panel = new editor.Panel(this.compareEnv());
            this.boxes.set(data.id, panel);
        }
        try {
            return panel.update(data, writing);
        } catch (error) {
            console.warn("Conversation+: a picture's boxes could not be drawn", error);
            return null;
        }
    };

    /** The notes the message before a reply asked to see, drawn under its words. */
    Cards.prototype.inspectOf = function (data) {
        const found = inspector();
        if (!found || !data || !data.id) return null;
        let panel = this.inspects.get(data.id);
        if (!panel) {
            panel = new found.Panel(this.compareEnv());
            this.inspects.set(data.id, panel);
        }
        try {
            return panel.update(data);
        } catch (error) {
            console.warn("Conversation+: a picture's notes could not be drawn", error);
            return null;
        }
    };

    /** The LoRAs button of a card: the Lora Viewer on what its macro runs with here. */
    Cards.prototype.openLoras = function (macro, job, opener) {
        const compare = loraCompare();
        if (!compare) {
            this.tell("The LoRAs could not be opened. Reload the page.", "warn");
            return Promise.resolve(false);
        }
        return compare.openMacro(this.compareEnv(), macro, job || "", opener);
    };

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

    // -- a hold attaches -------------------------------------------------------- //
    //
    // A hold on a picture or video of the thread's -- what a card made, in the row of
    // Again's runs or full screen, or a picture of yours on your message -- attaches
    // it to the next message of this place's conversation: one of the draft's
    // attachments, as a picture from the paperclip is, but by its number (`ref`), so
    // the server sends the thread's own copy and the prompt a macro made it from with
    // it (mc_llm_conversation_ops, `media`). A hold on another adds it beside the
    // first (2026-12-10: the user asked for several pictures in one message), up to
    // the most a message carries; a video goes alone. Each is marked where it is
    // drawn, and a second hold on it, or its ✕ in the composer, takes it off.

    /** What the draft carries now of the thread's own: every `{kind, number}`. */
    Cards.prototype.attachedRefs = function () {
        const store = this.store();
        if (!store || typeof store.draft !== "function" || !this.view) return [];
        return attachedTo(store.draft(draftKeyOf(this.view))).filter((one) => one.ref).map((one) => one.ref);
    };

    /** Attach `ref` -- `{kind, number}` -- to the next message, after what it carries
     *  already, `media` its picture or video where it is drawn and `made` what a macro
     *  made it from; or take it off when it is attached. A video takes the place of
     *  everything attached, and a picture the place of a video, once you say so.
     *  "attached", "taken off", or "" for nothing done. */
    Cards.prototype.attach = function (ref, media, made) {
        const store = this.store();
        const kind = ref && ref.kind === "video" ? "video" : "image";
        const number = Number(ref && ref.number) || 0;
        // `thread`: another thread's, held in the Gallery, attached by reference.
        const thread = String((ref && ref.thread) || "");
        const word = thread ? String((ref && ref.word) || (kind === "video" ? "That video" : "That picture"))
            : mediaWord({kind, number});
        if (!store || typeof store.addAttachment !== "function" || typeof store.draft !== "function"
            || !this.view) {
            this.tell("Nothing can be attached here.", "warn");
            return "";
        }
        const key = draftKeyOf(this.view);
        const held = attachedTo(store.draft(key)).filter((one) => one.state !== "failed");
        const same = held.find((one) => one.ref && one.ref.kind === kind && Number(one.ref.number) === number
                                   && String(one.ref.thread || "") === thread);
        if (same) {
            store.removeAttachment(same.localId, key);
            this.markAttached();
            this.tell(word + " is no longer attached to your next message.", "info");
            return "taken off";
        }
        const replaced = kind === "video" ? held : held.filter((one) => one.kind === "video");
        if (replaced.length) {
            if (!window.confirm(kind === "video" ? "Replace what is already attached to this message?"
                : "Replace the video already attached to this message?")) return "";
            // An upload it replaces is given up the shell's own way.
            const shell = NS.shell;
            if (shell && typeof shell.dropAttachment === "function") {
                replaced.filter((one) => one.token).forEach((one) => shell.dropAttachment(key, store, one.localId));
            }
        }
        const kept = made && typeof made === "object" && String(made.prompt || "").trim()
            ? {macro: String(made.macro || ""), prompt: String(made.prompt)} : null;
        if (!store.addAttachment({localId: newId(), state: "ready",
                                  ref: thread ? {kind, number, thread} : {kind, number},
                                  kind: kind === "video" ? "video" : "", name: word,
                                  preview: media ? thumbOf(media) : "", made: kept}, key)) {
            this.tell(TOO_MANY_PICTURES, "info");
            return "";
        }
        this.markAttached();
        this.tell(word + " is attached to your next message.", "info");
        return "attached";
    };

    /** Every one attached marked wherever this place draws it, and nothing else. */
    Cards.prototype.attachedKey = function () {
        return this.attachedRefs().map((ref) => (ref.thread || "") + ":" + ref.kind + ":" + ref.number).join(",");
    };

    Cards.prototype.markAttached = function () {
        this.attachedDrawn = this.attachedKey();
        const wanted = new Set(this.attachedRefs().filter((ref) => !ref.thread).map((ref) =>
            (ref.kind === "video" ? "video." : "image.") + (Number(ref.number) || 0)));
        this.drawnCards.forEach((entry) => {
            const card = entry && entry.node;
            if (!card || typeof card.querySelectorAll !== "function") return;
            Array.prototype.forEach.call(card.querySelectorAll("[data-media]"), (node) => {
                const on = wanted.has(node.getAttribute("data-media"));
                if (node.classList.contains("is-attached") !== on) node.classList.toggle("is-attached", on);
            });
        });
        this.figures.forEach((entry, figure) => {
            if (!figure.isConnected) {
                this.figures.delete(figure);
                return;
            }
            markFigure(figure, !!entry && wanted.has(entry.name));
        });
    };

    /** A picture of yours on your message, marked as one attached is: drawn by its
     *  view's own rules, so with its own declarations. */
    function markFigure(figure, on) {
        if (figure.hasAttribute("data-attached") === on) return;
        if (on) {
            figure.setAttribute("data-attached", "true");
            figure.style.setProperty("outline", "3px solid var(--color-accent, #2563eb)");
            figure.style.setProperty("outline-offset", "2px");
        } else {
            figure.removeAttribute("data-attached");
            figure.style.removeProperty("outline");
            figure.style.removeProperty("outline-offset");
        }
    }

    /** The view the place drew: its jobs taken in, its cards drawn, and asked after
     *  while one of them runs. */
    Cards.prototype.draw = function (view) {
        if (!view) return;
        const key = viewKey(view);
        // A thread opened here: asked once, at its opening, whether its work waits.
        if (!this.opened || this.opened.key !== key) this.opened = {key, asked: false, polled: false};
        this.view = view;
        this.merge(view);
        const changed = this.paint(true);
        this.schedule();
        this.resumeHeld();
        if (!changed && this.nearFor) return;
        // A thread opened, or a picture more in it: not every time it is drawn.
        const pictures = this.threadKey() + " " + this.mediaList().length;
        if (pictures !== this.nearFor) this.nearSoon();
    };

    /** Which conversation it draws, as what it holds for it is kept by. */
    Cards.prototype.threadKey = function () {
        return this.view ? viewKey(this.view) : "";
    };

    /** In a moment, the pictures around where the reader is in the thread, ready for full
     *  screen (`near`); after a scroll, once they have been still for VIEWS_SCROLLED_MS. */
    Cards.prototype.nearSoon = function (scrolled) {
        const timer = scrolled ? "nearScrollTimer" : "nearTimer";
        window.clearTimeout(this[timer]);
        this[timer] = window.setTimeout(() => this.near(), scrolled ? VIEWS_SCROLLED_MS : VIEWS_SOON_MS);
    };

    /** The pictures of the messages on screen, the last first, then the one after, the one
     *  before, and so on out from there. */
    Cards.prototype.near = function () {
        if (viewing || !this.view || !this.shown()) return;
        const bubbles = (this.ask("bubbles") || []).filter((entry) => entry && entry.node && entry.row
            && entry.node.isConnected);
        if (!bubbles.length) return;
        const scroller = scrollerOf(bubbles[0].node);
        if (scroller && this.nearScroller !== scroller) {
            if (this.nearScroller) this.nearScroller.removeEventListener("scroll", this.nearScrolled);
            this.nearScroller = scroller;
            this.nearScrolled = () => this.nearSoon(true);
            scroller.addEventListener("scroll", this.nearScrolled, {passive: true});
        }
        const box = scroller ? scroller.getBoundingClientRect() : {top: 0, bottom: window.innerHeight};
        let first = Infinity;
        let last = -1;
        bubbles.forEach(({node, row}) => {
            const at = node.getBoundingClientRect();
            if (at.bottom <= box.top || at.top >= box.bottom) return;
            first = Math.min(first, Number(row.index));
            last = Math.max(last, Number(row.index));
        });
        if (last < 0) return;
        const items = this.mediaList();
        this.nearFor = this.threadKey() + " " + items.length;
        const seen = items.filter((item) => item.row >= first && item.row <= last).reverse();
        // Where in the list the screen is, when nothing on it has a picture.
        const after = items.findIndex((item) => item.row > last);
        const end = after === -1 ? items.length : after;
        const rest = [];
        for (let step = 0; step < items.length; step += 1) {
            rest.push(items[end + step], items[end - seen.length - 1 - step]);
        }
        loadViews(this.store(), seen.concat(rest), this.threadKey(), 0);
    };

    /** A Conversation+ thread opened in this place while what it was doing waits for
     *  another conversation's message -- its reply paused, its pictures held -- goes on
     *  (POST /resume; 2026-12-21: "switching back to that thread should continue what was
     *  queued for generation, or text that being written"). Asked at the opening alone,
     *  from what the view and the first answer about its jobs show: a thread left on
     *  screen while a message is sent in another stays held until it is opened again.
     *  The room asks it of /ready itself (`readies`). */
    Cards.prototype.resumeHeld = function () {
        const opened = this.opened;
        const view = this.view;
        if (!opened || opened.asked) return;
        // The room's own /ready, posted as it opens a thread, goes on with what waits there.
        if (this.owner.readies) {
            opened.asked = true;
            return;
        }
        if (!view || !plusOn(view) || !this.shown()) return;
        const selection = view.selection || {};
        if (!selection.character || !selection.thread || viewKey(view) !== opened.key) return;
        const operation = view.operation;
        const reply = !!operation && !operation.terminal
            && String(operation.status || "").indexOf(HELD_REPLY) === 0;
        const pictures = this.idsOf().some((id) => {
            const job = this.jobs.get(id);
            return !!job && !!job.held;
        });
        if (!reply && !pictures) {
            // Nothing waits that the view knows of: the thread's first answer about its jobs
            // has the last word.
            if (opened.polled) opened.asked = true;
            return;
        }
        opened.asked = true;
        api("/resume", {json: {character: selection.character, thread: selection.thread}}).then(() => {
            if (this.view && viewKey(this.view) === opened.key) this.poll();
        }, () => null);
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
        this.painted = new Map();
        this.merged = null;
        this.live = new Map();
        this.strips.forEach((kept) => this.forgetStrip(kept));
        this.strips = new Map();
        this.writingAt = new Map();
        this.figures = new Map();
        if (this.mediaWatch) {
            try {
                this.mediaWatch.disconnect();
            } catch (error) { /* its document is gone */ }
        }
        this.mediaWatch = null;
        if (this.rowWatch) {
            try {
                this.rowWatch.disconnect();
            } catch (error) { /* its document is gone */ }
        }
        this.rowWatch = null;
        this.watched = new Set();
        this.view = null;
    };

    Cards.prototype.idsOf = function () {
        return this.view ? (this.idsByKey.get(viewKey(this.view)) || []) : [];
    };

    Cards.prototype.mergeJob = function (job) {
        if (!job || !job.id) return false;
        const had = this.jobs.get(job.id);
        if (had === job) return false;
        if (had && job.state !== "gone" && (Number(had.seq) || 0) > (Number(job.seq) || 0)) return false;
        if (had && rowMark(had) === rowMark(job)) return false;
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
        // Nothing read since: the view is drawn again for a piece of a reply, a key typed.
        const messages = (view.conversation && view.conversation.messages) || null;
        const last = this.merged;
        if (last && last.key === key && last.plus === plus && last.messages === messages) return;
        this.merged = {key, plus, messages};
        const ids = new Set(this.idsByKey.get(key) || []);
        ((view.conversation && view.conversation.messages) || []).forEach((row) => {
            (row.plus_jobs || []).forEach((id) => ids.add(id));
        });
        // The thread's jobs the view brought are the thread's, as the poll's are -- a job
        // started as its call was written among them, before any reply names it.
        if (plus && plus.jobs) Object.keys(plus.jobs).forEach((id) => ids.add(id));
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
        // A Conversation+ reply being written: the jobs its calls start as they are
        // written fill its gallery's frames (`provisional`).
        const operation = this.view.operation;
        if (plusOn(this.view) && operation && !operation.terminal) return true;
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
            + "&thread=" + encodeURIComponent(selection.thread) + this.sinceOf(key);
        return api(path, {deadline: REQUEST_MS}).then((found) => {
            this.askedAt = {key, at: String(found.at || "")};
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
            if (changed && this.view) this.paint(true);
            if (this.opened && this.opened.key === key) {
                this.opened.polled = true;
                this.resumeHeld();
            }
            return true;
        }).catch(() => false).then((done) => {
            this.polling = false;
            this.schedule();
            return done;
        });
    };

    /** What a poll says of the one before it: where the changes stood then, so the server
     *  answers the jobs that changed after it and not every job of a long thread again --
     *  once every job this thread's replies name is here. */
    Cards.prototype.sinceOf = function (key) {
        const last = this.askedAt;
        if (!last || last.key !== key || !last.at) return "";
        const whole = this.idsOf().every((id) => this.jobs.has(id) && !this.starting(id));
        return whole ? "&since=" + encodeURIComponent(last.at) : "";
    };

    Cards.prototype.forgeRunning = function () {
        return this.idsOf().map((id) => this.jobs.get(id))
            .filter((job) => job && job.state === "running" && job.lane === "forge" && job.task);
    };

    /** Forge's own progress for a macro's run: how far and how long, from the route
     *  Forge's progress bar asks. */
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
                // How far, never Forge's live preview: a tile is empty until its own
                // picture comes (`paintLive`).
                body: JSON.stringify({id_task: job.task, id_live_preview: -1, live_preview: false}),
                signal: controller ? controller.signal : undefined,
            }).then((response) => (response.ok ? response.json() : null)).then((found) => {
                if (!found) return;
                const now = Object.assign({}, live, {
                    share: typeof found.progress === "number" ? found.progress : live.share,
                    eta: typeof found.eta === "number" ? found.eta : null,
                    text: found.queued ? String(found.textinfo || "Waiting for Forge…") : "",
                });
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

    /** What a bubble's cards are painted from, beside its own row: each run of its gallery
     *  as it is known now, the one chosen, and whether its message shows its actions. */
    Cards.prototype.paintedFrom = function (node, row) {
        const group = this.groupsOf(Array.isArray(row.plus_jobs) ? row.plus_jobs : [])[0];
        const runs = [];
        if (group) {
            group.ids.forEach((id) => {
                const job = this.jobs.get(id);
                runs.push(id, job, (!job || job.state === "gone") && this.starting(id));
            });
            runs.push(this.chosen.get(group.call));
        }
        return {node, mark: rowMark(row), open: this.messageOpen(node, row), runs};
    };

    /** Whether a bubble's cards stand as they were painted: nothing of them has changed. */
    function asPainted(was, now) {
        return !!was && was.node === now.node && was.open === now.open && was.mark === now.mark
            && was.runs.length === now.runs.length && was.runs.every((one, at) => one === now.runs[at]);
    }

    /** A card in every reply for each macro it called, and the number a picture of
     *  yours goes by on your message. A card is made again only when its job
     *  changed: a picture already shown stays as it is. `changed`: only the bubbles
     *  something changed in are painted, the rest left as they stand -- a piece of a
     *  reply, a picture that came, is one bubble's, and every card of a long thread was
     *  gone over for each (2027-01-01: "while images are being generated the UI is slow,
     *  like hard to interact with"). Whether anything was painted. */
    Cards.prototype.paint = function (changed) {
        const view = this.view;
        const doc = this.ask("doc");
        if (!view || !doc) return false;
        const bubbles = this.ask("bubbles") || [];
        const drawn = new Map();
        const painted = new Map();
        // The galleries and cards painted now: what is laid out again after.
        const calls = new Set();
        const cards = new Set();
        let moved = false;
        let some = !changed || bubbles.length !== this.painted.size;
        // Each call's card as it was drawn, before any is drawn again.
        const before = new Map();
        this.drawnCards.forEach((entry) => {
            if (entry.call) before.set(entry.call, entry);
        });
        // The LoRA compare your message asked for, for the reply after it.
        let asked = null;
        let opened = null;
        let looked = null;
        bubbles.forEach((entry) => {
            const node = entry && entry.node;
            const row = entry && entry.row;
            if (!node || !row) return;
            const was = this.painted.get(node);
            const now = this.paintedFrom(node, row);
            const answers = row.role !== "user" && !!(asked || opened || looked);
            // A LoRA compare, boxes or notes under it are their own to paint, and so is taking
            // them away.
            now.answers = answers;
            const stands = !!changed && !row.provisional && !answers && asPainted(was, now) && !was.answers;
            painted.set(node, now);
            if (!stands) some = true;
            if (row.role === "user") {
                asked = row.lora_compare || null;
                opened = row.boxes || null;
                looked = row.inspect || null;
                if (!stands && this.paintBadge(node, row, doc)) moved = true;
                return;
            }
            if (stands) {
                (was.cards || []).forEach(([id, card]) => drawn.set(id, card));
                now.cards = was.cards;
                return;
            }
            const compared = asked ? this.compareOf(asked, !!row.provisional)
                : opened ? this.boxesOf(opened, !!row.provisional)
                : looked ? this.inspectOf(looked) : null;
            // The bubble holding one is as wide as its view lets a bubble be.
            if (node.hasAttribute("data-compare") !== !!compared) {
                node.toggleAttribute("data-compare", !!compared);
                moved = true;
            }
            const pending = row.provisional ? this.provisional(row) : null;
            const ids = pending ? pending.ids : (Array.isArray(row.plus_jobs) ? row.plus_jobs : []);
            const said = pending ? "" : (typeof row.plus_note === "string" ? row.plus_note : "");
            if (!ids.length && !said && !compared) {
                if (this.unhold(node)) moved = true;
                return;
            }
            const place = this.ask("holder", node, true);
            if (!place || !place.box) return;
            const box = place.box;
            now.cards = [];
            // One card a reply: its gallery of every picture its calls made, the card
            // under it the run selected (2026-12-21).
            const wanted = this.groupsOf(ids).map((group) => {
                if (pending) {
                    group.call = pending.call;
                    group.slots = pending.slots;
                    group.provisional = true;
                    group.callAt = new Map(ids.map((id, at) => [id, at]));
                } else {
                    this.takeOver(pending, row, group);
                }
                const id = this.versionOf(group);
                const known = this.jobs.get(id) || group.slots && group.slots.get(id)
                    || {id, state: "gone", outputs: []};
                const job = known.state === "gone" && this.starting(id)
                    ? Object.assign({}, known, {starting: true}) : known;
                const key = cardKey(job);
                const kept = this.drawnCards.get(id);
                const one = before.get(group.call);
                // As it stands, for what its next run has not (`keepCardShape`).
                const shape = one && kept !== one || one && one.key !== key
                    ? (one.node.isConnected ? cardShape(one.node) : one.shape) : null;
                let card = kept && kept.key === key && kept.node.ownerDocument === doc ? kept.node : null;
                const fresh = !card;
                if (!card) {
                    card = this.card(job, doc);
                    // The card that is there is given what the new one holds, its gallery
                    // left where it stands: moved from card to card as each run started, the
                    // row lost its scroll every time, and whatever was scrolling it
                    // (2027-01-01: "while they draw, i get scrolled through the gallery to
                    // the first as they come in").
                    if (one && one.node.parentNode === box && one.node.ownerDocument === doc) {
                        card = becomeCard(one.node, card);
                    }
                }
                // Its details while its message shows its actions, whichever run it shows.
                if (setDetails(card, now.open)) moved = true;
                this.keepCardShape(card, shape, group, fresh);
                this.paintLabel(card, job, doc);
                this.paintGallery(card, group, id, doc);
                this.paintStopAll(card, group, doc);
                const entryNow = {id, node: card, key, call: group.call, ids: group.ids, bubble: node, row,
                                  shape: kept && kept.node === card ? kept.shape : null};
                drawn.set(id, entryNow);
                now.cards.push([id, entryNow]);
                calls.add(group.call);
                cards.add(entryNow);
                return card;
            });
            if (compared) wanted.unshift(compared);
            if (said) wanted.push(this.madeNothing(box, said, doc));
            Array.prototype.slice.call(box.children).forEach((child) => {
                if (wanted.indexOf(child) !== -1) return;
                box.removeChild(child);
                moved = true;
            });
            wanted.forEach((card, at) => {
                if (box.children[at] === card) return;
                // A row put in another place in the page is at its start there, whoever's
                // hand is on it: it is put back where it was (`settleStrips`). Left to the
                // hand, a row being scrolled as a picture came went to its first.
                now.cards.forEach(([, one]) => {
                    const kept = one.node === card ? this.strips.get(one.call) : null;
                    if (kept) kept.laid = false;
                });
                box.insertBefore(card, box.children[at] || null);
                moved = true;
            });
        });
        this.drawnCards = drawn;
        this.painted = painted;
        // What is attached is the draft's to say, whatever was painted.
        if (some || this.attachedKey() !== this.attachedDrawn) this.markAttached();
        if (!some) return false;
        cards.forEach((entry) => this.paintCard(entry));
        // And how far each run of theirs has got, in its tile.
        calls.forEach((call) => this.paintRow(this.strips.get(call)));
        // Rows of runs laid out once they are in the page, where they were scrolled to;
        // a lone picture as tall as a picture of the row would be.
        this.settleStrips(calls);
        this.fitMedia(cards);
        this.watchMedia();
        this.noteCardShapes(cards);
        if (moved) this.ask("drawn");
        // What the place's Send says may follow the jobs: Stop while a prompt is being
        // written (the room's `paintSend`).
        this.ask("painted");
        // A view full screen of this conversation moves through what it has now.
        if (viewing && viewing.cards === this) viewing.refresh();
        return true;
    };

    /** The card `standing` made the one `made` is -- its run, its state and everything under
     *  its gallery -- with the gallery never taken out of the page. */
    function becomeCard(standing, made) {
        Array.prototype.slice.call(standing.childNodes).forEach((child) => {
            if (!child.classList || !child.classList.contains("job-strip")) standing.removeChild(child);
        });
        while (made.firstChild) standing.appendChild(made.firstChild);
        standing.dataset.job = made.dataset.job;
        standing.dataset.state = made.dataset.state;
        return standing;
    }

    /** Stop all images -- or videos -- on the reply's card while any of its runs is still
     *  to be made, whichever run is selected (2026-12-21: "Stop all images stays for the
     *  whole reply"). */
    Cards.prototype.paintStopAll = function (card, group, doc) {
        const active = group.ids.map((id) => this.jobs.get(id) || (group.slots && group.slots.get(id)))
            .filter((job) => job && isActive(job));
        const own = card.querySelector(".job-act.lane:not([data-reply-lane])");
        const ownQueue = own ? own.getAttribute("data-lane") : "";
        // A reply with pictures and videos still to be made has both, but the selected run's
        // own (2026-12-21: a finished picture selected hid the videos' Stop).
        const wanted = ["image", "video"].filter((queue) => queue !== ownQueue
            && active.some((job) => (makesVideo(job) ? "video" : "image") === queue));
        Array.prototype.slice.call(card.querySelectorAll("[data-reply-lane]")).forEach((added) => {
            if (wanted.indexOf(added.getAttribute("data-lane")) === -1) added.parentNode.removeChild(added);
        });
        wanted.forEach((queue) => {
            if (card.querySelector("[data-reply-lane][data-lane=\"" + queue + "\"]")) return;
            let acts = card.querySelector(".job-acts");
            if (!acts) {
                acts = make(doc, "div", "job-acts");
                card.appendChild(acts);
            }
            const video = queue === "video";
            const added = button(doc, "job-act lane", video ? "Stop all videos" : "Stop all images",
                                 video ? "Stop the video queue: every video Conversation+ is making or has "
                                     + "waiting, in every thread, is cancelled"
                                     : "Stop the image queue: every picture Conversation+ is making or has "
                                     + "waiting, in every thread, is cancelled");
            added.setAttribute("data-lane", queue);
            added.setAttribute("data-reply-lane", "1");
            added.addEventListener("click", () => {
                if (!added.disabled) this.stopLane(queue, added);
            });
            acts.appendChild(added);
        });
    };

    /** A reply still being written, as its gallery stands: a frame for every call its
     *  words have opened -- the macro's name known -- each the job started for it as it
     *  was written where there is one (mc_llm_conversation_ops._EarlyCalls, the jobs the
     *  thread's poll brings), else a stand-in, `slot:N` (2026-12-21: "as soon as the
     *  structure of the reply is known, the UI should be painted on display and filled
     *  with waiting state for missing content"). `{ids, slots, call}`: `call` the reply's
     *  place in its thread, which its saved card takes over (`takeOver`).
     *
     *  Only this reply's own jobs fill its frames: each early job says which reply
     *  started it (`for_reply`, the operation's id the row carries as `operation`), and one
     *  its reply did not keep is `dropped` (2026-12-21: "sometimes I see an image that is
     *  not being created being populated ... ensure that only the images that I want to be
     *  created get put into the placeholder card"). The thread's other early jobs -- an
     *  earlier version's, Regenerate's, a reply that was stopped -- were taken by their
     *  place among the calls, and their pictures shown until the reply was saved. */
    Cards.prototype.provisional = function (row) {
        const view = this.view;
        const writing = String((row && row.operation) || "");
        const byStep = new Map();
        this.idsOf().forEach((id) => {
            const job = this.jobs.get(id);
            if (!job || !job.early || job.dropped || !writing || String(job.for_reply || "") !== writing) return;
            // One you stopped stays, said so: it is still this reply's.
            if (job.state === "gone") return;
            const step = Number(job.step) || 0;
            if (step > 0 && !byStep.has(step)) byStep.set(step, id);
        });
        const names = [];
        const opened = /<macro\b([^<>]*)/gi;
        const text = String(row.text || "");
        for (let seen = opened.exec(text); seen; seen = opened.exec(text)) {
            const named = nameIn(seen[1], true);
            if (named) names.push(named);
        }
        const count = Math.max(names.length, byStep.size ? Math.max.apply(null, Array.from(byStep.keys())) : 0);
        // A picture macro's run makes the thread's Batch size of pictures, a video one's one
        // video (mc_plus.batch_for): its frames all there from the first, none added later.
        const plus = (view && view.conversation && view.conversation.plus) || {};
        const ids = [];
        const slots = new Map();
        for (let at = 0; at < count; at += 1) {
            const id = byStep.get(at + 1);
            if (id) {
                ids.push(id);
                continue;
            }
            const slot = "slot:" + at;
            const macro = names[at] ? macroNamed(names[at]) : null;
            const video = !!macro && (macro.kind === "video" || macro.target === "wangp");
            slots.set(slot, {id: slot, slot: true, state: "queued", outputs: [], macro: names[at] || "",
                             kind: macro && macro.kind, target: macro && macro.target,
                             batch: macro && !video ? {size: batchValue(plus.batch_size), count: 1} : null,
                             status: "Its call is being written…"});
            ids.push(slot);
        }
        // Its row is this reply's: one written at this place before, and not saved, takes
        // its row away with it -- its frames and what they held are no part of this one.
        const place = "p:" + viewKey(view) + ":" + (Number(row.index) || 0);
        const call = place + ":" + writing;
        const before = this.writingAt.get(place);
        if (before && before !== call) {
            this.forgetStrip(this.strips.get(before));
            this.strips.delete(before);
            this.chosen.delete(before);
        }
        this.writingAt.set(place, call);
        return {ids, slots, call};
    };

    /** The reply just saved takes over the gallery it had while it was written: its
     *  frames, where the reader moved it and the run they tapped -- the same tiles, now
     *  the reply's (`fillStrip` keys a call's first run by its place among the calls). */
    Cards.prototype.takeOver = function (pending, row, group) {
        const place = "p:" + viewKey(this.view) + ":" + (Number(row.index) || 0);
        const was = this.writingAt.get(place);
        if (!was) return;
        this.writingAt.delete(place);
        const kept = this.strips.get(was);
        if (!kept || this.strips.has(group.call)) {
            // The saved reply has a row already: the one it was written in goes.
            if (kept) this.forgetStrip(kept);
            this.strips.delete(was);
            this.chosen.delete(was);
            return;
        }
        this.strips.delete(was);
        this.strips.set(group.call, kept);
        kept.call = group.call;
        kept.key = "";
        const chosen = this.chosen.get(was);
        this.chosen.delete(was);
        if (chosen && group.ids.indexOf(chosen) !== -1) this.chosen.set(group.call, chosen);
    };

    // The lines over a card's pictures that differ from run to run: its prompt, what
    // the call changed, its size and seed, the conversation's LoRAs (`card`).
    const RUN_LINES = ["job-words", "job-changes", "job-specs"];

    /** What a card that shows a call's runs as the row looks like, to keep: how tall it
     *  is, and the lines over its pictures, each `{line, height}` in their order -- a
     *  line kept for a run without it (`keepCardShape`) as the line it keeps. */
    function cardShape(card) {
        const lines = [];
        Array.prototype.some.call(card.children, (child) => {
            const list = child.classList;
            if (list.contains("job-strip") || list.contains("job-media")) return true;
            const line = list.contains("job-line-kept") ? child.getAttribute("data-line")
                : (RUN_LINES.some((name) => list.contains(name)) ? child.className : "");
            if (line) lines.push({line, height: child.getBoundingClientRect().height});
            return false;
        });
        return {height: card.getBoundingClientRect().height, lines, details: card.hasAttribute("data-details")};
    }

    /** A card whose runs show as the row keeps its shape as it is drawn again for
     *  another of its runs -- one the reader tapped in the row, the next of a count that
     *  started, a run that ended -- since the runs' lines differ: one's prompt was
     *  re-rolled, one has no seed yet. Its row and all under it moved with every tap and
     *  every run (2026-12-13: "single tap shows / hides a status line such as status
     *  "it's prompt was re-rolled...". That show / hide makes the content shift"). A
     *  line over its pictures the card before it had and this run has not is kept as
     *  room of the same height, so the row stays where it was; and while a run of it is
     *  still being made, or it shows a run the reader chose, the card is at least as tall
     *  as the one before, so nothing under it moves up. Until the row is turned to one run at a time. */
    Cards.prototype.keepCardShape = function (card, shape, group, fresh) {
        const open = this.rowOpen(group.call) && group.ids.length > 1;
        if (!open) {
            Array.prototype.slice.call(card.querySelectorAll(":scope > .job-line-kept"))
                .forEach((kept) => card.removeChild(kept));
            if (card.style.minHeight) card.style.minHeight = "";
            return;
        }
        // `shape`: the card it takes the place of, as it stood -- or, its reply drawn again
        // and it out of the page with it, as it was last drawn (`noteCardShapes`).
        if (!shape || !fresh) return;
        let after = card.querySelector(":scope > .job-head");
        shape.lines.forEach((wanted) => {
            const found = Array.prototype.find.call(card.children, (child) =>
                child.className === wanted.line
                || (child.classList.contains("job-line-kept") && child.getAttribute("data-line") === wanted.line));
            if (found) {
                after = found;
                return;
            }
            const room = card.ownerDocument.createElement("div");
            room.className = "job-line-kept";
            room.setAttribute("data-line", wanted.line);
            room.setAttribute("aria-hidden", "true");
            room.style.height = wanted.height + "px";
            room.style.visibility = "hidden";
            card.insertBefore(room, after ? after.nextSibling : card.firstChild);
            after = room;
        });
        // At least as tall as before while a run of it is still being made, or while it
        // shows a run the reader chose in its row: once neither, the card is its own
        // height, so no empty room is left under its buttons (2026-12-15: "I get some
        // weird wasted blank spacing after i submit a retry sometimes").
        const making = group.ids.some((id) => {
            const job = this.jobs.get(id);
            return !!job && !isOver(job);
        });
        // A card whose details were shown then and are not now, or the other way, was
        // another height: never held to it (`setDetails`).
        const same = !!shape.details === card.hasAttribute("data-details");
        if ((making || this.chosen.has(group.call)) && shape.height > 0 && same) {
            card.style.minHeight = shape.height + "px";
        }
        else if (card.style.minHeight) card.style.minHeight = "";
    };

    /** The shape of each card whose runs show as the row, once drawn. */
    Cards.prototype.noteCardShapes = function (entries) {
        (entries || this.drawnCards).forEach((entry) => {
            if (entry.ids && entry.ids.length > 1 && entry.node.isConnected && this.rowOpen(entry.call)) {
                entry.shape = cardShape(entry.node);
            }
        });
    };

    /** The place of a message's picture among the conversation's (`mediaList`). */
    function ownKey(index, place) {
        return "m" + String(index) + ":" + String(place);
    }

    /** `figure`'s, one of a message's pictures as a bubble draws them; "" for any other. */
    function ownKeyOf(figure) {
        const bubble = figure && figure.closest ? figure.closest("[data-row]") : null;
        if (!bubble) return "";
        const place = Array.prototype.indexOf.call(bubble.querySelectorAll("figure.picture"), figure);
        return place < 0 ? "" : ownKey(bubble.getAttribute("data-row"), place);
    }

    /** Every picture and video of the conversation this place draws, in its order:
     *  what the full-screen view moves through (2026-12-11). Each message's own
     *  pictures, its first and then the rest (`attachment.more`), and each reply's
     *  cards: every run of each call -- Again's too, not only the one its card shows
     *  -- and every picture of a run's batch. `{kind, url, own, key}` for a message's,
     *  `{kind, url, ref, made}` for what a card made. The branch on screen alone, as it
     *  is drawn (2026-12-29: "only what is visible in the thread current sub branch"):
     *  the strip and the Gallery have the rest. `key` is a message's picture's place
     *  (`ownKey`), since one picture can be shared more than once. */
    Cards.prototype.mediaList = function () {
        const view = this.view;
        const rows = (view && view.conversation && view.conversation.messages) || [];
        const items = [];
        const seen = new Set();
        const self = this;
        let at = 0;                      // the message it is in: `row`
        rows.forEach((row) => {
            const attachment = row.attachment;
            if (attachment) {
                [attachment].concat(attachment.more || []).forEach((one, place) => {
                    if (one.url && one.available) {
                        items.push({kind: "image", url: one.url, own: true, key: ownKey(row.index, place),
                                    row: Number(row.index)});
                    }
                });
            }
            at = Number(row.index);
            this.groupsOf(row.plus_jobs || []).forEach((group) => group.ids.forEach(add));
        });
        // The reply being written: what its gallery has made so far, in its order.
        at = rows.length;
        this.drawnCards.forEach((entry) => (entry.ids || []).forEach(add));
        return items;

        function add(id) {
            if (seen.has(id)) return;
            seen.add(id);
            const job = self.jobs.get(id);
            if (!job) return;
            const made = {macro: job.macro, prompt: job.prompt};
            shownOf(job).forEach((output) => {
                if (!output.url) return;
                const kind = output.kind === "video" ? "video" : "image";
                const number = output.kind === "mask" ? 0 : Number(output.number) || 0;
                items.push({kind, url: output.url, ref: number ? {kind, number} : null, made, row: at});
            });
        }
    };

    /** The element showing a picture of a message where this place draws it -- one a
     *  hold on it attaches (`paintBadge`) -- by its address; null where there is none. */
    Cards.prototype.ownPicture = function (url) {
        let found = null;
        this.figures.forEach((entry, figure) => {
            if (entry.url === url) found = figure.querySelector("img, video");
        });
        return found;
    };

    /** A reply's jobs as one gallery (2026-12-21: "I have only one sub component "in
     *  reply card" gallery. Just stack them all left to right"): `[{call, ids, calls,
     *  callAt}]` -- one group, or none for no jobs -- its ids every run of every call,
     *  in the order the reply made its calls and the runs made after them -- Again,
     *  Re-roll prompt, the Reroll's passes, and the runs an Again just made that the reply
     *  does not list yet -- at the right end. `call` is the reply's own key, its first
     *  call's id, which a run's selection is kept by (`chosen`); `callAt` the place of
     *  each call's first run among the reply's calls. */
    Cards.prototype.groupsOf = function (ids) {
        if (!ids || !ids.length) return [];
        const order = [];
        const calls = [];
        const callAt = new Map();
        ids.forEach((id) => {
            if (order.indexOf(id) !== -1) return;
            order.push(id);
            const job = this.jobs.get(id);
            const call = String((job && job.call) || id);
            if (calls.indexOf(call) === -1) {
                calls.push(call);
                callAt.set(id, calls.length - 1);
            }
        });
        calls.forEach((call) => {
            (this.added.get(call) || []).forEach((id) => {
                if (order.indexOf(id) === -1) order.push(id);
            });
        });
        return [{call: "reply:" + order[0], ids: order, calls, callAt}];
    };

    /** The run of a reply its card shows: the one the reader tapped, kept until they
     *  press Again or Re-roll prompt; else the one being made, followed as each starts
     *  (2026-12-21: "The selection follows the picture being made until the reader
     *  taps one" -- the one that started last); else a run the reader's Again or Re-roll
     *  prompt made, waiting its turn; else the newest that has started or ended; else the
     *  first. */
    Cards.prototype.versionOf = function (group) {
        this.counts.set(group.call, group.ids.length);
        const kept = this.chosen.get(group.call);
        if (kept && group.ids.indexOf(kept) !== -1) return kept;
        const jobs = group.ids.map((id) => this.jobs.get(id));
        let making = -1;
        jobs.forEach((job, at) => {
            if (!job || (job.state !== "running" && job.state !== "writing")) return;
            if (making === -1 || (Number(job.started) || 0) >= (Number(jobs[making].started) || 0)) making = at;
        });
        if (making !== -1) return group.ids[making];
        // A run the reader's Again or Re-roll prompt made, still to start: the newest.
        const asked = [];
        (group.calls || []).forEach((call) => (this.added.get(call) || []).forEach((id) => asked.push(id)));
        for (let at = asked.length - 1; at >= 0; at -= 1) {
            const job = this.jobs.get(asked[at]);
            if (job && !isOver(job) && group.ids.indexOf(asked[at]) !== -1) return asked[at];
        }
        for (let at = group.ids.length - 1; at >= 0; at -= 1) {
            const job = jobs[at];
            if (job && (Number(job.started) > 0 || (isOver(job) && (job.outputs || []).length))) return group.ids[at];
        }
        return group.ids[0];
    };

    /** A run after the first of a count that the lane has not taken on. */
    Cards.prototype.notStartedInCount = function (id) {
        const job = this.jobs.get(id);
        return Boolean(job && job.count_of && !(Number(job.started) > 0));
    };


    // -- Again's runs in one row ------------------------------------------------------- //
    //
    // A card whose call has run more than once lays every run out in one row, oldest
    // on the left, in place of the run shown -- from the first (ROW_FIRST); the gallery
    // button on its pager turns it to one run at a time, and back. The row scrolls left
    // and right, under it the scrubber of Mini Paint NEO's Clipboard turned on its side
    // -- a rail, a handle as wide as the share of the row in view, a bubble saying which
    // run is in the middle while it is held, and a mark where the card's own run is
    // while it is out of view, which a press brings back -- and over it how many
    // pictures it shows at once, kept by this browser. It opens with the card's run in
    // view, and is the reader's from then: nothing that starts or comes scrolls it (2026-12-30),
    // only a tap on a run its edge cuts, Again and the mark. The run being made keeps
    // its waiting frame until its picture is there. A tap on a picture makes its run the
    // card's, a double tap shows it full screen, and a hold attaches it to your next message.

    /** A row taken out for good: out of its card, and nothing watching it. */
    function dropStrip(kept) {
        if (!kept) return;
        if (kept.node && kept.node.parentNode) kept.node.parentNode.removeChild(kept.node);
    }

    // Chromium takes a sideways swipe no scroller can take -- a row of runs at either
    // end -- for the browser's Back or Forward, by the page root's overscroll-behavior
    // alone (the Voice Box's trap, CLAUDE.md): held at none while a finger is on a row,
    // and given back as it was.
    const swipeHolds = new WeakMap();

    function holdHistorySwipe(doc, on) {
        const root = doc && doc.documentElement;
        if (!root || !root.style) return;
        const held = swipeHolds.get(doc) || {count: 0, before: ""};
        if (on) {
            if (held.count === 0) {
                held.before = root.style.getPropertyValue("overscroll-behavior-x");
                root.style.setProperty("overscroll-behavior-x", "none");
            }
            held.count += 1;
        } else if (held.count > 0) {
            held.count -= 1;
            if (held.count === 0) {
                if (held.before) root.style.setProperty("overscroll-behavior-x", held.before);
                else root.style.removeProperty("overscroll-behavior-x");
            }
        }
        swipeHolds.set(doc, held);
    }

    /** A height held between the gallery's least and most. */
    function galleryBounded(height) {
        return Math.min(GALLERY_HEIGHT_MAX, Math.max(GALLERY_HEIGHT_MIN, Math.round(Number(height) || 0)));
    }

    /** The gallery's height as this browser keeps it. Kept before as how many pictures fit
     *  across a card (In view), read once -- for a row `width` wide, the first laid out --
     *  as the height those pictures were drawn at, so the gallery looks as it did. */
    function galleryHeight(width) {
        const kept = Number(stored(GALLERY_HEIGHT_KEY, ""));
        if (kept > 0) return galleryBounded(kept);
        const count = Math.round(Number(stored(GALLERY_IN_VIEW_KEY, "")));
        if (count >= 1 && width > 0) {
            const height = galleryBounded((width - (count - 1) * GALLERY_GAP) / count);
            keep(GALLERY_HEIGHT_KEY, String(height));
            return height;
        }
        return GALLERY_HEIGHT_DEFAULT;
    }

    /** How many rows a reply's gallery has: 1 or 2. */
    function galleryRows() {
        return stored(GALLERY_ROWS_KEY, "") === "2" ? 2 : 1;
    }

    /** One row or two, kept by this browser: every gallery in every place at once. */
    function setGalleryRows(rows) {
        const kept = Number(rows) === 2 ? 2 : 1;
        keep(GALLERY_ROWS_KEY, String(kept));
        EVERY_CARDS.forEach((cards) => cards.layRows());
        return kept;
    }

    /** The tallest a picture of the gallery is drawn in a window: its rows together within
     *  GALLERY_HEIGHT_WINDOW of it, and the picture within the gallery's least and most. */
    function galleryHighest(win) {
        const tall = Number(win && win.innerHeight) || 0;
        if (!tall) return GALLERY_HEIGHT_MAX;
        return Math.max(GALLERY_HEIGHT_MIN * 2, Math.min(GALLERY_HEIGHT_MAX,
                                                         Math.floor(tall * GALLERY_HEIGHT_WINDOW / galleryRows())));
    }

    /** The height a row `width` wide in `win` is drawn at. */
    function galleryShown(win, width) {
        return Math.min(galleryHeight(width), galleryHighest(win));
    }

    /** The gallery's height, kept by this browser, and every row and every card's lone
     *  picture sized to it at once, in every place that draws cards. The height kept. */
    function setGalleryHeight(height) {
        const kept = galleryBounded(Number(height) || GALLERY_HEIGHT_DEFAULT);
        keep(GALLERY_HEIGHT_KEY, String(kept));
        EVERY_CARDS.forEach((cards) => cards.fitAll());
        return kept;
    }

    /** The width a card lays what it made out in: its own, less its padding -- the
     *  row of runs' width, since the row spans it. 0 while it is not laid out. */
    function cardInner(card) {
        const width = card ? card.clientWidth || 0 : 0;
        if (!width) return 0;
        let padding = 0;
        try {
            const style = card.ownerDocument.defaultView.getComputedStyle(card);
            padding = (parseFloat(style.paddingLeft) || 0) + (parseFloat(style.paddingRight) || 0);
        } catch (error) { /* laid out with none */ }
        return Math.max(0, width - padding);
    }

    /** A card's lone picture or video and a cancelled run's tile as tall as a picture of
     *  its gallery: `--job-tile` on the card (`CARD_STYLE`), written only when it
     *  changed. Whether it changed. */
    function fitCardMedia(card, inner) {
        const width = inner === undefined ? cardInner(card) : inner;
        if (!width) return false;
        const side = galleryShown(card.ownerDocument.defaultView, width);
        const tile = side + "px";
        const compact = side < COMPACT_TILE;
        if (card.classList.contains("compact-media") !== compact) card.classList.toggle("compact-media", compact);
        if (card.style.getPropertyValue("--job-tile") === tile) return false;
        card.style.setProperty("--job-tile", tile);
        return true;
    }

    /** Every gallery laid out in one row or two, as the reader chose: what was at its left
     *  edge stays there, and its card is its own height again. */
    Cards.prototype.layRows = function () {
        this.strips.forEach((kept) => {
            const row = kept.node.querySelector(".strip-row");
            if (!row) return;
            const items = Array.prototype.slice.call(row.children);
            const first = row.clientWidth > 0
                ? items.find((item) => item.offsetLeft + item.offsetWidth / 2 >= row.scrollLeft) : null;
            layStrip(kept.node);
            if (!kept.node.isConnected) return;
            this.fitStrip(kept);
            if (!first) return;
            const room = Math.max(0, row.scrollWidth - row.clientWidth);
            row.scrollLeft = row.scrollLeft > 0 || first !== items[0] ? Math.min(room, first.offsetLeft) : 0;
            kept.scroll = row.scrollLeft;
            this.drawScrubber(kept);
        });
        this.drawnCards.forEach((entry) => {
            if (entry.node.style.minHeight) entry.node.style.minHeight = "";
            entry.shape = null;
        });
        this.fitMedia();
        this.noteCardShapes();
        this.ask("drawn");
    };

    /** A gallery's row as one line of pictures or two, down each column and then along: a
     *  picture that comes is put in at the end and moves none before it. */
    function layStrip(strip) {
        const row = strip.querySelector(".strip-row");
        const two = galleryRows() === 2 && !!row && row.children.length > 1;
        if (strip.classList.contains("two-rows") !== two) strip.classList.toggle("two-rows", two);
    }

    /** Every row, and every card's lone picture, sized to the gallery's height again. */
    Cards.prototype.fitAll = function () {
        this.fitStrips(Array.from(this.strips.values()));
        this.fitMedia();
    };

    Cards.prototype.fitMedia = function (entries) {
        const cards = [];
        (entries || this.drawnCards).forEach((entry) => {
            if (entry && entry.node) cards.push(entry.node);
        });
        if (fitCards(cards)) this.ask("drawn");
    };

    /** Cards' media sized, every width read before any size is written: written between, each
     *  read laid the whole conversation out again. Whether any changed. */
    function fitCards(cards) {
        const widths = cards.map(cardInner);
        return cards.filter((card, at) => fitCardMedia(card, widths[at])).length > 0;
    }

    /** The cards drawn, watched for a change of their width -- a window, a panel or a
     *  bubble made wider or narrower -- and a lone picture sized again after it. The size
     *  is written in the next frame, never in the observer's own: a card made taller in
     *  its own notification would be one the browser could not tell again in that frame
     *  (CLAUDE.md: never observe the box you resize, unless the write waits). */
    Cards.prototype.watchMedia = function () {
        const doc = this.ask("doc");
        const win = (doc && doc.defaultView) || window;
        if (typeof win.ResizeObserver !== "function") return;
        if (!this.mediaWatch) {
            this.mediaWatch = new win.ResizeObserver((entries) => {
                const cards = entries.map((entry) => entry.target);
                win.requestAnimationFrame(() => {
                    const there = cards.filter((card) => card.isConnected);
                    if (fitCards(there)) this.ask("drawn");
                    // And as they stand now, should their reply be drawn again.
                    const sized = new Set(there);
                    const entries = [];
                    this.drawnCards.forEach((entry) => {
                        if (sized.has(entry.node)) entries.push(entry);
                    });
                    this.noteCardShapes(entries);
                });
            });
        }
        const now = new Set();
        this.drawnCards.forEach((entry) => {
            const card = entry && entry.node;
            if (!card) return;
            now.add(card);
            if (!this.watched.has(card)) this.mediaWatch.observe(card);
        });
        this.watched.forEach((card) => {
            if (!now.has(card)) this.mediaWatch.unobserve(card);
        });
        this.watched = now;
    };

    /** The stop mark: a rounded square in a ring, drawn in the text's own colour. */
    function stopMark(doc) {
        const svg = doc.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("aria-hidden", "true");
        svg.setAttribute("class", "job-stopped-mark");
        const ring = doc.createElementNS(SVG_NS, "circle");
        ring.setAttribute("cx", "12");
        ring.setAttribute("cy", "12");
        ring.setAttribute("r", "9.25");
        ring.setAttribute("fill", "none");
        ring.setAttribute("stroke", "currentColor");
        ring.setAttribute("stroke-width", "1.5");
        const square = doc.createElementNS(SVG_NS, "rect");
        square.setAttribute("x", "8.5");
        square.setAttribute("y", "8.5");
        square.setAttribute("width", "7");
        square.setAttribute("height", "7");
        square.setAttribute("rx", "1.5");
        square.setAttribute("fill", "currentColor");
        svg.appendChild(ring);
        svg.appendChild(square);
        return svg;
    }

    /** The gallery is always the reply's row (2026-12-21: one gallery a reply; the ▦ that
     *  turned a card to one run at a time is gone). */
    Cards.prototype.rowOpen = function () {
        return true;
    };

    /** The reply's gallery at the top of its card, the card under it showing the run
     *  selected. The gallery is the reply's, moved to the card each time the card is
     *  drawn again for another run, and never drawn again itself: its tiles are added and
     *  filled in place (`fillStrip`). */
    Cards.prototype.paintGallery = function (card, group, id, doc) {
        const call = group.call;
        const media = card.querySelector(".job-media");
        if (!card.classList.contains("gallery-open")) card.classList.add("gallery-open");
        if (media && !media.hidden) media.hidden = true;
        // What the row is drawn from: each run's pictures, and whether one that made
        // none has ended ("Nothing made") or not ("Waiting for image") -- and whose each
        // tile is, which a frame given to a call still being written changes once its job
        // is there.
        const key = JSON.stringify(this.tilesOf(group).map((tile) => [tile.key, tile.state, tile.runId]));
        let kept = this.strips.get(call);
        if (!kept || kept.node.ownerDocument !== doc) {
            if (kept) this.forgetStrip(kept);
            kept = {node: this.strip(group, doc), key: "", call, scroll: 0, laid: false,
                    moved: false, opened: false, pressed: false};
            this.strips.set(call, kept);
            this.wireStrip(kept);
        }
        kept.ids = new Set(group.ids);
        if (kept.key !== key) {
            this.fillStrip(kept, group, doc);
            kept.key = key;
        }
        // The row is the reader's: nothing that starts, is made or comes scrolls it
        // (2026-12-30: "I want to see the content populated in place, I should not be
        // scrolled when new content arrives. Stay in view"). It opens on the run its card
        // shows, a reply being written on its first; after that a tap on a picture cut at
        // its edge, or Again and Re-roll prompt, bring their run into view.
        if (kept.current !== id) {
            if (!kept.moved && (kept.pressed || (!kept.opened && !group.provisional))) kept.reveal = true;
            kept.current = id;
        }
        kept.pressed = false;
        // Opened once its runs are known: before the thread's jobs were read it was on the first.
        if (group.provisional || group.ids.every((run) => this.jobs.has(run) || !this.starting(run))) kept.opened = true;
        if (kept.node.parentNode !== card || card.firstChild !== kept.node) {
            card.insertBefore(kept.node, card.firstChild);
            kept.laid = false;
        }
        Array.prototype.forEach.call(kept.node.querySelectorAll(".strip-item"), (item) => {
            const on = item.getAttribute("data-run") === id;
            if (item.classList.contains("current") !== on) item.classList.toggle("current", on);
        });
    };

    /** The reply's gallery: every picture and video its calls made, left to right, in
     *  the order its calls were written and every run after them at the right end. Which
     *  run a tile is, and its number, are its `title` and `aria-label`, never words under
     *  it (the view kept compact, as a card's picture is: `output`); the run the card
     *  shows is marked by a bar under its tiles (`.current`). Its tiles are put in by
     *  `fillStrip`, which only ever adds a tile or fills one in place. Under the row, one
     *  line: the scrubber that moves along it, while it holds more than it shows, and the
     *  slider of its height at the right. */
    Cards.prototype.strip = function (group, doc) {
        const strip = make(doc, "div", "job-strip");
        // Its height from the first, so a thread opened is laid out once: `fitStrips` finds it
        // as it is to be (but where an old count of pictures in view is still to be read).
        strip.style.setProperty("--strip-tile", galleryShown(doc.defaultView || window, 0) + "px");
        // Said only where nothing else has words of its own: the space around the pictures.
        strip.title = "Tap the message or the space around the pictures to show or hide its actions and details";
        const row = make(doc, "div", "strip-row");
        row.setAttribute("role", "list");
        strip.appendChild(row);
        const foot = make(doc, "div", "strip-foot");
        const label = make(doc, "label", "strip-size");
        label.title = "How tall the pictures are: every reply's gallery, each picture at its own shape";
        label.appendChild(sizeGlyph(doc, false));
        const size = make(doc, "input", "strip-size-input");
        size.type = "range";
        size.min = String(GALLERY_HEIGHT_MIN);
        size.max = String(GALLERY_HEIGHT_MAX);
        size.step = "1";
        size.setAttribute("aria-label", "Picture height");
        label.appendChild(size);
        label.appendChild(sizeGlyph(doc, true));
        const bar = make(doc, "div", "strip-scrubber");
        bar.setAttribute("role", "scrollbar");
        bar.setAttribute("aria-orientation", "horizontal");
        bar.setAttribute("aria-label", "Move through the pictures");
        bar.setAttribute("aria-valuemin", "0");
        bar.setAttribute("aria-valuemax", "100");
        bar.setAttribute("aria-valuenow", "0");
        bar.title = "Drag, or press anywhere on it, to move through the pictures";
        bar.appendChild(make(doc, "span", "strip-rail"));
        bar.appendChild(make(doc, "span", "strip-handle"));
        const mark = make(doc, "span", "strip-mark");
        mark.title = "The picture the card shows: press to bring it into view";
        mark.hidden = true;
        bar.appendChild(mark);
        const bubble = make(doc, "span", "strip-bubble");
        bubble.hidden = true;
        bubble.setAttribute("aria-live", "polite");
        bar.appendChild(bubble);
        foot.appendChild(bar);
        foot.appendChild(label);
        strip.appendChild(foot);
        return strip;
    };

    /** A picture's outline, small or large, at either end of the height's slider. */
    function sizeGlyph(doc, large) {
        const svg = doc.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 16 16");
        svg.setAttribute("aria-hidden", "true");
        svg.setAttribute("class", "strip-size-glyph" + (large ? " large" : ""));
        const frame = doc.createElementNS(SVG_NS, "rect");
        frame.setAttribute("x", "1.75");
        frame.setAttribute("y", "2.75");
        frame.setAttribute("width", "12.5");
        frame.setAttribute("height", "10.5");
        frame.setAttribute("rx", "2");
        frame.setAttribute("fill", "none");
        frame.setAttribute("stroke", "currentColor");
        frame.setAttribute("stroke-width", "1.5");
        const hill = doc.createElementNS(SVG_NS, "path");
        hill.setAttribute("d", "M3.5 11.5l3.25-3.5 2.25 2.25 1.5-1.5 2 2.75");
        hill.setAttribute("fill", "none");
        hill.setAttribute("stroke", "currentColor");
        hill.setAttribute("stroke-width", "1.3");
        hill.setAttribute("stroke-linejoin", "round");
        hill.setAttribute("stroke-linecap", "round");
        svg.appendChild(frame);
        svg.appendChild(hill);
        return svg;
    }

    /** How many pictures a run is to make: its batch's on Forge, one video on WanGP. */
    function plannedOf(job) {
        if (!job || job.lane === "wangp" || job.target === "wangp") return 1;
        const batch = job.batch || {};
        return Math.max((Number(batch.size) || 1) * (Number(batch.count) || 1), 1);
    }

    /** Whether a run makes a video: its macro's, as the job or the macros' list says. */
    function makesVideo(job) {
        if (!job) return false;
        if (job.kind === "video" || job.target === "wangp" || job.lane === "wangp") return true;
        const macro = job.macro ? macroNamed(job.macro) : null;
        return !!(macro && (macro.kind === "video" || macro.target === "wangp"));
    }

    /** The gallery's tiles as they should be: `[{key, runId, job, at, output, n, state}]`.
     *  A call's first run is keyed by its place among the reply's calls, so the frame a
     *  call still being written was given (`slot:N`) is the one its picture fills; every
     *  other run by its own id. A run not yet over has a frame waiting for each picture
     *  it is to make. */
    Cards.prototype.tilesOf = function (group) {
        const tiles = [];
        group.ids.forEach((runId, at) => {
            const job = this.jobs.get(runId) || (group.slots && group.slots.get(runId))
                || {id: runId, outputs: []};
            const first = group.callAt && group.callAt.has(runId);
            const base = first ? "c" + group.callAt.get(runId) : "r:" + runId;
            const outputs = shownOf(job);
            const planned = plannedOf(job);
            const over = isOver(job) && !job.slot;
            const count = Math.max(outputs.length, over ? Math.max(outputs.length, 1) : planned);
            for (let n = 1; n <= count; n += 1) {
                const output = outputs[n - 1] || null;
                let state;
                if (output) state = "out|" + (output.url || "");
                else if (over) state = "over|" + (job.state === "cancelled" ? "cancelled" : "none|" + (job.error || ""));
                else state = "wait|" + (makesVideo(job) ? "video" : "image");
                tiles.push({key: base + ":" + n, runId, job, at, output, n, state, place: tiles.length + 1});
            }
        });
        return tiles;
    };

    /** A tile moved along by one put in before it: its words say its new place. */
    function relabel(item, place) {
        const swapped = (text) => String(text || "").replace(/^Picture \d+/, "Picture " + place);
        if (item.hasAttribute("title")) item.title = swapped(item.title);
        if (item.hasAttribute("aria-label")) item.setAttribute("aria-label", swapped(item.getAttribute("aria-label")));
        const figure = item.querySelector(".job-out");
        if (figure && figure.title) figure.title = swapped(figure.title);
    }

    /** A tile's frame while it holds no picture: the tile's own square. */
    function tileFrame(doc, name) {
        return make(doc, "div", "strip-wait" + (name ? " " + name : ""));
    }

    /** A frame waiting for a picture or a video: its words with dots that move (2026-12-21: "media frames can say "waiting
     *  image" or "waiting for video""), and how far it has got -- a bar along its foot and
     *  the number over it, 0% until its run is made and 100% once it is made and on its way
     *  to the page (the next round: "A progress bar right on that media would be good.
     *  started at 0% up to 100% when the media is done being generated"; `paintTileBar`). */
    function waitingFrame(doc, state) {
        const parts = state.split("|");
        const video = parts[1] === "video";
        const frame = tileFrame(doc, "with-bar");
        const line = make(doc, "span", "strip-wait-line");
        line.appendChild(make(doc, "span", "strip-wait-words", video ? "Waiting for video" : "Waiting for image"));
        const dots = make(doc, "span", "strip-dots");
        dots.setAttribute("aria-hidden", "true");
        line.appendChild(dots);
        frame.appendChild(line);
        const percent = make(doc, "span", "strip-percent", "0%");
        percent.setAttribute("aria-hidden", "true");
        frame.appendChild(percent);
        const bar = make(doc, "span", "strip-progress");
        bar.setAttribute("role", "progressbar");
        bar.setAttribute("aria-label", video ? "How far the video has got" : "How far the image has got");
        bar.setAttribute("aria-valuemin", "0");
        bar.setAttribute("aria-valuemax", "100");
        bar.setAttribute("aria-valuenow", "0");
        bar.appendChild(make(doc, "span", "strip-progress-fill"));
        frame.appendChild(bar);
        return frame;
    }

    /** A waiting tile's bar and its number at `share`, 0 to 1 -- or moving, with no
     *  number, while only that its run goes on is known (a WanGP that reports no steps).
     *  The number is whole percent, rounded down: 100% is a run that is made. */
    function paintTileBar(item, share) {
        const bar = item.querySelector(".strip-progress");
        if (!bar) return;
        const fill = bar.firstChild;
        const known = typeof share === "number";
        if (bar.classList.contains("moving") === known) bar.classList.toggle("moving", !known);
        const percent = known ? Math.floor(Math.min(Math.max(share, 0), 1) * 100) : null;
        const width = known ? Math.round(Math.min(Math.max(share, 0), 1) * 1000) / 10 + "%" : "";
        if (fill && fill.style.width !== width) fill.style.width = width;
        if (known) {
            if (bar.getAttribute("aria-valuenow") !== String(percent)) bar.setAttribute("aria-valuenow", String(percent));
        } else if (bar.hasAttribute("aria-valuenow")) {
            bar.removeAttribute("aria-valuenow");
        }
        const words = item.querySelector(".strip-percent");
        const text = known ? percent + "%" : "";
        if (words && words.textContent !== text) words.textContent = text;
    }

    /** How far a tile's run has got, 0 to 1, or null while only that it goes on is known:
     *  0 until it is made -- waiting its turn, Run, its prompt being written -- then
     *  WanGP's own share or Forge's (`progress`), 1 once it is made. While it is made it
     *  never goes back (Forge's share starts again for a Hires fix pass, WanGP's for a
     *  phase), so the bar only fills. */
    Cards.prototype.tileShare = function (job, runId) {
        const key = String((job && job.id) || runId || "");
        if (job && job.state === "done") {
            this.tileShares.delete(key);
            return 1;
        }
        if (!job || job.state !== "running") {
            this.tileShares.delete(key);
            return 0;
        }
        const progress = job.progress;
        const live = this.live.get(job.id);
        let share = null;
        if (progress && typeof progress.fraction === "number") share = progress.fraction;
        else if (live && typeof live.share === "number" && !live.text) share = live.share;
        else if (job.lane === "forge" || !progress || live) share = 0;
        if (share === null) return null;
        const most = Math.max(this.tileShares.get(key) || 0, Math.min(Math.max(Number(share) || 0, 0), 1));
        this.tileShares.set(key, most);
        return most;
    };

    /** A tile's bar as its run is now: a frame still waiting at its run's share, one whose
     *  picture came and is loading behind it at 100%. */
    Cards.prototype.paintTile = function (item) {
        const waiting = (item.getAttribute("data-state") || "").indexOf("wait|") === 0;
        const arriving = item.classList.contains("arriving");
        if (!waiting && !arriving) return;
        const runId = item.getAttribute("data-run") || "";
        paintTileBar(item, arriving ? 1 : this.tileShare(this.jobs.get(runId), runId));
    };

    /** Every drawn tile of a run -- or of every run -- painted as its run is now. */
    Cards.prototype.paintTiles = function (id) {
        this.strips.forEach((kept) => {
            if (!id || !kept.ids || kept.ids.has(id)) this.paintRow(kept, id);
        });
    };

    Cards.prototype.paintRow = function (kept, id) {
        const row = kept && kept.node && kept.node.querySelector(".strip-row");
        if (!row) return;
        Array.prototype.forEach.call(row.children, (item) => {
            if (!id || item.getAttribute("data-run") === id) this.paintTile(item);
        });
    };

    /** Put the gallery's tiles in: a tile not there yet added at its place, one whose
     *  picture came filled in place, the rest left as they are (2026-12-21, the always-keep
     *  rule: "if we simply have an always keep rule based on deterministic UI components
     *  being drawn and filled with placeholder content"). Only once the reply is saved is
     *  a frame no call of it fills taken out. */
    Cards.prototype.fillStrip = function (kept, group, doc) {
        const row = kept.node.querySelector(".strip-row");
        const tiles = this.tilesOf(group);
        const have = new Map();
        Array.prototype.forEach.call(row.children, (child) => {
            have.set(child.getAttribute("data-key"), child);
        });
        // A tap makes the tile's run the card's: read as it is then, so a frame that was
        // a stand-in before its job came, or a row a saved reply took over, is the run
        // and the reply it is now.
        const choose = (item) => () => {
            const runId = item.getAttribute("data-run");
            if (runId) this.chosen.set(kept.call, runId);
            kept.pressed = true;
            this.paint();
        };
        let before = null;
        tiles.forEach((tile) => {
            let item = have.get(tile.key);
            have.delete(tile.key);
            if (!item) {
                item = make(doc, "div", "strip-item");
                item.setAttribute("data-key", tile.key);
                item.setAttribute("role", "listitem");
            }
            if (item.getAttribute("data-run") !== tile.runId) item.setAttribute("data-run", tile.runId);
            item.setAttribute("data-at", String(tile.at + 1));
            tile.lone = tiles.length === 1;
            if (item.getAttribute("data-state") !== tile.state) this.fillTile(item, tile, doc, choose(item));
            else if (item.getAttribute("data-place") !== String(tile.place)) relabel(item, tile.place);
            item.setAttribute("data-place", String(tile.place));
            const next = before ? before.nextSibling : row.firstChild;
            if (next !== item) row.insertBefore(item, next);
            before = item;
            this.paintTile(item);
        });
        if (!group.provisional) {
            have.forEach((item) => {
                if (item.parentNode === row) row.removeChild(item);
            });
        }
        const strip = kept.node;
        const many = row.children.length > 1;
        if (strip.classList.contains("many") !== many) strip.classList.toggle("many", many);
        layStrip(strip);
    };

    /** One tile drawn for what it is now: a picture or video, a frame waiting for one, or
     *  the mark of a run that ended with nothing. The tile itself stays, and nothing in it
     *  is drawn again that need not be (2026-12-21: "It should draw as soon as possible,
     *  and it should be accurate, and it should never disappear"): a frame still waiting
     *  takes another kind in place, and a picture that came is
     *  put in behind its frame, which stays until the picture is there to be seen
     *  (`output`'s `arrived`) -- never an empty tile between the two. */
    Cards.prototype.fillTile = function (item, tile, doc, choose) {
        const was = item.getAttribute("data-state") || "";
        const job = tile.job;
        const output = tile.output;
        const run = "Picture " + tile.place;
        if (!output && was.indexOf("wait|") === 0 && tile.state.indexOf("wait|") === 0) {
            const frame = item.querySelector(".strip-face > .strip-wait");
            if (frame) {
                const parts = tile.state.split("|");
                const note = parts[1] === "video" ? "Waiting for video" : "Waiting for image";
                const words = frame.querySelector(".strip-wait-words");
                if (words && words.textContent !== note) words.textContent = note;
                item.setAttribute("data-state", tile.state);
                item.title = run + " \u00b7 " + note;
                item.setAttribute("aria-label", item.title);
                return;
            }
        }
        if (output) {
            // What the tile showed until now -- its frame waiting, or one that ended --
            // stays in front until the picture has loaded.
            const face = was.indexOf("wait|") === 0 ? item.querySelector(".strip-face") : null;
            Array.prototype.slice.call(item.childNodes).forEach((child) => {
                if (child !== face) item.removeChild(child);
            });
            item.setAttribute("data-state", tile.state);
            item.classList.remove("cancelled", "ended");
            const named = run + " \u00b7 " + wordOf(output);
            item.setAttribute("aria-label", named);
            item.removeAttribute("title");
            // The frame taken out once the picture has loaded -- or could not be, said so
            // in its place -- so the tile is never empty between them. A small copy is
            // asked for once the tile is near (`whenNear`): until then the frame stays.
            let figure = null;
            let arrived = false;
            const reveal = () => {
                arrived = true;
                if (!figure || figure.parentNode !== item) return;
                if (face && face.parentNode === item) item.removeChild(face);
                item.classList.remove("empty", "waiting", "arriving");
            };
            figure = this.output(output, doc, job, output.kind === "mask" ? 0 : tile.n, {chosen: choose, small: !tile.lone, tile: true,
                                                              title: named, arrived: face ? reveal : null});
            item.appendChild(figure);
            if (!face) {
                item.classList.remove("empty", "waiting", "arriving");
                return;
            }
            item.classList.add("arriving");
            if (arrived) reveal();
            return;
        }
        while (item.firstChild) item.removeChild(item.firstChild);
        item.setAttribute("data-state", tile.state);
        item.classList.remove("cancelled", "ended", "arriving");
        item.classList.add("empty");
        // What the tile shows until its picture comes takes the taps: gone with it when
        // it is filled.
        const face = make(doc, "div", "strip-face");
        let note;
        let why = "";
        if (tile.state.indexOf("wait|") === 0) {
            item.classList.add("waiting");
            note = tile.state.indexOf("|video|") !== -1 ? "Waiting for video" : "Waiting for image";
            face.appendChild(waitingFrame(doc, tile.state));
        } else {
            // Ended with nothing: the same frame, its mark in it, so nothing moves.
            item.classList.remove("waiting");
            item.classList.add("ended");
            const parts = tile.state.split("|");
            const stopped = parts[1] === "cancelled";
            note = stopped ? "Cancelled" : "Nothing made";
            const frame = tileFrame(doc, "strip-ended");
            if (stopped) {
                item.classList.add("cancelled");
                frame.appendChild(stopMark(doc));
            } else {
                frame.appendChild(make(doc, "span", "strip-note", note));
                // Why, where the empty frame is (2026-12-24: "the last image didnt even
                // render!" -- the reason was in the card under it, which was not open).
                why = parts.slice(2).join("|");
                if (why) frame.appendChild(make(doc, "span", "strip-why", why));
            }
            face.appendChild(frame);
        }
        item.appendChild(face);
        item.title = run + " \u00b7 " + note + (why ? ": " + why : "");
        item.setAttribute("aria-label", item.title);
        onTaps(face, {single: choose, double: () => {}, key: "run:" + tile.key});
    };

    /** A row watched for its width: every row by one observer, so a window made wider is
     *  one pass over all of them (`fitStrips`), not each in turn. */
    Cards.prototype.watchRow = function (kept, row) {
        if (typeof ResizeObserver !== "function") return;
        if (!this.rowWatch) {
            this.rowWatch = new ResizeObserver((entries) => {
                const rows = new Set(entries.map((entry) => entry.target));
                const changed = [];
                this.strips.forEach((one) => {
                    if (!rows.has(one.row)) return;
                    const width = one.row.clientWidth;
                    if (width === one.width) return;
                    one.width = width;
                    changed.push(one);
                });
                this.fitStrips(changed);
            });
        }
        kept.row = row;
        kept.width = 0;
        this.rowWatch.observe(row);
    };

    /** A gallery taken out for good, and its row no longer watched. */
    Cards.prototype.forgetStrip = function (kept) {
        if (!kept) return;
        if (this.rowWatch && kept.row) this.rowWatch.unobserve(kept.row);
        dropStrip(kept);
    };

    /** A row's own listeners: its size, its scroll, the wheel, its scrubber. */
    Cards.prototype.wireStrip = function (kept) {
        const strip = kept.node;
        const row = strip.querySelector(".strip-row");
        const size = strip.querySelector(".strip-size-input");
        const bar = strip.querySelector(".strip-scrubber");
        // The reader's own hand on the row -- a sideways wheel turned over it, a finger on
        // it, its scrubber held: a scroll while it is there, or that follows it within
        // ROW_HAND_MS, moves the row by hand, and the row stops bringing the card's run
        // into view until it is asked to again.
        let handAt = 0;
        let touching = false;
        let held = null;
        let drag = null;
        const hand = () => { handAt = Date.now(); };
        // In the reader's hand, and so left be by `settleStrips`; and let go of when the
        // row is moved to the card's run (`revealRun`, the mark), which ends the hand's turn.
        kept.moving = () => !!held || touching || !!(drag && drag.on) || Date.now() - handAt < ROW_HAND_MS;
        kept.letGo = () => { handAt = 0; };
        // Every row and every card's lone picture, in every place, follow it as it moves.
        size.addEventListener("input", () => setGalleryHeight(size.value));
        row.addEventListener("scroll", () => {
            if (row.isConnected && row.clientWidth > 0) kept.scroll = row.scrollLeft;
            if (kept.moving()) {
                kept.moved = true;
                hand();
            }
            this.drawScrubber(kept);
        }, {passive: true});
        // Only a sideways scroll moves the row -- a wheel tilted, Shift with the wheel, two
        // fingers across a touchpad -- or a drag (2026-12-21: "I want the scroll to only
        // accept left right scroll or drag actions. right now, it is scrolling left and
        // right with up and down scroll events!"): an up-and-down wheel over it is the
        // conversation's, which the browser gives it, as the row cannot scroll that way.
        row.addEventListener("wheel", (event) => {
            if (event.ctrlKey || event.metaKey) return;
            if (Math.abs(event.deltaX) > Math.abs(event.deltaY)) hand();
        }, {passive: true});
        this.watchRow(kept, row);
        // A finger's swipe past either end of the row is not the browser's Back.
        row.addEventListener("touchstart", () => {
            touching = true;
            holdHistorySwipe(row.ownerDocument, true);
        }, {passive: true});
        ["touchend", "touchcancel"].forEach((type) => row.addEventListener(type, () => {
            touching = false;
            hand();
            holdHistorySwipe(row.ownerDocument, false);
        }, {passive: true}));
        // The left button pressed on the row and dragged moves it, as a finger does
        // (2026-12-24: "I should be able to drag by using my left mouse click to press down
        // and drag left and right. Holding in one place should still have its current action
        // of attaching to my reply, but dragging will move the gallery left and right"). It
        // begins TAP_SLOP_PX along, and from then the press is no tap and no hold; one held
        // still until it attached is that hold's to its end. The moves are heard on the
        // window: the row may be drawn into another place in the page under the press.
        const win = row.ownerDocument.defaultView || window;
        const dragged = (event) => {
            if (!drag || event.pointerId !== drag.id) return;
            if (!(event.buttons & 1)) {
                dropped(event);
                return;
            }
            const along = event.clientX - drag.x;
            if (!drag.on) {
                if (holding && holding.id === drag.id && holding.fired) {
                    dropped(event);
                    return;
                }
                if (Math.abs(along) <= TAP_SLOP_PX) return;
                drag.on = true;
                if (holding && holding.id === drag.id) holding.stop();
                try {
                    row.setPointerCapture(drag.id);
                } catch (error) { /* the window hears its moves still */ }
                row.classList.add("dragging");
            }
            event.preventDefault();
            row.scrollLeft = drag.from - along;
        };
        const dropped = (event) => {
            if (!drag || (event && event.pointerId !== undefined && event.pointerId !== drag.id)) return;
            const was = drag;
            drag = null;
            win.removeEventListener("pointermove", dragged, true);
            win.removeEventListener("pointerup", dropped, true);
            win.removeEventListener("pointercancel", dropped, true);
            win.removeEventListener("blur", dropped);
            row.classList.remove("dragging");
            if (!was.on) return;
            hand();
            // The click a release makes is the drag's: no tap of the message or a tile.
            const swallow = (click) => {
                click.stopPropagation();
                click.preventDefault();
            };
            win.addEventListener("click", swallow, {capture: true, once: true});
            win.setTimeout(() => win.removeEventListener("click", swallow, true), 0);
        };
        const roomy = () => row.scrollWidth - row.clientWidth > 1;
        row.addEventListener("pointerdown", (event) => {
            dropped();
            if (event.pointerType !== "mouse" || event.button !== 0 || ownedPress(event) || !roomy()) return;
            // A playing video's own controls keep their press: its scrubber is dragged too.
            if (event.target && event.target.tagName === "VIDEO") return;
            drag = {id: event.pointerId, x: event.clientX, from: row.scrollLeft, on: false};
            win.addEventListener("pointermove", dragged, true);
            win.addEventListener("pointerup", dropped, true);
            win.addEventListener("pointercancel", dropped, true);
            win.addEventListener("blur", dropped);
        });
        // The browser's own drag of a picture, or a selection, would take the press.
        ["dragstart", "selectstart"].forEach((type) => row.addEventListener(type, (event) => {
            if (drag) event.preventDefault();
        }));
        const handleBox = () => {
            const width = bar.clientWidth || 0;
            const whole = row.scrollWidth || 0;
            const view = row.clientWidth || 0;
            const room = Math.max(0, whole - view);
            const sizeOf = Math.min(width, Math.max(SCRUB_MIN_HANDLE, whole ? width * view / whole : width));
            const travel = Math.max(0, width - sizeOf);
            return {size: sizeOf, travel, left: room ? travel * Math.min(1, Math.max(0, row.scrollLeft / room)) : 0, room};
        };
        const scrubTo = (clientX) => {
            const box = handleBox();
            const rect = bar.getBoundingClientRect();
            const share = box.travel > 0 ? (clientX - rect.left - held.grab) / box.travel : 0;
            row.scrollLeft = Math.round(Math.min(1, Math.max(0, share)) * box.room);
        };
        bar.addEventListener("pointerdown", (event) => {
            if (event.pointerType === "mouse" && event.button !== 0) return;
            event.preventDefault();
            event.stopPropagation();
            // The card's own run's mark is a press that goes somewhere, not a drag.
            if (event.target && event.target.classList && event.target.classList.contains("strip-mark")) {
                this.showCurrent(kept);
                return;
            }
            const box = handleBox();
            const x = event.clientX - bar.getBoundingClientRect().left;
            // On the handle it is held where it was taken; anywhere else the
            // handle's middle comes to the pointer.
            const onHandle = x >= box.left && x <= box.left + box.size;
            held = {pointer: event.pointerId, grab: onHandle ? x - box.left : box.size / 2};
            try {
                bar.setPointerCapture(event.pointerId);
            } catch (error) { /* the moves still come to the bar */ }
            bar.classList.add("scrubbing");
            if (!onHandle) scrubTo(event.clientX);
            this.drawScrubber(kept);
        });
        bar.addEventListener("pointermove", (event) => {
            if (!held || event.pointerId !== held.pointer) return;
            event.preventDefault();
            scrubTo(event.clientX);
            this.drawScrubber(kept);
        });
        const end = (event) => {
            if (!held || (event && event.pointerId !== undefined && event.pointerId !== held.pointer)) return;
            try {
                bar.releasePointerCapture(held.pointer);
            } catch (error) { /* released already */ }
            hand();
            held = null;
            bar.classList.remove("scrubbing");
            this.drawScrubber(kept);
        };
        ["pointerup", "pointercancel", "lostpointercapture"].forEach((type) => bar.addEventListener(type, end));
        // The bar is the drag's, never the page's pan under it.
        bar.addEventListener("touchmove", (event) => {
            if (held && event.cancelable) event.preventDefault();
        }, {passive: false});
        kept.scrubbing = () => !!held;
    };

    /** Every row of this place in the page -- one turned to one run at a time is
     *  out of it (`paintGallery`) -- laid out once it is there, and scrolled to where
     *  it was: to its end when a run came while it was open, back to where it was
     *  when it was moved in the page; and then the card's run brought into view where
     *  it is to be. */
    Cards.prototype.settleStrips = function (calls) {
        const shown = [];
        this.strips.forEach((kept, call) => {
            if (kept.node.isConnected && (!calls || calls.has(call) || kept.reveal)) shown.push(kept);
        });
        this.fitStrips(shown, () => {
            // Where each row is to be, read for all before any is moved.
            const places = shown.map((kept) => {
                const row = kept.node.querySelector(".strip-row");
                if (!(row.clientWidth > 0) || (kept.laid && kept.moving())) return null;
                const room = Math.max(0, row.scrollWidth - row.clientWidth);
                const wanted = Math.min(room, Math.max(0, kept.scroll === Infinity ? room : kept.scroll || 0));
                return {kept, row, wanted, now: row.scrollLeft};
            });
            places.forEach((place) => {
                if (!place) return;
                // A row moved in the page -- its reply drawn again, for a new revision --
                // loses its scroll and says nothing: it goes back to where it was.
                if (Math.abs(place.now - place.wanted) >= 1) place.row.scrollLeft = place.wanted;
                if (place.kept.laid) return;
                place.kept.laid = true;
                place.kept.scroll = place.wanted;
            });
            shown.forEach((kept) => {
                if (!kept.reveal || !kept.laid) return;
                // Not under a tap: the row slid along between the two taps of a double tap
                // put the second on another picture, or none. Once the tap is over.
                if (tapping()) {
                    this.settleAfterTap();
                    return;
                }
                kept.reveal = false;
                this.revealRun(kept);
            });
        });
    };

    /** The rows settled again once the tap under way is over. */
    Cards.prototype.settleAfterTap = function () {
        if (this.afterTap) return;
        this.afterTap = window.setTimeout(() => {
            this.afterTap = 0;
            this.settleStrips();
        }, DOUBLE_TAP_MS + 20);
    };

    /** The card's run in the row brought into view -- every picture of it that fits,
     *  else its first -- by as little as the row has to move. */
    Cards.prototype.revealRun = function (kept) {
        const row = kept.node.querySelector(".strip-row");
        const items = row ? row.querySelectorAll(".strip-item.current") : [];
        if (!items.length || !row.clientWidth) return;
        const start = items[0].offsetLeft;
        const last = items[items.length - 1];
        // Within a pixel is in view: offsets are rounded, the row's tiles are not.
        let to = row.scrollLeft;
        if (last.offsetLeft + last.offsetWidth > to + row.clientWidth + 1) {
            to = last.offsetLeft + last.offsetWidth - row.clientWidth;
        }
        if (start < to - 1) to = start;
        if (Math.abs(row.scrollLeft - to) >= 1) row.scrollLeft = to;
        kept.scroll = row.scrollLeft;
        kept.letGo();
    };

    /** The row at the gallery's height, as this browser keeps it and the window allows,
     *  and its slider saying so. Its tiles are as wide as they are tall, so
     *  the row's place is scaled with the height: what was at its left edge stays there. */
    Cards.prototype.fitStrip = function (kept) {
        this.fitStrips([kept]);
    };

    /** Rows sized together: every one read, then every one written, and only then the next
     *  thing read. Done a row at a time, each read after another's write laid the whole
     *  conversation out again, once or twice for every reply in it: a long thread stood still
     *  for a second as it was opened, and for half of one at every picture that came
     *  (2027-01-01). `place`: what puts the rows where they were, between their sizes and
     *  their scrubbers. */
    Cards.prototype.fitStrips = function (rows, place) {
        const shown = rows.filter((kept) => kept && kept.node && kept.node.isConnected);
        if (!shown.length) return;
        const win = shown[0].node.ownerDocument.defaultView || window;
        const highest = galleryHighest(win);
        const sized = shown.map((kept) => {
            const row = kept.node.querySelector(".strip-row");
            return {kept, row, width: row ? row.clientWidth : 0, scroll: row && kept.laid ? row.scrollLeft : 0};
        });
        const scaled = [];
        sized.forEach((one) => {
            const strip = one.kept.node;
            const height = Math.min(galleryHeight(one.width), highest);
            const tile = height + "px";
            const was = parseFloat(strip.style.getPropertyValue("--strip-tile")) || 0;
            if (strip.style.getPropertyValue("--strip-tile") !== tile) {
                strip.style.setProperty("--strip-tile", tile);
                if (was > 0 && one.width > 0 && one.scroll > 0) scaled.push({one, share: height / was});
            }
            const size = strip.querySelector(".strip-size-input");
            if (!size) return;
            if (size.max !== String(highest)) size.max = String(highest);
            if (size.value !== String(height)) size.value = String(height);
            const words = height + " pixels tall";
            if (size.getAttribute("aria-valuetext") !== words) size.setAttribute("aria-valuetext", words);
        });
        scaled.forEach(({one, share}) => {
            const room = Math.max(0, one.row.scrollWidth - one.row.clientWidth);
            const to = Math.min(room, Math.round(one.scroll * share));
            if (Math.abs(one.row.scrollLeft - to) >= 1) one.row.scrollLeft = to;
            one.kept.scroll = one.row.scrollLeft;
        });
        if (place) place();
        this.drawScrubbers(shown);
    };

    /** The scrubber as the row stands: shown while the row holds more than it shows. */
    Cards.prototype.drawScrubber = function (kept) {
        this.drawScrubbers([kept]);
    };

    Cards.prototype.drawScrubbers = function (rows) {
        const shown = [];
        rows.map((kept) => {
            const row = kept.node.querySelector(".strip-row");
            const bar = kept.node.querySelector(".strip-scrubber");
            return row && bar ? {kept, row, bar, view: row.clientWidth, whole: row.scrollWidth} : null;
        }).forEach((one) => {
            if (!one) return;
            one.room = Math.max(0, one.whole - one.view);
            const on = one.view > 0 && one.room > 2;
            if (one.bar.hidden === on) one.bar.hidden = !on;
            if (on) shown.push(one);
        });
        shown.map(scrubberAt).forEach(writeScrubber);
    };

    /** Where a scrubber's parts go: everything read, nothing written. */
    function scrubberAt(one) {
        const {kept, row, bar, view, room} = one;
        const width = bar.clientWidth || 0;
        const whole = one.whole || 1;
        const scroll = row.scrollLeft;
        const size = Math.min(width, Math.max(SCRUB_MIN_HANDLE, width * view / whole));
        const travel = Math.max(0, width - size);
        const left = travel * Math.min(1, Math.max(0, scroll / room));
        // The card's run, where it is in the whole row, while it is out of view.
        const current = row.querySelector(".strip-item.current");
        let mark = null;
        if (current) {
            const start = current.offsetLeft;
            const long = current.offsetWidth;
            if (!(start >= scroll - 1 && start + long <= scroll + view + 1)) {
                mark = Math.round(Math.min(width, Math.max(0, width * (start + long / 2) / whole)) - 6) + "px";
            }
        }
        // While it is held: which run the view starts at, as the Clipboard's says
        // which picture its view starts at -- and at the end of the row, the last.
        let words = null;
        if (typeof kept.scrubbing === "function" && kept.scrubbing()) {
            const items = Array.prototype.slice.call(row.querySelectorAll(".strip-item"));
            const atEnd = scroll >= room - 1;
            const at = atEnd ? items[items.length - 1]
                : items.find((item) => item.offsetLeft + item.offsetWidth / 2 >= scroll) || items[items.length - 1];
            words = at ? "Picture " + (items.indexOf(at) + 1) + " of " + items.length : "";
        }
        return {bar, left, size, mark, words, now: String(Math.round(100 * scroll / room))};
    }

    function writeScrubber(at) {
        const bar = at.bar;
        const handle = bar.querySelector(".strip-handle");
        const place = Math.round(at.left) + "px";
        const across = Math.round(at.size) + "px";
        if (handle.style.left !== place) handle.style.left = place;
        if (handle.style.width !== across) handle.style.width = across;
        if (bar.getAttribute("aria-valuenow") !== at.now) bar.setAttribute("aria-valuenow", at.now);
        const mark = bar.querySelector(".strip-mark");
        if (mark) {
            if (at.mark !== null && mark.style.left !== at.mark) mark.style.left = at.mark;
            if (mark.hidden !== (at.mark === null)) mark.hidden = at.mark === null;
        }
        const bubble = bar.querySelector(".strip-bubble");
        if (!bubble) return;
        if (at.words === null) {
            if (!bubble.hidden) bubble.hidden = true;
            return;
        }
        if (bubble.textContent !== at.words) bubble.textContent = at.words;
        bubble.hidden = false;
        bubble.style.left = Math.round(at.left + at.size / 2) + "px";
    }

    /** The card's own run brought into the middle of the row. */
    Cards.prototype.showCurrent = function (kept) {
        kept.moved = false;
        const row = kept.node.querySelector(".strip-row");
        const current = row && row.querySelector(".strip-item.current");
        if (!current) return;
        row.scrollLeft = Math.max(0, current.offsetLeft - (row.clientWidth - current.offsetWidth) / 2);
        kept.scroll = row.scrollLeft;
        kept.letGo();
        this.drawScrubber(kept);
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

    /** Your pictures' or video's names, as a message names them: @image.N for each
     *  picture, in the order they are drawn -- the first's `plus_picture`, then the
     *  others' `plus_more` -- or @video.N for a video, counted on its own
     *  (mc_llm_media). A hold on a picture attaches it again, to the next message. */
    Cards.prototype.paintBadge = function (node, row, doc) {
        const video = Number(row.plus_video) || 0;
        const kind = video ? "video" : "image";
        const numbers = video ? [video]
            : [Number(row.plus_picture) || 0].concat((Array.isArray(row.plus_more) ? row.plus_more : [])
                .map((number) => Number(number) || 0));
        if (!numbers.some(Boolean)) return this.unhold(node);
        const place = this.ask("holder", node, true);
        if (!place || !place.box) return false;
        let moved = false;
        let badges = place.box.querySelector(".badges");
        if (!badges) {
            badges = make(doc, "div", "badges");
            place.box.appendChild(badges);
            moved = true;
        }
        const words = numbers.map((number) => (number ? "@" + kind + "." + number : ""));
        const named = words.filter(Boolean);
        const shown = Array.prototype.slice.call(badges.children);
        named.forEach((text, at) => {
            let badge = shown[at];
            if (!badge) {
                badge = make(doc, "span", "badge");
                badges.appendChild(badge);
                moved = true;
            }
            if (badge.textContent !== text) {
                badge.textContent = text;
                badge.title = "Name this " + (video ? "video" : "picture") + " in a message as " + text
                    + "; hold it, or right-click it, to attach it to your next message";
            }
        });
        shown.slice(named.length).forEach((badge) => {
            badges.removeChild(badge);
            moved = true;
        });
        // What a macro made each from, when a macro did (Message.made_from), folded.
        const others = row.attachment && Array.isArray(row.attachment.more) ? row.attachment.more : [];
        const made = [row.made || null].concat(others.map((one) => (one && one.made) || null));
        if (this.paintMade(place.box, words.map((word, at) => ({word, made: made[at]})), doc,
                           words.length > 1)) moved = true;
        // And each one's address, by which the full-screen view finds it (`ownPicture`).
        const urls = [row.attachment && row.attachment.url].concat(others.map((one) => one.url));
        // A hold on each picture attaches it again, to the next message.
        ownFigures(node, place).forEach((figure, at) => {
            const number = numbers[at] || 0;
            const picture = figure.querySelector("img, video");
            if (!number || !picture) return;
            const ref = {kind, number};
            this.figures.set(figure, {name: kind + "." + number, ref, made: made[at] || null, url: urls[at]});
            pressHolds(figure, () => {
                const found = this.figures.get(figure);
                if (found) this.attach(found.ref, picture, found.made);
            });
            attachers.set(picture, {
                word: words[at],
                attach: () => {
                    const found = this.figures.get(figure);
                    return found ? this.attach(found.ref, picture, found.made) : "";
                },
                attached: () => figure.hasAttribute("data-attached"),
            });
        });
        return moved;
    };

    /** Under your pictures a macro made: "Made by @krea.cat", folded, with the prompt
     *  each was made from -- for a message of several (`several`), each named first.
     *  `entries` are `{word, made}`, one a picture. True when a fold was drawn or
     *  taken out. */
    Cards.prototype.paintMade = function (box, entries, doc, several) {
        const wanted = entries.map((entry) => {
            const made = entry.made;
            const prompt = made && typeof made === "object" ? String(made.prompt || "").trim() : "";
            if (!prompt) return null;
            const head = (several && entry.word ? entry.word + " \u00b7 " : "")
                + "Made by " + (made.macro ? "@" + made.macro : "a macro");
            return {head, prompt};
        }).filter(Boolean);
        const folds = Array.prototype.filter.call(box.children, (child) => child.classList.contains("made"));
        let moved = false;
        wanted.forEach((one, at) => {
            let fold = folds[at];
            const mark = JSON.stringify([one.head, one.prompt]);
            if (fold && fold.dataset.made === mark) return;
            if (!fold) {
                fold = make(doc, "details", "made");
                box.appendChild(fold);
                moved = true;
            }
            while (fold.firstChild) fold.removeChild(fold.firstChild);
            fold.dataset.made = mark;
            fold.appendChild(make(doc, "summary", "", one.head));
            fold.appendChild(make(doc, "div", "made-prompt", one.prompt));
            fold.title = "The prompt it was made from goes with it to the model";
        });
        folds.slice(wanted.length).forEach((fold) => {
            box.removeChild(fold);
            moved = true;
        });
        return moved;
    };

    // What of a card is its own to tap: its controls, its pictures and videos, its row's
    // tiles and the scrubber under them. A tap anywhere else on it is a tap on its message
    // (`tapCard`), as a tap on the message's words is.
    const CARD_OWN = "button, a, input, textarea, select, summary, label, [role=\"scrollbar\"], "
        + "[role=\"slider\"], .strip-item, .strip-scrubber, .job-media, .job-frame, .job-out, "
        + "figure, img, video, canvas";

    function tapsMessage(target, card) {
        if (!target || !card || !card.contains(target) || typeof target.closest !== "function") return false;
        const own = target.closest(CARD_OWN);
        return !own || !card.contains(own);
    }

    /** Whether a reply's cards show their details: while its message shows its actions --
     *  tapped open, or the studio's newest reply -- and never while it is being written
     *  (2026-12-21: "The reply and the message media gallery options should show / hide at
     *  the same time"; the owner's `messageOpen`). */
    Cards.prototype.messageOpen = function (node, row) {
        return !!this.ask("messageOpen", node, row);
    };

    /** A tap on a card that is not one of its controls or pictures: its message's actions
     *  shown, or put away, and its cards' details with them (the owner's `tapMessage`). A
     *  second tap of a double tap does nothing more. */
    Cards.prototype.tapCard = function (card) {
        let entry = null;
        this.drawnCards.forEach((one) => {
            if (one.node === card) entry = one;
        });
        if (!entry || !entry.bubble) return false;
        const now = Date.now();
        if (now - (this.tappedAt || 0) < DOUBLE_TAP_MS) return false;
        this.tappedAt = now;
        this.ask("tapMessage", entry.bubble, entry.row);
        this.syncDetails();
        return true;
    };

    /** Every card's details as its message's actions are now: for a view that shows or
     *  puts away a message's actions without drawing its cards again (the panel's
     *  `reveal`). */
    Cards.prototype.syncDetails = function () {
        let changed = false;
        this.drawnCards.forEach((entry) => {
            if (!entry.bubble || !entry.node.isConnected) return;
            if (setDetails(entry.node, this.messageOpen(entry.bubble, entry.row))) changed = true;
        });
        if (changed) {
            this.noteCardShapes();
            this.ask("drawn");
        }
        return changed;
    };

    /** A card's details shown, or put away: the card at its own height after it, no room
     *  kept for another run's lines. Whether it changed. */
    function setDetails(card, shown) {
        if (card.hasAttribute("data-details") === !!shown) return false;
        if (shown) card.setAttribute("data-details", "");
        else card.removeAttribute("data-details");
        if (card.style.minHeight) card.style.minHeight = "";
        Array.prototype.slice.call(card.querySelectorAll(":scope > .job-line-kept"))
            .forEach((room) => card.removeChild(room));
        return true;
    }

    /** The pictures a message of yours shows, in the order they are drawn: its own
     *  figures, never one of the cards'. */
    function ownFigures(node, place) {
        if (!node || typeof node.querySelectorAll !== "function") return [];
        return Array.prototype.filter.call(node.querySelectorAll("figure"), (figure) =>
            !(place && place.box && place.box.contains(figure))
            && !(place && place.host && place.host.contains && place.host.contains(figure)));
    }

    Cards.prototype.card = function (job, doc) {
        const card = make(doc, "div", "job");
        card.dataset.job = cssId(job.id);
        card.dataset.state = job.state || "";
        // A tap on it that is not one of its controls or pictures is a tap on its message:
        // the message's actions and the card's details shown, or put away, together.
        card.addEventListener("click", (event) => {
            if (!tapsMessage(event.target, card)) return;
            const selection = card.ownerDocument.defaultView && card.ownerDocument.defaultView.getSelection
                ? card.ownerDocument.defaultView.getSelection() : null;
            if (selection && !selection.isCollapsed && selection.anchorNode && card.contains(selection.anchorNode)) return;
            this.tapCard(card);
        });
        const head = make(doc, "div", "job-head");
        head.appendChild(make(doc, "span", "job-name", job.macro ? "@" + job.macro : "A macro"));
        const state = make(doc, "span", "job-state", job.state === "gone"
            ? (job.starting ? "Starting…" : "No longer kept")
            : (job.status && !isOver(job) ? job.status : job.state_text || job.state));
        head.appendChild(state);
        // "4 × 2": the thread's batch it ran with, when it makes more than one picture.
        const batch = batchWords(job);
        if (batch) {
            const tag = make(doc, "span", "job-batch", batch);
            tag.title = "Batch size \u00d7 batch count: " + batchTotal(job) + " pictures";
            head.insertBefore(tag, state);
        }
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
            const around = literalsLine(job, doc);
            if (around) card.appendChild(around);
            if (job.fixed) card.appendChild(make(doc, "div", "job-note", "A fixed prompt: it runs as it is."));
            else if (job.refine) {
                card.appendChild(make(doc, "div", "job-note", "A draft: Run writes it out by the macro's "
                    + "guide first. Change it and Run runs your words as they are."));
            }
        } else if (prompt) {
            // The prompt as Forge was given it: the macro's literals round the words, told apart.
            const literals = literalsOf(job);
            const words = make(doc, "details", "job-words");
            words.appendChild(make(doc, "summary", "", ({edit: "Its steps", mask: "What it looked for", upscale: "Its size",
                                                           concatenate: "How they stand"}[job.target]
                || (job.fixed ? "Its fixed prompt" : "Its prompt"))
                + (literals.positive || literals.negative ? ", with its literals" : "")));
            const shown = make(doc, "div", "job-words-text");
            if (literals.positive) {
                shown.appendChild(literalSpan(doc, "positive", literals.positive));
                shown.appendChild(doc.createTextNode(" "));
            }
            shown.appendChild(doc.createTextNode(prompt));
            if (literals.negative) {
                shown.appendChild(doc.createTextNode(" "));
                shown.appendChild(literalSpan(doc, "negative", literals.negative));
            }
            words.appendChild(shown);
            card.appendChild(words);
        }

        // What the call changed of the macro's settings, as you asked (mc_plus_macros.changes);
        // its size and its seed are the line after, as the run had them.
        const changes = job.changes && typeof job.changes === "object"
            ? Object.keys(job.changes).filter((key) => key !== "size" && key !== "seed") : [];
        if (changes.length) {
            card.appendChild(make(doc, "div", "job-changes", "Changed: " + changes.slice(0, 6)
                .map((key) => key + " " + String(job.changes[key])).join(" · ")));
        }
        // The size and the seed it ran at, chosen and recorded by Conversation+ (2026-12-12:
        // "let the model choose to fix the seed"): "1344×768 · 16:9 · seed 2210483".
        const specs = specsWords(job);
        if (specs) {
            const line = make(doc, "div", "job-specs", specs);
            // Why it is fixed (2026-12-12: "lets give llm the ability to fix or set a seed
            // instead if random"): a call's word fixes it for the thread's later runs too.
            if (job.seed_fixed) line.title = job.seed_here
                ? "Its seed is fixed in this conversation, until a call asks for seed=\"new\""
                : "Its seed was fixed: " + (job.seed_asked
                    ? "the call asked for seed=\"" + job.seed_asked + "\"" : "the macro keeps it");
            card.appendChild(line);
        }
        // The LoRAs chosen for the macro in this conversation, which this run uses in place
        // of its own (mc_plus_compare); and those its @forge.lora add, over either
        // (mc_plus_loras).
        if (Array.isArray(job.thread_set)) {
            card.appendChild(make(doc, "div", "job-changes job-loras job-loras-chosen", "LoRAs chosen in this "
                + "conversation: " + (lorasWords(job.thread_set) || "none")));
        }
        const added = lorasWords(job.thread_loras);
        if (added) card.appendChild(make(doc, "div", "job-changes job-loras", "LoRAs from this conversation: " + added));

        // What a run made is in its reply's gallery, at the card's top (`paintGallery`): the
        // card's own place for it stays empty and out of sight, so nothing is drawn or asked
        // for twice -- a picture was fetched whole for a place never shown.
        const media = make(doc, "div", "job-media");
        media.hidden = true;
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
            // A call still being written has no job to cancel yet (`provisional`).
            if (!job.slot) act("cancel", "Cancel", "Stop it: one waiting is not run, one running is stopped");
            // Its whole queue, on the media being made (2026-12-12: "if there's a bunch of
            // image or video requests sitting in the pipeline, it's going to stop me from
            // doing something that I might want to do immediately. So I can see the queue
            // breaker being right on the media being generated").
            const video = job.lane === "wangp";
            const lane = button(doc, "job-act lane", video ? "Stop all videos" : "Stop all images",
                                video ? "Stop the video queue: every video Conversation+ is making or has "
                                    + "waiting, in every thread, is cancelled"
                                    : "Stop the image queue: every picture Conversation+ is making or has "
                                    + "waiting, in every thread, is cancelled");
            lane.setAttribute("data-lane", video ? "video" : "image");
            lane.addEventListener("click", () => {
                if (!lane.disabled) this.stopLane(video ? "video" : "image", lane);
            });
            acts.appendChild(lane);
        } else if (isOver(job) && job.state !== "gone" && !job.starting) {
            // An upscale that is done would only come out the same again.
            if (job.target === UPSCALE_WORD) {
                if (job.state !== "done") act("again", "Again", "Upscale it once more");
            } else if (job.target === EDIT_WORD || job.target === MASK_WORD || job.target === SHEET_WORD) {
                act("again", "Again", job.target === EDIT_WORD ? "Do its steps once more"
                    : job.target === MASK_WORD ? "Look for it once more" : "Join them once more");
            } else act("again", "Again", "Run it once more with the prompt it ran and a new seed: the bar's "
                + "Batch size of pictures");
            // A new prompt from the same place in the conversation, with a new seed
            // (2026-12-10: "I want for the exact same message to generate a brand new
            // prompt"), as many times as the bar's Reroll says (2026-12-17): the
            // conversation is set aside for each and brought back.
            if (canReroll(job)) {
                act("reroll", "Re-roll prompt", "Write its prompt again from the same place in the "
                    + "conversation, with a new seed, and run it, as many times as the bar's Reroll "
                    + "says. The conversation is brought back after each.");
            }
        }
        // Its macro's LoRAs in this conversation, seen, changed and run (2026-12-22: "so I
        // can directly edit or add LoRa while still in the conversation+ mode"): a Forge
        // macro's -- a WanGP one's can have a strength for each step.
        if (loraCompare() && job.lane === "forge" && job.macro && isOver(job) && job.state !== "gone"
            && !job.starting) {
            const loras = button(doc, "job-act job-act-loras", undefined, "The LoRAs @" + job.macro + " runs with in "
                + "this conversation: see, change or add, and run it again with them");
            loras.appendChild(loraCompare().icon(doc, "sliders", 14));
            loras.appendChild(make(doc, "span", "", "LoRAs"));
            loras.addEventListener("click", () => {
                if (!loras.disabled) this.openLoras(job.macro_id || job.macro, job.id, loras);
            });
            acts.appendChild(loras);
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

    /** What a job made, its `index`th: a picture, or a video -- a double tap shows it
     *  full screen, a hold attaches it to your next message -- with the gallery's two
     *  saves over it. A video is its first frame, a small copy marked ▶, and its file is
     *  asked for once a tap plays it here, or it is shown full screen or saved: every
     *  video of a thread was fetched whole as the thread was drawn, each on every opening
     *  (2026-12-24: "I would rather them actually use a cached thumbnail instead of
     *  trying to load the whole video into the reply thread").
     *
     *  `options.chosen`: a tap on it, in the row of Again's runs, makes its run the
     *  card's, and plays a video; `options.title`: what a pointer
     *  resting on it is told, its number when none is given; `options.arrived`: told
     *  once it can be seen (`fillTile` keeps a tile's frame until then).
     *
     *  No words under it: the view is kept compact, at the user's word ("I need my
     *  view to be compact, so i cannot waste space on titles / name spamming"). Its
     *  number -- `@image.3`, what a message names it by -- is its `title`, and its
     *  `alt` or `aria-label`, which take no room. */
    Cards.prototype.output = function (output, doc, job, index, options) {
        const video = output.kind === "video";
        // A tile of a batch or of the row of runs, and any video: a small copy, asked for
        // once it is near.
        const small = video || !!(options && options.small);
        const tile = !!(options && (options.tile || options.small));
        const figure = make(doc, "figure", "job-out" + (video ? " video" : "") + (small ? " small" : "")
                            + (tile ? " tile" : ""));
        const word = wordOf(output);
        figure.title = (options && options.title) || word;
        // A mask is used by its number and is nothing to attach or save (`index` 0).
        const ref = {kind: video ? "video" : "image", number: output.kind === "mask" ? 0 : Number(output.number) || 0};
        if (ref.number) figure.setAttribute("data-media", ref.kind + "." + ref.number);
        const chosen = options && typeof options.chosen === "function" ? options.chosen : null;
        // `options.arrived`: told once, when it can be seen -- loaded, or said to be missing.
        const arrived = options && typeof options.arrived === "function" ? options.arrived : null;
        let told = false;
        const tell = () => {
            if (told || !arrived) return;
            told = true;
            arrived();
        };
        const missing = () => {
            if (figure.classList.contains("missing")) return;
            figure.classList.add("missing");
            while (figure.firstChild) figure.removeChild(figure.firstChild);
            figure.appendChild(make(doc, "span", "note", video ? "Video unavailable" : "Picture unavailable"));
            tell();
        };
        const store = this.store();
        if (!output.url || !store || typeof store.picture !== "function") {
            missing();
            return figure;
        }
        const shown = make(doc, "img");
        shown.alt = word;
        if (output.width && output.height) {
            shown.setAttribute("width", String(output.width));
            shown.setAttribute("height", String(output.height));
        }
        // A video whose first frame cannot be had can still be played: its mark alone.
        const unseen = () => {
            shown.removeAttribute("src");
            figure.classList.add("unseen");
            tell();
        };
        shown.addEventListener("error", video ? unseen : missing);
        if (arrived) shown.addEventListener("load", tell, {once: true});
        const frame = make(doc, "div", "job-frame");
        frame.appendChild(shown);
        // A hold attaches it to your next message, with the prompt it was made from,
        // or takes it off again; full screen does the same (`attachers`).
        const made = job && String(job.prompt || "").trim() ? {macro: job.macro || "", prompt: job.prompt} : null;
        let film = null;
        const now = () => (film && film.video()) || shown;
        const hold = ref.number ? () => this.attach(ref, now(), made) : null;
        const attaches = (media) => {
            if (!hold) return;
            attachers.set(media, {word: mediaWord(ref), attach: hold,
                                  attached: () => figure.classList.contains("is-attached")});
        };
        attaches(shown);
        // Full screen, from where it moves through the conversation's others: a video
        // from where it is, when it has been played here.
        const full = () => {
            if (film) film.rest();
            openViewer(now(), {cards: this, url: output.url, kind: ref.kind});
        };
        if (video) {
            // Over the whole of its first frame, and once it is played over all but its
            // own controls along its foot: a tap here plays or pauses it, and makes its
            // run the card's; a double tap shows it full screen, and the browser's own
            // double click -- its full screen -- never reaches it.
            const catcher = make(doc, "div", "job-tap");
            film = playsInPlace(shown, {
                host: figure,
                load: () => videoOf(store, output.url),
                failed: missing,
                draw: (made) => {
                    made.controls = true;
                    made.setAttribute("aria-label", word);
                    made.addEventListener("error", missing);
                    catcher.style.bottom = CONTROLS_STRIP_PX + "px";
                    attaches(made);
                },
            });
            const play = () => {
                if (chosen) chosen();
                film.toggle();
            };
            const mark = make(doc, "span", "job-play", "\u25b6");
            mark.setAttribute("aria-hidden", "true");
            frame.appendChild(mark);
            catcher.tabIndex = 0;
            catcher.setAttribute("role", "button");
            catcher.setAttribute("aria-label", "Play or pause " + word);
            catcher.addEventListener("keydown", (event) => {
                if (event.key !== "Enter" && event.key !== " ") return;
                event.preventDefault();
                event.stopPropagation();
                if (!event.repeat) play();
            });
            frame.appendChild(catcher);
            onTaps(catcher, {single: play, double: full, hold, key: output.url});
        } else {
            onTaps(frame, {single: chosen, double: full, hold, key: output.url,
                           ready: () => viewOf(store, output.url, true).catch(() => null)});
        }
        if (job && index) frame.appendChild(this.saves(output, doc, job, index, video));
        if (output.kind === "mask") {
            // Said on it, or it is taken for another picture that was made.
            const said = make(doc, "span", "job-mask", "Mask: " + word);
            said.title = "What was outlined, the rest dark. It is no picture of its own: use it by its name, as in "
                + "@edit.blur 30% outside " + word;
            frame.appendChild(said);
        }
        const tag = make(doc, "span", "job-attached", "Attached");
        tag.setAttribute("aria-hidden", "true");
        frame.appendChild(tag);
        figure.appendChild(frame);
        const shownAs = (made) => {
            if (shown.parentNode) shown.src = made;
        };
        if (small) {
            wholes.set(shown, () => store.picture(output.url));
            whenNear(figure, () => {
                store.picture(smallAddress(output.url)).then(shownAs, video ? unseen : missing);
            });
        } else {
            wholes.set(shown, () => store.picture(output.url));
            viewOf(store, output.url, false).then(shownAs, missing);
        }
        return figure;
    };

    /** The gallery's two saves, over what a job made: its top-left zone's -- the
     *  browser's downloads, or a folder on this machine, as the Settings page says
     *  (Model Chain: Gallery Quadrant) -- and its top-right one's, Forge's Save,
     *  for a picture. */
    Cards.prototype.saves = function (output, doc, job, index, video) {
        const row = make(doc, "div", "job-saves");
        const folder = savesToFolder();
        const left = button(doc, "job-save", folder ? FOLDER_LABEL : DOWNLOAD_LABEL,
                            folder ? "Save into the Gallery Quadrant's folder" : "Download it");
        left.setAttribute("data-save", "left");
        // On a tile, the glyph alone (`.job-out.tile`).
        left.setAttribute("data-glyph", (folder ? FOLDER_LABEL : DOWNLOAD_LABEL).split(" ")[0]);
        left.addEventListener("click", (event) => {
            event.stopPropagation();
            this.save(left, output, job, index, savesToFolder() ? "folder" : "download");
        });
        row.appendChild(left);
        if (!video) {
            const right = button(doc, "job-save", SAVE_LABEL, "Save it as Forge's Save does, into its folder");
            right.setAttribute("data-save", "forge");
            right.setAttribute("data-glyph", SAVE_LABEL.split(" ")[0]);
            right.addEventListener("click", (event) => {
                event.stopPropagation();
                this.save(right, output, job, index, "forge");
            });
            row.appendChild(right);
        }
        return row;
    };

    /** A save pressed: to the browser's downloads by the address it is shown by,
     *  or into a folder by the server (mc_plus_jobs.save_output); said on the
     *  button, and in amber on the line when it could not be. */
    Cards.prototype.save = function (node, output, job, index, to) {
        if (!node || node.disabled) return Promise.resolve(false);
        const label = to === "forge" ? SAVE_LABEL : (to === "folder" ? FOLDER_LABEL : DOWNLOAD_LABEL);
        const said = (words) => {
            node.textContent = words;
            if (node.hasAttribute("data-glyph")) node.setAttribute("data-glyph", "\u2713");
            node.disabled = true;
            window.setTimeout(() => {
                node.textContent = label;
                if (node.hasAttribute("data-glyph")) node.setAttribute("data-glyph", label.split(" ")[0]);
                node.disabled = false;
            }, SAVED_MS);
        };
        if (to === "download") {
            const frame = node.closest(".job-frame");
            const media = frame && frame.querySelector("img, video");
            const kind = output.kind === "video" ? String(output.type || "mp4").replace(/[^a-z0-9]/gi, "") || "mp4"
                : "png";
            const macro = String(job.macro || "macro").replace(/[^a-z0-9._-]/gi, "") || "macro";
            const name = macro + "-" + job.id + "-" + index + "." + kind;
            // A tile shows a small copy: what is downloaded is the whole picture.
            const whole = media && wholes.get(media);
            if (whole) {
                node.disabled = true;
                return Promise.resolve().then(whole).then((href) => {
                    node.disabled = false;
                    download(node.ownerDocument, href, name);
                    said("\u2713 Downloading");
                    return true;
                }, (error) => {
                    node.disabled = false;
                    this.tell(failure(error, "It could not be downloaded."), "warn");
                    return false;
                });
            }
            const href = media && (media.currentSrc || media.getAttribute("src"));
            if (!href) {
                this.tell("It has not loaded yet, so there is nothing to download.", "warn");
                return Promise.resolve(false);
            }
            download(node.ownerDocument, href, name);
            said("\u2713 Downloading");
            return Promise.resolve(true);
        }
        node.disabled = true;
        return api("/output/" + encodeURIComponent(job.id) + "/" + index + "/save", {json: {to}}).then(() => {
            said("\u2713 Saved");
            return true;
        }).catch((error) => {
            node.disabled = false;
            if (node.textContent !== label) node.textContent = label;
            this.tell(failure(error, "It could not be saved."), "warn");
            return false;
        });
    };

    /** A Forge run's progress, painted into its card in place -- and a WanGP video's, or
     *  a re-rolled prompt's reading, from the job's own `progress`. Only how far: never
     *  Forge's live preview, which a tile showed while its picture was made, until
     *  2026-12-21 ("the media should all be empty until real content arrives"). For an
     *  edit its early steps look like the picture it starts from: a tile seemed to show
     *  a picture that was not being made. A tile stays its waiting frame until its own
     *  picture is there (`fillTile`). */
    Cards.prototype.paintLive = function (id) {
        // Its tiles' bars, whichever run the card shows.
        this.paintTiles(id);
        const entry = this.drawnCards.get(id);
        if (entry) this.paintCard(entry, id);
    };

    /** A card's meter and its words for how far its run has got. */
    Cards.prototype.paintCard = function (entry, run) {
        const card = entry.node;
        const id = run || entry.id;
        const live = this.live.get(id);
        const job = this.jobs.get(id);
        if (job && job.progress && !isOver(job)) {
            this.paintProgress(card, job);
            return;
        }
        const running = !!job && job.state === "running";
        const meter = card.querySelector(".job-meter");
        if (!live || !running) {
            if (meter) meter.hidden = true;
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
    };

    /** A job's own progress in its card: the bar filled to its share -- or moving, while
     *  only the time is known -- and the line that says how far. */
    Cards.prototype.paintProgress = function (card, job) {
        const progress = job.progress || {};
        const meter = card.querySelector(".job-meter");
        if (meter) {
            const known = typeof progress.fraction === "number";
            meter.hidden = false;
            meter.classList.toggle("waiting", !known);
            const width = known ? Math.round(Math.min(Math.max(progress.fraction, 0), 1) * 1000) / 10 + "%" : "";
            if (meter.firstChild.style.width !== width) meter.firstChild.style.width = width;
        }
        const state = card.querySelector(".job-state");
        const text = progressWords(job);
        if (state && text && state.textContent !== text) state.textContent = text;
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
        // Again and Re-roll run in the thread whose card was pressed: a branch shows the
        // cards of the replies it copied, and what they make again is the branch's.
        if ((action === "again" || action === "reroll") && this.view && this.view.selection
            && this.view.selection.thread) body.thread = String(this.view.selection.thread);
        const acts = card ? Array.prototype.slice.call(card.querySelectorAll("[data-job-act]")) : [];
        acts.forEach((node) => { node.disabled = true; });
        return api("/jobs/" + encodeURIComponent(id) + "/" + action, {json: body}).then((found) => {
            if (action === "run") this.edits.delete(id);
            if (found && found.job) this.mergeJob(found.job);
            if ((action === "again" || action === "reroll") && found && found.job && found.job.id) {
                // The gallery's selection follows the run it makes, at the right end.
                if (entry && entry.call) this.chosen.delete(entry.call);
                const row = entry && this.strips.get(entry.call);
                if (row) row.pressed = true;
                // A run of the same call: shown in its reply's gallery at once, before the
                // reply is read again with it.
                const call = String(found.job.call || job.call || id);
                const added = this.added.get(call) || [];
                if (added.indexOf(found.job.id) === -1) added.push(found.job.id);
                this.added.set(call, added);
            }
            if (action === "again" || action === "reroll" || action === "dismiss") this.afterJob();
            this.paint();
            if ((action === "again" || action === "reroll" || action === "run") && this.view) {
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

    /** Stop all images, or Stop all videos, pressed on a card: every Conversation+ job of
     *  that queue -- waiting, writing its prompt or running, in every thread -- is
     *  cancelled on the server (mc_plus_jobs.stop_lane), and said on the line. `queue` is
     *  "image" or "video". */
    Cards.prototype.stopLane = function (queue, node) {
        const video = queue === "video";
        const word = video ? "video" : "image";
        const acts = this.laneButtons(video ? "video" : "image");
        acts.forEach((one) => { one.disabled = true; });
        if (node) node.disabled = true;
        return api("/lanes/" + word + "/stop", {json: {}}).then((found) => {
            const stopped = Math.max(0, Number(found && found.stopped) || 0);
            this.tell(stopped ? "Stopped " + stopped + " " + word + (stopped === 1 ? "" : "s") + "."
                : "Nothing was waiting in the " + word + " queue.", "info");
            if (this.view) this.busyByKey.set(viewKey(this.view), true);
            this.afterJob();
            return Promise.resolve(this.poll()).then(() => true);
        }).catch((error) => {
            acts.forEach((one) => { one.disabled = false; });
            if (node) node.disabled = false;
            this.tell(failure(error, "The " + word + " queue could not be stopped."), "warn");
            return false;
        });
    };

    /** Every Stop all images, or Stop all videos, this place draws. */
    Cards.prototype.laneButtons = function (queue) {
        const found = [];
        this.drawnCards.forEach((entry) => {
            const card = entry && entry.node;
            if (!card || typeof card.querySelectorAll !== "function") return;
            Array.prototype.forEach.call(card.querySelectorAll("[data-lane=\"" + queue + "\"]"),
                                         (one) => found.push(one));
        });
        return found;
    };

    function cssId(id) {
        return String(id || "").replace(/[^a-zA-Z0-9_-]/g, "");
    }

    /** A Forge job's literals, `{positive, negative}`: "" for a side it has none on. */
    function literalsOf(job) {
        const literals = job && job.literals && typeof job.literals === "object" ? job.literals : {};
        return {positive: String(literals.positive || ""), negative: String(literals.negative || "")};
    }

    function literalSpan(doc, side, text) {
        const span = make(doc, "span", "job-literal job-literal-" + side, text);
        span.title = side === "positive" ? "Its Positive Literal: put in front of the prompt as written"
            : "Its Negative Literal: put after the prompt as written";
        return span;
    }

    /** Under a prompt still to run: what goes round it, or null for nothing. */
    function literalsLine(job, doc) {
        const literals = literalsOf(job);
        if (!literals.positive && !literals.negative) return null;
        const line = make(doc, "div", "job-note job-literals");
        if (literals.positive) {
            line.appendChild(doc.createTextNode("In front: "));
            line.appendChild(literalSpan(doc, "positive", literals.positive));
        }
        if (literals.negative) {
            line.appendChild(doc.createTextNode((literals.positive ? " · " : "") + "After: "));
            line.appendChild(literalSpan(doc, "negative", literals.negative));
        }
        return line;
    }

    /** Whether a job's prompt can be written again: one the model wrote, not a fixed one. */
    function canReroll(job) {
        return !!job && !job.fixed && job.wrote !== "fixed";
    }

    /** A time as a clock: "0:42", "12:05". */
    // A name of its own: this file is one scope, and a function declared twice in it is
    // the later one everywhere -- this was `clock` until 2026-12-11, and the full-screen
    // player's time, `clock` above, had been this one since it came.
    function progressClock(seconds) {
        const whole = Math.max(Math.round(Number(seconds) || 0), 0);
        return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
    }

    /** What a job's progress says on its card: a re-roll's own line while its prompt is
     *  written again; WanGP's steps, its status, the share and the time otherwise --
     *  "Step 12 of 30 · Denoising · 40% · 0:42, about 1:03 left". */
    function progressWords(job) {
        const progress = (job && job.progress) || {};
        if (job.state === "writing") return String(job.status || "");
        const parts = [];
        if (progress.steps) parts.push("Step " + progress.step + " of " + progress.steps);
        if (progress.text) parts.push(String(progress.text));
        if (typeof progress.fraction === "number") parts.push(Math.round(progress.fraction * 100) + "%");
        if (typeof progress.elapsed === "number") {
            parts.push(progressClock(progress.elapsed) + (typeof progress.left === "number"
                ? ", about " + progressClock(progress.left) + " left" : ""));
        }
        return parts.length ? parts.join(" \u00b7 ") : String(job.status || "");
    }

    /** LoRAs as a card says them -- those the thread's @forge.lora add to its macro, those
     *  chosen for it there: "realism.safetensors -0.5 · detail.safetensors 0.8", or "". */
    function lorasWords(entries) {
        const added = Array.isArray(entries) ? entries : [];
        return added.filter((one) => one && (one.file || one.name))
            .map((one) => String(one.file || one.name) + " " + weightWords(one.weight))
            .join(" \u00b7 ");
    }

    /** What a card was drawn from: a card is made again when this changes. Its progress,
     *  and the line that goes with it, are painted into the card it has (`paintLive`). A
     *  job's LoRAs from the conversation are set when it is made and never change. */
    function cardKey(job) {
        const literals = literalsOf(job);
        return JSON.stringify([job.state, !!job.starting, job.seq || 0, job.progress ? "" : job.status || "",
                               job.error || "",
                               job.prompt || "", job.note || "", literals.positive, literals.negative,
                               batchWords(job),
                               shownOf(job).map((output) => output.url || "")]);
    }

    /** "1344×768 · 16:9 · seed 2210483 (kept)": the size and the seed a job ran at -- its
     *  first picture's own, else what it set out with -- once it has them; a batch's
     *  seeds as their range. "" before it runs. */
    function specsWords(job) {
        const outputs = (job && job.outputs) || [];
        const first = outputs[0] || {};
        const size = job && job.size && typeof job.size === "object" ? job.size : {};
        const width = Number(first.width) || Number(size.width) || 0;
        const height = Number(first.height) || Number(size.height) || 0;
        const parts = [];
        if (width > 0 && height > 0) {
            parts.push(width + "\u00d7" + height);
            // Its shape as its table names it, where the picture is the size it set out with.
            if (size.shape && Number(size.width) === width && Number(size.height) === height) {
                parts.push(String(size.shape));
            }
        }
        const seeds = outputs.map((output) => output.seed).filter((seed) => typeof seed === "number");
        if (!seeds.length && typeof job.seed === "number") seeds.push(job.seed);
        if (seeds.length) {
            const low = Math.min.apply(null, seeds);
            const high = Math.max.apply(null, seeds);
            parts.push((low === high ? "seed " + low : "seeds " + low + "\u2013" + high)
                       + (job.seed_fixed ? " (fixed)" : ""));
        }
        return parts.join(" \u00b7 ");
    }

    /** How many pictures a job makes, `size × count`, when it is more than one. */
    function batchTotal(job) {
        const batch = job && job.batch;
        if (!batch || typeof batch !== "object") return 1;
        return batchValue(batch.size) * batchValue(batch.count);
    }

    function batchWords(job) {
        return batchTotal(job) > 1
            ? batchValue(job.batch.size) + " \u00d7 " + batchValue(job.batch.count) : "";
    }

    /** "Krea 2 · New picture", "MOSS-Image · Reference to image · ImageStitch": the
     *  macro's words where it is still kept, the kinds' otherwise. */
    function jobLabel(job) {
        if (job.target === UPSCALE_WORD) return "SeedVR2";
        if (job.target === EDIT_WORD) return "Quick edit";
        if (job.target === MASK_WORD) return "SAM2";
        if (job.target === SHEET_WORD) return "Joined pictures";
        const macro = macroNamed(job.macro);
        const family = catalog.families[job.family] || "";
        const kind = (macro && macro.kind_label) || catalog.kinds[job.kind] || "";
        const via = (macro && macro.via) || "";
        return [family, kind, via].filter(Boolean).join(" · ");
    }

    // -- the room's view --------------------------------------------------------------- //

    let PlusClass = null;

    /** The WanGP studio's class, with what Conversation+ adds. Made when first
     *  wanted: this file is loaded before forge_assistant_studio.js. */
    // The RAM disk notice (javascript/mc_ram_disk.js, docs/07 §88): a send, Retry and
    // Continue hold, with the notice open, while the RAM disk is off and that is not
    // acknowledged. The server refuses them then too (RAM_DISK_OFF).
    const RAM_DISK_ACTIONS = ["regenerate", "continue", "resend_from_user"];

    function ramDiskHolds() {
        const notice = window.mcRamDisk;
        return !!(notice && typeof notice.holds === "function" && notice.holds());
    }

    function plusClass() {
        if (PlusClass) return PlusClass;
        const Base = NS.studio && NS.studio.Studio;
        if (typeof Base !== "function") return null;
        const base = Base.prototype;

        function Plus(source) {
            Base.call(this, source);
            // The character's Conversation+ threads -- the room's bank -- as the
            // server last listed them: their ids, `{thread_id, title, ...}` in the
            // service's order, whose they are, and whose are being asked for.
            this.plusThreads = new Set();
            this.plusListed = [];
            this.plusLoaded = "";
            this.plusAsking = "";
            this.plusFailed = 0;
            // A move of the room's own onto another of its threads, on its way, and
            // the last one asked for.
            this.choosing = false;
            this.lastMove = "";
            this.pending = null;
            this.shown = false;
            // The thread last got ready for the next message (`getReady`).
            this.readied = "";
            // The @ list's boxes: the composer's, and the message editor's while one of
            // your messages is being edited (`atRoom`, `editTools`).
            this.atOwn = null;
            this.catalogListener = null;
            // The thread Ask about this was pressed on: `{character, thread, title}`,
            // where Back puts the room (`leaveLearn`).
            this.learnBack = null;
            // The tokens Learn runs the model at, and the model's own, as opening it
            // said: `{own, model}` (mc_plus_learn.context_for).
            this.learnContext = null;
            // Whether the room was on Learn's conversation when last drawn: leaving it,
            // however it is left, closes Learn on the server (`closeLearn`).
            this.wasLearning = false;
            // Stop pressed while the model writes, until it has stopped: `{key, send,
            // timer}`, `send` when what the box holds goes after it (`afterStop`).
            this.stopAsked = null;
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
            // The RAM disk asked after as the room comes on screen (docs/07 §88).
            if (window.mcRamDisk) window.mcRamDisk.opened();
            this.shownEpoch = "";
            this.lastRendered = "";
            this.headKey = "";
            this.draftKey = null;
            this.following = true;
            this.build();
            // A video that starts stops the one that was playing (`onePlays`).
            this.on(root, "play", onePlays, true);
            this.catalogListener = () => {
                if (this.view) this.render(this.view);
            };
            catalog.listeners.add(this.catalogListener);
            this.unsubscribe = store.subscribeState((view) => this.renderSoon(view));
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
            if (this.room && typeof this.room.closest === "function") {
                const studio = this.room.closest("#mc-llm-studio");
                if (studio && studio.hasAttribute(FULL_ATTRIBUTE)) studio.removeAttribute(FULL_ATTRIBUTE);
            }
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
                // The room's own store holds nothing open while the page is away,
                // as the panel's does (`Store.sleep`).
                const store = this.store();
                if (hidden && store && store !== theStore() && typeof store.sleep === "function") store.sleep();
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
            // Back in view: the thread is got ready again at the next drawing.
            if (now) this.readied = "";
            const store = this.store();
            if (store && typeof store.setPlusShown === "function") store.setPlusShown(now);
            const cards = this.plusCards();
            if (!now) {
                if (cards) cards.sleep();
                return;
            }
            // The room's own store starts the first time the room shows, and
            // wakes with it after the page was away; then, one look.
            try {
                let asked = null;
                if (store && typeof store.start === "function" && !store.ready) asked = store.start();
                else if (store && store.asleep && typeof store.wake === "function") asked = store.wake();
                else if (store && typeof store.look === "function") asked = store.look();
                if (asked && typeof asked.catch === "function") asked.catch(() => null);
            } catch (error) { /* the next reply brings it */ }
            loadCatalog(false).catch(() => null);
            this.loadPlusThreads(true);
            if (cards) cards.wake();
        };

        /** The cards' word for on screen: the room's own. */
        Plus.prototype.cardsShown = function () {
            return !!this.shown;
        };

        /** A message sent from the room turns its thread into a Conversation+
         *  thread, unless its switch was turned off by hand (mc_plus.adopt) -- but
         *  never Learn's conversation, which is no thread of the bank. */
        Plus.prototype.submitExtra = function () {
            return this.inLearn() ? undefined : {payload: {plus: true}};
        };

        // -- Learn's conversation (2026-12-12: "The learn chat should be in the character
        //    from the conversation that is currently set"; docs/28 §43): the character
        //    the room is talking to, asked how Conversation+ works. It answers from the
        //    detailed guide (mc_plus_learn), in a conversation of its own that no list
        //    shows; Back puts the room on the thread it came from. ------------------- //

        /** Whether the room is on Learn's conversation. */
        Plus.prototype.inLearn = function (view) {
            const shown = view || this.view;
            return !!(shown && shown.selection && String(shown.selection.thread || "") === LEARN_ID);
        };

        /** In Learn's conversation a word is a word: no @ list of the conversation's
         *  pictures opens (mc_media.js's `quiet`). Nor in a message with @lora.compare or
         *  @bbox, whose list is what can be compared, or has boxes. */
        Plus.prototype.quietMedia = function () {
            return this.inLearn() || this.comparing();
        };

        /** Whether the message being written asks for a LoRA compare: its @ list is then
         *  what can be compared, and the conversation's own list of pictures stays shut. */
        Plus.prototype.comparing = function (box) {
            const compare = loraCompare();
            const input = box ? box.input : this.nodes && this.nodes.input;
            const editor = boxEditor();
            return !!(input && ((compare && compare.comparing(input.value))
                || (editor && editor.opening(input.value))));
        };

        /** Ask about this: the character's Learn conversation, made on the server when
         *  it has none, and the room on it; the thread it was on kept for Back. */
        Plus.prototype.enterLearn = function () {
            const store = this.store();
            const view = this.view || (store && typeof store.snapshot === "function" ? store.snapshot() : null);
            const selection = (view && view.selection) || {};
            const character = String(selection.character || "");
            if (!store || !character) {
                this.tell("Choose who you are talking to in LLM Studio's Conversation first.", "warn");
                return Promise.resolve(false);
            }
            if (this.inLearn(view)) return Promise.resolve(true);
            const thread = String(selection.thread || "");
            const about = view.conversation && view.conversation.conversation;
            const listed = this.bankOf(view).filter((found) => String(found.thread_id || "") === thread)[0];
            const title = String((listed && listed.title)
                || (about && String(about.thread_id || "") === thread && about.title) || "");
            this.tell("Opening Learn with " + character + "…", "info");
            return api("/learn", {json: {character}}).then((found) => {
                this.learnBack = {character, thread, title};
                this.learnContext = {own: Number((found && found.context) || 0),
                                     model: Number((found && found.model_context) || 0)};
                // The store's selection is Learn's as select is asked, so the bank
                // leaves it alone from the first redraw (`keepToBank`).
                return Promise.resolve(store.select(character, String((found && found.thread_id) || LEARN_ID)))
                    .catch(() => null).then(() => {
                        this.tell("Ask " + character + " anything about Conversation+.", "info");
                        if (this.nodes.input) {
                            try {
                                this.nodes.input.focus({preventScroll: true});
                            } catch (error) { /* fine */ }
                        }
                        return true;
                    });
            }).catch((error) => {
                this.tell(failure(error, "Learn's conversation could not be opened."), "warn");
                return false;
            });
        };

        /** Back: the thread Ask about this was pressed on, or -- after a reload -- the
         *  one the room keeps for the character (`keepToBank`). Another character
         *  takes the room off Learn's conversation by itself (the store's `moveFor`),
         *  so the thread kept is always this character's. */
        Plus.prototype.leaveLearn = function () {
            const store = this.store();
            const view = this.view;
            const character = String((view && view.selection && view.selection.character) || "");
            const back = this.learnBack;
            this.learnBack = null;
            if (!store || !character) return Promise.resolve(false);
            return Promise.resolve(store.select(character, back ? back.thread : "")).catch(() => null)
                .then(() => true);
        };

        /** Learn's conversation was left -- Back, another thread or character, the page
         *  put away: the model's start of its own for it is stopped on the server, and
         *  nothing of it is kept; its thread stays (mc_plus_learn.close). Sent as the page
         *  goes too (`keepalive`), and nothing waits for its answer. */
        Plus.prototype.closeLearn = function () {
            return api("/learn/close", {json: {}, keepalive: true}).catch(() => null);
        };

        /** Start over: every message of Learn's conversation deleted, on a second press,
         *  against the revision on screen. The conversation itself is never deleted. */
        Plus.prototype.startOver = function (node) {
            const view = this.view;
            const messages = (view && view.conversation && view.conversation.messages) || [];
            if (!this.inLearn(view) || !messages.length) return Promise.resolve(false);
            if (node && node.getAttribute("data-armed") !== "1") {
                node.setAttribute("data-armed", "1");
                node.textContent = "Start over? Press again";
                window.setTimeout(() => {
                    if (node.getAttribute("data-armed") !== "1") return;
                    node.removeAttribute("data-armed");
                    node.textContent = START_OVER;
                }, 3000);
                return Promise.resolve(false);
            }
            if (node) {
                node.removeAttribute("data-armed");
                node.textContent = START_OVER;
            }
            const first = this.rowAt(messages[0].index) || messages[0];
            const envelope = this.envelopeFor("delete_from", first, {confirm_count: messages.length});
            const store = this.store();
            if (!envelope || !store) return Promise.resolve(false);
            this.opened = -1;
            return Promise.resolve(store.send(envelope)).then((outcome) => {
                if (!outcome || !outcome.ok) {
                    this.tell((outcome && outcome.error && outcome.error.message) || "That could not be done.",
                              "warn");
                    return false;
                }
                this.tell("Started over.", "info");
                return true;
            }).catch((error) => {
                this.tell(failure(error, "That could not be done."), "warn");
                return false;
            });
        };

        /** The room as Learn's conversation draws it: the Learn bar for Ask first's, no
         *  thread list or New thread, words alone. */
        Plus.prototype.renderLearn = function (view) {
            const nodes = this.nodes;
            const learning = this.inLearn(view);
            if (this.wasLearning && !learning) this.closeLearn();
            this.wasLearning = learning;
            const character = String((view.selection && view.selection.character) || "");
            nodes.shell.classList.toggle("learning", learning);
            nodes.learnbar.hidden = !learning;
            nodes.plusbar.hidden = learning;
            if (learning) {
                nodes.banner.hidden = true;
            }
            nodes.manage.hidden = learning;
            nodes.fresh.hidden = learning;
            nodes.clip.hidden = learning;
            const placeholder = learning ? "Ask " + (character || "them") + " about Conversation+…" : PLACEHOLDER;
            if (nodes.input.placeholder !== placeholder) nodes.input.placeholder = placeholder;
            if (!learning) return;
            const back = this.learnBack;
            const label = "\u2039 Back to " + (back && back.title ? back.title : "your thread");
            if (nodes.learnBack.textContent !== label) nodes.learnBack.textContent = label;
            const sizes = this.learnContext || {};
            const said = character + " answers from Conversation+'s detailed guide. Nothing is made here."
                + (sizes.own ? " Learn runs the model at " + Number(sizes.own).toLocaleString("en-US")
                   + " tokens" + (sizes.model ? "; your threads keep "
                                  + Number(sizes.model).toLocaleString("en-US") : "") + "." : "");
            if (nodes.learnText.textContent !== said) nodes.learnText.textContent = said;
            const busy = !!(view.operation && !view.operation.terminal);
            const messages = (view.conversation && view.conversation.messages) || [];
            nodes.learnStart.disabled = busy || !messages.length;
        };

        /** A message from Learn's conversation is words: `@name.update` is a question
         *  about it there, never a save of the macro (`NS.onlyUpdates`). */
        Plus.prototype.send = function (view) {
            // Learn's conversation too: every conversation holds while the RAM disk is off
            // and that is not acknowledged (javascript/mc_ram_disk.js, docs/07 §88).
            if (ramDiskHolds()) return Promise.resolve(false);
            if (this.inLearn(view)) return this.sendWords(view);
            // What it uses is the @ history's next answer.
            atHistory.at = 0;
            return base.send.call(this, view);
        };

        /** A picture or a video pasted into Learn's box is not taken: its words are. */
        Plus.prototype.paste = function (event) {
            if (!this.inLearn()) return base.paste.call(this, event);
            const shell = NS.shell;
            if (!shell || typeof shell.pastedFiles !== "function") return undefined;
            const files = shell.pastedFiles(event, this.nodes.input);
            if (files.length) this.tell(LEARN_WORDS_ONLY, "warn");
            return undefined;
        };

        // -- the breaker on Send (2026-12-12: "Sometimes it's possible to throw the LLM
        //    into an infinite loop, so I need the ability to pull the breaker ... for LLM
        //    covering the send button. basically stop and send nothing, or stop and send
        //    something if there is text inside of the user input field") ------------- //

        /** The cards, told to say when they are drawn: what the Send button says follows
         *  a prompt being written for one of them. */
        Plus.prototype.plusCards = function () {
            const made = !this.cards;
            const cards = base.plusCards.call(this);
            if (cards && made) {
                // The room's opening is POST /ready (`getReady`), which goes on with held work.
                cards.owner.readies = true;
                cards.owner.painted = () => {
                    if (!this.view) return;
                    this.paintSend(this.view);
                    this.afterStop(this.view);
                    this.renderLast(this.view);
                };
            }
            return cards;
        };

        /** The thread's cards whose prompt the model is writing now: a draft refined by
         *  its macro's guide, a prompt re-rolled. */
        Plus.prototype.writingJobs = function (view) {
            const cards = this.cards;
            if (!cards || !view || !cards.view || viewKey(cards.view) !== viewKey(view)) return [];
            return cards.idsOf().filter((id) => {
                const job = cards.jobs.get(id);
                return !!job && job.state === "writing";
            });
        };

        /** Whether the model is writing for this thread: its reply -- the check and the
         *  description after it are the reply's -- or a card's prompt. */
        Plus.prototype.modelBusy = function (view) {
            if (view && view.operation && !view.operation.terminal) return true;
            return this.writingJobs(view).length > 0;
        };

        /** Whether the box holds something to send: words, or a picture attached. */
        Plus.prototype.carries = function (view) {
            const typed = String((this.nodes.input && this.nodes.input.value) || "").trim();
            return !!typed || attachedTo((view && view.draft) || {}).length > 0;
        };

        /** While the model writes, Send is the breaker: Stop, or Stop & send while the box
         *  holds something; Stopping… once pressed, until the model has stopped. */
        Plus.prototype.paintSend = function (view) {
            base.paintSend.call(this, view);
            const send = this.nodes.send;
            if (!send || !view || !this.modelBusy(view)) return;
            const asked = this.stopAsked && this.stopAsked.key === viewKey(view) ? this.stopAsked : null;
            let label = "Stop";
            let title = "Stop the model: the reply it is writing, and any prompt it is writing for a card";
            if (asked) {
                label = "Stopping…";
                title = asked.send ? "Your message goes as soon as the model has stopped"
                    : "Waiting for the model to stop";
            } else if (this.carries(view)) {
                label = "Stop & send";
                title = "Stop the model, then send what is in the box";
            }
            if (send.textContent !== label) send.textContent = label;
            send.setAttribute("data-stop", "1");
            send.title = title;
            send.disabled = !!this.sending || !!asked;
        };

        /** Send pressed: sent; or, while the model writes, the model stopped -- the reply,
         *  and every card's prompt being written -- and what the box holds sent once it
         *  has (`afterStop`). */
        Plus.prototype.pressSend = function () {
            const store = this.store();
            const view = store ? store.snapshot() : null;
            if (!view) return;
            if (!this.modelBusy(view)) {
                this.send(view);
                return;
            }
            if (this.stopAsked && this.stopAsked.key === viewKey(view)) return;
            const asked = {key: viewKey(view), send: this.carries(view), timer: 0};
            this.stopAsked = asked;
            if (view.operation && !view.operation.terminal) base.stop.call(this, view);
            const cards = this.cards;
            this.writingJobs(view).forEach((id) => cards.act(id, "cancel"));
            asked.timer = window.setTimeout(() => this.stopTimedOut(asked), STOP_SEND_MS);
            this.paintSend(view);
        };

        /** The model has stopped -- or the room is on another thread: Stop's wait is over,
         *  and Stop & send's message goes, on the thread it was typed in. */
        Plus.prototype.afterStop = function (view) {
            const asked = this.stopAsked;
            if (!asked || !view) return;
            if (asked.key !== viewKey(view)) {
                this.endStop(asked);
                return;
            }
            if (this.modelBusy(view)) return;
            this.endStop(asked);
            this.paintSend(view);
            if (!asked.send) return;
            window.setTimeout(() => {
                const store = this.store();
                const now = store ? store.snapshot() : null;
                if (!now || viewKey(now) !== asked.key || this.modelBusy(now)) return;
                if (!this.canSend(now)) {
                    this.tell("The model stopped. Your message is still in the box: press Send when it is "
                        + "ready.", "info");
                    return;
                }
                this.send(now);
            }, 0);
        };

        Plus.prototype.endStop = function (asked) {
            if (asked.timer) window.clearTimeout(asked.timer);
            if (this.stopAsked === asked) this.stopAsked = null;
        };

        /** The model did not stop in time: the button is Stop again, and a message waiting
         *  to go stays in its box. */
        Plus.prototype.stopTimedOut = function (asked) {
            if (this.stopAsked !== asked) return;
            this.stopAsked = null;
            this.tell(asked.send ? "The model has not stopped yet, so your message is still in the box. "
                + "Press Stop & send again." : "The model has not stopped yet. Press Stop again.", "warn");
            if (this.view) this.paintSend(this.view);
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
            // Learn: Conversation+ in plain words, beside New thread (2026-12-10: "a FAQ/
            // tutorial/wiki type section for Conversation Plus ... a button somewhere that
            // says learn ... exactly where we have the same section as that new thread
            // button").
            const learn = button(doc, "new learn", "Learn", "How Conversation+ works, in short: "
                + "every part of it, and answers to common questions");
            // Gallery: every picture and video of the character's Conversation+ threads, a
            // group a thread (2026-12-11: "a media gallery view for all the media grouped
            // by its thread. Gallery could be a button right next to new thread and
            // macros").
            const gallery = button(doc, "new gallery", "Gallery", "Every picture and video of your "
                + "Conversation+ threads, a thread at a time");
            // The bar's thread switcher: the name of the thread the room is on, whose press
            // opens the room's threads on the pop-over -- find, open, star, rename and delete
            // them, each with its pictures (2026-12-11: "I also need the ability to manage
            // conversation+ threads in the conversation+ view"). It stands where the head's
            // own list was, which a browser draws as names alone (2026-12-29: "It's a list
            // without any media and no options, just the ability to select"). That list stays
            // out of sight: the head still keeps the thread in it (`renderHead`).
            const manage = button(doc, "manage-threads", undefined, "");
            manage.setAttribute("aria-haspopup", "dialog");
            const threadName = make(doc, "span", "thread-name");
            manage.appendChild(threadName);
            const threadMark = make(doc, "span", "thread-more");
            threadMark.setAttribute("aria-hidden", "true");
            manage.appendChild(threadMark);
            nodes.manage = manage;
            nodes.threadName = threadName;
            nodes.threads.hidden = true;
            head.insertBefore(manage, nodes.threads);
            this.on(manage, "click", () => openThreads(this));
            // Settings (the gear): how the character writes in every Conversation+ thread, apart
            // from LLM Studio's Conversation, and the size of the pictures (2026-12-12:
            // "a very lightweight version of the conversation button ... Just the simple
            // stuff like top K and temperature and response token length").
            // A gear: the head keeps one line on a phone.
            const settings = button(doc, "new plus-settings", "⚙", "Settings: how the model writes in "
                + "your Conversation+ threads with this character, and how big pictures are");
            settings.setAttribute("aria-label", "Settings");
            nodes.settings = settings;
            this.on(settings, "click", () => openSettings(this));
            // The bar holds what is used most (2026-12-26: "Things i need on top layer? LLM
            // Studio settings, thread switcher, new thread button, batch size / re roll /
            // count, Loras, conversation+ settings"), and ⋯ the rest: BBox and Pin, then
            // everything that opens something (`toggleMore`).
            const more = button(doc, "new more", "\u22ef", MORE_TITLE);
            more.setAttribute("aria-label", "More");
            more.setAttribute("aria-expanded", "false");
            nodes.more = more;
            this.on(more, "click", () => this.toggleMore());
            const menu = make(doc, "div", "more-menu");
            menu.setAttribute("role", "group");
            menu.setAttribute("aria-label", "More");
            menu.hidden = true;
            nodes.moreMenu = menu;
            // Branches: this conversation's, as a tree (2026-12-25), while it has any.
            const branches = button(doc, "new branches", "Branches", "Every branch of this conversation, as a "
                + "tree: see where each one starts, and go to it");
            branches.hidden = true;
            nodes.branches = branches;
            this.on(branches, "click", () => openBranches(this, null));

            // Every thread here is a Conversation+ thread (its bank, docs/28 §19):
            // what is left to switch is BBox and its pin here, and Ask first in Settings.
            const plusbar = make(doc, "div", "plusbar");
            const pinLabel = make(doc, "label", "pin");
            pinLabel.appendChild(make(doc, "span", "", "Pin"));
            const pin = make(doc, "select", "pinned");
            pin.setAttribute("aria-label", "A macro every request in this thread goes to");
            pin.title = "A macro every request in this thread goes to, unless you name another";
            pinLabel.appendChild(pin);
            // How many pictures a Forge macro makes in this thread, as Generate's two
            // sliders say it (2026-12-10: "add batch size and count to this menu as well, i
            // want to be able to get lots more results to choose from quickly ... for forge
            // image only, up to a 10 x 10").
            // Reroll beside them (2026-12-17: "I want to introduce reroll again ... we would
            // have both. let's say I have a retry reply set to 3 and reroll set to 2. I expect
            // to get 3 replies that have 2 rows in them each").
            const batchNode = make(doc, "span", "batch");
            batchNode.title = "Batch size: the pictures each Forge run makes together (more VRAM); a "
                + "WanGP run makes one video. Reroll: how many runs each call of a reply makes, each "
                + "after the first with its prompt written again. Count: how many replies to each "
                + "message of yours, each written fresh; swipe a reply to see the others.";
            batchNode.appendChild(make(doc, "span", "", "Batch"));
            const batchSize = batchSelect(doc, "Batch size: pictures made together (a WanGP macro "
                + "makes one video a run)");
            const batchReroll = batchSelect(doc, "Reroll: runs of each call of a reply, each after "
                + "the first with its prompt written again and a new seed");
            const batchCount = batchSelect(doc, "Count: replies to each message of yours, each "
                + "written fresh from your message, with calls of its own");
            batchNode.appendChild(batchSize);
            batchNode.appendChild(make(doc, "span", "batch-times", "\u00d7"));
            batchNode.appendChild(make(doc, "span", "batch-word", "Reroll"));
            batchNode.appendChild(batchReroll);
            batchNode.appendChild(make(doc, "span", "batch-times", "\u00d7"));
            batchNode.appendChild(make(doc, "span", "batch-word", "Count"));
            batchNode.appendChild(batchCount);
            // BBox: a Krea 2 or MOSS-Image macro is called with a layout, a box for each
            // thing that matters, and a wildcard's .before and .after draw one line a roll
            // (2026-12-11: "when BBOX is on, its just one wildcard selection as input").
            const bbox = switchNode(doc, "BBox", "Krea 2 and MOSS-Image macros are called with a "
                + "layout: where each thing goes, in boxes. A @wildcard's .before or .after draws one "
                + "line for every picture of a run");
            plusbar.appendChild(batchNode);
            // LoRAs: how many the macro in use runs with here -- the pin, else the Forge macro
            // that ran last -- and the Lora Viewer on them (2026-12-22).
            const loras = button(doc, "bar-loras");
            loras.hidden = true;
            if (loraCompare()) loras.appendChild(loraCompare().icon(doc, "sliders", 16));
            loras.appendChild(make(doc, "span", "loras-word", "LoRAs "));
            const lorasText = make(doc, "span", "loras-count");
            loras.appendChild(lorasText);
            this.on(loras, "click", () => {
                const found = this.view && this.plusOf(this.view).loras;
                const cards = this.plusCards();
                if (found && cards) cards.openLoras(found.macro_id, "", loras);
            });
            plusbar.appendChild(loras);

            const banner = make(doc, "div", "banner");
            banner.hidden = true;
            const bannerText = make(doc, "span", "banner-text");
            const freshPlus = button(doc, "banner-act", "New thread");
            const openMacros = button(doc, "banner-act", "Macros…");
            const bannerLearn = button(doc, "banner-act", "Learn", "How Conversation+ works, in short");
            banner.appendChild(bannerText);
            banner.appendChild(freshPlus);
            banner.appendChild(openMacros);
            banner.appendChild(bannerLearn);

            // Learn's conversation: what it is, Back to the thread Ask about this was
            // pressed on, and Start over (`renderLearn`).
            const learnbar = make(doc, "div", "learnbar");
            learnbar.hidden = true;
            learnbar.appendChild(make(doc, "span", "learn-badge", "Learn"));
            const learnText = make(doc, "span", "learn-text");
            learnbar.appendChild(learnText);
            const learnBack = button(doc, "learn-act learn-back", "\u2039 Back to your thread",
                                     "Back to the thread you asked from");
            const learnStart = button(doc, "learn-act learn-start", START_OVER,
                                      "Delete every message of this conversation and ask afresh");
            learnbar.appendChild(learnBack);
            learnbar.appendChild(learnStart);

            // The newest picture or video this thread made, in one line under the bar
            // (2026-12-12: "a last media resolution printed ... like an extra row in the top
            // bar"): its size, shape and seed, and the macro that made it (`renderLast`).
            const lastrow = make(doc, "div", "lastrow");
            lastrow.hidden = true;
            const lastText = make(doc, "span", "last-text");
            lastrow.appendChild(lastText);

            head.parentNode.insertBefore(lastrow, head.nextSibling);
            head.parentNode.insertBefore(banner, lastrow.nextSibling);
            head.parentNode.insertBefore(learnbar, banner.nextSibling);

            // The room's top bar (2026-12-15: "We dont really need the conversation+
            // controls to always be there ... a top bar that only shows up when you drag /
            // scroll down on the view ... we should be able to combine the header in general,
            // with the LLM studio settings"): the head and the switches, over the top of the
            // conversation, shown as the reader scrolls back and put away at its end
            // (`wireBar`). It carries LLM Studio's own ☰ and model chip, whose bar the room
            // hides while it shows (`markFull`). The Last line goes by the status line, which
            // is always in view ("i still need the status bar for the conversation").
            const llmMenu = button(doc, "llm llm-menu", "\u2630", "LLM Studio's workspaces");
            llmMenu.setAttribute("aria-label", "LLM Studio's workspaces");
            head.insertBefore(llmMenu, head.firstChild);
            const llmChip = button(doc, "llm llm-chip", "", "The model: switch, load or unload it");
            llmChip.hidden = true;
            // New thread is a + where the bar is narrow (ROOM_STYLE).
            nodes.fresh.textContent = "";
            nodes.fresh.classList.add("fresh");
            nodes.fresh.setAttribute("aria-label", "New thread");
            nodes.fresh.appendChild(make(doc, "span", "fresh-word", "New thread"));
            head.appendChild(plusbar);
            head.appendChild(settings);
            head.appendChild(more);
            // ⋯: whose threads these are, the thread's two switches, what opens, the model.
            menu.appendChild(nodes.who);
            const choices = make(doc, "div", "more-set");
            choices.appendChild(bbox.node);
            choices.appendChild(pinLabel);
            menu.appendChild(choices);
            [branches, gallery, macros, learn, llmChip].forEach((one) => menu.appendChild(one));
            const topbar = make(doc, "div", "topbar");
            topbar.setAttribute("data-mc-llm-bar", "");
            topbar.setAttribute("data-open", "1");
            topbar.appendChild(head);
            topbar.appendChild(menu);
            nodes.stage.insertBefore(topbar, nodes.transcript);
            nodes.shell.insertBefore(lastrow, nodes.status);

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
            // Several pictures at once go with one message (`pickFiles`).
            file.multiple = true;
            file.hidden = true;
            composer.insertBefore(clip, nodes.input);
            // Aa after the paperclip: the room's own two text sizes (2026-12-11: "text
            // resize sliders (conversation text and input text)"), as the panel's Aa is
            // in its composer's row. The sizes this browser keeps are on the room from
            // the start (`applyTextSizes`).
            this.textSizes = null;
            const textSize = button(doc, "text-size", "Aa", "Text size");
            textSize.setAttribute("aria-label", "Text size");
            textSize.setAttribute("aria-expanded", "false");
            composer.insertBefore(textSize, nodes.input);
            nodes.textSize = textSize;
            this.on(textSize, "click", () => this.toggleTextSizes());
            this.applyTextSizes();
            composer.appendChild(file);
            nodes.input.placeholder = PLACEHOLDER;
            // The strip: every picture and video of the thread's family, by your message,
            // over the composer and under Jump to latest, where a thumb can flick it
            // (2026-12-17: "above the composer below the 'jump to latest' lol. Near my
            // thumb, so i can flick scroll"). Its toggle is in the composer's row, and
            // this browser keeps whether it shows.
            const strip = make(doc, "div", "strip");
            strip.setAttribute("role", "list");
            strip.setAttribute("aria-label", "This conversation's pictures and videos");
            strip.hidden = true;
            // Before the Last line, which stays by the status line.
            nodes.shell.insertBefore(strip, lastrow.parentNode === nodes.shell ? lastrow : nodes.status);
            const stripToggle = button(doc, "strip-toggle", undefined, "Show or hide this conversation's pictures and videos");
            stripToggle.appendChild(stripIcon(doc));
            stripToggle.setAttribute("aria-expanded", "false");
            stripToggle.setAttribute("aria-label", "Pictures and videos");
            composer.insertBefore(stripToggle, nodes.input);
            nodes.strip = strip;
            nodes.stripToggle = stripToggle;
            this.on(stripToggle, "click", () => this.toggleStrip());

            Object.assign(nodes, {head, gallery, macros, learn, plusbar, lastrow, lastText,
                                  topbar, llmMenu, llmChip,
                                  bbox: bbox.input, bboxNode: bbox.node, pin, loras, lorasText, batchNode, batchSize, batchReroll, batchCount, banner, bannerText, freshPlus,
                                  openMacros, bannerLearn, list, composer, clip, file,
                                  learnbar, learnText, learnBack, learnStart});
            this.wirePlus();
        };

        // -- the top bar ------------------------------------------------------------ //

        /** The top bar shows when the reader pulls the conversation back and holds it
         *  for a second -- a finger dragged down and kept on the glass -- when they keep
         *  scrolling for a second, back or forward -- a wheel, the scroll bar, a key held
         *  -- or at once for a key that goes back (Page Up, Home, ↑). A new scroll forward
         *  of theirs puts it away, and so does its end, unless the bar was asked for at
         *  the end; it stays while the conversation has nothing to scroll, or while
         *  something in it has the keyboard (2026-12-17: "Drag down makes it appear, drag
         *  up make is hide ... only appear when i drag down and hold for 1 second";
         *  2026-12-21: "lets also add scrolling down for one second"). */
        Plus.prototype.wireBar = function () {
            const nodes = this.nodes;
            const transcript = nodes.transcript;
            this.barTop = transcript.scrollTop;
            this.barPull = null;
            this.barRun = null;
            this.barAtEnd = false;
            this.on(transcript, "scroll", () => this.barScrolled());
            this.on(transcript, "touchstart", (event) => this.barTouch(event, true), {passive: true});
            this.on(transcript, "touchmove", (event) => this.barTouch(event, false), {passive: true});
            this.on(transcript, "touchend", () => this.barLetGo(), {passive: true});
            this.on(transcript, "touchcancel", () => this.barLetGo(), {passive: true});
            this.on(transcript, "wheel", (event) => this.barWheel(event), {passive: true});
            this.on(transcript, "keydown", (event) => this.barKey(event));
            this.on(nodes.topbar, "focusout", () => {
                const win = (this.doc && this.doc.defaultView) || window;
                win.setTimeout(() => this.syncBar(), 0);
            });
            this.on(nodes.llmMenu, "click", () => pressLlm("mc-llm-menu"));
            this.on(nodes.llmChip, "click", () => pressLlm("mc-llm-runtime"));
            const win = (this.doc && this.doc.defaultView) || window;
            const Watch = win.ResizeObserver || window.ResizeObserver;
            if (typeof Watch === "function") {
                // How tall the bar is, for the room the conversation keeps above its first
                // message; and the bar is never what is resized, so no loop.
                const tall = new Watch(() => this.measureBar());
                tall.observe(nodes.topbar);
                this.observers.push(tall);
                // The room itself: drawn or not -- LLM Studio's own bar comes and goes.
                const room = new Watch(() => this.markFull());
                room.observe(this.room);
                this.observers.push(room);
            }
            this.measureBar();
            this.markFull();
        };

        Plus.prototype.measureBar = function () {
            const nodes = this.nodes;
            if (!nodes.topbar || !nodes.stage) return;
            const wanted = Math.round(nodes.topbar.offsetHeight || 0) + "px";
            if (nodes.stage.style.getPropertyValue("--topbar-h") !== wanted) {
                nodes.stage.style.setProperty("--topbar-h", wanted);
            }
        };

        Plus.prototype.barOpen = function () {
            const topbar = this.nodes && this.nodes.topbar;
            return !!topbar && topbar.getAttribute("data-open") === "1";
        };

        Plus.prototype.showBar = function (shown) {
            const topbar = this.nodes && this.nodes.topbar;
            if (!topbar) return;
            const wanted = shown ? "1" : "0";
            if (topbar.getAttribute("data-open") !== wanted) topbar.setAttribute("data-open", wanted);
            if (shown) this.copyChip();
            else {
                this.barAtEnd = false;
                this.toggleMore(false);
            }
        };

        /** ⋯ and what it holds, under the bar's end: shown, or put away -- by a press on ⋯
         *  again, anywhere outside it, Escape, or one of its buttons, which open something. */
        Plus.prototype.toggleMore = function (open) {
            const nodes = this.nodes;
            if (!nodes || !nodes.moreMenu) return;
            const wanted = open === undefined ? nodes.moreMenu.hidden : !!open;
            if (nodes.moreMenu.hidden === !wanted) return;
            if (wanted) {
                // The stage clips it: no taller than what is under the bar.
                const room = (nodes.stage.clientHeight || 0) - (nodes.topbar.offsetHeight || 0) - 8;
                nodes.moreMenu.style.maxHeight = Math.max(120, room) + "px";
                this.copyChip();
            }
            nodes.moreMenu.hidden = !wanted;
            nodes.more.setAttribute("aria-expanded", String(wanted));
            if (!wanted) this.syncBar();
        };

        Plus.prototype.wireMore = function () {
            const nodes = this.nodes;
            const within = (event) => {
                const path = typeof event.composedPath === "function" ? event.composedPath() : [];
                return path.indexOf(nodes.moreMenu) >= 0 || path.indexOf(nodes.more) >= 0;
            };
            this.on(this.doc, "pointerdown", (event) => {
                if (!nodes.moreMenu.hidden && !within(event)) this.toggleMore(false);
            }, true);
            this.on(nodes.shell, "keydown", (event) => {
                if (event.key !== "Escape" || nodes.moreMenu.hidden) return;
                event.preventDefault();
                event.stopPropagation();
                this.toggleMore(false);
                nodes.more.focus();
            });
            this.on(nodes.moreMenu, "click", (event) => {
                if (event.target && typeof event.target.closest === "function" && event.target.closest("button")) {
                    this.toggleMore(false);
                }
            });
        };

        /** Shown because the reader asked: at the conversation's end, the end keeps it
         *  until they scroll forward again (`barScrolled`). */
        Plus.prototype.askBar = function () {
            this.barAtEnd = this.contentToEnd() <= BAR_SLACK_PX;
            this.showBar(true);
        };

        /** Whether the bar must stay: nothing to scroll, or the keyboard in it. */
        Plus.prototype.barNeeded = function () {
            const nodes = this.nodes;
            const transcript = nodes.transcript;
            if (!transcript || transcript.scrollHeight - transcript.clientHeight <= BAR_SLACK_PX) return true;
            if (nodes.moreMenu && !nodes.moreMenu.hidden) return true;
            const active = this.root && this.root.activeElement;
            return !!(active && nodes.topbar.contains(active));
        };

        Plus.prototype.syncBar = function () {
            if (!this.nodes || !this.nodes.transcript) return;
            if (this.barNeeded()) this.showBar(true);
            else if (this.contentToEnd() <= BAR_SLACK_PX && !this.barAtEnd) this.showBar(false);
        };

        /** A finger on the conversation: dragged down past ``BAR_DRAG_PX`` and still down
         *  ``BAR_HOLD_MS`` later shows the bar; dragged back up puts it away. Measured on
         *  the finger, so a pull at the very top, which scrolls nothing, counts too. */
        Plus.prototype.barTouch = function (event, first) {
            const touch = event && event.touches && event.touches[0];
            if (!touch) return;
            const y = touch.clientY;
            if (first || !this.barPull) {
                this.barLetGo();
                this.barPull = {from: y, peak: y, timer: 0};
                return;
            }
            const pull = this.barPull;
            if (pull.peak - y >= BAR_DRAG_PX) {
                // The finger went up: forward. The scroll it makes puts the bar away
                // (`barScrolled`), and a new pull starts here; at the end, where it
                // scrolls nothing, a bar asked for there goes now.
                if (this.barAtEnd && !this.barNeeded()) this.showBar(false);
                this.barLetGo();
                this.barPull = {from: y, peak: y, timer: 0};
                return;
            }
            if (y > pull.peak) pull.peak = y;
            if (!pull.timer && y - pull.from >= BAR_DRAG_PX) {
                const win = (this.doc && this.doc.defaultView) || window;
                // Let go, or turned back up, first: `barLetGo` clears it.
                pull.timer = win.setTimeout(() => {
                    pull.timer = 0;
                    this.askBar();
                }, BAR_HOLD_MS);
            }
        };

        Plus.prototype.barLetGo = function () {
            const pull = this.barPull;
            this.barPull = null;
            if (pull && pull.timer) {
                const win = (this.doc && this.doc.defaultView) || window;
                win.clearTimeout(pull.timer);
            }
        };

        /** One step of the reader's scrolling, `way` "back" or "forward": a turn of the
         *  wheel, the scroll bar dragged, a key. Steps the same way with no gap longer than
         *  `gap` are one run -- `held`, a key still down, keeps it whatever the gap -- and
         *  a run that has gone on for ``BAR_HOLD_MS`` shows the bar; a new run forward
         *  puts it away as it starts, at the end too, where it scrolls nothing. */
        Plus.prototype.barHeld = function (way, gap, held) {
            const now = Date.now();
            const run = this.barRun;
            if (!run || run.way !== way || (!held && now - run.last > gap)) {
                this.barRun = {way, gap, start: now, last: now};
                if (way === "forward" && !this.barNeeded()) this.showBar(false);
                return;
            }
            run.last = now;
            run.gap = gap;
            if (now - run.start >= BAR_HOLD_MS) this.askBar();
        };

        /** Whether a run of the reader's scrolling is still going: its scrolls are its own,
         *  and only `barHeld` shows or hides the bar for them. */
        Plus.prototype.barHolding = function () {
            const run = this.barRun;
            return !!run && Date.now() - run.last <= run.gap;
        };

        Plus.prototype.barWheel = function (event) {
            if (!event || event.ctrlKey || event.metaKey) return;
            const dx = Number(event.deltaX) || 0;
            const dy = Number(event.deltaY) || 0;
            this.toggleMore(false);
            // Sideways is a gallery row's, never the conversation's.
            if (!dy || Math.abs(dx) > Math.abs(dy)) return;
            this.barHeld(dy < 0 ? "back" : "forward", BAR_WHEEL_GAP_MS);
        };

        Plus.prototype.barKey = function (event) {
            const key = event && event.key;
            if (!key || (event.target && event.target !== this.nodes.transcript)) return;
            const space = key === " " || key === "Spacebar";
            if (key === "PageUp" || key === "Home" || key === "ArrowUp" || (space && event.shiftKey)) {
                this.askBar();
            } else if (BAR_FORWARD_KEYS.indexOf(key) >= 0 || space) {
                if (event.ctrlKey || event.metaKey || event.altKey) return;
                // A key held down repeats: one run for as long as it is down.
                this.barHeld("forward", BAR_WHEEL_GAP_MS, !!event.repeat);
            }
        };

        Plus.prototype.barScrolled = function () {
            const transcript = this.nodes.transcript;
            const top = transcript.scrollTop;
            const forward = top > this.barTop + BAR_SLACK_PX;
            const back = top < this.barTop - BAR_SLACK_PX;
            if (forward || back) this.barTop = top;
            const atEnd = this.contentToEnd() <= BAR_SLACK_PX;
            // Away from the end, a bar asked for there is any other bar.
            if (!atEnd) this.barAtEnd = false;
            // The scroll bar dragged by a mouse is held as a wheel is, either way.
            if ((forward || back) && this.pressing && !this.barPull) {
                this.barHeld(forward ? "forward" : "back", BAR_WHEEL_GAP_MS);
            }
            if (this.barNeeded()) this.showBar(true);
            else if (this.barHolding()) return;
            // At the end, put away -- unless the reader asked for it there, which only
            // their next scroll forward undoes, never the layout keeping them docked as
            // a reply is written.
            else if (atEnd) { if (!this.barAtEnd) this.showBar(false); }
            // Forward by the reader's own hand -- a finger, a fling of theirs, a wheel, a
            // key -- never by the layout keeping their place as pictures come.
            else if (forward && this.readerScrolling()) this.showBar(false);
        };

        /** LLM Studio's own bar is hidden while the room is drawn: the room's top bar has
         *  its ☰ and model chip, and the conversation takes the room from the tab bar to
         *  the bottom of the window (2026-12-15: "I want the conversation thread and the
         *  reply area to be the full view"). */
        Plus.prototype.markFull = function () {
            const room = this.room;
            if (!room) return;
            const studio = typeof room.closest === "function" ? room.closest("#mc-llm-studio") : null;
            if (!studio) return;
            const rects = room.getClientRects ? room.getClientRects() : [];
            const drawn = !!(rects && rects.length && room.offsetHeight > 0);
            const had = studio.hasAttribute(FULL_ATTRIBUTE);
            if (drawn !== had) {
                if (drawn) studio.setAttribute(FULL_ATTRIBUTE, "");
                else studio.removeAttribute(FULL_ATTRIBUTE);
                // It moves the room without a click or a resize: LLM Studio fits it again.
                if (typeof window.mcLlmFit === "function") window.mcLlmFit();
            }
            if (drawn) this.copyChip();
        };

        /** The model chip: LLM Studio's own words, on the room's button. */
        Plus.prototype.copyChip = function () {
            const chip = this.nodes && this.nodes.llmChip;
            if (!chip) return;
            const source = llmButton("mc-llm-runtime");
            const words = source ? String(source.textContent || "").trim() : "";
            if (chip.textContent !== words) chip.textContent = words;
            if (chip.hidden !== !words) chip.hidden = !words;
        };

        Plus.prototype.wirePlus = function () {
            const nodes = this.nodes;
            this.wireBar();
            this.wireMore();
            this.on(nodes.macros, "click", () => openManager());
            this.on(nodes.openMacros, "click", () => openManager());
            this.on(nodes.learn, "click", () => openLearn(this));
            this.on(nodes.gallery, "click", () => openGallery(this));
            this.on(nodes.bannerLearn, "click", () => openLearn(this));
            this.on(nodes.learnBack, "click", () => this.leaveLearn());
            // A page put away on Learn's conversation closes it too.
            this.on(window, "pagehide", () => {
                if (this.inLearn()) this.closeLearn();
            });
            this.on(nodes.learnStart, "click", () => this.startOver(nodes.learnStart));
            this.on(nodes.bbox, "change", () => this.setThread({bbox: nodes.bbox.checked}));
            this.on(nodes.pin, "change", () => this.setThread({pin: nodes.pin.value}));
            this.on(nodes.batchSize, "change", () => this.setThread({batch_size: Number(nodes.batchSize.value)}));
            this.on(nodes.batchReroll, "change", () => this.setThread({reroll: Number(nodes.batchReroll.value)}));
            this.on(nodes.batchCount, "change", () => this.setThread({batch_count: Number(nodes.batchCount.value)}));
            this.on(nodes.freshPlus, "click", () => this.newThread());
            this.on(nodes.clip, "click", () => {
                nodes.file.value = "";
                nodes.file.click();
            });
            this.on(nodes.file, "change", () => {
                const picked = Array.prototype.slice.call(nodes.file.files || []);
                nodes.file.value = "";
                if (!picked.length) return;
                const shell = NS.shell;
                if (!shell || typeof shell.pickFiles !== "function") {
                    this.tell("The Forge Assistant did not load, so nothing can be attached here.", "warn");
                    return;
                }
                // Into this room's draft, which is its own store's, and what happened
                // said on its own line.
                shell.pickFiles(picked, this.store(), (words, kind) => this.tell(words, kind));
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

        /** One of the room's two Batch numbers: 1 to MAX_BATCH. */
        function batchSelect(doc, label) {
            const select = make(doc, "select", "batch-select");
            select.setAttribute("aria-label", label);
            for (let n = 1; n <= MAX_BATCH; n += 1) {
                const option = make(doc, "option", "", String(n));
                option.value = String(n);
                select.appendChild(option);
            }
            return select;
        }

        /** Every picture of a message of yours, first to last, as the snapshot says them. */
        function picturesOfRow(row) {
            const first = row && row.attachment;
            return first ? [first].concat(first.more || []) : [];
        }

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
            this.paintWays(view);
            this.keepTurned(view);
            this.putForkBack();
            this.renderPlus(view);
            this.renderStrip(view, false);
            this.renderLearn(view);
            this.keepToBank(view);
            this.afterStop(view);
            this.getReady(view);
            this.readBranchesAhead(view);
        };

        /** The branches one turn of ‹ › or one swipe away from what is on screen, the newest
         *  message's first, read in the background so that a turn shows them at once (the
         *  store's `readAhead`). Asked once the room has been still a moment on them. */
        Plus.prototype.readBranchesAhead = function (view) {
            const store = this.store();
            if (!this.shown || !store || typeof store.readAhead !== "function") return;
            const selection = (view && view.selection) || {};
            const ways = this.plusOf(view).ways || {};
            const near = [];
            Object.keys(ways).map(Number).sort((one, two) => two - one).forEach((index) => {
                const options = ways[String(index)] || [];
                const here = options.findIndex((way) => way.here);
                [options[here - 1], options[here + 1]].forEach((way) => {
                    if (way && way.thread && near.indexOf(way.thread) === -1) near.push(way.thread);
                });
            });
            const wanted = JSON.stringify([selection.character, selection.thread, near]);
            if (wanted === this.aheadAsked) return;
            this.aheadAsked = wanted;
            window.clearTimeout(this.aheadTimer);
            if (!near.length) return;
            this.aheadTimer = window.setTimeout(() => {
                if (this.shown && this.aheadAsked === wanted) {
                    Promise.resolve(store.readAhead(String(selection.character || ""), near)).catch(() => null);
                }
            }, AHEAD_AFTER_MS);
        };

        /** A Conversation+ thread in view is got ready for the next message: the server
         *  loads the model if it is not up and reads the thread ahead, notes in play and
         *  all, in the background (POST /ready; 2026-12-19: "It should always be ready
         *  for me to hit the button"). Once a thread each time the room comes into view;
         *  the server says no while a reply is written and within 20 s of the last. */
        Plus.prototype.getReady = function (view) {
            if (!this.shown) return;
            const selection = (view && view.selection) || {};
            const character = String(selection.character || "");
            const thread = String(selection.thread || "");
            if (!character || !thread || !this.plusThreads.has(thread)) return;
            const key = character + "\u0000" + thread;
            if (this.readied === key) return;
            this.readied = key;
            api("/ready", {json: {character, thread}}).catch(() => null);
        };

        /** Pictures from WanGP's page are the studio's, not Conversation+'s. */
        Plus.prototype.readPictures = function () {};

        Plus.prototype.renderHead = function (view) {
            base.renderHead.call(this, view);
            const character = String((view.selection && view.selection.character) || "");
            // Another thread is a look away while a reply is written, and that reply goes on.
            const select = this.nodes.threads;
            select.disabled = !this.threadList(view).length;
            const chosen = select.options[select.selectedIndex];
            const name = String((chosen && chosen.textContent) || "") || this.noThreads();
            if (this.nodes.threadName.textContent !== name) {
                this.nodes.threadName.textContent = name;
                const said = name + ". Your threads: open, star, rename or delete one";
                this.nodes.manage.title = said;
                this.nodes.manage.setAttribute("aria-label", said);
            }
            this.nodes.fresh.disabled = !character || !view.ready;
            if (character && character !== this.plusLoaded) this.loadPlusThreads(false);
        };

        // -- the room's bank of threads (2026-12-10: "What I don't want to carry over is
        //    the threads that exist in normal conversation mode. The Conversation+
        //    threads should be a separate bank") ------------------------------------------ //

        /** The character's Conversation+ threads: the snapshot's list when it is the
         *  character's -- its titles are the freshest -- else the room's last reading. */
        Plus.prototype.bankOf = function (view) {
            const selection = (view && view.selection) || {};
            const character = String(selection.character || "");
            const conversation = view && view.conversation;
            const about = conversation && conversation.conversation;
            if (about && Array.isArray(conversation.threads) && String(about.character || "") === character) {
                return conversation.threads.filter((thread) => thread && thread.plus);
            }
            return this.plusLoaded === character ? this.plusListed.slice() : [];
        };

        /** The head lists the bank alone (and the thread the room is on), a family of
         *  threads once (2026-12-17: "Even though they are really different threads, i am
         *  navigating them in one page"): the one the room is on where it is of that
         *  family, else the family's newest. A swipe on a message moves between them. */
        Plus.prototype.threadList = function (view) {
            return onePerFamily(this.bankOf(view), String((view && view.selection && view.selection.thread) || ""));
        };

        Plus.prototype.noThreads = function () {
            return "No Conversation+ threads yet";
        };

        /** With no thread open: what the line says while the bank is read, and
         *  nothing once it is (the banner offers New thread). */
        Plus.prototype.noThreadLine = function (view) {
            const character = String((view.selection && view.selection.character) || "");
            if (!character) return "Choose who you are talking to in LLM Studio's Conversation.";
            return this.plusLoaded === character ? "" : "Reading " + character + "'s Conversation+ threads…";
        };

        /** The room on one of its own threads: the one it is on while it is one; else
         *  the one this browser last had open here for the character, else the newest,
         *  else none -- the banner then offers New thread. A thread not read yet is
         *  decided once it is. */
        Plus.prototype.keepToBank = function (view) {
            const store = this.store();
            const selection = (view && view.selection) || {};
            const character = String(selection.character || "");
            if (!view.ready || !character || !store || this.choosing || this.pending) return;
            // Learn's conversation is no thread of the bank, and the room stays on it
            // until Back, another thread, or another character.
            if (this.inLearn(view)) return;
            if (this.plusLoaded !== character) {
                this.loadPlusThreads(false);
                return;
            }
            const thread = String(selection.thread || "");
            const conversation = view.conversation;
            const about = conversation && conversation.conversation;
            const read = !!about && String(about.thread_id || "") === thread;
            if (thread) {
                const plus = (read && conversation.plus) || {};
                if (this.plusThreads.has(thread) || plus.on) {
                    if (read && plus.on) this.plusThreads.add(thread);
                    keep(ROOM_THREAD_KEY + character, thread);
                    return;
                }
                if (!read) return;
            }
            const bank = this.bankOf(view).filter((found) => String(found.thread_id || "") !== thread);
            const remembered = stored(ROOM_THREAD_KEY + character, "");
            const next = bank.some((found) => String(found.thread_id) === remembered) ? remembered
                : (bank.length ? String(bank[0].thread_id || "") : "");
            if (next === thread) return;
            // Asked once: the store moves and says so, and a move it has not made
            // yet is not asked for again.
            const move = character + "\u0000" + thread + "\u0000" + next;
            if (this.lastMove === move) return;
            this.lastMove = move;
            this.choosing = true;
            Promise.resolve(store.select(character, next)).catch(() => null).then(() => {
                this.choosing = false;
            });
        };

        /** The room on one of its own threads now, as `keepToBank` puts it there, asked
         *  again even when the same move was asked before: a picture sent here from
         *  elsewhere on the page needs a thread to go with (`attachFromPage`). */
        Plus.prototype.findThread = function () {
            this.lastMove = "";
            this.keepToBank(this.view);
        };

        Plus.prototype.plusOf = function (view) {
            const conversation = view && view.conversation;
            const plus = (conversation && conversation.plus) || {};
            const pending = this.pending && this.pending.key === viewKey(view) ? this.pending.changes : {};
            return Object.assign({on: false, ask_first: false, pin: "", batch_size: 1, batch_count: 1,
                                  reroll: 1, jobs: {}, busy: false}, plus, pending);
        };

        Plus.prototype.renderPlus = function (view) {
            const nodes = this.nodes;
            const plus = this.plusOf(view);
            const thread = !!(view.selection && view.selection.thread && view.conversation);
            const busy = !!this.pending;
            if (nodes.bbox.checked !== !!plus.bbox) nodes.bbox.checked = !!plus.bbox;
            nodes.bbox.setAttribute("aria-checked", String(!!plus.bbox));
            nodes.bbox.disabled = !thread || busy;
            nodes.bboxNode.classList.toggle("off", !thread);
            this.renderPin(plus, thread && !busy);
            this.renderBatch(plus, thread && !busy);
            // What ⋯ holds that changes what a message does is said on it.
            const set = [thread && plus.bbox ? "BBox is on" : "",
                         thread && plus.pin ? "pinned to @" + plus.pin : ""].filter(Boolean).join(", ");
            nodes.more.classList.toggle("set", !!set);
            const title = MORE_TITLE + (set ? ". Now: " + set : "");
            if (nodes.more.title !== title) nodes.more.title = title;
            const loras = thread && loraCompare() ? plus.loras : null;
            nodes.loras.hidden = !loras;
            if (loras) {
                const words = String(Number(loras.count) || 0);
                nodes.loras.setAttribute("aria-label", "LoRAs " + words);
                if (nodes.lorasText.textContent !== words) nodes.lorasText.textContent = words;
                nodes.loras.classList.toggle("chosen", !!loras.chosen);
                nodes.loras.title = "The LoRAs @" + loras.macro + " runs with in this conversation"
                    + (loras.chosen ? ", as you chose them" : "") + ": see, change or add";
            }
            const many = thread ? Number(plus.branches) || 0 : 0;
            nodes.branches.hidden = many < 2;
            const words = "Branches " + many;
            if (many > 1 && nodes.branches.textContent !== words) nodes.branches.textContent = words;
            this.renderBanner(view, plus, thread);
        };

        /** The Last row: what the newest picture or video of this thread was made at --
         *  "Last: 1344×768 · 16:9 · seed 2210483 · @krea.photo" -- drawn whenever the
         *  room's cards are painted, so it follows each one that arrives, the cards' own
         *  asking included. Hidden until the thread has made something: so in Learn's
         *  conversation, which makes nothing. */
        Plus.prototype.renderLast = function (view) {
            const nodes = this.nodes;
            if (!nodes || !nodes.lastrow) return;
            const job = view ? this.lastJob(view) : null;
            const specs = job ? specsWords(job) : "";
            const words = specs ? "Last: " + specs + (job.macro ? " \u00b7 @" + job.macro : "") : "";
            // Above the conversation: coming or going, it moves the conversation's box,
            // and the reader's place is kept where it is on the screen (`keepAcross`).
            if (nodes.lastrow.hidden === !words && nodes.lastText.textContent === words) return;
            this.keepAcross(() => {
                nodes.lastrow.hidden = !words;
                if (nodes.lastText.textContent !== words) nodes.lastText.textContent = words;
            });
        };

        /** The thread's newest job that made something, by when it ended. */
        Plus.prototype.lastJob = function (view) {
            const cards = this.cards;
            if (!cards || !view || !cards.view || viewKey(cards.view) !== viewKey(view)) return null;
            let newest = null;
            cards.idsOf().forEach((id) => {
                const job = cards.jobs.get(id);
                if (!job || job.state !== "done" || !(job.outputs || []).length) return;
                if (!newest || Number(job.finished || 0) >= Number(newest.finished || 0)) newest = job;
            });
            return newest;
        };

        Plus.prototype.renderBatch = function (plus, enabled) {
            const nodes = this.nodes;
            const size = String(batchValue(plus.batch_size));
            const count = String(batchValue(plus.batch_count));
            const reroll = String(batchValue(plus.reroll));
            if (nodes.batchSize.value !== size) nodes.batchSize.value = size;
            if (nodes.batchReroll.value !== reroll) nodes.batchReroll.value = reroll;
            if (nodes.batchCount.value !== count) nodes.batchCount.value = count;
            nodes.batchSize.disabled = !enabled;
            nodes.batchReroll.disabled = !enabled;
            nodes.batchCount.disabled = !enabled;
            const many = Number(size) * Number(reroll) * Number(count);
            nodes.batchNode.classList.toggle("many", many > 1);
            nodes.batchNode.setAttribute("data-pictures", String(many));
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
            const selection = view.selection || {};
            const character = String(selection.character || "");
            let text = "";
            let offer = [];
            if (view.ready && character && !selection.thread && this.plusLoaded === character
                && !this.bankOf(view).length) {
                text = "No Conversation+ threads with " + character + " yet. They are kept apart from "
                    + "LLM Studio's Conversation: New thread starts the first.";
                offer = ["freshPlus"];
            } else if (thread && catalog.at && !catalog.macros.length) {
                text = "No macros yet. On Txt2Img, Img2Img or WanGP, open the Forge Assistant's ⋯ menu "
                    + "and choose Snapshot as macro, or make one from Macros…";
                offer = ["openMacros"];
            }
            nodes.banner.hidden = !text;
            if (nodes.bannerText.textContent !== text) nodes.bannerText.textContent = text;
            // Learn is offered with either, and nothing pending keeps it from opening:
            // it reads the guide alone.
            ["freshPlus", "openMacros"].forEach((name) => {
                nodes[name].hidden = offer.indexOf(name) === -1;
                nodes[name].disabled = !!this.pending || !view.ready;
            });
        };

        // -- a message's actions, shown when it is tapped (2026-12-10: "We can make those
        //    pop up the same way that we do, where you have to tap the message first") -- //

        /** Only the message tapped shows its actions, a reply or one of yours --
         *  never one of yours the thread does not hold yet (the store's `sentRow`). */
        Plus.prototype.showsActions = function (row) {
            return !!row && !row.sending && row.index === this.opened;
        };

        /** The message at `index` as it is drawn: a reply being written, or a version
         *  turned to while it is, among them. */
        Plus.prototype.rowAt = function (index) {
            const drawn = (this.drawnRows || []).find((row) => row.index === index);
            return (this.view && this.view.conversation && drawn) || base.rowAt.call(this, index);
        };

        Plus.prototype.rowsByPlace = function () {
            const found = base.rowsByPlace.call(this);
            if (!this.view || !this.view.conversation) return found;
            const drawn = new Map();
            (this.drawnRows || []).forEach((row) => {
                if (!drawn.has(row.index)) drawn.set(row.index, row);
            });
            found.forEach((row, index) => {
                if (!drawn.has(index)) drawn.set(index, row);
            });
            return drawn;
        };

        // -- while a reply is being written (2026-12-28: "when LLM is replying I can't
        //    navigate the threads branch or see actions by tapping the reply component. I
        //    know it's live, but I need it to still work in all scenario") ------------- //

        /** The reply being written into the thread on screen, or null. */
        Plus.prototype.writingNow = function (view) {
            const operation = view && view.operation;
            return operation && !operation.terminal ? operation : null;
        };

        /** Stop that reply, what it has written kept, and answer once the thread is read as
         *  it ended: true; false when it did not stop in time, or the room went elsewhere. */
        Plus.prototype.stopFirst = function () {
            const store = this.store();
            const key = viewKey(this.view);
            const until = Date.now() + STOP_SEND_MS;
            let asked = "";
            const look = () => {
                const now = store.snapshot();
                if (viewKey(now) !== key) return false;
                const writing = this.writingNow(now);
                if (!writing) {
                    return Promise.resolve(typeof store.refresh === "function" ? store.refresh() : null)
                        .catch(() => null).then(() => viewKey(store.snapshot()) === key);
                }
                if (Date.now() > until) {
                    this.tell("The reply has not stopped yet. Try again in a moment.", "warn");
                    return false;
                }
                // A count's next one is another reply, and is stopped too.
                if (asked !== String(writing.id)) {
                    asked = String(writing.id);
                    Promise.resolve(store.stop(writing.id)).catch(() => null);
                }
                return new Promise((done) => window.setTimeout(done, 100)).then(look);
            };
            return Promise.resolve().then(look);
        };

        /** Send what `make(view)` answers, asked again for a moment while the reply just
         *  stopped is still being put away. Null from `make` ends it. */
        Plus.prototype.sendStopped = function (make, tries) {
            const store = this.store();
            const envelope = make(store.snapshot());
            if (!envelope) return Promise.resolve(null);
            return Promise.resolve(store.send(envelope)).then((outcome) => {
                const code = outcome && !outcome.ok && outcome.error && outcome.error.code;
                if (["THREAD_BUSY", "STALE_REVISION"].indexOf(code) === -1 || tries <= 0) return outcome;
                return new Promise((done) => window.setTimeout(done, 300))
                    .then(() => (typeof store.refresh === "function" ? store.refresh() : null))
                    .catch(() => null).then(() => this.sendStopped(make, tries - 1));
            });
        };

        /** A command that changes the thread, or has a reply written, while one is being
         *  written: that reply stopped first, then the command on the message as it is. */
        Plus.prototype.commandStopped = function (action, row, payload) {
            const character = String((this.view.selection && this.view.selection.character) || "");
            const here = String((this.view.selection && this.view.selection.thread) || "");
            let missing = false;
            return this.stopFirst().then((stopped) => {
                if (!stopped) return false;
                return this.sendStopped((now) => {
                    const messages = (now.conversation && now.conversation.messages) || [];
                    const found = messages.find((one) => one.index === row.index);
                    missing = !found;
                    if (!found) return null;
                    this.view = now;
                    return this.envelopeFor(action, found, action === "delete_from"
                        ? {confirm_count: Math.max(messages.length - found.index, 1)} : payload);
                }, 6).then((outcome) => {
                    if (missing) return this.nothingWritten(action);
                    if (!outcome || !outcome.ok) {
                        this.tell((outcome && outcome.error && outcome.error.message)
                            || "That could not be done.", "warn");
                        return false;
                    }
                    return this.arrived(outcome, action, payload, true, character, here);
                });
            }).catch((error) => {
                this.tell(failure(error, "That could not be done."), "warn");
                return false;
            });
        };

        /** The reply was stopped before its first word, so there is no message to act on:
         *  Retry sends yours again, and anything else is done. */
        Plus.prototype.nothingWritten = function (action) {
            if (action === "regenerate") return this.sendAgain().then((outcome) => !!(outcome && outcome.ok));
            this.tell("Stopped before anything was written.", "info");
            return Promise.resolve(true);
        };

        /** The rows with the reply the reader turned back from: a version it had before,
         *  shown while the new one is written and kept on screen as that ends (`turnBack`). */
        Plus.prototype.rowsShown = function (rows, view) {
            const back = this.turned;
            if (!back) return rows;
            const at = rows.findIndex((row) => row.index === back.index);
            const row = at < 0 ? null : (view.conversation.messages || []).find((one) => one.index === back.index);
            const versions = (row && row.versions) || [];
            if (back.key !== viewKey(view) || back.version >= versions.length) {
                this.turned = null;
                return rows;
            }
            if (!this.writingNow(view) && Number(row.active) === back.version) {
                this.turned = null;
                return rows;
            }
            const shown = Object.assign({}, row);
            if (Number(row.active) !== back.version) {
                ["thinking", "plus_note", "plus_jobs", "saw"].forEach((name) => { delete shown[name]; });
                const jobs = (row.version_jobs || [])[back.version] || [];
                if (jobs.length) shown.plus_jobs = jobs.slice();
            }
            const drawn = rows.slice();
            drawn[at] = Object.assign(shown, {text: String(versions[back.version] || ""), active: back.version});
            return drawn;
        };

        /** The version the reader turned back to, once its reply has ended: the thread's own
         *  now. After a moment, for a count's next reply starts then and keeps it as it is. */
        Plus.prototype.keepTurned = function (view) {
            const back = this.turned;
            if (!back || this.writingNow(view)) {
                window.clearTimeout(this.turnedTimer);
                this.turnedTimer = 0;
                return;
            }
            if (this.turnedTimer) return;
            this.turnedTimer = window.setTimeout(() => {
                this.turnedTimer = 0;
                const now = this.view;
                if (this.turned !== back || !now || this.writingNow(now) || viewKey(now) !== back.key) return;
                const row = ((now.conversation && now.conversation.messages) || [])
                    .find((one) => one.index === back.index);
                const done = () => {
                    if (this.turned !== back) return;
                    this.turned = null;
                    if (this.view) this.render(this.view);
                };
                if (!row || Number(row.active) === back.version) { done(); return; }
                this.command("select_version", row, {}, false, back.version)
                    .then((ok) => { if (!ok) done(); });
            }, TURN_KEPT_MS);
        };

        Plus.prototype.tappable = function () {
            return ".bubble";
        };

        Plus.prototype.actions = function (row) {
            const doc = this.doc;
            const bar = make(doc, "div", "actions");
            const reply = row.role === "assistant";
            const live = !!row.provisional;
            const stops = this.writingNow(this.view) ? ". The reply being written is stopped first" : "";
            const add = (name, text, title, danger) => {
                const node = button(doc, "act " + name + (danger ? " danger" : ""), text, title);
                node.dataset.act = name;
                node.dataset.index = String(row.index);
                bar.appendChild(node);
            };
            if (this.inLearn()) {
                // Learn's conversation never branches (mc_plus_learn): its newest reply
                // is written again or carried on in place, and nothing else is.
                const messages = (this.view && this.view.conversation && this.view.conversation.messages) || [];
                const newest = messages.length ? messages[messages.length - 1].index : -1;
                if (reply && (live || row.index === newest)) {
                    add("retry", "Retry", "Write this reply again; the one it replaces is kept behind ‹ ›" + stops);
                    if (!live) add("continue", "Continue", "Carry this reply on" + stops);
                }
                add("copy", "Copy", reply ? "Copy the reply" : "Copy your message");
                add("delete", "Delete", "Delete this message" + stops, true);
                add("delete_from", "Delete from here", "Delete this message and every one after it" + stops, true);
                return bar;
            }
            if (reply) {
                add("retry", "Retry", "Write this reply again. The newest reply keeps the one it replaces "
                    + "behind ‹ ›, and so does an earlier one, with what came after it" + stops);
                if (!live) add("continue", "Continue", "Carry this reply on. An earlier reply is carried on in a "
                    + "branch of its own" + stops);
            } else {
                add("edit", "Edit", "Change your message and send it again. What is here now is kept behind ‹ ›"
                    + stops);
            }
            add("branch", "Branch", "A new thread of everything up to and including this message"
                + (live ? stops : ""));
            add("new", "New thread", "Start a new Conversation+ thread");
            add("copy", "Copy", reply ? "Copy the reply" : "Copy your message");
            if (reply && (live || (row.plus_jobs || []).length)) {
                add("rows", "", "");
                sayRows(bar.lastChild);
            }
            add("delete", "Delete", "Delete this message" + stops, true);
            add("delete_from", "Delete from here", "Delete this message and every one after it" + stops, true);
            return bar;
        };

        /** The gallery's rows button, saying what a press does. */
        function sayRows(node) {
            const two = galleryRows() === 2;
            node.textContent = two ? "One row" : "Two rows";
            node.title = two ? "Every reply's pictures in one row again"
                : "Every reply's pictures in two rows, to see more of them at once";
        }

        /** An action pressed. Delete and Delete from here ask for a second press. */
        Plus.prototype.doAct = function (name, row, node) {
            if (name === "copy") return this.copy(row);
            if (name === "rows") {
                setGalleryRows(galleryRows() === 2 ? 1 : 2);
                Array.prototype.forEach.call(this.nodes.transcript.querySelectorAll(".act.rows"), sayRows);
                return Promise.resolve(true);
            }
            if (name === "new") return this.newThread();
            if (name === "continue") return this.command("continue", row, {}, true);
            if (name === "branch") return this.command("branch", row, {}, true);
            // The newest reply is written again in place, the one it replaces kept
            // behind ‹ ›; an earlier one in a branch (2026-12-11: "retry an LLM
            // message"). A Conversation+ reply's macros run again with it.
            if (name === "retry") return this.command("regenerate", row, {}, true);
            if (name === "edit") return this.editMessage(row);
            if (name === "branches") return openBranches(this, row.index);
            if (name === "version") return this.turnVersion(row, Number(node && node.dataset.version));
            if (name !== "delete" && name !== "delete_from") return Promise.resolve(false);
            const messages = this.drawnRows || (this.view && this.view.conversation
                && this.view.conversation.messages) || [];
            const count = name === "delete" ? 1 : Math.max(messages.length - row.index, 1);
            if (!node || node.getAttribute("data-armed") !== "1") {
                if (node) {
                    const label = node.textContent;
                    node.setAttribute("data-armed", "1");
                    node.textContent = count > 1 ? "Delete " + count + "? Press again" : "Delete? Press again";
                    window.setTimeout(() => {
                        if (node.getAttribute("data-armed") !== "1") return;
                        node.removeAttribute("data-armed");
                        node.textContent = label;
                    }, 3000);
                }
                return Promise.resolve(false);
            }
            node.removeAttribute("data-armed");
            if (name === "delete") return this.command("delete_message", row, {});
            // The count goes with it, checked against the thread as it is then.
            return this.command("delete_from", row, {confirm_count: count});
        };

        /** The envelope of a command on a message of the thread on screen, against
         *  the revision it was drawn from: about the message's showing version, or
         *  `version` when one is named (a turn of ‹ ›). Null with no thread drawn. */
        Plus.prototype.envelopeFor = function (action, row, payload, version) {
            const store = this.store();
            const view = this.view;
            if (!store || typeof store.envelope !== "function" || !view || !view.conversation) return null;
            const about = view.conversation.conversation || {};
            const revision = about.revision;
            const envelope = store.envelope(action, {
                target: {index: row.index, version: version === undefined ? row.active : version},
                expected_revision: revision === undefined || revision === null ? null
                    : (typeof revision === "number" ? {kind: "revision", value: revision}
                        : {kind: "legacy", fingerprint: String(revision)}),
            });
            envelope.payload = Object.assign({}, payload || {});
            return envelope;
        };

        /** A command on a message of the thread on screen, against the revision it
         *  was drawn from. A branch -- asked for, an earlier reply carried on or
         *  written again -- is a thread of the room's own, and the room goes to it. */
        Plus.prototype.command = function (action, row, payload, moves, version) {
            if (RAM_DISK_ACTIONS.indexOf(action) >= 0 && ramDiskHolds()) return Promise.resolve(false);
            const store = this.store();
            const view = this.view;
            const writing = this.writingNow(view);
            // A branch only reads the thread, so it needs nothing stopped but the reply it
            // would end on.
            const back = this.turned && this.turned.index === row.index ? this.turned : null;
            if (action !== "select_version") this.turned = null;
            if (writing && action === "branch" && back) payload = {version: back.version};
            else if (writing && (action !== "branch" || Number(writing.targetIndex) === row.index)) {
                if (action === "select_version") return Promise.resolve(false);
                this.opened = -1;
                this.render(view);
                return this.commandStopped(action, row, payload);
            }
            const envelope = this.envelopeFor(action, row, payload, version);
            if (!envelope) return Promise.resolve(false);
            const character = String((view.selection && view.selection.character) || "");
            const here = String((view.selection && view.selection.thread) || "");
            // A turn of a reply's versions leaves its actions where they are; anything
            // else puts them away.
            if (action !== "select_version") {
                this.opened = -1;
                if (this.view) this.render(this.view);
            }
            return Promise.resolve(store.send(envelope)).then((outcome) => {
                if (!outcome || !outcome.ok) {
                    this.tell((outcome && outcome.error && outcome.error.message) || "That could not be done.",
                              "warn");
                    return false;
                }
                return this.arrived(outcome, action, payload, moves, character, here);
            }).catch((error) => {
                this.tell(failure(error, "That could not be done."), "warn");
                return false;
            });
        };

        /** The room on another thread, the conversation staying on screen until it is read. */
        Plus.prototype.moveTo = function (character, thread, standIn) {
            const store = this.store();
            if (store && typeof store.moveTo === "function") {
                return Promise.resolve(store.moveTo(character, thread, standIn));
            }
            return Promise.resolve(store && typeof store.select === "function" ? store.select(character, thread) : null);
        };

        /** Where a command that was done leaves the room: on the thread it was on, or
         *  on the branch it made, which is one of the room's own threads. ``standIn`` is
         *  that branch as it will read, shown until it has been (the store's `moveTo`). */
        Plus.prototype.arrived = function (outcome, action, payload, moves, character, here, standIn) {
            const made = (outcome && outcome.resulting_conversation) || {};
            const thread = String(made.thread_id || "");
            if (moves && thread && thread !== here) {
                this.plusThreads.add(thread);
                keep(ROOM_THREAD_KEY + character, thread);
                this.loadPlusThreads(true);
                this.tell(BRANCHED[action] || BRANCHED.branch, "info");
                return this.moveTo(String(made.character || character), thread, standIn).then(() => true);
            }
            if (action === "delete_message") this.tell("Deleted.", "info");
            else if (action === "delete_from") {
                const removed = Number(payload && payload.confirm_count) || 1;
                this.tell("Deleted " + removed + " message" + (removed === 1 ? "" : "s") + ".", "info");
            }
            return Promise.resolve(true);
        };

        // -- your message edited and sent again, what it replaces a ‹ › away (2026-12-25:
        //    "treat it the same as if I told the LLM to 'retry'") ---------------------- //

        /** The message editor -- the one the Forge Assistant's panel opens -- on one of
         *  your messages. Send again makes a branch: everything before the message, the
         *  message with its new words and its own pictures, and a reply written to it. The
         *  room goes there, and what was here is a turn of ‹ › beside the message away
         *  (`waysOf`), as a reply written again is. */
        Plus.prototype.editMessage = function (row) {
            const editor = window.mcMessageEditor;
            if (!editor || typeof editor.open !== "function") {
                this.tell("The message editor is not loaded. Reload the page to edit.", "warn");
                return Promise.resolve(false);
            }
            const view = this.view || {};
            const character = String((view.selection && view.selection.character) || "");
            const thread = String((view.selection && view.selection.thread) || "");
            const before = String(row.text || "");
            this.opened = -1;
            if (this.view) this.render(this.view);
            editor.open({
                title: "Edit your message",
                warning: EDIT_WARNING,
                doneLabel: "Send again",
                doneTitle: "Send these words; what is there now is kept",
                text: before,
                placeholder: "Your message’s new words…",
                pictures: this.editPictures(row),
                textSize: this.typingSize(),
                hint: "Type @ for your tools.",
                tools: (text, dialog) => this.editTools(row, text, dialog, {character, thread}),
                done: (text, pictures) => this.sendEdit(row, text, before, character, thread, pictures),
            });
            return Promise.resolve(true);
        };

        /** The room's @ lists over the message editor's box while it is open (2026-12-25:
         *  "call tools inside of the edit of a previous message. So if I type @f then that
         *  should start the drop down menu for @forge.lora"): the list of tools, macros,
         *  LoRAs and files, and the conversation's pictures and videos (mc_media.js), both
         *  drawn in the dialog -- a modal dialog has the page behind it out of reach -- and
         *  placed over the box. Answers `{close}`, which takes them away. */
        Plus.prototype.editTools = function (row, input, dialog, whose) {
            const doc = input.ownerDocument;
            const holder = make(doc, "div", "mc-plus-edit-at");
            const root = holder.attachShadow({mode: "open"});
            const style = make(doc, "style");
            style.textContent = EDIT_AT_STYLE;
            root.appendChild(style);
            const list = make(doc, "div", "atlist");
            list.setAttribute("role", "listbox");
            list.setAttribute("aria-label", "Macros, tools and files");
            list.hidden = true;
            root.appendChild(list);
            dialog.appendChild(holder);
            const undo = [];
            const on = (target, type, handler, capture) => {
                target.addEventListener(type, handler, capture);
                undo.push(() => target.removeEventListener(type, handler, capture));
            };
            const box = {input, list, at: null, rows: [], index: 0, title: null, editing: row};
            // Over the box, in what is on the glass: a phone's keyboard takes the rest.
            box.place = () => {
                if (list.hidden) return;
                const glass = window.visualViewport;
                const top = (glass && glass.offsetTop) || 0;
                const height = (glass && glass.height) || window.innerHeight;
                const rect = input.getBoundingClientRect();
                const most = Math.min(Math.max(rect.top - top - 8, 120), height * 0.5, 320);
                list.style.left = rect.left + "px";
                list.style.width = rect.width + "px";
                list.style.maxHeight = most + "px";
                list.style.top = Math.max(rect.top - 4 - Math.min(list.offsetHeight, most), top + 4) + "px";
            };
            const again = () => this.updateAt(box);
            on(input, "input", again);
            on(input, "click", again);
            on(input, "keyup", (event) => {
                if (["ArrowLeft", "ArrowRight", "Home", "End"].indexOf(event.key) !== -1) again();
            });
            on(input, "blur", () => window.setTimeout(() => {
                if (!box.gone && doc.activeElement !== input) this.closeAt(box);
            }, 150));
            // Before the dialog's own: Enter sends the edit, and Escape gives it up.
            on(dialog, "keydown", (event) => this.atKey(event, box), true);
            on(list, "mousedown", (event) => event.preventDefault());
            on(list, "click", (event) => {
                const chosen = event.target.closest("[data-at]");
                if (chosen) this.chooseAt(Number(chosen.getAttribute("data-at")), box);
            });
            on(window, "resize", box.place);
            if (window.visualViewport) {
                on(window.visualViewport, "resize", box.place);
                on(window.visualViewport, "scroll", box.place);
            }
            const media = window.mcMedia;
            const pictures = media && typeof media.attach === "function"
                ? media.attach(input, {whose: () => whose, fixed: true, holder: () => dialog, library: false,
                                       quiet: () => this.comparing(box)}) : null;
            return {close: () => {
                this.closeAt(box);
                box.gone = true;
                undo.forEach((one) => one());
                if (pictures) pictures.detach();
                if (holder.parentNode) holder.parentNode.removeChild(holder);
            }};
        };

        /** Send again: refused in the dialog, which stays open, when there is nothing to
         *  send, nothing changed or the thread is no longer the one on screen; else sent,
         *  and the room goes to its branch once it is made. */
        Plus.prototype.sendEdit = function (row, text, before, character, thread, pictures) {
            if (ramDiskHolds()) {
                return {ok: false, message: "Your RAM disk is off: the notice says what to do, then send again."};
            }
            const words = String(text || "").trim();
            const chosen = pictures || {keep: [], tokens: [], changed: false};
            if (!words && !chosen.keep.length && !chosen.tokens.length) {
                return {ok: false, message: "Your message needs words or a picture."};
            }
            if (words === before.trim() && !chosen.changed) {
                return {ok: false, message: "Nothing is changed yet. Change its words or its pictures, or press Cancel."};
            }
            const view = this.view || {};
            const now = String((view.selection && view.selection.thread) || "");
            if (!thread || now !== thread) return {ok: false, message: "That thread is not on screen any more."};
            const changes = {text: words};
            if (chosen.changed) changes.keep_pictures = chosen.keep;
            if (chosen.tokens.length) changes.attachment_tokens = chosen.tokens;
            const store = this.store();
            if (!store || !view.conversation) return {ok: false, message: "That thread is not on screen any more."};
            const writing = !!this.writingNow(view);
            this.turned = null;
            return (writing ? this.stopFirst() : Promise.resolve(true)).then((stopped) => {
                if (!stopped) return {ok: false, error: {message: "The reply being written has not stopped yet. "
                    + "Press Send again in a moment."}};
                if (!writing) return store.send(this.envelopeFor("resend_from_user", row, changes));
                return this.sendStopped((read) => {
                    const messages = (read.conversation && read.conversation.messages) || [];
                    const found = messages.find((one) => one.index === row.index);
                    if (!found) return null;
                    this.view = read;
                    return this.envelopeFor("resend_from_user", found, changes);
                }, 6);
            }).then((outcome) => {
                if (!outcome || !outcome.ok) {
                    return {ok: false, message: (outcome && outcome.error && outcome.error.message)
                        || "That could not be sent."};
                }
                this.arrived(outcome, "resend_from_user", {}, true, character, thread,
                             this.editedAhead(row, words, outcome, chosen));
                return {ok: true};
            }, (error) => ({ok: false, message: failure(error, "That could not be sent.")}));
        };

        /** The branch an edit makes, before it is read: the messages before it and the one
         *  with its new words and the pictures it kept, which offers nothing until then. */
        Plus.prototype.editedAhead = function (row, words, outcome, chosen) {
            const shown = this.view && this.view.conversation;
            const made = (outcome && outcome.resulting_conversation) || {};
            if (!shown || !shown.conversation || !Array.isArray(shown.messages)) return null;
            const kept = chosen && chosen.changed
                ? picturesOfRow(row).filter((one, at) => chosen.keep.indexOf(at) >= 0) : null;
            const attachment = !kept ? row.attachment
                : (kept.length ? Object.assign({}, kept[0], {more: kept.slice(1)}) : null);
            return Object.assign({}, shown, {
                conversation: Object.assign({}, shown.conversation, {thread_id: String(made.thread_id || ""),
                                                                    revision: null}),
                messages: shown.messages.filter((one) => one.index < row.index)
                    .concat([Object.assign({}, row, {text: words, versions: [words], active: 0, sending: true,
                                                     attachment})]),
                plus: Object.assign({}, shown.plus, {ways: {}}),
            });
        };

        /** The edited message's pictures for the dialog's strip (2026-12-26: "I want to see
         *  them all, and be able to delete, or add more"): each by its place in the message,
         *  fetched with the page's key as the bubble's is, or its tile saying it is gone;
         *  and how one added there is uploaded, and given up. */
        Plus.prototype.editPictures = function (row) {
            const store = this.store();
            const shell = NS.shell;
            const video = !!row.plus_video;
            return {
                items: picturesOfRow(row).map((one, at) => {
                    const there = one.url && one.available && store && typeof store.picture === "function";
                    return Object.assign({key: at, name: one.name || (video ? "Your video" : "Your picture"),
                                          video: video && at === 0},
                                         there ? {load: () => store.picture(one.url)} : {missing: true});
                }),
                most: MOST_PICTURES,
                upload: (file) => store.upload(file),
                release: (token) => {
                    if (shell && typeof shell.giveUp === "function") shell.giveUp(store, [{token}]);
                },
                pasted: (event, box) => (shell && typeof shell.pastedFiles === "function"
                    ? shell.pastedFiles(event, box) : []),
                refuse: (file, tiles) => {
                    if (/^video\//i.test(String(file.type || ""))) {
                        return "A video goes alone in its message: send it in a new one.";
                    }
                    return tiles.some((tile) => tile.video)
                        ? "A video goes alone in its message: take it off to add a picture." : "";
                },
            };
        };

        /** The room's typing size, as its Aa keeps it; 0 for the page's own. */
        Plus.prototype.typingSize = function () {
            const sizes = window.mcTextSize;
            if (!sizes || typeof sizes.kept !== "function") return 0;
            try {
                return Number(sizes.kept(TEXT_SIZE_VIEW, "typing")) || 0;
            } catch (error) {
                return 0;
            }
        };

        // -- a reply's versions: Retry keeps the one it replaced behind ‹ › ----------- //

        // Drawn with the bubble, and again whenever the thread's branches change: one made
        // or deleted from another thread of the family is no new revision of this one, and
        // the studio makes a bubble again only for that (`paintWays`).
        Plus.prototype.bubble = function (row, acts) {
            const node = base.bubble.call(this, row, acts);
            this.paintVersions(node, row);
            return node;
        };

        /** The same message as another reading of the thread has it: its versions too. */
        Plus.prototype.updateBubble = function (node, row) {
            base.updateBubble.call(this, node, row);
            this.paintVersions(node, row);
        };

        Plus.prototype.paintWays = function (view) {
            const live = this.liveWay();
            const read = JSON.stringify([this.plusOf(view).ways || null, live, this.turned]);
            if (read === this.waysPainted) return;
            this.waysPainted = read;
            Array.prototype.forEach.call(this.nodes.transcript.children, (node) => {
                const row = this.rowAt(Number(node.dataset.row));
                if (row) this.paintVersions(node, row);
            });
        };

        /** The place of the reply being written when it is one more version of a reply the
         *  thread has (Retry, a Count), once it has words to show; else null. */
        Plus.prototype.liveWay = function () {
            const writing = this.writingNow(this.view);
            if (!writing || !(writing.text || writing.thinking) || writing.targetKind === "in_place") return null;
            const at = Number(writing.targetIndex);
            const messages = (this.view.conversation && this.view.conversation.messages) || [];
            return messages.some((row) => row.index === at) ? at : null;
        };

        /** ‹ n/m › beside a message when there is more than one way it goes: a reply's
         *  versions -- Retry keeps the one it replaced, a Count writes several -- and the
         *  threads of its family that part from this one here (2026-12-17: "a way to
         *  navigate branches ... Even though they are really different threads, i am
         *  navigating them in one page"). A reply being written again is the last of them,
         *  and the ones before it a turn away while it is written. A turn shows
         *  that version, or that thread from here on; a swipe on the message's words does
         *  the same (``wireSwipe``). */
        Plus.prototype.paintVersions = function (node, row) {
            const options = this.waysOf(row);
            const count = options.length;
            let column = Array.prototype.find.call(node.children || [], (child) =>
                child.classList && child.classList.contains("ways")) || null;
            if (count < 2) {
                if (column) node.removeChild(column);
                node.classList.remove("has-ways");
                return;
            }
            const active = Math.max(0, options.findIndex((option) => option.here));
            const doc = this.doc;
            if (!column) {
                column = make(doc, "div", "ways");
                const rail = make(doc, "div", "versions");
                const back = button(doc, "turn back", undefined, "The one before");
                back.appendChild(turnIcon(doc, true));
                const next = button(doc, "turn next", undefined, "The one after");
                next.appendChild(turnIcon(doc, false));
                rail.appendChild(back);
                rail.appendChild(button(doc, "count", undefined, "Every branch of this conversation"));
                rail.appendChild(next);
                column.appendChild(rail);
                node.appendChild(column);
            }
            node.classList.add("has-ways");
            const pager = column.querySelector(".versions");
            const back = pager.querySelector(".back");
            const next = pager.querySelector(".next");
            [[back, active - 1], [next, active + 1]].forEach(([turn, wanted]) => {
                turn.dataset.act = "version";
                turn.dataset.index = String(row.index);
                turn.dataset.version = String(wanted);
                turn.disabled = wanted < 0 || wanted >= count;
            });
            const said = (active + 1) + "/" + count;
            const label = pager.querySelector(".count");
            if (label.textContent !== said) label.textContent = said;
            const branches = !!this.plusOf(this.view).ways;
            label.dataset.act = branches ? "branches" : "";
            label.dataset.index = String(row.index);
            label.disabled = !branches;
            const word = options.some((option) => option.thread || option.branch) ? "Way " : "Version ";
            pager.setAttribute("aria-label", word + (active + 1) + " of " + count);
            label.setAttribute("aria-label", word + (active + 1) + " of " + count
                + (branches ? ": show every branch" : ""));
            const words = node.querySelector(".text");
            if (words) this.wireSwipe(words, row);
        };

        /** The ways a message goes, in the order every branch lists them (the snapshot's
         *  `ways`, mc_plus_tree): the versions of it this thread has, and what other
         *  branches have in its place -- your message with other words, a reply written
         *  again. ``here`` marks the one on screen, ``thread`` another branch that shows
         *  it, and ``branch`` a version that later messages here do not follow. A thread
         *  whose branches are not read has the versions of the message alone. */
        Plus.prototype.waysOf = function (row) {
            const live = !!row && row.index === this.liveWay();
            const back = row && this.turned && this.turned.index === row.index ? this.turned.version : null;
            if (!row || (!live && back === null && !row.provisional)) return this.savedWays(row);
            // As the thread holds it: one carried on is written over the version it shows.
            const saved = ((this.view.conversation && this.view.conversation.messages) || [])
                .find((one) => one.index === row.index);
            if (!live && back === null) return this.savedWays(saved);
            const ways = this.savedWays(saved).map((way) => Object.assign({}, way, {branch: false,
                here: back !== null && !way.thread && way.own === back}));
            return live ? ways.concat([{own: null, version: null, thread: "", here: back === null, live: true,
                                        branch: false}]) : ways;
        };

        /** Those of a message the thread holds (`waysOf`). */
        Plus.prototype.savedWays = function (row) {
            if (!row || row.provisional) return [];
            const messages = (this.view && this.view.conversation && this.view.conversation.messages) || [];
            const last = messages.length ? messages[messages.length - 1].index : -1;
            const shown = Number(row.active) || 0;
            const read = this.plusOf(this.view).ways;
            const found = (read && read[String(row.index)]) || null;
            if (found) {
                return found.map((way) => {
                    const own = way.own === undefined ? null : Number(way.own);
                    return {own, version: way.version === undefined ? own : Number(way.version),
                            thread: way.here ? "" : String(way.thread || ""), here: !!way.here,
                            branch: !way.here && !way.thread && row.index < last};
                });
            }
            const versions = row.role === "assistant" ? ((row.versions && row.versions.length) || 1) : 1;
            const ways = [];
            for (let version = 0; version < versions; version += 1) {
                ways.push({own: version, version, thread: "", here: version === shown,
                           branch: version !== shown && row.index < last});
            }
            return ways;
        };

        /** Show one of a message's ways (:func:`waysOf`): a version of it here, the branch
         *  that has it, or a branch made for a version later messages here do not follow,
         *  kept alone in it -- where your next message goes on from it. */
        Plus.prototype.turnVersion = function (row, wanted) {
            const way = this.waysOf(row)[wanted];
            if (!way || way.here) return Promise.resolve(false);
            const selection = (this.view && this.view.selection) || {};
            const character = String(selection.character || "");
            const writing = this.writingNow(this.view);
            if (way.live || (writing && !way.thread && Number(writing.targetIndex) === row.index)) {
                // The reply's own versions while it is written again: turned to here alone,
                // for the thread cannot change until it has ended.
                const saved = (this.view.conversation.messages || []).find((one) => one.index === row.index);
                const carried = writing && writing.targetKind === "in_place" && saved
                    && Number(saved.active) === way.own;
                this.turned = way.live || carried ? null : {key: viewKey(this.view), index: row.index, version: way.own};
                this.holdForkInPlace(row);
                this.render(this.view);
                return Promise.resolve(true);
            }
            this.turned = null;
            if (way.thread) {
                this.plusThreads.add(way.thread);
                keep(ROOM_THREAD_KEY + character, way.thread);
                this.holdForkInPlace(row);
                return this.moveTo(character, way.thread).then(() => {
                    if (way.own !== null || way.version === null) return true;
                    // A version that branch has and does not show is turned to there, once
                    // the branch is drawn.
                    return new Promise((done) => window.setTimeout(done, 120))
                        .then(() => this.turnThere(row.index, way.thread, way.version));
                });
            }
            if (way.branch) {
                this.holdForkInPlace(row);
                return this.command("branch", row, {version: way.version}, true);
            }
            return this.command("select_version", row, {}, false, way.version);
        };

        /** On `thread`, now on screen, the message at `index` turned to its own `version`. */
        Plus.prototype.turnThere = function (index, thread, version) {
            const view = this.view || {};
            if (String((view.selection && view.selection.thread) || "") !== thread) return Promise.resolve(false);
            const messages = (view.conversation && view.conversation.messages) || [];
            const row = messages.find((one) => Number(one.index) === Number(index));
            const wanted = row ? this.waysOf(row).findIndex((way) => way.own === version) : -1;
            return wanted < 0 ? Promise.resolve(false) : this.turnVersion(row, wanted);
        };

        /** Keep the message a turn was made on where it is on the screen while the room
         *  draws the other line under it (the studio's place, by the message's place). */
        Plus.prototype.holdForkInPlace = function (row) {
            const transcript = this.nodes && this.nodes.transcript;
            if (!transcript || !row) return;
            const node = transcript.querySelector('[data-row="' + row.index + '"]');
            if (!node) return;
            this.forkHold = {index: String(row.index), top: node.getBoundingClientRect().top,
                             until: Date.now() + 8000};
        };

        /** After the other line is drawn, the message the turn was made on goes back to
         *  where it was on the screen, and the room is docked only if it was at its end. */
        Plus.prototype.putForkBack = function () {
            const hold = this.forkHold;
            const transcript = this.nodes && this.nodes.transcript;
            if (!hold || !transcript) return;
            if (Date.now() > hold.until) { this.forkHold = null; return; }
            const node = transcript.querySelector('[data-row="' + hold.index + '"]');
            if (!node) return;
            this.forkHold = null;
            transcript.scrollTop += node.getBoundingClientRect().top - hold.top;
            this.following = this.contentToEnd() < 2;
            if (this.following) this.pin();
            if (typeof this.notePlace === "function") this.notePlace();
        };

        /** A sideways swipe on a message's words turns it as ‹ › does: the words follow
         *  the finger, and past a third of the bubble (or a flick) they go, else they
         *  come back. Up and down is the page's; the browser's Back never hears it. */
        Plus.prototype.wireSwipe = function (words, row) {
            words.dataset.swipeIndex = String(row.index);
            if (words.dataset.swipeWired === "1") return;
            words.dataset.swipeWired = "1";
            words.style.touchAction = "pan-y";
            let start = null;
            const room = this;
            const rowOf = () => room.rowAt(Number(words.dataset.swipeIndex));
            const settle = (offset, animate) => {
                words.style.transition = animate ? "transform 160ms ease-out, opacity 160ms ease-out" : "none";
                words.style.transform = offset ? "translateX(" + offset + "px)" : "";
                words.style.opacity = offset ? String(Math.max(0.35, 1 - Math.abs(offset) / 400)) : "";
            };
            words.addEventListener("pointerdown", (event) => {
                if (event.button !== 0 || !event.isPrimary) return;
                start = {x: event.clientX, y: event.clientY, at: Date.now(), id: event.pointerId,
                         sideways: false};
            });
            words.addEventListener("pointermove", (event) => {
                if (!start || event.pointerId !== start.id) return;
                const dx = event.clientX - start.x;
                const dy = event.clientY - start.y;
                if (!start.sideways) {
                    if (Math.abs(dy) > 12 && Math.abs(dy) > Math.abs(dx)) { start = null; return; }
                    if (Math.abs(dx) < 12) return;
                    start.sideways = true;
                    try { words.setPointerCapture(event.pointerId); } catch (error) { /* gone */ }
                }
                event.preventDefault();
                settle(dx, false);
            });
            const end = (event) => {
                if (!start || event.pointerId !== start.id) return;
                const was = start;
                start = null;
                if (!was.sideways) return;
                const dx = event.clientX - was.x;
                const fast = Math.abs(dx) / Math.max(Date.now() - was.at, 1) > 0.6;
                const width = words.getBoundingClientRect().width || 300;
                const current = rowOf();
                const ways = current ? room.waysOf(current) : [];
                const here = Math.max(0, ways.findIndex((way) => way.here));
                const wanted = here + (dx < 0 ? 1 : -1);
                // A third of the words, never less than 60 pixels: a short reply is a
                // narrow bubble now that its ways are beside it.
                const go = event.type === "pointerup" && (Math.abs(dx) > Math.max(width / 3, 60)
                    || (fast && Math.abs(dx) > 30))
                    && wanted >= 0 && wanted < ways.length;
                if (!go) { settle(0, true); return; }
                settle(dx < 0 ? -width : width, true);
                // The click after a swipe is the swipe's, not the message's tap.
                const swallow = (click) => { click.stopPropagation(); click.preventDefault(); };
                words.addEventListener("click", swallow, {capture: true, once: true});
                setTimeout(() => words.removeEventListener("click", swallow, true), 400);
                Promise.resolve(room.turnVersion(current, wanted)).then(() => settle(0, false),
                                                                         () => settle(0, true));
            };
            words.addEventListener("pointerup", end);
            words.addEventListener("pointercancel", end);
        };

        // -- the strip over the composer ------------------------------------------------- //

        /** Whether this browser shows the strip. */
        Plus.prototype.stripWanted = function () {
            return stored(STRIP_KEY, "0") === "1";
        };

        Plus.prototype.toggleStrip = function () {
            keep(STRIP_KEY, this.stripWanted() ? "0" : "1");
            this.stripKey = "";
            return this.renderStrip(this.view, true);
        };

        /** The strip as the family is now: asked again when the thread, its revision or
         *  its jobs' outputs change, and every few seconds while any branch of it is
         *  still making something (2026-12-29: a picture that ends in another branch
         *  changes nothing in the thread on screen), never while it is hidden. A flick scrolls it
         *  sideways; it holds the browser's Back away from its ends. */
        Plus.prototype.renderStrip = function (view, now) {
            const nodes = this.nodes || {};
            const strip = nodes.strip;
            if (!strip || !view) return Promise.resolve(false);
            const wanted = this.stripWanted() && !this.inLearn(view);
            const plus = this.plusOf(view);
            const selection = view.selection || {};
            nodes.stripToggle.setAttribute("aria-expanded", String(wanted));
            nodes.stripToggle.hidden = !plus.on || this.inLearn(view);
            const shown = wanted && plus.on;
            if (!shown) {
                if (!strip.hidden) this.keepAcross(() => { strip.hidden = true; });
                return Promise.resolve(false);
            }
            const jobs = Object.values(plus.jobs || {}).map((job) => job.id + ":" + ((job.outputs || []).length))
                .join(",");
            // The revision is the thread's own, beside its id: read one level up, it was never
            // there, and a new reply left the strip as it was (2026-12-29).
            const about = (view.conversation && view.conversation.conversation) || {};
            const key = [selection.character, selection.thread, JSON.stringify(about.revision || ""), jobs].join("|");
            if (!now && key === this.stripKey) {
                if (strip.hidden) this.keepAcross(() => { strip.hidden = false; });
                return Promise.resolve(false);
            }
            this.stripKey = key;
            const character = String(selection.character || "");
            const thread = String(selection.thread || "");
            if (!character || !thread) return Promise.resolve(false);
            return api("/strip?character=" + encodeURIComponent(character) + "&thread="
                       + encodeURIComponent(thread)).then((found) => {
                if (this.stripKey !== key) return false;
                this.drawStrip(found.groups || [], character + "|" + thread);
                if (Number(found.pending) > 0) this.stripAgain(key);
                return true;
            }).catch(() => {
                if (this.stripKey === key) this.stripAgain(key);
                return false;
            });
        };

        /** The strip asked once more in a while, unless something else asked meanwhile. */
        Plus.prototype.stripAgain = function (key) {
            clearTimeout(this.stripTimer);
            this.stripTimer = setTimeout(() => {
                if (this.stripKey === key && this.nodes && this.nodes.strip) this.renderStrip(this.view, true);
            }, STRIP_AGAIN_MS);
        };

        /** The strip's groups: a mark for each message of yours (its words when the mouse
         *  rests on it), then what came of it, oldest first. A tap shows one full screen,
         *  moving through all of them, with Go to message; a hold attaches it. Drawn
         *  again only when it changed, and left where it was scrolled unless that was
         *  its end, or it is `whose` another conversation's. */
        Plus.prototype.drawStrip = function (groups, whose) {
            const nodes = this.nodes || {};
            const strip = nodes.strip;
            const store = this.store();
            if (!strip || !store) return;
            const items = [];
            groups.forEach((group) => (group.items || []).forEach((item) => items.push({item, group})));
            const drawn = JSON.stringify([whose, groups]);
            if (drawn === this.stripDrawn && strip.firstChild) {
                if (strip.hidden) this.keepAcross(() => { strip.hidden = false; });
                return;
            }
            this.stripDrawn = drawn;
            const left = strip.scrollLeft;
            const ended = strip.hidden || whose !== this.stripWhose
                || left + strip.clientWidth >= strip.scrollWidth - 8;
            this.stripWhose = whose;
            this.keepAcross(() => {
                while (strip.firstChild) strip.removeChild(strip.firstChild);
                strip.hidden = false;
                if (!items.length) {
                    strip.appendChild(make(this.doc, "span", "strip-empty",
                                           "No pictures or videos in this conversation yet."));
                    return;
                }
                // As the strip is now, not as it was when a tile was tapped.
                this.stripItems = items;
                const list = () => (this.stripWhose === whose ? this.stripItems : items).map(({item}) => ({
                    kind: item.playable ? "video" : "image", url: item.url, key: galleryKey(item),
                    attacher: galleryAttacher(item, {thread_id: item.thread, title: "another branch"}, this),
                    goTo: () => this.goToMessage(item)}));
                groups.forEach((group, place) => {
                    const shown = group.items || [];
                    if (!shown.length) return;
                    const mark = make(this.doc, "span", "strip-turn", String(place + 1));
                    mark.title = String(group.text || "");
                    mark.setAttribute("aria-label", "Your message: " + String(group.text || ""));
                    strip.appendChild(mark);
                    shown.forEach((item) => {
                        const tile = galleryItem(Object.assign({name: (item.kind === "video" ? "video." : "image.")
                            + item.number}, item), store, list, strip);
                        tile.classList.add("strip-tile");
                        tile.setAttribute("role", "listitem");
                        pressHolds(tile, () => {
                            const found = galleryAttacher(item, {thread_id: item.thread, title: "another branch"}, this);
                            return found.attach({nodes: {media: tile.querySelector("img")}});
                        });
                        strip.appendChild(tile);
                    });
                });
                strip.scrollLeft = ended ? strip.scrollWidth : left;
            });
            if (viewing && viewing.place === strip) viewing.refresh();
        };

        /** Go to message, from the strip and the Gallery: the thread it appeared in, that reply's version shown, and the
         *  message in view. */
        Plus.prototype.goToMessage = function (item) {
            const store = this.store();
            const selection = (this.view && this.view.selection) || {};
            const character = String(selection.character || "");
            const thread = String(item.thread || "");
            const index = Number(item.index);
            const version = item.version === undefined ? null : Number(item.version) || 0;
            const from = String(selection.thread || "");
            const until = Date.now() + GO_WAIT_MS;
            const show = () => {
                const transcript = this.nodes && this.nodes.transcript;
                const on = String((this.view && this.view.selection && this.view.selection.thread) || "");
                if (thread && (on !== thread || !transcript
                               || !transcript.querySelector('[data-row="' + index + '"]'))) {
                    // Not drawn yet: a long thread, or a remote connection. Given up when
                    // the reader went elsewhere meanwhile, or it never comes.
                    if ((on === thread || on === from) && Date.now() < until) setTimeout(show, 100);
                    return;
                }
                const messages = (this.view && this.view.conversation && this.view.conversation.messages) || [];
                const row = messages.find((one) => Number(one.index) === index);
                if (row && row.role === "assistant" && version !== null && (Number(row.active) || 0) !== version) {
                    this.turnThere(index, String((this.view.selection && this.view.selection.thread) || ""), version);
                }
                const node = transcript && transcript.querySelector('[data-row="' + index + '"]');
                if (node && typeof node.scrollIntoView === "function") {
                    this.following = false;
                    node.scrollIntoView({block: "center"});
                }
            };
            if (!thread || thread === String(selection.thread || "") || !store
                || typeof store.select !== "function") {
                show();
                return Promise.resolve(true);
            }
            this.plusThreads.add(thread);
            keep(ROOM_THREAD_KEY + character, thread);
            return this.moveTo(character, thread).then(() => {
                setTimeout(show, 120);
                return true;
            });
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
                        return true;
                    });
            }).catch((error) => {
                this.pending = null;
                this.tell(failure(error, "That could not be changed."), "warn");
                if (this.view) this.render(this.view);
                return false;
            });
        };

        /** The character's Conversation+ threads: the room's bank. Asked again when
         *  `force`, else once a character -- and not again for a few seconds after
         *  an answer that did not come. */
        Plus.prototype.loadPlusThreads = function (force) {
            const view = this.view;
            const character = String((view && view.selection && view.selection.character) || "");
            if (!character || this.plusAsking === character) return Promise.resolve(false);
            if (!force && (character === this.plusLoaded || Date.now() - this.plusFailed < 5000)) {
                return Promise.resolve(false);
            }
            this.plusAsking = character;
            return api("/threads?character=" + encodeURIComponent(character)).then((found) => {
                if (this.plusAsking === character) this.plusAsking = "";
                const now = String((this.view && this.view.selection && this.view.selection.character) || "");
                if (now !== character) return false;
                this.plusThreads = new Set((found.threads || []).map(String));
                this.plusListed = Array.isArray(found.listed) ? found.listed
                    : (found.threads || []).map((id) => ({thread_id: String(id), title: ""}));
                this.plusLoaded = character;
                threadsAhead(this.store(), onePerFamily(this.plusListed, ""));
                this.headKey = "";
                if (this.view) this.render(this.view);
                return true;
            }).catch(() => {
                if (this.plusAsking === character) this.plusAsking = "";
                this.plusFailed = Date.now();
                return false;
            });
        };

        /** Another of the room's threads: the room's alone, LLM Studio's tab left where
         *  it is -- the two are banks apart. */
        Plus.prototype.chooseThread = function (thread) {
            const store = this.store();
            const view = this.view;
            if (!store || !view || !thread || thread === (view.selection && view.selection.thread)) return;
            store.select(String((view.selection && view.selection.character) || ""), thread);
        };

        /** A new thread, one of Conversation+'s from the start. */
        Plus.prototype.newThread = function () {
            const store = this.store();
            const view = this.view || (store && typeof store.snapshot === "function" ? store.snapshot() : null);
            const character = String((view && view.selection && view.selection.character) || "");
            if (!store || !character) {
                this.tell("Choose who you are talking to in LLM Studio's Conversation first.", "warn");
                return Promise.resolve(false);
            }
            this.tell("Starting a new Conversation+ thread with " + character + "…", "info");
            return Promise.resolve(store.createThread(character, {plus: true})).then((outcome) => {
                if (!outcome || !outcome.ok) {
                    this.tell((outcome && outcome.error && outcome.error.message)
                        || "A new thread could not be started.", "warn");
                    return false;
                }
                const made = outcome.resulting_conversation || {};
                const thread = String(made.thread_id || "");
                if (thread) {
                    this.plusThreads.add(thread);
                    keep(ROOM_THREAD_KEY + character, thread);
                }
                this.loadPlusThreads(true);
                this.tell("New Conversation+ thread with " + character + ".", "info");
                if (this.nodes.input) {
                    try {
                        this.nodes.input.focus({preventScroll: true});
                    } catch (error) { /* fine */ }
                }
                return true;
            }).catch((error) => {
                this.tell(failure(error, "A new thread could not be started."), "warn");
                return false;
            });
        };

        // -- the @ list -------------------------------------------------------------------- //

        /** The composer's own @ list: `{input, list, at, rows, index, title, editing}` --
         *  the text box, the list drawn for it, the word it is open for, its rows, the one
         *  the keys are on and the line over them. `editing` is the message a box edits,
         *  null for the composer's. */
        Plus.prototype.atRoom = function () {
            if (!this.atOwn) this.atOwn = {at: null, rows: [], index: 0, title: null, editing: null};
            this.atOwn.input = this.nodes.input;
            this.atOwn.list = this.nodes.list;
            return this.atOwn;
        };

        /** The tokens of the message's uploads that have arrived: what an
         *  @object.info.attach of one of them is read from, for the LoRAs it can load. */
        Plus.prototype.uploadTokens = function (box) {
            // An edited message keeps the pictures it has, and takes no upload.
            if (box && box.editing) return [];
            const store = this.store();
            if (!store || typeof store.draft !== "function" || !this.view) return [];
            const draft = store.draft(draftKeyOf(this.view));
            return draft ? attachedTo(draft).filter((one) => one && one.state === "ready" && one.token)
                .map((one) => String(one.token)) : [];
        };

        /** The list read again for the word before the caret, in `given`'s box or the
         *  composer's. */
        Plus.prototype.updateAt = function (given) {
            const box = given || this.atRoom();
            const input = box.input;
            if (!input || box.gone) return;
            const again = () => this.updateAt(box);
            // In Learn's conversation an @ name is a word asked about.
            if (this.inLearn()) {
                this.closeAt(box);
                return;
            }
            const caret = input.selectionStart === undefined || input.selectionStart === null
                ? input.value.length : input.selectionStart;
            // @media, @image and @video are the conversation's own list, with
            // its pictures (mc_media.js): this list stands aside for them.
            const media = window.mcMedia;
            const comparing = this.comparing(box);
            if (!comparing && media && typeof media.query === "function" && media.query(input.value, caret)) {
                this.closeAt(box);
                return;
            }
            const found = atQuery(input.value, caret);
            if (!found) {
                this.closeAt(box);
                return;
            }
            if (comparing && this.view && this.compareAt(box, found, input.value, again)) return;
            if (!catalog.at) loadCatalog(false).then(again).catch(() => null);
            // Forge's LoRAs the macros the message goes to can load: asked for with the
            // message, its uploads among it, and again when what it names changes.
            // An "@" typed after a LoRA gives it a strength: the strength it is added at
            // unless you type another is offered first.
            const before = found.query ? null : LORA_BEFORE.exec(input.value.slice(0, found.start));
            const model = loraModelOf(found.query, before);
            const loraKey = this.view ? loraKeyOf(this.view, input.value, this.uploadTokens(box), box.editing, model)
                : null;
            const offered = lorasFor(loraKey);
            const strength = strengthRow(before, offered);
            const loraing = found.query.indexOf(LORA_WORD + ".") === 0;
            if ((loraing || before) && this.view
                && (loraFiles.key !== loraKey || Date.now() - loraFiles.at >= CATALOG_FRESH_MS)) {
                loadLoras(this.view, input.value, this.uploadTokens(box), box.editing, model).then(again)
                    .catch(() => null);
            }
            if (loraing) {
                const loras = loraMatches(found.query, offered, loraFiles.fallback);
                const rows = loras.length ? likeliest(loras).reverse() : [loraNote(loraKey)];
                // The models' own lists: farthest from the box, but for one typed in full.
                const models = loraModelRows(found.query);
                const typed = models.length === 1 && models[0].name === found.query + ".";
                this.showAt(box, found, typed ? rows.concat(models) : models.concat(rows),
                            model ? {text: LORA_MODELS[model] + " LoRAs",
                                     side: loraFiles.key === loraKey && loraFiles.for.length
                                         ? "for " + loraFiles.for.map((name) => "@" + name).join(", ") : ""}
                                : null);
                return;
            }
            const wild = wildcardMatches(found.query, wildcardNames.names);
            const objecting = found.query.indexOf(OBJECT_WORD + ".") === 0;
            const objectWildcards = found.query.indexOf(OBJECT_WORD + "." + WILDCARD_WORD + ".") === 0;
            if ((found.query.indexOf(WILDCARD_WORD + ".") === 0 || objectWildcards)
                && Date.now() - wildcardNames.at >= CATALOG_FRESH_MS) {
                loadWildcards().then(again).catch(() => null);
            }
            if (objecting && !objectWildcards && Date.now() - objectFiles.at >= CATALOG_FRESH_MS) {
                loadObjects().then(again).catch(() => null);
            }
            // What you attached in this thread, for "@object.info.attach.": the message
            // being written's own, then the thread's, asked for again a while after.
            const key = attachedKeyOf(this.view, box.editing);
            if (objecting && !objectWildcards && this.view
                && (attachedFiles.key !== key || Date.now() - attachedFiles.at >= CATALOG_FRESH_MS)) {
                loadAttached(this.view, box.editing).then(again).catch(() => null);
            }
            const store = this.store();
            const mine = objecting ? attachments(store && !box.editing && typeof store.draft === "function"
                                                     ? store.draft(key) : null,
                                                 attachedFiles.key === key ? attachedFiles.rows : []) : [];
            const things = objectMatches(found.query, objectFiles.objects, wildcardNames.names, mine);
            if (DEEP_WORD.indexOf(found.query.slice(0, DEEP_WORD.length).toLowerCase()) === 0
                && (!spatialState.at || Date.now() - spatialState.at >= SPATIAL_FRESH_MS)) {
                loadSpatial(false).then(again).catch(() => null);
            }
            const loraWord = loraMatches(found.query, [], loraFiles.fallback).concat(
                deepMatches(found.query), tokenMatches(found.query),
                upscaleMatches(found.query, allReferences(this.view, this.cards ? this.cards.jobs : new Map())),
                editMatches(found.query, this.cards ? this.cards.jobs : new Map()),
                loraCompare() ? loraCompare().wordRow(found.query) : [],
                boxEditor() ? boxEditor().wordRow(found.query) : [],
                inspector() ? inspector().rows(found.query, allReferences(this.view,
                                               this.cards ? this.cards.jobs : new Map())) : []);
            const naming = found.query.indexOf(WILDCARD_WORD + ".") === 0;
            // The manager opens under the editor's dialog: it is the composer's alone.
            const manage = naming && !box.editing && wildcardManager() ? [wildcardManageRow(wildcardNames.names)] : [];
            if (this.view && historyStale(this.view)) {
                loadHistory(this.view).then(again).catch(() => null);
            }
            // Most likely first (`likeliest`), and drawn the other way up: the likeliest
            // nearest the box, where the keys start (2026-12-15).
            // The words that go on to a name -- @forge.lora., @deepvision, @object.,
            // @wildcard. -- always have their row.
            const words = loraWord.concat(things, wild);
            const rows = (objecting ? likeliest(things)
                : naming ? likeliest(wild).slice(0, AT_MOST - manage.length).concat(manage)
                    : likeliest(likeliest(atMatches(found.query, catalog.macros,
                                                    referencesOf(this.view, this.cards ? this.cards.jobs : new Map()),
                                                    true)).slice(0, AT_MOST - words.length).concat(words))
            ).reverse();
            if (strength) rows.push(strength);
            // What saves a macro and sends nothing is a message of its own, never an edit.
            this.showAt(box, found, box.editing
                ? rows.filter((row) => row.kind !== "macro-new" && row.kind !== "macro-update") : rows);
        };

        /** In a message with @lora.compare, the list of what it can compare: your macros of
         *  Forge's and this conversation's pictures, only those of the model of the one it
         *  names already. False for a word the list has nothing for, which is another
         *  tool's. */
        Plus.prototype.compareAt = function (box, found, text, again) {
            // @bbox's list is drawn the same way, of the pictures that have boxes.
            const editor = boxEditor();
            const boxes = !!(editor && editor.opening(text));
            const compare = boxes ? editor : loraCompare();
            // The word itself, being typed or changed, is the list's own row.
            if (found.query && compare.wordRow(found.query).length) return false;
            const tokens = this.uploadTokens(box);
            const held = box.editing ? pictureRefs(box.editing)
                : this.cards ? this.cards.attachedRefs().filter((ref) => !ref.thread) : [];
            const key = compareKeyOf(this.view, text, found.start, tokens, held) + (boxes ? " " : "");
            if (compareFiles.key !== key || Date.now() - compareFiles.at >= CATALOG_FRESH_MS) {
                loadCompare(this.view, key, tokens, held, boxes).then(again).catch(() => null);
            }
            if (compareFiles.key !== key) {
                this.showAt(box, found, [{name: "", kind: "note", label: boxes
                    ? "Reading which pictures have boxes\u2026" : "Reading what can be compared\u2026"}]);
                return true;
            }
            if (compareFiles.error) {
                this.showAt(box, found, [{name: "", kind: "note", label: compareFiles.error}]);
                return true;
            }
            // Two are named already: there is nothing more to add.
            if (compareFiles.found.full || (compareFiles.found.picture && compareFiles.found.macro)) {
                this.closeAt(box);
                return true;
            }
            const rows = compare.offeredRows(found.query, compareFiles.found);
            if (!rows.length) {
                if (found.query) return false;
                rows.push({name: "", kind: "note", label: boxes ? "No picture here was made from boxes yet."
                    : compareFiles.found.with
                    ? "Nothing else here is " + compareFiles.found.label + "."
                    : "You have no macro of Forge's yet: press Macros\u2026 to make one."});
            }
            this.showAt(box, found, rows, compare.offeredTitle(compareFiles.found));
            return true;
        };

        /** The list drawn with `rows` for the @ word `found`, or put away when there are
         *  none; `title`, `{text, side}`, over them. */
        Plus.prototype.showAt = function (box, found, rows, title) {
            box.title = title || null;
            if (!rows.length) {
                this.closeAt(box);
                return;
            }
            // A list drawn for another word, or new rows, starts on the likeliest: the
            // last, nearest the box.
            const same = box.at && box.at.query === found.query && box.rows.length === rows.length
                && box.rows.every((row, at) => row.name === rows[at].name && row.kind === rows[at].kind);
            box.at = found;
            box.rows = rows;
            box.index = same ? Math.min(box.index, rows.length - 1) : rows.length - 1;
            this.drawAt(box);
        };

        Plus.prototype.drawAt = function (box) {
            const list = box.list;
            const doc = this.doc;
            while (list.firstChild) list.removeChild(list.firstChild);
            if (box.title) {
                const title = make(doc, "div", "at-title");
                title.setAttribute("aria-hidden", "true");
                title.appendChild(make(doc, "span", "", box.title.text));
                title.appendChild(make(doc, "span", "", box.title.side));
                list.appendChild(title);
            }
            box.rows.forEach((row, at) => {
                const node = make(doc, "div", "at-row" + (row.kind === "reference" ? " reference" : "")
                    + (row.kind === "wildcard-manage" ? " manage" : "")
                    + (row.kind === "lora" || row.kind === "attached" || row.kind === "compare" ? " named" : "")
                    + (row.kind === "note" ? " note" : ""));
                node.setAttribute("role", "option");
                node.setAttribute("data-at", String(at));
                node.setAttribute("aria-selected", String(at === box.index));
                if (row.kind === "note") node.setAttribute("aria-disabled", "true");
                if (row.kind === "lora") {
                    // A LoRA's picture beside its name (2026-12-11: "the lora search, just
                    // like @image, should show the lora thumbnail next to its name in the pop
                    // up list"); its initials where it has none, or while it comes.
                    const shown = loraShown.get(row.picture);
                    if (shown) {
                        const thumb = make(doc, "img", "at-thumb");
                        thumb.alt = "";
                        thumb.src = shown;
                        node.appendChild(thumb);
                    } else {
                        const slot = make(doc, "span", "at-thumb at-initials", row.initials || "");
                        slot.setAttribute("aria-hidden", "true");
                        node.appendChild(slot);
                        if (row.picture) {
                            loraPicture(row.picture).then((made) => {
                                if (!slot.parentNode) return;
                                const thumb = make(doc, "img", "at-thumb");
                                thumb.alt = "";
                                thumb.src = made;
                                slot.parentNode.replaceChild(thumb, slot);
                            }, () => undefined);
                        }
                    }
                } else if (row.preview) {
                    // A picture on the message being written: the page's own copy of it.
                    const thumb = make(doc, "img", "at-thumb");
                    thumb.alt = "";
                    thumb.src = row.preview;
                    node.appendChild(thumb);
                } else if (row.picture) {
                    // A small copy of an object's picture, or of a video's first frame,
                    // fetched with the conversation's key and kept by its store.
                    const thumb = make(doc, "img", "at-thumb");
                    thumb.alt = "";
                    node.appendChild(thumb);
                    const store = this.store();
                    if (store && typeof store.picture === "function") {
                        Promise.resolve(store.picture(row.picture)).then((made) => {
                            if (thumb.parentNode) thumb.src = made;
                        }, () => {
                            if (thumb.parentNode) thumb.parentNode.removeChild(thumb);
                        });
                    }
                } else if (row.kind === "compare") {
                    // A macro has no picture of its own.
                    const slot = make(doc, "span", "at-thumb at-initials", "@");
                    slot.setAttribute("aria-hidden", "true");
                    node.appendChild(slot);
                }
                if (row.kind === "lora" || row.kind === "attached" || row.kind === "compare") {
                    // A file's name and what it is, a line each: a name can be long.
                    const words = make(doc, "span", "at-words");
                    words.appendChild(make(doc, "span", "at-name", row.label
                        || (row.kind === "compare" ? "@" : "") + row.name));
                    if (row.detail) words.appendChild(make(doc, "span", "at-detail", row.detail));
                    node.appendChild(words);
                } else {
                    node.appendChild(make(doc, "span", "at-name", row.label || "@" + row.name));
                    if (row.detail) node.appendChild(make(doc, "span", "at-detail", row.detail));
                }
                list.appendChild(node);
            });
            list.hidden = false;
            if (box.place) box.place();
            const chosen = list.querySelector("[data-at=\"" + box.index + "\"]");
            if (chosen && typeof chosen.scrollIntoView === "function") {
                try {
                    chosen.scrollIntoView({block: "nearest"});
                } catch (error) { /* fine */ }
            }
        };

        Plus.prototype.closeAt = function (given) {
            const box = given || this.atRoom();
            box.at = null;
            box.rows = [];
            box.index = 0;
            const list = box.list;
            if (list && !list.hidden) {
                list.hidden = true;
                while (list.firstChild) list.removeChild(list.firstChild);
            }
        };

        /** The list's keys, on the composer's capture phase so they come before its
         *  Enter, which sends. */
        Plus.prototype.atKey = function (event, given) {
            const box = given || this.atRoom();
            if (!box.at || !box.rows.length || event.isComposing) return;
            const take = () => {
                event.preventDefault();
                event.stopPropagation();
            };
            if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                take();
                const step = event.key === "ArrowDown" ? 1 : -1;
                box.index = (box.index + step + box.rows.length) % box.rows.length;
                this.drawAt(box);
            } else if ((event.key === "Enter" && !event.shiftKey) || event.key === "Tab") {
                // A note offers nothing to choose: Enter sends, as it would with no list.
                const row = box.rows[box.index];
                if (row && row.kind === "note") {
                    this.closeAt(box);
                    return;
                }
                take();
                this.chooseAt(box.index, box);
            } else if (event.key === "Escape") {
                take();
                this.closeAt(box);
            }
        };

        Plus.prototype.chooseAt = function (index, given) {
            const box = given || this.atRoom();
            const row = box.rows[index];
            const found = box.at;
            const input = box.input;
            if (!row || !found || !input) return;
            if (row.kind === "note") {
                this.closeAt(box);
                return;
            }
            if (row.kind === "wildcard-manage") {
                // The manager opens over the room; what is typed stays as it is, and the
                // names are asked for again at the next "@wildcard.", so a file added
                // there is offered at once.
                this.closeAt(box);
                wildcardNames.at = 0;
                const manager = wildcardManager();
                if (manager) manager.open();
                return;
            }
            const caret = input.selectionStart === undefined || input.selectionStart === null
                ? input.value.length : input.selectionStart;
            const after = input.value.slice(caret);
            // "@wildcard.", "@object." and "@forge.lora." go on to a name: no space after
            // them, and the list stays. An object's name is put in whole, spaces and all; a
            // LoRA's and an attachment's in quotes where it holds a space (`written`), as
            // its full name however little of it was typed.
            const going = row.kind === "wildcard-word" || row.kind === "object-word" || row.kind === "lora-word"
                || row.kind === "tool-word";
            const word = "@" + row.name + (going || after.charAt(0) === " " ? "" : " ");
            input.value = input.value.slice(0, found.start) + word + after;
            const at = found.start + word.length;
            try {
                input.setSelectionRange(at, at);
            } catch (error) { /* fine */ }
            this.closeAt(box);
            // The input event draws the list again: after "@wildcard.", the names.
            input.dispatchEvent(new Event("input", {bubbles: true}));
            try {
                input.focus({preventScroll: true});
            } catch (error) { /* fine */ }
        };

        // -- the conversation's text sizes ------------------------------------------- //
        //
        // The room's Aa, as the panel's (2026-12-11: "text resize sliders (conversation
        // text and input text)" for Conversation+): two sliders drawn by
        // javascript/mc_text_size.js, Messages and Typing, 12 to 40 pixels, kept in this
        // browser for the room alone -- view "plus", beside the panel's and LLM Studio's.
        // Each is a custom property on the room's shell that ROOM_STYLE reads over the
        // Settings page's Conversation text size, and that over the theme's; a size not
        // chosen writes nothing. They are drawn between the messages and the composer, in
        // the room's flow, so both follow them as they move, and put away by Aa again, a
        // press anywhere else, or Escape.

        const SIZE_VIEW = "plus";
        const SIZE_KINDS = ["messages", "typing"];
        const SIZE_VARIABLE = {messages: "--mc-plus-message-size", typing: "--mc-plus-typing-size"};

        function textSizer() {
            const sizes = window.mcTextSize;
            return sizes && typeof sizes.kept === "function" && typeof sizes.rows === "function"
                ? sizes : null;
        }

        /** One size onto the room; 0 gives it back to the Settings page, then the theme. */
        Plus.prototype.applyTextSize = function (kind, size) {
            const shell = this.nodes.shell;
            const name = SIZE_VARIABLE[kind];
            if (!shell || !name) return;
            if (size) shell.style.setProperty(name, size + "px");
            else shell.style.removeProperty(name);
        };

        /** The sizes this browser keeps for the room, as the room is built. Nothing is
         *  fitted here: a room built out of sight has no height to fit to. */
        Plus.prototype.applyTextSizes = function () {
            const sizes = textSizer();
            if (!sizes) return;
            SIZE_KINDS.forEach((kind) => this.applyTextSize(kind, sizes.kept(SIZE_VIEW, kind)));
        };

        /** A slider moved, or Reset: the size, and a box as tall as its words at it. */
        Plus.prototype.resizeText = function (kind, size) {
            this.applyTextSize(kind, size);
            if (kind === "typing") this.grow();
        };

        /** What the room shows now, for a slider with nothing kept. */
        Plus.prototype.drawnTextSize = function (kind) {
            const nodes = this.nodes;
            const node = kind === "typing" ? nodes.input
                : (nodes.transcript && nodes.transcript.querySelector(".bubble")) || nodes.transcript;
            const win = (this.doc && this.doc.defaultView) || window;
            if (!node || typeof win.getComputedStyle !== "function") return 0;
            return Math.round(parseFloat(win.getComputedStyle(node).fontSize)) || 0;
        };

        /** Aa: the sliders shown, or put away. */
        Plus.prototype.toggleTextSizes = function () {
            if (this.textSizes) {
                this.closeTextSizes(true);
                return false;
            }
            return this.openTextSizes();
        };

        Plus.prototype.openTextSizes = function () {
            const sizes = textSizer();
            const nodes = this.nodes;
            const doc = this.doc;
            const aa = nodes.textSize;
            if (!sizes || !doc || !aa || !nodes.composer || this.textSizes) return false;
            const box = make(doc, "div", "text-sizes");
            box.setAttribute("role", "dialog");
            box.setAttribute("aria-label", "Text size");
            box.appendChild(sizes.rows({
                view: SIZE_VIEW, kinds: SIZE_KINDS,
                apply: (kind, size) => this.resizeText(kind, size),
                drawn: (kind) => this.drawnTextSize(kind),
            }));
            nodes.composer.parentNode.insertBefore(box, nodes.composer);
            // Heard on the page, as the room's own presses reach it: a press's path says
            // whether it was on the sliders or on Aa, where its target is only the room.
            const along = (event) => (typeof event.composedPath === "function"
                ? event.composedPath() : [event.target]);
            const outside = (event) => {
                const path = along(event);
                if (path.indexOf(box) === -1 && path.indexOf(aa) === -1) this.closeTextSizes(false);
            };
            // Escape, while the keyboard is in the room: the keyboard back on Aa when it
            // was on the sliders. A sheet over the page and the @ list take theirs first.
            const keyed = (event) => {
                if (event.key !== "Escape" || event.isComposing || !this.room) return;
                if (along(event).indexOf(this.room) === -1) return;
                const sheets = window.mcSheet;
                if (sheets && typeof sheets.isOpen === "function" && sheets.isOpen()) return;
                if (this.atRoom().at) return;
                event.preventDefault();
                event.stopPropagation();
                const active = this.root && this.root.activeElement;
                this.closeTextSizes(!!active && (box.contains(active) || active === aa));
            };
            doc.addEventListener("pointerdown", outside, true);
            doc.addEventListener("keydown", keyed, true);
            const undo = () => {
                doc.removeEventListener("pointerdown", outside, true);
                doc.removeEventListener("keydown", keyed, true);
            };
            // The room's close takes them away with the rest of its listeners.
            this.listeners.push(undo);
            this.textSizes = {box, undo};
            aa.setAttribute("aria-expanded", "true");
            const first = box.querySelector("input");
            if (first && typeof first.focus === "function") first.focus();
            return true;
        };

        /** Put the sliders away; `refocus` when the keyboard was on them, so it goes back
         *  to Aa. */
        Plus.prototype.closeTextSizes = function (refocus) {
            const shown = this.textSizes;
            if (!shown) return false;
            this.textSizes = null;
            shown.undo();
            this.listeners = this.listeners.filter((undo) => undo !== shown.undo);
            if (shown.box.parentNode) shown.box.parentNode.removeChild(shown.box);
            const aa = this.nodes.textSize;
            if (aa) {
                aa.setAttribute("aria-expanded", "false");
                if (refocus && typeof aa.focus === "function") aa.focus();
            }
            return true;
        };

        PlusClass = Plus;
        return Plus;
    }

    // -- the room's own style (in its shadow root, after the studio's and the cards') ------------- //

    /** Learn's conversation's id (mc_plus_learn.LEARN_ID): a thread no list shows. */
    const LEARN_ID = ".learn";
    const START_OVER = "Start over";
    const MOST_PICTURES = 8;
    const MORE_TITLE = "More: BBox, Pin, Branches, Gallery, Macros…, Learn and the model";
    const PLACEHOLDER = "Message…  @ for a macro";
    const LEARN_WORDS_ONLY = "Learn's conversation takes words only. Ask in words, or go back to your "
        + "thread to send a picture or a video.";

    // The @ list's own rules: in the room, and over the message editor's box.
    const AT_STYLE = [
        ".atlist { flex: 0 0 auto; max-height: min(18em, 40vh); overflow-y: auto; border-radius: 10px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-primary, Canvas); }",
        ".at-row { display: flex; align-items: baseline; gap: 8px; min-height: 34px; padding: 6px 10px;",
        "  cursor: pointer; }",
        ".at-row[aria-selected=\"true\"] { background: var(--background-fill-secondary, transparent);",
        "  box-shadow: inset 3px 0 0 var(--color-accent, currentColor); }",
        ".at-name { font-weight: 600; white-space: nowrap; }",
        // An object's small picture, before its name.
        ".at-thumb { flex: 0 0 auto; align-self: center; width: 28px; height: 28px; object-fit: cover;",
        "  border-radius: 6px; background: var(--background-fill-secondary, transparent); }",
        ".at-row.reference .at-name { font-weight: 500; }",
        // A LoRA's or an attachment's row: its picture, then its name over what it is.
        ".at-row.named { align-items: center; }",
        ".at-row.named .at-thumb { width: 40px; height: 40px; }",
        ".at-words { display: flex; flex-direction: column; min-width: 0; }",
        ".at-words .at-name { overflow: hidden; text-overflow: ellipsis; }",
        ".at-initials { display: inline-flex; align-items: center; justify-content: center;",
        "  font-size: 0.75em; font-weight: 600; color: var(--body-text-color-subdued, inherit); }",
        ".at-row.note { cursor: default; color: var(--body-text-color-subdued, inherit); }",
        ".at-row.note .at-name { font-weight: 500; white-space: normal; }",
        // The Wildcards manager's row stands apart from the names it lists.
        ".at-row.manage { border-top: 1px solid var(--border-color-primary, currentColor); }",
        ".at-row.manage .at-name { font-weight: 500; color: var(--color-accent, inherit); }",
        ".at-title { display: flex; justify-content: space-between; gap: 12px; padding: 8px 10px; font-size: 0.85em;",
        "  color: var(--body-text-color-subdued, inherit);",
        "  border-bottom: 1px solid var(--border-color-primary, currentColor); }",
        ".at-detail { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;",
        "  font-size: 0.85em; color: var(--body-text-color-subdued, inherit); }",
    ].join("\n");

    // The same over the message editor's box, in its dialog (`editTools`).
    const EDIT_AT_STYLE = [
        AT_STYLE,
        ".atlist { position: fixed; z-index: 1050; box-sizing: border-box; font: inherit;",
        "  color: var(--body-text-color, CanvasText); box-shadow: 0 6px 24px rgba(0, 0, 0, 0.28); }",
    ].join("\n");

    const ROOM_STYLE = [
        AT_STYLE,
        ".studio.plus { gap: 6px; }",
        // In the Conversation tab's column, drawn as it draws its messages, from the
        // Settings page's Model Chain: Forge Assistant (2026-12-11: "why is the
        // conversation+ view so wide? Let's make it the same width as the normal
        // conversation view"): its column width, message bubble width, text size and
        // density, each a custom property on the page's root -- which crosses this shadow
        // root where the stylesheet's rules do not -- and the Conversation tab's own
        // numbers where the page has none. All of the room is in the column, centred:
        // its head, the bar, the banner, the transcript, the @ list and the composer.
        ".studio.plus { width: 100%; max-width: var(--mc-llm-column, 820px); margin-left: auto;",
        "  margin-right: auto; }",
        ".studio.plus .transcript { gap: var(--forge-assistant-message-gap, 8px); }",
        // The top bar over the conversation (`wireBar`): the head and the switches, slid
        // up out of sight while the conversation is at its end, back as the reader scrolls
        // up. The conversation keeps its height above its first message, so the first
        // message is never under it.
        // Half the studio's fade at the conversation's foot (2026-12-26: "lets reduce the
        // height of the conversation+ fad on top and bottom. Reduce it by half"), and none at
        // its top, nor a shadow under the bar (2026-12-27: "remove the entire top gradient
        // shadow that we have fading in from the top of the conversation+").
        ".studio.plus { --fade: 9px; }",
        ".studio.plus .transcript {",
        "  -webkit-mask-image: linear-gradient(to top, transparent 0, #000 var(--fade, 18px));",
        "  mask-image: linear-gradient(to top, transparent 0, #000 var(--fade, 18px)); }",
        ".studio.plus .stage { overflow: hidden; }",
        ".studio.plus .transcript { padding-top: calc(var(--topbar-h, 0px) + var(--fade, 18px)); }",
        ".topbar { position: absolute; z-index: 4; top: 0; left: 0; right: 0; display: flex;",
        "  flex-direction: column; gap: 6px; padding: 6px 0 8px;",
        "  background: var(--background-fill-primary, Canvas);",
        "  border-bottom: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  border-radius: 0 0 14px 14px;",
        "  transform: translateY(calc(-100% - 16px)); visibility: hidden;",
        "  transition: transform 0.2s ease, visibility 0s linear 0.2s; }",
        ".topbar[data-open=\"1\"] { transform: none; visibility: visible;",
        "  transition: transform 0.2s ease, visibility 0s linear 0s; }",
        "@media (prefers-reduced-motion: reduce) { .topbar, .topbar[data-open=\"1\"] { transition: none; } }",
        // LLM Studio's ☰ and model chip, drawn as the head's other buttons.
        ".llm { flex: 0 0 auto; height: 32px; padding: 0 10px; white-space: nowrap; cursor: pointer;",
        "  border-radius: 999px; border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  background: var(--button-secondary-background-fill, transparent); }",
        // One line, and two where the room is narrow: batch, reroll, count and the LoRAs go
        // under the thread list, and New thread is a +.
        ".topbar { container-type: inline-size; }",
        ".head > .llm-menu, .head > .plus-settings, .head > .more { width: 32px; padding: 0; text-align: center; }",
        ".head > .plus-settings { font-size: 1.05em; margin-left: auto; }",
        ".head > .more { position: relative; font-weight: 700; }",
        // BBox on, or a macro pinned: a dot in the accent.
        ".head > .more.set::after { content: \"\"; position: absolute; top: 4px; right: 4px; width: 7px; height: 7px;",
        "  border-radius: 999px; background: var(--color-accent, currentColor); }",
        ".manage-threads { display: flex; align-items: center; gap: 8px; flex: 1 1 140px; min-width: 0;",
        "  height: 32px; padding: 0 10px; text-align: left; cursor: pointer; border-radius: 8px;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  background: var(--input-background-fill, transparent); }",
        ".thread-name { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }",
        ".thread-more { flex: 0 0 auto; width: 7px; height: 7px; margin: -4px 2px 0 0; transform: rotate(45deg);",
        "  border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; opacity: 0.7; }",
        "@container (max-width: 760px) {",
        "  .head { flex-wrap: wrap; }",
        "  .head > .plusbar { order: 1; flex: 1 1 100%; }",
        "  .head > .fresh { width: 32px; padding: 0; }",
        "  .fresh-word { display: none; }",
        "  .head > .fresh::before { content: \"+\"; font-size: 1.3em; line-height: 1; } }",
        // On a phone the second line gives up its × and the LoRAs' name, so it stays one.
        "@container (max-width: 460px) { .batch-times, .loras-word { display: none; } }",
        ".more-menu { position: absolute; z-index: 1; top: calc(100% - 2px); right: 0; display: flex; flex-direction: column;",
        "  gap: 2px; min-width: min(230px, 100%); max-width: 100%; overflow-y: auto; overscroll-behavior: contain; padding: 6px;",
        "  background: var(--background-fill-primary, Canvas); border-radius: 12px;",
        "  border: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4));",
        "  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4); }",
        ".more-menu .who { max-width: none; padding: 2px 10px 4px; font-size: 0.85em;",
        "  color: var(--body-text-color-subdued, inherit); }",
        ".more-menu .who:empty { display: none; }",
        ".more-set { display: flex; flex-direction: column; gap: 4px; padding: 2px 10px 8px; margin-bottom: 4px;",
        "  border-bottom: 1px solid var(--border-color-primary, rgba(128, 128, 128, 0.4)); }",
        ".learning .more-set { display: none; }",
        ".more-set .switch { justify-content: space-between; flex-direction: row-reverse; }",
        ".more-set .pin { justify-content: space-between; }",
        ".more-menu > button { height: auto; min-height: 36px; padding: 0 10px; text-align: left; border: 0;",
        "  border-radius: 8px; background: transparent; }",
        ".more-menu > button:hover, .more-menu > button:focus-visible { background: var(--background-fill-secondary, transparent); }",
        ".studio.plus .bubble { max-width: var(--forge-assistant-bubble, 75%);",
        "  padding: var(--forge-assistant-bubble-padding, 0.5em 0.85em);",
        "  font-size: var(--mc-plus-message-size, var(--forge-assistant-text, inherit)); }",
        "@media (max-width: 480px) {",
        "  .studio.plus .bubble { max-width: max(var(--forge-assistant-bubble, 75%), 90%); } }",
        // What you type: the room's own size (Aa) over the Settings page's, and at the
        // page's own size never under 16 pixels, because a phone zooms the page for a
        // smaller box -- the panel's rule, and LLM Studio's.
        ".studio.plus .input { font-size: var(--mc-plus-typing-size,",
        "  var(--forge-assistant-text, max(16px, 1em))); }",
        // Aa after the paperclip, lit while its sliders are up, and the sliders between
        // the messages and the composer: their rows are javascript/mc_text_size.js's,
        // whose rules in the stylesheet cannot reach in here, so they are said again.
        ".text-size { flex: 0 0 auto; width: 38px; height: 38px; padding: 0; font-weight: 600;",
        "  cursor: pointer; border-radius: 999px; border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".text-size[aria-expanded=\"true\"] { border-color: var(--color-accent, currentColor);",
        "  box-shadow: inset 0 0 0 1px var(--color-accent, currentColor); }",
        ".text-sizes { flex: 0 0 auto; padding: 0.45em 0.65em; border-radius: var(--radius-lg, 10px);",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-primary, transparent); }",
        ".mc-text-size { display: flex; flex-direction: column; gap: 0.25em; }",
        ".mc-text-size-row { display: grid; grid-template-columns: 5.2em auto minmax(0, 1fr) auto 4.2em;",
        "  align-items: center; gap: 0.45em; min-height: 40px; margin: 0; cursor: pointer; user-select: none; }",
        ".mc-text-size-name { font-weight: 600; }",
        ".mc-text-size-small, .mc-text-size-large, .mc-text-size-value {",
        "  color: var(--body-text-color-subdued, inherit); line-height: 1; }",
        ".mc-text-size-small { font-size: 11px; }",
        ".mc-text-size-large { font-size: 18px; }",
        ".mc-text-size-range { width: 100%; min-width: 0; margin: 0; cursor: pointer;",
        "  accent-color: var(--color-accent, currentColor); }",
        ".mc-text-size-value { font-size: 0.85em; font-variant-numeric: tabular-nums; text-align: end; }",
        ".mc-text-size-reset { align-self: flex-end; min-height: 36px; padding: 0 0.9em; font-size: 0.85em;",
        "  cursor: pointer; border-radius: 999px; border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-secondary, transparent); }",
        "@media (pointer: coarse) {",
        "  .mc-text-size-row { min-height: 44px; } .mc-text-size-range { height: 32px; } }",
        ".plusbar { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; flex: 0 1 auto;",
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
        ".batch { display: inline-flex; align-items: center; gap: 5px; }",
        ".batch-select { height: 30px; padding: 0 4px; border-radius: 8px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--input-background-fill, transparent); }",
        ".batch.many .batch-select { border-color: var(--color-accent, currentColor); }",
        ".batch-times { opacity: 0.7; }",
        ".batch-word { opacity: 0.8; }",
        ".pinned { height: 30px; max-width: 14em; padding: 0 8px; border-radius: 8px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--input-background-fill, transparent); }",
        // The Last row: the newest picture's size, shape and seed (`renderLast`), one quiet line.
        ".lastrow { flex: 0 0 auto; font-size: 0.82em; color: var(--body-text-color-subdued, inherit);",
        "  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-variant-numeric: tabular-nums; }",
        ".banner { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; flex: 0 0 auto;",
        "  padding: 8px 10px; border-radius: 10px; font-size: 0.9em;",
        "  border: 1px dashed var(--border-color-primary, currentColor); }",
        ".banner-text { flex: 1 1 18em; min-width: 0; }",
        // Learn's conversation (docs/28 §43): what it is, Back and Start over.
        ".learnbar { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; flex: 0 0 auto;",
        "  padding: 6px 10px; border-radius: 10px; font-size: 0.9em;",
        "  border: 1px solid var(--color-accent, currentColor); }",
        ".learn-badge { font-weight: 700; }",
        ".learn-text { flex: 1 1 14em; min-width: 0; color: var(--body-text-color-subdued, inherit); }",
        ".learn-act { cursor: pointer; border-radius: 999px; min-height: 30px; padding: 2px 12px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".learn-act[disabled] { opacity: 0.5; cursor: default; }",
        ".learn-start[data-armed=\"1\"] { border-color: var(--error-border-color, #d33); }",
        ".banner-act, .clip { cursor: pointer; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".banner-act { min-height: 30px; padding: 2px 12px; }",
        ".clip { flex: 0 0 auto; display: inline-flex; align-items: center; justify-content: center;",
        "  width: 38px; height: 38px; padding: 0; }",
        ".bar-loras { display: inline-flex; align-items: center; gap: 5px; min-height: 30px; padding: 0 10px;",
        "  margin-left: auto; font: inherit; font-size: 0.9em; color: inherit; cursor: pointer; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); white-space: nowrap; }",
        ".bar-loras[hidden] { display: none; }",
        ".bar-loras.chosen { border-color: var(--color-accent, currentColor); }",
        ".bar-loras:disabled { cursor: default; opacity: 0.5; }",
        // Any message is tapped for its actions here, and the two that lose
        // something stand apart, in the warning colour once armed.
        ".bubble { cursor: pointer; }",
        ".act.danger { margin-left: 4px; }",
        ".act.danger + .act.danger { margin-left: 0; }",
        ".act.danger[data-armed=\"1\"] { color: var(--color-orange-600, #c2410c);",
        "  border-color: var(--color-orange-600, #c2410c); }",
        // A reply written again keeps the one it replaced: ‹ n / m › under its words.
        // The strip over the composer: one row a thumb flicks sideways, a small mark
        // for each message of yours before what came of it; it holds the browser's
        // Back away from its ends.
        ".strip { display: flex; align-items: center; gap: 6px; overflow-x: auto; overflow-y: hidden;",
        "  overscroll-behavior-x: contain; scrollbar-width: none; padding: 4px 2px; min-height: 60px; }",
        ".strip::-webkit-scrollbar { display: none; }",
        ".strip[hidden] { display: none; }",
        ".strip .strip-tile { flex: 0 0 auto; width: 52px; height: 52px; margin: 0; border-radius: 8px;",
        "  overflow: hidden; position: relative; }",
        ".strip .strip-tile img, .strip .strip-tile video { width: 100%; height: 100%; object-fit: cover; }",
        ".strip .mc-plus-gallery-mark { position: absolute; right: 3px; bottom: 2px; font-size: 0.7em;",
        "  color: #fff; text-shadow: 0 0 3px #000; pointer-events: none; }",
        ".strip .mc-plus-gallery-tile[data-playing=\"true\"] .mc-plus-gallery-mark { display: none; }",
        ".strip .mc-plus-gallery-video { position: absolute; inset: 0; }",
        ".strip .mc-plus-gallery-tile.missing { opacity: 0.4; }",
        // Never `strip-mark`: that is a reply gallery's scrubber's, whose rules put it at the
        // top of the room as a white block (2026-12-26: "there is an artifact that appears
        // above the conversation").
        ".strip-turn { flex: 0 0 auto; min-width: 18px; padding: 0 4px; font-size: 0.75em; opacity: 0.65;",
        "  text-align: center; border-left: 1px solid currentColor; }",
        ".strip-empty { font-size: 0.85em; opacity: 0.7; padding: 0 6px; }",
        // The strip's toggle looks as the paperclip and Aa do: a round button with a
        // drawn icon, lit as Aa is while the strip shows.
        ".strip-toggle { flex: 0 0 auto; display: inline-flex; align-items: center; justify-content: center;",
        "  width: 38px; height: 38px; padding: 0; cursor: pointer; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); color: inherit; }",
        ".strip-toggle[aria-expanded=\"true\"] { border-color: var(--color-accent, currentColor);",
        "  box-shadow: inset 0 0 0 1px var(--color-accent, currentColor); }",
        ".text { touch-action: pan-y; }",
        // A message with more than one way is drawn with ‹ n/m › in a narrow column
        // beside it -- to the right of a reply, to the left of yours -- always shown,
        // and held in view down a long message (2026-12-17: "something that is always
        // present, that does not require me to tap anything to see it ... to the left
        // or right of the reply message"). The bubble gives up the column's room. It
        // stands at the bubble's foot, and down a long message at the view's foot, where
        // the thumb is ("I want it to be lower on the screen. That's where my finger
        // actually is").
        ".bubble.has-ways { position: relative; }",
        ".studio.plus .bubble.has-ways { max-width: min(var(--forge-assistant-bubble, 75%), calc(100% - 46px)); }",
        // A LoRA compare has the whole width: on a wide screen its sliders beside its names.
        ".studio.plus .bubble[data-compare] { max-width: 100%; }",
        ".studio.plus .bubble.has-ways[data-compare] { max-width: calc(100% - 46px); }",
        "@media (max-width: 480px) {",
        "  .studio.plus .bubble.has-ways { max-width: min(max(var(--forge-assistant-bubble, 75%), 90%),",
        "      calc(100% - 46px)); } }",
        ".ways { position: absolute; top: 0; bottom: 0; width: 36px; pointer-events: none;",
        "  display: flex; flex-direction: column; justify-content: flex-end; }",
        ".reply > .ways { left: 100%; margin-left: 6px; }",
        // Yours in a row: a line of words is one button tall, and the reply over it would
        // be under a column of three.
        ".mine > .ways { right: 100%; margin-right: 6px; width: 100px; }",
        ".mine > .ways .versions { flex-direction: row; justify-content: flex-end; gap: 2px; }",
        ".studio.plus .bubble.mine.has-ways { max-width: min(var(--forge-assistant-bubble, 75%), calc(100% - 110px)); }",
        ".studio.plus .bubble.mine.has-ways[data-compare] { max-width: calc(100% - 110px); }",
        ".versions { position: sticky; bottom: 4px; display: flex; flex-direction: column; align-items: center;",
        "  gap: 4px; pointer-events: auto; font-size: 0.8em; color: var(--body-text-color-subdued, inherit); }",
        ".versions .turn { display: inline-flex; align-items: center; justify-content: center;",
        "  width: 32px; height: 32px; padding: 0; cursor: pointer; border-radius: 999px; color: inherit;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".versions .turn:disabled { opacity: 0.35; cursor: default; }",
        ".versions .count { text-align: center; line-height: 1.2; white-space: nowrap; font: inherit;",
        "  font-variant-numeric: tabular-nums; min-width: 32px; min-height: 24px; padding: 0; margin: 0;",
        "  border: 0; background: none; color: inherit; cursor: pointer; }",
        ".versions .count:not(:disabled) { text-decoration: underline; text-underline-offset: 3px; }",
        ".versions .count:disabled { cursor: default; opacity: 1; }",
    ].join("\n");

    // -- the cards' style: in the room's shadow root, the studio's, and one of each
    //    panel bubble's own, so it says everything a card needs and nothing else ------------ //

    const CARD_STYLE = [
        ".jobs { display: flex; flex-direction: column; gap: 8px; margin-top: 0.6em; }",
        ".jobs, .jobs * { box-sizing: border-box; }",
        ".jobs[hidden], .jobs [hidden] { display: none !important; }",
        // Your pictures' numbers, a badge a picture, in a row (2026-12-10: several pictures in one message).
        ".badges { align-self: flex-start; display: flex; flex-wrap: wrap; gap: 4px; }",
        ".badge { align-self: flex-start; display: inline-block; padding: 1px 8px; border-radius: 999px;",
        "  font-size: 0.8em; border: 1px solid var(--border-color-primary, currentColor);",
        "  color: var(--body-text-color-subdued, inherit); }",
        ".job { display: flex; flex-direction: column; gap: 4px; padding: 8px 10px; border-radius: 12px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-primary, transparent); line-height: 1.4; }",
        // Everything under a card's gallery -- its macro and state, its prompt, its size and
        // seed, its meter, its buttons -- only while its message shows its actions: a tap on
        // the message, or on the card but for its controls and pictures, shows both and the
        // next puts both away (2026-12-21: "i would like it to be hidden by default";
        // then "The reply and the message media gallery options should show / hide at the
        // same time"; `setDetails`). A run waiting for your Run shows its own: it is there
        // to be pressed.
        ".job:not([data-details]):not([data-state=\"proposed\"]) > :not(.job-strip) { display: none !important; }",
        ".job:not([data-details]):not([data-state=\"proposed\"]) { padding-bottom: 6px; }",
        ".job[data-details] > .job-strip, .job[data-state=\"proposed\"] > .job-strip { padding-bottom: 6px;",
        "  margin-bottom: 2px;",
        "  border-bottom: 1px solid var(--border-color-primary, rgba(127, 127, 127, 0.25)); }",
        ".job[data-state=\"failed\"], .job[data-state=\"not_started\"] {",
        "  border-color: var(--color-orange-600, currentColor); }",
        ".job-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0 8px; font-size: 0.92em; }",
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
        ".job-note, .job-changes, .job-specs { font-size: 0.82em; color: var(--body-text-color-subdued, inherit); }",
        ".job-specs { font-variant-numeric: tabular-nums; }",
        ".made-nothing { margin: 0; padding: 2px 0 2px 10px; font-size: 0.85em; line-height: 1.4;",
        "  color: var(--body-text-color-subdued, inherit);",
        "  border-left: 2px solid var(--border-color-primary, currentColor); }",
        ".job-words summary { cursor: pointer; font-size: 0.85em; color: var(--body-text-color-subdued, inherit); }",
        ".job-words-text { margin-top: 4px; white-space: pre-wrap; font-size: 0.9em; max-height: 12em;",
        "  overflow-y: auto; }",
        // A macro's literals: the words the model did not write, told apart from its own.
        ".job-literal { padding: 0 3px; border-radius: 4px; color: var(--body-text-color-subdued, inherit);",
        "  background: var(--background-fill-secondary, transparent);",
        "  box-shadow: inset 0 0 0 1px var(--border-color-primary, currentColor); }",
        ".job-media { display: flex; flex-wrap: wrap; gap: 8px; }",
        // A batch: a grid of small copies, as many to a row as fit.
        ".job-media.many { display: grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap: 6px; }",
        ".job-media.many .job-out { min-width: 0; }",
        ".job-media.many .job-frame { width: 100%; }",
        ".job-out.small img { width: 100%; height: auto;",
        "  background: var(--background-fill-secondary, rgba(127, 127, 127, 0.12)); }",
        // A tile's two saves are their glyphs alone, a video's too.
        ".job-out.tile .job-saves { top: 4px; left: 4px; right: 4px; }",
        ".job-out.tile .job-save { min-height: 24px; padding: 0 6px; font-size: 0; }",
        ".job-out.tile .job-save::before { content: attr(data-glyph); font-size: 13px; line-height: 24px; }",
        ".job-batch { flex: 0 0 auto; padding: 0 6px; border-radius: 999px; font-size: 0.85em;",
        "  border: 1px solid var(--color-accent, currentColor); }",
        ".job-media:empty { display: none; }",
        ".job-out { margin: 0; display: flex; flex-direction: column; gap: 2px; max-width: 100%; }",
        ".job-out img, .job-out video { display: block; max-width: 100%; height: auto;",
        "  max-height: 22em; border-radius: 8px; object-fit: contain; }",
        ".job-out.missing .note { opacity: 0.7; font-size: 0.9em; }",
        // A lone picture or video as tall as a picture
        // of the row of runs at the card's width (`fitCardMedia`): its shape kept, and
        // never wider than the card.
        ".job-media:not(.many) > .job-out:not(.small) .job-frame > img,",
        ".job-media:not(.many) > .job-out:not(.small) .job-frame > video {",
        "  height: var(--job-tile, 14em); width: auto; max-height: none; }",
        // As small as a tile of the row, its saves are the row's: their glyphs alone.
        ".job.compact-media .job-media:not(.many) .job-saves { top: 4px; left: 4px; right: 4px; }",
        ".job.compact-media .job-media:not(.many) .job-save { min-height: 24px; padding: 0 6px; font-size: 0; }",
        ".job.compact-media .job-media:not(.many) .job-save::before { content: attr(data-glyph);",
        "  font-size: 13px; line-height: 24px; }",
        // A run stopped before it made anything: its gallery frame with a quiet stop mark (`fillTile`).
        ".job-stopped-mark { display: block; width: 36%; max-width: 44px; height: auto; opacity: 0.5; }",
        ".strip-item.empty.cancelled { color: var(--body-text-color-subdued, rgba(127, 127, 127, 0.8));",
        "  background: var(--background-fill-secondary, rgba(127, 127, 127, 0.08)); }",
        ".strip-item.cancelled .job-stopped-mark { width: 30%; }",
        ".job-meter { position: relative; height: 2px; border-radius: 2px; overflow: hidden;",
        "  background: var(--border-color-primary, transparent); }",
        ".job-fill { display: block; height: 100%; width: 0; background: var(--color-accent, currentColor); }",
        // Only the time is known (a WanGP that reports no steps): a short bar that moves.
        ".job-meter.waiting .job-fill { width: 30%; animation: mc-plus-meter 1.6s ease-in-out infinite; }",
        "@keyframes mc-plus-meter { from { transform: translateX(-100%); } to { transform: translateX(340%); } }",
        "@media (prefers-reduced-motion: reduce) { .job-meter.waiting .job-fill { animation: none; } }",
        ".job-error { font-size: 0.88em; color: var(--color-orange-600, inherit); }",
        ".job-acts { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px; }",
        ".job-act { min-height: 26px; padding: 1px 12px; font: inherit; font-size: 0.84em; color: inherit;",
        "  cursor: pointer; border-radius: 999px; border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".job-act.primary { font-weight: 600; border-color: var(--color-accent, currentColor); }",
        ".job-act:disabled { cursor: default; opacity: 0.5; }",
        ".job-act-loras { display: inline-flex; align-items: center; gap: 5px; }",
        // Again's runs: the pager, and the swipe along what was made.
        ".job-pager { display: flex; align-items: center; justify-content: center; gap: 8px;",
        "  font-size: 0.85em; color: var(--body-text-color-subdued, inherit); font-variant-numeric: tabular-nums; }",
        ".job-turn { min-width: 34px; min-height: 28px; padding: 0 10px; font: inherit; font-size: 1.1em;",
        "  line-height: 1; color: inherit; cursor: pointer; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".job-turn:disabled { cursor: default; opacity: 0.35; }",
        ".job-media { touch-action: pan-y; transition: transform 0.18s ease; }",
        ".job-media.dragging { transition: none; -webkit-user-select: none; user-select: none; }",
        // What was made, in a frame its saves and taps belong to.
        ".job-frame { position: relative; width: fit-content; max-width: 100%; touch-action: manipulation; }",
        ".job-tap { position: absolute; left: 0; right: 0; top: 0; bottom: 0; }",
        ".job-tap:focus-visible { outline: 2px solid var(--color-accent, #2563eb); outline-offset: -2px; }",
        // A video's first frame is marked, until the video plays over it.
        ".job-play { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); width: 40%;",
        "  max-width: 48px; aspect-ratio: 1; display: flex; align-items: center; justify-content: center;",
        "  box-sizing: border-box; padding-left: 0.15em; border-radius: 50%; font-size: 18px; line-height: 1;",
        "  color: #fff; background: rgba(0, 0, 0, 0.55); pointer-events: none; }",
        ".job-out[data-playing=\"true\"] .job-play { display: none; }",
        ".job-out[data-playing=\"loading\"] .job-play { animation: mc-plus-play 1s ease-in-out infinite alternate; }",
        "@keyframes mc-plus-play { from { opacity: 1; } to { opacity: 0.35; } }",
        "@media (prefers-reduced-motion: reduce) { .job-out[data-playing=\"loading\"] .job-play { animation: none;",
        "  opacity: 0.6; } }",
        ".job-out.unseen .job-frame > img { visibility: hidden; }",
        ".job-saves { position: absolute; top: 6px; left: 6px; right: 6px; display: flex;",
        "  justify-content: space-between; gap: 6px; pointer-events: none; }",
        ".job-save { pointer-events: auto; min-height: 28px; padding: 2px 10px; font: inherit; font-size: 0.78em;",
        "  line-height: 1.2; color: #fff; cursor: pointer; border-radius: 999px;",
        "  border: 1px solid rgba(255, 255, 255, 0.35); background: rgba(0, 0, 0, 0.55); }",
        ".job-save:disabled { cursor: default; }",
        "@media (hover: hover) {",
        "  .job-saves { opacity: 0; transition: opacity 0.15s ease; }",
        "  .job-frame:hover .job-saves, .job-frame:focus-within .job-saves { opacity: 1; }",
        "}",
        "@media (prefers-reduced-motion: reduce) { .job-media, .job-saves { transition: none; } }",
        // Attached to your next message by a hold: ringed, and said so.
        ".job-frame { -webkit-touch-callout: none; }",
        ".job-attached { display: none; position: absolute; left: 6px; bottom: 6px; padding: 2px 8px;",
        "  font-size: 0.75em; font-weight: 600; line-height: 1.3; color: #fff; border-radius: 999px;",
        "  background: var(--color-accent, #2563eb); pointer-events: none; }",
        ".job-mask { position: absolute; left: 6px; bottom: 6px; padding: 2px 8px; font-size: 0.75em;",
        "  font-weight: 600; line-height: 1.3; color: #fff; border-radius: 999px; background: rgba(0, 0, 0, 0.72); }",
        ".job-out.video .job-attached { bottom: " + (CONTROLS_STRIP_PX + 6) + "px; }",
        ".job-out.is-attached .job-attached { display: block; }",
        ".job-out.is-attached .job-frame { border-radius: 8px;",
        "  box-shadow: 0 0 0 3px var(--color-accent, #2563eb); }",
        // What a macro made a picture of yours from: folded under its number.
        ".made { font-size: 0.82em; color: var(--body-text-color-subdued, inherit); }",
        ".made summary { cursor: pointer; }",
        ".made-prompt { margin-top: 3px; white-space: pre-wrap; max-height: 10em; overflow-y: auto;",
        "  color: var(--body-text-color, inherit); }",
        // Again's runs in one row, with the Clipboard's scrubber on its side.
        ".job-gallery { min-width: 34px; min-height: 28px; padding: 0 9px; font: inherit; font-size: 1em;",
        "  line-height: 1; color: inherit; cursor: pointer; border-radius: 999px;",
        "  border: 1px solid var(--border-color-primary, currentColor);",
        "  background: var(--button-secondary-background-fill, transparent); }",
        ".job-gallery[aria-pressed=\"true\"] { color: var(--color-accent, inherit);",
        "  border-color: var(--color-accent, currentColor); }",
        ".job-strip { --strip-tile: " + GALLERY_HEIGHT_DEFAULT + "px; display: flex; flex-direction: column;",
        "  gap: 4px; min-width: 0; }",
        // Under the row, one line: the scrubber along it at the left, while the row holds
        // more than it shows, and the slider of the gallery's height at the right.
        ".strip-foot { display: flex; align-items: center; gap: 10px; min-height: 16px; }",
        ".strip-foot .strip-scrubber { flex: 1 1 auto; min-width: 0; }",
        ".strip-size { flex: 0 0 auto; margin-left: auto; display: inline-flex; align-items: center; gap: 4px;",
        "  color: var(--body-text-color-subdued, rgba(127, 127, 127, 0.9)); cursor: pointer; }",
        ".strip-size-glyph { display: block; flex: 0 0 auto; width: 11px; height: 11px; opacity: 0.75; }",
        ".strip-size-glyph.large { width: 15px; height: 15px; }",
        // Drawn as the scrubber is: a thin rail and a quiet handle, the accent's under a hand.
        ".strip-size-input { -webkit-appearance: none; appearance: none; width: 92px; height: 16px; margin: 0;",
        "  padding: 0; background: transparent; cursor: pointer; }",
        ".strip-size-input:focus { outline: none; }",
        ".strip-size-input:focus-visible { outline: 2px solid var(--color-accent, currentColor); outline-offset: 2px;",
        "  border-radius: 4px; }",
        ".strip-size-input::-webkit-slider-runnable-track { height: 2px; border-radius: 1px;",
        "  background: var(--border-color-primary, rgba(127, 127, 127, 0.35)); }",
        ".strip-size-input::-moz-range-track { height: 2px; border-radius: 1px;",
        "  background: var(--border-color-primary, rgba(127, 127, 127, 0.35)); }",
        ".strip-size-input::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; width: 12px;",
        "  height: 12px; margin-top: -5px; border: none; border-radius: 50%;",
        "  background: var(--body-text-color-subdued, rgba(127, 127, 127, 0.9)); }",
        ".strip-size-input::-moz-range-thumb { width: 12px; height: 12px; border: none; border-radius: 50%;",
        "  background: var(--body-text-color-subdued, rgba(127, 127, 127, 0.9)); }",
        ".strip-size:hover .strip-size-input::-webkit-slider-thumb,",
        ".strip-size-input:active::-webkit-slider-thumb { background: var(--color-accent, rgba(127, 127, 127, 1)); }",
        ".strip-size:hover .strip-size-input::-moz-range-thumb,",
        ".strip-size-input:active::-moz-range-thumb { background: var(--color-accent, rgba(127, 127, 127, 1)); }",
        // A finger's slider: a taller reach and a larger handle.
        "@media (pointer: coarse) {",
        "  .strip-size-input { width: 120px; height: 28px; }",
        "  .strip-size-input::-webkit-slider-thumb { width: 18px; height: 18px; margin-top: -8px; }",
        "  .strip-size-input::-moz-range-thumb { width: 18px; height: 18px; }",
        "}",
        // As wide as the bubble may be (a width a percentage cannot hold it to while the
        // bubble fits its content), so the tiles' size never follows the card's buttons.
        ".job-strip { width: 100vw; max-width: 100%; }",
        ".strip-row { position: relative; display: flex; align-items: flex-end; gap: " + GALLERY_GAP + "px;",
        "  overflow-x: auto; overflow-y: hidden; scrollbar-width: none; padding-bottom: 2px; }",
        ".strip-row::-webkit-scrollbar { display: none; }",
        // Dragged with the mouse (`wireStrip`): over whatever cursor its tiles have.
        ".strip-row.dragging, .strip-row.dragging * { cursor: grabbing !important; }",
        // Every tile a square of the gallery's height, never wider than the row, its picture
        // whole inside it whatever its shape: a wide one has bars over and under it.
        ".strip-item { position: relative; flex: 0 0 auto; width: min(var(--strip-tile), 100%);",
        "  min-width: 0; display: flex; flex-direction: column; gap: 2px; padding-bottom: 5px; }",
        // Two rows (`setGalleryRows`): the same cells, filled down each column and then along.
        ".two-rows > .strip-row { display: grid; grid-auto-flow: column; justify-content: start; align-items: start;",
        "  grid-template-rows: repeat(2, auto); grid-auto-columns: min(var(--strip-tile), 100%); }",
        ".two-rows > .strip-row > .strip-item { width: 100%; }",
        ".strip-item .job-out { width: 100%; }",
        // A picture that came, behind the frame it waited in until it has loaded (`fillTile`).
        ".strip-item.arriving > .job-out { position: absolute; left: 0; top: 0; opacity: 0; pointer-events: none; }",
        ".strip-item .job-frame { width: 100%; height: auto; aspect-ratio: 1; border-radius: 8px;",
        "  background: var(--background-fill-secondary, rgba(127, 127, 127, 0.08)); }",
        ".strip-item .job-frame > img, .strip-item .job-frame > video { position: absolute; left: 0; top: 0;",
        "  width: 100%; height: 100%; max-height: none; object-fit: contain; }",
        ".strip-item .job-out.missing { aspect-ratio: 1; align-items: center; justify-content: center;",
        "  border-radius: 8px; background: var(--background-fill-secondary, rgba(127, 127, 127, 0.08)); }",
        ".strip-item.empty { justify-content: center; align-items: center; border-radius: 8px; cursor: pointer; }",
        // What a tile shows until its picture comes (`fillTile`): the frame of a picture
        // or video still to be made, words with dots
        // that move; nothing over it until its own picture is there.
        ".strip-face { display: flex; flex-direction: column; align-items: center; justify-content: center;",
        "  width: 100%; height: 100%; min-height: 0; }",
        ".strip-item.waiting { border: none; }",
        ".strip-wait { position: relative; box-sizing: border-box; display: flex; flex-direction: column; align-items: center;",
        "  justify-content: center; gap: 2px; width: 100%; max-width: 100%; max-height: var(--strip-tile);",
        "  aspect-ratio: 1; border-radius: 8px; border: 1px dashed var(--border-color-primary, currentColor);",
        "  background: var(--background-fill-secondary, rgba(127, 127, 127, 0.06)); overflow: hidden;",
        "  font-size: 0.78em; color: var(--body-text-color-subdued, inherit); text-align: center; padding: 4px; }",
        ".strip-wait-line { display: block; max-width: 100%; }",
        // How far it has got: the number over a bar along the frame's foot, both filled
        // smoothly between readings (Forge's every 1.5 s). The words and the number are
        // centred in the room over the bar; in a frame too small for both -- its room inside
        // the padding under two lines and the number, or too narrow for the words on two
        // lines -- the number alone.
        ".strip-wait.with-bar { container-type: size; padding-bottom: 16px; }",
        "@container (max-height: 48px) or (max-width: 72px) {",
        "  .with-bar:has(.strip-percent:not(:empty)) .strip-wait-line { display: none; } }",
        ".strip-percent { font-size: 1.15em; font-weight: 600; line-height: 1.2; font-variant-numeric: tabular-nums;",
        "  color: var(--body-text-color, inherit); }",
        ".strip-percent:empty { display: none; }",
        ".strip-progress { position: absolute; left: 12%; right: 12%; bottom: 8px; height: 4px; border-radius: 2px;",
        "  overflow: hidden; background: var(--border-color-primary, rgba(127, 127, 127, 0.3)); }",
        ".strip-progress-fill { display: block; height: 100%; width: 0; border-radius: inherit;",
        "  background: var(--color-accent, currentColor); transition: width 1.2s linear; }",
        ".strip-progress.moving .strip-progress-fill { width: 30%; transition: none;",
        "  animation: mc-plus-meter 1.6s ease-in-out infinite; }",
        "@media (prefers-reduced-motion: reduce) { .strip-progress-fill { transition: none; }",
        "  .strip-progress.moving .strip-progress-fill { animation: none; } }",
        ".strip-dots::after { content: \"\"; display: inline-block; width: 1.2em; text-align: left;",
        "  animation: mc-plus-dots 1.2s steps(4, end) infinite; }",
        "@keyframes mc-plus-dots { 0% { content: \"\"; } 25% { content: \".\"; } 50% { content: \"..\"; }",
        "  75%, 100% { content: \"...\"; } }",
        // A run that ended with nothing keeps its frame: the frame carries the outline.
        ".strip-item.empty.ended { border: none; background: none; }",
        ".strip-ended { color: var(--body-text-color-subdued, rgba(127, 127, 127, 0.8)); }",
        // The scrubber only for a gallery of more than one tile; the height for every one.
        ".job-strip:not(.many) .strip-scrubber { display: none; }",
        ".strip-note { font-size: 0.8em; color: var(--body-text-color-subdued, inherit); }",
        ".strip-ended { container-type: inline-size; }",
        ".strip-why { padding: 4px 6px 0; line-height: 1.35; color: var(--body-text-color, inherit); }",
        // Too small for a sentence: the tile's own title still says it.
        "@container (max-width: 160px) { .strip-why { display: none; } }",
        // The card's own run: a bar under its tiles. No words under a tile: which run it
        // is, and its number, are its title (`strip`).
        ".strip-item.current::after { content: \"\"; position: absolute; left: 12%; right: 12%; bottom: 0;",
        "  height: 3px; border-radius: 2px; background: var(--color-accent, currentColor); }",

        ".strip-scrubber { position: relative; height: 14px; touch-action: none; cursor: pointer;",
        "  -webkit-user-select: none; user-select: none; }",
        ".strip-rail { position: absolute; left: 0; right: 0; top: 6px; height: 2px; border-radius: 1px;",
        "  background: var(--border-color-primary, rgba(127, 127, 127, 0.35)); opacity: 0.7; pointer-events: none; }",
        ".strip-handle { position: absolute; left: 0; top: 4px; height: 6px; border-radius: 3px;",
        "  background: var(--body-text-color-subdued, rgba(127, 127, 127, 0.8)); opacity: 0.75;",
        "  pointer-events: none; transition: height 0.12s ease, top 0.12s ease, opacity 0.12s ease; }",
        ".strip-scrubber:hover .strip-handle, .strip-scrubber.scrubbing .strip-handle { top: 2px; height: 10px;",
        "  opacity: 1; background: var(--color-accent, rgba(127, 127, 127, 0.9)); }",
        ".strip-mark { position: absolute; top: 0; width: 12px; height: 14px; padding: 0 4px; border-radius: 2px;",
        "  background: var(--color-accent, rgba(127, 127, 127, 0.9)); background-clip: content-box; cursor: pointer; }",
        ".strip-bubble { position: absolute; bottom: 16px; transform: translateX(-50%); padding: 3px 8px;",
        "  white-space: nowrap; font-size: 12px; line-height: 1.35; pointer-events: none;",
        "  border-radius: var(--radius-sm, 6px); border: 1px solid var(--border-color-primary, rgba(127, 127, 127, 0.35));",
        "  background: var(--background-fill-primary, rgba(127, 127, 127, 0.9)); color: var(--body-text-color, inherit); }",
        "@media (prefers-reduced-motion: reduce) { .strip-handle { transition: none; } }",
    ].join("\n") + "\n" + ((NS.loraCompare && NS.loraCompare.STYLE) || "")
        + "\n" + ((NS.boxEditor && NS.boxEditor.STYLE) || "")
        + "\n" + ((NS.inspector && NS.inspector.STYLE) || "");

    // -- the full-screen viewer's style: in its own shadow root ------------------------------ //

    const VIEWER_STYLE = [
        ".viewer { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;",
        "  background: #000; color: #fff; font: 14px/1.3 system-ui, -apple-system, \"Segoe UI\", sans-serif;",
        "  user-select: none; -webkit-user-select: none; overflow: hidden; }",
        ".viewer, .viewer * { box-sizing: border-box; }",
        ".stage { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; }",
        ".media { display: block; width: 100%; height: 100%; object-fit: contain; }",
        ".tap { position: absolute; inset: 0; }",
        ".corner { position: absolute; z-index: 2; display: flex; gap: 8px;",
        "  top: max(10px, env(safe-area-inset-top)); right: max(10px, env(safe-area-inset-right)); }",
        "button { min-width: 40px; min-height: 40px; padding: 0 14px; font: inherit; color: #fff; cursor: pointer;",
        "  border-radius: 999px; border: 1px solid rgba(255, 255, 255, 0.35); background: rgba(0, 0, 0, 0.55); }",
        "button:focus-visible, .scrub:focus-visible { outline: 2px solid #fff; outline-offset: 2px; }",
        ".close { width: 40px; padding: 0; font-size: 18px; }",
        // The one before and the next, at the sides half way down -- clear of a video's
        // bar -- and where it is among them beside the ✕.
        ".move { position: absolute; z-index: 2; top: 50%; transform: translateY(-50%); width: 48px;",
        "  min-width: 48px; height: 72px; padding: 0; border-radius: 12px; font-size: 34px; line-height: 1; }",
        ".back { left: max(10px, env(safe-area-inset-left)); }",
        ".next { right: max(10px, env(safe-area-inset-right)); }",
        ".move:disabled { opacity: 0.3; cursor: default; }",
        ".count { display: inline-flex; align-items: center; padding: 0 12px; border-radius: 999px;",
        "  font-size: 0.9em; font-variant-numeric: tabular-nums; white-space: nowrap;",
        "  background: rgba(0, 0, 0, 0.55); }",
        ".move[hidden], .count[hidden], .goto[hidden], .whole[hidden], .fresh[hidden] { display: none; }",
        ".fresh { white-space: nowrap; border-color: var(--color-accent, #2563eb);",
        "  box-shadow: 0 0 0 1px var(--color-accent, #2563eb); }",
        ".whole { width: 40px; padding: 0; display: inline-flex; align-items: center; justify-content: center; }",
        ".missing { position: absolute; left: 0; right: 0; top: 50%; transform: translateY(-50%);",
        "  text-align: center; color: rgba(255, 255, 255, 0.75); }",
        ".bar { position: absolute; left: 0; right: 0; bottom: 0; z-index: 2; display: flex; align-items: center;",
        "  gap: 10px; padding: 22px max(14px, env(safe-area-inset-right)) max(12px, env(safe-area-inset-bottom))",
        "  max(14px, env(safe-area-inset-left)); background: linear-gradient(rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.75)); }",
        ".viewer[data-bar=\"hidden\"] .bar { display: none; }",
        ".play, .sound { width: 44px; padding: 0; font-size: 16px; }",
        ".time { flex: 0 0 auto; font-size: 0.9em; font-variant-numeric: tabular-nums; }",
        ".scrub { flex: 1 1 auto; min-width: 60px; height: 28px; margin: 0; cursor: pointer;",
        "  accent-color: var(--color-accent, #fff); }",
        // Attached to your next message by a hold here: said, and ringed around the picture
        // itself for a moment, the ring then fading by itself (`ringAttached`).
        ".ring { position: absolute; z-index: 1; pointer-events: none; box-sizing: border-box;",
        "  border: 4px solid var(--color-accent, #2563eb); opacity: 1;",
        "  transition: opacity " + RING_FADE_MS + "ms ease; }",
        // Taken off by the same hold: thinner, in a soft red, half seen.
        ".ring.off { border: 2px solid rgba(248, 113, 113, 0.55); }",
        ".ring.fading { opacity: 0; }",
        ".toast { position: absolute; z-index: 3; left: 50%; top: max(16px, env(safe-area-inset-top));",
        "  transform: translateX(-50%); padding: 6px 14px; border-radius: 999px; font-size: 0.95em;",
        "  background: rgba(0, 0, 0, 0.7); border: 1px solid rgba(255, 255, 255, 0.35); pointer-events: none; }",
        ".toast[hidden] { display: none; }",
        LOADING_STYLE,
        ".loading { top: max(10px, env(safe-area-inset-top)); left: max(10px, env(safe-area-inset-left)); }",
        // A picture's five zones, the Gallery Quadrant's (style.css, its section): drawn
        // over the whole view and never pressed -- the tap layer under them takes the
        // press -- clear until their words show on the first picture or a zone is lit;
        // none over a video, and over a picture the zones stand in for ‹ › and the ✕.
        // The corner's count lets a tap through to the zone under it.
        ".corner { pointer-events: none; }",
        ".corner > * { pointer-events: auto; }",
        ".viewer[data-kind=\"image\"] .move, .viewer[data-kind=\"image\"]:not([data-alone]) .close { display: none; }",
        ".zones { position: absolute; inset: 0; z-index: 1; display: grid; grid-template-columns: repeat(6, 1fr);",
        "  grid-template-rows: 1fr 1fr; pointer-events: none; }",
        ".viewer:not([data-kind=\"image\"]) .zones, .viewer[data-alone] .zones { display: none; }",
        ".z-tl { grid-column: 1 / 3; grid-row: 1; }",
        ".z-tm { grid-column: 3 / 5; grid-row: 1; }",
        ".z-tr { grid-column: 5 / 7; grid-row: 1; }",
        ".z-bl { grid-column: 1 / 4; grid-row: 2; }",
        ".z-br { grid-column: 4 / 7; grid-row: 2; }",
        // A tap or the mouse draws nothing over a zone (2026-12-21): only the words, for a
        // moment when the first picture shows.
        ".zone { display: flex; align-items: center; justify-content: center; padding: 4px; text-align: center;",
        "  font-size: 13px; font-weight: 600; line-height: 1.3; color: rgba(255, 255, 255, 0);",
        "  text-shadow: 0 1px 4px rgba(0, 0, 0, 0); background: none;",
        "  transition: color 0.12s ease, text-shadow 0.12s ease; }",
        ".zones.hint .zone { color: rgba(255, 255, 255, 0.9); text-shadow: 0 1px 4px rgba(0, 0, 0, 1); }",
        ".zones.hint .z-tl, .zones.hint .z-tm {",
        "  border-right: 1px solid rgba(255, 255, 255, 0.12); border-bottom: 1px solid rgba(255, 255, 255, 0.12); }",
        ".zones.hint .z-tr { border-bottom: 1px solid rgba(255, 255, 255, 0.12); }",
        ".zones.hint .z-bl { border-right: 1px solid rgba(255, 255, 255, 0.12); }",
        // Zoomed in by the wheel, a drag moves what it shows.
        ".viewer[data-zoomed=\"true\"] .tap { cursor: grab; }",
        ".viewer[data-zoomed=\"true\"][data-panning=\"true\"] .tap { cursor: grabbing; }",
        // A tap and a drag down or up zooming it.
        ".viewer[data-zooming=\"true\"] .tap { cursor: ns-resize; }",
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

    // -- Learn: the guide, in plain words (docs/28 §26) ----------------------------- //
    //
    // guides/conversation-plus.md, read from the server at every open (one request with a
    // deadline, nothing held open) and drawn on the pop-over: what comes before its first
    // "## " heading at the top, then one fold a section, the first open, with a box that
    // finds a topic by its words.

    let learning = null;

    // A line that starts a block of its own in Markdown: a heading, a list item, a
    // table row, a quote or a rule (a fence is read before this is asked). Any other
    // line after a line of words is the same paragraph's, or the same list item's.
    const BLOCK_START = /^(#{1,6}(\s|$)|[-*+]\s|\d{1,9}[.)]\s|\||>|([-*_])(\s*\3){2,}\s*$)/;
    // A block no line after it joins: a heading, a table row, a rule.
    const BLOCK_WHOLE = /^(#{1,6}(\s|$)|\||([-*_])(\s*\3){2,}\s*$)/;

    /** The guide as Markdown reads it: a line break inside a paragraph or a list item
     *  is a space, unless the line ends in two spaces. The panel's renderer, made
     *  for chat, keeps every line break, and the guide is written in lines of a
     *  readable length -- without this, every paragraph broke where the file did. */
    function unwrapped(text) {
        const out = [];
        let fenced = false;
        let joins = false;
        String(text || "").split("\n").forEach((line) => {
            const bare = line.trim();
            if (/^(```|~~~)/.test(bare)) {
                fenced = !fenced;
                joins = false;
                out.push(line);
                return;
            }
            if (fenced || !bare) {
                joins = false;
                out.push(line);
                return;
            }
            if (joins && !BLOCK_START.test(bare)) {
                out[out.length - 1] += " " + bare;
            } else {
                out.push(line);
            }
            joins = !BLOCK_WHOLE.test(bare) && !/ {2,}$/.test(line);
        });
        return out.join("\n");
    }

    /** The guide's Markdown in its parts: its "# " title, what comes before the first
     *  "## " heading, and one section a "## " heading, each with the lines under it,
     *  unwrapped. A heading inside a fenced block of code is a line of it. */
    function guideParts(text) {
        const lines = String(text || "").replace(/\r\n?/g, "\n").split("\n");
        const intro = [];
        const sections = [];
        let title = "";
        let into = intro;
        let fenced = false;
        lines.forEach((line) => {
            if (/^\s*(```|~~~)/.test(line)) fenced = !fenced;
            const section = fenced ? null : /^##\s+(.+?)\s*#*\s*$/.exec(line);
            const top = fenced ? null : /^#\s+(.+?)\s*#*\s*$/.exec(line);
            if (section) {
                sections.push({title: section[1], lines: []});
                into = sections[sections.length - 1].lines;
            } else if (top && !title && !sections.length) {
                title = top[1];
            } else {
                into.push(line);
            }
        });
        return {title, intro: unwrapped(intro.join("\n")).trim(),
                sections: sections.map((one) => ({title: one.title,
                                                  body: unwrapped(one.lines.join("\n")).trim()}))};
    }

    /** Markdown drawn as the Forge Assistant draws a reply's words, else as plain text. */
    function drawMarkdown(node, text) {
        if (typeof NS.renderMarkdown === "function") {
            node.innerHTML = NS.renderMarkdown(text);
        } else {
            node.textContent = text;
            node.style.whiteSpace = "pre-wrap";
        }
    }

    /** Whether every word looked for is in the section, its title or its words. */
    function inSection(section, words) {
        const said = (section.title + "\n" + section.body).toLowerCase();
        return words.every((word) => said.indexOf(word) !== -1);
    }

    /** The guide drawn in `box`, and `find` made to find a topic: while it holds words,
     *  only the sections holding all of them show, each open; emptied, every section
     *  shows again, open or shut as it was before the finding began. */
    function drawGuide(sheet, box, find, found) {
        while (box.firstChild) box.removeChild(box.firstChild);
        if (found.title) sheet.setTitle(found.title, "How everything works, in short");
        const intro = docMake("div", "mc-plus-learn-intro");
        drawMarkdown(intro, found.intro);
        intro.hidden = !found.intro;
        box.appendChild(intro);
        const folds = found.sections.map((section, at) => {
            const fold = docMake("details", "mc-plus-learn-section");
            fold.appendChild(docMake("summary", "mc-plus-learn-title", section.title));
            const body = docMake("div", "mc-plus-learn-body");
            drawMarkdown(body, section.body);
            fold.appendChild(body);
            fold.open = at === 0;
            box.appendChild(fold);
            return {fold, section};
        });
        const none = docMake("p", "mc-plus-note mc-plus-learn-none", "Nothing in the guide matches that.");
        none.hidden = true;
        box.appendChild(none);
        let before = null;
        const look = () => {
            const words = String(find.value || "").toLowerCase().split(/\s+/).filter(Boolean);
            if (words.length && !before) before = folds.map((one) => one.fold.open);
            let shown = 0;
            folds.forEach((one, at) => {
                const hit = !words.length || inSection(one.section, words);
                one.fold.hidden = !hit;
                if (words.length) one.fold.open = hit;
                else if (before) one.fold.open = before[at];
                if (hit) shown += 1;
            });
            if (!words.length) before = null;
            intro.hidden = !found.intro || words.length > 0;
            none.hidden = shown > 0;
        };
        find.addEventListener("input", look);
        find.disabled = false;
    }

    // -- the thread switcher's list: the room's threads on the pop-over (docs/28 §35) ------------------------ //
    //
    // 2026-12-11: "I also need the ability to manage conversation+ threads in the
    // conversation+ view." The character's Conversation+ threads -- the room's bank, and
    // no other thread -- shown at once as the room last read it, and read afresh at each
    // open and after each change (one request with a deadline: nothing is held open or
    // asked again on a clock), the starred first and
    // then the newest, as the head's list has them: a box that finds a thread by the words
    // of its title, and a row a thread -- its star, its title (a tap opens it), when it last
    // changed, Rename in place and Delete, which asks a second press. A change is one of
    // the conversation's own commands, sent against the revision the room or this list
    // read: one the thread has moved past is refused, said, and the list read again --
    // never sent again by itself. The head's own list asks nothing more: the store reads
    // the room's thread again after every command it accepts, and that reading holds the
    // character's threads, which the head draws (`bankOf`).

    const THREAD_ARM_MS = 3000;
    const THREAD_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    // LLM Studio's star (mc_llm_chat_panel.STAR), drawn and never typed: the host's
    // theme swaps an emoji in a button for an icon and takes the button's words with it.
    const STAR_POINTS = "12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 "
        + "8.91 8.26 12 2";

    let threadsOpen = null;

    /** When a thread last changed, as LLM Studio's lists say it (its `_when`): "today
     *  14:05", "yesterday", "3 Dec", "3 Dec 2025"; nothing for a thread with no time. */
    function threadWhen(updated) {
        const stamp = Number(updated) || 0;
        if (stamp <= 0) return "";
        const moment = new Date(stamp * 1000);
        const today = new Date();
        const dayOf = (date) => new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
        const days = Math.round((dayOf(today) - dayOf(moment)) / 86400000);
        if (days === 0) {
            return "today " + String(moment.getHours()).padStart(2, "0") + ":"
                + String(moment.getMinutes()).padStart(2, "0");
        }
        if (days === 1) return "yesterday";
        const said = moment.getDate() + " " + THREAD_MONTHS[moment.getMonth()];
        return moment.getFullYear() === today.getFullYear() ? said : said + " " + moment.getFullYear();
    }

    function starIcon(on) {
        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("width", "18");
        svg.setAttribute("height", "18");
        svg.setAttribute("aria-hidden", "true");
        svg.setAttribute("focusable", "false");
        const shape = document.createElementNS(SVG_NS, "polygon");
        shape.setAttribute("points", STAR_POINTS);
        shape.setAttribute("fill", on ? "currentColor" : "none");
        shape.setAttribute("stroke", "currentColor");
        shape.setAttribute("stroke-width", "2");
        shape.setAttribute("stroke-linejoin", "round");
        svg.appendChild(shape);
        return svg;
    }

    // Each row's two pictures (2026-12-23: "I would like each thread on the list to contain
    // at least 2 sample images in that row ... as soon as I open the thread list, it needs
    // to immediately have all its content populated"): the small copies of what its newest
    // replies made, named by the list itself (mc_plus_jobs.samples). Kept by the page for as
    // long as it is open, apart from the conversation's own 48, and asked for before the
    // list is: the first THREAD_AHEAD threads' once the room has read its bank, a few at a
    // time so the conversation's own pictures are not kept waiting; the rest as they come
    // near. What a job made never changes, so an address is asked for once.
    const THREAD_AHEAD = 24;
    const THREAD_AT_ONCE = 3;
    const THREAD_AHEAD_MS = 600;
    const threadStills = new Map();      // address -> {made, asked}: its blob URL, its promise
    const threadQueue = [];
    let threadFetching = 0;
    let threadAheadTimer = 0;

    /** A row's picture: its blob URL, asked for once; a failure is asked for again. */
    function threadStill(store, address, later) {
        let held = threadStills.get(address);
        if (held) return held.asked;
        held = {made: "", asked: null};
        threadStills.set(address, held);
        held.asked = store.fetchPicture(address, false, {later}).then((made) => {
            held.made = made;
            return made;
        }, (error) => {
            threadStills.delete(address);
            throw error;
        });
        return held.asked;
    }

    function threadAheadNext(store) {
        while (threadFetching < THREAD_AT_ONCE && threadQueue.length) {
            const address = threadQueue.shift();
            if (threadStills.has(address)) continue;
            threadFetching += 1;
            threadStill(store, address, true).catch(() => null).then(() => {
                threadFetching -= 1;
                threadAheadNext(store);
            });
        }
    }

    /** The first threads' pictures, asked for before the list is opened. */
    function threadsAhead(store, listed) {
        if (!store) return;
        threadQueue.length = 0;
        listed.slice(0, THREAD_AHEAD).forEach((row) => threadPictures(row).forEach((one) => {
            if (!threadStills.has(one.url)) threadQueue.push(one.url);
        }));
        window.clearTimeout(threadAheadTimer);
        if (threadQueue.length) threadAheadTimer = window.setTimeout(() => threadAheadNext(store), THREAD_AHEAD_MS);
    }

    /** The pictures the list names for a thread, at most two: `[{kind, url}]`. */
    function threadPictures(row) {
        return (Array.isArray(row && row.pictures) ? row.pictures : []).filter((one) => one && one.url).slice(0, 2)
            .map((one) => ({kind: one.kind === "video" ? "video" : "image", url: String(one.url)}));
    }

    /** The list as the server answers it, as the sheet draws it: a thread with its
     *  branches is one row, standing for the one `open` where it is of them, else the one
     *  that changed last. `members` is every thread of the row, its own last: what a
     *  rename, a star or a delete goes through. */
    function threadRows(listed, open) {
        const one = (thread) => ({
            thread_id: String(thread.thread_id || ""), title: String(thread.title || ""),
            updated: Number(thread.updated) || 0, pinned: !!thread.pinned,
            revision: thread.revision !== undefined ? thread.revision : null,
        });
        return families((Array.isArray(listed) ? listed : []).filter((thread) => thread && thread.thread_id), open)
            .map((family) => {
                const members = family.members.filter((thread) => thread !== family.thread)
                    .concat([family.thread]).map(one);
                return Object.assign(one(family.thread), {members, pictures: threadPictures(family.thread),
                    pinned: members.some((member) => member.pinned),
                    updated: Math.max.apply(null, members.map((member) => member.updated))});
            });
    }

    /** A revision as a command is sent against it: a number, or an older file's
     *  fingerprint; null when there is none to send. */
    function revisionToken(revision) {
        if (revision === undefined || revision === null || revision === "") return null;
        return typeof revision === "number" ? {kind: "revision", value: revision}
            : {kind: "legacy", fingerprint: String(revision)};
    }

    /** The room's threads on the pop-over, from the bar's switcher -- as the room last read them, at
     *  once, and then read afresh; the one open already when it is. */
    function openThreads(room) {
        const sheets = sheetApi();
        if (!sheets) {
            logged("The pop-over did not load, so your threads cannot be shown. Reload the page.", "warn");
            return null;
        }
        if (threadsOpen && !threadsOpen.closed) return threadsOpen;
        const selection = () => (room.view && room.view.selection) || {};
        const character = String(selection().character || "");
        if (!character) {
            room.tell("Choose who you are talking to in LLM Studio's Conversation first.", "warn");
            return null;
        }
        // What the list shows, and what it is in the middle of: the thread whose title is
        // being changed (and the words typed), the one whose Delete waits for its second
        // press, and the ones whose change is on its way.
        const state = {rows: [], asked: 0, renaming: "", typed: null, armed: "", lapse: 0, busy: new Set(),
                       drawn: ""};
        // Each thread's pictures as drawn, moved into its row when the list is drawn again
        // rather than made again: a picture made again blinks.
        const stills = new Map();
        const roomThread = () => String(selection().thread || "");
        let sheet = null;
        sheet = sheets.open({
            name: "plus-threads", title: "Threads", subtitle: character + "’s Conversation+ threads",
            kind: "plus",
            // Escape, while a title is being changed, puts the change away and leaves the
            // list open; Ctrl+Enter saves it.
            request: (reason) => {
                if (reason === "escape" && state.renaming) {
                    const thread = state.renaming;
                    state.renaming = "";
                    state.typed = null;
                    draw({thread, act: "rename"});
                    return false;
                }
                return sheet.close(reason);
            },
            submit: () => {
                const row = state.rows.find((one) => one.thread_id === state.renaming);
                if (row) rename(row, state.typed === null ? row.title : state.typed);
            },
        });
        threadsOpen = sheet;
        const find = docMake("input", "mc-plus-threads-find");
        find.type = "search";
        find.placeholder = "Find a thread by its title";
        find.setAttribute("aria-label", "Find a thread by the words of its title");
        // The box stays at the top of the sheet's scroll.
        const bar = docMake("div", "mc-plus-threads-bar");
        bar.appendChild(find);
        const note = docMake("p", "mc-plus-note mc-plus-threads-note", "Loading your threads…");
        const list = docMake("ul", "mc-plus-threads");
        list.setAttribute("aria-label", character + "’s Conversation+ threads");
        const none = docMake("p", "mc-plus-note mc-plus-threads-none", "No thread's title holds those words.");
        none.hidden = true;
        sheet.body.appendChild(bar);
        sheet.body.appendChild(note);
        sheet.body.appendChild(list);
        sheet.body.appendChild(none);
        const done = docButton("mc-sheet-done", "Done");
        done.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(done);

        /** The rows that hold every word typed in the find box, the rest hidden. */
        const look = () => {
            const words = String(find.value || "").toLowerCase().split(/\s+/).filter(Boolean);
            let shown = 0;
            Array.prototype.forEach.call(list.children, (item) => {
                const named = String(item.getAttribute("data-title") || "").toLowerCase();
                const hit = words.every((word) => named.indexOf(word) !== -1);
                item.hidden = !hit;
                if (hit) shown += 1;
            });
            none.hidden = !state.rows.length || shown > 0;
        };
        find.addEventListener("input", look);

        /** What a drawing of `rows` shows: the same twice is not drawn twice. */
        const asDrawn = (rows) => JSON.stringify([rows, roomThread()]);

        /** A thread's pictures, side by side, a video's its first frame marked ▶; a tap
         *  opens the thread, as its title does. Null for a thread that made none. One
         *  that cannot be shown leaves no gap. */
        const stillsFor = (row) => {
            if (!row.pictures.length) return null;
            const named = row.pictures.map((one) => one.url).join(" ");
            const held = stills.get(row.thread_id);
            if (held && held.named === named) return held.node;
            const store = room.store();
            const node = docMake("div", "mc-plus-thread-stills");
            // The title beside them says and opens the same.
            node.setAttribute("aria-hidden", "true");
            node.addEventListener("click", () => {
                const now = state.rows.find((one) => one.thread_id === row.thread_id);
                if (now) openRow(now);
            });
            row.pictures.forEach((one) => {
                const frame = docMake("span", "mc-plus-thread-still");
                const still = docMake("img");
                still.alt = "";
                still.draggable = false;
                frame.appendChild(still);
                if (one.kind === "video") frame.appendChild(docMake("span", "mc-plus-thread-mark", "▶"));
                node.appendChild(frame);
                const gone = () => frame.remove();
                still.addEventListener("error", gone);
                const kept = threadStills.get(one.url);
                if (kept && kept.made) still.src = kept.made;
                else if (store) whenNear(frame, () => threadStill(store, one.url).then((made) => {
                    still.src = made;
                }, gone));
            });
            stills.set(row.thread_id, {named, node});
            return node;
        };

        /** The list drawn again from `state.rows`. The keyboard goes to `focus`,
         *  `{thread, act}`, when it is given -- a control of the row just pressed -- else
         *  back to the control it was on, in the same thread's row (a box's caret kept);
         *  a row that has gone leaves it on the row now in its place, else the find box. */
        const draw = (focus) => {
            if (sheet.closed) return;
            const active = document.activeElement;
            const was = active && list.contains(active) ? active.closest(".mc-plus-thread") : null;
            const back = focus || (was ? {thread: was.getAttribute("data-thread"),
                                          act: active.getAttribute("data-act") || ""} : null);
            const at = was ? Array.prototype.indexOf.call(list.children, was) : -1;
            const caret = !focus && was && typeof active.selectionStart === "number"
                ? [active.selectionStart, active.selectionEnd] : null;
            while (list.firstChild) list.removeChild(list.firstChild);
            // Drawn only once the list has been read: "Loading…" until then.
            note.hidden = state.rows.length > 0;
            note.textContent = "No Conversation+ threads yet. New thread starts one.";
            state.rows.forEach((row) => list.appendChild(rowFor(row)));
            state.drawn = asDrawn(state.rows);
            look();
            if (!back) return;
            const item = Array.prototype.find.call(list.children,
                (node) => node.getAttribute("data-thread") === back.thread);
            const instead = !item && at >= 0 ? list.children[Math.min(at, list.children.length - 1)] : null;
            const target = item ? item.querySelector("[data-act=\"" + back.act + "\"]")
                : (instead ? instead.querySelector("[data-act=\"open\"]") : find);
            if (!target) return;
            try {
                target.focus({preventScroll: true});
            } catch (error) { /* fine */ }
            if (back.act !== "title" || typeof target.setSelectionRange !== "function") return;
            // A title box shown for a change: all of it chosen, to be typed over; drawn
            // again while it is typed in, the caret where it was.
            if (caret) target.setSelectionRange(caret[0], caret[1]);
            else if (state.typed === null) target.select();
        };

        /** One thread's row: its star, its title (a tap opens it), when it last changed,
         *  Rename and Delete -- or, while its title is changed, a box with Save and Cancel. */
        const rowFor = (row) => {
            // Never empty: a thread with no title of its own is listed as LLM Studio names it.
            const named = row.title;
            const here = roomThread() === row.thread_id;
            const busy = state.busy.has(row.thread_id);
            const item = docMake("li", "mc-plus-thread");
            item.setAttribute("data-thread", row.thread_id);
            item.setAttribute("data-title", named);
            if (here) item.setAttribute("aria-current", "true");
            if (busy) item.setAttribute("aria-busy", "true");
            const star = docButton("mc-plus-thread-star", undefined,
                row.pinned ? "Remove from favourites" : "Add to favourites: it stays at the top");
            star.setAttribute("data-act", "star");
            star.setAttribute("aria-label", "Favourite: " + named);
            star.setAttribute("aria-pressed", row.pinned ? "true" : "false");
            star.appendChild(starIcon(row.pinned));
            star.addEventListener("click", () => setStar(row));
            item.appendChild(star);
            const words = docMake("div", "mc-plus-thread-words");
            const acts = docMake("div", "mc-plus-thread-acts");
            if (state.renaming === row.thread_id) {
                const box = docMake("input", "mc-plus-thread-title");
                box.type = "text";
                box.value = state.typed === null ? row.title : state.typed;
                box.setAttribute("data-act", "title");
                box.setAttribute("aria-label", "New title for " + named);
                box.readOnly = busy;
                words.appendChild(box);
                const save = docButton("mc-plus-thread-save", "Save", "Save the new title (Enter)");
                save.setAttribute("data-act", "save");
                save.disabled = !box.value.trim();
                const cancel = docButton("mc-plus-thread-cancel", "Cancel", "Keep the title as it was (Escape)");
                cancel.setAttribute("data-act", "cancel");
                box.addEventListener("input", () => {
                    state.typed = box.value;
                    save.disabled = !box.value.trim();
                });
                // Enter saves (Ctrl+Enter is the sheet's, which saves too); an Enter that
                // ends an input method's composition is the composition's. Its key press
                // is taken from the browser: by the time it lands, a save that was answered
                // at once has put the keyboard on Rename, which it would press.
                box.addEventListener("keydown", (event) => {
                    if (event.key !== "Enter" || event.isComposing) return;
                    event.preventDefault();
                    rename(row, box.value);
                });
                save.addEventListener("click", () => rename(row, box.value));
                cancel.addEventListener("click", () => {
                    if (state.busy.has(row.thread_id)) return;
                    state.renaming = "";
                    state.typed = null;
                    draw({thread: row.thread_id, act: "rename"});
                });
                acts.appendChild(save);
                acts.appendChild(cancel);
            } else {
                const open = docButton("mc-plus-thread-open", named,
                    here ? "The thread the room is on" : "Open this thread in the room");
                open.setAttribute("data-act", "open");
                open.addEventListener("click", () => openRow(row));
                words.appendChild(open);
                const when = threadWhen(row.updated);
                const many = row.members.length > 1;
                const said = [when ? "Changed " + when : "", many ? row.members.length + " branches" : "",
                              here ? "Open now" : ""].filter(Boolean).join(" · ");
                if (said) words.appendChild(docMake("span", "mc-plus-thread-when", said));
                const renaming = docButton("mc-plus-thread-rename", "Rename", "Change this thread's title");
                renaming.setAttribute("data-act", "rename");
                renaming.addEventListener("click", () => {
                    if (state.busy.has(row.thread_id)) return;
                    state.renaming = row.thread_id;
                    state.typed = null;
                    draw({thread: row.thread_id, act: "title"});
                });
                const armed = state.armed === row.thread_id;
                const whole = many ? "this thread and its " + row.members.length + " branches" : "this thread";
                const remove = docButton("mc-plus-thread-delete", !armed ? "Delete"
                    : (many ? "Delete all " + row.members.length + " branches? Press again" : "Delete? Press again"),
                    armed ? "Press again to delete " + whole : "Delete " + whole + ": it asks a second press");
                remove.setAttribute("data-act", "delete");
                if (armed) remove.setAttribute("data-armed", "1");
                remove.addEventListener("click", () => pressDelete(row));
                acts.appendChild(renaming);
                acts.appendChild(remove);
            }
            item.appendChild(words);
            // Not beside a title being changed, whose box needs the room.
            const shown = state.renaming === row.thread_id ? null : stillsFor(row);
            if (shown) item.appendChild(shown);
            item.appendChild(acts);
            // While its change is on its way, its presses do nothing; said, never
            // `disabled`, which would take the keyboard off the control it was on.
            if (busy) {
                Array.prototype.forEach.call(item.querySelectorAll("button"), (node) => {
                    node.setAttribute("aria-disabled", "true");
                });
            }
            return item;
        };

        /** The list as the server has it now: at the open and after every change. An
         *  answer to an earlier reading that lands after a later one, or after the list is
         *  put away, is not drawn and says nothing. */
        const read = () => {
            state.asked += 1;
            const asked = state.asked;
            const stale = () => sheet.closed || asked !== state.asked;
            return api("/threads?character=" + encodeURIComponent(character)).then((found) => {
                if (stale()) return false;
                const rows = threadRows(found && found.listed, roomThread());
                // What the next open shows at once.
                if (room.plusLoaded === character && Array.isArray(found && found.listed)) {
                    room.plusListed = found.listed;
                }
                // Nothing new is not drawn again: a row made again under a press loses it.
                // The rows stay the ones drawn, which their controls change.
                if (rows.length && asDrawn(rows) === state.drawn) return true;
                state.rows = rows;
                // A thread gone from the list is no longer being renamed: Escape is the
                // list's again.
                if (state.renaming && !state.rows.some((one) => one.thread_id === state.renaming)) {
                    state.renaming = "";
                    state.typed = null;
                }
                draw();
                return true;
            }, (error) => {
                if (stale()) return false;
                note.hidden = true;
                sheet.say(failure(error, "Your threads could not be read."), "warn");
                return false;
            });
        };

        /** What a change to `row`, or one thread of it, is sent against: the newer of the
         *  room's reading of it -- replies are written there while the sheet is over it --
         *  and this list's. */
        const revisionOf = (row) => {
            const conversation = room.view && room.view.conversation;
            const about = conversation && conversation.conversation;
            const mine = about && String(about.thread_id || "") === row.thread_id ? about.revision : null;
            if (mine === null || mine === undefined) return row.revision;
            if (typeof mine === "number" && typeof row.revision === "number") return Math.max(mine, row.revision);
            return mine;
        };

        /** `change` made to each thread of `row`, one after another, its own last: the last
         *  outcome, or null from the first that was not done. */
        const eachOf = (row, change) => row.members.reduce(
            (before, member) => before.then((done) => (done ? change(member) : null)), Promise.resolve(true));

        /** One of the conversation's commands on `row`'s thread -- or `thread`, another of
         *  its branches -- against `expected`: its outcome when it was done, else null, its
         *  refusal said and the list read again. */
        const send = (row, action, payload, expected, thread) => {
            const store = room.store();
            if (!store || typeof store.envelope !== "function" || typeof store.send !== "function") {
                sheet.say("The conversation is not connected yet.", "warn");
                return Promise.resolve(null);
            }
            state.busy.add(row.thread_id);
            // A reading asked for before this change knows nothing of it -- the one at the
            // open, when the press came first -- and would draw it back. Each change ends
            // in a reading of its own.
            state.asked += 1;
            draw();
            const envelope = store.envelope(action, {conversation: {character, thread_id: thread || row.thread_id},
                                                     expected_revision: expected, payload: payload || {}});
            const settle = () => {
                state.busy.delete(row.thread_id);
                draw();
            };
            return Promise.resolve(store.send(envelope)).then((outcome) => {
                settle();
                if (outcome && outcome.ok) return outcome;
                sheet.say(outcome && outcome.lost ? "No answer came, so your threads are read again. Look "
                    + "at the list before you press again."
                    : (outcome && outcome.error && outcome.error.message) || "That could not be done.", "warn");
                read();
                return null;
            }, (error) => {
                settle();
                sheet.say(failure(error, "That could not be done."), "warn");
                read();
                return null;
            });
        };

        /** The star: drawn as asked while the answer is on its way, and the list read
         *  again once it lands -- the starred come first. */
        const setStar = (row) => {
            if (state.busy.has(row.thread_id)) return Promise.resolve(false);
            const wanted = !row.pinned;
            row.pinned = wanted;
            // The row's own thread is starred; every one of them loses its star.
            const change = wanted ? send(row, "set_favourite", {favourite: true}, null)
                : eachOf(row, (one) => (one.pinned
                    ? send(row, "set_favourite", {favourite: false}, null, one.thread_id) : true));
            return change.then((outcome) => {
                if (!outcome) {
                    row.pinned = !wanted;
                    draw();
                    return false;
                }
                return read();
            });
        };

        const rename = (row, text) => {
            const title = String(text || "").trim();
            if (!title || state.busy.has(row.thread_id)) return Promise.resolve(false);
            if (title === row.title) {
                state.renaming = "";
                state.typed = null;
                draw({thread: row.thread_id, act: "rename"});
                return Promise.resolve(false);
            }
            if (!row.members.every((one) => revisionToken(revisionOf(one)))) {
                sheet.say("That thread could not be read just now, so its title was not changed. Try again.",
                          "warn");
                read();
                return Promise.resolve(false);
            }
            return eachOf(row, (one) => (one.title === title && one.thread_id !== row.thread_id ? true
                : send(row, "rename_thread", {title}, revisionToken(revisionOf(one)), one.thread_id))).then((outcome) => {
                // Refused: the box keeps what was typed, for another press once the list
                // is read again.
                if (!outcome) return false;
                state.renaming = "";
                state.typed = null;
                sheet.say("Renamed to “" + title + "”.");
                draw({thread: row.thread_id, act: "rename"});
                return read();
            });
        };

        /** Delete asks a second press within THREAD_ARM_MS; the first only says so. */
        const pressDelete = (row) => {
            if (state.busy.has(row.thread_id)) return Promise.resolve(false);
            window.clearTimeout(state.lapse);
            if (state.armed !== row.thread_id) {
                state.armed = row.thread_id;
                // One timer, cleared at every press: it is always the armed row's.
                state.lapse = window.setTimeout(() => {
                    state.armed = "";
                    draw();
                }, THREAD_ARM_MS);
                draw({thread: row.thread_id, act: "delete"});
                return Promise.resolve(false);
            }
            state.armed = "";
            return remove(row);
        };

        /** A thread deleted, against the revision and the title this list shows. The
         *  room, when it was on it, goes to the next thread in the list -- the one before
         *  it when it was the last -- or to a new one when none is left. */
        const remove = (row) => {
            if (!row.members.every((one) => revisionToken(revisionOf(one)))) {
                sheet.say("That thread could not be read just now, so it was not deleted. Try again.", "warn");
                read();
                return Promise.resolve(false);
            }
            const at = state.rows.indexOf(row);
            const rest = state.rows.filter((one) => one !== row);
            const next = rest.length ? rest[Math.min(Math.max(at, 0), rest.length - 1)] : null;
            // Whether the room was on it is asked as it is sent: a reading that lands
            // meanwhile may already have moved the room off a thread that is gone.
            const wasHere = row.members.some((one) => one.thread_id === roomThread());
            return eachOf(row, (one) => send(row, "delete_thread", {confirm_title: one.title},
                                             revisionToken(revisionOf(one)), one.thread_id)).then((outcome) => {
                if (!outcome) return false;
                const was = wasHere && String(selection().character || "") === character;
                state.rows = state.rows.filter((one) => one.thread_id !== row.thread_id);
                sheet.say("“" + row.title + "” is deleted.");
                draw();
                let moved = Promise.resolve(null);
                if (was) {
                    if (next) {
                        room.chooseThread(next.thread_id);
                    } else {
                        moved = room.newThread();
                    }
                }
                return Promise.resolve(moved).catch(() => null).then(read);
            });
        };

        /** A thread opened in the room, and the list put away; not one whose change is
         *  on its way -- it may be being deleted. */
        const openRow = (row) => {
            if (state.busy.has(row.thread_id)) return;
            sheet.close("open");
            if (String(selection().character || "") !== character) return;
            room.chooseThread(row.thread_id);
        };

        // The room's last reading, at once: nothing to wait for while the list is read.
        if (room.plusLoaded === character) state.rows = threadRows(room.plusListed, roomThread());
        if (state.rows.length) draw();
        read();
        return sheet;
    }

    // -- Branches: this conversation as a tree, on the pop-over (docs/28 §116) ------------- //
    //
    // 2026-12-25: "need a way to navigate all of these internal to thread branches ... a
    // special tree / branch layout I can trigger to see all the branches and I can tap at
    // once each node to see what message that branch spawned from". A row a stretch of
    // messages with no parting in it, drawn under the row it goes on from, its lines and
    // dots down the left -- the branch on screen in the accent. A tap on a row opens it: the
    // message it branches from, marked in the tree too, its own words, and Go to this
    // message. Read at each open and after a delete, nothing held open.

    let branchesOpen = null;

    /** Branches, for the thread on screen; with the message at `index`, that message's row
     *  open. The one open already when it is. */
    function openBranches(room, index) {
        const sheets = sheetApi();
        if (!sheets) {
            logged("The pop-over did not load, so the branches cannot be shown. Reload the page.", "warn");
            return null;
        }
        if (branchesOpen && !branchesOpen.closed) return branchesOpen;
        const selection = () => (room.view && room.view.selection) || {};
        const character = String(selection().character || "");
        const thread = String(selection().thread || "");
        if (!character || !thread) return null;
        const about = (room.view.conversation && room.view.conversation.conversation) || {};
        const state = {rows: [], threads: {}, open: "", armed: "", lapse: 0, busy: false, asked: 0};
        const sheet = sheets.open({name: "plus-branches", title: "Branches", subtitle: String(about.title || ""),
                                   kind: "plus"});
        branchesOpen = sheet;
        const note = docMake("p", "mc-plus-note mc-plus-branches-note", "Reading the branches…");
        const list = docMake("ul", "mc-plus-branches");
        list.setAttribute("aria-label", "This conversation’s branches");
        sheet.body.appendChild(note);
        sheet.body.appendChild(list);
        const done = docButton("mc-sheet-done", "Done");
        done.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(done);

        const byId = (id) => state.rows.find((row) => row.id === id) || null;
        const speaker = (role) => (role === "user" ? "You" : character);
        const under = (row) => state.rows.filter((one) => one.parent === row.id);

        /** The lines down the left of `row`: one up to the row it goes on from, one down to
         *  those that go on from it, and those of the rows above whose others come later;
         *  in the accent along the branch on screen. */
        const railsFor = (row) => {
            const rails = docMake("span", "mc-plus-branch-rails");
            rails.setAttribute("aria-hidden", "true");
            const line = (kind, column, here) => {
                const node = docMake("span", "mc-plus-branch-line " + kind + (here ? " here" : ""));
                node.style.setProperty("--column", String(column));
                rails.appendChild(node);
            };
            const at = state.rows.indexOf(row);
            for (let one = row; one && one.parent; one = byId(one.parent)) {
                const later = under(byId(one.parent)).filter((other) => state.rows.indexOf(other) > at);
                const column = one.depth - 1;
                if (one === row) {
                    line("up", column, row.here || later.some((other) => other.here));
                    line("across", column, row.here);
                }
                if (later.length) line(one === row ? "on" : "through", column, later.some((other) => other.here));
            }
            const next = under(row);
            if (next.length) line("down", row.depth, next.some((other) => other.here));
            const dot = docMake("span", "mc-plus-branch-dot");
            dot.style.setProperty("--column", String(row.depth));
            rails.appendChild(dot);
            return rails;
        };

        const metaOf = (row) => {
            const said = [];
            if (row.now) said.push("You are here");
            if (row.count > 1) said.push(row.count + " messages");
            if (row.children > 1) said.push("splits into " + row.children);
            else if (!row.children && row.version !== undefined) said.push("nothing written after it");
            if (!row.children && threadWhen(row.updated)) said.push(threadWhen(row.updated));
            return said.join(" · ");
        };

        /** What an open row says: the message it branches from, its own words in full, and
         *  where to go from it. */
        const detailsFor = (row) => {
            const box = docMake("div", "mc-plus-branch-more");
            const from = docMake("div", "mc-plus-branch-from");
            if (row.from) {
                from.appendChild(docMake("span", "mc-plus-branch-label", "Branches from"));
                const said = docButton("mc-plus-branch-source", undefined, "Show it in the tree");
                said.appendChild(docMake("b", "", speaker(row.from.role) + ": "));
                said.appendChild(document.createTextNode(row.from.text || "a picture"));
                said.addEventListener("click", () => {
                    const node = list.querySelector('[data-row="' + row.parent + '"]');
                    if (node) node.scrollIntoView({block: "center"});
                });
                from.appendChild(said);
            } else {
                from.appendChild(docMake("span", "mc-plus-branch-label", "The start of the conversation"));
            }
            box.appendChild(from);
            // In full where its row, two lines, cannot show it.
            if (row.role && (row.text.length > 80 || row.text.indexOf("\n") !== -1)) {
                box.appendChild(docMake("p", "mc-plus-branch-words", row.text));
            }
            const acts = docMake("div", "mc-plus-branch-acts");
            const go = docButton("mc-plus-branch-go", "Go to this message", "Show this branch, at this message");
            go.addEventListener("click", () => {
                if (state.busy) return;
                sheet.close("go");
                const to = {thread: row.thread, index: row.index};
                if (row.version !== undefined) to.version = row.version;
                room.goToMessage(to);
            });
            acts.appendChild(go);
            if (row.only) {
                const armed = state.armed === row.id;
                const remove = docButton("mc-plus-branch-delete", armed ? "Delete? Press again" : "Delete this branch",
                    armed ? "Press again to delete this branch" : "Delete this branch and everything written in "
                        + "it alone: it asks a second press");
                if (armed) remove.setAttribute("data-armed", "1");
                remove.addEventListener("click", () => pressDelete(row));
                acts.appendChild(remove);
            }
            box.appendChild(acts);
            return box;
        };

        const rowFor = (row) => {
            const open = state.open === row.id;
            const item = docMake("li", "mc-plus-branch");
            item.setAttribute("data-row", row.id);
            item.style.setProperty("--depth", String(row.depth));
            if (row.here) item.classList.add("here");
            if (row.now) item.setAttribute("aria-current", "true");
            if (!row.role || row.version !== undefined) item.classList.add("loose");
            const opened = byId(state.open);
            if (opened && opened.parent === row.id) item.classList.add("source");
            if (open) item.classList.add("open");
            item.appendChild(railsFor(row));
            const body = docMake("div", "mc-plus-branch-body");
            const head = docButton("mc-plus-branch-head", undefined);
            head.setAttribute("aria-expanded", String(open));
            const words = docMake("span", "mc-plus-branch-said");
            const line = docMake("span", "mc-plus-branch-text");
            if (row.role) line.appendChild(docMake("b", "", speaker(row.role) + ": "));
            line.appendChild(document.createTextNode(row.text || "a picture"));
            words.appendChild(line);
            const meta = metaOf(row);
            if (meta) words.appendChild(docMake("span", "mc-plus-branch-meta", meta));
            head.appendChild(words);
            const store = room.store();
            threadPictures(row).forEach((one) => {
                const still = docMake("img", "mc-plus-branch-still");
                still.alt = "";
                still.draggable = false;
                still.addEventListener("error", () => still.remove());
                head.appendChild(still);
                const kept = threadStills.get(one.url);
                if (kept && kept.made) still.src = kept.made;
                else if (store) whenNear(still, () => threadStill(store, one.url).then((made) => {
                    still.src = made;
                }, () => still.remove()));
            });
            head.addEventListener("click", () => {
                state.open = open ? "" : row.id;
                state.armed = "";
                draw(row.id);
            });
            body.appendChild(head);
            if (open) body.appendChild(detailsFor(row));
            item.appendChild(body);
            return item;
        };

        const draw = (focus) => {
            if (sheet.closed) return;
            while (list.firstChild) list.removeChild(list.firstChild);
            list.style.setProperty("--deepest", String(Math.max(1, ...state.rows.map((row) => row.depth))));
            state.rows.forEach((row) => list.appendChild(rowFor(row)));
            const target = focus && list.querySelector('[data-row="' + focus + '"] .mc-plus-branch-head');
            if (target) target.focus({preventScroll: true});
        };

        const read = (at) => {
            state.asked += 1;
            const asked = state.asked;
            const stale = () => sheet.closed || asked !== state.asked;
            return api("/tree?character=" + encodeURIComponent(character) + "&thread="
                       + encodeURIComponent(String(selection().thread || thread))).then((found) => {
                if (stale()) return false;
                state.rows = Array.isArray(found && found.rows) ? found.rows : [];
                state.threads = (found && found.threads) || {};
                note.textContent = state.rows.length > 1 ? "Tap a message to see where it branches from."
                    : "This conversation has no branches yet. Edit a message of yours or Retry a reply, and "
                        + "both ways are kept here.";
                const begins = state.rows.filter((row) => row.here && row.index === at && row.role)[0];
                state.open = begins ? begins.id : "";
                draw();
                const near = begins || state.rows.filter((row) => row.now)[0];
                const node = near && list.querySelector('[data-row="' + near.id + '"]');
                if (node && typeof node.scrollIntoView === "function") node.scrollIntoView({block: "nearest"});
                return true;
            }, (error) => {
                if (stale()) return false;
                note.textContent = "";
                sheet.say(failure(error, "The branches could not be read."), "warn");
                return false;
            });
        };

        const pressDelete = (row) => {
            if (state.busy) return;
            window.clearTimeout(state.lapse);
            if (state.armed !== row.id) {
                state.armed = row.id;
                state.lapse = window.setTimeout(() => {
                    state.armed = "";
                    draw();
                }, THREAD_ARM_MS);
                draw(row.id);
                return;
            }
            state.armed = "";
            const held = state.threads[row.only] || {};
            const store = room.store();
            const expected = revisionToken(held.revision);
            if (!store || typeof store.envelope !== "function" || !expected) {
                sheet.say("That branch could not be read just now, so it was not deleted. Try again.", "warn");
                return;
            }
            const wasHere = String(selection().thread || "") === row.only;
            state.busy = true;
            Promise.resolve(store.send(store.envelope("delete_thread", {
                conversation: {character, thread_id: row.only}, expected_revision: expected,
                payload: {confirm_title: String(held.title || "")}}))).then((outcome) => {
                state.busy = false;
                if (!outcome || !outcome.ok) {
                    sheet.say((outcome && outcome.error && outcome.error.message) || "That could not be done.", "warn");
                    return read(null);
                }
                sheet.say("That branch is deleted.");
                room.loadPlusThreads(true);
                const moved = wasHere && row.instead ? room.moveTo(character, row.instead) : null;
                return Promise.resolve(moved).then(() => read(null));
            }).catch((error) => {
                state.busy = false;
                sheet.say(failure(error, "That could not be done."), "warn");
            });
        };

        read(index);
        return sheet;
    }

    // -- the Gallery: every picture and video of the character's Conversation+ threads,
    //    a group a thread (docs/28 §31) ------------------------------------------------ //
    //
    // 2026-12-11: "a media gallery view for all the media grouped by its thread ... a
    // controller that lets me see the number of images or video thumbs per row, just as
    // the clipboard view does. And I should see stills with some sort of indicator that
    // it's a video ... if I tap on one, I should see the video start playing. Otherwise,
    // it's the first frame. And then I can go into full view from those. And the full
    // view lets me swipe left and right and have the same playback controls". On the
    // pop-over, read at each open (one request, nothing held open); a tile asks for its
    // small copy once it is near the view, and a video for its file once it is played.

    const GALLERY_ROW_KEY = "plus-gallery-per-row";
    const GALLERY_ROW_MIN = 1;
    const GALLERY_ROW_MAX = 10;
    const GALLERY_ROW_DEFAULT = 4;
    // What the Gallery leaves out, kept by this browser (2026-12-31: "we need a upscaled
    // only filter for gallery. Maybe a few other filters as well, like a way to turn off
    // user submitted media, or only a particular model that was used").
    const GALLERY_FILTER_KEY = "plus-gallery-filter";
    const GALLERY_KINDS = [["", "Pictures and videos"], ["image", "Pictures"], ["video", "Videos"]];

    let galleryOpen = null;

    /** How many tiles a row, as this browser keeps it. */
    function galleryPerRow() {
        // The slider it is given to keeps it between its own two ends.
        const found = Math.round(Number(stored(GALLERY_ROW_KEY, String(GALLERY_ROW_DEFAULT))));
        return isFinite(found) ? found : GALLERY_ROW_DEFAULT;
    }

    /** The Gallery's filters as this browser keeps them: `{kind, upscaled, made, model}`,
     *  `made` without your own, `model` a kind of model or a checkpoint ("family:Krea 2",
     *  "model:NAME"); "" and false ask for nothing. */
    function galleryFilter() {
        let found = null;
        try {
            found = JSON.parse(stored(GALLERY_FILTER_KEY, "null"));
        } catch (error) { /* none kept */ }
        found = found && typeof found === "object" ? found : {};
        return {kind: GALLERY_KINDS.some((one) => one[0] === found.kind) ? found.kind : "",
                upscaled: found.upscaled === true, made: found.made === true,
                model: /^(family|model):./.test(found.model) ? found.model : ""};
    }

    function galleryMatches(item, filter) {
        const at = filter.model.indexOf(":");
        const name = filter.model.slice(at + 1);
        return (!filter.kind || filter.kind === (item.kind === "video" ? "video" : "image"))
            && (!filter.upscaled || !!item.upscaled)
            && (!filter.made || !item.yours)
            && (!name || (filter.model.slice(0, at) === "family" ? item.family === name
                : (item.models || []).indexOf(name) !== -1));
    }

    /** The Gallery's filters in its bar, and what they leave: `{node, filter, know(items),
     *  say(shown, total)}`. `know` offers the models of what has come; `changed` is called
     *  as one is set. */
    function galleryFilters(changed) {
        const filter = galleryFilter();
        const node = docMake("div", "mc-plus-gallery-filters");
        const drawers = [];
        const draw = () => drawers.forEach((one) => one());
        const set = (changes) => {
            Object.assign(filter, changes);
            keep(GALLERY_FILTER_KEY, JSON.stringify(filter));
            draw();
            changed();
        };
        const choice = (name, title, options) => {
            const select = docMake("select", "mc-plus-gallery-choice mc-plus-gallery-" + name);
            select.title = title;
            select.setAttribute("aria-label", title);
            options.forEach(([value, words]) => select.appendChild(chosen(value, words)));
            select.addEventListener("change", () => set({[name]: select.value}));
            drawers.push(() => {
                select.value = filter[name];
                select.classList.toggle("on", !!filter[name]);
            });
            node.appendChild(select);
            return select;
        };
        const chosen = (value, words) => {
            const option = docMake("option", "", words);
            option.value = value;
            return option;
        };
        const press = (name, words, title) => {
            const one = docButton("mc-plus-gallery-press mc-plus-gallery-" + name, words, title);
            one.addEventListener("click", () => set({[name]: !filter[name]}));
            drawers.push(() => one.setAttribute("aria-pressed", String(filter[name])));
            node.appendChild(one);
        };
        choice("kind", "Pictures, videos or both", GALLERY_KINDS);
        press("upscaled", "Upscaled only", "Only what @upscale made");
        press("made", "Hide my uploads", "Leave out the pictures and videos you sent yourself");
        const model = choice("model", "The model it was made with", [["", "Any model"]]);
        const groups = {};
        [["family", "Kind of model"], ["model", "Checkpoint"]].forEach(([word, label]) => {
            groups[word] = docMake("optgroup");
            groups[word].label = label;
        });
        const known = new Set();
        const offer = (word, name) => {
            const value = word + ":" + name;
            if (!name || known.has(value)) return;
            known.add(value);
            const group = groups[word];
            // In its place: a list that is open is not made again under the hand.
            const after = [...group.children].find((one) => one.textContent.localeCompare(name) > 0) || null;
            group.insertBefore(chosen(value, name), after);
            if (!group.parentNode) {
                model.insertBefore(group, word === "family" && groups.model.parentNode ? groups.model : null);
            }
        };
        const said = docMake("span", "mc-plus-gallery-left");
        said.setAttribute("role", "status");
        const words = docMake("span");
        const clear = docButton("mc-plus-gallery-clear", "Clear filters", "Show everything again");
        clear.addEventListener("click", () => set({kind: "", upscaled: false, made: false, model: ""}));
        said.appendChild(words);
        said.appendChild(clear);
        node.appendChild(said);
        const on = () => !!(filter.kind || filter.upscaled || filter.made || filter.model);
        drawers.push(() => { said.hidden = !on(); });
        // The one chosen before stays in the list, whether or not anything here has it.
        if (filter.model) offer(filter.model.split(":", 1)[0], filter.model.slice(filter.model.indexOf(":") + 1));
        draw();
        return {
            node, filter,
            know: (items) => {
                items.forEach((item) => {
                    offer("family", String(item.family || ""));
                    (item.models || []).forEach((name) => offer("model", String(name)));
                });
                model.value = filter.model;
            },
            say: (shown, total) => { words.textContent = shown + " of " + total + " shown"; },
        };
    }

    /** A video played in its tile, or full screen: with sound when the browser lets it,
     *  else without -- the tap that asked can have passed while its file came. Only the
     *  browser's refusal of sound is tried again muted: a play cut short by a pause --
     *  the next tap, while its file was still coming -- stays paused, or a tap that
     *  paused it would set it playing again. */
    function playIn(video) {
        const played = video.play();
        if (played && typeof played.catch === "function") {
            played.catch((error) => {
                if (!error || error.name !== "NotAllowedError") return;
                video.muted = true;
                const again = video.play();
                if (again && typeof again.catch === "function") again.catch(() => null);
            });
        }
    }

    /** A video played over `still`, its first frame, in the Gallery's tile or a reply's:
     *  made, and its file asked for (`load`), the first time it is played. `host` says
     *  where it is (`data-playing`: loading, true, false, failed); `draw(video)` dresses
     *  it as it is made; `failed()` is told a file that could not be had. Answers
     *  `{toggle, rest, video}`: a tap's play or pause; the play a tap asked for taken back
     *  while its file comes; and the video once it has its file. */
    let filmNow = null;                  // the one video played in its place: every other is its first frame
    function playsInPlace(still, options) {
        const host = options.host;
        let video = null;
        // Its first frame again, as before it was played: another one's file is coming.
        const film = {still: () => {
            const was = video;
            video = null;
            wanted = false;
            host.removeAttribute("data-playing");
            if (!was) return;
            try {
                was.pause();
                was.removeAttribute("src");
                was.load();
            } catch (error) { /* gone */ }
            if (was.parentNode) was.parentNode.removeChild(was);
        }};
        // Whether it is to play once its file is here: a tap's, until another tap or the
        // full view takes it back -- never behind the full view.
        let wanted = false;
        const toggle = () => {
            if (!video) {
                if (filmNow && filmNow !== film) filmNow.still();
                filmNow = film;
                wanted = true;
                video = still.ownerDocument.createElement("video");
                const mine = video;
                video.playsInline = true;
                video.loop = true;
                video.preload = "auto";
                // Its first frame while its file comes, never a black box.
                if (still.getAttribute("src")) video.poster = still.getAttribute("src");
                if (options.draw) options.draw(video);
                still.parentNode.insertBefore(video, still.nextSibling);
                host.setAttribute("data-playing", "loading");
                video.addEventListener("play", () => host.setAttribute("data-playing", "true"));
                video.addEventListener("pause", () => host.setAttribute("data-playing", "false"));
                options.load().then((made) => {
                    if (video !== mine || !video.isConnected) return;
                    video.src = made;
                    if (wanted) playIn(video);
                    else host.setAttribute("data-playing", "false");
                }, () => {
                    if (video !== mine) return;
                    host.setAttribute("data-playing", "failed");
                    options.failed();
                });
                return;
            }
            if (!video.getAttribute("src")) {
                // A second tap while its file comes takes the first back.
                wanted = !wanted;
                host.setAttribute("data-playing", wanted ? "loading" : "false");
                return;
            }
            if (video.paused || video.ended) playIn(video);
            else video.pause();
        };
        return {toggle, rest: () => { wanted = false; },
                video: () => (video && video.getAttribute("src") ? video : null)};
    }

    /** What a hold in the Gallery's full view does to `item` of `group` (2026-12-13:
     *  "When i am looking at image / video full screen in the conversations+ gallery, i
     *  need a way of attaching that to my message. So lets make right click / long press
     *  touch screen / etc the trigger to attach that media quickly"). One of the thread
     *  the room is on is attached by its number, as a hold on its card attaches it, and one
     *  of another thread by its number and that thread's id: the server attaches the
     *  file it keeps, so nothing is uploaded or kept twice (2026-12-14). A second hold
     *  takes off what the first attached. */
    function galleryAttacher(item, group, room) {
        const kind = item.kind === "video" ? "video" : "image";
        const number = Number(item.number) || 0;
        // A group is a thread with its branches: each item says which it came in.
        const thread = String(item.thread || (group && group.thread_id) || "");
        const title = String((group && group.title) || "Untitled thread");
        const view = () => room.view || {};
        const here = () => {
            const about = view().conversation && view().conversation.conversation;
            const selection = view().selection || {};
            return !!thread && thread === String((about && about.thread_id) || selection.thread || "");
        };
        const cards = () => (typeof room.plusCards === "function" ? room.plusCards() : room.cards) || null;
        // Another thread's is attached by reference to that thread (2026-12-14: "it
        // should be stored on my host machine, So it should be recallable by any thread
        // that needs that content"): the server attaches the file it keeps, once on disk.
        const ref = () => (here() ? {kind, number}
            : {kind, number, thread, word: (kind === "video" ? "A video" : "A picture") + " from " + title});
        return {
            get word() {
                return here() ? mediaWord({kind, number}) : (kind === "video" ? "This video" : "This picture");
            },
            attach(viewer) {
                const media = viewer && viewer.nodes ? viewer.nodes.media : null;
                const found = cards();
                return found && number ? found.attach(ref(), media, null) : "";
            },
            attached() {
                const found = cards();
                const other = here() ? "" : thread;
                return !!found && found.attachedRefs().some((one) => one.kind === kind
                                                            && Number(one.number) === number
                                                            && String(one.thread || "") === other);
            },
        };
    }

    /** One of the strip's or the Gallery's: the thread and message it is in. */
    function galleryKey(item) {
        return [item.thread, item.index, item.kind, item.number].join(":");
    }

    /** One tile: a picture's small copy, or a video's first frame marked ▶ -- a clip of
     *  yours, kept for the model as frames no browser plays, its first frame marked
     *  Clip. A tap plays a video in its tile and pauses it again; a tap on a picture,
     *  and a double tap on either, shows it full screen, from where a swipe, ‹ › or the
     *  arrows move through the whole Gallery. */
    // Not `galleryTile`: that is the size of Again's row's pictures, above, and a second
    // declaration of a name in this one scope is the one every caller gets.
    function galleryItem(item, store, list, place) {
        const playable = !!item.playable;
        const tile = docMake("figure", "mc-plus-gallery-tile");
        tile.setAttribute("data-kind", playable ? "video" : (item.kind === "video" ? "clip" : "image"));
        tile.setAttribute("data-name", String(item.name || ""));
        tile.title = [item.label, item.name ? "@" + item.name : ""].filter(Boolean).join(" · ");
        const still = docMake("img", "mc-plus-gallery-still");
        still.alt = String(item.label || "");
        still.draggable = false;
        tile.appendChild(still);
        if (item.kind === "video") tile.appendChild(docMake("span", "mc-plus-gallery-mark", playable ? "▶" : "Clip"));
        // Full screen shows the whole picture, not the tile's small copy.
        wholes.set(still, () => store.picture(item.url));
        const film = playsInPlace(still, {
            host: tile,
            load: () => videoOf(store, item.url),
            failed: () => tile.classList.add("missing"),
            draw: (video) => {
                video.className = "mc-plus-gallery-video";
                video.addEventListener("play", onePlays);
            },
        });
        const full = (event) => {
            film.rest();
            // Its video goes on full screen from where it is, and waits in its tile.
            return openViewer(film.video() || still, {list, load: (url) => store.picture(url), url: item.url,
                                                      key: galleryKey(item), place,
                                                      counts: !!place && place.classList.contains("strip"),
                                                      film: (url) => videoOf(store, url), store,
                                                      look: (url) => viewOf(store, url, true),
                                                      quick: !playable && event ? {x: event.clientX, y: event.clientY}
                                                          : null});
        };
        onTaps(tile, {single: playable ? film.toggle : full, double: full, quick: !playable,
                      ready: () => {
                          if (item.kind !== "video") viewOf(store, item.url, true).catch(() => null);
                      }});
        whenNear(tile, () => store.picture(item.tile || item.url).then((made) => {
            still.src = made;
        }, () => tile.classList.add("missing")));
        return tile;
    }

    /** The Gallery's groups on its sheet: a thread's title, how many, Open thread, and
     *  its tiles, in the order they came. `{add(groups), end(), sift()}`: put in as each
     *  comes, over the line that says how many are still to come; `end`, once there are no
     *  more; `sift`, as a filter changes (`galleryFilters`): what it leaves out is hidden,
     *  a thread with nothing left with it, and full screen passes over it. */
    function drawnGallery(sheet, box, room, filters) {
        const store = room.store();
        const items = [];
        const sections = [];
        let ended = false;
        const none = docMake("p", "mc-plus-note mc-plus-gallery-none", "Nothing here matches these filters.");
        const matches = (item) => galleryMatches(item, filters.filter);
        const sift = () => {
            let left = 0;
            sections.forEach(({section, count, tiles}) => {
                const shown = tiles.filter(([item, tile]) => {
                    tile.hidden = !matches(item);
                    const video = tile.hidden ? tile.querySelector("video") : null;
                    if (video) video.pause();
                    return !tile.hidden;
                }).map(([item]) => item);
                section.hidden = !shown.length;
                left += shown.length;
                const pictures = shown.filter((item) => item.kind !== "video").length;
                const videos = shown.length - pictures;
                count.textContent = [pictures ? pictures + " picture" + (pictures === 1 ? "" : "s") : "",
                                     videos ? videos + " video" + (videos === 1 ? "" : "s") : ""]
                    .filter(Boolean).join(", ");
            });
            filters.say(left, items.length);
            if (ended && items.length && !left) box.appendChild(none);
            else none.remove();
        };
        // What a hold in the full view does to each (`galleryAttacher`).
        const attaching = new Map();
        // One of yours sent again in another conversation is one file: shown once, in the
        // first it came in here.
        const seen = new Set();
        // What the full view moves through: every one, a thread after another.
        // Go to message puts the Gallery away and shows it where it was made, whichever
        // branch of its thread that is.
        const goTo = (item) => (item.thread && item.index !== undefined && typeof room.goToMessage === "function"
            ? () => {
                sheet.close("open");
                room.goToMessage(item);
            } : null);
        const list = () => items.filter(matches).map((item) => ({kind: item.playable ? "video" : "image", url: item.url,
                                                 key: galleryKey(item), attacher: attaching.get(item),
                                                 goTo: goTo(item)}));
        const put = (group) => {
            const shown = (group.items || []).filter((item) => !item.same || !seen.has(item.same));
            shown.forEach((item) => {
                if (item.same) seen.add(item.same);
                items.push(item);
                attaching.set(item, galleryAttacher(item, group, room));
            });
            if (!shown.length) return;
            const section = docMake("section", "mc-plus-gallery-group");
            const head = docMake("div", "mc-plus-gallery-head");
            head.appendChild(docMake("b", "mc-plus-gallery-title", group.title || "Untitled thread"));
            const count = docMake("span", "mc-plus-gallery-count");
            head.appendChild(count);
            const open = docButton("mc-plus-gallery-open", "Open thread", "Go to this thread in the room");
            open.addEventListener("click", () => {
                sheet.close("open");
                room.chooseThread(String(group.thread_id || ""));
            });
            head.appendChild(open);
            section.appendChild(head);
            const grid = docMake("div", "mc-plus-gallery-grid");
            const tiles = shown.map((item) => [item, galleryItem(item, store, list, box)]);
            tiles.forEach(([, tile]) => grid.appendChild(tile));
            section.appendChild(grid);
            sections.push({section, count, tiles});
            filters.know(shown);
            box.insertBefore(section, box.querySelector(".mc-plus-gallery-more"));
        };
        return {
            add: (groups) => {
                if (!store) return;
                groups.forEach(put);
                sift();
                if (viewing && viewing.place === box) viewing.refresh();
            },
            sift,
            end: () => {
                ended = true;
                sift();
                if (items.length) return;
                box.appendChild(docMake("p", "mc-plus-note", "No pictures or videos yet. What your macros make, "
                    + "and the pictures you send, show here, a thread at a time."));
            },
        };
    }

    // -- Settings: the character's Conversation+ settings (2026-12-12: "I want this to be
    //    a very lightweight version of the conversation button we currently have in the
    //    conversation mode. Less options, just the important ones ... in conversation+
    //    mode, I want these settings to be separate from the Regular conversation mode. I
    //    want my characters to be consistent across all the conversation+
    //    conversations"), kept per character on the server (mc_llm_generation's
    //    Conversation+ layer), and the gallery's height, the size of the pictures in every card,
    //    kept by this browser. ----------------------------------------------------------- //

    let settingsOpen = null;

    const HISTORY_NOTE = "What you type after @ offers first what your last 50 messages used: "
        + "tools in every conversation, pictures and videos in this one.";
    const CLEAR_HISTORY = "Clear @ history";
    const CLEAR_HISTORY_AGAIN = "Clear it? Press again";
    const CLEAR_HISTORY_TITLE = "Forget what the @ list offers first, in every conversation";
    const CONFIRM_CLEAR_MS = 4000;

    /** A setting's value as the sheet says it: a number at its step's precision. */
    function settingWords(control, raw) {
        if (control.kind === "choice") {
            const chosen = (control.choices || []).filter((choice) => String(choice.value) === String(raw))[0];
            return chosen ? String(chosen.label) : String(raw);
        }
        const decimals = (String(control.step || 1).split(".")[1] || "").length;
        const value = Number(raw);
        return isFinite(value) ? value.toFixed(decimals) : String(raw);
    }

    /** Settings on the pop-over, the one open already when it is. */
    function openSettings(room) {
        const sheets = sheetApi();
        if (!sheets) {
            logged("The pop-over did not load, so the settings cannot be shown. Reload the page.", "warn");
            return null;
        }
        if (settingsOpen && !settingsOpen.closed) return settingsOpen;
        const view = (room && room.view) || {};
        const character = String((view.selection && view.selection.character) || "");
        if (!character) {
            if (room) room.tell("Choose who you are talking to in LLM Studio's Conversation first.", "warn");
            return null;
        }
        const sheet = sheets.open({name: "plus-settings", title: "Settings",
                                   subtitle: character + "’s Conversation+ threads", kind: "plus"});
        settingsOpen = sheet;
        const writes = docMake("section", "mc-plus-settings-part");
        writes.appendChild(docMake("h3", "mc-plus-settings-head", "How " + character + " writes"));
        writes.appendChild(docMake("p", "mc-plus-note", "The same in every Conversation+ thread with "
            + character + ". LLM Studio's Conversation keeps its own."));
        const box = docMake("div", "mc-plus-settings mc-plus-writes");
        box.appendChild(docMake("p", "mc-plus-note", "Reading the settings…"));
        writes.appendChild(box);
        const reset = docButton("mc-plus-settings-reset", "Back to the model's defaults",
                                "Forget every setting chosen here for " + character);
        reset.disabled = true;
        writes.appendChild(reset);
        const pictures = docMake("section", "mc-plus-settings-part");
        pictures.appendChild(docMake("h3", "mc-plus-settings-head", "Pictures"));
        const row = docMake("label", "mc-plus-settings-row mc-plus-settings-height");
        row.appendChild(docMake("span", "mc-plus-settings-label", "Picture height"));
        const range = docMake("input", "mc-plus-settings-range");
        range.type = "range";
        range.min = String(GALLERY_HEIGHT_MIN);
        range.step = "1";
        range.max = String(galleryHighest(window));
        range.value = String(galleryShown(window, 0));
        range.setAttribute("aria-label", "Picture height");
        row.appendChild(range);
        const count = docMake("span", "mc-plus-settings-value", range.value + " px");
        row.appendChild(count);
        pictures.appendChild(row);
        pictures.appendChild(docMake("p", "mc-plus-note", "How tall the pictures in a reply's gallery "
            + "are, each at its own shape. The slider under a gallery sets the same."));
        range.addEventListener("input", () => {
            count.textContent = setGalleryHeight(range.value) + " px";
        });
        // The @ list's history (mc_plus_history; 2026-12-15: "I should be able to erase
        // that history in the settings menu"): erased on a second press.
        const remembered = docMake("section", "mc-plus-settings-part");
        remembered.appendChild(docMake("h3", "mc-plus-settings-head", "The @ list"));
        remembered.appendChild(docMake("p", "mc-plus-note", HISTORY_NOTE));
        const clear = docButton("mc-plus-settings-clear", CLEAR_HISTORY, CLEAR_HISTORY_TITLE);
        remembered.appendChild(clear);
        clear.addEventListener("click", () => {
            if (clear.disabled) return;
            if (clear.getAttribute("data-armed") !== "1") {
                clear.setAttribute("data-armed", "1");
                clear.textContent = CLEAR_HISTORY_AGAIN;
                window.setTimeout(() => {
                    if (clear.getAttribute("data-armed") !== "1") return;
                    clear.removeAttribute("data-armed");
                    clear.textContent = CLEAR_HISTORY;
                }, CONFIRM_CLEAR_MS);
                return;
            }
            clear.removeAttribute("data-armed");
            clear.textContent = CLEAR_HISTORY;
            clear.disabled = true;
            api("/history", {json: {clear: true}}).then((found) => {
                atHistory.tools = {};
                atHistory.media = {};
                atHistory.at = 0;
                clear.disabled = false;
                if (!sheet.closed) sheet.say((found && found.said) || "The @ history is cleared.");
            }, (error) => {
                clear.disabled = false;
                if (sheet.closed) return;
                sheet.say(failure(error, "The @ history could not be cleared."), "warn");
            });
        });
        const thread = String((view.selection && view.selection.thread) || "");
        if (thread) sheet.body.appendChild(askSettings(room, sheet));
        if (thread) sheet.body.appendChild(tokenSettings(sheet, character, thread));
        sheet.body.appendChild(writes);
        sheet.body.appendChild(cardSettings(sheet));
        sheet.body.appendChild(pictures);
        sheet.body.appendChild(spatialSettings(sheet));
        sheet.body.appendChild(madeNotesSettings(sheet));
        sheet.body.appendChild(remembered);
        const done = docButton("mc-sheet-done", "Done");
        done.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(done);
        const draw = (found) => drawSettings(sheet, box, reset, character, found);
        api("/settings?character=" + encodeURIComponent(character)).then(draw, (error) => {
            if (sheet.closed) return;
            while (box.firstChild) box.removeChild(box.firstChild);
            sheet.say(failure(error, "The settings could not be read."), "warn");
        });
        reset.addEventListener("click", () => {
            if (reset.disabled) return;
            reset.disabled = true;
            api("/settings", {json: {character, reset: true}}).then((found) => {
                draw(found);
                if (!sheet.closed) sheet.say(character + " writes with the model's defaults again.");
            }, (error) => {
                if (sheet.closed) return;
                reset.disabled = false;
                sheet.say(failure(error, "The settings could not be put back."), "warn");
            });
        });
        return sheet;
    }

    /** Ask first, this conversation's own (2026-12-26: "Ask first should go in settings"). */
    function askSettings(room, sheet) {
        const part = docMake("section", "mc-plus-settings-part mc-plus-ask");
        const row = docMake("div", "mc-plus-spatial-row");
        const toggle = docButton("mc-sheet-switch mc-plus-spatial-switch mc-plus-ask-switch", "",
                                 "Show what a macro will do, and run it only when you press Run");
        toggle.setAttribute("role", "switch");
        toggle.setAttribute("aria-label", "Ask first");
        toggle.appendChild(docMake("span", "mc-sheet-switch-track"));
        const draw = (on) => toggle.setAttribute("aria-checked", String(!!on));
        draw(room.plusOf(room.view).ask_first);
        row.appendChild(toggle);
        row.appendChild(docMake("span", "mc-plus-settings-label", "Ask first"));
        part.appendChild(row);
        part.appendChild(docMake("p", "mc-plus-note", "In this conversation, a card shows what a macro "
            + "will do and waits for you to press Run."));
        const whose = Object.assign({}, room.view.selection);
        toggle.addEventListener("click", () => {
            if (toggle.disabled) return;
            const wanted = toggle.getAttribute("aria-checked") !== "true";
            toggle.disabled = true;
            draw(wanted);
            room.setThread({ask_first: wanted}, whose).then((kept) => {
                toggle.disabled = false;
                if (kept || sheet.closed) return;
                draw(!wanted);
                sheet.say("That could not be changed.", "warn");
            });
        });
        return part;
    }

    // The token bar (2026-12-18: "a bar that shows how much of the conversation is taken
    // up in text, or media. Each media should be represented uniquely on the bar"): the
    // prompt this thread's next message is added to, as the server counts it
    // (mc_llm_prompt_parts) -- a segment a kind in one order, each picture or video its
    // own piece of its kind's, the pieces told apart by two shades -- with the legend's
    // numbers and the list of every picture and video, largest first, as its table.
    const TOKEN_KINDS = ["instructions", "text", "picture", "note", "finding", "video"];
    const TOKEN_MEDIA = ["picture", "note", "finding", "video"];
    const TOKEN_HOW = {picture: "seen as a picture", note: "its note", finding: "deep vision findings",
                       video: "the video or what was written of it"};
    const TOKEN_POINT = "Point at the bar, or a row below, to see what each part is.";
    const PICTURE_MODES = {message: "Only with its message", last: "The last one", every: "Every one"};

    function tokenWords(count) {
        return Number(count || 0).toLocaleString("en-US");
    }

    function tokenShare(part, whole) {
        if (!whole) return "0%";
        const share = 100 * part / whole;
        return (share > 0 && share < 1 ? "<1" : String(Math.round(share))) + "%";
    }

    /** What one picture or video takes, said as its parts. */
    function tokenItemWords(item) {
        return TOKEN_MEDIA.filter((kind) => item.by_kind && item.by_kind[kind])
            .map((kind) => TOKEN_HOW[kind] + " " + tokenWords(item.by_kind[kind]))
            .join(", ");
    }

    function tokenSettings(sheet, character, thread) {
        const part = docMake("section", "mc-plus-settings-part mc-plus-tokens");
        part.appendChild(docMake("h3", "mc-plus-settings-head", "This conversation's prompt"));
        const lead = docMake("p", "mc-plus-note mc-plus-tokens-lead", "Counting…");
        part.appendChild(lead);
        const bar = docMake("div", "mc-plus-tokens-bar");
        bar.setAttribute("role", "img");
        bar.hidden = true;
        part.appendChild(bar);
        const readout = docMake("p", "mc-plus-note mc-plus-tokens-readout", TOKEN_POINT);
        readout.setAttribute("aria-live", "polite");
        readout.hidden = true;
        part.appendChild(readout);
        const legend = docMake("ul", "mc-plus-tokens-legend");
        part.appendChild(legend);
        const list = docMake("details", "mc-plus-tokens-list");
        list.hidden = true;
        part.appendChild(list);

        function light(word, words) {
            bar.querySelectorAll(".mc-plus-tokens-piece").forEach((piece) => {
                piece.classList.toggle("lit", !!word && piece.getAttribute("data-word") === word);
            });
            bar.classList.toggle("lighting", !!word);
            readout.textContent = words || TOKEN_POINT;
        }

        function draw(found) {
            if (sheet.closed || !found) return;
            const total = Number(found.total) || 0;
            const limit = Number(found.limit) || 0;
            const about = found.exact ? "" : "about ";
            lead.textContent = total
                ? about + tokenWords(total) + " tokens in the prompt your next message is added to"
                  + (limit ? ", of " + tokenWords(limit) + " the model reads (" + tokenShare(total, limit) + ")" : "")
                  + ". Media takes " + tokenShare(found.media, total) + " of it. Pictures: "
                  + (PICTURE_MODES[found.pictures] || "") + "."
                : "Nothing to count yet.";
            while (bar.firstChild) bar.removeChild(bar.firstChild);
            while (legend.firstChild) legend.removeChild(legend.firstChild);
            while (list.firstChild) list.removeChild(list.firstChild);
            const kinds = {};
            (found.kinds || []).forEach((kind) => { kinds[kind.kind] = kind; });
            const items = found.items || [];
            TOKEN_KINDS.forEach((name) => {
                const kind = kinds[name];
                const tokens = kind ? Number(kind.tokens) || 0 : 0;
                if (tokens > 0) {
                    const segment = docMake("div", "mc-plus-tokens-kind");
                    segment.setAttribute("data-kind", name);
                    segment.style.flexGrow = String(tokens);
                    if (TOKEN_MEDIA.indexOf(name) >= 0) {
                        let shade = false;
                        items.forEach((item) => {
                            const own = Number(item.by_kind && item.by_kind[name]) || 0;
                            if (!own) return;
                            const piece = docMake("span", "mc-plus-tokens-piece" + (shade ? " shade" : ""));
                            shade = !shade;
                            piece.style.flexGrow = String(own);
                            piece.setAttribute("data-word", String(item.word));
                            const words = item.word + ": " + TOKEN_HOW[name] + ", " + tokenWords(own)
                                + " tokens (" + tokenShare(own, total) + ")";
                            piece.title = words;
                            piece.addEventListener("pointerenter", () => light(String(item.word), words));
                            segment.appendChild(piece);
                        });
                    } else {
                        const piece = docMake("span", "mc-plus-tokens-piece");
                        piece.style.flexGrow = "1";
                        const words = kind.label + ": " + tokenWords(tokens) + " tokens ("
                            + tokenShare(tokens, total) + ")";
                        piece.title = words;
                        piece.addEventListener("pointerenter", () => light("", words));
                        segment.appendChild(piece);
                    }
                    bar.appendChild(segment);
                }
                if (!kind) return;
                const row = docMake("li", "mc-plus-tokens-key");
                row.setAttribute("data-kind", name);
                const swatch = docMake("span", "mc-plus-tokens-swatch");
                swatch.setAttribute("aria-hidden", "true");
                row.appendChild(swatch);
                row.appendChild(docMake("span", "mc-plus-tokens-key-label", String(kind.label)));
                row.appendChild(docMake("span", "mc-plus-tokens-key-value",
                                        tokenWords(tokens) + " · " + tokenShare(tokens, total)));
                legend.appendChild(row);
            });
            bar.hidden = !total;
            readout.hidden = !total;
            bar.setAttribute("aria-label", (found.kinds || []).filter((kind) => kind.tokens > 0)
                .map((kind) => kind.label + " " + tokenShare(kind.tokens, total)).join(", "));
            bar.addEventListener("pointerleave", () => light("", ""));
            // The table: every picture and video, largest first.
            list.hidden = !items.length;
            if (!items.length) return;
            list.appendChild(docMake("summary", "mc-plus-tokens-list-head",
                                     "Each picture and video (" + items.length + ")"));
            const table = docMake("table", "mc-plus-tokens-table");
            const head = docMake("tr", "");
            ["", "What it takes", "Tokens"].forEach((words) => head.appendChild(docMake("th", "", words)));
            table.appendChild(head);
            items.slice().sort((one, other) => (other.tokens || 0) - (one.tokens || 0)).forEach((item) => {
                const row = docMake("tr", "mc-plus-tokens-row");
                row.appendChild(docMake("td", "mc-plus-tokens-word", String(item.word)));
                row.appendChild(docMake("td", "", tokenItemWords(item)));
                row.appendChild(docMake("td", "mc-plus-tokens-count",
                                        tokenWords(item.tokens) + " · " + tokenShare(item.tokens, total)));
                const words = item.word + ": " + tokenItemWords(item) + " (" + tokenShare(item.tokens, total) + ")";
                row.addEventListener("pointerenter", () => light(String(item.word), words));
                row.addEventListener("pointerleave", () => light("", ""));
                table.appendChild(row);
            });
            list.appendChild(table);
        }

        api("/tokens?character=" + encodeURIComponent(character) + "&thread=" + encodeURIComponent(thread))
            .then(draw, (error) => {
                if (sheet.closed) return;
                lead.textContent = failure(error, "The prompt could not be counted.");
            });
        return part;
    }

    // Enhanced deep vision in ⚙ Settings (docs/30-spatial.md §9.1): one switch for every
    // Conversation+ thread, the depth map's detail, and its one-click Set up --
    // 2026-12-18: "if we need a setup lets make that, id like a one click setup for these
    // new tools in settings". Set up, or the switch pressed while nothing is installed,
    // downloads OpenVINO and the three models once, checks they run, and turns it on.
    const SPATIAL_POLL_MS = 1200;
    // Note what macros make (mc_plus_made_notes, docs/28 §83; 2026-12-19: "yes build it
    // behind the switch, default off"): after a reply's results are in, the character
    // writes a note of each picture its macros made. Off until turned on.
    const MADE_NOTES_NOTE = "After a reply's pictures are made, the character looks at the newest "
        + "of each call, up to 8, and writes a note of each: what is in it, and where it differs "
        + "from what its prompt asked for. Your next message carries those notes. It runs while "
        + "you read and stops when you send. Videos are not looked at.";

    // How the language model and pictures use the card they share (mc_card_queue;
    // 2026-12-24: "build side by side as an option in the conversation+ settings. so when
    // on 3090, we can set to switch or side by side"): one choice for every conversation,
    // the same one LLM Studio's Setup has.
    const CARD_WORDS = {
        turns: "The LLM writes at full speed, leaves the card for the pictures, and comes back "
            + "when they are done.",
        side: "Both stay on the card and work at the same time. The LLM keeps less of itself "
            + "there, so it writes more slowly, and nothing waits or loads again.",
    };

    function cardSettings(sheet) {
        const part = docMake("section", "mc-plus-settings-part mc-plus-card");
        part.appendChild(docMake("h3", "mc-plus-settings-head", "The LLM and pictures on one card"));
        const group = docMake("div", "mc-plus-card-choices");
        group.setAttribute("role", "radiogroup");
        group.setAttribute("aria-label", "The LLM and pictures on one card");
        part.appendChild(group);
        const words = docMake("p", "mc-plus-note mc-plus-card-words", "Reading…");
        part.appendChild(words);
        const where = docMake("p", "mc-plus-note mc-plus-card-where");
        where.hidden = true;
        part.appendChild(where);
        let busy = false;
        let shown = null;

        function choose(mode) {
            if (busy || !shown || shown.mode === mode) return;
            const before = shown;
            busy = true;
            draw(Object.assign({}, shown, {mode}));
            api("/card", {json: {mode}}).then((found) => {
                busy = false;
                draw(found);
                if (!sheet.closed) sheet.say("Your next message or picture goes by it.");
            }, (error) => {
                busy = false;
                draw(before);
                if (!sheet.closed) sheet.say(failure(error, "That choice could not be kept."), "warn");
            });
        }

        function draw(found) {
            if (sheet.closed || !found) return;
            shown = found;
            if (!group.firstChild) {
                (found.choices || []).forEach((choice) => {
                    const button = docButton("mc-plus-card-choice", String(choice.label));
                    button.setAttribute("role", "radio");
                    button.setAttribute("data-mode", String(choice.value));
                    button.addEventListener("click", () => choose(String(choice.value)));
                    button.addEventListener("keydown", (event) => {
                        const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key];
                        if (!step) return;
                        event.preventDefault();
                        const all = Array.from(group.children);
                        const next = all[(all.indexOf(button) + step + all.length) % all.length];
                        next.focus();
                        choose(next.getAttribute("data-mode"));
                    });
                    group.appendChild(button);
                });
            }
            Array.from(group.children).forEach((button) => {
                const on = button.getAttribute("data-mode") === found.mode;
                button.setAttribute("aria-checked", on ? "true" : "false");
                button.tabIndex = on ? 0 : -1;
            });
            words.textContent = CARD_WORDS[found.mode] || "";
            where.hidden = !!found.shared;
            where.textContent = found.shared ? "" : (found.where
                ? "The LLM runs on the " + found.where + " now and pictures on another card, so this "
                  + "changes nothing until they share one."
                : "The LLM and pictures are not on one card now, so this changes nothing until they are.");
        }

        api("/card").then(draw, (error) => {
            if (sheet.closed) return;
            words.textContent = failure(error, "How the card is shared could not be read.");
        });
        return part;
    }

    function madeNotesSettings(sheet) {
        const part = docMake("section", "mc-plus-settings-part mc-plus-made-notes");
        part.appendChild(docMake("h3", "mc-plus-settings-head", "Note what macros make"));
        part.appendChild(docMake("p", "mc-plus-note", MADE_NOTES_NOTE));
        const row = docMake("div", "mc-plus-made-notes-row");
        const toggle = docButton("mc-sheet-switch mc-plus-made-notes-switch", "",
                                 "Note what macros make, in every Conversation+ thread");
        toggle.setAttribute("role", "switch");
        toggle.setAttribute("aria-checked", "false");
        toggle.disabled = true;
        toggle.appendChild(docMake("span", "mc-sheet-switch-track"));
        row.appendChild(toggle);
        const words = docMake("span", "mc-plus-made-notes-words", "Reading…");
        row.appendChild(words);
        part.appendChild(row);
        let busy = false;
        let shown = null;

        function draw(found) {
            if (sheet.closed || !found) return;
            shown = found;
            const on = !!found.on;
            toggle.setAttribute("aria-checked", on ? "true" : "false");
            toggle.classList.toggle("mc-sheet-switch-on", on);
            toggle.disabled = busy;
            words.textContent = on ? "On for every Conversation+ thread" : "Off";
        }

        api("/made-notes").then(draw, (error) => {
            if (sheet.closed) return;
            // Said in its own part: the rest of Settings works without it.
            words.textContent = failure(error, "Whether macros' pictures are noted could not be read.");
        });
        toggle.addEventListener("click", () => {
            if (toggle.disabled || busy || !shown) return;
            const wanted = !shown.on;
            busy = true;
            toggle.disabled = true;
            api("/made-notes", {json: {on: wanted}}).then((found) => {
                busy = false;
                draw(found);
            }, (error) => {
                busy = false;
                draw(shown);
                if (!sheet.closed) sheet.say(failure(error, wanted ? "Noting what macros make could not be turned on."
                    : "Noting what macros make could not be turned off."), "warn");
            });
        });
        return part;
    }

    const SPATIAL_NOTE = "With @deepvision, each person's pose and the picture's depth are "
        + "worked out on this machine and kept in the picture's notes, for every Conversation+ "
        + "thread. Off, @deepvision works as it always has.";

    function spatialSettings(sheet) {
        const part = docMake("section", "mc-plus-settings-part mc-plus-spatial");
        part.appendChild(docMake("h3", "mc-plus-settings-head", "Enhanced deep vision"));
        part.appendChild(docMake("p", "mc-plus-note", SPATIAL_NOTE));
        const switchRow = docMake("div", "mc-plus-spatial-row");
        const toggle = docButton("mc-sheet-switch mc-plus-spatial-switch", "",
                                 "Enhanced deep vision for every Conversation+ thread");
        toggle.setAttribute("role", "switch");
        toggle.setAttribute("aria-checked", "false");
        toggle.appendChild(docMake("span", "mc-sheet-switch-track"));
        switchRow.appendChild(toggle);
        const switchWords = docMake("span", "mc-plus-spatial-switch-words", "Off");
        switchRow.appendChild(switchWords);
        part.appendChild(switchRow);
        // Set up: what is not installed yet, in one press.
        const setupBox = docMake("div", "mc-plus-spatial-setup");
        const setupButton = docButton("mc-plus-spatial-setup-button", "Set up",
                                      "Download and install what Enhanced deep vision needs, then turn it on");
        setupBox.appendChild(setupButton);
        const setupWords = docMake("span", "mc-plus-note mc-plus-spatial-setup-words", "");
        setupBox.appendChild(setupWords);
        part.appendChild(setupBox);
        // How far it is.
        const progressBox = docMake("div", "mc-plus-spatial-progress");
        const bar = docMake("progress", "mc-plus-spatial-bar");
        bar.max = 1;
        bar.value = 0;
        bar.setAttribute("aria-label", "Setting up Enhanced deep vision");
        progressBox.appendChild(bar);
        const progressWords = docMake("span", "mc-plus-note mc-plus-spatial-progress-words", "");
        progressWords.setAttribute("aria-live", "polite");
        progressBox.appendChild(progressWords);
        part.appendChild(progressBox);
        // The depth map's detail.
        const detail = docMake("label", "mc-plus-spatial-detail");
        detail.appendChild(docMake("span", "mc-plus-settings-label", "Depth map detail"));
        const quality = docMake("select", "mc-plus-settings-choice mc-plus-spatial-quality");
        quality.setAttribute("aria-label", "Depth map detail");
        detail.appendChild(quality);
        detail.appendChild(docMake("span", "mc-plus-settings-value", ""));
        part.appendChild(detail);
        const status = docMake("p", "mc-plus-note mc-plus-spatial-status", "Reading…");
        part.appendChild(status);
        const tools = docMake("div", "mc-plus-spatial-tools");
        const again = docButton("mc-plus-spatial-again", "Install again",
                                "Download and install the runtime and its models again");
        const remove = docButton("mc-plus-spatial-remove", "Remove",
                                 "Remove the runtime and its models; what is kept of your pictures stays");
        tools.appendChild(again);
        tools.appendChild(remove);
        part.appendChild(tools);

        let shown = null;
        let timer = 0;
        let busy = false;

        function draw(found) {
            if (sheet.closed || !found) return;
            shown = found;
            noteSpatial(found);
            const runtime = found.runtime || {};
            const progress = runtime.progress || {};
            const supported = runtime.supported !== false;
            const settingUp = !!found.setting_up;
            const on = !!found.on;
            toggle.setAttribute("aria-checked", on ? "true" : "false");
            toggle.classList.toggle("mc-sheet-switch-on", on);
            toggle.disabled = busy || !supported;
            switchWords.textContent = on ? "On for every Conversation+ thread"
                : settingUp && found.on_when_ready ? "Turns on once it is set up"
                : found.ready ? "Off" : "Off: set up first";
            setupBox.hidden = !supported || !!found.ready || settingUp;
            setupButton.disabled = busy;
            setupButton.textContent = runtime.message && /again/.test(runtime.message) ? "Set up again" : "Set up";
            setupWords.textContent = runtime.bytes
                ? "One press downloads about " + sizeWords(runtime.bytes) + " once (OpenVINO and "
                  + "three models), checks they run here and turns it on."
                : "One press installs what it needs and turns it on.";
            progressBox.hidden = !settingUp && !progress.error;
            bar.hidden = !settingUp;
            bar.value = Number(progress.fraction) || 0;
            progressWords.textContent = progress.error ? "The set-up stopped: " + progress.error
                : String(progress.text || "Starting…") + (settingUp ? " You can close Settings: it carries on." : "");
            progressWords.classList.toggle("mc-plus-spatial-error", !!progress.error && !settingUp);
            while (quality.firstChild) quality.removeChild(quality.firstChild);
            (found.qualities || []).forEach((choice) => {
                const option = docMake("option", "", String(choice.label));
                option.value = String(choice.value);
                quality.appendChild(option);
            });
            quality.value = String(found.quality || "compact");
            quality.disabled = busy;
            detail.hidden = !found.ready;
            status.textContent = !supported ? String(runtime.message || "There is no runtime for this machine.")
                : found.ready ? String(runtime.message || "Installed") + "."
                    + (runtime.gpu_name ? " Runs on " + runtime.gpu_name
                       + ", or on the processor while the language model is there." : "")
                : settingUp ? "" : String(runtime.message || "");
            status.hidden = !status.textContent;
            tools.hidden = !found.ready || settingUp;
            again.disabled = busy;
            remove.disabled = busy;
            window.clearTimeout(timer);
            timer = 0;
            if (settingUp) timer = window.setTimeout(read, SPATIAL_POLL_MS);
        }

        function read() {
            timer = 0;
            if (sheet.closed) return;
            api("/spatial").then(draw, (error) => {
                if (sheet.closed) return;
                // Said in its own part: the rest of Settings works without it.
                status.textContent = failure(error, "Enhanced deep vision's state could not be read.");
                status.hidden = false;
                toggle.disabled = true;
            });
        }

        function send(body, why) {
            if (busy) return Promise.resolve(null);
            busy = true;
            if (shown) draw(shown);
            return api("/spatial", {json: body}).then((found) => {
                busy = false;
                draw(found);
                return found;
            }, (error) => {
                busy = false;
                if (shown) draw(shown);
                if (!sheet.closed) sheet.say(failure(error, why), "warn");
                return null;
            });
        }

        toggle.addEventListener("click", () => {
            if (toggle.disabled || !shown) return;
            const wanted = toggle.getAttribute("aria-checked") !== "true" && !shown.on_when_ready;
            send({on: wanted}, wanted ? "Enhanced deep vision could not be turned on."
                : "Enhanced deep vision could not be turned off.");
        });
        setupButton.addEventListener("click", () => {
            if (!setupButton.disabled) send({setup: true}, "The set-up could not be started.");
        });
        quality.addEventListener("change", () => {
            send({quality: quality.value}, "The depth map's detail could not be kept.");
        });
        again.addEventListener("click", () => {
            if (!again.disabled) send({install: true}, "The install could not be started.");
        });
        remove.addEventListener("click", () => {
            if (remove.disabled) return;
            if (remove.getAttribute("data-armed") !== "1") {
                remove.setAttribute("data-armed", "1");
                remove.textContent = "Remove? Press again";
                window.setTimeout(() => {
                    if (remove.getAttribute("data-armed") !== "1") return;
                    remove.removeAttribute("data-armed");
                    remove.textContent = "Remove";
                }, CONFIRM_CLEAR_MS);
                return;
            }
            remove.removeAttribute("data-armed");
            remove.textContent = "Remove";
            send({uninstall: true}, "It could not be removed.").then((found) => {
                if (found && !sheet.closed) {
                    sheet.say("Enhanced deep vision is removed and off. What it kept of your pictures stays.");
                }
            });
        });
        setupBox.hidden = true;
        progressBox.hidden = true;
        detail.hidden = true;
        tools.hidden = true;
        part.mcSpatialRead = read;
        read();
        return part;
    }

    function sizeWords(bytes) {
        const value = Number(bytes) || 0;
        if (value >= 1024 * 1024 * 1024) return (value / 1024 / 1024 / 1024).toFixed(1) + " GB";
        return Math.max(1, Math.round(value / 1024 / 1024)) + " MB";
    }

    /** The character's settings as the server answered: a row each, and Back to the
     *  model's defaults offered while one of them is the character's own. */
    function drawSettings(sheet, box, reset, character, found) {
        if (sheet.closed) return;
        while (box.firstChild) box.removeChild(box.firstChild);
        const controls = (found && Array.isArray(found.controls)) ? found.controls : [];
        if (found && found.model) {
            box.appendChild(docMake("p", "mc-plus-note mc-plus-settings-model", "Unchanged ones are "
                + found.model + "'s own."));
        }
        controls.forEach((control) => box.appendChild(settingRow(sheet, box, reset, character, control)));
        reset.disabled = !(found && Number(found.own) > 0);
    }

    function settingRow(sheet, box, reset, character, control) {
        const row = docMake("label", "mc-plus-settings-row" + (control.own ? " own" : ""));
        row.setAttribute("data-setting", control.key);
        row.title = (control.info ? control.info + " " : "") + (control.own ? "Chosen for " + character
            + ": Back to the model's defaults forgets it." : "The model's own.");
        row.appendChild(docMake("span", "mc-plus-settings-label", control.label));
        let input;
        if (control.kind === "choice") {
            input = docMake("select", "mc-plus-settings-choice");
            (control.choices || []).forEach((choice) => {
                const option = docMake("option", "", String(choice.label));
                option.value = String(choice.value);
                input.appendChild(option);
            });
        } else {
            input = docMake("input", "mc-plus-settings-range");
            input.type = "range";
            input.min = String(control.min);
            input.max = String(control.max);
            input.step = String(control.step);
        }
        input.value = String(control.value);
        input.setAttribute("data-key", control.key);
        input.setAttribute("aria-label", control.label);
        row.appendChild(input);
        const said = docMake("span", "mc-plus-settings-value", control.kind === "choice" ? ""
            : settingWords(control, control.value));
        row.appendChild(said);
        if (control.kind !== "choice") {
            input.addEventListener("input", () => {
                said.textContent = settingWords(control, input.value);
            });
        }
        input.addEventListener("change", () => {
            let value = input.value;
            if (control.kind === "choice") {
                const chosen = (control.choices || []).filter((choice) => String(choice.value) === input.value)[0];
                value = chosen ? chosen.value : input.value;
            } else {
                value = Number(input.value);
            }
            input.disabled = true;
            api("/settings", {json: {character, key: control.key, value}}).then((found) => {
                drawSettings(sheet, box, reset, character, found);
            }, (error) => {
                if (sheet.closed) return;
                input.disabled = false;
                input.value = String(control.value);
                said.textContent = control.kind === "choice" ? "" : settingWords(control, control.value);
                sheet.say(failure(error, "That setting could not be kept."), "warn");
            });
        });
        return row;
    }

    /** Gallery: every picture and video of the character's Conversation+ threads on the
     *  pop-over, read afresh; the one open already when it is. */
    function openGallery(room) {
        const sheets = sheetApi();
        if (!sheets) {
            logged("The pop-over did not load, so the Gallery cannot be shown. Reload the page.", "warn");
            return null;
        }
        if (galleryOpen && !galleryOpen.closed) return galleryOpen;
        const view = room.view || {};
        const character = String((view.selection && view.selection.character) || "");
        if (!character) {
            room.tell("Choose who you are talking to in LLM Studio's Conversation first.", "warn");
            return null;
        }
        const sheet = sheets.open({name: "plus-gallery", title: "Gallery",
                                   subtitle: character + "’s pictures and videos, a thread at a time",
                                   kind: "plus"});
        galleryOpen = sheet;
        // How many a row: the Clipboard's control, kept by this browser.
        const bar = docMake("div", "mc-plus-gallery-bar");
        const label = docMake("label", "mc-plus-gallery-per");
        label.appendChild(docMake("span", "", "Per row"));
        const range = docMake("input", "mc-plus-gallery-range");
        range.type = "range";
        range.min = String(GALLERY_ROW_MIN);
        range.max = String(GALLERY_ROW_MAX);
        range.step = "1";
        range.value = String(galleryPerRow());
        range.setAttribute("aria-label", "Pictures and videos per row");
        label.appendChild(range);
        const said = docMake("span", "mc-plus-gallery-value", range.value);
        label.appendChild(said);
        bar.appendChild(label);
        const box = docMake("div", "mc-plus-gallery");
        box.style.setProperty("--mc-plus-gallery-per-row", range.value);
        box.appendChild(docMake("p", "mc-plus-note", "Loading the Gallery…"));
        range.addEventListener("input", () => {
            const value = Math.max(GALLERY_ROW_MIN, Math.min(GALLERY_ROW_MAX, Math.round(Number(range.value)) || 1));
            box.style.setProperty("--mc-plus-gallery-per-row", String(value));
            said.textContent = String(value);
            keep(GALLERY_ROW_KEY, value);
        });
        let drawn = null;
        const filters = galleryFilters(() => { if (drawn) drawn.sift(); });
        bar.appendChild(filters.node);
        sheet.body.appendChild(bar);
        sheet.body.appendChild(box);
        const done = docButton("mc-sheet-done", "Done");
        done.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(done);
        drawn = drawnGallery(sheet, box, room, filters);
        readGallery(sheet, box, character, String((view.selection && view.selection.thread) || ""), drawn);
        return sheet;
    }

    /** The Gallery read a conversation at a time: the one on screen first, every branch of
     *  it, and then the others, the newest first, each drawn as it comes. All of them in
     *  one answer took longer than a request may, and none was shown (2026-12-30: "I also
     *  keep getting signal is aborted without reason when I try to open gallery"). One that
     *  cannot be read is left out, and said, with a press to try again. */
    function readGallery(sheet, box, character, thread, drawn) {
        const about = "/gallery?character=" + encodeURIComponent(character);
        const said = docMake("p", "mc-plus-note mc-plus-gallery-more");
        const words = docMake("span");
        const retry = docButton("mc-plus-gallery-retry", "Try again");
        said.appendChild(words);
        said.appendChild(retry);
        let begun = false;               // the conversation on screen is there
        let left = [];
        let failed = [];
        let total = 0;
        const say = (text, again) => {
            words.textContent = text;
            retry.hidden = !again;
            if (!text && !again) said.remove();
            else if (!said.isConnected) box.appendChild(said);
        };
        const next = () => {
            if (sheet.closed) return;
            if (!left.length) {
                say("", failed.length > 0);
                if (failed.length) {
                    sheet.say(failed.length + (failed.length === 1 ? " conversation" : " conversations")
                        + " could not be read.", "warn");
                } else drawn.end();
                return;
            }
            say("Loading your other conversations… " + (total - left.length) + " of " + total);
            const one = left.shift();
            api(about + "&family=" + encodeURIComponent(one), {deadline: GALLERY_MS}).then((found) => {
                if (!sheet.closed) drawn.add((found && found.groups) || []);
            }, () => { failed.push(one); }).then(next);
        };
        const start = (rest) => {
            sheet.say("");
            left = rest;
            total = left.length;
            failed = [];
            next();
        };
        const first = () => {
            say("Loading the Gallery…");
            api(about + "&thread=" + encodeURIComponent(thread), {deadline: GALLERY_MS}).then((found) => {
                if (sheet.closed) return;
                begun = true;
                drawn.add((found && found.groups) || []);
                start(((found && found.rest) || []).map(String));
            }, (error) => {
                if (sheet.closed) return;
                say("", true);
                sheet.say(failure(error, "The Gallery could not be read."), "warn");
            });
        };
        retry.addEventListener("click", () => {
            if (begun) start(failed);
            else first();
        });
        while (box.firstChild) box.removeChild(box.firstChild);
        first();
    }

    /** Learn: the guide on the pop-over, read afresh; the one open already when it is.
     *  From the room, **Ask about this** opens Learn's conversation with the character
     *  the room is talking to (`enterLearn`), unless the room is on it already. */
    function openLearn(room) {
        const sheets = sheetApi();
        if (!sheets) {
            logged("The pop-over did not load, so the guide cannot be shown. Reload the page.", "warn");
            return null;
        }
        if (learning && !learning.closed) return learning;
        const sheet = sheets.open({name: "plus-learn", title: "Learn Conversation+",
                                   subtitle: "How everything works, in short", kind: "plus"});
        learning = sheet;
        const asker = room || plus;
        let ask = null;
        if (asker && typeof asker.enterLearn === "function" && !asker.inLearn()) {
            const view = asker.view || {};
            const character = String((view.selection && view.selection.character) || "");
            ask = docButton("mc-sheet-use mc-plus-learn-ask", "Ask about this", character
                ? "Talk with " + character + " about Conversation+: they answer from its detailed guide"
                : "Choose who you are talking to in LLM Studio's Conversation first");
            ask.disabled = !character;
            ask.addEventListener("click", () => {
                sheet.close("done");
                asker.enterLearn();
            });
            sheet.start.appendChild(ask);
        }
        const find = docMake("input", "mc-plus-learn-find");
        find.type = "search";
        find.placeholder = "Find a topic: macro, video, re-roll…";
        find.setAttribute("aria-label", "Find a topic in the guide");
        find.disabled = true;
        // The box stays at the top of the sheet's scroll, so a topic can be looked
        // for again from anywhere in the guide.
        const bar = docMake("div", "mc-plus-learn-bar");
        bar.appendChild(find);
        const box = docMake("div", "mc-plus-learn");
        box.appendChild(docMake("p", "mc-plus-note", "Loading the guide…"));
        sheet.body.appendChild(bar);
        sheet.body.appendChild(box);
        const done = docButton("mc-sheet-done", "Done");
        done.addEventListener("click", () => sheet.close("done"));
        sheet.end.appendChild(done);
        api("/guide").then((found) => {
            // Learn's conversation runs only on the largest NVIDIA card (2026-12-12: "if I
            // need to keep it fast, it has to live on a 5090 ... Do not allow me to have
            // that chat and waste time loading it on any other processor"): greyed, with
            // the server's reason, while LLM Studio's model is set to run elsewhere.
            const learn = found && found.learn;
            if (ask && learn && learn.offered === false) {
                ask.disabled = true;
                ask.title = String(learn.reason || "Learn's conversation cannot run here.");
                if (!sheet.closed) sheet.say(ask.title);
            }
            drawGuide(sheet, box, find, guideParts(found.text));
        }, (error) => {
            if (sheet.closed) return;
            while (box.firstChild) box.removeChild(box.firstChild);
            sheet.say(failure(error, "The guide could not be read."), "warn");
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
            const facts = [macro.family_label, macro.kind_label, macro.via, macro.target_label]
                .filter(Boolean).join(" · ");
            words.appendChild(docMake("span", "mc-plus-macro-facts", facts));
            if (macro.label) words.appendChild(docMake("span", "mc-plus-macro-label", macro.label));
            const extras = [];
            if (macro.reference) extras.push(macro.reference);
            if (macro.prompt && macro.prompt.mode === "fixed") extras.push("Fixed prompt");
            if (macro.size) {
                extras.push(macro.size.mode === "picture" ? "Its picture's shape at " + macro.size.width
                    + "×" + macro.size.height + "'s area" : macro.size.width + "×" + macro.size.height);
            }
            if (macro.loras && macro.loras.length) {
                // "2 LoRAs, 1 scheduled": a WanGP LoRA whose strength changes by phase or step.
                const scheduled = macro.loras.filter((item) => /[,;:]/.test(String(item.multiplier || ""))).length;
                extras.push(macro.loras.length + " LoRA" + (macro.loras.length === 1 ? "" : "s")
                    + (scheduled ? ", " + scheduled + " scheduled" : ""));
            }
            const literal = macro.literals || {};
            const sides = [literal.positive ? "in front" : "", literal.negative ? "after" : ""].filter(Boolean);
            if (sides.length) extras.push("Literal " + sides.join(" and "));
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

    /** A setting's value as the macro shows it (mc_plus.setting_value): a seed is a new
     *  one each run unless one is kept -- saved by @NAME.update, or a WanGP snapshot's own
     *  -- since Forge's snapshot seed has never been used; a value @NAME.update saved
     *  says so. */
    function settingShown(row, target) {
        const value = row.value;
        const saved = row.saved ? " (saved)" : "";
        if (row.key === "seed") {
            const number = Number(value);
            if (!isFinite(number) || number < 0 || (target !== "wangp" && !row.saved)) {
                return "a new one each run" + saved;
            }
            return String(Math.round(number)) + (saved || " (fixed)");
        }
        if (value === true) return "on" + saved;
        if (value === false) return "off" + saved;
        const text = value === undefined || value === null ? "" : String(value);
        return (text === "" ? "(empty)" : text) + saved;
    }

    /** The sizes a macro's model may choose, a tick each, grouped by area -- Forge's 1,
     *  1.5 and 2 megapixels, WanGP's 480p, 720p... -- from the macro's `size_table`
     *  (mc_plus_size): the recommended ones of what its generator allows. Answers
     *  `{node, draw(table), read()}`: `read` answers the sizes unticked, with those
     *  unticked before that the table no longer shows (a Resolution Step changed). */
    function sizeChoices(model) {
        const node = docMake("div", "mc-plus-sizes");
        const said = docMake("span", "mc-plus-sizes-said");
        node.appendChild(said);
        const groups = docMake("div", "mc-plus-sizes-groups");
        node.appendChild(groups);
        const before = (Array.isArray(model.sizes_off) ? model.sizes_off : []).map(String);
        let rows = [];
        let ticks = new Map();
        const read = () => {
            const shown = new Set(rows.map((row) => row.value));
            const off = before.filter((value) => !shown.has(value));
            rows.forEach((row) => {
                const tick = ticks.get(row.value);
                if (tick && !tick.checked) off.push(row.value);
            });
            return off;
        };
        const say = () => {
            if (!rows.length) {
                said.textContent = "None: a call cannot change its size.";
                return;
            }
            const on = rows.filter((row) => ticks.get(row.value).checked).length;
            said.textContent = on + " of " + rows.length + " recommended sizes ticked";
        };
        const draw = (given) => {
            rows = (Array.isArray(given) ? given : []).filter((row) => row && typeof row.value === "string");
            ticks = new Map();
            while (groups.firstChild) groups.removeChild(groups.firstChild);
            const byGroup = new Map();
            rows.forEach((row) => {
                const group = String(row.group || "");
                if (!byGroup.has(group)) byGroup.set(group, []);
                byGroup.get(group).push(row);
            });
            byGroup.forEach((items, group) => {
                const line = docMake("div", "mc-plus-sizes-group");
                line.appendChild(docMake("span", "mc-plus-sizes-area", group));
                items.forEach((row) => {
                    const item = docMake("label", "mc-plus-size-choice");
                    const tick = docMake("input");
                    tick.type = "checkbox";
                    tick.checked = row.on !== false;
                    tick.setAttribute("data-size", row.value);
                    tick.setAttribute("aria-label", "The model may choose " + row.value
                        + (row.label ? ", " + row.label : ""));
                    tick.addEventListener("change", say);
                    ticks.set(row.value, tick);
                    item.appendChild(tick);
                    item.appendChild(docMake("span", "mc-plus-size-value", row.value.replace("x", "\u00d7")));
                    if (row.label) item.appendChild(docMake("span", "mc-plus-size-shape", row.label));
                    line.appendChild(item);
                });
                groups.appendChild(line);
            });
            say();
        };
        draw(model.size_table);
        return {node, draw, read};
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

    /** A macro's note, read-only under its About, as the model's list of macros has it --
     *  its name, what it makes, its model, its About, and a fixed prompt, how many
     *  pictures an edit reads or that it needs one (`mc_plus.macro_note`) -- drawn again
     *  as the form changes, from `model.note_words`. Never written by the model; nothing
     *  to edit (2026-12-22: "The macro notes should not be written by the LLM, it just
     *  needs to be extracted content from the full macro"). */
    function noteOf(model, after, fields) {
        const words = model && model.note_words;
        if (!words || typeof words !== "object" || !after) return null;
        const row = docMake("div", "mc-plus-field mc-plus-note");
        row.appendChild(docMake("span", "mc-plus-field-label", "Its note"));
        const line = docMake("div", "mc-plus-note-line");
        row.appendChild(line);
        row.appendChild(docMake("span", "mc-plus-hint",
                                "What the model reads of it when choosing a macro. How to prompt it, "
                                + "its settings and its sizes go to the model only while it is used."));
        const warn = docMake("span", "mc-plus-hint mc-plus-note-warn",
                             "No About yet: the model tells this macro from the others by its name alone.");
        row.appendChild(warn);
        after.after(row);
        const kinds = words.kinds || {};
        const draw = () => {
            const kind = String(fields.kind.value || "");
            const about = String(fields.label.value || "").trim().replace(/\s+/g, " ");
            const parts = [kinds[kind] || kind, String(words.family || "")];
            if (about) parts.push("\"" + about + "\"");
            const limit = Number(words.limit) || 1;
            if (kind === "edit") parts.push(limit > 1 ? "up to " + limit + " pictures" : "1 picture");
            else if (kind === "ref") parts.push("needs that picture, as picture=\"@image.N\"");
            else if (kind === "frame_video") parts.push("needs a picture");
            else if (kind === "ref_video") parts.push("takes that one picture, as picture=\"@image.N\", or "
                + "picture=\"none\" when the user wants none");
            if (fields.fixed.checked) parts.push("fixed prompt");
            line.textContent = "@" + (String(fields.name.value || "").trim() || "name") + ": "
                + parts.filter(Boolean).join(", ");
            warn.hidden = !!about;
        };
        [fields.name, fields.label, fields.kind, fields.writes, fields.fixed].forEach((node) => {
            node.addEventListener("input", draw);
            node.addEventListener("change", draw);
        });
        draw();
        return row;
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
        const aboutRow = field("About", label);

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
        noteOf(model, aboutRow, {name, label, kind, writes, fixed});

        // A Forge macro's own literals, put round the prompt exactly as written whatever the
        // model writes (mc_plus_forge.prepared): a LoRA's trigger words, a __wildcard__.
        const forge = model.target === "txt2img" || model.target === "img2img";
        const literalBox = (side, text) => {
            const box = docMake("textarea", "mc-plus-text mc-plus-literal mc-plus-literal-" + side);
            box.rows = 2;
            box.spellcheck = false;
            box.value = String(text || "");
            return box;
        };
        const literals = model.literals && typeof model.literals === "object" ? model.literals : {};
        const positive = forge ? literalBox("positive", literals.positive) : null;
        const negative = forge ? literalBox("negative", literals.negative) : null;
        if (forge) {
            field("Positive Literal", positive, "Put in front of the prompt the model writes, exactly as "
                + "written: a LoRA's trigger words, anything it must not leave out.");
            field("Negative Literal", negative, "Put after the prompt, exactly as written -- not Forge's "
                + "Negative Prompt. A __wildcard__ in the tab's prompt starts here.");
        }

        // The prompt the macro's snapshot was taken with (2026-12-13: "i would like the prompt
        // that that macro was created with to be in the macro"), read-only: it comes from the
        // snapshot, so this form never saves it, and it is drawn again when the snapshot is
        // taken again. It follows Prompt and the two literals, which go round the prompt that
        // runs and stay together. The model is told it only when a message asks to look at the
        // macro or to edit it (mc_plus.asked_in's "prompt").
        const madeWith = docMake("details", "mc-plus-made-with");
        const madeHead = docMake("summary", "mc-plus-made-with-head");
        const madeGlance = docMake("span", "mc-plus-made-with-glance");
        const madeText = docMake("div", "mc-plus-made-with-text");
        madeHead.appendChild(madeGlance);
        madeWith.appendChild(madeHead);
        madeWith.appendChild(madeText);
        const madeRow = field("Made with", madeWith, "The prompt its snapshot was taken with. The model "
            + "sees it only when you ask it to look at this macro or to edit it.", "div");
        const showMadeWith = (text) => {
            const words = String(text || "").trim();
            const line = words.replace(/\s+/g, " ");
            madeGlance.textContent = line.length > MADE_WITH_GLANCE
                ? line.slice(0, MADE_WITH_GLANCE).trimEnd() + "\u2026" : line;
            madeText.textContent = words;
            madeRow.hidden = !words;
        };
        showMadeWith(model.made_with);

        const size = model.size || null;
        // Its sides as its generator takes them: Forge's sliders' range and step, WanGP's
        // block (mc_plus_size). A size off the grid is refused at Save with the nearest.
        const held = model.size_limits && typeof model.size_limits === "object" ? model.size_limits : null;
        const side = (input, label) => {
            input.type = "number";
            input.min = String(held ? held.min : 64);
            input.max = String(held ? held.max : 4096);
            input.step = String(held ? held.step : 16);
            input.setAttribute("aria-label", label);
        };
        const sizes = docMake("div", "mc-plus-size");
        const keep = docMake("label", "mc-plus-radio");
        const sized = docMake("input");
        sized.type = "checkbox";
        sized.checked = !!size;
        keep.appendChild(sized);
        keep.appendChild(docMake("span", "", "Set a size"));
        const width = docMake("input", "mc-plus-number");
        side(width, "Width");
        width.value = size ? String(size.width) : "1024";
        const height = docMake("input", "mc-plus-number");
        side(height, "Height");
        height.value = size ? String(size.height) : "1024";
        const shape = docMake("label", "mc-plus-radio");
        const byPicture = docMake("input");
        byPicture.type = "checkbox";
        // A reference to video takes its reference's shape until you say otherwise.
        byPicture.checked = size ? size.mode === "picture" : model.kind === "ref_video";
        shape.appendChild(byPicture);
        shape.appendChild(docMake("span", "", "Take the picture's shape, at this area"));
        sizes.appendChild(keep);
        sizes.appendChild(width);
        sizes.appendChild(docMake("span", "mc-plus-by", "×"));
        sizes.appendChild(height);
        sizes.appendChild(shape);
        const showSize = () => {
            const picture = ["edit", "frame_video", "ref_video"].indexOf(kind.value) !== -1;
            width.disabled = !sized.checked;
            height.disabled = !sized.checked;
            shape.hidden = !picture;
            byPicture.disabled = !sized.checked || !picture;
        };
        const sizeField = field("Size", sizes, " ");
        const sizeHint = () => {
            sizeField.querySelector(".mc-plus-hint").textContent = kind.value === "ref_video"
                ? "Unset, the video takes your reference picture's shape, at the area the snapshot was taken with."
                : "Unset, it runs at the size the snapshot was taken with.";
        };
        sized.addEventListener("change", showSize);
        kind.addEventListener("change", () => {
            if (!size) byPicture.checked = kind.value === "ref_video";
            showSize();
            sizeHint();
        });
        showSize();
        sizeHint();

        // The sizes the model may choose when you ask for another size or shape: the
        // recommended ones of what its generator allows, a tick each (2026-12-12: "from
        // that list of allowable, our LLM should be left to decide from what is
        // recommended... which is a subset table"). Untick one to keep the model off it.
        const choices = sizeChoices(model);
        field("Sizes it may choose", choices.node, "When you ask for another size or shape, while Size is "
            + "ticked under Settings." + (model.allowed_sizes ? " Allowed: " + model.allowed_sizes : ""), "div");

        const loras = docMake("div", "mc-plus-loras");
        // Each WanGP LoRA's strengths by phase and step, under its row, one open at a time
        // (forge_assistant_strengths.js). They write in the row's own box, which is read.
        const strengths = new Map();
        let loraRun = model.lora_run || null;
        const addRow = (item) => {
            const row = docMake("div", "mc-plus-lora");
            const loraName = docMake("input", "mc-plus-input mc-plus-lora-name");
            loraName.type = "text";
            loraName.value = String((item && item.name) || "");
            loraName.placeholder = "LoRA name, as its tag writes it";
            loraName.setAttribute("aria-label", "LoRA name");
            // A WanGP LoRA's strength is WanGP's own token: one number, or a schedule --
            // a strength per guidance phase (1;0.5), per step (1,0.8,0.6), per step in each
            // phase (1,0.8;0.7,0.5) -- as the user's WanGP plugin writes it.
            const scheduled = model.target === "wangp";
            const weight = docMake("input", "mc-plus-number mc-plus-lora-weight"
                + (scheduled ? " mc-plus-lora-schedule" : ""));
            if (scheduled) {
                weight.type = "text";
                weight.spellcheck = false;
                weight.value = String(item && item.multiplier ? item.multiplier
                    : item && item.weight !== undefined ? item.weight : 1);
                weight.placeholder = "1, or 1;0.5, or 1,0.8,0.6";
                weight.title = "One strength, or WanGP's schedule: 1;0.5 a strength per phase, "
                    + "1,0.8,0.6 one per step, 1,0.8;0.7,0.5 per step in each phase";
                weight.setAttribute("aria-label", "Strength or schedule");
            } else {
                weight.type = "number";
                weight.step = "0.05";
                weight.min = "-10";
                weight.max = "10";
                weight.value = String(item && item.weight !== undefined ? item.weight : 1);
                weight.setAttribute("aria-label", "Weight");
            }
            const drop = docButton("mc-plus-lora-drop", "Remove", "Take this LoRA out");
            drop.addEventListener("click", () => {
                row.parentNode.removeChild(row);
                touched();
            });
            row.appendChild(loraName);
            row.appendChild(weight);
            row.appendChild(drop);
            if (scheduled && NS.loraStrengths) {
                const editor = NS.loraStrengths.attach({input: weight, run: loraRun, opened: () => {
                    strengths.forEach((other) => {
                        if (other !== editor) other.shut();
                    });
                }});
                strengths.set(row, editor);
                row.appendChild(editor.node);
            }
            loras.insertBefore(row, addLora);
        };
        const addLora = docButton("mc-plus-lora-add", "Add a LoRA");
        loras.appendChild(addLora);
        addLora.addEventListener("click", () => {
            addRow(null);
            touched();
        });
        (model.loras || []).forEach((item) => addRow(item));
        field("LoRAs", loras, model.target === "wangp" && NS.loraStrengths ? "Press a phase to edit its strength, "
            + "all the way or step by step. The box is the same in WanGP's notation." : "", "div");

        const settings = settingsBlock(options && options.retake);
        settings.draw(model.sheet, model.editable, model.target);
        field("Settings", settings.node, "Tick what the model may change when you ask it to, as \"use 40 "
            + "steps\"; everything else runs as the snapshot has it.", "div");

        // How to prompt it: three layers (docs/28 §69). The box is this macro's own; a new
        // macro starts it from your default for its model and kind, else the system's,
        // and nothing changes it afterwards but an edit or one of these buttons.
        const system = model.default_guides || {};
        const yours = Object.assign({}, model.your_guides || {});
        const starts = model.guides || {};
        const startFor = (value) => starts[value] || yours[value] || system[value] || "";
        const guide = docMake("textarea", "mc-plus-text mc-plus-guide");
        guide.rows = 8;
        guide.value = String(model.guide !== undefined && model.guide !== null ? model.guide
            : startFor(kind.value));
        const useSystem = docButton("mc-plus-guide-reset", "Use system default",
                                    "Put the system's how-to-prompt for this model and kind in the box");
        const useYours = docButton("mc-plus-guide-yours", "Use my default",
                                   "Put your default for this model and kind in the box");
        const saveYours = docButton("mc-plus-guide-save", "Save as my default",
                                    "New macros of this model and kind start with what is in the box");
        const clearYours = docButton("mc-plus-guide-clear", "Clear my default",
                                     "New macros of this model and kind start with the system's again");
        const guideNote = docMake("span", "mc-plus-hint mc-plus-guide-note", "");
        const kindWords = () => {
            const found = kinds.filter((item) => item.value === kind.value)[0];
            const familyWords = catalog.families[model.family] || model.family_label || "";
            return [familyWords, found ? found.label : kind.value].filter(Boolean).join(" · ");
        };
        let clearArmed = false;
        const paintGuide = () => {
            const mine = yours[kind.value];
            useYours.hidden = !mine;
            clearYours.hidden = !mine;
            clearYours.textContent = clearArmed ? "Clear it? Press again" : "Clear my default";
            const canSave = Boolean(model.family);
            saveYours.hidden = !canSave;
            guideNote.textContent = mine
                ? "Your default for " + kindWords() + " is set. Macros made before keep theirs."
                : "New " + kindWords() + " macros start with the system default.";
        };
        useSystem.addEventListener("click", () => {
            guide.value = system[kind.value] || "";
            touched();
        });
        useYours.addEventListener("click", () => {
            if (!yours[kind.value]) return;
            guide.value = yours[kind.value];
            touched();
        });
        const setYours = (text) => api("/guide-defaults", {json: {
            family: model.family, kind: kind.value, stitch: Boolean(model.stitch), text}}).then((found) => {
            yours[kind.value] = found && found.yours ? found.yours : null;
            if (found && found.system) system[kind.value] = found.system;
            clearArmed = false;
            paintGuide();
        }).catch((error) => {
            guideNote.textContent = failure(error, "Your default could not be saved.");
            logged(guideNote.textContent, "warn");
        });
        saveYours.addEventListener("click", () => {
            const text = guide.value.trim();
            if (!text) {
                guideNote.textContent = "Write something in the box first.";
                return;
            }
            setYours(text);
        });
        clearYours.addEventListener("click", () => {
            if (!clearArmed) {
                clearArmed = true;
                paintGuide();
                return;
            }
            setYours(null);
        });
        const guideButtons = docMake("div", "mc-plus-guide-buttons");
        [useSystem, useYours, saveYours, clearYours].forEach((item) => guideButtons.appendChild(item));
        const guideWrap = docMake("div", "mc-plus-guide-wrap");
        guideWrap.appendChild(guide);
        guideWrap.appendChild(guideButtons);
        guideWrap.appendChild(guideNote);
        // A new macro's guide follows its kind until it is changed by hand.
        let guideTouched = model.guide !== undefined && model.guide !== null;
        guide.addEventListener("input", () => { guideTouched = true; });
        kind.addEventListener("change", () => {
            clearArmed = false;
            if (!guideTouched && startFor(kind.value)) guide.value = startFor(kind.value);
            paintGuide();
        });
        paintGuide();
        field("How to prompt it", guideWrap, "Sent to the model only with a request that uses this macro.");

        const read = () => {
            const items = [];
            Array.prototype.forEach.call(loras.querySelectorAll(".mc-plus-lora"), (row) => {
                const loraName = row.querySelector(".mc-plus-lora-name").value.trim();
                const field = row.querySelector(".mc-plus-lora-weight");
                if (!loraName) return;
                if (field.classList.contains("mc-plus-lora-schedule")) {
                    // Kept as written; the server reads it as WanGP does and says when it cannot.
                    const token = field.value.replace(/\s+/g, "") || "1";
                    const first = Number(token.split(/[,;:]/)[0]);
                    items.push({name: loraName, weight: isFinite(first) ? first : 1, multiplier: token});
                } else {
                    const weight = Number(field.value);
                    items.push({name: loraName, weight: isFinite(weight) ? weight : 1});
                }
            });
            const body = {
                name: name.value.trim().replace(/^@/, "").toLowerCase(),
                label: label.value.trim(),
                kind: kind.value,
                prompt: {mode: fixed.checked ? "fixed" : "model", text: fixedText.value},
                size: sized.checked ? {width: Number(width.value), height: Number(height.value),
                                       mode: byPicture.checked && !byPicture.disabled ? "picture" : "fixed"} : null,
                loras: items,
                editable: settings.read(),
                sizes_off: choices.read(),
                guide: guide.value,
            };
            if (forge) body.literals = {positive: positive.value.trim(), negative: negative.value.trim()};
            return body;
        };
        return {node: form, read, dirty: () => changed, focus: () => name.focus(),
                setSettings: (sheet, editable) => settings.draw(sheet, editable, model.target),
                setSizes: (found) => choices.draw(found), setMadeWith: showMadeWith,
                // Whether the guide is not the one a new macro of its kind starts with.
                ownGuide: () => guide.value !== startFor(kind.value),
                setLoraRun: (found) => {
                    loraRun = found || null;
                    strengths.forEach((editor) => editor.setRun(loraRun));
                }};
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

    /** Whether to put what is being saved in the place of the macro that has its name: asked
     *  in the sheet, on what the server said (2026-12-24: "I should be able to save macro and
     *  overwrite an existing macro of the same name"). */
    function askReplace(sheet, name, then) {
        return sheet.ask("There is already a macro called @" + name + ". Replace it? " + then,
                         {keep: "Keep editing", discard: "", save: "Replace"}).then((answer) => answer === "save");
    }

    /** Edit one macro, on a sheet over the list. */
    function editMacro(macro, after) {
        const sheets = sheetApi();
        if (!sheets) return null;
        const label = SOURCE_LABELS[macro.target] || macro.target_label || "its tab";
        const retake = () => retakeSnapshot(macro).then((changed) => {
            if (sheet.closed || !changed) return null;
            form.setSettings(changed.sheet, changed.editable);
            form.setSizes(changed.size_table);
            form.setMadeWith(changed.made_with);
            form.setLoraRun(changed.lora_run);
            sheet.say("@" + macro.name + "'s settings were taken again from " + label + " as it is now.");
            return loadCatalog(true).then(() => {
                if (typeof after === "function") after();
                return changed;
            });
        }).catch((error) => {
            if (!sheet.closed) sheet.say(failure(error, "The snapshot could not be taken again."), "warn");
            return null;
        });
        const form = macroForm(macro, [macro.family_label, macro.target_label
            + (macro.stitch ? " with ImageStitch" : ""), macro.reference].filter(Boolean), {retake});
        let saving = false;
        const save = (replace) => {
            if (saving) return Promise.resolve(false);
            saving = true;
            const body = form.read();
            if (replace === true) body.replace = true;
            return api("/macros/" + encodeURIComponent(macro.id), {json: body}).then(() => {
                saving = false;
                sheet.close("done");
                return loadCatalog(true).then(() => {
                    if (typeof after === "function") after();
                    return true;
                });
            }).catch((error) => {
                saving = false;
                if (error && error.code === "taken" && replace !== true) {
                    return askReplace(sheet, body.name, "The other @" + body.name + " is deleted, and this macro has "
                        + "its name.").then((yes) => (yes ? save(true) : false));
                }
                sheet.say(failure(error, "It could not be saved."), "warn");
                return false;
            });
        };
        const sheet = sheets.open({
            name: "plus-macro", title: "@" + macro.name, subtitle: "Edit the macro", kind: "plus",
            submit: () => save(),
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
        saveButton.addEventListener("click", () => save());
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
        item.title = on ? "Make this thread an ordinary conversation again, listed in LLM Studio's Conversation"
            : "Let the model make pictures and videos in this thread with your macros: it is listed in "
                + "Conversation+ from then on, apart from LLM Studio's Conversation";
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
                        say(on ? "Conversation+ is on: this thread is one of Conversation+'s now."
                            : "Conversation+ is off: this thread is an ordinary conversation again.", "info");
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
                       found.target_label + (found.kind === "ref" ? " with MOSS Ref Fast: its picture goes in through ImageStitch"
                           : found.stitch ? " with ImageStitch: a reference to image" : ""),
                       found.reference].filter(Boolean);
        const form = macroForm({name: found.name, label: "", kinds: found.kinds, kind: found.kind,
                                prompt: {mode: "model", text: found.prompt || ""}, size: found.size
                                    ? {width: found.size.width, height: found.size.height, mode: "fixed"} : null,
                                loras: found.loras || [], guides: found.guides || {},
                                default_guides: found.default_guides || {},
                                your_guides: found.your_guides || {},
                                family: found.family, family_label: found.family_label,
                                stitch: Boolean(found.stitch),
                                sheet: found.sheet || [], editable: found.editable || [],
                                literals: found.literals || null, target: found.target,
                                size_table: found.size_table || [], allowed_sizes: found.allowed_sizes || "",
                                size_limits: found.size_limits || null, made_with: found.made_with || "",
                                lora_run: found.lora_run || null}, facts);
        sheet.body.appendChild(form.node);
        let saving = false;
        const save = (replace) => {
            if (saving) return Promise.resolve(false);
            saving = true;
            const body = Object.assign({preview: found.preview}, form.read());
            if (replace === true) {
                // The one replaced keeps its how-to-prompt while this form's is untouched.
                body.replace = true;
                if (!form.ownGuide()) delete body.guide;
            }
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
                if (error && error.code === "taken" && replace !== true) {
                    return askReplace(sheet, body.name, "This snapshot takes its place. Its About stays if yours is "
                        + "empty, and its how-to-prompt if you changed nothing in yours.")
                        .then((yes) => (yes ? save(true) : null));
                }
                sheet.say(failure(error, "It could not be saved."), "warn");
                return null;
            });
        };
        sheet.spec.submit = () => save();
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
        saveButton.addEventListener("click", () => save());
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

    /** The room's store: Conversation+'s own bank of threads (forge_assistant_store.js's
     *  `plusStore`), else the page's. */
    function roomStore() {
        if (typeof NS.plusStore === "function") return NS.plusStore();
        return theStore();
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
        if (!plus) plus = new Plus(roomStore());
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

    // -- a picture sent here from elsewhere on the page ----------------------------------- //
    // 2026-12-13: "I want an option within clipboard to send to Conversation+, and in that
    // mode it should just attach whatever I wanted to send as a part of the sending message,
    // as if I attached it manually. So I could also delete it from the Conversation+ ui."
    // Mini Paint NEO's Clipboard calls `window.mcPlus.attach` (docs/28 §63).

    const STUDIO_TAB = "tab_llm_studio";
    const MODE_RADIO = "mc-llm-mode";
    const ROOM_WAIT_MS = 20000;
    const ROOM_LOOK_MS = 100;

    /** What `ready` answers once it answers anything, looked at on this page alone
     *  every ROOM_LOOK_MS -- no request, nothing held open -- else null after `ms`. */
    function waitFor(ready, ms) {
        return new Promise((resolve) => {
            const until = Date.now() + ms;
            const again = () => {
                let found = null;
                try {
                    found = ready();
                } catch (error) {
                    found = null;
                }
                if (found) resolve(found);
                else if (Date.now() >= until) resolve(null);
                else window.setTimeout(again, ROOM_LOOK_MS);
            };
            again();
        });
    }

    /** LLM Studio's tab, opened as its own tab button opens it (the Forge Assistant's
     *  `switchWorkspace`, which leaves and takes up focus mode as a switch does). */
    function openStudioTab(shell) {
        return Promise.resolve(shell.switchWorkspace(STUDIO_TAB)).then((id) => id === STUDIO_TAB);
    }

    /** LLM Studio on Conversation+: its workspace radio's own choice pressed, as a hand
     *  presses it, so the tab's server hears the change (a press on the choice already
     *  made changes nothing). */
    function chooseRoomMode() {
        const holder = document.getElementById(MODE_RADIO);
        const choice = holder ? holder.querySelector('input[type="radio"][value="plus"]') : null;
        if (!choice) return false;
        choice.click();
        return true;
    }

    /** The room on screen with its own store read, or null. */
    function roomReady() {
        look();
        const room = current();
        return room && room.shown && room.view.ready ? room : null;
    }

    /** Where the room's message is: `{thread}` once it is on a thread of its own bank,
     *  read; `{none}` once it is on no thread with its bank read; else null, the room
     *  still on its way to one. */
    function roomWhere(room) {
        const view = room.view;
        const selection = view.selection || {};
        const character = String(selection.character || "");
        const thread = String(selection.thread || "");
        const about = view.conversation && view.conversation.conversation;
        // The bank's threads as the room keeps them: listed by the server, or read and
        // turned on (`keepToBank`). Learn's conversation is never one of them.
        if (thread && about && String(about.thread_id || "") === thread && room.plusThreads.has(thread)) {
            return {thread};
        }
        if (!thread && room.plusLoaded === character) return {none: true};
        return null;
    }

    /** The thread the room's message is on: the one it is on; on none, the one it
     *  would open (`findThread`), else a new one when the character has no
     *  Conversation+ thread at all. Null when there is none in time, or a new one
     *  could not be started (the room has said why). */
    function threadToWriteIn(room) {
        let started = null;
        let failed = false;
        return waitFor(() => {
            const where = roomWhere(room);
            if (!where || where.thread) return where;
            if (room.bankOf(room.view).length) {
                room.findThread();
            } else if (!started) {
                started = Promise.resolve(room.newThread()).then((made) => {
                    if (!made) failed = true;
                });
            }
            return failed ? {failed: true} : null;
        }, ROOM_WAIT_MS);
    }

    /** A refusal said where the sender now is -- LLM Studio's tab, opened for it: on the
     *  room's line while the room is on screen, else on the Forge Assistant's (both are
     *  logged, being amber). The sender says it too. */
    function sayThere(answer, room) {
        const shown = room || current();
        if (shown && shown.shown) shown.tell(answer.message, "warn");
        else NS.shell.tell(answer.message, "warn");
        return answer;
    }

    /**
     * Files from elsewhere on the page -- Mini Paint NEO's Clipboard's Send to Conversation+ --
     * attached to the message being written in Conversation+'s room exactly as its paperclip
     * attaches them (the Forge Assistant's `pickFiles`, into the room's own draft): a picture
     * beside the others, each a chip with its ✕; a video to the trimmer. LLM Studio's tab is
     * opened on the room first; a character with no Conversation+ thread gets a new one, and
     * Learn's conversation, which takes words only, is left for the thread it came from.
     * `options.from` names where they came from, for the room's line. Answers
     * `{ok, code, message}`, the message a sentence the sender can show.
     */
    function attachFromPage(files, options) {
        const list = Array.prototype.slice.call(files || []).filter((file) =>
            !!file && typeof Blob !== "undefined" && file instanceof Blob);
        const from = String((options && options.from) || "").trim().slice(0, 40);
        const refuse = (code, message) => ({ok: false, code, message});
        if (!list.length) return Promise.resolve(refuse("nothing", "Nothing was given to attach."));
        const shell = NS.shell;
        if (!shell || typeof shell.pickFiles !== "function" || typeof shell.switchWorkspace !== "function") {
            return Promise.resolve(refuse("no_assistant",
                "The Forge Assistant did not load, so nothing can be attached in Conversation+."));
        }
        return openStudioTab(shell).then((opened) => {
            if (!opened) return refuse("no_tab", "LLM Studio's tab did not open, so Conversation+ could not take it.");
            if (!chooseRoomMode()) {
                return sayThere(refuse("no_room", "LLM Studio has no Conversation+ on this page."));
            }
            return waitFor(roomReady, ROOM_WAIT_MS).then((room) => {
                if (!room) {
                    return sayThere(refuse("no_room", "Conversation+ did not open in time. Open it, then send it again."));
                }
                const character = String((room.view.selection || {}).character || "");
                if (!character) {
                    return sayThere(refuse("no_character",
                        "Choose who you are talking to in LLM Studio's Conversation, then send it again."), room);
                }
                const back = room.inLearn(room.view) ? Promise.resolve(room.leaveLearn()) : Promise.resolve(true);
                return back.then(() => threadToWriteIn(room)).then((where) => {
                    if (!where || !where.thread) {
                        const answer = refuse("no_thread", "Conversation+ is on no thread it can write in. "
                            + "Start one with New thread, then send it again.");
                        // A thread that could not be started has said why on the room's line.
                        return where && where.failed ? answer : sayThere(answer, room);
                    }
                    const names = list.map((file) => file.name || "a picture").join(", ");
                    room.tell((from ? "From " + from + ": " : "Attached: ") + names + ".", "info");
                    // Into the room's own draft, and what happened said on its own line, as
                    // the paperclip does.
                    shell.pickFiles(list, room.store(), (words, kind) => room.tell(words, kind));
                    return {ok: true, code: "attached",
                            message: "Attached to the message you are writing in Conversation+."};
                });
            });
        }).catch((error) => sayThere(refuse("failed", "It could not be attached in Conversation+: "
            + String((error && error.message) || error || "an error").replace(/[.\s]+$/, "") + ".")));
    }

    /** Whether Conversation+'s room is on this page -- LLM Studio built, Conversation+ in
     *  it -- for a sender to offer it at all. */
    function roomOnPage() {
        return !!document.getElementById(ROOM_ID);
    }

    // The way in for another extension's page script: Mini Paint NEO's Clipboard reads it by
    // name (docs/28 §63). `version` moves only when `attach` changes what it takes or answers.
    window.mcPlus = {version: 1, available: roomOnPage, attach: attachFromPage};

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
        openLearn,
        openGallery,
        openSettings,
        // The gallery's height, kept by this browser, and every row and lone picture sized
        // to it at once (docs/28 §97).
        setGalleryHeight,
        setGalleryRows,
        galleryRows,
        galleryHeight: () => galleryShown(window, 0),
        guideParts,
        current,
        look,
        Cards,
        CARD_STYLE,
        shownText,
        promptText,
        wordsOf,
        withoutResults,
        rowMark,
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
        // A double tap shows a picture or a video full screen (`openViewer`); the
        // studio's own pictures are given the same.
        fullScreen: openViewer,
        // Which of the conversation's pictures a message's is (`mediaList`).
        ownKeyOf,
        whenDoubleTapped: (node, open, key) => onTaps(node, {double: open, key}),
        // A message's picture: its small copy in `image` once `node` is near the view, its
        // lighter one ready as a tap lands, for full screen.
        ownPicture: (node, image, store, url, shown, failed) => {
            wholes.set(image, () => store.picture(url));
            whenNear(node, () => store.picture(smallAddress(url)).then(shown, failed));
            node.addEventListener("pointerdown", (event) => {
                if (!event.button) viewOf(store, url, true).catch(() => null);
            });
        },
        // How much of a conversation's pictures the page holds for full screen, in bytes.
        VIEWS,
        VIEWS_SCROLLED_MS,
        LOADING_STYLE,
        ringNode,
        paintRing,
        viewing: () => viewing,
    };
})();
